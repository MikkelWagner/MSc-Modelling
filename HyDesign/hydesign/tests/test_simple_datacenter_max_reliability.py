"""Primary maximum-reliability EMS regression tests.

python -m unittest hydesign.tests.test_simple_datacenter_max_reliability -v
"""

import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from docplex.mp.model import Model

from hydesign.ems.ems_simple_datacenter_max_reliability import (
    calibrate_penalties, failed_hour_certificate,
    ems_cplex_constraints_simple_datacenter_max_reliability,
    ems_cplex_simple_datacenter_max_reliability as dispatch,
    dispatch_inflexible, ems_simple_datacenter_max_reliability,
)
from hydesign.metrics_simple_datacenter import firm_load_metrics, validate_dispatch


class MaximumReliabilityTests(unittest.TestCase):
    def run_case(self, generation, **kwargs):
        args = dict(wind_ts=generation, solar_ts=np.zeros(len(generation)),
                    P_batt_MW=0, E_batt_MWh=0, battery_depth_of_discharge=.9,
                    charge_efficiency=np.sqrt(.86), battery_initial_soc=.5,
                    facility_load_mw=1, pue=1.15, threads=1, time_limit_seconds=10)
        args.update(kwargs)
        result = dispatch(**args)
        self.assertTrue(result[-1]["physically_validated"])
        self.assertLessEqual(result[-1]["secondary_objective"], .5 + 1e-7)
        return result

    def test_computational_capacity_and_active_power_are_independent(self):
        for a in (1., .7):
            # No headroom above nominal IT even with surplus generation.
            for rho in (.8, 1., 1.5):
                result = self.run_case([20., 0.], facility_load_mw=2., pue=2.,
                                       wcr=rho, active_power_factor=a)
                np.testing.assert_allclose(result[6], [min(rho, 1.), 0.])
                np.testing.assert_allclose(result[7], [max(0., rho-1), rho])
                np.testing.assert_allclose(result[0], [2*a*min(rho, 1.), 0.])
                self.assertEqual(result[-1]["binary_failed_hours"], 1+int(rho > 1.))

    def test_computational_contract_and_legacy_physical_tolerance(self):
        eps = .001/1.15
        lost = np.array([eps, np.nextafter(eps, np.inf)])
        for pue, a in [(1.15, 1.), (1., .7), (2., .9)]:
            physical = pue*a*lost
            metrics = firm_load_metrics(physical, unserved_work=lost, epsilon_work=eps)
            self.assertEqual(metrics["LOLH"], 1)
            self.assertAlmostEqual(metrics["EENS"], physical.sum())
        self.assertEqual(firm_load_metrics(.7*lost)["LOLH"], 0)
        for a in (0., -1., 1.01, np.nan, True):
            with self.assertRaises(ValueError):
                self.run_case([1], active_power_factor=a)

    def test_zero_generation(self):
        r = self.run_case([0, 0, 0])
        self.assertEqual(r[-1]["metrics"]["LOLH"], 3)
        self.assertTrue(r[-1]["certificate"]["maximum_availability_certified"])
        self.assertEqual(r[-1]["calibration"]["lambda_c"], 0)

    def test_zero_generation_cannot_borrow_initial_soc(self):
        r = self.run_case([0, 0, 0], P_batt_MW=2, E_batt_MWh=5)
        np.testing.assert_allclose(r[3], 2.5)
        self.assertAlmostEqual(r[-1]["battery_throughput_mwh"], 0)

    def test_no_battery_partial_supply(self):
        r = self.run_case([1, .5, 0, 2])
        self.assertEqual(r[-1]["binary_failed_hours"], 2)
        self.assertEqual(r[-1]["binary_lolh_mismatch_hours"], 0)
        self.assertAlmostEqual(r[-1]["metrics"]["EENS"], 1.5)
        np.testing.assert_allclose(r[0], [1, .5, 0, 1])

    def test_surplus_does_not_cycle_to_destroy_energy(self):
        r = self.run_case([10] * 8, P_batt_MW=2, E_batt_MWh=4)
        self.assertEqual(r[-1]["metrics"]["LOLH"], 0)
        self.assertAlmostEqual(r[-1]["battery_throughput_mwh"], 0, places=6)
        self.assertAlmostEqual(r[-1]["curtailment_mwh"], 72, places=6)

    def test_storage_efficiency_power_convention_and_boundaries(self):
        r = self.run_case([3, 0], P_batt_MW=2, E_batt_MWh=4)
        self.assertEqual(r[-1]["binary_failed_hours"], 0)
        self.assertAlmostEqual(r[4][0], 1 / .86, places=6)
        self.assertAlmostEqual(r[5][1], 1, places=6)
        self.assertAlmostEqual(r[3][0], r[3][-1], places=7)

    def test_zero_load(self):
        r = self.run_case([0, 2], facility_load_mw=0)
        self.assertEqual(r[-1]["binary_failed_hours"], 0)

    def test_scarce_storage_serves_whole_hours(self):
        r = self.run_case([2.5, 0, 0], P_batt_MW=2, E_batt_MWh=2.5,
                          battery_depth_of_discharge=1, charge_efficiency=1)
        self.assertEqual(r[-1]["metrics"]["LOLH"], 1)
        self.assertEqual(r[-1]["binary_lolh_mismatch_hours"], 0)
        self.assertTrue(r[-1]["certificate"]["maximum_availability_certified"])
        self.assertEqual(np.count_nonzero(r[0] >= 1 - 1e-7), 2)

    def test_exact_binary_vs_reporting_tolerance_is_explicit(self):
        r = self.run_case([.9995])
        self.assertEqual(r[-1]["binary_failed_hours"], 1)
        self.assertEqual(r[-1]["metrics"]["LOLH"], 0)
        self.assertEqual(r[-1]["binary_lolh_mismatch_hours"], 1)
        self.assertIn("not epsilon", r[-1]["certificate"]["certificate_scope"])

    def test_outer_target_is_not_an_ems_argument(self):
        with self.assertRaises(TypeError):
            self.run_case([1, 0], reliability_target=.99)
        a, b = self.run_case([1, .5]), self.run_case([1, .5])
        np.testing.assert_allclose(a[0], b[0])

    def test_only_failure_binaries_and_no_reliability_cap(self):
        with Model() as mdl:
            v = ems_cplex_constraints_simple_datacenter_max_reliability(
                mdl, [0, 0], [0, 0], 1, 2, .9, np.sqrt(.86), .5, 1, 1.15)
            self.assertEqual(mdl.number_of_binary_variables, 2)
            self.assertNotIn("max_failed_hours", v)
            self.assertEqual(mdl.number_of_constraints, 2 + 4 * 2)

    def test_penalty_dominance_and_calibration(self):
        c = calibrate_penalties([3, 4], 2, np.sqrt(.86))
        self.assertAlmostEqual(c["lambda_b"] / c["lambda_c"], .1)
        self.assertAlmostEqual(c["lambda_c"] * c["curtailment_bound_mwh"]
            + c["lambda_b"] * c["throughput_bound_mwh"], .25)
        for invalid in [0, 1, -1, float("nan")]:
            with self.assertRaises(ValueError):
                calibrate_penalties([1], 2, .9, beta=invalid)
        with self.assertRaises(ValueError):
            calibrate_penalties([1], 2, np.sqrt(.86), kappa=.07)

    def test_scaled_solve_has_the_requested_objective(self):
        r = self.run_case([3, 0, .2], P_batt_MW=1, E_batt_MWh=1)
        status = r[-1]
        self.assertAlmostEqual(status["stages"][0]["objective"],
                               status["binary_failed_hours"] + status["secondary_objective"])

    def test_count_certificate_does_not_require_secondary_convergence(self):
        c = failed_hour_certificate(4.30, 5, .25, 20)
        self.assertTrue(c["maximum_availability_certified"])
        self.assertEqual(c["failed_hours_lower_bound"], 5)
        self.assertFalse(failed_hour_certificate(4.20, 5, .25, 20)["maximum_availability_certified"])
        self.assertEqual(failed_hour_certificate(4.250000001, 5, .25, 20)["failed_hours_lower_bound"], 4)

    def test_synthetic_chronology_certifies_nine_failed_hours(self):
        generation = np.random.default_rng(0).uniform(0, 1.6, 48)
        r = self.run_case(generation, P_batt_MW=1, E_batt_MWh=3)
        self.assertEqual(r[-1]["binary_failed_hours"], 9)
        self.assertTrue(r[-1]["certificate"]["maximum_availability_certified"])
        self.assertIsNotNone(r[-1]["first_availability_certificate"])

    def test_time_limit_incumbent_is_not_called_optimal(self):
        original = Model.solve
        def time_limit(model, **kwargs):
            sol = original(model, **kwargs)
            model._solve_details._solve_status_code = 107
            model._solve_details._solve_status = "time limit exceeded"
            return sol
        with patch.object(Model, "solve", time_limit):
            r = self.run_case([1, 0])
        self.assertFalse(r[-1]["optimal"])
        self.assertEqual(r[-1]["termination"], "TIME_LIMIT_INCUMBENT")
        self.assertTrue(r[-1]["certificate"]["maximum_availability_certified"])

    def test_no_incumbent_is_not_accepted(self):
        with patch.object(Model, "solve", return_value=None):
            with self.assertRaises(RuntimeError):
                self.run_case([0, 1])

    def test_invalid_physics_is_not_silently_returned(self):
        with patch("hydesign.ems.ems_simple_datacenter_max_reliability.validate_dispatch",
                   side_effect=ValueError("Simultaneous battery charging/discharging")):
            with self.assertRaisesRegex(ValueError, "Simultaneous"):
                self.run_case([1, 0])

    def test_penalty_sensitivity_on_storage(self):
        for beta, kappa in [(.1, .1), (.25, .1), (.5, .1), (.25, .08), (.25, .2)]:
            r = self.run_case([3, 0, 3, 0], P_batt_MW=2, E_batt_MWh=4,
                              beta=beta, kappa=kappa)
            self.assertEqual(r[-1]["metrics"]["LOLH"], 0)
            self.assertAlmostEqual(r[-1]["battery_throughput_mwh"], 2 + 2 / .86)



class TargetPolicyTests(unittest.TestCase):
    def run_target(self, generation, target, **overrides):
        args = dict(wind_ts=generation, solar_ts=np.zeros(len(generation)), P_batt_MW=1,
                    E_batt_MWh=2, battery_depth_of_discharge=1, charge_efficiency=np.sqrt(.86),
                    battery_initial_soc=.5, facility_load_mw=1, pue=1, threads=1,
                    dispatch_policy="max_to_reliability_target", reliability_target=target)
        args.update(overrides)
        return dispatch_inflexible(**args)

    def test_target_uses_work_units_and_physical_eens(self):
        result = self.run_target([8.96, 0.], .5, facility_load_mw=16., pue=1.15,
                                 wcr=.8, active_power_factor=.7, epsilon_work=.001/1.15,
                                 P_batt_MW=0, E_batt_MWh=0)
        status = result[-1]
        self.assertAlmostEqual(status["metrics"]["EENS"], 8.96)
        self.assertAlmostEqual(status["max_unserved_it_mwh"], 2*16*.8/1.15)
        self.assertAlmostEqual(status["stages"][0]["objective"], 16*.8/1.15)
        self.assertTrue(status["reported_target_met"])

    def test_explicit_and_default_baseline_use_identical_dispatch(self):
        args = ([.6, .6, 1], [0, 0, 0], 1, 2, 1, np.sqrt(.86), .5, 1, 1)
        default = ems_simple_datacenter_max_reliability(3).compute(*args)
        explicit = ems_simple_datacenter_max_reliability(3, dispatch_policy="maximum_availability",
            reliability_target=1/3, battery_throughput_penalty_budget_mwh=100).compute(*args)
        for a, b in zip(default, explicit):
            np.testing.assert_array_equal(a, b)

    def test_target_plateau_and_unattainable_target(self):
        loose = self.run_target([.6, .6, 1], 1/3)
        tight = self.run_target([.6, .6, 1], 1)
        for result, excess in ((loose, 0), (tight, 1)):
            status = result[-1]
            self.assertTrue(status["physically_validated"])
            self.assertEqual(len(status["stages"]), 1)
            self.assertTrue(status["certificate"]["minimum_excess_certified"])
            self.assertEqual(status["certificate"]["excess_hours_lower_bound"], excess)
            self.assertEqual(status["first_excess_certificate"]["excess_hours"], excess)
            self.assertNotIn("maximum_availability_certified", status["certificate"])
            m = status["excess_weight_mwh_per_hour"]
            self.assertGreater(m, status["max_unserved_it_mwh"] + status["battery_throughput_penalty_budget_mwh"])
            self.assertAlmostEqual(status["stages"][0]["objective"], m * excess + result[7].sum()
                                   + status["battery_regularisation_mwh"])
        self.assertAlmostEqual(loose[6].sum(), 2.2)
        self.assertGreater(loose[6].sum(), tight[6].sum())
        self.assertEqual(loose[-1]["metrics"]["LOLH"], 2)
        self.assertEqual(tight[-1]["metrics"]["LOLH"], 1)

    def test_zero_storage_and_tolerance_boundary(self):
        # Exactly representable threshold and its two neighbors exercise strict >.
        eps = 2 ** -10
        generation = 1 - np.array([eps / 2, eps, 2 * eps])
        status = self.run_target(generation, 1., P_batt_MW=0, E_batt_MWh=0,
                                 epsilon_mw=eps)[-1]
        self.assertEqual(status["certificate"]["excess_hours_lower_bound"], 3)
        self.assertEqual(status["metrics"]["LOLH"], 1)
        self.assertEqual(status["battery_regularisation_mwh"], 0)
        near = self.run_target([.9995], 1, P_batt_MW=0, E_batt_MWh=0)[-1]
        self.assertTrue(near["reported_target_met"])
        self.assertEqual(near["certificate"]["excess_hours_lower_bound"], 1)

    def test_unused_permission_is_not_a_physical_failure(self):
        # Pin one permissible binary at 1 on an otherwise fully served hour.
        from hydesign.ems import ems_simple_datacenter_max_reliability as module
        original = module.ems_cplex_constraints_simple_datacenter_max_reliability
        def fixed_permission(*args, **kwargs):
            v = original(*args, **kwargs)
            v["failed_hour"][0].lb = 1
            return v
        with patch.object(module, original.__name__, fixed_permission):
            status = self.run_target([1, 1], .5)[-1]
        self.assertGreaterEqual(status["binary_failed_hours"], 1)
        self.assertEqual(status["metrics"]["LOLH"], 0)
        self.assertTrue(status["reported_target_met"])

    def test_bounded_battery_regularisation(self):
        reference = self.run_target([2, 0], .5, battery_throughput_penalty_budget_mwh=0)
        self.assertEqual(reference[-1]["battery_regularisation_mwh"], 0)
        for budget in (.1, 10.):
            result = self.run_target([2, 0], .5, battery_throughput_penalty_budget_mwh=budget)
            status = result[-1]
            self.assertEqual(status["certificate"]["excess_hours_upper_bound"], 0)
            self.assertLessEqual(reference[6].sum() - result[6].sum(), budget + 1e-8)
            self.assertAlmostEqual(status["battery_regularisation_mwh"],
                budget * (result[4] + result[5]).sum() / status["max_throughput_mwh"])
        self.assertLess(result[-1]["battery_throughput_mwh"], reference[-1]["battery_throughput_mwh"])

    def test_timeout_certificate_can_be_unresolved(self):
        original = Model.solve
        def unfinished(model, **kwargs):
            incumbent = original(model, **kwargs)
            model._solve_details._solve_status_code = 107
            model._solve_details._solve_status = "time limit exceeded"
            model._solve_details._best_bound = 0.
            return incumbent
        with patch.object(Model, "solve", unfinished):
            status = self.run_target([0, 0], 1, P_batt_MW=0, E_batt_MWh=0)[-1]
        self.assertEqual(status["termination"], "TIME_LIMIT_INCUMBENT")
        self.assertFalse(status["reported_target_met"])
        self.assertFalse(status["certificate"]["minimum_excess_certified"])
        self.assertIsNone(status["secondary_gap_upper_mwh"])
        with patch.object(Model, "solve", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "no accepted incumbent"):
                self.run_target([0, 1], 1)

    def test_policy_configuration_from_yaml_and_overrides(self):
        from hydesign.sizing_native_joint_hpp_dc_sizing import prepare_configuration, ROOT
        from hydesign.simple_datacenter_sizing_utils import read_configuration
        cfgfile = ROOT / "hydesign/examples/thesis_simple_datacenter/simple_datacenter.yml"
        cfg = read_configuration(cfgfile)
        cfg.pop("dispatch_policy")
        with patch("hydesign.sizing_native_joint_hpp_dc_sizing.read_configuration", return_value=cfg):
            self.assertEqual(prepare_configuration(cfgfile)["dispatch_policy"], "maximum_availability")
        target = prepare_configuration(cfgfile, {"dispatch_policy": "max_to_reliability_target"})
        self.assertEqual(target["dispatch_policy"], "max_to_reliability_target")
        self.assertEqual(target["battery_throughput_penalty_budget_mwh"], .1)
        for invalid in ({"dispatch_policy": "unknown"}, {"battery_throughput_penalty_budget_mwh": -1}):
            with self.assertRaises(ValueError):
                prepare_configuration(cfgfile, invalid)

    def test_simultaneous_operation_is_visible_and_other_checks_still_apply(self):
        from hydesign.tests.simple_datacenter_fixtures import physical_result
        case = physical_result()
        h = case.hourly
        h["wind_mw"][:] = 20.
        h["renewable_available_mw"] = h["wind_mw"].copy()
        h["charge_mw"] = np.ones(8760)
        h["discharge_mw"] = np.full(8760, .86)
        h["curtailment_mw"] = np.full(8760, 3.86)
        # Some fixture arrays share storage. Restore the delivered facility power.
        h["served_facility_mw"] = np.full(8760, 16.)
        status = dict(feasible=True, dispatch_policy="max_to_reliability_target")
        args = (h, np.full(8761, 100.), status, 25, 200, .9, np.sqrt(.86), .5, 1.15)
        diag = validate_dispatch(*args)["simultaneous_operation"]
        self.assertTrue(diag["warning"])
        self.assertEqual(diag["affected_hours"], 8760)
        self.assertAlmostEqual(diag["maximum_simultaneous_power_mw"], .86)
        self.assertAlmostEqual(diag["simultaneous_throughput_mwh"], 2 * 8760 * .86)
        h["curtailment_mw"][0] += .01
        with self.assertRaisesRegex(ValueError, "balance"):
            validate_dispatch(*args)


if __name__ == "__main__":
    unittest.main()
