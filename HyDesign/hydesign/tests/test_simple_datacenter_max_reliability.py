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



if __name__ == "__main__":
    unittest.main()
