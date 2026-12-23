"""Small dispatch, queue-oracle, accounting and sizing-checkpoint regressions."""
import json
from os import getpid
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from docplex.mp.model import Model

from hydesign.ems.ems_flexible_datacenter import add_queue, ems_flexible_datacenter
from hydesign.ems.ems_simple_datacenter_max_reliability import dispatch_inflexible
from hydesign.assembly.hpp_assembly_flexible_datacenter import (
    HPPFlexibleDatacenter, sizing_bounds, sizing_objective,
)
from hydesign.assembly.hpp_assembly_simple_datacenter_joint_hpp_dc_sizing import (
    objective_values, invalid_objective, RATIO_OBJECTIVE,
)
from hydesign.ems.ems_flexible_datacenter import priority_certificate
from hydesign.sizing_flexible_datacenter import (
    CONFIG, fixed_variables, prepare_configuration, recover, run_flexible_datacenter,
)


def dispatch(wind, *, share=1., delay=1, capacity=2., wcr=.5, pue=1., **options):
    return ems_flexible_datacenter(wind, np.zeros(len(wind)), 0, 0, 1, 1, 0, capacity,
        pue, wcr=wcr, flexible_share=share, delay_hours=delay,
        reliability_target=1., flexible_target=1., **options)


class QueueTests(unittest.TestCase):
    def test_deadline_inclusive_and_closed_year(self):
        for delay, expected in [(0, 1.), (1, 2.), (2, 3.), (23, 3.)]:
            with self.subTest(delay=delay):
                h, _, _, m = dispatch([0, 0, 3, 0], delay=delay, capacity=3., wcr=1/3)
                self.assertAlmostEqual(m["flexible_processed_mwh"], expected)
                self.assertAlmostEqual(h["flexible_lost"][-1], 1.)
                self.assertAlmostEqual(h["backlog"][-1], 0.)
                self.assertAlmostEqual(m["flexible_lost_mwh"] + expected, 4.)
                self.assertIsNone(m["firm_reliability"])

    def test_last_arrival_can_finish_in_final_hour_only(self):
        h, *_ = dispatch([0, 0, 1], delay=0)
        np.testing.assert_allclose(h["flexible_processed"], [0, 0, 1])
        np.testing.assert_allclose(h["flexible_lost"], [1, 1, 0])

    def test_24th_slot_allowed_and_25th_slot_expired(self):
        for slot, expected in ((23, 1.), (24, 0.)):
            with self.subTest(slot=slot), Model() as mdl:
                loss, service, _ = add_queue(mdl, [1.] + [0.]*24, 23, 1.)
                for t in range(25):
                    service[t].ub = float(t == slot)
                mdl.minimize(mdl.sum(loss))
                solution = mdl.solve()
                self.assertAlmostEqual(solution.get_value(service[slot]), expected)
                self.assertAlmostEqual(solution.get_value(loss[0]), 1.-expected)

    def test_compact_queue_matches_explicit_allocation(self):
        # Compare optimal values in both directions using varying costs on
        # service dates AND loss attribution. Also lift each compact solution
        # into a feasible explicit allocation with exactly those marginals.
        arrivals = np.array([1., .25, 0., 1.5, 1., .5])
        limits = [.3, .7, .8, 0., 1.3, .4]
        n = len(arrivals)
        rng = np.random.default_rng(42)
        for delay in (0, 1, 2, n+1):
            with Model() as compact, Model() as explicit:
                lost, service, _ = add_queue(compact, arrivals, delay, 2.)
                compact.add_constraints(service[t] <= limits[t] for t in range(n))
                edges = {(i,t): explicit.continuous_var() for i in range(n)
                         for t in range(i, min(n,i+delay+1))}
                l = explicit.continuous_var_list(n, ub=arrivals.tolist())
                s = explicit.continuous_var_list(n, ub=limits)
                for i in range(n):
                    explicit.add_constraint(l[i]+explicit.sum(v for (a,t),v in edges.items() if a==i) == arrivals[i])
                    explicit.add_constraint(s[i]==explicit.sum(v for (a,t),v in edges.items() if t==i))
                for _ in range(3):
                    a, b = rng.normal(size=(2,n))
                    for mdl, losses, processed in ((compact,lost,service), (explicit,l,s)):
                        mdl.maximize(mdl.scal_prod(losses, a) + mdl.scal_prod(processed, b))
                    csol, esol = compact.solve(), explicit.solve()
                    self.assertAlmostEqual(csol.objective_value, esol.objective_value, places=7)
                    rows = explicit.add_constraints(
                        var == csol.get_value(source) for var,source in zip(l+s, lost+service))
                    self.assertIsNotNone(explicit.solve())
                    explicit.remove_constraints(rows)


class DispatchTests(unittest.TestCase):
    def test_discount_changes_service_with_same_reliability_priorities(self):
        # With one failure allowed, the second hour can serve 1 MWh directly
        # or replace energy discharged to partially serve the first firm hour.
        # Round-trip efficiency is .64 and the flexible quota requires .1 MWh.
        def solve(factor):
            return ems_flexible_datacenter([0, 1], [0, 0], 1, 2, 1, .8, .5, 1, 1,
                wcr=1., flexible_share=.5, delay_hours=0, reliability_target=.5,
                flexible_target=.1, flexible_revenue_factor=factor)
        for factor, expected_firm, expected_flex in ((1., .5, .5), (.5, .756, .1), (0., .756, .1)):
            _, _, status, m = solve(factor)
            self.assertTrue(m["targets_met"])
            self.assertEqual(m["failed_firm_hours"], 1)
            self.assertEqual(status["flexible_quota_missed"], 0)
            self.assertAlmostEqual(m["firm_processed_mwh"], expected_firm)
            self.assertAlmostEqual(m["flexible_processed_mwh"], expected_flex)
        for factor in (-.1, 1.01, np.nan, True, None):
            with self.assertRaisesRegex(ValueError, "flexible_revenue_factor"):
                solve(factor)

    def test_missed_quota_is_reported_but_only_its_indicator_is_priced(self):
        original = Model.solve
        with patch.object(Model, "solve", autospec=True, side_effect=original) as solve:
            _, _, status, m = ems_flexible_datacenter([0, .6], [0, 0], 0, 0, 1, 1, 0, 2, 1,
                wcr=.5, flexible_share=.5, delay_hours=1, reliability_target=1.,
                flexible_target=.6, flexible_revenue_factor=.4,
                battery_throughput_penalty_budget_mwh=.2, backlog_penalty_budget_mwh=.05)
            solve.assert_called_once()
        bound = 1. + .4 + .2 + .05
        self.assertAlmostEqual(status["operating_cost_bound_mwh"], bound)
        self.assertAlmostEqual(status["flexible_quota_weight"], bound+1)
        self.assertAlmostEqual(status["firm_weight"], 2*(bound+1))
        self.assertAlmostEqual(status["flexible_quota_deficit_mwh"], .5)
        self.assertAlmostEqual(m["flexible_target_shortfall_mwh"], .5)
        self.assertAlmostEqual(status["stages"][0]["objective"], 3*(bound+1) + .5 + .4*.9)

    def test_waiting_penalty_bound_and_zero_delay(self):
        for delay, expected in ((0, 0.), (1, .01)):
            _, _, status, _ = dispatch([0, 2], delay=delay, backlog_penalty_budget_mwh=.01)
            self.assertAlmostEqual(status["backlog_penalty_mwh"], expected)
            self.assertAlmostEqual(status["backlog_penalty_rate"], expected)

    def test_firm_priority_when_flexible_quota_conflicts(self):
        def solve(target):
            return ems_flexible_datacenter([0, .6], [0, 0], 0, 0, 1, 1, 0, 2, 1,
                wcr=.5, flexible_share=.5, delay_hours=1, reliability_target=target,
                flexible_target=.6)
        _, _, status, m = solve(1.)
        self.assertEqual(m["excess_firm_hours"], 1)
        self.assertAlmostEqual(m["firm_processed_mwh"], .5)
        self.assertAlmostEqual(m["flexible_target_shortfall_mwh"], .5)
        self.assertAlmostEqual(m["flexible_target_shortfall_pct"], 50.)
        self.assertAlmostEqual(m["flexible_shortfall_hours"], 1.)
        self.assertTrue(status["certificate"]["quota_priority_certified"])
        self.assertEqual(status["flexible_quota_missed"], 1)
        self.assertGreater(status["firm_weight"], status["flexible_quota_weight"]
                           + status["operating_cost_bound_mwh"])
        # Giving up the second firm hour really would buy quota attainment.
        _, _, _, relaxed = solve(0.)
        self.assertEqual(relaxed["failed_firm_hours"], 2)
        self.assertAlmostEqual(relaxed["flexible_target_shortfall_mwh"], 0.)

    def test_within_firm_allowance_delay_attains_quota(self):
        for delay, deficit in [(0, .5), (1, 0.)]:
            _, _, status, m = ems_flexible_datacenter([0, 2], [0, 0], 0, 0, 1, 1, 0, 2, 1,
                wcr=.5, flexible_share=.5, delay_hours=delay, reliability_target=.5, flexible_target=1.)
            self.assertEqual(m["excess_firm_hours"], 0)
            self.assertEqual(m["allowed_failed_firm_hours"], 1)
            self.assertAlmostEqual(m["flexible_target_shortfall_mwh"], deficit)
            self.assertEqual(status["flexible_quota_missed"], int(deficit > 0))

    def test_firm_only_matches_reference_energy_and_solver_objective(self):
        wind = [2., .7, 0., 2.]
        h, soc, status, metrics = dispatch(wind, share=0., capacity=1., wcr=1., pue=1.15)
        result = dispatch_inflexible(wind, np.zeros(4), 0, 0, 1, 1, 0, 1.15, 1.15,
                                     reliability_target=1., dispatch_policy="max_to_reliability_target")
        np.testing.assert_allclose(h["firm_processed"], result[6])
        np.testing.assert_allclose(soc, result[3])
        self.assertEqual(metrics["failed_firm_hours"], result[-1]["metrics"]["LOLH"])
        self.assertEqual(status["stages"][0]["objective"], result[-1]["stages"][0]["objective"])
        self.assertIsNone(metrics["flexible_reliability"])
        self.assertGreater(h["firm_processed"][1], 0.)

    def test_inactive_targets_and_facility_tolerance(self):
        _, _, status, empty = dispatch([0, 1], wcr=0., share=.5)
        self.assertTrue(empty["targets_met"])
        self.assertIsNone(empty["firm_reliability"])
        self.assertIsNone(empty["flexible_reliability"])
        self.assertEqual(empty["flexible_shortfall_hours"], 0.)
        self.assertEqual(empty["excess_firm_hours"], 0)
        self.assertIsNone(status["reported_target_met"])
        _, _, _, firm = dispatch([1.9991, 1.9989], share=0., capacity=1., wcr=1., pue=2.)
        self.assertEqual(firm["failed_firm_hours"], 1)

    def test_arrivals_above_nameplate_share_one_capacity(self):
        _, _, status, m = dispatch([10, 10], share=0., capacity=1., wcr=1.5)
        self.assertAlmostEqual(m["firm_processed_mwh"], 2.)
        self.assertEqual(m["failed_firm_hours"], 2)
        self.assertIsNone(m["flexible_reliability"])
        self.assertEqual(status["workload_policy"], "firm_first")

    def test_zero_flexible_quota_preserves_excess_firm_priority(self):
        _, _, status, m = ems_flexible_datacenter([0, .5, 1.], [0, 0, 0], 0, 0, 1, 1, 0, 2, 1,
            wcr=.5, flexible_share=.5, delay_hours=1, reliability_target=1., flexible_target=0.)
        self.assertEqual(status["workload_policy"], "firm_first")
        self.assertEqual(m["excess_firm_hours"], 1)
        self.assertEqual(m["flexible_target_shortfall_mwh"], 0.)
        self.assertEqual(status["flexible_quota_weight"], 0.)
        self.assertEqual(status["firm_weight"], status["operating_cost_bound_mwh"] + 1.)

    def test_physical_replay_rejects_missed_deadline(self):
        from hydesign.metrics_flexible_datacenter import validate_workload
        h, soc, status, _ = dispatch([0, 2], delay=1)
        with self.assertRaisesRegex(ValueError, "deadline"):
            validate_workload(h, soc, status, capacity=2., wcr=.5, flexible_share=1.,
                delay_hours=0, reliability_target=1., flexible_target=1., epsilon_mw=.001,
                pue=1., power=0, energy=0, depth=1, efficiency=1, initial_soc=0)

    def test_positive_quota_enters_native_sizing(self):
        variables = fixed_variables(10.)
        variables["Nwt"]["var_type"] = "design"
        with TemporaryDirectory() as tmp, patch("hydesign.sizing_flexible_datacenter._run_phase",
                return_value={"termination_reason": "TIME_LIMIT"}) as search:
            result = run_flexible_datacenter(variables=variables, wcr=.8, flexible_share=.3,
                delay_hours=23, flexible_target=.99, reliability_target=.999, hpp_sizing_output_dir=tmp)
            search.assert_called_once()
            self.assertEqual(search.call_args.args[0], "search")
            self.assertEqual(result["configuration"]["flexible_penalty_beta"], .10)
            self.assertIsNone(result["best"])
            self.assertEqual(result["final_status"], "NO_VALIDATED_FEASIBLE_SOLUTION_FOUND")


class SizingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = prepare_configuration(CONFIG, dict(variables=fixed_variables(10.), wcr=.8,
            flexible_share=.3, flexible_target=.999, reliability_target=.999,
            datacenter_firm_revenue_per_mwh_it=800, flexible_revenue_factor=.5,
            dispatch_policy="max_to_reliability_target"), fixed_firm_load=False)
        cls.bounds = sizing_bounds(cls.cfg, cls.cfg["variables"])
        cls.economics = dict(Revenue_dc=10e6, annualized_cost_hpp=2e6, annualized_cost_dc=3e6,
            net_annual_value_system=5e6, NPV_system=20e6, CAPEX_PV_system=100e6,
            NPV_over_PV_CAPEX_system=.2)

    def test_fractional_penalty_and_beta_only_change_score(self):
        _, _, _, m = dispatch([.75, 1.], delay=0, flexible_revenue_factor=.5)
        self.assertAlmostEqual(m["flexible_shortfall_hours"], .25)
        self.assertFalse(m["targets_met"])
        self.assertEqual(self.bounds["flexible_penalty_beta"], .10)
        for beta in (0., .1, 1.):
            s = sizing_objective(self.economics, m, .999, dict(self.bounds, flexible_penalty_beta=beta))
            self.assertEqual(s["firm_penalty"], 0.)
            self.assertAlmostEqual(s["flexible_penalty"], .0014945018047955341*beta*.25)
            self.assertEqual(s["unpenalized_objective"], .2)
            self.assertAlmostEqual(s["penalized_objective"], .2-s["flexible_penalty"])
            self.assertFalse(m["targets_met"])
        for bad in (-1, True, None, np.inf, np.nan, "0.1"):
            with self.assertRaisesRegex(ValueError, "flexible_penalty_beta"):
                sizing_bounds(dict(self.cfg, flexible_penalty_beta=bad), self.cfg["variables"])

    def test_all_firm_score_and_rejection_are_identical(self):
        bounds = sizing_bounds(dict(self.cfg, flexible_share=0., wcr=1.), self.cfg["variables"])
        for failed in (0, 8, 9, 8760):
            expected = objective_values(self.economics, failed, .999, bounds)
            actual = sizing_objective(self.economics, dict(failed_firm_hours=failed,
                                      flexible_shortfall_hours=0.), .999, bounds)
            for k in ("penalized_objective", "reliability_penalty", "ego_minimization_target"):
                self.assertEqual(actual[k], expected[k])
        self.assertEqual(bounds["rejection_score"], invalid_objective(bounds, .999))

    def test_zero_targets_and_invalid_dispatch(self):
        _, _, _, m = ems_flexible_datacenter([0], [0], 0, 0, 1, 1, 0, 1, 1,
            wcr=1., flexible_share=.5, delay_hours=0, reliability_target=0., flexible_target=0.)
        self.assertTrue(m["targets_met"])
        self.assertEqual(sizing_objective(self.economics, m, 0., self.bounds)["reliability_penalty"], 0.)
        b = self.bounds
        worst = b["effective_penalty_per_excess_hour"]*(8752 + .1*8760*.999)
        self.assertLess(b["rejection_score"], b["objective_lower_bound"]-worst)
        adapter = object.__new__(HPPFlexibleDatacenter)
        adapter.sizing, adapter.bounds, adapter.directory = True, b, None
        adapter.variables = self.cfg["variables"]
        score = adapter.evaluate(*([-1.]*12))[0]
        self.assertEqual(score, b["rejection_score"])
        self.assertFalse(adapter.record["physical_validation_passed"])

    def test_native_monitor_sees_completed_flexible_evaluations(self):
        adapter = object.__new__(HPPFlexibleDatacenter)
        with TemporaryDirectory() as tmp:
            adapter.directory = Path(tmp)
            adapter.hourly, adapter.soc_mwh = {"wind_mw": np.zeros(1)}, np.zeros(2)
            for valid in (True, False):
                adapter.record = dict(physical_validation_passed=valid, completed_at=1.)
                adapter._save_evaluation()
            records = [json.loads(p.read_bytes()) for p in Path(tmp).glob("*_hpp_sizing_base.json")]
            self.assertEqual(len(records), 2)
            for record in records:
                self.assertEqual(record["pid"], getpid())
                self.assertEqual("dispatch_file" in record, record["physical_validation_passed"])

    def test_time_limit_priority_bands(self):
        # Incumbent has index 3. The lower bound can certify neither, one or both priorities.
        for lb, firm, both in ((19., False, False), (20., True, False), (30., True, True)):
            cert = priority_certificate(dict(stages=[dict(best_bound=lb)], termination="TIME_LIMIT_INCUMBENT",
                flexible_quota_weight=10., operating_cost_bound_mwh=9., excess_firm_permissions=1,
                flexible_quota_missed=1))
            self.assertEqual(cert["minimum_excess_certified"], firm)
            self.assertEqual(cert["quota_priority_certified"], both)

    def test_recovery_rejects_high_score_below_target_and_failed_replay(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)/"evaluations"
            directory.mkdir()
            for i, ratio in enumerate((.1, .4, .3, .2)):
                record = dict(design=[1]*12, metrics=dict(targets_met=i != 1), sizing_score=ratio,
                    status="BELOW_TARGET" if i == 1 else "FEASIBLE", completed_at=i,
                    physical_validation_passed=True, economics={RATIO_OBJECTIVE: ratio},
                    solver_status=dict(termination="TIME_LIMIT_INCUMBENT", optimal=False,
                        stages=[dict(seconds=2, status_code=107, objective=5, best_bound=1)]))
                (directory/f"{i}.json").write_text(json.dumps(record))
            def checked(record, *args):
                if record["sizing_score"] == .3:
                    raise ValueError("corrupt dispatch")
                return dict(record, independently_validated=True)
            with patch("hydesign.sizing_flexible_datacenter.replay", side_effect=checked):
                result = recover(directory, self.cfg, self.bounds, True, 0.)
            self.assertEqual(result["best"]["economics"][RATIO_OBJECTIVE], .2)
            self.assertEqual(len(result["recovery_errors"]), 1)
            self.assertEqual(result["time_limited_evaluations"], 4)
