"""Post-processing correctness tests; synthetic saved data, no solver calls."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import unittest
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from part1_plotting import load_run, worst_window, feasible_history
from hydesign.thesis_paths import results_path
from plot_part1_single_run import economics_and_capacity, dispatch_plots, progress
from plot_part1_compare_runs import comparison_plots


class Part1PlottingTests(unittest.TestCase):
    def setUp(self):
        # Retain small, explicitly synthetic fixtures under ignored results/.
        self.saved_run = results_path("figures/part1_validation/unit_tests") / uuid4().hex
        self.saved_run.mkdir(parents=True)
        self.make_saved_run()

    def make_saved_run(self):
        tmp_path = self.saved_run
        n = 168
        result = dict(recovery_complete=True, configuration=dict(reliability_target=.99, pue=1.15), best=dict(
            physical_validation_passed=True, validation=dict(outer_feasible=True),
            recovery_method="independent saved-dispatch physics and finance",
            design=[35, 300, 5, 20, 7, 180, 42, 180, 1.25, 25, 8, 16/1.15],
            metrics=dict(LOLH=0, EENS=0, firm_reliability=1, epsilon_mw=.001),
            solver_status=dict(feasible=True),
            economics=dict(facility_load_mw=16, it_capacity_mw=16/1.15, served_facility_energy_mwh=16*n,
                           NPV_over_PV_CAPEX_system=.2, IRR_system=None, NPV_system=1e6, CAPEX_hpp=5e6)))
        (tmp_path / "result.json").write_text(json.dumps(result))
        (tmp_path / "configuration.json").write_text(json.dumps(dict(physical_inputs=dict(
            battery_depth_of_discharge=.9, battery_charge_efficiency=np.sqrt(.86), battery_initial_soc=.5, pue=1.15))))
        hourly = {k:np.full(n, value) for k, value in dict(wind_mw=16, pv_mw=0, renewable_available_mw=16,
            facility_load_mw=16, firm_demand_it_mw=16/1.15, served_facility_mw=16, unserved_facility_mw=0,
            served_firm_it_mw=16/1.15, unserved_firm_it_mw=0, charge_mw=0, discharge_mw=0, curtailment_mw=0).items()}
        pd.DataFrame(hourly).to_csv(tmp_path / "hourly_joint_hpp_dc_sizing.csv", index=False)
        np.save(tmp_path / "soc_joint_hpp_dc_sizing.npy", np.full(n+1, 100.))
        return tmp_path



    def test_worst_window_prioritizes_failed_hours_then_energy(self):
        # More failed hours wins even against a larger single energy shortfall.
        assert worst_window([5, 0, 0, 0, .1, .1], .001, hours=2) == (4, 6)
        assert worst_window([.1, 0, 0, 5], .001, hours=2) == (2, 4)
        assert worst_window([0, 0, 0], .001, hours=2) == (0, 2)
        assert worst_window([.001, 0, .002], .001, hours=2) == (1, 3)


    def test_capacity_ratios_and_missing_history(self):
        saved_run = self.saved_run
        run = load_run(saved_run)
        assert run["accepted"]
        assert run["row"]["overplanting"] == (100+180)/16  # No battery power or IT-only denominator.
        assert run["row"]["battery_MWh"] == 200
        assert run["row"]["storage_per_demand_h"] == 12.5
        assert run["history"].empty
        assert np.isnan(run["row"]["IRR_system"])


    def test_history_requires_physical_validation(self):
        frame = pd.DataFrame(dict(status=["FEASIBLE", "FEASIBLE", "BELOW_TARGET"],
                                  physical_validation_passed=[True, False, True]))
        assert feasible_history(frame).tolist() == [True, False, False]


    def test_no_final_science_from_unrecovered_candidate(self):
        saved_run = self.saved_run
        path = saved_run / "result.json"
        result = json.loads(path.read_text()); result["recovery_complete"] = False
        path.write_text(json.dumps(result))
        assert not load_run(saved_run)["accepted"]


    def test_corrupt_dispatch_rejected(self):
        saved_run = self.saved_run
        path = saved_run / "hourly_joint_hpp_dc_sizing.csv"
        h = pd.read_csv(path); h.loc[0, "served_facility_mw"] += 1
        h.to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "Physical balance failure"):
            load_run(saved_run)


    def test_missing_hourly_column_skips_dispatch(self):
        saved_run = self.saved_run
        path = saved_run / "hourly_joint_hpp_dc_sizing.csv"
        pd.read_csv(path).drop(columns=["charge_mw"]).to_csv(path, index=False)
        assert load_run(saved_run)["hourly"] is None


    def test_figures_and_energy_accounting(self):
        saved_run = self.saved_run
        run = load_run(saved_run)
        out = saved_run / "plots"; out.mkdir()
        progress(run, out)  # Missing history skips cleanly.
        economics_and_capacity(run, out)
        dispatch_plots(run, out)
        for name in ("04_worst_week_dispatch", "05_power_duration_curve", "06_annual_energy_balance",
                     "07_cost_breakdown", "08_optimal_system_capacity"):
            for ext in ("png", "pdf"):
                assert (out / f"{name}.{ext}").stat().st_size > 100
        energy = pd.read_csv(out / "energy_balance.csv").set_index("flow").energy_MWh
        assert energy["Direct renewables to DC"] == 16*168
        assert energy["Battery discharge to DC"] == 0


    def test_target_comparisons_keep_requested_and_achieved_separate(self):
        saved_run = self.saved_run
        run = load_run(saved_run)
        out = saved_run / "comparison"; out.mkdir()
        notes = comparison_plots([run], out)
        summary = pd.read_csv(out / "summary.csv")
        assert summary.reliability_target.iloc[0] == .99
        assert summary.achieved_reliability.iloc[0] == 1
        assert any("no reliability trend" in note for note in notes)
        assert (out / "comparison_storage_reliability.pdf").is_file()


if __name__ == "__main__":
    unittest.main()
