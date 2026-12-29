"""Saved-result loading and presentation shared by the Part 1 plot commands.

No model construction, optimization, or financial recalculation. Hourly power
is at the facility AC bus; battery capacity is nominal stored energy.
"""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hydesign.thesis_paths import output_directory, resolve_result_path
from hydesign.thesis_paths import _output_path
from hydesign.sizing_native_joint_hpp_dc_sizing import load_joint_hpp_dc_sizing
from hydesign.metrics_simple_datacenter import firm_load_metrics, validate_dispatch

COLORS = dict(wind="#4899ad", pv="#efbf50", battery="#6669ad",
              renewable="#399b83", unmet="#db655a", demand="#222222",
              it="#777777", shared="#a8a8a8")
OBJECTIVE = "NPV_over_PV_CAPEX_system"
OBJECTIVE_LABEL = "NPV / PV(CAPEX) [-]"


def style():
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "pdf.fonttype": 42,
                         "savefig.dpi": 250})


def numeric(frame, name):
    return pd.to_numeric(frame.get(name, pd.Series(np.nan, index=frame.index)), errors="coerce")


def true_column(frame, name):
    return frame.get(name, pd.Series(False, index=frame.index)).astype(str).str.lower().eq("true")


def feasible_history(frame):
    """Use recorded physical validation, never infer feasibility from score."""
    return (frame.get("status", pd.Series("", index=frame.index)).eq("FEASIBLE")
            & true_column(frame, "physical_validation_passed"))


def resolve_run(path):
    path = _output_path(resolve_result_path(path))
    if path.name == "result.json":
        path = path.parent
    if not (path / "result.json").is_file():
        candidates = list(path.rglob("result.json"))
        if len(candidates) != 1:
            raise ValueError(f"Select one run, not a batch: {path} ({len(candidates)} results)")
        path = candidates[0].parent
    return path


def load_run(path, label=None, weather=None):
    path = resolve_run(path)
    # Reuse the existing read-only loader; older/missing histories need a fallback.
    if (path / "evaluations.csv").is_file() and (path / "evaluations.csv").stat().st_size:
        result, history = load_joint_hpp_dc_sizing(path, save_figures=False)
    else:
        result = json.loads((path / "result.json").read_text(encoding="utf-8"))
        history = pd.DataFrame()
    notes = []
    best = result.get("best") or {}
    cfg = result.get("configuration", {})
    physical = {}
    if (path / "configuration.json").exists():
        saved = json.loads((path / "configuration.json").read_text(encoding="utf-8"))
        cfg = {**saved.get("configuration", saved), **cfg}
        physical = saved.get("physical_inputs", {})
    settings = {**cfg, **physical}
    validation = best.get("validation", {})
    accepted = bool(best.get("physical_validation_passed") is True
                    and validation.get("outer_feasible") is True
                    and result.get("recovery_complete") is True
                    and "independent" in best.get("recovery_method", "").lower())
    econ, metrics = best.get("economics", {}), best.get("metrics", {})
    d = best.get("design", [])
    row = dict(run_id=path.name, scenario=label or path.parent.name + "/" + path.name,
               run_directory=str(path), validation_status="VALIDATED_FEASIBLE" if accepted else "NO_VALIDATED_FINAL_DESIGN",
               reliability_target=cfg.get("reliability_target", np.nan),
               achieved_reliability=metrics.get("firm_reliability", np.nan),
               LOLH=metrics.get("LOLH", np.nan), EENS_MWh=metrics.get("EENS", np.nan),
               **{k: econ.get(k, np.nan) for k in (OBJECTIVE, "CAPEX_hpp", "NPV_system", "IRR_system")})
    # Undefined IRR/payback are valid saved outcomes, not financial zeros.
    row = {k: (np.nan if v is None else v) for k, v in row.items()}
    if len(d) >= 11:
        row.update(wind_MW=d[2]*d[3], pv_MW=d[5], battery_MW=d[9],
                   battery_MWh=d[9]*d[10], battery_duration_h=d[10],
                   facility_MW=econ.get("facility_load_mw", cfg.get("facility_load_mw", np.nan)),
                   it_MW=econ.get("it_capacity_mw", d[11] if len(d) > 11 else np.nan))
    # Only new runs distinguish installed facility capacity from reference demand.
    row.update(nominal_facility_MW=econ.get("nominal_facility_capacity_mw", row.get("facility_MW")),
               facility_MW=econ.get("reference_facility_demand_mw", row.get("facility_MW", np.nan)))
    for key in ("wcr", "active_power_factor", "max_facility_power_mw", "incoming_workload_mwh",
                "completed_workload_mwh", "lost_workload_mwh", "it_electricity_mwh",
                "served_facility_energy_mwh", "processing_utilisation"):
        if key in econ:
            row[key] = econ[key]
    demand = row["facility_MW"]
    if demand > 0:
        row.update(renewable_MW=row["wind_MW"]+row["pv_MW"],
                   overplanting=(row["wind_MW"]+row["pv_MW"])/demand,
                   storage_per_demand_h=row["battery_MWh"]/demand)
    hourly, soc = None, None
    if accepted:
        # Prefer the exact archive used in independent recovery and check its hash.
        archive = _output_path(resolve_result_path(best.get("dispatch_path", "missing.npz"), path))
        if archive.is_file():
            expected = best.get("dispatch_sha256")
            if expected and hashlib.sha256(archive.read_bytes()).hexdigest() != expected:
                raise ValueError("Final dispatch archive checksum mismatch")
            with np.load(archive, allow_pickle=False) as data:
                hourly = pd.DataFrame({k: data[k] for k in data.files if k != "soc_mwh"})
                soc = data["soc_mwh"].copy()
        elif (path / "hourly_joint_hpp_dc_sizing.csv").exists():
            hourly = pd.read_csv(path / "hourly_joint_hpp_dc_sizing.csv")
            soc_path = path / "soc_joint_hpp_dc_sizing.npy"
            if soc_path.exists():
                soc = np.load(soc_path, allow_pickle=False)
            notes.append("Dispatch archive unavailable; checking saved hourly CSV against final metrics.")
        if hourly is not None:
            required = ["battery_depth_of_discharge", "battery_charge_efficiency", "battery_initial_soc", "pue"]
            required_hourly = {"wind_mw", "pv_mw", "renewable_available_mw", "charge_mw", "discharge_mw",
                               "firm_demand_it_mw", "served_firm_it_mw", "unserved_firm_it_mw",
                               "facility_load_mw", "served_facility_mw", "unserved_facility_mw", "curtailment_mw"}
            if (soc is None or any(k not in settings for k in required)
                    or not required_hourly <= set(hourly) or "epsilon_mw" not in metrics):
                notes.append("Skipping dispatch plots: missing SOC, hourly columns or saved physical assumptions.")
                hourly = None
            else:
                h = {k: hourly[k].to_numpy() for k in hourly}
                residuals = validate_dispatch(h, soc, best.get("solver_status", {}), row["battery_MW"],
                                  row["battery_MWh"], active_power_factor=settings.get("active_power_factor", 1.),
                                  **{k: settings[k] for k in required})
                calculated = firm_load_metrics(h["unserved_facility_mw"], epsilon_mw=metrics["epsilon_mw"],
                    unserved_work=h["unserved_firm_it_mw"], epsilon_work=settings.get("epsilon_work"))
                for k in ("LOLH", "EENS", "firm_reliability"):
                    np.testing.assert_allclose(calculated[k], metrics[k], rtol=1e-8, atol=1e-6)
                np.testing.assert_allclose(h["facility_load_mw"], demand, atol=1e-6)
                if "served_facility_energy_mwh" in econ:
                    np.testing.assert_allclose(h["served_facility_mw"].sum(), econ["served_facility_energy_mwh"], rtol=1e-8)
                if residuals.get("simultaneous_operation", {}).get("warning"):
                    notes.append("Validated target-aware dispatch has simultaneous battery flows. "
                                 "Skipping dispatch plots that attribute all discharge to facility supply.")
                    hourly = None
                else:
                    hourly["direct_renewable_mw"] = hourly.served_facility_mw - hourly.discharge_mw
                    if hourly.direct_renewable_mw.min() < -1e-5:
                        raise ValueError("Battery discharge cannot be attributed entirely to DC supply")
                    hourly["direct_renewable_mw"] = hourly.direct_renewable_mw.clip(lower=0)
        if not (np.isfinite(row["reliability_target"]) and
                row["achieved_reliability"] + 1e-12 >= row["reliability_target"]):
            raise ValueError("Saved final design does not meet its requested reliability")
    else:
        notes.append("No independently recovered feasible design: final-design plots skipped.")
    times = None
    if hourly is not None and weather:
        times = pd.read_csv(weather, index_col=0, parse_dates=True).index
        if (not isinstance(times, pd.DatetimeIndex) or len(times) != len(hourly)
                or times.hasnans or not np.all(np.diff(times.values) == np.timedelta64(1, "h"))):
            raise ValueError("Weather timestamps must match the saved hourly horizon")
    if hourly is not None and times is None:
        notes.append("Using simulation hours; supply --weather for verified calendar timestamps.")
    notes.append("Nominal battery energy / reference facility demand is a sizing ratio, not usable AC autonomy; it excludes DoD and conversion losses.")
    if "b_E" not in history and {"b_P", "b_E_h"} <= set(history):
        history["b_E"] = numeric(history, "b_P") * numeric(history, "b_E_h")
    return dict(path=path, result=result, history=history, best=best, settings=settings,
                row=row, accepted=accepted, hourly=hourly, soc=soc, times=times, notes=notes)


def worst_window(unmet, epsilon, hours=168, *, by_total=False):
    """Return a half-open window; select by total loss or by failed hours then EENS."""
    unmet = np.asarray(unmet)
    if len(unmet) < hours:
        raise ValueError(f"Need at least {hours} hourly observations")
    energy = np.convolve(unmet, np.ones(hours), "valid")
    if by_total:
        start = int(np.argmax(energy))
        return start, start + hours
    counts = np.convolve((unmet > epsilon).astype(int), np.ones(hours, dtype=int), "valid")
    eligible = np.flatnonzero(counts == counts.max())
    start = int(eligible[np.argmax(energy[eligible])])
    return start, start + hours


def new_output(run=None, override=None, name="part1"):
    root = output_directory(override) if override else (output_directory(run) / "figures" if run else output_directory("figures/part1"))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ")
    path = _output_path(root / (name + "_" + stamp))
    path.mkdir(parents=True, exist_ok=False)
    return path


def save(fig, directory, name):
    for ax in fig.axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.18)
    for ext in ("png", "pdf"):
        fig.savefig(directory / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


def manifest(directory, runs, notes):
    """Preserve source identity and omissions alongside figures and summary."""
    (directory / "plot_manifest.json").write_text(json.dumps({
        "source_runs": [str(r["path"]) for r in runs],
        "result_sha256": [hashlib.sha256((r["path"] / "result.json").read_bytes()).hexdigest() for r in runs],
        "notes": notes, "colors": COLORS,
        "selection": "Saved independently validated feasible final design; no optimization rerun",
        "week_selection": "Most failed hours, then highest EENS; earliest exact tie",
    }, indent=2), encoding="utf-8")
    for note in notes:
        print("Note:", note)
    print("Figures and tables:", directory)
