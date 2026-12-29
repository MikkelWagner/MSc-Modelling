"""Notebook reporting from saved workload results, including the common worst week."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from part1_plotting import COLORS, feasible_history, new_output, numeric, plt, save, style, worst_window
from hydesign.assembly.hpp_assembly_simple_datacenter_joint_hpp_dc_sizing import VARIABLE_NAMES
from hydesign.sizing_flexible_datacenter import export_csv, read_dispatch
from hydesign.assembly.hpp_assembly_flexible_datacenter import workload_revenue


def load_run(directory):
    directory = Path(directory).expanduser().resolve()
    data = json.loads((directory / "result.json").read_text(encoding="utf8"))
    request = json.loads((directory / "configuration.json").read_text(encoding="utf8"))
    data.setdefault("configuration", request["configuration"])
    data["weather_file"] = request["physical_inputs"]["input_ts_fn"]
    data["run_directory"] = str(directory)
    export_csv(data)
    return data


def record_of(run):
    return run.get("fixed") or run.get("best")


def matched_pair(runs):
    if len(runs) != 2 or not all(r.get("fixed") for r in runs):
        return False
    a, b = sorted(runs, key=lambda r: r["configuration"]["delay_hours"])
    def assumptions(r):
        return {k: v for k, v in r["configuration"].items()
                if k not in ("delay_hours", "hpp_sizing_output_dir")}
    return (a["configuration"]["delay_hours"] == 0 < b["configuration"]["delay_hours"]
            and assumptions(a) == assumptions(b) and a["weather_file"] == b["weather_file"]
            and a["fixed"]["design"] == b["fixed"]["design"]
            and a["fixed"]["solver_status"].get("workload_policy") == b["fixed"]["solver_status"].get("workload_policy"))


def run_information(run):
    c = run["configuration"]
    r = record_of(run)
    search = run.get("search", {})
    info = {"Directory": run["run_directory"], "Weather": run["weather_file"],
            "Dispatch CSV directory": str(Path(run["run_directory"]) / "csv") if r else None,
            "Site / year": f"{c['hpp_sizing_site']} / {c['year']}",
            "Run status": search.get("status", run.get("status", search.get("termination_reason"))),
            "Search error": search.get("error"), "Recovery errors": len(run.get("recovery_errors", [])),
            "Search termination": search.get("termination_reason"),
            "Final decision": run.get("final_status"),
            "Outer search [s]": search.get("optimization_seconds"), "Recovery [s]": run.get("recovery_seconds"),
            "EMS limit [s]": c.get("ems_time_limit_seconds"), "Flexible penalty beta": c.get("flexible_penalty_beta"),
            "Feasible evaluations": run.get("feasible_evaluations"),
            "Below target": run.get("below_target_evaluations"), "Invalid": run.get("invalid_evaluations"),
            "Time-limited incumbents": run.get("time_limited_evaluations"),
            "Design evaluations": run.get("evaluated_designs", 0), "Run time [s]": run.get("seconds"),
            "WCR": c["wcr"], "Flexible share": c["flexible_share"], "Delay [h]": c["delay_hours"],
            "Active power factor": c.get("active_power_factor", 1.),
            "Firm tolerance [MW IT-eq.]": c.get("epsilon_work"),
            "Legacy tolerance [MW facility]": c.get("epsilon_mw") if c.get("epsilon_work") is None else None,
            "PUE": c["pue"], "Flexible revenue factor": c.get("flexible_revenue_factor", 1.),
            "Firm rate [EUR/MWh IT-eq.]": c["datacenter_firm_revenue_per_mwh_it"],
            "Flexible rate [EUR/MWh IT-eq.]": c["datacenter_firm_revenue_per_mwh_it"] * c.get("flexible_revenue_factor", 1.),
            "Selected feasible design": run.get("best") is not None}
    if run.get("sizing"):
        history = Path(run["run_directory"]) / "evaluations.csv"
        info["Evaluation history"] = str(history) if history.exists() else None
    if not r:
        return dict(info, Dispatch=run.get("error", "No recovered feasible design"))
    s = r["solver_status"]
    m = r["metrics"]
    cert = s.get("certificate") or {}
    def target_status(active, met):
        return ("Met" if met else "Below target") if active else "Inactive"
    design = dict(zip(VARIABLE_NAMES, r["design"]))
    return dict(info, **design, **{
        "Wind [MW]": design["Nwt"]*design["p_rated [MW]"],
        "Battery energy [MWh]": design["b_P [MW]"]*design["b_E_h [h]"],
        "Facility nameplate [MW]": design["it_capacity_mw [MW_IT]"]*c["pue"],
        "Nominal IT capacity [MW IT-eq.]": r["design"][-1],
        "Reference demand [MW]": r["economics"].get("reference_facility_demand_mw"),
        "Maximum facility power [MW]": r["economics"].get("max_facility_power_mw"),
        "Wind + PV AC / reference demand": r["economics"].get("overplanting"),
        "Nominal battery MWh / reference MW [h]": r["economics"].get("storage_per_demand_h"),
        "Policy": s.get("workload_policy", s["dispatch_policy"]),
        "CPLEX termination": s["termination"], "CPLEX time [s]": s["stages"][0]["seconds"],
        "CPLEX best bound [MWh IT-eq.]": s["stages"][0]["best_bound"],
        "EMS optimal within tolerances": s.get("optimal"),
        "Absolute EMS gap [MWh IT-eq.]": s.get("absolute_objective_gap"),
        "Minimum excess permissions certified": cert.get("minimum_excess_certified"),
        "Quota priority certified": cert.get("quota_priority_certified"),
        "Physical validation passed": r.get("physical_validation_passed", r.get("independently_validated")),
        "Independent replay passed": r.get("independently_validated", False),
        "Firm target": target_status(m["firm_target_active"], m["excess_firm_hours"] == 0),
        "Flexible target": target_status(m["flexible_target_active"], m["flexible_reliability"] is not None
                                         and m["flexible_reliability"] >= c["flexible_target"]-1e-10),
        "All active targets met": m["targets_met"],
        "Penalised score": r.get("sizing_score")})


def service_results(run):
    r = record_of(run)
    if not r:
        return {}
    m, e, c = r["metrics"], r["economics"], run["configuration"]
    revenue = workload_revenue(c, m)
    def percent(x):
        return None if x is None else 100*x
    scoring = r.get("scoring", {})
    v = m["flexible_target_shortfall_mwh"]
    return {
        "Firm target [%]": percent(c["reliability_target"]) if m["firm_target_active"] else None,
        "Firm reliability [%]": percent(m["firm_reliability"]),
        "Firm failures allowed [h]": m["allowed_failed_firm_hours"],
        "EMS failure permissions [h]": r["solver_status"]["binary_failed_hours"],
        "Reported failed firm hours [h]": m["failed_firm_hours"], "Excess firm hours [h]": m["excess_firm_hours"],
        "Flexible target [%]": percent(c["flexible_target"]) if m["flexible_target_active"] else None,
        "Flexible completion [%]": percent(m["flexible_reliability"]),
        "Flexible quota deficit [MWh IT-eq.]": v,
        "Flexible deficit [equivalent h]": m.get("flexible_shortfall_hours"),
        "Firm penalty [-]": scoring.get("firm_penalty"),
        "Flexible penalty [-]": scoring.get("flexible_penalty"),
        "Penalised EGO score [-]": r.get("sizing_score"),
        "Quota deficit [% of flexible arrivals]": 100*v/m["flexible_arrivals_mwh"] if m["flexible_arrivals_mwh"] else None,
        "Incoming work [MWh IT-eq.]": m["firm_arrivals_mwh"] + m["flexible_arrivals_mwh"],
        "Completed work [MWh IT-eq.]": m["firm_processed_mwh"] + m["flexible_processed_mwh"],
        "Lost work [MWh IT-eq.]": m["firm_lost_mwh"] + m["flexible_lost_mwh"],
        "Processing utilisation [%]": percent(e.get("processing_utilisation")),
        "IT electricity [MWh]": e.get("it_electricity_mwh"),
        "Facility electricity [MWh]": e.get("served_facility_energy_mwh"),
        "Initial CAPEX [EUR]": e.get("CAPEX_system"), "IRR [%]": percent(e.get("IRR_system")),
        "Firm completed [MWh IT-eq.]": m["firm_processed_mwh"], "Firm lost [MWh IT-eq.]": m["firm_lost_mwh"],
        "Flexible completed [MWh IT-eq.]": m["flexible_processed_mwh"], "Flexible lost [MWh IT-eq.]": m["flexible_lost_mwh"],
        "Firm revenue [EUR/year]": revenue["firm_revenue"],
        "Flexible revenue [EUR/year]": revenue["flexible_revenue"],
        "Annual compute revenue [EUR/year]": e["Revenue_dc"],
        "Forgone firm revenue [EUR/year]": revenue["firm_forgone_revenue"],
        "Forgone flexible revenue [EUR/year]": revenue["flexible_forgone_revenue"],
        "Total forgone revenue [EUR/year]": revenue["forgone_revenue"],
        "NPV [EUR]": e["NPV_system"],
        "PV(CAPEX) [EUR]": e["CAPEX_PV_system"], "Unpenalised NPV/PV(CAPEX)": e["NPV_over_PV_CAPEX_system"]}


def tables(runs):
    matched = matched_pair(runs)
    if matched:
        runs = sorted(runs, key=lambda r: r["configuration"]["delay_hours"])
    labels = [f"Run {i+1} · D={r['configuration']['delay_hours']} h" for i, r in enumerate(runs)]
    info = pd.DataFrame([run_information(r) for r in runs], index=labels).T
    service = pd.DataFrame([service_results(r) for r in runs], index=labels).T
    if matched:
        service["Delayed minus zero (pp for %)"] = numeric(service, labels[1]) - numeric(service, labels[0])
    return info, service


def sizing_figure(run):
    """Show completed evaluations in wall-clock order, including repeated designs."""
    path = Path(run["run_directory"]) / "evaluations.csv"
    if not path.exists():
        return None
    h = pd.read_csv(path)
    valid = h.status.isin(["FEASIBLE", "BELOW_TARGET"])
    if not valid.any():
        return None
    feasible = feasible_history(h)
    x = h.evaluation_index
    score = numeric(h, "penalized_objective").where(valid)
    value = numeric(h, "unpenalized_objective").where(feasible)
    style()
    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True, layout="constrained")
    fig.suptitle("Native EGO sizing diagnostics  |  " + path.parent.name)
    ax = axes[0]
    for mask, label, color in ((feasible, "Meets targets", "renewable"),
                               (valid & ~feasible, "Below target", "unmet")):
        ax.scatter(x[mask], score[mask], label=label, color=COLORS[color], s=22)
    ax.step(x, score.cummax().ffill(), where="post", label="Best search score", color=COLORS["demand"])
    ax.set_ylabel("Penalised score [-]")
    ax.legend(ncol=3, fontsize=9)
    ax = axes[1]
    if feasible.any():
        ax.step(x, value.cummax().ffill(), where="post", color=COLORS["renewable"],
                label="Best feasible at evaluation")
        ax.scatter(x[feasible], value[feasible], color=COLORS["renewable"], s=18)
        if run.get("best"):
            ax.axhline(run["best"]["economics"]["NPV_over_PV_CAPEX_system"], ls="--",
                       color=COLORS["demand"], label="Independently recovered")
        ax.legend(fontsize=9)
    else:
        ax.text(.5, .5, "No feasible evaluation", ha="center", transform=ax.transAxes)
    ax.set_ylabel("NPV / PV(CAPEX) [-]")
    ax = axes[2]
    for key, label, color, marker in (("excess_firm_hours", "Excess firm hours", "wind", "o"),
            ("flexible_shortfall_hours", "Flexible deficit in equivalent hours", "battery", "x")):
        ax.scatter(x[valid], numeric(h, key)[valid], label=label, color=COLORS[color], marker=marker)
    ax.axhline(0, color=COLORS["demand"], lw=.7)
    ax.set_ylabel("Target shortfall [h]")
    ax.set_xlabel("Completed evaluation in time order (invalid evaluations omitted from curves)")
    ax.legend(fontsize=9)
    out = new_output(run["run_directory"], name="sizing_flexible_datacenter")
    save(fig, out, "sizing_convergence")
    return out


def worst_week_figure(runs):
    """For a matched pair use one zero-delay reference and row-shared axis limits."""
    if len(runs) > 1 and not matched_pair(runs):
        raise ValueError("A common window comparison requires a matched pair")
    runs = sorted(runs, key=lambda r: r["configuration"]["delay_hours"])
    hourly = [read_dispatch(record_of(r), Path(r["run_directory"]) / "evaluations") for r in runs]
    ref = hourly[0]
    if len(runs) == 2:
        for key in ("wind_mw", "pv_mw", "firm_arrivals", "flexible_arrivals"):
            np.testing.assert_array_equal(ref[key], hourly[1][key])
    start, stop = worst_window(ref["firm_lost"]+ref["flexible_lost"], 0., by_total=True)
    edges = np.arange(start+1, stop+2)
    window = slice(start, stop)
    style()
    fig, axes = plt.subplots(6, len(runs), figsize=(6.6*len(runs), 10.7), squeeze=False,
                             sharex=True, sharey="row", layout="constrained")
    reference = "zero-delay reference" if runs[0]["configuration"]["delay_hours"] == 0 else "displayed run"
    fig.suptitle(f"Worst week · hours {start+1}–{stop} (1-based, inclusive)\n"
                 f"Greatest total firm + flexible work lost over 168 consecutive hours in the {reference}",
                 fontsize=12)
    rows = [
        ("AC bus [MW]", [("wind_mw", "Wind", "wind"), ("pv_mw", "PV", "pv"),
                         ("served_facility_mw", "Facility", "demand"),
                         ("it_power_mw", "IT electricity", "it")]),
        ("Battery [MW AC]", [("charge_mw", "Charge", "renewable"), ("discharge_mw", "Discharge", "battery")]),
        ("Stored energy [MWh]", []),
        ("Processed per hour\n[MWh IT-eq.]", [("firm_processed", "Firm", "demand"), ("flexible_processed", "Flexible", "renewable")]),
        ("Backlog [MWh IT-eq.]", [("backlog", "Flexible backlog · end of hour", "renewable")]),
        ("Lost work per hour\n[MWh IT-eq.]", [("firm_lost", "Firm", "unmet"), ("flexible_lost", "Flexible · arrival cohort", "battery")])]
    for col, (run, h) in enumerate(zip(runs, hourly)):
        axes[0,col].set_title(f"Allowed delay {run['configuration']['delay_hours']} h")
        for i, (unit, fields) in enumerate(rows):
            ax = axes[i,col]
            if col == 0:
                ax.set_ylabel(unit)
            for key, label, color in fields:
                if key not in h and key == "it_power_mw":  # Pre-conversion archives
                    continue
                ax.stairs(h[key][window], edges, baseline=None, label=label, color=COLORS[color], lw=1.35)
            if not fields:
                ax.plot(edges, h["soc_mwh"][start:stop+1], label="Battery SOC", color=COLORS["battery"])
            if col == 0:
                ax.legend(loc="upper left", fontsize=8, ncol=2)
        axes[-1,col].set_xlabel("Hour of representative year")
    axes[-1,0].set_xlim(edges[0], edges[-1])
    out = new_output(runs[0]["run_directory"], name="flexible_datacenter")
    save(fig, out, "worst_week")
    (out/"selection.json").write_text(json.dumps(dict(start_hour=start+1, end_hour=stop,
        definition="Maximum summed firm loss and flexible cohort loss over 168 hours; earliest tie",
        reference=runs[0]["run_directory"], runs=[r["run_directory"] for r in runs]), indent=2), encoding="utf8")
    return out
