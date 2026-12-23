"""Notebook reporting from saved workload results, including the common worst week."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from part1_plotting import COLORS, new_output, plt, save, style, worst_window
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
    info = {"Directory": run["run_directory"], "Weather": run["weather_file"],
            "CSV directory": str(Path(run["run_directory"]) / "csv"),
            "Site / year": f"{c['hpp_sizing_site']} / {c['year']}",
            "Run status": run.get("search", {}).get("status", run.get("status", "See search record")),
            "Design evaluations": run.get("evaluated_designs", 0), "Run time [s]": run.get("seconds"),
            "WCR": c["wcr"], "Flexible share": c["flexible_share"], "Delay [h]": c["delay_hours"],
            "PUE": c["pue"], "Flexible revenue factor": c.get("flexible_revenue_factor", 1.),
            "Firm rate [EUR/MWh IT-eq.]": c["datacenter_firm_revenue_per_mwh_it"],
            "Flexible rate [EUR/MWh IT-eq.]": c["datacenter_firm_revenue_per_mwh_it"] * c.get("flexible_revenue_factor", 1.),
            "Selected feasible design": run.get("best") is not None}
    if not r:
        return dict(info, Dispatch=run.get("error", "No recovered feasible design"))
    s = r["solver_status"]
    m = r["metrics"]
    def target_status(active, met):
        return ("Met" if met else "Below target") if active else "Inactive"
    design = dict(zip(VARIABLE_NAMES, r["design"]))
    return dict(info, **design, **{
        "Wind [MW]": design["Nwt"]*design["p_rated [MW]"],
        "Battery energy [MWh]": design["b_P [MW]"]*design["b_E_h [h]"],
        "Facility nameplate [MW]": design["it_capacity_mw [MW_IT]"]*c["pue"],
        "Policy": s.get("workload_policy", s["dispatch_policy"]),
        "CPLEX termination": s["termination"], "CPLEX time [s]": s["stages"][0]["seconds"],
        "CPLEX best bound [MWh IT-eq.]": s["stages"][0]["best_bound"],
        "Independent replay passed": r.get("independently_validated", False),
        "Firm target": target_status(m["firm_target_active"], m["excess_firm_hours"] == 0),
        "Flexible target": target_status(m["flexible_target_active"], m["flexible_reliability"] is not None
                                         and m["flexible_reliability"] >= c["flexible_target"]-1e-10),
        "All active targets met": m["targets_met"],
        "Production score": "Unavailable: positive flexible quota" if guarded(c) else r["sizing_score"]})


def guarded(c):
    return c["wcr"]*c["flexible_share"]*c["flexible_target"] > 0


def service_results(run):
    r = record_of(run)
    if not r:
        return {}
    m, e, c = r["metrics"], r["economics"], run["configuration"]
    revenue = workload_revenue(c, m)
    def percent(x):
        return None if x is None else 100*x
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
        "Quota deficit [% of flexible arrivals]": 100*v/m["flexible_arrivals_mwh"] if m["flexible_arrivals_mwh"] else None,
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
        service["Delayed minus zero (pp for %)"] = service[labels[1]] - service[labels[0]]
    return info, service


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
                         ("served_facility_mw", "Actual facility demand", "demand")]),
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
