"""Part 1 diagnostic and scientific figures from one saved optimization run."""
import argparse
import matplotlib.dates as mdates
from part1_plotting import (
    plt, np, pd, COLORS, OBJECTIVE, OBJECTIVE_LABEL, style, numeric,
    feasible_history, load_run, new_output, save, manifest, worst_window,
)


def progress(run, out):
    history = run["history"]
    feasible = feasible_history(history) & np.isfinite(numeric(history, OBJECTIVE))
    if not feasible.any():
        run["notes"].append("Progress/design-space plots unavailable: no feasible evaluations with lifetime objective and validation flags.")
        return
    for column, scale, label, name in (
        ("elapsed_seconds", 60, "Elapsed search time [min]", "01_objective_progress_time"),
        ("evaluation_index", 1, "Recorded evaluation index [-]", "02_objective_progress_eval"),
    ):
        rows = history.loc[feasible & np.isfinite(numeric(history, column))].sort_values(column)
        if rows.empty:
            run["notes"].append(f"Skipping {name}: missing {column}.")
            continue
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        ax.scatter(numeric(rows, column)/scale, numeric(rows, OBJECTIVE), s=20,
                   color=COLORS["wind"], label="Validated feasible evaluation", alpha=.65)
        ax.step(numeric(rows, column)/scale, numeric(rows, OBJECTIVE).cummax(), where="post",
                color=COLORS["demand"], label="Best feasible so far")
        ax.set(xlabel=label, ylabel=OBJECTIVE_LABEL, title="Optimization diagnostics")
        ax.legend()
        save(fig, out, name)

    options = [("wind_MW", "Wind capacity [MW]", "wind_MW"),
               ("solar_MW", "PV AC capacity [MW]", "pv_MW"),
               ("b_P", "Battery power [MW]", "battery_MW"),
               ("b_E", "Nominal battery energy [MWh]", "battery_MWh"),
               ("it_capacity_mw", "Installed IT capacity [MW IT]", "it_MW"),
               ("b_E_h", "Nominal battery duration [h]", "battery_duration_h")]
    # A fixed wind plant can be replaced by IT capacity for Part 1B/joint runs.
    options = [v for v in options if numeric(history.loc[feasible], v[0]).nunique() > 1][:4]
    if options:
        for limits, name, title in (
            (None, "03_design_space_objective", "Feasible design space (fixed variables omitted)"),
            ((0.1, 0.2), "03_design_space_objective_zoom_0p1_0p2", "Feasible design space | NPV / PV(CAPEX): 0.1-0.2"),
        ):
            fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
            for ax, (column, label, final_key) in zip(axes.flat, options):
                ax.scatter(numeric(history.loc[feasible], column), numeric(history.loc[feasible], OBJECTIVE),
                           color=COLORS["wind"], alpha=.6, s=18, label="Feasible evaluation")
                if run["accepted"]:
                    ax.scatter(run["row"].get(final_key, np.nan), run["row"][OBJECTIVE], marker="*",
                               s=190, color=COLORS["pv"], edgecolors="black", linewidths=.6,
                               label="Recovered final design", zorder=5)
                ax.set(xlabel=label, ylabel=OBJECTIVE_LABEL)
                if limits is not None:
                    ax.set_ylim(*limits)
                ax.legend(fontsize=8)
            for ax in list(axes.flat)[len(options):]:
                ax.set_visible(False)
            fig.suptitle(title)
            save(fig, out, name)
    else:
        run["notes"].append("Design-space plot skipped: all available design variables are fixed.")
    if "it_capacity_mw" in history and numeric(history, "it_capacity_mw").nunique() > 1:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        physical = history.get("physical_validation_passed", pd.Series(False, index=history.index)).astype(str).str.lower().eq("true")
        for ax, column, label in ((axes[0], OBJECTIVE, OBJECTIVE_LABEL),
                                  (axes[1], "reliability", "Achieved firm reliability [%]")):
            scale = 100 if column == "reliability" else 1
            for mask, color, text in ((physical & ~feasible, "#cccccc", "Below target / other"),
                                       (feasible, COLORS["wind"], "Feasible")):
                ax.scatter(numeric(history.loc[mask], "it_capacity_mw"),
                           scale*numeric(history.loc[mask], column), color=color, s=16, label=text)
            if run["accepted"]:
                value = run["row"][OBJECTIVE if column == OBJECTIVE else "achieved_reliability"]
                ax.scatter(run["row"]["it_MW"], scale*value, marker="*", s=160,
                           color=COLORS["pv"], edgecolor="black", label="Final design")
            ax.set(xlabel="Installed IT capacity [MW IT]", ylabel=label)
        axes[1].axhline(100*run["row"]["reliability_target"], color="black", ls="--", label="Requested target")
        axes[1].legend(fontsize=8)
        fig.suptitle("IT-capacity evaluations (other capacities may also vary)")
        save(fig, out, "09_it_capacity_performance")


def dispatch_plots(run, out):
    h, soc = run["hourly"], run["soc"]
    if h is None:
        run["notes"].append("Dispatch plots unavailable: no complete validated hourly data.")
        return
    work_eps = run["settings"].get("epsilon_work")
    eps = run["best"]["metrics"]["epsilon_mw"] if work_eps is None else work_eps
    shortfall = "unserved_facility_mw" if work_eps is None else "unserved_firm_it_mw"
    if len(h) >= 168:
        start, end = worst_window(h[shortfall], eps)
        week = h.iloc[start:end].copy()
        edges = np.arange(start, end+1)
        if run["times"] is not None:
            edges = run["times"][start:end].append(pd.DatetimeIndex([run["times"][end-1]+pd.Timedelta(hours=1)]))
        step = lambda v: np.r_[np.asarray(v), np.asarray(v)[-1]]
        fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True, layout="constrained")
        axes[0].stackplot(edges, step(week.wind_mw), step(week.pv_mw), step="post",
                          colors=[COLORS["wind"], COLORS["pv"]], labels=["Available wind", "Available PV"])
        axes[0].set_ylabel("Available power [MW]")
        axes[1].stackplot(edges, step(week.direct_renewable_mw), step(week.discharge_mw),
                          step(week.unserved_facility_mw), step="post",
                          colors=[COLORS["renewable"], COLORS["battery"], COLORS["unmet"]],
                          labels=["Direct wind + PV", "Battery discharge", "Unserved demand"])
        axes[1].set(ylabel="Facility supply [MW]", ylim=(0, 1.3*week.facility_load_mw.max()))
        for ax in axes[:2]:
            ax.step(edges, step(week.facility_load_mw), where="post", color=COLORS["demand"], ls="--", label="Facility demand")
            ax.legend(loc="upper right", ncol=2, fontsize=9)
        minimum = (1-run["settings"]["battery_depth_of_discharge"])*run["row"]["battery_MWh"]
        axes[2].plot(edges, soc[start:end+1], color=COLORS["battery"], label="Stored energy")
        axes[2].axhline(minimum, color=COLORS["unmet"], ls="--", label=f"Minimum energy: {minimum:,.1f} MWh")
        axes[2].set(ylabel="Stored energy [MWh]", ylim=(0, run["row"]["battery_MWh"]*1.08))
        axes[2].legend(loc="upper right")
        if run["times"] is not None:
            axes[2].xaxis.set_major_locator(mdates.DayLocator())
            axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%Y"))
            axes[2].set_xlabel("Supplied weather timestamps")
        else:
            axes[2].set_xlabel("Simulation hour (zero-based)")
        axes[2].set_xlim(edges[0], edges[-1])
        failures = int((week[shortfall] > eps).sum())
        fig.suptitle(f"Worst service week | {failures} failed hours / 168 | Facility: {week.facility_load_mw.iloc[0]:.2f} MW\n"
                     f"Direct: {week.direct_renewable_mw.sum():,.0f} MWh | Battery: {week.discharge_mw.sum():,.0f} MWh | "
                     f"Unserved: {week.unserved_facility_mw.sum():,.0f} MWh")
        save(fig, out, "04_worst_week_dispatch")
        week.insert(0, "simulation_hour", np.arange(start, end))
        if run["times"] is not None:
            week.insert(0, "timestamp", run["times"][start:end])
        week["soc_start_mwh"], week["soc_end_mwh"] = soc[start:end], soc[start+1:end+1]
        week["failed_hour"] = week[shortfall] > eps
        week.to_csv(out / "selected_week.csv", index=False)
        pd.DataFrame([dict(start_hour=start, end_hour_exclusive=end, failed_hours=failures,
                          EENS_MWh=week.unserved_facility_mw.sum(),
                          direct_supply_MWh=week.direct_renewable_mw.sum(),
                          battery_supply_MWh=week.discharge_mw.sum())]).to_csv(out / "selected_week_summary.csv", index=False)
    else:
        run["notes"].append("Worst-week plot skipped: fewer than 168 saved hours.")
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    for column, label, color in (("wind_mw", "Available wind", "wind"), ("pv_mw", "Available PV", "pv"),
                                  ("renewable_available_mw", "Total available renewables", "renewable"),
                                  ("served_facility_mw", "Delivered facility power", "battery")):
        ax.plot(np.arange(1, len(h)+1), np.sort(h[column])[::-1], color=COLORS[color], label=label)
    if "it_power_mw" in h:
        ax.plot(np.arange(1, len(h)+1), np.sort(h.it_power_mw)[::-1],
                color=COLORS["it"], label="IT electrical power")
    ax.axhline(h.facility_load_mw.iloc[0], color=COLORS["demand"], ls="--", label="Facility demand")
    ax.set(xlabel="Ranked hours (each curve sorted independently)", ylabel="Power [MW]", title="Power duration curves")
    ax.legend()
    save(fig, out, "05_power_duration_curve")
    # These are flow diagnostics, not additive slices: charge/discharge would double-count.
    items = [("Available wind", "wind_mw", "wind"), ("Available PV", "pv_mw", "pv"),
             ("Direct renewables to DC", "direct_renewable_mw", "renewable"),
             ("Battery charging (AC)", "charge_mw", "battery"), ("Battery discharge to DC", "discharge_mw", "battery"),
             ("Curtailment", "curtailment_mw", "shared"), ("Unserved demand", "unserved_facility_mw", "unmet")]
    balance = pd.DataFrame([dict(flow=label, energy_MWh=h[column].sum()) for label, column, _ in items])
    balance.to_csv(out / "energy_balance.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    bars = ax.barh(balance.flow, balance.energy_MWh/1000, color=[COLORS[c] for _, _, c in items])
    ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.invert_yaxis(); ax.margins(x=.18)
    title = "Annual energy flows" if len(h) == 8760 else f"Energy flows over {len(h)} saved hours"
    ax.set(xlabel="Energy [GWh] (separate flows; do not sum bars)", title=title)
    save(fig, out, "06_annual_energy_balance")


def economics_and_capacity(run, out):
    r, econ = run["row"], run["best"].get("economics", {})
    cost_path = run["path"] / "cost_breakdown.csv"
    if cost_path.exists():
        costs = pd.read_csv(cost_path)
    else:
        # Raw saved outputs only; no new allocation of aggregate DC OPEX.
        pairs = [("Wind", "w"), ("PV", "s"), ("Battery", "b"), ("Shared infrastructure", "sh"),
                 ("DC facility", "dc_facility"), ("IT equipment", "dc_it"), ("DC aggregate OPEX", "dc")]
        costs = pd.DataFrame([dict(technology=label, CAPEX_EUR=econ.get("CAPEX_"+key, np.nan),
                                  OPEX_EUR_per_year=econ.get("OPEX_"+key, np.nan)) for label, key in pairs])
    if {"technology", "CAPEX_EUR", "OPEX_EUR_per_year"} <= set(costs):
        colors = [COLORS.get({"Wind":"wind", "PV":"pv", "Battery":"battery", "IT equipment":"it",
                             "DC facility":"demand"}.get(k, "shared")) for k in costs.technology]
        fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
        for ax, key, label in ((axes[0], "CAPEX_EUR", "Initial CAPEX [million EUR]"),
                                (axes[1], "OPEX_EUR_per_year", "Annual OPEX [million EUR/year]")):
            valid = np.isfinite(numeric(costs, key))
            ax.barh(costs.loc[valid, "technology"], numeric(costs.loc[valid], key)/1e6,
                    color=np.array(colors)[valid])
            ax.invert_yaxis(); ax.set_xlabel(label)
        fig.suptitle(f"Saved cost breakdown | NPV: {r['NPV_system']/1e6:,.1f} million EUR | IRR: {100*r['IRR_system']:.2f}%\n"
                     f"Annual DC revenue: {(econ.get('Revenue_dc') if econ.get('Revenue_dc') is not None else np.nan)/1e6:,.1f} million EUR/year")
        save(fig, out, "07_cost_breakdown")
    else:
        run["notes"].append("Cost plot skipped: incomplete saved cost columns.")
    keys = [("Wind", "wind_MW", "wind"), ("Solar PV AC", "pv_MW", "pv"),
            ("Combined renewables", "renewable_MW", "renewable"), ("Battery power", "battery_MW", "battery"),
            ("Reference DC demand", "facility_MW", "demand"), ("Nominal IT (eq.)", "it_MW", "it")]
    fig, (ax, info) = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained", gridspec_kw={"width_ratios":[1.7, 1]})
    bars = ax.barh([v[0] for v in keys], [r.get(v[1], np.nan) for v in keys], color=[COLORS[v[2]] for v in keys])
    ax.bar_label(bars, fmt="%.2f", padding=4); ax.invert_yaxis(); ax.margins(x=.17)
    ax.set(xlabel="Power capacity / demand [MW]", title="Validated system capacities")
    info.axis("off")
    info.text(0, .9, f"Renewables / reference demand: {r.get('overplanting', np.nan):.2f} x\n\n"
              f"Nominal battery energy: {r.get('battery_MWh', np.nan):,.1f} MWh\n\n"
              f"Nominal duration E/P: {r.get('battery_duration_h', np.nan):.2f} h\n\n"
              f"Nominal E / reference demand: {r.get('storage_per_demand_h', np.nan):.2f} h\n\n"
              f"Achieved firm reliability: {100*r['achieved_reliability']:.4f}%\n"
              f"Requested target: {100*r['reliability_target']:.4f}%\n\n"
              "Independently validated feasible design\nGlobal optimality is not asserted.", va="top", fontsize=10)
    save(fig, out, "08_optimal_system_capacity")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--output-dir", help="Output root; creates a new timestamped subfolder")
    parser.add_argument("--label")
    parser.add_argument("--weather", help="Optional saved weather CSV for matching calendar timestamps")
    args = parser.parse_args()
    style()
    run = load_run(args.run_dir, args.label, args.weather)
    out = new_output(run["path"], args.output_dir, "part1_single")
    progress(run, out)
    if run["accepted"]:
        dispatch_plots(run, out)
        economics_and_capacity(run, out)
    pd.DataFrame([run["row"]]).to_csv(out / "summary.csv", index=False)
    manifest(out, [run], run["notes"])


if __name__ == "__main__":
    main()
