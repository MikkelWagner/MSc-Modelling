"""Compare saved final feasible designs; never rerun EMS, EGO or finance."""
import argparse
from part1_plotting import (
    plt, np, pd, COLORS, OBJECTIVE, OBJECTIVE_LABEL, style, load_run,
    new_output, save, manifest,
)


def comparison_plots(runs, out):
    summary = pd.DataFrame([r["row"] for r in runs])
    summary.to_csv(out / "summary.csv", index=False)
    notes = [f"{r['row']['scenario']}: {n}" for r in runs for n in r["notes"]]
    valid = summary.loc[summary.validation_status.eq("VALIDATED_FEASIBLE")].copy()
    if valid.empty:
        notes.append("No independently validated feasible final designs to compare.")
        return notes
    labels = valid.scenario.to_list()
    x = np.arange(len(valid))
    fig, ax = plt.subplots(figsize=(max(7, len(valid)*1.3), 4.5), layout="constrained")
    ax.scatter(x, valid[OBJECTIVE], color=COLORS["wind"], s=55)
    ax.set_xticks(x, labels, rotation=25, ha="right")
    ax.set(ylabel=OBJECTIVE_LABEL, title="Final independently validated feasible designs")
    save(fig, out, "comparison_objective")
    fig, axes = plt.subplots(2, 1, figsize=(max(9, len(valid)*1.5), 7), layout="constrained", sharex=True)
    series = [("wind_MW", "Wind", "wind"), ("pv_MW", "PV AC", "pv"),
              ("battery_MW", "Battery", "battery"), ("facility_MW", "Reference demand", "demand"),
              ("it_MW", "Installed IT", "it")]
    for i, (key, label, color) in enumerate(series):
        if key in valid:
            axes[0].bar(x+(i-2)*.15, valid[key], width=.14, color=COLORS[color], label=label)
    if "battery_MWh" in valid:
        axes[1].bar(x, valid.battery_MWh, width=.5, color=COLORS["battery"])
    axes[0].set_ylabel("Power capacity / demand [MW]"); axes[0].legend(ncol=3, fontsize=9)
    axes[1].set_ylabel("Nominal battery energy [MWh]")
    axes[1].set_xticks(x, labels, rotation=25, ha="right")
    save(fig, out, "comparison_capacities")

    # Do not silently interpret different sites, loads or economics as a target sweep.
    comparable = True
    for key in ("facility_MW", "it_MW"):
        if key in valid and not np.allclose(valid[key], valid[key].iloc[0], equal_nan=False):
            comparable = False
            notes.append(f"{key} differs across runs: these are not a controlled fixed-DC reliability sweep.")
    relevant = [r for r in runs if r["accepted"]]
    keys = ("hpp_sizing_site", "year", "pue", "wcr", "active_power_factor", "epsilon_work", "project_discount_rate", "tax_rate",
            "datacenter_firm_revenue_per_mwh_it", "wind_turbine_cost", "solar_PV_cost",
            "battery_energy_cost", "battery_depth_of_discharge", "battery_charge_efficiency")
    for key in keys:
        values = [str(r["settings"].get(key, "UNKNOWN")) for r in relevant]
        if len(set(values)) > 1:
            comparable = False
            notes.append(f"Saved assumption differs: {key}.")
    if valid.reliability_target.nunique() < 2:
        notes.append("All available reliability targets are equal: no reliability trend can be inferred.")
    title = "Saved reliability scenarios" if comparable else "Selected runs (other assumptions also vary)"
    target = 100*valid.reliability_target

    def scatter(ax, key, label, color, factor=1, marker="o"):
        if key in valid:
            ax.scatter(target, factor*pd.to_numeric(valid[key], errors="coerce"),
                       color=COLORS[color], label=label, marker=marker, s=48)
        ax.set_xlabel("Requested firm reliability target [%]")
        if np.isfinite(target).any():
            margin = max(.01, .05*(target.max()-target.min()))
            ax.set_xlim(max(0, target.min()-margin), min(100, target.max()+margin))

    specs = [
        ("comparison_overplanting_reliability", [("overplanting", "Renewable overplanting", "renewable", 1)], "(Wind + PV AC) / reference facility demand [-]"),
        ("comparison_renewable_capacity_reliability", [("wind_MW", "Wind", "wind", 1), ("pv_MW", "PV AC", "pv", 1)], "Installed renewable capacity [MW]"),
        ("comparison_hpp_capex_reliability", [("CAPEX_hpp", "HPP initial CAPEX", "renewable", 1e-6)], "HPP initial CAPEX [million EUR]"),
        ("comparison_objective_reliability", [(OBJECTIVE, "Validated final objective", "wind", 1)], OBJECTIVE_LABEL),
    ]
    for filename, series, ylabel in specs:
        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        for key, label, color, factor in series:
            scatter(ax, key, label, color, factor)
        ax.set(ylabel=ylabel, title=title); ax.legend()
        save(fig, out, filename)
    fig, axes = plt.subplots(2, 1, figsize=(8, 7), layout="constrained", sharex=True)
    scatter(axes[0], "battery_MW", "Battery power", "battery")
    scatter(axes[1], "battery_MWh", "Nominal battery energy", "battery", marker="s")
    axes[0].set(ylabel="Battery power [MW]", title=title)
    axes[1].set_ylabel("Nominal battery energy [MWh]")
    save(fig, out, "comparison_storage_reliability")
    fig, axes = plt.subplots(2, 1, figsize=(8, 7), layout="constrained", sharex=True)
    scatter(axes[0], "achieved_reliability", "Achieved firm reliability", "wind", 100)
    axes[0].scatter(target, target, color="black", marker="x", s=50, label="Requested target")
    axes[0].set(ylabel="Firm reliability [%]", title=title); axes[0].legend()
    scatter(axes[1], "LOLH", "Actual failed hours", "unmet")
    axes[1].set_ylabel("LOLH [hours/year]")
    save(fig, out, "comparison_target_achieved_reliability")
    notes.append("Scenario plots use observed points only; duplicate targets are neither averaged nor interpolated. See summary.csv for scenario identities.")
    return notes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dirs", nargs="+", required=True)
    parser.add_argument("--labels", nargs="+", help="One concise scenario label per run")
    parser.add_argument("--output-dir", help="Output root; creates a new timestamped subfolder")
    args = parser.parse_args()
    if args.labels and len(args.labels) != len(args.run_dirs):
        parser.error("--labels must have one label per run")
    style()
    runs = [load_run(p, label) for p, label in zip(args.run_dirs, args.labels or [None]*len(args.run_dirs))]
    out = new_output(override=args.output_dir, name="part1_comparison")
    manifest(out, runs, comparison_plots(runs, out))


if __name__ == "__main__":
    main()
