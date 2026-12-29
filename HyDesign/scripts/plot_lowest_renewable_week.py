"""Plot the lowest-generation rolling week from a saved, validated dispatch.

No EMS or sizing is rerun. Pass a job folder (containing one run), or a run
folder, and the original weather CSV to recover the hourly timestamps.
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--weather", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    runs = list(args.run.rglob("hourly_joint_hpp_dc_sizing.csv"))
    if len(runs) != 1:
        raise ValueError("Pass a folder containing exactly one saved hourly dispatch")
    run = runs[0].parent
    result = json.loads((run / "result.json").read_text(encoding="utf-8"))
    best = result["best"]
    configuration = json.loads((run / "configuration.json").read_text(encoding="utf-8"))
    depth_of_discharge = float(configuration["physical_inputs"]["battery_depth_of_discharge"])
    battery_capacity_mwh = float(best["design"][9] * best["design"][10])
    minimum_energy_mwh = (1 - depth_of_discharge) * battery_capacity_mwh
    if not best["physical_validation_passed"]:
        raise ValueError("The saved final design has not passed physical validation")
    hourly = pd.read_csv(runs[0])
    soc = np.load(run / "soc_joint_hpp_dc_sizing.npy")
    times = pd.read_csv(args.weather, index_col=0, parse_dates=True).index
    if (len(times) != len(hourly) or len(soc) != len(hourly) + 1
            or not isinstance(times, pd.DatetimeIndex)
            or times.hasnans or not times.is_unique
            or not np.all(np.diff(times.values) == np.timedelta64(1, "h"))):
        raise ValueError("Weather timestamps and saved dispatch must match hourly")
    if not np.isfinite(hourly.to_numpy()).all() or not np.isfinite(soc).all():
        raise ValueError("Nonfinite saved results")

    # The common bus does not identify wind/PV shares of battery charging or
    # direct consumption. Keep direct renewables combined; do not invent them.
    direct = hourly.served_facility_mw - hourly.discharge_mw
    renewable = hourly.wind_mw + hourly.pv_mw
    np.testing.assert_allclose(renewable, hourly.renewable_available_mw, atol=1e-6, rtol=0)
    np.testing.assert_allclose(direct, renewable - hourly.charge_mw - hourly.curtailment_mw,
                               atol=1e-6, rtol=0)
    np.testing.assert_allclose(hourly.served_facility_mw + hourly.unserved_facility_mw,
                               hourly.facility_load_mw, atol=1e-6, rtol=0)
    if direct.min() < -1e-6 or np.any((hourly.charge_mw > 1e-6) & (hourly.discharge_mw > 1e-6)):
        raise ValueError("Cannot attribute battery discharge entirely to facility supply")

    # Select every contiguous 168-hour window, rather than calendar weeks.
    end = int(renewable.rolling(168).sum().idxmin()) + 1
    start = end - 168
    week = hourly.iloc[start:end].copy()
    week.insert(0, "timestamp", times[start:end])
    week.insert(1, "simulation_hour_zero_based", np.arange(start, end))
    week["direct_renewable_to_facility_mw"] = np.maximum(direct.iloc[start:end], 0)
    week["soc_start_mwh"] = soc[start:end]
    week["soc_end_mwh"] = soc[start + 1:end + 1]
    epsilon = float(best["metrics"].get("epsilon_mw", 1e-3))
    work_eps = best["metrics"].get("epsilon_work")
    week["failed_hour"] = (week.unserved_facility_mw > epsilon if work_eps is None
                           else week.unserved_firm_it_mw > work_eps)
    demand = float(week.facility_load_mw.sum())
    supplied = float(week.served_facility_mw.sum())
    direct_energy = float(week.direct_renewable_to_facility_mw.sum())
    battery_energy = float(week.discharge_mw.sum())
    summary = {
        "source_run": str(run.resolve()),
        "weather_file": str(args.weather.resolve()),
        "selection": "Minimum available wind plus PV energy over any consecutive 168 hours",
        "start_inclusive": str(times[start]),
        "end_exclusive": str(times[end - 1] + pd.Timedelta(hours=1)),
        "start_hour_zero_based": start,
        "end_hour_exclusive_zero_based": end,
        "hours": 168,
        "wind_available_mwh": float(week.wind_mw.sum()),
        "pv_available_mwh": float(week.pv_mw.sum()),
        "renewable_available_mwh": float(week.renewable_available_mw.sum()),
        "facility_demand_mwh": demand,
        "served_facility_mwh": supplied,
        "direct_renewable_to_facility_mwh": direct_energy,
        "battery_to_facility_mwh": battery_energy,
        "battery_charge_mwh": float(week.charge_mw.sum()),
        "curtailment_mwh": float(week.curtailment_mw.sum()),
        "eens_mwh": float(week.unserved_facility_mw.sum()),
        "lolh": int(week.failed_hour.sum()),
        "firm_reliability": float(1 - week.failed_hour.mean()),
        "epsilon_mw": epsilon, "epsilon_work": work_eps,
        "soc_start_mwh": float(soc[start]),
        "soc_end_mwh": float(soc[end]),
        "battery_depth_of_discharge": depth_of_discharge,
        "battery_minimum_energy_mwh": minimum_energy_mwh,
        "direct_share_of_supplied_energy": direct_energy / supplied if supplied else None,
        "battery_share_of_supplied_energy": battery_energy / supplied if supplied else None,
        "saved_physical_validation_passed": True,
        "plotted_bus_balance_checked": True,
        "allocation_note": "Direct wind and PV are combined because the common-bus dispatch does not distinguish their allocation. Battery discharge can include energy stored before this week.",
    }

    edges = times[start:end].append(pd.DatetimeIndex([times[end - 1] + pd.Timedelta(hours=1)]))

    def stepped(values):
        values = np.asarray(values)
        return np.r_[values, values[-1]]

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1.25, .85]})
    axes[0].stackplot(edges, stepped(week.wind_mw), stepped(week.pv_mw), step="post",
                      labels=["Available wind", "Available PV"], colors=["#4899ad", "#efbf50"], alpha=.9)
    axes[0].step(edges, stepped(week.facility_load_mw), where="post", color="#222222",
                 linestyle="--", linewidth=1.4, label="Facility demand")
    axes[0].set_ylabel("Available power [MW]")
    axes[0].legend(loc="upper right", ncol=3)
    axes[0].set_title("Renewable generation before curtailment", loc="left", fontsize=11)

    axes[1].stackplot(edges, stepped(week.direct_renewable_to_facility_mw),
                      stepped(week.discharge_mw), stepped(week.unserved_facility_mw), step="post",
                      labels=["Direct wind + PV supply", "Battery discharge", "Unserved demand"],
                      colors=["#399b83", "#6669ad", "#db655a"], alpha=.92)
    axes[1].step(edges, stepped(week.facility_load_mw), where="post", color="#222222",
                 linestyle="--", linewidth=1.2)
    axes[1].set_ylim(0, week.facility_load_mw.max() * 1.24)
    axes[1].set_ylabel("Facility supply [MW]")
    axes[1].legend(loc="upper right", ncol=3)
    axes[1].set_title(
        f"Data-center supply | Direct renewables: {direct_energy:,.0f} MWh | "
        f"Battery: {battery_energy:,.0f} MWh | Unserved: {summary['eens_mwh']:,.0f} MWh",
        loc="left", fontsize=11)

    axes[2].plot(edges, soc[start:end + 1], color="#6669ad", linewidth=1.7)
    axes[2].fill_between(edges, soc[start:end + 1], color="#6669ad", alpha=.15)
    axes[2].axhline(minimum_energy_mwh, color="#b64b36", linestyle="--", linewidth=1.5,
                       label=f"Minimum: {minimum_energy_mwh:,.2f} MWh "
                             f"({1 - depth_of_discharge:.0%} SOC; {depth_of_discharge:.0%} DoD)")
    axes[2].legend(loc="upper right")
    axes[2].set_ylim(bottom=0)
    axes[2].set_ylabel("Stored energy [MWh]")
    axes[2].set_title("Battery energy at hourly boundaries (including energy carried into the week)",
                       loc="left", fontsize=11)
    axes[2].xaxis.set_major_locator(mdates.DayLocator())
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%a\n%d %b"))
    axes[2].set_xlim(edges[0], edges[-1])
    axes[2].set_xlabel("Saved weather-year timestamps")
    for ax in axes:
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    job = run.parent.name
    fig.suptitle(
        f"Lowest-renewable-generation week | {job}\n"
        f"{edges[0]:%d %b %Y %H:%M} to {edges[-1]:%d %b %Y %H:%M} | "
        f"{week.facility_load_mw.iloc[0]:.2f} MW facility demand | "
        f"{summary['lolh']} failed hours / 168",
        fontsize=14, y=.98)
    fig.tight_layout(rect=(0, 0, 1, .93), h_pad=1.7)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ")
    output = args.output_root / f"{job}_lowest_renewable_week_{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    for extension in ("png", "pdf"):
        fig.savefig(output / f"lowest_renewable_week.{extension}", dpi=180, bbox_inches="tight")
    plt.close(fig)
    week.to_csv(output / "selected_week.csv", index=False)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"output_directory": str(output.resolve()), **summary}, indent=2))


if __name__ == "__main__":
    main()
