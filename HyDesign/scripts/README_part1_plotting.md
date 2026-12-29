# Part 1 plots from saved optimization results

Run these commands from `MSc Modelling` with the HyDesign Python environment
active (for example `conda activate hydesign_clean`). On HPC the same scripts
work with Linux paths. No command below starts an optimization, EMS solve or
financial recalculation.

```bash
python HyDesign/scripts/plot_part1_single_run.py --run-dir "results/optimization/wind140_screening/job_30500981" --label "Wind 140 MW reference"

python HyDesign/scripts/plot_part1_compare_runs.py --run-dirs "results/optimization/wind140_screening/job_30500981" "results/optimization/wind140_screening/job_30500982" --labels "Run A" "Run B"
```

Pass the actual run directory, its `result.json`, or a job folder containing
exactly one result. A multi-run batch must be supplied as individual run paths;
the scripts never silently choose the latest/best run. For long Windows paths,
prefer the exact run directory over a large parent folder.

Optional arguments:

- `--output-dir figures/my_part1_study`: relative to outer `results/`, or use an
  absolute destination. Each invocation creates a timestamped subfolder and
  leaves previous reports untouched. `HYDESIGN_RESULTS_DIR` changes the default
  results root on HPC.
- Single run: `--weather HyDesign/hydesign/examples/Europe/GWA2/input_ts_Denmark_good_solar.csv`
  supplies calendar timestamps. Use the actual matching saved weather input;
  matching length/spacing is checked but does not prove its provenance. Without
  this option, figures use simulation hours instead of inventing dates.
- `--label` / `--labels`: concise scenario names retained in summary tables and
  comparison plots. Source paths and result hashes are always in the manifest.

By default single-run outputs go to `<run>/figures/part1_single_<timestamp>/`;
comparisons go to `results/figures/part1/part1_comparison_<timestamp>/`.
Figures are saved as both 250 dpi PNG and vector PDF. Each report includes
`summary.csv` and `plot_manifest.json`, documenting sources and skipped plots.

## Figures and research interpretation

| File stem | Saved inputs | Purpose |
| --- | --- | --- |
| `01_objective_progress_time` | `evaluations.csv` | Search diagnostics: feasible lifetime objective and best so far, ordered by elapsed time. |
| `02_objective_progress_eval` | `evaluations.csv` | Search diagnostics versus recorded evaluation index (not necessarily parallel completion order). |
| `03_design_space_objective` | History and final `result.json` | Feasible design trade-offs; fixed variables are omitted/replaced, final recovered design shown as a star. |
| `03_design_space_objective_zoom_1p5_2p0` | Same as the full-range design-space plot | Additional view with NPV/PV(CAPEX) limited to 1.5-2.0; identical data and horizontal limits. Points/stars outside this range are clipped, not changed. |
| `04_worst_week_dispatch` | Final dispatch and SOC | Why reliable inflexible load needs overbuilding/storage. Select the rolling 168 hours with most failures, then largest EENS; earliest exact tie. Includes minimum SOC energy. |
| `05_power_duration_curve` | Final hourly dispatch | Intermittency and generation relative to facility demand; curves are independently sorted, not chronological. |
| `06_annual_energy_balance` | Final hourly dispatch | Generation, direct supply, battery flows, curtailment and shortage. Bars are separate flow quantities, not additive shares. |
| `07_cost_breakdown` | `cost_breakdown.csv`, final saved economics | Initial investment and annual operating costs on separate axes; lifetime NPV, IRR and annual revenue annotations. |
| `08_optimal_system_capacity` | Independently recovered final design | Power capacities, renewable overplanting, battery energy/duration and achieved/target reliability. |
| `09_it_capacity_performance` (when available) | History, final result | Part 1B/DC-capacity diagnostics. Also works on joint runs, but then other capacities vary too; it is not a controlled DC-only sensitivity. |

Comparison figures include `comparison_objective`, `comparison_capacities`,
`comparison_overplanting_reliability`, `comparison_renewable_capacity_reliability`,
`comparison_storage_reliability`, `comparison_hpp_capex_reliability`,
`comparison_objective_reliability` and `comparison_target_achieved_reliability`.
They address how required reliability relates to infrastructure and economics.
The scenario x-axis is **requested** reliability; achieved reliability and LOLH
are explicitly separate outputs. Missing values are not interpolated. Duplicate
targets are separate observations, not averaged or treated as a trend.

## Definitions and safeguards

- Objective is the saved, unpenalized `NPV_over_PV_CAPEX_system`. Do not substitute
  annual value, NPV/initial CAPEX or the penalized EGO score when it is missing.
  Older workflows without lifetime finance skip those diagnostic plots.
- Final scientific figures require saved independent recovery, physical
  validation and outer feasibility. The scripts do not select a different
  candidate from the evaluation table. Search points require recorded physical
  validation and `FEASIBLE` status; their validation stage differs from final
  independent recovery. No claim of global optimality is made.
- Prefer the checksum-verified final NPZ dispatch. If it is unavailable after
  moving runs, use the saved final hourly CSV and SOC NPY, check physical
  constraints with the existing validator, and match saved final service metrics.
  Corrupted balances raise an error; incomplete dispatch data skip affected plots.
- Reuse `load_joint_hpp_dc_sizing(..., save_figures=False)`, path resolution and
  the existing `firm_load_metrics` / `validate_dispatch`. The previous weekly
  plot was a monolithic command, so the new script retains its AC-bus accounting
  and colors without calling its different minimum-generation week selection.
- For revised runs the denominator for both overplanting and storage is reference
  facility demand `PUE * active_power_factor * wcr * installed_IT` [MW]. Divide
  installed wind plus PV AC [MW] or nominal battery energy `b_P * b_E_h` [MWh]
  by this demand. The resulting storage hours exclude DoD and conversion losses.
  Archived runs without the new reference field keep their original facility
  demand denominator. `nominal_facility_MW` records installed capacity separately.
- Count firm failures directly from lost computational work above `epsilon_work`
  when supplied. Older records retain the original facility-MW threshold. EENS,
  delivered LCOE and electrical plots use physical MWh or MW. The duration curve
  distinguishes IT and facility electricity when actual IT power is available.
- Direct renewable supply = served facility power minus battery discharge.
  Wind and PV shares of direct supply/charging cannot be recovered individually
  from the common-bus dispatch, so they remain combined. Charge and discharge
  bars must not be added as extra renewable supply. Their difference over the
  cyclic year includes battery conversion losses.
- The saved time step is hourly. Reports call the flows annual only for 8,760
  observations; shorter archives are explicitly labelled by their saved horizon.
  No annual extrapolation or new assumptions are applied.
- Cost plots use saved raw initial CAPEX and OPEX. Wind OPEX can include variable
  O&M, so it is labelled total annual OPEX, not fixed OPEX. Aggregate DC OPEX is
  not arbitrarily split between facility and IT. Replacement expenditure is not
  added to the initial CAPEX bars; it remains in the existing lifetime finance.
- For controlled Part 1A comparisons, hold DC size, weather, economics and all
  non-scenario settings constant. The comparison script flags several major
  inconsistencies; this is not an exhaustive equivalence check. Same-target
  pilot runs or joint-sizing runs must not be interpreted as a fixed-DC
  reliability sweep. Summary tables retain the actual final capacities.

Supported primary archive: the current joint financial runner, including fixed
IT/HPP-variable configurations and fixed-HPP/IT-variable configurations. Earlier
standalone DC-sizing formats without this recovered-result metadata are not
silently treated as validated final designs. Missing histories, lifetime metrics
or dispatch data are reported; they are not fabricated.

## Validation

Focused tests: `python HyDesign/hydesign/tests/test_part1_plotting.py` (standard-library unittest).
They cover week-selection priority/tolerance, overplanting units, validation
gating, corrupted/missing dispatch data, null financial metrics, output formats
and separation of requested/achieved reliability. These tests use explicitly
synthetic saved fixtures, not optimizations.
Fixtures are kept separately in ignored `results/figures/part1_validation/unit_tests/`.

The scripts were also exercised on existing wind-140 runs `job_30500981`,
`job_30500982`, `job_30500983`, and the saved fixed-IT 25 MW case
`20261128_195034Z_f7edc0ad_joint_hpp_dc_sizing`. Test figures are under
`results/figures/part1_validation/`. These are workflow checks, not newly
optimized research cases or a multi-target reliability experiment.
