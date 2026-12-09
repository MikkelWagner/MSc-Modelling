# Implementation: consolidation of the MSc thesis HyDesign framework

Implementation: 2026-12-08. Final HPC validation documented: 2026-12-09. Branch: `clean_up`.

## Outcome

The active thesis workflow now uses one maximum-reliability EMS (including its OpenMDAO interface), one physical assembly, one joint economic adapter and one native sizing runner. Fixed/design flags select fixed-system evaluation, HPP-only sizing, DC-only sizing or joint sizing.

The approved retired methodologies have been removed from the active source tree. No archive/legacy source directory or backup Python copies were created. Historical implementations remain in Git.

Original HyDesign files, native EGO, the optional EI algorithm, operational equations, costs, financial calculations, objective/penalty settings, production YAML and design bounds are unchanged. The only numerical-comparison adjustment is in saved-assembly **replay validation**, described below; dispatch feasibility and physical-validation tolerances are unchanged.

## 1. Recoverable pre-cleanup checkpoint

Complete checkpoint: `88ee0e5a8644f371a2c516321a70a1286d581e3e`.

[View the checkpoint on GitHub](https://github.com/MikkelWagner/MSc-Modelling/tree/88ee0e5a8644f371a2c516321a70a1286d581e3e).

The branch was verified as `clean_up`. Before cleanup, tracked files were clean and eight reviewed untracked context/report/plotting files were staged explicitly: AGENTS, the thesis direction PDF, investigation report, plotting README, three plotting scripts and their tests. Generated results, weather datasets and ignored files were not staged.

The checkpoint was committed and pushed to `origin/clean_up`. A separate `git ls-remote` verified the exact hash on GitHub before deletion. Git used the Windows certificate store for the push, with certificate verification enabled. No force push, history rewrite, new branch or merge was performed.

The cleanup was committed and pushed on `clean_up` as `66fb650432f57ffbf46263672051dceb934d20c9` after local validation. The subsequent DTU HPC comparison below passed, and the user approved the cleaned framework as the inflexible baseline. The previous checkpoint remains the recovery point for the complete pre-cleanup framework. The user will perform the merge; no merge is part of this final documentation update.

## 2. Final architecture

```text
Financial sizing notebook / fixed evaluation / reliability sweep
                            |
          sizing_native_joint_hpp_dc_sizing.py
          configuration, bounded phases, histories, batches
                            |
              any design variables?
                /                    \
           yes: EGO               no: one evaluation
      native Parallel_EGO           |
      optional Parallel_EGO_ei      |
                \                    /
      hpp_assembly_simple_datacenter_joint_hpp_dc_sizing.py
      load synchronization, economic objective, penalty, checkpoint
                            |
      hpp_assembly_simple_datacenter_with_hpp_cost_max_reliability.py
                 native OpenMDAO hpp_base structure
                            |
          native weather / wind / PV generation
                            |
          ems_simple_datacenter_max_reliability.py
          physical constraints + CPLEX + OpenMDAO interface
                            |
          metrics_simple_datacenter.py: physical checks / hourly reliability
                            |
          native HPP costs + custom HPP/DC annualized reporting
                            |
          finance_simple_datacenter.py: raw costs -> lifetime finance
                            |
          saved-dispatch independent recovery, selected objective
                            |
          result/config/history/dispatch/cashflows -> existing plots
```

Supporting modules have narrow responsibilities:

- `simple_datacenter_sizing_utils.py`: HPP design-vector order, common configuration checks, physical input preparation and atomic JSON publication.
- `thesis_paths.py`: result roots, relocation and long Windows paths.
- `process_control_graded_max_reliability.py`: portable process containment and deadlines. Its established name is retained for compatibility; no graded-search algorithm remains.
- `tests/simple_datacenter_fixtures.py`: shared balanced-dispatch fixtures that previously lived in a retired runner's tests.

The primary EMS no longer imports any previous custom EMS. The retained assembly/runner no longer import retired custom assemblies or runners. There is no new optimizer, registry or inheritance framework.

## 3. Transferred functionality

| Previous owner | Functionality | New owner |
| --- | --- | --- |
| `ems_simple_datacenter.py` | `ems_cplex_constraints_simple_datacenter`, `ems_cplex_results_simple_datacenter` | `ems_simple_datacenter_max_reliability.py` |
| `ems_simple_datacenter_comp_max_reliability.py` | Solver-interface class and `ComponentWrapper` class | Same primary EMS file |
| Earlier base assembly | `VARIABLE_NAMES`, `CAPACITY_VARIABLES`, `write_json_atomic` | `simple_datacenter_sizing_utils.py` |
| Earlier base assembly | `annual_cost_bound` | `costs/cost_simple_hpp_with_hpp_cost.py` |
| Earlier fixed-LCoE runner | `annual_cost_from_dispatch` | Same HPP cost module |
| Earlier maximum-reliability adapter | `validate_result` | `metrics_simple_datacenter.py` |
| Graded adapter | `reliability_assessment` | Same metrics module |
| Earlier base assembly | `rejected_status` | Same metrics module |
| Earlier joint adapter | `IT_NAME`, `DC_COST_PARAMETERS`, `validate_it_variable` | Current joint economic adapter |
| Earlier native runner | `ROOT`, `NATIVE_SETTINGS`, `read_configuration`, HPP-domain configuration checks, `physical_inputs` | Sizing utilities |
| Earlier native runner | `_output_path` | `thesis_paths.py` |
| Earlier native-runner tests | `scratch_directory`, `physical_result` | Neutral test fixtures |

The common configuration helper no longer validates the retired HPP-only cost/LCoE objective selector. The joint runner already supplies and selects its own objective; its supported modes, defaults and returned effective configuration are preserved. No obsolete LCoE search/scoring implementation was carried over merely to support configuration parsing.

The shared physical builder's signature and equations were transferred intact, including its existing optional arguments. The public maximum-reliability path still calls it with the minimum-reliability cap disabled and adds its own failed-hour objective. Retaining those shared function arguments does not retain the old EMS/search workflow.

Raw lifetime cost reconstruction in finance and annualized HPP-cost reconstruction remain distinct responsibilities. Existing calculations were moved or imported, not replaced with a new accounting formula.

## 4. Four supported configurations and notebooks

| Configuration | HPP capacity flags | IT capacity flag | Execution |
| --- | --- | --- | --- |
| Fixed HPP, fixed DC | Fixed | Fixed | Direct model evaluation, saving and independent recovery; no EGO |
| Fixed DC, optimized HPP | Design as requested | Fixed | Native EGO over selected HPP dimensions |
| Fixed HPP, optimized DC | Fixed | Design | Native EGO over IT capacity |
| Joint HPP/DC sizing | Design as requested | Design | Native EGO over the combined vector |

Facility demand remains IT capacity multiplied by PUE. The vector order and `b_E = b_P * b_E_h` convention are unchanged.

Retained notebook workflows:

- `simple_datacenter_joint_hpp_dc_financial_sizing.ipynb`: existing main financial/batch/load workflow; explanatory text now identifies the four fixed/design configurations. Its production settings were not changed.
- `simple_datacenter_fixed_16mw_reliability_sweep.ipynb`: retained unchanged, including its explicit annual-value/rational-penalty experiment. Cleanup did not silently change it to the ratio objective.
- `simple_datacenter_finance_validation.ipynb`: imports updated; reference now points to the available saved EUR 800/MWh IT, 99.9% HPC job `30473035`. Stale outputs were cleared. The previous local reference directory was unavailable. The new reference is a different saved design, not an assertion that it reproduces the old reference's absolute NPV.
- **New:** `simple_datacenter_fixed_evaluation.ipynb`: short configuration -> all-fixed runner -> results/load workflow using the current method. It explicitly explains that below-target candidates remain in history but are not accepted as a feasible best result.

The retired `simple_datacenter.ipynb` was not silently converted from its earlier EMS formulation. Its source is in the checkpoint; the new fixed-evaluation notebook clearly identifies the current method.

## 5. Counts

Counts exclude native HyDesign files, generated artifacts and ignored source snapshots.

| Component | Before | After |
| --- | ---: | ---: |
| Assemblies/adapters | 14 | 2 |
| EMS/interfaces | 6 | 1 |
| Cost modules | 2 | 2 |
| Finance | 1 | 1 |
| Sizing runners/controllers | 12 | 1 |
| Custom historical search | 1 | 0 |
| Optional EI driver | 1 | 1 |
| Metrics | 1 | 1 |
| Process control | 1 | 1 |
| Paths | 1 | 1 |
| Shared sizing utilities | 0 | 1 |
| Standalone scripts | 7 | 4 |
| Notebook licence utility | 1 | 0 |
| Test/support modules | 22 | 13 |
| **Custom Python total** | **70** | **29** |
| Custom notebooks | 19 | 4 |
| Custom YAML | 2 | 1 |

Deleted: 44 Python files, 16 notebooks and the retired Thijs parameter YAML (61 files). Added: one sizing utility, one test fixture module, one cleanup regression module and one fixed-evaluation notebook. Current tests include twelve test modules plus the shared fixture module.

## 6. Validation and results

### Baseline

The pre-change suite ran 113 tests. It reported one stale expectation and eight environment/path errors:

- A DC-cost test expected a 20-year facility lifetime; the production YAML already specifies 25. The test expectation now matches the unchanged YAML.
- Windows long paths and sandbox temporary-directory/process permissions caused test artifact and EI failures. Short test-only result roots and normal process permissions were used for validation. EI temporary artifacts now use the existing result-path helper rather than the source directory.
- These baseline failures were recorded before implementation, not attributed to the cleanup.

Logs: `results/code_cleanup_baseline_tests.log`.

### EMS construction and full-year before/after comparison

Reference: 20 x 5 MW wind, 180 MW PV AC, 25 MW / 200 MWh battery, 16 MW facility, PUE 1.15; 30-second CPLEX limit, one thread and seed zero. A test-specific 90% acceptance target was used for this parity fixture; no production reliability setting changed.

| Quantity | Before | After |
| --- | ---: | ---: |
| LOLH | 90 h | 90 h |
| Firm reliability | 98.97260274% | 98.97260274% |
| EENS | 1,221.153674 MWh | 1,221.153674 MWh |
| Delivered facility energy | 138,938.846326 MWh | 138,938.846326 MWh |
| Curtailment | 419,164.944239 MWh | 419,164.944239 MWh |
| Battery throughput | 29,274.102265 MWh | 29,274.102265 MWh |
| Solver status | Time-limit incumbent | Time-limit incumbent |
| Exact-service failed-hour bounds | 87–90 | 87–90 |

Every stored hourly generation, demand, supply, charging, discharging, curtailment and SOC array is **exactly equal**, with maximum absolute difference zero. Metrics, physical residuals and all recorded economics, including CAPEX/OPEX, NPV, ratios and IRR, are equal. Both results passed independent recovery. Maximum availability is **not certified** for this reference; identical incumbents are not presented as proven optima.

Small-case LP fingerprints, calibrated objectives and solver-parameter exports match before and after. Fourteen transferred/preserved function/class ASTs were checked against the checkpoint and are identical. These include the physical builder/extractor, primary calibration/solver/public dispatch functions, component wrapper, physical acceptance, reliability evidence and cost bound.

Artifacts: `results/code_cleanup_validation/before/`, `after/`, `comparison.json`, `source_audit.json`.

### Unit/regression coverage

The consolidated pre-deletion suite passed 130 tests. The post-deletion suite expanded to 133 tests. It passed 131 immediately; two tests still opened the retired joint notebook filename. Those tests were migrated to the retained financial notebook and both passed on rerun. No assertion about economics, feasibility or physical behavior was removed to accommodate a failed model result.

Transferred coverage includes hour-based reliability versus EENS, the epsilon boundary, longest-shortage duration, actual balanced-but-simultaneous battery operation rejection, native HPP costs/replacements and the combined EMS wrapper. Retired-method-only tests/benchmarks were removed. The process tests now use the current joint runner while retaining timeout, descendant cleanup and independent phase-budget checks.

Other coverage includes financial objectives and both supported penalty modes, invalid/below-target recovery, corrupted archives, native/optional EI behavior, IT-capacity sensitivity, delivered LCoE, backwards-compatible annualized-only result loading, saved figures and no-optimization load paths.

Logs: `code_cleanup_consolidation_tests_unsandboxed.log`, `code_cleanup_final_tests.log`, `code_cleanup_notebook_regression_tests.log` under `results/`. The logs retain the intermediate failures transparently.

### Saved-dispatch finance and plotting

- Local pre-cleanup dispatch replay through the consolidated OpenMDAO assembly passed, including every scalar/vector finance output, unchanged dispatch and SOC.
- Saved HPC job `30473035` passed physical validation and standalone financial reconstruction: 8 failed hours, 99.9086758% reliability, EENS 390.277318 MWh.
- The complete updated finance-validation notebook executed successfully without CPLEX or EGO.
- Its EUR 800/MWh IT reference reports initial system CAPEX EUR 1,611.922035 million, NPV EUR 537.660893 million, PV(CAPEX) EUR 2,931.976604 million, NPV/PV(CAPEX) 0.1833783028 and IRR 10.8573293%.
- Part 1 figures were regenerated from the same saved HPC job, including the full/zoom design-space figures, capacities, costs and dispatch plots, without optimization.

**Replay comparison adjustment:** recomputing native wind on Windows from a Linux/HPC run differed by at most `1.27897692e-13 MW`. The replay callback already accepted generation with `atol=1e-8, rtol=1e-10`, but a later duplicate check required bitwise equality. That later check now uses the same existing tolerance for wind, PV and combined available generation only. Archived dispatch arrays and SOC still require exact equality; the strict physical validator is unchanged. This is a validation portability correction, not a new physical allowance or financial change.

Artifacts: `results/code_cleanup_validation/finance_notebook.json`, `local_saved_assembly_replay.json`, `finance_replay_summary.json`, and `results/figures/code_cleanup_validation/part1_single_20261208_123821_458684Z/`.

### Short configuration smoke tests

| Mode | Evaluations | Search/direct-evaluation time | Termination | Final LOLH | Achieved reliability | Independent physical/reliability recovery |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| fixed | 1 | 15.73 s | FIXED_DESIGN_EVALUATED | 90 | 98.972603% | Passed |
| hpp | 7 | 90.00 s | TIME_LIMIT | 60 | 99.315068% | Passed |
| dc | 7 | 90.00 s | TIME_LIMIT | 94 | 98.926941% | Passed |
| joint | 8 | 90.00 s | TIME_LIMIT | 47 | 99.463470% | Passed |

Artifacts: `results/code_cleanup_validation/four_mode_summary.json`, `smoke_configurations/` and `smoke_configurations_doe8/`. All four have an independently validated feasible best result. The bounded sizing runs exercise candidate evaluation and timeout recovery; they do not establish convergence or completion of a surrogate-refinement iteration. Native surrogate/EI behavior is also covered by the retained toy-model regression tests.

These are wiring/recovery checks, not research sizing results. They use explicit test-only narrow capacity domains, a 70% acceptance target, five-second EMS solves, one process, one requested EGO iteration and a 90-second search ceiling. Production defaults, objectives, reliability and bounds are not edited.

The first HPP smoke used four DOE points and exposed the native SMT minimum-training-data requirement (at least five points for that case). Its valid checkpoints were recovered, but the test correctly rejected the native search error. The smoke harness was corrected to eight DOE points; no native optimizer code or production setting was changed. That failed first attempt remains saved.

### Final combined regression and fixed-16-MW HPC validation

On 2026-12-08, all **133 regression tests passed together in one invocation**, in **115.053 seconds**, across the twelve retained test modules. This supersedes the earlier split test/rerun result above. Test-only short output paths and normal Windows process permissions were used; production settings were unchanged.

The latest downloaded reference was `results/optimization/fixed_dc16_screening/job_30655216/20261208_130548Z_3c1a0473_joint_hpp_dc_sizing/`. Its final independently validated design has 16 MW facility demand, PUE 1.15, 14 x 5 MW wind turbines, 98.8383544922 MW PV AC and a 26.1266 MW / 795.928057848 MWh battery (30.46428 h). The reliability target is 99.9%, allowing eight failed hours. All local checks used the saved effective physical and financial configuration, with local input/output paths rebased and only the optional second EMS time limit overridden. No full sizing optimization was run.

| Quantity | Saved HPC | Cleaned assembly, archived dispatch | Cleaned fresh 30 s | Cleaned fresh 60 s |
| --- | ---: | ---: | ---: | ---: |
| LOLH [h/year] | 7 | 7 | 7 | 7 |
| Firm reliability [%] | 99.920091 | 99.920091 | 99.920091 | 99.920091 |
| EENS [MWh/year] | 109.670542 | 109.670542 | 107.617399 | 107.617399 |
| Delivered facility energy [MWh/year] | 140050.329458 | 140050.329458 | 140052.382601 | 140052.382601 |
| Curtailment [MWh/year] | 214131.802665 | 214131.802665 | 214131.802665 | 214131.802665 |
| Battery throughput [MWh/year] | 44234.463678 | 44234.463678 | 44207.186197 | 44207.186197 |
| Initial system CAPEX [MEUR] | 499.610358 | 499.610358 | 499.610358 | 499.610358 |
| Annualized HPP cost [MEUR/year] | 15.394991 | 15.394991 | 15.394991 | 15.394991 |
| Annualized DC cost [MEUR/year] | 68.177497 | 68.177497 | 68.177497 | 68.177497 |
| DC revenue [MEUR/year] | 97.426316 | 97.426316 | 97.427744 | 97.427744 |
| Net annual system value [MEUR/year] | 13.853829 | 13.853829 | 13.855257 | 13.855257 |
| System NPV [MEUR] | 163.086073 | 163.086073 | 163.102717 | 163.102717 |
| NPV/PV(CAPEX) | 0.178951189 | 0.178951189 | 0.178969452 | 0.178969452 |
| Physical validation | Passed | Passed | Passed | Passed |

The current saved-result loader, independent recovery and finance reconstruction all passed. Every financial scalar and cash-flow vector matched the saved values within `rtol=1e-10, atol=1e-5`; the largest absolute financial difference was EUR `1.78814e-7`. Assembly replay preserved archived dispatch and SOC exactly. Recomputed generation differed by no more than `6.76e-14 MW`.

**Effective solver settings:** HPC search and recovery records both specify a 30-second EMS limit, one thread, EMS seed zero, relative MIP tolerance `1e-4`, unscaled absolute MIP tolerance `1e-6`, beta 0.25 and kappa 0.10. Simplex feasibility/optimality and MIP integrality tolerances remain `1e-9`. The absolute MIP tolerance is scaled internally with the candidate objective. Both local evaluations retained these settings except for the explicitly requested 60-second comparison. The saved 300-second recovery budget bounds independent checking of archived dispatch and finance; it did not run an additional EMS solve. The saved unrelated `sizing_time_limit_seconds: 60` is not the active EMS limit. The selected candidate's solver record and the recovered best record are identical.

**Dispatch differences:** HPC terminated optimal within tolerance in 0.971 s, with relative gap `2.369031e-7`; local 30/60-second runs terminated optimal with zero reported gap in 11.219/14.015 s. Neither local run reached its time limit, and their dispatch/SOC arrays are exactly identical to each other. All three have certified exact-service binary bounds of 7/7, with binary counts equal to epsilon-based LOLH; this certificate concerns the fixed design, not global EGO sizing optimality.

The fresh local objective `7.135438804379326` matches the HPC best bound `7.135438804379339` to roundoff, improving the accepted HPC objective by `1.690408073e-6`. Different shortage hours and battery schedules therefore close the remaining secondary-objective gap. Compared with HPC, seven served-power entries and 1761 SOC entries differ by more than `1e-6`; these are schedule differences, not simply dispatch roundoff. Local delivery increases by 2.053144 MWh/year, annual revenue/value by EUR 1428.274 and NPV by EUR 16644.509 (about 0.0102%), with unchanged capacities, costs, reliability and strict physical validation. This is consistent with solver/platform/numerical search and tolerance termination rather than a changed formulation. Local CPLEX is 22.2.0.0 on Windows; the downloaded HPC run does not record its CPLEX version, so precise version attribution remains unavailable.

Nine Part 1 figures (the eight standard plots plus the zoomed design-space plot) were regenerated as PNG/PDF from the **original independently validated HPC dispatch**, with CSV tables and provenance manifest. No historical run was overwritten. Final source review confirmed 25 preserved/transferred function/class ASTs unchanged (apart from removing one redundant cost-module self-import), no native-baseline file changes, no source changes during final validation and a passing `git diff --check`.

Final validation artifacts remain outside Git under `results/validation/cleanup_final_20261208_144414Z/`, including `regression_tests.log`, `comparison.csv`, `effective_solver_settings.json`, `solver_comparison.json`, `git_validation.json`, `validation_summary.txt` and `figures/part1_single_20261208_144904_887359Z/`. Original HPC file hashes were unchanged. No cleanup regression was identified; fresh cross-platform dispatch is not guaranteed to be bitwise reproducible.

### Final original-versus-cleaned DTU HPC comparison

The user completed and approved the HPC comparison, documented on 2026-12-09. The downloaded results and scheduler output were inspected read-only to confirm the final design, dispatch, finances, evaluation counts and matching-design comparisons. No new EMS solve or sizing optimization was run for this documentation update.

| Item | Original framework | Cleaned framework |
| --- | --- | --- |
| HPC job | `30655216` | `30658701` |
| Run directory under `results/optimization/fixed_dc16_screening/` | `job_30655216/20261208_130548Z_3c1a0473_joint_hpp_dc_sizing/` | `job_30658701/20261208_151315Z_e27765f4_joint_hpp_dc_sizing/` |
| Completed evaluations | 460 | 432 |
| Best-design evaluation index | 330 | 330 |
| Final NPV/PV(CAPEX) | 0.17895118869884388 | 0.17895118869884388 |
| Achieved firm reliability | 99.9200913242% | 99.9200913242% |
| LOLH | 7 h/year | 7 h/year |

Both runs used identical effective model/search settings: fixed 16 MW facility demand, 99.9% reliability target, `NPV_over_PV_CAPEX_system` objective, 1200-second outer budget, 30-second EMS limit, 16 parallel processes, 160 initial DOE samples and outer seed 1. The EMS used one thread and seed 0. The saved configuration dictionaries differ only in the output directory; production assumptions were not altered.

The final capacities are identical: 14 x 5 MW wind turbines (70 MW), 98.8383544922 MW PV AC, 26.1266 MW battery power and 795.928057848 MWh nominal battery energy (30.46428 h). Best-design metrics, economics and lifetime-finance structures agree exactly. Every archived hourly dispatch/generation array and the battery SOC array agree exactly, and `cashflows.csv` and `cost_breakdown.csv` are byte-identical. The original-HPC financial values in the preceding table therefore also describe the cleaned-HPC result.

All 160 initial DOE designs and their feasibility classifications agree. The 204 matching unique feasible designs have exactly identical economic objectives (maximum absolute difference zero). Parallel execution and independent feasible recovery completed successfully; the cleaned scheduler log reports successful completion and `VALIDATED_FEASIBLE_INCUMBENT`. It also records matching effective settings and identical native Parallel EGO source after line-ending normalization.

**Interpretation and limitations:** small differences remain in time-limited, below-target EMS evaluations. Such evaluations can return different valid incumbents, changing outer penalty scores and potentially subsequent surrogate-assisted search trajectories. A fixed wall-clock search budget also makes the number of completed evaluations sensitive to runtime and scheduling; 460 versus 432 evaluations does not establish a model regression or, by itself, a performance regression. The same final best feasible candidate in this experiment does not prove global sizing optimality, bitwise reproducibility of every candidate, or equivalence for all possible designs/weather/configurations. The earlier Windows-versus-HPC fresh-dispatch differences remain a separate cross-platform comparison and do not contradict the exact HPC-to-HPC final-result agreement here.

The consolidated maximum-reliability framework is approved as the validated inflexible baseline for the remaining thesis investigations. Workload flexibility is the next major development, with preservation of inflexible behavior and regression coverage required. No flexibility, model, solver-setting, economic-assumption or production-notebook changes were made to finalize this validation.

## 7. Results, compatibility and limitations

- The main joint module paths and Python child-module entry points are unchanged.
- Windows process-tree containment and separate search/recovery/reporting budgets passed tests.
- `HYDESIGN_RESULTS_DIR`, outer `results/`, timestamping, relocation fallback, archive checksums, evaluation CSVs and result schemas remain intact.
- Existing historical joint annualized-only and lifetime-finance runs still load; missing historical metrics are not fabricated. Current saved-data plots remain available without EMS/EGO.
- Retired-method source APIs and notebooks are intentionally no longer executable from the active branch. Their saved data are not deleted; reproducing their original search/EMS methodology requires the published checkpoint.
- No historical optimization data or essential input/weather files were moved or deleted.
- DTU HPC/Linux parallel sizing and independent recovery were validated by the user-run original/cleaned comparison above. No additional cluster job was launched for the final documentation update; external scheduler submission scripts remain outside this checkout.
- Full-year parity is one controlled reference, supported by synthetic/unit checks and archived replay, not an exhaustive equivalence proof over every possible design.
- Configuration-only keys for historical experiments remain in the shared YAML to avoid changing effective settings during structural cleanup. They do not select a retired search algorithm in the current runner.
- No workload flexibility, grid import, market dispatch or export-postprocessing implementation was added.

## 8. Retained custom Python files

Paths below are relative to the repository root.

- [HyDesign/hydesign/Parallel_EGO_ei.py](../hydesign/Parallel_EGO_ei.py): Optional updated-incumbent EI driver.
- [HyDesign/hydesign/assembly/hpp_assembly_simple_datacenter_joint_hpp_dc_sizing.py](../hydesign/assembly/hpp_assembly_simple_datacenter_joint_hpp_dc_sizing.py): Joint economic scalar adapter.
- [HyDesign/hydesign/assembly/hpp_assembly_simple_datacenter_with_hpp_cost_max_reliability.py](../hydesign/assembly/hpp_assembly_simple_datacenter_with_hpp_cost_max_reliability.py): Physical maximum-availability OpenMDAO assembly.
- [HyDesign/hydesign/costs/cost_simple_datacenter.py](../hydesign/costs/cost_simple_datacenter.py): DC raw and annualized costs.
- [HyDesign/hydesign/costs/cost_simple_hpp_with_hpp_cost.py](../hydesign/costs/cost_simple_hpp_with_hpp_cost.py): Native HPP cost annualization/replacements.
- [HyDesign/hydesign/ems/ems_simple_datacenter_max_reliability.py](../hydesign/ems/ems_simple_datacenter_max_reliability.py): Primary physical builder, maximum-availability CPLEX solver, result extraction and OpenMDAO interface.
- [HyDesign/hydesign/finance/finance_simple_datacenter.py](../hydesign/finance/finance_simple_datacenter.py): Integrated lifetime finance, delivered LCoE and replay validation.
- [HyDesign/hydesign/metrics_simple_datacenter.py](../hydesign/metrics_simple_datacenter.py): Hourly firm metrics and physical validator.
- [HyDesign/hydesign/process_control_graded_max_reliability.py](../hydesign/process_control_graded_max_reliability.py): Portable search/recovery/report process containment.
- [HyDesign/hydesign/simple_datacenter_sizing_utils.py](../hydesign/simple_datacenter_sizing_utils.py): Shared configuration, HPP vector definition, input forwarding and atomic JSON.
- [HyDesign/hydesign/sizing_native_joint_hpp_dc_sizing.py](../hydesign/sizing_native_joint_hpp_dc_sizing.py): Current joint financial EGO runner and reporting.
- [HyDesign/hydesign/tests/simple_datacenter_fixtures.py](../hydesign/tests/simple_datacenter_fixtures.py): Balanced full-year fixtures and controlled scratch directory for current tests.
- [HyDesign/hydesign/tests/test_code_cleanup_regression.py](../hydesign/tests/test_code_cleanup_regression.py): Formulation fingerprints, retained metrics/physics coverage, annual parity capture and opt-in four-mode smoke tests.
- [HyDesign/hydesign/tests/test_cost_simple_datacenter.py](../hydesign/tests/test_cost_simple_datacenter.py): DC-cost regression tests.
- [HyDesign/hydesign/tests/test_finance_simple_datacenter.py](../hydesign/tests/test_finance_simple_datacenter.py): Lifetime-finance regression/replay tests.
- [HyDesign/hydesign/tests/test_it_capacity_sensitivity.py](../hydesign/tests/test_it_capacity_sensitivity.py): IT sensitivity and delivered-LCoE tests.
- [HyDesign/hydesign/tests/test_linear_joint_penalty.py](../hydesign/tests/test_linear_joint_penalty.py): Linear joint-penalty regression tests.
- [HyDesign/hydesign/tests/test_native_joint_hpp_dc_sizing.py](../hydesign/tests/test_native_joint_hpp_dc_sizing.py): Primary joint financial model/recovery tests.
- [HyDesign/hydesign/tests/test_parallel_ego_ei.py](../hydesign/tests/test_parallel_ego_ei.py): Optional EI equivalence and parallel tests.
- [HyDesign/hydesign/tests/test_part1_plotting.py](../hydesign/tests/test_part1_plotting.py): Part 1 plotting checks.
- [HyDesign/hydesign/tests/test_simple_datacenter_max_reliability.py](../hydesign/tests/test_simple_datacenter_max_reliability.py): Current maximum-reliability synthetic, calibration, certificate and solver-status tests.
- [HyDesign/hydesign/tests/test_simple_datacenter_with_hpp_cost.py](../hydesign/tests/test_simple_datacenter_with_hpp_cost.py): Native HPP cost, shared-cost annualization and replacement regression tests.
- [HyDesign/hydesign/tests/test_thesis_paths.py](../hydesign/tests/test_thesis_paths.py): Portable paths/relocated-result regression tests.
- [HyDesign/hydesign/tests/test_timeout_graded_max_reliability.py](../hydesign/tests/test_timeout_graded_max_reliability.py): Current runner process deadlines, descendant cleanup and recovery/report containment.
- [HyDesign/hydesign/thesis_paths.py](../hydesign/thesis_paths.py): Portable output roots and legacy result-path resolver.
- [HyDesign/scripts/part1_plotting.py](../scripts/part1_plotting.py): Shared Part 1 saved-result loading/plot styling.
- [HyDesign/scripts/plot_lowest_renewable_week.py](../scripts/plot_lowest_renewable_week.py): Lowest-generation-week plot CLI.
- [HyDesign/scripts/plot_part1_compare_runs.py](../scripts/plot_part1_compare_runs.py): Part 1 multi-run comparison CLI.
- [HyDesign/scripts/plot_part1_single_run.py](../scripts/plot_part1_single_run.py): Part 1 single-run plot CLI.

## 9. Deleted files and rationale

Each file below is available at the published pre-cleanup checkpoint. No native file is in this list.

- `HyDesign/docs/notebooks/cplex_text.py` — Standalone development licence-check utility; no retained model caller; retired or superseded under the approved scope.
- `HyDesign/hydesign/assembly/hpp_assembly_simple_datacenter.py` — Legacy fixed-load energy-maximizing assembly; required primary helpers/coverage transferred before removal.
- `HyDesign/hydesign/assembly/hpp_assembly_simple_datacenter_hpp_sizing_base.py` — Original thesis native-EGO HPP scalar adapter; required primary helpers/coverage transferred before removal.
- `HyDesign/hydesign/assembly/hpp_assembly_simple_datacenter_hpp_sizing_base_max_reliability.py` — Fixed-load maximum-availability LCoE adapter; required primary helpers/coverage transferred before removal.
- `HyDesign/hydesign/assembly/hpp_assembly_simple_datacenter_hpp_sizing_graded_max_reliability.py` — Graded/cost-aware LCoE scoring adapter; required primary helpers/coverage transferred before removal.
- `HyDesign/hydesign/assembly/hpp_assembly_simple_datacenter_hpp_sizing_graded_max_reliability_backup.py` — Older graded adapter snapshot; retired or superseded under the approved scope.
- `HyDesign/hydesign/assembly/hpp_assembly_simple_datacenter_hpp_sizing_graded_max_reliability_cost_aware.py` — Separate cost-aware adapter snapshot; retired or superseded under the approved scope.
- `HyDesign/hydesign/assembly/hpp_assembly_simple_datacenter_hpp_sizing_target_slack_energy.py` — Target-slack EGO adapter; retired or superseded under the approved scope.
- `HyDesign/hydesign/assembly/hpp_assembly_simple_datacenter_joint_hpp_sizing_base.py` — Earlier joint annual-value adapter; required primary helpers/coverage transferred before removal.
- `HyDesign/hydesign/assembly/hpp_assembly_simple_datacenter_with_dc_cost.py` — Legacy fixed-load DC-economic assembly; required primary helpers/coverage transferred before removal.
- `HyDesign/hydesign/assembly/hpp_assembly_simple_datacenter_with_hpp_cost.py` — Legacy fixed-load HPP/DC annualized-cost assembly; required primary helpers/coverage transferred before removal.
- `HyDesign/hydesign/assembly/hpp_assembly_simple_datacenter_with_hpp_sizing.py` — Earlier budgeted fixed-DC HPP adapter; retired or superseded under the approved scope.
- `HyDesign/hydesign/assembly/hpp_assembly_thijs_validation.py` — Thijs constant-output benchmark assembly; retired or superseded under the approved scope.
- `HyDesign/hydesign/ems/ems_constant_thijs_validation.py` — Thijs-specific constant-output EMS; retired or superseded under the approved scope.
- `HyDesign/hydesign/ems/ems_simple_datacenter.py` — Earlier fixed/sized-load EMS and common constraints; required primary helpers/coverage transferred before removal.
- `HyDesign/hydesign/ems/ems_simple_datacenter_comp_max_reliability.py` — OpenMDAO wrapper transferred intact into the primary EMS; retired or superseded under the approved scope.
- `HyDesign/hydesign/ems/ems_simple_datacenter_comp_target_slack_energy.py` — Target-slack OpenMDAO interface; retired or superseded under the approved scope.
- `HyDesign/hydesign/ems/ems_simple_datacenter_target_slack_energy.py` — Target-slack/served-energy CPLEX dispatch; retired or superseded under the approved scope.
- `HyDesign/hydesign/search_simple_datacenter_with_hpp_sizing.py` — Feasibility-aware surrogate/refinement search; retired or superseded under the approved scope.
- `HyDesign/hydesign/sizing_native_hpp_sizing_base.py` — First native-EGO runner plus shared configuration/frontier helpers; required primary helpers/coverage transferred before removal.
- `HyDesign/hydesign/sizing_native_hpp_sizing_base_max_reliability.py` — Maximum-reliability fixed-HPP LCoE runner/recovery; required primary helpers/coverage transferred before removal.
- `HyDesign/hydesign/sizing_native_hpp_sizing_graded_max_reliability.py` — Graded maximum-reliability experiment runner; required primary helpers/coverage transferred before removal.
- `HyDesign/hydesign/sizing_native_hpp_sizing_graded_max_reliability_backup.py` — Earlier graded runner snapshot; retired or superseded under the approved scope.
- `HyDesign/hydesign/sizing_native_hpp_sizing_target_slack_energy.py` — Native-EGO target-slack runner and experiment loader; retired or superseded under the approved scope.
- `HyDesign/hydesign/sizing_native_joint_hpp_sizing_base.py` — Earlier joint annual-value native runner; required primary helpers/coverage transferred before removal.
- `HyDesign/hydesign/sizing_simple_datacenter.py` — Integrated DC-load/dispatch MILP with fixed HPP; retired or superseded under the approved scope.
- `HyDesign/hydesign/sizing_simple_datacenter_with_dc_cost.py` — Integrated DC-economics load/dispatch MILP; retired or superseded under the approved scope.
- `HyDesign/hydesign/sizing_simple_datacenter_with_dc_cost_strengthened.py` — Strengthened integrated DC-sizing MILP; retired or superseded under the approved scope.
- `HyDesign/hydesign/sizing_simple_datacenter_with_hpp_cost.py` — HPP-cost reporting around strengthened DC MILP; retired or superseded under the approved scope.
- `HyDesign/hydesign/sizing_simple_datacenter_with_hpp_sizing.py` — Earlier selectable feasibility-aware/native HPP search controller; required primary helpers/coverage transferred before removal.
- `HyDesign/hydesign/tests/test_native_hpp_sizing_base.py` — Early native-runner tests and shared physical fixtures; required primary helpers/coverage transferred before removal.
- `HyDesign/hydesign/tests/test_native_hpp_sizing_base_max_reliability.py` — Fixed-LCoE maximum-availability adapter tests/benchmark; required primary helpers/coverage transferred before removal.
- `HyDesign/hydesign/tests/test_native_hpp_sizing_graded_max_reliability.py` — Graded scoring/adapter tests and smoke helper; required primary helpers/coverage transferred before removal.
- `HyDesign/hydesign/tests/test_native_joint_hpp_sizing_base.py` — Earlier joint-native adapter tests; required primary helpers/coverage transferred before removal.
- `HyDesign/hydesign/tests/test_native_refinement_with_hpp_sizing.py` — Feasibility-aware native-refinement tests; required primary helpers/coverage transferred before removal.
- `HyDesign/hydesign/tests/test_search_simple_datacenter_with_hpp_sizing.py` — Feasibility-aware controller/surrogate tests; required primary helpers/coverage transferred before removal.
- `HyDesign/hydesign/tests/test_simple_datacenter.py` — Original EMS/inner-sizing regression tests; required primary helpers/coverage transferred before removal.
- `HyDesign/hydesign/tests/test_simple_datacenter_strengthened.py` — Strengthened-versus-original DC MILP tests; retired or superseded under the approved scope.
- `HyDesign/hydesign/tests/test_simple_datacenter_target_slack_energy.py` — Target-slack solver/adapter/history regression tests; retired or superseded under the approved scope.
- `HyDesign/hydesign/tests/test_simple_datacenter_with_dc_cost.py` — Legacy DC-cost fixed/sizing integration tests; required primary helpers/coverage transferred before removal.
- `HyDesign/hydesign/tests/test_simple_datacenter_with_hpp_sizing.py` — Legacy HPP sizing budget/history tests and fixtures; required primary helpers/coverage transferred before removal.
- `HyDesign/scripts/benchmark_simple_datacenter_strengthening.py` — Controlled strengthening benchmark CLI; retired or superseded under the approved scope.
- `HyDesign/scripts/validate_feasibility_with_hpp_sizing.py` — Legacy feasibility-aware/native comparison CLI; required primary helpers/coverage transferred before removal.
- `HyDesign/scripts/validate_with_hpp_sizing.py` — Legacy fixed-DC HPP validation CLI; required primary helpers/coverage transferred before removal.
- `HyDesign/docs/notebooks/constant_output_thjis_validation.ipynb` — Retired methodology notebook; retired or superseded under the approved scope.
- `HyDesign/docs/notebooks/simple_datacenter.ipynb` — Retired methodology notebook; retired or superseded under the approved scope.
- `HyDesign/docs/notebooks/simple_datacenter_hpp_sizing_base.ipynb` — Retired methodology notebook; retired or superseded under the approved scope.
- `HyDesign/docs/notebooks/simple_datacenter_joint_hpp_dc_sizing.ipynb` — Retired methodology notebook; retired or superseded under the approved scope.
- `HyDesign/docs/notebooks/simple_datacenter_joint_hpp_sizing_base.ipynb` — Retired methodology notebook; retired or superseded under the approved scope.
- `HyDesign/docs/notebooks/simple_datacenter_lcoe_reliability_target_slack_energy.ipynb` — Retired methodology notebook; retired or superseded under the approved scope.
- `HyDesign/docs/notebooks/simple_datacenter_lcoe_reliability_with_hpp_sizing.ipynb` — Retired methodology notebook; retired or superseded under the approved scope.
- `HyDesign/docs/notebooks/simple_datacenter_lcoe_reliability_with_hpp_sizing_graded_max_reliability.ipynb` — Retired methodology notebook; retired or superseded under the approved scope.
- `HyDesign/docs/notebooks/simple_datacenter_lcoe_reliability_with_hpp_sizing_max_reliability.ipynb` — Retired methodology notebook; retired or superseded under the approved scope.
- `HyDesign/docs/notebooks/simple_datacenter_sizing.ipynb` — Retired methodology notebook; retired or superseded under the approved scope.
- `HyDesign/docs/notebooks/simple_datacenter_sizing_with_dc_cost.ipynb` — Retired methodology notebook; retired or superseded under the approved scope.
- `HyDesign/docs/notebooks/simple_datacenter_sizing_with_dc_cost_strengthened.ipynb` — Retired methodology notebook; retired or superseded under the approved scope.
- `HyDesign/docs/notebooks/simple_datacenter_sizing_with_hpp_cost.ipynb` — Retired methodology notebook; retired or superseded under the approved scope.
- `HyDesign/docs/notebooks/simple_datacenter_with_dc_cost.ipynb` — Retired methodology notebook; retired or superseded under the approved scope.
- `HyDesign/docs/notebooks/simple_datacenter_with_hpp_cost.ipynb` — Retired methodology notebook; retired or superseded under the approved scope.
- `HyDesign/docs/notebooks/simple_datacenter_with_hpp_sizing.ipynb` — Retired methodology notebook; retired or superseded under the approved scope.
- `HyDesign/hydesign/examples/Europe/hpp_pars_thijs_validation.yml` — Thijs constant-output benchmark parameters; native/weather inputs retained; retired or superseded under the approved scope.

## 10. Review state

AGENTS now records the consolidated ownership, four configuration modes and explicit retirement decision. The earlier investigation report remains unchanged as the historical rationale; its recommendation to protect slack was superseded by this implementation request.

The native-baseline audit found no modified or removed original HyDesign files. All 29 remaining custom Python files and all code cells in the four custom notebooks compile. The retained-code scan found no import or subprocess dependency on a deleted custom module; the former wrapper module's name remains only as the intentionally preserved class symbol in the primary EMS.

The implementation was committed and pushed as `66fb650432f57ffbf46263672051dceb934d20c9`, message `Consolidate and validate the maximum-reliability HPP-DC framework`. Local and HPC validation are complete, and the user approved the baseline as ready for their merge. The final follow-up changes are restricted to this report, `AGENTS.md` and `.gitignore`; no model or production settings changed.

Before finalization, local and GitHub `clean_up` both pointed to `66fb650`; the accidentally created results commit was absent from branch history after the user's reset. The pre-cleanup checkpoint `88ee0e5a8644f371a2c516321a70a1286d581e3e` remains its direct parent and recoverable through GitHub. Root-level downloaded archives and scheduler `.out`/`.err` files are now ignored, alongside the existing results-directory rules. All local results and archives remain untouched and are excluded from the final documentation commit. Five older archives already tracked in earlier history are outside this documentation-only scope; ignore rules do not retroactively untrack them.

No merge or history rewrite is performed. Restore any retired method from the pre-cleanup Git checkpoint rather than creating duplicate legacy source folders.
