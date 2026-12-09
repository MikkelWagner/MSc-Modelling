# Investigation: consolidation of the MSc thesis HyDesign framework

Date: 2026-12-08  
Branch inspected: `clean_up`  
Status: investigation and implementation plan only.

## 1. Recommendation and scope

Retain the current joint financial runner, joint objective adapter, maximum-reliability physical assembly, EMS, costs and lifetime finance. Consolidate their small shared functions so they no longer import entire earlier experimental implementations. Keep the target-slack energy methodology as a separate, fully working alternative.

The current joint runner already supports fixed and optimized variables. Four separate sizing implementations are therefore unnecessary for the **current maximum-reliability/native-EGO methodology**. This does **not** make the older integrated DC-sizing MILPs equivalent to that methodology: those MILPs jointly choose DC capacity and dispatch inside CPLEX, using different objectives. Preserve or explicitly archive those methods rather than silently replacing them.

No existing model, configuration, notebook, data or result file has been changed by this investigation. No sizing optimization has been run. This report is the only new deliverable.

Research context: [AGENTS.md](../../AGENTS.md) and [full thesis research direction](../../Mikkel_MSc_Thesis_Research_direction.pdf). Cleanup must support the required inflexible sizing studies, then provide a stable foundation for workload flexibility. Flexibility, grid imports, export allocation and export-adjusted financial calculations are not implementation tasks in this cleanup. The planned Part 3 export comparison remains post-processing of off-grid-optimized designs.

### Evidence and inventory boundaries

The investigation used Git provenance, Python AST imports and class bases, function-local imports, notebook source, subprocess module names, configuration-selected drivers, OpenMDAO construction, recovery/load functions and test imports. A filename match alone was not treated as an execution path.

The maintained-source inventory is the union of tracked files and non-ignored untracked source files. It contains **70 thesis-specific Python files, 19 custom notebooks and two custom YAML files**. Generated output snapshots, caches, ignored historical archives and installed environments are not counted as maintained source. External HPC submission commands and scripts outside this checkout cannot be certified by this inventory.

File IDs F00–F69 below are stable identifiers within this report. Notebook IDs N01–N19 are defined in the notebook inventory. Paths are relative to the outer Git root, `MSc Modelling/`; the Python package is under `HyDesign/hydesign/`.

### Native baseline

The locally available fresh baseline is commit `05c2b595ca4e8d1d0c62c9ef6e780116f4a3f5bf` (`05c2b59`, “Added fresh Hydesign”). Comparing the local `origin/HyDesign-clean` reference with that baseline under `HyDesign/` shows only six additions to `.readthedocs.yaml`. This is a useful local provenance baseline, not a claim that a particular upstream release has been freshly verified online.

Comparing Python files at that baseline with current HEAD found no modified baseline Python files: the thesis Python implementations were added separately. Existing tracked working-tree changes were absent when inspected. The following pre-existing untracked files were included where relevant and preserved:

- Root `AGENTS.md` and `Mikkel_MSc_Thesis_Research_direction.pdf`.
- `HyDesign/scripts/part1_plotting.py`, `plot_part1_single_run.py`, `plot_part1_compare_runs.py`, and `README_part1_plotting.md`.
- `HyDesign/hydesign/tests/test_part1_plotting.py`.

They need inclusion in a future source checkpoint before cleanup, but this investigation does not stage or commit them.

## 2. Current organization: what is working and what needs consolidation

The primary physics/economics route is already coherent. Its main problem is **dependency ownership**: a recent adapter imports constants or validators from an older adapter; that older adapter imports its own physical assembly; runners import other runners for path/configuration/reporting functions. Removing an apparently historical file can therefore break the primary model, recovery, plotting or slack alternative.

Specific examples:

1. F22, the primary maximum-reliability EMS, imports its physical constraint builder and solution extractor from F19, the older custom EMS. F23, the slack EMS, also imports that extractor.
2. F09, the current joint adapter, imports useful functions/constants from F03, F04, F05 and F10. It does **not** inherit the old joint adapter: it inherits the current physical assembly F13.
3. F33, the primary runner, imports configuration helpers from F28 and uses F29's cost reconstruction during independent recovery.
4. F32, the slack runner, imports shared utilities and LCoE recovery through F29, which imports F28.
5. The common plotting loader F64 imports a path helper from F28. Plotting saved results consequently retains an unnecessary dependency on a legacy sizing runner.
6. Current tests import fixtures from earlier-generation test modules. Deleting legacy tests before transferring those fixtures would break current tests.
7. F26 is essential process containment despite its historical `graded_max_reliability` filename. Its “graded workflow only” description no longer describes its actual users.
8. Multiple notebooks reference old module names merely to clear the import cache. Such references should be cleaned eventually, but they do not prove that the old assembly executes.

The cleanup should remove these cross-generation dependencies before removing implementations.

## 3. Native HyDesign files to preserve unchanged

These are native interfaces used by the current thesis model, not candidates for consolidation into custom files.

| Native path under `HyDesign/` | Reused interface/purpose | Recommendation |
| --- | --- | --- |
| `hydesign/Parallel_EGO.py` | `EfficientGlobalOptimizationDriver`; native search and parallel evaluation | Keep unchanged. |
| `hydesign/assembly/hpp_assembly.py` | `hpp_base`, native `get_prob` promotion/setup pattern | Keep unchanged; thesis physical assembly subclasses it. |
| `hydesign/weather/weather.py` | `ABL_comp` | Keep weather/profile preprocessing unchanged. |
| `hydesign/wind/wind.py` | `genericWT_surrogate_comp`, `genericWake_surrogate_comp`, `wpp_comp`, `get_rotor_d` | Keep wind geometry, wakes and generation unchanged. |
| `hydesign/pv/pv.py` | `pvp_comp` | Keep PV generation and capacity convention unchanged. |
| `hydesign/costs/costs.py` | Native `wpp_cost`, `pvp_cost`, `battery_cost`, `shared_cost` and component wrappers | Keep raw CAPEX/OPEX calculation unchanged. |
| `hydesign/finance/finance.py` | Phased NPV/IRR and inflation helpers used by custom lifetime finance | Keep unchanged. |
| `hydesign/openmdao_wrapper.py` | `ComponentWrapper` | Keep component interfaces unchanged. |

All other original assemblies, EMS implementations, battery/degradation/reliability modules, examples and tests should also remain intact, whether or not this thesis currently calls them. Native equipment-reliability functionality must not be confused with the thesis's hour-based firm-load reliability metric. Preserve weather/input files and surrogate data; they are not generated-output cleanup candidates.

The optional F01 `Parallel_EGO_ei.py` is a **custom** module. Preserve both configuration choices and its equivalence tests; do not silently make updated-incumbent EI the default or edit native EGO.

## 4. Primary execution path

### 4.1 Notebook, configuration and sizing

The principal entry point is N06, `simple_datacenter_joint_hpp_dc_financial_sizing.ipynb`. It loads the shared YAML and applies notebook overrides, then calls functions in F33. Its modes include a single run, revenue batch, penalty batch, IT-capacity sensitivity and saved-result loading.

Relevant code:

- F33 `prepare_configuration()`, line 32: assembles and validates effective configuration, separates IT from HPP variables for existing HPP checks, then restores IT.
- F33 `run_native_joint_hpp_dc_sizing()`, line 328: controls run creation, search, recovery and reporting.
- F33 `_worker()`, line 264: chooses native EGO or F01 using `ego_update_ei_incumbent`.
- F33 `_run_phase()`, line 315: launches explicit Python module subprocesses. Its literal `MODULE` at line 25 is part of the execution contract, not just an import.
- F09 `selected_objective()`, line 47, and `economic_objective()`, line 55: select the actual economic metric.
- F09 `hpp_model_simple_datacenter_joint_hpp_dc_sizing`, line 305: receives the design, runs physics/economics, computes the reliability penalty and returns the scalar objective used by EGO.

If any variable is marked as a design variable, the worker invokes EGO. If all variables are fixed, it calls the model directly. This already provides the structural basis for a common implementation.

The current research objective is `NPV_over_PV_CAPEX_system`. The current adapter also retains other supported objective modes for earlier runs. Keep those selectors and saved-result meanings intact. The older module-level annual-value label in the runner is not evidence that the ratio objective is ignored: actual selection occurs through the configuration and adapter.

### 4.2 Physical assembly and component connections

F09 inherits F13, `hpp_model_simple_datacenter_with_hpp_cost_max_reliability`, which subclasses native `hpp_base`. F13's constructor starts at line 24; its candidate evaluation calculates battery energy as `b_P * b_E_h` and runs the OpenMDAO problem.

The logical component connections are:

```text
weather + site + turbine geometry + Nwt     PV capacity/geometry
                  |                                 |
         native wind components                native pvp_comp
                  | wind_t                          | solar_t
                  +----------------+----------------+
                                   |
                 F20 OpenMDAO maximum-reliability EMS
                 F22 CPLEX dispatch + F25 validation
                                   |
                 served facility / IT energy + dispatch
                         |                    |
                     F16 DC cost         native HPP cost components
                         |                    |
                         |             F17 annualized HPP economics
                         +---------+----------+
                                   |
                   F24 integrated lifetime finance
                                   |
               F09 selected objective + reliability penalty
```

The actual OpenMDAO assembly uses promoted names through native `hpp_base.get_prob()`; see native `hpp_assembly.py:414`. This is not a request to replace promotions with a new connection framework.

Preserve these details:

- Candidate IT capacity determines facility demand through PUE. F09 updates both configuration/model inputs for each candidate; changing only a YAML facility-load value is not a replacement for that synchronization.
- The model uses a full 8,760-hour year without representative-season sampling or operational degradation in this route.
- The shared infrastructure proxy uses facility demand plus battery power. Wind/PV land areas and native shared-cost inputs must remain as implemented; grid-import infrastructure is not introduced.
- Native battery cost receives the existing healthy-year/replacement conventions. Operational nondegradation and financial replacement expenditures are distinct.
- F24 receives **raw** technology/DC CAPEX and OPEX, served IT energy and its associated revenue. Annualized cost is not fed back as initial CAPEX.
- Lifetime finance is optional in F13, enabled by the current joint adapter. Keep old no-finance result loading compatible.
- Annualized economics and discounted lifetime economics serve different reporting purposes. Their coexistence is not duplicated CAPEX accounting to be “simplified” by deleting one.

### 4.3 EMS and validation

F22 imports F19's `ems_cplex_constraints_simple_datacenter` and `ems_cplex_results_simple_datacenter` at lines 13–15. Its wrapper at line 102 calls the shared physical builder with fixed load and no minimum-reliability requirement, then supplies maximum-availability binary logic.

Keep unchanged:

- Physical balance, SOC limits and initial/terminal conditions.
- Battery/storage-side rated-power convention and efficiency factors.
- Maximum-availability objective and calibrated curtailment/throughput regularization.
- CPLEX settings, time limits, accepted-incumbent handling and certificates.
- Physical validation, including simultaneous-operation rejection.
- Exact-service binary interpretation versus tolerance-based reported LOLH.

F22's public function at line 197 does not take the outer reliability target. Target feasibility belongs to outer candidate assessment. A time-limited incumbent must remain distinguishable from a certified maximum-availability result.

Move the two shared functions from F19 into F22 without changing their algebra, signatures or result fields. F23 can then import those common functions from the primary EMS. Retaining the builder's existing optional arguments initially is safer than redesigning it during a move. Legacy callers must either be redirected without changing their objective or retained with their archived method.

### 4.4 Recovery, saving and plotting

F33 `independently_validate()`, line 134, checks saved candidate dispatches, design bounds, archive hashes, physical metrics, economic calculations and objective/penalty consistency. It ranks reliability-feasible candidates by the **unpenalized selected economic objective**. For feasible candidates, the reliability penalty is zero.

It uses F29 `annual_cost_from_dispatch()` for compatibility and F24 `reconstruct_costs()` for lifetime-finance runs. These are functions to relocate, not grounds for deleting recovery.

F33 saves evaluation histories, result/configuration JSON, dispatch archives and batch summaries. Its `save_financial_tables()` at line 813 and `load_joint_hpp_dc_sizing()` at line 850 support detailed final-design finance and saved-data figure regeneration. Preserve old annualized-only result compatibility.

F64–F67 are the active Part 1 plotting route. F65's lowest-generation week and F67's worst-service week are **different scientific selections**: the latter prioritizes failed hours and then EENS. Keep both meanings and label them accurately. They should share styling/loading where appropriate, not silently choose the same time window.

### 4.5 Current primary dependency diagram

```text
N06 financial notebook / N04 fixed-16-MW sweep / saved-data plotting
   |
   +--> F33 current joint runner
   |      +--> F28 old native runner: config/path utilities
   |      +--> F26 process containment
   |      +--> native Parallel_EGO OR optional F01
   |      +--> F09 current joint adapter
   |      |      +--> F03 vector/bounds/checkpoint helpers --> F12 old assembly
   |      |      +--> F04 validation --> F03 + F13
   |      |      +--> F05 reliability evidence --> F04
   |      |      +--> F10 IT constants/validation --> F03
   |      |      +--> F13 physical assembly
   |      |              +--> native weather/wind/PV/cost components
   |      |              +--> F20 --> F22 --> F19 shared physics/extraction
   |      |              |                    +--> F25 metrics/validation
   |      |              +--> F16 + F17 costs
   |      |              +--> F24 finance --> native finance helpers
   |      +--> recovery: F29 cost reconstruction + F24 finance + F25 validation
   |      +--> F62 portable result paths
   |
   +--> F64 plotting loader --> F33 load-only functions + F28 path helper
          +--> F66 comparison / F67 single-run figures
```

F24 also has function-local imports of F09/F20 for saved-assembly validation. Those imports are not executed inside the ordinary finance calculation and are not recursive financial evaluation. A static transitive closure that includes every optional replay function can overstate the ordinary search path.

## 5. Protected target-slack energy workflow

Retain the alternative's formulation, configuration, fixed-design checks, native EGO search, resume support, recovery, output schema and tests.

The direct alternative files are:

- F23 `ems_simple_datacenter_target_slack_energy.py`.
- F21 `ems_simple_datacenter_comp_target_slack_energy.py`.
- F08 `hpp_assembly_simple_datacenter_hpp_sizing_target_slack_energy.py`.
- F32 `sizing_native_hpp_sizing_target_slack_energy.py`.
- F56 alternative regression tests and N09 experiment notebook.

These five files alone are **not** a sufficient protected dependency set today.

```text
N09 target-slack notebook
  --> F32 target-slack runner
      +--> F29 prior max-reliability runner
      |    +--> F28 earlier native runner/config/frontier helpers
      |    +--> F03 + F04 validation/objective/recovery helpers
      +--> F26 containment + F62 paths
      +--> native Parallel_EGO
      +--> F08 target-slack adapter
           +--> inherits F04 --> F13 physical assembly
           +--> F05 penalty_configuration / score_candidate
           +--> get_prob replaces EMS with F21 --> F23
                    F23 --> F22 shared constraints --> F19
                         --> F19 solution extraction
                         --> F25 metrics/validation
      +--> recovery: F29 independent LCoE validation/cost reconstruction
      +--> resume, histories, frontier summary and saved-data figures
```

The operational/import dependency set to protect before migration is **F03, F04, F05, F08, F12, F13, F16, F17, F19, F20, F21, F22, F23, F24, F25, F26, F28, F29, F32 and F62**, plus F56/N09. Some entries are inherited/import-time dependencies: for example F20 is constructed in the parent and replaced, and standard slack runs do not activate lifetime finance even though the parent imports F24. Optional replay tools have additional dependencies documented in the inventory.

### Methodological distinctions that must survive

F23 `ems_cplex_simple_datacenter_target_slack_energy()`, line 61, uses the shared physical constraints but adds a continuous excess-failed-hours slack with its own energy/throughput objective. Its reliability target belongs inside this alternative formulation. Its certificate at line 44 concerns excess failures, not exactly the same bound as F22's maximum-availability certificate.

Binary failed-hour counts need not equal physical LOLH in every slack result: an unused failure allowance can leave a binary at one without a physical shortage. Preserve the existing distinction rather than adding an equality assertion during cleanup.

F08 has its own `reliability_assessment()` and uses the cost-aware scoring helpers from F05. These must not be replaced with primary joint financial penalties.

F32's recovery reuses F29's **LCoE-minimizing** selection. F33's financial recovery **maximizes the selected economic objective**. They can share physical checks and serialization, but a common recovery function must not accidentally impose one ranking on both workflows.

The slack runner currently has different phase defaults from the primary runner, including a 60-second recovery default versus 300 seconds in the joint route. Preserve effective defaults and overrides; consolidating utility imports is not permission to normalize solver or recovery budgets.

## 6. Four configurations through the primary implementation

Use the existing design-variable fixed/design flags in F33/F09, not four copies of physics and finance.

| Required configuration | HPP capacity variables | Installed IT capacity | Current execution mechanism |
| --- | --- | --- | --- |
| Fixed HPP + fixed DC | Fixed | Fixed | Direct adapter evaluation when all variables are fixed; no EGO. |
| Fixed DC + HPP sizing | Selected HPP variables optimized | Fixed at facility demand / PUE | Native EGO over the selected HPP dimensions. |
| Fixed HPP + DC sizing | Fixed | Optimized | Native EGO over IT capacity using the maximum-reliability EMS. |
| Joint HPP + DC sizing | Selected HPP variables optimized | Optimized | Native EGO over combined design vector. |

Keep `Nwt` integer, `solar_MW` on its existing AC basis, and `b_E = b_P * b_E_h`. Preserve the 12-position joint design-vector ordering and fixed technology parameters.

A fixed 16 MW facility at PUE 1.15 means fixed IT capacity `16 / 1.15`. Do not accidentally fix installed IT to 16 MW while labelling facility demand as 16 MW.

The dedicated IT-sensitivity batch helper currently requires all four HPP capacity variables to be design variables. That is a batch API guard, not a limitation of the general joint runner. Preserve it unless a later task explicitly changes sensitivity behavior.

For diagnostic evaluation of a below-target fixed design, F13 is the physical model; candidate rejection in F09/F33 must not suppress the availability of physical results or be weakened into final acceptance.

**Important boundary:** F35–F38 are integrated load-and-dispatch MILPs, not earlier names for the same outer-EGO DC-sizing procedure. Keeping the current four configurations does not automatically reproduce those legacy methods. Their retention/archival is a separate decision.

## 7. Recommended consolidated structure

Keep established module names initially. Renaming every file would add caller/HPC risk without removing a dependency. The intended active structure is:

```text
HyDesign/
  hydesign/
    assembly/
      hpp_assembly_simple_datacenter_with_hpp_cost_max_reliability.py  F13
      hpp_assembly_simple_datacenter_joint_hpp_dc_sizing.py            F09
      hpp_assembly_simple_datacenter_hpp_sizing_target_slack_energy.py F08
    ems/
      ems_simple_datacenter_max_reliability.py                       F22
      ems_simple_datacenter_comp_max_reliability.py                  F20
      ems_simple_datacenter_target_slack_energy.py                   F23
      ems_simple_datacenter_comp_target_slack_energy.py              F21
    costs/
      cost_simple_datacenter.py                                    F16
      cost_simple_hpp_with_hpp_cost.py                              F17
    finance/
      finance_simple_datacenter.py                                 F24
    sizing_native_joint_hpp_dc_sizing.py                            F33
    sizing_native_hpp_sizing_target_slack_energy.py                 F32
    simple_datacenter_sizing_utils.py                              proposed small shared helper
    metrics_simple_datacenter.py                                   F25
    process_control_graded_max_reliability.py                       F26
    thesis_paths.py                                                F62
    Parallel_EGO_ei.py                                             F01, optional
    examples/thesis_simple_datacenter/simple_datacenter.yml
    tests/                                                        retained/migrated coverage
  scripts/
    part1_plotting.py                                              F64
    plot_part1_single_run.py                                       F67
    plot_part1_compare_runs.py                                     F66
    plot_lowest_renewable_week.py                                  F65
  docs/notebooks/
    simple_datacenter_joint_hpp_dc_financial_sizing.ipynb
    simple_datacenter_fixed_16mw_reliability_sweep.ipynb
    simple_datacenter_finance_validation.ipynb
    simple_datacenter_lcoe_reliability_target_slack_energy.ipynb
    [fixed-evaluation presentation, migrated without duplicating physics]
```

This tree omits all unchanged native files and retained historical research bundles. The proposed helper is a small collection of plain functions/constants, not a new optimizer, base class hierarchy or registry. Tests may benefit from one neutral fixture module if direct fixture transfers would create circular test imports.

```text
primary notebooks/batches                 slack notebook/frontier
          |                                       |
       F33 runner                              F32 runner
          |                                       |
 native EGO / optional F01                    native EGO
          |                                       |
     F09 joint adapter                       F08 slack adapter
          |                                       |
          +---------------- F13 ------------------+
                          native generation/costs
                          /                     \
                     F20/F22                  F21/F23
                     primary EMS              slack EMS
                          \                    /
                       shared physics owned by F22
                                  |
                 F25 physical/reliability validation
                                  |
                     F16/F17 costs + F24 finance

Shared support: small sizing utilities; F26 process control; F62 paths.
Recovery: each runner retains its own objective/acceptance policy.
Plots: saved records/dispatch -> existing loaders -> F64/F65/F66/F67.
```

The primary model must not import the slack adapter or slack EMS. Sharing physics in the other direction is appropriate: the alternative uses the same validated physical plant.

### File counts: current versus possible active endpoint

The endpoint below assumes that historical methods are explicitly archived/pinned rather than kept as active alternatives. It is not an immediate deletion plan and excludes unchanged native files.

| Component | Current custom Python files | Proposed active files |
| --- | ---: | ---: |
| Assemblies/adapters | 14 | 3 |
| EMS and component interfaces | 6 | 4 |
| Cost modules | 2 | 2 |
| Finance | 1 | 1 |
| Root sizing runners/controllers | 12 | 2 |
| Historical custom search | 1 | 0 |
| Optional EI driver | 1 | 1 |
| Metrics/physical validation | 1 | 1 |
| Process control | 1 | 1 |
| Portable paths | 1 | 1 |
| Dedicated sizing utilities | 0 | 1 |
| Standalone scripts | 7 | 4 |
| Notebook licence utility | 1 | 1 pending decision |
| Tests | 22 | 22 retained/migrated, optionally one fixture module |
| **Total** | **70** | **44–45** |

This is a plausible active-source organization, not a target to reach by indiscriminate deletion. Retaining the legacy integrated MILP and benchmark as runnable alternatives increases the endpoint count. In the first implementation step, remove **zero** files; establish regression coverage and transfer dependency ownership first.

## 8. Exact transfers required before removing older dependencies

| Existing owner | Symbols/behavior to preserve | Recommended destination and caller updates |
| --- | --- | --- |
| F19 | `ems_cplex_constraints_simple_datacenter`, `ems_cplex_results_simple_datacenter` | F22; update F22/F23 and tests. Preserve legacy EMS callers or archive them explicitly. |
| F03 | Design-vector definitions/order, HPP domain checks, scalar objective helpers, rejected-status classification, `write_json_atomic` | Small sizing utilities for neutral functions; objective-specific helpers stay with their adapter. Update F09/F08 and both runners. |
| F03 | `annual_cost_bound` and cost-domain calculations | F17 or a clearly cost-scoped helper there; preserve native raw-cost and replacement assumptions. |
| F04 | `validate_result` and shared acceptance checks | F25 alongside existing physical validation; move neutral domain/config setup to sizing utilities. Update F09, F08 and recovery/tests. Do not import assemblies from the validator. |
| F05 | `reliability_assessment` used by primary | F25; retain incumbent/bound/certification distinctions. |
| F05 | `penalty_configuration`, `score_candidate` used by slack | F08; preserve its exact scoring and invalid-evaluation handling. Archive graded-only scoring separately if retired. |
| F10 | `IT_NAME`, `DC_COST_PARAMETERS`, `validate_it_variable` | F09 for joint-specific definitions, or the shared configuration helper only where genuinely shared. Update direct imports before retiring F10. |
| F28 | `ROOT`, `NATIVE_SETTINGS`, `read_configuration`, `physical_inputs`, base configuration preparation | Small sizing utilities; update F33/F32, finance replay, notebooks and tests. Keep override precedence and validation unchanged. |
| F28 | `_output_path` / platform path support | F62; update F64 and all remaining users. |
| F28/F29 | History columns, frontier rows/reporting used by slack | F32 where slack-specific; only truly common serialization belongs in utilities. Preserve old saved names/columns. |
| F29 | `annual_cost_from_dispatch` | F17, reusing native cost components. Preserve comparison with F24 `reconstruct_costs`; don't merge unlike annualized/lifetime accounting. |
| F29 | Independent saved-dispatch LCoE recovery | F32; preserve ordering by actual LCoE, reliability gating, archive/hash checks and time-limited statuses. |
| F04 inheritance in F08 | Parent initialization, variable/output setup and EMS substitution | Make F08 inherit F13 directly only after explicitly transferring equivalent setup. Keep `get_prob` substitution and outputs. |
| F44/F59 and other test modules | `scratch_directory`, `physical_result`, shared configuration/fixture helpers | Existing suitable test module or one neutral fixture module; update F47/F45/F46/F61 and older search tests before deleting tests. |
| F02/F11/F12 older physical assemblies | Native generation/cost wiring and historical result interfaces | Use F13 for new maximum-reliability entry points. Preserve old EMS semantics in an archival bundle or supported legacy path; don't relabel them as equivalent. |

Keep F24 cohesive. Its `reconstruct_costs`, `delivered_hpp_lcoe`, saved-finance evaluation and assembly-replay validation have clear financial purposes. Remove old runner helper imports as above; there is no need to split finance into multiple new abstractions solely because it contains validation helpers.

Keep F26 intact during the first cleanup. Its Windows Job Object/Linux process-group handling, deadlines and child cleanup are functional requirements. A cosmetic rename is optional later, after all Python `-m` commands and external HPC launchers have been inventoried.

## 9. Conditional deletion and retention decisions

**Nothing is approved for deletion by this report.** These are reviewable groups, not shell deletion commands.

### 9.1 Strongest initial candidates

No maintained incoming caller was found for:

- F06 `hpp_assembly_simple_datacenter_hpp_sizing_graded_max_reliability_backup.py`.
- F07 `hpp_assembly_simple_datacenter_hpp_sizing_graded_max_reliability_cost_aware.py`.
- F31 `sizing_native_hpp_sizing_graded_max_reliability_backup.py`.

Check external launchers and historical reproducibility before removal. F31 still launches the **non-backup** runner/adapter in its worker commands; it is not a self-contained snapshot. Save a reproducible commit/configuration, not an assumption that a file called “backup” is sufficient.

### 9.2 Historical search bundle: retire only as a bundle

F14, F27 and F39 are the earlier budgeted/feasibility-aware HPP search path. F30 and F34 are older graded/joint experiment runners. They are not required as search algorithms by the current primary/slack workflows, but their tests, notebooks and validation scripts retain reproducibility value.

Potential retirement requires review of N05/N07/N08/N10/N11/N12/N19, F45/F46/F48/F49/F52/F59, and F68/F69 as applicable. Preserve unique assertions, comparison data and archived method entry points. A new native-EGO smoke test does not replace a feasibility-aware search benchmark.

### 9.3 Dependency files that could disappear only after transfers

F03, F04, F05, F10, F12, F19, F28 and F29 can potentially leave the active package after all transfers in section 8 and migration/archival of their historical callers. F02 and F11 can also leave the active maximum-reliability architecture after their distinct historical evaluation semantics are accounted for.

These are **not currently safe deletion candidates**. In particular, do not delete all files matching “graded”, “base” or “simple_datacenter” by pattern.

### 9.4 Keep undecided methods until an explicit scope decision

Retain F15/F18 and their Thijs benchmark notebook/YAML until benchmark archival is agreed. Retain F35/F36/F37/F38, F55 and F63 while the integrated DC-sizing MILP and strengthening comparison remain relevant. F00 is an optional CPLEX licence diagnostic, not model physics; its utility can be decided separately.

Never delete F26 because of its old name, F01 because a particular experiment used native EI, or slack dependencies because the maximum-reliability workflow is primary.

## 10. Configuration, notebooks, results and HPC

### Shared assumptions

The current primary YAML is:

`HyDesign/hydesign/examples/thesis_simple_datacenter/simple_datacenter.yml`.

The other custom YAML is:

`HyDesign/hydesign/examples/Europe/hpp_pars_thijs_validation.yml`.

Keep the first as the shared configuration and the second with the retained benchmark. Do not remove keys just because one modern runner ignores them: older retained methods and notebook overrides can still use them.

For example, the shared YAML's `optimization_method: feasibility_aware` pertains to the earlier selectable controller; the current joint runner explicitly invokes native EGO. Changing a label or deleting the older controller must not change actual algorithm selection.

Effective bounds/settings can differ from YAML: the financial notebook overrides duration bounds and budgets; the fixed-16-MW sweep has its own bounds and revenue assumptions. Migration must compare **effective saved configuration**, not just the YAML text.

### Notebook policy

Retain N06 as the principal configurable financial workflow, N04 as fixed-load reliability study, N03 as saved-reference finance validation, and N09 as the protected alternative. A short fixed-evaluation view can call the same primary assembly/runner with all variables fixed.

Migrate current uses of old notebooks only after checking their EMS and objective. Do not silently turn the old served-energy evaluation into maximum-availability dispatch or inner-MILP sizing into EGO.

Some fixed-sweep presentation code still uses annual-value-era labels/fields even though ratio objectives are supported. The plotting README also contains an older zoom range while the current script uses 0.15–0.20. These are documentation/presentation issues to address separately with tests; they are not permission to alter data or optimization in cleanup.

### Results and backwards compatibility

Keep F62 and `HYDESIGN_RESULTS_DIR`. Generated outputs remain under outer `results/` (or the configured HPC root), not in the source package. Preserve timestamped directories, effective configurations, evaluation histories, dispatch NPZ archives/hashes, independently validated final results, detailed cash-flow/cost CSVs and PNG/PDF figures.

Existing filenames such as `result_hpp_sizing_base.json` or `history_hpp_sizing_base.csv` can still be active contracts in alternative/older loaders despite historical names. Do not rename result files simply to match the new module structure.

Keep missing lifetime metrics genuinely missing for old annualized-only runs. Do not fabricate them or rerun EMS implicitly when loading results. Preserve current load-only paths for financial plots and Part 1 figures.

### HPC limits of the investigation

No maintained custom scheduler submission script was found in the inventoried source; native example sizing shell scripts are present. The current custom runners have explicit Python-module subprocess entry points and portable process control. Those are part of the local/HPC interface.

Actual DTU job launch commands, environment setup, scheduler resources, transferred source snapshots and external submission scripts need confirmation before module renaming/removal. Existing saved HPC runs do not establish that every external launcher is discoverable in this checkout. Archived tarballs were not unpacked or executed during this investigation.

Preserve `sys.executable` subprocess launch, `-m` module paths, child imports, per-phase deadlines, thread/process settings, process-tree cleanup and result roots. Do not tune parallelism while reorganizing files.

## 11. Implementation sequence for a later approved task

1. **Checkpoint and manifest.** Record the current commit plus the existing untracked research/plotting files, relevant configurations, input/dispatch hashes and Python/CPLEX versions. Select saved reference designs. Do not delete results or inputs.
2. **Freeze behavior with focused tests.** Identify current primary and slack tests, shared fixtures, saved-result schemas and all four fixed/design configurations. Record effective solver settings and tolerances.
3. **Make the primary EMS self-contained.** Transfer the shared physical builder and extractor from F19 to F22, update F23 imports and validate both formulations. Keep old interfaces/legacy method available until migration is complete.
4. **Transfer neutral helpers.** Move path handling to F62, metrics/evidence to F25, cost bounds/reconstruction to F17, and small vector/config/checkpoint helpers to the proposed utility. Update explicit and function-local imports.
5. **Detach adapters from old generations.** Keep F09 -> F13. Remove F09 helper dependencies on older adapters. Rebase F08 on F13 after preserving initialization and component replacement behavior. Retain slack-specific scoring in F08.
6. **Detach runners.** Keep F33 and F32; replace cross-runner helper imports. Keep financial and LCoE recovery selection separate. Preserve subprocess module contracts and saved formats.
7. **Migrate notebooks and plotting.** Point current-thesis entry points at primary interfaces; preserve simple configuration -> setup -> run -> results layout. Update stale imports/cache clearing and documentation without changing overrides.
8. **Run regression gates.** Small cases and archived replay first, then identical full-year fixed designs, then bounded short smoke tests only after approval. Include both EMS methods and all four configuration modes.
9. **Review archival decisions.** Decide whether integrated DC MILPs, Thijs constant-output benchmarks, historical penalties and feasibility-aware search remain supported alternatives or pinned historical research.
10. **Remove approved obsolete files last.** Re-run import/notebook/dynamic-entrypoint checks and tests, retain a reproducible historical commit, and verify source/results separation. Update AGENTS implementation-status wording only if the underlying capability has actually changed.

This sequence introduces no workload flexibility, new optimizer, new penalty, new solver setting or new economic assumption.

## 12. Regression validation and acceptance criteria

### 12.1 Cheap checks before solver runs

- Syntax/import checks for intended modules, including dynamic child imports. Do not import F00 as an innocuous test: it executes a licence-check solve at module level.
- Compare generated variable names/order, bounds, constraint coefficients and objective coefficients for both EMS models before and after transfer. A harmless-looking variable reordering can affect time-limited MIP search; avoid it.
- Unit checks for domain validation, integer turbine counts, vector ordering, fixed/design flags, PUE conversion, exact hourly failure tolerance, score signs and invalid/unresolved classifications.
- Preserve physical-validation rejection tests. Zero-battery synthetic cases should use explicit test-specific valid bounds, not relaxed production bounds.
- Preserve optional EI False/native equivalence and True behavior; native source hashes should remain unchanged.

### 12.2 Small synthetic physics cases

Use zero generation, no battery, renewable surplus, a battery charging/discharging cycle, SOC-boundary cases and shortages just below/above the configured tolerance. Compare physical balance, efficiency and power conventions, initial/terminal SOC, curtailment, throughput, served/unserved power and binary/certificate fields.

Test primary EMS independence from the outer reliability target. Separately test the target-dependent slack formulation, including slack/binary counts that can differ from physical LOLH. Do not impose a new charge/discharge-exclusivity constraint to make a test pass.

### 12.3 Archived reference replay without optimization

Use existing independently validated dispatch archives and corresponding saved effective configuration. Validate archive hashes, reconstruct raw costs, run the existing finance/assembly replay helper and regenerate summaries/figures without CPLEX or EGO.

Include the existing EUR 800/MWh IT finance reference under identical saved assumptions, as well as an old annualized-only run and a slack result. Compare native costs, replacement schedules, depreciation/taxes, NPV, PV(CAPEX), ratio, IRR and delivered LCoE. Use existing finance-test tolerances rather than inventing new economic precision requirements.

The existing finance replay helper's function-local imports and patch point must be retargeted correctly if modules move; otherwise a “replay” test could accidentally invoke live dispatch.

### 12.4 Identical fixed-design dispatch comparisons

For each retained method, compare old versus consolidated implementations using identical weather, capacities, PUE, financial assumptions, target, epsilon, solver version, seed, threads, time/gap limits and SOC conditions.

| Quantity | Required comparison |
| --- | --- |
| Wind and PV arrays | Same timestamps, dimensions and generation within existing numerical tolerance. |
| Battery power and SOC | Same constraints/convention; compare trajectories, limits, initial/terminal SOC and total throughput. |
| Served/unserved demand | Same facility boundary and balance; retain hourly arrays. |
| Reliability and LOLH | Recompute with the same epsilon; compare integer failures explicitly, not rounded percentages. |
| Binary failures/certificates | Preserve their definitions; distinguish exact-service bounds from tolerance-based physical LOLH. |
| EENS, curtailment, delivered energy | Same time-step integration and units. |
| CAPEX/OPEX | Same raw technology costs and annualized/lifetime conventions. |
| NPV, NPV/PV(CAPEX), IRR | Same cash-flow vectors, tax/discount/replacement assumptions and unavailable-metric treatment. |
| Validation/status | Same valid/invalid/below-target/unresolved classifications and acceptance gates. |
| Saved results | Same required fields, archive verification, summary semantics and load-only compatibility. |

When a MIP has multiple equally good dispatches, require physical validity and equivalence of the **actual objective and certified bounds**, not arbitrary byte equality of every hourly array. Primary maximum availability does not uniquely minimize EENS; a different but equally optimal secondary solution can alter individual hours. Report those differences instead of silently asserting exact equivalence.

For time-limited incumbents, report runtime, gap, bound, achieved LOLH and certificate separately. Timing/search variability is not proof of mathematical regression, but a worse incumbent cannot be waved away as proven equivalent. Preserve variable/constraint construction order and investigate any systematic difference.

### 12.5 Saving, recovery and platform tests

- Corrupted/mismatched dispatch archives must be rejected.
- An infeasible penalized incumbent must never replace a validated feasible final design.
- Preserve candidates below target and unresolved solves without fabricated metrics.
- Check zero/undefined IRR/payback and legacy missing finance values.
- Preserve CSV columns, JSON fields, cash-flow vectors, status labels and target-versus-achieved reliability.
- Regenerate full/zoom design-space figures from the same saved evaluations. Preserve MW/MWh separation, technology colors, overplanting denominator, SOC limits and distinct week-selection rules.
- Test Windows and Linux paths, `HYDESIGN_RESULTS_DIR`, relocated historical result resolution, Python child-module imports and cleanup after timeouts.
- Keep primary and slack recovery/reporting deadlines separate.

### 12.6 Short smoke tests last

After earlier gates pass and implementation is authorized, run a small fixed-design test of each method and bounded EGO smoke tests for fixed-DC/HPP sizing, fixed-HPP/DC sizing and joint sizing, plus the all-fixed direct path. Check optional EI separately if selected.

No long optimization, 11-target frontier, sensitivity batch or HPC production run is required to validate a structural cleanup. No such run was performed for this report.

## 13. Remaining decisions and risks

- Whether older integrated DC-sizing MILPs and strengthening experiments must remain runnable in the active package, or can be preserved at a pinned historical commit.
- Whether the Thijs constant-output benchmark is still needed as an active comparison. It has different dispatch semantics.
- External HPC launchers and unpublished scripts may import modules with no maintained incoming reference here.
- The active plotting source and root context files are currently untracked; they need preservation in a later checkpoint.
- Shared functions are currently re-exported through old modules. A successful direct import test is insufficient: child workers, notebook cache handling, replay patch targets and saved loaders also matter.
- Current notebooks can override YAML bounds, revenues, targets and solver budgets. Cleanup must not “standardize” them accidentally.
- A file-count reduction is conditional on archival choices. Preserving every historical algorithm necessarily limits reduction.
- Workload-flexibility service definitions still require investigation; no cleanup decision should prejudge their equations.

The recommended next approved change is a small, testable extraction of shared EMS physics and neutral helpers. Large-scale deletion should follow successful primary **and slack** regression, not precede it.

## Appendix A. Complete custom Python inventory

Each entry gives maintained-source incoming users, direct custom imports (including function-local imports), active-path status, slack dependency status, unique behavior and an action. Native and third-party imports are omitted from the per-file lists and covered above.

“Notebook references” includes cache-clearing/comments as well as imports; section 4 and the notebook table distinguish actual primary entry points. “No incoming reference found” never proves that an external script or manual invocation does not use a file. The primary/slack status describes execution and import requirements, not whether an experiment was run during this investigation.

### F00 — Manual CPLEX licence smoke check

Path: [HyDesign/docs/notebooks/cplex_text.py](../docs/notebooks/cplex_text.py)

- **Action:** UNCERTAIN.
- **Active status:** Historical/standalone; not on the standard primary or slack path.
- **Incoming Python users:** None identified by import analysis.
- **Notebook references:** None found.
- **Direct custom dependencies:** None.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** Standalone utility, not model code; retain until its diagnostic role is agreed. Running it solves a small LP.

### F01 — Optional updated-incumbent EI driver

Path: [HyDesign/hydesign/Parallel_EGO_ei.py](../hydesign/Parallel_EGO_ei.py)

- **Action:** KEEP — required supporting functionality.
- **Active status:** Optional configuration-selected primary driver.
- **Incoming Python users:** F33, F47, F50.
- **Notebook references:** None found.
- **Direct custom dependencies:** None.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** Configuration-selected alternative; preserve False/native default and its paired comparison tests.

### F02 — Legacy fixed-load energy-maximizing assembly

Path: [HyDesign/hydesign/assembly/hpp_assembly_simple_datacenter.py](../hydesign/assembly/hpp_assembly_simple_datacenter.py)

- **Action:** MIGRATE.
- **Active status:** Historical/standalone; not on the standard primary or slack path.
- **Incoming Python users:** F57, F63.
- **Notebook references:** N02, N04, N05, N06, N07, N08, N13, N14, N15, N16, N17, N18.
- **Direct custom dependencies:** F19, F25.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** Retain historical semantics. New maximum-availability fixed evaluations should use the current physical assembly, not silently replace this EMS.

### F03 — Original thesis native-EGO HPP scalar adapter

Path: [HyDesign/hydesign/assembly/hpp_assembly_simple_datacenter_hpp_sizing_base.py](../hydesign/assembly/hpp_assembly_simple_datacenter_hpp_sizing_base.py)

- **Action:** CONSOLIDATE.
- **Active status:** Required by primary execution/import/recovery path.
- **Incoming Python users:** F04, F09, F10, F28, F29, F30, F31, F32, F44.
- **Notebook references:** N05.
- **Direct custom dependencies:** F12, F17, F19, F25.
- **Needed for slack:** Yes, directly or transitively before migration.
- **Unique functionality / reason:** Transfer vector definitions, objective helpers, annual-cost bounds, atomic JSON and rejection classification. Its class still serves legacy constrained-EMS notebooks.

### F04 — Fixed-load maximum-availability LCoE adapter

Path: [HyDesign/hydesign/assembly/hpp_assembly_simple_datacenter_hpp_sizing_base_max_reliability.py](../hydesign/assembly/hpp_assembly_simple_datacenter_hpp_sizing_base_max_reliability.py)

- **Action:** CONSOLIDATE.
- **Active status:** Required by primary execution/import/recovery path.
- **Incoming Python users:** F05, F06, F07, F08, F09, F29, F45.
- **Notebook references:** None found.
- **Direct custom dependencies:** F03, F13, F22, F25.
- **Needed for slack:** Yes, directly or transitively before migration.
- **Unique functionality / reason:** Transfer validate_result and domain/score setup. Primary uses the validator; slack inherits the class. No deletion until both are detached.

### F05 — Graded/cost-aware LCoE scoring adapter

Path: [HyDesign/hydesign/assembly/hpp_assembly_simple_datacenter_hpp_sizing_graded_max_reliability.py](../hydesign/assembly/hpp_assembly_simple_datacenter_hpp_sizing_graded_max_reliability.py)

- **Action:** CONSOLIDATE.
- **Active status:** Required by primary execution/import/recovery path.
- **Incoming Python users:** F08, F09, F30, F31, F46.
- **Notebook references:** None found.
- **Direct custom dependencies:** F04.
- **Needed for slack:** Yes, directly or transitively before migration.
- **Unique functionality / reason:** Transfer reliability_assessment to shared validation and exact slack penalty_configuration/score_candidate to the slack adapter. Preserve legacy graded experiments separately.

### F06 — Older graded adapter snapshot

Path: [HyDesign/hydesign/assembly/hpp_assembly_simple_datacenter_hpp_sizing_graded_max_reliability_backup.py](../hydesign/assembly/hpp_assembly_simple_datacenter_hpp_sizing_graded_max_reliability_backup.py)

- **Action:** DELETE CANDIDATE.
- **Active status:** Historical/standalone; not on the standard primary or slack path.
- **Incoming Python users:** None identified by import analysis.
- **Notebook references:** None found.
- **Direct custom dependencies:** F04.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** No maintained incoming reference found; archive/tag before removal and confirm external users. Not needed by primary or slack.

### F07 — Separate cost-aware adapter snapshot

Path: [HyDesign/hydesign/assembly/hpp_assembly_simple_datacenter_hpp_sizing_graded_max_reliability_cost_aware.py](../hydesign/assembly/hpp_assembly_simple_datacenter_hpp_sizing_graded_max_reliability_cost_aware.py)

- **Action:** DELETE CANDIDATE.
- **Active status:** Historical/standalone; not on the standard primary or slack path.
- **Incoming Python users:** None identified by import analysis.
- **Notebook references:** None found.
- **Direct custom dependencies:** F04.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** No maintained incoming reference found; current active graded adapter supplies slack scoring. Compare differences before archiving.

### F08 — Target-slack EGO adapter

Path: [HyDesign/hydesign/assembly/hpp_assembly_simple_datacenter_hpp_sizing_target_slack_energy.py](../hydesign/assembly/hpp_assembly_simple_datacenter_hpp_sizing_target_slack_energy.py)

- **Action:** KEEP — slack energy alternative methodology.
- **Active status:** Required by protected slack path.
- **Incoming Python users:** F32, F56.
- **Notebook references:** None found.
- **Direct custom dependencies:** F04, F05, F21, F23.
- **Needed for slack:** Yes, directly or transitively before migration.
- **Unique functionality / reason:** Keep replacement get_prob, slack-specific evidence and actual LCoE/rational score; replace old adapter inheritance only after regression.

### F09 — Joint economic scalar adapter

Path: [HyDesign/hydesign/assembly/hpp_assembly_simple_datacenter_joint_hpp_dc_sizing.py](../hydesign/assembly/hpp_assembly_simple_datacenter_joint_hpp_dc_sizing.py)

- **Action:** KEEP — primary active implementation.
- **Active status:** Required by primary execution/import/recovery path.
- **Incoming Python users:** F24, F33, F42, F43, F47.
- **Notebook references:** N04, N06, N07.
- **Direct custom dependencies:** F03, F04, F05, F10, F13, F16, F22, F24.
- **Needed for slack:** No standard slack execution dependency identified; optional finance-assembly replay imports this adapter.
- **Unique functionality / reason:** Owns 12-variable synchronization, ratio/annual/NPV objectives, economic bounds, linear/rational penalties, candidate recording and status.

### F10 — Earlier joint annual-value adapter

Path: [HyDesign/hydesign/assembly/hpp_assembly_simple_datacenter_joint_hpp_sizing_base.py](../hydesign/assembly/hpp_assembly_simple_datacenter_joint_hpp_sizing_base.py)

- **Action:** CONSOLIDATE.
- **Active status:** Required by primary execution/import/recovery path.
- **Incoming Python users:** F09, F34, F48.
- **Notebook references:** N08.
- **Direct custom dependencies:** F03, F16.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** Primary imports IT_NAME, DC_COST_PARAMETERS and validate_it_variable. Transfer these before migrating legacy callers; its old scoring is distinct.

### F11 — Legacy fixed-load DC-economic assembly

Path: [HyDesign/hydesign/assembly/hpp_assembly_simple_datacenter_with_dc_cost.py](../hydesign/assembly/hpp_assembly_simple_datacenter_with_dc_cost.py)

- **Action:** MIGRATE.
- **Active status:** Historical/standalone; not on the standard primary or slack path.
- **Incoming Python users:** F57, F58.
- **Notebook references:** N17.
- **Direct custom dependencies:** F16, F19, F25.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** Repeated generation/EMS wiring with earlier energy objective; preserve historical evaluation, migrate only current-thesis entry points.

### F12 — Legacy fixed-load HPP/DC annualized-cost assembly

Path: [HyDesign/hydesign/assembly/hpp_assembly_simple_datacenter_with_hpp_cost.py](../hydesign/assembly/hpp_assembly_simple_datacenter_with_hpp_cost.py)

- **Action:** CONSOLIDATE.
- **Active status:** Required by primary execution/import/recovery path.
- **Incoming Python users:** F03, F14, F28, F48, F58, F68, F69.
- **Notebook references:** N16, N18.
- **Direct custom dependencies:** F16, F17, F19, F25.
- **Needed for slack:** Yes, directly or transitively before migration.
- **Unique functionality / reason:** Loaded through old adapters although primary physics uses F13. Remove that dependency after utility extraction; archive its different EMS route explicitly.

### F13 — Physical maximum-availability OpenMDAO assembly

Path: [HyDesign/hydesign/assembly/hpp_assembly_simple_datacenter_with_hpp_cost_max_reliability.py](../hydesign/assembly/hpp_assembly_simple_datacenter_with_hpp_cost_max_reliability.py)

- **Action:** KEEP — primary active implementation.
- **Active status:** Required by primary execution/import/recovery path.
- **Incoming Python users:** F04, F09.
- **Notebook references:** None found.
- **Direct custom dependencies:** F16, F17, F20, F24, F25.
- **Needed for slack:** Yes, directly or transitively before migration.
- **Unique functionality / reason:** Single native-generation/cost wiring and optional lifetime finance; retain as physical parent of primary and slack adapters.

### F14 — Earlier budgeted fixed-DC HPP adapter

Path: [HyDesign/hydesign/assembly/hpp_assembly_simple_datacenter_with_hpp_sizing.py](../hydesign/assembly/hpp_assembly_simple_datacenter_with_hpp_sizing.py)

- **Action:** DELETE CANDIDATE.
- **Active status:** Historical/standalone; not on the standard primary or slack path.
- **Incoming Python users:** F39, F59, F69.
- **Notebook references:** None found.
- **Direct custom dependencies:** F12, F19.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** Only historical feasibility-aware/native-search route and tests use it. Retire that route explicitly before removal.

### F15 — Thijs constant-output benchmark assembly

Path: [HyDesign/hydesign/assembly/hpp_assembly_thijs_validation.py](../hydesign/assembly/hpp_assembly_thijs_validation.py)

- **Action:** UNCERTAIN.
- **Active status:** Historical/standalone; not on the standard primary or slack path.
- **Incoming Python users:** None identified by import analysis.
- **Notebook references:** N01.
- **Direct custom dependencies:** F18.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** Used by the thesis-validation notebook; keep benchmark reproducibility until user decides archival policy.

### F16 — DC raw and annualized costs

Path: [HyDesign/hydesign/costs/cost_simple_datacenter.py](../hydesign/costs/cost_simple_datacenter.py)

- **Action:** KEEP — primary active implementation.
- **Active status:** Required by primary execution/import/recovery path.
- **Incoming Python users:** F09, F10, F11, F12, F13, F17, F24, F36, F37, F40, F48, F57.
- **Notebook references:** None found.
- **Direct custom dependencies:** None.
- **Needed for slack:** Yes, directly or transitively before migration.
- **Unique functionality / reason:** Keep CAPEX/OPEX, CRF and OpenMDAO interfaces. Different reporting conventions are intentional.

### F17 — Native HPP cost annualization/replacements

Path: [HyDesign/hydesign/costs/cost_simple_hpp_with_hpp_cost.py](../hydesign/costs/cost_simple_hpp_with_hpp_cost.py)

- **Action:** KEEP — primary active implementation.
- **Active status:** Required by primary execution/import/recovery path.
- **Incoming Python users:** F03, F12, F13, F24, F29, F38, F39, F58.
- **Notebook references:** None found.
- **Direct custom dependencies:** F16.
- **Needed for slack:** Yes, directly or transitively before migration.
- **Unique functionality / reason:** Keep legacy annualized metrics; lifetime finance consumes raw costs separately. Suitable owner for transferred HPP cost-bound/reconstruction helpers.

### F18 — Thijs-specific constant-output EMS

Path: [HyDesign/hydesign/ems/ems_constant_thijs_validation.py](../hydesign/ems/ems_constant_thijs_validation.py)

- **Action:** UNCERTAIN.
- **Active status:** Historical/standalone; not on the standard primary or slack path.
- **Incoming Python users:** F15.
- **Notebook references:** None found.
- **Direct custom dependencies:** None.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** Benchmark dependency of F15; not the primary/slack EMS. Do not equate it with native constant-output EMS or delete the benchmark implicitly.

### F19 — Earlier fixed/sized-load EMS and common constraints

Path: [HyDesign/hydesign/ems/ems_simple_datacenter.py](../hydesign/ems/ems_simple_datacenter.py)

- **Action:** CONSOLIDATE.
- **Active status:** Required by primary execution/import/recovery path.
- **Incoming Python users:** F02, F03, F11, F12, F14, F22, F23, F35, F36, F37, F53, F54, F55, F57, F59.
- **Notebook references:** None found.
- **Direct custom dependencies:** None.
- **Needed for slack:** Yes, directly or transitively before migration.
- **Unique functionality / reason:** Move ems_cplex_constraints_simple_datacenter and ems_cplex_results_simple_datacenter to F22 unchanged. Legacy energy/revenue EMS and fluctuation term are distinct preserved methodology.

### F20 — Maximum-reliability OpenMDAO interface

Path: [HyDesign/hydesign/ems/ems_simple_datacenter_comp_max_reliability.py](../hydesign/ems/ems_simple_datacenter_comp_max_reliability.py)

- **Action:** KEEP — required supporting functionality.
- **Active status:** Required by primary execution/import/recovery path.
- **Incoming Python users:** F13, F24, F45.
- **Notebook references:** None found.
- **Direct custom dependencies:** F22.
- **Needed for slack:** Yes, directly or transitively before migration.
- **Unique functionality / reason:** Clear separation of solver and ComponentWrapper; preserve input/output names and patch targets.

### F21 — Target-slack OpenMDAO interface

Path: [HyDesign/hydesign/ems/ems_simple_datacenter_comp_target_slack_energy.py](../hydesign/ems/ems_simple_datacenter_comp_target_slack_energy.py)

- **Action:** KEEP — slack energy alternative methodology.
- **Active status:** Required by protected slack path.
- **Incoming Python users:** F08, F56.
- **Notebook references:** None found.
- **Direct custom dependencies:** F23.
- **Needed for slack:** Yes, directly or transitively before migration.
- **Unique functionality / reason:** Keep reliability_target and energy/throughput settings with the alternative EMS.

### F22 — Maximum-availability CPLEX dispatch

Path: [HyDesign/hydesign/ems/ems_simple_datacenter_max_reliability.py](../hydesign/ems/ems_simple_datacenter_max_reliability.py)

- **Action:** KEEP — primary active implementation.
- **Active status:** Required by primary execution/import/recovery path.
- **Incoming Python users:** F04, F09, F20, F23, F45, F54.
- **Notebook references:** None found.
- **Direct custom dependencies:** F19, F25.
- **Needed for slack:** Yes, directly or transitively before migration.
- **Unique functionality / reason:** Own common physical builder/extraction after transfer; preserve calibrated secondary objective, certificates, strict physical validation and solver defaults.

### F23 — Target-slack/served-energy CPLEX dispatch

Path: [HyDesign/hydesign/ems/ems_simple_datacenter_target_slack_energy.py](../hydesign/ems/ems_simple_datacenter_target_slack_energy.py)

- **Action:** KEEP — slack energy alternative methodology.
- **Active status:** Required by protected slack path.
- **Incoming Python users:** F08, F21, F32, F56.
- **Notebook references:** None found.
- **Direct custom dependencies:** F19, F22, F25.
- **Needed for slack:** Yes, directly or transitively before migration.
- **Unique functionality / reason:** Keep slack-specific objective and bounds. Import shared physics/extraction from F22, never the older experimental EMS.

### F24 — Integrated lifetime finance, delivered LCoE and replay validation

Path: [HyDesign/hydesign/finance/finance_simple_datacenter.py](../hydesign/finance/finance_simple_datacenter.py)

- **Action:** KEEP — primary active implementation.
- **Active status:** Required by primary execution/import/recovery path; replay helpers have additional function-local imports.
- **Incoming Python users:** F09, F13, F33, F41, F42, F47.
- **Notebook references:** N03, N04, N06.
- **Direct custom dependencies:** F09, F16, F17, F20, F25, F28, F62.
- **Needed for slack:** Yes, directly or transitively before migration.
- **Unique functionality / reason:** Preserve raw-cost finance and native phased helpers. Function-local assembly imports serve replay checks, not finance.compute; detach only if needed.

### F25 — Hourly firm metrics and physical validator

Path: [HyDesign/hydesign/metrics_simple_datacenter.py](../hydesign/metrics_simple_datacenter.py)

- **Action:** KEEP — required supporting functionality.
- **Active status:** Required by primary execution/import/recovery path.
- **Incoming Python users:** F02, F03, F04, F11, F12, F13, F22, F23, F24, F35, F36, F37, F39, F45, F47, F49, F53, F54, F61, F64.
- **Notebook references:** N02, N17, N18.
- **Direct custom dependencies:** None.
- **Needed for slack:** Yes, directly or transitively before migration.
- **Unique functionality / reason:** Preserve exact tolerances and units. Natural home for transferred fixed-design acceptance/evidence helpers without importing assemblies.

### F26 — Portable search/recovery/report process containment

Path: [HyDesign/hydesign/process_control_graded_max_reliability.py](../hydesign/process_control_graded_max_reliability.py)

- **Action:** KEEP — required supporting functionality.
- **Active status:** Required by primary execution/import/recovery path.
- **Incoming Python users:** F30, F31, F32, F33, F61.
- **Notebook references:** None found.
- **Direct custom dependencies:** None.
- **Needed for slack:** Yes, directly or transitively before migration.
- **Unique functionality / reason:** Despite graded filename/docstring, used by current joint and slack runners. Preserve Windows Job Objects/Linux process-group cleanup and deadlines.

### F27 — Feasibility-aware surrogate/refinement search

Path: [HyDesign/hydesign/search_simple_datacenter_with_hpp_sizing.py](../hydesign/search_simple_datacenter_with_hpp_sizing.py)

- **Action:** DELETE CANDIDATE.
- **Active status:** Historical/standalone; not on the standard primary or slack path.
- **Incoming Python users:** F39, F49, F52.
- **Notebook references:** None found.
- **Direct custom dependencies:** None.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** Different historical algorithm; not used by current joint or slack native-EGO paths. Archive experiment and migrate/retain tests before removal.

### F28 — First native-EGO runner plus shared configuration/frontier helpers

Path: [HyDesign/hydesign/sizing_native_hpp_sizing_base.py](../hydesign/sizing_native_hpp_sizing_base.py)

- **Action:** CONSOLIDATE.
- **Active status:** Required by primary execution/import/recovery path.
- **Incoming Python users:** F24, F29, F33, F34, F41, F44, F60, F64.
- **Notebook references:** N03, N05, N10, N12.
- **Direct custom dependencies:** F03, F12, F62.
- **Needed for slack:** Yes, directly or transitively before migration.
- **Unique functionality / reason:** Transfer ROOT/NATIVE_SETTINGS/config parsing/physical_inputs, long-path helper, shared history/frontier utilities. Required indirectly by primary, slack, finance and plots.

### F29 — Maximum-reliability fixed-HPP LCoE runner/recovery

Path: [HyDesign/hydesign/sizing_native_hpp_sizing_base_max_reliability.py](../hydesign/sizing_native_hpp_sizing_base_max_reliability.py)

- **Action:** CONSOLIDATE.
- **Active status:** Required by primary execution/import/recovery path.
- **Incoming Python users:** F30, F31, F32, F33, F45, F46, F47, F61.
- **Notebook references:** N12.
- **Direct custom dependencies:** F03, F04, F17, F28, F62.
- **Needed for slack:** Yes, directly or transitively before migration.
- **Unique functionality / reason:** Transfer annual_cost_from_dispatch and exact LCoE checkpoint recovery/frontier services needed by slack. Primary uses its cost reconstruction for old saved runs.

### F30 — Graded maximum-reliability experiment runner

Path: [HyDesign/hydesign/sizing_native_hpp_sizing_graded_max_reliability.py](../hydesign/sizing_native_hpp_sizing_graded_max_reliability.py)

- **Action:** MIGRATE.
- **Active status:** Historical/standalone; not on the standard primary or slack path.
- **Incoming Python users:** F46, F61.
- **Notebook references:** N11.
- **Direct custom dependencies:** F03, F05, F26, F29, F62.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** Not the primary joint runner or slack runner. Preserve unique resume/report/timeout behavior and historical graded scoring before retiring the entry point.

### F31 — Earlier graded runner snapshot

Path: [HyDesign/hydesign/sizing_native_hpp_sizing_graded_max_reliability_backup.py](../hydesign/sizing_native_hpp_sizing_graded_max_reliability_backup.py)

- **Action:** DELETE CANDIDATE.
- **Active status:** Historical/standalone; not on the standard primary or slack path.
- **Incoming Python users:** None identified by import analysis.
- **Notebook references:** None found.
- **Direct custom dependencies:** F03, F05, F26, F29, F62.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** No incoming maintained caller found; its worker commands still point to the non-backup runner and adapter, so it is not an isolated historical environment.

### F32 — Native-EGO target-slack runner and experiment loader

Path: [HyDesign/hydesign/sizing_native_hpp_sizing_target_slack_energy.py](../hydesign/sizing_native_hpp_sizing_target_slack_energy.py)

- **Action:** KEEP — slack energy alternative methodology.
- **Active status:** Required by protected slack path.
- **Incoming Python users:** F56.
- **Notebook references:** N09.
- **Direct custom dependencies:** F03, F08, F23, F26, F29, F62.
- **Needed for slack:** Yes, directly or transitively before migration.
- **Unique functionality / reason:** Keep fixed-design mode, LCoE frontier, independent phase deadlines, resume and recovery. Remove imports of prior runner generations by moving shared helpers.

### F33 — Current joint financial EGO runner and reporting

Path: [HyDesign/hydesign/sizing_native_joint_hpp_dc_sizing.py](../hydesign/sizing_native_joint_hpp_dc_sizing.py)

- **Action:** KEEP — primary active implementation.
- **Active status:** Required by primary execution/import/recovery path.
- **Incoming Python users:** F42, F43, F47, F60, F64.
- **Notebook references:** N04, N06, N07.
- **Direct custom dependencies:** F01, F09, F24, F26, F28, F29, F62.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** Retain fixed/design configuration, contained phases, independent recovery, revenue/penalty/IT batches, lifetime outputs and load-only paths.

### F34 — Earlier joint annual-value native runner

Path: [HyDesign/hydesign/sizing_native_joint_hpp_sizing_base.py](../hydesign/sizing_native_joint_hpp_sizing_base.py)

- **Action:** MIGRATE.
- **Active status:** Historical/standalone; not on the standard primary or slack path.
- **Incoming Python users:** F48.
- **Notebook references:** N08.
- **Direct custom dependencies:** F10, F28, F62.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** Legacy constrained-EMS/annual-value route. Common variable flags replace its structural role only, not its different objective/dispatch semantics.

### F35 — Integrated DC-load/dispatch MILP with fixed HPP

Path: [HyDesign/hydesign/sizing_simple_datacenter.py](../hydesign/sizing_simple_datacenter.py)

- **Action:** UNCERTAIN.
- **Active status:** Historical/standalone; not on the standard primary or slack path.
- **Incoming Python users:** F53, F57.
- **Notebook references:** N13, N14, N15, N16, N19.
- **Direct custom dependencies:** F19, F25.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** One MILP chooses load; not equivalent to outer EGO over IT capacity. Keep pending an explicit decision about legacy methodological reproducibility.

### F36 — Integrated DC-economics load/dispatch MILP

Path: [HyDesign/hydesign/sizing_simple_datacenter_with_dc_cost.py](../hydesign/sizing_simple_datacenter_with_dc_cost.py)

- **Action:** UNCERTAIN.
- **Active status:** Historical/standalone; not on the standard primary or slack path.
- **Incoming Python users:** F55, F57, F63.
- **Notebook references:** N14, N15.
- **Direct custom dependencies:** F16, F19, F25.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** Distinct objective/formulation, benchmarked against strengthening; preserve as legacy methodology until retirement is approved.

### F37 — Strengthened integrated DC-sizing MILP

Path: [HyDesign/hydesign/sizing_simple_datacenter_with_dc_cost_strengthened.py](../hydesign/sizing_simple_datacenter_with_dc_cost_strengthened.py)

- **Action:** UNCERTAIN.
- **Active status:** Historical/standalone; not on the standard primary or slack path.
- **Incoming Python users:** F38, F55, F58, F63.
- **Notebook references:** N15.
- **Direct custom dependencies:** F16, F19, F25.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** Unique presolve/valid inequalities and benchmark evidence. Do not discard as a duplicate merely because a new EGO route exists.

### F38 — HPP-cost reporting around strengthened DC MILP

Path: [HyDesign/hydesign/sizing_simple_datacenter_with_hpp_cost.py](../hydesign/sizing_simple_datacenter_with_hpp_cost.py)

- **Action:** UNCERTAIN.
- **Active status:** Historical/standalone; not on the standard primary or slack path.
- **Incoming Python users:** F58.
- **Notebook references:** N16.
- **Direct custom dependencies:** F17, F37.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** Required to reproduce the fixed-HPP cost-enabled sizing notebook; retains its parent MILP behavior.

### F39 — Earlier selectable feasibility-aware/native HPP search controller

Path: [HyDesign/hydesign/sizing_simple_datacenter_with_hpp_sizing.py](../hydesign/sizing_simple_datacenter_with_hpp_sizing.py)

- **Action:** MIGRATE.
- **Active status:** Historical/standalone; not on the standard primary or slack path.
- **Incoming Python users:** F49, F52, F59, F68, F69.
- **Notebook references:** N19.
- **Direct custom dependencies:** F14, F17, F25, F27, F62.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** New thesis work uses F33. Historical objective/EMS/search behavior and native evaluator patch need explicit archival treatment.

### F40 — DC-cost regression tests

Path: [HyDesign/hydesign/tests/test_cost_simple_datacenter.py](../hydesign/tests/test_cost_simple_datacenter.py)

- **Action:** KEEP — required supporting functionality.
- **Active status:** Test/validation module; not a production solver entry point.
- **Incoming Python users:** None identified by import analysis.
- **Notebook references:** None found.
- **Direct custom dependencies:** F16.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** Preserve raw/annualized-cost coverage.

### F41 — Lifetime-finance regression/replay tests

Path: [HyDesign/hydesign/tests/test_finance_simple_datacenter.py](../hydesign/tests/test_finance_simple_datacenter.py)

- **Action:** KEEP — required supporting functionality.
- **Active status:** Test/validation module; not a production solver entry point.
- **Incoming Python users:** None identified by import analysis.
- **Notebook references:** None found.
- **Direct custom dependencies:** F24, F28.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** Update configuration/path helper imports after transfer; retain native-finance comparison.

### F42 — IT sensitivity and delivered-LCoE tests

Path: [HyDesign/hydesign/tests/test_it_capacity_sensitivity.py](../hydesign/tests/test_it_capacity_sensitivity.py)

- **Action:** KEEP — required supporting functionality.
- **Active status:** Test/validation module; not a production solver entry point.
- **Incoming Python users:** None identified by import analysis.
- **Notebook references:** None found.
- **Direct custom dependencies:** F09, F24, F33, F47.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** Shares configuration fixture from F47; preserve fixed-IT semantics and energy boundary checks.

### F43 — Linear joint-penalty regression tests

Path: [HyDesign/hydesign/tests/test_linear_joint_penalty.py](../hydesign/tests/test_linear_joint_penalty.py)

- **Action:** KEEP — required supporting functionality.
- **Active status:** Test/validation module; not a production solver entry point.
- **Incoming Python users:** None identified by import analysis.
- **Notebook references:** None found.
- **Direct custom dependencies:** F09, F33, F47.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** Protect fixed coefficient, price scaling, objective sign and feasibility.

### F44 — Early native-runner tests and shared physical fixtures

Path: [HyDesign/hydesign/tests/test_native_hpp_sizing_base.py](../hydesign/tests/test_native_hpp_sizing_base.py)

- **Action:** CONSOLIDATE.
- **Active status:** Test/validation module; not a production solver entry point.
- **Incoming Python users:** F45, F47, F48, F61.
- **Notebook references:** None found.
- **Direct custom dependencies:** F03, F28, F62.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** Primary tests import scratch_directory/physical_result. Extract neutral fixtures before any legacy test retirement; retain old-objective coverage in archive.

### F45 — Fixed-LCoE maximum-availability adapter tests/benchmark

Path: [HyDesign/hydesign/tests/test_native_hpp_sizing_base_max_reliability.py](../hydesign/tests/test_native_hpp_sizing_base_max_reliability.py)

- **Action:** MIGRATE.
- **Active status:** Test/validation module; not a production solver entry point.
- **Incoming Python users:** F46.
- **Notebook references:** None found.
- **Direct custom dependencies:** F04, F20, F22, F25, F29, F44.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** Retarget shared tests to transferred helpers; retain reference EMS time-limit benchmark and old LCoE cases.

### F46 — Graded scoring/adapter tests and smoke helper

Path: [HyDesign/hydesign/tests/test_native_hpp_sizing_graded_max_reliability.py](../hydesign/tests/test_native_hpp_sizing_graded_max_reliability.py)

- **Action:** MIGRATE.
- **Active status:** Test/validation module; not a production solver entry point.
- **Incoming Python users:** None identified by import analysis.
- **Notebook references:** None found.
- **Direct custom dependencies:** F05, F29, F30, F45, F62.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** Retain exact penalty tests needed by slack; archive remaining graded workflow tests with its implementation.

### F47 — Primary joint financial model/recovery tests

Path: [HyDesign/hydesign/tests/test_native_joint_hpp_dc_sizing.py](../hydesign/tests/test_native_joint_hpp_dc_sizing.py)

- **Action:** KEEP — required supporting functionality.
- **Active status:** Test/validation module; not a production solver entry point.
- **Incoming Python users:** F42, F43.
- **Notebook references:** None found.
- **Direct custom dependencies:** F01, F09, F24, F25, F29, F33, F44, F62.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** Keep callable integration/smoke checks; eliminate old test-fixture and runner imports after helper transfers.

### F48 — Earlier joint-native adapter tests

Path: [HyDesign/hydesign/tests/test_native_joint_hpp_sizing_base.py](../hydesign/tests/test_native_joint_hpp_sizing_base.py)

- **Action:** MIGRATE.
- **Active status:** Test/validation module; not a production solver entry point.
- **Incoming Python users:** None identified by import analysis.
- **Notebook references:** None found.
- **Direct custom dependencies:** F10, F12, F16, F34, F44, F62.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** Separate common domain/reporting tests from old energy-EMS/annual-value assertions; preserve historical coverage.

### F49 — Feasibility-aware native-refinement tests

Path: [HyDesign/hydesign/tests/test_native_refinement_with_hpp_sizing.py](../hydesign/tests/test_native_refinement_with_hpp_sizing.py)

- **Action:** MIGRATE.
- **Active status:** Test/validation module; not a production solver entry point.
- **Incoming Python users:** None identified by import analysis.
- **Notebook references:** None found.
- **Direct custom dependencies:** F25, F27, F39, F52, F59.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** Belong to an alternative historical algorithm, not proof of current native-EGO equivalence; archive together if retired.

### F50 — Optional EI equivalence and parallel tests

Path: [HyDesign/hydesign/tests/test_parallel_ego_ei.py](../hydesign/tests/test_parallel_ego_ei.py)

- **Action:** KEEP — required supporting functionality.
- **Active status:** Test/validation module; not a production solver entry point.
- **Incoming Python users:** None identified by import analysis.
- **Notebook references:** None found.
- **Direct custom dependencies:** F01.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** Preserve False-mode/native equivalence and configuration-selected True behavior.

### F51 — Part 1 plotting checks

Path: [HyDesign/hydesign/tests/test_part1_plotting.py](../hydesign/tests/test_part1_plotting.py)

- **Action:** KEEP — required supporting functionality.
- **Active status:** Test/validation module; not a production solver entry point.
- **Incoming Python users:** None identified by import analysis.
- **Notebook references:** None found.
- **Direct custom dependencies:** F62, F64, F66, F67.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** Preserve validation gating, units, window selection and missing-data behavior; presently untracked.

### F52 — Feasibility-aware controller/surrogate tests

Path: [HyDesign/hydesign/tests/test_search_simple_datacenter_with_hpp_sizing.py](../hydesign/tests/test_search_simple_datacenter_with_hpp_sizing.py)

- **Action:** MIGRATE.
- **Active status:** Test/validation module; not a production solver entry point.
- **Incoming Python users:** F49.
- **Notebook references:** None found.
- **Direct custom dependencies:** F27, F39, F59.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** Archive with F27/F39 or retain optional algorithm; do not silently relabel as native EGO tests.

### F53 — Original EMS/inner-sizing regression tests

Path: [HyDesign/hydesign/tests/test_simple_datacenter.py](../hydesign/tests/test_simple_datacenter.py)

- **Action:** CONSOLIDATE.
- **Active status:** Test/validation module; not a production solver entry point.
- **Incoming Python users:** None identified by import analysis.
- **Notebook references:** None found.
- **Direct custom dependencies:** F19, F25, F35.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** Move shared physics cases to primary EMS tests; keep distinct served-energy/fluctuation and inner-MILP cases as legacy coverage.

### F54 — Primary maximum-availability EMS tests/reference comparison

Path: [HyDesign/hydesign/tests/test_simple_datacenter_max_reliability.py](../hydesign/tests/test_simple_datacenter_max_reliability.py)

- **Action:** KEEP — required supporting functionality.
- **Active status:** Test/validation module; not a production solver entry point.
- **Incoming Python users:** None identified by import analysis.
- **Notebook references:** None found.
- **Direct custom dependencies:** F19, F22, F25.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** Includes old-EMS comparison, so transfer or retain comparator fixtures before removing F19; preserve certificate and physics tests.

### F55 — Strengthened-versus-original DC MILP tests

Path: [HyDesign/hydesign/tests/test_simple_datacenter_strengthened.py](../hydesign/tests/test_simple_datacenter_strengthened.py)

- **Action:** UNCERTAIN.
- **Active status:** Test/validation module; not a production solver entry point.
- **Incoming Python users:** None identified by import analysis.
- **Notebook references:** None found.
- **Direct custom dependencies:** F19, F36, F37.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** Unique methodological comparison; keep while inner-MILP scope is undecided.

### F56 — Target-slack solver/adapter/history regression tests

Path: [HyDesign/hydesign/tests/test_simple_datacenter_target_slack_energy.py](../hydesign/tests/test_simple_datacenter_target_slack_energy.py)

- **Action:** KEEP — slack energy alternative methodology.
- **Active status:** Test/validation module; not a production solver entry point.
- **Incoming Python users:** None identified by import analysis.
- **Notebook references:** None found.
- **Direct custom dependencies:** F08, F21, F23, F32.
- **Needed for slack:** Yes, retained alternative's regression coverage.
- **Unique functionality / reason:** Mandatory protection for the retained alternative, including excess-count certificates and nonidentical binary/reported LOLH.

### F57 — Legacy DC-cost fixed/sizing integration tests

Path: [HyDesign/hydesign/tests/test_simple_datacenter_with_dc_cost.py](../hydesign/tests/test_simple_datacenter_with_dc_cost.py)

- **Action:** MIGRATE.
- **Active status:** Test/validation module; not a production solver entry point.
- **Incoming Python users:** None identified by import analysis.
- **Notebook references:** None found.
- **Direct custom dependencies:** F02, F11, F16, F19, F35, F36.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** Preserve cost equivalence cases; archive tests requiring the older energy EMS with that methodology.

### F58 — HPP costs/annualization and old-sizing integration tests

Path: [HyDesign/hydesign/tests/test_simple_datacenter_with_hpp_cost.py](../hydesign/tests/test_simple_datacenter_with_hpp_cost.py)

- **Action:** MIGRATE.
- **Active status:** Test/validation module; not a production solver entry point.
- **Incoming Python users:** None identified by import analysis.
- **Notebook references:** None found.
- **Direct custom dependencies:** F11, F12, F17, F37, F38.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** Retain shared native cost/annualization checks; separate strengthened sizing assertions.

### F59 — Legacy HPP sizing budget/history tests and fixtures

Path: [HyDesign/hydesign/tests/test_simple_datacenter_with_hpp_sizing.py](../hydesign/tests/test_simple_datacenter_with_hpp_sizing.py)

- **Action:** MIGRATE.
- **Active status:** Test/validation module; not a production solver entry point.
- **Incoming Python users:** F49, F52.
- **Notebook references:** None found.
- **Direct custom dependencies:** F14, F19, F39.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** Extract neutral fixtures used by search/refinement tests before archiving the legacy controller.

### F60 — Portable paths/relocated-result regression tests

Path: [HyDesign/hydesign/tests/test_thesis_paths.py](../hydesign/tests/test_thesis_paths.py)

- **Action:** KEEP — required supporting functionality.
- **Active status:** Test/validation module; not a production solver entry point.
- **Incoming Python users:** None identified by import analysis.
- **Notebook references:** None found.
- **Direct custom dependencies:** F28, F33, F62.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** Retarget helper imports while preserving Windows/Linux and legacy result mapping.

### F61 — Process timeout/recovery regression tests

Path: [HyDesign/hydesign/tests/test_timeout_graded_max_reliability.py](../hydesign/tests/test_timeout_graded_max_reliability.py)

- **Action:** KEEP — required supporting functionality.
- **Active status:** Test/validation module; not a production solver entry point.
- **Incoming Python users:** None identified by import analysis.
- **Notebook references:** None found.
- **Direct custom dependencies:** F25, F26, F29, F30, F44, F62.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** Useful for primary and slack despite graded name. Retarget shared fixtures and runner calls before removing graded code.

### F62 — Portable output roots and legacy result-path resolver

Path: [HyDesign/hydesign/thesis_paths.py](../hydesign/thesis_paths.py)

- **Action:** KEEP — required supporting functionality.
- **Active status:** Required by primary execution/import/recovery path.
- **Incoming Python users:** F24, F28, F29, F30, F31, F32, F33, F34, F39, F44, F46, F47, F48, F51, F60, F61, F63, F64, F68, F69.
- **Notebook references:** N01, N03, N04, N05, N06, N07, N08, N09, N10, N11, N12, N19.
- **Direct custom dependencies:** None.
- **Needed for slack:** Yes, directly or transitively before migration.
- **Unique functionality / reason:** Preserve HYDESIGN_RESULTS_DIR, moved archive support and generated-output isolation.

### F63 — Controlled strengthening benchmark CLI

Path: [HyDesign/scripts/benchmark_simple_datacenter_strengthening.py](../scripts/benchmark_simple_datacenter_strengthening.py)

- **Action:** UNCERTAIN.
- **Active status:** Historical/standalone; not on the standard primary or slack path.
- **Incoming Python users:** None identified by import analysis.
- **Notebook references:** None found.
- **Direct custom dependencies:** F02, F36, F37, F62.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** Unique comparative methodology, not an unused ordinary script. Keep with legacy inner-MILP research until archival decision.

### F64 — Shared Part 1 saved-result loading/plot styling

Path: [HyDesign/scripts/part1_plotting.py](../scripts/part1_plotting.py)

- **Action:** KEEP — required supporting functionality.
- **Active status:** Current saved-result plotting support.
- **Incoming Python users:** F51, F66, F67.
- **Notebook references:** None found.
- **Direct custom dependencies:** F25, F28, F33, F62.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** Update imports of old runner path helper; keep existing primary load-only reader and physical checks.

### F65 — Lowest-generation-week plot CLI

Path: [HyDesign/scripts/plot_lowest_renewable_week.py](../scripts/plot_lowest_renewable_week.py)

- **Action:** KEEP — required supporting functionality.
- **Active status:** Current saved-result plotting support.
- **Incoming Python users:** None identified by import analysis.
- **Notebook references:** None found.
- **Direct custom dependencies:** None.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** Different selection from Part 1 worst-service-week; preserve both meanings. Share presentation utilities only if numerical window choice remains unchanged.

### F66 — Part 1 multi-run comparison CLI

Path: [HyDesign/scripts/plot_part1_compare_runs.py](../scripts/plot_part1_compare_runs.py)

- **Action:** KEEP — required supporting functionality.
- **Active status:** Current saved-result plotting support.
- **Incoming Python users:** F51.
- **Notebook references:** None found.
- **Direct custom dependencies:** F64.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** Keep saved-data-only plotting and confounding/target checks.

### F67 — Part 1 single-run plot CLI

Path: [HyDesign/scripts/plot_part1_single_run.py](../scripts/plot_part1_single_run.py)

- **Action:** KEEP — required supporting functionality.
- **Active status:** Current saved-result plotting support.
- **Incoming Python users:** F51.
- **Notebook references:** None found.
- **Direct custom dependencies:** F64.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** Keep full/zoom design-space, power/energy units and failed-hours-then-EENS weekly selection.

### F68 — Legacy feasibility-aware/native comparison CLI

Path: [HyDesign/scripts/validate_feasibility_with_hpp_sizing.py](../scripts/validate_feasibility_with_hpp_sizing.py)

- **Action:** MIGRATE.
- **Active status:** Historical/standalone; not on the standard primary or slack path.
- **Incoming Python users:** None identified by import analysis.
- **Notebook references:** None found.
- **Direct custom dependencies:** F12, F39, F62.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** Retain evidence with historical algorithm; a new joint-run smoke test would not reproduce this comparison.

### F69 — Legacy fixed-DC HPP validation CLI

Path: [HyDesign/scripts/validate_with_hpp_sizing.py](../scripts/validate_with_hpp_sizing.py)

- **Action:** MIGRATE.
- **Active status:** Historical/standalone; not on the standard primary or slack path.
- **Incoming Python users:** None identified by import analysis.
- **Notebook references:** None found.
- **Direct custom dependencies:** F12, F14, F39, F62.
- **Needed for slack:** No standard slack execution dependency identified.
- **Unique functionality / reason:** Transfer common domain/timeout/physical checks; preserve methodology-specific assertions separately.

## Appendix B. Notebook inventory and migration boundaries

These are the 19 thesis-added notebooks identified relative to the local native baseline. Keep native notebooks unchanged. References below are source references, not proof that every module is called; several notebooks clear old modules from the kernel cache.

### N01 — constant_output_thjis_validation.ipynb

[HyDesign/docs/notebooks/constant_output_thjis_validation.ipynb](../docs/notebooks/constant_output_thjis_validation.ipynb)

Custom references: F15, F62.

Historical constant-output benchmark; keep with F15/F18 and its YAML until explicit archival decision.

### N02 — simple_datacenter.ipynb

[HyDesign/docs/notebooks/simple_datacenter.ipynb](../docs/notebooks/simple_datacenter.ipynb)

Custom references: F02, F25.

Legacy fixed-load energy-EMS evaluation; migrate current-thesis presentation only, preserving old method for reproducibility.

### N03 — simple_datacenter_finance_validation.ipynb

[HyDesign/docs/notebooks/simple_datacenter_finance_validation.ipynb](../docs/notebooks/simple_datacenter_finance_validation.ipynb)

Custom references: F24, F28, F62.

Keep finance validation/replay; replace F28 helper import after utility transfer.

### N04 — simple_datacenter_fixed_16mw_reliability_sweep.ipynb

[HyDesign/docs/notebooks/simple_datacenter_fixed_16mw_reliability_sweep.ipynb](../docs/notebooks/simple_datacenter_fixed_16mw_reliability_sweep.ipynb)

Custom references: F02, F09, F24, F33, F62.

Keep fixed-16-MW reliability sweep; preserve its effective bounds/revenue and revise stale display labels separately.

### N05 — simple_datacenter_hpp_sizing_base.ipynb

[HyDesign/docs/notebooks/simple_datacenter_hpp_sizing_base.ipynb](../docs/notebooks/simple_datacenter_hpp_sizing_base.ipynb)

Custom references: F02, F03, F28, F62.

Legacy constrained-EMS native HPP sizing; archive or preserve as a distinct method, not silently convert.

### N06 — simple_datacenter_joint_hpp_dc_financial_sizing.ipynb

[HyDesign/docs/notebooks/simple_datacenter_joint_hpp_dc_financial_sizing.ipynb](../docs/notebooks/simple_datacenter_joint_hpp_dc_financial_sizing.ipynb)

Custom references: F02, F09, F24, F33, F62.

Keep primary current financial workflow; simplify imports after consolidation without changing modes/overrides.

### N07 — simple_datacenter_joint_hpp_dc_sizing.ipynb

[HyDesign/docs/notebooks/simple_datacenter_joint_hpp_dc_sizing.ipynb](../docs/notebooks/simple_datacenter_joint_hpp_dc_sizing.ipynb)

Custom references: F02, F09, F33, F62.

Earlier presentation of current joint runner; consider merging presentation into N06, preserving effective configuration.

### N08 — simple_datacenter_joint_hpp_sizing_base.ipynb

[HyDesign/docs/notebooks/simple_datacenter_joint_hpp_sizing_base.ipynb](../docs/notebooks/simple_datacenter_joint_hpp_sizing_base.ipynb)

Custom references: F02, F10, F34, F62.

Older annual-value joint workflow; preserve its distinct EMS/objective if archived.

### N09 — simple_datacenter_lcoe_reliability_target_slack_energy.ipynb

[HyDesign/docs/notebooks/simple_datacenter_lcoe_reliability_target_slack_energy.ipynb](../docs/notebooks/simple_datacenter_lcoe_reliability_target_slack_energy.ipynb)

Custom references: F32, F62.

Keep complete target-slack fixed-case/frontier/resume workflow.

### N10 — simple_datacenter_lcoe_reliability_with_hpp_sizing.ipynb

[HyDesign/docs/notebooks/simple_datacenter_lcoe_reliability_with_hpp_sizing.ipynb](../docs/notebooks/simple_datacenter_lcoe_reliability_with_hpp_sizing.ipynb)

Custom references: F28, F62.

Legacy constrained-EMS LCoE frontier; preserve method and saved data if archived.

### N11 — simple_datacenter_lcoe_reliability_with_hpp_sizing_graded_max_reliability.ipynb

[HyDesign/docs/notebooks/simple_datacenter_lcoe_reliability_with_hpp_sizing_graded_max_reliability.ipynb](../docs/notebooks/simple_datacenter_lcoe_reliability_with_hpp_sizing_graded_max_reliability.ipynb)

Custom references: F30, F62.

Historical graded max-reliability frontier; archive only after shared helper/tests transfer.

### N12 — simple_datacenter_lcoe_reliability_with_hpp_sizing_max_reliability.ipynb

[HyDesign/docs/notebooks/simple_datacenter_lcoe_reliability_with_hpp_sizing_max_reliability.ipynb](../docs/notebooks/simple_datacenter_lcoe_reliability_with_hpp_sizing_max_reliability.ipynb)

Custom references: F28, F29, F62.

Historical fixed-rejection max-reliability frontier; retain comparison evidence and LCoE recovery needed by slack.

### N13 — simple_datacenter_sizing.ipynb

[HyDesign/docs/notebooks/simple_datacenter_sizing.ipynb](../docs/notebooks/simple_datacenter_sizing.ipynb)

Custom references: F02, F35.

Distinct integrated load-and-dispatch MILP; requires explicit retention/archival decision.

### N14 — simple_datacenter_sizing_with_dc_cost.ipynb

[HyDesign/docs/notebooks/simple_datacenter_sizing_with_dc_cost.ipynb](../docs/notebooks/simple_datacenter_sizing_with_dc_cost.ipynb)

Custom references: F02, F35, F36.

Distinct DC-economic integrated MILP; preserve alongside strengthening benchmark.

### N15 — simple_datacenter_sizing_with_dc_cost_strengthened.ipynb

[HyDesign/docs/notebooks/simple_datacenter_sizing_with_dc_cost_strengthened.ipynb](../docs/notebooks/simple_datacenter_sizing_with_dc_cost_strengthened.ipynb)

Custom references: F02, F35, F36, F37.

Strengthened DC-sizing MILP; preserve unique methodological benchmark pending decision.

### N16 — simple_datacenter_sizing_with_hpp_cost.ipynb

[HyDesign/docs/notebooks/simple_datacenter_sizing_with_hpp_cost.ipynb](../docs/notebooks/simple_datacenter_sizing_with_hpp_cost.ipynb)

Custom references: F02, F12, F35, F38.

HPP-cost reporting on strengthened DC MILP; preserve with that method.

### N17 — simple_datacenter_with_dc_cost.ipynb

[HyDesign/docs/notebooks/simple_datacenter_with_dc_cost.ipynb](../docs/notebooks/simple_datacenter_with_dc_cost.ipynb)

Custom references: F02, F11, F25.

Legacy DC-cost fixed evaluation; retain cost tests and historical EMS semantics.

### N18 — simple_datacenter_with_hpp_cost.ipynb

[HyDesign/docs/notebooks/simple_datacenter_with_hpp_cost.ipynb](../docs/notebooks/simple_datacenter_with_hpp_cost.ipynb)

Custom references: F02, F12, F25.

Legacy HPP-cost fixed evaluation; retain native-cost/accounting comparisons and method provenance.

### N19 — simple_datacenter_with_hpp_sizing.ipynb

[HyDesign/docs/notebooks/simple_datacenter_with_hpp_sizing.ipynb](../docs/notebooks/simple_datacenter_with_hpp_sizing.ipynb)

Custom references: F35, F39, F62.

Earlier selectable feasibility-aware/native HPP search; migrate current usage, archive algorithm and comparison evidence.

## Appendix C. How to use this report for the cleanup review

1. Approve the proposed primary/slack ownership and the helper transfers independently of deletion.
2. Decide whether the legacy integrated MILP, constant-output benchmark and earlier search/penalty experiments stay runnable or are archived at a reproducible commit.
3. Identify external HPC launch commands before changing module names.
4. Implement one transfer at a time, with the regression gates in section 12.
5. Approve individual deletion groups only after both maintained-source and external callers are accounted for.

No existing output folders, historical runs, weather data or native HyDesign modules are deletion candidates in this code-consolidation plan.

