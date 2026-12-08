# MSc thesis research context

## Source and scope

Use this AGENTS.md file as the primary research context for routine development, optimization and plotting tasks.

Consult [Mikkel_MSc_Thesis_Research_direction.pdf](Mikkel_MSc_Thesis_Research_direction.pdf) when planning new investigations, making methodological decisions or when additional research context is required.

The document defines the revised thesis direction shared with the supervisors and takes precedence over earlier exploratory proposals. The research direction and commercial assumptions reflect the current proposed plan as of 2026-12-03 and remain subject to supervisor feedback.

A research plan is not authorization to implement every planned feature or start long experiments.

This Git repository is the outer `MSc Modelling` folder; model code and notebooks are under `HyDesign/`. Preserve the distinction between agreed research boundaries, implemented functionality and unresolved assumptions. If code and the direction document differ, explain the difference rather than silently changing the model or describing planned work as implemented.

## Objective and required investigations

Determine how renewable hybrid power plants (HPPs) and data centers (DCs) can be sized and integrated to create economic value, and how workload flexibility changes generation/storage requirements and integrated investment performance. Investigate the value of flexibility rather than presupposing that it is beneficial.

1. **Part 1 / RQ1 — Optimal sizing:** The main investigation fixes an inflexible DC and sizes wind, PV and battery power/energy. Study reliability, renewable overbuilding, curtailment, storage requirements, costs and prolonged low-generation periods (Dunkelflaute). A smaller, required Part 1B fixes the HPP and sizes an inflexible DC; the Thijs van Waveren configuration is a possible benchmark, not a mandatory case.
2. **Part 2 / RQ2 — Workload flexibility:** This is the primary model development. Introduce temporal shifting of a share of incoming work, with limited delay and completion requirements. Compare flexible and inflexible cases with the same installed IT capacity and incoming workload, including spare processing capacity. Retain the fully utilized Part 1 case as a separate economic benchmark. Fix IT capacity and incoming work while reoptimizing HPP capacities; investigate reduced infrastructure investment and computing value, accounting for workload-specific revenue/service requirements.
3. **Part 3 / RQ3 — Integrated value creation:** Select an existing Vattenfall wind farm, fix wind capacity and jointly size additional PV, battery power/energy and installed IT capacity. Compare inflexible and flexible DCs at the same incoming utilization relative to installed capacity; absolute computing volume may change with DC size. Compare standalone wind with the two integrated cases, including wind exports only in post-processing. Report additional integration value as `NPV_integrated_adjusted - NPV_wind_standalone`.

**Optional, not prerequisites:** multiple weather years/design robustness for a fixed DC; flexible versus inflexible DC sizing for a fixed HPP; application to an existing PV plant. Do not expand these into extensive studies unless requested. Optional flexible DC sizing does not make the smaller inflexible Part 1B optional.

## System boundaries and finance

- Wind, PV and batteries supply the DC. Neither the DC nor the battery imports public-grid electricity. All sizing and operational optimization remains off-grid.
- In Part 3 only the existing wind asset retains export access; added PV and batteries support the DC exclusively. Electricity imports, market optimization, battery trading and explicit PPA modelling are outside scope.
- Retain the whole-system objective `max NPV_system / PV(CAPEX_system)`, implemented as `NPV_over_PV_CAPEX_system`. The denominator is discounted **lifetime** capital expenditure, not initial CAPEX. Report NPV, the ratio, IRR, CAPEX and relevant technical indicators. Annualized value and delivered LCOE are additional reporting metrics, not replacement objectives for this direction.
- Reliability is a mandatory feasibility requirement. Preserve the current hourly firm-load definition and validation: failure when unmet facility power exceeds the configured tolerance; reliability is the successful-hour fraction, not energy served or EENS. Keep targets configurable. The current shared YAML uses 99.9% and a 0.001 MW tolerance; these are current defaults, not universal assumptions imposed by the PDF.
- Outer-search penalties guide exploration; they do not waive final reliability or physical validation. Distinguish feasible incumbents, certified bounds, unresolved solves and proven optima. Workload completion/service requirements for the planned flexible model need explicit definition; do not silently reuse firm-hour reliability for flexible work.
- The current proposed assumption for Part 3 is to include the full modelled wind investment cost and project lifetime. This is a simplified total-system investment perspective, not acquisition valuation or treatment of wind CAPEX as sunk. Identical wind investment costs cancel in additional NPV, but still affect ratio-based sizing. This assumption remains subject to supervisor feedback and must not be changed without explicit instruction.
- The assumed ownership is Vattenfall (possibly with other investors) for wind and the DC developer for added PV, BESS and computing infrastructure. Do not model allocation of value between owners; PPA/joint-venture arrangements are potential commercial interpretations only.

## Optimization versus post-processing

Keep optimized capacities and hourly dispatch unchanged when assessing exports. Prioritize available PV for local use in the post-processing allocation; account consistently for actual DC supply and battery charging/discharging, then allocate wind to the remaining local requirement. Remaining wind may be exported subject to existing export capacity. Do not treat all curtailment as exportable wind or double-count stored electricity.

Use consistent hourly prices and financial assumptions for standalone wind and residual wind exports. The loss of wind export revenue is the opportunity cost of supplying the DC; avoid double-counting it when comparing complete scenario cash flows. Add remaining export revenue in financial post-processing and recalculate NPV, NPV/PV(CAPEX) and IRR. Label these as **export-adjusted assessments of off-grid-optimized designs**, not designs optimized for combined market and computing revenue.

## Implementation status and open decisions

Status updated after final local validation and approval of the structural consolidation on 2026-12-08; verify actual call paths before future changes. A short HPC validation of the cleaned framework is still pending before merging `clean_up`.

Update this section whenever a major modelling capability has been implemented and validated. Distinguish between functionality that is planned, under development, implemented and validated. Do not describe functionality as completed solely because implementation has started.

- **Implemented foundation:** fixed-load evaluation, fixed-HPP DC sizing, HPP sizing and joint HPP–DC sizing; constant inflexible demand; CPLEX maximum-reliability dispatch; native Parallel EGO with an optional separate updated-incumbent EI module; physical/reliability validation; integrated lifetime finance, saved results and sensitivity/reporting workflows. These capabilities do not imply that all revised thesis investigations have been completed.
- **Current entry points:** `HyDesign/hydesign/assembly/hpp_assembly_simple_datacenter_joint_hpp_dc_sizing.py`, `HyDesign/hydesign/sizing_native_joint_hpp_dc_sizing.py`, `HyDesign/hydesign/ems/ems_simple_datacenter_max_reliability.py`, and `HyDesign/hydesign/finance/finance_simple_datacenter.py`. Shared assumptions are in `HyDesign/hydesign/examples/thesis_simple_datacenter/simple_datacenter.yml`; notebook overrides can differ. The current financial notebook is `HyDesign/docs/notebooks/simple_datacenter_joint_hpp_dc_financial_sizing.ipynb`.
- **Consolidated ownership:** the maximum-reliability EMS owns its physical constraints, solution extraction and OpenMDAO interface. The joint economic adapter uses `hpp_assembly_simple_datacenter_with_hpp_cost_max_reliability.py` for physics and native generation/cost components. Shared configuration/vector helpers are in `simple_datacenter_sizing_utils.py`, physical/reliability checks in `metrics_simple_datacenter.py`, and portable paths in `thesis_paths.py`. Keep the established `process_control_graded_max_reliability.py` name for current process/HPC compatibility; it is not a retained graded-search methodology.
- **Four configurations:** use the joint runner's existing fixed/design variable flags for fixed HPP/fixed DC, fixed DC/HPP sizing, fixed HPP/DC sizing, and joint sizing. All-fixed bypasses EGO. Installed IT capacity times PUE determines facility demand. The separate `simple_datacenter_fixed_evaluation.ipynb` presents the all-fixed current method; it does not recreate the retired energy-maximizing EMS.
- **Validated consolidation:** all 133 regression tests passed together. Saved fixed-16-MW HPC job `30655216` passed independent recovery, financial reconstruction, assembly replay and Part 1 plotting; fresh local 30/60-second EMS solves both achieved 7 failed hours (99.920091%) with strict physical validation. Archived-dispatch finances reproduce the saved results; fresh solves may select different schedules within solver tolerances. Match saved effective settings when comparing runs, distinguish EMS limits from recovery-process budgets, and do not infer a regression from dispatch differences alone. See the cleanup report for the comparison, solver-version limitation and pending HPC validation; no production assumptions were changed.
- **Retired by explicit decision:** target-slack energy, integrated/strengthened DC-sizing MILPs, earlier served-energy EMS, feasibility-aware/budgeted search, fixed/graded rejection sizing, superseded joint sizing and Thijs constant-output validation are no longer active methods. Their complete pre-cleanup source, research context and plotting tests are preserved in GitHub commit `88ee0e5a8644f371a2c516321a70a1286d581e3e`. Do not recreate legacy/archive source folders or import retired modules. Preserve historical saved-data loading through current readers. See [cleanup implementation report](HyDesign/docs/code_cleanup_implementation.md) for transfers, validation and limitations; the earlier investigation report reflects the scope before this retirement decision.
- **Current operational assumptions:** one representative hourly year, constant facility demand derived from installed IT capacity and PUE, and no operational degradation; lifetime finance repeats that operating year and accounts for configured replacement expenditures. Preserve these conventions unless a task explicitly changes them; do not imply multi-year weather dispatch is already performed.
- **Planned, not yet implemented in the current joint workflow:** temporal workload shifting, separate incoming/processed workload and firm/flexible service/revenue accounting, and the Part 3 standalone-wind/export-allocation/export-adjusted financial comparison. Earlier grid-import or market-dispatch proposals do not belong to the revised scope.
- **Requires evidence or supervisor feedback:** realistic flexibility shares, maximum delays, utilization, completion requirements and firm/flexible revenues; final industrial asset selection and site/price data; actual asset valuation, remaining lifetime, contractual obligations, export capability and electrical configuration. The PDF lists candidate wind farms, not a final selection. Use literature and clearly labelled sensitivity assumptions where commercial data are unavailable; do not invent settled values.

## Development, documentation and results

- Reuse validated native HyDesign components and existing thesis interfaces. Keep changes small, readable and computationally efficient; preserve native files and existing workflows unless explicitly authorized otherwise. Inspect the active workflow rather than assuming legacy notebooks use the same EMS/objective. Keep implementation details in supporting Python modules and notebook configuration/workflows simple.
- Validate new physics/accounting on small cases and existing reference designs before short optimization pilots. Do not launch long HPC batches or optional studies automatically. Preserve solver/physical checks, archived results and uncommitted changes; do not silently alter objectives, bounds or numerical assumptions while reorganizing code or plots.
- Use consistent terms: installed IT capacity [MW_IT], facility electrical demand [MW], incoming computing work, processed computing work, wind/PV capacity (state AC/DC basis), battery power [MW] and nominal/usable energy [MWh]. Keep hour-based firm reliability, workload completion and EENS distinct. Identify the energy boundary of revenue and LCOE; never equate total generation with delivered facility energy.
- Document each run's research question, fixed/optimized variables, effective assumptions, data provenance, solver limits and validation status. Compare flexibility cases on the prescribed common capacity/workload or utilization basis. Distinguish whole-system investment from incremental value creation and optimized from post-processed financial metrics.
- ## Plotting and research results

- Produce clean, thesis-quality figures with consistent technology colors, terminology, fonts, units and visual conventions across all investigations.
- Save figures in both PNG and PDF formats.
- Implement reusable plotting scripts rather than duplicating plotting code across notebooks.
- Generate figures from saved optimization results without rerunning the optimization.
- Distinguish optimization diagnostics from scientific results.
- Clearly identify feasible and independently validated designs.
- Identify reliability targets versus achieved values, shortfalls, storage SOC limits and the time/weather basis where relevant.
- Use actual saved results. Do not invent missing data or silently interpolate missing results.
- Ensure that each main research figure supports a research question or helps explain a technical or economic finding.
- Do not present heuristic or time-limited results as certified global optima.
- Reuse `HyDesign/hydesign/thesis_paths.py`: generated runs, CSVs, figures and logs belong under outer `results/`, or `HYDESIGN_RESULTS_DIR` on HPC. Preserve timestamped run organization and effective configurations; support plotting saved results without rerunning optimization. Keep generated outputs out of Git and do not move/delete historical data or essential input datasets without instruction.
