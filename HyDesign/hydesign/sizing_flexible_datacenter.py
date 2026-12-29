"""Fixed-design evaluation and native Parallel EGO for the workload pathway."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
from uuid import uuid4

import numpy as np
import pandas as pd

from hydesign.assembly.hpp_assembly_flexible_datacenter import (
    DEFAULT_BETA, HPPFlexibleDatacenter, sizing_bounds, sizing_objective, validate_design, workload_revenue,
)
from hydesign.metrics_simple_datacenter import validate_dispatch_policy
from hydesign.ems.ems_flexible_datacenter import validate_workload_options
from hydesign.assembly.hpp_assembly_simple_datacenter_joint_hpp_dc_sizing import (
    IT_NAME, RATIO_OBJECTIVE, VARIABLE_NAMES,
)
from hydesign.finance.finance_simple_datacenter import (
    CAPEX_INPUTS, OPEX_INPUTS, FINANCE_PARAMETERS, OUTPUT_NAMES, finance_simple_datacenter, reconstruct_costs,
)
from hydesign.metrics_flexible_datacenter import validate_workload
from hydesign.metrics_simple_datacenter import check_dc_accounting
from hydesign.simple_datacenter_sizing_utils import ROOT, physical_inputs, read_configuration, write_json_atomic
from hydesign.sizing_native_joint_hpp_dc_sizing import prepare_configuration, _run_phase, _worker
from hydesign.thesis_paths import output_directory, results_path

CONFIG = ROOT / "hydesign/examples/thesis_simple_datacenter/simple_datacenter.yml"
MODULE = "hydesign.sizing_flexible_datacenter"


def read_dispatch(record, directory):
    """Read the checksummed hourly archive, including both SOC boundaries."""
    archive = directory / record["dispatch_file"]
    if sha256(archive.read_bytes()).hexdigest() != record["dispatch_sha256"]:
        raise ValueError("Dispatch checksum mismatch")
    with np.load(archive, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def evaluation_row(record):
    """Flat, replayable calibration inputs and solver evidence for a completed evaluation."""
    row = dict(zip(VARIABLE_NAMES, record["design"]))
    for key in ("status", "pid", "completed_at", "seconds", "sizing_score", "physical_validation_passed",
                "dispatch_file", "dispatch_sha256", "error"):
        row[key] = record.get(key)
    if not record.get("economics"):
        return row
    for field in ("metrics", "economics", "scoring"):
        row.update({k: v for k, v in record.get(field, {}).items() if not isinstance(v, dict)})
    solver = record["solver_status"]
    stage = solver["stages"][0]
    row.update(solver_termination=solver["termination"], solver_optimal=solver["optimal"],
               cplex_seconds=stage["seconds"], cplex_status_code=stage["status_code"],
               ems_objective=stage["objective"], ems_best_bound=stage["best_bound"])
    for key in ("absolute_objective_gap", "binary_failed_hours", "flexible_quota_missed",
                "backlog_penalty_budget_mwh", "backlog_penalty_mwh", "battery_regularisation_mwh",
                "battery_throughput_penalty_budget_mwh", "battery_throughput_mwh"):
        if key in solver:
            row[key] = solver[key]
    row.update(solver.get("certificate") or {})
    return row


def export_csv(result):
    """Write missing CSVs without overwriting an archived run's original exports."""
    record = result.get("fixed") or result.get("best")
    if record is None:
        return
    directory = Path(result["run_directory"])
    out = directory / "csv"
    if (out / "hourly_dispatch.csv").exists() and (out / "annual_summary.csv").exists():
        return
    data = read_dispatch(record, directory / "evaluations")
    soc = data.pop("soc_mwh")
    hourly = pd.DataFrame(data)
    hourly.insert(0, "hour_of_year", np.arange(1, len(hourly)+1))
    hourly["soc_start_mwh"] = soc[:-1]
    hourly["soc_end_mwh"] = soc[1:]
    cfg, solver = result["configuration"], record["solver_status"]
    summary = evaluation_row(record)
    summary.update({k: cfg[k] for k in ("wcr", "pue", "flexible_share", "delay_hours",
        "reliability_target", "flexible_target", "epsilon_mw", "datacenter_firm_revenue_per_mwh_it")})
    summary.update(workload_revenue(cfg, record["metrics"]))
    if cfg.get("epsilon_work") is not None:
        summary["epsilon_work"] = cfg["epsilon_work"]
        summary["epsilon_mw"] = cfg["epsilon_work"] * cfg["pue"] * cfg.get("active_power_factor", 1.)
    summary.update(run_directory=str(directory), independently_validated=record.get("independently_validated", False),
                   evaluated_designs=result.get("evaluated_designs"), run_seconds=result.get("seconds"),
                   final_status=result.get("final_status"))
    # Backfill historical exports only with diagnostics actually recorded at solve time.
    summary.update({k: v for k, v in solver.items() if k.startswith("flexible_deficit_")})
    out.mkdir(exist_ok=True)
    for name, frame in (("hourly_dispatch", hourly), ("annual_summary", pd.DataFrame([summary]))):
        destination = out / (name + ".csv")
        if destination.exists():
            continue
        temporary = out / (name + "_" + uuid4().hex + ".tmp")
        frame.to_csv(temporary, index=False)
        temporary.replace(destination)


def fixed_variables(capacity):
    variables = read_configuration(CONFIG)["variables"]
    for var in variables.values():
        var["var_type"] = "fixed"
    variables[IT_NAME] = dict(var_type="fixed", value=capacity, limits=[1., 50.], types="float")
    return variables


def replay(record, directory, cfg, bounds=None):
    """Independently recover service and lifetime economics from archived hourly operation."""
    d = record["design"]
    validate_design(d, cfg["variables"])
    validate_dispatch_policy(cfg, record["solver_status"])
    hourly = read_dispatch(record, directory)
    soc = hourly.pop("soc_mwh")
    if len(hourly["wind_mw"]) != 8760:
        raise ValueError("Expected 8760 hourly intervals")
    metrics = validate_workload(hourly, soc, record["solver_status"], capacity=d[-1],
        active_power_factor=cfg.get("active_power_factor", 1.), epsilon_work=cfg.get("epsilon_work"),
        power=d[-3], energy=d[-3]*d[-2], depth=cfg["battery_depth_of_discharge"],
        efficiency=cfg["battery_charge_efficiency"], initial_soc=cfg["battery_initial_soc"],
        **{k: cfg[k] for k in ("wcr", "flexible_share", "delay_hours", "reliability_target",
                               "flexible_target", "epsilon_mw", "pue")})
    rate = cfg["datacenter_firm_revenue_per_mwh_it"]
    factor = cfg.get("flexible_revenue_factor", 1.)
    economics = record["economics"]
    if record["solver_status"].get("flexible_revenue_factor", 1.) != factor:
        raise ValueError("Archived dispatch and financial revenue factors differ")
    # Reprice each hourly stream independently before replaying lifetime cash flows.
    firm_payment = float((hourly["firm_processed"] * rate).sum())
    flexible_payment = float((hourly["flexible_processed"] * (rate*factor)).sum())
    checked = dict(firm_revenue=firm_payment, flexible_revenue=flexible_payment,
                   Revenue_dc=firm_payment+flexible_payment)
    if "flexible_revenue_factor" in cfg:
        potential_firm = float(hourly["firm_arrivals"].sum()) * rate
        potential_flexible = float(hourly["flexible_arrivals"].sum()) * (rate*factor)
        checked.update(flexible_revenue_factor=factor, datacenter_firm_revenue_per_mwh_it=rate,
                       datacenter_flexible_revenue_per_mwh_it=rate*factor,
                       firm_forgone_revenue=potential_firm-firm_payment,
                       flexible_forgone_revenue=potential_flexible-flexible_payment,
                       forgone_revenue=potential_firm+potential_flexible-firm_payment-flexible_payment)
    for key, value in checked.items():
        np.testing.assert_allclose(economics[key], value, rtol=1e-10, atol=1e-6, err_msg=key)
    check_dc_accounting(cfg, d, hourly, economics)
    costs = reconstruct_costs(cfg, d, hourly["wind_mw"])
    for key in costs.keys() & economics.keys():
        np.testing.assert_allclose(economics[key], costs[key], rtol=1e-9, atol=1e-6, err_msg=key)
    inputs = {k: costs[k] for k in CAPEX_INPUTS + OPEX_INPUTS}
    inputs.update(served_it_energy_mwh=metrics["firm_processed_mwh"]+metrics["flexible_processed_mwh"],
                  datacenter_firm_revenue_per_mwh_it=rate,
                  firm_processed_mwh=metrics["firm_processed_mwh"],
                  flexible_processed_mwh=metrics["flexible_processed_mwh"], flexible_revenue_factor=factor)
    model = finance_simple_datacenter(**{k: cfg[k] for k in FINANCE_PARAMETERS})
    finance = dict(zip(OUTPUT_NAMES, model.compute(**inputs)))
    for k in ("Revenue_dc", "NPV_system", "CAPEX_PV_system", RATIO_OBJECTIVE):
        np.testing.assert_allclose(record["economics"][k], finance[k], rtol=1e-10, atol=1e-7)
    # Historical records predate the combined objective. Preserve their original scoring.
    if "flexible_penalty_beta" in cfg:
        if bounds is None:
            bounds = sizing_bounds(cfg, cfg["variables"])
        rebuilt = dict(costs, **{key: finance[key] for key in ("Revenue_dc", "NPV_system",
                                                              "CAPEX_PV_system", RATIO_OBJECTIVE)})
        rebuilt["net_annual_value_system"] = (finance["Revenue_dc"] - costs["annualized_cost_hpp"]
                                               - costs["annualized_cost_dc"])
        scoring = sizing_objective(rebuilt, metrics, cfg["reliability_target"], bounds)
        for key, value in scoring.items():
            np.testing.assert_allclose(record["scoring"][key], value, rtol=1e-10, atol=1e-10, err_msg=key)
        np.testing.assert_allclose(record["sizing_score"], scoring["penalized_objective"], rtol=1e-10, atol=1e-10)
        for key, value in metrics.items():
            if key != "physical_residuals":
                if value is None:
                    if record["metrics"][key] is not None:
                        raise ValueError(f"Inactive class has a reported {key}")
                else:
                    np.testing.assert_allclose(record["metrics"][key], value, rtol=1e-10, atol=1e-9, err_msg=key)
        if not record["physical_validation_passed"] or record["status"] != (
                "FEASIBLE" if metrics["targets_met"] else "BELOW_TARGET"):
            raise ValueError("Archived candidate classification differs from replay")
    return dict(record, metrics=metrics, independently_validated=True)


def recover(evaluations, cfg, bounds, sizing, started_at):
    """Rank by economics and independently replay in descending order until accepted."""
    rows, candidates, errors = [], [], []
    for path in evaluations.glob("*.json"):
        try:
            record = json.loads(path.read_bytes())
            row = evaluation_row(record)
            row.update(record_file=path.name, elapsed_seconds=row["completed_at"]-started_at)
            rows.append(row)
            if record.get("economics") and (not sizing or row["targets_met"]):
                candidates.append((row[RATIO_OBJECTIVE], path))
        except (ValueError, KeyError, TypeError, OSError) as exc:
            if not sizing:
                raise
            errors.append(dict(record_file=path.name, error=str(exc)))
    rows.sort(key=lambda r: r["completed_at"])
    if rows:
        history = pd.DataFrame(rows)
        history.insert(0, "evaluation_index", np.arange(1, len(rows)+1))
        history.to_csv(evaluations.parent / "evaluations.csv", index=False)
    fixed = best = None
    for _, path in sorted(candidates, reverse=True):
        try:
            recovered = replay(json.loads(path.read_bytes()), evaluations, cfg, bounds)
        except (ValueError, KeyError, TypeError, OSError, AssertionError) as exc:
            if not sizing:
                raise
            errors.append(dict(record_file=path.name, error=str(exc)))
            continue
        if not sizing:
            fixed = recovered
        if recovered["metrics"]["targets_met"]:
            best = recovered
            break
    return dict(fixed=fixed, best=best, evaluated_designs=len(rows), recovery_errors=errors,
                feasible_evaluations=sum(r["status"] == "FEASIBLE" for r in rows),
                below_target_evaluations=sum(r["status"] == "BELOW_TARGET" for r in rows),
                invalid_evaluations=sum(not r["physical_validation_passed"] for r in rows),
                time_limited_evaluations=sum(r.get("solver_termination") == "TIME_LIMIT_INCUMBENT" for r in rows),
                final_status=("VALIDATED_FEASIBLE_INCUMBENT" if best else
                              "VALIDATED_BELOW_TARGET" if fixed else "NO_VALIDATED_FEASIBLE_SOLUTION_FOUND"))


def run_flexible_datacenter(*, variables, wcr=1., flexible_share, delay_hours, flexible_target,
                            reliability_target, backlog_penalty_budget_mwh=0.,
                            flexible_revenue_factor=1., flexible_penalty_beta=DEFAULT_BETA, **overrides):
    """Use the shared financial YAML and joint fixed/design variable conventions."""
    if "flexible_deficit_weight" in overrides:
        raise ValueError("flexible_deficit_weight is an archived setting only. Remove it for new runs.")
    validate_workload_options(wcr, flexible_share, delay_hours, flexible_target, flexible_revenue_factor)
    cfg = prepare_configuration(CONFIG, dict(overrides, variables=variables, wcr=wcr,
        backlog_penalty_budget_mwh=backlog_penalty_budget_mwh,
        flexible_revenue_factor=flexible_revenue_factor, flexible_penalty_beta=flexible_penalty_beta,
        flexible_share=flexible_share, delay_hours=delay_hours, flexible_target=flexible_target,
        reliability_target=reliability_target, dispatch_policy="max_to_reliability_target",
        joint_sizing_objective=RATIO_OBJECTIVE), fixed_firm_load=False)
    sizing = any(v["var_type"] == "design" for v in cfg["variables"].values())
    bounds = sizing_bounds(cfg, cfg["variables"])
    started_at = time.time()
    started = time.monotonic()
    root = output_directory(overrides.get("hpp_sizing_output_dir") or results_path("optimization/flexible_datacenter"))
    directory = root / (datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%SZ_")+uuid4().hex[:8])
    evaluations = directory / "evaluations"
    evaluations.mkdir(parents=True)
    cfg["hpp_sizing_output_dir"] = str(root)
    inputs = physical_inputs(CONFIG, cfg, directory)
    inputs.pop("ego_update_ei_incumbent", None)
    request = dict(configuration=cfg, run_directory=str(directory), physical_inputs=inputs, economic_bounds=bounds)
    write_json_atomic(directory/"configuration.json", request)
    if sizing:
        outcome = _run_phase("search", request, cfg, directory, module=MODULE)
        completion = directory/"completion_joint_hpp_dc_sizing.json"
        if completion.exists():
            outcome.update(json.loads(completion.read_text(encoding="utf8")))
    else:
        model = HPPFlexibleDatacenter(**inputs, variables=cfg["variables"], baseline_log_dir=evaluations)
        try:
            model.evaluate(*(cfg["variables"][name]["value"] for name in VARIABLE_NAMES))
        except Exception as exc:
            write_json_atomic(directory/"result.json", dict(status="NO_VALIDATED_DISPATCH", error=str(exc)))
            raise
        finally:
            model.prob.cleanup()
        outcome = dict(status="FIXED_DESIGN_EVALUATED")
    recovery_start = time.monotonic()
    recovered = recover(evaluations, cfg, bounds, sizing, outcome.get("started_at", started_at))
    result = dict(run_directory=str(directory), configuration=cfg, search=outcome, sizing=sizing,
                  objective=RATIO_OBJECTIVE, economic_bounds=bounds, globally_optimal=False,
                  recovery_seconds=time.monotonic()-recovery_start,
                  seconds=time.monotonic()-started, **recovered)
    write_json_atomic(directory/"result.json", result)
    export_csv(result)
    return result


if __name__ == "__main__":
    phase, path, gate = sys.argv[1:]
    if phase != "--search":
        raise ValueError("Expected native search")
    while not Path(gate).exists():
        time.sleep(.02)
    _worker(json.loads(Path(path).read_text(encoding="utf8")), model_class=HPPFlexibleDatacenter)
