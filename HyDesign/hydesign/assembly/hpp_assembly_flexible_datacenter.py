"""Joint nameplate sizing and workload dispatch on the native HPP/finance assembly."""
from hashlib import sha256
from os import getpid
from pathlib import Path
from time import perf_counter, time
from uuid import uuid4

import numpy as np

from hydesign.metrics_simple_datacenter import dc_accounting
from hydesign.assembly.hpp_assembly_simple_datacenter_joint_hpp_dc_sizing import (
    PhysicalModel, VARIABLE_NAMES, RATIO_OBJECTIVE, OBJECTIVES, economic_bounds, objective_values,
    invalid_objective, linear_penalty_coefficient, economic_objective,
)
from hydesign.ems.ems_flexible_datacenter import EMSComponent
from hydesign.finance.finance_simple_datacenter import SCALAR_OUTPUTS
from hydesign.simple_datacenter_sizing_utils import write_json_atomic


DEFAULT_BETA = 0.10


def sizing_bounds(cfg, variables):
    """Keep the original firm slope and extend the finite rejection floor."""
    beta = cfg.get("flexible_penalty_beta", DEFAULT_BETA)
    if (isinstance(beta, (bool, np.bool_)) or not isinstance(beta, (int, float, np.integer, np.floating))
            or not np.isfinite(beta) or beta < 0):
        raise ValueError("flexible_penalty_beta must be finite and nonnegative")
    if cfg["joint_penalty_mode"] != "linear":
        raise ValueError("Flexible sizing requires the calibrated linear penalty")
    bounds = economic_bounds(cfg, variables)
    k = linear_penalty_coefficient(bounds)
    # The maximum possible flexible deficit is the entire incoming quota.
    active = cfg["wcr"] > 0 and cfg["flexible_share"] > 0
    maximum = k*beta*8760*cfg["flexible_target"] if active else 0.
    rejection = invalid_objective(bounds, cfg["reliability_target"]) - maximum
    if not np.isfinite(rejection):
        raise ValueError("Flexible penalty exceeds the numerical scoring range")
    return dict(bounds, flexible_penalty_beta=beta, rejection_score=rejection)


def sizing_objective(economics, metrics, target, bounds):
    """Dimensionless search diagnostics. Only completed-work payments enter finance."""
    if target > 0:
        firm = objective_values(economics, metrics["failed_firm_hours"], target, bounds)
        value, penalty = firm["unpenalized_objective"], firm["reliability_penalty"]
    else:
        # Simple DC scoring requires a positive target. A zero target permits all hours.
        value, penalty = economic_objective(economics, RATIO_OBJECTIVE), 0.
    k = bounds["effective_penalty_per_excess_hour"]
    beta = bounds["flexible_penalty_beta"]
    flexible = k*beta*metrics["flexible_shortfall_hours"]
    total = penalty + flexible
    score = value - total
    if not (bounds["objective_lower_bound"]-1e-6 <= value <= bounds["objective_upper_bound"]+1e-6
            and np.isfinite(score) and score > bounds["rejection_score"]):
        raise ValueError("Workload objective outside economic bounds")
    return dict(unpenalized_objective=value, firm_penalty=penalty, flexible_penalty=flexible,
                effective_penalty_per_excess_hour=k, flexible_penalty_beta=beta,
                reliability_penalty=total, penalized_objective=score, ego_minimization_target=-score)


def validate_design(design, variables):
    for name, value in zip(VARIABLE_NAMES, design, strict=True):
        var = variables[name]
        lo, hi = var["limits"] if var["var_type"] == "design" else (var["value"], var["value"])
        if not np.isfinite(value) or not lo-1e-9 <= value <= hi+1e-9:
            raise ValueError(f"{name} outside configured domain")
        if name == "Nwt" and abs(value-round(value)) > 1e-9:
            raise ValueError("Noninteger turbine count")


def workload_revenue(cfg, metrics):
    """Annual EUR at the base-year rates, including losses attributed to arrival cohorts."""
    rate = cfg["datacenter_firm_revenue_per_mwh_it"]
    factor = cfg.get("flexible_revenue_factor", 1.)
    flexible_rate = factor * rate
    firm_forgone = rate * metrics["firm_lost_mwh"]
    flexible_forgone = flexible_rate * metrics["flexible_lost_mwh"]
    return dict(flexible_revenue_factor=factor, datacenter_firm_revenue_per_mwh_it=rate,
                datacenter_flexible_revenue_per_mwh_it=flexible_rate,
                firm_revenue=rate * metrics["firm_processed_mwh"],
                flexible_revenue=flexible_rate * metrics["flexible_processed_mwh"],
                firm_forgone_revenue=firm_forgone, flexible_forgone_revenue=flexible_forgone,
                forgone_revenue=firm_forgone + flexible_forgone)


class HPPFlexibleDatacenter(PhysicalModel):
    ems_component = EMSComponent
    processed_it_output = "processed_it_mw"

    def ems_options(self, cfg):
        return dict({name: cfg[name] for name in ("flexible_share", "delay_hours", "flexible_target")},
                    backlog_penalty_budget_mwh=cfg.get("backlog_penalty_budget_mwh", 0.),
                    flexible_revenue_factor=cfg.get("flexible_revenue_factor", 1.))

    def __init__(self, sim_pars_fn, variables, baseline_log_dir=None, **kwargs):
        super().__init__(sim_pars_fn, include_lifetime_finance=True, **kwargs)
        self.variables = variables
        self.list_vars = list(VARIABLE_NAMES)
        self.list_out_vars = [OBJECTIVES[RATIO_OBJECTIVE][0]]
        self.directory = Path(baseline_log_dir) if baseline_log_dir else None
        self.sizing = any(v["var_type"] == "design" for v in variables.values())
        self.bounds = sizing_bounds(self.sim_pars, variables)

    def _save_evaluation(self):
        if self.directory is None:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        # Match the checkpoint convention read by the native process monitor.
        path = self.directory / (uuid4().hex + "_hpp_sizing_base.json")
        self.record["pid"] = getpid()
        if self.record["physical_validation_passed"]:
            archive = path.with_suffix(".npz")
            np.savez_compressed(archive, **self.hourly, soc_mwh=self.soc_mwh)
            self.record.update(dispatch_file=archive.name,
                               dispatch_sha256=sha256(archive.read_bytes()).hexdigest())
        write_json_atomic(path, self.record)

    def evaluate(self, *design):
        self.record = None
        self.design = list(map(float, design))
        self.started = perf_counter()
        try:
            validate_design(self.design, self.variables)
            # Match the inflexible adapter after EGO's floating-point scaling round trip.
            self.design[3] = float(round(self.design[3]))
            self.prob.set_val("facility_load_mw", self.design[-1]*self.sim_pars["pue"])
            return super().evaluate(*self.design[:-1])
        except Exception as exc:
            if not self.sizing:
                raise
            score = self.bounds["rejection_score"]
            # Nonfinite rejected inputs cannot be written as JSON numbers.
            rejected = [v if np.isfinite(v) else None for v in self.design]
            self.record = dict(design=rejected, status="NO_VALIDATED_DISPATCH", error=str(exc),
                               sizing_score=score, physical_validation_passed=False,
                               completed_at=time(), seconds=perf_counter()-self.started)
            self._save_evaluation()
            return np.array([score])

    def collect_results(self, b_P, b_E):
        self.hourly, self.soc_mwh, self.solver_status, self.metrics = self.prob.model.ems.dispatch
        names = (*self.cost_output_names, *SCALAR_OUTPUTS, "served_it_energy_mwh", "it_capacity_mw")
        self.economics = {k: self.prob.get_val(k).item() for k in names}
        e = self.economics
        e.update(dc_accounting(self.sim_pars, self.design[-1], self.hourly,
                               self.design[2]*self.design[3], self.design[5], b_E))
        e.update(workload_revenue(self.sim_pars, self.metrics))
        np.testing.assert_allclose(e["Revenue_dc"], e["firm_revenue"]+e["flexible_revenue"], rtol=1e-10, atol=1e-6)
        e["net_annual_value_system"] = e["Revenue_dc"]-e["annualized_cost_hpp"]-e["annualized_cost_dc"]
        scoring = sizing_objective(e, self.metrics, self.sim_pars["reliability_target"], self.bounds)
        score = scoring["penalized_objective"]
        self.record = dict(design=self.design, metrics=self.metrics, solver_status=self.solver_status,
            status="FEASIBLE" if self.metrics["targets_met"] else "BELOW_TARGET",
            scoring=scoring, physical_validation_passed=True, completed_at=time(),
            economics={k: v if v is not None and np.isfinite(v) else None for k, v in e.items()},
            sizing_score=score, seconds=perf_counter()-self.started)
        self._save_evaluation()
        return np.array([score])
