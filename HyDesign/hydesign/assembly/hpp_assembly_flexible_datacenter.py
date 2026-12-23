"""Joint nameplate sizing and workload dispatch on the native HPP/finance assembly."""
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np

from hydesign.assembly.hpp_assembly_simple_datacenter_joint_hpp_dc_sizing import (
    PhysicalModel, VARIABLE_NAMES, RATIO_OBJECTIVE, OBJECTIVES, economic_bounds, objective_values,
    invalid_objective,
)
from hydesign.ems.ems_flexible_datacenter import EMSComponent
from hydesign.finance.finance_simple_datacenter import SCALAR_OUTPUTS
from hydesign.simple_datacenter_sizing_utils import write_json_atomic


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
        return dict({name: cfg[name] for name in ("wcr", "flexible_share", "delay_hours", "flexible_target")},
                    backlog_penalty_budget_mwh=cfg.get("backlog_penalty_budget_mwh", 0.),
                    flexible_revenue_factor=cfg.get("flexible_revenue_factor", 1.))

    def __init__(self, sim_pars_fn, variables, baseline_log_dir=None, **kwargs):
        super().__init__(sim_pars_fn, include_lifetime_finance=True, **kwargs)
        self.variables = variables
        self.list_vars = list(VARIABLE_NAMES)
        self.list_out_vars = [OBJECTIVES[RATIO_OBJECTIVE][0]]
        self.directory = Path(baseline_log_dir) if baseline_log_dir else None
        volume_quota = self.sim_pars["wcr"]*self.sim_pars["flexible_share"]*self.sim_pars["flexible_target"]
        self.bounds = economic_bounds(self.sim_pars, variables) if volume_quota == 0 else None

    def evaluate(self, *design):
        self.record = None
        for name, value in zip(VARIABLE_NAMES, design, strict=True):
            var = self.variables[name]
            lo, hi = var["limits"] if var["var_type"] == "design" else (var["value"], var["value"])
            if not np.isfinite(value) or not lo-1e-9 <= value <= hi+1e-9:
                raise ValueError(f"{name} outside configured domain")
        self.design = list(map(float, design))
        self.started = perf_counter()
        self.prob.set_val("facility_load_mw", design[-1]*self.sim_pars["pue"])
        try:
            return super().evaluate(*design[:-1])
        except Exception as exc:
            sizing = any(v["var_type"] == "design" for v in self.variables.values())
            if not sizing or self.bounds is None:
                raise
            # Native EGO needs a finite value even without a validated incumbent.
            score = invalid_objective(self.bounds, self.sim_pars["reliability_target"])
            self.record = dict(design=self.design, status="NO_VALIDATED_DISPATCH", error=str(exc),
                               sizing_score=score, seconds=perf_counter()-self.started)
            if self.directory is not None:
                self.directory.mkdir(parents=True, exist_ok=True)
                write_json_atomic(self.directory / (uuid4().hex + ".json"), self.record)
            return np.array([score])

    def collect_results(self, b_P, b_E):
        self.hourly, self.soc_mwh, self.solver_status, self.metrics = self.prob.model.ems.dispatch
        names = (*self.cost_output_names, *SCALAR_OUTPUTS, "served_it_energy_mwh", "it_capacity_mw")
        self.economics = {k: self.prob.get_val(k).item() for k in names}
        e = self.economics
        e.update(workload_revenue(self.sim_pars, self.metrics))
        np.testing.assert_allclose(e["Revenue_dc"], e["firm_revenue"]+e["flexible_revenue"], rtol=1e-10, atol=1e-6)
        e["net_annual_value_system"] = e["Revenue_dc"]-e["annualized_cost_hpp"]-e["annualized_cost_dc"]
        score = e[RATIO_OBJECTIVE] if self.bounds is not None else None
        if self.bounds is not None and self.sim_pars["reliability_target"] > 0:
            score = objective_values(e, self.metrics["failed_firm_hours"],
                                     self.sim_pars["reliability_target"], self.bounds)["penalized_objective"]
        self.record = dict(design=self.design, metrics=self.metrics, solver_status=self.solver_status,
            economics={k: v if np.isfinite(v) else None for k, v in e.items()},
            sizing_score=score, seconds=perf_counter()-self.started)
        if self.directory is not None:
            self.directory.mkdir(parents=True, exist_ok=True)
            path = self.directory / (uuid4().hex + ".npz")
            np.savez_compressed(path, **self.hourly, soc_mwh=self.soc_mwh)
            self.record.update(dispatch_file=path.name, dispatch_sha256=sha256(path.read_bytes()).hexdigest())
            write_json_atomic(path.with_suffix(".json"), self.record)
        if score is None and any(v["var_type"] == "design" for v in self.variables.values()):
            raise ValueError("Production sizing with a positive flexible quota awaits penalty approval")
        return np.array([np.nan if score is None else score])
