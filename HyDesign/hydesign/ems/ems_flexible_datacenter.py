"""One-hour perfect-foresight dispatch for immediate and delay-tolerant IT work."""
from numbers import Integral

import numpy as np
from docplex.mp.model import Model

from hydesign.ems.ems_simple_datacenter_max_reliability import (
    _solve_once, dispatch_inflexible, ems_cplex_constraints_simple_datacenter, validate_policy,
)
from hydesign.metrics_flexible_datacenter import validate_workload
from hydesign.metrics_simple_datacenter import add_dc_hourly, validate_dc_options
from hydesign.openmdao_wrapper import ComponentWrapper


def add_queue(mdl, arrivals, delay, capacity):
    """Selected work keeps its arrival date. Initial and terminal backlog are zero."""
    n = len(arrivals)
    loss = mdl.continuous_var_list(n, ub=list(arrivals), name="flex_lost")
    service = mdl.continuous_var_list(n, ub=capacity, name="flex_processed")
    backlog = mdl.continuous_var_list(n, name="backlog")
    selected = mdl.continuous_var_list(n, name="selected_prefix")
    backlog[-1].ub = 0
    for t in range(n):
        admitted = arrivals[t] - loss[t]
        mdl.add_constraint(selected[t] == (selected[t-1] if t else 0) + admitted)
        mdl.add_constraint(backlog[t] == (backlog[t-1] if t else 0) + admitted - service[t])
        mdl.add_constraint(backlog[t] <= selected[t] - (selected[t-delay] if t >= delay else 0))
    return loss, service, backlog


def validate_workload_options(wcr, flexible_share, delay_hours, flexible_target, flexible_revenue_factor=1.):
    if (isinstance(flexible_revenue_factor, (bool, np.bool_))
            or not isinstance(flexible_revenue_factor, (int, float, np.integer, np.floating))
            or not 0 <= flexible_revenue_factor <= 1):
        raise ValueError("flexible_revenue_factor must be a number in [0, 1]")
    if not np.isfinite(wcr) or wcr < 0:
        raise ValueError("WCR must be finite and nonnegative")
    if not all(np.isfinite(v) and 0 <= v <= 1 for v in (flexible_share, flexible_target)):
        raise ValueError("Flexible share and target must lie in [0, 1]")
    if isinstance(delay_hours, bool) or not isinstance(delay_hours, Integral) or delay_hours < 0:
        raise ValueError("delay_hours must be a nonnegative integer")


def priority_certificate(status):
    """Bound discrete EMS priorities using the global CPLEX lower bound.

    At optimum the excess slack equals an integer permission count. With a
    positive quota, J = (B+1)*(2*excess + miss) + g, 0 <= g <= B.
    Without a quota the index is just excess. These are exact-service
    permissions, distinct from reported failures under the MW tolerance.
    """
    quota = status["flexible_quota_weight"] > 0
    stride = 2 if quota else 1
    upper = stride*status["excess_firm_permissions"] + status["flexible_quota_missed"]
    bound = status["stages"][0]["best_bound"]
    operating = status["operating_cost_bound_mwh"]
    lower = 0
    if np.isfinite(bound):
        # Conservative rounding in index units, as in the target-aware firm EMS.
        lower = max(0, int(np.ceil((bound-operating)/(operating+1.) - 1e-7)))
    if lower > upper:
        raise ValueError("Inconsistent workload priority bound and incumbent")
    return dict(priority_index_lower_bound=lower, priority_index_upper_bound=upper,
                excess_hours_lower_bound=lower//stride, excess_hours_upper_bound=upper//stride,
                minimum_excess_certified=lower//stride == upper//stride,
                quota_priority_certified=(lower == upper) if quota else None,
                certificate_scope="Exact-service excess permissions followed by binary quota miss")


def ems_flexible_datacenter(wind, pv, power, energy, depth, efficiency, initial_soc,
                            capacity, pue, *, wcr=1., flexible_share, delay_hours,
                            reliability_target, flexible_target, epsilon_mw=.001,
                            battery_throughput_penalty_budget_mwh=.1,
                            backlog_penalty_budget_mwh=0.,
                            flexible_revenue_factor=1., active_power_factor=1., epsilon_work=None,
                            time_limit_seconds=30, threads=1, random_seed=0):
    """Return dispatch, T+1 SOC states, CPLEX evidence and reconstructed metrics.

    Firm excess takes precedence over flexible quota attainment, which takes
    precedence over revenue-weighted losses and bounded operating penalties.
    A time limit can leave any of these priorities unresolved.
    """
    budget = battery_throughput_penalty_budget_mwh
    policy = "max_to_reliability_target"
    validate_policy(policy, reliability_target, budget)
    validate_dc_options(wcr, active_power_factor, epsilon_work)
    validate_workload_options(wcr, flexible_share, delay_hours, flexible_target, flexible_revenue_factor)
    if (isinstance(backlog_penalty_budget_mwh, (bool, np.bool_))
            or not np.isfinite(backlog_penalty_budget_mwh) or backlog_penalty_budget_mwh < 0):
        raise ValueError("Backlog penalty budget must be finite and nonnegative")
    if (not np.isfinite(capacity) or capacity <= 0
            or not np.isfinite(epsilon_mw) or epsilon_mw < 0):
        raise ValueError("Invalid installed capacity or reporting tolerance")
    wind, pv = np.asarray(wind, dtype=float), np.asarray(pv, dtype=float)
    n = len(wind)
    firm = np.full(n, capacity*wcr*(1-flexible_share))
    flex = np.full(n, capacity*wcr*flexible_share)
    # Each arrival can wait at most min(D, remaining hours) before closing.
    # dt=1 h, so this bounds sum(Q_t*dt) in MWh IT-equivalent hours.
    backlog_bound = float(np.dot(flex, np.minimum(delay_hours, np.arange(n-1, -1, -1))))
    backlog_rate = backlog_penalty_budget_mwh/backlog_bound if backlog_bound > 0 else 0.
    if not flex.any() and wcr <= 1:
        served, curtailed, _, soc, charge, discharge, immediate, _, _, status = dispatch_inflexible(
            wind, pv, power, energy, depth, efficiency, initial_soc, capacity*pue, pue,
            wcr=wcr, active_power_factor=active_power_factor, epsilon_work=epsilon_work,
            dispatch_policy=policy, reliability_target=reliability_target, epsilon_mw=epsilon_mw,
            battery_throughput_penalty_budget_mwh=budget, time_limit_seconds=time_limit_seconds,
            threads=threads, random_seed=random_seed)
        if not firm.any():
            # The fixed-load solver also reports empty-load hours as successful.
            # Class percentages on this pathway come from actual arrivals.
            status.pop("metrics", None)
            status["reported_target_met"] = None
        lost = shifted = backlog = np.zeros(n)
    else:
        with Model(name="ems_flexible_datacenter") as mdl:
            v = ems_cplex_constraints_simple_datacenter(
                mdl, wind, pv, power, energy, depth, efficiency, initial_soc,
                capacity*pue, capacity*pue, pue, 0., fixed_demand=False, active_power_factor=active_power_factor)
            loss, service, queue = add_queue(mdl, flex, delay_hours, capacity)
            firm_service = mdl.continuous_var_list(n, ub=firm.tolist(), name="firm_processed")
            failed = mdl.binary_var_list(n, name="failed_firm_hour") if firm.any() else []
            v["failed_hour"] = failed
            for t in range(n):
                mdl.add_constraint(v["P_served_IT_t"][t] == firm_service[t] + service[t])
                if failed:
                    mdl.add_constraint(firm[t]-firm_service[t] <= firm[t]*failed[t])
            allowed = int(np.floor((1-reliability_target)*len(failed) + 1e-9))
            quota = flexible_target*float(flex.sum())
            excess = mdl.continuous_var(lb=0, ub=len(failed)-allowed, name="excess_firm_hours")
            mdl.add_constraint(excess >= mdl.sum(failed)-allowed)
            # Only the binary miss enters the objective. Replay measures the volume shortfall.
            missed = mdl.binary_var(name="flexible_quota_missed")
            if quota:
                mdl.add_constraint(quota - mdl.sum(service) <= quota*missed)
            else:
                missed.ub = 0
            throughput_bound = n*power*(1/efficiency + efficiency)
            rate = budget/throughput_bound if throughput_bound else 0.
            total = float(firm.sum()+flexible_revenue_factor*flex.sum())
            # Each priority outweighs the full range below it by one MWh IT-equivalent.
            bound = total + budget + backlog_penalty_budget_mwh
            quota_weight = bound + 1. if quota else 0.
            firm_weight = bound + quota_weight + 1.
            if (not np.isfinite(firm_weight) or firm_weight <= bound + quota_weight
                    or (quota and quota_weight <= bound)):
                raise ValueError("Objective weights lose their one-MWh separation")
            if failed:
                start = mdl.new_solution()
                direct_failures = firm > np.minimum(capacity, (wind + pv)/(pue*active_power_factor))
                for indicator, value in zip(failed, direct_failures):
                    start.add_var_value(indicator, int(value))
                start.add_var_value(missed, int(quota > 0))
                mdl.add_mip_start(start)
            losses = flexible_revenue_factor*mdl.sum(loss) + float(firm.sum()) - mdl.sum(firm_service)
            mdl.minimize(firm_weight*excess + quota_weight*missed + losses
                         + rate*v["battery_throughput_mwh"] + backlog_rate*mdl.sum(queue))
            sol, status = _solve_once(mdl, v, None, policy, "MWh_IT-equivalent", 1.,
                                      time_limit_seconds, threads, False, 0., 1e-6, random_seed)
            def values(xs):
                return np.asarray(sol.get_values(xs))
            served = pue*active_power_factor*values(v["P_served_IT_t"])
            soc, curtailed = values(v["E_SOC_t"]), values(v["P_curtailment_t"])
            charge, discharge = values(v["P_charge"]), values(v["P_discharge"])
            immediate, lost, shifted, backlog = map(values, (firm_service, loss, service, queue))
            excess_value = sol.get_value(excess)
            missed_value = int(round(sol.get_value(missed)))
            throughput = float((charge+discharge).sum())
            operating_loss = float((firm-immediate).sum()+flexible_revenue_factor*lost.sum())
            np.testing.assert_allclose(status["stages"][0]["objective"],
                firm_weight*excess_value + quota_weight*missed_value + operating_loss
                + rate*throughput + backlog_rate*backlog.sum(),
                atol=1e-6, rtol=1e-10)
            if failed and np.any(firm-immediate > firm*np.asarray(status["failed_hour_binary"])+1e-5):
                raise ValueError("Firm loss exceeds exact-service binary permission")
            status.update(flexible_quota_missed=missed_value, firm_weight=firm_weight,
                          flexible_quota_weight=quota_weight, operating_cost_bound_mwh=bound,
                          max_failed_hours=allowed, excess_firm_permissions=max(0, status["binary_failed_hours"]-allowed),
                          reliability_target=reliability_target, flexible_target=flexible_target,
                          battery_throughput_penalty_budget_mwh=budget, battery_throughput_mwh=throughput,
                          battery_regularisation_mwh=rate*throughput,
                          throughput_penalty_per_mwh=rate,
                          workload_policy="firm_first")
            status["certificate"] = priority_certificate(status)
    status.update(backlog_penalty_budget_mwh=backlog_penalty_budget_mwh,
                  backlog_bound_mwh_hours=backlog_bound,
                  backlog_mwh_hours=float(backlog.sum()),
                  backlog_penalty_rate=backlog_rate,
                  backlog_penalty_mwh=float(backlog_rate*backlog.sum()))
    hourly = dict(wind_mw=wind, pv_mw=pv, renewable_available_mw=wind+pv,
                  served_facility_mw=served, curtailment_mw=curtailed, charge_mw=charge,
                  discharge_mw=discharge, firm_arrivals=firm, flexible_arrivals=flex,
                  firm_processed=immediate, flexible_processed=shifted, firm_lost=firm-immediate,
                  flexible_lost=lost, backlog=backlog)
    add_dc_hourly(hourly, capacity, firm+flex, immediate+shifted, firm-immediate+lost, active_power_factor)
    status.update(wcr=wcr, active_power_factor=active_power_factor, epsilon_work=epsilon_work)
    metrics = validate_workload(hourly, soc, status, capacity=capacity, wcr=wcr,
        active_power_factor=active_power_factor, epsilon_work=epsilon_work,
        flexible_share=flexible_share, delay_hours=delay_hours, reliability_target=reliability_target,
        flexible_target=flexible_target, epsilon_mw=epsilon_mw, pue=pue, power=power, energy=energy,
        depth=depth, efficiency=efficiency, initial_soc=initial_soc)
    status["reported_active_targets_met"] = metrics["targets_met"]
    status.update(flexible_revenue_factor=flexible_revenue_factor,
                  flexible_quota_deficit_mwh=metrics["flexible_target_shortfall_mwh"],
                  absolute_objective_gap=max(0., status["stages"][0]["objective"]
                                            - status["stages"][0]["best_bound"]))
    return hourly, soc, status, metrics


class EMSComponent(ComponentWrapper):
    """Connect processed work to existing lifetime finance; retain class-level dispatch."""
    def __init__(self, N_time, ems_type, dispatch_policy, **options):
        if ems_type != "cplex" or dispatch_policy != "max_to_reliability_target":
            raise ValueError("Flexible workloads require target-aware CPLEX dispatch")
        self.dispatch = None

        def run(wind_t, solar_t, b_P, b_E, battery_depth_of_discharge, battery_charge_efficiency,
                battery_initial_soc, facility_load_mw, pue):
            power, energy, depth, efficiency, initial, nameplate, pue = [
                np.asarray(x).item() for x in (b_P, b_E, battery_depth_of_discharge,
                battery_charge_efficiency, battery_initial_soc, facility_load_mw, pue)]
            self.dispatch = ems_flexible_datacenter(wind_t, solar_t, power, energy, depth, efficiency,
                initial, nameplate/pue, pue, **options)
            h = self.dispatch[0]
            return (h["firm_processed"] + h["flexible_processed"],
                    h["firm_processed"].sum(), h["flexible_processed"].sum())

        super().__init__(inputs=[("wind_t", {"shape": N_time, "units": "MW"}),
            ("solar_t", {"shape": N_time, "units": "MW"}), ("b_P", {"units": "MW"}),
            ("b_E", {"units": "MW*h"}), ("battery_depth_of_discharge", {}),
            ("battery_charge_efficiency", {}), ("battery_initial_soc", {}),
            ("facility_load_mw", {"units": "MW"}), ("pue", {})],
            outputs=[("processed_it_mw", {"shape": N_time, "units": "MW"}),
                     ("firm_processed_mwh", {"units": "MW*h"}),
                     ("flexible_processed_mwh", {"units": "MW*h"})],
            function=run, partial_options=[{"dependent": False, "val": 0}])
