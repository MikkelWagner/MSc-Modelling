"""Hourly inflexible-load dispatch policies and their shared OpenMDAO interface.

Both policies use the physical constraints with their hard reliability cap disabled.
The historical maximum-availability entry point remains target-independent.
All powers are facility-bus MW except the battery rating (storage-side MW).
Time steps are one hour, exactly as in the original EMS.
"""

import numpy as np
from docplex.mp.model import Model
from docplex.mp.progress import ProgressListener

from hydesign.openmdao_wrapper import ComponentWrapper
from hydesign.metrics_simple_datacenter import firm_load_metrics, validate_dispatch, validate_dc_options


def validate_policy(dispatch_policy, reliability_target, battery_throughput_penalty_budget_mwh):
    if dispatch_policy not in ("maximum_availability", "max_to_reliability_target"):
        raise ValueError(f"Unknown dispatch_policy: {dispatch_policy}")
    if dispatch_policy == "max_to_reliability_target" and (
        reliability_target is None or not 0 <= reliability_target <= 1
    ):
        raise ValueError("Target-aware dispatch requires a reliability target in [0, 1]")
    if (isinstance(battery_throughput_penalty_budget_mwh, (bool, np.bool_))
            or not np.isfinite(battery_throughput_penalty_budget_mwh)
            or battery_throughput_penalty_budget_mwh < 0):
        raise ValueError("Battery throughput penalty budget must be finite and nonnegative")


def calibrate_penalties(renewable, P_batt_MW, charge_efficiency,
                        beta=0.25, kappa=0.10):
    """Bound the entire secondary objective by beta < one failed hour.

    C_bar = sum(renewable) and Q_bar = T * (P/eta + P*eta), in MWh.
    lambda_C = beta/(C_bar + kappa*Q_bar); lambda_B = kappa*lambda_C.
    kappa must exceed (1-eta**2)/(1+eta**2): otherwise converting curtailment
    into battery losses can improve the secondary objective at fixed service.
    This check does not replace strict validation of simultaneous operation.
    """
    renewable = np.asarray(renewable, dtype=float)
    if (renewable.ndim != 1 or not renewable.size
            or not np.all(np.isfinite(renewable)) or np.any(renewable < 0)):
        raise ValueError("Renewable generation must be finite and nonnegative")
    if (not np.all(np.isfinite([P_batt_MW, charge_efficiency, beta, kappa]))
            or P_batt_MW < 0 or not 0 < charge_efficiency <= 1
            or not 0 < beta < 1):
        raise ValueError("Invalid battery rating, efficiency or beta (require 0 < beta < 1)")
    loss_fraction = (1 - charge_efficiency**2) / (1 + charge_efficiency**2)
    if kappa <= loss_fraction:
        raise ValueError("kappa must exceed the battery loss/throughput fraction")
    curtailment_bound = float(renewable.sum())
    throughput_bound = float(len(renewable) * P_batt_MW
                             * (1 / charge_efficiency + charge_efficiency))
    denominator = curtailment_bound + kappa * throughput_bound
    lambda_c = beta / denominator if denominator else 0.0
    # Scale the WHOLE objective, not its relative weights. This keeps the
    # curtailment coefficient at one instead of using very small coefficients.
    scale = 1 / lambda_c if lambda_c else 1.0
    return dict(beta=float(beta), kappa=float(kappa), lambda_c=lambda_c,
                lambda_b=kappa * lambda_c, objective_scale=scale,
                curtailment_bound_mwh=curtailment_bound,
                throughput_bound_mwh=throughput_bound,
                secondary_bound=beta if denominator else 0.0,
                loss_throughput_fraction=loss_fraction)


def failed_hour_certificate(best_bound, binary_failed_hours, secondary_bound,
                            n_hours, tolerance=1e-5):
    """Conservative integer bound for EXACT-service failures, in unscaled units.

    LB <= F* + secondary <= F* + beta, hence F* >= ceil(LB-beta).
    Does not claim an optimum for the epsilon-based reported LOLH definition.
    """
    lower = (max(0, int(np.ceil(best_bound - secondary_bound - tolerance)))
             if np.isfinite(best_bound) else 0)
    if lower > binary_failed_hours:
        raise ValueError("Inconsistent failed-hour bound and incumbent")
    return dict(failed_hours_lower_bound=lower,
                failed_hours_upper_bound=int(binary_failed_hours),
                maximum_availability_certified=lower == binary_failed_hours,
                exact_reliability_lower_bound=1 - binary_failed_hours / n_hours,
                exact_reliability_upper_bound=1 - lower / n_hours,
                certificate_scope="exact-service binary count; not epsilon-based LOLH")


class _AvailabilityProgress(ProgressListener):
    """Observe a count certificate without stopping or adding another solve."""

    def __init__(self, scale, secondary_bound, n_hours):
        super().__init__()
        self.scale = scale
        self.secondary_bound = secondary_bound
        self.n_hours = n_hours
        self.first_certificate = None

    def notify_progress(self, data):
        if self.first_certificate is not None or not data.has_incumbent:
            return
        # J = integer F + a secondary term in [0,beta), beta < 1.
        objective = data.current_objective / self.scale
        count = int(np.floor(objective + 1e-7))
        if count < 0 or count > self.n_hours:
            return
        certificate = failed_hour_certificate(
            data.best_bound / self.scale, count, self.secondary_bound, self.n_hours)
        if certificate["maximum_availability_certified"]:
            self.first_certificate = dict(seconds=float(data.time),
                                          relative_gap=float(data.mip_gap),
                                          binary_failed_hours=count)


def ems_cplex_constraints_simple_datacenter_max_reliability(
    mdl, wind_ts, solar_ts, P_batt_MW, E_batt_MWh,
    battery_depth_of_discharge, charge_efficiency, battery_initial_soc,
    facility_load_mw, pue, *, wcr=1., active_power_factor=1.,
):
    """Nameplate in facility MW. Demand in the builder is work scaled by PUE only."""
    arrival_basis_mw = facility_load_mw * wcr  # nominal equivalent before the active factor
    variables = ems_cplex_constraints_simple_datacenter(
        mdl, wind_ts, solar_ts, P_batt_MW, E_batt_MWh,
        battery_depth_of_discharge, charge_efficiency, battery_initial_soc,
        arrival_basis_mw, arrival_basis_mw, pue, reliability_target=0.0,
        active_power_factor=active_power_factor,
    )
    renewable = np.asarray(wind_ts) + np.asarray(solar_ts)
    failed = mdl.binary_var_list(len(renewable), name="failed_hour")
    for t, indicator in enumerate(failed):
        if wcr > 1:
            variables["P_served_IT_t"][t].ub = facility_load_mw / pue
        mdl.add_constraint(pue * variables["P_unserved_IT_t"][t]
                           <= arrival_basis_mw * indicator)
        # Same valid surplus fixing as the original EMS, no new physics.
        if wcr <= 1 and renewable[t] >= active_power_factor * arrival_basis_mw + P_batt_MW / charge_efficiency:
            indicator.ub = 0
    variables["failed_hour"] = failed
    variables.pop("max_failed_hours")
    return variables


def solve_cplex_simple_datacenter_max_reliability(
    mdl, variables, calibration, time_limit_seconds=600, threads=4,
    log_output=False, mip_relative_gap=1e-4, mip_absolute_gap=1e-6,
    random_seed=0,
):
    """Minimize F + lambda_C*C + lambda_B*Q in one, uniformly scaled solve.

    Gap defaults are ordinary CPLEX MIP tolerances; absolute gap is specified
    in the UNscaled objective. A valid time-limit incumbent is returned with
    explicit status. The public entry point physically validates it first.
    """
    scale = calibration["objective_scale"]
    failed = mdl.sum(variables["failed_hour"])
    curtailment = mdl.sum(variables["P_curtailment_t"])
    throughput = variables["battery_throughput_mwh"]
    mdl.minimize(scale * failed
                 + scale * calibration["lambda_c"] * curtailment
                 + scale * calibration["lambda_b"] * throughput)
    progress = _AvailabilityProgress(scale, calibration["secondary_bound"],
                                     len(variables["failed_hour"]))
    sol, status = _solve_once(mdl, variables, progress, "maximum_availability",
        "weighted failed hours (unscaled)", scale, time_limit_seconds, threads, log_output,
        mip_relative_gap, mip_absolute_gap, random_seed)
    stage = status["stages"][0]
    certificate = failed_hour_certificate(stage["best_bound"], status["binary_failed_hours"],
        calibration["secondary_bound"], len(variables["failed_hour"]))
    first = progress.first_certificate
    if first is None and certificate["maximum_availability_certified"]:
        first = dict(seconds=stage["seconds"], relative_gap=stage["relative_gap"],
                     binary_failed_hours=status["binary_failed_hours"])
    status.update(calibration=calibration, certificate=certificate, first_availability_certificate=first)
    return sol, status


def _solve_once(mdl, variables, progress, policy, units, scale, time_limit_seconds,
                threads, log_output, mip_relative_gap, mip_absolute_gap, random_seed):
    if (not np.isfinite(time_limit_seconds) or time_limit_seconds <= 0
            or not np.all(np.isfinite([mip_relative_gap, mip_absolute_gap]))
            or min(mip_relative_gap, mip_absolute_gap) < 0):
        raise ValueError("Invalid time limit or MIP tolerances")
    mdl.parameters.threads = threads
    mdl.parameters.timelimit = time_limit_seconds
    mdl.parameters.randomseed = random_seed
    # Preserve the original physical feasibility/integrality tolerances.
    mdl.parameters.simplex.tolerances.feasibility = 1e-9
    mdl.parameters.simplex.tolerances.optimality = 1e-9
    mdl.parameters.mip.tolerances.integrality = 1e-9
    mdl.parameters.mip.tolerances.mipgap = mip_relative_gap
    mdl.parameters.mip.tolerances.absmipgap = mip_absolute_gap * scale
    if progress is not None:
        mdl.add_progress_listener(progress)
    sol = mdl.solve(log_output=log_output)
    details = mdl.solve_details
    code = getattr(details, "status_code", None)
    optimal = code in (101, 102)
    if sol is None or not (optimal or code == 107):
        raise RuntimeError(f"CPLEX {policy} has no accepted incumbent: "
                           f"{getattr(details, 'status', 'no solve details')} (code {code}); "
                           "not proof of target infeasibility")
    indicators = np.asarray(sol.get_values(variables["failed_hour"]))
    if np.any(np.abs(indicators - np.rint(indicators)) > 1e-5):
        raise ValueError("Nonintegral failed-hour indicators")
    binary_count = int(np.rint(indicators).sum())
    bound = float(details.best_bound) / scale
    stage = dict(stage=policy, status=details.status,
                 status_code=code, seconds=float(details.time),
                 objective=float(sol.objective_value) / scale,
                 objective_units=units,
                 objective_scaled=float(sol.objective_value), best_bound=bound,
                 relative_gap=float(details.mip_relative_gap))
    status = dict(backend="cplex", dispatch_policy=policy, optimal=optimal, feasible=True, stages=[stage],
                  termination="OPTIMAL_WITHIN_TOLERANCES" if optimal else "TIME_LIMIT_INCUMBENT",
                  failed_hour_binary=np.rint(indicators).astype(int).tolist(), binary_failed_hours=binary_count,
                  mip_relative_gap_tolerance=mip_relative_gap,
                  mip_absolute_gap_tolerance=mip_absolute_gap,
                  random_seed=random_seed, threads=threads,
                  time_limit_seconds=time_limit_seconds)
    return sol, status


class _ExcessProgress(ProgressListener):
    """Bounds apply to excess exact-service permissions, never to reported LOLH."""
    def __init__(self, weight, secondary_bound):
        super().__init__()
        self.weight = weight
        self.secondary_bound = secondary_bound
        self.first_certificate = None

    def lower_bound(self, best_bound):
        # J* <= M e* + Ubar + delta. Round conservatively in hour units.
        if not np.isfinite(best_bound):
            return 0
        return max(0, int(np.ceil((best_bound - self.secondary_bound) / self.weight - 1e-7)))

    def notify_progress(self, data):
        if self.first_certificate is None and data.has_incumbent:
            upper = int(np.floor(data.current_objective / self.weight + 1e-7))
            if self.lower_bound(data.best_bound) == upper:
                self.first_certificate = dict(seconds=float(data.time), excess_hours=upper)


def _solve_target_policy(mdl, variables, load, pue, power, efficiency, target, budget,
                         time_limit, threads, log_output, absolute_gap, seed):
    failed = variables["failed_hour"]
    hours = len(failed)
    allowed = int(np.floor((1 - target) * hours + 1e-9))
    max_unserved = hours * load / pue
    max_throughput = hours * power * (1 / efficiency + efficiency)
    secondary_bound = max_unserved + budget
    weight = secondary_bound + 1.0  # one MWh_IT of separation between count bands
    if not np.isfinite(weight) or weight <= secondary_bound:
        raise ValueError("Cannot represent a dominant excess-hour coefficient")
    excess = mdl.continuous_var(lb=0, name="excess_failed_hours")
    mdl.add_constraint(excess >= mdl.sum(failed) - allowed)
    throughput_rate = budget / max_throughput if max_throughput > 0 else 0.
    unserved = mdl.sum(variables["P_unserved_IT_t"])  # one-hour intervals
    mdl.minimize(weight * excess + unserved + throughput_rate * variables["battery_throughput_mwh"])
    progress = _ExcessProgress(weight, secondary_bound)
    # Keep objective in MWh_IT-equivalent and stop on an absolute energy gap.
    # A relative gap on M*e can conceal many MWh on undersized designs.
    sol, status = _solve_once(mdl, variables, progress, "max_to_reliability_target",
        "MWh_IT-equivalent", 1., time_limit, threads, log_output, 0., absolute_gap, seed)
    stage = status["stages"][0]
    upper = max(0, status["binary_failed_hours"] - allowed)
    lower = progress.lower_bound(stage["best_bound"])
    if lower > upper:
        raise ValueError("Inconsistent exact-service excess bound and incumbent")
    first = progress.first_certificate
    if first is None and lower == upper:
        first = dict(seconds=stage["seconds"], excess_hours=upper)
    status.update(reliability_target=target, max_failed_hours=allowed,
        solver_excess_hours=float(sol.get_value(excess)),
        battery_throughput_penalty_budget_mwh=budget, throughput_penalty_per_mwh=throughput_rate,
        max_throughput_mwh=max_throughput, max_unserved_it_mwh=max_unserved,
        excess_weight_mwh_per_hour=weight, first_excess_certificate=first,
        certificate=dict(excess_hours_lower_bound=lower, excess_hours_upper_bound=upper,
                         minimum_excess_certified=lower == upper,
                         certificate_scope="excess exact-service failed hours above target"))
    return sol, status


def ems_cplex_simple_datacenter_max_reliability(
    wind_ts, solar_ts, P_batt_MW, E_batt_MWh,
    battery_depth_of_discharge, charge_efficiency, battery_initial_soc,
    facility_load_mw, pue, time_limit_seconds=600, threads=4,
    log_output=False, beta=0.25, kappa=0.10, epsilon_mw=1e-3,
    mip_relative_gap=1e-4, mip_absolute_gap=1e-6, random_seed=0,
    *, wcr=1., active_power_factor=1., epsilon_work=None,
):
    """Return the original nine dispatch arrays plus status/metrics/certificate.

    No outer reliability target is accepted or imposed. Validation is strict,
    including rejecting simultaneous charge/discharge above 1e-5 MW, even for
    a CPLEX-feasible time-limit incumbent. No exclusivity binaries are added.
    """
    return dispatch_inflexible(wind_ts, solar_ts, P_batt_MW, E_batt_MWh,
        battery_depth_of_discharge, charge_efficiency, battery_initial_soc, facility_load_mw,
        pue, time_limit_seconds, threads, log_output, beta, kappa, epsilon_mw,
        mip_relative_gap, mip_absolute_gap, random_seed,
        wcr=wcr, active_power_factor=active_power_factor, epsilon_work=epsilon_work)


def dispatch_inflexible(
    wind_ts, solar_ts, P_batt_MW, E_batt_MWh, battery_depth_of_discharge, charge_efficiency,
    battery_initial_soc, facility_load_mw, pue, time_limit_seconds=600, threads=4,
    log_output=False, beta=.25, kappa=.10, epsilon_mw=.001, mip_relative_gap=1e-4,
    mip_absolute_gap=1e-6, random_seed=0, *, dispatch_policy="maximum_availability",
    reliability_target=None, battery_throughput_penalty_budget_mwh=.1,
    wcr=1., active_power_factor=1., epsilon_work=None,
):
    """One solve per candidate. Both policies use the same physical model and extraction."""
    validate_policy(dispatch_policy, reliability_target, battery_throughput_penalty_budget_mwh)
    validate_dc_options(wcr, active_power_factor, epsilon_work)
    if not np.isfinite(facility_load_mw) or facility_load_mw < 0:
        raise ValueError("Facility load must be finite and nonnegative")
    with Model(name="EMS_simple_datacenter_max_reliability") as mdl:
        variables = ems_cplex_constraints_simple_datacenter_max_reliability(
            mdl, wind_ts, solar_ts, P_batt_MW, E_batt_MWh,
            battery_depth_of_discharge, charge_efficiency, battery_initial_soc,
            facility_load_mw, pue, wcr=wcr, active_power_factor=active_power_factor)
        if dispatch_policy == "maximum_availability":
            calibration = calibrate_penalties(np.asarray(wind_ts) + np.asarray(solar_ts),
                                              P_batt_MW, charge_efficiency, beta, kappa)
            sol, status = solve_cplex_simple_datacenter_max_reliability(
                mdl, variables, calibration, time_limit_seconds, threads, log_output,
                mip_relative_gap, mip_absolute_gap, random_seed)
        else:
            sol, status = _solve_target_policy(mdl, variables, facility_load_mw*wcr, pue,
                P_batt_MW, charge_efficiency, reliability_target, battery_throughput_penalty_budget_mwh,
                time_limit_seconds, threads, log_output, mip_absolute_gap, random_seed)
        result = ems_cplex_results_simple_datacenter(sol, variables, status, pue, active_power_factor)
    hpp, curt, net, soc, charge, discharge, served_it, unmet_it, unmet, status = result
    wind, pv = np.asarray(wind_ts), np.asarray(solar_ts)
    hourly = dict(wind_mw=wind, pv_mw=pv, renewable_available_mw=wind + pv,
                  charge_mw=charge, discharge_mw=discharge,
                  firm_demand_it_mw=np.full(len(wind), facility_load_mw*wcr / pue),
                  served_firm_it_mw=served_it, unserved_firm_it_mw=unmet_it,
                  facility_load_mw=np.full(len(wind), facility_load_mw*wcr*active_power_factor),
                  served_facility_mw=hpp, unserved_facility_mw=unmet,
                  curtailment_mw=curt)
    status["physical_validation"] = validate_dispatch(
        hourly, soc, status, P_batt_MW, E_batt_MWh, battery_depth_of_discharge,
        charge_efficiency, battery_initial_soc, pue, active_power_factor=active_power_factor)
    status["physically_validated"] = True
    failures = unmet > epsilon_mw if epsilon_work is None else unmet_it > epsilon_work
    status.update(wcr=wcr, active_power_factor=active_power_factor, epsilon_work=epsilon_work)
    status["metrics"] = firm_load_metrics(unmet, unserved_work=unmet_it, epsilon_work=epsilon_work,
        epsilon_mw=epsilon_mw if epsilon_work is None else epsilon_work*pue*active_power_factor)
    binary = np.asarray(status["failed_hour_binary"], dtype=bool)
    if np.any(unmet_it*pue > facility_load_mw*wcr * binary + 1e-5):
        raise ValueError("Failed-hour indicator permits an unreported shortfall")
    status["binary_lolh_mismatch_hours"] = int(np.count_nonzero(binary != failures))
    status["tolerance_band_shortfall_hours"] = int(np.count_nonzero((unmet > 1e-7) & ~failures))
    status["delivered_energy_mwh"] = float(hpp.sum())
    status["curtailment_mwh"] = float(curt.sum())
    status["battery_throughput_mwh"] = float((charge + discharge).sum())
    status["maximum_simultaneous_power_mw"] = float(np.minimum(charge, discharge).max())
    if dispatch_policy == "max_to_reliability_target":
        status["unserved_it_energy_mwh"] = float(unmet_it.sum())
        status["battery_regularisation_mwh"] = status["throughput_penalty_per_mwh"] * status["battery_throughput_mwh"]
        secondary = status["unserved_it_energy_mwh"] + status["battery_regularisation_mwh"]
        stage = status["stages"][0]
        np.testing.assert_allclose(stage["objective"], secondary
            + status["excess_weight_mwh_per_hour"] * status["solver_excess_hours"], rtol=1e-10, atol=1e-6)
        # With certified e*, the global dual bound also bounds U+regularisation
        # at that count. Avoid reporting a relative gap dominated by M*e.
        cert = status["certificate"]
        status["secondary_gap_upper_mwh"] = None
        if cert["minimum_excess_certified"] and np.isfinite(stage["best_bound"]):
            floor = stage["best_bound"] - status["excess_weight_mwh_per_hour"] * cert["excess_hours_upper_bound"]
            status["secondary_gap_upper_mwh"] = max(0., secondary - max(0., floor))
        status["reported_target_met"] = status["metrics"]["LOLH"] <= status["max_failed_hours"]
        return result
    status["secondary_objective"] = (calibration["lambda_c"] * status["curtailment_mwh"]
                                      + calibration["lambda_b"] * status["battery_throughput_mwh"])
    if status["secondary_objective"] > calibration["secondary_bound"] + 1e-7:
        raise ValueError("Secondary objective exceeds its calibrated bound")
    return result


def ems_cplex_constraints_simple_datacenter(
    mdl, wind_ts, solar_ts, P_batt_MW, E_batt_MWh,
    battery_depth_of_discharge, charge_efficiency, battery_initial_soc,
    facility_load_mw, facility_load_upper_mw, pue, reliability_target, *, fixed_demand=True, active_power_factor=1.,
):
    """Shared hourly constraints for fixed and scheduled IT demand.

    With fixed_demand=False the caller supplies the processing and reliability
    constraints. Pass a zero target here to omit fixed-load failure binaries.

    The load arguments here carry PUE times computational rates before the
    active factor. Fixed demand uses arrivals and scheduled demand uses the
    processing limit. Exact-service binaries are independent of reporting.
    The one-hour interval makes rate sums numerically equal to annual work.
    """
    wind = np.asarray(wind_ts, dtype=float)
    pv = np.asarray(solar_ts, dtype=float)
    if (wind.ndim != 1 or wind.size == 0 or pv.shape != wind.shape
            or not np.all(np.isfinite(wind)) or not np.all(np.isfinite(pv))
            or np.any(wind < 0) or np.any(pv < 0)):
        raise ValueError("Generation must be matching finite nonnegative 1-D arrays")
    parameters = [P_batt_MW, E_batt_MWh, battery_depth_of_discharge,
                  charge_efficiency, battery_initial_soc, facility_load_upper_mw,
                  pue, reliability_target]
    if not np.all(np.isfinite(parameters)):
        raise ValueError("EMS parameters must be finite")
    if P_batt_MW < 0 or E_batt_MWh < 0 or facility_load_upper_mw < 0 or pue < 1:
        raise ValueError("Invalid battery rating, load bound or PUE")
    if not 0 < charge_efficiency <= 1 or not 0 <= battery_depth_of_discharge <= 1:
        raise ValueError("Invalid battery efficiency or depth of discharge")
    if not 1 - battery_depth_of_discharge <= battery_initial_soc <= 1:
        raise ValueError("Initial SOC must lie within the usable SOC range")
    if not 0 <= reliability_target <= 1:
        raise ValueError("Reliability target must be a fraction in [0, 1]")
    if not fixed_demand and reliability_target:
        raise ValueError("Scheduled demand uses its own reliability constraints")

    N_t = len(wind)
    renewable = wind + pv
    max_failed_hours = int(np.floor((1 - reliability_target) * N_t + 1e-9))

    # Variables definition, using the original EMS naming convention.
    P_served_IT_t = mdl.continuous_var_list(
        N_t, lb=0, ub=facility_load_upper_mw / pue, name="served_it"
    )
    P_unserved_IT_t = mdl.continuous_var_list(
        N_t, lb=0, ub=facility_load_upper_mw / pue, name="unserved_it"
    ) if fixed_demand else []
    P_charge = mdl.continuous_var_list(
        N_t, lb=0, ub=P_batt_MW / charge_efficiency, name="charge"
    )
    P_discharge = mdl.continuous_var_list(
        N_t, lb=0, ub=P_batt_MW * charge_efficiency, name="discharge"
    )
    P_curtailment_t = mdl.continuous_var_list(
        N_t, lb=0, ub=renewable.tolist(), name="curtailment"
    )
    E_SOC_t = mdl.continuous_var_list(
        N_t + 1, lb=(1 - battery_depth_of_discharge) * E_batt_MWh,
        ub=E_batt_MWh, name="soc"
    )
    # R=0 is an unconstrained diagnostic case; binaries are unnecessary there.
    failed_hour = mdl.binary_var_list(N_t, name="failed_hour") if reliability_target > 0 else []

    # Initial and terminal SOC.
    initial = battery_initial_soc * E_batt_MWh
    mdl.add_constraints([E_SOC_t[0] == initial, E_SOC_t[-1] == initial])

    # Hourly power, demand and SOC constraints; dt = 1 hour.
    for t in range(N_t):
        if fixed_demand:
            mdl.add_constraint(
                P_served_IT_t[t] + P_unserved_IT_t[t] == facility_load_mw / pue
            )
        mdl.add_constraint(
            renewable[t] + P_discharge[t]
            == pue * active_power_factor * P_served_IT_t[t] + P_charge[t] + P_curtailment_t[t]
        )
        mdl.add_constraint(
            E_SOC_t[t + 1] == E_SOC_t[t]
            + charge_efficiency * P_charge[t] - P_discharge[t] / charge_efficiency
        )
        if failed_hour:
            mdl.add_constraint(
                pue * P_unserved_IT_t[t] <= facility_load_upper_mw * failed_hour[t]
            )
            # If generation covers the largest load AND maximum charging, a
            # shortfall cannot help the battery or reliability and loses revenue.
            if renewable[t] >= active_power_factor * facility_load_upper_mw + P_batt_MW / charge_efficiency:
                failed_hour[t].ub = 0
    if failed_hour:
        mdl.add_constraint(mdl.sum(failed_hour) <= max_failed_hours)

    return {
        "P_served_IT_t": P_served_IT_t,
        "P_unserved_IT_t": P_unserved_IT_t,
        "P_charge": P_charge,
        "P_discharge": P_discharge,
        "P_curtailment_t": P_curtailment_t,
        "E_SOC_t": E_SOC_t,
        "failed_hour": failed_hour,
        "max_failed_hours": max_failed_hours,
        "delivered_energy_mwh": pue * active_power_factor * mdl.sum(P_served_IT_t),
        "battery_throughput_mwh": mdl.sum(P_charge + P_discharge),
    }


def ems_cplex_results_simple_datacenter(sol, variables, solver_status, pue, active_power_factor=1.):
    """Extract arrays in the same order as the EMS compute/ComponentWrapper."""
    P_served_IT_ts = np.asarray(sol.get_values(variables["P_served_IT_t"]))
    P_unserved_IT_ts = np.asarray(sol.get_values(variables["P_unserved_IT_t"]))
    P_charge_ts = np.asarray(sol.get_values(variables["P_charge"]))
    P_discharge_ts = np.asarray(sol.get_values(variables["P_discharge"]))
    return (
        pue * active_power_factor * P_served_IT_ts,
        np.asarray(sol.get_values(variables["P_curtailment_t"])),
        P_discharge_ts - P_charge_ts,
        np.asarray(sol.get_values(variables["E_SOC_t"])),
        P_charge_ts,
        P_discharge_ts,
        P_served_IT_ts,
        P_unserved_IT_ts,
        pue * active_power_factor * P_unserved_IT_ts,
        solver_status,
    )


class ems_simple_datacenter_max_reliability:
    def __init__(self, N_time, ems_type='cplex', time_limit_seconds=30, threads=1,
                 beta=.25, kappa=.10, epsilon_mw=.001, mip_relative_gap=1e-4,
                 random_seed=0, dispatch_policy="maximum_availability", reliability_target=None,
                 battery_throughput_penalty_budget_mwh=.1, wcr=1., active_power_factor=1., epsilon_work=None):
        if ems_type != 'cplex':
            raise ValueError('Only CPLEX is supported')
        self.N_time = int(N_time)
        self.options = dict(time_limit_seconds=time_limit_seconds, threads=threads,
                            wcr=wcr, active_power_factor=active_power_factor, epsilon_work=epsilon_work,
                            beta=beta, kappa=kappa, epsilon_mw=epsilon_mw,
                            mip_relative_gap=mip_relative_gap, random_seed=random_seed)
        self.solver_status = None
        validate_policy(dispatch_policy, reliability_target, battery_throughput_penalty_budget_mwh)
        if dispatch_policy == "max_to_reliability_target":
            self.options.update(dispatch_policy=dispatch_policy, reliability_target=reliability_target,
                                battery_throughput_penalty_budget_mwh=battery_throughput_penalty_budget_mwh)

    def compute(self, wind_t, solar_t, b_P, b_E, battery_depth_of_discharge,
                battery_charge_efficiency, battery_initial_soc, facility_load_mw, pue):
        self.solver_status = None
        if np.shape(wind_t) != (self.N_time,) or np.shape(solar_t) != (self.N_time,):
            raise ValueError('Generation arrays must have N_time entries')
        values = [np.asarray(v).item() for v in (b_P, b_E, battery_depth_of_discharge,
            battery_charge_efficiency, battery_initial_soc, facility_load_mw, pue)]
        solve = dispatch_inflexible if "dispatch_policy" in self.options else ems_cplex_simple_datacenter_max_reliability
        result = solve(wind_t, solar_t, *values, **self.options)
        self.solver_status = result[-1]
        return result[:-1]


class ems_simple_datacenter_comp_max_reliability(ComponentWrapper):
    def __init__(self, **insta_inp):
        model = ems_simple_datacenter_max_reliability(**insta_inp)
        self.ems_model = model
        super().__init__(
            inputs=[('wind_t', {'units':'MW', 'shape':[model.N_time]}),
                    ('solar_t', {'units':'MW', 'shape':[model.N_time]}),
                    ('b_P', {'units':'MW'}), ('b_E', {'units':'MW*h'}),
                    ('battery_depth_of_discharge', {}), ('battery_charge_efficiency', {}),
                    ('battery_initial_soc', {}), ('facility_load_mw', {'units':'MW'}), ('pue', {})],
            outputs=[(name, {'units': 'MW*h' if name == 'b_E_SOC_t' else 'MW',
                             'shape': [model.N_time + (name == 'b_E_SOC_t')]})
                     for name in ('hpp_t', 'hpp_curt_t', 'b_t', 'b_E_SOC_t', 'charge_mw',
                                  'discharge_mw', 'served_firm_it_mw', 'unserved_firm_it_mw',
                                  'unserved_facility_mw')],
            function=model.compute, partial_options=[{'dependent':False, 'val':0}])
