"""Primary hourly maximum-availability EMS and OpenMDAO interface.

Owns the shared physical constraints with their reliability cap disabled.
The public dispatch solver deliberately has no outer reliability-target argument.
All powers are facility-bus MW except the battery rating (storage-side MW).
Time steps are one hour, exactly as in the original EMS.
"""

import numpy as np
from docplex.mp.model import Model
from docplex.mp.progress import ProgressListener

from hydesign.openmdao_wrapper import ComponentWrapper
from hydesign.metrics_simple_datacenter import firm_load_metrics, validate_dispatch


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
    facility_load_mw, pue,
):
    """Original balances/bounds plus failure indicators, without a failure cap."""
    variables = ems_cplex_constraints_simple_datacenter(
        mdl, wind_ts, solar_ts, P_batt_MW, E_batt_MWh,
        battery_depth_of_discharge, charge_efficiency, battery_initial_soc,
        facility_load_mw, facility_load_mw, pue, reliability_target=0.0,
    )
    renewable = np.asarray(wind_ts) + np.asarray(solar_ts)
    failed = mdl.binary_var_list(len(renewable), name="failed_hour")
    for t, indicator in enumerate(failed):
        mdl.add_constraint(pue * variables["P_unserved_IT_t"][t]
                           <= facility_load_mw * indicator)
        # Same valid surplus fixing as the original EMS, no new physics.
        if renewable[t] >= facility_load_mw + P_batt_MW / charge_efficiency:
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
    if (not np.isfinite(time_limit_seconds) or time_limit_seconds <= 0
            or not np.all(np.isfinite([mip_relative_gap, mip_absolute_gap]))
            or min(mip_relative_gap, mip_absolute_gap) < 0):
        raise ValueError("Invalid time limit or MIP tolerances")
    scale = calibration["objective_scale"]
    failed = mdl.sum(variables["failed_hour"])
    curtailment = mdl.sum(variables["P_curtailment_t"])
    throughput = variables["battery_throughput_mwh"]
    mdl.minimize(scale * failed
                 + scale * calibration["lambda_c"] * curtailment
                 + scale * calibration["lambda_b"] * throughput)
    mdl.parameters.threads = threads
    mdl.parameters.timelimit = time_limit_seconds
    mdl.parameters.randomseed = random_seed
    # Preserve the original physical feasibility/integrality tolerances.
    mdl.parameters.simplex.tolerances.feasibility = 1e-9
    mdl.parameters.simplex.tolerances.optimality = 1e-9
    mdl.parameters.mip.tolerances.integrality = 1e-9
    mdl.parameters.mip.tolerances.mipgap = mip_relative_gap
    mdl.parameters.mip.tolerances.absmipgap = mip_absolute_gap * scale
    progress = _AvailabilityProgress(scale, calibration["secondary_bound"],
                                     len(variables["failed_hour"]))
    mdl.add_progress_listener(progress)
    sol = mdl.solve(log_output=log_output)
    details = mdl.solve_details
    code = getattr(details, "status_code", None)
    optimal = code in (101, 102)
    if sol is None or not (optimal or code == 107):
        raise RuntimeError(f"CPLEX maximum availability has no accepted incumbent: "
                           f"{getattr(details, 'status', 'no solve details')} (code {code}); "
                           "not proof of target infeasibility")
    indicators = np.asarray(sol.get_values(variables["failed_hour"]))
    if np.max(np.abs(indicators - np.rint(indicators))) > 1e-5:
        raise ValueError("Nonintegral failed-hour indicators")
    binary_count = int(np.rint(indicators).sum())
    bound = float(details.best_bound) / scale
    certificate = failed_hour_certificate(bound, binary_count,
        calibration["secondary_bound"], len(indicators))
    stage = dict(stage="maximum_availability", status=details.status,
                 status_code=code, seconds=float(details.time),
                 objective=float(sol.objective_value) / scale,
                 objective_units="weighted failed hours (unscaled)",
                 objective_scaled=float(sol.objective_value), best_bound=bound,
                 relative_gap=float(details.mip_relative_gap))
    first = progress.first_certificate
    if first is None and certificate["maximum_availability_certified"]:
        first = dict(seconds=stage["seconds"], relative_gap=stage["relative_gap"],
                     binary_failed_hours=binary_count)
    status = dict(backend="cplex", optimal=optimal, feasible=True, stages=[stage],
                  termination="OPTIMAL_WITHIN_TOLERANCES" if optimal else "TIME_LIMIT_INCUMBENT",
                  calibration=calibration, failed_hour_binary=np.rint(indicators).astype(int).tolist(),
                  binary_failed_hours=binary_count, certificate=certificate,
                  first_availability_certificate=first,
                  mip_relative_gap_tolerance=mip_relative_gap,
                  mip_absolute_gap_tolerance=mip_absolute_gap,
                  random_seed=random_seed, threads=threads,
                  time_limit_seconds=time_limit_seconds)
    return sol, status


def ems_cplex_simple_datacenter_max_reliability(
    wind_ts, solar_ts, P_batt_MW, E_batt_MWh,
    battery_depth_of_discharge, charge_efficiency, battery_initial_soc,
    facility_load_mw, pue, time_limit_seconds=600, threads=4,
    log_output=False, beta=0.25, kappa=0.10, epsilon_mw=1e-3,
    mip_relative_gap=1e-4, mip_absolute_gap=1e-6, random_seed=0,
):
    """Return the original nine dispatch arrays plus status/metrics/certificate.

    No outer reliability target is accepted or imposed. Validation is strict,
    including rejecting simultaneous charge/discharge above 1e-5 MW, even for
    a CPLEX-feasible time-limit incumbent. No exclusivity binaries are added.
    """
    if not np.isfinite(facility_load_mw) or facility_load_mw < 0:
        raise ValueError("Facility load must be finite and nonnegative")
    with Model(name="EMS_simple_datacenter_max_reliability") as mdl:
        variables = ems_cplex_constraints_simple_datacenter_max_reliability(
            mdl, wind_ts, solar_ts, P_batt_MW, E_batt_MWh,
            battery_depth_of_discharge, charge_efficiency, battery_initial_soc,
            facility_load_mw, pue)
        calibration = calibrate_penalties(np.asarray(wind_ts) + np.asarray(solar_ts),
                                          P_batt_MW, charge_efficiency, beta, kappa)
        sol, status = solve_cplex_simple_datacenter_max_reliability(
            mdl, variables, calibration, time_limit_seconds, threads, log_output,
            mip_relative_gap, mip_absolute_gap, random_seed)
        result = ems_cplex_results_simple_datacenter(sol, variables, status, pue)
    hpp, curt, net, soc, charge, discharge, served_it, unmet_it, unmet, status = result
    wind, pv = np.asarray(wind_ts), np.asarray(solar_ts)
    hourly = dict(wind_mw=wind, pv_mw=pv, renewable_available_mw=wind + pv,
                  charge_mw=charge, discharge_mw=discharge,
                  firm_demand_it_mw=np.full(len(wind), facility_load_mw / pue),
                  served_firm_it_mw=served_it, unserved_firm_it_mw=unmet_it,
                  facility_load_mw=np.full(len(wind), facility_load_mw),
                  served_facility_mw=hpp, unserved_facility_mw=unmet,
                  curtailment_mw=curt)
    status["physical_validation"] = validate_dispatch(
        hourly, soc, status, P_batt_MW, E_batt_MWh, battery_depth_of_discharge,
        charge_efficiency, battery_initial_soc, pue)
    status["physically_validated"] = True
    status["metrics"] = firm_load_metrics(unmet, epsilon_mw=epsilon_mw)
    binary = np.asarray(status["failed_hour_binary"], dtype=bool)
    if np.any(unmet > facility_load_mw * binary + 1e-5):
        raise ValueError("Failed-hour indicator permits an unreported shortfall")
    status["binary_lolh_mismatch_hours"] = int(np.count_nonzero(binary != (unmet > epsilon_mw)))
    status["tolerance_band_shortfall_hours"] = int(np.count_nonzero((unmet > 1e-7) & (unmet <= epsilon_mw)))
    status["delivered_energy_mwh"] = float(hpp.sum())
    status["curtailment_mwh"] = float(curt.sum())
    status["battery_throughput_mwh"] = float((charge + discharge).sum())
    status["maximum_simultaneous_power_mw"] = float(np.minimum(charge, discharge).max())
    status["secondary_objective"] = (calibration["lambda_c"] * status["curtailment_mwh"]
                                      + calibration["lambda_b"] * status["battery_throughput_mwh"])
    if status["secondary_objective"] > calibration["secondary_bound"] + 1e-7:
        raise ValueError("Secondary objective exceeds its calibrated bound")
    return result


def ems_cplex_constraints_simple_datacenter(
    mdl, wind_ts, solar_ts, P_batt_MW, E_batt_MWh,
    battery_depth_of_discharge, charge_efficiency, battery_initial_soc,
    facility_load_mw, facility_load_upper_mw, pue, reliability_target,
):
    """Shared hourly constraints for fixed-load dispatch and external sizing.

    facility_load_mw may be a fixed number or a CPLEX variable supplied by the
    sizing module. This function never creates or chooses plant/load capacities.
    A failed-hour binary permits a shortfall; at most floor((1-R)*T) are allowed.
    Success requires full supply exactly; the 1e-3 MW reporting tolerance absorbs
    solver roundoff, rather than being an intentional service allowance.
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

    N_t = len(wind)
    renewable = wind + pv
    max_failed_hours = int(np.floor((1 - reliability_target) * N_t + 1e-9))

    # Variables definition, using the original EMS naming convention.
    P_served_IT_t = mdl.continuous_var_list(
        N_t, lb=0, ub=facility_load_upper_mw / pue, name="served_it"
    )
    P_unserved_IT_t = mdl.continuous_var_list(
        N_t, lb=0, ub=facility_load_upper_mw / pue, name="unserved_it"
    )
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
        mdl.add_constraint(
            P_served_IT_t[t] + P_unserved_IT_t[t] == facility_load_mw / pue
        )
        mdl.add_constraint(
            renewable[t] + P_discharge[t]
            == pue * P_served_IT_t[t] + P_charge[t] + P_curtailment_t[t]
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
            if renewable[t] >= facility_load_upper_mw + P_batt_MW / charge_efficiency:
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
        "delivered_energy_mwh": pue * mdl.sum(P_served_IT_t),
        "battery_throughput_mwh": mdl.sum(P_charge + P_discharge),
    }


def ems_cplex_results_simple_datacenter(sol, variables, solver_status, pue):
    """Extract arrays in the same order as the EMS compute/ComponentWrapper."""
    P_served_IT_ts = np.asarray(sol.get_values(variables["P_served_IT_t"]))
    P_unserved_IT_ts = np.asarray(sol.get_values(variables["P_unserved_IT_t"]))
    P_charge_ts = np.asarray(sol.get_values(variables["P_charge"]))
    P_discharge_ts = np.asarray(sol.get_values(variables["P_discharge"]))
    return (
        pue * P_served_IT_ts,
        np.asarray(sol.get_values(variables["P_curtailment_t"])),
        P_discharge_ts - P_charge_ts,
        np.asarray(sol.get_values(variables["E_SOC_t"])),
        P_charge_ts,
        P_discharge_ts,
        P_served_IT_ts,
        P_unserved_IT_ts,
        pue * P_unserved_IT_ts,
        solver_status,
    )


class ems_simple_datacenter_max_reliability:
    def __init__(self, N_time, ems_type='cplex', time_limit_seconds=30, threads=1,
                 beta=.25, kappa=.10, epsilon_mw=.001, mip_relative_gap=1e-4,
                 random_seed=0):
        if ems_type != 'cplex':
            raise ValueError('Only CPLEX is supported')
        self.N_time = int(N_time)
        self.options = dict(time_limit_seconds=time_limit_seconds, threads=threads,
                            beta=beta, kappa=kappa, epsilon_mw=epsilon_mw,
                            mip_relative_gap=mip_relative_gap, random_seed=random_seed)
        self.solver_status = None

    def compute(self, wind_t, solar_t, b_P, b_E, battery_depth_of_discharge,
                battery_charge_efficiency, battery_initial_soc, facility_load_mw, pue):
        self.solver_status = None
        if np.shape(wind_t) != (self.N_time,) or np.shape(solar_t) != (self.N_time,):
            raise ValueError('Generation arrays must have N_time entries')
        values = [np.asarray(v).item() for v in (b_P, b_E, battery_depth_of_discharge,
            battery_charge_efficiency, battery_initial_soc, facility_load_mw, pue)]
        result = ems_cplex_simple_datacenter_max_reliability(wind_t, solar_t, *values, **self.options)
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
