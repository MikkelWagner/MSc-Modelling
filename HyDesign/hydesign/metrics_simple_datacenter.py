"""Firm-load service metrics, independent of dispatch and equipment availability."""

import numpy as np


def firm_load_metrics(unserved_facility_mw, *, epsilon_mw=1e-3, delta_t_hours=1.0):
    """Count failed intervals; LOLH and EENS use the supplied interval duration.

    Epsilon is in facility MW, not IT MW. EENS includes small shortfalls even
    when they fall below the failure-count threshold. No annual extrapolation.
    """
    unmet = np.asarray(unserved_facility_mw, dtype=float)
    if unmet.ndim != 1 or not unmet.size or not np.all(np.isfinite(unmet)):
        raise ValueError("Unserved power must be a finite, nonempty 1-D array")
    if not np.isfinite(epsilon_mw) or epsilon_mw < 0:
        raise ValueError("epsilon_mw must be finite and nonnegative")
    if not np.isfinite(delta_t_hours) or delta_t_hours <= 0:
        raise ValueError("delta_t_hours must be positive and finite")
    if np.any(unmet < -1e-7):
        raise ValueError("Unserved power cannot be negative")
    unmet = np.maximum(unmet, 0)
    failed = int(np.count_nonzero(unmet > epsilon_mw))
    # Longest chronological shortage within the simulated horizon (no wrapping).
    longest = current = 0
    for failure in unmet > epsilon_mw:
        current = current + 1 if failure else 0
        longest = max(longest, current)
    return {
        "LOLH": failed * delta_t_hours,
        "firm_reliability": 1.0 - failed / unmet.size,
        "EENS": float(unmet.sum() * delta_t_hours),
        "successful_hours": (unmet.size - failed) * delta_t_hours,
        "total_hours": unmet.size * delta_t_hours,
        "epsilon_mw": epsilon_mw,
        "full_load_factor": 1.0 - failed / unmet.size,
        "longest_shortage_hours": longest * delta_t_hours,
    }


def validate_dispatch(
    hourly, soc_mwh, solver_status, b_P, b_E, battery_depth_of_discharge,
    battery_charge_efficiency, battery_initial_soc, pue, atol=1e-5,
):
    """Raise on invalid physics/status; return residual maxima for inspection."""
    h = hourly
    n = len(h["wind_mw"])
    required = (
        "wind_mw", "pv_mw", "renewable_available_mw", "charge_mw",
        "discharge_mw", "firm_demand_it_mw", "served_firm_it_mw",
        "unserved_firm_it_mw", "facility_load_mw", "served_facility_mw",
        "unserved_facility_mw", "curtailment_mw",
    )
    for name in required:
        a = np.asarray(h[name])
        if a.shape != (n,) or n == 0 or not np.all(np.isfinite(a)):
            raise ValueError(f"Invalid hourly array: {name}")
        if np.min(a) < -atol:
            raise ValueError(f"Negative power: {name}")
    soc = np.asarray(soc_mwh)
    if soc.shape != (n + 1,) or not np.all(np.isfinite(soc)):
        raise ValueError("SOC must contain T+1 finite states")
    if not (solver_status.get("optimal", False) or solver_status.get("feasible", False)):
        raise ValueError("Dispatch has no solver-certified feasible solution")
    dt = 1.0
    residuals = {
        "renewable_balance_mw": h["renewable_available_mw"] - h["wind_mw"] - h["pv_mw"],
        "power_balance_mw": h["renewable_available_mw"] + h["discharge_mw"]
        - h["served_facility_mw"] - h["charge_mw"] - h["curtailment_mw"],
        "demand_balance_mw": h["served_facility_mw"] + h["unserved_facility_mw"] - h["facility_load_mw"],
        "it_balance_mw": h["served_firm_it_mw"] + h["unserved_firm_it_mw"] - h["firm_demand_it_mw"],
        "served_pue_mw": pue * h["served_firm_it_mw"] - h["served_facility_mw"],
        "unserved_pue_mw": pue * h["unserved_firm_it_mw"] - h["unserved_facility_mw"],
        "demand_pue_mw": pue * h["firm_demand_it_mw"] - h["facility_load_mw"],
        "soc_transition_mwh": np.diff(soc) - dt * (
            battery_charge_efficiency * h["charge_mw"] - h["discharge_mw"] / battery_charge_efficiency),
    }
    maxima = {k: float(np.max(np.abs(v))) for k, v in residuals.items()}
    if any(v > atol for v in maxima.values()):
        raise ValueError(f"Physical balance failure: {maxima}")
    initial = battery_initial_soc * b_E
    if abs(soc[0] - initial) > atol or abs(soc[-1] - initial) > atol:
        raise ValueError("Initial/terminal SOC mismatch")
    if (soc.min() < (1 - battery_depth_of_discharge) * b_E - atol
            or soc.max() > b_E + atol):
        raise ValueError("SOC outside bounds")
    if (h["charge_mw"].max() > b_P / battery_charge_efficiency + atol
            or h["discharge_mw"].max() > b_P * battery_charge_efficiency + atol):
        raise ValueError("Battery power outside bounds")
    if np.any(h["curtailment_mw"] > h["renewable_available_mw"] + atol):
        raise ValueError("Curtailment exceeds available renewables")
    for name in ("served_facility_mw", "unserved_facility_mw"):
        if np.any(h[name] > h["facility_load_mw"] + atol):
            raise ValueError(f"Demand bound violated: {name}")
    overlap = np.minimum(h["charge_mw"], h["discharge_mw"])
    affected = overlap > atol
    if solver_status.get("dispatch_policy") == "max_to_reliability_target":
        maxima["simultaneous_operation"] = dict(
            warning=bool(np.any(affected)), affected_hours=int(np.count_nonzero(affected)),
            tolerance_mw=atol, maximum_simultaneous_power_mw=float(max(0., overlap.max())),
            simultaneous_throughput_mwh=float(2 * dt * overlap[affected].sum()))
    elif np.any(affected):
        raise ValueError("Simultaneous battery charging/discharging")
    return maxima




def validate_result(model, design):
    """Check saved/evaluated physics and economics; below-target is not an error."""
    cfg = model.sim_pars
    validate_dispatch_policy(cfg, model.solver_status)
    power, duration = design[-2:]
    residuals = validate_dispatch(model.hourly, model.soc_mwh, model.solver_status,
        power, power*duration, cfg["battery_depth_of_discharge"],
        cfg["battery_charge_efficiency"], cfg["battery_initial_soc"], cfg["pue"])
    supplied = np.asarray(model.hourly["served_facility_mw"])
    if supplied.shape != (8760,):
        raise ValueError("Expected 8760 hourly results")
    np.testing.assert_allclose(model.hourly["facility_load_mw"], cfg["facility_load_mw"], atol=1e-8, rtol=0)
    metrics = firm_load_metrics(np.maximum(cfg["facility_load_mw"]-supplied,0), epsilon_mw=cfg["epsilon_mw"])
    allowed = int(np.floor((1-cfg["reliability_target"])*8760+1e-9))
    feasible = metrics["LOLH"] <= allowed and metrics["firm_reliability"] >= cfg["reliability_target"]-1e-12
    for key in ("CAPEX_hpp", "annualized_cost_hpp"):
        if not np.isfinite(model.economics[key]) or model.economics[key] < 0:
            raise ValueError(f"Invalid {key}")
    np.testing.assert_allclose(model.economics["served_facility_energy_mwh"], supplied.sum(), rtol=1e-10, atol=1e-6)
    np.testing.assert_allclose(supplied.sum()+metrics["EENS"], cfg["facility_load_mw"]*8760, rtol=1e-10, atol=1e-5)
    np.testing.assert_allclose(model.hourly["unserved_facility_mw"],
                               cfg["facility_load_mw"]-supplied, atol=1e-5, rtol=0)
    return dict(metrics=metrics, max_failed_hours=allowed, outer_feasible=bool(feasible),
                physical_residuals=residuals, certificate=model.solver_status.get("certificate"))


def validate_dispatch_policy(config, solver_status):
    """Verify policy provenance before using archived dispatch or solver evidence."""
    policy = config.get("dispatch_policy", "maximum_availability")
    if solver_status.get("dispatch_policy", "maximum_availability") != policy:
        raise ValueError("Saved solver policy differs from configuration")
    if policy == "max_to_reliability_target":
        if (solver_status["reliability_target"] != config["reliability_target"]
                or solver_status["battery_throughput_penalty_budget_mwh"]
                != config.get("battery_throughput_penalty_budget_mwh", .1)):
            raise ValueError("Target-aware solver settings differ from configuration")


def reliability_assessment(checks, solver_status, epsilon_mw, observations=()):
    """Keep solver evidence separate from the tolerance-based acceptance rule."""
    status = solver_status or {}
    certificate = status.get("certificate") or {}
    excluded = False
    if checks is None:
        unresolved = any(not o.get("has_solution") and
                         (o.get("status_code") in (104, 106, 108) or
                          "time limit" in str(o.get("status", "")).lower())
                         for o in observations)
        assessment = "UNRESOLVED_NO_VALID_DISPATCH" if unresolved else "INVALID_EVALUATION"
    else:
        lower = certificate.get("failed_hours_lower_bound")
        excluded = lower is not None and lower > checks["max_failed_hours"]
        if status.get("dispatch_policy") == "max_to_reliability_target":
            excluded = certificate.get("excess_hours_lower_bound", 0) > 0
        if checks["outer_feasible"]:
            assessment = "VALIDATED_FEASIBLE"
            if status.get("dispatch_policy") != "max_to_reliability_target":
                excluded = False  # Historical maximum-availability assessment.
        elif excluded:
            assessment = "BELOW_TARGET_EXACT_SERVICE_CERTIFIED"
        elif status.get("termination") == "TIME_LIMIT_INCUMBENT":
            assessment = "BELOW_TARGET_TIME_LIMIT_UNRESOLVED"
        else:
            assessment = "BELOW_TARGET_UNCERTIFIED"
    return dict(reliability_assessment=assessment,
                exact_service_target_excluded=bool(excluded) if checks is not None else None,
                reported_target_excluded=bool(excluded and epsilon_mw == 0) if checks is not None else None,
                reported_target_feasibility_unresolved=bool(
                    not checks["outer_feasible"] and not (excluded and epsilon_mw == 0))
                    if checks is not None else None)


def rejected_status(observations):
    """Classify structured solver codes without interpreting exception messages."""
    if not observations:
        return "MODEL_ERROR"
    last = observations[-1]
    code = last["status_code"]
    if code in (3, 103) and not last["has_solution"]:
        return "PROVEN_INFEASIBLE"
    if code in (11, 107, 108):
        return "TIME_LIMIT_WITH_INCUMBENT" if last["has_solution"] else "TIME_LIMIT_UNRESOLVED"
    if code in (1, 101, 102) and last["has_solution"]:
        return "VALIDATION_FAILURE"
    return "SOLVER_UNRESOLVED_OR_ERROR"
