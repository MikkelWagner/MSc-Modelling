"""Firm-load service metrics, independent of dispatch and equipment availability."""

import numpy as np


def validate_dc_options(wcr, active_power_factor, epsilon_work):
    """An omitted work threshold selects the historical facility-MW contract."""
    for name, value in (("wcr", wcr), ("active_power_factor", active_power_factor),
                        ("epsilon_work", epsilon_work)):
        if name == "epsilon_work" and value is None:
            continue
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating))
                or not np.isfinite(value) or value < 0):
            raise ValueError(f"{name} must be finite and nonnegative")
    if not 0 < active_power_factor <= 1:
        raise ValueError("active_power_factor must be in (0, 1]")


def dc_reference(capacity, pue, wcr=1., active_power_factor=1.):
    """Nameplate and immediate-service reference, independent of achieved service."""
    arrivals = capacity * wcr
    return dict(wcr=wcr, active_power_factor=active_power_factor, pue=pue,
                nominal_facility_capacity_mw=pue*capacity,
                incoming_workload_per_hour=arrivals,
                computational_headroom_mw=max(0., capacity-arrivals),
                reference_facility_demand_mw=pue*active_power_factor*arrivals,
                max_it_power_mw=active_power_factor*capacity,
                max_facility_power_mw=pue*active_power_factor*capacity)


def dc_accounting(cfg, capacity, hourly, wind_mw, pv_mw, battery_mwh):
    """Annual operating quantities for both pathways. One hour per dispatch row."""
    a = cfg.get("active_power_factor", 1.)
    report = dc_reference(capacity, cfg["pue"], cfg.get("wcr", 1.), a)
    demand = report["reference_facility_demand_mw"]
    completed = float(hourly["completed_workload_mwh"].sum())
    incoming = float(hourly["incoming_workload_mwh"].sum())
    report.update(incoming_workload_mwh=incoming, completed_workload_mwh=completed,
                  lost_workload_mwh=float(hourly["lost_workload_mwh"].sum()),
                  processing_utilisation=completed/(len(hourly["wind_mw"])*capacity),
                  it_electricity_mwh=float(hourly["it_power_mw"].sum()),
                  served_facility_energy_mwh=float(hourly["served_facility_mw"].sum()),
                  overplanting=(wind_mw+pv_mw)/demand if demand else None,
                  storage_per_demand_h=battery_mwh/demand if demand else None)
    if cfg.get("epsilon_work") is not None:
        report["epsilon_work"] = cfg["epsilon_work"]
    return report


def add_dc_hourly(hourly, capacity, arrivals, processed, losses, active_power_factor):
    """Computational energies for dt=1 h, utilisation as a fraction, actual IT power in MW."""
    hourly.update(incoming_workload_mwh=arrivals, completed_workload_mwh=processed,
                  lost_workload_mwh=losses, processing_utilisation=processed/capacity,
                  it_power_mw=active_power_factor*processed)


def check_dc_hourly(h, capacity, arrivals, processed, losses, active_power_factor):
    """Reconstruct saved reporting fields from the class streams, including legacy archives."""
    if np.any(processed > capacity + 1e-5):
        raise ValueError("Installed processing capacity exceeded")
    if "completed_workload_mwh" in h:
        for key, expected in (("incoming_workload_mwh", arrivals), ("completed_workload_mwh", processed),
                              ("lost_workload_mwh", losses), ("processing_utilisation", processed/capacity),
                              ("it_power_mw", active_power_factor*processed)):
            np.testing.assert_allclose(h[key], expected, atol=1e-8, rtol=1e-10, err_msg=key)


def check_dc_accounting(cfg, design, hourly, economics):
    """Check annual reports against the original workload streams and nominal design."""
    if "completed_workload_mwh" not in hourly:
        if "completed_workload_mwh" in economics:
            raise ValueError("Missing computational dispatch fields")
        return  # Earlier archives only stored the original class streams.
    capacity = design[-1]
    pue, a, rho = cfg["pue"], cfg.get("active_power_factor", 1.), cfg.get("wcr", 1.)
    n = len(hourly["wind_mw"])
    if "firm_processed" in hourly:
        completed = hourly["firm_processed"].sum()+hourly["flexible_processed"].sum()
    else:
        completed = hourly["served_firm_it_mw"].sum()
    incoming = capacity*rho*n
    reference = pue*a*capacity*rho
    expected = dict(it_capacity_mw=capacity, nominal_facility_capacity_mw=pue*capacity,
                    wcr=rho, active_power_factor=a, pue=pue, max_it_power_mw=a*capacity,
                    max_facility_power_mw=pue*a*capacity, reference_facility_demand_mw=reference,
                    incoming_workload_per_hour=capacity*rho,
                    computational_headroom_mw=max(0., capacity-capacity*rho),
                    incoming_workload_mwh=incoming, completed_workload_mwh=completed,
                    served_it_energy_mwh=completed, lost_workload_mwh=incoming-completed,
                    processing_utilisation=completed/(capacity*n), it_electricity_mwh=a*completed,
                    served_facility_energy_mwh=pue*a*completed, G_proxy_MW=pue*capacity+design[9])
    if "firm_processed" not in hourly:
        expected["forgone_revenue"] = (hourly["unserved_firm_it_mw"].sum()
                                       * cfg["datacenter_firm_revenue_per_mwh_it"])
    if reference:
        expected.update(overplanting=(design[2]*design[3]+design[5])/reference,
                        storage_per_demand_h=design[9]*design[10]/reference)
    if cfg.get("epsilon_work") is not None:
        expected["epsilon_work"] = cfg["epsilon_work"]
    for key, value in expected.items():
        np.testing.assert_allclose(economics[key], value, rtol=1e-9, atol=1e-6, err_msg=key)


def firm_load_metrics(unserved_facility_mw, *, epsilon_mw=1e-3, delta_t_hours=1.0,
                      unserved_work=None, epsilon_work=None):
    """Count failed intervals; LOLH and EENS use the supplied interval duration.

    With epsilon_work count lost work directly. EENS includes physical shortfalls even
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
    failures = unmet > epsilon_mw
    if epsilon_work is not None:
        work = np.asarray(unserved_work, dtype=float)
        if (work.shape != unmet.shape or not np.all(np.isfinite(work)) or np.any(work < -1e-7)
                or not np.isfinite(epsilon_work) or epsilon_work < 0):
            raise ValueError("Invalid unserved workload or computational tolerance")
        failures = work > epsilon_work
    failed = int(np.count_nonzero(failures))
    # Longest chronological shortage within the simulated horizon (no wrapping).
    longest = current = 0
    for failure in failures:
        current = current + 1 if failure else 0
        longest = max(longest, current)
    return {
        "LOLH": failed * delta_t_hours,
        "firm_reliability": 1.0 - failed / unmet.size,
        "EENS": float(unmet.sum() * delta_t_hours),
        "successful_hours": (unmet.size - failed) * delta_t_hours,
        "total_hours": unmet.size * delta_t_hours,
        "epsilon_mw": epsilon_mw,
        **({"epsilon_work": epsilon_work} if epsilon_work is not None else {}),
        "full_load_factor": 1.0 - failed / unmet.size,
        "longest_shortage_hours": longest * delta_t_hours,
    }


def validate_dispatch(
    hourly, soc_mwh, solver_status, b_P, b_E, battery_depth_of_discharge,
    battery_charge_efficiency, battery_initial_soc, pue, atol=1e-5, *, active_power_factor=1.,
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
        "served_pue_mw": pue * active_power_factor * h["served_firm_it_mw"] - h["served_facility_mw"],
        "unserved_pue_mw": pue * active_power_factor * h["unserved_firm_it_mw"] - h["unserved_facility_mw"],
        "demand_pue_mw": pue * active_power_factor * h["firm_demand_it_mw"] - h["facility_load_mw"],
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
    a, rho, eps = cfg.get("active_power_factor", 1.), cfg.get("wcr", 1.), cfg.get("epsilon_work")
    capacity = cfg["facility_load_mw"]/cfg["pue"]
    demand = cfg["pue"]*a*rho*capacity
    residuals = validate_dispatch(model.hourly, model.soc_mwh, model.solver_status,
        power, power*duration, cfg["battery_depth_of_discharge"],
        cfg["battery_charge_efficiency"], cfg["battery_initial_soc"], cfg["pue"], active_power_factor=a)
    supplied = np.asarray(model.hourly["served_facility_mw"])
    if supplied.shape != (8760,):
        raise ValueError("Expected 8760 hourly results")
    np.testing.assert_allclose(model.hourly["facility_load_mw"], demand, atol=1e-8, rtol=0)
    processed = model.hourly["served_firm_it_mw"]
    lost = model.hourly["unserved_firm_it_mw"]
    np.testing.assert_allclose(model.hourly["firm_demand_it_mw"], capacity*rho, atol=1e-8, rtol=0)
    np.testing.assert_allclose(processed+lost, capacity*rho, atol=1e-8, rtol=0)
    check_dc_hourly(model.hourly, capacity, capacity*rho, processed, lost, a)
    metrics = firm_load_metrics(np.maximum(demand-supplied, 0), unserved_work=lost, epsilon_work=eps,
                                epsilon_mw=cfg["epsilon_mw"] if eps is None else cfg["pue"]*a*eps)
    allowed = int(np.floor((1-cfg["reliability_target"])*8760+1e-9))
    feasible = metrics["LOLH"] <= allowed and metrics["firm_reliability"] >= cfg["reliability_target"]-1e-12
    for key in ("CAPEX_hpp", "annualized_cost_hpp"):
        if not np.isfinite(model.economics[key]) or model.economics[key] < 0:
            raise ValueError(f"Invalid {key}")
    np.testing.assert_allclose(model.economics["served_facility_energy_mwh"], supplied.sum(), rtol=1e-10, atol=1e-6)
    np.testing.assert_allclose(supplied.sum()+metrics["EENS"], demand*8760, rtol=1e-10, atol=1e-5)
    np.testing.assert_allclose(model.hourly["unserved_facility_mw"],
                               demand-supplied, atol=1e-5, rtol=0)
    return dict(metrics=metrics, max_failed_hours=allowed, outer_feasible=bool(feasible),
                physical_residuals=residuals, certificate=model.solver_status.get("certificate"))


def validate_dispatch_policy(config, solver_status):
    """Verify policy provenance before using archived dispatch or solver evidence."""
    for key, fallback in (("wcr", 1.), ("active_power_factor", 1.), ("epsilon_work", None)):
        if key in solver_status and solver_status[key] != config.get(key, fallback):
            raise ValueError(f"Saved {key} differs from configuration")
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
