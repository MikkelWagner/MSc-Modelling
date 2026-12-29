"""Reconstruct processing, deadline feasibility and class service from hourly dispatch."""
import numpy as np

from hydesign.metrics_simple_datacenter import validate_dispatch, check_dc_hourly


def validate_workload(hourly, soc, status, *, capacity, wcr, flexible_share, delay_hours,
                      reliability_target, flexible_target, epsilon_mw, pue,
                      power, energy, depth, efficiency, initial_soc, active_power_factor=1., epsilon_work=None):
    n = len(hourly["wind_mw"])
    atol = 1e-5
    def series(name):
        values = np.asarray(hourly[name], dtype=float)
        if values.shape != (n,) or not np.isfinite(values).all() or np.any(values < -atol):
            raise ValueError(f"Invalid hourly {name}")
        return values

    firm = series("firm_arrivals")
    flex = series("flexible_arrivals")
    immediate = series("firm_processed")
    shifted = series("flexible_processed")
    lost = series("flexible_lost")
    q = series("backlog")
    np.testing.assert_allclose(firm, capacity*wcr*(1-flexible_share), atol=1e-12, rtol=0)
    np.testing.assert_allclose(flex, capacity*wcr*flexible_share, atol=1e-12, rtol=0)
    firm_loss = firm - immediate
    np.testing.assert_allclose(series("firm_lost"), firm_loss, atol=atol, rtol=0)
    if np.any(immediate > firm + atol) or np.any(lost > flex + atol):
        raise ValueError("Class service or loss exceeds arrivals")
    processed = immediate + shifted
    if np.any(processed > capacity + atol):
        raise ValueError("Shared processing capacity exceeded")
    # Independent prefix test: all selected arrivals through hour t-D must
    # already be complete, and no completion can precede its arrival.
    selected = np.r_[0., np.cumsum(flex-lost)]
    completed = np.cumsum(shifted)
    due = selected[np.maximum(0, np.arange(1, n+1) - min(delay_hours, n))]
    if np.any(completed < due-atol) or np.any(completed > selected[1:] + atol):
        raise ValueError("Early processing or missed deadline")
    np.testing.assert_allclose(q, selected[1:]-completed, atol=atol, rtol=0)
    if abs(q[-1]) > atol or abs(selected[-1]-completed[-1]) > atol:
        raise ValueError("Unfinished selected work at year end")

    # The electrical load presented to the off-grid bus is scheduled processing.
    # Work lost at admission is accounted above and consumes no bus power.
    check_dc_hourly(hourly, capacity, firm+flex, processed, firm_loss+lost, active_power_factor)
    zero = np.zeros(n)
    physical = dict(hourly, firm_demand_it_mw=processed, served_firm_it_mw=processed,
                    unserved_firm_it_mw=zero, facility_load_mw=processed*pue*active_power_factor,
                    unserved_facility_mw=zero)
    residuals = validate_dispatch(physical, soc, status, power, energy, depth,
                                  efficiency, initial_soc, pue, atol, active_power_factor=active_power_factor)
    active = firm > 0
    failures = (firm_loss > epsilon_work if epsilon_work is not None
                else pue*active_power_factor*firm_loss > epsilon_mw)
    failed = int(np.count_nonzero(active & failures))
    n_firm = int(active.sum())
    allowed = int(np.floor((1-reliability_target)*n_firm + 1e-9))
    flexible_volume = float(flex.sum())
    fraction = float(shifted.sum()/flexible_volume) if flexible_volume else None
    target_volume = flexible_target*flexible_volume
    deficit = max(0., float(target_volume-shifted.sum()))
    return dict(firm_hours=n_firm, failed_firm_hours=failed, allowed_failed_firm_hours=allowed,
                excess_firm_hours=max(0, failed-allowed),
                firm_reliability=1-failed/n_firm if n_firm else None,
                flexible_reliability=fraction,
                flexible_target_shortfall_mwh=deficit,
                flexible_shortfall_hours=n*deficit/flexible_volume if flexible_volume else 0.,
                flexible_target_shortfall_pct=100*deficit/flexible_volume if flexible_volume else None,
                firm_arrivals_mwh=float(firm.sum()), flexible_arrivals_mwh=flexible_volume,
                firm_processed_mwh=float(immediate.sum()), flexible_processed_mwh=float(shifted.sum()),
                firm_lost_mwh=float(firm_loss.sum()), flexible_lost_mwh=float(lost.sum()),
                firm_target_active=bool(n_firm), flexible_target_active=bool(flexible_volume),
                targets_met=failed <= allowed and (fraction is None or fraction >= flexible_target-1e-10),
                physical_residuals=residuals)
