"""Annual equivalents of native asset and shared infrastructure costs.

Asset cost equations remain in hydesign.costs.costs. Economic recovery periods
are independent of the representative-year simulation. One scheduled battery
replacement is discounted before annualization; initial CAPEX is unchanged.
No physical degradation, price decline, salvage or decommissioning is modelled.
Shared BOS and land CAPEX come from the unchanged native shared_cost component.
"""

from hydesign.costs.cost_simple_datacenter import (
    _capital_recovery_factor, _validate_scalar,
)
import numpy as np
from hydesign.costs.costs import wpp_cost, pvp_cost, battery_cost, shared_cost
from hydesign.wind.wind import get_rotor_d
from hydesign.openmdao_wrapper import ComponentWrapper


RAW_HPP_COST_NAMES = ("CAPEX_w", "OPEX_w", "CAPEX_s", "OPEX_s", "CAPEX_b", "OPEX_b",
                      "CAPEX_sh", "OPEX_sh")
SHARED_REPORT_NAMES = ("G_proxy_MW", "CAPEX_sh_fixed", "CAPEX_sh_land")
BATTERY_REPLACEMENT_COST_NAMES = ("battery_replacement_cost", "discounted_battery_replacement_cost")
ANNUAL_HPP_COST_NAMES = (
    "annualized_CAPEX_wind", "annualized_cost_wind",
    "annualized_CAPEX_pv", "annualized_cost_pv",
    "annualized_CAPEX_battery", "annualized_cost_battery",
    "annualized_CAPEX_shared", "annualized_cost_shared",
    *BATTERY_REPLACEMENT_COST_NAMES,
    "CAPEX_hpp", "OPEX_hpp", "annualized_CAPEX_hpp", "annualized_cost_hpp",
)
HPP_COST_NAMES = RAW_HPP_COST_NAMES + SHARED_REPORT_NAMES + ANNUAL_HPP_COST_NAMES


class hpp_cost_annualized:
    """Annualize native CAPEX [EUR] and add native OPEX [EUR/year]."""

    def __init__(self, wind_WACC, solar_WACC, battery_WACC, hpp_economic_lifetime_years,
                 battery_replacement_year=15, battery_replacement_cost_fraction=1.0):
        lifetime = _validate_scalar(
            hpp_economic_lifetime_years, "hpp_economic_lifetime_years", positive=True,
        )
        self.CRF_wind = _capital_recovery_factor(_validate_scalar(wind_WACC, "wind_WACC"), lifetime)
        self.CRF_pv = _capital_recovery_factor(_validate_scalar(solar_WACC, "solar_WACC"), lifetime)
        self.CRF_battery = _capital_recovery_factor(_validate_scalar(battery_WACC, "battery_WACC"), lifetime)
        self.battery_WACC = _validate_scalar(battery_WACC, "battery_WACC")
        self.battery_replacement_year = _validate_scalar(
            battery_replacement_year, "battery_replacement_year", positive=True)
        if self.battery_replacement_year != int(self.battery_replacement_year) or self.battery_replacement_year >= lifetime:
            raise ValueError("One battery replacement must occur in an integer year strictly within the HPP economic lifetime")
        self.battery_replacement_cost_fraction = _validate_scalar(
            battery_replacement_cost_fraction, "battery_replacement_cost_fraction", positive=True)
        # Native HyDesign uses the mean asset WACC for shared infrastructure.
        # The thesis rates are all 6%, with a 25-year economic lifetime.
        self.CRF_shared = _capital_recovery_factor((wind_WACC + solar_WACC + battery_WACC) / 3, lifetime)

    def compute(self, CAPEX_w, OPEX_w, CAPEX_s, OPEX_s, CAPEX_b, OPEX_b,
                CAPEX_sh=0, OPEX_sh=0, **kwargs):
        CAPEX_w, OPEX_w, CAPEX_s, OPEX_s, CAPEX_b, OPEX_b, CAPEX_sh, OPEX_sh = (
            _validate_scalar(value, name) for name, value in zip(
                RAW_HPP_COST_NAMES, (CAPEX_w, OPEX_w, CAPEX_s, OPEX_s, CAPEX_b, OPEX_b, CAPEX_sh, OPEX_sh),
            )
        )
        annualized_CAPEX_wind = CAPEX_w * self.CRF_wind
        annualized_CAPEX_pv = CAPEX_s * self.CRF_pv
        battery_replacement_cost = CAPEX_b * self.battery_replacement_cost_fraction
        discounted_battery_replacement_cost = battery_replacement_cost / (
            (1 + self.battery_WACC) ** self.battery_replacement_year)
        annualized_CAPEX_battery = (CAPEX_b + discounted_battery_replacement_cost) * self.CRF_battery
        annualized_CAPEX_shared = CAPEX_sh * self.CRF_shared
        annualized_CAPEX_hpp = (annualized_CAPEX_wind + annualized_CAPEX_pv
                               + annualized_CAPEX_battery + annualized_CAPEX_shared)
        OPEX_hpp = OPEX_w + OPEX_s + OPEX_b + OPEX_sh
        return (
            annualized_CAPEX_wind, annualized_CAPEX_wind + OPEX_w,
            annualized_CAPEX_pv, annualized_CAPEX_pv + OPEX_s,
            annualized_CAPEX_battery, annualized_CAPEX_battery + OPEX_b,
            annualized_CAPEX_shared, annualized_CAPEX_shared + OPEX_sh,
            battery_replacement_cost, discounted_battery_replacement_cost,
            CAPEX_w + CAPEX_s + CAPEX_b + CAPEX_sh, OPEX_hpp,
            annualized_CAPEX_hpp, annualized_CAPEX_hpp + OPEX_hpp,
        )


class hpp_cost_annualized_comp(ComponentWrapper):
    def __init__(self, **insta_inp):
        model = hpp_cost_annualized(**insta_inp)
        super().__init__(
            inputs=[(name, {"desc": name + (" [EUR]" if name.startswith("CAPEX_") else " [EUR/year]")})
                    for name in RAW_HPP_COST_NAMES],
            outputs=[(name, {"desc": name + (" [EUR]" if name == "CAPEX_hpp" or
                                                          name in BATTERY_REPLACEMENT_COST_NAMES else " [EUR/year]")})
                     for name in ANNUAL_HPP_COST_NAMES],
            function=model.compute,
        )


def annual_cost_bound(config, variables, facility_load_max_mw=None):
    """Bound native costs over the box with fixed geometry and nonnegative rates.

    Wind variable OPEX uses continuous nameplate output for 8760 hours. Native
    cost classes evaluate the upper capacities; this is not a dispatch shortcut.
    """
    def maximum(name):
        var = variables[name]
        return var["limits"][1] if var["var_type"] == "design" else var["value"]

    def parameters(names):
        values = {name: config[name] for name in names}
        if any(not np.isfinite(v) or v < 0 for v in values.values()):
            raise ValueError("Cost-bound coefficients must be finite and nonnegative")
        return values

    rated = maximum("p_rated [MW]")
    diameter = get_rotor_d(rated * 1e6 / maximum("sp [W/m2]"))
    count = maximum("Nwt")
    wind = wpp_cost(**parameters((
        "wind_turbine_cost", "wind_civil_works_cost", "wind_fixed_onm_cost",
        "wind_variable_onm_cost", "d_ref", "hh_ref", "p_rated_ref",
    )), N_time=8760)
    cw, ow = wind.compute(
        count, diameter / 2 + maximum("clearance [m]"), diameter, rated,
        np.full(8760, count * rated * max(1.0, config["wpp_efficiency"])),
    )
    pv = pvp_cost(**parameters((
        "solar_PV_cost", "solar_hardware_installation_cost",
        "solar_inverter_cost", "solar_fixed_onm_cost",
    )))
    cs, os = pv.compute(maximum("solar_MW [MW AC]"), maximum("DC_AC_ratio"))
    battery = battery_cost(**parameters((
        "battery_energy_cost", "battery_power_cost",
        "battery_BOP_installation_commissioning_cost", "battery_control_system_cost",
        "battery_energy_onm_cost",
    )), life_y=1, battery_price_reduction_per_year=0)
    cb, ob = battery.compute(
        maximum("b_P [MW]") * maximum("b_E_h [h]"), maximum("b_P [MW]"), np.ones(8760),
    )
    annual = hpp_cost_annualized(
        config["wind_WACC"], config["solar_WACC"], config["battery_WACC"],
        config["hpp_economic_lifetime_years"],
        battery_replacement_year=config["battery_replacement_year"],
        battery_replacement_cost_fraction=config["battery_replacement_cost_fraction"],
    )
    facility_max = config["facility_load_mw"] if facility_load_max_mw is None else facility_load_max_mw
    if not np.isfinite(facility_max) or facility_max < 0:
        raise ValueError("Invalid maximum facility demand for shared-cost bound")
    shared = shared_cost(**parameters(("hpp_BOS_soft_cost", "hpp_grid_connection_cost", "land_cost")))
    csh, osh, *_ = shared.compute(
        facility_max + maximum("b_P [MW]"),
        count * rated / maximum("wind_MW_per_km2 [MW/km2]"),
        maximum("solar_MW [MW AC]") * config["land_use_per_solar_MW"],
    )
    bound = float(annual.compute(cw, ow, cs, os, cb, ob, csh, osh)[-1])
    if not np.isfinite(bound) or bound < 0:
        raise ValueError("Invalid annual HPP cost bound")
    return bound


def annual_cost_from_dispatch(cfg, design, wind):
    """Independently recalculate installed HPP costs through unchanged native classes."""
    import numpy as np
    from hydesign.costs.costs import wpp_cost, pvp_cost, battery_cost, shared_cost
    from hydesign.wind.wind import get_rotor_d
    clearance, sp, rated, count, density, solar, tilt, azimuth, ratio, power, duration = design
    diameter = get_rotor_d(rated*1e6/sp)
    def params(*keys):
        return {key:cfg[key] for key in keys}
    cw, ow = wpp_cost(N_time=len(wind), **params(
        'wind_turbine_cost','wind_civil_works_cost','wind_fixed_onm_cost',
        'wind_variable_onm_cost','d_ref','hh_ref','p_rated_ref')).compute(
            count, clearance+diameter/2, diameter, rated, wind)
    cs, osolar = pvp_cost(**params('solar_PV_cost','solar_hardware_installation_cost',
        'solar_inverter_cost','solar_fixed_onm_cost')).compute(solar,ratio)
    cb, ob = battery_cost(life_y=1, battery_price_reduction_per_year=0, **params(
        'battery_energy_cost','battery_power_cost','battery_BOP_installation_commissioning_cost',
        'battery_control_system_cost','battery_energy_onm_cost')).compute(
            power*duration,power,np.ones(len(wind)))
    csh, osh, *_ = shared_cost(**params('hpp_BOS_soft_cost','hpp_grid_connection_cost','land_cost')).compute(
        cfg['facility_load_mw']+power, count*rated/density, solar*cfg['land_use_per_solar_MW'])
    annual = hpp_cost_annualized(**params('wind_WACC','solar_WACC','battery_WACC',
        'hpp_economic_lifetime_years','battery_replacement_year','battery_replacement_cost_fraction'))
    return float(annual.compute(cw,ow,cs,osolar,cb,ob,csh,osh)[-1])
