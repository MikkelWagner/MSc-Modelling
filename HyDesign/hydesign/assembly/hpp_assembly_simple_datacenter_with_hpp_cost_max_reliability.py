import numpy as np
import openmdao.api as om
import pandas as pd

from hydesign.assembly.hpp_assembly import hpp_base
from hydesign.costs.cost_simple_datacenter import datacenter_cost_annualized_comp
from hydesign.costs.costs import wpp_cost_comp, pvp_cost_comp, battery_cost_comp, shared_cost_comp
from hydesign.costs.cost_simple_hpp_with_hpp_cost import (
    HPP_COST_NAMES, hpp_cost_annualized_comp, BATTERY_REPLACEMENT_COST_NAMES,
)
from hydesign.ems.ems_simple_datacenter_max_reliability import ems_simple_datacenter_comp_max_reliability as ems
from hydesign.metrics_simple_datacenter import firm_load_metrics, validate_dispatch, add_dc_hourly, dc_accounting
from hydesign.finance.finance_simple_datacenter import (
    FINANCE_PARAMETERS, SCALAR_OUTPUTS, VECTOR_OUTPUTS, finance_simple_datacenter_comp,
)
from hydesign.pv.pv import pvp_comp as pvp
from hydesign.weather.weather import ABL_comp as ABL
from hydesign.wind.wind import genericWake_surrogate_comp as genericWake_surrogate
from hydesign.wind.wind import genericWT_surrogate_comp as genericWT_surrogate
from hydesign.wind.wind import get_rotor_d
from hydesign.wind.wind import wpp_comp as wpp


class hpp_model_simple_datacenter_with_hpp_cost_max_reliability(hpp_base):
    """Fixed-load dispatch with native generation/costs and selectable EMS policy."""

    ems_component = ems
    processed_it_output = "served_firm_it_mw"

    def ems_options(self, sim_pars):
        return dict(beta=sim_pars.get("ems_beta_max_reliability", .25),
                    kappa=sim_pars.get("ems_kappa_max_reliability", .10),
                    mip_relative_gap=sim_pars.get("ems_mip_gap_max_reliability", 1e-4))

    def __init__(self, sim_pars_fn, include_lifetime_finance=False, **kwargs):
        hpp_base.__init__(self, sim_pars_fn=sim_pars_fn, **kwargs)

        N_time = self.N_time
        N_ws = self.N_ws
        sim_pars = self.sim_pars
        self.include_lifetime_finance = include_lifetime_finance
        input_ts_fn = sim_pars["input_ts_fn"]
        self.datacenter_firm_revenue_per_mwh_it = sim_pars["datacenter_firm_revenue_per_mwh_it"]
        rate = self.datacenter_firm_revenue_per_mwh_it
        if rate is None or not np.isfinite(rate) or rate < 0:
            raise ValueError("datacenter_firm_revenue_per_mwh_it must be finite and nonnegative")

        ems_options = self.ems_options(sim_pars)
        comps = [
            ("abl", ABL(weather_fn=input_ts_fn, N_time=N_time)),
            ("genericWT", genericWT_surrogate(genWT_fn=sim_pars["genWT_fn"], N_ws=N_ws)),
            ("genericWake", genericWake_surrogate(genWake_fn=sim_pars["genWake_fn"], N_ws=N_ws)),
            ("wpp", wpp(N_time=N_time, N_ws=N_ws, wpp_efficiency=self.wpp_efficiency)),
            (
                "pvp",
                pvp(
                    weather_fn=input_ts_fn,
                    N_time=N_time,
                    latitude=sim_pars["latitude"],
                    longitude=sim_pars["longitude"],
                    altitude=sim_pars["altitude"],
                    tracking=sim_pars["tracking"],
                ),
            ),
            (
                "ems",
                self.ems_component(
                    N_time=N_time,
                    ems_type=sim_pars["ems_type"],
                    dispatch_policy=sim_pars.get("dispatch_policy", "maximum_availability"),
                    reliability_target=sim_pars.get("reliability_target"),
                    battery_throughput_penalty_budget_mwh=sim_pars.get("battery_throughput_penalty_budget_mwh", .1),
                    time_limit_seconds=sim_pars["ems_time_limit_seconds"],
                    threads=sim_pars["ems_threads"],
                    epsilon_mw=sim_pars["epsilon_mw"],
                    wcr=sim_pars.get("wcr", 1.),
                    active_power_factor=sim_pars.get("active_power_factor", 1.),
                    epsilon_work=sim_pars.get("epsilon_work"),
                    random_seed=sim_pars.get("ems_seed_max_reliability", 0),
                    **ems_options,
                ),
            ),
            (
                "datacenter_cost",
                datacenter_cost_annualized_comp(
                    datacenter_facility_capex_per_mw_it=sim_pars["datacenter_facility_capex_per_mw_it"],
                    datacenter_it_capex_per_mw_it=sim_pars["datacenter_it_capex_per_mw_it"],
                    datacenter_fixed_opex_per_mw_it_year=sim_pars["datacenter_fixed_opex_per_mw_it_year"],
                    datacenter_discount_rate=sim_pars["datacenter_discount_rate"],
                    datacenter_facility_lifetime_years=sim_pars["datacenter_facility_lifetime_years"],
                    datacenter_it_lifetime_years=sim_pars["datacenter_it_lifetime_years"],
                ),
            ),
        ]
        # Native asset costs consume the same design and pre-curtailment wind
        # generation used above. Shared BOS uses facility demand + rated b_P.
        comps.extend([
            ("wpp_cost", wpp_cost_comp(
                wind_turbine_cost=sim_pars["wind_turbine_cost"],
                wind_civil_works_cost=sim_pars["wind_civil_works_cost"],
                wind_fixed_onm_cost=sim_pars["wind_fixed_onm_cost"],
                wind_variable_onm_cost=sim_pars["wind_variable_onm_cost"],
                d_ref=sim_pars["d_ref"], hh_ref=sim_pars["hh_ref"],
                p_rated_ref=sim_pars["p_rated_ref"], N_time=N_time,
            )),
            ("pvp_cost", pvp_cost_comp(
                solar_PV_cost=sim_pars["solar_PV_cost"],
                solar_hardware_installation_cost=sim_pars["solar_hardware_installation_cost"],
                solar_inverter_cost=sim_pars["solar_inverter_cost"],
                solar_fixed_onm_cost=sim_pars["solar_fixed_onm_cost"],
            )),
            ("battery_cost", battery_cost_comp(
                battery_energy_cost=sim_pars["battery_energy_cost"],
                battery_power_cost=sim_pars["battery_power_cost"],
                battery_BOP_installation_commissioning_cost=sim_pars["battery_BOP_installation_commissioning_cost"],
                battery_control_system_cost=sim_pars["battery_control_system_cost"],
                battery_energy_onm_cost=sim_pars["battery_energy_onm_cost"],
                # One healthy year counts the initial battery once. This is only
                # the native SoH array horizon, not the economic recovery period.
                # Scheduled replacement is counted only by hpp_cost_annualized.
                life_y=1, battery_price_reduction_per_year=0.0,
            )),
            ("shared_capacity", om.ExecComp(
                "G_proxy_MW = facility_load_mw + b_P",
                G_proxy_MW={"units": "MW"}, facility_load_mw={"units": "MW"},
                b_P={"units": "MW"},
            )),
            ("shared_cost", shared_cost_comp(
                hpp_BOS_soft_cost=sim_pars["hpp_BOS_soft_cost"],
                hpp_grid_connection_cost=sim_pars["hpp_grid_connection_cost"],
                land_cost=sim_pars["land_cost"],
            ), {"G_MW": "G_proxy_MW"}),
            ("shared_land", om.ExecComp("CAPEX_sh_land = CAPEX_sh - CAPEX_sh_fixed")),
            ("hpp_cost_annualized", hpp_cost_annualized_comp(
                wind_WACC=sim_pars["wind_WACC"],
                solar_WACC=sim_pars["solar_WACC"],
                battery_WACC=sim_pars["battery_WACC"],
                hpp_economic_lifetime_years=sim_pars["hpp_economic_lifetime_years"],
                battery_replacement_year=sim_pars["battery_replacement_year"],
                battery_replacement_cost_fraction=sim_pars["battery_replacement_cost_fraction"],
            )),
        ])
        if include_lifetime_finance:
            # Native promoted-name connections: raw asset costs flow directly
            # into finance. The dispatch remains a single representative year.
            comps.extend([
                ("served_it_energy", om.ExecComp(
                    f"served_it_energy_mwh = sum({self.processed_it_output}) * time_step_hours",
                    **{self.processed_it_output: {"val": np.zeros(N_time), "units": "MW"}},
                    time_step_hours={"val": 1.0, "units": "h"},
                    served_it_energy_mwh={"units": "MW*h"},
                )),
                ("finance", finance_simple_datacenter_comp(
                    flexible_revenue_factor=ems_options.get("flexible_revenue_factor"),
                    **{name: sim_pars[name] for name in FINANCE_PARAMETERS})),
            ])
        prob = self.get_prob(comps)
        # Native battery_cost omits energy units; EMS declares MW*h.
        prob.model.set_input_defaults("b_E", units="MW*h")
        prob.setup()
        # SoH is health, not SOC. No upward resets after the initial investment.
        prob.set_val("SoH", np.ones(N_time))

        # Additional parameters, as in the original assembly.
        prob.set_val("land_use_per_solar_MW", sim_pars["land_use_per_solar_MW"])
        prob.set_val("battery_depth_of_discharge", sim_pars["battery_depth_of_discharge"])
        prob.set_val("battery_charge_efficiency", sim_pars["battery_charge_efficiency"])
        prob.set_val("battery_initial_soc", sim_pars["battery_initial_soc"])
        prob.set_val("facility_load_mw", sim_pars["facility_load_mw"])
        prob.set_val("pue", sim_pars["pue"])
        if include_lifetime_finance:
            prob.set_val("datacenter_firm_revenue_per_mwh_it", rate)
        self.prob = prob

        self.list_vars = [
            "clearance [m]", "sp [W/m2]", "p_rated [MW]", "Nwt",
            "wind_MW_per_km2 [MW/km2]", "solar_MW [MW AC]",
            "surface_tilt [deg]", "surface_azimuth [deg]", "DC_AC_ratio",
            "b_P [MW]", "b_E_h [h]",
        ]
        self.cost_output_names = (
            "CAPEX_dc_facility", "CAPEX_dc_it", "CAPEX_dc_total", "OPEX_dc",
            "annualized_CAPEX_dc_facility", "annualized_CAPEX_dc_it",
            "annualized_CAPEX_dc_total", "annualized_cost_dc",
        )
        self.cost_output_names += HPP_COST_NAMES
        self.list_out_vars = ["LOLH [h]", "firm_reliability [-]", "EENS [MWh]"] + [
            "it_capacity_mw [MW_IT]", "served_it_energy_mwh [MWh_IT/year]",
            "Revenue_dc [EUR/year]",
        ] + [
            name + (" [MW]" if name == "G_proxy_MW" else
                    " [EUR]" if name.startswith("CAPEX_") or name in BATTERY_REPLACEMENT_COST_NAMES
                    else " [EUR/year]")
            for name in self.cost_output_names
        ] + ["net_annual_value [EUR/year]", "net_annual_value_dc_only [EUR/year]",
             "net_annual_value_system [EUR/year]"]
        self.finance_output_names = tuple(name for name in SCALAR_OUTPUTS if name != "Revenue_dc") if include_lifetime_finance else ()
        self.list_out_vars += [name + (" [years]" if "payback" in name else
            " [-]" if name in ("IRR_system", "NPV_over_CAPEX_system", "NPV_over_PV_CAPEX_system") else
            " [EUR/year]" if name == "OPEX_system" else " [EUR]")
            for name in self.finance_output_names]

    def check_inputs(self, sim_pars):
        # Check before hpp_base can truncate/sample a nonannual weather file.
        super().check_inputs(sim_pars)
        for name in ("hpp_BOS_soft_cost", "hpp_grid_connection_cost", "land_cost"):
            if not np.isfinite(sim_pars[name]) or sim_pars[name] < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if sim_pars["hpp_grid_connection_cost"] != 0:
            raise ValueError("The off-grid model requires hpp_grid_connection_cost = 0")
        if sim_pars.get("input_ts_fn") is None:
            raise ValueError("Stage 1 requires an existing hourly weather file")
        if sim_pars.get("weeks_per_season_per_year") is not None:
            raise ValueError("Stage 1 requires the full year, without sampling")
        if sim_pars.get("life_y", sim_pars.get("N_life")) != 1:
            raise ValueError("Stage 1 uses one weather year, not lifetime operation")
        weather = pd.read_csv(sim_pars["input_ts_fn"], index_col=0, parse_dates=True)
        index = pd.DatetimeIndex(weather.index)
        if (len(index) != 8760 or index.hasnans or not index.is_unique
                or not np.all(index[1:] - index[:-1] == pd.Timedelta(hours=1))):
            raise ValueError("Stage 1 requires 8760 consecutive hourly weather rows")
        if not np.all(np.isfinite(weather.select_dtypes(include=[np.number]).values)):
            raise ValueError("Weather contains nonfinite values")

    def evaluate(
        self,
        clearance,
        sp,
        p_rated,
        Nwt,
        wind_MW_per_km2,
        solar_MW,
        surface_tilt,
        surface_azimuth,
        DC_AC_ratio,
        b_P,
        b_E_h,
    ):
        """Evaluate one fixed design with the original positional design inputs.

        Parameters
        ----------
        clearance : Blade tip clearance [m].
        sp : Wind turbine specific power [W/m2].
        p_rated : Turbine rated power [MW].
        Nwt : Number of turbines.
        wind_MW_per_km2 : Wind installation density [MW/km2].
        solar_MW : PV AC capacity [MW].
        surface_tilt, surface_azimuth : PV angles [degrees].
        DC_AC_ratio : PV DC/AC ratio.
        b_P : Battery reference power rating [MW].
        b_E_h : Nominal battery duration [h]; b_E = b_P * b_E_h.

        Returns
        -------
        outputs : Technical metrics followed by DC size, energy, revenue and costs.
            Hourly arrays are also in self.hourly and self.prob; SOC is
            self.soc_mwh, with N_time + 1 states. Solver details are in
            self.solver_status. Both policies undergo independent reliability validation.
        """
        self.inputs = [
            clearance,
            sp,
            p_rated,
            Nwt,
            wind_MW_per_km2,
            solar_MW,
            surface_tilt,
            surface_azimuth,
            DC_AC_ratio,
            b_P,
            b_E_h,
        ]
        if not np.all(np.isfinite(self.inputs)):
            raise ValueError("Design inputs must be finite")
        if min(sp, p_rated, wind_MW_per_km2, DC_AC_ratio) <= 0:
            raise ValueError("Specific power, turbine rating, density and DC/AC ratio must be positive")
        if min(clearance, Nwt, solar_MW, b_P, b_E_h) < 0 or int(Nwt) != Nwt:
            raise ValueError("Invalid capacity, clearance or turbine count")
        if not 0 <= surface_tilt <= 90:
            raise ValueError("PV tilt must be between 0 and 90 degrees")

        prob = self.prob
        d = get_rotor_d(p_rated * 1e6 / sp)
        hh = d / 2 + clearance
        wind_MW = Nwt * p_rated
        Awpp = wind_MW / wind_MW_per_km2
        b_E = b_E_h * b_P

        # Pass design variables, matching the original assembly.
        prob.set_val("hh", hh)
        prob.set_val("d", d)
        prob.set_val("p_rated", p_rated)
        prob.set_val("Nwt", Nwt)
        prob.set_val("Awpp", Awpp)
        prob.set_val("surface_tilt", surface_tilt)
        prob.set_val("surface_azimuth", surface_azimuth)
        prob.set_val("DC_AC_ratio", DC_AC_ratio)
        prob.set_val("solar_MW", solar_MW)
        prob.set_val("b_P", b_P)
        prob.set_val("b_E", b_E)
        # The promoted facility_load_mw input is nominal, including for shared BOS.
        prob.set_val(
            "it_capacity_mw",
            prob.get_val("facility_load_mw").item() / prob.get_val("pue").item(),
        )

        # Clear previous results so a failed evaluation cannot expose stale ones.
        self.hourly = None
        self.soc_mwh = None
        self.solver_status = None
        self.metrics = None
        self.outputs = None
        self.economics = None
        self.finance = None
        prob.run_model()
        return self.collect_results(b_P, b_E)

    def collect_results(self, b_P, b_E):
        prob = self.prob
        self.solver_status = prob.model.ems.ems_model.solver_status
        self.soc_mwh = prob.get_val("b_E_SOC_t").copy()
        facility_load_mw = prob.get_val("facility_load_mw").item()
        pue = prob.get_val("pue").item()
        capacity = facility_load_mw / pue
        a = self.sim_pars.get("active_power_factor", 1.)
        arrivals = capacity * self.sim_pars.get("wcr", 1.)
        eps = self.sim_pars.get("epsilon_work")
        self.hourly = {
            "wind_mw": prob.get_val("wind_t").copy(),
            "pv_mw": prob.get_val("solar_t").copy(),
            "renewable_available_mw": prob.get_val("wind_t") + prob.get_val("solar_t"),
            "facility_load_mw": np.full(self.N_time, pue*a*arrivals),
            "firm_demand_it_mw": np.full(self.N_time, arrivals),
            "served_facility_mw": prob.get_val("hpp_t").copy(),
            "unserved_facility_mw": prob.get_val("unserved_facility_mw").copy(),
            "served_firm_it_mw": prob.get_val("served_firm_it_mw").copy(),
            "unserved_firm_it_mw": prob.get_val("unserved_firm_it_mw").copy(),
            "charge_mw": prob.get_val("charge_mw").copy(),
            "discharge_mw": prob.get_val("discharge_mw").copy(),
            "curtailment_mw": prob.get_val("hpp_curt_t").copy(),
        }
        add_dc_hourly(self.hourly, capacity, self.hourly["firm_demand_it_mw"],
                      self.hourly["served_firm_it_mw"], self.hourly["unserved_firm_it_mw"], a)
        self.validation = validate_dispatch(
            self.hourly, self.soc_mwh, self.solver_status, b_P, b_E,
            prob.get_val("battery_depth_of_discharge").item(),
            prob.get_val("battery_charge_efficiency").item(),
            prob.get_val("battery_initial_soc").item(), pue, active_power_factor=a,
        )
        self.metrics = firm_load_metrics(
            self.hourly["unserved_facility_mw"], unserved_work=self.hourly["unserved_firm_it_mw"],
            epsilon_work=eps, epsilon_mw=self.sim_pars["epsilon_mw"] if eps is None else pue*a*eps
        )
        self.metrics["delivered_energy_mwh"] = float(self.hourly["served_facility_mw"].sum())
        self.metrics["curtailment_mwh"] = float(self.hourly["curtailment_mw"].sum())
        self.metrics["battery_throughput_mwh"] = float(
            (self.hourly["charge_mw"] + self.hourly["discharge_mw"]).sum()
        )
        # dt = 1 hour for the validated 8760-hour profile. EUR/MWh_IT times
        # served MWh_IT/year gives EUR/year, comparable with annualized cost.
        if self.include_lifetime_finance:
            served_it_energy_mwh = prob.get_val("served_it_energy_mwh").item()
            Revenue_dc = prob.get_val("Revenue_dc").item()
            self.finance = {name: prob.get_val(name).copy() for name in VECTOR_OUTPUTS}
        else:
            served_it_energy_mwh = float(self.hourly["served_firm_it_mw"].sum())
            Revenue_dc = self.datacenter_firm_revenue_per_mwh_it * served_it_energy_mwh
        self.economics = {
            name: prob.get_val(name).item() for name in self.cost_output_names
        }
        self.economics.update({
            "facility_load_mw": facility_load_mw,
            "it_capacity_mw": prob.get_val("it_capacity_mw").item(),
            "served_it_energy_mwh": served_it_energy_mwh,
            "served_facility_energy_mwh": self.metrics["delivered_energy_mwh"],
            "datacenter_firm_revenue_per_mwh_it": self.datacenter_firm_revenue_per_mwh_it,
            "Revenue_dc": Revenue_dc,
            "net_annual_value": Revenue_dc - self.economics["annualized_cost_dc"],
        })
        self.economics.update(dc_accounting(self.sim_pars, capacity, self.hourly,
                                            self.inputs[2]*self.inputs[3], self.inputs[5], b_E))
        self.economics["forgone_revenue"] = (self.economics["lost_workload_mwh"]
                                              * self.datacenter_firm_revenue_per_mwh_it)
        self.economics["net_annual_value_dc_only"] = self.economics["net_annual_value"]
        self.economics["net_annual_value_system"] = (
            self.economics["net_annual_value"] - self.economics["annualized_cost_hpp"]
        )
        self.economics.update({name: prob.get_val(name).item() for name in self.finance_output_names})
        # EMS availability penalties are excluded from actual economic accounting.
        outputs = np.hstack([
            self.metrics["LOLH"], self.metrics["firm_reliability"], self.metrics["EENS"],
            self.economics["it_capacity_mw"], served_it_energy_mwh, Revenue_dc,
            *[self.economics[name] for name in self.cost_output_names],
            self.economics["net_annual_value"],
            self.economics["net_annual_value_dc_only"],
            self.economics["net_annual_value_system"],
            *[self.economics[name] for name in self.finance_output_names],
        ])
        self.outputs = outputs
        return outputs
