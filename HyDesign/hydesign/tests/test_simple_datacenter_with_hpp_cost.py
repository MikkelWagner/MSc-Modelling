"""Native HPP costs, shared infrastructure, annualization and replacements."""

import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import yaml

from hydesign.costs.costs import wpp_cost, pvp_cost, battery_cost
from hydesign.costs.cost_simple_hpp_with_hpp_cost import (
    hpp_cost_annualized, HPP_COST_NAMES, ANNUAL_HPP_COST_NAMES,
)


ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "hydesign/examples"
YAML_PATH = EXAMPLES / "thesis_simple_datacenter/simple_datacenter.yml"
PARAMETERS = yaml.safe_load(YAML_PATH.read_text())
WIND_KEYS = ("wind_turbine_cost", "wind_civil_works_cost", "wind_fixed_onm_cost",
             "wind_variable_onm_cost", "d_ref", "hh_ref", "p_rated_ref")
PV_KEYS = ("solar_PV_cost", "solar_hardware_installation_cost", "solar_inverter_cost", "solar_fixed_onm_cost")
BATTERY_KEYS = ("battery_energy_cost", "battery_power_cost", "battery_BOP_installation_commissioning_cost",
                "battery_control_system_cost", "battery_energy_onm_cost")


def parameters(keys):
    return {key: PARAMETERS[key] for key in keys}


class ConfigurationAndAnnualizationTests(unittest.TestCase):
    def test_shared_yaml_contains_all_workflows_and_native_cost_assumptions(self):
        original = yaml.safe_load((EXAMPLES / "Europe/hpp_pars.yml").read_text())
        self.assertEqual(list(YAML_PATH.parent.glob("*.yml")), [YAML_PATH])
        self.assertEqual(PARAMETERS["reliability_target"], .999)
        self.assertEqual(PARAMETERS["datacenter_discount_rate"], .075)
        for name in ("facility_load_min_mw", "sizing_time_limit_seconds",
                     "hpp_sizing_time_limit_seconds", "variables", "optimization_method"):
            self.assertIn(name, PARAMETERS)
        for name in WIND_KEYS + PV_KEYS + BATTERY_KEYS + ("wind_WACC", "solar_WACC", "battery_WACC"):
            self.assertEqual(PARAMETERS[name], original[name], name)
        self.assertEqual(PARAMETERS["hpp_economic_lifetime_years"], original["N_life"])
        self.assertEqual(PARAMETERS["N_life"], 1)
        self.assertEqual(PARAMETERS["hpp_BOS_soft_cost"], 119940)
        self.assertEqual(PARAMETERS["hpp_grid_connection_cost"], 0)
        self.assertEqual(PARAMETERS["land_cost"], 300000)
        self.assertEqual(PARAMETERS["battery_replacement_year"], 15)
        self.assertEqual(PARAMETERS["battery_replacement_cost_fraction"], 1.)
        for name in ("decommissioning_cost_w", "decommissioning_cost_s", "battery_price_reduction_per_year"):
            self.assertNotIn(name, PARAMETERS)

    def test_crfs_and_aggregation(self):
        model = hpp_cost_annualized(**parameters(("wind_WACC", "solar_WACC", "battery_WACC", "hpp_economic_lifetime_years")))
        expected = .06 * 1.06**25 / (1.06**25 - 1)
        for crf in (model.CRF_wind, model.CRF_pv, model.CRF_battery):
            self.assertAlmostEqual(crf, expected, places=14)
        out = dict(zip(ANNUAL_HPP_COST_NAMES, model.compute(100, 10, 200, 20, 300, 30)))
        self.assertEqual(out["CAPEX_hpp"], 600)
        self.assertAlmostEqual(out["annualized_CAPEX_hpp"], (600 + 300/1.06**15) * expected)
        self.assertAlmostEqual(out["annualized_cost_hpp"], (600 + 300/1.06**15) * expected + 60)
        self.assertAlmostEqual(out["annualized_cost_hpp"], sum(out['annualized_cost_'+k] for k in ('wind','pv','battery')))
        zero = hpp_cost_annualized(0, 0, 0, 25)
        self.assertEqual(zero.CRF_wind, 1 / 25)
        self.assertAlmostEqual(zero.compute(100, 0, 0, 0, 0, 0)[0], 4)

    def test_shared_annualization_included_once(self):
        model = hpp_cost_annualized(.06, .06, .06, 25)
        crf = .06 / (1 - 1.06**-25)
        out = dict(zip(ANNUAL_HPP_COST_NAMES, model.compute(100, 10, 200, 20, 300, 30, 400, 0)))
        self.assertAlmostEqual(out["annualized_cost_shared"], 400 * crf)
        self.assertEqual(out["CAPEX_hpp"], 1000)
        self.assertEqual(out["OPEX_hpp"], 60)
        self.assertAlmostEqual(out["annualized_cost_hpp"], (1000+300/1.06**15) * crf + 60)

    def test_one_full_replacement_for_40_mw_846_mwh_battery(self):
        native = battery_cost(**parameters(BATTERY_KEYS), life_y=1, battery_price_reduction_per_year=0)
        initial, opex = native.compute(846.16, 40, np.ones(8760))
        self.assertEqual(initial, 56391920)
        self.assertEqual(opex, 0)
        annual = hpp_cost_annualized(.06, .06, .06, 25, 15, 1.)
        out = dict(zip(ANNUAL_HPP_COST_NAMES, annual.compute(100, 0, 200, 0, initial, opex, 300, 0)))
        discounted = initial/1.06**15
        crf = .06/(1-1.06**-25)
        self.assertEqual(out["battery_replacement_cost"], initial)
        self.assertAlmostEqual(out["discounted_battery_replacement_cost"], discounted)
        self.assertAlmostEqual(out["annualized_CAPEX_battery"], crf*(initial+discounted))
        self.assertEqual(out["annualized_CAPEX_battery"], out["annualized_cost_battery"])
        self.assertEqual(out["CAPEX_hpp"], initial+600)
        np.testing.assert_allclose(out["annualized_cost_hpp"]-crf*(initial+600), crf*discounted, rtol=1e-12)

    def test_mandatory_replacement_validation_zero_rate_and_zero_battery(self):
        for year, fraction in ((0,1), (25,1), (30,1), (15.5,1), (np.nan,1),
                               (15,0), (15,-1), (15,np.nan)):
            with self.assertRaises(ValueError):
                hpp_cost_annualized(.06,.06,.06,25,year,fraction)
        zero = hpp_cost_annualized(0,0,0,25)
        out = dict(zip(ANNUAL_HPP_COST_NAMES, zero.compute(0,0,0,0,100,0)))
        self.assertEqual(out["discounted_battery_replacement_cost"], 100)
        self.assertEqual(out["CAPEX_hpp"], 100)
        self.assertEqual(out["annualized_cost_battery"], 8)
        out = dict(zip(ANNUAL_HPP_COST_NAMES, zero.compute(0,0,0,0,0,0)))
        self.assertEqual(out["battery_replacement_cost"], 0)
        self.assertEqual(out["annualized_cost_battery"], 0)

    def test_replacement_configuration_is_forwarded(self):
        annual = hpp_cost_annualized(.06,.06,.06,25,battery_replacement_year=10,
                                     battery_replacement_cost_fraction=.5)
        out = dict(zip(ANNUAL_HPP_COST_NAMES, annual.compute(0,0,0,0,100,0)))
        self.assertEqual(out["battery_replacement_cost"], 50)
        self.assertAlmostEqual(out["discounted_battery_replacement_cost"], 50/1.06**10)

    def test_invalid_economic_inputs(self):
        for rate, life in ((-.1, 25), (np.nan, 25), (.06, 0), (.06, np.inf)):
            with self.assertRaises(ValueError):
                hpp_cost_annualized(rate, .06, .06, life)

    def test_battery_healthy_soh_has_one_initial_investment(self):
        expected = PARAMETERS['battery_energy_cost'] * 200 + 25 * sum(
            PARAMETERS[k] for k in BATTERY_KEYS[1:4])
        for years, reduction in ((1, 0), (25, 0), (25, .1)):
            soh = np.ones(8760 * years)
            events = np.flatnonzero((soh > .99) & (np.append(1, np.diff(soh)) > 0))
            np.testing.assert_array_equal(events, [0])
            model = battery_cost(**parameters(BATTERY_KEYS), life_y=years,
                                 battery_price_reduction_per_year=reduction)
            capex, opex = model.compute(200, 25, soh)
            self.assertEqual(capex, expected)
            self.assertEqual(opex, 200 * PARAMETERS['battery_energy_onm_cost'])



if __name__ == "__main__":
    unittest.main()
