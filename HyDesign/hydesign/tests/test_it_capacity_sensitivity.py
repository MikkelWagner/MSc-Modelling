"""Fixed-IT batch and delivered-LCOE reporting; no long optimization runs."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from hydesign import Parallel_EGO as ego
from hydesign import sizing_native_joint_hpp_dc_sizing as runner
from hydesign.assembly import hpp_assembly_simple_datacenter_joint_hpp_dc_sizing as adapter
from hydesign.finance.finance_simple_datacenter import (
    FINANCE_PARAMETERS, INPUT_NAMES, OUTPUT_NAMES, delivered_hpp_lcoe, finance_simple_datacenter)
from hydesign.tests import test_native_joint_hpp_dc_sizing as fixtures

CONFIG=fixtures.CONFIG


class ITCapacityTests(unittest.TestCase):
    def setUp(self):
        self.fixture=fixtures.JointTests(methodName='runTest')
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.directory=self.fixture.directory
        self.cfg=deepcopy(self.fixture.cfg)
        self.cfg.update(joint_sizing_objective='NPV_over_PV_CAPEX_system',
            hpp_sizing_output_dir=str(self.directory),n_seed=0)
        self.cfg['variables'][adapter.IT_NAME]=dict(var_type='design',types='float',limits=[10,35],value=20)

    def validated_result(self,cfg,directory):
        directory.mkdir(parents=True,exist_ok=True)
        self.fixture.cfg=deepcopy(cfg)
        self.fixture.bounds=adapter.economic_bounds(cfg,cfg['variables'])
        it=cfg['variables'][adapter.IT_NAME]['value']
        model,d,context=self.fixture.candidate(load=it*cfg['pue'],lifetime_finance=True)
        model.baseline_log_dir=directory
        calls={}
        model.prob=SimpleNamespace(set_val=lambda name,value:calls.update({name:value}))
        with context: model.evaluate(*d)
        self.assertEqual(model.candidate_status,'FEASIBLE',model.candidate_error)
        self.assertAlmostEqual(calls['facility_load_mw'],it*cfg['pue'])
        records=runner.read_saved_evaluations(directory)[0]
        best,errors,_=runner.independently_validate(records,cfg,cfg['variables'],directory)
        self.assertFalse(errors); self.assertIsNotNone(best)
        runner.write_evaluation_history(records,directory/'evaluations.csv',records[0]['started_at'])
        result=dict(configuration=deepcopy(cfg),best=best,final_status='VALIDATED_FEASIBLE_INCUMBENT',
            evaluated_designs=1,feasible_evaluations=1,optimization_seconds=12.,total_seconds=15.,
            termination_reason='NATIVE_COMPLETED',run_directory=str(directory),
            ego_module='hydesign.Parallel_EGO')
        adapter.write_json_atomic(directory/'result.json',result)
        return result

    def test_native_fixed_it_expansion_and_five_variable_joint_unchanged(self):
        initial=deepcopy(self.cfg)
        self.assertEqual(len(ego.get_design_vars(self.cfg['variables'])[0]),5)
        for it in (15,20,25,30):
            cfg=deepcopy(self.cfg)
            cfg['variables'][adapter.IT_NAME]=dict(var_type='fixed',types='float',value=it)
            cfg=runner.prepare_configuration(CONFIG,cfg)
            design,fixed=ego.get_design_vars(cfg['variables'])
            self.assertEqual(len(design),4)
            self.assertNotIn(adapter.IT_NAME,design)
            x=np.array([[20,180,25,8],[30,200,40,10]],dtype=float)
            expanded=ego.expand_x_for_model_eval(x,dict(list_vars=adapter.VARIABLE_NAMES,
                variables=cfg['variables'],design_vars=design,fixed_vars=fixed))
            np.testing.assert_array_equal(expanded[:,-1],[it,it])
            self.assertEqual(cfg['joint_sizing_objective'],'NPV_over_PV_CAPEX_system')
        self.assertEqual(self.cfg,initial)

    def test_batch_fixed_inputs_metadata_reporting_reload_and_missing_summary(self):
        seen=[]
        original=deepcopy(self.cfg)
        def run(path,cfg):
            seen.append(deepcopy(cfg))
            return self.validated_result(cfg,Path(cfg['hpp_sizing_output_dir'])/'run_test')
        with patch.object(runner,'run_native_joint_hpp_dc_sizing',side_effect=run):
            batch,summary=runner.run_joint_it_scenarios(CONFIG,self.cfg,[15,20],{'seed 0':.179557})
        self.assertEqual(self.cfg,original)
        self.assertTrue(summary.validation_status.eq('VALIDATED_FEASIBLE').all())
        self.assertEqual(summary.requested_it_capacity_mw.to_list(),[15,20])
        for cfg,row in zip(seen,summary.to_dict('records')):
            self.assertEqual(len(ego.get_design_vars(cfg['variables'])[0]),4)
            run_dir=Path(row['run_directory'])
            hist=pd.read_csv(run_dir/'evaluations.csv')
            np.testing.assert_allclose(hist.it_capacity_mw,row['requested_it_capacity_mw'])
            result=json.loads((run_dir/'result.json').read_text())
            self.assertEqual(result['it_sensitivity']['requested_it_capacity_mw'],row['requested_it_capacity_mw'])
            self.assertIn('LCOE_delivered_EUR_per_MWh',result['best']['electricity_cost_reporting'])
            self.assertAlmostEqual(row['facility_load_mw'],row['requested_it_capacity_mw']*1.15)
            self.assertAlmostEqual(row['CAPEX_hpp_MEUR']+row['CAPEX_dc_MEUR'],row['CAPEX_system_MEUR'])
        first,second=deepcopy(seen)
        for c in (first,second):
            c.pop('hpp_sizing_output_dir'); c['variables'].pop(adapter.IT_NAME)
        self.assertEqual(first,second)
        before=(batch/'summary.csv').read_bytes()
        with patch.object(runner,'run_native_joint_hpp_dc_sizing',side_effect=AssertionError('No EGO on reload')):
            loaded=runner.load_joint_it_scenarios(batch,save_figures=True,historical_references={})
        self.assertEqual(before,(batch/'summary.csv').read_bytes())
        np.testing.assert_allclose(loaded.LCOE_delivered_EUR_per_MWh,summary.LCOE_delivered_EUR_per_MWh)
        report=Path(loaded.attrs['figure_directory'])
        for name in ('it_financial_sensitivity','it_capacity_sensitivity','it_lcoe_sensitivity','it_convergence'):
            self.assertTrue((report/(name+'.pdf')).exists())
        # Regenerate from per-run results even if a summary is absent.
        (batch/'summary.csv').rename(batch/'original_summary.csv')
        rebuilt=runner.load_joint_it_scenarios(batch)
        np.testing.assert_allclose(rebuilt.NPV_over_PV_CAPEX_system,summary.NPV_over_PV_CAPEX_system)

    def test_error_continues_and_no_feasible_is_not_a_best_design(self):
        calls=[]
        def run(path,cfg):
            it=cfg['variables'][adapter.IT_NAME]['value']; calls.append(it)
            if it==15: raise RuntimeError('synthetic solver failure')
            directory=Path(cfg['hpp_sizing_output_dir'])/'run_test'; directory.mkdir(parents=True)
            result=dict(configuration=cfg,best=None,final_status='NO_FEASIBLE_DESIGN',
                run_directory=str(directory),evaluated_designs=2,feasible_evaluations=0)
            adapter.write_json_atomic(directory/'result.json',result)
            return result
        with patch.object(runner,'run_native_joint_hpp_dc_sizing',side_effect=run):
            batch,summary=runner.run_joint_it_scenarios(CONFIG,self.cfg,[15,20])
        self.assertEqual(calls,[15,20])
        self.assertEqual(summary.status.to_list(),['ERROR','NO_FEASIBLE_DESIGN'])
        self.assertTrue(summary.LCOE_delivered_EUR_per_MWh.isna().all())
        self.assertTrue(summary.NPV_over_PV_CAPEX_system.isna().all())
        reloaded=runner.load_joint_it_scenarios(batch)
        self.assertTrue(reloaded.wind_MW.isna().all())

    def test_notebook_reference_and_configurable_joint_sizing(self):
        notebook=json.loads((runner.ROOT/'docs/notebooks/simple_datacenter_joint_hpp_dc_financial_sizing.ipynb').read_text(encoding='utf8'))
        ns={}
        exec(''.join(notebook['cells'][1]['source']),ns)
        v = deepcopy(ns['config']['variables'])
        self.assertEqual(len(ego.get_design_vars(v)[0]), 0)
        self.assertAlmostEqual(v[adapter.IT_NAME]['value'], 16/1.15)
        self.assertEqual(v['b_E_h [h]']['limits'], [1, 20])
        for key in (adapter.IT_NAME, 'Nwt', 'solar_MW [MW AC]', 'b_P [MW]', 'b_E_h [h]'):
            v[key]['var_type'] = 'design'
        self.assertEqual(len(ego.get_design_vars(v)[0]), 5)
        self.assertEqual(ns['it_sensitivity_overrides']['ems_time_limit_seconds'], 60)
        self.assertEqual(ns['it_capacity_scenarios_mw'],[15,20,25,30])
        self.assertEqual(ns['it_sensitivity_overrides']['hpp_sizing_time_limit_seconds'],1800)
        self.assertEqual(ns['it_sensitivity_overrides']['n_seed'],0)
        self.assertEqual(ns['config']['joint_penalty_mode'],'linear')
        self.assertNotIn('joint_penalty_coefficient',ns['it_sensitivity_overrides'])
        for cell in notebook['cells']:
            if cell['cell_type']=='code': compile(''.join(cell['source']),'<notebook>','exec')


class DeliveredLCOETests(unittest.TestCase):
    def finance(self,dc_scale=1.):
        cfg=runner.prepare_configuration(CONFIG)
        cfg.update(hpp_economic_lifetime_years=2,wind_life_y=2,solar_life_y=2,
            shared_life_y=2,battery_life_y=1,battery_replacement_year=1,
            battery_replacement_cost_fraction=.5,datacenter_facility_lifetime_years=2,
            datacenter_it_lifetime_years=1,project_discount_rate=.1,
            inflation_yr=[0,2],inflation=[0.,0.],ref_yr_inflation=0,
            residual_value_fraction=.1,phasing_yr=[0],phasing_CAPEX=[1.])
        inputs=dict.fromkeys(INPUT_NAMES,0.)
        inputs.update(CAPEX_w=600.,CAPEX_b=400.,OPEX_w=10.,
            CAPEX_dc_facility=9000.*dc_scale,CAPEX_dc_it=10000.*dc_scale,OPEX_dc=2000.*dc_scale)
        assumptions={k:cfg[k] for k in FINANCE_PARAMETERS}
        outputs=dict(zip(OUTPUT_NAMES,finance_simple_datacenter(**assumptions).compute(**inputs)))
        return dict(inputs=inputs,outputs=outputs,assumptions=assumptions)

    def test_discounted_costs_replacement_residual_units_and_dc_exclusion(self):
        finance=self.finance()
        actual=delivered_hpp_lcoe(finance,100.)
        # EUR: initial HPP 1000; one battery replacement 200; OPEX 10/year;
        # HPP residual 100 in year 2. MWh: delivered 100 at years 1 and 2.
        numerator=1000.+210./1.1+(10.-100.)/1.1**2
        denominator=100./1.1+100./1.1**2
        self.assertAlmostEqual(actual['HPP_lifetime_cost_PV_EUR'],numerator)
        self.assertAlmostEqual(actual['delivered_energy_PV_MWh'],denominator)
        self.assertAlmostEqual(actual['LCOE_delivered_EUR_per_MWh'],numerator/denominator)
        self.assertAlmostEqual(delivered_hpp_lcoe(self.finance(10.),100.)['LCOE_delivered_EUR_per_MWh'],numerator/denominator)

    def test_storage_loss_and_curtailment_use_only_facility_delivery(self):
        # Two hourly intervals: 130 MWh renewable, 10 curtailed, charge 20;
        # discharge 16 after 80% round trip. Delivered = 100 + 16, not 130+16.
        renewable=np.array([130.,0.]); charge=np.array([20.,0.]); discharge=np.array([0.,16.])
        curtailed=np.array([10.,0.])
        delivered=renewable+discharge-charge-curtailed
        output=delivered_hpp_lcoe(self.finance(),delivered.sum())
        self.assertEqual(output['served_facility_energy_mwh'],116.)
        denominator=116./1.1+116./1.1**2
        self.assertAlmostEqual(output['delivered_energy_PV_MWh'],denominator)
        lossless=delivered_hpp_lcoe(self.finance(),120.)
        self.assertGreater(output['LCOE_delivered_EUR_per_MWh'],lossless['LCOE_delivered_EUR_per_MWh'])
        with self.assertRaises(ValueError): delivered_hpp_lcoe(self.finance(),0.)

    def test_inflation_and_phasing_reuse_saved_vectors_once(self):
        finance=self.finance()
        finance['assumptions'].update(inflation=[.02,.02],phasing_yr=[0,1],phasing_CAPEX=[.4,.6])
        finance['outputs']=dict(zip(OUTPUT_NAMES,finance_simple_datacenter(
            **finance['assumptions']).compute(**finance['inputs'])))
        actual=delivered_hpp_lcoe(finance,100.)
        numerator=400.+(600.+200.+10.)*1.02/1.1+(10.-100.)*1.02**2/1.1**2
        self.assertAlmostEqual(actual['HPP_lifetime_cost_PV_EUR'],numerator)
        self.assertAlmostEqual(actual['delivered_energy_PV_MWh'],100./1.1+100./1.1**2)


if __name__=='__main__': unittest.main()
