"""Frozen historical calibration and bound-independent ratio search penalty."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from hydesign.assembly import hpp_assembly_simple_datacenter_joint_hpp_dc_sizing as a
from hydesign import sizing_native_joint_hpp_dc_sizing as r
from hydesign.tests import test_native_joint_hpp_dc_sizing as fixtures


class LinearPenaltyTests(unittest.TestCase):
    def setUp(self):
        self.cfg=r.prepare_configuration(fixtures.CONFIG,dict(
            joint_penalty_mode='linear',joint_sizing_objective=a.RATIO_OBJECTIVE,
            datacenter_firm_revenue_per_mwh_it=800,reliability_target=.999))
        self.bounds=a.economic_bounds(self.cfg,self.cfg['variables'])
        self.e=dict(Revenue_dc=10e6,annualized_cost_hpp=2e6,annualized_cost_dc=3e6,
            net_annual_value_system=5e6,NPV_system=20e6,CAPEX_PV_system=100e6,
            NPV_over_PV_CAPEX_system=.2)

    def test_linear_and_zero_for_feasible_integer_hour_boundary(self):
        k=a.LINEAR_PENALTY_COEFFICIENT
        for lolh in (0,7,8,9,10,12,15,20,8760):
            s=a.objective_values(self.e,lolh,.999,self.bounds)
            self.assertEqual(s['max_failed_hours'],8)
            self.assertAlmostEqual(s['reliability_penalty'],k*max(0,lolh-8),places=14)
            self.assertEqual(s['unpenalized_objective'],.2)
            self.assertAlmostEqual(s['penalized_objective'],.2-k*max(0,lolh-8))
            self.assertEqual(s['ego_minimization_target'],-s['penalized_objective'])
            self.assertIsNone(s['reliability_penalty_eur_per_year'])
        for target,allowed in ((.99,87),(.999,8),(1.,0)):
            s=a.objective_values(self.e,allowed,target,self.bounds)
            self.assertEqual(s['reliability_penalty'],0.)

    def test_exogenous_price_scaling_including_zero(self):
        baseline=a.objective_values(self.e,15,.999,self.bounds)['reliability_penalty']
        for rate in (0,600,800,1000):
            cfg=dict(self.cfg,datacenter_firm_revenue_per_mwh_it=rate)
            b=a.economic_bounds(cfg,cfg['variables'])
            e=dict(self.e,Revenue_dc=self.e['Revenue_dc']*rate/800)
            e['net_annual_value_system']=e['Revenue_dc']-5e6
            e['NPV_system']=self.e['NPV_system']*rate/800
            e[a.RATIO_OBJECTIVE]=self.e[a.RATIO_OBJECTIVE]*rate/800
            actual=a.objective_values(e,15,.999,b)['reliability_penalty']
            self.assertAlmostEqual(actual,baseline*rate/800,places=16)

    def test_independent_of_every_capacity_bound_and_fixed_it(self):
        original=a.objective_values(self.e,12,.999,self.bounds)['reliability_penalty']
        for name,limits in ((a.IT_NAME,[10,35]),(a.IT_NAME,[10,50]),('b_E_h [h]',[2,15]),
                ('b_E_h [h]',[2,40]),('Nwt',[5,90]),('solar_MW [MW AC]',[50,500]),('b_P [MW]',[10,160])):
            cfg=deepcopy(self.cfg); cfg['variables'][name].update(var_type='design',limits=limits)
            b=a.economic_bounds(cfg,cfg['variables'])
            self.assertEqual(a.objective_values(self.e,12,.999,b)['reliability_penalty'],original)
        for it in (15,30):
            cfg=deepcopy(self.cfg); cfg['variables'][a.IT_NAME]=dict(var_type='fixed',types='float',value=it)
            b=a.economic_bounds(cfg,cfg['variables'])
            self.assertEqual(a.objective_values(self.e,12,.999,b)['reliability_penalty'],original)
        # Obsolete rational controls and reference CAPEX do not enter linear calibration.
        cfg=dict(self.cfg,joint_penalty_gamma=0,joint_penalty_A=0,joint_penalty_lambda=0,
            joint_penalty_epsilon=0,joint_reference_pv_capex_eur=0)
        self.assertEqual(a.economic_bounds(cfg,cfg['variables'])['objective_penalty_scale'],original/4)

    def test_historical_calibration_near_boundary(self):
        # Saved run 20261129_000103Z_54b62c0f, actual frozen financial scaling.
        scale=.25*3550796126.6609573/2/2969883066.004696
        params=dict(joint_penalty_A=2.,joint_penalty_lambda=1e-9,joint_penalty_epsilon=.01)
        self.assertEqual(a.LINEAR_PENALTY_COEFFICIENT,scale*a.rational_penalty(1,params))
        for lolh in (8,9,10,12,15,20):
            old=scale*a.rational_penalty(lolh-8,params)
            new=a.objective_values(self.e,lolh,.999,self.bounds)['reliability_penalty']
            self.assertAlmostEqual(old,new,places=15)

    def test_units_invalid_scores_and_configuration(self):
        for mode in (a.ANNUAL_OBJECTIVE,a.NPV_OBJECTIVE):
            with self.assertRaisesRegex(ValueError,'units'):
                a.penalty_parameters(dict(self.cfg,joint_sizing_objective=mode))
        for k in (0,-1,np.nan,True):
            with self.assertRaises(ValueError): a.penalty_parameters(dict(self.cfg,joint_penalty_coefficient=k))
        rejected=a.invalid_objective(self.bounds,.999)
        worst=self.bounds['objective_lower_bound']-a.LINEAR_PENALTY_COEFFICIENT*8752
        self.assertLess(rejected,worst)
        self.assertNotIn('joint_penalty_A',self.cfg)

    def test_native_ego_history_final_recovery_and_physical_validation(self):
        from hydesign.Parallel_EGO import model_evaluation
        fixture=fixtures.JointTests(methodName='runTest'); fixture.setUp(); self.addCleanup(fixture.doCleanups)
        fixture.cfg.update(self.cfg)
        # Zero-storage synthetic fixture: production bounds are untouched.
        for name in ('Nwt','solar_MW [MW AC]','b_P [MW]'):
            fixture.cfg['variables'][name]['limits'][0]=0
            fixture.cfg['variables'][name]['var_type']='design'
        fixture.bounds=a.economic_bounds(fixture.cfg,fixture.cfg['variables'])
        records=[]
        for failed in (0,9):
            model,d,context=fixture.candidate(failed=failed,lifetime_finance=True)
            inputs=dict(hpp_model=lambda **kwargs:model,scaler=SimpleNamespace(inverse_transform=lambda x:x),
                list_vars=model.list_vars,design_vars=model.list_vars,fixed_vars=[],variables=model.variables,
                opt_sign=-1,op_var_index=len(model.list_out_vars)-1)
            with context: score=model_evaluation((np.array([d]),inputs)).item()
            self.assertEqual(model.candidate_status,'FEASIBLE' if failed==0 else 'BELOW_TARGET',model.candidate_error)
            self.assertEqual(score,-model.scoring['penalized_objective'])
            self.assertAlmostEqual(model.scoring['unpenalized_objective'],model.economics[a.RATIO_OBJECTIVE])
            records.append(deepcopy(model.record))
        r.write_evaluation_history(records,fixture.directory/'evaluations.csv',records[0]['started_at'])
        h=pd.read_csv(fixture.directory/'evaluations.csv')
        for key in ('joint_penalty_coefficient','effective_penalty_per_excess_hour',
                    'datacenter_firm_revenue_per_mwh_it','reliability_penalty','excess_failed_hours'):
            self.assertTrue(h[key].notna().all(),key)
        self.assertTrue(h.reliability_penalty_eur_per_year.isna().all())
        # A below-target record cannot be promoted by changing its search score.
        records[1]['score']=1e30
        best,errors,_=r.independently_validate(records,fixture.cfg,fixture.cfg['variables'],fixture.directory)
        self.assertIsNotNone(best); self.assertTrue(best['validation']['outer_feasible'])
        self.assertEqual(best['metrics']['LOLH'],0)
        with np.load(records[0]['dispatch_path']) as z: arrays={k:z[k].copy() for k in z.files}
        arrays['served_facility_mw'][0]+=1
        np.savez_compressed(records[0]['dispatch_path'],**arrays)
        import hashlib
        records[0]['dispatch_sha256']=hashlib.sha256(Path(records[0]['dispatch_path']).read_bytes()).hexdigest()
        best,errors,_=r.independently_validate([records[0]],fixture.cfg,fixture.cfg['variables'],fixture.directory)
        self.assertIsNone(best); self.assertTrue(errors)


if __name__=='__main__': unittest.main()
