"""Opt-in before/after cleanup capture; ordinary tests do not run annual dispatch.

python -m hydesign.tests.test_code_cleanup_regression --capture DIRECTORY
The directory must be new. Artifacts include LP fingerprints, annual dispatch,
economics, effective inputs and independent saved-dispatch recovery.
"""
import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from docplex.mp.model import Model

from hydesign.ems import ems_simple_datacenter_max_reliability as ems
from hydesign import sizing_native_joint_hpp_dc_sizing as runner
from hydesign.assembly import hpp_assembly_simple_datacenter_joint_hpp_dc_sizing as adapter


def formulation_fingerprints():
    fingerprints = []
    for generation, power, energy in (([0, 0, 0], 0, 0), ([3, 0, .2], 2, 4)):
        with Model(name='cleanup_regression') as model:
            variables = ems.ems_cplex_constraints_simple_datacenter_max_reliability(
                model, generation, np.zeros(len(generation)), power, energy,
                .9, np.sqrt(.86), .5, 1, 1.15)
            calibration = ems.calibrate_penalties(generation, power, np.sqrt(.86))
            with patch.object(model, 'solve', side_effect=RuntimeError('capture_only')):
                try:
                    ems.solve_cplex_simple_datacenter_max_reliability(model, variables, calibration)
                except RuntimeError as exc:
                    if str(exc) != 'capture_only':
                        raise
            lp = model.export_as_lp_string()
            fingerprints.append(dict(sha256=hashlib.sha256(lp.encode()).hexdigest(),
                variables=model.number_of_variables, constraints=model.number_of_constraints,
                calibration=calibration, parameters=model.parameters.export_prm_to_string()))
    return fingerprints


def capture(directory):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    config_path = runner.ROOT / 'hydesign/examples/thesis_simple_datacenter/simple_datacenter.yml'
    design = [35, 300, 5, 20, 7, 180, 42, 180, 1.25, 25, 8, 16 / 1.15]
    variables = {name: dict(var_type='fixed', types='int' if name == 'Nwt' else 'float', value=value)
                 for name, value in zip(adapter.VARIABLE_NAMES, design)}
    config = runner.prepare_configuration(config_path, dict(variables=variables,
        reliability_target=.9, datacenter_firm_revenue_per_mwh_it=800,
        ems_time_limit_seconds=30, ems_threads=1, ems_seed_max_reliability=0,
        hpp_sizing_output_dir=str(directory)))
    evaluation_dir = directory / 'evaluations'
    evaluation_dir.mkdir()
    model = adapter.hpp_model_simple_datacenter_joint_hpp_dc_sizing(
        **runner.physical_inputs(config_path, config, directory), variables=variables,
        baseline_log_dir=str(evaluation_dir))
    try:
        model.evaluate(*design)
        if model.final_checks is None:
            raise AssertionError(model.candidate_error)
        np.savez_compressed(directory / 'dispatch.npz', **model.hourly, soc_mwh=model.soc_mwh)
        best, errors, _ = runner.independently_validate(
            [model.record], config, variables, directory)
        if errors or best is None:
            raise AssertionError(errors)
        result = dict(configuration=config, design=design, metrics=model.metrics,
            economics=model.record['economics'], validation=model.final_checks,
            solver_status=model.solver_status, best=best,
            formulation=formulation_fingerprints())
        adapter.write_json_atomic(directory / 'capture.json', result)
        print(json.dumps(dict(directory=str(directory), metrics=model.metrics,
            solver_status=model.solver_status['termination'], validation=model.final_checks)))
    finally:
        model.prob.cleanup()


class CleanupFormulationTests(unittest.TestCase):
    def test_formulation_capture_does_not_solve(self):
        snapshots = formulation_fingerprints()
        self.assertEqual(len(snapshots), 2)
        self.assertTrue(all(x['constraints'] == 14 for x in snapshots))

    def test_hourly_metrics_are_not_energy_reliability(self):
        from hydesign.metrics_simple_datacenter import firm_load_metrics
        metrics = firm_load_metrics([0, .1, 11, .0005])
        self.assertEqual(metrics['LOLH'], 2)
        self.assertEqual(metrics['firm_reliability'], .5)
        self.assertAlmostEqual(metrics['EENS'], 11.1005)
        self.assertEqual(firm_load_metrics([.001])['LOLH'], 0)
        self.assertEqual(firm_load_metrics([1, 1, 0, 1, 1, 1, 0])['longest_shortage_hours'], 3)

    def test_actual_balanced_simultaneous_operation_is_rejected(self):
        from hydesign.metrics_simple_datacenter import validate_dispatch
        from hydesign.tests.simple_datacenter_fixtures import physical_result
        case = physical_result()
        h = case.hourly
        h['wind_mw'] = np.full(8760, 20.)
        h['renewable_available_mw'] = h['wind_mw'].copy()
        h['charge_mw'] = np.ones(8760)
        h['discharge_mw'] = np.full(8760, .86)
        h['curtailment_mw'] = np.full(8760, 3.86)
        with self.assertRaisesRegex(ValueError, 'Simultaneous'):
            validate_dispatch(h, np.full(8761, 100.), case.solver_status,
                              25, 200, .9, np.sqrt(.86), .5, 1.15)

    def test_openmdao_interface_uses_primary_solver(self):
        interface = ems.ems_simple_datacenter_max_reliability(N_time=2)
        with patch.object(ems, 'ems_cplex_simple_datacenter_max_reliability',
                          wraps=ems.ems_cplex_simple_datacenter_max_reliability) as solve:
            result = interface.compute([2, 0], [0, 0], 0, 0, .9, np.sqrt(.86), .5, 1, 1.15)
        self.assertEqual(solve.call_count, 1)
        self.assertEqual(len(result), 9)
        self.assertTrue(interface.solver_status['physically_validated'])


def smoke_configurations(directory, modes=None):
    """Opt-in bounded production-runner smoke tests; tiny test-specific domains."""
    from copy import deepcopy
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    config_path = runner.ROOT / 'hydesign/examples/thesis_simple_datacenter/simple_datacenter.yml'
    design = [35, 300, 5, 20, 7, 180, 42, 180, 1.25, 25, 8, 16 / 1.15]
    fixed = {name: dict(var_type='fixed', types='int' if name == 'Nwt' else 'float', value=value)
             for name, value in zip(adapter.VARIABLE_NAMES, design)}
    bounds = {'Nwt': [20, 22], 'solar_MW [MW AC]': [180, 185],
              'b_P [MW]': [25, 26], 'b_E_h [h]': [8, 9], adapter.IT_NAME: [12, 14]}
    rows = []
    for mode, names in [('fixed', []), ('hpp', list(bounds)[:-1]),
                        ('dc', [adapter.IT_NAME]), ('joint', list(bounds))]:
        if modes is not None and mode not in modes:
            continue
        variables = deepcopy(fixed)
        for name in names:
            variables[name].update(var_type='design', limits=bounds[name])
        config = dict(variables=variables, reliability_target=.7, ems_time_limit_seconds=5,
            ems_threads=1, n_procs=1, n_doe=8, max_iter=1, n_clusters=1, npred=100,
            n_seed=0, min_conv_iter=100, hpp_sizing_time_limit_seconds=90,
            hpp_sizing_recovery_time_limit_seconds=30, hpp_sizing_reporting_time_limit_seconds=30,
            hpp_sizing_output_dir=str(directory / mode))
        print('SMOKE', mode, flush=True)
        result = runner.run_native_joint_hpp_dc_sizing(config_path, config)
        assert result.get('recovery_complete'), result
        assert result.get('evaluated_designs', 0) > 0, result
        assert result.get('termination_reason') != 'NATIVE_ERROR', result
        assert result.get('best') is not None, result
        assert result['best']['validation']['outer_feasible'], result
        rows.append(dict(mode=mode, run_directory=result['run_directory'],
            evaluations=result['evaluated_designs'], termination=result['termination_reason'],
            metrics=result['best']['metrics'], validation=result['best']['validation']))
        adapter.write_json_atomic(directory / 'summary.json', rows)
    print(json.dumps(rows, indent=2), flush=True)


if __name__ == '__main__':
    import sys
    if len(sys.argv) == 3 and sys.argv[1] == '--capture':
        capture(sys.argv[2])
    elif len(sys.argv) == 3 and sys.argv[1] == '--smoke-configurations':
        smoke_configurations(sys.argv[2])
    else:
        unittest.main()
