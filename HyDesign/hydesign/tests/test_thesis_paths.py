"""Output routing and relocated-result loading, without EMS or optimization."""
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import time
import unittest
from unittest.mock import patch
from uuid import uuid4

from hydesign import thesis_paths as paths


class ThesisPathsTests(unittest.TestCase):
    def setUp(self):
        self.parent=paths.CODE_ROOT.parent/'results'/'logs'
        self.directory=self.parent/('path_test_'+uuid4().hex)
        self.directory.mkdir(parents=True)
        self.addCleanup(self.cleanup)
        self.environment=patch.dict(os.environ,{'HYDESIGN_RESULTS_DIR':str(self.directory)})
        self.environment.start(); self.addCleanup(self.environment.stop)

    def cleanup(self):
        assert self.directory.resolve().parent==self.parent.resolve()
        assert self.directory.name.startswith('path_test_')
        shutil.rmtree(self.directory)

    def test_default_and_hpc_root_independent_of_cwd(self):
        with patch.dict(os.environ,{},clear=True):
            self.assertEqual(paths.results_root(),paths.CODE_ROOT.parent/'results')
        self.assertEqual(paths.output_directory('optimization/hpp_sizing_runs'),
                         self.directory/'optimization/hpp_sizing_runs')
        self.assertEqual(paths.output_directory('./hpp_sizing_runs'),
                         self.directory/'optimization/hpp_sizing_runs')
        self.assertEqual(paths.output_directory(paths.CODE_ROOT/'hpp_sizing_runs'),
                         self.directory/'optimization/hpp_sizing_runs')
        outside=self.directory.parent/'explicit_scratch'
        self.assertEqual(paths.output_directory(outside),outside)

    def test_windows_saved_paths_and_moved_folder_layouts(self):
        old=r'C:\old\MSc Modelling\HyDesign\hpp_sizing_runs\joint\run1\result.json'
        new=self.directory/'optimization/hpp_sizing_runs/joint/run1/result.json'
        new.parent.mkdir(parents=True); new.write_text('{}')
        self.assertEqual(paths.resolve_result_path(old),new)
        direct=self.directory/'hpp_sizing_runs/joint/run2/result.json'
        direct.parent.mkdir(parents=True); direct.write_text('{}')
        self.assertEqual(paths.resolve_result_path(old.replace('run1','run2')),direct)

    def test_metadata_rebased_relative_to_loaded_batch(self):
        batch=self.directory/'sensitivity/custom_batch'
        run=batch/'scenario_01/run1'; run.mkdir(parents=True)
        history=run/'evaluations.csv'; history.write_text('status\nFEASIBLE\n')
        old=r'C:\old\HyDesign\hpp_sizing_runs\custom_batch\scenario_01\run1\evaluations.csv'
        self.assertEqual(paths.resolve_result_path(old,batch),history)
        archive=run/'evaluations/a.npz'; archive.parent.mkdir(); archive.write_bytes(b'test')
        self.assertEqual(paths.resolve_result_path(old.replace('evaluations.csv','evaluations/a.npz'),run),archive)

    def test_native_configuration_only_output_path_changes(self):
        from hydesign import simple_datacenter_sizing_utils as runner
        config=runner.read_configuration(paths.CODE_ROOT/'hydesign/examples/thesis_simple_datacenter/simple_datacenter.yml')
        before=deepcopy(config)
        result=runner.prepare_configuration(paths.CODE_ROOT/'hydesign/examples/thesis_simple_datacenter/simple_datacenter.yml',config)
        self.assertEqual(config,before)
        self.assertTrue(Path(result['hpp_sizing_output_dir']).is_relative_to(self.directory))
        for key in ('variables','reliability_target','n_procs','n_doe','ems_time_limit_seconds','project_discount_rate'):
            self.assertEqual(result[key],config[key])

    def test_joint_loader_rebases_saved_summary_without_optimization(self):
        from hydesign import sizing_native_joint_hpp_dc_sizing as runner
        batch=self.directory/'optimization/hpp_sizing_runs/joint/batch'
        run=batch/'scenario/run'; run.mkdir(parents=True)
        (run/'evaluations.csv').write_text('status\nFEASIBLE\n')
        (run/'result.json').write_text(json.dumps({'best':None,'final_status':'NO_FEASIBLE','run_directory':'old'}))
        old='C:/old/HyDesign/hpp_sizing_runs/joint/batch/scenario/run'
        (batch/'summary.csv').write_text('run_directory,evaluations_csv\n'+old+','+old+'/evaluations.csv\n')
        with patch.object(runner,'run_native_joint_hpp_dc_sizing',side_effect=AssertionError('No optimizer on load')):
            table=runner.load_joint_revenue_scenarios(batch)
            self.assertEqual(Path(table.run_directory.iloc[0]),run)
            loaded,_=runner.load_joint_hpp_dc_sizing(old)
            self.assertEqual(Path(loaded['run_directory']),run)
        self.assertEqual(json.loads((run/'result.json').read_text())['run_directory'],'old')

    def test_real_runner_saving_with_solver_phases_stubbed(self):
        from hydesign import sizing_native_joint_hpp_dc_sizing as runner
        cfg=paths.CODE_ROOT/'hydesign/examples/thesis_simple_datacenter/simple_datacenter.yml'
        with patch.object(runner,'_run_phase',return_value=dict(
                termination_reason='TEST_NO_SOLVE',started_at=time.time())):
            result=runner.run_native_joint_hpp_dc_sizing(cfg)
        directory=Path(result['run_directory'])
        self.assertTrue(any(parent.samefile(self.directory) for parent in directory.parents if parent.exists()))
        self.assertTrue((directory/'result.json').is_file())
        saved=json.loads((directory/'configuration.json').read_text())
        self.assertTrue(Path(saved['physical_inputs']['input_ts_fn']).is_relative_to(paths.CODE_ROOT))
        self.assertTrue(Path(saved['physical_inputs']['input_ts_fn']).is_file())
        self.assertEqual(saved['configuration']['reliability_target'],result['configuration']['reliability_target'])


if __name__=='__main__': unittest.main()
