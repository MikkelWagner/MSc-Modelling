"""Cheap deterministic EI tests; no HPP evaluation or CPLEX optimization."""
import ast
import contextlib
from copy import deepcopy
import hashlib
import inspect
import io
from pathlib import Path
import tempfile
import textwrap
import unittest
from unittest.mock import patch

import numpy as np

from hydesign import Parallel_EGO as native
from hydesign import Parallel_EGO_ei as alternative


NATIVE_SHA256 = '236de723c7086028d70837d9208af9e0ad9fd0267eddea07bc97ecba66295e30'


class ToyModel:
    """Smooth maximized score; its optimum is deliberately reliability-infeasible.

    J = financial_value - reliability_penalty. The runner/EMS is not used here.
    """
    def __init__(self, **kwargs):
        self.list_vars = list(kwargs['variables'])
        self.list_out_vars = ['toy_penalized_objective']
        self.input_ts_fn = None
        self.altitude = 0.

    def evaluate(self, x, k=2):
        financial_value = x*x - .07*(k-2)**2 + (.01 if x > .8 else 0.)
        reliability_penalty = .01 if x > .8 else 0.
        return np.array([financial_value-reliability_penalty])

    def print_design(self, *args):
        pass


def toy_inputs(directory, mixed=False):
    variables = {'x': dict(var_type='design', types='float', limits=[0.,1.], value=.5)}
    if mixed:
        variables['k'] = dict(var_type='design', types='int', limits=[0,4], value=2)
    return dict(variables=variables, hpp_model=ToyModel, opt_var='toy_penalized_objective',
        num_batteries=1, n_procs=1, n_doe=8, n_clusters=1, npred=100, n_seed=7,
        max_iter=3, min_conv_iter=100, tol=1e-6, name='toy',
        longitude=0., latitude=0., altitude=0., work_dir=str(directory),
        final_design_fn=str(Path(directory)/'toy.csv'))


class RecordingEvaluator(native.ParallelEvaluator):
    """Test-only serial execution of unchanged native workers, with snapshots.

    Avoid process timing in parity tests; production still uses the native pool.
    """
    instances = []

    def __init__(self, n_procs=1):
        super().__init__(n_procs)
        self.batches = []
        self.references = []
        self.__class__.instances.append(self)

    def run_ydoe(self, fun, x, **kwargs):
        y = np.array([fun((x[[i],:],kwargs)) for i in range(len(x))]).reshape(-1,1)
        self.batches.append((x.copy(),y.copy()))
        return y

    def run_both(self, fun, i, **kwargs):
        self.references.append(kwargs['yopt'].copy())
        return [fun(((n+i*self.n_procs)*100+kwargs['n_seed'],kwargs))
                for n in range(self.n_procs)]


class EITests(unittest.TestCase):
    def execute(self, module, enabled=None, mixed=False, controlled_uncertainty=False):
        RecordingEvaluator.instances.clear()
        from hydesign.thesis_paths import results_path
        root=results_path("logs/ei_tests")
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='hydesign_ei_',dir=root) as directory:
            assert Path(directory).resolve().parent==root
            inputs = toy_inputs(directory,mixed=mixed)
            if enabled is not None: inputs['ego_update_ei_incumbent'] = enabled
            output = io.StringIO()
            actual_references = []
            original_ei = native.EI
            def observed_ei(sm, point, fmin=1e3):
                actual_references.append(float(fmin))
                return original_ei(sm,point,fmin=fmin)
            # A known optimum can make real EI underflow to zero everywhere,
            # triggering native clustering's empty selection. Use a controlled
            # predictor only for the reference-wiring test, not the parity test.
            from types import SimpleNamespace
            surrogate=SimpleNamespace(predict_values=lambda x: -x[:,[0]]**2,
                predict_variances=lambda x: np.full((len(x),1),.01))
            training=(patch.object(module,'get_sm',return_value=surrogate)
                      if controlled_uncertainty else contextlib.nullcontext())
            with training, patch.object(module,'ParallelEvaluator',RecordingEvaluator), \
                    patch.object(native,'EI',side_effect=observed_ei), \
                    contextlib.redirect_stdout(output):
                driver = module.EfficientGlobalOptimizationDriver(**deepcopy(inputs))
                driver.run()
            evaluator = RecordingEvaluator.instances[-1]
            self.assertEqual(len(evaluator.references),3)
            self.assertEqual(actual_references,[float(x[0,0]) for x in evaluator.references])
            return driver,evaluator,output.getvalue()

    def test_native_file_and_copied_loop_diff(self):
        self.assertEqual(hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),NATIVE_SHA256)
        original = ast.parse(textwrap.dedent(inspect.getsource(native.EfficientGlobalOptimizationDriver.run)))
        copied = ast.parse(textwrap.dedent(inspect.getsource(alternative.EfficientGlobalOptimizationDriver.run)))
        loop = next(n for n in copied.body[0].body if isinstance(n,ast.While))
        index = next(i for i,n in enumerate(loop.body) if isinstance(n,ast.If)
            and ast.unparse(n.test)=='self.ego_update_ei_incumbent')
        self.assertEqual(ast.unparse(loop.body[index].body[0]),"kwargs['yopt'] = yopt.copy()")
        self.assertIn('EI reference (minimize)',ast.unparse(loop.body[index+1]))
        del loop.body[index:index+2]  # Only the flag-controlled update and print differ.
        self.assertEqual(ast.dump(copied),ast.dump(original))
        for name in ('get_sm','surrogate_evaluation','get_sampling','get_mixint_context',
                     'get_candiate_points','ParallelEvaluator','model_evaluation',
                     'perturbe_around_point','extreme_around_point','cast_to_mixint','drop_duplicates'):
            self.assertIs(getattr(alternative,name),getattr(native,name))

    def test_original_and_disabled_copy_parity(self):
        original,a,_ = self.execute(native,mixed=True)
        copied,b,_ = self.execute(alternative,False,mixed=True)
        np.testing.assert_array_equal(original.xdoe,copied.xdoe)
        self.assertEqual(len(a.batches),len(b.batches))
        for (xa,ya),(xb,yb) in zip(a.batches,b.batches):
            np.testing.assert_allclose(xa,xb,rtol=0,atol=1e-12)
            np.testing.assert_allclose(ya,yb,rtol=0,atol=1e-12)
        np.testing.assert_allclose(original.recorder['yopt'],copied.recorder['yopt'],rtol=0,atol=1e-12)
        np.testing.assert_allclose(original.result[['x','k','toy_penalized_objective']].to_numpy(dtype=float),
                                   copied.result[['x','k','toy_penalized_objective']].to_numpy(dtype=float),rtol=0,atol=1e-12)
        for ref in b.references: np.testing.assert_array_equal(ref,b.references[0])

    def test_updated_reference_batch_timing_sign_and_infeasible_incumbent(self):
        baseline,b,_ = self.execute(native,controlled_uncertainty=True)
        updated,u,log = self.execute(alternative,True,controlled_uncertainty=True)
        np.testing.assert_array_equal(baseline.xdoe,updated.xdoe)
        # First acquisition and first adaptive batch occur before any changed reference.
        for i in (0,1):
            np.testing.assert_allclose(b.batches[i][0],u.batches[i][0],rtol=0,atol=1e-12)
        x,y = u.batches[0]
        for i,ref in enumerate(u.references):
            self.assertEqual(ref.shape,(1,1))
            self.assertAlmostEqual(float(ref[0,0]),float(y.min()),places=12)
            x,y = native.concat_to_existing(x,y,*u.batches[i+1])
            x,y = native.drop_duplicates(x,y)
        self.assertLess(u.references[1][0,0],u.references[0][0,0])
        self.assertEqual(u.references[2][0,0],u.references[1][0,0])
        self.assertAlmostEqual(u.references[1][0,0],-1.)
        # x=1 has raw finance 1.01, penalty .01, J=1, and is infeasible (x>.8).
        # The reference is -J, neither -raw finance nor the best feasible value.
        feasible = x[:,0] <= .8
        self.assertTrue(feasible.any())
        self.assertLess(u.references[-1][0,0],y[feasible].min())
        self.assertEqual(log.count('EI reference (minimize)'),3)
        self.assertNotIn('ego_update_ei_incumbent',updated.kwargs)

    def test_enabled_with_real_native_surrogate(self):
        _,evaluator,_ = self.execute(alternative,True,mixed=True)
        x,y=evaluator.batches[0]
        for i,reference in enumerate(evaluator.references):
            self.assertAlmostEqual(float(reference[0,0]),float(y.min()),places=12)
            x,y=native.concat_to_existing(x,y,*evaluator.batches[i+1])
            x,y=native.drop_duplicates(x,y)
        self.assertLess(evaluator.references[1][0,0],evaluator.references[0][0,0])

    def test_option_default_and_strict_boolean(self):
        from hydesign.thesis_paths import results_path
        root=results_path("logs/ei_tests")
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='hydesign_ei_',dir=root) as directory:
            assert Path(directory).resolve().parent==root
            inputs=toy_inputs(directory)
            driver=alternative.EfficientGlobalOptimizationDriver(**inputs)
            self.assertFalse(driver.ego_update_ei_incumbent)
            for invalid in ('False',0,1,None):
                with self.assertRaises(ValueError):
                    alternative.EfficientGlobalOptimizationDriver(ego_update_ei_incumbent=invalid,**inputs)


def parallel_smoke():
    """Opt-in one-iteration toy run with the real native Windows process pools."""
    from hydesign.thesis_paths import results_path
    root=results_path("logs/ei_tests")
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='hydesign_ei_',dir=root) as directory:
        assert Path(directory).resolve().parent==root
        inputs=toy_inputs(directory)
        inputs.update(n_procs=2,max_iter=1)
        driver=alternative.EfficientGlobalOptimizationDriver(ego_update_ei_incumbent=True,**inputs)
        driver.run()
        assert np.isfinite(driver.recorder['yopt']).all()
        assert Path(inputs['final_design_fn']).is_file()
        assert driver.result['x'].iloc[0]==1.
        print('PASS: native multiprocessing, updated EI and saved toy result.')


if __name__=='__main__':
    import sys
    if '--parallel-smoke' in sys.argv: parallel_smoke()
    else: unittest.main()
