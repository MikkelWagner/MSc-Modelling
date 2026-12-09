"""Short real-process timeout tests; no EGO/CPLEX optimization in this suite."""
from hydesign.thesis_paths import results_path
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import unittest
from unittest.mock import patch
from uuid import uuid4

from hydesign import sizing_native_joint_hpp_dc_sizing as runner
from hydesign import process_control_graded_max_reliability as control

MODULE='hydesign.tests.test_timeout_graded_max_reliability'


def _blocked(directory):
    (Path(directory)/f'worker_{os.getpid()}.json').write_text(json.dumps(dict(pid=os.getpid())))
    time.sleep(300)


def _child(mode,gate,directory):
    directory=Path(directory)
    while not Path(gate).exists(): time.sleep(.01)
    (directory/'ready.json').write_text(json.dumps(dict(pid=os.getpid())))
    if mode=='pool':
        import multiprocessing
        child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(300)'],
            creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        (directory/'external.json').write_text(json.dumps(dict(pid=child.pid)))
        with multiprocessing.Pool(2) as pool: pool.map(_blocked,[str(directory)]*2)
    elif mode=='hang': time.sleep(300)
    elif mode=='normal':
        (directory/'completion_hpp_sizing_base.json').write_text(json.dumps(dict(status='NATIVE_COMPLETED')))


class TimeoutTests(unittest.TestCase):
    def setUp(self):
        parent=runner.results_path('optimization/hpp_sizing_runs/timeout_checks_graded_max_reliability')
        parent.mkdir(exist_ok=True)
        self.directory=(parent/uuid4().hex).resolve()
        self.directory.mkdir()
        def cleanup():
            assert self.directory.parent==parent.resolve() and len(self.directory.name)==32
            target=Path('\\\\?\\'+str(self.directory)) if os.name=='nt' else self.directory
            try: shutil.rmtree(target)
            except PermissionError: pass
        self.addCleanup(cleanup)

    def command(self,mode,gate,directory=None):
        return [sys.executable,'-B','-m',MODULE,'--child',mode,str(gate),str(directory or self.directory)]

    def run_child(self,mode,budget=1.5,**kwargs):
        gate=self.directory/'start.flag'
        return control.run_contained(self.command(mode,gate),self.directory,budget,gate,
            cleanup_seconds=3,heartbeat_seconds=.2,**kwargs)

    def test_A_normal_completion(self):
        r=self.run_child('normal',5)
        self.assertEqual(r['termination_reason'],'NORMAL_EXIT')
        self.assertEqual(r['returncode'],0)
        self.assertTrue(r['process_cleanup']['verified'])
        self.assertLess(r['optimization_seconds'],5)

    def test_B_unresponsive_optimizer(self):
        start=time.monotonic()
        r=self.run_child('hang')
        self.assertEqual(r['termination_reason'],'TIME_LIMIT')
        self.assertLess(time.monotonic()-start,3)
        self.assertTrue(r['process_cleanup']['verified'])

    def test_C_hanging_pool_and_descendant_tree(self):
        import psutil
        r=self.run_child('pool',3)
        self.assertEqual(r['termination_reason'],'TIME_LIMIT')
        self.assertTrue(r['process_cleanup']['verified'])
        paths=[self.directory/'ready.json',self.directory/'external.json']+list(self.directory.glob('worker_*.json'))
        self.assertGreaterEqual(len(paths),4)
        for path in paths:
            pid=json.loads(path.read_text())['pid']
            self.assertFalse(psutil.pid_exists(pid),f'Orphan {pid}')
        if os.name=='nt': self.assertEqual(r['process_cleanup']['active_processes_after_stop'],0)

    def test_sleep_elapsed_and_backwards_clock(self):
        with patch.object(control.time,'time',return_value=100) as wall, patch.object(control.time,'monotonic',return_value=20) as mono:
            d=control.Deadline(10)
            wall.return_value=1000  # Simulate resume: no active CPU time passed.
            self.assertEqual(d.remaining,0)
            wall.return_value=50
            mono.return_value=31  # A wall-clock correction cannot extend a run.
            self.assertEqual(d.remaining,0)

    def test_slow_telemetry_cannot_block_deadline(self):
        import threading
        release=threading.Event()
        try:
            with patch.object(control,'_telemetry',side_effect=lambda *args:release.wait(30)):
                started=time.monotonic()
                r=self.run_child('hang',.8)
                self.assertLess(time.monotonic()-started,2)
                self.assertTrue(r['process_cleanup']['verified'])
        finally: release.set()

    @unittest.skipUnless(os.name=='nt','Windows job cleanup')
    def test_cleanup_has_its_own_bound(self):
        import win32job
        original=win32job.QueryInformationJobObject
        def still_active(job,kind):
            value=original(job,kind)
            if kind==win32job.JobObjectBasicAccountingInformation: value['ActiveProcesses']=1
            return value
        gate=self.directory/'gate.flag'
        with patch.object(win32job,'QueryInformationJobObject',side_effect=still_active):
            started=time.monotonic()
            r=control.run_contained(self.command('hang',gate),self.directory,.5,gate,cleanup_seconds=.3)
        self.assertLess(time.monotonic()-started,1.6)
        self.assertFalse(r['process_cleanup']['verified'])
        self.assertTrue(r['process_cleanup']['root_stopped'])






    def test_recovery_itself_is_bounded(self):
        cfg=dict(runner.CONTROL_DEFAULTS, hpp_sizing_recovery_time_limit_seconds=.5)
        # Simulates a blocked recovery worker without changing recovery mathematics.
        actual=runner.run_contained
        def hanging(command,directory,limit,gate,**kwargs):
            return actual(self.command('hang',gate,directory),directory,limit,gate,**kwargs)
        with patch.object(runner,'run_contained',side_effect=hanging):
            outcome=runner._run_phase('recover',{},cfg,self.directory)
        self.assertEqual(outcome['termination_reason'],'TIME_LIMIT')
        self.assertTrue(outcome['process_cleanup']['verified'])

    def test_reporting_itself_is_bounded(self):
        cfg=dict(runner.CONTROL_DEFAULTS, hpp_sizing_reporting_time_limit_seconds=.5)
        actual=runner.run_contained
        def hanging(command,directory,limit,gate,**kwargs):
            return actual(self.command('hang',gate,directory),directory,limit,gate,**kwargs)
        with patch.object(runner,'run_contained',side_effect=hanging):
            outcome=runner._run_phase('report',{},cfg,self.directory)
        self.assertEqual(outcome['termination_reason'],'TIME_LIMIT')
        self.assertTrue(outcome['process_cleanup']['verified'])





if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--child': _child(*sys.argv[2:])
    else: unittest.main()
