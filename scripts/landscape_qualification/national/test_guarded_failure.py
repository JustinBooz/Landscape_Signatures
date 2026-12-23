"""Generated directories/processes only; no models, observations or actual mounts."""
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from scripts.landscape_qualification.national import guarded_failure as G


class GuardFailureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.root = Path(self.tmp.name)
        self.out = self.root/'output'; self.out.mkdir()
        self.sink = G.PinnedReportDirectory(self.out)

    def tearDown(self):
        self.sink.close()
        self.tmp.cleanup()

    def assert_original_propagates(self):
        original = RuntimeError('original calculation failure')
        with self.assertRaises(RuntimeError) as caught:
            G.propagate_guard_failure(self.sink, original, 'generated-fixture')
        self.assertIs(caught.exception, original)

    def test_normal_report_written_and_original_exception_propagates(self):
        self.assert_original_propagates()
        rec = json.loads((self.out/'failure.json').read_text())
        self.assertEqual(rec['status'], 'failed_closed')
        self.assertEqual(rec['phase'], 'generated-fixture')
        self.assertEqual(list(self.out.iterdir()), [self.out/'failure.json'])

    def test_write_failure_cannot_mask_original_exception(self):
        with patch.object(G.PinnedReportDirectory, 'write_json', side_effect=OSError('injected write failure')):
            self.assert_original_propagates()
        self.assertEqual(list(self.out.iterdir()), [])

    def test_missing_output_does_not_get_recreated(self):
        self.out.rename(self.root/'detached')
        self.assert_original_propagates()
        self.assertFalse(self.out.exists())
        self.assertEqual(list((self.root/'detached').iterdir()), [])

    def test_replacement_directory_receives_no_report(self):
        self.out.rename(self.root/'original')
        self.out.mkdir()
        self.assert_original_propagates()
        self.assertEqual(list(self.out.iterdir()), [])
        self.assertEqual(list((self.root/'original').iterdir()), [])

    def test_replacement_symlink_receives_no_report(self):
        self.out.rename(self.root/'original')
        target=self.root/'replacement'; target.mkdir()
        self.out.symlink_to(target, target_is_directory=True)
        self.assert_original_propagates()
        self.assertEqual(list(target.iterdir()), [])

    def test_mount_id_change_even_with_same_device_inode_is_refused(self):
        original_identity=self.sink.expected
        replacement_identity=(*original_identity[:2],original_identity[2]+1)
        # Pinned descriptor still matches; the pathname opens the same inode
        # through an injected replacement mount identity.
        with patch.object(G, '_identity', side_effect=[original_identity,replacement_identity]):
            with self.assertRaises(G.OutputIdentityChanged):
                self.sink.write_json('failure.json',{'fixture':True})
        self.assertEqual(list(self.out.iterdir()), [])

    def test_replacement_after_validation_cannot_redirect_descriptor_writes(self):
        real_check=self.sink._assert_current
        calls=0
        def race():
            nonlocal calls
            real_check(); calls+=1
            if calls==1:
                self.out.rename(self.root/'original')
                self.out.mkdir()
        with patch.object(self.sink, '_assert_current', side_effect=race):
            with self.assertRaises(G.OutputIdentityChanged):
                self.sink.write_json('failure.json', {'fixture': True})
        self.assertEqual(list(self.out.iterdir()), [])
        self.assertEqual(list((self.root/'original').iterdir()), [])

    def test_fsync_failure_cleans_only_original_temporary(self):
        with patch.object(G.os, 'fsync', side_effect=OSError('injected fsync failure')):
            self.assert_original_propagates()
        self.assertEqual(list(self.out.iterdir()), [])

    def test_blocked_report_has_bounded_wait_then_propagates(self):
        release, done = threading.Event(), threading.Event()
        def block(*args):
            try:
                release.wait(5)
            finally:
                done.set()
        original=RuntimeError('original')
        try:
            with patch.object(G.PinnedReportDirectory, 'write_json', side_effect=block):
                start=time.monotonic()
                with self.assertRaises(RuntimeError) as caught:
                    G.propagate_guard_failure(self.sink,original,'blocked',timeout_s=0.02)
                elapsed=time.monotonic()-start
                self.assertIs(caught.exception,original)
                self.assertLess(elapsed,0.5)
        finally:
            release.set(); self.assertTrue(done.wait(1))

    def test_reporter_thread_start_failure_cannot_mask_original(self):
        with patch.object(G.threading.Thread,'start',side_effect=RuntimeError('cannot start reporter')):
            self.assert_original_propagates()

    def test_blocked_descriptor_clone_has_bounded_wait(self):
        release, done = threading.Event(), threading.Event()
        def block_clone(*args):
            try:
                release.wait(5)
                raise OSError('injected descriptor setup failure')
            finally:
                done.set()
        original=RuntimeError('original')
        try:
            with patch.object(G.PinnedReportDirectory,'clone',side_effect=block_clone):
                start=time.monotonic()
                with self.assertRaises(RuntimeError) as caught:
                    G.propagate_guard_failure(self.sink,original,'blocked-clone',timeout_s=0.02)
                self.assertIs(caught.exception,original)
                self.assertLess(time.monotonic()-start,0.5)
        finally:
            release.set(); self.assertTrue(done.wait(1))

    def test_reporting_helper_defect_cannot_mask_original(self):
        with patch.object(G,'best_effort_failure_report',side_effect=AssertionError('injected helper defect')):
            self.assert_original_propagates()

    def test_error_repr_failure_cannot_mask_original(self):
        class BadRepr(RuntimeError):
            def __repr__(self):
                raise ValueError('repr itself failed')
        original=BadRepr('original')
        with self.assertRaises(BadRepr) as caught:
            G.propagate_guard_failure(self.sink,original,'repr')
        self.assertIs(caught.exception,original)

    def test_closed_output_does_not_mask_original(self):
        self.sink.close()
        self.assert_original_propagates()

    def test_report_name_cannot_escape_pinned_directory(self):
        with self.assertRaises(ValueError):
            self.sink.write_json('../outside.json', {'fixture': True})
        self.assertFalse((self.root/'outside.json').exists())

    def test_watchdog_exits_whole_process_under_reporting_faults(self):
        code = r'''
from pathlib import Path
import sys, threading, time
import guarded_failure as G
root=Path(sys.argv[1]); mode=sys.argv[2]
out=root/'output'; out.mkdir()
sink=G.PinnedReportDirectory(out)
if mode=='missing':
    out.rename(root/'detached')
elif mode=='replacement':
    out.rename(root/'original'); out.mkdir()
elif mode=='write_failure':
    def fail(*a,**kw): raise OSError('injected writer failure')
    G.PinnedReportDirectory.write_json=fail
elif mode=='blocked_report':
    def block(*a,**kw): time.sleep(30)
    G.PinnedReportDirectory.write_json=block
elif mode=='blocked_clone':
    def block(*a,**kw): time.sleep(30)
    G.PinnedReportDirectory.clone=block
elif mode=='report_function_raises':
    def broken(*a,**kw): raise RuntimeError('injected helper defect')
    G.best_effort_failure_report=broken
def watchdog():
    G.fatal_guard_failure(sink,RuntimeError('injected guard trip'),'fixture',timeout_s=0.02)
    (root/'continued_after_fatal').write_text('bad')
threading.Thread(target=watchdog,daemon=True).start()
while True: time.sleep(0.02)
'''
        for mode in ['missing','replacement','write_failure','blocked_report','blocked_clone','report_function_raises']:
            with self.subTest(mode=mode):
                case=self.root/mode; case.mkdir()
                start=time.monotonic()
                result=subprocess.run([sys.executable,'-c',code,str(case),mode],
                    cwd=Path(__file__).parent,capture_output=True,text=True,timeout=3)
                self.assertEqual(result.returncode,70,result.stderr)
                self.assertLess(time.monotonic()-start,2)
                self.assertFalse((case/'continued_after_fatal').exists())
                if (case/'output').exists():
                    self.assertEqual(list((case/'output').iterdir()),[])


if __name__=='__main__':
    unittest.main(verbosity=2)
