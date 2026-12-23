#!/usr/bin/env python3
"""Tiny real-filesystem fixtures for certified Biel duplicate retirement.

No production bundle, service, GPU, or payload is accessed. Source/duplicate roots,
manifest identity and consumer checks are replaced with disposable fixtures. Real
Linux renameat2 exchanges and subprocess termination exercise recovery boundaries.
"""
import contextlib
import fcntl
import io
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import consolidate_biel_teacher as C
import verify_biel_duplicate as V


@unittest.skipUnless(sys.platform.startswith('linux') and hasattr(os, 'fork'),
                     'production retirement requires Linux renameat2')
class ConsolidationRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='biel-retirement-test-')
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.source = self.base / 'canonical'
        self.duplicate = self.base / 'duplicate'
        self.out = self.base / 'evidence'
        self.teacher = self.duplicate / 'teacher'
        self.parked = self.duplicate / '.teacher.retired_duplicate_20261223'
        self.payload = {
            'teacher/a.npz': b'first teacher payload\x00\x01' * 17,
            'teacher/nested/b.npz': b'second teacher payload\x02' * 29,
            'teacher/nested/c.npz': b'third teacher payload\xff' * 41,
            'derived/e_cell.npy': b'unchanged derived data\x00' * 13,
            'metadata/partition.parquet': b'unchanged training metadata',
        }
        for root in (self.source, self.duplicate):
            for name, value in self.payload.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(value)
        manifest = {'status': 'complete', 'files': {
            name: {'bytes': len(value), 'sha256': V.sha(self.source / name)}
            for name, value in self.payload.items()}}
        for root in (self.source, self.duplicate):
            (root / 'manifest.json').write_text(json.dumps(manifest, sort_keys=True))
        self.manifest_sha = V.sha(self.source / 'manifest.json')
        for root in (self.source, self.duplicate):
            self._write_legacy_receipt(root)
        self.old_receipt = (self.duplicate / 'verified_local.json').read_bytes()
        self.patches = contextlib.ExitStack()
        self.addCleanup(self.patches.close)
        self.patches.enter_context(mock.patch.multiple(
            V, SOURCE=self.source, DUPLICATE=self.duplicate,
            MANIFEST_SHA=self.manifest_sha))
        self.patches.enter_context(mock.patch.object(C, 'reader_check', side_effect=self._reader))
        self.patches.enter_context(mock.patch.object(C, 'health', return_value={
            'http_status': 200, 'body': {'status': 'ok', 'error': None},
            'ready': {'ready': True}}))
        # Separate tests cover writer detection; recovery fixtures have no writers.
        self.patches.enter_context(mock.patch.object(C, 'writable_users', return_value=[]))
        # A global host sync is unnecessary for tiny fixtures. Local durability
        # operations, including the real directory fsync after exchange, remain.
        self.patches.enter_context(mock.patch.object(C.os, 'sync', return_value=None))
        with contextlib.redirect_stdout(io.StringIO()):
            self.cert = V.verify(self.source, self.duplicate, self.out)
        self.source_snapshot = self._snapshot(self.source)
        self.derived_stamp = V.stamp(self.duplicate / 'derived/e_cell.npy')

    def _write_legacy_receipt(self, root):
        files = {}
        for name in self.payload:
            st = (root / name).stat()
            files[name] = [st.st_size, st.st_mtime_ns, st.st_ctime_ns]
        (root / 'verified_local.json').write_text(json.dumps({
            'root': str(root.resolve()), 'manifest_sha256': self.manifest_sha,
            'files': files}))

    def _snapshot(self, root):
        return {name: {'sha256': V.sha(root / name), 'stamp': V.stamp(root / name)}
                for name in self.payload}

    def _reader(self):
        # Mimic the actual consumer's stat-bound manifest gate, then read through
        # the stable duplicate path. This catches stale receipt publication too.
        files = {}
        values = {}
        for name in self.payload:
            st = (self.duplicate / name).stat()
            files[name] = [st.st_size, st.st_mtime_ns, st.st_ctime_ns]
            values[name] = V.sha(self.duplicate / name)
        expected = {'root': str(self.duplicate.resolve()),
                    'manifest_sha256': self.manifest_sha, 'files': files}
        actual = json.loads((self.duplicate / 'verified_local.json').read_text())
        if actual != expected:
            raise ValueError('fixture consumer refuses stale verification receipt')
        return {'manifest_sha256': self.manifest_sha,
                'manifest_files': len(self.payload),
                'training_row_values': values, 'protected_test_rows_read': 0}

    def _run(self):
        with contextlib.redirect_stdout(io.StringIO()):
            C.consolidate(self.out)

    def _assert_preserved(self):
        self.assertEqual(self._snapshot(self.source), self.source_snapshot)
        self.assertEqual(V.stamp(self.duplicate / 'derived/e_cell.npy'), self.derived_stamp)
        self.assertEqual((self.duplicate / 'derived/e_cell.npy').read_bytes(),
                         self.payload['derived/e_cell.npy'])

    def _assert_complete(self):
        self.assertTrue(self.teacher.is_symlink())
        self.assertEqual(self.teacher.resolve(), (self.source / 'teacher').resolve())
        self.assertFalse(os.path.lexists(self.parked))
        self._assert_preserved()
        self._reader()
        state = json.loads((self.out / 'transition.json').read_text())
        self.assertEqual(state['phase'], 'complete')
        self.assertEqual(state['retired_files'], 3)
        self.assertEqual(state['retired_allocated_bytes'], self.cert['teacher_allocated_bytes'])

    def _crash_child(self, hook, expected_code):
        """Hard exit bypasses exception rollback and Python buffer flushing."""
        pid = os.fork()
        if pid == 0:
            try:
                with hook(), contextlib.redirect_stdout(io.StringIO()):
                    C.consolidate(self.out)
            except BaseException:
                import traceback
                traceback.print_exc()
                os._exit(91)
            os._exit(92)  # The target fault boundary must have been reached.
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            waited, status = os.waitpid(pid, os.WNOHANG)
            if waited:
                self.assertTrue(os.WIFEXITED(status), f'child status {status}')
                self.assertEqual(os.WEXITSTATUS(status), expected_code)
                return
            time.sleep(0.02)
        os.kill(pid, signal.SIGKILL)
        os.waitpid(pid, 0)
        self.fail('fixture child failed to reach the bounded crash point')

    def test_success_preserves_canonical_and_derived(self):
        self._run()
        self._assert_complete()

    def test_extra_teacher_file_refuses_before_switch(self):
        (self.teacher / 'unlisted.npz').write_bytes(b'not in the certificate')
        with self.assertRaises((ValueError, RuntimeError)):
            self._run()
        self.assertFalse(self.teacher.is_symlink())
        self.assertFalse(os.path.lexists(self.parked))
        self.assertTrue((self.teacher / 'unlisted.npz').exists())
        self._assert_preserved()
        for name in self.payload:
            self.assertEqual((self.duplicate / name).read_bytes(), self.payload[name])

    def test_stale_canonical_refuses_before_switch(self):
        changed = self.source / 'teacher/a.npz'
        changed.write_bytes(changed.read_bytes() + b'changed after verification')
        modified = self._snapshot(self.source)
        with self.assertRaises((ValueError, RuntimeError)):
            self._run()
        self.assertFalse(self.teacher.is_symlink())
        self.assertFalse(os.path.lexists(self.parked))
        self.assertEqual(self._snapshot(self.source), modified)
        for name in self.payload:
            self.assertEqual((self.duplicate / name).read_bytes(), self.payload[name])

    def test_reader_mismatch_rolls_back_before_retirement(self):
        def changed_reader():
            result = self._reader()
            if self.teacher.is_symlink():
                result['training_row_values'] = {'changed': 'consumer mismatch'}
            return result
        with mock.patch.object(C, 'reader_check', side_effect=changed_reader):
            with self.assertRaises((ValueError, RuntimeError)):
                self._run()
        self.assertFalse(self.teacher.is_symlink())
        self.assertFalse(os.path.lexists(self.parked))
        self.assertEqual((self.duplicate / 'verified_local.json').read_bytes(), self.old_receipt)
        self._assert_preserved()
        for name in self.payload:
            self.assertEqual((self.duplicate / name).read_bytes(), self.payload[name])

    def test_exchange_completed_then_fsync_failure_rolls_back(self):
        original = C.exchange
        injected = False

        def renamed_then_failed(a, b):
            nonlocal injected
            original(a, b)
            if not injected:
                injected = True
                raise OSError('injected directory fsync error after successful exchange')

        with mock.patch.object(C, 'exchange', side_effect=renamed_then_failed):
            with self.assertRaises(OSError):
                self._run()
        self.assertTrue(injected)
        self.assertFalse(self.teacher.is_symlink())
        self.assertFalse(os.path.lexists(self.parked))
        self.assertEqual((self.duplicate / 'verified_local.json').read_bytes(), self.old_receipt)
        self._assert_preserved()
        for name in self.payload:
            self.assertEqual((self.duplicate / name).read_bytes(), self.payload[name])

    def test_resume_after_unlink_before_retirement_journal_append(self):
        original_unlink = os.unlink

        def hook():
            def unlink_then_exit(path, *args, **kwargs):
                is_parked = os.fsdecode(path).startswith(str(self.parked) + os.sep)
                result = original_unlink(path, *args, **kwargs)
                if is_parked:
                    os._exit(83)
                return result
            return mock.patch('os.unlink', side_effect=unlink_then_exit)

        self._crash_child(hook, 83)
        self.assertTrue(self.teacher.is_symlink())
        self.assertTrue(self.parked.is_dir())
        remaining = [p for p in self.parked.rglob('*') if p.is_file()]
        self.assertEqual(len(remaining), 2)
        self._assert_preserved()
        self._run()
        self._assert_complete()

    def test_finalize_after_parked_directory_disappears(self):
        original_rmdir = os.rmdir

        def hook():
            def rmdir_then_exit(path, *args, **kwargs):
                is_parked = os.fsdecode(path) == str(self.parked)
                result = original_rmdir(path, *args, **kwargs)
                if is_parked:
                    os._exit(84)
                return result
            return mock.patch('os.rmdir', side_effect=rmdir_then_exit)

        self._crash_child(hook, 84)
        self.assertTrue(self.teacher.is_symlink())
        self.assertFalse(os.path.lexists(self.parked))
        self._assert_preserved()
        self._run()
        self._assert_complete()

    def test_completed_run_is_idempotent(self):
        self._run()
        self._assert_complete()
        with mock.patch.object(C, 'exchange', side_effect=AssertionError('must not switch twice')):
            self._run()
        self._assert_complete()

    def test_concurrent_consolidator_is_refused(self):
        with (self.out / 'consolidation.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaises(BlockingIOError):
                self._run()
        self.assertFalse(self.teacher.is_symlink())
        self.assertFalse(os.path.lexists(self.parked))
        self._assert_preserved()


class ConsumerReadinessTests(unittest.TestCase):
    @staticmethod
    def response(body, status=200):
        response = io.BytesIO(json.dumps(body).encode())
        response.status = status
        return response

    def test_health_accepts_healthy_and_ready_responses(self):
        responses = [self.response({'status': 'ok', 'error': None}),
                     self.response({'ready': True})]
        with mock.patch.object(C.urllib.request, 'urlopen', side_effect=responses) as opening:
            result = C.health()
        self.assertEqual(result['body']['status'], 'ok')
        self.assertIs(result['ready']['ready'], True)
        self.assertEqual(opening.call_count, 2)
        self.assertTrue(opening.call_args_list[0].args[0].endswith('/health'))
        self.assertTrue(opening.call_args_list[1].args[0].endswith('/ready'))

    def test_http_200_does_not_override_loading_error_or_unready_body(self):
        cases = [({'status': 'loading', 'error': None}, {'ready': True}),
                 ({'status': 'error', 'error': 'failed'}, {'ready': True}),
                 ({'status': 'ok', 'error': 'stale failure'}, {'ready': True}),
                 ({'status': 'ok', 'error': None}, {'ready': False}),
                 ({'status': 'ok', 'error': None}, {'ready': 'true'})]
        for health_body, ready_body in cases:
            with self.subTest(health=health_body, ready=ready_body):
                responses = [self.response(health_body), self.response(ready_body)]
                with mock.patch.object(C.urllib.request, 'urlopen', side_effect=responses):
                    with self.assertRaises(ValueError):
                        C.health()

    def test_writable_hardlink_alias_is_detected_by_inode(self):
        with tempfile.TemporaryDirectory(prefix='biel-writer-fixture-') as tmp:
            base = Path(tmp)
            teacher = base / 'teacher'
            teacher.mkdir()
            original = teacher / 'payload'
            original.write_bytes(b'fixed fixture')
            alias = base / 'outside-alias'
            os.link(original, alias)
            st = original.stat()
            identities = {(st.st_dev, st.st_ino)}
            with alias.open('r+b') as writer:
                hits = C.writable_users([teacher], identities)
                self.assertTrue(any(h['pid'] == os.getpid() and h['fd'] == str(writer.fileno())
                                    for h in hits), hits)
            with alias.open('rb') as reader:
                hits = C.writable_users([teacher], identities)
                self.assertFalse(any(h['pid'] == os.getpid() and h['fd'] == str(reader.fileno())
                                     for h in hits), hits)
if __name__ == '__main__':
    unittest.main(verbosity=2)
