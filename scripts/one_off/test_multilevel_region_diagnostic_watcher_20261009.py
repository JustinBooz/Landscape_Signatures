#!/usr/bin/env python3
"""Bounded control-flow tests; numerical diagnostic checks have their own suite."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import watch_multilevel_region_diagnostics_20261009 as W


class WatcherTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='diagnostic-watch-test-')
        self.out = Path(self.temporary.name)
        self.jobs = [dict(scope='national', family='adaptive', level=30),
                     dict(scope='city-test', family='adaptive', level=30),
                     dict(scope='city-test', family='adaptive', level=1000)]
        W.V.savej(self.out / 'READY.json', dict(model=W.R.MODEL))

    def tearDown(self):
        self.temporary.cleanup()

    def level(self, job):
        level = self.out / 'regions' / W.key_for(job)
        level.mkdir(parents=True, exist_ok=True)
        return level

    def primary(self, job, retained=False):
        level = self.level(job)
        W.V.savej(level / 'PRIMARY.json', dict(model=W.R.MODEL, job=job, binding={}))
        for name in ['primary.npz', 'field.npy']:
            (level / name).write_bytes(b'control-flow fixture')
        if retained:
            W.V.savej(level / 'DIAGNOSTICS.json', dict(diagnostic_binding=dict(method_version=W.METHOD)))
        return level

    def fake_verifier(self, level, out, direct_checks):
        # Tests only watcher scheduling. Numerical fixtures are run independently.
        self.assertTrue(direct_checks)
        paths = [level / name for name in ['PRIMARY.json', 'DIAGNOSTICS.json', 'primary.npz', 'field.npy']]
        paths.append(Path(W.V.__file__).resolve())
        result = dict(schema=W.V.SCHEMA, complete=True, status='verified_retained_diagnostics',
                      direct_checks=True, model=W.R.MODEL, finished_unix=1234.,
                      resume_fingerprint=W.V.fingerprint(paths))
        W.V.savej(level / 'DIAGNOSTICS_VERIFIED.json', result)
        return result

    def run_once(self):
        with patch.object(W.R, 'OUT', self.out), patch.object(W.R, 'jobs', return_value=self.jobs), \
             patch.object(W, 'EXPECTED_JOBS', len(self.jobs)), \
             patch.object(W, 'build_inventory') as builder, \
             patch.object(W.V, 'verify', side_effect=self.fake_verifier) as verifier, \
             contextlib.redirect_stdout(io.StringIO()):
            result = W.run(self.out, once=True)
            return result, verifier.call_count, builder.call_count

    def unavailable(self, job):
        level = self.level(job)
        scope = self.out / 'scopes' / job['scope']
        scope.mkdir(parents=True, exist_ok=True)
        (scope / 'geometry.json').write_text('{}')
        (scope / 'groups.npz').write_bytes(b'synthetic groups')
        paths = [self.out / 'READY.json', scope / 'geometry.json', scope / 'groups.npz',
                 Path(W.R.__file__).resolve(), Path(W.__file__).with_name('multilevel_region_engine_20261009.py')]
        binding = dict(model=W.R.MODEL, job=job,
                       inputs={str(p.relative_to(self.out)) if p.is_relative_to(self.out) else p.name: W.V.sha(p) for p in paths})
        W.V.savej(level / 'UNAVAILABLE.json', dict(binding=binding, reason='synthetic disconnected support'))
        paths = [self.out / 'READY.json', scope / 'geometry.json', scope / 'groups.npz', level / 'UNAVAILABLE.json',
                 Path(W.__file__).with_name('watch_multilevel_region_delivery_20261009.py').resolve()]
        W.V.savej(level / 'UNAVAILABLE_VERIFIED.json', dict(schema='multilevel-unavailable-verification-v1',
                  complete=True, model=W.R.MODEL, job=job, binding=binding,
                  inputs={str(p): W.V.sha(p) for p in paths}, reason='synthetic disconnected support'))
        return level

    def test_priority(self):
        mixed = [self.jobs[2], self.jobs[1], dict(scope='national', family='gaussian', level=50), self.jobs[0]]
        ordered = sorted(mixed, key=W.priority)
        self.assertEqual([j['scope'] for j in ordered[:2]], ['national', 'national'])
        self.assertEqual(ordered[2]['level'], 30)

    def test_no_early_or_duplicate_completion(self):
        keys = ['one', 'two', 'three']
        self.assertFalse(W.complete_accounting(keys, [dict(job='one')], [], []))
        self.assertFalse(W.complete_accounting(keys, [dict(job='one'), dict(job='two'), dict(job='two')], [], []))
        self.assertFalse(W.complete_accounting(keys, [dict(job='one'), dict(job='two')], [dict(job='three')], ['pending']))
        self.assertTrue(W.complete_accounting(keys, [dict(job='one'), dict(job='two')], [dict(job='three')], []))

    def test_waits_for_primary_and_retained_diagnostics(self):
        old = self.primary(self.jobs[0])
        W.V.savej(old / 'DIAGNOSTICS.json', dict(binding={}))
        self.primary(self.jobs[1])
        result, calls, builds = self.run_once()
        self.assertEqual((calls, builds, result['pending_count']), (0, 0, 3))
        self.assertFalse(result['complete'])
        self.assertEqual({p['reason'] for p in result['pending']},
                         {'retained-v2 numerical provenance not available', 'diagnostics not finished', 'primary not finished'})

    def test_resume_and_invalidation(self):
        level = self.primary(self.jobs[0], retained=True)
        result, calls, builds = self.run_once()
        self.assertEqual((calls, builds, result['verified_diagnostic_count'], result['pending_count']), (1, 1, 1, 2))
        old_sha = W.V.sha(level / 'DIAGNOSTICS_VERIFIED.json')
        result, calls, builds = self.run_once()
        self.assertEqual((calls, builds), (0, 1))
        self.assertEqual(W.V.sha(level / 'DIAGNOSTICS_VERIFIED.json'), old_sha)
        (level / 'field.npy').write_bytes(b'changed after verification')
        self.assertIsNone(W.current_verified(level))
        self.assertEqual(self.run_once()[1], 1)

    def test_unavailable_requires_independent_proof(self):
        level = self.unavailable(self.jobs[2])
        (level / 'UNAVAILABLE_VERIFIED.json').unlink()
        result, calls, builds = self.run_once()
        self.assertFalse(result['complete'])
        self.assertEqual(result['independently_unavailable_count'], 0)
        self.assertIn('awaiting independent unavailability proof', [p['reason'] for p in result['pending']])

    def test_full_accounting_and_stale_unavailable_rejection(self):
        self.primary(self.jobs[0], retained=True)
        self.primary(self.jobs[1], retained=True)
        self.unavailable(self.jobs[2])
        result, calls, builds = self.run_once()
        self.assertTrue(result['complete'])
        self.assertEqual((calls, builds, result['verified_diagnostic_count'], result['independently_unavailable_count']), (2, 3, 2, 1))
        self.assertTrue((self.out / 'DIAGNOSTIC_DELIVERY_VERIFICATION_COMPLETE.json').exists())
        (self.out / 'scopes/city-test/groups.npz').write_bytes(b'changed group mass')
        with self.assertRaisesRegex(AssertionError, 'Unavailable proof input changed'):
            self.run_once()
        status = json.loads((self.out / 'DIAGNOSTIC_DELIVERY_WATCH.json').read_text())
        self.assertFalse(status['complete'])
        self.assertEqual(status['status'], 'failed')
        self.assertFalse(json.loads((self.out / 'DIAGNOSTIC_DELIVERY_VERIFICATION_COMPLETE.json').read_text())['complete'])


if __name__ == '__main__':
    unittest.main()
