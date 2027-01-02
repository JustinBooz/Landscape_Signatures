"""Small independent oracle and checkpoint tests for coupled PCG."""
import json
import hashlib
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from pathlib import Path

import numpy as np

from scripts.landscape_qualification.national.bodily_coupled_cg import (
    MMapWorkingSetPolicy, solve_coupled_pcg)


class CoupledCGTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(871)
        self.shape = (4, 3)
        w = rng.normal(size=(12, 12))
        self.A = w.T @ w + 3.0 * np.eye(12)
        # Cross-coordinate blocks at the same and distinct nodes are nonzero.
        self.assertGreater(abs(self.A[0, 1]), 1e-3)
        self.assertGreater(abs(self.A[0, 4]), 1e-3)
        self.b = np.ascontiguousarray(rng.normal(size=self.shape))
        self.exact = np.linalg.solve(self.A, self.b.ravel()).reshape(self.shape)
        self.calls = 0

    def binding(self, *, rhs=None, operator='dense-A-v1', preconditioner='diagonal-v1',
                physical=True, rtol=1e-12, total_maxiter=40):
        rhs = self.b if rhs is None else rhs
        return dict(rhs_id='fixture-b-v1',rhs_sha256=hashlib.sha256(rhs.tobytes()).hexdigest(),
                    operator_id=operator,preconditioner_id=preconditioner,
                    physical_action_id='independent-dense-A-v1' if physical else None,
                    source_sha256={'dense_A':hashlib.sha256(self.A.tobytes()).hexdigest()},
                    rtol=rtol,total_maxiter=total_maxiter)

    def action(self, x, out):
        self.calls += 1
        out[:] = (self.A @ x.ravel()).reshape(self.shape)

    def precondition(self, r, out):
        out[:] = (r.ravel() / np.diag(self.A)).reshape(self.shape)

    def test_coupled_oracle_and_fresh_physical_residual(self):
        with tempfile.TemporaryDirectory() as d:
            rep = solve_coupled_pcg(self.b, self.action, self.precondition,
                                    Path(d), rtol=1e-12, maxiter=40,
                                    tile_rows=2, physical_action=self.action,
                                    system_binding=self.binding(), total_maxiter=40)
            self.assertEqual(rep['status'], 'converged', rep)
            self.assertLessEqual(rep['physical_relative_residual'], 1e-12)
            self.assertGreater(self.calls, rep['iteration'] * 2)
            meta = json.loads((Path(d) / 'checkpoint.json').read_text())
            x = np.fromfile(Path(d) / meta['file'], dtype=np.float64).reshape(self.shape)
            np.testing.assert_allclose(x, self.exact, rtol=1e-10, atol=1e-11)
            self.assertLess(np.linalg.norm(self.b - self.action_array(x)) /
                            np.linalg.norm(self.b), 1e-12)

    def action_array(self, x):
        return (self.A @ x.ravel()).reshape(self.shape)

    def test_periodic_refresh_saves_actions_with_fresh_final_oracle(self):
        with tempfile.TemporaryDirectory() as d:
            binding=self.binding(rtol=1e-8)
            binding.update(working_rtol=1e-11,residual_refresh_interval=5)
            physical_calls=[]
            def physical(x):
                value=float(np.linalg.norm(self.b-self.action_array(x))/np.linalg.norm(self.b))
                physical_calls.append(value)
                return value
            rep=solve_coupled_pcg(self.b,self.action,self.precondition,Path(d),
                rtol=1e-8,working_rtol=1e-11,residual_refresh_interval=5,
                maxiter=40,physical_residual=physical,system_binding=binding,total_maxiter=40)
            self.assertTrue(rep['converged'],rep)
            self.assertTrue(rep['relative_residual_is_fresh'])
            self.assertLessEqual(rep['relative_residual'],1e-11)
            self.assertLess(self.calls,2*rep['iteration'])
            self.assertEqual(len(physical_calls),1)
            meta=json.loads((Path(d)/'checkpoint.json').read_text())
            x=np.fromfile(Path(d)/meta['file'],dtype=np.float64).reshape(self.shape)
            np.testing.assert_allclose(x,self.exact,rtol=1e-9,atol=1e-11)
            changed=dict(binding,residual_refresh_interval=7)
            with self.assertRaisesRegex(ValueError,'binding differs'):
                solve_coupled_pcg(self.b,self.action,self.precondition,Path(d),
                    rtol=1e-8,working_rtol=1e-11,residual_refresh_interval=7,
                    maxiter=40,physical_residual=physical,system_binding=changed,total_maxiter=40)

    def test_accelerated_schedule_requires_frozen_binding(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError,'registered working tolerance'):
                solve_coupled_pcg(self.b,self.action,self.precondition,Path(d),
                    rtol=1e-12,residual_refresh_interval=5,maxiter=40,
                    physical_action=self.action,system_binding=self.binding(),total_maxiter=40)

    def test_stop_resume_keeps_iterate_and_restarts_direction(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            calls = [0]
            def stop():
                calls[0] += 1
                return calls[0] >= 3
            first = solve_coupled_pcg(self.b, self.action, self.precondition,
                                      base, rtol=1e-12, maxiter=40,
                                      tile_rows=1, stop_requested=stop,
                                      physical_action=self.action,
                                      system_binding=self.binding(), total_maxiter=40)
            self.assertEqual(first['status'], 'stopped', first)
            self.assertGreater(first['iteration'], 0)
            meta = json.loads((base / 'checkpoint.json').read_text())
            saved = np.fromfile(base / meta['file'], dtype=np.float64).copy()
            second = solve_coupled_pcg(self.b, self.action, self.precondition,
                                       base, rtol=1e-12, maxiter=40, tile_rows=2,
                                       physical_action=self.action,
                                       system_binding=self.binding(), total_maxiter=40)
            self.assertEqual(second['status'], 'converged', second)
            self.assertGreater(second['iteration'], first['iteration'])
            self.assertFalse(np.allclose(saved, np.zeros_like(saved)))
            meta2 = json.loads((base / 'checkpoint.json').read_text())
            x = np.fromfile(base / meta2['file'], dtype=np.float64).reshape(self.shape)
            np.testing.assert_allclose(x, self.exact, rtol=1e-10, atol=1e-11)

    def test_curvature_and_nonfinite_are_failures(self):
        with tempfile.TemporaryDirectory() as d:
            def negative(r, out): out[:] = -r
            rep = solve_coupled_pcg(self.b, self.action, negative, Path(d),
                                    rtol=1e-12,maxiter=3,physical_action=self.action,
                                    system_binding=self.binding(preconditioner='negative-v1'),
                                    total_maxiter=40)
            self.assertEqual(rep['status'], 'failed')
            self.assertIn('nonpositive', rep['reason'])
            meta = json.loads((Path(d) / 'checkpoint.json').read_text())
            self.assertEqual(meta['iteration'], 0)
        with tempfile.TemporaryDirectory() as d:
            def nan_action(x, out): out[:] = np.nan
            rep = solve_coupled_pcg(self.b, nan_action, self.precondition, Path(d),
                                    rtol=1e-12,maxiter=3,physical_action=self.action,
                                    system_binding=self.binding(operator='nan-A-v1'),
                                    total_maxiter=40)
            self.assertEqual(rep['status'], 'failed')
            self.assertIn('nonfinite', rep['reason'])

    def test_same_shape_changed_rhs_or_binding_rejected_without_checkpoint_mutation(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d)
            solve_coupled_pcg(self.b,self.action,self.precondition,base,rtol=1e-12,
                              maxiter=1,physical_action=self.action,
                              system_binding=self.binding(),total_maxiter=40)
            meta_before=(base/'checkpoint.json').read_bytes()
            changed=self.b.copy();changed[0,0]+=1
            with self.assertRaisesRegex(ValueError,'RHS content differs'):
                solve_coupled_pcg(changed,self.action,self.precondition,base,rtol=1e-12,
                                  maxiter=1,physical_action=self.action,
                                  system_binding=self.binding(),total_maxiter=40)
            with self.assertRaisesRegex(ValueError,'binding differs'):
                solve_coupled_pcg(self.b,self.action,self.precondition,base,rtol=1e-12,
                                  maxiter=1,physical_action=self.action,
                                  system_binding=self.binding(operator='changed-A-v2'),
                                  total_maxiter=40)
            self.assertEqual((base/'checkpoint.json').read_bytes(),meta_before)

    def test_working_convergence_without_physical_action_is_not_accepted(self):
        with tempfile.TemporaryDirectory() as d:
            rep=solve_coupled_pcg(self.b,self.action,self.precondition,Path(d),
                                  rtol=1e-12,maxiter=40,
                                  system_binding=self.binding(physical=False),total_maxiter=40)
            self.assertEqual(rep['status'],'working_converged_unverified',rep)
            self.assertFalse(rep['converged'])
            self.assertFalse(rep['physical_verified'])
            self.assertIsNone(rep['physical_relative_residual'])

    def test_nonorthogonal_coordinates_require_original_equation_residual(self):
        # T is invertible but a small physical second-coordinate error is
        # strongly attenuated in T.T times the physical residual.
        t = np.array([[1.0, 1.0], [0.0, 1e-9]])
        physical_rhs = np.array([1.0, 1.0])
        rhs = np.ascontiguousarray((t.T @ physical_rhs).reshape(1, 2))
        def transformed_action(x, out):
            out[:] = (t.T @ (t @ x.ravel())).reshape(1, 2)
        def identity(r, out):
            out[:] = r
        def physical_residual(x):
            return float(np.linalg.norm(physical_rhs - t @ x.ravel()) /
                         np.linalg.norm(physical_rhs))
        binding = dict(rhs_id='transformed-b-v1',
                       rhs_sha256=hashlib.sha256(rhs.tobytes()).hexdigest(),
                       operator_id='TtT-v1', preconditioner_id='identity-v1',
                       physical_action_id='I-original-plus-physical-b-v1',
                       source_sha256={
                           'T': hashlib.sha256(t.tobytes()).hexdigest(),
                           'physical_rhs': hashlib.sha256(physical_rhs.tobytes()).hexdigest()},
                       rtol=1e-8, total_maxiter=1)
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError, 'mutually exclusive'):
                solve_coupled_pcg(rhs, transformed_action, identity, Path(d),
                                  physical_action=transformed_action,
                                  physical_residual=physical_residual,
                                  system_binding=binding, total_maxiter=1)
            rep = solve_coupled_pcg(rhs, transformed_action, identity, Path(d),
                                    rtol=1e-8, maxiter=1,
                                    physical_residual=physical_residual,
                                    system_binding=binding, total_maxiter=1)
            self.assertLess(rep['relative_residual'], 1e-8)
            self.assertGreater(rep['physical_relative_residual'], 0.7)
            self.assertTrue(rep['physical_verified'])
            self.assertFalse(rep['converged'])
            self.assertEqual(rep['status'], 'limit', rep)

    def test_registered_total_cap_across_resumes_and_snapshot_digest(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d); binding=self.binding(total_maxiter=2)
            first=solve_coupled_pcg(self.b,self.action,self.precondition,base,
                                    rtol=1e-12,maxiter=1,physical_action=self.action,
                                    system_binding=binding,total_maxiter=2)
            self.assertEqual(first['iteration'],1)
            second=solve_coupled_pcg(self.b,self.action,self.precondition,base,
                                     rtol=1e-12,maxiter=40,physical_action=self.action,
                                     system_binding=binding,total_maxiter=2)
            self.assertEqual(second['status'],'limit',second)
            self.assertEqual(second['iteration'],2)
            self.assertIn('cumulative',second['reason'])
            third=solve_coupled_pcg(self.b,self.action,self.precondition,base,
                                    rtol=1e-12,maxiter=40,physical_action=self.action,
                                    system_binding=binding,total_maxiter=2)
            self.assertEqual(third['iteration'],2)
            meta=json.loads((base/'checkpoint.json').read_text())
            snapshot=base/meta['file']
            with snapshot.open('r+b') as f:
                first_byte=f.read(1);f.seek(0);f.write(bytes([first_byte[0]^1]))
            with self.assertRaisesRegex(ValueError,'snapshot SHA-256 mismatch'):
                solve_coupled_pcg(self.b,self.action,self.precondition,base,
                                  rtol=1e-12,maxiter=1,physical_action=self.action,
                                  system_binding=binding,total_maxiter=2)

    def test_optional_mmap_eviction_preserves_checkpoint_and_acceptance(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            baseline = root / 'baseline'
            managed = root / 'managed'
            plain = solve_coupled_pcg(self.b, self.action, self.precondition,
                                      baseline, rtol=1e-12, maxiter=40,
                                      physical_action=self.action,
                                      system_binding=self.binding(), total_maxiter=40)
            policy = MMapWorkingSetPolicy(max_new_disk_bytes=7 * self.b.nbytes,
                                         trigger_available_bytes=24 << 30,
                                         floor_available_bytes=16 << 30,
                                         available_bytes=lambda: 20 << 30)
            rhs_file = root / 'readonly_rhs.bin'
            rhs_file.write_bytes(self.b.tobytes())
            readonly_rhs = np.memmap(rhs_file, dtype='float64', mode='r',
                                     shape=self.b.shape)
            callback_scratch = np.memmap(root / 'callback_scratch.bin',
                                         dtype='float64', mode='w+', shape=self.b.shape)
            callback_scratch[:] = self.b
            scratch_bits = callback_scratch.tobytes()
            policy.register('external_rhs', readonly_rhs, writable=False,
                            boundary_safe=True)
            policy.register('callback_scratch', callback_scratch,
                            boundary_safe=True)
            managed_rep = solve_coupled_pcg(self.b, self.action, self.precondition,
                                            managed, rtol=1e-12, maxiter=40,
                                            physical_action=self.action,
                                            working_set=policy,
                                            system_binding=self.binding(),
                                            total_maxiter=40)
            self.assertEqual((plain['status'], managed_rep['status']),
                             ('converged', 'converged'))
            self.assertGreater(policy.stats['evictions'], 0)
            self.assertGreater(policy.stats['flushes'], 0)
            self.assertLess(policy.stats['flushes'], policy.stats['evictions'])
            self.assertGreater(policy.stats['advised_bytes'], 0)
            self.assertIn('read_bytes', policy.stats['process_io_end'])
            self.assertEqual(rhs_file.read_bytes(), self.b.tobytes())
            self.assertEqual(callback_scratch.tobytes(), scratch_bits)
            plain_meta = json.loads((baseline / 'checkpoint.json').read_text())
            managed_meta = json.loads((managed / 'checkpoint.json').read_text())
            self.assertEqual((baseline / plain_meta['file']).read_bytes(),
                             (managed / managed_meta['file']).read_bytes())
            # The same manager may rebind its named core maps on resume.
            resumed = solve_coupled_pcg(self.b, self.action, self.precondition,
                                        managed, rtol=1e-12, maxiter=0,
                                        physical_action=self.action,
                                        working_set=policy,
                                        system_binding=self.binding(),
                                        total_maxiter=40)
            self.assertEqual(resumed['status'], 'converged', resumed)

    def test_mmap_disk_preflight_fails_before_working_file_creation(self):
        with tempfile.TemporaryDirectory() as d:
            policy = MMapWorkingSetPolicy(max_new_disk_bytes=7 * self.b.nbytes - 1,
                                         available_bytes=lambda: 20 << 30)
            with self.assertRaisesRegex(ValueError, 'max_new_disk_bytes'):
                solve_coupled_pcg(self.b, self.action, self.precondition,
                                  Path(d), rtol=1e-12, maxiter=1,
                                  physical_action=self.action, working_set=policy,
                                  system_binding=self.binding(), total_maxiter=40)
            self.assertEqual(list(Path(d).iterdir()), [])

    def test_memory_floor_stop_resumes_from_valid_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d)
            low=MMapWorkingSetPolicy(max_new_disk_bytes=7*self.b.nbytes,
                available_bytes=lambda:15<<30)
            first=solve_coupled_pcg(self.b,self.action,self.precondition,base,
                rtol=1e-12,maxiter=40,physical_action=self.action,working_set=low,
                system_binding=self.binding(),total_maxiter=40)
            self.assertEqual(first['status'],'resource_stopped',first)
            self.assertEqual(first['iteration'],0)
            enough=MMapWorkingSetPolicy(max_new_disk_bytes=7*self.b.nbytes,
                available_bytes=lambda:32<<30)
            final=solve_coupled_pcg(self.b,self.action,self.precondition,base,
                rtol=1e-12,maxiter=40,physical_action=self.action,working_set=enough,
                system_binding=self.binding(),total_maxiter=40)
            self.assertTrue(final['converged'],final)
            self.assertEqual(final['physical_checked_iteration'],final['iteration'])
            meta=json.loads((base/'checkpoint.json').read_text())
            self.assertTrue(meta['relative_residual_is_fresh'])

    def test_disk_resume_counts_only_allocated_bound_workspace(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d);size=32768
            for name in ('x.dat','r.dat','z.dat','p.dat','ap.dat','x_00000001.bin'):
                (base/name).write_bytes(b'0'*size)
            policy=MMapWorkingSetPolicy(max_new_disk_bytes=7*size)
            with patch('scripts.landscape_qualification.national.bodily_coupled_cg.shutil.disk_usage',
                       return_value=SimpleNamespace(free=2*size)):
                with self.assertRaisesRegex(ValueError,'physical disk free'):
                    policy.preflight(base,size)
                policy.preflight(base,size,existing_bound=True)
                self.assertEqual(policy.stats['preflight_additional_bytes'],size)


if __name__ == '__main__': unittest.main()
