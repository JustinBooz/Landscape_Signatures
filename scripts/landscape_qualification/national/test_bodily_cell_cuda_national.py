"""Tiny national-driver arithmetic/registration helpers; no national reads."""
import unittest
import json
import tempfile
from pathlib import Path

import numpy as np

from scripts.landscape_qualification.national.bodily_cell_cuda_national import (
    SEED,adjoint_comparison,compare_qq,device_tiled_dot,random_q_rows,run,synthetic_rows)
from scripts.landscape_qualification.national.bodily_joint_cost_probe import deterministic_tile


class CellCUDANationalPreparationTest(unittest.TestCase):
    def test_global_id_synthetic_rows_match_retained_probe(self):
        ids=np.array([0,2,4,7],np.int64)
        for kind,width in (('q',64),('h',8),('h',128)):
            got=synthetic_rows(ids,width,kind,SEED)
            expected=np.vstack([deterministic_tile(int(i),int(i)+1,width,
                seed=SEED,kind=kind) for i in ids])
            np.testing.assert_array_equal(got,expected)

    def test_qq_compact_comparison_and_fresh_failure(self):
        rng=np.random.default_rng(7)
        original=rng.normal(size=(5,64))
        nodes=np.array([0,2,4],np.int64)
        original[[1,3]]=0.
        compact=original[nodes].copy()
        self.assertTrue(compare_qq(compact,original,nodes,global_n=5)['passed'])
        original[3,2]=1e-4
        self.assertFalse(compare_qq(compact,original,nodes,global_n=5)['passed'])
        original[3,2]=0.
        compact[1,4]+=1e-4
        self.assertFalse(compare_qq(compact,original,nodes,global_n=5)['passed'])

    def test_seeded_random_q_reconstructs_by_global_id(self):
        all_rows=random_q_rows(np.arange(20,dtype=np.int64),64)
        selected=np.array([0,3,7,19],np.int64)
        np.testing.assert_array_equal(random_q_rows(selected,64),all_rows[selected])
        self.assertFalse(np.array_equal(random_q_rows(selected,64,seed=SEED+1),all_rows[selected]))
        self.assertEqual(np.linalg.matrix_rank(all_rows),20)

    def test_retained_adjoint_is_independent_gate(self):
        old={'adjoint':dict(lhs_h_dot_q_to_h=-.002, rhs_q_dot_h_to_q=-.002)}
        self.assertTrue(adjoint_comparison(-.002,-.002,old)['passed'])
        self.assertFalse(adjoint_comparison(-.003,-.003,old)['passed'])
        self.assertFalse(adjoint_comparison(-.002,-.0021,old)['passed'])

    def test_unregistered_run_rejects_before_national_reads(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'registration.json'
            path.write_text(json.dumps({'schema':'changed','source_sha256':{}}))
            with self.assertRaisesRegex(ValueError,'registration/source changed'):
                run(path,Path(temp)/'admission.json')

    def test_tiled_device_dot(self):
        try:
            import torch
            if not torch.cuda.is_available():self.skipTest('CUDA unavailable')
        except ImportError:
            self.skipTest('torch unavailable')
        a=torch.arange(28,dtype=torch.float64,device='cuda:0').reshape(7,4)
        b=torch.flip(a,dims=(0,)).contiguous()
        self.assertAlmostEqual(device_tiled_dot(a,b,tile=2),
                               float(torch.dot(a.reshape(-1),b.reshape(-1)).item()),places=10)


if __name__=='__main__':unittest.main()
