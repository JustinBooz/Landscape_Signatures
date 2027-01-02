"""Tiny independent first-moment scatter and CSR identity fixtures."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp

from scripts.landscape_qualification.national.bodily_first_moment_map import (
    build_first_moment_map, _seeded_h0_gate)


def chunks():
    a=SimpleNamespace(candidate_ptr=np.array([0,2,3]),
        u=np.array([0,0,2],np.int32),v=np.array([2,2,4],np.int32),
        first=np.array([[.25,.25],[.25,.25],[0.,1.]],np.float64),
        g=np.array([2.,0.],np.float64))
    b=SimpleNamespace(candidate_ptr=np.array([0,1]),
        u=np.array([4],np.int32),v=np.array([4],np.int32),
        first=np.array([[.4,.6]],np.float64),g=np.array([3.],np.float64))
    yield a,np.array([0,1],np.int64)
    yield b,np.array([2],np.int64)


def dense_scatter(h):
    out=np.zeros((3,h.shape[1]),np.float64)
    observed=np.array([0,2,4])
    for chunk,ids in chunks():
        for row,fitid in enumerate(ids):
            for j in range(chunk.candidate_ptr[row],chunk.candidate_ptr[row+1]):
                weight=chunk.g[row]/5.
                out[np.searchsorted(observed,chunk.u[j])] += weight*chunk.first[j,0]*h[fitid]
                out[np.searchsorted(observed,chunk.v[j])] += weight*chunk.first[j,1]*h[fitid]
    return out


class FirstMomentMapTest(unittest.TestCase):
    def test_global_relative_L2_rejects_small_RHS_error_hidden_by_absolute_gate(self):
        true=np.array([1e-8,0.],np.float64)
        perturbed=np.array([1e-8+5e-13,0.],np.float64)
        # 5e-13 passes the registered 1e-12 per-node absolute floor.
        self.assertLess(5e-13/(1e-12+1e-10*1e-8),1.)
        with self.assertRaisesRegex(ValueError,'relative_l2'):
            _seeded_h0_gate(perturbed,true)

    def test_full_fit_mass_duplicate_zero_and_seeded_H0(self):
        observed=np.array([0,2,4],np.int64)
        h=np.array([[1.2,2.],[-3.,5.],[.5,-4.]],np.float64)
        direct=dense_scatter(h)
        # Independently derived R1: row sum of each candidate's second-moment
        # matrix, weighted by g/G, including the self-loop at original node 4.
        r_mass=np.array([.2,.2,.6],np.float64)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'map'
            result=build_first_moment_map(chunks,observed,n_nodes=5,fit_rows=3,G=5.,
                output_dir=root,source_binding={'fixture':'original-fit'},
                r_row_mass=r_mass,seed_h0=h[:,0],seed_rhs_compact=direct[:,0],tile=1)
            self.assertEqual(result['candidates'],4)
            self.assertEqual(result['stored_entries'],8)
            self.assertEqual(result['seeded_H0']['max_scaled_error'],0.)
            ptr=np.load(root/'cache/indptr.npy');idx=np.load(root/'cache/indices.npy')
            val=np.load(root/'cache/values.npy')
            F=sp.csr_matrix((val,idx,ptr),shape=(3,3))
            np.testing.assert_allclose(F@h,direct,rtol=0,atol=1e-15)
            np.testing.assert_allclose(np.asarray(F.sum(axis=0)).ravel(),[.4,0.,.6],atol=1e-15)
            np.testing.assert_allclose(np.asarray(F.sum(axis=1)).ravel(),r_mass,atol=1e-15)
            self.assertGreater(np.count_nonzero(val==0),0)
            self.assertFalse(F.has_canonical_format)  # duplicate fit columns retained
            with self.assertRaises(FileExistsError):
                build_first_moment_map(chunks,observed,n_nodes=5,fit_rows=3,G=5.,
                    output_dir=root,source_binding={'fixture':'original-fit'},r_row_mass=r_mass)

    def test_R1_mismatch_and_missing_compact_endpoint_fail(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError,'R1'):
                build_first_moment_map(chunks,np.array([0,2,4]),n_nodes=5,fit_rows=3,
                    G=5.,output_dir=Path(d)/'wrongR',source_binding={'fixture':'x'},
                    r_row_mass=np.array([.2,.3,.6]))
            with self.assertRaisesRegex(ValueError,'nonzero attachment endpoint missing from compact'):
                build_first_moment_map(chunks,np.array([0,4]),n_nodes=5,fit_rows=3,
                    G=5.,output_dir=Path(d)/'missing',source_binding={'fixture':'x'},
                    r_row_mass=np.array([.2,.6]))

    def test_exact_zero_endpoint_outside_O_is_omitted_without_loss(self):
        def atomic():
            yield SimpleNamespace(candidate_ptr=np.array([0,1]),
                u=np.array([0],np.int32),v=np.array([1],np.int32),
                first=np.array([[0.,1.]],np.float64),
                g=np.array([1.],np.float64)),np.array([0],np.int64)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'atomic'
            result=build_first_moment_map(atomic,np.array([1]),n_nodes=2,
                fit_rows=1,G=1.,output_dir=root,source_binding={'fixture':'atomic'},
                r_row_mass=np.array([1.]),seed_h0=np.array([2.]),
                seed_rhs_compact=np.array([2.]))
            self.assertEqual(result['exact_zero_endpoints_outside_O'],1)
            self.assertEqual(result['stored_entries'],1)

    def test_changed_second_pass_refused(self):
        calls=[0]
        def changed():
            calls[0]+=1
            for chunk,ids in chunks():
                if calls[0]==2:
                    chunk.g=chunk.g.copy();chunk.g[0]+=.1
                yield chunk,ids
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError,'changed between CSR passes'):
                build_first_moment_map(changed,np.array([0,2,4]),n_nodes=5,
                    fit_rows=3,G=5.,output_dir=Path(d)/'changed',
                    source_binding={'fixture':'x'},r_row_mass=np.array([.2,.2,.6]))


if __name__=='__main__':unittest.main()
