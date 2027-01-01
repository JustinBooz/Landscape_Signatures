"""Independent tiny R_c oracle and fail-closed national builder fixtures."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from scripts.landscape_qualification.national.bodily_build_cell_observation import prepare, run
from scripts.landscape_qualification.national.bodily_cell_observation import CellObservationOperator
from scripts.landscape_qualification.national.bodily_fit_inputs import FullGraphFitInputs
from scripts.landscape_qualification.national.test_bodily_fit_inputs import FitInputsTest


class CellCacheBuildTest(unittest.TestCase):
    def fixture(self, root):
        kw,_,_,_=FitInputsTest().fixture(root)
        adapter=FullGraphFitInputs(**kw)
        dense=np.zeros((3,3,64),np.float64)
        for chunk in adapter.chunks_factory():
            for i,g in enumerate(chunk.g):
                for j in range(chunk.candidate_ptr[i],chunk.candidate_ptr[i+1]):
                    u,v=int(chunk.u[j]),int(chunk.v[j])
                    a,b,c=chunk.second[j]
                    factor=(g/adapter.G)*chunk.cells[i]
                    dense[u,u]+=factor*a
                    dense[u,v]+=factor*b
                    dense[v,u]+=factor*b
                    dense[v,v]+=factor*c
        # The national R assembler discards structural zero endpoint pairs.
        R=sp.csr_matrix((dense.sum(axis=2).ravel(),np.tile(np.arange(3),3),
                         np.arange(0,10,3)),shape=(3,3))
        R.eliminate_zeros()
        R.sort_indices()
        r_path=root/'R_network.npz';sp.save_npz(r_path,R)
        sha=hashlib.sha256(r_path.read_bytes()).hexdigest()
        receipt=root/'R_receipt.json'
        receipt.write_text(json.dumps(dict(status='complete_full_observation_system',
            n_nodes=adapter.nodes,original_fit_rows=adapter.fit_rows,
            unresolved_fit_rows=0,unresolved_G=0,original_G=adapter.G,
            R_sha256=sha,R_nnz=R.nnz,R_bytes=r_path.stat().st_size,
            nodes_with_observation_mass=3)))
        return adapter,R,dense,r_path,receipt,sha

    def test_exact_dense_cell_oracle_and_original_R(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);adapter,R,dense,r_path,receipt,sha=self.fixture(root)
            out=root/'cache_build'
            spec=prepare(adapter,out,r_path=r_path,r_receipt=receipt,
                         expected_fit_binding=adapter.binding_sha256,expected_r_sha256=sha)
            self.assertEqual(spec['R_nnz'],R.nnz)
            result=run(adapter,out,r_path=r_path,r_receipt=receipt,
                       expected_fit_binding=adapter.binding_sha256,expected_r_sha256=sha)
            self.assertEqual(result['status'],'complete')
            self.assertEqual(result['processed']['unresolved_positive_rows'],0)
            self.assertEqual(result['verified']['compared_entries'],R.nnz)
            self.assertEqual(result['verified']['max_symmetry_error'],0)
            nodes=np.load(out/'cache/global_nodes.npy')
            ptr=np.load(out/'cache/indptr.npy')
            cols=np.load(out/'cache/indices.npy')
            values=np.load(out/'cache/values.npy')
            np.testing.assert_array_equal(nodes,[0,1,2])
            for c in range(64):
                got=sp.csr_matrix((values[:,c],cols,ptr),shape=(3,3)).toarray()
                np.testing.assert_allclose(got,dense[:,:,c],rtol=0,atol=1e-15)
            got_sum=sp.csr_matrix((values.sum(axis=1),cols,ptr),shape=(3,3))
            np.testing.assert_allclose(got_sum.toarray(),R.toarray(),rtol=0,atol=1e-15)
            B=np.zeros((64,1,64),np.float64)
            B[np.arange(64),0,np.arange(64)]=np.arange(1,65)/64
            q=np.arange(3*64,dtype=np.float64).reshape(3,64)/100
            action=CellObservationOperator(B,ptr,cols,values,3,
                source_binding=result['processed']['source_binding'],global_nodes=nodes,
                backend='cpu')
            got=np.zeros_like(q);action.action_q(q,got)
            expected=np.zeros_like(q)
            for c in range(64):
                expected[:,c]=(dense[:,:,c]@q[:,c])*(B[c,0,c]**2)
            np.testing.assert_allclose(got,expected,rtol=0,atol=1e-14)
            self.assertTrue((out/'complete.json').exists())
            with self.assertRaisesRegex(ValueError,'already present'):
                run(adapter,out,r_path=r_path,r_receipt=receipt,
                    expected_fit_binding=adapter.binding_sha256,expected_r_sha256=sha)

    def test_bad_binding_and_partial_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);adapter,_,_,r_path,receipt,sha=self.fixture(root)
            out=root/'cache_build'
            with self.assertRaisesRegex(ValueError,'full fit-input binding'):
                prepare(adapter,out,r_path=r_path,r_receipt=receipt,
                        expected_fit_binding='0'*64,expected_r_sha256=sha)
            prepare(adapter,out,r_path=r_path,r_receipt=receipt,
                    expected_fit_binding=adapter.binding_sha256,expected_r_sha256=sha)
            (out/'partial').mkdir()
            marker=out/'partial/keep';marker.write_text('diagnose me')
            with self.assertRaisesRegex(ValueError,'already present'):
                run(adapter,out,r_path=r_path,r_receipt=receipt,
                    expected_fit_binding=adapter.binding_sha256,expected_r_sha256=sha)
            self.assertEqual(marker.read_text(),'diagnose me')


if __name__=='__main__':unittest.main()
