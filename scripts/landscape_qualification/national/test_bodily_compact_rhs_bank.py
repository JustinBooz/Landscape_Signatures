import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import scipy.sparse as sp

from . import bodily_compact_rhs_bank as bank


class CompactRHSTests(unittest.TestCase):
    def setUp(self):
        # Two distinct candidates hit the same fit row/node. Their weights
        # must add before the CUDA CSR product, not overwrite one another.
        self.ptr=np.array([0,3,5,6],np.int64)
        self.col=np.array([0,0,1,1,2,2],np.int32)
        self.val=np.array([.2,.3,.5,.25,.75,1.],np.float64)
        self.H=np.array([[1.,2.,-3.],[4.,-1.,5.],[-2.,6.,.25]],np.float32)
        self.reference=np.array([[.5,.5,0.],[0.,.25,.75],[0.,0.,1.]]) @ self.H.astype(np.float64)

    def test_duplicate_canonicalization_and_dense_equivalence(self):
        raw=sp.csr_matrix((self.val,self.col,self.ptr),shape=(3,3))
        F=bank._canonical_F(self.ptr,self.col,self.val,(3,3))
        self.assertEqual(F.nnz,5)
        np.testing.assert_array_equal(self.col,np.array([0,0,1,1,2,2],np.int32))
        np.testing.assert_array_equal(self.val,np.array([.2,.3,.5,.25,.75,1.]))
        np.testing.assert_allclose(bank._cpu_product(F,self.H),self.reference,rtol=0,atol=0)
        np.testing.assert_allclose(raw @ self.H,self.reference,rtol=0,atol=0)
        self.assertLess(bank._compare(bank._cpu_product(F,self.H),self.reference)['relative_l2'],1e-15)

    def test_original_H0_and_failure_gate(self):
        F=bank._canonical_F(self.ptr,self.col,self.val,(3,3))
        got=bank._cpu_product(F,self.H)
        h0=np.array([got[0,0],0.,got[1,0],got[2,0]])
        observed=np.array([0,2,3])
        self.assertEqual(bank._compare(got[:,0],h0[observed])['max_absolute'],0.)
        corrupted=got.copy();corrupted[1,0]+=1e-4
        with self.assertRaises(ValueError):bank._compare(corrupted,got)

    def test_shard_resume_checks_bytes_and_binding(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            old_block=bank.BLOCK
            old_nodes=bank.OBS_NODES
            old_columns=bank.H_COLUMNS
            try:
                bank.BLOCK=3;bank.OBS_NODES=3;bank.H_COLUMNS=6
                path=root/'block_0000.npy'
                np.save(path,np.ones((3,3),np.float64))
                receipt=dict(status='complete',columns=[0,3],binding_sha256='bound',
                             identity=bank._identity(path),sha256=bank._sha(path))
                (root/'block_0000.json').write_text(json.dumps(receipt))
                self.assertEqual(bank._existing_shard(root,0,'bound'),receipt)
                second=root/'block_0003.npy'
                np.save(second,np.full((3,3),2.,np.float64))
                second_receipt=dict(status='complete',columns=[3,6],binding_sha256='bound',
                                    identity=bank._identity(second),sha256=bank._sha(second))
                (root/'block_0003.json').write_text(json.dumps(second_receipt))
                output=np.empty((3,4),np.float64)
                bank.fill_compact_rhs(output,1,bank_root=root,require_complete=False)
                np.testing.assert_array_equal(output,np.array([[1.,1.,2.,2.]]*3))
                with self.assertRaises(ValueError):bank._existing_shard(root,0,'changed')
                with path.open('r+b') as stream:
                    stream.seek(-8,2);stream.write(b'XXXXXXXX')
                with self.assertRaises(ValueError):bank._existing_shard(root,0,'bound')
            finally:
                bank.BLOCK=old_block;bank.OBS_NODES=old_nodes;bank.H_COLUMNS=old_columns

    def test_tiny_cuda_product_matches_canonical_cpu(self):
        # A separate process selects the registered 5090 before torch import.
        probe = '''\
import numpy as np
from scripts.landscape_qualification.national import bodily_compact_rhs_bank as b
p=np.array([0,3,5,6],np.int64)
j=np.array([0,0,1,1,2,2],np.int32)
x=np.array([.2,.3,.5,.25,.75,1.],np.float64)
h=np.asfortranarray(np.array([[1.,2.,-3.],[4.,-1.,5.],[-2.,6.,.25]],np.float32))
f=b._canonical_F(p,j,x,(3,3))
g=b._gpu_product(f,h)
b._compare(g.cpu().numpy(),b._cpu_product(f,h))
'''
        env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=bank.GPU_UUID
        run=subprocess.run([sys.executable,'-c',probe],env=env,capture_output=True,text=True,
                           timeout=45)
        self.assertEqual(run.returncode,0,run.stdout+'\n'+run.stderr)


if __name__=='__main__':unittest.main()
