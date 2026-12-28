"""Generated contracts for the canonical from-tokens bridge; no assets/model."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse

import national_ordered_from_tokens as bridge
from national_ordered_from_tokens import score_from_aligned_patches


def sparse_codes(atom_by_view):
    indices=np.repeat(np.asarray(atom_by_view,dtype=np.int32),64)
    values=np.ones(len(indices),np.float32)
    return sparse.csr_matrix((values,indices,np.arange(len(indices)+1,dtype=np.int64)),
                             shape=(len(indices),32768))


class BridgeTests(unittest.TestCase):
    def setUp(self):
        self.roles=np.zeros(32768,np.uint8)
        self.roles[2]=1  # capture-consistent; never exterior
        self.state=SimpleNamespace(device='cpu')
        self.mean=np.zeros(2112,np.float64);self.mean[0]=1
        self.V=np.eye(2112,dtype=np.float64)

    def test_supported_and_unsupported_views_keep_identity_and_stages(self):
        import torch
        patches=np.empty((2,1089,1024),np.float32)
        patches[0]=1;patches[1]=2
        seen={}
        def encode(params,tokens,batch):
            self.assertIs(params,seen['params'])
            self.assertEqual((tokens.shape,tokens.dtype,batch),((128,1024),np.float32,256))
            seen['tokens']=tokens.copy()
            return sparse_codes([1,2])
        def solve(batch,state):
            self.assertIs(state,self.state)
            self.assertEqual(batch.n_cells.tolist(),[64])
            self.assertEqual(batch.bits.tolist(),[2**64-1])
            seen['solve_called']=True
            theta=torch.zeros((1,2112),dtype=torch.float64)
            theta[0,0]=3.5
            return theta
        params=object();seen['params']=params
        ids=(2**53+17,'generated-face-1')
        out=score_from_aligned_patches(patches,view_ids=ids,sae_params=params,
            roles=self.roles,visual_state=self.state,scene_mean=self.mean,scene_V=self.V,
            source_bindings={'fixture':'generated'},encode_rows_fn=encode,view_solve_fn=solve)
        self.assertTrue(seen['solve_called'])
        self.assertEqual(out['view_ids'],ids)
        self.assertEqual(out['supported_view_ids'],ids[:1])
        self.assertEqual(out['supported'].tolist(),[0])
        self.assertEqual(out['support_bits'].tolist(),[2**64-1,0])
        self.assertEqual(out['source_bindings'],{'fixture':'generated'})
        self.assertEqual(len(out['aligned_patch_sha256']),2)
        self.assertEqual(out['region_q_int8'].dtype,np.int8)
        self.assertEqual(out['region_scale_fp16'].dtype,np.float16)
        np.testing.assert_array_equal(out['dequantized_regions_fp32'].reshape(128,1024),seen['tokens'])
        self.assertEqual(out['view_batch'].tok_cell.tolist(),list(range(64)))
        self.assertEqual(out['native_scores'][0,0],3.5)
        self.assertEqual(out['scores'][0,0],2.5)
        self.assertTrue(np.isnan(out['native_scores'][1]).all())
        self.assertTrue(np.isnan(out['scores'][1]).all())
        self.assertEqual(out['evidence'].shape,(2,64,2))

    def test_no_supported_view_skips_solve_and_preserves_nan(self):
        patches=np.ones((1,1089,1024),np.float32)
        def encode(_params,_tokens,batch):
            self.assertEqual(batch,256)
            return sparse_codes([2])
        def forbidden(*_args):
            raise AssertionError('unsupported view must not solve')
        out=score_from_aligned_patches(patches,view_ids=('unsupported',),sae_params=None,
            roles=self.roles,visual_state=self.state,scene_mean=self.mean,scene_V=self.V,
            encode_rows_fn=encode,view_solve_fn=forbidden)
        self.assertEqual(out['supported'].size,0)
        self.assertEqual(out['support_bits'].tolist(),[0])
        self.assertEqual(out['supported_view_ids'],())
        self.assertTrue(np.isnan(out['scores']).all())
        self.assertTrue(np.isnan(out['native_scores']).all())

    def test_input_contract_refusals_before_heavy_functions(self):
        patches=np.ones((1,1089,1024),np.float32)
        base=dict(view_ids=('one',),sae_params=None,roles=self.roles,
                  visual_state=self.state,scene_mean=self.mean,scene_V=self.V)
        with self.assertRaisesRegex(ValueError,'native aligned patches'):
            score_from_aligned_patches(patches.astype(np.float16),**base)
        with self.assertRaisesRegex(ValueError,'native aligned patches'):
            score_from_aligned_patches(patches[:,:,:-1],**base)
        with self.assertRaisesRegex(ValueError,'exact unique view identities'):
            score_from_aligned_patches(patches,**dict(base,view_ids=(float(2**53),)))
        with self.assertRaisesRegex(ValueError,'canonical 32768-atom role'):
            score_from_aligned_patches(patches,**dict(base,roles=self.roles[:-1]))

    def test_canonical_precision_at_pool_and_solve_and_exception_restore(self):
        import torch
        stream,_,make_batch,_=bridge._canonical(need_encoder=False,need_solver=False)
        seen=[]
        def pool(tokens,P):
            seen.append(('pool',torch.get_float32_matmul_precision(),
                         torch.backends.cuda.matmul.allow_tf32,
                         torch.backends.cudnn.allow_tf32))
            return stream.pool_regions(tokens,P)
        wrapped=SimpleNamespace(pool_operator=stream.pool_operator,pool_regions=pool,
            quantize_int8_np=stream.quantize_int8_np,dequantize_np=stream.dequantize_np)
        def encode(_params,_tokens,batch):
            self.assertEqual(batch,256)
            seen.append(('encode',torch.get_float32_matmul_precision(),
                         torch.backends.cuda.matmul.allow_tf32,
                         torch.backends.cudnn.allow_tf32))
            return sparse_codes([1])
        def solve(_batch,_state):
            seen.append(('solve',torch.get_float32_matmul_precision(),
                         torch.backends.cuda.matmul.allow_tf32,
                         torch.backends.cudnn.allow_tf32))
            return torch.zeros((1,2112),dtype=torch.float64)
        patches=np.ones((1,1089,1024),np.float32)
        args=dict(view_ids=('one',),sae_params=None,roles=self.roles,
                  visual_state=self.state,scene_mean=self.mean,scene_V=self.V,
                  encode_rows_fn=encode,view_solve_fn=solve)
        prior=(torch.get_float32_matmul_precision(),
               torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32)
        with patch.object(bridge,'_canonical',return_value=(wrapped,None,make_batch,None)):
            score_from_aligned_patches(patches,**args)
            self.assertEqual(seen,[('pool','high',True,True),
                                   ('encode','highest',False,False),
                                   ('solve','highest',False,False)])
            self.assertEqual((torch.get_float32_matmul_precision(),
                torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32),prior)
            def fail(*_args,**_kwargs):
                raise RuntimeError('generated encoder refusal')
            with self.assertRaisesRegex(RuntimeError,'generated encoder refusal'):
                score_from_aligned_patches(patches,**dict(args,encode_rows_fn=fail))
            self.assertEqual((torch.get_float32_matmul_precision(),
                torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32),prior)


if __name__=='__main__':unittest.main()
