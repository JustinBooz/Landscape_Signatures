"""Generated-only true-layer pooling parity and refusal tests."""
from io import BytesIO
import hashlib
import unittest

import numpy as np

from true_layer_pooling import EXCLUDED, LAYERS, PARTS, PATCHES, WIDTH, pool_forward


def fixture():
    labels=np.full((4,PATCHES),EXCLUDED,dtype=np.uint8)
    for i in range(4):
        labels[i,:16]=np.array([(j+i)%3 for j in range(16)],dtype=np.uint8)
    counts=np.stack([np.count_nonzero(labels==j,axis=1) for j in range(PARTS)],axis=1).astype(np.uint16)
    base=np.arange(PATCHES,dtype=np.float32)[:,None]*0.001+np.arange(WIDTH,dtype=np.float32)[None,:]*0.00001
    tokens={layer:(base+float(layer)*0.1)[None].copy() for layer in LAYERS}
    output={'tokens':tokens,'pt_raw':tokens[24].copy(),'hook_rel_err':{layer:0. for layer in LAYERS}}
    return output,labels,counts


class PoolingTest(unittest.TestCase):
    def test_independent_gather_mean_layer_distinction_and_empty_status(self):
        output,labels,counts=fixture()
        early=np.zeros((4,PARTS),bool);early[:,3]=True
        result=pool_forward(output,labels,counts,early_stopped=early)
        self.assertEqual(result['part_means'].dtype,np.float32)
        self.assertEqual(result['part_means'].shape,(4,PARTS,WIDTH))
        for i,layer in enumerate(LAYERS):
            patch=output['tokens'][layer][0]
            for part in range(3):
                expected=np.array([sum(float(patch[j,d]) for j in range(PATCHES) if labels[i,j]==part)/counts[i,part]
                                   for d in range(WIDTH)],dtype=np.float32)
                np.testing.assert_array_equal(result['part_means'][i,part],expected)
            self.assertEqual(result['part_status'][i,3],'early_stopped')
            self.assertEqual(result['part_status'][i,4],'empty_unknown')
            self.assertTrue(np.isnan(result['part_means'][i,3:]).all())
            self.assertEqual(result['excluded_patch_counts'][i],PATCHES-16)
        self.assertFalse(np.array_equal(result['part_means'][0,0],result['part_means'][1,0]))
        np.testing.assert_array_equal(result['counts'],counts)
        np.testing.assert_array_equal(result['valid'],counts>0)
    def test_support_and_count_refusals(self):
        output,labels,counts=fixture()
        bad=counts.copy();bad[0,0]+=1
        with self.assertRaisesRegex(ValueError,'counts disagree'):
            pool_forward(output,labels,bad)
        signed=labels.astype(np.int16);signed[0,0]=-1
        matching=counts.copy();matching[0,int(labels[0,0])]-=1
        with self.assertRaisesRegex(ValueError,'Unknown part label'):
            pool_forward(output,signed,matching)
        bad=labels.copy();bad[1,20]=0
        with self.assertRaisesRegex(ValueError,'Inconsistent'):
            pool_forward(output,bad,counts)
        bad=labels.copy();bad[:,:]=EXCLUDED;bad[:,:7]=0
        c=np.zeros_like(counts);c[:,0]=7
        with self.assertRaisesRegex(ValueError,'insufficient'):
            pool_forward(output,bad,c)
        early=np.zeros((4,PARTS),bool);early[0,0]=True
        with self.assertRaisesRegex(ValueError,'conflicts'):
            pool_forward(output,labels,counts,early_stopped=early)
    def test_missing_nonfinite_and_final_raw_refusals(self):
        output,labels,counts=fixture()
        del output['tokens'][12]
        with self.assertRaisesRegex(ValueError,'Missing or unregistered layer'):
            pool_forward(output,labels,counts)
        output,labels,counts=fixture()
        output['tokens'][18][0,0,0]=np.nan
        with self.assertRaisesRegex(ValueError,'Invalid intermediate'):
            pool_forward(output,labels,counts)
        output,labels,counts=fixture()
        output['pt_raw'][0,0,0]+=1
        with self.assertRaisesRegex(ValueError,'Block 24'):
            pool_forward(output,labels,counts)
        output,labels,counts=fixture()
        output['hook_rel_err'][6]=1e-4
        with self.assertRaisesRegex(ValueError,'hook'):
            pool_forward(output,labels,counts)
    def test_no_model_invocation_and_lossless_array_roundtrip(self):
        output,labels,counts=fixture()
        class CompletedTensor:
            def __init__(self,array): self.array=array
            def detach(self): return self
            def cpu(self): return self
            def numpy(self): return self.array
        class Forbidden:
            def forward(self,*args,**kwargs):
                raise AssertionError('model must not be invoked')
        output['tokens']={layer:CompletedTensor(value) for layer,value in output['tokens'].items()}
        output['pt_raw']=CompletedTensor(output['pt_raw'])
        output['unrelated_model']=Forbidden()
        result=pool_forward(output,labels,counts)
        selected={k:result[k] for k in ('layers','part_means','counts','valid','part_status','excluded_mask','excluded_patch_counts','hook_rel_err')}
        buf=BytesIO();np.savez(buf,**selected)
        raw=buf.getvalue();hash_before=hashlib.sha256(raw).hexdigest()
        with np.load(BytesIO(raw),allow_pickle=False) as readback:
            self.assertEqual(set(readback.files),set(selected))
            for key,value in selected.items():
                np.testing.assert_array_equal(readback[key],value,strict=True)
        self.assertEqual(hashlib.sha256(raw).hexdigest(),hash_before)


if __name__=='__main__': unittest.main()
