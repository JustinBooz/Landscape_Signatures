"""Small exact multi-view and crash-replay checks for native Task 13 reducer."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import native_scale_run as mod


class NativeScaleTests(unittest.TestCase):
    def test_shared_dino_order_even_when_variant_rows_differ(self):
        r={'capture_id':np.array([10,11,12]),
           'offsets':np.array([0,2,3,5]),
           'row_7b_v2':np.array([50,30,7,20,40]),
           'row_aim_v2':np.array([1,2,90,3,4])}
        np.testing.assert_array_equal(mod.capture_order(r),[1,2,0])

    def test_capture_means_use_all_views_without_renormalizing(self):
        bank=np.array([[1,0],[0,1],[1,1],[2,0]],dtype=np.float16)
        rows=np.array([1,0,2,3],dtype=np.int64)
        result,digest,nbytes,fixture=mod.capture_means(bank,rows,np.array([2,4]))
        np.testing.assert_array_equal(result,np.array([[.5,.5],[1.5,.5]]))
        np.testing.assert_array_equal(fixture['raw_views'],bank[rows])
        np.testing.assert_array_equal(fixture['means'],result)
        self.assertEqual(nbytes,16)
        self.assertEqual(len(digest),64)

    def test_zero_individual_view_fails(self):
        bank=np.array([[1,0],[0,0],[0,1]],dtype=np.float16)
        with self.assertRaisesRegex(ValueError,'Zero admitted native view'):
            mod.capture_means(bank,np.array([0,1,2]),np.array([2,3]))

    def test_crossbatch_fixture_retains_complete_group(self):
        r={'capture_id':np.arange(6)+100,
           'offsets':np.array([0,2,3,5,6,8,9]),
           'n_views':np.array([2,1,2,1,2,1])}
        row=np.arange(9)+200
        q0=np.array([2,0,1]); q1=np.array([4,3,5])
        g0=np.array([7,7,8]); g1=np.array([7,8,7])
        x0=np.array([[2.,2.],[1.,1.],[9.,9.]])
        x1=np.array([[4.,4.],[8.,8.],[6.,6.]])
        a=mod.crossbatch_fixture(r,q0,g0,7,x0,row,12345)
        b=mod.crossbatch_fixture(r,q1,g1,7,x1,row,12345)
        np.testing.assert_array_equal(a['capture_id'],[102,100])
        np.testing.assert_array_equal(a['view_offsets'],[0,2,4])
        np.testing.assert_array_equal(a['native_rows'],[203,204,200,201])
        np.testing.assert_array_equal(b['capture_id'],[104,105])
        np.testing.assert_array_equal(b['view_offsets'],[0,2,3])
        self.assertEqual(len(a['capture_mean'])+len(b['capture_mean']),4)
        all_means=np.vstack((a['capture_mean'],b['capture_mean']))
        ga,na,ma,sa=mod.moments(a['capture_mean'].copy(),np.full(2,7))
        gb,nb,mb,sb=mod.moments(b['capture_mean'].copy(),np.full(2,7))
        n,m,s=mod.merge(na,ma,sa,nb,mb,sb)
        self.assertEqual(n[0],4)
        np.testing.assert_allclose(m[0],all_means.mean(0))
        np.testing.assert_allclose(s[0],((all_means-all_means.mean(0))**2).sum(0))

    def test_cross_batch_group_and_global_moments(self):
        first=np.array([[1.,2.],[2.,0.],[4.,3.]])
        second=np.array([[8.,4.],[5.,7.]])
        labels1=np.array([2,3,2])
        labels2=np.array([2,3])
        n=np.zeros(4,dtype=np.int64)
        mean=np.zeros((4,2))
        m2=np.zeros((4,2))
        for x,labels in ((first,labels1),(second,labels2)):
            g,bn,bm,bs=mod.moments(x.copy(),labels)
            n[g],mean[g],m2[g]=mod.merge(n[g],mean[g],m2[g],bn,bm,bs)
        for g in (2,3):
            x=np.concatenate([first[labels1==g],second[labels2==g]])
            self.assertEqual(n[g],len(x))
            np.testing.assert_allclose(mean[g],x.mean(axis=0))
            np.testing.assert_allclose(m2[g],((x-x.mean(axis=0))**2).sum(axis=0))
        all_x=np.vstack((first,second))
        gn,gm,gs=mod.merge(np.int64(0),np.zeros(2),np.zeros(2),
                           np.int64(3),first.mean(0),((first-first.mean(0))**2).sum(0))
        gn,gm,gs=mod.merge(gn,gm,gs,np.int64(2),second.mean(0),
                           ((second-second.mean(0))**2).sum(0))
        self.assertEqual(gn,5)
        np.testing.assert_allclose(gm,all_x.mean(0))
        np.testing.assert_allclose(gs,((all_x-all_x.mean(0))**2).sum(0))

    def test_postimage_replay_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            work=Path(tmp)/'work'; receipts=Path(tmp)/'receipts'
            work.mkdir(); receipts.mkdir()
            for name,shape,dtype in [('mean',(3,2),np.float64),('m2',(3,2),np.float64),('n',(3,),np.int64)]:
                a=np.lib.format.open_memmap(work/f'{name}.npy',mode='w+',dtype=dtype,shape=shape)
                a[:]=0; a.flush(); del a
            m=np.load(work/'mean.npy',mmap_mode='r+')
            s=np.load(work/'m2.npy',mmap_mode='r+')
            n=np.load(work/'n.npy',mmap_mode='r+')
            state={'next_batch':1,'global_n':2}
            receipt={'batch':0,'captures':2}
            digest=mod.save_npz(work/'postimage.npz',group_index=np.array([1]),
                  n=np.array([2]),mean=np.array([[3.,4.]]),m2=np.array([[2.,8.]]),
                  state_json=np.frombuffer(json.dumps(state).encode(),dtype=np.uint8),
                  receipt_json=np.frombuffer(json.dumps(receipt).encode(),dtype=np.uint8))
            with self.assertRaisesRegex(IOError,'Journal digest receipt missing'):
                mod.apply_postimage(work,receipts,m,s,n)
            self.assertFalse((work/'progress.json').exists())
            np.testing.assert_array_equal(m[1],[0.,0.])
            mod.save_json(receipts/'batch_0000_journal.json',{'sha256':digest})
            # Simulate process death after modifying one output but before checkpoint.
            m[1]=[999,999]; m.flush()
            restored=mod.apply_postimage(work,receipts,m,s,n)
            self.assertEqual(restored,state)
            np.testing.assert_array_equal(m[1],[3.,4.])
            np.testing.assert_array_equal(s[1],[2.,8.])
            self.assertEqual(n[1],2)
            self.assertFalse((work/'postimage.npz').exists())
            self.assertEqual(json.loads((work/'progress.json').read_text()),state)
            # A committed batch is skipped by the next batch index.
            self.assertEqual(restored['next_batch'],1)


if __name__=='__main__':
    unittest.main()
