"""Small exact tests of the scientific estimand and checkpoint identity."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.one_off.visual_tolerance_recurrence_20261013 import (
    Reference, squared_distances, reduce_affinity, score_profiles,
    nested_indices, verify_checkpoint, sha, writez, writej, cuda_score)


def metadata(ids, xy=None, groups=None, sources=None):
    n=len(ids)
    if xy is None: xy=np.column_stack([np.arange(n)*100000.,np.zeros(n)])
    return pd.DataFrame(dict(capture_id=ids,capture_e=np.asarray(xy)[:,0],capture_n=np.asarray(xy)[:,1],
        group_id=ids if groups is None else groups,source_code=np.zeros(n,np.int8) if sources is None else sources))


class AffinityTests(unittest.TestCase):
    def test_half_similarity_radius_and_equal_capture_denominator(self):
        ref=Reference(np.array([[0.,0.],[1.,0.],[2.,0.]],np.float32),metadata([10,11,12]))
        q=metadata([100],[[0.,0.]])
        d=squared_distances(np.array([[0.,0.]],np.float32),ref)
        got=reduce_affinity(d,q,ref,[1.],radii=[100000.,200000.,300000.])
        np.testing.assert_array_equal(got['eligible_ref_counts'],[[2,1,0]])
        np.testing.assert_allclose(got['affinity'][0,0,:2],[(.5+.0625)/2,.0625])
        self.assertTrue(np.isnan(got['affinity'][0,0,2]))
        self.assertTrue(np.isnan(got['mc_se'][0,0,1]))
        self.assertAlmostEqual(float(got['ess'][0,0,0]),(.5+.0625)**2/(.5**2+.0625**2),places=6)
        expected_se=np.std([.5,.0625],ddof=1)/np.sqrt(2)
        self.assertAlmostEqual(float(got['mc_se'][0,0,0]),expected_se,places=6)

    def test_known_group_self_and_family_exclusions(self):
        ref=Reference(np.zeros((4,2),np.float32),metadata([1,2,3,4],groups=[7,7,-1,-1],sources=[1,7,0,3]))
        query=metadata([1,3],[[0,0],[0,0]],groups=[7,-1],sources=[1,0])
        d=squared_distances(np.zeros((2,2),np.float32),ref)
        primary=reduce_affinity(d,query,ref,[1.],radii=[0.])
        np.testing.assert_array_equal(primary['eligible_ref_counts'][:,0],[2,3])
        cross=reduce_affinity(d,query,ref,[1.],radii=[0.],cross_family=True)
        np.testing.assert_array_equal(cross['eligible_ref_counts'][:,0],[2,3])
        include=reduce_affinity(d,query,ref,[1.],radii=[0.],exclude_group=False)
        np.testing.assert_array_equal(include['eligible_ref_counts'][:,0],[3,3])

    def test_full_dimension_geometry_translation_and_monotonic_tolerance(self):
        rng=np.random.default_rng(4);r=rng.normal(size=(9,2112)).astype(np.float32)
        q=rng.normal(size=(4,2112)).astype(np.float32)
        reference=Reference(r,metadata(np.arange(10,19)))
        d=squared_distances(q,reference)
        exact=np.array([[np.square(a.astype('f8')-b).sum() for b in r] for a in q])
        np.testing.assert_allclose(d,exact,rtol=2e-6,atol=2e-6)
        out=score_profiles(q,metadata(np.arange(4)),reference,[20,40,80],block=2,radii=[0.])
        self.assertTrue(np.all(np.diff(out['affinity'],axis=1)>=0))
        one=score_profiles(q,metadata(np.arange(4)),reference,[20,40,80],block=4,radii=[0.])
        for key in out: np.testing.assert_allclose(out[key],one[key],rtol=1e-6,atol=1e-6)
        # A coordinate outside an arbitrary first32 projection changes similarity.
        z=np.zeros((1,2112),np.float32);z[0,-1]=1
        rr=Reference(np.zeros((1,2112),np.float32),metadata([10]))
        self.assertEqual(float(squared_distances(z,rr)[0,0]),1.)

    def test_weighted_geographic_rms_is_pairwise_spread(self):
        ref=Reference(np.zeros((2,2),np.float32),metadata([10,11],[[0.,0.],[100000.,0.]]))
        q=metadata([1],[[200000.,0.]])
        out=reduce_affinity(np.zeros((1,2),np.float32),q,ref,[1.],radii=[0.])
        self.assertAlmostEqual(float(out['geographic_rms_km'][0,0]),100/np.sqrt(2),places=5)
        # Uniform visual affinity gives full ESS and zero ordinary MC error.
        self.assertEqual(float(out['ess'][0,0,0]),2.)
        self.assertEqual(float(out['mc_se'][0,0,0]),0.)

    def test_reference_hash_nesting_and_checkpoint_integrity(self):
        m=metadata(np.arange(32));a=nested_indices(m,8);b=nested_indices(m,16)
        np.testing.assert_array_equal(a,b[:8])
        shuffled=m.sample(frac=1,random_state=3).reset_index(drop=True)
        np.testing.assert_array_equal(m.iloc[a].capture_id,shuffled.iloc[nested_indices(shuffled,8)].capture_id)
        with tempfile.TemporaryDirectory() as directory:
            target=Path(directory)/'part.npz';receipt=target.with_suffix('.json');ids=np.array([1,3],np.int64)
            writez(target,capture_id=ids,affinity=np.array([.2,np.nan],np.float32),in_swiss_domain=np.array([True,False]))
            writej(receipt,dict(identity_hash='x',sha256=sha(target),rows=2,
                   capture_ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest()))
            self.assertEqual(verify_checkpoint(target,receipt,'x',ids)['rows'],2)
            with self.assertRaises(ValueError): verify_checkpoint(target,receipt,'changed',ids)
            with self.assertRaises(ValueError): verify_checkpoint(target,receipt,'x',np.array([1,4],np.int64))
            with np.load(target) as z:self.assertTrue(np.isnan(z['affinity'][1]))
            target.write_bytes(b'changed')
            with self.assertRaises(ValueError):verify_checkpoint(target,receipt,'x',ids)

    def test_tensor_backend_formula_matches_numpy_without_requiring_gpu(self):
        rng=np.random.default_rng(73)
        ref=Reference(rng.normal(size=(8,16)).astype(np.float32),metadata(np.arange(10,18)))
        q=rng.normal(size=(3,16)).astype(np.float32);m=metadata([1,2,3])
        numpy=score_profiles(q,m,ref,[1.,4.,10.])
        tensor=cuda_score(q,m,ref,[1.,4.,10.],device='cpu')
        for k in numpy:np.testing.assert_allclose(numpy[k],tensor[k],rtol=1e-5,atol=1e-5,equal_nan=True)


if __name__=='__main__':
    with threadpool_limits(limits=2):unittest.main()
