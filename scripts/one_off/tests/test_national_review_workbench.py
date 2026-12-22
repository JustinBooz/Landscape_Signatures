"""Independent known-answer checks for the photographic nomination instrument."""
import sys
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from national_review_workbench import block_distances, eligibility, choose_contrast, rank_order, dispersion, validate_parameters

class ReviewTests(unittest.TestCase):
    def test_rotated_distance_decomposition_and_duplicates(self):
        rng=np.random.default_rng(9)
        v,_=np.linalg.qr(rng.normal(size=(7,7)))
        theta=rng.normal(size=(12,7));x=theta@v
        x[1]=x[0]
        cfg=x@v[4:,:].T
        full,content,config=block_distances(x,x[0],cfg,cfg[0])
        exact=x@v.T
        np.testing.assert_allclose(content,((exact[:,:4]-exact[0,:4])**2).sum(1),atol=1e-12)
        np.testing.assert_allclose(config,((exact[:,4:]-exact[0,4:])**2).sum(1),atol=1e-12)
        self.assertEqual(full[1],0.)
        np.testing.assert_allclose(full,content+config,atol=1e-12)

    def test_invalid_projection_rejected(self):
        with self.assertRaises(ValueError):
            block_distances(np.zeros((2,2)),np.zeros(2),np.ones((2,1)),np.zeros(1))

    def test_exclusions_and_explicit_diagnostics(self):
        m=pd.DataFrame(dict(capture_id=[1,2,3,4,5],group_id=[20,20,-1,21,22],
            n_supported_views=[1,1,1,4,1],source_code=[1,6,6,0,0],capture_e=[0,0,30000,50000,70000],capture_n=[0]*5))
        q=dict(capture_id=1,group_id=20,supported_views=1,source_code=1,e=0,n=0)
        mask,_,_=eligibility(m,q)
        self.assertEqual(np.flatnonzero(mask).tolist(),[2,4])
        same,_,_=eligibility(m,q,source='same')
        self.assertEqual(np.flatnonzero(same).tolist(),[2]) # Mapillary subtypes grouped
        other,_,_=eligibility(m,q,source='different',view='all',min_km=60)
        self.assertEqual(np.flatnonzero(other).tolist(),[4])
        q['group_id']=-1
        unknown,_,_=eligibility(m,q)
        self.assertTrue(unknown[2]) # unknown != known independence, but not excluded

    def test_rank_ties_and_contrast_definition(self):
        ids=np.array([9,2,3,4]);near=np.array([1,1,2,9]);far=np.array([3,5,8,10])
        np.testing.assert_array_equal(rank_order(near,ids),[1,0,2,3])
        chosen,count=choose_contrast(near,far,ids,.5)
        self.assertEqual(count,2);np.testing.assert_array_equal(chosen,[1,0])
        empty,count=choose_contrast(np.array([]),np.array([]),np.array([]),.01)
        self.assertEqual(count,0);self.assertEqual(len(empty),0)

    def test_dispersion_group_weighting_and_no_diagonal(self):
        m=pd.DataFrame(dict(capture_id=[1,2,3],group_id=[7,7,9],capture_e=[0,0,30000],capture_n=[0,0,0]))
        self.assertEqual(dispersion(m),.5) # half weight each group, ordered cross pairs
        m['group_id']=-1
        self.assertAlmostEqual(dispersion(m),4/9)
        self.assertIsNone(dispersion(m.iloc[:1]))

    def test_parameter_rejection(self):
        for kwargs in ({'min_km':float('nan')},{'near_fraction':.5},{'source':'hidden'},{'capture_id':-1}):
            p=dict(capture_id=2,source='all',view='same',min_km=0,near_fraction=.01);p.update(kwargs)
            with self.assertRaises(ValueError): validate_parameters(**p)

if __name__=='__main__':unittest.main()
