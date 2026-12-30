"""CPU contract checks for the physical crop-phase driver; no model inference."""
import math
import unittest

import numpy as np

from scripts.landscape_qualification.national.broadening_b_projection import projection_map, render
from scripts.landscape_qualification.national.step9_crop_phase import (
    BAND, SENSITIVITY_BAND, band_area, dense_moments, gram_distances,
    ray_grid, separate_blocks, source_manifest, sparse_moments,
)


class CropPhaseTests(unittest.TestCase):
    def test_fixed_exposed_population(self):
        _, groups, digest = source_manifest()
        self.assertEqual(len(groups), 12)
        self.assertEqual(len({i['capture_key'] for _,items in groups for i in items}),48)
        self.assertEqual(len(digest),64)
        self.assertEqual({q['matched_width'] for q,_ in groups},{1024,1664})

    def test_renderer_centers_sign_and_band_area(self):
        side=518
        _,_,lon,lat=projection_map(1024,512,side,22.5)
        for row,col in ((0,side//2),(side-1,side//2),(side//2,0),
                        (side//2,side-1),(side//2-1,side//2-1)):
            u=2*(col+.5)/side-1
            v=1-2*(row+.5)/side
            expected_lon=math.radians(22.5)+math.atan(u)
            expected_lat=math.atan2(v,math.hypot(1,u))
            self.assertAlmostEqual(lon[row,col],expected_lon,places=13)
            self.assertAlmostEqual(lat[row,col],expected_lat,places=13)
        self.assertGreater(lat[0,side//2],0)
        self.assertLess(lat[-1,side//2],0)
        self.assertLess(lon[side//2,0],lon[side//2,-1])
        for band in (BAND,SENSITIVITY_BAND):
            for n in (8,33):
                phi,elev,area=ray_grid(n,22.5,band)
                self.assertEqual(len(phi),4*n*n)
                self.assertAlmostEqual(area.sum(),band_area(band),places=10)
                self.assertGreater(elev[0],0)
                self.assertLess(elev[n*n-1],0)
                self.assertGreater(phi[n-1],phi[0])
                self.assertAlmostEqual(phi[n*n]-phi[0],math.pi/2,places=12)

    def test_phase_90_matches_cyclic_face_pixels(self):
        rng=np.random.default_rng(27)
        rgb=rng.integers(0,256,size=(64,128,3),dtype=np.uint8)
        mask=np.ones((64,128),bool)
        a,sa,_=render(rgb,mask,96,90)
        b,sb,_=render(rgb,mask,96,90)
        np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(sa,sb)
        # A one-quarter source roll plus matching yaw returns the same rays.
        c,sc,_=render(np.roll(rgb,32,axis=1),mask,96,90)
        base,_,_=render(rgb,mask,96,0)
        np.testing.assert_array_equal(c,base)
        np.testing.assert_array_equal(sc,sa)

    def test_sparse_matches_dense_and_invariant_kernels(self):
        rng=np.random.default_rng(28)
        field=rng.uniform(size=(256,4))
        field[field<.5]=0
        ids=np.broadcast_to(np.arange(4),(256,4)).copy()
        mask=rng.random(256)>.15
        a=dense_moments(field,mask,8,0)
        b=sparse_moments(ids,field,mask,0,channels=4)
        np.testing.assert_allclose(a,b,rtol=0,atol=1e-12)
        c=dense_moments(field,mask,8,22.5)
        k=gram_distances(a,c)
        self.assertAlmostEqual(k['K2']['distance_squared'],0,places=10)
        self.assertAlmostEqual(k['K3']['distance_squared'],0,places=10)

    def test_zero_support_is_undefined(self):
        with self.assertRaises(ValueError):
            dense_moments(np.zeros((256,1)),np.zeros(256,bool),8,0)

    def test_unit_features_direct_normalization(self):
        a=np.zeros((1,3,3),np.complex128)
        b=np.zeros_like(a)
        a[0,0,0]=1e-20
        b[0,0,0]=9e-20
        a[0,1,0]=1e-20
        b[0,1,0]=-3e-20
        b[0,2,0]=5e-20
        unit=separate_blocks(a,b)['unit_features']
        self.assertAlmostEqual(unit['content'],0,places=12)
        self.assertAlmostEqual(unit['vertical_l1'],4,places=12)
        self.assertIsNone(unit['vertical_l2'])


if __name__=='__main__':unittest.main()
