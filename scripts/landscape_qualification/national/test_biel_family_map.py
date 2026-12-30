"""Actual-source replay checks for the retained first-two-parent Biel fixture."""
from __future__ import annotations

import json
from pathlib import Path
import unittest

import numpy as np

from scripts.landscape_qualification.national.biel_family_map import (
    DEFAULT_OUT, DECLARED_AREA, compact_local, geometry33, kernel_distances, SLOTS,
)


class BielFamilyFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root=Path(DEFAULT_OUT)
        cls.manifest=json.loads((cls.root/'manifest.json').read_text())
        cls.local=json.loads((cls.root/'local.json').read_text())
        cls.pair=json.loads((cls.root/'pair.json').read_text())
        cls.raw=np.load(cls.root/'raw_packet.npz',allow_pickle=False)

    @classmethod
    def tearDownClass(cls):
        cls.raw.close()

    def test_bindings_and_source_precision(self):
        self.assertEqual(self.manifest['status'],'complete')
        self.assertEqual(self.manifest['parent_count'],2)
        self.assertEqual(self.manifest['face_count'],8)
        self.assertEqual([r['slot_name'] for r in self.manifest['source_faces']],list(SLOTS)*2)
        self.assertEqual(self.raw['al_q'].dtype,np.dtype('int8'))
        self.assertEqual(self.raw['al_s'].dtype,np.dtype('float16'))
        self.assertEqual(self.raw['biel_atom_values'].dtype,np.dtype('float16'))
        self.assertEqual(self.raw['biel_atom_ids'].shape,(8,1089,64))
        self.assertEqual(self.manifest['source']['assets_sha256'],
                         'c2b1cdbeaa837127eadd18fe525d17b13d3899feddda61606d0e68ed3f3a6b20')
        for r in self.manifest['source_faces']:
            self.assertTrue(r['archive']['selected_members'])
            self.assertIn('selected member CRC',r['archive']['verification'])

    def test_physical_axes_and_derived_grid(self):
        phi,lat,area,err=geometry33()
        self.assertLess(err,1e-14)
        self.assertAlmostEqual(float(area.sum()),DECLARED_AREA,places=10)
        self.assertGreater(phi[0],0)
        self.assertLess(phi[32],0)
        self.assertGreater(lat[0],0)
        self.assertLess(lat[32*33],0)
        center=16*33+16
        np.testing.assert_allclose(np.mod(phi[center+1089::1089]-phi[center],2*np.pi),
                                   np.array([np.pi/2,np.pi,3*np.pi/2]),atol=1e-14)
        grid=self.raw['pos'][0]
        self.assertAlmostEqual(float(grid[0,0]),0)
        self.assertAlmostEqual(float(grid[-1,0]),1)
        self.assertAlmostEqual(float(grid[-1,1]),1)
        self.assertEqual(int((self.raw['support33'][0]>=.5).sum()),
                         int(self.raw['e_cell'][0].sum()))

    def test_selected_dense_and_sparse_moment_oracles(self):
        phi,lat,area,_=geometry33()
        z=np.load(self.root/'moments_0.npz',allow_pickle=False)
        support=self.raw['support33'][:4].reshape(-1)
        e=self.raw['e_cell'][:4].reshape(-1).astype(bool)
        weight=area*support
        total=float(weight[e].sum())
        q=self.raw['al_q'][:4].reshape(-1,1024)
        s=self.raw['al_s'][:4].reshape(-1)
        # Independent scalar-channel calculation, using the saved source
        # product precision and the declared observed-area denominator.
        values=q[e,0].astype(np.float32)*s[e].astype(np.float32)
        expected=np.sum(values.astype(np.float64)*weight[e])/total
        self.assertAlmostEqual(float(z['dense'][0,0,0].real),expected,places=13)
        ids=self.raw['biel_atom_ids'][:4].reshape(-1,64)
        act=self.raw['biel_atom_values'][:4].reshape(-1,64)
        atom=int(ids[e][0,np.flatnonzero(act[e][0]>0)[0]])
        selected=(ids==atom)&(act>0)
        per_cell=np.sum(np.where(selected,act.astype(np.float32),0),axis=1,dtype=np.float64)
        expected_atom=np.sum(per_cell[e]*weight[e])/total
        self.assertAlmostEqual(float(z['sparse'][atom,0,0].real),expected_atom,places=13)
        self.assertAlmostEqual(total/self.local[0]['support']['support_area_sr'],1,places=13)
        self.assertLess(abs(z['dense'][0,0,0].imag),1e-14)
        self.assertLess(abs(z['sparse'][atom,0,0].imag),1e-14)
        z.close()

    def test_pair_kernel_and_phase_invariance(self):
        a=np.load(self.root/'moments_0.npz',allow_pickle=False)
        b=np.load(self.root/'moments_1.npz',allow_pickle=False)
        for family in ('dense','sparse'):
            x,y=a[family],b[family]
            m0=float(np.vdot(x[:,:,0]-y[:,:,0],x[:,:,0]-y[:,:,0]).real)
            self.assertAlmostEqual(m0,self.pair[f'{family}_content_sq'],places=11)
            k2,k3=kernel_distances(x,y)
            np.testing.assert_allclose((k2,k3),self.pair[f'{family}_configuration_k2_k3_sq'],rtol=1e-11,atol=1e-12)
            turned=y.copy()
            turned[:,:,1]*=np.exp(-.37j)
            turned[:,:,2]*=np.exp(-.74j)
            np.testing.assert_allclose(kernel_distances(x,turned),(k2,k3),rtol=1e-10,atol=1e-12)
        a.close();b.close()

    def test_attention_and_relation_categories(self):
        for parent in self.local:
            self.assertEqual(len(parent['face_local']),4)
            cls,support,compact=compact_local(parent['face_local'])
            self.assertEqual(cls.shape,(4,16,3,3))
            self.assertEqual(support.shape,(3,3))
            self.assertEqual(len(compact),4)
            expected=sum(face['attention_support_area_sr'] for face in parent['face_local'])/DECLARED_AREA
            self.assertAlmostEqual(float(support[0,0].real),expected,places=12)
            self.assertAlmostEqual(float(support[0,0].imag),0,places=12)
            for face in parent['face_local']:
                self.assertAlmostEqual(face['attention_support_moments_real'][0][0],
                                       face['attention_support_area_sr']/DECLARED_AREA,places=13)
                self.assertAlmostEqual(face['attention_support_moments_imag'][0][0],0,places=13)
                self.assertEqual([x['layer'] for x in face['layers']],[6,12,18,24])
                for layer in face['layers']:
                    self.assertEqual(layer['head_count'],16)
                    self.assertEqual(layer['cross_face_attention'],'unmeasured')
                    self.assertEqual(len(layer['part_counts']),8)
                rel=face['relations']
                self.assertEqual(rel['pairs_total'],56)
                self.assertEqual(sum(rel['depth_counts'].values()),rel['pairs_present'])
                self.assertEqual(sum(rel['occlusion_counts'].values()),rel['pairs_present'])
                self.assertEqual(sum(rel['touch_counts'].values()),rel['pairs_present'])
                self.assertEqual(rel['cross_face_edges'],'unmeasured')


if __name__=='__main__':unittest.main()
