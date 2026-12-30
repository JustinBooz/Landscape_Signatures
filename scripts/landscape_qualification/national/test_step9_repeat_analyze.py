"""Synthetic checks for endpoint, full K2 feature map and metadata matching."""
import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

import step9_repeat_analyze as analysis
from step9_repeat_analyze import (ArrayStore, KernelStream, constrained_controls,
                                  graph_pairs, greedy_pairs, moment_kernel,
                                  quartet_stats, quartets)


def explicit_k2(a):
    return np.concatenate([np.outer(a[:,:,m].ravel(),np.conjugate(a[:,:,m].ravel())).ravel()
                           for m in (1,2)])


class EndpointTest(unittest.TestCase):
    def test_full_implicit_endpoint_and_distances(self):
        rng=np.random.default_rng(20261230)
        moments=rng.normal(size=(4,3,3,3))+1j*rng.normal(size=(4,3,3,3))
        features=np.stack([explicit_k2(a) for a in moments])
        k=lambda i,j:moment_kernel(moments[i],moments[j],'K2')
        result=quartet_stats(k,0,1,2,3)
        contrast_early=features[0]-features[1]
        contrast_late=features[2]-features[3]
        self.assertAlmostEqual(result['C'],float(np.vdot(contrast_early,contrast_late).real),places=9)
        self.assertAlmostEqual(result['same_place_cross_visit_distance'],
                               float((np.sum(abs(features[0]-features[2])**2)+
                                      np.sum(abs(features[1]-features[3])**2))/2),places=9)
        self.assertAlmostEqual(result['same_visit_between_place_distance'],
                               float((np.sum(abs(features[0]-features[1])**2)+
                                      np.sum(abs(features[2]-features[3])**2))/2),places=9)
        self.assertAlmostEqual(result['cross_visit_between_place_distance'],
                               float((np.sum(abs(features[0]-features[3])**2)+
                                      np.sum(abs(features[1]-features[2])**2))/2),places=9)

    def test_sparse_geometry_and_capture_disjoint_greedy(self):
        pairs=[{'pair_id':'a','place_id':'A','early_key':'google:e0','late_key':'google:l0',
                'midpoint_EN':[0,0],'offset_m':1,'dependency_group':'g0'},
               {'pair_id':'b','place_id':'B','early_key':'google:e1','late_key':'google:l1',
                'midpoint_EN':[200,0],'offset_m':2,'dependency_group':'g1'},
               {'pair_id':'c','place_id':'C','early_key':'google:e0','late_key':'google:l2',
                'midpoint_EN':[400,0],'offset_m':3,'dependency_group':'g2'},
               {'pair_id':'d','place_id':'D','early_key':'google:e3','late_key':'google:l3',
                'midpoint_EN':[900,0],'offset_m':4,'dependency_group':'g3'}]
        self.assertEqual([(i,j) for i,j,_ in graph_pairs(pairs)],[(0,1),(0,2),(1,2),(2,3)])
        self.assertEqual([p['pair_id'] for p in greedy_pairs(pairs)],['a','b','d'])
        self.assertEqual([(q['pair_a'],q['pair_b']) for q in quartets(greedy_pairs(pairs))],[('a','b')])
        control=constrained_controls(greedy_pairs(pairs),quartets(greedy_pairs(pairs)),'synthetic')
        self.assertEqual(control['status'],'unrun')

    def test_constrained_assignments_are_frozen_and_geometric(self):
        angles=np.arange(6)*2*np.pi/6
        pairs=[{'pair_id':f'p{i}','place_id':f'P{i}',
                'early_key':f'google:e{i}','late_key':f'google:l{i}',
                'midpoint_EN':[150*float(np.cos(a)),150*float(np.sin(a))],
                'offset_m':1,'dependency_group':f'g{i}'} for i,a in enumerate(angles)]
        observed=quartets(pairs)
        first=constrained_controls(pairs,observed,'six-place-synthetic')
        second=constrained_controls(pairs,observed,'six-place-synthetic')
        self.assertEqual(first,second)
        self.assertEqual(first['status'],'frozen')
        self.assertEqual(len(first['draws']),99)
        by_place={p['place_id']:p for p in pairs}
        for draw in first['draws']:
            assignment=dict(zip(first['place_ids'],draw['assignment_place_ids']))
            self.assertEqual(len(set(assignment.values())),6)
            for place,other in assignment.items():
                d=np.linalg.norm(np.array(by_place[place]['midpoint_EN'])-
                                 np.array(by_place[other]['midpoint_EN']))
                self.assertGreaterEqual(d,100)
                self.assertLessEqual(d,500)
            for a,b in draw['retained_pair_id_pairs']:
                i,j=int(a[1:]),int(b[1:])
                si,sj=assignment[f'P{i}'],assignment[f'P{j}']
                self.assertNotIn(si,(f'P{i}',f'P{j}'))
                self.assertNotIn(sj,(f'P{i}',f'P{j}'))
                d=np.linalg.norm(np.array(by_place[si]['midpoint_EN'])-
                                 np.array(by_place[sj]['midpoint_EN']))
                self.assertGreaterEqual(d,100)
                self.assertLessEqual(d,500)

    def test_negative_distance_and_zero_unit_norm_fail(self):
        invalid=lambda a,b:1.0 if a==b else 2.0
        with self.assertRaisesRegex(ValueError,'negative beyond tolerance'):
            quartet_stats(invalid,'a','b','c','d')
        class ZeroStore:
            def get(self,*args):return np.zeros((1,3,3),np.complex128)
        stream=KernelStream(1024,ZeroStore(),unitnorm=True)
        with self.assertRaisesRegex(ValueError,'positive self norms'):
            stream.k('a','b','dense','K2')

    def test_one_time_artifact_binding_and_shared_byte_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            artifact=root/'positioned_mean.npz'
            np.savez_compressed(artifact,primary_unmasked_geometry_dense=np.ones((2,3,3)))
            from step9_repeat_measure import sha_file
            (root/'positioned_mean.json').write_text(json.dumps({
                'status':'complete','plan_sha256':'a'*64,'capture_key':'google:test',
                'width':1024,'positioned_mean_sha256':sha_file(artifact)}))
            store=ArrayStore('a'*64,maximum_bytes=1024**2)
            with patch.object(analysis,'capture_path',return_value=root):
                first=store.get('google:test',1024,None,'primary_unmasked_geometry_dense')
                second=store.get('google:test',1024,None,'primary_unmasked_geometry_dense')
            self.assertIs(first,second)
            account=store.accounting()
            self.assertEqual(account['bound_artifact_count'],1)
            self.assertEqual(account['cache_hits'],1)
            self.assertEqual(account['cache_misses'],1)
            self.assertEqual(account['artifact_bytes_hashed_once'],artifact.stat().st_size)


if __name__=='__main__':unittest.main()
