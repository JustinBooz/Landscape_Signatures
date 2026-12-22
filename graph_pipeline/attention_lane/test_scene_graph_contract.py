"""Regression tests for the 2026-09-28 repair; no model weights or GPU required."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import corpus_pass as CP
from scene_graph_contract import cells_of,spatial_measurements,boundary_evidence,resume_matches,SCHEMA
from scene_graph_pass import overlap_matrix,full_atom_join
from scene_graph_verify import verify,validate_shard,STORE_SHAPES,FIELDS,FAMILIES

class Measurements(unittest.TestCase):
    def test_all_64_integer_bit_positions(self):
        for cell in range(64):self.assertEqual(np.flatnonzero(cells_of(f'{1<<cell:016x}')).tolist(),[cell])

    def test_exact_node_pixels_and_validity(self):
        d=np.full((518,518),10.,np.float32);mask=np.ones_like(d,bool);n=np.zeros((*d.shape,3));n[...,1]=-1
        run=dict(depth=d,mask=mask,normal=n,points=np.zeros((*d.shape,3)),intrinsics=np.array([[.5,0,.5],[0,.5,.5],[0,0,1]]))
        labels=np.full((4,1089),255,np.uint8);labels[:,:2]=0
        # Patch 0 has median 50.5 (half 1, half 100); patch 1 is all 2.
        # Full-pixel median is 2, not median-of-cell-medians 26.25.
        px=labels[0][CP.PIX_CELL].reshape(d.shape)==0
        d[:CP.EDGES[1],:CP.EDGES[1]]=100
        d[:CP.EDGES[1]//2,:CP.EDGES[1]]=1
        d[:CP.EDGES[1],CP.EDGES[1]:CP.EDGES[2]]=2
        geo=CP.frame_geometry('google',90,518,518)
        result,camera=spatial_measurements(labels,run,geo)
        direct=d[px];ld=np.log(direct.astype(float))
        self.assertAlmostEqual(result['node_dist'][0,0],np.median(direct))
        self.assertEqual(result['node_dist'][0,0],2)
        self.assertAlmostEqual(result['node_logdepth_mad'][0,0],1.4826*np.median(abs(ld-np.median(ld))))
        self.assertEqual(camera['gravity_source_code'],1)
        loc=np.flatnonzero(px);mask.ravel()[loc]=False;mask.ravel()[loc[:len(loc)//2-1]]=True
        low,_=spatial_measurements(labels,run,geo)
        self.assertTrue(np.isnan(low['node_dist'][0,0]));self.assertEqual(low['node_tier'][0,0],255)
        mask.ravel()[loc[len(loc)//2-1]]=True
        half,_=spatial_measurements(labels,run,geo);self.assertTrue(np.isfinite(half['node_dist'][0,0]))
        self.assertTrue(np.isnan(half['node_dist'][0,1]))

    def test_camera_fov_crop_and_recorded_gravity(self):
        geo=CP.frame_geometry('google',90,1036,518)
        self.assertAlmostEqual(geo['crop_hfov_deg'],53.13010235415598)
        geo=CP.frame_geometry('apple',60,518,518)
        geo['recorded_gravity_up']=[0.,-1.,0.]
        shape=(518,518);normal=np.zeros((*shape,3));normal[...,1]=-1
        run=dict(depth=np.full(shape,10.),mask=np.ones(shape,bool),normal=normal,points=np.zeros((*shape,3)),intrinsics=np.eye(3))
        _,camera=spatial_measurements(np.zeros((4,1089),np.uint8),run,geo)
        self.assertEqual(camera['gravity_source_code'],2)
        self.assertEqual(camera['gravity_up'],[0.,-1.,0.])

    def test_boundary_not_node_median_or_diagonal(self):
        lab=np.zeros((33,33),np.uint8);lab[:,17:]=1;dep=np.full((33,33),10.)
        dep[:,18:]=1000 # node interior far, boundary equal: no occlusion
        self.assertEqual(boundary_evidence(lab,dep,0,1)['boundary_relation'],'touching')
        dep[:17,17]=100
        self.assertEqual(boundary_evidence(lab,dep,0,1)['boundary_relation'],'occlusion_boundary')
        lab[:]=255;lab[0,0]=0;lab[1,1]=1
        self.assertEqual(boundary_evidence(lab,dep,0,1)['boundary_pairs'],0)
        lab[0,1]=1;dep[:]=np.inf;dep[0,0]=5
        self.assertEqual(boundary_evidence(lab,dep,0,1)['boundary_relation'],'occlusion_boundary')
        dep[0,0]=np.inf;self.assertIsNone(boundary_evidence(lab,dep,0,1)['boundary_relation'])

    def test_full_atoms_not_top16(self):
        W,A=overlap_matrix();ids=np.arange(40);cells={0:(ids,np.ones(40))}
        class Archive:pass
        archive=Archive();archive.evidence=pd.DataFrame(dict(atom=ids,corrected_role='mixed',historical_tier='mixed',L_count=1,K_count=1,badges='',tunnel_evidence=False)).set_index('atom')
        rows=full_atom_join(cells,[np.arange(1089)],W,A,archive)
        self.assertEqual(len(rows),40)
        self.assertTrue(all(abs(r['activation']-1)<1e-6 for r in rows))

    def test_stale_receipt_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'r.json';p.write_text(json.dumps(dict(complete=True,schema=SCHEMA,dependencies={'x':1})))
            with self.assertRaises(ValueError):resume_matches(p,{'x':2},{})

    def test_norm_reservoir_resume_with_rng_state(self):
        import torch
        import scene_graph_words as SW
        original=SW.NORM_RESERVOIR;SW.NORM_RESERVOIR=8
        try:
            rng=np.random.default_rng(7);ref=SW.StreamRef(torch,[],'cpu')
            def batch(start,n):
                x=np.tile(np.linspace(.001,.002,1024,dtype=np.float32),(n,1))*np.arange(start,start+n)[:,None]
                return x.astype(np.float32),np.full(n,12),np.full(n,3),np.full(n,40)
            ref.pass1(*batch(1,12),rng)
            state=copy.deepcopy(rng.bit_generator.state)
            with tempfile.TemporaryDirectory() as folder:
                prefix=Path(folder)/'checkpoint';ref.checkpoint(prefix)
                restored=SW.StreamRef(torch,[],'cpu');restored.load(prefix)
                resumed_rng=np.random.default_rng();resumed_rng.bit_generator.state=state
                ref.pass1(*batch(13,9),rng);restored.pass1(*batch(13,9),resumed_rng)
                for key in ref.n:
                    self.assertEqual(ref.n[key],21)
                    self.assertEqual(len(ref.norms[key]),8)
                    np.testing.assert_array_equal(ref.norms[key],restored.norms[key])
                    np.testing.assert_array_equal(ref.outer[key],restored.outer[key])
        finally:SW.NORM_RESERVOIR=original

    def test_empty_and_partial_coverage_cannot_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger=pd.DataFrame(dict(global_index=[1,2],image_uid=['a','b'],eligible=True))
            self.assertFalse(verify(tmp,'test',ledger=ledger))
            result=json.loads((Path(tmp)/'verify_complete.json').read_text())
            self.assertEqual(result['rows_missing_from_store'],2)
            self.assertFalse(result['production_complete'])

    def test_every_required_field_is_enforced(self):
        # A valid zero-row structural fixture; coverage is tested separately.
        z={k:np.zeros((0,*shape)) for k,shape in STORE_SHAPES.items()}
        sc=pd.DataFrame(columns=['global_index','image_uid','status','stream_identity_cos'])
        tables={k:pd.DataFrame(columns=sorted(cols)) for k,cols in FIELDS.items()}
        words={'global_index':np.array([])}
        for fam in FAMILIES:
            for name in ('ids','score','p_node','share_vocab'):words[fam+'/'+name]=np.zeros((0,4,8,2))
        validate_shard(z,sc,tables,words)
        for key in STORE_SHAPES:
            broken=dict(z);broken.pop(key)
            with self.assertRaises(ValueError,msg=key):validate_shard(broken,sc,tables,words)
        for name,fields in FIELDS.items():
            for field in fields:
                broken=dict(tables);broken[name]=tables[name].drop(columns=field)
                with self.assertRaises(ValueError,msg=name+'/'+field):validate_shard(z,sc,broken,words)

if __name__=='__main__':
    from scene_graph_contract import code_hashes,sha_file
    from scene_graph_verify import CAMP
    run=unittest.main(exit=False)
    record=dict(complete=run.result.wasSuccessful(),schema=SCHEMA,tests=run.result.testsRun,code=code_hashes(),test_sha256=sha_file(__file__))
    CAMP.mkdir(parents=True,exist_ok=True);(CAMP/'repair_battery.json').write_text(json.dumps(record,indent=2))
    raise SystemExit(0 if record['complete'] else 1)
