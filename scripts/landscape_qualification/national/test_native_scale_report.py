"""Independent small raw-vector checks of the native flag-collapse report adapter."""
from __future__ import annotations

import hashlib
import json
import unittest

import numpy as np

import native_scale_report as mod
import scale_report as sr
from scale_moments import SCALES_METRES, merge_groups
from scale_uncertainty import bootstrap_block_partitions


def key(col, row, source, block, flag):
    return (((row*702+col)*8+source)*100_000_000+block)*2+flag


class NativeReportAdapterTests(unittest.TestCase):
    def setUp(self):
        self.old_slices=sr.SLICES
        sr.SLICES={'native':slice(0,3)}

    def tearDown(self):
        sr.SLICES=self.old_slices

    def fixture(self):
        raw={
            (0,0,0,1,0):np.array([[0.,1.,2.],[2.,1.,0.],[1.,2.,1.]]),
            (0,0,0,1,1):np.array([[3.,0.,1.],[1.,0.,1.]]),
            (1,0,3,1,1):np.array([[4.,1.,0.],[2.,1.,2.]]),
            (4,0,0,2,0):np.array([[5.,2.,1.],[6.,1.,2.]]),
            (4,0,0,2,1):np.array([[7.,0.,1.]]),
        }
        entries=[]
        for (c,r,s,b,f),x in raw.items():
            mu=x.mean(axis=0)
            entries.append((key(c,r,s,b,f),len(x),mu,np.sum((x-mu)**2,axis=0)))
        entries.sort(key=lambda e:e[0])
        encoded=np.array([e[0] for e in entries],np.int64)
        n=np.array([e[1] for e in entries],np.int64)
        mean=np.stack([e[2] for e in entries])
        m2=np.stack([e[3] for e in entries])
        return raw,encoded,n,mean,m2

    def test_flag_collapse_matches_direct_raw_variance_at_all_scales(self):
        raw,encoded,n,mean,m2=self.fixture()
        base,single=mod.collapse_flag_groups(encoded,n,mean,m2)
        self.assertEqual(sum(int(p.n) for p in base.values()),10)
        self.assertEqual(sum(int(p.n) for p in single.values()),5)
        np.testing.assert_allclose(base[(0,0,0,1)].mean,
                                   np.vstack((raw[(0,0,0,1,0)],raw[(0,0,0,1,1)])).mean(axis=0),
                                   rtol=0,atol=2e-15)
        all_raw=np.vstack(list(raw.values()))
        global_check=(all_raw.mean(axis=0),np.sum((all_raw-all_raw.mean(axis=0))**2,axis=0),len(all_raw))
        for scale in SCALES_METRES:
            cells=merge_groups(base,scale)
            result=sr._partition(cells,global_check=global_check)
            widths=scale//500
            by_cell={}
            for (c,r,_,_,_),x in raw.items():
                by_cell.setdefault((c//widths,r//widths),[]).append(x)
            groups=[np.vstack(v) for v in by_cell.values()]
            within=sum(float(np.sum((g-g.mean(axis=0))**2)) for g in groups)
            between=sum(len(g)*float(np.sum((g.mean(axis=0)-all_raw.mean(axis=0))**2)) for g in groups)
            got=result['families']['native']
            self.assertAlmostEqual(got['within_trace'],within,places=10)
            self.assertAlmostEqual(got['between_trace'],between,places=10)
            self.assertAlmostEqual(got['total_trace'],within+between,places=10)
        single_curve=mod.curve(single)
        self.assertEqual(single_curve['scales'][500]['capture_mass'],5)
        self.assertEqual(mod.source_counts(single),{'0':3,'1':0,'2':0,'3':2,'4':0,'5':0,'6':0,'7':0})

    def test_bootstrap_draw_digest_must_match_hq(self):
        _,encoded,n,mean,m2=self.fixture()
        base,_=mod.collapse_flag_groups(encoded,n,mean,m2)
        boot=bootstrap_block_partitions(base,{'native':slice(0,3)},replicates=199,seed=20261231)
        draw=np.asarray(boot['draw_counts'],np.int16)
        expected={'primary_bootstrap':{'seed':20261231,'replicates':199,
                  'block_ids':boot['block_ids'],'block_count':boot['block_count'],
                  'draw_count_shape':list(draw.shape),
                  'draw_counts_sha256_int16_row_major':hashlib.sha256(draw.tobytes()).hexdigest()}}
        checked=mod.bootstrap_same_draws(boot,expected)
        self.assertNotIn('draw_counts',checked)
        changed=bootstrap_block_partitions(base,{'native':slice(0,3)},replicates=199,seed=20261231)
        expected['primary_bootstrap']['draw_counts_sha256_int16_row_major']='0'*64
        with self.assertRaisesRegex(ValueError,'draw counts differ'):
            mod.bootstrap_same_draws(changed,expected)

    def test_common_support_compares_integer_producer_keys_with_json_keys(self):
        scales={s:{'capture_mass':10.0,'cell_count':3,'singleton_cell_count':1}
                for s in SCALES_METRES}
        model={'population':{'capture_count':10,'source_single_view_counts':{'0':3,'3':2,
                **{str(i):0 for i in (1,2,4,5,6,7)}}},
               'primary':{'scales':scales},
               'common_google_apple':{'support':{'base_common_cell_count':1,'raw_capture_count':5.0,
                   'raw_captures_by_provider':{0:3.0,3:2.0},'selected_base_group_count':2}},
               'equal_base_cell_mass':{'support':{'base_cell_count':3,'raw_capture_count':10.0}},
               'source_specific':{name:{'capture_count':(3 if name=='google' else 2 if name=='apple' else 0)}
                                  for name in sr.SOURCES}}
        h=json.loads(json.dumps(model))
        h['view_counts']={'by_source':{name:{'view_count_histogram':{'1':model['population']['source_single_view_counts'][str(i)]}}
                                       for i,name in enumerate(sr.SOURCES)}}
        mod.compare_h_support(model,h)
        h['common_google_apple']['support']['raw_captures_by_provider']['3']=4.0
        with self.assertRaisesRegex(ValueError,'common provider support differs'):
            mod.compare_h_support(model,h)


if __name__=='__main__':
    unittest.main()
