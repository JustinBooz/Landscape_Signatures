"""Generated-only brute-force oracle and refusal checks for streaming census."""
from datetime import datetime,timezone
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import repeat_stream as T
from . import repeat_overlap as R
from . import capture_availability as A
from graph_pipeline.explanatory_axes.multilevel import schema as S

T0=int(datetime(2021,1,1,tzinfo=timezone.utc).timestamp()*1000)

class StreamTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory(prefix='repeat_stream_generated_')
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.source=self.root/'captures.parquet'
        self.output=self.root/'out'
        self.admission=self.root/'admission.json'

    def rows(self):
        raw=[(0,0,0,'a',0,1,0,False),(1,0,0,'a',1,1,1,True),
             (2,5,0,'b',30,2,2,False),(3,10,0,'b',365,None,3,True),
             (4,20,0,'c',366,1,0,False),(5,21,0,'d',400,2,1,True),
             (6,100,0,'e',0,3,0,False),(7,0,0,'f',0,3,0,False)]
        rows=[]
        for ident,e,n,seq,days,creator,track,dev in raw:
            rows.append(dict(capture_id=ident,source_code=2,capture_supported=True,
                             capture_e=float(e),capture_n=float(n),coord_basis=1,
                             sequence_id=seq,census_matched=True,date_basis=1,
                             census_captured_at=T0+days*R.DAY_MS,creator_id=creator,
                             capture_track=track,development_only=dev))
        rows[6]['capture_supported']=False
        rows[7]['census_captured_at']=R.AS_OF_MS+1
        return rows

    def write(self,rows):
        table=pa.table({name:pa.array([row.get(name) for row in rows],type=pa.type_for_alias(R.TYPES[name]))
                        for name in R.COLUMNS})
        table=table.append_column('feature_trap',pa.array(['never']*len(rows)))
        pq.write_table(table,self.source,row_group_size=3)
        return hashlib.sha256(self.source.read_bytes()).hexdigest()

    def run_it(self,sha,rows,limits=None):
        limits=limits or T.Limits()
        admission=dict(approved=True,scope=T.SCOPE,source=str(self.source.absolute()),
                       expected_sha256=sha,expected_rows=rows,output_dir=str(self.output.absolute()),
                       limits=vars(limits),code_sha256=R._sha(T.__file__),
                       repeat_overlap_sha256=R._sha(R.__file__),
                       capture_availability_sha256=R._sha(A.__file__),
                       schema_sha256=R._sha(S.__file__))
        self.admission.write_text(json.dumps(admission))
        return T.run(self.source,sha,rows,self.output,self.admission,limits)

    def test_brute_force_all_metrics_capsule_boundaries_and_duplicates(self):
        rows=self.rows();sha=self.write(rows)
        result=self.run_it(sha,len(rows))
        eligible=rows[:6]
        self.assertEqual(result['eligibility']['eligible'],6)
        spatial=result['pairs']['spatial_unordered_pairs']
        summary=result['pairs']['by_radius']
        endpoints=result['pairs']['unique_participating_endpoints_time_at_least_days']
        for radius in R.RADII:
            all_at_r=[];cross=[]
            for a,b in combinations(eligible,2):
                distance=math.hypot(a['capture_e']-b['capture_e'],a['capture_n']-b['capture_n'])
                if distance<=radius:
                    all_at_r.append((a,b))
                    if a['sequence_id']!=b['sequence_id']:cross.append((a,b))
            out=summary[str(radius)]
            self.assertEqual(spatial[str(radius)],dict(total=len(all_at_r),
                same_sequence=len(all_at_r)-len(cross),distinct_sequence=len(cross)))
            self.assertEqual(out['universe'],'distinct_sequence_only')
            self.assertEqual(out['spatial_pairs'],len(cross))
            self.assertEqual(out['support_pairs'],{'true|true':len(cross)})
            self.assertEqual(out['sequence'],{'same':0,'distinct':len(cross)})
            for days in R.DAYS:
                good=[(a,b) for a,b in cross if abs(a['census_captured_at']-b['census_captured_at'])>=days*R.DAY_MS]
                self.assertEqual(out['time_at_least_days'][str(days)],len(good))
                self.assertEqual(out['distinct_sequence_time_at_least_days'][str(days)],len(good))
                self.assertEqual(endpoints[str(radius)][str(days)],len({r['capture_id'] for pair in good for r in pair}))
                joint=out['time_control_joint_at_least_days'][str(days)]
                month_ok=lambda a,b:datetime.fromtimestamp(a['census_captured_at']/1000,timezone.utc).month==datetime.fromtimestamp(b['census_captured_at']/1000,timezone.utc).month
                creator_ok=lambda a,b:a['creator_id'] is not None and b['creator_id'] is not None and a['creator_id']==b['creator_id']
                self.assertEqual(joint['same_month_of_year'],sum(month_ok(a,b) for a,b in good))
                self.assertEqual(joint['same_available_creator'],sum(creator_ok(a,b) for a,b in good))
                self.assertEqual(joint['both'],sum(month_ok(a,b) and creator_ok(a,b) for a,b in good))
                for field,target,labels in (('capture_track','track_pairs',S.CAPTURE_TRACK),
                                             ('development_only','development_pairs',{False:'false',True:'true'})):
                    expected={}
                    for a,b in good:
                        values=sorted((a[field],b[field]))
                        name=labels[values[0]]+'|'+labels[values[1]]
                        expected[name]=expected.get(name,0)+1
                    self.assertEqual(joint[target],expected)
            same_ym=sum(datetime.fromtimestamp(a['census_captured_at']/1000,timezone.utc).strftime('%Y-%m')==
                        datetime.fromtimestamp(b['census_captured_at']/1000,timezone.utc).strftime('%Y-%m') for a,b in cross)
            same_m=sum(datetime.fromtimestamp(a['census_captured_at']/1000,timezone.utc).month==
                       datetime.fromtimestamp(b['census_captured_at']/1000,timezone.utc).month for a,b in cross)
            self.assertEqual(out['calendar_year_month'],{'same':same_ym,'different':len(cross)-same_ym})
            self.assertEqual(out['calendar_month_of_year'],{'same':same_m,'different':len(cross)-same_m})
            creator={'same_available':0,'different_available':0,'one_unavailable':0,'both_unavailable':0}
            tracks={};development={}
            for a,b in cross:
                ca,cb=a['creator_id'],b['creator_id']
                category=('both_unavailable' if ca is None and cb is None else
                          'one_unavailable' if (ca is None)^(cb is None) else
                          'same_available' if ca==cb else 'different_available')
                creator[category]+=1
                for field,target,labels in (('capture_track',tracks,S.CAPTURE_TRACK),
                                             ('development_only',development,{False:'false',True:'true'})):
                    values=sorted((a[field],b[field]))
                    key=labels[values[0]]+'|'+labels[values[1]]
                    target[key]=target.get(key,0)+1
            self.assertEqual(out['creator'],creator)
            self.assertEqual(out['track_pairs'],tracks)
            self.assertEqual(out['development_pairs'],development)
        self.assertEqual(result['pairs']['processed_distinct_sequence_20m'],spatial['20']['distinct_sequence'])
        with np.load(self.output/'eligible_metadata.npz',allow_pickle=False) as capsule:
            self.assertEqual(set(capsule.files),{'id','e','n','time','seq','creator','track','dev'})
            self.assertEqual(capsule['id'].tolist(),list(range(6)))
            self.assertEqual(capsule['id'].dtype,np.int64)
            self.assertEqual(capsule['e'].dtype,np.float64)
            self.assertEqual(capsule['time'].dtype,np.int64)
            self.assertEqual(capsule['seq'].dtype,np.int32)
        completion=json.loads((self.output/'completion.json').read_text())
        self.assertEqual(completion['capsule_sha256'],R._sha(self.output/'eligible_metadata.npz'))
        self.assertEqual(completion['cost']['output_sha_readback_bytes'],(self.output/'eligible_metadata.npz').stat().st_size)

    def test_total_above_old_cap_but_processed_below_and_large_ids(self):
        n=6
        data=dict(id=np.arange(1<<40,(1<<40)+n,dtype=np.int64),
                  pos=np.zeros((n,2),np.float64),time=np.full(n,T0,dtype=np.int64),
                  seq=np.array([0,0,0,0,0,1],np.int32),creator=np.ones(n,np.int64),
                  track=np.zeros(n,np.int8),dev=np.zeros(n,np.int8))
        class Guard:
            def check(self):pass
        spatial,summary,endpoints,processed=T._stream_pairs(data,Guard(),T.Limits(max_processed_pairs=5))
        self.assertEqual(spatial['20'],{'total':15,'same_sequence':10,'distinct_sequence':5})
        self.assertEqual(processed,5)
        self.assertEqual(summary['20']['spatial_pairs'],5)
        self.assertEqual(endpoints['20']['1'],0)

    def test_dense_batch_subdivision_matches_unsplit_and_single_row_refuses(self):
        n=4
        data=dict(id=np.arange(1<<40,(1<<40)+n,dtype=np.int64),
                  pos=np.zeros((n,2),np.float64),time=T0+np.arange(n,dtype=np.int64)*R.DAY_MS,
                  seq=np.arange(n,dtype=np.int32),creator=np.ones(n,dtype=np.int64),
                  track=np.arange(n,dtype=np.int8),dev=(np.arange(n)%2).astype(np.int8))
        class Guard:
            def check(self):pass
        self.assertGreater(4*25+16*96+4*128,1200)
        self.assertLessEqual(4*25+8*96+2*128,1200)
        expected=T._stream_pairs(data,Guard(),T.Limits())
        observed=T._stream_pairs(data,Guard(),T.Limits(max_scratch_bytes=1200))
        self.assertEqual(observed,expected)
        with self.assertRaisesRegex(T.Refusal,'Single-row dense stream scratch cap'):
            T._stream_pairs(data,Guard(),T.Limits(max_scratch_bytes=600))

    def test_processed_cap_and_dense_batch_refuse_with_diagnostic(self):
        rows=self.rows()[:4]
        for row in rows:row['capture_e']=row['capture_n']=0.0;row['sequence_id']=str(row['capture_id'])
        sha=self.write(rows)
        with self.assertRaisesRegex(T.Refusal,'processed-pair ceiling'):
            self.run_it(sha,len(rows),T.Limits(max_processed_pairs=5))
        diagnostic=json.loads((self.output/'preflight_refusal.json').read_text())
        self.assertEqual(diagnostic['spatial_unordered_pairs']['20']['distinct_sequence'],6)
        self.assertFalse((self.output/'completion.json').exists())
        self.output=self.root/'dense'
        for row in rows:row['sequence_id']='same'
        sha=self.write(rows)
        with self.assertRaisesRegex(T.Refusal,'scratch cap'):
            self.run_it(sha,len(rows),T.Limits(max_scratch_bytes=101))
        diagnostic=json.loads((self.output/'preflight_refusal.json').read_text())
        self.assertEqual(diagnostic['spatial_unordered_pairs']['20']['total'],6)
        self.assertEqual(diagnostic['spatial_unordered_pairs']['20']['distinct_sequence'],0)

    def test_output_and_hash_refusal(self):
        rows=self.rows();sha=self.write(rows)
        with self.assertRaisesRegex(T.Refusal,'SHA-256'):
            self.run_it('0'*64,len(rows))
        self.assertFalse(self.output.exists())
        with self.assertRaisesRegex(T.Refusal,'output cap'):
            self.run_it(sha,len(rows),T.Limits(max_output_bytes=1))
        self.assertFalse(self.output.exists())

if __name__=='__main__':unittest.main()
