"""Generated-only known-answer checks; no national source is opened."""
from datetime import datetime,timezone
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import repeat_overlap as R

T0=int(datetime(2021,1,1,tzinfo=timezone.utc).timestamp()*1000)

class RepeatOverlapTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='repeat_overlap_generated_')
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.source=self.root/'captures.parquet'
        self.out=self.root/'out'
        self.admission=self.root/'admission.json'

    def rows(self):
        # Six eligible rows, then separate exclusions and one other-source row.
        raw=[
          (0,0,0,'a',0,1,0,False),
          (1,0,0,'a',1,1,1,True),
          (2,5,0,'b',30,2,2,False),
          (3,10,0,'b',365,None,3,True),
          (4,20,0,'c',366,1,0,False),
          (5,21,0,'d',400,2,1,True),
          (6,0,0,'e',None,3,0,False),
          (7,0,0,' ',10,3,0,False),
          (8,0,0,'f',10,3,0,False),
          (9,0,0,'g',10,3,0,False),
          (10,0,0,'h',10,3,0,False),
          (11,0,0,'i',10,3,0,False),
        ]
        rows=[]
        for ident,e,n,seq,days,creator,track,dev in raw:
            row=dict(capture_id=ident,source_code=2,capture_supported=True,
                     capture_e=float(e),capture_n=float(n),coord_basis=0,
                     sequence_id=seq,census_matched=True,date_basis=1,
                     census_captured_at=None if days is None else T0+days*R.DAY_MS,
                     creator_id=creator,capture_track=track,development_only=dev)
            rows.append(row)
        rows[8]['coord_basis']=2
        rows[9]['census_matched']=False
        rows[10]['date_basis']=0
        rows[11]['capture_supported']=False
        rows.append(dict(rows[0],capture_id=12,source_code=0))
        return rows

    def write(self,rows,overrides=None):
        overrides=overrides or {}
        table=pa.table({name:pa.array([row.get(name) for row in rows],type=pa.type_for_alias(overrides.get(name,R.TYPES[name])))
                        for name in R.COLUMNS})
        table=table.append_column('feature_trap',pa.array(['NEVER_READ']*len(rows)))
        pq.write_table(table,self.source,row_group_size=3)
        return hashlib.sha256(self.source.read_bytes()).hexdigest()

    def run_it(self,sha,rows,limits=None):
        limits=limits or R.Limits()
        admission=dict(approved=True,scope=R.SCOPE,source=str(self.source.absolute()),
                       expected_sha256=sha,expected_rows=rows,output_dir=str(self.out.absolute()),
                       limits=vars(limits),code_sha256=R._sha(R.__file__))
        self.admission.write_text(json.dumps(admission))
        return R.run(self.source,sha,rows,self.out,self.admission,limits)

    def test_tiny_explicit_unordered_oracle_roles_boundaries_and_projection(self):
        rows=self.rows();sha=self.write(rows)
        original=pq.ParquetFile;calls=[]
        class Spy:
            def __init__(self,*args,**kwargs):
                assert kwargs.get('pre_buffer') is False
                self.p=original(*args,**kwargs)
            def __getattr__(self,name):return getattr(self.p,name)
            def iter_batches(self,*,batch_size,columns,use_threads):
                assert batch_size==R.BATCH_ROWS and columns==list(R.COLUMNS) and use_threads is False
                calls.append(tuple(columns))
                yield from self.p.iter_batches(batch_size=batch_size,columns=columns,use_threads=use_threads)
        with patch.object(pq,'ParquetFile',Spy):
            result=self.run_it(sha,len(rows))
        self.assertEqual(calls,[R.COLUMNS])
        self.assertEqual(result['eligibility']['total'],13)
        self.assertEqual(result['eligibility']['source_scope'],12)
        self.assertEqual(result['eligibility']['eligible'],6)
        self.assertEqual(sum(result['eligibility']['first_exclusion'].values()),6)
        self.assertEqual(result['role_counts']['all']['support:true'],12)
        self.assertEqual(result['role_counts']['eligible']['support:true'],6)
        self.assertEqual(result['pairs']['by_radius']['20']['support_pairs']['true|true'],
                         result['pairs']['by_radius']['20']['spatial_pairs'])
        got=np.load(self.out/'pair_ids.npy',allow_pickle=False)
        eligible=rows[:6]
        all_pairs=[]
        for a,b in combinations(eligible,2):
            d=math.hypot(a['capture_e']-b['capture_e'],a['capture_n']-b['capture_n'])
            if d<=20:all_pairs.append((a,b,d))
        pairs=[(a,b,d) for a,b,d in all_pairs if a['sequence_id']!=b['sequence_id']]
        self.assertEqual(got.tolist(),[[a['capture_id'],b['capture_id']] for a,b,_ in pairs])
        for radius in R.RADII:
            p=[(a,b) for a,b,d in pairs if d<=radius]
            out=result['pairs']['by_radius'][str(radius)]
            all_at_radius=[(a,b) for a,b,d in all_pairs if d<=radius]
            spatial=result['pairs']['unordered_spatial_pairs'][str(radius)]
            self.assertEqual(spatial['total'],len(all_at_radius))
            self.assertEqual(spatial['same_sequence'],sum(a['sequence_id']==b['sequence_id'] for a,b in all_at_radius))
            self.assertEqual(spatial['distinct_sequence'],len(p))
            self.assertEqual(out['universe'],'distinct_sequence_only')
            self.assertEqual(out['spatial_pairs'],len(p))
            self.assertEqual(out['sequence']['same'],sum(a['sequence_id']==b['sequence_id'] for a,b in p))
            self.assertEqual(out['sequence']['distinct'],sum(a['sequence_id']!=b['sequence_id'] for a,b in p))
            for days in R.DAYS:
                expected=sum(abs(a['census_captured_at']-b['census_captured_at'])>=days*R.DAY_MS for a,b in p)
                distinct=sum(a['sequence_id']!=b['sequence_id'] and
                             abs(a['census_captured_at']-b['census_captured_at'])>=days*R.DAY_MS for a,b in p)
                self.assertEqual(out['time_at_least_days'][str(days)],expected)
                self.assertEqual(out['distinct_sequence_time_at_least_days'][str(days)],distinct)
            same_month=sum(datetime.fromtimestamp(a['census_captured_at']/1000,timezone.utc).strftime('%Y-%m')==
                           datetime.fromtimestamp(b['census_captured_at']/1000,timezone.utc).strftime('%Y-%m') for a,b in p)
            same_season_month=sum(datetime.fromtimestamp(a['census_captured_at']/1000,timezone.utc).month==
                                  datetime.fromtimestamp(b['census_captured_at']/1000,timezone.utc).month for a,b in p)
            self.assertEqual(out['calendar_year_month']['same'],same_month)
            self.assertEqual(out['calendar_year_month']['different'],len(p)-same_month)
            self.assertEqual(out['calendar_month_of_year']['same'],same_season_month)
            self.assertEqual(out['calendar_month_of_year']['different'],len(p)-same_season_month)
            same=sum(a['creator_id'] is not None and b['creator_id'] is not None and a['creator_id']==b['creator_id'] for a,b in p)
            diff=sum(a['creator_id'] is not None and b['creator_id'] is not None and a['creator_id']!=b['creator_id'] for a,b in p)
            self.assertEqual(out['creator']['same_available'],same)
            self.assertEqual(out['creator']['different_available'],diff)
            self.assertEqual(sum(out['creator'].values()),len(p))
            self.assertEqual(sum(out['track_pairs'].values()),len(p))
            self.assertEqual(sum(out['development_pairs'].values()),len(p))
        self.assertIn((0,4),[(a['capture_id'],b['capture_id']) for a,b,_ in pairs])  # Jan across years
        self.assertIn((4,5),[(a['capture_id'],b['capture_id']) for a,b,_ in pairs])  # Jan versus Feb
        self.assertGreater(result['pairs']['by_radius']['20']['calendar_month_of_year']['same'],
                           result['pairs']['by_radius']['20']['calendar_year_month']['same'])
        self.assertEqual(result['pairs']['retained_distinct_sequence_20m'],len(pairs))
        # Independently derive the route-overlap proxy from literal fixture keys.
        route={}
        for a,b,_ in pairs:
            if a['sequence_id']==b['sequence_id']:continue
            key=tuple(sorted((a['sequence_id'],b['sequence_id'])))
            entry=route.setdefault(key,[0,set()])
            entry[0]+=1
            entry[1].update((a['capture_id'],b['capture_id']))
        proxy=result['pairs']['sequence_pair_proxy']
        self.assertEqual(proxy['status'],'complete')
        self.assertEqual(proxy['distinct_sequence_pairs'],len(route))
        for field,values in (('edge_count_distribution',[v[0] for v in route.values()]),
                             ('distinct_endpoint_count_distribution',[len(v[1]) for v in route.values()])):
            expected={str(k):values.count(k) for k in set(values)}
            self.assertEqual(proxy[field],expected)
        lookup=np.load(self.out/'eligible_sequence.npy',allow_pickle=False)
        keys=json.loads((self.out/'sequence_keys.json').read_text())
        self.assertEqual([(int(i),keys[int(s)]) for i,s in lookup],
                         [(r['capture_id'],r['sequence_id']) for r in eligible])
        completion=json.loads((self.out/'completion.json').read_text())
        self.assertEqual(completion['pair_ids_sha256'],R._sha(self.out/'pair_ids.npy'))
        self.assertEqual(completion['eligible_sequence_sha256'],R._sha(self.out/'eligible_sequence.npy'))
        self.assertEqual(completion['summary_sha256'],R._sha(self.out/'summary.json'))
        readback=(self.out/'pair_ids.npy').stat().st_size+(self.out/'eligible_sequence.npy').stat().st_size
        self.assertEqual(completion['cost']['output_sha_readback_bytes'],readback)
        self.assertEqual(completion['cost']['combined_bulk_read_bytes'],
                         completion['cost']['combined_logical_read_bytes']+readback)
        # A cap one byte below the exact measured bulk read must refuse.
        self.out=self.root/'tight_out'
        with self.assertRaisesRegex(R.Refusal,'readback cap'):
            self.run_it(sha,len(rows),R.Limits(max_read_bytes=completion['cost']['combined_bulk_read_bytes']-1))
        self.assertFalse(self.out.exists())

    def test_implausible_positive_timestamp_excluded(self):
        rows=self.rows()[:3]
        rows[1]['census_captured_at']=R.AS_OF_MS+1
        rows[2]['census_captured_at']=None
        sha=self.write(rows)
        result=self.run_it(sha,len(rows))
        self.assertEqual(result['eligibility']['eligible'],1)
        self.assertEqual(result['eligibility']['criteria']['plausible_census_timestamp:fail'],2)
        self.assertEqual(result['eligibility']['first_exclusion']['plausible_census_timestamp'],2)

    def test_empty_eligible_population_and_invalid_dates(self):
        rows=self.rows()
        for row in rows:row['source_code']=0
        sha=self.write(rows)
        result=self.run_it(sha,len(rows))
        self.assertEqual(result['eligibility']['eligible'],0)
        self.assertEqual(result['pairs']['retained_distinct_sequence_20m'],0)
        self.assertEqual(np.load(self.out/'pair_ids.npy',allow_pickle=False).shape,(0,2))

    def test_null_and_noncontiguous_ids_refuse(self):
        for bad in (None,99):
            rows=self.rows();rows[3]['capture_id']=bad
            sha=self.write(rows)
            with self.assertRaisesRegex(R.Refusal,'contiguous'):
                self.run_it(sha,len(rows))
            self.assertFalse(self.out.exists())

    def test_distinct_pair_cap_refuses_before_enumeration_and_dense_scratch_cap(self):
        rows=self.rows()[:4]
        for row in rows:row['capture_e']=0.0;row['capture_n']=0.0
        sha=self.write(rows)
        original=R.cKDTree
        class Tree:
            def __init__(self,*args,**kwargs):self.t=original(*args,**kwargs)
            def count_neighbors(self,*args,**kwargs):
                other=args[0]
                return self.t.count_neighbors(other.t if isinstance(other,Tree) else other,*args[1:],**kwargs)
            def query_ball_point(self,*args,**kwargs):raise AssertionError('Edges materialized before distinct count guard')
        with patch.object(R,'cKDTree',Tree):
            with self.assertRaisesRegex(R.Refusal,'pair cap'):
                self.run_it(sha,len(rows),R.Limits(max_pairs=1))
        diagnostic=json.loads((self.out/'preflight_refusal.json').read_text())
        self.assertEqual(diagnostic['spatial_unordered_pairs']['20']['total'],6)
        self.assertEqual(diagnostic['spatial_unordered_pairs']['20']['distinct_sequence'],4)
        self.assertFalse((self.out/'completion.json').exists())
        self.out=self.root/'dense_out'
        for row in rows:row['sequence_id']='one'
        sha=self.write(rows)
        with self.assertRaisesRegex(R.Refusal,'scratch cap'):
            self.run_it(sha,len(rows),R.Limits(max_scratch_bytes=1))
        diagnostic=json.loads((self.out/'preflight_refusal.json').read_text())
        self.assertEqual(diagnostic['spatial_unordered_pairs']['20']['total'],6)
        self.assertEqual(diagnostic['spatial_unordered_pairs']['20']['distinct_sequence'],0)

    def test_all_pairs_can_exceed_retained_cap_when_sequences_same(self):
        rows=self.rows()[:5]
        for row in rows:row['capture_e']=0.0;row['capture_n']=0.0;row['sequence_id']='a'
        rows[-1]['sequence_id']='b'
        sha=self.write(rows)
        result=self.run_it(sha,len(rows),R.Limits(max_pairs=4))
        self.assertEqual(result['pairs']['unordered_spatial_pairs']['20'],
                         {'total':10,'same_sequence':6,'distinct_sequence':4})
        self.assertEqual(result['pairs']['retained_distinct_sequence_20m'],4)
        self.assertEqual(np.load(self.out/'pair_ids.npy',allow_pickle=False).tolist(),
                         [[0,4],[1,4],[2,4],[3,4]])

    def test_bad_hash_read_budget_schema_and_admission_refuse(self):
        rows=self.rows();sha=self.write(rows)
        with self.assertRaisesRegex(R.Refusal,'SHA-256'):
            self.run_it('0'*64,len(rows))
        with self.assertRaisesRegex(R.Refusal,'read cap'):
            self.run_it(sha,len(rows),R.Limits(max_read_bytes=1))
        with self.assertRaisesRegex(R.Refusal,'Output cap'):
            self.run_it(sha,len(rows),R.Limits(max_output_bytes=1))
        self.assertFalse(self.out.exists())
        self.write(rows,overrides={'capture_id':'int32'})
        bad=hashlib.sha256(self.source.read_bytes()).hexdigest()
        with self.assertRaisesRegex(R.Refusal,'schema'):
            self.run_it(bad,len(rows))
        self.assertFalse(self.out.exists())
        self.admission.write_text('{}')
        with self.assertRaisesRegex(R.Refusal,'Admission'):
            R.run(self.source,bad,len(rows),self.out,self.admission)

    def test_source_mutation_during_projection_refuses(self):
        rows=self.rows();sha=self.write(rows)
        original=pq.ParquetFile;source=self.source
        class Drift:
            def __init__(self,*args,**kwargs):self.p=original(*args,**kwargs)
            def __getattr__(self,name):return getattr(self.p,name)
            def iter_batches(self,**kwargs):
                for batch in self.p.iter_batches(**kwargs):
                    with source.open('ab') as handle:handle.write(b'mutation')
                    yield batch
                    return
        with patch.object(pq,'ParquetFile',Drift):
            with self.assertRaisesRegex(R.Refusal,'drift'):
                self.run_it(sha,len(rows))
        self.assertFalse(self.out.exists())

if __name__=='__main__':unittest.main()
