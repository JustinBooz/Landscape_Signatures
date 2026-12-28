"""Generated-only literal oracle and input/cap refusal checks."""
from datetime import datetime,timezone
import hashlib
from itertools import combinations
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from . import repeat_shared_support as U
from . import repeat_stream as T
from . import repeat_overlap as R
from . import capture_availability as A
from graph_pipeline.explanatory_axes.multilevel import schema as S

YEAR=lambda y,m=1:int(datetime(y,m,1,tzinfo=timezone.utc).timestamp()*1000)

class SharedSupportTests(unittest.TestCase):
    def setUp(self):
        temporary=tempfile.TemporaryDirectory(prefix='shared_support_generated_')
        self.addCleanup(temporary.cleanup)
        self.root=Path(temporary.name);self.input=self.root/'input';self.input.mkdir()
        self.output=self.root/'output';self.admission=self.root/'admission.json'

    def fixture(self):
        # A (2020) and B (2022) share creator and January; A straddles a 50m cell.
        # C overlaps A's interval; D has another creator; E is a February capture.
        rows=[(10,49.,0.,0,YEAR(2020),7,0,1),
              (21,51.,0.,0,YEAR(2020),7,1,1),
              (37,50.,0.,1,YEAR(2022),7,2,1),
              (48,69.,0.,1,YEAR(2022),7,3,0),
              (59,52.,0.,2,YEAR(2020),7,1,1),
              (70,53.,0.,2,YEAR(2023),7,1,1),
              (81,54.,0.,3,YEAR(2022),-1,4,2),
              (92,56.,0.,4,YEAR(2022,2),7,1,1)]
        keys=['a','b','c','d','e']
        columns=dict(id=0,e=1,n=2,seq=3,time=4,creator=5,track=6,dev=7)
        data={k:np.array([row[columns[k]] for row in rows],dtype=dt) for k,dt in U.FIELDS.items()}
        with (self.input/'eligible_metadata.npz').open('wb') as f:np.savez(f,**data)
        keybytes=(json.dumps(keys,separators=(',',':'))+'\n').encode()
        (self.input/'sequence_keys.json').write_bytes(keybytes)
        capsule=(self.input/'eligible_metadata.npz').read_bytes()
        completion=dict(schema='national_mapillary_ch_repeat_stream_completion/1',
                        capsule_sha256=hashlib.sha256(capsule).hexdigest(),capsule_bytes=len(capsule),
                        sequence_keys_sha256=hashlib.sha256(keybytes).hexdigest(),sequence_keys_bytes=len(keybytes),
                        summary_sha256='0'*64,summary_bytes=0,cost={})
        (self.input/'completion.json').write_text(json.dumps(completion))
        return data,keys,completion

    def admit(self,completion,limits):
        receipt=dict(approved=True,scope=U.SCOPE,input_dir=str(self.input.absolute()),
                     output_dir=str(self.output.absolute()),
                     expected_capsule_sha256=completion['capsule_sha256'],limits=vars(limits),
                     expected_rows=8,
                     expected_sequence_keys_sha256=completion['sequence_keys_sha256'],
                     expected_completion_sha256=hashlib.sha256((self.input/'completion.json').read_bytes()).hexdigest(),
                     code_sha256=R._sha(U.__file__),repeat_stream_sha256=R._sha(T.__file__),
                     repeat_overlap_sha256=R._sha(R.__file__),capture_availability_sha256=R._sha(A.__file__),
                     schema_sha256=R._sha(S.__file__))
        self.admission.write_text(json.dumps(receipt))

    def call(self,completion,limits=None):
        limits=limits or U.Limits();self.admit(completion,limits)
        return U.run(self.input,self.output,self.admission,completion['capsule_sha256'],
                     completion['sequence_keys_sha256'],
                     hashlib.sha256((self.input/'completion.json').read_bytes()).hexdigest(),8,limits)

    def test_literal_unordered_oracle_and_publication(self):
        data,keys,completion=self.fixture();result=self.call(completion)
        edges=np.load(self.output/'candidate_edges.npy',allow_pickle=False)
        groups=np.load(self.output/'sequence_pair_groups.npy',allow_pickle=False)
        expected=[];first={r:dict(spatial=0,overlap=0,gap=0,creator=0,month=0,all=0,dev=0) for r in R.RADII}
        minmax={s:(min(data['time'][data['seq']==s]),max(data['time'][data['seq']==s])) for s in range(len(keys))}
        for i,j in combinations(range(8),2):
            if data['seq'][i]==data['seq'][j]:continue
            distance=float(np.hypot(data['e'][i]-data['e'][j],data['n'][i]-data['n'][j]))
            if distance>20:continue
            a_interval=minmax[int(data['seq'][i])];b_interval=minmax[int(data['seq'][j])]
            nonoverlap=a_interval[1]<b_interval[0] or b_interval[1]<a_interval[0]
            gap=abs(int(data['time'][i])-int(data['time'][j]))>=365*R.DAY_MS
            creator=data['creator'][i]>0 and data['creator'][i]==data['creator'][j]
            month=lambda x:int(np.datetime64(int(data['time'][x]),'ms').astype('datetime64[M]').astype(np.int64)%12)
            seasonal=month(i)==month(j)
            for radius in R.RADII:
                if distance>radius:continue
                c=first[radius];c['spatial']+=1
                if not nonoverlap:c['overlap']+=1
                elif not gap:c['gap']+=1
                elif not creator:c['creator']+=1
                elif not seasonal:c['month']+=1
                else:
                    c['all']+=1
                    if data['dev'][i]==data['dev'][j]==1:c['dev']+=1
            if nonoverlap and gap and creator and seasonal:
                a,b=(i,j) if a_interval[1]<b_interval[0] else (j,i)
                expected.append((int(data['id'][a]),int(data['id'][b]),distance,
                                 int(data['seq'][a]),int(data['seq'][b])))
        actual=[(int(e['id_a']),int(e['id_b']),float(e['distance_m']),int(e['seq_a']),int(e['seq_b'])) for e in edges]
        self.assertEqual(sorted(actual),sorted(expected))
        for radius in R.RADII:
            b=result['by_radius'][str(radius)];c=first[radius]
            self.assertEqual([b['spatial_distinct'],b['excluded_overlap'],b['excluded_under_365_days'],
                              b['excluded_creator'],b['excluded_month'],b['candidate_all_roles'],
                              b['candidate_development_true_at_both']],list(c.values()))
        ab=groups[(groups['seq_a']==0)&(groups['seq_b']==1)]
        self.assertEqual(len(ab),1)
        self.assertEqual(int(ab['a_grid_cells'][0]),2)
        self.assertEqual(int(ab['unique_a'][0]),2)
        self.assertEqual(int(ab['unique_b'][0]),2)
        self.assertEqual(int(ab['track_all'][0].sum()),4)
        self.assertEqual(int(ab['track_devboth'][0].sum()),2)
        marker=json.loads((self.output/'completion.json').read_text())
        self.assertEqual(marker['input_completion_sha256'],hashlib.sha256((self.input/'completion.json').read_bytes()).hexdigest())

    def test_sha_and_caps_refuse_without_completion(self):
        _,_,completion=self.fixture()
        limits=U.Limits(max_candidate_edges=1)
        with self.assertRaisesRegex(U.Refusal,'Candidate edge ceiling'):self.call(completion,limits)
        self.assertFalse((self.output/'completion.json').exists())
        self.output.mkdir();self.output.rmdir()
        capsule=self.input/'eligible_metadata.npz'
        with capsule.open('ab') as f:f.write(b'x')
        with self.assertRaisesRegex(U.Refusal,'byte size differs'):self.call(completion)
        self.assertFalse(self.output.exists())

    def test_processed_scratch_and_output_caps(self):
        _,_,completion=self.fixture()
        with self.assertRaisesRegex(U.Refusal,'processed|spatial pair ceiling|Distinct spatial pair ceiling'):
            self.call(completion,U.Limits(max_processed_pairs=1))
        self.assertFalse(self.output.exists())
        with self.assertRaisesRegex(U.Refusal,'output cap'):
            self.call(completion,U.Limits(max_output_bytes=1))
        self.assertFalse(self.output.exists())
        with self.assertRaisesRegex(U.Refusal,'scratch cap'):
            self.call(completion,U.Limits(max_scratch_bytes=1))
        self.assertFalse(self.output.exists())

if __name__=='__main__':unittest.main()
