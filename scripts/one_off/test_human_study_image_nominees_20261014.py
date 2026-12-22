#!/usr/bin/env python3
import sys,json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from human_study_image_inventory_nominees_20261014 import OUT,UP,choose,save,sha
rng=np.random.default_rng(14)
for n in [1,17,150]:
 a=rng.random(n)<.3;b=rng.random(n)<.4;c=np.arange(n)//2;o=rng.permutation(n);off=n//3
 result,scanned=choose(o,off,a,b,c);expected=[[] for _ in range(4)]
 for row in np.roll(o,-off):
  role=0 if a[row] and b[row] else 1 if a[row] else 2 if b[row] else 3
  if len(expected[role])<2 and c[row] not in [c[x] for x in expected[role]]:expected[role].append(row)
 for role in range(4):assert result[role][result[role]>=0].tolist()==expected[role]
d=json.loads((OUT/'NOMINEES_PROGRESS.json').read_text());assert d['complete'];records=d['records'];index=pq.read_table(UP/'CANDIDATE_INDEX.parquet').to_pandas();assert set(index.id)=={r['pattern_id'] for r in records}
rows=[(r['features'],q) for r in records for q in r['roles']];samples=rng.choice(len(rows),512,replace=False);tiles=json.loads((UP/'TILES.json').read_text());starts=np.array([t['start_row'] for t in tiles]);thresholds=np.load(UP/'thresholds.npy');metadata=pq.read_table(UP/'metadata.parquet',columns=['global_index','capture_id']).to_pandas();maps={}
for i in samples:
 features,q=rows[i];row=q['metadata_row'];tile=int(np.searchsorted(starts,row,'right')-1)
 if tile not in maps:maps[tile]=np.load(UP/'tiles'/f'{tile:05d}.npy',mmap_mode='r')
 scores=maps[tile][row-starts[tile]];passes=[bool(scores[f//2]>=thresholds[1,1,f//2]) if f%2 else bool(scores[f//2]<=thresholds[1,0,f//2]) for f in features]
 role='joint' if all(passes) else 'a_only' if passes[0] else 'b_only' if passes[1] else 'neither';assert q['role']==role
 assert int(metadata.global_index.iloc[row])==q['global_index'] and int(metadata.capture_id.iloc[row])==q['capture_id']
save(OUT/'NOMINATION_AUDIT.json',dict(complete=True,all_patterns_present=True,patterns=len(records),independent_sampler_fixture_passed=True,direct_score_membership_checks=512,all_roles_exact=True,all_image_capture_identities_exact=True,input_sha256=sha(OUT/'NOMINEES_PROGRESS.json'),code_sha256=sha(__file__)))
print('PASS: all inventory IDs and 512 independently recomputed exact-image roles')
