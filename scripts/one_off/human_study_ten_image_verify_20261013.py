#!/usr/bin/env python3
"""Independent artifact checks for the completed candidate-set deliverable."""
from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import urlparse, unquote
import datetime
import hashlib
import itertools
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
r = ROOT / 'outputs/human_study_20261001/set_design_10_20261013'
read = lambda p: json.loads(Path(p).read_text())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
a = read(r.parent/'reselection_20261013/sets_10images/ASSETS.json')
x = np.load(a['arrays']['profiles.npy']['path'])
c = np.load(a['arrays']['configuration64.npy']['path'])
env = np.load(a['arrays']['environment_rank10.npy']['path'])
g = np.load(r/'geography/geographic8.npy')
xy = np.load(a['arrays']['site_xy.npy']['path'])
complete = read(r/'sets/COMPLETE_SETS.json')
implementation = read(r/'sets/IMPLEMENTATION_CHECKS.json')
assert implementation['complete'] and implementation['index_sha256'] == sha(r/'sets/COMPLETE_SETS.json')
for binding in implementation['input_bindings'].values():
    assert sha(binding['path']) == binding['sha256'], binding['path']
audit = read(r/'temporal/CONSTRUCTION_PHOTO_AUDIT.json')
pairs = {p['pair_id']:p for p in audit['records'] if p.get('approved_for_main_temporal_arm')}
conjunction = read(r/'NATIONAL_CONJUNCTION_CONTEXT.json')
js = {s['set_id']:s for s in conjunction['sets']}
maxerr = 0.; results = []
for row in complete['sets']:
    s = read(row['path']); rr = s['profile_rows']
    assert len(s['singles']) == 6 and len(s['pair_ids']) == 2
    assert len(rr) == len(set(rr)) == 10
    assert len(s['post_core_rows']) == 8 and len(s['metrics']['pair_design']) == 45
    assert set(s['pair_ids']) <= set(pairs)
    assert js[s['set_id']]['profile_rows'] == rr
    for edge in s['metrics']['pair_design']:
        i,j = rr[edge['a']],rr[edge['b']]
        dsq = float(np.sum((x[i]-x[j])**2)); csq = float(np.sum((c[i]-c[j])**2))
        expect = [np.sqrt(max(0,dsq-csq)), np.sqrt(csq),
                  np.sqrt(np.mean((env[i]-env[j])**2)), np.linalg.norm(g[i]-g[j])]
        err = max(abs(v-edge['distances'][k]) for v,k in zip(expect,complete['distance_columns']))
        maxerr = max(maxerr,err)
    assert maxerr < 1e-6
    for p in s['temporal_pairs']:
        aa = pairs[p['pair_id']]
        assert [p['before_row'],p['after_row']] == [aa['held_asset_row_indices'][q] for q in ['before','after']]
        assert p['before_date'][:4] < '2022' and p['after_date'][:4] == '2026'
    ids=s['post_core_rows']
    md=min(np.linalg.norm(xy[i]-xy[j]) for i,j in itertools.combinations(ids,2))
    assert md>=1000
    results.append({'set_id':s['set_id'],'10_unique_endpoints':True,'6_singles_2_pairs':True,
                    '45_distances_reproduced':True,'minimum_place_separation_m':md,
                    'source_counts':s['metrics']['source_counts']})


class Parser(HTMLParser):
    def __init__(self):
        super().__init__(); self.ids=[]; self.refs=[]

    def handle_starttag(self,tag,attrs):
        d=dict(attrs)
        if 'id' in d: self.ids.append(d['id'])
        for k in ['src','href']:
            if k in d: self.refs.append(d[k])


p=Parser();p.feed((r/'SET_OPTIONS.html').read_text())
assert len(p.ids)==len(set(p.ids))
files=0
for ref in p.refs:
    if ref.startswith('#'): assert ref[1:] in p.ids,ref
    elif not urlparse(ref).scheme:
        assert (r/unquote(ref.split('#')[0])).exists(),ref
        files+=1
images=read(r/'REPORT_RECEIPT.json')['copied_original_photographs']
for im in images.values(): assert sha(r/im['path'])==im['sha256']
receipt={'schema':'human-study-ten-image-completion-v1','complete':True,
         'scope':'six computed candidate acquisition/exposure sets, not a participant-ready stimulus protocol or adopted final panel',
         'created_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'sets':results,
         'all_270_distances_max_abs_error':maxerr,'local_html_references_checked':files,
         'source_photos_copied_and_hash_verified':len(images),'browser_render_verified':False,
         'new_representation_fit':False,'gpu_used':False,'cloud_spend':0,'recommended_option':'SET06',
         'inputs':{str(f.relative_to(r)):sha(f) for f in [r/'SET_OPTIONS.html',r/'REPORT_RECEIPT.json',
                 r/'sets/COMPLETE_SETS.json',r/'NATIONAL_CONJUNCTION_CONTEXT.json',
                 r/'temporal/CONSTRUCTION_PHOTO_AUDIT.json',r/'temporal/GEOSPATIAL_RANKED_TEMPORAL_POOL.json',
                 r/'geography/DONE.json']+[Path(s['path']) for s in complete['sets']]},
         'implementation_audit_sha256':sha(r/'sets/IMPLEMENTATION_CHECKS.json'),
         'independent_metric_max_abs_error':implementation['maximum_absolute_numerical_error'],
         'verification_code_sha256':sha(__file__)}
(r/'COMPLETION.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps({k:v for k,v in receipt.items() if k not in ['sets','inputs']},indent=2))
