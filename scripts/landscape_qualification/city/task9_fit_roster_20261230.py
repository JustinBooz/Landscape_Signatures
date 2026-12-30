"""Freeze the existing 372 fit/fit city-repeat edges before family qualification.

Metadata only. This roster permits engineering feature consistency/support checks,
not scientific effects, photographs, new inference or a reserved-track readout.
"""
import collections
import gzip
import hashlib
import json
import sqlite3
import time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex')
OUT = ROOT/'task9_family_qualification_20261230'
PREVIOUS = ROOT/'task9_city_comparison_20261230'
DB = ROOT/'C0_join/full_city_v3_run_20261223/identity.sqlite'
VIEWS = ROOT/'national_repeat_overlap_20261228/candidate_views_actual_v1_operation/run/candidate_views.jsonl.gz'
EDGES = ROOT/'national_repeat_overlap_20261228/shared_support_actual_v1_operation/run/candidate_edges.npy'
EXPOSURE = ROOT/'C0_join/visual_exposure/actual_operation_v2/run/exposure.parquet'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def main():
    start=time.monotonic()
    OUT.mkdir(exist_ok=True)
    assert not (OUT/'roster.json').exists(), 'Never overwrite frozen roster'
    prior=json.loads((PREVIOUS/'root_support_check.json').read_text())['input_bindings']
    st=DB.stat()
    assert (st.st_size,st.st_mtime_ns)==(prior['db_size'],prior['db_mtime_ns'])
    assert not Path(str(DB)+'-wal').exists()
    assert sha(VIEWS)==prior['views_sha256'] and sha(EDGES)==prior['edges_sha256']
    c=sqlite3.connect(f'file:{DB}?mode=ro&immutable=1',uri=True)
    c.row_factory=sqlite3.Row
    c.execute('PRAGMA temp_store=MEMORY')
    c.execute('CREATE TEMP TABLE chosen(idx INTEGER PRIMARY KEY,capture INTEGER,uid TEXT,slot INTEGER,nviews INTEGER)')
    source={}
    with gzip.open(VIEWS,'rt') as f:
        for line in f:
            x=json.loads(line);source[x['global_index']]=x
            c.execute('INSERT INTO chosen VALUES (?,?,?,?,?)',(x['global_index'],x['capture_id'],x['image_uid'],x['view_in_capture'],x['n_views_capture']))
    query='''SELECT o.*,cc.city,cc.source AS candidate_source,n.capture_id,n.usable_bits,
        cp.group_id,cp.sequence_id,cp.capture_track,cp.capture_e,cp.capture_n,
        cp.capture_supported,cp.development_only,cp.date_resolution,tc.role AS territory_role,
        tg.all_in_train,tg.unknown_member_coordinate,tg.min_dist_reserved_m,
        v.slot AS view_in_capture,v.nviews AS n_views_capture
        FROM chosen v JOIN observations o ON o.global_index=v.idx AND o.image_uid=v.uid
        JOIN candidates cc ON cc.global_index=v.idx AND cc.image_uid=v.uid
        JOIN native_rows n ON n.global_index=v.idx AND n.capture_id=v.capture
        JOIN captures cp USING(capture_id) JOIN territory_capture tc USING(capture_id)
        JOIN territory_group tg USING(group_id)
        WHERE o.status='ok' AND cp.capture_track=0 AND tc.role='train'
        AND tg.all_in_train=1 AND tg.unknown_member_coordinate=0 AND cc.city='zurich' '''
    groups=collections.defaultdict(list)
    for row in c.execute(query):groups[row['capture_id']].append(dict(row))
    groups={k:v for k,v in groups.items() if len(v)==4 and {x['view_in_capture'] for x in v}=={0,1,2,3} and all(x['n_views_capture']==4 for x in v)}
    pairs=[]
    for edge in np.load(EDGES,mmap_mode='r'):
        if float(edge['distance_m'])<=10 and int(edge['id_a']) in groups and int(edge['id_b']) in groups:
            pairs.append({k:edge[k].item() for k in edge.dtype.names})
    assert len(pairs)==372, len(pairs)
    ids={p[k] for p in pairs for k in ('id_a','id_b')}
    rows=sorted([r for i in ids for r in groups[i]],key=lambda r:r['global_index'])
    exposure=pq.read_table(EXPOSURE,columns=['global_index','this_model_track_role','capture_id','group_id']).to_pydict()
    wanted={r['global_index'] for r in rows}
    projected={i:(role,cap,g) for i,role,cap,g in zip(*(exposure[k] for k in ('global_index','this_model_track_role','capture_id','group_id'))) if i in wanted}
    assert set(projected)==wanted
    for row in rows:
        i=row['global_index']
        assert projected[i]==(0,row['capture_id'],row['group_id'])
        assert row['E_bits_hex']==row['usable_bits']
        row['original_metadata']=source[i]['original_metadata']
        row['native_banks']=source[i]['banks']
    after=DB.stat()
    assert (st.st_ino,st.st_size,st.st_mtime_ns)==(after.st_ino,after.st_size,after.st_mtime_ns)
    for name,items in [('images.jsonl',rows),('pairs.jsonl',pairs)]:
        p=OUT/name
        with p.open('x') as f:
            for x in items:f.write(json.dumps(x,sort_keys=True)+'\n')
    receipt={'schema':'task9_fit_family_qualification_roster_v1','authorization':'User Continue after Task9 support checkpoint; existing-data dictionary and exact family-support checks.',
        'allowed_operation':'Selected saved-feature consistency/support qualification only; no landscape outcome, photograph decode or new vision inference.',
        'image_count':len(rows),'capture_count':len(ids),'candidate_pair_count':len(pairs),'city':'zurich','source':'mapillary_pano_ch',
        'all_model_tracks_fit':True,'all_whole_groups_known_training':True,'hard_max_offset_m':10,
        'source_groups':len({r['group_id'] for r in rows}),'shards':len({r['embedding_file'] for r in rows}),
        'input_bindings':{'c0_sha256_reused':prior['db_sha256_reused_verified_this_turn'],'c0_stat':{'inode':st.st_ino,'bytes':st.st_size,'mtime_ns':st.st_mtime_ns},'views_sha256':sha(VIEWS),'edges_sha256':sha(EDGES),'exposure_sha256':sha(EXPOSURE)},
        'files':{name:{'path':str(OUT/name),'sha256':sha(OUT/name),'bytes':(OUT/name).stat().st_size} for name in ('images.jsonl','pairs.jsonl')},
        'selection_rule':'All previously counted <=10m exact four-view Zurich edges with both captures in fit track and known whole-group training; no feature selection.',
        'limitations':['Candidate pairs share captures and are not independent observations.','Recorded revisit provenance does not certify all exclusion, matched resolution/crop or heading invariance requirements.','No scientific experiment is frozen by this engineering roster.'],
        'wall_seconds':time.monotonic()-start,'source_script_sha256':sha(Path(__file__))}
    (OUT/'roster.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({k:receipt[k] for k in ('image_count','capture_count','candidate_pair_count','source_groups','shards','wall_seconds')}))

if __name__=='__main__':main()
