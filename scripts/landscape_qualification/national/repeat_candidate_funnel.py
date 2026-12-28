"""Finite, candidate-only repeat metadata screen. No type/protection selection."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from graph_pipeline.explanatory_axes.multilevel import schema as S

BASE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/national_repeat_overlap_20261228')
ROOT = Path(__file__).resolve().parents[3]
CAP_READ = 64 * 1024 * 1024  # bounded corrected pass; root reserves separate review reads
CAP_OUT = 15 * 1024 * 1024  # leave 1 MiB for independent review
EARLIEST_MS = 946_684_800_000  # identity.py producer epoch-ms validity bounds
AS_OF_MS = 1_790_985_599_999
TERRITORY_ROLES = {'train', 'validation', 'challenge', 'unknown'}
EXPECTED = {'candidate_edges.npy': '120ec627e0a1b2ba575e76d14b96f7388840515cfdaf22304ec7d34c16dd6f38',
            'candidate_edge_roles.parquet': '06ed98d02ad76da187e7f464c7889b889d6c116809ba39947a1bde25c4f85df5',
            'candidate_endpoints.parquet': 'a2099cc2d5b77d199b3766e298127bc257dc9bfc75ae15605352b6ed2888afb5',
            'candidate_rows.jsonl.gz': 'cbfffd52547c7f1d59e33a04ffc230b5aeb25abde0ecd98a565b4c975bf4d796',
            'candidate_views.jsonl.gz': '855b4a9efcbe3a3fcf31b63da2b1a385ec75bc42effd5e209f2cb5b45c10a935'}
SOURCES = {
    'candidate_edges.npy': BASE/'shared_support_actual_v1_operation/run/candidate_edges.npy',
    'candidate_edge_roles.parquet': BASE/'candidate_roles_actual_v1_operation/run/candidate_edge_roles.parquet',
    'candidate_endpoints.parquet': BASE/'candidate_roles_actual_v1_operation/run/candidate_endpoints.parquet',
    'candidate_rows.jsonl.gz': BASE/'candidate_views_actual_v1_operation/run/candidate_rows.jsonl.gz',
    'candidate_views.jsonl.gz': BASE/'candidate_views_actual_v1_operation/run/candidate_views.jsonl.gz',
}
COMPLETIONS = {
    'candidate_edges.npy': BASE/'shared_support_actual_v1_operation/run/completion.json',
    'candidate_edge_roles.parquet': BASE/'candidate_roles_actual_v1_operation/run/completion.json',
    'candidate_endpoints.parquet': BASE/'candidate_roles_actual_v1_operation/run/completion.json',
    'candidate_rows.jsonl.gz': BASE/'candidate_views_actual_v1_operation/run/completion.json',
    'candidate_views.jsonl.gz': BASE/'candidate_views_actual_v1_operation/run/completion.json',
}

class Meter:
    def __init__(self): self.read = 0; self.decompressed = 0; self.written = 0
    def load(self, path):
        b = Path(path).read_bytes(); self.read += len(b); self.check(); return b
    def check(self):
        if self.read + self.decompressed > CAP_READ: raise RuntimeError('logical read cap exceeded')
        if self.written > CAP_OUT: raise RuntimeError('output cap exceeded')

def canonical(obj): return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False)
def sha(b): return hashlib.sha256(b).hexdigest()
def decode_jsonl(raw, meter):
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as f: data = f.read()
    meter.decompressed += len(data); meter.check()
    return [json.loads(line) for line in data.splitlines()]

def _date(value):
    # The retained original manifest field is text. Only the producer's exact
    # epoch-ms representation supports this millisecond-separation diagnostic.
    if not isinstance(value, str) or re.fullmatch(r'[0-9]{12,13}', value) is None:
        return None
    try:
        ms = int(value)
        if not EARLIEST_MS <= ms <= AS_OF_MS: return None
        d = datetime.fromtimestamp(ms/1000, timezone.utc)
        return (ms, d.year, d.month)
    except (TypeError, ValueError, OverflowError, OSError): return None

def build_capture_views(rows, views):
    """Require all four canonical slots and exact UID match in every native bank."""
    by_row = defaultdict(list); by_view = defaultdict(list)
    for r in rows:
        if type(r.get('capture_id')) is not int or type(r.get('global_index')) is not int or type(r.get('view_slot')) is not str or not r['view_slot']:
            raise RuntimeError('archive identity/slot schema mismatch')
        if type(r.get('row_role')) is not int or r['row_role'] not in (0,1) or type(r.get('support_status')) is not int or r['support_status'] not in range(len(S.SUPPORT_STATUS)):
            raise RuntimeError('archive row role/support enum mismatch')
        if type(r.get('is_supported_population_view')) is not bool or not isinstance(r.get('original_image_uid'),str) or not r['original_image_uid']:
            raise RuntimeError('archive support/UID schema mismatch')
        by_row[r['capture_id']].append(r)
    for v in views:
        if type(v.get('capture_id')) is not int or type(v.get('global_index')) is not int or type(v.get('view_slot')) is not str or not v['view_slot']:
            raise RuntimeError('view identity/slot schema mismatch')
        if type(v.get('view_in_capture')) is not int or v['view_in_capture']<0 or not isinstance(v.get('image_uid'),str) or not v['image_uid']:
            raise RuntimeError('view ordinal/UID schema mismatch')
        by_view[v['capture_id']].append(v)
    out = {}
    for cid, rr in by_row.items():
        vv = by_view.get(cid, [])
        dates = {_date(r.get('original_capture_date')) for r in rr}
        if len(dates) != 1: raise RuntimeError(f'conflicting capture date {cid}')
        slot_rows = {r['view_slot']:r for r in rr}
        if len(slot_rows) != len(rr): raise RuntimeError(f'duplicate canonical slot {cid}')
        slot_views = {v['view_slot']:v for v in vv}
        if len(slot_views) != len(vv): raise RuntimeError(f'duplicate supported slot {cid}')
        bank_ok = True
        for v in vv:
            uid = v['image_uid']
            banks = v.get('banks', {})
            if not isinstance(banks,dict) or set(banks) != {'7b','aim','vjepa2'}: bank_ok=False
            else:
                for b in banks.values():
                    if not isinstance(b,dict) or b.get('image_uid')!=uid or any(type(b.get(k)) is not int or b[k]<0 for k in ('global_index','file_index','row_index_in_file')) or not isinstance(b.get('embedding_file'),str) or not b['embedding_file']:
                        bank_ok=False
            r = slot_rows.get(v['view_slot'])
            if r is None or r['global_index']!=v['global_index'] or r['original_image_uid']!=uid or not r['is_supported_population_view'] or r['row_role']!=0 or r['support_status']!=S.SUPPORT_CODE['supported']:
                bank_ok=False
            if v.get('original_metadata',{}).get('capture_date')!=r['original_capture_date']:
                bank_ok=False
        full = len(rr)==4 and len(vv)==4 and set(slot_rows)==set(slot_views) and {v['view_in_capture'] for v in vv}=={0,1,2,3} and bank_ok
        out[cid] = {'date': next(iter(dates)), 'archive_rows':len(rr), 'supported_views':len(vv), 'four_views_native_exact':bool(full), 'native_exact':bool(bank_ok)}
    if set(by_view) - set(by_row): raise RuntimeError('view without archive row')
    return out

def _py(x):
    if isinstance(x, np.generic): return x.item()
    return x

def _track(value):
    if type(value) is not int or not 0<=value<len(S.CAPTURE_TRACK):
        raise RuntimeError('capture track enum mismatch')
    return value

def _role(value):
    if type(value) is not str or value not in TERRITORY_ROLES:
        raise RuntimeError('territory role enum mismatch')
    return value

def funnel(edges, role_rows, endpoints, captures):
    ep={r['capture_id']:r for r in endpoints}
    if len(ep)!=len(endpoints): raise RuntimeError('duplicate endpoint ID')
    if len(edges)!=len(role_rows): raise RuntimeError('edge/role cardinality mismatch')
    ids={int(e['id_a']) for e in edges}|{int(e['id_b']) for e in edges}
    if set(ep)!=ids or set(captures)!=ids: raise RuntimeError('missing endpoint or extra endpoint metadata')
    for cid,row in ep.items():
        if type(cid) is not int or type(row.get('group_id')) is not int or row['group_id']<0:
            raise RuntimeError('endpoint identity/group schema mismatch')
        _track(row.get('capture_track'));_role(row.get('territory_role'))
        for k in ('group_all_in_train','group_unknown_member_coordinate','panel','development_only','dev_sample'):
            if type(row.get(k)) is not bool: raise RuntimeError('endpoint flag schema mismatch')
    out=[]
    for i,(e,r) in enumerate(zip(edges,role_rows)):
        a,b=int(e['id_a']),int(e['id_b'])
        if (a,b)!=(int(r['id_a']),int(r['id_b'])): raise RuntimeError(f'edge/role identity mismatch {i}')
        if a not in ep or b not in ep or a not in captures or b not in captures: raise RuntimeError(f'missing endpoint {i}')
        if a==b: raise RuntimeError(f'self edge {i}')
        for side,cid in (('a',a),('b',b)):
            endpoint=ep[cid]
            track=_track(r.get(f'capture_track_{side}'))
            if track!=_track(endpoint['capture_track']) or track!=int(e[f'track_{side}']):
                raise RuntimeError(f'edge/role/endpoint track identity mismatch {i}')
            if _role(r.get(f'territory_role_{side}'))!=endpoint['territory_role'] or r.get(f'group_id_{side}')!=endpoint['group_id']:
                raise RuntimeError(f'edge/endpoint role or group identity mismatch {i}')
            for k in ('group_all_in_train','group_unknown_member_coordinate','panel','development_only','dev_sample'):
                v=r.get(f'{k}_{side}')
                if type(v) is not bool or v!=endpoint[k]: raise RuntimeError(f'edge/endpoint {k} mismatch {i}')
            if int(e[f'dev_{side}'])!=int(endpoint['development_only']):
                raise RuntimeError(f'edge/endpoint development flag mismatch {i}')
        if type(r.get('same_dependence_group')) is not bool or r['same_dependence_group']!=(ep[a]['group_id']==ep[b]['group_id']):
            raise RuntimeError(f'dependence group identity mismatch {i}')
        for k in ('distance_m','seq_a','seq_b','creator_id'):
            if r.get(k)!=_py(e[k]): raise RuntimeError(f'edge/role {k} identity mismatch {i}')
        ca,cb=captures[a],captures[b]
        da,db=ca['date'],cb['date']
        train_track = r['capture_track_a']==S.TRACK_CODE['fit'] and r['capture_track_b']==S.TRACK_CODE['fit']
        train_territory = r['territory_role_a']=='train' and r['territory_role_b']=='train'
        group_train = bool(r['group_all_in_train_a']) and bool(r['group_all_in_train_b'])
        group_known = not bool(r['group_unknown_member_coordinate_a']) and not bool(r['group_unknown_member_coordinate_b'])
        four = ca['four_views_native_exact'] and cb['four_views_native_exact']
        rec={'edge_index':i,'id_a':a,'id_b':b,'distance_m':float(e['distance_m']),
             'radius_5m':float(e['distance_m'])<=5,'radius_10m':float(e['distance_m'])<=10,'radius_20m':float(e['distance_m'])<=20,
             'seq_a':int(e['seq_a']),'seq_b':int(e['seq_b']),'creator_id':int(e['creator_id']),
             'group_id_a':_py(r['group_id_a']),'group_id_b':_py(r['group_id_b']),
             'same_dependence_group':bool(r['same_dependence_group']),
             'capture_track_a':r['capture_track_a'],'capture_track_b':r['capture_track_b'],
             'territory_role_a':str(r['territory_role_a']),'territory_role_b':str(r['territory_role_b']),
             'panel_a':bool(r['panel_a']),'panel_b':bool(r['panel_b']),
             'development_only_a':bool(r['development_only_a']),'development_only_b':bool(r['development_only_b']),
             'dev_sample_a':bool(r['dev_sample_a']),'dev_sample_b':bool(r['dev_sample_b']),
             'group_all_in_train_a':bool(r['group_all_in_train_a']),'group_all_in_train_b':bool(r['group_all_in_train_b']),
             'group_unknown_member_coordinate_a':bool(r['group_unknown_member_coordinate_a']),
             'group_unknown_member_coordinate_b':bool(r['group_unknown_member_coordinate_b']),
             'group_min_dist_reserved_m_a':_py(r['group_min_dist_reserved_m_a']),
             'group_min_dist_reserved_m_b':_py(r['group_min_dist_reserved_m_b']),
             'archive_rows_a':ca['archive_rows'],'archive_rows_b':cb['archive_rows'],
             'supported_views_a':ca['supported_views'],'supported_views_b':cb['supported_views'],
             'four_views_native_exact_a':ca['four_views_native_exact'],'four_views_native_exact_b':cb['four_views_native_exact'],
             'date_ms_a':da[0] if da else None,'date_ms_b':db[0] if db else None,
             'same_calendar_month':bool(da and db and da[2]==db[2]),
             'chronological_a_before_b':bool(da and db and da[0]<db[0]),
             'separation_at_least_365_days':bool(da and db and db[0]-da[0]>=365*86400*1000),
             'train_track_both':train_track,'train_territory_both':train_territory,
             'group_train_both':group_train,'group_coordinates_known_both':group_known,
             'four_views_native_exact_both':four,
             'measured_intersection':bool(train_track and train_territory and group_train and group_known and four),
             'official_type_stage':'unrun_no_bound_candidate_type_mapping',
             'protection_cutoff_stage':'unrun_no_bound_cutoff'}
        out.append(rec)
    return out

def summarize(records, n_captures, n_rows, n_views):
    out={'edges':len(records),'captures':n_captures,'archive_rows':n_rows,'supported_views':n_views,'radii':{}}
    for radius in (5,10,20):
        rr=[r for r in records if r[f'radius_{radius}m']]
        ids=Counter(x for r in rr for x in (r['id_a'],r['id_b']))
        groups={(r['seq_a'],r['seq_b']) for r in rr}
        out['radii'][str(radius)]={'edges':len(rr),'unique_endpoints':len(ids),'active_sequence_pairs':len(groups),
          'creators':len({r['creator_id'] for r in rr}),'max_endpoint_reuse':max(ids.values(),default=0),
          'edges_with_reused_endpoint':sum(ids[r['id_a']]>1 or ids[r['id_b']]>1 for r in rr),
          'same_dependence_group':sum(r['same_dependence_group'] for r in rr),
          'train_track_both':sum(r['train_track_both'] for r in rr),
          'train_territory_both':sum(r['train_territory_both'] for r in rr),
          'group_train_both':sum(r['group_train_both'] for r in rr),
          'group_coordinates_known_both':sum(r['group_coordinates_known_both'] for r in rr),
          'four_views_native_exact_both':sum(r['four_views_native_exact_both'] for r in rr),
          'measured_intersection':sum(r['measured_intersection'] for r in rr),
          'chronological_date_match':sum(r['chronological_a_before_b'] and r['same_calendar_month'] and r['separation_at_least_365_days'] for r in rr),
          'development_only_both':sum(r['development_only_a'] and r['development_only_b'] for r in rr),
          'panel_both':sum(r['panel_a'] and r['panel_b'] for r in rr),
          'dev_sample_both':sum(r['dev_sample_a'] and r['dev_sample_b'] for r in rr)}
    return out

def actual(outdir):
    start=time.monotonic(); meter=Meter(); outdir=Path(outdir); outdir.mkdir(parents=True,exist_ok=False)
    completion_cache={}
    for p in sorted(set(COMPLETIONS.values())):
        completion_cache[p]=json.loads(meter.load(p))
    checks={}
    raw={}
    for name,path in SOURCES.items():
        expected=EXPECTED[name]
        if completion_cache[COMPLETIONS[name]]['output_sha256'][name]!=expected: raise RuntimeError(f'completion mismatch: {name}')
        b=meter.load(path); digest=sha(b)
        if digest!=expected: raise RuntimeError(f'input SHA mismatch: {name}')
        checks[name]={'sha256':digest,'bytes':len(b)};raw[name]=b
    for ck in ('qualification_national_repeat_shared_support_checkpoint_20261228.json','qualification_national_repeat_roles_checkpoint_20261228.json','qualification_national_repeat_views_checkpoint_20261228.json'):
        p=ROOT/'v2'/ck; checks[ck]={'sha256':sha(meter.load(p)),'bytes':p.stat().st_size}
    edges=np.load(io.BytesIO(raw['candidate_edges.npy']),allow_pickle=False)
    role_rows=pq.read_table(io.BytesIO(raw['candidate_edge_roles.parquet'])).to_pylist()
    endpoints=pq.read_table(io.BytesIO(raw['candidate_endpoints.parquet'])).to_pylist()
    rows=decode_jsonl(raw['candidate_rows.jsonl.gz'],meter)
    views=decode_jsonl(raw['candidate_views.jsonl.gz'],meter)
    captures=build_capture_views(rows,views)
    if (len(edges),len(endpoints),len(captures),len(rows),len(views))!=(13675,6633,6633,26532,26523): raise RuntimeError('fixed candidate cardinality mismatch')
    records=funnel(edges,role_rows,endpoints,captures)
    summary=summarize(records,len(captures),len(rows),len(views))
    if [summary['radii'][str(x)]['edges'] for x in (5,10,20)]!=[1213,4372,13675]: raise RuntimeError('nested-radius closure mismatch')
    if summary['radii']['20']['train_track_both']!=5187:
        raise RuntimeError('independent fit|fit role count closure mismatch')
    train_joint=sum(r['train_track_both'] and r['train_territory_both'] and r['group_train_both'] and r['group_coordinates_known_both'] for r in records)
    if train_joint!=4562:
        raise RuntimeError('independent fit|fit + train/train + whole-group joint closure mismatch')
    summary['independent_role_joint_closure']={'fit_fit_20m':5187,'fit_fit_train_train_whole_group_known_20m':4562}
    path=outdir/'all_edges.jsonl.gz'
    with path.open('wb') as dest:
        with gzip.GzipFile(fileobj=dest,mode='wb',filename='',mtime=0,compresslevel=6) as f:
            for r in records: f.write((canonical(r)+'\n').encode())
    meter.written+=path.stat().st_size;meter.check()
    summary['stages']={'official_type':'unrun_no_bound_candidate_type_mapping','protection_cutoff':'unrun_no_bound_cutoff','matching':'unrun_no_registered_rule_selected'}
    summary['source_discovery']={'official_stl_membership_bytes':140345848,'official_stl_polygon_sidecars_bytes':2687653,
      'candidate_coordinates_in_retained_artifacts':False,'territory_buffer_table_is_descriptive':True}
    sp=outdir/'summary.json'; sp.write_text(canonical(summary)+'\n');meter.written+=sp.stat().st_size;meter.check()
    output_sha={}
    for p in (path,sp): output_sha[p.name]=sha(meter.load(p))
    completion={'schema':'repeat_candidate_funnel_completion_v1','inputs':checks,'output_sha256':output_sha,
      'logical_read_bytes_including_decompression_and_output_readback':meter.read+meter.decompressed,
      'input_and_output_file_read_bytes':meter.read,'decompressed_jsonl_bytes':meter.decompressed,
      'output_bytes_before_completion':meter.written,'wall_seconds_before_completion':time.monotonic()-start,
      'no_outcome_or_feature_access':True,'later_stages_unrun':True}
    cp=outdir/'completion.json'; cb=(canonical(completion)+'\n').encode()
    if meter.written+len(cb)>CAP_OUT: raise RuntimeError('completion output cap exceeded')
    cp.write_bytes(cb)
    print(canonical({'summary':summary,'completion':str(cp)}))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);actual(ap.parse_args().output)
