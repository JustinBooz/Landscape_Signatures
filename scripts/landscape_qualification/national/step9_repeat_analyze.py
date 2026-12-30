#!/usr/bin/env python3
"""Frozen-metadata Step 9 repeat plan and streaming descriptive analysis.

`plan` reads metadata only and freezes quartets and wrong-place assignments.
`analyze` requires a completed measurement run. The two commands are separate
so feature outcomes cannot influence matching, retention or control draws.
"""
from __future__ import annotations

import argparse
from collections import defaultdict, OrderedDict
import hashlib
import json
import math
import os
from pathlib import Path
import time
from zipfile import ZipFile

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

from step9_repeat_measure import ROOT as MEASURE, capture_path, manifest_rows, unit_path, sha_file


ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_repeat_validation_20261230/analysis')
PROTOCOL = Path(__file__).resolve().parents[3]/'v2/step9_repeat_validation_protocol_20261230.md'
SEED = 20261230
CONTROL_DRAWS = 99
CONTROL_ATTEMPTS = 990
MIN_DISTANCE_M = 100.0
MAX_DISTANCE_M = 500.0
METRICS = (
    ('dense','content'),('dense','K2'),('dense','K3'),
    ('dense','vertical1'),('dense','vertical2'),
    ('national_sparse','content'),('national_sparse','K2'),('national_sparse','K3'),
    ('cls_raw_L12','content'),('cls_raw_L12','K2'),
    ('cls_conditional_L12','content'),('cls_conditional_L12','K2'),
    ('cls_raw_L18','content'),('cls_raw_L18','K2'),
    ('cls_conditional_L18','content'),('cls_conditional_L18','K2'))
PRIMARY = (('dense','content'),('dense','K2'))


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n')
    os.replace(tmp,path)


def check_sha(value) -> bool:
    return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)


def read_manifest(path: Path) -> tuple[bytes,dict]:
    if path.stat().st_size > 25*1024**2:
        raise ValueError('Metadata manifest exceeds 25 MiB bound')
    raw = path.read_bytes()
    obj = json.loads(raw)
    if (obj.get('schema') != 'step9_repeat_analysis_manifest/1'
            or not check_sha(obj.get('measurement_plan_sha256'))
            or not check_sha(obj.get('eligibility_manifest_sha256'))
            or not check_sha(obj.get('protocol_sha256'))
            or not isinstance(obj.get('strata'),list)):
        raise ValueError('Frozen analysis metadata manifest schema/bindings invalid')
    seen_strata, seen_pairs = set(), set()
    for stratum in obj['strata']:
        sid = stratum.get('stratum_id')
        if not isinstance(sid,str) or not sid or sid in seen_strata:
            raise ValueError('Stratum ID missing/duplicated')
        seen_strata.add(sid)
        if (stratum.get('arm') not in ('primary_season_matched','other_month')
                or not isinstance(stratum.get('area_id'),str)
                or not isinstance(stratum.get('stl_type'),int)
                or stratum.get('provider') != 'google'
                or not isinstance(stratum.get('ordered_datepair'),str)
                or stratum.get('width') not in (512,1024)
                or not isinstance(stratum.get('expected_all_quartets'),int)
                or stratum['expected_all_quartets']<0
                or not isinstance(stratum.get('repeat_pairs'),list)):
            raise ValueError(f'Stratum fields invalid: {sid}')
        for pair in stratum['repeat_pairs']:
            pid = pair.get('pair_id')
            if not isinstance(pid,str) or not pid or pid in seen_pairs:
                raise ValueError(f'Repeat pair ID missing/duplicated: {sid}')
            seen_pairs.add(pid)
            xy = pair.get('midpoint_EN')
            if (not isinstance(pair.get('place_id'),str)
                    or not isinstance(pair.get('dependency_group'),str)
                    or not isinstance(pair.get('early_key'),str)
                    or not isinstance(pair.get('late_key'),str)
                    or pair['early_key']==pair['late_key']
                    or not pair['early_key'].startswith('google:')
                    or not pair['late_key'].startswith('google:')
                    or not isinstance(xy,list) or len(xy)!=2
                    or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in xy)
                    or not isinstance(pair.get('offset_m'),(int,float))
                    or not 0 <= pair['offset_m'] <= 10):
                raise ValueError(f'Repeat-pair identity/position/offset invalid: {pid}')
    return raw,obj


def graph_pairs(pairs: list[dict]) -> list[tuple[int,int,float]]:
    if len(pairs)<2:
        return []
    coords=np.array([p['midpoint_EN'] for p in pairs],np.float64)
    tree=cKDTree(coords)
    result=[]
    for i,j in sorted(tree.query_pairs(MAX_DISTANCE_M,output_type='set')):
        d=float(np.linalg.norm(coords[i]-coords[j]))
        if MIN_DISTANCE_M <= d <= MAX_DISTANCE_M and pairs[i]['place_id']!=pairs[j]['place_id']:
            result.append((i,j,d))
    return result


def quartets(pairs: list[dict]) -> list[dict]:
    out=[]
    for i,j,d in graph_pairs(pairs):
        a,b=pairs[i],pairs[j]
        if len({a['early_key'],a['late_key'],b['early_key'],b['late_key']})<4:
            continue
        out.append({'pair_a':a['pair_id'],'pair_b':b['pair_id'],
                    'place_a':a['place_id'],'place_b':b['place_id'],
                    'midpoint_distance_m':d,
                    'dependency_groups':sorted({a['dependency_group'],b['dependency_group']}),
                    'offset_strata':sorted([offset_group(a['offset_m']),offset_group(b['offset_m'])])})
    return out


def offset_group(offset: float) -> str:
    return '0-3m' if offset<=3 else '>3-5m' if offset<=5 else '>5-10m'


def greedy_pairs(pairs: list[dict]) -> list[dict]:
    used_keys=set()
    out=[]
    for pair in sorted(pairs,key=lambda p:(p['offset_m'],p['early_key'],p['late_key'],p['place_id'],p['pair_id'])):
        if pair['early_key'] in used_keys or pair['late_key'] in used_keys:
            continue
        out.append(pair)
        used_keys.update((pair['early_key'],pair['late_key']))
    return out


def constrained_controls(pairs: list[dict], observed: list[dict], sid: str) -> dict:
    n=len(pairs)
    if n<4 or not observed:
        return {'status':'unrun','reason':'Fewer than four disjoint places or no eligible quartets',
                'attempts':0,'unique_assignments':0,'draws':[]}
    if len({p['place_id'] for p in pairs}) != n:
        return {'status':'unrun','reason':'Capture-disjoint repeat pairs do not have unique place identities',
                'attempts':0,'unique_assignments':0,'draws':[]}
    coords=np.array([p['midpoint_EN'] for p in pairs],np.float64)
    edges=graph_pairs(pairs)
    if not edges:
        return {'status':'unrun','reason':'No 100-500 m wrong-place edges',
                'attempts':0,'unique_assignments':0,'draws':[]}
    adjacency={frozenset((i,j)) for i,j,_ in edges}
    rows=np.array([i for i,j,_ in edges]+[j for i,j,_ in edges],int)
    cols=np.array([j for i,j,_ in edges]+[i for i,j,_ in edges],int)
    by_id={p['pair_id']:i for i,p in enumerate(pairs)}
    orig=[(by_id[q['pair_a']],by_id[q['pair_b']],q) for q in observed]
    # The stratum ID seeds independently; adding another stratum cannot alter
    # earlier assignments. Costs are positive on the sparse eligible graph.
    seed=int.from_bytes(hashlib.sha256(f'{SEED}:{sid}'.encode()).digest()[:8],'big')
    rng=np.random.default_rng(seed)
    draws=[]; seen=set(); attempts=0
    while attempts<CONTROL_ATTEMPTS and len(draws)<CONTROL_DRAWS:
        attempts+=1
        costs=1.0+rng.random(len(rows))
        matrix=csr_matrix((costs,(rows,cols)),shape=(n,n))
        try:
            row_ind,col_ind=min_weight_full_bipartite_matching(matrix)
        except ValueError:
            return {'status':'unrun','reason':'No full sparse bipartite matching',
                    'attempts':attempts,'unique_assignments':0,'draws':[]}
        assignment=np.empty(n,dtype=int)
        assignment[row_ind]=col_ind
        sigma=tuple(map(int,assignment))
        if sigma in seen:
            continue
        seen.add(sigma)
        kept=[]
        for i,j,q in orig:
            si,sj=sigma[i],sigma[j]
            if si in (i,j) or sj in (i,j) or frozenset((si,sj)) not in adjacency:
                continue
            kept.append([q['pair_a'],q['pair_b']])
        if kept:
            draws.append({'assignment_place_ids':[pairs[j]['place_id'] for j in sigma],
                          'retained_pair_id_pairs':kept,
                          'retained_count':len(kept),'retained_fraction':len(kept)/len(observed)})
    if len(draws)!=CONTROL_DRAWS:
        return {'status':'unrun','reason':'99 distinct retained assignments unavailable within 990 attempts',
                'attempts':attempts,'unique_assignments':len(seen),
                'valid_retained_assignments':len(draws),'draws':[]}
    return {'status':'frozen','attempts':attempts,'unique_assignments':len(seen),
            'draws':draws,'eligible_wrong_place_edges':len(rows),
            'place_ids':[p['place_id'] for p in pairs],
            'pair_ids':[p['pair_id'] for p in pairs]}


def plan(manifest: Path) -> None:
    raw,metadata=read_manifest(manifest)
    if PROTOCOL.stat().st_size>500_000 or sha_file(PROTOCOL)!=metadata['protocol_sha256']:
        raise ValueError('Bound repeat protocol differs')
    measurement_plan_path=MEASURE/'plan.json'
    if not measurement_plan_path.is_file() or sha_file(measurement_plan_path)!=metadata['measurement_plan_sha256']:
        raise ValueError('Frozen measurement plan missing or differs')
    measure_plan=json.loads(measurement_plan_path.read_text())
    if measure_plan['manifest_sha256']!=metadata['eligibility_manifest_sha256']:
        raise ValueError('Blind eligibility binding differs from measurement plan')
    _,accepted,_=manifest_rows(Path(measure_plan['manifest_path']))
    available={row['key']:set(row['needed_widths']) for row in accepted}
    ROOT.mkdir(parents=True,exist_ok=True)
    target=ROOT/'plan.json'
    if target.exists():
        old=json.loads(target.read_text())
        if (old.get('manifest_sha256')!=digest(raw)
                or old.get('script_sha256')!=sha_file(Path(__file__))
                or old.get('protocol_sha256')!=metadata['protocol_sha256']):
            raise RuntimeError('Existing metadata plan differs; do not replace frozen sources')
        return
    strata=[]
    for stratum in metadata['strata']:
        pairs=stratum['repeat_pairs']
        if any(stratum['width'] not in available.get(key,set())
               for pair in pairs for key in (pair['early_key'],pair['late_key'])):
            raise ValueError(f'Unmeasured or ineligible capture/width in {stratum["stratum_id"]}')
        all_q=quartets(pairs)
        if len(all_q)!=stratum['expected_all_quartets']:
            raise ValueError(f'Enumerated all-quartet count differs from frozen expected count: {stratum["stratum_id"]}')
        selected=greedy_pairs(pairs)
        greedy_q=quartets(selected)
        control=constrained_controls(selected,greedy_q,stratum['stratum_id'])
        strata.append({'stratum_id':stratum['stratum_id'],'arm':stratum['arm'],
                       'area_id':stratum['area_id'],'stl_type':stratum['stl_type'],
                       'provider':stratum['provider'],'ordered_datepair':stratum['ordered_datepair'],
                       'width':stratum['width'],'repeat_pairs':pairs,
                       'all_quartets':all_q,'greedy_pair_ids':[p['pair_id'] for p in selected],
                       'greedy_quartets':greedy_q,'control':control,
                       'matching_density':{
                           'all_repeat_pairs':len(pairs),'distinct_places_all':len({p['place_id'] for p in pairs}),
                           'all_quartets':len(all_q),'greedy_repeat_pairs':len(selected),
                           'distinct_places_greedy':len(selected),'greedy_quartets':len(greedy_q)}})
    record={'schema':'step9_repeat_analysis_plan/1','status':'frozen_metadata_only',
            'manifest_path':str(manifest.resolve()),'manifest_sha256':digest(raw),
            'measurement_plan_sha256':metadata['measurement_plan_sha256'],
            'eligibility_manifest_sha256':metadata['eligibility_manifest_sha256'],
            'protocol_sha256':metadata['protocol_sha256'],
            'script_sha256':sha_file(Path(__file__)),'seed':SEED,
            'distance_band_m':[MIN_DISTANCE_M,MAX_DISTANCE_M],
            'control_draws':CONTROL_DRAWS,'control_attempt_limit':CONTROL_ATTEMPTS,
            'control_interpretation':'descriptive constrained generated references; not uniform null draws; no p-values or zero-center claim',
            'strata':strata}
    atomic_json(target,record)


def bound_plan() -> dict:
    path=ROOT/'plan.json'
    if not path.is_file():
        raise RuntimeError('Frozen metadata plan missing')
    obj=json.loads(path.read_text())
    raw,_=read_manifest(Path(obj['manifest_path']))
    if digest(raw)!=obj['manifest_sha256'] or sha_file(Path(__file__))!=obj['script_sha256']:
        raise RuntimeError('Metadata manifest or analysis instrument changed after plan freeze')
    if sha_file(PROTOCOL)!=obj['protocol_sha256']:
        raise RuntimeError('Bound repeat protocol changed after plan freeze')
    measurement=json.loads((MEASURE/'plan.json').read_text())
    if (sha_file(MEASURE/'plan.json')!=obj['measurement_plan_sha256']
            or measurement['manifest_sha256']!=obj['eligibility_manifest_sha256']):
        raise RuntimeError('Measurement and blind eligibility bindings differ')
    run=json.loads((MEASURE/'run_receipt.json').read_text())
    if run.get('status')!='complete' or run.get('plan_sha256')!=obj['measurement_plan_sha256']:
        raise RuntimeError('Complete bound feature measurement required')
    return obj


def moment_kernel(a: np.ndarray,b: np.ndarray,metric: str) -> float:
    if a.shape!=b.shape or a.ndim!=3 or a.shape[1:]!=(3,3):
        raise ValueError('Moment shape mismatch')
    if metric in ('content','vertical1','vertical2'):
        ell={'content':0,'vertical1':1,'vertical2':2}[metric]
        return float(np.vdot(a[:,ell,0],b[:,ell,0]).real)
    c1=np.vdot(a[:,:,1].ravel(),b[:,:,1].ravel())
    c2=np.vdot(a[:,:,2].ravel(),b[:,:,2].ravel())
    if metric=='K2':return float(abs(c1)**2+abs(c2)**2)
    if metric=='K3':return float((c1*c1*np.conjugate(c2)).real)
    raise ValueError(metric)


class ArrayStore:
    """Shared byte-limited moment cache and one-time source binding per NPZ."""
    def __init__(self,measurement_plan_sha256: str,maximum_bytes: int|None=None):
        if maximum_bytes is None:
            available=0
            for line in Path('/proc/meminfo').read_text().splitlines():
                if line.startswith('MemAvailable:'):
                    available=int(line.split()[1])*1024
                    break
            if available<24*1024**3:
                raise RuntimeError('Analysis host has under 24 GiB MemAvailable')
            maximum_bytes=min(8*1024**3,max(4*1024**3,int(available*.08)))
        self.maximum_bytes=maximum_bytes
        self.measurement_plan_sha256=measurement_plan_sha256
        self.cache=OrderedDict()
        self.cache_bytes=0;self.peak_cache_bytes=0
        self.verified_paths=set()
        self.hashed_file_bytes=0;self.receipt_bytes=0
        self.member_compressed_bytes=0;self.member_uncompressed_bytes=0
        self.cache_hits=0;self.cache_misses=0

    def _verify(self,path: Path,key: str,width: int,phase: int|None) -> None:
        if path in self.verified_paths:
            return
        receipt=(path.parent/'positioned_mean.json' if phase is None
                 else path.parent/'receipt.json')
        if not receipt.is_file() or not path.is_file():
            raise FileNotFoundError(f'Bound moment artifact/receipt missing: {path}')
        self.receipt_bytes+=receipt.stat().st_size
        obj=json.loads(receipt.read_text())
        expected=(obj.get('positioned_mean_sha256') if phase is None
                  else obj.get('moments_sha256'))
        if (obj.get('status')!='complete' or obj.get('plan_sha256')!=self.measurement_plan_sha256
                or obj.get('capture_key')!=key or obj.get('width')!=width
                or (phase is not None and obj.get('phase_deg')!=phase)
                or not check_sha(expected)):
            raise ValueError(f'Moment receipt binding differs: {receipt}')
        self.hashed_file_bytes+=path.stat().st_size
        if sha_file(path)!=expected:
            raise ValueError(f'Moment artifact SHA-256 differs: {path}')
        self.verified_paths.add(path)

    def get(self,key: str,width: int,phase: int|None,name: str) -> np.ndarray:
        ident=(key,width,phase,name)
        if ident in self.cache:
            self.cache_hits+=1
            self.cache.move_to_end(ident)
            return self.cache[ident]
        self.cache_misses+=1
        path=(capture_path(key,width)/'positioned_mean.npz' if phase is None
              else unit_path(key,width,phase)/'moments.npz')
        self._verify(path,key,width,phase)
        with ZipFile(path) as archive:
            info=archive.getinfo(name+'.npy')
            self.member_compressed_bytes+=info.compress_size
            self.member_uncompressed_bytes+=info.file_size
        with np.load(path,allow_pickle=False) as z:
            value=z[name]
        if value.nbytes>self.maximum_bytes:
            raise RuntimeError('One moment array exceeds analysis cache allowance')
        while self.cache and self.cache_bytes+value.nbytes>self.maximum_bytes:
            _,removed=self.cache.popitem(last=False)
            self.cache_bytes-=removed.nbytes
        self.cache[ident]=value
        self.cache_bytes+=value.nbytes
        self.peak_cache_bytes=max(self.peak_cache_bytes,self.cache_bytes)
        return value

    def accounting(self) -> dict:
        return {'maximum_cache_bytes':self.maximum_bytes,
                'peak_cache_bytes':self.peak_cache_bytes,
                'bound_artifact_count':len(self.verified_paths),
                'receipt_bytes_read':self.receipt_bytes,
                'artifact_bytes_hashed_once':self.hashed_file_bytes,
                'npz_selected_member_compressed_bytes':self.member_compressed_bytes,
                'npz_selected_member_uncompressed_bytes':self.member_uncompressed_bytes,
                'cache_hits':self.cache_hits,'cache_misses':self.cache_misses,
                'disk_physical_bytes':'unknown; filesystem cache and archive metadata overhead not measured'}


class KernelStream:
    def __init__(self,width: int,store: ArrayStore,
                 representation: str='positioned_mean',unitnorm: bool=False):
        self.width=width;self.store=store
        self.representation=representation;self.unitnorm=unitnorm
        self.cache=OrderedDict()

    def _raw(self,a: str,b: str,family: str,metric: str) -> float:
        name=f'primary_unmasked_geometry_{family}'
        if self.representation=='positioned_mean':
            return moment_kernel(self.store.get(a,self.width,None,name),
                                 self.store.get(b,self.width,None,name),metric)
        return sum(moment_kernel(self.store.get(a,self.width,p,name),
                                 self.store.get(b,self.width,q,name),metric)
                   for p in (0,45) for q in (0,45))/4

    def k(self,a: str,b: str,family: str,metric: str) -> float:
        key=(min(a,b),max(a,b),family,metric)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        value=self._raw(a,b,family,metric)
        if self.unitnorm:
            aa=self._raw(a,a,family,metric);bb=self._raw(b,b,family,metric)
            if aa<=0 or bb<=0:
                raise ValueError(f'Unit normalization requires positive self norms: {a}, {b}, {family}/{metric}')
            value=value/math.sqrt(aa*bb)
        self.cache[key]=value
        if len(self.cache)>20_000:self.cache.popitem(last=False)
        return value


def quartet_stats(k,ep: str,eq: str,lp: str,lq: str) -> dict:
    cross=lambda a,b:k(a,b)
    def dist(a,b):
        aa,bb,ab=cross(a,a),cross(b,b),cross(a,b)
        value=aa+bb-2*ab
        tol=1e-10*max(1,abs(aa),abs(bb),abs(ab))
        if value < -tol:
            raise ValueError(f'Induced squared distance is negative beyond tolerance: {a}, {b}, {value}')
        return max(0.0,value)
    c=cross(ep,lp)-cross(ep,lq)-cross(eq,lp)+cross(eq,lq)
    return {'C':c,
            'same_place_cross_visit_distance':(dist(ep,lp)+dist(eq,lq))/2,
            'same_visit_between_place_distance':(dist(ep,eq)+dist(lp,lq))/2,
            'cross_visit_between_place_distance':(dist(ep,lq)+dist(eq,lp))/2}


def place_equal(rows: list[dict],field: str='C') -> dict:
    by_place=defaultdict(list)
    for row in rows:
        by_place[row['place_a']].append(row[field])
        by_place[row['place_b']].append(row[field])
    place_means=[float(np.mean(v)) for v in by_place.values()]
    shares=[len(v)/len(rows) for v in by_place.values()] if rows else []
    return {'value':float(np.mean(place_means)) if place_means else None,
            'distinct_places':len(by_place),'largest_place_quartet_share':max(shares,default=None)}


def summarize(rows: list[dict]) -> dict:
    if not rows:
        return {'quartet_count':0,'place_equal':place_equal(rows)}
    fields=('C','same_place_cross_visit_distance','same_visit_between_place_distance',
            'cross_visit_between_place_distance')
    by_dependency=defaultdict(list);by_offset=defaultdict(list)
    incident_dependency=defaultdict(list)
    for row in rows:
        by_dependency['|'.join(row['dependency_groups'])].append(row['C'])
        by_offset['|'.join(row['offset_strata'])].append(row['C'])
        for group in row['dependency_groups']:
            incident_dependency[group].append(row['C'])
    leave_one_group={group:float(np.mean([r['C'] for r in rows
                                          if group not in r['dependency_groups']]))
                     for group in incident_dependency
                     if any(group not in r['dependency_groups'] for r in rows)}
    return {'quartet_count':len(rows),
            'quartet_mean':{field:float(np.mean([r[field] for r in rows])) for field in fields},
            'place_equal':place_equal(rows),
            'dependency_group_pair_means':{k:{'quartets':len(v),'mean_C':float(np.mean(v))}
                                           for k,v in sorted(by_dependency.items())},
            'dependency_incident_means':{k:{'quartets_touched':len(v),
                                             'mean_C':float(np.mean(v)),
                                             'positive':bool(np.mean(v)>0)}
                                           for k,v in sorted(incident_dependency.items())},
            'leave_one_dependency_label_out_C':leave_one_group,
            'offset_stratum_pair_means':{k:{'quartets':len(v),'mean_C':float(np.mean(v))}
                                         for k,v in sorted(by_offset.items())}}


def analyze() -> None:
    started=time.monotonic()
    plan_data=bound_plan()
    plan_sha=sha_file(ROOT/'plan.json')
    output=ROOT/'results.json'
    if output.exists():
        old=json.loads(output.read_text())
        if old.get('status')=='descriptive' and old.get('plan_sha256')==plan_sha:
            return
        raise RuntimeError('Existing result differs from frozen plan')
    row_tmp=ROOT/'rows.tmp.jsonl'
    row_count=0
    stratum_summaries=[];controls=[]
    array_store=ArrayStore(plan_data['measurement_plan_sha256'])
    row_file=row_tmp.open('w')
    try:
      for stratum in plan_data['strata']:
        sid=stratum['stratum_id'];width=stratum['width']
        by_id={p['pair_id']:p for p in stratum['repeat_pairs']}
        selected=[by_id[pid] for pid in stratum['greedy_pair_ids']]
        selected_by_place={p['place_id']:p for p in selected}
        for family,metric in METRICS:
            configurations=[('positioned_mean',False)]
            if (family,metric) in PRIMARY:
                configurations += [('invariant_feature_mean',False),('positioned_mean',True)]
            for representation,unitnorm in configurations:
                stream=KernelStream(width,array_store,representation,unitnorm)
                kernel=lambda a,b:stream.k(a,b,family,metric)
                for collection,quartet_list in (('all',stratum['all_quartets']),
                                                 ('greedy',stratum['greedy_quartets'])):
                    rows=[]
                    for q in quartet_list:
                        a,b=by_id[q['pair_a']],by_id[q['pair_b']]
                        stats=quartet_stats(kernel,a['early_key'],b['early_key'],a['late_key'],b['late_key'])
                        record={'stratum_id':sid,'arm':stratum['arm'],'area_id':stratum['area_id'],
                                'ordered_datepair':stratum['ordered_datepair'],
                                'family':family,'metric':metric,'representation':representation,
                                'unitnorm':unitnorm,'collection':collection,**q,**stats}
                        rows.append(record)
                        row_file.write(json.dumps(record,sort_keys=True,allow_nan=False)+'\n')
                        row_count+=1
                    stratum_summaries.append({'stratum_id':sid,'arm':stratum['arm'],
                        'area_id':stratum['area_id'],'ordered_datepair':stratum['ordered_datepair'],
                        'width':width,'family':family,'metric':metric,
                        'representation':representation,'unitnorm':unitnorm,
                        'collection':collection,'summary':summarize(rows),
                        'matching_density':stratum['matching_density']})
                if (family,metric) not in PRIMARY or representation!='positioned_mean' or unitnorm:
                    continue
                control=stratum['control']
                if control['status']!='frozen':
                    controls.append({'stratum_id':sid,'family':family,'metric':metric,
                                     'status':'unrun','reason':control['reason']})
                    continue
                by_q={(q['pair_a'],q['pair_b']):q for q in stratum['greedy_quartets']}
                draw_rows=[]
                for draw_index,draw in enumerate(control['draws']):
                    assignment=dict(zip(control['place_ids'],draw['assignment_place_ids']))
                    observed=[];wrong=[]
                    for pair_ids in draw['retained_pair_id_pairs']:
                        q=by_q[tuple(pair_ids)]
                        a,b=by_id[q['pair_a']],by_id[q['pair_b']]
                        la=selected_by_place[assignment[a['place_id']]]
                        lb=selected_by_place[assignment[b['place_id']]]
                        orig=quartet_stats(kernel,a['early_key'],b['early_key'],
                                           a['late_key'],b['late_key'])['C']
                        w=quartet_stats(kernel,a['early_key'],b['early_key'],
                                        la['late_key'],lb['late_key'])['C']
                        observed.append({**q,'C':orig})
                        wrong.append({**q,'C':w})
                    draw_rows.append({'draw':draw_index,'retained_count':len(observed),
                                      'retained_fraction':draw['retained_fraction'],
                                      'observed_same_mask_place_equal_C':place_equal(observed)['value'],
                                      'wrong_place_place_equal_C':place_equal(wrong)['value']})
                values=np.array([r['wrong_place_place_equal_C'] for r in draw_rows])
                controls.append({'stratum_id':sid,'family':family,'metric':metric,
                                 'status':'descriptive_generated_reference',
                                 'draws':draw_rows,'wrong_place_spread':{
                                     'minimum':float(np.min(values)),
                                     'q25':float(np.quantile(values,.25)),
                                     'median':float(np.median(values)),
                                     'q75':float(np.quantile(values,.75)),
                                     'maximum':float(np.max(values))}})
    finally:
        row_file.close()
    os.replace(row_tmp,ROOT/'rows.jsonl')
    # Preserve arms and resolution tiers separately. Datepairs nest in areas.
    grouped=defaultdict(list)
    for row in stratum_summaries:
        if row['summary']['place_equal']['value'] is not None:
            key=(row['arm'],row['width'],row['family'],row['metric'],
                 row['representation'],row['unitnorm'],row['collection'])
            grouped[key].append(row)
    aggregates=[]
    for key,rows in grouped.items():
        by_area=defaultdict(lambda:defaultdict(list))
        for row in rows:
            value=(row['summary']['quartet_mean']['C'] if row['collection']=='all'
                   else row['summary']['place_equal']['value'])
            by_area[row['area_id']][row['ordered_datepair']].append(value)
        area_means={area:float(np.mean([np.mean(v) for v in dates.values()]))
                    for area,dates in by_area.items()}
        leave_one={area:float(np.mean([v for a,v in area_means.items() if a!=area]))
                   for area in area_means} if len(area_means)>1 else {}
        aggregates.append({'arm':key[0],'width':key[1],'family':key[2],'metric':key[3],
                           'representation':key[4],'unitnorm':key[5],'collection':key[6],
                           'area_count':len(area_means),'equal_datepair_then_equal_area_C':float(np.mean(list(area_means.values()))),
                           'aggregation':'quartet mean' if key[6]=='all' else 'partners per place, places, datepairs, areas',
                           'area_means':area_means,'leave_one_area_out_C':leave_one,
                           'scope':'single-stratum case description' if len(rows)==1 else 'descriptive grouped areas'})
    control_grouped=defaultdict(list)
    strata_by_id={s['stratum_id']:s for s in plan_data['strata']}
    for control in controls:
        stratum=strata_by_id[control['stratum_id']]
        key=(stratum['arm'],stratum['width'],control['family'],control['metric'])
        control_grouped[key].append((stratum,control))
    control_aggregates=[]
    for key,entries in control_grouped.items():
        supported=[(s,c) for s,c in entries if c['status']=='descriptive_generated_reference']
        if not supported:
            control_aggregates.append({'arm':key[0],'width':key[1],'family':key[2],
                'metric':key[3],'status':'unrun','strata_total':len(entries),'strata_supported':0})
            continue
        draw_values=[]
        for draw_index in range(CONTROL_DRAWS):
            area_dates=defaultdict(lambda:defaultdict(list))
            for stratum,control in supported:
                item=control['draws'][draw_index]
                area_dates[stratum['area_id']][stratum['ordered_datepair']].append(item)
            def aggregate(field):
                areas=[]
                for dates in area_dates.values():
                    areas.append(float(np.mean([np.mean([x[field] for x in rows])
                                                for rows in dates.values()])))
                return float(np.mean(areas))
            draw_values.append({'draw':draw_index,
                'wrong_place_equal_datepair_then_area_C':aggregate('wrong_place_place_equal_C'),
                'observed_same_mask_equal_datepair_then_area_C':aggregate('observed_same_mask_place_equal_C'),
                'mean_retained_fraction_equal_datepair_then_area':aggregate('retained_fraction')})
        wrong=np.array([row['wrong_place_equal_datepair_then_area_C'] for row in draw_values])
        control_aggregates.append({'arm':key[0],'width':key[1],'family':key[2],
            'metric':key[3],'status':'descriptive_generated_reference',
            'strata_total':len(entries),'strata_supported':len(supported),
            'support_scope':'partial' if len(supported)<len(entries) else 'all planned strata',
            'draws':draw_values,'wrong_place_spread':{
                'minimum':float(np.min(wrong)),'q25':float(np.quantile(wrong,.25)),
                'median':float(np.median(wrong)),'q75':float(np.quantile(wrong,.75)),
                'maximum':float(np.max(wrong))}})
    graph_support_by_unit={}
    for stratum in plan_data['strata']:
        for pair in stratum['repeat_pairs']:
            for key in (pair['early_key'],pair['late_key']):
                for phase in (0,45):
                    identity=(key,stratum['width'],phase)
                    if identity in graph_support_by_unit:
                        graph_support_by_unit[identity]['stratum_ids'].add(stratum['stratum_id'])
                        continue
                    path=unit_path(key,stratum['width'],phase)/'receipt.json'
                    receipt=json.loads(path.read_text())
                    if (receipt.get('status')!='complete'
                            or receipt.get('plan_sha256')!=plan_data['measurement_plan_sha256']
                            or receipt.get('capture_key')!=key or receipt.get('width')!=stratum['width']
                            or receipt.get('phase_deg')!=phase):
                        raise ValueError(f'Graph-support receipt binding differs: {path}')
                    graph_support_by_unit[identity]={
                        'capture_key':key,'width':stratum['width'],'phase':phase,
                        'stratum_ids':{stratum['stratum_id']},
                        'ring_status':receipt['ring_status'],
                        'face_statuses':receipt['statuses'],
                        'graph_statuses':receipt['graph_statuses']}
    graph_support=[]
    for identity,row in sorted(graph_support_by_unit.items()):
        graph_support.append({**row,'stratum_ids':sorted(row['stratum_ids'])})
    atomic_json(ROOT/'results.json',{'schema':'step9_repeat_analysis_results/1',
        'status':'descriptive','plan_sha256':plan_sha,
        'interpretation':'One primary stratum is a case description. Other-month areas are separate. Shared month is not shared camera/campaign. No p-values or effective independent N.',
        'conditional':'unresolved: frozen predictor weak on exposed development; no configuration-beyond-content claim',
        'rows_jsonl':{'path':str(ROOT/'rows.jsonl'),'sha256':sha_file(ROOT/'rows.jsonl'),
                      'row_count':row_count},
        'stratum_summaries':stratum_summaries,
        'area_aggregates':aggregates,'wrong_place_controls':controls,
        'wrong_place_area_aggregates':control_aggregates,
        'graph_support':graph_support,
        'moment_source_read_accounting':array_store.accounting(),
        'elapsed_seconds':time.monotonic()-started})


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation',choices=('plan','analyze'))
    parser.add_argument('--manifest',type=Path)
    args=parser.parse_args()
    if args.operation=='plan':
        if args.manifest is None:parser.error('plan needs --manifest')
        plan(args.manifest)
    else:
        analyze()


if __name__=='__main__':main()
