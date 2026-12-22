#!/usr/bin/env python3
"""Local, read-only national photographic comparisons; no model fitting or GPU use."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import re
import sys
import threading
import time
from urllib.parse import urlparse, parse_qs

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
BANK = Path('/media/jubooz/DISK_4/visual_analogue_dispersion_20261013/prepared')
RELEASE = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007')
MODEL = '9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'
AXES = RELEASE / 'production/axes' / MODEL / 'axes.npz'
REGISTRATION = ROOT / 'v2/national_review_workbench_registration_20261013.md'
DEFAULT_CACHE = Path.home() / '.cache/landscape-signatures/national-review-v1'
SOURCES = ['google','mapillary_pano','mapillary_pano_ch','apple','commons','flickr','mapillary_sequence','mapillary_expansion']
ALGORITHM = 'national-review-v1'


def readj(p):
    return json.loads(Path(p).read_text())


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def writej(p, value):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.tmp')
    with tmp.open('w') as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    tmp.replace(p)


def source_family(code):
    name = SOURCES[int(code)]
    return 'mapillary' if name.startswith('mapillary') else name


def rank_order(distances, ids):
    return np.lexsort((ids, distances))


def block_distances(x, q, configuration, qconfiguration, norms=None):
    """Float64 arithmetic; orthogonal complement avoids full content-bank rotation."""
    full = np.empty(len(x), np.float64)
    for start in range(0, len(x), 4096):
        stop = min(start + 4096, len(x))
        # Direct differences avoid cancellation for exact/near-duplicate profiles.
        delta = np.asarray(x[start:stop], np.float64) - q
        full[start:stop] = np.einsum('ij,ij->i', delta, delta)
    delta = configuration - qconfiguration
    config = np.einsum('ij,ij->i', delta, delta)
    content = full - config
    tolerance = 1e-10 * np.maximum(1., full)
    if np.any(content < -tolerance):
        raise ValueError('Configuration projection exceeds full distance; invalid basis/cache')
    return full, np.maximum(content, 0.), config


def eligibility(meta, query, *, source='all', view='same', min_km=0.):
    ids = meta.capture_id.to_numpy()
    groups = meta.group_id.to_numpy()
    mask = (ids != query['capture_id'])
    if query['group_id'] >= 0:
        mask &= groups != query['group_id']
    if view == 'same':
        mask &= meta.n_supported_views.to_numpy() == query['supported_views']
    families = np.asarray([source_family(c) for c in meta.source_code])
    same = families == source_family(query['source_code'])
    if source == 'same': mask &= same
    if source == 'different': mask &= ~same
    geo = np.hypot(meta.capture_e.to_numpy() - query['e'], meta.capture_n.to_numpy() - query['n']) / 1000.
    mask &= geo >= min_km
    return mask, geo, same


def choose_contrast(near, far, ids, fraction):
    count = max(1, math.ceil(len(ids) * fraction)) if len(ids) else 0
    pool = rank_order(near, ids)[:count]
    return pool[np.lexsort((ids[pool], -far[pool]))][:6], count


def dispersion(meta):
    if len(meta) < 2: return None
    keys = [f'g:{g}' if g >= 0 else f'c:{c}' for g,c in zip(meta.group_id,meta.capture_id)]
    counts = Counter(keys)
    weights = np.asarray([1 / counts[k] / len(counts) for k in keys])
    xy = meta[['capture_e','capture_n']].to_numpy(np.float64)
    d2 = ((xy[:,None,:] - xy[None,:,:]) ** 2).sum(axis=2)
    return float(np.sum(weights[:,None] * weights[None,:] * (d2 > 20000.**2)))


def validate_parameters(capture_id, source, view, min_km, near_fraction):
    if not isinstance(capture_id, int) or not 0 <= capture_id <= 100000000:
        raise ValueError('Capture ID must be an integer in the national release')
    if source not in ('all','same','different') or view not in ('same','all'):
        raise ValueError('Invalid diagnostic condition')
    if not math.isfinite(min_km) or not 0 <= min_km <= 1000:
        raise ValueError('Minimum distance must be between 0 and 1000 km')
    if near_fraction not in (.005,.01,.02):
        raise ValueError('Near fraction must be 0.005, 0.01 or 0.02')
    return dict(capture_id=capture_id, source=source, view=view, min_km=min_km, near_fraction=near_fraction)


class Workbench:
    def __init__(self, cache=DEFAULT_CACHE):
        started = time.monotonic()
        self.cache = Path(cache); self.cache.mkdir(parents=True, exist_ok=True)
        self.search_lock = threading.Lock(); self.photo_lock = threading.Lock()
        self.pattern_engine = None
        prep = readj(BANK / 'PREPARED.json')
        if not prep['complete'] or prep['model'] != MODEL or prep['reference_count'] != 262144:
            raise ValueError('Wrong frozen reference generation')
        for name, item in prep['artifacts'].items():
            s = Path(item['path']).stat()
            if s.st_size != item['bytes'] or s.st_mtime_ns != item['mtime_ns']:
                raise ValueError('Bound reference input changed: ' + name)
        self.meta = pd.read_parquet(BANK/'reference.parquet')
        self.x = np.load(BANK/'profiles.npy', mmap_mode='r')
        self.ids = self.meta.capture_id.to_numpy(np.int64)
        if self.x.shape != (len(self.ids),2112) or self.x.dtype != np.float32 or np.any(np.diff(self.ids) <= 0):
            raise ValueError('Reference bank/profile alignment invalid')
        with np.load(AXES) as z:
            self.V = np.asarray(z['scene_V'],np.float64)
            self.mean = np.asarray(z['scene_mean'],np.float64)
        if self.V.shape != (2112,2112) or self.mean.shape != (2112,):
            raise ValueError('Wrong released scene basis')
        self.provenance = dict(model=MODEL, reference_count=len(self.ids), algorithm=ALGORITHM,
            registration_sha256=sha(REGISTRATION), preparation_sha256=sha(BANK/'PREPARED.json'),
            reference_sha256=prep['artifacts']['reference']['sha256'],
            profiles_sha256=prep['artifacts']['profiles']['sha256'], axes_sha256=sha(AXES),
            query_plan_sha256=sha('/media/jubooz/DISK_4/multilevel_axis_display_50m_20261011/observed/PLAN.json'),
            producer_sha256=sha(__file__), reference_scope='262,144 original reference captures; not exhaustive national neighbours',
            coordinates='Observed raw profiles; inverse rotation content2048/configuration64',
            crs='EPSG:2056', source_controls='Same/different source uses source family; all Mapillary subtypes share one family',
            group_caveat='Unknown acquisition group does not establish independence')
        transform_binding = {k:self.provenance[k] for k in ('profiles_sha256','axes_sha256')}
        target = self.cache/'configuration.npy'; receipt = self.cache/'TRANSFORM.json'
        self.validation = {}
        if receipt.exists() and target.exists():
            r = readj(receipt)
            if r['binding'] != transform_binding or r['sha256'] != sha(target):
                raise ValueError('Derived configuration cache changed; use another cache directory')
            self.configuration = np.load(target,mmap_mode='r')
            self.validation = r['validation']
            # Check the actual cached orientation, not only its input identities.
            ix=np.linspace(0,len(self.ids)-1,16,dtype=int)
            exact=np.asarray(self.x[ix],np.float64)@self.V[2048:,:].T
            if not np.allclose(self.configuration[ix],exact,rtol=1e-10,atol=1e-12):
                raise ValueError('Cached configuration projection orientation is wrong')
            formula='raw_scores @ scene_V[2048:,:].T; centering cancels in pair distances'
            if r.get('formula') not in (None,formula):raise ValueError('Unknown configuration transform version')
            if 'formula' not in r:
                r['formula']=formula;writej(receipt,r)
        else:
            # Single bank pass, 64 projected coordinates instead of 2,112.
            error = float(np.max(np.abs(self.V.T @ self.V - np.eye(2112))))
            if error > 1e-8: raise ValueError('Released scene rotation is not orthogonal')
            temp = target.with_suffix('.tmp.npy')
            config = np.lib.format.open_memmap(temp,mode='w+',dtype=np.float64,shape=(len(self.ids),64))
            for start in range(0,len(self.ids),4096):
                stop = min(start+4096,len(self.ids))
                a = np.asarray(self.x[start:stop],np.float64)
                if not np.isfinite(a).all(): raise ValueError('Nonfinite reference profile')
                config[start:stop] = a @ self.V[2048:,:].T
            config.flush(); del config
            with temp.open('rb') as f: os.fsync(f.fileno())
            temp.replace(target)
            self.configuration = np.load(target,mmap_mode='r')
            ix = np.linspace(0,len(self.ids)-1,16,dtype=int)
            a = np.asarray(self.x[ix],np.float64)
            theta = a @ self.V.T + self.mean
            direct = np.sum((theta[:,:2048]-theta[0,:2048])**2,axis=1)
            f,c,g = block_distances(a,a[0],self.configuration[ix],self.configuration[ix[0]])
            delta = float(np.max(np.abs(c-direct)))
            if not np.allclose(c,direct,rtol=1e-9,atol=1e-11): raise ValueError('Direct content decomposition failed')
            self.validation = dict(rotation_orthogonality_max_error=error,content_decomposition_max_error=delta,numerical_sample=16)
            writej(receipt,dict(binding=transform_binding,sha256=sha(target),validation=self.validation,
                               formula='raw_scores @ scene_V[2048:,:].T; centering cancels in pair distances',
                               seconds=time.monotonic()-started))
        if self.configuration.shape != (len(self.ids),64): raise ValueError('Wrong configuration cache shape')
        self.panel = self.make_panel()
        self.startup_seconds = time.monotonic()-started

    def capture(self, row):
        r = self.meta.iloc[int(row)]
        return self.metadata_capture(r)

    def patterns(self):
        """Called under search_lock: one bounded analytical engine per service."""
        if self.pattern_engine is None:
            from national_pattern_engine import PatternEngine
            self.pattern_engine = PatternEngine(self)
        return self.pattern_engine

    def pattern_analysis(self, conditions, tail):
        result = self.patterns().analyze(conditions, tail=tail)
        key = result['definition_hash']
        if not re.fullmatch(r'[0-9a-f]{64}', key):
            raise ValueError('Invalid candidate definition identity')
        target = self.cache / 'pattern-definitions' / (key + '.json')
        if target.exists():
            previous = readj(target)
            if previous['definition'] != result['definition']:
                raise ValueError('Saved candidate definition identity conflict')
        else:
            writej(target, result)
        return result

    def saved_pattern(self, key):
        if not re.fullmatch(r'[0-9a-f]{64}',key):
            raise ValueError('A valid saved candidate definition is required')
        path=self.cache/'pattern-definitions'/(key+'.json')
        if not path.is_file():raise ValueError('Candidate definition has not been evaluated locally')
        saved=readj(path)
        if saved.get('definition_hash')!=key or digest(saved['definition'])!=key:
            raise ValueError('Saved candidate definition identity changed')
        for name in ('model','profiles_sha256','reference_sha256','axes_sha256'):
            if saved['provenance'].get(name)!=self.provenance[name]:
                raise ValueError('Saved candidate belongs to a different frozen input generation')
        return saved

    @staticmethod
    def metadata_capture(r):
        return dict(capture_id=int(r.capture_id),source=SOURCES[int(r.source_code)],source_code=int(r.source_code),
            e=float(r.capture_e),n=float(r.capture_n),support_fraction=float(r.support_fraction),
            supported_views=int(r.n_supported_views),canonical_views=int(r.n_canonical_views),
            group_id=int(r.group_id),canonical_cell_fraction=float(r.canonical_cell_fraction))

    def make_panel(self):
        excluded = set(); receipts = {}
        old_panel = BANK.parent/'PANEL.parquet'
        excluded.update(pd.read_parquet(old_panel,columns=['capture_id']).capture_id.tolist())
        receipts[str(old_panel)] = sha(old_panel)
        for base in (BANK.parent,Path('/media/jubooz/DISK_4/direct_recurrence_20261013')):
            for name in ('photo_review/REVIEW.json','REVIEW_INPUT.json'):
                p=base/name
                if not p.exists(): continue
                j=readj(p); receipts[str(p)]=sha(p)
                def walk(v):
                    if isinstance(v,dict):
                        if isinstance(v.get('capture_id'),int):excluded.add(v['capture_id'])
                        for a in v.values():walk(a)
                    elif isinstance(v,list):
                        for a in v:walk(a)
                walk(j)
        panel_path=self.cache/'PANEL.json'
        binding=dict(registration_sha256=self.provenance['registration_sha256'],
                     reference_sha256=self.provenance['reference_sha256'],excluded_receipts=receipts)
        if panel_path.exists():
            j=readj(panel_path)
            if j['binding'] != binding: raise ValueError('Fixed panel binding changed; use a new generation')
            return j
        queries=[]
        for views in (1,2,3,4):
            candidates=np.flatnonzero((self.meta.n_supported_views.to_numpy()==views)&~np.isin(self.ids,list(excluded)))
            order=sorted(candidates,key=lambda i:(hashlib.sha256(f'national-review-20261013-v1:{self.ids[i]}'.encode()).hexdigest(),self.ids[i]))
            for i in order[:3]:
                q=self.capture(i);q['role']=f'Fixed hash panel · {views} supported view(s)';queries.append(q)
        if len(queries)!=12: raise ValueError('Cannot fill registered 12-query panel')
        panel=dict(id='national-review-fixed12-v1',queries=queries,binding=binding,
                   excluded_previously_reviewed_ids=len(excluded),parameters=dict(source='all',view='same',min_km=0,near_fraction=.01),
                   selected_before_photos=True,created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        writej(panel_path,panel)
        return panel

    def info(self):
        return dict(model=MODEL,reference_count=len(self.ids),panel=self.panel,
            sources=[dict(code=i,name=n) for i,n in enumerate(SOURCES)],provenance=self.provenance,
            local_tests=dict(status='Paused development, not per-capture recurrence evidence',content_complete=71,
                             replicated_extensions=4,ineligible=65,eligible_unsupported=2,total_complete=72,registered=966),
            control=dict(masked_cell_error=.354,shuffled_error=.651,scope='Model-wide reconstruction benchmark; no per-card intervention'),
            parts=dict(available=True,scope='Selected pair, retained-cell decomposition with observed support held fixed',
                       registration_sha256=sha(ROOT/'v2/national_review_parts_registration_20261013.md')),
            validation=self.validation,startup_seconds=self.startup_seconds)

    def query(self,cid):
        i=int(np.searchsorted(self.ids,cid))
        if i<len(self.ids) and self.ids[i]==cid:
            return self.capture(i),np.asarray(self.x[i],np.float64),np.asarray(self.configuration[i])
        from visual_recurrence_photo_evidence_20261013 import statok
        plan=readj('/media/jubooz/DISK_4/multilevel_axis_display_50m_20261011/observed/PLAN.json')
        b=plan['binding']
        if digest(b)!=plan['binding_sha256'] or b['model']!=MODEL or b['mode']!='observed':
            raise ValueError('Wrong observed profile lookup plan')
        meta=pd.read_parquet(BANK/'metadata.parquet',filters=[('capture_id','==',cid)])
        if len(meta)!=1:raise ValueError('Capture has no supported profile in the frozen national release')
        # The existing release partitions capture rows by ID mod 256. Verify
        # the one addressed shard and fetch one row, without another corpus pass.
        name=f'captures_{cid % 256:03d}.npz'
        shards=[s for s in b['shards'] if Path(s['shard']).name==name]
        if len(shards)!=1:raise ValueError('Expected unique capture-mod256 release shard')
        s=shards[0]
        for path,identity in ((s['shard'],s['shard_identity']),(s['mean'],s['mean_identity'])):
            statok(path,identity)
        if sha(s['shard'])!=s['shard_sha256'] or sha(s['receipt'])!=s['receipt_sha256']:
            raise ValueError('Selected profile shard provenance changed')
        if readj(s['receipt'])['sha256']!=s['mean_sha256']:raise ValueError('Profile cache receipt mismatch')
        with np.load(s['shard']) as z:ids=z['capture_id']
        if np.any(np.diff(ids)<=0) or np.any(ids % 256!=cid % 256):
            raise ValueError('Capture shard does not obey its registered partition')
        row=int(np.searchsorted(ids,cid))
        if row>=len(ids) or ids[row]!=cid:raise ValueError('Capture absent from addressed score shard')
        x=np.load(s['mean'],mmap_mode='r')
        if x.shape!=(len(ids),2112) or x.dtype!=np.float32:raise ValueError('Wrong capture-profile cache')
        q=np.asarray(x[row],np.float64)
        if not np.isfinite(q).all():raise ValueError('Nonfinite capture profile')
        return self.metadata_capture(meta.iloc[0]),q,q@self.V[2048:,:].T

    def search(self,**parameters):
        params=validate_parameters(**parameters)
        key=digest(dict(parameters=params,provenance=self.provenance))
        path=self.cache/'queries'/f'{key}.json'
        with self.search_lock:
            started=time.monotonic()
            if path.exists():
                result=readj(path)
                if result['query_key']!=key or result['provenance']!=self.provenance:raise ValueError('Query cache provenance mismatch')
                result['diagnostics'].update(cache_hit=True,seconds=time.monotonic()-started)
                return result
            query,q,qconfig=self.query(params['capture_id'])
            mask,geo,same=eligibility(self.meta,query,source=params['source'],view=params['view'],min_km=params['min_km'])
            eligible=np.flatnonzero(mask); ids=self.ids[eligible]
            full,content,config=block_distances(self.x,q,self.configuration,qconfig)
            f,c,g=full[eligible],content[eligible],config[eligible]
            orders=[rank_order(a,ids) for a in (f,c,g)]
            ranks=[]
            for order in orders:
                r=np.empty(len(order),np.int64);r[order]=np.arange(1,len(order)+1);ranks.append(r)
            first,nc=choose_contrast(c,g,ids,params['near_fraction'])
            second,ng=choose_contrast(g,c,ids,params['near_fraction'])
            controls=[int(orders[0][r-1]) for r in (16,32,64) if len(ids)>=r]
            remaining=[i for i in range(len(ids)) if i not in controls]
            remaining.sort(key=lambda i:hashlib.sha256(f'national-review-controls:{query["capture_id"]}:{ids[i]}'.encode()).digest())
            controls+=remaining[:3]
            def entry(i):
                j=int(eligible[i]);v=self.capture(j)
                v.update(distances=dict(full=float(np.sqrt(f[i])),content=float(np.sqrt(c[i])),configuration=float(np.sqrt(g[i]))),
                         ranks=dict(full=int(ranks[0][i]),content=int(ranks[1][i]),configuration=int(ranks[2][i])),
                         geographic_km=float(geo[j]))
                return v
            lanes=[dict(id='full',title='Nearest complete profiles',description='All 2,112 observed coordinates; six nearest eligible bank captures.',matches=[entry(i) for i in orders[0][:6]]),
                dict(id='content_contrast',title='Close content, contrasting arrangement',description=f'Most configuration-distant among the nearest {nc:,} content profiles. Nomination, not controlled semantic equivalence.',matches=[entry(i) for i in first]),
                dict(id='configuration_contrast',title='Close arrangement, contrasting content',description=f'Most content-distant among the nearest {ng:,} configuration profiles. Inspect photographs to interpret the contrast.',matches=[entry(i) for i in second]),
                dict(id='controls',title='Diagnostic examples',description='Complete-profile ranks 16, 32, 64, then three fixed-hash eligible examples. Human review determines whether they are counterexamples.',matches=[entry(i) for i in controls])]
            nearest=eligible[orders[0][:32]]
            krows=[]
            for k in (16,32,64):
                jj=eligible[orders[0][:k]];m=self.meta.iloc[jj]
                krows.append(dict(k=k,available=len(jj),h20=dispersion(m),same_source_rate=float(same[jj].mean()) if len(jj) else None,
                                  mean_support=float(m.support_fraction.mean()) if len(jj) else None,
                                  known_group_count=int(m.loc[m.group_id>=0,'group_id'].nunique())))
            h=[r['h20'] for r in krows]
            sensitivity=max(abs(h[0]-h[1]),abs(h[2]-h[1])) if all(v is not None for v in h) else None
            near_sensitivity=[]
            for frac in (.005,.01,.02):
                aa,count=choose_contrast(c,g,ids,frac);bb,_=choose_contrast(g,c,ids,frac)
                near_sensitivity.append(dict(near_fraction=frac,pool_count=count,
                    content_contrast_overlap=len(set(first)&set(aa))/len(first) if len(first) else None,
                    configuration_contrast_overlap=len(set(second)&set(bb))/len(second) if len(second) else None))
            diagnostics=dict(eligible_count=len(ids),excluded_count=len(self.ids)-len(ids),reference_count=len(self.ids),
                source_mix=dict(Counter(SOURCES[int(v)] for v in self.meta.iloc[nearest].source_code)),
                same_source_rate=float(same[nearest].mean()) if len(nearest) else None,
                support=dict(query=query['support_fraction'],match_mean=float(self.meta.iloc[nearest].support_fraction.mean()) if len(nearest) else None),
                k_sensitivity=dict(h20_max_change=sensitivity,by_k=krows,scope='Group-weighted geographic dispersion; not a probability of visual equivalence'),
                near_fraction=params['near_fraction'],near_sensitivity=near_sensitivity,
                seconds=time.monotonic()-started,cache_hit=False,statistics_scope='Nearest up to 32 eligible full-profile references, unless K is specified')
            result=dict(schema='national-review-result-v1',query=query,lanes=lanes,diagnostics=diagnostics,
                        parameters=params,provenance=self.provenance,query_key=key,panel_id=self.panel['id'],
                        fixed_panel_member=query['capture_id'] in [q['capture_id'] for q in self.panel['queries']])
            writej(path,result)
            return result


def serve(app,port):
    static=ROOT/'webapp_v2/national-review'
    class Handler(BaseHTTPRequestHandler):
        def local_request(self):
            if self.headers.get('Host') not in (f'127.0.0.1:{port}',f'localhost:{port}'):
                self.send({'error':'Local loopback host required'},403);return False
            if self.headers.get('Sec-Fetch-Site')=='cross-site':
                self.send({'error':'Cross-site requests are not accepted'},403);return False
            origin=self.headers.get('Origin')
            if origin is not None and origin not in (f'http://127.0.0.1:{port}',f'http://localhost:{port}'):
                self.send({'error':'Local origin required'},403);return False
            return True
        def send(self,value,status=200):
            data=json.dumps(value,allow_nan=False).encode()
            self.send_response(status);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(data)))
            self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.end_headers();self.wfile.write(data)
        def do_GET(self):
            # Reject DNS rebinding and non-loopback hostnames; no cross-origin API.
            if not self.local_request():return
            parsed=urlparse(self.path);values=parse_qs(parsed.query)
            def val(key,default):return values.get(key,[default])[0]
            try:
                if parsed.path=='/api/info':self.send(app.info());return
                if parsed.path=='/api/pattern/catalog':
                    with app.search_lock:result=app.patterns().catalog()
                    self.send(result);return
                if parsed.path=='/api/pattern/result':
                    self.send(app.saved_pattern(val('definition_hash','')));return
                if parsed.path=='/api/pattern/suggest':
                    with app.search_lock:
                        result=app.patterns().suggest(int(val('axis','-1')),val('pole','high'),
                            tail=float(val('tail','.1')),limit=int(val('limit','20')),
                            offset=int(val('offset','0')),min_count=int(val('min_count','100')))
                    self.send(result);return
                if parsed.path=='/api/pattern/parts':
                    cid=int(val('capture_id','-1'));axis=int(val('axis','-1'))
                    if not 0<=cid<=100000000 or not 0<=axis<2112:raise ValueError('A valid capture and axis are required')
                    from national_pattern_parts import explain_axis
                    with app.search_lock:
                        _,profile,_=app.query(cid)
                        result=explain_axis(cid,axis,profile,app.cache/'pattern-parts',threads=4)
                    self.send(result);return
                if parsed.path=='/api/pattern/views':
                    cid=int(val('capture_id','-1'));key=val('definition_hash','')
                    if not 0<=cid<=100000000 or not re.fullmatch(r'[0-9a-f]{64}',key):raise ValueError('A valid capture and saved definition are required')
                    saved=app.saved_pattern(key)
                    from national_pattern_parts import view_conditions
                    conditions=[{k:c[k] for k in ('axis','pole','threshold')} for c in saved['definition']['conditions']]
                    with app.search_lock:
                        result=view_conditions(cid,conditions,app.cache/'pattern-views')
                    result['definition_hash']=key
                    self.send(result);return
                if parsed.path=='/api/pattern/examples':
                    key=val('definition_hash','')
                    if not re.fullmatch(r'[0-9a-f]{64}',key):raise ValueError('A saved candidate definition is required')
                    saved=app.saved_pattern(key)
                    with app.search_lock:
                        result=app.patterns().example_page(saved['definition'],val('role',''),
                            offset=int(val('offset','0')),limit=int(val('limit','8')))
                    self.send(result);return
                if parsed.path=='/api/search':
                    self.send(app.search(capture_id=int(val('capture_id','-1')),source=val('source','all'),view=val('view','same'),
                              min_km=float(val('min_km','0')),near_fraction=float(val('near_fraction','.01'))));return
                if parsed.path=='/api/photos':
                    ids=[int(s) for s in val('ids','').split(',') if s]
                    if not 1<=len(ids)<=6 or any(i<0 or i>100000000 for i in ids):raise ValueError('Request between one and six capture IDs')
                    from national_review_photos import load_photos
                    with app.photo_lock:photos=load_photos(ids,app.cache/'photos')
                    self.send(dict(photos=photos));return
                if parsed.path=='/api/parts':
                    query_id=int(val('query_id','-1'));match_id=int(val('match_id','-1'))
                    if not all(0<=i<=100000000 for i in (query_id,match_id)):
                        raise ValueError('Two valid capture IDs required')
                    from national_review_parts import explain_pair
                    # Share the search lock so selected inference and bank scans
                    # cannot pile up their working memory under concurrent clicks.
                    with app.search_lock:
                        _,q,_=app.query(query_id);_,m,_=app.query(match_id)
                        result=explain_pair(query_id,match_id,q,m,app.cache/'parts',threads=4)
                    self.send(result);return
                if parsed.path.startswith('/photos/'):
                    name=parsed.path[len('/photos/'):]
                    if not re.fullmatch(r'[0-9]+\.jpg',name):raise ValueError('Unknown photo asset')
                    path=app.cache/'photos/images'/name;mime='image/jpeg'
                    if path.is_symlink() or path.resolve().parent!=(app.cache/'photos/images').resolve():
                        raise ValueError('Photo asset must be an original regular cache file')
                else:
                    names={'/':('index.html','text/html'),'/index.html':('index.html','text/html'),
                           '/review.js':('review.js','text/javascript'),'/review.css':('review.css','text/css'),
                           '/inspector.html':('inspector.html','text/html'),
                           '/pattern.js':('pattern.js','text/javascript'),'/pattern.css':('pattern.css','text/css')}
                    if parsed.path not in names:self.send({'error':'Not found'},404);return
                    name,mime=names[parsed.path];path=static/name
                if not path.is_file():self.send({'error':'Not found'},404);return
                data=path.read_bytes();self.send_response(200);self.send_header('Content-Type',mime);self.send_header('Content-Length',str(len(data)))
                self.send_header('X-Content-Type-Options','nosniff');self.send_header('Cache-Control','no-cache');self.end_headers();self.wfile.write(data)
            except (ValueError,KeyError) as e:self.send({'error':str(e)},400)
            except (BrokenPipeError,ConnectionResetError):pass
            except Exception as e:
                print(type(e).__name__,str(e),file=sys.stderr,flush=True)
                self.send({'error':'Local operation failed; see service log. No alternative photograph or profile was substituted.'},500)
        def do_POST(self):
            if not self.local_request():return
            try:
                if urlparse(self.path).path!='/api/pattern/analyze':self.send({'error':'Not found'},404);return
                length=int(self.headers.get('Content-Length','0'))
                if not 0<length<=8192:raise ValueError('Candidate request must be between one and 8192 bytes')
                if self.headers.get('Content-Type','').split(';')[0]!='application/json':raise ValueError('JSON request required')
                value=json.loads(self.rfile.read(length))
                if not isinstance(value,dict):raise ValueError('Candidate must be an object')
                with app.search_lock:result=app.pattern_analysis(value.get('conditions'),float(value.get('tail',.1)))
                self.send(result)
            except (ValueError,KeyError,TypeError) as e:self.send({'error':str(e)},400)
            except (BrokenPipeError,ConnectionResetError):pass
            except Exception as e:
                print(type(e).__name__,str(e),file=sys.stderr,flush=True)
                self.send({'error':'Candidate calculation failed; see service log. No candidate evidence was substituted.'},500)
        def log_message(self,fmt,*args):print(fmt%args,flush=True)
    server=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    print(json.dumps(dict(ready=True,url=f'http://127.0.0.1:{port}',startup_seconds=app.startup_seconds)),flush=True)
    server.serve_forever()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,default=DEFAULT_CACHE);p.add_argument('--port',type=int,default=8766)
    p.add_argument('--prepare-only',action='store_true');p.add_argument('--benchmark',action='store_true')
    p.add_argument('--threads',type=int,default=4)
    a=p.parse_args()
    if not 1<=a.threads<=8:raise ValueError('Use one to eight CPU threads')
    with threadpool_limits(limits=a.threads):
        app=Workbench(a.cache)
        if a.benchmark:
            rows=[]
            for query in app.panel['queries'][:3]:
                start=time.monotonic();r=app.search(capture_id=query['capture_id'],source='all',view='same',min_km=0.,near_fraction=.01)
                cold=time.monotonic()-start
                start=time.monotonic();app.search(capture_id=query['capture_id'],source='all',view='same',min_km=0.,near_fraction=.01)
                rows.append(dict(capture_id=query['capture_id'],first_request_seconds=cold,was_cache_hit=r['diagnostics']['cache_hit'],repeat_seconds=time.monotonic()-start))
            writej(a.cache/'BENCHMARK.json',dict(startup_seconds=app.startup_seconds,queries=rows,validation=app.validation,provenance=app.provenance,cpu_threads=a.threads,gpu_used=False))
            print(json.dumps(readj(a.cache/'BENCHMARK.json')),flush=True)
        if not a.prepare_only:serve(app,a.port)

if __name__=='__main__':main()
