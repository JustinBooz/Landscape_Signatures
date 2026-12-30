#!/usr/bin/env python3
"""Fixed-population, dense-only native DINOv3-7B Step 9 arrangement analysis.

The extractor's regional fields are inputs. This module never runs a model,
selects captures, fits parameters, or changes the frozen repeat quartets.
``test`` is deliberately independent of saved outcomes. ``preflight`` binds
the exact extraction interface and plan; ``build`` and ``analyze`` require a
coordinator-frozen protocol receipt and refuse to replace completed stages.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
from io import BytesIO
import itertools
import json
import math
import os
from pathlib import Path
import resource
import time

import numpy as np

import step9_crop_phase as geometry


BASE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex')
ROOT = BASE/'step9_native7b_replication_20261230'
OUT = ROOT/'analysis'
EXTRACT = ROOT/'extraction'
PLAN = BASE/'step9_repeat_validation_20261230/analysis/plan.json'
PROTOCOL = Path(__file__).resolve().parents[3]/'v2/step9_native7b_protocol_20261230.md'
PERMS = tuple(itertools.permutations(range(4)))
VARIANTS = ('within','field','cross')
FIELDS = ('raw','permutation_mean','centered','mixed')
COLLECTIONS = ('all','greedy')
MAX_DERIVED_READ_FORECAST = 2*1024**3
MAX_RSS_KIB = 8*1024**2


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha_file(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1<<20),b''):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path, limit: int) -> dict:
    if path.stat().st_size>limit:
        raise ValueError(f'Named JSON read bound exceeded: {path}')
    return json.loads(path.read_bytes())


def encoded(obj: object) -> bytes:
    return (json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()


def write_new(path: Path, raw: bytes) -> None:
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if path.read_bytes()==raw:return
        raise FileExistsError(f'Refuse to replace checkpoint: {path}')
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('xb') as stream:stream.write(raw)
    os.replace(tmp,path)


def memory_peak_kib() -> int:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def matrices() -> dict:
    """Exact 24-permutation expectations, preserving paired ring packets."""
    out={}
    for m in (1,2):
        w=np.exp(-1j*m*np.pi*np.arange(4)/2)
        permw=np.stack([w[list(p)] for p in PERMS])
        e=(permw[:,:,None]*permw[:,None,:].conj()).mean(axis=0)
        original=np.outer(w,w.conj())
        out[m]={}
        for variant in VARIANTS:
            mats={kind:np.zeros((8,8),np.complex128) for kind in ('orig','mean')}
            for ra in range(2):
                for rb in range(2):
                    factor=(.5 if ra==rb else 0.) if variant=='within' else (
                        .25 if variant=='field' or ra!=rb else 0.)
                    ia=slice(4*ra,4*ra+4);ib=slice(4*rb,4*rb+4)
                    mats['orig'][ia,ib]=factor*original
                    mats['mean'][ia,ib]=factor*e
            mats['resid']=mats['orig']-mats['mean']
            out[m][variant]=mats
    return out


TM=matrices()


def basis(phase: float,m: int) -> np.ndarray:
    lon,lat,area=geometry.ray_grid(8,float(phase))
    lon=lon[:64];lat=lat[:64];area=area[:64]
    z=np.sin(lat)
    vertical=np.stack((np.ones(64),z,(3*z*z-1)/2),axis=1)
    xy=np.cos(lat)*np.exp(-1j*lon)
    return (area[:,None]*vertical*(xy[:,None]**m)/(4*float(area.sum()))).astype(np.complex128)


def block_from_fields(fields: list[np.ndarray]) -> dict:
    """Each ring has four 8×8×4096 fields, in sector and local ray order."""
    if len(fields)!=2:raise ValueError('Exactly two phase rings required')
    out={'m0_content':np.zeros(4096,np.float64)}
    for m in (1,2):out[f'dense_m{m}']=np.zeros((8,3*4096),np.complex128)
    for ring,(phase,field) in enumerate(zip((0.,45.),fields,strict=True)):
        if field.shape!=(4,64,4096) or field.dtype!=np.float32:
            raise ValueError(f'Native regional shape/dtype differs: {field.shape}/{field.dtype}')
        if not np.isfinite(field).all():raise ValueError('Nonfinite regional values')
        b0=basis(phase,0).real[:,0]
        out['m0_content']+=.5*np.einsum('n,snf->f',b0,field,optimize=True)
        for m in (1,2):
            bm=basis(phase,m)
            for sector in range(4):
                out[f'dense_m{m}'][4*ring+sector]=(bm.T@field[sector]).T.ravel()
    return out


def contract(ta: np.ndarray,tb: np.ndarray,g: np.ndarray) -> float:
    return float(np.einsum('su,tv,st,uv->',ta.conj(),tb,g,g.conj(),optimize=True).real)


def kernel_terms(a: dict,b: dict) -> dict:
    out={v:{f:0. for f in FIELDS} for v in VARIANTS}
    for m in (1,2):
        g=a[f'dense_m{m}'].conj()@b[f'dense_m{m}'].T
        for variant in VARIANTS:
            mats=TM[m][variant];r=out[variant]
            r['raw']+=contract(mats['orig'],mats['orig'],g)
            r['permutation_mean']+=contract(mats['mean'],mats['mean'],g)
            r['centered']+=contract(mats['resid'],mats['resid'],g)
    for v in VARIANTS:
        r=out[v];r['mixed']=r['raw']-r['permutation_mean']-r['centered']
    out['content']={'raw':float(np.dot(a['m0_content'],b['m0_content']))}
    return out


def explicit_kernel(a: dict,b: dict,variant: str,m: int,kind: str) -> float:
    """Small-fixture oracle: sum individual outer features across all 24 packets."""
    w=np.exp(-1j*m*np.pi*np.arange(4)/2)
    features=[]
    for block in (a,b):
        per=[]
        for perm in PERMS:
            ring=[]
            for ri in range(2):
                z=sum(w[perm[s]]*block[f'dense_m{m}'][4*ri+s] for s in range(4))
                ring.append(np.outer(z,z.conj()).ravel())
            if variant=='within':f=.5*(ring[0]+ring[1])
            elif variant=='field':
                z=sum(sum(w[perm[s]]*block[f'dense_m{m}'][4*ri+s] for s in range(4)) for ri in range(2))*.5
                f=np.outer(z,z.conj()).ravel()
            else:
                z0=sum(w[perm[s]]*block[f'dense_m{m}'][s] for s in range(4))
                z1=sum(w[perm[s]]*block[f'dense_m{m}'][4+s] for s in range(4))
                f=.25*(np.outer(z0,z1.conj())+np.outer(z1,z0.conj())).ravel()
            per.append(f)
        features.append(per)
    aa,bb=features
    if kind=='raw':return float(np.vdot(aa[0],bb[0]).real)
    ea=np.mean(aa,axis=0);eb=np.mean(bb,axis=0)
    if kind=='permutation_mean':return float(np.vdot(ea,eb).real)
    if kind=='centered':return float(np.vdot(aa[0]-ea,bb[0]-eb).real)
    return float(np.vdot(aa[0],bb[0]).real-np.vdot(ea,eb).real-np.vdot(aa[0]-ea,bb[0]-eb).real)


def test() -> None:
    """Tiny explicit 24-permutation oracle; no saved measurement read."""
    rng=np.random.default_rng(20261230);errors=[]
    for trial in range(4):
        aa={f'dense_m{m}':rng.normal(size=(8,6))+1j*rng.normal(size=(8,6)) for m in (1,2)}
        bb={f'dense_m{m}':rng.normal(size=(8,6))+1j*rng.normal(size=(8,6)) for m in (1,2)}
        aa['m0_content']=rng.normal(size=2);bb['m0_content']=rng.normal(size=2)
        got=kernel_terms(aa,bb)
        for v in VARIANTS:
            for f in FIELDS:
                expected=sum(explicit_kernel(aa,bb,v,m,f) for m in (1,2))
                errors.append(abs(got[v][f]-expected))
    err=max(errors)
    if err>1e-8:raise AssertionError(f'Explicit 24-permutation fixture differs: {err}')
    # A constant feature has content but no centered arrangement energy.
    constant=np.zeros((4,64,4096),np.float32);constant[:,:,0]=2.
    cb=block_from_fields([constant,constant])
    cterms=kernel_terms(cb,cb)
    if abs(cb['m0_content'][0]-2.)>1e-12 or any(abs(cterms[v]['centered'])>1e-10 for v in VARIANTS):
        raise AssertionError('Constant support/content cancellation fixture differs')
    write_new(OUT/'synthetic_checks.json',encoded({'schema':'step9_native7b_synthetic/1',
        'status':'passed','max_absolute_error':err,'checks':len(errors),
        'constant_support_content':float(cb['m0_content'][0]),
        'constant_support_centered_max':max(abs(cterms[v]['centered']) for v in VARIANTS),
        'script_sha256':sha_file(Path(__file__)),'seed':20261230}))


def plan_index(plan: dict) -> tuple[list[tuple[str,int]],dict]:
    if plan.get('schema')!='step9_repeat_analysis_plan/1' or len(plan['strata'])!=17:
        raise ValueError('Repeat analysis plan identity differs')
    cw=set()
    for s in plan['strata']:
        for p in s['repeat_pairs']:
            cw.add((p['early_key'],s['width']))
            cw.add((p['late_key'],s['width']))
    if len({k for k,_ in cw})!=414 or sum(len(s['all_quartets']) for s in plan['strata'])!=7917 or sum(len(s['greedy_quartets']) for s in plan['strata'])!=2187:
        raise ValueError('Frozen 414/7917/2187 population differs')
    return sorted(cw),{(k,w):f'{sha(k.encode())}:w{w}' for k,w in cw}


def statistics(k,ep,eq,lp,lq,field: str) -> dict:
    c=k(ep,lp)[field]-k(ep,lq)[field]-k(eq,lp)[field]+k(eq,lq)[field]
    if field=='mixed':return {'C':c,'same_place_cross_visit_distance':None,
        'same_visit_between_place_distance':None,'cross_visit_between_place_distance':None}
    def d(x,y):
        value=k(x,x)[field]+k(y,y)[field]-2*k(x,y)[field]
        if value < -1e-8*max(1,abs(k(x,x)[field]),abs(k(y,y)[field])):
            raise ArithmeticError(f'Negative squared feature distance: {x}/{y}/{field}/{value}')
        return max(0.,value)
    return {'C':c,'same_place_cross_visit_distance':.5*(d(ep,lp)+d(eq,lq)),
        'same_visit_between_place_distance':.5*(d(ep,eq)+d(lp,lq)),
        'cross_visit_between_place_distance':.5*(d(ep,lq)+d(eq,lp))}


def aggregate(rows: list[dict],collection: str) -> dict:
    names=('C','same_place_cross_visit_distance','same_visit_between_place_distance',
           'cross_visit_between_place_distance')
    if not rows:return {'quartet_count':0,**{f:None for f in names}}
    if collection=='all':
        values={f:(float(np.mean([r[f] for r in rows])) if rows[0][f] is not None else None) for f in names}
    else:
        places=defaultdict(list)
        for r in rows:
            places[r['place_a']].append(r);places[r['place_b']].append(r)
        values={f:(float(np.mean([np.mean([r[f] for r in rr]) for rr in places.values()]))
                   if rows[0][f] is not None else None) for f in names}
    return {'quartet_count':len(rows),'distinct_places':len({p for r in rows for p in (r['place_a'],r['place_b'])}),**values}


def ratio(c: float|None,den: float|None) -> float|None:
    if c is None or den is None or den<=0:return None
    value=c/den
    if abs(value)>1+1e-7:
        raise ArithmeticError(f'Feature recurrence ratio outside Cauchy bound: {value}')
    return value


def area_aggregates(summaries: list[dict]) -> list[dict]:
    groups=defaultdict(list)
    for row in summaries:
        groups[(row['arm'],row['variant'],row['field'],row['collection'])].append(row)
    output=[]
    names=('C','same_place_cross_visit_distance','same_visit_between_place_distance',
           'cross_visit_between_place_distance')
    for (arm,variant,field,collection),ss in sorted(groups.items()):
        areas=defaultdict(lambda:defaultdict(list))
        for s in ss:areas[s['area_id']][s['ordered_datepair']].append(s)
        av={area:{f:(float(np.mean([np.mean([r[f] for r in date_rows])
                                   for date_rows in dates.values()]))
                     if ss[0][f] is not None else None) for f in names}
            for area,dates in areas.items()}
        overall={f:(float(np.mean([v[f] for v in av.values()]))
                    if ss[0][f] is not None else None) for f in names}
        output.append({'arm':arm,'variant':variant,'field':field,'collection':collection,
            'area_count':len(av),'area_values':av,'equal_datepair_then_equal_area':overall,
            'C_over_same_visit_between_place_distance':ratio(overall['C'],overall['same_visit_between_place_distance']),
            'aggregation':'quartet mean' if collection=='all' else 'partners per place, places, datepairs, areas'})
    return output


def _face_path(row: dict) -> Path:
    return EXTRACT/'faces'/row['key_sha256']/f"p{row['phase_deg']:03d}"/f"f{row['slot']}"


def preflight() -> None:
    started=time.monotonic()
    plan=read_json(PLAN,20*1024**2);captures,ident=plan_index(plan)
    interface=read_json(EXTRACT/'interface.json',1_048_576)
    index=read_json(EXTRACT/'manifest.json',4*1024**2)
    if (interface.get('schema')!='step9_native7b_extraction_interface/1' or
            index.get('schema')!='step9_native7b_face_index/1' or
            interface['population']['rows_sha256']!=sha_file(EXTRACT/'manifest.json')):
        raise ValueError('Extractor interface/index binding differs')
    rows=index['rows']
    if len(rows)!=3312 or interface['population']['face_count']!=3312:
        raise ValueError('Expected exactly 3312 extracted face slots')
    bycapture=defaultdict(list)
    for row in rows:
        if row['phase_deg'] not in (0,45) or row['slot'] not in range(4):
            raise ValueError('Unexpected phase or sector slot')
        bycapture[row['capture_key']].append(row)
    if set(bycapture)!={key for key,_ in captures}:
        raise ValueError('Extraction and frozen repeat captures differ')
    for key,rr in bycapture.items():
        if len(rr)!=8 or {(r['phase_deg'],r['slot']) for r in rr}!={(p,s) for p in (0,45) for s in range(4)}:
            raise ValueError(f'Incomplete fixed eight-view capture: {key}')
    expected_bytes=3312*(128+64*4096*4)
    # npy header length can vary; no files need exist until the extraction finishes.
    receipt={'schema':'step9_native7b_analysis_preflight/1','status':'interface_ready',
        'script_sha256':sha_file(Path(__file__)),'protocol_path':str(PROTOCOL),
        'protocol_sha256':sha_file(PROTOCOL),'plan_path':str(PLAN),
        'plan_sha256':sha_file(PLAN),'interface_sha256':sha_file(EXTRACT/'interface.json'),
        'index_sha256':sha_file(EXTRACT/'manifest.json'),
        'capture_count':len(captures),'face_count':len(rows),'strata_count':len(plan['strata']),
        'all_quartets':sum(len(s['all_quartets']) for s in plan['strata']),
        'greedy_quartets':sum(len(s['greedy_quartets']) for s in plan['strata']),
        'derived_regional_read_forecast_bytes':expected_bytes,
        'initial_worker_forecast_bytes':MAX_DERIVED_READ_FORECAST,
        'forecast_note':'3312 float32 64x4096 NPY fields exceed initial 2 GiB estimate; exact bytes bound before build',
        'metadata_bytes_read':PLAN.stat().st_size+(EXTRACT/'interface.json').stat().st_size+
            (EXTRACT/'manifest.json').stat().st_size,
        'elapsed_seconds':time.monotonic()-started,'seeds':'none for analysis; synthetic fixture fixed 20261230'}
    write_new(OUT/'preflight.json',encoded(receipt))


def frozen() -> tuple[dict,dict,dict]:
    pre=read_json(OUT/'preflight.json',1_048_576)
    if pre['script_sha256']!=sha_file(Path(__file__)) or pre['protocol_sha256']!=sha_file(PROTOCOL):
        raise ValueError('Analysis source/protocol differs from preflight')
    for name,path in (('plan_sha256',PLAN),('interface_sha256',EXTRACT/'interface.json'),
                      ('index_sha256',EXTRACT/'manifest.json')):
        if pre[name]!=sha_file(path):raise ValueError(f'Frozen input differs: {path}')
    approval=read_json(ROOT/'protocol.json',1_048_576)
    if approval.get('status')!='frozen' or approval.get('protocol_sha256')!=pre['protocol_sha256']:
        raise ValueError('Coordinator frozen protocol receipt missing or differs')
    done=read_json(EXTRACT/'run_receipt.json',1_048_576)
    if done.get('status')!='complete' or done.get('interface_sha256')!=pre['interface_sha256']:
        raise ValueError('Complete extraction receipt missing or differs')
    if done.get('faces_new',0)+done.get('faces_skipped',0)!=3312:
        raise ValueError('Extraction did not account for all 3312 faces')
    return pre,read_json(PLAN,20*1024**2),read_json(EXTRACT/'manifest.json',4*1024**2)


def build() -> None:
    pre,plan,index=frozen()
    if (OUT/'build_receipt.json').exists():raise FileExistsError('Completed build exists')
    synthetic=read_json(OUT/'synthetic_checks.json',1_048_576)
    if synthetic.get('status')!='passed' or synthetic.get('script_sha256')!=pre['script_sha256']:
        raise ValueError('Bound explicit permutation fixture missing')
    captures,_=plan_index(plan)
    grouped=defaultdict(dict)
    for row in index['rows']:
        grouped[row['capture_key']][(row['phase_deg'],row['slot'])]=row
    started=time.monotonic();source_bytes=0;receipt_bytes=0;output_bytes=0
    records=[];blocks_dir=OUT/'blocks';blocks_dir.mkdir(parents=True,exist_ok=True)
    for ci,(key,width) in enumerate(captures):
        if width!=1024:raise ValueError('Native7B fixed width must be 1024')
        block_id=f'{sha(key.encode())}:w{width}'
        destination=blocks_dir/(block_id+'.npz');sidecar=blocks_dir/(block_id+'.json')
        if destination.exists() and sidecar.exists():
            old=read_json(sidecar,50_000)
            if (old['block_sha256']!=sha_file(destination) or
                    old['preflight_sha256']!=sha_file(OUT/'preflight.json') or
                    old['capture_key']!=key):
                raise ValueError('Existing partial checkpoint identity differs')
            records.append(old);continue
        if destination.exists() or sidecar.exists():
            raise RuntimeError('Incomplete block checkpoint requires diagnosed retry')
        fields=[];sources=[]
        for phase in (0,45):
            ring=[]
            for slot in range(4):
                row=grouped[key][(phase,slot)];face=_face_path(row)
                rpath=face/'receipt.json';fpath=face/'regional.npy'
                rec=read_json(rpath,20_000);receipt_bytes+=rpath.stat().st_size
                if (rec.get('status')!='complete' or rec.get('interface_sha256')!=pre['interface_sha256'] or
                    rec.get('capture_key')!=key or rec.get('phase_deg')!=phase or
                    rec.get('slot')!=slot or rec.get('source',{}).get('rgb_sha256')!=row['rgb_sha256']):
                    raise ValueError(f'Face receipt identity differs: {face}')
                raw=fpath.read_bytes();source_bytes+=len(raw)
                if sha(raw)!=rec.get('regional_sha256'):
                    raise ValueError(f'Regional field hash differs: {fpath}')
                arr=np.load(BytesIO(raw),allow_pickle=False)
                if arr.shape!=(64,4096) or arr.dtype!=np.float32 or not np.isfinite(arr).all():
                    raise ValueError(f'Regional field shape/dtype/finite differs: {fpath}')
                ring.append(arr)
                sources.append({'path':str(fpath),'bytes':len(raw),'sha256':rec['regional_sha256'],
                    'receipt_sha256':sha_file(rpath),'phase_deg':phase,'slot':slot})
            fields.append(np.stack(ring))
        values=block_from_fields(fields)
        tmp=destination.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,**values);os.replace(tmp,destination)
        side={'schema':'step9_native7b_capture_block/1','capture_key':key,'width':width,
            'block_id':block_id,'block_path':str(destination),'block_sha256':sha_file(destination),
            'block_bytes':destination.stat().st_size,'sources':sources,
            'preflight_sha256':sha_file(OUT/'preflight.json')}
        write_new(sidecar,encoded(side));records.append(side)
        output_bytes+=destination.stat().st_size+sidecar.stat().st_size
        if (ci+1)%16==0:
            print(f'[7b-analysis-build] {ci+1}/414 source_bytes={source_bytes}',flush=True)
        if memory_peak_kib()>MAX_RSS_KIB:
            raise MemoryError('Analysis build exceeded 8 GiB process RSS safeguard')
    write_new(OUT/'build_receipt.json',encoded({'schema':'step9_native7b_build/1',
        'status':'complete','records':records,'capture_count':len(records),
        'preflight_sha256':sha_file(OUT/'preflight.json'),
        'extraction_receipt_sha256':sha_file(EXTRACT/'run_receipt.json'),
        'source_regional_bytes_read_this_invocation':source_bytes,
        'source_receipt_bytes_read_this_invocation':receipt_bytes,
        'block_bytes_written_this_invocation':output_bytes,
        'elapsed_seconds':time.monotonic()-started,'peak_rss_kib':memory_peak_kib()}))


def _load_blocks(build_receipt: dict,preflight_sha: str) -> tuple[dict,int]:
    out={};read_bytes=0
    for record in build_receipt['records']:
        if record['preflight_sha256']!=preflight_sha:
            raise ValueError('Block preflight binding differs')
        path=Path(record['block_path']);raw=path.read_bytes();read_bytes+=len(raw)
        if len(raw)!=record['block_bytes'] or sha(raw)!=record['block_sha256']:
            raise ValueError(f'Block hash/size differs: {path}')
        with np.load(BytesIO(raw),allow_pickle=False) as z:
            block={name:z[name] for name in z.files}
        if (block['dense_m1'].shape!=(8,3*4096) or block['dense_m2'].shape!=(8,3*4096)
                or block['m0_content'].shape!=(4096,)):
            raise ValueError(f'Block moment shape differs: {path}')
        out[record['block_id']]=block
    if len(out)!=414:raise ValueError('Exactly 414 capture blocks required')
    return out,read_bytes


def _energy_summary(energies: list[dict]) -> list[dict]:
    groups=defaultdict(list)
    for row in energies:
        groups[(row['variant'],'centered' if row['variant']!='content' else 'raw')].append(row)
    result=[]
    for (variant,field),rr in sorted(groups.items()):
        key='centered_energy' if field=='centered' else 'raw_energy'
        vals=np.array([r[key] for r in rr],np.float64)
        if np.any(vals < -1e-8):raise ArithmeticError('Negative feature energy')
        vals=np.sort(np.maximum(0.,vals))[::-1]
        total=float(vals.sum())
        result.append({'variant':variant,'field':field,'capture_count':len(vals),
            'minimum':float(vals.min()),'median':float(np.median(vals)),
            'maximum':float(vals.max()),
            'top_one_share':float(vals[0]/total) if total>0 else None,
            'top_five_share':float(vals[:5].sum()/total) if total>0 else None,
            'top_ten_percent_share':float(vals[:max(1,math.ceil(.1*len(vals)))].sum()/total) if total>0 else None})
    return result


def analyze() -> None:
    pre,plan,_=frozen()
    if (OUT/'result_receipt.json').exists():raise FileExistsError('Completed result exists')
    build_receipt=read_json(OUT/'build_receipt.json',4*1024**2)
    if (build_receipt.get('status')!='complete' or build_receipt['capture_count']!=414 or
            build_receipt['preflight_sha256']!=sha_file(OUT/'preflight.json')):
        raise ValueError('Complete bound block build required')
    started=time.monotonic();blocks,block_read=_load_blocks(build_receipt,sha_file(OUT/'preflight.json'))
    captures,ident=plan_index(plan)
    edges={};edge_rows=[];rows=[];summaries=[]
    def edge(a: str,b: str) -> dict:
        key=tuple(sorted((a,b)))
        if key not in edges:
            value=kernel_terms(blocks[key[0]],blocks[key[1]])
            edges[key]=value
            edge_rows.append({'unit_a':key[0],'unit_b':key[1],**value})
        return edges[key]
    def capture_id(key: str,width: int) -> str:
        return ident[(key,width)]
    for si,s in enumerate(plan['strata']):
        bypair={p['pair_id']:p for p in s['repeat_pairs']}
        for variant in (*VARIANTS,'content'):
            for field in (FIELDS if variant!='content' else ('raw',)):
                k=lambda a,b:edge(a,b)[variant]
                for collection,quartets in (('all',s['all_quartets']),('greedy',s['greedy_quartets'])):
                    bucket=[]
                    for q in quartets:
                        pa,pb=bypair[q['pair_a']],bypair[q['pair_b']]
                        ep,eq,lp,lq=(capture_id(key,s['width']) for key in
                            (pa['early_key'],pb['early_key'],pa['late_key'],pb['late_key']))
                        values=statistics(k,ep,eq,lp,lq,field)
                        row={'stratum_id':s['stratum_id'],'arm':s['arm'],'area_id':s['area_id'],
                            'ordered_datepair':s['ordered_datepair'],'width':s['width'],
                            'variant':variant,'field':field,'collection':collection,**q,**values}
                        rows.append(row);bucket.append(row)
                    summary={'stratum_id':s['stratum_id'],'arm':s['arm'],'area_id':s['area_id'],
                        'ordered_datepair':s['ordered_datepair'],'width':s['width'],
                        'variant':variant,'field':field,'collection':collection,
                        **aggregate(bucket,collection)}
                    summary['C_over_same_visit_between_place_distance']=ratio(
                        summary['C'],summary['same_visit_between_place_distance'])
                    summaries.append(summary)
        print(f'[7b-analysis] stratum {si+1}/17 edges={len(edges)} rows={len(rows)}',flush=True)
        if memory_peak_kib()>MAX_RSS_KIB:
            raise MemoryError('Analysis exceeded 8 GiB process RSS safeguard')
    energies=[]
    for key,width in captures:
        uid=capture_id(key,width);terms=edge(uid,uid)
        for variant in (*VARIANTS,'content'):
            rr=terms[variant]
            raw=rr['raw'];centered=rr['centered'] if variant!='content' else None
            energies.append({'unit_id':uid,'capture_key':key,'width':width,
                'variant':variant,'raw_energy':raw,'centered_energy':centered,
                'centered_to_raw':centered/raw if centered is not None and raw>0 else None})
    ar=area_aggregates(summaries)
    edge_raw=''.join(json.dumps(r,sort_keys=True,allow_nan=False)+'\n' for r in edge_rows).encode()
    row_raw=''.join(json.dumps(r,sort_keys=True,allow_nan=False)+'\n' for r in rows).encode()
    write_new(OUT/'edge_kernels.jsonl',edge_raw)
    write_new(OUT/'quartet_rows.jsonl',row_raw)
    result={'schema':'step9_native7b_analysis_results/1','status':'descriptive',
        'protocol_sha256':pre['protocol_sha256'],'plan_sha256':pre['plan_sha256'],
        'interface_sha256':pre['interface_sha256'],'build_receipt_sha256':sha_file(OUT/'build_receipt.json'),
        'edge_kernels':{'path':str(OUT/'edge_kernels.jsonl'),'sha256':sha(edge_raw),'count':len(edge_rows)},
        'quartet_rows':{'path':str(OUT/'quartet_rows.jsonl'),'sha256':sha(row_raw),'count':len(rows)},
        'stratum_summaries':summaries,'area_aggregates':ar,'capture_energies':energies,
        'energy_summary':_energy_summary(energies),
        'population':{'capture_count':414,'face_count':3312,'strata_count':17,
            'all_quartets':7917,'greedy_quartets':2187},
        'support_only_control':{'scope':'unmasked original area-weighted regional fields',
            'result':'analytic zero arrangement residual for a constant support channel',
            'reason':'all cells enter with identical face-local area weights; equal sector moments cancel for m>0'},
        'interpretation':'Artificial paired-sector permutation; no physical null, p-values, or independent-of-content claim. Native7B final-normalized patches and old ViT-L DINO.txt head-aligned patches differ in encoder, head, and stored precision.',
        'resource_accounting':{'block_bytes_read_once':block_read,
            'edge_output_bytes':len(edge_raw),'quartet_output_bytes':len(row_raw),
            'peak_rss_kib':memory_peak_kib(),'elapsed_seconds':time.monotonic()-started,
            'read_forecast_amendment':'Initial 2 GiB derived-read forecast revised to at least 3.47 GB regional fields plus block reads; coordinator admitted physical-capacity run'}}
    write_new(OUT/'results.json',encoded(result))
    write_new(OUT/'result_receipt.json',encoded({'schema':'step9_native7b_analysis_result_receipt/1',
        'status':'complete','result_sha256':sha_file(OUT/'results.json'),
        'edge_sha256':sha(edge_raw),'row_sha256':sha(row_raw),
        'script_sha256':pre['script_sha256'],'protocol_sha256':pre['protocol_sha256']}))


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation',choices=('test','preflight','build','analyze'))
    args=parser.parse_args()
    if args.operation=='test':test()
    elif args.operation=='preflight':preflight()
    elif args.operation=='build':build()
    else:analyze()


if __name__=='__main__':main()
