#!/usr/bin/env python3
"""Finite saved-field Step 9 arrangement control. No extraction or matching.

preflight reads metadata/stat/receipts only. build and analyze require a frozen
protocol.json in ROOT. Each operation refuses to overwrite its completed stage.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from functools import lru_cache
from io import BytesIO
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import resource
import shutil
import time

import numpy as np
from scipy import sparse

import step9_crop_phase as geometry


REPO = Path(__file__).resolve().parents[3]
BASE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex')
ROOT = BASE/'step9_arrangement_control_20261230'
REPEAT = BASE/'step9_repeat_validation_20261230'
DEV = BASE/'step9_crop_phase_20261230'
AUG = BASE/'step9_augmentation_20261230'
DEV_MANIFEST = BASE/'panorama_repeat_expansion_20261229/whole_panorama_fallback/family_heading_panel/closeout_attempt/input_manifest.json'
MAX_VISUAL_READ = 4 * 1024**3
MAX_OUTPUT = 4 * 1024**3
MIN_FREE = 20 * 1024**3
MIN_AVAILABLE_KIB = 24 * 1024**2
MAX_RSS_KIB = 24 * 1024**2
FAMILIES = ('dense', 'national_sparse')
PERMS = tuple(itertools.permutations(range(4)))
WEIGHTS = {}
T_ORIG = {}
T_MEAN = {}
T_RESID = {}
VARIANTS = ('within', 'field', 'cross')
for m in (1, 2):
    w = np.exp(-1j*m*np.pi*np.arange(4)/2)
    # pi[s] is the destination slot of the original sector s.
    permw = np.stack([w[list(pi)] for pi in PERMS])
    WEIGHTS[m] = permw
    base0 = np.outer(w, w.conj())
    base_mean = np.mean(np.einsum('ps,pt->pst', permw, permw.conj()), axis=0)
    T_ORIG[m]={};T_MEAN[m]={};T_RESID[m]={}
    for variant in VARIANTS:
        orig=np.zeros((8,8),np.complex128)
        mean=np.zeros((8,8),np.complex128)
        for ring_a in range(2):
            for ring_b in range(2):
                factor=(.5 if ring_a==ring_b else 0) if variant=='within' else (
                        .25 if variant=='field' or ring_a!=ring_b else 0)
                orig[4*ring_a:4*ring_a+4,4*ring_b:4*ring_b+4]=factor*base0
                mean[4*ring_a:4*ring_a+4,4*ring_b:4*ring_b+4]=factor*base_mean
        T_ORIG[m][variant]=orig
        T_MEAN[m][variant]=mean
        T_RESID[m][variant]=orig-mean


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def json_bytes(obj) -> bytes:
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False)+'\n').encode()


def write_new(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() == data:
            return
        raise RuntimeError(f'Refuse to replace existing checkpoint: {path}')
    tmp = path.with_name(path.name+'.tmp')
    with tmp.open('xb') as f:
        f.write(data)
    os.replace(tmp, path)


def read_small_json(path: Path, limit: int = 25*1024**2):
    if path.stat().st_size > limit:
        raise ValueError(f'Metadata exceeds named read bound: {path}')
    return json.loads(path.read_bytes())


def resource_guard(output_bytes: int = 0) -> dict:
    mem = next((int(x.split()[1]) for x in Path('/proc/meminfo').read_text().splitlines()
                if x.startswith('MemAvailable:')), None)
    free = shutil.disk_usage(ROOT).free
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if mem is None or mem < MIN_AVAILABLE_KIB or free < MIN_FREE or rss > MAX_RSS_KIB or output_bytes > MAX_OUTPUT:
        raise RuntimeError('Local RAM/disk/output safeguard reached')
    return {'mem_available_kib':mem,'disk_free_bytes':free,'peak_rss_kib':rss,
            'output_bytes':output_bytes}


def repeat_paths(key: str, width: int, phase: int) -> tuple[Path, Path]:
    stem = REPEAT/'measurement'/'units'/sha(key.encode())/f'w{width}'/f'p{phase:03d}'
    return stem/'visual.npz', stem/'receipt.json'


def dev_paths(qi: int, width: int, phase: float, ci: int) -> tuple[Path, Path]:
    root = AUG if phase == 67.5 else DEV
    sid = f'q{qi:02d}_w{width}_p{int(round(phase*10)):03d}'
    stem = root/'run'/'sets'/sid/f'c{ci}'
    return stem/'visual.npz', stem/'receipt.json'


def inventory() -> dict:
    analysis_path = REPEAT/'analysis'/'plan.json'
    measurement_path = REPEAT/'measurement'/'plan.json'
    repeat = read_small_json(analysis_path)
    measurement = read_small_json(measurement_path, 2*1024**2)
    manifest_raw = DEV_MANIFEST.read_bytes()
    if len(manifest_raw)>1_048_576:
        raise ValueError('Named development manifest too large')
    dev_manifest = json.loads(manifest_raw)
    quartets = dev_manifest['first_12_quartets_lexical']
    if len(quartets)!=12 or repeat.get('schema')!='step9_repeat_analysis_plan/1' or measurement.get('accepted_capture_count')!=414:
        raise ValueError('Frozen population/plan identity differs')
    capwidth = {}
    for s in repeat['strata']:
        for p in s['repeat_pairs']:
            for key in (p['early_key'],p['late_key']):
                capwidth[(key,s['width'])] = None
    if len({key for key,_ in capwidth}) != 414:
        raise ValueError('Expected all 414 retained repeat captures')
    units=[]
    for key,width in sorted(capwidth):
        paths=[]
        for phase in (0,45):
            visual,receipt = repeat_paths(key,width,phase)
            paths.append({'phase':phase,'visual':str(visual),'receipt':str(receipt)})
        units.append({'id':f'repeat:{sha(key.encode())}:w{width}', 'scope':'repeat',
                      'capture_key':key,'width':width,'layout':[0,45],'paths':paths})
    for qi,q in enumerate(quartets):
        if len(q['keys'])!=4:
            raise ValueError('Development quartet lost four roles')
        for width in (512,1024):
            for phases in ((0,45),(22.5,67.5)):
                for ci,key in enumerate(q['keys']):
                    paths=[]
                    for phase in phases:
                        visual,receipt=dev_paths(qi,width,phase,ci)
                        paths.append({'phase':phase,'visual':str(visual),'receipt':str(receipt)})
                    units.append({'id':f'dev:q{qi:02d}:w{width}:l{0 if phases[0]==0 else 1}:c{ci}',
                                  'scope':'development','capture_key':key,'quartet':qi,
                                  'role':ci,'width':width,'layout':list(phases),'paths':paths})
    input_bytes=0; metadata_bytes=analysis_path.stat().st_size+measurement_path.stat().st_size+len(manifest_raw)
    for unit in units:
        for entry in unit['paths']:
            visual,receipt=Path(entry['visual']),Path(entry['receipt'])
            size=visual.stat().st_size
            if not 0<size<64*1024**2:
                raise ValueError(f'Unexpected visual container size: {visual}')
            rr=read_small_json(receipt, 100_000)
            metadata_bytes+=receipt.stat().st_size
            if rr.get('status')!='complete' or rr.get('capture_key')!=unit['capture_key']:
                raise ValueError(f'Unit receipt/capture mismatch: {receipt}')
            if unit['scope']=='repeat':
                if (rr.get('phase_deg')!=entry['phase'] or rr.get('width')!=unit['width']
                        or not isinstance(rr.get('visual_sha256'),str)):
                    raise ValueError(f'Repeat visual binding missing: {receipt}')
                expected=rr['visual_sha256']
            else:
                expected=None  # Dev receipt binds input but has no visual digest.
            entry.update({'bytes':size,'expected_sha256':expected,
                          'receipt_sha256':sha_file(receipt)})
            input_bytes+=size
    if input_bytes>MAX_VISUAL_READ:
        raise RuntimeError(f'Visual read forecast exceeds 4 GiB: {input_bytes}')
    return {'schema':'step9_arrangement_preflight/1','status':'metadata_only',
            'script_sha256':sha_file(Path(__file__)),
            'repeat_analysis_plan':{'path':str(analysis_path),'sha256':sha_file(analysis_path)},
            'repeat_measurement_plan':{'path':str(measurement_path),'sha256':sha_file(measurement_path)},
            'development_manifest':{'path':str(DEV_MANIFEST),'sha256':sha(manifest_raw)},
            'units':units,'repeat_capture_count':len({key for key,_ in capwidth}),
            'unit_count':len(units),'visual_file_count':2*len(units),
            'forecast_visual_read_bytes':input_bytes,'metadata_bytes_read_forecast':metadata_bytes,
            'limits':{'visual_read_bytes':MAX_VISUAL_READ,'output_bytes':MAX_OUTPUT,
                      'peak_rss_kib':MAX_RSS_KIB,'min_mem_available_kib':MIN_AVAILABLE_KIB}}


def frozen() -> tuple[dict, str]:
    pre=read_small_json(ROOT/'preflight.json', 4*1024**2)
    if pre['script_sha256']!=sha_file(Path(__file__)):
        raise RuntimeError('Implementation changed after preflight')
    for name in ('repeat_analysis_plan','repeat_measurement_plan','development_manifest'):
        item=pre[name]
        if sha_file(Path(item['path']))!=item['sha256']:
            raise RuntimeError(f'Frozen metadata changed: {name}')
    path=ROOT/'protocol.json'
    if not path.is_file():
        raise RuntimeError('Coordinator frozen protocol.json required before numerical run')
    protocol=read_small_json(path, 1_048_576)
    if protocol.get('status') not in ('frozen','registered'):
        raise RuntimeError('Coordinator protocol must explicitly be frozen/registered')
    return pre,sha_file(path)


def unit_basis(phase: float, m: int) -> np.ndarray:
    # Local-frame basis includes the physical crop phase, but not sector yaw.
    # The earlier fixture registered 0/22.5/45; the separate augmentation adds
    # 67.5 with the identical grid shifted another 45 degrees.
    if phase==67.5:
        lon,lat,area=geometry.ray_grid(8,22.5)
        lon=lon+np.pi/4
    else:
        lon,lat,area=geometry.ray_grid(8,float(phase))
    local_lon=lon[:64]
    lat=lat[:64]; area=area[:64]
    z=np.sin(lat)
    vertical=np.stack((np.ones(64),z,(3*z*z-1)/2),axis=1)
    xy=np.cos(lat)*np.exp(-1j*local_lon)
    return (area[:,None]*vertical*(xy[:,None]**m)/(4*float(area.sum()))).astype(np.complex128)


def blocks(unit: dict, source_records: list) -> dict:
    dense={m:np.zeros((8,3*1024),np.complex128) for m in (1,2)}
    sp_rows={m:[] for m in (1,2)}
    sp_cols={m:[] for m in (1,2)}
    sp_data={m:[] for m in (1,2)}
    m0_dense=np.zeros((2,3,1024),np.float64)
    m0_sparse=np.zeros((2,3,32768),np.float64)
    for ring_index,entry in enumerate(unit['paths']):
        path=Path(entry['visual'])
        if path.stat().st_size!=entry['bytes'] or sha_file(Path(entry['receipt']))!=entry['receipt_sha256']:
            raise RuntimeError(f'Visual/receipt identity changed: {path}')
        raw=path.read_bytes()  # One compressed-source read; hash this same byte string.
        actual=sha(raw)
        if entry['expected_sha256'] is not None and actual!=entry['expected_sha256']:
            raise RuntimeError(f'Saved visual SHA mismatch: {path}')
        source_records.append({'path':str(path),'bytes':len(raw),'sha256':actual,
                               'receipt_sha256':entry['receipt_sha256'],
                               'stat_identity':{'device':path.stat().st_dev,'inode':path.stat().st_ino,
                                                'mtime_ns':path.stat().st_mtime_ns}})
        with np.load(BytesIO(raw),allow_pickle=False) as z:
            field=np.asarray(z['regional_dense'],np.float64)
            ids=np.asarray(z['national_ids'])
            values=np.asarray(z['national_values'],np.float64)
        if field.shape!=(4,64,1024) or ids.shape[:2]!=(4,64) or values.shape!=ids.shape:
            raise ValueError(f'Saved visual shapes differ: {path}')
        if not np.all(np.isfinite(field)) or not np.all(np.isfinite(values)):
            raise ValueError(f'Nonfinite visual fields: {path}')
        if np.any((ids<0)&(values!=0)) or np.any(ids>=32768):
            raise ValueError(f'Invalid national code identity: {path}')
        basis0=unit_basis(entry['phase'],0).real
        # Summation in the same original local face coordinates for each sector.
        for sector in range(4):
            m0_dense[ring_index] += basis0.T @ field[sector]
            good=(ids[sector]>=0)&(values[sector]!=0)
            for ell in range(3):
                np.add.at(m0_sparse[ring_index,ell],ids[sector][good],
                          (values[sector]*basis0[:,ell,None])[good])
        for m in (1,2):
            basis=unit_basis(entry['phase'],m)
            for sector in range(4):
                row=4*ring_index+sector
                dense[m][row] += (basis.T @ field[sector]).T.ravel()
                good=(ids[sector]>=0)&(values[sector]!=0)
                for ell in range(3):
                    sp_rows[m].append(np.full(int(good.sum()),row,np.int32))
                    sp_cols[m].append((ids[sector]+ell*32768)[good].astype(np.int32))
                    sp_data[m].append((values[sector]*basis[:,ell,None])[good])
    out={'m0_dense':m0_dense,'m0_sparse':m0_sparse}
    for m in (1,2):
        out[f'dense_m{m}']=dense[m]
        mat=sparse.coo_matrix((np.concatenate(sp_data[m]),
                               (np.concatenate(sp_rows[m]),np.concatenate(sp_cols[m]))),
                              shape=(8,3*32768)).tocsr()
        mat.sum_duplicates();mat.eliminate_zeros()
        out[f'sparse_m{m}_data']=mat.data
        out[f'sparse_m{m}_indices']=mat.indices
        out[f'sparse_m{m}_indptr']=mat.indptr
    return out


def contract(ta: np.ndarray,tb: np.ndarray,g: np.ndarray) -> float:
    return float(np.einsum('su,tv,st,uv->',ta.conj(),tb,g,g.conj(),optimize=True).real)


def gram(a,b,m:int,family:str) -> np.ndarray:
    if family=='dense':
        return a[f'dense_m{m}'].conj() @ b[f'dense_m{m}'].T
    aa=a[f'sparse_m{m}'];bb=b[f'sparse_m{m}']
    return (aa.conjugate() @ bb.T).toarray()


def kernel_terms(a,b,family:str) -> dict:
    out={v:{'raw':0.0,'a_permuted':0.0,'b_permuted':0.0,'both_permuted':0.0,'centered':0.0}
         for v in VARIANTS}
    for m in (1,2):
        g=gram(a,b,m,family)
        for variant in VARIANTS:
            t0,tm,tr=(z[m][variant] for z in (T_ORIG,T_MEAN,T_RESID))
            out[variant]['raw']+=contract(t0,t0,g)
            out[variant]['a_permuted']+=contract(tm,t0,g)
            out[variant]['b_permuted']+=contract(t0,tm,g)
            out[variant]['both_permuted']+=contract(tm,tm,g)
            out[variant]['centered']+=contract(tr,tr,g)
    for variant in VARIANTS:
        terms=out[variant]
        terms['permutation_mean']=terms['both_permuted']
        terms['mixed']=terms['raw']-terms['permutation_mean']-terms['centered']
    return out


def load_block(path: Path) -> dict:
    with np.load(path,allow_pickle=False) as z:
        out={k:z[k] for k in z.files}
    for m in (1,2):
        out[f'sparse_m{m}']=sparse.csr_matrix((out[f'sparse_m{m}_data'],
                                               out[f'sparse_m{m}_indices'],
                                               out[f'sparse_m{m}_indptr']),shape=(8,3*32768))
    return out


def synthetic() -> dict:
    rng=np.random.default_rng(20261230)
    maxdiff=0.0
    for trial in range(12):
        a={};b={}
        for m in (1,2):
            aa=rng.normal(size=(8,21))+1j*rng.normal(size=(8,21))
            bb=rng.normal(size=(8,21))+1j*rng.normal(size=(8,21))
            a[f'dense_m{m}']=aa;b[f'dense_m{m}']=bb
            a[f'sparse_m{m}']=sparse.csr_matrix(aa);b[f'sparse_m{m}']=sparse.csr_matrix(bb)
        for family in FAMILIES:
            got=kernel_terms(a,b,family)
            explicit={v:np.zeros((24,24)) for v in VARIANTS}
            for m in (1,2):
                aa=a[f'dense_m{m}'].reshape(2,4,21)
                bb=b[f'dense_m{m}'].reshape(2,4,21)
                vv=np.einsum('ps,rsd->prd',WEIGHTS[m],aa)
                ww=np.einsum('ps,rsd->prd',WEIGHTS[m],bb)
                g=np.einsum('prd,qtd->pqrt',vv.conj(),ww)
                explicit['within']+=.25*np.sum(np.abs(g)**2,axis=(2,3))
                explicit['field']+=np.abs(g.sum(axis=(2,3)))**2/16
                explicit['cross']+=np.real(g[:,:,1,0]*g[:,:,0,1].conj()
                                           +g[:,:,1,1]*g[:,:,0,0].conj())/8
            for variant in VARIANTS:
                table=explicit[variant]
                ref={'raw':table[0,0], 'a_permuted':table[:,0].mean(),
                     'b_permuted':table[0,:].mean(),'both_permuted':table.mean()}
                ref['centered']=ref['raw']-ref['a_permuted']-ref['b_permuted']+ref['both_permuted']
                for k in ref:
                    d=abs(got[variant][k]-ref[k]);maxdiff=max(maxdiff,d)
                    if d>1e-9*max(1,abs(ref[k])):
                        raise AssertionError(f'Synthetic 24-permutation kernel mismatch: {trial}/{family}/{variant}/{k} {d}')
                # Mean centered feature has zero kernel against any fixed feature.
                if abs(np.mean(table[:,0])-ref['a_permuted'])>1e-9:
                    raise AssertionError('Permutation mean not centered')
    # Geometry must keep zero-order content/vertical sums under sector reorder.
    cells=rng.normal(size=(2,4,64,5))
    before=np.zeros((3,5));after=np.zeros((3,5))
    for pi,phase in ((None,0.0),((2,0,3,1),45.0)):
        z=unit_basis(phase,0).real
        phase_index=0 if phase==0 else 1
        for s in range(4):
            before+=z.T@cells[phase_index,s]
            after+=z.T@cells[phase_index,s if pi is None else pi[s]]
    if not np.allclose(before,after,rtol=0,atol=1e-14):
        raise AssertionError('Zero-order content/vertical changed')
    constant={}
    for m in (1,2):
        sector=np.tile(unit_basis(0.0,m).sum(axis=0),5)
        constant[f'dense_m{m}']=np.tile(sector,(8,1)).astype(np.complex128)
    for variant,terms in kernel_terms(constant,constant,'dense').items():
        if abs(terms['centered'])>1e-20:
            raise AssertionError(f'Unmasked support-only residual is nonzero: {variant}')
    return {'schema':'step9_arrangement_synthetic_checks/1','status':'passed',
            'trials':12,'families':list(FAMILIES),'explicit_permutations':24,
            'variants':list(VARIANTS),
            'max_abs_kernel_difference':maxdiff,
            'geometry_m0_difference':float(np.max(np.abs(before-after))),
            'unmasked_constant_support_only_centered_zero':True,
            'scope':'synthetic arithmetic and geometry only; no saved feature outcomes'}


def preflight() -> None:
    ROOT.mkdir(parents=True,exist_ok=True)
    resource_guard()
    record=inventory()
    target=ROOT/'preflight.json'
    data=json_bytes(record)
    if target.exists() and target.read_bytes()!=data:
        if (ROOT/'build_receipt.json').exists():
            raise RuntimeError('Cannot refresh preflight after numerical build')
        tmp=target.with_name(target.name+'.tmp')
        tmp.write_bytes(data)
        os.replace(tmp,target)
    else:
        write_new(target,data)
    synthetic_target=ROOT/'synthetic_checks.json'
    synthetic_data=json_bytes(synthetic())
    if synthetic_target.exists() and synthetic_target.read_bytes()!=synthetic_data:
        if (ROOT/'build_receipt.json').exists():
            raise RuntimeError('Cannot refresh synthetic checks after numerical build')
        tmp=synthetic_target.with_name(synthetic_target.name+'.tmp')
        tmp.write_bytes(synthetic_data)
        os.replace(tmp,synthetic_target)
    else:
        write_new(synthetic_target,synthetic_data)


def build() -> None:
    pre,protocol_sha=frozen()
    if (ROOT/'build_receipt.json').exists():
        raise RuntimeError('Completed build exists; refuse overwrite')
    if not read_small_json(ROOT/'synthetic_checks.json')['status']=='passed':
        raise RuntimeError('Synthetic check missing')
    resource_guard()
    start=time.monotonic();read_count=0;out_count=0;records=[];reused=0
    directory=ROOT/'blocks';directory.mkdir(exist_ok=True)
    for n,unit in enumerate(pre['units']):
        target=directory/(unit['id'].replace(':','_')+'.npz')
        sidecar=target.with_suffix('.json')
        if target.exists() and sidecar.exists():
            record=read_small_json(sidecar,100_000)
            if (record.get('id')!=unit['id'] or record.get('protocol_sha256')!=protocol_sha
                    or record.get('preflight_sha256')!=sha_file(ROOT/'preflight.json')
                    or record.get('block_sha256')!=sha_file(target)
                    or record.get('block_bytes')!=target.stat().st_size):
                raise RuntimeError(f'Partial block binding differs: {target}')
            for entry,source in zip(unit['paths'],record['sources'],strict=True):
                path=Path(entry['visual']);stat=path.stat()
                identity={'device':stat.st_dev,'inode':stat.st_ino,'mtime_ns':stat.st_mtime_ns}
                if (source['path']!=str(path) or source['bytes']!=entry['bytes']
                        or source['stat_identity']!=identity
                        or source['receipt_sha256']!=sha_file(Path(entry['receipt']))):
                    raise RuntimeError(f'Reused source identity differs: {path}')
            reused+=1
        elif target.exists() or sidecar.exists():
            raise RuntimeError(f'Incomplete block/receipt pair needs diagnosed retry: {target}')
        else:
            sources=[]
            arrays=blocks(unit,sources)
            read_count+=sum(x['bytes'] for x in sources)
            if read_count>MAX_VISUAL_READ:
                raise RuntimeError('4 GiB visual read guard exceeded')
            tmp=target.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,**arrays)
            os.replace(tmp,target)
            record={'id':unit['id'],'block_path':str(target),
                    'block_bytes':target.stat().st_size,'block_sha256':sha_file(target),
                    'sources':sources,'protocol_sha256':protocol_sha,
                    'preflight_sha256':sha_file(ROOT/'preflight.json')}
            write_new(sidecar,json_bytes(record))
        out_count+=target.stat().st_size+sidecar.stat().st_size
        if n%16==0: resource_guard(out_count)
        records.append(record)
    resource_guard(out_count)
    write_new(ROOT/'build_receipt.json',json_bytes({
        'schema':'step9_arrangement_build/1','status':'complete','protocol_sha256':protocol_sha,
        'preflight_sha256':sha_file(ROOT/'preflight.json'),'records':records,
        'visual_source_bytes_read_this_invocation':read_count,'reused_blocks':reused,
        'unique_source_bytes_bound':sum(sum(s['bytes'] for s in r['sources']) for r in records),
        'block_output_bytes':out_count,
        'elapsed_seconds':time.monotonic()-start,'resources':resource_guard(out_count)}))


def edge_stats(k, ep,eq,lp,lq,field:str) -> dict:
    def dist(a,b):
        x=k(a,a)[field]+k(b,b)[field]-2*k(a,b)[field]
        if x < -1e-9*max(1,abs(k(a,a)[field]),abs(k(b,b)[field])):
            raise ArithmeticError(f'Negative feature distance: {field}/{a}/{b}/{x}')
        return max(0.0,x)
    c=k(ep,lp)[field]-k(ep,lq)[field]-k(eq,lp)[field]+k(eq,lq)[field]
    if field=='mixed':
        return {'C':c,'same_place_cross_visit_distance':None,
                'same_visit_between_place_distance':None,
                'cross_visit_between_place_distance':None}
    return {'C':c,
            'same_place_cross_visit_distance':(dist(ep,lp)+dist(eq,lq))/2,
            'same_visit_between_place_distance':(dist(ep,eq)+dist(lp,lq))/2,
            'cross_visit_between_place_distance':(dist(ep,lq)+dist(eq,lp))/2}


def aggregate(rows:list, collection:str) -> dict:
    if not rows:return {'quartet_count':0,'C':None}
    fields=('C','same_place_cross_visit_distance','same_visit_between_place_distance',
            'cross_visit_between_place_distance')
    if collection=='all':
        vals={f:(float(np.mean([r[f] for r in rows])) if rows[0][f] is not None else None)
              for f in fields}
    else:
        places=defaultdict(list)
        for r in rows:
            for place in (r['place_a'],r['place_b']):places[place].append(r)
        vals={f:(float(np.mean([np.mean([r[f] for r in v]) for v in places.values()]))
                 if rows[0][f] is not None else None)
              for f in fields}
    return {'quartet_count':len(rows),'distinct_places':len({p for r in rows for p in (r['place_a'],r['place_b'])}),**vals}


def analyze() -> None:
    pre,protocol_sha=frozen()
    if (ROOT/'result_receipt.json').exists():
        raise RuntimeError('Completed result exists; refuse overwrite')
    build=read_small_json(ROOT/'build_receipt.json',25*1024**2)
    if (build['status']!='complete' or build['protocol_sha256']!=protocol_sha
            or build['preflight_sha256']!=sha_file(ROOT/'preflight.json')):
        raise RuntimeError('Build and frozen protocol do not bind')
    plan=read_small_json(Path(pre['repeat_analysis_plan']['path']))
    start=time.monotonic()
    record_by_id={r['id']:r for r in build['records']}
    bykey={}
    for unit in pre['units']:
        r=record_by_id[unit['id']];p=Path(r['block_path'])
        if p.stat().st_size!=r['block_bytes'] or sha_file(p)!=r['block_sha256']:
            raise RuntimeError(f'Bound block changed: {p}')
        bykey[unit['id']]=load_block(p)
    # Only comparison edges are evaluated; no all-capture N x N matrix.
    cache={};edges=[]
    def k(a,b,family,variant):
        key=(family,*sorted((a,b)))
        if key not in cache:
            terms=kernel_terms(bykey[key[1]],bykey[key[2]],family)
            cache[key]=terms
            edges.append({'family':family,'unit_a':key[1],'unit_b':key[2],
                          'within':terms['within'],'field':terms['field'],'cross':terms['cross']})
        return cache[key][variant]
    repeat_id={(u['capture_key'],u['width']):u['id'] for u in pre['units'] if u['scope']=='repeat'}
    dev_id={(u['quartet'],u['width'],tuple(u['layout']),u['role']):u['id']
            for u in pre['units'] if u['scope']=='development'}
    rows=[];summaries=[]
    for s in plan['strata']:
        bypair={p['pair_id']:p for p in s['repeat_pairs']}
        for family in FAMILIES:
            for variant in VARIANTS:
              kk=lambda a,b:k(a,b,family,variant)
              for field in ('raw','centered','permutation_mean','mixed'):
                for collection,qs in (('all',s['all_quartets']),('greedy',s['greedy_quartets'])):
                    bucket=[]
                    for q in qs:
                        pa,pb=bypair[q['pair_a']],bypair[q['pair_b']]
                        ep,eq,lp,lq=(repeat_id[(key,s['width'])] for key in
                                     (pa['early_key'],pb['early_key'],pa['late_key'],pb['late_key']))
                        stats=edge_stats(kk,ep,eq,lp,lq,field)
                        row={'scope':'repeat','stratum_id':s['stratum_id'],'arm':s['arm'],
                             'area_id':s['area_id'],'ordered_datepair':s['ordered_datepair'],
                             'width':s['width'],'family':family,'variant':variant,'field':field,'collection':collection,
                             **q,**stats}
                        rows.append(row);bucket.append(row)
                    summaries.append({'scope':'repeat','stratum_id':s['stratum_id'],'arm':s['arm'],
                                      'area_id':s['area_id'],'ordered_datepair':s['ordered_datepair'],
                                      'width':s['width'],'family':family,'variant':variant,'field':field,
                                      'collection':collection,**aggregate(bucket,collection)})
    area_aggregates=[]
    groups=defaultdict(list)
    for s in summaries:
        if s['C'] is not None:groups[(s['arm'],s['family'],s['variant'],s['field'],s['collection'])].append(s)
    for (arm,family,variant,field,collection),ss in groups.items():
        areas=defaultdict(lambda:defaultdict(list))
        for s in ss:areas[s['area_id']][s['ordered_datepair']].append(s)
        area_values={area:{f:(float(np.mean([np.mean([v[f] for v in date_rows])
                                            for date_rows in dates.values()]))
                              if next(iter(dates.values()))[0][f] is not None else None)
                           for f in ('C','same_place_cross_visit_distance',
                                     'same_visit_between_place_distance','cross_visit_between_place_distance')}
                     for area,dates in areas.items()}
        overall={f:(float(np.mean([v[f] for v in area_values.values()]))
                    if next(iter(area_values.values()))[f] is not None else None)
                 for f in next(iter(area_values.values()))}
        area_aggregates.append({'arm':arm,'family':family,'variant':variant,'field':field,'collection':collection,
                                'area_count':len(area_values),'area_values':area_values,
                                'equal_datepair_then_equal_area':overall,
                                'aggregation':'quartet mean' if collection=='all' else
                                'partners per place, places, datepairs, areas'})
    energies=[];energy_summary=[]
    repeat_units=[u for u in pre['units'] if u['scope']=='repeat']
    for unit in repeat_units:
        uid=unit['id']
        for family in FAMILIES:
            for variant in VARIANTS:
                self_terms=k(uid,uid,family,variant)
                raw=self_terms['raw'];centered=self_terms['centered']
                energies.append({'unit_id':uid,'capture_key':unit['capture_key'],'width':unit['width'],
                                 'family':family,'variant':variant,'raw_energy':raw,
                                 'centered_energy':centered,
                                 'centered_to_raw':centered/raw if raw>0 else None})
    for family in FAMILIES:
        for variant in VARIANTS:
            vals=np.array([r['centered_energy'] for r in energies
                           if r['family']==family and r['variant']==variant],np.float64)
            if np.any(vals < -1e-9):
                raise ArithmeticError('Negative centered feature energy')
            vals=np.sort(np.maximum(vals,0))[::-1]
            total=float(vals.sum())
            energy_summary.append({'family':family,'variant':variant,'capture_width_units':len(vals),
                                   'minimum':float(vals.min()),'median':float(np.median(vals)),
                                   'maximum':float(vals.max()),
                                   'top_one_share':float(vals[0]/total) if total>0 else None,
                                   'top_five_share':float(vals[:5].sum()/total) if total>0 else None,
                                   'top_ten_percent_share':float(vals[:max(1,math.ceil(len(vals)*.1))].sum()/total) if total>0 else None})
    dev_rows=[];dev_summary=[]
    for qi in range(12):
        for width in (512,1024):
            la=(0,45);lb=(22.5,67.5)
            for family in FAMILIES:
              for variant in VARIANTS:
                kk=lambda a,b:k(a,b,family,variant)
                for field in ('raw','centered'):
                    aa=[dev_id[qi,width,la,c] for c in range(4)]
                    bb=[dev_id[qi,width,lb,c] for c in range(4)]
                    def d(x,y):
                        return max(0.0,kk(x,x)[field]+kk(y,y)[field]-2*kk(x,y)[field])
                    crop=float(np.mean([d(aa[c],bb[c]) for c in range(4)]))
                    ref=float(np.mean([d(ids[0],ids[2]) for ids in (aa,bb)]+[d(ids[1],ids[3]) for ids in (aa,bb)]))
                    ca=edge_stats(kk,aa[0],aa[2],aa[1],aa[3],field)['C']
                    cb=edge_stats(kk,bb[0],bb[2],bb[1],bb[3],field)['C']
                    assignments=[edge_stats(kk,x[0],x[2],y[1],y[3],field)['C']
                                 for x in (aa,bb) for y in (aa,bb)]
                    dev_rows.append({'quartet':qi,'width':width,'family':family,'variant':variant,'field':field,
                                     'crop_distance_mean':crop,'same_visit_between_place_reference':ref,
                                     'crop_reference_ratio':crop/ref if ref>0 else None,
                                     'C_layout_a':ca,'C_layout_b':cb,
                                     'C_layout_a_early_b_late':assignments[1],
                                     'C_layout_b_early_a_late':assignments[2],
                                     'C_four_layout_assignments_mean':float(np.mean(assignments))})
    for width in (512,1024):
        for family in FAMILIES:
          for variant in VARIANTS:
            for field in ('raw','centered'):
                subset=[r for r in dev_rows if r['width']==width and r['family']==family and r['variant']==variant and r['field']==field]
                num=float(np.mean([r['crop_distance_mean'] for r in subset]));den=float(np.mean([r['same_visit_between_place_reference'] for r in subset]))
                dev_summary.append({'width':width,'family':family,'variant':variant,'field':field,'quartets':len(subset),
                                    'equal_quartet_mean_crop_distance':num,
                                    'equal_quartet_mean_reference':den,
                                    'ratio_of_equal_quartet_means':num/den if den>0 else None})
    # Stage immutable machine-readable outputs. Independent checker uses blocks and edges.
    edge_data=''.join(json.dumps(r,sort_keys=True,allow_nan=False)+'\n' for r in edges).encode()
    row_data=''.join(json.dumps(r,sort_keys=True,allow_nan=False)+'\n' for r in rows).encode()
    write_new(ROOT/'edge_kernels.jsonl',edge_data)
    write_new(ROOT/'quartet_rows.jsonl',row_data)
    result={'schema':'step9_arrangement_results/1','status':'descriptive',
            'protocol_sha256':protocol_sha,'build_receipt_sha256':sha_file(ROOT/'build_receipt.json'),
            'edge_kernels':{'path':str(ROOT/'edge_kernels.jsonl'),'sha256':sha(edge_data),'count':len(edges)},
            'quartet_rows':{'path':str(ROOT/'quartet_rows.jsonl'),'sha256':sha(row_data),'count':len(rows)},
            'stratum_summaries':summaries,'area_aggregates':area_aggregates,
            'capture_energies':energies,'energy_summary':energy_summary,
            'development_quartet_rows':dev_rows,'development_aggregate':dev_summary,
            'support_only_control':{'scope':'primary unmasked geometry',
                                    'result':'analytic zero arrangement residual',
                                    'reason':'all 8x8 cells enter with the same face-local area weights; a constant support channel has equal sector moments and every m>0 sector sum cancels'},
            'interpretation':'Artificial paired-sector permutation; no physical null, p-values, or independent-of-content claim.',
            'elapsed_seconds':time.monotonic()-start,
            'resources':resource_guard(build['block_output_bytes']+len(edge_data)+len(row_data))}
    write_new(ROOT/'results.json',json_bytes(result))
    write_new(ROOT/'result_receipt.json',json_bytes({'schema':'step9_arrangement_result_receipt/1',
        'status':'complete','protocol_sha256':protocol_sha,'results_sha256':sha_file(ROOT/'results.json'),
        'edge_sha256':sha(edge_data),'row_sha256':sha(row_data)}))


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation',choices=('preflight','build','analyze'))
    args=parser.parse_args()
    if args.operation=='preflight':preflight()
    elif args.operation=='build':build()
    else:analyze()


if __name__=='__main__':main()
