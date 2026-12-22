#!/usr/bin/env python3
"""Full-coordinate visual affinity to a fixed sampled capture reference.

The curve varies tolerated *visual* difference; geography never predicts the
profile. Every query retains its capture identity and location. National work
must enter the shared memory gate. No national all-pairs matrix is constructed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import shape
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
MODEL = '9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'
AXES = 2112
FIT = Path('/media/jubooz/DISK_4/plonk_localizability_20261012')
PLAN = Path('/media/jubooz/DISK_4/multilevel_axis_display_50m_20261011/observed/PLAN.json')
ANCHOR = Path('/media/jubooz/DISK_4/distribution_recurrence_20261012/PREPARED.json')
OUT = Path('/media/jubooz/DISK_4/visual_tolerance_recurrence_20261013')
REGISTRATION = ROOT / 'v2/visual_tolerance_recurrence_registration_20261013.md'
RADII_M = np.array([20000., 50000., 100000.])
EXPONENTS = np.array([-2., -1.5, -1., -.5, 0., .5, 1.])
SOURCE_FAMILY = np.array([0, 1, 1, 2, 3, 4, 1, 1], np.int8)
META_COLUMNS = ['capture_id', 'capture_e', 'capture_n', 'group_id', 'source_code',
                'capture_track', 'independent_support_eligible']


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def readj(path):
    return json.loads(Path(path).read_text())


def writej(path, value):
    path = Path(path)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(temp, path)


def writen(path, value):
    path = Path(path)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temp.open('wb') as stream:
        np.save(stream, value, allow_pickle=False)
    os.replace(temp, path)


def writez(path, **arrays):
    path = Path(path)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temp.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temp, path)


def record(path):
    path = Path(path)
    return dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path))


def statok(path, identity):
    st = Path(path).stat()
    if st.st_size != identity['bytes'] or st.st_mtime_ns != identity['mtime_ns']:
        raise ValueError(f'Input identity changed: {path}')


def hash64(values, salt=20261013):
    value = np.asarray(values, dtype=np.uint64).copy() ^ np.uint64(salt)
    with np.errstate(over='ignore'):
        value += np.uint64(0x9e3779b97f4a7c15)
        value = (value ^ (value >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)
        value = (value ^ (value >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)
    return value ^ (value >> np.uint64(31))


def in_domain(frame, polygon):
    return shapely.intersects_xy(polygon, frame.capture_e.to_numpy(), frame.capture_n.to_numpy())


def nested_indices(frame, count, salt=20261013):
    if frame.capture_id.duplicated().any() or len(frame) < count:
        raise ValueError('Reference requires distinct IDs and enough eligible captures')
    return np.lexsort((frame.capture_id.to_numpy(), hash64(frame.capture_id.to_numpy(), salt)))[:count]


class Reference:
    def __init__(self, profiles, metadata, center=None):
        profiles = np.asarray(profiles, dtype=np.float32)
        if profiles.ndim != 2 or len(profiles) != len(metadata) or not np.isfinite(profiles).all():
            raise ValueError('Invalid reference profiles')
        if metadata.capture_id.duplicated().any():
            raise ValueError('Duplicate reference capture IDs')
        self.raw = profiles
        self.meta = metadata.reset_index(drop=True)
        self.center = (profiles.mean(0, dtype=np.float64).astype(np.float32)
                       if center is None else np.asarray(center, np.float32))
        self.x = np.ascontiguousarray(profiles - self.center)
        self.norm = np.einsum('ij,ij->i', self.x, self.x, dtype=np.float64).astype(np.float32)
        self.ids = self.meta.capture_id.to_numpy(np.int64)
        self.groups = self.meta.group_id.to_numpy(np.int64)
        self.source = self.meta.source_code.to_numpy(np.int8)
        if np.any((self.source < 0) | (self.source >= len(SOURCE_FAMILY))):
            raise ValueError('Unknown source family code')
        self.xy = self.meta[['capture_e', 'capture_n']].to_numpy(np.float64)
        self.xy_origin = self.xy.mean(0)
        self.xy_centered = self.xy - self.xy_origin
        self.xy_norm = np.square(self.xy_centered).sum(1)


def squared_distances(profiles, reference):
    profiles = np.asarray(profiles, dtype=np.float32)
    if profiles.ndim != 2 or profiles.shape[1] != reference.x.shape[1] or not np.isfinite(profiles).all():
        raise ValueError('Query profile dimensions/values differ')
    centered = np.ascontiguousarray(profiles - reference.center)
    norm = np.einsum('ij,ij->i', centered, centered, dtype=np.float64).astype(np.float32)
    d2 = centered @ reference.x.T
    d2 *= -2.
    d2 += norm[:, None]
    d2 += reference.norm[None, :]
    tolerance = 64 * np.finfo(np.float32).eps * np.maximum(norm[:, None] + reference.norm[None, :], 1.)
    if np.any(d2 < -tolerance):
        raise ValueError('Negative full-coordinate squared distance exceeds float32 tolerance')
    np.maximum(d2, 0., out=d2)
    return d2


def reduce_affinity(d2, query, reference, taus, radii=RADII_M, *, exclude_group=True, cross_family=False):
    """Bounded query×reference reduction; no geographic pairwise tensor.

    RMS is the pairwise geographic separation of independently drawn weighted
    reference locations, sqrt(2*trace(Cov)), not distance from the query.
    """
    taus = np.asarray(taus, np.float64)
    radii = np.asarray(radii, np.float64)
    if not np.isfinite(taus).all() or np.any(taus <= 0) or np.any(radii < 0):
        raise ValueError('Invalid visual or geographic scales')
    if d2.shape != (len(query), len(reference.ids)) or not np.isfinite(d2).all() or np.any(d2 < 0):
        raise ValueError('Invalid squared distances')
    ids = query.capture_id.to_numpy(np.int64)
    groups = query.group_id.to_numpy(np.int64)
    allowed = ids[:, None] != reference.ids[None, :]
    if exclude_group:
        allowed &= ~((groups[:, None] >= 0) & (reference.groups[None, :] >= 0) &
                     (groups[:, None] == reference.groups[None, :]))
    if cross_family:
        source = query.source_code.to_numpy(np.int8)
        if np.any((source < 0) | (source >= len(SOURCE_FAMILY))):
            raise ValueError('Unknown query source family')
        allowed &= SOURCE_FAMILY[source[:, None]] != SOURCE_FAMILY[reference.source[None, :]]
    xy = query[['capture_e', 'capture_n']].to_numpy(np.float64)
    geo2 = np.square(xy[:, None, 0] - reference.xy[None, :, 0])
    geo2 += np.square(xy[:, None, 1] - reference.xy[None, :, 1])
    eligibility = [allowed & (geo2 >= radius**2) for radius in radii]
    count = np.stack([mask.sum(1) for mask in eligibility], 1).astype(np.uint32)
    result = {name: np.full((len(query), len(taus), len(radii)), np.nan, np.float32)
              for name in ['affinity', 'ess', 'mc_se']}
    result['eligible_ref_counts'] = count
    result['all_eligible_ref_count'] = allowed.sum(1).astype(np.uint32)
    result['geographic_rms_km'] = np.full((len(query), len(taus)), np.nan, np.float32)
    for t, tau in enumerate(taus):
        affinity = np.exp(d2 * np.float32(-np.log(2.) / tau**2))
        for r, mask in enumerate(eligibility):
            w = np.where(mask, affinity, 0.)
            total = w.sum(1, dtype=np.float64)
            total2 = np.square(w, dtype=np.float64).sum(1)
            n = count[:, r].astype(np.float64)
            good = n > 0
            result['affinity'][good, t, r] = total[good] / n[good]
            hasweight = good & (total2 > 0)
            result['ess'][hasweight, t, r] = np.square(total[hasweight]) / total2[hasweight]
            result['ess'][good & ~hasweight, t, r] = 0.
            enough = n > 1
            variance = np.maximum(0., total2[enough] - np.square(total[enough]) / n[enough]) / (n[enough] - 1.)
            result['mc_se'][enough, t, r] = np.sqrt(variance / n[enough])
        w = np.where(allowed, affinity, 0.).astype(np.float64)
        total = w.sum(1)
        good = total > 0
        # All-mass underflow is an unavailable weighted spread, not zero spread.
        mean = np.zeros((len(query), 2), np.float64)
        mean[good] = (w @ reference.xy_centered)[good] / total[good, None]
        second = w @ reference.xy_norm
        variance = np.maximum(0., second[good] / total[good] - np.square(mean[good]).sum(1))
        result['geographic_rms_km'][good, t] = np.sqrt(2. * variance) / 1000.
    return result


def cuda_score(profiles, query, reference, taus, *, device, radii=RADII_M, exclude_group=True, cross_family=False):
    """Same full-coordinate calculation on an explicitly assigned CUDA device.

    TF32 is disabled. Accumulated moments and ordinary SE use float64; only
    blocked profile products and affinities use float32, as on the CPU path.
    """
    import torch
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    if not hasattr(reference,'cuda_cache'):reference.cuda_cache={}
    if device not in reference.cuda_cache:
        def tensor(x,dtype=None):return torch.as_tensor(np.array(x,copy=True),dtype=dtype,device=device)
        reference.cuda_cache[device]=dict(x=tensor(reference.x),norm=tensor(reference.norm),
            center=tensor(reference.center),ids=tensor(reference.ids),groups=tensor(reference.groups),
            source=tensor(SOURCE_FAMILY[reference.source]),xy=tensor(reference.xy),
            xy_centered=tensor(reference.xy_centered),xy_norm=tensor(reference.xy_norm))
    ref=reference.cuda_cache[device]
    raw=np.asarray(profiles,np.float32)
    if raw.shape!=(len(query),reference.x.shape[1]) or not np.isfinite(raw).all():
        raise ValueError('Invalid CUDA query profile')
    q=torch.as_tensor(np.array(raw,copy=True),device=device)-ref['center']
    norm=(q.double().square().sum(1)).float()
    d2=norm[:,None]+ref['norm'][None,:]-2*(q@ref['x'].T)
    tolerance=64*np.finfo(np.float32).eps*torch.maximum(norm[:,None]+ref['norm'][None,:],torch.tensor(1.,device=device))
    if bool((d2 < -tolerance).any()):raise ValueError('CUDA negative squared distance exceeds tolerance')
    d2.clamp_(min=0)
    ids=torch.as_tensor(query.capture_id.to_numpy(np.int64),device=device)
    groups=torch.as_tensor(query.group_id.to_numpy(np.int64),device=device)
    allowed=ids[:,None]!=ref['ids'][None,:]
    if exclude_group:
        allowed &= ~((groups[:,None]>=0)&(ref['groups'][None,:]>=0)&(groups[:,None]==ref['groups'][None,:]))
    if cross_family:
        source=torch.as_tensor(SOURCE_FAMILY[query.source_code.to_numpy(np.int8)],device=device)
        allowed &= source[:,None]!=ref['source'][None,:]
    xy=torch.as_tensor(query[['capture_e','capture_n']].to_numpy(np.float64),device=device)
    geo2=(xy[:,None,0]-ref['xy'][None,:,0]).square()+(xy[:,None,1]-ref['xy'][None,:,1]).square()
    masks=[allowed&(geo2>=float(r)**2) for r in radii]
    count=torch.stack([m.sum(1) for m in masks],1)
    out={k:torch.full((len(query),len(taus),len(radii)),float('nan'),device=device) for k in ['affinity','ess','mc_se']}
    rms=torch.full((len(query),len(taus)),float('nan'),device=device)
    for t,tau in enumerate(taus):
        affinity=torch.exp(d2*float(-np.log(2.)/float(tau)**2))
        for r,mask in enumerate(masks):
            w=torch.where(mask,affinity,0.).double()
            total=w.sum(1);total2=w.square().sum(1);n=count[:,r].double()
            good=n>0;weighted=good&(total2>0);enough=n>1
            out['affinity'][good,t,r]=(total[good]/n[good]).float()
            out['ess'][weighted,t,r]=(total[weighted].square()/total2[weighted]).float()
            out['ess'][good&~weighted,t,r]=0.
            variance=((total2[enough]-total[enough].square()/n[enough])/(n[enough]-1)).clamp(min=0)
            out['mc_se'][enough,t,r]=(variance/n[enough]).sqrt().float()
        w=torch.where(allowed,affinity,0.).double();total=w.sum(1);good=total>0
        mean=(w@ref['xy_centered'])[good]/total[good,None]
        variance=((w@ref['xy_norm'])[good]/total[good]-mean.square().sum(1)).clamp(min=0)
        rms[good,t]=(2*variance).sqrt().float()/1000.
    result={k:v.cpu().numpy() for k,v in out.items()}
    result.update(eligible_ref_counts=count.cpu().numpy().astype(np.uint32),
                  all_eligible_ref_count=allowed.sum(1).cpu().numpy().astype(np.uint32),
                  geographic_rms_km=rms.cpu().numpy())
    return result


def score_profiles(profiles, metadata, reference, taus, *, block=256, device='cpu', **options):
    parts = []
    for start in range(0, len(profiles), block):
        stop = min(start + block, len(profiles))
        if device=='cpu':
            parts.append(reduce_affinity(squared_distances(profiles[start:stop], reference),
                                        metadata.iloc[start:stop], reference, taus, **options))
        else:
            parts.append(cuda_score(profiles[start:stop],metadata.iloc[start:stop],reference,taus,
                                    device=device,**options))
    return {key: np.concatenate([piece[key] for piece in parts]) for key in parts[0]}


def float64_check(profiles, reference, seed=20261013):
    rng = np.random.default_rng(seed)
    qi = rng.integers(0, len(profiles), 64)
    ri = rng.integers(0, len(reference.ids), 64)
    unique = np.unique(qi)
    actual = squared_distances(profiles[unique], reference)[np.searchsorted(unique, qi), ri]
    exact = np.square(profiles[qi].astype(np.float64) - reference.raw[ri].astype(np.float64)).sum(1)
    error = np.abs(actual - exact)
    if np.any(error > 2e-5 * np.maximum(1., exact)):
        raise ValueError('Float32 full-profile distances fail independent float64 check')
    return dict(pairs=len(qi), max_abs_squared_distance_error=float(error.max()),
                mean_abs_squared_distance_error=float(error.mean()))


def load_bound_cohort(fit, name):
    receipt = readj(fit / 'PREPARED.json')
    for filename in [name + '.npy', name + '.parquet']:
        if sha(fit / filename) != receipt['files'][filename]['sha256']:
            raise ValueError(f'Cohort input changed: {filename}')
    x = np.load(fit / (name + '.npy'), mmap_mode='r')
    meta = pd.read_parquet(fit / (name + '.parquet'))
    if x.shape != (len(meta), AXES) or x.dtype != np.float32:
        raise ValueError('Cohort profile shape differs')
    return x, meta


def prepare(args):
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.registration.is_file():
        raise ValueError('Written registration must exist before preparing')
    plan = readj(args.plan)
    binding = plan['binding']
    if (binding['model'], binding['axes'], binding['mode']) != (MODEL, AXES, 'observed'):
        raise ValueError('Wrong frozen observed representation')
    anchor = readj(args.anchor)
    if anchor['model'] != MODEL or anchor['axes'] != AXES or anchor['sigma'] <= 0:
        raise ValueError('Invalid measured visual-distance anchor')
    identity = dict(schema='visual-tolerance-recurrence-plan-v1', model=MODEL, axes=AXES,
        source_plan=record(args.plan), source_binding_sha256=plan['binding_sha256'],
        cohort_receipt=record(args.fit / 'PREPARED.json'),
        swiss_domain=record(args.fit / 'swiss_support.geojson'), anchor=record(args.anchor),
        registration=record(args.registration), producer=record(__file__), seed=args.seed,
        reference_count=8192, diagnostic_reference_count=16384, tau_anchor=float(anchor['sigma']),
        tau= (float(anchor['sigma']) * 2.**EXPONENTS).tolist(), default_tau_index=4,
        radii_m=RADII_M.tolist(), query_block=args.block,backend=args.device,
        kernel='exp(-ln(2)*full_unwhitened_squared_profile_distance/tau^2)',
        weighting='Equal sampled reference captures; excludes query identity and its known dependence group.',
        population='All supported recorded query captures; finite hash reference from original training cohort inside Switzerland.',
        qualification='Sampled empirical capture-distribution estimate, not an exact full-reference result or validated human sameness.',
        mc_se='Ordinary reference-sample standard error; capture dependence makes this descriptive, not a confidence guarantee.',
        ess='(sum affinity)^2/sum affinity^2 over geographically eligible references; not independent acquisitions.',
        rms='sqrt(2*weighted coordinate variance) over all eligible reference locations, in km; not posterior entropy.')
    destination = args.output / 'PLAN.json'
    if destination.exists() and readj(destination) != identity:
        raise ValueError('Output generation identity differs; use a new output directory')
    if not destination.exists():
        writej(destination, identity)
    if (args.output / 'PREPARED.json').exists():
        result = readj(args.output / 'PREPARED.json')
        if result['identity_hash'] != sha(destination):
            raise ValueError('Reference checkpoint identity changed')
        for rec in result['files'].values():
            if sha(rec['path']) != rec['sha256']:
                raise ValueError('Reference checkpoint changed')
        return result
    polygon = shape(readj(args.fit / 'swiss_support.geojson')['geometry'])
    x, meta = load_bound_cohort(args.fit, 'train')
    valid = np.flatnonzero(in_domain(meta, polygon))
    selected = valid[nested_indices(meta.iloc[valid], 16384, args.seed)]
    reference = np.asarray(x[selected], np.float32)
    rmeta = meta.iloc[selected][META_COLUMNS].reset_index(drop=True)
    writen(args.output / 'reference16384.npy', reference)
    rmeta.to_parquet(args.output / 'reference16384.parquet', index=False)
    writen(args.output / 'center.npy', reference[:8192].mean(0, dtype=np.float64).astype(np.float32))
    result = dict(complete=True, identity_hash=sha(destination), reference_count=16384,
        production_reference_count=8192, training_in_domain_captures=len(valid),
        reference_groups=int(rmeta.group_id.nunique()),
        source_counts={str(k): int(v) for k,v in rmeta.source_code.value_counts().sort_index().items()},
        selector='Ascending salted capture-ID hash within in-domain original training cohort; nested prefixes.',
        files={f: record(args.output / f) for f in ['reference16384.npy','reference16384.parquet','center.npy']})
    writej(args.output / 'PREPARED.json', result)
    return result


def load_reference(args, n=8192):
    x = np.load(args.output / 'reference16384.npy', mmap_mode='r')[:n]
    meta = pd.read_parquet(args.output / 'reference16384.parquet').iloc[:n]
    return Reference(x, meta, np.load(args.output / 'center.npy'))


def difference(left, right):
    good = np.isfinite(left) & np.isfinite(right)
    delta = np.abs(left[good].astype(np.float64) - right[good])
    ranks=[]
    for index in np.ndindex(left.shape[1:]):
        sl=(slice(None),)+index; keep=good[sl]
        a=left[sl][keep];b=right[sl][keep]
        ranks.append(float(spearmanr(a,b).statistic) if len(a)>1 and np.ptp(a)>0 and np.ptp(b)>0 else None)
    return dict(finite_comparisons=int(good.sum()), mean_absolute=float(delta.mean()) if len(delta) else None,
                median_absolute=float(np.median(delta)) if len(delta) else None,
                p95_absolute=float(np.quantile(delta,.95)) if len(delta) else None,
                max_absolute=float(delta.max()) if len(delta) else None,
                rank_spearman_by_scale=np.array(ranks,dtype=object).reshape(left.shape[1:]).tolist())


def json_array(a):
    return np.where(np.isfinite(a), a, None).tolist()


def panel(args):
    prepare(args)
    plan = readj(args.output / 'PLAN.json'); taus = np.array(plan['tau'])
    polygon = shape(readj(args.fit / 'swiss_support.geojson')['geometry'])
    x, meta = load_bound_cohort(args.fit, 'tune')
    valid = np.flatnonzero(in_domain(meta, polygon))
    selected = valid[nested_indices(meta.iloc[valid], 256, args.seed ^ 6173)]
    gx, gm = load_bound_cohort(args.fit, 'gallery')
    query = pd.concat([meta.iloc[selected][META_COLUMNS].assign(panel_kind='tune'),
                       gm[META_COLUMNS].assign(panel_kind='gallery')], ignore_index=True)
    qx = np.concatenate([x[selected], gx])
    inside = in_domain(query, polygon)
    started = time.monotonic(); results = {}
    reference = load_reference(args, 16384)
    numeric = float64_check(qx, reference)
    for n in [4096,8192,16384]:
        results[str(n)] = score_profiles(qx, query, load_reference(args,n), taus, block=args.block,device=args.device)
    ref8192 = load_reference(args)
    results['half_2'] = score_profiles(qx, query, Reference(ref8192.raw[4096:], ref8192.meta.iloc[4096:], ref8192.center), taus, block=args.block,device=args.device)
    results['group_included'] = score_profiles(qx, query, ref8192, taus, block=args.block,device=args.device,exclude_group=False)
    results['cross_family'] = score_profiles(qx, query, ref8192, taus, block=args.block,device=args.device,cross_family=True)
    # Held-out cohorts have no shared training groups. Reference queries make
    # exclusion consequential while exact self-identity stays excluded in both.
    gi=np.linspace(0,8191,32,dtype=int)
    gq=ref8192.meta.iloc[gi]
    gexclude=score_profiles(ref8192.raw[gi],gq,ref8192,taus,block=args.block,device=args.device)
    ginclude=score_profiles(ref8192.raw[gi],gq,ref8192,taus,block=args.block,device=args.device,exclude_group=False)
    group_panel=dict(queries=32,capture_ids=gq.capture_id.tolist(),
        query_metadata=json.loads(gq.to_json(orient='records')),
        excluded={k:json_array(v) for k,v in gexclude.items()},
        included={k:json_array(v) for k,v in ginclude.items()},
        comparisons={k:difference(gexclude[k],ginclude[k]) for k in ['affinity','ess','geographic_rms_km']},
        scope='32 deterministic references queried against production reference; self excluded both ways; group inclusion changes comparison population.')
    for scores in results.values():
        for key in ['affinity','ess','mc_se','geographic_rms_km']:
            scores[key][~inside] = np.nan
    panels = {}
    for name, scores in results.items():
        panels[name] = {k: json_array(v) for k,v in scores.items()}
    writez(args.output / 'panel_scores.npz', capture_id=query.capture_id.to_numpy(),
           **{name+'_'+k:v for name,scores in results.items() for k,v in scores.items()})
    gallery_rows = np.flatnonzero(query.panel_kind.eq('gallery'))
    writez(args.output / 'gallery_scores.npz',
           capture_id=query.iloc[gallery_rows].capture_id.to_numpy(np.int64),
           e=query.iloc[gallery_rows].capture_e.to_numpy(np.float64),
           n=query.iloc[gallery_rows].capture_n.to_numpy(np.float64),
           inside_domain=inside[gallery_rows],
           affinity=results['8192']['affinity'][gallery_rows],
           ess=results['8192']['ess'][gallery_rows], se=results['8192']['mc_se'][gallery_rows],
           reference_count=results['8192']['eligible_ref_counts'][gallery_rows],
           geographic_rms=results['8192']['geographic_rms_km'][gallery_rows])
    query.iloc[gallery_rows].to_parquet(args.output / 'gallery_metadata.parquet', index=False)
    parity=None
    if args.device!='cpu':
        cpu=score_profiles(qx[:32],query.iloc[:32],ref8192,taus,block=args.block)
        parity={k:difference(cpu[k],results['8192'][k][:32]) for k in ['affinity','ess','mc_se','geographic_rms_km']}
        # SGEMM roundoff is amplified in tight-tolerance ESS (a ratio of two
        # small sums). Bounds retain physical output units: .005 reference
        # captures is not .005 affinity. Actual errors are always published.
        absolute={'affinity':5e-7,'ess':.005,'mc_se':1e-7,'geographic_rms_km':.001}
        for k in cpu:
            np.testing.assert_allclose(cpu[k],results['8192'][k][:32],rtol=2e-5 if k in absolute else 0,
                                       atol=absolute.get(k,0),equal_nan=True)
    info = dict(schema='visual-tolerance-reference-panel-v1', complete=True,
        identity_hash=sha(args.output/'PLAN.json'), queries=len(query),
        query_metadata=json.loads(query.to_json(orient='records')), in_swiss_domain=inside.tolist(),
        tau=taus.tolist(), radii_m=RADII_M.tolist(), results=panels,
        comparisons={name:{k:difference(results[a][k],results[b][k])
                    for k in ['affinity','ess','geographic_rms_km']}
                    for name,a,b in [('4096_vs_8192','4096','8192'),('8192_vs_16384','8192','16384'),
                                     ('disjoint_halves8192','4096','half_2'),
                                     ('known_group_exclusion','8192','group_included'),
                                     ('source_family_sensitivity','8192','cross_family')]},
        numerical_distance_check=numeric,backend_parity=parity,elapsed_seconds=time.monotonic()-started,
        reference_query_group_sensitivity=group_panel,
        gallery_scores=record(args.output/'gallery_scores.npz'),
        gallery_metadata=record(args.output/'gallery_metadata.parquet'),
        known_group_overlap_captures=int(np.isin(query.group_id.to_numpy(),ref8192.groups).sum()),
        group_sensitivity_scope='Tuning/gallery cohorts were group-separated from training; zero overlap makes this contrast structurally zero, not evidence that dependence is negligible.',
        qualification='Nested references and two disjoint halves describe finite-reference sensitivity, not population or perceptual certification.')
    writej(args.output / 'PANEL.json', info)
    # Separate comparable main-score timing from all diagnostic repeats.
    started = time.monotonic()
    score_profiles(qx[:256], query.iloc[:256], ref8192, taus, block=args.block,device=args.device)
    seconds = time.monotonic()-started
    expected = sum(s['rows'] for s in readj(args.plan)['binding']['shards'])
    writej(args.output / 'RUNTIME.json', dict(query_rows=256, reference_rows=8192,
           seconds=seconds, rows_per_second=256/seconds, projected_national_seconds=seconds*expected/256,
           threads=args.threads, block=args.block,device=args.device,caution='Single short timing; cache and concurrent workloads affect production.'))
    print(json.dumps(dict(event='panel_complete', **readj(args.output/'RUNTIME.json'))), flush=True)
    return info


def verify_checkpoint(target, receipt_path, identity_hash, expected_ids):
    if not receipt_path.exists():
        return None
    rec = readj(receipt_path)
    if rec['identity_hash'] != identity_hash or rec['sha256'] != sha(target):
        raise ValueError('Score checkpoint identity/content changed')
    idsha = hashlib.sha256(np.ascontiguousarray(expected_ids, dtype=np.int64).tobytes()).hexdigest()
    if rec['capture_ids_sha256'] != idsha or rec['rows'] != len(expected_ids):
        raise ValueError('Score checkpoint capture identities changed')
    return rec


def score(args):
    prepare(args)
    if not (args.output/'PANEL.json').exists():
        raise ValueError('Run and inspect the bounded panel before national production')
    identity_hash = sha(args.output/'PLAN.json')
    if readj(args.output/'PANEL.json')['identity_hash'] != identity_hash:
        raise ValueError('Panel generation differs')
    b = readj(args.plan)['binding']; taus = np.array(readj(args.output/'PLAN.json')['tau'])
    statok(b['metadata'], b['metadata_identity'])
    if sha(b['metadata']) != b['metadata_sha256']:
        raise ValueError('Capture metadata hash changed')
    meta = pd.read_parquet(b['metadata'], columns=META_COLUMNS).sort_values('capture_id')
    if meta.capture_id.duplicated().any():
        raise ValueError('Duplicate metadata IDs')
    mids = meta.capture_id.to_numpy(np.int64)
    reference = load_reference(args)
    polygon = shape(readj(args.fit/'swiss_support.geojson')['geometry'])
    directory = args.output/'parts'; directory.mkdir(exist_ok=True)
    for number, shard in enumerate(b['shards']):
        if number < args.start_shard or (args.stop_shard is not None and number >= args.stop_shard):
            continue
        for key in ['mean','shard']:
            statok(shard[key], shard[key+'_identity'])
        if sha(shard['receipt']) != shard['receipt_sha256'] or readj(shard['receipt'])['sha256'] != shard['mean_sha256'] or sha(shard['shard']) != shard['shard_sha256']:
            raise ValueError('Observed profile input binding changed')
        with np.load(shard['shard']) as z:
            ids = z['capture_id'].astype(np.int64)
        x = np.load(shard['mean'], mmap_mode='r')
        if x.shape != (len(ids),AXES) or x.dtype != np.float32 or np.any(np.diff(ids)<=0):
            raise ValueError('Invalid observed shard')
        target = directory/f'{number:03d}.npz'; receipt = target.with_suffix('.json')
        if verify_checkpoint(target, receipt, identity_hash, ids) is not None:
            continue
        positions = np.searchsorted(mids,ids)
        if np.any(positions >= len(mids)) or not np.array_equal(mids[positions],ids):
            raise ValueError('Capture metadata join failed')
        frame = meta.iloc[positions].reset_index(drop=True)
        inside = in_domain(frame,polygon)
        started = time.monotonic()
        if inside.any():
            valid = np.flatnonzero(inside)
            scores = score_profiles(x[valid],frame.iloc[valid],reference,taus,block=args.block,device=args.device)
            result = {k:np.full((len(ids),)+v.shape[1:],np.nan if np.issubdtype(v.dtype,np.floating) else 0,v.dtype)
                      for k,v in scores.items()}
            for k,v in scores.items(): result[k][valid]=v
            check = float64_check(x[valid[:64]],reference,args.seed+number)
        else:
            result = {k:np.full((len(ids),7,3),np.nan,np.float32) for k in ['affinity','ess','mc_se']}
            result.update(eligible_ref_counts=np.zeros((len(ids),3),np.uint32),
                          all_eligible_ref_count=np.zeros(len(ids),np.uint32),
                          geographic_rms_km=np.full((len(ids),7),np.nan,np.float32))
            check = None
        arrays = {k:frame[k].to_numpy() for k in META_COLUMNS if k not in ['capture_e','capture_n']}
        writez(target, **arrays, e=frame.capture_e.to_numpy(np.float64),
               n=frame.capture_n.to_numpy(np.float64), inside_domain=inside,
               affinity=result['affinity'], ess=result['ess'], se=result['mc_se'],
               reference_count=result['eligible_ref_counts'],
               all_reference_count=result['all_eligible_ref_count'],
               geographic_rms=result['geographic_rms_km'])
        rec = dict(identity_hash=identity_hash, shard=number,rows=len(ids),in_domain_captures=int(inside.sum()),
                   capture_ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest(), path=str(target),file=str(target.relative_to(args.output)),sha256=sha(target),
                   bytes=target.stat().st_size,seconds=time.monotonic()-started,numerical_distance_check=check)
        writej(receipt,rec)
        writej(args.output/'STATUS.json',dict(last_completed_shard=number,identity_hash=identity_hash,elapsed_shard_seconds=rec['seconds']))
        print(json.dumps(dict(event='shard_complete',shard=number,rows=len(ids),seconds=rec['seconds'])),flush=True)
    return finalize(args)


def finalize(args):
    identity_hash = sha(args.output/'PLAN.json'); source=readj(args.plan)['binding']
    files=[]
    for number,shard in enumerate(source['shards']):
        target=args.output/'parts'/f'{number:03d}.npz'; receipt=target.with_suffix('.json')
        if not receipt.exists(): continue
        with np.load(shard['shard']) as z: ids=z['capture_id'].astype(np.int64)
        files.append(verify_checkpoint(target,receipt,identity_hash,ids))
    expected=sum(s['rows'] for s in source['shards']); total=sum(f['rows'] for f in files)
    identity=readj(args.output/'PLAN.json')
    result=dict(schema='visual-tolerance-recurrence-national-v1',complete=len(files)==len(source['shards']) and total==expected,
                identity_hash=identity_hash,model=MODEL,axes=AXES,captures=total,expected_captures=expected,
                inside_domain_count=sum(f['in_domain_captures'] for f in files),files=files,
                reference_captures=8192,profile_coordinates='Full raw unwhitened observed coordinates',
                curves=dict(tau_half_similarity=identity['tau'],default_tau_index=4,
                            geographic_radii_km=(RADII_M/1000).tolist(),default_radius_index=1),
                reference=readj(args.output/'PREPARED.json'),calibration=identity['anchor'],
                panel=record(args.output/'PANEL.json') if (args.output/'PANEL.json').exists() else None,
                score='Mean Gaussian visual affinity among eligible sampled captures beyond each radius',
                uncertainty='Ordinary MC SE and affinity ESS are descriptive; reference capture dependence remains.',
                no_geographic_averaging=True,missing_out_of_domain=True)
    writej(args.output/'NATIONAL.json',result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['prepare','panel','score','finalize'])
    p.add_argument('--fit',type=Path,default=FIT);p.add_argument('--plan',type=Path,default=PLAN)
    p.add_argument('--anchor',type=Path,default=ANCHOR);p.add_argument('--output',type=Path,default=OUT)
    p.add_argument('--registration',type=Path,default=REGISTRATION)
    p.add_argument('--threads',type=int,default=12);p.add_argument('--block',type=int,choices=[256,512],default=256)
    p.add_argument('--device',choices=['cpu','cuda:0','cuda:1'],default='cpu')
    p.add_argument('--seed',type=int,default=20261013);p.add_argument('--start-shard',type=int,default=0)
    p.add_argument('--stop-shard',type=int)
    args=p.parse_args()
    if args.threads<1: p.error('--threads must be positive')
    with threadpool_limits(limits=args.threads):
        globals()[args.phase](args)


if __name__=='__main__': main()
