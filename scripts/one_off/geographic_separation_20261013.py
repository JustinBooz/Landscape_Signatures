#!/usr/bin/env python3
"""Frozen posterior geographic separation, with exact Swiss conditioning.

Each six-dimensional randomized Sobol point supplies two independent mixture
draws. Both must lie in the official Swiss polygon. Conditional mean separation
and P(separation > r) summarize the entire fitted mixture, not its winning mode.
The model, input representation and geographic domain are not refitted.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from scipy.special import ndtri
import shapely
import torch
from threadpoolctl import threadpool_limits

from plonk_localizability_national_20261013 import (
    AXES, CENTER, SCALE, MODEL, DEFAULT_FIT, DEFAULT_PLAN, atomic_json,
    hash64, load_model, sha, statok, take,
)
from plonk_localizability_density_20261012 import scale_covariance

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = Path('/media/jubooz/DISK_4/geographic_separation_20261013')
RADII = (1., 5., 20., 50., 100.)


@lru_cache(maxsize=96)
def _sobol_base(count, replicate, seed):
    if count < 1 or count & (count - 1):
        raise ValueError('Sobol count must be a positive power of two')
    engine = torch.quasirandom.SobolEngine(6, scramble=True,
        seed=(int(seed) + 104729 * int(replicate)) % (2**31 - 1))
    return (engine.draw_base2(int(math.log2(count)), dtype=torch.float64).numpy() * 2**30).astype(np.uint32)


def sobol_uniforms(ids, count, replicate, seed):
    """One joint 6D net per scramble, deterministically shifted per capture ID."""
    ids = np.asarray(ids, np.uint64)
    shifts = np.stack([hash64(ids ^ np.uint64((int(seed) + int(replicate) * 99991 + d * 413158511) % 2**64))
                       for d in range(6)], -1).astype(np.uint32) & np.uint32(2**30 - 1)
    net = np.bitwise_xor(_sobol_base(count, replicate, seed)[None], shifts[:, None])
    return (net.astype(np.float64) + .5) / 2**30


def _sample(cumulative, means, lower, u):
    components = np.stack([np.searchsorted(cumulative[i], u[i, :, 0], side='left')
                           for i in range(len(cumulative))])
    components = np.minimum(components, cumulative.shape[1] - 1)
    rows = np.arange(len(cumulative))[:, None]
    z = ndtri(u[..., 1:])
    L = lower[rows, components]
    xy = means[rows, components].copy()
    xy[..., 0] += L[..., 0, 0] * z[..., 0]
    xy[..., 1] += L[..., 1, 0] * z[..., 0] + L[..., 1, 1] * z[..., 1]
    return xy


@torch.no_grad()
def integrate(params, ids, polygon, *, count=64, replicates=4, seed=20261013,
              center=CENTER, scale=SCALE):
    """Return conditional separation curves and randomized-QMC numerical SE.

All ratio estimators pool numerator and denominator across independent
scrambles. Their SE uses replicated ratio influence, including denominator
variation. This is integration error only, not predictive or semantic error.
"""
    if replicates < 2 or params.logits.device.type != 'cpu':
        raise ValueError('At least two independent scrambles and CPU parameters required')
    if not polygon.is_valid or polygon.is_empty or polygon.area <= 0:
        raise ValueError('Invalid domain polygon')
    B = len(ids)
    if params.logits.shape[0] != B:
        raise ValueError('Parameter/ID length mismatch')
    arrays = [p.detach().double().numpy() for p in (params.logits, params.means, params.scale_tril)]
    if not all(np.isfinite(a).all() for a in arrays):
        raise ValueError('Nonfinite posterior parameters')
    logits, means, lower = arrays
    weights = np.exp(logits - logits.max(1, keepdims=True))
    weights /= weights.sum(1, keepdims=True)
    cumulative = np.cumsum(weights, axis=1)
    cumulative[:, -1] = 1.
    zr = np.empty((replicates, B))
    ur = np.empty((replicates, B, len(RADII) + 1))
    accepts = np.empty((replicates, B), np.int32)
    marginals = np.empty((replicates, B, 2))
    shapely.prepare(polygon)
    for r in range(replicates):
        u = sobol_uniforms(ids, count, r, seed)
        left = _sample(cumulative, means, lower, u[..., :3]) * scale + np.asarray(center)
        right = _sample(cumulative, means, lower, u[..., 3:]) * scale + np.asarray(center)
        il = shapely.intersects_xy(polygon, left[..., 0], left[..., 1])
        ir = shapely.intersects_xy(polygon, right[..., 0], right[..., 1])
        inside = il & ir
        d = np.hypot(left[..., 0] - right[..., 0], left[..., 1] - right[..., 1]) / 1000.
        zr[r] = inside.mean(1)
        accepts[r] = inside.sum(1)
        marginals[r, :, 0] = il.mean(1)
        marginals[r, :, 1] = ir.mean(1)
        for j, radius in enumerate(RADII):
            ur[r, :, j] = (inside & (d > radius)).mean(1)
        ur[r, :, -1] = np.where(inside, d, 0.).mean(1)
    z, u = zr.mean(0), ur.mean(0)
    values = np.divide(u, z[:, None], out=np.full_like(u, np.nan), where=z[:, None] > 0)
    influence = np.divide(ur - values[None] * zr[..., None], z[None, :, None],
                          out=np.full_like(ur, np.nan), where=z[None, :, None] > 0)
    se = influence.std(0, ddof=1) / math.sqrt(replicates)
    result = {}
    for j, radius in enumerate(RADII):
        result[f'p_gt_{radius:g}_km'] = values[:, j]
        result[f'p_gt_{radius:g}_km_se'] = se[:, j]
    result.update(mean_pair_distance_km=values[:, -1], mean_pair_distance_se_km=se[:, -1],
                  pair_inside_probability=z, pair_inside_probability_se=zr.std(0, ddof=1) / math.sqrt(replicates),
                  left_inside_probability=marginals[..., 0].mean(0), right_inside_probability=marginals[..., 1].mean(0),
                  accepted_pairs=accepts.sum(0), integration_pairs=np.full(B, count * replicates, np.int32),
                  status=np.where(z > 0, 'ok', 'no_inside_pair').astype('<U40'))
    return result


def stats(value):
    x = np.asarray(value, np.float64)
    good = x[np.isfinite(x)]
    if not len(good):
        return {'finite': 0}
    return dict(finite=len(good), mean=float(good.mean()), median=float(np.median(good)),
                p95=float(np.quantile(good, .95)), max=float(good.max()))


def scored(params, ids, polygon, args):
    result = integrate(params, ids, polygon, count=args.count, replicates=args.replicates, seed=args.seed)
    se = np.stack([result[f'p_gt_{r:g}_km_se'] for r in RADII], 1)
    endpoints = []
    for radius in RADII:
        key = f'p_gt_{radius:g}_km'
        endpoint = (result[key] == 0) | (result[key] == 1)
        result[key + '_endpoint_unresolved'] = endpoint
        endpoints.append(endpoint)
    any_endpoint = np.stack(endpoints, 1).any(1)
    result['endpoint_unresolved_any'] = any_endpoint
    n = result['accepted_pairs']
    result['probability_resolution'] = np.divide(1., n, out=np.full(len(ids), np.nan), where=n > 0)
    finite = np.isfinite(result['mean_pair_distance_km']) & np.isfinite(se).all(1)
    precision = finite & (n >= 64) & (se.max(1) <= .02) & (result['mean_pair_distance_se_km'] <= 2.) & ~any_endpoint
    status = np.full(len(ids), 'ok', dtype='<U40')
    status[~precision] = 'numerical_precision_not_met'
    status[any_endpoint] = 'numerical_endpoint_unresolved'
    status[(n > 0) & (n < 64)] = 'numerical_low_inside_pairs'
    status[~finite] = 'no_inside_pair'
    result['status'] = status
    result['precision_target_met'] = precision
    return result


def _binding(args, fit_identity):
    plan = json.loads(args.plan.read_text())
    binding = plan['binding']
    if binding['model'] != MODEL or binding['axes'] != AXES or binding['mode'] != 'observed':
        raise ValueError('Wrong frozen observed representation')
    computed = hashlib.sha256(json.dumps(binding, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    if computed != plan['binding_sha256']:
        raise ValueError('Observed input binding hash mismatch')
    identity = dict(schema='geographic-separation-plan-v1', model=MODEL, axes=AXES, checkpoint=fit_identity,
        observed_plan_sha256=sha(args.plan), source_binding_sha256=plan['binding_sha256'],
        producer_sha256=sha(__file__), prior_producer_sha256=sha(Path(__file__).with_name('plonk_localizability_national_20261013.py')),
        density_code_sha256=sha(Path(__file__).with_name('plonk_localizability_density_20261012.py')),
        registration_sha256=sha(ROOT / 'v2/geographic_separation_registration_20261013.md'),
        radii_km=RADII, settings=dict(count_per_scramble=args.count, replicates=args.replicates, seed=args.seed),
        part_rows=args.part_rows, coordinate_center=CENTER.tolist(), coordinate_scale=SCALE,
        expected_captures=sum(s['rows'] for s in binding['shards']),
        estimand='P(||L-Lprime||>r | L and Lprime inside Switzerland, full observed profile), plus conditional mean distance.',
        conditioning='Both independent full-mixture draws must intersect the official Swiss polygon.',
        numerical_uncertainty='Four independently scrambled 6D Sobol nets; per-ID shifts; pooled conditional ratio and replicated ratio-influence SE.',
        precision_diagnostic=dict(minimum_accepted_pairs=64, maximum_probability_se=.02, maximum_mean_distance_se_km=2.,
            boundary_values='Any estimated probability exactly0 or1 is flagged as endpoint-unresolved, never treated as exact certainty.',
            role='Numerical diagnostic only; all finite in-domain estimates remain available, regardless of this flag.'),
        interpretation='Geographic separation of plausible locations, not human-validated visual sameness or historical homogenization.')
    identity = json.loads(json.dumps(identity))
    if identity['expected_captures'] != 9570939:
        raise ValueError('Frozen population count differs from registration')
    return binding, identity


def prepare(args):
    _, _, _, fit_identity = load_model(args.fit)
    binding, identity = _binding(args, fit_identity)
    statok(binding['metadata'], binding['metadata_identity'])
    if sha(binding['metadata']) != binding['metadata_sha256']:
        raise ValueError('Metadata content hash changed')
    args.output.mkdir(parents=True, exist_ok=True)
    for subdir in ('parts', 'workers'):
        (args.output / subdir).mkdir(exist_ok=True)
    path = args.output / 'PLAN.json'
    if path.exists() and json.loads(path.read_text()) != identity:
        raise ValueError('Output generation identity differs; existing outputs preserved')
    if not path.exists():
        atomic_json(path, identity)
    return binding, identity


def run_worker(args):
    model, temperature, polygon, fit_identity = load_model(args.fit)
    binding, identity = _binding(args, fit_identity)
    if json.loads((args.output / 'PLAN.json').read_text()) != identity:
        raise ValueError('Worker disagrees with frozen run identity')
    identity_hash = sha(args.output / 'PLAN.json')
    statok(binding['metadata'], binding['metadata_identity'])
    cols = ['capture_id', 'capture_e', 'capture_n', 'capture_track', 'group_id', 'independent_support_eligible', 'source_code']
    meta = pd.read_parquet(binding['metadata'], columns=cols).sort_values('capture_id')
    mid = meta.capture_id.to_numpy(np.int64)
    if meta.capture_id.duplicated().any():
        raise ValueError('Duplicate source metadata capture IDs')
    progress_rows, start = 0, time.monotonic()
    for s, shard in enumerate(binding['shards']):
        if s % args.worker_count != args.worker_index:
            continue
        for key in ('shard', 'mean'):
            statok(shard[key], shard[key + '_identity'])
        cached = json.loads(Path(shard['receipt']).read_text())
        if sha(shard['receipt']) != shard['receipt_sha256'] or cached['sha256'] != shard['mean_sha256']:
            raise ValueError('Observed score cache receipt changed')
        if sha(shard['shard']) != shard['shard_sha256']:
            raise ValueError('Source capture-ID shard changed')
        with np.load(shard['shard']) as source:
            ids = source['capture_id'].astype(np.int64)
        x = np.load(shard['mean'], mmap_mode='r')
        if x.shape != (len(ids), AXES) or x.dtype != np.float32 or np.any(np.diff(ids) <= 0):
            raise ValueError('Source score dimensions/dtype/ID order changed')
        positions = np.searchsorted(mid, ids)
        if np.any(positions >= len(mid)) or not np.array_equal(mid[positions], ids):
            raise ValueError('Missing exact capture metadata')
        for a in range(0, len(ids), args.part_rows):
            b = min(a + args.part_rows, len(ids))
            prefix = args.output / 'parts' / f'{s:03d}_{a:06d}'
            target, receipt_path = prefix.with_suffix('.parquet'), prefix.with_suffix('.json')
            if receipt_path.exists():
                old = json.loads(receipt_path.read_text())
                if old['identity_hash'] != identity_hash or sha(target) != old['sha256']:
                    raise ValueError('Existing output checkpoint differs; it has been preserved')
                progress_rows += old['rows']
                continue
            if target.exists():
                target.rename(target.with_suffix(f'.unreceipted.{time.time_ns()}.parquet'))
            frame = meta.iloc[positions[a:b]].copy().reset_index(drop=True)
            pieces = []
            for c in range(a, b, args.batch_size):
                d = min(c + args.batch_size, b)
                raw = np.array(x[c:d], copy=True)
                if not np.isfinite(raw).all():
                    raise ValueError('Nonfinite observed coordinates; no imputation')
                with torch.no_grad():
                    params = scale_covariance(model(torch.from_numpy(raw)), temperature)
                    values = scored(params, ids[c:d], polygon, args)
                pieces.append(pd.DataFrame(values))
            frame = pd.concat([frame, pd.concat(pieces, ignore_index=True)], axis=1)
            frame['numerical_status'] = frame.status
            inside = shapely.intersects_xy(polygon, frame.capture_e.to_numpy(), frame.capture_n.to_numpy())
            frame['truth_inside_swiss_domain'] = inside
            frame.loc[~inside, 'status'] = 'truth_outside_swiss_domain'
            finite = np.isfinite(frame.mean_pair_distance_km) & (frame.accepted_pairs > 0)
            frame['finite_in_domain_estimate'] = inside & finite
            frame['precision_target_met'] &= inside
            tmp = target.with_suffix('.parquet.tmp')
            frame.to_parquet(tmp, index=False, compression='zstd')
            os.replace(tmp, target)
            rec = dict(identity_hash=identity_hash, shard=s, start=a, end=b, rows=b-a,
                file=str(target.relative_to(args.output)), sha256=sha(target),
                capture_ids_sha256=hashlib.sha256(ids[a:b].tobytes()).hexdigest(),
                statuses={str(k): int(v) for k, v in frame.status.value_counts().items()},
                numerical_statuses={str(k): int(v) for k, v in frame.numerical_status.value_counts().items()},
                in_domain_captures=int(inside.sum()), scored_captures=int(frame.finite_in_domain_estimate.sum()),
                precision_target_met_captures=int(frame.precision_target_met.sum()),
                endpoint_unresolved_in_domain_captures=int((inside & frame.endpoint_unresolved_any).sum()))
            atomic_json(receipt_path, rec)
            progress_rows += b - a
            progress = dict(worker=args.worker_index, rows=progress_rows, shard=s, part_start=a,
                            elapsed_s=time.monotonic() - start, identity_hash=identity_hash, complete=False)
            atomic_json(args.output / 'workers' / f'{args.worker_index:02d}.json', progress)
        print(json.dumps(dict(worker=args.worker_index, finished_shard=s, rows=progress_rows,
                              elapsed_s=round(time.monotonic() - start, 1))), flush=True)
    atomic_json(args.output / 'workers' / f'{args.worker_index:02d}.json',
                dict(worker=args.worker_index, rows=progress_rows, elapsed_s=time.monotonic() - start,
                     identity_hash=identity_hash, complete=True))


def finalize(args):
    plan = json.loads((args.output / 'PLAN.json').read_text())
    if plan['producer_sha256'] != sha(__file__):
        raise ValueError('Producer changed after production started')
    source = json.loads(args.plan.read_text())['binding']
    identity_hash = sha(args.output / 'PLAN.json')
    records = []
    for s, shard in enumerate(source['shards']):
        with np.load(shard['shard']) as z:
            expected = z['capture_id'].astype(np.int64)
        seen = []
        for a in range(0, len(expected), plan['part_rows']):
            prefix = args.output / 'parts' / f'{s:03d}_{a:06d}'
            rec = json.loads(prefix.with_suffix('.json').read_text())
            path = args.output / rec['file']
            if rec['identity_hash'] != identity_hash or sha(path) != rec['sha256']:
                raise ValueError('Production receipt/hash changed')
            actual = pd.read_parquet(path, columns=['capture_id']).capture_id.to_numpy(np.int64)
            wanted = expected[a:min(a + plan['part_rows'], len(expected))]
            if not np.array_equal(actual, wanted) or len(actual) != rec['rows']:
                raise ValueError('Production IDs do not exactly match frozen source')
            if hashlib.sha256(actual.tobytes()).hexdigest() != rec['capture_ids_sha256']:
                raise ValueError('Production ID receipt changed')
            seen.append(actual)
            records.append(rec)
        if not np.array_equal(np.concatenate(seen), expected):
            raise ValueError('Source shard coverage is incomplete')
    counts, numerical = {}, {}
    for rec in records:
        for target, key in ((counts, 'statuses'), (numerical, 'numerical_statuses')):
            for k, v in rec[key].items():
                target[k] = target.get(k, 0) + v
    total = sum(r['rows'] for r in records)
    if total != plan['expected_captures']:
        raise ValueError('National population incomplete')
    result = dict(schema='geographic-separation-national-v1', complete=True, model=MODEL, axes=AXES,
        captures=total, expected_captures=plan['expected_captures'],
        domain_area_km2=plan['checkpoint']['support_area_km2'], checkpoint=plan['checkpoint'],
        radii_km=RADII, settings=plan['settings'], identity_hash=identity_hash,
        in_domain_captures=sum(r['in_domain_captures'] for r in records),
        scored_captures=sum(r['scored_captures'] for r in records),
        precision_target_met_captures=sum(r['precision_target_met_captures'] for r in records),
        status_counts=counts, numerical_status_counts=numerical,
        files=[dict(file=r['file'], sha256=r['sha256'], rows=r['rows']) for r in records],
        validation=dict(every_capture_id_exact=True, every_output_hash_verified=True,
            source_shards=len(source['shards']), parts=len(records),
            producer_sha256=sha(__file__), precision_diagnostic=plan['precision_diagnostic'],
            uncertainty='Randomized integration error only; model and semantic uncertainty are separate.',
            endpoint_warning='No observed tail crossing or every sampled pair crossing at finite resolution does not prove probability exactly0 or1.',
            numerical_benchmark_sha256=sha(args.output / 'BENCHMARK.json') if (args.output / 'BENCHMARK.json').exists() else None),
        definitions=dict(mean_pair_distance_km='Expected separation of two independent plausible locations, both conditioned inside Switzerland.',
                         curve='P(pair separation greater than radius); raw probability, not a display percentile.',
                         scope='Model-based geographic separation; not proof of human-perceived equivalence or historical homogenization.'))
    atomic_json(args.output / 'NATIONAL.json', result)
    print(json.dumps(dict(complete=True, captures=total, scored=result['scored_captures'], statuses=counts)), flush=True)


def run(args):
    if args.worker_index >= 0:
        run_worker(args)
        return
    prepare(args)
    if args.workers == 1:
        args.worker_index, args.worker_count = 0, 1
        run_worker(args)
    else:
        jobs = []
        for index in range(args.workers):
            command = [sys.executable, str(Path(__file__).resolve()), 'run', '--fit', str(args.fit),
                '--plan', str(args.plan), '--output', str(args.output), '--count', str(args.count),
                '--replicates', str(args.replicates), '--seed', str(args.seed), '--part-rows', str(args.part_rows),
                '--batch-size', str(args.batch_size), '--threads', str(max(1, args.threads // args.workers)),
                '--worker-index', str(index), '--worker-count', str(args.workers)]
            jobs.append(subprocess.Popen(command))
        failures = [job.wait() for job in jobs]
        if any(failures):
            raise RuntimeError(f'Worker failures {failures}; completed parts preserved and resumable')
    finalize(args)


def benchmark(args):
    model, temperature, polygon, identity = load_model(args.fit)
    gallery = pd.read_parquet(args.fit / 'gallery.parquet')
    gx = np.load(args.fit / 'gallery.npy')
    gm = shapely.intersects_xy(polygon, gallery.capture_e.to_numpy(), gallery.capture_n.to_numpy())
    gallery = gallery.loc[gm].copy()
    xg = gx[gallery.score_row.to_numpy()]
    meta = pd.read_parquet(args.fit / 'confirmation.parquet')
    ok = shapely.intersects_xy(polygon, meta.capture_e.to_numpy(), meta.capture_n.to_numpy())
    sel = np.flatnonzero(ok & ~meta.capture_id.isin(gallery.capture_id).to_numpy())
    sel = sel[np.argsort(hash64(meta.capture_id.to_numpy()[sel]))[:max(0, args.panel_rows - len(gallery))]]
    x = np.concatenate([xg, np.asarray(np.load(args.fit / 'confirmation.npy', mmap_mode='r')[meta.iloc[sel].score_row.to_numpy()])])
    ids = np.concatenate([gallery.capture_id.to_numpy(), meta.iloc[sel].capture_id.to_numpy()])
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / 'pilot_profiles.npz', profiles=x, capture_id=ids)
    with torch.no_grad():
        start = time.monotonic()
        params = scale_covariance(model(torch.from_numpy(x)), temperature)
        inference_s = time.monotonic() - start
    print(f'Frozen model inference: {len(ids)} rows, {inference_s:.3f}s', flush=True)
    # Independent higher-budget numerical reference, never new target fitting.
    start = time.monotonic()
    ref = integrate(params, ids, polygon, count=args.reference_count, replicates=8, seed=args.seed + 1000000007)
    reference_s = time.monotonic() - start
    np.savez_compressed(args.output / 'pilot_reference.npz', capture_id=ids, **ref)
    comparisons = []
    for count in (16, 32, 64, 128, 256):
        start = time.monotonic()
        got = integrate(params, ids, polygon, count=count, replicates=args.replicates, seed=args.seed)
        elapsed = time.monotonic() - start
        np.savez_compressed(args.output / f'pilot_{count}.npz', capture_id=ids, **got)
        comp = dict(count_per_scramble=count, replicates=args.replicates,
                    integration_s=elapsed, queries_per_second=len(ids) / (elapsed + inference_s),
                    projected_national_seconds=9570939 * (elapsed + inference_s) / len(ids),
                    no_inside_pairs=int((got['accepted_pairs'] == 0).sum()),
                    accepted_pairs=stats(got['accepted_pairs']))
        for key in [f'p_gt_{r:g}_km' for r in RADII] + ['mean_pair_distance_km']:
            sekey = key + '_se' if key.startswith('p_') else 'mean_pair_distance_se_km'
            delta = got[key] - ref[key]
            comp[key] = dict(absolute_error=stats(np.abs(delta)), signed_error=stats(delta), numerical_se=stats(got[sekey]))
        comparisons.append(comp)
        print(json.dumps(comp), flush=True)
    atomic_json(args.output / 'BENCHMARK.json', dict(schema='geographic-separation-numerical-pilot-v1',
        model=identity, producer_sha256=sha(__file__), rows=len(ids), original_gallery_rows=len(gallery),
        selector='All 23 original Swiss gallery captures, then lowest capture-ID hash among in-domain confirmation captures.',
        inference_seconds=inference_s, reference_seconds=reference_s,
        reference=dict(count_per_scramble=args.reference_count, replicates=8, independent_seed=args.seed + 1000000007),
        numerical_budget_comparisons=comparisons, profiles_sha256=sha(args.output / 'pilot_profiles.npz'),
        note='Pilot accuracy/runtime evidence only. No national launch or model change.'))


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=('benchmark', 'run', 'finalize'))
    p.add_argument('--fit', type=Path, default=DEFAULT_FIT)
    p.add_argument('--plan', type=Path, default=DEFAULT_PLAN)
    p.add_argument('--output', type=Path, default=DEFAULT_OUT)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--panel-rows', type=int, default=256)
    p.add_argument('--count', type=int, default=256)
    p.add_argument('--replicates', type=int, default=4)
    p.add_argument('--reference-count', type=int, default=1024)
    p.add_argument('--seed', type=int, default=20261013)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--worker-index', type=int, default=-1)
    p.add_argument('--worker-count', type=int, default=1)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--part-rows', type=int, default=8192)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        if args.phase == 'benchmark':
            benchmark(args)
        elif args.phase == 'run':
            run(args)
        else:
            finalize(args)


if __name__ == '__main__':
    cli()
