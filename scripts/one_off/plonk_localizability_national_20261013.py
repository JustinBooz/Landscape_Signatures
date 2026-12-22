#!/usr/bin/env python3
"""Checkpointed full-capture inference for a frozen conditional Swiss density.

The predictor consumes every observed coordinate; geographic truth is only output
metadata. Scrambled Sobol integration estimates entropy of the *entire mixture*
conditioned on Switzerland. No winning component, geographic cell, truncated
latent, nearest-neighbour distance, or fixed spatial radius defines this score.

Four independent scrambles provide a numerical standard error. A numerical
pilot chooses a dyadic integration budget, then an independent measurement
stream evaluates that budget. Failed precision is explicit, never imputed.
The integration settings are accuracy/runtime settings, not landscape classes.
The optional reference command compares a fixed deterministic sample against a
larger independent budget; it does not refit or select the geographic model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import subprocess

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import shape
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from bidirectional_model.model import MDNParams
from scripts.one_off.plonk_localizability_density_20261012 import ConditionalDensity, log_prob, scale_covariance

CENTER = np.array([2660000., 1190000.])
SCALE = 100000.
AXES = 2112
MODEL = '9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'
DEFAULT_FIT = Path('/media/jubooz/DISK_4/plonk_localizability_20261012')
DEFAULT_PLAN = Path('/media/jubooz/DISK_4/multilevel_axis_display_50m_20261011/observed/PLAN.json')
DEFAULT_OUT = Path('/media/jubooz/DISK_4/plonk_localizability_national_20261013')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def state_sha(model):
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous().numpy()
        h.update(name.encode()); h.update(str(value.dtype).encode())
        h.update(str(value.shape).encode()); h.update(value.tobytes())
    return h.hexdigest()


def take(params, indices):
    return MDNParams(params.logits[indices], params.means[indices], params.scale_tril[indices])


def hash64(values):
    values = np.asarray(values, dtype=np.uint64).copy()
    with np.errstate(over='ignore'):
        values += np.uint64(0x9e3779b97f4a7c15)
        values = (values ^ (values >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)
        values = (values ^ (values >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)
    return values ^ (values >> np.uint64(31))


def sobol_uniforms(ids, count, replicate, seed):
    """Independent digital shifts per capture and scramble; stable across chunks."""
    if count < 1 or count & (count - 1):
        raise ValueError('Sobol integration count must be a power of two')
    engine = torch.quasirandom.SobolEngine(3, scramble=True, seed=(seed + 104729 * replicate) % (2**31 - 1))
    # Use the native 30-bit Sobol net and an independently hashed digital shift.
    base = (engine.draw_base2(int(math.log2(count)), dtype=torch.float64).numpy() * 2**30).astype(np.uint32)
    ids = np.asarray(ids, dtype=np.uint64)
    shifts = np.stack([hash64(ids ^ np.uint64((seed + replicate * 99991 + d * 413158511) % 2**64))
                       for d in range(3)], axis=-1).astype(np.uint32) & np.uint32(2**30 - 1)
    shifted = np.bitwise_xor(base[None], shifts[:, None])
    return torch.from_numpy((shifted.astype(np.float64) + .5) / 2**30)


@torch.no_grad()
def integrate(params, ids, polygon, *, count=32, replicates=4, seed=20261013,
              center=CENTER, scale=SCALE):
    """Return entropy in bits per km² and randomized-QMC numerical error.

    The ratio uses pooled numerator/denominator across independent scrambles.
    Error uses the joint delta-method influence of both integrals; estimating
    Z and treating it as exact would understate uncertainty. The finite-budget
    ratio has residual numerical bias, checked by the reference comparison.
    """
    if replicates < 2:
        raise ValueError('At least two independent scrambles are required')
    if not polygon.is_valid or polygon.is_empty or polygon.area <= 0:
        raise ValueError('A valid, nonempty metric-domain polygon is required')
    if params.logits.device.type != 'cpu':
        raise ValueError('This scorer is the bounded CPU implementation')
    B, K = params.logits.shape
    if len(ids) != B:
        raise ValueError('Capture IDs and parameter rows differ')
    if not all(torch.isfinite(x).all() for x in [params.logits, params.means, params.scale_tril]):
        raise ValueError('Nonfinite model output')
    weights = torch.softmax(params.logits.double(), -1)
    cumulative = torch.cumsum(weights, -1).contiguous()
    cumulative[:, -1] = 1.
    rows = torch.arange(B)[:, None]
    sums_z, sums_u, accepts = [], [], []
    log_jacobian_km2 = math.log(float(scale)**2 / 1e6)
    shapely.prepare(polygon)
    for r in range(replicates):
        u = sobol_uniforms(ids, count, r, seed)
        components = torch.searchsorted(cumulative, u[..., 0].contiguous()).clamp_max(K - 1)
        normal = (math.sqrt(2.) * torch.erfinv(2. * u[..., 1:] - 1.)).to(params.means.dtype)
        means = params.means[rows, components]
        lower = params.scale_tril[rows, components]
        points = means + torch.einsum('bsij,bsj->bsi', lower, normal)
        xy = points.double().numpy() * scale + np.asarray(center)
        mask = shapely.intersects_xy(polygon, xy[..., 0], xy[..., 1])
        density = log_prob(params, points).double().numpy() - log_jacobian_km2
        if not np.isfinite(density).all():
            raise ValueError('Nonfinite sampled density')
        sums_z.append(mask.mean(axis=1))
        sums_u.append(np.where(mask, density, 0.).mean(axis=1))
        accepts.append(mask.sum(axis=1))
    zr, ur = np.stack(sums_z), np.stack(sums_u)
    z, u = zr.mean(0), ur.mean(0)
    valid = z > 0
    entropy = np.full(B, np.nan)
    entropy_se = np.full(B, np.nan)
    entropy[valid] = np.log(z[valid]) - u[valid] / z[valid]
    influence = np.full_like(zr, np.nan)
    influence[:, valid] = ((1. + u[valid] / z[valid]) * (zr[:, valid] - z[valid])
                          - (ur[:, valid] - u[valid])) / z[valid]
    entropy_se[valid] = influence[:, valid].std(0, ddof=1) / math.sqrt(replicates)
    area_km2 = float(polygon.area / 1e6)
    effective = np.exp(entropy)
    return dict(entropy_bits=entropy / math.log(2),
                entropy_se_bits=entropy_se / math.log(2),
                effective_area_km2=effective,
                effective_area_fraction=effective / area_km2,
                localizability_bits=-entropy / math.log(2),
                concentration_relative_uniform_bits=np.log2(area_km2) - entropy / math.log(2),
                entropy_se_nats=entropy_se,
                inside_fraction=z,
                inside_fraction_se=zr.std(0, ddof=1) / math.sqrt(replicates),
                accepted_samples=np.stack(accepts).sum(0).astype(np.int32),
                integration_samples=np.full(B, count * replicates, np.int32))


@torch.no_grad()
def score_adaptive(params, ids, polygon, *, base_count=32, max_count=512,
                   replicates=4, target_se_bits=.15, min_accepted=32,
                   pilot_safety_factor=2., seed=20261013):
    """Pilot-selected budget, independent final measurement, no optional stopping."""
    if min(base_count, max_count) < 1 or max_count < base_count or max_count & (max_count - 1):
        raise ValueError('Invalid dyadic integration budgets')
    pilot = integrate(params, ids, polygon, count=base_count, replicates=replicates, seed=seed)
    se = pilot['entropy_se_bits']
    accepted = pilot['accepted_samples']
    factor = np.maximum((se / target_se_bits)**2, min_accepted / np.maximum(accepted, 1)) * pilot_safety_factor
    factor[~np.isfinite(factor)] = max_count / base_count
    counts = np.minimum(max_count, base_count * 2.**np.ceil(np.log2(np.maximum(factor, 1.)))).astype(int)
    output = None
    ids = np.asarray(ids)
    for count in np.unique(counts):
        ix = np.flatnonzero(counts == count)
        measured = integrate(take(params, ix), ids[ix], polygon, count=int(count),
                             replicates=replicates, seed=seed + 1000000007)
        if output is None:
            output = {k: np.empty(len(ids), dtype=v.dtype) for k, v in measured.items()}
        for key, value in measured.items():
            output[key][ix] = value
    finite = np.isfinite(output['entropy_bits'])
    adequate = finite & (output['accepted_samples'] >= min_accepted)
    precision = adequate & (output['entropy_se_bits'] <= target_se_bits)
    status = np.full(len(ids), 'insufficient_inside_support', dtype='<U40')
    status[adequate] = 'numerical_precision_not_met'
    status[precision] = 'ok'
    # A genuine conditional entropy cannot exceed log(domain area). Never hide
    # this integration error by clamping a score to 0 or 1.
    outside_bound = adequate & (output['concentration_relative_uniform_bits'] < 0)
    status[outside_bound] = 'entropy_domain_bound_not_met'
    output['status'] = status
    output['pilot_samples'] = np.full(len(ids), base_count * replicates, np.int32)
    return output


def load_model(fit):
    frozen = json.loads((fit / 'FROZEN_CHOICES.json').read_text())
    plan = json.loads((fit / 'FIT_PLAN.json').read_text())
    chosen = frozen['choices']['conditional']
    checkpoint = fit / 'models' / f"conditional_{chosen['components']}" / 'best.pt'
    ckpt = torch.load(checkpoint, map_location='cpu', weights_only=False)
    state = ckpt['model']
    model = ConditionalDensity(state['training_mean'], state['training_rms'],
        input_dim=AXES, n_components=int(chosen['components']),
        hidden_dims=plan['config']['hidden_dims'], min_scale=plan['config']['min_scale'],
        initial_scale=plan['config']['initial_scale'])
    model.load_state_dict(state)
    model.eval()
    if state_sha(model) != frozen['chosen_model_state_sha256']['conditional']:
        raise ValueError('Frozen model-state hash differs from checkpoint')
    support = json.loads((fit / 'swiss_support.geojson').read_text())
    polygon = shape(support['geometry'])
    if not polygon.is_valid:
        raise ValueError('Invalid national support')
    identity = dict(frozen_sha256=sha(fit / 'FROZEN_CHOICES.json'),
        state_sha256=state_sha(model), checkpoint_sha256=sha(checkpoint),
        checkpoint_file=str(checkpoint), frozen_choices_file=str(fit / 'FROZEN_CHOICES.json'),
        support_sha256=sha(fit / 'swiss_support.geojson'),
        support_area_km2=polygon.area / 1e6, components=chosen['components'],
        temperature=chosen['temperature'], model_input_dim=AXES)
    return model, float(chosen['temperature']), polygon, identity


def statok(path, identity):
    stat = Path(path).stat()
    if stat.st_size != identity['bytes'] or stat.st_mtime_ns != identity['mtime_ns']:
        raise ValueError(f'Input changed: {path}')


def run(args):
    torch.set_num_threads(args.threads)
    model, temperature, polygon, fit_identity = load_model(args.fit)
    plan = json.loads(args.plan.read_text())
    binding = plan['binding']
    if binding['model'] != MODEL or binding['axes'] != AXES or binding['mode'] != 'observed':
        raise ValueError('Wrong frozen observed representation')
    statok(binding['metadata'], binding['metadata_identity'])
    if sha(binding['metadata']) != binding['metadata_sha256']:
        raise ValueError('Metadata hash changed')
    settings = dict(base_count=args.base_count, max_count=args.max_count,
        replicates=args.replicates, target_se_bits=args.target_se_bits,
        min_accepted=args.min_accepted, pilot_safety_factor=args.pilot_safety_factor, seed=args.seed)
    identity = dict(schema='swiss-conditional-density-national-v1', fit=fit_identity,
        observed_plan_sha256=sha(args.plan), source_binding_sha256=plan['binding_sha256'],
        producer_sha256=sha(__file__), density_code_sha256=sha(ROOT / 'scripts/one_off/plonk_localizability_density_20261012.py'),
        settings=settings, part_rows=args.part_rows, coordinate_center=CENTER.tolist(), coordinate_scale=SCALE,
        reference_settings=dict(rows_per_shard=args.reference_rows, count_per_scramble=args.reference_count,
            replicates=args.replicates, selector='Lowest salted capture-ID hash in each source shard'),
        score='H[q(location | observed visual profile, location in Switzerland)]',
        population='Every supported observed capture in the frozen score shards; no fitting or selection.',
        score_units='entropy_bits uses density per km2; localizability_bits=-entropy_bits; concentration_relative_uniform_bits=log2(Swiss area/effective_area_km2)',
        aggregation='Per capture; averaging capture entropies is not entropy of an area-averaged profile.',
        numerical_uncertainty='Independent scrambled quasi-Monte Carlo integrations, pilot budget and independent measurement; finite-budget ratio bias assessed separately by reference.',
        original_tracks='All tracks allowed for frozen inference; no model fitting or validation selection is done here.')
    args.output.mkdir(parents=True, exist_ok=True)
    identity_path = args.output / 'PLAN.json'
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError('Output generation identity differs; use a new directory')
    if not identity_path.exists():
        atomic_json(identity_path, identity)
    identity_hash = sha(identity_path)
    columns = ['capture_id', 'capture_e', 'capture_n', 'capture_track', 'group_id',
               'independent_support_eligible', 'source_code']
    meta = pd.read_parquet(binding['metadata'], columns=columns).sort_values('capture_id')
    if meta.capture_id.duplicated().any():
        raise ValueError('Duplicate metadata capture IDs')
    mid = meta.capture_id.to_numpy(np.int64)
    partsdir = args.output / 'parts'
    partsdir.mkdir(exist_ok=True)
    referencesdir = args.output / 'references'
    referencesdir.mkdir(exist_ok=True)
    completed = []
    starttime = time.monotonic()
    for s, shard in enumerate(binding['shards']):
        if s < args.start_shard or (args.stop_shard is not None and s >= args.stop_shard):
            continue
        if s % args.worker_count != args.worker_index:
            continue
        for key in ['shard', 'mean']:
            statok(shard[key], shard[key + '_identity'])
        receipt = json.loads(Path(shard['receipt']).read_text())
        if sha(shard['receipt']) != shard['receipt_sha256'] or receipt['sha256'] != shard['mean_sha256']:
            raise ValueError('Observed score cache binding changed')
        if sha(shard['shard']) != shard['shard_sha256']:
            raise ValueError('Capture shard IDs changed')
        with np.load(shard['shard']) as data:
            ids = data['capture_id'].astype(np.int64)
        x = np.load(shard['mean'], mmap_mode='r')
        if x.shape != (len(ids), AXES) or x.dtype != np.float32 or np.any(np.diff(ids) <= 0):
            raise ValueError('Observed shard shape/order differs')
        positions = np.searchsorted(mid, ids)
        if np.any(positions >= len(mid)) or not np.array_equal(mid[positions], ids):
            raise ValueError('Unmatched capture metadata')
        for a in range(0, len(ids), args.part_rows):
            b = min(a + args.part_rows, len(ids))
            prefix = partsdir / f'{s:03d}_{a:06d}'
            target, receipt_path = prefix.with_suffix('.parquet'), prefix.with_suffix('.json')
            if receipt_path.exists():
                rec = json.loads(receipt_path.read_text())
                if rec['identity_hash'] != identity_hash or sha(target) != rec['sha256']:
                    raise ValueError('Output checkpoint changed')
                completed.append(rec)
                continue
            if target.exists():
                # A crash after the Parquet rename but before its receipt leaves
                # an untrusted part; recompute exactly this resumable unit.
                target.unlink()
            frame = meta.iloc[positions[a:b]].copy().reset_index(drop=True)
            pieces = []
            for c in range(a, b, args.batch_size):
                d = min(c + args.batch_size, b)
                raw = np.array(x[c:d], copy=True)
                if not np.isfinite(raw).all():
                    raise ValueError('Nonfinite observed profile; no imputation')
                with torch.no_grad():
                    params = scale_covariance(model(torch.from_numpy(raw)), temperature)
                    scored = score_adaptive(params, ids[c:d], polygon, **settings)
                pieces.append(pd.DataFrame(scored))
            values = pd.concat(pieces, ignore_index=True)
            frame = pd.concat([frame, values], axis=1)
            frame['truth_inside_swiss_domain'] = shapely.intersects_xy(polygon,
                frame.capture_e.to_numpy(), frame.capture_n.to_numpy())
            frame['numerical_status'] = frame['status']
            frame.loc[~frame.truth_inside_swiss_domain, 'status'] = 'truth_outside_swiss_domain'
            frame['finite_in_domain_estimate'] = (frame.truth_inside_swiss_domain &
                np.isfinite(frame.entropy_bits) & np.isfinite(frame.effective_area_km2) &
                (frame.effective_area_km2 > 0) & (frame.inside_fraction > 0))
            frame['precision_target_met'] = frame.truth_inside_swiss_domain & frame.numerical_status.eq('ok')
            tmp = target.with_suffix('.parquet.tmp')
            frame.to_parquet(tmp, index=False, compression='zstd')
            os.replace(tmp, target)
            rec = dict(identity_hash=identity_hash, shard=s, start=a, end=b, rows=b-a,
                capture_ids_sha256=hashlib.sha256(ids[a:b].tobytes()).hexdigest(),
                path=str(target), sha256=sha(target),
                statuses={str(k): int(v) for k, v in frame.status.value_counts().items()},
                finite_in_domain_estimates=int(frame.finite_in_domain_estimate.sum()),
                precision_target_met_captures=int(frame.precision_target_met.sum()),
                mean_measurement_samples=float(frame.integration_samples.mean()),
                mean_entropy_se_bits=float(frame.entropy_se_bits.mean()) if frame.entropy_se_bits.notna().any() else None)
            atomic_json(receipt_path, rec)
            completed.append(rec)
            print(json.dumps(dict(shard=s, completed_rows=sum(r['rows'] for r in completed),
                elapsed_s=round(time.monotonic()-starttime, 1), part=rec)), flush=True)
        refpath = referencesdir / f'{s:03d}.json'
        if args.reference_rows and not refpath.exists():
            ii = np.argsort(hash64(ids.astype(np.uint64) ^ np.uint64(args.seed + 8191)))[:args.reference_rows]
            with torch.no_grad():
                params = scale_covariance(model(torch.from_numpy(np.array(x[ii]))), temperature)
                ref = integrate(params, ids[ii], polygon, count=args.reference_count,
                    replicates=args.replicates, seed=args.seed + 2000000033)
            evidence = []
            for j, i in enumerate(ii):
                part_start = (int(i) // args.part_rows) * args.part_rows
                old = pd.read_parquet(partsdir / f'{s:03d}_{part_start:06d}.parquet',
                    filters=[('capture_id', '==', int(ids[i]))]).iloc[0]
                keys = ['entropy_bits', 'entropy_se_bits', 'inside_fraction', 'inside_fraction_se']
                evidence.append(dict(capture_id=int(ids[i]), production_status=str(old['status']),
                    production={k: float(old[k]) if np.isfinite(old[k]) else None for k in keys},
                    reference={k: float(ref[k][j]) if np.isfinite(ref[k][j]) else None for k in keys},
                    reference_samples=int(ref['integration_samples'][j]),
                    reference_accepted=int(ref['accepted_samples'][j])))
            atomic_json(refpath, dict(identity_hash=identity_hash, rows=evidence))
        elif refpath.exists() and json.loads(refpath.read_text())['identity_hash'] != identity_hash:
            raise ValueError('Reference checkpoint belongs to another generation')
    inventory = []
    for path in sorted(partsdir.glob('*.json')):
        record = json.loads(path.read_text())
        if record['identity_hash'] != identity_hash:
            raise ValueError('Foreign output checkpoint')
        inventory.append(record)
    expected = sum(s['rows'] for s in binding['shards'])
    rows = sum(r['rows'] for r in inventory)
    atomic_json(args.output / 'STATUS.json', dict(identity_hash=identity_hash, rows=rows,
        expected_rows=expected, complete=rows == expected, parts=inventory))
    status_counts = {}
    for record in inventory:
        for status, count in record['statuses'].items():
            status_counts[status] = status_counts.get(status, 0) + count
    comparisons = []
    for path in sorted(referencesdir.glob('*.json')):
        reference = json.loads(path.read_text())
        if reference['identity_hash'] != identity_hash:
            raise ValueError('Foreign numerical reference')
        comparisons.extend(reference['rows'])
    errors, accepted_errors, standardized = [], [], []
    for row in comparisons:
        a, b = row['production'], row['reference']
        if a['entropy_bits'] is None or b['entropy_bits'] is None:
            continue
        error = a['entropy_bits'] - b['entropy_bits']
        errors.append(error)
        if row['production_status'] == 'ok':
            accepted_errors.append(error)
        if a['entropy_se_bits'] is not None and b['entropy_se_bits'] is not None:
            joint = math.hypot(a['entropy_se_bits'], b['entropy_se_bits'])
            if joint > 0:
                standardized.append(error / joint)
    def error_summary(values):
        if not values:
            return dict(rows=0)
        v = np.asarray(values)
        return dict(rows=len(v), mean_error_bits=float(v.mean()), rmse_bits=float(np.sqrt(np.mean(v**2))),
            median_absolute_error_bits=float(np.median(np.abs(v))),
            p95_absolute_error_bits=float(np.quantile(np.abs(v), .95)),
            max_absolute_error_bits=float(np.max(np.abs(v))))
    finite_count = sum(r['finite_in_domain_estimates'] for r in inventory)
    validation = dict(status_counts=status_counts, finite_in_domain_estimates=finite_count,
        precision_target_met_captures=status_counts.get('ok', 0),
        numerical_reference_rows=len(comparisons), reference_all=error_summary(errors),
        reference_precision_target_met=error_summary(accepted_errors),
        fraction_within_2_combined_numerical_se=float(np.mean(np.abs(standardized) <= 2)) if standardized else None,
        uncertainty='Numerical integration error only. Predictive calibration and image-free comparison are in the frozen fit report.',
        reference_scope='A deterministic capture-hash sample from every processed shard; no geographic or score-extreme selection.',
        reference_files='references/*.json',
        precision_target_policy='The requested numerical SE is a diagnostic, not image eligibility. All finite in-domain estimates remain available, with precision status and SE.',
        fit_summary=str(args.fit / 'SUMMARY.json'),
        fit_summary_sha256=sha(args.fit / 'SUMMARY.json') if (args.fit / 'SUMMARY.json').exists() else None)
    atomic_json(args.output / 'NATIONAL.json', dict(schema='conditional-geography-national-v1',
        complete=rows == expected, model=MODEL, axes=AXES, domain_area_km2=polygon.area / 1e6,
        captures=rows, expected_captures=expected, scope='all supported recorded captures',
        in_domain_captures=rows-status_counts.get('truth_outside_swiss_domain', 0),
        scored_captures=finite_count, precision_target_met_captures=status_counts.get('ok', 0), status_counts=status_counts,
        files=[dict(file=str(Path(r['path']).relative_to(args.output)), sha256=r['sha256'], rows=r['rows']) for r in inventory],
        checkpoint=fit_identity, validation=validation, identity_hash=identity_hash,
        evaluation_report=str(args.fit / 'index.html'),
        definitions=dict(localizability_bits='Negative conditional differential entropy, density per km².',
            concentration_relative_uniform_bits='log2(Swiss area / effective area); an affine rescaling of localizability.',
            effective_area_km2='exp(conditional differential entropy in nats); larger means less geographically specific.',
            effective_area_fraction='Effective area divided by Swiss domain area; numerical estimates are not clamped.')))


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fit', type=Path, default=DEFAULT_FIT)
    p.add_argument('--plan', type=Path, default=DEFAULT_PLAN)
    p.add_argument('--output', type=Path, default=DEFAULT_OUT)
    p.add_argument('--threads', type=int, default=12)
    p.add_argument('--workers', type=int, default=1,
        help='Independent shard subprocesses; threads is the total shared CPU budget.')
    p.add_argument('--worker-index', type=int, default=0, help=argparse.SUPPRESS)
    p.add_argument('--worker-count', type=int, default=1, help=argparse.SUPPRESS)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--part-rows', type=int, default=4096)
    p.add_argument('--base-count', type=int, default=32)
    p.add_argument('--max-count', type=int, default=512)
    p.add_argument('--replicates', type=int, default=4)
    p.add_argument('--target-se-bits', type=float, default=.15)
    p.add_argument('--min-accepted', type=int, default=32)
    p.add_argument('--pilot-safety-factor', type=float, default=2.)
    p.add_argument('--reference-rows', type=int, default=4)
    p.add_argument('--reference-count', type=int, default=4096)
    p.add_argument('--seed', type=int, default=20261013)
    p.add_argument('--start-shard', type=int, default=0)
    p.add_argument('--stop-shard', type=int)
    return p.parse_args()


def main():
    args = cli()
    if args.workers == 1:
        run(args)
        return
    if args.workers < 1 or args.threads < args.workers:
        raise ValueError('Provide at least one CPU thread per worker')
    args.output.mkdir(parents=True, exist_ok=True)
    # Every worker owns disjoint shards and their parts/reference files. The
    # tiny identical PLAN writes and aggregate snapshots use PID-private atomic
    # replacements. After the workers finish, the parent rechecks receipts to
    # produce the definitive complete manifest without rescoring any rows.
    processes = []
    handles = []
    per_worker_threads = args.threads // args.workers
    shared = vars(args).copy()
    for i in range(args.workers):
        worker = dict(shared, workers=1, threads=per_worker_threads,
                      worker_count=args.workers, worker_index=i)
        command = [sys.executable, str(Path(__file__).resolve())]
        for key, value in worker.items():
            if value is not None:
                command.extend(['--' + key.replace('_', '-'), str(value)])
        log = (args.output / f'worker_{i:02d}.log').open('a', buffering=1)
        handles.append(log)
        env = dict(os.environ, OMP_NUM_THREADS=str(per_worker_threads),
                   OPENBLAS_NUM_THREADS=str(per_worker_threads), MKL_NUM_THREADS=str(per_worker_threads))
        processes.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env))
    codes = [p.wait() for p in processes]
    for handle in handles:
        handle.close()
    if any(codes):
        raise RuntimeError(f'Shard workers failed: {codes}; inspect worker logs and resume')
    args.workers = 1
    args.worker_count = 1
    # Scan no source shards in the parent: aggregate validated worker receipts.
    args.start_shard = 256
    args.stop_shard = 256
    run(args)


if __name__ == '__main__':
    main()
