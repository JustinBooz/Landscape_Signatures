#!/usr/bin/env python3
"""Bounded, reproducible photographic comparisons in all 2,112 native axes.

This availability-selected photograph pool illustrates visual affinity; it does
not supply the statistical reference or scores for the national recurrence map.
Only selected capture rows are read from the existing, receipt-bound mmap cache.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import shape
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
MODEL = '9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'
AXES = 2112
DISK = Path('/media/jubooz/DISK_4')
DEFAULT_PLAN = DISK / 'multilevel_axis_display_50m_20261011/observed/PLAN.json'
DEFAULT_CATALOG = DISK / 'atlas_area_photos_20261012/index.json'
DEFAULT_FIT = DISK / 'plonk_localizability_20261012'
DEFAULT_ANCHOR = DISK / 'distribution_recurrence_20261012/PREPARED.json'
DEFAULT_OUT = DISK / 'visual_recurrence_photo_evidence_20261013'
RADII = (20., 50., 100.)
EXPONENTS = (-2., -1.5, -1., -.5, 0., .5, 1.)
SCOPE = ('The photograph pool was selected by image availability and prior visual-axis '
         'examples. It illustrates measured alternatives, not the national reference '
         'population. Its affinity summaries are not the national map scores. '
         'Full photographs can include excluded patches; no analytical mask is overlaid.')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def readj(path):
    return json.loads(Path(path).read_text())


def writej(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, separators=(',', ':'), allow_nan=False) + '\n')
    os.replace(temp, path)


def record(path):
    path = Path(path)
    return {'file': path.name, 'bytes': path.stat().st_size, 'sha256': sha(path)}


def statok(path, identity):
    s = Path(path).stat()
    if s.st_size != identity['bytes'] or s.st_mtime_ns != identity['mtime_ns']:
        raise ValueError(f'Previously bound input changed: {path}')


def clean_photo(row):
    keys = ('capture_id', 'e', 'n', 'global_index', 'identity_status', 'image_uid',
            'retained_patches', 'source', 'supported_views', 'view_count',
            'thumbnail', 'thumbnail_sha256', 'panorama', 'raw_member_sha256')
    result = {k: row[k] for k in keys if k in row}
    for k in ('thumbnail', 'panorama'):
        if k in result and not result[k]['url'].startswith('/atlas/'):
            raise ValueError('Photograph URL is not an existing public atlas asset')
    return result


def recover(plan, ids):
    """Validate existing bindings without copying/rehashing 80 GB of arrays."""
    b = plan['binding']
    bound_hash = hashlib.sha256(json.dumps(b, sort_keys=True, separators=(',', ':'),
                                          allow_nan=False).encode()).hexdigest()
    if bound_hash != plan['binding_sha256']:
        raise ValueError('Authoritative score-plan binding is inconsistent')
    if b['model'] != MODEL or b['axes'] != AXES or b['mode'] != 'observed':
        raise ValueError('Wrong observed representation')
    statok(b['metadata'], b['metadata_identity'])
    cols = ['capture_id', 'capture_e', 'capture_n', 'group_id', 'source_code',
            'independent_support_eligible']
    meta = pd.read_parquet(b['metadata'], columns=cols,
                           filters=[('capture_id', 'in', ids.tolist())])
    if meta.capture_id.duplicated().any() or set(meta.capture_id) != set(ids):
        raise ValueError('Photo catalog does not map one-to-one to capture metadata')
    meta = meta.set_index('capture_id').loc[ids].reset_index()
    x = np.empty((len(ids), AXES), dtype=np.float32)
    found = np.zeros(len(ids), bool)
    bindings = []
    for n, shard in enumerate(b['shards']):
        statok(shard['shard'], shard['shard_identity'])
        statok(shard['mean'], shard['mean_identity'])
        receipt = readj(shard['receipt'])
        if (sha(shard['receipt']) != shard['receipt_sha256'] or
                receipt['sha256'] != shard['mean_sha256']):
            raise ValueError('Mmap receipt differs from authoritative plan')
        # IDs are small enough to rehash, unlike the large frozen score arrays.
        if sha(shard['shard']) != shard['shard_sha256']:
            raise ValueError('Capture-ID shard differs from authoritative plan')
        with np.load(shard['shard']) as z:
            sid = z['capture_id'].astype(np.int64)
        if np.any(np.diff(sid) <= 0):
            raise ValueError('Capture-ID shard is not strictly ordered')
        p = np.searchsorted(sid, ids)
        ok = (p < len(sid)) & (sid[np.minimum(p, len(sid) - 1)] == ids)
        ix = np.flatnonzero(ok)
        if len(ix):
            if found[ix].any():
                raise ValueError('Capture appears in multiple source shards')
            a = np.load(shard['mean'], mmap_mode='r')
            if a.shape != (len(sid), AXES) or a.dtype != np.float32:
                raise ValueError('Bound score-array shape or dtype differs')
            x[ix] = a[p[ix]]
            found[ix] = True
            bindings.append({'shard_index': n, 'selected_captures': len(ix),
                             'mean_sha256': shard['mean_sha256'],
                             'id_sha256': shard['shard_sha256'],
                             'receipt_sha256': shard['receipt_sha256']})
    if not found.all() or not np.isfinite(x).all():
        raise ValueError('Not every photo has a finite full-coordinate profile')
    return meta, x, bindings


def unique_quantiles(logw, count=6):
    """Midpoint mass quantiles; resolve collisions by nearest unused interval.

    Ordering is visual distance then capture ID before calling this function.
    A dominant match can span several target quantiles. Keep it once, then use
    the unused interval nearest the remaining target; retain that displacement.
    Normalization is ONLY for illustration selection, never the affinity score.
    """
    logw = np.asarray(logw, dtype=np.float64)
    count = min(count, len(logw))
    if not count:
        return []
    w = np.exp(logw - np.max(logw))
    cdf = np.cumsum(w) / w.sum()
    starts = np.r_[0., cdf[:-1]]
    used = np.zeros(len(w), bool)
    result = []
    for q in (np.arange(count) + .5) / count:
        # Distance to the probability interval, with earliest rank as tie-break.
        delta = np.maximum(starts - q, np.maximum(q - cdf, 0.))
        delta[used] = np.inf
        i = int(np.argmin(delta))
        result.append((i, float(q), float(starts[i]), float(cdf[i]), float(delta[i])))
        used[i] = True
    return result


def compare_query(q, ids, xy, groups, sources, d2, taus):
    geo = np.sqrt(np.square(xy - xy[q]).sum(1)) / 1000.
    same = (groups[q] >= 0) & (groups >= 0) & (groups == groups[q])
    eligible = (ids != ids[q]) & ~same
    result = {'capture_id': int(ids[q]), 'status': 'ok',
              'photo_pool_only': True, 'same_group_excluded': int(same.sum()),
              'national_visual_recurrence_score': None, 'radii': []}
    for radius in RADII:
        ix = np.flatnonzero(eligible & (geo >= radius))
        ix = ix[np.lexsort((ids[ix], d2[ix]))]
        def entry(i, tau=None):
            e = {'capture_id': int(ids[i]), 'native_distance': float(np.sqrt(d2[i])),
                 'geographic_distance_km': float(geo[i])}
            if tau is not None:
                loga = float(-np.log(2.) * d2[i] / tau**2)
                e.update(affinity=float(np.exp(loga)), log_affinity=loga)
            return e
        r = {'minimum_distance_km': radius, 'eligible_photo_count': len(ix),
             'eligible_source_counts': {str(k): int(v) for k, v in
                                       sorted(Counter(sources[ix]).items())},
             'nearest': [entry(i) for i in ix[:6]], 'tolerances': []}
        for t, tau in enumerate(taus):
            loga = -np.log(2.) * d2[ix] / tau**2
            a = np.exp(loga)
            picked = []
            for j, quantile, lo, hi, delta in unique_quantiles(loga):
                item = entry(ix[j], tau)
                item.update(target_quantile=quantile, weight_interval=[lo, hi],
                            quantile_displacement=delta, visual_rank=j + 1)
                picked.append(item)
            r['tolerances'].append({'index': t, 'tau': float(tau),
                 'photo_pool_mean_affinity': float(a.mean()) if len(a) else None,
                 'best_available_affinity': float(a.max()) if len(a) else None,
                 'positive_numeric_affinities': int((a > 0).sum()),
                 'examples': picked})
        result['radii'].append(r)
    return result


def checks():
    ids = np.arange(8)
    xy = np.array([[0, 0], [20000, 0], [50000, 0], [100000, 0],
                   [110000, 0], [120000, 0], [130000, 0], [140000, 0.]])
    groups = np.array([1, 1, 2, 3, 4, 5, 6, 7])
    d2 = np.array([0., 0., 1., 4., 5., 6., 7., 8.])
    v = compare_query(0, ids, xy, groups, ids, d2, np.array([1.]))
    assert v['radii'][0]['eligible_photo_count'] == 6
    assert v['radii'][1]['nearest'][0]['capture_id'] == 2
    assert v['radii'][2]['nearest'][0]['capture_id'] == 3
    assert v['radii'][0]['tolerances'][0]['best_available_affinity'] == .5
    for r in v['radii']:
        ex = r['tolerances'][0]['examples']
        assert len({e['capture_id'] for e in ex}) == min(6, r['eligible_photo_count'])
        assert all(e['geographic_distance_km'] >= r['minimum_distance_km'] for e in ex)
    a = unique_quantiles(np.array([0., -10000., -10001., -10002., -10003., -10004.]))
    assert len({r[0] for r in a}) == 6
    assert unique_quantiles([]) == []
    assert a == unique_quantiles(np.array([0., -10000., -10001., -10002., -10003., -10004.]))
    z = np.array([[1., 2., 3.], [4., 2., -1.]])
    np.testing.assert_allclose(cdist(z, z, 'sqeuclidean'), [[0, 25], [25, 0]])
    return {'same_group_and_self_exclusion': True, 'inclusive_geographic_threshold': True,
            'half_affinity_rule': True, 'deterministic_distinct_quantile_examples': True,
            'empty_and_extreme_affinity_cases': True, 'native_distance_known_answer': True}


def run(args):
    start = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    plan, catalog, anchor = readj(args.plan), readj(args.catalog), readj(args.anchor)
    if (catalog['meta']['model'] != MODEL or anchor['model'] != MODEL or
            anchor['source_binding_sha256'] != plan['binding_sha256']):
        raise ValueError('Catalog, native profiles, and tolerance anchor differ')
    inputs = {'schema': 'visual-recurrence-photo-evidence-inputs-v1', 'model': MODEL,
              'producer_sha256': sha(__file__), 'plan_sha256': sha(args.plan),
              'source_binding_sha256': plan['binding_sha256'],
              'metadata_sha256': plan['binding']['metadata_sha256'],
              'catalog_sha256': sha(args.catalog), 'anchor_sha256': sha(args.anchor),
              'support_sha256': sha(args.fit / 'swiss_support.geojson'),
              'gallery_sha256': sha(args.fit / 'gallery.json'),
              'gallery_profiles_sha256': sha(args.fit / 'gallery.npy'),
              'gallery_metadata_sha256': sha(args.fit / 'gallery.parquet'),
              'gallery_metrics_sha256': sha(args.fit / 'gallery_metrics.json'),
              'axes': AXES, 'block': args.block, 'queries_per_bundle': args.bundle,
              'radii_km': RADII, 'tau_exponents': EXPONENTS, 'sigma': anchor['sigma']}
    identity = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    inputs['identity'] = identity
    if (args.output / 'INPUTS.json').exists() and readj(args.output / 'INPUTS.json') != inputs:
        # Compare JSON-normalized tuple/list representation.
        if readj(args.output / 'INPUTS.json') != json.loads(json.dumps(inputs)):
            raise ValueError('Output directory already binds a different run')
    writej(args.output / 'INPUTS.json', inputs)
    raw = sorted(catalog['records'], key=lambda p: p['capture_id'])
    ids = np.array([p['capture_id'] for p in raw], dtype=np.int64)
    if np.any(np.diff(ids) <= 0):
        raise ValueError('Duplicate photograph capture IDs')
    meta, x, bindings = recover(plan, ids)
    gallery_meta = pd.read_parquet(args.fit / 'gallery.parquet', columns=['capture_id', 'score_row'])
    gallery_x = np.load(args.fit / 'gallery.npy')
    prepared = readj(args.fit / 'PREPARED.json')
    for file, key in [('gallery.npy', 'gallery_profiles_sha256'),
                      ('gallery.parquet', 'gallery_metadata_sha256')]:
        if inputs[key] != prepared['files'][file]['sha256']:
            raise ValueError('Previously prepared photographic gallery changed')
    gi = np.searchsorted(ids, gallery_meta.capture_id.to_numpy())
    if (np.any(gi >= len(ids)) or
            not np.array_equal(ids[gi], gallery_meta.capture_id.to_numpy()) or
            not np.array_equal(x[gi], gallery_x[gallery_meta.score_row.to_numpy()])):
        raise ValueError('Exact gallery profiles do not reproduce from native capture shards')
    xy = meta[['capture_e', 'capture_n']].to_numpy(np.float64)
    # Coordinates are taken from the same capture table as the visual scores.
    catalog_xy = np.array([[r['e'], r['n']] for r in raw])
    max_delta = float(np.max(np.linalg.norm(xy - catalog_xy, axis=1)))
    if max_delta > .01:
        raise ValueError('Photograph and profile coordinates do not agree')
    polygon = shape(readj(args.fit / 'swiss_support.geojson')['geometry'])
    support = readj(args.fit / 'SWISS_SUPPORT.json')
    if (not polygon.is_valid or support['feature_selector'] != 'CODE_ISO == CH' or
            support['crs'] != 'EPSG:2056' or
            not np.isclose(polygon.area / 1e6, support['area_km2'], rtol=0, atol=1e-8)):
        raise ValueError('Swiss domain differs from the preceding fitted instrument')
    inside = shapely.intersects_xy(polygon, xy[:, 0], xy[:, 1])
    taus = float(anchor['sigma']) * 2.**np.array(EXPONENTS)
    photos = []
    for i, row in enumerate(raw):
        p = clean_photo(row)
        p.update(e=float(xy[i, 0]), n=float(xy[i, 1]), inside_switzerland=bool(inside[i]),
                 group_id=int(meta.group_id.iloc[i]), source_code=int(meta.source_code.iloc[i]),
                 verified_acquisition=bool(meta.independent_support_eligible.iloc[i]))
        photos.append(p)
    writej(args.output / 'PHOTOS.json', {'schema': 'visual-recurrence-photos-v1',
        'model': MODEL, 'identity': identity, 'scope': SCOPE, 'crs': 'EPSG:2056',
        'original_selection': catalog['meta']['selection'],
        'identity_qualification': catalog['meta']['identity_status'], 'records': photos})
    keep = np.flatnonzero(inside)
    ids, xy, x = ids[keep], xy[keep], x[keep].astype(np.float64)
    groups = meta.group_id.to_numpy(np.int64)[keep]
    sources = meta.source_code.to_numpy(np.int16)[keep]
    gallery = readj(args.fit / 'gallery.json')['records']
    gallery_ids = {int(r['capture_id']) for r in gallery}
    gallery_metrics = {int(r['capture_id']): r for r in readj(args.fit / 'gallery_metrics.json')}
    gallery_results, index, bundles = {}, {}, []
    for s in range(0, len(ids), args.bundle):
        end = min(s + args.bundle, len(ids))
        rel = f'matches/{s // args.bundle:03d}.json'
        path = args.output / rel
        if path.exists():
            data = readj(path)
            if data['identity'] != identity or list(map(int, data['queries'])) != ids[s:end].tolist():
                raise ValueError('Photographic checkpoint binding/order changed')
        else:
            data = {'identity': identity, 'queries': {}}
            for a in range(s, end, args.block):
                b = min(end, a + args.block)
                # Exact float64 distances, bounded query blocks; no N×N artifact.
                distances = cdist(x[a:b], x, 'sqeuclidean')
                for q in range(a, b):
                    data['queries'][str(int(ids[q]))] = compare_query(
                        q, ids, xy, groups, sources, distances[q - a], taus)
            writej(path, data)
        for q in range(s, end):
            cid = int(ids[q])
            index[str(cid)] = rel
            if cid in gallery_ids:
                gallery_results[str(cid)] = data['queries'][str(cid)]
        rec = record(path)
        rec['file'] = rel
        if rec['bytes'] >= 25 * 1024**2:
            raise ValueError('Photograph bundle exceeds Pages asset limit')
        bundles.append(rec)
        print(f'{end}/{len(ids)} in-country photograph queries; {time.monotonic() - start:.1f}s', flush=True)
    excluded = [int(r['capture_id']) for r in photos if not r['inside_switzerland']]
    manifest = {'schema': 'visual-recurrence-photo-matches-v1', 'complete': True,
        'model': MODEL, 'identity': identity, 'scope': SCOPE, 'axes': AXES,
        'query_count': len(ids), 'catalog_count': len(photos), 'excluded_outside_switzerland': excluded,
        'radii_km': RADII, 'tau': taus.tolist(), 'sigma': float(anchor['sigma']),
        'selection': 'Nearest: exact full-profile distance, then capture ID. Weighted examples: '
                     'six midpoint cumulative-affinity quantiles in distance order, with duplicate '
                     'draws replaced by the unused probability interval closest to that quantile. '
                     'No minimum affinity is imposed; weak matches remain visibly weak.',
        'exclusions': 'Self and the same nonnegative registered acquisition group; candidates must '
                      'be within the official Swiss polygon and at least the selected distance away. '
                      'Unresolved acquisition identity does not establish independence.',
        'score_qualification': 'photo_pool_mean_affinity describes this selected photograph pool only; '
                               'the national reference score must be joined separately by capture_id.',
        'distance': 'Euclidean distance across all 2112 raw unwhitened observed coordinates, computed '
                    'directly in float64 from bound float32 scores; no dimensionality reduction.',
        'query_files': index, 'files': bundles}
    writej(args.output / 'MATCHES.json', manifest)
    comparisons = []
    for row in gallery:
        cid = int(row['capture_id'])
        comparisons.append({'capture_id': cid, 'score_row': int(row['score_row']),
            'status': 'ok' if str(cid) in gallery_results else 'outside_switzerland',
            'localizability_model_statistics': gallery_metrics.get(cid),
            'photographic_comparisons': gallery_results.get(str(cid)),
            'national_visual_recurrence_statistics': None})
    writej(args.output / 'PLONK_GALLERY_COMPARISON.json', {'schema': 'visual-recurrence-gallery-v1',
        'identity': identity, 'scope': SCOPE, 'records': comparisons,
        'distinction': 'Localizability statistics describe the conditional geographic predictor. '
                       'Photographic affinity summaries describe only the available illustration pool. '
                       'National recurrence statistics require a separate exact capture-ID join.'})
    public = ['PHOTOS.json', 'MATCHES.json', 'PLONK_GALLERY_COMPARISON.json']
    receipt = {'schema': 'visual-recurrence-photo-evidence-receipt-v1', 'complete': True,
        'identity': identity, 'model': MODEL, 'axes': AXES, 'catalog_captures': len(photos),
        'in_country_captures': len(ids), 'out_of_country_captures': len(excluded),
        'gallery_requested': len(gallery), 'gallery_in_country': len(gallery_results),
        'gallery_profiles_exactly_reproduced': True,
        'full_profile_recovery': True, 'copied_full_score_cache': False,
        'coordinate_max_difference_m': max_delta, 'input_shard_bindings': bindings,
        'source_counts': {str(k): int(v) for k, v in sorted(Counter(sources).items())},
        'checks': checks(), 'elapsed_s': time.monotonic() - start,
        'files': [record(args.output / p) for p in public] + bundles}
    writej(args.output / 'RECEIPT.json', receipt)
    print(json.dumps({k: receipt[k] for k in ['complete', 'catalog_captures',
        'in_country_captures', 'gallery_in_country', 'elapsed_s']}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, default=DEFAULT_PLAN)
    p.add_argument('--catalog', type=Path, default=DEFAULT_CATALOG)
    p.add_argument('--fit', type=Path, default=DEFAULT_FIT)
    p.add_argument('--anchor', type=Path, default=DEFAULT_ANCHOR)
    p.add_argument('--output', type=Path, default=DEFAULT_OUT)
    p.add_argument('--block', type=int, default=32)
    p.add_argument('--bundle', type=int, default=64)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--check', action='store_true')
    args = p.parse_args()
    if args.block < 1 or args.bundle < 1 or args.threads < 1:
        p.error('Block, bundle and threads must be positive')
    if args.check:
        print(json.dumps(checks(), indent=2))
    else:
        with threadpool_limits(limits=args.threads):
            run(args)


if __name__ == '__main__':
    main()
