#!/usr/bin/env python3
"""Photographic arrangement ablation, not a homogeneity estimator.

Use the existing full scene and its mathematically defined content block on the
same fixed photographic pool. No re-fitting, whitening, component selection,
semantic threshold, geographic score, or national production run is performed.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from visual_recurrence_photo_evidence_20261013 import MODEL, recover, sha, readj, writej

ROOT = Path(__file__).resolve().parents[2]
DISK = Path('/media/jubooz/DISK_4')
PHOTO = DISK / 'visual_recurrence_photo_evidence_20261013'
FIT = DISK / 'plonk_localizability_20261012'
PLAN = DISK / 'multilevel_axis_display_50m_20261011/observed/PLAN.json'
AXES = ROOT / f'graph_pipeline/outputs_v2_vitl_multilevel_axes_20261002/production/axes/{MODEL}/axes.npz'
SCOPE = ('Arrangement ablation in a fixed availability-selected, axis-extreme photograph pool. '
         'Content-only comparison removes the model configuration block; it does not establish '
         'semantic equivalence or a higher level of landscape description. Absence of an alternative '
         'in this pool is not evidence of uniqueness. No homogeneity score is calculated.')


def describe(values):
    x = np.asarray(values, np.float64)
    return {k: float(v) for k, v in zip(('min', 'median', 'max'), np.quantile(x, [0, .5, 1]))}


def record(path):
    return {'file': path.name, 'bytes': path.stat().st_size, 'sha256': sha(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DISK / 'appearance_match_ablation_20261013')
    parser.add_argument('--threads', type=int, default=8)
    args = parser.parse_args()
    start = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    binding = dict(schema='appearance-match-ablation-inputs-v1', model=MODEL,
                   photos_sha256=sha(PHOTO / 'PHOTOS.json'), plan_sha256=sha(PLAN),
                   axes_sha256=sha(AXES), gallery_profiles_sha256=sha(FIT / 'gallery.npy'),
                   gallery_metadata_sha256=sha(FIT / 'gallery.parquet'),
                   recovery_code_sha256=sha(Path(__file__).with_name('visual_recurrence_photo_evidence_20261013.py')))
    inputs_path = args.output / 'INPUTS.json'
    if inputs_path.exists() and readj(inputs_path) != binding:
        raise ValueError('Bound input generation changed; use a new output directory')
    writej(inputs_path, binding)
    photos = sorted(readj(PHOTO / 'PHOTOS.json')['records'], key=lambda r: r['capture_id'])
    ids = np.asarray([r['capture_id'] for r in photos], np.int64)
    cache_receipt = args.output / 'CACHE.json'
    if cache_receipt.exists():
        receipt = readj(cache_receipt)
        if receipt['inputs_sha256'] != sha(inputs_path):
            raise ValueError('Profile cache has different input bindings')
        for rec in receipt['files']:
            if sha(args.output / rec['file']) != rec['sha256']:
                raise ValueError('Profile cache hash changed')
        x = np.load(args.output / 'profiles.npy')
        meta = pd.read_parquet(args.output / 'metadata.parquet')
    else:
        print('Recovering receipt-bound full profiles for all 3537 catalog captures', flush=True)
        meta, x, shards = recover(readj(PLAN), ids)
        np.save(args.output / 'profiles.npy', x)
        meta.to_parquet(args.output / 'metadata.parquet', index=False)
        writej(cache_receipt, dict(inputs_sha256=sha(inputs_path), source_shards=shards,
                                 files=[record(args.output / n) for n in ('profiles.npy', 'metadata.parquet')]))
    assert len(ids) == 3537 and x.shape == (3537, 2112)
    assert np.array_equal(meta.capture_id.to_numpy(), ids)
    assert np.isfinite(x).all()
    gallery = pd.read_parquet(FIT / 'gallery.parquet')
    gallery_x = np.load(FIT / 'gallery.npy')
    all_gi = np.searchsorted(ids, gallery.capture_id.to_numpy())
    assert np.array_equal(ids[all_gi], gallery.capture_id.to_numpy())
    assert np.array_equal(x[all_gi], gallery_x[gallery.score_row.to_numpy()])
    xy = meta[['capture_e', 'capture_n']].to_numpy(np.float64)
    assert np.max(np.abs(xy - np.array([[p['e'], p['n']] for p in photos]))) < .01
    inside = np.array([p['inside_switzerland'] for p in photos], bool)
    keep = np.flatnonzero(inside)
    candidates = [photos[i] for i in keep]
    cx = x[keep].astype(np.float64)
    cids, cxy = ids[keep], xy[keep]
    groups = meta.group_id.to_numpy(np.int64)[keep]
    qoriginal = all_gi[inside[all_gi]]
    qids = ids[qoriginal]
    qi = np.searchsorted(cids, qids)
    assert len(qids) == 23 and len(cids) == 3379 and np.array_equal(cids[qi], qids)
    with np.load(AXES) as z:
        V, mean = z['scene_V'], z['scene_mean']
    assert V.shape == (2112, 2112) and mean.shape == (2112,)
    # All coordinates retained. This reverses the released scene-axis rotation.
    theta = cx @ V.T + mean
    full2 = cdist(cx[qi], cx, metric='sqeuclidean')
    content2 = cdist(theta[qi, :2048], theta[:, :2048], metric='sqeuclidean')
    config2 = cdist(theta[qi, 2048:], theta[:, 2048:], metric='sqeuclidean')
    decomposition_error = float(np.max(np.abs(full2 - content2 - config2)))
    if not np.allclose(full2, content2 + config2, rtol=1e-10, atol=1e-12):
        raise ValueError('The inverse rotation fails full-distance decomposition')
    geo = cdist(cxy[qi], cxy, metric='euclidean') / 1000.
    known_same_group = (groups[qi, None] >= 0) & (groups[None, :] >= 0) & (groups[qi, None] == groups[None, :])
    eligible = (qids[:, None] != cids[None, :]) & ~known_same_group
    config_fraction = np.divide(config2, full2, out=np.zeros_like(config2), where=full2 > 0)
    np.savez_compressed(args.output / 'distances.npz', query_capture_id=qids, candidate_capture_id=cids,
                        full_squared=full2, content_squared=content2, configuration_squared=config2,
                        configuration_fraction=config_fraction, geographic_km=geo,
                        base_eligible=eligible, known_same_group=known_same_group)
    rows = []
    for row, q in enumerate(qi):
        qr = dict(capture_id=int(qids[row]), photo=candidates[q], radii=[])
        for radius in (20., 50., 100.):
            ix = np.flatnonzero(eligible[row] & (geo[row] >= radius))
            full_order = ix[np.lexsort((cids[ix], full2[row, ix]))]
            content_order = ix[np.lexsort((cids[ix], content2[row, ix]))]
            full_rank = {int(j): i + 1 for i, j in enumerate(full_order)}
            content_rank = {int(j): i + 1 for i, j in enumerate(content_order)}
            def entry(j):
                return dict(capture_id=int(cids[j]), e=float(cxy[j, 0]), n=float(cxy[j, 1]),
                            source=candidates[j]['source'], source_code=int(candidates[j]['source_code']),
                            group_id=int(groups[j]), supported_views=candidates[j]['supported_views'],
                            photo=candidates[j], full_distance=float(np.sqrt(full2[row, j])),
                            content_distance=float(np.sqrt(content2[row, j])),
                            configuration_distance=float(np.sqrt(config2[row, j])),
                            configuration_fraction=float(config_fraction[row, j]),
                            geographic_distance_km=float(geo[row, j]), full_rank=full_rank[int(j)],
                            content_rank=content_rank[int(j)])
            overlap = len(set(full_order[:6]) & set(content_order[:6]))
            qr['radii'].append(dict(minimum_distance_km=radius, eligible_photos=len(ix),
                nearest_full=[entry(j) for j in full_order[:6]],
                nearest_content=[entry(j) for j in content_order[:6]],
                top6_overlap_count=overlap, top6_overlap_fraction=overlap / 6,
                full_nearest_configuration_fraction=describe(config_fraction[row, full_order[:6]]),
                content_nearest_configuration_fraction=describe(config_fraction[row, content_order[:6]])))
        rows.append(qr)
    summaries = []
    for ri, radius in enumerate((20., 50., 100.)):
        rr = [r['radii'][ri] for r in rows]
        summaries.append(dict(minimum_distance_km=radius,
            top6_overlap_count=describe([r['top6_overlap_count'] for r in rr]),
            full_nearest_configuration_fraction=describe([e['configuration_fraction'] for r in rr for e in r['nearest_full']]),
            content_nearest_configuration_fraction=describe([e['configuration_fraction'] for r in rr for e in r['nearest_content']]),
            same_top1=sum(r['nearest_full'][0]['capture_id'] == r['nearest_content'][0]['capture_id'] for r in rr)))
    result = dict(schema='appearance-match-ablation-v1', complete=True, model=MODEL, scope=SCOPE,
        crs='EPSG:2056', query_count=23, candidate_count=3379, original_catalog_count=3537,
        display_count=6, display_count_role='Presentation limit only; distances for every eligible pair are retained.',
        formula='theta = raw_scene_scores @ scene_V.T + scene_mean; content theta[:2048]; configuration theta[2048:]',
        same_self_group_exclusion='Exclude self and matching nonnegative known acquisition group; all candidates are inside Switzerland.',
        no_semantic_threshold=True, no_homogeneity_score=True, queries=rows, summary_by_radius=summaries,
        validation=dict(all_24_gallery_profiles_exact=True, maximum_distance_decomposition_error=decomposition_error),
        inputs_sha256=sha(inputs_path), producer_sha256=sha(Path(__file__)))
    writej(args.output / 'MATCHES.json', result)
    writej(args.output / 'RECEIPT.json', dict(complete=True, inputs_sha256=sha(inputs_path),
        producer_sha256=sha(Path(__file__)), wall_seconds=time.monotonic() - start,
        files=[record(args.output / n) for n in ('INPUTS.json', 'CACHE.json', 'profiles.npy',
            'metadata.parquet', 'distances.npz', 'MATCHES.json')], validation=result['validation'],
        summary_by_radius=summaries))
    print(json.dumps(dict(output=str(args.output), seconds=time.monotonic() - start,
                         validation=result['validation'], summary_by_radius=summaries), indent=2), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        main()
