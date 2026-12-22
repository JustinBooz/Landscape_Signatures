#!/usr/bin/env python3
"""Direct, distance-matched spatial recovery of STL by two displayed maps.

No classifier, model fitting, selection of a best scale, or spatial-null p value.
Freeze protocol and pass the synthetic battery before independently reviewed run.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import resource
import time

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
BASE = Path('/media/jubooz/Data_2/map_exports_20261130')
OUT = BASE / 'spatial_analysis'
ATLAS = ROOT / 'v2_data/cloudflare_main_v2_20261008/atlas'
REGIONS = ATLAS / 'region_explorer'
WEBP = ATLAS / 'point_field/point_gradient_national.webp'
WEBP_SHA = '31b11462988dc59b10a574cd1e3b311f5a1b10169cad1a5e137818a3d8eeba8e'
COHORT = BASE / 'quantitative_analysis/current_region_stl_predictions.npz'
COHORT_RECEIPT = BASE / 'quantitative_analysis/current_region_stl_results.json'
HISTORICAL = ROOT / 'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/external_evidence/stl_types/tests.json'
MODEL = '9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'
REGION_ID = 'national/adaptive_00030'
STRATA = [1, 2, 4, 5, 8, 9, 10, 13, 16, 17, 18, 20, 25]
METHODS = ['visual_character', 'regionalization']
PROTOCOL = OUT / 'spatial_recovery_protocol.json'
BATTERY = OUT / 'spatial_recovery_battery.json'
RESULTS = OUT / 'spatial_recovery_results.json'
W, H, E0, N0 = 351, 228, 2483000, 1072000
BOUNDS = [2480000, 1070000, 2840000, 1310000]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def source(path):
    path = Path(path)
    return {'path': str(path), 'sha256': sha(path), 'bytes': path.stat().st_size}


def save(path, value, exclusive=False):
    with Path(path).open('x' if exclusive else 'w') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')


def freeze():
    OUT.mkdir(parents=True, exist_ok=True)
    index = json.loads((REGIONS / 'index.json').read_text())
    record = next(r for r in index['maps'] if r['id'] == REGION_ID)
    assert record['model'] == MODEL and record['delivery_verified']
    assert sha(WEBP) == WEBP_SHA
    protocol = {
        'schema': 'two-map-distance-matched-spatial-recovery-v2',
        'frozen_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'fixed before any pair-recovery outcomes were calculated',
        'pre_outcome_amendment': 'Version 1 is preserved under superseded/v1. Version 2 aligns the character raster to the northeast half-open lookup already used for STL and regions; no outcome was calculated under version 1.',
        'methods': METHODS, 'model': MODEL,
        'visual_character': {'source': source(WEBP), 'dimensions': [7200, 4800],
                             'bounds_lv95': BOUNDS, 'pixel_m': 50,
                             'sampling': 'At each historical 1km cell centre: column=floor((E-2480000)/50), row=image.height-1-floor((N-1070000)/50). These coordinates are on pixel boundaries; the northeast half-open source cell is used consistently with STL and regions. South/west bounds are included, north/east bounds excluded; no nearest-opaque-pixel search.',
                             'support': 'Alpha > 0; do not use alpha as a weight. Do not composite RGB over black, white, or a basemap.',
                             'coordinates': 'Decode the actual stored uncomposited sRGB bytes to linear sRGB, then standard Oklab. This is colour from the displayed lossy WebP, not all 2112 model coordinates.',
                             'score': 'negative Euclidean Oklab distance between the pair of sampled colours'},
        'regionalization': {'map_record': record, 'K': 200,
                             'sampling': 'Released 500m south-up half-open lattice: floor((E-originE)/500), floor((N-originN)/500). The old 1km centre selects the northeast region subcell.',
                             'score': '1 when both sampled region IDs are equal, otherwise 0'},
        'cohort': {'source': source(COHORT), 'source_receipt': source(COHORT_RECEIPT),
                   'historical_tests': source(HISTORICAL),
                   'required_historical_cells': 23991, 'required_images': 14324246,
                   'required_10km_blocks': 475,
                   'rule': 'Use the exact reconstructed historical 1km-cell cohort. Evaluate both maps on the same intersection of alpha-positive character-map pixels and supported adaptive30 region membership. Report original and retained category counts and all exclusions.',
                   'expected_alpha_positive_cells_from_source_only_audit': 16476},
        'pairs': {'unit': 'unique unordered pair of occupied historical 1km cell centres in the common supported cohort',
                  'distance_km_inclusive': [1, 5],
                  'enumeration': 'Forty half-plane integer offsets: dy>0 or (dy=0 and dx>0), 1<=dx*dx+dy*dy<=25. Rows increase northward. No dense all-pairs matrix.',
                  'squared_distance_strata_km2': STRATA,
                  'truth': '1 when the two STL category indices are equal, otherwise 0; all retained categories participate'},
        'statistic': {'per_stratum': 'Tie-aware Mann-Whitney AUROC: probability a same-STL pair has greater map similarity than a different-STL pair at exactly the same geographic distance, plus half the probability of tied scores.',
                      'overall': 'Weighted mean of 13 stratum AUROCs, with fixed weight equal to stratum total geometric pair count divided by all pair counts. Weights do not depend on STL labels or map scores.',
                      'chance_auc': 0.5,
                      'requirement': 'Every distance stratum must contain both same-STL and different-STL pairs; otherwise stop instead of choosing a replacement setting.'},
        'uncertainty': {'replicates': 200, 'seed': 20261130, 'block_m': 10000,
                        'assignment': 'Assign each pair to floor(midpointE/10000)*100000+floor(midpointN/10000), a symmetric midpoint anchor.',
                        'algorithm': 'Resample unique midpoint blocks with replacement; their multiplicities weight all anchored pairs. Recompute weighted tie-aware AUROC for both maps using the same draws and fixed original geometric stratum weights.',
                        'interval': '2.5th and 97.5th percentiles of the paired descriptive resampling distribution.',
                        'missing_class_rule': 'Flag a draw as invalid if any stratum loses all same-STL or all different-STL weight. Exclude invalid draws; provide intervals only with at least 190 of the fixed 200 draws valid. Never retry seeds.',
                        'limitations': 'Conditional descriptive uncertainty for fixed maps/pairs. Pairs sharing endpoints or crossing adjacent blocks remain dependent. No spatial-null test, causal conclusion, or model-refitting uncertainty.'},
        'qualifications': [
            'This tests local pairwise category structure, not classification of 39 category names, held-out prediction, or generalization to unseen geography.',
            'Both maps were fitted using the full image corpus; STL is a convergent reference, not perceptual ground truth.',
            'Exact distance matching addresses separation within 1–5km; it does not remove every geographic or environmental confound.',
            'The displayed visual-character raster is a lossy 50m WebP. Only its actual RGB at the specified centre pixel is tested, on alpha-positive support; colour opacity is not a weight.',
            'The national adaptive regionalization has a 500m analytical lattice and K=200. Its score is binary same-region membership, not colour distance.',
            'The two methods have different score granularity; ties receive half credit in both.',
            'The historical evaluation population was admitted using at least 20 image rows per 1km cell. Current model fields use capture weighting.',
            'One fixed specification is reported; no scale, category, offset, support rule, or method is selected on the basis of results.'
        ],
        'sources': {'current_index': source(REGIONS / 'index.json'),
                    'region_binary': source(REGIONS / record['file'])},
        'implementation': source(Path(__file__)),
        'resources': 'CPU only, expected <1GiB; no original feature or metadata rescan.'
    }
    save(PROTOCOL, protocol, exclusive=True)
    print(json.dumps({'protocol': str(PROTOCOL), 'sha256': sha(PROTOCOL)}), flush=True)


def sample_rgba(image, xy, bounds=BOUNDS, pixel_m=50):
    left, bottom, right, top = bounds
    assert image.size == (int((right-left)/pixel_m), int((top-bottom)/pixel_m))
    col = np.floor((xy[:, 0] - left) / pixel_m).astype(np.int32)
    row = image.height - 1 - np.floor((xy[:, 1] - bottom) / pixel_m).astype(np.int32)
    assert ((col >= 0) & (col < image.width) & (row >= 0) & (row < image.height)).all()
    px = image.load()
    rgba = np.asarray([px[int(c), int(r)] for c, r in zip(col, row)], np.uint8)
    assert rgba.shape == (len(xy), 4)
    return rgba, np.c_[row, col]


def oklab(rgb):
    srgb = np.asarray(rgb, np.float64) / 255.
    linear = np.where(srgb <= .04045, srgb / 12.92, ((srgb + .055) / 1.055) ** 2.4)
    m1 = np.array([[.4122214708, .5363325363, .0514459929],
                   [.2119034982, .6806995451, .1073969566],
                   [.0883024619, .2817188376, .6299787005]])
    m2 = np.array([[.2104542553, .7936177850, -.0040720468],
                   [1.9779984951, -2.4285922050, .4505937099],
                   [.0259040371, .7827717662, -.8086757660]])
    return np.cbrt(linear @ m1.T) @ m2.T


def region_lookup(record, xy):
    path = REGIONS / record['file']
    assert sha(path) == record['sha256']
    raw = gzip.decompress(path.read_bytes())
    magic, n, ncuts, maximum = map(int, np.frombuffer(raw, '<u4', count=4))
    assert (magic, ncuts, maximum) == (0x31584552, 199, 200) and n == record['cells']
    prefix_size = 16 + 6*n + 2*ncuts*maximum
    assert hashlib.sha256(raw[:prefix_size]).hexdigest() == record['checks']['hierarchy_prefix_sha256']
    assert len(raw) == prefix_size + 3*sum(range(2, 201))
    cells = np.frombuffer(raw, '<u4', count=n, offset=16)
    fine = np.frombuffer(raw, '<u2', count=n, offset=16+4*n)
    mapping = np.frombuffer(raw, '<u2', count=ncuts*maximum, offset=16+6*n).reshape(ncuts, maximum)
    assert np.array_equal(mapping[-1], np.arange(200)) and fine.max() < 200
    assert np.all(cells[1:] > cells[:-1])
    assert record['model'] == MODEL and record['delivery_verified']
    assert record['bounds'] == [float(E0), float(N0), float(E0+W*1000), float(N0+H*1000)]
    assert (record['width'], record['height'], record['analysis_spacing_m']) == (W*2, H*2, 500.)
    ix = np.floor((xy[:, 0]-E0)/500).astype(np.int64)
    iy = np.floor((xy[:, 1]-N0)/500).astype(np.int64)
    key = iy*record['width']+ix
    pos = np.searchsorted(cells, key)
    ok = (pos < n) & (cells[np.minimum(pos, n-1)] == key)
    label = np.full(len(xy), -1, np.int16)
    label[ok] = fine[pos[ok]]
    return label


def pairs(cid, width=W, height=H):
    assert np.all(cid[1:] > cid[:-1])
    grid = np.full(width*height, -1, np.int32)
    grid[cid] = np.arange(len(cid), dtype=np.int32)
    row, col = np.divmod(cid, width)
    aa, bb, dd, offsets = [], [], [], []
    for dy in range(6):
        for dx in range(-5, 6):
            d2 = dx*dx + dy*dy
            if not (dy > 0 or (dy == 0 and dx > 0)) or not 1 <= d2 <= 25:
                continue
            offsets.append([dx, dy, d2])
            valid = (row+dy < height) & (col+dx >= 0) & (col+dx < width)
            a = np.flatnonzero(valid)
            b = grid[cid[a] + dy*width + dx]
            keep = b >= 0
            aa.append(a[keep].astype(np.int32)); bb.append(b[keep])
            dd.append(np.full(keep.sum(), d2, np.uint8))
    a, b, d2 = np.concatenate(aa), np.concatenate(bb), np.concatenate(dd)
    assert len(offsets) == 40 and np.all(cid[a] < cid[b])
    assert len(np.unique(a.astype(np.int64)*len(cid)+b)) == len(a)
    return a, b, d2, offsets


def auc_plan(truth, score):
    order = np.argsort(score, kind='stable')
    s = score[order]
    starts = np.r_[0, np.flatnonzero(s[1:] != s[:-1])+1]
    return order, starts, truth[order].astype(np.float64)


def weighted_auc(plan, weights):
    order, starts, truth = plan
    w = weights[order]
    positive = np.add.reduceat(w*truth, starts)
    negative = np.add.reduceat(w*(1-truth), starts)
    p, n = positive.sum(), negative.sum()
    if p <= 0 or n <= 0:
        return float('nan')
    # Scores ascend, so a positive pair beats the accumulated lower-score negatives.
    u = np.sum(positive*(np.cumsum(negative)-.5*negative))
    return float(u/(p*n))


def midpoint_blocks(xy, a, b):
    mid = (xy[a]+xy[b])*.5
    return np.floor(mid[:, 0]/10000).astype(np.int64)*100000 + np.floor(mid[:, 1]/10000).astype(np.int64)


def battery():
    p = json.loads(PROTOCOL.read_text())
    assert p['implementation']['sha256'] == sha(Path(__file__))
    checks = []
    truth = np.array([False, True])
    for score, answer in [(np.array([0., 1.]), 1.), (np.array([1., 0.]), 0.), (np.zeros(2), .5)]:
        assert weighted_auc(auc_plan(truth, score), np.ones(2)) == answer
    checks.append('AUROC orientation, perfect/reversed ordering, and half-credit ties')
    y = np.array([0, 1, 0, 1, 1, 0], bool); s = np.array([0., 1., 1., 1., 3., 2.]); w = np.array([2., 1., 4., 3., 5., 2.])
    brute = sum(w[i]*w[j]*((s[i] > s[j])+.5*(s[i] == s[j])) for i in np.flatnonzero(y) for j in np.flatnonzero(~y))/(w[y].sum()*w[~y].sum())
    assert abs(weighted_auc(auc_plan(y, s), w)-brute) < 1e-14
    checks.append('weighted tie-aware AUROC equals independent explicit pair comparisons')
    assert np.isnan(weighted_auc(auc_plan(y, s), y.astype(float)))
    checks.append('single-class bootstrap mass is invalid rather than assigned chance')
    all_cid = np.arange(49)
    a, b, d2, offsets = pairs(all_cid, 7, 7)
    brute_pairs = {(i, j) for i in range(49) for j in range(i+1, 49)
                   if 1 <= (i//7-j//7)**2+(i%7-j%7)**2 <= 25}
    assert set(zip(a.tolist(), b.tolist())) == brute_pairs and sorted(np.unique(d2).tolist()) == STRATA
    checks.append('40 offset enumeration equals independent all-pairs known answer on tiny grid; all 13 exact strata')
    sparse = np.array([0, 1, 6, 7, 13, 14, 48])
    a, b, d2, _ = pairs(sparse, 7, 7)
    assert np.array_equal(d2, (sparse[a]//7-sparse[b]//7)**2+(sparse[a]%7-sparse[b]%7)**2)
    checks.append('sparse cell indices and grid-edge handling preserve exact geographic distance')
    xy = np.array([[0., 9000.], [20000., 11000.], [15000., 5000.]])
    assert np.array_equal(midpoint_blocks(xy, np.array([0, 1]), np.array([1, 2])), midpoint_blocks(xy, np.array([1, 2]), np.array([0, 1])))
    assert midpoint_blocks(xy, np.array([0]), np.array([1])).tolist() == [100001]
    checks.append('midpoint blocks are symmetric and obey exact boundary convention')
    rgba = np.zeros((2, 2, 4), np.uint8)
    rgba[0, 1] = [255, 0, 0, 0]; rgba[1, 1] = [0, 255, 0, 13]
    image = Image.fromarray(rgba)
    sampled, pixel = sample_rgba(image, np.array([[50., 50.], [50., 0.]]), [0, 0, 100, 100], 50)
    assert sampled.tolist() == [[255, 0, 0, 0], [0, 255, 0, 13]] and pixel.tolist() == [[0, 1], [1, 1]]
    assert (sampled[:, 3] > 0).tolist() == [False, True]
    for outside in ([[50., 100.]], [[100., 50.]]):
        try:
            sample_rgba(image, np.array(outside), [0, 0, 100, 100], 50)
        except AssertionError:
            pass
        else:
            raise AssertionError('North/east upper bounds must be excluded')
    checks.append('northeast half-open lookup includes south/west, excludes north/east; alpha support without compositing or weighting')
    lab = oklab(np.array([[0, 0, 0], [255, 255, 255], [255, 0, 0]]))
    assert np.allclose(lab, [[0, 0, 0], [1, 0, 0], [.62795536, .22486306, .12584630]], atol=1e-7)
    checks.append('standard sRGB-to-Oklab black, white and red known answers')
    # Fixed geometric weights differ from equal-stratum weighting and never use truth.
    counts = np.array([30., 70.]); weights = counts/counts.sum()
    assert np.isclose(weights @ np.array([1., .5]), .65)
    rng_a = np.random.default_rng(20261130); rng_b = np.random.default_rng(20261130)
    assert np.array_equal(rng_a.integers(0, 8, 8), rng_b.integers(0, 8, 8))
    checks.append('fixed pair-count stratum weights and deterministic shared bootstrap draw')
    save(BATTERY, {'complete': True, 'checks': checks, 'count': len(checks),
                   'code_sha256': sha(Path(__file__)), 'protocol_sha256': sha(PROTOCOL)})
    print(json.dumps({'battery': str(BATTERY), 'passed': len(checks)}), flush=True)


def run():
    started = time.time()
    protocol = json.loads(PROTOCOL.read_text())
    battery_record = json.loads(BATTERY.read_text())
    assert sha(Path(__file__)) == protocol['implementation']['sha256'] == battery_record['code_sha256']
    assert battery_record['complete'] and battery_record['protocol_sha256'] == sha(PROTOCOL)
    assert not RESULTS.exists()
    for receipt in [protocol['cohort'][k] for k in ('source', 'source_receipt', 'historical_tests')] + list(protocol['sources'].values()) + [protocol['visual_character']['source']]:
        assert sha(receipt['path']) == receipt['sha256']
    historical = json.loads(HISTORICAL.read_text())
    with np.load(COHORT) as z:
        cid, y, xy, count = [z[k] for k in ['historical_cell_id', 'historical_stl', 'historical_xy', 'historical_image_count']]
    assert len(cid) == len(np.unique(cid)) == 23991 and count.sum() == 14324246
    assert np.all(cid[1:] > cid[:-1])
    expected_xy = np.c_[E0+(cid%W+.5)*1000, N0+(cid//W+.5)*1000]
    assert np.array_equal(xy, expected_xy)
    blocks10 = np.floor(xy[:, 0]/10000).astype(np.int64)*100000+np.floor(xy[:, 1]/10000).astype(np.int64)
    assert len(np.unique(blocks10)) == 475
    assert np.array_equal(np.bincount(y, minlength=39), historical['category_cells'])
    assert np.array_equal(np.bincount(y, weights=count, minlength=39), historical['category_images'])
    with Image.open(WEBP) as im:
        assert im.size == (7200, 4800) and im.mode == 'RGBA'
        rgba, pixels = sample_rgba(im, xy)
    opaque = rgba[:, 3] > 0
    assert int(opaque.sum()) == protocol['cohort']['expected_alpha_positive_cells_from_source_only_audit']
    region = region_lookup(protocol['regionalization']['map_record'], xy)
    keep = opaque & (region >= 0)
    cy, cxy, ccid, cregion = y[keep], xy[keep], cid[keep], region[keep]
    colour = oklab(rgba[keep, :3])
    a, b, d2, offsets = pairs(ccid)
    truth = cy[a] == cy[b]
    scores = [-np.linalg.norm(colour[a]-colour[b], axis=1), (cregion[a] == cregion[b]).astype(np.float64)]
    block = midpoint_blocks(cxy, a, b)
    unique_blocks, block_index = np.unique(block, return_inverse=True)
    plans, records = [], []
    for distance in STRATA:
        which = np.flatnonzero(d2 == distance)
        positives = int(truth[which].sum())
        assert 0 < positives < len(which), ('Unidentifiable stratum', distance)
        method_plans = [auc_plan(truth[which], score[which]) for score in scores]
        plans.append((which, method_plans))
        records.append({'squared_distance_km2': distance, 'distance_km': float(np.sqrt(distance)),
                        'pairs': len(which), 'same_stl_pairs': positives,
                        'different_stl_pairs': len(which)-positives,
                        'auc': {m: weighted_auc(plan, np.ones(len(which))) for m, plan in zip(METHODS, method_plans)}})
    stratum_weights = np.array([r['pairs'] for r in records], np.float64)/len(a)
    for record, weight in zip(records, stratum_weights):
        record['fixed_geometric_weight'] = float(weight)
    point = stratum_weights @ np.array([[r['auc'][m] for m in METHODS] for r in records])
    rng = np.random.default_rng(20261130)
    draws = np.full((200, 2), np.nan)
    invalid = []
    for draw in range(200):
        multiplicity = np.bincount(rng.integers(0, len(unique_blocks), len(unique_blocks)), minlength=len(unique_blocks))
        pair_weights = multiplicity[block_index]
        values = np.array([[weighted_auc(p, pair_weights[which]) for p in pp] for which, pp in plans])
        if np.isfinite(values).all():
            draws[draw] = stratum_weights @ values
        else:
            invalid.append(draw)
    valid = np.isfinite(draws).all(axis=1)
    intervals = np.percentile(draws[valid], [2.5, 97.5], axis=0).T if valid.sum() >= 190 else [None, None]
    result_rows = [{'method': m, 'auc': float(value), 'ci95': None if ci is None else np.asarray(ci).tolist()}
                   for m, value, ci in zip(METHODS, point, intervals)]
    arrays = OUT / 'spatial_recovery_arrays.npz'
    np.savez_compressed(arrays, historical_cell_id=cid, historical_stl=y, historical_image_count=count,
                        historical_xy=xy, common_support=keep, historical_rgba=rgba, historical_pixel_row_col=pixels,
                        historical_region_id=region, cohort_cell_id=ccid, cohort_stl=cy, cohort_xy=cxy,
                        cohort_displayed_oklab=colour, cohort_region_id=cregion,
                        pair_a=a, pair_b=b, pair_squared_distance_km2=d2, pair_same_stl=truth,
                        pair_midpoint_block=block, pair_visual_similarity=scores[0], pair_region_similarity=scores[1],
                        bootstrap_auc=draws, fixed_stratum_weights=stratum_weights, strata=np.asarray(STRATA),
                        methods=np.asarray(METHODS), categories=np.asarray(historical['categories']))
    result = {
        'complete': True, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'model': MODEL, 'results': result_rows, 'chance_auc': .5, 'pair_count': len(a),
        'cohort': {'cells': len(ccid), 'historical_cells': len(cid), 'excluded_cells': int((~keep).sum()),
                   'alpha_positive_cells': int(opaque.sum()), 'transparent_cells': int((~opaque).sum()),
                   'region_supported_historical_cells': int((region >= 0).sum()),
                   'alpha_positive_but_region_unsupported': int((opaque & (region < 0)).sum()),
                   'images_in_retained_historical_cells': int(count[keep].sum()),
                   'categories_retained': int(np.count_nonzero(np.bincount(cy, minlength=39))),
                   'original_category_cells': dict(zip(historical['categories'], np.bincount(y, minlength=39).tolist())),
                   'retained_category_cells': dict(zip(historical['categories'], np.bincount(cy, minlength=39).tolist())),
                   'retained_alpha_range': [int(rgba[keep, 3].min()), int(rgba[keep, 3].max())]},
        'same_stl_pair_count': int(truth.sum()), 'different_stl_pair_count': int((~truth).sum()),
        'per_stratum': records, 'offsets_dx_dy_squared_distance': offsets,
        'bootstrap': {'requested_draws': 200, 'valid_draws': int(valid.sum()), 'invalid_draw_indices': invalid,
                      'midpoint_blocks_10km': len(unique_blocks), 'seed': 20261130,
                      'descriptive_conditional_intervals_only': True},
        'protocol': source(PROTOCOL), 'code': source(Path(__file__)), 'battery': source(BATTERY),
        'sources': {**protocol['sources'], 'visual_character': protocol['visual_character']['source'],
                    'historical_cohort': protocol['cohort']['source'],
                    'historical_cohort_receipt': protocol['cohort']['source_receipt']},
        'qualifications': protocol['qualifications'] + [protocol['uncertainty']['limitations']],
        'arrays': source(arrays), 'seconds': time.time()-started,
        'peak_rss_MiB': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    }
    save(RESULTS, result, exclusive=True)
    print(json.dumps({'complete': True, 'results': result_rows, 'cells': len(ccid), 'pairs': len(a),
                      'seconds': result['seconds'], 'peak_rss_MiB': result['peak_rss_MiB']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['freeze', 'battery', 'run'])
    args = parser.parse_args()
    {'freeze': freeze, 'battery': battery, 'run': run}[args.mode]()
