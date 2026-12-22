#!/usr/bin/env python3
"""Frozen, bounded STL label prediction from the released current region maps.

No landscape-model or region fitting. Run freeze, battery, independent review,
then run. The historical cohort is reconstructed from coordinate columns only.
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

ROOT = Path(__file__).resolve().parents[2]
OUT = Path('/media/jubooz/Data_2/map_exports_20261130/quantitative_analysis')
OLD = ROOT / 'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925'
STL = OLD / 'external_evidence/stl_types'
MANIFEST = ROOT / 'graph_pipeline/outputs_v2_vitl_exterior_v1_geometry/manifest.parquet'
MAPS = ROOT / 'v2_data/cloudflare_main_v2_20261008/atlas/region_explorer'
MODEL = '9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'
MAP_IDS = ['national/gaussian_00001', 'national/adaptive_00030']
CUTS = [20, 39, 200]
PROTOCOL = OUT / 'current_region_protocol.json'
BATTERY = OUT / 'current_region_battery.json'
RESULTS = OUT / 'current_region_stl_results.json'
C = 39
W, H, E0, N0 = 351, 228, 2483000, 1072000


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def array_sha(a):
    a = np.ascontiguousarray(a)
    h = hashlib.sha256(str((a.dtype.str, a.shape)).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def save(path, data, exclusive=False):
    with Path(path).open('x' if exclusive else 'w') as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write('\n')


def source(path):
    return {'path': str(path), 'sha256': sha(path), 'bytes': path.stat().st_size}


def freeze():
    OUT.mkdir(parents=True, exist_ok=True)
    index = json.loads((MAPS / 'index.json').read_text())
    records = [next(r for r in index['maps'] if r['id'] == k) for k in MAP_IDS]
    assert all(r['model'] == MODEL and r['delivery_verified'] for r in records)
    protocol = {
        'schema': 'current-region-stl-label-prediction-v1',
        'frozen_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'fixed before any current region label-prediction outcomes were calculated',
        'model': MODEL, 'raw_axes': 2112,
        'map_ids': MAP_IDS, 'cuts': CUTS, 'configuration_count': 6,
        'primary_metric': 'balanced accuracy, macro-average recall over the 39 STL categories',
        'classifier': 'For each fold and region, choose the most frequent training-cell STL category. Ties use the lowest lexical-category index. Unseen regions use the overall training-cell majority, with the same tie rule.',
        'fitting_weight': 'one vote per evaluation cell; no class reweighting or hyperparameter selection',
        'baselines': ['uniform-category expected balanced accuracy 1/39', 'training-only 16-neighbour geographic majority vote; historical scipy cKDTree and lowest-category tie rule'],
        'cohort': {'historical_cells': 23991, 'historical_image_count': 14324246,
                   'historical_10km_blocks': 475, 'minimum_images_per_1km_cell': 20,
                   'require_exact_category_cell_counts': True,
                   'require_exact_category_image_counts': True,
                   'require_all_39_categories_in_evaluation': True},
        'coordinate_reconstruction': 'Read only original float64 easting/northing columns; 1km floor bins with origin (2483000,1072000), shape (228,351). Historical fields receipt admits all 15,902,406 manifest rows. Require exact saved category counts and image totals before evaluation.',
        'region_lookup': 'Evaluate each historical 1km cell centre in the released 500m half-open region lattice by floor((coordinate-origin)/500). A 1km centre is on the 500m grid intersection, so the northeast subcell is selected consistently. This is centre membership, not modal membership over the footprint.',
        'folds': {'count': 5, 'block_m': 10000, 'seed': 20260927,
                  'algorithm': 'Sort unique floor(easting/10000)*100000+floor(northing/10000) block IDs; permute indices with numpy default_rng(seed); assign f[perm]=arange(number of blocks)%5.',
                  'restriction': 'Compute original full-cohort folds first; retain them if the supported cohort must be restricted.'},
        'support_rule': 'Compare all six configurations on the intersection of map-supported historical cells. Report each map support, exclusions, fold coverage and changed category counts. Never silently claim the old full cohort if cells are removed.',
        'uncertainty': {'replicates': 200, 'block_m': 5000, 'seed': 20261130,
                        'interval': '2.5th and 97.5th percentile of paired resampling of unique 5km blocks with replacement, using fixed out-of-fold predictions; omit classes absent from a resampled population when computing its macro recall.',
                        'paired_differences': ['region accuracy minus 1/39', 'region accuracy minus geographic-vote accuracy'],
                        'limitation': 'Conditional intervals for fixed fitted maps and out-of-fold predictions. No refitting within bootstrap; not simultaneous or selection-adjusted intervals.'},
        'qualifications': [
            'Conditional/transductive STL label prediction: full-corpus region fitting already used the held-out locations\' visual features; only STL classifier labels are held out.',
            'This is not end-to-end unseen-geography generalization and is not a test of current image clusters.',
            'The original evaluation population uses at least 20 historical image rows per cell; the current field was fitted with capture weighting. These are distinct units.',
            'STL is a convergent reference with 38 types plus lake fill. It is not perceptual ground truth.',
            'Chance is a random-category expectation, not a spatially constrained null. The geographic baseline is essential.',
            'The current national region membership lattice is 500m. City maps have a different 50m lattice.',
            'No configuration will be selected or omitted on the basis of prediction outcomes.'
        ],
        'sources': {'historical_tests': source(STL / 'tests.json'),
                    'historical_sweep': source(STL / 'sweep.json'),
                    'fields_receipt': source(OLD / 'spatial_regions/fields_complete.json'),
                    'current_index': source(MAPS / 'index.json'),
                    'historical_test_code': source(ROOT / 'scripts/one_off/external_evidence_tests.py'),
                    'current_map_records': records},
        'coordinate_source': {'path': str(MANIFEST), 'bytes': MANIFEST.stat().st_size,
                              'hash_scope': 'Run records SHA256 of the exact decoded float64 coordinate columns plus Parquet footer, avoiding an unnecessary full-file scan.'},
        'implementation': source(Path(__file__)),
        'expected_resources': 'CPU only; coordinate batches of 131072 rows; less than 1 GiB resident memory; no model fits or raw feature reads.'
    }
    save(PROTOCOL, protocol, exclusive=True)
    print(json.dumps({'protocol': str(PROTOCOL), 'sha256': sha(PROTOCOL)}), flush=True)


def blocks(xy, width):
    return (np.floor(xy[:, 0] / width).astype(np.int64) * 100000
            + np.floor(xy[:, 1] / width).astype(np.int64))


def folds_for(block_ids, seed=20260927, nfold=5):
    unique = np.unique(block_ids)
    order = np.random.default_rng(seed).permutation(len(unique))
    fold = np.empty(len(unique), np.int8)
    fold[order] = np.arange(len(unique)) % nfold
    return fold[np.searchsorted(unique, block_ids)]


def region_predict(train_regions, train_y, test_regions, k, classes):
    # No test labels are accepted by this function.
    counts = np.bincount(train_regions * classes + train_y,
                         minlength=k * classes).reshape(k, classes)
    seen = counts.sum(axis=1) > 0
    lookup = counts.argmax(axis=1)
    majority = np.bincount(train_y, minlength=classes).argmax()
    lookup[~seen] = majority
    return lookup[test_regions], ~seen[test_regions], counts


def geographic_predict(train_xy, train_y, test_xy, classes, neighbours=16):
    from scipy.spatial import cKDTree
    assert len(train_y) >= neighbours
    _, indices = cKDTree(train_xy).query(test_xy, k=neighbours)
    votes = train_y[indices]
    return np.array([np.bincount(v, minlength=classes).argmax() for v in votes], np.int16)


def accuracy(y, pred, classes=C, weights=None):
    denom = np.bincount(y, weights=weights, minlength=classes)
    hit = y == pred
    numerator = np.bincount(y[hit], weights=None if weights is None else weights[hit], minlength=classes)
    present = denom > 0
    return float(np.mean(numerator[present] / denom[present]))


def geo_cv(xy, y, fold):
    pred = np.empty(len(y), np.int16)
    for f in range(5):
        te = fold == f
        pred[te] = geographic_predict(xy[~te], y[~te], xy[te], C)
    return pred


def bootstrap(y, predictions, xy, replicates=200, seed=20261130, classes=C):
    unique, inv = np.unique(blocks(xy, 5000), return_inverse=True)
    totals = np.bincount(inv * classes + y, minlength=len(unique) * classes).reshape(len(unique), classes)
    correct = []
    for pred in predictions:
        hit = pred == y
        correct.append(np.bincount((inv * classes + y)[hit], minlength=len(unique) * classes).reshape(len(unique), classes))
    correct = np.asarray(correct, np.float64)
    values = np.empty((replicates, len(predictions)), np.float64)
    missing = []
    rng = np.random.default_rng(seed)
    for b in range(replicates):
        weights = np.bincount(rng.integers(0, len(unique), len(unique)), minlength=len(unique))
        den = weights @ totals
        present = den > 0
        hits = np.einsum('b,pbc->pc', weights, correct)
        values[b] = (hits[:, present] / den[present]).mean(axis=1)
        missing.append(int((~present).sum()))
    return values, {'blocks': len(unique), 'replicates': replicates,
                    'replicates_missing_any_category': int(np.count_nonzero(missing)),
                    'max_categories_missing': max(missing)}


def decode_map(record):
    path = MAPS / record['file']
    assert sha(path) == record['sha256']
    raw = gzip.decompress(path.read_bytes())
    header = np.frombuffer(raw, '<u4', count=4)
    magic, n, ncuts, max_k = map(int, header)
    assert (magic, ncuts, max_k) == (0x31584552, 199, 200)
    assert n == record['cells'] and record['cuts'] == [2, 200]
    prefix_size = 16 + 6 * n + 2 * ncuts * max_k
    assert hashlib.sha256(raw[:prefix_size]).hexdigest() == record['checks']['hierarchy_prefix_sha256']
    assert len(raw) == prefix_size + 3 * sum(range(2, 201))
    cell = np.frombuffer(raw, '<u4', count=n, offset=16)
    fine = np.frombuffer(raw, '<u2', count=n, offset=16 + 4 * n)
    mapping = np.frombuffer(raw, '<u2', count=ncuts * max_k, offset=16 + 6 * n).reshape(ncuts, max_k)
    assert np.all(cell[1:] > cell[:-1]) and int(cell[-1]) < record['width'] * record['height']
    assert fine.max() < max_k and np.array_equal(mapping[-1], np.arange(200))
    assert record['model'] == MODEL and record['delivery_verified']
    for k in CUTS:
        assert mapping[k - 2].max() < k
    return cell, fine, mapping


def reconstruct_cohort():
    import pyarrow.parquet as pq
    tests = json.loads((STL / 'tests.json').read_text())
    receipt = json.loads((OLD / 'spatial_regions/fields_complete.json').read_text())
    before = MANIFEST.stat()
    pf = pq.ParquetFile(MANIFEST)
    assert pf.metadata.num_rows == receipt['images'] == 15902406
    hashes = [hashlib.sha256(), hashlib.sha256()]
    counts = np.zeros(H * W, np.int64)
    rows = 0
    for batch in pf.iter_batches(batch_size=131072, columns=['lv95_easting', 'lv95_northing'], use_threads=False):
        x, y = [np.asarray(batch.column(i), dtype='<f8') for i in range(2)]
        assert np.isfinite(x).all() and np.isfinite(y).all()
        for h, col in zip(hashes, (x, y)):
            h.update(col.tobytes())
        # Match the original floor(x / 1000) - origin_km convention exactly.
        ix = np.floor(x / 1000).astype(np.int64) - E0 // 1000
        iy = np.floor(y / 1000).astype(np.int64) - N0 // 1000
        assert ((ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)).all()
        counts += np.bincount(iy * W + ix, minlength=H * W)
        rows += len(x)
    assert rows == counts.sum() == receipt['images']
    with MANIFEST.open('rb') as f:
        f.seek(-8, 2)
        tail = f.read(8)
        assert tail[-4:] == b'PAR1'
        nfooter = int.from_bytes(tail[:4], 'little')
        f.seek(-8 - nfooter, 2)
        footer_sha = hashlib.sha256(f.read(nfooter + 8)).hexdigest()
    after = MANIFEST.stat()
    assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
    with np.load(STL / 'membership.npz', allow_pickle=True) as z:
        bits = z['cell_bits']
        categories = [str(c) for c in z['categories']]
        assert (int(z['H']), int(z['W'])) == (H, W)
    assert categories == tests['categories'] and len(categories) == C
    covered = ((bits >> np.uint64(63)) & np.uint64(1)).astype(bool)
    cid = np.flatnonzero((counts >= 20) & covered)
    membership = np.stack([((bits[cid] >> np.uint64(k)) & np.uint64(1)) for k in range(C)], axis=1)
    assert np.all(membership.sum(axis=1) == 1)
    y = membership.argmax(axis=1).astype(np.int16)
    xy = np.c_[E0 + (cid % W + .5) * 1000, N0 + (cid // W + .5) * 1000]
    b10 = blocks(xy, 10000)
    fold = folds_for(b10)
    assert len(cid) == tests['cells'] == 23991
    assert int(counts[cid].sum()) == tests['images_in_cells'] == 14324246
    assert len(np.unique(b10)) == tests['blocks_10km'] == 475
    assert np.array_equal(np.bincount(y, minlength=C), tests['category_cells'])
    assert np.array_equal(np.bincount(y, weights=counts[cid], minlength=C), tests['category_images'])
    # sweep() did not filter score-finiteness, whereas tests() did; all 20 1km
    # sweep configurations have the same cohort size as tests(). Thus restoring
    # this fully matched cohort needs no old score-store scan.
    sweep = json.loads((STL / 'sweep.json').read_text())
    assert all(r['cells'] == len(cid) for r in sweep['matched'].values() if r['store'].startswith('ladder_'))
    return cid, counts[cid], y, xy, fold, categories, {
        'path': str(MANIFEST), 'rows': rows, 'bytes': before.st_size,
        'mtime_ns': before.st_mtime_ns, 'parquet_footer_sha256': footer_sha,
        'decoded_float64_columns_sha256': dict(zip(['lv95_easting', 'lv95_northing'], [h.hexdigest() for h in hashes])),
        'historical_cell_bits_array_sha256': array_sha(bits),
        'cell_counts_array_sha256': array_sha(counts),
        'cohort_cell_ids_sha256': array_sha(cid),
        'cohort_folds_sha256': array_sha(fold),
        'all_historical_cohort_checks_passed': True
    }


def battery():
    p = json.loads(PROTOCOL.read_text())
    assert p['implementation']['sha256'] == sha(Path(__file__))
    checks = []
    tr = np.array([0, 0, 1, 1, 1]); y = np.array([1, 1, 0, 0, 1]); te = np.array([0, 1, 2])
    pred, unseen, counts = region_predict(tr, y, te, 3, 2)
    assert pred.tolist() == [1, 0, 1] and unseen.tolist() == [False, False, True]
    assert counts.sum() == len(y)
    checks.append('known region-majority answer and unseen-region training-majority fallback')
    pred, _, _ = region_predict(np.array([0, 0]), np.array([1, 0]), np.array([0, 1]), 2, 2)
    assert pred.tolist() == [0, 0]
    checks.append('region and global-majority ties choose lowest category')
    # Mutating labels outside the training fold cannot alter its predictions.
    labels = np.array([0, 0, 1, 1, 0, 1]); reg = np.array([0, 0, 1, 1, 0, 1]); train = np.array([True] * 4 + [False] * 2)
    a = region_predict(reg[train], labels[train], reg[~train], 2, 2)[0]
    labels[~train] = 1 - labels[~train]
    b = region_predict(reg[train], labels[train], reg[~train], 2, 2)[0]
    assert np.array_equal(a, b) and a.tolist() == [0, 1]
    checks.append('held-out labels cannot influence fold predictions')
    assert accuracy(np.array([0, 0, 0, 1]), np.array([0, 0, 0, 0]), 2) == .5
    checks.append('balanced accuracy is equal-class recall, not overall accuracy')
    pts = np.c_[np.arange(20), np.zeros(20)]
    gp = geographic_predict(pts, np.array([0] * 8 + [1] * 12), np.array([[7.5, 0]]), 2)
    assert gp.tolist() == [0]
    checks.append('16-neighbour geographic vote with exact 8/8 tie')
    f = folds_for(np.repeat(np.arange(10), 3))
    assert all(len(set(f[3*i:3*i+3])) == 1 for i in range(10)) and np.array_equal(np.bincount(f), [6] * 5)
    checks.append('spatial blocks never cross folds and fold assignment is balanced')
    yp = np.array([0, 1] * 10); bp = np.c_[np.arange(20) * 5000, np.zeros(20)]
    bs, _ = bootstrap(yp, [yp, 1 - yp], bp, 20, classes=2)
    assert np.array_equal(bs, np.tile([1., 0.], (20, 1)))
    checks.append('paired block bootstrap preserves perfect/wrong known answers')
    # Geometric convention at the 1km centre: select the northeast 500m subcell.
    xy = np.array([[E0 + 500., N0 + 500.]])
    assert np.floor((xy[0] - [E0, N0]) / 500).astype(int).tolist() == [1, 1]
    checks.append('documented centre-on-grid-boundary lookup convention')
    save(BATTERY, {'complete': True, 'checks': checks, 'count': len(checks),
                   'code_sha256': sha(Path(__file__)), 'protocol_sha256': sha(PROTOCOL)})
    print(json.dumps({'battery': str(BATTERY), 'passed': len(checks)}), flush=True)


def run():
    t0 = time.time()
    protocol = json.loads(PROTOCOL.read_text())
    battery_receipt = json.loads(BATTERY.read_text())
    assert protocol['implementation']['sha256'] == battery_receipt['code_sha256'] == sha(Path(__file__))
    assert battery_receipt['complete'] and battery_receipt['protocol_sha256'] == sha(PROTOCOL)
    assert protocol['map_ids'] == MAP_IDS and protocol['cuts'] == CUTS and protocol['model'] == MODEL
    assert not RESULTS.exists(), 'Refuse to overwrite existing results.'
    for key in ('historical_tests', 'historical_sweep', 'fields_receipt', 'current_index', 'historical_test_code'):
        assert sha(protocol['sources'][key]['path']) == protocol['sources'][key]['sha256']
    cid, cn, y, xy, fold, categories, provenance = reconstruct_cohort()
    print('Historical cohort recovered exactly:', len(cid), 'cells', flush=True)
    full_geo = geo_cv(xy, y, fold)
    old = json.loads((STL / 'tests.json').read_text())
    original_geo_accuracy = accuracy(y, full_geo)
    assert abs(original_geo_accuracy - old['q2']['spatial_vote_balanced_accuracy']) < 1e-12, ('Historical spatial baseline mismatch', original_geo_accuracy)
    map_labels = {}
    support = []
    for record in protocol['sources']['current_map_records']:
        assert record['bounds'] == [float(E0), float(N0), float(E0 + W * 1000), float(N0 + H * 1000)]
        assert (record['width'], record['height'], record['analysis_spacing_m']) == (W * 2, H * 2, 500.)
        cells, fine, mapping = decode_map(record)
        ix = np.floor((xy[:, 0] - E0) / 500).astype(np.int64)
        iy = np.floor((xy[:, 1] - N0) / 500).astype(np.int64)
        lookup = iy * record['width'] + ix
        pos = np.searchsorted(cells, lookup)
        ok = (pos < len(cells)) & (cells[np.minimum(pos, len(cells) - 1)] == lookup)
        support.append({'map': record['id'], 'supported_historical_cells': int(ok.sum()),
                        'unsupported_historical_cells': int((~ok).sum()),
                        'support_fraction': float(ok.mean()),
                        'fold_supported_counts': [int((ok & (fold == f)).sum()) for f in range(5)]})
        for k in CUTS:
            label = np.full(len(cid), -1, np.int16)
            label[ok] = mapping[k - 2, fine[pos[ok]]]
            map_labels[f'{record["id"]}|K={k}'] = label
    common = np.logical_and.reduce([v >= 0 for v in map_labels.values()])
    assert np.bincount(y[common], minlength=C).min() > 0
    ey, exy, efold = y[common], xy[common], fold[common]
    geo = full_geo if common.all() else geo_cv(exy, ey, efold)
    predictions = [geo]
    rows = []
    for name, label in map_labels.items():
        labels = label[common]
        k = int(name.split('K=')[1])
        pred = np.empty(len(ey), np.int16)
        unseen = np.zeros(len(ey), bool)
        fold_details = []
        for f in range(5):
            te = efold == f
            pred[te], unseen[te], counts = region_predict(labels[~te], ey[~te], labels[te], k, C)
            fold_details.append({'fold': f, 'train_cells': int((~te).sum()), 'test_cells': int(te.sum()),
                                 'train_regions': int(np.count_nonzero(counts.sum(axis=1))),
                                 'unseen_region_test_cells': int(unseen[te].sum()),
                                 'test_categories': int(np.count_nonzero(np.bincount(ey[te], minlength=C))),
                                 'balanced_accuracy': accuracy(ey[te], pred[te])})
        predictions.append(pred)
        rows.append({'configuration': name, 'map': name.split('|')[0], 'K': k,
                     'cells': len(ey), 'balanced_accuracy': accuracy(ey, pred),
                     'unseen_region_cells': int(unseen.sum()), 'unseen_region_fraction': float(unseen.mean()),
                     'per_category_recall': dict(zip(categories, (np.bincount(ey[pred == ey], minlength=C) / np.bincount(ey, minlength=C)).tolist())),
                     'folds': fold_details})
    boot_values, boot_info = bootstrap(ey, predictions, exy)
    def ci(a):
        return np.percentile(a, [2.5, 97.5]).tolist()
    geo_accuracy = accuracy(ey, geo)
    for i, row in enumerate(rows, 1):
        row.update(balanced_accuracy_ci95=ci(boot_values[:, i]),
                   difference_from_chance=row['balanced_accuracy'] - 1/C,
                   difference_from_chance_ci95=ci(boot_values[:, i] - 1/C),
                   difference_from_geographic_vote=row['balanced_accuracy'] - geo_accuracy,
                   difference_from_geographic_vote_ci95=ci(boot_values[:, i] - boot_values[:, 0]))
    arrays = OUT / 'current_region_stl_predictions.npz'
    np.savez_compressed(arrays, historical_cell_id=cid, historical_image_count=cn, historical_stl=y,
                        historical_fold=fold, historical_xy=xy, common_support=common,
                        predictions=np.asarray(predictions, np.int16),
                        configurations=np.asarray(['geographic_16neighbour_vote'] + list(map_labels)),
                        common_region_labels=np.stack([v[common] for v in map_labels.values()]),
                        bootstrap_balanced_accuracies=boot_values)
    result = {'complete': True, 'model': MODEL, 'raw_axes': 2112,
              'created_utc': datetime.now(timezone.utc).isoformat(),
              'protocol': source(PROTOCOL), 'code': source(Path(__file__)), 'battery': source(BATTERY),
              'sources': protocol['sources'], 'reconstructed_coordinate_provenance': provenance,
              'original_cohort': {'cells': len(cid), 'images': int(cn.sum()), 'blocks_10km': len(np.unique(blocks(xy, 10000))),
                                  'category_cells': dict(zip(categories, np.bincount(y, minlength=C).tolist())),
                                  'spatial_baseline_reproduced_exactly': True,
                                  'spatial_vote_balanced_accuracy': original_geo_accuracy},
              'evaluation_cohort': {'cells': int(common.sum()), 'excluded_cells': int((~common).sum()),
                                    'same_as_historical': bool(common.all()), 'images': int(cn[common].sum()),
                                    'blocks_10km': len(np.unique(blocks(exy, 10000))),
                                    'category_cells': dict(zip(categories, np.bincount(ey, minlength=C).tolist())),
                                    'original_fold_counts': np.bincount(fold, minlength=5).tolist(),
                                    'evaluation_fold_counts': np.bincount(efold, minlength=5).tolist()},
              'map_support': support, 'results': rows,
              'baseline': {'geographic_vote_balanced_accuracy': geo_accuracy,
                           'geographic_vote_ci95': ci(boot_values[:, 0]), 'chance_balanced_accuracy': 1/C},
              'bootstrap': boot_info, 'qualifications': protocol['qualifications'],
              'predictions': source(arrays),
              'seconds': time.time() - t0, 'peak_rss_MiB': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
    save(RESULTS, result, exclusive=True)
    print(json.dumps({'complete': True, 'path': str(RESULTS), 'seconds': result['seconds'],
                      'peak_rss_MiB': result['peak_rss_MiB'], 'evaluation_cells': int(common.sum()),
                      'balanced_accuracies': [r['balanced_accuracy'] for r in rows]}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['freeze', 'battery', 'run'])
    args = parser.parse_args()
    {'freeze': freeze, 'battery': battery, 'run': run}[args.mode]()
