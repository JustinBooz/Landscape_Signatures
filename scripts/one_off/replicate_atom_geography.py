#!/usr/bin/env python
"""Replicated geographic contrasts on a frozen bounded spatial design.

Numerical agreement is not a semantic landscape label. See the registered contract.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import time
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / 'graph_pipeline/outputs_v2_7b/landscape_content_separation_20260923/geographic_replication'
SPEC = REPO / 'v2/atom_geographic_replication_prereg.md'
BANDS = [(1000., 5000.), (5000., 20000.), (20000., 80000.)]
SEED = 20260923


def identity(path):
    p = Path(path)
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return {'path': str(p.resolve()), 'bytes': p.stat().st_size, 'sha256': h.hexdigest()}


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def hash64(*values):
    key = '|'.join(str(v) for v in values).encode('ascii')
    return int.from_bytes(hashlib.sha256(key).digest()[:8], 'little')


def designed_pairs(cell_ids, xy, diagonals, lower, upper, seed=SEED,
                   anchors_per_radius=4, neighbors_per_anchor=8, cap=16):
    """At most 128 band-specific candidates per center; no all-pairs distances.

    Returned indices address input rows. Each represented center gets equal total
    weight; each of its selected neighbors gets an equal share of that weight.
    """
    ids = np.asarray(cell_ids, np.int64)
    xy = np.asarray(xy, np.float64)
    diagonal = np.asarray(diagonals, np.float64)
    assert len(np.unique(ids)) == len(ids)
    assert xy.shape == (len(ids), 2) and diagonal.shape == (len(ids),)
    assert 0 < lower < upper and cap > 0
    good = np.isfinite(xy).all(axis=1) & np.isfinite(diagonal) & (diagonal >= 0) & (diagonal <= lower)
    base = np.flatnonzero(good)
    centers, neighbors, counts, distances = [], [], [], []
    candidates_total = 0
    capped_centers = 0
    if len(base) >= 2:
        tree = cKDTree(xy[base])
        radii = lower * (upper / lower) ** np.array([.125, .375, .625, .875])
        k = min(neighbors_per_anchor, len(base))
        for p in base:
            phase = hash64(seed, int(ids[p]), 'phase') / 2**64 * 2 * math.pi
            anchors = []
            for radius_id, radius in enumerate(radii):
                angles = phase + np.arange(anchors_per_radius) * 2 * math.pi / anchors_per_radius + radius_id * math.pi / 8
                anchors.extend(xy[p] + radius * np.column_stack([np.cos(angles), np.sin(angles)]))
            _, nearest = tree.query(np.asarray(anchors), k=k, workers=1)
            q = base[np.unique(nearest)]
            dd = np.linalg.norm(xy[q] - xy[p], axis=1)
            keep = (q != p) & (dd >= lower) & (dd < upper)
            q, dd = q[keep], dd[keep]
            candidates_total += len(q)
            capped_centers += int(len(q) > cap)
            order = sorted(range(len(q)), key=lambda z: (hash64(seed, int(ids[p]), int(ids[q[z]])), int(ids[q[z]])))[:cap]
            if not order:
                continue
            selected = q[order]
            centers.extend([p] * len(selected))
            neighbors.extend(selected.tolist())
            counts.extend([len(selected)] * len(selected))
            distances.extend(dd[order].tolist())
    represented = len(set(centers))
    weight = 1 / (represented * np.asarray(counts, np.float64)) if represented else np.empty(0, np.float64)
    result = {'center': np.asarray(centers, np.int32), 'neighbor': np.asarray(neighbors, np.int32),
              'weight': weight, 'distance_m': np.asarray(distances, np.float64)}
    summary = {'input_cells': len(ids), 'resolution_eligible_cells': int(good.sum()),
               'represented_centers': represented, 'centers_without_designed_candidates': int(good.sum()) - represented,
               'directed_pairs': len(centers), 'filtered_candidates': candidates_total,
               'centers_with_more_than_cap_candidates': capped_centers,
               'candidate_bound_per_center': 4 * anchors_per_radius * neighbors_per_anchor,
               'neighbors_cap': cap, 'band_m': [lower, upper], 'seed': seed,
               'estimand': 'Equal represented centers, then equal selected neighbors; frozen designed pairs, not all possible band pairs.'}
    if represented:
        assert abs(weight.sum() - 1) < 1e-12
        totals = np.bincount(result['center'], weights=weight, minlength=len(ids))
        assert np.allclose(totals[totals > 0], 1 / represented, atol=1e-14)
        assert np.all((result['distance_m'] >= lower) & (result['distance_m'] < upper))
        summary['distance_quantiles_m'] = np.quantile(result['distance_m'], [0, .25, .5, .75, 1]).tolist()
    return result, summary


def contrast_statistics(A, B, pairs, atom_block=256, pair_block=2048, rows_A=None, rows_B=None):
    """Weighted signed cross-contrast moments, accumulated in float64."""
    assert A.ndim == B.ndim == 2 and A.shape[1] == B.shape[1]
    if rows_A is None:
        rows_A = np.arange(len(A))
    if rows_B is None:
        rows_B = np.arange(len(B))
    assert len(rows_A) == len(rows_B)
    m = A.shape[1]
    p, q, w = [np.asarray(pairs[k]) for k in ['center', 'neighbor', 'weight']]
    assert len(p) == len(q) == len(w)
    if not len(p):
        return {k: np.full(m, np.nan) for k in ['G', 'energy_A', 'energy_B', 'agreement']}
    assert p.min() >= 0 and q.min() >= 0 and p.max() < len(rows_A) and q.max() < len(rows_A)
    assert np.isfinite(w).all() and (w > 0).all() and abs(w.sum() - 1) < 1e-10
    out = {k: np.zeros(m, np.float64) for k in ['G', 'energy_A', 'energy_B']}
    for a in range(0, m, atom_block):
        z = slice(a, min(a + atom_block, m))
        for i in range(0, len(p), pair_block):
            s = slice(i, min(i + pair_block, len(p)))
            da = np.asarray(A[rows_A[p[s]], z], np.float64) - np.asarray(A[rows_A[q[s]], z], np.float64)
            db = np.asarray(B[rows_B[p[s]], z], np.float64) - np.asarray(B[rows_B[q[s]], z], np.float64)
            assert np.isfinite(da).all() and np.isfinite(db).all(), 'Missing field entered a supported pair'
            weights = .5 * w[s, None]
            out['G'][z] += np.sum(weights * da * db, axis=0)
            out['energy_A'][z] += np.sum(weights * da * da, axis=0)
            out['energy_B'][z] += np.sum(weights * db * db, axis=0)
    den = np.sqrt(out['energy_A'] * out['energy_B'])
    out['agreement'] = np.divide(out['G'], den, out=np.full(m, np.nan), where=den > 0)
    finite = np.isfinite(out['agreement'])
    assert np.all(np.abs(out['agreement'][finite]) <= 1 + 1e-10), 'Cauchy-Schwarz violated'
    out['agreement'][finite] = np.clip(out['agreement'][finite], -1, 1)
    return out


def verify_products(receipt_path):
    r = json.loads(Path(receipt_path).read_text())
    for item in r['outputs']:
        actual = identity(item['path'])
        assert actual['sha256'] == item['sha256'] and actual['bytes'] == item['bytes'], f'Input drift: {item["path"]}'
    return r


def generation_key(*paths):
    return hashlib.sha256(json.dumps([identity(p) for p in paths], sort_keys=True).encode()).hexdigest()


def prepare_pairs():
    metadata = ROOT / 'metadata'
    verify_products(metadata / 'complete.json')
    cert = json.loads((ROOT / 'estimator_certificate.json').read_text())
    assert cert['script'] == identity(__file__) and cert['registration'] == identity(SPEC)
    key = generation_key(__file__, SPEC, metadata / 'complete.json')
    destination = ROOT / 'pairs'
    destination.mkdir(exist_ok=True)
    complete = destination / 'complete.json'
    if complete.exists():
        old = verify_products(complete)
        assert old['key'] == key
        print('Pair design already complete', flush=True)
        return
    cells = pd.read_parquet(metadata / 'cells.parquet').sort_values('cell_index').reset_index(drop=True)
    groups = pd.read_parquet(metadata / 'groups.parquet')
    records, products = [], []
    for season in range(4):
        support = groups[groups.season == season].pivot(index='cell_index', columns='half', values='n_creators').fillna(0)
        minimum = support.reindex(columns=[0, 1], fill_value=0).min(axis=1)
        for threshold in [1, 2, 3]:
            selected = minimum[minimum >= threshold].index.to_numpy(np.int32)
            c = cells.iloc[selected]
            for band, (lower, upper) in enumerate(BANDS):
                tag = f's{season}-c{threshold}-b{band}'
                result, summary = designed_pairs(c.cell_id.to_numpy(), c[['cx', 'cy']].to_numpy(), c.diag.to_numpy(), lower, upper)
                result['cell_index'] = selected
                target = destination / f'{tag}.npz'
                temporary = target.with_suffix('.tmp.npz')
                np.savez_compressed(temporary, **result)
                temporary.replace(target)
                summary.update(season=season, min_creators_each_half=threshold, band_index=band, path=str(target))
                records.append(summary)
                products.append(identity(target))
                print(json.dumps({k: summary[k] for k in ['season', 'min_creators_each_half', 'band_index', 'represented_centers', 'directed_pairs']}), flush=True)
    sp = destination / 'summary.json'
    atomic_json(sp, {'key': key, 'scope': 'Metadata-only frozen pair design; no atom responses read.', 'comparisons': records})
    products.append(identity(sp))
    atomic_json(complete, {'key': key, 'outputs': products, 'script': identity(__file__), 'registration': identity(SPEC)})


def score_fields(seasons):
    metadata_receipt = ROOT / 'metadata/complete.json'
    verify_products(metadata_receipt)
    expected_metadata = identity(metadata_receipt)
    expected_registration = identity(SPEC)
    pairs_root = ROOT / 'pairs'
    pair_receipt = verify_products(pairs_root / 'complete.json')
    assert pair_receipt['script'] == identity(__file__), 'Pair/estimator code drift'
    assert pair_receipt['registration'] == expected_registration, 'Pair registration drift'
    assert pair_receipt['key'] == generation_key(__file__, SPEC, metadata_receipt), 'Pair metadata generation drift'
    output = ROOT / 'scores'
    output.mkdir(exist_ok=True)
    ncell = len(np.load(ROOT / 'metadata/cell_ids.npy', mmap_mode='r'))
    for season in seasons:
        name = ['DJF', 'MAM', 'JJA', 'SON'][season]
        field_receipt = ROOT / 'fields' / f'{name}.complete.json'
        field_record = verify_products(field_receipt)
        assert field_record['metadata_receipt'] == expected_metadata, 'Field and pair capture metadata differ'
        assert field_record['registration'] == expected_registration, 'Field and pair registrations differ'
        fields = np.load(ROOT / 'fields' / f'{name}.npy', mmap_mode='r')
        group = pd.read_parquet(ROOT / 'fields' / f'{name}.groups.parquet')
        assert group.field_group.is_monotonic_increasing and group.field_group.is_unique
        observed_ids = group.field_group.to_numpy()
        key = generation_key(__file__, SPEC, pairs_root / 'complete.json', field_receipt)
        for threshold in [1, 2, 3]:
            for band in range(3):
                started = time.time()
                tag = f's{season}-c{threshold}-b{band}'
                receipt = output / f'{tag}.complete.json'
                if receipt.exists():
                    old = verify_products(receipt)
                    assert old['key'] == key
                    continue
                with np.load(pairs_root / f'{tag}.npz') as z:
                    pairs = {k: z[k] for k in z.files}
                cc = pairs['cell_index']
                id_A = season * 2 * ncell + cc
                id_B = (season * 2 + 1) * ncell + cc
                row_A = np.searchsorted(observed_ids, id_A)
                row_B = np.searchsorted(observed_ids, id_B)
                assert np.array_equal(observed_ids[row_A], id_A) and np.array_equal(observed_ids[row_B], id_B)
                scores = contrast_statistics(fields, fields, pairs, rows_A=row_A, rows_B=row_B)
                data = pd.DataFrame({'atom': np.arange(fields.shape[1]), **scores})
                data['season'] = name
                data['band_lower_m'], data['band_upper_m'] = BANDS[band]
                data['minimum_creators_each_half'] = threshold
                data['directed_pairs'] = len(pairs['center'])
                data['represented_centers'] = len(np.unique(pairs['center']))
                data['standing'] = 'descriptive replicated geographic response; semantic interpretation unverified'
                target = output / f'{tag}.parquet'
                temp = target.with_suffix('.tmp.parquet')
                data.to_parquet(temp, index=False)
                temp.replace(target)
                atomic_json(receipt, {'key': key, 'outputs': [identity(target)], 'seconds': time.time() - started})
                print(json.dumps({'comparison': tag, 'atoms': len(data), 'seconds': time.time() - started}), flush=True)


def battery():
    checks = []
    def yes(name, condition):
        assert condition, name
        checks.append(name)
    ids = np.arange(9, dtype=np.int64) + 2**60
    xy = np.column_stack([np.arange(9) * 3000., np.zeros(9)])
    pairs, support = designed_pairs(ids, xy, np.ones(9) * 10, 5000, 20000)
    yes('bounded far-band candidates retained', len(pairs['center']) > 0 and support['candidate_bound_per_center'] == 128)
    yes('no self or out-of-band pair', np.all(pairs['center'] != pairs['neighbor']) and np.all((pairs['distance_m'] >= 5000) & (pairs['distance_m'] < 20000)))
    yes('center and neighbor hierarchy sums', np.allclose(np.bincount(pairs['center'], weights=pairs['weight']), 1 / 9))
    p2, _ = designed_pairs(ids, xy, np.ones(9) * 10, 5000, 20000)
    yes('pair design deterministic exact int64 IDs', all(np.array_equal(pairs[k], p2[k]) for k in pairs))
    big, _ = designed_pairs(ids, xy, np.ones(9) * 6000, 5000, 20000)
    yes('coarse cells cannot establish finer structure', len(big['center']) == 0)
    A = np.column_stack([np.arange(9), np.ones(9), np.arange(9) * 1e-10]).astype(float)
    B = A * [2, 3, -1]
    c = contrast_statistics(A, B, pairs)
    yes('repeated positive field', c['G'][0] > 0 and abs(c['agreement'][0] - 1) < 1e-12)
    yes('constant landscape variation unidentified', c['G'][1] == 0 and np.isnan(c['agreement'][1]))
    yes('weak and reversed field preserved', c['G'][2] < 0 and abs(c['agreement'][2] + 1) < 1e-12)
    dense_da = A[pairs['center']] - A[pairs['neighbor']]
    dense_db = B[pairs['center']] - B[pairs['neighbor']]
    oracle = (.5 * pairs['weight'][:, None] * dense_da * dense_db).sum(axis=0)
    yes('independent dense weighted oracle', np.allclose(c['G'], oracle, atol=1e-30))
    other = contrast_statistics(A, B, pairs, atom_block=1, pair_block=3)
    yes('atom and pair batch invariance', all(np.allclose(c[k], other[k], equal_nan=True) for k in c))
    combined = np.concatenate([A, B])
    mapped = contrast_statistics(combined, combined, pairs, rows_A=np.arange(9), rows_B=np.arange(9, 18))
    yes('compact group row mapping retains paired field identity', all(np.allclose(c[k], mapped[k], equal_nan=True) for k in c))
    shifted = contrast_statistics(A + [13, 0, .001], B + [-8, 99, .004], pairs)
    yes('acquisition-wide constant offsets cancel', np.allclose(c['G'], shifted['G'], rtol=1e-7, atol=1e-25))
    winter = contrast_statistics(A, A, pairs)
    summer = contrast_statistics(-A, -A, pairs)
    yes('season reversal retains within-season replication', np.allclose(winter['G'], summer['G']))
    # Identical geography can arise from geography-selective equipment. The numeric
    # statistic must remain positive, rather than pretend it identifies semantics.
    equipment = contrast_statistics(A[:, :1], A[:, :1], pairs)
    yes('geography-selective equipment counterexample remains positive', equipment['G'][0] > 0)
    empty = contrast_statistics(A, B, big)
    yes('no spatial support yields missing effects', all(np.isnan(v).all() for v in empty.values()))
    result = {'status': 'PASS', 'checks': len(checks), 'tests': checks,
              'script': identity(__file__), 'registration': identity(SPEC),
              'scope': 'Numerical spatial design and G calculation only; no uncertainty or semantic certification.'}
    atomic_json(ROOT / 'estimator_certificate.json', result)
    print(json.dumps({'status': 'PASS', 'checks': len(checks)}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['battery', 'pairs', 'score'])
    parser.add_argument('--seasons', nargs='+', type=int, choices=range(4), default=list(range(4)))
    args = parser.parse_args()
    if args.stage == 'battery':
        battery()
    elif args.stage == 'pairs':
        prepare_pairs()
    else:
        score_fields(args.seasons)
