"""Independent finite Package A checks; does not import its preparation/metrics code."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq

ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/national_network_conditioning_20261230')


def write(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def preparation(root=ROOT):
    started = time.monotonic()
    out = root / 'package_a_20261231'
    prep = out / 'preparation'
    anchors = pq.read_table(prep / 'anchors.parquet').to_pandas()
    catalog = pq.read_table(root / 'catalog/catalog.parquet', columns=[
        'capture_id', 'capture_track', 'group_id', 'complete_four_supported', 'source_code']).to_pandas()
    identity = pq.read_table(root / 'identity/national_identity.parquet', columns=[
        'capture_id', 'donor_fit_eligible', 'identity_has_protected_test',
        'group_has_protected_test', 'identity_representative_capture_id']).to_pandas()
    ids = catalog.capture_id.to_numpy()
    assert np.array_equal(ids, identity.capture_id.to_numpy())

    def rows(wanted):
        wanted = np.asarray(wanted, dtype=np.int64)
        row = np.searchsorted(ids, wanted)
        assert np.all(row < len(ids)) and np.array_equal(ids[row], wanted)
        return row

    ar = rows(anchors.capture_id)
    assert anchors.capture_id.is_unique
    assert len(anchors) <= 1024
    assert np.all(catalog.complete_four_supported.to_numpy()[ar])
    assert np.all(catalog.capture_track.to_numpy()[ar] != 3)
    assert not identity.identity_has_protected_test.to_numpy()[ar].any()
    assert not identity.group_has_protected_test.to_numpy()[ar].any()
    base = anchors[anchors.base_anchor]
    assert len(base) == 768
    assert base.groupby('source_code').size().to_dict() == {0: 192, 1: 192, 2: 192, 3: 192}
    assert (base.capture_track == 0).all()
    selection = json.loads((prep / 'selection.json').read_text())
    assert hashlib.sha256(anchors.capture_id.to_numpy(dtype=np.int64).tobytes()).hexdigest() == selection['anchor_ids_sha256']

    draws = dict(np.load(prep / 'draws.npz', allow_pickle=False))
    route = dict(np.load(prep / 'routes.npz', allow_pickle=False))
    assert np.array_equal(draws['anchor_id'], anchors.capture_id)
    assert np.array_equal(route['anchor_id'], anchors.capture_id)
    checked_contexts = 0
    checked_route_donors = 0
    for mode in ('public', 'strict'):
        for a in range(len(anchors)):
            lo, hi = route[mode + '_ptr'][a:a+2]
            donor = route[mode + '_id'][lo:hi]
            dist = route[mode + '_distance_m'][lo:hi]
            offsets = route[mode + '_offset_m'][lo:hi]
            dr = rows(donor)
            assert len(np.unique(donor)) == len(donor)
            assert np.all(identity.donor_fit_eligible.to_numpy()[dr])
            assert np.all(catalog.capture_track.to_numpy()[dr] == 0)
            assert np.all(catalog.complete_four_supported.to_numpy()[dr])
            assert np.all(catalog.group_id.to_numpy()[dr] != int(anchors.group_id.iloc[a]))
            assert np.all(identity.identity_representative_capture_id.to_numpy()[dr] != identity.identity_representative_capture_id.iloc[ar[a]])
            assert np.isfinite(dist).all() and np.all(dist >= 0)
            assert np.all(dist <= (1000 if mode == 'public' else 500))
            assert np.isfinite(offsets).all() and np.all((offsets >= 0) & (offsets <= 10.000001))
            checked_route_donors += len(donor)
            order = np.argsort(donor)
            dsort, distance_sort = donor[order], dist[order]
            specs = [('strict_500', None, 500)] if mode == 'strict' else [
                (variant, ri, radius) for variant in ('group_equal', 'group_equal_repeat', 'capture_uniform')
                for ri, radius in enumerate((100, 250, 500, 1000))]
            if mode == 'public':
                specs += [('half_a', None, 500), ('half_b', None, 500)]
            for variant, ri, radius in specs:
                chosen = draws[variant + '_id'][a] if ri is None else draws[variant + '_id'][a, ri]
                weight = draws[variant + '_weight'][a] if ri is None else draws[variant + '_weight'][a, ri]
                assert chosen.shape == weight.shape == (128,)
                assert np.isfinite(weight).all() and np.all(weight >= 0)
                assert np.array_equal(chosen < 0, weight == 0)
                keep = weight > 0
                if keep.any():
                    assert abs(float(weight.sum()) - 1) < 1e-12
                    ix = np.searchsorted(dsort, chosen[keep])
                    assert np.all(ix < len(dsort)) and np.array_equal(dsort[ix], chosen[keep])
                    assert np.all(distance_sort[ix] <= radius)
                    within = dist <= radius
                    g = catalog.group_id.to_numpy()[dr[within]]
                    if not variant.startswith('half_'):
                        assert within.sum() >= 8 and len(np.unique(g)) >= 2
                    if within.sum() <= 128 and not variant.startswith('half_'):
                        assert np.array_equal(np.sort(chosen[keep]), np.sort(donor[within]))
                        cg = catalog.group_id.to_numpy()[rows(chosen[keep])]
                        if variant == 'capture_uniform':
                            expected = np.full(keep.sum(), 1 / keep.sum())
                        else:
                            unique, count = np.unique(g, return_counts=True)
                            expected = 1 / (len(unique) * count[np.searchsorted(unique, cg)])
                        assert np.allclose(weight[keep], expected, rtol=0, atol=1e-14)
                checked_contexts += 1
            if mode == 'public':
                ha = draws['half_a_id'][a]; hb = draws['half_b_id'][a]
                ga = catalog.group_id.to_numpy()[rows(ha[ha >= 0])]
                gb = catalog.group_id.to_numpy()[rows(hb[hb >= 0])]
                assert not np.intersect1d(ga, gb).size

    bank_ids = np.load(prep / 'bank_ids.npy', allow_pickle=False)
    bank = np.load(prep / 'bank.npy', mmap_mode='r', allow_pickle=False)
    assert bank.dtype == np.float32 and bank.shape == (len(bank_ids), 2112)
    assert np.all(np.diff(bank_ids) > 0)
    br = rows(bank_ids)
    assert np.all(catalog.capture_track.to_numpy()[br] != 3)
    permitted = identity.donor_fit_eligible.to_numpy()[br] | np.isin(bank_ids, anchors.capture_id)
    assert permitted.all()
    union = [anchors.capture_id.to_numpy()]
    union += [v[v >= 0] for k, v in draws.items() if k.endswith('_id') and k != 'anchor_id']
    assert np.array_equal(bank_ids, np.unique(np.concatenate(union)))
    # Independent direct source access, one small read per fixed source sample.
    source_samples = []
    release = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007/release')
    manifest = json.loads((release / 'scores.json').read_text())
    for source in range(4):
        candidates = np.flatnonzero(catalog.source_code.to_numpy()[br] == source)
        for b in candidates[:2]:
            cid = int(bank_ids[b]); path = Path(manifest['capture_shards'][cid % 256])
            with np.load(path, allow_pickle=False) as z:
                sid = z['capture_id']; nviews = z['n_views']; mean_path = Path(str(z['mean_path'].tolist()))
                loc = int(np.searchsorted(sid, cid))
                assert sid[loc] == cid and nviews[loc] == 4
            original = np.load(mean_path, mmap_mode='r', allow_pickle=False)
            assert np.array_equal(original[loc], bank[b])
            source_samples.append(cid)
    result = {'status': 'pass', 'scope': 'independent full metadata/draw gates plus eight exact source rows',
              'anchors': len(anchors), 'base_anchors': len(base),
              'route_donor_entries_checked': checked_route_donors,
              'weighted_contexts_checked': checked_contexts,
              'unique_bank_rows': len(bank_ids), 'exact_source_sample_ids': source_samples,
              'source_sample_payload_bytes': len(source_samples) * 2112 * 4,
              'elapsed_seconds': time.monotonic() - started,
              'does_not_establish': 'independent human experience or national population prevalence'}
    write(out / 'review/independent_preparation_check.json', result)
    return result


def analysis(root=ROOT):
    """Recompute saved distances with a separate SciPy path and all classifications."""
    from scipy.spatial.distance import cdist
    started = time.monotonic()
    out = root / 'package_a_20261231'
    prep, target = out / 'preparation', out / 'analysis'
    pairs = pq.read_table(target / 'pairs.parquet').to_pandas()
    anchors = pq.read_table(prep / 'anchors.parquet').to_pandas().set_index('capture_id')
    draws = dict(np.load(prep / 'draws.npz', allow_pickle=False))
    bank_ids = np.load(prep / 'bank_ids.npy', allow_pickle=False)
    bank = np.load(prep / 'bank.npy', mmap_mode='r', allow_pickle=False)
    ai = {int(cid): i for i, cid in enumerate(draws['anchor_id'])}
    reference = pairs[pairs.split == 'reference']
    evaluation = pairs[pairs.split == 'evaluation']
    ref_ids = set(reference.anchor_a_id) | set(reference.anchor_b_id)
    eval_ids = set(evaluation.anchor_a_id) | set(evaluation.anchor_b_id)
    assert not ref_ids & eval_ids
    assert anchors.loc[list(ref_ids), 'reference_anchor'].all()
    assert not anchors.loc[list(eval_ids), 'reference_anchor'].any()
    assert pairs.pair_id.is_unique
    assert (pairs.group_a != pairs.group_b).all()
    aa, bb = anchors.loc[pairs.anchor_a_id], anchors.loc[pairs.anchor_b_id]
    geo = np.hypot(aa.capture_e.to_numpy()-bb.capture_e.to_numpy(),
                   aa.capture_n.to_numpy()-bb.capture_n.to_numpy())
    assert np.all(geo >= 100000)
    assert np.allclose(geo, pairs.straight_distance_m, rtol=0, atol=1e-6)

    def distribution(cid, variant='group_equal', radius_index=2, prefix=None):
        d, w = draws[variant + '_id'][ai[int(cid)]], draws[variant + '_weight'][ai[int(cid)]]
        if d.ndim == 2:
            d, w = d[radius_index], w[radius_index]
        if prefix:
            d, w = d[:prefix], w[:prefix]
        keep = d >= 0
        d, w = d[keep], w[keep]
        if not len(d):
            return None
        ix = np.searchsorted(bank_ids, d)
        assert np.array_equal(bank_ids[ix], d)
        return np.asarray(bank[ix], np.float64), w / w.sum()

    def energy(a, b):
        if a is None or b is None:
            return None
        x, w = a; y, v = b
        # Direct difference-based cdist, no production dot-product/GPU implementation.
        return float(2 * np.sum(cdist(x, y) * w[:, None] * v[None, :])
                     - np.sum(cdist(x, x) * w[:, None] * w[None, :])
                     - np.sum(cdist(y, y) * v[:, None] * v[None, :]))

    def rank(pid):
        return hashlib.sha256(('independent-replay-20261231:' + str(pid)).encode()).hexdigest()

    chosen = set(sorted(pairs.pair_id, key=rank)[:16])
    for _, g in evaluation.groupby('case'):
        chosen.update(sorted(g.pair_id, key=rank)[:2])
    records = []
    for row in pairs[pairs.pair_id.isin(chosen)].itertuples():
        x = np.asarray(bank[np.searchsorted(bank_ids, row.anchor_a_id)], np.float64)
        y = np.asarray(bank[np.searchsorted(bank_ids, row.anchor_b_id)], np.float64)
        expected_local = float(np.sqrt(np.sum((x-y)**2)))
        assert abs(expected_local-row.local_distance) <= 1e-9 * max(1, expected_local)
        expected = energy(distribution(row.anchor_a_id), distribution(row.anchor_b_id))
        error = abs(expected - row.context_500)
        assert error <= 1e-7 * max(1, abs(expected)), (row.pair_id, expected, row.context_500)
        records.append({'pair_id': row.pair_id, 'expected_energy': expected,
                        'saved_energy': row.context_500, 'absolute_error': error})

    variant_records = []
    for column, variant, prefix in [('repeat_500', 'group_equal_repeat', None),
                                    ('uniform_500', 'capture_uniform', None),
                                    ('strict_500', 'strict_500', None),
                                    ('prefix64_500', 'group_equal', 64)]:
        eligible = evaluation[evaluation[column].notna()]
        selected = sorted(eligible.pair_id, key=rank)[:2]
        for row in eligible[eligible.pair_id.isin(selected)].itertuples():
            expected = energy(distribution(row.anchor_a_id, variant, prefix=prefix),
                              distribution(row.anchor_b_id, variant, prefix=prefix))
            saved = float(getattr(row, column))
            assert abs(expected-saved) <= 1e-7 * max(1, abs(expected))
            variant_records.append({'pair_id': row.pair_id, 'variant': column,
                                    'expected_energy': expected, 'saved_energy': saved,
                                    'absolute_error': abs(expected-saved)})

    # Independently calculate every source-specific threshold and classification.
    quantiles = {}
    for source, g in reference.groupby('source_pair'):
        if len(g) >= 100:
            quantiles[source] = (np.quantile(g.local_distance, [.25, .75]),
                                 np.quantile(g.context_500, [.25, .75]))
    classified = 0
    for row in pairs.itertuples():
        if row.source_pair not in quantiles:
            assert row.case in ('unclassified', 'unsupported', 'unsupported_reference_stratum')
            continue
        (l25, l75), (e25, e75) = quantiles[row.source_pair]
        l = 'lower' if row.local_distance <= l25 else 'upper' if row.local_distance >= l75 else 'middle'
        e = 'lower' if row.context_500 <= e25 else 'upper' if row.context_500 >= e75 else 'middle'
        assert row.case == f'{l}_local_{e}_context'
        classified += 1
    examples = json.loads((target / 'atlas_examples.json').read_text())['examples']
    pi = pairs.set_index('pair_id')
    for ex in examples:
        row = pi.loc[ex['pair_id']]
        assert row.split == 'evaluation' and row.case == ex['case']
        assert row.anchor_a_id == ex['anchor_a_id'] and row.anchor_b_id == ex['anchor_b_id']
        ql, qe = quantiles[row.source_pair]
        assert np.allclose([ex['local_q25'], ex['local_q75']], ql, rtol=0, atol=1e-12)
        assert np.allclose([ex['context_q25'], ex['context_q75']], qe, rtol=0, atol=1e-12)
    result = {'status': 'pass', 'independent_method': 'direct SciPy Euclidean differences, weighted double sums',
              'replayed_pairs': len(records), 'replayed': records,
              'variant_replays': variant_records,
              'max_absolute_energy_error': max(r['absolute_error'] for r in records),
              'classified_rows_checked': classified, 'reference_source_strata': len(quantiles),
              'examples_checked': len(examples), 'reference_evaluation_anchor_overlap': 0,
              'elapsed_seconds': time.monotonic()-started,
              'scope_limit': 'verifies numerical calculations and design gates; not human interpretation'}
    write(out / 'review/independent_analysis_check.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--stage', choices=('preparation', 'analysis'), default='preparation')
    args = parser.parse_args()
    run = preparation if args.stage == 'preparation' else analysis
    print(json.dumps(run(args.root), indent=2))
