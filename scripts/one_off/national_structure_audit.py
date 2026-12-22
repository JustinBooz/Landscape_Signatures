#!/usr/bin/env python3
"""Bounded independent numerical audit of completed structure candidates.

The production screening/control functions are not imported. This audit reads
only frozen profile/metadata caches and completed candidate records; it never
starts a fit, reads sparse tokens/photographs, or decodes the national corpus.
Run only after the owning analysis process has reached the agreed audit point.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.special import ndtr, ndtri
from threadpoolctl import threadpool_limits

from national_structure_statistics import rank_gaussian

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = Path.home()/'.cache/landscape-signatures/national-structure-20261013'
DEFAULT_BANK = Path('/media/jubooz/DISK_4/visual_analogue_dispersion_20261013/prepared')
SOURCES = ('google', 'mapillary_pano', 'mapillary_pano_ch', 'apple', 'commons',
           'flickr', 'mapillary_sequence', 'mapillary_expansion')
POPCOUNT8 = np.array([int(i).bit_count() for i in range(256)], np.uint8)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def close(actual, expected, name, atol=1e-7):
    if actual is None or expected is None:
        require(actual is None and expected is None, f'{name}: missingness differs')
    else:
        require(np.isfinite(actual) and np.isfinite(expected)
                and abs(actual-expected) <= atol,
                f'{name}: {actual!r} differs from {expected!r}')


def gaussian_by_conditional_integral(pa, pb, rho):
    """Independent x-domain normal integral, not production rho quadrature."""
    if pa in (0., 1.) or pb in (0., 1.):
        return pa*pb, 0.
    if rho is None:
        return None, None
    if rho == 1:
        return min(pa, pb), 0.
    if rho == -1:
        return max(pa+pb-1., 0.), 0.
    a, b = ndtri(pa), ndtri(pb)
    scale = np.sqrt(1-rho*rho)
    def integrand(z):
        return np.exp(-z*z/2)/np.sqrt(2*np.pi)*ndtr((b-rho*z)/scale)
    # Split at the conditional transition for nearly singular correlations.
    crossing = b/rho if rho != 0 else np.inf
    boundaries = [-np.inf]
    if np.isfinite(crossing) and crossing < a:
        boundaries.append(crossing)
    boundaries.append(a)
    values = [quad(integrand, low, high, epsabs=1e-11, epsrel=1e-9,
                   limit=200) for low, high in zip(boundaries[:-1], boundaries[1:])]
    return sum(v for v, _ in values), sum(err for _, err in values)


def independent_layout(meta, binding):
    """Rebuild block hashing/group exclusions and strata without engine helpers."""
    coordinates = meta[['capture_e', 'capture_n']].to_numpy(np.float64)
    block_xy = np.floor_divide(coordinates, 10000).astype(np.int64)
    unique10, block_index = np.unique(block_xy, axis=0, return_inverse=True)
    seed = binding['split']['seed']
    side = np.array([hashlib.sha256(f'{seed}:{int(e)}:{int(n)}'.encode()).digest()[0] % 2
                     for e, n in unique10], np.int8)[block_index]
    groups = meta.group_id.to_numpy(np.int64)
    discovery_groups = set(groups[(side == 0) & (groups >= 0)].tolist())
    overlap = np.fromiter((g >= 0 and int(g) in discovery_groups for g in groups),
                          dtype=bool, count=len(groups))
    side[(side == 1) & overlap] = 2
    require(int((side == 0).sum()) == binding['split']['discovery_n'], 'Discovery split count')
    require(int((side == 1).sum()) == binding['split']['check_n'], 'Check split count')
    require(int((side == 2).sum()) == binding['split']['check_excluded_acquisition_rows'], 'Group exclusions')
    require(not (set(groups[side == 1]) & discovery_groups), 'Recorded group crosses retained split')
    support = meta.support_fraction.to_numpy(np.float64)
    edges = np.quantile(support[side == 0], [.25, .5, .75])
    np.testing.assert_array_equal(edges, binding['strata']['support_fraction_edges'])
    support_bin = np.digitize(support, edges, right=True)
    views = meta.n_supported_views.to_numpy(np.int64)
    family = np.array(['mapillary' if SOURCES[int(v)].startswith('mapillary') else SOURCES[int(v)]
                       for v in meta.source_code])
    families = sorted(set(family))
    require(families == binding['strata']['source_families'], 'Source family identities')
    # Lexicographic tuple encoding independently agrees with the producer's
    # family*16+(view-1)*4+support representation.
    tuples = list(zip(family, views.tolist(), support_bin.tolist()))
    names = sorted(set(tuples)); lookup = {key:i for i, key in enumerate(names)}
    strata = np.fromiter((lookup[key] for key in tuples), dtype=np.int64, count=len(meta))
    return dict(coordinates=coordinates, side=side, groups=groups, block_xy=block_xy,
                block_index=block_index, unique10=unique10, strata=strata,
                strata_rows=[np.flatnonzero(strata == s) for s in range(len(names))],
                family=family, views=views, support=support_bin, strata_names=names)


def counts(ma, mb, selected, layout):
    n, ca, cb, obs = int(selected.sum()), int((selected&ma).sum()), int((selected&mb).sum()), int((selected&ma&mb).sum())
    expected = 0.
    for rows in layout['strata_rows']:
        rows = rows[selected[rows]]
        if len(rows):
            expected += np.count_nonzero(ma[rows])*np.count_nonzero(mb[rows])/len(rows)
    return dict(n=n, joint_count=obs, marginal_counts=[ca, cb], expected_count=float(expected),
                conditional_joint_fraction=[obs/v if v else None for v in (ca, cb)],
                known_groups_matched=len({int(g) for g in layout['groups'][selected&ma&mb] if g >= 0}),
                blocks_matched=len(set(layout['block_index'][selected&ma&mb])))


def check_counts(record, actual, label):
    for key in ('n', 'joint_count', 'marginal_counts', 'known_groups_matched', 'blocks_matched'):
        require(record[key] == actual[key], f'{label}.{key}')
    close(record['expected_count'], actual['expected_count'], label+'.expected_count')
    for i in (0, 1):
        close(record['conditional_joint_fraction'][i], actual['conditional_joint_fraction'][i], label+f'.conditional[{i}]')


def packed_counts(bits, joint=None, chunk=32):
    """Independent byte-lookup popcounts, bounded to at most 32 packed rows."""
    result = np.empty(len(bits), np.int64)
    for start in range(0, len(bits), chunk):
        values = np.asarray(bits[start:start+chunk])
        if joint is not None:
            values = np.bitwise_and(values, joint)
        byte_rows = values.view(np.uint8).reshape(len(values), -1)
        result[start:start+len(values)] = POPCOUNT8[byte_rows].sum(axis=1, dtype=np.int64)
    return result


def prepare_surrogates(out, discovery_n, axes):
    """Do not trust a surrogate-cache binding: derive its masks' marginals."""
    bits_path = out/'discovery_bits.npy'
    bits = np.load(bits_path, mmap_mode='r', allow_pickle=False)
    require(bits.dtype == np.uint64 and bits.flags.c_contiguous
            and bits.shape == (2*axes, (discovery_n+63)//64), 'Packed pole cache shape/dtype')
    if discovery_n % 64:
        require(not np.any(bits[:, -1] >> np.uint64(discovery_n % 64)), 'Nonzero packed padding bits')
    marginals = packed_counts(bits)
    records = read(out/'SINGLE_POLE_SURROGATES.json')
    require(isinstance(records, dict), 'Malformed single-pole surrogate records')
    return dict(bits=bits, marginals=marginals, records=records,
                bits_sha256=sha(bits_path), cache_sha256=sha(out/'SINGLE_POLE_SURROGATES.json'))


def audit_surrogate(data, definition, x, layout, masks, prepared):
    """Recompute all-pole argmax and independently check its actual raw scores."""
    bits, marginals = prepared['bits'], prepared['marginals']
    features = [2*c['axis']+int(c['pole'] == 'high') for c in definition['conditions']]
    require(features == definition['features'], 'Frozen feature encoding changed')
    discovery_rows = np.flatnonzero(layout['side'] == 0)
    nrows = len(discovery_rows)
    for feature, mask in zip(features, masks):
        unpacked = np.unpackbits(bits[feature].view(np.uint8), bitorder='little')[:nrows]
        np.testing.assert_array_equal(unpacked, mask[discovery_rows],
                                      err_msg='Constituent packed mask differs from raw frozen threshold')
    joint = np.bitwise_and(bits[features[0]], bits[features[1]])
    n = int(POPCOUNT8[joint.view(np.uint8)].sum(dtype=np.int64))
    direct_joint = masks[0][discovery_rows] & masks[1][discovery_rows]
    require(n == int(direct_joint.sum()) == definition['discovery_count'] and n > 0,
            'Surrogate joint count differs from frozen raw membership')
    intersections = packed_counts(bits, joint)
    unions = n+marginals-intersections
    require(np.all(unions > 0) and np.all(intersections <= np.minimum(n,marginals)),
            'Impossible all-pole intersection counts')
    jaccard = intersections/unions
    best = int(np.argmax(jaccard))
    key = str(data['nomination_index'])
    require(key in prepared['records'], 'Missing cached single-pole candidate')
    cached = prepared['records'][key]
    require(cached == data['single_axis_redundancy']['best_single_pole'],
            'Candidate and single-pole cache disagree')
    expected = dict(feature=best, axis=best//2, pole='high' if best%2 else 'low',
                    jaccard=float(jaccard[best]), joint_contained=float(intersections[best]/n),
                    single_pole_count=int(marginals[best]), joint_count=n)
    for name in ('feature', 'axis', 'pole', 'single_pole_count', 'joint_count'):
        require(cached.get(name) == expected[name], 'All-pole surrogate argmax/count differs: '+name)
    for name in ('jaccard', 'joint_contained'):
        close(cached.get(name), expected[name], 'Surrogate '+name, atol=1e-14)
    # Estimate the nominated pole threshold afresh using discovery scores only.
    # This also binds the winner's packed mask to the original score bank rather
    # than to an unverified cache identity or to the producer's threshold helper.
    column = np.asarray(x[discovery_rows, best//2], np.float64)
    threshold = float(np.quantile(column, .9 if best%2 else .1, method='linear'))
    single = column >= threshold if best%2 else column <= threshold
    unpacked = np.unpackbits(bits[best].view(np.uint8), bitorder='little')[:nrows]
    np.testing.assert_array_equal(unpacked, single,
                                  err_msg='Winning pole packed mask differs from independently estimated raw threshold')
    require(int(single.sum()) == marginals[best]
            and int((single&direct_joint).sum()) == intersections[best], 'Direct single-pole Boolean counts')
    return dict(**expected, poles_compared=len(bits), tied_maximum_poles=int((jaccard == jaccard[best]).sum()),
                tie_rule='lowest feature index', independently_estimated_discovery_threshold=threshold,
                direct_intersection_count=int(intersections[best]), constituent_masks_match_raw_scores=True,
                winning_pole_mask_matches_raw_scores=True, surrogate_cache_binding_assumed=False)


def audit_candidate(data, definition, x, layout, rng, surrogates=None):
    require(data['conditions'] == definition['conditions'], 'Frozen conditions changed')
    axes = [c['axis'] for c in data['conditions']]
    columns = [np.asarray(x[:, a], np.float64) for a in axes]
    masks = [col >= c['threshold'] if c['pole'] == 'high' else col <= c['threshold']
             for col, c in zip(columns, data['conditions'])]
    ma, mb = masks; joint = ma&mb
    part_counts = {}
    numerical = []
    for part, label in ((0, 'discovery'), (1, 'check')):
        chosen = layout['side'] == part
        actual = counts(ma, mb, chosen, layout)
        check_counts(data[label], actual, label)
        part_counts[label] = actual
        copula = data['copula']['discovery' if part == 0 else 'check_contemporary']
        ns = np.bincount(layout['strata'][chosen], minlength=len(layout['strata_rows']))
        np.testing.assert_array_equal(ns, copula['stratum_n'])
        probabilities = np.array([np.nan if p is None else p for p in copula['probability']])
        modelled = np.isfinite(probabilities) & (ns > 0)
        close(copula['expected'], float(np.dot(ns[modelled], probabilities[modelled])), label+'.copula_expected')
        require(copula['modeled_n'] == int(ns[modelled].sum()), label+'.modeled_n')
        require(copula['observed'] == int((chosen&joint&modelled[layout['strata']]).sum()), label+'.modelled_joint')
        require(copula['unmodeled_joint'] == int((chosen&joint&~modelled[layout['strata']]).sum()), label+'.unmodelled_joint')
        eligible = np.flatnonzero(ns >= 32)
        # Largest stratum plus two reproducible others checks both common and
        # less common support/source conditions without reranking the whole bank.
        sample = [] if not len(eligible) else [int(eligible[np.argmax(ns[eligible])])]
        rest = np.array([s for s in eligible if s not in sample])
        if len(rest): sample.extend(rng.choice(rest, size=min(2,len(rest)), replace=False).tolist())
        for s in sample:
            rows = layout['strata_rows'][s]; rows = rows[chosen[rows]]
            a, b = columns[0][rows], columns[1][rows]
            variable = np.ptp(a) > 0 and np.ptp(b) > 0
            rho = None
            if variable:
                za, zb = rank_gaussian(a).astype(np.float64), rank_gaussian(b).astype(np.float64)
                rho = float(np.mean(za*zb))
                rho = np.clip(rho, -1., 1.) * (1 if data['conditions'][0]['pole'] == data['conditions'][1]['pole'] else -1)
            close(copula['rho'][s], rho, label+f'.stratum{s}.rho', atol=2e-7)
            pa, pb = float(ma[rows].mean()), float(mb[rows].mean())
            probability, error = gaussian_by_conditional_integral(pa, pb, rho)
            close(copula['probability'][s], probability, label+f'.stratum{s}.probability', atol=2e-8)
            if error is not None: require(error < 2e-8, 'Independent quadrature uncertainty')
            numerical.append(dict(part=label, stratum=s, n=len(rows), pA=pa, pB=pb,
                                  rho=None if rho is None else float(rho),
                                  conditional_integral=probability, integration_error=error))
    for label, values in (('source', layout['family']), ('view', layout['views']), ('support', layout['support'])):
        for record in data['source_view_support'][label]:
            chosen = (layout['side'] == 1)&(values == record['value'])
            check_counts(record, counts(ma, mb, chosen, layout), label+str(record['value']))
    # Reconstruct block membership directly from coordinates at both scales.
    check_rows = np.flatnonzero(layout['side'] == 1)
    p = np.array([np.nan if v is None else v for v in data['copula']['check_contemporary']['probability']])
    row_modelled = np.isfinite(p[layout['strata'][check_rows]])
    expected_per_row = np.nan_to_num(p[layout['strata'][check_rows]])
    intervals = {}
    for meters, seed, field in ((10000, 2026101307, 'bootstrap_residual_fraction_interval'),
                                (20000, 2026101320, 'bootstrap_20km_interval')):
        xy = np.floor_divide(layout['coordinates'][check_rows], meters).astype(np.int64)
        blocks, labels = np.unique(xy, axis=0, return_inverse=True)
        if meters == 20000:
            require(len(blocks) == data['copula']['bootstrap_20km_blocks'], '20km block membership')
        observed = np.bincount(labels, weights=(joint[check_rows]&row_modelled), minlength=len(blocks))
        expected = np.bincount(labels, weights=expected_per_row, minlength=len(blocks))
        denominators = np.bincount(labels, weights=row_modelled, minlength=len(blocks))
        boot = np.random.default_rng(seed).multinomial(len(blocks), np.ones(len(blocks))/len(blocks), size=500)
        draw = np.array([np.dot(w, observed-expected)/np.dot(w,denominators)
                         if np.dot(w,denominators) else 0. for w in boot])
        interval = np.quantile(draw, [.025,.975])
        np.testing.assert_allclose(interval, data['copula'][field], rtol=0, atol=2e-12)
        intervals[str(meters)] = dict(blocks=len(blocks), interval=interval.tolist())
    surrogate = None if surrogates is None else audit_surrogate(data, definition, x, layout, masks, surrogates)
    return dict(id=data['id'], nomination_index=data['nomination_index'], counts=part_counts,
                sampled_direct_copula_checks=numerical, independent_block_intervals=intervals,
                independent_best_single_pole=surrogate,
                production_category_not_reused=True)


def run(out, bank, count=10, allow_partial=False):
    started = time.monotonic()
    complete_path = out/'CONTROLS_COMPLETE.json'
    require(complete_path.exists() or allow_partial, 'Controls are not complete; audit not admitted')
    complete = read(complete_path) if complete_path.exists() else None
    frozen = read(out/'NOMINATIONS.json')
    payload = dict(frozen); expected_hash = payload.pop('definition_sha256')
    require(digest(payload) == expected_hash and frozen['frozen_before_check'], 'Frozen candidate identity')
    screen = read(out/'SCREEN_COMPLETE.json')
    require(screen['complete'] and screen['definition_sha256'] == expected_hash, 'Screen not certified')
    available = [(k, out/'candidates'/f'{k:04d}.json') for k in frozen['representatives']]
    if complete is not None: require(all(p.exists() for _, p in available), 'Missing completed representative')
    available = [(k,p) for k,p in available if p.exists()]
    require(len(available) > 0, 'No completed candidates to audit')
    require(1 <= count <= 20, 'Audit is bounded to 1..20 candidates')
    selection_rng = np.random.default_rng(2026101331)
    selected = [available[i] for i in sorted(selection_rng.choice(len(available), min(count,len(available)), replace=False))]
    prep = read(bank/'PREPARED.json')
    require(prep['complete'], 'Bank preparation incomplete')
    require(sha(bank/'PREPARED.json') == frozen['binding']['model']['preparation_sha256'], 'Preparation identity')
    require(sha(bank/'reference.parquet') == frozen['binding']['model']['reference_sha256'], 'Metadata identity')
    for name, item in prep['artifacts'].items():
        stat = Path(item['path']).stat()
        require(stat.st_size == item['bytes'] and stat.st_mtime_ns == item['mtime_ns'], 'Bank input changed: '+name)
    meta = pd.read_parquet(bank/'reference.parquet')
    x = np.load(bank/'profiles.npy', mmap_mode='r')
    require(x.shape == (len(meta),2112) and x.dtype == np.float32, 'Frozen score shape/dtype')
    ids = meta.capture_id.to_numpy(np.int64)
    require(np.all(np.diff(ids)>0), 'Capture IDs not aligned and unique')
    layout = independent_layout(meta, frozen['binding'])
    surrogates = prepare_surrogates(out, int((layout['side'] == 0).sum()), x.shape[1])
    results = []
    for k, path in selected:
        data = read(path)
        require(data['binding']['nominations_sha256'] == sha(out/'NOMINATIONS.json'), 'Candidate nominations binding')
        if complete is not None: require(data['binding'] == complete['binding'], 'Candidate producer binding')
        result = audit_candidate(data, frozen['pairs'][k], x, layout, selection_rng, surrogates)
        result['candidate_sha256'] = sha(path)
        results.append(result)
        print('audited', data['id'], f'{len(results)}/{len(selected)}', flush=True)
    receipt = dict(complete=True, audit_scope='Deterministic bounded independent numerical audit, not an exhaustive recomputation',
                   controls_complete_at_audit=complete is not None, audit_candidates=len(results),
                   total_completed_candidates=len(available), total_registered_representatives=len(frozen['representatives']),
                   selection_seed=2026101331, code_sha256=sha(__file__), nominations_sha256=sha(out/'NOMINATIONS.json'),
                   controls_receipt_sha256=sha(complete_path) if complete is not None else None,
                   single_pole_surrogates_sha256=surrogates['cache_sha256'],
                   discovery_bits_sha256=surrogates['bits_sha256'],
                   surrogate_audit_scope='All 4224 packed pole masks for each sampled candidate; constituent and winning masks checked against original discovery scores. Unsampled pole thresholds are not independently recomputed.',
                   profile_identity='Original preparation SHA plus unchanged byte/mtime binding; no new complete profile-file checksum',
                   checks=results, seconds=time.monotonic()-started, gpu_used=False, model_fits=0)
    target = out/('INDEPENDENT_AUDIT.json' if complete is not None else 'INDEPENDENT_AUDIT_PARTIAL.json')
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(receipt, indent=2, allow_nan=False)+'\n')
    temporary.replace(target)
    print(json.dumps(dict(receipt=str(target), candidates=len(results), seconds=receipt['seconds'])), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--bank', type=Path, default=DEFAULT_BANK)
    parser.add_argument('--count', type=int, default=10)
    parser.add_argument('--allow-partial', action='store_true', help='Only use when the analysis owner explicitly admits a partial audit')
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        run(args.out, args.bank, args.count, args.allow_partial)
