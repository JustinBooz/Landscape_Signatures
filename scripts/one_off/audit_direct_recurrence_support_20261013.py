#!/usr/bin/env python3
"""Describe mask, source and norm relationships in the fixed recurrence panel.

Requires the completed full-reference scan. No regression correction, threshold,
exclusion or profile modification is performed. Correlations are descriptive
rank correlations over the original 256 random queries, not significance tests
or estimates of perceptual validity. The existing gallery is kept separate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from direct_recurrence_support_20261013 import capture_support

OUT = Path('/media/jubooz/DISK_4/direct_recurrence_20261013')
QUANTILES = [0, .05, .25, .5, .75, .95, 1]
Q_NAMES = ['min', 'p05', 'p25', 'p50', 'p75', 'p95', 'max']


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, np.generic):
        return clean(x.item())
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def write(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(clean(value), indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def distribution(values):
    values = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(values)
    return dict(n=len(values), finite=int(finite.sum()), missing=int((~finite).sum()),
        quantiles=dict(zip(Q_NAMES, np.quantile(values[finite], QUANTILES))) if finite.any() else None)


def correlation(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    finite = np.isfinite(a) & np.isfinite(b)
    a, b = a[finite], b[finite]
    if len(a) < 2:
        return dict(n=len(a), rho=None, status='fewer than two finite pairs')
    if len(np.unique(a)) < 2 or len(np.unique(b)) < 2:
        return dict(n=len(a), rho=None, status='constant variable')
    return dict(n=len(a), rho=float(spearmanr(a, b).statistic), status='descriptive rank correlation')


def section(frame):
    relationships = [
        ('query_support', 'native_D50'), ('query_norm', 'native_D50'),
        ('query_support', 'query_norm'), ('query_n_views', 'native_D50'),
        ('query_n_canonical_views', 'native_D50'), ('counterpart_n_views', 'native_D50'),
        ('counterpart_n_canonical_views', 'native_D50'), ('view_count_absolute_gap', 'native_D50'),
        ('query_n_views', 'counterpart_n_views'),
        ('counterpart_support', 'native_D50'), ('query_support', 'counterpart_support'),
        ('counterpart_norm', 'native_D50'), ('query_norm', 'counterpart_norm'),
        ('query_support', 'different_family_D50_shift'),
        ('query_norm', 'different_family_D50_shift'),
        ('query_support', 'different_family_D50'),
        ('query_support', 'different_family_counterpart_support')]
    return dict(n=len(frame), known_groups=int(frame.group_id.nunique()),
        distributions={key: distribution(frame[key]) for key in [
            'query_support', 'query_norm', 'query_n_views', 'query_n_canonical_views', 'native_D50',
            'counterpart_n_views', 'counterpart_n_canonical_views', 'view_count_absolute_gap',
            'counterpart_support', 'counterpart_norm', 'counterpart_support_minus_query',
            'different_family_D50', 'different_family_D50_shift', 'different_family_D50_ratio',
            'different_family_counterpart_support', 'different_family_counterpart_n_views',
            'different_family_counterpart_n_canonical_views', 'native_eligible_captures',
            'different_family_eligible_captures', 'different_family_reference_fraction']},
        correlations={f'{a}__{b}': correlation(frame[a], frame[b]) for a, b in relationships},
        unchanged_different_family_counterpart=int((frame.counterpart_id == frame.different_family_counterpart_id).sum()),
        native_matched_supported_view_counts=int((frame.query_n_views == frame.counterpart_n_views).sum()),
        native_matched_canonical_view_counts=int((frame.query_n_canonical_views == frame.counterpart_n_canonical_views).sum()),
        different_family_matched_supported_view_counts=int((frame.query_n_views == frame.different_family_counterpart_n_views).sum()),
        native_counterpart_families=frame.counterpart_family.value_counts().to_dict(),
        different_family_counterpart_families=frame.different_family_counterpart_family.value_counts().to_dict())


def audit(out=OUT):
    started = time.monotonic()
    out = Path(out)
    receipt = read(out / 'RESULTS.json')
    if not receipt.get('complete'):
        raise ValueError('The full-reference scan is not complete')
    if sha(out / 'RESULTS.npz') != receipt['results_sha256']:
        raise ValueError('Completed distance results differ from their receipt')
    if sha(out / 'INPUTS.json') != receipt['inputs_sha256']:
        raise ValueError('Scan inputs differ from their completion receipt')
    binding = read(out / 'QUERY_BINDING.json')
    for name, key in [('queries.parquet', 'query_meta_sha256'), ('queries.npy', 'query_profiles_sha256')]:
        if sha(out / name) != binding[key]:
            raise ValueError(f'Query binding changed: {name}')
    q = pd.read_parquet(out / 'queries.parquet').set_index('capture_id', drop=False)
    support = read(out / 'QUERY_SUPPORT.json')
    if support['query_identity']['sha256'] != sha(out / 'QUERY.json'):
        raise ValueError('Query support belongs to a different query panel')
    qs = pd.DataFrame(support['captures']).set_index('capture_id').loc[q.index]
    with np.load(out / 'RESULTS.npz') as z:
        ids = z['query_capture_id'].copy()
        d = np.sqrt(z['distance_squared'].copy())
        selected = z['candidate_id'].copy()
        eligible = z['eligible_count'].copy()
        radii = z['radii_m'].copy() / 1000
        variants = z['variants'].tolist()
    if not np.array_equal(q.index.to_numpy(), ids):
        raise ValueError('Query order differs across metadata and distances')
    for key in ['source_code', 'group_id', 'n_supported_views', 'independent_support_eligible']:
        if not np.array_equal(q[key], qs[key]):
            raise ValueError(f'Query support metadata differs: {key}')
    unique = np.unique(selected[selected >= 0])
    counterpart_path = out / 'COUNTERPART_SUPPORT.json'
    if counterpart_path.exists():
        counterpart = read(counterpart_path)
        if (counterpart.get('results_sha256') != receipt['results_sha256'] or
                sorted(c['capture_id'] for c in counterpart['captures']) != unique.tolist()):
            raise ValueError('Existing counterpart support belongs to another result; preserve it separately')
    else:
        counterpart = capture_support(unique)
        counterpart['results_sha256'] = receipt['results_sha256']
        write(counterpart_path, counterpart)
    cs = pd.DataFrame(counterpart['captures']).set_index('capture_id')
    sm = pd.read_parquet(out / 'selected_metadata.parquet').set_index('capture_id')
    sx = np.load(out / 'selected_profiles.npy', mmap_mode='r')
    if (sx.shape != (len(sm), 2112) or not np.array_equal(sm.index.to_numpy(), unique)
            or not np.array_equal(cs.loc[unique, 'source_code'], sm.loc[unique, 'source_code'])
            or not np.array_equal(cs.loc[unique, 'group_id'], sm.loc[unique, 'group_id'])):
        raise ValueError('Selected counterpart profiles, identities and masks are not aligned')
    norms = pd.Series(np.linalg.norm(sx.astype(np.float64), axis=1), index=sm.index)
    vi, fi = variants.index('all'), variants.index('different_family')
    locations = np.flatnonzero(radii == 50)
    if len(locations) != 1:
        raise ValueError('Expected the registered 50 km measurement')
    ri = int(locations[0])
    records = []
    for i, cid in enumerate(ids):
        s, qr = qs.loc[cid], q.loc[cid]
        a, b = int(selected[i, vi, ri]), int(selected[i, fi, ri])
        match = cs.loc[a] if a >= 0 else None
        other = cs.loc[b] if b >= 0 else None
        record = dict(capture_id=int(cid), group_id=int(qr.group_id), query_random=bool(qr.query_random),
            query_gallery=bool(qr.query_gallery), source=s.source, family=s.source_family,
            query_support=float(s.supported_cell_fraction), query_canonical_support=float(s.canonical_cell_fraction),
            query_n_views=int(s.n_supported_views), query_norm=float(qr.profile_norm),
            query_n_canonical_views=int(s.n_canonical_views),
            native_D50=float(d[i, vi, ri]), counterpart_id=a,
            native_eligible_captures=int(eligible[i, vi, ri]),
            counterpart_support=float(match.supported_cell_fraction) if match is not None else np.nan,
            counterpart_norm=float(norms.loc[a]) if match is not None else np.nan,
            counterpart_n_views=int(match.n_supported_views) if match is not None else np.nan,
            counterpart_n_canonical_views=int(match.n_canonical_views) if match is not None else np.nan,
            counterpart_family=match.source_family if match is not None else None,
            counterpart_source=match.source if match is not None else None,
            different_family_D50=float(d[i, fi, ri]), different_family_counterpart_id=b,
            different_family_eligible_captures=int(eligible[i, fi, ri]),
            different_family_reference_fraction=(float(eligible[i, fi, ri] / eligible[i, vi, ri])
                                                  if eligible[i, vi, ri] > 0 else np.nan),
            different_family_counterpart_support=float(other.supported_cell_fraction) if other is not None else np.nan,
            different_family_counterpart_n_views=int(other.n_supported_views) if other is not None else np.nan,
            different_family_counterpart_n_canonical_views=int(other.n_canonical_views) if other is not None else np.nan,
            different_family_counterpart_family=other.source_family if other is not None else None)
        record['counterpart_support_minus_query'] = record['counterpart_support'] - record['query_support']
        record['view_count_absolute_gap'] = abs(record['query_n_views'] - record['counterpart_n_views'])
        record['different_family_D50_shift'] = record['different_family_D50'] - record['native_D50']
        record['different_family_D50_ratio'] = (record['different_family_D50'] / record['native_D50']
                                               if record['native_D50'] > 0 else np.nan)
        records.append(record)
    frame = pd.DataFrame(records)
    random = frame[frame.query_random]
    if len(random) != 256 or len(random) != receipt['random_queries']:
        raise ValueError('The fixed 256 random queries changed')
    one_patch = []
    for cid, s in qs.iterrows():
        if int(s.supported_cell_count) != 1:
            continue
        i = int(np.flatnonzero(ids == cid)[0])
        item = frame.loc[frame.capture_id == cid].iloc[0].to_dict()
        item['query_views'] = s.views
        item['curves'] = {}
        for variant in ['all', 'different_family']:
            v = variants.index(variant)
            item['curves'][variant] = [dict(radius_km=float(r), distance=float(d[i, v, j]),
                counterpart_id=int(selected[i, v, j]), counterpart_support=(
                    float(cs.loc[int(selected[i, v, j]), 'supported_cell_fraction'])
                    if selected[i, v, j] >= 0 else None)) for j, r in enumerate(radii)]
        one_patch.append(item)
    curve_correlations = {}
    random_index = q.query_random.to_numpy()
    for variant in ['all', 'different_family']:
        v = variants.index(variant)
        curve_correlations[variant] = [dict(radius_km=float(r),
            support_vs_distance=correlation(qs.supported_cell_fraction.to_numpy()[random_index], d[random_index, v, j]),
            norm_vs_distance=correlation(q.profile_norm.to_numpy()[random_index], d[random_index, v, j]))
            for j, r in enumerate(radii)]
    result = dict(schema='direct-recurrence-support-audit-v1', complete=True,
        primary=dict(population='Original 256 capture-hash-selected Swiss confirmation queries.',
                     measurement='Full native 2112-dimensional Euclidean distance to the nearest eligible capture at least 50 km away.'),
        random=section(random),
        within_source={key: section(group) for key, group in random.groupby('source', sort=True)},
        within_family={key: section(group) for key, group in random.groupby('family', sort=True)},
        within_supported_view_count_pair={f'{int(qn)} query views / {int(cn)} counterpart views': section(group)
            for (qn, cn), group in random.groupby(['query_n_views', 'counterpart_n_views'], sort=True)},
        random_supported_view_count_pairs={variant: random.groupby(['query_n_views', column]).size().rename('captures').reset_index().to_dict('records')
            for variant, column in [('all', 'counterpart_n_views'), ('different_family', 'different_family_counterpart_n_views')]},
        random_canonical_view_count_pairs={variant: random.groupby(['query_n_canonical_views', column]).size().rename('captures').reset_index().to_dict('records')
            for variant, column in [('all', 'counterpart_n_canonical_views'), ('different_family', 'different_family_counterpart_n_canonical_views')]},
        gallery_separate=section(frame[frame.query_gallery]),
        random_source_to_counterpart_family=pd.crosstab(random.family, random.counterpart_family).to_dict(),
        random_counterpart_reuse={variant: [dict(capture_id=int(cid), query_count=int(count),
            support=float(cs.loc[cid, 'supported_cell_fraction']), supported_views=int(cs.loc[cid, 'n_supported_views']),
            source=cs.loc[cid, 'source'], profile_norm=float(norms.loc[cid]))
            for cid, count in random.loc[random[column] >= 0, column].value_counts().items()]
            for variant, column in [('all', 'counterpart_id'), ('different_family', 'different_family_counterpart_id')]},
        random_curves=curve_correlations, one_patch_stress_cases=one_patch,
        paired_rows=records,
        checks=dict(complete_scan=True, results_receipt=True, original_query_binding=True,
                    query_support_binding=True, selected_counterpart_support_alignment=True),
        provenance={name: dict(path=str(out / name), sha256=sha(out / name)) for name in [
            'RESULTS.json', 'RESULTS.npz', 'QUERY.json', 'QUERY_SUPPORT.json',
            'COUNTERPART_SUPPORT.json', 'selected_metadata.parquet', 'selected_profiles.npy']},
        producer=dict(path=str(Path(__file__)), sha256=sha(__file__)),
        limits=[
            'These are descriptive correlations. Repeated acquisition groups and small within-source samples prevent treating all observations as independent replicates.',
            'Mask coverage is not semantic quality or a calibrated uncertainty estimate; natural missing regions can covary with content and source.',
            'A different-family restriction changes both available content and reference size. Its distance increase does not isolate source bias by itself.',
            'Profile norm and native distance share the same coordinate scale. Their correlation alone does not identify a cause.',
            'Capture profiles average supported canonical views. Panorama-to-single-view comparisons can differ through directional averaging independently of masks or provider; observed view-count pairings are reported without changing comparison eligibility.',
            'Nearest counterparts establish mathematical proximity, not human-perceived equivalence. No thresholds, exclusions, residualization or geometry changes were applied.'],
        seconds=time.monotonic() - started)
    write(out / 'SUPPORT_AUDIT.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    args = parser.parse_args()
    result = audit(args.output)
    print(json.dumps(dict(output=str(args.output / 'SUPPORT_AUDIT.json'), seconds=result['seconds'],
                         random_queries=result['random']['n'], one_patch_cases=len(result['one_patch_stress_cases']))))


if __name__ == '__main__':
    main()
