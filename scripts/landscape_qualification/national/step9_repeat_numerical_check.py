#!/usr/bin/env python3
"""Independent numerical replay of the frozen Step 9 repeat-place endpoints.

This checker deliberately has no dependency on the analysis implementation. It
reads the frozen plan, producer rows, and saved measurement moments only after
the outcome handoff. No images, GPU, fitting, or dense pairwise matrices.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_repeat_validation_20261230')
RTOL = 1e-8
ROUND_ULPS = 64


def capture_path(key: str, width: int, phase: str | None = None) -> Path:
    digest = hashlib.sha256(key.encode('utf-8')).hexdigest()
    base = ROOT / 'measurement' / 'units' / digest / f'w{width}'
    return base / 'positioned_mean.npz' if phase is None else base / phase / 'moments.npz'


class MomentCache:
    """Bounded decoded-array cache, with explicit compressed read accounting."""

    def __init__(self, max_bytes: int = 8 * (1024**3)) -> None:
        self.data: dict[tuple[str, int, str | None, str], np.ndarray] = {}
        self.order: list[tuple[str, int, str | None, str]] = []
        self.bytes = 0
        self.max_bytes = max_bytes
        self.compressed_read_bytes = 0
        self.files_opened: set[str] = set()

    def get(self, key: str, width: int, family: str, phase: str | None = None) -> np.ndarray:
        token = (key, width, phase, family)
        if token in self.data:
            return self.data[token]
        path = capture_path(key, width, phase)
        with np.load(path, allow_pickle=False) as npz:
            value = np.array(npz[family], copy=True)
        if not np.issubdtype(value.dtype, np.number) or value.ndim != 3:
            raise ValueError(f'invalid_moments:{path}:{family}:shape={value.shape}:dtype={value.dtype}')
        if not np.isfinite(value).all():
            raise ValueError(f'nonfinite_moments:{path}:{family}')
        if str(path) not in self.files_opened:
            self.files_opened.add(str(path))
            self.compressed_read_bytes += path.stat().st_size
        while self.bytes + value.nbytes > self.max_bytes and self.order:
            old = self.order.pop(0)
            self.bytes -= self.data.pop(old).nbytes
        if value.nbytes <= self.max_bytes:
            self.data[token] = value
            self.order.append(token)
            self.bytes += value.nbytes
        return value


def inner(a: np.ndarray, b: np.ndarray) -> complex:
    return np.vdot(a.reshape(-1), b.reshape(-1))


def kernel(a: np.ndarray, b: np.ndarray, kind: str) -> float:
    """Independent moments-to-kernel implementation from the protocol."""
    if a.shape != b.shape:
        raise ValueError(f'moment_shape_mismatch:{a.shape}:{b.shape}')
    if kind == 'content':
        return float(inner(a[:, 0, 0], b[:, 0, 0]).real)
    if kind == 'k2':
        return float(abs(inner(a[:, :, 1], b[:, :, 1])) ** 2
                     + abs(inner(a[:, :, 2], b[:, :, 2])) ** 2)
    if kind == 'k3':
        z1 = inner(a[:, :, 1], b[:, :, 1])
        z2 = inner(a[:, :, 2], b[:, :, 2])
        return float((z1 * z1 * z2.conjugate()).real)
    if kind == 'vertical1':
        return float(inner(a[:, 1, 0], b[:, 1, 0]).real)
    if kind == 'vertical2':
        return float(inner(a[:, 2, 0], b[:, 2, 0]).real)
    raise ValueError(f'unknown_kernel:{kind}')


def four_features(cache: MomentCache, keys: tuple[str, str, str, str],
                  width: int, family: str, phase: str | None = None) -> tuple[np.ndarray, ...]:
    return tuple(cache.get(key, width, family, phase) for key in keys)


def endpoint(features: tuple[np.ndarray, ...], kind: str,
             normalized: bool = False) -> dict[str, float]:
    """Return C and three mean squared-distance categories for iA,iB,jA,jB."""
    a, b, c, d = features
    vectors = (a, b, c, d)
    self_k = [kernel(x, x, kind) for x in vectors]
    if normalized and any(x <= 0 for x in self_k):
        raise ValueError(f'nonpositive_self_kernel:{kind}:{self_k}')

    def k(i: int, j: int) -> float:
        v = kernel(vectors[i], vectors[j], kind)
        return v / math.sqrt(self_k[i] * self_k[j]) if normalized else v

    def dist(i: int, j: int) -> float:
        return k(i, i) + k(j, j) - 2 * k(i, j)

    # Direct cross-products, separately checked via the distance identity.
    c_direct = k(0, 1) - k(0, 3) - k(2, 1) + k(2, 3)
    d_same_place = (dist(0, 1) + dist(2, 3)) / 2
    d_same_visit = (dist(0, 2) + dist(1, 3)) / 2
    d_cross_visit = (dist(0, 3) + dist(2, 1)) / 2
    c_distance = (dist(0, 3) + dist(2, 1) - dist(0, 1) - dist(2, 3)) / 2
    scale = 1.0 if normalized else max(abs(x) for x in self_k)
    assert_close(c_direct, c_distance, 'internal_distance_identity', scale=scale)
    return {'C': c_direct, 'same_place': d_same_place,
            'same_visit': d_same_visit, 'cross_visit': d_cross_visit,
            '_roundoff_scale': scale}


def invariant_feature_mean(cache: MomentCache, keys: tuple[str, str, str, str],
                           width: int, family: str, kind: str,
                           normalized: bool = False) -> dict[str, float]:
    """Average the four phase cross-kernels, not the phase moments."""
    phase_features = [four_features(cache, keys, width, family, phase)
                      for phase in ('p000', 'p045')]
    # Each observation has a two-component mean feature in the kernel Hilbert
    # space, so every pairwise kernel is a quarter-sum of phase cross-kernels.
    def raw(i: int, j: int) -> float:
        return sum(kernel(xs[i], ys[j], kind)
                   for xs in phase_features for ys in phase_features) / 4
    self_k = [raw(i, i) for i in range(4)]
    if normalized and any(x <= 0 for x in self_k):
        raise ValueError(f'nonpositive_invariant_self:{family}:{kind}:{self_k}')

    def k(i: int, j: int) -> float:
        v = raw(i, j)
        return v / math.sqrt(self_k[i] * self_k[j]) if normalized else v

    def dist(i: int, j: int) -> float:
        return k(i, i) + k(j, j) - 2 * k(i, j)

    c = k(0, 1) - k(0, 3) - k(2, 1) + k(2, 3)
    scale = 1.0 if normalized else max(abs(x) for x in self_k)
    assert_close(c, (dist(0, 3) + dist(2, 1) - dist(0, 1) - dist(2, 3)) / 2,
                 'internal_invariant_distance_identity', scale=scale)
    return {'C': c, 'same_place': (dist(0, 1) + dist(2, 3)) / 2,
            'same_visit': (dist(0, 2) + dist(1, 3)) / 2,
            'cross_visit': (dist(0, 3) + dist(2, 1)) / 2,
            '_roundoff_scale': scale}


def assert_close(expected: float, observed: float, label: str, *, scale: float = 0.0) -> None:
    if not math.isfinite(expected) or not math.isfinite(observed):
        raise AssertionError(json.dumps({'failure': 'nonfinite_comparison', 'label': label,
                                         'expected': expected, 'observed': observed}))
    if not math.isfinite(scale) or scale < 0:
        raise ValueError(f'invalid_roundoff_scale:{label}:{scale}')
    error = abs(expected - observed)
    relative_allowance = RTOL * max(abs(expected), abs(observed))
    roundoff_allowance = ROUND_ULPS * np.finfo(np.float64).eps * scale
    allowance = relative_allowance + roundoff_allowance
    if error > allowance:
        raise AssertionError(json.dumps({'failure': 'numerical_mismatch', 'label': label,
                                         'expected': expected, 'observed': observed,
                                         'absolute_error': error, 'scale': scale,
                                         'relative_allowance': relative_allowance,
                                         'roundoff_allowance': roundoff_allowance,
                                         'allowance': allowance}))


def load_json(path: Path):
    with path.open() as f:
        return json.load(f)


def load_jsonl(path: Path):
    with path.open() as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as exc:
                    raise ValueError(f'invalid_jsonl:{path}:{line_no}') from exc


def pair_means(rows: list[dict], keys: tuple[str, ...], value: str) -> dict[tuple, float]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in keys)].append(float(row[value]))
    return {k: math.fsum(v) / len(v) for k, v in grouped.items()}


def equally_nested_mean(rows: list[dict], levels: tuple[str, ...], value: str) -> float:
    """Equal weight at each level, from place up through datepair/area."""
    work = [(tuple(row[k] for k in levels), float(row[value])) for row in rows]
    for depth in range(len(levels), 0, -1):
        grouped = defaultdict(list)
        for key, val in work:
            grouped[key[:depth]].append(val)
        work = [(key[:-1], math.fsum(vals) / len(vals)) for key, vals in grouped.items()]
    if len(work) != 1:
        raise AssertionError(f'nested_mean_internal:{levels}:{len(work)}')
    return work[0][1]


def size_preflight(paths: list[Path], limit: int) -> dict:
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(json.dumps({'failure': 'missing_features', 'paths': missing[:20],
                                            'missing_count': len(missing)}))
    sizes = {str(p): p.stat().st_size for p in paths}
    total = sum(sizes.values())
    if total > limit:
        raise RuntimeError(json.dumps({'failure': 'feature_read_budget_exceeded',
                                       'forecast_bytes': total, 'limit_bytes': limit,
                                       'file_count': len(paths)}))
    return {'file_count': len(paths), 'compressed_bytes_forecast': total,
            'compressed_bytes_limit': limit}


STAT_FIELDS = {'C': 'C', 'same_place': 'same_place_cross_visit_distance',
               'same_visit': 'same_visit_between_place_distance',
               'cross_visit': 'cross_visit_between_place_distance'}


def quartet_keys(q: dict, pair_by_id: dict[str, dict]) -> tuple[str, str, str, str]:
    a, b = pair_by_id[q['pair_a']], pair_by_id[q['pair_b']]
    return (a['early_key'], a['late_key'], b['early_key'], b['late_key'])


def pair_lookup(stratum: dict) -> dict[str, dict]:
    return {p['pair_id']: p for p in stratum['repeat_pairs']}


def metric_kind(metric: str) -> str:
    m = metric.lower().replace('-', '').replace('_', '')
    if 'content' in m or m in ('m0ell0', 'm0'):
        return 'content'
    if 'k2' in m or 'quadratic' in m:
        return 'k2'
    if 'k3' in m or 'cubic' in m:
        return 'k3'
    if 'vertical1' in m or 'ell1' in m:
        return 'vertical1'
    if 'vertical2' in m or 'ell2' in m:
        return 'vertical2'
    raise ValueError(f'unmapped_metric:{metric}')


def family_npz_key(family: str) -> str:
    allowed = {'dense', 'national_sparse', 'cls_raw_L12', 'cls_conditional_L12',
               'cls_raw_L18', 'cls_conditional_L18'}
    if family not in allowed:
        raise ValueError(f'unmapped_family:{family}')
    return 'primary_unmasked_geometry_' + family


def qkey(q: dict) -> tuple[str, str]:
    return (q['pair_a'], q['pair_b'])


def row_qkey(row: dict) -> tuple[str, str]:
    return (row['pair_a'], row['pair_b'])


def weighted_place_mean(quartets: list[dict], values: list[float]) -> dict[str, float]:
    """Average partner contrasts per place before giving places equal weight."""
    grouped = defaultdict(list)
    for q, v in zip(quartets, values, strict=True):
        grouped[q['place_a']].append(v)
        grouped[q['place_b']].append(v)
    return {place: math.fsum(v) / len(v) for place, v in grouped.items()}


def weighted_place_overall(quartets: list[dict], values: list[float]) -> float:
    means = weighted_place_mean(quartets, values)
    return math.fsum(means.values()) / len(means)


def check_row(cache: MomentCache, row: dict, stratum: dict,
              quartet: dict, pair_by_id: dict[str, dict]) -> None:
    keys = quartet_keys(quartet, pair_by_id)
    width = stratum['width']
    family = family_npz_key(row['family'])
    kind = metric_kind(row['metric'])
    if row['representation'] == 'positioned_mean':
        calculated = endpoint(four_features(cache, keys, width, family), kind,
                              bool(row['unitnorm']))
    elif row['representation'] == 'invariant_feature_mean':
        calculated = invariant_feature_mean(cache, keys, width, family, kind,
                                            bool(row['unitnorm']))
    else:
        raise ValueError(f'unknown_representation:{row["representation"]}')
    label = (f'{stratum["stratum_id"]}:{row["family"]}:{row["metric"]}:'
             f'{row["representation"]}:unitnorm={row["unitnorm"]}:'
             f'{row["collection"]}:{qkey(quartet)}')
    for key, field in STAT_FIELDS.items():
        assert_close(calculated[key], float(row[field]), f'{label}:{field}',
                     scale=calculated['_roundoff_scale'])


def verify_stratum_means(rows: list[dict], summary: dict) -> int:
    """Replay all row-to-summary quartet means without opening any features."""
    group_fields = ('stratum_id', 'family', 'metric', 'representation',
                    'unitnorm', 'collection')
    by_group = defaultdict(list)
    for row in rows:
        by_group[tuple(row[k] for k in group_fields)].append(row)
    summaries = summary['stratum_summaries']
    if len(summaries) != len(by_group):
        raise AssertionError(json.dumps({'failure': 'summary_group_count',
                                         'rows_groups': len(by_group),
                                         'summary_groups': len(summaries)}))
    checked = 0
    for item in summaries:
        key = tuple(item[k] for k in group_fields)
        member = by_group[key]
        if not member:
            raise AssertionError(f'summary_without_rows:{key}')
        for stat, field in STAT_FIELDS.items():
            components = [float(row[field]) for row in member]
            value = math.fsum(components) / len(components)
            reported = item['summary']['quartet_mean'][field]
            assert_close(value, float(reported), f'quartet_mean:{key}:{field}',
                         scale=math.fsum(abs(x) for x in components) / len(components))
            checked += 1
    return checked


def verify_place_means(rows: list[dict], results: dict, plan: dict) -> int:
    by_sid = {s['stratum_id']: s for s in plan['strata']}
    group_fields = ('stratum_id', 'family', 'metric', 'representation',
                    'unitnorm', 'collection')
    by_group = defaultdict(list)
    for row in rows:
        by_group[tuple(row[k] for k in group_fields)].append(row)
    checked = 0
    for item in results['stratum_summaries']:
        key = tuple(item[k] for k in group_fields)
        s = by_sid[item['stratum_id']]
        universe = s['all_quartets'] if item['collection'] == 'all' else s['greedy_quartets']
        qmap = {qkey(q): q for q in universe}
        member = by_group[key]
        quartets = []
        for row in member:
            q = qmap.get(row_qkey(row)) or qmap.get(tuple(reversed(row_qkey(row))))
            if q is None:
                raise AssertionError(f'place_mean_missing_quartet:{key}:{row_qkey(row)}')
            quartets.append(q)
        place_means = weighted_place_mean(quartets, [float(r['C']) for r in member])
        report = item['summary']['place_equal']
        calculated = math.fsum(place_means.values()) / len(place_means)
        assert_close(calculated, float(report['value']), f'place_equal:{key}',
                     scale=math.fsum(abs(x) for x in place_means.values()) / len(place_means))
        if len(place_means) != int(report['distinct_places']):
            raise AssertionError(f'place_count:{key}:{len(place_means)}:{report["distinct_places"]}')
        counts = defaultdict(int)
        for q in quartets:
            counts[q['place_a']] += 1
            counts[q['place_b']] += 1
        biggest = max(counts.values()) / len(quartets)
        assert_close(biggest, float(report['largest_place_quartet_share']),
                     f'largest_place_quartet_share:{key}', scale=biggest)
        checked += 3
    return checked


def select_replay_rows(rows: list[dict], plan: dict) -> list[dict]:
    """All registered primary/sensitivity rows; deterministic secondary probes."""
    by_group = defaultdict(list)
    for row in rows:
        group = (row['stratum_id'], row['family'], row['metric'],
                 row['representation'], bool(row['unitnorm']), row['collection'])
        by_group[group].append(row)
    selected = []
    by_sid = {s['stratum_id']: s for s in plan['strata']}
    for group, members in sorted(by_group.items()):
        sid, family, metric, representation, unitnorm, collection = group
        # Both descriptive endpoints are primary across both arms. Replay every
        # quartet in all and greedy collections and each of three settings.
        if family == 'dense' and metric_kind(metric) in ('content', 'k2'):
            selected.extend(members)
        else:
            stratum = by_sid[sid]
            universe = stratum['all_quartets'] if collection == 'all' else stratum['greedy_quartets']
            rank = {qkey(q): index for index, q in enumerate(universe)}
            ordered = sorted(members, key=lambda r: rank.get(row_qkey(r),
                                                              rank.get(tuple(reversed(row_qkey(r))), 10**12)))
            for idx in sorted({0, len(ordered)//2, len(ordered)-1}):
                selected.append(ordered[idx])
    return selected


def assert_endpoint_coverage(rows: list[dict], plan: dict) -> dict:
    """Fail on omitted primary rows/settings, before opening any feature file."""
    counts = defaultdict(int)
    observed_pairs = defaultdict(set)
    for row in rows:
        if row['family'] == 'dense' and metric_kind(row['metric']) in ('content', 'k2'):
            key = (row['stratum_id'], row['metric'], row['representation'],
                   bool(row['unitnorm']), row['collection'])
            counts[key] += 1
            observed_pairs[key].add(frozenset(row_qkey(row)))
    settings = (('positioned_mean', False), ('positioned_mean', True),
                ('invariant_feature_mean', False))
    expected = {}
    expected_pairs = {}
    for s in plan['strata']:
        for metric in ('content', 'K2'):
            for representation, unitnorm in settings:
                for collection, qs in (('all', s['all_quartets']),
                                       ('greedy', s['greedy_quartets'])):
                    expected[(s['stratum_id'], metric, representation,
                              unitnorm, collection)] = len(qs)
                    expected_pairs[(s['stratum_id'], metric, representation,
                                    unitnorm, collection)] = {frozenset(qkey(q)) for q in qs}
    missing = {str(k): (v, counts.get(k, 0)) for k, v in expected.items()
               if counts.get(k, 0) != v}
    pair_failures = {str(k): {'expected_distinct': len(v),
                              'observed_distinct': len(observed_pairs.get(k, set()))}
                     for k, v in expected_pairs.items() if observed_pairs.get(k, set()) != v}
    unexpected = {str(k): v for k, v in counts.items() if k not in expected}
    if missing or unexpected or pair_failures:
        raise AssertionError(json.dumps({'failure': 'primary_endpoint_coverage',
                                         'expected_rows': sum(expected.values()),
                                         'observed_rows': sum(counts.values()),
                                         'missing_or_wrong_count': dict(list(missing.items())[:20]),
                                         'missing_or_duplicate_quartets': dict(list(pair_failures.items())[:20]),
                                         'unexpected': dict(list(unexpected.items())[:20])}))
    return {'strata': len(plan['strata']), 'primary_groups': len(expected),
            'primary_rows': sum(expected.values())}


def assert_secondary_coverage(rows: list[dict], plan: dict) -> dict:
    """Require every registered secondary family/metric before sampling rows."""
    configured = {'dense': ('K3', 'vertical1', 'vertical2'),
                  'national_sparse': ('content', 'K2', 'K3'),
                  'cls_raw_L12': ('content', 'K2'),
                  'cls_conditional_L12': ('content', 'K2'),
                  'cls_raw_L18': ('content', 'K2'),
                  'cls_conditional_L18': ('content', 'K2')}
    expected = {}
    for s in plan['strata']:
        for family, metrics in configured.items():
            for metric in metrics:
                for collection, qs in (('all', s['all_quartets']),
                                       ('greedy', s['greedy_quartets'])):
                    expected[(s['stratum_id'], family, metric,
                              'positioned_mean', False, collection)] = len(qs)
    counts = defaultdict(int)
    for row in rows:
        if (row['family'], row['metric']) in {(f, m) for f, ms in configured.items() for m in ms}:
            key = (row['stratum_id'], row['family'], row['metric'],
                   row['representation'], bool(row['unitnorm']), row['collection'])
            counts[key] += 1
    failures = {str(k): (v, counts.get(k, 0)) for k, v in expected.items()
                if counts.get(k, 0) != v}
    if failures or any(k not in expected for k in counts):
        raise AssertionError(json.dumps({'failure': 'secondary_endpoint_coverage',
                                         'expected_rows': sum(expected.values()),
                                         'observed_rows': sum(counts.values()),
                                         'missing_or_wrong_count': dict(list(failures.items())[:20])}))
    return {'secondary_groups': len(expected), 'secondary_rows': sum(expected.values())}


def assert_control_coverage(results: dict, plan: dict) -> tuple[list[dict], dict]:
    expected = {(s['stratum_id'], metric): len(s['control']['draws'])
                for s in plan['strata'] if s['control']['status'] == 'frozen'
                for metric in ('content', 'K2')}
    actual = {}
    for item in results.get('wrong_place_controls', []):
        if item.get('family') != 'dense' or item.get('metric') not in ('content', 'K2'):
            continue
        key = (item['stratum_id'], item['metric'])
        if key in actual:
            raise AssertionError(f'duplicate_control_group:{key}')
        actual[key] = item
    errors = {}
    for key, expected_draws in expected.items():
        item = actual.get(key)
        if item is None or item.get('status') != 'descriptive_generated_reference':
            errors[str(key)] = {'expected_draws': expected_draws,
                                'observed_status': None if item is None else item.get('status')}
        elif len(item.get('draws', [])) != expected_draws:
            errors[str(key)] = {'expected_draws': expected_draws,
                                'observed_draws': len(item.get('draws', []))}
    if errors:
        raise AssertionError(json.dumps({'failure': 'wrong_place_control_coverage',
                                         'expected_groups': len(expected),
                                         'observed_groups': len(actual),
                                         'errors': dict(list(errors.items())[:20])}))
    supported = [actual[key] for key in sorted(expected)]
    return supported, {'supported_strata': len(expected)//2,
                       'control_groups': len(expected),
                       'draws_to_verify': sum(expected.values()),
                       'retained_comparisons_per_metric': sum(
                           d['retained_count'] for s in plan['strata']
                           if s['control']['status'] == 'frozen'
                           for d in s['control']['draws'])}


def replay_wrong_place(cache: MomentCache, stratum: dict, family: str,
                       kind: str, reported: dict) -> int:
    """Replay every frozen draw on exactly its retained original comparisons."""
    if stratum['control']['status'] != 'frozen':
        return 0
    pair_by_id = pair_lookup(stratum)
    by_pair = {p['place_id']: p for p in stratum['repeat_pairs']}
    all_quartets = {qkey(q): q for q in stratum['all_quartets']}
    place_ids = stratum['control']['place_ids']
    width = stratum['width']
    npz_key = family_npz_key(family)
    reported_draws = reported['draws']
    if len(reported_draws) != len(stratum['control']['draws']):
        raise AssertionError(f'wrong_place_draw_count:{stratum["stratum_id"]}')
    checked = 0
    for draw_no, (draw, report) in enumerate(zip(stratum['control']['draws'], reported_draws, strict=True)):
        assigned = dict(zip(place_ids, draw['assignment_place_ids'], strict=True))
        qs = []
        observed = []
        wrong = []
        self_scales = []
        for pa, pb in draw['retained_pair_id_pairs']:
            q = all_quartets.get((pa, pb)) or all_quartets.get((pb, pa))
            if q is None:
                raise AssertionError(f'control_comparison_absent:{stratum["stratum_id"]}:{pa}:{pb}')
            p_a, p_b = pair_by_id[pa], pair_by_id[pb]
            original = (p_a['early_key'], p_a['late_key'], p_b['early_key'], p_b['late_key'])
            reassigned = (p_a['early_key'], by_pair[assigned[p_a['place_id']]]['late_key'],
                          p_b['early_key'], by_pair[assigned[p_b['place_id']]]['late_key'])
            obs_endpoint = endpoint(four_features(cache, original, width, npz_key), kind)
            wrong_endpoint = endpoint(four_features(cache, reassigned, width, npz_key), kind)
            observed.append(obs_endpoint['C'])
            wrong.append(wrong_endpoint['C'])
            self_scales.extend((obs_endpoint['_roundoff_scale'], wrong_endpoint['_roundoff_scale']))
            qs.append(q)
        obs_mean = weighted_place_overall(qs, observed)
        wrong_mean = weighted_place_overall(qs, wrong)
        moment_scale = max(self_scales, default=0.0)
        obs_aggregation_scale = math.fsum(abs(x) for x in observed) / len(observed)
        wrong_aggregation_scale = math.fsum(abs(x) for x in wrong) / len(wrong)
        assert_close(obs_mean, float(report['observed_same_mask_place_equal_C']),
                     f'control_observed:{stratum["stratum_id"]}:{family}:{kind}:{draw_no}',
                     scale=max(moment_scale, obs_aggregation_scale))
        assert_close(wrong_mean, float(report['wrong_place_place_equal_C']),
                     f'control_reassigned:{stratum["stratum_id"]}:{family}:{kind}:{draw_no}',
                     scale=max(moment_scale, wrong_aggregation_scale))
        if int(report['retained_count']) != len(qs):
            raise AssertionError(f'control_retention_count:{stratum["stratum_id"]}:{draw_no}')
        assert_close(float(draw['retained_fraction']), float(report['retained_fraction']),
                     f'control_retention_fraction:{stratum["stratum_id"]}:{draw_no}',
                     scale=float(draw['retained_fraction']))
        checked += 2
    return checked


def required_feature_paths(plan: dict, replay_rows: list[dict],
                           wrong_controls: list[dict]) -> list[Path]:
    by_sid = {s['stratum_id']: s for s in plan['strata']}
    needed = set()
    for row in replay_rows:
        s = by_sid[row['stratum_id']]
        pairs = pair_lookup(s)
        universe = s['all_quartets'] if row['collection'] == 'all' else s['greedy_quartets']
        qmap = {qkey(q): q for q in universe}
        q = qmap.get(row_qkey(row)) or qmap.get(tuple(reversed(row_qkey(row))))
        if q is None:
            raise AssertionError(f'row_quartet_absent:{row["stratum_id"]}:{row_qkey(row)}')
        phases = ('p000', 'p045') if row['representation'] == 'invariant_feature_mean' else (None,)
        for key in quartet_keys(q, pairs):
            for phase in phases:
                needed.add(capture_path(key, s['width'], phase))
    for item in wrong_controls:
        s = by_sid[item['stratum_id']]
        if s['control']['status'] != 'frozen':
            continue
        pairs = pair_lookup(s)
        for draw in s['control']['draws']:
            for pa, pb in draw['retained_pair_id_pairs']:
                for p in (pairs[pa], pairs[pb]):
                    needed.add(capture_path(p['early_key'], s['width']))
                    needed.add(capture_path(p['late_key'], s['width']))
    return sorted(needed)


def run() -> dict:
    started = time.monotonic()
    plan_path = ROOT / 'analysis' / 'plan.json'
    rows_path = ROOT / 'analysis' / 'rows.jsonl'
    results_path = ROOT / 'analysis' / 'results.json'
    for path in (plan_path, rows_path, results_path):
        if not path.is_file():
            raise FileNotFoundError(f'producer_output_missing:{path}')
    metadata_sizes = {str(p): p.stat().st_size for p in (plan_path, rows_path, results_path)}
    if metadata_sizes[str(plan_path)] > 25 * (1024**2):
        raise RuntimeError(json.dumps({'failure': 'initial_metadata_read_budget_exceeded',
                                       'forecast_bytes': metadata_sizes[str(plan_path)],
                                       'limit_bytes': 25 * (1024**2)}))
    output_bytes = metadata_sizes[str(rows_path)] + metadata_sizes[str(results_path)]
    if output_bytes > 512 * (1024**2):
        raise RuntimeError(json.dumps({'failure': 'producer_output_read_budget_exceeded',
                                       'forecast_bytes': output_bytes,
                                       'limit_bytes': 512 * (1024**2),
                                       'files': metadata_sizes}))
    plan = load_json(plan_path)
    rows = list(load_jsonl(rows_path))
    results = load_json(results_path)
    by_sid = {s['stratum_id']: s for s in plan['strata']}
    primary_coverage = assert_endpoint_coverage(rows, plan)
    secondary_coverage = assert_secondary_coverage(rows, plan)
    replay_rows = select_replay_rows(rows, plan)
    wrong_controls, control_coverage = assert_control_coverage(results, plan)
    preflight = size_preflight(required_feature_paths(plan, replay_rows, wrong_controls),
                               3 * (1024**3))
    cache = MomentCache()
    verified_rows = 0
    for row in replay_rows:
        s = by_sid[row['stratum_id']]
        pairs = pair_lookup(s)
        universe = s['all_quartets'] if row['collection'] == 'all' else s['greedy_quartets']
        qmap = {qkey(q): q for q in universe}
        q = qmap.get(row_qkey(row)) or qmap.get(tuple(reversed(row_qkey(row))))
        check_row(cache, row, s, q, pairs)
        verified_rows += 1
    verified_summary_values = verify_stratum_means(rows, results)
    verified_summary_values += verify_place_means(rows, results, plan)
    verified_control_values = 0
    for item in wrong_controls:
        s = by_sid[item['stratum_id']]
        verified_control_values += replay_wrong_place(cache, s, item['family'],
                                                      metric_kind(item['metric']), item)
    return {'status': 'pass', 'schema': 'step9_independent_numerical_check/1',
            'verified_rows': verified_rows,
            'verified_summary_values': verified_summary_values,
            'verified_control_values': verified_control_values,
            'primary_coverage': primary_coverage,
            'secondary_coverage': secondary_coverage,
            'control_coverage': control_coverage,
            'metadata_bytes': metadata_sizes,
            'preflight': preflight,
            'compressed_bytes_opened': cache.compressed_read_bytes,
            'decoded_cache_peak_bound_bytes': cache.max_bytes,
            'elapsed_seconds': time.monotonic() - started}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--schema-only', action='store_true',
                        help='Print the available output schemas without reading features')
    args = parser.parse_args()
    if args.root != ROOT:
        raise ValueError('checker_root_is_bound_to_frozen_step9_evidence')
    if args.schema_only:
        for name in ('analysis/plan.json', 'analysis/results.json', 'analysis/rows.jsonl'):
            path = ROOT / name
            if not path.exists():
                print(json.dumps({'path': name, 'status': 'missing'}))
                continue
            print(json.dumps({'path': name, 'bytes': path.stat().st_size}))
        return
    out = ROOT / 'independent' / 'numerical_check.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        receipt = run()
    except Exception as exc:
        try:
            failure = json.loads(str(exc))
        except ValueError:
            failure = {'failure': type(exc).__name__, 'detail': str(exc)}
        receipt = {'status': 'fail', 'schema': 'step9_independent_numerical_check/1',
                   'error': failure, 'traceback': traceback.format_exc(limit=8)}
    temp = out.with_suffix('.json.tmp')
    temp.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    os.replace(temp, out)
    print(json.dumps(receipt, sort_keys=True))
    if receipt['status'] != 'pass':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
