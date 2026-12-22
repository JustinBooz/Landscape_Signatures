#!/usr/bin/env python3
"""Bounded exploratory conjunctions in the frozen national reference bank.

No photographs, sparse tokens, model fitting, GPU operations or national score
passes occur here. Discovery selects definitions; a spatially separated check
partition describes their transfer. This is not a sealed confirmatory test.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import threading
import time

import numpy as np
from threadpoolctl import threadpool_limits

ALGORITHM = 'national-pattern-conjunction-v1'
SPLIT_SEED = 2026101401
TAILS = (.05, .1, .2)
SOURCE_NAMES = ('google', 'mapillary_pano', 'mapillary_pano_ch', 'apple',
                'commons', 'flickr', 'mapillary_sequence', 'mapillary_expansion')
WORDS = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007/release/words_v2_20261009')
REGISTRATION = Path(__file__).resolve().parents[2] / 'v2/national_pattern_workbench_registration_20261013.md'
MEANING = ('New-place/acquisition-disjoint exploratory diagnostic within the frozen reference bank; '
           'not independence from model training, sealed confirmation, national prevalence, '
           'or certification of landscape meaning. Capture means can combine different views.')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temp.open('w') as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    temp.replace(path)


def seal(value):
    return dict(value, payload_sha256=digest(value))


def read_sealed(path):
    value = json.loads(Path(path).read_text())
    expected = value.pop('payload_sha256', None)
    if expected != digest(value):
        raise ValueError('Pattern cache payload changed: ' + Path(path).name)
    return value


def splitmix(values):
    with np.errstate(over='ignore'):
        z = np.asarray(values, dtype=np.uint64) + np.uint64(0x9e3779b97f4a7c15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)
        return z ^ (z >> np.uint64(31))


def geographic_split(e, n, groups, seed=SPLIT_SEED):
    """0=discovery, 1=check, 2=check excluded for a discovery acquisition group."""
    xy = np.column_stack([e, n]).astype(np.float64)
    if not np.isfinite(xy).all():
        raise ValueError('Nonfinite capture coordinates')
    blocks = np.floor(xy / 10000.).astype(np.int64)
    unique, block_index = np.unique(blocks, axis=0, return_inverse=True)
    bits = np.asarray([hashlib.sha256(f'{seed}:{a}:{b}'.encode()).digest()[0] & 1
                       for a, b in unique], dtype=np.uint8)
    raw = bits[block_index]
    groups = np.asarray(groups, dtype=np.int64)
    discovery_groups = np.unique(groups[(raw == 0) & (groups >= 0)])
    excluded = (raw == 1) & (groups >= 0) & np.isin(groups, discovery_groups)
    split = raw.copy(); split[excluded] = 2
    meta = dict(seed=seed, block_m=10000,
        rule='floor(LV95 coordinates/10000); SHA256(seed:block_e:block_n) first-byte parity',
        discovery_n=int((split == 0).sum()), check_n=int((split == 1).sum()),
        check_before_group_exclusion=int((raw == 1).sum()),
        check_excluded_acquisition_rows=int(excluded.sum()),
        check_excluded_acquisition_groups=int(len(np.unique(groups[excluded]))),
        discovery_blocks=int(np.unique(block_index[split == 0]).size),
        check_blocks=int(np.unique(block_index[split == 1]).size),
        discovery_unknown_group_n=int(((split == 0) & (groups < 0)).sum()),
        check_unknown_group_n=int(((split == 1) & (groups < 0)).sum()),
        unknown_group_caveat='Unknown acquisition groups remain visible; their independence is unverified.',
        geographic_caveat='Different 10 km blocks may be adjacent; this is block-disjoint, not a distance-buffered split.',
        partition_labels='New diagnostic hash partition; preliminary release capture labels are not used.',
        meaning=MEANING)
    return split, block_index, unique, meta


def conditional_expected(condition_masks, selected, strata, n_strata):
    """Sum_s n_s * product_j P(condition_j | s), using observed marginals."""
    counts = np.bincount(strata[selected], minlength=n_strata).astype(np.float64)
    probabilities = np.ones(n_strata, np.float64)
    for condition in condition_masks:
        matched = np.bincount(strata[selected & condition], minlength=n_strata)
        probabilities *= np.divide(matched, counts, out=np.zeros_like(counts), where=counts > 0)
    return float(np.dot(counts, probabilities))


def canonical_conditions(conditions, axis_count):
    if not isinstance(conditions, (list, tuple)) or not 2 <= len(conditions) <= 4:
        raise ValueError('Choose two to four distinct axes')
    output = []
    for item in conditions:
        if not isinstance(item, dict):
            raise ValueError('Each condition needs an axis and pole')
        axis, pole = item.get('axis'), item.get('pole')
        if isinstance(axis, bool) or not isinstance(axis, (int, np.integer)) or not 0 <= axis < axis_count:
            raise ValueError('Axis index is outside the frozen representation')
        if pole not in ('high', 'low'):
            raise ValueError('Pole must be high or low')
        output.append(dict(axis=int(axis), pole=pole))
    if len({c['axis'] for c in output}) != len(output):
        raise ValueError('Conditions must use distinct axes')
    return sorted(output, key=lambda c: c['axis'])


class PatternEngine:
    def __init__(self, app, *, words_path=None, replication_path=None):
        started = time.monotonic()
        self.app = app
        self.x, self.ids, self.meta = app.x, np.asarray(app.ids), app.meta
        self.n, self.d = self.x.shape
        if self.n != len(self.meta) or self.n != len(self.ids) or self.d != app.V.shape[1]:
            raise ValueError('Reference profile, metadata and rotation shapes disagree')
        if not np.array_equal(self.ids, self.meta.capture_id.to_numpy()) or len(np.unique(self.ids)) != self.n:
            raise ValueError('Reference identities are misaligned or duplicated')
        self.lock = threading.RLock()
        self.groups = self.meta.group_id.to_numpy(np.int64)
        self.split, self.block_index, self.blocks, self.split_info = geographic_split(
            self.meta.capture_e.to_numpy(), self.meta.capture_n.to_numpy(), self.groups)
        self.discovery = self.split == 0
        self.check = self.split == 1
        if not self.discovery.any() or not self.check.any():
            raise ValueError('Both diagnostic partitions need observations')
        self.support = self.meta.support_fraction.to_numpy(np.float64)
        if not np.isfinite(self.support).all() or np.any((self.support < 0) | (self.support > 1)):
            raise ValueError('Support fraction must be finite and between zero and one')
        self.support_edges = np.quantile(self.support[self.discovery], [.25, .5, .75])
        self.support_bin = np.searchsorted(self.support_edges, self.support, side='left')
        self.views = self.meta.n_supported_views.to_numpy(np.int64)
        if np.any((self.views < 1) | (self.views > 4)):
            raise ValueError('Supported views must be between one and four')
        codes = self.meta.source_code.to_numpy(np.int64)
        if np.any((codes < 0) | (codes >= len(SOURCE_NAMES))):
            raise ValueError('Unknown source code')
        self.family = np.asarray(['mapillary' if SOURCE_NAMES[c].startswith('mapillary') else SOURCE_NAMES[c]
                                  for c in codes])
        families, fi = np.unique(self.family, return_inverse=True)
        self.families = families.tolist()
        raw_strata = fi * 16 + (self.views - 1) * 4 + self.support_bin
        self.strata_values, self.strata = np.unique(raw_strata, return_inverse=True)
        self.n_strata = len(self.strata_values)
        self.strata_info = dict(factors=['source_family', 'supported_view_count', 'support_quartile'],
            source_families=self.families, support_fraction_edges=self.support_edges.tolist(),
            support_quantile_fit='discovery only; shared global boundaries, ties stay together',
            support_bins='0: <=q25; 1: (q25,q50]; 2: (q50,q75]; 3: >q75; tied edges may create empty bins',
            baseline='Sum over strata of stratum size × product of observed marginal fractions; descriptive independence baseline, not a fitted null or p-value')
        self.words_path = Path(words_path) if words_path is not None else WORDS / 'words_v2_by_axis.json'
        self.replication_path = Path(replication_path) if replication_path is not None else WORDS / 'words_v2_replication.json'
        self.provenance = dict(app.provenance, pattern_algorithm=ALGORITHM,
            pattern_engine_sha256=file_sha(__file__),
            pattern_registration_sha256=file_sha(REGISTRATION),
            words_sha256=file_sha(self.words_path), word_replication_sha256=file_sha(self.replication_path))
        self.binding = dict(provenance=self.provenance, split_seed=SPLIT_SEED, tails=list(TAILS),
                            strata=self.strata_info, reference_shape=[self.n, self.d])
        self.binding_hash = digest(self.binding)
        self.cache = Path(app.cache) / 'patterns' / self.binding_hash[:20]
        self.cache.mkdir(parents=True, exist_ok=True)
        self.thresholds = None
        self.thresholds_hash = None
        self.prepared_from_cache = None
        self.preparation_seconds = 0.
        self.initialization_seconds = time.monotonic() - started
        self._catalog = None

    def _prepare(self):
        if self.thresholds is not None:
            return
        started = time.monotonic()
        threshold_path = self.cache / 'THRESHOLDS.json'
        self.prepared_from_cache = threshold_path.exists()
        if self.prepared_from_cache:
            record = read_sealed(threshold_path)
            if record['binding'] != self.binding or record['thresholds_sha256'] != digest(record['thresholds']):
                raise ValueError('Pattern threshold cache binding or values changed')
            thresholds = np.asarray(record['thresholds'], np.float64)
        else:
            # At most 32 columns of discovery rows are copied: about 17 MiB
            # for this bank, rather than a new corpus or profile-matrix copy.
            thresholds = np.empty((len(TAILS), 2, self.d), np.float64)
            rows = np.flatnonzero(self.discovery)
            quantiles = np.array([[tail, 1-tail] for tail in TAILS]).ravel()
            for start in range(0, self.d, 32):
                cols = np.arange(start, min(start + 32, self.d))
                values = np.asarray(self.x[np.ix_(rows, cols)], np.float32)
                if not np.isfinite(values).all():
                    raise ValueError('Nonfinite discovery scores')
                q = np.quantile(values, quantiles, axis=0, method='linear')
                thresholds[:, :, cols] = q.reshape(len(TAILS), 2, len(cols))
            serialized = thresholds.tolist()
            write_json(threshold_path, seal(dict(binding=self.binding, thresholds=serialized,
                thresholds_sha256=digest(serialized), split=self.split_info,
                method='np.quantile(method=linear), discovery reference captures only; inclusive <= low and >= high')))
        if thresholds.shape != (3, 2, self.d) or not np.isfinite(thresholds).all():
            raise ValueError('Invalid threshold cache shape or values')
        self.thresholds = thresholds
        self.thresholds_hash = digest(self.thresholds.tolist())
        self.preparation_seconds = time.monotonic() - started

    def _tail(self, tail):
        if isinstance(tail, bool) or not isinstance(tail, (int, float)) or tail not in TAILS:
            raise ValueError('Tail must be 0.05, 0.1 or 0.2')
        return TAILS.index(tail)

    def _frozen_conditions(self, conditions, tail):
        ti = self._tail(tail)
        return [dict(c, axis_number=c['axis'] + 1,
                     threshold=float(self.thresholds[ti, int(c['pole'] == 'high'), c['axis']]),
                     comparison='>=' if c['pole'] == 'high' else '<=') for c in conditions]

    def _masks(self, frozen):
        values = [np.asarray(self.x[:, c['axis']], np.float64) for c in frozen]
        if any(not np.isfinite(v).all() for v in values):
            raise ValueError('Nonfinite selected-axis scores')
        return [(v >= c['threshold']) if c['pole'] == 'high' else (v <= c['threshold'])
                for v, c in zip(values, frozen)]

    def catalog(self):
        with self.lock:
            if self._catalog is None:
                words = json.loads(self.words_path.read_text())
                replication = json.loads(self.replication_path.read_text())
                expected_model = self.provenance.get('model')
                if expected_model is not None and words['meta'].get('model') != expected_model:
                    raise ValueError('Words do not refer to the frozen national model')
                fraction = np.square(np.asarray(self.app.V[2048:, :], np.float64)).sum(axis=0)
                axes = []
                for a in range(self.d):
                    w = words['axes'].get(str(a), {})
                    r = replication['axes'].get(str(a), {})
                    item = dict(axis=a, axis_number=a + 1,
                                variance_share=w.get('variance_share'),
                                configuration_loading_fraction=float(fraction[a]),
                                landcover=w.get('landcover'), terms_half_spearman=r.get('halves_spearman'))
                    for pole in ('high', 'low'):
                        terms = []
                        marks = r.get(pole, {}).get('term_replicated', [])
                        for i, t in enumerate(w.get(pole, {}).get('terms', [])):
                            terms.append(dict(t, selected_term_reproduced_in_both_halves=marks[i] if i < len(marks) else None))
                        item[pole] = dict(terms=terms,
                            cross_half_top_terms_replicated=r.get(pole, {}).get('cross_half_top_terms_replicated'),
                            themes=w.get(pole, {}).get('themes', []))
                    axes.append(item)
                self._catalog = dict(schema='national-pattern-catalog-v1', axes=axes,
                    tails=list(TAILS), split=self.split_info, strata=self.strata_info,
                    provenance=self.provenance, initialization_seconds=self.initialization_seconds,
                    meaning='Measured terms characterize coordinates, not validated semantic names. Configuration loading is a basis fraction, not a semantic arrangement score.',
                    replication_caveat='Per-term/theme marks describe terms selected on all captions and are partly circular. cross_half_top_terms_replicated selects top terms within one half and tests the other.')
            return self._catalog

    def suggest(self, anchor_axis, pole, tail=.1, limit=20, offset=0, min_count=100):
        started = time.monotonic()
        if isinstance(anchor_axis, bool) or not isinstance(anchor_axis, (int, np.integer)) or not 0 <= anchor_axis < self.d:
            raise ValueError('Invalid anchor axis')
        if pole not in ('high', 'low'):
            raise ValueError('Invalid anchor pole')
        for value, low, high, name in [(limit, 1, 100, 'limit'), (offset, 0, 2*self.d, 'offset'),
                                       (min_count, 1, self.n, 'min_count')]:
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or not low <= value <= high:
                raise ValueError('Invalid ' + name)
        ti = self._tail(tail)
        with self.lock, threadpool_limits(limits=4):
            self._prepare()
            condition = self._frozen_conditions([dict(axis=int(anchor_axis), pole=pole)], tail)[0]
            key = digest(dict(binding=self.binding_hash, thresholds=self.thresholds_hash,
                              anchor=condition, tail=tail, min_count=int(min_count)))
            path = self.cache / 'suggestions' / (key + '.json')
            cached = path.exists()
            if cached:
                record = read_sealed(path)
            else:
                rows = np.flatnonzero(self.discovery)
                anchor_values = np.asarray(self.x[rows, anchor_axis], np.float64)
                a = anchor_values >= condition['threshold'] if pole == 'high' else anchor_values <= condition['threshold']
                strata = self.strata[rows]
                ns = np.bincount(strata, minlength=self.n_strata)
                na = np.bincount(strata[a], minlength=self.n_strata)
                row_weight = np.divide(na, ns, out=np.zeros(self.n_strata, float), where=ns > 0)[strata]
                candidates = []
                for start in range(0, self.d, 32):
                    cols = np.arange(start, min(start + 32, self.d))
                    x = np.asarray(self.x[np.ix_(rows, cols)], np.float32)
                    for pi, other_pole in enumerate(('low', 'high')):
                        threshold = self.thresholds[ti, pi, cols]
                        b = x <= threshold if pi == 0 else x >= threshold
                        marginal = b.sum(axis=0); joint = b[a].sum(axis=0)
                        expected = row_weight @ b
                        for j, axis in enumerate(cols):
                            if axis == anchor_axis or joint[j] < min_count:
                                continue
                            exp = float(expected[j])
                            candidates.append(dict(axis=int(axis), axis_number=int(axis) + 1, pole=other_pole,
                                threshold=float(threshold[j]), joint_count=int(joint[j]), anchor_count=int(a.sum()),
                                marginal_count=int(marginal[j]), expected_count=exp,
                                lift=float(joint[j]/exp) if exp > 0 else None,
                                excess_count=float(joint[j] - exp)))
                candidates.sort(key=lambda c: (-(c['lift'] or 0.), -c['joint_count'], c['axis'], c['pole']))
                record = dict(schema='national-pattern-suggestions-v1', anchor=condition,
                    tail=tail, min_count=min_count, candidates=candidates, total=len(candidates),
                    axes_scanned=self.d - 1, poles_scanned=2*(self.d - 1),
                    discovery_n=int(self.discovery.sum()), split=self.split_info, strata=self.strata_info,
                    provenance=self.provenance,
                    meaning='Discovery-only reference-bank nominations ranked by source/view/support-conditional joint lift. No p-values, test-set ranking or semantic certification.',
                    generation_seconds=time.monotonic() - started)
                write_json(path, seal(record))
            result = dict(record, candidates=record['candidates'][offset:offset+limit], offset=offset, limit=limit)
            result['timing'] = dict(seconds=time.monotonic() - started, cached=cached,
                                   preparation_seconds=self.preparation_seconds)
            return result

    def _summary(self, masks, selected, detail=False):
        joint = np.logical_and.reduce(masks) & selected
        count, n = int(joint.sum()), int(selected.sum())
        expected = conditional_expected(masks, selected, self.strata, self.n_strata)
        marginal = [int((m & selected).sum()) for m in masks]
        output = dict(n=n, joint_count=count, joint_fraction=count/n if n else None,
            marginal_counts=marginal, marginal_fractions=[x/n if n else None for x in marginal],
            expected_count=expected, lift=count/expected if expected > 0 else None,
            excess_count=count-expected,
            conditional_joint_fraction=[count/x if x else None for x in marginal],
            known_groups_matched=int(np.unique(self.groups[joint & (self.groups >= 0)]).size),
            unknown_group_matches=int((joint & (self.groups < 0)).sum()),
            blocks_matched=int(np.unique(self.block_index[joint]).size),
            blocks_available=int(np.unique(self.block_index[selected]).size),
            drop_one_counts=[int((np.logical_and.reduce([m for j, m in enumerate(masks) if j != i]) & selected).sum())
                             for i in range(len(masks))])
        if detail:
            for key, values, labels in [('by_source', self.family, self.families),
                                         ('by_view', self.views, [1,2,3,4]),
                                         ('by_support', self.support_bin, [0,1,2,3])]:
                output[key] = [dict(value=label, **self._summary(masks, selected & (values == label))) for label in labels]
        return output

    def _examples(self, eligible, frozen, role, definition_hash, count, check_first=False):
        rows = np.flatnonzero(eligible)
        salt = int(hashlib.sha256((definition_hash + ':' + role).encode()).hexdigest()[:16], 16)
        h = splitmix(self.ids[rows].astype(np.uint64) ^ np.uint64(salt))
        # Deterministic selection, independent of photographic availability or match quality.
        pref = np.where(self.split[rows] == 1, 0, 1) if check_first else np.zeros(len(rows), int)
        ordered = rows[np.lexsort((self.ids[rows], h, pref))]
        taken, groups, blocks = [], set(), set()
        tiers = [ordered[self.split[ordered] == 1], ordered[self.split[ordered] == 0]] if check_first else [ordered]
        for tier in tiers:
            for require_new_block in (True, False):
                for row in tier:
                    g = ('known', int(self.groups[row])) if self.groups[row] >= 0 else ('unknown_capture', int(self.ids[row]))
                    b = int(self.block_index[row])
                    if g in groups or (require_new_block and b in blocks):
                        continue
                    groups.add(g); blocks.add(b); taken.append((int(row), require_new_block))
                    if len(taken) == count:
                        break
                if len(taken) == count:
                    break
            if len(taken) == count:
                break
        out = []
        for row, new_block in taken:
            scores = [float(self.x[row, c['axis']]) for c in frozen]
            passes = [(v >= c['threshold']) if c['pole'] == 'high' else (v <= c['threshold'])
                      for v, c in zip(scores, frozen)]
            out.append(dict(self.app.capture(row), row=row, scores=scores,
                condition_passes=passes, split='discovery' if self.split[row] == 0 else 'check',
                selection_role=role, selection_new_block=new_block,
                interpretation_unit='capture mean across supported views; within-view concurrence not established'))
        return out

    def _freeze(self, definition):
        key = digest(definition)
        path = self.cache / 'definitions' / (key + '.json')
        if path.exists():
            old = json.loads(path.read_text())
            if old.get('definition_hash') != key or old.get('definition') != definition:
                raise ValueError('Immutable candidate definition changed')
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            record = dict(definition_hash=key, definition=definition,
                          created_utc=datetime.now(timezone.utc).isoformat())
            with path.open('x') as f:
                json.dump(record, f, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
                f.write('\n'); f.flush(); os.fsync(f.fileno())
        return key

    def _definition(self, conditions, tail):
        frozen = self._frozen_conditions(conditions, tail)
        sensitivity_definitions = [dict(tail=t, conditions=self._frozen_conditions(conditions, t)) for t in TAILS]
        return dict(algorithm=ALGORITHM, binding_sha256=self.binding_hash,
            conditions=frozen, tail=tail, sensitivity=sensitivity_definitions,
            threshold_source='discovery-only inclusive quantiles; ties retained',
            thresholds_sha256=self.thresholds_hash, split_seed=SPLIT_SEED,
            estimand='Raw capture counts/fractions within this location-and-view-stratified reference bank',
            example_rule='deterministic capture hash with known-group and 10km-block diversity; no photo-quality or retrieval-success selection',
            counterexamples='A only/B only toggle the first two listed conditions; every remaining condition must hold; check captures precede discovery fallback',
            meaning=MEANING)

    def _example_eligible(self, masks, role):
        joint = np.logical_and.reduce(masks)
        common = np.logical_and.reduce(masks[2:]) if len(masks) > 2 else np.ones(self.n, bool)
        eligible = self.discovery | self.check
        choices = dict(joint_discovery=joint & self.discovery, joint_check=joint & self.check,
                       a_only=common & masks[0] & ~masks[1] & eligible,
                       b_only=common & ~masks[0] & masks[1] & eligible)
        if role not in choices:
            raise ValueError('Unknown example role')
        return choices[role]

    def example_page(self, definition, role, offset=0, limit=8):
        started = time.monotonic()
        for value, low, high, name in [(limit,1,24,'limit'),(offset,0,1000,'offset')]:
            if isinstance(value,bool) or not isinstance(value,(int,np.integer)) or not low <= value <= high:
                raise ValueError('Invalid example '+name)
        if not isinstance(definition,dict):
            raise ValueError('A saved immutable definition is required')
        with self.lock, threadpool_limits(limits=4):
            self._prepare()
            conditions = canonical_conditions(definition.get('conditions'), self.d)
            tail = definition.get('tail'); self._tail(tail)
            if definition != self._definition(conditions, tail):
                raise ValueError('Example definition does not match current inputs and frozen thresholds')
            key = digest(definition)
            path = self.cache/'definitions'/(key+'.json')
            if not path.exists():
                raise ValueError('Example definition has not been frozen')
            stored = json.loads(path.read_text())
            if stored.get('definition_hash') != key or stored.get('definition') != definition:
                raise ValueError('Immutable candidate definition changed')
            frozen = definition['conditions']; masks = self._masks(frozen)
            eligible = self._example_eligible(masks, role)
            known = int(np.unique(self.groups[eligible & (self.groups >= 0)]).size)
            unknown = int((eligible & (self.groups < 0)).sum())
            available = known + unknown
            selected = self._examples(eligible, frozen, role, key, offset+limit,
                                      check_first=role in ('a_only','b_only'))
            examples = selected[offset:offset+limit]
            has_more = offset + len(examples) < available
            return dict(schema='national-pattern-examples-v1', definition_hash=key, role=role,
                examples=examples, offset=int(offset), limit=int(limit), total_eligible=int(eligible.sum()),
                available_distinct_groups=available, known_acquisition_groups=known,
                unknown_group_captures=unknown, has_more=has_more,
                next_offset=int(offset+limit) if has_more and offset+limit <= 1000 else None,
                page_limit_note='Offset 1000 and page size 24 bound request cost only; all eligible counts remain reported. Unknown groups count as individual captures, not established independent acquisitions.',
                timing=dict(seconds=time.monotonic()-started))

    def analyze(self, conditions, tail=.1):
        started = time.monotonic()
        conditions = canonical_conditions(conditions, self.d)
        self._tail(tail)
        with self.lock, threadpool_limits(limits=4):
            self._prepare()
            definition = self._definition(conditions, tail)
            frozen = definition['conditions']
            sensitivity_definitions = definition['sensitivity']
            # Freeze all primary/sensitivity definitions before inspecting check scores or examples.
            key = self._freeze(definition)
            path = self.cache / 'analyses' / (key + '.json')
            cached = path.exists()
            if cached:
                result = read_sealed(path)
                if result.get('definition_hash') != key or result.get('definition') != definition:
                    raise ValueError('Pattern analysis cache refers to a different definition')
            else:
                masks = self._masks(frozen)
                joint = np.logical_and.reduce(masks)
                examples = dict(
                    joint_discovery=self._examples(joint & self.discovery, frozen, 'joint_discovery', key, 8),
                    joint_check=self._examples(joint & self.check, frozen, 'joint_check', key, 8),
                    a_only=self._examples(self._example_eligible(masks,'a_only'), frozen, 'a_only', key, 6, True),
                    b_only=self._examples(self._example_eligible(masks,'b_only'), frozen, 'b_only', key, 6, True))
                sensitivity = []
                for item in sensitivity_definitions:
                    sm = self._masks(item['conditions'])
                    sensitivity.append(dict(item, discovery=self._summary(sm, self.discovery),
                                            check=self._summary(sm, self.check)))
                geographic = []
                for label, selected in [('discovery', self.discovery), ('check', self.check)]:
                    counts = np.bincount(self.block_index[selected], minlength=len(self.blocks))
                    matched = np.bincount(self.block_index[selected & joint], minlength=len(self.blocks))
                    for b in np.flatnonzero(counts):
                        e, n = self.blocks[b]
                        geographic.append(dict(block_e=int(e), block_n=int(n), e=float((e+.5)*10000),
                            n_coordinate=float((n+.5)*10000), n=int(counts[b]), matched=int(matched[b]),
                            split=label))
                result = dict(schema='national-pattern-analysis-v1', definition_hash=key, definition=definition,
                    splits=dict(discovery=self._summary(masks, self.discovery, True),
                                check=self._summary(masks, self.check, True)),
                    sensitivity=sensitivity, examples=examples, geographic_blocks=geographic,
                    map_fields=dict(e='LV95 block centre easting', n_coordinate='LV95 block centre northing',
                                    n='Reference captures in this block and split', matched='Joint matches'),
                    split=self.split_info, strata=self.strata_info, provenance=self.provenance,
                    meaning=MEANING,
                    evidence_limits=['Thresholds and nomination use discovery only; repeated inspection of check results is still exploratory.',
                        'Conditional lift adjusts the stated source/view/support strata only; residual confounding and spatial dependence remain.',
                        'A conjunction of axis bands is not an independently learned component, discrete type or validated semantic category.',
                        'Configuration loading and global shuffled-position reconstruction evidence do not validate an individual candidate arrangement.',
                        'Capture-mean co-occurrence may come from separate views; per-view concurrence and photograph interpretation require review.',
                        'No co-equal clustering-paradigm, cross-backbone or new masked-position test is supplied by this analysis.'],
                    generation_seconds=time.monotonic() - started)
                write_json(path, seal(result))
            return dict(result, timing=dict(seconds=time.monotonic() - started, cached=cached,
                                           preparation_seconds=self.preparation_seconds,
                                           process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.))
