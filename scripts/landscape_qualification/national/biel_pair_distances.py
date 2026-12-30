"""Bounded exact pair distances for the retained Biel positional families.

This module reads only requested rows. It neither selects pairs nor constructs
an all-pairs matrix. Invariant kernels compare places without pooling phases.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


BLOCKS = ('content', 'vertical1', 'vertical2', 'K2', 'K3')
TERMS = ('distance', 'self_left', 'self_right', 'twice_cross', 'unit_distance')
FIXTURE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/'
               'spatial_panorama_graph_20261230/family_map/fixture')
CHECK = FIXTURE.parents[1] / 'relationship_scale/pair_fixture_check.json'


def _guard_distance(own, other, cross):
    raw = own + other - 2*cross
    scale = np.maximum(np.maximum(abs(own)+abs(other), 2*abs(cross)),
                       np.finfo(np.float64).tiny)
    tolerance = 256*np.finfo(np.float64).eps*scale
    if np.any(raw < -tolerance):
        raise ArithmeticError('Negative kernel distance exceeds roundoff allowance')
    return np.maximum(raw, 0)


def _terms(own, other, cross, *, direct=None):
    # All arguments are real float64 vectors. Direct content distances avoid
    # cancellation when two nearly identical large coefficients are compared.
    distance = _guard_distance(own, other, cross) if direct is None else direct
    unit = np.full(len(own), np.nan, np.float64)
    good = np.isfinite(own) & np.isfinite(other) & np.isfinite(cross) & (own > 0) & (other > 0)
    unit[good] = 2 - 2*cross[good]/np.sqrt(own[good]*other[good])
    if np.any(unit[good] < -1e-12) or np.any(unit[good] > 4+1e-12):
        raise ArithmeticError('Unit kernel distance exceeds roundoff allowance')
    unit[good] = np.clip(unit[good], 0, 4)
    return (distance, own, other, 2*cross, unit)


def _moment_metrics(left, right, *, blocks=BLOCKS):
    """Return five terms for each block, sharing each azimuth inner product."""
    if left.shape != right.shape or left.ndim != 4 or left.shape[2:] != (3, 3):
        raise ValueError('Moment rows must agree as [pairs, channels, 3, 3]')
    if left.dtype != np.complex128 or right.dtype != np.complex128:
        raise ValueError('Frozen complex128 coefficients are required')
    n = len(left)
    out = {block: np.full((n, len(TERMS)), np.nan, np.float64) for block in blocks}
    good = np.isfinite(left).all(axis=(1, 2, 3)) & np.isfinite(right).all(axis=(1, 2, 3))
    if not good.any():
        return out
    a, b = left[good], right[good]
    for block in blocks:
        if block in ('content', 'vertical1', 'vertical2'):
            ell = {'content': 0, 'vertical1': 1, 'vertical2': 2}[block]
            x, y = a[:, :, ell, 0], b[:, :, ell, 0]
            own = np.einsum('nc,nc->n', x.conj(), x).real
            other = np.einsum('nc,nc->n', y.conj(), y).real
            cross = np.einsum('nc,nc->n', x.conj(), y).real
            delta = x-y
            direct = np.einsum('nc,nc->n', delta.conj(), delta).real
            out[block][good] = np.column_stack(_terms(own, other, cross, direct=direct))
    if 'K2' in blocks or 'K3' in blocks:
        cross, own, other = [], [], []
        for m in (1, 2):
            x, y = a[:, :, :, m], b[:, :, :, m]
            cross.append(np.einsum('ncl,ncl->n', x.conj(), y))
            own.append(np.einsum('ncl,ncl->n', x.conj(), x).real)
            other.append(np.einsum('ncl,ncl->n', y.conj(), y).real)
        if 'K2' in blocks:
            out['K2'][good] = np.column_stack(_terms(
                own[0]**2+own[1]**2, other[0]**2+other[1]**2,
                abs(cross[0])**2+abs(cross[1])**2))
        if 'K3' in blocks:
            out['K3'][good] = np.column_stack(_terms(
                own[0]**2*own[1], other[0]**2*other[1],
                (cross[0]**2*cross[1].conj()).real))
    return out


def batchpairs(banks, leftindices, rightindices, *, relationship_rates=None, max_batch=16):
    """Return named float64 columns [pairs, metrics] for explicitly supplied pairs.

    ``banks`` maps dense/sparse to complex128 [N,C,3,3] arrays or memmaps and
    optionally attention to [N,4,16,3,3]. ``relationship_rates`` maps distinct
    component names to scalar [N] arrays. It is deliberately not a composite.
    At most 32 pairs may be requested in one call; callers stream larger lists.
    """
    li = np.asarray(leftindices, dtype=np.int64)
    ri = np.asarray(rightindices, dtype=np.int64)
    if li.ndim != 1 or ri.ndim != 1 or len(li) != len(ri):
        raise ValueError('Pair indices must be equal-length vectors')
    if not 1 <= max_batch <= 32 or len(li) > max_batch:
        raise ValueError('Pair batch exceeds bounded size')
    columns = []
    names = []
    for family in ('dense', 'sparse'):
        bank = banks.get(family)
        if bank is None:
            continue
        if len(bank.shape) != 4 or bank.shape[2:] != (3, 3) or bank.dtype != np.complex128:
            raise ValueError(f'{family} bank has the wrong source shape/dtype')
        if len(li) and (min(li.min(), ri.min()) < 0 or max(li.max(), ri.max()) >= len(bank)):
            raise IndexError(f'{family} pair index out of range')
        metrics = _moment_metrics(np.asarray(bank[li]), np.asarray(bank[ri]))
        for block in BLOCKS:
            columns.append(metrics[block])
            names.extend(f'{family}.{block}.{term}' for term in TERMS)
    attention = banks.get('attention')
    if attention is not None:
        if attention.ndim != 5 or attention.shape[1:] != (4, 16, 3, 3) or attention.dtype != np.complex128:
            raise ValueError('Attention bank must be complex128 [N,4,16,3,3]')
        if len(li) and (min(li.min(), ri.min()) < 0 or max(li.max(), ri.max()) >= len(attention)):
            raise IndexError('Attention pair index out of range')
        a, b = np.asarray(attention[li]), np.asarray(attention[ri])
        for layer in range(4):
            # Heads remain separate channels within each layer; there is no
            # cross-layer or arbitrary-head pairing.
            metrics = _moment_metrics(a[:, layer], b[:, layer], blocks=('content', 'K2'))
            for block in ('content', 'K2'):
                columns.append(metrics[block])
                names.extend(f'attention.layer{layer}.{block}.{term}' for term in TERMS)
    if relationship_rates:
        for component, rate in sorted(relationship_rates.items()):
            if not component or '.' in component:
                raise ValueError('Relationship component names must be simple')
            rate = np.asarray(rate, np.float64)
            if rate.ndim != 1 or (len(li) and max(li.max(), ri.max()) >= len(rate)):
                raise ValueError(f'{component} rate has wrong shape')
            columns.append(abs(rate[li]-rate[ri])[:, None])
            names.append(f'relationship.{component}.absolute_difference')
    values = np.concatenate(columns, axis=1) if columns else np.empty((len(li), 0), np.float64)
    return {'metric_names': names, 'values': values}


def fixture_check():
    try:
        from .biel_family_query import invariant_distances
    except ImportError:  # direct script invocation
        from biel_family_query import invariant_distances

    fixture = []
    for i in (0, 1):
        with np.load(FIXTURE / f'moments_{i}.npz') as packet:
            fixture.append({key: np.array(packet[key]) for key in ('dense', 'sparse')})
    banks = {key: np.stack([packet[key] for packet in fixture]) for key in ('dense', 'sparse')}
    got = batchpairs(banks, [0, 1], [1, 0])
    lookup = {name: i for i, name in enumerate(got['metric_names'])}
    errors = {}
    for family, bank in banks.items():
        for block in BLOCKS:
            expected = invariant_distances(bank, 0, block, return_terms=True)
            for term, source in [('distance', 'distance'), ('self_left', 'self'),
                                 ('self_right', 'reference_self'), ('twice_cross', 'twice_cross'),
                                 ('unit_distance', 'unit_distance')]:
                col = got['values'][1, lookup[f'{family}.{block}.{term}']]
                truth = expected[source][1]
                error = abs(col-truth) if np.isfinite(col) and np.isfinite(truth) else (0.0 if np.isnan(col) and np.isnan(truth) else float('inf'))
                errors[f'{family}.{block}.{term}'] = float(error)
                if error > 2e-8*max(1.0, abs(truth)):
                    raise AssertionError(f'Fixture mismatch: {family}.{block}.{term}: {col} vs {truth}')
    report = {'fixture_pairs': 2, 'metric_count': len(got['metric_names']),
              'maximum_absolute_error': max(errors.values()),
              'maximum_scaled_error': max(errors[k] / max(1.0, abs(got['values'][1, lookup[k]])) for k in errors),
              'full_banks_read': False, 'metric_names': got['metric_names'],
              'values': got['values'].tolist()}
    CHECK.parent.mkdir(parents=True, exist_ok=True)
    CHECK.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--fixture-check', action='store_true', required=True)
    parser.parse_args()
    print(json.dumps({k: v for k, v in fixture_check().items() if k not in ('metric_names', 'values')}))
