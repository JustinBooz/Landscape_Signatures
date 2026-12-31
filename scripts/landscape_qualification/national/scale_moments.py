"""Centered diagonal moments for the frozen national H/Q scale account.

Inputs must already be correctly transformed float64 H/Q coordinates. This
module has no knowledge of cached column layouts, model fits, or source roles.
Base keys retain 500 m cell, provider, and independently supplied 5 km block.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Hashable, Iterable, Mapping

import numpy as np

X0 = 2_483_000.0
Y0 = 1_072_000.0
BASE_METRES = 500
SCALES_METRES = (500, 1000, 2000, 5000)


@dataclass(frozen=True)
class Moments:
    """n/mean/diagonal M2. n may be effective mass in weighted sensitivities."""

    n: float
    mean: np.ndarray
    m2: np.ndarray

    def __post_init__(self) -> None:
        mean = np.asarray(self.mean)
        m2 = np.asarray(self.m2)
        if (not math.isfinite(float(self.n)) or self.n <= 0 or
                mean.dtype != np.float64 or m2.dtype != np.float64 or
                mean.ndim != 1 or mean.shape != m2.shape or mean.size == 0 or
                not np.isfinite(mean).all() or not np.isfinite(m2).all() or
                np.any(m2 < 0)):
            raise ValueError('Moments require positive mass and finite float64 mean/nonnegative diagonal M2')

    @classmethod
    def from_batch(cls, values: np.ndarray) -> 'Moments':
        x = np.asarray(values)
        if x.dtype != np.float64 or x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0:
            raise ValueError('Nonempty two-dimensional float64 coordinates required')
        if not np.isfinite(x).all():
            raise ValueError('Nonfinite coordinates are not admitted')
        mean = x.mean(axis=0, dtype=np.float64)
        centered = x-mean
        m2 = np.einsum('ij,ij->j', centered, centered, dtype=np.float64)
        return cls(float(x.shape[0]), mean, m2)

    def merge(self, other: 'Moments') -> 'Moments':
        if self.mean.shape != other.mean.shape:
            raise ValueError('Coordinate dimensions differ')
        n = self.n + other.n
        displacement = other.mean-self.mean
        mean = self.mean + displacement*(other.n/n)
        m2 = self.m2 + other.m2 + displacement*displacement*(self.n*other.n/n)
        if not np.isfinite(mean).all() or not np.isfinite(m2).all() or np.any(m2 < 0):
            raise ValueError('Moment merge overflow or negative variance')
        return Moments(n,mean,m2)

    def update(self, batch: np.ndarray) -> 'Moments':
        return self.merge(Moments.from_batch(batch))

    def weighted(self, factor: float) -> 'Moments':
        """Multiply observation mass and within-group M2, retaining its mean."""
        if not math.isfinite(factor) or factor <= 0:
            raise ValueError('Positive finite weight required')
        return Moments(self.n*factor, self.mean.copy(), self.m2*factor)


def base_key(x: float, y: float, provider: Hashable, global_block: Hashable) -> tuple[int,int,Hashable,Hashable]:
    """Return 500 m EPSG:2056 cell × provider × supplied global 5 km block."""
    if not math.isfinite(float(x)) or not math.isfinite(float(y)):
        raise ValueError('Finite EPSG:2056 coordinates required')
    if provider is None or global_block is None:
        raise ValueError('Provider and global block are required')
    hash(provider); hash(global_block)
    return (math.floor((x-X0)/BASE_METRES), math.floor((y-Y0)/BASE_METRES),
            provider, global_block)


def cell_key(base: tuple, scale_metres: int) -> tuple[int,int]:
    """Derive every scale directly from the same anchored 500 m base cell."""
    if scale_metres not in SCALES_METRES:
        raise ValueError('Unregistered scale')
    if len(base) < 2 or not isinstance(base[0], (int,np.integer)) or not isinstance(base[1], (int,np.integer)):
        raise ValueError('500 m integer base-cell key required')
    ratio = scale_metres//BASE_METRES
    return (base[0]//ratio, base[1]//ratio)


def update_groups(groups: dict[Hashable,Moments], keys: Iterable[Hashable],
                  values: np.ndarray) -> None:
    """In-place grouped update for an arbitrary batch; no covariance or all-pairs work."""
    x = np.asarray(values)
    labels = list(keys)
    if x.dtype != np.float64 or x.ndim != 2 or len(labels) != len(x):
        raise ValueError('Keys and float64 coordinate rows must align')
    positions: dict[Hashable,list[int]] = {}
    for i,key in enumerate(labels):
        positions.setdefault(key,[]).append(i)
    for key,indices in positions.items():
        part = Moments.from_batch(x[indices])
        groups[key] = groups[key].merge(part) if key in groups else part


def _add(groups: dict, key: Hashable, part: Moments) -> None:
    groups[key] = groups[key].merge(part) if key in groups else part


def merge_groups(base: Mapping[tuple,Moments], scale_metres: int,
                 weights: Mapping[tuple,float] | None = None) -> dict[tuple[int,int],Moments]:
    """Aggregate all providers/blocks; optional per-base-key observation weights."""
    if weights is not None and set(weights) != set(base):
        raise ValueError('Weights must cover exactly the supplied base keys')
    result: dict[tuple[int,int],Moments] = {}
    for key, moment in base.items():
        part = moment.weighted(float(weights[key])) if weights is not None else moment
        _add(result,cell_key(key,scale_metres),part)
    return result


def _columns(moment: Moments, columns: slice) -> tuple[np.ndarray,np.ndarray]:
    if (not isinstance(columns,slice) or columns.step not in (None,1) or
            not isinstance(columns.start,int) or not isinstance(columns.stop,int) or
            columns.start < 0 or columns.stop > moment.mean.size or columns.start >= columns.stop):
        raise ValueError('Explicit nonempty contiguous H/Q coordinate slice required')
    return moment.mean[columns],moment.m2[columns]


def variance_partition(groups: Mapping[Hashable,Moments], columns: slice) -> dict:
    """Trace decomposition over declared H or Q columns, with B+W=T."""
    if not groups:
        raise ValueError('No eligible groups')
    iterator = iter(groups.values())
    total = next(iterator)
    _columns(total,columns)
    for part in iterator:
        total = total.merge(part)
    center = total.mean[columns]
    within = math.fsum(float(np.sum(part.m2[columns],dtype=np.float64)) for part in groups.values())
    between = math.fsum(float(part.n*np.sum((part.mean[columns]-center)**2,dtype=np.float64))
                        for part in groups.values())
    merged_trace = float(np.sum(total.m2[columns],dtype=np.float64))
    trace = within+between
    if not all(math.isfinite(v) for v in (within,between,trace,merged_trace)) or min(within,between,trace,merged_trace) < 0:
        raise ValueError('Invalid variance trace')
    # The centered group identity defines T. An independently merged M2 can
    # differ at large coordinate offsets because float64 means round. Expose
    # that drift, and reject values beyond a scale-aware rounding allowance.
    largest_mean = max(float(np.max(np.abs(part.mean[columns]))) for part in groups.values())
    ulp = float(np.spacing(largest_mean)) if largest_mean else np.finfo(np.float64).tiny
    rounding_allowance = max(1e-10*max(trace,1.0),
                             8*total.n*ulp*math.sqrt(trace/max(total.n,1.0)))
    drift = abs(merged_trace-trace)
    if drift > rounding_allowance:
        raise ValueError('Centered moment conservation exceeds float64 rounding allowance')
    return {'mass':total.n, 'group_count':len(groups), 'coordinate_count':columns.stop-columns.start,
            'within_trace':within, 'between_trace':between, 'total_trace':trace,
            'independent_merged_total_trace':merged_trace,
            'merged_total_conservation_abs_difference':drift,
            'within_over_total':within/trace if trace > 0 else None,
            'between_over_total':between/trace if trace > 0 else None}


def provider_partitions(base: Mapping[tuple,Moments], scale_metres: int,
                        columns: slice) -> dict[Hashable,dict]:
    """Per-provider capture-equal partitions on each provider's own support."""
    by_provider: dict[Hashable,dict[tuple[int,int],Moments]] = {}
    for key, part in base.items():
        if len(key) != 4:
            raise ValueError('Base key must include cell, provider and block')
        _add(by_provider.setdefault(key[2],{}),cell_key(key,scale_metres),part)
    return {provider:{**variance_partition(groups,columns),
                      'provider':provider, 'cell_count':len(groups)}
            for provider,groups in by_provider.items()}


def equal_provider_base_support(base: Mapping[tuple,Moments],
                                providers: Iterable[Hashable],
                                min_captures_per_provider: int = 2) -> tuple[dict[tuple,Moments],dict]:
    """Freeze common 500 m support and per-capture weights before any coarsening.

    Each selected base cell needs the stated minimum count of every provider.
    Its original raw mass is split equally among providers. The returned
    weighted base moments must be reused unchanged at every requested scale.
    """
    sources = tuple(providers)
    if not sources or len(set(sources)) != len(sources):
        raise ValueError('Distinct named providers required')
    if not isinstance(min_captures_per_provider,int) or min_captures_per_provider < 1:
        raise ValueError('Positive minimum provider count required')
    by_cell: dict[tuple[int,int],dict[Hashable,Moments]] = {}
    for key,part in base.items():
        if len(key) != 4:
            raise ValueError('Base key must include cell, provider and block')
        if key[2] in sources:
            _add(by_cell.setdefault(cell_key(key,BASE_METRES),{}),key[2],part)
    common = {cell:parts for cell,parts in by_cell.items()
              if all(provider in parts and parts[provider].n >= min_captures_per_provider
                     for provider in sources)}
    if not common:
        raise ValueError('No 500 m cells meet common provider support')
    adjusted: dict[tuple,Moments] = {}
    raw_captures = 0.0
    raw_by_provider = {provider:0.0 for provider in sources}
    factors: dict[tuple[int,int,Hashable],float] = {}
    for cell,parts in common.items():
        cell_mass = math.fsum(p.n for p in parts.values())
        raw_captures += cell_mass
        for provider in sources:
            part = parts[provider]
            raw_by_provider[provider] += part.n
            factors[(cell[0],cell[1],provider)] = cell_mass/(len(sources)*part.n)
    for key,part in base.items():
        marker = (key[0],key[1],key[2])
        if marker in factors:
            adjusted[key] = part.weighted(factors[marker])
    return adjusted, {'base_common_cell_count':len(common),
                      'raw_capture_count':raw_captures, 'raw_captures_by_provider':raw_by_provider,
                      'effective_mass':math.fsum(p.n for p in adjusted.values()),
                      'selected_base_group_count':len(adjusted),
                      'min_captures_per_provider_per_base_cell':min_captures_per_provider,
                      'weight_rule':'each selected 500 m cell retains raw mass, split equally among providers'}


def equal_provider_common_cells(base: Mapping[tuple,Moments], scale_metres: int,
                                columns: slice, providers: Iterable[Hashable],
                                min_captures_per_provider: int = 2) -> dict:
    """Source-balanced partition using identical selected captures at every scale."""
    weighted, support = equal_provider_base_support(base,providers,min_captures_per_provider)
    return {**variance_partition(merge_groups(weighted,scale_metres),columns), **support}


def equal_base_cell_mass(base: Mapping[tuple,Moments]) -> tuple[dict[tuple,Moments],dict]:
    """Density sensitivity: each occupied 500 m cell has mass one at all scales."""
    counts: dict[tuple[int,int],float] = {}
    for key,part in base.items():
        if len(key) != 4:
            raise ValueError('Base key must include cell, provider and block')
        cell = cell_key(key,BASE_METRES)
        counts[cell] = counts.get(cell,0.0)+part.n
    if not counts:
        raise ValueError('No occupied base cells')
    weighted = {key:part.weighted(1.0/counts[cell_key(key,BASE_METRES)])
                for key,part in base.items()}
    return weighted, {'base_cell_count':len(counts),
                      'raw_capture_count':math.fsum(counts.values()),
                      'effective_mass':math.fsum(part.n for part in weighted.values()),
                      'weight_rule':'each capture has fixed 1/N of its occupied 500 m cell'}
