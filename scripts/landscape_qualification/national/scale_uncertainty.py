"""Conditional geographic-block bootstrap for capture-equal H/Q scale traces.

The same 199 multinomial block-count draws are applied at every scale. This is
a dependence sensitivity conditional on the retained geographic blocks, not
an independent confidence interval or a new national population.
"""
from __future__ import annotations

from itertools import combinations
import math
from typing import Hashable, Mapping

import numpy as np

from scale_moments import Moments, SCALES_METRES, cell_key


def _add(target: dict, key: Hashable, part: Moments) -> None:
    target[key] = target[key].merge(part) if key in target else part


def _validate_base(base: Mapping[tuple,Moments]) -> tuple[list[Hashable],dict[Hashable,Moments]]:
    if not base:
        raise ValueError('Nonempty transformed base moments required')
    by_block: dict[Hashable,Moments] = {}
    dimension = None
    for key,part in base.items():
        if len(key) != 4 or not isinstance(key[0],(int,np.integer)) or not isinstance(key[1],(int,np.integer)):
            raise ValueError('Expected (ix500,iy500,provider,global5kmblock) base keys')
        if dimension is None:
            dimension = part.mean.size
        if part.mean.size != dimension or not float(part.n).is_integer():
            raise ValueError('Primary bootstrap requires same full-coordinate dimension and integer capture counts')
        _add(by_block,key[3],part)
    # Deterministic ordering; reject colliding representations rather than
    # silently making seed-to-block assignment depend on mapping order.
    ordered = sorted(by_block,key=lambda x:(type(x).__name__,repr(x)))
    labels = [(type(x).__name__,repr(x)) for x in ordered]
    if len(set(labels)) != len(labels):
        raise ValueError('Block identifiers have ambiguous deterministic ordering')
    return ordered,by_block


def _components(base: Mapping[tuple,Moments], scale: int,
                block_index: Mapping[Hashable,int]) -> tuple[list[Moments],np.ndarray,np.ndarray,np.ndarray]:
    groups: dict[tuple,Moments] = {}
    for key,part in base.items():
        _add(groups,(cell_key(key,scale),key[3]),part)
    components = list(groups.values())
    cells: dict[tuple[int,int],list[int]] = {}
    block_ids = np.empty(len(groups),np.int32)
    for i,(cell,block) in enumerate(groups):
        cells.setdefault(cell,[]).append(i)
        block_ids[i] = block_index[block]
    pair_left: list[int] = []
    pair_right: list[int] = []
    pair_cell: list[int] = []
    cell_id = {cell:i for i,cell in enumerate(cells)}
    component_cell = np.empty(len(groups),np.int32)
    for cell,indices in cells.items():
        if len(indices) > 4:
            raise ValueError(f'More than four global blocks intersect one {scale} m cell')
        component_cell[indices] = cell_id[cell]
        for left,right in combinations(indices,2):
            pair_left.append(left)
            pair_right.append(right)
            pair_cell.append(cell_id[cell])
    pairs = np.asarray([pair_left,pair_right,pair_cell],dtype=np.int32).T.reshape(-1,3)
    return components,block_ids,component_cell,pairs


def _slice(columns: slice, dimension: int) -> None:
    if (not isinstance(columns,slice) or columns.step not in (None,1) or
            not isinstance(columns.start,int) or not isinstance(columns.stop,int) or
            columns.start < 0 or columns.stop > dimension or columns.start >= columns.stop):
        raise ValueError('Declared nonempty contiguous H/Q slice required')


def _traces_many(all_counts: np.ndarray, block_n: np.ndarray, block_mean: np.ndarray,
                 block_m2: np.ndarray, fixed_center: np.ndarray,
                 comp_n: np.ndarray, comp_mean: np.ndarray, comp_m2: np.ndarray,
                 comp_block: np.ndarray, comp_cell: np.ndarray, pairs: np.ndarray) -> list[dict]:
    """Cache full-coordinate differences; apply all draws to scalar energies."""
    delta = block_mean-fixed_center
    block_centered_energy = np.sum(block_m2+block_n[:,None]*delta*delta,axis=1,dtype=np.float64)
    weighted_delta = block_n[:,None]*delta
    masses = all_counts@block_n
    centered_seconds = all_counts@block_centered_energy
    mean_shifts = all_counts@weighted_delta
    totals = centered_seconds-np.einsum('ij,ij->i',mean_shifts,mean_shifts,dtype=np.float64)/masses
    comp_energy_by_block = np.bincount(comp_block,weights=comp_m2,minlength=len(block_n))
    within_bases = all_counts@comp_energy_by_block
    if len(pairs):
        left,right,cell = pairs.T
        difference = comp_mean[left]-comp_mean[right]
        pair_squared = np.einsum('ij,ij->i',difference,difference,dtype=np.float64)
        del difference
    results = []
    for index,counts in enumerate(all_counts):
        mass = float(masses[index])
        if mass <= 0:
            raise ValueError('Bootstrap draw has zero mass')
        total = float(totals[index])
        round_tol = 1e-11*max(float(centered_seconds[index]),1.0)
        correction = False
        if total < -round_tol:
            raise ValueError('Material negative centered total variance')
        if total < 0:
            total = 0.0
            correction = True
        within = float(within_bases[index])
        if len(pairs):
            component_mass = comp_n*counts[comp_block]
            cell_mass = np.bincount(comp_cell,weights=component_mass)
            denominator = cell_mass[cell]
            active = denominator > 0
            within += float(np.sum((component_mass[left[active]]*component_mass[right[active]]
                                   /denominator[active])*pair_squared[active],dtype=np.float64))
        between = total-within
        if between < -max(round_tol,1e-10*max(total,1.0)):
            raise ValueError('Material negative between-cell variance')
        if between < 0:
            between = 0.0
            total = within
            correction = True
        results.append({'within_trace':within,'between_trace':between,'total_trace':total,
                        'within_over_total':within/total if total > 0 else None,
                        'between_over_total':between/total if total > 0 else None,
                        'weighted_capture_mass':mass, 'near_zero_rounding_adjusted':correction})
    return results


def bootstrap_block_partitions(base: Mapping[tuple,Moments],
                               slices: Mapping[str,slice],
                               scales: tuple[int,...] = SCALES_METRES,
                               replicates: int = 199,
                               seed: int = 20261231) -> dict:
    """Return observed partitions and conditional block-resampling sensitivities.

    Base moments are full-coordinate capture-equal statistics. Each block draw
    repeats entire block contributions, including all providers. Zero-count
    blocks contribute neither to W nor T. All scales use the same draw rows.
    """
    if not isinstance(replicates,int) or replicates < 1 or not isinstance(seed,int):
        raise ValueError('Positive replicate count and integer seed required')
    if not slices or len(set(scales)) != len(scales) or any(s not in SCALES_METRES for s in scales):
        raise ValueError('Named slices and distinct registered scales required')
    blocks,by_block = _validate_base(base)
    dimension = next(iter(by_block.values())).mean.size
    for columns in slices.values():
        _slice(columns,dimension)
    block_index = {block:i for i,block in enumerate(blocks)}
    block_moments = [by_block[b] for b in blocks]
    block_n = np.array([p.n for p in block_moments],np.float64)
    fixed = block_moments[0]
    for part in block_moments[1:]:
        fixed = fixed.merge(part)
    rng = np.random.default_rng(seed)
    draw_counts = rng.multinomial(len(blocks),np.full(len(blocks),1/len(blocks)),size=replicates)
    all_counts = np.vstack((np.ones(len(blocks),np.int64),draw_counts))
    result = {'schema':'scale_block_bootstrap/1',
              'interpretation':'conditional geographic-block resampling sensitivity, not independent confidence interval',
              'seed':seed,'replicates':replicates,'block_count':len(blocks),
              'block_ids':[repr(b) for b in blocks],
              'draw_counts':draw_counts.tolist(),
              'weighted_mass_by_draw':(draw_counts@block_n).tolist(),
              'block_concentration_by_draw':[], 'families':{}}
    for counts in draw_counts:
        masses = block_n*counts
        shares = masses/masses.sum()
        result['block_concentration_by_draw'].append({
            'nonzero_blocks':int(np.count_nonzero(counts)),
            'max_mass_share':float(shares.max()),
            'effective_mass_block_count':float(1/np.sum(shares*shares))})
    for scale in scales:
        components,comp_block,comp_cell,pairs = _components(base,scale,block_index)
        comp_n = np.array([p.n for p in components],np.float64)
        scale_result = {}
        for name,columns in slices.items():
            block_mean = np.stack([p.mean[columns] for p in block_moments])
            block_m2 = np.stack([p.m2[columns] for p in block_moments])
            comp_mean = np.stack([p.mean[columns] for p in components])
            comp_m2 = np.array([np.sum(p.m2[columns],dtype=np.float64) for p in components])
            # Independent Chan-merge total gives an explicit numerical oracle
            # against the fixed-center block formula, without raw offset squares.
            measured = _traces_many(all_counts,block_n,block_mean,block_m2,fixed.mean[columns],
                                    comp_n,comp_mean,comp_m2,comp_block,comp_cell,pairs)
            # Independent full-coordinate Chan oracle is bounded to observed
            # and first three draws; generated tests check all 199 against raw
            # replicated observations on a tiny exact fixture.
            oracle_indices = range(min(4,len(all_counts)))
            direct_differences = []
            for index in oracle_indices:
                counts = all_counts[index]
                active = [p.weighted(float(k)) for p,k in zip(block_moments,counts) if k]
                merged = active[0]
                for part in active[1:]:
                    merged = merged.merge(part)
                oracle = float(np.sum(merged.m2[columns],dtype=np.float64))
                difference=abs(oracle-measured[index]['total_trace'])
                largest_mean=max(float(np.max(np.abs(block_mean))),1.0)
                allowance=max(1e-9*max(abs(oracle),1.0),
                              8*merged.n*np.spacing(largest_mean)*math.sqrt(max(oracle,0)/merged.n))
                if difference>allowance:
                    raise ValueError('Block total differs from independent Chan oracle beyond tolerance')
                direct_differences.append(difference)
            replicas = measured[1:]
            ratios = [r['within_over_total'] for r in replicas]
            between_ratios = [r['between_over_total'] for r in replicas]
            valid_within = np.asarray([v for v in ratios if v is not None],np.float64)
            valid_between = np.asarray([v for v in between_ratios if v is not None],np.float64)
            scale_result[name] = {'observed':measured[0],
                'replicate_within_over_total':ratios,
                'replicate_between_over_total':between_ratios,
                'within_interval_2p5_97p5':np.percentile(valid_within,[2.5,97.5]).tolist() if len(valid_within) else None,
                'between_interval_2p5_97p5':np.percentile(valid_between,[2.5,97.5]).tolist() if len(valid_between) else None,
                'valid_ratio_replicates':int(len(valid_within)),
                'near_zero_rounding_adjustments':sum(bool(r['near_zero_rounding_adjusted']) for r in measured),
                'max_abs_total_trace_difference_from_chan_merge':max(direct_differences),
                'chan_oracle_draw_indices':list(oracle_indices),
                'component_count':len(components), 'cell_count':int(comp_cell.max())+1,
                'within_cell_block_pair_count':len(pairs)}
        result['families'][scale] = scale_result
    return result
