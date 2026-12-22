#!/usr/bin/env python3
"""Independent delivery checks for retained current-model regional diagnostics.

Run one finished level at a time, through the memory gate (8 GiB, two CPU cores).
This never changes a production field, hierarchy, runner, or binding. It verifies
saved variant trees/cuts and agreement, independently reconstructs availability
from grouped observation occupancy, reduces every regional diagnostic, and checks
representative all-axis field probes directly against native grouped sums.

Tree/cut replay proves ancestry and saved agreement, not that every Ward merge is
the globally minimum eligible merge. Scientific interpretation is not certified.
Older diagnostics without retained trees/probes remain explicitly unverified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy import ndimage
from threadpoolctl import threadpool_limits

from verify_multilevel_region_delivery_20261009 import (
    MODEL, ROOT, DEFAULT_OUT, check_tree, check_cuts, fingerprint, require, sha,
)

SCHEMA = 'multilevel-region-diagnostics-verification-v1'
SEED = 20261009


def savej(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w') as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write('\n'); handle.flush(); os.fsync(handle.fileno())
    temporary.replace(path)


def scalar_json(z, name):
    require(name in z.files, f'Missing {name} provenance')
    return json.loads(str(z[name]))


def expected_variants(groups, city):
    """Regenerate weights from the registration, independent of the driver."""
    codes = groups['source_codes'].astype(np.int64)
    blocks, inverse = np.unique(groups['block_ids'], return_inverse=True)
    rng = np.random.default_rng(SEED)
    for number in range(20):
        if city:
            block_weights = rng.exponential(size=len(blocks))
            block_weights /= block_weights.mean()
        else:
            drawn = rng.integers(0, len(blocks), len(blocks))
            block_weights = np.zeros(len(blocks), np.float64)
            np.add.at(block_weights, drawn, 1.)
        yield f'bootstrap_{number:02d}', 'bootstrap', block_weights[inverse]
    sources = np.unique(codes)
    for source in sources:
        yield f'holdout_{source}', 'source_removal', (codes != source).astype(np.float64)
    source_mass = np.bincount(codes, weights=groups['count'])
    factors = np.zeros_like(source_mass)
    factors[sources] = groups['count'].sum() / (len(sources) * source_mass[sources])
    yield 'equal_sources', 'source_reweight', factors[codes]
    yield 'standardized_coordinates', 'coordinate_standardization', None


def availability(groups, geometry, cells, radius, weights):
    """Exact positivity from occupied groups, independent of integral/FFT fields.

    All permitted group weights and kernels are nonnegative. A field exists iff
    at least one positive-mass group lies inside its finite square footprint.
    maximum_filter uses no feature values or floating cumulative subtraction.
    """
    h, w = int(geometry['H']), int(geometry['W'])
    occupied = np.zeros(h * w, np.uint8)
    positive = (weights > 0) & (groups['count'] > 0)
    occupied[groups['cell_ids'][positive]] = 1
    occupied = occupied.reshape(h, w)
    if geometry['family'] == 'gaussian':
        params = geometry['parameters']
        sigma = params['bandwidth_m'] / geometry['cell_m']
        r = int(params['truncate'] * sigma + .5)
        filtered = ndimage.maximum_filter(occupied, size=2*r+1, mode='constant', cval=0)
        return filtered.ravel()[cells].astype(bool)
    valid = np.zeros(len(cells), bool)
    for r in np.unique(radius):
        require(r >= 0, 'Adaptive probe has negative radius')
        chosen = radius == r
        filtered = ndimage.maximum_filter(occupied, size=2*int(r)+1, mode='constant', cval=0)
        valid[chosen] = filtered.ravel()[cells[chosen]] > 0
    return valid


def overlap_retention(main_labels, variant_labels, valid, k):
    """Independently count maximum-intersection matches, with zero missing credit."""
    table = np.zeros((k, k), np.int64)
    np.add.at(table, (main_labels[valid], variant_labels[valid]), 1)
    best = table.argmax(axis=1)
    return ((variant_labels == best[main_labels]) & valid).astype(np.float32)


def regional_means(values, labels, k):
    total = np.zeros(k, np.float64)
    mass = np.zeros(k, np.int64)
    np.add.at(total, labels, values)
    np.add.at(mass, labels, 1)
    require(np.all(mass > 0), 'A primary region is empty')
    return total / mass


def direct_probe(groups, sums, geometry, cell, radius, group_weights, axis_chunk=64):
    """Literal spatial/kernel weighted sum at one point, all original axes."""
    row, col = divmod(int(cell), int(geometry['W']))
    input_rows, input_cols = np.divmod(groups['cell_ids'], int(geometry['W']))
    dy, dx = input_rows - row, input_cols - col
    if geometry['family'] == 'adaptive':
        kernel = ((np.abs(dy) <= radius) & (np.abs(dx) <= radius)).astype(np.float64)
        support_factor = 1.
    else:
        params = geometry['parameters']
        sigma = params['bandwidth_m'] / geometry['cell_m']
        r = int(params['truncate'] * sigma + .5)
        coordinate = np.arange(-r, r+1, dtype=np.float64)
        one_d = np.exp(-.5 * (coordinate / sigma) ** 2)
        one_d /= one_d.sum()
        within = (np.abs(dx) <= r) & (np.abs(dy) <= r)
        kernel = np.zeros(len(dx), np.float64)
        kernel[within] = one_d[dy[within]+r] * one_d[dx[within]+r]
        support_factor = 2 * np.pi * sigma * sigma
    weights = kernel * group_weights
    active = np.flatnonzero(weights > 0)
    denominator = float(weights @ groups['count'])
    result = np.full(sums.shape[1], np.nan, np.float64)
    if denominator > 0:
        for first in range(0, sums.shape[1], axis_chunk):
            last = min(first+axis_chunk, sums.shape[1])
            data = np.asarray(sums[active, first:last], np.float64)
            require(np.isfinite(data).all(), 'Nonfinite native grouped score')
            result[first:last] = weights[active] @ data / denominator
    return result, denominator, denominator * support_factor


def check_probes(z, groups, sums, geometry, cells, radius, valid, weights, *,
                 direct=False, primary=None, scale=None):
    required = {'probe_positions', 'probe_values'}
    require(required <= set(z.files), 'Missing retained pre-fill field probes')
    positions = np.asarray(z['probe_positions'], np.int64)
    values = z['probe_values']
    n = len(cells)
    require(positions.ndim == 1 and len(np.unique(positions)) == len(positions)
            and np.all((positions >= 0) & (positions < n)), 'Invalid probe positions')
    require({0, n//2, n-1} <= set(positions.tolist()), 'Deterministic primary probes absent')
    require(values.shape == (len(positions), 2112), 'Probes do not retain all 2112 coordinates')
    require(np.isfinite(values[valid[positions]]).all(), 'Nonfinite available probe')
    require(np.isnan(values[~valid[positions]]).all(), 'Missing probe was filled before preservation')
    if (~valid).any():
        require(int(np.flatnonzero(~valid)[0]) in positions, 'First missing row probe absent')
    if 'probe_cells' in z.files:
        np.testing.assert_array_equal(z['probe_cells'], cells[positions])
    for name in ['probe_denominator', 'probe_support']:
        if name in z.files:
            require(z[name].shape == (len(positions),) and np.isfinite(z[name]).all()
                    and np.all(z[name] >= 0), f'Invalid {name}')
    if 'probe_observed' in z.files and weights is not None:
        occupied = np.zeros(int(geometry['H']) * int(geometry['W']), bool)
        occupied[groups['cell_ids'][(weights > 0) & (groups['count'] > 0)]] = True
        np.testing.assert_array_equal(z['probe_observed'], occupied[cells[positions]])
    if scale is not None:
        reference = np.asarray(primary[positions], np.float64) / scale
        np.testing.assert_allclose(values, reference, rtol=2e-6, atol=1e-7)
        return dict(probes=len(positions), mode='primary scores divided by independently checked scale',
                    all_axes=2112, max_abs_score_error=float(np.max(np.abs(values-reference))))
    record = dict(probes=len(positions), mode='shape and pre-fill missingness', all_axes=2112)
    if direct:
        errors=[]; denominators=[]
        for index, position in enumerate(positions):
            expected, mass, support = direct_probe(groups, sums, geometry, cells[position],
                                                   radius[position], weights)
            np.testing.assert_allclose(values[index], expected, rtol=2e-6, atol=1e-7, equal_nan=True)
            if 'probe_denominator' in z.files:
                np.testing.assert_allclose(z['probe_denominator'][index], mass, rtol=1e-9, atol=1e-9)
            if 'probe_support' in z.files:
                np.testing.assert_allclose(z['probe_support'][index], support, rtol=1e-9, atol=1e-9)
            errors.append(float(np.max(np.abs(values[index]-expected))) if mass > 0 else None)
            denominators.append(mass)
        record.update(mode='independent all-axis native weighted means',
                      max_abs_score_errors=errors, weighted_masses=denominators)
    return record


def raw_profile_correlation(first, second):
    """Pearson correlation by centered dot product, separate from driver corrcoef."""
    require(first.shape == second.shape and first.ndim == 2 and first.shape[1] == 2112,
            'Half profiles have inconsistent coordinate shape')
    result = np.full(len(first), np.nan)
    valid = np.isfinite(first).all(1) & np.isfinite(second).all(1)
    for index in np.flatnonzero(valid):
        a = np.asarray(first[index], np.float64); b = np.asarray(second[index], np.float64)
        a = a-a.mean(); b = b-b.mean()
        denominator = np.sqrt(np.dot(a,a)*np.dot(b,b))
        if denominator > 0:
            result[index] = np.dot(a,b)/denominator
    return result


def check_binding(z, extended, base, driver_sha):
    require(scalar_json(z, 'binding') == extended, 'Cached diagnostic binding mismatch')
    require(scalar_json(z, 'primary_binding') == base, 'Cached primary binding mismatch')
    require(str(z['diagnostic_code_sha256']) == driver_sha, 'Cached diagnostic code hash mismatch')


@threadpool_limits.wrap(limits=2)
def verify(level, out=DEFAULT_OUT, force=False, direct_checks=True):
    level, out = Path(level).resolve(), Path(out).resolve()
    diag_path = level/'DIAGNOSTICS.json'
    if not diag_path.exists():
        print(json.dumps(dict(stage='diagnostics-verification-pending',level=str(level))),flush=True)
        return None
    started=time.time(); diagnostic=json.loads(diag_path.read_text())
    primary_receipt=json.loads((level/'PRIMARY.json').read_text())
    geometry=json.loads((level/'geometry.json').read_text());base=primary_receipt['binding']
    require(diagnostic['binding']==base, 'Primary and diagnostic bindings differ')
    require(diagnostic['model']==primary_receipt['model']==geometry['model']==MODEL, 'Wrong model')
    require(base.get('model')==MODEL and base.get('job')==primary_receipt['job']==diagnostic['job'],
            'Primary and diagnostic job identities differ')
    required_inputs={'READY.json',f"scopes/{primary_receipt['job']['scope']}/geometry.json",
                     f"scopes/{primary_receipt['job']['scope']}/groups.npz",
                     'run_multilevel_regions_20261009.py','multilevel_region_engine_20261009.py'}
    require(required_inputs <= set(base['inputs']), 'Primary binding omits required model inputs or numerical code')
    if 'diagnostic_binding' not in diagnostic:
        result=dict(schema=SCHEMA,complete=False,status='missing_retained_numerical_provenance',
                    model=MODEL,level=str(level),missing=['variant trees and cuts','pre-fill field probes','diagnostic code binding'],
                    qualification='An older diagnostic receipt alone cannot certify its numerical results.')
        savej(level/'DIAGNOSTICS_VERIFIED.json',result)
        return result
    extended=diagnostic['diagnostic_binding']
    require(extended['primary_binding']==base, 'Extended binding has wrong primary')
    require(extended.get('method_version')=='retained-variant-trees-v2'
            and diagnostic.get('seed')==SEED, 'Unsupported diagnostic method or random seed')
    driver=Path(diagnostic['diagnostic_script']);driver_sha=sha(driver)
    require(driver_sha==diagnostic['diagnostic_code_sha256']==extended['diagnostic_code_sha256'],
            'Retained diagnostic driver no longer matches')
    directory=level/diagnostic['diagnostic_directory']
    require(directory.resolve().is_relative_to(level), 'Diagnostic directory escapes the level')
    job=primary_receipt['job'];scope=out/'scopes'/job['scope'];city=job['scope']!='national'
    groups_file=np.load(scope/'groups.npz',allow_pickle=False)
    groups={name:groups_file[name] for name in ['cell_ids','source_codes','count','block_ids']}
    variants=list(expected_variants(groups,city));expected_names={x[0] for x in variants}
    rows={x['variant']:x for x in diagnostic['variants']}
    require(len(rows)==len(diagnostic['variants']) and set(rows)==expected_names,
            'Missing, duplicated or unexpected diagnostic variants')
    with np.load(level/'primary.npz',allow_pickle=False) as z:
        cells,radius,cuts,labels=[z[k] for k in ['cells','radius','K','labels']]
    n=len(cells)
    ks=[k for k in ([5,10,20,50,100,200,500] if city else [5,10,20,50,100]) if k in cuts]
    require(diagnostic['K']==ks, 'Diagnostic cut ladder changed')
    mainlabels={k:labels[int(np.flatnonzero(cuts==k)[0])] for k in ks}
    del labels
    half_paths=[directory/f'half_{parity}_probes.npz' for parity in [0,1]]
    variant_paths=[directory/f'{name}.npz' for name,_,_ in variants]
    profile_paths=[directory/f'half_{parity}_K{k:04d}.npz' for parity in [0,1] for k in ks]
    table_paths=[directory/f'regions_K{k:04d}.parquet' for k in ks]
    expected_npz=set(variant_paths+profile_paths+half_paths)
    require(set(directory.glob('*.npz'))==expected_npz, 'Missing or unexpected retained numerical NPZ files')
    bound_paths=[out/name if '/' in name or name=='READY.json' else ROOT/'scripts/one_off'/name
                 for name in base['inputs']]
    dependency=Path(__file__).with_name('verify_multilevel_region_delivery_20261009.py')
    checked=[diag_path,level/'PRIMARY.json',level/'geometry.json',level/'primary.npz',level/'field.npy',
             *bound_paths,*[scope/name for name in ['geometry.json','groups.npz','sums.npy']],
             *variant_paths,*profile_paths,*half_paths,*table_paths,
             *[level/f'regions_K{k:04d}.parquet' for k in ks],driver,Path(__file__),dependency]
    for relative in diagnostic.get('outputs',{}):
        path=level/relative
        require(path.resolve().is_relative_to(level), 'Output manifest path escapes level')
        checked.append(path)
    before=fingerprint(checked);receipt_path=level/'DIAGNOSTICS_VERIFIED.json'
    if not force and receipt_path.exists():
        previous=json.loads(receipt_path.read_text())
        if previous.get('schema')==SCHEMA and previous.get('complete') and previous.get('resume_fingerprint')==before and previous.get('direct_checks')==direct_checks:
            print(json.dumps(dict(stage='diagnostics-verified-reuse',level=str(level))),flush=True)
            return previous
    for name,expected in base['inputs'].items():
        path=out/name if '/' in name or name=='READY.json' else ROOT/'scripts/one_off'/name
        require(sha(path)==expected, f'Changed primary binding: {name}')
    ready=json.loads((out/'READY.json').read_text());inputs={x['path']:x for x in ready['files']}
    hashes={}
    for name in ['geometry.json','groups.npz','sums.npy']:
        path=scope/name;record=inputs[str(path.relative_to(out))];digest=sha(path)
        require(digest==record['sha256'] and path.stat().st_size==record['bytes'], f'Changed native input {path}')
        hashes[str(path)]=digest
    for path in variant_paths+profile_paths+half_paths+table_paths:
        hashes[str(path)]=sha(path)
    for path in variant_paths+profile_paths+half_paths:
        sidecar=json.loads(path.with_suffix('.checkpoint.json').read_text())
        require(sidecar['binding']==extended and sidecar['complete'] is True
                and sidecar['file']==dict(bytes=path.stat().st_size,sha256=hashes[str(path)]),
                f'Checkpoint provenance differs from retained payload: {path.name}')
    for relative,record in diagnostic.get('outputs',{}).items():
        path=level/relative;require(path.resolve().is_relative_to(level), 'Output manifest path escapes level')
        require(path.is_file() and sha(path)==record['sha256'] and path.stat().st_size==record['bytes'],
                f'Diagnostic output checksum differs: {relative}')
    for name,record in diagnostic.get('primary_inputs',{}).items():
        path=level/name
        require(path.resolve().is_relative_to(level) and path.is_file()
                and sha(path)==record['sha256'] and path.stat().st_size==record['bytes'],
                f'Diagnostic primary snapshot differs: {name}')
    primary=np.load(level/'field.npy',mmap_mode='r',allow_pickle=False)
    sums=np.load(scope/'sums.npy',mmap_mode='r',allow_pickle=False)
    require(primary.shape==(n,2112) and sums.shape==(len(groups['count']),2112), 'A field omits coordinates')
    source_mass=np.bincount(groups['source_codes'],weights=groups['count'])
    biggest_source=int(np.argmax(source_mass))
    direct_names={'bootstrap_00',f'holdout_{biggest_source}'} if direct_checks else set()
    expected_scale=np.empty(2112,np.float64)
    for start in range(0,2112,64):
        expected_scale[start:start+64]=np.maximum(np.std(primary[:,start:start+64],axis=0,dtype=np.float64),1e-12)
    accumulator={family:{k:np.zeros(k,np.float64) for k in ks}
                 for family in ['bootstrap','source_removal','source_reweight','coordinate_standardization']}
    family_count={family:0 for family in accumulator};valid_cache={};probe_checks={};verified_variants=[]
    unique_blocks,first_block_group=np.unique(groups['block_ids'],return_index=True)
    for name,family,weights in variants:
        with np.load(directory/f'{name}.npz',allow_pickle=False) as z:
            check_binding(z,extended,base,driver_sha);np.testing.assert_array_equal(z['K'],ks)
            np.testing.assert_array_equal(z['cells'],cells)
            require(str(z['variant'])==name and str(z['family'])==family, 'Variant identity differs')
            np.testing.assert_array_equal(z['block_ids'],unique_blocks)
            if family=='bootstrap':
                np.testing.assert_allclose(z['block_weights'],weights[first_block_group],rtol=2e-15,atol=0)
            else:require(z['block_weights'].size==0, 'Non-bootstrap variant unexpectedly weights blocks')
            require(int(z['components_before'])==geometry['components_before'], 'Variant spatial components differ')
            np.testing.assert_array_equal(z['component_sizes'],geometry['component_sizes'])
            require(json.loads(str(z['bridges_json']))==geometry['bridges'], 'Variant spatial bridges differ')
            if weights is None:
                require(z['group_weights'].size==0, 'Standardization unexpectedly reweights observations')
                np.testing.assert_allclose(z['standardization_scale'],expected_scale,rtol=2e-12,atol=1e-12)
                expected_valid=np.ones(n,bool)
            else:
                np.testing.assert_allclose(z['group_weights'],weights,rtol=2e-15,atol=0)
                signature=hashlib.sha256(np.packbits(weights>0).tobytes()).hexdigest()
                if signature not in valid_cache:
                    valid_cache[signature]=availability(groups,geometry,cells,radius,weights)
                expected_valid=valid_cache[signature]
            require(z['valid'].shape==(n,) and z['valid'].dtype==bool, 'Invalid availability mask')
            np.testing.assert_array_equal(z['valid'],expected_valid)
            require({'children','distances','labels'} <= set(z.files), 'Variant tree or cuts were not retained')
            child,dist,vl=z['children'],z['distances'],z['labels']
            require(vl.shape==(len(ks),n), 'Variant cuts shape differs')
            check_tree(child,dist,n);check_cuts(child,n,np.asarray(ks),vl)
            agreement=z['agreement']
            require(agreement.shape==(len(ks),n) and np.isfinite(agreement).all()
                    and np.isin(agreement,[0.,1.]).all(), 'Invalid cell agreement')
            for i,k in enumerate(ks):
                reference=overlap_retention(mainlabels[k],vl[i],expected_valid,k)
                np.testing.assert_array_equal(agreement[i],reference)
                accumulator[family][k]+=regional_means(reference,mainlabels[k],k)
            family_count[family]+=1
            require(rows[name]['family']==family and rows[name]['valid_cells']==int(expected_valid.sum()),
                    'Receipt family or availability count differs')
            np.testing.assert_allclose(rows[name]['agreement_mean'],agreement.mean(1,dtype=np.float64),rtol=2e-7,atol=2e-7)
            probe_checks[name]=check_probes(z,groups,sums,geometry,cells,radius,expected_valid,weights,
                                           direct=name in direct_names,primary=primary,
                                           scale=expected_scale if weights is None else None)
            verified_variants.append(dict(name=name,family=family,valid_cells=int(expected_valid.sum()),
                                          tree_merges=len(child),cuts=len(ks)))
        print(json.dumps(dict(stage='diagnostic-variant-verified',level=str(level),variant=name)),flush=True)
    blocks,inverse=np.unique(groups['block_ids'],return_inverse=True)
    halves=[]
    for parity in [0,1]:
        weights=(inverse%2==parity).astype(np.float64)
        expected_valid=availability(groups,geometry,cells,radius,weights)
        with np.load(directory/f'half_{parity}_probes.npz',allow_pickle=False) as z:
            check_binding(z,extended,base,driver_sha)
            np.testing.assert_array_equal(z['cells'],cells)
            np.testing.assert_array_equal(z['block_ids'],unique_blocks)
            require(int(z['parity'])==parity and z['valid'].shape==(n,) and z['valid'].dtype==bool,
                    'Invalid split-half identity or mask')
            np.testing.assert_array_equal(z['group_weights'],weights)
            np.testing.assert_array_equal(z['valid'],expected_valid)
            probe_checks[f'half_{parity}']=check_probes(z,groups,sums,geometry,cells,radius,expected_valid,weights,direct=direct_checks)
        profiles={}
        for k in ks:
            with np.load(directory/f'half_{parity}_K{k:04d}.npz',allow_pickle=False) as z:
                check_binding(z,extended,base,driver_sha)
                counts=np.zeros(k,np.int64);np.add.at(counts,mainlabels[k][expected_valid],1)
                np.testing.assert_array_equal(z['valid_cells_per_region'],counts)
                profile=z['profiles'];require(profile.shape==(k,2112), 'Incomplete half profile')
                require(np.isfinite(profile[counts>0]).all() and np.isnan(profile[counts==0]).all(),
                        'Half profile missingness disagrees with independent cell counts')
                profiles[k]=profile
        halves.append(profiles)
    reduction_checks=[]
    for k in ks:
        table=pd.read_parquet(directory/f'regions_K{k:04d}.parquet')
        original=pd.read_parquet(level/f'regions_K{k:04d}.parquet')
        np.testing.assert_array_equal(table.region,np.arange(k))
        pd.testing.assert_frame_equal(table[original.columns],original,check_exact=True)
        for family in accumulator:
            expected=accumulator[family][k]/family_count[family]
            column='stability' if family=='bootstrap' else family+'_sensitivity'
            if family!='bootstrap':expected=1-expected
            np.testing.assert_allclose(table[column],expected,rtol=1e-10,atol=1e-12)
        correlation=raw_profile_correlation(halves[0][k],halves[1][k])
        np.testing.assert_allclose(table['split_half_raw_profile_r'],correlation,rtol=1e-10,atol=1e-12,equal_nan=True)
        summary=diagnostic['split_half_raw_coordinate_correlation'][str(k)]
        require(summary['finite_regions']==int(np.isfinite(correlation).sum()), 'Correlation count differs')
        if np.isfinite(correlation).any():
            np.testing.assert_allclose(summary['median_profile_r'],np.nanmedian(correlation),rtol=1e-10,atol=1e-12)
        else:require(summary['median_profile_r'] is None, 'All-missing correlation is not null')
        reduction_checks.append(dict(K=k,regions=k,families=list(accumulator),correlation_finite=int(np.isfinite(correlation).sum())))
    require(fingerprint(checked)==before, 'A diagnostic input or output changed during verification')
    receipt=dict(schema=SCHEMA,complete=True,status='verified_retained_diagnostics',model=MODEL,
                 job=job,level=str(level),binding=base,diagnostic_binding=extended,
                 direct_checks=direct_checks,verified_variants=verified_variants,
                 regional_reductions=reduction_checks,field_probe_checks=probe_checks,
                 hashes=hashes,verification_code_sha256=sha(__file__),resume_fingerprint=before,
                 checks=dict(all_expected_variants=True,all_required_cuts=True,all_coordinates=2112,
                             deterministic_block_and_source_weights=True,independent_validity=True,
                             complete_tree_structure_and_saved_cut_replay=True,
                             independent_maximum_overlap_retention=True,missing_cells_zero_agreement=True,
                             all_region_diagnostic_reductions=True,half_valid_cell_counts=True,
                             raw_half_profile_correlations=True),
                 qualifications=[
                     'Tree and cut replay does not independently re-optimize every Ward merge or prove global minimum-merge choices.',
                     'Only representative bootstrap/source-removal and both half field probes are reconstructed directly; other variants have exact weight, mask, tree, cut and agreement checks.',
                     'Half region profile means are retained and checked for availability and correlation; their full spatial averaging is not independently recomputed at every region.',
                     'Agreement is maximum-intersection membership retention, not Jaccard matching or boundary stability.',
                     'All missing weighted-variant cells may influence the fitted partition through main-field filling, but receive zero agreement credit.',
                     'Half profiles use their own available cells within fixed primary windows; raw-coordinate correlation differs from earlier corpus-z-score correlation.',
                     'This is numerical provenance and diagnostic consistency verification, not certification of landscape meaning or human relevance.'],
                 seconds=time.time()-started,finished_unix=time.time())
    if not direct_checks:
        receipt['qualifications'].insert(0,'Direct native all-axis probe comparisons were explicitly skipped in this run.')
    savej(receipt_path,receipt)
    print(json.dumps(dict(stage='diagnostics-delivery-verified',level=str(level),variants=len(variants),seconds=receipt['seconds'])),flush=True)
    return receipt


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('level',type=Path)
    parser.add_argument('--out',type=Path,default=DEFAULT_OUT)
    parser.add_argument('--force',action='store_true')
    parser.add_argument('--skip-direct-probes',action='store_true')
    args=parser.parse_args()
    verify(args.level,args.out,args.force,not args.skip_direct_probes)
