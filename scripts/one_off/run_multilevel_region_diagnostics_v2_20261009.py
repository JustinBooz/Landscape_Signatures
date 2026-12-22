#!/usr/bin/env python3
"""Retain verifiable provenance for the frozen region diagnostic method.

This driver only runs diagnostics of an existing primary hierarchy. The original
runner, engine, primary outputs, random seed, variants and metric calculations
are unchanged. Added evidence includes every variant tree/cut, original validity
and field probes before unavailable rows are filled for topology. Production
dispatch remains the campaign owner's responsibility.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd

import multilevel_region_engine_20261009 as E
import run_multilevel_regions_20261009 as R

METHOD_VERSION = 'retained-variant-trees-v2'
DIRECTORY = 'diagnostics_v2'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        while chunk := handle.read(8 << 20):
            h.update(chunk)
    return h.hexdigest()


def sync_directory(path):
    fd = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def savej(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w') as handle:
        json.dump(value, handle, indent=2, allow_nan=False,
                  default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x))
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)
    sync_directory(path.parent)


def savez(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('wb') as handle:
        np.savez(handle, **arrays)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)
    sync_directory(path.parent)


def file_record(path):
    path = Path(path)
    return {'bytes': path.stat().st_size, 'sha256': sha(path)}


def diagnostic_binding(job):
    return {'primary_binding': R.binding(job), 'diagnostic_code_sha256': sha(__file__),
            'method_version': METHOD_VERSION,
            'primary_artifacts': {name: file_record(R.jobdir(job) / name)
                                  for name in ['PRIMARY.json', 'primary.npz', 'field.npy', 'geometry.json']
                                  if (R.jobdir(job) / name).exists()}}


def binding_arrays(bound):
    return {'binding': json.dumps(bound, sort_keys=True),
            'primary_binding': json.dumps(bound['primary_binding'], sort_keys=True),
            'diagnostic_code_sha256': bound['diagnostic_code_sha256'],
            'method_version': METHOD_VERSION}


def validate_cached(path, bound, required, cuts=None):
    """An atomic complete NPZ is reusable, including after a sidecar-write crash."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        if not set(required).issubset(z.files):
            raise ValueError(f'Incomplete diagnostic checkpoint: {path}')
        if json.loads(str(z['binding'])) != bound or str(z['diagnostic_code_sha256']) != bound['diagnostic_code_sha256']:
            raise ValueError(f'Diagnostic checkpoint binding differs: {path}')
        if json.loads(str(z['primary_binding'])) != bound['primary_binding']:
            raise ValueError(f'Primary checkpoint binding differs: {path}')
        if cuts is not None:
            np.testing.assert_array_equal(z['K'], cuts)
    record = file_record(path)
    sidecar = path.with_suffix('.checkpoint.json')
    if sidecar.exists():
        previous = json.loads(sidecar.read_text())
        if previous['binding'] != bound or previous['file'] != record:
            raise ValueError(f'Diagnostic checkpoint checksum differs: {path}')
    else:
        savej(sidecar, {'binding': bound, 'file': record, 'complete': True})
    return record


def probe_positions(valid):
    valid = np.asarray(valid, bool)
    positions = set([0, len(valid) // 2, len(valid) - 1])
    invalid = np.flatnonzero(~valid)
    if len(invalid):
        positions.add(int(invalid[0]))
    if not valid[list(positions)].any() and valid.any():
        positions.add(int(np.flatnonzero(valid)[0]))
    return np.asarray(sorted(positions), np.int64)


def variants(data, groups, main, job):
    blocks = np.unique(groups['block_ids'])
    block_index = np.searchsorted(blocks, groups['block_ids'])
    rng = np.random.default_rng(R.SEED)
    sources = np.unique(data.source_codes)
    entries = []
    for replicate in range(20):
        if job['scope'] == 'national':
            mult = np.bincount(rng.integers(0, len(blocks), len(blocks)), minlength=len(blocks)).astype(float)
        else:
            mult = rng.exponential(size=len(blocks))
            mult /= mult.mean()
        entries.append((f'bootstrap_{replicate:02d}', 'bootstrap', mult[block_index], mult))
    for source in sources:
        entries.append((f'holdout_{int(source)}', 'source_removal', (data.source_codes != source).astype(float), np.empty(0)))
    mass = np.bincount(data.source_codes, weights=data.count)
    equal = np.zeros_like(mass)
    equal[sources] = data.count.sum() / len(sources) / mass[sources]
    entries.append(('equal_sources', 'source_reweight', equal[data.source_codes], np.empty(0)))
    entries.append(('standardized_coordinates', 'coordinate_standardization', None, np.empty(0)))
    scale = np.maximum(np.std(main, axis=0, dtype=np.float64), 1e-12)
    return entries, blocks, block_index, scale


def diagnostics(job):
    dest = R.jobdir(job)
    bound = diagnostic_binding(job)
    base = bound['primary_binding']
    unavailable = dest / 'UNAVAILABLE.json'
    if unavailable.exists():
        if json.loads(unavailable.read_text())['binding'] != base:
            raise ValueError('Unavailable primary has another binding')
        return {'status': 'primary_unavailable', 'job': job}
    original = json.loads((dest / 'PRIMARY.json').read_text())
    if original['binding'] != base:
        raise ValueError('Primary binding differs from the frozen helper/input identities')
    if len(bound['primary_artifacts']) != 4:
        raise ValueError('The primary generation is incomplete')
    completed = dest / 'DIAGNOSTICS.json'
    if completed.exists():
        previous = json.loads(completed.read_text())
        if previous.get('diagnostic_binding') != bound or previous.get('binding') != base:
            raise ValueError('Existing diagnostics lack this versioned provenance; preserve that generation separately')
        for name, record in previous['outputs'].items():
            if file_record(dest / name) != record:
                raise ValueError(f'Completed diagnostic output checksum differs: {name}')
        print(json.dumps({'stage': 'diagnostics-v2-reuse', 'job': job}), flush=True)
        return previous
    work = dest / DIRECTORY
    work.mkdir(parents=True, exist_ok=True)
    existing_binding = work / 'BINDING.json'
    if existing_binding.exists() and json.loads(existing_binding.read_text()) != bound:
        raise ValueError('Partial diagnostic generation uses another binding')
    savej(existing_binding, bound)
    data, geometry, groups = R.load_scope(R.OUT / 'scopes' / job['scope'])
    with np.load(dest / 'primary.npz', allow_pickle=False) as p:
        cells, all_cuts, all_labels = p['cells'], p['K'], p['labels']
        recorded_radius, recorded_support = p['radius'], p['support']
    main = np.load(dest / 'field.npy', mmap_mode='r')
    # Exactly the original comparison domain and footprint checks.
    primary = R.field(data, geometry, job)
    np.testing.assert_allclose(primary.values, main, rtol=2e-6, atol=1e-7)
    np.testing.assert_array_equal(primary.cells, cells)
    np.testing.assert_array_equal(primary.radius_cells, recorded_radius)
    np.testing.assert_allclose(primary.support, recorded_support)
    cuts = [k for k in ([5, 10, 20, 50, 100, 200, 500] if job['scope'] != 'national' else [5, 10, 20, 50, 100]) if k in all_cuts]
    main_labels = {k: all_labels[int(np.flatnonzero(all_cuts == k)[0])] for k in cuts}
    entries, blocks, block_index, scale = variants(data, groups, main, job)
    results = []
    common_arrays = binding_arrays(bound)
    required = ['K', 'agreement', 'valid', 'children', 'distances', 'labels', 'cells',
                'probe_positions', 'probe_values', 'group_weights', 'standardization_scale',
                'binding', 'primary_binding', 'diagnostic_code_sha256']
    for name, family, weights, block_weights in entries:
        path = work / f'{name}.npz'
        if not path.exists():
            if weights is None:
                values = np.asarray(main / scale, dtype=np.float32)
                valid = np.ones(len(main), bool)
                probes = probe_positions(valid)
                probe_values = values[probes].copy()
                probe_support = primary.support[probes]
                probe_denominator = primary.denominator[probes]
                probe_observed = primary.observed[probes]
            else:
                field = R.field(data, geometry, job, weights, primary)
                np.testing.assert_array_equal(field.cells, cells)
                values = field.values
                valid = np.isfinite(values).all(1)
                probes = probe_positions(valid)
                # This copy must precede the topology-only fill below.
                probe_values = values[probes].copy()
                probe_support = field.support[probes]
                probe_denominator = field.denominator[probes]
                probe_observed = field.observed[probes]
                values[~valid] = main[~valid]
            tree = E.ward_hierarchy(values, cells, data.H, data.W, cell_m=data.cell_m,
                                    bridge_mode='error' if job['scope'] != 'national' else 'nearest_largest')
            partitions = E.cut_children(tree.children, len(values), cuts)
            labels = np.stack([partitions[k] for k in cuts])
            agreement = []
            for k in cuts:
                masked = partitions[k].copy()
                masked[~valid] = -1
                agreement.append(R.match(main_labels[k], masked))
            savez(path, K=cuts, agreement=np.stack(agreement), valid=valid, cells=cells,
                  children=tree.children, distances=tree.distances, labels=labels,
                  probe_positions=probes, probe_cells=cells[probes], probe_values=probe_values,
                  probe_support=probe_support, probe_denominator=probe_denominator, probe_observed=probe_observed,
                  group_weights=np.empty(0, np.float64) if weights is None else weights,
                  block_ids=blocks, block_weights=block_weights,
                  standardization_scale=scale if weights is None else np.empty(0, np.float64),
                  components_before=np.int64(tree.components_before), component_sizes=tree.component_sizes,
                  bridges_json=json.dumps(tree.bridges, sort_keys=True), variant=name, family=family,
                  labels_semantics='Complete pre-mask hierarchy labels; invalid rows receive -1 only for agreement computation.',
                  probe_semantics='All original coordinates before primary filling; standardization variant instead records its declared transformed coordinates.',
                  probe_mass_semantics='For standardized_coordinates, support/denominator/observed are inherited from the unchanged primary footprint.',
                  **common_arrays)
            print(json.dumps({'stage': 'diagnostic-v2-variant', 'job': job, 'variant': name}), flush=True)
        validate_cached(path, bound, required, cuts)
        with np.load(path, allow_pickle=False) as z:
            results.append({'variant': name, 'family': family, 'file': str(path.relative_to(dest)),
                            'valid_cells': int(z['valid'].sum()), 'agreement_mean': z['agreement'].mean(1).tolist()})
    halves = []
    for parity in [0, 1]:
        probe_path = work / f'half_{parity}_probes.npz'
        profile_paths = {k: work / f'half_{parity}_K{k:04d}.npz' for k in cuts}
        if probe_path.exists():
            validate_cached(probe_path, bound, ['valid', 'probe_positions', 'probe_values', 'group_weights', *common_arrays])
        for path in profile_paths.values():
            if path.exists():
                validate_cached(path, bound, ['profiles', 'valid_cells_per_region', *common_arrays])
        if not probe_path.exists() or not all(path.exists() for path in profile_paths.values()):
            weights = (block_index % 2 == parity).astype(float)
            hf = R.field(data, geometry, job, weights, primary)
            np.testing.assert_array_equal(hf.cells, cells)
            available = np.isfinite(hf.values).all(1)
            probes = probe_positions(available)
            if not probe_path.exists():
                savez(probe_path, cells=cells, valid=available, group_weights=weights,
                      probe_positions=probes, probe_cells=cells[probes], probe_values=hf.values[probes].copy(),
                      probe_support=hf.support[probes], probe_denominator=hf.denominator[probes],
                      probe_observed=hf.observed[probes], parity=np.int64(parity), block_ids=blocks,
                      **common_arrays)
            for k, lab in main_labels.items():
                if profile_paths[k].exists():
                    continue
                mass = np.bincount(lab[available], minlength=k)
                profile = np.full((k, main.shape[1]), np.nan)
                for axis in range(main.shape[1]):
                    profile[:, axis] = np.divide(np.bincount(lab[available], weights=hf.values[available, axis], minlength=k),
                                                  mass, out=np.full(k, np.nan), where=mass > 0)
                savez(profile_paths[k], profiles=profile, valid_cells_per_region=mass, **common_arrays)
        validate_cached(probe_path, bound, ['valid', 'probe_positions', 'probe_values', 'group_weights', *common_arrays])
        profiles = {}
        for k, path in profile_paths.items():
            validate_cached(path, bound, ['profiles', 'valid_cells_per_region', *common_arrays])
            with np.load(path, allow_pickle=False) as z:
                profiles[k] = z['profiles']
        halves.append(profiles)
    split = {}
    for k in cuts:
        a, b = halves[0][k], halves[1][k]
        valid_regions = np.isfinite(a).all(1) & np.isfinite(b).all(1)
        correlations = np.full(k, np.nan)
        for region in np.flatnonzero(valid_regions):
            if a[region].std() > 0 and b[region].std() > 0:
                correlations[region] = np.corrcoef(a[region], b[region])[0, 1]
        split[str(k)] = {'finite_regions': int(np.isfinite(correlations).sum()),
                         'median_profile_r': float(np.nanmedian(correlations)) if np.isfinite(correlations).any() else None}
        table = pd.read_parquet(dest / f'regions_K{k:04d}.parquet')
        table['split_half_raw_profile_r'] = correlations
        lab = main_labels[k]
        population = np.bincount(lab, minlength=k)
        for family in ['bootstrap', 'source_removal', 'source_reweight', 'coordinate_standardization']:
            members = [record for record in results if record['family'] == family]
            per_cell = np.zeros(len(lab), float)
            for member in members:
                with np.load(dest / member['file'], allow_pickle=False) as z:
                    per_cell += z['agreement'][cuts.index(k)]
            per_cell /= len(members)
            regional = np.bincount(lab, weights=per_cell, minlength=k) / population
            table['stability' if family == 'bootstrap' else family + '_sensitivity'] = regional if family == 'bootstrap' else 1 - regional
        path = work / f'regions_K{k:04d}.parquet'
        temporary = path.with_name(path.name + '.tmp')
        table.to_parquet(temporary, index=False)
        with temporary.open('rb') as handle:
            os.fsync(handle.fileno())
        temporary.replace(path)
        sync_directory(path.parent)
    produced = [path for path in sorted(work.iterdir()) if path.is_file() and not path.name.endswith('.tmp')]
    if diagnostic_binding(job) != bound:
        raise ValueError('A bound primary, staged input, or numerical source changed during diagnostics')
    receipt = {'model': R.MODEL, 'job': job, 'binding': base, 'diagnostic_binding': bound,
               'diagnostic_script': str(Path(__file__).resolve()), 'diagnostic_code_sha256': bound['diagnostic_code_sha256'],
               'diagnostic_directory': DIRECTORY, 'method_version': METHOD_VERSION,
               'K': cuts, 'variants': results, 'split_half_raw_coordinate_correlation': split,
               'split_half_note': 'Raw full-coordinate profile correlation; differs from prior z-score correlation. Per-region profiles retained for interpretation.',
               'missing_holdout_cells': 'primary topology bridge only; no agreement credit',
               'seed': R.SEED, 'method_change': 'None: retained provenance only; numerical helper functions, variants, seed and metrics preserved.',
               'outputs': {str(path.relative_to(dest)): file_record(path) for path in produced},
               'primary_inputs': {name: file_record(dest / name) for name in ['PRIMARY.json', 'primary.npz', 'field.npy', 'geometry.json']},
               'independent_verification': 'not supplied by this production receipt', 'finished': time.time()}
    savej(completed, receipt)
    print(json.dumps({'stage': 'diagnostics-v2-complete', 'job': job, 'variants': len(results)}), flush=True)
    return receipt


def smoke(directory):
    """All variants against the unchanged original driver on a 2,112-axis fixture."""
    directory = Path(directory).resolve()
    if directory.exists() and any(directory.iterdir()):
        raise ValueError('Smoke directory must be new or empty; preserve prior fixtures')
    directory.mkdir(parents=True, exist_ok=True)
    old_out, old_model = R.OUT, R.MODEL
    R.OUT, R.MODEL = directory, 'synthetic-diagnostic-provenance-fixture-2112'
    try:
        rng = np.random.default_rng(412)
        h, w = 14, 16
        cells = np.arange(h * w)
        sources = ((cells % w) >= w // 2).astype(np.int64)
        count = np.full(len(cells), 2, np.int64)
        e = 2483000 + (cells % w + .5) * 500
        n = 1072000 + (cells // w + .5) * 500
        blocks = (e // 5000).astype(np.int64) * 10000 + (n // 5000).astype(np.int64)
        values = rng.normal(0, .03, (len(cells), 2112)).astype(np.float32)
        values[:, 0] += (sources * 2 - 1)
        values[:, 1] += (cells // w) / h
        scope = directory / 'scopes/national'
        scope.mkdir(parents=True)
        geometry = {'H': h, 'W': w, 'cell_m': 500., 'x0': 2483000., 'y0': 1072000.,
                    'model': R.MODEL, 'capture_count': int(count.sum()), 'block_m': 5000,
                    'crs': 'EPSG:2056', 'axis_count': 2112}
        savej(scope / 'geometry.json', geometry)
        savez(scope / 'groups.npz', cell_ids=cells, source_codes=sources, count=count, block_ids=blocks,
              source_names=np.array(['left-source', 'right-source']))
        np.save(scope / 'sums.npy', values.astype(np.float64) * count[:, None])
        savej(directory / 'READY.json', {'model': R.MODEL, 'fixture': True, 'axis_count': 2112,
              'native_capture_count': int(count.sum()),
              'files': [dict(path=str(path.relative_to(directory)), **file_record(path)) for path in sorted(scope.iterdir())]})
        job = {'scope': 'national', 'family': 'adaptive', 'level': 2}
        R.mainfit(job)
        dest = R.jobdir(job)
        primary_before = {str(path.relative_to(dest)): file_record(path) for path in dest.iterdir() if path.is_file()}
        # The original output is preserved beside the new output for a direct
        # same-input, all-variant numerical comparison, not a hand-built oracle.
        R.diagnostics(job)
        (dest / 'DIAGNOSTICS.json').replace(dest / 'ORIGINAL_DIAGNOSTICS.json')
        reference = json.loads((dest / 'ORIGINAL_DIAGNOSTICS.json').read_text())
        current = diagnostics(job)
        assert len(current['variants']) == 24
        comparisons, missing_probe_rows = [], 0
        for entry in current['variants']:
            with np.load(dest / 'diagnostics' / f"{entry['variant']}.npz", allow_pickle=False) as original, np.load(dest / entry['file'], allow_pickle=False) as revised:
                for name in ('K', 'agreement', 'valid'):
                    np.testing.assert_array_equal(original[name], revised[name])
                labels = revised['labels']
                recovered = E.cut_children(revised['children'], len(revised['valid']), revised['K'].tolist())
                for index, k in enumerate(revised['K']):
                    np.testing.assert_array_equal(labels[index], recovered[int(k)])
                invalid_probes = ~revised['valid'][revised['probe_positions']]
                if invalid_probes.any():
                    assert np.isnan(revised['probe_values'][invalid_probes]).all()
                    assert (revised['labels'][:, ~revised['valid']] >= 0).all()
                    missing_probe_rows += int(invalid_probes.sum())
                comparisons.append(entry['variant'])
        for parity in (0, 1):
            for k in current['K']:
                filename = f'half_{parity}_K{k:04d}.npz'
                with np.load(dest / 'diagnostics' / filename) as original, np.load(dest / DIRECTORY / filename) as revised:
                    np.testing.assert_array_equal(original['profiles'], revised['profiles'])
                    np.testing.assert_array_equal(original['valid_cells_per_region'], revised['valid_cells_per_region'])
        for k in current['K']:
            a = pd.read_parquet(dest / 'diagnostics' / f'regions_K{k:04d}.parquet')
            b = pd.read_parquet(dest / DIRECTORY / f'regions_K{k:04d}.parquet')
            pd.testing.assert_frame_equal(a, b, check_exact=True)
        assert current['split_half_raw_coordinate_correlation'] == reference['split_half_raw_coordinate_correlation']
        assert missing_probe_rows > 0
        for name, record in primary_before.items():
            assert file_record(dest / name) == record
        output_hashes = current['outputs']
        diagnostics(job)
        assert json.loads((dest / 'DIAGNOSTICS.json').read_text())['outputs'] == output_hashes
        # Exercise a partial resume with the final receipt absent. Every costly
        # variant tree checkpoint is reused; half-profile checkpoints remain.
        completed_copy = dest / 'DIAGNOSTICS_first_complete.json'
        shutil.copyfile(dest / 'DIAGNOSTICS.json', completed_copy)
        (dest / 'DIAGNOSTICS.json').unlink()
        diagnostics(job)
        assert json.loads((dest / 'DIAGNOSTICS.json').read_text())['outputs'] == output_hashes
        result = {'complete': True, 'fixture': str(directory), 'diagnostic_code_sha256': sha(__file__),
                  'all_axes': 2112, 'cells': h * w, 'bootstrap_variants': 20, 'source_holdouts': 2,
                  'total_variants_compared': len(comparisons), 'exact_original_agreement_and_validity': True,
                  'exact_original_half_profiles_and_counts': True, 'exact_original_region_metrics': True,
                  'retained_trees_and_premask_labels_replay': True, 'missing_probe_rows_preserved': missing_probe_rows,
                  'primary_outputs_unchanged': True, 'completed_and_partial_resume_output_hashes_identical': True,
                  'interpretation': 'Engineering known-input comparison, not empirical landscape results.'}
        savej(directory / 'SMOKE_VERIFIED.json', result)
        print(json.dumps(result), flush=True)
        return result
    finally:
        R.OUT, R.MODEL = old_out, old_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', nargs='?', choices=['one', 'diagnostics'], default='one')
    parser.add_argument('--scope')
    parser.add_argument('--family', default='adaptive', choices=['adaptive', 'gaussian'])
    parser.add_argument('--level', type=int)
    parser.add_argument('--diagnostic', action='store_true', help='Accepted for campaign CLI compatibility; this driver only performs diagnostics')
    parser.add_argument('--smoke-dir', type=Path)
    args = parser.parse_args()
    if args.smoke_dir is not None:
        smoke(args.smoke_dir)
        return
    if not (R.OUT / 'READY.json').exists():
        raise RuntimeError('Verified staged inputs are required')
    if args.mode == 'one':
        if args.scope is None or args.level is None:
            parser.error('--scope and --level are required for one diagnostic job')
        todo = [{'scope': args.scope, 'family': args.family, 'level': args.level}]
    else:
        todo = [job for job in R.jobs() if args.scope is None or job['scope'] == args.scope]
    for job in todo:
        diagnostics(job)


if __name__ == '__main__':
    main()
