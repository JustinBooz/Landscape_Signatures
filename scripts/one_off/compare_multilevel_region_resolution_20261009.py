#!/usr/bin/env python3
"""Paired national Gaussian regionalization at 500 m and 1 km.

The 1 km input is the exact sum of original cell/source/block sufficient
statistics. Its Gaussian fields and Ward hierarchy are recomputed. Fine cells
are mapped to coarse cells only to compare the two resulting partitions; no
resized field, scores or labels are used as fit data. Heavy execution belongs
behind the project's memory gate. This script never starts other jobs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
from scipy import sparse
from sklearn.metrics import adjusted_rand_score

import multilevel_region_engine_20261009 as E

DEFAULT_OUT = Path('/media/jubooz/DISK_4/multilevel_regions_20261009')
BANDWIDTHS = (1, 2, 3, 5, 7, 10, 15, 20, 30, 50)
CUTS = (5, 10, 20, 50, 100, 200)
SCHEMA = 'multilevel-gaussian-resolution-comparison-v1'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        while block := handle.read(8 << 20):
            digest.update(block)
    return digest.hexdigest()


def savej(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


def savez(path, **values):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('wb') as handle:
        np.savez_compressed(handle, **values)
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


def files(paths):
    return {str(Path(path).resolve()): {'bytes': Path(path).stat().st_size, 'sha256': sha(path)} for path in paths}


def intact(root, outputs):
    return all((root / name).is_file() and (root / name).stat().st_size == value['bytes']
               and sha(root / name) == value['sha256'] for name, value in outputs.items())


def outputs(root, names):
    return {name: {'bytes': (root / name).stat().st_size, 'sha256': sha(root / name)} for name in names}


def coarsening_map(cell_ids, source_codes, block_ids, H, W):
    if H % 2 or W % 2:
        raise ValueError('The exact 2x2 coarsening requires even grid dimensions')
    cells = np.asarray(cell_ids, np.int64)
    coarse = (cells // W // 2) * (W // 2) + (cells % W // 2)
    key = np.column_stack((coarse, np.asarray(source_codes, np.int64), np.asarray(block_ids, np.int64)))
    unique, inverse = np.unique(key, axis=0, return_inverse=True)
    return unique, inverse


def coarse_inputs(out=DEFAULT_OUT, axis_chunk=64):
    out = Path(out)
    root_ready = out / 'READY.json'
    if not root_ready.exists():
        raise RuntimeError('Native capture staging READY.json is required')
    ready = json.loads(root_ready.read_text())
    source = out / 'scopes/national'
    source_files = [source / name for name in ('geometry.json', 'groups.npz', 'sums.npy')]
    for path in source_files:
        expected = [item for item in ready['files'] if item['path'] == str(path.relative_to(out))]
        if len(expected) != 1 or expected[0]['bytes'] != path.stat().st_size or expected[0]['sha256'] != sha(path):
            raise ValueError(f'National input no longer matches staging receipt: {path}')
    geometry = json.loads(source_files[0].read_text())
    if geometry['model'] != ready['model'] or geometry['cell_m'] != 500:
        raise ValueError('Expected current-model 500 m native national input')
    binding = dict(schema=SCHEMA, model=ready['model'], factor=2,
                   sources=files([root_ready, *source_files, Path(__file__).resolve()]))
    dest = out / 'resolution_comparison/input_1km'
    dest.mkdir(parents=True, exist_ok=True)
    finished = dest / 'READY.json'
    if finished.exists():
        existing = json.loads(finished.read_text())
        if existing.get('binding') != binding:
            raise ValueError('Existing coarsening has a different binding; preserve it and use a new output generation')
        if intact(dest, existing['outputs']):
            return dest
        raise ValueError('Existing coarsening failed output checksum validation')
    with np.load(source / 'groups.npz', allow_pickle=False) as z:
        source_cells, source_codes, count, blocks = [z[name] for name in ('cell_ids', 'source_codes', 'count', 'block_ids')]
        names = z['source_names']
    source_sums = np.load(source / 'sums.npy', mmap_mode='r', allow_pickle=False)
    if source_sums.shape != (len(count), 2112) or np.any(count <= 0):
        raise ValueError('Invalid national cell/source/block statistics')
    unique, inverse = coarsening_map(source_cells, source_codes, blocks, geometry['H'], geometry['W'])
    matrix = sparse.csr_matrix((np.ones(len(inverse)), (inverse, np.arange(len(inverse)))), shape=(len(unique), len(inverse)))
    coarse_count = np.bincount(inverse, weights=count, minlength=len(unique))
    if not np.array_equal(coarse_count, coarse_count.astype(np.int64)):
        raise ValueError('Capture counts ceased to be integers')
    coarse_count = coarse_count.astype(np.int64)
    source_count = np.bincount(source_codes, weights=count, minlength=len(names)).astype(np.int64)
    dest_count = np.bincount(unique[:, 1], weights=coarse_count, minlength=len(names)).astype(np.int64)
    if int(coarse_count.sum()) != int(count.sum()) or not np.array_equal(source_count, dest_count):
        raise AssertionError('Capture mass was not conserved by coarsening')
    shape = (len(unique), source_sums.shape[1])
    journal = dest / 'coarsen_checkpoint.json'
    temporary = dest / 'sums.inprogress.npy'
    if journal.exists():
        state = json.loads(journal.read_text())
        if state['binding'] != binding:
            raise ValueError('Partial coarsening has a different binding')
        # A restart may land between publishing sums.npy and its final receipt.
        if not temporary.exists() and int(state['next_axis']) == shape[1] and (dest / 'sums.npy').exists():
            temporary = dest / 'sums.npy'
        target = np.load(temporary, mmap_mode='r+')
        if target.shape != shape or target.dtype != np.float64:
            raise ValueError('Partial sums have wrong layout')
        first = int(state['next_axis'])
    else:
        target = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.float64, shape=shape)
        first = 0
        savej(journal, dict(binding=binding, next_axis=0, shape=list(shape)))
    for start in range(first, source_sums.shape[1], axis_chunk):
        stop = min(start + axis_chunk, source_sums.shape[1])
        values = np.asarray(source_sums[:, start:stop], np.float64)
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite native sums')
        target[:, start:stop] = matrix @ values
        target.flush()
        with temporary.open('rb') as handle:
            os.fsync(handle.fileno())
        savej(journal, dict(binding=binding, next_axis=stop, shape=list(shape)))
        print(json.dumps({'stage': 'coarsen', 'axes': stop, 'of': source_sums.shape[1]}), flush=True)
    maximum_error, scaled_error = 0., 0.
    for start in range(0, source_sums.shape[1], axis_chunk):
        values = np.asarray(source_sums[:, start:start + axis_chunk], np.float64)
        expected = values.sum(0, dtype=np.float64)
        actual = target[:, start:start + axis_chunk].sum(0, dtype=np.float64)
        absolute_mass = np.abs(values).sum(0, dtype=np.float64)
        error = np.abs(actual - expected)
        maximum_error = max(maximum_error, float(error.max()))
        scaled_error = max(scaled_error, float(np.max(error / np.maximum(absolute_mass, 1.))))
    if scaled_error > 1e-12:
        raise AssertionError(f'Axis sums were not conserved: scaled error {scaled_error}')
    checked = np.unique(np.rint(np.linspace(0, len(unique) - 1, min(32, len(unique)))).astype(int))
    for group in checked:
        expected = np.asarray(source_sums[inverse == group], np.float64).sum(0)
        np.testing.assert_allclose(target[group], expected, rtol=1e-12, atol=1e-10)
    target.flush()
    del target
    if temporary != dest / 'sums.npy':
        temporary.replace(dest / 'sums.npy')
    savez(dest / 'groups.npz', cell_ids=unique[:, 0], source_codes=unique[:, 1],
          count=coarse_count, block_ids=unique[:, 2], source_names=names)
    coarse_geometry = dict(geometry, H=geometry['H'] // 2, W=geometry['W'] // 2,
                           cell_m=1000., groups=len(unique), global_group_offset=None,
                           resolution_comparison=True,
                           derivation='Exact 2x2 addition of 500 m cell/source/global-block sums and counts; no averaging of cell means.')
    savej(dest / 'geometry.json', coarse_geometry)
    savej(finished, dict(binding=binding, complete=True,
                        checks={'total_captures': int(coarse_count.sum()), 'per_source_capture_counts': dest_count.tolist(),
                                'axis_sum_max_abs_error': maximum_error, 'axis_sum_max_absolute_mass_scaled_error': scaled_error,
                                'independent_group_sum_checks': len(checked), 'dtype': 'float64'},
                        outputs=outputs(dest, ['groups.npz', 'sums.npy', 'geometry.json'])))
    return dest


def coarsened_primary(out, bandwidth, coarse, fine, backend):
    dest = out / 'resolution_comparison' / f'gaussian_{bandwidth:05d}'
    dest.mkdir(parents=True, exist_ok=True)
    geometry = json.loads((coarse / 'geometry.json').read_text())
    fine_geometry = json.loads((fine / 'geometry.json').read_text())
    if fine_geometry['model'] != geometry['model']:
        raise ValueError('Fine and coarse model identities differ')
    if fine_geometry['family'] != 'gaussian' or fine_geometry['level'] != bandwidth:
        raise ValueError('Fine primary has a different field definition')
    parameters = fine_geometry.get('parameters', {})
    for name, expected in [('bandwidth_m', bandwidth * 1000), ('truncate', 4.), ('min_support', 1.)]:
        if name in parameters and parameters[name] != expected:
            raise ValueError(f'Fine Gaussian {name} differs from the paired comparison instrument')
    binding = dict(schema=SCHEMA, model=geometry['model'], bandwidth_km=bandwidth,
                   sources=files([coarse / 'READY.json', fine / 'PRIMARY.json', fine / 'geometry.json', fine / 'primary.npz',
                                  Path(E.__file__).resolve(), Path(__file__).resolve()]))
    checkpoint = dest / 'PRIMARY.json'
    if checkpoint.exists():
        result = json.loads(checkpoint.read_text())
        if result['binding'] != binding:
            raise ValueError('Coarse hierarchy binding changed; use a new output generation')
        if intact(dest, result['outputs']):
            return dest
        raise ValueError('Coarse primary output checksum mismatch')
    with np.load(coarse / 'groups.npz', allow_pickle=False) as groups:
        data = E.GroupData(groups['cell_ids'], groups['source_codes'], groups['count'],
                           np.load(coarse / 'sums.npy', mmap_mode='r'),
                           **{name: geometry[name] for name in ('H', 'W', 'cell_m', 'x0', 'y0')})
    t0 = time.time()
    f = E.gaussian_field(data, bandwidth * 1000, min_support=1, axis_chunk=32, backend=backend)
    cuts = [k for k in CUTS if k < len(f.cells)]
    if cuts != list(CUTS):
        raise ValueError('Insufficient 1 km support for the registered comparison cuts')
    tree = E.ward_hierarchy(f.values, f.cells, data.H, data.W, cell_m=data.cell_m, bridge_mode='nearest_largest')
    labels = E.cut_children(tree.children, len(f.cells), cuts)
    savez(dest / 'primary.npz', cells=f.cells, children=tree.children, distances=tree.distances,
          K=np.asarray(cuts), labels=np.stack([labels[k] for k in cuts]),
          support=f.support, denominator=f.denominator, radius=f.radius_cells, observed=f.observed)
    temp = dest / 'field.npy.tmp'
    with temp.open('wb') as handle:
        np.save(handle, f.values)
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(dest / 'field.npy')
    savej(dest / 'geometry.json', dict(geometry, family='gaussian', level=bandwidth, method=f.method,
                                     parameters=f.parameters, components_before=tree.components_before,
                                     component_sizes=tree.component_sizes.tolist(), bridges=tree.bridges,
                                     radius_unit='cells; -1 means no adaptive box',
                                     support_unit='kernel effective recorded captures, unit-peak Gaussian'))
    savej(checkpoint, dict(binding=binding, complete=True, seconds=time.time() - t0,
                          outputs=outputs(dest, ['primary.npz', 'field.npy', 'geometry.json']),
                          qualification='Resolution sensitivity fit only; no independent bootstrap/source-robustness claim.'))
    return dest


def comparison(out, bandwidth, coarse, fine):
    coarse_primary, fine_primary = coarse / 'primary.npz', fine / 'primary.npz'
    gf = json.loads((fine / 'geometry.json').read_text())
    gc = json.loads((coarse / 'geometry.json').read_text())
    if (gf['H'], gf['W'], gf['cell_m'], gf['x0'], gf['y0']) != (gc['H'] * 2, gc['W'] * 2, 500, gc['x0'], gc['y0']):
        raise ValueError('Fine/coarse lattice alignment mismatch')
    binding = dict(schema=SCHEMA, sources=files([fine_primary, coarse_primary,
                                                fine / 'geometry.json', coarse / 'geometry.json', Path(__file__).resolve()]))
    receipt_path = coarse / 'COMPARISON.json'
    if receipt_path.exists():
        previous = json.loads(receipt_path.read_text())
        if previous['binding'] == binding and intact(coarse, previous['outputs']):
            return previous
        raise ValueError('Existing comparison binding or output checksum changed')
    with np.load(fine_primary, allow_pickle=False) as z:
        fcells, fcuts, flabels = z['cells'], z['K'], z['labels']
    with np.load(coarse_primary, allow_pickle=False) as z:
        ccells, ccuts, clabels = z['cells'], z['K'], z['labels']
    # This is a comparison index, never a fitting input or a new display raster.
    containing = (fcells // gf['W'] // 2) * gc['W'] + fcells % gf['W'] // 2
    lookup = np.full(gc['H'] * gc['W'], -1, np.int64)
    lookup[ccells] = np.arange(len(ccells))
    coarse_rows = lookup[containing]
    common = coarse_rows >= 0
    if not common.any():
        raise ValueError('No common spatial support for resolution comparison')
    f_rows, c_rows = np.flatnonzero(common), coarse_rows[common]
    metrics, forward, backward, fpacked, cpacked = [], [], [], [], []
    for k in CUTS:
        fi, ci = np.flatnonzero(fcuts == k), np.flatnonzero(ccuts == k)
        if len(fi) != 1 or len(ci) != 1:
            raise ValueError(f'Comparison cut K={k} is absent')
        a, b = flabels[int(fi[0]), f_rows], clabels[int(ci[0]), c_rows]
        contingency = sparse.coo_matrix((np.ones(len(a)), (a, b)), shape=(k, k)).tocsr()
        fine_to_coarse = np.asarray(contingency.argmax(axis=1)).ravel()
        coarse_to_fine = np.asarray(contingency.argmax(axis=0)).ravel()
        same_f = b == fine_to_coarse[a]
        same_c = a == coarse_to_fine[b]
        metrics.append(dict(K=k, common_fine_cells=len(a), adjusted_rand=float(adjusted_rand_score(a, b)),
                            disagreement_fine_to_best_coarse=float(1 - same_f.mean()),
                            disagreement_coarse_to_best_fine=float(1 - same_c.mean()),
                            definition='Maximal-overlap match, both directions; unobserved common support has equal cell-area weight'))
        forward.append(~same_f)
        backward.append(~same_c)
        fpacked.append(a)
        cpacked.append(b)
    comparison_path = coarse / 'comparison_maps.npz'
    savez(comparison_path, cells=fcells[common], corresponding_coarse_cells=containing[common], K=np.asarray(CUTS),
          labels_500m=np.stack(fpacked), labels_1km_comparison_only=np.stack(cpacked),
          disagreement_fine_to_coarse=np.stack(forward), disagreement_coarse_to_fine=np.stack(backward))
    support_common = int(common.sum())
    support_fine_only = int((~common).sum())
    support_coarse_footprint = 4 * len(ccells)
    receipt = dict(binding=binding, complete=True, model=gf['model'], bandwidth_km=bandwidth,
                   comparison='Independently fitted 500 m and 1 km Gaussian fields at identical physical bandwidth',
                   support={'fine_cells': len(fcells), 'coarse_cells': len(ccells),
                            'common_area_km2': support_common * .25,
                            'fine_only_area_km2': support_fine_only * .25,
                            'coarse_only_area_km2': (support_coarse_footprint - support_common) * .25,
                            'common_fraction_of_fine_support': float(common.mean()),
                            'common_fraction_of_coarse_support': support_common / support_coarse_footprint},
                   metric='Euclidean all2112 unwhitened scene axes; equal cell weight within each Ward fit',
                   cuts=metrics, map_geometry={key: gf[key] for key in ('H', 'W', 'cell_m', 'x0', 'y0')},
                   outputs=outputs(coarse, ['comparison_maps.npz']),
                   limitations=['Grid spacing sensitivity is not physical boundary accuracy.',
                                'Common-support pairing maps each fine cell to its enclosing coarse cell for comparison only.',
                                'Neither field nor hierarchy is fitted from resized pixels or colours.',
                                'A result at one bandwidth does not substitute for the complete ten-bandwidth ladder.'])
    savej(receipt_path, receipt)
    print(json.dumps({'stage': 'resolution-comparison-complete', 'bandwidth_km': bandwidth,
                      'common_cells': support_common, 'receipt': str(receipt_path)}), flush=True)
    return receipt


def run_one(out, bandwidth, backend):
    out = Path(out)
    fine = out / 'regions/national' / f'gaussian_{bandwidth:05d}'
    if not (fine / 'PRIMARY.json').exists():
        raise RuntimeError(f'500 m Gaussian primary is required first: {fine}')
    inputs = coarse_inputs(out)
    coarse = coarsened_primary(out, bandwidth, inputs, fine, backend)
    return comparison(out, bandwidth, coarse, fine)


def battery():
    # Duplicate cell/source groups with different block identities must survive.
    cells = np.array([0, 1, 4, 5, 0, 2, 3, 15])
    codes = np.array([0, 0, 0, 0, 1, 0, 0, 1])
    blocks = np.array([7, 7, 7, 7, 7, 8, 9, 9])
    unique, inverse = coarsening_map(cells, codes, blocks, 4, 4)
    values = np.arange(8 * 3).reshape(8, 3).astype(float)
    matrix = sparse.csr_matrix((np.ones(8), (inverse, np.arange(8))), shape=(len(unique), 8))
    coarse = matrix @ values
    np.testing.assert_array_equal(coarse.sum(0), values.sum(0))
    for index, key in enumerate(unique):
        np.testing.assert_array_equal(coarse[index], values[inverse == index].sum(0))
    assert len(unique[(unique[:, 0] == 1) & (unique[:, 1] == 0)]) == 2
    # Fully equivalent fine/coarse partitions recover perfect agreement despite
    # an arbitrary relabelling; support areas use geometric, not capture, mass.
    a = np.array([0, 0, 1, 1, 2, 2])
    b = np.array([2, 2, 0, 0, 1, 1])
    assert adjusted_rand_score(a, b) == 1.
    grid = sparse.coo_matrix((np.ones(6), (a, b)), shape=(3, 3)).tocsr()
    assert np.all(b == np.asarray(grid.argmax(axis=1)).ravel()[a])
    assert np.all(a == np.asarray(grid.argmax(axis=0)).ravel()[b])
    print('Resolution comparison battery passed: exact group coarsening, block identity, axis-sum conservation, label permutation.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--bandwidth', type=int, choices=BANDWIDTHS)
    parser.add_argument('--backend', default='cuda:1')
    parser.add_argument('--coarsen-only', action='store_true')
    parser.add_argument('--battery', action='store_true')
    args = parser.parse_args()
    if args.battery:
        battery()
    elif args.coarsen_only:
        coarse_inputs(args.out)
    else:
        for bandwidth in [args.bandwidth] if args.bandwidth is not None else BANDWIDTHS:
            run_one(args.out, bandwidth, args.backend)


if __name__ == '__main__':
    main()
