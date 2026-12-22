#!/usr/bin/env python3
"""Independently verify finished current-model region maps for handoff.

Only levels with both PRIMARY.json and public/PACKAGE.json are eligible. A
verification receipt does not certify pending robustness diagnostics. Native
group means are reconstructed directly at three fixed supported lattice cells,
without invoking the field engine or using smoothed fields as reference data.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = Path('/media/jubooz/DISK_4/multilevel_regions_20261009')
MODEL = '9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'
SCHEMA = 'multilevel-region-delivery-verification-v1'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        while block := handle.read(8 << 20):
            digest.update(block)
    return digest.hexdigest()


def savej(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def fingerprint(paths):
    """Fast repeat gate over files already hashed by a completed verification."""
    records = {}
    for path in sorted(set(map(str, paths))):
        stat = Path(path).stat()
        records[path] = dict(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                             ctime_ns=stat.st_ctime_ns, device=stat.st_dev, inode=stat.st_ino)
    return records


def diagnostics_status(level, binding):
    path = level / 'DIAGNOSTICS.json'
    if path.exists():
        diagnostics = json.loads(path.read_text())
        require(diagnostics.get('binding') == binding, 'Diagnostics belong to a different numerical binding')
        return {'status': 'complete_receipt_present', 'sha256': sha(path),
                'qualification': 'This delivery check has not independently replicated all robustness variants.'}
    return {'status': 'pending', 'qualification': 'These primary maps are not yet certified for bootstrap or source robustness.'}


def direct_field(groups, sums, geometry, cell, radius, axis_chunk=64):
    """Literal box/kernel weights at one cell, independent of integral/FFT code."""
    width = int(geometry['W'])
    row, col = divmod(int(cell), width)
    input_rows, input_cols = np.divmod(groups['cell_ids'], width)
    dy, dx = input_rows - row, input_cols - col
    counts = np.asarray(groups['count'], np.float64)
    family = geometry['family']
    if family == 'adaptive':
        weights = ((np.abs(dy) <= radius) & (np.abs(dx) <= radius)).astype(np.float64)
        denominator = float(weights @ counts)
        support = denominator
        threshold = float(geometry['parameters']['min_count'])
        require(support >= threshold, 'Saved adaptive radius lacks minimum support')
        ladder = geometry['parameters']['radii']
        require(int(radius) in ladder, 'Adaptive radius is not in the saved candidate ladder')
        for previous in [r for r in ladder if r < radius]:
            earlier = ((np.abs(dy) <= previous) & (np.abs(dx) <= previous))
            require(float(counts[earlier].sum()) < threshold, 'Adaptive radius was not the smallest eligible radius')
    elif family == 'gaussian':
        params = geometry['parameters']
        sigma = float(params['bandwidth_m']) / float(geometry['cell_m'])
        require(np.isclose(sigma, params['sigma_cells']), 'Gaussian bandwidth/sigma mismatch')
        halfwidth = int(float(params['truncate']) * sigma + .5)
        offsets = np.arange(-halfwidth, halfwidth + 1, dtype=np.float64)
        kernel = np.exp(-.5 * (offsets / sigma) ** 2)
        kernel /= kernel.sum()
        inside = (np.abs(dy) <= halfwidth) & (np.abs(dx) <= halfwidth)
        weights = np.zeros(len(counts), np.float64)
        weights[inside] = kernel[dy[inside] + halfwidth] * kernel[dx[inside] + halfwidth]
        denominator = float(weights @ counts)
        support = denominator * 2 * np.pi * sigma * sigma
        require(support >= float(params['min_support']) * (1 - 1e-12), 'Gaussian cell lacks primary support')
        require(radius == -1, 'Gaussian radius must use the no-box sentinel')
    else:
        raise ValueError(f'Unknown field family {family}')
    require(denominator > 0, 'No direct group mass at supported cell')
    selected = np.flatnonzero(weights > 0)
    result = np.empty(sums.shape[1], np.float64)
    for start in range(0, sums.shape[1], axis_chunk):
        stop = min(start + axis_chunk, sums.shape[1])
        values = np.asarray(sums[selected, start:stop], np.float64)
        require(np.isfinite(values).all(), 'Nonfinite direct native group input')
        result[start:stop] = weights[selected] @ values / denominator
    observed = bool(np.any((groups['cell_ids'] == cell) & (counts > 0)))
    return result, support, observed, len(selected)


def check_tree(children, distances, n):
    require(children.shape == (n - 1, 2), 'Incomplete Ward tree')
    require(np.issubdtype(children.dtype, np.integer), 'Ward children are not integer node indices')
    require(distances.shape == (n - 1,) and np.isfinite(distances).all() and np.all(distances >= 0),
            'Invalid Ward merge distances')
    parents = np.arange(n, 2 * n - 1)
    require(np.all(children >= 0) and np.all(children < parents[:, None]), 'Tree refers to an unborn or invalid child')
    counts = np.bincount(children.reshape(-1), minlength=2 * n - 1)
    require(np.all(counts[:-1] == 1) and counts[-1] == 0, 'Tree does not use every nonroot node exactly once')


def check_cuts(children, n, cuts, labels):
    # A separate union-find replay validates all stored partitions without
    # reusing the engine's cut extraction implementation or allocating all cuts.
    parent = np.arange(n, dtype=np.int64)
    representative = np.empty(2 * n - 1, np.int64)
    representative[:n] = np.arange(n)

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return int(index)

    cut_row = {int(k): index for index, k in enumerate(cuts)}
    checked = 0
    for merge, (left, right) in enumerate(children):
        a, b = root(representative[left]), root(representative[right])
        require(a != b, 'Ward tree attempted to merge an existing component with itself')
        parent[b] = a
        representative[n + merge] = a
        k = n - merge - 1
        if k in cut_row:
            # Vectorized path compression is independent of output label IDs.
            ancestry = parent.copy()
            while True:
                next_ancestry = parent[ancestry]
                if np.array_equal(ancestry, next_ancestry):
                    break
                ancestry = next_ancestry
            parent[:] = ancestry
            row = labels[cut_row[k]]
            require(np.issubdtype(row.dtype, np.integer) and row.min() == 0 and row.max() == k - 1,
                    f'Invalid label range at K={k}')
            require(len(np.unique(row)) == k and len(np.unique(ancestry)) == k, f'Empty region at K={k}')
            pairing = np.unique(np.column_stack((ancestry, row)), axis=0)
            require(len(pairing) == k, f'Labels disagree with Ward tree at K={k}')
            checked += 1
    require(checked == len(cuts), 'Some saved cuts were not present in the tree')
    return checked


def verify(level, out=DEFAULT_OUT, force=False):
    out, level = Path(out).resolve(), Path(level).resolve()
    primary_path, package_path = level / 'PRIMARY.json', level / 'public/PACKAGE.json'
    if not primary_path.exists() or not package_path.exists():
        print(json.dumps({'stage': 'delivery-pending', 'level': str(level),
                          'reason': 'PRIMARY.json and public/PACKAGE.json must both be complete'}), flush=True)
        return None
    started = time.time()
    primary = json.loads(primary_path.read_text())
    package = json.loads(package_path.read_text())
    geometry = json.loads((level / 'geometry.json').read_text())
    ready = json.loads((out / 'READY.json').read_text())
    require(primary['model'] == package['model'] == geometry['model'] == ready['model'] == MODEL,
            'Model identity differs between inputs and outputs')
    binding = primary['binding']
    require(binding['model'] == MODEL and binding['job'] == primary['job'], 'Invalid primary binding')
    scope = out / 'scopes' / primary['job']['scope']
    bound_paths = [out / name if '/' in name or name == 'READY.json' else Path(__file__).with_name(name)
                   for name in binding['inputs']]
    checked_paths = [primary_path, package_path, level / 'geometry.json', level / 'primary.npz',
                     level / 'field.npy', out / 'READY.json', Path(__file__).resolve(),
                     *bound_paths, *(scope / name for name in ('geometry.json', 'groups.npz', 'sums.npy')),
                     *map(Path, package['sources']), *(level / 'public' / name for name in package['outputs'])]
    support_audit = out / 'GAUSSIAN_SUPPORT_CONVENTION.json'
    if support_audit.exists():
        checked_paths.append(support_audit)
    current_fingerprint = fingerprint(checked_paths)
    receipt_path = level / 'DELIVERY_VERIFIED.json'
    if not force and receipt_path.exists():
        previous = json.loads(receipt_path.read_text())
        if (previous.get('schema') == SCHEMA and previous.get('complete') is True
                and previous.get('binding') == binding
                and previous.get('resume_fingerprint') == current_fingerprint
                and previous.get('verification_code_sha256') == sha(__file__)):
            previous['diagnostics_at_verification'] = diagnostics_status(level, binding)
            previous['last_resume_check_unix'] = time.time()
            savej(receipt_path, previous)
            print(json.dumps({'stage': 'delivery-verified-reuse', 'level': str(level),
                              'diagnostics': previous['diagnostics_at_verification']['status']}), flush=True)
            return previous
    for name, expected in binding['inputs'].items():
        path = out / name if '/' in name or name == 'READY.json' else Path(__file__).with_name(name)
        require(path.is_file() and sha(path) == expected, f'Primary binding no longer matches {name}')
    input_files = {item['path']: item for item in ready['files']}
    for name in ('geometry.json', 'groups.npz', 'sums.npy'):
        path = scope / name
        recorded = input_files[str(path.relative_to(out))]
        require(path.stat().st_size == recorded['bytes'] and sha(path) == recorded['sha256'],
                f'Native staged source checksum mismatch: {path}')
    for path, recorded in package['sources'].items():
        require(Path(path).stat().st_size == recorded['bytes'] and sha(path) == recorded['sha256'],
                f'Packaged source checksum mismatch: {path}')
    for name, recorded in package['outputs'].items():
        path = level / 'public' / name
        require(path.stat().st_size == recorded['bytes'] and sha(path) == recorded['sha256'],
                f'Package output checksum mismatch: {path}')
    print(json.dumps({'stage': 'delivery-checksums', 'level': str(level)}), flush=True)

    with np.load(level / 'primary.npz', allow_pickle=False) as z:
        cells, children, distances, cuts, labels, radius, support, observed = [
            z[name] for name in ('cells', 'children', 'distances', 'K', 'labels', 'radius', 'support', 'observed')]
    n, h, w = len(cells), int(geometry['H']), int(geometry['W'])
    require(n == primary['cells'] == package['cells'] and np.array_equal(cuts, primary['K']), 'Primary dimensions differ')
    require(len(np.unique(cells)) == n and cells.min() >= 0 and cells.max() < h * w, 'Invalid support cell indices')
    require(labels.shape == (len(cuts), n) and np.all(np.diff(cuts) > 0), 'Saved cuts have invalid layout')
    require(np.array_equal(cuts, np.arange(2, min(n, 501 if primary['job']['scope'] != 'national' else 201))),
            'Saved cuts do not contain the complete required ladder')
    check_tree(children, distances, n)
    cut_checks = check_cuts(children, n, cuts, labels)
    print(json.dumps({'stage': 'delivery-tree', 'level': str(level), 'cuts': cut_checks}), flush=True)
    fields = np.load(level / 'field.npy', mmap_mode='r', allow_pickle=False)
    require(fields.shape == (n, 2112), 'Field does not contain all current model coordinates')
    for start in range(0, n, 2048):
        require(np.isfinite(fields[start:start + 2048]).all(), 'Nonfinite supported field values')
    for name, values in [('support', support), ('radius', radius), ('observed', observed)]:
        require(values.shape == (n,) and np.isfinite(values).all(), f'Invalid {name} vector')
    require(np.all(support > 0) and np.isin(observed, [0, 1]).all(), 'Invalid support or observation flags')
    geometry_input = json.loads((scope / 'geometry.json').read_text())
    require(all(geometry[key] == geometry_input[key] for key in ('H', 'W', 'cell_m', 'x0', 'y0', 'model')),
            'Output field geometry differs from native group geometry')
    with np.load(scope / 'groups.npz', allow_pickle=False) as groups:
        sums = np.load(scope / 'sums.npy', mmap_mode='r', allow_pickle=False)
        source_groups = {name: groups[name] for name in ('cell_ids', 'count')}
        direct = []
        for position in np.unique([0, n // 2, n - 1]):
            expected, expected_support, expected_observed, used_groups = direct_field(
                source_groups, sums, geometry, int(cells[position]), int(radius[position]))
            actual = np.asarray(fields[position], np.float64)
            np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=1e-7,
                                       err_msg=f'Direct all-axis mean mismatch at row {position}')
            np.testing.assert_allclose(support[position], expected_support, rtol=1e-10, atol=1e-9)
            require(bool(observed[position]) == expected_observed, 'Observation flag differs from native group support')
            direct.append(dict(position=int(position), cell=int(cells[position]), groups=used_groups,
                               all_axes=2112, max_abs_score_error=float(np.max(np.abs(actual - expected))),
                               support_error=float(abs(support[position] - expected_support)),
                               radius=int(radius[position]), observed=expected_observed))
    print(json.dumps({'stage': 'delivery-direct-means', 'level': str(level), 'checks': direct}), flush=True)

    public = level / 'public'
    palette = json.loads((public / 'palettes.json').read_text())
    bounds = [geometry['x0'], geometry['y0'], geometry['x0'] + w * geometry['cell_m'], geometry['y0'] + h * geometry['cell_m']]
    require(palette['crs'] == 'EPSG:2056' and palette['bounds'] == bounds and palette['H'] == h and palette['W'] == w,
            'Package map geometry differs')
    require(np.array_equal(palette['K'], cuts), 'Package hierarchy ladder differs')
    with gzip.open(public / 'labels.bin.gz', 'rb') as handle:
        require(np.array_equal(np.frombuffer(handle.read(4), '<u4'), [n]), 'Binary cell count differs')
        require(np.array_equal(np.frombuffer(handle.read(n * 4), '<u4'), cells), 'Binary support indices differ')
        for row in labels:
            require(np.array_equal(np.frombuffer(handle.read(n * 2), '<u2'), row), 'Binary hierarchy labels differ')
        require(not handle.read(1), 'Unexpected binary trailing bytes')
    with np.load(public / 'support.npz', allow_pickle=False) as z:
        for name, values in [('cells', cells), ('radius', radius), ('support', support), ('observed', observed)]:
            require(np.array_equal(z[name], values), f'Package {name} differs from numerical primary')
    images = []
    expected_alpha = np.zeros(h * w, np.uint8)
    expected_alpha[cells] = 255
    expected_alpha = np.flipud(expected_alpha.reshape(h, w))
    north_rows, columns = h - 1 - cells // w, cells % w
    for name in package['outputs']:
        if not (name.startswith('regions_K') and name.endswith('.webp')):
            continue
        k = int(name.removeprefix('regions_K').removesuffix('.webp'))
        cut_index = np.flatnonzero(cuts == k)
        require(len(cut_index) == 1, 'Rendered K is absent from numerical hierarchy')
        cut_index = int(cut_index[0])
        colours = np.asarray(palette['palette'][cut_index], np.uint8).reshape(k, 3)
        with Image.open(public / name) as image:
            rgba = np.asarray(image.convert('RGBA'))
        require(rgba.shape == (h, w, 4) and np.array_equal(rgba[:, :, 3], expected_alpha),
                'Raster transparency or north-up orientation differs from support')
        require(np.array_equal(rgba[north_rows, columns, :3], colours[labels[cut_index]]),
                'Rendered cell colours do not match saved labels and legend')
        images.append(name)
    diagnostic_status = diagnostics_status(level, binding)
    require(fingerprint(checked_paths) == current_fingerprint, 'A verified input or output changed during the checks')
    qualification = None
    if support_audit.exists():
        audit = json.loads(support_audit.read_text())
        require(audit['model'] == MODEL and audit['staging_binding']['sha256'] == sha(out / 'READY.json'),
                'Gaussian support qualification belongs to another input generation')
        qualification = {'path': str(support_audit), 'sha256': sha(support_audit),
                         'saved_support_label': audit['saved_support_label'],
                         'applies_to_this_level': geometry['family'] == 'gaussian',
                         'qualification': 'The inherited continuous 2*pi*sigma^2 normalization approximates discrete finite-kernel unit-peak support; see the measured exact-factor and threshold sensitivity audit.'}
    receipt = dict(schema=SCHEMA, complete=True, model=MODEL, level=str(level), binding=binding,
                   verified_at_unix=time.time(), seconds=time.time() - started,
                   verification_code_sha256=sha(__file__),
                   resume_fingerprint=current_fingerprint,
                   resume_policy='Reuse only after a previous full hash/numerical check when every bound file retains size, mtime, ctime, device and inode and the verification code hash is unchanged; --force repeats all checks.',
                   inputs={'PRIMARY.json': sha(primary_path), 'PACKAGE.json': sha(package_path),
                           'READY.json': sha(out / 'READY.json')},
                   checks={'tree_complete_valid': True, 'every_saved_cut_independently_replayed': cut_checks,
                           'axes': 2112, 'cells': n, 'all_field_values_finite': True,
                           'all_package_hashes_and_input_bindings': True, 'exact_binary_and_support_decoding': True,
                           'north_up_lossless_rasters': images, 'direct_native_group_means': direct,
                           'direct_mean_tolerance': {'rtol': 2e-6, 'atol': 1e-7},
                           'direct_support_tolerance': {'rtol': 1e-10, 'atol': 1e-9}},
                   diagnostics_at_verification=diagnostic_status,
                   gaussian_support_qualification=qualification,
                   meaning='Numerical primary and serialized map delivery verified; no natural-type or human-perception claim.')
    savej(level / 'DELIVERY_VERIFIED.json', receipt)
    print(json.dumps({'stage': 'delivery-verified', 'level': str(level), 'cells': n, 'cuts': cut_checks,
                      'diagnostics': diagnostic_status['status'], 'seconds': receipt['seconds']}), flush=True)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('levels', nargs='*', type=Path)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--scope', help='Restrict automatic discovery, for example national or city-zurich')
    parser.add_argument('--force', action='store_true', help='Repeat complete hashing and numerical checks even if unchanged')
    args = parser.parse_args()
    levels = args.levels or sorted(path.parent for path in (args.out / 'regions').glob(f'{args.scope or "*"}/*/PRIMARY.json'))
    completed = 0
    for level in levels:
        completed += verify(level, args.out, args.force) is not None
    print(json.dumps({'stage': 'delivery-verification-finished', 'levels_verified': completed}), flush=True)


if __name__ == '__main__':
    main()
