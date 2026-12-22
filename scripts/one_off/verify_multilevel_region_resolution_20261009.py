#!/usr/bin/env python3
"""Independent current-model 500 m / 1 km Gaussian comparison verification.

Run through the memory gate with 8 GiB and two CPU cores. This never changes a
producer artifact. Coarsening is checked exhaustively using sorted keys and
reduceat, independently of the producer's sparse matrix. Finished pairs receive
separate verification receipts; --wait follows all ten registered bandwidths.
"""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import time

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

import verify_multilevel_region_delivery_20261009 as V

MODEL = V.MODEL
DEFAULT_OUT = V.DEFAULT_OUT
BANDWIDTHS = (1, 2, 3, 5, 7, 10, 15, 20, 30, 50)
CUTS = (5, 10, 20, 50, 100, 200)
SCHEMA = 'multilevel-gaussian-resolution-verification-v1'
PRODUCER_SCHEMA = 'multilevel-gaussian-resolution-comparison-v1'
PRODUCER = Path(__file__).with_name('compare_multilevel_region_resolution_20261009.py').resolve()
ENGINE = Path(__file__).with_name('multilevel_region_engine_20261009.py').resolve()
RUNNER = Path(__file__).with_name('run_multilevel_regions_20261009.py').resolve()
DEPENDENCIES = [Path(__file__).resolve(), Path(V.__file__).resolve(), PRODUCER, ENGINE, RUNNER]


def read(path):
    return json.loads(Path(path).read_text())


class Hasher:
    def __init__(self):
        self.cache = {}

    def sha(self, path):
        path = str(Path(path).resolve())
        before = V.fingerprint([path])[path]
        old = self.cache.get(path)
        if old and old[0] == before:
            return old[1]
        value = V.sha(path)
        V.require(V.fingerprint([path])[path] == before, f'Changed while hashing: {path}')
        self.cache[path] = (before, value)
        return value

    def records(self, paths):
        return {str(Path(p).resolve()): dict(bytes=Path(p).stat().st_size, sha256=self.sha(p)) for p in paths}


def check_sources(binding, required, hasher):
    V.require(binding.get('schema') == PRODUCER_SCHEMA, 'Unexpected producer binding schema')
    sources = binding.get('sources', {})
    V.require({str(Path(p).resolve()) for p in required} <= set(sources), 'Producer binding omits required inputs')
    for name, expected in sources.items():
        path = Path(name)
        V.require(path.stat().st_size == expected['bytes'] and hasher.sha(path) == expected['sha256'],
                  f'Producer bound source changed: {path}')


def check_outputs(root, receipt, required, hasher):
    V.require(receipt.get('complete') is True and set(receipt.get('outputs', {})) == set(required),
              f'Incomplete or unexpected producer output manifest: {root}')
    for name, expected in receipt['outputs'].items():
        path = root / name
        V.require(path.resolve().is_relative_to(root.resolve()), 'Output manifest escapes its root')
        V.require(path.stat().st_size == expected['bytes'] and hasher.sha(path) == expected['sha256'],
                  f'Producer output differs from manifest: {path}')


def reuse(path, paths, force=False):
    if not force and path.exists():
        previous = read(path)
        if (previous.get('schema') == SCHEMA and previous.get('complete') is True
                and previous.get('model') == MODEL
                and previous.get('resume_fingerprint') == V.fingerprint(paths)):
            return previous
    return None


def groups(path):
    with np.load(path, allow_pickle=False) as z:
        return {name: z[name] for name in ['cell_ids', 'source_codes', 'block_ids', 'count', 'source_names']}


def ordered_coarse_groups(fine, geometry):
    """Independent key construction/order; no producer unique/inverse or CSR."""
    height, width = int(geometry['H']), int(geometry['W'])
    V.require(height % 2 == 0 and width % 2 == 0, 'Coarse extent must tile exactly')
    cells = fine['cell_ids'].astype(np.int64)
    V.require(np.all((cells >= 0) & (cells < height * width)), 'Fine cell outside lattice')
    row, column = np.divmod(cells, width)
    mapped = np.ravel_multi_index((row // 2, column // 2), (height // 2, width // 2))
    order = np.lexsort((fine['block_ids'], fine['source_codes'], mapped))
    ordered = np.stack([mapped[order], fine['source_codes'][order], fine['block_ids'][order]], axis=1)
    starts = np.r_[0, 1 + np.flatnonzero(np.any(ordered[1:] != ordered[:-1], axis=1))]
    return mapped, order, starts, ordered[starts]


def exhaustive_sums(original, coarsened, order, starts, axis_chunk=32):
    V.require(original.shape[1] == coarsened.shape[1] == 2112, 'All 2112 coordinates are required')
    max_error = 0.
    for first in range(0, 2112, axis_chunk):
        last = min(first + axis_chunk, 2112)
        values = np.asarray(original[order, first:last], np.float64)
        actual = np.asarray(coarsened[:, first:last], np.float64)
        V.require(np.isfinite(values).all() and np.isfinite(actual).all(), 'Nonfinite grouped coordinate sums')
        expected = np.add.reduceat(values, starts, axis=0)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-10,
                                   err_msg=f'Coarsening differs in axes {first}:{last}')
        max_error = max(max_error, float(np.max(np.abs(actual - expected))))
    return max_error


def check_input(out, hasher=None, force=False):
    hasher = hasher or Hasher()
    native, coarse = out / 'scopes/national', out / 'resolution_comparison/input_1km'
    root_ready, ready = read(out / 'READY.json'), read(coarse / 'READY.json')
    gf, gc = read(native / 'geometry.json'), read(coarse / 'geometry.json')
    V.require(root_ready['model'] == gf['model'] == gc['model'] == ready['binding']['model'] == MODEL,
              'Resolution inputs have wrong fixed model identity')
    V.require(gf['cell_m'] == 500 and gc['cell_m'] == 1000 and gf['axis_count'] == gc['axis_count'] == 2112,
              'Wrong lattice or coordinate dimension')
    V.require((gc['H'] * 2, gc['W'] * 2, gc['x0'], gc['y0']) == (gf['H'], gf['W'], gf['x0'], gf['y0']),
              'Coarse geometry does not preserve exact extent/alignment')
    V.require(gf['block_m'] == gc['block_m'] == 5000 and gf['crs'] == gc['crs'] == 'EPSG:2056',
              'Global block size or coordinate reference changed')
    native_paths = [native / name for name in ['geometry.json', 'groups.npz', 'sums.npy']]
    coarse_paths = [coarse / name for name in ['geometry.json', 'groups.npz', 'sums.npy']]
    paths = [out / 'READY.json', coarse / 'READY.json', *native_paths, *coarse_paths, *DEPENDENCIES]
    receipt_path = coarse / 'COARSENING_VERIFIED.json'
    previous = reuse(receipt_path, paths, force)
    if previous is not None:
        return previous
    before = V.fingerprint(paths)
    staged = {item['path']: item for item in root_ready['files']}
    for path in native_paths:
        expected = staged[str(path.relative_to(out))]
        V.require(hasher.sha(path) == expected['sha256'] and path.stat().st_size == expected['bytes'],
                  f'Original input no longer matches staged receipt: {path}')
    check_sources(ready['binding'], [out / 'READY.json', *native_paths, PRODUCER], hasher)
    V.require(ready['binding']['factor'] == 2, 'Wrong coarsening factor')
    check_outputs(coarse, ready, ['geometry.json', 'groups.npz', 'sums.npy'], hasher)
    fine, dest = groups(native / 'groups.npz'), groups(coarse / 'groups.npz')
    mapped, order, starts, keys = ordered_coarse_groups(fine, gf)
    np.testing.assert_array_equal(np.stack([dest[name] for name in ['cell_ids', 'source_codes', 'block_ids']], axis=1), keys)
    np.testing.assert_array_equal(dest['source_names'], fine['source_names'])
    V.require(np.isfinite(fine['count']).all() and np.all(fine['count'] > 0)
              and np.array_equal(fine['count'], fine['count'].astype(np.int64)), 'Counts are not positive recorded captures')
    expected_count = np.add.reduceat(fine['count'][order].astype(np.int64), starts)
    np.testing.assert_array_equal(dest['count'], expected_count)
    V.require(int(expected_count.sum()) == gf['capture_count'] == gc['capture_count'], 'Total capture count differs')
    for name in ['source_codes', 'block_ids']:
        fk, fi = np.unique(fine[name], return_inverse=True)
        ck, ci = np.unique(dest[name], return_inverse=True)
        np.testing.assert_array_equal(fk, ck)
        np.testing.assert_array_equal(np.bincount(fi, weights=fine['count']), np.bincount(ci, weights=dest['count']))
    original = np.load(native / 'sums.npy', mmap_mode='r', allow_pickle=False)
    coarsened = np.load(coarse / 'sums.npy', mmap_mode='r', allow_pickle=False)
    V.require(original.shape == (len(fine['count']), 2112) and coarsened.shape == (len(dest['count']), 2112),
              'Wrong grouped-coordinate layout')
    maximum = exhaustive_sums(original, coarsened, order, starts)
    V.require(V.fingerprint(paths) == before, 'A coarsening input/output changed during verification')
    receipt = dict(schema=SCHEMA, complete=True, model=MODEL, kind='exhaustive_coarsening',
                   method='Independent lexicographic sorting and reduceat over every coarse cell/source/global-block group and all2112 original coordinates.',
                   groups=len(dest['count']), axes=2112, captures=int(expected_count.sum()),
                   maximum_absolute_sum_error=maximum, hashes=hasher.records(paths), resume_fingerprint=before,
                   verified_at_unix=time.time())
    V.savej(receipt_path, receipt)
    print(json.dumps(dict(stage='resolution-coarsening-independently-verified', groups=receipt['groups'],
                          coordinates=2112, maximum_absolute_sum_error=maximum)), flush=True)
    return receipt


def gaussian_mass(count, sigma):
    """Explicit finite separable convolution, not the engine Gaussian routine."""
    radius = int(4 * sigma + .5)
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    unnormalized = np.exp(-.5 * (offsets / sigma) ** 2)
    kernel = unnormalized / unnormalized.sum()
    mass = ndimage.convolve1d(count, kernel, axis=0, mode='constant', cval=0.)
    mass = ndimage.convolve1d(mass, kernel, axis=1, mode='constant', cval=0.)
    return mass, mass * (2 * np.pi * sigma ** 2), float(2 * np.pi * sigma ** 2 / unnormalized.sum() ** 2)


def overlap_metrics(a, b, k):
    """Dense K×K contingency is bounded at 200²; never cell×cell distances."""
    table = np.zeros((k, k), np.int64)
    np.add.at(table, (a, b), 1)
    pair = lambda values: np.sum(values * (values - 1) / 2, dtype=np.float64)
    n = len(a)
    common_pairs = n * (n - 1) / 2
    row_pairs, col_pairs, joint_pairs = pair(table.sum(1)), pair(table.sum(0)), pair(table)
    expected = row_pairs * col_pairs / common_pairs if common_pairs else 0.
    denominator = .5 * (row_pairs + col_pairs) - expected
    ari = float((joint_pairs - expected) / denominator) if denominator else 1.
    forward, backward = b != table.argmax(1)[a], a != table.argmax(0)[b]
    return ari, forward, backward


def topology(cells, geometry):
    mask = np.zeros((geometry['H'], geometry['W']), np.uint8)
    mask.ravel()[cells] = 1
    components, number = ndimage.label(mask, structure=np.ones((3, 3), np.uint8))
    sizes = np.bincount(components.ravel())[1:]
    V.require(number == geometry['components_before'], 'Coarse connected-component count differs')
    np.testing.assert_array_equal(sizes, geometry['component_sizes'])
    bridges = geometry['bridges']
    V.require(len(bridges) == number - 1, 'Wrong number of explicit coarse support bridges')
    if number > 1:
        main = int(np.argmax(sizes)) + 1
        flat = components.ravel()
        largest = np.flatnonzero(flat == main)
        coordinates = lambda c: np.column_stack(np.divmod(c, geometry['W'])) * geometry['cell_m']
        search = cKDTree(coordinates(largest))
        checked = set()
        for bridge in bridges:
            a, b = bridge['from_cell'], bridge['to_cell']
            component = int(flat[a])
            V.require(component > 0 and component != main and flat[b] == main and component not in checked,
                      'Invalid or duplicate explicit coarse bridge')
            candidates = np.flatnonzero(flat == component)
            distances, _ = search.query(coordinates(candidates), workers=1)
            distance = float(np.linalg.norm(coordinates(np.array([a])) - coordinates(np.array([b]))))
            np.testing.assert_allclose(distance, distances.min(), rtol=1e-12, atol=1e-9)
            np.testing.assert_allclose(distance, bridge['distance_m'], rtol=1e-12, atol=1e-9)
            checked.add(component)
    return dict(components=number, bridges=len(bridges))


def check_fine(out, fine, h, hasher):
    primary, verification, geometry = read(fine / 'PRIMARY.json'), read(fine / 'DELIVERY_VERIFIED.json'), read(fine / 'geometry.json')
    job = dict(scope='national', family='gaussian', level=h)
    V.require(primary['model'] == verification['model'] == geometry['model'] == MODEL,
              'Fine input has wrong fixed model identity')
    V.require(primary['job'] == job and verification.get('complete') is True
              and verification['binding'] == primary['binding'], 'Fine primary has no matching independent verification')
    snap = verification.get('resume_fingerprint', {})
    V.require(all(str(fine / name) in snap for name in ['PRIMARY.json', 'primary.npz', 'field.npy', 'geometry.json'])
              and V.fingerprint(snap) == snap, 'Fine independent verification is stale')
    bound = primary['binding']
    V.require(bound.get('model') == MODEL and bound.get('job') == job, 'Fine binding identity differs')
    required = {'READY.json', 'scopes/national/geometry.json', 'scopes/national/groups.npz', RUNNER.name, ENGINE.name}
    V.require(required <= set(bound['inputs']), 'Fine primary binding omits required sources')
    for name, digest in bound['inputs'].items():
        path = out / name if '/' in name or name == 'READY.json' else PRODUCER.parent / name
        V.require(hasher.sha(path) == digest, f'Changed fine primary input: {name}')
    return verification


def check_pair(out, h, hasher=None, force=False):
    hasher = hasher or Hasher()
    dest = out / 'resolution_comparison' / f'gaussian_{h:05d}'
    fine, source = out / 'regions/national' / f'gaussian_{h:05d}', out / 'resolution_comparison/input_1km'
    if not (dest / 'COMPARISON.json').exists():
        return None
    input_verification = check_input(out, hasher, force=False)
    fine_verification = check_fine(out, fine, h, hasher)
    primary, comparison = read(dest / 'PRIMARY.json'), read(dest / 'COMPARISON.json')
    gf, gc = read(fine / 'geometry.json'), read(dest / 'geometry.json')
    paths = [source / 'COARSENING_VERIFIED.json', source / 'READY.json',
             *map(Path, input_verification['resume_fingerprint']),
             *map(Path, fine_verification['resume_fingerprint']), fine / 'DELIVERY_VERIFIED.json',
             *[dest / name for name in ['PRIMARY.json', 'COMPARISON.json', 'primary.npz', 'geometry.json', 'field.npy', 'comparison_maps.npz']],
             *DEPENDENCIES]
    receipt_path = dest / 'RESOLUTION_VERIFIED.json'
    previous = reuse(receipt_path, paths, force)
    if previous is not None:
        return previous
    started = time.time()
    before = V.fingerprint(paths)
    V.require(primary['binding']['model'] == comparison['model'] == gf['model'] == gc['model'] == MODEL,
              'Coarse/output comparison has wrong model')
    V.require(primary['binding']['bandwidth_km'] == comparison['bandwidth_km'] == h, 'Wrong comparison bandwidth')
    for g, spacing in [(gf, 500), (gc, 1000)]:
        p = g['parameters']
        V.require(g['family'] == 'gaussian' and g['level'] == h and g['cell_m'] == spacing
                  and p['bandwidth_m'] == h * 1000 and p['sigma_cells'] == h * 1000 / spacing
                  and p['truncate'] == 4 and p['min_support'] == 1 and not p['fixed_cells']
                  and p['score_metric'] == 'original unwhitened coordinates', 'Incomparable Gaussian field definitions')
    V.require((gc['H'] * 2, gc['W'] * 2, gc['x0'], gc['y0']) == (gf['H'], gf['W'], gf['x0'], gf['y0']), 'Lattice geometry differs')
    check_sources(primary['binding'], [source / 'READY.json', fine / 'PRIMARY.json', fine / 'geometry.json', fine / 'primary.npz', ENGINE, PRODUCER], hasher)
    check_sources(comparison['binding'], [fine / 'primary.npz', dest / 'primary.npz', fine / 'geometry.json', dest / 'geometry.json', PRODUCER], hasher)
    check_outputs(dest, primary, ['primary.npz', 'field.npy', 'geometry.json'], hasher)
    check_outputs(dest, comparison, ['comparison_maps.npz'], hasher)
    with np.load(dest / 'primary.npz', allow_pickle=False) as z:
        coarse = {name: z[name] for name in ['cells', 'children', 'distances', 'K', 'labels', 'support', 'denominator', 'radius', 'observed']}
    with np.load(fine / 'primary.npz', allow_pickle=False) as z:
        fine_values = {name: z[name] for name in ['cells', 'K', 'labels']}
    cells, labels = coarse['cells'], coarse['labels']
    np.testing.assert_array_equal(coarse['K'], CUTS)
    V.require(labels.shape == (len(CUTS), len(cells)), 'Incomplete coarse cut labels')
    V.check_tree(coarse['children'], coarse['distances'], len(cells))
    V.check_cuts(coarse['children'], len(cells), coarse['K'], labels)
    native = groups(out / 'scopes/national/groups.npz')
    mapped, _, _, _ = ordered_coarse_groups(native, gf)
    counts = np.zeros(gc['H'] * gc['W'], np.float64)
    np.add.at(counts, mapped, native['count'])
    denominator, support, factor = gaussian_mass(counts.reshape(gc['H'], gc['W']), h)
    np.testing.assert_array_equal(cells, np.flatnonzero((support >= 1) & (denominator > 0)))
    np.testing.assert_allclose(coarse['support'], support.ravel()[cells], rtol=1e-12, atol=1e-10)
    np.testing.assert_allclose(coarse['denominator'], denominator.ravel()[cells], rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(coarse['observed'], counts[cells] > 0)
    np.testing.assert_array_equal(coarse['radius'], np.full(len(cells), -1))
    connectivity = topology(cells, gc)
    field = np.load(dest / 'field.npy', mmap_mode='r', allow_pickle=False)
    V.require(field.shape == (len(cells), 2112), 'Coarse field does not retain all2112 raw coordinates')
    for start in range(0, len(cells), 2048):
        V.require(np.isfinite(field[start:start + 2048]).all(), 'Nonfinite coarse field')
    sums = np.load(out / 'scopes/national/sums.npy', mmap_mode='r', allow_pickle=False)
    probes = []
    for position in np.unique([0, len(cells) // 2, len(cells) - 1]):
        expected, mass, observed, used = V.direct_field(dict(cell_ids=mapped, count=native['count']), sums,
                                                       gc, int(cells[position]), -1, axis_chunk=32)
        actual = np.asarray(field[position], np.float64)
        np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=1e-7)
        np.testing.assert_allclose(coarse['support'][position], mass, rtol=1e-10, atol=1e-9)
        V.require(bool(coarse['observed'][position]) == observed, 'Direct native observation differs')
        probes.append(dict(position=int(position), cell=int(cells[position]), original_groups=used,
                           axes=2112, maximum_absolute_error=float(np.max(np.abs(actual - expected)))))
    metrics, area = check_comparison_arrays(fine_values, coarse, gf, gc, comparison, dest / 'comparison_maps.npz')
    V.require(V.fingerprint(paths) == before, 'A paired comparison input/output changed during verification')
    result = dict(schema=SCHEMA, complete=True, model=MODEL, bandwidth_km=h,
                  checks=dict(exhaustive_grouped_input=True, full_tree_and_all_saved_cuts=True,
                              independent_full_support_mask=True, explicit_bridge_checks=connectivity,
                              original_group_field_probes=probes, independent_comparison_metrics=metrics,
                              independent_support_areas=area),
                  coarse_approximate_peak_normalization_factor=factor,
                  hashes=hasher.records(paths), resume_fingerprint=before,
                  seconds=time.time() - started, verified_at_unix=time.time(),
                  qualifications=['The hierarchy is independently replayed, not re-optimized merge by merge.',
                                  'Only three field rows per bandwidth are directly reconstructed; every grouped input coordinate and the full support mask are checked.',
                                  'Both grids use the inherited approximate peak normalization, not exact finite-kernel unit-peak support.',
                                  'Agreement uses common supported area; fine-only and coarse-only support is reported separately, not counted as matching.',
                                  'Maximum-intersection ties select the first label, so tied disagreement-map placement depends on label numbering.',
                                  'Lattice sensitivity does not certify boundary accuracy, landscape meaning or bootstrap/source robustness.'])
    V.savej(receipt_path, result)
    print(json.dumps(dict(stage='resolution-pair-independently-verified', bandwidth_km=h, seconds=result['seconds'])), flush=True)
    return result


def check_comparison_arrays(fine, coarse, gf, gc, report, path):
    V.require(report['map_geometry'] == {key: gf[key] for key in ['H', 'W', 'cell_m', 'x0', 'y0']},
              'Comparison map geometry differs from the fine grid')
    fine_mask = np.zeros((gf['H'], gf['W']), bool)
    fine_mask.ravel()[fine['cells']] = True
    coarse_rows = np.full((gc['H'], gc['W']), -1, np.int64)
    coarse_rows.ravel()[coarse['cells']] = np.arange(len(coarse['cells']))
    expanded = np.repeat(np.repeat(coarse_rows, 2, axis=0), 2, axis=1)
    common = fine_mask & (expanded >= 0)
    selected = np.flatnonzero(common)
    fine_rows = np.full(gf['H'] * gf['W'], -1, np.int64)
    fine_rows[fine['cells']] = np.arange(len(fine['cells']))
    area = dict(fine_cells=len(fine['cells']), coarse_cells=len(coarse['cells']),
                common_area_km2=float(common.sum()) / 4,
                fine_only_area_km2=float((fine_mask & (expanded < 0)).sum()) / 4,
                coarse_only_area_km2=float((~fine_mask & (expanded >= 0)).sum()) / 4,
                common_fraction_of_fine_support=float(common.sum() / fine_mask.sum()),
                common_fraction_of_coarse_support=float(common.sum() / (expanded >= 0).sum()))
    V.require(set(report['support']) == set(area), 'Unexpected support comparison definition')
    for key, expected in area.items():
        np.testing.assert_allclose(report['support'][key], expected, rtol=1e-12, atol=1e-12)
    metrics = []
    with np.load(path, allow_pickle=False) as packed:
        np.testing.assert_array_equal(packed['cells'], selected)
        np.testing.assert_array_equal(packed['corresponding_coarse_cells'], coarse['cells'][expanded.ravel()[selected]])
        np.testing.assert_array_equal(packed['K'], CUTS)
        for name in ['labels_500m', 'labels_1km_comparison_only', 'disagreement_fine_to_coarse', 'disagreement_coarse_to_fine']:
            V.require(packed[name].shape == (len(CUTS), len(selected)), f'Wrong packed comparison shape: {name}')
        V.require([row['K'] for row in report['cuts']] == list(CUTS), 'Incomplete comparison cuts')
        for index, k in enumerate(CUTS):
            fi = np.flatnonzero(fine['K'] == k)
            V.require(len(fi) == 1, 'Fine comparison cut missing or duplicated')
            a = fine['labels'][fi[0], fine_rows[selected]]
            b = coarse['labels'][index, expanded.ravel()[selected]]
            ari, forward, backward = overlap_metrics(a, b, k)
            np.testing.assert_array_equal(packed['labels_500m'][index], a)
            np.testing.assert_array_equal(packed['labels_1km_comparison_only'][index], b)
            np.testing.assert_array_equal(packed['disagreement_fine_to_coarse'][index], forward)
            np.testing.assert_array_equal(packed['disagreement_coarse_to_fine'][index], backward)
            expected = dict(K=k, common_fine_cells=len(a), adjusted_rand=ari,
                            disagreement_fine_to_best_coarse=float(forward.mean()),
                            disagreement_coarse_to_best_fine=float(backward.mean()))
            for key, value in expected.items():
                np.testing.assert_allclose(report['cuts'][index][key], value, rtol=1e-12, atol=1e-12)
            metrics.append(expected)
    return metrics, area


@threadpool_limits.wrap(limits=2)
def run(out=DEFAULT_OUT, wait=False, force=False):
    out = Path(out).resolve()
    root = out / 'resolution_comparison'
    root.mkdir(parents=True, exist_ok=True)
    hasher = Hasher()
    while True:
        completed, pending = [], []
        for h in BANDWIDTHS:
            result = check_pair(out, h, hasher, force) if (root / f'gaussian_{h:05d}/COMPARISON.json').exists() else None
            if result is None:
                pending.append(h)
            else:
                completed.append(dict(bandwidth_km=h, verification=str(root / f'gaussian_{h:05d}/RESOLUTION_VERIFIED.json')))
        state = dict(schema=SCHEMA, complete=not pending, model=MODEL, verified=completed, pending_bandwidths=pending,
                     updated_unix=time.time(), status='complete' if not pending else 'waiting_for_paired_comparisons')
        V.savej(root / 'RESOLUTION_VERIFICATION_WATCH.json', state)
        if not pending:
            paths = [Path(row['verification']) for row in completed]
            for path in list(paths):
                receipt = read(path)
                V.require(V.fingerprint(receipt['resume_fingerprint']) == receipt['resume_fingerprint'],
                          'A pair verification became stale during the final pass')
                paths.extend(map(Path, receipt['resume_fingerprint']))
            state.update(hashes=hasher.records(paths), resume_fingerprint=V.fingerprint(paths),
                         qualification='All ten numerical lattice comparisons verified within each per-bandwidth receipt\'s stated limits; separate from stability diagnostics and landscape interpretation.')
            V.savej(root / 'RESOLUTION_COMPARISON_VERIFIED.json', state)
            return state
        if not wait:
            return state
        time.sleep(60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--wait', action='store_true')
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    root = args.out / 'resolution_comparison'
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.resolution_verification.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(args.out, args.wait, args.force)
        except BaseException as error:
            V.savej(root / 'RESOLUTION_VERIFICATION_WATCH.json', dict(schema=SCHEMA, complete=False, model=MODEL,
                    status='failed', failed_unix=time.time(), error=f'{type(error).__name__}: {error}'))
            raise


if __name__ == '__main__':
    main()
