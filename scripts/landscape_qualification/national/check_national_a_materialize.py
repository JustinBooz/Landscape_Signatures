"""Independent numerical check for the national Package A materialization.

This checker deliberately does not import the production reducer or draw code.
It reads a fixed, protected-safe real fixture and the accepted score bank, then
uses direct NumPy float64 arithmetic. It writes only under the review directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import pyarrow.parquet as pq

try:
    from .package_a_contexts import PackageAContexts, STATUS
except ImportError:
    from package_a_contexts import PackageAContexts, STATUS


NATIONAL = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/'
                'national_network_conditioning_20261230/package_a_national_20261231')
OLD_A = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/'
             'national_network_conditioning_20261230/package_a_20261231')
SCORES_MANIFEST = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007/release/scores.json')
RADII = (100., 250., 500., 1000.)
SEED = 20261231
AXES = 2112
DRAW_COUNT = 128


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def file_identity(path: Path) -> dict:
    stat = path.stat()
    return dict(device=stat.st_dev, inode=stat.st_ino, bytes=stat.st_size)


def direct_weights(groups: np.ndarray) -> np.ndarray:
    if len(groups) == 0:
        return np.empty(0, np.float64)
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    w = 1.0 / (len(counts) * counts[inverse])
    return w / np.sum(w, dtype=np.float64)


def direct_moments(scores: np.ndarray, groups: np.ndarray) -> dict:
    """Direct double-precision group-equal mean, trace variance, and ESS."""
    x = np.asarray(scores, np.float64)
    if x.ndim != 2 or x.shape[1] != AXES or not np.isfinite(x).all():
        raise ValueError('Fixture score matrix is not finite 2112-axis data')
    w = direct_weights(groups)
    if len(w) != len(x):
        raise ValueError('Group/score rows differ')
    mean = np.sum(x * w[:, None], axis=0, dtype=np.float64)
    residual = x - mean
    trace = float(np.sum(w * np.sum(residual * residual, axis=1, dtype=np.float64),
                         dtype=np.float64))
    ess = float(1.0 / np.sum(w * w, dtype=np.float64))
    return dict(mean=mean, trace_variance=trace, ess=ess, weights=w)


def analytic_sanity() -> None:
    x = np.zeros((8, AXES), np.float32)
    x[2:, 0] = 2.0
    got = direct_moments(x, np.array([11, 11, 22, 22, 22, 22, 22, 22], np.int64))
    if not np.isclose(got['mean'][0], 1.0) or np.any(got['mean'][1:] != 0.0) or \
            not np.isclose(got['trace_variance'], 1.0) or not np.isclose(got['ess'], 6.0):
        raise AssertionError('Analytic unequal-group weighted-moment fixture failed')


def direct_draw(ids: np.ndarray, groups: np.ndarray, anchor_id: int,
                radius: int = 500) -> tuple[np.ndarray, np.ndarray]:
    """Reproduce the registered A seed/weight law independently."""
    ids = np.asarray(ids, np.int64)
    weights = direct_weights(groups)
    if len(ids) < 8 or len(np.unique(groups)) < 2:
        return np.full(DRAW_COUNT, -1, np.int64), np.zeros(DRAW_COUNT, np.float64)
    token = f'package_a/1/{SEED}/{int(anchor_id)}/{int(radius)}/group_equal'.encode()
    seed = int.from_bytes(hashlib.sha256(token).digest()[:8], 'little')
    rng = np.random.default_rng(seed)
    out_id = np.full(DRAW_COUNT, -1, np.int64)
    out_weight = np.zeros(DRAW_COUNT, np.float64)
    if len(ids) <= DRAW_COUNT:
        order = rng.permutation(len(ids))
        out_id[:len(ids)] = ids[order]
        out_weight[:len(ids)] = weights[order]
    else:
        out_id[:] = rng.choice(ids, size=DRAW_COUNT, replace=True, p=weights)
        out_weight[:] = 1.0 / DRAW_COUNT
    return out_id, out_weight


def direct_source_rows(ids: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    """Eight explicitly permitted original rows; no general source-bank scan."""
    ids = np.asarray(ids, np.int64)
    allowed = np.asarray(allowed, np.int64)
    pos = np.searchsorted(allowed, ids)
    valid = pos < len(allowed)
    valid[valid] = allowed[pos[valid]] == ids[valid]
    if not valid.all() or len(ids) != 8:
        raise PermissionError('Source parity requires eight allowed IDs exactly')
    manifest = json.loads(SCORES_MANIFEST.read_text())
    if manifest['axes'] != AXES or manifest['model'] != \
            '9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475':
        raise ValueError('Original source model/axes differ')
    result = np.empty((len(ids), AXES), np.float32)
    for bucket in np.unique(ids % 256):
        path = Path(manifest['capture_shards'][int(bucket)])
        with np.load(path, allow_pickle=False) as z:
            source_ids = np.asarray(z['capture_id'])
            mean_path = Path(str(z['mean_path'].tolist()))
        if source_ids.dtype != np.int64 or not np.all(np.diff(source_ids) > 0):
            raise ValueError('Original source ID schema differs')
        if mean_path != path.with_suffix('.mean.npy'):
            raise ValueError('Original source mean path differs')
        source_mean = np.load(mean_path, mmap_mode='r', allow_pickle=False)
        if source_mean.dtype != np.float32 or source_mean.shape != (len(source_ids), AXES):
            raise ValueError('Original source mean precision/shape differs')
        target = np.flatnonzero(ids % 256 == bucket)
        where = np.searchsorted(source_ids, ids[target])
        if np.any(where >= len(source_ids)) or not np.array_equal(source_ids[where], ids[target]):
            raise KeyError('Selected source ID is absent')
        result[target] = source_mean[where]
    return result


def assert_protected_gate(c: PackageAContexts, ids: np.ndarray) -> np.ndarray:
    row = np.searchsorted(c.ids, ids)
    if np.any(row >= len(c.ids)) or not np.array_equal(c.ids[row], ids):
        raise ValueError('Checker IDs outside national catalog')
    safe = (c.catalog['score_access'][row] & c.catalog['complete_four_supported'][row] &
            (c.attachments['public']['status'][row] == STATUS['matched']) &
            ~c.identity_has_protected_test[row] & ~c.group_has_protected_test[row])
    if not np.all(safe) or np.any(c.catalog['capture_track'][row] == 3):
        raise PermissionError('Protected or ineligible fixture ID')
    return row


def process_io() -> dict[str, int]:
    result = {}
    for line in Path('/proc/self/io').read_text().splitlines():
        key, value = line.split(': ', 1)
        result[key] = int(value)
    return result


def check_synthetic_status(national: Path, binding_path: Path) -> dict:
    """Exercise the production CLI on tiny disposable metadata, never payloads."""
    producer = Path(__file__).with_name('national_a_materialize.py')
    command = [sys.executable, str(producer), 'status', '--root', str(national.parent)]
    with tempfile.TemporaryDirectory(prefix='national_a_status_', dir=national / 'review') as temp:
        root = Path(temp)
        shutil.copy2(binding_path, root / 'binding.json')
        def run() -> subprocess.CompletedProcess:
            return subprocess.run(command + ['--output', str(root)],
                                  capture_output=True, text=True, timeout=30)
        clean = run()
        if clean.returncode != 0:
            raise AssertionError('Production status rejected unchanged binding: ' + clean.stderr[-500:])
        progress = json.loads(clean.stdout)
        if progress['rows_completed'] != 0 or progress['target_rows'] != 1_298_354:
            raise AssertionError('Empty synthetic root was not reported incomplete')
        original = json.loads((root / 'binding.json').read_text())
        changed = dict(original, protocol_freeze_sha256='0' * 64)
        (root / 'binding.json').write_text(json.dumps(changed))
        if run().returncode == 0:
            raise AssertionError('Modified protocol binding was accepted')
        (root / 'binding.json').write_text(json.dumps(original))
        chunks = root / 'chunks'
        chunks.mkdir()
        (chunks / 'chunk_000000.npz').write_bytes(b'partial')
        partial = run()
        if partial.returncode != 0:
            raise AssertionError('Production status could not report partial progress: ' + partial.stderr[-500:])
        progress = json.loads(partial.stdout)
        if progress['rows_completed'] != 0 or progress['complete'] is not False:
            raise AssertionError('Uncommitted partial chunk was mistaken for completion')
        marker = dict(binding_sha256=sha(root / 'binding.json'), index=0,
                      start=0, stop=512, rows=512, metadata_sha256='0' * 64,
                      mean_sha256={'100': '0' * 64}, metadata_identity={'bytes': 7})
        (chunks / 'chunk_000000.json').write_text(json.dumps(marker))
        if run().returncode == 0:
            raise AssertionError('Truncated completed chunk was accepted')
    return dict(clean_binding=True, changed_binding_rejected=True,
                partial_progress_detected=True, truncated_chunk_rejected=True)


def independent_route_metadata(c: PackageAContexts, anchor_id: int) -> dict:
    """Use accepted graph search, independently assemble and gate donor rows."""
    row = c.capture_row(anchor_id)
    source = c.attachments['public'][row]
    if source['status'] != STATUS['matched']:
        raise ValueError('Qualification anchor is not publicly attached')
    search = c.graph.neighbors(int(source['edge_index']), float(source['measure_m']),
                               1000., mode='public')
    ptr, edge_rows = c.edge_ptr['public'], c.edge_rows['public']
    pieces = [edge_rows[ptr[e]:ptr[e + 1]] for e in search['edge_index'] if ptr[e + 1] > ptr[e]]
    donor_rows = np.concatenate(pieces) if pieces else np.empty(0, np.int32)
    gate = (c.donor_eligible[donor_rows] &
            (c.catalog['capture_track'][donor_rows] == 0) &
            c.catalog['complete_four_supported'][donor_rows] &
            (c.identity_representative[donor_rows] != c.identity_representative[row]))
    donor_rows = donor_rows[gate]
    if len(donor_rows):
        _, first = np.unique(c.identity_representative[donor_rows], return_index=True)
        donor_rows = donor_rows[np.sort(first)]
    attach = c.attachments['public'][donor_rows]
    edges = attach['edge_index']
    measures = attach['measure_m']
    pos = np.searchsorted(search['edge_index'], edges)
    valid = pos < len(search['edge_index'])
    valid[valid] &= search['edge_index'][pos[valid]] == edges[valid]
    to_u = np.full(len(edges), np.inf, np.float64)
    to_v = np.full(len(edges), np.inf, np.float64)
    to_u[valid] = search['to_u_m'][pos[valid]]
    to_v[valid] = search['to_v_m'][pos[valid]]
    segment = c.graph.edges[edges]
    forward = segment['direction'] != 2
    backward = segment['direction'] != 1
    distance = np.minimum(np.where(forward, to_u + measures, np.inf),
                          np.where(backward, to_v + segment['length_m'] - measures, np.inf))
    delta = measures - float(source['measure_m'])
    direct = (edges == int(source['edge_index'])) & (((delta >= 0) & forward) |
                                                     ((delta <= 0) & backward))
    distance[direct] = np.minimum(distance[direct], np.abs(delta[direct]))
    within = distance <= 1000.
    donor_rows = donor_rows[within]
    distance = distance[within]
    before_counts = [int(np.count_nonzero(distance <= radius)) for radius in RADII]
    same_group = c.catalog['group_id'][donor_rows] == c.catalog['group_id'][row]
    excluded_counts = [int(np.count_nonzero(same_group & (distance <= radius))) for radius in RADII]
    donor_rows = donor_rows[~same_group]
    distance = distance[~same_group]
    return dict(rows=donor_rows, ids=c.ids[donor_rows], distance=distance,
                before_group_counts=before_counts, same_group_excluded_counts=excluded_counts)


def check_real(national: Path, fixture_path: Path, bank_manifest: Path) -> dict:
    national = Path(national)
    materialized = national / 'materialized'
    fixture_path = Path(fixture_path)
    bank_manifest = Path(bank_manifest)
    if fixture_path != national / 'code_check/fixture/chunk_000000.npz' or \
            bank_manifest != materialized / 'bank_receipt.json':
        raise ValueError('Checker requires the bound real fixture and bank receipt paths')
    c = PackageAContexts(national.parent, modes=('public',))
    binding_path = materialized / 'binding.json'
    binding = json.loads(binding_path.read_text())
    bank_receipt = json.loads(bank_manifest.read_text())
    freeze_path = national / 'protocol_freeze.json'
    expected_binding = dict(
        model='9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475',
        axes=AXES, radii_m=list(RADII), anchor_count=1_298_354,
        catalog_binding=c.binding, protocol_freeze_sha256=sha(freeze_path),
        source_code_sha256=sha(Path(__file__).with_name('national_a_materialize.py')),
        source_scores_sha256=sha(SCORES_MANIFEST))
    for key, value in expected_binding.items():
        if binding.get(key) != value:
            raise ValueError(f'Materialization binding {key} differs')
    if bank_receipt.get('status') != 'complete' or \
            bank_receipt.get('binding_sha256') != sha(binding_path) or \
            bank_receipt.get('axes') != AXES or bank_receipt.get('dtype') != 'float32' or \
            bank_receipt.get('protected_test_reads') != 0:
        raise ValueError('Bank receipt is incomplete or protected/precision binding differs')
    local_mask = (c.catalog['score_access'] & c.catalog['complete_four_supported'] &
                  ~c.identity_has_protected_test & ~c.group_has_protected_test)
    anchor_mask = local_mask & (c.attachments['public']['status'] == STATUS['matched'])
    expected_bank_ids = c.ids[local_mask]
    expected_anchor_rows = np.flatnonzero(anchor_mask).astype(np.int32)
    expected_anchor_ids = c.ids[expected_anchor_rows]
    bank_ids = np.load(materialized / 'bank_ids.npy', mmap_mode='r', allow_pickle=False)
    anchors = np.load(materialized / 'anchors.npy', mmap_mode='r', allow_pickle=False)
    anchor_rows = np.load(materialized / 'anchor_rows.npy', mmap_mode='r', allow_pickle=False)
    if bank_ids.dtype != np.int64 or anchors.dtype != np.int64 or anchor_rows.dtype != np.int32 or \
            not np.array_equal(bank_ids, expected_bank_ids) or \
            not np.array_equal(anchors, expected_anchor_ids) or \
            not np.array_equal(anchor_rows, expected_anchor_rows):
        raise ValueError('Bank/anchor roster differs from independent protected-safe metadata gate')
    if bank_receipt.get('rows') != len(bank_ids) or binding.get('bank_rows') != len(bank_ids):
        raise ValueError('Bank roster count differs')
    bank = np.load(materialized / 'bank.npy', mmap_mode='r', allow_pickle=False)
    if bank.dtype != np.float32 or bank.shape != (len(bank_ids), AXES) or \
            bank_manifest.stat().st_size == 0:
        raise ValueError('Bank float32 schema/size differs')
    if bank_receipt.get('bank_identity') != file_identity(materialized / 'bank.npy'):
        raise ValueError('Bank physical file identity differs')
    if np.any(c.catalog['capture_track'][expected_anchor_rows] == 3):
        raise PermissionError('Protected test anchor entered roster')
    # Cached original-source rows were fetched once under an explicit eight-ID
    # allowed roster. Verify their receipt before comparing bank bits.
    review = national / 'review'
    parity_ids = np.load(review / 'source_parity_ids.npy', allow_pickle=False)
    parity_receipt = json.loads((review / 'source_parity_receipt.json').read_text())
    parity_path = review / 'source_parity_expected.npy'
    if parity_receipt.get('ids') != parity_ids.tolist() or parity_receipt.get('sha256') != sha(parity_path):
        raise ValueError('Cached original-source parity receipt differs')
    assert_protected_gate(c, parity_ids)
    parity_expected = np.load(parity_path, allow_pickle=False)
    pos = np.searchsorted(bank_ids, parity_ids)
    if np.any(pos >= len(bank_ids)) or not np.array_equal(bank_ids[pos], parity_ids) or \
            parity_expected.dtype != np.float32 or parity_expected.shape != (8, AXES) or \
            not np.array_equal(bank[pos], parity_expected):
        raise AssertionError('Eight fixed bank rows are not byte-identical to original float32 source')
    protected = int(c.ids[np.flatnonzero(c.catalog['capture_track'] == 3)[0]])
    try:
        assert_protected_gate(c, np.asarray([protected], np.int64))
    except PermissionError:
        protected_rejected = True
    else:
        raise AssertionError('Protected track-3 score gate did not reject fixture ID')
    fixture_ids = np.load(review / 'qualification_anchor_ids.npy', allow_pickle=False)
    assert_protected_gate(c, fixture_ids)
    marker = json.loads(fixture_path.with_suffix('.json').read_text())
    if marker.get('binding_sha256') != sha(binding_path) or \
            marker.get('anchor_ids_sha256') != hashlib.sha256(fixture_ids.tobytes()).hexdigest() or \
            marker.get('metadata_bytes') != fixture_path.stat().st_size or \
            marker.get('metadata_identity') != file_identity(fixture_path) or \
            marker.get('metadata_sha256') != sha(fixture_path) or \
            marker.get('rows') != 8 or marker.get('fixture') is not True:
        raise ValueError('Real fixture receipt binding/size differs')
    with np.load(fixture_path, allow_pickle=False) as z:
        f = {key: np.asarray(z[key]) for key in z.files}
    required = ('capture_id', 'mean', 'trace_variance', 'donor_count', 'group_count',
                'ess', 'supported', 'source_counts', 'season_counts', 'year_min',
                'year_max', 'year_distinct', 'year_unknown_count',
                'source_weight_mass', 'season_weight_mass', 'same_group_removed',
                'draw_500_id', 'draw_500_weight', 'draw_500_count',
                'draw_500_unique', 'draw_500_exact')
    if any(key not in f for key in required) or \
            not np.array_equal(f['capture_id'], fixture_ids) or \
            f['mean'].dtype != np.float64 or f['mean'].shape != (8, 4, AXES):
        raise ValueError('Real fixture fields, IDs, mean precision/shape differ')
    if any(marker.get('mean_sha256', {}).get(str(int(radius))) !=
           hashlib.sha256(f['mean'][:, j].tobytes()).hexdigest()
           for j, radius in enumerate(RADII)):
        raise ValueError('Fixture mean payload hash differs from completed marker')
    old_draws_path = OLD_A / 'preparation/draws.npz'
    with np.load(old_draws_path, allow_pickle=False) as z:
        old = {key: np.asarray(z[key]) for key in ('anchor_id', 'group_equal_id', 'group_equal_weight')}
    old_bank_ids = np.load(OLD_A / 'preparation/bank_ids.npy', mmap_mode='r', allow_pickle=False)
    old_bank = np.load(OLD_A / 'preparation/bank.npy', mmap_mode='r', allow_pickle=False)
    if old_bank.dtype != np.float32 or old_bank.shape != (len(old_bank_ids), AXES):
        raise ValueError('Retained original A source-precision bank schema differs')
    routes = [independent_route_metadata(c, int(anchor_id)) for anchor_id in fixture_ids]
    all_fixture_donors = np.unique(np.concatenate([route['ids'] for route in routes]))
    if len(all_fixture_donors) * AXES * 4 > 200_000_000:
        raise ValueError('Fixture donor payload exceeds 200 MB logical source-read budget')
    max_mean_error = 0.0
    max_trace_error = 0.0
    max_ess_error = 0.0
    unique_fixture_donors = set()
    old_overlap_checked = 0
    support_matrix = []
    for i, (anchor_id, route) in enumerate(zip(fixture_ids, routes)):
        if len(route['ids']) and (np.any(c.catalog['capture_track'][route['rows']] != 0) or
                                  np.any(~c.donor_eligible[route['rows']]) or
                                  np.any(~c.catalog['complete_four_supported'][route['rows']])):
            raise PermissionError('Fixture route contains non-fit/incomplete donor')
        if np.any(route['ids'] == anchor_id) or \
                np.any(c.catalog['group_id'][route['rows']] == c.catalog['group_id'][c.capture_row(int(anchor_id))]):
            raise AssertionError('Self or same-group donor survived')
        unique_fixture_donors.update(map(int, route['ids']))
        support_row = []
        for j, radius in enumerate(RADII):
            use = route['distance'] <= radius
            di = route['ids'][use]
            dr = route['rows'][use]
            groups = c.catalog['group_id'][dr]
            source = c.catalog['source_code'][dr]
            season = c.catalog['season'][dr]
            year = c.catalog['year'][dr]
            groups_n = len(np.unique(groups))
            supported = len(di) >= 8 and groups_n >= 2
            support_row.append(bool(supported))
            if int(f['donor_count'][i, j]) != len(di) or int(f['group_count'][i, j]) != groups_n or \
                    bool(f['supported'][i, j]) != supported or \
                    int(f['same_group_removed'][i, j]) != route['same_group_excluded_counts'][j]:
                raise AssertionError(f'Donor/support/group gate differs for {anchor_id} at {radius} m')
            source_counts = np.bincount(source.astype(np.int64), minlength=4)
            season_counts = np.bincount(season.astype(np.int64), minlength=5)
            if source_counts.shape != (4,) or season_counts.shape != (5,) or \
                    not np.array_equal(f['source_counts'][i, j], source_counts) or \
                    not np.array_equal(f['season_counts'][i, j], season_counts) or \
                    int(np.sum(f['source_counts'][i, j])) != len(di) or \
                    int(np.sum(f['season_counts'][i, j])) != len(di):
                raise AssertionError('Source/season composition or unknown-season accounting differs')
            known_year = year[year >= 0]
            expected_min = int(np.min(known_year)) if len(known_year) else -1
            expected_max = int(np.max(known_year)) if len(known_year) else -1
            expected_distinct = len(np.unique(known_year))
            if int(f['year_unknown_count'][i, j]) != int(np.sum(year < 0)) or \
                    int(f['year_min'][i, j]) != expected_min or \
                    int(f['year_max'][i, j]) != expected_max or \
                    int(f['year_distinct'][i, j]) != expected_distinct:
                raise AssertionError('Known/unknown acquisition-year summary differs')
            if not supported:
                if np.isfinite(f['mean'][i, j]).any() or \
                        np.isfinite(f['trace_variance'][i, j]) or np.isfinite(f['ess'][i, j]) or \
                        np.isfinite(f['source_weight_mass'][i, j]).any() or \
                        np.isfinite(f['season_weight_mass'][i, j]).any():
                    raise AssertionError('Unsupported radius has fabricated numerical fields')
                continue
            positions = np.searchsorted(bank_ids, di)
            if np.any(positions >= len(bank_ids)) or not np.array_equal(bank_ids[positions], di):
                raise AssertionError('Allowed donor missing from bank')
            x = np.asarray(bank[positions], np.float32)
            direct = direct_moments(x, groups)
            mean_error = float(np.max(np.abs(f['mean'][i, j] - direct['mean'])))
            trace_error = abs(float(f['trace_variance'][i, j]) - direct['trace_variance'])
            ess_error = abs(float(f['ess'][i, j]) - direct['ess'])
            max_mean_error = max(max_mean_error, mean_error)
            max_trace_error = max(max_trace_error, trace_error)
            max_ess_error = max(max_ess_error, ess_error)
            np.testing.assert_allclose(f['mean'][i, j], direct['mean'], rtol=2e-10, atol=2e-10)
            np.testing.assert_allclose(f['trace_variance'][i, j], direct['trace_variance'], rtol=2e-10, atol=2e-10)
            np.testing.assert_allclose(f['ess'][i, j], direct['ess'], rtol=2e-12, atol=2e-12)
            source_mass = np.bincount(source.astype(np.int64), weights=direct['weights'], minlength=4)
            season_mass = np.bincount(season.astype(np.int64), weights=direct['weights'], minlength=5)
            np.testing.assert_allclose(f['source_weight_mass'][i, j], source_mass, rtol=2e-12, atol=2e-12)
            np.testing.assert_allclose(f['season_weight_mass'][i, j], season_mass, rtol=2e-12, atol=2e-12)
            if not np.isclose(np.sum(f['source_weight_mass'][i, j]), 1.) or \
                    not np.isclose(np.sum(f['season_weight_mass'][i, j]), 1.):
                raise AssertionError('Weighted metadata mass does not sum to one')
        support_matrix.append(support_row)
        use500 = route['distance'] <= 500.
        di500 = route['ids'][use500]
        groups500 = c.catalog['group_id'][route['rows'][use500]]
        drawn, drawn_weight = direct_draw(di500, groups500, int(anchor_id))
        if not np.array_equal(f['draw_500_id'][i], drawn) or \
                not np.array_equal(f['draw_500_weight'][i], drawn_weight) or \
                int(f['draw_500_count'][i]) != int(np.count_nonzero(drawn >= 0)) or \
                int(f['draw_500_unique'][i]) != len(np.unique(drawn[drawn >= 0])) or \
                bool(f['draw_500_exact'][i]) != bool(len(di500) <= 128 and support_row[2]):
            raise AssertionError(f'Registered 500 m draw differs for {anchor_id}')
        old_pos = np.flatnonzero(old['anchor_id'] == anchor_id)
        if len(old_pos):
            old_pos = int(old_pos[0])
            if not np.array_equal(f['draw_500_id'][i], old['group_equal_id'][old_pos, 2]) or \
                    not np.array_equal(f['draw_500_weight'][i], old['group_equal_weight'][old_pos, 2]):
                raise AssertionError(f'Original A overlap draw differs for {anchor_id}')
            # All four frozen overlap examples have <=128 donors at 500 m.
            # Compare original bank vectors and exact group-equal means.
            old_positions = np.searchsorted(old_bank_ids, di500)
            if np.any(old_positions >= len(old_bank_ids)) or \
                    not np.array_equal(old_bank_ids[old_positions], di500) or \
                    not np.array_equal(old_bank[old_positions], bank[np.searchsorted(bank_ids, di500)]):
                raise AssertionError(f'Original A small-context source vectors differ for {anchor_id}')
            old_direct = direct_moments(np.asarray(old_bank[old_positions]), groups500)
            np.testing.assert_allclose(f['mean'][i, 2], old_direct['mean'], rtol=2e-10, atol=2e-10)
            old_overlap_checked += 1
    if old_overlap_checked != 4 or len(unique_fixture_donors) > 20_000 or \
            len(unique_fixture_donors) * AXES * 4 > 200_000_000:
        raise AssertionError('Original A overlap or fixture source-read budget differs')
    synthetic = check_synthetic_status(national, binding_path)
    return dict(fixture_ids=fixture_ids.tolist(), fixture_rows=8,
                support_matrix=support_matrix, unique_fixture_donors=len(unique_fixture_donors),
                logical_fixture_bank_payload_bytes=len(unique_fixture_donors) * AXES * 4,
                source_parity_rows=8, source_parity_receipt=str(review / 'source_parity_receipt.json'),
                source_parity_bit_exact=True, protected_test_gate_rejected=protected_rejected,
                original_a_overlap_500m_exact_draws_and_means=old_overlap_checked,
                max_mean_abs_error=max_mean_error, max_trace_abs_error=max_trace_error,
                max_ess_abs_error=max_ess_error, synthetic_status_checks=synthetic,
                bank_binding_sha256=sha(binding_path), fixture_sha256=sha(fixture_path))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=NATIONAL)
    parser.add_argument('--fixture', type=Path)
    parser.add_argument('--bank-manifest', type=Path)
    args = parser.parse_args()
    analytic_sanity()
    if args.fixture is None or args.bank_manifest is None:
        raise SystemExit('Supply --fixture and --bank-manifest')
    result_path = args.root / 'review/independent_materialization_check.json'
    started = time.monotonic()
    io_before = process_io()
    try:
        result = check_real(args.root, args.fixture, args.bank_manifest)
        result.update(schema='national_a_independent_materialization_check/1', status='PASS',
                      elapsed_seconds=time.monotonic() - started,
                      peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      process_io_delta={key: process_io()[key] - value
                                        for key, value in io_before.items()})
        result_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + '\n')
        print(json.dumps(dict(status='PASS', receipt=str(result_path)), sort_keys=True))
    except Exception as exc:
        result_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.write_text(json.dumps(dict(schema='national_a_independent_materialization_check/1',
                                               status='FAIL', error=repr(exc)), indent=2) + '\n')
        raise


if __name__ == '__main__':
    main()
