"""Publish the existing exact distant-resemblance scores as inspectable numbers.

This is a display package, not a new inference or recurrence calculation. The
500 m estimates are attached to the already verified capture-coordinate rows
through their original 50 m cell IDs, never through rounded coordinates.
"""
from pathlib import Path
import argparse
import ast
import gzip
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata

SOURCE = Path('/media/jubooz/DISK_4/multilevel_maps_500m_20261009')
MODEL = '9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'
ROWS, AXES, CAPTURES, NATIVE_ROWS = 112698, 2112, 9570939, 1345937
BASE = '/atlas/homogeneity_field/'
SOURCE_SCHEMA = Path(__file__).resolve().parents[1]/'graph_pipeline/explanatory_axes/multilevel/schema.py'
PALETTE = [[85, 64, 95], [125, 108, 148], [167, 180, 198], [214, 217, 170], [234, 207, 104]]
COLUMNS = ['e', 'n', 'captures', 'verified_acquisition_captures'] + [f'source_{i}' for i in range(8)]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(8 << 20):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def source_codes():
    """Read the authoritative literal without importing scientific run code."""
    for node in ast.parse(SOURCE_SCHEMA.read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'SOURCES' for t in node.targets):
            names = ast.literal_eval(node.value)
            break
    else:
        raise ValueError('The scientific source-code legend was not found')
    assert names == ['google', 'mapillary_pano', 'mapillary_pano_ch', 'apple',
                     'commons', 'flickr', 'mapillary_sequence', 'mapillary_expansion']
    labels = ['Google', 'Mapillary panoramas', 'Mapillary Swiss panoramas', 'Apple',
              'Wikimedia Commons', 'Flickr', 'Mapillary sequences', 'Mapillary expansion']
    return [{'code': i, 'name': name, 'label': labels[i], 'column': f'source_{i}'}
            for i, name in enumerate(names)]


def national_homogeneity(distance):
    """Same equal-area national midrank as homogeneity_display.py, in percent."""
    distance = np.asarray(distance)
    assert distance.shape == (ROWS, 4, 3) and np.isfinite(distance).all()
    result = np.empty(distance.shape, dtype='<f4')
    maximum_error = 0.0
    for r in range(4):
        for k in range(3):
            value = 100 * (1 - (rankdata(distance[:, r, k], method='average') - 1)/(len(distance) - 1))
            result[:, r, k] = value
            maximum_error = max(maximum_error, float(np.abs(result[:, r, k].astype('f8') - value).max()))
    return result, maximum_error


def native_to_analysis(cells, ids, counts, native):
    """Map exact integer support IDs, then conserve every original capture."""
    assert native['spacing_m'] == 50 and native['width'] == 7200
    assert native['bounds'] == [2480000, 1070000, 2840000, 1310000]
    e, n = cells[:, 0].astype('i8'), cells[:, 1].astype('i8')
    assert np.all(e % 500 == 250) and np.all(n % 500 == 250)
    keys = (e // 500) * 10000 + n // 500
    order = np.argsort(keys)
    ordered = keys[order]
    assert np.all(np.diff(ordered) > 0), 'Duplicate analysis areas'
    # IDs are formed from the ORIGINAL float64 coordinates. Re-flooring the
    # rounded browser centroids/points changes assignments near boundaries.
    e_index = (native['bounds'][0] // 50 + ids.astype('i8') % native['width']) // 10
    n_index = (native['bounds'][1] // 50 + ids.astype('i8') // native['width']) // 10
    native_keys = e_index * 10000 + n_index
    positions = np.searchsorted(ordered, native_keys)
    assert np.all(positions < len(ordered)) and np.array_equal(ordered[positions], native_keys)
    mapping = order[positions].astype('<u4')
    accumulated = np.zeros(len(cells), dtype='i8')
    np.add.at(accumulated, mapping, counts.astype('i8'))
    assert np.array_equal(accumulated, cells[:, 2].astype('i8')), '50 m and 500 m capture support differ'
    assert int(accumulated.sum()) == CAPTURES
    return mapping


def write_gzip(target, filename, raw):
    """Deterministic content, atomic replacement, and exact decoded read-back."""
    path = target/filename
    encoded = gzip.compress(raw, compresslevel=6, mtime=0)
    assert len(encoded) < 25 * 1024 * 1024
    expected = hashlib.sha256(encoded).hexdigest()
    if not path.exists() or sha(path) != expected:
        temporary = path.with_name(path.name + '.tmp')
        temporary.write_bytes(encoded)
        temporary.replace(path)
    assert sha(path) == expected and gzip.decompress(path.read_bytes()) == raw
    return {'file': filename, 'bytes': len(encoded), 'sha256': expected,
            'raw_bytes': len(raw), 'raw_sha256': hashlib.sha256(raw).hexdigest()}


def package_homogeneity_field(stage, source=SOURCE):
    """Write three small binaries and their manifest; reuse public coordinates.

    Requires the independently verified axis-field package already in ``stage``.
    This function writes only ``stage/atlas/homogeneity_field``. Scientific input
    files, previous display assets and all other public packages stay untouched.
    """
    stage, source = Path(stage), Path(source)
    identity = read_json(source/'identity.json')
    scientific_proof = read_json(source/'VERIFIED.json')
    recurrence_proof = read_json(source/'RECURRENCE_EXACT.json')
    assert identity['model'] == scientific_proof['model'] == MODEL
    assert identity['axes'] == AXES and identity['grid_m'] == 500
    assert identity['weight'] == 'equal recorded capture'
    assert scientific_proof['capture_conservation'] and scientific_proof['source_counts_conserved']
    assert recurrence_proof['cells'] == ROWS and recurrence_proof['axes'] == AXES
    assert recurrence_proof['brute_force_check']['mismatches'] == 0
    assert all(not np.any(v) for v in recurrence_proof['unresolved'].values())

    native_path = stage/'atlas/axis_field/AXIS_FIELD.json'
    native_hash = sha(native_path)
    native = read_json(native_path)
    native_proof_path = stage/'atlas/axis_field/VERIFIED.json'
    native_proof = read_json(native_proof_path)
    assert native['complete'] and native_proof['complete']
    assert native['model'] == native_proof['model'] == MODEL
    assert native_proof['manifest_sha256'] == native_hash
    assert native['cells'] == NATIVE_ROWS and native['captures'] == CAPTURES and native['axis_count'] == AXES
    indices = native['point_indices']
    assert indices['complete'] and indices['cells'] == NATIVE_ROWS and indices['captures'] == CAPTURES
    assert indices['model'] == MODEL
    assert all(indices['verification'][key] for key in (
        'all_source_xy_hashes', 'every_source_xy_byte_reproduced',
        'every_mapping_decoded_and_compared', 'all_cell_capture_counts_equal'))
    points_path = stage/'atlas/region_explorer/points/POINTS.json'
    points_hash = sha(points_path)
    assert points_hash == indices['source_xy_receipt_sha256']
    points = read_json(points_path)
    assert points['model'] == MODEL and points['captures'] == CAPTURES
    parts = {part['file']: part for part in points['parts']}
    assert len(parts) == len(indices['parts']) == 149
    assert sum(part['points'] for part in points['parts']) == CAPTURES
    for part in indices['parts']:
        original = parts[part['source_xy_file']]
        assert original['sha256'] == part['source_xy_sha256'] and original['points'] == part['points']

    geometry = native['geometry']
    geometry_path = native_path.parent/geometry['file']
    assert sha(geometry_path) == geometry['sha256']
    geometry_raw = gzip.decompress(geometry_path.read_bytes())
    assert len(geometry_raw) == geometry['raw_bytes'] == NATIVE_ROWS * 16
    for i, name in enumerate(('cell_ids', 'capture_counts', 'mean_e', 'mean_n')):
        assert geometry['layout'][name] == {'offset': i * NATIVE_ROWS * 4,
            'dtype': '<u4' if i < 2 else '<f4', 'length': NATIVE_ROWS}
    ids = np.frombuffer(geometry_raw, dtype='<u4', count=NATIVE_ROWS)
    counts = np.frombuffer(geometry_raw, dtype='<u4', count=NATIVE_ROWS, offset=NATIVE_ROWS * 4)
    assert hashlib.sha256(ids.tobytes()).hexdigest() == indices['cell_order_sha256']
    assert np.all(np.diff(ids.astype('i8')) > 0) and np.all(ids < native['width'] * native['height'])
    assert np.all(counts > 0) and int(counts.sum()) == CAPTURES

    frame = pd.read_parquet(source/'cells.parquet', columns=COLUMNS)
    assert len(frame) == ROWS
    values = frame.to_numpy(dtype='f8')
    cells = values.astype('<f4')
    assert np.array_equal(cells.astype('f8'), values), 'Coordinates or support counts lose precision'
    assert np.isfinite(values).all() and np.all(values[:, 2:] >= 0)
    assert np.all(values[:, 2] > 0) and np.all(values[:, 3] <= values[:, 2])
    assert np.array_equal(values[:, 4:].sum(axis=1), values[:, 2])
    assert int(values[:, 2].sum()) == CAPTURES
    mapping = native_to_analysis(values, ids, counts, native)

    with np.load(source/'recurrence_exact.npz') as data:
        radii = data['radii'].copy()
        ranks = data['neighbor_ranks'].copy()
        distance = data['distance'].copy()
        analogue = data['analogue'].copy()
        cross_distance = data['cross_dominant_source_distance'].copy()
    assert radii.tolist() == [20000, 50000, 100000, 150000] and ranks.tolist() == [1, 5, 20]
    assert distance.dtype == cross_distance.dtype == np.dtype('float32')
    assert distance.shape == analogue.shape == cross_distance.shape == (ROWS, 4, 3)
    assert np.isfinite(distance).all() and np.isfinite(cross_distance).all()
    assert np.all(distance >= 0) and np.all(cross_distance >= 0)
    assert np.issubdtype(analogue.dtype, np.integer) and np.all((analogue >= 0) & (analogue < ROWS))
    assert np.all(np.diff(distance, axis=2) >= 0) and np.all(np.diff(cross_distance, axis=2) >= 0)
    separation_squared = ((values[analogue, 0] - values[:, None, None, 0]) ** 2
                         + (values[analogue, 1] - values[:, None, None, 1]) ** 2)
    assert np.all(separation_squared >= radii[None, :, None] ** 2)
    homogeneity, rank_rounding = national_homogeneity(distance)
    assert np.all((homogeneity >= 0) & (homogeneity <= 100))

    target = stage/'atlas/homogeneity_field'
    target.mkdir(parents=True, exist_ok=True)
    cells_record = write_gzip(target, 'cells.bin.gz', cells.tobytes())
    cells_record.update(dtype='<f4', shape=[ROWS, len(COLUMNS)], columns=COLUMNS)
    metric_arrays = [('distance', distance.astype('<f4', copy=False)),
                     ('analogue', analogue.astype('<u4')),
                     ('cross_distance', cross_distance.astype('<f4', copy=False)),
                     ('homogeneity', homogeneity)]
    metric_raw = bytearray(); layout = {}
    for name, array in metric_arrays:
        layout[name] = {'offset': len(metric_raw), 'dtype': array.dtype.str, 'shape': [ROWS, 4, 3]}
        metric_raw.extend(array.tobytes())
    metrics_record = write_gzip(target, 'metrics.bin.gz', bytes(metric_raw))
    metrics_record['layout'] = layout
    mapping_record = write_gzip(target, 'native50m_to_500m.bin.gz', mapping.tobytes())
    mapping_record.update(dtype='<u4', length=NATIVE_ROWS)
    source_files = {}
    for name in ('cells.parquet', 'recurrence_exact.npz', 'identity.json', 'VERIFIED.json', 'RECURRENCE_EXACT.json'):
        path = source/name
        source_files[name] = {'path': str(path), 'sha256': sha(path), 'bytes': path.stat().st_size}
    manifest = {
        'schema': 'homogeneity-field-v1', 'complete': True, 'model': MODEL,
        'rows': ROWS, 'axes': AXES, 'captures': CAPTURES, 'crs': 'EPSG:2056',
        'analysis_spacing_m': 500, 'radii_m': radii.tolist(), 'neighbor_ranks': ranks.tolist(),
        'cells': cells_record, 'metrics': metrics_record, 'native50m_to_500m': mapping_record,
        'source_codes': source_codes(), 'palette_stops_rgb': PALETTE,
        'axis_field': {'url': '/atlas/axis_field/AXIS_FIELD.json', 'sha256': native_hash,
            'geometry_sha256': geometry['sha256'], 'point_indices_sha256': native['point_indices_source_sha256'],
            'verification_sha256': sha(native_proof_path), 'cell_order_sha256': indices['cell_order_sha256']},
        'points': {'url': '/atlas/region_explorer/points/POINTS.json', 'sha256': points_hash,
                   'base': '/atlas/region_explorer/', 'parts': len(parts)},
        'units': {'e': 'metres east, EPSG:2056', 'n': 'metres north, EPSG:2056',
            'distance': 'Euclidean distance in the full 2112-dimensional unwhitened observed profile',
            'cross_distance': 'same profile-distance units', 'homogeneity': 'national percentile, 0–100',
            'analogue': 'zero-based row of cells.bin.gz, not an image or native 50 m row',
            'counts': 'recorded captures'},
        'explanations': {
            'homogeneity': 'How closely this area resembles distant photographed areas, ranked against all 112,698 occupied national 500 m areas. Higher means closer distant resemblance.',
            'formula': '100 × (1 − (average rank of distant-match distance − 1)/(112698 − 1)); ties receive their average rank.',
            'uniqueness': '100 minus homogeneity: relative visual distinctiveness in this photographed corpus.',
            'reference': 'The national reference and equal-area percentile weights stay fixed when the map is moved or zoomed.',
            'rank': 'The 1st, 5th or 20th closest eligible area in profile distance. This is an ordered match, not the mean of several matches.',
            'radius': 'Eligible matches have their 500 m area centres at least the selected distance away.',
            'cross_distance': 'A sensitivity comparison requiring a different dominant capture source in the matched area; this does not establish capture independence or balance sources.',
            'cross_analogue': 'The source release stores cross-source distances but no cross-source match identities.',
            'profile': 'Each area is represented by an equal-recorded-capture mean of its full 2,112-dimensional observed profile.',
            'display': 'The existing 500 m estimate is shown at its photographed capture positions through verified original-coordinate membership. This is not a new point-level or 50 m inference.',
            'coordinates': 'e and n are the centres of the underlying 500 m areas. Display positions reuse the existing capture coordinates or 50 m capture centroids.',
            'acquisition_support': 'Captures satisfying the existing acquisition-support eligibility rule; not a count of independent areas.',
            'limits': 'Present-day resemblance within the photographed corpus, not change through time, a percentage of identical places, or validated human-perceived sameness. Capture mix and uneven sampling can affect it.'},
        'source_files': source_files,
        'source_legend': {'path': str(SOURCE_SCHEMA), 'sha256': sha(SOURCE_SCHEMA)},
        'packager_sha256': sha(__file__),
        'checks': {'all_native_support_ids_mapped': True, 'all_500m_capture_counts_equal': True,
            'all_source_counts_sum_to_captures': True, 'float32_coordinates_and_counts_exact': True,
            'all_saved_analogue_rows_valid_and_beyond_radius': True, 'all_distances_finite_and_rank_ordered': True,
            'national_midrank_formula_matches_existing_display': True,
            'homogeneity_float32_max_absolute_error_percentage_points': rank_rounding,
            'all_binary_decoded_bytes_equal': True, 'all_public_assets_below_25MiB': True,
            'scope': 'Packaging, identity, support mapping and rank checks; no new full-distance search or scientific refit.'}}
    raw = json.dumps(manifest, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()
    manifest_path = target/'HOMOGENEITY_FIELD.json'
    if not manifest_path.exists() or manifest_path.read_bytes() != raw:
        temp = target/'HOMOGENEITY_FIELD.json.tmp'; temp.write_bytes(raw); temp.replace(manifest_path)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', type=Path)
    args = parser.parse_args()
    result = package_homogeneity_field(args.stage)
    print(json.dumps({'rows': result['rows'], 'captures': result['captures'],
        'payload_bytes': sum(result[name]['bytes'] for name in ('cells', 'metrics', 'native50m_to_500m')),
        'checks': result['checks']}, indent=2))
