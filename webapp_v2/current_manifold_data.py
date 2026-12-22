"""Bind the 3D Manifold to the current profiles, metric and capture geometry.

The display sketch is an existing measured 128-coordinate approximation. Capture
geometry is reused byte-for-byte; heights require the completed national
conditional-entropy package. The preceding distribution metric is retained as a
comparison record. This consumer fits no scientific instrument.
"""
from pathlib import Path
import gzip
import hashlib
import json

import numpy as np

MODEL = '9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'
METRIC = 'distribution-kernel-separated-destinations-v1'
CURRENT_METRIC = 'swiss-conditional-geographic-entropy-v1'
SOURCE = Path('/media/jubooz/DISK_4/multilevel_maps_500m_20261009')
NATIONAL_SOURCE = Path('/media/jubooz/DISK_4/plonk_localizability_national_20261013')
BASE = '/atlas/current_manifold/'
ROWS, DIMENSIONS, AXES = 112698, 128, 2112
CAPTURES, CAPTURE_SHARDS = 9570939, 256
# Only the click card is shortened. No model coordinates are dropped from
# homogeneity or scientific axes; all directions remain linked in the Atlas.
EXAMPLE_DIRECTIONS = 6


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(8 << 20):
            result.update(block)
    return result.hexdigest()


def write_blob(target, name, raw):
    encoded = gzip.compress(raw, compresslevel=5, mtime=0)
    assert len(encoded) <= 25*1024**2
    path = target/name
    digest = hashlib.sha256(encoded).hexdigest()
    if not path.exists() or sha(path) != digest:
        temporary = path.with_name(path.name+'.tmp')
        temporary.write_bytes(encoded)
        temporary.replace(path)
    assert gzip.decompress(path.read_bytes()) == raw
    return {'url': BASE+name, 'sha256': digest, 'bytes': len(encoded),
            'raw_bytes': len(raw), 'raw_sha256': hashlib.sha256(raw).hexdigest()}


def public_record(record, prefix):
    return dict(record, url=prefix+record['file'])


def require_complete_national(source=NATIONAL_SOURCE, *, expected_captures=CAPTURES,
                              expected_shards=CAPTURE_SHARDS):
    """Fast completion gate before a site build can modify its staging tree.

    Verify the complete inventory and every required independent-reference
    receipt. The score packager subsequently checks all Parquet content hashes
    and scientific columns. A row-complete but reference-incomplete interrupted
    run must not pass this gate.
    """
    source = Path(source)
    receipt_path, plan_path = source/'NATIONAL.json', source/'PLAN.json'
    if not receipt_path.is_file() or not plan_path.is_file():
        raise ValueError(f'National conditional-geography scoring is not complete: missing NATIONAL.json/PLAN.json in {source}')
    receipt = json.loads(receipt_path.read_text())
    plan = json.loads(plan_path.read_text())
    if (receipt.get('complete') is not True or receipt.get('schema') != 'conditional-geography-national-v1'
            or receipt.get('model') != MODEL or receipt.get('axes') != AXES
            or receipt.get('captures') != expected_captures or receipt.get('expected_captures') != expected_captures):
        raise ValueError('National conditional-geography receipt is incomplete or belongs to another frozen population')
    identity = sha(plan_path)
    if receipt.get('identity_hash') != identity:
        raise ValueError('National conditional-geography receipt and scoring plan identities differ')
    files = receipt.get('files', [])
    names = [entry['file'] for entry in files]
    if not files or len(names) != len(set(names)) or sum(entry['rows'] for entry in files) != expected_captures:
        raise ValueError('National conditional-geography score inventory is missing, duplicated or incomplete')
    for entry in files:
        path = (source/entry['file']).resolve()
        if (not path.is_relative_to(source.resolve()) or not path.is_file()
                or entry['rows'] < 1 or len(entry.get('sha256', '')) != 64):
            raise ValueError('Invalid or unavailable national score part: '+entry['file'])
    status = receipt.get('status_counts', {})
    validation = receipt.get('validation', {})
    finite = receipt.get('scored_captures')
    in_domain = expected_captures-status.get('truth_outside_swiss_domain', 0)
    precision_met = status.get('ok', 0)
    if (any(type(count) is not int or count < 0 for count in status.values())
            or sum(status.values()) != expected_captures
            or type(finite) is not int or not precision_met <= finite <= in_domain
            or receipt.get('in_domain_captures') != in_domain
            or validation.get('status_counts') != status
            or validation.get('finite_in_domain_estimates') != finite
            or receipt.get('precision_target_met_captures') != precision_met
            or validation.get('precision_target_met_captures') != precision_met):
        raise ValueError('National scoring status counts do not reproduce the full population')
    per_shard = plan.get('reference_settings', {}).get('rows_per_shard', 0)
    if not isinstance(per_shard, int) or per_shard < 1:
        raise ValueError('National scoring requires an independent numerical reference panel')
    expected_references = expected_shards*per_shard
    if validation.get('numerical_reference_rows') != expected_references:
        raise ValueError('National scoring has not completed every independent numerical reference')
    reference_ids = set()
    for shard in range(expected_shards):
        path = source/'references'/f'{shard:03d}.json'
        if not path.is_file():
            raise ValueError(f'National numerical reference shard {shard} is missing')
        reference = json.loads(path.read_text())
        if reference.get('identity_hash') != identity or len(reference.get('rows', [])) != per_shard:
            raise ValueError(f'National numerical reference shard {shard} is incomplete or stale')
        for row in reference['rows']:
            capture = row.get('capture_id')
            if type(capture) is not int or capture in reference_ids:
                raise ValueError(f'National numerical reference shard {shard} has a missing or repeated capture ID')
            reference_ids.add(capture)
    return dict(source=str(source), receipt_sha256=sha(receipt_path), identity_hash=identity,
                captures=expected_captures, scored_captures=finite,
                precision_target_met_captures=precision_met,
                numerical_reference_rows=expected_references)


def require_current_localizability(stage):
    """Refuse a missing new metric before writing any fallback 3D manifest."""
    path = Path(stage)/'atlas/plonk_field/PLONK_FIELD.json'
    if not path.is_file():
        raise ValueError('Package complete national conditional-geography scores before the current Manifold; no earlier metric fallback is allowed')
    field = json.loads(path.read_text())
    if (field.get('schema') != 'plonk-capture-field-v1' or field.get('complete') is not True
            or field.get('model') != MODEL or field.get('axes') != AXES
            or field.get('metric_id') != CURRENT_METRIC or field.get('captures') != CAPTURES
            or field.get('manifold_summary', {}).get('rows') != ROWS):
        raise ValueError('Current Manifold needs a complete, matching per-capture conditional-entropy package')
    return field


def package_current_manifold(stage):
    stage = Path(stage)
    conditional = require_current_localizability(stage)
    homogeneity_path = stage/'atlas/homogeneity_field/HOMOGENEITY_FIELD.json'
    h = json.loads(homogeneity_path.read_text())
    assert h['schema'] == 'homogeneity-field-v2' and h['metric_id'] == METRIC
    assert h['complete'] and h['model'] == MODEL and h['rows'] == ROWS
    assert h['axes'] == AXES and h['analysis_spacing_m'] == 500
    assert h['radii_m'] == [20000, 50000, 100000, 150000] and h['neighbor_ranks'] == [1, 5, 20]
    assert isinstance(h['destination_separation_m'], (int, float)) and h['destination_separation_m'] > 0
    identity = json.loads((SOURCE/'identity.json').read_text())
    assert identity['model'] == MODEL and identity['axes'] == AXES
    native_path = stage/'atlas/axis_field/AXIS_FIELD.json'
    native = json.loads(native_path.read_text())
    assert native['model'] == MODEL and native['complete'] and native['cells'] == h['native50m_to_500m']['length']
    assert native['geometry']['sha256'] == h['axis_field']['geometry_sha256']
    assert native['point_indices_source_sha256'] == h['axis_field']['point_indices_sha256']
    assert native['captures'] == h['captures']
    assert conditional['captures'] == h['captures']
    points_path = stage/'atlas/region_explorer/points/POINTS.json'
    assert sha(points_path) == h['points']['sha256'] == native['point_indices']['source_xy_receipt_sha256']
    points = json.loads(points_path.read_text())
    sidecars = {p['source_xy_file']: p for p in native['point_indices']['parts']}
    parts = []
    for part in points['parts']:
        index = sidecars[part['file']]
        assert index['source_xy_sha256'] == part['sha256'] and index['points'] == part['points']
        parts.append({**part, 'url': '/atlas/region_explorer/'+part['file'],
                      'index': public_record(index, '/atlas/axis_field/point_indices/')})
    assert sum(p['points'] for p in parts) == h['captures']
    target = stage/'atlas/current_manifold'
    target.mkdir(parents=True, exist_ok=True)
    sketch = np.load(SOURCE/'display_sketch.npy', mmap_mode='r')
    assert sketch.shape == (ROWS, DIMENSIONS) and sketch.dtype == np.float32
    sketch_parts = []
    for start in range(0, ROWS, 24576):
        stop = min(ROWS, start+24576)
        block = np.asarray(sketch[start:stop], dtype='<f4')
        assert np.isfinite(block).all()
        record = write_blob(target, f'sketch_{start:06d}.bin.gz', block.tobytes())
        sketch_parts.append({**record, 'start': start, 'rows': stop-start, 'dimensions': DIMENSIONS})
    # Six photographic interpretation links, selected by the current full
    # observed coordinates' deviations from the equal-area national mean.
    # The six entries are a card length, not a dimension-count decision.
    observed = np.load(SOURCE/'observed.npy', mmap_mode='r')
    assert observed.shape == (ROWS, AXES)
    mean = np.asarray(observed.mean(axis=0, dtype=np.float64), np.float32)
    top_index = np.empty((ROWS, EXAMPLE_DIRECTIONS), '<u2')
    top_value = np.empty((ROWS, EXAMPLE_DIRECTIONS), '<f4')
    for start in range(0, ROWS, 1024):
        block = np.asarray(observed[start:start+1024], np.float32)-mean
        assert np.isfinite(block).all()
        chosen = np.argpartition(-np.abs(block), EXAMPLE_DIRECTIONS-1, axis=1)[:, :EXAMPLE_DIRECTIONS]
        for j in range(len(block)):
            order = np.lexsort((chosen[j], -np.abs(block[j, chosen[j]])))
            ids = chosen[j, order]
            top_index[start+j] = ids
            top_value[start+j] = block[j, ids]
    top = write_blob(target, 'direction_examples.bin.gz', top_index.tobytes()+top_value.tobytes())
    top.update(count=EXAMPLE_DIRECTIONS, index_offset=0, value_offset=top_index.nbytes,
               index_dtype='<u2', value_dtype='<f4', index_base=0,
               meaning='Six largest absolute deviations from the current equal-area national mean, '
                       'in the full 2112 observed coordinates. A click-card display limit, not a '
                       'choice of explanatory dimensionality or an area-specific variance ranking.')
    fidelity = json.loads((SOURCE/'display_fidelity.json').read_text())
    manifest = {'schema': 'current-manifold-v1', 'complete': True, 'model': MODEL,
        'metric_id': METRIC, 'rows': ROWS, 'dimensions': DIMENSIONS, 'axes': AXES,
        'captures': h['captures'], 'analysis_spacing_m': 500, 'crs': 'EPSG:2056',
        'homogeneity_manifest': {'url': '/atlas/homogeneity_field/HOMOGENEITY_FIELD.json',
                                 'sha256': sha(homogeneity_path)},
        'areas': public_record(h['cells'], '/atlas/homogeneity_field/'),
        'metrics': public_record(h['metrics'], '/atlas/homogeneity_field/'),
        'native50m_to_500m': public_record(h['native50m_to_500m'], '/atlas/homogeneity_field/'),
        'native_geometry': public_record(native['geometry'], '/atlas/axis_field/'),
        'native_rows': native['cells'], 'points': parts,
        'radii_m': h['radii_m'], 'neighbor_ranks': h['neighbor_ranks'],
        'destination_separation_m': h['destination_separation_m'],
        'source_codes': h['source_codes'], 'sketch': sketch_parts, 'direction_examples': top,
        'national_colour_radius99': float(np.quantile(np.max(np.abs(sketch[:, :3]), axis=1), .99)),
        'display_fidelity': fidelity,
        'display': 'All current occupied 500 m areas. Colours describe their existing 128-coordinate '
                   'display sketch; heights use the current distribution-based metric from the '
                   'Atlas. Every capture position inherits its exact saved area score. Neither '
                   'dots nor display coordinates imply individual-photo homogeneity.',
        'unsupported': 'Nonfinite metric values have no displayed height and no substituted match.',
        'profile_hashes': {'identity': sha(SOURCE/'identity.json'),
                           'sketch': sha(SOURCE/'display_sketch.npy'),
                           'observed': sha(SOURCE/'observed.npy')},
        'packager_sha256': sha(__file__)}
    path = target/'MANIFOLD.json'
    comparison_path = target/'MANIFOLD_distribution_comparison.json'
    if not comparison_path.exists():
        # Retain the actual previous manifest on the first migration. On a
        # clean build the comparison is reconstructed from preserved inputs.
        previous = json.loads(path.read_text()) if path.exists() else None
        comparison = previous if previous and previous.get('metric_id') == METRIC else manifest
        comparison_path.write_text(json.dumps(comparison, separators=(',', ':'), allow_nan=False))
    path.write_text(json.dumps(manifest, separators=(',', ':'), allow_nan=False))
    if __package__:
        from .current_manifold_localizability import attach_current_localizability
    else:
        from current_manifold_localizability import attach_current_localizability
    result = attach_current_localizability(stage)
    result.update(model=MODEL, captures=h['captures'], current_geometry_and_metric_bound=True,
                  old_manifold_payloads_modified=False,
                  comparison_manifest={'url': BASE+comparison_path.name, 'sha256': sha(comparison_path)})
    return result


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(); parser.add_argument('stage', type=Path)
    print(json.dumps(package_current_manifold(parser.parse_args().stage)))
