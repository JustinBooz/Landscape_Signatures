"""Publish verified native-axis display data without rebuilding the website.

The source exporter owns aggregation and verification. This consumer checks
its delivery identities, copies only referenced assets, and retires old axis
images only after every replacement asset is present and verified.
"""
from pathlib import Path, PurePosixPath
import argparse
import gzip
import hashlib
import json
import math
import re
import shutil

SOURCE = Path('/media/jubooz/DISK_4/multilevel_axis_display_50m_20261011')
STYLE = Path('/media/jubooz/DISK_4/multilevel_maps_500m_20261009/STYLED_MAPS.json')
MODEL = '9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'
ARCHIVE = 'https://a1a771bb.swiss-landscape-signatures.pages.dev'
AXES, CAPTURES, CELLS = 2112, 9570939, 1345937
BASE = '/atlas/axis_field/'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(8 << 20):
            digest.update(block)
    return digest.hexdigest()


def relative_path(value):
    path = PurePosixPath(value)
    if path.is_absolute() or '..' in path.parts or '\\' in value:
        raise ValueError('Invalid relative delivery path: ' + value)
    return Path(*path.parts)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, separators=(',', ':'), allow_nan=False))
    temp.replace(path)


def verified_copy(source, destination, expected, size=None):
    """Resume by content, with an atomic replacement and final read-back."""
    source, destination = Path(source), Path(destination)
    if size is not None and source.stat().st_size != size:
        raise ValueError('Unexpected source size: ' + str(source))
    if sha(source) != expected:
        raise ValueError('Source hash mismatch: ' + str(source))
    if destination.exists() and destination.stat().st_size == source.stat().st_size and sha(destination) == expected:
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_name(destination.name + '.tmp')
    shutil.copyfile(source, temp)
    if sha(temp) != expected:
        temp.unlink()
        raise ValueError('Copied asset hash mismatch: ' + str(destination))
    temp.replace(destination)
    return True


def delivery(source=SOURCE, verification_path=None):
    """Validate metadata and construct an explicit delivery list."""
    source = Path(source)
    manifest_path = source/'public/AXIS_FIELD.json'
    raw = manifest_path.read_bytes(); manifest_hash = hashlib.sha256(raw).hexdigest()
    manifest = json.loads(raw)
    proof_path = Path(verification_path) if verification_path else source/'public/VERIFIED.json'
    proof = json.loads(proof_path.read_text())
    assert manifest['schema'] == 'axis-field-50m-v1' and manifest['complete']
    assert proof['complete'] and proof['model'] == manifest['model'] == MODEL
    assert proof['manifest_sha256'] == manifest_hash
    assert proof.get('checks'), 'The completion receipt must describe its verification checks'
    assert manifest['axis_count'] == AXES and manifest['captures'] == CAPTURES
    assert manifest['cells'] == CELLS and manifest['score_dtype'] == '<f2'
    assert manifest['spacing_m'] == 50 and manifest['crs'] == 'EPSG:2056'
    assert manifest['bounds'] == [2480000, 1070000, 2840000, 1310000]
    assert (manifest['width'], manifest['height']) == (7200, 4800)
    style_raw = STYLE.read_bytes(); style = json.loads(style_raw)
    assert style['model'] == MODEL and len(style['axes']) == AXES
    assert manifest['colour_source']['sha256'] == hashlib.sha256(style_raw).hexdigest()
    assert manifest['limits'] == [axis['limit_abs'] for axis in style['axes']]
    assert len(manifest['limits']) == AXES and all(math.isfinite(v) and v > 0 for v in manifest['limits'])
    assert len(manifest['palette']) == 256 and all(len(c) == 3 and all(isinstance(v, int) and 0 <= v <= 255 for v in c) for c in manifest['palette'])
    assets = []; seen = set()

    def add(path, target, row):
        relative = relative_path(target)
        assert str(relative) not in seen; seen.add(str(relative))
        assert 0 < row['bytes'] < 25*1024*1024
        assets.append((path, relative, row['sha256'], row['bytes']))

    for mode in ('observed', 'predicted'):
        containers = manifest[mode]
        assert len(containers) == AXES//8
        axes = []
        for container in containers:
            path = relative_path(container['file']); assert path.parts[0] == 'scores'
            assert len(container['frames']) == 8
            offset = 0
            for frame in container['frames']:
                assert frame['axis'] == frame['axis_zero_based'] + 1
                assert frame['offset'] == offset and frame['bytes'] > 0
                assert frame['raw_bytes'] == CELLS*2 and frame['valid_cells'] == CELLS and frame['missing_cells'] == 0
                assert math.isfinite(frame['float16_max_absolute_error']) and frame['float16_max_absolute_error'] >= 0
                assert math.isfinite(frame['float16_max_error_over_colour_limit']) and frame['float16_max_error_over_colour_limit'] >= 0
                assert len(frame['sha256']) == len(frame['decoded_sha256']) == 64
                axes.append(frame['axis']); offset += frame['bytes']
            assert offset == container['bytes']
            add(source/'public'/path, container['file'], container)
        assert axes == list(range(1, AXES+1))
    geometry = manifest['geometry']
    assert geometry['cells'] == CELLS and geometry['raw_bytes'] == CELLS*16
    for i, name in enumerate(('cell_ids', 'capture_counts', 'mean_e', 'mean_n')):
        assert geometry['layout'][name] == {'offset': i*CELLS*4,
                                            'dtype': '<u4' if i < 2 else '<f4', 'length': CELLS}
    add(source/'public'/relative_path(geometry['file']), geometry['file'], geometry)
    indices = manifest['point_indices']
    index_path = source/'point_indices/POINT_INDICES.json'
    assert sha(index_path) == manifest['point_indices_source_sha256']
    assert dict(json.loads(index_path.read_text()), public_base='point_indices/') == indices
    assert indices['complete'] and indices['model'] == MODEL
    assert indices['captures'] == CAPTURES and indices['cells'] == CELLS and len(indices['parts']) == 149
    checks = indices['verification']
    assert all(checks[k] for k in ('all_source_xy_hashes', 'every_source_xy_byte_reproduced',
                                 'every_mapping_decoded_and_compared', 'all_cell_capture_counts_equal'))
    assert sum(part['points'] for part in indices['parts']) == CAPTURES
    # This small geometry read binds every sidecar index to the score row order.
    with gzip.open(source/'public'/relative_path(geometry['file']), 'rb') as stream:
        cells = stream.read(CELLS*4)
        assert len(cells) == CELLS*4 and hashlib.sha256(cells).hexdigest() == indices['cell_order_sha256']
    xy_path = Path(indices['source_xy_receipt'])
    assert sha(xy_path) == indices['source_xy_receipt_sha256']
    coordinates = json.loads(xy_path.read_text())
    assert coordinates['model'] == MODEL and coordinates['captures'] == CAPTURES
    parts = {part['file']: part for part in coordinates['parts']}
    assert len(parts) == len(indices['parts']) == 149
    assert {part['source_xy_file'] for part in indices['parts']} == parts.keys()
    for part in indices['parts']:
        original = parts[part['source_xy_file']]
        assert original['points'] == part['points'] and original['sha256'] == part['source_xy_sha256']
        add(source/'point_indices'/relative_path(part['file']), 'point_indices/'+part['file'], part)
    return {'manifest': manifest, 'manifest_path': manifest_path, 'manifest_sha256': manifest_hash,
            'verification_path': proof_path, 'verification_sha256': sha(proof_path),
            'assets': assets, 'coordinate_parts': parts, 'style': style,
            'style_source_sha256': hashlib.sha256(style_raw).hexdigest()}


def package_axis_field(stage, source=SOURCE, verification_path=None):
    stage = Path(stage); target = stage/'atlas/axis_field'
    export = delivery(source, verification_path)
    manifest = export['manifest']; indices = manifest['point_indices']
    current = stage/'atlas/current'
    existing_limits = current/'axis_limits.json'
    if existing_limits.exists():
        assert json.loads(existing_limits.read_text()) == manifest['limits']
    # Coordinates are deliberately shared with the region atlas, not copied.
    xy_root = stage/'atlas/region_explorer'
    assert sha(xy_root/'points/POINTS.json') == indices['source_xy_receipt_sha256']
    for relative, row in export['coordinate_parts'].items():
        path = xy_root/relative_path(relative)
        assert path.stat().st_size == row['bytes'] and sha(path) == row['sha256'], path
    copied = 0
    for source_path, relative, expected, size in export['assets']:
        copied += verified_copy(source_path, target/relative, expected, size)
    copied += verified_copy(export['verification_path'], target/'VERIFIED.json', export['verification_sha256'])
    # Publish the complete manifest only after every referenced asset exists.
    copied += verified_copy(export['manifest_path'], target/'AXIS_FIELD.json', export['manifest_sha256'])
    style = export['style']
    expected_old = {}
    for axis in style['axes']:
        for mode in ('observed', 'predicted'):
            row = axis['files'][mode]
            assert row['file'] == f"styled/axes/axis_{axis['axis']:04d}_{mode}.webp"
            expected_old[row['file']] = row['sha256']
    old_files = []
    for path in (current/'styled/axes').glob('axis_*.webp'):
        if not re.fullmatch(r'axis_\d{4}_(observed|predicted)\.webp', path.name):
            continue
        relative = path.relative_to(current).as_posix()
        assert relative in expected_old and sha(path) == expected_old[relative], path
        old_files.append(path)
    # Keep every old path and hash inspectable, resolving the old images to the
    # immutable prior deployment rather than publishing broken relative URLs.
    for axis in style['axes']:
        for mode in ('observed', 'predicted'):
            row = axis['files'][mode]; row['original_file'] = row['file']
            row['file'] = ARCHIVE + '/atlas/current/' + row['original_file']
    style['axis_render_publication'] = {
        'status': 'retired_from_active_site', 'archive': ARCHIVE,
        'replacement_manifest': BASE+'AXIS_FIELD.json',
        'original_source_manifest': str(STYLE),
        'original_source_manifest_sha256': export['style_source_sha256'],
        'scope': 'Only coarse axis render URLs change here. Original axis scores, signed limits, palette and scientific source files are unchanged.'}
    write_json(current/'STYLED_MAPS.json', style)
    # Preserve the established signed limits exactly, including their order.
    if not existing_limits.exists():
        write_json(existing_limits, manifest['limits'])
    for path in old_files:
        path.unlink()
    receipt = {'schema': 'axis-field-publication-v1', 'model': MODEL,
               'manifest': BASE+'AXIS_FIELD.json', 'manifest_sha256': export['manifest_sha256'],
               'verification': BASE+'VERIFIED.json', 'verification_sha256': export['verification_sha256'],
               'payload_files': len(export['assets']), 'copied_files': copied,
               'reused_coordinate_parts': len(export['coordinate_parts']),
               'coordinate_receipt': '/atlas/region_explorer/points/POINTS.json',
               'coordinate_receipt_sha256': indices['source_xy_receipt_sha256'],
               'retired_axis_render_count': len(expected_old), 'removed_this_run': len(old_files),
               'old_render_archive': ARCHIVE, 'original_style_sha256': export['style_source_sha256'],
               'published_style_sha256': sha(current/'STYLED_MAPS.json'),
               'axis_limits_unchanged': True, 'scientific_sources_unchanged': True}
    write_json(target/'PUBLICATION.json', receipt)
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', type=Path, required=True)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--verification', type=Path)
    args = parser.parse_args()
    print(json.dumps(package_axis_field(args.stage, args.source, args.verification)))
