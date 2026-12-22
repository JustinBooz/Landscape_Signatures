"""Reproject existing, coloured axis overlays into the atlas's LV95 canvas.

This is a display-coordinate transformation only. Original RGBA samples are
copied with nearest-neighbour resampling, then encoded losslessly as WebP.
No axis scores, smoothing, colour scales, support values or models are refit.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import shutil

import numpy as np
from PIL import Image
import rasterio
from rasterio.transform import from_bounds
from rasterio.warp import transform as gdal_transform
from pyproj import Transformer, __proj_version__


ROOT = Path(__file__).resolve().parents[1]
BASE = Path('graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925')
CACHE = ROOT / 'v2_data/site_atlas_rasters'
BOUNDS = [2483000, 1072000, 2834000, 1300000]
SETTINGS = {
    'operation': 'reproject_existing_display_rgba_only',
    'source_crs': 'EPSG:4326',
    'target_crs': 'EPSG:2056',
    'target_bounds': BOUNDS,
    'nominal_pixel_metres': 90,
    'width': math.ceil((BOUNDS[2] - BOUNDS[0]) / 90),
    'height': math.ceil((BOUNDS[3] - BOUNDS[1]) / 90),
    'resampling': 'nearest',
    'transform_evaluation': 'exact PROJ inverse at every target pixel centre; no approximate warp',
    'outside_source_rgba': [0, 0, 0, 0],
    'encoding': 'WebP lossless, exact RGBA',
    'north_up': True,
    'scientific_reinterpretation': False,
    'rasterio_version': rasterio.__version__,
    'proj_version': __proj_version__,
}
SETTINGS['pixel_size_metres'] = [(BOUNDS[2] - BOUNDS[0]) / SETTINGS['width'],
                                  (BOUNDS[3] - BOUNDS[1]) / SETTINGS['height']]


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_json(path, value):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    temporary.replace(path)


def _nearest_indices(source_bounds, source_shape, destination_transform):
    """One exact inverse lookup, reused by all scientific colour overlays."""
    height, width = SETTINGS['height'], SETTINGS['width']
    rows, columns = np.empty((height, width), np.int32), np.empty((height, width), np.int32)
    valid = np.empty((height, width), bool)
    west, south, east, north = source_bounds
    source_height, source_width = source_shape
    inverse = Transformer.from_crs('EPSG:2056', 'EPSG:4326', always_xy=True)
    eastings = destination_transform.c + (np.arange(width) + .5) * destination_transform.a
    for start in range(0, height, 256):
        stop = min(height, start + 256)
        northings = destination_transform.f + (np.arange(start, stop) + .5) * destination_transform.e
        e_grid, n_grid = np.meshgrid(eastings, northings)
        longitude, latitude = inverse.transform(e_grid, n_grid)
        r = np.floor((north - latitude) / (north - south) * source_height).astype(np.int32)
        c = np.floor((longitude - west) / (east - west) * source_width).astype(np.int32)
        valid[start:stop] = (r >= 0) & (r < source_height) & (c >= 0) & (c < source_width)
        rows[start:stop] = np.clip(r, 0, source_height - 1)
        columns[start:stop] = np.clip(c, 0, source_width - 1)
    return rows, columns, valid


def _fixtures(src, dst, source_bounds, destination_transform):
    """Check named-place output centres independently with rasterio/GDAL."""
    forward = Transformer.from_crs('EPSG:4326', 'EPSG:2056', always_xy=True)
    places = [('Geneva', 6.1432, 46.2044), ('Bern', 7.4474, 46.9480),
              ('Zurich', 8.5417, 47.3769), ('Lugano', 8.9511, 46.0037),
              ('Chur', 9.5320, 46.8508)]
    west, south, east, north = source_bounds
    records = []
    for name, lon, lat in places:
        east_m, north_m = forward.transform(lon, lat)
        column, row = (~destination_transform) * (east_m, north_m)
        row, column = math.floor(row), math.floor(column)
        centre_e, centre_n = destination_transform * (column + .5, row + .5)
        lon_list, lat_list = gdal_transform('EPSG:2056', 'EPSG:4326', [centre_e], [centre_n])
        centre_lon, centre_lat = lon_list[0], lat_list[0]
        source_column = math.floor((centre_lon - west) / (east - west) * src.shape[2])
        source_row = math.floor((north - centre_lat) / (north - south) * src.shape[1])
        expected, actual = src[:, source_row, source_column], dst[:, row, column]
        assert np.array_equal(expected, actual), (name, expected.tolist(), actual.tolist())
        records.append({'place': name, 'output_row_column': [row, column],
                        'source_row_column': [source_row, source_column],
                        'rgba_matches': True, 'rgba': actual.tolist()})
    return records


def prepare_atlas_rasters(stage, base=BASE):
    stage, base = Path(stage), Path(base)
    source_dir = stage / base / 'axis_overlay_v1style_20260928'
    method_file = source_dir / 'method.json'
    method = json.loads(method_file.read_text())
    (south, west), (north, east) = method['bounds']
    source_bounds = [west, south, east, north]
    destination_transform = from_bounds(*BOUNDS, SETTINGS['width'], SETTINGS['height'])
    settings = {**SETTINGS, 'source_bounds': source_bounds,
                'source_width': method['nx'], 'source_height': method['ny'],
                'source_method_sha256': _sha(method_file)}
    cache_key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    CACHE.mkdir(parents=True, exist_ok=True)
    target_dir = stage / 'atlas/maps'
    target_dir.mkdir(parents=True, exist_ok=True)
    records = []
    fixtures = {}
    sampler = None
    for axis in method['directions']:
        name = f'd{axis:03d}'
        source = source_dir / 'maps' / f'{name}.png'
        destination = CACHE / f'{name}.webp'
        checkpoint = CACHE / f'{name}.json'
        source_sha = _sha(source)
        record = json.loads(checkpoint.read_text()) if checkpoint.exists() else {}
        cached = (record.get('cache_key') == cache_key and
                  record.get('source_sha256') == source_sha and destination.is_file() and
                  record.get('output_sha256') == _sha(destination))
        if not cached:
            with Image.open(source) as image:
                assert image.size == (method['nx'], method['ny']), source
                src = np.moveaxis(np.array(image.convert('RGBA')), 2, 0)
            if sampler is None:
                sampler = _nearest_indices(source_bounds, (method['ny'], method['nx']), destination_transform)
            rows, columns, valid = sampler
            dst = src[:, rows, columns]
            dst[:, ~valid] = 0
            fixture = _fixtures(src, dst, source_bounds, destination_transform) if axis in (1, 10, 41) else []
            temporary = destination.with_suffix('.tmp.webp')
            Image.fromarray(np.moveaxis(dst, 0, 2), mode='RGBA').save(
                temporary, format='WEBP', lossless=True, exact=True, quality=100, method=3)
            # The lossless encoder must not alter even semi-transparent pixels.
            if axis in (1, 10, 41):
                with Image.open(temporary) as image:
                    assert np.array_equal(np.array(image), np.moveaxis(dst, 0, 2))
            temporary.replace(destination)
            assert destination.stat().st_size <= 25 * 1024 * 1024, destination
            record = {'axis': axis, 'cache_key': cache_key,
                      'source': (base / 'axis_overlay_v1style_20260928/maps' / f'{name}.png').as_posix(),
                      'source_sha256': source_sha, 'output_sha256': _sha(destination),
                      'bytes': destination.stat().st_size, 'url': f'/atlas/maps/{name}.webp',
                      'fixtures': fixture}
            _write_json(checkpoint, record)
            print(f'{name}: reprojected {record["bytes"]:,} bytes', flush=True)
        shutil.copy2(destination, target_dir / destination.name)
        records.append(record)
        if record.get('fixtures'):
            fixtures[str(axis)] = record['fixtures']
    receipt = {'complete': True, **settings, 'count': len(records),
               'max_output_bytes': max(r['bytes'] for r in records),
               'total_output_bytes': sum(r['bytes'] for r in records),
               'independent_fixture_checks': fixtures, 'rasters': records}
    _write_json(CACHE / 'receipt.json', receipt)
    _write_json(target_dir / 'receipt.json', receipt)
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', type=Path, default=ROOT / 'v2_data/cloudflare_main_v2_20261008')
    args = parser.parse_args()
    result = prepare_atlas_rasters(args.stage)
    print(json.dumps({k: result[k] for k in ('count', 'width', 'height', 'max_output_bytes', 'total_output_bytes')}, indent=2))
