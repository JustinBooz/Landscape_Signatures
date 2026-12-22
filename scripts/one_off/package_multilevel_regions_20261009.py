#!/usr/bin/env python3
"""Package current-model regional hierarchies in the atlas's fixed colour frame.

This reads numerical products only. It does not fit regions, alter their labels,
infer landscape names, update a website, or promote a primary fit's robustness.
Input per level: geometry.json, field.npy and primary.npz. Output defaults to
that level's public/ directory. All saved K cuts are retained in the binary.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
from PIL import Image

CURRENT_FRAME = Path('/media/jubooz/DISK_4/multilevel_point_gradient_20261009')
DEFAULT_FRAME = Path('/media/jubooz/DISK_4/multilevel_regions_20261009/colour_frame')
MODEL = '9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'
ALLOWED_RULES = {
    'Oklab L=0.60 + p2*scale; a=p0*scale; b=-0.120 + p1*scale':
        {'lightness': .60, 'a_bias': 0., 'b_bias': -.120},
    'Oklab L=0.68 + p2*scale; a=p0*scale; b=p1*scale; neutral-centred, no fixed hue bias':
        {'lightness': .68, 'a_bias': 0., 'b_bias': 0.},
}
REPRESENTATIVE_CUTS = (5, 10, 20, 50, 100, 200, 500)
SCHEMA = 'multilevel-regions-package-v1'


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        while block := handle.read(8 << 20):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def rgb_from_projection(projected: np.ndarray, centre: np.ndarray, scale: float, rule: dict):
    """Exact national hero display rule, with a single fixed global scale."""
    p = np.asarray(projected, np.float64) - centre
    lightness = rule['lightness'] + p[:, 2] * scale
    a = rule['a_bias'] + p[:, 0] * scale
    b = rule['b_bias'] + p[:, 1] * scale
    lo = (lightness + .3963377774 * a + .2158037573 * b) ** 3
    mi = (lightness - .1055613458 * a - .0638541728 * b) ** 3
    si = (lightness - .0894841775 * a - 1.2914855480 * b) ** 3
    linear = np.column_stack((
        4.0767416621 * lo - 3.3077115913 * mi + .2309699292 * si,
        -1.2684380046 * lo + 2.6097574011 * mi - .3413193965 * si,
        -.0041960863 * lo - .7034186147 * mi + 1.7076147010 * si))
    srgb = np.where(linear <= .0031308, 12.92 * linear,
                    1.055 * np.maximum(linear, 0) ** (1 / 2.4) - .055)
    clipped = np.any((linear < 0) | (linear > 1), axis=1)
    return np.rint(np.clip(srgb, 0, 1) * 255).astype(np.uint8), clipped


def frame_inputs(frame: Path, model: str):
    receipt_path, basis_path = frame / 'POINT_GRADIENT.json', frame / 'display_basis.npz'
    receipt = json.loads(receipt_path.read_text())
    if receipt['model'] != model:
        raise ValueError('Region and display-frame model identities differ')
    with np.load(basis_path, allow_pickle=False) as data:
        mean = np.asarray(data['mean'], np.float64)
        components = np.asarray(data['components'], np.float64)
        explained = np.asarray(data['explained'], np.float64)
    if mean.shape != (2112,) or components.shape != (3, 2112):
        raise ValueError('Expected the complete current 2,112-axis colour projection')
    if not np.isfinite(mean).all() or not np.isfinite(components).all():
        raise ValueError('Nonfinite colour frame')
    colour = receipt['colour']
    if colour['rotation'] not in ALLOWED_RULES:
        raise ValueError('Colour frame rule changed; inspect before packaging')
    rule = dict(ALLOWED_RULES[colour['rotation']], description=colour['rotation'])
    centre = np.asarray(colour['mean_projection'], np.float64)
    scale = float(colour['scale'])
    if centre.shape != (3,) or not np.isfinite(centre).all() or not (0 < scale < np.inf):
        raise ValueError('Invalid colour normalization')
    frozen = frame / 'FROZEN.json'
    if frozen.exists():
        checked = json.loads(frozen.read_text())
        if checked['model'] != model:
            raise ValueError('Frozen colour-frame identity differs')
        for name, record in checked['files'].items():
            if sha(frame / name) != record['sha256']:
                raise ValueError(f'Frozen colour-frame file changed: {name}')
    return mean, components, centre, scale, explained, receipt_path, basis_path, rule


def freeze_frame(source: Path = CURRENT_FRAME, target: Path = DEFAULT_FRAME, model: str = MODEL):
    """Freeze an explicitly supported hero rule so another chat cannot change it mid-run."""
    source, target = Path(source), Path(target)
    if (target / 'FROZEN.json').exists():
        frame_inputs(target, model)
        return json.loads((target / 'FROZEN.json').read_text())
    _, _, _, _, _, _, _, rule = frame_inputs(source, model)
    builder = Path(__file__).resolve().parents[2] / 'webapp_v2/build_point_gradient.py'
    originals = {'POINT_GRADIENT.json': source / 'POINT_GRADIENT.json',
                 'display_basis.npz': source / 'display_basis.npz',
                 'reference_renderer.py': builder}
    records = {name: {'source': str(path.resolve()), 'sha256': sha(path), 'bytes': path.stat().st_size}
               for name, path in originals.items()}
    target.mkdir(parents=True, exist_ok=True)
    for name, path in originals.items():
        temp = target / (name + '.tmp')
        shutil.copyfile(path, temp)
        if sha(temp) != records[name]['sha256'] or sha(path) != records[name]['sha256']:
            raise ValueError('Live colour frame changed during freezing; no frozen receipt published')
        temp.replace(target / name)
    frozen = dict(model=model, status='Frozen current-model regional map colour frame',
                  rule=rule, files=records,
                  purpose='One fixed numerical display basis, global normalization and audited Oklab rule across every city, scale and hierarchy cut.')
    atomic_json(target / 'FROZEN.json', frozen)
    frame_inputs(target, model)
    return frozen


def package(level: Path | str, output: Path | str | None = None,
            frame: Path | str = DEFAULT_FRAME, force: bool = False) -> dict:
    level, frame = Path(level).resolve(), Path(frame).resolve()
    output = Path(output).resolve() if output is not None else level / 'public'
    geometry_path, field_path, primary_path = (
        level / 'geometry.json', level / 'field.npy', level / 'primary.npz')
    geometry = json.loads(geometry_path.read_text())
    height, width = int(geometry['H']), int(geometry['W'])
    x0, y0, cell = float(geometry['x0']), float(geometry['y0']), float(geometry['cell_m'])
    if height <= 0 or width <= 0 or not np.isfinite([x0, y0, cell]).all() or cell <= 0:
        raise ValueError('Invalid grid geometry')
    model = geometry['model']
    mean, components, centre, scale, explained, receipt_path, basis_path, rule = frame_inputs(frame, model)
    source_paths = [geometry_path, field_path, primary_path, receipt_path, basis_path, Path(__file__).resolve()]
    if (frame / 'FROZEN.json').exists():
        source_paths.append(frame / 'FROZEN.json')
    sources = {str(path): {'sha256': sha(path), 'bytes': path.stat().st_size} for path in source_paths}
    receipt_out = output / 'PACKAGE.json'
    if not force and receipt_out.exists():
        previous = json.loads(receipt_out.read_text())
        if previous.get('schema') == SCHEMA and previous.get('sources') == sources:
            intact = all((output / name).is_file() and sha(output / name) == info['sha256']
                         for name, info in previous['outputs'].items())
            if intact:
                print(json.dumps({'stage': 'package-reuse', 'level': str(level)}), flush=True)
                return previous

    with np.load(primary_path, allow_pickle=False) as data:
        cells = np.asarray(data['cells'], np.int64)
        cuts = np.asarray(data['K'], np.int64)
        labels = np.asarray(data['labels'])
        radius = np.asarray(data['radius'])
        support = np.asarray(data['support'])
        observed = np.asarray(data['observed'])
    count = len(cells)
    if cells.ndim != 1 or not count or len(np.unique(cells)) != count:
        raise ValueError('Cell indices must be nonempty and unique')
    if cells.min() < 0 or cells.max() >= height * width:
        raise ValueError('Cell indices lie outside geometry')
    if cuts.ndim != 1 or not len(cuts) or np.any(np.diff(cuts) <= 0) or cuts.min() < 2:
        raise ValueError('K cuts must be unique, increasing integers >=2')
    if cuts.max() > np.iinfo(np.uint16).max or labels.shape != (len(cuts), count):
        raise ValueError('Labels do not match the K ladder or uint16 packing range')
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError('Region labels must be integers')
    for name, array in [('radius', radius), ('support', support), ('observed', observed)]:
        if array.shape != (count,) or not np.isfinite(array).all():
            raise ValueError(f'Invalid {name} array')
    if np.any(radius < -1) or np.any(support <= 0) or not np.isin(observed, [0, 1]).all():
        raise ValueError('Invalid supported-cell radius, support or observation flags')
    fields = np.load(field_path, mmap_mode='r', allow_pickle=False)
    if fields.shape != (count, 2112):
        raise ValueError(f'Expected supported-cell field ({count},2112), got {fields.shape}')
    projected = np.empty((count, 3), np.float64)
    offset = mean @ components.T
    for start in range(0, count, 8192):
        values = np.asarray(fields[start:start + 8192], np.float64)
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite supported field')
        projected[start:start + len(values)] = values @ components.T - offset
    del fields

    output.mkdir(parents=True, exist_ok=True)
    palettes, centroids, clipped = [], [], []
    for k, row in zip(cuts, labels):
        if row.min() < 0 or row.max() >= k:
            raise ValueError(f'Labels for K={k} are out of range')
        mass = np.bincount(row, minlength=int(k))
        if np.any(mass == 0):
            raise ValueError(f'Empty region at K={k}')
        centroid = np.column_stack([np.bincount(row, weights=projected[:, axis], minlength=int(k))
                                    / mass for axis in range(3)])
        rgb, out_of_gamut = rgb_from_projection(centroid, centre, scale, rule)
        palettes.append(rgb.reshape(-1).tolist())
        centroids.append(centroid.tolist())
        clipped.append(int(out_of_gamut.sum()))

    binary_path = output / 'labels.bin.gz'
    binary_temp = binary_path.with_suffix('.tmp')
    with binary_temp.open('wb') as raw, gzip.GzipFile(filename='', fileobj=raw, mode='wb', mtime=0, compresslevel=6) as handle:
        handle.write(np.asarray([count], dtype='<u4').tobytes())
        handle.write(cells.astype('<u4').tobytes())
        for row in labels:
            handle.write(row.astype('<u2').tobytes())
    binary_temp.replace(binary_path)
    with gzip.open(binary_path, 'rb') as handle:
        got_count = np.frombuffer(handle.read(4), dtype='<u4')
        if len(got_count) != 1 or int(got_count[0]) != count:
            raise AssertionError('Packed count roundtrip failed')
        if not np.array_equal(np.frombuffer(handle.read(4 * count), dtype='<u4'), cells):
            raise AssertionError('Packed cell roundtrip failed')
        for row in labels:
            if not np.array_equal(np.frombuffer(handle.read(2 * count), dtype='<u2'), row):
                raise AssertionError('Packed labels roundtrip failed')
        if handle.read(1):
            raise AssertionError('Packed labels contain trailing bytes')

    bounds = [x0, y0, x0 + width * cell, y0 + height * cell]
    palette_meta = {
        'schema': SCHEMA, 'model': model, 'K': cuts.tolist(), 'palette': palettes,
        'projected_region_profiles': centroids, 'clipped_region_counts': clipped,
        'crs': 'EPSG:2056', 'bounds': bounds, 'H': height, 'W': width, 'cell_m': cell,
        'binary': {'file': binary_path.name, 'order': 'little endian',
                   'layout': 'uint32 cell_count, uint32 cells[cell_count], uint16 labels[len(K),cell_count]',
                   'cell_index': 'row*W+column; row 0 is the southernmost row',
                   'label': 'zero-based region id within its saved K cut; no identity implied between cuts'},
        'colour': {'status': 'visualization only', 'palette_order': 'K order, then RGB triples by zero-based region id',
                   'profile_weight': 'equal supported lattice-cell mass within each region',
                   'projection': '(full 2112-coordinate field - basis.mean) @ basis.components.T',
                   'projection_centre': centre.tolist(), 'scale': scale,
                   'oklab': rule['description'],
                   'oklab_offsets': {name: rule[name] for name in ('lightness', 'a_bias', 'b_bias')},
                   'gamut': 'convert Oklab to linear sRGB, encode sRGB, clip to [0,1], round to uint8',
                   'frame': 'fixed current-model national hero frame; identical for every level, city and cut',
                   'explained_display_variance': explained.tolist(),
                   'limitation': 'Three display coordinates do not preserve the full model; similar colours do not establish identical profiles.'},
        'legend': {'type': 'multivariate profile colours',
                   'meaning': 'A region has the colour of its mean measured profile in the fixed national display frame.',
                   'unsupported': 'transparent', 'boundaries': 'no outlines',
                   'sign_convention': 'frozen current-model scores and frozen PCA projection; no sign changes or per-map normalization'},
        'family': geometry.get('family'), 'level': geometry.get('level'),
        'core_bounds': geometry.get('core_bounds'),
        'support': {'file': 'support.npz', 'cells_align_with': 'labels.bin.gz cells',
                    'radius_unit': geometry.get('radius_unit', 'as stored; see numerical geometry.json'),
                    'radius_missing_sentinel': '-1 means no adaptive box radius (for example, a Gaussian field); use the numerical geometry kernel parameters',
                    'support_unit': geometry.get('support_unit', 'recorded captures'),
                    'observed': '1 if this lattice cell holds captures; supported cells with 0 are smoothed-only'},
        'scientific_status': 'Packaging of saved numerical hierarchy; robustness status belongs to the separate numerical diagnostic receipts.',
    }
    atomic_json(output / 'palettes.json', palette_meta)
    support_temp = output / 'support.tmp'
    with support_temp.open('wb') as handle:
        np.savez_compressed(handle, cells=cells, radius=radius, support=support, observed=observed.astype(bool))
    support_temp.replace(output / 'support.npz')
    with np.load(output / 'support.npz', allow_pickle=False) as data:
        for name, expected in [('cells', cells), ('radius', radius), ('support', support), ('observed', observed)]:
            if not np.array_equal(data[name], expected):
                raise AssertionError(f'{name} roundtrip failed')

    images = []
    for index, k in enumerate(cuts):
        if int(k) not in REPRESENTATIVE_CUTS:
            continue
        rgb = np.asarray(palettes[index], np.uint8).reshape(int(k), 3)
        rgba = np.zeros((height * width, 4), np.uint8)
        rgba[cells, :3] = rgb[labels[index]]
        rgba[cells, 3] = 255
        rgba = np.flipud(rgba.reshape(height, width, 4)).copy()
        image_path = output / f'regions_K{int(k):03d}.webp'
        image_temp = image_path.with_suffix('.tmp')
        Image.fromarray(rgba, 'RGBA').save(image_temp, 'WEBP', lossless=True, exact=True, method=4)
        image_temp.replace(image_path)
        with Image.open(image_path) as image:
            if not np.array_equal(np.asarray(image.convert('RGBA')), rgba):
                raise AssertionError('Lossless region WebP readback failed')
        images.append(image_path.name)

    names = [binary_path.name, 'palettes.json', 'support.npz', *images]
    outputs = {name: {'bytes': (output / name).stat().st_size, 'sha256': sha(output / name)} for name in names}
    receipt = {
        'schema': SCHEMA, 'complete': True, 'model': model, 'source_level': str(level),
        'cells': count, 'K': cuts.tolist(), 'axes': 2112, 'crs': 'EPSG:2056',
        'bounds': bounds, 'H': height, 'W': width, 'cell_m': cell,
        'family': geometry.get('family'), 'level': geometry.get('level'),
        'sources': sources, 'outputs': outputs,
        'checks': {'all_field_values_finite': True, 'all_cuts_nonempty_regions': True,
                   'labels_exact_binary_roundtrip': True, 'support_exact_roundtrip': True,
                   'rendered_RGBA_exact_roundtrip': len(images), 'unsupported_alpha': 0, 'supported_alpha': 255},
        'not_certified_here': ['hierarchy fitting correctness', 'bootstrap stability', 'source robustness', 'landscape meaning'],
    }
    atomic_json(receipt_out, receipt)
    print(json.dumps({'stage': 'package-complete', 'level': str(level), 'cells': count,
                      'cuts': len(cuts), 'images': len(images), 'output': str(output)}), flush=True)
    return receipt


def battery(frame: Path = DEFAULT_FRAME) -> None:
    """Check orientation, gaps, centroids, packing and numerical colour equivalence."""
    receipt = json.loads((frame / 'POINT_GRADIENT.json').read_text())
    mean, components, centre, scale, _, _, _, rule = frame_inputs(frame, receipt['model'])
    with tempfile.TemporaryDirectory(prefix='regions-package-battery-') as root:
        level = Path(root)
        geometry = dict(H=2, W=3, x0=2480000., y0=1070000., cell_m=500.,
                        family='fixture', level=10, model=receipt['model'], radius_unit='cells')
        atomic_json(level / 'geometry.json', geometry)
        values = np.zeros((5, 2112), np.float32)
        values[:, :3] = np.arange(15).reshape(5, 3) / 100
        np.save(level / 'field.npy', values)
        cells = np.array([0, 2, 3, 4, 5])
        np.savez(level / 'primary.npz', cells=cells, K=[2, 5],
                 labels=[[0, 0, 1, 1, 1], [0, 1, 2, 3, 4]], radius=np.arange(5),
                 support=np.arange(5) + 10., observed=[1, 1, 0, 1, 0])
        packaged = package(level, frame=frame)
        palette = json.loads((level / 'public/palettes.json').read_text())
        projected = (values.astype(float) - mean) @ components.T
        expected2 = np.stack([projected[:2].mean(0), projected[2:].mean(0)])
        assert np.allclose(palette['projected_region_profiles'][0], expected2, atol=1e-12)
        with Image.open(level / 'public/regions_K005.webp') as image:
            pixel = np.asarray(image.convert('RGBA'))
        rgb = np.asarray(palette['palette'][1], np.uint8).reshape(5, 3)
        assert np.array_equal(pixel[1, 0, :3], rgb[0])
        assert pixel[1, 1, 3] == 0 and np.count_nonzero(pixel[:, :, 3]) == 5
        assert np.array_equal(pixel[0, 2, :3], rgb[4])
        assert package(level, frame=frame)['outputs'] == packaged['outputs']
        # Independent literal transform used in the public hero builder.
        import importlib.util
        public_builder = frame / 'reference_renderer.py'
        if not public_builder.exists():
            public_builder = Path(__file__).resolve().parents[2] / 'webapp_v2/build_point_gradient.py'
        spec = importlib.util.spec_from_file_location('point_gradient_reference', public_builder)
        reference = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reference)
        rng = np.random.default_rng(20261009)
        samples = rng.normal(size=(200, 3))
        actual, _ = rgb_from_projection(samples, centre, scale, rule)
        expected, _ = reference.oklab_to_rgb(samples, centre, scale)
        assert np.array_equal(actual, expected)
        unknown_frame = level / 'unknown_frame'
        unknown_frame.mkdir()
        shutil.copyfile(frame / 'display_basis.npz', unknown_frame / 'display_basis.npz')
        unknown_receipt = dict(receipt, colour=dict(receipt['colour'], rotation='unreviewed rule'))
        atomic_json(unknown_frame / 'POINT_GRADIENT.json', unknown_receipt)
        try:
            frame_inputs(unknown_frame, receipt['model'])
        except ValueError as error:
            assert 'rule changed' in str(error)
        else:
            raise AssertionError('An unknown colour rule was accepted')
    print('Region package battery passed: sparse orientation, centroid, packed cuts, support, lossless RGBA, resume, hero colours.', flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('level', type=Path, nargs='?')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--frame', type=Path, default=DEFAULT_FRAME)
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--battery', action='store_true')
    parser.add_argument('--freeze-current-frame', action='store_true')
    args = parser.parse_args()
    if args.freeze_current_frame:
        print(json.dumps(freeze_frame(target=args.frame), indent=2), flush=True)
    elif args.battery:
        battery(args.frame)
    elif args.level is None:
        parser.error('A numerical level directory is required unless --battery is used')
    else:
        package(args.level, args.output, args.frame, args.force)


if __name__ == '__main__':
    main()
