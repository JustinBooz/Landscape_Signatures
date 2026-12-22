"""Website-only perceptual colours for the verified 500 m map cells.

This changes no score, cell, mask or region membership. It maps the frozen
three-coordinate display sketch through the same isotropic Oklab rule used by
the earlier Atlas field. The original styled maps and their receipt remain in
the package for provenance and comparison.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def linear_rgb(lab: np.ndarray) -> np.ndarray:
    l = (lab[:, 0] + 0.3963377774 * lab[:, 1] + 0.2158037573 * lab[:, 2]) ** 3
    m = (lab[:, 0] - 0.1055613458 * lab[:, 1] - 0.0638541728 * lab[:, 2]) ** 3
    s = (lab[:, 0] - 0.0894841775 * lab[:, 1] - 1.2914855480 * lab[:, 2]) ** 3
    return np.column_stack((
        4.0767416621*l - 3.3077115913*m + 0.2309699292*s,
        -1.2684380046*l + 2.6097574011*m - 0.3413193965*s,
        -0.0041960863*l - 0.7034186147*m + 1.7076147010*s,
    ))


def perceptual_rgb(projected: np.ndarray, scale: float) -> tuple[np.ndarray, float]:
    """Match manifold.js coloursFrom: L=.62, shared scale, gamut contraction."""
    projected = np.asarray(projected, dtype=np.float64)
    lab = projected * scale
    lab[:, 0] += .62
    linear = linear_rgb(lab)
    outside = np.any((linear < 0) | (linear > 1), axis=1)
    if outside.any():
        base = projected[outside] * scale
        lo = np.zeros(len(base)); hi = np.ones(len(base))
        for _ in range(14):
            mid = (lo + hi) / 2
            trial = base * mid[:, None]
            trial[:, 0] += .62
            valid = np.all((linear_rgb(trial) >= 0) & (linear_rgb(trial) <= 1), axis=1)
            lo = np.where(valid, mid, lo)
            hi = np.where(valid, hi, mid)
        lab[outside] = base * lo[:, None]
        lab[outside, 0] += .62
        linear = linear_rgb(lab)
    srgb = np.where(linear <= .0031308, 12.92*linear,
                    1.055*np.maximum(linear, 0)**(1/2.4)-.055)
    return np.rint(255*np.clip(srgb, 0, 1)).astype(np.uint8), float(outside.mean())


def encode(path: Path, rows: np.ndarray, cols: np.ndarray, rgb: np.ndarray,
           height: int, width: int) -> str:
    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    rgba[rows, cols, :3] = rgb
    rgba[rows, cols, 3] = 255
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, 'RGBA').save(path, 'WEBP', lossless=True,
                                        quality=100, method=4, exact=True)
    decoded = np.asarray(Image.open(path).convert('RGBA'))
    assert np.array_equal(decoded, rgba), path
    return sha(path)


def package_perceptual_maps(source: Path, dest: Path) -> dict:
    source, dest = Path(source), Path(dest)
    grid = json.loads((source / 'MAP_RASTERS.json').read_text())
    manifest = json.loads((source / 'public/manifest.json').read_text())
    assert grid['width'] == 700 and grid['height'] == 454 and grid['grid_m'] == 500
    count = manifest['cells']
    sketch = np.fromfile(source / 'public/display_sketch.bin', dtype='<f4').reshape(count, -1)[:, :3].astype(np.float64)
    assert sketch.shape == (count, 3) and np.isfinite(sketch).all()
    cells = pd.read_parquet(source / 'cells.parquet', columns=['e', 'n'])
    west, north = grid['transform'][2], grid['transform'][5]
    cols = ((cells.e.to_numpy() - west)/500).astype(np.int32)
    rows = ((north - cells.n.to_numpy())/500).astype(np.int32)
    assert len(rows) == count and (rows >= 0).all() and (rows < 454).all()
    assert (cols >= 0).all() and (cols < 700).all()

    # The earlier Atlas field uses this one scale for all three projected axes.
    q = float(np.quantile(np.max(np.abs(sketch), axis=1), .99))
    scale = .12 / q if q > 0 else 1.0
    rgb, contracted = perceptual_rgb(sketch, scale)
    profile_path = dest / 'styled/similarity_perceptual.webp'
    profile_hash = encode(profile_path, rows, cols, rgb, 454, 700)

    # Colour is a three-coordinate display, so quantify its loss against the
    # frozen full-coordinate metric on the same fixed pairs used by the map
    # package's fidelity check. This is a display qualification, not a refit.
    full = np.load(source / 'observed.npy', mmap_mode='r')
    assert full.shape == (count, manifest['axes'])
    rng = np.random.default_rng(20261009)
    a = rng.integers(0, count, 10000); b = rng.integers(0, count, 10000)
    full_distance = np.empty(len(a)); colour_distance = np.empty(len(a))
    for start in range(0, len(a), 1000):
        stop = start + 1000
        full_distance[start:stop] = np.linalg.norm(
            full[a[start:stop]].astype(np.float64) - full[b[start:stop]].astype(np.float64), axis=1)
        colour_distance[start:stop] = np.linalg.norm(sketch[a[start:stop]] - sketch[b[start:stop]], axis=1)
    pair_rank_correlation = float(spearmanr(full_distance, colour_distance).statistic)
    region_hashes = {}
    for neighbors in (4, 8, 16):
        for cut in (8, 16, 32, 64):
            name = f'{neighbors}_{cut}'
            labels = np.fromfile(source / f'public/regions_{name}.bin', dtype='<i4')
            assert len(labels) == count and labels.min() >= 0
            groups = np.unique(labels)
            means = np.vstack([sketch[labels == group].mean(axis=0) for group in groups])
            palette, _ = perceptual_rgb(means, scale)
            lookup = np.empty((int(groups.max())+1, 3), dtype=np.uint8)
            lookup[groups] = palette
            path = dest / f'styled/regions/regions_neighbors{neighbors}_cut{cut}_perceptual.webp'
            region_hashes[name] = encode(path, rows, cols, lookup[labels], 454, 700)

    receipt = {
        'purpose': 'website display treatment only; no scientific values, mask or region labels changed',
        'model': manifest['model'], 'pixel_m': 500, 'supported_cells': count,
        'rule': 'first three frozen display-sketch coordinates; one 99th-percentile maximum-absolute scale; Oklab L=.62 + scaled coordinates; 14-step gamut contraction; sRGB',
        'same_colour_rule_as': 'webapp_v2/manifold.js coloursFrom',
        'isotropic_scale': scale, 'gamut_contracted_fraction': contracted,
        'three_coordinate_vs_full_distance': {'spearman': pair_rank_correlation,
            'pairs': len(a), 'seed': 20261009, 'full_coordinates': manifest['axes']},
        'source_hashes': {name: sha(source / name) for name in (
            'public/display_sketch.bin', 'cells.parquet', 'public/manifest.json', 'MAP_RASTERS.json')},
        'profile_sha256': profile_hash, 'region_sha256': region_hashes,
        'code_sha256': sha(Path(__file__)),
        'limitations': 'colour represents three display coordinates, not full-profile distance; opaque 500 m occupied cells have hard support boundaries; no interpolation or inferred coverage',
    }
    (dest / 'PERCEPTUAL_DISPLAY.json').write_text(json.dumps(receipt, indent=2))
    return receipt
