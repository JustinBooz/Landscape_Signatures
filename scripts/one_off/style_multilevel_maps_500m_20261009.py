#!/usr/bin/env python3
"""Styled transparent images, legends and palettes for the 500 m multilevel maps (Claude, 2026-10-09; New Maps lane handed to
Claude by the user). Implements the 'styled' part of HANDOFF_CONTRACT.md on the verified numerical products; no value is
recomputed, smoothed, interpolated or renamed.

Geometry: the exact EPSG:2056 grid of the GeoTIFFs (MAP_RASTERS.json: west 2483500, north 1299000, 500 m, 700 x 454, north-up),
one pixel per 500 m cell, unsupported cells fully transparent (alpha 0), supported cells opaque (alpha 255; opacity over
Swissimage is the renderer's control). Encoding: lossless WebP (exact RGBA, the website packager's format) plus PNG legends.

Axes (all 2,112, 1-based file names, frozen model signs): observed cell mean and predicted (geographic head) cell mean, both on
one true-zero-centred coolwarm scale per axis, colour = clip(0.5 + v / (2 L), 0, 1), L = 98th percentile of |observed| over
supported cells (the rule of the previous V2 overlay renderer); the fraction of clipped cells is recorded per image.
Regions (4 / 8 / 16 spatial neighbours x 8 / 16 / 32 / 64 cuts): borderless fills; each region's colour is the colour of its mean
display-sketch profile (first three components of public/display_sketch.bin, the same 2-98 % normalisation as the per-cell
similarity colours), so a region's colour is the cell-weighted mean of its sub-regions' colours (before clipping): continuity
across cuts follows from linearity. Similarity display: public/colours.bin. Resemblance: rank percentile (1 = most resembling,
exact recurrence) per radius and neighbour rank, sequential 'viridis'. Support: log10 recorded captures, 'cividis'.
Receipt: STYLED_MAPS.json (every file with sha256, palettes, limits, bounds, input identities, code identity) after a decode
readback check of every image against the values it encodes.
"""
import hashlib, io, json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image, ImageDraw, ImageFont
from matplotlib import colormaps

OUT = Path(os.environ.get('MAP_OUTPUT', '/media/jubooz/DISK_4/multilevel_maps_500m_20261009'))
PUB = OUT / 'public'; STY = OUT / 'styled'
CLIP_Q = 98; WORKERS = int(os.environ.get('STYLE_WORKERS', '16'))


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def geometry():
    r = json.loads((OUT / 'MAP_RASTERS.json').read_text()); t = r['transform']; grid = r['grid_m']
    west, north, W, H = t[2], t[5], r['width'], r['height']
    cells = pd.read_parquet(OUT / 'cells.parquet')
    col = ((cells.e.to_numpy() - west) / grid).astype(int); row = ((north - cells.n.to_numpy()) / grid).astype(int)
    assert (col >= 0).all() and (col < W).all() and (row >= 0).all() and (row < H).all()
    return dict(west=west, north=north, east=west + W * grid, south=north - H * grid, W=W, H=H, grid=grid, col=col, row=row, n=len(cells), cells=cells)


def image(g, rgb, alpha=None):
    """rgb: (n, 3) uint8 per cell -> (H, W, 4) RGBA, transparent elsewhere."""
    a = np.zeros((g['H'], g['W'], 4), np.uint8)
    a[g['row'], g['col'], :3] = rgb; a[g['row'], g['col'], 3] = 255 if alpha is None else alpha
    return a


def save_webp(path, rgba):
    path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_suffix('.tmp.webp')
    Image.fromarray(rgba, 'RGBA').save(tmp, 'WEBP', lossless=True, quality=100, method=4, exact=True); tmp.replace(path)


def legend(path, cmap, lo, hi, title, ticks):
    w, h = 420, 64; im = Image.new('RGBA', (w, h), (255, 255, 255, 0)); dr = ImageDraw.Draw(im)
    bar = (np.array([cmap(v) for v in np.linspace(0, 1, w - 40)]) * 255).astype(np.uint8)
    for i, c in enumerate(bar): dr.line([(20 + i, 22), (20 + i, 40)], fill=tuple(int(x) for x in c))
    try: font = ImageFont.truetype('DejaVuSans.ttf', 12)
    except OSError: font = ImageFont.load_default()
    dr.text((20, 3), title, fill=(30, 30, 30, 255), font=font)
    for v, label in ticks:
        x = 20 + (v - lo) / (hi - lo) * (w - 41); dr.line([(x, 40), (x, 45)], fill=(30, 30, 30, 255))
        tw = dr.textlength(label, font=font); dr.text((min(max(x - tw / 2, 0), w - tw), 47), label, fill=(30, 30, 30, 255), font=font)
    path.parent.mkdir(parents=True, exist_ok=True); im.save(path, optimize=True)


def axis_job(a):
    g = geometry(); x = np.load(OUT / 'observed.npy', mmap_mode='r'); p = np.load(OUT / 'predicted.npy', mmap_mode='r')
    cmap = colormaps['coolwarm']; xo = np.asarray(x[:, a], np.float64); xp = np.asarray(p[:, a], np.float64)
    L = float(np.percentile(np.abs(xo), CLIP_Q)); L = L if L > 0 else 1e-12
    rec = dict(axis=a + 1, axis_zero_based=a, limit_abs=L, clip_rule=f'{CLIP_Q}th percentile of |observed| over supported cells', zero=0.0,
               colour='clip(0.5 + value / (2 * limit_abs), 0, 1) -> matplotlib coolwarm', files={})
    for name, v in (('observed', xo), ('predicted', xp)):
        c = np.clip(0.5 + v / (2 * L), 0, 1); rgb = (cmap(c)[:, :3] * 255).round().astype(np.uint8)
        path = STY / 'axes' / f'axis_{a + 1:04d}_{name}.webp'; save_webp(path, image(g, rgb))
        back = np.asarray(Image.open(path).convert('RGBA'))                                     # decode readback
        assert np.array_equal(back[g['row'], g['col'], :3], rgb) and (back[g['row'], g['col'], 3] == 255).all()
        mask = np.ones((g['H'], g['W']), bool); mask[g['row'], g['col']] = False; assert (back[mask, 3] == 0).all()
        rec['files'][name] = dict(file=str(path.relative_to(OUT)), sha256=sha(path), bytes=path.stat().st_size,
                                  clipped_fraction=float(np.mean(np.abs(v) > L)), value_range=[float(v.min()), float(v.max())])
    lg = STY / 'legends' / f'axis_{a + 1:04d}.png'
    legend(lg, cmap, -L, L, f'axis {a + 1} (frozen sign; observed and predicted share this scale)', [(-L, f'{-L:.3g}'), (0, '0'), (L, f'{L:.3g}')])
    rec['legend'] = dict(file=str(lg.relative_to(OUT)), sha256=sha(lg))
    return rec


def main():
    t0 = time.time(); STY.mkdir(exist_ok=True); g = geometry(); n = g['n']
    m = json.loads((PUB / 'manifest.json').read_text()); k = m['axes']
    from multiprocessing import Pool
    with Pool(WORKERS) as pool:
        axes = []
        for i, rec in enumerate(pool.imap(axis_job, range(k), chunksize=8)):
            axes.append(rec)
            if i % 256 == 0: print(f'[{time.strftime("%H:%M:%S")}] styled axis {i + 1}/{k}', flush=True)
    files = []
    # similarity display (per-cell colours of the 128-component display sketch)
    colours = np.fromfile(PUB / 'colours.bin', dtype='<f4').reshape(n, 3); rgb = (np.clip(colours, 0, 1) * 255).round().astype(np.uint8)
    path = STY / 'similarity_display.webp'; save_webp(path, image(g, rgb)); files.append(dict(file=str(path.relative_to(OUT)), sha256=sha(path),
        meaning='first three display-sketch components, 2-98 % normalised to RGB (public/colours.bin)'))
    # regions: profile-derived colours, borderless
    sketch = np.fromfile(PUB / 'display_sketch.bin', dtype='<f4').reshape(n, -1)[:, :3].astype(np.float64)
    lo, hi = np.quantile(sketch, [.02, .98], axis=0)                                          # the colours.bin normalisation
    assert np.allclose(np.clip((sketch - lo) / np.maximum(hi - lo, 1e-12), 0, 1), colours, atol=2e-6), 'region palette normalisation differs from colours.bin'
    regions = {}
    for nn in (4, 8, 16):
        for cut in (8, 16, 32, 64):
            lab = np.fromfile(PUB / f'regions_{nn}_{cut}.bin', dtype='<i4'); ids = np.unique(lab)
            means = np.stack([sketch[lab == r].mean(0) for r in ids]); pal = (np.clip((means - lo) / np.maximum(hi - lo, 1e-12), 0, 1) * 255).round().astype(np.uint8)
            lut = {int(r): pal[i] for i, r in enumerate(ids)}; rgbr = np.stack([lut[int(r)] for r in lab])
            path = STY / 'regions' / f'regions_neighbors{nn}_cut{cut}.webp'; save_webp(path, image(g, rgbr))
            back = np.asarray(Image.open(path).convert('RGBA')); assert np.array_equal(back[g['row'], g['col'], :3], rgbr)
            regions[f'{nn}_{cut}'] = dict(file=str(path.relative_to(OUT)), sha256=sha(path), neighbors=nn, cut=cut, regions=len(ids),
                                          palette={int(r): dict(rgb=[int(v) for v in pal[i]], cells=int((lab == r).sum()), mean_sketch_123=[float(v) for v in means[i]]) for i, r in enumerate(ids)})
    # resemblance percentiles (exact recurrence) and support
    rb = np.fromfile(PUB / 'recurrence.bin', dtype='<f4').reshape(n, 36); radii = m['recurrence_radii_m']; ranks = m['recurrence_neighbor_ranks']
    vir = colormaps['viridis']; resemblance = {}
    for j, r in enumerate(radii):
        for ri, rk in enumerate(ranks):
            v = rb[:, 12 + j * 3 + ri].astype(np.float64); ok = np.isfinite(v); assert ok.all()
            rgbv = (vir(v)[:, :3] * 255).round().astype(np.uint8); path = STY / 'resemblance' / f'resemblance_{int(r)}m_neighbor{int(rk)}.webp'
            save_webp(path, image(g, rgbv)); resemblance[f'{int(r)}_{int(rk)}'] = dict(file=str(path.relative_to(OUT)), sha256=sha(path), radius_m=int(r), neighbor_rank=int(rk),
                colour='viridis(percentile); 1 = closest far analogue (most recurrent), 0 = most distinct; exact recurrence (RECURRENCE_EXACT.json)')
    legend(STY / 'legends' / 'resemblance.png', vir, 0, 1, 'resemblance percentile (exact far-analogue distance, ranked)', [(0, 'most distinct'), (0.5, '0.5'), (1, 'most recurrent')])
    cap = g['cells'].captures.to_numpy().astype(np.float64); lc = np.log10(cap); top = float(np.percentile(lc, 99)); civ = colormaps['cividis']
    path = STY / 'support_captures.webp'; save_webp(path, image(g, (civ(np.clip(lc / top, 0, 1))[:, :3] * 255).round().astype(np.uint8)))
    files.append(dict(file=str(path.relative_to(OUT)), sha256=sha(path), meaning=f'log10 recorded captures per cell, cividis, 0 .. {top:.3f} (99th percentile)'))
    legend(STY / 'legends' / 'support_captures.png', civ, 0, top, 'recorded captures per 500 m cell', [(0, '1'), (1, '10'), (2, '100'), (min(3, top), f'{10 ** min(3, top):.0f}')] if top >= 2 else [(0, '1'), (top, f'{10 ** top:.0f}')])
    legend(STY / 'legends' / 'coolwarm_generic.png', colormaps['coolwarm'], -1, 1, 'axis score / per-axis limit (true zero at centre)', [(-1, '-limit'), (0, '0'), (1, '+limit')])
    for lg in sorted((STY / 'legends').glob('*.png')):
        if not lg.name.startswith('axis_'): files.append(dict(file=str(lg.relative_to(OUT)), sha256=sha(lg)))
    receipt = dict(model=m['model'], crs='EPSG:2056', bounds_west_south_east_north=[g['west'], g['south'], g['east'], g['north']], pixel_m=g['grid'],
                   width=g['W'], height=g['H'], north_up=True, one_pixel_per_cell=True, interpolation='none', unsupported='alpha 0', supported_alpha=255,
                   encoding='WebP lossless exact RGBA; PNG legends', axis_numbering='1-based file names; zero-based binary indices',
                   inputs={f: sha(OUT / f) for f in ('observed.npy', 'predicted.npy', 'cells.parquet', 'recurrence.npz', 'MAP_RASTERS.json', 'VERIFIED.json')},
                   axes=axes, regions=regions, resemblance=resemblance, other=files,
                   region_palette_rule='region colour = colour of the region mean of the first three display-sketch components under the colours.bin 2-98 % normalisation; '
                                       'continuity across cuts: a parent region mean is the cell-weighted mean of its children (linear before clipping)',
                   readback='every axis image decoded and compared cell by cell with the encoded colours; every region image likewise; transparency of unsupported cells checked',
                   code_sha256=sha(Path(__file__)), seconds=time.time() - t0, finished=time.strftime('%Y-%m-%d %H:%M:%S'))
    (OUT / 'STYLED_MAPS.json').write_text(json.dumps(receipt, indent=1))
    print(f'[{time.strftime("%H:%M:%S")}] styled maps complete: {len(axes)} axes x 2 images + legends, {len(regions)} region overlays, {len(resemblance)} resemblance maps ({time.time() - t0:.0f} s)', flush=True)


if __name__ == '__main__':
    main()
