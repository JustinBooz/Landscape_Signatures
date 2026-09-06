#!/usr/bin/env python
"""scene_cloud.py — point supply for any radius + the point budget (design §2A ladder; spec A+B, 2026-09-03).

For a scene position and a level radius R, returns a point set covering the disc of radius R:
  voxel(R) = max(source spacing, R * C_BUDGET), C_BUDGET fixed so a full disc gives ~600k voxels (the count that
  ran at 11 GB / 0.75 s); a hard cap of 750k voxels enlarges the voxel further — OOM is impossible by construction.
  Source by voxel: LiDAR returns (voxel <= 0.5 m) -> 0.5 m DSM (<= 2 m) -> 2 m DTM (<= 30 m) -> GLO-30 (beyond),
  rasters sampled at cell centres on a grid of spacing = voxel, NaN cells filled from the next coarser raster.
Each point: x, y (relative to the scene), z (absolute), src code {0 return, 1 dsm05, 2 alti2, 3 glo30}.
"""
import json, math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
RAS = ROOT / 'pilot' / 'out' / 'rasters'
LEVELS = [50 * 2 ** k for k in range(14)]                 # 50 m ... 409,600 m (L13 covers the true horizon)
BUDGET = 300_000                                          # adopted 2026-09-03 (was 600k): voxels per full disc; ~2x cheaper forwards
C_BUDGET = math.sqrt(math.pi / BUDGET)                    # voxel = R * C_BUDGET
HARD_CAP = int(BUDGET * 1.25)
SRC = {'points': 0, 'dsm05': 1, 'alti2': 2, 'glo30': 3, 'dsm2': 4}
SRC_NAMES = ['points', 'dsm05', 'alti2', 'glo30', 'dsm2']

def level_voxel(R, source_spacing=0.2, budget=None):
    c = C_BUDGET if budget is None else math.sqrt(math.pi / budget)
    return max(source_spacing, R * c)

POINTS_MAX_R = 400.0     # 2026-09-04 raster-product redesign: every window whose radius the 3x3 tile block serves is cut from RETURNS
                         # (W1-W3: 0.32 / 0.65 / 1.3 m voxels keep the multi-return vertical structure a surface raster lacks);
                         # beyond that ONE national 2 m DSM (aggregated from the 0.5 m swissSURFACE3D raster, ~77 GB) serves voxels <= 30 m,
                         # GLO-30 (national mosaic, done) beyond. No per-region mosaics, no national 0.5 m product, no DTM needed by the encoder.
def source_for(voxel, R=None):
    if R is not None and R <= POINTS_MAX_R: return 'points'
    if R is None and voxel <= 0.5: return 'points'
    return 'dsm2' if voxel <= 30.0 else 'glo30'

GLO_NAT = ROOT / 'pilot' / 'data' / 'glo30_national'

class Rasters:
    """per-site 0.5 m DSM + 2 m DTM mosaics; GLO-30 from the NATIONAL mosaic (CH + 410 km) when present, else the site's own."""
    def __init__(self, tile=(2559, 1142)):
        tile = tuple(tile); ras = RAS if tile == (2559, 1142) else RAS.parent / f'rasters_{tile[0]}-{tile[1]}'
        self.meta = json.load(open(ras / 'rasters_meta.json'))
        self.arr = {k: np.load(ras / f'{k}.npy', mmap_mode='r') for k in ('dsm05', 'alti2') if (ras / f'{k}.npy').exists()}
        DSM2 = ROOT / 'pilot' / 'data' / 'dsm2_national'
        if (DSM2 / 'dsm2_national_meta.json').exists():                    # the national 2 m DSM product (Euler-built) when present
            gm = json.load(open(DSM2 / 'dsm2_national_meta.json'))
            self.meta['dsm2'] = dict(x0=gm['x0'], y_top=gm['y_top'], res=gm['res'], n_x=gm['n_x'], n_y=gm['n_y'], nodata=gm.get('nodata', -32768), scale=gm.get('scale'), offset=gm.get('offset'))
            self.arr['dsm2'] = np.load(DSM2 / gm['file'], mmap_mode='r'); self.dsm2_source = 'national'
        else:
            self.dsm2_source = 'site-fallback (dsm05 -> alti2)'
        if (GLO_NAT / 'glo30_national_meta.json').exists():
            gm = json.load(open(GLO_NAT / 'glo30_national_meta.json'))
            self.meta['glo30'] = dict(x0=gm['x0'], y_top=gm['y_top'], res=gm['res'], n_x=gm['n_x'], n_y=gm['n_y'], nodata=gm['nodata'])
            self.arr['glo30'] = np.load(GLO_NAT / 'glo30_national_lv95_30m_int16.npy', mmap_mode='r'); self.glo_source = 'national'
        else:
            assert self.meta.get('glo30'), 'no GLO-30 mosaic for this site and no national mosaic'
            self.arr['glo30'] = np.load(ras / 'glo30.npy', mmap_mode='r'); self.glo_source = 'site'
    def sample(self, name, xs, ys):
        m = self.meta[name]; a = self.arr[name]
        nx, ny = m.get('n_x', m.get('n')), m.get('n_y', m.get('n'))
        c = ((xs - m['x0']) / m['res']).astype(np.int64); r = ((m['y_top'] - ys) / m['res']).astype(np.int64)
        ok = (c >= 0) & (r >= 0) & (c < nx) & (r < ny)
        out = np.full(len(xs), np.nan, np.float32); v = a[r[ok], c[ok]].astype(np.float32)
        if 'nodata' in m: v[v == m['nodata']] = np.nan
        if m.get('scale'): v = v * m['scale'] + (m.get('offset') or 0.0)            # uint16 decimetre products (dsm2)
        out[ok] = v
        return out
    def height_with_fallback(self, pref, xs, ys):
        """preferred raster, NaN filled from coarser ones; returns (z, src_code)."""
        full = ['dsm2', 'dsm05', 'alti2', 'glo30']
        if pref == 'dsm2' and 'dsm2' not in self.arr: pref = 'dsm05' if 'dsm05' in self.arr else 'alti2'
        order = [n for n in full[full.index(pref):] if n in self.arr]
        z = np.full(len(xs), np.nan, np.float32); src = np.full(len(xs), 255, np.uint8)
        for nm in order:
            need = np.isnan(z)
            if not need.any(): break
            v = self.sample(nm, xs[need], ys[need]); got = ~np.isnan(v)
            idx = np.flatnonzero(need)[got]; z[idx] = v[got]; src[idx] = SRC[nm]
        return z, src

def disc_grid(R, voxel, rng=None):
    """cell-centre grid of spacing `voxel` inside the disc of radius R (centred on 0,0); optional half-cell jitter."""
    n = int(math.ceil(2 * R / voxel))
    ax = (np.arange(n) - (n - 1) / 2) * voxel
    gx, gy = np.meshgrid(ax, ax, indexing='xy'); gx = gx.ravel(); gy = gy.ravel()
    keep = gx * gx + gy * gy <= R * R
    return gx[keep].astype(np.float32), gy[keep].astype(np.float32)

def voxel_count(xyz, voxel):
    if len(xyz) == 0: return 0
    k = np.floor(xyz / voxel).astype(np.int64)
    key = (k[:, 0] - k[:, 0].min()) * 4_000_003 + (k[:, 1] - k[:, 1].min()) * 2_003 + (k[:, 2] - k[:, 2].min())
    return int(np.unique(key).size)

def scene_cloud(x, y, R, block=None, rasters=None, source_spacing=0.2, budget=None):
    """Returns dict(coord (N,3) float32 [x,y relative; z absolute], src (N,) uint8, meta). block = PointBlock for the returns."""
    budget = BUDGET if budget is None else budget; cap = int(budget * 1.25)
    voxel = level_voxel(R, source_spacing, budget); src_name = source_for(voxel, R)
    if src_name == 'points':
        assert block is not None, 'returns requested but no PointBlock'
        vx, vy = x - block.X0, y - block.Y0
        idx = block.gather(vx, vy, R)
        coord = np.stack([block.x[idx] - vx, block.y[idx] - vy, block.z[idx]], 1).astype(np.float32)
        src = np.zeros(len(idx), np.uint8)
        n_vox = voxel_count(coord, voxel)
        while n_vox > cap:                                        # hard cap: enlarge the voxel, never drop points
            voxel *= math.sqrt(n_vox / budget); n_vox = voxel_count(coord, voxel)
    else:
        gx, gy = disc_grid(R, voxel)
        z, src = rasters.height_with_fallback(src_name, gx + x, gy + y)
        ok = ~np.isnan(z); coord = np.stack([gx[ok], gy[ok], z[ok]], 1).astype(np.float32); src = src[ok]
        n_vox = int(ok.sum())                                      # grid spacing == voxel  ->  one point per voxel
    return dict(coord=coord, src=src, meta=dict(R=R, voxel=float(voxel), budget=int(budget), source=src_name, n_points=int(len(coord)), n_vox_est=n_vox,
                                                 src_mix={SRC_NAMES[i]: int((src == i).sum()) for i in range(len(SRC_NAMES)) if (src == i).any()}))

if __name__ == '__main__':          # CPU self-test on the pilot tile: one scene, every level
    import sys, time, pandas as pd
    sys.path.insert(0, str(ROOT)); from encode_scenes import PointBlock, BLOCK_X0, BLOCK_Y0
    sc = pd.read_parquet(ROOT / 'pilot' / 'out' / 'scenes.parquet'); row = sc.iloc[0]
    blk = PointBlock(2024); ras = Rasters()
    print(f'scene {row.scene_id} at ({row.x:.0f}, {row.y:.0f}); C_BUDGET = {C_BUDGET:.5f}')
    print(' level      R      voxel   source   points   vox_est   src_mix                          t')
    for R in LEVELS:
        t = time.time(); c = scene_cloud(float(row.x), float(row.y), R, blk, ras); m = c['meta']
        print(f" {LEVELS.index(R):2d}  {R:8d}  {m['voxel']:8.2f}   {m['source']:6s}  {m['n_points']:8d}  {m['n_vox_est']:8d}   {str(m['src_mix']):32s} {time.time()-t:5.2f}s")
