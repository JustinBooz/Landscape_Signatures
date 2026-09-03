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
LEVELS = [50 * 2 ** k for k in range(13)]                 # 50 m ... 204,800 m
C_BUDGET = math.sqrt(math.pi / 600_000)                   # voxel = R * C_BUDGET  ->  ~600k voxels per full disc
HARD_CAP = 750_000
SRC = {'points': 0, 'dsm05': 1, 'alti2': 2, 'glo30': 3}
SRC_NAMES = ['points', 'dsm05', 'alti2', 'glo30']

def level_voxel(R, source_spacing=0.2):
    return max(source_spacing, R * C_BUDGET)

def source_for(voxel):
    return 'points' if voxel <= 0.5 else 'dsm05' if voxel <= 2.0 else 'alti2' if voxel <= 30.0 else 'glo30'

class Rasters:
    def __init__(self):
        self.meta = json.load(open(RAS / 'rasters_meta.json'))
        self.arr = {k: np.load(RAS / f'{k}.npy', mmap_mode='r') for k in ('dsm05', 'alti2', 'glo30')}
    def sample(self, name, xs, ys):
        m = self.meta[name]; a = self.arr[name]
        c = ((xs - m['x0']) / m['res']).astype(np.int64); r = ((m['y_top'] - ys) / m['res']).astype(np.int64)
        ok = (c >= 0) & (r >= 0) & (c < m['n']) & (r < m['n'])
        out = np.full(len(xs), np.nan, np.float32); out[ok] = a[r[ok], c[ok]]
        return out
    def height_with_fallback(self, pref, xs, ys):
        """preferred raster, NaN filled from coarser ones; returns (z, src_code)."""
        order = ['dsm05', 'alti2', 'glo30']; order = order[order.index(pref):]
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
    k = np.floor(xyz / voxel).astype(np.int64)
    key = (k[:, 0] - k[:, 0].min()) * 4_000_003 + (k[:, 1] - k[:, 1].min()) * 2_003 + (k[:, 2] - k[:, 2].min())
    return int(np.unique(key).size)

def scene_cloud(x, y, R, block=None, rasters=None, source_spacing=0.2):
    """Returns dict(coord (N,3) float32 [x,y relative; z absolute], src (N,) uint8, meta). block = PointBlock for the returns."""
    voxel = level_voxel(R, source_spacing); src_name = source_for(voxel)
    if src_name == 'points':
        assert block is not None, 'returns requested but no PointBlock'
        vx, vy = x - block.X0, y - block.Y0
        idx = block.gather(vx, vy, R)
        coord = np.stack([block.x[idx] - vx, block.y[idx] - vy, block.z[idx]], 1).astype(np.float32)
        src = np.zeros(len(idx), np.uint8)
        n_vox = voxel_count(coord, voxel)
        while n_vox > HARD_CAP:                                   # hard cap: enlarge the voxel, never drop points
            voxel *= math.sqrt(n_vox / 600_000); n_vox = voxel_count(coord, voxel)
    else:
        gx, gy = disc_grid(R, voxel)
        z, src = rasters.height_with_fallback(src_name, gx + x, gy + y)
        ok = ~np.isnan(z); coord = np.stack([gx[ok], gy[ok], z[ok]], 1).astype(np.float32); src = src[ok]
        n_vox = int(ok.sum())                                      # grid spacing == voxel  ->  one point per voxel
    return dict(coord=coord, src=src, meta=dict(R=R, voxel=float(voxel), source=src_name, n_points=int(len(coord)), n_vox_est=n_vox,
                                                 src_mix={SRC_NAMES[i]: int((src == i).sum()) for i in range(4) if (src == i).any()}))

if __name__ == '__main__':          # CPU self-test on the pilot tile: one scene, every level
    import sys, time, pandas as pd
    sys.path.insert(0, str(ROOT)); from encode_scenes import PointBlock, BLOCK_X0, BLOCK_Y0
    sc = pd.read_parquet(ROOT / 'pilot' / 'out' / 'scenes.parquet'); row = sc.iloc[0]
    blk = PointBlock(2024); blk.X0, blk.Y0 = BLOCK_X0, BLOCK_Y0; ras = Rasters()
    print(f'scene {row.scene_id} at ({row.x:.0f}, {row.y:.0f}); C_BUDGET = {C_BUDGET:.5f}')
    print(' level      R      voxel   source   points   vox_est   src_mix                          t')
    for R in LEVELS:
        t = time.time(); c = scene_cloud(float(row.x), float(row.y), R, blk, ras); m = c['meta']
        print(f" {LEVELS.index(R):2d}  {R:8d}  {m['voxel']:8.2f}   {m['source']:6s}  {m['n_points']:8d}  {m['n_vox_est']:8d}   {str(m['src_mix']):32s} {time.time()-t:5.2f}s")
