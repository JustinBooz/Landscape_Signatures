#!/usr/bin/env python
"""render_pano.py — stage-0 pilot renderer: the distribution panorama record for every scene of one km tile.

Implements draft §2 with the §2.2 resolution law (constant angular sampling):
  * angular record: 72 az (5°, north-anchored, clockwise) x 16 el bins (asymmetric edges densified at the horizon);
    micro-grid 0.1° x 0.1° underneath (3600 x 1800) for solid-angle weighting, sky/no-data and the horizon profile.
  * source ladder by s*(r) = beta * r * tan(dtheta_h), dtheta_h = 0.1° (the finest consumer, the horizon profile):
      points (full density, both LiDAR cycles)  r <  R_P
      dsm05  (swissSURFACE3D raster 0.5 m)      R_P <= r < 0.5/(beta tan)   ~ 286 m .. 1.15 km
      alti2  (swissALTI3D 2 m DTM)              ..  < 2/(beta tan)          ~ 1.15 .. 17.2 km
      glo30  (Copernicus GLO-30 DSM)            ..  to R_MAX (true-horizon planning radius)
    NaN at the chosen level falls back to the next coarser level (lake / cross-border), recorded as provenance.
  * per bin, two distributions of log2(depth) on a 500-bin axis (log2 d in [-2, 18], 0.04 = 2.8 % depth):
      view_hist : solid-angle weighted — every 0.1° micro-bin's solid angle is split equally among the samples of
                  one surface *layer* in it (points: all returns in the micro-bin; sweep: one monotone run of the
                  terrain profile) so layers stack: total weight / bin solid angle = depth complexity (>= 1 possible)
      ret_hist  : return-count weighted (points only) — the literal "distance distribution of returns"
  * curvature + refraction: el = atan2(dz - r^2 / (2 R_eff), r), R_eff = R / (1 - k), k = 0.13
  * far-field sweep: geometric range steps (1 + gamma), constant angular step along the ray; profile runs are
    rasterised across skipped micro-bins (log-linear depth), so steep faces are not under-counted.
  * measurands emitted: timings per regime, points processed, horizon from each source in the 1.15–3 km overlap band
    (dsm05 vs alti2 — the DTM-vs-DSM bias), measured cloud spacing s0 at the viewpoint, embeddedness.
  * optional LoD arm (--lod-beta): importance-weighted thinning p_keep = min(1, (s0 / (beta r tan 5°))^2), w = 1/p —
    certifies that thinning is a computational device, not a change of record (draft §12 item 12).
CPU only (numpy + numba). Resumable per chunk.
"""
import argparse, json, math, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
import numba as nb
from numba import njit

ROOT = Path(__file__).resolve().parent
DATA, OUT = ROOT / 'data', ROOT / 'out'
RAS = OUT / 'rasters'
TILE = (2559, 1142)
BLOCK_X0, BLOCK_Y0 = (TILE[0] - 1) * 1000, (TILE[1] - 1) * 1000     # 3x3 km point block origin
NAZ, NEL = 72, 16
EL_EDGES = np.array([-90, -45, -25, -15, -10, -6, -3, -1, 0, 1, 3, 6, 10, 15, 25, 45, 90], np.float64)
MAZ, MEL = 3600, 1800                      # micro grid 0.1°
DLOG0, DLOGW, ND = -2.0, 0.04, 500         # depth axis: log2 d in [-2, 18]
R_EARTH, K_REFR = 6371000.0, 0.13
R_EFF = R_EARTH / (1 - K_REFR)
DEG = math.pi / 180.0
DTH_H = 0.1 * DEG                          # horizon consumer bin
DTH_P = 5.0 * DEG                          # panorama consumer bin
CLASS_GROUPS = {2: 0, 3: 1, 6: 2, 9: 3, 17: 4, 14: 5, 15: 5, 26: 6, 27: 7, 1: 8}   # 9 = other; noise 7/18 excluded
CLASS_NAMES = ['ground', 'vegetation', 'building_roof', 'water', 'bridge', 'wire_tower', 'facade26', 'ext27', 'unclassified', 'other']  # 26 = façades (2024 schema; pilot-measured)
NG = 10
LEVELS = ['points', 'dsm05', 'alti2', 'glo30']

# ----------------------------------------------------------------------------- helpers
def micro_omega():
    el = (np.arange(MEL) + 0.5) * 0.1 - 90.0
    return (0.1 * DEG) ** 2 * np.cos(el * DEG)          # steradian per micro-bin, by el row

def coarse_el_of_micro():
    el = (np.arange(MEL) + 0.5) * 0.1 - 90.0
    return np.clip(np.searchsorted(EL_EDGES, el, side='right') - 1, 0, NEL - 1).astype(np.int32)

OMEGA = micro_omega()
CEL_OF_MICRO = coarse_el_of_micro()
BIN_OMEGA = np.zeros((NAZ, NEL))
for j in range(NEL):
    BIN_OMEGA[:, j] = 50 * (0.1 * DEG) * (np.sin(EL_EDGES[j + 1] * DEG) - np.sin(EL_EDGES[j] * DEG))  # exact per coarse bin
NBLK_IN_BIN = np.zeros(NAZ * NEL, np.float64)     # number of 0.5° blocks per coarse bin (10 az blocks x el extent / 0.5°)
for j in range(NEL):
    NBLK_IN_BIN[j::NEL] = 10 * (EL_EDGES[j + 1] - EL_EDGES[j]) / 0.5
BIN_OMEGA_FLAT = BIN_OMEGA.reshape(-1).copy()
EL_LO_MICRO = np.array([int(round((EL_EDGES[j] + 90) * 10)) for j in range(NEL)], np.int32)
EL_HI_MICRO = np.array([int(round((EL_EDGES[j + 1] + 90) * 10)) for j in range(NEL)], np.int32)

# ----------------------------------------------------------------------------- point cloud block
class PointBlock:
    """All points of the 3x3 tile block for one cycle, sorted into 20 m cells for radius gathers."""
    CELL = 20.0

    def __init__(self, cycle):
        import laspy
        xs, ys, zs, cl, rn, nr, sy = [], [], [], [], [], [], []
        files = sorted((DATA / 'surface3d').glob(f'swisssurface3d_{cycle}_*'))
        for f in files:
            las = laspy.read(f)
            xs.append((np.asarray(las.x) - BLOCK_X0).astype(np.float32)); ys.append((np.asarray(las.y) - BLOCK_Y0).astype(np.float32))
            zs.append(np.asarray(las.z).astype(np.float32)); cl.append(np.asarray(las.classification).astype(np.uint8))
            rn.append(np.asarray(las.return_number).astype(np.uint8)); nr.append(np.asarray(las.number_of_returns).astype(np.uint8))
            try:
                sy.append(np.asarray(las.synthetic).astype(np.uint8))
            except Exception:
                sy.append(np.zeros(len(las.points), np.uint8))
        x = np.concatenate(xs); y = np.concatenate(ys); z = np.concatenate(zs)
        cls = np.concatenate(cl); rn = np.concatenate(rn); nr = np.concatenate(nr); syn = np.concatenate(sy)
        keep = (cls != 7) & (cls != 18)                        # LAS noise classes excluded from ALL statistics (§2.4)
        x, y, z, cls, rn, nr, syn = x[keep], y[keep], z[keep], cls[keep], rn[keep], nr[keep], syn[keep]
        grp = np.full(len(cls), NG - 1, np.uint8)
        for c, g in CLASS_GROUPS.items():
            grp[cls == c] = g
        self.nc = int(math.ceil(3000 / self.CELL))
        cx = np.clip((x / self.CELL).astype(np.int32), 0, self.nc - 1); cy = np.clip((y / self.CELL).astype(np.int32), 0, self.nc - 1)
        key = cy.astype(np.int64) * self.nc + cx
        order = np.argsort(key, kind='stable')
        self.x, self.y, self.z = x[order], y[order], z[order]
        self.grp, self.rn, self.nr, self.syn = grp[order], rn[order], nr[order], syn[order]
        counts = np.bincount(key[order], minlength=self.nc * self.nc)
        self.start = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        self.n = len(x); self.cycle = cycle
        self.files = [f.name for f in files]
        # density map (points per m^2 per cell) for the measured spacing s0
        self.cell_density = counts.reshape(self.nc, self.nc) / (self.CELL ** 2)

    def gather(self, vx, vy, r):
        """indices (slices concatenated) of all points within the square of half-width r around (vx, vy) [block coords]."""
        cx0 = max(0, int((vx - r) / self.CELL)); cx1 = min(self.nc - 1, int((vx + r) / self.CELL))
        cy0 = max(0, int((vy - r) / self.CELL)); cy1 = min(self.nc - 1, int((vy + r) / self.CELL))
        parts = []
        for cy in range(cy0, cy1 + 1):
            a = self.start[cy * self.nc + cx0]; b = self.start[cy * self.nc + cx1 + 1]
            if b > a:
                parts.append(np.arange(a, b))
        return np.concatenate(parts) if parts else np.zeros(0, np.int64)

    def local_spacing(self, vx, vy, r=50.0):
        cx0 = max(0, int((vx - r) / self.CELL)); cx1 = min(self.nc - 1, int((vx + r) / self.CELL))
        cy0 = max(0, int((vy - r) / self.CELL)); cy1 = min(self.nc - 1, int((vy + r) / self.CELL))
        d = self.cell_density[cy0:cy1 + 1, cx0:cx1 + 1]
        d = d[d > 0.5]
        return float(1.0 / math.sqrt(d.mean())) if d.size else float('nan')

# ----------------------------------------------------------------------------- numba kernels
@njit(cache=True)
def _pts_pass1(x, y, z, idx, vx, vy, vz, rp, r_eff, deg, azi_out, eli_out, db_out, d3_out, micro_count, blk_count, bin_count,
               cel_of_micro, dmin, blk_min, bin_min, keep_mask):
    """per point: az/el/depth bins; counts at three angular scales (0.1° micro, 0.5° block, coarse bin);
    per-micro-bin minimum depth (the first / visible layer). returns n kept."""
    n = 0
    rp2 = rp * rp
    for k in range(idx.shape[0]):
        i = idx[k]
        dx = x[i] - vx; dy = y[i] - vy
        dh2 = dx * dx + dy * dy
        if dh2 > rp2:
            keep_mask[k] = 0; continue
        dz = z[i] - vz
        dh = math.sqrt(dh2)
        d3 = math.sqrt(dh2 + dz * dz)
        if d3 < 0.25:
            keep_mask[k] = 0; continue
        az = math.atan2(dx, dy) / deg
        if az < 0: az += 360.0
        el = math.atan2(dz - dh2 / (2.0 * r_eff), dh) / deg
        a = int(az * 10.0)
        if a >= 3600: a = 3599
        e = int((el + 90.0) * 10.0)
        if e >= 1800: e = 1799
        if e < 0: e = 0
        db = int((math.log2(d3) + 2.0) / 0.04)
        if db < 0: db = 0
        if db >= 500: db = 499
        azi_out[k] = a; eli_out[k] = e; db_out[k] = db; d3_out[k] = d3
        m = a * 1800 + e
        micro_count[m] += 1
        bb = (a // 5) * 360 + e // 5; cc = (a // 50) * 16 + cel_of_micro[e]
        blk_count[bb] += 1
        bin_count[cc] += 1
        if d3 < dmin[m]: dmin[m] = d3
        if d3 < blk_min[bb]: blk_min[bb] = d3
        if d3 < bin_min[cc]: bin_min[cc] = d3
        keep_mask[k] = 1
        n += 1
    return n

@njit(cache=True)
def _pts_pass2(idx, keep_mask, azi, eli, db, d3, grp, rn, nr, syn, wimp, omega, cel_of_micro, micro_count, blk_count, bin_count,
               nblk_in_bin, bin_omega_flat, el_lo_micro, el_hi_micro, view_hist, ret_hist, cls_cnt, n_first, n_last, n_single, n_syn, prov_pts, hmax, hr, cover, scale_w):
    """Solid-angle weight per return = the finest angular scale that is adequately sampled (adaptive bandwidth):
         micro (0.1°)   if its 0.5° block holds >= 25 returns (>= 1 per micro-bin)  -> omega_micro / n_micro
         block (0.5°)   elif the coarse bin holds >= 1 return per block on average  -> omega_block / n_block
         bin (coarse)   else                                                        -> omega_bin / n_bin
       so a sparsely sampled continuous surface (near field: sensor spacing coarser than the grid) still carries its
       full solid angle, while dense multi-return regions keep the per-direction layer semantics.
       wimp multiplies COUNT channels only (ret_hist, classes, return types) — solid-angle weights self-normalise."""
    for k in range(idx.shape[0]):
        if keep_mask[k] == 0: continue
        i = idx[k]
        a = azi[k]; e = eli[k]; d = db[k]
        c = (a // 50) * 16 + cel_of_micro[e]
        b = (a // 5) * 360 + e // 5
        nb = blk_count[b]
        if nb >= 25:
            w = omega[e] / micro_count[a * 1800 + e]; scale_w[c, 0] += w
        elif bin_count[c] >= nblk_in_bin[c]:
            w = 25.0 * omega[e] / nb; scale_w[c, 1] += w
        else:
            w = bin_omega_flat[c] / bin_count[c]; scale_w[c, 2] += w
        wi = wimp[k]
        view_hist[c, d] += w
        ret_hist[c, d] += wi
        prov_pts[c] += w
        cls_cnt[c, grp[i]] += wi
        if rn[i] == 1: n_first[c] += wi
        if rn[i] == nr[i]: n_last[c] += wi
        if nr[i] == 1: n_single[c] += wi
        if syn[i] != 0: n_syn[c] += wi
        cover[a * 1800 + e] = 1
        el = (e + 0.5) * 0.1 - 90.0
        if el > hmax[a]:
            hmax[a] = el; hr[a] = d3[k]
    # coverage at the scale that is sampled (continuous-surface assumption of the near field, same hierarchy as the weights):
    # a 0.5° block with any return is covered; a coarse bin sampled below one return per block is covered as a whole
    for b in range(720 * 360):
        if blk_count[b] > 0:
            a0 = (b // 360) * 5; e0 = (b % 360) * 5
            for da in range(5):
                for de in range(5):
                    cover[(a0 + da) * 1800 + e0 + de] = 1
    for c in range(72 * 16):
        if bin_count[c] > 0 and bin_count[c] < nblk_in_bin[c]:
            ca = c // 16; ce = c % 16
            for a in range(ca * 50, ca * 50 + 50):
                for e in range(el_lo_micro[ce], el_hi_micro[ce]):
                    cover[a * 1800 + e] = 1

@njit(cache=True)
def _fill_dmin(dmin, micro_count, blk_count, blk_min, bin_count, bin_min, nblk_in_bin, cel_of_micro):
    """first-layer depth for micro-bins without a return, at the finest sampled scale (block 0.5°, else sparse bin);
    the sweep's own minimum (>= R_P) is kept where it is nearer (it never is for real near-field points)."""
    for a in range(3600):
        for e in range(1800):
            m = a * 1800 + e
            if micro_count[m] > 0: continue
            b = (a // 5) * 360 + e // 5
            if blk_count[b] > 0:
                if blk_min[b] < dmin[m]: dmin[m] = blk_min[b]
            else:
                c = (a // 50) * 16 + cel_of_micro[e]
                if bin_count[c] > 0 and bin_count[c] < nblk_in_bin[c]:
                    if bin_min[c] < dmin[m]: dmin[m] = bin_min[c]

@njit(cache=True)
def _vis_hist(dmin, omega, cel_of_micro, vis):
    """first-layer (visible-surface) depth distribution per coarse bin: min depth per micro-bin, solid-angle weighted."""
    for a in range(3600):
        for e in range(1800):
            d = dmin[a * 1800 + e]
            if d < 1e30:
                db = int((math.log2(d) + 2.0) / 0.04)
                if db < 0: db = 0
                if db >= 500: db = 499
                vis[(a // 50) * 16 + cel_of_micro[e], db] += omega[e]

@njit(cache=True)
def _lookup(arr, x0, ytop, res, n, x, y):
    c = int((x - x0) / res); r = int((ytop - y) / res)
    if c < 0 or r < 0 or c >= n or r >= n:
        return np.nan
    return arr[r, c]

@njit(cache=True)
def _sweep(vx, vy, vz, rp, rmax, gamma, r_eff, deg,
           dsm, dsm_x0, dsm_yt, dsm_res, dsm_n, a2, a2_x0, a2_yt, a2_res, a2_n, g30, g_x0, g_yt, g_res, g_n,
           r_lvl2, r_lvl30, band_lo, band_hi, omega, cel_of_micro,
           view_hist, prov, hmax, hr, hsrc, band_dsm, band_dtm, cover, run_db, dmin, stats):
    """3600 rays; geometric range steps; ladder + fallback; layer runs; horizon + band maxima. stats: [n_samples, n_nodata]"""
    nsamp = 0; nnod = 0
    for a in range(3600):
        az = (a + 0.5) * 0.1 * deg
        sx = math.sin(az); cy_ = math.cos(az)
        r = rp
        prev_e = -1; prev_db = 0; prev_lvl = 0; run_len = 0
        while r < rmax:
            x = vx + r * sx; y = vy + r * cy_
            # ladder: coarsest sufficient level; fall back coarser on NaN
            lvl = 1
            h = np.nan
            if r < r_lvl2:
                h = _lookup(dsm, dsm_x0, dsm_yt, dsm_res, dsm_n, x, y); lvl = 1
                if h != h:
                    h = _lookup(a2, a2_x0, a2_yt, a2_res, a2_n, x, y); lvl = 2
            elif r < r_lvl30:
                h = _lookup(a2, a2_x0, a2_yt, a2_res, a2_n, x, y); lvl = 2
            if h != h:
                h = _lookup(g30, g_x0, g_yt, g_res, g_n, x, y); lvl = 3
            nsamp += 1
            if h != h:
                nnod += 1
                r *= (1.0 + gamma); continue
            dz = h - vz
            el = math.atan2(dz - r * r / (2.0 * r_eff), r) / deg
            e = int((el + 90.0) * 10.0)
            if e >= 1800: e = 1799
            if e < 0: e = 0
            d3 = math.sqrt(r * r + dz * dz)
            db = int((math.log2(d3) + 2.0) / 0.04)
            if db < 0: db = 0
            if db >= 500: db = 499
            if el > hmax[a]:
                hmax[a] = el; hr[a] = d3; hsrc[a] = lvl
            if d3 < dmin[a * 1800 + e]: dmin[a * 1800 + e] = d3
            if r >= band_lo and r < band_hi:
                if el > band_dtm[a]: band_dtm[a] = el
                hd = _lookup(dsm, dsm_x0, dsm_yt, dsm_res, dsm_n, x, y)
                if hd == hd:
                    eld = math.atan2(hd - vz - r * r / (2.0 * r_eff), r) / deg
                    if eld > band_dsm[a]: band_dsm[a] = eld
            if e == prev_e:
                run_db[run_len] = db; run_len += 1
            else:
                # flush previous run: one layer, its micro-bin solid angle split equally
                if run_len > 0:
                    c = (a // 50) * 16 + cel_of_micro[prev_e]
                    w = omega[prev_e] / run_len
                    for q in range(run_len):
                        view_hist[c, run_db[q]] += w
                    prov[c, prev_lvl] += omega[prev_e]
                    cover[a * 1800 + prev_e] = 1
                    # rasterise the profile across skipped micro-bins (log-linear depth)
                    step = 1 if e > prev_e else -1
                    gap = abs(e - prev_e)
                    if gap > 1:
                        for j in range(1, gap):
                            ej = prev_e + step * j
                            dbj = prev_db + int(round((db - prev_db) * j / gap))
                            cj = (a // 50) * 16 + cel_of_micro[ej]
                            view_hist[cj, dbj] += omega[ej]
                            prov[cj, lvl] += omega[ej]
                            cover[a * 1800 + ej] = 1
                            dj = 2.0 ** (dbj * 0.04 - 2.0)
                            if dj < dmin[a * 1800 + ej]: dmin[a * 1800 + ej] = dj
                run_len = 1; run_db[0] = db; prev_e = e; prev_lvl = lvl
            prev_db = db
            r *= (1.0 + gamma)
        if run_len > 0:
            c = (a // 50) * 16 + cel_of_micro[prev_e]
            w = omega[prev_e] / run_len
            for q in range(run_len):
                view_hist[c, run_db[q]] += w
            prov[c, prev_lvl] += omega[prev_e]
            cover[a * 1800 + prev_e] = 1
    stats[0] = nsamp; stats[1] = nnod

@njit(cache=True)
def _sky_nodata(hmax, cover, el_edges, deg, sky, nodata, below):
    """per coarse bin: sky fraction (above the horizon), no-data fraction of the below-horizon part, below-horizon fraction."""
    for ca in range(72):
        for ce in range(16):
            lo = el_edges[ce]; hi = el_edges[ce + 1]
            tot = 0.0; s = 0.0; nod = 0.0; bel = 0.0
            for a in range(ca * 50, ca * 50 + 50):
                h = hmax[a]
                tot += math.sin(hi * deg) - math.sin(lo * deg)
                if h < hi:
                    s += math.sin(hi * deg) - math.sin(max(lo, h) * deg)
                # below-horizon micro rows in this bin
                e0 = int((lo + 90.0) * 10.0); e1 = int((hi + 90.0) * 10.0)
                if e1 > 1800: e1 = 1800
                for e in range(e0, e1):
                    el = (e + 0.5) * 0.1 - 90.0
                    if el < h:
                        om = math.cos(el * deg) * 0.1 * deg
                        bel += om
                        if cover[a * 1800 + e] == 0:
                            nod += om
            sky[ca, ce] = s / tot if tot > 0 else 0.0
            nodata[ca, ce] = nod / bel if bel > 0 else 0.0
            below[ca, ce] = bel / (50 * (math.sin(hi * deg) - math.sin(lo * deg)))

# ----------------------------------------------------------------------------- rasters
class Level:
    def __init__(self, name, meta):
        self.name = name; self.arr = np.load(RAS / f'{name}.npy', mmap_mode='r')
        self.x0, self.yt, self.res, self.n = float(meta['x0']), float(meta['y_top']), float(meta['res']), int(meta['n'])
    def at(self, x, y):
        return _lookup(self.arr, self.x0, self.yt, self.res, self.n, x, y)

# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cycles', default='2018,2024'); ap.add_argument('--rp', type=float, default=300.0)
    ap.add_argument('--rmax', type=float, default=250000.0); ap.add_argument('--gamma', type=float, default=0.001)
    ap.add_argument('--beta', type=float, default=1.0); ap.add_argument('--chunk', type=int, default=100)
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--lod-betas', default=''); ap.add_argument('--lod-n', type=int, default=100)
    ap.add_argument('--worker', type=int, default=0); ap.add_argument('--nworkers', type=int, default=1)
    ap.add_argument('--tag', default='main')
    args = ap.parse_args()
    cycles = [int(c) for c in args.cycles.split(',')]
    rec_dir = OUT / f'records_{args.tag}'; rec_dir.mkdir(parents=True, exist_ok=True)
    rmeta = json.load(open(RAS / 'rasters_meta.json'))
    dsm, a2, g30, a05 = Level('dsm05', rmeta['dsm05']), Level('alti2', rmeta['alti2']), Level('glo30', rmeta['glo30']), Level('alti05', rmeta['alti05'])
    tanh = math.tan(DTH_H)
    r_lvl2 = 0.5 / (args.beta * tanh); r_lvl30 = 2.0 / (args.beta * tanh)      # ladder thresholds (§2.2, delta-theta = 0.1°)
    band_lo, band_hi = r_lvl2, 3000.0
    if band_lo < args.rp: band_lo = args.rp
    sc = pd.read_parquet(OUT / 'scenes.parquet')
    rng = np.random.default_rng(args.seed); order = rng.permutation(len(sc))
    if args.limit: order = order[:args.limit]
    blocks = {c: PointBlock(c) for c in cycles}
    for c, b in blocks.items(): print(f'cycle {c}: {b.n:,} points from {len(b.files)} tiles', flush=True)
    meta = {'tile': TILE, 'cycles': cycles, 'rp': args.rp, 'rmax': args.rmax, 'gamma': args.gamma, 'beta': args.beta,
            'ladder_m': {'dsm05_until': r_lvl2, 'alti2_until': r_lvl30, 'glo30_until': args.rmax}, 'band_overlap_m': [band_lo, band_hi],
            'el_edges': EL_EDGES.tolist(), 'naz': NAZ, 'nel': NEL, 'micro_deg': 0.1, 'depth_axis': {'log2_min': DLOG0, 'width': DLOGW, 'n': ND},
            'r_eff_m': R_EFF, 'k_refraction': K_REFR, 'class_groups': CLASS_GROUPS, 'class_names': CLASS_NAMES, 'levels': LEVELS,
            'lod_betas': args.lod_betas, 'lod_n': args.lod_n, 'weighting': 'adaptive-bandwidth solid angle (micro 0.1° / block 0.5° / bin)', 'order_seed': args.seed, 'n_scenes_total': int(len(sc)),
            'point_files': {c: b.files for c, b in blocks.items()}, 'bin_omega_sr': BIN_OMEGA.tolist(), 'started': time.strftime('%Y-%m-%d %H:%M:%S')}
    json.dump(meta, open(rec_dir / 'render_meta.json', 'w'), indent=1)
    nC = len(cycles); NB = NAZ * NEL
    micro_count = np.zeros(MAZ * MEL, np.int32); cover = np.zeros(MAZ * MEL, np.uint8); run_db = np.zeros(200000, np.int32)
    blk_count = np.zeros(720 * 360, np.int32); bin_count = np.zeros(NB, np.int32); dmin = np.zeros(MAZ * MEL, np.float32)
    blk_min = np.zeros(720 * 360, np.float32); bin_min = np.zeros(NB, np.float32)
    lod_betas = [float(b) for b in args.lod_betas.split(',')] if args.lod_betas else []
    chunk_ids = list(range(0, len(order), args.chunk))
    t_all = time.time()
    for ci, s0i in enumerate(chunk_ids):
        fpath = rec_dir / f'chunk_{ci:04d}.npz'
        if fpath.exists() or (ci % args.nworkers) != args.worker:
            continue
        ids = order[s0i:s0i + args.chunk]; n = len(ids)
        R = dict(scene_id=np.zeros(n, np.int32), x=np.zeros(n), y=np.zeros(n), z_dtm=np.zeros(n, np.float32), z_dsm=np.zeros(n, np.float32),
                 z_eye=np.zeros(n, np.float32), h_cam=np.zeros(n, np.float32), s0=np.zeros((n, nC), np.float32),
                 n_pts=np.zeros((n, nC), np.int64), t_pts=np.zeros((n, nC), np.float32), t_sweep=np.zeros(n, np.float32),
                 sweep_samples=np.zeros(n, np.int64), sweep_nodata=np.zeros(n, np.int64),
                 pts_hist=np.zeros((n, nC, NB, ND), np.float32), ret_hist=np.zeros((n, nC, NB, ND), np.float32),
                 sweep_hist=np.zeros((n, NB, ND), np.float32), cls_cnt=np.zeros((n, nC, NB, NG), np.float32),
                 n_first=np.zeros((n, nC, NB), np.float32), n_last=np.zeros((n, nC, NB), np.float32), n_single=np.zeros((n, nC, NB), np.float32),
                 n_syn=np.zeros((n, nC, NB), np.float32), prov_pts=np.zeros((n, nC, NB), np.float32), prov_sweep=np.zeros((n, NB, 4), np.float32),
                 h_el=np.zeros((n, nC, MAZ), np.float32), h_r=np.zeros((n, nC, MAZ), np.float32), h_src=np.zeros((n, nC, MAZ), np.uint8),
                 h_el_sweep=np.zeros((n, MAZ), np.float32), band_dsm=np.zeros((n, MAZ), np.float32), band_dtm=np.zeros((n, MAZ), np.float32),
                 sky=np.zeros((n, nC, NAZ, NEL), np.float32), nodata=np.zeros((n, nC, NAZ, NEL), np.float32), below=np.zeros((n, nC, NAZ, NEL), np.float32),
                 vis_hist=np.zeros((n, nC, NB, ND), np.float32), scale_w=np.zeros((n, nC, NB, 3), np.float32))
        lod_rows = []
        for j, si in enumerate(ids):
            row = sc.iloc[si]
            X, Y = float(row.x), float(row.y); vx, vy = X - BLOCK_X0, Y - BLOCK_Y0
            z_dtm = a05.at(X, Y)
            if z_dtm != z_dtm: z_dtm = a2.at(X, Y)
            z_dsm = dsm.at(X, Y)
            h_cam = float(row.h_cam); z_eye = float(z_dtm) + h_cam
            R['scene_id'][j] = row.scene_id; R['x'][j] = X; R['y'][j] = Y; R['z_dtm'][j] = z_dtm; R['z_dsm'][j] = z_dsm
            R['z_eye'][j] = z_eye; R['h_cam'][j] = h_cam
            # ---- sweep (shared across cycles)
            t = time.time()
            vh = np.zeros((NB, ND), np.float64); prov = np.zeros((NB, 4), np.float64)
            hmax = np.full(MAZ, -90.0); hr = np.zeros(MAZ); hsrc = np.zeros(MAZ, np.uint8)
            bdsm = np.full(MAZ, -90.0); bdtm = np.full(MAZ, -90.0); cover[:] = 0; stats = np.zeros(2, np.int64); dmin[:] = np.inf
            _sweep(X, Y, z_eye, args.rp, args.rmax, args.gamma, R_EFF, DEG,
                   dsm.arr, dsm.x0, dsm.yt, dsm.res, dsm.n, a2.arr, a2.x0, a2.yt, a2.res, a2.n, g30.arr, g30.x0, g30.yt, g30.res, g30.n,
                   r_lvl2, r_lvl30, band_lo, band_hi, OMEGA, CEL_OF_MICRO, vh, prov, hmax, hr, hsrc, bdsm, bdtm, cover, run_db, dmin, stats)
            R['t_sweep'][j] = time.time() - t; R['sweep_samples'][j] = stats[0]; R['sweep_nodata'][j] = stats[1]
            R['sweep_hist'][j] = vh; R['prov_sweep'][j] = prov; R['h_el_sweep'][j] = hmax; R['band_dsm'][j] = bdsm; R['band_dtm'][j] = bdtm
            cover_sweep = cover.copy(); dmin_sweep = dmin.copy()
            # ---- points per cycle
            for ic, c in enumerate(cycles):
                b = blocks[c]; t = time.time()
                idx = b.gather(vx, vy, args.rp)
                m = len(idx)
                azi = np.zeros(m, np.int32); eli = np.zeros(m, np.int32); dbv = np.zeros(m, np.int32); d3 = np.zeros(m, np.float32)
                keep = np.zeros(m, np.uint8); micro_count[:] = 0; blk_count[:] = 0; bin_count[:] = 0; dmin[:] = dmin_sweep; blk_min[:] = np.inf; bin_min[:] = np.inf
                nk = _pts_pass1(b.x, b.y, b.z, idx, vx, vy, z_eye, args.rp, R_EFF, DEG, azi, eli, dbv, d3, micro_count, blk_count, bin_count, CEL_OF_MICRO, dmin, blk_min, bin_min, keep)
                ph = np.zeros((NB, ND), np.float64); rh = np.zeros((NB, ND), np.float64); cc = np.zeros((NB, NG), np.float64)
                nf = np.zeros(NB); nl = np.zeros(NB); ns = np.zeros(NB); nsy = np.zeros(NB); pp = np.zeros(NB)
                hm = np.full(MAZ, -90.0); hrr = np.zeros(MAZ); cover[:] = cover_sweep; sw = np.zeros((NB, 3))
                wimp = np.ones(m)
                _pts_pass2(idx, keep, azi, eli, dbv, d3, b.grp, b.rn, b.nr, b.syn, wimp, OMEGA, CEL_OF_MICRO, micro_count, blk_count, bin_count,
                           NBLK_IN_BIN, BIN_OMEGA_FLAT, EL_LO_MICRO, EL_HI_MICRO, ph, rh, cc, nf, nl, ns, nsy, pp, hm, hrr, cover, sw)
                _fill_dmin(dmin, micro_count, blk_count, blk_min, bin_count, bin_min, NBLK_IN_BIN, CEL_OF_MICRO)
                vis = np.zeros((NB, ND)); _vis_hist(dmin, OMEGA, CEL_OF_MICRO, vis); R['vis_hist'][j, ic] = vis; R['scale_w'][j, ic] = sw
                R['t_pts'][j, ic] = time.time() - t; R['n_pts'][j, ic] = nk; R['s0'][j, ic] = b.local_spacing(vx, vy)
                R['pts_hist'][j, ic] = ph; R['ret_hist'][j, ic] = rh; R['cls_cnt'][j, ic] = cc
                R['n_first'][j, ic] = nf; R['n_last'][j, ic] = nl; R['n_single'][j, ic] = ns; R['n_syn'][j, ic] = nsy; R['prov_pts'][j, ic] = pp
                # merged horizon
                hmerge = np.maximum(hm, hmax); use_pts = hm >= hmax
                R['h_el'][j, ic] = hmerge; R['h_r'][j, ic] = np.where(use_pts, hrr, hr); R['h_src'][j, ic] = np.where(use_pts, 0, hsrc)
                sky = np.zeros((NAZ, NEL)); nod = np.zeros((NAZ, NEL)); bel = np.zeros((NAZ, NEL))
                _sky_nodata(hmerge, cover, EL_EDGES, DEG, sky, nod, bel)
                R['sky'][j, ic] = sky; R['nodata'][j, ic] = nod; R['below'][j, ic] = bel
                # ---- LoD arm: thin the SAME projected points at several beta, self-normalising solid-angle weights,
                #      importance weights (1/p_keep) on count channels only (first lod_n scenes of the order)
                if lod_betas and (s0i + j) < args.lod_n:
                    s0 = R['s0'][j, ic]
                    dh = np.sqrt((b.x[idx] - vx) ** 2 + (b.y[idx] - vy) ** 2).astype(np.float64)
                    u = (np.bitwise_and(idx * np.int64(2654435761), np.int64(0xFFFFFF))) / float(0x1000000)
                    for lb in lod_betas:
                        pk = np.minimum(1.0, (s0 / (lb * np.maximum(dh, 1e-3) * math.tan(DTH_P))) ** 2)
                        kept = (u < pk) & (keep == 1)
                        keep2 = kept.astype(np.uint8); wimp2 = np.where(kept, 1.0 / pk, 0.0)
                        mc2 = np.zeros(MAZ * MEL, np.int32); bc2 = np.zeros(720 * 360, np.int32); nc2 = np.zeros(NB, np.int32)
                        np.add.at(mc2, azi[kept] * 1800 + eli[kept], 1); np.add.at(bc2, (azi[kept] // 5) * 360 + eli[kept] // 5, 1)
                        np.add.at(nc2, (azi[kept] // 50) * 16 + CEL_OF_MICRO[eli[kept]], 1)
                        ph2 = np.zeros((NB, ND), np.float64); rh2 = np.zeros((NB, ND), np.float64); cc2 = np.zeros((NB, NG), np.float64)
                        z1 = np.zeros(NB); z2 = np.zeros(NB); z3 = np.zeros(NB); z4 = np.zeros(NB); pp2 = np.zeros(NB); sw2 = np.zeros((NB, 3))
                        hm2 = np.full(MAZ, -90.0); hr2 = np.zeros(MAZ); cov2 = cover_sweep.copy()
                        _pts_pass2(idx, keep2, azi, eli, dbv, d3, b.grp, b.rn, b.nr, b.syn, wimp2, OMEGA, CEL_OF_MICRO, mc2, bc2, nc2,
                                   NBLK_IN_BIN, BIN_OMEGA_FLAT, EL_LO_MICRO, EL_HI_MICRO, ph2, rh2, cc2, z1, z2, z3, z4, pp2, hm2, hr2, cov2, sw2)
                        lod_rows.append(dict(scene_id=int(row.scene_id), cycle=c, beta=lb, n_full=int(nk), n_kept=int(kept.sum()),
                                             pts_hist=ph2.astype(np.float32), ret_hist=rh2.astype(np.float32), cls_cnt=cc2.astype(np.float32),
                                             h_el=np.maximum(hm2, hmax).astype(np.float32)))
            if j % 10 == 0:
                el = time.time() - t_all
                print(f'chunk {ci} {j + 1}/{n}  scene {row.scene_id}  sweep {R["t_sweep"][j]:.2f}s  pts {R["t_pts"][j].round(2).tolist()}  '
                      f'n_pts {R["n_pts"][j].tolist()}  elapsed {el / 60:.1f} min', flush=True)
        np.savez_compressed(fpath, **R)
        if lod_rows:
            np.savez_compressed(rec_dir / f'lod_chunk_{ci:04d}.npz',
                                **{k: np.array([r[k] for r in lod_rows]) for k in lod_rows[0].keys()})
        print(f'wrote {fpath.name} ({fpath.stat().st_size / 1e6:.1f} MB) after {(time.time() - t_all) / 60:.1f} min', flush=True)
    meta['finished'] = time.strftime('%Y-%m-%d %H:%M:%S'); meta['minutes'] = (time.time() - t_all) / 60
    json.dump(meta, open(rec_dir / 'render_meta.json', 'w'), indent=1)
    print('DONE', flush=True)

if __name__ == '__main__':
    main()
