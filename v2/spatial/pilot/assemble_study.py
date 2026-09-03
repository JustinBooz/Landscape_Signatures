#!/usr/bin/env python
"""assemble_study.py — turn the rendered chunks into (a) the compact study record and (b) STUDY_NOTES.md + figures.

Compact record (out/record_compact.npz, scene-keyed, both LiDAR cycles):
  K-quantile sketches (uint16 fixed-point log2 depth over [-2, 18], draft §2.1) of three per-bin distributions —
  view (unoccluded, solid-angle weighted), vis (first layer = visible surface), ret (returns, count weighted);
  depth complexity, sky / no-data / below-horizon fractions, class fractions, return-type fractions, provenance
  shares, 3600-bin horizon (el, log2 r, source), the DSM-vs-DTM overlap-band horizons, scalars.
Measurands (STUDY_NOTES.md): cost + national extrapolation, bytes/scene, K reconstruction curve, beta (LoD) curve,
  hidden-layer dominance, DTM-vs-DSM bias, cycle 2018 vs 2024 change probe, datum offset, a first G-space look.
"""
import argparse, glob, json, math, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent; OUT = ROOT / 'out'
LOG0, LOGW, ND = -2.0, 0.04, 500
ENC_LO, ENC_HI = -2.0, 18.0          # uint16 fixed-point range for log2 depth (production proposal: [-2, 18], 0.0003 log2 units)

def quantiles_from_hist(h, K):
    """equispaced quantiles (i+0.5)/K of a histogram on the depth axis -> log2 depth (linear interpolation inside bins)."""
    c = np.cumsum(h, axis=-1); tot = c[..., -1:]
    q = (np.arange(K) + 0.5) / K
    out = np.full(h.shape[:-1] + (K,), np.nan, np.float32)
    ok = tot[..., 0] > 0
    cn = np.where(tot > 0, c / np.maximum(tot, 1e-30), 0)
    for i, qi in enumerate(q):
        idx = (cn < qi).sum(-1)          # first bin where cdf >= qi
        idx = np.minimum(idx, ND - 1)
        lo = np.take_along_axis(cn, np.maximum(idx - 1, 0)[..., None], -1)[..., 0]; lo = np.where(idx == 0, 0.0, lo)
        hi = np.take_along_axis(cn, idx[..., None], -1)[..., 0]
        frac = np.where(hi > lo, (qi - lo) / np.maximum(hi - lo, 1e-12), 0.5)
        out[..., i] = LOG0 + (idx + frac) * LOGW
    out[~ok] = np.nan
    return out

def encode_u16(x):
    y = np.clip(np.nan_to_num((x - ENC_LO) / (ENC_HI - ENC_LO), nan=0.0), 0, 1); u = np.round(y * 65535).astype(np.uint16)
    u[np.isnan(x)] = 0
    return u
def decode_u16(u):
    return ENC_LO + u.astype(np.float32) / 65535 * (ENC_HI - ENC_LO)

def w1_sketch_vs_hist(h, K):
    """W1 (mean |CDF diff| in log2 units) between the K-sketch's reconstructed distribution and the full histogram.
    Memory-lean: the sketch CDF is the cumulative histogram of the K quantile positions / K."""
    qs = quantiles_from_hist(h, K); ok = ~np.isnan(qs[..., 0])
    c = np.cumsum(h, -1, dtype=np.float32); cn = c / np.maximum(c[..., -1:], 1e-30)
    qidx = np.clip(np.floor((np.nan_to_num(qs, nan=LOG0) - LOG0) / LOGW), 0, ND - 1).astype(np.int64)   # (..., K)
    flat = qidx.reshape(-1, K); qh = np.zeros((flat.shape[0], ND), np.float32)
    rows = np.repeat(np.arange(flat.shape[0]), K); np.add.at(qh, (rows, flat.reshape(-1)), 1.0)
    cs = np.cumsum(qh, -1).reshape(qs.shape[:-1] + (ND,)) / K
    d = np.abs(cs - cn).sum(-1) * LOGW
    return d[ok].mean() if ok.any() else np.nan, d[ok]

def load_small(tag):
    """all per-scene arrays EXCEPT the four big histogram stacks; chunk order kept (scene_id column carried)."""
    files = sorted(glob.glob(str(OUT / f'records_{tag}' / 'chunk_*.npz')))
    big = {'pts_hist', 'ret_hist', 'sweep_hist', 'vis_hist'}
    parts = []
    for f in files:
        z = np.load(f); parts.append({k: z[k] for k in z.files if k not in big})
    R = {k: np.concatenate([p[k] for p in parts]) for k in parts[0].keys()}
    lods = sorted(glob.glob(str(OUT / f'records_{tag}' / 'lod_chunk_*.npz')))
    L = None
    if lods:
        ps = [dict(np.load(f)) for f in lods]; L = {k: np.concatenate([p[k] for p in ps]) for k in ps[0].keys()}
    return R, L, files

def load_chunks(tag):
    files = sorted(glob.glob(str(OUT / f'records_{tag}' / 'chunk_*.npz')))
    parts = [dict(np.load(f)) for f in files]
    keys = parts[0].keys()
    R = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    order = np.argsort(R['scene_id']); R = {k: v[order] for k, v in R.items()}
    lods = sorted(glob.glob(str(OUT / f'records_{tag}' / 'lod_chunk_*.npz')))
    L = None
    if lods:
        ps = [dict(np.load(f)) for f in lods]; L = {k: np.concatenate([p[k] for p in ps]) for k in ps[0].keys()}
    return R, L, len(files)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tag', default='main'); args = ap.parse_args()
    t0 = time.time()
    R, L, files = load_small(args.tag); nfiles = len(files)
    meta = json.load(open(OUT / f'records_{args.tag}' / 'render_meta.json'))
    rmeta = json.load(open(OUT / 'rasters' / 'rasters_meta.json'))
    vp = json.load(open(OUT / 'viewpoints_meta.json'))
    sc = pd.read_parquet(OUT / 'scenes.parquet').set_index('scene_id'); fr = pd.read_parquet(OUT / 'frames.parquet')
    cycles = [int(c) for c in meta['cycles']]; nC = len(cycles); N = len(R['scene_id']); NAZ, NEL = 72, 16; NB = NAZ * NEL
    BO = np.array(meta['bin_omega_sr']).reshape(-1)
    print(f'{N} scenes from {nfiles} chunks; cycles {cycles}', flush=True)
    ax = 2 ** (np.arange(ND) * LOGW + LOG0)
    def med_depth(h):
        c = np.cumsum(h, -1); i = (c < c[..., -1:] / 2).sum(-1); return ax[np.minimum(i, ND - 1)]
    # ---- streaming pass over the big histogram stacks (one chunk in RAM at a time)
    Ks = (4, 8, 16, 32, 64); Ksum = {K: np.zeros(3) for K in Ks}; Kcnt = {K: np.zeros(3) for K in Ks}
    dc = np.zeros((N, nC, NB), np.float32); dcv = np.zeros((N, nC, NB), np.float32)
    mv = np.zeros((N, NEL), np.float32); mvis = np.zeros((N, NEL), np.float32)
    sk = {f'{nm}_K{K}': np.zeros((N, nC, NB, K), np.uint16) for nm in ('view', 'vis', 'ret') for K in (8, 16)}
    feat_vis8 = np.zeros((N, NB * 8), np.float32); feat_view8 = np.zeros((N, NB * 8), np.float32)
    enc_err_max = 0.0
    skym_all = R['sky'][:, -1].reshape(N, -1).mean(1)
    pick = np.argsort(skym_all)[[0, N // 3, 2 * N // 3, N - 1]]; pick_set = set(pick.tolist()); ex = {}
    lod_ids = set(L['scene_id'].tolist()) if L is not None else set(); lod_ref = {}
    off = 0
    for f in files:
        z = np.load(f); pts, sw, vis_c, ret_c = z['pts_hist'], z['sweep_hist'], z['vis_hist'], z['ret_hist']
        n = pts.shape[0]; view_c = pts + sw[:, None]
        for ic in range(nC):
            dc[off:off + n, ic] = view_c[:, ic].sum(-1) / BO; dcv[off:off + n, ic] = vis_c[:, ic].sum(-1) / BO
        mv[off:off + n] = med_depth(view_c[:, -1].reshape(n, NAZ, NEL, ND).sum(1)); mvis[off:off + n] = med_depth(vis_c[:, -1].reshape(n, NAZ, NEL, ND).sum(1))
        for K in Ks:
            for d_i, h in enumerate((view_c, vis_c, ret_c)):
                m_, d_ = w1_sketch_vs_hist(h[:, -1], K); Ksum[K][d_i] += np.nansum(d_); Kcnt[K][d_i] += np.isfinite(d_).sum()
        for nm, h in (('view', view_c), ('vis', vis_c), ('ret', ret_c)):
            for K in (8, 16):
                q = quantiles_from_hist(h, K); u = encode_u16(q); sk[f'{nm}_K{K}'][off:off + n] = u
                if nm == 'view' and K == 8:
                    e_ = np.abs(decode_u16(u) - q)[~np.isnan(q)]; enc_err_max = max(enc_err_max, float(e_.max()) if e_.size else 0.0)
                    feat_view8[off:off + n] = np.nan_to_num(q[:, -1].reshape(n, -1), nan=ENC_HI)
                if nm == 'vis' and K == 8:
                    feat_vis8[off:off + n] = np.nan_to_num(q[:, -1].reshape(n, -1), nan=ENC_HI)
        for j in range(n):
            gi = off + j; sid_ = int(R['scene_id'][gi])
            if gi in pick_set: ex[gi] = (vis_c[j, -1].copy(), view_c[j, -1].copy())
            if sid_ in lod_ids: lod_ref[sid_] = (pts[j].copy(), ret_c[j].copy())
        off += n; print(f'  streamed {off}/{N}', flush=True)
    Kcurve = {K: list(Ksum[K] / np.maximum(Kcnt[K], 1)) for K in Ks}
    notes = []; H = notes.append
    H(f"# Stage-0 spatial pilot — study notes (tile {meta['tile'][0]}-{meta['tile'][1]}, Montreux; rendered {meta.get('finished', meta['started'])})\n")
    H("Everything below is a MEASUREMENT on one tile; nothing is a finding about Switzerland (draft §12: the pilot yields no quotable findings).\n")
    # ------------------------------------------------------------------ 1 dataset facts
    H("## 1. What the dataset is\n")
    H(f"- Scenes (viewpoints, M4 exact-coordinate groups): **{N}**; frames: {vp['n_frames']}; frames/scene {vp['n_frames']/N:.2f}.")
    H(f"- Sources (scene main source): {sc.source_main.value_counts().to_dict()}.")
    H(f"- Heading (census compass_angle, §11 route): frames {100*vp['heading_frames_frac']:.1f}% / scenes {100*vp['heading_scenes_frac']:.1f}% "
      "(not used by the render — the record is north-anchored and rotation-free; heading joins at read time).")
    H(f"- LiDAR: both swissSURFACE3D cycles over the same tile — 2018 (LAS 1.2 pf1, {np.nanmean(R['s0'][:,0]):.3f} m mean spacing at the viewpoints) and "
      f"2024 (COPC 1.4 pf6, {np.nanmean(R['s0'][:,1]):.3f} m) — a cycle seam / change probe inside one tile. Classes: 2018 {{1,2,3,6,9,17}}; 2024 adds 14/15 (wire/tower), 26 = **façades** (pilot-measured: median 7.9 m above ground, 98 % co-located with roof points, 55 % single-return — the cycle-2 roof/façade split), 27 (small, building-related) and flags synthetic water.")
    H(f"- Ladder (β = {meta['beta']}, δθ = 0.1°): points < {meta['rp']:.0f} m | dsm05 < {meta['ladder_m']['dsm05_until']:.0f} m | alti2 < {meta['ladder_m']['alti2_until']:.0f} m | GLO-30 to {meta['rmax']/1000:.0f} km; "
      f"γ = {meta['gamma']} (samples/ray {int(R['sweep_samples'].mean()/3600)}), k = {meta['k_refraction']}.")
    H(f"- Rasters: alti2 NaN {100*rmeta['alti2']['nan_frac']:.1f}% (lake/France → GLO-30 fallback, recorded as provenance); GLO-30 box ±250 km, 40 tiles.")
    d = rmeta['datum_offset_glo30_minus_alti2_m']
    H(f"- Datum check GLO-30 (EGM2008, DSM 30 m) − swissALTI3D 2 m (LN02, DTM) on {d['n']} land samples: median {d['median']:+.2f} m, mean {d['mean']:+.2f} m, p05/p95 {d['p05']:+.1f}/{d['p95']:+.1f} m — "
      "no gross datum error (an ellipsoidal mistake would read ≈ +47 m); the spread is canopy/buildings + 30 m smoothing, not datum.\n")
    # ------------------------------------------------------------------ 2 cost
    H("## 2. Cost (single core, numba, CPU only)\n")
    ts, tp = R['t_sweep'], R['t_pts']
    H(f"- Sweep (3,600 rays × {int(R['sweep_samples'].mean()/3600)} geometric samples to {meta['rmax']/1000:.0f} km): median {np.median(ts):.2f} s/scene (p90 {np.percentile(ts,90):.2f}).")
    for ic, c in enumerate(cycles):
        H(f"- Points {c}: median {np.median(tp[:,ic]):.2f} s/scene for median {np.median(R['n_pts'][:,ic])/1e6:.2f} M returns within {meta['rp']:.0f} m (full density, no thinning).")
    per = np.median(ts) + np.median(tp[:, -1])
    H(f"- One cycle, all regimes: **≈{per:.1f} s/scene** → 7,571,599 scenes ≈ **{7571599*per/3600:,.0f} core-hours** ({7571599*per/3600/24/20:.1f} days on 20 cores); "
      f"the sweep is {100*np.median(ts)/per:.0f}% of it and is the target for the octree/COG-overview implementation (and GPU).")
    # bytes
    K8 = 72*16*8*2; K16 = 72*16*16*2
    H(f"- Bytes/scene, compact record (one cycle): view+vis+ret sketches K=8 → {3*K8/1024:.0f} KB; K=16 → {3*K16/1024:.0f} KB; + horizon 3,600×(el f16 + log2r f16 + src u8) = {3600*5/1024:.1f} KB; "
      f"+ fractions/complexity/classes ≈ {(72*16*(4+10+4+3)*2)/1024:.0f} KB. Full 500-bin histograms (study only): {3*NB*ND*4/1e6:.1f} MB/scene/cycle uncompressed.\n")
    # ------------------------------------------------------------------ 3 record structure
    H("## 3. What the record looks like (structure measurements)\n")
    dc_el = dc.reshape(N, nC, NAZ, NEL).mean((0, 2)); sky_el = R['sky'].mean((0, 2)); nod_el = R['nodata'].mean((0, 2))
    el_edges = meta['el_edges']
    H("| el bin | depth complexity (layers/sr) | visible coverage | sky | no-data (below horizon) |\n|---|---|---|---|---|")
    for e in range(NEL):
        H(f"| {el_edges[e]:+.0f}…{el_edges[e+1]:+.0f}° | {dc_el[-1,e]:.2f} | {dcv.reshape(N,nC,NAZ,NEL).mean((0,2))[-1,e]:.2f} | {sky_el[-1,e]:.2f} | {nod_el[-1,e]:.2f} |")
    H("\nMedian depth per elevation bin, tile-wide (m): unoccluded VIEW vs first-layer VIS (2024):\n")
    H("| el bin | " + " | ".join(f"{el_edges[e]:+.0f}…{el_edges[e+1]:+.0f}" for e in range(NEL)) + " |"); H("|---|" + "---|" * NEL)
    H("| view | " + " | ".join(f"{np.median(mv[:,e]):.0f}" for e in range(NEL)) + " |"); H("| vis | " + " | ".join(f"{np.median(mvis[:,e]):.0f}" for e in range(NEL)) + " |")
    H("\n**Reading:** near the horizon (−1…+3°) the unoccluded record stacks ~8–12 terrain layers per steradian and its mass sits at 20–130 km — hidden context, exactly the ruling's "
      "semantics — while the visible surface (first layer) stays at 30–80 m in this tile: at eye level in a built lakeside town almost every direction is closed by a nearby façade or "
      "tree, and what the unoccluded channel reports is the terrain behind it. The two channels are not redundant: their RATIO is the enclosure measurement, and the first-layer channel "
      "is what an image can be compared against. Both are in the compact record; which one G-space is built on is a stage-1 question.\n")
    swsh = R['scale_w'].sum(2)[:, -1]; swsh = swsh / swsh.sum(-1, keepdims=True)
    H(f"- Adaptive-bandwidth weighting (points): share of solid-angle weight assigned at the 0.1° / 0.5° / bin scale = {[round(float(v), 2) for v in swsh.mean(0)]} — the near field is mostly block/bin-scale, i.e. the sensor IS coarser than a 0.1° grid there (the §2.2 inner zone, now weighted rather than dropped).")
    prov = np.concatenate([R['prov_pts'][:, -1][..., None], R['prov_sweep'][..., 1:]], -1).reshape(-1, 4); pt = prov.sum(1); prov = prov[pt > 0] / pt[pt > 0, None]
    H(f"- Provenance share of solid-angle weight (2024, bins with any weight): points {prov[:,0].mean():.2f}, dsm05 {prov[:,1].mean():.2f}, alti2 {prov[:,2].mean():.2f}, GLO-30 {prov[:,3].mean():.2f}.")
    hs = R['h_src'][:, -1]; H(f"- Horizon source (2024): points {np.mean(hs==0):.2f}, dsm05 {np.mean(hs==1):.2f}, alti2 {np.mean(hs==2):.2f}, GLO-30 {np.mean(hs==3):.2f} of azimuths; mean horizon el {R['h_el'][:,-1].mean():.1f}°, min {R['h_el'][:,-1].min(1).mean():.1f}°, max {R['h_el'][:,-1].max(1).mean():.1f}° (scene means).")
    emb = R['z_dsm'] - R['z_eye']; H(f"- Embeddedness DSM − eye: median {np.median(emb):+.1f} m; {100*np.mean(emb>0):.0f}% of viewpoints sit inside the surface volume (under canopy/roof overhang/in a street canyon per the DSM) — badge, never filter.\n")
    # ------------------------------------------------------------------ 4 K curve + encoding
    H("## 4. K (sketch size) reconstruction curve\n")
    H("W1 = mean |CDF difference| in log2-depth units between the K-quantile sketch and the full 500-bin distribution, over occupied bins (2024). 0.1 log2 ≈ 7 % depth.\n")
    H("| K | view | vis | ret |\n|---|---|---|---|")
    for K in Ks:
        r = Kcurve[K]; H(f"| {K} | {r[0]:.3f} | {r[1]:.3f} | {r[2]:.3f} |")
    H(f"\n- uint16 fixed-point round trip over log2 ∈ [{ENC_LO:.0f}, {ENC_HI:.0f}]: max abs error {enc_err_max:.2e} log2 units ({100*(2**enc_err_max-1):.3f} % depth) — the encoding is not a limiting factor.\n")
    # ------------------------------------------------------------------ 5 beta curve
    if L is not None:
        H("## 5. β (LoD thinning) curve — the §2.2 knob, measured\n")
        H("Thinning p_keep = min(1, (s0 / (β r tan 5°))²); solid-angle weights self-normalise on the kept sample; importance weights 1/p on count channels. Same projected points, first 100 scenes, both cycles.\n")
        H("| β | kept fraction | W1 view (log2) | W1 ret (log2) | Σweight rel. err view | Σcount rel. err ret |\n|---|---|---|---|---|---|")
        for lb in sorted(set(L['beta'].tolist())):
            rows = np.where(L['beta'] == lb)[0]; acc = {k: [] for k in ('kf', 'wv', 'wr', 'ev', 'er')}
            for k in rows:
                ic = cycles.index(int(L['cycle'][k])); ref_p, ref_r = lod_ref[int(L['scene_id'][k])]
                for full, thin, kw, ke in ((ref_p[ic], L['pts_hist'][k], 'wv', 'ev'), (ref_r[ic], L['ret_hist'][k], 'wr', 'er')):
                    cf = np.cumsum(full, 1); ct = np.cumsum(thin, 1); occ = cf[:, -1] > 0
                    acc[kw].append((np.abs(cf[occ] / cf[occ, -1:] - ct[occ] / np.maximum(ct[occ, -1:], 1e-30)).sum(1) * LOGW).mean())
                    acc[ke].append(abs(ct[occ, -1].sum() / cf[occ, -1].sum() - 1))
                acc['kf'].append(L['n_kept'][k] / L['n_full'][k])
            H(f"| {lb:g} | {np.mean(acc['kf']):.4f} | {np.mean(acc['wv']):.3f} | {np.mean(acc['wr']):.3f} | {np.mean(acc['ev']):.3f} | {np.mean(acc['er']):.3f} |")
        H("\n- Compare with the K row above: β must be chosen so that thinning error ≲ the sketch's own quantisation error at the chosen K; the panorama consumer (5° bins) needs β ≲ 1/8–1/16 for a K=8 sketch. Cost scales as ~β².\n")
    # ------------------------------------------------------------------ 6 band bias
    H("## 6. Mid-field surface model: DSM 0.5 m vs DTM 2 m horizon in the 1.15–3 km overlap band\n")
    bd, bt = R['band_dsm'], R['band_dtm']; ok = (bd > -90) & (bt > -90); diff = np.where(ok, bd - bt, np.nan)
    H(f"- Per-scene mean (DSM − DTM) horizon elevation in the band: median {np.nanmedian(np.nanmean(diff,1)):.2f}°, p90 {np.nanpercentile(np.nanmean(diff,1),90):.2f}°; "
      f"fraction of azimuths where the DSM raises the band horizon by > 0.5°: {np.nanmean(diff>0.5):.2f}; by > 1°: {np.nanmean(diff>1.0):.2f}.")
    H("- Reading: a bare-earth DTM under-reads the skyline by ~1° (canopy + buildings) at 1–3 km — several 0.1° horizon bins. Production ladder: DSM overviews everywhere inside CH (never DTM), or DTM + VHM + buildings; GLO-30 is a DSM so the far field is consistent.\n")
    # ------------------------------------------------------------------ 7 change probe
    if nC == 2:
        H("## 7. Cycle 2018 → 2024 inside one tile (change probe, near field < 300 m)\n")
        cf = R['cls_cnt'] / np.maximum(R['cls_cnt'].sum(-1, keepdims=True), 1e-9)
        names = meta['class_names']
        H("| class | share 2018 | share 2024 |\n|---|---|---|")
        tot = R['cls_cnt'].sum((0, 2)); tot = tot / tot.sum(-1, keepdims=True)
        for g, nm in enumerate(names):
            if tot[:, g].max() > 0.001: H(f"| {nm} | {tot[0,g]:.3f} | {tot[1,g]:.3f} |")
        ball = tot[:, 2] + tot[:, 6] + tot[:, 7]
        H(f"| **building_all (roof+façade+27)** | {ball[0]:.3f} | {ball[1]:.3f} |")
        nsyn = R['n_syn'].sum(-1) / np.maximum(R['cls_cnt'].sum((-1, -2)), 1)
        H(f"\n- Reading: building_all is identical across cycles — class 26 is the schema split (façades), not change. Water rises because 2024 carries {100*nsyn[:,1].mean():.0f} % synthetic water returns vs {100*nsyn[:,0].mean():.0f} % (flagged; exclude via p_synthetic). "
          "Vegetation share drops 0.265 → 0.207 (0.28 → 0.24 of ground+veg+building) — leaf-off timing, density-dependent classification, or real; a change-probe observation, not a conclusion.")
        dh = (R['h_el'][:, 1] - R['h_el'][:, 0]).astype(np.float32); ptsonly = (R['h_src'][:, 0] == 0) & (R['h_src'][:, 1] == 0)
        pm = np.array([np.median(dh[i][ptsonly[i]]) if ptsonly[i].sum() > 100 else np.nan for i in range(len(dh))])
        H(f"- Horizon el (2024 − 2018) where both cycles' points define it: per-azimuth median {np.median(dh[ptsonly]):+.2f}°, per-scene median of medians {np.nanmedian(pm):+.2f}° (p10/p90 {np.nanpercentile(pm,10):+.2f}/{np.nanpercentile(pm,90):+.2f}°); "
          f"but |Δ| > 5° in {100*np.mean(np.abs(dh[ptsonly])>5):.0f} % of azimuths — the horizon MAX is set by the nearest tall object (median {np.median(R['h_r'][:,1][ptsonly]):.0f} m away) and flips with return density (2024/2018 returns ratio median {np.median(R['n_pts'][:,1]/R['n_pts'][:,0]):.2f}). "
          "Stage-1 item: the horizon profile must be a robust first-layer statistic (e.g. the elevation where first-layer coverage ends, or a high quantile), not a max.\n")
    # ------------------------------------------------------------------ 8 G-space first look
    H("## 8. First look at a geometry space (NOT an analysis — instrument shakeout)\n")
    feats = {'vis_K8': feat_vis8, 'view_K8': feat_view8, 'horizon': R['h_el'][:, -1].reshape(N, 72, 50).mean(2)}
    gl = {}
    for nm, X in feats.items():
        Xc = X - X.mean(0); s = np.linalg.svd(Xc, compute_uv=False); ev = s ** 2 / (s ** 2).sum()
        gl[nm] = ev
        H(f"- {nm} ({X.shape[1]}-D): variance in PC1/2/3 = {ev[0]:.2f}/{ev[1]:.2f}/{ev[2]:.2f}; PCs for 90 % = {int((np.cumsum(ev) < 0.9).sum() + 1)}.")
    # correlation of PC1 with simple channels
    X = feats['vis_K8']; Xc = X - X.mean(0); U, s, Vt = np.linalg.svd(Xc, full_matrices=False); pc = U[:, :3] * s[:3]
    skym = R['sky'][:, -1].reshape(N, -1).mean(1); hm = R['h_el'][:, -1].mean(1)
    H(f"- vis_K8 PC1 correlates with mean sky fraction r = {np.corrcoef(pc[:,0], skym)[0,1]:+.2f} and mean horizon el r = {np.corrcoef(pc[:,0], hm)[0,1]:+.2f}; PC2: {np.corrcoef(pc[:,1], skym)[0,1]:+.2f} / {np.corrcoef(pc[:,1], hm)[0,1]:+.2f}.")
    H("- With ~1.8 k scenes in 1 km² this says nothing about Switzerland; it confirms the record feeds the instruments unchanged (vectors, distances, PCA) and that the low-order structure is openness/enclosure — the expected first axis of any isovist-like space.\n")
    # ------------------------------------------------------------------ 9 open items
    H("## 9. What this pilot cannot tell yet / caveats\n")
    H("- h_cam is a per-source default (google/apple 2.5 m, Mapillary pano 2.0 m, else 1.6 m); the jitter/height sensitivity arm (battery GB-4) is not run here.")
    H("- datum_case (tunnel/bridge/indoor) from TLM3D is not attached; embeddedness is the only viewpoint badge.")
    H("- Points serve only < 300 m; the 300 m–1.15 km band is the 0.5 m DSM (no multi-return structure there). Extending points via the COPC octree is the production route (§2.2).")
    H("- Class fractions are count-weighted returns (2024 schema adds classes the 2018 cycle lacks); the sweep has no classes (no class raster in the pilot).")
    H("- The far field uses GLO-30 without a datum shift (measured offset above); the border seam control is not built.")
    # ------------------------------------------------------------------ compact record
    comp = dict(scene_id=R['scene_id'], x=R['x'], y=R['y'], z_dtm=R['z_dtm'], z_dsm=R['z_dsm'], z_eye=R['z_eye'], h_cam=R['h_cam'], s0=R['s0'],
                n_pts=R['n_pts'], t_pts=R['t_pts'], t_sweep=R['t_sweep'], cycles=np.array(cycles),
                sky=R['sky'].astype(np.float16), nodata=R['nodata'].astype(np.float16), below=R['below'].astype(np.float16),
                depth_complexity=dc.reshape(N, nC, NAZ, NEL).astype(np.float16), vis_coverage=dcv.reshape(N, nC, NAZ, NEL).astype(np.float16),
                class_frac=(R['cls_cnt'] / np.maximum(R['cls_cnt'].sum(-1, keepdims=True), 1e-9)).reshape(N, nC, NAZ, NEL, -1).astype(np.float16),
                n_ret=R['cls_cnt'].sum(-1).reshape(N, nC, NAZ, NEL).astype(np.float32),
                p_first=(R['n_first'] / np.maximum(R['cls_cnt'].sum(-1), 1)).reshape(N, nC, NAZ, NEL).astype(np.float16),
                p_last=(R['n_last'] / np.maximum(R['cls_cnt'].sum(-1), 1)).reshape(N, nC, NAZ, NEL).astype(np.float16),
                p_single=(R['n_single'] / np.maximum(R['cls_cnt'].sum(-1), 1)).reshape(N, nC, NAZ, NEL).astype(np.float16),
                p_synthetic=(R['n_syn'] / np.maximum(R['cls_cnt'].sum(-1), 1)).reshape(N, nC, NAZ, NEL).astype(np.float16),
                prov_share=np.concatenate([R['prov_pts'][..., None], np.repeat(R['prov_sweep'][:, None, :, 1:], nC, 1)], -1).reshape(N, nC, NAZ, NEL, 4).astype(np.float32),
                horizon_el=R['h_el'].astype(np.float16), horizon_log2r=np.log2(np.maximum(R['h_r'], 0.25)).astype(np.float16), horizon_src=R['h_src'],
                band_dsm05_el=R['band_dsm'].astype(np.float16), band_alti2_el=R['band_dtm'].astype(np.float16), el_edges=np.array(el_edges))
    for key, arr in sk.items():
        nm, K = key.split('_K'); comp[f'sketch_{nm}_K{K}_u16'] = arr.reshape(N, nC, NAZ, NEL, int(K))
    np.savez_compressed(OUT / 'record_compact.npz', **comp)
    sz = (OUT / 'record_compact.npz').stat().st_size
    H(f"\nCompact record written: `out/record_compact.npz` ({sz/1e6:.1f} MB compressed for {N} scenes × {nC} cycles = {sz/N/nC/1024:.0f} KB/scene/cycle incl. both K and all three distributions).")
    json.dump({'K_curve': {str(k): v for k, v in Kcurve.items()}, 'gspace_pc_var': {k: v[:10].tolist() for k, v in gl.items()}, 'built': time.strftime('%Y-%m-%d %H:%M:%S')},
              open(OUT / 'study_measurands.json', 'w'), indent=1)
    (OUT / 'STUDY_NOTES.md').write_text('\n'.join(notes) + '\n')
    # ------------------------------------------------------------------ figures
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig_dir = OUT / 'figures'; fig_dir.mkdir(exist_ok=True)
        # example panoramas
        fig, axs = plt.subplots(len(pick), 3, figsize=(16, 2.6 * len(pick)))
        for r_, j in enumerate(pick):
            vis_j, view_j = ex[int(j)]
            for c_, (nm, M) in enumerate((('first-layer median depth (m, log)', med_depth(vis_j.reshape(NAZ, NEL, ND))), ('unoccluded median depth (m, log)', med_depth(view_j.reshape(NAZ, NEL, ND))), ('depth complexity (layers)', dc[j, -1].reshape(NAZ, NEL)))):
                a_ = axs[r_, c_]; im = a_.imshow(np.log10(M.T) if 'depth' in nm and 'complex' not in nm else M.T, origin='lower', aspect='auto', cmap='viridis' if 'complex' not in nm else 'magma')
                a_.set_title(f'scene {R["scene_id"][j]} — {nm}', fontsize=9); a_.set_xlabel('azimuth bin (5°, N=0 clockwise)'); a_.set_ylabel('el bin'); plt.colorbar(im, ax=a_)
        plt.tight_layout(); plt.savefig(fig_dir / 'example_panoramas.png', dpi=110); plt.close()
        fig, a_ = plt.subplots(figsize=(10, 3.5))
        for j in pick: a_.plot(np.arange(3600) / 10, R['h_el'][j, -1], lw=0.8, label=f'scene {R["scene_id"][j]}')
        a_.set_xlabel('azimuth (° from north, clockwise)'); a_.set_ylabel('horizon elevation (°)'); a_.legend(fontsize=8); a_.set_title('3,600-bin horizon profiles (points + ladder sweep to 250 km)')
        plt.tight_layout(); plt.savefig(fig_dir / 'horizon_profiles.png', dpi=110); plt.close()
        fig, a_ = plt.subplots(figsize=(5, 3.5)); Ks = sorted(Kcurve)
        for i, nm in enumerate(('view', 'vis', 'ret')): a_.plot(Ks, [Kcurve[k][i] for k in Ks], 'o-', label=nm)
        a_.set_xscale('log', base=2); a_.set_xlabel('K'); a_.set_ylabel('W1 to full distribution (log2 depth)'); a_.legend(); a_.set_title('K reconstruction curve')
        plt.tight_layout(); plt.savefig(fig_dir / 'K_curve.png', dpi=110); plt.close()
        fig, axs = plt.subplots(1, 3, figsize=(15, 4.5))
        for a_, (nm, v) in zip(axs, (('mean sky fraction', skym), ('mean horizon el (°)', hm), ('mean depth complexity', dc[:, -1].mean(1)))):
            s_ = a_.scatter(R['x'], R['y'], c=v, s=6, cmap='viridis'); a_.set_aspect('equal'); a_.set_title(nm); plt.colorbar(s_, ax=a_)
        plt.tight_layout(); plt.savefig(fig_dir / 'scene_maps.png', dpi=110); plt.close()
        fig, a_ = plt.subplots(figsize=(6, 3.5)); a_.hist(np.nanmean(diff, 1), bins=40); a_.set_xlabel('scene-mean (DSM − DTM) band horizon el (°)'); a_.set_title('mid-field DTM under-read')
        plt.tight_layout(); plt.savefig(fig_dir / 'band_bias.png', dpi=110); plt.close()
        print('figures written', flush=True)
    except Exception as e:
        print('figures failed:', repr(e))
    print('\n'.join(notes[:12])); print(f'... notes written to {OUT / "STUDY_NOTES.md"} ({time.time() - t0:.0f}s)')

if __name__ == '__main__':
    main()
