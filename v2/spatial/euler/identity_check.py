"""Two-tile identity check (user go 2026-09-04): the Euler-side inputs must reproduce the local pilot
inputs window for window. Side A = the local pilot data (`pilot/data[/<tile>]`, `pilot/out/rasters*`);
side B = the same tile fetched and prepared by the Euler code path (`fetch_pilot_data.py` run into a
fresh root on Euler, or locally for a dry run). For every window in the CSV (centres from
`encode_windows.py --export-centres`, stride R/sqrt2): gather the raw points within R from both
blocks and compare point count + class histogram (lossless: identical; thinned: |delta| < 1 %), then
cut the window cloud with the SAME `scene_cloud()` (300k budget) and compare voxel counts, and
sample dsm05/alti2 at the centre from both raster sets (identical within 1e-3 m, NaN pattern equal).
Writes <out>/identity_<tile>_W<level>.json with per-window rows and a verdict. The pooled-embedding
check (cos >= 0.999 on W1 reads) is the spatial session's GPU step and is NOT here.

Usage: python identity_check.py --tile 2559-1142 --windows windows_2559-1142_W1.csv \
         --root-a <pilot root> --root-b <euler-fetched root> [--cycle 2024] [--thinned]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SP = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, SP)


def load_side(root, tile, cycle):
    """PointBlock + Rasters for a data root laid out like the pilot (surface3d/, rasters/)."""
    import encode_scenes as es
    import scene_cloud as sc
    tx, ty = tile
    sub = "" if (tx, ty) == (2559, 1142) else f"{tx}-{ty}/"
    data_dir = os.path.join(root, "data", sub, "surface3d") if os.path.isdir(os.path.join(root, "data")) else os.path.join(root, "surface3d")
    blk = es.PointBlock(cycle, data_dir=data_dir, tile=tile)
    from pathlib import Path
    ras_dir = os.path.join(root, "out", "rasters" + ("" if not sub else f"_{tx}-{ty}"))
    if not os.path.isdir(ras_dir):
        ras_dir = os.path.join(root, "rasters")
    sc.RAS = Path(ras_dir) if not sub else Path(ras_dir).parent / "rasters"
    ras = sc.Rasters(tile)
    return blk, ras, sc


def window_stats(blk, ras, sc, cx, cy, R, budget):
    idx = blk.gather(cx - blk.X0, cy - blk.Y0, R)
    cls = blk.cls[idx]
    hist = np.bincount(cls.astype(np.int64), minlength=32)[:32]
    cloud = sc.scene_cloud(cx, cy, R, blk, ras, budget=budget)
    d = ras.sample("dsm05", np.array([cx]), np.array([cy]))[0]
    a = ras.sample("alti2", np.array([cx]), np.array([cy]))[0]
    return dict(n_points=int(idx.size), hist=hist.tolist(), n_vox=int(cloud["meta"]["n_vox_est"]),
                voxel=float(cloud["meta"]["voxel"]), dsm05=float(d), alti2=float(a))


def main(a):
    tx, ty = map(int, a.tile.split("-")); tile = (tx, ty)
    if a.windows == "auto":
        # derive the W1 centres exactly as encode_windows does (stride R/sqrt2 over the tile's scenes)
        from encode_windows import window_centres
        sfx = "" if tile == (2559, 1142) else f"_{tx}-{ty}"
        sc_ = pd.read_parquet(os.path.join(a.root_a, "out", f"scenes{sfx}.parquet"))
        C, stride = window_centres(sc_.x.to_numpy(), sc_.y.to_numpy(), a.R)
        W = pd.DataFrame(dict(window=np.arange(len(C)), x=C[:, 0], y=C[:, 1], stride=stride, R=a.R, level=1, tile=a.tile))
    else:
        W = pd.read_csv(a.windows)
    A = load_side(a.root_a, tile, a.cycle); B = load_side(a.root_b, tile, a.cycle)
    rows = []; t0 = time.time()
    for w in W.itertuples():
        sa = window_stats(*A, w.x, w.y, float(w.R), a.budget); sb = window_stats(*B, w.x, w.y, float(w.R), a.budget)
        dn = abs(sa["n_points"] - sb["n_points"]) / max(sa["n_points"], 1)
        dh = float(np.abs(np.array(sa["hist"]) - np.array(sb["hist"])).sum() / max(sa["n_points"], 1))
        dv = abs(sa["n_vox"] - sb["n_vox"]) / max(sa["n_vox"], 1)
        same_nan = (np.isnan(sa["dsm05"]) == np.isnan(sb["dsm05"])) and (np.isnan(sa["alti2"]) == np.isnan(sb["alti2"]))
        dz = max(abs(np.nan_to_num(sa["dsm05"]) - np.nan_to_num(sb["dsm05"])), abs(np.nan_to_num(sa["alti2"]) - np.nan_to_num(sb["alti2"])))
        tol = 0.01 if a.thinned else 0.0
        ok = (dn <= tol) and (dh <= tol) and (dv <= max(tol, 0.01)) and same_nan and dz <= 1e-3
        rows.append(dict(window=int(w.window), x=float(w.x), y=float(w.y), n_a=sa["n_points"], n_b=sb["n_points"], d_n=dn,
                         d_hist=dh, vox_a=sa["n_vox"], vox_b=sb["n_vox"], d_vox=dv, dz=float(dz), ok=bool(ok)))
    df = pd.DataFrame(rows)
    verdict = "PASS" if df.ok.all() else "FAIL"
    rep = dict(tile=a.tile, windows=a.windows, level=int(W.level.iloc[0]), R=float(W.R.iloc[0]), cycle=a.cycle, thinned=a.thinned,
               budget=a.budget, n_windows=len(df), n_ok=int(df.ok.sum()), verdict=verdict,
               cycle_actual=dict(a=A[0].cycle_actual, b=B[0].cycle_actual), years_used=dict(a=A[0].years_used, b=B[0].years_used),
               files=dict(a=[os.path.basename(f) for f in A[0].files], b=[os.path.basename(f) for f in B[0].files]),
               max_d_n=float(df.d_n.max()), max_d_hist=float(df.d_hist.max()), max_d_vox=float(df.d_vox.max()), max_dz=float(df.dz.max()),
               seconds=round(time.time() - t0, 1), rows=rows, built=time.strftime("%FT%T"))
    os.makedirs(a.out, exist_ok=True)
    fn = os.path.join(a.out, f"identity_{a.tile}_W{rep['level']}.json"); json.dump(rep, open(fn, "w"), indent=1)
    print(f"[identity] {a.tile} W{rep['level']}: {rep['n_ok']}/{len(df)} windows OK — {verdict}; max d_n {rep['max_d_n']:.4f}, "
          f"d_hist {rep['max_d_hist']:.4f}, d_vox {rep['max_d_vox']:.4f}, dz {rep['max_dz']:.4f} m; {rep['seconds']} s -> {fn}")
    return verdict == "PASS"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tile", required=True); ap.add_argument("--windows", required=True)
    ap.add_argument("--root-a", required=True); ap.add_argument("--root-b", required=True)
    ap.add_argument("--cycle", default="2024"); ap.add_argument("--budget", type=int, default=300_000); ap.add_argument("--R", type=float, default=100.0)
    ap.add_argument("--thinned", action="store_true"); ap.add_argument("--out", default=os.path.join(HERE, "out", "identity"))
    sys.exit(0 if main(ap.parse_args()) else 1)
