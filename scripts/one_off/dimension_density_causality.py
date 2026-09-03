#!/usr/bin/env python
"""dimension_density_causality.py — is capture density the SOURCE of the
local-dimension differences, or incidental to them?

Standing evidence before this test: at matched capture count, cells with more
AVAILABLE captures still read higher local dimension (rho = 0.447). That is a
correlation. It has two incompatible explanations:

  (A) ARTIFACT — denser capture yields a more varied sample of the same place
      (wider spatial/temporal spread, more viewpoints) so the estimate rises with
      coverage. Then the field must be compensated.
  (B) INCIDENTAL — densely captured cells are urban, and urban landscapes are
      genuinely more visually varied. Then the correlation is real landscape
      structure and compensating it would DELETE the finding.

Two tests, both on existing artifacts, CPU only:

  TEST 1 — SATURATION, geography held exactly constant. Within single cells that
  have abundant captures, estimate local dimension from n = 100..1600 captures of
  THAT SAME CELL, several draws each. If the estimate is still climbing at the
  operating n, then sample size alone moves the number and matched-n is not
  sufficient. If it has saturated, matched-n fully controls sample size and the
  residual cross-cell correlation cannot be a pure sample-size effect.

  TEST 2 — PARTIAL CORRELATION. Across cells at matched n, does capture count
  still predict dimension after controlling for independent complexity covariates
  already measured in the geodata sidecar (road density, land-cover diversity,
  distance to built form)? If its predictive power vanishes, the correlation is
  inherited from urbanity, i.e. explanation (B).

Neither test alone is decisive; together they separate the cases:
  climbing at operating n            -> (A) at least in part; compensation needed
  saturated AND partial rho ~ 0      -> (B); do NOT compensate, report the link
  saturated AND partial rho stays    -> neither; capture geometry (spread) is the
                                        next suspect, not raw count
"""
import json
import os
import sys

import numpy as np
import pandas as pd

GP = "/home/jubooz/landscape_signatures/graph_pipeline"
OUT_DIR = f"{GP}/outputs_v2_7b"
sys.path.insert(0, GP)
import rigor  # noqa: E402

CELL_COL = "h3_r6"
MIN_FRAMES = 3000          # cells rich enough to support the ladder
N_LADDER = [100, 200, 400, 800, 1600]
DRAWS = 5
N_MATCHED = 400            # cross-cell matched draw
SEED = 20260811


def rank90(X):
    """Linear effective rank: PCs to reach 90% variance (Gram trick, n < d)."""
    Xc = X - X.mean(0, keepdims=True)
    n = len(Xc)
    G = (Xc @ Xc.T) / max(n - 1, 1)
    w = np.linalg.eigvalsh(G)[::-1].clip(min=0)
    if w.sum() <= 0:
        return np.nan
    return int(np.searchsorted(np.cumsum(w / w.sum()), 0.90) + 1)


def twonn(X):
    try:
        return float(rigor.twonn_intrinsic_dimension(X))
    except Exception:
        return np.nan


def main():
    rng = np.random.default_rng(SEED)
    units = pd.read_parquet(f"{OUT_DIR}/ws1_units.parquet", columns=[CELL_COL])
    man = pd.read_parquet(f"{OUT_DIR}/manifest.parquet",
                          columns=["lv95_easting", "lv95_northing"])
    n_rows = len(man)
    shp = json.load(open(f"{OUT_DIR}/embeddings_normed_shape.json"))
    d = int(shp["shape"][1])
    emb = np.memmap(f"{OUT_DIR}/embeddings_normed.mmap", dtype=np.float16,
                    mode="r", shape=(n_rows, d))

    cell = units[CELL_COL].to_numpy()
    # scene identity = exact coordinate group (the registered convention)
    scene = pd.util.hash_pandas_object(
        man[["lv95_easting", "lv95_northing"]].round(3), index=False).to_numpy()

    df = pd.DataFrame({"cell": cell, "scene": scene, "row": np.arange(n_rows)})
    grp = df.groupby("cell")
    sizes = grp.size()
    rich = sizes[sizes >= MIN_FRAMES].index.to_numpy()
    print(f"[caus] {len(sizes):,} cells; {len(rich):,} with >= {MIN_FRAMES} frames",
          flush=True)

    # ---------------- TEST 1: saturation within single cells ----------------
    ladder_cells = rng.choice(rich, size=min(24, len(rich)), replace=False)
    rows = []
    for ci, c in enumerate(ladder_cells):
        sub = df[df.cell == c]
        scenes = sub.groupby("scene")["row"].apply(list)
        if len(scenes) < max(N_LADDER):
            continue
        for n in N_LADDER:
            for rep in range(DRAWS):
                pick = rng.choice(len(scenes), size=n, replace=False)
                idx = np.array([scenes.iloc[p][0] for p in pick])  # 1 frame/scene
                X = np.asarray(emb[np.sort(idx)], dtype=np.float32)
                rows.append({"cell": str(c), "n": n, "rep": rep,
                             "rank90": rank90(X), "twonn": twonn(X)})
        if (ci + 1) % 6 == 0:
            print(f"[caus]   ladder {ci+1}/{len(ladder_cells)} cells", flush=True)
    lad = pd.DataFrame(rows)
    lad.to_parquet(f"{OUT_DIR}/dimension_density_ladder.parquet", index=False)
    print("\n=== TEST 1 — SATURATION (geography constant, n captures of the SAME cell) ===")
    agg = lad.groupby("n")[["rank90", "twonn"]].agg(["mean", "std"])
    print(agg.round(2).to_string())
    m = lad.groupby("n")["twonn"].mean()
    if len(m) >= 2:
        rel = (m.iloc[-1] - m.iloc[-2]) / max(abs(m.iloc[-2]), 1e-9)
        print(f"\ntwonn change over the last ladder step: {rel*100:+.1f}%")
    mr = lad.groupby("n")["rank90"].mean()
    if len(mr) >= 2:
        relr = (mr.iloc[-1] - mr.iloc[-2]) / max(abs(mr.iloc[-2]), 1e-9)
        print(f"rank90 change over the last ladder step: {relr*100:+.1f}%")

    # ---------------- TEST 2: partial correlation across cells ---------------
    geo_p = f"{OUT_DIR}/geodata_enriched.parquet"
    cov_cols = [c for c in ("road_density_250m", "landcover_class",
                            "nearest_road_distance_m") if c in
                pd.read_parquet(geo_p, columns=None).columns[:64]] \
        if os.path.exists(geo_p) else []
    geo = pd.read_parquet(geo_p, columns=cov_cols) if cov_cols else None

    cells2 = sizes[sizes >= N_MATCHED * 2].index.to_numpy()
    cells2 = rng.choice(cells2, size=min(300, len(cells2)), replace=False)
    recs = []
    for c in cells2:
        sub = df[df.cell == c]
        scenes = sub.groupby("scene")["row"].apply(list)
        if len(scenes) < N_MATCHED:
            continue
        pick = rng.choice(len(scenes), size=N_MATCHED, replace=False)
        idx = np.array([scenes.iloc[p][0] for p in pick])
        X = np.asarray(emb[np.sort(idx)], dtype=np.float32)
        r = {"cell": str(c), "n_scenes_available": len(scenes),
             "n_frames": len(sub), "rank90": rank90(X), "twonn": twonn(X)}
        if geo is not None:
            g = geo.iloc[sub["row"].to_numpy()]
            if "road_density_250m" in g:
                r["road_density"] = float(pd.to_numeric(
                    g["road_density_250m"], errors="coerce").mean())
            if "landcover_class" in g:
                vc = g["landcover_class"].astype(str).value_counts(normalize=True)
                r["lc_entropy"] = float(-(vc * np.log(vc + 1e-12)).sum())
        recs.append(r)
    cc = pd.DataFrame(recs).dropna(subset=["rank90"])
    cc.to_parquet(f"{OUT_DIR}/dimension_density_crosscell.parquet", index=False)

    def pearson(a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum() < 10:
            return np.nan
        return float(np.corrcoef(a[m], b[m])[0, 1])

    def partial(y, x, ctrls):
        """rho(y, x | ctrls) by residualising both on the controls (OLS)."""
        cols = [c for c in ctrls if c in cc and cc[c].notna().sum() > 10]
        if not cols:
            return np.nan, []
        M = cc[cols + [y, x]].apply(pd.to_numeric, errors="coerce").dropna()
        if len(M) < 20:
            return np.nan, cols
        A = np.column_stack([np.ones(len(M))] + [M[c].to_numpy() for c in cols])
        ry = M[y].to_numpy() - A @ np.linalg.lstsq(A, M[y].to_numpy(), rcond=None)[0]
        rx = M[x].to_numpy() - A @ np.linalg.lstsq(A, M[x].to_numpy(), rcond=None)[0]
        return float(np.corrcoef(ry, rx)[0, 1]), cols

    print(f"\n=== TEST 2 — CROSS-CELL at matched n={N_MATCHED} ({len(cc)} cells) ===")
    for ycol in ("rank90", "twonn"):
        raw = pearson(cc[ycol], cc["n_scenes_available"])
        pr, used = partial(ycol, "n_scenes_available", ["road_density", "lc_entropy"])
        print(f"{ycol:7s} rho(dim, captures) = {raw:+.3f}   "
              f"partial | {used} = {pr:+.3f}"
              if used else f"{ycol:7s} rho = {raw:+.3f} (no covariates available)")
    print(f"\nwrote {OUT_DIR}/dimension_density_ladder.parquet and "
          f"dimension_density_crosscell.parquet")


if __name__ == "__main__":
    main()
