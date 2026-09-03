#!/usr/bin/env python3
"""Stage-0 coverage-gap map for the non-road visual-corpus expansion.

Characterises where the 7.2M Mapillary frames UNDER-sample the Swiss landscape
(off-road / alpine / forest-interior / steep / under-represented STL types), so the
non-road harvest (Wikimedia first) can be gap-targeted instead of a blind dump.

v1 = DISTRIBUTION SKEW of images across strata (reveals the holes directly) + 2 km
occupied-cell spatial concentration. v2 (TODO) = area-normalised images-per-km² bias,
which needs a CH land reference grid (DEM/landcover/road) we don't yet have on disk.

Standalone, CPU-only, checkpoint-driven (skips if report exists unless --force).
NOT in run_pipeline.STEPS. Reads existing outputs; writes outputs/coverage_gap/.
"""
import os, sys, argparse
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
import numpy as np, pandas as pd

BASE = "/home/jubooz/landscape_signatures/graph_pipeline/outputs"
OUT = os.path.join(BASE, "coverage_gap")
MASTER = os.path.join(BASE, "landscape_embedding_analysis_master.parquet")
GEO = os.path.join(BASE, "geodata_enriched.parquet")
GRID_M = 2000  # spatial cell size (m, LV95)

ROAD_BINS = [0, 10, 25, 50, 100, 250, 500, 1000, np.inf]
ELEV_BINS = [-100, 500, 1000, 1500, 2000, 2500, 3000, 5000]
SLOPE_BINS = [0, 5, 15, 30, 90]


def _fmt(v):
    return f"{v:.2f}" if isinstance(v, float) else str(v)


def md(df, index=False):
    if index:
        df = df.reset_index()
    cols = [str(c) for c in df.columns]
    rows = ["| " + " | ".join(cols) + " |",
            "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, r in df.iterrows():
        rows.append("| " + " | ".join(_fmt(v) for v in r.values) + " |")
    return "\n".join(rows)


def banded(series, bins):
    cats = pd.cut(series, bins=bins, right=False)
    t = cats.value_counts(dropna=False).sort_index()
    df = t.rename("n").reset_index().rename(columns={"index": "band"})
    df["pct"] = 100 * df["n"] / df["n"].sum()
    df["cum_pct"] = df["pct"].cumsum()
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    report = os.path.join(OUT, "gap_report.md")
    if os.path.exists(report) and not args.force:
        print(f"[skip] {report} exists (use --force)"); return

    print("[load] master coords+STL+source ...")
    m = pd.read_parquet(MASTER, columns=[
        "global_index", "lv95_easting", "lv95_northing", "source",
        "point_stl_typology_name", "point_is_naturnahe", "is_duplicate_coord"])
    print("[load] geodata terrain ...")
    g = pd.read_parquet(GEO, columns=[
        "global_index", "nearest_road_distance_m", "elevation_m", "slope_deg",
        "in_forest", "landcover_class", "nearest_settlement_distance_m"])
    df = m.merge(g, on="global_index", how="left")
    del m, g
    n = len(df)
    valid = df["lv95_easting"].notna() & df["lv95_northing"].notna()
    print(f"[info] rows={n}  valid_coords={valid.sum()}")

    uniq_xy = df[["lv95_easting", "lv95_northing"]].drop_duplicates().shape[0]
    lines = [f"# Coverage-gap map (Stage-0, v1)\n",
             f"Frames: **{n:,}**  ·  valid coords: {valid.sum():,}  ·  "
             f"distinct (E,N): {uniq_xy:,}  ·  grid {GRID_M} m\n",
             "_v1 = distribution skew (reveals holes); area-normalised bias = v2 (needs CH land grid)._\n"]

    # --- 1. distance from road ---
    rb = banded(df["nearest_road_distance_m"], ROAD_BINS); rb.to_csv(f"{OUT}/strata_road.csv", index=False)
    offroad50 = 100 * (df["nearest_road_distance_m"] > 50).mean()
    offroad100 = 100 * (df["nearest_road_distance_m"] > 100).mean()
    lines += ["\n## 1. Distance from nearest road (the core bias)\n",
              md(rb),
              f"\n**Off-road >50 m: {offroad50:.2f}%  ·  >100 m: {offroad100:.2f}%** "
              f"→ harvest target: anything genuinely off the road network.\n"]

    # --- 2. elevation ---
    eb = banded(df["elevation_m"], ELEV_BINS); eb.to_csv(f"{OUT}/strata_elev.csv", index=False)
    alp15 = 100 * (df["elevation_m"] > 1500).mean(); alp20 = 100 * (df["elevation_m"] > 2000).mean()
    lines += ["\n## 2. Elevation\n", md(eb),
              f"\n**>1500 m: {alp15:.2f}%  ·  >2000 m: {alp20:.2f}%** → target: subalpine/alpine.\n"]

    # --- 3. slope ---
    sb = banded(df["slope_deg"], SLOPE_BINS); sb.to_csv(f"{OUT}/strata_slope.csv", index=False)
    lines += ["\n## 3. Slope (deg)\n", md(sb), "\n"]

    # --- 4. forest / landcover ---
    inf = 100 * df["in_forest"].mean()
    lc = df["landcover_class"].value_counts(dropna=False).head(12)
    lc_df = lc.rename("n").reset_index().rename(columns={"index": "landcover_class"})
    lc_df["pct"] = 100 * lc_df["n"] / n; lc_df.to_csv(f"{OUT}/strata_landcover.csv", index=False)
    lines += ["\n## 4. Forest / land cover\n",
              f"**in_forest: {inf:.2f}%** of frames.\n\n", md(lc_df), "\n"]

    # --- 5. STL landscape type ---
    stl = df.groupby("point_stl_typology_name").agg(
        n=("global_index", "size"), prop_naturnahe=("point_is_naturnahe", "mean")).reset_index()
    stl["pct"] = 100 * stl["n"] / n
    stl = stl.sort_values("n")
    stl.to_csv(f"{OUT}/strata_stl.csv", index=False)
    low = stl.head(15)
    lines += ["\n## 5. STL landscape type — 15 LEAST-covered (harvest priority)\n",
              md(low),
              "\n_prop_naturnahe high + low n = under-covered near-natural landscape → priority._\n"]

    # --- 6. spatial concentration (2 km occupied cells) ---
    v = df[valid]
    cx = (v["lv95_easting"] // GRID_M).astype("int64")
    cy = (v["lv95_northing"] // GRID_M).astype("int64")
    cell = cx * 100000 + cy
    cc = cell.value_counts()
    qs = cc.quantile([.5, .9, .99]).astype(int)
    pd.DataFrame({"cell": cc.index, "n": cc.values}).to_parquet(f"{OUT}/grid_2km_counts.parquet", index=False)
    lines += ["\n## 6. Spatial concentration (occupied 2 km cells)\n",
              f"- occupied cells: **{len(cc):,}**  (≈{len(cc)*4} km² touched of ~41,285 km² CH land)\n"
              f"- frames/cell: median {qs[.5]:,} · p90 {qs[.9]:,} · p99 {qs[.99]:,} · max {cc.max():,}\n"
              f"- thin cells (<10 frames): {(cc < 10).sum():,}  ·  (<3): {(cc < 3).sum():,}\n"
              "- _empty CH cells can't be enumerated without a land mask (v2)._\n"]

    # --- 7. the key off-road x alpine hole ---
    ct = pd.crosstab(pd.cut(df["elevation_m"], ELEV_BINS, right=False),
                     pd.cut(df["nearest_road_distance_m"], [0, 50, 100, 250, np.inf], right=False))
    ct.to_csv(f"{OUT}/crosstab_elev_x_road.csv")
    lines += ["\n## 7. Elevation × distance-from-road (the doubly-thin cells)\n",
              md(ct, index=True), "\n"]

    with open(report, "w") as f:
        f.write("\n".join(str(x) for x in lines))
    print(f"[done] wrote {report} + strata CSVs to {OUT}/")
    # echo the headline numbers
    print(f"\nOFF-ROAD >50m: {offroad50:.2f}%  >100m: {offroad100:.2f}%")
    print(f"ALPINE >1500m: {alp15:.2f}%  >2000m: {alp20:.2f}%   in_forest: {inf:.2f}%")
    print(f"occupied 2km cells: {len(cc):,}")


if __name__ == "__main__":
    main()
