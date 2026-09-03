"""
Preprocess graph-pipeline outputs into compact JSON / binary for the webapp.

Canonical = DIRECT RAW GRAPH CLUSTERING on native4096 (7B), zero DR, K=116.
The visual landscape is a CONTINUUM; the 116 Leiden communities partition that
gradient — they are NOT density modes (the certified gap found 0 persistent modes).
Reporting-language guard: "communities stable across the robustness checks are
treated as candidate landscape signatures", never "Leiden discovered signatures".

Inputs:  graph_pipeline/outputs/      Outputs: webapp/data/
Run:     /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python webapp/prepare_data.py
CPU-only; safe to run alongside GPU work (caps BLAS threads).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "graph_pipeline" / "outputs"
DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

TOTAL_IMAGES = 7_215_142
REF_LABELS = "leiden_native4096_k100_snn_jaccard_res100_seed0.npy"
# lat/lon grid (≈1.5 km over Switzerland) so the field renders over a web-mercator basemap
CLON = 0.02
CLAT = 0.0135

_done: list[str] = []
_skip: list[str] = []


def _write_json(name: str, obj) -> None:
    p = DATA_DIR / name
    with p.open("w") as f:
        json.dump(obj, f)
    _done.append(name)
    print(f"      wrote {name}  ({p.stat().st_size / 1024:,.1f} kB)")


def _records(df: pd.DataFrame) -> list[dict]:
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].round(6)
    return json.loads(df.to_json(orient="records"))


# --------------------------------------------------------------------------- #
# 1. Per-community table (116, native4096) from the signatures summary
# --------------------------------------------------------------------------- #
def export_clusters() -> pd.DataFrame:
    print("[clusters] cluster_signatures_summary.parquet (native4096, K=116) ...")
    df = pd.read_parquet(OUT_DIR / "cluster_signatures_summary.parquet")
    keep = [
        "cluster_id", "cluster_size",
        "overall_cluster_confidence", "seed_stability", "k_stability",
        "graph_stability", "resolution_stability",
        "spatial_coherence_score", "geodata_purity_score", "geodata_entropy",
        "negative_control_pvalue", "negative_control_qvalue",
        "dominant_typology_id", "dominant_typology_name", "typology_purity",
        "typology_entropy", "log2_enrichment", "binom_q",
        "consensus_co_association", "cross_paradigm_pass", "cross_paradigm_support",
        "modally_separated", "mean_top_responsibility",
        "nuisance_confounded", "nuisance_worst_field",
        "candidate_signature_flag", "overall_candidate_signature_score",
        "medoid_global_index",
    ]
    df = df[[c for c in keep if c in df.columns]].copy()
    df = df.sort_values("cluster_size", ascending=False).reset_index(drop=True)
    _write_json("clusters.json", _records(df))
    return df


# --------------------------------------------------------------------------- #
# 2. Run metadata — CURRENT numbers + continuum framing + clusterability gate
# --------------------------------------------------------------------------- #
def export_run_meta(clusters: pd.DataFrame) -> None:
    print("[run_meta] current native4096 / continuum framing ...")
    n_comm = int(len(clusters))
    n_cand = int(clusters.get("candidate_signature_flag", pd.Series(dtype=bool)).fillna(False).astype(bool).sum())

    def wmean(col):
        if col not in clusters.columns:
            return None
        w = clusters["cluster_size"].to_numpy(float)
        v = clusters[col].to_numpy(float)
        m = np.isfinite(v) & np.isfinite(w)
        return float(np.round((v[m] * w[m]).sum() / w[m].sum(), 4)) if m.any() else None

    idc = None
    idp = OUT_DIR / "id_extra_native4096.json"
    if idp.exists():
        idc = json.load(idp.open()).get("defensible_estimate", {}).get("robust_consensus_danco_ph")

    cl = {}
    cr_path = OUT_DIR / "clusterability_report_manifoldnull.json"
    if cr_path.exists():
        r = json.load(cr_path.open())
        cl = {
            "verdict": r.get("verdict"),
            "intrinsic_dim_full": r.get("intrinsic_dim_full"),
            "dip_nn_distance": r.get("dip_nn_distance"),
            "gap_statistic": r.get("gap_statistic"),
            "h0_gap_ratio": r.get("h0_gap_ratio"),
            "h0_n_persistent": r.get("h0_n_persistent"),
            "h0_largest_component_fraction": r.get("h0_largest_component_fraction"),
            "hdbscan_noise_pct_eom_range": r.get("hdbscan_noise_pct_eom_range"),
            "hdbscan_noise_pct_leaf_range": r.get("hdbscan_noise_pct_leaf_range"),
        }

    meta = {
        "total_images": TOTAL_IMAGES,
        "backbone": "DINOv3 ViT-7B/16",
        "n_communities": n_comm,
        "n_candidate_signatures": n_cand,
        "intrinsic_dim_corrected": idc,
        "candidate_framing": (
            "≈0 robustly-discrete signatures: the count is threshold-dependent "
            "(54→3 across the modal threshold). The 116 communities partition a "
            "continuum — they are NOT density modes."
        ),
        "reference_config": {
            "representation": "native4096 (raw embeddings, zero DR)",
            "k": 100, "graph_type": "snn_jaccard", "leiden_resolution": 1.0, "seed": 0,
        },
        "stability_mean": {
            "seed": wmean("seed_stability"),
            "k": wmean("k_stability"),
            "graph": wmean("graph_stability"),
            "resolution": wmean("resolution_stability"),
            "overall_confidence": wmean("overall_cluster_confidence"),
        },
        "clusterability": cl,
        "reporting_guard": (
            "Leiden identifies visual-embedding communities; communities stable across the "
            "robustness checks are treated as candidate landscape signatures."
        ),
    }
    _write_json("run_meta.json", meta)


# --------------------------------------------------------------------------- #
# 3. Medoids (canonical exemplar per community)
# --------------------------------------------------------------------------- #
def export_medoids() -> None:
    print("[medoids] cluster_medoids_res100.parquet ...")
    md = pd.read_parquet(OUT_DIR / "cluster_medoids_res100.parquet")

    def _split(x):
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return []
        return [s for s in str(x).split(",") if s][:30]

    rows = []
    for _, r in md.iterrows():
        row = {"cluster_id": int(r["cluster_id"]), "medoid_image_id": r.get("medoid_image_id")}
        for c in ("intra_mean_sim", "intra_p25_sim", "intra_p50_sim", "intra_p75_sim"):
            if c in md.columns and pd.notna(r[c]):
                row[c] = round(float(r[c]), 4)
        for c in ("top_nearest_image_ids", "random_sample_image_ids", "spatial_sample_image_ids"):
            if c in md.columns:
                row[c] = _split(r[c])
        rows.append(row)
    _write_json("medoids.json", rows)


# --------------------------------------------------------------------------- #
# 4. Unified lat/lon field grid: axis-1, majority community, localizability, edges
#    (rendered over a web-mercator basemap by deck.gl; the gradient centerpiece)
# --------------------------------------------------------------------------- #
def export_grid() -> None:
    print("[grid] unified lat/lon grid (axis-1 · community · localizability · edges) ...")
    import pyproj

    lab = np.load(OUT_DIR / REF_LABELS)
    n = lab.shape[0]
    K = int(lab.max()) + 1

    mf = pq.read_table(OUT_DIR / "manifest.parquet", columns=["lat", "lon"])
    lat = np.asarray(mf.column(0), float)
    lon = np.asarray(mf.column(1), float)

    def scatter_by_gi(parquet, key_col, val_col):
        t = pq.read_table(parquet, columns=[key_col, val_col])
        gi = np.asarray(t.column(0), np.int64)
        v = np.asarray(t.column(1), float)
        out = np.full(n, np.nan)
        m = (gi >= 0) & (gi < n)
        out[gi[m]] = v[m]
        return out

    axis1 = scatter_by_gi(OUT_DIR / "axis_atlas" / "axis_scores.parquet", "global_index_7b", "axis_01")
    loc = np.full(n, np.nan)
    lp = OUT_DIR / "localizability_per_image.parquet"
    if lp.exists():
        loc = scatter_by_gi(lp, "global_index", "localizability_corrected_k100")

    fin = np.isfinite(lat) & np.isfinite(lon)
    lat0, lat1 = np.percentile(lat[fin], [0.05, 99.95])
    lon0, lon1 = np.percentile(lon[fin], [0.05, 99.95])
    nx = int(np.ceil((lon1 - lon0) / CLON))
    ny = int(np.ceil((lat1 - lat0) / CLAT))
    ix = np.clip(((lon - lon0) / CLON).astype(np.int64), 0, nx - 1)
    iy = np.clip(((lat - lat0) / CLAT).astype(np.int64), 0, ny - 1)
    inb = fin & (lon >= lon0) & (lon <= lon1) & (lat >= lat0) & (lat <= lat1)
    cell = iy * nx + ix
    ncell = nx * ny

    cnt = np.bincount(cell[inb], minlength=ncell).astype(float)

    def cell_mean(field):
        m = inb & np.isfinite(field)
        s = np.bincount(cell[m], weights=field[m], minlength=ncell)
        c = np.bincount(cell[m], minlength=ncell).astype(float)
        out = np.full(ncell, np.nan)
        nz = c > 0
        out[nz] = s[nz] / c[nz]
        return out

    a_mean = cell_mean(axis1)
    l_mean = cell_mean(loc)

    # exact per-cell majority community
    key = cell[inb].astype(np.int64) * K + lab[inb].astype(np.int64)
    uk, kc_cnt = np.unique(key, return_counts=True)
    kc, kl = uk // K, uk % K
    maj = np.full(ncell, -1, np.int64)
    best = np.zeros(ncell)
    order = np.argsort(kc, kind="stable")
    for c_, l_, m_ in zip(kc[order], kl[order], kc_cnt[order]):
        if m_ > best[c_]:
            best[c_] = m_; maj[c_] = l_

    vm = inb & np.isfinite(axis1)
    cmean = np.bincount(lab[vm], weights=axis1[vm], minlength=K) / np.maximum(np.bincount(lab[vm], minlength=K), 1)

    # s16 perceptual-edge field: reproject LV95 cell centers -> lat/lon, rebin
    grad = np.full(ncell, np.nan)
    isedge = np.zeros(ncell, bool)
    gp = OUT_DIR / "gradient_field_grid.parquet"
    if gp.exists():
        gd = pd.read_parquet(gp)
        tr = pyproj.Transformer.from_crs(2056, 4326, always_xy=True)
        glon, glat = tr.transform(gd["e_center"].to_numpy(), gd["n_center"].to_numpy())
        gix = np.clip(((np.asarray(glon) - lon0) / CLON).astype(np.int64), 0, nx - 1)
        giy = np.clip(((np.asarray(glat) - lat0) / CLAT).astype(np.int64), 0, ny - 1)
        gcell = giy * nx + gix
        gv = gd["gradient_corrected"].to_numpy(float)
        # s16 renamed `is_edge` -> `gradient_quantile_flag` (2026-08-10); it is a
        # top-X% RANKING, not a test. Never fall back to an all-False flag
        # silently — that would draw an empty layer and look like "no edges".
        _ecol = next((c for c in ("gradient_quantile_flag", "is_edge")
                      if c in gd.columns), None)
        if _ecol is None:
            print(f"      WARNING: {gp} has no edge flag column "
                  f"(gradient_quantile_flag / is_edge) — edge layer left EMPTY")
        ge = gd[_ecol].to_numpy(bool) if _ecol else np.zeros(len(gd), bool)
        gsum = np.zeros(ncell); gn = np.zeros(ncell)
        np.add.at(gsum, gcell[np.isfinite(gv)], gv[np.isfinite(gv)])
        np.add.at(gn, gcell[np.isfinite(gv)], 1.0)
        np.logical_or.at(isedge, gcell[ge], True)
        nz = gn > 0
        grad[nz] = gsum[nz] / gn[nz]

    # Swiss-border occlusion for the trace/boundary grid: cross-border cells
    # (scrape margin) never reach the webapp
    import shapely
    _XXg, _YYg = np.meshgrid(lon0 + (np.arange(nx) + 0.5) * CLON,
                             lat0 + (np.arange(ny) + 0.5) * CLAT)
    chm = shapely.contains_xy(_ch_geom(), _XXg.ravel(), _YYg.ravel())
    print(f"      CH border filter: {int(((cnt > 0) & ~chm).sum()):,} non-Swiss cells dropped")

    cells = []
    for c_ in np.nonzero((cnt > 0) & chm)[0]:
        iy_, ix_ = divmod(int(c_), nx)
        cells.append({
            "x": ix_, "y": iy_,
            "axis1": (round(float(a_mean[c_]), 4) if np.isfinite(a_mean[c_]) else None),
            "cluster": int(maj[c_]),
            "count": int(cnt[c_]),
            "loc": (round(float(l_mean[c_]), 4) if np.isfinite(l_mean[c_]) else None),
            "grad": (round(float(grad[c_]), 4) if np.isfinite(grad[c_]) else None),
            "edge": bool(isedge[c_]),
        })
    payload = {
        "lon0": round(float(lon0), 5), "lat0": round(float(lat0), 5),
        "clon": CLON, "clat": CLAT, "nx": nx, "ny": ny, "n_cells": len(cells),
        "community_axis1_mean": [round(float(v), 4) for v in cmean],
        "axis1_label": "axis 1 — dominant cross-model gradient (agreement 0.98; naturalness ↔ urbanization)",
        "loc_label": "Localizability — geographic distinctiveness (s15, coverage-corrected)",
        "edge_label": "Perceptual-edge field — rate of change (s16, nugget-corrected variogram)",
        "cells": cells,
    }
    _write_json("gradient_grid.json", payload)


# --------------------------------------------------------------------------- #
# 4b. Smooth high-res field rasters (PNG) — rendered as deck.gl BitmapLayers.
#     Continuous fields are Gaussian-smoothed (Nadaraya–Watson) so the map reads
#     as a continuous surface; alpha fades where street-level coverage is sparse.
#     Also emits the WS1 local-intrinsic-dimension field (the geometry map).
# --------------------------------------------------------------------------- #
def _palette_rgb(K: int) -> np.ndarray:
    """Match the frontend buildPalette() HSL scheme for community colors."""
    import colorsys
    out = np.zeros((K, 3), np.uint8)
    for i in range(K):
        h = (((i * 47) + 17) % 360) / 360.0
        l = 0.62 if i % 2 else 0.55
        r, g, b = colorsys.hls_to_rgb(h, l, 0.7)
        out[i] = [int(r * 255), int(g * 255), int(b * 255)]
    return out


def export_rasters() -> None:
    print("[rasters] smooth high-res field PNGs (axis1 / loc / edges / ws1-ID / communities) ...")
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import colormaps
    from scipy.ndimage import gaussian_filter
    from scipy.stats import rankdata
    from PIL import Image
    import pyproj

    g = json.load((DATA_DIR / "gradient_grid.json").open())
    lon0, lat0, clon, clat, nxc, nyc = g["lon0"], g["lat0"], g["clon"], g["clat"], g["nx"], g["ny"]
    lon1, lat1 = lon0 + nxc * clon, lat0 + nyc * clat
    cmean = np.array(g["community_axis1_mean"], float)
    K = len(cmean)

    FCLON, FCLAT = 0.0012, 0.0008  # ~0.09 km fine grid
    SIGMA_CELLS = 2.0              # ~0.18 km bandwidth (was ~0.6 km — the real "low-res" cause)
    nx = int(np.ceil((lon1 - lon0) / FCLON)); ny = int(np.ceil((lat1 - lat0) / FCLAT))
    ncell = nx * ny
    print(f"      grid {nx}x{ny} (~0.09 km), sigma {SIGMA_CELLS} cells")

    # official Swiss border mask (alpha = 0 outside Switzerland)
    import shapely, geopandas as gpd
    _geom = gpd.read_file(ROOT / "geodata" / "switzerland.geojson").union_all()
    shapely.prepare(_geom)
    _XX, _YY = np.meshgrid(lon0 + (np.arange(nx) + 0.5) * FCLON,
                           lat0 + (np.arange(ny) + 0.5) * FCLAT)
    chmask = shapely.contains_xy(_geom, _XX.ravel(), _YY.ravel()).reshape(ny, nx)
    print(f"      CH border mask: {chmask.mean()*100:.0f}% of grid inside Switzerland")

    lab = np.load(OUT_DIR / REF_LABELS); n = lab.shape[0]
    mf = pq.read_table(OUT_DIR / "manifest.parquet", columns=["lat", "lon"])
    lat = np.asarray(mf.column(0), float); lon = np.asarray(mf.column(1), float)
    ix = np.clip(((lon - lon0) / FCLON).astype(np.int64), 0, nx - 1)
    iy = np.clip(((lat - lat0) / FCLAT).astype(np.int64), 0, ny - 1)
    inb = np.isfinite(lat) & np.isfinite(lon) & (lon >= lon0) & (lon < lon1) & (lat >= lat0) & (lat < lat1)
    cell = iy * nx + ix

    def scatter_gi(parquet, key, val):
        t = pq.read_table(parquet, columns=[key, val])
        gi = np.asarray(t.column(0), np.int64); v = np.asarray(t.column(1), float)
        out = np.full(n, np.nan); m = (gi >= 0) & (gi < n); out[gi[m]] = v[m]
        return out

    loc = scatter_gi(OUT_DIR / "localizability_per_image.parquet", "global_index", "localizability_corrected_k100")
    _axcols = [c for c in pq.read_schema(OUT_DIR / "axis_atlas" / "axis_scores.parquet").names
               if c.startswith("axis_")]
    n_axes_r = len(_axcols)                    # 32 after the 2026-07 refresh
    at = pq.read_table(OUT_DIR / "axis_atlas" / "axis_scores.parquet",
                       columns=["global_index_7b"] + _axcols)
    agi = np.asarray(at.column(0), np.int64)
    aok = (agi >= 0) & (agi < n)

    def axis_field(j):
        v = np.full(n, np.nan)
        v[agi[aok]] = np.asarray(at.column(j + 1), float)[aok]
        return v

    ws1id = np.full(n, np.nan)
    try:
        u = pq.read_table(OUT_DIR / "ws1_units.parquet", columns=["municipality"]).to_pandas()
        gg = pd.read_parquet(OUT_DIR / "ws1_unit_geometry.parquet")
        muni_pr = gg[gg.level == "municipality"].set_index("unit")["full_pr_id"].to_dict()
        ws1id = u["municipality"].astype("object").map(muni_pr).to_numpy(dtype=float)
    except Exception as e:
        print("   ws1 join skipped:", e)

    def smooth_field(field, sigma=SIGMA_CELLS):
        m = inb & np.isfinite(field)
        s = np.bincount(cell[m], weights=field[m], minlength=ncell).astype(float).reshape(ny, nx)
        c = np.bincount(cell[m], minlength=ncell).astype(float).reshape(ny, nx)
        sf = gaussian_filter(s, sigma); cf = gaussian_filter(c, sigma)
        val = np.full((ny, nx), np.nan); nz = cf > 1e-6; val[nz] = sf[nz] / cf[nz]
        return val, cf

    def alpha_from_cov(cf):
        pos = cf[cf > 0]
        p = np.percentile(pos, 55) if pos.size else 1.0
        return np.clip(cf / (p + 1e-9), 0, 1) ** 0.55

    def save_cmap(name, val, cf, cmap, diverging=False, rank=False):
        fin = np.isfinite(val)
        if rank:
            # quantile / histogram-equalized stretch: spread a skewed field evenly
            # across the colormap so spatial detail in the bulk becomes visible
            # (a linear 2-98 stretch wastes the range on rare heavy-tail outliers).
            t = np.full(val.shape, np.nan)
            nf = int(fin.sum())
            if nf:
                t[fin] = (rankdata(val[fin], method="average") - 1) / max(1, nf - 1)
        elif diverging:
            med = np.nanmedian(val); ad = np.nanpercentile(np.abs(val - med), 98)
            t = 0.5 + (val - med) / (2 * (ad + 1e-9))
        else:
            lo = np.nanpercentile(val, 2); hi = np.nanpercentile(val, 98)
            t = (val - lo) / (hi - lo + 1e-9)
        t = np.clip(np.nan_to_num(t, nan=0.0), 0, 1)
        rgba = (colormaps[cmap](t) * 255).astype(np.uint8)
        a = alpha_from_cov(cf); rgba[..., 3] = (a * 235).astype(np.uint8)
        rgba[~fin, 3] = 0; rgba[~chmask, 3] = 0          # coverage + official border mask
        Image.fromarray(rgba[::-1], "RGBA").save(DATA_DIR / name)  # flip so row 0 = north
        _done.append(name)

    for i in range(1, n_axes_r + 1):  # every shared axis as a smooth raster
        save_cmap(f"grad_axis_{i:02d}.png", *smooth_field(axis_field(i - 1)), cmap="coolwarm", diverging=True)
    # crisper bandwidth (~0.09 km) than the default 2.0 — localizability has full
    # 7.2M coverage so the finer field stays gap-free and resolves valley/road detail
    save_cmap("grad_loc.png", *smooth_field(loc, sigma=1.0), cmap="viridis", rank=True)
    if np.isfinite(ws1id).any():
        save_cmap("ws1_localid.png", *smooth_field(ws1id), cmap="magma")

    # 32 extended/finer 7B ICA axes (positional full-length scores from s_axes_extra)
    n_ica = 0
    _icap = OUT_DIR / "axes_extra" / "axes_extra_scores_full.npy"
    if _icap.exists():
        _S = np.load(_icap)  # (n, n_ica) float16, positional global_index
        n_ica = int(_S.shape[1])
        for j in range(n_ica):
            save_cmap(f"grad_ica_{j+1:02d}.png", *smooth_field(np.asarray(_S[:, j], float)),
                      cmap="coolwarm", diverging=True)
        del _S
        print(f"      wrote {n_ica} ICA-axis rasters")

    # s16 perceptual-edge field: reproject LV95 -> lon/lat, splat, smooth
    gp = OUT_DIR / "gradient_field_grid.parquet"
    if gp.exists():
        gd = pd.read_parquet(gp)
        tr = pyproj.Transformer.from_crs(2056, 4326, always_xy=True)
        glon, glat = tr.transform(gd["e_center"].to_numpy(), gd["n_center"].to_numpy())
        gix = np.clip(((np.asarray(glon) - lon0) / FCLON).astype(np.int64), 0, nx - 1)
        giy = np.clip(((np.asarray(glat) - lat0) / FCLAT).astype(np.int64), 0, ny - 1)
        gc = giy * nx + gix
        gv = gd["gradient_corrected"].to_numpy(float)
        ssum = np.zeros(ncell); scnt = np.zeros(ncell)
        ok = np.isfinite(gv)
        np.add.at(ssum, gc[ok], gv[ok]); np.add.at(scnt, gc[ok], 1.0)
        from scipy.ndimage import gaussian_filter as gf2
        sf = gf2(ssum.reshape(ny, nx), SIGMA_CELLS); cf = gf2(scnt.reshape(ny, nx), SIGMA_CELLS)
        val = np.full((ny, nx), np.nan); nz = cf > 1e-6; val[nz] = sf[nz] / cf[nz]
        save_cmap("grad_edges.png", val, cf, cmap="inferno", rank=True)

    # community fields (crisp, fine majority community)
    keyc = cell[inb].astype(np.int64) * K + lab[inb].astype(np.int64)
    uk, ck = np.unique(keyc, return_counts=True)
    kc, kl = uk // K, uk % K
    maj = np.full(ncell, -1, np.int64); best = np.zeros(ncell)
    order = np.argsort(kc, kind="stable")
    for c_, l_, m_ in zip(kc[order], kl[order], ck[order]):
        if m_ > best[c_]:
            best[c_] = m_; maj[c_] = l_
    majg = maj.reshape(ny, nx)
    fin = majg >= 0
    pal = _palette_rgb(K)

    # by gradient position (coolwarm of community mean axis-1)
    medc = np.nanmedian(cmean); adc = np.nanpercentile(np.abs(cmean - medc), 98)
    tt = np.clip(0.5 + (cmean[np.clip(majg, 0, K - 1)] - medc) / (2 * (adc + 1e-9)), 0, 1)
    rgba = (colormaps["coolwarm"](tt) * 255).astype(np.uint8)
    rgba[..., 3] = np.where(fin & chmask, 230, 0).astype(np.uint8)
    Image.fromarray(rgba[::-1], "RGBA").save(DATA_DIR / "grad_community.png"); _done.append("grad_community.png")

    # distinct palette
    rgbd = np.zeros((ny, nx, 4), np.uint8)
    rgbd[..., :3] = pal[np.clip(majg, 0, K - 1)]
    rgbd[..., 3] = np.where(fin & chmask, 230, 0).astype(np.uint8)
    Image.fromarray(rgbd[::-1], "RGBA").save(DATA_DIR / "grad_community_distinct.png"); _done.append("grad_community_distinct.png")

    _write_json("raster_meta.json", {
        "bounds": [round(lon0, 5), round(lat0, 5), round(lon1, 5), round(lat1, 5)],
        "nx": nx, "ny": ny,
        "layers": {
            "axis1": "grad_axis_01.png", "cluster_grad": "grad_community.png",
            "cluster_distinct": "grad_community_distinct.png", "edges": "grad_edges.png",
            "localizability": "grad_loc.png", "ws1_localid": "ws1_localid.png",
        },
        "smooth_layers": ["axis1", "edges", "localizability", "ws1_localid"],
        "n_axis_rasters": n_axes_r, "axis_png": "grad_axis_{:02d}.png",
        "n_ica": n_ica, "ica_png": "grad_ica_{:02d}.png", "border_masked": True,
    })


# --------------------------------------------------------------------------- #
# 4c. Archetypes (WS3a): dominant-archetype map + per-archetype meta/exemplars.
#     Built on the real 7.2M convex mixtures (s_archetypes --assign-full). The
#     map shows argmax-archetype per cell; the continuous mixture is the datum.
# --------------------------------------------------------------------------- #
def _short_from_synth(s):
    """Compress a VLM synthesis paragraph to a short display label."""
    import re
    if not s:
        return None
    s = re.sub(r"^.*?\b(?:is|are|shows?|depicts?|features?|captures?)\b\s+", "", s, count=1, flags=re.I)
    s = re.sub(r"^(?:a|an|the|predominantly|mostly|primarily|largely)\s+", "", s, flags=re.I)
    w = re.sub(r"[,.;:].*$", "", s).split()
    if len(w) < 3:
        w = s.split()
    if len(w) < 3:
        return None
    name = " ".join(w[:8]).rstrip(" ,.;:")
    return name[:1].upper() + name[1:]


def export_archetypes() -> None:
    apath = OUT_DIR / "archetypes" / "archetype_mixture_full.npy"
    rmp = DATA_DIR / "raster_meta.json"
    if not (apath.exists() and rmp.exists()):
        _skip.append("archetypes (mixture_full / raster_meta missing)"); return
    print("[archetypes] dominant-archetype map + per-archetype meta/exemplars ...")
    from PIL import Image
    rm = json.load(rmp.open())
    lon0, lat0, lon1, lat1 = rm["bounds"]; nx, ny = rm["nx"], rm["ny"]
    FCLON = (lon1 - lon0) / nx; FCLAT = (lat1 - lat0) / ny

    import shapely, geopandas as gpd
    _geom = gpd.read_file(ROOT / "geodata" / "switzerland.geojson").union_all()
    shapely.prepare(_geom)
    _XX, _YY = np.meshgrid(lon0 + (np.arange(nx) + 0.5) * FCLON, lat0 + (np.arange(ny) + 0.5) * FCLAT)
    chmask = shapely.contains_xy(_geom, _XX.ravel(), _YY.ravel()).reshape(ny, nx)

    M = np.load(apath, mmap_mode="r")            # (N, K) float16 convex mixtures
    n, K = M.shape
    dom = np.empty(n, np.int16)
    for s in range(0, n, 500000):
        e = min(s + 500000, n)
        dom[s:e] = np.asarray(M[s:e]).argmax(1).astype(np.int16)

    mf = pq.read_table(OUT_DIR / "manifest.parquet", columns=["lat", "lon"])
    lat = np.asarray(mf.column(0), float); lon = np.asarray(mf.column(1), float)
    ix = np.clip(((lon - lon0) / FCLON).astype(np.int64), 0, nx - 1)
    iy = np.clip(((lat - lat0) / FCLAT).astype(np.int64), 0, ny - 1)
    inb = np.isfinite(lat) & np.isfinite(lon) & (lon >= lon0) & (lon < lon1) & (lat >= lat0) & (lat < lat1)
    cell = iy * nx + ix; ncell = nx * ny

    key = cell[inb].astype(np.int64) * K + dom[inb].astype(np.int64)
    uk, ck = np.unique(key, return_counts=True)
    kc, kl = uk // K, uk % K
    maj = np.full(ncell, -1, np.int64); best = np.zeros(ncell)
    for c_, l_, m_ in zip(kc[np.argsort(kc, kind="stable")], kl[np.argsort(kc, kind="stable")], ck[np.argsort(kc, kind="stable")]):
        if m_ > best[c_]:
            best[c_] = m_; maj[c_] = l_
    pal = _palette_rgb(K); majg = maj.reshape(ny, nx); fin = majg >= 0
    vis = fin & chmask
    rgba = np.zeros((ny, nx, 4), np.uint8)        # transparent cells stay RGB 0 (no baked-in palette[0])
    rgba[vis, :3] = pal[np.clip(majg, 0, K - 1)][vis]
    rgba[..., 3] = np.where(vis, 230, 0).astype(np.uint8)
    Image.fromarray(rgba[::-1], "RGBA").save(DATA_DIR / "grad_archetype.png")
    _done.append("grad_archetype.png")

    am = json.load((OUT_DIR / "archetypes" / "archetype_meta.json").open())
    counts = np.bincount(dom[inb], minlength=K)
    # VLM characterization of the 48 archetypes (aaNN parts, 2026-07 refresh)
    cjp = OUT_DIR / "vlm_characterization" / "characterization.json"
    char = json.load(cjp.open()).get("archetypes", {}) if cjp.exists() else {}
    arch = []
    n_named = 0
    for k in range(K):
        ex = [int(g) for g in am.get("exemplars", {}).get(str(k), [])][:8]
        msk = inb & (dom == k)
        clat = float(np.nanmean(lat[msk])) if msk.any() else None
        clon = float(np.nanmean(lon[msk])) if msk.any() else None
        entry = char.get(f"aa{k:02d}") or {}
        vlm_syn = {m: (mm.get("synthesis") or "")[:700]
                   for m, mm in entry.get("per_model", {}).items()
                   if mm.get("synthesis")}
        vlm_name = (_short_from_synth(vlm_syn.get("qwen3.5")
                                      or vlm_syn.get("gemma4-e4b"))
                    if vlm_syn else None)
        n_named += bool(vlm_name)
        arch.append({"i": k, "n_dominant": int(counts[k]),
                     "centroid": [round(clon, 4), round(clat, 4)] if clon is not None else None,
                     "exemplars": ex,
                     "vlm_name": vlm_name,
                     "vlm_synthesis": vlm_syn or None,
                     "vlm_agreement": (entry.get("agreement") or "")[:400] or None})
    if n_named:
        print(f"      {n_named}/{K} archetypes carry VLM names/syntheses")
    _write_json("archetypes.json", {"k": K, "varexp": am.get("varexp"), "n_fit": am.get("n_fit"),
                                    "note": "K archetypes (convex hull); each image is a MIXTURE. "
                                            "Map shows argmax per cell; low varexp ⇒ continuum (no pure types). "
                                            "K=48 is a granularity convention, not a discovery: the 2026-07-08 "
                                            "K-sweep (8→128, held-out, pre-stated rule) found NO natural K — "
                                            "varexp rises smoothly, random anchors converge to fitted corners "
                                            "at high K, mixtures never purify (outputs/archetypes/k_sweep/).",
                                    "archetypes": arch})
    rm.setdefault("layers", {})["dom_archetype"] = "grad_archetype.png"
    json.dump(rm, rmp.open("w"))

    src = OUT_DIR / "archetype_images"; dst = DATA_DIR / "archetype_thumbs"; dst.mkdir(exist_ok=True)
    seen, nt = set(), 0
    for a_ in arch:
        for g in a_["exemplars"]:
            if g in seen:
                continue
            seen.add(g); sp = src / f"{g}.jpg"; op = dst / f"{g}.jpg"
            if op.exists():
                nt += 1; continue
            if not sp.exists():
                continue
            try:
                im = Image.open(sp).convert("RGB"); im.thumbnail((300, 300)); im.save(op, quality=80); nt += 1
            except Exception:
                pass
    print(f"      archetypes.json (K={K}, varexp={am.get('varexp')}) + grad_archetype.png + {nt} exemplar thumbs")


# --------------------------------------------------------------------------- #
# 4c². High-resolution KRIGED field rasters (the headline field plates).
#      Finer grid than 4b (~60 m) + local ordinary kriging (exponential
#      variogram, kNN neighborhoods) so the field covers ALL of Switzerland —
#      no coverage holes, no alpha fade. Sources are per-image (7.2M rows) for
#      the all-axes signature field and the WS1 h3-r6 hexes (finest uniform
#      level with intrinsic-dim estimates) for local dimension.
# --------------------------------------------------------------------------- #
HRCLON, HRCLAT = 0.0008, 0.00055  # ~60 m cells


def _lonlat_to_m(lon, lat, lat_mid=46.8):
    return np.column_stack([np.asarray(lon, float) * 111_320.0 * np.cos(np.radians(lat_mid)),
                            np.asarray(lat, float) * 110_540.0])


def _fit_variogram(xy_m, v, rng, n_pairs=200_000, max_h=20_000.0, nbins=24):
    """Empirical semivariogram of standardized values + exponential-model fit.
    Returns (nugget, psill, range_m) for gamma(h) = nug + psill*(1-exp(-h/r))."""
    from scipy.optimize import curve_fit
    n = len(v)
    if n * (n - 1) // 2 <= n_pairs:  # small support: use all pairs
        ii, jj = np.triu_indices(n, k=1)
    else:
        ii = rng.integers(0, n, n_pairs); jj = rng.integers(0, n, n_pairs)
        m = ii != jj; ii, jj = ii[m], jj[m]
    h = np.hypot(xy_m[ii, 0] - xy_m[jj, 0], xy_m[ii, 1] - xy_m[jj, 1])
    g = 0.5 * (v[ii] - v[jj]) ** 2
    m = h < max_h
    h, g = h[m], g[m]
    bins = np.linspace(0, max_h, nbins + 1)
    bi = np.clip(np.digitize(h, bins) - 1, 0, nbins - 1)
    cnt = np.bincount(bi, minlength=nbins)
    gm = np.bincount(bi, weights=g, minlength=nbins) / np.maximum(cnt, 1)
    hc = 0.5 * (bins[:-1] + bins[1:])
    ok = cnt > 30
    sill0 = float(np.nanmean(gm[ok][-5:])) if ok.sum() >= 5 else float(np.nanmean(gm[ok])) or 1.0

    def model(hh, nug, psill, r):
        return nug + psill * (1 - np.exp(-hh / np.maximum(r, 1.0)))

    try:
        p, _ = curve_fit(model, hc[ok], gm[ok], p0=[0.1 * sill0, 0.9 * sill0, max_h / 4],
                         bounds=([0, 1e-9, 100], [2 * sill0 + 1e-9, 3 * sill0 + 1e-9, 3 * max_h]),
                         maxfev=20_000)
        nug, psill, rng_m = (float(x) for x in p)
    except Exception:
        nug, psill, rng_m = 0.1 * sill0, 0.9 * sill0, max_h / 4
    return nug, psill, rng_m


def _krige_fill(pred_xy_m, sup_xy_m, sup_v, rng, k=32, batch=4000, label=""):
    """Local ordinary kriging: exponential variogram + kNN neighborhoods,
    batched (B,k+1,k+1) solves. Returns predictions at pred_xy_m."""
    from scipy.spatial import cKDTree
    mu, sd = float(np.mean(sup_v)), float(np.std(sup_v)) or 1.0
    vz = (sup_v - mu) / sd
    nug, psill, rng_m = _fit_variogram(sup_xy_m, vz, rng)
    print(f"      [krige{label}] support {len(sup_v):,} · variogram nug {nug:.3f} "
          f"psill {psill:.3f} range {rng_m/1000:.1f} km · predicting {len(pred_xy_m):,} cells")
    gamma = lambda h: nug + psill * (1 - np.exp(-h / max(rng_m, 1.0)))
    k = min(k, len(sup_v) - 1)
    tree = cKDTree(sup_xy_m)
    out = np.empty(len(pred_xy_m))
    eye = np.eye(k) * (1e-6 * (nug + psill))
    for s in range(0, len(pred_xy_m), batch):
        e = min(s + batch, len(pred_xy_m))
        d, idx = tree.query(pred_xy_m[s:e], k=k, workers=-1)
        nb = sup_xy_m[idx]                                   # (B,k,2)
        dd = np.linalg.norm(nb[:, :, None, :] - nb[:, None, :, :], axis=-1)  # (B,k,k)
        B = e - s
        A = np.zeros((B, k + 1, k + 1))
        A[:, :k, :k] = gamma(dd) + eye
        A[:, k, :k] = 1.0; A[:, :k, k] = 1.0
        b = np.ones((B, k + 1))
        b[:, :k] = gamma(d)
        try:
            w = np.linalg.solve(A, b[..., None])[:, :k, 0]
        except np.linalg.LinAlgError:
            w = (np.linalg.pinv(A) @ b[..., None])[:, :k, 0]
        out[s:e] = np.einsum("bk,bk->b", w, vz[idx])
    return out * sd + mu


def _adaptive_defacet(out, fill2, obs2, sigmas=(1.5, 3, 6, 12, 24, 48), c=0.5):
    """Distance-adaptive smoothing of the KRIGED region only. kNN-local kriging
    is near-constant within each 'same neighbor set' zone, which reads as
    tessellation where supports are km apart; a fixed small blur cannot fix it.
    Here the bandwidth grows with distance-to-data (sigma = c * dist, clipped),
    interpolated between a Gaussian pyramid's levels — crisp at the data
    boundary, honestly smooth deep in coverage gaps. Observed cells untouched."""
    from scipy.ndimage import distance_transform_edt, gaussian_filter
    fin = np.isfinite(out)
    base = np.where(fin, out, 0.0).astype(np.float32)
    w = fin.astype(np.float32)
    levels = [gaussian_filter(base, s) / np.maximum(gaussian_filter(w, s), 1e-9)
              for s in sigmas]
    dist = distance_transform_edt(~obs2).astype(np.float32)
    tgt = np.clip(dist * c, sigmas[0], sigmas[-1])
    ls = np.log(np.asarray(sigmas, np.float32))
    lt = np.log(tgt).ravel()
    idx = np.clip(np.searchsorted(ls, lt) - 1, 0, len(sigmas) - 2)
    f = ((lt - ls[idx]) / (ls[idx + 1] - ls[idx])).astype(np.float32)
    L = np.stack([lv.ravel() for lv in levels])
    cols = np.arange(L.shape[1])
    sm = ((1 - f) * L[idx, cols] + f * L[idx + 1, cols]).reshape(out.shape)
    o = out.copy()
    o[fill2] = sm[fill2]
    return o


# The signature field: ALL 32 registered cross-model axes rendered at once.
# A spatial PCA over the regionally-smoothed axis fields gives the top-3
# GEOGRAPHIC modes of the full atlas (no axes are hand-picked; the geographic
# variance spectrum is nearly flat, so no single "dominant" gradient exists);
# each cell is colored by its position along those modes in perceptually-uniform
# Oklab, so color distance tracks full 32-axis signature distance. Superseded
# designs, both rejected on visual + metric evidence: a single-axis linear ramp,
# and a 3-hand-picked-axes dominant-pole quantization (argmax erased 29 axes and
# the axes' true variance shares).
# Regional smoothing bandwidth, HR cells. 8 cells ~ 480 m — viable ONLY on the
# capture-residualized scores (below). The 2026-07-08 sweeps: on RAW scores,
# sigma<=8 flickers segment-to-segment (session-correlated capture noise —
# one uploader's sequence shifts a whole road segment) capping resolution at
# sigma=12 (~720 m); residualization removes the flicker. sigma=5 (~300 m) was
# BUILT and REJECTED at plate scale: isolated 1-2-frame cells survive the
# quantile stretch as saturated speckle. sigma=21 (~1.3 km) reads blurry.
SIG_BANDWIDTH = 8.0
# A cell counts as OBSERVED support only with >= this many frames; below it
# the cell is kriged from neighbors instead. Frames come in img1/img2 pairs
# (two crops per capture, same coords), so 2 frames = ONE capture (cnt==3 is
# impossible); 4 = at least two independent captures. Single-capture cells
# (4.1% of support, 2026-07-08) were the residual speckle — one atypical
# capture rendered as saturated dots the NW smoothing couldn't dilute.
SIG_MIN_FRAMES = 4
# Capture-nuisance factors residualized out of the axis scores for the plate
# (registered s11b nuisance fields + capture month). Coefficients are
# estimated WITHIN 60 m cells (place fixed effects absorb geography, so a
# snowy region or a provider's coverage pattern cannot leak into the betas);
# residual = score - (X - X_bar) @ beta keeps each axis's mean level.
SIG_RESID_FACTORS = ["source", "source_dataset", "image_type", "is_ugc",
                     "suffix", "capture_month"]
# Landmark pins on the color key are a VERIFICATION OVERLAY, not inputs: the
# candidate pool is the full pre-registered LABES landmark set
# (config/labes_landmarks.yaml, 25 hold-out points spanning the six
# biogeographic regions); the shown subset is a deterministic farthest-point
# sample (K=8) in the rendered color space. A hand-picked 7-place list (and a
# landmark-based hue anchor) was rejected 2026-07-08: editorial selection must
# not be an input to the map. Orientation now comes from registered axes only.


def _oklab_to_lrgb(L, a, b):
    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b
    l, m, s = l_ ** 3, m_ ** 3, s_ ** 3
    return (4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
            -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
            -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s)


def _srgb_encode(x):
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.clip(x, 0, None) ** (1 / 2.4) - 0.055)


def _oklab_render(L, a, b):
    """Oklab -> sRGB u8 with chroma-only gamut fit (lightness never distorted)."""
    a = a.copy(); b = b.copy()
    for _ in range(10):
        r, g, b2 = _oklab_to_lrgb(L, a, b)
        bad = (r < 0) | (r > 1) | (g < 0) | (g > 1) | (b2 < 0) | (b2 > 1)
        if not bad.any():
            break
        a[bad] *= 0.88; b[bad] *= 0.88
    r, g, b2 = (_srgb_encode(np.clip(c, 0, 1)) for c in _oklab_to_lrgb(L, a, b))
    return ((np.stack([r, g, b2], -1)) * 255).astype(np.uint8), a, b


def _quantile_map(train, x, npts=2001):
    """Monotone quantile stretch to [-1, 1], ESTIMATED on `train` (the ~300 m
    observed blocks — geographic fairness) and APPLIED to `x` by interpolation.
    A global rank-equalize over all raster cells was tried and rejected: the
    smoothing halo + kriged fill hold huge masses of near-tied values that
    ranking tears into visible terraces, and 60 m observed cells over-weight
    dense urban road grids (half the color volume went to developed land)."""
    qs = np.linspace(0.0, 1.0, npts)
    xs = np.quantile(train, qs)
    xs, idx = np.unique(xs, return_index=True)
    return np.interp(x, xs, qs[idx] * 2 - 1)


def build_axis_scores_resid() -> "Path":
    """Capture-nuisance residualization of the 32 axis scores (plate input).
    Within-place fixed-effects regression: SIG_RESID_FACTORS coefficients are
    identified ONLY from frames sharing the same ~60 m cell, then subtracted
    with global-mean centering. Artifact-gated: skips if the parquet exists.
    Diagnostics (within-cell R^2 per axis) go to axis_scores_resid_meta.json —
    axis 1 is ~80% capture noise within-place (viewing direction), median ~7%."""
    import pyarrow as pa
    out_p = OUT_DIR / "axis_atlas" / "axis_scores_resid.parquet"
    if out_p.exists():
        return out_p
    print("[axis-resid] building capture-residualized axis scores ...")
    rm = json.load((DATA_DIR / "raster_meta.json").open())
    lon0, lat0, lon1, lat1 = rm["bounds"]
    nx = int(np.ceil((lon1 - lon0) / HRCLON)); ny = int(np.ceil((lat1 - lat0) / HRCLAT))
    man = pq.read_table(OUT_DIR / "manifest.parquet",
                        columns=["lat", "lon", "capture_date"] +
                                [f for f in SIG_RESID_FACTORS if f != "capture_month"]).to_pandas()
    n = len(man)
    man["capture_month"] = pd.to_datetime(man["capture_date"], errors="coerce").dt.month.astype("string")
    lat = man["lat"].to_numpy(float); lon = man["lon"].to_numpy(float)
    inb = np.isfinite(lat) & np.isfinite(lon) & (lon >= lon0) & (lon < lon1) & (lat >= lat0) & (lat < lat1)
    ix = np.clip(np.nan_to_num((lon - lon0) / HRCLON, nan=0).astype(np.int64), 0, nx - 1)
    iy = np.clip(np.nan_to_num((lat - lat0) / HRCLAT, nan=0).astype(np.int64), 0, ny - 1)
    cell = iy * nx + ix
    t = pq.read_table(OUT_DIR / "axis_atlas" / "axis_scores.parquet")
    acols = [c for c in t.schema.names if c.startswith("axis_")]
    A = len(acols)
    gi = np.asarray(t.column("global_index_7b"), np.int64)
    okg = (gi >= 0) & (gi < n)
    Y = np.full((n, A), np.nan, np.float32)
    for j, c in enumerate(acols):
        Y[gi[okg], j] = np.asarray(t.column(c), np.float32)[okg]
    del t
    scored = np.isfinite(Y).all(axis=1)
    est = scored & inb
    codes_all, level_names = [], []
    for f in SIG_RESID_FACTORS:
        s = man[f].astype("string").fillna("NA")
        cats = s.value_counts().index.tolist()
        codes_all.append(pd.Categorical(s, categories=cats).codes.astype(np.int16))
        level_names.append([f"{f}={c}" for c in cats])
    p_off, cols = [], []
    for names in level_names:
        p_off.append(len(cols)); cols.extend(names[1:])
    P = len(cols)

    def x_chunk(rows):
        X = np.zeros((len(rows), P), np.float32)
        for f_i, code in enumerate(codes_all):
            c = code[rows]; nz = c > 0
            X[np.flatnonzero(nz), p_off[f_i] + c[nz] - 1] = 1.0
        return X

    est_idx = np.flatnonzero(est)
    cell_e = cell[est_idx]
    cnt = np.bincount(cell_e, minlength=nx * ny).astype(np.float64)
    nzc = cnt > 0
    cmY = np.zeros((nx * ny, A), np.float32)
    for j in range(A):
        s = np.bincount(cell_e, weights=Y[est_idx, j].astype(np.float64), minlength=nx * ny)
        cmY[nzc, j] = (s[nzc] / cnt[nzc]).astype(np.float32)
    cmX = np.zeros((nx * ny, P), np.float32)
    for f_i, code in enumerate(codes_all):
        c = code[est_idx]
        for lv in range(1, len(level_names[f_i])):
            s = np.bincount(cell_e[c == lv], minlength=nx * ny)
            cmX[nzc, p_off[f_i] + lv - 1] = (s[nzc] / cnt[nzc]).astype(np.float32)
    G = np.zeros((P, P)); B = np.zeros((P, A))
    ss_tot = np.zeros(A); ss_res = np.zeros(A)
    CH = 2_000_000
    for s0 in range(0, len(est_idx), CH):
        rows = est_idx[s0:s0 + CH]
        Xd = x_chunk(rows) - cmX[cell[rows]]
        Yd = Y[rows] - cmY[cell[rows]]
        G += Xd.T.astype(np.float64) @ Xd.astype(np.float64)
        B += Xd.T.astype(np.float64) @ Yd.astype(np.float64)
        ss_tot += (Yd.astype(np.float64) ** 2).sum(0)
    lam = 1e-8 * np.trace(G) / P
    beta = np.linalg.solve(G + lam * np.eye(P), B)
    for s0 in range(0, len(est_idx), CH):
        rows = est_idx[s0:s0 + CH]
        Xd = x_chunk(rows) - cmX[cell[rows]]
        Yd = Y[rows] - cmY[cell[rows]]
        ss_res += ((Yd - Xd @ beta.astype(np.float32)).astype(np.float64) ** 2).sum(0)
    r2w = 1 - ss_res / np.maximum(ss_tot, 1e-9)
    print(f"      within-cell R^2: min {r2w.min():.3f} · median {np.median(r2w):.3f} · max {r2w.max():.3f}")
    sc_idx = np.flatnonzero(scored)
    xbar = np.zeros(P, np.float32)
    for s0 in range(0, len(est_idx), CH):
        xbar += x_chunk(est_idx[s0:s0 + CH]).sum(0) / len(est_idx)
    for s0 in range(0, len(sc_idx), CH):
        rows = sc_idx[s0:s0 + CH]
        Y[rows] -= (x_chunk(rows) - xbar) @ beta.astype(np.float32)
    pq.write_table(pa.table({"global_index_7b": sc_idx.astype(np.int64),
                             **{c: Y[sc_idx, j] for j, c in enumerate(acols)}}),
                   out_p, compression="zstd")
    json.dump({"factors": SIG_RESID_FACTORS, "n_design_cols": int(P),
               "estimation": "within-60m-cell fixed effects, on-grid fully-scored frames",
               "n_estimation_rows": int(est.sum()),
               "within_r2_by_axis": [round(float(x), 4) for x in r2w],
               "ridge": float(lam)},
              (OUT_DIR / "axis_atlas" / "axis_scores_resid_meta.json").open("w"), indent=1)
    print(f"      wrote {out_p.name} ({out_p.stat().st_size/1024/1024:.0f} MB) + meta")
    return out_p


def export_hr_fields() -> None:
    """The kriged plates (ONLY where kriging was asked for): the all-axes
    signature field (spatial PCA of the 32 registered axes -> Oklab color) and
    the WS1 local dimension. Localizability is per-point (points.bin v3) and
    rate-of-change stays the observed s16 raster — neither is interpolated.
    MUST run after export_rasters + export_archetypes (it updates raster_meta)."""
    print("[hr-fields] kriged plates: all-axes signature field + local dimension ...")
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import colormaps
    from scipy.ndimage import gaussian_filter
    from scipy.stats import rankdata
    from PIL import Image
    import shapely, geopandas as gpd

    rmp = DATA_DIR / "raster_meta.json"
    rm = json.load(rmp.open())
    lon0, lat0, lon1, lat1 = rm["bounds"]
    nx = int(np.ceil((lon1 - lon0) / HRCLON)); ny = int(np.ceil((lat1 - lat0) / HRCLAT))
    ncell = nx * ny
    rng = np.random.default_rng(0)
    print(f"      HR grid {nx}x{ny} (~60 m), kriged fill inside the CH border")

    _geom = gpd.read_file(ROOT / "geodata" / "switzerland.geojson").union_all()
    shapely.prepare(_geom)
    gx = lon0 + (np.arange(nx) + 0.5) * HRCLON
    gy = lat0 + (np.arange(ny) + 0.5) * HRCLAT
    _XX, _YY = np.meshgrid(gx, gy)
    chmask = shapely.contains_xy(_geom, _XX.ravel(), _YY.ravel()).reshape(ny, nx)
    cell_lon = _XX.ravel(); cell_lat = _YY.ravel()

    mf = pq.read_table(OUT_DIR / "manifest.parquet", columns=["lat", "lon"])
    lat = np.asarray(mf.column(0), float); lon = np.asarray(mf.column(1), float)
    n = lat.shape[0]
    ix = np.clip(((lon - lon0) / HRCLON).astype(np.int64), 0, nx - 1)
    iy = np.clip(((lat - lat0) / HRCLAT).astype(np.int64), 0, ny - 1)
    inb = np.isfinite(lat) & np.isfinite(lon) & (lon >= lon0) & (lon < lon1) & (lat >= lat0) & (lat < lat1)
    cell = iy * nx + ix

    def scatter_gi(parquet, key, val):
        t = pq.read_table(parquet, columns=[key, val])
        gi = np.asarray(t.column(0), np.int64); v = np.asarray(t.column(1), float)
        out = np.full(n, np.nan); m = (gi >= 0) & (gi < n); out[gi[m]] = v[m]
        return out

    def field_grid(per_img, sigma):
        """Bin per-image values on the HR grid; return raw cell means + count
        and the Nadaraya-Watson smoothed field + smoothed coverage."""
        m = inb & np.isfinite(per_img)
        s = np.bincount(cell[m], weights=per_img[m], minlength=ncell).astype(float)
        c = np.bincount(cell[m], minlength=ncell).astype(float)
        raw = np.full(ncell, np.nan); nz = c > 0; raw[nz] = s[nz] / c[nz]
        sf = gaussian_filter(s.reshape(ny, nx), sigma); cf = gaussian_filter(c.reshape(ny, nx), sigma)
        val = np.full((ny, nx), np.nan); vz = cf > 1e-6; val[vz] = sf[vz] / cf[vz]
        return raw, c, val, cf

    def krige_gaps(val, raw, c, stride=3, label=""):
        """Fill NaN cells inside CH by ordinary kriging from block-aggregated
        observed cells (stride x stride blocks keep the support tractable)."""
        obs = c > 0
        bx = (np.arange(ncell) % nx) // stride
        by = (np.arange(ncell) // nx) // stride
        bkey = by * (nx // stride + 1) + bx
        bs = np.bincount(bkey[obs], weights=(raw * c)[obs])
        bc = np.bincount(bkey[obs], weights=c[obs])
        blon = np.bincount(bkey[obs], weights=(cell_lon * c)[obs])
        blat = np.bincount(bkey[obs], weights=(cell_lat * c)[obs])
        bnz = bc > 0
        sup_v = bs[bnz] / bc[bnz]
        sup_xy = _lonlat_to_m(blon[bnz] / bc[bnz], blat[bnz] / bc[bnz])
        fill = ~np.isfinite(val).ravel() & chmask.ravel()
        pred_xy = _lonlat_to_m(cell_lon[fill], cell_lat[fill])
        pv = _krige_fill(pred_xy, sup_xy, sup_v, rng, label=label)
        out = val.copy().ravel()
        out[fill] = pv
        return _adaptive_defacet(out.reshape(ny, nx), fill.reshape(ny, nx),
                                 (c > 0).reshape(ny, nx))

    def save_png(name, val, cmap, diverging=False, rank=False):
        fin = np.isfinite(val)
        if rank:
            t = np.full(val.shape, np.nan)
            nf = int(fin.sum())
            if nf:
                t[fin] = (rankdata(val[fin], method="average") - 1) / max(1, nf - 1)
        elif diverging:
            med = np.nanmedian(val); ad = np.nanpercentile(np.abs(val - med), 98)
            t = 0.5 + (val - med) / (2 * (ad + 1e-9))
        else:
            lo = np.nanpercentile(val, 2); hi = np.nanpercentile(val, 98)
            t = (val - lo) / (hi - lo + 1e-9)
        t = np.clip(np.nan_to_num(t, nan=0.0), 0, 1)
        rgba = (colormaps[cmap](t) * 255).astype(np.uint8)
        rgba[..., 3] = np.where(fin & chmask, 235, 0).astype(np.uint8)
        Image.fromarray(rgba[::-1], "RGBA").save(DATA_DIR / name)
        _done.append(name)
        print(f"      wrote {name}  ({(DATA_DIR / name).stat().st_size / 1024 / 1024:.1f} MB)")

    # --- the signature field: all 32 axes -> 3 spatial modes -> Oklab -------- #
    # PLATE INPUT = capture-residualized scores (build_axis_scores_resid) —
    # the single-axis rasters/grids stay on the RAW registered scores. Every
    # axis field is binned at ~60 m and smoothed to SIG_BANDWIDTH cells
    # (count-weighted). The spatial PCA and the per-channel quantile stretch
    # are FIT on ~300 m observed blocks (unweighted blocks = geographic
    # fairness; 60 m cells would over-weight dense urban road grids), then
    # APPLIED to the observed 60 m cells; unobserved cells inside CH are
    # kriged. Channels: mode 1 -> lightness, modes 2+3 -> the Oklab hue
    # plane; deterministic mode signs (top-loading axis positive).
    t = pq.read_table(build_axis_scores_resid())
    acols = [c_ for c_ in t.schema.names if c_.startswith("axis_")]
    A = len(acols)
    gi_ax = np.asarray(t.column("global_index_7b"), np.int64)
    ok_gi = (gi_ax >= 0) & (gi_ax < n)
    print(f"      [signature] {len(gi_ax):,} scored frames x {A} axes")
    m_ax = np.zeros(n, bool); m_ax[gi_ax[ok_gi]] = True
    for c_ in acols:                       # frames finite in EVERY axis
        v = np.full(n, np.nan, np.float32)
        v[gi_ax[ok_gi]] = np.asarray(t.column(c_), np.float32)[ok_gi]
        m_ax &= np.isfinite(v)
    m_ax &= inb
    cnt = np.bincount(cell[m_ax], minlength=ncell).astype(np.float64)
    obs = cnt >= SIG_MIN_FRAMES
    obs_idx = np.flatnonzero(obs)
    wf = gaussian_filter(cnt.reshape(ny, nx), SIG_BANDWIDTH).ravel()
    SM = np.empty((A, len(obs_idx)), np.float32)         # smoothed fields AT observed cells
    for j, c_ in enumerate(acols):
        v = np.full(n, np.nan, np.float32)
        v[gi_ax[ok_gi]] = np.asarray(t.column(c_), np.float32)[ok_gi]
        s = np.bincount(cell[m_ax], weights=v[m_ax].astype(np.float64), minlength=ncell)
        sf = gaussian_filter(s.reshape(ny, nx), SIG_BANDWIDTH).ravel()
        SM[j] = (sf[obs_idx] / wf[obs_idx]).astype(np.float32)
    del t, v, s, sf, wf
    # ~300 m observed blocks: the FIT set for PCA + quantile stretch
    STRIDE_FIT = 5
    bx = (obs_idx % nx) // STRIDE_FIT
    by = (obs_idx // nx) // STRIDE_FIT
    bkey = by * (nx // STRIDE_FIT + 1) + bx
    ukey, binv = np.unique(bkey, return_inverse=True)
    bw = cnt[obs_idx]
    bwsum = np.bincount(binv, weights=bw)
    BM = np.empty((len(ukey), A), np.float32)
    for j in range(A):
        BM[:, j] = np.bincount(binv, weights=SM[j] * bw) / bwsum
    mu_ax = BM.mean(0); sd_ax = BM.std(0) + 1e-9
    Zb = (BM - mu_ax) / sd_ax
    evals, evecs = np.linalg.eigh((Zb.T @ Zb) / len(Zb))
    o_ = np.argsort(evals)[::-1]
    evals, evecs = evals[o_], evecs[:, o_]
    varexp = (evals / evals.sum())[:3]
    W = evecs[:, :3].copy()
    for kpc in range(3):                   # deterministic sign: top axis positive
        if W[int(np.argmax(np.abs(W[:, kpc]))), kpc] < 0:
            W[:, kpc] *= -1
    Pb = Zb @ W                            # block-level modes: the stretch's train set
    print(f"      [signature] varexp {np.round(varexp, 3).tolist()} "
          f"(cum3 {varexp.sum():.2f}) · fit on {len(ukey):,} ~300 m blocks "
          f"({int(obs.sum()):,} observed 60 m cells)")
    # observed 60 m cells projected onto the modes; everything else kriged
    chan = np.full((3, ncell), np.nan, np.float32)
    chan[:, obs_idx] = (((SM.T - mu_ax) / sd_ax) @ W).T
    # keep a 32-D sample of observed inside-CH cells for the honesty metric
    cand = obs_idx[chmask.ravel()[obs_idx]]
    samp_cells = rng.choice(cand, size=min(30000, len(cand)), replace=False)
    samp_pos = np.searchsorted(obs_idx, samp_cells)
    zsamp = ((SM[:, samp_pos].T - mu_ax) / sd_ax).astype(np.float32)
    del SM
    # lightness polarity: high alpine reads LIGHT (snow), cities darker-warm
    _cellgrid = np.arange(ncell).reshape(ny, nx)
    def _cell_of(lid):
        lm = next((x for x in _sig_lms if x["id"] == lid), None)
        if lm is None:
            return None
        lx = int((lm["lon"] - lon0) / HRCLON); ly = int((lm["lat"] - lat0) / HRCLAT)
        for r_ in range(0, 12):
            ys = slice(max(0, ly - r_), min(ny, ly + r_ + 1))
            xs = slice(max(0, lx - r_), min(nx, lx + r_ + 1))
            block = _cellgrid[ys, xs].ravel()
            cand = block[obs[block]]
            if len(cand):
                return int(cand[0])
        return None
    import yaml as _yaml
    _sig_lms = _yaml.safe_load((ROOT / "config" / "labes_landmarks.yaml").open())["landmarks"]
    # registered-axis orientation — a rigid rotation/reflection, distance-
    # preserving (rho untouched), with NO landmarks as inputs (an earlier
    # city/farmland-landmark anchor was rejected: editorial place selection
    # must not steer the map; the bare sign rule alone proved brittle):
    #   lightness — axis 10's + pole (snow scenes) reads LIGHT;
    #   hue — axis 1's − pole (settlement) points at Oklab orange (55°),
    #   reflected so axis 6's + pole (flat farmland) sits counter-clockwise.
    if abs(W[9, 0]) > 0.05 and W[9, 0] < 0:
        chan[0] *= -1; W[:, 0] *= -1; Pb[:, 0] *= -1  # zsamp lives in axis space — unaffected
    u = np.array([-float(W[0, 1]), -float(W[0, 2])])
    v = np.array([float(W[5, 1]), float(W[5, 2])])
    if np.hypot(*u) > 1e-9:
        if u[0] * v[1] - u[1] * v[0] < 0:
            chan[2] *= -1; W[:, 2] *= -1; Pb[:, 2] *= -1
            u[1] = -u[1]
        th = np.radians(55.0) - np.arctan2(u[1], u[0])
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        chan[1:3] = R @ chan[1:3]
        W[:, 1:3] = W[:, 1:3] @ R.T
        Pb[:, 1:3] = Pb[:, 1:3] @ R.T
        print(f"      [signature] axis anchor: axis1(−) -> 55° · axis6(+) CCW · "
              f"axis10(+) light (rotated {np.degrees(th):.0f}°)")
    # krige the 3 mode fields into the coverage holes (support = observed
    # cells; zero the counts of excluded thin cells or NaN poisons the blocks)
    cnt_sup = np.where(obs, cnt, 0.0)
    for k3 in range(3):
        raw_k = np.where(obs, chan[k3], np.nan)
        chan[k3] = krige_gaps(chan[k3].reshape(ny, nx), raw_k, cnt_sup,
                              label=f":sig-mode{k3+1}").ravel().astype(np.float32)
    # quantile-stretch per channel (train = the ~300 m blocks), then Oklab.
    # Uncertainty fade: kriged cells lose chroma and recede toward the plate
    # with distance-to-data, so vivid color always marks MEASURED landscape
    # (without it, far-from-road interpolation clamps at the stretch extremes
    # and renders at full saturation — pure guesswork shouting as loudly as
    # measurement; rejected on visual evidence).
    from scipy.ndimage import distance_transform_edt
    inch = chmask.ravel() & np.isfinite(chan).all(0)
    eq = np.full((3, ncell), np.nan, np.float32)
    for k3 in range(3):
        eq[k3, inch] = _quantile_map(Pb[:, k3], chan[k3, inch]).astype(np.float32)
    dist2 = distance_transform_edt(~obs.reshape(ny, nx)).astype(np.float32).ravel()[inch]
    confc = (0.40 + 0.60 * np.exp(-dist2 / 60.0)).astype(np.float32)   # chroma
    confl = (0.55 + 0.45 * np.exp(-dist2 / 60.0)).astype(np.float32)   # lightness
    L_ = 0.22 + (0.60 + 0.20 * eq[0, inch] - 0.22) * confl
    a_ = 0.20 * eq[1, inch] * confc
    b_ = 0.20 * eq[2, inch] * confc
    del dist2, confc, confl
    rgb_u8, a_fit, b_fit = _oklab_render(L_, a_, b_)
    rgba = np.zeros((ncell, 4), np.uint8)
    rgba[inch, :3] = rgb_u8
    rgba[inch, 3] = 235
    Image.fromarray(rgba.reshape(ny, nx, 4)[::-1], "RGBA").save(DATA_DIR / "hr_signature.png")
    _done.append("hr_signature.png")
    print(f"      wrote hr_signature.png  ({(DATA_DIR / 'hr_signature.png').stat().st_size / 1024 / 1024:.1f} MB)")
    # honesty metric: does rendered color distance track full 32-axis distance?
    from scipy.stats import spearmanr
    lab_full = np.full((ncell, 3), np.nan, np.float32)
    lab_full[inch, 0] = L_; lab_full[inch, 1] = a_fit; lab_full[inch, 2] = b_fit
    ps = rng.integers(0, len(samp_cells), 40000).reshape(2, -1)
    keep = ps[0] != ps[1]
    d_full = np.linalg.norm(zsamp[ps[0][keep]] - zsamp[ps[1][keep]], axis=1)
    d_col = np.linalg.norm(lab_full[samp_cells[ps[0][keep]]] - lab_full[samp_cells[ps[1][keep]]], axis=1)
    fin_p = np.isfinite(d_col)
    rho_sig = float(spearmanr(d_col[fin_p], d_full[fin_p]).statistic)
    print(f"      [signature] spearman(color dE, full 32-axis distance) = {rho_sig:.3f}")
    del zsamp, lab_full
    # landmark pins + channel loadings for the legend key
    ax_names = {}
    try:
        for a2 in json.load((DATA_DIR / "axes.json").open())["axes"]:
            ax_names[int(a2["i"])] = a2["name"]
    except Exception:
        pass
    # verification overlay: every pre-registered landmark with data, then a
    # deterministic farthest-point sample (K=8) in the rendered color space
    cand_pins = []
    for lm in _sig_lms:
        ci = _cell_of(lm["id"])
        if ci is None or not inch[ci]:
            continue
        cand_pins.append({"id": lm["id"], "name": lm["name"],
                          "a": float(eq[1, ci]), "b": float(eq[2, ci]),
                          "l": float(eq[0, ci]),
                          "hex": f"#{rgba[ci, 0]:02x}{rgba[ci, 1]:02x}{rgba[ci, 2]:02x}"})
    pins = []
    if cand_pins:
        Xp = np.array([[p["a"], p["b"], p["l"]] for p in cand_pins])
        sel = [int(np.argmax(np.linalg.norm(Xp - Xp.mean(0), axis=1)))]
        while len(sel) < min(8, len(cand_pins)):
            dmin = np.min(np.linalg.norm(Xp[:, None] - Xp[sel][None], axis=2), axis=1)
            dmin[sel] = -1.0
            sel.append(int(np.argmax(dmin)))
        pins = [{**cand_pins[k], "a": round(cand_pins[k]["a"], 3),
                 "b": round(cand_pins[k]["b"], 3), "l": round(cand_pins[k]["l"], 3)}
                for k in sorted(sel)]
    print(f"      [signature] landmark overlay: {len(pins)}/{len(cand_pins)} "
          f"pre-registered points (farthest-point sample)")
    def _top_loads(w, k=5):
        idx = np.argsort(-np.abs(w))[:k]
        return [{"axis": int(j2 + 1), "w": round(float(w[j2]), 2),
                 "name": ax_names.get(int(j2), f"axis {j2+1:02d}")} for j2 in idx]
    # the color key disc: the (mode2, mode3) hue plane at mid lightness
    dn = 320
    uu, vv = np.meshgrid(np.linspace(-1, 1, dn), np.linspace(-1, 1, dn))
    disc = uu ** 2 + vv ** 2 <= 1.0
    dl = np.full(disc.sum(), 0.62); da = 0.20 * uu[disc]; db = 0.20 * vv[disc]
    drgb, _, _ = _oklab_render(dl, da, db)
    dimg = np.zeros((dn, dn, 4), np.uint8)
    dimg[disc, :3] = drgb; dimg[disc, 3] = 255
    Image.fromarray(dimg[::-1], "RGBA").save(DATA_DIR / "sig_key_disc.png")
    _done.append("sig_key_disc.png")
    sig_meta = {"n_axes": A, "varexp": [round(float(x), 4) for x in varexp],
                "cum3": round(float(varexp.sum()), 3), "rho": round(rho_sig, 3),
                "bandwidth_km": round(SIG_BANDWIDTH * 60 / 1000, 2),
                "scores": "capture-residualized (within-cell fixed effects: "
                          + ", ".join(SIG_RESID_FACTORS) + ")",
                "n_obs_cells": int(obs.sum()),
                "disc": "sig_key_disc.png",
                "loadings": {"l": _top_loads(W[:, 0]), "a": _top_loads(W[:, 1]),
                             "b": _top_loads(W[:, 2])},
                "spokes": [{"axis": int(j2 + 1), "a": round(float(W[j2, 1]), 3),
                            "b": round(float(W[j2, 2]), 3)} for j2 in range(A)],
                "anchor": "axis 1 (−ve pole) -> 55° · axis 6 (+ve) counter-clockwise · "
                          "axis 10 (+ve) light — registered axes only, no landmarks",
                "landmarks_rule": "all pre-registered LABES landmarks with observed data, "
                                  "farthest-point sample (K=8) in the rendered color space — "
                                  "verification overlay, not an input",
                "landmarks": pins}
    del chan, eq, rgba

    # --- local intrinsic dimension (WS1 hexes -> fully kriged) ---------------- #
    # With the exploratory s19x r7 battery on disk, the support is h3-r7 hexes
    # (~2.7 km pitch, 2.4x finer) with registered h3-r6 hexes as fallback where
    # r7 is not estimable — both at the MATCHED-n estimator (rank90 @ n=1000, a
    # rung of the pre-registered rarefaction ladder), so no finite-n seam exists
    # between dense (r7) and sparse (r6) regions. Without the r7 artifact the
    # legacy r6 full_pr_id rendering is byte-identical to before.
    try:
        gg = pd.read_parquet(OUT_DIR / "ws1_unit_geometry.parquet")
        r7p = OUT_DIR / "ws1_unit_geometry_r7.parquet"
        metric = "rank90_n1000" if r7p.exists() else "full_pr_id"

        def _hex_support(level_col, table):
            # unit keys are strings in the geometry parquets but uint64 in ws1_units
            vals = {str(k): v for k, v in table.set_index("unit")[metric].items()}
            u = pq.read_table(OUT_DIR / "ws1_units.parquet",
                              columns=[level_col]).column(0).to_pandas()
            codes, uniq = pd.factorize(u)
            uniq = [str(x) for x in uniq]
            okm = inb & (codes >= 0)
            cl = np.bincount(codes[okm], weights=lon[okm], minlength=len(uniq))
            ca = np.bincount(codes[okm], weights=lat[okm], minlength=len(uniq))
            cc = np.bincount(codes[okm], minlength=len(uniq)).astype(float)
            hv = np.array([vals.get(h, np.nan) for h in uniq], float)
            keep = (cc > 0) & np.isfinite(hv)
            return _lonlat_to_m(cl[keep] / cc[keep], ca[keep] / cc[keep]), hv[keep]

        if r7p.exists():
            t7 = pd.read_parquet(r7p)
            xy7, v7 = _hex_support("h3_r7", t7[t7.level == "h3_r7"])
            xy6, v6 = _hex_support("h3_r6", gg[gg.level == "h3_r6"])
            from scipy.spatial import cKDTree
            d6, _ = cKDTree(xy7).query(xy6, k=1)
            far = d6 > 3000.0          # r6 fallback only where no r7 within 3 km
            sup_xy = np.vstack([xy7, xy6[far]])
            sup_v = np.concatenate([v7, v6[far]])
            lid_note = (f"h3-r7 x{len(v7)} + r6 fallback x{int(far.sum())} @ {metric} "
                        f"(matched-n, exploratory s19x)")
        else:
            sup_xy, sup_v = _hex_support("h3_r6", gg[gg.level == "h3_r6"])
            lid_note = f"h3-r6 x{len(sup_v)} @ {metric}"
        print(f"      [localid] support: {lid_note}")
        pred = chmask.ravel()
        pred_xy = _lonlat_to_m(cell_lon[pred], cell_lat[pred])
        pv = _krige_fill(pred_xy, sup_xy, sup_v, rng, k=24, label=":localid")
        val = np.full(ncell, np.nan); val[pred] = pv
        v2 = val.reshape(ny, nx)
        fin = np.isfinite(v2)  # fully-kriged surface: smooth everywhere inside CH
        sm = gaussian_filter(np.where(fin, v2, 0.0), 5.0) / \
            np.maximum(gaussian_filter(fin.astype(float), 5.0), 1e-9)
        save_png("hr_localid.png", np.where(fin, sm, np.nan), "magma")
        rm_l = json.load(rmp.open()); rm_l["localid"] = {"support": lid_note, "metric": metric}
        json.dump(rm_l, rmp.open("w"))
    except Exception as e:
        print("      ws1 h3 kriging skipped:", e)

    # atlas layer wiring: kriging ONLY on gradient + local dimension;
    # rate-of-change reverts to the observed s16 raster; localizability is
    # per-point (points.bin v3), so it has no raster entry at all.
    rm = json.load(rmp.open())  # re-read: export_archetypes may have rewritten it
    rm.setdefault("layers", {})
    for lid, png in [("gradient", "hr_signature.png"), ("edges", "grad_edges.png"),
                     ("ws1_localid", "hr_localid.png")]:
        if (DATA_DIR / png).exists():
            rm["layers"][lid] = png
    for stale_key in ("axis1", "localizability", "mp_poles", "mp_axes"):
        rm["layers"].pop(stale_key, None)
        rm.pop(stale_key, None)
    rm["hr"] = {"nx": nx, "ny": ny, "cell_deg": [HRCLON, HRCLAT],
                "kriged_layers": ["gradient", "ws1_localid"],
                "note": "ordinary kriging, exponential variogram, kNN neighborhoods, "
                        "distance-adaptive de-facet"}
    rm["signature"] = sig_meta
    json.dump(rm, rmp.open("w"))
    for stale in ("hr_axis1.png", "hr_loc.png", "hr_edges.png",
                  "hr_multipolar.png"):  # superseded kriged rasters
        (DATA_DIR / stale).unlink(missing_ok=True)
    export_axis_map_thumbs()
    print("      raster_meta.json updated -> all-axes signature field + kriged local dimension")


def export_axis_map_thumbs() -> None:
    """Small jpg thumbnails of the 32 axis rasters (composited on the dark
    plate) so the Atlas can show ALL axis maps at once in the browse grid —
    the full pngs are ~8 MB each and can't be loaded 32-up."""
    from PIL import Image
    src_ok, dst = 0, DATA_DIR / "axis_maps_small"
    dst.mkdir(exist_ok=True)
    for j in range(1, 33):
        sp = DATA_DIR / f"grad_axis_{j:02d}.png"
        if not sp.exists():
            continue
        im = Image.open(sp).convert("RGBA")
        w = 360
        im = im.resize((w, max(1, int(im.height * w / im.width))), Image.LANCZOS)
        bg = Image.new("RGB", im.size, (18, 21, 28))
        bg.paste(im, mask=im.split()[3])
        bg.save(dst / f"axis_{j:02d}.jpg", quality=76)
        src_ok += 1
    print(f"      axis_maps_small/: {src_ok}/32 thumbnails")


# --------------------------------------------------------------------------- #
# 4d. Manifold map: archetype-mixture 2-D layout + a geo-linked sample.
#     48 archetypes placed by MDS of their cosine distances; each sampled image
#     sits at its convex-mixture-weighted position (continuum fills the interior).
#     Same points carry lat/lon + community + axis1 so the webapp can link a
#     manifold-space view to the geographic map.
# --------------------------------------------------------------------------- #
def export_manifold(n_sample: int = 150000, seed: int = 0) -> None:
    az = OUT_DIR / "archetypes" / "archetypes.npz"
    mfull = OUT_DIR / "archetypes" / "archetype_mixture_full.npy"
    if not (az.exists() and mfull.exists()):
        _skip.append("manifold (archetype outputs missing)"); return
    print("[manifold] archetype-mixture 2-D map + geo-linked sample ...")
    from sklearn.manifold import MDS
    from sklearn.metrics import pairwise_distances

    Z = np.load(az)["Z"]                       # (K, 4096) archetype vectors
    K = Z.shape[0]
    D = pairwise_distances(Z, metric="cosine")
    archpos = MDS(n_components=2, dissimilarity="precomputed", random_state=seed,
                  normalized_stress="auto", n_init=4, max_iter=300).fit_transform(D)
    archpos = archpos - archpos.mean(0)
    archpos = archpos / (np.abs(archpos).max() + 1e-9)   # -> ~[-1,1]

    # spatially-uniform sample (so cities don't dominate the scatter),
    # restricted to inside the Swiss border (occlusion contract: no non-CH data)
    import shapely
    t = pq.read_table(OUT_DIR / "manifest.parquet", columns=["lv95_easting", "lv95_northing"])
    E = np.asarray(t.column(0), float); Nn = np.asarray(t.column(1), float)
    fin = np.isfinite(E) & np.isfinite(Nn)
    ll = pq.read_table(OUT_DIR / "manifest.parquet", columns=["lat", "lon"])
    _lat = np.asarray(ll.column(0), float); _lon = np.asarray(ll.column(1), float)
    okll = np.isfinite(_lat) & np.isfinite(_lon)
    inch = np.zeros(len(E), bool)
    inch[okll] = shapely.contains_xy(_ch_geom(), _lon[okll], _lat[okll])
    fin &= inch
    rng = np.random.default_rng(seed)
    cellk = np.floor(E / 4000).astype(np.int64) * 100000 + np.floor(Nn / 4000).astype(np.int64)
    cellk[~fin] = -1
    cap = max(1, n_sample // 8000 + 1)
    seen, keep = {}, []
    for i in rng.permutation(TOTAL_IMAGES):
        c = cellk[i]
        if c < 0:
            continue
        if seen.get(c, 0) < cap:
            seen[c] = seen.get(c, 0) + 1
            keep.append(i)
            if len(keep) >= n_sample:
                break
    idx = np.sort(np.array(keep))
    nrec = len(idx)

    A = np.asarray(np.load(mfull, mmap_mode="r")[idx], np.float32)   # (nrec, K)
    mxy = (A @ archpos).astype(np.float32)
    dom = A.argmax(1).astype(np.uint8)
    mf = pq.read_table(OUT_DIR / "manifest.parquet", columns=["lat", "lon"])
    lat = np.asarray(mf.column(0), np.float32)[idx]
    lon = np.asarray(mf.column(1), np.float32)[idx]
    lab = np.load(OUT_DIR / REF_LABELS)
    comm = lab[idx].astype(np.uint16)
    ax = pq.read_table(OUT_DIR / "axis_atlas" / "axis_scores.parquet", columns=["global_index_7b", "axis_01"])
    gi = np.asarray(ax.column(0), np.int64); a1 = np.asarray(ax.column(1), np.float32)
    full = np.full(TOTAL_IMAGES, 0.0, np.float32); m = (gi >= 0) & (gi < TOTAL_IMAGES); full[gi[m]] = a1[m]
    axis1 = full[idx]

    p = DATA_DIR / "manifold.bin"
    with p.open("wb") as f:
        f.write(b"MNFD"); f.write(np.uint32(1).tobytes())
        f.write(np.uint32(nrec).tobytes()); f.write(np.uint32(K).tobytes())
        mxy[:, 0].tofile(f); mxy[:, 1].tofile(f)
        lat.tofile(f); lon.tofile(f)
        axis1.tofile(f)
        comm.tofile(f); dom.tofile(f)
    _done.append("manifold.bin")
    a1n = float(np.nanstd(axis1)) or 1.0
    _write_json("manifold_meta.json", {
        "n": nrec, "k": K, "archpos": np.round(archpos, 4).tolist(),
        "axis1_med": float(np.median(axis1)), "axis1_scale": round(2 * a1n, 4),
        "note": "Archetype-mixture map: 48 archetypes by MDS of cosine distance; each image at its "
                "convex-mixture-weighted position. Interior fills ⇒ continuum (not islands).",
    })
    print(f"      manifold.bin: {nrec:,} pts · K={K} · {p.stat().st_size/1024/1024:.1f} MB")


# --------------------------------------------------------------------------- #
# 5. Clusterability evidence (the "it's a continuum" bundle)
# --------------------------------------------------------------------------- #
def export_clusterability() -> None:
    print("[clusterability] continuum-evidence bundle ...")
    bundle = {}
    for tag, fn in [("k100", "clusterability_report_manifoldnull.json"),
                    ("k50", "clusterability_report_manifoldnull_k50.json"),
                    ("k200", "clusterability_report_manifoldnull_k200.json")]:
        p = OUT_DIR / fn
        if p.exists():
            bundle[tag] = json.load(p.open())
    stl = OUT_DIR / "stl_concordance_report.json"
    if stl.exists():
        bundle["stl_concordance"] = json.load(stl.open())
    if bundle:
        _write_json("clusterability.json", bundle)
    else:
        _skip.append("clusterability.json")


# --------------------------------------------------------------------------- #
# 6. Full 7.2M point bank -> binary (lat/lon/community) for the Map view
# --------------------------------------------------------------------------- #
def _ch_geom():
    """Prepared Swiss-border geometry — the occlusion mask for ALL map payloads."""
    import shapely, geopandas as gpd
    geom = gpd.read_file(ROOT / "geodata" / "switzerland.geojson").union_all()
    shapely.prepare(geom)
    return geom


def export_points_binary() -> None:
    print("[points] master parquet -> points.bin v3 (lat/lon/community/archetype/localizability, CH-only) ...")
    import shapely
    from scipy.stats import rankdata
    master = OUT_DIR / "landscape_embedding_analysis_master.parquet"
    # dominant archetype per image (positional by global_index) for the
    # per-archetype visibility toggles in the Atlas
    dom = None
    apath = OUT_DIR / "archetypes" / "archetype_mixture_full.npy"
    if apath.exists():
        M = np.load(apath, mmap_mode="r")
        dom = np.empty(M.shape[0], np.uint8)
        for s in range(0, M.shape[0], 500_000):
            e = min(s + 500_000, M.shape[0])
            dom[s:e] = np.asarray(M[s:e]).argmax(1).astype(np.uint8)
    # per-image localizability, quantile-quantized to u8 (1..255; 0 = missing) —
    # the Localizability plate is PER-POINT (the measurement itself, no raster)
    locq = None
    lp = OUT_DIR / "localizability_per_image.parquet"
    if lp.exists():
        t = pq.read_table(lp, columns=["global_index", "localizability_corrected_k100"])
        gi = np.asarray(t.column(0), np.int64)
        v = np.asarray(t.column(1), np.float64)
        full = np.full(TOTAL_IMAGES, np.nan)
        m = (gi >= 0) & (gi < TOTAL_IMAGES)
        full[gi[m]] = v[m]
        fin = np.isfinite(full)
        locq = np.zeros(TOTAL_IMAGES, np.uint8)
        nf = int(fin.sum())
        locq[fin] = (1 + 254.0 * (rankdata(full[fin], method="average") - 1)
                     / max(1, nf - 1)).astype(np.uint8)
    cols = ["global_index", "lat", "lon", "primary_leiden_cluster_id"]
    pf = pq.ParquetFile(master)
    lats, lons, cids, archs, locs = [], [], [], [], []
    for i in range(pf.num_row_groups):
        rg = pf.read_row_group(i, columns=cols).to_pandas().dropna(
            subset=["lat", "lon", "primary_leiden_cluster_id"])
        lats.append(rg["lat"].to_numpy(np.float32))
        lons.append(rg["lon"].to_numpy(np.float32))
        cids.append(rg["primary_leiden_cluster_id"].to_numpy(np.int32))
        gi = rg["global_index"].to_numpy(np.int64)
        archs.append(dom[gi] if dom is not None else np.zeros(len(gi), np.uint8))
        locs.append(locq[gi] if locq is not None else np.zeros(len(gi), np.uint8))
    lat = np.concatenate(lats); lon = np.concatenate(lons); cid = np.concatenate(cids)
    arch = np.concatenate(archs); locb = np.concatenate(locs)
    # Swiss-border occlusion: the scrape margin includes cross-border frames —
    # never ship them to the map (user contract: no data outside Switzerland)
    inch = shapely.contains_xy(_ch_geom(), lon.astype(np.float64), lat.astype(np.float64))
    n_drop = int((~inch).sum())
    lat, lon, cid = lat[inch], lon[inch], cid[inch]
    arch, locb = arch[inch], locb[inch]
    print(f"      CH border filter: dropped {n_drop:,} non-Swiss frames")
    nrec = len(lat)
    use_u16 = int(cid.max()) > 255
    p = DATA_DIR / "points.bin"
    with p.open("wb") as f:
        f.write(b"PTS1")
        f.write(np.uint32(3).tobytes())  # v3: trailing u8s = archetype, localizability-quantile
        f.write(np.uint32(nrec).tobytes())
        f.write(np.uint32(1 if use_u16 else 0).tobytes())
        lat.tofile(f); lon.tofile(f)
        (cid.astype(np.uint16) if use_u16 else cid.astype(np.uint8)).tofile(f)
        arch.tofile(f)
        locb.tofile(f)
    _done.append("points.bin")
    print(f"      wrote {nrec:,} points -> points.bin v3 ({p.stat().st_size / 1024 / 1024:.1f} MB)")


# --------------------------------------------------------------------------- #
# 7. Documents tab = PUBLIC, findings-focused write-ups for a general reader.
#     NOT the internal living docs (those carry file paths, script/checkpoint
#     names, dates, chronology, and the forensic bug-log — inappropriate for a
#     public page whose visitors have no access to the repo). The curated public
#     set lives in webapp/public_docs/ and is authored for an outside audience.
# --------------------------------------------------------------------------- #
def export_extras() -> None:
    pub = ROOT / "webapp" / "public_docs"
    payload = {}
    for key, fname in [
        ("summary_md", "summary.md"),
        ("finding_md", "the_finding.md"),
        ("methods_pub_md", "methods.md"),
        ("glossary_md", "glossary.md"),
    ]:
        p = pub / fname
        if p.exists():
            payload[key] = p.read_text()
    if payload:
        _write_json("docs.json", payload)
    else:
        _skip.append("docs.json")


# --------------------------------------------------------------------------- #
# 8. WS3 axis atlas: 16 shared cross-model axes (naming) + per-axis field grid
# --------------------------------------------------------------------------- #
def export_axes() -> None:
    print("[axes] naming: VLM-derived names + pole syntheses + LABES correlates ...")
    import re
    aj = json.load((OUT_DIR / "axis_atlas" / "axes.json").open())
    agreement = aj.get("agreement", [])
    axes_struct = aj.get("axes", [])

    # LABES-correlate names (secondary, external grounding)
    md = (OUT_DIR / "axis_atlas" / "axes.md").read_text()
    labes_names: dict[int, tuple[str, str]] = {}
    for m in re.finditer(r"## Axis (\d+) — name: \*\*(.+?)\*\*\s*(?:\((.+?)\))?\n", md):
        labes_names[int(m.group(1))] = (m.group(2).strip(), (m.group(3) or "").strip())

    # VLM-derived names (primary) — parsed from the open-vocab contrastive captions
    vlm_axis: dict[int, dict] = {}
    pole_syn: dict[int, dict] = {}
    cp = OUT_DIR / "vlm_characterization" / "characterization.json"
    if cp.exists():
        cj = json.load(cp.open())
        ac = cj.get("axis_contrast", {})
        arc = cj.get("archetypes", {})

        def parse(txt: str):
            txt = txt or ""
            nm = re.search(r"AXIS NAME:\s*(.+)", txt)
            cf = re.search(r"CONFIDENCE:\s*(\w+)", txt)
            desc = re.split(r"\n\s*AXIS NAME:", txt)[0].strip()
            return (nm.group(1).strip() if nm else None,
                    cf.group(1).strip().lower() if cf else None, desc[:600])

        for i in range(1, len(axes_struct) + 1):
            key = f"axis{i:02d}"
            per = {}
            for model, txt in ac.get(key, {}).items():
                nm, cf, desc = parse(txt)
                per[model] = {"name": nm, "confidence": cf, "desc": desc}
            vlm_axis[i] = per
            syn = {}
            for pole in ("+", "-"):
                pm = arc.get(f"{key}{pole}", {}).get("per_model", {})
                syn[pole] = {model: (mm.get("synthesis") or "")[:480] for model, mm in pm.items()}
            pole_syn[i] = syn

    out = []
    for i, ax in enumerate(axes_struct):
        axis = i + 1
        lab_nm, lab_conf = labes_names.get(axis, (f"Axis {axis}", ""))
        v = vlm_axis.get(axis, {})
        vlm_name = vlm_conf = None
        vlm_by = {}
        for model, mm in v.items():
            vlm_by[model] = {"name": mm["name"], "confidence": mm["confidence"]}
            if mm["name"] and vlm_name is None:
                vlm_name, vlm_conf = mm["name"], mm["confidence"]
        corr = [{"name": n.split(":", 1)[-1], "rho": round(float(val), 3)} for n, val in ax.get("rho_top", [])[:8]]
        out.append({
            "i": i, "axis": axis,
            "name": vlm_name or lab_nm,                 # headline = VLM-derived
            "vlm_name": vlm_name, "vlm_confidence": vlm_conf, "vlm_by_model": vlm_by,
            "vlm_desc": (v.get("qwen3.5") or v.get("gemma4-e4b") or {}).get("desc"),
            "pole_synthesis": pole_syn.get(axis),
            "labes_name": lab_nm, "labes_confidence": lab_conf,
            "agreement": round(float(agreement[i]), 3) if i < len(agreement) else None,
            "correlates": corr,
            "communities_high": [[int(c), round(float(val), 2)] for c, val in ax.get("cluster_high", [])],
            "communities_low": [[int(c), round(float(val), 2)] for c, val in ax.get("cluster_low", [])],
            "exemplars_high": [int(x["global_index_7b"]) for x in ax.get("extreme_high", [])[:4]],
            "exemplars_low": [int(x["global_index_7b"]) for x in ax.get("extreme_low", [])[:4]],
            # QC annotation (qc_archetype_images annotate): extreme-band
            # capture-artifact composition; nuisance-flagged axes are shown
            # with a badge, not passed off as clean landscape axes
            "qc": ax.get("qc"),
            "nuisance_flag": bool((ax.get("qc") or {}).get("nuisance_flag")),
        })
    _write_json("axes.json", {"n_axes": len(out), "axes": out})


def export_ica() -> None:
    """WS3 finer 7B lens: the 32 FastICA axes — VLM-derived names
    (characterization ica_contrast), sign orientation (+pole = heavy tail),
    QC nuisance flags, pole syntheses and exemplars. Deliberately a SEPARATE
    payload from the shared atlas: these are 7B-only (no cross-model
    agreement) — a finer lens, not the registered axis set."""
    print("[ica] FastICA axis names + orientation + qc ...")
    import re
    cp = OUT_DIR / "vlm_characterization" / "characterization.json"
    if not cp.exists():
        _skip.append("ica.json (characterization missing)"); return
    cj = json.load(cp.open())
    ic = cj.get("ica_contrast", {})
    arc = cj.get("archetypes", {})
    if not ic:
        _skip.append("ica.json (no ica_contrast in characterization yet)"); return
    ori_p = OUT_DIR / "axes_extra" / "ica_orientation.json"
    orient = json.load(ori_p.open()) if ori_p.exists() else {}
    qc_p = OUT_DIR / "axes_extra" / "ica_qc.json"
    icaqc = json.load(qc_p.open()) if qc_p.exists() else {}

    def parse(txt: str):
        txt = txt or ""
        nm = re.search(r"AXIS NAME:\s*(.+)", txt)
        cf = re.search(r"CONFIDENCE:\s*(\w+)", txt)
        desc = re.split(r"\n\s*AXIS NAME:", txt)[0].strip()
        return (nm.group(1).strip() if nm else None,
                cf.group(1).strip().lower() if cf else None, desc[:600])

    ex: dict[str, list[int]] = {}
    sp = OUT_DIR / "archetype_samples.parquet"
    if sp.exists():
        s = pq.read_table(sp).to_pandas()
        if "kind" in s.columns:
            s = s[s.kind == "ica_pole"]
            if "caption_set" in s.columns:
                s = s[s.caption_set]
            for aid, g in s.sort_values("rank").groupby("archetype_id"):
                ex[str(aid)] = [int(x) for x in g.global_index.head(4)]

    out = []
    for key in sorted(ic.keys()):
        i = int(key[3:5])
        per, name, conf = {}, None, None
        for model, txt in ic[key].items():
            nm, cf, desc = parse(txt)
            per[model] = {"name": nm, "confidence": cf, "desc": desc}
            if nm and name is None:
                name, conf = nm, cf
        syn = {}
        for pole in ("+", "-"):
            pm = arc.get(f"{key}{pole}", {}).get("per_model", {})
            syn[pole] = {m: (mm.get("synthesis") or "")[:480]
                         for m, mm in pm.items()}
        q = icaqc.get(key) or {}
        out.append({
            "i": i - 1, "axis": i, "name": name or f"ICA {i}",
            "vlm_name": name, "vlm_confidence": conf, "vlm_by_model": per,
            "pole_synthesis": syn,
            "orientation": orient.get(key),
            "qc": q or None, "nuisance_flag": bool(q.get("nuisance_flag")),
            "exemplars_high": ex.get(f"{key}+", []),
            "exemplars_low": ex.get(f"{key}-", []),
        })
    _write_json("ica.json", {"n_axes": len(out), "note":
                             "FastICA on raw 7B (finer, model-specific lens; "
                             "not the cross-model atlas)", "axes": out})


def export_axis_thumbs() -> None:
    print("[axis_thumbs] copying pole-exemplar thumbnails from the archetype cache ...")
    from PIL import Image
    src = OUT_DIR / "archetype_images"
    dst = DATA_DIR / "axis_thumbs"
    dst.mkdir(exist_ok=True)
    ax = json.load((DATA_DIR / "axes.json").open())
    seen, n = set(), 0
    for a in ax["axes"]:
        for gid in a.get("exemplars_high", []) + a.get("exemplars_low", []):
            if gid in seen:
                continue
            seen.add(gid)
            sp = src / f"{gid}.jpg"
            op = dst / f"{gid}.jpg"
            if op.exists():
                n += 1; continue
            if not sp.exists():
                continue
            try:
                im = Image.open(sp).convert("RGB")
                im.thumbnail((300, 300))
                im.save(op, quality=80)
                n += 1
            except Exception:
                pass
    print(f"      {n} thumbs available -> axis_thumbs/")
    _done.append(f"axis_thumbs/ ({n})")


def export_community_names() -> None:
    """Name communities from the VLM process — NOT from STL.
    Primary: short label from each community's own VLM image-level synthesis (the
    36 captioned communities). For all 116: an axis profile using the VLM-derived
    axis names (community's dominant axes / poles). STL is demoted to grounding."""
    print("[community_names] VLM-derived community names (STL demoted to grounding) ...")
    import re
    clusters = json.load((DATA_DIR / "clusters.json").open())
    axes = json.load((DATA_DIR / "axes.json").open())["axes"]
    axis_name = {a["i"]: a["name"] for a in axes}

    def poles(name):  # split a bipolar VLM axis name -> (low pole, high pole)
        parts = re.split(r"\s+(?:to|vs\.?|↔|—|–|->|→)\s+", name, maxsplit=1)
        return (parts[0].strip(), parts[1].strip()) if len(parts) == 2 else (name, name)

    short_from_synth = _short_from_synth

    # per-community mean axis scores (every axis in the atlas — 32 post-refresh)
    lab = np.load(OUT_DIR / REF_LABELS)
    K = int(lab.max()) + 1
    _acols = [c for c in pq.read_schema(OUT_DIR / "axis_atlas" / "axis_scores.parquet").names
              if c.startswith("axis_")]
    n_ax = len(_acols)
    at = pq.read_table(OUT_DIR / "axis_atlas" / "axis_scores.parquet",
                       columns=["global_index_7b"] + _acols)
    agi = np.asarray(at.column(0), np.int64)
    ok = (agi >= 0) & (agi < lab.shape[0])
    comm_all = lab[agi[ok]]
    means = np.full((K, n_ax), np.nan)
    for j in range(n_ax):
        v = np.asarray(at.column(j + 1), float)[ok]
        fin = np.isfinite(v)
        s = np.bincount(comm_all[fin], weights=v[fin], minlength=K)
        c = np.bincount(comm_all[fin], minlength=K).astype(float)
        nz = c > 0
        means[nz, j] = s[nz] / c[nz]

    cj = OUT_DIR / "vlm_characterization" / "characterization.json"
    char = json.load(cj.open()).get("archetypes", {}) if cj.exists() else {}
    # capture-artifact badges (qc annotate; s11b cross-checked) — communities
    # are never filtered, but a tunnel community must not read as a landscape
    qcp = OUT_DIR / "qc" / "community_qc.json"
    comm_qc = json.load(qcp.open()) if qcp.exists() else {}

    n_vlm = 0
    for row in clusters:
        cid = int(row["cluster_id"])
        m = means[cid] if cid < K else np.full(n_ax, np.nan)
        order = [j for j in np.argsort(-np.abs(np.nan_to_num(m))) if np.isfinite(m[j])][:3]
        # VLM axis names read "+pole vs −pole" (verified against pole syntheses,
        # LABES correlate signs and the rendered rasters) — positive mean ⇒ FIRST part.
        profile = [{"axis": int(j) + 1, "name": axis_name.get(int(j), f"Axis {j+1}"),
                    "mean": round(float(m[j]), 2),
                    "pole": poles(axis_name.get(int(j), ""))[0 if m[j] >= 0 else 1]} for j in order]
        axis_label = " · ".join(p["pole"] for p in profile[:2] if p["pole"])

        vlm_syn = {}
        entry = char.get(f"comm_c{cid}")
        if entry:
            for model, mm in entry.get("per_model", {}).items():
                syn = (mm.get("synthesis") or "").strip()
                if syn:
                    vlm_syn[model] = syn[:700]
        vlm_name = short_from_synth(vlm_syn.get("qwen3.5") or vlm_syn.get("gemma4-e4b")) if vlm_syn else None
        if vlm_syn:
            n_vlm += 1

        row["stl_type"] = row.get("dominant_typology_name")          # demoted to grounding
        row["axis_profile"] = profile
        row["axis_label"] = axis_label or None
        row["vlm_synthesis"] = vlm_syn or None
        row["vlm_name"] = vlm_name
        q = comm_qc.get(str(cid)) or {}
        row["artifact_frac"] = q.get("artifact_frac")
        row["artifact_community"] = bool(q.get("artifact_community"))
        row["artifact_suspect"] = bool(q.get("suspect"))
        # display name = clean VLM-axis pole label (uniform, reliable); the full
        # per-community VLM synthesis is shown as the description in the UI.
        row["display_name"] = axis_label or vlm_name or f"Community {cid}"

    with (DATA_DIR / "clusters.json").open("w") as f:
        json.dump(clusters, f)
    print(f"      named {len(clusters)} communities ({n_vlm} with direct VLM synthesis); STL kept as grounding")


def export_axes_grid() -> None:
    print("[axes_grid] binning all 16 axes onto the gradient lat/lon grid ...")
    g = json.load((DATA_DIR / "gradient_grid.json").open())
    lon0, lat0, clon, clat, nx, ny = g["lon0"], g["lat0"], g["clon"], g["clat"], g["nx"], g["ny"]
    ncell = nx * ny

    mf = pq.read_table(OUT_DIR / "manifest.parquet", columns=["lat", "lon"])
    lat = np.asarray(mf.column(0), float); lon = np.asarray(mf.column(1), float)
    n = lat.shape[0]
    ix = np.clip(((lon - lon0) / clon).astype(np.int64), 0, nx - 1)
    iy = np.clip(((lat - lat0) / clat).astype(np.int64), 0, ny - 1)
    inb = np.isfinite(lat) & np.isfinite(lon) & (ix >= 0) & (iy >= 0)
    cell = iy * nx + ix

    acols = [c for c in pq.read_schema(OUT_DIR / "axis_atlas" / "axis_scores.parquet").names
             if c.startswith("axis_")]
    t = pq.read_table(OUT_DIR / "axis_atlas" / "axis_scores.parquet", columns=["global_index_7b"] + acols)
    gi = np.asarray(t.column(0), np.int64)
    valid_gi = (gi >= 0) & (gi < n)
    means = []  # ncell x n_axes
    for j, c in enumerate(acols):
        v = np.full(n, np.nan, np.float32)
        v[gi[valid_gi]] = np.asarray(t.column(j + 1), np.float32)[valid_gi]
        mm = inb & np.isfinite(v)
        s = np.bincount(cell[mm], weights=v[mm].astype(float), minlength=ncell)
        cc = np.bincount(cell[mm], minlength=ncell).astype(float)
        out = np.full(ncell, np.nan); nz = cc > 0; out[nz] = s[nz] / cc[nz]
        means.append(out)

    cells = []
    for cdesc in g["cells"]:
        idx = cdesc["y"] * nx + cdesc["x"]
        a = [(round(float(means[j][idx]), 3) if np.isfinite(means[j][idx]) else None)
             for j in range(len(acols))]
        cells.append({"x": cdesc["x"], "y": cdesc["y"], "a": a})
    _write_json("axes_grid.json", {
        "lon0": lon0, "lat0": lat0, "clon": clon, "clat": clat, "nx": nx, "ny": ny,
        "n_cells": len(cells), "cells": cells,
    })


def main():
    clusters = export_clusters()
    export_run_meta(clusters)
    export_medoids()
    export_grid()
    export_rasters()
    export_archetypes()
    export_hr_fields()   # after rasters+archetypes: updates raster_meta.json
    export_manifold()
    export_axes()
    export_ica()
    export_axis_thumbs()
    export_community_names()
    export_axes_grid()
    export_clusterability()
    export_points_binary()
    export_extras()
    print("\n=== prepare_data complete ===")
    print("wrote :", ", ".join(_done))
    if _skip:
        print("skip  :", ", ".join(_skip))
    print("data ->", DATA_DIR)


if __name__ == "__main__":
    main()
