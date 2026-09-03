#!/usr/bin/env python
"""grounding.labes_perception — Tier 1: LABES perception survey vs the embedding.

THE CONSTRUCT: the BAFU LABES perception indicators (LABES_Rep_2020 survey;
municipality-mean Likert indices: Ortsbindung, Landschaftsschönheit, Besonderheit,
Informationsgehalt, Faszination, Authentizität, Erholungsnutzung, Grundnutzungen,
Gesamturteil, Kulturelle Landschaftswerte) are the survey-perception proxy in the
grounding battery: does the embedding space carry the structure human respondents
report about their landscape? Concordance here is interim proxy validation, not a
perception measurement (real lab/field experiments are future work).

Design (all machinery from grounding.common, mirroring s20 / interrogation.cav):
  * Unit of analysis = MUNICIPALITY (the survey's native unit): per-municipality
    means of the registered atlas axes (and of the raw embedding) vs the
    indicator values, unit-weighted (each municipality counts once).
  * Per-axis concordance: Spearman rho per (indicator, axis) + the CELL-MOSAIC
    spatial null (autocorrelation-honest empirical p; i.i.d. p reported as
    reference only) + BH-FDR across axes within an indicator + an
    accessibility-residualized partial rho (both sides residualized on
    distance-to-road / road- / building-density + log coverage) + a per-axis
    beyond-geography delta-R^2 (does the axis predict the indicator beyond a
    f(lon,lat) spline?).
  * Full-sphere concordance: beyond-geography test with the municipality-mean
    embedding (SVD-compressed) as the embedding block; delta-R^2 significance
    from mosaic-permuted indicator draws.
  * `geography_only` convenience flag = spatially significant concordance whose
    per-axis beyond-geography delta is ~0 (concordant, but geography-mediated).
    All underlying numbers are always reported (characterize, don't gate).

Indicators are IDENTIFIED FROM config/labes_indicators.yaml (category ==
perception), never hardcoded: numeric ones enter; the pipe-delimited vector
compressions (neu_17 Landschaftscharakter, neu_18 Landschaftsveränderung) are
excluded-and-listed (they are project-specific string compressions of BAFU
vector parameters, not scalar indices).

MAUP: see MAUP_CAVEAT below — it is embedded verbatim in every report.

Data path is gated (alignment markers via interrogation.io; the LABES sidecar
must exist for the variant). CPU-only.

Run:      LANDSCAPE_VARIANT=7b python -m grounding.labes_perception --variant 7b
Selftest: python -m grounding.labes_perception --selftest   (synthetic municipalities)
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "6")

import argparse
import json

import numpy as np

try:
    from . import common
except ImportError:  # script-style execution from the package dir
    import common  # type: ignore

REPORT_NAME = "labes_perception"

MAUP_CAVEAT = """\
MAUP caveat (applies to every number in this report): the LABES perception
indicators are municipality-level survey means (~2,200 administrative units of
wildly varying area, population and respondent count; municipalities without
respondents carry a biogeoregion-mean fallback, so many units share one value).
Concordance measured at this areal unit inherits the
Modifiable Areal Unit Problem (MAUP): correlations can strengthen, weaken or
flip under a different
partition or aggregation scale, and municipality boundaries are administrative,
not perceptual, units. Results validate association at THIS unit choice only.
Further: (a) the embedding side aggregates roadside frames, coverage-biased
within each municipality; (b) point-joined survey values can mix across
boundary mismatches between the geodata municipality naming and the LABES
municipality polygons (the within-municipality std diagnostic is reported);
(c) statistics are unit-weighted — each municipality counts once regardless of
frame count. These are interim human-perception proxies, not perception
measurements."""


# ---------------------------------------------------------------------------
# Indicator identification (from the registered YAML — never hardcoded)
# ---------------------------------------------------------------------------
def perception_indicator_specs(repo: str | None = None):
    """(included, excluded) perception-indicator spec dicts from
    config/labes_indicators.yaml. Included = category 'perception' with a scalar
    numeric value_unit; excluded = the pipe-delimited vector compressions."""
    import yaml
    repo = repo or common._REPO
    p = os.path.join(repo, "config", "labes_indicators.yaml")
    if not os.path.exists(p):
        raise FileNotFoundError(
            f"{p} missing — labes_perception identifies its indicators from the "
            f"registered YAML (never hardcoded); cannot proceed without it")
    with open(p) as f:
        doc = yaml.safe_load(f)
    inds = doc["indicators"]
    perc = [d for d in inds if d.get("category") == "perception"]
    if not perc:
        raise ValueError(f"{p} contains no category=perception indicators")
    included, excluded = [], []
    for d in perc:
        if d.get("value_unit") == "pipe_delimited_slugs":
            excluded.append(d)
        else:
            included.append(d)
    return included, excluded


# ---------------------------------------------------------------------------
# Municipality aggregation (pure; selftest-able)
# ---------------------------------------------------------------------------
def municipality_table(rows, perception_cols, cov_cols=(), min_rows: int = 20):
    """Aggregate a row-level DataFrame (muni_key, x, y, perception cols, covariate
    cols) to one row per municipality: n_rows, centroid, per-column means, and a
    within-municipality std diagnostic per perception column (should be ~0 —
    values are municipality-constant by construction; >0 flags boundary mismatch
    between the geodata municipality naming and the LABES polygons)."""
    import pandas as pd
    need = {"muni_key", "x", "y", *perception_cols, *cov_cols}
    missing = need - set(rows.columns)
    if missing:
        raise KeyError(f"municipality_table: missing columns {sorted(missing)}")
    g = rows.groupby("muni_key", observed=True, sort=True)
    agg = {"x": "mean", "y": "mean"}
    for c in (*perception_cols, *cov_cols):
        agg[c] = "mean"
    muni = g.agg(agg)
    muni["n_rows"] = g.size()
    for c in perception_cols:
        muni[f"{c}__within_std"] = g[c].std().fillna(0.0)
    muni = muni[muni["n_rows"] >= min_rows].reset_index()
    return muni


# ---------------------------------------------------------------------------
# Core analysis (pure numpy/pandas in, DataFrames out; selftest-able)
# ---------------------------------------------------------------------------
def analyze(muni_xy: np.ndarray, axis_mat: np.ndarray, axis_names: list,
            targets: dict, cov: np.ndarray | None = None,
            X_sphere: np.ndarray | None = None,
            null_cell_m: float = 25_000.0, block_m: float = 25_000.0,
            n_perm: int = 200, n_perm_delta: int = 20, seed: int = 0,
            n_folds: int = 5):
    """Per-axis + full-sphere concordance for every target indicator.

    muni_xy (m, 2) LV95 centroids; axis_mat (m, A) municipality-mean axis scores;
    targets {name: (m,) indicator values}; cov (m, k) accessibility covariates
    (or None to skip partials); X_sphere (m, r) municipality-mean embedding
    representation (or None to skip the full-sphere block).
    Returns (axis_df, sphere_df). Empirical p values are two-sided vs the
    cell-mosaic null with floor 1/(1+n_perm); delta-R^2 p is one-sided."""
    import pandas as pd
    from scipy.stats import spearmanr

    rng = np.random.default_rng(seed)
    m = len(muni_xy)
    if axis_mat.shape[0] != m:
        raise ValueError(f"axis_mat rows {axis_mat.shape[0]} != munis {m}")
    G = common.geo_spline_basis(muni_xy)
    p_floor = 1.0 / (1.0 + n_perm)
    # accessibility-residualized axis columns (once — shared across targets)
    axis_resid = None
    if cov is not None:
        axis_resid = np.column_stack(
            [common.residualize(axis_mat[:, j], cov)[0]
             for j in range(axis_mat.shape[1])])

    axis_rows, sphere_rows = [], []
    for tname, y in targets.items():
        y = np.asarray(y, np.float64)
        n_ok = int(np.isfinite(y).sum())
        if n_ok < 30:
            axis_rows.append({"indicator": tname, "axis": None, "n_munis": n_ok,
                              "note": "skipped: <30 finite municipalities"})
            continue
        nulls, cellmean = common.cell_mosaic_perm_values(
            y, muni_xy, null_cell_m, rng, n_perm)
        rho_obs = common.spearman_vs_matrix(y, axis_mat)
        rho_cell = common.spearman_vs_matrix(cellmean, axis_mat)
        null_rhos = np.array([common.spearman_vs_matrix(nl, axis_mat)
                              for nl in nulls])              # (n_perm, A)
        # accessibility partials
        rho_resid = np.full(len(axis_names), np.nan)
        access_r2 = float("nan")
        if cov is not None:
            y_r, access_r2 = common.residualize(y, cov)
            rho_resid = common.spearman_vs_matrix(y_r, axis_resid)
        for j, aname in enumerate(axis_names):
            ok = np.isfinite(y) & np.isfinite(axis_mat[:, j])
            p_iid = (float(spearmanr(y[ok], axis_mat[ok, j]).pvalue)
                     if ok.sum() >= 3 else float("nan"))
            p_mosaic = common.empirical_p_two_sided(null_rhos[:, j], rho_obs[j])
            bg = common.beyond_geography(
                y, muni_xy, axis_mat[:, j:j + 1], block_m=block_m,
                n_folds=n_folds, seed=seed, geo_basis=G)
            axis_rows.append({
                "indicator": tname, "axis": aname, "n_munis": n_ok,
                "rho": float(rho_obs[j]),
                "rho_cellmean": float(rho_cell[j]),
                "rho_access_resid": float(rho_resid[j]),
                "p_mosaic": p_mosaic, "p_mosaic_floor": p_floor,
                "p_iid": p_iid,
                "null_rho_q95_abs": float(np.nanquantile(np.abs(null_rhos[:, j]), 0.95)),
                "beyond_geo_delta_r2": float(bg["delta_r2"]),
                "beyond_geo_r2_geo": float(bg["r2_geo"]),
                "access_model_r2": access_r2,
                # convenience flag (all inputs reported; characterize, don't gate):
                # spatially significant concordance carrying ~nothing beyond f(lon,lat)
                "geography_only": bool(p_mosaic <= p_floor * 1.5
                                       and bg["delta_r2"] < 0.01),
            })
        # BH-FDR across axes within this indicator (mosaic p)
        block = [r for r in axis_rows if r["indicator"] == tname and r.get("axis")]
        q = common.bh_fdr(np.array([r["p_mosaic"] for r in block]))
        for r, qv in zip(block, q):
            r["q_mosaic"] = float(qv)

        if X_sphere is not None:
            bg = common.beyond_geography(y, muni_xy, X_sphere, block_m=block_m,
                                         n_folds=n_folds, seed=seed, geo_basis=G)
            null_delta = []
            for nl in nulls[:n_perm_delta]:
                try:
                    null_delta.append(common.beyond_geography(
                        nl, muni_xy, X_sphere, block_m=block_m,
                        n_folds=n_folds, seed=seed, geo_basis=G)["delta_r2"])
                except ValueError:
                    null_delta.append(np.nan)
            nd = np.asarray(null_delta, np.float64)
            nd = nd[np.isfinite(nd)]
            p_delta = (float((1 + (nd >= bg["delta_r2"]).sum()) / (1 + len(nd)))
                       if len(nd) else float("nan"))
            sphere_rows.append({
                "indicator": tname, "n_munis": n_ok,
                "r2_geo": float(bg["r2_geo"]), "r2_full": float(bg["r2_full"]),
                "delta_r2": float(bg["delta_r2"]),
                "delta_r2_null_mean": float(nd.mean()) if len(nd) else float("nan"),
                "delta_r2_null_q95": float(np.quantile(nd, 0.95)) if len(nd) else float("nan"),
                "p_delta": p_delta,
                "p_delta_floor": 1.0 / (1.0 + len(nd)) if len(nd) else float("nan"),
                "n_emb_features": int(bg["n_emb_features"]),
                "access_model_r2": access_r2,
            })
    return pd.DataFrame(axis_rows), pd.DataFrame(sphere_rows)


# ---------------------------------------------------------------------------
# Run mode (real data; gated loaders)
# ---------------------------------------------------------------------------
def _load_axis_scores(iio, variant: str, sample_gids: np.ndarray):
    """Registered atlas axis scores for the sampled rows, or (None, None).

    Anchor-frame artifact: only consulted when `variant` IS the generation
    anchor (the parquet is keyed in the anchor gid frame)."""
    import pandas as pd
    if variant != common._anchor_variant(variant):
        print(f"[{REPORT_NAME}] variant {variant} is not the generation anchor — "
              f"skipping the anchor-frame axis atlas (SVD pseudo-axes instead)",
              flush=True)
        return None, None
    p = os.path.join(iio.out_dir(variant), "axis_atlas", "axis_scores.parquet")
    if not os.path.exists(p):
        return None, None
    import pyarrow.parquet as pq
    names = pq.ParquetFile(p).schema_arrow.names
    key = next((c for c in names if c.startswith("global_index")), None)
    axis_cols = sorted(c for c in names if c.startswith("axis_"))
    if key is None or not axis_cols:
        raise RuntimeError(f"{p}: unrecognized schema (key={key}, axes={len(axis_cols)})")
    df = pd.read_parquet(p, columns=[key] + axis_cols)
    pos = pd.Series(np.arange(len(df)), index=df[key].to_numpy(np.int64))
    take = pos.reindex(sample_gids)
    mat = np.full((len(sample_gids), len(axis_cols)), np.nan, np.float64)
    ok = take.notna().to_numpy()
    mat[ok] = df.iloc[take[ok].to_numpy(np.int64)][axis_cols].to_numpy(np.float64)
    print(f"[{REPORT_NAME}] axis atlas: {ok.sum():,}/{len(sample_gids):,} sampled "
          f"rows carry the {len(axis_cols)} registered axes", flush=True)
    return mat, axis_cols


def _muni_mean_embeddings(emb, idx_sorted: np.ndarray, codes: np.ndarray,
                          n_muni: int, chunk: int = 200_000):
    """Streaming municipality-mean embeddings: (n_muni, D) float64 means + counts.
    Never materializes the sampled row block (grows one (n_muni, D) accumulator)."""
    D = emb.shape[1]
    S = np.zeros((n_muni, D), np.float64)
    cnt = np.zeros(n_muni, np.float64)
    for a in range(0, len(idx_sorted), chunk):
        sl = idx_sorted[a:a + chunk]
        X = np.asarray(emb[sl], np.float32)
        ci = codes[a:a + chunk]
        S += common.group_sums(ci, n_muni, X)
        cnt += np.bincount(ci, minlength=n_muni)
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = S / cnt[:, None]
    mu[cnt == 0] = np.nan
    return mu, cnt


def _build_md(summary: dict, axis_df, sphere_df) -> str:
    lines = ["# Grounding Tier 1 — LABES perception survey vs the embedding", "",
             f"variant `{summary['variant']}` · {summary['n_munis']:,} municipalities "
             f"(≥{summary['min_rows']} frames) from {summary['n_rows_used']:,} sampled "
             f"frames · axes: {summary['axis_source']} · "
             f"mosaic cell {summary['null_cell_m'] / 1000:.0f} km · "
             f"CV blocks {summary['block_m'] / 1000:.0f} km", "",
             "## MAUP caveat", "", MAUP_CAVEAT, "",
             "## Per-indicator headline", "",
             "| indicator | best axis | rho | p_mosaic | q | resid rho | "
             "axis delta-R2 | sphere delta-R2 (p) |", "|---|---|--:|--:|--:|--:|--:|--:|"]
    for ind in summary["indicators_included"]:
        sub = axis_df[(axis_df["indicator"] == ind) & axis_df["axis"].notna()]
        if not len(sub):
            lines.append(f"| {ind} | (skipped) | | | | | | |")
            continue
        b = sub.loc[sub["rho"].abs().idxmax()]
        sp = None
        if sphere_df is not None and len(sphere_df):
            hit = sphere_df[sphere_df["indicator"] == ind]
            sp = hit.iloc[0] if len(hit) else None
        sph = (f"{sp['delta_r2']:+.3f} (p={sp['p_delta']:.3f})"
               if sp is not None else "—")
        lines.append(
            f"| {ind} | {b['axis']} | {b['rho']:+.3f} | {b['p_mosaic']:.3f} | "
            f"{b.get('q_mosaic', float('nan')):.3f} | {b['rho_access_resid']:+.3f} | "
            f"{b['beyond_geo_delta_r2']:+.3f} | {sph} |")
    lines += ["", "## Excluded indicators", ""]
    for d in summary["indicators_excluded"]:
        lines.append(f"- `{d['column']}` — {d['reason']}")
    lines += ["", "Full tables: `labes_perception__axis_concordance.parquet`, "
              "`labes_perception__fullsphere.parquet`, "
              "`labes_perception__municipalities.parquet`.", ""]
    return "\n".join(lines)


def run(args) -> int:
    import pandas as pd
    iio = common.iio()
    variant = args.variant
    included, excluded = perception_indicator_specs()
    perc_cols = [d["column_name"] for d in included]
    print(f"[{REPORT_NAME}] {variant}: {len(perc_cols)} numeric perception "
          f"indicators from YAML; excluded: "
          f"{[d['column_name'] for d in excluded]}", flush=True)

    # --- gated loads -------------------------------------------------------------
    lab = iio.labes(cols=perc_cols, variant=variant)          # marker-gated
    missing = [c for c in perc_cols if c not in lab.columns]
    if missing:
        raise RuntimeError(
            f"LABES sidecar for {variant} lacks perception columns {missing} — "
            f"re-run labes_enrich for this generation before Tier 1")
    geo_cols = ["canton", "municipality_name",
                *common.ACCESSIBILITY_GEODATA_COLS]
    geo = iio.geodata(cols=geo_cols, variant=variant)         # marker-gated
    xy = iio.lv95(variant)
    n = len(xy)

    # --- row sample (seeded; sorted for mmap-friendly reads) ----------------------
    rng = np.random.default_rng(args.seed)
    if args.sample and args.sample < n:
        gids = np.sort(rng.choice(n, size=args.sample, replace=False))
    else:
        gids = np.arange(n, dtype=np.int64)
    name = geo["municipality_name"].iloc[gids]
    canton = geo["canton"].iloc[gids]
    has_muni = name.notna().to_numpy() & canton.notna().to_numpy()
    gids = gids[has_muni]
    # municipality key = canton|name (municipality NAMES collide across cantons)
    muni_key = (canton.iloc[has_muni].astype(str) + "|" +
                name.iloc[has_muni].astype(str)).to_numpy()
    print(f"[{REPORT_NAME}] {len(gids):,}/{n:,} sampled rows with a municipality",
          flush=True)

    rows = pd.DataFrame({"muni_key": muni_key,
                         "x": xy[gids, 0], "y": xy[gids, 1]})
    for c in perc_cols:
        rows[c] = lab[c].to_numpy(np.float64)[gids]
    for c in common.ACCESSIBILITY_GEODATA_COLS:
        rows[c] = geo[c].to_numpy(np.float64)[gids]
    del lab, geo

    muni = municipality_table(rows, perc_cols,
                              cov_cols=list(common.ACCESSIBILITY_GEODATA_COLS),
                              min_rows=args.min_rows)
    if len(muni) < 50:
        raise RuntimeError(f"only {len(muni)} municipalities pass min_rows="
                           f"{args.min_rows} — increase --sample")
    print(f"[{REPORT_NAME}] {len(muni):,} municipalities "
          f"(median {int(muni['n_rows'].median())} frames)", flush=True)
    muni_xy = muni[["x", "y"]].to_numpy(np.float64)
    cov = common.accessibility_covariates(
        muni[list(common.ACCESSIBILITY_GEODATA_COLS)],
        extra=np.log1p(muni["n_rows"].to_numpy(np.float64)))  # coverage term

    # municipality code per sampled row (aligned with `rows`/gids order)
    key_to_i = {k: i for i, k in enumerate(muni["muni_key"].tolist())}
    keep = np.array([k in key_to_i for k in rows["muni_key"].tolist()])
    codes = np.array([key_to_i[k] for k in rows["muni_key"].tolist()
                      if k in key_to_i], np.int64)
    gids_kept = gids[keep]

    # --- per-axis representation ---------------------------------------------------
    axis_full, axis_names = _load_axis_scores(iio, variant, gids_kept)

    # --- full-sphere representation (streaming municipality-mean embedding) --------
    X_sphere, sphere_note = None, "skipped (--no-fullsphere)"
    mu_emb = None
    if not args.no_fullsphere or axis_full is None:
        emb = iio.embeddings_mmap(variant)
        mu_emb, _ = _muni_mean_embeddings(emb, gids_kept, codes, len(muni),
                                          chunk=args.chunk)
        ok_m = np.isfinite(mu_emb).all(axis=1)
        center = np.nanmean(mu_emb[ok_m], axis=0)
        Z = np.nan_to_num(mu_emb - center)
        r = min(args.svd, min(Z.shape) - 1)
        U, s, _ = np.linalg.svd(Z, full_matrices=False)
        X_sphere = U[:, :r] * s[:r]
        sphere_note = f"muni-mean embedding, top-{r} SVD comps"
        if args.no_fullsphere:
            X_sphere = None

    if axis_full is not None:
        # rows outside the atlas are all-NaN — drop them BEFORE aggregating
        # (group_sums would propagate one NaN row into the whole muni mean)
        ok_r = np.isfinite(axis_full).all(axis=1)
        axis_mat, _ = common.group_means(codes[ok_r], len(muni), axis_full[ok_r])
        axis_source = f"registered axis atlas ({len(axis_names)} axes)"
    else:
        if mu_emb is None:
            raise RuntimeError("no axis atlas AND --no-fullsphere: nothing to probe")
        n_pseudo = min(32, X_sphere.shape[1] if X_sphere is not None else args.svd)
        axis_mat = (U[:, :n_pseudo] * s[:n_pseudo])
        axis_names = [f"svd_{j + 1:02d}" for j in range(n_pseudo)]
        axis_source = (f"SVD pseudo-axes (top {n_pseudo} muni-mean embedding "
                       f"comps) — no registered atlas for {variant}")
    print(f"[{REPORT_NAME}] axes: {axis_source}; sphere: {sphere_note}", flush=True)

    targets = {c: muni[c].to_numpy(np.float64) for c in perc_cols}
    axis_df, sphere_df = analyze(
        muni_xy, np.asarray(axis_mat, np.float64), axis_names, targets, cov=cov,
        X_sphere=X_sphere, null_cell_m=args.null_cell_m, block_m=args.block_m,
        n_perm=args.n_perm, n_perm_delta=args.n_perm_delta, seed=args.seed)

    summary = {
        "report": REPORT_NAME, "variant": variant, "construct":
            "survey-perception proxy: interim validation that the embedding "
            "carries human-reported landscape perception structure",
        "maup_caveat": MAUP_CAVEAT,
        "indicators_included": perc_cols,
        "indicators_excluded": [
            {"column": d["column_name"],
             "reason": "pipe-delimited vector compression (non-scalar; "
                       "BAFU publishes no scalar index here)"} for d in excluded],
        "n_rows_sampled": int(len(gids)), "n_rows_used": int(keep.sum()),
        "n_munis": int(len(muni)), "min_rows": args.min_rows,
        "axis_source": axis_source, "sphere_representation": sphere_note,
        "null_cell_m": args.null_cell_m, "block_m": args.block_m,
        "n_perm": args.n_perm, "n_perm_delta": args.n_perm_delta,
        "seed": args.seed, "sample": args.sample,
        "within_muni_std_mean": {
            c: float(muni[f"{c}__within_std"].mean()) for c in perc_cols},
        "headline": {},
    }
    for ind in perc_cols:
        sub = axis_df[(axis_df["indicator"] == ind) & axis_df["axis"].notna()]
        if not len(sub):
            continue
        b = sub.loc[sub["rho"].abs().idxmax()]
        h = {"best_axis": b["axis"], "rho": float(b["rho"]),
             "p_mosaic": float(b["p_mosaic"]),
             "rho_access_resid": float(b["rho_access_resid"]),
             "axis_beyond_geo_delta_r2": float(b["beyond_geo_delta_r2"]),
             "geography_only": bool(b["geography_only"])}
        if sphere_df is not None and len(sphere_df):
            hit = sphere_df[sphere_df["indicator"] == ind]
            if len(hit):
                h["sphere_delta_r2"] = float(hit.iloc[0]["delta_r2"])
                h["sphere_p_delta"] = float(hit.iloc[0]["p_delta"])
        summary["headline"][ind] = h

    out_dir = args.out_dir or common.grounding_dir(variant)
    muni_out = muni.drop(columns=[c for c in muni.columns if c.endswith("__within_std")])
    paths = common.write_report(
        REPORT_NAME, summary,
        tables={"axis_concordance": axis_df,
                **({"fullsphere": sphere_df} if sphere_df is not None and len(sphere_df) else {}),
                "municipalities": muni_out},
        out_dir=out_dir, variant=variant,
        md_text=_build_md(summary, axis_df, sphere_df))
    print(f"[{REPORT_NAME}] wrote {paths['json']}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Selftest (synthetic municipality data; touches nothing)
# ---------------------------------------------------------------------------
def _selftest() -> int:
    print("[selftest] grounding/labes_perception.py")
    import pandas as pd
    rng = np.random.default_rng(0)

    # --- synthetic municipalities --------------------------------------------------
    m = 400
    muni_xy = np.column_stack([rng.uniform(2_500_000, 2_600_000, m),
                               rng.uniform(1_100_000, 1_200_000, m)])
    geo_field = (np.sin(muni_xy[:, 0] / 20_000.0)
                 + np.cos(muni_xy[:, 1] / 25_000.0))          # smooth, spline-capturable
    signal = rng.standard_normal(m)                            # non-geographic latent
    axis_a = signal + 0.3 * rng.standard_normal(m)             # carries the signal
    axis_b = rng.standard_normal(m)                            # noise axis
    axis_c = geo_field + 0.2 * rng.standard_normal(m)          # pure place-code axis
    axis_mat = np.column_stack([axis_a, axis_b, axis_c])
    axis_names = ["axis_a", "axis_b", "axis_c"]
    ind_beauty = 1.2 * signal + 0.4 * geo_field + 0.3 * rng.standard_normal(m)
    ind_geo = geo_field + 0.1 * rng.standard_normal(m)         # geography-only proxy
    cov = np.column_stack([rng.standard_normal(m),
                           0.5 * ind_beauty + rng.standard_normal(m)])  # 2nd = confounded

    axis_df, sphere_df = analyze(
        muni_xy, axis_mat, axis_names,
        {"ind_beauty": ind_beauty, "ind_geo": ind_geo},
        cov=cov, X_sphere=axis_mat, null_cell_m=10_000.0, block_m=20_000.0,
        n_perm=60, n_perm_delta=10, seed=0)

    def row(ind, ax):
        r = axis_df[(axis_df["indicator"] == ind) & (axis_df["axis"] == ax)]
        assert len(r) == 1, (ind, ax)
        return r.iloc[0]

    floor = 1.0 / 61.0
    # planted visual signal: found on the right axis, spatially significant,
    # and carrying variance beyond the f(lon,lat) baseline
    ra = row("ind_beauty", "axis_a")
    assert ra["rho"] > 0.6, ra["rho"]
    assert ra["p_mosaic"] <= floor * 1.5, ra["p_mosaic"]
    assert ra["q_mosaic"] < 0.05, ra["q_mosaic"]
    assert ra["beyond_geo_delta_r2"] > 0.2, ra["beyond_geo_delta_r2"]
    assert not ra["geography_only"]
    # noise axis: quiet
    rb = row("ind_beauty", "axis_b")
    assert abs(rb["rho"]) < 0.2 and rb["p_mosaic"] > floor * 1.5, dict(rb)
    # geography-only indicator on the place-code axis: concordant AND spatially
    # significant (the mosaic null destroys placement) but ~nothing beyond
    # geography -> the geography_only flag is exactly this pattern
    rc = row("ind_geo", "axis_c")
    assert rc["rho"] > 0.7, rc["rho"]
    assert rc["beyond_geo_delta_r2"] < 0.05, rc["beyond_geo_delta_r2"]
    assert rc["geography_only"], dict(rc)
    # accessibility partial: the confounded covariate shrinks the residual rho
    assert abs(ra["rho_access_resid"]) < abs(ra["rho"]), \
        (ra["rho_access_resid"], ra["rho"])

    # full-sphere: beauty carries signal beyond geography, geo-only does not
    sb = sphere_df[sphere_df["indicator"] == "ind_beauty"].iloc[0]
    sg = sphere_df[sphere_df["indicator"] == "ind_geo"].iloc[0]
    assert sb["delta_r2"] > 0.2, dict(sb)
    assert sb["p_delta"] <= 1.0 / 11.0 + 1e-9, sb["p_delta"]
    assert sg["r2_geo"] > 0.7, dict(sg)
    assert abs(sg["delta_r2"]) < 0.05, dict(sg)

    # --- municipality aggregation (row-level contract) ------------------------------
    n_per = 30
    rows = pd.DataFrame({
        "muni_key": np.repeat([f"m{i}" for i in range(50)], n_per),
        "x": np.repeat(muni_xy[:50, 0], n_per) + rng.normal(0, 200, 50 * n_per),
        "y": np.repeat(muni_xy[:50, 1], n_per) + rng.normal(0, 200, 50 * n_per),
        "ind": np.repeat(ind_beauty[:50], n_per),               # muni-constant
        "cov1": rng.standard_normal(50 * n_per),
    })
    tab = municipality_table(rows, ["ind"], cov_cols=["cov1"], min_rows=10)
    assert len(tab) == 50 and (tab["n_rows"] == n_per).all()
    assert np.allclose(np.sort(tab["ind"].to_numpy()), np.sort(ind_beauty[:50]))
    assert (tab["ind__within_std"] < 1e-9).all()               # constancy diagnostic
    tab2 = municipality_table(rows.iloc[:25], ["ind"], min_rows=30)
    assert len(tab2) == 0                                       # min_rows filter

    # --- indicator identification from the registered YAML --------------------------
    try:
        included, excluded_specs = perception_indicator_specs()
        inc_cols = {d["column_name"] for d in included}
        exc_cols = {d["column_name"] for d in excluded_specs}
        assert "labes_ind24_landschaftsschoenheit" in inc_cols, inc_cols
        assert "labes_ind_neu22_gesamturteil" in inc_cols
        assert "labes_ind_neu17_landschaftscharakter" in exc_cols  # pipe-delimited
        assert "labes_ind_neu18_landschaftsveraenderung" in exc_cols
        assert not (inc_cols & exc_cols)
        yaml_note = f"{len(inc_cols)} numeric / {len(exc_cols)} excluded"
    except FileNotFoundError:
        yaml_note = "yaml absent (env without repo) — spec check skipped"

    # --- report build + MAUP embedding ----------------------------------------------
    import tempfile
    fake_summary = {"variant": "selftest", "n_munis": m, "min_rows": 1,
                    "n_rows_used": m, "axis_source": "synthetic",
                    "null_cell_m": 10_000.0, "block_m": 20_000.0,
                    "indicators_included": ["ind_beauty", "ind_geo"],
                    "indicators_excluded": [{"column": "x", "reason": "r"}],
                    "maup_caveat": MAUP_CAVEAT}
    md = _build_md(fake_summary, axis_df, sphere_df)
    assert "MAUP" in md and "Modifiable Areal Unit Problem" in md
    assert "ind_beauty" in md
    with tempfile.TemporaryDirectory() as td:
        paths = common.write_report("selftest_labes", fake_summary,
                                    tables={"axis_concordance": axis_df},
                                    out_dir=td, md_text=md)
        assert os.path.exists(paths["md"]) and os.path.exists(paths["json"])
        assert "Modifiable Areal Unit Problem" in json.load(
            open(paths["json"]))["maup_caveat"]

    print(f"[selftest] grounding/labes_perception.py OK "
          f"(beauty: rho={ra['rho']:+.2f} delta={ra['beyond_geo_delta_r2']:.2f}; "
          f"geo-only: rho={rc['rho']:+.2f} delta={rc['beyond_geo_delta_r2']:+.3f} "
          f"flagged={bool(rc['geography_only'])}; sphere delta "
          f"{sb['delta_r2']:.2f}/{sg['delta_r2']:+.3f}; yaml: {yaml_note})")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true",
                    help="known-answer check on synthetic municipalities; touches nothing")
    ap.add_argument("--variant", default=os.environ.get("LANDSCAPE_VARIANT", "7b"))
    ap.add_argument("--sample", type=int, default=1_000_000,
                    help="row subsample (0 = all rows)")
    ap.add_argument("--min-rows", type=int, default=20,
                    help="min sampled frames per municipality")
    ap.add_argument("--null-cell-m", type=float, default=25_000.0,
                    help="cell-mosaic null granularity over municipality centroids")
    ap.add_argument("--block-m", type=float, default=25_000.0,
                    help="spatial-block size for the beyond-geography CV folds")
    ap.add_argument("--n-perm", type=int, default=200,
                    help="mosaic-null draws for Spearman p")
    ap.add_argument("--n-perm-delta", type=int, default=20,
                    help="mosaic-null draws for the full-sphere delta-R^2 p")
    ap.add_argument("--svd", type=int, default=128,
                    help="SVD components of the muni-mean embedding (full-sphere)")
    ap.add_argument("--chunk", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-fullsphere", action="store_true",
                    help="skip the embedding streaming pass (axes only)")
    ap.add_argument("--out-dir", default=None,
                    help="override report dir (default <anchor_dir>/grounding)")
    args = ap.parse_args(argv)
    if args.selftest:
        return _selftest()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
