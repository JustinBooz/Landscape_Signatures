#!/usr/bin/env python
"""grounding.locals_tourists — Fischer locals-vs-tourists micro-study (Tier 2, revealed behavior).

PROXY KIND: revealed behavior, split by WHO is attending. Eric Fischer's "Locals and
Tourists" (Flickr set 72157624209158632, June 2010, built on the Geotaggers' World
Atlas) showed that locals and tourists photograph systematically different places.
We reanalyze that construct over Switzerland and ask whether the DIFFERENCE between
touristic and everyday attention is linearly readable from the frozen embedding
field. Design doc: v2/LOCALS_TOURISTS_STUDY.md.

THE FISCHER RULE (pinned verbatim from his album description; verified 2026-07-16):
  * Blue  = locals:  "people who have taken pictures in this city dated over a
                      range of a month or more."
  * Red   = tourists: "people who seem to be a local of a different city and who
                      took pictures in this city for less than a month."
  * Yellow = undetermined: "it can't be determined whether or not the photographer
                      was a tourist (because they haven't taken pictures anywhere
                      for over a month)."
The only Swiss city in his published set is "Locals and Tourists #66 (GTWA #58):
Zurich" — every other city window below is OUR extension, labeled as such.

OPERATIONALIZATION (pinned):
  * "city" -> a 25 km LV95 region cell (REGION_CELL_M); "a month" -> a >= 30-day
    span of date_taken within the region (SPAN_LOCAL_DAYS).
  * label per (photographer, region): LOCAL if span >= 30 d; else TOURIST_STRICT
    if the photographer is local to at least one OTHER region (in-corpus, or via
    the optional --user-home-parquet sidecar); else UNDETERMINED (Fischer yellow).
  * The Tier-2 fetch is CH-bbox-only (fetch_grounding_data.py CH_BBOX + 0.15 deg),
    so foreign visitors can never show local-elsewhere evidence — Fischer-strict
    tourists are DOMESTIC tourists only. Two modes are therefore always computed:
      strict  = Fischer-faithful (tourist = tourist_strict; undetermined excluded)
      relaxed = tourist = tourist_strict + undetermined (short-burst visitors with
                no CH home region — overwhelmingly foreign tourists in a CH corpus)
    The registered primary for analyses (a)/(b) is RELAXED; strict is the
    Fischer-faithful sensitivity. Both are reported side by side.

FIELDS: per FIELD_CELL_M cell, DISTINCT photographers per class (one user counts
once per cell per class — prolific-user damping; the photo-count field is a
reported diagnostic only). Contrast = shrunken log-ratio (Monroe/Fightin'-Words
informative-Dirichlet style, the pole_terms convention): positive = tourist-heavy.
Both class fields (log1p) and the contrast are accessibility-residualized
(grounding.common.residualize on geodata cell means + log manifest coverage).

THE STUDY: (a) which axes track TOURIST vs LOCAL attention — per-axis Spearman vs
the residualized fields with the torus-shift lattice null (photo_density
convention; never i.i.d.) + BH-FDR, and a sparse (Lasso) spatial-block-CV
regression; (b) the registered question — "is touristic-vs-everyday attention
linearly decodable from the visual embedding field?" — heldout spatial-block R^2
of contrast ~ axes vs the torus null, plus common.beyond_geography; (c) city-window
zooms (Zurich = Fischer-verified + 5 labeled extensions) mirroring his maps over
our fields; (d) confounds reported in meta+md (era, access share, urban share).

DATA-GATED: refuses loudly when the Tier-2 YFCC fetch is absent —
  conda run -n baukultur_vpr python scripts/one_off/fetch_grounding_data.py --only yfcc
CPU-only. Known-answer check: python -m graph_pipeline.grounding.locals_tourists --selftest
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "6")

import argparse
import json
import sys

import numpy as np

try:
    from ..interrogation import io as iio
    from . import common
    from . import photo_density as pdens
except ImportError:  # pragma: no cover — direct-script invocation
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))))
    from graph_pipeline.interrogation import io as iio  # type: ignore
    from graph_pipeline.grounding import common  # type: ignore
    from graph_pipeline.grounding import photo_density as pdens  # type: ignore

_REPO = os.environ.get("LS_REPO", "/home/jubooz/landscape_signatures")

# --- pinned study constants -------------------------------------------------------
SPAN_LOCAL_DAYS = 30.0        # Fischer: "a range of a month or more"
REGION_CELL_M = 25_000.0      # the "city" granule for locality
FIELD_CELL_M = 2_000.0        # country-scale attention fields
CITY_CELL_M = 250.0           # city-window zoom lattice
CITY_RADIUS_M = 6_000.0       # half-width of the square city window
ALPHA0 = 100.0                # total Dirichlet pseudocount per class (shrinkage)
N_TORUS_SHIFTS = 99           # country-scale null draws (cities: min(nx*ny-1, 99))
MIN_ROWS_PER_CELL = 5         # manifest rows for an axis/access cell mean to count
MIN_CONTRAST_USERS = 3        # local+tourist photographers for a contrast cell
BLOCK_M = 25_000.0            # spatial-CV block size (cells -> blocks)
N_FOLDS = 5
YEAR_MIN, YEAR_MAX = 1990, 2020   # date_taken sanity window (era histogram reported)
MODES = ("relaxed", "strict")     # relaxed = registered primary (CH-bbox fetch)

# City windows (LV95 centers). fischer_map pins the verified provenance; None =
# OUR extension (Fischer's set contains no other Swiss city — verified 2026-07-16).
CITIES = {
    "zurich":   {"e": 2_683_300.0, "n": 1_247_800.0,
                 "fischer_map": "Locals and Tourists #66 (GTWA #58): Zurich"},
    "geneva":   {"e": 2_499_800.0, "n": 1_118_400.0, "fischer_map": None},
    "basel":    {"e": 2_611_600.0, "n": 1_267_300.0, "fischer_map": None},
    "bern":     {"e": 2_600_300.0, "n": 1_199_700.0, "fischer_map": None},
    "lausanne": {"e": 2_538_200.0, "n": 1_152_300.0, "fischer_map": None},
    "luzern":   {"e": 2_666_200.0, "n": 1_211_500.0, "fischer_map": None},
}

LABEL_LOCAL, LABEL_TOURIST, LABEL_UNDET = "local", "tourist", "undetermined"


# ---------------------------------------------------------------------------
# 1. Fischer classification (pure; selftest-covered)
# ---------------------------------------------------------------------------
def classify_photographers(photos, span_local_days: float = SPAN_LOCAL_DAYS,
                           region_cell_m: float = REGION_CELL_M,
                           users_local_elsewhere=None):
    """Fischer's rule per (photographer, 25 km region).

    `photos`: DataFrame with columns user_id, t (datetime64), e, n (LV95). Returns
    (photos + [region_ix, region_iy, label], user_regions frame). Labels:
    'local' (span >= span_local_days in the region), 'tourist' (short span AND
    local to a DIFFERENT region — in-corpus, or listed in `users_local_elsewhere`,
    the external home-evidence sidecar), 'undetermined' (Fischer yellow: not local
    anywhere observable)."""
    import pandas as pd
    if photos["t"].isna().any():
        raise ValueError("photos.t contains NaT — drop undated rows before "
                         "classification (the rule is date-based)")
    df = photos.copy(deep=False)
    df["region_ix"] = np.floor(df["e"].to_numpy(np.float64) / region_cell_m).astype(np.int64)
    df["region_iy"] = np.floor(df["n"].to_numpy(np.float64) / region_cell_m).astype(np.int64)
    g = (df.groupby(["user_id", "region_ix", "region_iy"], sort=False)["t"]
           .agg(["min", "max", "size"]).reset_index())
    g["span_days"] = (g["max"] - g["min"]).dt.total_seconds() / 86_400.0
    g["is_local"] = g["span_days"] >= span_local_days
    n_local = g.groupby("user_id", sort=False)["is_local"].transform("sum")
    local_elsewhere = (n_local - g["is_local"].astype(int)) > 0
    ext = set(users_local_elsewhere) if users_local_elsewhere is not None else set()
    if ext:
        local_elsewhere = local_elsewhere | g["user_id"].isin(ext)
    g["label"] = np.where(g["is_local"], LABEL_LOCAL,
                          np.where(local_elsewhere, LABEL_TOURIST, LABEL_UNDET))
    out = df.merge(g[["user_id", "region_ix", "region_iy", "label", "span_days"]],
                   on=["user_id", "region_ix", "region_iy"], how="left",
                   validate="many_to_one")
    if out["label"].isna().any():
        raise RuntimeError("classification merge left unlabeled photos — internal bug")
    return out, g.drop(columns=["min", "max"]).rename(columns={"size": "n_photos"})


def mode_class(labels: np.ndarray, mode: str) -> np.ndarray:
    """Per-photo class under a mode: 'local'/'tourist'/'' (excluded).

    strict = Fischer-faithful (undetermined excluded); relaxed = undetermined
    counted as tourist (CH-bbox rationale, module docstring)."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    lab = np.asarray(labels, dtype=object)
    out = np.where(lab == LABEL_LOCAL, LABEL_LOCAL,
                   np.where(lab == LABEL_TOURIST, LABEL_TOURIST,
                            LABEL_TOURIST if mode == "relaxed" else ""))
    return out


def class_user_fields(user: np.ndarray, cls: np.ndarray, cell_idx: np.ndarray,
                      n_cells: int):
    """DISTINCT-photographer count per cell per class -> (local_u, tourist_u).

    One user counts once per (cell, class) — the prolific-user damping pinned in
    the docstring. Rows with cls == '' are excluded."""
    import pandas as pd
    keep = cls != ""
    df = pd.DataFrame({"u": user[keep], "c": cell_idx[keep], "k": cls[keep]})
    df = df.drop_duplicates()
    out = {}
    for k in (LABEL_LOCAL, LABEL_TOURIST):
        sub = df[df["k"] == k]
        out[k] = np.bincount(sub["c"].to_numpy(np.int64),
                             minlength=n_cells).astype(np.float64)
    return out[LABEL_LOCAL], out[LABEL_TOURIST]


def shrunken_log_ratio(tourist: np.ndarray, local: np.ndarray,
                       alpha0: float = ALPHA0, support=None):
    """Per-cell tourist-vs-local contrast with informative-Dirichlet shrinkage
    (Monroe et al. / Fightin'-Words style — the pole_terms convention).

    contrast_c = log((t_c + a)/(T + alpha0)) - log((l_c + a)/(L + alpha0)),
    a = alpha0/n_support_cells; z_c = contrast_c / sqrt(1/(t_c+a) + 1/(l_c+a)).
    Positive = tourist-heavy. Thin cells shrink toward the global mix (|z| small).
    `support` (bool mask) restricts which cells define n_support and get values;
    default = cells with any count. Returns (contrast, z) with NaN off-support."""
    t = np.asarray(tourist, np.float64)
    l = np.asarray(local, np.float64)
    if t.shape != l.shape:
        raise ValueError(f"shape mismatch {t.shape} vs {l.shape}")
    sup = (t + l) > 0 if support is None else np.asarray(support, bool)
    n_sup = int(sup.sum())
    if n_sup < 3:
        raise ValueError(f"contrast degenerate: {n_sup} support cells")
    a = alpha0 / n_sup
    T, L = t[sup].sum(), l[sup].sum()
    if T <= 0 or L <= 0:
        raise ValueError(f"one class is empty on support (T={T}, L={L}) — "
                         "no contrast is definable")
    contrast = np.full(t.shape, np.nan)
    z = np.full(t.shape, np.nan)
    contrast[sup] = (np.log(t[sup] + a) - np.log(T + alpha0)
                     - np.log(l[sup] + a) + np.log(L + alpha0))
    z[sup] = contrast[sup] / np.sqrt(1.0 / (t[sup] + a) + 1.0 / (l[sup] + a))
    return contrast, z


# ---------------------------------------------------------------------------
# 2. Decodability (registered question) — sparse regression, spatial-block CV,
#    torus null on the target lattice
# ---------------------------------------------------------------------------
def _cell_blocks(idx: np.ndarray, ny: int, cell_m: float,
                 block_m: float = BLOCK_M) -> np.ndarray:
    """Spatial-block id per LATTICE CELL (idx = ix*ny+iy), blocks of block_m."""
    bfac = max(1, int(round(block_m / cell_m)))
    ix, iy = idx // ny, idx % ny
    return (ix // bfac) * 1_000_003 + (iy // bfac)


def _pooled_holdout_r2(X: np.ndarray, y: np.ndarray, blocks: np.ndarray,
                       alpha: float, n_folds: int, seed: int) -> float:
    """Pooled held-out R^2 of Lasso(alpha) under block K-folds (never row splits)."""
    from sklearn.linear_model import Lasso
    rng = np.random.default_rng(seed)
    uniq = np.unique(blocks)
    fold_of = dict(zip(uniq.tolist(), (rng.permutation(len(uniq)) % n_folds).tolist()))
    row_fold = np.array([fold_of[b] for b in blocks.tolist()], np.int64)
    pred = np.full(len(y), np.nan)
    for f in range(n_folds):
        tr, te = row_fold != f, row_fold == f
        if te.sum() < 3 or tr.sum() < X.shape[1] + 2:
            continue
        m = Lasso(alpha=alpha, max_iter=20_000).fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    held = np.isfinite(pred)
    if held.sum() < 10:
        return float("nan")
    sst = float(((y[held] - y[held].mean()) ** 2).sum())
    if sst <= 0:
        return float("nan")
    return 1.0 - float(((y[held] - pred[held]) ** 2).sum()) / sst


def decodability(y_lattice: np.ndarray, axes_lattice: np.ndarray, axis_names,
                 nx: int, ny: int, cell_m: float, rng,
                 n_shifts: int = N_TORUS_SHIFTS, block_m: float = BLOCK_M,
                 n_folds: int = N_FOLDS, seed: int = 0) -> dict:
    """The registered (b): is the target field linearly decodable from the axes?

    Sparse model = Lasso; alpha by LassoCV under spatial-block folds; skill =
    pooled held-out R^2 at that alpha; null = the SAME fit protocol on torus-
    shifted targets (placement destroyed, granularity/autocorrelation preserved).
    Returns dict with r2, p_torus, alpha, per-axis coefs, null stats."""
    from sklearn.linear_model import Lasso, LassoCV
    y_lattice = np.asarray(y_lattice, np.float64)
    A = np.asarray(axes_lattice, np.float64)
    if A.shape[0] != nx * ny or len(y_lattice) != nx * ny:
        raise ValueError(f"lattice mismatch: axes {A.shape}, y {y_lattice.shape}, "
                         f"nx*ny {nx * ny}")
    ax_ok = np.isfinite(A).all(axis=1)

    def _fit_r2(yv_lat, alpha=None):
        ok = ax_ok & np.isfinite(yv_lat)
        if ok.sum() < 30:
            return float("nan"), alpha, None, int(ok.sum())
        idx = np.flatnonzero(ok)
        Xo = A[ok]
        mu, sd = Xo.mean(0), Xo.std(0)
        sd[sd == 0] = 1.0
        Xz = (Xo - mu) / sd
        yv = yv_lat[ok]
        blocks = _cell_blocks(idx, ny, cell_m, block_m)
        if alpha is None:
            uniq = np.unique(blocks)
            fold_of = dict(zip(uniq.tolist(),
                               (np.random.default_rng(seed).permutation(len(uniq))
                                % n_folds).tolist()))
            row_fold = np.array([fold_of[b] for b in blocks.tolist()], np.int64)
            splits = [(np.flatnonzero(row_fold != f), np.flatnonzero(row_fold == f))
                      for f in range(n_folds)]
            splits = [(a_, b_) for a_, b_ in splits if len(b_) >= 3]
            cv = LassoCV(cv=splits, alphas=25, max_iter=20_000,
                         random_state=seed).fit(Xz, yv)
            alpha = float(cv.alpha_)
        r2 = _pooled_holdout_r2(Xz, yv, blocks, alpha, n_folds, seed)
        coefs = Lasso(alpha=alpha, max_iter=20_000).fit(Xz, yv).coef_
        return r2, alpha, coefs, int(ok.sum())

    r2_obs, alpha, coefs, n_cells_used = _fit_r2(y_lattice)
    Y = y_lattice.reshape(nx, ny)
    null = np.empty(n_shifts)
    for i in range(n_shifts):
        dx = int(rng.integers(1, max(2, nx)))
        dy = int(rng.integers(1, max(2, ny)))
        ys = np.roll(np.roll(Y, dx, axis=0), dy, axis=1).ravel()
        null[i] = _fit_r2(ys, alpha=alpha)[0]
    fin = null[np.isfinite(null)]
    p = (float((1.0 + (fin >= r2_obs).sum()) / (1.0 + len(fin)))
         if np.isfinite(r2_obs) and len(fin) else float("nan"))
    return {"r2_heldout": float(r2_obs), "p_torus": p,
            "null_r2_q95": float(np.quantile(fin, 0.95)) if len(fin) else float("nan"),
            "null_r2_mean": float(fin.mean()) if len(fin) else float("nan"),
            "p_floor": 1.0 / (1.0 + max(1, len(fin))), "alpha": alpha,
            "n_cells": n_cells_used, "n_shifts_valid": int(len(fin)),
            "n_selected": int((np.abs(coefs) > 1e-10).sum()) if coefs is not None else 0,
            "coefs": ({str(nm): float(c) for nm, c in zip(axis_names, coefs)
                       if abs(c) > 1e-10} if coefs is not None else {})}


# ---------------------------------------------------------------------------
# 3. Per-axis association table (a)
# ---------------------------------------------------------------------------
def axis_association_table(field_lattices: dict, axes_lattice: np.ndarray,
                           axis_names, nx: int, ny: int, rng,
                           n_shifts: int = N_TORUS_SHIFTS):
    """Per-axis Spearman vs each named field lattice, torus null, BH-FDR per field.

    Returns a DataFrame: axis x {rho, p_torus, q_fdr, null_abs_q95, n_cells} per
    field (long format: one row per (axis, field))."""
    import pandas as pd
    rows = []
    for fname, fvals in field_lattices.items():
        recs = []
        for j, aname in enumerate(axis_names):
            r = pdens.spearman_torus(np.asarray(fvals, np.float64),
                                     axes_lattice[:, j].astype(np.float64),
                                     nx, ny, rng, n_shifts=n_shifts)
            recs.append({"field": fname, "axis": str(aname), **r})
        q = common.bh_fdr(np.array([r["p_torus"] for r in recs], np.float64))
        for r, qv in zip(recs, q):
            r["q_fdr"] = float(qv)
        rows.extend(recs)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4. City-window zoom (c)
# ---------------------------------------------------------------------------
def city_fields(photos_lab, mode: str, center_e: float, center_n: float,
                radius_m: float = CITY_RADIUS_M, cell_m: float = CITY_CELL_M):
    """Fischer-map counterpart for one city window: fine-lattice distinct-user
    fields + shrunken contrast. Square window (|de|,|dn| <= radius). Returns
    dict(grids + lattice meta) or None when the window is too thin (<30 users
    with any classified photo). RAW fields (no accessibility residualization —
    city windows are uniformly accessible; doc §analysis)."""
    e = photos_lab["e"].to_numpy(np.float64)
    n = photos_lab["n"].to_numpy(np.float64)
    inw = (np.abs(e - center_e) <= radius_m) & (np.abs(n - center_n) <= radius_m)
    sub = photos_lab[inw]
    if len(sub) == 0:
        return None
    cls = mode_class(sub["label"].to_numpy(), mode)
    n_users = sub.loc[cls != "", "user_id"].nunique()
    if n_users < 30:
        return None
    # anchor the lattice on the WINDOW (not the points) so grids are comparable
    ox = int(np.floor((center_e - radius_m) / cell_m))
    oy = int(np.floor((center_n - radius_m) / cell_m))
    nx = ny = int(np.ceil(2 * radius_m / cell_m))
    ix = np.clip(np.floor(sub["e"].to_numpy(np.float64) / cell_m).astype(np.int64) - ox,
                 0, nx - 1)
    iy = np.clip(np.floor(sub["n"].to_numpy(np.float64) / cell_m).astype(np.int64) - oy,
                 0, ny - 1)
    cell_idx = ix * ny + iy
    local_u, tourist_u = class_user_fields(sub["user_id"].to_numpy(), cls,
                                           cell_idx, nx * ny)
    contrast, z = shrunken_log_ratio(tourist_u, local_u)
    return {"local_users": local_u.reshape(nx, ny),
            "tourist_users": tourist_u.reshape(nx, ny),
            "contrast": contrast.reshape(nx, ny), "contrast_z": z.reshape(nx, ny),
            "nx": nx, "ny": ny, "origin_cell": (ox, oy), "cell_m": float(cell_m),
            "n_users": int(n_users), "n_photos": int((cls != "").sum())}


# ---------------------------------------------------------------------------
# 5. Run mode (data-gated)
# ---------------------------------------------------------------------------
def _load_photos(args):
    """Tier-2 YFCC parquet -> classified-ready frame (user_id, t, e, n).

    Reuses photo_density.load_yfcc (fetch-gate + manifest status check + schema
    refusal). Additional drops here (all counted in the returned stats): videos
    (marker!=0), accuracy < floor, unparseable date_taken (the rule is date-
    based), date outside the sanity window."""
    import pandas as pd
    yf = pdens.load_yfcc(args.data_dir)
    stats = {"n_fetched": int(len(yf))}
    photos = yf[(yf["marker"].fillna(0).astype(int) == 0)
                & (pd.to_numeric(yf["accuracy"], errors="coerce")
                   >= args.min_accuracy)].reset_index(drop=True)
    stats["n_after_marker_accuracy"] = int(len(photos))
    t = pd.to_datetime(photos["date_taken"], errors="coerce")
    ok_t = t.notna() & (t.dt.year >= args.year_min) & (t.dt.year <= args.year_max)
    stats["n_undated_or_out_of_era"] = int((~ok_t).sum())
    photos, t = photos[ok_t].reset_index(drop=True), t[ok_t].reset_index(drop=True)
    if len(photos) < 1000:
        raise RuntimeError(
            f"only {len(photos)} usable YFCC photos after filters "
            f"({stats}) — subset too thin for the Fischer reanalysis")
    xy = pdens.wgs84_to_lv95(photos["longitude"].to_numpy(np.float64),
                             photos["latitude"].to_numpy(np.float64))
    df = pd.DataFrame({"user_id": photos["user_nsid"].astype(str),
                       "photo_id": photos["photo_id"].astype(str),
                       "t": t, "e": xy[:, 0], "n": xy[:, 1]})
    df = df.drop_duplicates(subset=["user_id", "photo_id"]).reset_index(drop=True)
    stats["n_usable"] = int(len(df))
    stats["n_users"] = int(df["user_id"].nunique())
    stats["era_histogram"] = {int(y): int(c) for y, c in
                              df["t"].dt.year.value_counts().sort_index().items()}
    return df, stats


def _load_user_home_sidecar(path: str | None):
    """Optional external home-evidence sidecar: parquet with user_id +
    is_local_elsewhere (bool). Returns the set of user_ids with evidence."""
    if not path:
        return None
    import pandas as pd
    if not os.path.exists(path):
        raise FileNotFoundError(f"--user-home-parquet {path} does not exist")
    df = pd.read_parquet(path)
    need = {"user_id", "is_local_elsewhere"}
    if need - set(df.columns):
        raise RuntimeError(f"{path} must carry columns {sorted(need)}; "
                           f"has {list(df.columns)}")
    return set(df.loc[df["is_local_elsewhere"].astype(bool), "user_id"].astype(str))


def run(args) -> int:
    import pandas as pd
    variant = args.variant
    rng = np.random.default_rng(args.seed)
    photos, stats = _load_photos(args)
    print(f"[locals_tourists] {stats['n_usable']:,} usable photos / "
          f"{stats['n_users']:,} photographers (of {stats['n_fetched']:,} fetched)")

    # classification is on the FULL usable set (pre-bbox-clip: local-elsewhere
    # evidence must see the margin frames the fetch kept outside CH proper)
    ext = _load_user_home_sidecar(args.user_home_parquet)
    photos_lab, user_regions = classify_photographers(
        photos, span_local_days=args.span_local_days,
        region_cell_m=args.region_cell_m, users_local_elsewhere=ext)
    lab_counts = photos_lab["label"].value_counts().to_dict()
    print(f"[locals_tourists] photo labels: {lab_counts}")

    # shared lattice anchored on the manifest bbox (photo_density convention)
    n, _ = iio.embeddings_shape(variant)
    ridx = np.sort(rng.choice(n, size=min(args.sample, n), replace=False))
    mxy = iio.lv95(variant)[ridx]
    bbox = (mxy[:, 0].min(), mxy[:, 1].min(), mxy[:, 0].max(), mxy[:, 1].max())
    pe = photos_lab["e"].to_numpy(np.float64)
    pn = photos_lab["n"].to_numpy(np.float64)
    inb = (pe >= bbox[0]) & (pe <= bbox[2]) & (pn >= bbox[1]) & (pn <= bbox[3])
    photos_ch = photos_lab[inb].reset_index(drop=True)
    print(f"[locals_tourists] {len(photos_ch):,} photos inside the corpus bbox")

    pxy = np.column_stack([photos_ch["e"].to_numpy(np.float64),
                           photos_ch["n"].to_numpy(np.float64)])
    all_xy = np.vstack([mxy, pxy])
    cell_all, nx, ny, origin = pdens.factorize_cells(all_xy, args.cell_m)
    cell_man, cell_photo = cell_all[:len(mxy)], cell_all[len(mxy):]
    n_cells = nx * ny

    # accessibility covariates (photo_density registered set) + log coverage
    geo = iio.geodata(cols=pdens.ACCESS_COLS, variant=variant)
    A_cols = []
    for c in pdens.ACCESS_COLS:
        v = geo[c].to_numpy(np.float64)[ridx]
        if "distance" in c:
            v = np.log1p(np.clip(v, 0, None))
        m, _ = pdens.cell_mean(v, cell_man, n_cells)
        A_cols.append(m)
    _ones, man_cnt = pdens.cell_mean(np.ones(len(ridx)), cell_man, n_cells)
    A_cols.append(np.log1p(man_cnt))                       # coverage prior term
    A = np.column_stack(A_cols)
    support = man_cnt >= args.min_rows_per_cell

    # registered axis fields (cell means over the manifest sample)
    scores_full, axis_names = _axis_scores(variant, n)
    axes_lattice = np.full((n_cells, len(axis_names)), np.nan)
    for j in range(len(axis_names)):
        mval, mcnt = pdens.cell_mean(scores_full[ridx, j].astype(np.float64),
                                     cell_man, n_cells)
        axes_lattice[:, j] = np.where(mcnt >= args.min_rows_per_cell, mval, np.nan)

    user = photos_ch["user_id"].to_numpy()
    results, tables, npz_payload = {}, {}, {}
    for mode in MODES:
        cls = mode_class(photos_ch["label"].to_numpy(), mode)
        local_u, tourist_u = class_user_fields(user, cls, cell_photo, n_cells)
        contrast, z = shrunken_log_ratio(
            tourist_u, local_u, alpha0=args.alpha0,
            support=support & ((tourist_u + local_u) >= args.min_contrast_users))
        log_l = np.where(support, np.log1p(local_u), np.nan)
        log_t = np.where(support, np.log1p(tourist_u), np.nan)
        okA = np.isfinite(A).all(axis=1)
        fields = {}
        access_r2 = {}
        for fname, fv in (("local", log_l), ("tourist", log_t),
                          ("contrast", contrast)):
            y = np.where(okA, fv, np.nan)
            resid, r2 = common.residualize(y, A)
            fields[fname] = resid
            access_r2[fname] = r2
        print(f"[locals_tourists] {mode}: access R2 "
              + " ".join(f"{k}={v:.3f}" for k, v in access_r2.items()))

        # (a) per-axis associations vs the residualized fields
        assoc = axis_association_table(
            {f"{k}_resid": v for k, v in fields.items()},
            axes_lattice, axis_names, nx, ny, rng, n_shifts=args.n_shifts)
        assoc.insert(0, "mode", mode)
        tables[f"axis_assoc_{mode}"] = assoc

        # (b) the registered decodability question, on the residualized contrast
        dec = decodability(fields["contrast"], axes_lattice, axis_names,
                           nx, ny, args.cell_m, rng, n_shifts=args.n_shifts,
                           seed=args.seed)
        # beyond-geography complement (spline baseline, common.py)
        okc = np.isfinite(fields["contrast"]) & np.isfinite(axes_lattice).all(axis=1)
        idxc = np.flatnonzero(okc)
        centers = np.column_stack([
            (origin[0] + idxc // ny + 0.5) * args.cell_m,
            (origin[1] + idxc % ny + 0.5) * args.cell_m])
        bg = common.beyond_geography(fields["contrast"][okc], centers,
                                     axes_lattice[okc], block_m=BLOCK_M,
                                     seed=args.seed)
        results[mode] = {
            "label_counts": {k: int((mode_class(photos_ch['label'].to_numpy(), mode)
                                     == k).sum()) for k in (LABEL_LOCAL, LABEL_TOURIST)},
            "access_r2": access_r2, "decodability": dec, "beyond_geography": bg,
            "n_contrast_cells": int(np.isfinite(contrast).sum())}
        npz_payload[mode] = {
            "local_users": local_u, "tourist_users": tourist_u,
            "contrast": contrast, "contrast_z": z,
            "resid_local": fields["local"], "resid_tourist": fields["tourist"],
            "resid_contrast": fields["contrast"],
            "nx": nx, "ny": ny, "origin": np.array(origin),
            "cell_m": args.cell_m}

        # (c) city windows
        city_rows = []
        for cname, c in CITIES.items():
            cf = city_fields(photos_ch, mode, c["e"], c["n"],
                             radius_m=args.city_radius_m, cell_m=args.city_cell_m)
            if cf is None:
                city_rows.append({"mode": mode, "city": cname, "status": "too_thin",
                                  "fischer_map": c["fischer_map"]})
                continue
            npz_payload[f"city_{cname}_{mode}"] = {
                **{k: cf[k] for k in ("local_users", "tourist_users",
                                      "contrast", "contrast_z")},
                "nx": cf["nx"], "ny": cf["ny"],
                "origin": np.array(cf["origin_cell"]), "cell_m": cf["cell_m"]}
            city_rows.append({"mode": mode, "city": cname, "status": "ok",
                              "fischer_map": c["fischer_map"],
                              "n_users": cf["n_users"], "n_photos": cf["n_photos"]})
        tables.setdefault("cities", []).extend(city_rows)
    tables["cities"] = pd.DataFrame(tables["cities"])
    tables["user_regions"] = user_regions

    out_dir = common.grounding_dir(variant)
    meta = {"variant": variant, "study": "locals_tourists (Fischer reanalysis)",
            "fischer_rule": {"span_local_days": args.span_local_days,
                             "region_cell_m": args.region_cell_m,
                             "provenance": "flickr set 72157624209158632; the only "
                                           "Swiss map is Locals and Tourists #66 "
                                           "(GTWA #58): Zurich"},
            "primary_mode": "relaxed", "modes": list(MODES),
            "cell_m": args.cell_m, "alpha0": args.alpha0,
            "n_shifts": args.n_shifts, "p_floor": 1.0 / (1.0 + args.n_shifts),
            "min_rows_per_cell": args.min_rows_per_cell,
            "min_contrast_users": args.min_contrast_users,
            "sample": int(len(ridx)), "seed": args.seed,
            "n_support_cells": int(support.sum()),
            "yfcc": stats, "photo_label_counts": {k: int(v) for k, v in
                                                  lab_counts.items()},
            "user_home_sidecar": bool(ext), "results": results,
            "confounds": {
                "era": "YFCC is Flickr-era (mass ~2004-2014); era histogram in "
                       "yfcc.era_histogram; attention patterns are of that decade",
                "accessibility": "residualized on geodata cell means + log manifest "
                                 "coverage; access_r2 per field is the measured share",
                "urban_dominance": "city windows reported separately; country "
                                   "fields keep all support cells",
                "ch_bbox": "strict tourists are domestic-only (fetch is CH-bbox); "
                           "relaxed is the registered primary"}}
    paths = common.write_report("locals_tourists", meta, tables=tables,
                                out_dir=out_dir, variant=variant,
                                md_text=_md_report(meta, tables))
    for name, payload in npz_payload.items():
        npz_p = os.path.join(out_dir, f"locals_tourists_fields_{name}.npz")
        np.savez_compressed(npz_p, **payload)   # each payload carries its lattice meta
        paths[f"npz_{name}"] = npz_p
    if args.write_photos:
        pp = os.path.join(out_dir, "locals_tourists_photos_labeled.parquet")
        photos_ch.to_parquet(pp, index=False)
        paths["photos"] = pp
    print(f"[locals_tourists] wrote {paths['json']}")
    return 0


def _axis_scores(variant: str, n: int):
    """Registered axis scores (inventories loader contract)."""
    try:
        from .inventories import load_axis_scores
    except ImportError:  # pragma: no cover
        from graph_pipeline.grounding.inventories import load_axis_scores  # type: ignore
    return load_axis_scores(variant, n)


def _md_report(meta: dict, tables: dict) -> str:
    lines = [
        "# Locals vs tourists (Fischer reanalysis) — revealed-behavior proxy",
        "",
        f"Variant `{meta['variant']}` · {meta['yfcc']['n_usable']:,} photos · "
        f"{meta['yfcc']['n_users']:,} photographers · "
        f"{meta['n_support_cells']:,} support cells @ {meta['cell_m']:.0f} m.",
        "",
        "Fischer rule (span >= 30 d in a 25 km region = local; short-span + local "
        "elsewhere = tourist; else undetermined). PRIMARY mode = relaxed "
        "(undetermined counted as tourist — CH-bbox fetch, see the design doc); "
        "strict = Fischer-faithful sensitivity.",
        ""]
    for mode in MODES:
        r = meta["results"][mode]
        d = r["decodability"]
        bg = r["beyond_geography"]
        lines += [
            f"## mode = {mode}",
            "",
            f"- classified photos: {r['label_counts']}",
            f"- access share (R²): " + ", ".join(
                f"{k} {v:.3f}" for k, v in r["access_r2"].items()),
            f"- **decodability of tourist-vs-local contrast from the axes: "
            f"heldout R² "
            f"{d['r2_heldout']:.3f}** (torus-null q95 {d['null_r2_q95']:.3f}, "
            f"p_torus {d['p_torus']:.3f}, floor {d['p_floor']:.3f}; "
            f"{d['n_selected']} axes selected)",
            f"- beyond-geography ΔR² {bg['delta_r2']:.3f} "
            f"(geo {bg['r2_geo']:.3f} → full {bg['r2_full']:.3f})",
            ""]
        assoc = tables[f"axis_assoc_{mode}"]
        top = (assoc[assoc["field"] == "contrast_resid"]
               .reindex(assoc[assoc["field"] == "contrast_resid"]["rho"]
                        .abs().sort_values(ascending=False).index).head(8))
        lines.append("| axis | rho (contrast) | p_torus | q_fdr |")
        lines.append("|---|--:|--:|--:|")
        for _, row in top.iterrows():
            lines.append(f"| {row['axis']} | {row['rho']:.3f} "
                         f"| {row['p_torus']:.3f} | {row['q_fdr']:.3f} |")
        lines.append("")
    lines += ["## City windows (Fischer-map counterparts)", "",
              "Zurich is the only Fischer-verified Swiss window; the rest are "
              "labeled extensions.", ""]
    ct = tables["cities"]
    lines.append("| city | mode | status | users | fischer map |")
    lines.append("|---|---|---|--:|---|")
    for _, row in ct.iterrows():
        lines.append(f"| {row['city']} | {row['mode']} | {row['status']} "
                     f"| {row.get('n_users', '')} | {row['fischer_map'] or '—'} |")
    lines += ["", "## Confounds", ""]
    for k, v in meta["confounds"].items():
        lines.append(f"- **{k}**: {v}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 6. Selftest — synthetic photographers, known answers
# ---------------------------------------------------------------------------
def _synth_photos(rng):
    """Planted world: locals live in the west, domestic tourists live in the east
    and burst-visit 3 west hotspots, foreign visitors burst-visit with no home
    anywhere. 100x80 km, LV95-shaped."""
    import pandas as pd
    E0, N0 = 2_600_000.0, 1_150_000.0
    hotspots = [(E0 + 20_000, N0 + 30_000), (E0 + 30_000, N0 + 54_000),
                (E0 + 42_000, N0 + 18_000)]
    rows = []

    def _emit(uid, tdays, e, n_):
        base = np.datetime64("2012-03-01")
        for d, ee, nn in zip(tdays, e, n_):
            rows.append((uid, base + np.timedelta64(int(d), "D"), ee, nn))

    for u in range(150):     # locals (west): 12 photos across 320 days near home
        hx = E0 + rng.uniform(6_000, 44_000)
        hy = N0 + rng.uniform(6_000, 74_000)
        days = np.concatenate([[0, 320], rng.integers(0, 320, 10)])
        _emit(f"local{u}", days, hx + rng.normal(0, 1500, 12),
              hy + rng.normal(0, 1500, 12))
    for u in range(90):      # domestic tourists: home east + 2-day west burst
        hx = E0 + rng.uniform(56_000, 94_000)
        hy = N0 + rng.uniform(6_000, 74_000)
        days = np.concatenate([[0, 320], rng.integers(0, 320, 10)])
        _emit(f"dom{u}", days, hx + rng.normal(0, 1500, 12),
              hy + rng.normal(0, 1500, 12))
        sx, sy = hotspots[u % 3]
        _emit(f"dom{u}", 100 + rng.integers(0, 2, 6),
              sx + rng.normal(0, 350, 6), sy + rng.normal(0, 350, 6))
    for u in range(50):      # foreign visitors: 1-day burst only (Fischer yellow)
        sx, sy = hotspots[u % 3]
        _emit(f"for{u}", np.full(5, int(rng.integers(0, 320))),
              sx + rng.normal(0, 350, 5), sy + rng.normal(0, 350, 5))
    df = pd.DataFrame(rows, columns=["user_id", "t", "e", "n"])
    return df, hotspots, (E0, N0)


def _selftest() -> int:
    print("[selftest] locals_tourists.py")
    import pandas as pd
    rng = np.random.default_rng(0)
    photos, hotspots, (E0, N0) = _synth_photos(rng)

    # --- 1. classification recovers the planted roles -------------------------------
    lab, ureg = classify_photographers(photos)
    west = lab["e"] < E0 + 50_000
    is_local_u = lab["user_id"].str.startswith("local")
    is_dom = lab["user_id"].str.startswith("dom")
    is_for = lab["user_id"].str.startswith("for")
    # locals at home: local
    frac_local_ok = (lab.loc[is_local_u, "label"] == LABEL_LOCAL).mean()
    assert frac_local_ok > 0.95, frac_local_ok
    # domestic tourists: label 'tourist' on their WEST burst photos
    dom_west = lab[is_dom & west]
    assert len(dom_west) > 300
    frac_dom_t = (dom_west["label"] == LABEL_TOURIST).mean()
    assert frac_dom_t > 0.9, frac_dom_t
    # ... and 'local' at home in the east
    dom_home = lab[is_dom & ~west]
    assert (dom_home["label"] == LABEL_LOCAL).mean() > 0.9
    # foreign visitors: Fischer yellow (undetermined)
    assert (lab.loc[is_for, "label"] == LABEL_UNDET).mean() > 0.95
    # sidecar promotes foreigners to strict tourists
    lab2, _ = classify_photographers(
        photos, users_local_elsewhere={f"for{u}" for u in range(50)})
    assert (lab2.loc[lab2["user_id"].str.startswith("for"), "label"]
            == LABEL_TOURIST).all()
    # single-photo user: undetermined (span 0), loud on NaT
    one = pd.DataFrame({"user_id": ["x"], "t": [np.datetime64("2012-01-01")],
                        "e": [E0], "n": [N0]})
    l1, _ = classify_photographers(one)
    assert l1["label"].iloc[0] == LABEL_UNDET
    try:
        classify_photographers(one.assign(t=pd.NaT))
        raise AssertionError("must refuse NaT dates")
    except ValueError:
        pass

    # --- 2. fields + contrast: hotspots tourist-positive, residential negative ------
    cell_m = 2_000.0
    pxy = np.column_stack([lab["e"].to_numpy(), lab["n"].to_numpy()])
    cell_idx, nx, ny, origin = pdens.factorize_cells(pxy, cell_m)
    n_cells = nx * ny
    res = {}
    for mode in MODES:
        cls = mode_class(lab["label"].to_numpy(), mode)
        lu, tu = class_user_fields(lab["user_id"].to_numpy(), cls, cell_idx, n_cells)
        contrast, zc = shrunken_log_ratio(tu, lu)
        res[mode] = (lu, tu, contrast, zc)
    lu, tu, contrast, zc = res["relaxed"]
    hot_cells = []
    for sx, sy in hotspots:
        hix = int(np.floor(sx / cell_m)) - origin[0]
        hiy = int(np.floor(sy / cell_m)) - origin[1]
        hot_cells.append(hix * ny + hiy)
    hot_cells = np.array(hot_cells)
    assert (contrast[hot_cells] > 0).all(), contrast[hot_cells]
    assert (zc[hot_cells] > 1.0).all(), zc[hot_cells]
    resid_cells = np.flatnonzero((lu >= 3) & (tu == 0))
    assert len(resid_cells) > 20
    assert np.nanmedian(contrast[resid_cells]) < 0, np.nanmedian(contrast[resid_cells])
    # strict drops the foreigners: hotspot tourist counts fall but stay positive
    tu_s = res["strict"][1]
    assert (tu_s[hot_cells] < tu[hot_cells]).all() and (tu_s[hot_cells] > 0).all()
    # distinct-user damping: one user's burst counts once
    lu1, tu1 = class_user_fields(np.array(["a"] * 5), np.array(["tourist"] * 5),
                                 np.zeros(5, np.int64), 4)
    assert tu1[0] == 1.0 and lu1.sum() == 0
    # thin-cell shrinkage: same ratio, less evidence -> smaller |z|
    tt = np.array([1.0, 30.0, 0.0]); ll = np.array([0.0, 3.0, 5.0])
    _, zt = shrunken_log_ratio(tt, ll, alpha0=1.0)
    assert abs(zt[0]) < abs(zt[1]), zt
    # empty-class refusal is loud
    try:
        shrunken_log_ratio(np.array([1.0, 2.0, 1.0]), np.zeros(3))
        raise AssertionError("must refuse an empty class")
    except ValueError:
        pass

    # --- 3. accessibility residualization: access pathway removed, attention kept ---
    cov = np.log1p(lu + tu) * 2.0 + rng.normal(0, 0.3, n_cells)   # access ~ activity
    y_acc = (np.log1p(tu) + 0.8 * cov           # tourist field WITH an access share
             + 0.5 * rng.normal(0, 1, n_cells))
    resid_t, r2_acc = common.residualize(y_acc, cov[:, None])
    c_raw = common.spearman(y_acc, cov)
    c_res = common.spearman(resid_t, cov)
    assert c_raw > 0.7, c_raw
    assert abs(c_res) < 0.3 * c_raw, (c_raw, c_res)
    # the planted hotspot attention SURVIVES the residualization
    assert np.nanmin(resid_t[hot_cells]) > np.nanquantile(resid_t, 0.95)

    # --- 4. per-axis torus null: planted axis fires, noise doesn't, smooth widens ---
    resid_c, _ = common.residualize(contrast, cov[:, None])
    zc_lat = np.where(np.isfinite(resid_c),
                      (resid_c - np.nanmean(resid_c)) / np.nanstd(resid_c), np.nan)
    axis_t = np.where(np.isfinite(zc_lat),
                      zc_lat + 0.4 * rng.normal(0, 1, n_cells), np.nan)
    axis_noise = rng.normal(0, 1, n_cells)
    ixg, iyg = np.arange(n_cells) // ny, np.arange(n_cells) % ny
    smooth_a = np.sin(ixg / 6.0) * np.cos(iyg / 5.0)
    smooth_b = np.sin(ixg / 6.0 + 1.3) * np.cos(iyg / 5.0 + 0.7)
    axes_lattice = np.column_stack([axis_t, axis_noise, smooth_a])
    names = ["axis_planted", "axis_noise", "axis_smooth"]
    assoc = axis_association_table({"contrast_resid": resid_c}, axes_lattice,
                                   names, nx, ny, np.random.default_rng(1),
                                   n_shifts=19)
    floor = 1.0 / (1.0 + 19)
    a_t = assoc[assoc["axis"] == "axis_planted"].iloc[0]
    a_n = assoc[assoc["axis"] == "axis_noise"].iloc[0]
    assert a_t["rho"] > 0.5 and a_t["p_torus"] <= floor + 1e-9, dict(a_t)
    assert abs(a_n["rho"]) < 0.2, dict(a_n)
    assert a_t["q_fdr"] < 0.2, dict(a_t)
    # the null WIDENS for smooth-vs-smooth pairs (geography alone doesn't pass):
    r_ss = pdens.spearman_torus(smooth_a, smooth_b, nx, ny,
                                np.random.default_rng(2), n_shifts=19)
    assert r_ss["null_abs_q95"] > 0.4, r_ss
    assert r_ss["p_torus"] > floor, r_ss

    # --- 5. decodability (the registered (b)): recovered with correct sign ----------
    axes_dec = np.column_stack([axis_t, axis_noise, smooth_a, smooth_b])
    dnames = ["axis_planted", "axis_noise", "axis_smooth_a", "axis_smooth_b"]
    dec = decodability(resid_c, axes_dec, dnames, nx, ny, cell_m,
                       np.random.default_rng(3), n_shifts=19, seed=0)
    assert dec["r2_heldout"] > 0.3, dec
    assert dec["p_torus"] <= dec["p_floor"] + 1e-9, dec
    assert dec["coefs"].get("axis_planted", 0.0) > 0.1, dec["coefs"]
    # a pure-noise target is NOT decodable (skill ~<= null)
    dec_null = decodability(np.where(np.isfinite(resid_c),
                                     rng.normal(0, 1, n_cells), np.nan),
                            axes_dec, dnames, nx, ny, cell_m,
                            np.random.default_rng(4), n_shifts=19, seed=0)
    assert not (dec_null["r2_heldout"] > 0.1
                and dec_null["p_torus"] <= dec_null["p_floor"] + 1e-9), dec_null

    # --- 6. city zoom: Fischer-map counterpart around a hotspot ---------------------
    cf = city_fields(lab, "relaxed", hotspots[0][0], hotspots[0][1],
                     radius_m=6_000.0, cell_m=500.0)
    assert cf is not None and cf["n_users"] >= 30
    cgrid = cf["contrast"]
    ci, cj = cgrid.shape[0] // 2, cgrid.shape[1] // 2
    center_patch = cgrid[ci - 2:ci + 3, cj - 2:cj + 3]
    assert np.nanmax(center_patch) > 0, np.nanmax(center_patch)
    assert cf["tourist_users"].sum() > cf["local_users"][ci - 2:ci + 3,
                                                         cj - 2:cj + 3].sum()
    # too-thin window returns None (no fabrication)
    assert city_fields(lab, "relaxed", E0 - 200_000, N0 - 200_000) is None

    print(f"[selftest] locals_tourists.py OK "
          f"(locals {frac_local_ok:.2f}, dom-tourists {frac_dom_t:.2f} recovered; "
          f"hotspot z {zc[hot_cells].min():.1f}..{zc[hot_cells].max():.1f}; "
          f"planted-axis rho {a_t['rho']:.2f} p {a_t['p_torus']:.3f}; "
          f"decodability R2 {dec['r2_heldout']:.2f} p {dec['p_torus']:.3f}; "
          f"smooth-null q95 {r_ss['null_abs_q95']:.2f})")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--variant", default="7b")
    ap.add_argument("--data-dir", default=pdens.DEFAULT_DATA_DIR)
    ap.add_argument("--user-home-parquet", default=None,
                    help="optional external home-evidence sidecar "
                         "(user_id, is_local_elsewhere)")
    ap.add_argument("--span-local-days", type=float, default=SPAN_LOCAL_DAYS)
    ap.add_argument("--region-cell-m", type=float, default=REGION_CELL_M)
    ap.add_argument("--cell-m", type=float, default=FIELD_CELL_M)
    ap.add_argument("--city-cell-m", type=float, default=CITY_CELL_M)
    ap.add_argument("--city-radius-m", type=float, default=CITY_RADIUS_M)
    ap.add_argument("--alpha0", type=float, default=ALPHA0)
    ap.add_argument("--n-shifts", type=int, default=N_TORUS_SHIFTS)
    ap.add_argument("--min-accuracy", type=int, default=pdens.MIN_ACCURACY)
    ap.add_argument("--min-rows-per-cell", type=int, default=MIN_ROWS_PER_CELL)
    ap.add_argument("--min-contrast-users", type=int, default=MIN_CONTRAST_USERS)
    ap.add_argument("--year-min", type=int, default=YEAR_MIN)
    ap.add_argument("--year-max", type=int, default=YEAR_MAX)
    ap.add_argument("--sample", type=int, default=1_000_000,
                    help="manifest rows sampled for axis/access cell means")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--write-photos", action="store_true",
                    help="persist the labeled photo table (larger output)")
    args = ap.parse_args(argv)
    if args.selftest:
        return _selftest()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
