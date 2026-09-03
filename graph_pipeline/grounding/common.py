#!/usr/bin/env python
"""grounding.common — shared machinery for ALL grounding (perception-proxy) probes.

THE CONSTRUCT (package docstring): grounding probes test whether the embedding space
measures human landscape perception/attention via interim proxies. Every proxy tier
(LABES survey perception, BLN/ISOS designation, photo/route density, ScenicOrNot /
PlacePulse transfer) reduces to the same skeleton, owned here:

  1. `density_field` / `field_cells`     — LV95 grid-cell density fields (points ->
     cell counts -> optional mass-preserving Gaussian smooth). Revealed-behavior
     proxies (photo/route density) are density fields; embedding fields are compared
     on the same lattice.
  2. `residualize` / `accessibility_covariates` — the STANDARD confound control:
     regress a field on accessibility (distance-to-road, road/building density —
     building density is the population proxy carried by the geodata sidecar) and
     analyze the residual field. A proxy that only tracks where people can go is
     accessibility, not perception.
  3. `cell_mosaic_perm_values`           — the cell-mosaic spatial null, mirroring
     `s20_stl_concordance` (pre-registered `cell_mosaic_permutation` pattern): proxy
     and embedding fields are BOTH spatially autocorrelated, so i.i.d. shuffles
     wildly overstate significance. The null coarsens the proxy to cells of a fixed
     granularity and permutes cell values across populated cells — placement is
     destroyed, granularity is preserved. NEVER use an i.i.d. row shuffle as the
     verdict-carrying null.
  4. Concordance metrics — vectorized Spearman on cells/units + the
     beyond-geography test (`beyond_geography`): field ~ f(lon,lat) tensor-spline
     baseline vs baseline + embedding terms, scored on held-out SPATIAL BLOCKS
     (the interrogation.cav / bidirectional-model buffered-split rationale — never
     a random row split). Delta-R^2 is the "the embedding carries proxy signal
     beyond raw geography" statistic.
  5. `write_report` / `grounding_dir`    — standard report writer to
     <anchor_dir>/grounding/ (json + parquet tables + md), atomic writes,
     v2 write-guarded.

Conventions: EPSG:2056 LV95 everywhere; CPU-only (BLAS threads capped at import);
fail loudly; reporting is characterization, never pass/fail gates.
Selftest (fabricated data, touches nothing):  python -m grounding.common --selftest
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "6")

import json
from dataclasses import dataclass

import numpy as np

_REPO = os.environ.get("LS_REPO", "/home/jubooz/landscape_signatures")

# ---------------------------------------------------------------------------
# 0. Grid / grouping primitives (the s20 cell conventions)
# ---------------------------------------------------------------------------


def cell_index(xy: np.ndarray, cell_m: float):
    """Factorized cell id per row over a square LV95 lattice.

    Returns (cellidx int64 (n,), n_cells). Mirrors s20.cell_index (key packing +
    np.unique factorization) so grounding nulls share the pipeline convention."""
    cx = np.floor(xy[:, 0] / cell_m).astype(np.int64)
    cy = np.floor(xy[:, 1] / cell_m).astype(np.int64)
    key = cx * 1_000_003 + cy
    uniq, inv = np.unique(key, return_inverse=True)
    return inv.astype(np.int64), len(uniq)


def group_sums(idx: np.ndarray, k: int, X: np.ndarray) -> np.ndarray:
    """Row-group sums: (k, X.shape[1]) float64 via one sparse matmul (s20 pattern)."""
    from scipy import sparse
    m = X.shape[0]
    M = sparse.csr_matrix((np.ones(m, np.float64), (idx, np.arange(m))), shape=(k, m))
    return np.asarray(M @ np.asarray(X, np.float64))


def group_means(idx: np.ndarray, k: int, X: np.ndarray):
    """(means (k, d) with NaN for empty groups, counts (k,))."""
    X2 = np.atleast_2d(np.asarray(X, np.float64).T).T  # (m, d)
    cnt = np.bincount(idx, minlength=k).astype(np.float64)
    s = group_sums(idx, k, X2)
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = s / cnt[:, None]
    mu[cnt == 0] = np.nan
    return (mu[:, 0] if np.ndim(X) == 1 else mu), cnt


# ---------------------------------------------------------------------------
# 1. Density fields
# ---------------------------------------------------------------------------
@dataclass
class DensityField:
    """A gridded LV95 density field. counts[ix, iy] covers
    [x0 + ix*cell_m, x0 + (ix+1)*cell_m) x [y0 + iy*cell_m, ...)."""
    counts: np.ndarray          # (nx, ny) float64
    x0: float                   # lattice origin (multiple of cell_m)
    y0: float
    cell_m: float
    n_points: int

    def cell_centers(self):
        """(nx,) x-centers, (ny,) y-centers."""
        nx, ny = self.counts.shape
        return (self.x0 + (np.arange(nx) + 0.5) * self.cell_m,
                self.y0 + (np.arange(ny) + 0.5) * self.cell_m)


def density_field(xy: np.ndarray, cell_m: float,
                  smooth_sigma_cells: float = 0.0,
                  weights: np.ndarray | None = None) -> DensityField:
    """Points -> per-cell counts (or weight sums) -> optional Gaussian smooth.

    The smooth is mass-preserving up to boundary truncation (mode='constant'):
    total counts are conserved in the interior; a padded lattice (2 cells) keeps
    edge loss negligible. Raw counts are what revealed-behavior proxies model;
    the smooth exists for visualization/edge-noise damping only — analyze cells
    at the native granularity whenever possible."""
    xy = np.asarray(xy, np.float64)
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError(f"xy must be (n, 2); got {xy.shape}")
    if not np.isfinite(xy).all():
        raise ValueError("xy contains non-finite coordinates — clean before gridding")
    pad = 2
    ix = np.floor(xy[:, 0] / cell_m).astype(np.int64)
    iy = np.floor(xy[:, 1] / cell_m).astype(np.int64)
    x0 = (ix.min() - pad) * cell_m
    y0 = (iy.min() - pad) * cell_m
    ix = ix - ix.min() + pad
    iy = iy - iy.min() + pad
    nx = int(ix.max()) + 1 + pad
    ny = int(iy.max()) + 1 + pad
    w = np.ones(len(xy), np.float64) if weights is None else np.asarray(weights, np.float64)
    counts = np.bincount(ix * ny + iy, weights=w, minlength=nx * ny).reshape(nx, ny)
    if smooth_sigma_cells and smooth_sigma_cells > 0:
        from scipy.ndimage import gaussian_filter
        counts = gaussian_filter(counts, sigma=float(smooth_sigma_cells), mode="constant")
    return DensityField(counts=counts, x0=float(x0), y0=float(y0),
                        cell_m=float(cell_m), n_points=int(len(xy)))


def field_cells(field: DensityField, min_value: float = 0.5):
    """Populated cells of a field -> (centers (m, 2), values (m,)).

    min_value=0.5 keeps every cell holding >=1 raw count while dropping the
    smoothing halo; pass 0 + a tiny eps yourself to keep smoothed tails."""
    sel = field.counts > min_value
    ixs, iys = np.nonzero(sel)
    xs, ys = field.cell_centers()
    centers = np.column_stack([xs[ixs], ys[iys]])
    return centers, field.counts[sel].astype(np.float64)


def log_density(values: np.ndarray) -> np.ndarray:
    """log1p — the standard variance-stabilizing transform for count fields."""
    return np.log1p(np.asarray(values, np.float64))


# ---------------------------------------------------------------------------
# 2. Accessibility residualization (the standard confound control)
# ---------------------------------------------------------------------------
# The registered covariate set, all from the geodata sidecar (positional, F8/
# attestation-gated via interrogation.io / labes-perception loaders). Building
# density is the population/settlement-intensity proxy the sidecar carries
# (there is no direct population column). Distances are log1p'd (heavy-tailed).
ACCESSIBILITY_GEODATA_COLS = ("nearest_road_distance_m", "road_density_250m",
                              "building_density_250m")
_ACCESS_LOG1P = ("nearest_road_distance_m", "road_density_250m",
                 "building_density_250m")


def accessibility_covariates(geo_df, extra: np.ndarray | None = None) -> np.ndarray:
    """(n, k) float64 covariate matrix from a geodata-columns DataFrame.

    log1p on the registered heavy-tailed columns; NaN rows are kept as NaN
    (callers/`residualize` handle the finite mask). `extra` columns (e.g. a
    log frame-count coverage term at unit level) are appended unchanged."""
    cols = []
    for c in ACCESSIBILITY_GEODATA_COLS:
        if c not in geo_df.columns:
            raise KeyError(f"accessibility covariate column {c!r} missing from frame "
                           f"(have {list(geo_df.columns)}) — pass the geodata sidecar "
                           f"columns {ACCESSIBILITY_GEODATA_COLS}")
        v = geo_df[c].to_numpy(np.float64)
        cols.append(np.log1p(np.clip(v, 0, None)) if c in _ACCESS_LOG1P else v)
    C = np.column_stack(cols)
    if extra is not None:
        C = np.column_stack([C, np.atleast_2d(np.asarray(extra, np.float64).T).T])
    return C


def _zscore(C: np.ndarray):
    mu = np.nanmean(C, axis=0)
    sd = np.nanstd(C, axis=0)
    sd[~np.isfinite(sd) | (sd == 0)] = 1.0
    Z = (C - mu) / sd
    return np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)


def residualize(y: np.ndarray, covariates: np.ndarray, alpha: float = 1.0):
    """Regress a field on covariates (ridge, z-scored) and return the residual field.

    Returns (resid (n,) with NaN where y was non-finite, r2_in_sample). The r2 is
    the accessibility model's own explanatory share — report it: 'X% of this
    proxy field is accessibility' is itself a finding (characterize, don't gate)."""
    from sklearn.linear_model import Ridge
    y = np.asarray(y, np.float64)
    C = np.atleast_2d(np.asarray(covariates, np.float64).T).T
    if len(C) != len(y):
        raise ValueError(f"covariates rows {len(C)} != y rows {len(y)}")
    ok = np.isfinite(y) & np.isfinite(C).all(axis=1)
    if ok.sum() < C.shape[1] + 2:
        raise ValueError(f"too few finite rows ({int(ok.sum())}) to residualize "
                         f"on {C.shape[1]} covariates")
    Z = _zscore(C[ok])
    m = Ridge(alpha=alpha).fit(Z, y[ok])
    resid = np.full(len(y), np.nan)
    resid[ok] = y[ok] - m.predict(Z)
    return resid, float(m.score(Z, y[ok]))


# ---------------------------------------------------------------------------
# 3. Cell-mosaic spatial null (mirror of s20's cell_mosaic_permutation)
# ---------------------------------------------------------------------------
def cell_mosaic_perm_values(values: np.ndarray, xy: np.ndarray, cell_m: float,
                            rng: np.random.Generator, n_perm: int):
    """Continuous-field cell-mosaic null draws.

    Coarsen `values` to `cell_m` cells (per-cell mean over finite rows), then for
    each draw permute the populated cells' values and read each row's donor-cell
    value back. Placement is destroyed; the mosaic granularity (and the value
    marginal at cell level) is preserved — the s20 pre-registered null, continuous
    edition. Returns (nulls (n_perm, n), cellmean (n,)) where `cellmean` is the
    identity-permutation counterpart (report observed stats against it for an
    apples-to-apples granularity delta, exactly as s20 reports `*_cellmode`)."""
    values = np.asarray(values, np.float64)
    cellidx, n_cells = cell_index(np.asarray(xy, np.float64), cell_m)
    ok = np.isfinite(values)
    cnt = np.bincount(cellidx[ok], minlength=n_cells).astype(np.float64)
    s = np.bincount(cellidx[ok], weights=values[ok], minlength=n_cells)
    pop = np.nonzero(cnt > 0)[0]
    if len(pop) < 3:
        raise ValueError(f"cell-mosaic null degenerate: only {len(pop)} populated "
                         f"{cell_m:.0f} m cells — coarsen less or check inputs")
    cellval = np.full(n_cells, np.nan)
    cellval[pop] = s[pop] / cnt[pop]
    nulls = np.empty((n_perm, len(values)))
    for b in range(n_perm):
        perm = np.full(n_cells, np.nan)
        perm[pop] = cellval[pop[rng.permutation(len(pop))]]
        nulls[b] = perm[cellidx]
    return nulls, cellval[cellidx]


# ---------------------------------------------------------------------------
# 4. Concordance metrics
# ---------------------------------------------------------------------------
def rank_matrix(M: np.ndarray) -> np.ndarray:
    """Column-wise average ranks (NaN kept NaN) — Spearman via Pearson-on-ranks."""
    from scipy.stats import rankdata
    M = np.atleast_2d(np.asarray(M, np.float64).T).T
    out = np.full(M.shape, np.nan)
    for j in range(M.shape[1]):
        ok = np.isfinite(M[:, j])
        out[ok, j] = rankdata(M[ok, j])
    return out


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """NaN-safe Spearman rho between two vectors (pairwise-complete rows)."""
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    from scipy.stats import spearmanr
    return float(spearmanr(a[ok], b[ok]).statistic)


def spearman_vs_matrix(y: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Spearman rho of one target against every column of A (vectorized).

    Rows where y is NaN are dropped globally; per-column NaNs in A are handled
    pairwise. Used to score one proxy indicator against all axes (and against
    all mosaic-null draws — pass the null matrix transposed as A)."""
    y = np.asarray(y, np.float64)
    A = np.atleast_2d(np.asarray(A, np.float64).T).T
    ok = np.isfinite(y)
    ry = rank_matrix(y[ok, None])[:, 0]
    RA = rank_matrix(A[ok])
    out = np.full(A.shape[1], np.nan)
    ry_c = ry - ry.mean()
    for j in range(RA.shape[1]):
        col = RA[:, j]
        m = np.isfinite(col)
        if m.sum() < 3:
            continue
        a = col[m] - col[m].mean()
        b = ry[m] - ry[m].mean() if not m.all() else ry_c
        den = np.sqrt((a @ a) * (b @ b))
        out[j] = float(a @ b / den) if den > 0 else np.nan
    return out


def empirical_p_two_sided(null: np.ndarray, obs: float) -> float:
    """(1 + #{|null| >= |obs|}) / (1 + n). The floor is 1/(1+n) — report the floor
    next to any p at it (cav.py convention: floors, not fixed alphas)."""
    null = np.asarray(null, np.float64)
    null = null[np.isfinite(null)]
    if not np.isfinite(obs) or len(null) == 0:
        return float("nan")
    return float((1 + (np.abs(null) >= abs(obs)).sum()) / (1 + len(null)))


def bh_fdr(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg q-values (NaN-safe; NaNs stay NaN)."""
    p = np.asarray(p, np.float64)
    q = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    ps = p[ok]
    m = len(ps)
    if m == 0:
        return q
    order = np.argsort(ps)
    ranked = ps[order] * m / (np.arange(m) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    qs = np.empty(m)
    qs[order] = np.clip(ranked, 0, 1)
    q[ok] = qs
    return q


# ---------------------------------------------------------------------------
# 5. Beyond-geography: f(lon,lat) spline baseline vs + embedding terms
# ---------------------------------------------------------------------------
def geo_spline_basis(xy: np.ndarray, n_knots: int = 7, degree: int = 3) -> np.ndarray:
    """Tensor-product B-spline basis over LV95 coords — the f(lon,lat) baseline.

    Knot placement is quantile-based on the full xy (unsupervised; shared across
    folds — standard and leak-benign since it never sees the target)."""
    from sklearn.preprocessing import SplineTransformer
    xy = np.asarray(xy, np.float64)
    bx = SplineTransformer(n_knots=n_knots, degree=degree, knots="quantile",
                           include_bias=True).fit_transform(xy[:, :1])
    by = SplineTransformer(n_knots=n_knots, degree=degree, knots="quantile",
                           include_bias=True).fit_transform(xy[:, 1:2])
    return np.einsum("ni,nj->nij", bx, by).reshape(len(xy), -1)


def block_ids(xy: np.ndarray, block_m: float = 25_000.0) -> np.ndarray:
    """Integer spatial-block id per row (the interrogation.io packing)."""
    xy = np.asarray(xy, np.float64)
    return ((xy[:, 0] // block_m).astype(np.int64) << 20) + \
        (xy[:, 1] // block_m).astype(np.int64)


def block_folds(blocks: np.ndarray, n_folds: int = 5, seed: int = 0):
    """K-fold assignment by UNIQUE spatial block (never rows) -> list of
    (train_mask, test_mask). The cav/bidir leak-free split, K-fold edition."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(blocks)
    if len(uniq) < n_folds:
        raise ValueError(f"only {len(uniq)} unique spatial blocks for "
                         f"{n_folds} folds — enlarge block_m or reduce folds")
    fold_of = rng.permutation(len(uniq)) % n_folds
    lookup = dict(zip(uniq.tolist(), fold_of.tolist()))
    row_fold = np.array([lookup[b] for b in blocks.tolist()], np.int64)
    return [(row_fold != f, row_fold == f) for f in range(n_folds)]


def beyond_geography(y: np.ndarray, xy: np.ndarray, X: np.ndarray,
                     block_m: float = 25_000.0, n_folds: int = 5,
                     alpha: float | None = None, seed: int = 0, n_knots: int = 7,
                     geo_basis: np.ndarray | None = None) -> dict:
    """Variance-explained-beyond-geography, spatial-block cross-validated.

    Baseline: ridge on the f(lon,lat) tensor-spline basis. Full: ridge on
    [basis, z-scored X]. Both scored out-of-fold on held spatial blocks; pooled
    R^2 = 1 - SSE/SST (SST vs the pooled held-row mean). Returns
    {r2_geo, r2_full, delta_r2, n, n_folds, per-fold lists}. delta_r2 > 0 =>
    the embedding terms carry proxy signal beyond raw geographic position.
    Pass a precomputed `geo_basis` (full-length, same rows as y) to amortize the
    spline across many targets/null draws.

    Regularization: per-fold RidgeCV (LOO-GCV over a wide alpha grid) for BOTH
    models, both feature blocks z-scored — a fixed alpha over-shrinks the sparse
    spline basis and hands its variance to the embedding block, inflating
    delta_r2 (the baseline must get geography's best shot). Pass a scalar
    `alpha` to force a fixed ridge (diagnostics only)."""
    from sklearn.linear_model import Ridge, RidgeCV
    y = np.asarray(y, np.float64)
    xy = np.asarray(xy, np.float64)
    X = np.atleast_2d(np.asarray(X, np.float64).T).T
    ok = np.isfinite(y) & np.isfinite(xy).all(axis=1) & np.isfinite(X).all(axis=1)
    G = (geo_spline_basis(xy, n_knots=n_knots) if geo_basis is None
         else np.asarray(geo_basis, np.float64))
    if len(G) != len(y):
        raise ValueError(f"geo_basis rows {len(G)} != y rows {len(y)}")
    yv, Gv, Xv = y[ok], _zscore(G[ok]), _zscore(X[ok])
    blocks = block_ids(xy[ok], block_m)
    folds = block_folds(blocks, n_folds=n_folds, seed=seed)
    full_feats = np.column_stack([Gv, Xv])
    pred_geo = np.full(len(yv), np.nan)
    pred_full = np.full(len(yv), np.nan)
    fold_rows = []

    def _fit(A, b):
        if alpha is not None:
            return Ridge(alpha=alpha).fit(A, b)
        return RidgeCV(alphas=np.logspace(-4, 4, 9)).fit(A, b)

    for f, (tr, te) in enumerate(folds):
        if te.sum() < 3 or tr.sum() < 10:
            continue
        mg = _fit(Gv[tr], yv[tr])
        mf = _fit(full_feats[tr], yv[tr])
        pred_geo[te] = mg.predict(Gv[te])
        pred_full[te] = mf.predict(full_feats[te])
        fold_rows.append({"fold": f, "n_test": int(te.sum())})
    held = np.isfinite(pred_geo)
    if held.sum() < 10:
        raise ValueError("beyond_geography: <10 scored held-out rows — check folds")
    sst = float(((yv[held] - yv[held].mean()) ** 2).sum())
    r2_geo = 1.0 - float(((yv[held] - pred_geo[held]) ** 2).sum()) / sst
    r2_full = 1.0 - float(((yv[held] - pred_full[held]) ** 2).sum()) / sst
    return {"r2_geo": r2_geo, "r2_full": r2_full, "delta_r2": r2_full - r2_geo,
            "n": int(ok.sum()), "n_scored": int(held.sum()),
            "n_folds": len(fold_rows), "block_m": float(block_m),
            "n_geo_features": int(Gv.shape[1]), "n_emb_features": int(Xv.shape[1])}


# ---------------------------------------------------------------------------
# 6. Report writer (-> <anchor_dir>/grounding/)
# ---------------------------------------------------------------------------
def _anchor_variant(variant: str) -> str:
    """Anchor backbone of the variant's generation (interp_common convention)."""
    return "7b_v2" if variant.endswith("_v2") else "7b"


def iio():
    """interrogation.io — the gated loader layer every grounding probe reuses.

    Package-relative when graph_pipeline is importable as a package; otherwise
    via the graph_pipeline dir on sys.path (the pipeline's script convention)."""
    try:
        from ..interrogation import io as _io  # type: ignore
        return _io
    except ImportError:
        import sys
        gp = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if gp not in sys.path:
            sys.path.insert(0, gp)
        from interrogation import io as _io  # type: ignore
        return _io


def grounding_dir(variant: str = "7b", make: bool = True) -> str:
    """<anchor_dir>/grounding — where every grounding probe reports.

    Routed through interrogation.io.out_dir (config-aware when LANDSCAPE_VARIANT
    matches, incl. the v2 milestone suffix; documented-layout fallback otherwise).
    v2 write-guard: an *_v2 variant must land in an outputs_v2_* dir — writing a
    v2 report into a registered v1 dir is the corruption class interp_common
    exists to stop (v1 artifacts are read-only under v2 runs)."""
    d = os.path.join(iio().out_dir(_anchor_variant(variant)), "grounding")
    if variant.endswith("_v2") and (os.sep + "outputs_v2_") not in os.path.realpath(d) + os.sep:
        raise RuntimeError(
            f"grounding_dir for {variant!r} resolved to {d} — not an outputs_v2_* "
            f"dir; refusing (v1 output dirs are read-only under *_v2 runs)")
    if make:
        os.makedirs(d, exist_ok=True)
    return d


def write_report(name: str, summary: dict, tables: dict | None = None,
                 out_dir: str | None = None, variant: str = "7b",
                 md_text: str | None = None) -> dict:
    """Standard grounding report: <out>/<name>.json (+ <name>__<table>.parquet per
    table, + <name>.md when md_text given). Atomic (.tmp + rename). Returns the
    written paths. `summary` must be json-serializable (numpy scalars handled)."""
    out_dir = out_dir or grounding_dir(variant)
    os.makedirs(out_dir, exist_ok=True)
    paths = {}

    def _clean(o):
        if isinstance(o, dict):
            return {str(k): _clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [_clean(v) for v in o]
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return _clean(o.tolist())
        if isinstance(o, (np.bool_,)):
            return bool(o)
        return o

    jp = os.path.join(out_dir, f"{name}.json")
    with open(jp + ".tmp", "w") as f:
        json.dump(_clean(summary), f, indent=2, allow_nan=True)
    os.rename(jp + ".tmp", jp)
    paths["json"] = jp
    for tname, df in (tables or {}).items():
        tp = os.path.join(out_dir, f"{name}__{tname}.parquet")
        df.to_parquet(tp + ".tmp", index=False)
        os.rename(tp + ".tmp", tp)
        paths[tname] = tp
    if md_text is not None:
        mp = os.path.join(out_dir, f"{name}.md")
        with open(mp + ".tmp", "w") as f:
            f.write(md_text)
        os.rename(mp + ".tmp", mp)
        paths["md"] = mp
    return paths


# ---------------------------------------------------------------------------
# Selftest (fabricated data; touches nothing outside a temp dir)
# ---------------------------------------------------------------------------
def _selftest() -> int:
    print("[selftest] grounding/common.py")
    rng = np.random.default_rng(0)

    # --- density field: mass conserved, smoothing mass-preserving in interior ----
    n = 20_000
    xy = np.column_stack([rng.uniform(2_500_000, 2_560_000, n),
                          rng.uniform(1_100_000, 1_160_000, n)])
    f = density_field(xy, cell_m=1_000.0)
    assert f.counts.sum() == n, f.counts.sum()
    fs = density_field(xy, cell_m=1_000.0, smooth_sigma_cells=1.0)
    assert abs(fs.counts.sum() - n) / n < 0.01, fs.counts.sum()   # pad keeps edge loss tiny
    centers, vals = field_cells(f)
    assert vals.sum() == n and centers.shape[1] == 2
    # weighted field
    fw = density_field(xy[:100], cell_m=1_000.0, weights=np.full(100, 2.0))
    assert fw.counts.sum() == 200.0

    # --- residualization: planted covariate effect removed ----------------------
    C = np.column_stack([rng.standard_normal(n), rng.standard_normal(n)])
    y = 3.0 * C[:, 0] + 0.4 * rng.standard_normal(n)
    resid, r2 = residualize(y, C)
    assert r2 > 0.9, r2
    assert abs(np.corrcoef(resid, C[:, 0])[0, 1]) < 0.02
    # accessibility covariate assembly (frame contract)
    import pandas as pd
    gdf = pd.DataFrame({"nearest_road_distance_m": np.abs(rng.standard_normal(50)) * 100,
                        "road_density_250m": np.abs(rng.standard_normal(50)),
                        "building_density_250m": np.abs(rng.standard_normal(50))})
    A = accessibility_covariates(gdf, extra=np.log1p(np.arange(50.0)))
    assert A.shape == (50, 4)

    # --- cell-mosaic null: kills pairing, preserves cell-level marginal ---------
    # smooth spatial field + an aligned partner field
    fld = np.sin(xy[:, 0] / 8_000.0) + np.cos(xy[:, 1] / 6_000.0)
    partner = fld + 0.3 * rng.standard_normal(n)
    nulls, cellmean = cell_mosaic_perm_values(fld, xy, cell_m=5_000.0,
                                              rng=np.random.default_rng(1), n_perm=30)
    obs = spearman(fld, partner)
    null_rhos = np.array([spearman(nl, partner) for nl in nulls])
    assert obs > 0.8, obs
    assert np.abs(null_rhos).max() < 0.4, null_rhos
    p = empirical_p_two_sided(null_rhos, obs)
    assert p == 1.0 / 31.0, p                     # at the floor
    assert abs(np.nanmean(nulls[0]) - np.nanmean(cellmean)) < 0.05  # marginal kept
    assert spearman(cellmean, fld) > 0.9          # identity counterpart tracks obs

    # --- spearman_vs_matrix consistency + BH known answer ------------------------
    A2 = np.column_stack([partner, rng.standard_normal(n), fld])
    rhos = spearman_vs_matrix(fld, A2)
    assert abs(rhos[0] - obs) < 1e-9 and rhos[2] > 0.999 and abs(rhos[1]) < 0.05
    q = bh_fdr(np.array([0.01, 0.02, 0.03, 0.04, np.nan]))
    assert np.allclose(q[:4], [0.04, 0.04, 0.04, 0.04]) and np.isnan(q[4])

    # --- beyond-geography: planted embedding signal found; pure-geo target ~0 ---
    m = 2_500                                             # unit-level scale
    uxy = np.column_stack([rng.uniform(2_500_000, 2_600_000, m),
                           rng.uniform(1_100_000, 1_200_000, m)])
    X = rng.standard_normal((m, 8))
    geo_part = np.sin(uxy[:, 0] / 15_000.0) * np.cos(uxy[:, 1] / 12_000.0)
    y_vis = 1.5 * X[:, 0] + 0.5 * geo_part + 0.3 * rng.standard_normal(m)
    y_geo = geo_part + 0.1 * rng.standard_normal(m)
    G = geo_spline_basis(uxy)
    r_vis = beyond_geography(y_vis, uxy, X, block_m=10_000.0, seed=0, geo_basis=G)
    r_geo = beyond_geography(y_geo, uxy, X, block_m=10_000.0, seed=0, geo_basis=G)
    assert r_vis["delta_r2"] > 0.4, r_vis
    assert r_geo["r2_geo"] > 0.7, r_geo
    assert abs(r_geo["delta_r2"]) < 0.05, r_geo
    # folds never split a block
    blocks = block_ids(uxy, 10_000.0)
    for tr, te in block_folds(blocks, 5, 0):
        assert not np.intersect1d(np.unique(blocks[tr]), np.unique(blocks[te])).size

    # --- report writer roundtrip -------------------------------------------------
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        paths = write_report(
            "selftest_report",
            {"a": np.float64(1.5), "b": [np.int64(2)], "c": {"d": np.bool_(True)}},
            tables={"t": pd.DataFrame({"x": [1, 2]})}, out_dir=td, md_text="# hi\n")
        assert os.path.exists(paths["json"]) and os.path.exists(paths["t"])
        loaded = json.load(open(paths["json"]))
        assert loaded == {"a": 1.5, "b": [2], "c": {"d": True}}
        assert open(paths["md"]).read().startswith("# hi")

    print(f"[selftest] grounding/common.py OK "
          f"(mosaic p={p:.3f} at floor; beyond-geo delta_vis={r_vis['delta_r2']:.2f} "
          f"delta_geo={r_geo['delta_r2']:+.3f}; resid r2={r2:.2f})")
    return 0


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true",
                    help="known-answer check on fabricated data; touches nothing")
    args = ap.parse_args(argv)
    if args.selftest:
        return _selftest()
    ap.error("common.py is a library — run with --selftest, or import from a probe")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
