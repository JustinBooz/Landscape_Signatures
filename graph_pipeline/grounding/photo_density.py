#!/usr/bin/env python
"""grounding.photo_density — Flickr/YFCC photo-density revealed-behavior proxy (Tier 2).

PROXY KIND: revealed behavior. Where people voluntarily take and share photographs is
an interim proxy for human landscape attention (the construct: validate that the
embedding space measures human landscape perception/attention; real experiments are
future work). Raw photo density is dominated by ACCESS (roads, settlements, transit),
so the analysis object is the ACCESSIBILITY-RESIDUALIZED density — "excess
photographic attention" — following the standard geotagged-photo visitation
literature. Burst dedup first: one (user × day × cell) = one visit, so a single
tourist's 300 shots of one viewpoint count once.

PIPELINE (run mode): fetched YFCC100M CH metadata -> photos only, accuracy-filtered
-> WGS84→LV95 -> per-cell photographer visits -> log-density -> residualize on
cell-level accessibility covariates (geodata sidecar aggregates) -> concordance
(Spearman) of raw AND residual density vs the registered axis-score fields and the
s15 localizability field, each against a torus-shift spatial null on the cell
lattice (the s20/cav convention — never an i.i.d. shuffle). Raw and residual
correlations are BOTH reported (characterize, don't gate): their difference is the
measured access share.

SHARED PRIMITIVES: density + accessibility residualization belong to Tier 1's
`grounding/common.py`; when present, its `residualize(y, covariates)` (ridge,
z-scored) and `accessibility_covariates(geo_df)` + `ACCESSIBILITY_GEODATA_COLS`
(the registered covariate set) take precedence, and a `photographer_density`
export would too. The local fallbacks implement the same documented contracts so
the tiers can land in either order. The burst dedup (user × day × cell = one
visit) is owned here either way.

DATA-GATED: refuses loudly when the fetched YFCC subset is absent —
  conda run -n baukultur_vpr python scripts/one_off/fetch_grounding_data.py --only yfcc
CPU-only. Known-answer check: python -m graph_pipeline.grounding.photo_density --selftest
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
except ImportError:  # pragma: no cover — direct-script invocation
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))))
    from graph_pipeline.interrogation import io as iio  # type: ignore

# Tier-1 shared primitives (preferred when present; documented fallbacks below)
try:
    from . import common as _common  # type: ignore
except ImportError:  # pragma: no cover
    try:
        from graph_pipeline.grounding import common as _common  # type: ignore
    except ImportError:
        _common = None

_REPO = os.environ.get("LS_REPO", "/home/jubooz/landscape_signatures")
DEFAULT_DATA_DIR = os.environ.get(
    "GROUNDING_DATA_DIR", os.path.join(_REPO, "data", "grounding"))
FETCH_HINT = ("conda run -n baukultur_vpr python "
              "scripts/one_off/fetch_grounding_data.py --only yfcc")

CELL_M = 1000.0
N_TORUS_SHIFTS = 20
MIN_ACCURACY = 12          # YFCC accuracy 1..16; >=12 is ~city-block or better
MIN_MANIFEST_ROWS_PER_CELL = 3
ACCESS_COLS = ["nearest_road_distance_m", "nearest_settlement_distance_m",
               "nearest_station_distance_m", "road_density_250m"]
LOCALIZABILITY_COL = "localizability_corrected_k100"


# ---------------------------------------------------------------------------
# pure primitives (selftest-covered)
# ---------------------------------------------------------------------------
def factorize_cells(xy: np.ndarray, cell_m: float = CELL_M):
    """LV95 points -> rectangular cell lattice. Returns (cell_idx per row, nx, ny,
    origin) where cell_idx = ix*ny+iy on the bbox-anchored grid (torus-shiftable)."""
    ix = np.floor(xy[:, 0] / cell_m).astype(np.int64)
    iy = np.floor(xy[:, 1] / cell_m).astype(np.int64)
    ox, oy = ix.min(), iy.min()
    ix -= ox
    iy -= oy
    nx, ny = int(ix.max()) + 1, int(iy.max()) + 1
    return ix * ny + iy, nx, ny, (int(ox), int(oy))


def dedup_visits(user: np.ndarray, day: np.ndarray, cell_idx: np.ndarray) -> np.ndarray:
    """Burst dedup: boolean mask keeping ONE row per (user, day, cell) — a
    photographer-visit, not a photo. Order-stable (first occurrence kept)."""
    import pandas as pd
    df = pd.DataFrame({"u": user, "d": day, "c": cell_idx})
    return (~df.duplicated()).to_numpy()


def _fallback_photographer_density(user: np.ndarray, day: np.ndarray,
                                   cell_idx: np.ndarray, n_cells: int) -> np.ndarray:
    """Per-cell count of unique (user, day) visits. The Tier-1 common.py contract:
    same signature, same semantics."""
    keep = dedup_visits(user, day, cell_idx)
    return np.bincount(cell_idx[keep], minlength=n_cells).astype(np.float64)


def _fallback_accessibility_residualize(y: np.ndarray, X: np.ndarray):
    """OLS residuals of y on standardized X (+intercept). Returns (resid, r2) —
    the same contract as Tier-1 `common.residualize` (which is ridge alpha=1 on
    z-scored covariates, ≈ OLS at these n). Rows with any non-finite covariate
    get NaN residuals (never silently imputed)."""
    y = np.asarray(y, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    if ok.sum() < X.shape[1] + 2:
        raise RuntimeError(f"too few complete rows to residualize ({int(ok.sum())})")
    Xo = X[ok]
    mu, sd = Xo.mean(0), Xo.std(0)
    sd[sd == 0] = 1.0
    Z = np.column_stack([np.ones(ok.sum()), (Xo - mu) / sd])
    beta, *_ = np.linalg.lstsq(Z, y[ok], rcond=None)
    pred = Z @ beta
    resid = np.full(len(y), np.nan)
    resid[ok] = y[ok] - pred
    ss_tot = ((y[ok] - y[ok].mean()) ** 2).sum()
    r2 = float(1.0 - ((y[ok] - pred) ** 2).sum() / ss_tot) if ss_tot > 0 else 0.0
    return resid, r2


def photographer_density(user, day, cell_idx, n_cells):
    fn = getattr(_common, "photographer_density", None) if _common else None
    return (fn or _fallback_photographer_density)(user, day, cell_idx, n_cells)


def accessibility_residualize(y, X):
    fn = getattr(_common, "residualize", None) if _common else None
    return (fn or _fallback_accessibility_residualize)(y, X)


def cell_mean(values: np.ndarray, cell_idx: np.ndarray, n_cells: int):
    """(mean per cell, count per cell) over finite values; NaN mean for empty cells."""
    ok = np.isfinite(values)
    cnt = np.bincount(cell_idx[ok], minlength=n_cells).astype(np.float64)
    s = np.bincount(cell_idx[ok], weights=values[ok], minlength=n_cells)
    with np.errstate(invalid="ignore"):
        mean = np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)
    return mean, cnt


def spearman_torus(a_cells: np.ndarray, b_cells: np.ndarray, nx: int, ny: int,
                   rng, n_shifts: int = N_TORUS_SHIFTS) -> dict:
    """Spearman rho of two full-lattice cell fields over jointly-populated cells,
    plus a torus-shift null: field `a` is toroidally shifted over the (nx, ny)
    lattice, rho recomputed against the UNSHIFTED `b`. Two-sided empirical p."""
    from scipy.stats import spearmanr
    A = a_cells.reshape(nx, ny)
    ok = np.isfinite(a_cells) & np.isfinite(b_cells)
    if ok.sum() < 30:
        return {"rho": float("nan"), "p_torus": float("nan"), "n_cells": int(ok.sum()),
                "null_abs_q95": float("nan")}
    rho = float(spearmanr(a_cells[ok], b_cells[ok]).statistic)
    null = np.empty(n_shifts)
    for i in range(n_shifts):
        dx, dy = rng.integers(1, max(2, nx)), rng.integers(1, max(2, ny))
        a_s = np.roll(np.roll(A, dx, axis=0), dy, axis=1).ravel()
        ok_s = np.isfinite(a_s) & np.isfinite(b_cells)
        null[i] = (spearmanr(a_s[ok_s], b_cells[ok_s]).statistic
                   if ok_s.sum() >= 30 else np.nan)
    fin = null[np.isfinite(null)]
    p = float((1.0 + (np.abs(fin) >= abs(rho)).sum()) / (1.0 + len(fin)))
    return {"rho": rho, "p_torus": p, "n_cells": int(ok.sum()),
            "null_abs_q95": float(np.quantile(np.abs(fin), 0.95)) if len(fin) else float("nan")}


def wgs84_to_lv95(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    from pyproj import Transformer
    tr = Transformer.from_crs("EPSG:4326", "EPSG:2056", always_xy=True)
    e, n = tr.transform(np.asarray(lon, np.float64), np.asarray(lat, np.float64))
    return np.column_stack([e, n])


def day_key(date_taken, date_uploaded) -> np.ndarray:
    """YYYY-MM-DD visit-day key: date_taken when parseable, else the upload day
    (unix seconds), else 'unknown' (still dedups within user×cell)."""
    import pandas as pd
    taken = pd.to_datetime(pd.Series(date_taken), errors="coerce")
    up = pd.to_datetime(pd.to_numeric(pd.Series(date_uploaded), errors="coerce"),
                        unit="s", errors="coerce")
    d = taken.fillna(up).dt.strftime("%Y-%m-%d")
    return d.fillna("unknown").to_numpy()


# ---------------------------------------------------------------------------
# run mode
# ---------------------------------------------------------------------------
def load_yfcc(data_dir: str):
    import pandas as pd
    p = os.path.join(data_dir, "yfcc", "yfcc100m_ch.parquet")
    if not os.path.exists(p):
        raise FileNotFoundError(
            f"YFCC CH subset not fetched: {p} does not exist. Run:\n  {FETCH_HINT}")
    mp = os.path.join(data_dir, "grounding_manifest.json")
    if os.path.exists(mp):
        with open(mp) as f:
            ent = json.load(f).get("sources", {}).get("yfcc", {})
        if ent.get("status") != "complete":
            raise RuntimeError(
                f"YFCC present but the grounding manifest marks it "
                f"status={ent.get('status')!r} (partial fetch). Re-run:\n  {FETCH_HINT}")
    df = pd.read_parquet(p)
    need = {"user_nsid", "date_taken", "date_uploaded", "longitude", "latitude",
            "accuracy", "marker"}
    missing = need - set(df.columns)
    if missing:
        raise RuntimeError(f"{p} is missing columns {sorted(missing)} — stale fetch "
                           f"schema; re-run:\n  {FETCH_HINT.replace('--only', '--force --only')}")
    return df


def run(args) -> int:
    import pandas as pd
    variant = args.variant
    yf = load_yfcc(args.data_dir)
    n_all = len(yf)
    photos = yf[(yf["marker"].fillna(0).astype(int) == 0)
                & (pd.to_numeric(yf["accuracy"], errors="coerce")
                   >= args.min_accuracy)].reset_index(drop=True)
    if len(photos) < 1000:
        raise RuntimeError(
            f"only {len(photos)} usable YFCC photos after marker/accuracy filters "
            f"(of {n_all}) — subset too thin; check the fetch")
    print(f"[photo_density] {len(photos):,}/{n_all:,} YFCC rows usable "
          f"(photos, accuracy>={args.min_accuracy})")
    pxy = wgs84_to_lv95(photos["longitude"].to_numpy(), photos["latitude"].to_numpy())

    # the shared lattice is anchored on the MANIFEST bbox: photo points outside the
    # corpus footprint are clipped (the concordance is only defined on support)
    n, _ = iio.embeddings_shape(variant)
    rng = np.random.default_rng(args.seed)
    ridx = np.sort(rng.choice(n, size=min(args.sample, n), replace=False))
    mxy = iio.lv95(variant)[ridx]
    bbox = (mxy[:, 0].min(), mxy[:, 1].min(), mxy[:, 0].max(), mxy[:, 1].max())
    inb = ((pxy[:, 0] >= bbox[0]) & (pxy[:, 0] <= bbox[2])
           & (pxy[:, 1] >= bbox[1]) & (pxy[:, 1] <= bbox[3]))
    photos, pxy = photos[inb].reset_index(drop=True), pxy[inb]
    print(f"[photo_density] {len(photos):,} photos inside the corpus bbox")

    all_xy = np.vstack([mxy, pxy])
    cell_all, nx, ny, _origin = factorize_cells(all_xy, args.cell_m)
    cell_man, cell_photo = cell_all[:len(mxy)], cell_all[len(mxy):]
    n_cells = nx * ny

    visits = photographer_density(
        photos["user_nsid"].to_numpy(),
        day_key(photos["date_taken"], photos["date_uploaded"]),
        cell_photo, n_cells)

    # accessibility covariates: per-cell means from the geodata sidecar; the
    # covariate SET is single-sourced from Tier 1 (common.ACCESSIBILITY_GEODATA_COLS
    # + accessibility_covariates) when present; support = cells w/ enough manifest rows
    names = list(getattr(_common, "ACCESSIBILITY_GEODATA_COLS", ACCESS_COLS)
                 if _common is not None else ACCESS_COLS)
    geo = iio.geodata(cols=names, variant=variant).iloc[ridx]
    if _common is not None and hasattr(_common, "accessibility_covariates"):
        C_rows = _common.accessibility_covariates(geo)
    else:
        C_rows = np.column_stack([
            np.log1p(np.clip(geo[c].to_numpy(np.float64), 0, None))
            if "distance" in c else geo[c].to_numpy(np.float64) for c in names])
    A_cols = [cell_mean(C_rows[:, i], cell_man, n_cells)[0]
              for i in range(C_rows.shape[1])]
    _ones, man_cnt = cell_mean(np.ones(len(ridx)), cell_man, n_cells)
    support = man_cnt >= args.min_rows_per_cell
    A = np.column_stack(A_cols)

    log_density = np.where(support, np.log1p(visits), np.nan)
    ok = support & np.all(np.isfinite(A), axis=1)
    resid = np.full(n_cells, np.nan)
    resid[ok], r2 = accessibility_residualize(log_density[ok], A[ok])
    print(f"[photo_density] {int(support.sum()):,} support cells; access R2={r2:.3f}")

    # concordance fields: registered axes + s15 localizability, cell means
    from .inventories import load_axis_scores  # same loader contract
    scores_full, axis_names = load_axis_scores(variant, n)
    fields = {}
    for j, name in enumerate(axis_names):
        fields[name], _ = cell_mean(scores_full[ridx, j].astype(np.float64),
                                    cell_man, n_cells)
    loc_p = os.path.join(iio.out_dir(variant), "localizability_per_image.parquet")
    if os.path.exists(loc_p):
        loc = pd.read_parquet(loc_p, columns=[LOCALIZABILITY_COL])[
            LOCALIZABILITY_COL].to_numpy(dtype=np.float64)
        if len(loc) != n:
            raise RuntimeError(f"{loc_p} rows {len(loc)} != n {n} — misaligned sidecar")
        fields["localizability"], _ = cell_mean(loc[ridx], cell_man, n_cells)
    else:
        print(f"[photo_density] WARN: {loc_p} absent — skipping localizability")

    rows = []
    for name, f_cells in fields.items():
        for dname, dvals in (("raw", log_density), ("residual", resid)):
            r = spearman_torus(dvals, f_cells, nx, ny, rng, n_shifts=args.n_torus)
            rows.append({"field": name, "density": dname, **r})
    df = pd.DataFrame(rows)

    outd = os.path.join(iio.out_dir(variant), "grounding")
    os.makedirs(outd, exist_ok=True)
    cells = pd.DataFrame({"cell": np.arange(n_cells)[support],
                          "visits": visits[support],
                          "log_density": log_density[support],
                          "excess_attention": resid[support],
                          "manifest_rows": man_cnt[support],
                          **{f"acc_{c}": A[support, i] for i, c in enumerate(names)}})
    cells.to_parquet(os.path.join(outd, "photo_density_cells.parquet"), index=False)
    df.to_parquet(os.path.join(outd, "photo_density_concordance.parquet"), index=False)
    meta = {"variant": variant, "n_yfcc_rows": int(n_all),
            "n_photos_used": int(len(photos)), "cell_m": args.cell_m,
            "n_support_cells": int(support.sum()), "access_r2": r2,
            "access_cols": names, "min_accuracy": args.min_accuracy,
            "n_torus": args.n_torus, "seed": args.seed, "sample": int(len(ridx)),
            "p_floor": 1.0 / (1.0 + args.n_torus),
            "common_py_used": bool(_common is not None)}
    with open(os.path.join(outd, "photo_density_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    _write_report(os.path.join(outd, "photo_density_report.md"), df, meta)
    print(f"[photo_density] wrote {outd}/photo_density_concordance.parquet")
    return 0


def _write_report(path: str, df, meta: dict) -> None:
    lines = [
        "# Photo-density (YFCC) concordance — revealed-behavior proxy",
        "",
        f"Variant `{meta['variant']}` · {meta['n_photos_used']:,} photos · "
        f"{meta['n_support_cells']:,} support cells @ {meta['cell_m']:.0f} m · "
        f"accessibility R² {meta['access_r2']:.3f} (the access share of raw density).",
        "",
        "`residual` = excess photographic attention after accessibility "
        "residualization — the proxy of interest. Raw is reported alongside "
        f"(characterization, not a gate). Torus p floor {meta['p_floor']:.3f}.",
        "",
        "| field | rho raw | rho residual | null |rho| q95 (resid) | p_torus (resid) |",
        "|---|--:|--:|--:|--:|",
    ]
    piv = df.pivot_table(index="field", columns="density",
                         values=["rho", "p_torus", "null_abs_q95"], aggfunc="first")
    order = piv[("rho", "residual")].abs().sort_values(ascending=False).index
    for name in order:
        lines.append(
            f"| {name} | {piv.loc[name, ('rho', 'raw')]:.3f} "
            f"| {piv.loc[name, ('rho', 'residual')]:.3f} "
            f"| {piv.loc[name, ('null_abs_q95', 'residual')]:.3f} "
            f"| {piv.loc[name, ('p_torus', 'residual')]:.3f} |")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# selftest — synthetic fixtures, known answers
# ---------------------------------------------------------------------------
def _selftest() -> int:
    print("[selftest] photo_density.py")
    rng = np.random.default_rng(0)

    # --- coordinate path: Bern is the LV95 projection origin (2600000, 1200000)
    bern = wgs84_to_lv95(np.array([7.438632]), np.array([46.951083]))[0]
    assert abs(bern[0] - 2_600_000) < 2_000 and abs(bern[1] - 1_200_000) < 2_000, bern

    # --- lattice: 40x40 km window, 1 km cells
    nxc = nyc = 40
    cell_m = 1000.0
    gx, gy = np.meshgrid(np.arange(nxc), np.arange(nyc), indexing="ij")
    cx = 2_500_500 + gx.ravel() * cell_m
    cy = 1_100_500 + gy.ravel() * cell_m
    n_cells_true = nxc * nyc

    # accessibility: a "road" along y=1_100_500 — access falls with distance north.
    # log-visits are LINEAR in the covariate (what OLS residualization assumes; the
    # real-data nonlinearity caveat is documented in the module docstring)
    dist_road = (cy - 1_100_500) / 1000.0                     # km, covariate
    access = np.exp(-dist_road / 14.0)
    # planted ATTENTION field: several scenic spots independent of access (multiple
    # bumps = several spatial degrees of freedom, so the torus null is meaningful —
    # a single bump would leave the null fat with chance overlaps)
    centers = np.column_stack([rng.uniform(2_503_000, 2_537_000, 6),
                               rng.uniform(1_103_000, 1_137_000, 6)])
    blob = sum(np.exp(-(((cx - ex) / 5000.0) ** 2 + ((cy - ny_) / 5000.0) ** 2))
               for ex, ny_ in centers)
    lam = 15.0 * access * np.exp(2.5 * np.clip(blob, 0, 1.5))
    visits_true = rng.poisson(lam)

    # synth photo points: expand visits into (user, day, cell) rows + BURSTS
    cells_rep = np.repeat(np.arange(n_cells_true), visits_true)
    users = np.array([f"u{rng.integers(400)}" for _ in range(len(cells_rep))])
    days = np.array([f"2013-06-{rng.integers(1, 29):02d}" for _ in range(len(cells_rep))])
    # burst: duplicate every 5th visit 4x (same user/day/cell) — must NOT inflate
    burst = np.repeat(np.arange(len(cells_rep))[::5], 4)
    cell_b = np.concatenate([cells_rep, cells_rep[burst]])
    user_b = np.concatenate([users, users[burst]])
    day_b = np.concatenate([days, days[burst]])
    dens = photographer_density(user_b, day_b, cell_b, n_cells_true)
    dens_nb = photographer_density(users, days, cells_rep, n_cells_true)
    # dedup collapses bursts: same counts up to rare (user,day,cell) collisions
    assert abs(dens.sum() - dens_nb.sum()) / dens_nb.sum() < 0.02, \
        (dens.sum(), dens_nb.sum())

    # --- residualization: kills access, keeps the planted blob
    y = np.log1p(dens)
    A = np.column_stack([dist_road])
    resid, r2 = accessibility_residualize(y, A)
    assert r2 > 0.3, r2                                      # access explains a lot
    from scipy.stats import spearmanr
    rho_acc_raw = spearmanr(y, access).statistic
    rho_acc_res = spearmanr(resid, access).statistic
    rho_blob_res = spearmanr(resid, blob).statistic
    assert rho_acc_raw > 0.5, rho_acc_raw                    # raw density = access
    assert abs(rho_acc_res) < 0.25, rho_acc_res             # residualized: access dead
    assert rho_blob_res > 0.3, rho_blob_res                 # planted attention survives

    # --- torus-null concordance on the lattice: planted field significant,
    #     an independent noise field null
    noise_field = rng.normal(size=n_cells_true)
    r_blob = spearman_torus(resid, blob, nxc, nyc, np.random.default_rng(1),
                            n_shifts=15)
    r_noise = spearman_torus(resid, noise_field, nxc, nyc, np.random.default_rng(2),
                             n_shifts=15)
    floor = 1.0 / (1.0 + 15)
    assert r_blob["p_torus"] <= floor + 1e-9, r_blob
    assert r_noise["p_torus"] > 0.2, r_noise

    # --- factorize/dedup/cell_mean mechanics
    xy = np.column_stack([cx, cy])
    cidx, nx2, ny2, _ = factorize_cells(xy, cell_m)
    assert (nx2, ny2) == (nxc, nyc) and len(np.unique(cidx)) == n_cells_true
    m, cnt = cell_mean(np.arange(n_cells_true, dtype=float), cidx, nx2 * ny2)
    assert np.allclose(m[cidx], np.arange(n_cells_true)) and cnt.sum() == n_cells_true
    keep = dedup_visits(np.array(["a", "a", "b"]), np.array(["d1", "d1", "d1"]),
                        np.array([0, 0, 0]))
    assert keep.tolist() == [True, False, True]

    # --- day_key fallback chain
    dk = day_key(["2012-07-01 10:00:00.0", "not a date", None],
                 ["0", "1341100800", "bad"])
    assert dk[0] == "2012-07-01" and dk[1] == "2012-07-01" and dk[2] == "unknown", dk

    # --- residualize refuses on too-few rows (loud; common.py raises ValueError,
    # the local fallback RuntimeError — both are refusals, never silent)
    try:
        accessibility_residualize(np.array([1.0, np.nan]), np.array([[1.0], [np.nan]]))
        raise AssertionError("must raise on too-few complete rows")
    except (RuntimeError, ValueError):
        pass

    print(f"[selftest] photo_density.py OK (access rho {rho_acc_raw:.2f} -> "
          f"{rho_acc_res:.2f} residualized; planted blob rho {rho_blob_res:.2f} "
          f"p={r_blob['p_torus']:.3f}; common.py={'present' if _common else 'fallback'})")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--variant", default="7b")
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--cell-m", type=float, default=CELL_M)
    ap.add_argument("--min-accuracy", type=int, default=MIN_ACCURACY,
                    help="YFCC accuracy floor (1..16; 16 = street level)")
    ap.add_argument("--min-rows-per-cell", type=int, default=MIN_MANIFEST_ROWS_PER_CELL)
    ap.add_argument("--n-torus", type=int, default=N_TORUS_SHIFTS)
    ap.add_argument("--sample", type=int, default=1_000_000,
                    help="manifest rows sampled for covariate/field cell means")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if args.selftest:
        return _selftest()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
