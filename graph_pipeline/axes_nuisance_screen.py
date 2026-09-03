"""
axes_nuisance_screen.py — pre-VLM nuisance-dominance screen on the axis atlas
=============================================================================
LAUNCH_PLAN Phase G (G4-end) checkpoint / wiring item 4: BEFORE any VLM money
is spent naming axes, measure how much of each registered axis is explainable
by PURE CAPTURE factors. The v1 forensic record (results_1_audit.md F10) shows
what happens otherwise: axis08 "Abstraction" was corrupt magenta tunnel
glitches, axis15/16 were mis-projected BING composites — capture artifacts
wearing landscape names.

WHAT IT COMPUTES. Per-axis coefficient of determination (R^2) of the
registered axis scores against the registered capture-nuisance factor set
    source, is_ugc, month (from capture_date), camera_type, crop_version
via ordinary least squares on a one-hot (dummy) design over a random row
sample. Both the JOINT R^2 (all factors together — the verdict-carrying
number) and per-factor R^2 (attribution) are reported.

REGISTERED BAR (this file is the registration):
    ALARM  iff any axis has joint R^2 > 0.5 vs the capture factor set
    PASS   otherwise
An ALARM means at least one axis is majority-explained by how/when/by-what
the image was captured rather than what it depicts. Per the launch plan the
ALARM blocks the phase-L VLM spend (naming/captioning), NOT the geometry
phase — the axes remain valid numeric structure either way.

Output: <out>/axes_nuisance_screen.json (default <OUTPUT_DIR>/
axes_nuisance_screen.json) with per-axis joint + per-factor R^2, the verdict,
and full provenance. Exit 0 whenever the report is written (PASS or ALARM —
the consuming phase reads the verdict from the JSON); --strict exits 1 on
ALARM; exit 2 on usage/data errors.

CPU-ONLY by design (thread caps set before numpy import; lstsq on an
(n_sample x ~40) design is trivial). Never touches the mmap or the GPU.

Usage:
    LANDSCAPE_VARIANT=7b_v2 REDUCTION_TAG=native4096 \
        python axes_nuisance_screen.py                      # config defaults
    python axes_nuisance_screen.py --axis-scores X.parquet \
        --manifest M.parquet --out screen.json
    python axes_nuisance_screen.py --selftest               # synthetic battery
"""

from __future__ import annotations

import os

# CPU-only: cap BLAS/OMP threads BEFORE numpy import (concurrent-lane
# oversubscription lesson — this tool must be safe next to any heavy lane).
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import argparse
import json
import sys
import time

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

# Registered capture-nuisance factor set (subset of config.NUISANCE_FIELDS +
# the capture-month proxy; the v2 manifest carries all of them — see
# build_corrected_manifest.py header).
DEFAULT_COLUMNS = ("source", "is_ugc", "month", "camera_type", "crop_version")
R2_BAR = 0.5              # registered ALARM bar (joint R^2 vs capture factors)
DEFAULT_SAMPLE = 500_000
MAX_CARDINALITY = 200     # refuse to one-hot a factor beyond this (mis-passed
                          # continuous column guard); skipped + recorded


def _fail(msg):
    print(f"[axes_nuisance_screen] FATAL: {msg}", file=sys.stderr)
    sys.exit(2)


def _as_category_strings(series):
    """Categorical string view with an explicit 'missing' bucket. NaN is
    replaced BEFORE any str conversion (pandas astype(str) preserves float
    NaN as the string 'nan' on object dtype — repo lesson)."""
    s = series.astype("object")
    s = s.where(pd.notna(s), "missing")
    return s.astype(str)


def _one_hot(series, name):
    """(n, c) float64 dummy matrix + category labels for one factor."""
    s = _as_category_strings(series)
    cats, inv = np.unique(s.to_numpy(dtype=str), return_inverse=True)
    if len(cats) > MAX_CARDINALITY:
        return None, list(cats[:5])
    X = np.zeros((len(s), len(cats)), dtype=np.float64)
    X[np.arange(len(s)), inv] = 1.0
    return X, [str(c) for c in cats]


def _r2_multi(X, Y):
    """R^2 per column of Y for the OLS fit Y ~ [1, X] (one lstsq, all axes).
    Rank deficiency (redundant dummies) is handled by lstsq's min-norm
    solution; R^2 is invariant to it."""
    n = X.shape[0]
    D = np.column_stack([np.ones(n), X])
    beta, _, _, _ = np.linalg.lstsq(D, Y, rcond=None)
    resid = Y - D @ beta
    rss = np.einsum("ij,ij->j", resid, resid)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    tss = np.einsum("ij,ij->j", Yc, Yc)
    out = np.zeros(Y.shape[1])
    ok = tss > 0
    out[ok] = 1.0 - rss[ok] / tss[ok]
    return np.clip(out, 0.0, 1.0)


def _derive_month(manifest_cols):
    """Month factor from a 'month' column if present, else capture_date."""
    if "month" in manifest_cols:
        return manifest_cols["month"], "month"
    if "capture_date" in manifest_cols:
        dt = pd.to_datetime(manifest_cols["capture_date"], errors="coerce")
        return dt.dt.month, "capture_date->month"
    return None, None


def compute_screen(axis_df, factor_series, bar=R2_BAR):
    """Core computation on in-memory frames.

    axis_df      : DataFrame of axis_* float columns (already sampled rows)
    factor_series: {factor_name: aligned Series} (same row order/sample)
    Returns the report dict (verdict included)."""
    axis_cols = [c for c in axis_df.columns if c.startswith("axis_")]
    if not axis_cols:
        _fail("axis-scores frame has no axis_* columns")
    Y = axis_df[axis_cols].to_numpy(dtype=np.float64)
    if not np.isfinite(Y).all():
        # finite-guard (repo lesson): NaN axis scores would poison every R^2
        bad = ~np.isfinite(Y).all(axis=1)
        Y = Y[~bad]
        factor_series = {k: v[~bad] for k, v in factor_series.items()}
        print(f"[axes_nuisance_screen] dropped {int(bad.sum())} non-finite "
              f"axis-score rows")

    blocks, labels, skipped = {}, {}, {}
    for name, s in factor_series.items():
        X, cats = _one_hot(pd.Series(np.asarray(s, dtype=object)), name)
        if X is None:
            skipped[name] = f">{MAX_CARDINALITY} categories (sample: {cats})"
            continue
        blocks[name] = X
        labels[name] = cats
    if not blocks:
        _fail("no usable nuisance factor columns (all missing or skipped)")

    Xj = np.hstack([blocks[n] for n in blocks])
    r2_joint = _r2_multi(Xj, Y)
    r2_per = {n: _r2_multi(blocks[n], Y) for n in blocks}

    axes_out = []
    for i, c in enumerate(axis_cols):
        axes_out.append({
            "axis": c,
            "r2_joint": round(float(r2_joint[i]), 4),
            "r2_per_factor": {n: round(float(r2_per[n][i]), 4)
                              for n in r2_per},
        })
    alarm_axes = [axis_cols[i] for i in np.where(r2_joint > bar)[0]]
    worst = int(np.argmax(r2_joint)) if len(r2_joint) else 0
    return {
        "bar": bar,
        "n_rows_screened": int(Y.shape[0]),
        "n_axes": len(axis_cols),
        "factors_used": {n: {"n_categories": len(labels[n])} for n in blocks},
        "factors_skipped": skipped,
        "axes": axes_out,
        "max_r2_joint": round(float(r2_joint[worst]), 4) if len(r2_joint) else 0.0,
        "worst_axis": axis_cols[worst] if axis_cols else None,
        "alarm_axes": alarm_axes,
        "verdict": "ALARM" if alarm_axes else "PASS",
    }


def run_screen(axis_scores_path, manifest_path, out_path, columns, sample,
               seed, bar):
    try:
        import pyarrow.parquet as pq
    except ImportError:
        _fail("pyarrow required")
    for p, what in ((axis_scores_path, "axis scores"),
                    (manifest_path, "manifest")):
        if not os.path.exists(p):
            _fail(f"{what} parquet not found: {p}")

    af = pq.ParquetFile(axis_scores_path)
    names = af.schema_arrow.names
    axis_cols = [c for c in names if c.startswith("axis_")]
    if not axis_cols:
        _fail(f"{axis_scores_path} has no axis_* columns")
    read_cols = axis_cols + (["global_index_7b"] if "global_index_7b" in names
                             else [])
    adf = af.read(columns=read_cols).to_pandas()

    rng = np.random.default_rng(seed)
    n = len(adf)
    take = min(sample, n)
    idx = rng.choice(n, size=take, replace=False) if take < n else np.arange(n)
    adf = adf.iloc[idx].reset_index(drop=True)

    # manifest row indices: through global_index_7b when the scores parquet
    # carries it (the atlas keys scores to hub rows), else positional identity
    mf = pq.ParquetFile(manifest_path)
    mnames = set(mf.schema_arrow.names)
    if "global_index_7b" in adf.columns:
        rows = adf["global_index_7b"].to_numpy(np.int64)
    else:
        if n != mf.metadata.num_rows:
            _fail(f"axis scores rows ({n:,}) != manifest rows "
                  f"({mf.metadata.num_rows:,}) and no global_index_7b column "
                  f"to join through")
        rows = idx.astype(np.int64)
    if rows.max() >= mf.metadata.num_rows or rows.min() < 0:
        _fail("axis-score row indices out of manifest range — wrong manifest?")

    want_raw = list(columns)
    want_manifest = []
    for c in want_raw:
        if c == "month":
            want_manifest.extend(x for x in ("month", "capture_date")
                                 if x in mnames)
        elif c in mnames:
            want_manifest.append(c)
    missing = [c for c in want_raw
               if c != "month" and c not in mnames]
    if "month" in want_raw and not any(
            x in mnames for x in ("month", "capture_date")):
        missing.append("month")
    if missing:
        print(f"[axes_nuisance_screen] WARN manifest lacks nuisance "
              f"column(s): {missing} — screened without them (recorded)")
    if not want_manifest:
        _fail("none of the requested nuisance columns exist in the manifest")

    mdf = mf.read(columns=sorted(set(want_manifest))).to_pandas()
    mdf = mdf.iloc[rows].reset_index(drop=True)

    factor_series = {}
    for c in want_raw:
        if c in missing:
            continue
        if c == "month":
            s, src = _derive_month(mdf)
            if s is not None:
                factor_series["month"] = s.reset_index(drop=True)
        elif c in mdf.columns:
            factor_series[c] = mdf[c].reset_index(drop=True)

    report = compute_screen(adf[axis_cols], factor_series, bar=bar)
    report.update({
        "generated": time.strftime("%F %T"),
        "axis_scores": os.path.abspath(axis_scores_path),
        "manifest": os.path.abspath(manifest_path),
        "columns_requested": want_raw,
        "columns_missing": missing,
        "sample_requested": sample,
        "seed": seed,
    })
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(report, f, indent=2)
    os.replace(tmp, out_path)
    print(f"[axes_nuisance_screen] {report['verdict']} — max joint R^2 "
          f"{report['max_r2_joint']:.3f} ({report['worst_axis']}); "
          f"alarm axes: {report['alarm_axes'] or 'none'} -> {out_path}")
    return report


# ---------------------------------------------------------------------------
# selftest — synthetic battery (CPU-trivial, no config, no real artifacts)
# ---------------------------------------------------------------------------
def selftest():
    checks = []

    def ck(name, ok, detail=""):
        checks.append(bool(ok))
        print(f"[selftest] {'PASS' if ok else 'FAIL'}  {name}"
              f"{('  (' + str(detail) + ')') if detail and not ok else ''}")

    rng = np.random.default_rng(0)
    n = 20_000
    src = rng.choice(["google", "apple", "mapillary", "flickr"], n,
                     p=[0.4, 0.2, 0.3, 0.1])
    ugc = rng.choice([True, False], n)
    month = rng.integers(1, 13, n)
    cam = rng.choice(["perspective", "fisheye", "spherical"], n)
    crop = rng.choice([0, 2, 3], n)
    factors = {"source": pd.Series(src), "is_ugc": pd.Series(ugc),
               "month": pd.Series(month), "camera_type": pd.Series(cam),
               "crop_version": pd.Series(crop)}

    clean = rng.standard_normal(n)                       # pure noise
    dirty = 2.0 * (src == "google") + 0.3 * rng.standard_normal(n)
    mixed = 0.35 * np.sin(month / 12 * 2 * np.pi) + rng.standard_normal(n)
    adf = pd.DataFrame({"axis_01": clean, "axis_02": dirty, "axis_03": mixed})

    rep = compute_screen(adf, factors)
    by = {a["axis"]: a for a in rep["axes"]}
    ck("clean axis reads ~0 joint R^2 (<0.05)",
       by["axis_01"]["r2_joint"] < 0.05, by["axis_01"]["r2_joint"])
    ck("capture-dominated axis fires (>bar 0.5)",
       by["axis_02"]["r2_joint"] > R2_BAR, by["axis_02"]["r2_joint"])
    ck("mildly-seasonal axis stays under the bar",
       by["axis_03"]["r2_joint"] < R2_BAR, by["axis_03"]["r2_joint"])
    ck("verdict = ALARM with one dominated axis",
       rep["verdict"] == "ALARM" and rep["alarm_axes"] == ["axis_02"], rep["alarm_axes"])
    top = max(by["axis_02"]["r2_per_factor"],
              key=by["axis_02"]["r2_per_factor"].get)
    ck("per-factor attribution names the true factor (source)", top == "source", top)

    rep_clean = compute_screen(adf[["axis_01", "axis_03"]], factors)
    ck("verdict = PASS without the dominated axis",
       rep_clean["verdict"] == "PASS" and not rep_clean["alarm_axes"])

    # NaN handling: NaNs in a factor become a 'missing' category, never crash
    src_nan = pd.Series(src).astype("object")
    src_nan.iloc[:500] = np.nan
    f2 = dict(factors); f2["source"] = src_nan
    rep_nan = compute_screen(adf, f2)
    ck("NaN factor rows bucketed as 'missing' (no crash, finite R^2)",
       all(np.isfinite(a["r2_joint"]) for a in rep_nan["axes"]))

    # NaN axis scores are dropped, not propagated
    adf_nan = adf.copy(); adf_nan.loc[:99, "axis_01"] = np.nan
    rep_ynan = compute_screen(adf_nan, factors)
    ck("non-finite axis-score rows dropped",
       rep_ynan["n_rows_screened"] == n - 100, rep_ynan["n_rows_screened"])

    # cardinality guard: a continuous column passed by mistake is skipped
    f3 = dict(factors); f3["oops_continuous"] = pd.Series(rng.standard_normal(n))
    rep_card = compute_screen(adf, f3)
    ck("high-cardinality factor skipped + recorded",
       "oops_continuous" in rep_card["factors_skipped"])

    # end-to-end file path (tmp parquets through run_screen, incl. the
    # capture_date->month derivation and global_index_7b join)
    try:
        import tempfile
        with tempfile.TemporaryDirectory(prefix="axes_screen_st_") as td:
            man = pd.DataFrame({
                "source": src, "is_ugc": ugc,
                "capture_date": pd.to_datetime("2024-01-01")
                + pd.to_timedelta(rng.integers(0, 364, n), unit="D"),
                "camera_type": cam, "crop_version": crop,
                "pad": np.zeros(n)})
            mp = os.path.join(td, "manifest.parquet")
            man.to_parquet(mp, index=False)
            a2 = adf.copy()
            a2["global_index_7b"] = np.arange(n, dtype=np.int64)
            ap = os.path.join(td, "axis_scores.parquet")
            a2.to_parquet(ap, index=False)
            op = os.path.join(td, "screen.json")
            rep_e2e = run_screen(ap, mp, op, list(DEFAULT_COLUMNS),
                                 sample=10_000, seed=1, bar=R2_BAR)
            ok = (os.path.exists(op) and rep_e2e["verdict"] == "ALARM"
                  and "month" in rep_e2e["factors_used"]
                  and rep_e2e["n_rows_screened"] == 10_000)
            ck("end-to-end parquet->json (sampled, month derived, ALARM)", ok,
               json.dumps({k: rep_e2e[k] for k in
                           ("verdict", "n_rows_screened")}))
            # missing-column tolerance: drop camera_type from the manifest
            man2 = man.drop(columns=["camera_type"])
            mp2 = os.path.join(td, "manifest2.parquet")
            man2.to_parquet(mp2, index=False)
            rep_m = run_screen(ap, mp2, os.path.join(td, "s2.json"),
                               list(DEFAULT_COLUMNS), 10_000, 1, R2_BAR)
            ck("missing manifest column tolerated + recorded",
               rep_m["columns_missing"] == ["camera_type"],
               rep_m["columns_missing"])
    except ImportError as e:
        ck("end-to-end parquet->json", False, f"pyarrow missing: {e}")

    n_fail = checks.count(False)
    print(f"[selftest] {len(checks) - n_fail}/{len(checks)} checks passed")
    sys.exit(1 if n_fail else 0)


def main():
    ap = argparse.ArgumentParser(
        description="Pre-VLM nuisance-dominance screen: per-axis R^2 of axis "
                    "scores vs the registered capture factors "
                    f"{list(DEFAULT_COLUMNS)}; ALARM iff any joint R^2 > {R2_BAR}")
    ap.add_argument("--axis-scores", default=None,
                    help="axis_scores.parquet (default: "
                         "<OUTPUT_DIR>/axis_atlas/axis_scores.parquet)")
    ap.add_argument("--manifest", default=None,
                    help="manifest parquet (default: config.manifest_path())")
    ap.add_argument("--out", default=None,
                    help="report JSON (default: "
                         "<OUTPUT_DIR>/axes_nuisance_screen.json)")
    ap.add_argument("--columns", nargs="+", default=list(DEFAULT_COLUMNS),
                    help="nuisance factor columns (default: registered set)")
    ap.add_argument("--sample", type=int, default=DEFAULT_SAMPLE)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bar", type=float, default=R2_BAR,
                    help=f"ALARM bar on joint R^2 (registered default {R2_BAR})")
    ap.add_argument("--strict", action="store_true",
                    help="exit 1 on ALARM (default: exit 0, verdict in JSON)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()

    if a.selftest:
        selftest()
        return
    if a.sample <= 0:
        _fail("--sample must be positive")

    axis_scores, manifest, out = a.axis_scores, a.manifest, a.out
    if axis_scores is None or manifest is None or out is None:
        import config   # deferred: --selftest / fully-pathed runs skip config
        if axis_scores is None:
            axis_scores = os.path.join(config.OUTPUT_DIR, "axis_atlas",
                                       "axis_scores.parquet")
        if manifest is None:
            manifest = config.manifest_path()
        if out is None:
            out = os.path.join(config.OUTPUT_DIR, "axes_nuisance_screen.json")

    report = run_screen(axis_scores, manifest, out, a.columns, a.sample,
                        a.seed, a.bar)
    if a.strict and report["verdict"] == "ALARM":
        sys.exit(1)


if __name__ == "__main__":
    main()
