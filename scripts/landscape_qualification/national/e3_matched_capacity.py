#!/usr/bin/env python3
"""Finite, development-only E3 comparison at matched total ridge EDF.

The released 256-direction cell target was globally fitted before this test.
Outer errors therefore qualify a method and its cost, not a scientific claim.
All masks, target construction, source identity and geography come from the
existing E3 benchmark. No data are opened without the explicit run admission.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import resource
import time

import numpy as np

try:
    from . import e3_feasibility_benchmark as base
except ImportError:
    import e3_feasibility_benchmark as base

EDF_GRID = (8, 16, 32)
CENTERS = 64
MODELS = ("M1", "M2", "M3", "M4")
ADMISSION = "E3_MATCHED_CAPACITY_DEVELOPMENT_ONLY"
DEFAULT_OUT = Path("/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/e3_matched_capacity_20261228/actual")
MAX_CPU_SECONDS = 120
MAX_WALL_SECONDS = 300
OUTPUT_CAP = 16 << 20
READ_CAP = 2 << 30
# Eigenvalues of the training-only standardized Gram at or below this
# relative threshold are numerical zero. The threshold scales with the
# larger design dimension, as in the usual floating-point rank criterion.
RANK_FACTOR = np.finfo(np.float64).eps


def _category_columns(train, evaluation):
    levels = np.unique(train)
    a = (np.asarray(train)[:, None] == levels[None, :]).astype(np.float64)
    b = (np.asarray(evaluation)[:, None] == levels[None, :]).astype(np.float64)
    unseen = ~np.isin(evaluation, levels)
    return a, b, unseen


def _designs(model, xy_train, cat_train, xy_eval, cat_eval, seed):
    """Raw train/evaluation designs; centers and bandwidth use training only."""
    if model == "M1":
        return _category_columns(cat_train, cat_eval)
    if model not in ("M2", "M3", "M4"):
        raise ValueError(f"unknown model {model}")
    centers = base._centers(xy_train, CENTERS, seed)
    d2 = np.maximum(0.0, np.sum(xy_train**2, axis=1)[:, None]
                    + np.sum(centers**2, axis=1)[None, :] - 2*xy_train@centers.T)
    nearest = np.sqrt(np.min(d2, axis=1))
    bandwidth = max(float(np.median(nearest))*1.5, 1.0)
    kind = "hard" if model == "M2" else "soft"
    a = base._features(xy_train, centers, kind, bandwidth)
    b = base._features(xy_eval, centers, kind, bandwidth)
    unseen = np.zeros(len(xy_eval), bool)
    if model == "M4":
        ac, bc, unseen = _category_columns(cat_train, cat_eval)
        a = np.column_stack((a, ac))
        b = np.column_stack((b, bc))
    return a, b, unseen


class RidgeDesign:
    """One training eigendecomposition supports every requested EDF value."""
    def __init__(self, raw_train, y_train, raw_eval, unseen=None):
        a = np.asarray(raw_train, dtype=np.float64)
        b = np.asarray(raw_eval, dtype=np.float64)
        y = np.asarray(y_train, dtype=np.float64)
        if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1] or len(a) != len(y):
            raise ValueError("incompatible design or response shapes")
        if len(a) < 2 or not np.isfinite(a).all() or not np.isfinite(b).all() or not np.isfinite(y).all():
            raise ValueError("nonfinite or insufficient training design")
        self.mean = y.mean(axis=0)
        mu = a.mean(axis=0)
        sd = a.std(axis=0)
        sd[sd < 1e-10] = 1.0
        az = (a-mu)/sd
        bz = (b-mu)/sd
        if unseen is not None and np.any(unseen[0]):
            # The category columns, if any, are the trailing columns. For an
            # unseen official type their centered contribution is exactly zero.
            mask, start = unseen
            bz[np.asarray(mask, bool), start:] = 0.0
        gram = az.T @ az
        values, vectors = np.linalg.eigh((gram+gram.T)*0.5)
        tolerance = float(max(a.shape) * RANK_FACTOR * float(values[-1]))
        if values[0] < -tolerance:
            raise ValueError("training Gram has materially negative eigenvalue")
        keep = values > tolerance
        self.values = values[keep]
        self.rank = int(np.count_nonzero(keep))
        self.rank_tolerance = tolerance
        vectors = vectors[:, keep]
        self.projected_rhs = vectors.T @ (az.T @ (y-self.mean))
        self.eval_basis = bz @ vectors

    def predict(self, target_edf):
        target_edf = int(target_edf)
        if target_edf not in EDF_GRID:
            raise ValueError(f"unregistered EDF {target_edf}")
        if target_edf - 1 >= self.rank:
            raise ValueError(f"EDF {target_edf} unsupported by training numerical rank {self.rank}")
        wanted = target_edf - 1.0
        lo, hi = 0.0, max(float(self.values[-1]), 1.0)
        while float(np.sum(self.values/(self.values+hi))) > wanted:
            hi *= 2.0
        for _ in range(100):
            mid = (lo+hi)*0.5
            if float(np.sum(self.values/(self.values+mid))) > wanted:
                lo = mid
            else:
                hi = mid
        lam = (lo+hi)*0.5
        achieved = 1.0 + float(np.sum(self.values/(self.values+lam)))
        if abs(achieved-target_edf) > 1e-8:
            raise ValueError(f"EDF solve failed: target={target_edf}, achieved={achieved}")
        pred = self.mean + self.eval_basis @ (self.projected_rhs/(self.values+lam)[:, None])
        return pred, {"target_edf": target_edf, "achieved_edf": achieved,
                      "lambda": float(lam), "numerical_rank": self.rank,
                      "rank_eigenvalue_tolerance": self.rank_tolerance}


def fit_design(model, xy_train, y_train, cat_train, xy_eval, cat_eval, seed):
    a, b, unseen = _designs(model, xy_train, cat_train, xy_eval, cat_eval, seed)
    category_start = a.shape[1] - len(np.unique(cat_train)) if model in ("M1", "M4") else a.shape[1]
    design = RidgeDesign(a, y_train, b, (unseen, category_start) if model in ("M1", "M4") else None)
    return design, int(np.count_nonzero(unseen))


def pooled_edf_curve(fold_rows, expected_folds=2, directions=base.D):
    curve = []
    for edf in EDF_GRID:
        entries = fold_rows.get(edf, [])
        if len(entries) != expected_folds or any(n <= 0 or not np.isfinite(ss) or ss < 0 for ss, n in entries):
            raise ValueError(f"EDF {edf} lacks complete valid inner-fold support")
        cells = sum(n for _, n in entries)
        curve.append({"edf": edf, "pooled_inner_mse": float(sum(ss for ss, _ in entries)/(cells*directions)),
                      "inner_cells": cells, "complete_inner_folds": len(entries)})
    selected = min(curve, key=lambda r: (r["pooled_inner_mse"], r["edf"]))["edf"]
    return curve, selected


def nested_benchmark(xy, y, categories, max_wall_seconds=MAX_WALL_SECONDS,
                     max_cpu_seconds=MAX_CPU_SECONDS):
    started = time.monotonic()
    cpu_started = time.process_time()
    blocks = base.block_ids(xy)
    outer_results, selections, inner_fits = [], [], []
    fit_count = 0
    for outer in range(base.OUTER_FOLDS):
        tr, te = base.buffered_masks(xy, blocks, outer)
        if min(int(tr.sum()), int(te.sum())) < 100:
            raise ValueError(f"outer fold {outer} has insufficient support")
        fold_rows = {m: {e: [] for e in EDF_GRID} for m in MODELS}
        inner_populations = []
        for inner in range(base.INNER_FOLDS):
            itr, iva = base.inner_masks(xy, tr, inner)
            if min(len(itr), len(iva)) < 100:
                raise ValueError(f"incomplete inner fold outer={outer} inner={inner}")
            inner_populations.append({"inner_fold": inner, "train_cells": len(itr), "validation_cells": len(iva)})
            for model in MODELS:
                if time.monotonic()-started > max_wall_seconds or time.process_time()-cpu_started > max_cpu_seconds:
                    raise TimeoutError("matched E3 wall or CPU budget exceeded")
                design, unseen = fit_design(model, xy[itr], y[itr], categories[itr], xy[iva], categories[iva], outer*1000+inner*100+CENTERS)
                for edf in EDF_GRID:
                    pred, meta = design.predict(edf)
                    ss = float(np.sum((y[iva]-pred)**2, dtype=np.float64))
                    fold_rows[model][edf].append((ss, len(iva)))
                    inner_fits.append({"outer_fold": outer, "inner_fold": inner,
                                       "model": model, **meta,
                                       "train_cells": len(itr), "validation_cells": len(iva),
                                       "unseen_category_cells": unseen, "squared_error_sum": ss})
                    fit_count += 1
        curves = {}
        chosen = {}
        for model in MODELS:
            curves[model], chosen[model] = pooled_edf_curve(fold_rows[model])
        p0 = np.broadcast_to(y[tr].mean(axis=0), (int(te.sum()), y.shape[1]))
        outer_results.append({"outer_fold": outer, "model": "M0", "selection": "baseline",
                              "mse": base.mse(y[te], p0), "train_cells": int(tr.sum()),
                              "test_cells": int(te.sum()), "target_edf": 1, "achieved_edf": 1.0})
        fit_count += 1
        for model in MODELS:
            design, unseen = fit_design(model, xy[tr], y[tr], categories[tr], xy[te], categories[te], outer*1000+900+CENTERS)
            per_edf = {}
            for edf in EDF_GRID:
                pred, meta = design.predict(edf)
                row = {"outer_fold": outer, "model": model, "selection": "fixed_edf",
                       "mse": base.mse(y[te], pred), "train_cells": int(tr.sum()),
                       "test_cells": int(te.sum()), "unseen_category_cells": unseen, **meta}
                outer_results.append(row)
                per_edf[edf] = row
                fit_count += 1
            selected = dict(per_edf[chosen[model]], selection="nested_selected", selected_edf=chosen[model])
            outer_results.append(selected)
        selections.append({"outer_fold": outer, "inner_populations": inner_populations,
                           "inner_edf_curves": curves, "inner_selected_edf": chosen})
    return {"status": "development_only_prior_global_fit_exposure", "complete": True,
            "scores": outer_results, "selected": selections,
            "inner_fits": inner_fits, "fit_count": fit_count,
            "elapsed_seconds": time.monotonic()-started,
            "limitations": ["Globally fitted released target; development only.",
                            "EDF matching covers the training hat-matrix trace at each fixed target; nested selected EDF can differ by model and fold.",
                            "Source and coefficient exposure remain; no significance or continuum claim."]}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fields", type=Path, default=base.DEFAULT_FIELDS)
    p.add_argument("--membership", type=Path, default=base.DEFAULT_MEMBERSHIP)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--plan", action="store_true")
    p.add_argument("--run", action="store_true")
    p.add_argument("--admit")
    args = p.parse_args(argv)
    plan = {"schema": "e3_matched_capacity_plan_v1", "status": "development_only_prior_global_fit_exposure",
            "target": "same released eigenvalue-weighted 256-direction 1-km cell profile",
            "folds": {"outer": 3, "inner": 2, "block_km": 20, "buffer_km": 2},
            "models": {"M0": "training mean", "M1": "official categories", "M2": "64 hard geographic regions",
                       "M3": "64 normalized Gaussian bases", "M4": "M3 plus official categories"},
            "edf_grid_including_intercept": EDF_GRID, "all_nonintercept_columns_isotropic_ridge": True,
            "rank_tolerance": "float64_eps * max(n_train,p) * largest centered/scaled training Gram eigenvalue; discard eigenvalues <= cutoff and refuse values < -cutoff",
            "fit_count_expected": 111, "bounds": {"cpu_seconds": MAX_CPU_SECONDS, "wall_seconds": MAX_WALL_SECONDS,
                                              "rss_bytes": base.RSS_CAP, "logical_read_bytes": READ_CAP, "output_bytes": OUTPUT_CAP}}
    if args.plan or not args.run:
        print(json.dumps(plan, indent=2))
        return 0
    if args.admit != ADMISSION:
        raise SystemExit("actual target read denied: exact root admission required")
    if any(os.environ.get(name) != "1" for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")):
        raise SystemExit("actual target read denied: set OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=MKL_NUM_THREADS=1")
    paths = (args.fields/"count.npy", args.fields/"sums.npy", args.fields/"lattice.npz", args.membership)
    if any(p.is_symlink() or not p.is_file() or p.stat().st_size != base.EXPECTED_SIZES[p.name] for p in paths):
        raise SystemExit("actual target read denied: source identity/size mismatch")
    read_upper = 4*sum(p.stat().st_size for p in paths)
    if read_upper > READ_CAP:
        raise SystemExit("actual target read denied: logical read forecast exceeds cap")
    args.out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    cpu_started = time.process_time()
    before_stats = {p.name: (p.stat().st_size, p.stat().st_mtime_ns, p.stat().st_ino) for p in paths}
    with base._RuntimeGuard(args.out, seconds=MAX_WALL_SECONDS):
        prehash = {p.name: base.digest_file(p) for p in paths}
        if prehash != base.EXPECTED_SHA256:
            raise SystemExit("actual target read denied: source hashes differ")
        xy, y, cats, names, population = base.load_inputs(args.fields, args.membership)
        result = nested_benchmark(xy, y, cats)
        posthash = {p.name: base.digest_file(p) for p in paths}
        after_stats = {p.name: (p.stat().st_size, p.stat().st_mtime_ns, p.stat().st_ino) for p in paths}
        if posthash != prehash or after_stats != before_stats:
            raise RuntimeError("source changed during operation")
        cpu_seconds = time.process_time()-cpu_started
        wall_seconds = time.monotonic()-started
        rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        if cpu_seconds > MAX_CPU_SECONDS or wall_seconds > MAX_WALL_SECONDS or rss_bytes > base.RSS_CAP:
            raise RuntimeError("measured resource cap exceeded")
        result.update(population=population, source_sha256=prehash,
                      official_category_labels=names, plan=plan,
                      implementation_sha256=base.digest_file(Path(__file__)),
                      measured={"cpu_seconds": cpu_seconds, "wall_seconds": wall_seconds,
                                "peak_rss_bytes": rss_bytes, "logical_read_forecast_bytes": read_upper})
        base.atomic_json(args.out/"result.json", result)
    print(json.dumps({"complete": True, "result": str(args.out/"result.json"), "cpu_seconds": cpu_seconds}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
