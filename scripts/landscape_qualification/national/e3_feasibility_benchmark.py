#!/usr/bin/env python3
"""Finite nested-fold E3 feasibility benchmark.

The default released target has prior global fit exposure. A run therefore
qualifies implementation, runtime, and fold mechanics only; it is not an
independent or confirmatory E3 result. No output is a public performance claim.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import sys
import threading
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FIELDS = ROOT / "graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/spatial_regions/fields"
DEFAULT_MEMBERSHIP = ROOT / "graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/external_evidence/stl_types/membership.npz"
DEFAULT_OUT = Path("/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/e3_finite_benchmark_20261228")
H, W, E0, N0, D = 228, 351, 2483, 1072, 256
BLOCK = 20                 # km, square spatial validation blocks
BUFFER_KM = 2              # buffered observations around each held-out block
OUTER_FOLDS = 3
INNER_FOLDS = 2
CAPACITIES = (8, 16, 32)   # centers/regions, all methods use the same centers
RIDGES = (0.1, 10.0)       # finite regularization grid, fitted only in training
ADMISSION = "E3_DEVELOPMENT_ONLY_PRIOR_EXPOSURE_ACCEPTED"
MAX_SECONDS = 25 * 60
RSS_CAP = 4 << 30
OUTPUT_CAP = 16 << 20
READ_CAP = 2 << 30
RUNNING_AVAILABLE_RAM_FLOOR = 24 << 30
FREE_DISK_FLOOR = 40 << 30
EXPECTED_SIZES = {"count.npy": 640352, "sums.npy": 81948800,
                  "lattice.npz": 5771206, "membership.npz": 140345848}
EXPECTED_SHA256 = {
    "count.npy": "77d27781fb3205c2122a06e741ede6d15387bac22f49e2b7fcd6914a9433d1d1",
    "sums.npy": "6ba422f3e89cd3fa9d3a4b62a2e890617ccbacedab03b538412b6bd6a7c5ea80",
    "lattice.npz": "51d46fb651480ca7a4cede8ffd8951515cb61fbcc0a00e67515bd00c45a1de94",
    "membership.npz": "0408b1da9806a9027e2353fb81c63e13a53c466119d35a4875a370c8d72b4345",
}


def digest_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def block_ids(xy: np.ndarray) -> np.ndarray:
    # Fixed registered lattice origin; no response-dependent split decisions.
    ix = np.floor((xy[:, 0] - E0) / BLOCK).astype(np.int64)
    iy = np.floor((xy[:, 1] - N0) / BLOCK).astype(np.int64)
    return (ix * 1000003 + iy * 9176) % OUTER_FOLDS


def buffered_masks(xy: np.ndarray, held_blocks: np.ndarray, fold: int, buffer_km: float = BUFFER_KM):
    """Exact nearest-held-out coordinate buffer with a bounded spatial tree."""
    from scipy.spatial import cKDTree
    outer_test = held_blocks == fold
    test_xy = xy[outer_test]
    if not len(test_xy):
        raise ValueError("empty spatial fold")
    distance, _ = cKDTree(test_xy).query(xy, k=1, workers=1)
    near = distance < buffer_km
    return (~outer_test & ~near), outer_test


def inner_masks(xy: np.ndarray, outer_train: np.ndarray, fold: int):
    from scipy.spatial import cKDTree
    ix = np.flatnonzero(outer_train)
    local_xy = xy[ix]
    # Two-fold inner assignment from the same fixed spatial blocks.
    gx = np.floor((local_xy[:, 0] - E0) / BLOCK).astype(np.int64)
    gy = np.floor((local_xy[:, 1] - N0) / BLOCK).astype(np.int64)
    labels = (gx * 1000003 + gy * 9176) % INNER_FOLDS
    ev = labels == fold
    if not ev.any():
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    distance, _ = cKDTree(local_xy[ev]).query(local_xy, k=1, workers=1)
    near = distance < BUFFER_KM
    tr = (~ev & ~near)
    return ix[tr], ix[ev]


def _centers(xy: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Deterministic training-only farthest-point support, O(n*k), no all-pairs."""
    if len(xy) < k:
        raise ValueError("training fold has fewer observations than requested support points")
    rng = np.random.default_rng(seed)
    chosen = [int(rng.integers(len(xy)))]
    mind2 = np.sum((xy - xy[chosen[0]]) ** 2, axis=1)
    for _ in range(1, k):
        j = int(np.argmax(mind2))
        chosen.append(j)
        mind2 = np.minimum(mind2, np.sum((xy - xy[j]) ** 2, axis=1))
    return xy[np.asarray(chosen)]


def _features(xy: np.ndarray, centers: np.ndarray, kind: str, scale: float):
    d2 = np.maximum(0.0, np.sum(xy * xy, axis=1)[:, None] + np.sum(centers * centers, axis=1)[None, :] - 2 * xy @ centers.T)
    if kind == "hard":
        z = np.zeros((len(xy), len(centers)), np.float64)
        z[np.arange(len(xy)), np.argmin(d2, axis=1)] = 1.0
        return z
    z = np.exp(-d2 / (2 * scale * scale))
    return z / np.maximum(z.sum(axis=1, keepdims=True), np.finfo(float).tiny)


def _ridge_fit_predict(A, y, B, lam):
    # Center and scale predictors from training only; intercept is training mean.
    mu = A.mean(axis=0)
    sd = A.std(axis=0)
    sd[sd < 1e-10] = 1.0
    az = (A - mu) / sd
    bz = (B - mu) / sd
    ym = y.mean(axis=0)
    yc = y - ym
    gram = az.T @ az
    rhs = az.T @ yc
    coef = np.linalg.solve(gram + lam * np.eye(gram.shape[0]), rhs)
    edf = float(np.trace(np.linalg.solve(gram + lam * np.eye(gram.shape[0]), gram)))
    return ym + bz @ coef, edf


def _m4_fit_predict(Ztr, Zev, cat_train, cat_eval, y_train, lam):
    """Joint additive spatial + official-category ridge fit; unseen type gets mean effect."""
    levels = np.unique(cat_train)
    effects = levels[1:]
    def raw_effects(cats):
        return np.column_stack([(cats == c).astype(np.float64) for c in effects]) if len(effects) else np.empty((len(cats), 0), np.float64)
    # Train-only scaling of spatial coordinates/features. Category effects remain
    # interpretable one-hot columns and are unpenalized in the fixed effects.
    zm = Ztr.mean(axis=0); zs = Ztr.std(axis=0); zs[zs < 1e-10] = 1.0
    Z1, Z2 = (Ztr-zm)/zs, (Zev-zm)/zs
    raw_train = raw_effects(cat_train)
    prevalence = raw_train.mean(axis=0)
    train_effect = raw_train - prevalence
    raw_eval = raw_effects(cat_eval)
    known_eval = np.isin(cat_eval, levels)
    eval_effect = raw_eval - prevalence
    # An unseen label receives zero centered categorical effect, which is the
    # training-prevalence weighted effect; its continuous field contribution stays.
    eval_effect[~known_eval] = 0.0
    A = np.column_stack((np.ones(len(Z1)), Z1, train_effect))
    B = np.column_stack((np.ones(len(Z2)), Z2, eval_effect))
    gram = A.T @ A
    penalty = np.diag(np.r_[0.0, np.full(Z1.shape[1], lam), np.zeros(A.shape[1]-Z1.shape[1]-1)])
    system = gram + penalty
    coef = np.linalg.solve(system, A.T @ y_train)
    edf = float(np.trace(np.linalg.solve(system, gram)))
    unseen = int(np.count_nonzero(~np.isin(cat_eval, levels)))
    return B @ coef, edf, unseen


def fit_predict(model: str, xy_train, y_train, cat_train, xy_eval, cat_eval, capacity=16, ridge=1.0, seed=0):
    """Fit a named comparator. All preprocessing, centers, and means use training rows only."""
    y_train = np.asarray(y_train, np.float64)
    ymean = y_train.mean(axis=0)
    if model == "M0":
        return np.broadcast_to(ymean, (len(xy_eval), y_train.shape[1])).copy(), 1.0, 0
    if model == "M1":
        cats = np.unique(cat_train)
        means = {c: y_train[cat_train == c].mean(axis=0) for c in cats}
        out = np.vstack([means.get(c, ymean) for c in cat_eval])
        return out, float(len(cats)), int(sum(c not in means for c in cat_eval))
    if model not in {"M2", "M3", "M4"}:
        raise ValueError(f"unknown model {model}")
    centers = _centers(xy_train, capacity, seed)
    # A fold-derived bandwidth makes this a training-only coordinate transform.
    nearest = np.sqrt(np.min(np.maximum(0, np.sum(xy_train**2, axis=1)[:, None] + np.sum(centers**2, axis=1)[None, :] - 2*xy_train@centers.T), axis=1))
    bandwidth = max(float(np.median(nearest)) * 1.5, 1.0)
    kind = "hard" if model == "M2" else "soft"
    Ztr = _features(xy_train, centers, kind, bandwidth)
    Zev = _features(xy_eval, centers, kind, bandwidth)
    if model == "M2":
        # Training-only regional profiles; unseen coordinates map to nearest region.
        labels = np.argmax(Ztr, axis=1)
        means = np.vstack([y_train[labels == j].mean(axis=0) if np.any(labels == j) else ymean for j in range(capacity)])
        return means[np.argmax(Zev, axis=1)], float(np.count_nonzero(np.bincount(labels, minlength=capacity))), 0
    if model == "M4":
        pred, edf, unseen = _m4_fit_predict(Ztr, Zev, cat_train, cat_eval, y_train, ridge)
        return pred, edf, unseen
    pred, edf = _ridge_fit_predict(Ztr, y_train, Zev, ridge)
    return pred, edf + 1.0, 0


def mse(y, pred):
    value = float(np.mean((np.asarray(y, np.float64) - pred) ** 2))
    if not np.isfinite(value):
        raise ValueError("nonfinite prediction loss")
    return value


def score_outer(y, pred, test):
    # Eigenvalue-weighted 256-direction cell-profile MSE; not native geometry.
    return mse(y[test], pred)


def pooled_candidate_curve(candidate_grid, fold_loss_rows, expected_folds):
    """Aggregate one candidate across every complete inner fold before selection."""
    curve = []
    for key in candidate_grid:
        entries = fold_loss_rows.get(key, [])
        if len(entries) != expected_folds or any(n <= 0 for _, n in entries):
            raise ValueError(f"candidate lacks complete inner-fold support: {key}")
        if any(not np.isfinite(ss) or ss < 0 for ss, _ in entries):
            raise ValueError(f"nonfinite or negative candidate squared error: {key}")
        rows = sum(n for _, n in entries)
        loss = sum(ss for ss, _ in entries) / (rows * D)
        if not np.isfinite(loss):
            raise ValueError(f"nonfinite pooled candidate error: {key}")
        curve.append(dict(capacity=key[0], ridge=key[1], pooled_inner_mse=loss,
                          inner_cells=rows, complete_inner_folds=len(entries)))
    chosen = min(curve, key=lambda r: (r["pooled_inner_mse"], r["capacity"], -1 if r["ridge"] is None else r["ridge"]))
    return curve, (chosen["capacity"], chosen["ridge"])


def nested_benchmark(xy, y, categories, max_seconds=MAX_SECONDS):
    started = time.monotonic()
    blocks = block_ids(xy)
    candidates = [(k, lam) for k in CAPACITIES for lam in RIDGES]
    selected, scores, exposure = [], [], []
    for outer in range(OUTER_FOLDS):
        tr, te = buffered_masks(xy, blocks, outer)
        if min(tr.sum(), te.sum()) < 100:
            raise ValueError(f"outer fold {outer} has insufficient finite support")
        fold_loss_rows = {m: {} for m in ("M2", "M3", "M4")}
        candidate_grid = {"M2": [(k, None) for k in CAPACITIES],
                          "M3": [(k, lam) for k in CAPACITIES for lam in RIDGES],
                          "M4": [(k, lam) for k in CAPACITIES for lam in RIDGES]}
        inner_populations = []
        for inner in range(INNER_FOLDS):
            itr, iva = inner_masks(xy, tr, inner)
            if min(len(itr), len(iva)) < 100:
                raise ValueError(f"incomplete inner fold outer={outer} inner={inner}: train={len(itr)} validation={len(iva)}")
            inner_populations.append(dict(inner_fold=inner, train_cells=len(itr), validation_cells=len(iva)))
            for model in ("M2", "M3", "M4"):
                for k, lam in candidate_grid[model]:
                    if time.monotonic() - started > max_seconds:
                        raise TimeoutError("complete nested operation exceeded 25-minute budget")
                    # Shared coordinates and seed guarantee identical training-only
                    # center support for M2 hard and M3 soft at each capacity.
                    p, _, _ = fit_predict(model, xy[itr], y[itr], categories[itr], xy[iva], categories[iva], k, 0.0 if lam is None else lam, seed=outer*1000+inner*100+k)
                    loss_sum = float(np.sum((np.asarray(y[iva], np.float64) - p) ** 2, dtype=np.float64))
                    key = (k, lam)
                    fold_loss_rows[model].setdefault(key, []).append((loss_sum, len(iva)))
        curves = {}
        outer_specs = {}
        for model in ("M2", "M3", "M4"):
            rows, chosen_spec = pooled_candidate_curve(candidate_grid[model], fold_loss_rows[model], INNER_FOLDS)
            curves[model] = rows
            outer_specs[model] = chosen_spec
        preds = {}
        p0, edf0, _ = fit_predict("M0", xy[tr], y[tr], categories[tr], xy[te], categories[te])
        p1, edf1, unseen1 = fit_predict("M1", xy[tr], y[tr], categories[tr], xy[te], categories[te])
        preds.update(M0=(p0, edf0, 0), M1=(p1, edf1, unseen1))
        for m, (k, lam) in outer_specs.items():
            preds[m] = fit_predict(m, xy[tr], y[tr], categories[tr], xy[te], categories[te], k, 0.0 if lam is None else lam, seed=outer*1000+900+k)
        for model, (pred, edf, unseen) in preds.items():
            scores.append(dict(outer_fold=outer, model=model, mse=score_outer(y, pred, te), test_cells=int(te.sum()), train_cells=int(tr.sum())))
            policy = {"M0": "training-population mean", "M1": "unseen official category maps to training-population mean",
                      "M2": "unseen coordinate maps to nearest training-only hard region",
                      "M3": "continuous normalized RBF basis evaluated at held-out coordinates",
                      "M4": "unseen official category gets prevalence-weighted training category effect; continuous field retained"}[model]
            exposure.append(dict(outer_fold=outer, model=model, effective_dimension=float(edf), unseen_category_cells=int(unseen),
                                 unseen_category_policy=policy,
                                 category_effect_reference="prevalence-centered" if model == "M4" else None,
                                 capacity=outer_specs.get(model, (None, None))[0], ridge=outer_specs.get(model, (None, None))[1]))
        selected.append(dict(outer_fold=outer, inner_populations=inner_populations,
                             inner_capacity_curves=curves,
                             inner_selected={k: list(v) for k, v in outer_specs.items()}))
    return dict(scores=scores, selected=selected, effective_dimension=exposure,
                elapsed_seconds=time.monotonic()-started,
                complete=len(scores) == OUTER_FOLDS * 5 and len(selected) == OUTER_FOLDS,
                status="development_only_prior_global_fit_exposure")


def load_inputs(fields: Path, membership: Path):
    # Called only after exact admission. Preserve source precision; transform to float64.
    import type_variance_complete as tv
    mb = np.load(membership, allow_pickle=True)
    count = np.load(fields / "count.npy", mmap_mode="r")
    sums = np.load(fields / "sums.npy", mmap_mode="r")
    lattice = np.load(fields / "lattice.npz", allow_pickle=True)
    bits = mb["cell_bits"]
    cats = [str(x) for x in mb["categories"].tolist()]
    if count.shape != (H*W,) or sums.shape != (H*W, D) or len(bits) != H*W:
        raise ValueError("source array shapes differ from the admitted 228x351x256 schema")
    if count.dtype != np.dtype("float64") or sums.dtype != np.dtype("float32") or bits.dtype != np.dtype("uint64"):
        raise ValueError("source dtypes differ from the accepted STL receipt")
    if not cats or len(cats) > 63 or len(set(cats)) != len(cats):
        raise ValueError("official categories must be unique and fit membership bits 0..62")
    if not np.isfinite(count).all() or np.any(count < 0) or np.any(count != np.floor(count)):
        raise ValueError("count must contain finite nonnegative integer-valued entries")
    eigenvalues = np.asarray(lattice["eigenvalues"])
    if eigenvalues.shape != (D,) or eigenvalues.dtype != np.dtype("float64") or not np.isfinite(eigenvalues).all():
        raise ValueError("exactly 256 finite float64 eigenvalues are required")
    if int(mb["H"]) != H or int(mb["W"]) != W or (int(lattice["H"]), int(lattice["W"]), int(lattice["E0"]), int(lattice["N0"])) != (H,W,E0,N0):
        raise ValueError("source lattice differs from admitted schema")
    membership_bits = np.stack([((bits >> np.uint64(k)) & 1).astype(bool) for k in range(len(cats))], axis=1)
    covered = ((bits >> np.uint64(63)) & 1).astype(bool)
    valid = (np.asarray(count) >= tv.MIN_IMAGES) & covered & (membership_bits.sum(axis=1) == 1)
    valid &= np.isfinite(np.asarray(sums)).all(axis=1)
    ix = np.flatnonzero(valid)
    y = np.asarray(sums[ix], dtype=np.float64) / np.asarray(count[ix], dtype=np.float64)[:, None]
    y *= np.sqrt(np.maximum(eigenvalues, 0))[None, :]
    labels = np.argmax(membership_bits[ix], axis=1)
    rows, cols = np.divmod(ix, W)
    xy = np.column_stack((E0 + cols + .5, N0 + rows + .5)).astype(np.float64)
    return xy, y, labels, cats, dict(total_cells=H*W, included_cells=len(ix), excluded_cells=int(H*W-len(ix)), directions=D, categories=len(cats), source_feature="released unsmoothed 1-km cell means multiplied by sqrt(max(eigenvalue,0)) across256 directions", metric="mean squared error in the eigenvalue-weighted explanatory subspace, equal cell weights; not native feature error", fit_exposure="global prior exposure; development/runtime only")


def atomic_json(path: Path, obj):
    encoded = json.dumps(obj, indent=2, allow_nan=False) + "\n"
    if len(encoded.encode()) > OUTPUT_CAP:
        raise ValueError("aggregate output exceeds 16 MiB cap")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(encoded)
    os.replace(tmp, path)


class _LimitExceeded(RuntimeError):
    pass


class _RuntimeGuard:
    """Cooperative stop guard for process caps and shared resource reserves."""
    def __init__(self, output, seconds=MAX_SECONDS):
        self.output = Path(output); self.deadline = time.monotonic() + seconds
        self.stop = threading.Event(); self.thread = None; self.old = None
    def _handler(self, *_):
        raise _LimitExceeded("process cap or shared RAM/disk reserve exceeded")
    def _poll(self):
        while not self.stop.wait(0.5):
            if time.monotonic() > self.deadline:
                os.kill(os.getpid(), signal.SIGUSR1); return
            try:
                status = Path("/proc/self/status").read_text()
                rss_kib = int(next(x.split()[1] for x in status.splitlines() if x.startswith("VmRSS:")))
                meminfo = Path("/proc/meminfo").read_text()
                available_kib = int(next(x.split()[1] for x in meminfo.splitlines() if x.startswith("MemAvailable:")))
                disk_free = shutil.disk_usage(self.output).free
                output_bytes = sum(p.stat().st_size for p in self.output.iterdir() if p.is_file())
            except (OSError, StopIteration, ValueError):
                os.kill(os.getpid(), signal.SIGUSR1); return
            if (rss_kib * 1024 > RSS_CAP or output_bytes > OUTPUT_CAP
                    or available_kib * 1024 < RUNNING_AVAILABLE_RAM_FLOOR
                    or disk_free < FREE_DISK_FLOOR):
                os.kill(os.getpid(), signal.SIGUSR1); return
    def __enter__(self):
        self.old = signal.signal(signal.SIGUSR1, self._handler)
        self.thread = threading.Thread(target=self._poll, daemon=True); self.thread.start()
        return self
    def __exit__(self, *_):
        self.stop.set(); self.thread.join(timeout=2); signal.signal(signal.SIGUSR1, self.old)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fields", type=Path, default=DEFAULT_FIELDS)
    p.add_argument("--membership", type=Path, default=DEFAULT_MEMBERSHIP)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--run", action="store_true", help="read actual target values and execute the finite benchmark")
    p.add_argument("--admit", help="exact root admission token; required with --run")
    p.add_argument("--plan", action="store_true", help="print fixed operation and cost envelope without opening outcomes")
    a = p.parse_args(argv)
    plan = dict(version="e3_finite_feasibility_v1", exact_inputs=[str(a.fields/"count.npy"), str(a.fields/"sums.npy"), str(a.fields/"lattice.npz"), str(a.membership)], grid=[H,W], target_dimensions=D, folds=dict(outer=OUTER_FOLDS,inner=INNER_FOLDS,block_km=BLOCK,buffer_km=BUFFER_KM), candidates=dict(M2_capacities=list(CAPACITIES),M3_M4_capacities=list(CAPACITIES),M3_M4_ridge=list(RIDGES)), methods=["M0 mean","M1 training-only official-category means","M2 training-only coordinate hard regions","M3 training-only continuous RBF field","M4 joint continuous field plus official-category effects"], output=str(a.out), safety="prior globally fit target; development/runtime qualification only; no scientific E3 claim", capacity_limitation="M1 uses every observed official type (up to 39); M2 uses 8/16/32 regions and M3/M4 8/16/32 basis centers. These are finite runtime candidates, not a balanced scientific capacity match; M4 total effective dimension may exceed M1.", forecast=dict(max_wall_seconds=MAX_SECONDS,entry_available_ram_gib=28,peak_rss_ceiling_gib=4,read_cap_bytes=READ_CAP,source_files_total_bytes=228706206,read_upper_bound_bytes=914824824,max_output_bytes=OUTPUT_CAP,complete_fold_work="3 outer x 2 complete inner folds; 3 M2 capacities and 6 M3/M4 candidates evaluated on both inner folds, then 15 outer fits; exact cKDTree spatial buffers; no all-pairs matrices"))
    if a.plan or not a.run:
        print(json.dumps(plan, indent=2))
        return 0
    if a.admit != ADMISSION:
        raise SystemExit("actual target read denied: exact root admission token required")
    a.out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    paths = (a.fields/"count.npy", a.fields/"sums.npy", a.fields/"lattice.npz", a.membership)
    for p in paths:
        if p.is_symlink() or not p.is_file() or p.stat().st_size != EXPECTED_SIZES[p.name]:
            raise SystemExit(f"actual target read denied: source file identity/size differs for {p.name}")
    before_stats = {p.name if p.name != "membership.npz" else "membership.npz": dict(bytes=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns, inode=p.stat().st_ino) for p in paths}
    read_upper = 4 * sum(x["bytes"] for x in before_stats.values())
    if read_upper > READ_CAP:
        raise SystemExit("actual target read denied: conservative full-operation read forecast exceeds 2 GiB")
    with _RuntimeGuard(a.out):
        prehash = {p.name: digest_file(p) for p in paths}
        if prehash != EXPECTED_SHA256:
            raise SystemExit("actual target read denied: source bytes do not match accepted STL receipt hashes")
        xy,y,cats,names,pop = load_inputs(a.fields,a.membership)
        result = nested_benchmark(xy,y,cats)
        posthash = {p.name: digest_file(p) for p in paths}
        after_stats = {p.name: dict(bytes=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns, inode=p.stat().st_ino) for p in paths}
        if posthash != prehash or after_stats != before_stats:
            raise RuntimeError("source changed during benchmark; refusing result publication")
        internal_seconds = time.monotonic()-started
        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        measured_within_caps = internal_seconds <= MAX_SECONDS and peak_rss <= RSS_CAP
        if not result["complete"] or not measured_within_caps:
            raise RuntimeError("incomplete folds or measured runtime/RSS cap exceeded")
        result.update(population=pop, source_sha256=prehash, source_stats_before=before_stats,
                      source_stats_after=after_stats, internal_seconds_excluding_imports_final_output=internal_seconds,
                      peak_rss_bytes=peak_rss,
                      implementation_sha256=digest_file(Path(__file__)),
                      population_helper_sha256=digest_file(Path(__file__).with_name("type_variance_complete.py")),
                      official_category_labels=names,
                      output_semantics="complete finite folds on prior globally exposed targets; development performance/runtime qualification only, not independent E3 evidence",
                      budgets=dict(wall_cap_seconds=MAX_SECONDS,rss_cap_bytes=RSS_CAP,output_cap_bytes=OUTPUT_CAP,
                                   running_available_ram_floor_bytes=RUNNING_AVAILABLE_RAM_FLOOR,
                                   free_destination_disk_floor_bytes=FREE_DISK_FLOOR,
                                   read_cap_bytes=READ_CAP,source_read_upper_bound_bytes=read_upper,
                                   measured_internal_runtime_and_rss_within_budget=measured_within_caps,
                                   logical_read_scope="conservative forecast, not a runtime disk-byte measurement",
                                   explicit_source_hash_bytes=2*sum(EXPECTED_SIZES.values()),
                                   complete_process_timing="external launcher_time.txt includes imports and final output"))
        atomic_json(a.out/"result.json", result)
    print(json.dumps({"complete":result["complete"],"output":str(a.out/"result.json"),"internal_seconds":internal_seconds}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
