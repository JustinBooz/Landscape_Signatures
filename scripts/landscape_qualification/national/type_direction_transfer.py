#!/usr/bin/env python3
"""Finite, descriptive spatial transfer diagnostic for within-type directions.

The released target has prior global fit exposure. Results are a partial E1
diagnostic only: no acquisition balance, campaign replication, or matched
arbitrary-partition null is available here. Actual reads require root admission.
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
import threading
import time

import numpy as np

try:  # package import in tests; direct-file import in the gated command
    from . import e3_feasibility_benchmark as e3
except ImportError:  # pragma: no cover - exercised by direct script launch
    import e3_feasibility_benchmark as e3

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FIELDS = e3.DEFAULT_FIELDS
DEFAULT_MEMBERSHIP = e3.DEFAULT_MEMBERSHIP
DEFAULT_OUT = Path("/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/e1_spatial_transfer_20261228")
RANKS = (1, 4, 16, 64)
BLOCK = e3.BLOCK
OUTER_FOLDS = e3.OUTER_FOLDS
BUFFER_KM = e3.BUFFER_KM
ADMISSION = "E1_SPATIAL_TRANSFER_DEVELOPMENT_ONLY_PRIOR_EXPOSURE_ACCEPTED"
MAX_SECONDS = 120
CPU_CAP_SECONDS = 110
RSS_CAP = 2 << 30
OUTPUT_CAP = 16 << 20
READ_CAP = 2 << 30
RUNNING_AVAILABLE_RAM_FLOOR = 24 << 30
FREE_DISK_FLOOR = 40 << 30
EXPECTED_SIZES = e3.EXPECTED_SIZES
EXPECTED_SHA256 = e3.EXPECTED_SHA256


def digest_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def block_coordinates(xy: np.ndarray) -> np.ndarray:
    """Return distinct 20-km lattice coordinates, using E3's fixed origin."""
    xy = np.asarray(xy, dtype=np.float64)
    gx = np.floor((xy[:, 0] - e3.E0) / BLOCK).astype(np.int64)
    gy = np.floor((xy[:, 1] - e3.N0) / BLOCK).astype(np.int64)
    return np.column_stack((gx, gy))


def _numerical_rank(singular_values: np.ndarray, shape: tuple[int, int]) -> tuple[int, float]:
    if not len(singular_values) or singular_values[0] == 0:
        return 0, 0.0
    tol = np.finfo(np.float64).eps * max(shape) * float(singular_values[0])
    return int(np.count_nonzero(singular_values > tol)), float(tol)


def _basis(train: np.ndarray, k: int = 64):
    """PCA row-space basis after centering on the supplied training rows."""
    x = np.asarray(train, dtype=np.float64)
    mu = x.mean(axis=0, dtype=np.float64)
    centered = x - mu
    # SVD avoids squaring the condition number of covariance eigendecomposition.
    _, singular, vh = np.linalg.svd(centered, full_matrices=False)
    rank, tol = _numerical_rank(singular, centered.shape)
    # Keep every available direction up to k. Lower ranks may be supported even
    # when the requested maximum rank is numerically unavailable.
    return vh[:min(k, len(vh))].T.copy(), mu, dict(numerical_rank=rank, rank_tolerance=tol)


def _energy(test: np.ndarray, mean: np.ndarray, basis: np.ndarray) -> float:
    """Projection energy L/P in the training-derived basis."""
    centered = np.asarray(test, dtype=np.float64) - mean
    projected = centered @ basis
    return float(np.sum(projected * projected, dtype=np.float64))


def _residual_energy(test: np.ndarray, mean: np.ndarray, basis: np.ndarray) -> float:
    centered = np.asarray(test, dtype=np.float64) - mean
    residual = centered - (centered @ basis) @ basis.T
    return float(np.sum(residual * residual, dtype=np.float64))


def _support_reason(ntrain, ntest, train_blocks, test_blocks, rank, k):
    reasons = []
    if ntrain < k + 1: reasons.append("training_rows_lt_rank_plus_one")
    if ntest < 2: reasons.append("test_rows_lt_two")
    if train_blocks < 2: reasons.append("training_has_lt_two_20km_blocks")
    if test_blocks < 2: reasons.append("test_has_lt_two_20km_blocks")
    if rank is not None and rank < k: reasons.append("numerical_rank_below_requested_rank")
    return reasons


def aggregate_energy(rows, categories, folds=OUTER_FOLDS):
    """Pool energies before ratios; expose partial and complete-fold equal-type views."""
    local = sum(r["numerator_local"] for r in rows)
    pooled = sum(r["numerator_pooled"] for r in rows)
    denom = sum(r["denominator"] for r in rows)
    by_fold = []
    for fold in range(folds):
        fr = [r for r in rows if r["fold"] == fold]
        by_fold.append(dict(fold=fold, supported_types=len(fr),
            numerator_local=sum(r["numerator_local"] for r in fr),
            numerator_pooled=sum(r["numerator_pooled"] for r in fr),
            denominator=sum(r["denominator"] for r in fr),
            equal_type_local_fraction=(float(np.mean([r["numerator_local"] / r["denominator"] for r in fr])) if fr else None),
            equal_type_pooled_fraction=(float(np.mean([r["numerator_pooled"] / r["denominator"] for r in fr])) if fr else None)))
    covered = [c for c in range(len(categories)) if any(r["category"] == c for r in rows)]
    complete = [c for c in covered if all(any(r["fold"] == f and r["category"] == c for r in rows) for f in range(folds))]
    def type_fraction(category, field):
        rr = [r for r in rows if r["category"] == category]
        return sum(r[field] for r in rr) / sum(r["denominator"] for r in rr)
    local_eq = np.mean([type_fraction(c, "numerator_local") for c in covered]) if covered else None
    pooled_eq = np.mean([type_fraction(c, "numerator_pooled") for c in covered]) if covered else None
    local_complete = np.mean([type_fraction(c, "numerator_local") for c in complete]) if complete else None
    pooled_complete = np.mean([type_fraction(c, "numerator_pooled") for c in complete]) if complete else None
    return dict(supported_type_fold_pairs=len(rows), pooled_local_fraction=local/denom if denom else None,
        pooled_national_fraction=pooled/denom if denom else None,
        pooled_local_minus_pooled_fraction=(local-pooled)/denom if denom else None,
        pooled_local_minus_pooled_energy=local-pooled, pooled_test_energy=denom,
        equal_type_supported_local_fraction=None if local_eq is None else float(local_eq),
        equal_type_supported_pooled_fraction=None if pooled_eq is None else float(pooled_eq),
        equal_type_supported_local_minus_pooled_fraction=None if local_eq is None else float(local_eq-pooled_eq),
        equal_type_supported_count=len(covered), equal_type_coverage_by_type={
            str(c): sum(any(r["fold"] == f and r["category"] == c for r in rows) for f in range(folds)) for c in covered},
        equal_type_complete_all_folds_local_fraction=None if local_complete is None else float(local_complete),
        equal_type_complete_all_folds_pooled_fraction=None if pooled_complete is None else float(pooled_complete),
        equal_type_complete_all_folds_local_minus_pooled_fraction=None if local_complete is None else float(local_complete-pooled_complete),
        equal_type_complete_all_folds_count=len(complete), fold_sums=by_fold,
        equal_type_rule="per type, pool supported folds' projection-energy numerators and denominators then average type fractions equally; report coverage; complete-all-folds sensitivity is separately reported")


def _type_fold_result(xy, y, labels, tr, te, category, k, fold, fitted=None):
    itrain = tr & (labels == category)
    itest = te & (labels == category)
    ntr, nte = int(itrain.sum()), int(itest.sum())
    bt = len(np.unique(block_coordinates(xy[itrain]), axis=0)) if ntr else 0
    be = len(np.unique(block_coordinates(xy[itest]), axis=0)) if nte else 0
    if fitted is None:
        local_basis, local_mean, local_meta = _basis(y[itrain], k) if ntr else (None, None, {"numerical_rank": 0, "rank_tolerance": 0.0})
    else:
        full_basis, local_mean, local_meta = fitted
        local_basis = full_basis[:, :k] if local_meta["numerical_rank"] >= k else None
    reason = _support_reason(ntr, nte, bt, be, local_meta["numerical_rank"], k)
    # Pooled rank/support is separately declared; the local comparison is only
    # admitted when both bases support the exact same type test rows.
    base = dict(fold=int(fold), category=int(category), rank=k,
                train_cells=ntr, test_cells=nte, train_blocks=bt, test_blocks=be,
                local_numerical_rank=local_meta["numerical_rank"],
                local_rank_tolerance=local_meta["rank_tolerance"],
                all_test_cells=nte, supported_test_cells=0)
    if reason:
        return dict(**base, supported=False, reason=reason)
    base["supported_test_cells"] = nte
    return dict(**base, supported=True,
                total_test_energy=float(np.sum((y[itest] - local_mean) ** 2, dtype=np.float64)),
                local_projection_energy=_energy(y[itest], local_mean, local_basis),
                local_residual_energy=_residual_energy(y[itest], local_mean, local_basis))


def transfer_diagnostic(xy, y, labels, categories, *, ranks=RANKS):
    """Evaluate local and pooled PCA on identical buffered held-out type rows."""
    xy = np.asarray(xy, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if y.ndim != 2 or y.shape[1] != e3.D or len(y) != len(labels) or len(y) != len(xy):
        raise ValueError("xy, 256-direction target, and labels must align")
    if not np.isfinite(y).all() or not np.isfinite(xy).all():
        raise ValueError("target and coordinates must be finite")
    if tuple(ranks) != RANKS:
        raise ValueError("all frozen ranks (1,4,16,64) must be reported")
    blocks = e3.block_ids(xy)
    fold_rows, records = [], []
    for fold in range(OUTER_FOLDS):
        tr, te = e3.buffered_masks(xy, blocks, fold, BUFFER_KM)
        pooled_records = {}
        pooled_fit = _basis(y[tr], max(RANKS)) if tr.sum() else (None, None, {"numerical_rank": 0, "rank_tolerance": 0.0})
        for k in RANKS:
            full_pb, pm, pmeta = pooled_fit
            pb = full_pb[:, :k] if pmeta["numerical_rank"] >= k else None
            p_reason = _support_reason(int(tr.sum()), int(te.sum()),
                                       len(np.unique(block_coordinates(xy[tr]), axis=0)),
                                       len(np.unique(block_coordinates(xy[te]), axis=0)),
                                       pmeta["numerical_rank"], k)
            pooled_records[k] = (pb, pm, pmeta, p_reason)
        for category in range(len(categories)):
            category_train = tr & (labels == category)
            local_fit = _basis(y[category_train], max(RANKS)) if category_train.sum() else (None, None, {"numerical_rank": 0, "rank_tolerance": 0.0})
            for k in RANKS:
                rec = _type_fold_result(xy, y, labels, tr, te, category, k, fold, local_fit)
                pb, pm, pmeta, p_reason = pooled_records[k]
                rec["pooled_numerical_rank"] = pmeta["numerical_rank"]
                rec["pooled_rank_tolerance"] = pmeta["rank_tolerance"]
                rec["pooled_support_reason"] = p_reason
                if rec["supported"] and not p_reason:
                    use = te & (labels == category)
                    # Identical held-out type-training mean for both projections.
                    type_mean = local_fit[1]
                    rec["pooled_projection_energy"] = _energy(y[use], type_mean, pb)
                    rec["pooled_residual_energy"] = _residual_energy(y[use], type_mean, pb)
                    rec["local_fraction"] = rec["local_projection_energy"] / rec["total_test_energy"] if rec["total_test_energy"] else None
                    rec["pooled_fraction"] = rec["pooled_projection_energy"] / rec["total_test_energy"] if rec["total_test_energy"] else None
                    rec["local_minus_pooled_energy"] = rec["local_projection_energy"] - rec["pooled_projection_energy"]
                    rec["local_minus_pooled_fraction"] = rec["local_minus_pooled_energy"] / rec["total_test_energy"] if rec["total_test_energy"] else None
                    rec["supported"] = rec["total_test_energy"] > 0
                    if not rec["supported"]:
                        rec["reason"] = ["zero_test_energy"]
                        rec["supported_test_cells"] = 0
                    if rec["supported"]:
                        block_rows = []
                        bcoords = block_coordinates(xy[use])
                        for coord in np.unique(bcoords, axis=0):
                            mask = np.all(bcoords == coord, axis=1)
                            yy = y[use][mask]
                            block_rows.append(dict(block_x=int(coord[0]), block_y=int(coord[1]),
                                test_cells=int(mask.sum()),
                                test_energy=float(np.sum((yy-type_mean)**2, dtype=np.float64)),
                                local_projection_energy=_energy(yy, type_mean, local_fit[0][:,:k]),
                                pooled_projection_energy=_energy(yy, type_mean, pb)))
                        rec["test_block_energy_sums"] = block_rows
                elif rec["supported"]:
                    rec["supported"] = False
                    rec["supported_test_cells"] = 0
                    rec["reason"] = ["pooled_basis_unsupported"] + list(p_reason)
                records.append(rec)
                if rec["supported"]:
                    fold_rows.append(dict(fold=fold, category=int(category), rank=k,
                                          numerator_local=rec["local_projection_energy"], numerator_pooled=rec["pooled_projection_energy"],
                                          denominator=rec["total_test_energy"], test_cells=rec["test_cells"]))
    aggregates = []
    for k in RANKS:
        rows = [r for r in fold_rows if r["rank"] == k]
        aggregates.append(dict(rank=k, **aggregate_energy(rows, categories)))
    return dict(status="partial_E1_descriptive_diagnostic_prior_globally_fit_target",
                no_inference="No p-value or confidence claim; no acquisition balance, campaign replication, or spatially matched arbitrary-partition null.",
                ranks=list(RANKS), folds=fold_rows, type_fold_rank_records=records, aggregates=aggregates)


class _LimitExceeded(RuntimeError):
    pass


class _RuntimeGuard:
    def __init__(self, output, seconds=MAX_SECONDS):
        self.output = Path(output); self.deadline = time.monotonic() + seconds
        self.stop = threading.Event(); self.thread = None; self.old = None
    def _handler(self, *_):
        raise _LimitExceeded("process cap or shared RAM/disk reserve exceeded")
    def _poll(self):
        while not self.stop.wait(.5):
            if time.monotonic() > self.deadline:
                os.kill(os.getpid(), signal.SIGUSR1); return
            try:
                status = Path("/proc/self/status").read_text()
                rss = int(next(x.split()[1] for x in status.splitlines() if x.startswith("VmRSS:"))) * 1024
                available = int(next(x.split()[1] for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable:"))) * 1024
                free = shutil.disk_usage(self.output).free
                out = sum(p.stat().st_size for p in self.output.iterdir() if p.is_file())
            except (OSError, StopIteration, ValueError):
                os.kill(os.getpid(), signal.SIGUSR1); return
            if rss > RSS_CAP or available < RUNNING_AVAILABLE_RAM_FLOOR or free < FREE_DISK_FLOOR or out > OUTPUT_CAP:
                os.kill(os.getpid(), signal.SIGUSR1); return
    def __enter__(self):
        self.old = signal.signal(signal.SIGUSR1, self._handler)
        self.thread = threading.Thread(target=self._poll, daemon=True); self.thread.start(); return self
    def __exit__(self, *_):
        self.stop.set(); self.thread.join(timeout=2); signal.signal(signal.SIGUSR1, self.old)


def atomic_json(path, obj):
    data = json.dumps(obj, indent=2, allow_nan=False) + "\n"
    if len(data.encode()) > OUTPUT_CAP: raise ValueError("aggregate output exceeds 16 MiB cap")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(data); os.replace(tmp, path)


def available_ram_bytes():
    line = next(x for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable:"))
    return int(line.split()[1]) * 1024


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fields", type=Path, default=DEFAULT_FIELDS)
    p.add_argument("--membership", type=Path, default=DEFAULT_MEMBERSHIP)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--run", action="store_true", help="read target values and execute; disabled by default")
    p.add_argument("--admit", help="exact root admission token; required with --run")
    p.add_argument("--plan", action="store_true", help="print finite operation plan without opening outcomes")
    a = p.parse_args(argv)
    paths = (a.fields/"count.npy", a.fields/"sums.npy", a.fields/"lattice.npz", a.membership)
    plan = dict(version="e1_spatial_transfer_v1", question="Do within-STL-type directions learned in one geographic subset explain held-out within-type variation better than pooled-national directions?",
        population="E3 loader population: 23,991 1-km cells, 39 exclusive STL types, 256 eigenvalue-weighted released directions (subject to exact source receipt validation)",
        source_paths=[str(x) for x in paths], source_sha256=EXPECTED_SHA256,
        folds=dict(outer=OUTER_FOLDS, block_km=BLOCK, exact_buffer_km=BUFFER_KM, reuse="e3.block_ids and e3.buffered_masks"), ranks=list(RANKS),
        procedure="type PCA centered by that type's training mean; pooled PCA centered by all outer training rows' national mean; both project identical held-out type rows centered by the type training mean; no held-out centering",
        support="ntrain>=k+1, ntest>=2, >=2 distinct 20-km block coordinates in train and test, numerical rank>=k for both bases; every unsupported type/fold/rank retained with reason",
        aggregation="ratio of summed projection energies over summed test squared energy on identical supported cells; equal-type sensitivity pools each type across supported folds then averages equally, with a separate complete-three-fold sensitivity",
        limitations="prior globally fit target; descriptive partial E1 diagnostic only; no acquisition balance, campaign replication, or spatially matched arbitrary-partition null; no p-value or confidence claim",
        forecast=dict(max_wall_seconds=MAX_SECONDS, cpu_seconds=CPU_CAP_SECONDS, peak_rss_bytes=RSS_CAP,
          source_bytes_total=sum(EXPECTED_SIZES.values()), named_reads_upper_bound_bytes=min(READ_CAP,4*sum(EXPECTED_SIZES.values())),
          output_cap_bytes=OUTPUT_CAP, entry_available_ram_gib=28, running_available_ram_floor_gib=24,
          free_destination_disk_floor_gib=40, folds="3 outer folds x 39 types x 4 ranks, each local basis and pooled basis; 468 type/fold/rank records; SVD no N×N matrix",
          cpu_vs_wall_note="110 CPU-second cap is intentionally below the 120-second wall cap; eight BLAS threads are enforced and may consume the CPU budget faster than wall time",
          forecast_quality="finite target and output loads with exact source hashes; runtime under 120 seconds is not established without a measurement; child deadline is enforced"), output=str(a.out), actual_reads_enabled_by_default=False)
    if a.plan or not a.run:
        print(json.dumps(plan, indent=2)); return 0
    if a.admit != ADMISSION: raise SystemExit("actual target read denied: exact root admission token required")
    if a.out.exists(): raise SystemExit("refusing output overwrite")
    if available_ram_bytes() < (28 << 30):
        raise SystemExit("actual target read denied: 28 GiB entry RAM reserve is not available")
    a.out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    for path in paths:
        if path.is_symlink() or not path.is_file() or path.stat().st_size != EXPECTED_SIZES[path.name]:
            raise SystemExit(f"actual target read denied: source file identity/size differs for {path.name}")
    before = {str(path): dict(bytes=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns, inode=path.stat().st_ino) for path in paths}
    if 4*sum(x["bytes"] for x in before.values()) > READ_CAP:
        raise SystemExit("actual target read denied: conservative named-read forecast exceeds cap")
    os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "8"
    try:
        from threadpoolctl import threadpool_limits
    except ImportError as exc:
        raise SystemExit("actual target read denied: threadpoolctl is required to enforce eight BLAS threads") from exc
    resource.setrlimit(resource.RLIMIT_CPU, (CPU_CAP_SECONDS, CPU_CAP_SECONDS))
    with _RuntimeGuard(a.out), threadpool_limits(limits=8):
        pre = {path.name: digest_file(path) for path in paths}
        if pre != EXPECTED_SHA256: raise SystemExit("actual target read denied: source bytes differ from accepted STL receipt hashes")
        xy, y, labels, names, population = e3.load_inputs(a.fields, a.membership)
        result = transfer_diagnostic(xy, y, labels, names)
        post = {path.name: digest_file(path) for path in paths}
        after = {str(path): dict(bytes=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns, inode=path.stat().st_ino) for path in paths}
        if pre != post or before != after: raise RuntimeError("source changed during operation; refusing publication")
        elapsed = time.monotonic()-started
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        if elapsed > MAX_SECONDS or peak > RSS_CAP: raise RuntimeError("whole operation exceeded time or RSS cap")
        result.update(population=population, source_sha256=pre, source_stats_before=before, source_stats_after=after,
                      implementation_sha256=digest_file(Path(__file__)), e3_helper_sha256=digest_file(Path(e3.__file__)),
                      elapsed_seconds_including_load_and_hashes=elapsed, peak_rss_bytes=peak,
                      budgets=dict(wall_seconds=MAX_SECONDS,cpu_seconds=CPU_CAP_SECONDS,rss_bytes=RSS_CAP,
                        named_reads_upper_bound_bytes=4*sum(x["bytes"] for x in before.values()),output_bytes_cap=OUTPUT_CAP,
                        entry_available_ram_floor_bytes=28 << 30, running_available_ram_floor_bytes=RUNNING_AVAILABLE_RAM_FLOOR,free_disk_floor_bytes=FREE_DISK_FLOOR,
                        no_feature_reads_beyond_e3_released_summary_loader=True))
        atomic_json(a.out/"result.json", result)
        # Small bounded readback proves the published JSON is complete and valid.
        with (a.out/"result.json").open("rb") as f:
            published = json.load(f)
        if published.get("implementation_sha256") != result["implementation_sha256"]:
            raise RuntimeError("published output readback differs from the in-memory result")
    print(json.dumps(dict(complete=True, output=str(a.out/"result.json"), elapsed_seconds=elapsed, peak_rss_bytes=peak)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
