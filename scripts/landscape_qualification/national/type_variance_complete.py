#!/usr/bin/env python3
"""Complete mapped-type variance decomposition over released 1-km cell summaries.

This is a standalone, read-only consumer. It does not fit axes or read native
embeddings. Its exclusive mapped population is cells with >=20 images, finite
scores in all selected directions, covered by exactly one mapped category.
Unknown/uncovered and overlapping cells are counted and excluded explicitly.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FIELDS = ROOT / "graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/spatial_regions/fields"
DEFAULT_MEMBERSHIP_ROOT = ROOT / "graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/external_evidence"
R = 256
MIN_IMAGES = 20
CHUNK = 8192
TOL = 5e-11
GRID_H, GRID_W = 228, 351
GRID_E0_KM, GRID_N0_KM = 2483, 1072


def _weighted_sums(X: np.ndarray, labels: np.ndarray, weights: np.ndarray, categories: int):
    """Two-pass full-precision weighted total/between/within SS decomposition."""
    X = np.asarray(X, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    weights = np.asarray(weights, dtype=np.float64)
    if X.ndim != 2 or len(X) != len(labels) or len(X) != len(weights):
        raise ValueError("X, labels, and weights must align")
    if not np.isfinite(X).all() or not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("included observations and weights must be finite; weights must be positive")
    if len(labels) and (labels.min() < 0 or labels.max() >= categories):
        raise ValueError("included labels must identify one known category")
    sw = weights.sum(dtype=np.float64)
    if not len(X) or sw == 0:
        return {"n_cells": int(len(X)), "weight_sum": float(sw), "total_ss": 0.0,
                "between_ss": 0.0, "within_ss": 0.0, "identity_abs_error": 0.0,
                "identity_rel_error": 0.0, "within_share": None, "between_share": None,
                "zero_variance": True, "category_cells": [0] * categories}
    global_mean = np.sum(X * weights[:, None], axis=0, dtype=np.float64) / sw
    cat_w = np.bincount(labels, weights=weights, minlength=categories).astype(np.float64)
    cat_sums = np.zeros((categories, X.shape[1]), np.float64)
    np.add.at(cat_sums, labels, X * weights[:, None])
    cat_means = np.zeros_like(cat_sums)
    present = cat_w > 0
    cat_means[present] = cat_sums[present] / cat_w[present, None]
    total = np.sum(weights[:, None] * (X - global_mean) ** 2, dtype=np.float64)
    between = np.sum(cat_w[:, None] * (cat_means - global_mean) ** 2, dtype=np.float64)
    within = np.sum(weights[:, None] * (X - cat_means[labels]) ** 2, dtype=np.float64)
    err = abs(total - between - within)
    scale = max(abs(total), abs(between) + abs(within), np.finfo(np.float64).tiny)
    rel = err / scale
    if not np.isfinite(rel) or rel > TOL:
        raise ArithmeticError(f"variance identity failed: relative error {rel:.3g} > {TOL}")
    zero = total == 0.0
    return {"n_cells": int(len(X)), "weight_sum": float(sw), "total_ss": float(total),
            "between_ss": float(between), "within_ss": float(within),
            "identity_abs_error": float(err), "identity_rel_error": float(rel),
            "within_share": None if zero else float(within / total),
            "between_share": None if zero else float(between / total),
            "zero_variance": bool(zero), "category_cells": np.bincount(labels, minlength=categories).astype(int).tolist()}


def _stream_one(count, sums, bits, lambdas, categories, mode):
    """Compute exact population stats with bounded cell-by-direction chunk memory."""
    C = len(categories)
    sw = 0.0
    global_sum = np.zeros(R, np.float64)
    cat_w = np.zeros(C, np.float64)
    cat_sum = np.zeros((C, R), np.float64)
    included = overlap = unknown = finite_rejected = under_support = 0
    n = len(count)
    lam = np.asarray(lambdas[:R], dtype=np.float64)
    if lam.shape != (R,) or not np.isfinite(lam).all():
        raise ValueError("the first 256 eigenvalues must be present and finite")
    # Match the registered historical weighting recipe exactly.
    scale = np.sqrt(np.maximum(lam, 0.0))
    for start in range(0, n, CHUNK):
        stop = min(start + CHUNK, n)
        c = np.asarray(count[start:stop])
        b = np.asarray(bits[start:stop], dtype=np.uint64)
        supported = c >= MIN_IMAGES
        under_support += int((~supported).sum())
        covered = ((b >> np.uint64(63)) & np.uint64(1)).astype(bool)
        memb = np.stack([((b >> np.uint64(k)) & np.uint64(1)).astype(bool) for k in range(C)], axis=1)
        nmem = memb.sum(axis=1)
        finite = np.isfinite(np.asarray(sums[start:stop, :R])).all(axis=1)
        ok = supported & covered & (nmem == 1) & finite
        overlap += int((supported & covered & (nmem > 1)).sum())
        unknown += int((supported & (~covered | (nmem == 0))).sum())
        finite_rejected += int((supported & covered & (nmem == 1) & (~finite)).sum())
        if not ok.any():
            continue
        local = np.flatnonzero(ok) + start
        lab = np.argmax(memb[ok], axis=1).astype(np.int64)
        raw = np.asarray(sums[local, :R], dtype=np.float64) / np.asarray(count[local], dtype=np.float64)[:, None]
        X = raw * scale[None, :]
        w = np.ones(len(local), np.float64) if mode == "area" else np.asarray(count[local], dtype=np.float64)
        included += len(local)
        sw += w.sum(dtype=np.float64)
        global_sum += np.sum(X * w[:, None], axis=0, dtype=np.float64)
        cat_w += np.bincount(lab, weights=w, minlength=C)
        np.add.at(cat_sum, lab, X * w[:, None])
    if not included:
        return {"n_cells": 0, "weight_sum": 0.0, "total_ss": 0.0, "between_ss": 0.0, "within_ss": 0.0,
                "identity_abs_error": 0.0, "identity_rel_error": 0.0, "within_share": None,
                "between_share": None, "zero_variance": True, "category_cells": [0] * C,
                "excluded": {"overlap": overlap, "unknown_or_uncovered": unknown,
                             "nonfinite": finite_rejected, "under_20_images": under_support}}
    gm = global_sum / sw
    cm = np.zeros_like(cat_sum); present = cat_w > 0; cm[present] = cat_sum[present] / cat_w[present, None]
    if not np.isfinite(gm).all() or not np.isfinite(cm).all() or not np.isfinite(cat_w).all():
        raise ArithmeticError("non-finite weighted means or category denominators")
    total = between = within = 0.0
    cell_counts = np.zeros(C, np.int64)
    for start in range(0, n, CHUNK):
        stop = min(start + CHUNK, n)
        c = np.asarray(count[start:stop]); b = np.asarray(bits[start:stop], dtype=np.uint64)
        covered = ((b >> np.uint64(63)) & np.uint64(1)).astype(bool)
        memb = np.stack([((b >> np.uint64(k)) & np.uint64(1)).astype(bool) for k in range(C)], axis=1)
        nmem = memb.sum(axis=1)
        ok = (c >= MIN_IMAGES) & covered & (nmem == 1) & np.isfinite(np.asarray(sums[start:stop, :R])).all(axis=1)
        if not ok.any(): continue
        lab = np.argmax(memb[ok], axis=1).astype(np.int64)
        ix = np.flatnonzero(ok) + start
        raw = np.asarray(sums[ix, :R], dtype=np.float64) / np.asarray(count[ix], dtype=np.float64)[:, None]
        X = raw * scale[None, :]
        w = np.ones(len(ix), np.float64) if mode == "area" else np.asarray(count[ix], dtype=np.float64)
        total += float(np.sum(w[:, None] * (X - gm) ** 2, dtype=np.float64))
        within += float(np.sum(w[:, None] * (X - cm[lab]) ** 2, dtype=np.float64))
        cell_counts += np.bincount(lab, minlength=C)
    between = float(np.sum(cat_w[:, None] * (cm - gm) ** 2, dtype=np.float64))
    err = abs(total - between - within); denom = max(abs(total), abs(between) + abs(within), np.finfo(np.float64).tiny)
    rel = err / denom
    if not np.isfinite((sw, total, between, within, err, rel)).all():
        raise ArithmeticError("variance decomposition produced a non-finite sum or identity error")
    if rel > TOL: raise ArithmeticError(f"variance identity failed: relative error {rel:.3g} > {TOL}")
    if total > 0 and not np.isclose(between / total + within / total, 1.0, rtol=TOL, atol=TOL):
        raise ArithmeticError("variance shares do not close to one")
    zero = total == 0.0
    return {"n_cells": included, "weight_sum": float(sw), "total_ss": float(total), "between_ss": between,
            "within_ss": float(within), "identity_abs_error": float(err), "identity_rel_error": float(rel),
            "within_share": None if zero else float(within / total), "between_share": None if zero else float(between / total),
            "zero_variance": bool(zero), "category_cells": cell_counts.tolist(),
            "excluded": {"overlap": overlap, "unknown_or_uncovered": unknown,
                         "nonfinite": finite_rejected, "under_20_images": under_support}}


def calculate(fields: Path, membership: Path, layer: str):
    mb = np.load(membership, allow_pickle=True)
    cats = [str(x) for x in mb["categories"].tolist()]
    if not cats or len(cats) > 63 or len(set(cats)) != len(cats):
        raise ValueError("categories must be nonempty, unique, and fit bits 0..62 (bit 63 is coverage)")
    bits = mb["cell_bits"]
    if bits.dtype != np.dtype(np.uint64):
        raise ValueError(f"cell_bits must be uint64, found {bits.dtype}")
    H, W = int(mb["H"]), int(mb["W"])
    if (H, W) != (GRID_H, GRID_W):
        raise ValueError(f"membership grid {(H, W)} does not match release lattice {(GRID_H, GRID_W)}")
    if len(bits) != H * W: raise ValueError("cell_bits length does not match recorded H*W")
    count = np.load(fields / "count.npy", mmap_mode="r")
    sums = np.load(fields / "sums.npy", mmap_mode="r")
    lattice = np.load(fields / "lattice.npz", allow_pickle=True)
    if count.ndim != 1 or sums.ndim != 2 or len(count) != H * W or sums.shape[0] != len(count):
        raise ValueError(f"field summary and membership lattice shapes disagree: count={count.shape}, sums={sums.shape}, membership={H}x{W}")
    if sums.shape[1] != R: raise ValueError(f"sums has {sums.shape[1]} directions; this operation requires exactly {R}")
    if count.dtype.kind not in "iuf":
        raise ValueError("count must contain finite, nonnegative integer-valued image counts")
    for start in range(0, len(count), CHUNK):
        c = np.asarray(count[start:min(start + CHUNK, len(count))])
        if not np.isfinite(c).all() or np.any(c < 0) or np.any(c != np.floor(c)):
            raise ValueError("count must contain finite, nonnegative integer-valued image counts")
    if (int(lattice["H"]) != H or int(lattice["W"]) != W or
            int(lattice["E0"]) != GRID_E0_KM or int(lattice["N0"]) != GRID_N0_KM):
        raise ValueError("field lattice origin/shape does not match the registered membership lattice")
    if len(lattice["eigenvalues"]) != R: raise ValueError("lattice must contain exactly 256 eigenvalues")
    if not np.isfinite(lattice["eigenvalues"]).all(): raise ValueError("eigenvalues must be finite")
    return {"schema": "complete_mapped_type_variance_v1", "layer": layer, "categories": cats,
            "population": "count>=20, covered, exactly one category bit, finite first 256 direction means",
            "feature": "(sums/count) * sqrt(max(lattice.eigenvalues[:256],0))",
            "config": {"minimum_images": MIN_IMAGES, "chunk_cells": CHUNK,
                       "coverage_bit": 63, "category_bits": "0 through K-1",
                       "grid": {"H": GRID_H, "W": GRID_W, "E0_km": GRID_E0_KM, "N0_km": GRID_N0_KM},
                       "overlap_policy": "exclude and count cells with more than one category bit",
                       "unknown_policy": "exclude and count uncovered or zero-category cells",
                       "weights": {"area": "1 per included cell", "image_count": "count per included cell"},
                       "precision": "float64 reductions and centered sums of squares"},
            "directions": R, "weights": {m: _stream_one(count, sums, bits, lattice["eigenvalues"], cats, m)
                                            for m in ("area", "image_count")},
            "identity_relative_tolerance": TOL,
            "source": {"fields_dir": str(fields), "count": str(fields / "count.npy"),
                       "sums": str(fields / "sums.npy"), "lattice": str(fields / "lattice.npz"),
                       "membership": str(membership), "field_shape_count": list(count.shape),
                       "field_shape_sums": list(sums.shape), "membership_H": H, "membership_W": W,
                       "lattice_eigenvalues": int(len(lattice["eigenvalues"]))}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("layer")
    p.add_argument("--fields", type=Path, default=DEFAULT_FIELDS)
    p.add_argument("--membership-root", type=Path, default=DEFAULT_MEMBERSHIP_ROOT)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    membership = a.membership_root / a.layer / "membership.npz"
    result = calculate(a.fields, membership, a.layer)
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if a.out: a.out.write_text(text)
    else: sys.stdout.write(text)


if __name__ == "__main__": main()
