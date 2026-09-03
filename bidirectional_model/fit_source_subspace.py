#!/usr/bin/env python3
"""Fit the SOURCE subspace of the raw 4096-d DINOv3 embedding (phase-6d root-cause
fix, 2026-07-09). Phases 6/6b/6c showed a downstream adversary cannot strip capture
source, because source lives in the FROZEN INPUT and InfoNCE actively rewards
encoding it (same-camera images ARE more similar). The root-cause fix is to remove
source at the INPUT: project the raw embedding onto the orthogonal complement of the
source subspace before the image tower, so nothing downstream (InfoNCE, blocks,
density) can use the linear source signal.

B_source = orthonormalized per-source mean-difference directions (6 sources -> up to
5 independent dirs). Nulling x -> x - B(Bᵀx) removes them. Verifies the source
predictability (linear + a small nonlinear probe) drops after nulling.

CPU-only, read-only; writes outputs/subspaces/B_source.npy + source_subspace_meta.json.
"""
import json
import os

import numpy as np

from . import data as _data

SUB = os.path.join(_data.gp_config.OUTPUT_DIR, "subspaces")
N_SRC = 6


def _l2(x):
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-8, None)


def _source_probe(X, y, nonlinear=False, n=120000, seed=0):
    from sklearn.metrics import balanced_accuracy_score
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), min(n, len(X)), replace=False)
    Xs, ys = X[idx], y[idx]; cut = len(idx) // 2
    if nonlinear:
        from sklearn.neural_network import MLPClassifier
        clf = MLPClassifier(hidden_layer_sizes=(64,), max_iter=60, random_state=0)
    else:
        from sklearn.linear_model import LogisticRegression
        clf = LogisticRegression(max_iter=200, C=1.0)
    clf.fit(Xs[:cut], ys[:cut])
    return float(balanced_accuracy_score(ys[cut:], clf.predict(Xs[cut:])))


def main():
    mm = _data.open_embedding_memmap()
    N = mm.shape[0]
    sid = np.load(f"{SUB}/source_id.npy").astype(np.int64)
    # sample for fitting + verification (full read unnecessary for the mean dirs)
    samp = np.sort(np.random.default_rng(0).choice(N, 400000, replace=False))
    X = _l2(np.ascontiguousarray(mm[samp]).astype(np.float32))
    ys = sid[samp]
    gmean = X.mean(0)
    # per-source mean-difference directions
    dirs = []
    for s in range(N_SRC):
        m = ys == s
        if m.sum() < 100:
            continue
        dirs.append(X[m].mean(0) - gmean)
    D = np.stack(dirs, axis=1)                       # (4096, <=6)
    B, _ = np.linalg.qr(D)                           # orthonormal columns
    # drop near-zero columns (the linearly dependent one)
    keep = np.linalg.norm(D - B @ (B.T @ D), axis=0) < 1e-6  # unused; QR already handles
    B = B[:, : min(B.shape[1], N_SRC - 1)]           # up to 5 independent dirs

    Xn = X - X @ B @ B.T                             # source-nulled
    lin_before = _source_probe(X, ys); lin_after = _source_probe(Xn, ys)
    nl_before = _source_probe(X, ys, nonlinear=True); nl_after = _source_probe(Xn, ys, nonlinear=True)

    np.save(f"{SUB}/B_source.npy", B.astype(np.float32))
    meta = dict(n_dirs=int(B.shape[1]), chance=round(1 / N_SRC, 3),
                linear_source_bal_acc=dict(before=round(lin_before, 3), after=round(lin_after, 3)),
                nonlinear_source_bal_acc=dict(before=round(nl_before, 3), after=round(nl_after, 3)))
    json.dump(meta, open(f"{SUB}/source_subspace_meta.json", "w"), indent=2)
    print(f"[source-sub] B_source {B.shape} | linear source {lin_before:.3f}->{lin_after:.3f} | "
          f"nonlinear {nl_before:.3f}->{nl_after:.3f} (chance {1/N_SRC:.3f})", flush=True)


if __name__ == "__main__":
    main()
