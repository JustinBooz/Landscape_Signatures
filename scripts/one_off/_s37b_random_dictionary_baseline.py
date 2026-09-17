#!/usr/bin/env python
"""Random-dictionary baseline for the channel-B name validation (research-standards review 2026-09-17, decision 3d).

Split-half reproducibility of a term ranking is expected for ANY fixed direction (a random one included), so the
validated-name counts of s37b carry no excess over chance until the same instrument is run on a dictionary that
learned nothing. This builds one: 32,768 random unit decoder rows in the aligned 1024-d space, encoder = decoderᵀ,
b_enc = 0, b_dec = 0, and a global threshold set so the mean number of active atoms per region equals k = 64 on the
fit sample (the BatchTopK inference rule) — then encodes the 200,000-frame × 64-region fit sample with the same
row normalisation the certified trainer uses, writes `lattice8_vitl_m32768_k64_s0_random/{fit_codes.npz, atoms.npy,
atoms.parquet, summary.json}`, and s37b runs on it UNCHANGED with S36_TAG=random and S37B_OUT_SUFFIX=_random.
Report: validated fraction, leader-statistic distribution and top-1 agreement of the random dictionary beside the real
one; the real dictionary's numbers are then read as excess over this baseline (characterised, nothing gated).
CPU only (chunked matmul; ≈ 1 GB per chunk). Usage: python _s37b_random_dictionary_baseline.py build
"""
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import sparse

REPO = "/home/jubooz/landscape_signatures"
sys.path.insert(0, os.path.join(REPO, "graph_pipeline"))
G = os.path.join(REPO, "graph_pipeline")
X_PATH = os.path.join(G, "outputs_v2_vitl", "region_axes", "gather", "fit8_aligned.npy")
OUT = os.path.join(G, "outputs_v2_vitl", "region_sae", "lattice8_vitl_m32768_k64_s0_random")
M, K, D, SEED, CHUNK = 32768, 64, 1024, 20260917, 8192


def log(m):
    print(f"[random-dict {time.strftime('%H:%M:%S')}] {m}", flush=True)


def l2(X):
    X = np.asarray(X, np.float32)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-6)


def main():
    os.makedirs(OUT, exist_ok=True)
    if os.path.exists(os.path.join(OUT, "fit_codes.npz")):
        log("exists — skip"); return 0
    X = np.load(X_PATH, mmap_mode="r"); N = X.shape[0]
    rng = np.random.default_rng(SEED)
    W = rng.standard_normal((M, D)).astype(np.float32); W /= np.linalg.norm(W, axis=1, keepdims=True)
    log(f"random dictionary {W.shape}; fit sample {N:,} regions")
    # threshold: the (1 - K/M) quantile of pre-activations over a 200,000-region sample -> mean L0 = K
    samp = np.sort(rng.choice(N, 200_000, replace=False))
    pre = l2(X[samp]) @ W.T
    thr = float(np.quantile(pre.ravel(), 1.0 - K / M))
    log(f"threshold {thr:.5f} (mean L0 on the sample {(pre > thr).sum(1).mean():.1f})")
    del pre
    t0 = time.time(); rows, cols, vals = [], [], []
    for s0 in range(0, N, CHUNK):
        P = l2(X[s0:s0 + CHUNK]) @ W.T
        r, c = np.nonzero(P > thr)
        rows.append(r + s0); cols.append(c); vals.append(P[r, c].astype(np.float32))
        if (s0 // CHUNK) % 200 == 0:
            log(f"  {s0:,}/{N:,} rows, {(time.time() - t0) / 60:.1f} min")
    codes = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, M), dtype=np.float32)
    sparse.save_npz(os.path.join(OUT, "fit_codes.npz"), codes)
    np.save(os.path.join(OUT, "atoms.npy"), W.astype(np.float16))
    live = np.diff(codes.tocsc().indptr)
    pd.DataFrame({"atom": np.arange(M), "n_fire": live, "seed_stable": False, "consensus_mutual_best": False,
                  "nuisance_suspect": False, "layout": False}).to_parquet(os.path.join(OUT, "atoms.parquet"), index=False)
    json.dump({"kind": "random_dictionary_baseline", "dict_size": M, "k": K, "threshold": thr, "mean_l0": float(codes.nnz / N),
               "n_rows": int(N), "seed": SEED, "x_path": X_PATH, "code_sha": hashlib.sha1(open(__file__, "rb").read()).hexdigest()[:12],
               "when": time.strftime("%F %H:%M")}, open(os.path.join(OUT, "summary.json"), "w"), indent=2)
    log(f"DONE: nnz {codes.nnz:,}, mean L0 {codes.nnz / N:.1f}, live atoms {(live > 0).sum():,}; {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
