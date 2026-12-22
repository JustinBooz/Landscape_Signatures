#!/usr/bin/env python3
"""Held-out native-variance comparison for F3 and PCA at matched ranks."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import eigsh

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / "graph_pipeline"
FIT = GP / "outputs_v2_vitl_iso/f3_landscape_content_t08_n05_20260924/iso"
SOURCE = GP / "outputs_v2_vitl_tunnel_filtered_20260924/iso_embeddings_normed.mmap"
EXPOSURE = GP / "outputs_v2_vitl_iso/f3_landscape_anchor_20260924/semantic_counterexamples/corpus_context/scores.npy"
OUT = FIT / "heldout_native_pca_comparison.json"
ROWS, DIM = 16_576_564, 1024


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def share(x, q):
    z = x - x.mean(axis=0)
    return float(np.sum((z @ q)**2) / np.sum(z*z))


def main():
    fit_receipt = json.loads((FIT / "complete.json").read_text())
    assert fit_receipt["complete"] and fit_receipt["products"]["iso_axes.npz"] == sha(FIT / "iso_axes.npz")
    assert SOURCE.stat().st_size == ROWS * DIM * 2
    with np.load(FIT / "iso_axes.npz") as file:
        basis = np.asarray(file["basis"], np.float64)
    assert basis.shape[0] == DIM
    mmap = np.memmap(SOURCE, mode="r", dtype=np.float16, shape=(ROWS, DIM))
    exposure = np.load(EXPOSURE, mmap_mode="r")
    assert len(exposure) == ROWS
    report = dict(scope="Three independent deterministic train/evaluation draws, eligible t08/n05 native ViT-L rows. Held-out trace-covariance shares; PCA is a native variance ceiling at matched rank, not a landscape-meaning claim.",
                  fit_sha256=sha(FIT / "complete.json"), script_sha256=sha(__file__),
                  sample_candidates_each=40_000, ranks=[2, 5, 10, 23], repeats=[])
    for seed in (20260924, 20260925, 20260926):
        indices = np.random.default_rng(seed).choice(ROWS, 80_000, replace=False)
        candidate = np.asarray(exposure[indices, :2], np.float32)
        eligible = np.isfinite(candidate).all(1) & (candidate[:, 0] < .08) & (candidate[:, 1] < .05)
        indices = indices[eligible]
        midpoint = len(indices)//2
        train = np.asarray(mmap[indices[:midpoint]], np.float32)
        test = np.asarray(mmap[indices[midpoint:]], np.float32)
        assert np.isfinite(train).all() and np.isfinite(test).all()
        center = train.mean(0).astype(np.float64)
        z = train.astype(np.float64)-center
        covariance = z.T @ z
        _, vectors = eigsh(covariance, k=23, which="LM")
        evaluation = test.astype(np.float64)
        item = dict(seed=seed, train=int(len(train)), evaluation=int(len(test)), shares={})
        for rank in (2, 5, 10, 23):
            q, _ = np.linalg.qr(basis[:, :rank])
            item["shares"][str(rank)] = dict(f3=share(evaluation, q),
                                              pca=share(evaluation, vectors[:, -rank:]))
        q, _ = np.linalg.qr(basis[:, [3, 4]])
        item["candidate_axes_3_4_share"] = share(evaluation, q)
        report["repeats"].append(item)
        print(json.dumps(item), flush=True)
    temp = OUT.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2) + "\n")
    temp.replace(OUT)


if __name__ == "__main__":
    main()
