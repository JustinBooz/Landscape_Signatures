#!/usr/bin/env python3
"""Fit ten native ViT-L PCA directions outside the frozen photo panel."""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.sparse.linalg import eigsh

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / "graph_pipeline"
FIT = GP / "outputs_v2_vitl_iso/f3_landscape_content_t08_n05_20260924/iso"
PANEL = FIT / "common_panel"
SOURCE = GP / "outputs_v2_vitl_tunnel_filtered_20260924/iso_embeddings_normed.mmap"
EXPOSURE = GP / "outputs_v2_vitl_iso/f3_landscape_anchor_20260924/semantic_counterexamples/corpus_context/scores.npy"
MANIFEST = GP / "outputs_v2_7b/manifest.parquet"
OUT = FIT / "native_pca_photo_probe"
ROWS, DIM, TRAIN, K = 16_576_564, 1024, 100_000, 10


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def main():
    OUT.mkdir(exist_ok=True)
    input_receipt = json.loads((PANEL / "complete.json").read_text())
    assert input_receipt["complete"]
    assert input_receipt["products"]["pool.parquet"] == sha(PANEL / "pool.parquet")
    assert SOURCE.stat().st_size == ROWS * DIM * 2
    assert pq.ParquetFile(MANIFEST).metadata.num_rows == ROWS
    pool = pd.read_parquet(PANEL / "pool.parquet")
    assert pool.image_uid.is_unique and len(pool) == 35_825
    assert "native_7b_row" in pool and "landscape_fit_eligible" in pool
    panel_rows = pool.native_7b_row.to_numpy(np.int64)
    assert len(np.unique(panel_rows)) == len(pool)
    exposure = np.load(EXPOSURE, mmap_mode="r")
    data = np.memmap(SOURCE, mode="r", dtype=np.float16, shape=(ROWS, DIM))
    spec = ROOT / "v2/vitl_native_pca_photo_probe_20260924.md"
    prepared = dict(scope="Native PCA photo control, not a landscape-axis claim", seed=20260924,
                    rows=ROWS, dim=DIM, train=TRAIN, k=K,
                    panel_sha256=sha(PANEL / "complete.json"), exposure_sha256=sha(EXPOSURE),
                    source_bytes=SOURCE.stat().st_size, source_mtime_ns=SOURCE.stat().st_mtime_ns,
                    manifest_sha256=sha(MANIFEST), spec_sha256=sha(spec), script_sha256=sha(__file__))
    prep = OUT / "prepared.json"
    if prep.exists():
        assert json.loads(prep.read_text()) == prepared
    else:
        save(prep, prepared)
    receipt_path = OUT / "complete.json"
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        assert receipt["prepared_sha256"] == sha(prep)
        for name, digest in receipt["products"].items():
            assert sha(OUT / name) == digest
        print("verified completed native PCA probe", flush=True)
        return
    candidate = np.random.default_rng(20260924).choice(ROWS, 160_000, replace=False)
    exp = np.asarray(exposure[candidate, :2], np.float32)
    keep = np.isfinite(exp).all(1) & (exp[:, 0] < .08) & (exp[:, 1] < .05)
    keep &= ~np.isin(candidate, panel_rows)
    rows = candidate[keep][:TRAIN]
    assert len(rows) == TRAIN and not np.isin(rows, panel_rows).any()
    x = np.asarray(data[rows], np.float32)
    assert np.isfinite(x).all() and np.all(np.linalg.norm(x, axis=1) > 0)
    mean = x.mean(0, dtype=np.float64).astype(np.float32)
    x -= mean
    covariance = np.asarray(x.T @ x, np.float64)
    values, vectors = eigsh(covariance, k=K, which="LM")
    order = np.argsort(values)[::-1]
    values = values[order]
    vectors = vectors[:, order]
    for j in range(K):
        if vectors[np.argmax(np.abs(vectors[:, j])), j] < 0:
            vectors[:, j] *= -1
    assert np.allclose(vectors.T @ vectors, np.eye(K), atol=1e-8)
    del x
    np.save(OUT / "training_rows.npy", rows)
    np.savez(OUT / "model.npz", mean=mean, basis=vectors.astype(np.float32), eigenvalues=values)
    panel_vector = np.asarray(data[panel_rows], np.float32)
    assert np.isfinite(panel_vector).all()
    score = (panel_vector - mean) @ vectors.astype(np.float32)
    np.save(OUT / "NativePCA.npy", score)
    shutil.copyfile(PANEL / "pool.parquet", OUT / "pool.parquet")
    # Manifest is ordered by original global row; scan only the source column
    # and retain source identities for sampled training rows.
    sample_lookup = set(rows.tolist())
    counts = {}
    start = 0
    for batch in pq.ParquetFile(MANIFEST).iter_batches(batch_size=250_000, columns=["source"]):
        stop = start + len(batch)
        selected = rows[(rows >= start) & (rows < stop)] - start
        if len(selected):
            values_source = batch.column(0).to_pylist()
            for local in selected:
                name = values_source[int(local)]
                counts[name] = counts.get(name, 0) + 1
        start = stop
    assert start == ROWS and sum(counts.values()) == TRAIN
    assert not sample_lookup.intersection(panel_rows.tolist())
    products = {name:sha(OUT/name) for name in ("training_rows.npy", "model.npz", "NativePCA.npy", "pool.parquet")}
    save(receipt_path, dict(complete=True, prepared_sha256=sha(prep), products=products,
                            training_rows=TRAIN, panel_rows=len(pool), source_counts=counts,
                            eigenvalues=values.tolist()))
    print(json.dumps(dict(training_rows=TRAIN, panel_rows=len(pool), source_counts=counts,
                          top_eigenvalues=values[:5].tolist()), indent=2), flush=True)


if __name__ == "__main__":
    main()
