#!/usr/bin/env python3
"""Checkpointed native ViT-L projection of chosen F3-L columns on all rows."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / "graph_pipeline"
TUNNEL = GP / "outputs_v2_vitl_tunnel_filtered_20260924"
ROWS = 16_576_564
DIM = 1024
CHUNK = 50_000


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def identity(path):
    path = Path(path)
    stat = path.stat()
    return dict(path=str(path.resolve()), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)


def save_json(path, value):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit", choices=["t08", "t05"], required=True)
    parser.add_argument("--axes", default="2,3,4")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    axes = tuple(int(s) for s in args.axes.split(","))
    assert len(axes) and len(set(axes)) == len(axes) and min(axes) >= 0
    base = GP / "outputs_v2_vitl_iso" / f"f3_landscape_content_{args.fit}_n05_20260924"
    fit = base / "iso"
    fit_receipt = json.loads((fit / "complete.json").read_text())
    prep_receipt = json.loads((base / "prepared.json").read_text())
    assert fit_receipt["complete"] and prep_receipt["complete"]
    assert fit_receipt["prepared_sha256"] == sha(base / "prepared.json")
    assert fit_receipt["products"]["iso_axes.npz"] == sha(fit / "iso_axes.npz")
    with np.load(fit / "iso_axes.npz") as object_:
        basis = object_["basis"]
        mean = object_["mean"]
    assert basis.shape[0] == DIM and mean.shape == (DIM,)
    assert max(axes) < json.loads((fit / "discovery_report.json").read_text())["K"]
    basis = np.asarray(basis[:, axes], np.float32)
    mean = np.asarray(mean, np.float32)
    source = TUNNEL / "iso_embeddings_normed.mmap"
    assert source.stat().st_size == ROWS * DIM * 2
    source_id = identity(source)
    out = fit / ("full_axis_projection_axes_" + "_".join(map(str, axes)))
    out.mkdir(exist_ok=True)
    receipt = dict(fit=args.fit, axes=list(axes), rows=ROWS, dim=DIM, chunk=CHUNK,
                   dtype="float32", source=source_id, fit_sha256=sha(fit / "complete.json"),
                   basis_sha256=sha(fit / "iso_axes.npz"), script_sha256=sha(__file__),
                   scope="All stored native ViT-L rows; original eligibility scores are separate. F3-L peer projections and landscape semantics are not implied.")
    prepared_path = out / "prepared.json"
    if prepared_path.exists():
        assert json.loads(prepared_path.read_text()) == receipt
    else:
        save_json(prepared_path, receipt)
    target = out / "scores.npy"
    if not target.exists():
        np.lib.format.open_memmap(target, mode="w+", dtype=np.float32, shape=(ROWS, len(axes))).flush()
    scores = np.load(target, mmap_mode="r+")
    assert scores.shape == (ROWS, len(axes)) and scores.dtype == np.float32
    data = np.memmap(source, mode="r", dtype=np.float16, shape=(ROWS, DIM))
    panel = fit / "common_panel"
    panel_receipt = json.loads((panel / "complete.json").read_text())
    assert panel_receipt["complete"]
    assert panel_receipt["products"]["iso.npy"] == sha(panel / "iso.npy")
    pool = pd.read_parquet(panel / "pool.parquet", columns=["native_7b_row"])
    reference = np.load(panel / "iso.npy", mmap_mode="r")
    probe = np.linspace(0, len(pool) - 1, 32, dtype=np.int64)
    check_rows = pool.native_7b_row.to_numpy(np.int64)[probe]
    check = (np.asarray(data[check_rows], np.float32) - mean) @ basis
    assert np.allclose(check, reference[probe][:, axes], rtol=5e-5, atol=5e-5), "Native score oracle mismatch"
    if args.preflight_only:
        print("Native score oracle passed on 32 held-out panel rows", flush=True)
        return
    for start in range(0, ROWS, CHUNK):
        stop = min(ROWS, start + CHUNK)
        checkpoint = out / f"chunk_{start:08d}_{stop:08d}.json"
        if checkpoint.exists():
            saved = json.loads(checkpoint.read_text())
            assert saved["start"] == start and saved["stop"] == stop
            assert saved["prepared_sha256"] == sha(prepared_path)
            assert saved["slice_sha256"] == hashlib.sha256(scores[start:stop].tobytes()).hexdigest()
            continue
        x = np.asarray(data[start:stop], np.float32)
        good = np.isfinite(x).all(1) & (np.linalg.norm(x, axis=1) > 0)
        block = np.full((stop - start, len(axes)), np.nan, np.float32)
        block[good] = (x[good] - mean) @ basis
        scores[start:stop] = block
        scores.flush()
        save_json(checkpoint, dict(start=start, stop=stop, valid=int(good.sum()),
                    prepared_sha256=sha(prepared_path),
                    slice_sha256=hashlib.sha256(scores[start:stop].tobytes()).hexdigest()))
        print(f"projected {stop:,}/{ROWS:,}", flush=True)
    assert identity(source) == source_id
    save_json(out / "complete.json", dict(complete=True, prepared_sha256=sha(prepared_path),
        scores_sha256=sha(target), chunks=(ROWS + CHUNK - 1) // CHUNK,
        rows=ROWS, axes=list(axes)))


if __name__ == "__main__":
    main()
