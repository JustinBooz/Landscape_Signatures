#!/usr/bin/env python3
"""Full-row native covariance share of the visually admitted F3-L 3/4 span."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / "graph_pipeline"
DATA = GP / "outputs_v2_vitl_tunnel_filtered_20260924/iso_embeddings_normed.mmap"
FIT = GP / "outputs_v2_vitl_iso/f3_landscape_content_t08_n05_20260924/iso"
CONTEXT = GP / "outputs_v2_vitl_iso/f3_landscape_anchor_20260924/semantic_counterexamples/corpus_context"
OUT = FIT / "native_variance_axes_3_4"
ROWS, DIM, CHUNK = 16_576_564, 1024, 50_000
POPS = ("all_finite", "t08_n05", "t05_n05")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def identity(path):
    stat = path.stat()
    return dict(path=str(path.resolve()), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)


def save(path, data):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def main():
    OUT.mkdir(exist_ok=True)
    fit = json.loads((FIT / "complete.json").read_text())
    context = json.loads((CONTEXT / "complete.json").read_text())
    assert fit["complete"] and context["complete"] and context["rows"] == ROWS
    assert fit["products"]["iso_axes.npz"] == sha(FIT / "iso_axes.npz")
    assert DATA.stat().st_size == ROWS * DIM * 2
    assert context["scores_sha256"] == sha(CONTEXT / "scores.npy")
    with np.load(FIT / "iso_axes.npz") as archive:
        basis = np.asarray(archive["basis"][:, [3, 4]], np.float64)
    q, _ = np.linalg.qr(basis, mode="reduced")
    assert np.allclose(q.T @ q, np.eye(2), atol=1e-12)
    prepared = dict(scope="Trace covariance captured by the orthonormal native span of t08 F3-L columns 3/4; no semantic variance, causality or image-level classification implied.",
                    rows=ROWS, dim=DIM, chunk=CHUNK, populations=POPS,
                    data=identity(DATA), context_sha256=sha(CONTEXT / "complete.json"),
                    fit_sha256=sha(FIT / "complete.json"), script_sha256=sha(__file__),
                    q=np.round(q, 14).tolist())
    prep = OUT / "prepared.json"
    if prep.exists():
        assert json.loads(prep.read_text()) == prepared
    else:
        save(prep, prepared)
    prep_hash = sha(prep)
    xmap = np.memmap(DATA, mode="r", dtype=np.float16, shape=(ROWS, DIM))
    exposure = np.load(CONTEXT / "scores.npy", mmap_mode="r")
    assert exposure.shape[0] == ROWS and exposure.shape[1] >= 2
    cumulative = np.zeros((3, 1+DIM+1+2+2), np.float64)
    for start in range(0, ROWS, CHUNK):
        stop = min(start + CHUNK, ROWS)
        path = OUT / f"chunk_{start:08d}_{stop:08d}.json"
        if path.exists():
            block = json.loads(path.read_text())
            assert block["prepared_sha256"] == prep_hash and block["start"] == start and block["stop"] == stop
            sums = np.asarray(block["sums"], np.float64)
        else:
            x = np.asarray(xmap[start:stop], np.float32)
            ex = np.asarray(exposure[start:stop, :2], np.float32)
            valid = np.isfinite(x).all(1) & (np.linalg.norm(x, axis=1) > 0)
            exvalid = np.isfinite(ex).all(1)
            keep = (valid, valid & exvalid & (ex[:, 0] < .08) & (ex[:, 1] < .05),
                    valid & exvalid & (ex[:, 0] < .05) & (ex[:, 1] < .05))
            sums = np.zeros_like(cumulative)
            for p, mask in enumerate(keep):
                subset = x[mask].astype(np.float64)
                y = subset @ q
                sums[p, 0] = len(subset)
                sums[p, 1:1+DIM] = subset.sum(axis=0)
                sums[p, 1+DIM] = np.einsum("ij,ij->", subset, subset)
                sums[p, 2+DIM:4+DIM] = y.sum(axis=0)
                sums[p, 4+DIM:6+DIM] = np.einsum("ij,ij->j", y, y)
            save(path, dict(start=start, stop=stop, prepared_sha256=prep_hash, sums=sums.tolist()))
            if (stop // CHUNK) % 20 == 0:
                print(f"variance moments {stop:,}/{ROWS:,}", flush=True)
        assert sums.shape == cumulative.shape
        cumulative += sums
    populations = {}
    for p, name in enumerate(POPS):
        stats = cumulative[p]
        n = stats[0]
        total = stats[1+DIM] - (stats[1:1+DIM] @ stats[1:1+DIM]) / n
        component = stats[4+DIM:6+DIM] - stats[2+DIM:4+DIM]**2 / n
        assert total > 0 and (component >= -1e-6).all()
        share = float(component.sum() / total)
        populations[name] = dict(n=int(n), native_total_ss=float(total),
                                 axis_3_ss=float(component[0]), axis_4_ss=float(component[1]),
                                 axis_3_share=float(component[0]/total),
                                 axis_4_share=float(component[1]/total), span_share=share)
    assert populations["t08_n05"]["n"] == 15_669_707
    assert populations["t05_n05"]["n"] == 15_420_542
    assert identity(DATA) == prepared["data"]
    save(OUT / "complete.json", dict(complete=True, prepared_sha256=prep_hash,
         chunks=(ROWS+CHUNK-1)//CHUNK, populations=populations))
    print(json.dumps(populations, indent=2), flush=True)


if __name__ == "__main__":
    main()
