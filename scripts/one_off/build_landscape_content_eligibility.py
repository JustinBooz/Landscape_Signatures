#!/usr/bin/env python3
"""Attested all-row scene eligibility for landscape-centered consumers."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / "graph_pipeline"
CONTEXT = GP / "outputs_v2_vitl_iso/f3_landscape_anchor_20260924/semantic_counterexamples/corpus_context"
RECON = GP / "outputs_v2_vitl_tunnel_filtered_20260924"
OUT = RECON / "landscape_content_eligibility_t08_n05"
SPEC = ROOT / "v2/f3_landscape_content_eligibility_20260924.md"
N = 16_576_564


def sha(path):
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def main():
    context_receipt = CONTEXT / "complete.json"
    context = json.loads(context_receipt.read_text())
    assert context["complete"] and context["rows"] == N
    assert sha(CONTEXT / "scores.npy") == context["scores_sha256"]
    recon_receipt = RECON / "complete.json"
    recon = json.loads(recon_receipt.read_text())
    assert recon["complete"] and recon["rows"] == N and recon["parts"] == 2028
    scores = np.load(CONTEXT / "scores.npy", mmap_mode="r")
    assert scores.shape == (N, 4) and scores.dtype == np.float32
    tunnel = scores[:, 0]
    night = scores[:, 1]
    defined = np.isfinite(tunnel) & np.isfinite(night)
    mask = defined & (tunnel < 0.08) & (night < 0.05)
    rows = np.flatnonzero(mask).astype(np.int32)
    assert len(rows) > 0 and np.array_equal(rows, np.unique(rows))
    OUT.mkdir(parents=True, exist_ok=True)
    products = {"eligible.npy": mask, "original_row.npy": rows}
    for name, values in products.items():
        target = OUT / name
        if target.exists():
            saved = np.load(target, mmap_mode="r")
            assert saved.shape == values.shape and saved.dtype == values.dtype
            assert np.array_equal(saved, values), name
        else:
            np.save(target, values)
    result = dict(
        complete=True, rows=N, eligible=int(mask.sum()),
        undefined=int((~defined).sum()),
        tunnel_quarantined=int((defined & (tunnel >= 0.08)).sum()),
        night_quarantined_with_low_tunnel=int((defined & (tunnel < 0.08) & (night >= 0.05)).sum()),
        tunnel_threshold=0.08, night_threshold=0.05,
        products={name: sha(OUT / name) for name in products},
        inputs={str(path): sha(path) for path in [context_receipt, recon_receipt, SPEC, Path(__file__)]},
        scope="All original 7B-index rows; eligible is a photo-guided fit population, not a semantic image label or landscape-probability estimate. Every original row remains addressable.",
    )
    target = OUT / "complete.json"
    if target.exists():
        assert json.loads(target.read_text()) == result
    else:
        target.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ["rows", "eligible", "undefined", "tunnel_quarantined", "night_quarantined_with_low_tunnel"]}, indent=2))


if __name__ == "__main__":
    main()
