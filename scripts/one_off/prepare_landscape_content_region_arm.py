#!/usr/bin/env python3
"""Bind native ViT-L region discovery to original rows with content eligibility."""
import json
from pathlib import Path

import numpy as np

from f3_landscape_anchor import GP, ROOT, identity, save_receipt, sha

N = 16_576_564
SOURCE = GP / "outputs_v2_vitl_tunnel_filtered_20260924"
ELIG = SOURCE / "landscape_content_eligibility_t08_n05"
OUT = GP / "outputs_v2_vitl_content"
SPEC = ROOT / "v2/f3_landscape_content_eligibility_20260924.md"


def main():
    source_receipt = SOURCE / "complete.json"
    sr = json.loads(source_receipt.read_text())
    assert sr["complete"] and sr["rows"] == N
    elig_receipt = ELIG / "complete.json"
    er = json.loads(elig_receipt.read_text())
    assert er["complete"] and er["rows"] == N and er["eligible"] > 0
    assert sha(ELIG / "eligible.npy") == er["products"]["eligible.npy"]
    eligible = np.load(ELIG / "eligible.npy", mmap_mode="r")
    assert eligible.shape == (N,) and eligible.dtype == bool and eligible.sum() == er["eligible"]
    vector = SOURCE / "iso_embeddings_normed.mmap"
    assert vector.stat().st_size == N * 1024 * 2
    OUT.mkdir(parents=True, exist_ok=True)
    links = {
        "embeddings_normed.mmap": vector,
        "eligible.npy": ELIG / "eligible.npy",
        "embeddings_normed_shape.json": GP / "outputs_v2_vitl_tunnel/embeddings_normed_shape.json",
    }
    for name, source in links.items():
        assert source.exists(), source
        dest = OUT / name
        if dest.is_symlink():
            assert dest.resolve() == source.resolve(), name
        else:
            assert not dest.exists(), dest
            dest.symlink_to(source)
    marker = dict(
        complete=True, arm="content", variant="vitl_content_v2", rows=N,
        eligible=int(er["eligible"]),
        vector=identity(vector),
        reconstruction_receipt_sha256=sha(source_receipt),
        eligibility_receipt_sha256=sha(elig_receipt),
        spec_sha256=sha(SPEC),
        source_contract="Original 7B row order retained; eligibility.npy is the presence mask for native region discovery",
    )
    path = OUT / "V2_ALIGNMENT_ATTESTED.marker"
    if path.exists():
        assert json.loads(path.read_text()) == marker
    else:
        save_receipt(path, marker)
    print("Content region arm prepared", er["eligible"], "/", N, "rows")


if __name__ == "__main__":
    main()
