#!/usr/bin/env python3
"""Select and render caption-free near-cutoff eligible photos across sources."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import render_tunnel_full_corpus_photos as R

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / "graph_pipeline"
INDEX = GP / "outputs_v2_vitl_iso/f3_landscape_anchor_20260924/semantic_counterexamples/corpus_context"
MANIFEST = GP / "outputs_v2_7b/manifest.parquet"
OUT = GP / "outputs_v2_vitl_tunnel_filtered_20260924/landscape_eligible_photo_probe"
SPEC = ROOT / "v2/landscape_eligible_photo_probe_20260924.md"
PRIOR = GP / "outputs_v2_vitl_tunnel_filtered_20260924/tunnel_full_corpus_photo_probe/selection.parquet"
MATCHED = GP / "outputs_v2_vitl_iso/f3_landscape_anchor_20260924/iso/common_panel/tunnel_residual_photos/selection.parquet"
SOURCES = R.SOURCES
BANDS = (("upper", 0.065, 0.08, 3), ("mid", 0.05, 0.065, 3))
N = 16_576_564


def sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select():
    receipt = json.loads((INDEX / "complete.json").read_text())
    assert receipt["complete"] and receipt["rows"] == N
    assert sha(INDEX / "scores.npy") == receipt["scores_sha256"]
    exposure = np.load(INDEX / "scores.npy", mmap_mode="r")
    m = pd.read_parquet(MANIFEST, columns=["global_index", "image_uid", "source", "lv95_easting",
                                            "lv95_northing", "embedding_file", "sample_key", "image_type"])
    assert len(m) == N and np.array_equal(m.global_index.to_numpy(), np.arange(N))
    exclude = set(pd.read_parquet(PRIOR, columns=["image_uid"]).image_uid)
    exclude.update(pd.read_parquet(MATCHED, columns=["image_uid"]).image_uid)
    uids = m.image_uid.to_numpy()
    source = m.source.to_numpy()
    east = np.floor(m.lv95_easting.to_numpy(np.float64) / 1000).astype(np.int32)
    north = np.floor(m.lv95_northing.to_numpy(np.float64) / 1000).astype(np.int32)
    tunnel, night = exposure[:, 0], exposure[:, 1]
    selected, support = [], []
    for src in SOURCES:
        for band, low, high, quota in BANDS:
            candidates = np.flatnonzero((source == src) & np.isfinite(tunnel) & np.isfinite(night)
                                            & (tunnel >= low) & (tunnel < high) & (night < 0.05))
            best = {}
            for i in candidates:
                ii = int(i)
                uid = uids[ii]
                if uid in exclude:
                    continue
                cell = (int(east[ii]), int(north[ii]))
                token = hashlib.sha256(f"eligible-near-cutoff-photo-v1|{uid}".encode()).hexdigest()
                if cell not in best or token < best[cell][0]:
                    best[cell] = (token, ii)
            winners = sorted(best.values())[:quota]
            assert len(winners) == quota, (src, band, len(winners))
            for token, ii in winners:
                row = m.iloc[ii]
                selected.append(dict(image_uid=row.image_uid, global_index=ii, source=src,
                                     band=band, tunnel_mass=float(tunnel[ii]), night_mass=float(night[ii]),
                                     cell_e=int(east[ii]), cell_n=int(north[ii]), selector_hash=token,
                                     embedding_file=row.embedding_file, sample_key=row.sample_key,
                                     image_type=row.image_type))
            support.append(dict(source=src, band=band, eligible_rows=len(candidates),
                                eligible_cells=len(best), selected=len(winners)))
            print(src, band, len(candidates), "rows", len(best), "cells", flush=True)
    result = pd.DataFrame(selected)
    assert len(result) == 48 and result.image_uid.is_unique
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / "selection.parquet"
    if dest.exists():
        assert pd.read_parquet(dest).equals(result)
    else:
        result.to_parquet(dest, index=False)
    pd.DataFrame(support).to_csv(OUT / "support.csv", index=False)
    (OUT / "selection.complete.json").write_text(json.dumps(dict(
        complete=True, selected=len(result), rows=N,
        inputs={str(path): sha(path) for path in [INDEX / "complete.json", MANIFEST, PRIOR, MATCHED, SPEC, Path(__file__)]},
        products={name: sha(OUT / name) for name in ["selection.parquet", "support.csv"]},
        scope="Caption-free, source-balanced near-cutoff stress sample; no population classification estimate"), indent=2) + "\n")


def main():
    select()
    R.OUT = OUT
    R.SPEC = SPEC
    R.BANDS = ("upper", "mid")
    R.main()


if __name__ == "__main__":
    main()
