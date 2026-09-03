#!/usr/bin/env python
"""build_scene_collapsed.py — the M4 PRIMARY-ESTIMAND dataset (2026-08-10).

M4 (user-registered 2026-08-06): the estimand of "continuum" is SCENE-level, where scenes
are the connected components of the exact-LV95-coordinate union-find. Identical coordinates
is already a transitive relation, so those components ARE the exact-coordinate groups.

Every v2 real-data verdict so far is FRAME-level, defended a-fortiori (the dedupcert battery
proved burst redundancy can only manufacture a FALSE ARCHIPELAGO, never a false continuum).
This builds the collapsed dataset so the primary estimand gets its own measured number
rather than a bound.

Representative per scene = lowest row index (deterministic mechanical tie-break; recorded,
not a scientific parameter — every frame in a scene shares the coordinate by construction).

Output: a battery-convention dir the certified chain runs on unchanged via SYNTH_OUT.
"""
import json
import os

import numpy as np
import pandas as pd

R = "/home/jubooz/landscape_signatures"
SRC = f"{R}/graph_pipeline/outputs_v2_7b"
DST = f"{R}/graph_pipeline/outputs_synthetic/scene_collapsed_7b"
DIM = 4096
CHUNK = 200_000          # rows per gather chunk (~1.6 GB at 4096 f16)


def main():
    assert os.path.exists(f"{SRC}/V2_ALIGNMENT_ATTESTED.marker"), "parent not attested"
    os.makedirs(f"{DST}/logs", exist_ok=True)
    if os.path.exists(f"{DST}/embeddings_normed.mmap"):
        raise SystemExit(f"{DST} already populated — refusing (delete to rebuild)")

    m = pd.read_parquet(f"{SRC}/manifest.parquet",
                        columns=["lv95_easting", "lv95_northing", "global_index"])
    n = len(m)
    assert (m["global_index"].to_numpy() == np.arange(n)).all(), "positional contract broken"

    # exact-coordinate scenes; representative = first row of each group
    key = pd.util.hash_pandas_object(m[["lv95_easting", "lv95_northing"]].round(3),
                                     index=False).to_numpy()
    _, rep_pos = np.unique(key, return_index=True)
    rep = np.sort(rep_pos).astype(np.int64)
    ns = len(rep)
    print(f"[scene] frames={n:,} scenes={ns:,} collapse={ns/n*100:.1f}%", flush=True)

    src = np.memmap(f"{SRC}/embeddings_normed.mmap", dtype=np.float16, mode="r",
                    shape=(n, DIM))
    # raw memmap (NO npy header) — the battery convention write_dataset() uses
    dst = np.memmap(f"{DST}/embeddings_normed.mmap", dtype=np.float16, mode="w+",
                    shape=(ns, DIM))
    for i in range(0, ns, CHUNK):
        idx = rep[i:i + CHUNK]
        dst[i:i + len(idx)] = src[idx]
        if (i // CHUNK) % 5 == 0:
            print(f"[scene]   gathered {min(i+CHUNK, ns):,}/{ns:,}", flush=True)
    dst.flush()
    del dst, src
    assert os.path.getsize(f"{DST}/embeddings_normed.mmap") == ns * DIM * 2

    with open(f"{DST}/embeddings_normed_shape.json", "w") as f:
        json.dump({"shape": [int(ns), DIM], "dtype": "float16"}, f)
    sub = pd.read_parquet(f"{SRC}/manifest.parquet").iloc[rep].reset_index(drop=True)
    sub["source_global_index"] = rep
    sub["global_index"] = np.arange(ns)
    sub.to_parquet(f"{DST}/manifest.parquet", index=False)
    np.save(f"{DST}/subset_global_index.npy", rep)
    with open(f"{DST}/subset_meta.json", "w") as f:
        json.dump({"kind": "M4 scene-collapsed (exact-LV95-coordinate groups)",
                   "parent": SRC, "n_frames": int(n), "n_scenes": int(ns),
                   "representative_rule": "lowest row index within scene",
                   "built": "2026-08-10",
                   "injection": f"LANDSCAPE_VARIANT=synthetic SYNTH_OUT={DST} "
                                f"SYNTH_DIM={DIM} REDUCTION_TAG=native{DIM}"}, f, indent=1)
    print(f"[scene] wrote {DST} ({ns:,} scenes)", flush=True)


if __name__ == "__main__":
    main()
