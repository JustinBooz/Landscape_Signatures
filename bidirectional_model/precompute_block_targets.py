#!/usr/bin/env python3
"""Precompute the STRUCTURED-SPHERE block targets (phase-6, project_semantic_subspaces.md
#1). Dense, global_index-aligned aux targets that supervise the learned sphere's
semantic blocks:

  arch_coords.npy  (N, 48) f16 — raw z_img projected onto B_arch_perp (arch ⊥ veg)
  veg_coords.npy   (N, 16) f16 — raw z_img projected onto B_veg
  arch_present.npy (N,)   bool  — building present (gwr<=50 m & density>=1); the
                                  arch-block supervision is masked to these frames
  source_id.npy    (N,)   int8  — capture source (for the source-adversary); the
                                  arch block is trained to make this UNpredictable

All from the RAW 4096-d embedding (the block heads read the LEARNED 256-d sphere;
these are the regression/classification targets). CPU-only, chunked, read-only.
"""
import json
import os

import numpy as np

from . import data as _data

GP = _data.gp_config.OUTPUT_DIR
SUB = f"{GP}/subspaces"
SOURCES = ["google", "apple", "mapillary_sequence", "mapillary_pano", "bing", "missing"]


def main():
    import pyarrow.parquet as pq

    B_arch = np.load(f"{SUB}/B_arch_perp.npy").astype(np.float32)
    B_veg = np.load(f"{SUB}/B_veg.npy").astype(np.float32)
    zmean = np.load(f"{SUB}/z_mean.npy").astype(np.float32)
    mm = _data.open_embedding_memmap()
    N, D = mm.shape

    arch = np.empty((N, B_arch.shape[1]), np.float16)
    veg = np.empty((N, B_veg.shape[1]), np.float16)
    chunk = 200000
    import time
    t0 = time.time()
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        z = np.ascontiguousarray(mm[s:e]).astype(np.float32)
        z /= np.clip(np.linalg.norm(z, axis=1, keepdims=True), 1e-8, None)
        zc = z - zmean
        arch[s:e] = (zc @ B_arch).astype(np.float16)
        veg[s:e] = (zc @ B_veg).astype(np.float16)
        if s % (chunk * 5) == 0:
            print(f"[block-targets] {e:,}/{N:,} ({time.time()-t0:.0f}s)", flush=True)
    np.save(f"{SUB}/arch_coords.npy", arch)
    np.save(f"{SUB}/veg_coords.npy", veg)

    # arch-present mask
    geo = pq.read_table(f"{GP}/geodata_enriched.parquet",
                        columns=["global_index", "nearest_gwr_distance_m", "building_density_100m"])
    assert np.array_equal(geo.column("global_index").to_numpy(zero_copy_only=False), np.arange(N))
    gwr = geo.column("nearest_gwr_distance_m").to_numpy(zero_copy_only=False).astype(np.float64)
    dens = geo.column("building_density_100m").to_numpy(zero_copy_only=False).astype(np.float64)
    with np.errstate(invalid="ignore"):
        present = (gwr <= 50.0) & (dens >= 1.0)
    np.save(f"{SUB}/arch_present.npy", present.astype(bool))

    # source id (fixed mapping; NaN/unknown -> 'missing')
    man = pq.read_table(_data.gp_config.manifest_path(), columns=["global_index", "source"])
    assert np.array_equal(man.column("global_index").to_numpy(zero_copy_only=False), np.arange(N))
    src = man.column("source").to_pandas().fillna("missing").astype(str).to_numpy()
    idx = {s: i for i, s in enumerate(SOURCES)}
    sid = np.array([idx.get(s, idx["missing"]) for s in src], dtype=np.int8)
    np.save(f"{SUB}/source_id.npy", sid)

    json.dump({"arch_dim": int(B_arch.shape[1]), "veg_dim": int(B_veg.shape[1]),
               "n": int(N), "arch_present_frac": round(float(present.mean()), 4),
               "sources": SOURCES,
               "source_counts": {SOURCES[i]: int((sid == i).sum()) for i in range(len(SOURCES))}},
              open(f"{SUB}/block_targets_meta.json", "w"), indent=2)
    print(f"[block-targets] done: arch{arch.shape} veg{veg.shape} "
          f"present {present.mean()*100:.1f}% ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
