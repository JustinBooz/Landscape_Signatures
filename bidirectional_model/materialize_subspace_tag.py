#!/usr/bin/env python3
"""F-1 step 2 (project_semantic_subspaces.md): materialize a semantic-subspace
reduction tag over ALL 7.2M rows.

z_tag = normalize( z + (λ_v−1)·P_veg(z−z̄) + (λ_a−1)·P_arch⊥(z−z̄) )

P_veg / P_arch⊥ are ORTHOGONAL projections onto the saved orthonormal bases, so
λ=1 → z_tag ≡ z (canonical). λ_a>1 amplifies the architecture-specific component's
weight in the cosine-kNN downstream, i.e. an architecture-forward typology.

Writes reduced_{tag}.mmap (N,4096 f16, L2-normed) + shape json via config paths.
CPU-only, chunked, atomic (tmp→rename). Reads embeddings_normed.mmap read-only.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

from . import data as _data

GP = _data.gp_config.OUTPUT_DIR
SUB = f"{GP}/subspaces"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="reduction tag, e.g. archfusedla20")
    ap.add_argument("--lambda-veg", type=float, default=1.0)
    ap.add_argument("--lambda-arch", type=float, default=2.0)
    ap.add_argument("--chunk", type=int, default=200000)
    args = ap.parse_args()

    B_veg = np.load(f"{SUB}/B_veg.npy").astype(np.float32)          # (4096, dv)
    B_arch = np.load(f"{SUB}/B_arch_perp.npy").astype(np.float32)   # (4096, da)
    zmean = np.load(f"{SUB}/z_mean.npy").astype(np.float32)         # (4096,)
    lv, la = args.lambda_veg, args.lambda_arch

    mm = _data.open_embedding_memmap()
    N, D = mm.shape
    assert D == B_veg.shape[0] == B_arch.shape[0] == len(zmean), (D, B_veg.shape)
    out_path = _data.gp_config.reduced_embeddings_path(args.tag)
    shape_path = _data.gp_config.reduced_shape_path(args.tag)
    if args.tag.startswith(("pca", "native")):
        sys.exit(f"refusing to overwrite a canonical/pca path for tag '{args.tag}'")
    # RAW memmap (no .npy header) to match how the pipeline reads reduced tags
    # (config.load_memmap = np.memmap + shape.json). Using open_memmap here wrote
    # a 128-byte .npy header that offset every row into garbage (2026-07-08 bug).
    tmp = out_path + ".tmp"
    out = np.memmap(tmp, dtype=np.float16, mode="w+", shape=(N, D))

    t0 = time.time()
    for s in range(0, N, args.chunk):
        e = min(s + args.chunk, N)
        z = np.ascontiguousarray(mm[s:e]).astype(np.float32)
        z /= np.clip(np.linalg.norm(z, axis=1, keepdims=True), 1e-8, None)
        zc = z - zmean
        veg_comp = (zc @ B_veg) @ B_veg.T
        arch_comp = (zc @ B_arch) @ B_arch.T
        zt = z + (lv - 1.0) * veg_comp + (la - 1.0) * arch_comp
        zt /= np.clip(np.linalg.norm(zt, axis=1, keepdims=True), 1e-8, None)
        out[s:e] = zt.astype(np.float16)
        if s % (args.chunk * 5) == 0:
            print(f"[materialize] {e:,}/{N:,} ({time.time()-t0:.0f}s)", flush=True)
    out.flush()
    del out
    os.replace(tmp, out_path)
    with open(shape_path, "w") as f:
        json.dump({"shape": [int(N), int(D)], "dtype": "float16"}, f)
    print(f"[materialize] wrote {out_path} (N={N:,}, λ_veg={lv}, λ_arch={la}) "
          f"in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
