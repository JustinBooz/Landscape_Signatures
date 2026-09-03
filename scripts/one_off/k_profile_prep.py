#!/usr/bin/env python
"""k_profile_prep.py — prep for the H0 k-profile package (user-accepted, 2026-08-07):
(1) battery k=50 certification match: per D=4096 battery dataset, a symlink farm dir
    (memmap/manifest/truth linked) + k=50 prefix kNN files, so s07i --k 50 runs there
    without touching the certified k=100 artifacts;
(2) v2 7B k-prefix files (k=5,10,25 sliced from the k=50 artifact).
Prefix property: s04 neighbor lists are similarity-sorted, so cols [:k'] of a k file
ARE the k' kNN (the convention s04_production_recall already relies on via from_k_file).
"""
import os
import numpy as np

GP = "/home/jubooz/landscape_signatures/graph_pipeline"
BATTERY = f"{GP}/outputs_synthetic_opdim4096"
FARM = f"{GP}/outputs_synthetic_opdim4096_k50cert"
DATASETS = ["blobs12", "continuum1d", "humpedcontinuum", "rampcontinuum", "bridged3"]
LINK_NAMES = ["embeddings_normed.mmap", "embeddings_normed_shape.json",
              "manifest.parquet", "truth.json", "true_labels.npy"]


def prefix_files(src_dir, tag, from_k, to_ks, dst_dir=None):
    dst_dir = dst_dir or src_dir
    nbr = np.load(f"{src_dir}/neighbors_k{from_k}_{tag}.npy", mmap_mode="r")
    dst = np.load(f"{src_dir}/distances_k{from_k}_{tag}.npy", mmap_mode="r")
    for k in to_ks:
        np_out = f"{dst_dir}/neighbors_k{k}_{tag}.npy"
        if os.path.exists(np_out):
            print(f"  exists, skip: {np_out}")
            continue
        np.save(np_out, np.ascontiguousarray(nbr[:, :k]))
        np.save(f"{dst_dir}/distances_k{k}_{tag}.npy", np.ascontiguousarray(dst[:, :k]))
        print(f"  wrote k={k} prefix in {dst_dir}")


def main():
    # (1) battery farms + k=50 prefixes
    for name in DATASETS:
        src = f"{BATTERY}/{name}"
        dst = f"{FARM}/{name}"
        os.makedirs(f"{dst}/logs", exist_ok=True)
        for ln in LINK_NAMES:
            sp, dp = f"{src}/{ln}", f"{dst}/{ln}"
            if os.path.exists(sp) and not os.path.exists(dp):
                os.symlink(sp, dp)
        print(f"[farm] {name}")
        prefix_files(src, "native4096", 100, [50], dst_dir=dst)
    # (2) v2 7B prefixes beside the real artifacts
    print("[v2 7B]")
    prefix_files(f"{GP}/outputs_v2_7b", "native4096", 50, [5, 10, 25])


if __name__ == "__main__":
    main()
