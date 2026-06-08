"""
Representative image sampler for visual analysis.
=================================================
Draws ~100k images from the original WebDataset tar shards, stratified by the
reference Leiden macro-clustering (proportional to cluster size, with a per-cluster
floor so small clusters are still represented).

Identity-based extraction: each manifest row maps to a tar member named
    {sample_key}.{image_type}.jpg
inside the tar {embedding_file with .pt->.tar}. No fragile index heuristics.

Drive-aware + resumable: the sample PLAN is computed once and persisted. On each
run we extract whatever tars are currently mounted and skip already-extracted
images. Re-run after mounting the remaining external drives to fill the gaps.
"""

import os
import glob
import json
import tarfile
import argparse
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
OUTPUTS_DIR = "/home/jubooz/landscape_signatures/graph_pipeline/outputs"
MANIFEST    = os.path.join(OUTPUTS_DIR, "manifest.parquet")
LABELS      = os.path.join(OUTPUTS_DIR, "cluster_labels_leiden.parquet")
REF_COL     = "leiden_k100_gsnn_jaccard_res100_seed0"   # 157-cluster macro reference

OUT_DIR     = "/home/jubooz/landscape_signatures/representative_sample"
IMG_DIR     = os.path.join(OUT_DIR, "images")
PLAN_PATH   = os.path.join(OUT_DIR, "sample_plan.parquet")
INDEX_PATH  = os.path.join(OUT_DIR, "index.parquet")

TOTAL_TARGET = 100_000
FLOOR        = 300        # min images per cluster (capped at cluster size)
RANDOM_STATE = 42

# All known shard roots; only those that currently exist are used per run.
SHARD_ROOTS = [
    "/media/jubooz/External_2/finished_shards",
    "/media/jubooz/New Volume/shards",
    "/media/jubooz/External_1/Shards",
    "/media/jubooz/EXTERNAL_3",
]


def discover_tars():
    """Map tar basename -> absolute path across all currently-mounted roots."""
    tar_map = {}
    for root in SHARD_ROOTS:
        if not os.path.isdir(root):
            continue
        for p in glob.glob(os.path.join(root, "*.tar")):
            tar_map.setdefault(os.path.basename(p), p)
    return tar_map


def build_plan():
    """Compute the stratified sample plan once and persist it."""
    print("Loading manifest + reference labels...")
    man = pd.read_parquet(MANIFEST, columns=[
        "image_id", "embedding_file", "sample_key", "image_type",
        "lat", "lon", "source", "source_dataset",
    ])
    lab = pd.read_parquet(LABELS, columns=["image_id", REF_COL])
    df = man.merge(lab, on="image_id", how="inner")
    df = df.rename(columns={REF_COL: "cluster"})
    df = df[df["sample_key"].notna() & df["image_type"].notna()].copy()
    print(f"  joined rows: {len(df):,}")

    # ---- proportional + floor allocation ----
    sizes = df["cluster"].value_counts().sort_index()
    clusters = sizes.index.to_numpy()
    sz = sizes.to_numpy().astype(np.int64)
    N = sz.sum()
    base = np.minimum(FLOOR, sz)
    rem = TOTAL_TARGET - int(base.sum())
    if rem > 0:
        headroom = sz - base
        denom = headroom.sum()
        prop = np.floor(rem * headroom / denom).astype(np.int64) if denom > 0 else np.zeros_like(sz)
        prop = np.minimum(prop, headroom)
        alloc = base + prop
    else:
        # floor already exceeds target: scale floors down proportionally
        alloc = np.floor(TOTAL_TARGET * sz / N).astype(np.int64)
        alloc = np.maximum(alloc, 1)
    alloc_map = dict(zip(clusters.tolist(), alloc.tolist()))
    print(f"  allocation total: {int(alloc.sum()):,} across {len(clusters)} clusters "
          f"(floor={FLOOR}, min={int(alloc.min())}, max={int(alloc.max())})")

    # ---- sample rows per cluster ----
    parts = []
    for c, g in df.groupby("cluster", sort=True):
        n = min(alloc_map[c], len(g))
        parts.append(g.sample(n=n, random_state=RANDOM_STATE))
    plan = pd.concat(parts, ignore_index=True)

    plan["tar"] = plan["embedding_file"].str.replace(".pt", ".tar", regex=False)
    plan["member"] = plan["sample_key"] + "." + plan["image_type"] + ".jpg"
    plan["out_filename"] = (
        "cluster_" + plan["cluster"].astype(str).str.zfill(3) + "/"
        + plan["sample_key"] + "__" + plan["image_type"] + ".jpg"
    )
    os.makedirs(OUT_DIR, exist_ok=True)
    plan.to_parquet(PLAN_PATH, index=False)
    print(f"  plan written: {PLAN_PATH} ({len(plan):,} rows)")
    return plan


def extract(plan, tar_map):
    os.makedirs(IMG_DIR, exist_ok=True)
    needed_tars = sorted(plan["tar"].unique())
    present = [t for t in needed_tars if t in tar_map]
    missing = [t for t in needed_tars if t not in tar_map]
    print(f"tars needed: {len(needed_tars)} | mounted: {len(present)} | "
          f"not mounted: {len(missing)}")

    extracted = 0
    already = 0
    failed = 0
    by_tar = {t: g for t, g in plan.groupby("tar")}
    for i, tar_name in enumerate(present):
        g = by_tar[tar_name]
        tar_path = tar_map[tar_name]
        try:
            with tarfile.open(tar_path, "r:") as tf:
                for row in g.itertuples(index=False):
                    out_path = os.path.join(IMG_DIR, row.out_filename)
                    if os.path.exists(out_path):
                        already += 1
                        continue
                    try:
                        fobj = tf.extractfile(row.member)
                        if fobj is None:
                            failed += 1
                            continue
                        data = fobj.read()
                    except KeyError:
                        failed += 1
                        continue
                    os.makedirs(os.path.dirname(out_path), exist_ok=True)
                    tmp = out_path + ".tmp"
                    with open(tmp, "wb") as f:
                        f.write(data)
                    os.rename(tmp, out_path)
                    extracted += 1
        except Exception as e:
            print(f"  ! error reading {tar_name}: {e}")
            continue
        if (i + 1) % 100 == 0:
            print(f"  [{i+1}/{len(present)}] tars done | extracted={extracted:,} "
                  f"already={already:,} failed={failed}")

    print(f"\nDONE this run: extracted={extracted:,} already_present={already:,} "
          f"failed_lookup={failed}")
    if missing:
        roots_needed = sorted({m.split('-')[1] if '-' in m else m for m in missing})
        print(f"Still missing {len(missing)} tars (on unmounted drives). "
              f"Mount the remaining drives and re-run to fill the gaps.")
    return extracted, already, missing


def write_index(plan, tar_map):
    """Record which planned images actually exist on disk now."""
    exists = plan["out_filename"].map(
        lambda fn: os.path.exists(os.path.join(IMG_DIR, fn)))
    idx = plan.copy()
    idx["extracted"] = exists.values
    idx.to_parquet(INDEX_PATH, index=False)
    done = int(idx["extracted"].sum())
    print(f"index written: {INDEX_PATH} | extracted {done:,}/{len(idx):,} "
          f"({100*done/len(idx):.1f}%)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild-plan", action="store_true",
                    help="force recompute the sample plan (default: reuse if present)")
    args = ap.parse_args()

    tar_map = discover_tars()
    print(f"mounted tars discovered: {len(tar_map)}")

    if os.path.exists(PLAN_PATH) and not args.rebuild_plan:
        print(f"reusing existing plan: {PLAN_PATH}")
        plan = pd.read_parquet(PLAN_PATH)
    else:
        plan = build_plan()

    extract(plan, tar_map)
    write_index(plan, tar_map)


if __name__ == "__main__":
    main()
