"""
Cross-variant row alignment map (the 2026-06-05 alignment-bug fix).
====================================================================
PROBLEM. ``image_id`` is positional (``{source}_{shardnum}_{row:06d}``), but the
per-variant extraction scripts wrote rows of the SAME tar shard in DIFFERENT
orders: ``extract_vith16plus_embeddings.py`` appends pair-interleaved
(img1,img2,img1,img2,…) while ``extract_7b_embeddings.py`` appends whole
batches (48 img1s then the same pairs' 48 img2s → "blocked-48"). So the same
image_id names DIFFERENT physical images across backbones, and every
cross-backbone comparison keyed on image_id (s07e's ``leiden_cross_backbone``
axis) compared misaligned frames. Verified empirically: identical per-shard
coordinate multisets, ``rowwise_equal=False``, and the blocked-48 permutation
matches ``dataset-unified`` shards at exactly 1.0000.

FIX. For every shard stem common to both variants, find the within-shard
permutation 7b_row → vith_row among a family of structural hypotheses and
accept it only if EVERY row's float32 coordinates match EXACTLY under it.
The hub identity space is the **vith16plus image_id** (vith order is the sane
pair-interleaved one, and vith shards carry ``sample_keys`` for future exact
key-based joins, e.g. vjepa2).

Hypotheses (B = producer batch size; n_pairs = rows/2):
  * ``interleave``  — identical order (vith-style writers).
  * ``blocked{B}``  — batches of B pairs; per batch: B img1 rows then B img2
    rows (the 7b writer with BATCH_SIZE=B; last batch partial).
Shards where no hypothesis reaches 100% (some ``apple-recovery`` shards —
likely multi-worker nondeterminism) are mapped positionally=NONE and flagged
``confident=False``; downstream consumers MUST drop those rows (<1% of data).

Coordinate degeneracy note: coords are shared within a pair and across the
2 pairs of a pano quad, so coords alone cannot pick between two hypotheses
that both validate; the STRUCTURAL hypothesis (we know the producing code)
carries the semantics, coords only falsify. If >1 hypothesis validates on a
shard we keep priority order (interleave first) and count it in the report —
on real data unified shards validate blocked48 ONLY.

OUTPUT
  graph_pipeline/outputs/cross_variant_alignment.parquet
      image_id_7b | image_id_vith16plus | confident | method      (hub rows =
      every vith row; 7b-side NaN for vith-only shards / unsolved shards)
  graph_pipeline/outputs/cross_variant_alignment_report.json

``--add-vjepa2`` (run AFTER vjepa2 extraction + s01): exact key-based join of
training_data_vjepa2 shards' (stem, sample_key, image_type) against the vith
shards' keys — no hypothesis needed — adds an ``image_id_vjepa2`` column.

Usage:
    conda run -n baukultur_vpr python scripts/one_off/build_cross_variant_rowmap.py
    conda run -n baukultur_vpr python scripts/one_off/build_cross_variant_rowmap.py --add-vjepa2
"""

import argparse
import glob
import json
import os
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd
import torch

BASE = "/home/jubooz/landscape_signatures"
PT_7B = os.path.join(BASE, "training_data_7b")
PT_VH = os.path.join(BASE, "training_data_vith16plus")
PT_VJ = os.path.join(BASE, "training_data_vjepa2")
OUT_DIR = os.path.join(BASE, "graph_pipeline", "outputs")
MAP_PATH = os.path.join(OUT_DIR, "cross_variant_alignment.parquet")
REPORT_PATH = os.path.join(OUT_DIR, "cross_variant_alignment_report.json")

BLOCKED_BS = [48, 64, 32, 16, 24, 96, 8, 40, 50, 128]


def source_dataset_of(stem):
    return "apple-recovery" if "apple-recovery" in stem else (
        "unified" if "unified" in stem else "unknown")


def image_ids_for(stem, n):
    """Reconstruct the positional image_ids s01_manifest assigns to this shard."""
    sd = source_dataset_of(stem)
    num = stem.replace(".pt", "").split("-")[-1]
    return [f"{sd}_{num}_{i:06d}" for i in range(n)]


def perm_blocked(n, B):
    """7b row -> vith row under the blocked-B hypothesis (vith = interleaved)."""
    n_pairs = n // 2
    perm = np.empty(n, dtype=np.int64)
    r = 0
    p0 = 0
    while p0 < n_pairs:
        bsz = min(B, n_pairs - p0)
        for j in range(bsz):
            perm[r] = 2 * (p0 + j)
            r += 1
        for j in range(bsz):
            perm[r] = 2 * (p0 + j) + 1
            r += 1
        p0 += bsz
    return perm


def load_pt(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def solve_shard(c7, cv):
    """Return (method, perm or None, n_valid_hypotheses)."""
    n = len(c7)
    valid = []
    if len(cv) == n and bool(np.all(c7 == cv)):
        valid.append(("interleave", None))          # identity
    if len(cv) == n and n % 2 == 0:
        for B in BLOCKED_BS:
            p = perm_blocked(n, B)
            if bool(np.all(c7 == cv[p])):
                valid.append((f"blocked{B}", p))
                break                               # smallest-index hit is the producer's B
    if not valid:
        return "unsolved", None, 0
    return valid[0][0], valid[0][1], len(valid)


def build_base_map():
    t0 = time.time()
    stems_7b = {os.path.basename(p) for p in glob.glob(os.path.join(PT_7B, "*.pt"))}
    stems_vh = sorted(os.path.basename(p) for p in glob.glob(os.path.join(PT_VH, "*.pt")))
    common = [s for s in stems_vh if s in stems_7b]
    vith_only = [s for s in stems_vh if s not in stems_7b]
    print(f"[rowmap] shards: 7b={len(stems_7b)} vith={len(stems_vh)} "
          f"common={len(common)} vith_only={len(vith_only)}")

    # manifests for the image_id reconstruction guard
    man7 = pd.read_parquet(os.path.join(OUT_DIR, "manifest.parquet"),
                           columns=["image_id", "embedding_file"])
    manv = pd.read_parquet(os.path.join(BASE, "graph_pipeline",
                                        "outputs_vith16plus", "manifest.parquet"),
                           columns=["image_id", "embedding_file"])
    ids7_by_file = {k: v["image_id"].to_numpy()
                    for k, v in man7.groupby("embedding_file", sort=False)}
    idsv_by_file = {k: v["image_id"].to_numpy()
                    for k, v in manv.groupby("embedding_file", sort=False)}
    del man7, manv

    rows_v, rows_7, rows_conf, rows_method = [], [], [], []
    method_counts = Counter()
    multi_valid_shards = 0
    n_unsolved_rows = 0

    for i, stem in enumerate(stems_vh):
        dv = load_pt(os.path.join(PT_VH, stem))
        cv = dv["coords"].numpy()
        nv = len(cv)
        ids_v = image_ids_for(stem, nv)
        # ---- guard: reconstruction must match the actual manifest ----
        ref_v = idsv_by_file.get(stem)
        assert ref_v is not None and len(ref_v) == nv and ref_v[0] == ids_v[0] \
            and ref_v[-1] == ids_v[-1], f"vith image_id reconstruction mismatch: {stem}"

        if stem not in stems_7b:
            rows_v.extend(ids_v)
            rows_7.extend([None] * nv)
            rows_conf.extend([False] * nv)
            rows_method.extend(["vith_only"] * nv)
            method_counts["vith_only"] += 1
            del dv
            continue

        d7 = load_pt(os.path.join(PT_7B, stem))
        c7 = d7["coords"].numpy()
        n7 = len(c7)
        ids_7 = image_ids_for(stem, n7)
        ref_7 = ids7_by_file.get(stem)
        assert ref_7 is not None and len(ref_7) == n7 and ref_7[0] == ids_7[0] \
            and ref_7[-1] == ids_7[-1], f"7b image_id reconstruction mismatch: {stem}"

        method, perm, n_valid = solve_shard(c7, cv)
        method_counts[method] += 1
        if n_valid > 1:
            multi_valid_shards += 1

        # hub rows = vith rows, in vith order
        id7_for_vrow = [None] * nv
        if method == "interleave":
            for r in range(min(n7, nv)):
                id7_for_vrow[r] = ids_7[r]
        elif perm is not None:                      # blocked{B}: perm[7b_row] = vith_row
            for r7 in range(n7):
                id7_for_vrow[perm[r7]] = ids_7[r7]
        else:                                       # unsolved
            n_unsolved_rows += nv

        conf = method != "unsolved"
        rows_v.extend(ids_v)
        rows_7.extend(id7_for_vrow)
        rows_conf.extend([conf] * nv)
        rows_method.extend([method] * nv)
        del dv, d7

        if (i + 1) % 500 == 0:
            print(f"[rowmap]   {i+1}/{len(stems_vh)} shards "
                  f"({time.time()-t0:.0f}s) methods={dict(method_counts)}")

    df = pd.DataFrame({
        "image_id_vith16plus": pd.array(rows_v, dtype="string"),
        "image_id_7b": pd.array(rows_7, dtype="string"),
        "confident": np.asarray(rows_conf, dtype=bool),
        "method": pd.Categorical(rows_method),
    })
    n_conf = int(df["confident"].sum())
    report = {
        "built": time.strftime("%F %T"),
        "n_rows_hub_vith": len(df),
        "n_confident": n_conf,
        "pct_confident": round(100.0 * n_conf / len(df), 3),
        "n_unsolved_rows": int(n_unsolved_rows),
        "shard_method_counts": dict(method_counts),
        "shards_with_multiple_valid_hypotheses": int(multi_valid_shards),
        "hypotheses_tested": ["interleave"] + [f"blocked{b}" for b in BLOCKED_BS],
        "criterion": "exact float32 coords equality on EVERY row of the shard",
        "elapsed_s": round(time.time() - t0, 1),
    }
    df.to_parquet(MAP_PATH + ".tmp", index=False)
    os.rename(MAP_PATH + ".tmp", MAP_PATH)
    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[rowmap] wrote {MAP_PATH}\n[rowmap] report: {json.dumps(report, indent=2)}")
    return df, report


def add_vjepa2():
    """Exact key-based join: vjepa2 rows -> vith rows via (stem, sample_key, image_type).

    Both shard sets carry sample_keys/image_type (the vjepa2 extractor writes them
    pair-interleaved like vith), so this needs NO layout hypothesis. Any key absent
    from vith (shouldn't happen) stays unmapped.
    """
    t0 = time.time()
    assert os.path.exists(MAP_PATH), "run the base map first"
    df = pd.read_parquet(MAP_PATH)
    stems_vj = sorted(os.path.basename(p) for p in glob.glob(os.path.join(PT_VJ, "*.pt")))
    print(f"[rowmap+vjepa2] {len(stems_vj)} vjepa2 shards")

    # hub lookup: (stem, sample_key, image_type) -> vith image_id. Built per shard
    # to keep memory flat.
    vj_id_by_vith_id = {}
    n_unmatched = 0
    for i, stem in enumerate(stems_vj):
        pv = os.path.join(PT_VH, stem)
        dj = load_pt(os.path.join(PT_VJ, stem))
        ids_j = image_ids_for(stem, len(dj["coords"]))
        if not os.path.exists(pv):
            n_unmatched += len(ids_j)
            del dj
            continue
        dv = load_pt(pv)
        ids_v = image_ids_for(stem, len(dv["coords"]))
        vmap = {(k, t): iv for k, t, iv in
                zip(dv["sample_keys"], dv["image_type"], ids_v)}
        for k, t, ij in zip(dj["sample_keys"], dj["image_type"], ids_j):
            iv = vmap.get((k, t))
            if iv is None:
                n_unmatched += 1
            else:
                vj_id_by_vith_id[iv] = ij
        del dj, dv
        if (i + 1) % 500 == 0:
            print(f"[rowmap+vjepa2]   {i+1}/{len(stems_vj)} ({time.time()-t0:.0f}s)")

    df["image_id_vjepa2"] = df["image_id_vith16plus"].map(vj_id_by_vith_id).astype("string")
    n_have = int(df["image_id_vjepa2"].notna().sum())
    df.to_parquet(MAP_PATH + ".tmp", index=False)
    os.rename(MAP_PATH + ".tmp", MAP_PATH)
    rep = json.load(open(REPORT_PATH))
    rep["vjepa2"] = {"added": time.strftime("%F %T"), "n_mapped": n_have,
                     "n_unmatched_vjepa2_rows": int(n_unmatched),
                     "join": "(stem, sample_key, image_type) exact"}
    with open(REPORT_PATH, "w") as f:
        json.dump(rep, f, indent=2)
    print(f"[rowmap+vjepa2] mapped {n_have:,} rows "
          f"({n_unmatched} unmatched) -> {MAP_PATH}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--add-vjepa2", action="store_true",
                    help="extend an existing map with the vjepa2 column (exact key join)")
    args = ap.parse_args()
    if args.add_vjepa2:
        add_vjepa2()
    else:
        if os.path.exists(MAP_PATH):
            print(f"[rowmap] {MAP_PATH} exists — delete it to rebuild.")
            sys.exit(0)
        build_base_map()
