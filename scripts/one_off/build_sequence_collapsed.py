#!/usr/bin/env python
"""build_sequence_collapsed — M2(ii) dataset: ONE representative per capture
SEQUENCE, full corpus. Registered operationalization (recorded in
GEOMETRY_TEST_PROGRAMME §7 at run time): sequence = connected component of
frames linked within 200 m, inside a capture-session group
(source, camera_make, camera_model, capture DAY; missing fields -> the
source's tar file as session proxy). Aggressive collapse is CONSERVATIVE for
the chain test: if connectivity survives, along-track chains are not the glue.
Representative = lowest row index (M4 convention). Output mirrors
build_scene_collapsed: outputs_synthetic/seq_collapsed_7b/{embeddings_normed
.mmap, shape json, manifest.parquet, subset_meta.json}."""
import json
import os
import sys

import numpy as np
import pandas as pd

R = "/home/jubooz/landscape_signatures"
SRC = f"{R}/graph_pipeline/outputs_v2_7b"
OUT = f"{R}/graph_pipeline/outputs_synthetic/seq_collapsed_7b"
LINK_M = 200.0


def log(m):
    print(f"[m2ii] {m}", flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    man = pd.read_parquet(
        f"{SRC}/manifest.parquet",
        columns=["lv95_easting", "lv95_northing", "source", "camera_make",
                 "camera_model", "capture_date", "embedding_file",
                 "is_zero_vector"])
    n = len(man)
    e = man.lv95_easting.to_numpy(np.float64)
    no = man.lv95_northing.to_numpy(np.float64)
    ok = np.isfinite(e) & np.isfinite(no) & ~man.is_zero_vector.to_numpy(bool)
    day = pd.to_datetime(man.capture_date, errors="coerce").dt.strftime("%Y%m%d")
    sess = (man.source.astype(str) + "|" +
            man.camera_make.astype(str).fillna("") + "|" +
            man.camera_model.astype(str).fillna("") + "|" +
            day.fillna(man.embedding_file.astype(str)))
    sess_code = pd.factorize(sess)[0].astype(np.int64)
    del man, sess, day
    log(f"{n:,} rows, {ok.sum():,} usable, {sess_code.max()+1:,} sessions")

    # spatial chaining within session: grid at LINK_M; link cell + 8 neighbors
    rows = np.flatnonzero(ok)
    gx = np.floor(e[rows] / LINK_M).astype(np.int64)
    gy = np.floor(no[rows] / LINK_M).astype(np.int64)
    key = (sess_code[rows] << 42) ^ (gx << 21) ^ gy   # composite bucket key
    order = np.argsort(key, kind="stable")
    parent = np.arange(len(rows))

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # union within identical buckets
    ks = key[order]
    same = np.flatnonzero(ks[1:] == ks[:-1])
    for i in same:
        union(order[i], order[i + 1])
    log(f"in-bucket unions done ({len(same):,})")
    # union across neighboring cells within the same session
    bucket_first = {}
    for idx in order:
        bucket_first.setdefault((sess_code[rows[idx]], gx[idx], gy[idx]), idx)
    cnt = 0
    for (s, cx, cy), idx in bucket_first.items():
        for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
            j = bucket_first.get((s, cx + dx, cy + dy))
            if j is not None:
                union(idx, j)
                cnt += 1
    log(f"cross-bucket unions done ({cnt:,})")

    roots = np.array([find(i) for i in range(len(rows))])
    seq_id = pd.factorize(roots)[0]
    n_seq = seq_id.max() + 1
    rep_local = np.full(n_seq, np.iinfo(np.int64).max, np.int64)
    np.minimum.at(rep_local, seq_id, rows)
    log(f"{n_seq:,} sequences from {len(rows):,} frames "
        f"({len(rows)/n_seq:.1f} frames/sequence)")

    shp = json.load(open(f"{SRC}/embeddings_normed_shape.json"))
    d = int(shp["shape"][1])
    emb = np.memmap(f"{SRC}/embeddings_normed.mmap", dtype=np.float16,
                    mode="r", shape=(n, d))
    rep_rows = np.sort(rep_local)
    out_mm = np.memmap(f"{OUT}/embeddings_normed.mmap", dtype=np.float16,
                       mode="w+", shape=(n_seq, d))
    CH = 200_000
    for s in range(0, n_seq, CH):
        out_mm[s:s + CH] = emb[rep_rows[s:s + CH]]
        if (s // CH) % 5 == 0:
            log(f"  gather {s:,}/{n_seq:,}")
    out_mm.flush()
    json.dump({"shape": [int(n_seq), d], "dtype": "float16", "complete": True},
              open(f"{OUT}/embeddings_normed_shape.json", "w"))
    man2 = pd.read_parquet(f"{SRC}/manifest.parquet").iloc[rep_rows] \
        .reset_index(drop=True)
    man2["source_global_index"] = rep_rows
    man2.to_parquet(f"{OUT}/manifest.parquet", index=False)
    json.dump({"kind": "sequence_collapsed", "link_m": LINK_M,
               "session_key": "source|camera_make|camera_model|day"
                              " (fallback: embedding_file)",
               "n_frames": int(n), "n_usable": int(ok.sum()),
               "n_sequences": int(n_seq),
               "representative": "lowest row index (M4 convention)"},
              open(f"{OUT}/subset_meta.json", "w"), indent=2)
    log(f"wrote {OUT} ({n_seq:,} representatives)")


if __name__ == "__main__":
    main()
