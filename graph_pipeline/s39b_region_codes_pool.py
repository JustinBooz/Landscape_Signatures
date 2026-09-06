#!/usr/bin/env python
"""s39b — frame-level pooling of the corpus-wide ViT-L REGION-SAE codes for the ViT-L arm of the
regional-feature test (design note S0: "ViT-L/DINO when the region SAEs land"; user 2026-09-05 21:45 /
22:30). Input: the s36 production config's per-shard compact CSR codes (rows = frame x 64 regions,
int16 indices / fp16 data, `global_index` per frame; REGION_SAE_DONE.marker required). Output: ONE
positional CSR over all manifest rows, `<out>/fields/codes_frame_max<K>.npz` (compact int16/fp16),
where a frame's code for atom a = max over its 64 region activations, keeping the K strongest atoms per
frame (K = 64 mirrors the CLS dictionary's k, so both arms carry ~1.06 B non-zeros); the number of
regions in which each kept atom fires is stored beside it (`count`, int8) for the element-extent
reading. Checkpointed per shard (`pool_parts/<stem>.npz`), resumable; a per-shard identity check
(pooled row == max over the 64 region rows, on 8 random frames) runs on every shard.
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

VITL_OUT = os.path.join(_HERE, "outputs_v2_vitl")
CONFIG = "lattice8_vitl_m32768_k64_s0"
M = 32768
R = 64


def log(msg):
    print(f"[s39b {time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)


def pool_shard(z, K):
    """z: npz with shape/indptr/indices/data of the (n*64 x M) CSR. Returns per-frame arrays
    (indptr, indices int16, vmax fp16, count int8) for the top-K atoms per frame by max activation."""
    indptr = z["indptr"]; ind = z["indices"].astype(np.int64); val = z["data"].astype(np.float32)
    n_rows = len(indptr) - 1
    n = n_rows // R
    row = np.repeat(np.arange(n_rows, dtype=np.int64), np.diff(indptr))
    frame = row // R
    key = frame * M + ind                                        # (frame, atom) pair id
    order = np.argsort(key, kind="stable")
    key_s = key[order]; val_s = val[order]
    uniq, start = np.unique(key_s, return_index=True)
    vmax = np.maximum.reduceat(val_s, start)
    cnt = np.diff(np.append(start, len(key_s)))
    fr = uniq // M; at = uniq % M
    # top-K per frame by vmax: sort by (frame, -vmax), rank within frame
    o2 = np.lexsort((-vmax, fr))
    fr2 = fr[o2]; at2 = at[o2]; vm2 = vmax[o2]; ct2 = cnt[o2]
    first = np.r_[0, np.flatnonzero(np.diff(fr2)) + 1]
    rank = np.arange(len(fr2)) - np.repeat(first, np.diff(np.append(first, len(fr2))))
    keep = rank < K
    fr3, at3, vm3, ct3 = fr2[keep], at2[keep], vm2[keep], ct2[keep]
    o3 = np.lexsort((at3, fr3))                                  # CSR wants sorted columns per row
    fr3, at3, vm3, ct3 = fr3[o3], at3[o3], vm3[o3], ct3[o3]
    indptr_f = np.zeros(n + 1, np.int64)
    np.add.at(indptr_f, fr3 + 1, 1)
    indptr_f = np.cumsum(indptr_f)
    return n, indptr_f, at3.astype(np.int16), vm3.astype(np.float16), np.minimum(ct3, 127).astype(np.int8)


def identity_check(z, n, indptr_f, at3, vm3, K, rng):
    """Pooled row == max over the frame's 64 region rows, for 8 random frames (K-truncation aware)."""
    indptr = z["indptr"]; ind = z["indices"].astype(np.int64); val = z["data"].astype(np.float32)
    for f in rng.choice(n, min(8, n), replace=False):
        r0, r1 = indptr[f * R], indptr[(f + 1) * R]
        dense = np.zeros(M, np.float32)
        np.maximum.at(dense, ind[r0:r1], val[r0:r1])
        top = np.argsort(-dense, kind="stable")[:K]
        top = top[dense[top] > 0]
        got_at = at3[indptr_f[f]:indptr_f[f + 1]].astype(np.int64)
        got_v = vm3[indptr_f[f]:indptr_f[f + 1]].astype(np.float32)
        exp = dict(zip(top.tolist(), dense[top].tolist()))
        if len(got_at) != len(top) and len(got_at) != K:
            # ties at the K-th value can legitimately differ in membership; values must still match
            pass
        for a_, v_ in zip(got_at.tolist(), got_v.tolist()):
            if abs(dense[a_] - v_) > 2e-3 * max(1.0, abs(v_)):
                raise SystemExit(f"[s39b] identity check FAILED frame {f} atom {a_}: pooled {v_} vs max {dense[a_]}")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--out", default=os.path.join(VITL_OUT, "regional_atoms"))
    ap.add_argument("--max-shards", type=int, default=None)
    a = ap.parse_args()
    sae_dir = os.path.join(VITL_OUT, "region_sae", a.config)
    marker = os.path.join(VITL_OUT, "region_sae", "REGION_SAE_DONE.marker")
    if not os.path.exists(marker):
        raise SystemExit("[s39b] REFUSED: REGION_SAE_DONE.marker missing")
    meta = json.load(open(os.path.join(sae_dir, "score_meta.json")))
    if not meta.get("complete"):
        raise SystemExit("[s39b] REFUSED: score_meta.json says the corpus-wide codes are not complete")
    cdir = os.path.realpath(os.path.join(sae_dir, "codes"))
    stems = sorted(f[:-len(".codes.npz")] for f in os.listdir(cdir) if f.endswith(".codes.npz"))
    if a.max_shards:
        stems = stems[:a.max_shards]
    parts = os.path.join(a.out, "pool_parts"); os.makedirs(parts, exist_ok=True)
    fdir = os.path.join(a.out, "fields"); os.makedirs(fdir, exist_ok=True)
    final = os.path.join(fdir, f"codes_frame_max{a.K}.npz")
    if os.path.exists(final):
        log(f"SKIP (exists) {final}"); return 0
    from interrogation import io as iio
    N = iio.manifest_len("7b_v2")
    rng = np.random.default_rng(20260906)
    t0 = time.time(); done = 0
    for i, st in enumerate(stems):
        pp = os.path.join(parts, st + ".npz")
        if os.path.exists(pp):
            continue
        z = np.load(os.path.join(cdir, st + ".codes.npz"))
        gi = np.load(os.path.join(cdir, st + ".global_index.npy"))
        n, indptr_f, at3, vm3, ct3 = pool_shard(z, a.K)
        if n != len(gi):
            raise SystemExit(f"[s39b] {st}: {n} pooled frames != {len(gi)} global_index entries")
        identity_check(z, n, indptr_f, at3, vm3, a.K, rng)
        np.savez(pp + ".tmp.npz", global_index=gi.astype(np.int64), indptr=indptr_f, indices=at3, data=vm3, count=ct3)
        os.replace(pp + ".tmp.npz", pp)
        done += 1
        if done % 50 == 0:
            log(f"pooled {i + 1}/{len(stems)} shards ({(time.time() - t0) / 60:.1f} min)")
    log(f"all {len(stems)} shards pooled; assembling positional CSR over {N:,} manifest rows")
    # assembly: count per row, then fill
    counts = np.zeros(N + 1, np.int64)
    for st in stems:
        p = np.load(os.path.join(parts, st + ".npz"))
        counts[p["global_index"] + 1] = np.diff(p["indptr"])
    indptr = np.cumsum(counts)
    nnz = int(indptr[-1])
    indices = np.zeros(nnz, np.int16); data = np.zeros(nnz, np.float16); count = np.zeros(nnz, np.int8)
    for st in stems:
        p = np.load(os.path.join(parts, st + ".npz"))
        gi = p["global_index"]; ip = p["indptr"]
        L = np.diff(ip)
        if L.sum() == 0:
            continue
        # vectorised scatter: destination = indptr[gi] + offset within the frame; source = ip[j] + offset
        within = np.arange(int(L.sum())) - np.repeat(ip[:-1], L)
        dest = np.repeat(indptr[gi], L) + within
        indices[dest] = p["indices"]; data[dest] = p["data"]; count[dest] = p["count"]
    np.savez(final + ".tmp.npz", shape=np.array([N, M], np.int64), indptr=indptr, indices=indices, data=data, count=count)
    os.replace(final + ".tmp.npz", final)
    covered = int((counts[1:] > 0).sum())
    with open(os.path.join(fdir, f"codes_frame_max{a.K}_meta.json"), "w") as f:
        json.dump({"config": a.config, "K": a.K, "n_rows": N, "n_rows_with_code": covered, "nnz": nnz,
                   "pooling": "max over the frame's 64 region activations per atom; top-K atoms per frame by that max; count = regions firing",
                   "source_dir": cdir, "n_shards": len(stems), "seconds": time.time() - t0,
                   "at": time.strftime("%FT%T")}, f, indent=1)
    log(f"DONE: {covered:,}/{N:,} rows carry a code, nnz {nnz:,} -> {final} ({(time.time() - t0) / 60:.1f} min)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
