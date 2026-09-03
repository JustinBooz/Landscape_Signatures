#!/usr/bin/env python
"""Corpus-wide mapillary_expansion identity screening (registered follow-up,
campaign amendment 2026-08-14: expansion frames must pass per-frame re-embed
>= 0.90 cos vs stored before ANY pixel-joined use).

Design: SEQUENTIAL tar streaming (never per-frame random access), the PROVEN
resolution convention (embedding_file -> tar basename; member stem =
sample_key + image_type; NEVER image_id row order), the CANONICAL preprocess
via ws3d's load_crop01 on /dev/shm temp files (byte-identical to the
campaign screen), per-tar parquet parts = the checkpoint (resume skips done
tars). GPU via CUDA_VISIBLE_DEVICES (launcher pins the device)."""
import glob
import json
import os
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

R = "/home/jubooz/landscape_signatures"
sys.path.insert(0, f"{R}/graph_pipeline")
from s30_extract_images import TAR_ROOTS, tar_basename  # proven conventions
from ws3d_causal_ablation import _load_dino7b, load_crop01, IMAGENET_MEAN, \
    IMAGENET_STD  # canonical 518 crop + model path

PARTS = f"{R}/v2_data/curation/expansion_screen_parts"
BATCH = 32
SHM = "/dev/shm/exp_screen"


def log(m):
    print(f"[screen] {m}", flush=True)


def main():
    import torch
    os.makedirs(PARTS, exist_ok=True)
    os.makedirs(SHM, exist_ok=True)
    man = pd.read_parquet(
        f"{R}/graph_pipeline/outputs_v2_7b/manifest.parquet",
        columns=["image_uid", "source", "embedding_file", "sample_key",
                 "image_type"])
    man["row"] = np.arange(len(man))
    E = man[man.source == "mapillary_expansion"]
    log(f"{len(E):,} expansion frames of {len(man):,} corpus rows")
    del man
    shape = json.load(open(
        f"{R}/graph_pipeline/outputs_v2_7b/embeddings_normed_shape.json"))["shape"]
    emb = np.memmap(f"{R}/graph_pipeline/outputs_v2_7b/embeddings_normed.mmap",
                    dtype=np.float16, mode="r", shape=tuple(shape))
    # CANONICAL SOURCE PIN (2026-08-29). Every expansion tar basename exists in
    # TWO roots with DIFFERENT content (463 MB vs 808 MB). The first-wins glob
    # silently read the 463 MB copies, so the screen compared corrected
    # embeddings against different pixels and reported a fabricated ~9%
    # failure rate for three days. Measured verdict (40 frames, tar 000001):
    #   Data_1/native_corrected (808 MB): median cos 0.9986, pass@0.90 = 1.000
    #   v2_data/corrected_crops (463 MB): median cos 0.9918, pass@0.90 = 0.900
    # The 808 MB root is authoritative and is searched FIRST; a basename found
    # in more than one root is logged, never silently resolved.
    CANONICAL_FIRST = ["/media/jubooz/Data_1/v2_expansion_corrected/native_corrected"]
    roots = CANONICAL_FIRST + [r for r in TAR_ROOTS if r not in CANONICAL_FIRST]
    idx, seen_dup = {}, 0
    for root in roots:
        for p in glob.glob(os.path.join(root, "**", "*.tar"), recursive=True):
            b = os.path.basename(p)
            if b in idx:
                seen_dup += 1
                continue
            idx[b] = p
    log(f"tar index: {len(idx)} tars (canonical-root-first; "
        f"{seen_dup} duplicate basenames in secondary roots ignored)")
    E = E.assign(tar=[idx.get(tar_basename(f)) for f in E.embedding_file])
    no_tar = E[E.tar.isna()]
    if len(no_tar):
        log(f"WARNING: {len(no_tar):,} frames with no tar (recorded)")
        no_tar[["image_uid"]].assign(status="no_tar").to_parquet(
            f"{PARTS}/_no_tar.parquet", index=False)
    E = E[E.tar.notna()]
    groups = list(E.groupby("tar"))
    done = {os.path.basename(f)[:-8] for f in glob.glob(f"{PARTS}/*.parquet")}
    log(f"{len(groups)} tars; {len(done)} already done (resume)")

    model = _load_dino7b()
    mean = torch.tensor(np.array(IMAGENET_MEAN, np.float32).reshape(3, 1, 1)).cuda()
    std = torch.tensor(np.array(IMAGENET_STD, np.float32).reshape(3, 1, 1)).cuda()
    pool = ThreadPoolExecutor(6)

    def decode(args):
        i, data = args
        p = f"{SHM}/{os.getpid()}_{i}.jpg"
        with open(p, "wb") as f:
            f.write(data)
        try:
            return load_crop01(p)          # the canonical crop, byte-identical
        finally:
            os.unlink(p)

    # Two workers may share the tar list (2026-09-02: GPU 1 freed by dino.txt):
    # SCREEN_ORDER=reverse walks it from the end. Each tar is re-checked on
    # disk right before work (the start-time `done` set goes stale), so the two
    # meet in the middle with at most one tar computed twice. The reverse
    # worker exits at the meeting point and never logs "ALL TARS DONE" — that
    # sentinel belongs to the forward walk, which the missing-pass waiter greps.
    reverse = os.environ.get("SCREEN_ORDER", "forward") == "reverse"
    if reverse:
        groups = groups[::-1]
        log("REVERSE-ORDER worker")
    for tp, g in groups:
        key = os.path.splitext(os.path.basename(tp))[0]
        if key in done:
            continue
        if os.path.exists(f"{PARTS}/{key}.parquet"):
            if reverse:
                log(f"reverse worker met the forward walk at {key}; exiting")
                break
            continue
        want = {f"{r.sample_key}.{r.image_type}.jpg": (str(r.image_uid), int(r.row))
                for r in g.itertuples()}
        uids, rows, mats, errs = [], [], [], []
        try:
            with tarfile.open(tp) as tf:
                buf = []
                for mem in tf:
                    w = want.get(mem.name)
                    if w is None:
                        continue
                    buf.append((w, tf.extractfile(mem).read()))
                for (w, arr) in zip((b[0] for b in buf),
                                    pool.map(decode, enumerate(b[1] for b in buf))):
                    uids.append(w[0]); rows.append(w[1]); mats.append(arr)
        except Exception as e:
            log(f"TAR ERROR {key}: {e}")
            pd.DataFrame({"image_uid": [u for u, _ in want.values()],
                          "identity_cos": np.nan}).assign(
                status=f"tar_error").to_parquet(f"{PARTS}/{key}.parquet",
                                                index=False)
            continue
        cos = np.full(len(uids), np.nan)
        with torch.no_grad():
            for s in range(0, len(mats), BATCH):
                t = torch.stack([torch.from_numpy(m) for m in
                                 mats[s:s + BATCH]]).cuda()
                t = ((t - mean) / std).to(torch.bfloat16)
                e = torch.nn.functional.normalize(
                    model.forward_features(t)["x_norm_clstoken"].float(),
                    p=2, dim=-1).cpu().numpy()
                stored = np.asarray(emb[np.asarray(rows[s:s + BATCH])],
                                    dtype=np.float32)
                cos[s:s + len(e)] = (e * stored).sum(1)
        found = set(uids)
        miss = [u for u, _ in want.values() if u not in found]
        df = pd.DataFrame({"image_uid": uids, "identity_cos": cos,
                           "status": "ok"})
        if miss:
            df = pd.concat([df, pd.DataFrame(
                {"image_uid": miss, "identity_cos": np.nan,
                 "status": "member_missing"})])
        df.to_parquet(f"{PARTS}/{key}.parquet", index=False)
        frac = float((df.identity_cos >= 0.90).mean())
        log(f"{key}: {len(uids)}/{len(want)} embedded, pass@0.90 {frac:.4f}")
    if not reverse:
        log("ALL TARS DONE")
    else:
        log("reverse worker finished its walk")


if __name__ == "__main__":
    main()
