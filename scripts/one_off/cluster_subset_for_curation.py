#!/usr/bin/env python
"""cluster_subset_for_curation.py — group the Flickr/Commons core-subset embeddings so a human
labels CLUSTERS (a few dozen sheets) instead of individual images (300k).

Why: the content gate needs curated probe sets per class {landscape_scene, portrait_group,
indoor, document_artwork, screenshot_render}. Mining by seed-similarity needs seeds; clustering
needs nothing and surfaces the corpus's OWN groupings, including junk classes we did not
anticipate (the 2026-08-03 visual audit found orbital imagery and survey-stone documentation
projects — neither was on the class list).

This is CURATION SCAFFOLDING, not an instrument: no verdict, no gate, no registered output. The
labels a human puts on these clusters become the gate's probe sets.

Outputs (v2_data/curation/):
  clusters.parquet          row_key -> cluster id (all subset rows)
  montage_NN_<n>.jpg        24 random members per cluster, captioned
  clusters_index.md         one line per cluster for the labeller to fill in
"""
import argparse
import glob
import io
import json
import os
import random
import tarfile

import numpy as np
import torch
from PIL import Image, ImageDraw

REPO = "/home/jubooz/landscape_signatures"
PT = f"{REPO}/training_data_v2_7b"
CROPS = f"{REPO}/v2_data/corrected_crops"
OUT = f"{REPO}/v2_data/curation"
LANES = {"flickr": ("native__corrected-flickrcore-", f"{CROPS}/flickr_core/native"),
         "commons": ("native__corrected-commonscore-", f"{CROPS}/commons_core/native")}
CELL, COLS, PER = 300, 6, 24


def load_embeddings(limit_per_shard=None):
    keys, vecs, lanes = [], [], []
    for lane, (prefix, _) in LANES.items():
        for p in sorted(glob.glob(f"{PT}/{prefix}*.pt")):
            if p.endswith((".patch16x256.pt", ".patchfull256.pt")):
                continue
            d = torch.load(p, map_location="cpu", weights_only=False)
            e = d["embeddings"].to(torch.float32)
            e = torch.nn.functional.normalize(e, dim=1)
            k = list(d["sample_keys"])
            if limit_per_shard and len(k) > limit_per_shard:
                idx = np.linspace(0, len(k) - 1, limit_per_shard).astype(int)
                e, k = e[idx], [k[i] for i in idx]
            vecs.append(e.numpy()); keys.extend(k); lanes.extend([lane] * len(k))
    if not vecs:
        raise SystemExit("no core-subset .pt shards found — has the extraction run?")
    return np.vstack(vecs), keys, lanes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=48)
    ap.add_argument("--sample-per-shard", type=int, default=400,
                    help="rows per shard for the CLUSTER FIT (all rows are still assigned)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    print("loading embeddings …", flush=True)
    X, keys, lanes = load_embeddings(a.sample_per_shard)
    print(f"  {len(keys):,} rows x {X.shape[1]}d", flush=True)

    from sklearn.cluster import MiniBatchKMeans
    km = MiniBatchKMeans(n_clusters=a.k, random_state=a.seed, batch_size=4096, n_init=3)
    lab = km.fit_predict(X)
    import pandas as pd
    pd.DataFrame({"sample_key": keys, "lane": lanes, "cluster": lab}).to_parquet(
        f"{OUT}/clusters.parquet", index=False)
    print(f"  clustered into {a.k}; sizes {np.bincount(lab, minlength=a.k).tolist()}", flush=True)

    by_cluster = {}
    for k_, c in zip(keys, lab):
        by_cluster.setdefault(int(c), []).append(k_)
    rng = random.Random(a.seed)
    want = {}
    for c, ks in by_cluster.items():
        rng.shuffle(ks)
        for k_ in ks[:PER]:
            want[k_] = c

    imgs = {}
    for lane, (_, pool) in LANES.items():
        for t in sorted(glob.glob(f"{pool}/*.tar")):
            if len(imgs) >= len(want):
                break
            try:
                with tarfile.open(t) as tf:
                    for m in tf.getmembers():
                        if not m.name.endswith(".img.jpg"):
                            continue
                        k_ = m.name[:-len(".img.jpg")]
                        if k_ in want and k_ not in imgs:
                            imgs[k_] = Image.open(io.BytesIO(tf.extractfile(m).read())).convert("RGB")
            except Exception:
                continue
    print(f"  fetched {len(imgs):,} montage images", flush=True)

    lines = ["# cluster curation sheet", "",
             "label each cluster: `landscape` | `portrait_group` | `indoor` | "
             "`document_artwork` | `screenshot_render` | `other_nonlandscape` | `mixed`", ""]
    for c in sorted(by_cluster):
        members = [k_ for k_, cc in want.items() if cc == c and k_ in imgs]
        if not members:
            continue
        rows = (len(members) + COLS - 1) // COLS
        sheet = Image.new("RGB", (COLS * CELL, rows * (CELL + 20)), (16, 16, 16))
        d = ImageDraw.Draw(sheet)
        for i, k_ in enumerate(members):
            im = imgs[k_].copy(); im.thumbnail((CELL, CELL))
            x, y = (i % COLS) * CELL, (i // COLS) * (CELL + 20)
            sheet.paste(im, (x + (CELL - im.width) // 2, y + (CELL - im.height) // 2))
        d.text((4, rows * (CELL + 20) - 16), f"cluster {c:02d}  n={len(by_cluster[c]):,}",
               fill=(230, 230, 230))
        path = f"{OUT}/montage_{c:02d}_n{len(by_cluster[c])}.jpg"
        sheet.save(path, quality=88)
        lines.append(f"- cluster {c:02d} (n={len(by_cluster[c]):,}): LABEL = ____   `{os.path.basename(path)}`")
    open(f"{OUT}/clusters_index.md", "w").write("\n".join(lines) + "\n")
    print(f"wrote {OUT}/clusters_index.md and {len(by_cluster)} montages")


if __name__ == "__main__":
    main()
