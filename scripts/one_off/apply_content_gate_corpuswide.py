#!/usr/bin/env python
"""Corpus-wide content gate (task #57, user-authorized): refit the subset
gate's landscape head via fit_apply_subset_gate's OWN recipe (same labels,
same tune/certify split discipline), PERSIST the weights this time, then
stream-score all 16,576,564 v2 rows from the normed mmap.

The registered exclusion-burden policy is carried verbatim: exclude only
confident not-landscape; keep the ambiguous middle; carry landscape_score on
every row; badge, never delete. NOTHING is excluded by this script — it emits
scores + per-lane WOULD-BE-EXCLUDED counts + a stratified street-lane montage
sample for USER REVIEW; a threshold registers only after that review (the
classifier has only ever seen Flickr/Commons imagery — distribution shift).
CPU-only.
"""
import glob
import hashlib
import json
import os
import sys

import numpy as np

R = "/home/jubooz/landscape_signatures"
sys.path.insert(0, f"{R}/graph_pipeline")
PT = f"{R}/training_data_v2_7b"
CUR = f"{R}/v2_data/curation"
OUT = f"{R}/v2_data/curation/corpuswide_gate"
LANES = {"flickr": "native__corrected-flickrcore-",
         "commons": "native__corrected-commonscore-"}


def log(m):
    print(f"[gate-cw] {m}", flush=True)


def half(key):
    return int(hashlib.sha1(str(key).encode()).hexdigest()[:8], 16) % 2


def fit_head():
    import torch
    from sklearn.linear_model import LogisticRegression
    keys, vecs = [], []
    for lane, prefix in LANES.items():
        for p in sorted(glob.glob(f"{PT}/{prefix}*.pt")):
            if p.endswith((".patch16x256.pt", ".patchfull256.pt")):
                continue
            d = torch.load(p, map_location="cpu", weights_only=False)
            e = torch.nn.functional.normalize(
                d["embeddings"].to(torch.float32), dim=1)
            vecs.append(e.numpy())
            keys.extend(list(d["sample_keys"]))
    X = np.vstack(vecs)
    keys = np.array(keys)
    lab = {}
    for line in open(f"{CUR}/vlm_labels.jsonl"):
        d = json.loads(line)
        if d["label"] != "unparsed":
            lab[d["sample_key"]] = d["label"]
    idx = np.array([i for i, k in enumerate(keys) if k in lab])
    y = np.array([1 if lab[keys[i]] == "landscape_scene" else 0 for i in idx])
    h = np.array([half(keys[i]) for i in idx])
    log(f"labelled {len(idx):,} (landscape {int(y.sum()):,})")
    clf = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced")
    clf.fit(X[idx[h == 0]], y[h == 0])
    # certify on the disjoint half (winner's-curse discipline carried)
    from sklearn.metrics import roc_auc_score
    p_cert = clf.predict_proba(X[idx[h == 1]])[:, 1]
    auc = roc_auc_score(y[h == 1], p_cert)
    log(f"certify-half AUC {auc:.4f}")
    W = clf.coef_[0].astype(np.float32)
    b = np.float32(clf.intercept_[0])
    os.makedirs(OUT, exist_ok=True)
    np.savez(f"{OUT}/gate_head.npz", W=W, b=b, auc_certify=auc,
             n_labelled=len(idx))
    return W, b, auc


def main():
    import pandas as pd
    W, b, auc = fit_head()
    from interrogation import io as iio
    mm = iio.embeddings_mmap("7b_v2")
    n = mm.shape[0]
    scores = np.empty(n, dtype=np.float32)
    for s in range(0, n, 200_000):
        x = np.asarray(mm[s:s + 200_000], dtype=np.float32)
        scores[s:s + len(x)] = x @ W + b
        if (s // 200_000) % 10 == 0:
            log(f"scored {s:,}/{n:,}")
    scores = 1.0 / (1.0 + np.exp(-scores))
    man = iio.manifest_cols(("image_uid", "source"), "7b_v2")
    df = pd.DataFrame({"row_key": man["image_uid"].to_numpy(),
                       "landscape_score": scores,
                       "source": man["source"].to_numpy()})
    df[["row_key", "landscape_score"]].to_parquet(
        f"{OUT}/corpuswide_landscape_scores.parquet")
    # candidate-exclusion accounting at ILLUSTRATIVE cuts (nothing registered)
    rep = {"auc_certify": float(auc), "n": int(n)}
    for tau in (0.05, 0.10, 0.20):
        sub = df[df.landscape_score < tau]
        rep[f"would_exclude_tau{tau}"] = {
            "total": int(len(sub)),
            "per_lane": sub.source.value_counts().head(10).to_dict()}
    with open(f"{OUT}/corpuswide_gate_report.json", "w") as f:
        json.dump(rep, f, indent=1, default=float)
    # stratified street-lane montage sample: lowest-score frames per lane
    samp = (df[df.landscape_score < 0.20]
            .sort_values("landscape_score")
            .groupby("source").head(60))
    samp.to_parquet(f"{OUT}/montage_candidates.parquet")
    log(f"report + {len(samp)} montage candidates -> {OUT}")
    for k, v in rep.items():
        if str(k).startswith("would"):
            log(f"  {k}: total {v['total']:,} | {v['per_lane']}")


if __name__ == "__main__":
    main()
