"""Score the frozen-quality probes: cosine kNN accuracy, bank -> query.

This is a SANITY FLOOR ("is AIM's frozen readout usable at all?"), not a benchmark
reproduction: the AIM paper's headline 84.0% is an ImageNet-1k ATTENTIVE PROBE trained
on IN-1k train; nothing here trains anything, the slices are small, and CIFAR-10 is
32px upsampled. Numbers are only meaningful as AIM-vs-DINOv3 on the identical slice.
"""
import json, os, sys
import numpy as np
import pandas as pd

LANE = "/home/jubooz/landscape_signatures/v2/aim_lane"
K = 20


def knn_acc(Eb, yb, Eq, yq, k=K):
    """Cosine kNN, distance-weighted vote (standard frozen-probe protocol)."""
    classes = np.unique(np.concatenate([yb, yq]))
    cidx = {c: i for i, c in enumerate(classes)}
    yb_i = np.array([cidx[c] for c in yb])
    yq_i = np.array([cidx[c] for c in yq])
    sims = Eq @ Eb.T                      # both L2-normed
    topk = np.argpartition(-sims, k, axis=1)[:, :k]
    rows = np.arange(len(Eq))[:, None]
    s = sims[rows, topk]
    lab = yb_i[topk]
    votes = np.zeros((len(Eq), len(classes)))
    w = np.exp(s / 0.07)
    for j in range(k):
        np.add.at(votes, (np.arange(len(Eq)), lab[:, j]), w[:, j])
    pred = votes.argmax(1)
    return float((pred == yq_i).mean())


def boot_ci(Eb, yb, Eq, yq, n=200, seed=0):
    rng = np.random.default_rng(seed)
    base = knn_acc(Eb, yb, Eq, yq)
    accs = []
    classes = np.unique(np.concatenate([yb, yq]))
    cidx = {c: i for i, c in enumerate(classes)}
    yb_i = np.array([cidx[c] for c in yb]); yq_i = np.array([cidx[c] for c in yq])
    sims = Eq @ Eb.T
    topk = np.argpartition(-sims, K, axis=1)[:, :K]
    rows = np.arange(len(Eq))[:, None]
    s = sims[rows, topk]; lab = yb_i[topk]
    w = np.exp(s / 0.07)
    votes = np.zeros((len(Eq), len(classes)))
    for j in range(K):
        np.add.at(votes, (np.arange(len(Eq)), lab[:, j]), w[:, j])
    correct = (votes.argmax(1) == yq_i)
    for _ in range(n):
        idx = rng.integers(0, len(correct), len(correct))
        accs.append(correct[idx].mean())
    return base, float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))


res = {}
for probe in ("probe_cifar", "probe_stl"):
    df = pd.read_parquet(os.path.join(LANE, f"{probe}.parquet"))
    y = df["label"].to_numpy()
    is_b = (df["split"] == "bank").to_numpy()
    chance = float(pd.Series(y[~is_b]).value_counts(normalize=True).max())
    res[probe] = {"n_bank": int(is_b.sum()), "n_query": int((~is_b).sum()),
                  "n_classes": int(df["label"].nunique()),
                  "majority_class_baseline": round(chance, 4), "readouts": {}}
    for f in sorted(os.listdir(LANE)):
        if not (f.startswith(f"emb_{probe}_") and f.endswith(".npy")):
            continue
        tag = f[len(f"emb_{probe}_"):-4]
        E = np.load(os.path.join(LANE, f))
        acc, lo, hi = boot_ci(E[is_b], y[is_b], E[~is_b], y[~is_b])
        res[probe]["readouts"][tag] = {"knn_top1": round(acc, 4),
                                       "ci95": [round(lo, 4), round(hi, 4)],
                                       "dim": int(E.shape[1])}
        print(f"{probe:12s} {tag:24s} kNN@{K} top1 = {acc:.4f}  "
              f"[{lo:.4f},{hi:.4f}]  (chance {chance:.4f})", flush=True)

with open(os.path.join(LANE, "probe_results.json"), "w") as fh:
    json.dump(res, fh, indent=2)
print("\nwrote probe_results.json")
