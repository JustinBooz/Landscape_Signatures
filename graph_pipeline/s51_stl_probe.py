#!/usr/bin/env python
"""s51 — STL-supervised probe (registration `v2/stl_discovery_prereg.md` §1): the Swiss landscape typology predicted from the
capture-residualised 7B frame embedding on the s44 frame draw, held out by 5-km block AND capture drive, five folds; linear probe
(reported) + one-hidden-layer MLP (ceiling); baselines majority and coordinates-only kNN. Writes per-frame held-out predictions,
per-type recall / precision, the confusion matrix, per-block recall, and the linear probe's per-type directions (fit on all frames)
for the discovery step (s52). GPU (one card, small footprint: the data stay in host RAM).
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import sparse

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "element_atlas"))
import s44_content_regions as S44  # noqa: E402
import s46_location_probe as S46  # noqa: E402

STEP = "s51"
MIN_CELLS_TYPE = 30
BLOCK_CELLS = 5
N_FOLDS = 5
EPOCHS = 4
BATCH = 8192
LR = 2e-3
HIDDEN = 512


def log(m):
    print(f"[{STEP} {time.strftime('%m-%d %H:%M:%S')}] {m}", flush=True)


def out_dir():
    d = os.path.join(S44.out_root(), "..", "stl_discovery", "probe"); d = os.path.normpath(d); os.makedirs(d, exist_ok=True); return d


def train(X, Dm, Dbar, beta, y, C, idx_train, idx_test, hidden=0, seed=0):
    import torch
    torch.manual_seed(seed); dev = torch.device("cuda")
    beta_t = torch.from_numpy(beta).to(dev); dbar = torch.from_numpy(Dbar).to(dev)
    D = X.shape[1]
    net = (torch.nn.Sequential(torch.nn.Linear(D, hidden), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(hidden, C)) if hidden else torch.nn.Linear(D, C)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    y_t = torch.from_numpy(y.astype(np.int64)); rng = np.random.default_rng(seed)
    steps = EPOCHS * (len(idx_train) // BATCH + 1); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps)
    def feats(ii):
        return torch.from_numpy(np.asarray(X[ii], np.float32)).to(dev) - (torch.from_numpy(Dm[ii]).to(dev) - dbar) @ beta_t
    step = 0
    for ep in range(EPOCHS):
        net.train(); perm = rng.permutation(idx_train)
        for b0 in range(0, len(perm), BATCH):
            ii = np.sort(perm[b0:b0 + BATCH])
            loss = torch.nn.functional.cross_entropy(net(feats(ii)), y_t[ii].to(dev))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            if step < steps - 1: sched.step()
            step += 1
    net.eval(); top3 = np.zeros((len(idx_test), 3), np.int32); prob_true = np.zeros(len(idx_test), np.float32)
    with torch.no_grad():
        for b0 in range(0, len(idx_test), 32768):
            ii = idx_test[b0:b0 + 32768]; P = torch.softmax(net(feats(ii)), 1)
            top3[b0:b0 + len(ii)] = P.topk(3, dim=1).indices.cpu().numpy(); prob_true[b0:b0 + len(ii)] = P[torch.arange(len(ii)), y_t[ii].to(dev)].cpu().numpy()
    W = net.weight.detach().cpu().numpy() if not hidden else None
    del net, opt, beta_t; torch.cuda.empty_cache()
    return top3, prob_true, W


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--views", default="7b_v2,vitl_v2"); a = ap.parse_args()
    from element_atlas.ea_common import capture_design, load_registration
    from element_atlas import ea02_fields as EA02
    from interrogation import io as iio
    from sklearn.metrics import balanced_accuracy_score
    d = out_dir()
    fd = pd.read_parquet(os.path.join(S44.frame_dir("F3"), "frame_draw.parquet"))
    lay = pd.read_parquet(os.path.join(S44.frame_dir("F3"), "cell_layers.parquet")).set_index("cell")
    fd["gx"] = lay.gx.reindex(fd.cell).to_numpy(); fd["gy"] = lay.gy.reindex(fd.cell).to_numpy()
    stl = pd.read_parquet(os.path.join(iio.out_dir("7b_v2"), "stl_point_validation.parquet"), columns=["TYP_NR", "NAME_DE"])
    names = stl.drop_duplicates("TYP_NR").set_index("TYP_NR").NAME_DE.to_dict()
    fd["typ"] = stl.TYP_NR.to_numpy()[fd.row.to_numpy()]
    # capture design on the FULL draw (the row set the location probe used; a labelled subset hit a mixed-timezone parse), then subset
    reg = load_registration(); fac = EA02.capture_factors("7b_v2", fd.row.to_numpy(np.int64), reg)
    Dm_all, dnames = capture_design(fac, max_levels=int(reg["capture_factors"]["max_levels"])); Dm_all = Dm_all.astype(np.float32)
    fd["_i"] = np.arange(len(fd))
    fd = fd[fd.typ >= 0].reset_index(drop=True)
    cells_per_type = fd.groupby("typ").cell.nunique(); keep = cells_per_type[cells_per_type >= MIN_CELLS_TYPE].index
    fd = fd[fd.typ.isin(keep)].reset_index(drop=True)
    Dm = Dm_all[fd["_i"].to_numpy()]; Dbar = Dm.mean(0); del Dm_all
    classes, y = np.unique(fd.typ.to_numpy(), return_inverse=True); C = len(classes)
    fd["block"] = (fd.gx // BLOCK_CELLS) * 100000 + (fd.gy // BLOCK_CELLS)
    log(f"{len(fd):,} labelled frames, {C} types (≥ {MIN_CELLS_TYPE} cells); majority {np.bincount(y).max() / len(y):.3f}")
    # folds by block; drive leakage removed per fold
    rng = np.random.default_rng(a.seed); blocks = fd.block.unique(); fold_of = pd.Series(rng.integers(0, N_FOLDS, len(blocks)), index=blocks)
    fb = fold_of.reindex(fd.block).to_numpy(); seq = fd.seq.to_numpy()
    folds = []
    for k in range(N_FOLDS):
        te = np.flatnonzero(fb == k); te_seq = set(seq[te].tolist())
        tr = np.flatnonzero((fb != k) & ~np.isin(seq, list(te_seq)))
        folds.append((tr, te))
    log("folds: " + ", ".join(f"{len(tr):,}/{len(te):,}" for tr, te in folds))
    rows7 = fd.row.to_numpy(np.int64); cell = fd.cell.to_numpy()
    results = {"n_frames": int(len(fd)), "n_types": int(C), "majority": float(np.bincount(y).max() / len(y)), "models": {}, "types": {int(t): names.get(int(t), "") for t in classes}}
    preds = pd.DataFrame({"row": rows7, "cell": cell, "block": fd.block.to_numpy(), "y": y})
    # coordinates-only baseline
    from sklearn.neighbors import KNeighborsClassifier
    XY = np.stack([fd.gx.to_numpy(), fd.gy.to_numpy()], 1).astype(np.float64); pk = np.empty(len(y), np.int64)
    for tr, te in folds:
        pk[te] = KNeighborsClassifier(15).fit(XY[tr], y[tr]).predict(XY[te])
    results["models"]["coordinates_knn15"] = {"accuracy": float((pk == y).mean()), "balanced_accuracy": float(balanced_accuracy_score(y, pk))}
    preds["pred_coords"] = pk
    log(f"coordinates kNN: accuracy {results['models']['coordinates_knn15']['accuracy']:.3f}, balanced {results['models']['coordinates_knn15']['balanced_accuracy']:.3f}")
    for view in a.views.split(","):
        t0 = time.time(); X, ok = S46.load_embeddings(view, rows7); log(f"{view}: embeddings {X.shape} ({time.time() - t0:.0f}s; absent {int((~ok).sum())})")
        beta = S46.capture_beta(X, Dm, cell, seed=a.seed)
        for name, hidden in (("linear", 0), ("mlp", HIDDEN)):
            if view != "7b_v2" and hidden:
                continue
            p1 = np.full(len(y), -1, np.int64); t3 = np.zeros(len(y), bool); pt = np.zeros(len(y), np.float32)
            for k, (tr, te) in enumerate(folds):
                tr_ = tr[ok[tr]]; te_ = te[ok[te]]
                top3, prob_true, _ = train(X, Dm, Dbar, beta, y, C, tr_, te_, hidden=hidden, seed=a.seed + k)
                p1[te_] = top3[:, 0]; t3[te_] = (top3 == y[te_][:, None]).any(1); pt[te_] = prob_true
                log(f"  {view} {name} fold {k}: acc {float((top3[:, 0] == y[te_]).mean()):.3f}")
            m = p1 >= 0
            res = {"accuracy": float((p1[m] == y[m]).mean()), "balanced_accuracy": float(balanced_accuracy_score(y[m], p1[m])), "top3": float(t3[m].mean())}
            results["models"][f"{view}_{name}"] = res; preds[f"pred_{view}_{name}"] = p1; preds[f"ptrue_{view}_{name}"] = pt
            log(f"{view} {name}: accuracy {res['accuracy']:.3f}, balanced {res['balanced_accuracy']:.3f}, top-3 {res['top3']:.3f}")
        if view == "7b_v2":
            _, _, W = train(X, Dm, Dbar, beta, y, C, np.flatnonzero(ok), np.flatnonzero(ok)[:1000], hidden=0, seed=a.seed)   # directions on all frames
            np.save(os.path.join(d, "linear_directions_7b.npy"), W); np.save(os.path.join(d, "capture_beta_7b.npy"), beta)
        del X
    # per type recall / precision, confusion, per-block recall for the reported model
    key = "pred_7b_v2_linear"; p = preds[key].to_numpy(); m = p >= 0
    conf = sparse.coo_matrix((np.ones(int(m.sum())), (y[m], p[m])), shape=(C, C)).toarray()
    rec = np.diag(conf) / np.maximum(conf.sum(1), 1); prec = np.diag(conf) / np.maximum(conf.sum(0), 1)
    types = pd.DataFrame({"type": classes, "name": [names.get(int(t), "") for t in classes], "n_frames": conf.sum(1).astype(int), "n_cells": cells_per_type.reindex(classes).to_numpy(),
                          "recall": rec, "precision": prec})
    types.to_parquet(os.path.join(d, "types.parquet"), index=False); np.save(os.path.join(d, "confusion_7b_linear.npy"), conf)
    pb = preds[m].groupby("block").apply(lambda g: float((g[key] == g.y).mean()), include_groups=False); pb.rename("recall").reset_index().to_parquet(os.path.join(d, "block_recall.parquet"), index=False)
    preds.to_parquet(os.path.join(d, "predictions.parquet"), index=False)
    json.dump({**results, "classes": classes.tolist(), "capture_design": dnames, "code_sha": S44.code_sha(), "seed": a.seed}, open(os.path.join(d, "probe.json"), "w"), indent=2, default=float)
    L = [f"# STL probe (s51, {time.strftime('%Y-%m-%d %H:%M')})", "", f"{len(fd):,} labelled frames of the s44 draw, {C} types; five folds by 5-km block with drive leakage removed; capture residualised. Majority {results['majority']:.3f}.", "",
         "| model | accuracy | balanced | top-3 |", "|---|---|---|---|"]
    for k, v in results["models"].items():
        L.append(f"| {k} | {v['accuracy']:.3f} | {v['balanced_accuracy']:.3f} | {v.get('top3', float('nan')):.3f} |")
    L += ["", "## Per type (7B linear, held out)", "", "| type | name | frames | cells | recall | precision |", "|---|---|---|---|---|---|"]
    for r in types.sort_values("n_frames", ascending=False).itertuples():
        L.append(f"| {r.type} | {r.name} | {r.n_frames:,} | {r.n_cells} | {r.recall:.2f} | {r.precision:.2f} |")
    open(os.path.join(d, "report.md"), "w").write("\n".join(L) + "\n")
    log(f"written -> {d}")


if __name__ == "__main__":
    main()
