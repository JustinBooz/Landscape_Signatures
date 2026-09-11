#!/usr/bin/env python
"""s46 — DISCRIMINABILITY REGIONS: a location probe from the frame embedding (route 6 of the 2026-09-11 list).

Probe: linear classifier frame embedding -> 10-km block (classes = blocks with >= 300 drawn frames), on the s44 F3
frame draw (<= 120 frames per 1-km cell). Capture is removed BEFORE the probe (embedding residualised on the registered
capture design, within-cell OLS as ea_common.cell_fields) so a source or camera can never stand in for a place.
Held out by WHOLE 1-km cells (20 %), and no training frame shares a capture sequence with a test cell, so the probe
must generalise to places it has never seen and drives it has never seen.

Outputs per view (7B primary; ViT-L / AIM / V-JEPA2 as cross-backbone views) and per split (full, half A, half B by
capture sequence): top-1 / top-5 accuracy, median km error, per-block recall (identifiability map), the C x C confusion.
Regions: contiguity-constrained Ward on the 10-km block lattice using each block's symmetrised confusion profile;
K ladder; per region the confusion containment (share of its blocks' confusion mass that stays inside), the same
containment under a distance-only confusion (exp(-d/lambda) matched to the observed confusion-vs-distance decay), the
split-half and cross-backbone reproducibility (best Jaccard over any rung), mean identifiability. Characterised.
GPU (one card), through the gated queue.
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

STEP = "s46"
MIN_FRAMES_CLASS = 300
TEST_CELL_FRAC = 0.2
EPOCHS = 4
BATCH = 8192
LR = 2e-3
KS = [4, 6, 8, 12, 16, 24, 32]
BLOCK_CELLS = 10


def log(m):
    print(f"[{STEP} {time.strftime('%m-%d %H:%M:%S')}] {m}", flush=True)


def out_dir():
    d = os.path.join(S44.out_root(), "probe"); os.makedirs(d, exist_ok=True); return d


# =============================================================================
# data
# =============================================================================
def load_draw():
    d = S44.frame_dir("F3")
    fd = pd.read_parquet(os.path.join(d, "frame_draw.parquet"))
    lay = pd.read_parquet(os.path.join(d, "cell_layers.parquet")).set_index("cell")
    fd["gx"] = lay.gx.reindex(fd.cell).to_numpy(); fd["gy"] = lay.gy.reindex(fd.cell).to_numpy()
    fd["bx"] = fd.gx // BLOCK_CELLS; fd["by"] = fd.gy // BLOCK_CELLS
    fd["block"] = fd.bx * 100000 + fd.by
    cnt = fd.block.value_counts()
    keep = cnt[cnt >= MIN_FRAMES_CLASS].index
    fd = fd[fd.block.isin(keep)].reset_index(drop=True)
    classes, fd["y"] = np.unique(fd.block.to_numpy(), return_inverse=True)
    return fd, classes


def splits(fd, seed):
    rng = np.random.default_rng(seed)
    cells = fd.cell.unique()
    test_cells = set(rng.choice(cells, int(len(cells) * TEST_CELL_FRAC), replace=False).tolist())
    is_test = fd.cell.isin(test_cells).to_numpy()
    test_seqs = set(fd.seq[is_test].unique().tolist())
    leak = fd.seq.isin(test_seqs).to_numpy() & ~is_test
    train = ~is_test & ~leak
    useq = fd.seq.unique(); par = pd.Series(rng.integers(0, 2, len(useq)), index=useq)
    half = par.reindex(fd.seq).to_numpy()
    return {"test": np.flatnonzero(is_test), "full": np.flatnonzero(train), "A": np.flatnonzero(train & (half == 0)),
            "B": np.flatnonzero(train & (half == 1)), "n_leak_dropped": int(leak.sum())}


def load_embeddings(view, rows7):
    """(N, D) float16 in host RAM for the drawn 7B rows (partner rows for other families); mask of present rows."""
    import s38_environment_axes as S38
    pr = S38.partners([view])[view][rows7] if view != S44.ANCHOR else rows7
    ok = pr >= 0
    order = np.argsort(pr[ok]); src = pr[ok][order]; tgt = np.flatnonzero(ok)[order]
    D = S38.VITL_FIELDS[view][1] if view in S38.VITL_FIELDS else __import__("interrogation.io", fromlist=["io"]).native_dim(view)
    X = np.zeros((len(rows7), D), np.float16)
    for c0 in range(0, len(src), 200_000):
        X[tgt[c0:c0 + 200_000]] = S38.load_view(view, src[c0:c0 + 200_000]).astype(np.float16)
        if (c0 // 200_000) % 3 == 0:
            log(f"  {view}: {min(c0 + 200_000, len(src)):,}/{len(src):,} rows loaded")
    return X, ok


def capture_beta(X, Dm, cell, n_sub=200_000, seed=0):
    """Within-cell OLS of the embedding on the capture design (a subsample): beta (p x D) in float32."""
    import torch
    rng = np.random.default_rng(seed)
    sub = np.sort(rng.choice(len(cell), min(n_sub, len(cell)), replace=False))
    c = cell[sub]; u, inv = np.unique(c, return_inverse=True)
    dev = torch.device("cuda")
    Xs = torch.from_numpy(np.asarray(X[sub], np.float32)).to(dev); Ds = torch.from_numpy(Dm[sub]).to(dev)
    inv_t = torch.from_numpy(inv).to(dev); cnt = torch.bincount(inv_t, minlength=len(u)).float().clamp(min=1)
    def demean(T):
        m = torch.zeros(len(u), T.shape[1], device=dev).index_add_(0, inv_t, T) / cnt[:, None]
        return T - m[inv_t]
    Dw = demean(Ds)
    Xs = demean(Xs)                      # in place of a second copy
    beta = torch.linalg.solve(Dw.T @ Dw + 1e-3 * torch.eye(Dw.shape[1], device=dev), Dw.T @ Xs)
    out = beta.cpu().numpy()
    del Xs, Ds, Dw, beta; torch.cuda.empty_cache()
    return out


def train_probe(X, Dm, Dbar, beta, y, C, idx_train, idx_test, seed=0):
    """Linear probe on the capture-residualised embedding. Returns test predictions (top-5 indices) and per-frame top-1."""
    import torch
    torch.manual_seed(seed)
    dev = torch.device("cuda")
    beta_t = torch.from_numpy(beta).to(dev); dbar = torch.from_numpy(Dbar).to(dev)
    D = X.shape[1]
    W = torch.nn.Linear(D, C).to(dev)
    opt = torch.optim.AdamW(W.parameters(), lr=LR, weight_decay=1e-4)
    y_t = torch.from_numpy(y.astype(np.int64))
    rng = np.random.default_rng(seed)
    steps = EPOCHS * (len(idx_train) // BATCH + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps)
    def feats(ii):
        xb = torch.from_numpy(np.asarray(X[ii], np.float32)).to(dev)
        db = torch.from_numpy(Dm[ii]).to(dev)
        return xb - (db - dbar) @ beta_t
    t0 = time.time(); step = 0
    for ep in range(EPOCHS):
        perm = rng.permutation(idx_train); tot = 0.0; nb = 0
        for b0 in range(0, len(perm), BATCH):
            ii = np.sort(perm[b0:b0 + BATCH])
            loss = torch.nn.functional.cross_entropy(W(feats(ii)), y_t[ii].to(dev))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            if step < steps - 1:
                sched.step()
            step += 1; tot += float(loss); nb += 1
        log(f"  epoch {ep + 1}/{EPOCHS} loss {tot / max(nb, 1):.3f} ({time.time() - t0:.0f}s)")
    top5 = np.zeros((len(idx_test), 5), np.int32)
    with torch.no_grad():
        for b0 in range(0, len(idx_test), 32768):
            ii = idx_test[b0:b0 + 32768]
            top5[b0:b0 + len(ii)] = W(feats(ii)).topk(5, dim=1).indices.cpu().numpy()
    del W, opt, beta_t; torch.cuda.empty_cache()
    return top5


def evaluate(top5, y_test, C, centers):
    y1 = top5[:, 0]
    acc1 = float((y1 == y_test).mean()); acc5 = float((top5 == y_test[:, None]).any(1).mean())
    km = np.linalg.norm(centers[y1] - centers[y_test], axis=1)
    conf = sparse.coo_matrix((np.ones(len(y_test)), (y_test, y1)), shape=(C, C)).toarray()
    recall = np.diag(conf) / np.maximum(conf.sum(1), 1)
    return {"top1": acc1, "top5": acc5, "km_median": float(np.median(km)), "km_mean": float(km.mean()),
            "within_10km": float((km <= 10).mean()), "within_30km": float((km <= 30).mean())}, conf, recall


# =============================================================================
# regions from confusion
# =============================================================================
def sym_profile(conf):
    P = conf / np.maximum(conf.sum(1, keepdims=True), 1)
    S = 0.5 * (P + P.T)
    return S


def distance_kernel_confusion(conf, centers):
    """Distance-only confusion: same row totals, mass spread as exp(-d/lambda) with lambda matched to the observed
    mean confusion distance (off-diagonal)."""
    P = conf / np.maximum(conf.sum(1, keepdims=True), 1)
    d = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=2)
    off = ~np.eye(len(P), dtype=bool)
    lam = max((P[off] * d[off]).sum() / max(P[off].sum(), 1e-9), 1.0)
    Kd = np.exp(-d / lam); Kd[~off] = 0
    diag = np.diag(P)
    Q = Kd / np.maximum(Kd.sum(1, keepdims=True), 1e-12) * (1 - diag)[:, None]
    Q[np.arange(len(P)), np.arange(len(P))] = diag
    return Q, lam


def containment(P, lab):
    K = int(lab.max()) + 1
    H = sparse.csr_matrix((np.ones(len(lab)), (np.arange(len(lab)), lab)), shape=(len(lab), K)).toarray()
    within = (P @ H) * H                      # mass from block i into its own region
    return within.sum(0) / np.maximum((P @ np.ones(len(lab))) @ H, 1e-9)


def regionalize_conf(S, bx, by, Ks):
    F = np.sqrt(S)                            # Hellinger-like profile
    A, _, _ = S44.contiguity(bx, by, radius=2)
    A1, _, _ = S44.contiguity(bx, by, radius=1)
    keep, _ = S44.largest_component(A)
    idx = np.flatnonzero(keep)
    A, _, _ = S44.contiguity(bx[idx], by[idx], radius=2); A1, _, _ = S44.contiguity(bx[idx], by[idx], radius=1)
    labs = S44.ward_labels(F[idx], A, Ks, A1)
    full = {}
    for K, l in labs.items():
        arr = -np.ones(len(bx), np.int32); arr[idx] = l; full[K] = arr
    return full, idx


# =============================================================================
# main
# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", default="7b_v2,vitl_v2,vjepa2_v2,aim_v2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    from element_atlas.ea_common import capture_design, load_registration
    from element_atlas import ea02_fields as EA02
    d = out_dir()
    if os.path.exists(os.path.join(d, "report.md")) and not a.force:
        log("probe: exists — skip"); return
    fd, classes = load_draw()
    C = len(classes)
    bx, by = classes // 100000, classes % 100000
    centers = np.stack([(bx + 0.5) * BLOCK_CELLS, (by + 0.5) * BLOCK_CELLS], 1).astype(np.float64)   # km
    sp = splits(fd, a.seed)
    log(f"probe: {len(fd):,} frames, {C} classes (10-km blocks ≥ {MIN_FRAMES_CLASS}); test {len(sp['test']):,} frames in "
        f"{int(fd.cell.nunique() * TEST_CELL_FRAC):,} held-out cells; train full {len(sp['full']):,} (A {len(sp['A']):,} / B {len(sp['B']):,}); "
        f"{sp['n_leak_dropped']:,} train frames dropped for sharing a capture sequence with a test cell")
    rows7 = fd.row.to_numpy(np.int64); y = fd.y.to_numpy(); cell = fd.cell.to_numpy()
    reg = load_registration()
    fac = EA02.capture_factors(S44.ANCHOR, rows7, reg)
    Dm, names = capture_design(fac, max_levels=int(reg["capture_factors"]["max_levels"])); Dm = Dm.astype(np.float32)
    Dbar = Dm.mean(0)
    results, confs, recalls = {}, {}, {}
    blocks = pd.DataFrame({"block": classes, "bx": bx, "by": by, "n_frames": np.bincount(y, minlength=C)})
    for view in a.views.split(","):
        t0 = time.time()
        X, ok = load_embeddings(view, rows7)
        log(f"{view}: embeddings {X.shape} loaded ({time.time() - t0:.0f}s; {int((~ok).sum())} rows absent)")
        beta = capture_beta(X, Dm, cell, seed=a.seed)
        for split in (["full", "A", "B"] if view == S44.ANCHOR else ["full"]):
            tr = sp[split][ok[sp[split]]]; te = sp["test"][ok[sp["test"]]]
            top5 = train_probe(X, Dm, Dbar, beta, y, C, tr, te, seed=a.seed)
            m, conf, rec = evaluate(top5, y[te], C, centers)
            results[f"{view}/{split}"] = m; confs[f"{view}/{split}"] = conf; recalls[f"{view}/{split}"] = rec
            log(f"{view}/{split}: top-1 {m['top1']:.3f} top-5 {m['top5']:.3f} (chance {1 / C:.4f}); km error median {m['km_median']:.1f}, "
                f"within 10 km {m['within_10km']:.2f} / 30 km {m['within_30km']:.2f}")
            blocks[f"recall_{view}_{split}"] = rec
            import torch; torch.cuda.empty_cache()
        del X
        np.savez(os.path.join(d, "confusions_partial.npz"), **{k.replace("/", "__"): v for k, v in confs.items()})
    np.savez(os.path.join(d, "confusions.npz"), **{k.replace("/", "__"): v for k, v in confs.items()})
    # regions
    main_key = f"{S44.ANCHOR}/full"
    S_main = sym_profile(confs[main_key])
    labs, idx = regionalize_conf(S_main, bx, by, KS)
    others = {k: regionalize_conf(sym_profile(v), bx, by, KS)[0] for k, v in confs.items() if k != main_key}
    P_main = confs[main_key] / np.maximum(confs[main_key].sum(1, keepdims=True), 1)
    Q, lam = distance_kernel_confusion(confs[main_key], centers)
    recs, ladder = [], []
    for K in KS:
        if K not in labs:
            continue
        lab = labs[K]; m = lab >= 0
        cont = containment(P_main[np.ix_(m, m)], lab[m]); cont_d = containment(Q[np.ix_(m, m)], lab[m])
        j = {k: S44.best_jaccard_any_rung(lab[m], {kk: vv[m] for kk, vv in o.items()}) for k, o in others.items()}
        jA, jB = j.get(f"{S44.ANCHOR}/A"), j.get(f"{S44.ANCHOR}/B")
        views_j = {k: v for k, v in j.items() if not k.startswith(S44.ANCHOR)}
        sz = np.bincount(lab[m], minlength=K)
        for r in range(K):
            mm = m & (lab == r)
            rec = {"K": K, "region": r, "n_blocks": int(sz[r]), "n_frames": int(blocks.n_frames.to_numpy()[mm].sum()),
                   "containment": float(cont[r]), "containment_distance_only": float(cont_d[r]), "containment_ratio": float(cont[r] / max(cont_d[r], 1e-9)),
                   "identifiability": float(recalls[main_key][mm].mean()),
                   "jaccard_half_A": float(jA[r]) if jA is not None else np.nan, "jaccard_half_B": float(jB[r]) if jB is not None else np.nan}
            for k, v in views_j.items():
                rec[f"jaccard_{k.split('/')[0]}"] = float(v[r])
            rec["split_half_ok"] = bool(rec["jaccard_half_A"] >= 0.5 and rec["jaccard_half_B"] >= 0.5)
            rec["cross_backbone_ok"] = bool(max([v[r] for v in views_j.values()] + [0]) >= 0.5) if views_j else True
            rec["sharper_than_distance"] = bool(rec["containment_ratio"] >= 1.2)
            rec["valid"] = bool(rec["split_half_ok"] and rec["cross_backbone_ok"] and rec["sharper_than_distance"])
            recs.append(rec)
        row = {"K": K, "n_valid": int(sum(r["valid"] for r in recs if r["K"] == K)), "containment_mean": float(cont.mean()),
               "containment_distance_only_mean": float(cont_d.mean())}
        if jA is not None:
            oA, oB = others[f"{S44.ANCHOR}/A"][K], others[f"{S44.ANCHOR}/B"][K]; mm = (oA >= 0) & (oB >= 0)
            row["ari_split_half"] = S44.ari_ami(oA[mm], oB[mm])[0]
        for k in views_j:
            o = others[k][K]; mm = m & (o >= 0); row[f"ari_{k.split('/')[0]}"] = S44.ari_ami(lab[mm], o[mm])[0]
        ladder.append(row)
    regions = pd.DataFrame(recs); ladder = pd.DataFrame(ladder)
    cells = blocks[["block", "bx", "by", "n_frames"]].copy()
    for K, lab in labs.items():
        cells[f"region_k{K}"] = lab
    ok_l = ladder[ladder.n_valid >= ladder.K / 2]; W = int(ok_l.K.max()) if len(ok_l) else None
    meta = {"n_frames": int(len(fd)), "n_classes": int(C), "min_frames_class": MIN_FRAMES_CLASS, "test_cell_frac": TEST_CELL_FRAC,
            "n_leak_dropped": sp["n_leak_dropped"], "epochs": EPOCHS, "results": results, "distance_kernel_lambda_km": float(lam),
            "working_rung": W, "Ks": KS, "views": a.views.split(","), "capture_design": names, "code_sha": S44.code_sha(), "seed": a.seed}
    regions.to_parquet(os.path.join(d, "regions.parquet"), index=False); ladder.to_parquet(os.path.join(d, "ladder.parquet"), index=False)
    cells.to_parquet(os.path.join(d, "blocks.parquet"), index=False); blocks.to_parquet(os.path.join(d, "identifiability.parquet"), index=False)
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"), indent=2)
    L = [f"# Discriminability regions — location probe (s46, {time.strftime('%Y-%m-%d %H:%M')})", "",
         f"{len(fd):,} frames, {C} classes (10-km blocks with ≥ {MIN_FRAMES_CLASS} frames), held out by whole 1-km cells ({int(100 * TEST_CELL_FRAC)} %) with "
         f"{sp['n_leak_dropped']:,} training frames dropped for sharing a capture sequence with a test cell; capture residualised before the probe "
         f"({len(names)} design columns). Chance top-1 = {1 / C:.4f}.", "", "## Probe accuracy", "",
         "| view / split | top-1 | top-5 | km error median | mean | within 10 km | within 30 km |", "|---|---|---|---|---|---|---|"]
    for k, m in results.items():
        L.append(f"| {k} | {m['top1']:.3f} | {m['top5']:.3f} | {m['km_median']:.1f} | {m['km_mean']:.1f} | {m['within_10km']:.2f} | {m['within_30km']:.2f} |")
    L += ["", f"Distance-only confusion kernel: λ = {lam:.1f} km (mean confusion distance).", "",
          f"## Regions from the confusion profile (contiguity-Ward on the 10-km lattice). Working rung: {W}", "",
          "| K | valid | containment mean | distance-only | ARI split | " + " | ".join(c for c in ladder.columns if c.startswith("ari_") and c != "ari_split_half") + " |",
          "|" + "---|" * (5 + sum(c.startswith("ari_") and c != "ari_split_half" for c in ladder.columns))]
    for r in ladder.itertuples():
        L.append(f"| {r.K} | {r.n_valid}/{r.K} | {r.containment_mean:.2f} | {r.containment_distance_only_mean:.2f} | {getattr(r, 'ari_split_half', float('nan')):.2f} | " +
                 " | ".join(f"{getattr(r, c):.2f}" for c in ladder.columns if c.startswith("ari_") and c != "ari_split_half") + " |")
    for K in [W] + [k for k in KS if k != W and k in labs] if W else [k for k in KS if k in labs]:
        R = regions[regions.K == K].sort_values("valid", ascending=False)
        jv = [c for c in R.columns if c.startswith("jaccard_") and c not in ("jaccard_half_A", "jaccard_half_B")]
        L += ["", f"## K = {K}{' (working rung)' if K == W else ''}", "", "| region | valid | blocks | frames | containment / distance-only / ratio | identifiability | halves | " +
              " / ".join(c.replace("jaccard_", "") for c in jv) + " |", "|---|---|---|---|---|---|---|---|"]
        for r in R.itertuples():
            fails = [t for t, ok in (("split", r.split_half_ok), ("cross", r.cross_backbone_ok), ("distance", r.sharper_than_distance)) if not ok]
            L.append(f"| {r.region} | {'**valid**' if r.valid else 'fails: ' + ', '.join(fails)} | {r.n_blocks} | {r.n_frames:,} | {r.containment:.2f} / {r.containment_distance_only:.2f} / {r.containment_ratio:.2f} | "
                     f"{r.identifiability:.2f} | {r.jaccard_half_A:.2f}/{r.jaccard_half_B:.2f} | {' / '.join(f'{getattr(r, c):.2f}' for c in jv)} |")
    L += ["", "containment = share of the region's blocks' confusion mass (test predictions) that stays inside the region; distance-only = the same under a "
          "confusion that depends on distance alone; `sharper_than_distance` = ratio ≥ 1.2. identifiability = mean per-block recall. Reproducibility = best "
          "Jaccard over any rung of the other probe's regionalisation (halves by capture sequence; other backbones on their own embeddings)."]
    open(os.path.join(d, "report.md"), "w").write("\n".join(L) + "\n")
    log(f"probe: written; working rung {W}")


if __name__ == "__main__":
    main()
