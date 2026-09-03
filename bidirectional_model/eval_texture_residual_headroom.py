#!/usr/bin/env python3
"""Texture NONLINEAR-headroom probe on the RAW composition axes (read-only, CPU).

QUESTION: does a supervised nonlinear head (MLP) on frozen z_img extract more of the
texture-composition axes than a linear ridge, out-of-spatial-block? The gate
(eval_texture_arch_gate) already established the *beyond-topography* residual is small
(R²≈0.05); this asks whether nonlinearity unlocks more signal — i.e. whether a learned
grounding head is worth building — by comparing MLP vs ridge **on the RAW axes**, same
spatial-block CV + buffer as the gate.

NOTE (2026-07-06 audit finding 6): an earlier docstring described residualizing the
axes against a GBM(E,N,NDVI,elev) baseline first — that analysis was never what this
script computed. It fits the RAW axes; "residual" survives only in the historical
output filename (referenced from texture_grounding_changelog/summary). The verdict
column compares mlp_R2 vs ridge_R2 directly.

Read-only inputs; writes only outputs/flora_arch_gate/residual_headroom.md. CPU-only.
"""
import os, time
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
import numpy as np, pandas as pd
from sklearn.metrics import r2_score
import torch
try:
    # works under `python -m bidirectional_model.eval_texture_residual_headroom`
    # and any cwd with the repo root on sys.path
    from bidirectional_model.eval_texture_arch_gate import (
        support_texture, load_emb, block_id, make_folds,
        train_mask, stratified_subsample, VARIANTS, GP, OUT)
except ImportError:  # direct-script invocation from inside bidirectional_model/
    from eval_texture_arch_gate import (support_texture, load_emb, block_id, make_folds,
                                        train_mask, stratified_subsample, VARIANTS, GP, OUT)

torch.set_num_threads(8)
AXES = [f"axis_{i}" for i in range(1, 7)]


class MLP(torch.nn.Module):
    def __init__(self, din, dout):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(din, 512), torch.nn.GELU(), torch.nn.Dropout(0.1),
            torch.nn.Linear(512, 256), torch.nn.GELU(),
            torch.nn.Linear(256, dout))

    def forward(self, x):
        return self.net(x)


def fit_mlp(Xtr, Ytr, Xte, epochs=25, bs=1024, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    mu, sd = Ytr.mean(0), Ytr.std(0) + 1e-6
    Yz = (Ytr - mu) / sd
    Xtr_t = torch.tensor(Xtr); Yt = torch.tensor(Yz)
    net = MLP(Xtr.shape[1], Ytr.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    lossf = torch.nn.MSELoss()
    n = len(Xtr)
    for _ in range(epochs):
        perm = torch.randperm(n)
        net.train()
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = lossf(net(Xtr_t[idx]), Yt[idx])
            loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        pred = net(torch.tensor(Xte)).numpy() * sd + mu
    return pred


def main():
    name = "7b"
    d, dim = VARIANTS[name]; dd = f"{GP}/{d}"
    nrows = os.path.getsize(f"{dd}/embeddings_normed.mmap") // (dim * 2)
    sup, _, _ = support_texture(dd)
    sup = stratified_subsample(sup, 45000, 5, 0)
    print(f"[headroom/{name}] n={len(sup)}  loading z_img ...", flush=True)
    X = load_emb(dd, dim, nrows, sup.global_index.values)
    F = sup[["E", "N", "labes_ind_neu14_ndvi_input_2020", "elevation_m"]].values.astype(np.float64)
    Y = sup[AXES].values.astype(np.float32)
    coords = sup[["E", "N"]].values.astype(np.float64)
    folds = make_folds(block_id(coords[:, 0], coords[:, 1], 20000), 5, 0)

    # NONLINEAR headroom: does an MLP on z_img beat a linear ridge on the RAW axes, out-of-block?
    # (the gate already established "beyond topography"; this asks "is there nonlinear signal to unlock".)
    from sklearn.linear_model import Ridge
    yt = [[] for _ in AXES]; mlp_p = [[] for _ in AXES]; rdg_p = [[] for _ in AXES]
    t0 = time.time()
    for f in range(5):
        test = folds == f
        tr = train_mask(coords, test, folds != f, 5000)
        pred = fit_mlp(X[tr], Y[tr], X[test])
        rg = Ridge(alpha=10.0).fit(X[tr], Y[tr]); rpred = rg.predict(X[test])
        for j in range(len(AXES)):
            yt[j].append(Y[test, j]); mlp_p[j].append(pred[:, j]); rdg_p[j].append(rpred[:, j])
        print(f"  fold {f} done ({time.time()-t0:.0f}s)", flush=True)

    lines = ["# Texture nonlinear headroom (7b, frozen z_img, raw axes, block 20 km, 5-fold)\n",
             "Out-of-block R² of z_img on the RAW composition axes: linear `ridge_R2` vs nonlinear "
             "`mlp_R2`. The gate showed fine axes carry a small BEYOND-TOPOGRAPHY signal (~0.05); this "
             "asks whether a nonlinear head extracts MORE than linear (i.e. is grounding worth it).\n",
             "| axis | ridge_R2 | mlp_R2 | verdict |",
             "| --- | --- | --- | --- |"]
    print("\n=== NONLINEAR HEADROOM ===")
    for j, ax in enumerate(AXES):
        Yt = np.concatenate(yt[j]); mp = np.concatenate(mlp_p[j]); rp = np.concatenate(rdg_p[j])
        r_mlp = r2_score(Yt, mp); r_rdg = r2_score(Yt, rp)
        verdict = ("nonlinear-headroom" if (r_mlp > r_rdg + 0.02 and r_mlp > 0.08)
                   else "linear-only" if r_rdg > 0.03 else "floor")
        lines.append(f"| {ax} | {r_rdg:.3f} | {r_mlp:.3f} | {verdict} |")
        print(f"  {ax}: ridge_R2={r_rdg:+.3f}  mlp_R2={r_mlp:+.3f} -> {verdict}")
    with open(f"{OUT}/residual_headroom.md", "w") as fh:
        fh.write("\n".join(lines))
    print(f"\n[done] -> {OUT}/residual_headroom.md")


if __name__ == "__main__":
    main()
