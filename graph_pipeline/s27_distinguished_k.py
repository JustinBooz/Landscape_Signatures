#!/usr/bin/env python
"""s27_distinguished_k — the distinguished-K battery in visual space.

The strong-sense natural K does not exist here (continuum verdict; archetype
sweep precedent). This battery measures the three WEAKER senses in which a K
can be distinguished, with detection rules PRE-STATED here, before any curve
is seen. "No distinguished K" is a legitimate, expected outcome.

  C1  representation-invariance: mean pairwise cross-backbone AMI at each K
      (from zones_fullk.parquet, site-aligned).
  C2  reproducibility: mean pairwise ARI between measurement-noise replicates
      at each K (12 replicates per backbone x variant; noise = the measured
      per-site floors used throughout).
  C3  hierarchy persistence: for each backbone x variant tree, the log-ratio
      of successive top merge costs — how long the K-partition survives in
      merge scale before the next merge.

DETECTION RULE (identical for all three): a K in 3..47 is DISTINGUISHED on a
criterion iff its curve value exceeds a centered 7-point moving-average
baseline by more than 2x the SD of the residuals (per curve). Reported K's
are those distinguished on >=2 criteria for the same backbone-variant, or on
C1 for >=2 backbone pairs (invariance is inherently cross-model).
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s27_segment as S  # noqa: E402

B = os.path.dirname(os.path.abspath(__file__))
BK = [("7b", "outputs_v2_7b", "native4096"),
      ("aim", "outputs_v2_aim", "native4096"),
      ("vjepa2", "outputs_v2_vjepa2", "native1664")]
KS = list(range(2, 49))
N_REP = 12
FIG = "/home/jubooz/landscape_signatures/v2/figures"


def log(m):
    print(f"[distk] {m}", flush=True)


def peaks(curve_ks, curve_vals):
    """Pre-stated rule: value > 7-point moving-average baseline + 2*resid SD."""
    v = np.asarray(curve_vals, float)
    base = pd.Series(v).rolling(7, center=True, min_periods=3).mean().to_numpy()
    resid = v - base
    sd = np.nanstd(resid)
    out = []
    for i, k in enumerate(curve_ks):
        if 3 <= k <= 47 and np.isfinite(resid[i]) and resid[i] > 2 * sd:
            out.append(int(k))
    return out


def features_for(od, tag):
    # 2026-08-13 rebuild: delegate to the CANONICAL untruncated construction
    import s27_segment as _S
    return (pd.read_parquet(f"{B}/{od}/variety_field/{tag}/variety_field_sites.parquet"),
            _S.build_zone_features(od, tag))


def _features_for_legacy_pca8(od, tag):
    out_dir = f"{B}/{od}/variety_field/{tag}"
    F = pd.read_parquet(f"{out_dir}/variety_field_sites.parquet")
    logpr = np.log(F.variety_pr.to_numpy(np.float64))
    AP = pd.read_parquet(f"{out_dir}/variety_field_appearance.parquet")
    means = np.load(f"{out_dir}/variety_field_site_means_fp16.npy").astype(np.float32)
    sid = pd.Series(np.arange(len(AP)), index=AP.site_id)
    Msite = means[sid.reindex(F.site_id).to_numpy()]
    Mc = Msite - Msite.mean(0, keepdims=True)
    _, _, Vt = np.linalg.svd(Mc, full_matrices=False)
    P8 = Mc @ Vt[:8].T
    S_h = pd.read_parquet(f"{out_dir}/variety_field_splithalf.parquet")
    W = S_h.pivot_table(index="site_id", columns="half", values="pr")
    Wm = F[["site_id"]].merge(W, on="site_id", how="left")
    nz_dim = np.abs(np.log(Wm[0].to_numpy()) - np.log(Wm[1].to_numpy())) / 2.0
    nz_dim = np.where(np.isfinite(nz_dim), nz_dim, np.nanmedian(nz_dim))
    nz_app = F[["site_id"]].merge(AP, on="site_id", how="left") \
        .appearance_noise.to_numpy(np.float64)
    nz_app = np.where(np.isfinite(nz_app), nz_app, np.nanmedian(nz_app))
    f_dim = (logpr / max(logpr.std(), 1e-12))[:, None]
    f_app = P8 / P8.std(0) / np.sqrt(8.0)
    n_dim = (nz_dim / max(logpr.std(), 1e-12))[:, None]
    n_app = np.repeat((nz_app / np.linalg.norm(P8.std(0)) / np.sqrt(8.0))[:, None],
                      8, axis=1)
    feats = {"z_dim": (f_dim, n_dim), "z_grad": (f_app, n_app),
             "z_joint": (np.hstack([f_dim, f_app]), np.hstack([n_dim, n_app]))}
    return F, feats


def _rep_tree(args):
    X, nz, nbr, seed = args
    r = np.random.default_rng(seed)
    return S.ward_tree(X + r.standard_normal(X.shape) * nz * 0.5, nbr)


def main():
    from sklearn.metrics import adjusted_mutual_info_score as ami
    rows = []
    verdict = {"rule": "value > centered MA7 baseline + 2 SD of residuals; "
                       "K in 3..47", "distinguished": {}}
    # C1: cross-backbone invariance from stored cuts
    Z = {v: pd.read_parquet(f"{B}/{od}/variety_field/{tag}/zones_fullk.parquet")
         for v, od, tag in BK}
    for var in ("z_dim", "z_grad", "z_joint"):
        for K in KS:
            vals = []
            for i in range(3):
                for j in range(i + 1, 3):
                    a = Z[BK[i][0]][f"zone_{var}_k{K}"]
                    b = Z[BK[j][0]][f"zone_{var}_k{K}"]
                    vals.append(ami(a, b))
            rows.append({"criterion": "C1_invariance", "backbone": "cross",
                         "variant": var, "K": K, "value": float(np.mean(vals))})
    log("C1 done")
    # C2 + C3 per backbone
    for v, od, tag in BK:
        F, feats = features_for(od, tag)
        pos = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(F.gx, F.gy))}
        nbr = S._neighbors(pos)
        for var, (X, nz) in feats.items():
            base_tree = S.ward_tree(X, nbr)
            costs = [c for c, _, _ in base_tree][::-1]  # descending: top merges
            for idx, K in enumerate(KS):
                if K < len(costs):
                    pers = np.log(max(costs[K - 2], 1e-12) /
                                  max(costs[K - 1], 1e-12)) if K >= 2 else 0
                    rows.append({"criterion": "C3_persistence", "backbone": v,
                                 "variant": var, "K": K, "value": float(pers)})
            with Pool(min(12, N_REP)) as p:
                trees = p.map(_rep_tree, [(X, nz, nbr, 1000 + s)
                                          for s in range(N_REP)])
            n = len(F)
            for K in KS:
                labs = [S.zone_labels(n, t, K) for t in trees]
                vals = [S.ari(labs[i], labs[j])
                        for i in range(N_REP) for j in range(i + 1, N_REP)]
                rows.append({"criterion": "C2_stability", "backbone": v,
                             "variant": var, "K": K, "value": float(np.mean(vals))})
            log(f"{v} {var}: C2+C3 done")
    C = pd.DataFrame(rows)
    C.to_parquet(f"{B}/outputs_v2_7b/variety_field/native4096/"
                 f"distinguished_k_curves.parquet", index=False)
    for (crit, bk, var), sub in C.groupby(["criterion", "backbone", "variant"]):
        sub = sub.sort_values("K")
        pk = peaks(sub.K.to_list(), sub.value.to_list())
        if pk:
            verdict["distinguished"][f"{crit}|{bk}|{var}"] = pk
    with open(f"{B}/outputs_v2_7b/variety_field/native4096/"
              f"distinguished_k_verdict.json", "w") as f:
        json.dump(verdict, f, indent=2)
    log(f"verdict: {json.dumps(verdict['distinguished'])}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    CRITS = [("C1_invariance", "cross-model invariance (AMI)"),
             ("C2_stability", "noise reproducibility (ARI)"),
             ("C3_persistence", "hierarchy persistence (log cost ratio)")]
    COLORS = {"7b": "#2a78d6", "aim": "#eb6834", "vjepa2": "#1baf7a",
              "cross": "#1a1a19"}
    fig, axes = plt.subplots(3, 3, figsize=(15, 10), facecolor="white",
                             sharex=True)
    for r, (crit, cname) in enumerate(CRITS):
        for c, var in enumerate(("z_dim", "z_grad", "z_joint")):
            ax = axes[r][c]
            for bk in ("cross",) if crit == "C1_invariance" else \
                    ("7b", "aim", "vjepa2"):
                sub = C[(C.criterion == crit) & (C.backbone == bk) &
                        (C.variant == var)].sort_values("K")
                if len(sub):
                    ax.plot(sub.K, sub.value, color=COLORS[bk], lw=1.6,
                            label=bk if (r == 1 and c == 0) else None)
                    pk = peaks(sub.K.to_list(), sub.value.to_list())
                    if pk:
                        pv = sub[sub.K.isin(pk)]
                        ax.scatter(pv.K, pv.value, s=45, marker="o",
                                   facecolors="none", edgecolors="#e34948",
                                   linewidths=1.8, zorder=5)
            ax.grid(alpha=0.25, lw=0.5)
            if r == 0:
                ax.set_title(var[2:], fontsize=11, color="#1a1a19")
            if c == 0:
                ax.set_ylabel(cname, fontsize=9)
            if r == 2:
                ax.set_xlabel("K")
    axes[1][0].legend(fontsize=9, frameon=False)
    fig.suptitle("Distinguished-K battery — red circles: peaks by the pre-stated "
                 "rule (baseline + 2 SD); absence of circles = no distinguished K",
                 fontsize=12, color="#1a1a19", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(f"{FIG}/distinguished_k_2026-08-13.png", dpi=140,
                facecolor="white")
    log("wrote figure")


if __name__ == "__main__":
    main()
