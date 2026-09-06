#!/usr/bin/env python
"""s41_zone_partner_vitl — record a partner backbone's zone tree against the
7B zones (the unit set every frame is read against; user ruling 2026-09-03), and
extend the zone-stability badge to the fourth partner (user 2026-09-06 ~21:30).

For --variant V (vitl_v2; aim_v2 / vjepa2_v2 reproduce the trio's record as a check):
  1. zones_fullk.parquet for V (all cuts K = 2..48 of the three feature trees
     z_dim / z_grad / z_joint — the s27_k_sweep_report columns) if absent, from
     the canonical build_zone_features + ward_tree (identical construction).
  2. Site-aligned agreement with the 7B tree at the registered cuts:
     AMI and ARI at K = 48 (joint; the s34 / s38 / s39 unit set) and K = 193
     (z_grad; the caption stratification), plus the full K curve.
  3. Per 7B joint-K48 zone: best Jaccard of its site set against V's joint-K48
     zones — the s34 tie-break statistic — and the badge extension: mean best-
     Jaccard over the trio partners (AIM, V-JEPA2) vs over all partners incl. V.
Outputs (under V's variety_field/<tag>/):
  zones_fullk.parquet, zone_partner_vs_7b.parquet (per 7B zone), zone_partner_vs_7b.json.
CPU, minutes. Reported, never gating.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import config  # noqa: E402
import s27_segment as S  # noqa: E402
from s27_distinguished_k import features_for  # noqa: E402

B = HERE
OD = {"7b_v2": ("outputs_v2_7b", "native4096"), "aim_v2": ("outputs_v2_aim", "native4096"),
      "vjepa2_v2": ("outputs_v2_vjepa2", "native1664"), "vitl_v2": ("outputs_v2_vitl", "native1024")}
KS = list(range(2, 49))


def log(m):
    print(f"[s41 {time.strftime('%H:%M:%S')}] {m}", flush=True)


def ami(a, b):
    from sklearn.metrics import adjusted_mutual_info_score
    return float(adjusted_mutual_info_score(a, b))


def ari(a, b):
    from sklearn.metrics import adjusted_rand_score
    return float(adjusted_rand_score(a, b))


def fullk(od, tag):
    p = f"{B}/{od}/variety_field/{tag}/zones_fullk.parquet"
    if os.path.exists(p):
        return pd.read_parquet(p)
    F, feats = features_for(od, tag)
    pos = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(F.gx, F.gy))}
    nbr = S._neighbors(pos)
    cols = {"site_id": F.site_id.to_numpy(), "gx": F.gx.to_numpy(), "gy": F.gy.to_numpy(),
            "e": F.e.to_numpy(), "n": F.n.to_numpy()}
    for var, (X, _nz) in feats.items():
        tree = S.ward_tree(X, nbr)
        for K in KS:
            cols[f"zone_{var}_k{K}"] = S.zone_labels(len(F), tree, K)
        log(f"{od}: {var} tree cut at K=2..48")
    Z = pd.DataFrame(cols)
    Z.to_parquet(p, index=False)
    log(f"wrote {p}")
    return Z


def best_jaccard(sites_by_zone_a, labels_b_by_site):
    """per zone of A: max Jaccard of its site set vs any zone of B."""
    out = {}
    zb_sites = {}
    for s, z in labels_b_by_site.items():
        zb_sites.setdefault(int(z), set()).add(s)
    for za, sa in sites_by_zone_a.items():
        cand = {labels_b_by_site[s] for s in sa if s in labels_b_by_site}
        best = 0.0
        for zb in cand:
            sb = zb_sites[int(zb)]
            j = len(sa & sb) / len(sa | sb)
            best = max(best, j)
        out[za] = best
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="vitl_v2", choices=["vitl_v2", "aim_v2", "vjepa2_v2"])
    a = ap.parse_args()
    t0 = time.time()
    od7, tag7 = OD["7b_v2"]; odv, tagv = OD[a.variant]
    Z7 = fullk(od7, tag7); Zv = fullk(odv, tagv)
    A7 = pd.read_parquet(f"{B}/{od7}/variety_field/{tag7}/dimzones_assignment.parquet",
                         columns=["site_id", "zone_z_joint_k48"])
    Av = pd.read_parquet(f"{B}/{odv}/variety_field/{tagv}/dimzones_assignment.parquet",
                         columns=["site_id", "zone_z_joint_k48"])
    M = A7.merge(Av, on="site_id", suffixes=("_7b", "_v"))
    log(f"sites: 7B {len(A7):,}, {a.variant} {len(Av):,}, shared {len(M):,}")
    rep = {"variant": a.variant, "n_sites_7b": int(len(A7)), "n_sites_variant": int(len(Av)),
           "n_sites_shared": int(len(M)),
           "joint_k48": {"ami": ami(M.zone_z_joint_k48_7b, M.zone_z_joint_k48_v),
                         "ari": ari(M.zone_z_joint_k48_7b, M.zone_z_joint_k48_v),
                         "n_zones_7b": int(M.zone_z_joint_k48_7b.nunique()),
                         "n_zones_variant": int(M.zone_z_joint_k48_v.nunique())}}
    # K curves (fullk tables, site-aligned)
    ZM = Z7.merge(Zv, on="site_id", suffixes=("_7b", "_v"))
    curves = []
    for var in ("z_dim", "z_grad", "z_joint"):
        for K in KS:
            ca, cb = f"zone_{var}_k{K}_7b", f"zone_{var}_k{K}_v"
            if ca in ZM and cb in ZM:
                curves.append({"variant": var, "K": K, "ami": ami(ZM[ca], ZM[cb]), "ari": ari(ZM[ca], ZM[cb])})
    C = pd.DataFrame(curves)
    rep["k_curves"] = {v: {int(r.K): round(r.ami, 4) for r in C[C.variant == v].itertuples()} for v in C.variant.unique()}
    # K = 193 z_grad (caption stratification): cut both trees here
    F7, f7 = features_for(od7, tag7); Fv, fv = features_for(odv, tagv)
    t7 = S.ward_tree(f7["z_grad"][0], S._neighbors({(int(x), int(y)): i for i, (x, y) in enumerate(zip(F7.gx, F7.gy))}))
    tv = S.ward_tree(fv["z_grad"][0], S._neighbors({(int(x), int(y)): i for i, (x, y) in enumerate(zip(Fv.gx, Fv.gy))}))
    L7 = pd.Series(S.zone_labels(len(F7), t7, 193), index=F7.site_id.to_numpy())
    Lv = pd.Series(S.zone_labels(len(Fv), tv, 193), index=Fv.site_id.to_numpy())
    common = L7.index.intersection(Lv.index)
    rep["grad_k193"] = {"ami": ami(L7[common], Lv[common]), "ari": ari(L7[common], Lv[common]), "n_sites": int(len(common))}
    # per-7B-zone best Jaccard vs the variant, the trio partners, and the badge extension
    sites7 = {int(z): set(g.site_id.tolist()) for z, g in A7.groupby("zone_z_joint_k48")}
    rows = {int(z): {"zone": int(z), "n_sites": len(s)} for z, s in sites7.items()}
    partners = [a.variant] + [v for v in ("aim_v2", "vjepa2_v2") if v != a.variant]
    for v in partners:
        odp, tagp = OD[v]
        p = f"{B}/{odp}/variety_field/{tagp}/dimzones_assignment.parquet"
        if not os.path.exists(p):
            log(f"partner {v}: no dimzones — skipped"); continue
        Ap = pd.read_parquet(p, columns=["site_id", "zone_z_joint_k48"])
        lab = dict(zip(Ap.site_id.tolist(), Ap.zone_z_joint_k48.tolist()))
        bj = best_jaccard(sites7, lab)
        for z, j in bj.items():
            rows[z][f"best_jaccard_{v}"] = j
    P = pd.DataFrame(sorted(rows.values(), key=lambda r: r["zone"]))
    trio = [c for c in ("best_jaccard_aim_v2", "best_jaccard_vjepa2_v2") if c in P]
    if trio:
        P["mean_jaccard_trio"] = P[trio].mean(1)
    quad = trio + [f"best_jaccard_{a.variant}"] if f"best_jaccard_{a.variant}" in P and a.variant not in ("aim_v2", "vjepa2_v2") else trio
    if quad:
        P["mean_jaccard_all"] = P[quad].mean(1)
    # s34 badge: persistence = fraction of the cuts K in 20..48 of the 7B joint tree at
    # which the zone's site set is intact (identical to a zone of that cut)
    cut_sets = {}
    for K in range(20, 49):
        col = f"zone_z_joint_k{K}"
        if col in Z7:
            cut_sets[K] = {frozenset(g.site_id.tolist()) for _, g in Z7.groupby(col)}
    pers = {z: (sum(frozenset(s) in cs for cs in cut_sets.values()) / max(len(cut_sets), 1))
            for z, s in sites7.items()}
    P["persistence_7b"] = P.zone.map(pers)
    P["stable_badge"] = P.persistence_7b >= 0.5
    out_dir = f"{B}/{odv}/variety_field/{tagv}"
    P.to_parquet(f"{out_dir}/zone_partner_vs_7b.parquet", index=False)
    bj_col = f"best_jaccard_{a.variant}"
    rep["per_zone"] = {"best_jaccard_variant_median": float(P[bj_col].median()) if bj_col in P else None,
                       "best_jaccard_variant_p10": float(P[bj_col].quantile(0.1)) if bj_col in P else None,
                       "zones_with_variant_jaccard_ge_0.5": int((P[bj_col] >= 0.5).sum()) if bj_col in P else None,
                       "mean_jaccard_trio_median": float(P.mean_jaccard_trio.median()) if "mean_jaccard_trio" in P else None,
                       "mean_jaccard_all_median": float(P.mean_jaccard_all.median()) if "mean_jaccard_all" in P else None,
                       "stable_badges": int(P.stable_badge.sum()), "n_zones": int(len(P))}
    rep["seconds"] = round(time.time() - t0, 1)
    with open(f"{out_dir}/zone_partner_vs_7b.json", "w") as f:
        json.dump(rep, f, indent=1)
    log(json.dumps({k: v for k, v in rep.items() if k != "k_curves"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
