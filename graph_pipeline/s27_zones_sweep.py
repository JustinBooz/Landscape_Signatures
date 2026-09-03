#!/usr/bin/env python
"""s27_zones_sweep — parameter sweep for the ZONES instrument, tuned ONLY on
planted ground truth (never on real data; the winning cell is frozen into the
certification battery and then applied to Switzerland once).

Swept factors:
  agreement   base-vs-replicate | replicate-vs-replicate (pairwise mean)
  noise_mult  replicate perturbation as a multiple of measured site noise
  ari_bar     reproducibility bar for accepting K
  k_rule      'largest' K clearing the bar | 'knee' (largest K before the
              biggest drop in the agreement curve, if it clears the bar)

Battery cases (all built from per-site noise sigma=1):
  levels2_3s   two regimes 3 sigma apart, 6-cell ramp, NO wall  -> K=2, purity>=0.9
  levels2_2s   two regimes 2 sigma apart (harder)               -> K=2 (reported;
               pass not required — sensitivity frontier)
  levels3      three stripes 3 sigma apart                      -> K=3, purity>=0.85
  constant     pure noise                                       -> K=1 (hard req)

A cell PASSES if levels2_3s, levels3 and constant all meet their requirement.
Among passing cells the pre-registered preference is the MOST CONSERVATIVE
(highest bar, then lowest noise_mult); ties broken by levels2_2s sensitivity.
Parallel over cells (multiprocessing); ~seconds per tree at G=40.
"""
import itertools
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s27_segment as S  # noqa: E402

G = 40
N_REPS = 10
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "dimzones_sweep_report.json")


def lattice():
    gx, gy = np.meshgrid(np.arange(G), np.arange(G))
    gx, gy = gx.ravel(), gy.ravel()
    pos = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(gx, gy))}
    return gx, gy, S._neighbors(pos)


def make_case(kind, gx, rng):
    if kind == "levels2_3s":
        t = np.clip((gx - (G // 2 - 3)) / 6.0, 0, 1)
        f = 3.0 * t
    elif kind == "levels2_2s":
        t = np.clip((gx - (G // 2 - 3)) / 6.0, 0, 1)
        f = 2.0 * t
    elif kind == "levels3":
        f = np.zeros(len(gx))
        f[(gx >= G // 3) & (gx < 2 * G // 3)] = 3.0
        f[gx >= 2 * G // 3] = 6.0
    else:
        f = np.zeros(len(gx))
    return f + rng.normal(0, 1.0, len(gx))


def truth_of(kind, gx):
    if kind.startswith("levels2"):
        return (gx >= G // 2).astype(int)
    if kind == "levels3":
        return (gx >= G // 3).astype(int) + (gx >= 2 * G // 3).astype(int)
    return np.zeros(len(gx), int)


def purity(L, truth, exclude=None):
    m = np.ones(len(L), bool) if exclude is None else ~exclude
    tot = 0
    for z in np.unique(L):
        zz = (L == z) & m
        if zz.sum():
            tot += np.bincount(truth[zz]).max()
    return tot / m.sum()


def pick_k_swept(feats, noise, nbr, rng, mode, mult, bar, k_rule, k_max=6,
                 metric="ari"):
    trees = [S.ward_tree(feats + rng.standard_normal(feats.shape) * noise * mult,
                         nbr) for _ in range(N_REPS)]
    base = S.ward_tree(feats, nbr)
    n = feats.shape[0]
    scores = {1: 1.0}
    for K in range(2, k_max + 1):
        agree = (lambda x, y: S.core_ari(x, y, nbr)) if metric == "core" \
            else S.ari
        if mode == "base":
            L0 = S.zone_labels(n, base, K)
            vals = [agree(L0, S.zone_labels(n, t, K)) for t in trees]
        else:
            labs = [S.zone_labels(n, t, K) for t in trees]
            vals = [agree(labs[i], labs[j])
                    for i in range(len(labs)) for j in range(i + 1, len(labs))]
        scores[K] = float(np.mean(vals))
    passing = [K for K in scores if scores[K] >= bar]
    if k_rule == "largest":
        K = max(passing)
    else:
        ks = sorted(scores)
        drops = {ks[i]: scores[ks[i]] - scores[ks[i + 1]]
                 for i in range(len(ks) - 1)}
        knee = max(drops, key=drops.get)
        K = knee if knee in passing else max(passing)
    return K, scores, base


def eval_cell(args):
    mode, mult, bar, k_rule, metric = args
    gx, gy, nbr = lattice()
    rng = np.random.default_rng(S.SEED)
    out = {"mode": mode, "noise_mult": mult, "ari_bar": bar,
           "k_rule": k_rule, "metric": metric}
    ok = True
    for kind, (k_want, pur_min, required) in {
            "levels2_3s": (2, 0.90, True), "levels2_2s": (2, 0.90, False),
            "levels3": (3, 0.85, True), "constant": (1, None, True)}.items():
        f = make_case(kind, gx, rng)
        K, scores, tree = pick_k_swept(f[:, None], np.ones((len(f), 1)), nbr,
                                       rng, mode, mult, bar, k_rule,
                                       metric=metric)
        rec = {"K": int(K)}
        if pur_min is not None and K == k_want:
            L = S.zone_labels(len(f), tree, K)
            rec["purity"] = round(purity(L, truth_of(kind, gx)), 3)
            good = K == k_want and rec["purity"] >= pur_min
        else:
            good = K == k_want
        rec["ok"] = bool(good)
        out[kind] = rec
        if required and not good:
            ok = False
    out["pass"] = ok
    return out


def main():
    cells = list(itertools.product(
        ("base", "pairwise"), (0.5, 0.7, 1.0), (0.5, 0.6, 0.7, 0.8),
        ("largest", "knee"), ("ari", "core")))
    print(f"[sweep] {len(cells)} cells x 4 cases", flush=True)
    with Pool(min(20, len(cells))) as p:
        rows = p.map(eval_cell, cells)
    passing = [r for r in rows if r["pass"]]
    # pre-registered preference: most conservative among passing
    # robustness re-test: winner must ALSO pass under 3 fresh seeds
    import numpy as _np
    def robust(cell):
        for seed_off in (1, 2, 3):
            S.SEED += seed_off
            try:
                r = eval_cell((cell["mode"], cell["noise_mult"], cell["ari_bar"],
                               cell["k_rule"], cell["metric"]))
            finally:
                S.SEED -= seed_off
            if not r["pass"]:
                return False
        return True
    passing = [c for c in passing if robust(c)]
    passing.sort(key=lambda r: (-r["ari_bar"], r["noise_mult"],
                                -int(r["levels2_2s"]["ok"])))
    report = {"cells": rows, "n_pass": len(passing),
              "winner": passing[0] if passing else None}
    with open(OUT, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[sweep] {len(passing)}/{len(rows)} cells pass")
    for r in passing[:6]:
        print("  PASS", {k: r[k] for k in ("mode", "noise_mult", "ari_bar",
                                           "k_rule", "metric")},
              "2s-sensitive:", r["levels2_2s"]["ok"])
    if passing:
        print("[sweep] winner:", {k: passing[0][k]
                                  for k in ("mode", "noise_mult", "ari_bar",
                                            "k_rule", "metric")})
    print(f"[sweep] wrote {OUT}")


if __name__ == "__main__":
    main()
