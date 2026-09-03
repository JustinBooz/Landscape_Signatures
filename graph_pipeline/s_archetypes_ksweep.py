"""K-sweep for the archetypal analysis: is K=48 a discovery or a convention?

Refits AA at K in a fixed grid on the EXACT registered fit sample
(archetypes.npz fit_index; iters/seed as the registered run) and evaluates on
a disjoint spatially-uniform HELD-OUT sample. The decision rule is stated
here, before results are seen:

  knee = kneedle criterion on held-out varexp(K) (K on log2 axis, curve
  min-max normalized; knee strength = max perpendicular distance to the
  first-to-last chord). STRENGTH > 0.15 => a natural K exists; if it differs
  from 48, it becomes the new default. STRENGTH <= 0.15 => the curve is
  smooth diminishing returns: K is a granularity DIAL, not a measurement —
  K=48 stays as a documented convention (the archetype-side analogue of the
  community-count threshold-sensitivity result).

Also reported: a random-anchor baseline (K sample points instead of fitted
corners), held-out mixture purity vs K (do types purify at any K? they
shouldn't, on the continuum finding), cross-K nestedness (median best cosine
of each smaller-K archetype in the larger-K set), and an identity check that
the K=48 refit reproduces the registered corners.

Outputs -> outputs/archetypes/k_sweep/  (report.json, per-K Z npz, curve png)
Registered artifacts are never touched. GPU (same rule as s_archetypes).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "8")

import numpy as np
import torch

import s_archetypes as SA
import interp_common

# EXCLUDED from v2 (WSF §2): K=48 is the KEPT granularity convention — the
# 2026-07-08 sweep found no natural K, and re-sweeping under v2 is not part of
# the registered program (a K change would force a full VLM refresh).
interp_common.refuse_v2(
    "s_archetypes_ksweep",
    "K=48 is kept for v2 (documented convention; no K-sweep registered)")

ADIR = SA.ADIR
KDIR = ADIR / "k_sweep"
GRID = [8, 12, 16, 24, 32, 48, 64, 96, 128]
ITERS = 400            # matches the registered fit (meta.json iters=400)
SEED = 0
HOLD_N, HOLD_SEED = 12_000, 7
KNEE_THRESHOLD = 0.15  # pre-stated


def held_out_varexp(Xh, Z):
    Ah = SA.assign_mixture(Xh, Z, iters=60)
    rss = float(((Ah @ Z - Xh) ** 2).sum())
    tss = float(((Xh - Xh.mean(0)) ** 2).sum())
    top1 = Ah.max(dim=1).values.detach().cpu().numpy()
    return 1.0 - rss / (tss + 1e-12), float(np.median(top1)), float((top1 > 0.8).mean())


def kneedle(ks, ve):
    x = (np.log2(ks) - np.log2(ks[0])) / (np.log2(ks[-1]) - np.log2(ks[0]))
    y = (np.asarray(ve) - ve[0]) / (ve[-1] - ve[0] + 1e-12)
    # perpendicular distance to the chord y=x (after normalization chord is the diagonal)
    d = (y - x) / np.sqrt(2)
    i = int(np.argmax(d))
    return {"knee_k": int(ks[i]), "strength": float(d[i]),
            "threshold": KNEE_THRESHOLD, "has_knee": bool(d[i] > KNEE_THRESHOLD)}


def main():
    dev = SA.resolve_device("cuda")
    KDIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    reg = np.load(ADIR / "archetypes.npz")
    fit_idx = reg["fit_index"]
    Z48_reg = torch.tensor(reg["Z"], dtype=torch.float32, device=dev)
    mm = np.memmap(SA.EMB, dtype=np.float16, mode="r", shape=(SA.N_ROWS, SA.DIM))
    X = torch.tensor(np.asarray(mm[np.sort(fit_idx)], np.float32), device=dev)
    hold_idx = SA.spatial_uniform_sample(HOLD_N, HOLD_SEED)
    hold_idx = np.setdiff1d(hold_idx, fit_idx)
    Xh = torch.tensor(np.asarray(mm[hold_idx], np.float32), device=dev)
    SA.log(f"[ksweep] fit {tuple(X.shape)} (registered sample) · held-out {tuple(Xh.shape)} "
           f"(disjoint, seed {HOLD_SEED}) · grid {GRID} · iters {ITERS} · {dev}")

    rng = np.random.default_rng(3)
    rows, Zs = [], {}
    for k in GRID:
        tk = time.time()
        A, B, Z, rss, ve_in, its = SA.aa_fit(X, k, ITERS, SEED)
        ve_h, top1_med, top1_p80 = held_out_varexp(Xh, Z)
        # random-anchor baseline: K sample points as "archetypes"
        ridx = rng.choice(X.shape[0], k, replace=False)
        ve_r, _, _ = held_out_varexp(Xh, X[ridx])
        Zs[k] = Z
        np.savez(KDIR / f"Z_k{k:03d}.npz", Z=Z.detach().cpu().numpy().astype(np.float32),
                 varexp_in=ve_in, varexp_hold=ve_h)
        rows.append({"k": k, "varexp_in": round(ve_in, 4), "varexp_hold": round(ve_h, 4),
                     "varexp_random_anchors": round(ve_r, 4), "iters_used": int(its),
                     "holdout_top1_median": round(top1_med, 3),
                     "holdout_top1_gt08": round(top1_p80, 4),
                     "fit_seconds": round(time.time() - tk, 1)})
        SA.log(f"[ksweep] K={k:>3}: ve_in={ve_in:.4f} ve_hold={ve_h:.4f} "
               f"(random {ve_r:.4f}) top1_med={top1_med:.2f} ({time.time()-tk:.0f}s)")

    # identity: does the K=48 refit reproduce the REGISTERED corners?
    def match_cos(Za, Zb):
        a = Za / (Za.norm(dim=1, keepdim=True) + 1e-9)
        b = Zb / (Zb.norm(dim=1, keepdim=True) + 1e-9)
        return (a @ b.T).max(dim=1).values.detach().cpu().numpy()
    id48 = match_cos(Z48_reg, Zs[48])
    # nestedness: smaller-K archetypes found within the next-larger set
    nested = []
    for ka, kb in zip(GRID[:-1], GRID[1:]):
        m = match_cos(Zs[ka], Zs[kb])
        nested.append({"k_small": ka, "k_large": kb,
                       "median_best_cos": round(float(np.median(m)), 4),
                       "min_best_cos": round(float(m.min()), 4)})
    ks = [r["k"] for r in rows]
    knee = kneedle(ks, [r["varexp_hold"] for r in rows])
    decision = (f"NATURAL K = {knee['knee_k']} (knee strength "
                f"{knee['strength']:.3f} > {KNEE_THRESHOLD})" if knee["has_knee"]
                else f"NO natural K (knee strength {knee['strength']:.3f} <= "
                     f"{KNEE_THRESHOLD}): K is a granularity dial; K=48 stays a "
                     f"documented convention")
    report = {"grid": GRID, "iters": ITERS, "seed": SEED,
              "fit_sample": "registered archetypes.npz fit_index (n=13,739)",
              "holdout": {"n": int(Xh.shape[0]), "seed": HOLD_SEED,
                          "rule": "spatial_uniform_sample, disjoint from fit"},
              "decision_rule": "pre-stated kneedle on held-out varexp; see module docstring",
              "results": rows, "knee": knee, "decision": decision,
              "registered48_refit_identity": {
                  "median_cos": round(float(np.median(id48)), 4),
                  "min_cos": round(float(id48.min()), 4)},
              "nestedness_adjacent": nested,
              "runtime_s": round(time.time() - t0, 1)}
    json.dump(report, (KDIR / "report.json").open("w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=140)
    ax.plot(ks, [r["varexp_hold"] for r in rows], "o-", color="#c8442c", label="held-out varexp (decision curve)")
    ax.plot(ks, [r["varexp_in"] for r in rows], "s--", color="#8a4be0", alpha=0.7, label="in-sample varexp")
    ax.plot(ks, [r["varexp_random_anchors"] for r in rows], "^:", color="#6b7280", alpha=0.8, label="random-anchor baseline")
    ax.axvline(48, color="#111", lw=0.8, ls=":", alpha=0.6)
    ax.text(48, ax.get_ylim()[0] + 0.01, " K=48 (registered)", fontsize=8)
    ax.set_xscale("log", base=2); ax.set_xticks(ks); ax.set_xticklabels(ks)
    ax.set_xlabel("K (archetypes)"); ax.set_ylabel("variance explained")
    ax.set_title(f"AA K-sweep — {decision}", fontsize=9.5)
    ax.legend(fontsize=8); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(KDIR / "varexp_curve.png")
    SA.log(f"[ksweep] {decision}")
    SA.log(f"[ksweep] wrote {KDIR}/report.json + varexp_curve.png ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
