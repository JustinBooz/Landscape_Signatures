#!/usr/bin/env python
"""s48 — choosing the rung: content-regionalization Amendment 1 (registered 2026-09-11 18:05; user "Go ahead").

Per frame (F3, FD, RAW) over the s44 ladder K in {6, 8, 12, 16, 24, 32, 48, 64, 96}:
  1. null-bounded      every region sharper than the smooth-field null (from regions.parquet)
  2. stability         split-half + cross-backbone ARI within MARGIN of their ladder maximum, chain from the top (ladder.parquet)
  3. cross-frame       mean ARI with the other two frames within MARGIN of its maximum, chain from the top (cells.parquet)
  4. gap vs null       drop of the within-region SS share at each rung > q95 of the same drop on smooth-field draws regionalised
                       by the same procedure (recomputed here: GRF -> pool -> Ward -> refine); Tibshirani gap printed
Working rung = finest K passing all four; fine layer = finest K passing 1 and 4.
Variety zones on the content field: criterion 2 from `distinguished_k_curves.parquet` (their own invariance / stability curves),
criterion 4 with the zone partition held fixed at each rung. Outputs `content_regions/k_selection/`.
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import s44_content_regions as S44  # noqa: E402

STEP = "s48"
FRAMES = ["F3", "FD", "RAW"]
MARGIN = 0.25
MARGINS = [0.10, 0.25, 0.50]
N_NULL = {"F3": 100, "FD": 60, "RAW": 60}


def log(m):
    print(f"[{STEP} {time.strftime('%m-%d %H:%M:%S')}] {m}", flush=True)


def chain_pass(vals, margin):
    """finest K such that every rung up to it is within `margin` of the curve maximum (vals ordered by K)."""
    v = np.asarray(vals, float); ok = v >= (1 - margin) * np.nanmax(v)
    n = 0
    for o in ok:
        if not o:
            break
        n += 1
    return n            # number of leading rungs passing


def within_share(Fs, lab):
    K = int(lab.max()) + 1
    mean = np.zeros((K, Fs.shape[1])); np.add.at(mean, lab, Fs); cnt = np.bincount(lab, minlength=K)
    mean /= np.maximum(cnt, 1)[:, None]
    ss_w = ((Fs - mean[lab]) ** 2).sum(); ss_t = ((Fs - Fs.mean(0)) ** 2).sum()
    return ss_w / max(ss_t, 1e-12)


def load_frame(frame):
    d = S44.frame_dir(frame)
    cells = pd.read_parquet(os.path.join(d, "cells.parquet")); regions = pd.read_parquet(os.path.join(d, "regions.parquet"))
    ladder = pd.read_parquet(os.path.join(d, "ladder.parquet")); meta = json.load(open(os.path.join(d, "meta.json")))
    z = np.load(os.path.join(d, "fields.npz"))
    pos = pd.Series(np.arange(len(z["7b_v2__cells"])), index=z["7b_v2__cells"]).reindex(cells.cell).to_numpy(np.int64)
    F = z["7b_v2__resid"][pos]
    return cells, regions, ladder, meta, F


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--frames", default=",".join(FRAMES)); a = ap.parse_args()
    out = os.path.join(S44.out_root(), "k_selection"); os.makedirs(out, exist_ok=True)
    frames = a.frames.split(",")
    data = {fr: load_frame(fr) for fr in frames}
    Ks = [int(k) for k in data[frames[0]][3]["rungs"]]
    # ---- criterion 3: cross-frame ARI per K (common cells) ----
    cross = {fr: [] for fr in frames}
    for K in Ks:
        for fr in frames:
            c = data[fr][0].set_index("cell")[f"region_k{K}"]
            vals = []
            for other in frames:
                if other == fr:
                    continue
                o = data[other][0].set_index("cell")[f"region_k{K}"]
                j = c.to_frame("a").join(o.to_frame("b"), how="inner")
                vals.append(S44.ari_ami(j.a.to_numpy(), j.b.to_numpy())[0])
            cross[fr].append(float(np.mean(vals)) if vals else np.nan)
    rows, meta_all = [], {"rungs": Ks, "margin": MARGIN, "margins": MARGINS, "n_null": N_NULL, "seed": a.seed, "code_sha": S44.code_sha(), "frames": {}}
    rng = np.random.default_rng(a.seed)
    # ---- zones on the content field (F3 cells): fixed partition at each zone rung ----
    zone_rungs, zone_lab = [], {}
    try:
        from interrogation import io as iio
        Z = pd.read_parquet(os.path.join(iio.out_dir("7b_v2"), "variety_field", "native4096", "dimzones_assignment.parquet"))
        cells0 = data["F3"][0]
        from scipy.spatial import cKDTree
        sxy = Z[["e", "n"]].to_numpy(np.float64); cxy = np.stack([(cells0.gx.to_numpy() + 0.5) * 1000.0, (cells0.gy.to_numpy() + 0.5) * 1000.0], 1)
        dist, si = cKDTree(sxy).query(cxy); ok = dist <= 3500.0
        for col in [c for c in Z.columns if c.startswith("zone_z_joint_k")]:
            K = int(col.split("k")[1]); lab = -np.ones(len(cells0), np.int32); lab[ok] = Z[col].to_numpy()[si[ok]]
            u, inv = np.unique(lab[ok], return_inverse=True); lab2 = -np.ones(len(cells0), np.int32); lab2[ok] = inv
            zone_rungs.append(K); zone_lab[K] = lab2
        zone_rungs = sorted(zone_rungs)
        log(f"zones: rungs {zone_rungs}; {int(ok.sum()):,}/{len(cells0):,} F3 cells within 3.5 km of a site")
    except Exception as e:  # noqa: BLE001
        log(f"zones unavailable: {str(e)[:120]}")
    zone_W_obs, zone_W_null = {}, {K: [] for K in zone_rungs}
    for fr in frames:
        cells, regions, ladder, meta, F = data[fr]
        gx, gy, n = cells.gx.to_numpy(np.int64), cells.gy.to_numpy(np.int64), cells.n.to_numpy(np.float64)
        A, qi, qj = S44.contiguity(gx, gy); A1, _, _ = S44.contiguity(gx, gy, radius=1)
        Fs = S44.smooth_field(F, A1, n)
        pars = np.asarray(meta["variogram_pars"])
        # criterion 4: observed W(K) and null drops
        W_obs = {K: within_share(Fs, cells[f"region_k{K}"].to_numpy(np.int32)) for K in Ks}
        if fr == "F3":
            zone_W_obs = {K: within_share(Fs[zone_lab[K] >= 0], zone_lab[K][zone_lab[K] >= 0]) for K in zone_rungs}
        W_null = {K: [] for K in Ks}
        t0 = time.time()
        for it in range(N_NULL[fr]):
            G = S44.grf_draw(gx, gy, pars, rng); G = (G - G.mean(0)) / np.maximum(G.std(0), 1e-9) * F.std(0)
            Gs = S44.smooth_field(G, A1, n); ln = S44.ward_labels(Gs, A, Ks, A1)
            for K in Ks:
                W_null[K].append(within_share(Gs, ln[K]))
            if fr == "F3":
                for K in zone_rungs:
                    m = zone_lab[K] >= 0; zone_W_null[K].append(within_share(Gs[m], zone_lab[K][m]))
            if (it + 1) % 20 == 0:
                log(f"{fr}: null draws {it + 1}/{N_NULL[fr]} ({time.time() - t0:.0f}s)")
        prevK = [None] + Ks[:-1]
        d_obs = {K: (1.0 if p is None else W_obs[p]) - W_obs[K] for K, p in zip(Ks, prevK)}
        d_null = {K: (np.ones(N_NULL[fr]) if p is None else np.asarray(W_null[p])) - np.asarray(W_null[K]) for K, p in zip(Ks, prevK)}
        gap = {K: float(np.mean(np.log(np.maximum(W_null[K], 1e-9))) - np.log(max(W_obs[K], 1e-9))) for K in Ks}
        c4 = [d_obs[K] > np.quantile(d_null[K], 0.95) for K in Ks]
        # criterion 1
        c1 = [int(ladder.set_index("K").loc[K, "n_sharper"]) == K for K in Ks]
        # criterion 2 (chain rule at each margin)
        split = ladder.set_index("K").reindex(Ks).ari_split_half.to_numpy(float)
        views = [c for c in ladder.columns if c.startswith("ari_") and c not in ("ari_split_half", "ari_raw_vs_resid")]
        vcurves = {v: ladder.set_index("K").reindex(Ks)[v].to_numpy(float) for v in views}
        n2 = {m: min([chain_pass(split, m)] + [chain_pass(vc, m) for vc in vcurves.values()]) for m in MARGINS}
        n3 = {m: chain_pass(cross[fr], m) for m in MARGINS}
        # chains for 1 and 4
        def chain(flags):
            k = 0
            for f in flags:
                if not f:
                    break
                k += 1
            return k
        n1, n4 = chain(c1), chain(c4)
        n_all = min(n1, n2[MARGIN], n3[MARGIN], n4); n_fine = min(n1, n4)
        K_work = Ks[n_all - 1] if n_all else None; K_fine = Ks[n_fine - 1] if n_fine else None
        for i, K in enumerate(Ks):
            rows.append({"frame": fr, "K": K, "c1_all_sharper": bool(c1[i]), "n_sharper": int(ladder.set_index("K").loc[K, "n_sharper"]),
                         "ari_split_half": float(split[i]), **{v: float(vcurves[v][i]) for v in views}, "c2_pass_m25": i < n2[MARGIN],
                         "cross_frame_ari": float(cross[fr][i]), "c3_pass_m25": i < n3[MARGIN],
                         "W_obs": float(W_obs[K]), "W_null_mean": float(np.mean(W_null[K])), "drop_obs": float(d_obs[K]),
                         "drop_null_q95": float(np.quantile(d_null[K], 0.95)), "c4_pass": bool(c4[i]), "gap": gap[K],
                         "pass_all": i < n_all, "pass_null_based": i < n_fine})
        meta_all["frames"][fr] = {"K_working": K_work, "K_fine": K_fine, "K_c1": Ks[n1 - 1] if n1 else None, "K_c4": Ks[n4 - 1] if n4 else None,
                                  "K_c2_by_margin": {str(m): (Ks[n2[m] - 1] if n2[m] else None) for m in MARGINS},
                                  "K_c3_by_margin": {str(m): (Ks[n3[m] - 1] if n3[m] else None) for m in MARGINS}}
        log(f"{fr}: K1 {meta_all['frames'][fr]['K_c1']} · K2 {meta_all['frames'][fr]['K_c2_by_margin']} · K3 {meta_all['frames'][fr]['K_c3_by_margin']} · "
            f"K4 {meta_all['frames'][fr]['K_c4']} → WORKING {K_work}, FINE {K_fine}")
    # ---- zones ----
    zrows = []
    if zone_rungs:
        try:
            from interrogation import io as iio
            dk = pd.read_parquet(os.path.join(iio.out_dir("7b_v2"), "variety_field", "native4096", "distinguished_k_curves.parquet"))
            zc = dk[(dk.variant == "z_joint")]
        except Exception:  # noqa: BLE001
            zc = None
        prev = [None] + zone_rungs[:-1]
        for K, p in zip(zone_rungs, prev):
            d_obs = (1.0 if p is None else zone_W_obs[p]) - zone_W_obs[K]
            d_null = (np.ones(len(zone_W_null[K])) if p is None else np.asarray(zone_W_null[p])) - np.asarray(zone_W_null[K])
            r = {"K": K, "W_obs": float(zone_W_obs[K]), "W_null_mean": float(np.mean(zone_W_null[K])), "drop_obs": float(d_obs),
                 "drop_null_q95": float(np.quantile(d_null, 0.95)), "c4_pass": bool(d_obs > np.quantile(d_null, 0.95)),
                 "gap": float(np.mean(np.log(np.maximum(zone_W_null[K], 1e-9))) - np.log(max(zone_W_obs[K], 1e-9)))}
            if zc is not None:
                for crit in ("C1_invariance", "C2_stability"):
                    s = zc[(zc.criterion == crit) & (zc.K == K)]
                    r[crit] = float(s.value.mean()) if len(s) else np.nan
            zrows.append(r)
        zdf = pd.DataFrame(zrows)
        n4z = 0
        for f in zdf.c4_pass:
            if not f:
                break
            n4z += 1
        meta_all["zones"] = {"rungs": zone_rungs, "K_c4": zone_rungs[n4z - 1] if n4z else None}
        for crit in ("C1_invariance", "C2_stability"):
            if crit in zdf:
                v = zdf[crit].to_numpy(float)
                meta_all["zones"][f"K_{crit}_by_margin"] = {str(m): (zone_rungs[chain_pass(v, m) - 1] if chain_pass(v, m) else None) for m in MARGINS}
        log(f"zones: K4 (content-field gap) {meta_all['zones']['K_c4']}; own curves {{k: v for k, v in meta_all['zones'].items() if k.startswith('K_C')}}")
        zdf.to_parquet(os.path.join(out, "zones_criteria.parquet"), index=False)
    df = pd.DataFrame(rows); df.to_parquet(os.path.join(out, "ladder_criteria.parquet"), index=False)
    json.dump(meta_all, open(os.path.join(out, "meta.json"), "w"), indent=2)
    # ---- report ----
    L = [f"# Choosing the rung — content regions (s48, Amendment 1; {time.strftime('%Y-%m-%d %H:%M')})", "",
         f"Four criteria per frame over the ladder {Ks}; margin {MARGIN} of the curve maximum for 2 and 3 (sensitivity at {MARGINS}); chain rule from the top. "
         "Working rung = finest K passing all four; fine layer = finest K passing the two null-based criteria (1, 4).", ""]
    for fr in frames:
        m = meta_all["frames"][fr]; D = df[df.frame == fr]
        L += [f"## {fr}: **working rung {m['K_working']}**, fine layer {m['K_fine']}  (K1 {m['K_c1']} · K2 {m['K_c2_by_margin']} · K3 {m['K_c3_by_margin']} · K4 {m['K_c4']})", "",
              "| K | 1 all sharper | ARI split | " + " | ".join(v.replace("ari_", "") for v in views) + " | 2 | cross-frame ARI | 3 | W obs | W null | drop obs | drop null q95 | 4 | gap | all | null-based |",
              "|" + "---|" * (15 + len(views))]
        for r in D.itertuples():
            L.append(f"| {r.K} | {r.n_sharper}/{r.K} {'✓' if r.c1_all_sharper else ''} | {r.ari_split_half:.2f} | " + " | ".join(f"{getattr(r, v):.2f}" for v in views) +
                     f" | {'✓' if r.c2_pass_m25 else ''} | {r.cross_frame_ari:.2f} | {'✓' if r.c3_pass_m25 else ''} | {r.W_obs:.3f} | {r.W_null_mean:.3f} | {r.drop_obs:.3f} | {r.drop_null_q95:.3f} | "
                     f"{'✓' if r.c4_pass else ''} | {r.gap:.2f} | {'**✓**' if r.pass_all else ''} | {'✓' if r.pass_null_based else ''} |")
        L.append("")
    if zrows:
        mz = meta_all["zones"]
        L += [f"## Variety zones on the content field (fixed partition at each rung): criterion 4 chain ends at K {mz['K_c4']}; own curves " +
              "; ".join(f"{k} {v}" for k, v in mz.items() if k.startswith("K_C")), "",
              "| K | W obs | W null | drop obs | drop null q95 | 4 | gap | C1 invariance | C2 stability |", "|---|---|---|---|---|---|---|---|---|"]
        for r in zdf.itertuples():
            L.append(f"| {r.K} | {r.W_obs:.3f} | {r.W_null_mean:.3f} | {r.drop_obs:.3f} | {r.drop_null_q95:.3f} | {'✓' if r.c4_pass else ''} | {r.gap:.2f} | "
                     f"{getattr(r, 'C1_invariance', float('nan')):.2f} | {getattr(r, 'C2_stability', float('nan')):.2f} |")
    L += ["", "W = within-region sum of squares of the neighbour-pooled field / total; drop = W(previous rung) − W(K); null = smooth fields regionalised by the same "
          "tree procedure (for the zones: the fixed zone partition applied to the null field). gap = mean log W_null − log W_obs. Criterion 2 uses the s44 ladder's "
          "split-half and cross-backbone ARI; criterion 3 the ARI between frames on common cells."]
    open(os.path.join(out, "report.md"), "w").write("\n".join(L) + "\n")
    log(f"written -> {out}")


if __name__ == "__main__":
    main()
