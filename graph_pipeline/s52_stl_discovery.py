#!/usr/bin/env python
"""s52 — novel-class discovery around the STL probe (registration `v2/stl_discovery_prereg.md` §2–3).

  battery   code-path checks (A planted subtype recovered, B smooth field inside a type admits <= 10 %, C planted failure blob)
  run       (a) subtypes: s44 regionaliser + persistence admission on the FD cell field restricted to each type's cells
            (b) merges: symmetrised held-out confusion >= 0.25 x the smaller type's recall, with the STL line test beside it
            (c) regional variants: per (type, FD lineage) held-out recall vs the type's overall recall, binomial, BH q <= 0.05
            (d) novel patterns: coherent held-out failure regions (queen components of failure cells sharing one (label, prediction),
                >= 20 cells), validated when they match an admitted FD region (which carries the s44 tests) at Jaccard >= 0.5
            (e) type vocabulary: linear-probe direction vs the 35 shared axes (verbatim pole terms) + atoms enriched in the type's
                cells (torus null; s42 / channel-A annotations)
Outputs `outputs_v2_7b/stl_discovery/`. CPU.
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
from scipy.sparse.csgraph import connected_components

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import s44_content_regions as S44  # noqa: E402
import s45_geo_structure as S45  # noqa: E402
import s49_persistence_stl as S49  # noqa: E402

STEP = "s52"
KS_SUB = [2, 3, 4, 6, 8, 12]
MIN_CELLS_SUBTYPE = 300
N_NULL_SUB = 60
MERGE_FRAC = 0.25
MIN_FAIL_CELLS = 20
JBAR = 0.5


def log(m):
    print(f"[{STEP} {time.strftime('%m-%d %H:%M:%S')}] {m}", flush=True)


def root():
    from interrogation import io as iio
    d = os.path.join(iio.out_dir("7b_v2"), "stl_discovery"); os.makedirs(d, exist_ok=True); return d


# ----------------------------------------------------------------------------- subtypes
def admitted_regions(cells_df, regions, Ks):
    """persistence admission (Amendment 2) on an analyse() output: admitted = valid & reproduced at neighbouring rungs."""
    labs = {K: cells_df[f"region_k{K}"].to_numpy(np.int32) for K in Ks if f"region_k{K}" in cells_df}
    Ks = [K for K in Ks if K in labs]; out = []
    for i, K in enumerate(Ks):
        R = regions[regions.K == K].set_index("region")
        jp = S49.best_match(labs[K], labs[Ks[i - 1]])[0] if i > 0 else np.ones(K)
        jn = S49.best_match(labs[K], labs[Ks[i + 1]])[0] if i < len(Ks) - 1 else np.ones(K)
        for r in range(K):
            out.append({"K": K, "region": r, "valid": bool(R.valid.get(r, False)), "j_prev": float(jp[r]), "j_next": float(jn[r]),
                        "admitted": bool(R.valid.get(r, False) and jp[r] >= JBAR and jn[r] >= JBAR), "n_cells": int((labs[K] == r).sum())})
    return pd.DataFrame(out), labs


def subtypes_for(fld, mask, n_null, seed):
    idx = np.flatnonzero(mask)
    inp = {"gx": fld["gx"][idx], "gy": fld["gy"][idx], "n_cell": fld["n"][idx], "F": fld["F"][idx], "F_raw": fld["F_raw"][idx],
           "halves": {h: (m[idx], Fv[idx]) for h, (m, Fv) in fld["halves"].items()}, "views": {v: (m[idx], Fv[idx]) for v, (m, Fv) in fld["views"].items()}, "layers": {}}
    regions, ladder, cells, _, meta, kept = S44.analyse(inp, Ks=KS_SUB, n_null=n_null, seed=seed, log_every=1000)
    adm, labs = admitted_regions(cells, regions, KS_SUB)
    cells["cell_index"] = idx[kept]
    return regions, adm, cells, meta


# ----------------------------------------------------------------------------- battery
def run_battery():
    out = os.path.join(_HERE, "outputs_synthetic", "stl_discovery_battery"); os.makedirs(out, exist_ok=True)
    res = {}
    fld = S45.load_field("FD"); gx, gy = fld["gx"], fld["gy"]
    rng = np.random.default_rng(5)
    # a "type" = a compact block of ~2,500 cells around the lattice centre
    cx, cy = np.median(gx), np.median(gy); d2 = (gx - cx) ** 2 + (gy - cy) ** 2; mask = d2 <= np.sort(d2)[2500]
    # A: planted subtype = contiguous blob inside the type, offset 1.5 sd on 3 axes in F, F_raw, halves, views
    f2 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in fld.items()}
    idx = np.flatnonzero(mask); sub = np.zeros(len(gx), bool)
    seed_i = idx[rng.integers(len(idx))]; dd = (gx - gx[seed_i]) ** 2 + (gy - gy[seed_i]) ** 2; sub[idx[np.argsort(dd[idx])[:400]]] = True
    axes = rng.choice(f2["F"].shape[1], 3, replace=False)
    def bump(Fv):
        G = Fv.copy(); G[np.ix_(sub, axes)] += 1.5; return G
    f2["F"] = bump(fld["F"]); f2["F_raw"] = bump(fld["F_raw"])
    f2["halves"] = {h: (m, bump(Fv)) for h, (m, Fv) in fld["halves"].items()}
    f2["views"] = {v: (m, bump(Fv)) for v, (m, Fv) in fld["views"].items()}
    regions, adm, cells, meta = subtypes_for(f2, mask, 30, 5)
    truth = sub[cells.cell_index.to_numpy()].astype(np.int32)
    best = 0.0; best_adm = False
    for K in KS_SUB:
        if f"region_k{K}" not in cells: continue
        lab = cells[f"region_k{K}"].to_numpy(); J = S44.best_jaccard(np.where(truth == 1, 0, 1).astype(np.int32), lab)[0]
        r = int(np.bincount(lab[truth == 1]).argmax()); a_ = adm[(adm.K == K) & (adm.region == r)]; rr = regions[(regions.K == K) & (regions.region == r)]
        log(f"  A: K={K} J={J:.2f} region {r}: valid {bool(rr.valid.iloc[0]) if len(rr) else None} sharper {bool(rr.sharper_than_smooth.iloc[0]) if len(rr) else None} "
            f"split {bool(rr.split_half_ok.iloc[0]) if len(rr) else None} cross {bool(rr.cross_backbone_ok.iloc[0]) if len(rr) else None} capture_sens {bool(rr.capture_sensitive.iloc[0]) if len(rr) else None} "
            f"j_prev {float(a_.j_prev.iloc[0]) if len(a_) else None:.2f} j_next {float(a_.j_next.iloc[0]) if len(a_) else None:.2f} admitted {bool(a_.admitted.iloc[0]) if len(a_) else None}")
        if J > best:
            best = J; best_adm = bool(a_.admitted.iloc[0]) if len(a_) else False
    res["A_jaccard"] = float(best); res["A_admitted"] = best_adm; res["A_pass"] = bool(best >= 0.5 and best_adm)
    log(f"battery A: planted subtype recovered at Jaccard {best:.2f}, admitted {best_adm}")
    # B: smooth field inside the type (GRF with the type's variogram) -> few admitted
    f3 = dict(fld); sub_idx = np.flatnonzero(mask)
    pars, _ = S44.fit_variograms(gx[sub_idx], gy[sub_idx], fld["F"][sub_idx], rng)
    def grf_full():
        G = np.zeros_like(fld["F"]); G[sub_idx] = S44.grf_draw(gx[sub_idx], gy[sub_idx], pars, rng); G[sub_idx] = (G[sub_idx] - G[sub_idx].mean(0)) / np.maximum(G[sub_idx].std(0), 1e-9); return G
    f3["F"] = grf_full(); f3["F_raw"] = f3["F"].copy() + rng.standard_normal(f3["F"].shape).astype(np.float32) * 0.05
    f3["halves"] = {h: (m, f3["F"] + rng.standard_normal(f3["F"].shape).astype(np.float32) * 0.3) for h, (m, _) in fld["halves"].items()}
    f3["views"] = {v: (m, f3["F"] * 0.8 + rng.standard_normal(f3["F"].shape).astype(np.float32) * 0.3) for v, (m, _) in fld["views"].items()}
    regions, adm, cells, meta = subtypes_for(f3, mask, 30, 6)
    fr = float(adm.admitted.mean()) if len(adm) else 0.0
    res["B_admitted_frac"] = fr; res["B_pass"] = bool(fr <= 0.10)
    log(f"battery B: smooth field inside a type — admitted fraction {fr:.3f} ({int(adm.admitted.sum())}/{len(adm)})")
    # C: planted failure blob -> one coherent failure region
    lab_cell = np.zeros(len(gx), np.int64); pred = lab_cell.copy(); pred[sub] = 1
    comps = failure_components(gx, gy, lab_cell, pred, min_cells=MIN_FAIL_CELLS)
    res["C_n_components"] = int(len(comps)); res["C_best_jaccard"] = float(max((len(set(c["cells"]) & set(np.flatnonzero(sub))) / len(set(c["cells"]) | set(np.flatnonzero(sub))) for c in comps), default=0.0))
    res["C_pass"] = bool(res["C_best_jaccard"] >= 0.9)
    log(f"battery C: planted failure blob -> {len(comps)} component(s), best Jaccard {res['C_best_jaccard']:.2f}")
    res["pass"] = bool(res["A_pass"] and res["B_pass"] and res["C_pass"]); res["code_sha"] = S44.code_sha(); res["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    json.dump(res, open(os.path.join(out, "battery.json"), "w"), indent=2)
    mp = os.path.join(out, "STL_DISCOVERY_CERTIFIED.marker")
    if res["pass"]: json.dump({"verdict": "PASS", "code_sha": res["code_sha"], "time": res["time"]}, open(mp, "w"))
    elif os.path.exists(mp): os.remove(mp)
    log(f"battery {'PASS' if res['pass'] else 'FAIL'}: {res}")
    return res["pass"]


def marker_valid():
    mp = os.path.join(_HERE, "outputs_synthetic", "stl_discovery_battery", "STL_DISCOVERY_CERTIFIED.marker")
    return os.path.exists(mp) and json.load(open(mp)).get("code_sha") == S44.code_sha()


# ----------------------------------------------------------------------------- failure components
def failure_components(gx, gy, lab_cell, pred_cell, min_cells=MIN_FAIL_CELLS):
    fail = (pred_cell >= 0) & (lab_cell >= 0) & (pred_cell != lab_cell)
    idx = np.flatnonzero(fail)
    if len(idx) == 0:
        return []
    A, _, _ = S44.contiguity(gx[idx], gy[idx], radius=1)
    key = lab_cell[idx] * 100000 + pred_cell[idx]
    Ac = A.tocoo(); same = key[Ac.row] == key[Ac.col]
    A2 = sparse.csr_matrix((np.ones(int(same.sum())), (Ac.row[same], Ac.col[same])), shape=A.shape)
    nc, comp = connected_components(A2, directed=False)
    out = []
    for c in range(nc):
        m = comp == c
        if m.sum() >= min_cells:
            out.append({"cells": idx[m], "label": int(lab_cell[idx[m]][0]), "pred": int(pred_cell[idx[m]][0]), "n_cells": int(m.sum())})
    return sorted(out, key=lambda r: -r["n_cells"])


# ----------------------------------------------------------------------------- run
def cmd_run(a):
    if not marker_valid():
        raise SystemExit(f"[{STEP}] battery marker missing or stale — run `battery` first")
    from interrogation import io as iio
    from scipy.stats import binomtest
    d = root(); pd_ = os.path.join(d, "probe")
    pr = pd.read_parquet(os.path.join(pd_, "predictions.parquet")); meta = json.load(open(os.path.join(pd_, "probe.json")))
    classes = np.asarray(meta["classes"]); names = {int(k): v for k, v in meta["types"].items()}; C = len(classes)
    types = pd.read_parquet(os.path.join(pd_, "types.parquet")).set_index("type")
    key = "pred_7b_v2_linear"; pr = pr[pr[key] >= 0]
    fld = S45.load_field("FD"); cells = fld["cells"]; gx, gy = fld["gx"], fld["gy"]
    pos = pd.Series(np.arange(len(cells)), index=cells)
    # cell-level majority label / prediction
    g = pr.groupby("cell")
    lab_c = g.y.agg(lambda s: s.value_counts().index[0]); pred_c = g[key].agg(lambda s: s.value_counts().index[0]); n_c = g.size()
    lab_cell = lab_c.reindex(cells).fillna(-1).to_numpy(np.int64); pred_cell = pred_c.reindex(cells).fillna(-1).to_numpy(np.int64)
    lin = pd.read_parquet(os.path.join(S44.out_root(), "persistence", "FD", "cells_persistent.parquet")).set_index("cell").lineage.reindex(cells).fillna(-1).to_numpy(np.int64)
    fd_adm = pd.read_parquet(os.path.join(S44.out_root(), "persistence", "FD", "regions_admitted.parquet")); fd_cells = pd.read_parquet(os.path.join(S44.out_root(), "FD", "cells.parquet")).set_index("cell").reindex(cells)
    fd_admitted = {K: np.where(np.isin(fd_cells[f"region_k{K}"].to_numpy(), fd_adm[(fd_adm.K == K) & fd_adm.admitted].region.to_numpy()), fd_cells[f"region_k{K}"].fillna(-1).to_numpy(np.int32), -1)
                   for K in sorted(int(c.split("k")[1]) for c in fd_cells.columns if c.startswith("region_k"))}
    # (a) subtypes
    sub_rows = []; os.makedirs(os.path.join(d, "subtypes"), exist_ok=True)
    for ti, t in enumerate(classes):
        mask = lab_cell == ti
        if mask.sum() < MIN_CELLS_SUBTYPE:
            continue
        regions, adm, cdf, m_ = subtypes_for(fld, mask, N_NULL_SUB, a.seed + ti)
        n_adm = int(adm.admitted.sum()); lineages = adm[adm.admitted]
        cdf["cell"] = cells[cdf.cell_index.to_numpy()]; cdf.to_parquet(os.path.join(d, "subtypes", f"type{int(t)}_cells.parquet"), index=False); adm.to_parquet(os.path.join(d, "subtypes", f"type{int(t)}_admitted.parquet"), index=False)
        per_k = adm.groupby("K").admitted.sum().to_dict()
        sub_rows.append({"type": int(t), "name": names.get(int(t), ""), "n_cells": int(mask.sum()), "n_admitted_regions": n_adm, "admitted_per_K": json.dumps({int(k): int(v) for k, v in per_k.items()}),
                         "n_valid_per_K": json.dumps(regions.groupby("K").valid.sum().astype(int).to_dict()), "cells_in_admitted_frac": float(adm[adm.admitted].n_cells.sum() / max(mask.sum(), 1)) if n_adm else 0.0})
        log(f"subtypes {names.get(int(t), t)}: {int(mask.sum())} cells → admitted per K {per_k}")
    subtypes = pd.DataFrame(sub_rows); subtypes.to_parquet(os.path.join(d, "subtypes.parquet"), index=False)
    # (b) merges
    conf = np.load(os.path.join(pd_, "confusion_7b_linear.npy")); P = conf / np.maximum(conf.sum(1, keepdims=True), 1); rec = np.diag(P)
    pairs = pd.read_parquet(os.path.join(S44.out_root(), "stl_check", "stl_boundary_pairs.parquet")) if os.path.exists(os.path.join(S44.out_root(), "stl_check", "stl_boundary_pairs.parquet")) else None
    mrows = []
    for i in range(C):
        for j in range(i + 1, C):
            s = 0.5 * (P[i, j] + P[j, i]); bar = MERGE_FRAC * min(rec[i], rec[j])
            if s >= bar and s > 0.02:
                z = np.nan
                if pairs is not None:
                    q = pairs[((pairs.type_a == classes[i]) & (pairs.type_b == classes[j])) | ((pairs.type_a == classes[j]) & (pairs.type_b == classes[i]))]
                    z = float(q.z.iloc[0]) if len(q) else np.nan
                mrows.append({"type_a": int(classes[i]), "name_a": names.get(int(classes[i]), ""), "type_b": int(classes[j]), "name_b": names.get(int(classes[j]), ""),
                              "confusion_sym": float(s), "recall_a": float(rec[i]), "recall_b": float(rec[j]), "line_z": z, "line_invisible": bool(np.isfinite(z) and z < 3)})
    merges = pd.DataFrame(mrows).sort_values("confusion_sym", ascending=False) if mrows else pd.DataFrame(); merges.to_parquet(os.path.join(d, "merges.parquet"), index=False)
    # (c) regional variants
    pr["lineage"] = lin[pos.reindex(pr.cell).fillna(-1).to_numpy(np.int64).clip(min=0)]; pr.loc[pos.reindex(pr.cell).isna().to_numpy(), "lineage"] = -1
    vrows = []
    for ti in range(C):
        pt = pr[pr.y == ti]; p0 = float((pt[key] == ti).mean()) if len(pt) else np.nan
        for L_, gL in pt[pt.lineage >= 0].groupby("lineage"):
            if len(gL) < 100: continue
            k_ = int((gL[key] == ti).sum()); pv = binomtest(k_, len(gL), p0).pvalue if 0 < p0 < 1 else 1.0
            wrong = gL[gL[key] != ti][key]; conf_t = int(wrong.value_counts().index[0]) if len(wrong) else -1
            vrows.append({"type": int(classes[ti]), "name": names.get(int(classes[ti]), ""), "lineage": int(L_), "n": int(len(gL)), "recall_here": k_ / len(gL), "recall_overall": p0,
                          "p": float(pv), "confused_with": int(classes[conf_t]) if conf_t >= 0 else -1, "confused_with_name": names.get(int(classes[conf_t]), "") if conf_t >= 0 else ""})
    variants = pd.DataFrame(vrows)
    if len(variants):
        variants["q"] = S45.S44_bh(variants.p.to_numpy()); variants["significant"] = variants.q <= 0.05; variants["direction"] = np.where(variants.recall_here < variants.recall_overall, "worse", "better")
    variants.to_parquet(os.path.join(d, "variants.parquet"), index=False)
    # (d) novel patterns
    comps = failure_components(gx, gy, lab_cell, pred_cell)
    nrows = []
    for i, c in enumerate(comps):
        m = np.zeros(len(cells), bool); m[c["cells"]] = True
        best = 0.0; bk = None
        for K, arr in fd_admitted.items():
            J = S44.best_jaccard(np.where(m, 0, 1).astype(np.int32), np.where(arr >= 0, arr, arr.max() + 1))[0] if (arr >= 0).any() else 0.0
            if J > best: best, bk = J, K
        nrows.append({"failure_region": i, "n_cells": c["n_cells"], "label": int(classes[c["label"]]), "label_name": names.get(int(classes[c["label"]]), ""), "looks_like": int(classes[c["pred"]]),
                      "looks_like_name": names.get(int(classes[c["pred"]]), ""), "n_frames": int(n_c.reindex(cells[c["cells"]]).fillna(0).sum()), "majority_lineage": int(np.bincount(lin[c["cells"]][lin[c["cells"]] >= 0]).argmax()) if (lin[c["cells"]] >= 0).any() else -1,
                      "best_jaccard_admitted_fd_region": float(best), "matched_K": bk, "validated": bool(best >= JBAR), "elev": float(np.nanmean(fld["elev"][c["cells"]]))})
    novel = pd.DataFrame(nrows); novel.to_parquet(os.path.join(d, "novel_failure_regions.parquet"), index=False)
    cm = pd.DataFrame({"cell": cells, "gx": gx, "gy": gy, "label": lab_cell, "pred": pred_cell, "failure_region": -1})
    for i, c in enumerate(comps): cm.loc[c["cells"], "failure_region"] = i
    cm.to_parquet(os.path.join(d, "cells_failures.parquet"), index=False)
    # (e) vocabulary
    W = np.load(os.path.join(pd_, "linear_directions_7b.npy")); A = np.load(os.path.join(iio.out_dir("7b_v2"), "env_axes", "F3", "axes_7b_v2.npy"))[:, :35]
    An = A / np.maximum(np.linalg.norm(A, axis=0, keepdims=True), 1e-9); Wn = W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-9)
    cos = Wn @ An; terms = S44._pole_terms("F3")
    ra = os.path.join(iio.out_dir("7b_v2"), "regional_atoms"); ra_cells = pd.read_parquet(os.path.join(ra, "cells.parquet")).cell.to_numpy()
    rpos = pd.Series(np.arange(len(ra_cells)), index=ra_cells).reindex(cells).to_numpy(np.int64); el = pd.read_parquet(os.path.join(ra, "elements.parquet")); powered = np.flatnonzero(el.powered.to_numpy())
    inc = np.load(os.path.join(ra, "fields", "field_incidence.npy"), mmap_mode="r"); o = np.argsort(rpos); INC = np.asarray(inc[rpos[o]][:, powered], np.float32)[np.argsort(o)]
    n_cell = fld["n"].astype(np.float64); corpus_inc = (INC * n_cell[:, None]).sum(0) / n_cell.sum()
    s42 = pd.read_parquet(os.path.join(iio.out_dir("7b_v2"), "interrogation", "dinotxt_atom_pass", "atom_terms.parquet")); s42 = s42[s42["rank"] <= 5].groupby("atom").term.apply(lambda s: " · ".join(map(str, s)))
    chA = pd.read_parquet(os.path.join(ra, "terms.parquet"), columns=["atom", "term", "z_consensus"]).sort_values("z_consensus", ascending=False).groupby("atom").term.apply(lambda s: " · ".join(map(str, s.head(4))))
    rng = np.random.default_rng(a.seed); import s47_region_profiles as S47
    vrows2 = []
    for ti, t in enumerate(classes):
        mask = lab_cell == ti
        if mask.sum() < MIN_CELLS_TYPE_VOC: continue
        top_ax = [(int(k), float(cos[ti, k])) for k in np.argsort(-np.abs(cos[ti]))[:4]]
        sel = np.flatnonzero(mask); w_in = n_cell[mask]; inc_in = (INC[mask] * w_in[:, None]).sum(0) / w_in.sum()
        null = np.empty((60, INC.shape[1]), np.float32)
        for s_ in range(60):
            sh = S47.shift_cells(gx, gy, sel, rng); sh = sh[~mask[sh]]
            if len(sh) < 5: null[s_] = corpus_inc; continue
            w = n_cell[sh]; null[s_] = (INC[sh] * w[:, None]).sum(0) / w.sum()
        zat = (inc_in - null.mean(0)) / np.maximum(null.std(0), 0.1 * corpus_inc + 1e-6); lift = inc_in / np.maximum(corpus_inc, 1e-9)
        top = [i for i in np.argsort(-zat) if lift[i] >= 2.0 and inc_in[i] >= 0.01][:8]
        vrows2.append({"type": int(t), "name": names.get(int(t), ""), "n_cells": int(mask.sum()),
                       "axes": "; ".join(f"axis {k} {'+' if v > 0 else '−'}{abs(v):.2f} ({terms.get(k, ('', ''))[0 if v > 0 else 1]})" for k, v in top_ax),
                       "atoms": "; ".join(f"a{int(powered[i])} ×{lift[i]:.1f} [{s42.get(int(powered[i]), '')} | {chA.get(int(powered[i]), '')}]" for i in top)})
    voc = pd.DataFrame(vrows2); voc.to_parquet(os.path.join(d, "vocabulary.parquet"), index=False)
    # report
    L = [f"# STL discovery (s52, {time.strftime('%Y-%m-%d %H:%M')})", "", f"Probe: " + ", ".join(f"{k} {v['accuracy']:.3f}" for k, v in meta["models"].items()) + f" (majority {meta['majority']:.3f}).", "",
         "## (a) Subtypes (s44 regionaliser inside each type's cells; persistence admission)", "", "| type | cells | admitted subtypes | per K | valid per K | cells in admitted |", "|---|---|---|---|---|---|"]
    for r in subtypes.sort_values("n_cells", ascending=False).itertuples():
        L.append(f"| {r.name} | {r.n_cells:,} | {r.n_admitted_regions} | {r.admitted_per_K} | {r.n_valid_per_K} | {r.cells_in_admitted_frac:.2f} |")
    L += ["", f"## (b) Merges (symmetrised held-out confusion ≥ {MERGE_FRAC} × the smaller recall; line z from the STL boundary test)", "", "| a | b | confusion | recall a / b | line z | line invisible |", "|---|---|---|---|---|---|"]
    for r in merges.itertuples():
        L.append(f"| {r.name_a} | {r.name_b} | {r.confusion_sym:.2f} | {r.recall_a:.2f} / {r.recall_b:.2f} | {r.line_z:.1f} | {'yes' if r.line_invisible else ''} |")
    if len(variants):
        sig = variants[variants.significant].sort_values(["type", "recall_here"])
        L += ["", f"## (c) Regional variants ({int(variants.significant.sum())} significant (type, lineage) cells of {len(variants)}; BH q ≤ 0.05)", "", "| type | lineage | n | recall here | overall | direction | confused with |", "|---|---|---|---|---|---|---|"]
        for r in sig.head(60).itertuples():
            L.append(f"| {r.name} | {r.lineage} | {r.n:,} | {r.recall_here:.2f} | {r.recall_overall:.2f} | {r.direction} | {r.confused_with_name} |")
    L += ["", f"## (d) Novel patterns: coherent failure regions (≥ {MIN_FAIL_CELLS} cells, one (label, prediction)); validated = matches an admitted FD region at Jaccard ≥ {JBAR}", "",
          "| region | cells | frames | labelled | looks like | lineage | elev | best J admitted FD | validated |", "|---|---|---|---|---|---|---|---|---|"]
    for r in novel.head(40).itertuples():
        L.append(f"| {r.failure_region} | {r.n_cells} | {r.n_frames:,} | {r.label_name} | {r.looks_like_name} | {r.majority_lineage} | {r.elev:.0f} | {r.best_jaccard_admitted_fd_region:.2f} | {'**yes**' if r.validated else ''} |")
    L += ["", "## (e) Type vocabulary (linear-probe direction vs the 35 shared axes; atoms enriched in the type's cells — annotations, never names)", "", "| type | cells | axes | atoms |", "|---|---|---|---|"]
    for r in voc.sort_values("n_cells", ascending=False).itertuples():
        L.append(f"| {r.name} | {r.n_cells:,} | {r.axes} | {r.atoms} |")
    open(os.path.join(d, "report.md"), "w").write("\n".join(L) + "\n")
    json.dump({"n_types_subtyped": int(len(subtypes)), "n_merges": int(len(merges)), "n_variant_cells": int(len(variants)), "n_variant_significant": int(variants.significant.sum()) if len(variants) else 0,
               "n_failure_regions": int(len(novel)), "n_validated": int(novel.validated.sum()) if len(novel) else 0, "code_sha": S44.code_sha()}, open(os.path.join(d, "meta.json"), "w"), indent=2)
    log(f"written -> {d}: subtypes over {len(subtypes)} types, {len(merges)} merges, {int(variants.significant.sum()) if len(variants) else 0} variant cells, {len(novel)} failure regions ({int(novel.validated.sum()) if len(novel) else 0} validated)")


MIN_CELLS_TYPE_VOC = 100


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["battery", "run"]); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
    if a.cmd == "battery":
        sys.exit(0 if run_battery() else 1)
    cmd_run(a)


if __name__ == "__main__":
    main()
