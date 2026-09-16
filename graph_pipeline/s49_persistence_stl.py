#!/usr/bin/env python
"""s49 — content-regions Amendment 2 (post hoc, 2026-09-12; user "Do both"):

  persist   regions admitted by PERSISTENCE: valid at their rung (s44 tests) and reproduced at the neighbouring rungs of their
            own tree (best Jaccard >= 0.5); admitted regions linked across rungs into lineages; each lineage reported once at its
            finest admitted rung; the map assigns each cell to the finest admitted region containing it.  Frames F3 / FD / RAW.
  stl       the Swiss landscape typology (TYP_NR, 39 types) against the same cell fields: (a) type predicted from the cell's axis
            position held out by 5-km blocks (multinomial logistic + gradient boosting; F3 / FD / RAW; baselines majority and
            coordinates-only kNN), (b) AMI of the content regions with STL at every rung beside the other layers, (c) the
            known-boundary test on STL lines, (d) PERMANOVA of STL on the atom composition.
Outputs `content_regions/persistence/<frame>/` and `content_regions/stl_check/`. No names beyond STL's own published labels.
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
sys.path.insert(0, os.path.join(_HERE, "element_atlas"))
import s44_content_regions as S44  # noqa: E402
import s45_geo_structure as S45  # noqa: E402

STEP = "s49"
FRAMES = ["F3", "FD", "RAW"]
JBAR = 0.5
MIN_CELLS_TYPE = 30
N_NULL_LINES = 100


def log(m):
    print(f"[{STEP} {time.strftime('%m-%d %H:%M:%S')}] {m}", flush=True)


# =============================================================================
# persistence
# =============================================================================
def best_match(lab_a, lab_b):
    """for each region of lab_a: (best Jaccard, best region of lab_b)."""
    from scipy import sparse
    Ka, Kb = int(lab_a.max()) + 1, int(lab_b.max()) + 1
    C = sparse.coo_matrix((np.ones(len(lab_a)), (lab_a, lab_b)), shape=(Ka, Kb)).toarray()
    na = C.sum(1, keepdims=True); nb = C.sum(0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        J = C / (na + nb - C)
    J[np.isnan(J)] = 0
    return J.max(1), J.argmax(1)


def cmd_persist(a):
    from interrogation import io as iio
    um = json.load(open(os.path.join(iio.out_dir("7b_v2"), "regional_atoms", "units", "units_meta.json")))
    cant = um["layers"]["canton"]["levels"]; bio = {1: "Jura", 2: "Mittelland", 3: "N Alps", 4: "W Central Alps", 5: "E Central Alps", 6: "S Alps"}
    summary = []
    for fr in a.frames.split(","):
        d = S44.frame_dir(fr); out = os.path.join(S44.out_root(), "persistence", fr); os.makedirs(out, exist_ok=True)
        cells = pd.read_parquet(os.path.join(d, "cells.parquet")); regions = pd.read_parquet(os.path.join(d, "regions.parquet"))
        Ks = sorted(int(c.split("k")[1]) for c in cells.columns if c.startswith("region_k"))
        labs = {K: cells[f"region_k{K}"].to_numpy(np.int32) for K in Ks}
        lay = pd.read_parquet(os.path.join(d, "cell_layers.parquet")).set_index("cell").reindex(cells.cell)
        rec = []
        for i, K in enumerate(Ks):
            R = regions[regions.K == K].set_index("region")
            jp, rp = (best_match(labs[K], labs[Ks[i - 1]]) if i > 0 else (np.ones(K), -np.ones(K, int)))
            jn, rn = (best_match(labs[K], labs[Ks[i + 1]]) if i < len(Ks) - 1 else (np.ones(K), -np.ones(K, int)))
            for r in range(K):
                valid = bool(R.valid.get(r, False))
                rec.append({"frame": fr, "K": K, "region": r, "valid": valid, "j_prev": float(jp[r]), "r_prev": int(rp[r]), "j_next": float(jn[r]), "r_next": int(rn[r]),
                            "reproduced_neighbours": bool(jp[r] >= JBAR and jn[r] >= JBAR), "admitted": bool(valid and jp[r] >= JBAR and jn[r] >= JBAR),
                            "n_cells": int((labs[K] == r).sum())})
        A = pd.DataFrame(rec)
        # lineages: link (K, r) -> (K_next, r_next) when j_next >= JBAR, among ADMITTED regions
        adm = A[A.admitted].set_index(["K", "region"])
        parent = {}
        for K_i, K in enumerate(Ks[:-1]):
            Kn = Ks[K_i + 1]
            for (Kk, r), row in adm.iterrows():
                if Kk != K:
                    continue
                if row.j_next >= JBAR and (Kn, int(row.r_next)) in adm.index:
                    parent[(Kn, int(row.r_next))] = (K, r)
        lineage = {}; lid = 0
        for key in adm.index:
            if key in lineage:
                continue
            chain = [key]; k = key
            while k in parent:
                k = parent[k]; chain.append(k)
            root = chain[-1]
            if root in lineage:
                for c in chain:
                    lineage[c] = lineage[root]
            else:
                for c in chain:
                    lineage[c] = lid
                lid += 1
        A["lineage"] = [lineage.get((K, r), -1) for K, r in zip(A.K, A.region)]
        # representative = finest admitted rung per lineage; map = finest admitted region containing each cell
        reps = []
        assign = -np.ones(len(cells), np.int64); assign_K = np.zeros(len(cells), np.int32)
        for L_, g in A[A.admitted].groupby("lineage"):
            g = g.sort_values("K"); fin = g.iloc[-1]; m = labs[int(fin.K)] == int(fin.region)
            mc = lay.canton.to_numpy()[m]; mc = mc[mc >= 0]; mb = lay.biogeoregion.to_numpy()[m]; mb = mb[mb >= 0]
            reps.append({"frame": fr, "lineage": int(L_), "rungs": ",".join(str(int(k)) for k in g.K), "n_rungs": int(len(g)), "K_finest": int(fin.K), "region_finest": int(fin.region),
                         "n_cells": int(m.sum()), "elev": float(np.nanmean(lay.elev.to_numpy()[m])),
                         "canton": cant[int(np.bincount(mc).argmax())] if len(mc) else "?", "biogeoregion": bio.get(int(np.bincount(mb).argmax()), "?") if len(mb) else "?"})
        for K in Ks:                                   # coarse -> fine: finer admitted regions overwrite
            R = A[(A.K == K) & A.admitted]
            for r in R.region:
                m = labs[K] == r; assign[m] = lineage[(K, int(r))]; assign_K[m] = K
        reps = pd.DataFrame(reps).sort_values("n_cells", ascending=False) if reps else pd.DataFrame()
        cov = float((assign >= 0).mean())
        A.to_parquet(os.path.join(out, "regions_admitted.parquet"), index=False); reps.to_parquet(os.path.join(out, "lineages.parquet"), index=False)
        cm = cells[["cell", "gx", "gy"]].copy(); cm["lineage"] = assign; cm["K_assigned"] = assign_K; cm.to_parquet(os.path.join(out, "cells_persistent.parquet"), index=False)
        per_k = A.groupby("K").agg(valid=("valid", "sum"), reproduced=("reproduced_neighbours", "sum"), admitted=("admitted", "sum"), n=("region", "size"))
        summary.append({"frame": fr, "n_lineages": int(len(reps)), "coverage": cov, "per_K_admitted": per_k.admitted.to_dict(),
                        "lineages_ge_2_rungs": int((reps.n_rungs >= 2).sum()) if len(reps) else 0, "finest_rung_counts": reps.K_finest.value_counts().sort_index().to_dict() if len(reps) else {}})
        log(f"{fr}: admitted per K {per_k.admitted.to_dict()}; {len(reps)} lineages ({int((reps.n_rungs >= 2).sum()) if len(reps) else 0} over ≥ 2 rungs); map coverage {cov:.2f}")
        # report + map
        L = [f"# Persistent regions — frame {fr} (s49, Amendment 2; {time.strftime('%Y-%m-%d %H:%M')})", "",
             f"Admitted = valid at its rung AND reproduced at the neighbouring rungs (Jaccard ≥ {JBAR}). **{len(reps)} lineages**, {int((reps.n_rungs >= 2).sum()) if len(reps) else 0} persisting over ≥ 2 rungs; "
             f"the map (finest admitted region per cell) covers {100 * cov:.0f} % of cells.", "", "| K | regions | valid | reproduced at neighbours | admitted |", "|---|---|---|---|---|"]
        for K, r_ in per_k.iterrows():
            L.append(f"| {K} | {r_.n} | {r_.valid} | {r_.reproduced} | {r_.admitted} |")
        L += ["", "## Lineages (finest admitted rung as representative)", "", "| lineage | rungs | K finest | region | cells | elev | canton | biogeoregion |", "|---|---|---|---|---|---|---|---|"]
        for r_ in reps.itertuples():
            L.append(f"| {r_.lineage} | {r_.rungs} | {r_.K_finest} | r{r_.region_finest} | {r_.n_cells:,} | {r_.elev:.0f} | {r_.canton} | {r_.biogeoregion} |")
        open(os.path.join(out, "report.md"), "w").write("\n".join(L) + "\n")
        try:
            import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
            import s44_maps as M
            if S44.PLACE_UNITS != "lattice":
                raise RuntimeError("partition run: maps are drawn by the atlas (v2/atlas/atlas_regions.py), not the 1-km lattice drawer")
            fig, ax = plt.subplots(figsize=(11, 7.5)); m = assign >= 0
            u, inv = np.unique(assign[m], return_inverse=True)
            M.draw(ax, cells.gx.to_numpy()[m], cells.gy.to_numpy()[m], inv.astype(np.int32), None, f"{fr} persistent regions: {len(u)} lineages, finest admitted rung per cell ({100 * cov:.0f} % coverage)")
            fig.tight_layout(); fig.savefig(os.path.join(S44.out_root(), "maps", f"{fr}_persistent_regions.png"), dpi=150); plt.close(fig)
        except Exception as e:  # noqa: BLE001
            log(f"map skipped: {str(e)[:100]}")
    json.dump(summary, open(os.path.join(S44.out_root(), "persistence", "summary.json"), "w"), indent=2)


# =============================================================================
# STL check
# =============================================================================
def cmd_stl(a):
    from interrogation import io as iio
    from sklearn.model_selection import GroupKFold
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score, balanced_accuracy_score
    out = os.path.join(S44.out_root(), "stl_check"); os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    fld = S45.load_field("F3")
    cells, gx, gy = fld["cells"], fld["gx"], fld["gy"]
    # STL per cell = majority TYP_NR of the drawn frames
    fd = pd.read_parquet(os.path.join(S44.frame_dir("F3"), "frame_draw.parquet"))
    stl = pd.read_parquet(os.path.join(iio.out_dir("7b_v2"), "stl_point_validation.parquet"), columns=["TYP_NR", "NAME_DE"])
    typ = stl.TYP_NR.to_numpy(); names = stl.drop_duplicates("TYP_NR").set_index("TYP_NR").NAME_DE.to_dict()
    fd["typ"] = typ[fd.row.to_numpy()]
    fd = fd[fd.typ >= 0]
    maj = fd.groupby("cell").typ.agg(lambda s: s.value_counts().index[0])
    y_all = maj.reindex(cells).fillna(-1).to_numpy(np.int64)
    vc = pd.Series(y_all[y_all >= 0]).value_counts(); keep = set(vc[vc >= MIN_CELLS_TYPE].index)
    ok = np.isin(y_all, list(keep)); log(f"STL: {int(ok.sum()):,}/{len(cells):,} cells typed; {len(keep)} types with ≥ {MIN_CELLS_TYPE} cells")
    y = y_all[ok]; groups = fld["units"].blocks(5000.0)[ok]                 # 5-km blocks (lattice or partition centroids)
    fields = {"F3": fld["F"][ok]}
    for fr in ("FD", "RAW"):
        try:
            f2 = S45.load_field(fr); pos = pd.Series(np.arange(len(f2["cells"])), index=f2["cells"]).reindex(cells[ok]).to_numpy()
            m = ~np.isnan(pos); X = np.zeros((int(ok.sum()), f2["F"].shape[1]), np.float32); X[m] = f2["F"][pos[m].astype(int)]
            fields[fr] = X
        except Exception as e:  # noqa: BLE001
            log(f"{fr} field unavailable: {str(e)[:80]}")
    gkf = GroupKFold(n_splits=5)
    res = {"n_cells": int(ok.sum()), "n_types": len(keep), "majority_baseline": float(vc.max() / vc[vc >= MIN_CELLS_TYPE].sum()), "models": {}}
    per_type = {}
    def evaluate(name, make, X):
        pred = np.empty(len(y), np.int64); top3 = np.zeros(len(y), bool)
        for tr, te in gkf.split(X, y, groups):
            mdl = make(); mdl.fit(X[tr], y[tr]); pred[te] = mdl.predict(X[te])
            if hasattr(mdl, "predict_proba"):
                P = mdl.predict_proba(X[te]); cls = mdl.classes_; idx = np.argsort(-P, 1)[:, :3]; top3[te] = (cls[idx] == y[te][:, None]).any(1)
        acc, bal = accuracy_score(y, pred), balanced_accuracy_score(y, pred)
        res["models"][name] = {"accuracy": float(acc), "balanced_accuracy": float(bal), "top3": float(top3.mean())}
        per_type[name] = pd.Series(pred == y).groupby(y).mean()
        log(f"  {name}: accuracy {acc:.3f}, balanced {bal:.3f}, top-3 {top3.mean():.3f}")
        return pred
    log("STL classifiers (held out by 5-km blocks):")
    XY = np.stack([fld["units"].cx[ok], fld["units"].cy[ok]], 1).astype(np.float64) / 1000.0   # centroids in km
    evaluate("coordinates_knn15", lambda: KNeighborsClassifier(15), XY)
    for fr, X in fields.items():
        Xs = StandardScaler().fit_transform(X)
        evaluate(f"{fr}_logistic", lambda: LogisticRegression(max_iter=2000, C=1.0), Xs)
        evaluate(f"{fr}_gbm", lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=0), X)
    evaluate("F3+coordinates_gbm", lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=0), np.hstack([fields["F3"], XY]))
    pt = pd.DataFrame(per_type); pt["n_cells"] = vc.reindex(pt.index); pt["name"] = [names.get(t, "") for t in pt.index]
    pt.to_parquet(os.path.join(out, "per_type_recall.parquet"))
    # (b) AMI with content regions and other layers
    ami_rows = []
    for fr in a.frames.split(","):
        c = pd.read_parquet(os.path.join(S44.frame_dir(fr), "cells.parquet")).set_index("cell").reindex(cells[ok])
        for col in [k for k in c.columns if k.startswith("region_k")]:
            lab = c[col].fillna(-1).to_numpy(np.int64); m = lab >= 0
            ami_rows.append({"partition": f"{fr} {col}", "ami_stl": S44.ari_ami(lab[m], y[m])[1], "ari_stl": S44.ari_ami(lab[m], y[m])[0]})
    for name, arr in fld["layers"].items():
        v = arr[ok]; m = v >= 0
        ami_rows.append({"partition": name, "ami_stl": S44.ari_ami(v[m], y[m])[1], "ari_stl": S44.ari_ami(v[m], y[m])[0]})
    ami = pd.DataFrame(ami_rows); ami.to_parquet(os.path.join(out, "ami_stl.parquet"), index=False)
    # (c) known-boundary test on STL lines (F3 field, smooth null)
    A, qi, qj = fld["units"].contiguity(S44.DILATE); A1, _, _ = fld["units"].contiguity(1)
    Fs = S44.smooth_field(fld["F"], A1, fld["n"]); jump = ((Fs[qi] - Fs[qj]) ** 2).sum(1)
    t_all = y_all; both = (t_all[qi] >= 0) & (t_all[qj] >= 0); crossing = both & (t_all[qi] != t_all[qj])
    pars, _ = fld["units"].variograms(fld["F"], rng)
    pa, pb = np.minimum(t_all[qi][crossing], t_all[qj][crossing]), np.maximum(t_all[qi][crossing], t_all[qj][crossing])
    key = pa * 1000 + pb; u, inv, cnt = np.unique(key, return_inverse=True, return_counts=True); eidx = np.flatnonzero(crossing)
    obs_c = jump[crossing].mean() / jump[both & ~crossing].mean(); null_c = []; null_pair = np.zeros((N_NULL_LINES, len(u)))
    for it in range(N_NULL_LINES):
        G = fld["units"].grf_draw(pars, rng); G = (G - G.mean(0)) / np.maximum(G.std(0), 1e-9) * fld["F"].std(0)
        Gs = S44.smooth_field(G, A1, fld["n"]); gj = ((Gs[qi] - Gs[qj]) ** 2).sum(1)
        null_c.append(gj[crossing].mean() / gj[both & ~crossing].mean()); null_pair[it] = np.bincount(inv, weights=gj[eidx], minlength=len(u)) / cnt
    null_c = np.asarray(null_c)
    lines = {"n_crossing_edges": int(crossing.sum()), "contrast": float(obs_c), "null_mean": float(null_c.mean()), "null_sd": float(null_c.std()),
             "z": float((obs_c - null_c.mean()) / max(null_c.std(), 1e-9)), "p": float((np.sum(null_c >= obs_c) + 1) / (len(null_c) + 1))}
    obs_p = np.bincount(inv, weights=jump[eidx], minlength=len(u)) / cnt
    pairs = pd.DataFrame({"type_a": u // 1000, "type_b": u % 1000, "n_edges": cnt, "mean_jump": obs_p, "null_mean": null_pair.mean(0),
                          "z": (obs_p - null_pair.mean(0)) / np.maximum(null_pair.std(0), 1e-9), "p": (np.sum(null_pair >= obs_p[None, :], 0) + 1) / (N_NULL_LINES + 1)})
    pairs = pairs[pairs.n_edges >= 20]; pairs["name_a"] = pairs.type_a.map(names); pairs["name_b"] = pairs.type_b.map(names)
    pairs.to_parquet(os.path.join(out, "stl_boundary_pairs.parquet"), index=False)
    log(f"STL lines: contrast {obs_c:.3f} vs null {null_c.mean():.3f} ± {null_c.std():.3f} (z {lines['z']:.1f}); pairs z > 3: {int((pairs.z > 3).sum())}/{len(pairs)}, z < −3: {int((pairs.z < -3).sum())}")
    # (d) PERMANOVA on the atom composition — needs the regional-atom fields of the SAME place units (s39 `fields`);
    # on the partition those are atom-dependent and wait for the converged dictionary (ruling 2026-09-15 16:20)
    ra = os.path.join(iio.out_dir("7b_v2"), "regional_atoms" + S44.UNITS_SUFFIX)
    if os.path.exists(os.path.join(ra, "fields", "field_mean_resid.npy")):
        ra_cells = pd.read_parquet(os.path.join(ra, "cells.parquet")).cell.to_numpy(); rpos = pd.Series(np.arange(len(ra_cells)), index=ra_cells).reindex(cells[ok]).to_numpy(np.int64)
        el = pd.read_parquet(os.path.join(ra, "elements.parquet")); powered = np.flatnonzero(el.powered.to_numpy())
        Mres = np.load(os.path.join(ra, "fields", "field_mean_resid.npy"), mmap_mode="r"); o = np.argsort(rpos); X = np.asarray(Mres[rpos[o]][:, powered])[np.argsort(o)]
        H = np.sqrt(np.maximum(X, 0) / np.maximum(np.maximum(X, 0).sum(1, keepdims=True), 1e-12))
        perm = S45.bray_curtis_permanova(H, y, rng); perm["partition"] = "stl_typology"
        log(f"PERMANOVA STL on composition: pseudo-F {perm['pseudo_F']:.1f} R² {perm['R2']:.3f} p {perm['p']:.3f} (n {perm['n']}, groups {perm['n_groups']})")
    else:
        perm = {"partition": "stl_typology", "deferred": f"regional-atom fields absent under {ra} (partition atoms wait for the converged dictionary)"}
        log(f"PERMANOVA STL on composition: DEFERRED — {perm['deferred']}")
    res.update({"lines": lines, "permanova": perm, "ami": ami_rows, "code_sha": S44.code_sha()})
    json.dump(res, open(os.path.join(out, "stl_check.json"), "w"), indent=2, default=float)
    # report
    L = [f"# STL typology against the content field (s49, Amendment 2; {time.strftime('%Y-%m-%d %H:%M')})", "",
         f"{res['n_cells']:,} cells with a majority STL type; {res['n_types']} types with ≥ {MIN_CELLS_TYPE} cells; majority baseline {res['majority_baseline']:.3f}.", "",
         "## (a) STL type predicted from the cell field (5-fold, held out by 5-km blocks)", "", "| model | accuracy | balanced accuracy | top-3 |", "|---|---|---|---|"]
    for k, v in res["models"].items():
        L.append(f"| {k} | {v['accuracy']:.3f} | {v['balanced_accuracy']:.3f} | {v['top3']:.3f} |")
    best = max(res["models"], key=lambda k: res["models"][k]["balanced_accuracy"])
    L += ["", f"Per-type recall of `{best}` (types sorted by cells):", "", "| type | name | cells | recall |", "|---|---|---|---|"]
    for t, r_ in pt.sort_values("n_cells", ascending=False).iterrows():
        L.append(f"| {t} | {r_['name']} | {int(r_.n_cells)} | {r_[best]:.2f} |")
    L += ["", "## (b) Agreement with STL (AMI) — content regions at every rung, and the other layers", "", "| partition | AMI | ARI |", "|---|---|---|"]
    for r_ in ami.itertuples():
        L.append(f"| {r_.partition} | {r_.ami_stl:.3f} | {r_.ari_stl:.3f} |")
    L += ["", f"## (c) STL lines: contrast {lines['contrast']:.3f} vs smooth null {lines['null_mean']:.3f} ± {lines['null_sd']:.3f} (z {lines['z']:.1f}, p {lines['p']:.3f}); "
          f"type pairs z > 3: {int((pairs.z > 3).sum())} of {len(pairs)}, z < −3: {int((pairs.z < -3).sum())}", "",
          "| type a | type b | edges | jump | null | z |", "|---|---|---|---|---|---|"]
    for r_ in pd.concat([pairs.sort_values("z", ascending=False).head(12), pairs.sort_values("z").head(5)]).itertuples():
        L.append(f"| {r_.name_a} | {r_.name_b} | {r_.n_edges} | {r_.mean_jump:.2f} | {r_.null_mean:.2f} | {r_.z:.1f} |")
    if "pseudo_F" in perm:
        L += ["", f"## (d) PERMANOVA of STL on the atom composition: pseudo-F {perm['pseudo_F']:.1f}, R² {perm['R2']:.3f}, p {perm['p']:.3f} (n {perm['n']}, {perm['n_groups']} groups) — "
              "compare the s45 table: F3 regions K48 0.278, composition K32 0.227, zones 0.193, altitude 0.157, cantons 0.130, biogeoregions 0.097."]
    else:
        L += ["", f"## (d) PERMANOVA of STL on the atom composition: DEFERRED — {perm['deferred']}"]
    open(os.path.join(out, "report.md"), "w").write("\n".join(L) + "\n")
    log(f"written -> {out}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["persist", "stl"]); ap.add_argument("--frames", default=",".join(FRAMES)); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); {"persist": cmd_persist, "stl": cmd_stl}[a.cmd](a)


if __name__ == "__main__":
    main()
