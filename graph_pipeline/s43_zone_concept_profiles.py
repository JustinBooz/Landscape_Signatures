#!/usr/bin/env python
"""s43_zone_concept_profiles — concepts for the 53 joint zones from the photographs'
own language, the DIRECT route (registration v2/zone_concept_profiles_prereg.md;
user ruling 2026-09-09 ~19:50: "I want a concept to emerge, not pass some arbitrary
gate … more usefully a cluster of words"). Characterise, never gate.

Per zone × caption family: Fightin' Words z (certified legc_caption_concept.fw_zscores,
vectorised here and asserted equal) of every term, in-zone vs the family's other
captioned frames; A8 weighted Stouffer consensus across families; torus-shift null of the
zone's own site set (200 shifts, self-masked) → per-term null q95 + empirical p.
Clusters of words per zone: co-occurrence view (Jaccard over the zone's frames) and
semantic view (DINO.txt text space, fingerprinted), agglomerative, silhouette-picked k;
convergence with the atom route (s42 DINO.txt readings, s39 channel A) reported.
CLI: battery | run [--n-null 200] [--top 60]      CPU; gate >= 24 G.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import sparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
R = "/home/jubooz/landscape_signatures"
B7 = os.path.join(HERE, "outputs_v2_7b")
OUT = os.path.join(B7, "zone_concepts")
MARKER = os.path.join(OUT, "ZONE_CONCEPTS_CERTIFIED.marker")
MAIN = os.path.join(R, "v2_data", "caption_campaign")
TARGETED = os.path.join(MAIN, "targeted", "regional_atoms")
EXTRA_STORES = []          # further targeted stores joined into the union (set by callers, e.g. s47 adds targeted/fd_lineages; 2026-09-12)
ZONES = os.path.join(B7, "variety_field", "native4096", "dimzones_assignment.parquet")
CONCEPT_MARKER = os.path.join(HERE, "outputs_synthetic", "caption_concept_battery", "CAPTION_CONCEPT_BATTERY_CERTIFIED.marker")
SITE_RADIUS_M, MIN_SHIFT_M = 3500.0, 10000.0
MIN_FRAMES_TERM, TOP, N_NULL, SEED, A0 = 50, 60, 200, 20260909, 1000.0
K_GRID = range(2, 9)


def log(m):
    print(f"[s43 {time.strftime('%H:%M:%S')}] {m}", flush=True)


def _sha():
    return hashlib.sha1(open(__file__, "rb").read()).hexdigest()


# ----------------------------------------------------------------------------- statistics
def fw_vec(ya, n_a, yb, n_b, a0_mass=A0):
    """vectorised Fightin' Words z — the certified fw_zscores formula (prior mass apportioned
    by corpus frequency); ya/yb: presence counts per term (V,), n_a/n_b: frame counts."""
    ya = np.asarray(ya, np.float64); yb = np.asarray(yb, np.float64)
    total = ya.sum() + yb.sum()
    a0 = a0_mass * (ya + yb) / max(total, 1.0)
    present = (ya + yb) > 0            # the certified function only scores terms present in either group
    with np.errstate(divide="ignore", invalid="ignore"):
        la = np.log((ya + a0) / (n_a - ya + a0)); lb = np.log((yb + a0) / (n_b - yb + a0))
        var = 1.0 / (ya + a0) + 1.0 / (n_a - ya + a0) + 1.0 / (yb + a0) + 1.0 / (n_b - yb + a0)
        z = (la - lb) / np.sqrt(var)
    return np.where(present, z, 0.0)


def stouffer_vec(Z, weights):
    """weighted Stouffer over families (columns of Z aligned with weights); 0 where a family is absent."""
    w = np.asarray(weights, np.float64)
    return (Z @ w) / np.sqrt(np.dot(w, w))


# ----------------------------------------------------------------------------- data
def load_union(vocab_min=MIN_FRAMES_TERM):
    """presence matrices per family over the union frame set; returns
    (uids, rows, xy, source, families, {fam: csr(F x V)}, terms, term_n_frames)."""
    from interrogation import io as iio
    import legc_caption_concept as CC
    caches = []
    for store in (MAIN, TARGETED, *EXTRA_STORES):
        cp = os.path.join(store, "caption_terms_cache.parquet"); fp = os.path.join(store, "frames.parquet")
        if os.path.exists(cp) and os.path.exists(fp):
            c = pd.read_parquet(cp); f = pd.read_parquet(fp, columns=["image_uid", "row", "source"])
            c = c.merge(f, on="image_uid", how="inner"); c["store"] = os.path.basename(store); caches.append(c)
            log(f"{os.path.basename(store)}: {len(c):,} caption rows, {c.image_uid.nunique():,} frames, families {sorted(c.model.unique())}")
    C = pd.concat(caches, ignore_index=True)
    C = C.drop_duplicates(["image_uid", "model"], keep="first")
    frames = C[["image_uid", "row", "source"]].drop_duplicates("image_uid").reset_index(drop=True)
    uid2i = pd.Series(np.arange(len(frames)), index=frames.image_uid.astype(str))
    # vocabulary: terms on >= vocab_min frames of the union (any family)
    per_term_frames = {}
    for r in C.itertuples():
        i = uid2i[str(r.image_uid)]
        for t in set(r.terms):
            per_term_frames.setdefault(t, set()).add(i)
    terms = sorted(t for t, s in per_term_frames.items() if len(s) >= vocab_min)
    tid = {t: j for j, t in enumerate(terms)}
    n_fr = np.array([len(per_term_frames[t]) for t in terms])
    families = [f for f in CC.FAMILIES if f in set(C.model)]
    P = {}
    for fam in families:
        sub = C[C.model == fam]
        rows_, cols_ = [], []
        for r in sub.itertuples():
            i = uid2i[str(r.image_uid)]
            for t in set(r.terms):
                j = tid.get(t)
                if j is not None:
                    rows_.append(i); cols_.append(j)
        P[fam] = sparse.csr_matrix((np.ones(len(rows_), np.float32), (rows_, cols_)), shape=(len(frames), len(terms)))
    captioned = {fam: np.asarray(P[fam].sum(1)).ravel() > -1 for fam in families}   # placeholder; real mask below
    for fam in families:
        m = np.zeros(len(frames), bool); m[uid2i[C[C.model == fam].image_uid.astype(str)].to_numpy()] = True
        captioned[fam] = m
    xy = iio.lv95("7b_v2")[frames.row.to_numpy()]
    log(f"union: {len(frames):,} frames, {len(terms):,} terms (>= {vocab_min} frames), families {families}")
    return frames, xy, families, P, captioned, terms, n_fr


def zone_of(xy, sites_xy, site_zone, radius=SITE_RADIUS_M):
    from scipy.spatial import cKDTree
    d, i = cKDTree(sites_xy).query(xy)
    z = site_zone[i].astype(int); z[d > radius] = -1
    return z


def zone_mask_shifted(xy, zone_sites_xy, bbox, rng, radius=SITE_RADIUS_M, min_shift=MIN_SHIFT_M):
    """frames within `radius` of the zone's site set shifted on the torus of the lattice bbox."""
    from scipy.spatial import cKDTree
    (e0, e1), (n0, n1) = bbox
    while True:
        dx, dy = rng.uniform(-(e1 - e0), e1 - e0), rng.uniform(-(n1 - n0), n1 - n0)
        if np.hypot(dx, dy) >= min_shift:
            break
    s = zone_sites_xy.copy()
    s[:, 0] = e0 + (s[:, 0] - e0 + dx) % (e1 - e0); s[:, 1] = n0 + (s[:, 1] - n0 + dy) % (n1 - n0)
    d, _ = cKDTree(s).query(xy)
    return d <= radius


def zone_scores(P, captioned, families, in_mask, weights):
    """per-family FW z (V x F) and the consensus Z (V,) for a frame mask."""
    Zf = np.zeros((next(iter(P.values())).shape[1], len(families)))
    for k, fam in enumerate(families):
        a = in_mask & captioned[fam]; b = (~in_mask) & captioned[fam]
        n_a, n_b = int(a.sum()), int(b.sum())
        if n_a < 5 or n_b < 5:
            continue
        ya = np.asarray(P[fam][a].sum(0)).ravel(); yb = np.asarray(P[fam][b].sum(0)).ravel()
        Zf[:, k] = fw_vec(ya, n_a, yb, n_b)
    return Zf, stouffer_vec(Zf, [weights[f] for f in families])


# ----------------------------------------------------------------------------- clustering
def cluster_terms(S, rng):
    """S: similarity (n x n) in [0,1]; agglomerative average linkage on 1-S, k by silhouette in K_GRID."""
    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.spatial.distance import squareform
    from sklearn.metrics import silhouette_score
    n = S.shape[0]
    if n < 4:
        return np.zeros(n, int), 1, float("nan")
    D = 1.0 - np.clip(S, 0, 1); np.fill_diagonal(D, 0.0)
    L = linkage(squareform(D, checks=False), method="average")
    best = (None, -2.0, 1)
    for k in K_GRID:
        if k >= n:
            break
        lab = fcluster(L, k, criterion="maxclust") - 1
        if len(np.unique(lab)) < 2:
            continue
        s = silhouette_score(D, lab, metric="precomputed")
        if s > best[1]:
            best = (lab, s, k)
    return best[0] if best[0] is not None else np.zeros(n, int), best[2], float(best[1])


# ----------------------------------------------------------------------------- battery
def cmd_battery(a):
    import legc_caption_concept as CC
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)
    rep = {"code_sha1": _sha(), "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    # (A) vectorised FW == certified FW
    V = 400; ya = rng.integers(0, 300, V); yb = rng.integers(0, 3000, V); n_a, n_b = 400, 5000
    ca = {f"t{j}": int(ya[j]) for j in range(V)}; cb = {f"t{j}": int(yb[j]) for j in range(V)}
    ref = CC.fw_zscores(ca, n_a, cb, n_b, a0_mass=A0); mine = fw_vec(ya, n_a, yb, n_b)
    dmax = float(max(abs(ref[f"t{j}"] - mine[j]) for j in range(V)))
    rep["A_fw_identity"] = {"max_abs_diff": dmax, "pass": dmax < 1e-9}
    # synthetic corpus for (B) and (C): 6,000 frames on a lattice, one family, background terms
    n, V = 6000, 300
    xy = np.column_stack([rng.uniform(2.50e6, 2.80e6, n), rng.uniform(1.08e6, 1.29e6, n)])
    base_p = rng.uniform(0.01, 0.3, V)
    Pm = (rng.uniform(size=(n, V)) < base_p[None, :]).astype(np.float32)
    families = ["gemma4"]; weights = {"gemma4": 1.0}
    zone = (xy[:, 0] > 2.60e6) & (xy[:, 0] < 2.66e6) & (xy[:, 1] > 1.15e6) & (xy[:, 1] < 1.21e6)
    bbox = ((2.50e6, 2.80e6), (1.08e6, 1.29e6))
    # (B) planted term at rate ratios (legc ladder) inside the zone vs 5 % outside
    ladder = CC.RATIOS
    recovered = []
    for r_ in ladder:
        Pb = Pm.copy(); j = 0
        out_rate = 0.05
        Pb[:, j] = (rng.uniform(size=n) < np.where(zone, min(out_rate * r_, 0.95), out_rate)).astype(np.float32)
        Pc = {"gemma4": sparse.csr_matrix(Pb)}; cap = {"gemma4": np.ones(n, bool)}
        _, Zobs = zone_scores(Pc, cap, families, zone, weights)
        zs = xy[zone]
        null = np.empty((N_NULL, V))
        for s in range(N_NULL):
            m = zone_mask_shifted(xy, zs[rng.choice(len(zs), min(len(zs), 400), replace=False)], bbox, rng) & ~zone
            _, null[s] = zone_scores(Pc, cap, families, m, weights)
        q95 = np.quantile(null, 0.95, axis=0)
        recovered.append(bool(Zobs[j] > q95[j]))
    # gate at ratios >= 1.8 (one family in the battery corpus; the certified legc ladder reached 1.6 with four families'
    # consensus); the whole ladder is reported
    rep["B_planted_ladder"] = {"ratios": ladder, "recovered": recovered, "gate": "recovered at every ratio >= 1.8",
                               "pass": all(rec for r_, rec in zip(ladder, recovered) if r_ >= 1.8)}
    # (C) pseudo-zone: a torus-shifted copy of the zone with no planted term -> <= 5 % of terms above q95
    Pc = {"gemma4": sparse.csr_matrix(Pm)}; cap = {"gemma4": np.ones(n, bool)}
    zs = xy[zone]
    pseudo = zone_mask_shifted(xy, zs, bbox, rng) & ~zone
    _, Zp = zone_scores(Pc, cap, families, pseudo, weights)
    null = np.empty((N_NULL, V))
    for s in range(N_NULL):
        m = zone_mask_shifted(xy, xy[pseudo][rng.choice(int(pseudo.sum()), min(int(pseudo.sum()), 400), replace=False)], bbox, rng) & ~pseudo
        _, null[s] = zone_scores(Pc, cap, families, m, weights)
    frac = float((Zp > np.quantile(null, 0.95, axis=0)).mean())
    tol = 0.05 + 2.0 * np.sqrt(0.05 * 0.95 / V)          # binomial 2-sd tolerance on the expected 5 %
    rep["C_pseudo_zone"] = {"frac_above_q95": frac, "expected": 0.05, "tolerance": float(tol), "pass": frac <= tol}
    ok = rep["A_fw_identity"]["pass"] and rep["B_planted_ladder"]["pass"] and rep["C_pseudo_zone"]["pass"]
    rep["verdict"] = {"pass": bool(ok)}
    with open(os.path.join(OUT, "battery_report.json"), "w") as f:
        json.dump(rep, f, indent=1, default=float)
    log(f"battery A {rep['A_fw_identity']} B {recovered} C {frac:.3f} -> {'PASS' if ok else 'FAIL'}")
    if ok:
        with open(MARKER, "w") as f:
            json.dump({"code_sha1": _sha(), "at": rep["at"]}, f, indent=1)
        return 0
    if os.path.exists(MARKER):
        os.remove(MARKER)
    return 2


def marker_valid():
    return os.path.exists(MARKER) and json.load(open(MARKER)).get("code_sha1") == _sha()


# ----------------------------------------------------------------------------- run
def cmd_run(a):
    if not marker_valid():
        log("REFUSED: battery marker missing/stale"); return 2
    if not os.path.exists(CONCEPT_MARKER):
        log("REFUSED: caption-concept battery marker missing"); return 2
    import legc_caption_concept as CC
    import s38_environment_axes as S38
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time(); rng = np.random.default_rng(SEED)
    weights = json.load(open(CONCEPT_MARKER))["weights"]
    frames, xy, families, P, captioned, terms, n_fr = load_union()
    V = len(terms)
    A = pd.read_parquet(ZONES, columns=["site_id", "e", "n", "zone_z_joint_k48"])
    sites_xy = A[["e", "n"]].to_numpy(np.float64); site_zone = A.zone_z_joint_k48.to_numpy()
    bbox = ((float(sites_xy[:, 0].min()), float(sites_xy[:, 0].max())), (float(sites_xy[:, 1].min()), float(sites_xy[:, 1].max())))
    fz = zone_of(xy, sites_xy, site_zone)
    zones = sorted(int(z) for z in np.unique(site_zone))
    log(f"frames assigned to zones: {int((fz >= 0).sum()):,}/{len(fz):,}; {len(zones)} zones")
    cap_list, cap_status = S38._capture_list()
    is_cap = S38.capture_partition(terms, cap_list)
    # DINO.txt text view (fingerprinted matrix; subset of terms present)
    T_sem = None
    try:
        import s42_dinotxt_atom_pass as S42
        vt, T = S42.vocabulary(); vt_id = {t: i for i, t in enumerate(vt)}
        sem_idx = np.array([vt_id.get(t, -1) for t in terms])
        T_sem = (T, sem_idx)
        log(f"semantic view: {int((sem_idx >= 0).sum()):,}/{V:,} terms in the fingerprinted text matrix")
    except SystemExit as e:
        log(f"semantic view unavailable: {e}")
    term_rows, clus_rows, sheets = [], [], []
    # atom-route readings per zone (for convergence)
    atom_words = {}
    try:
        al = pd.read_parquet(os.path.join(B7, "regional_atoms", "atom_layer_class.parquet"))
        zs_atoms = al[(al.layer == "zone_k48") & (al.geo_class == "zone-specific")]
        mem = pd.read_parquet(os.path.join(B7, "regional_atoms", "membership.parquet"), columns=["atom", "layer", "class_label", "member", "log2_lift"])
        mem = mem[(mem.layer == "zone_k48") & mem.member & (mem.log2_lift >= 0.5) & mem.atom.isin(zs_atoms.atom)]
        s42t = pd.read_parquet(os.path.join(B7, "interrogation", "dinotxt_atom_pass", "atom_terms.parquet"))
        chA = pd.read_parquet(os.path.join(B7, "regional_atoms", "terms.parquet"), columns=["atom", "term", "z_consensus"])
        for z, g in mem.groupby("class_label"):
            ats = set(g.atom.astype(int))
            w = set(); wa = set()
            for t in s42t[s42t.atom.isin(ats)].term: w |= set(str(t).lower().replace("-", " ").split())
            for t in chA[chA.atom.isin(ats)].term: wa |= set(str(t).lower().replace("-", " ").split())
            atom_words[int(z)] = (ats, w - S38.STOP if hasattr(S38, "STOP") else w, wa)
    except Exception as e:
        log(f"atom-route readings unavailable: {str(e)[:120]}")
    for z in zones:
        in_mask = fz == z
        n_in = int(in_mask.sum())
        if n_in < 30:
            log(f"zone {z}: {n_in} captioned frames — profile skipped (< 30)"); continue
        Zf, Zc = zone_scores(P, captioned, families, in_mask, weights)
        # null: torus shifts of the zone's site set, self-masked
        zs_xy = sites_xy[site_zone == z]
        null = np.empty((a.n_null, V), np.float32)
        for s in range(a.n_null):
            m = zone_mask_shifted(xy, zs_xy, bbox, rng) & ~in_mask
            _, null[s] = zone_scores(P, captioned, families, m, weights)
        q95 = np.quantile(null, 0.95, axis=0); mu_n = null.mean(0); sd_n = np.maximum(null.std(0), 1e-9)
        p_emp = (1 + (null >= Zc[None, :]).sum(0)) / (a.n_null + 1)
        above = Zc > q95
        src_mix = frames.source[in_mask].astype(str).value_counts(normalize=True).round(3).to_dict()
        order = np.argsort(-Zc)[:a.top]
        for j in order:
            term_rows.append({"zone": z, "term": terms[j], "Z": float(Zc[j]), "null_q95": float(q95[j]), "null_z": float((Zc[j] - mu_n[j]) / sd_n[j]),
                              "p_emp": float(p_emp[j]), "above_null": bool(above[j]), "n_frames_term": int(n_fr[j]),
                              "n_families_support": int((Zf[j] >= 1.64).sum()), "capture": bool(is_cap[j]),
                              **{f"z_{f}": float(Zf[j, k]) for k, f in enumerate(families)}})
        # clusters: co-occurrence view over the zone's frames (any family presence)
        Pz = sum(P[f][in_mask] for f in families); Pz = (Pz > 0).astype(np.float32)
        X = Pz[:, order].T.tocsr()                                   # terms x frames
        inter = (X @ X.T).toarray(); cnt = np.asarray(X.sum(1)).ravel()
        union = cnt[:, None] + cnt[None, :] - inter
        S_co = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
        lab_co, k_co, sil_co = cluster_terms(S_co, rng)
        lab_sem, k_sem, sil_sem, ari = None, None, float("nan"), float("nan")
        if T_sem is not None:
            T, sem_idx = T_sem; si = sem_idx[order]; ok = si >= 0
            if ok.sum() >= 4:
                Ts = T[si[ok]]; S_sem = np.clip(Ts @ Ts.T, 0, 1)
                lab_s, k_sem, sil_sem = cluster_terms(S_sem, rng)
                from sklearn.metrics import adjusted_rand_score
                ari = float(adjusted_rand_score(lab_co[ok], lab_s))
                lab_sem = np.full(len(order), -1); lab_sem[ok] = lab_s
        zone_words = {}
        for c in np.unique(lab_co):
            idx = order[lab_co == c]; jj = np.flatnonzero(lab_co == c)
            words = [terms[j] for j in idx]
            coh = float(S_co[np.ix_(jj, jj)][np.triu_indices(len(jj), 1)].mean()) if len(jj) > 1 else float("nan")
            clus_rows.append({"zone": z, "cluster": int(c), "n_words": len(words), "lead": words[0],
                              "words": " · ".join(words), "cohesion_jaccard": coh,
                              "share_above_null": float(above[idx].mean()), "capture_share": float(is_cap[idx].mean()),
                              "mean_Z": float(Zc[idx].mean()), "k_co": int(k_co), "silhouette_co": sil_co,
                              "k_sem": k_sem, "silhouette_sem": sil_sem, "ari_co_vs_sem": ari})
            zone_words[int(c)] = words
        # convergence with the atom route
        conv = {}
        if z in atom_words:
            ats, w_dino, w_a = atom_words[z]
            zw = set(w for ws in zone_words.values() for t in ws for w in str(t).lower().replace("-", " ").split())
            conv = {"n_zone_specific_atoms": len(ats), "overlap_words_dinotxt": sorted(zw & w_dino)[:15], "overlap_words_chanA": sorted(zw & w_a)[:15]}
        sheets.append((z, n_in, src_mix, int(above.sum()), zone_words, {int(c): r for c, r in enumerate(clus_rows[-len(zone_words):])}, conv, k_co, sil_co, ari))
        log(f"zone {z}: {n_in:,} frames; {int(above.sum())} of {V} terms above null; {k_co} co-occurrence clusters (sil {sil_co:.2f}); semantic ARI {ari:.2f}")
    TT = pd.DataFrame(term_rows); CL = pd.DataFrame(clus_rows)
    # cross-zone sharing: for each cluster, zones where >= half its words are above null
    above_by_zone = {int(z): set(g.term[g.above_null]) for z, g in TT.groupby("zone")}
    shared = []
    for r in CL.itertuples():
        ws = r.words.split(" · ")
        shared.append(int(sum(1 for z2, s in above_by_zone.items() if sum(w in s for w in ws) >= max(1, len(ws) / 2))))
    CL["n_zones_shared"] = shared
    TT.to_parquet(os.path.join(OUT, "zone_terms.parquet"), index=False); CL.to_parquet(os.path.join(OUT, "zone_clusters.parquet"), index=False)
    # sheets
    lines = [f"# Zone concept profiles — clusters of words per joint zone ({time.strftime('%Y-%m-%d %H:%M')})",
             f"\nUnion caption set: {len(frames):,} frames, {V:,} terms (≥ {MIN_FRAMES_TERM} frames), families {families}; null = {a.n_null} torus shifts, self-masked; "
             f"capture list: {cap_status}. Nothing is gated: every zone's top-{a.top} terms are listed with their null level; a cluster is a set of words that co-occur on the zone's frames.\n"]
    for (z, n_in, src_mix, n_above, zone_words, _, conv, k_co, sil_co, ari) in sheets:
        clz = CL[CL.zone == z].sort_values("mean_Z", ascending=False)
        lines.append(f"\n## Zone {z} — {n_in:,} captioned frames · {n_above} terms above null · {k_co} clusters (silhouette {sil_co:.2f}; semantic-view ARI {ari:.2f}) · sources {src_mix}")
        for r in clz.itertuples():
            lines.append(f"- **{r.lead}** ({r.n_words} words, cohesion {r.cohesion_jaccard:.2f}, above-null {r.share_above_null:.0%}, capture {r.capture_share:.0%}, shared by {r.n_zones_shared} zones): {r.words}")
        if conv:
            lines.append(f"  - atom route ({conv['n_zone_specific_atoms']} zone-specific atoms): words shared with DINO.txt readings {conv['overlap_words_dinotxt']}; with channel A {conv['overlap_words_chanA']}")
    open(os.path.join(OUT, "zone_concepts.md"), "w").write("\n".join(lines) + "\n")
    meta = {"n_frames": int(len(frames)), "n_terms": V, "families": families, "weights": weights, "n_null": a.n_null, "top": a.top,
            "zones_profiled": len(sheets), "site_radius_m": SITE_RADIUS_M, "min_shift_m": MIN_SHIFT_M, "capture_list": cap_status,
            "o_audit": {"emitted_outside_inventory": int(len(set(TT.term) - set(terms)))}, "code_sha1": _sha(),
            "seconds": round(time.time() - t0, 1), "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with open(os.path.join(OUT, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1, default=float)
    log(f"DONE: {meta['zones_profiled']} zones; {len(CL)} clusters; {meta['seconds']}s -> {OUT}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["battery", "run"])
    ap.add_argument("--n-null", type=int, default=N_NULL)
    ap.add_argument("--top", type=int, default=TOP)
    a = ap.parse_args()
    return cmd_battery(a) if a.cmd == "battery" else cmd_run(a)


if __name__ == "__main__":
    raise SystemExit(main())
