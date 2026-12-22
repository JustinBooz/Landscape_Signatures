#!/usr/bin/env python
"""s38c_direction_naming — Amendment 3 of `v2/environment_axes_prereg.md` (2026-09-05): name the
axis DIRECTION in the shared DINO.txt image–text space, triangulate with the frame channels, and
place the measured terms as points in the axis frame. Ø prompts; terms verbatim.

Frames: FDt = 7B CLS × ViT-L DINO.txt global vector (derived by s38 `derive --frame FDt`; the ViT-L
loading lives in the 2048-d global text space) and FDp = 7B CLS × mean aligned region token over the
200,000 fit frames (derived HERE; the ViT-L loading lives in the 1024-d patch text space).
Channel C: cos(term, loading) for all 11,571 terms, z against a hub-corrected null (500 random unit
directions drawn in the image data covariance); pole = top-5 by ±z. Term coordinates on the K axes,
vocabulary legibility (max |z|), term clusters (k-means, silhouette-selected k, reported).
Triangulation with channel A (captions) and B (region tokens) by word overlap.
CLI:  battery | derive-fdp | direction --frame FDt|FDp | localize --frame FDp
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "interrogation"))
import s38_environment_axes as S38      # noqa: E402
import s38b_channel_b as S38B           # noqa: E402  (word_overlap, fit-frame layout)
import s37_region_terms as S37          # noqa: E402  (o_audit, OUT)
import s32_axis_discovery as S32        # noqa: E402  (certified instrument)

TEXT_FULL = os.path.join(S37.OUT, "text_full_matrix.npy")
TEXT_PATCH = os.path.join(S37.OUT, "text_patch_matrix.npy")
VOCAB = os.path.join(S37.OUT, "vocabulary.parquet")
N_NULL, Z_SIG, TOP = 500, 3.0, 20     # top-20 per pole (user 2026-09-08: more terms for masking + triangulation)
K_GRID = (8, 16, 32, 64)
BATTERY_DIR = os.path.join(HERE, "outputs_synthetic", "env_axes_direction")
MARKER = os.path.join(BATTERY_DIR, "DIRECTION_NAMING_CERTIFIED.marker")
SEED = 20260905
FDP_VIEW = "vitl_patchmean"


def log(m):
    print(f"[s38c] {m}", flush=True)


def _sha():
    return hashlib.sha1(open(__file__, "rb").read()).hexdigest()


# =============================================================================
# statistics
# =============================================================================
def unit(A, axis=0):
    A = np.asarray(A, np.float64)
    return A / np.maximum(np.linalg.norm(A, axis=axis, keepdims=True), 1e-12)


def hub_null(T, cov_sqrt, rng, n_null=N_NULL):
    """Per-term mean / sd of cos(term, random unit direction drawn in the data covariance)."""
    R = cov_sqrt @ rng.standard_normal((cov_sqrt.shape[1], n_null))
    R = unit(R, axis=0)
    C = T @ R                                     # (V, n_null)
    return C.mean(1), np.maximum(C.std(1), 1e-9)


def cov_sqrt_of(X, rank=None):
    """Σ^½ (d × r) from the data rows (float32 in, float64 eigen)."""
    mu = X.mean(0, dtype=np.float64)
    C = np.zeros((X.shape[1], X.shape[1]), np.float64)
    for s in range(0, len(X), 100000):
        B = X[s:s + 100000].astype(np.float64) - mu
        C += B.T @ B
    C /= max(len(X) - 1, 1)
    w, V = np.linalg.eigh(C)
    w = np.clip(w, 0, None)
    if rank:
        V, w = V[:, -rank:], w[-rank:]
    return V * np.sqrt(w)[None, :]


CORR_FLOOR = 0.3      # significance floor for channel C (the registered agreement-floor convention)


def direction_scores(T, A, cov_sqrt, rng, n_null=N_NULL):
    """Amendment 3b (2026-09-05 22:50): the covariance-weighted cosine — for a term vector t and an
    axis loading a, corr = tᵀΣa / sqrt(tᵀΣt · aᵀΣa) with Σ the CENTERED image data covariance.
    This equals the correlation, over the corpus, between the term's image similarity (x·t) and the
    axis score (x·a): directions where the data has no variance (off-manifold abstract terms) and
    the common mean direction (hubs) contribute nothing. Returns corr (V, K) and the per-term
    99th percentile of |corr| against n_null random directions in the data covariance (the null
    level). Legacy names kept: first return = the statistic, second = the null z proxy."""
    Tw = T @ cov_sqrt                                    # (V, r)
    Aw = np.asarray(A, np.float64).T @ cov_sqrt           # (K, r)
    corr = (Tw @ Aw.T) / np.outer(np.maximum(np.linalg.norm(Tw, axis=1), 1e-12),
                                  np.maximum(np.linalg.norm(Aw, axis=1), 1e-12))
    R = rng.standard_normal((cov_sqrt.shape[1], n_null))   # random directions in the data covariance
    Rw = R / np.maximum(np.linalg.norm(R, axis=0), 1e-12)   # (already Σ^½-shaped in whitened coords)
    null = np.abs(Tw @ Rw) / np.maximum(np.linalg.norm(Tw, axis=1), 1e-12)[:, None]
    z = corr / np.maximum(null.std(1), 1e-9)[:, None]      # z of corr against the random-direction null
    return corr, z


def pole_order(corr_k, z_k, sign, z_sig=Z_SIG):
    """Rank by the covariance-weighted correlation; significance = corr ≥ CORR_FLOOR and z ≥ 3."""
    sc = sign * corr_k
    return np.argsort(-sc)


def is_sig(corr_k, z_k, sign, z_sig=Z_SIG):
    return (sign * corr_k >= CORR_FLOOR) & (sign * z_k >= z_sig)


def term_clusters(Z, rng, grid=K_GRID):
    """k-means on the term coordinates (z over axes); k by silhouette on a 4,000-term subsample."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    sub = rng.choice(len(Z), size=min(4000, len(Z)), replace=False)
    best = None
    for k in grid:
        if k >= len(sub):
            continue
        lab = KMeans(k, n_init=4, random_state=0).fit_predict(Z[sub])
        s = silhouette_score(Z[sub], lab)
        if best is None or s > best[1]:
            best = (k, s)
    k = best[0]
    lab = KMeans(k, n_init=4, random_state=0).fit_predict(Z)
    return lab, k, float(best[1])


# =============================================================================
# battery
# =============================================================================
def run_battery(device):
    os.makedirs(BATTERY_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)
    d, V, n = 256, 400, 20000
    T = unit(rng.standard_normal((V, d)), axis=1)
    # image data: isotropic noise + planted VARIANCE along terms 7 and 11 (real axes carry variance)
    # + a constant MEAN offset along term 3 (the hub: aligned with every image, no variance)
    hub = T[3]
    s7 = rng.standard_normal((n, 1)); s11 = rng.standard_normal((n, 1))
    X = 0.3 * rng.standard_normal((n, d)) + 1.5 * s7 * T[7][None, :] + 1.0 * s11 * T[11][None, :] + 3.0 * hub[None, :]
    cov_sqrt = cov_sqrt_of(X.astype(np.float32))
    # (a) an axis built along planted term 7 (+ noise) names term 7 with |z| >= 3
    a = unit(T[7] + 0.15 * rng.standard_normal(d))
    cos, z = direction_scores(T, a[:, None], cov_sqrt, rng)
    top = int(pole_order(cos[:, 0], z[:, 0], 1.0)[0])
    gates = {"planted_term_top": top == 7, "planted_z_sig": bool(z[7, 0] >= Z_SIG and cos[7, 0] >= CORR_FLOOR)}
    # (b) the mean-aligned hub term 3 gets |corr| < floor on the planted axes and on random data directions
    R = unit(cov_sqrt @ rng.standard_normal((cov_sqrt.shape[1], 50)), axis=0)
    cr, zr = direction_scores(T, np.concatenate([a[:, None], R], 1), cov_sqrt, rng)
    gates["hub_not_credited"] = bool(np.abs(cr[3]).max() < CORR_FLOOR)
    # the correction was needed: the hub term's RAW cosine with the data mean direction is large
    mu = unit(X.mean(0))
    gates["hub_raw_cos_is_high"] = bool(abs(float(T[3] @ mu)) > 0.5)
    # (c) planted term sits at the extreme coordinate of its axis
    A2 = np.stack([a, unit(T[11] + 0.15 * rng.standard_normal(d))], 1)
    _, z2 = direction_scores(T, A2, cov_sqrt, rng)
    cos2 = T @ unit(A2, axis=0)
    gates["coordinate_extreme"] = int(pole_order(cos2[:, 0], z2[:, 0], 1.0)[0]) == 7 and int(pole_order(cos2[:, 1], z2[:, 1], 1.0)[0]) == 11
    # (d) patch-space: planted direction recovered from synthetic tokens; planted cells localized
    cells = np.array([18, 19, 26, 27]); n_fr = 1500
    tok = 0.3 * rng.standard_normal((n_fr * 64, d)).astype(np.float32)
    present = rng.random(n_fr) < 0.4
    for f in np.flatnonzero(present):
        tok[f * 64 + cells] += 3.0 * T[7].astype(np.float32)     # 4 of 64 cells carry the term
    mean_tok = tok.reshape(n_fr, 64, d).mean(1)
    proj = mean_tok @ a
    pole = proj >= np.quantile(proj, 0.9)
    cell_proj = (tok @ a).reshape(n_fr, 64)
    cell_proj -= cell_proj.mean(1, keepdims=True)
    dz = cell_proj[pole].mean(0) - cell_proj.mean(0)
    top4 = set(np.argsort(-dz)[:4].tolist())
    gates["patch_cells_localized"] = top4 == set(cells.tolist())
    cpd, zpd = direction_scores(T, unit(mean_tok[pole].mean(0))[:, None], cov_sqrt, rng)
    gates["patch_direction_names_term"] = int(pole_order(cpd[:, 0], zpd[:, 0], 1.0)[0]) == 7
    aud = S37.o_audit(__file__, ["forest"], {"forest"})
    gates["o_audit_static"] = bool(aud["static_ok"])
    rep = {"gates": gates, "z_planted": float(z[7, 0]), "z_hub_max_on_random": float(np.abs(zr[3]).max()),
           "verdict": "PASS" if all(gates.values()) else "FAIL", "sha": _sha(), "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    json.dump(rep, open(os.path.join(BATTERY_DIR, "battery_report.json"), "w"), indent=1)
    for k, v in gates.items():
        log(f"gate {k}: {'PASS' if v else 'FAIL'}")
    log(f"battery verdict: {rep['verdict']} (z planted {rep['z_planted']:.1f}, hub max |z| {rep['z_hub_max_on_random']:.2f})")
    if rep["verdict"] == "PASS":
        json.dump({"verdict": "PASS", "sha": _sha(), "at": rep["at"]}, open(MARKER, "w"))
        return 0
    if os.path.exists(MARKER):
        os.remove(MARKER)
    return 1


def marker_valid():
    return os.path.exists(MARKER) and json.load(open(MARKER)).get("sha") == _sha()


# =============================================================================
# FDp frame: 7B CLS × mean aligned region token on the fit sample
# =============================================================================
def _fit_frames_to_rows(iio):
    import pandas as pd
    fr = pd.read_parquet(S38B.FRAMES, columns=["uid", "stem", "image_type", "block5km"])
    man = iio.manifest_cols(("embedding_file", "sample_key", "image_type"), S38.ANCHOR)
    key_m = pd.Index(man.embedding_file.str.replace(r"\.pt$", "", regex=True) + "|" + man.sample_key + "|" + man.image_type)
    sk = fr.uid.str.split("::").str[0]
    ridx = key_m.get_indexer(pd.Index(fr.stem + "|" + sk + "|" + fr.image_type))
    return fr, ridx


def cmd_derive_fdp(a):
    from interrogation import io as iio
    if not marker_valid():
        log("REFUSED: direction-naming battery marker missing/stale"); return 2
    d = S38.frame_dir("FDp")
    rep_p = os.path.join(d, "discovery_report.json")
    if os.path.exists(rep_p):
        log("FDp already derived"); return 0
    fr, ridx = _fit_frames_to_rows(iio)
    ok = ridx >= 0
    fidx = np.flatnonzero(ok); rows7 = ridx[ok]
    log(f"fit frames mapped: {len(fidx):,}/{len(fr):,}")
    tokens = np.load(S38B.FIT8, mmap_mode="r")
    t0 = time.time()
    Xp = np.empty((len(fidx), S38B.D), np.float32)
    for s in range(0, len(fidx), 4096):
        fi = fidx[s:s + 4096]
        rows = (fi[:, None] * S38B.CELLS + np.arange(S38B.CELLS)[None, :]).ravel()
        Xp[s:s + len(fi)] = np.asarray(tokens[rows], np.float32).reshape(len(fi), S38B.CELLS, S38B.D).mean(1)
    Xp /= np.maximum(np.linalg.norm(Xp, axis=1, keepdims=True), 1e-6)
    log(f"mean aligned region tokens: {Xp.shape} ({time.time() - t0:.0f}s)")
    X7 = S38.load_view(S38.ANCHOR, rows7)
    blocks = fr.block5km.to_numpy()[fidx]
    if S38.S32_DEVICE != "cpu":
        if not json.load(open(S38.MARKER)).get("gpu_certified"):
            log("REFUSED: GPU null not certified"); return 2
        S38.use_gpu_null(True)
    K, axes, rep = S32.discover([X7, Xp], blocks, ranks=(64, 128, 256), n_perm=S38.N_PERM, cos_bar=S38.COS_BAR,
                                pair_floor=S38.PAIR_FLOOR, seed=S38.SEED_DISC, max_k=a.max_k, progress=True)
    rep.update({"frame": "FDp", "variants": [S38.ANCHOR, FDP_VIEW], "seed": S38.SEED_DISC, "max_k": a.max_k,
                "n_fit_frames": int(len(fidx)), "null_device": S38.S32_DEVICE, "sha": _sha(),
                "note": "fit-sample frame (200k, stratified source × 5 km); ViT-L view = mean of the 64 aligned region tokens"})
    np.save(os.path.join(d, f"axes_{S38.ANCHOR}.npy"), axes[0]); np.save(os.path.join(d, f"axes_{FDP_VIEW}.npy"), axes[1])
    np.save(os.path.join(d, "rows_7b.npy"), rows7); np.save(os.path.join(d, "fit_frame_idx.npy"), fidx)
    np.save(os.path.join(d, f"mu_{S38.ANCHOR}.npy"), X7.mean(0, dtype=np.float64)); np.save(os.path.join(d, f"mu_{FDP_VIEW}.npy"), Xp.mean(0, dtype=np.float64))
    np.save(os.path.join(d, "score_sd_7b.npy"), S38.scores_of(X7, axes[0]).std(0))
    json.dump(rep, open(rep_p, "w"), indent=1, default=float)
    log(f"FDp: K@0.8 = {K}, curve {rep['K_curve']}, ceiling {rep['ceiling_reached']}")
    return 0


# =============================================================================
# direction naming + term coordinates + triangulation
# =============================================================================
def cmd_direction(a):
    import pandas as pd
    if not marker_valid():
        log("REFUSED: direction-naming battery marker missing/stale"); return 2
    frame = a.frame
    d = S38.frame_dir(frame)
    rep = json.load(open(os.path.join(d, "discovery_report.json")))
    K = int(rep["K_curve"]["0.5"])
    view = rep["variants"][1]
    text_p = TEXT_FULL if frame == "FDt" else TEXT_PATCH
    if not os.path.exists(text_p):
        log(f"REFUSED: term matrix missing ({text_p})"); return 2
    voc = pd.read_parquet(VOCAB); terms = voc.term.to_numpy()
    vchk = S38B.check_vocab_alignment(text_p, terms)         # F17 guard: matrix row order == vocabulary
    T = unit(np.load(text_p).astype(np.float32), axis=1)
    A = np.load(os.path.join(d, f"axes_{view}.npy"))[:, :K]
    # data covariance of the ViT-L view (the image side of the shared space)
    rows = np.load(os.path.join(d, "rows_7b.npy"))
    if frame == "FDt":
        X = S38.load_view(view, S38.partners([S38.ANCHOR, view])[view][rows])
    else:
        fidx = np.load(os.path.join(d, "fit_frame_idx.npy"))
        tokens = np.load(S38B.FIT8, mmap_mode="r")
        X = np.empty((len(fidx), S38B.D), np.float32)
        for s in range(0, len(fidx), 4096):
            fi = fidx[s:s + 4096]
            rws = (fi[:, None] * S38B.CELLS + np.arange(S38B.CELLS)[None, :]).ravel()
            X[s:s + len(fi)] = np.asarray(tokens[rws], np.float32).reshape(len(fi), S38B.CELLS, S38B.D).mean(1)
        X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-6)
    t0 = time.time()
    cs = cov_sqrt_of(X, rank=min(512, X.shape[1])); del X
    log(f"data covariance Σ^½ ({time.time() - t0:.0f}s)")
    rng = np.random.default_rng(SEED)
    cos, z = direction_scores(T, A, cs, rng)
    cap_list, cap_status = S38._capture_list()
    is_cap = S38.capture_partition(terms, cap_list)
    chanA = json.load(open(os.path.join(d, "pole_terms.json")))["poles"] if os.path.exists(os.path.join(d, "pole_terms.json")) else {}
    chanB = pd.read_parquet(os.path.join(d, "channel_b", "channel_b.parquet")) if os.path.exists(os.path.join(d, "channel_b", "channel_b.parquet")) else None
    names, recs = {}, []
    for k in range(K):
        names[k] = {}
        for pole, sign in (("pos", 1.0), ("neg", -1.0)):
            order = pole_order(cos[:, k], z[:, k], sign)
            top = [int(i) for i in order[:TOP]]
            c_terms = [str(terms[i]) for i in top]
            a_terms = [x["term"] for x in chanA.get(str(k), {}).get(pole, {}).get("top", [])[:10]] if chanA else []
            b_terms = chanB[(chanB.axis == k) & (chanB.pole == pole)].top5_b.iloc[0].split(" · ") if chanB is not None and len(chanB[(chanB.axis == k) & (chanB.pole == pole)]) else []
            ac = S38B.word_overlap(a_terms, c_terms) if a_terms else None
            bc = S38B.word_overlap(b_terms, c_terms) if b_terms else None
            ab = S38B.word_overlap(a_terms, b_terms) if a_terms and b_terms else None
            wa = set(w for t in a_terms for w in str(t).lower().replace("-", " ").split()) - S38B.STOP
            wb = set(w for t in b_terms for w in str(t).lower().replace("-", " ").split()) - S38B.STOP
            wc = set(w for t in c_terms for w in str(t).lower().replace("-", " ").split()) - S38B.STOP
            tri = sorted(wa & wb & wc)
            names[k][pole] = {"top": [{"term": t, "z": round(float(sign * z[i, k]), 2), "corr": round(float(sign * cos[i, k]), 4),
                                       "sig": bool(is_sig(cos[:, k], z[:, k], sign)[i]),
                                       "class": "capture" if is_cap[i] else "environment"} for t, i in zip(c_terms, top)],
                              "n_sig": int(is_sig(cos[:, k], z[:, k], sign).sum()), "triangulated_words": tri}
            recs.append({"axis": k, "pole": pole, "top5_c": " · ".join(c_terms), "n_sig_c": int(is_sig(cos[:, k], z[:, k], sign).sum()),
                         "corr_top1": float(sign * cos[top[0], k]),
                         "top5_a": " · ".join(a_terms[:5]), "top5_b": " · ".join(b_terms[:5]),
                         "overlap_ac": ac, "overlap_bc": bc, "overlap_ab": ab, "triangulated": " · ".join(tri),
                         "n_triangulated": len(tri), "env_share_c": float(1.0 - is_cap[top].mean())})
    tab = pd.DataFrame(recs)
    tab.to_parquet(os.path.join(S38.out_root(), f"triangulation_{frame}.parquet"), index=False)
    # term coordinates + legibility + clusters
    Zt = cos.astype(np.float32)                       # coordinates = covariance-weighted correlation
    leg = np.abs(Zt).max(1)
    lab, kk, sil = term_clusters(Zt, rng)
    coords = pd.DataFrame({"term": terms, "term_id": np.arange(len(terms)), "legibility_max_abs_z": leg,
                           "legible": leg >= CORR_FLOOR, "best_axis": np.abs(Zt).argmax(1), "cluster": lab,
                           "is_capture_term": is_cap})
    for k in range(K):
        coords[f"c{k:02d}"] = Zt[:, k]
    coords.to_parquet(os.path.join(d, "term_coordinates.parquet"), index=False)
    cl = coords.groupby("cluster").apply(lambda g: " · ".join(g.sort_values("legibility_max_abs_z", ascending=False).term.head(8))).to_dict()
    emitted = [x["term"] for k in names for p in names[k].values() for x in p["top"]]
    aud = S37.o_audit(__file__, emitted, set(terms))
    json.dump({"frame": frame, "K": K, "view": view, "text_matrix": os.path.basename(text_p), "n_null": N_NULL, "z_sig": Z_SIG,
               "names": {str(k): v for k, v in names.items()}, "legible_terms": int((leg >= CORR_FLOOR).sum()), "n_terms": int(len(terms)),
               "statistic": "covariance-weighted correlation (Amendment 3b); corr floor 0.3 + z >= 3",
               "vocab_alignment": vchk,
               "clusters": {"k": kk, "silhouette": sil, "top_terms": {str(c): t for c, t in cl.items()}},
               "o_audit": aud, "sha": _sha(), "at": time.strftime("%Y-%m-%dT%H:%M:%S")},
              open(os.path.join(d, "direction_terms.json"), "w"), indent=1)
    lines = [f"# {frame} — channel C (direction naming) and triangulation", f"\n{K} axes; {int((leg >= CORR_FLOOR).sum()):,}/{len(terms):,} terms legible (|corr| ≥ {CORR_FLOOR} on some axis); term clusters k = {kk} (silhouette {sil:.3f}); statistic = corr over frames of term similarity vs axis score (closed form via Σ)",
             "\n| axis | pole | C: direction top-5 | n sig | A: captions | B: regions | A∩C | B∩C | A∩B | triangulated words |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in recs:
        lines.append(f"| {r['axis']} | {r['pole']} | {r['top5_c']} | {r['n_sig_c']} | {r['top5_a']} | {r['top5_b']} | "
                     f"{'' if r['overlap_ac'] is None else r['overlap_ac']} | {'' if r['overlap_bc'] is None else r['overlap_bc']} | "
                     f"{'' if r['overlap_ab'] is None else r['overlap_ab']} | {r['triangulated']} |")
    lines.append("\n## term clusters (top-8 by legibility)\n" + "\n".join(f"- {c}: {t}" for c, t in cl.items()))
    open(os.path.join(S38.out_root(), f"triangulation_{frame}.md"), "w").write("\n".join(lines) + "\n")
    n_tri = int((tab.n_triangulated >= 1).sum())
    log(f"DONE direction {frame}: {K} axes; legible terms {int((leg >= CORR_FLOOR).sum()):,}/{len(terms):,}; poles with ≥1 triangulated word "
        f"{n_tri}/{len(tab)}; clusters k={kk}; Ø audit {aud}")
    return 0


def cmd_localize(a):
    """FDp: per-cell projection of each frame's region tokens on the axis loading (within-frame
    relative), pole frames vs all, z against 50 block permutations. Direction-based, no terms."""
    import pandas as pd
    if not marker_valid():
        log("REFUSED: marker"); return 2
    d = S38.frame_dir("FDp")
    rep = json.load(open(os.path.join(d, "discovery_report.json"))); K = int(rep["K_curve"]["0.5"])
    A = unit(np.load(os.path.join(d, f"axes_{FDP_VIEW}.npy"))[:, :K], axis=0).astype(np.float32)
    fidx = np.load(os.path.join(d, "fit_frame_idx.npy"))
    fr = pd.read_parquet(S38B.FRAMES, columns=["block5km"]); blocks = fr.block5km.to_numpy()[fidx]
    tokens = np.load(S38B.FIT8, mmap_mode="r")
    P = np.empty((len(fidx), S38B.CELLS, K), np.float32)
    t0 = time.time()
    for s in range(0, len(fidx), 2048):
        fi = fidx[s:s + 2048]
        rws = (fi[:, None] * S38B.CELLS + np.arange(S38B.CELLS)[None, :]).ravel()
        Xt = np.asarray(tokens[rws], np.float32)
        Xt /= np.maximum(np.linalg.norm(Xt, axis=1, keepdims=True), 1e-6)
        P[s:s + len(fi)] = (Xt @ A).reshape(len(fi), S38B.CELLS, K)
    log(f"cell projections {P.shape} ({time.time() - t0:.0f}s)")
    P -= P.mean(1, keepdims=True)
    frame_score = np.load(os.path.join(d, "fit_frame_idx.npy")) * 0  # placeholder shape
    S_ = P.mean(1)                                     # frame-level projection (mean over cells)
    del frame_score
    order_of, by_size = S32._blocks_index(blocks)
    rng = np.random.default_rng(SEED)
    heat, recs = {}, []
    k_pole = max(S38.POLE_MIN, int(S38.POLE_Q * len(fidx)))
    for k in range(K):
        order = np.argsort(S_[:, k])
        for pole, idx in (("neg", order[:k_pole]), ("pos", order[-k_pole:])):
            pm = np.zeros(len(fidx), bool); pm[idx] = True
            dz = P[pm, :, k].mean(0) - P[:, :, k].mean(0)
            null = np.empty((50, S38B.CELLS))
            for p in range(50):
                pmp = pm[S32._block_perm(order_of, by_size, rng, len(blocks))]
                null[p] = P[pmp, :, k].mean(0) - P[:, :, k].mean(0)
            z = dz / np.maximum(null.std(0), 1e-9)
            heat[f"{k}_{pole}"] = z
            recs.append({"axis": k, "pole": pole, "cell_peak": int(np.argmax(z)), "cell_row_peak": int(np.argmax(z) // 8),
                         "cell_col_peak": int(np.argmax(z) % 8), "z_max": float(z.max()),
                         "row_profile": z.reshape(8, 8).mean(1).round(2).tolist()})
    np.savez(os.path.join(d, "cell_heat_direction.npz"), **heat)
    pd.DataFrame(recs).to_parquet(os.path.join(d, "localization_direction.parquet"), index=False)
    log(f"DONE localize FDp: {K} axes × 2 poles")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["battery", "derive-fdp", "direction", "localize"])
    ap.add_argument("--frame", choices=["FDt", "FDp"], default="FDt")
    ap.add_argument("--max-k", type=int, default=S38.MAX_K)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    return {"battery": lambda a: run_battery(a.device), "derive-fdp": cmd_derive_fdp,
            "direction": cmd_direction, "localize": cmd_localize}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
