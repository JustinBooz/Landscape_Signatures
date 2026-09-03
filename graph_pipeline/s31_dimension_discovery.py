#!/usr/bin/env python
"""s31_dimension_discovery — DISCOVER reference dimensionalities instead of
choosing them. Two levels, three criteria each; rules pre-stated here.

A. SITE level (the zones' appearance block, currently a hand-picked PCA-8):
   features = site mean embeddings (10.4k sites x d, on disk, all backbones).
   A1 noise-dim: perturb site means with the MEASURED per-site noise floors,
      12 replicates; k_noise = largest k whose replicate top-k score subspaces
      agree (mean canonical cos >= 0.9) pairwise.
   A2 spectral gap: eigenvalue ratio profile (reported; no gap expected).
   A3 cross-model dim: same sites, three backbones; k_general = largest k with
      mean pairwise cross-model canonical cos >= 2x its row-permutation null.

B. CORPUS level (reference for the CLUSTERING phase; canonical clustering
   stays RAW — this number is a measured diagnostic reference, never a
   promoted DR): 400k scenes aligned across backbones by image_uid.
   B1 reproducible dim: two disjoint 200k-scene halves; PCA per half;
      k_repro = largest k with cross-half canonical cos >= 0.9.
   B2 spectral profile (reported).
   B3 cross-model general dim as in A3, on aligned scene scores.

CPU-only (caption lanes own both GPUs). Outputs:
outputs_v2_7b/variety_field/native4096/dimension_discovery.json (+ curves pq).
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

B = os.path.dirname(os.path.abspath(__file__))
BK = [("7b", "outputs_v2_7b", "native4096"),
      ("aim", "outputs_v2_aim", "native4096"),
      ("vjepa2", "outputs_v2_vjepa2", "native1664")]
K_MAX_SITE = int(os.environ.get("S31_K_MAX_SITE", 64))
K_MAX_CORP = 256
N_SCENES = 400_000
SEED = 20260814
AGREE_BAR = 0.9


def log(m):
    print(f"[s31] {m}", flush=True)


def cancor(A, Bm):
    """Mean canonical correlation between column spaces of A and B (n x k)."""
    Qa, _ = np.linalg.qr(A - A.mean(0))
    Qb, _ = np.linalg.qr(Bm - Bm.mean(0))
    s = np.linalg.svd(Qa.T @ Qb, compute_uv=False)
    return float(np.mean(np.clip(s, 0, 1)))


def pca_scores(X, k):
    Xc = X - X.mean(0, keepdims=True)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    return (U[:, :k] * S[:k]), (S ** 2) / max(len(X) - 1, 1)


def largest_k(ks, vals, bar):
    out = 0
    for k, v in zip(ks, vals):
        if v >= bar:
            out = k
        else:
            break
    return out


def site_level():
    res = {"noise_dim": {}, "curves": []}
    rng = np.random.default_rng(SEED)
    means, noises = {}, {}
    for v, od, tag in BK:
        d = f"{B}/{od}/variety_field/{tag}"
        F = pd.read_parquet(f"{d}/variety_field_sites.parquet")[["site_id"]]
        AP = pd.read_parquet(f"{d}/variety_field_appearance.parquet")
        Mm = np.load(f"{d}/variety_field_site_means_fp16.npy").astype(np.float32)
        sid = pd.Series(np.arange(len(AP)), index=AP.site_id)
        rowix = sid.reindex(F.site_id).to_numpy()
        means[v] = Mm[rowix]
        nz = F.merge(AP, on="site_id", how="left").appearance_noise.to_numpy()
        noises[v] = np.where(np.isfinite(nz), nz, np.nanmedian(nz))
    ks = list(range(2, min(K_MAX_SITE, 64) + 1, 2)) + \
        list(range(72, K_MAX_SITE + 1, 8))
    for v, _, _ in BK:
        X = means[v]
        d_ = X.shape[1]
        base, spec = pca_scores(X, K_MAX_SITE)
        reps = []
        for r in range(12):
            eps = rng.standard_normal(X.shape).astype(np.float32)
            eps *= (noises[v] / np.sqrt(d_))[:, None]
            reps.append(pca_scores(X + eps, K_MAX_SITE)[0])
        vals = []
        for k in ks:
            agr = [cancor(reps[i][:, :k], reps[j][:, :k])
                   for i in range(6) for j in range(i + 1, 6)]
            vals.append(float(np.mean(agr)))
            res["curves"].append({"level": "site", "criterion": "noise",
                                  "backbone": v, "k": k, "value": vals[-1]})
        res["noise_dim"][v] = largest_k(ks, vals, AGREE_BAR)
        ratio = (spec[:-1] / np.maximum(spec[1:], 1e-12))[:K_MAX_SITE]
        res.setdefault("max_gap_at", {})[v] = int(np.argmax(ratio[1:]) + 2)
        # A4 site-resampling stability (added 2026-08-13, pre-stated as the
        # co-binding rule with noise_dim BEFORE its first readout): disjoint
        # site halves by lattice-column parity (avoids adjacent-site leakage);
        # k_split = largest k with cross-half canonical cos >= AGREE_BAR,
        # scored on the union sites projected into each half's basis.
        d_ = f"{B}/{[od for vv, od, _ in BK if vv == v][0]}/variety_field/" \
             f"{[t for vv, _, t in BK if vv == v][0]}"
        Fv = pd.read_parquet(f"{d_}/variety_field_sites.parquet")[["gx"]]
        half_a = (Fv.gx.to_numpy() % 2) == 0
        Xa, Xb = X[half_a], X[~half_a]
        ka = min(K_MAX_SITE, min(len(Xa), len(Xb)) - 1, X.shape[1])
        _, Sa, Va = np.linalg.svd(Xa - Xa.mean(0), full_matrices=False)
        _, Sb, Vb = np.linalg.svd(Xb - Xb.mean(0), full_matrices=False)
        sa = (X - X.mean(0)) @ Va[:ka].T
        sb = (X - X.mean(0)) @ Vb[:ka].T
        svals = []
        ks_a = [k for k in ks if k <= ka]
        for k in ks_a:
            c = cancor(sa[:, :k], sb[:, :k])
            svals.append(c)
            res["curves"].append({"level": "site", "criterion": "sitesplit",
                                  "backbone": v, "k": k, "value": c})
        res.setdefault("sitesplit_dim", {})[v] = largest_k(ks_a, svals, AGREE_BAR)
        log(f"site {v}: noise_dim={res['noise_dim'][v]} "
            f"sitesplit_dim={res['sitesplit_dim'][v]} "
            f"max spectral gap after k={res['max_gap_at'][v]}")
    # A3 cross-model on identical sites
    xm = []
    for k in ks:
        sc = {v: pca_scores(means[v], k)[0] for v, _, _ in BK}
        pairs = [cancor(sc[a][:, :k], sc[b][:, :k])
                 for a, b in (("7b", "aim"), ("7b", "vjepa2"), ("aim", "vjepa2"))]
        perm = rng.permutation(len(means["7b"]))
        null = cancor(sc["7b"][perm][:, :k], sc["aim"][:, :k])
        xm.append((k, float(np.mean(pairs)), null))
        res["curves"].append({"level": "site", "criterion": "crossmodel",
                              "backbone": "cross", "k": k,
                              "value": float(np.mean(pairs)), "null": null})
    res["general_dim_site"] = largest_k(
        [k for k, _, _ in xm], [p for _, p, _ in xm],
        max(2 * np.mean([n for _, _, n in xm]), 0.5))
    log(f"site cross-model general_dim={res['general_dim_site']}")
    return res


def corpus_level():
    res = {"curves": []}
    rng = np.random.default_rng(SEED + 1)
    import pyarrow.parquet as pq
    from s27_dimension_regions import build_scene_table
    man7 = pd.read_parquet(f"{B}/outputs_v2_7b/manifest.parquet",
                           columns=["lv95_easting", "lv95_northing", "image_uid"])
    rep, _, _ = build_scene_table(man7)
    pick = np.sort(rng.choice(len(rep), N_SCENES, replace=False))
    rows7 = rep[pick]
    uids = man7.image_uid.astype(str).to_numpy()[rows7]
    del man7
    rowmaps = {"7b": rows7}
    for v, od, tag in BK[1:]:
        mu = pd.read_parquet(f"{B}/{od}/manifest.parquet", columns=["image_uid"])
        s = pd.Series(np.arange(len(mu)), index=mu.image_uid.astype(str))
        r = s.reindex(uids)
        rowmaps[v] = r.to_numpy()
        log(f"corpus {v}: uid match {np.isfinite(rowmaps[v]).mean()*100:.2f}%")
        del mu
    ok = np.ones(len(uids), bool)
    for v in ("aim", "vjepa2"):
        ok &= np.isfinite(rowmaps[v])
    log(f"corpus aligned scenes: {ok.sum():,}")
    ks = [2, 4, 8, 12, 16, 20, 24, 32, 48, 64, 96, 128, 192, 256]
    scores, spectra = {}, {}
    for v, od, tag in BK:
        shp = json.load(open(f"{B}/{od}/embeddings_normed_shape.json"))["shape"]
        emb = np.memmap(f"{B}/{od}/embeddings_normed.mmap", dtype=np.float16,
                        mode="r", shape=tuple(shp))
        rows = rowmaps[v][ok].astype(np.int64)
        order = np.argsort(rows)
        X = np.asarray(emb[rows[order]], dtype=np.float32)
        X = X[np.argsort(order)]
        log(f"corpus {v}: gathered {X.shape}")
        h1, h2 = X[0::2], X[1::2]
        from sklearn.decomposition import PCA
        p1 = PCA(n_components=K_MAX_CORP, svd_solver="randomized",
                 random_state=0).fit(h1)
        p2 = PCA(n_components=K_MAX_CORP, svd_solver="randomized",
                 random_state=0).fit(h2)
        pf = PCA(n_components=K_MAX_CORP, svd_solver="randomized",
                 random_state=0).fit(X)
        spectra[v] = pf.explained_variance_.tolist()
        s1 = h2 @ p1.components_.T          # score half-2 in half-1's basis
        s2 = h2 @ p2.components_.T
        vals = []
        for k in ks:
            c = cancor(s1[:50000, :k], s2[:50000, :k])
            vals.append(c)
            res["curves"].append({"level": "corpus", "criterion": "splithalf",
                                  "backbone": v, "k": k, "value": c})
        res.setdefault("repro_dim", {})[v] = largest_k(ks, vals, AGREE_BAR)
        scores[v] = (X @ pf.components_.T)[:100000]
        log(f"corpus {v}: repro_dim={res['repro_dim'][v]}")
        del X, h1, h2
    xm = []
    for k in ks:
        pairs = [cancor(scores[a][:, :k], scores[b][:, :k])
                 for a, b in (("7b", "aim"), ("7b", "vjepa2"), ("aim", "vjepa2"))]
        perm = rng.permutation(len(scores["7b"]))
        null = cancor(scores["7b"][perm][:, :k], scores["aim"][:, :k])
        xm.append((k, float(np.mean(pairs)), null))
        res["curves"].append({"level": "corpus", "criterion": "crossmodel",
                              "backbone": "cross", "k": k,
                              "value": float(np.mean(pairs)), "null": null})
    res["spectra"] = spectra
    return res


def main():
    out = {"rules": {"agree_bar": AGREE_BAR,
                     "general": "largest k with cross-model cancor >= 2x perm null"},
           "site": site_level()}
    if not os.environ.get("S31_SITE_ONLY"):
        out["corpus"] = corpus_level()
    else:
        out["corpus"] = {"curves": [], "skipped": True}
    d = f"{B}/outputs_v2_7b/variety_field/native4096"
    # VERSIONED outputs (2026-08-13: a site-only rerun clobbered the corpus
    # results — never overwrite a produced artifact)
    suffix = os.environ.get("S31_OUT_SUFFIX", "")
    curves = out["site"].pop("curves") + out["corpus"].pop("curves")
    pd.DataFrame(curves).to_parquet(
        f"{d}/dimension_discovery_curves{suffix}.parquet", index=False)
    with open(f"{d}/dimension_discovery{suffix}.json", "w") as f:
        json.dump(out, f, indent=2)
    log("RESULT " + json.dumps({k: v for k, v in out["site"].items()
                                if k != "curves"}))
    if "repro_dim" in out["corpus"]:
        log("RESULT corpus repro_dim " + json.dumps(out["corpus"]["repro_dim"]))
    log("wrote dimension_discovery.json")


if __name__ == "__main__":
    main()
