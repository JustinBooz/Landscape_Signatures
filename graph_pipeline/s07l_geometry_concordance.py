"""
Step 07l: Cross-Representation GEOMETRY Concordance  (standalone)
==================================================================
THE QUESTION. The backbones' Leiden PARTITIONS differ — but partitions of a
continuum are arbitrary cuts, so partition disagreement alone cannot establish
that structure is "model-specific". This step asks the deeper question: do two
representations agree on the SHAPE of the visual manifold (second-order /
local-neighborhood / subspace geometry), independent of any clustering?

Four-quadrant verdict logic
    geometry HIGH (≈ ceilings, ≫ null) + partition AMI LOW   ⇒ shared continuum;
        the partitions are arbitrary cuts of the SAME manifold — "model-specific
        clusters" is NOT supported, and the continuum finding is model-general.
    geometry HIGH + partition HIGH                            ⇒ same manifold,
        same cuts — robust discrete structure.
    geometry LOW  + partition LOW                             ⇒ genuinely
        model-specific representations (the strong "model-specific" claim).
    geometry LOW  + partition HIGH                            ⇒ suspicious
        (cuts agree but shapes don't) — investigate nuisance alignment.

MEASUREMENTS (all chance-aware: row-permutation null per index; within-model
DR ceilings via self-pairs, e.g. native4096↔pca512 of the SAME backbone):
  * debiased + biased linear CKA  (feature-space algebra — never an N×N Gram)
  * RBF CKA on a small subsample  (nonlinear second-order agreement)
  * SVCCA mean canonical correlations (top PCA-r whitened views)  [the "CCA"]
  * Procrustes disparity m² on the PCA-r score matrices            [the "Procrustes"]
  * pairwise cosine-distance concordance (Spearman/Pearson over sampled pairs,
    + per-decile monotonicity curve — "manifold shape" in the metric sense)
  * FULL-DATA kNN-overlap (Jaccard@k / recall@k) between the two backbones'
    s04 neighbor lists, translated through the verified cross-variant row map —
    the most direct "same local manifold" test; per-point scores are saved so
    agreement can be MAPPED geographically. Twin rows (near-duplicate frames:
    first non-self neighbor at Euclidean d <= 0.05 in either space — the s07j
    convention; FIXED 2026-07-16, the previous read treated s04's cosine inner
    products as distances and flagged nothing) are reported separately
    (twins inflate agreement).
  * corrected cross-backbone partition AMI/ARI (confident rows only) + the
    LEGACY (scrambled positional-image_id) AMI for the before/after delta, and
    the within-backbone seed-grid AMI as the partition ceiling.

ALIGNMENT. Cross-variant pairs REQUIRE the verified row map
(scripts/one_off/build_cross_variant_rowmap.py): positional image_ids are
scrambled across variants (7b unified shards blocked-48 vs vith interleaved —
discovered 2026-06-05). Only ``confident`` rows are compared. Self-pairs
(same variant, two tags) align by identity and serve as ceilings.

NOT wired into run_pipeline.STEPS — run explicitly, e.g.:
    LANDSCAPE_VARIANT=7b conda run -n baukultur_vpr python s07l_geometry_concordance.py \
        --variant-a 7b --tag-a native4096 --variant-b vith16plus --tag-b native1280
    # within-model ceiling:
    python s07l_geometry_concordance.py --variant-a 7b --tag-a native4096 \
        --variant-b 7b --tag-b pca512

Outputs (in variant-a's output dir):
    geometry_concordance_{A}_vs_{B}.json / .md
    geometry_concordance_{A}_vs_{B}_knn_jaccard.npy   (per-aligned-row float16)
    geometry_concordance_{A}_vs_{B}_deciles.csv
CPU-only by design (runs safely next to GPU lanes).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402

DEFAULT_ALIGNMENT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "outputs", "cross_variant_alignment.parquet")

# One-directional control backbones (D17 / PREREG_AMENDMENTS #4): geometry/partition
# agreement WITH these may falsify but may not positively confirm generality.
ONE_DIRECTIONAL_VARIANTS = ("aim_v2",)


def _generation_guards(args):
    """Refuse cross-generation mistakes LOUDLY (WSF_READINESS s07l major):
    the CLI defaults are the v1 pair, so under a *_v2 campaign a bare invocation
    would silently score v1 artifacts; and the v1 rowmap (hub=vith16plus) is
    FORBIDDEN on v2 rows — v2 pairs need the v2 image_uid rowmap."""
    a, b = args.variant_a, args.variant_b
    a_v2, b_v2 = a.endswith("_v2"), b.endswith("_v2")
    if a_v2 != b_v2:
        raise SystemExit(
            f"[s07l] cross-GENERATION pair {a} vs {b} refused — v1 and v2 corpora "
            f"have different row spaces; never mix them in one analysis.")
    if config.VARIANT.endswith("_v2") and not (a_v2 and b_v2):
        raise SystemExit(
            f"[s07l] active variant {config.VARIANT} is v2 but the pair is "
            f"{a} vs {b} (the v1 CLI defaults?) — every v2 invocation must pass "
            f"--variant-a/--variant-b/--tag-a/--tag-b/--alignment explicitly.")
    if a_v2 and a != b:
        if os.path.realpath(args.alignment) == os.path.realpath(DEFAULT_ALIGNMENT):
            raise SystemExit(
                f"[s07l] the v1 rowmap ({DEFAULT_ALIGNMENT}) is FORBIDDEN on v2 "
                f"rows. Pass --alignment <outputs_v2_7b/cross_variant_alignment"
                f".parquet> (build_cross_variant_rowmap_v2.py).")


# ---------------------------------------------------------------------------
# alignment / data loading
# ---------------------------------------------------------------------------
def _variant_dir(variant):
    d = config.all_variant_output_dirs().get(variant)
    if d is None and variant in config._VARIANT_CONFIG:
        # declared but not a cross-backbone peer (the isolated-signal arms, 2026-09-24): resolve by its own out_subdir
        cand = os.path.join(config.BASE_DIR, config._VARIANT_CONFIG[variant]["out_subdir"])
        d = cand if os.path.isdir(cand) else None
    if d is None:
        raise SystemExit(f"variant {variant!r} has no output dir on disk")
    return d


def _manifest_iids(variant):
    return pd.read_parquet(os.path.join(_variant_dir(variant), "manifest.parquet"),
                           columns=["image_id"])["image_id"].to_numpy()


def _id_column(variant):
    # the hub IS vith16plus; every other variant has its own column in the map
    return "image_id_vith16plus" if variant == "vith16plus" else f"image_id_{variant}"


def aligned_row_indices(variant_a, variant_b, alignment_path):
    """(idx_a, idx_b) positional row indices of confidently-aligned images.

    Self-pair (variant_a == variant_b): identity over all rows — used for the
    within-model DR ceilings; needs no map."""
    iids_a = _manifest_iids(variant_a)
    if variant_a == variant_b:
        n = len(iids_a)
        return np.arange(n, dtype=np.int64), np.arange(n, dtype=np.int64), len(iids_a)
    if not os.path.exists(alignment_path):
        raise SystemExit(
            f"cross-variant pair needs the row map; missing: {alignment_path}\n"
            f"run scripts/one_off/build_cross_variant_rowmap.py first")
    amap = pd.read_parquet(alignment_path)
    ca, cb = _id_column(variant_a), _id_column(variant_b)
    for c in (ca, cb):
        if c not in amap.columns:
            raise SystemExit(f"alignment map lacks column {c} — extend the map first")
    sub = amap.loc[amap["confident"] & amap[ca].notna() & amap[cb].notna(), [ca, cb]]
    iids_b = _manifest_iids(variant_b)
    pos_a = pd.Series(np.arange(len(iids_a), dtype=np.int64), index=iids_a)
    pos_b = pd.Series(np.arange(len(iids_b), dtype=np.int64), index=iids_b)
    ia = pos_a.reindex(sub[ca].to_numpy()).to_numpy()
    ib = pos_b.reindex(sub[cb].to_numpy()).to_numpy()
    ok = ~(pd.isna(ia) | pd.isna(ib))
    ia = ia[ok].astype(np.int64)
    ib = ib[ok].astype(np.int64)
    print(f"[s07l] aligned rows: {len(ia):,} confident "
          f"(of {len(amap):,} hub rows; manifests {len(iids_a):,}/{len(iids_b):,})")
    return ia, ib, len(iids_a)


def _load_rows(variant, tag, rows):
    """Gather rows (float32, re-unit-normed) from a tag's memmap. Paths are built
    manually (config's path helpers are bound to the ACTIVE variant only)."""
    d = _variant_dir(variant)
    if tag.startswith("pca"):
        mpath = os.path.join(d, f"pca_{int(tag[3:])}.mmap")
        spath = os.path.join(d, f"pca_{int(tag[3:])}_shape.json")
    elif tag.startswith("native"):
        mpath = os.path.join(d, "embeddings_normed.mmap")
        spath = os.path.join(d, "embeddings_normed_shape.json")
    else:
        mpath = os.path.join(d, f"reduced_{tag}.mmap")
        spath = os.path.join(d, f"reduced_{tag}_shape.json")
    with open(spath) as f:
        meta = json.load(f)
    mm = np.memmap(mpath, dtype=meta.get("dtype", "float32"), mode="r",
                   shape=tuple(meta["shape"]))
    order = np.argsort(rows)                      # sequential-ish IO
    out = np.empty((len(rows), mm.shape[1]), dtype=np.float32)
    out[order] = mm[rows[order]].astype(np.float32)
    # re-normalize defensively (pca tiers are projections of unit vectors, not unit)
    nrm = np.linalg.norm(out, axis=1, keepdims=True)
    nrm[nrm == 0] = 1.0
    return out / nrm


def _knn_paths(variant, tag, k):
    d = _variant_dir(variant)
    return (os.path.join(d, f"neighbors_k{k}_{tag}.npy"),
            os.path.join(d, f"distances_k{k}_{tag}.npy"))


# ---------------------------------------------------------------------------
# second-order metrics (no N×N ever)
# ---------------------------------------------------------------------------
def linear_cka_biased(X, Y):
    Xc = X - X.mean(0, keepdims=True)
    Yc = Y - Y.mean(0, keepdims=True)
    num = np.linalg.norm(Xc.T @ Yc) ** 2
    den = np.linalg.norm(Xc.T @ Xc) * np.linalg.norm(Yc.T @ Yc)
    return float(num / den)


def _hsic1_linear_terms(X, Y):
    """Unbiased HSIC_1 (Song et al. 2012) for LINEAR kernels via feature algebra."""
    n = X.shape[0]
    kxx = np.einsum("ij,ij->i", X, X)             # diag(K)
    kyy = np.einsum("ij,ij->i", Y, Y)             # diag(L)
    trKL = np.linalg.norm(X.T @ Y) ** 2 - float(kxx @ kyy)        # tr(K̃ L̃)
    sx = X.sum(0)
    sy = Y.sum(0)
    oKo = float(sx @ sx) - float(kxx.sum())       # 1ᵀK̃1
    oLo = float(sy @ sy) - float(kyy.sum())
    K1 = X @ sx - kxx                             # K̃ 1
    L1 = Y @ sy - kyy
    oKLo = float(K1 @ L1)                         # 1ᵀ K̃ L̃ 1
    return (trKL + oKo * oLo / ((n - 1) * (n - 2)) - 2.0 * oKLo / (n - 2)) / (n * (n - 3))


def linear_cka_debiased(X, Y):
    hxy = _hsic1_linear_terms(X, Y)
    hxx = _hsic1_linear_terms(X, X)
    hyy = _hsic1_linear_terms(Y, Y)
    return float(hxy / np.sqrt(max(hxx, 1e-30) * max(hyy, 1e-30)))


def rbf_cka(X, Y, max_n=10_000, seed=0):
    """Biased RBF CKA on a small subsample (median-heuristic bandwidths)."""
    rng = np.random.default_rng(seed)
    if X.shape[0] > max_n:
        idx = rng.choice(X.shape[0], max_n, replace=False)
        X, Y = X[idx], Y[idx]
    n = X.shape[0]

    def gram(Z):
        sq = np.einsum("ij,ij->i", Z, Z)
        D2 = sq[:, None] + sq[None, :] - 2.0 * (Z @ Z.T)
        np.maximum(D2, 0.0, out=D2)
        med = np.median(D2[np.triu_indices(n, 1)])
        K = np.exp(-D2 / (2.0 * max(med, 1e-12)))
        K -= K.mean(0, keepdims=True)
        K -= K.mean(1, keepdims=True)
        return K

    Kx, Ky = gram(X), gram(Y)
    return float((Kx * Ky).sum() /
                 (np.linalg.norm(Kx) * np.linalg.norm(Ky)))


def _pca_scores(X, r):
    Xc = X - X.mean(0, keepdims=True)
    C = (Xc.T @ Xc).astype(np.float64) / max(len(Xc) - 1, 1)
    w, V = np.linalg.eigh(C)
    order = np.argsort(w)[::-1][:r]
    w = np.maximum(w[order], 1e-12)
    return Xc @ V[:, order].astype(np.float32), w


def svcca(X, Y, r=256):
    """Mean canonical correlations between PCA-r whitened views (closed form)."""
    r = min(r, X.shape[1], Y.shape[1])
    Za, wa = _pca_scores(X, r)
    Zb, wb = _pca_scores(Y, r)
    Za = Za / np.sqrt(wa, dtype=np.float64).astype(np.float32)
    Zb = Zb / np.sqrt(wb, dtype=np.float64).astype(np.float32)
    n = len(Za)
    M = (Za.T @ Zb) / (n - 1)
    s = np.linalg.svd(M.astype(np.float64), compute_uv=False)
    s = np.clip(s, 0, 1)
    return {f"svcca_mean_top{t}": float(s[:t].mean())
            for t in (32, 128, r) if t <= len(s)} | {"svcca_curve_first16": s[:16].round(4).tolist()}


def procrustes_m2(X, Y, r=256):
    """Procrustes disparity m² (scipy.spatial.procrustes convention) between the
    PCA-r score matrices: 0 = identical shape after rotation+scaling, 1 = none."""
    from scipy.spatial import procrustes
    r = min(r, X.shape[1], Y.shape[1])
    Za, _ = _pca_scores(X, r)
    Zb, _ = _pca_scores(Y, r)
    _, _, m2 = procrustes(Za.astype(np.float64), Zb.astype(np.float64))
    return float(m2)


def pair_distance_concordance(X, Y, n_pairs=20_000_000, seed=0):
    """Spearman/Pearson between cosine distances of the SAME sampled pairs, plus a
    per-decile monotonicity table (mean d_B per decile of d_A)."""
    from scipy import stats
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    i = rng.integers(0, n, n_pairs, dtype=np.int64)
    j = rng.integers(0, n, n_pairs, dtype=np.int64)
    keep = i != j
    i, j = i[keep], j[keep]
    da = np.empty(len(i), dtype=np.float32)
    db = np.empty(len(i), dtype=np.float32)
    # chunk SMALL: X[i[s:e]] materializes a (cs, d) float32 copy — at d=4096 a
    # 4M-pair chunk is 65GB x2 and OOM-kills the process (the rc=137 failures of
    # 2026-06-05/06). 250k -> ~4GB transient x2.
    cs = 250_000
    for s in range(0, len(i), cs):
        e = min(s + cs, len(i))
        da[s:e] = 1.0 - np.einsum("ij,ij->i", X[i[s:e]], X[j[s:e]])
        db[s:e] = 1.0 - np.einsum("ij,ij->i", Y[i[s:e]], Y[j[s:e]])
    pear = float(np.corrcoef(da, db)[0, 1])
    sp = float(stats.spearmanr(da[::4], db[::4]).statistic)   # rank corr on 5M is plenty
    qs = np.quantile(da, np.linspace(0, 1, 11))
    dec = []
    for d in range(10):
        m = (da >= qs[d]) & (da <= qs[d + 1] if d == 9 else da < qs[d + 1])
        dec.append({"decile": d + 1, "dA_lo": float(qs[d]), "dA_hi": float(qs[d + 1]),
                    "mean_dB": float(db[m].mean()), "n": int(m.sum())})
    return pear, sp, dec


# ---------------------------------------------------------------------------
# full-data kNN overlap (numba)
# ---------------------------------------------------------------------------
def _build_translation(ia_full, ib_full, n_a):
    """Dense variant-a-row -> variant-b-row map (-1 = no confident partner). Built
    from the FULL confident alignment, independent of which rows we later query, so
    neighbor translation is dense even when only a subsample is scored."""
    t = np.full(n_a, -1, dtype=np.int64)
    t[ia_full] = ib_full
    return t


def knn_overlap(variant_a, tag_a, variant_b, tag_b, ia, ib, t_a2b, k=100):
    """Per-queried-row Jaccard@k and recall@k between the two kNN structures.

    nbrs_a holds variant-a row ids; they are translated into variant-b row space
    through the dense map ``t_a2b`` and intersected with nbrs_b[ib]. Self columns
    are dropped. Untranslatable neighbors count against Jaccard's union (they are
    real neighbors the other space cannot confirm) but are excluded from recall's
    denominator (recall = of the CHECKABLE neighbors, how many are shared). ``ia``
    / ``ib`` are the (sub)set of rows to SCORE; ``t_a2b`` is the full dense map."""
    from numba import njit, prange

    pa, _ = _knn_paths(variant_a, tag_a, k)
    pb, _ = _knn_paths(variant_b, tag_b, k)
    nbrs_a = np.load(pa, mmap_mode="r")
    nbrs_b = np.load(pb, mmap_mode="r")

    @njit(parallel=True, cache=True)
    def _run(nbrs_a, nbrs_b, ia, ib, t_a2b, jac, rec):
        for q in prange(len(ia)):
            ra = ia[q]
            rb = ib[q]
            a = nbrs_a[ra]
            b = nbrs_b[rb]
            ta = np.empty(len(a), dtype=np.int64)
            na = 0
            n_unt = 0
            for x in a:
                if x == ra:                     # drop self
                    continue
                v = t_a2b[x]
                if v >= 0:
                    ta[na] = v
                    na += 1
                else:
                    n_unt += 1
            tb = np.empty(len(b), dtype=np.int64)
            nb = 0
            for x in b:
                if x == rb:
                    continue
                tb[nb] = x
                nb += 1
            sa = np.sort(ta[:na])
            sb = np.sort(tb[:nb])
            inter = 0
            p1 = 0
            p2 = 0
            while p1 < na and p2 < nb:
                if sa[p1] == sb[p2]:
                    inter += 1
                    p1 += 1
                    p2 += 1
                elif sa[p1] < sb[p2]:
                    p1 += 1
                else:
                    p2 += 1
            union = na + n_unt + nb - inter
            jac[q] = inter / union if union > 0 else np.float32(np.nan)
            rec[q] = inter / na if na > 0 else np.float32(np.nan)

    jac = np.empty(len(ia), dtype=np.float32)
    rec = np.empty(len(ia), dtype=np.float32)
    _run(np.asarray(nbrs_a), np.asarray(nbrs_b), ia, ib, t_a2b, jac, rec)
    return jac, rec


# Twin convention (matches s07j): a "twin" is a first non-self neighbor within
# Euclidean distance 0.05 on the unit sphere (self + near-duplicates sit below
# the empty (0.01, 0.5) gap in the 1st-NN distance distribution).
TWIN_TOL = 0.05
# Self-column detection on the SIMILARITY scale: cos >= 0.999 <=> d <= ~0.045.
SELF_SIM_MIN = 0.999


def twin_mask(variant, tag, rows, k=100, twin_tol=TWIN_TOL):
    """True where the row has an exact/near-duplicate neighbor — the s07j twin
    convention (first non-self neighbor at Euclidean d <= 0.05).

    CORRECTED 2026-07-16 (WSF_READINESS rigor major — live v1 bug): the s04
    "distances" arrays store COSINE INNER PRODUCTS (FAISS IP on L2-normed rows,
    descending, col 0 = self at S~1.0), NOT distances. The previous code probed
    the self column with ``S == 0`` and tested twins with ``S <= 0`` — both
    impossible on the similarity scale — so twin_fraction read 0.0 in BOTH
    existing v1 reports and every published "twin-free" kNN-Jaccard mean is an
    UNMASKED raw mean. Re-run the v1 pairs before quoting twin-free numbers.
    Now: self = S >= 0.999 (col-0 probe); twin = next column at
    d = sqrt(max(0, 2-2S)) <= twin_tol."""
    _, pd_ = _knn_paths(variant, tag, k)
    dist = np.load(pd_, mmap_mode="r")
    probe = np.asarray(dist[:1000, 0], dtype=np.float64)
    col0_is_self = float((probe >= SELF_SIM_MIN).mean()) > 0.99
    if not col0_is_self and float((probe <= 0).mean()) > 0.99:
        raise RuntimeError(
            f"[s07l] twin_mask: column 0 of {pd_} reads ~0 — this file appears to "
            f"store DISTANCES, not the s04 cosine inner products this convention "
            f"expects. Refusing to guess the scale.")
    col = 1 if col0_is_self else 0
    out = np.empty(len(rows), dtype=bool)
    cs = 2_000_000
    for s in range(0, len(rows), cs):
        e = min(s + cs, len(rows))
        S = np.asarray(dist[rows[s:e], col], dtype=np.float64)
        d = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * S))
        out[s:e] = d <= twin_tol
    return out


def _twin_mask_selftest():
    """Known-answer check of the corrected twin_mask (runnable, cheap, CPU):
    synthetic s04-convention similarity files with planted twins; asserts the
    planted rows (and only they) are flagged, and that the old ``<= 0`` reading
    would have flagged nothing (the v1 bug)."""
    import tempfile
    rng = np.random.default_rng(0)
    n, k = 500, 10
    twin_rows = np.sort(rng.choice(n, 60, replace=False))
    sims = rng.uniform(0.3, 0.85, size=(n, k)).astype(np.float32)
    sims.sort(axis=1)
    sims = sims[:, ::-1]                       # descending per row (s04 convention)
    sims[:, 0] = 1.0                           # col 0 = self
    # planted twins: first non-self neighbor at d ~ 0.02 (S ~ 0.9998)
    sims[twin_rows, 1] = 1.0 - (0.02 ** 2) / 2.0
    # ensure non-twin rows' first non-self neighbor is clearly beyond tol
    non_twin = np.setdiff1d(np.arange(n), twin_rows)
    sims[non_twin, 1] = np.minimum(sims[non_twin, 1], 0.9)
    global _knn_paths
    orig_knn_paths = _knn_paths
    with tempfile.TemporaryDirectory(prefix="s07l_twin_selftest_") as td:
        np.save(os.path.join(td, f"distances_k{k}_nativeTEST.npy"), sims)
        np.save(os.path.join(td, f"neighbors_k{k}_nativeTEST.npy"),
                rng.integers(0, n, size=(n, k)))
        _knn_paths = lambda v, t, kk: (  # noqa: E731 — scoped swap, restored below
            os.path.join(td, f"neighbors_k{k}_nativeTEST.npy"),
            os.path.join(td, f"distances_k{k}_nativeTEST.npy"))
        try:
            tw = twin_mask("selftest", "nativeTEST", np.arange(n), k=k)
        finally:
            _knn_paths = orig_knn_paths
        assert tw.sum() == len(twin_rows), (tw.sum(), len(twin_rows))
        assert bool(np.all(tw[twin_rows])) and not np.any(tw[non_twin])
        # the v1 bug: on the similarity scale nothing is <= 0
        assert not np.any(np.asarray(sims[:, 1]) <= 0.0)
    print(f"[s07l] twin_mask selftest PASS ({len(twin_rows)}/{n} planted twins "
          f"recovered exactly; old <=0 reading flags 0)")
    return 0


# ---------------------------------------------------------------------------
# partitions
# ---------------------------------------------------------------------------
def _ref_labels(variant, tag, seed=None):
    seed = config.REF_SEED if seed is None else seed
    rs = f"{config.REF_RES:.2f}".replace(".", "")
    p = os.path.join(_variant_dir(variant),
                     f"leiden_{tag}_k{config.REF_K}_{config.REF_GRAPH}_res{rs}_seed{seed}.npy")
    return np.load(p) if os.path.exists(p) else None


def partition_agreement(variant_a, tag_a, variant_b, tag_b, ia, ib, alignment_path):
    from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score
    la = _ref_labels(variant_a, tag_a)
    lb = _ref_labels(variant_b, tag_b)
    if la is None or lb is None:
        return {"available": False}
    out = {"available": True,
           "ami_corrected": float(adjusted_mutual_info_score(la[ia], lb[ib])),
           "ari_corrected": float(adjusted_rand_score(la[ia], lb[ib]))}
    # the LEGACY (scrambled) number — join positionally by raw image_id, exactly
    # what pre-fix cross-backbone comparisons did — for the before/after delta.
    if variant_a != variant_b:
        iids_a = _manifest_iids(variant_a)
        iids_b = _manifest_iids(variant_b)
        sb = pd.Series(np.arange(len(iids_b)), index=iids_b)
        pos = sb.reindex(iids_a).to_numpy()
        m = ~pd.isna(pos)
        out["ami_legacy_scrambled"] = float(
            adjusted_mutual_info_score(la[m], lb[pos[m].astype(np.int64)]))
        out["n_legacy_shared_ids"] = int(m.sum())
    # partition ceiling: within-backbone seed reproducibility at the same config
    la1 = _ref_labels(variant_a, tag_a, seed=1)
    if la1 is not None:
        out["ami_seed_ceiling_a"] = float(adjusted_mutual_info_score(la, la1))
    lb1 = _ref_labels(variant_b, tag_b, seed=1)
    if lb1 is not None:
        out["ami_seed_ceiling_b"] = float(adjusted_mutual_info_score(lb, lb1))
    return out


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
def run(args):
    t0 = time.time()
    _generation_guards(args)
    name = f"{args.tag_a}_vs_{args.tag_b}" if args.variant_a == args.variant_b else \
        f"{args.variant_a}-{args.tag_a}_vs_{args.variant_b}-{args.tag_b}"
    out_dir = _variant_dir(args.variant_a)
    res = {"variant_a": args.variant_a, "tag_a": args.tag_a,
           "variant_b": args.variant_b, "tag_b": args.tag_b,
           "alignment": args.alignment if args.variant_a != args.variant_b else "identity",
           "k": args.k, "sample": args.sample, "seed": args.seed,
           "started": time.strftime("%F %T")}
    onedir = sorted({v for v in (args.variant_a, args.variant_b)
                     if v in ONE_DIRECTIONAL_VARIANTS})
    if onedir:
        res["one_directional_control"] = {
            "variants": onedir,
            "rule": ("D17/amendment #4: this pair involves a one-directional "
                     "control backbone — geometry/partition agreement here may "
                     "FALSIFY (divergence is informative) but may NOT be cited "
                     "as positive confirmation of representation-generality; the "
                     "generality claim rests on the peer pair (7B <-> V-JEPA2)."),
        }
        print(f"[s07l] NOTE: {onedir} is a one-directional control (falsifier only).")

    ia, ib, n_a = aligned_row_indices(args.variant_a, args.variant_b, args.alignment)
    n_b = len(_manifest_iids(args.variant_b)) if args.variant_a != args.variant_b else n_a
    res["n_aligned"] = int(len(ia))

    # ---- sampled second-order geometry --------------------------------------
    rng = np.random.default_rng(args.seed)
    take = min(args.sample, len(ia))
    sel = rng.choice(len(ia), take, replace=False)
    print(f"[s07l] loading {take:,} aligned rows of {args.tag_a} ({args.variant_a}) "
          f"and {args.tag_b} ({args.variant_b})…")
    X = _load_rows(args.variant_a, args.tag_a, ia[sel])
    Y = _load_rows(args.variant_b, args.tag_b, ib[sel])

    print("[s07l] CKA …")
    res["cka_linear_biased"] = linear_cka_biased(X, Y)
    res["cka_linear_debiased"] = linear_cka_debiased(X, Y)
    sub = {}
    for ns in (10_000, 50_000):
        if ns < take:
            ssel = rng.choice(take, ns, replace=False)
            sub[f"cka_debiased_n{ns//1000}k"] = linear_cka_debiased(X[ssel], Y[ssel])
    res["cka_subsample_stability"] = sub
    res["cka_rbf_10k"] = rbf_cka(X, Y, max_n=args.rbf_sample, seed=args.seed)

    print("[s07l] SVCCA + Procrustes …")
    res.update(svcca(X, Y, r=args.pca_dim))
    res["procrustes_m2"] = procrustes_m2(X, Y, r=args.pca_dim)

    print("[s07l] pair-distance concordance …")
    pear, sp, dec = pair_distance_concordance(X, Y, n_pairs=args.pairs, seed=args.seed)
    res["pairdist_pearson"] = pear
    res["pairdist_spearman"] = sp
    pd.DataFrame(dec).to_csv(
        os.path.join(out_dir, f"geometry_concordance_{name}_deciles.csv"), index=False)

    # ---- permutation null (misaligned rows) ----------------------------------
    print("[s07l] permutation null …")
    perm = rng.permutation(take)
    Yp = Y[perm]
    res["null_cka_linear_debiased"] = linear_cka_debiased(X, Yp)
    pn, sn, _ = pair_distance_concordance(X, Yp, n_pairs=min(args.pairs, 5_000_000), seed=args.seed + 1)
    res["null_pairdist_pearson"] = pn
    res["null_pairdist_spearman"] = sn
    res["null_procrustes_m2"] = procrustes_m2(X, Yp, r=min(64, args.pca_dim))
    del X, Y, Yp

    # ---- full-data kNN overlap ------------------------------------------------
    if not args.skip_knn:
        print(f"[s07l] full-data kNN overlap @k={args.k} over {len(ia):,} rows …")
        t_a2b = _build_translation(ia, ib, n_a)
        jac, rec = knn_overlap(args.variant_a, args.tag_a, args.variant_b, args.tag_b,
                               ia, ib, t_a2b, k=args.k)
        np.save(os.path.join(out_dir, f"geometry_concordance_{name}_knn_jaccard.npy"),
                jac.astype(np.float16))
        tw = twin_mask(args.variant_a, args.tag_a, ia, k=args.k) | \
             twin_mask(args.variant_b, args.tag_b, ib, k=args.k)
        ok = np.isfinite(jac)
        res["knn_jaccard_mean"] = float(np.nanmean(jac))
        res["knn_jaccard_median"] = float(np.nanmedian(jac))
        res["knn_jaccard_p10_p90"] = [float(np.nanquantile(jac, q)) for q in (0.1, 0.9)]
        res["knn_recall_mean"] = float(np.nanmean(rec))
        res["knn_jaccard_mean_twinfree"] = float(np.nanmean(jac[ok & ~tw]))
        res["knn_jaccard_mean_twins"] = float(np.nanmean(jac[ok & tw])) if (ok & tw).any() else None
        res["twin_fraction"] = float(tw.mean())
        res["knn_chance_level"] = args.k / float(n_b)
        # small permutation null for the overlap (misaligned partner rows)
        nsub = min(100_000, len(ia))
        ssel = rng.choice(len(ia), nsub, replace=False)
        # misalign the partner rows but keep the DENSE translation map: measures
        # overlap of unrelated points' neighborhoods (≈ chance floor).
        jac0, _ = knn_overlap(args.variant_a, args.tag_a, args.variant_b, args.tag_b,
                              ia[ssel], ib[ssel][rng.permutation(nsub)], t_a2b, k=args.k)
        res["null_knn_jaccard_mean"] = float(np.nanmean(jac0))

    # ---- partitions -----------------------------------------------------------
    if not args.skip_partition:
        print("[s07l] partition agreement …")
        res["partition"] = partition_agreement(
            args.variant_a, args.tag_a, args.variant_b, args.tag_b, ia, ib, args.alignment)

    res["elapsed_s"] = round(time.time() - t0, 1)

    jp = os.path.join(out_dir, f"geometry_concordance_{name}.json")
    with open(jp, "w") as f:
        json.dump(res, f, indent=2)
    _write_md(res, os.path.join(out_dir, f"geometry_concordance_{name}.md"))
    print(f"[s07l] wrote {jp} ({res['elapsed_s']}s)")
    return res


def _write_md(r, path):
    L = [f"# Geometry concordance: {r['variant_a']}:{r['tag_a']} vs "
         f"{r['variant_b']}:{r['tag_b']}", "",
         f"Aligned rows: {r['n_aligned']:,} (alignment: {r['alignment']})", ""]
    if "one_directional_control" in r:
        od = r["one_directional_control"]
        L += [f"> **ONE-DIRECTIONAL CONTROL PAIR** ({', '.join(od['variants'])}): "
              f"{od['rule']}", ""]
    L += [
         "| index | value | null |", "|---|---|---|",
         f"| linear CKA (debiased) | {r['cka_linear_debiased']:.4f} | "
         f"{r.get('null_cka_linear_debiased', float('nan')):.4f} |",
         f"| linear CKA (biased) | {r['cka_linear_biased']:.4f} | |",
         f"| RBF CKA (10k) | {r['cka_rbf_10k']:.4f} | |",
         (lambda kk: f"| SVCCA mean canonical corr ({kk.replace('svcca_mean_','')}) | "
          f"{r[kk]:.4f} | |" if kk else "| SVCCA | n/a | |")(
              next((k for k in ("svcca_mean_top128", "svcca_mean_top256",
                                "svcca_mean_top64", "svcca_mean_top32") if k in r), None)),
         f"| Procrustes m² (lower=closer) | {r['procrustes_m2']:.4f} | "
         f"{r.get('null_procrustes_m2', float('nan')):.4f} |",
         f"| pair-distance Spearman | {r['pairdist_spearman']:.4f} | "
         f"{r.get('null_pairdist_spearman', float('nan')):.4f} |"]
    if "knn_jaccard_mean" in r:
        L += [f"| kNN Jaccard@{r['k']} mean (twin-free) | "
              f"{r['knn_jaccard_mean_twinfree']:.4f} | "
              f"{r.get('null_knn_jaccard_mean', float('nan')):.6f} |",
              f"| kNN recall@{r['k']} mean | {r['knn_recall_mean']:.4f} | |"]
    p = r.get("partition", {})
    if p.get("available"):
        L += ["", "## Partitions (reference Leiden config)",
              f"- cross AMI (corrected alignment): **{p['ami_corrected']:.4f}**"]
        if "ami_legacy_scrambled" in p:
            L += [f"- cross AMI (LEGACY scrambled join): {p['ami_legacy_scrambled']:.4f} "
                  f"→ delta {p['ami_corrected'] - p['ami_legacy_scrambled']:+.4f}"]
        for k in ("ami_seed_ceiling_a", "ami_seed_ceiling_b"):
            if k in p:
                L += [f"- {k}: {p[k]:.4f}"]
    L += ["", "## Reading the quadrant",
          "- geometry ≈ ceiling & ≫ null, partitions ≪ seed-ceiling ⇒ shared continuum;",
          "  partition disagreement = arbitrary cuts (\"model-specific clusters\" NOT supported).",
          "- geometry low ⇒ genuinely representation-specific structure.",
          "Compare against the within-model ceiling runs "
          "(same backbone, native vs pca512) before interpreting."]
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--variant-a", default="7b")
    ap.add_argument("--tag-a", default="native4096")
    ap.add_argument("--variant-b", default="vith16plus")
    ap.add_argument("--tag-b", default="native1280")
    ap.add_argument("--alignment", default=os.environ.get(
        "CROSS_VARIANT_ALIGNMENT", DEFAULT_ALIGNMENT))
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--sample", type=int, default=100_000)
    ap.add_argument("--pairs", type=int, default=20_000_000)
    ap.add_argument("--rbf-sample", type=int, default=10_000)
    ap.add_argument("--pca-dim", type=int, default=256)
    ap.add_argument("--seed", type=int, default=config.RANDOM_STATE)
    ap.add_argument("--skip-knn", action="store_true")
    ap.add_argument("--skip-partition", action="store_true")
    ap.add_argument("--selftest-twin-mask", action="store_true",
                    help="known-answer check of the corrected twin convention "
                         "(2026-07-16 fix) on synthetic s04 similarity files; "
                         "cheap, CPU-only, no pipeline artifacts touched")
    _args = ap.parse_args()
    if _args.selftest_twin_mask:
        sys.exit(_twin_mask_selftest())
    run(_args)
