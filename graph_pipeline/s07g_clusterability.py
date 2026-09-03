"""
Step 07g: Clusterability — is the embedding lumpy, or a smooth continuum?  (standalone)
========================================================================================
Upstream of every partition method (advice 2026-06-01). Landscape varies largely as a
gradient (urban -> peri-urban -> agricultural -> forest -> alpine), and every clustering
algorithm returns partitions whether or not partitions exist. Before defending discrete
signatures we test whether the reference embedding actually separates into modes.

FULL-DATASET by construction — no frivolous subsampling:
  1. **Intrinsic dimension (TwoNN)** on ALL 7.2M points, reusing the 1st/2nd nearest
     neighbor distances the kNN step (s04) already computed. Compared to the PCA target:
     ID << target ⇒ the target is mostly empty directions (the manifold is lower-D).
  2. **Dip test of unimodality** on the FULL nearest-neighbor-distance distribution (all
     7.2M) — a multimodal NN-distance distribution is direct evidence of density variation
     / multiple modes; unimodal ⇒ continuum. (optional dep ``diptest``.)
  3. **Gap statistic** (Tibshirani): within-cluster dispersion of the reference Leiden
     partition vs structureless uniform-on-sphere nulls clustered at the same K. A large
     positive gap ⇒ real lumps; gap ~ 0 ⇒ a tessellation of a continuum. FULL-DATA, no
     subsample — the null is generated full-N (not sampled from the data).
  4. **HDBSCAN global noise fraction** (s09): how much of the space the density paradigm
     refuses to partition.
  5. **H0 topology** (s07i, if present): the parameter-free, multi-scalar persistence view.

This step does NOT cluster — it tells you how much to trust any partition. The full-data H0
barcode now lives in its own step (`s07i_persistent_homology`, computed on ALL points via the
k=200 kNN-graph MST, no subsample); its verdict is folded in here when available. (The earlier
note that H0 was "deliberately omitted as redundant/coverage-dominated on subsamples" no longer
applies: the full-data k=200 MST is not a subsample, and it is reported as a COMPLEMENT to the
density view, not a replacement.)

NOT in run_pipeline.STEPS; run explicitly:
    conda run -n baukultur_vpr python -m s07g_clusterability
Output: clusterability_report.json (+ .md).

G6 subset-population protocol (D5; WSF_READINESS B8) — s07g runs UNCHANGED on an
exported G6 population subset via config's env routing. The subset dir is an
isolated s02-contract dataset built by `v2_dedup/export_subsets.py` (memmap +
manifest + subset_meta.json); the invocation is:

    export LANDSCAPE_VARIANT=synthetic SYNTH_OUT=outputs_synthetic/<name> \
           SYNTH_DIM=<D> REDUCTION_TAG=native<D>
    python s04_faiss_knn.py                                  # kNN on the subset
    REFERENCE_ONLY=1 python s05_graph.py && REFERENCE_ONLY=1 python s06_leiden.py
    python s07i_persistent_homology.py
    python s07g_clusterability.py --g6 --subset-dir outputs_synthetic/<name>

`--g6` PINS the certified V2 instrument flags (--gap-nulls 12 --gap-null manifold
--gap-readout modes --gap-ensemble-verdict) — the argparse DEFAULTS are the
retired sphere/dispersion descriptors and must never carry a G6 verdict; a G6-mode
run with any conflicting flag RAISES. `--subset-dir` verifies the process is
actually routed at that dataset (config.OUTPUT_DIR == subset dir) and folds the
subset provenance (parent variant, population, dedup kind) into the report; an
aim_v2 parent marks the report ONE-DIRECTIONAL (falsifier only, D17/amendment #4).
"""

from __future__ import annotations

import os
import sys
import json
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import rigor

# F6: the Hartigan dip STATISTIC (not its n=7.2M p-value) is the effect size for
# multimodality. The dip ranges to ~0.25; below this threshold the NN-distance
# distribution is essentially unimodal (a continuum). At n=7.2M the dip p-value is
# ≈0 for any infinitesimal departure from unimodality and carries no information.
DIP_EFFECT_MULTIMODAL = 0.01

# Verdict rule v2 (2026-06-05, validated by synthetic_validation.py): an H0 graph
# whose largest raw component holds less than this fraction of the points has
# separated into MULTIPLE SUBSTANTIAL components — that component structure is
# itself archipelago evidence (true blobs disconnect the kNN graph; the real data
# is one 99.993% piece + specks).
H0_GIANT_COMPONENT_MIN = 0.95
# EOM mega-cluster threshold: at every min_cluster_size on a continuum the largest
# non-noise EOM cluster swallows most of the non-noise mass ("collapse"); on true
# separated blobs no mega-cluster forms and noise is low ("structured").
EOM_MEGA_FRAC = 0.5
EOM_STRUCTURED_MAX_NOISE = 40.0


def _eom_density_structure():
    """Battery-validated density signal from the s09 EOM labelings (2026-06-05).

    The raw noise %% cannot discriminate (it swings 0-82%% with mcs, and the old
    blended EOM+leaf mean was a regime mix); the MEGA-CLUSTER structure can:
    on a TRUE continuum, EOM collapses at every mcs (largest non-noise cluster
    > EOM_MEGA_FRAC of the non-noise points — observed on the real data AND the
    synthetic continuum); on TRUE separated blobs EOM recovers the modes (no
    mega-cluster, noise < EOM_STRUCTURED_MAX_NOISE). Reads
    hdbscan_pointwise_labels.parquet one EOM column at a time; None if absent.
    """
    import pandas as pd
    p = config.hdbscan_pointwise_labels_path()
    if not os.path.exists(p):
        return None
    import pyarrow.parquet as pq
    cols = [c for c in pq.ParquetFile(p).schema.names
            if c.startswith("hdbscan_") and not c.endswith("_leaf")]
    if not cols:
        return None
    per = []
    for c in cols:
        lab = pd.read_parquet(p, columns=[c])[c].to_numpy()
        nn = lab >= 0
        noise = float((~nn).mean() * 100.0)
        if not nn.any():
            per.append({"setting": c, "noise_pct": noise, "n_clusters": 0,
                        "largest_nonnoise_frac": 1.0, "signal": "collapse"})
            continue
        sizes = np.bincount(lab[nn])
        largest = float(sizes.max() / nn.sum())
        sig = ("structured" if (largest < EOM_MEGA_FRAC
                                and noise < EOM_STRUCTURED_MAX_NOISE)
               else "collapse" if largest > EOM_MEGA_FRAC else "fragmented")
        per.append({"setting": c, "noise_pct": noise,
                    "n_clusters": int((sizes > 0).sum()),
                    "largest_nonnoise_frac": largest, "signal": sig})
    return {"per_setting": per,
            "any_structured": any(s["signal"] == "structured" for s in per),
            "all_collapse": all(s["signal"] == "collapse" for s in per)}


def _full_twonn_and_nn_distances(tag, tol=0.05):
    """Full-dataset TwoNN intrinsic dim + the full 1st distinct-NN distance array,
    from the kNN distances s04 already saved (cosine inner products on L2-normed
    vectors, descending per row, col0 = self).

    The dataset contains EXACT- AND NEAR-duplicate embeddings (sequence frames /
    tiled panos of the same physical scene), so a point's nearest "neighbor" is
    frequently at distance ~0. TwoNN's ratio μ=r2/r1 EXPLODES when r1 comes from
    such a near-duplicate (tiny r1, normal r2), and on native4096 ~31% of points
    are so contaminated — far more than the estimator's 10% outlier discard can
    absorb, collapsing the estimate (ID≈0.5). The 1st-NN distance is BIMODAL: a
    near-duplicate spike at <~0.01 vs the true manifold scale at ~0.5 (the gap is
    empty in (0.01, 0.5)), so masking neighbor distances <= tol (self + near-dups;
    tol=0.05 sits in the gap) makes r1/r2 reflect the de-duplicated manifold
    geometry (consistent with s11c's location-dedup view). This drops near-dup
    contamination to ~1% and recovers a stable ID (~12); 0% of points lose their
    whole neighborhood. (Self + exact duplicates alone, tol=1e-3, is NOT enough.)

    Returns (intrinsic_dim, r1_positive_all_finite, dropped_fraction) or
    (None, None, None) if the kNN file is absent.
    """
    dpath = config.knn_distances_path_tag(tag, config.REF_K)
    if not os.path.exists(dpath):
        return None, None, None
    sims = np.load(dpath, mmap_mode="r")            # (N, K) cosine IPs
    n = sims.shape[0]
    r1 = np.empty(n, dtype=np.float64)
    r2 = np.empty(n, dtype=np.float64)
    CH = 500_000
    for s in range(0, n, CH):
        e = min(s + CH, n)
        S = np.asarray(sims[s:e], dtype=np.float64)
        d = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * S))  # Euclidean on unit vectors
        d[d <= tol] = np.inf                         # mask self + near-duplicates (see tol docstring)
        two = np.partition(d, 1, axis=1)[:, :2]
        two.sort(axis=1)
        r1[s:e], r2[s:e] = two[:, 0], two[:, 1]
    finite = np.isfinite(r2)                          # need two distinct neighbors
    dropped = float(np.mean(~finite))
    idim = rigor.twonn_from_neighbor_distances(r1[finite], r2[finite])
    return idim, r1[finite], dropped


def _l2_rows(X):
    X = np.asarray(X, dtype=np.float64)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def _within_dispersion_streamed(get_chunk, labels_of_chunk, n, d, K, CH=200_000):
    """Unit-sphere within-cluster dispersion W = Σ_r (n_r − ‖S_r‖²/n_r) in ONE pass.

    Uses the identity Σ_{i∈r} ‖x_i − μ_r‖² = n_r − ‖S_r‖²/n_r (since ‖x_i‖=1 and
    S_r = Σ_{i∈r} x_i), so no per-point distance and no second moment is needed.
    ``get_chunk(s,e)`` yields L2-normed rows; ``labels_of_chunk(s,e)`` their integer
    labels in [0, K)."""
    S = np.zeros((K, d)); nr = np.zeros(K)
    for s in range(0, n, CH):
        e = min(s + CH, n)
        X = get_chunk(s, e); lab = labels_of_chunk(s, e)
        # rows below the fragment floor carry label -1: EXCLUDE them (np.add.at
        # would silently wrap -1 onto cluster K-1 — audit 2026-09-01).
        m = lab >= 0
        if not m.all():
            X, lab = X[m], lab[m]
        # accumulate per-cluster vector sums and counts
        np.add.at(S, lab, X)
        np.add.at(nr, lab, 1.0)
    nz = nr > 0
    return float(np.sum(nr[nz] - np.einsum("kd,kd->k", S[nz], S[nz]) / nr[nz]))


def _gap_statistic_full(tag, n_null, seed, null_model="sphere"):
    """Full-data gap statistic (NO data subsample): within-cluster dispersion of the
    REFERENCE LEIDEN partition vs structureless nulls clustered at the same K by
    k-means. The null is generated full-N (not sampled from the data) and
    regenerated deterministically for the assignment pass. Heavy (``n_null``
    streamed k-means); skip with --gap-nulls 0.

    ``null_model``:
      - "sphere": uniform on the unit sphere (the original null). CAVEAT
        (2026-06-05, synthetic validation): ANY concentrated dataset — including a
        pure continuum filament — beats this null, so a large gap measures
        concentration, NOT multimodality.
      - "vmf": a single von Mises-Fisher fitted to the data (first-moment match).
        Preserves the data's concentration on the sphere while destroying any
        multi-modal structure — a large gap under THIS null is evidence of lumps.
    """
    from sklearn.cluster import MiniBatchKMeans
    lp = config.leiden_labels_path_tag(tag, config.REF_K, config.REF_GRAPH,
                                       config.REF_RES, config.REF_SEED)
    if not os.path.exists(lp):
        return None
    labels = np.load(lp)
    keep, ids, inv_keep, n_drop = rigor.effective_partition(labels)
    K = ids.size
    if n_drop:
        print(f"[s07g] fragment floor CLUSTER_MIN_SIZE: K={K:,} "
              f"communities kept, {n_drop:,} rows in sub-floor fragments "
              f"EXCLUDED from the gap statistic (reported)", flush=True)
    inv = np.full(len(labels), -1, dtype=np.int64)
    inv[keep] = inv_keep
    red = config.load_reduced(tag, mode="r")
    n, d = red.shape
    CH = 200_000

    w_obs = _within_dispersion_streamed(
        lambda s, e: _l2_rows(red[s:e]), lambda s, e: inv[s:e], n, d, K, CH)

    mu_fit, kappa_fit = None, None
    if null_model == "vmf":
        msum = np.zeros(d)
        for s in range(0, n, CH):
            msum += _l2_rows(red[s:min(s + CH, n)]).sum(axis=0)
        rbar = float(np.clip(np.linalg.norm(msum) / n, 1e-8, 1 - 1e-8))
        mu_fit = msum / max(np.linalg.norm(msum), 1e-12)
        kappa_fit = float(rbar * (d - rbar ** 2) / (1.0 - rbar ** 2))  # Banerjee

    def _make_null(rng, m):
        """Next null chunk from a SEQUENTIAL rng — replaying the same-seeded rng in
        the same chunk order regenerates the identical null, and the sphere path
        stays byte-identical to the pre-vmf implementation."""
        if null_model == "vmf":
            return rigor.sample_vmf(mu_fit, kappa_fit, m,
                                    seed=int(rng.integers(2 ** 62)))
        return _l2_rows(rng.standard_normal((m, d)))

    w_null = []
    for b in range(n_null):
        km = MiniBatchKMeans(n_clusters=K, random_state=seed + b, n_init=1,
                             batch_size=10000)
        rng = np.random.default_rng(seed + b)               # fit pass
        for s in range(0, n, CH):
            km.partial_fit(_make_null(rng, min(CH, n - s)))
        # assignment pass: regenerate the IDENTICAL null (same seed) and predict
        rng = np.random.default_rng(seed + b)
        nulls = {}
        def _null_chunk(s, e, _rng=rng, _store=nulls):
            G = _make_null(_rng, e - s)
            _store["G"] = G
            return G
        def _null_lab(s, e, _km=km, _store=nulls):
            return _km.predict(_store["G"])
        w_null.append(_within_dispersion_streamed(_null_chunk, _null_lab, n, d, K, CH))
    out = rigor.gap_statistic(w_obs, np.array(w_null)) | {"k": int(K),
                                                          "w_obs": w_obs,
                                                          "null_model": null_model}
    # fragment-floor provenance (characterize, never silently drop)
    out["fragment_floor"] = {"min_size": rigor.cluster_min_size(),
                             "k_effective": int(K),
                             "k_raw": int(np.unique(labels).size),
                             "n_rows_sub_floor": int(n_drop),
                             "frac_rows_sub_floor": float(n_drop / max(len(labels), 1))}
    if kappa_fit is not None:
        out["vmf_kappa_fit"] = kappa_fit
    return out


def _gap_statistic_manifold(tag, n_pairs, seed, n_bins=20, n_draw_cap=2_000_000,
                            readout="dispersion", k=None):
    """Paired uniform-on-MANIFOLD gap (gap_manifold_null_spec.md, 2026-06-07):
    density MULTIMODALITY, controlling what sphere/vmf cannot — anisotropy,
    intrinsic dimension, curvature. The null draws are the data's OWN rows with
    the density profile flattened (density-rank-stratified equal-quota thinning,
    rank-based ⇒ no intrinsic-dimension exponent); the paired observed draws are
    plain uniform thinnings of the same size. BOTH arms are clustered by the SAME
    MiniBatchKMeans protocol at the reference-Leiden K (never mixing partitioning
    algorithms across arms — unlike the synthesized-null path, which is fine
    there because the null is a different point set entirely).
    gap = mean[log W(flat) − log W(rand)] > 0 ⇔ flattening destroys exploitable
    lumps. Sample-split: density-bin thresholds from half A, all draws from
    half B (anti-double-dipping). Density proxy = r_k at k=REF_K from the s04
    distances; rows with r_k == 0 (exact-duplicate neighborhoods) are excluded
    (twin convention, cheap variant). Positive-only at the k-density scale:
    modes narrower than the k-NN neighborhood blur (scale honesty — s07k varies k).
    Pre-registered constants: B=12 pairs, n_draw=min(2M, |half B|), 20 bins."""
    from sklearn.cluster import MiniBatchKMeans
    k = int(k) if k else config.REF_K   # density/graph scale (s07k varies it)
    lp = config.leiden_labels_path_tag(tag, config.REF_K, config.REF_GRAPH,
                                       config.REF_RES, config.REF_SEED)
    dpath = config.knn_distances_path_tag(tag, k)
    if not (os.path.exists(lp) and os.path.exists(dpath)):
        return None
    K = int(rigor.effective_partition(np.load(lp))[1].size)   # fragment floor
    red = config.load_reduced(tag, mode="r")
    n, d = red.shape
    sims = np.load(dpath, mmap_mode="r")             # (N, K) cosine IPs, descending
    CH = 200_000
    rk = np.empty(n, np.float32)
    for s in range(0, n, CH):
        e = min(s + CH, n)
        S = np.asarray(sims[s:e, -1], np.float64)    # k-th neighbor (smallest IP)
        rk[s:e] = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * S))
    ok = np.flatnonzero(rk > 0)
    rng0 = np.random.default_rng(seed)
    perm = rng0.permutation(ok)
    half_a, half_b = perm[: len(perm) // 2], np.sort(perm[len(perm) // 2:])
    # v2.4 (2026-06-07, pre-certification): the thinning must THIN — with
    # n_draw == |pool| both arms degenerate to the same set (zero contrast;
    # earlier smoke readings were noise). Rate 1/3 pre-registered.
    n_draw = int(min(n_draw_cap, len(half_b) // 3))
    # v2.5 (2026-06-07, pre-certification — the flattening itself was vacuous):
    # quantile bin edges are EQUAL-MASS bins, and an equal quota per equal-mass
    # bin is just uniform thinning — the "flat" arm never destroyed the density
    # profile (smoke diagnostic: flat-arm mode persistences ≈ rand-arm; this
    # retroactively explains v1's null results too). TRUE flattening = draw
    # weight ∝ 1/p̂(x) ∝ r_k(x)^d̂, with d̂ the Levina-Bickel intrinsic
    # dimension (the project's gated estimator) measured on half A (≤100k
    # rows), log-weights clipped at their q99 (sparse-outlier guard), sampled
    # exactly without replacement via Gumbel top-k.
    sub = (half_a if half_a.size <= 100_000
           else rng0.choice(half_a, 100_000, replace=False))
    dsub = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * np.asarray(
        sims[np.sort(sub)], np.float64)))
    d_hat = float(rigor.levina_bickel_id(dsub))
    if not np.isfinite(d_hat) or d_hat < 1.0:
        d_hat = 1.0
    logw = d_hat * np.log(np.maximum(rk[half_b], 1e-12))
    logw = np.minimum(logw, np.quantile(logw, 0.99))

    def _flat_draw(rng_b):
        g = rng_b.gumbel(size=half_b.size)
        top = np.argpartition(-(logw + g), n_draw - 1)[:n_draw]
        return np.sort(half_b[top])

    print(f"[s07g]   manifold null: K={K}, |half_b|={len(half_b):,}, "
          f"n_draw={n_draw:,}, d_hat={d_hat:.2f}, pairs={n_pairs}, "
          f"readout={readout} (excluded r_k==0: {n - ok.size:,})", flush=True)

    if readout == "modes":
        # V2 (gap_manifold_null_spec.md V2, 2026-06-07): density-MODE-persistence
        # readout. The v1 dispersion readout failed certification on power: W in
        # high-D ambient is dominated by off-manifold noise variance identical in
        # both arms. Here each arm's density field is the neighbor-RETENTION
        # count (assignment-based — ambient noise never enters), and the
        # statistic is Π = total finite H0 persistence of the superlevel
        # filtration on the induced kNN graph (ToMATo-style): a topological
        # readout that separates MODES from ramps/variation by construction.
        # Component roots are immortal and excluded — support-separated lumps
        # are H0/HDBSCAN jurisdiction (logical necessity, see spec V2).
        # gap_v2 = mean_b[Π(rand_b) − Π(flat_b)] > 0 ⇔ density modes on the
        # connected manifold beyond geometry + sampling noise.
        nbr = np.load(config.knn_neighbors_path_tag(tag, k), mmap_mode="r")

        M_DENS = 5  # v2.3 pre-registered: m-th retained-neighbor distance

        def _pi_of(idx, rng_arm):
            indptr, indices, counts, mask = rigor.induced_knn_subgraph(
                nbr, idx, return_mask=True)
            n_s = counts.size
            # v2.3 (2026-06-07, PRE-certification — the decisive smoke fix):
            # retention COUNTS measure the sampling rate, not density (kNN
            # lists adapt their radius: every node keeps E[count]=q·k under
            # uniform thinning — the v2/v2.2 arms were inverted/flat). The
            # density of the SAMPLE is geometric: the distance to the M_DENS-th
            # retained neighbor (s04 stores neighbor distances, lists ascend),
            # d_m ∝ 1/sample-density. Under plain thinning d_m mirrors the TRUE
            # density profile; under flattening the sample density is uniform
            # by construction ⇒ flat field. field = −d_m (denser = higher),
            # smoothed on the graph (2 passes, v2.1) and scored with the
            # persistence energy Σp² (v2.1).
            dmat = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * np.asarray(
                sims[idx], np.float64)))                 # ascending per row
            dmat[~mask] = np.inf
            dm = np.partition(dmat, M_DENS - 1, axis=1)[:, M_DENS - 1]
            short = ~np.isfinite(dm)                     # count < M_DENS
            if short.any():
                rowmax = np.where(np.isfinite(dmat), dmat, -np.inf).max(axis=1)
                dm[short] = np.where(rowmax[short] > 0, rowmax[short], 2.0)
            field = -dm
            deg = np.diff(indptr)
            src = np.repeat(np.arange(n_s, dtype=np.int64), deg)
            for _ in range(2):
                nbr_sum = np.bincount(src, weights=field[indices],
                                      minlength=n_s)
                field = (field + nbr_sum) / (1.0 + deg)
            field = field + 1e-12 * rng_arm.random(n_s)  # tie safety only
            pers, roots = rigor.superlevel_mode_persistence(
                field, indptr, indices, return_roots=True)
            # roots are LOCAL sample ids; translate to global manifest rows so
            # the mode CORES are addressable images (2026-06-07 extension).
            return float((pers ** 2).sum()), pers, idx[roots]

        pi_flat, pi_rand, flat_pers, rand_pers, rand_roots = [], [], [], [], []
        for b in range(n_pairs):
            rng = np.random.default_rng(seed + 1009 * (b + 1))
            flat = _flat_draw(rng)
            rand = np.sort(rng.choice(half_b, size=len(flat), replace=False))
            pf, ppf, _ = _pi_of(flat, np.random.default_rng(seed + 7919 * (b + 1)))
            pr, ppr, rr = _pi_of(rand, np.random.default_rng(seed + 7919 * (b + 1) + 1))
            pi_flat.append(pf); pi_rand.append(pr)
            flat_pers.append(ppf); rand_pers.append(ppr); rand_roots.append(rr)
            print(f"[s07g]   modes pair {b + 1}/{n_pairs}: "
                  f"Pi rand={pr:.4f} flat={pf:.4f} (diff {pr - pf:+.4f})",
                  flush=True)
        out = rigor.paired_gap_statistic(np.array(pi_rand), np.array(pi_flat))
        fp = (np.concatenate(flat_pers) if flat_pers else np.empty(0))
        thr95 = float(np.quantile(fp, 0.95)) if fp.size else 0.0
        thrmax = float(fp.max()) if fp.size else 0.0
        n_modes = [int((p > thrmax).sum()) for p in rand_pers]
        n_modes95 = [int((p > thr95).sum()) for p in rand_pers]
        allr = (np.concatenate(rand_pers) if rand_pers else np.empty(0))
        top = sorted(allr.tolist(), reverse=True)[:5]
        # Mode CORES: per draw, the global rows of rand-arm modes that clear the
        # flat-null max (the certified evidence threshold); pooled across draws
        # with occurrence counts + max persistence — the images at the density
        # peaks ("here is the core of mode #2"), consumed by the atlas/webapp.
        roots_per_draw, pool = [], {}
        for ppr, rr in zip(rand_pers, rand_roots):
            sel = ppr > thrmax
            order = np.argsort(-ppr[sel])
            rows = [[int(g), round(float(p), 8)] for g, p in
                    zip(rr[sel][order][:20], ppr[sel][order][:20])]
            roots_per_draw.append(rows)
            for g, p in rows:
                c, mx = pool.get(g, (0, 0.0))
                pool[g] = (c + 1, max(mx, p))
        pooled = sorted(((g, c, mx) for g, (c, mx) in pool.items()),
                        key=lambda t: (-t[1], -t[2]))[:50]
        out |= {"k": int(K), "density_k": int(k),
                "null_model": "manifold", "readout": "modes",
                "direction": "gap = mean(Pi_rand - Pi_flat), Pi = persistence "
                             "energy sum(p^2) of the 2-pass-smoothed -d_m field "
                             "(m=5 retained-neighbor distance, v2.3); "
                             "positive fires",
                "mode_roots_per_draw": roots_per_draw,
                "mode_roots_pooled_top50": [
                    {"global_index": g, "n_draws": c, "max_persistence": mx}
                    for g, c, mx in pooled],
                "n_draw": int(n_draw), "d_hat_levina_bickel": round(d_hat, 3),
                "n_pairs": int(n_pairs), "n_excluded_rk0": int(n - ok.size),
                "pi_rand": [round(x, 8) for x in pi_rand],
                "pi_flat": [round(x, 8) for x in pi_flat],
                "mode_persistence_flat_p95": round(thr95, 8),
                "mode_persistence_flat_max": round(thrmax, 8),
                "n_modes_above_flat_max_per_draw": n_modes,
                "n_modes_above_flat_max_mean": (float(np.mean(n_modes))
                                                if n_modes else 0.0),
                "n_modes_p95_mean": (float(np.mean(n_modes95))
                                     if n_modes95 else 0.0),
                "top_rand_mode_persistences": [round(x, 8) for x in top]}
        return out

    def _w_of(idx, km_seed):
        km = MiniBatchKMeans(n_clusters=K, random_state=km_seed, n_init=1,
                             batch_size=10_000)
        for s in range(0, len(idx), CH):
            km.partial_fit(_l2_rows(red[idx[s:s + CH]]))
        store = {}
        def _chunk(s, e, _st=store):
            X = _l2_rows(red[idx[s:e]])
            _st["X"] = X
            return X
        def _lab(s, e, _km=km, _st=store):
            return _km.predict(_st["X"])
        return _within_dispersion_streamed(_chunk, _lab, len(idx), d, K, CH)

    log_w_flat, log_w_rand = [], []
    for b in range(n_pairs):
        rng = np.random.default_rng(seed + 1009 * (b + 1))
        flat = _flat_draw(rng)
        rand = np.sort(rng.choice(half_b, size=len(flat), replace=False))
        log_w_flat.append(float(np.log(max(_w_of(flat, seed + b), 1e-12))))
        log_w_rand.append(float(np.log(max(_w_of(rand, seed + b), 1e-12))))
        print(f"[s07g]   manifold pair {b + 1}/{n_pairs}: "
              f"logW flat={log_w_flat[-1]:.5f} rand={log_w_rand[-1]:.5f} "
              f"(diff {log_w_flat[-1] - log_w_rand[-1]:+.5f})", flush=True)
    out = rigor.paired_gap_statistic(np.array(log_w_flat), np.array(log_w_rand))
    out |= {"k": int(K), "null_model": "manifold", "readout": "dispersion",
            "n_draw": int(n_draw),
            "d_hat_levina_bickel": round(d_hat, 3), "n_pairs": int(n_pairs),
            "n_excluded_rk0": int(n - ok.size),
            "log_w_flat": [round(x, 6) for x in log_w_flat],
            "log_w_rand": [round(x, 6) for x in log_w_rand]}
    return out


# The battery-certified V2 verdict instrument (GAP_BATTERY_CERTIFIED.marker,
# 2026-06-07). The argparse DEFAULTS are the retired descriptors; only this
# combination may carry a G6 verdict (PREREGISTRATION §2 G6; amendment #2f).
G6_CERTIFIED_FLAGS = {"gap_nulls": 12, "gap_null": "manifold",
                      "gap_readout": "modes", "ensemble_verdict": True}
# One-directional control backbones (D17 / amendment #4): continuum on these may
# never be cited as positive confirmation; modes on them falsify.
ONE_DIRECTIONAL_VARIANTS = ("aim_v2",)


def _validate_subset_dir(subset_dir, tag):
    """G6 subset-dir contract check (D5): the process must actually be ROUTED at
    the exported subset (LANDSCAPE_VARIANT=synthetic SYNTH_OUT=<dir> ...), and the
    dir must carry the exporter's subset_meta.json. Returns the subset meta dict.
    Raises with the exact injection env line on any mismatch — never proceeds on
    the wrong dataset."""
    sd = os.path.realpath(subset_dir)
    out = os.path.realpath(config.OUTPUT_DIR)
    meta_p = os.path.join(sd, "subset_meta.json")
    meta = None
    if os.path.exists(meta_p):
        with open(meta_p) as f:
            meta = json.load(f)
    if sd != out:
        hint = (meta or {}).get("injection_env") or (
            f"LANDSCAPE_VARIANT=synthetic SYNTH_OUT=<repo-rel {subset_dir}> "
            f"SYNTH_DIM=<D> REDUCTION_TAG=native<D>")
        raise RuntimeError(
            f"[s07g] --subset-dir {subset_dir} != active OUTPUT_DIR {config.OUTPUT_DIR} "
            f"— this process is NOT routed at the subset. Launch with:\n  export {hint}")
    if meta is None:
        raise RuntimeError(
            f"[s07g] {meta_p} missing — --subset-dir must point at a dataset built "
            f"by v2_dedup/export_subsets.py (the G6 population contract).")
    if meta.get("tag") and meta["tag"] != tag:
        raise RuntimeError(
            f"[s07g] subset tag {meta['tag']!r} != active reduction tag {tag!r} "
            f"— export REDUCTION_TAG={meta['tag']} for this subset.")
    return meta


def run(tag=None, dip_sample=None, gap_nulls=3, seed=None, gap_null="sphere",
        ensemble_verdict=False, gap_readout="dispersion", gap_k=None,
        g6_mode=False, subset_dir=None):
    seed = config.RANDOM_STATE if seed is None else seed
    tag = tag or config.active_reduction_tag()
    if g6_mode:
        got = {"gap_nulls": gap_nulls, "gap_null": gap_null,
               "gap_readout": gap_readout, "ensemble_verdict": ensemble_verdict}
        if got != G6_CERTIFIED_FLAGS or (gap_k is not None
                                         and int(gap_k) != config.REF_K):
            raise RuntimeError(
                f"[s07g] G6 mode requires the CERTIFIED instrument flags "
                f"{G6_CERTIFIED_FLAGS} at the reference density scale "
                f"(k={config.REF_K}); got {got} gap_k={gap_k}. The argparse "
                f"defaults are the retired descriptors and must never carry the "
                f"G6 verdict (amendment #2f) — use --g6 to pin them.")
    subset_meta = _validate_subset_dir(subset_dir, tag) if subset_dir else None
    target_dim = config.dim_from_tag(tag) or config.EMBEDDING_DIM
    report = {"reference_tag": tag, "variant": config.VARIANT, "target_dim": target_dim,
              "gap_null_model": gap_null}
    if g6_mode:
        report["g6_mode"] = True
        report["g6_certified_flags"] = dict(G6_CERTIFIED_FLAGS)
    parent_variant = (subset_meta or {}).get("variant") or config.VARIANT
    if subset_meta is not None:
        report["subset"] = {
            "name": subset_meta.get("name"),
            "parent_variant": subset_meta.get("variant"),
            "n_rows": subset_meta.get("n_rows"),
            "population": subset_meta.get("population"),
        }
    if parent_variant in ONE_DIRECTIONAL_VARIANTS:
        report["one_directional_control"] = {
            "variant": parent_variant,
            "rule": ("D17/amendment #4: this backbone did not clear the peer probe "
                     "bar — a continuum verdict here is WEAK evidence and may NOT "
                     "be cited as positive confirmation of generality; persistent "
                     "modes here would be STRONG evidence against the continuum."),
        }
    print(f"[s07g] clusterability of reference space '{tag}' (variant={config.VARIANT}, "
          f"gap null={gap_null}"
          + (", G6-certified mode" if g6_mode else "")
          + (f", subset={subset_meta.get('name')}" if subset_meta else "")
          + (", ONE-DIRECTIONAL control" if parent_variant in
             ONE_DIRECTIONAL_VARIANTS else "") + ")")

    # --- intrinsic dimension — FULL dataset via s04 kNN ----------------------
    idim, r1_all, dropped = _full_twonn_and_nn_distances(tag)
    if idim is None:
        print(f"[s07g] kNN distances for '{tag}' not found — run s04. Aborting.")
        return None
    report["intrinsic_dim_full"] = idim
    report["n_points_used"] = int(r1_all.shape[0])
    report["frac_dropped_all_duplicate_neighborhoods"] = dropped
    report["intrinsic_dim_vs_target_ratio"] = float(idim / max(target_dim, 1))
    if dropped > 0.0:
        print(f"[s07g] {dropped*100:.2f}% of points dropped (entire kNN was exact "
              f"duplicates) — exact-duplicate embeddings exist in the data.")
    # The representation dim (target_dim) >> ID, so the embedding does not truncate
    # the manifold — the measured ID is the data-manifold intrinsic dimension.
    print(f"[s07g] intrinsic dim (TwoNN, ALL {report['n_points_used']:,} pts) = {idim:.1f} "
          f"vs representation dim {target_dim}  (ratio {report['intrinsic_dim_vs_target_ratio']:.3f})")

    # --- dip test on the FULL nearest-neighbor-distance distribution ---------
    # No subsample: the dip runs on EVERY point's NN distance (dip_sample=None).
    if dip_sample is None or r1_all.shape[0] <= dip_sample:
        sample = r1_all
    else:
        rng = np.random.default_rng(seed)
        sample = r1_all[rng.choice(r1_all.shape[0], dip_sample, replace=False)]
    dip_nn = rigor.dip_test_pvalue(sample)
    report["dip_nn_distance"] = dip_nn
    report["dip_nn_distance_n"] = int(sample.shape[0])
    if dip_nn is None:
        print("[s07g] dip test skipped (install 'diptest' for unimodality p-values)")
    else:
        print(f"[s07g] dip on full NN-distance dist (n={sample.shape[0]:,}): "
              f"p={dip_nn['pvalue']:.3g}")

    # --- gap statistic: real Leiden partition vs structureless tessellation null
    # (sphere/vmf), or the PAIRED uniform-on-manifold design (gap_null="manifold";
    # for that path gap_nulls = the number of paired draws, pre-registered B=12).
    gap, gap_ens = None, None
    if gap_nulls and gap_nulls > 0:
        print(f"[s07g] gap statistic (full-data, {gap_nulls} {gap_null} nulls)...")
        if gap_null == "manifold":
            gap = _gap_statistic_manifold(tag, gap_nulls, seed,
                                          readout=gap_readout, k=gap_k)
        else:
            gap = _gap_statistic_full(tag, gap_nulls, seed, null_model=gap_null)
        if gap is not None:
            report["gap_statistic"] = gap
            print(f"[s07g] gap={gap['gap']:.3f} (s_k={gap['s_k']:.3f}) — real partition "
                  f"{'much tighter than' if gap['gap'] > gap['s_k'] else '~ as loose as'} "
                  f"a structureless tessellation at K={gap['k']}")
        if gap is not None and gap_null == "manifold":
            # ensemble bookkeeping (gap_manifold_null_spec.md). V2 rule
            # (registered 2026-06-07 after the v1 certification failure): with
            # the MODES readout the manifold gap ALONE is the gap-family
            # evidence bit — sphere/vmf are concentration descriptors forever
            # (they fire on a true continuum) and the all-three rule demanded
            # the logically impossible on support-separated lumps. Sibling
            # reports are still read as context.
            sib = {}
            for nm, fn in (("sphere", "clusterability_report.json"),
                           ("vmf", "clusterability_report_vmfnull.json")):
                rp = os.path.join(config.OUTPUT_DIR, fn)
                if os.path.exists(rp):
                    gs = (json.load(open(rp)) or {}).get("gap_statistic")
                    if gs and gs.get("gap") is not None:
                        sib[nm] = {"gap": gs["gap"], "s_k": gs["s_k"],
                                   "fires": bool(gs["gap"] > gs["s_k"]
                                                 and gs["gap"] > 0)}
            mine = bool(gap["gap"] > gap["s_k"] and gap["gap"] > 0)
            if gap.get("readout") == "modes":
                gap_ens = {"readout": "modes", "rule": "v2",
                           "manifold_fires": mine, "evidence": mine,
                           "siblings_context": sib}
            else:
                gap_ens = {"readout": "dispersion", "rule": "v1-retired",
                           "manifold_fires": mine, "evidence": False,
                           "siblings": sib,
                           "complete": len(sib) == 2,
                           "all_fire": mine and len(sib) == 2
                           and all(v["fires"] for v in sib.values())}
            report["gap_ensemble"] = gap_ens
            print(f"[s07g] gap ensemble ({gap_ens['rule']}): manifold_fires={mine}, "
                  f"evidence={gap_ens['evidence']}, "
                  f"siblings={ {k: v['fires'] for k, v in sib.items()} }")

    # --- HDBSCAN density signal (battery-validated EOM structure) ------------
    # The blended mean noise %% is kept as a DESCRIPTOR only (it mixes the
    # mcs-sensitive EOM regime, 0-82%, with the stable ~94-98% leaf regime);
    # the verdict uses the EOM mega-cluster structure instead (rule v2).
    hdb_noise = None
    nz_path = config.hdbscan_noise_summary_path()
    if os.path.exists(nz_path):
        import pandas as pd
        nz = pd.read_csv(nz_path)
        col = next((c for c in nz.columns if "noise" in c.lower() and
                    ("pct" in c.lower() or "frac" in c.lower() or "percent" in c.lower())), None)
        if col is not None:
            hdb_noise = float(nz[col].mean())
            report["hdbscan_mean_noise_pct_blended_descriptor_only"] = hdb_noise
            if "setting" in nz.columns:
                leaf_m = nz["setting"].str.endswith("_leaf")
                report["hdbscan_noise_pct_eom_range"] = [
                    float(nz[~leaf_m][col].min()), float(nz[~leaf_m][col].max())] \
                    if (~leaf_m).any() else None
                report["hdbscan_noise_pct_leaf_range"] = [
                    float(nz[leaf_m][col].min()), float(nz[leaf_m][col].max())] \
                    if leaf_m.any() else None
    eom = _eom_density_structure()
    if eom is not None:
        report["eom_density_structure"] = eom
        print(f"[s07g] EOM density structure: "
              + ", ".join(f"{s['setting'].replace('hdbscan_','')}:{s['signal']}"
                          f"(L={s['largest_nonnoise_frac']:.2f},nz={s['noise_pct']:.0f}%)"
                          for s in eom["per_setting"]))

    # --- topology (s07i H0 verdict), if already computed ---------------------
    h0 = None
    ph_path = config.persistent_homology_path(tag)
    if os.path.exists(ph_path):
        h0 = json.load(open(ph_path))
        # F1: only the bridge-corrected s07i (which carries `_with_bridges`) reports a
        # gap_ratio_lumpiness on the REAL barcode. A pre-fix JSON's gap_ratio is the
        # artificial bridge weight (~10x max distance) and must NOT be read as data.
        report["h0_bridge_corrected"] = "gap_ratio_lumpiness_with_bridges" in h0
        report["h0_gap_ratio"] = h0.get("gap_ratio_lumpiness")
        report["h0_n_persistent"] = h0.get("n_persistent_topological_clusters")

    # --- verdict (rule v2, 2026-06-05 — battery-validated signal semantics) ---
    # Signals count only in the direction the synthetic battery showed they are
    # informative (synthetic_validation.py / outputs_synthetic report):
    #   dip      : POSITIVE-ONLY (multimodal ⇒ archipelago). Its absence is NOT
    #              continuum evidence — dip is blind to equal-density modes
    #              (perfect blobs read unimodal).
    #   gap      : DESCRIPTOR ONLY — fires on ANY concentrated manifold, incl. a
    #              true continuum, under BOTH the sphere and fitted-vMF nulls.
    #   H0       : gap_ratio > 1 OR multiple-substantial-components ⇒ archipelago
    #              (true blobs DISCONNECT the kNN graph — the component structure
    #              is the evidence); one giant piece merging continuously ⇒ continuum.
    #   density  : EOM mega-cluster collapse at every mcs ⇒ continuum; EOM
    #              recovering low-noise non-mega structure ⇒ archipelago.
    archipelago_signals, continuum_signals, signal_notes = [], [], []
    if dip_nn is not None and dip_nn.get("dip") is not None:
        if dip_nn["dip"] >= DIP_EFFECT_MULTIMODAL:
            archipelago_signals.append(
                f"dip statistic {dip_nn['dip']:.4f} ≥ {DIP_EFFECT_MULTIMODAL} "
                f"(meaningful multimodality in NN distances)")
        else:
            signal_notes.append(
                f"dip {dip_nn['dip']:.4f} below effect threshold — SILENT, not counted "
                f"(dip is blind to equal-density mode separation; battery 2026-06-05)")
    if gap is not None:
        if (gap.get("null_model") == "manifold" and ensemble_verdict
                and gap_ens is not None and gap_ens["evidence"]):
            nm = gap.get("n_modes_above_flat_max_mean")
            archipelago_signals.append(
                f"mode-persistence gap (V2): Π_rand − Π_flat = {gap['gap']:.5f} "
                f"> s_k {gap['s_k']:.5f} — density MODES on the connected "
                f"manifold (≈{nm:.1f} modes above the flat-null max; "
                f"gap_manifold_null_spec.md V2; positive-only at the "
                f"k={config.REF_K} density scale)")
        elif gap.get("null_model") == "manifold":
            ro = gap.get("readout", "dispersion")
            fired = bool(gap_ens and gap_ens["manifold_fires"])
            signal_notes.append(
                f"manifold-null gap [{ro}] {gap['gap']:.3f} (s_k {gap['s_k']:.3f}); "
                f"fires={fired}"
                + (" — dispersion readout is descriptor-only (failed v1 "
                   "certification; superseded by the modes readout, spec V2)"
                   if ro != "modes" else "")
                + ("" if ensemble_verdict or ro != "modes" else
                   " — NOT counted (pre-certification; enable "
                   "--gap-ensemble-verdict once the V2 battery passes)")
                + ("" if not (ensemble_verdict and ro == "modes") or fired
                   else " — silent, not continuum evidence (positive-only: blind "
                        "below the k-NN density scale)"))
        else:
            signal_notes.append(
                f"gap statistic {gap['gap']:.2f} (null={gap.get('null_model','sphere')}) — "
                f"concentration DESCRIPTOR only, not counted (fires on a true continuum "
                f"under sphere AND vmf nulls; battery 2026-06-05; manifold-null fix: "
                f"gap_manifold_null_spec.md)")
    if h0 is not None and not report.get("h0_bridge_corrected", False):
        signal_notes.append("H0 (s07i) is pre-bridge-fix — re-run s07i to include "
                            "its real-barcode verdict (ignored, F1)")
    elif h0 is not None:
        h0_largest = h0.get("largest_component_fraction")
        report["h0_largest_component_fraction"] = h0_largest
        if h0.get("gap_ratio_lumpiness", 0) > 1.0:
            archipelago_signals.append(f"H0 real-barcode lumpiness gap_ratio "
                                       f"{h0['gap_ratio_lumpiness']:.2f}")
        elif h0_largest is not None and h0_largest < H0_GIANT_COMPONENT_MIN:
            archipelago_signals.append(
                f"H0: kNN graph separates into multiple substantial components "
                f"(largest holds {h0_largest:.1%} < {H0_GIANT_COMPONENT_MIN:.0%})")
        else:
            continuum_signals.append(
                f"H0: one giant component"
                + (f" ({h0_largest:.3%})" if h0_largest is not None else "")
                + f" merging ~continuously (gap_ratio "
                  f"{h0.get('gap_ratio_lumpiness', 0):.3f})")
    if eom is not None:
        if eom["any_structured"]:
            best = min((s for s in eom["per_setting"] if s["signal"] == "structured"),
                       key=lambda s: s["largest_nonnoise_frac"])
            archipelago_signals.append(
                f"EOM recovers density structure ({best['setting']}: "
                f"{best['n_clusters']} clusters, largest {best['largest_nonnoise_frac']:.1%}, "
                f"noise {best['noise_pct']:.0f}%)")
        elif eom["all_collapse"]:
            continuum_signals.append(
                "EOM collapses to mega-clusters at every min_cluster_size "
                "(battery-validated continuum signature — EOM cleanly recovers "
                "true separated blobs)")
        else:
            continuum_signals.append(
                "EOM neither recovers low-noise structure nor cleanly collapses "
                "(fragmented high-noise density regime — density refuses to partition)")
    elif hdb_noise is not None:
        # legacy fallback when only the noise CSV exists (no pointwise parquet)
        (continuum_signals if hdb_noise > 40.0 else archipelago_signals).append(
            f"HDBSCAN blended noise {hdb_noise:.0f}% (LEGACY signal — pointwise "
            f"parquet absent; prefer the EOM-structure signal)")
    if archipelago_signals and not continuum_signals:
        verdict = "archipelago-leaning (clusterable structure present)"
    elif continuum_signals and not archipelago_signals:
        verdict = ("continuum-leaning — report signatures as MODES within a "
                   "gradient; the per-cluster modal-separation + density gate (s07h) "
                   "decides which Leiden communities are defensible signatures")
    elif not archipelago_signals and not continuum_signals:
        verdict = "indeterminate (no informative signals available)"
    else:
        verdict = ("mixed — signals disagree (see archipelago_signals / "
                   "continuum_signals); report signatures as MODES within a gradient "
                   "and rely on the s07h per-cluster gate")
    report["verdict"] = verdict
    report["verdict_rule"] = ("v2 2026-06-05: dip positive-only, gap descriptor-only, "
                              "H0 incl. component structure, density = EOM "
                              "collapse/recovery (synthetic-battery-validated)")
    report["archipelago_signals"] = archipelago_signals
    report["continuum_signals"] = continuum_signals
    report["signal_notes"] = signal_notes

    # the canonical report keeps its name; alternative nulls get a suffix so a
    # vmf-null run never clobbers the published sphere-null report.
    suffix = "" if gap_null == "sphere" else f"_{gap_null}null"
    if gap_null == "manifold" and gap_readout != "modes":
        # V2 (spec): the MODES readout is the manifold-null instrument of record
        # and owns the canonical _manifoldnull name; the demoted v1 dispersion
        # readout (descriptor-only) writes alongside without clobbering it.
        suffix += "_dispersion"
    if gap_null == "manifold" and gap_k and int(gap_k) != config.REF_K:
        # s07k sensitivity axis: non-default density scales never clobber the
        # canonical k=REF_K report.
        suffix += f"_k{int(gap_k)}"
    out = os.path.join(config.OUTPUT_DIR, f"clusterability_report{suffix}.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    md = [
        "# Clusterability report — is the embedding lumpy or a continuum?", "",
        f"- reference space: **{tag}** (variant {config.VARIANT}), all {report['n_points_used']:,} points",
        f"- intrinsic dim (TwoNN, full): **{idim:.1f}** vs representation dim {target_dim} "
        f"(ratio {report['intrinsic_dim_vs_target_ratio']:.3f}) — the manifold is "
        f"~{idim:.0f}-D, so {tag} is {'over-' if idim < target_dim/2 else ''}"
        f"dimensioned",
    ]
    if dip_nn and dip_nn.get("dip") is not None:
        md.append(f"- dip test: **statistic {dip_nn['dip']:.4f}** (effect size; threshold "
                  f"{DIP_EFFECT_MULTIMODAL} for meaningful multimodality), p={dip_nn['pvalue']:.3g} "
                  f"(uninformative at n={report.get('dip_nn_distance_n', 0):,})")
    if gap is not None:
        md.append(f"- gap statistic (Leiden vs tessellation null): {gap['gap']:.3f} "
                  f"(s_k={gap['s_k']:.3f}, K={gap['k']})")
    if h0 is not None:
        _h0corr = " [real-barcode, bridge-corrected]" if report.get("h0_bridge_corrected") \
            else " [PRE-bridge-fix — re-run s07i]"
        md.append(f"- H0 topology (s07i): n_persistent={h0.get('n_persistent_topological_clusters')}, "
                  f"gap_ratio={h0.get('gap_ratio_lumpiness'):.3f}{_h0corr}")
    if hdb_noise is not None:
        md.append(f"- HDBSCAN blended mean noise: {hdb_noise:.1f}% (descriptor only — "
                  f"EOM range {report.get('hdbscan_noise_pct_eom_range')}, leaf range "
                  f"{report.get('hdbscan_noise_pct_leaf_range')}; quote per regime)")
    if eom is not None:
        md.append(f"- EOM density structure: "
                  f"{'recovers structure' if eom['any_structured'] else 'collapses to mega-clusters at every mcs' if eom['all_collapse'] else 'fragmented high-noise'}"
                  f" — per setting: " + ", ".join(
                      f"{s['setting'].replace('hdbscan_', '')}={s['signal']}"
                      for s in eom["per_setting"]))
    md += ["", f"**Verdict: {verdict}**",
           f"- rule: {report['verdict_rule']}",
           f"- archipelago signals: {', '.join(archipelago_signals) or 'none'}",
           f"- continuum signals: {', '.join(continuum_signals) or 'none'}",
           f"- notes (not counted): {'; '.join(signal_notes) or 'none'}", "",
           "> Computed on the FULL dataset (TwoNN reuses s04 kNN; dip on all NN distances). "
           "If continuum-leaning, report signatures as modes within a gradient and rely on "
           "the s07h per-cluster gate."]
    with open(out.replace(".json", ".md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print(f"[s07g] VERDICT: {verdict}")
    print(f"[s07g] wrote {out}")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=None, help="reduction tag (default: active, e.g. native4096)")
    ap.add_argument("--dip-sample", type=int, default=None,
                    help="cap points for the dip test (default: None = FULL data, no subsample)")
    ap.add_argument("--gap-nulls", type=int, default=3,
                    help="# nulls for the gap statistic (0 = skip; heavy)")
    ap.add_argument("--gap-null", default="sphere",
                    choices=("sphere", "vmf", "manifold"),
                    help="gap-statistic null: uniform sphere (legacy; concentration), "
                         "data-fitted single vMF (concentration-matched), or the "
                         "paired uniform-on-MANIFOLD null (density multimodality; "
                         "gap_manifold_null_spec.md — --gap-nulls = paired draws B)")
    ap.add_argument("--gap-readout", default="dispersion",
                    choices=("dispersion", "modes"),
                    help="manifold-null readout: v1 k-means within-dispersion "
                         "(descriptor-only — failed certification on power) or "
                         "V2 density-mode persistence on the kNN graph "
                         "(gap_manifold_null_spec.md V2; the certifiable path)")
    ap.add_argument("--gap-ensemble-verdict", action="store_true",
                    help="count a firing MODES-readout manifold gap as archipelago "
                         "evidence (V2 rule — enable only after the synthetic "
                         "battery certifies the instrument; the dispersion "
                         "readout can never count)")
    ap.add_argument("--gap-k", type=int, default=None,
                    help="density/graph scale for the manifold null (default "
                         "REF_K=100; s07k varies 50/200 — non-default k writes "
                         "a _k<k>-suffixed report)")
    ap.add_argument("--g6", action="store_true",
                    help="G6 preset (D5): PIN the certified verdict instrument "
                         "(--gap-nulls 12 --gap-null manifold --gap-readout modes "
                         "--gap-ensemble-verdict). Raises if a conflicting gap "
                         "flag is also passed — the argparse defaults are the "
                         "retired descriptors and must never carry a G6 verdict.")
    ap.add_argument("--subset-dir", default=os.environ.get("S07G_SUBSET_DIR"),
                    help="exported G6 population dataset dir (v2_dedup/"
                         "export_subsets.py output; env S07G_SUBSET_DIR). "
                         "Verifies the process is routed at that dataset and "
                         "records the subset provenance in the report.")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    if args.g6:
        _defaults = {"gap_nulls": 3, "gap_null": "sphere",
                     "gap_readout": "dispersion", "gap_k": None}
        _certified = {"gap_nulls": 12, "gap_null": "manifold",
                      "gap_readout": "modes", "gap_k": None}
        _conflicts = {k: getattr(args, k) for k in _certified
                      if getattr(args, k) not in (_defaults[k], _certified[k])}
        if _conflicts:
            raise SystemExit(
                f"[s07g] --g6 pins the certified flags {_certified} + "
                f"--gap-ensemble-verdict; conflicting explicit flag(s): "
                f"{_conflicts}. Drop them (or drop --g6 for a non-verdict run).")
        args.gap_nulls = _certified["gap_nulls"]
        args.gap_null = _certified["gap_null"]
        args.gap_readout = _certified["gap_readout"]
        args.gap_ensemble_verdict = True
    run(tag=args.tag, dip_sample=args.dip_sample, gap_nulls=args.gap_nulls,
        seed=args.seed, gap_null=args.gap_null,
        ensemble_verdict=args.gap_ensemble_verdict,
        gap_readout=args.gap_readout, gap_k=args.gap_k,
        g6_mode=args.g6, subset_dir=args.subset_dir)
