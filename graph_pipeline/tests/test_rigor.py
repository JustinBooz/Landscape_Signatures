"""CPU-only unit tests for graph_pipeline/rigor.py (the audit-fix primitives)."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import rigor


# --- BH FDR ----------------------------------------------------------------
def test_bh_matches_known_values():
    # Classic worked example.
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205])
    q = rigor.benjamini_hochberg(p)
    assert q.shape == p.shape
    assert np.all(q >= p - 1e-12)           # q >= p always
    assert np.all(np.diff(q[np.argsort(p)]) >= -1e-12)  # monotone in p-rank
    assert q.max() <= 1.0


def test_bh_all_null_gives_high_q():
    rng = np.random.default_rng(0)
    p = rng.uniform(size=500)
    assert rigor.bh_reject(p, alpha=0.05).sum() <= 5  # ~few false rejects


def test_bh_strong_signal_rejected():
    p = np.concatenate([np.full(10, 1e-6), np.random.default_rng(1).uniform(size=190)])
    rej = rigor.bh_reject(p, alpha=0.05)
    assert rej[:10].all()


# --- empirical p ------------------------------------------------------------
def test_empirical_pvalue_tails_and_floor():
    null = np.arange(100, dtype=float)
    # left tail: smaller is better; observed below everything -> near floor
    assert rigor.empirical_pvalue(null, -1.0, tail="left") == pytest.approx(1 / 101)
    assert rigor.empirical_pvalue(null, 200.0, tail="right") == pytest.approx(1 / 101)
    # observed at median
    p = rigor.empirical_pvalue(null, 50.0, tail="left")
    assert 0.4 < p < 0.6
    assert rigor.pvalue_floor(99) == pytest.approx(0.01)


def test_gpd_tail_falls_back_when_resolved():
    rng = np.random.default_rng(0)
    null = rng.normal(size=5000)
    # observed inside the bulk -> empirical has resolution -> returns empirical
    p = rigor.gpd_tail_pvalue(null, 0.5, tail="right")
    assert p == pytest.approx(rigor.empirical_pvalue(null, 0.5, tail="right"))


def test_gpd_tail_beats_floor_for_extreme():
    rng = np.random.default_rng(0)
    null = rng.normal(size=2000)
    obs = null.max() + 2.0                      # beats every draw
    emp = rigor.empirical_pvalue(null, obs, tail="right")
    gpd = rigor.gpd_tail_pvalue(null, obs, tail="right")
    assert emp == pytest.approx(1 / 2001)
    assert gpd <= emp                            # EVT resolves below the floor


# --- enrichment -------------------------------------------------------------
def test_enrichment_is_one_when_cluster_matches_marginal():
    # marginal 70/30; a cluster that mirrors it has enrichment ~1 and ~ns p.
    marg = {0: 0.7, 1: 0.3}
    labels = np.array([0] * 70 + [1] * 30)
    e = rigor.categorical_enrichment(labels, marg)
    assert e["dominant"] == 0
    assert e["purity"] == pytest.approx(0.7)
    assert e["enrichment"] == pytest.approx(1.0, abs=1e-6)
    assert e["binom_p"] > 0.4                    # not concentrated beyond chance


def test_enrichment_flags_real_concentration():
    marg = {0: 0.5, 1: 0.5}
    labels = np.array([0] * 95 + [1] * 5)        # way more 0 than the 50% baseline
    e = rigor.categorical_enrichment(labels, marg)
    assert e["enrichment"] > 1.5
    assert e["binom_p"] < 1e-6


def test_marginal_and_entropy_gap():
    glob = np.array([0] * 50 + [1] * 50)
    pure = np.array([0] * 40)
    assert rigor.shannon_entropy_bits(glob) == pytest.approx(1.0)
    assert rigor.shannon_entropy_bits(pure) == pytest.approx(0.0)
    assert rigor.normalized_entropy_gap(pure, glob) == pytest.approx(1.0)


# --- stability --------------------------------------------------------------
def test_best_match_jaccard_identity_is_one():
    ref = np.array([0, 0, 1, 1, 2, 2])
    j = rigor.best_match_jaccard(ref, ref.copy())
    assert all(v == pytest.approx(1.0) for v in j.values())


def test_bidirectional_stability_penalizes_merge():
    # ref has two clusters that get merged into one in `other`.
    ref = np.array([0, 0, 0, 1, 1, 1])
    other = np.array([9, 9, 9, 9, 9, 9])         # everything merged
    bd = rigor.bidirectional_stability(ref, other)
    # forward Jaccard for each ref cluster vs the giant = 3/6 = 0.5, and the
    # giant's best ref is a tie -> only one maps back, the other is penalized.
    stabilities = sorted(v["stability"] for v in bd.values())
    assert stabilities[0] < 0.5 + 1e-9
    assert min(v["forward"] for v in bd.values()) == pytest.approx(0.5)


def test_bidirectional_stability_perfect_when_identical():
    ref = np.array([0, 0, 1, 1, 2, 2])
    bd = rigor.bidirectional_stability(ref, ref.copy())
    assert all(v["stability"] == pytest.approx(1.0) for v in bd.values())
    assert all(v["reverse_consistent"] for v in bd.values())


def test_co_association_stability_consensus():
    # three identical labelings -> perfect consensus; one shuffled drops it.
    base = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    labelings = [base, base.copy(), base.copy()]
    idx = np.arange(base.size)
    co = rigor.co_association_stability(labelings, base, idx)
    assert all(v == pytest.approx(1.0) for v in co.values())

    # A labeling that splits cluster 0 reduces its consensus below 1.
    split = base.copy()
    split[0] = 7
    co2 = rigor.co_association_stability([base, base, split], base, idx)
    assert co2[0] < 1.0
    assert co2[1] == pytest.approx(1.0)


# --- s13 spatially-matched null helpers ------------------------------------
def test_spatial_matched_null_detects_excess_purity():
    import pandas as pd
    import s13_negative_controls as s13

    rng = np.random.default_rng(0)
    # Two 10km cells, each with a 50/50 mix of category A/B in the background pool.
    n_per_cell = 2000
    e = np.concatenate([np.full(n_per_cell, 5000.0), np.full(n_per_cell, 25000.0)])
    nth = np.zeros(2 * n_per_cell)
    land = np.array((["A"] * (n_per_cell // 2) + ["B"] * (n_per_cell // 2)) * 2)
    df = pd.DataFrame({"lv95_easting": e, "lv95_northing": nth,
                       "landcover_class": land, "nearest_building_category": "x"})
    cells, codes, pools = s13.build_spatial_pools(df, cell_m=10_000.0)

    # A "cluster" that is PURE A within the same two cells should beat the
    # spatially-matched null (which inherits the 50/50 background) -> small p.
    pure_mask = df["landcover_class"].values == "A"
    p_pure, true_pur = s13.spatial_matched_purity_pvalue(
        cells[pure_mask], codes[pure_mask], pools, rng, n_eval=500, K=200)
    assert true_pur > 0.95
    assert p_pure < 0.05

    # A random subset (inherits the background mix) should NOT beat it -> large p.
    rand = rng.choice(len(df), 800, replace=False)
    p_rand, _ = s13.spatial_matched_purity_pvalue(
        cells[rand], codes[rand], pools, rng, n_eval=500, K=200)
    assert p_rand > 0.2


# --- continuum-vs-archipelago primitives -----------------------------------
def test_twonn_recovers_known_dimension():
    rng = np.random.default_rng(0)
    # 5-dim uniform cube embedded in 20-dim space. TwoNN is known to run ~20% high
    # on bounded uniform supports (edge effects), so accept a ballpark band and
    # require it to track the true dimension monotonically.
    def _id(true_d):
        X = np.zeros((3000, 20))
        X[:, :true_d] = rng.uniform(size=(3000, true_d))
        return rigor.twonn_intrinsic_dimension(X)
    id2, id5, id10 = _id(2), _id(5), _id(10)
    assert 3.5 < id5 < 9.0, id5            # ballpark of 5
    assert id2 < id5 < id10                # monotone in true dimension


def test_twonn_from_neighbor_distances_matches_full_path():
    # full-dataset path (precomputed r1,r2) should agree with the brute-force path
    rng = np.random.default_rng(0)
    X = np.zeros((4000, 12)); X[:, :5] = rng.uniform(size=(4000, 5))
    # brute-force the true 1st/2nd NN distances for all points, then feed them in.
    sq = np.einsum("ij,ij->i", X, X)
    D2 = sq[:, None] + sq[None, :] - 2.0 * (X @ X.T)
    np.fill_diagonal(D2, np.inf)
    two = np.sort(np.partition(D2, 1, axis=1)[:, :2], axis=1)
    idim = rigor.twonn_from_neighbor_distances(np.sqrt(two[:, 0]), np.sqrt(two[:, 1]))
    assert 3.5 < idim < 8.5, idim
    assert np.isfinite(idim)


def test_h0_persistence_separates_blobs():
    rng = np.random.default_rng(0)
    # three tight, well-separated blobs -> 3 components persist past a big gap.
    blobs = np.concatenate([
        rng.normal(loc, 0.02, size=(200, 5))
        for loc in ([0, 0, 0, 0, 0], [10, 0, 0, 0, 0], [0, 10, 0, 0, 0])])
    deaths = rigor.h0_persistence(blobs, metric="euclidean")
    v = rigor.h0_verdict(deaths)
    assert v["n_persistent"] == 3, v
    assert v["gap_ratio"] > 5.0, v   # clear archipelago


def test_h0_verdict_continuum_has_small_gap():
    rng = np.random.default_rng(0)
    # one uniform cloud -> components merge continuously -> small gap_ratio.
    X = rng.uniform(size=(800, 5))
    v = rigor.h0_verdict(rigor.h0_persistence(X, metric="euclidean"))
    assert v["gap_ratio"] < 2.0, v


def test_soft_responsibilities_and_entropy():
    # two antipodal centroids; a point near one -> low entropy; equidistant -> ~1 bit.
    cent = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    z = np.array([[1.0, 0.0], [0.7071, 0.7071]], dtype=np.float32)
    r = rigor.soft_responsibilities(z, cent, temperature=0.1)
    assert r.shape == (2, 2)
    assert np.allclose(r.sum(1), 1.0)
    ent = rigor.assignment_entropy(r)
    assert ent[0] < 0.2          # confidently centroid 0
    assert ent[1] > 0.9          # ambiguous (transition) ~1 bit


# --- s07h density recovery: noise must be excluded, and stay memory-safe -----
def test_density_jaccard_excludes_noise_and_is_memory_safe():
    import s07h_cross_paradigm as s07h

    def bj(ref, h):
        ref = np.asarray(ref); h = np.asarray(h)
        ref_ids, ref_inv = np.unique(ref, return_inverse=True)
        ref_sizes = np.bincount(ref_inv)
        v = s07h._best_jaccard_excluding_noise(ref, ref_inv, ref_ids, ref_sizes, h)
        return dict(zip(ref_ids, v))

    # perfect real match -> 1.0; all-noise cluster -> 0.0 (must NOT match noise)
    r = bj([0, 0, 0, 1, 1, 1], [5, 5, 5, -1, -1, -1])
    assert r[0] == pytest.approx(1.0) and r[1] == pytest.approx(0.0)
    # half the cluster is noise -> Jaccard 0.5 (full ref size in the union)
    assert bj([0, 0, 0, 0], [5, 5, -1, -1])[0] == pytest.approx(0.5)
    # a cluster mapping only to noise -> 0.0
    assert bj([0, 0, 0], [-1, -1, -1])[0] == pytest.approx(0.0)
    # memory safety: 95%-noise at 1M points must not build a huge contingency
    rng = np.random.default_rng(0)
    N = 1_000_000
    ref = rng.integers(0, 157, N)
    h = np.full(N, -1); h[rng.choice(N, N // 20, replace=False)] = rng.integers(0, 30, N // 20)
    out = bj(ref, h)
    assert len(out) == 157 and all(np.isfinite(list(out.values())))


# --- s11c location keys: collapse co-located frames, keep distinct spots --------
def test_location_ids_collapse_colocated_frames():
    import pandas as pd
    import s11c_location_weighted as s11c
    # 3 mapillary_sequence frames within a 50 m cell -> 1 location; a 4th 200 m away
    # -> its own; 2 pano tiles sharing a pano_id -> 1 location regardless of coord.
    pano = pd.Series(["", "", "", "", "P1", "P1"])
    src = pd.Series(["mapillary_sequence"] * 4 + ["mapillary_pano", "mapillary_pano"])
    E = pd.Series([2_600_000.0, 2_600_010.0, 2_600_020.0, 2_600_300.0, 2_700_000.0, 2_700_050.0])
    N = pd.Series([1_200_000.0, 1_200_005.0, 1_200_000.0, 1_200_000.0, 1_250_000.0, 1_250_000.0])
    loc = s11c.location_ids(pano, src, E, N, grid_m=50.0, street_sources=("mapillary_sequence",))
    assert loc[0] == loc[1] == loc[2]        # 3 street frames, same 50 m cell
    assert loc[3] != loc[0]                  # 200 m away -> distinct location
    assert loc[4] == loc[5]                  # same pano_id -> one location
    assert loc[4] != loc[0]                  # pano namespace disjoint from grid
    assert len(set(loc.tolist())) == 3       # exactly 3 distinct locations


# --- soft-mixture paradigm: vMF + diagonal Gaussian EM ----------------------
def _three_sphere_blobs(d=20, n=300, spread=0.12, seed=0):
    """3 well-separated L2-normed blobs on the unit sphere + their true labels."""
    rng = np.random.default_rng(seed)
    centers = np.eye(3, d)                       # orthogonal directions
    Z, y = [], []
    for c in range(3):
        pts = centers[c] + spread * rng.standard_normal((n, d))
        pts /= np.linalg.norm(pts, axis=1, keepdims=True)
        Z.append(pts); y.append(np.full(n, c))
    return np.concatenate(Z), np.concatenate(y)


def _fit_mixture(z, K, family, iters=40, seed=0):
    rng = np.random.default_rng(seed)
    d = z.shape[1]
    mus = z[rng.choice(len(z), K, replace=False)].copy()
    mus /= np.linalg.norm(mus, axis=1, keepdims=True)
    log_w = np.log(np.full(K, 1.0 / K))
    kappas = np.full(K, 20.0)
    var = np.full((K, d), 0.1)
    for _ in range(iters):
        if family == "vmf":
            resp, _ = rigor.vmf_estep(z, mus, kappas, log_w)
            n_k, sum_k = rigor.mixture_mstep_accumulate(resp, z)
            w, mus, kappas = rigor.vmf_mstep_finalize(n_k, sum_k, d)
        else:
            resp, _ = rigor.gmm_diag_estep(z, mus, var, log_w)
            n_k, sum_k, sumsq = rigor.mixture_mstep_accumulate(resp, z, need_sumsq=True)
            w, mus, var = rigor.gmm_diag_mstep_finalize(n_k, sum_k, sumsq)
        log_w = np.log(np.maximum(w, 1e-12))
    return resp


def test_vmf_normalizer_is_finite_across_kappa_at_high_d():
    # The kappa-dependent vMF normalizer must stay finite for both diffuse
    # (kappa << nu) and concentrated (large kappa) components at d=4096.
    out = rigor.log_vmf_normalizer(np.array([1e-2, 1.0, 50.0, 5e3, 1e5]), d=4096)
    assert np.all(np.isfinite(out))


def test_vmf_mixture_recovers_three_modes():
    from sklearn.metrics import adjusted_rand_score
    z, y = _three_sphere_blobs(seed=1)
    resp = _fit_mixture(z, 3, "vmf", seed=2)
    assert adjusted_rand_score(y, resp.argmax(1)) > 0.95
    # core points are confident, and entropy is a valid per-point ambiguity score
    ent = rigor.assignment_entropy(resp)
    assert ent.shape == (z.shape[0],) and np.all(ent >= -1e-9)
    assert resp.max(1).mean() > 0.9


def test_gmm_diag_recovers_three_modes():
    from sklearn.metrics import adjusted_rand_score
    z, y = _three_sphere_blobs(seed=3)
    resp = _fit_mixture(z, 3, "gmm", seed=4)
    assert adjusted_rand_score(y, resp.argmax(1)) > 0.95


# --- full-data H0 from a graph MST ------------------------------------------
def test_h0_barcode_from_mst_sorts_and_drops_nonpositive():
    bc = rigor.h0_barcode_from_mst(np.array([0.0, 5.0, -1.0, 0.1, 2.0]))
    assert np.allclose(bc, [0.1, 2.0, 5.0])


def test_h0_from_knn_graph_mst_separates_blobs():
    import scipy.sparse as sp
    from scipy.sparse.csgraph import minimum_spanning_tree, connected_components
    z, _ = _three_sphere_blobs(d=8, n=80, spread=0.05, seed=5)
    n = z.shape[0]
    # small kNN distance graph (Euclidean), symmetrised — mirrors s09/s07i.
    from scipy.spatial.distance import cdist
    D = cdist(z, z)
    k = 6
    rows = np.repeat(np.arange(n), k)
    cols = np.argsort(D, axis=1)[:, 1:k + 1].ravel()
    M = sp.csr_matrix((D[rows, cols], (rows, cols)), shape=(n, n))
    M = M.maximum(M.T)
    # The 3 tight blobs are disconnected in a small-k graph; bridge them (as s07i
    # does) so the inter-component merges become the long top-of-barcode bars.
    ncc, lbl = connected_components(M, directed=False)
    if ncc > 1:
        big = float(M.data.max()) * 10.0
        reps = [np.flatnonzero(lbl == c)[0] for c in range(ncc)]
        bi = np.array(reps[1:]); bj = np.full(len(bi), reps[0])
        B = sp.csr_matrix((np.full(len(bi) * 2, big), (np.r_[bi, bj], np.r_[bj, bi])),
                          shape=(n, n))
        M = M.maximum(B)
    mst = minimum_spanning_tree(M)
    deaths = rigor.h0_barcode_from_mst(np.asarray(mst.data))
    v = rigor.h0_verdict(deaths)
    # bridged: the 2 inter-blob merges are ~10x the within-blob deaths -> a big
    # relative gap, and exactly 3 components survive past it.
    assert v["gap_ratio"] > 2.0
    assert v["n_persistent"] == 3


# --- second/third intrinsic-dimension estimators (tooling validation) --------
def _knn_dists_bruteforce(X, kmax):
    """Exact ascending kNN distances (excluding self) for small test sets."""
    sq = np.einsum("ij,ij->i", X, X)
    D2 = sq[:, None] + sq[None, :] - 2.0 * (X @ X.T)
    np.fill_diagonal(D2, np.inf)
    np.maximum(D2, 0.0, out=D2)
    part = np.partition(D2, kmax - 1, axis=1)[:, :kmax]
    part.sort(axis=1)
    return np.sqrt(part)


def test_levina_bickel_recovers_known_dimension():
    rng = np.random.default_rng(0)

    def _id(d, n=3000, D=20, k=15):
        X = np.zeros((n, D))
        X[:, :d] = rng.uniform(size=(n, d))
        return rigor.levina_bickel_id(_knn_dists_bruteforce(X, k))

    id2, id5, id10 = _id(2), _id(5), _id(10)
    assert 1.5 < id2 < 3.0, id2
    assert 4.0 < id5 < 6.5, id5
    assert id2 < id5 < id10


def test_levina_bickel_on_sphere_matches_pipeline_geometry():
    # d-dim Gaussian L2-normalized = uniform on S^{d-1} embedded in D dims:
    # true ID = d-1. This is exactly the pipeline's unit-vector geometry.
    rng = np.random.default_rng(1)
    d, D, n = 9, 32, 4000
    B = np.linalg.qr(rng.standard_normal((D, d)))[0]
    X = rng.standard_normal((n, d)) @ B.T
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    est = rigor.levina_bickel_id(_knn_dists_bruteforce(X, 20))
    assert 6.0 < est < 10.5, est        # true 8


def test_levina_bickel_aggregates_and_k_stability():
    rng = np.random.default_rng(2)
    X = np.zeros((3000, 20))
    X[:, :5] = rng.uniform(size=(3000, 5))
    T = _knn_dists_bruteforce(X, 25)
    mk = rigor.levina_bickel_id(T, k=10)
    mk25 = rigor.levina_bickel_id(T, k=25)
    lev = rigor.levina_bickel_id(T, k=10, aggregate="levina")
    assert abs(mk - mk25) / mk < 0.3            # stable in k
    assert abs(mk - lev) / mk < 0.25            # aggregates agree
    # and agrees with TwoNN on the same data (both local nonlinear estimators)
    tn = rigor.twonn_from_neighbor_distances(T[:, 0], T[:, 1])
    assert abs(mk - tn) / tn < 0.45, (mk, tn)


def test_levina_bickel_pointwise_and_input_validation():
    rng = np.random.default_rng(3)
    X = rng.uniform(size=(500, 5))
    T = _knn_dists_bruteforce(X, 10)
    g, pw = rigor.levina_bickel_id(T, return_pointwise=True)
    assert pw.shape[0] == 500 and np.all(pw > 0) and np.isfinite(g)
    with pytest.raises(ValueError):
        rigor.levina_bickel_id(T[:, :2])         # k < 3
    # rows with non-finite entries are dropped, not propagated
    T2 = T.copy()
    T2[0, 3] = np.inf
    g2 = rigor.levina_bickel_id(T2)
    assert np.isfinite(g2)


def test_participation_ratio_exact_cases():
    assert rigor.participation_ratio(np.ones(7)) == pytest.approx(7.0)
    lam = np.array([4.0, 1.0, 1.0])
    assert rigor.participation_ratio(lam) == pytest.approx(36.0 / 18.0)
    assert rigor.participation_ratio(np.array([])) == 0.0
    # isotropic d-dim Gaussian sample covariance -> PR ~ d
    rng = np.random.default_rng(4)
    X = rng.standard_normal((20000, 12))
    lam = np.linalg.eigvalsh(np.cov(X.T))
    assert 10.5 < rigor.participation_ratio(lam) < 12.5


def test_participation_ratio_partial_bounds_bracket_truth():
    rng = np.random.default_rng(5)
    lam_full = np.sort(rng.uniform(0.1, 5.0, size=50))[::-1]
    true_pr = rigor.participation_ratio(lam_full)
    b = rigor.participation_ratio_from_partial_spectrum(lam_full[:10], lam_full.sum())
    assert b["pr_lower"] <= true_pr + 1e-9
    assert b["pr_upper"] >= true_pr - 1e-9
    # full spectrum -> bounds collapse onto the exact PR
    b_full = rigor.participation_ratio_from_partial_spectrum(lam_full, lam_full.sum())
    assert b_full["pr_lower"] == pytest.approx(true_pr)
    assert b_full["pr_upper"] == pytest.approx(true_pr)
    assert b_full["captured_variance_fraction"] == pytest.approx(1.0)


def test_resolution_elasticity_plateau_vs_tessellation():
    res = [0.25, 0.5, 1.0, 2.0, 4.0]
    flat = rigor.resolution_elasticity(res, [12, 12, 12, 12, 13])
    assert flat["slope"] < 0.15                  # plateau: locked onto real lumps
    tess = rigor.resolution_elasticity(res, [25, 50, 100, 200, 400])
    assert tess["slope"] == pytest.approx(1.0, abs=0.05)   # pure tessellation
    real = rigor.resolution_elasticity(res, [43, 71, 116, 215, 353])
    assert 0.5 < real["slope"] < 1.0             # sustained growth, no plateau
    assert flat["min_interval_elasticity"] < real["min_interval_elasticity"]


def test_sample_vmf_concentration_and_uniform_fallback():
    rng_mu = np.zeros(16)
    rng_mu[0] = 1.0
    X = rigor.sample_vmf(rng_mu, kappa=200.0, n=2000, seed=0)
    assert np.allclose(np.linalg.norm(X, axis=1), 1.0, atol=1e-9)
    cos = X @ rng_mu
    assert cos.mean() > 0.9                      # concentrated around mu
    U = rigor.sample_vmf(rng_mu, kappa=0.0, n=2000, seed=1)
    assert abs((U @ rng_mu).mean()) < 0.1        # uniform: no preferred direction
    # vMF samples must have measured ID ~ d-1 (they live on the full sphere)
    est = rigor.levina_bickel_id(_knn_dists_bruteforce(
        rigor.sample_vmf(rng_mu, 50.0, 3000, seed=2), 15))
    assert 10.0 < est < 17.5, est                # true 15


# --- gap statistic ----------------------------------------------------------
def test_gap_statistic_large_for_real_clusters_zero_for_continuum():
    rng = np.random.default_rng(7)
    null = rng.normal(loc=1000.0, scale=30.0, size=50)   # structureless reference Wk
    tight = rigor.gap_statistic(50.0, null)               # W_obs << null -> big gap
    flat = rigor.gap_statistic(1000.0, null)              # W_obs ~ null -> gap ~ 0
    assert tight["gap"] > 1.0
    assert abs(flat["gap"]) < 0.5
    assert tight["s_k"] >= 0.0 and tight["n_null"] == 50


# ---------------------------------------------------------------------------
# Spatial-statistics extension (2026-06-09 prereg) — known-answer tests
# ---------------------------------------------------------------------------

def _grid_field(n_side=60, length=8.0, noise=0.05, seed=0):
    """Smooth sinusoidal field on a grid: strong positive autocorrelation."""
    rng = np.random.default_rng(seed)
    xs, ys = np.meshgrid(np.arange(n_side, dtype=float),
                         np.arange(n_side, dtype=float))
    coords = np.column_stack([xs.ravel(), ys.ravel()])
    v = np.sin(coords[:, 0] / length) + np.cos(coords[:, 1] / length)
    return coords, v + noise * rng.standard_normal(len(v)), rng


def test_morans_i_smooth_vs_shuffled():
    from scipy.spatial import cKDTree
    coords, v, rng = _grid_field()
    nbr = cKDTree(coords).query(coords, k=9)[1][:, 1:]
    smooth = rigor.morans_i(v, nbr, n_perm=49, rng=0)
    vs = v.copy(); rng.shuffle(vs)
    shuf = rigor.morans_i(vs, nbr, n_perm=49, rng=0)
    assert smooth["I"] > 0.6 and smooth["p"] <= 0.05
    assert abs(shuf["I"]) < 0.1
    assert smooth["neff_ar1"] < 0.3 * smooth["n"]   # autocorrelation shrinks n
    assert shuf["neff_ar1"] > 0.7 * shuf["n"]       # shuffled ~ independent


def test_variogram_range_and_neff_blocks():
    coords, v, _ = _grid_field(n_side=80, length=6.0)
    vg = rigor.empirical_variogram(coords, v, n_pairs=300_000, n_lags=25,
                                   min_m=1.0, max_m=80.0, rng=0)
    assert np.isfinite(vg["range_m"]) and 5.0 < vg["range_m"] < 60.0
    nb = rigor.neff_blocks(coords, vg["range_m"])
    assert 1 < nb < len(coords)
    assert rigor.neff_blocks(coords, float("nan")) == len(coords)


def test_block_bootstrap_cells_valid_and_variable():
    rng = np.random.default_rng(0)
    cells = rng.integers(0, 30, size=2000)
    reps = list(rigor.block_bootstrap_cells(cells, n_boot=5, rng=1))
    assert len(reps) == 5
    for ix in reps:
        assert ix.min() >= 0 and ix.max() < 2000
    # cell resampling must produce distinct replicates
    assert len({hash(ix.tobytes()) for ix in reps}) > 1
    ci = rigor.percentile_ci([0.5, 0.6, 0.55, 0.52], alpha=0.1)
    assert ci["lo"] <= ci["median"] <= ci["hi"]


def _cosine_d2(X):
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    s = np.clip(Xn @ Xn.T, -1, 1)
    d2 = (2.0 - 2.0 * s).astype(np.float32)
    np.fill_diagonal(d2, 0.0)
    return d2


def test_permanova_planted_effect_and_null():
    rng = np.random.default_rng(0)
    n, d = 300, 16
    geo = rng.integers(0, 3, size=n)                 # 3 regions, real shift
    centers = rng.standard_normal((3, d)) * 2.0
    X = centers[geo] + rng.standard_normal((n, d))
    noisefac = rng.integers(0, 4, size=n)            # independent nuisance
    d2 = _cosine_d2(X)
    res_geo = rigor.permanova(d2, geo, n_perm=199, rng=0)
    res_nui = rigor.permanova(d2, noisefac, n_perm=199, rng=0)
    assert res_geo["p"] <= 0.01 and res_geo["R2"] > res_nui["R2"]
    assert res_nui["p"] > 0.05
    # restricted permutation keeps the planted effect detectable
    res_strat = rigor.permanova(d2, geo, n_perm=199, strata=noisefac, rng=0)
    assert res_strat["p"] <= 0.01 and res_strat["restricted"]


def test_detection_bracket_logic():
    # separations 1.8..14.1; detected only at the top
    br = rigor.detection_bracket([1.8, 2.6, 4.7, 7.9, 14.1],
                                 [False, False, False, False, True])
    assert br["bracket"] == [7.9, 14.1] and br["monotone"]
    br2 = rigor.detection_bracket([1, 2, 3], [True, False, True])
    assert not br2["monotone"]
    br3 = rigor.detection_bracket([1, 2], [True, True])
    assert br3["missed_max_separation"] is None


def _ball(n, d, rng):
    g = rng.standard_normal((n, d))
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    return g * (rng.random(n) ** (1.0 / d))[:, None]


def test_eckmann_ruelle_ceiling_monotone():
    assert rigor.eckmann_ruelle_ceiling(10_000) < rigor.eckmann_ruelle_ceiling(7_000_000)
    assert abs(rigor.eckmann_ruelle_ceiling(7_215_142) - 2 * np.log10(7_215_142)) < 1e-9


def test_fisher_separability_recovers_dimension():
    rng = np.random.default_rng(0)
    for d in (5, 10):
        X = rng.standard_normal((3000, d))           # gaussian R^d -> sphere S^{d-1}
        est = rigor.fisher_separability(X, n_sample=1500, n_repeats=3, rng=1)["d"]
        assert est is not None and abs(est - d) / d < 0.30, (d, est)


def test_ph_dimension_recovers_low_dimension():
    rng = np.random.default_rng(0)
    for d in (2, 3, 5):
        X = rng.random((4000, d))                     # uniform cube R^d
        est = rigor.ph_dimension(X, n_repeats=4, max_size=1600, rng=2)["d"]
        assert est is not None and abs(est - d) / d < 0.25, (d, est)


def test_danco_inverts_high_dim_bias_vs_levina_bickel():
    # On a true 20-ball at n~10^4 the neighbour-MLE (LB) underestimates; DANCo's
    # matched-n calibration must climb back toward 20 and beat LB.
    rng = np.random.default_rng(0)
    X = _ball(8000, 20, rng)
    dc = rigor.danco(X, k=10, n_sample=2000, n_ref=1200, rng=3)
    assert dc["d"] is not None
    assert dc["d"] >= 16 and dc["d"] <= 26, dc                 # recovers ~20
    assert dc["d"] > dc["d_norm_biased"], dc                   # corrects upward
    # low-d sanity: recovers ~6 on a 6-ball
    d6 = rigor.danco(_ball(6000, 6, rng), k=10, n_sample=2000, n_ref=1200, rng=4)["d"]
    assert d6 is not None and abs(d6 - 6) <= 2, d6


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
