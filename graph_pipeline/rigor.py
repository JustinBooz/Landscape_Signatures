"""
Shared, unit-tested statistical primitives for the validation / falsification
stages.
================================================================================
These functions exist so the rigor fixes from the 2026-05-31 methodological audit
live in ONE tested place rather than being re-implemented (subtly differently) in
each step. They are pure (no IO, no globals) and CPU-cheap, and are covered by
``tests/test_rigor.py``.

Contents
--------
- ``benjamini_hochberg`` / ``bh_reject``     : FDR control across the many clusters.
- ``empirical_pvalue``                       : one-sided permutation p with the
                                               correct (N+1) flooring + a clear
                                               report of the achievable floor.
- ``gpd_tail_pvalue``                         : optional EVT tail estimate for
                                               size-bins with too few null draws
                                               to reach a small p empirically.
- ``categorical_enrichment``                  : observed-vs-marginal enrichment +
                                               a one-sided binomial tail, the
                                               missing baseline for STL/geodata
                                               "purity" (raw purity alone is not
                                               evidence — see audit item 3/12).
- ``adjusted_mutual_information_labels``       : AMI between a clustering and an
                                               external categorical label, a
                                               chance-corrected global alignment.
- ``contingency``                             : ref x other co-occurrence counts.
- ``best_match_jaccard`` / ``bidirectional_stability``
                                               : per-cluster stability that
                                               penalizes BOTH splits and merges.
- ``co_association_stability``                : consensus (co-clustering) stability
                                               across a whole grid of labelings,
                                               sampled (no N^2 over 7.2M).
"""

from __future__ import annotations

import numpy as np


def _as_categorical(labels):
    """Return an array safe for np.unique/sorting. Object/mixed arrays (e.g. a
    nuisance column with strings + float NaN) are coerced to unicode strings so
    sorting never hits 'str < float'. Numeric/typed arrays pass through unchanged
    (so integer STL labels stay integers and downstream int() casts still work)."""
    a = np.asarray(labels)
    if a.dtype.kind == "O":
        return a.astype(str)
    return a


# ---------------------------------------------------------------------------
# Multiple-comparisons control (audit item 4)
# ---------------------------------------------------------------------------
def benjamini_hochberg(pvalues: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR-adjusted q-values for an array of p-values.

    Returns q-values aligned to the input order, each clipped to <= 1 and made
    monotone non-decreasing in the p-value rank (the standard BH step-up). With
    157 clusters each tested at alpha, the family-wise false-discovery rate is
    otherwise uncontrolled; compare these q-values to the target FDR, not the raw
    p to alpha.
    """
    p = np.asarray(pvalues, dtype=np.float64)
    n = p.size
    if n == 0:
        return p.copy()
    order = np.argsort(p)
    ranked = p[order]
    ranks = np.arange(1, n + 1)
    q_ranked = ranked * n / ranks
    # enforce monotonicity from the largest p downward
    q_ranked = np.minimum.accumulate(q_ranked[::-1])[::-1]
    q = np.empty_like(q_ranked)
    q[order] = np.clip(q_ranked, 0.0, 1.0)
    return q


def bh_reject(pvalues: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """Boolean mask of hypotheses rejected at FDR <= ``alpha`` (BH)."""
    return benjamini_hochberg(pvalues) <= alpha


# ---------------------------------------------------------------------------
# Empirical p-values (audit items 13/15)
# ---------------------------------------------------------------------------
def empirical_pvalue(null: np.ndarray, observed: float, tail: str = "left") -> float:
    """One-sided empirical p with the (#extreme + 1) / (N + 1) pseudo-count.

    ``tail='left'``  -> p = P(null <= observed)  (use when *smaller is better*,
                        e.g. spatial dispersion).
    ``tail='right'`` -> p = P(null >= observed)  (use when *larger is better*,
                        e.g. purity / enrichment).

    The smallest achievable p is 1/(N+1); see ``pvalue_floor``. If you need to
    resolve below that with too few draws, use ``gpd_tail_pvalue``.
    """
    null = np.asarray(null, dtype=np.float64)
    n = null.size
    if n == 0:
        return 1.0
    if tail == "left":
        extreme = np.count_nonzero(null <= observed)
    elif tail == "right":
        extreme = np.count_nonzero(null >= observed)
    else:
        raise ValueError("tail must be 'left' or 'right'")
    return (extreme + 1) / (n + 1)


def pvalue_floor(n_null: int) -> float:
    """Smallest p the empirical estimator can return for ``n_null`` draws."""
    return 1.0 / (n_null + 1) if n_null >= 0 else 1.0


def gpd_tail_pvalue(null: np.ndarray, observed: float, tail: str = "right",
                    n_exceed: int = 250) -> float:
    """Peaks-over-threshold (Generalized Pareto) tail p for extreme observations.

    When the empirical p hits its 1/(N+1) floor (the observed value beats every
    null draw), fitting a GPD to the null tail gives a smooth, sub-floor estimate
    instead of reporting the floor. Falls back to the empirical p if the tail fit
    is degenerate. ``n_exceed`` controls how many of the most-extreme null draws
    define the tail.
    """
    from scipy import stats

    null = np.asarray(null, dtype=np.float64)
    n = null.size
    emp = empirical_pvalue(null, observed, tail=tail)
    if n < max(50, n_exceed) or emp > 1.0 / (n + 1):
        return emp  # plenty of resolution, or not on the floor: trust empirical
    # Work in a "larger is more extreme" orientation.
    x = null if tail == "right" else -null
    obs = observed if tail == "right" else -observed
    n_exceed = min(n_exceed, n // 2)
    thresh = np.partition(x, n - n_exceed)[n - n_exceed]
    exceed = x[x > thresh] - thresh
    if exceed.size < 20 or obs <= thresh:
        return emp
    try:
        shape, _loc, scale = stats.genpareto.fit(exceed, floc=0.0)
        tail_frac = exceed.size / n
        p = tail_frac * stats.genpareto.sf(obs - thresh, shape, loc=0.0, scale=scale)
        return float(min(max(p, 0.0), emp))
    except Exception:
        return emp


# ---------------------------------------------------------------------------
# External-label enrichment & alignment (audit items 3/12)
# ---------------------------------------------------------------------------
def categorical_enrichment(member_labels: np.ndarray,
                           global_marginal: dict) -> dict:
    """Dominant-category enrichment of a cluster vs. the dataset marginal.

    Raw "purity" (fraction in the dominant class) is not evidence: a random
    cluster inherits the dataset's class marginal, so a class that covers 40% of
    coverage yields ~40% purity for free. This returns:

      - ``dominant``         : the dominant class id
      - ``purity``           : observed fraction in the dominant class
      - ``expected_purity``  : that class's global marginal probability
      - ``enrichment``       : purity / expected_purity   (1.0 == no signal)
      - ``log2_enrichment``  : log2 of the above
      - ``binom_p``          : one-sided P(Binomial(n, p_expected) >= observed
                               count) — the chance a random size-n draw is at
                               least this concentrated in that class.

    ``global_marginal`` maps class id -> probability over the whole dataset.
    """
    from scipy import stats

    labels = _as_categorical(member_labels)
    n = labels.size
    if n == 0:
        return {"dominant": None, "purity": 0.0, "expected_purity": 0.0,
                "enrichment": 0.0, "log2_enrichment": float("-inf"), "binom_p": 1.0}
    vals, counts = np.unique(labels, return_counts=True)
    top = int(np.argmax(counts))
    dominant = vals[top]
    obs_count = int(counts[top])
    purity = obs_count / n
    # type-robust marginal lookup (keys may be str, int, or numpy scalar)
    p_exp = global_marginal.get(dominant)
    if p_exp is None:
        for key in (str(dominant), _maybe_int(dominant)):
            if key is not None and key in global_marginal:
                p_exp = global_marginal[key]; break
    p_exp = float(p_exp) if p_exp is not None else 1e-12
    p_exp = max(p_exp, 1e-12)
    enr = purity / p_exp
    binom_p = float(stats.binomtest(obs_count, n, p_exp, alternative="greater").pvalue)
    return {
        "dominant": dominant,
        "purity": purity,
        "expected_purity": p_exp,
        "enrichment": enr,
        "log2_enrichment": float(np.log2(max(enr, 1e-12))),
        "binom_p": binom_p,
    }


def _maybe_int(x):
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def marginal_distribution(labels: np.ndarray) -> dict:
    """Global class -> probability map (the coverage marginal)."""
    labels = _as_categorical(labels)
    vals, counts = np.unique(labels, return_counts=True)
    total = counts.sum()
    return {v: c / total for v, c in zip(vals, counts)}


def shannon_entropy_bits(labels: np.ndarray) -> float:
    """Shannon entropy (bits) of a categorical array."""
    labels = _as_categorical(labels)
    if labels.size == 0:
        return 0.0
    _, counts = np.unique(labels, return_counts=True)
    p = counts / counts.sum()
    return float(-np.sum(p * np.log2(p)))


def normalized_entropy_gap(member_labels: np.ndarray,
                           global_labels: np.ndarray) -> float:
    """Global entropy minus cluster entropy (bits). > 0 means the cluster is more
    concentrated than the dataset as a whole; reports purity *relative to the
    coverage baseline* instead of in absolute terms."""
    return shannon_entropy_bits(global_labels) - shannon_entropy_bits(member_labels)


# ---------------------------------------------------------------------------
# Per-cluster stability that penalizes splits AND merges (audit item 10)
# ---------------------------------------------------------------------------
def best_match_jaccard(ref_labels: np.ndarray, other_labels: np.ndarray) -> dict:
    """For each ref cluster, the best Jaccard against any cluster in ``other``.

    Jaccard is symmetric per pair, so this already penalizes merges (the union
    grows when the matched partner is much bigger) and splits (the intersection
    shrinks). Returned as {ref_cluster_id: best_jaccard}.
    """
    ref = np.asarray(ref_labels)
    oth = np.asarray(other_labels)
    ref_ids, ref_inv = np.unique(ref, return_inverse=True)
    oth_ids, oth_inv = np.unique(oth, return_inverse=True)
    # contingency via bincount on a flattened pair index
    n_oth = oth_ids.size
    pair = ref_inv.astype(np.int64) * n_oth + oth_inv
    counts = np.bincount(pair, minlength=ref_ids.size * n_oth).reshape(ref_ids.size, n_oth)
    ref_sizes = counts.sum(axis=1)
    oth_sizes = counts.sum(axis=0)
    out = {}
    for i, rid in enumerate(ref_ids):
        inter = counts[i]
        union = ref_sizes[i] + oth_sizes - inter
        with np.errstate(divide="ignore", invalid="ignore"):
            j = np.where(union > 0, inter / union, 0.0)
        out[rid] = float(j.max()) if j.size else 0.0
    return out


def bidirectional_stability(ref_labels: np.ndarray, other_labels: np.ndarray) -> dict:
    """Stronger per-cluster stability: best forward Jaccard, AND a check that the
    matched partner maps back to the same ref cluster.

    For each ref cluster c we find its best partner p*. We then ask whether p*'s
    own best ref match is c. If yes, c is stably preserved; if not, c is being
    absorbed/merged and we down-weight by the reverse Jaccard. The returned
    ``stability`` = forward_jaccard * (reverse maps back ? 1 : reverse_jaccard),
    so both fragmentation (low forward) and merging (reverse mismatch) reduce it.
    Returns {ref_id: {"forward": .., "reverse_consistent": bool, "stability": ..}}.
    """
    ref = np.asarray(ref_labels)
    oth = np.asarray(other_labels)
    ref_ids, ref_inv = np.unique(ref, return_inverse=True)
    oth_ids, oth_inv = np.unique(oth, return_inverse=True)
    n_oth = oth_ids.size
    counts = np.bincount(ref_inv.astype(np.int64) * n_oth + oth_inv,
                         minlength=ref_ids.size * n_oth).reshape(ref_ids.size, n_oth)
    ref_sizes = counts.sum(axis=1)
    oth_sizes = counts.sum(axis=0)
    union = ref_sizes[:, None] + oth_sizes[None, :] - counts
    with np.errstate(divide="ignore", invalid="ignore"):
        jac = np.where(union > 0, counts / union, 0.0)
    fwd_partner = jac.argmax(axis=1)          # best other-cluster per ref
    rev_partner = jac.argmax(axis=0)          # best ref per other-cluster
    out = {}
    for i, rid in enumerate(ref_ids):
        p = fwd_partner[i]
        forward = float(jac[i, p])
        maps_back = bool(rev_partner[p] == i)
        stability = forward if maps_back else forward * float(jac[i, p])
        out[rid] = {"forward": forward, "reverse_consistent": maps_back,
                    "stability": stability}
    return out


# ---------------------------------------------------------------------------
# Consensus / co-association stability across a grid (audit item 11)
# ---------------------------------------------------------------------------
def co_association_stability(labelings: list[np.ndarray], ref_labels: np.ndarray,
                             sample_idx: np.ndarray) -> dict:
    """Per-ref-cluster consensus stability over a whole grid of labelings.

    For a sampled set of points, two points "co-cluster" in a labeling if they
    share a label. A ref cluster's consensus stability is the mean co-association
    (fraction of grid labelings in which they co-cluster) over all sampled member
    pairs of that cluster. 1.0 means the cluster's members always travel together
    across the grid; low means the "cluster" is an artifact of one configuration.

    Only the sampled points enter the O(m^2) pair computation, so this respects
    the no-dense-N^2 constraint (choose ``sample_idx`` with <= ~2000 per cluster
    upstream).
    """
    ref = np.asarray(ref_labels)[sample_idx]
    L = np.stack([np.asarray(l)[sample_idx] for l in labelings], axis=0)  # (R, m)
    R = L.shape[0]
    out = {}
    for rid in np.unique(ref):
        members = np.nonzero(ref == rid)[0]
        if members.size < 2:
            out[rid] = 1.0
            continue
        sub = L[:, members]                      # (R, mc)
        # co-association per labeling: fraction of member pairs sharing a label.
        # Compute per labeling via group sizes (sum of C(size,2)) / C(mc,2).
        mc = members.size
        denom = mc * (mc - 1) / 2.0
        per_run = np.empty(R)
        for r in range(R):
            _, cnt = np.unique(sub[r], return_counts=True)
            per_run[r] = (cnt * (cnt - 1) / 2.0).sum() / denom
        out[rid] = float(per_run.mean())
    return out


# ---------------------------------------------------------------------------
# Continuum-vs-archipelago primitives (cross-paradigm triangulation, 2026-06-01)
# ---------------------------------------------------------------------------
def _twonn_fit(mu: np.ndarray, discard_fraction: float) -> float:
    """TwoNN regression: slope of -log(1-F(mu)) on log(mu) through the origin."""
    mu = np.sort(np.asarray(mu, dtype=np.float64))
    keep = max(2, int(len(mu) * (1.0 - discard_fraction)))
    mu = mu[:keep]
    F = np.arange(1, len(mu) + 1) / len(mu)
    x = np.log(mu)
    y = -np.log(1.0 - F + 1e-12)
    return float(np.sum(x * y) / np.sum(x * x))


def twonn_from_neighbor_distances(r1: np.ndarray, r2: np.ndarray,
                                  discard_fraction: float = 0.1) -> float:
    """TwoNN intrinsic dimension from PRECOMPUTED 1st/2nd nearest-neighbor distances.

    This is the full-dataset path: pass the 1st- and 2nd-NN distances for every
    point (e.g. from the kNN the pipeline already computed in s04), and TwoNN is
    estimated on ALL points with no subsampling. r1/r2 may be Euclidean distances
    or any monotone-in-distance quantity for which the ratio is meaningful.
    """
    r1 = np.asarray(r1, dtype=np.float64)
    r2 = np.asarray(r2, dtype=np.float64)
    ok = r1 > 0
    return _twonn_fit(r2[ok] / r1[ok], discard_fraction)


def twonn_intrinsic_dimension(X: np.ndarray, discard_fraction: float = 0.1,
                              max_points: int = 5000, seed: int = 0) -> float:
    """TwoNN intrinsic-dimension estimate (Facco et al. 2017) from raw points.

    Convenience path when neighbor distances are NOT precomputed: finds the two
    nearest neighbors by BRUTE FORCE via the (||a||^2+||b||^2-2a.b) dot-product
    trick (KD-trees degenerate above ~20 dims). Bounds the O(n^2) distance matrix
    to ``max_points``. PREFER ``twonn_from_neighbor_distances`` on the full dataset
    when a kNN already exists (s04) — that needs no subsampling at all.
    """
    X = np.ascontiguousarray(X, dtype=np.float64)
    n = X.shape[0]
    if n > max_points:
        rng = np.random.default_rng(seed)
        X = X[np.sort(rng.choice(n, max_points, replace=False))]
    sq = np.einsum("ij,ij->i", X, X)
    D2 = sq[:, None] + sq[None, :] - 2.0 * (X @ X.T)
    np.fill_diagonal(D2, np.inf)
    np.maximum(D2, 0.0, out=D2)
    two = np.sort(np.partition(D2, 1, axis=1)[:, :2], axis=1)
    return twonn_from_neighbor_distances(np.sqrt(two[:, 0]), np.sqrt(two[:, 1]),
                                         discard_fraction)


# ---------------------------------------------------------------------------
# Additional intrinsic-dimension estimators (tooling validation, 2026-06-05)
# ---------------------------------------------------------------------------
# TwoNN alone is one method; a headline "ID ~ 13" needs a second, independent
# estimator family to rule out a one-method artifact. Levina-Bickel is the
# standard kNN-likelihood estimator (local, nonlinear — apples-to-apples with
# TwoNN); the participation ratio is the LINEAR (global covariance) dimension,
# expected to sit well ABOVE the nonlinear ID on a curved manifold — reported
# as the linear upper envelope, not as a contradiction.

def levina_bickel_id(neighbor_dists: np.ndarray, k: int = None,
                     aggregate: str = "mackay", return_pointwise: bool = False):
    """Levina-Bickel (NIPS 2004) MLE of intrinsic dimension from kNN distances.

    ``neighbor_dists``: (n, >=k) ASCENDING positive distances to each point's
    nearest neighbors, with self/near-duplicate distances already removed
    (apply the same masking as the TwoNN path upstream — near-duplicate r1
    contamination inflates log(T_k/T_1) exactly as it explodes the TwoNN ratio).
    Rows with any non-finite or non-positive entry in the first k columns are
    dropped.

    Per-point MLE conditioned on T_k:  m_k(x) = [ (1/(k-1)) * sum_{j<k}
    ln(T_k(x)/T_j(x)) ]^{-1}.

    ``aggregate``:
      - "mackay" (default): MacKay & Ghahramani (2005) correction — average the
        INVERSES (pool the log-ratio sums) and invert once. Unbiased under the
        local-Poisson model (E[sum_j ln(T_k/T_j)] = (k-1)/m exactly); the plain
        mean of the heavy-tailed per-point m's is biased upward.
      - "levina": the original average of per-point m's, with the (k-2)/(k-1)
        unbiasing factor (E[m_hat] = m*(k-1)/(k-2)). Kept for cross-checking.
    """
    T = np.asarray(neighbor_dists, dtype=np.float64)
    if T.ndim != 2:
        raise ValueError("neighbor_dists must be 2-D (n, >=k), ascending per row")
    k = T.shape[1] if k is None else int(k)
    if k < 3:
        raise ValueError("Levina-Bickel needs k >= 3")
    T = T[:, :k]
    ok = np.all(np.isfinite(T), axis=1) & (T[:, 0] > 0)
    T = T[ok]
    if T.shape[0] == 0:
        return (float("nan"), np.empty(0)) if return_pointwise else float("nan")
    logT = np.log(T)
    # per-point U = sum_{j=1}^{k-1} ln(T_k / T_j)  (>= 0 by the ascending order)
    U = (k - 1) * logT[:, -1] - logT[:, :-1].sum(axis=1)
    U = np.maximum(U, 1e-12)              # guard exact ties
    pointwise = (k - 1) / U               # per-point m_k(x)
    if aggregate == "mackay":
        global_id = float(1.0 / np.mean(U / (k - 1)))
    elif aggregate == "levina":
        global_id = float(np.mean(pointwise) * (k - 2) / (k - 1))
    else:
        raise ValueError("aggregate must be 'mackay' or 'levina'")
    if return_pointwise:
        return global_id, pointwise
    return global_id


def participation_ratio(eigenvalues: np.ndarray) -> float:
    """Participation ratio PR = (sum lam)^2 / sum(lam^2) of a covariance spectrum.

    The effective number of LINEAR directions carrying variance: PR = d for an
    isotropic d-dim Gaussian, ~1 for a single dominant direction. A GLOBAL,
    linear notion — on a curved manifold PR >> the local nonlinear ID (curvature
    spreads variance over many linear directions), so read it as the linear
    envelope, not as a competing estimate of the manifold dimension.
    """
    lam = np.asarray(eigenvalues, dtype=np.float64)
    lam = lam[np.isfinite(lam) & (lam > 0)]
    if lam.size == 0:
        return 0.0
    return float(lam.sum() ** 2 / np.sum(lam ** 2))


def participation_ratio_from_partial_spectrum(top_eigenvalues: np.ndarray,
                                              total_variance: float) -> dict:
    """PR bounds when only the TOP of the spectrum is known (e.g. a 1024-component
    incremental PCA of 4096-D data) but the exact total variance is known
    independently (for L2-normed rows, trace(Cov) = 1 - ||mean||^2 exactly).

    Every unseen tail eigenvalue lies in (0, lam_min_top], and the tail mass is
    total - sum(top), so sum(lam_tail^2) is in [~0, tail_mass * lam_min_top]:
      pr_upper = total^2 / sumsq_top                      (tail as dust)
      pr_lower = total^2 / (sumsq_top + tail_mass * lam_min_top)
    Returns the bounds + the captured-variance fraction; bounds are tight when
    the top spectrum captures most of the variance.
    """
    lam = np.sort(np.asarray(top_eigenvalues, dtype=np.float64))[::-1]
    lam = lam[np.isfinite(lam) & (lam > 0)]
    total = float(total_variance)
    if lam.size == 0 or total <= 0:
        return {"pr_lower": float("nan"), "pr_upper": float("nan"),
                "captured_variance_fraction": 0.0}
    s1 = float(lam.sum())
    s2 = float(np.sum(lam ** 2))
    total = max(total, s1)                # exact total can't be below the seen sum
    tail = total - s1
    return {
        "pr_lower": total ** 2 / (s2 + tail * float(lam[-1])),
        "pr_upper": total ** 2 / s2,
        "captured_variance_fraction": s1 / total,
        "n_components_seen": int(lam.size),
    }


def resolution_elasticity(resolutions, n_clusters) -> dict:
    """How the cluster count scales with Leiden resolution: per-interval and
    overall d(log K)/d(log res).

    An archipelago with K_true well-separated communities shows a PLATEAU
    (elasticity ~ 0 across a band of resolutions — the partition locks onto the
    real lumps); a continuum tessellates, so K grows smoothly with resolution
    (sustained positive elasticity, ~0.5-1) with no plateau. Returns the raw
    numbers; the caller interprets (no verdict baked in).
    """
    res = np.asarray(resolutions, dtype=np.float64)
    K = np.asarray(n_clusters, dtype=np.float64)
    order = np.argsort(res)
    res, K = res[order], K[order]
    ok = (res > 0) & (K > 0)
    res, K = res[ok], K[ok]
    if res.size < 2:
        return {"per_interval": [], "slope": float("nan"),
                "min_interval_elasticity": float("nan")}
    lr, lK = np.log(res), np.log(K)
    per = list(np.diff(lK) / np.diff(lr))
    slope = float(np.polyfit(lr, lK, 1)[0])
    return {"per_interval": [float(e) for e in per], "slope": slope,
            "min_interval_elasticity": float(np.min(per))}


def sample_vmf(mu: np.ndarray, kappa: float, n: int, seed: int = 0) -> np.ndarray:
    """Draw n samples from a von Mises-Fisher distribution on S^{d-1} (Wood 1994).

    Used for the DATA-MATCHED gap-statistic null: a single vMF fitted to the data
    preserves its concentration on the sphere while destroying any multi-modal
    structure — unlike the uniform-on-sphere null, which any concentrated dataset
    (even a pure continuum) beats trivially. kappa <= 0 falls back to uniform.
    """
    rng = np.random.default_rng(seed)
    mu = np.asarray(mu, dtype=np.float64)
    d = mu.size
    mu = mu / max(np.linalg.norm(mu), 1e-12)
    if kappa <= 0:
        X = rng.standard_normal((n, d))
        return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    # Wood's rejection sampler for the cosine w = <x, mu>
    b = (-2.0 * kappa + np.sqrt(4.0 * kappa ** 2 + (d - 1.0) ** 2)) / (d - 1.0)
    x0 = (1.0 - b) / (1.0 + b)
    c = kappa * x0 + (d - 1.0) * np.log(1.0 - x0 ** 2)
    w = np.empty(n)
    filled = 0
    while filled < n:
        m = n - filled
        Z = rng.beta((d - 1.0) / 2.0, (d - 1.0) / 2.0, size=m)
        W = (1.0 - (1.0 + b) * Z) / (1.0 - (1.0 - b) * Z)
        U = rng.uniform(size=m)
        acc = kappa * W + (d - 1.0) * np.log(1.0 - x0 * W) - c >= np.log(U)
        nacc = int(acc.sum())
        w[filled:filled + nacc] = W[acc]
        filled += nacc
    # tangent direction uniform in the orthogonal complement of mu
    V = rng.standard_normal((n, d))
    V -= np.outer(V @ mu, mu)
    V /= np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
    X = w[:, None] * mu[None, :] + np.sqrt(np.maximum(1.0 - w ** 2, 0.0))[:, None] * V
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def h0_persistence(X: np.ndarray, metric: str = "cosine") -> np.ndarray:
    """H0 persistence barcode of the Vietoris-Rips filtration, via single-linkage.

    The single-linkage dendrogram's merge heights ARE the death times of the H0
    (connected-component) features (all births = 0), so this is the exact H0
    barcode with no TDA dependency. Returns sorted death times (length n-1). The
    one component that never dies (persistence = inf) is omitted.

    O(n^2) memory in the pairwise distance — subsample (cap ~8k) before calling.
    (s07i uses the full-data MST path instead; this pdist path is diagnostic only.)
    """
    from scipy.cluster.hierarchy import linkage
    from scipy.spatial.distance import pdist

    X = np.ascontiguousarray(X, dtype=np.float64)
    D = pdist(X, metric=metric)
    Z = linkage(D, method="single")
    return np.sort(Z[:, 2])


def h0_verdict(deaths: np.ndarray) -> dict:
    """Summarize an H0 barcode into a continuum-vs-archipelago verdict.

    The largest *relative* gap between consecutive death times marks the scale at
    which well-separated components merge. ``n_persistent`` = number of components
    that survive past that gap (a parameter-free 'topological cluster count').
    ``gap_ratio`` (largest gap / median death) is the lumpiness signal: a big gap
    ⇒ archipelago (distinct lumps); gap ~ 0 ⇒ components merge continuously ⇒ the
    space is more continuum than clusters.
    """
    deaths = np.asarray(deaths, dtype=np.float64)
    deaths = deaths[np.isfinite(deaths)]
    if deaths.size < 2:
        return {"n_persistent": 1, "gap_ratio": 0.0, "merge_scale": float("nan")}
    gaps = np.diff(deaths)
    j = int(np.argmax(gaps))
    med = float(np.median(deaths)) or 1e-12
    # components surviving past the gap = points whose death is above the split.
    n_persistent = int(np.sum(deaths > deaths[j]) + 1)
    return {
        "n_persistent": n_persistent,
        "gap_ratio": float(gaps[j] / med),
        "merge_scale": float(deaths[j]),
        "max_gap": float(gaps[j]),
    }


def dip_test_pvalue(values: np.ndarray):
    """Hartigan dip test of unimodality (needs the optional ``diptest`` package).

    Returns {dip, pvalue} or None if the dependency is missing. Small p ⇒ reject
    unimodality ⇒ multimodal (clusterable) structure in this 1-D projection.
    """
    try:
        import diptest
    except Exception:
        return None
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size < 4:
        return None
    dip, p = diptest.diptest(v)
    return {"dip": float(dip), "pvalue": float(p)}


def soft_responsibilities(z: np.ndarray, centroids: np.ndarray,
                          temperature: float = 0.1) -> np.ndarray:
    """Softmax(cosine(z, centroids) / temperature) — vMF-like soft assignment.

    For L2-normed embeddings and L2-normed cluster centroids this is a principled
    soft membership (a fixed-center von Mises-Fisher posterior up to temperature).
    Returns (n, k) responsibilities; per-point entropy of these measures ambiguity
    (a high-entropy point sits in a transition zone, not a clustering failure).
    """
    z = np.ascontiguousarray(z, dtype=np.float32)
    c = np.ascontiguousarray(centroids, dtype=np.float32)
    sims = (z @ c.T) / max(temperature, 1e-6)
    sims -= sims.max(axis=1, keepdims=True)
    e = np.exp(sims)
    return e / e.sum(axis=1, keepdims=True)


def assignment_entropy(resp: np.ndarray) -> np.ndarray:
    """Per-row Shannon entropy (bits) of a responsibility matrix."""
    r = np.clip(np.asarray(resp, dtype=np.float64), 1e-12, 1.0)
    return -np.sum(r * np.log2(r), axis=1)


# ---------------------------------------------------------------------------
# Soft / probabilistic mixture paradigm (vMF + diagonal Gaussian)  (2026-06-03)
# ---------------------------------------------------------------------------
# A CO-EQUAL clustering paradigm alongside Leiden (graph), HDBSCAN (density) and
# spherical k-means (centroid). Unlike all of those it returns membership
# PROBABILITIES, so it is the only paradigm that can REPRESENT transitions /
# perceptual ambiguity (a 0.5/0.5 point is a measured gradient, not a failure).
# These are the pure E-/M-step kernels; the pipeline step (s09c) drives full-data,
# chunked EM over the raw memmap with them (no subset fit, independent of Leiden).
#
# Numerics: the vMF normalizer log C_d(kappa) involves a high-order modified
# Bessel I_nu(kappa) (nu = d/2 - 1, e.g. 2047 at d=4096). It is evaluated in log
# space via scipy's exponentially-scaled ``ive`` (stable for large kappa) with a
# small-argument series fallback (stable for kappa << nu), so it survives both the
# diffuse (init) and concentrated (converged) regimes at high d.

def log_vmf_normalizer(kappa: np.ndarray, d: int) -> np.ndarray:
    """log of the vMF normalizing constant C_d(kappa) for an array of kappas.

    C_d(kappa) = kappa^(d/2-1) / ( (2 pi)^(d/2) I_{d/2-1}(kappa) ).
    Returned per-component so a mixture with DIFFERENT concentrations is scored
    correctly (the kappa-dependent term does NOT cancel across components).
    """
    from scipy.special import ive, gammaln

    kappa = np.asarray(kappa, dtype=np.float64)
    nu = d / 2.0 - 1.0
    k = np.maximum(kappa, 1e-12)
    # log I_nu(kappa) = log(ive(nu, kappa)) + kappa   (ive = I_nu(k) e^{-k})
    with np.errstate(divide="ignore", invalid="ignore"):
        log_iv = np.log(ive(nu, k)) + k
    bad = ~np.isfinite(log_iv)                      # ive underflows when k << nu
    if np.any(bad):                                  # small-argument series
        log_iv[bad] = nu * np.log(k[bad] / 2.0) - gammaln(nu + 1.0)
    return nu * np.log(k) - (d / 2.0) * np.log(2.0 * np.pi) - log_iv


def _softmax_rows(logits: np.ndarray):
    """Row softmax + per-row logsumexp (the per-point data log-likelihood)."""
    m = logits.max(axis=1, keepdims=True)
    e = np.exp(logits - m)
    s = e.sum(axis=1, keepdims=True)
    resp = e / s
    loglik = (m[:, 0] + np.log(s[:, 0]))
    return resp, loglik


def vmf_estep(z: np.ndarray, mus: np.ndarray, kappas: np.ndarray,
              log_weights: np.ndarray):
    """vMF-mixture E-step for a batch of L2-normed points ``z`` (n, d).

    Returns (responsibilities (n, K), per-point log-likelihood (n,)). Component
    log-density = log_weight + log C_d(kappa) + kappa * (z . mu).
    """
    z = np.ascontiguousarray(z, dtype=np.float64)
    mus = np.ascontiguousarray(mus, dtype=np.float64)
    d = z.shape[1]
    logits = (np.asarray(log_weights, dtype=np.float64)[None, :]
              + log_vmf_normalizer(kappas, d)[None, :]
              + (z @ mus.T) * np.asarray(kappas, dtype=np.float64)[None, :])
    return _softmax_rows(logits)


def mixture_mstep_accumulate(resp: np.ndarray, z: np.ndarray, need_sumsq=False):
    """Sufficient-statistic accumulators for one batch (call once per chunk).

    Returns (n_k (K,), sum_k (K, d)[, sumsq_k (K, d)]). The pipeline step sums
    these across all chunks (the full dataset) before a single ``*_finalize``.
    """
    resp = np.asarray(resp, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    n_k = resp.sum(axis=0)
    sum_k = resp.T @ z
    if need_sumsq:
        return n_k, sum_k, resp.T @ (z * z)
    return n_k, sum_k


def vmf_mstep_finalize(n_k, sum_k, d, kappa_max=1e6):
    """Finalize vMF parameters from accumulated stats. Returns (weights, mus,
    kappas). kappa via the Banerjee (2005) approximation
    kappa ~= rbar (d - rbar^2) / (1 - rbar^2), rbar = ||sum_k|| / n_k."""
    n_k = np.asarray(n_k, dtype=np.float64)
    sum_k = np.asarray(sum_k, dtype=np.float64)
    N = n_k.sum()
    weights = np.maximum(n_k, 1e-12) / max(N, 1e-12)
    norms = np.linalg.norm(sum_k, axis=1)
    mus = sum_k / np.maximum(norms, 1e-12)[:, None]
    rbar = np.clip(norms / np.maximum(n_k, 1e-12), 1e-8, 1 - 1e-8)
    kappa = rbar * (d - rbar ** 2) / (1.0 - rbar ** 2)
    return weights, mus, np.clip(kappa, 1e-3, kappa_max)


def gmm_diag_estep(z: np.ndarray, mus: np.ndarray, var: np.ndarray,
                   log_weights: np.ndarray):
    """Diagonal-covariance Gaussian-mixture E-step (full covariance is infeasible
    at d=4096; diagonal is the standard tractable choice). Returns
    (responsibilities, per-point log-likelihood)."""
    z = np.ascontiguousarray(z, dtype=np.float64)
    mus = np.ascontiguousarray(mus, dtype=np.float64)
    var = np.maximum(np.asarray(var, dtype=np.float64), 1e-12)
    # log N(z | mu_k, diag(var_k)) = -0.5 [ sum_d log(2 pi var) + (z-mu)^2/var ]
    log_norm = -0.5 * np.sum(np.log(2.0 * np.pi * var), axis=1)          # (K,)
    # (z-mu)^2/var  expanded to avoid an (n,K,d) tensor:
    zz = (z * z) @ (1.0 / var).T                                         # (n,K)
    zm = z @ (mus / var).T                                               # (n,K)
    mm = np.sum(mus * mus / var, axis=1)                                 # (K,)
    quad = zz - 2.0 * zm + mm[None, :]
    logits = np.asarray(log_weights)[None, :] + log_norm[None, :] - 0.5 * quad
    return _softmax_rows(logits)


def gmm_diag_mstep_finalize(n_k, sum_k, sumsq_k, var_floor=1e-6):
    """Finalize diagonal-Gaussian params from accumulated stats. Returns
    (weights, mus, var)."""
    n_k = np.asarray(n_k, dtype=np.float64)
    nk = np.maximum(n_k, 1e-12)
    N = n_k.sum()
    weights = nk / max(N, 1e-12)
    mus = np.asarray(sum_k, dtype=np.float64) / nk[:, None]
    var = np.asarray(sumsq_k, dtype=np.float64) / nk[:, None] - mus ** 2
    return weights, mus, np.maximum(var, var_floor)


# ---------------------------------------------------------------------------
# Full-data H0 persistence from a graph MST + gap statistic  (2026-06-03)
# ---------------------------------------------------------------------------
def h0_barcode_from_mst(mst_weights: np.ndarray) -> np.ndarray:
    """H0 (connected-component) death times from a graph's minimum spanning tree.

    Single-linkage merge heights ARE the H0 death times, and the MST edge weights
    ARE the single-linkage merge heights — so the sorted positive MST weights are
    the exact H0 barcode (births 0) of the metric graph, computed on the FULL
    dataset with NO subsample (pass the MST of the s04 k=200 kNN distance graph).
    Disconnected components are infinitely-persistent features reported separately
    by the caller (they are not in this finite barcode).
    """
    w = np.asarray(mst_weights, dtype=np.float64)
    w = w[w > 0]
    return np.sort(w)


def gap_statistic(within_dispersion_observed: float,
                  within_dispersion_null: np.ndarray) -> dict:
    """Tibshirani gap statistic from a precomputed full-data within-cluster
    dispersion and a set of null-reference dispersions.

    gap = mean(log W*_b) - log(W_obs);  s_k = sd(log W*_b) * sqrt(1 + 1/B).
    A large positive gap ⇒ the observed clustering is much tighter than a
    structureless reference ⇒ real lumps. gap ~ 0 ⇒ tessellation of a continuum.
    """
    null = np.asarray(within_dispersion_null, dtype=np.float64)
    null = null[np.isfinite(null) & (null > 0)]
    B = null.size
    w_obs = max(float(within_dispersion_observed), 1e-12)
    if B == 0:
        return {"gap": float("nan"), "s_k": float("nan"), "n_null": 0}
    log_null = np.log(null)
    gap = float(log_null.mean() - np.log(w_obs))
    s_k = float(log_null.std(ddof=0) * np.sqrt(1.0 + 1.0 / B))
    return {"gap": gap, "s_k": s_k, "n_null": int(B)}


def density_rank_thinning(density: np.ndarray, pool: np.ndarray,
                          bin_edges: np.ndarray, n_draw: int, rng) -> np.ndarray:
    """Density-FLATTENED subsample of ``pool`` — the uniform-on-MANIFOLD null draw
    (gap_manifold_null_spec.md, 2026-06-07). Rows are binned by ``density``
    against pre-computed quantile ``bin_edges`` (estimated on a HELD-OUT half —
    sample-split against double-dipping) and an equal quota is drawn per bin
    without replacement. The support (the data's own points, hence the manifold's
    shape/anisotropy/curvature) is preserved exactly; only the density profile is
    uniformized. The paired density-PRESERVING draw is a plain uniform thinning of
    the same size."""
    b = np.searchsorted(bin_edges, density[pool])
    n_bins = len(bin_edges) + 1
    quota = max(1, n_draw // n_bins)
    take = []
    for k in range(n_bins):
        p = pool[b == k]
        if p.size:
            take.append(rng.choice(p, size=min(quota, p.size), replace=False))
    return np.sort(np.concatenate(take))


def paired_gap_statistic(log_w_flat: np.ndarray, log_w_rand: np.ndarray) -> dict:
    """Gap from PAIRED size-matched draws (manifold null):
    gap = mean(log W_flat − log W_rand), s_k from the paired differences
    (sd × sqrt(1 + 1/B)). Positive ⇒ flattening the on-manifold density DESTROYS
    k-means-exploitable lumps ⇒ density multimodality on the manifold. Pairing
    cancels the n- and geometry-dependence of W that the synthesized-null gap
    cannot control."""
    d = np.asarray(log_w_flat, dtype=np.float64) - np.asarray(log_w_rand,
                                                              dtype=np.float64)
    d = d[np.isfinite(d)]
    B = d.size
    if B == 0:
        return {"gap": float("nan"), "s_k": float("nan"), "n_null": 0}
    return {"gap": float(d.mean()),
            "s_k": float(d.std(ddof=0) * np.sqrt(1.0 + 1.0 / B)),
            "n_null": int(B)}


def induced_knn_subgraph(neighbors: np.ndarray, sample_idx: np.ndarray,
                         return_mask: bool = False):
    """Induced symmetrized kNN adjacency over a row subset
    (gap_manifold_null_spec.md V2, 2026-06-07).

    ``neighbors``: (N, k) full-data kNN lists (invalid entries < 0 allowed).
    ``sample_idx``: sorted unique global row ids of the subsample.
    Returns ``(indptr, indices, counts[, mask])``: CSR adjacency over LOCAL ids
    0..n_s-1 (both edge directions present; duplicates are NOT removed — the
    union-find consumer is idempotent per edge); ``counts[i]`` = how many of
    node i's k out-neighbors survived the thinning; ``mask`` (if requested) =
    the (n_s, k) retained-neighbor boolean matrix, aligned with the original
    list order (ascending distance) — needed by consumers that read per-edge
    sidecar arrays such as stored neighbor distances.
    NOTE (v2.3 postmortem): counts measure the SAMPLING RATE, not density —
    kNN lists adapt their radius, so every node has exactly k neighbors
    regardless of density and E[count] = q·k under uniform thinning. A density
    field must come from the retained-neighbor DISTANCES (see s07g)."""
    neighbors = np.asarray(neighbors)
    N, k = neighbors.shape
    n_s = sample_idx.size
    lut = np.full(N, -1, dtype=np.int64)
    lut[sample_idx] = np.arange(n_s, dtype=np.int64)
    nb = lut[neighbors[sample_idx]]                      # (n_s, k), -1 = dropped
    own = np.arange(n_s, dtype=np.int64)[:, None]
    mask = (nb >= 0) & (nb != own)                       # drop missing + self
    counts = mask.sum(axis=1).astype(np.int64)
    src = np.broadcast_to(own, nb.shape)[mask]
    dst = nb[mask]
    s = np.concatenate([src, dst])
    d = np.concatenate([dst, src])
    order = np.argsort(s, kind="stable")
    indices = d[order]
    indptr = np.zeros(n_s + 1, dtype=np.int64)
    np.cumsum(np.bincount(s, minlength=n_s), out=indptr[1:])
    if return_mask:
        return indptr, indices, counts, mask
    return indptr, indices, counts


def superlevel_mode_persistence(values: np.ndarray, indptr: np.ndarray,
                                indices: np.ndarray,
                                return_roots: bool = False):
    """H0 persistence of the SUPERLEVEL filtration of a node function on a graph
    (ToMATo-style density-mode persistence; gap_manifold_null_spec.md V2).

    Nodes are activated in decreasing ``values`` order; on activation a node is
    unioned with already-active neighbors. When two peaks' components merge, the
    lower-birth root's mode dies: finite persistence = birth − merge level.
    Component roots are immortal and EXCLUDED (cross-component structure is
    H0/HDBSCAN jurisdiction — support-separated lumps stay neutral by design).
    Returns the array of finite mode persistences (possibly empty); with
    ``return_roots=True`` also the dying mode's ROOT node per death — a root id
    is always its component's founding (peak) node, i.e. the mode's core point
    (2026-06-07 extension: the gap instrument saves these as mode-core images).
    Requires numba (lazy import — rigor stays importable without it)."""
    from numba import njit

    global _SUPERLEVEL_KERNEL
    try:
        kern = _SUPERLEVEL_KERNEL
    except NameError:
        @njit(cache=True)
        def kern(order, values, indptr, indices):
            n = order.size
            parent = np.full(n, -1, dtype=np.int64)
            birth = np.zeros(n, dtype=np.float64)
            pers = np.empty(n, dtype=np.float64)
            roots = np.empty(n, dtype=np.int64)
            m = 0
            for oi in range(n):
                node = order[oi]
                parent[node] = node
                birth[node] = values[node]
                level = values[node]
                for j in range(indptr[node], indptr[node + 1]):
                    nb = indices[j]
                    if parent[nb] == -1:
                        continue
                    ra = node
                    while parent[ra] != ra:
                        parent[ra] = parent[parent[ra]]
                        ra = parent[ra]
                    rb = nb
                    while parent[rb] != rb:
                        parent[rb] = parent[parent[rb]]
                        rb = parent[rb]
                    if ra == rb:
                        continue
                    if birth[ra] >= birth[rb]:
                        keep, die = ra, rb
                    else:
                        keep, die = rb, ra
                    pers[m] = birth[die] - level
                    roots[m] = die
                    m += 1
                    parent[die] = keep
            return pers[:m], roots[:m]
        _SUPERLEVEL_KERNEL = kern

    values = np.ascontiguousarray(values, dtype=np.float64)
    order = np.argsort(-values).astype(np.int64)
    pers, roots = kern(order, values,
                       np.ascontiguousarray(indptr, dtype=np.int64),
                       np.ascontiguousarray(indices, dtype=np.int64))
    if return_roots:
        return pers, roots
    return pers


__all__ = [
    "benjamini_hochberg", "bh_reject",
    "empirical_pvalue", "pvalue_floor", "gpd_tail_pvalue",
    "categorical_enrichment", "marginal_distribution", "shannon_entropy_bits",
    "normalized_entropy_gap",
    "best_match_jaccard", "bidirectional_stability", "co_association_stability",
    "twonn_intrinsic_dimension", "twonn_from_neighbor_distances",
    "levina_bickel_id", "participation_ratio",
    "participation_ratio_from_partial_spectrum", "resolution_elasticity",
    "sample_vmf",
    "h0_persistence", "h0_verdict", "dip_test_pvalue",
    "soft_responsibilities", "assignment_entropy",
    "log_vmf_normalizer", "vmf_estep", "vmf_mstep_finalize",
    "gmm_diag_estep", "gmm_diag_mstep_finalize", "mixture_mstep_accumulate",
    "h0_barcode_from_mst", "gap_statistic",
    "density_rank_thinning", "paired_gap_statistic",
    "induced_knn_subgraph", "superlevel_mode_persistence",
]
