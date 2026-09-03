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

import os
import numpy as np


def _as_categorical(labels):
    """Return (codes, values) for a categorical array: integer codes ordered
    exactly as ``np.unique`` would order them, plus the corresponding values.

    Object/mixed arrays (e.g. a nuisance column with strings + float NaN) are
    keyed by their string form so ordering never hits 'str < float' — the
    original semantics. Numeric/typed arrays keep their own values (so integer
    STL labels stay integers and downstream int() casts still work).

    MEMORY (2026-08-25, v2-forced): the previous implementation returned
    ``a.astype(str)``, which materializes a fixed-width unicode array —
    n x maxlen x 4 bytes. At the v2 global scale (16,576,564 rows) that
    overflows ("string too large to store inside array") and killed s11b's
    global-entropy call. Factorizing to codes is O(n) in int64 and gives the
    identical partition, so every statistic below is unchanged."""
    import pandas as pd
    a = np.asarray(labels)
    if a.dtype.kind != "O":
        vals, codes = np.unique(a, return_inverse=True)
        return codes, vals
    codes, uniques = pd.factorize(a, use_na_sentinel=False)
    key = np.asarray([str(u) for u in uniques])
    order = np.argsort(key, kind="stable")
    remap = np.empty(len(uniques), dtype=np.int64)
    remap[order] = np.arange(len(uniques))
    codes = remap[np.asarray(codes)]
    return codes, key[order]


# ---------------------------------------------------------------------------
# Fragment floor — ONE definition for every step that derives K from labels
# ---------------------------------------------------------------------------
def cluster_min_size() -> int:
    """The ONE fragment-floor setting: env CLUSTER_MIN_SIZE (0 = no floor)."""
    return int(os.environ.get("CLUSTER_MIN_SIZE", "0"))


def effective_partition(labels, min_size=None):
    """Return (keep_mask, ids, inv, n_dropped) for the partition restricted to
    communities with >= ``min_size`` members.

    WHY THIS EXISTS (2026-08-29): v2's raw Leiden output has 194,577 labels of
    which only ~324 carry real mass (>=100 rows, 98.8% of data); the rest is
    fragmentation dust. Steps that take K = len(unique(labels)) then fit
    194,577-centroid models — s09c and s08 each hit this and were patched
    INDIVIDUALLY, and s07g then burned 68 h on a 194,577-cluster k-means
    because the audit was never generalized. This is the single definition;
    every K-deriving step calls it.

    min_size defaults to env CLUSTER_MIN_SIZE (default 0 = legacy behavior,
    so v1 runs stay byte-identical). Callers MUST report n_dropped.

    CONTRACT (audit 2026-09-01): ``inv`` is COMPACT — it has ``keep.sum()``
    entries, indexes ``ids`` for the KEPT rows only (``ids[inv] == labels[keep]``)
    and is NOT full-length. Callers needing a full-length vector scatter it:
    ``full = np.full(len(labels), -1); full[keep] = inv`` — and must then MASK
    ``full >= 0`` before any bincount / np.add.at / fancy index (-1 silently
    wraps to the last community). With min_size <= 1 it IS full-length.
    """
    labels = np.asarray(labels)
    if min_size is None:
        min_size = cluster_min_size()
    ids, inv, counts = np.unique(labels, return_inverse=True,
                                 return_counts=True)
    if min_size <= 1:
        return np.ones(len(labels), bool), ids, inv, 0
    big = counts >= min_size
    keep_ids = ids[big]
    keep = np.isin(labels, keep_ids)
    ids2, inv2 = np.unique(labels[keep], return_inverse=True)
    return keep, ids2, inv2, int((~keep).sum())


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
                    n_exceed: int = 250, shape_floor: float | None = None) -> float:
    """Peaks-over-threshold (Generalized Pareto) tail p for extreme observations.

    When the empirical p hits its 1/(N+1) floor (the observed value beats every
    null draw), fitting a GPD to the null tail gives a smooth, sub-floor estimate
    instead of reporting the floor. Falls back to the empirical p if the tail fit
    is degenerate. ``n_exceed`` controls how many of the most-extreme null draws
    define the tail. ``shape_floor`` (opt-in, default None = legacy behaviour)
    clamps the fitted GPD shape from below: a negative shape declares a FINITE
    tail endpoint and extrapolates to exactly 0 beyond it, which on a 500-draw
    max-statistic null is anti-conservative (sae_match review 2026-09-01:
    median 175x low at true p=1e-4, exact 0 in 28% of draws). With
    ``shape_floor=0.0`` a negative fit is replaced by the exponential (shape 0)
    MLE, ``scale = mean(exceedance)``.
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
        if shape_floor is not None and shape < shape_floor:
            shape, scale = float(shape_floor), float(exceed.mean())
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

    codes, values = _as_categorical(member_labels)
    n = codes.size
    if n == 0:
        return {"dominant": None, "purity": 0.0, "expected_purity": 0.0,
                "enrichment": 0.0, "log2_enrichment": float("-inf"), "binom_p": 1.0}
    ucodes, counts = np.unique(codes, return_counts=True)
    vals = values[ucodes]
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
    codes, values = _as_categorical(labels)
    ucodes, counts = np.unique(codes, return_counts=True)
    total = counts.sum()
    return {v: c / total for v, c in zip(values[ucodes], counts)}


def shannon_entropy_bits(labels: np.ndarray) -> float:
    """Shannon entropy (bits) of a categorical array."""
    codes, _values = _as_categorical(labels)
    if codes.size == 0:
        return 0.0
    _, counts = np.unique(codes, return_counts=True)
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
# Above this many contingency CELLS (n_ref_clusters x n_other_clusters) the dense
# bincount table is replaced by a sparse COO/CSR contingency. Singleton-heavy
# labelings (HDBSCAN leaf noise->singletons, s07e missing-frame placeholders) can
# carry MILLIONS of ids each — the dense table then costs ~8 bytes x ref x oth
# (~37 GB per labeling at full v2 N, WSF_READINESS rigor major) while its nnz is
# bounded by n points. 5e7 cells = ~400 MB dense, a safe crossover.
SPARSE_CONTINGENCY_CELLS = 50_000_000


def _pair_contingency(ref_inv, oth_inv, n_ref, n_oth):
    """(rows, cols, counts) of the NONZERO contingency cells between two label
    encodings — sparse-safe (never materializes n_ref x n_oth). Exact: identical
    counts to the dense bincount table restricted to its nonzero cells."""
    pair = ref_inv.astype(np.int64) * np.int64(n_oth) + oth_inv.astype(np.int64)
    uniq, cnt = np.unique(pair, return_counts=True)
    return (uniq // n_oth).astype(np.int64), (uniq % n_oth).astype(np.int64), \
        cnt.astype(np.int64)


def best_match_jaccard(ref_labels: np.ndarray, other_labels: np.ndarray) -> dict:
    """For each ref cluster, the best Jaccard against any cluster in ``other``.

    Jaccard is symmetric per pair, so this already penalizes merges (the union
    grows when the matched partner is much bigger) and splits (the intersection
    shrinks). Returned as {ref_cluster_id: best_jaccard}.

    Sparse-safe: when the contingency exceeds ``SPARSE_CONTINGENCY_CELLS`` cells
    (singleton-heavy labelings at full N), only the nonzero cells are visited —
    a zero-intersection pair has Jaccard 0 and can never be the best match, so
    the result is numerically identical to the dense path.
    """
    ref = np.asarray(ref_labels)
    oth = np.asarray(other_labels)
    ref_ids, ref_inv = np.unique(ref, return_inverse=True)
    oth_ids, oth_inv = np.unique(oth, return_inverse=True)
    n_ref, n_oth = ref_ids.size, oth_ids.size
    ref_sizes = np.bincount(ref_inv, minlength=n_ref).astype(np.int64)
    oth_sizes = np.bincount(oth_inv, minlength=n_oth).astype(np.int64)

    if n_ref * n_oth > SPARSE_CONTINGENCY_CELLS:
        rows, cols, cnt = _pair_contingency(ref_inv, oth_inv, n_ref, n_oth)
        with np.errstate(divide="ignore", invalid="ignore"):
            union = ref_sizes[rows] + oth_sizes[cols] - cnt
            jac = np.where(union > 0, cnt / union, 0.0)
        best = np.zeros(n_ref, dtype=np.float64)
        np.maximum.at(best, rows, jac)
        return {rid: float(best[i]) for i, rid in enumerate(ref_ids)}

    # dense path (byte-identical to the pre-sparse implementation)
    pair = ref_inv.astype(np.int64) * n_oth + oth_inv
    counts = np.bincount(pair, minlength=n_ref * n_oth).reshape(n_ref, n_oth)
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

    Sparse-safe like ``best_match_jaccard``: the forward/reverse argmaxes live on
    the nonzero contingency cells (every ref cluster and every other cluster has
    at least one member, hence at least one nonzero cell), so restricting to nnz
    is exact.
    """
    ref = np.asarray(ref_labels)
    oth = np.asarray(other_labels)
    ref_ids, ref_inv = np.unique(ref, return_inverse=True)
    oth_ids, oth_inv = np.unique(oth, return_inverse=True)
    n_ref, n_oth = ref_ids.size, oth_ids.size
    ref_sizes = np.bincount(ref_inv, minlength=n_ref).astype(np.int64)
    oth_sizes = np.bincount(oth_inv, minlength=n_oth).astype(np.int64)

    if n_ref * n_oth > SPARSE_CONTINGENCY_CELLS:
        rows, cols, cnt = _pair_contingency(ref_inv, oth_inv, n_ref, n_oth)
        with np.errstate(divide="ignore", invalid="ignore"):
            union = ref_sizes[rows] + oth_sizes[cols] - cnt
            jvals = np.where(union > 0, cnt / union, 0.0)
        # per-row / per-column argmax over the nnz cells: process ascending by
        # jaccard so the LAST write per row/col is its maximum. Tie-breaking
        # matches the dense np.argmax (LOWEST index wins): within equal jaccard
        # the higher col/row is written first, so the lowest lands last.
        order_f = np.lexsort((-cols, jvals))       # jvals asc, ties: cols desc
        order_r = np.lexsort((-rows, jvals))       # jvals asc, ties: rows desc
        fwd_best = np.zeros(n_ref); fwd_partner = np.zeros(n_ref, dtype=np.int64)
        rev_best = np.zeros(n_oth); rev_partner = np.zeros(n_oth, dtype=np.int64)
        fwd_best[rows[order_f]] = jvals[order_f]
        fwd_partner[rows[order_f]] = cols[order_f]
        rev_best[cols[order_r]] = jvals[order_r]
        rev_partner[cols[order_r]] = rows[order_r]
        out = {}
        for i, rid in enumerate(ref_ids):
            p = fwd_partner[i]
            forward = float(fwd_best[i])
            maps_back = bool(rev_partner[p] == i)
            stability = forward if maps_back else forward * forward
            out[rid] = {"forward": forward, "reverse_consistent": maps_back,
                        "stability": stability}
        return out

    counts = np.bincount(ref_inv.astype(np.int64) * n_oth + oth_inv,
                         minlength=n_ref * n_oth).reshape(n_ref, n_oth)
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


# ---------------------------------------------------------------------------
# Spatial-statistics extension (2026-06-09 pre-registration:
# config/stats_extension_preregistration.yaml). Pure primitives consumed by
# s21_equivalence_mde / s22_bootstrap_ci / s23_neff_audit / s24_permanova.
# ---------------------------------------------------------------------------

def morans_i(values: np.ndarray, nbr_idx: np.ndarray,
             n_perm: int = 0, rng=None) -> dict:
    """Moran's I under a row-standardised kNN spatial weight matrix.

    values  : (n,) numeric field.
    nbr_idx : (n, k) int — spatial neighbor row indices (self-matches are
              harmless: they bias I toward +1 only if k is tiny; callers query
              k+1 and drop column 0).
    n_perm  : optional label permutations for an empirical one-sided p
              (tests I > expected; E[I] = -1/(n-1) under exchangeability).

    Returns dict(I, expected, p, n, k, neff_ar1) where
    neff_ar1 = n*(1-I)/(1+I), the AR(1)/Cressie first-order effective sample
    size (clipped to [1, n]). With W row-standardised (w_ij = 1/k), S0 = n and
    I = (z^T Wz) / (z^T z) with z mean-centred.
    """
    v = np.asarray(values, dtype=np.float64)
    n, k = nbr_idx.shape
    z = v - v.mean()
    denom = float((z * z).sum())
    if denom <= 0:
        return {"I": 0.0, "expected": -1.0 / (n - 1), "p": 1.0,
                "n": int(n), "k": int(k), "neff_ar1": float(n)}

    def _I(zv):
        wz = zv[nbr_idx].mean(axis=1)          # row-standardised W @ z
        return float((zv * wz).sum() / (zv * zv).sum())

    obs = _I(z)
    p = float("nan")
    if n_perm > 0:
        rng = np.random.default_rng(rng)
        null = np.empty(n_perm)
        zp = z.copy()
        for it in range(n_perm):
            rng.shuffle(zp)
            null[it] = _I(zp)
        p = empirical_pvalue(null, obs, tail="right")
    I_cl = min(max(obs, -0.999999), 0.999999)
    neff = float(np.clip(n * (1.0 - I_cl) / (1.0 + I_cl), 1.0, n))
    return {"I": float(obs), "expected": -1.0 / (n - 1), "p": p,
            "n": int(n), "k": int(k), "neff_ar1": neff}


def empirical_variogram(coords: np.ndarray, values: np.ndarray,
                        n_pairs: int = 2_000_000, n_lags: int = 40,
                        min_m: float = 50.0, max_m: float = 100_000.0,
                        sill_fraction: float = 0.95, rng=None) -> dict:
    """Subsampled-pair empirical semivariogram + range estimate. No N x N.

    gamma(h) = 0.5 * mean (z_i - z_j)^2 over pairs binned by distance.
    sill = Var(z); range = first lag center whose MONOTONE-smoothed gamma
    (np.maximum.accumulate) reaches sill_fraction * sill. Returns dict with
    lags (centers), gamma, counts, sill, range_m (NaN if never reached).
    """
    rng = np.random.default_rng(rng)
    c = np.asarray(coords, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    n = len(v)
    i = rng.integers(0, n, size=n_pairs)
    j = rng.integers(0, n, size=n_pairs)
    keep = i != j
    i, j = i[keep], j[keep]
    d = np.hypot(c[i, 0] - c[j, 0], c[i, 1] - c[j, 1])
    sq = 0.5 * (v[i] - v[j]) ** 2
    edges = np.geomspace(min_m, max_m, n_lags + 1)
    which = np.digitize(d, edges) - 1
    ok = (which >= 0) & (which < n_lags)
    which, sq = which[ok], sq[ok]
    counts = np.bincount(which, minlength=n_lags)
    sums = np.bincount(which, weights=sq, minlength=n_lags)
    with np.errstate(invalid="ignore"):
        gamma = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
    centers = np.sqrt(edges[:-1] * edges[1:])
    sill = float(v.var())
    valid = ~np.isnan(gamma)
    rng_m = float("nan")
    if valid.any() and sill > 0:
        g = gamma.copy()
        g[~valid] = -np.inf
        g_mono = np.maximum.accumulate(g)
        hit = np.where(g_mono >= sill_fraction * sill)[0]
        if hit.size:
            rng_m = float(centers[hit[0]])
    return {"lags_m": centers.tolist(), "gamma": [None if np.isnan(x) else float(x) for x in gamma],
            "counts": counts.tolist(), "sill": sill, "range_m": rng_m,
            "sill_fraction": sill_fraction}


def neff_blocks(coords: np.ndarray, block_m: float) -> int:
    """Effective n as the number of OCCUPIED block_m-sized LV95 grid cells.

    The block-counting complement to the AR(1) definition: if observations
    inside one variogram range are ~one observation, n_eff is the number of
    range-sized cells that contain data.
    """
    if not np.isfinite(block_m) or block_m <= 0:
        return int(len(coords))
    cx = np.floor(coords[:, 0] / block_m).astype(np.int64)
    cy = np.floor(coords[:, 1] / block_m).astype(np.int64)
    return int(np.unique(cx * 1_000_003 + cy).size)


def block_bootstrap_cells(cell_ids: np.ndarray, n_boot: int, rng=None):
    """Yield n_boot row-index arrays from a CELL-level bootstrap.

    cell_ids : (n,) int — the spatial block of each row (e.g. 10 km LV95 cell).
    Each replicate draws the m unique cells with replacement and concatenates
    their member-row indices. This respects within-cell spatial autocorrelation
    (rows of one cell move together); image-level bootstrap is registered as
    invalid for this corpus (street-sequence autocorrelation).
    """
    rng = np.random.default_rng(rng)
    cells = np.asarray(cell_ids)
    order = np.argsort(cells, kind="stable")
    sorted_cells = cells[order]
    uniq, starts = np.unique(sorted_cells, return_index=True)
    bounds = np.append(starts, len(sorted_cells))
    members = [order[bounds[i]:bounds[i + 1]] for i in range(len(uniq))]
    m = len(uniq)
    for _ in range(n_boot):
        draw = rng.integers(0, m, size=m)
        yield np.concatenate([members[d] for d in draw])


def percentile_ci(samples, alpha: float = 0.05) -> dict:
    """Percentile bootstrap CI dict(lo, hi, median, n) at level 1-alpha."""
    s = np.asarray([x for x in samples if np.isfinite(x)], dtype=np.float64)
    if s.size == 0:
        return {"lo": None, "hi": None, "median": None, "n": 0}
    return {"lo": float(np.percentile(s, 100 * alpha / 2)),
            "hi": float(np.percentile(s, 100 * (1 - alpha / 2))),
            "median": float(np.median(s)), "n": int(s.size)}


def permanova(d2: np.ndarray, labels: np.ndarray, n_perm: int = 999,
              strata: np.ndarray = None, rng=None) -> dict:
    """One-way PERMANOVA (Anderson 2001) on a PRE-COMPUTED squared-distance
    matrix. Caller is responsible for the no-N x N rule (build d2 only on a
    registered sample; n ~ 8000 -> 256 MB float32).

    d2     : (n, n) squared distances (float32 ok), zero diagonal.
    labels : (n,) categorical factor.
    strata : optional (n,) categorical — permutations happen WITHIN strata
             (restricted permutation, the confound control).

    SS_total = sum_{i<j} d2 / n ;  SS_within = sum_g (sum_{i<j in g} d2) / n_g.
    pseudo-F = (SS_b/(a-1)) / (SS_w/(n-a)); R2 = SS_b / SS_total; p empirical
    (+1 flooring via empirical_pvalue). Group sums use the cheaper of two exact
    paths: per-group block gathers (many small groups) or a one-hot matmul
    (few large groups).
    """
    rng = np.random.default_rng(rng)
    n = d2.shape[0]
    uniq, codes = np.unique(np.asarray(labels), return_inverse=True)
    a = len(uniq)
    if a < 2 or a >= n:
        return {"F": None, "R2": None, "p": None, "a": int(a), "n": int(n),
                "note": "degenerate factor"}
    ss_total = float(d2.sum()) / (2.0 * n)
    d2f = np.ascontiguousarray(d2, dtype=np.float32)

    use_matmul = a <= max(8, int(np.sqrt(n) / 8))

    def _ss_within(cd):
        if use_matmul:
            M = np.zeros((n, a), dtype=np.float32)
            M[np.arange(n), cd] = 1.0
            t = d2f @ M                                   # (n, a)
            s_g = np.einsum("na,na->a", M, t)             # 1_g^T d2 1_g
            n_g = M.sum(axis=0)
            return float((s_g / (2.0 * np.maximum(n_g, 1))).sum())
        tot = 0.0
        for g in range(a):
            ix = np.where(cd == g)[0]
            if ix.size < 2:
                continue
            tot += float(d2f[np.ix_(ix, ix)].sum()) / (2.0 * ix.size)
        return tot

    def _F(cd):
        ssw = _ss_within(cd)
        ssb = ss_total - ssw
        return (ssb / (a - 1)) / max(ssw / (n - a), 1e-30), ssb / max(ss_total, 1e-30)

    F_obs, r2 = _F(codes)

    # restricted permutation machinery
    if strata is not None:
        s_codes = np.unique(np.asarray(strata), return_inverse=True)[1]
        groups = [np.where(s_codes == s)[0] for s in np.unique(s_codes)]

    null = np.empty(n_perm)
    perm = codes.copy()
    for it in range(n_perm):
        if strata is None:
            rng.shuffle(perm)
        else:
            perm = codes.copy()
            for ix in groups:
                perm[ix] = codes[ix][rng.permutation(ix.size)]
        null[it], _ = _F(perm)
    p = empirical_pvalue(null, F_obs, tail="right")
    return {"F": float(F_obs), "R2": float(r2), "p": float(p),
            "a": int(a), "n": int(n), "n_perm": int(n_perm),
            "restricted": strata is not None,
            "method": "matmul" if use_matmul else "block_sums"}


def detection_bracket(separations, detected) -> dict:
    """MDE bracket from a registered sweep: [largest separation MISSED,
    smallest separation DETECTED]. Monotonicity violations (a miss above a
    detection) are flagged, never hidden.

    separations : increasing-difficulty axis is NOT assumed — pass the raw
                  separation values; bracket logic sorts ascending.
    detected    : parallel bools.
    """
    s = np.asarray(separations, dtype=np.float64)
    det = np.asarray(detected, dtype=bool)
    order = np.argsort(s)
    s, det = s[order], det[order]
    det_s = s[det]
    miss_s = s[~det]
    lo = float(miss_s.max()) if miss_s.size else None     # hardest miss
    hi = float(det_s.min()) if det_s.size else None       # easiest detection
    monotone = True
    if det_s.size and miss_s.size:
        monotone = bool(det_s.min() >= miss_s.max())      # all misses below all hits
    return {"missed_max_separation": lo, "detected_min_separation": hi,
            "bracket": [lo, hi], "monotone": monotone,
            "n_detected": int(det.sum()), "n_missed": int((~det).sum())}


# ---------------------------------------------------------------------------
# Extra intrinsic-dimension estimators (s07m cross-check) — bias-robust panel
# ---------------------------------------------------------------------------
# Levina-Bickel and TwoNN (above) are neighbor-MLE estimators with a documented
# DOWNWARD bias at high true-ID (TwoNN additionally runs HOT on curved supports)
# — both regime-dependent, both ultimately bounded by the Eckmann-Ruelle
# sample-size ceiling ~2*log10(n). The three estimators below are from DIFFERENT
# families, so their agreement (or the shape of their disagreement) is the
# signal: fisher_separability (linear separability / concentration of measure),
# ph_dimension (topological MST-persistence scaling), danco (norm + ANGLE
# concentration calibrated against matched-n synthetic references — the
# calibration is what inverts the high-ID MLE bias).

def eckmann_ruelle_ceiling(n: int) -> float:
    """Heuristic ceiling on the ID reliably resolvable from n points,
    ~2*log10(n) (Eckmann-Ruelle). Estimates at/above this are sample-limited,
    not geometry — report 'unresolved', never quote a point value there."""
    return float(2.0 * np.log10(max(int(n), 2)))


def _conditioned_sphere(X, rel_sv=1e-2):
    """Center, SVD-whiten onto non-degenerate directions, L2-normalize rows.
    Returns (Y, r): unit-norm rows in r whitened coords; r = #singular values
    above rel_sv*smax (numerical conditioning only, NOT a variance cut)."""
    Xc = np.asarray(X, np.float64)
    Xc = Xc - Xc.mean(0)
    m = Xc.shape[0]
    U, S, _ = np.linalg.svd(Xc, full_matrices=False)
    if S.size == 0 or S[0] <= 0:
        return np.zeros((m, 1)), 0
    r = int((S > rel_sv * S[0]).sum())
    if r < 1:
        return np.zeros((m, 1)), 0
    Y = U[:, :r] * np.sqrt(m)
    nrm = np.linalg.norm(Y, axis=1, keepdims=True)
    nrm[nrm == 0] = 1.0
    return Y / nrm, r


def _invert_separability(frac, alpha, betainc, d_hi=2000.0):
    """Solve 0.5*I_{1-alpha^2}((d-1)/2, 1/2) = frac for d (P decreasing in d)."""
    if frac <= 0:
        return None                          # fully separable -> ID above ceiling
    x = 1.0 - alpha * alpha
    P = lambda d: 0.5 * betainc((d - 1.0) / 2.0, 0.5, x)
    if P(1.0) <= frac:
        return 1.0
    if P(d_hi) >= frac:
        return None
    lo, hi = 1.0, d_hi
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if P(mid) > frac:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def fisher_separability(X, alphas=None, n_sample=2000, n_repeats=5,
                        rel_sv=1e-2, rng=None) -> dict:
    """Fisher-separability intrinsic dimension (Albergante/Gorban 2019).

    After whitening to a conditioned unit sphere, the probability a random pair
    has inner product >= alpha is, for uniform S^{d-1},
        P(alpha,d) = 0.5 * I_{1-alpha^2}((d-1)/2, 1/2)  (regularized inc. beta).
    Invert the EMPIRICAL mean inseparability fraction per alpha -> d(alpha),
    report the median over the alpha grid. Exploits concentration of measure,
    not local neighbour counts, so it does NOT share the Levina-Bickel downward
    bias at high d. No N x N: Gram on <= n_sample points.
    """
    from scipy.special import betainc
    rng = np.random.default_rng(rng)
    X = np.asarray(X, np.float64)
    n = len(X)
    if alphas is None:
        alphas = [0.7, 0.75, 0.8, 0.85, 0.9]
    reps, last_pa, last_r = [], {}, 0
    for _ in range(n_repeats):
        idx = rng.choice(n, min(n_sample, n), replace=False)
        Y, r = _conditioned_sphere(X[idx], rel_sv)
        if r < 1:
            continue
        G = Y @ Y.T
        np.fill_diagonal(G, -np.inf)
        m = G.shape[0]
        pa = {}
        for a in alphas:
            frac = float((G >= a).sum()) / (m * (m - 1))
            pa[float(a)] = _invert_separability(frac, a, betainc)
        vals = [v for v in pa.values() if v is not None and np.isfinite(v)]
        if vals:
            reps.append(float(np.median(vals)))
            last_pa, last_r = pa, r
    if not reps:
        return {"d": None, "n_sample": int(min(n_sample, n)), "note": "degenerate"}
    return {"d": float(np.median(reps)), "d_reps": reps, "per_alpha": last_pa,
            "whitened_dim_r": int(last_r), "n_sample": int(min(n_sample, n)),
            "n_repeats": len(reps), "alphas": [float(a) for a in alphas]}


def ph_dimension(X, sizes=None, alpha=1.0, n_repeats=5, max_size=2000,
                 rng=None) -> dict:
    """Persistent-homology (PH0 / magnitude) dimension (Birdal et al. 2021).

    The total weight E = sum(edge^alpha) of the euclidean MST of m sampled points
    scales as E ~ m^((d-alpha)/d). Fit slope s of log E vs log m -> d =
    alpha/(1-s). Topological-scaling family; does not share the neighbour-MLE
    bias. No N x N: MST on <= max_size points per draw.
    """
    from scipy.spatial.distance import pdist, squareform
    from scipy.sparse.csgraph import minimum_spanning_tree
    rng = np.random.default_rng(rng)
    X = np.asarray(X, np.float64)
    n = len(X)
    hi = min(max_size, n)
    if sizes is None:
        sizes = [s for s in [50, 100, 200, 400, 800, 1600] if s <= hi]
        if hi >= 50 and hi not in sizes:
            sizes.append(hi)
        sizes = sorted(set(sizes))
    logm, logE, per_size = [], [], {}
    for m in sizes:
        Es = []
        for _ in range(n_repeats):
            idx = rng.choice(n, m, replace=False)
            D = squareform(pdist(X[idx]))
            e = minimum_spanning_tree(D).toarray()
            e = e[e > 0]
            if e.size:
                Es.append(float(np.sum(e ** alpha)))
        if Es:
            per_size[int(m)] = float(np.mean(Es))
            logm.append(np.log(m)); logE.append(np.log(per_size[int(m)]))
    if len(logm) < 3:
        return {"d": None, "note": "too few sizes", "per_size": per_size}
    A = np.vstack([np.asarray(logm), np.ones(len(logm))]).T
    slope, intercept = np.linalg.lstsq(A, np.asarray(logE), rcond=None)[0]
    pred = A @ np.array([slope, intercept])
    ss_res = float(np.sum((np.asarray(logE) - pred) ** 2))
    ss_tot = float(np.sum((np.asarray(logE) - np.mean(logE)) ** 2))
    d = alpha / (1.0 - slope) if slope < 1.0 else None
    return {"d": (float(d) if d and d > 0 else None), "slope": float(slope),
            "alpha": float(alpha), "fit_r2": float(1.0 - ss_res / max(ss_tot, 1e-12)),
            "per_size": per_size, "sizes": list(per_size.keys()),
            "n_repeats": int(n_repeats)}


def _norm_mle_id(ratios, d_max=200.0):
    """MLE of d from r=(1st NN dist)/(k-th NN dist), pdf
    g(r;d,k) = (k-1) d r^{d-1} (1-r^d)^{k-2}; the d-MLE is k-free in the leading
    constant, so only the r^{d-1}(1-r^d) terms enter."""
    from scipy.optimize import minimize_scalar
    r = np.clip(np.asarray(ratios, np.float64), 1e-9, 1 - 1e-9)
    lr = np.log(r)

    def nll(d):
        return -float(np.sum(np.log(d) + (d - 1.0) * lr
                             + np.log1p(-r ** d)))     # (k-2) folds into scale; shape only
    res = minimize_scalar(nll, bounds=(0.5, d_max), method="bounded")
    return float(res.x)


def _kl_vonmises(mu1, k1, mu2, k2):
    from scipy.special import i0e, i1e
    A1 = float(i1e(k1) / i0e(k1)) if k1 > 0 else 0.0
    log_i0 = lambda k: float(np.log(i0e(k)) + k)
    return A1 * (k1 - k2 * np.cos(mu1 - mu2)) + (log_i0(k2) - log_i0(k1))


def _vonmises_fit(theta):
    c, s = float(np.mean(np.cos(theta))), float(np.mean(np.sin(theta)))
    R = min(np.hypot(c, s), 1 - 1e-9)
    mu = np.arctan2(s, c)
    kappa = R * (2.0 - R * R) / (1.0 - R * R)         # Banerjee approx
    return float(mu), float(max(kappa, 1e-6))


def _knn_bruteforce(P, k, chunk=4096):
    """Exact euclidean k-NN (self excluded) via chunked BLAS Gram. Used instead
    of cKDTree because kd-trees degenerate to brute force AND lose accuracy in
    high ambient D (4096) — the matmul path is faster there and lets DANCo scale
    to larger n. Returns (dist (m,k), idx (m,k))."""
    P = np.ascontiguousarray(P, np.float64)
    m = len(P)
    sq = np.einsum("ij,ij->i", P, P)
    dist = np.empty((m, k)); idx = np.empty((m, k), np.int64)
    for s in range(0, m, chunk):
        e = min(s + chunk, m)
        d2 = sq[s:e, None] - 2.0 * (P[s:e] @ P.T) + sq[None, :]
        d2[np.arange(e - s), np.arange(s, e)] = np.inf        # exclude self
        part = np.argpartition(d2, k, axis=1)[:, :k]
        rows = np.arange(e - s)[:, None]
        pd = d2[rows, part]
        order = np.argsort(pd, axis=1)
        idx[s:e] = part[rows, order]
        dist[s:e] = np.sqrt(np.maximum(pd[rows, order], 0.0))
    return dist, idx


def _danco_stats(P, k, n_pairs, rng):
    """(d_norm_mle, mu, kappa) for a point cloud P via k-NN norm ratios + angles
    between neighbour-direction vectors."""
    P = np.asarray(P, np.float64)
    m = len(P)
    dist, nbr = _knn_bruteforce(P, k)                 # exact, high-D-correct
    ratios = dist[:, 0] / np.maximum(dist[:, -1], 1e-12)
    d_norm = _norm_mle_id(ratios)
    # angles between neighbour directions (cap total pairs)
    pairs = min(n_pairs, m * (k * (k - 1) // 2))
    per_pt = max(1, pairs // m)
    thetas = []
    for i in range(m):
        V = P[nbr[i]] - P[i]
        V /= np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
        a = rng.integers(0, k, size=per_pt)
        b = rng.integers(0, k, size=per_pt)
        ok = a != b
        if not np.any(ok):
            continue
        cos = np.clip(np.sum(V[a[ok]] * V[b[ok]], axis=1), -1, 1)
        thetas.append(np.arccos(cos))
    theta = np.concatenate(thetas) if thetas else np.array([np.pi / 2])
    mu, kappa = _vonmises_fit(theta)
    return d_norm, mu, kappa


def _danco_reference(d, k, n_ref, n_pairs, rng):
    """Stats for n_ref points uniform in the d-ball (matched n,k -> same finite-n
    bias as the data, which is what calibrates the estimate)."""
    g = rng.standard_normal((n_ref, d))
    g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
    radius = rng.random(n_ref) ** (1.0 / d)
    return _danco_stats(g * radius[:, None], k, n_pairs, rng)


def danco(X, k=10, d_max=None, n_sample=2000, n_ref=1500, n_pairs=40000,
          w_angle=1.0, return_curve=False, rng=None) -> dict:
    """DANCo intrinsic dimension (Ceruti et al. 2014): combine nearest-neighbour
    NORM concentration and pairwise ANGLE concentration, then calibrate against
    matched-n synthetic d-ball references. Because the references carry the SAME
    finite-n bias as the data, matching the real (d_norm, kappa) to the reference
    curves INVERTS the high-d underestimation that LB/TwoNN suffer. d_norm_biased
    is reported alongside so the correction is auditable. No N x N.
    """
    rng = np.random.default_rng(rng)
    X = np.asarray(X, np.float64)
    n = len(X)
    idx = rng.choice(n, min(n_sample, n), replace=False)
    d_norm, mu_r, kap_r = _danco_stats(X[idx], k, n_pairs, rng)
    if d_max is None:
        d_max = int(min(X.shape[1], max(8, 4 * d_norm), 100))
    grid = list(range(1, d_max + 1))
    refs, best, best_obj = {}, None, np.inf
    for d in grid:
        dn, mu, kap = _danco_reference(d, k, n_ref, n_pairs, rng)
        kl = _kl_vonmises(mu_r, kap_r, mu, kap)
        obj = ((d_norm - dn) / max(1.0, dn)) ** 2 + w_angle * max(kl, 0.0)
        refs[d] = {"d_norm_ref": dn, "kappa_ref": kap, "kl_angle": float(kl),
                   "obj": float(obj)}
        if obj < best_obj:
            best_obj, best = obj, d
    # identifiability: range of d whose objective is within 10% of the curve's
    # span above the minimum — narrow = d sharply pinned, wide = unresolved
    gobj = np.array([refs[d]["obj"] for d in grid], float)
    margin = best_obj + 0.10 * (float(gobj.max()) - best_obj)
    within = [grid[i] for i in range(len(grid)) if gobj[i] <= margin]
    out = {"d": (float(best) if best else None),
           "d_norm_biased": float(d_norm), "kappa_real": float(kap_r),
           "d_identifiable_range": ([int(min(within)), int(max(within))]
                                    if within else None),
           "k": int(k), "d_max": int(d_max), "n_sample": int(len(idx)),
           "objective_at_best": float(best_obj)}
    if return_curve:
        out["obj_curve"] = {int(d): float(refs[d]["obj"]) for d in grid}
        out["d_norm_ref_curve"] = {int(d): float(refs[d]["d_norm_ref"]) for d in grid}
    return out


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
    "morans_i", "empirical_variogram", "neff_blocks",
    "block_bootstrap_cells", "percentile_ci", "permanova",
    "detection_bracket",
    "eckmann_ruelle_ceiling", "fisher_separability", "ph_dimension", "danco",
]
