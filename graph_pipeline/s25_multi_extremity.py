"""
Step 25: MULTI-EXTREMITY — places at the extreme of the most axes  (standalone)
==============================================================================
Registered 2026-08-04 (v2/ANALYSIS_REFRAME.md §5b (iii)) as a PRIMARY instrument
that REPLACES the K=48 archetype layer as the "most characterful places" answer.
No K, no partition, no convex-hull convention: every place is ranked by HOW MANY
registered axes it sits at the extreme of, and carries an interpretable signature
("axis03+ axis11- axis27+") so rare COMBINATIONS become findable.

WHAT IS MEASURED
----------------
* per IMAGE and per PLACE (h3 unit): the count of axes on which it is extreme,
  under a CRISP threshold |z| > tau (user decision 2026-08-04 — "extreme on 7
  axes" is a sentence a reader understands), with a REGISTERED SENSITIVITY SWEEP
  over tau (default 1.5 / 2.0 / 2.5 / 3.0) reported as a TABLE. There is no
  single headline number: every count/verdict is quoted with its tau.
* ROBUST z (median / 1.4826*MAD), never mean/sd. Justification: the axis scores
  are population-z-scored MCCA consensus projections whose marginals are NOT
  gaussian — they are heavy-tailed (a small population of capture-artifact frames
  sits far out; forensics F10) and the place-level aggregate is skewed. With
  mean/sd the very outliers that define "extreme" inflate sigma and MASK everyone
  else (0% breakdown), so the extreme COUNT would be a function of a handful of
  glitch frames. median/MAD has a 50% breakdown point; the 1.4826 scaling keeps
  tau in gaussian-equivalent sigma units so a reader's "2 sigma" intuition
  survives. A zero MAD on any axis is FATAL (a degenerate axis cannot be
  thresholded), never silently patched.
* per PLACE the axis value is the MEDIAN over the place's frames (robust to the
  same tail), floored at --min-frames; robust-z is then taken ACROSS PLACES
  (the comparison the question actually asks).

THE NULL IS THE INSTRUMENT (load-bearing, spec-registered)
----------------------------------------------------------
Counting extremes is trivial; the claim "this place is extreme on more axes than
chance explains" is the whole content. TWO nulls, both exact PERMUTATIONS of the
observed per-axis values (so every axis's marginal — and therefore the exact
number of extreme places per axis — is preserved, and only the CO-OCCURRENCE
across axes is destroyed):

  1. `indep` — the registered null: each axis shuffled INDEPENDENTLY across
     places. Tests co-occurrence against "axes unrelated".
  2. `copula` — a gaussian-copula shuffle carrying the observed place-level
     SPEARMAN correlation of the axes (rank-mapped back onto the same observed
     values, hence still a permutation). Tests co-occurrence against "the axis
     basis's own LINEAR dependence explains it". A gaussian copula has ZERO tail
     dependence, so beating this null is genuine EXTREME co-occurrence, not a
     restatement of a dominant shared factor.

  WHY BOTH: an independent shuffle CANNOT absorb genuine cross-axis correlation
  — if the axes share a factor, places high on that factor really are extreme on
  many axes at once, and the independent null (correctly) calls that a surplus.
  The registered axes are not orthogonal at the place level, so the independent
  null alone would report a redundancy of the BASIS as a property of the
  TERRITORY. A place / combination is declared `multi_extreme` only when it
  beats BOTH nulls at BH-FDR q <= alpha. The independent-null column is kept
  visible everywhere so the gap between the two nulls is readable.

  Both nulls are drawn WITHIN SIZE STRATA (quantile bins of frames-per-place) by
  default: a place with few frames has a noisy median on EVERY axis at once, which
  manufactures multi-extremity out of sampling noise — a co-occurrence generator
  the un-stratified shuffle does not absorb. The battery certifies exactly this
  (`size_noise` case, with an un-stratified teeth row).

  P-VALUES: the null is exchangeable across places within a stratum (each draw
  reassigns values uniformly at random inside the stratum), so null counts are
  POOLED within stratum (B x U_s draws) — the primary p resolves far below the
  1/(B+1) per-place floor. Consequence, stated plainly: the pooled p depends only
  on (stratum, count), so BH selects a COUNT THRESHOLD per stratum. That is the
  honest form of the question ("more axes than the null explains"), not a defect.
  A per-place own-draw p and the EXACT Poisson-binomial tail (available in closed
  form for the independent null, since a within-stratum permutation gives each
  place probability K_{a,s}/U_s on axis a, independently across axes) are both
  reported as cross-checks; the battery gates BOTH agreements
  (`shuffled_null_matches_exact_poisson_binomial` and
  `own_draw_p_agrees_with_pooled`).

  CONJUNCTION: the two nulls are combined by the INTERSECTION-UNION p
  max(p_indep, p_copula) and BH is run ONCE on that, because intersecting two
  separately-BH'd rejection sets is NOT FDR-controlled (V shrinks but |R| shrinks
  faster). The per-null q columns stay in the table as diagnostics; the
  `multi_extreme` decision is the single BH on the max-p. The tau sweep is a
  SENSITIVITY family, not a menu: only tau[0] rows are `tau_role="primary"`,
  every other tau is stamped `sensitivity` in the parquet.

COMBINATIONS (a claim about the TERRITORY, so chance-corrected)
--------------------------------------------------------------
Which SETS of (axis, pole) co-occur at the extreme more than the nulls predict.
The hypothesis space is the A-PRIORI GRID, fixed before any data is seen: every
pole set of size `order` drawn from DISTINCT axes, |family| = C(A, order) *
2**order (1,984 pairs / 39,680 triples at A=32). It is NOT the realized set:
admitting a combination on its observed count and then testing that same count
makes both the p-values and the multiplicity denominator selection-biased, which
on a pure-null heavy-tailed field declared 12 of 12 screened order-3 sets
significant (the whole table was noise). --min-combo-count is now a DISPLAY
filter on the emitted table only; it never touches the family, the statistic or
the correction.

MULTIPLICITY: a permutation MAX-STATISTIC (Westfall-Young single-step), not BH.
Per null draw the whole a-priori grid is counted and the maximum surprise score
S = -log10 P(Poisson(E_indep) >= count) is retained; a combination's family-wise
p is the fraction of draws whose grid MAXIMUM reached its observed score. This
controls FWER over the a-priori family exactly, needs no p resolution below
alpha/|family| (BH there would need ~10^6 draws to reject anything and would
therefore reject nothing, including true signal), and is immune to screening by
construction. The Poisson term is only a SCALE (it makes combinations with very
different expectations comparable); the permutation does the calibration, so the
test is exact whatever the Poisson approximation error. E is floored at
COMBO_LAMBDA_FLOOR so one occurrence of a near-impossible set cannot own the
family maximum. Conjunction over the two nulls stays FWER-controlled (a false
rejection must occur under both). Order 2 by default; order 3 available
(--combo-order 3). Both orders are certified.

PREVALENCE CEILING (measured, not assumed)
------------------------------------------
Extremity here is RELATIVE (robust z across places) and both nulls are fitted to
the observed matrix INCLUDING the signal, so a signature shared by a large
minority of places stops being extreme by construction. The battery plants a
high-prevalence signature (CERT_PARAMS n_plant_high / U) as a FAIL row and
reports the whole recovery-vs-prevalence curve as an INFO row, so the ceiling is
a measured, quotable property of the instrument rather than a surprise.

CERTIFICATION IS THE GATE (known-answer battery; synthetic_validation.py doctrine)
----------------------------------------------------------------------------------
`certify` runs synthetic axis fields through the SAME core estimator used on real
data: (a) PLANTED co-extreme places (a known set extreme on k axes at once) which
must be recovered at high precision AND recall, plus a planted SIGNATURE whose
combination must surface; (b) an INDEPENDENT-axes field where the instrument must
find NO significant multi-extremity (false-positive guard) and where the exact
Poisson-binomial tail must match the shuffled one; (c) a CORRELATED-axes field
(shared factor) — naive counting over-fires, the copula null absorbs it and the
conjunction verdict stays silent (the independent-null over-fire is reported as
INFO, because it is the mathematically expected behaviour); (d) a HEAVY-TAILED
field where a nominal-gaussian count expectation over-fires but the
marginal-preserving shuffle absorbs it; (e) a SIZE-NOISE field certifying the
strata (with an un-stratified teeth row that must over-fire). Verdicts are
REFUSED until a matching-fingerprint certification exists: uncertified runs still
export every table (report-only, UNCERTIFIED banner) — graceful, never silent.

NOT in run_pipeline.STEPS; run explicitly (anchor variant only):
    LANDSCAPE_VARIANT=7b REDUCTION_TAG=native4096 \
        conda run -n baukultur_vpr python s25_multi_extremity.py certify
    LANDSCAPE_VARIANT=7b REDUCTION_TAG=native4096 \
        conda run -n baukultur_vpr python s25_multi_extremity.py run
Stages (checkpoint-driven, each skips existing outputs; --force rebuilds):
    score | null | combinations | report | run (= all four) | certify | status
Outputs -> $OUTPUT_DIR/multi_extremity/  (variant-scoped, tag-suffixed)
    multi_extremity_images_{tag}.parquet    per-image RAW counts + pole bitmasks
                                            (UNCORRECTED — see below)
    multi_extremity_score_{tag}.npz         place matrix, codes, realized combos
    multi_extremity_null_{tag}.npz          null accumulators (both nulls, all tau)
    multi_extremity_places_{tag}.parquet    RANKED places (the deliverable row)
    multi_extremity_combos_{tag}.parquet    chance-corrected combination table
    multi_extremity_samples_{tag}.parquet   frame list for downstream captioning
    multi_extremity_report_{tag}.{json,md}
    (.meta.json provenance sidecars live in the meta/ SUBDIR, so nothing that
     globs multi_extremity/*.json swallows them alongside the report)
Certification artifacts: $MULTIEXT_CERT_DIR (default outputs_synthetic/multiext_battery/)

THE IMAGE-LEVEL TABLE CARRIES NO NULL (stated, not implied)
-----------------------------------------------------------
The entire null / multiplicity / certification apparatus is PLACE-level. The
per-image parquet exports `n_extreme_raw_tau*` and the pole bitmasks and nothing
else: raw counts, no null, no BH, no certification coverage. The columns are
named `*_raw` and the sidecar says so, because "this frame is extreme on 9 axes"
is exactly the sentence this module's doctrine forbids without a null. Image and
place counts are z-scored against DIFFERENT reference distributions (frames vs
places) and are never comparable, which is why the sweep table labels the image
column raw.
Selftest (CPU-only, tiny synthetic, no real artifacts, no GPU, no network):
    python s25_multi_extremity.py --selftest
"""

from __future__ import annotations

import os
import sys
import json
import time
import shutil
import hashlib
import inspect
import argparse
import tempfile
import itertools
import subprocess

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import config          # noqa: E402
import interp_common   # noqa: E402
import rigor           # noqa: E402

# --- instrument defaults (registered) --------------------------------------
DEFAULT_TAUS = (1.5, 2.0, 2.5, 3.0)   # the registered sensitivity sweep
DEFAULT_TAU = 2.0                     # primary tau (reported first; never alone)
DEFAULT_UNIT = "h3_r6"
DEFAULT_MIN_FRAMES = 30               # place floor: fewer frames => noisy median
DEFAULT_N_NULL = 999
DEFAULT_ALPHA = 0.05
DEFAULT_N_STRATA = 5                  # size strata for the shuffles
MIN_STRATUM_UNITS = 40                # collapse strata below this
DEFAULT_COMBO_ORDER = 2
DEFAULT_MIN_COMBO_COUNT = 3           # DISPLAY filter on the emitted table ONLY
DEFAULT_MAX_COMBOS = 100_000          # refusal guard on the A-PRIORI family size
COMBO_LAMBDA_FLOOR = 1e-4             # expectation floor for the surprise score
DEFAULT_N_SAMPLE_PLACES = 200
DEFAULT_N_SAMPLE_FRAMES = 12
MAD_SCALE = 1.4826                    # MAD -> gaussian-equivalent sigma
MAX_AXES = 64                         # pole bitmasks are uint64 pairs

# --- certification (the gate) ----------------------------------------------
CERT_DIR_DEFAULT = os.path.join(BASE, "outputs_synthetic", "multiext_battery")
CERT_REPORT_NAME = "multiext_certification.json"
CERT_MARKER_NAME = "MULTIEXT_BATTERY_CERTIFIED.marker"

# A (n axes) and the combination ORDERS are part of the certified GEOMETRY, not
# just a speed knob: a verdict on a real run whose (n_axes, combo_order) falls
# outside what the battery exercised is REFUSED (_verdict_allowed). A=32 because
# the registered axis atlas has exactly 32 axis_* columns; combo_orders covers
# BOTH the order-2 co-occurrence-matmul branch (the production default) and the
# order-3 chunked-AND branch.
CERT_PARAMS_FULL = dict(scale="full", U=1200, A=32, n_null=499, tau=2.0,
                        alpha=0.05, n_strata=5, combo_order=3,
                        combo_orders=(2, 3), min_combo_count=3,
                        n_plant=40, n_plant_high=240, k_plant=8, delta=3.0,
                        rho=0.5, df_t=3.0, seed=0)
# tiny = the SAME geometry (A, k_plant, plant fractions) with half the places
# and a third of the draws — a smoke run, not a different regime. A tiny scale
# with a much smaller A silently changes the detection problem (the null count
# mean scales with A, the planted count with k_plant), so its "known answers"
# stop being the known answers of the deployed instrument. Speed now comes from
# U and n_null only; the a-priori grid is counted by a sparsity-scaled matmul.
CERT_PARAMS_TINY = dict(scale="tiny", U=600, A=32, n_null=149, tau=2.0,
                        alpha=0.05, n_strata=5, combo_order=3,
                        combo_orders=(2, 3), min_combo_count=3,
                        n_plant=30, n_plant_high=120, k_plant=8, delta=3.0,
                        rho=0.5, df_t=3.0, seed=0)

# Gate tolerances (registered; part of the certification fingerprint).
CERT_TOL = dict(
    planted_min_precision=0.85,     # BH-significant places that are truly planted
    planted_min_recall=0.60,        # planted places recovered
    planted_combo_min_lift=2.0,     # planted signature's lift vs BOTH nulls
    # Place recall at the 20%-prevalence plant. Registered at "a non-trivial
    # minority still recovered", NOT at the 3.3%-corner value: the measured
    # curve at the production geometry (A=32, U=1200) is recall 0.80 @3% ->
    # 0.70 @10% -> 0.25 @20% -> 0.00 @30%, so this floor genuinely discriminates
    # a working instrument from one that has fallen off its ceiling.
    planted_combo_high_prev_min_recall=0.15,
    fp_max_frac=0.01,               # false-positive guard: sig places / U
    fp_teeth_min_mean_p=0.25,       # pooled p must not collapse on a null field
    analytic_vs_empirical_max=0.05, # |exact Poisson-binomial p - pooled p|
    own_vs_pooled_min_spearman=0.90,     # own-draw p must track the pooled p
    own_vs_pooled_max_mean_abs_diff=0.05,
    heavy_tail_min_naive_overfire=1.5,   # observed/nominal-gaussian mean count
    correlated_min_indep_overfire=5,     # teeth: indep null MUST fire there
    size_noise_min_unstrat_overfire=5,   # teeth: unstratified MUST fire there
    # SPECIFICITY of the combination table. The multiplicity control is
    # family-wise over the a-priori grid, so ANY significant combination on a
    # pure-null field is a family-wise error, not a tolerable FDR share: the cap
    # is an absolute count, never a fraction of the (huge) grid.
    combo_fp_max_count=0,
)


def log(m):
    print(f"[s25] {m}", flush=True)


def _die(msg):
    print(f"[s25] FATAL: {msg}", file=sys.stderr, flush=True)
    sys.exit(1)


# ===========================================================================
# Core estimator (FINGERPRINTED — touching these invalidates certification)
# ===========================================================================
def robust_z_columns(M):
    """Column-wise robust z: (x - median) / (MAD_SCALE * MAD).

    Robust rather than mean/sd because the axis marginals are heavy-tailed and
    a 0%-breakdown scale estimate lets the outliers that DEFINE extremity mask
    it (module docstring). A zero MAD is FATAL: a constant axis cannot be
    thresholded and silently returning +-inf/0 would corrupt every count.
    Returns (Z, med, mad_scaled).
    """
    M = np.asarray(M, dtype=np.float64)
    if M.ndim != 2:
        raise ValueError("robust_z_columns expects a 2-D (units, axes) matrix")
    med = np.median(M, axis=0)
    mad = MAD_SCALE * np.median(np.abs(M - med), axis=0)
    bad = ~np.isfinite(mad) | (mad <= 0)
    if bad.any():
        raise ValueError(
            f"axes {np.flatnonzero(bad).tolist()} have zero/non-finite MAD — "
            f"degenerate axis (constant over the aggregation units). Refusing to "
            f"threshold; drop the axis or fix the input.")
    return (M - med) / mad, med, mad


def extreme_codes(Z, tau):
    """int8 codes: +1 extreme high, -1 extreme low, 0 not extreme (|z| > tau)."""
    Z = np.asarray(Z, dtype=np.float64)
    c = np.zeros(Z.shape, np.int8)
    c[Z > tau] = 1
    c[Z < -tau] = -1
    return c


def pole_matrix(codes):
    """(U, A) codes -> (U, 2A) bool over signed poles; pole index = 2*a + (0 '+',
    1 '-'). The two poles of one axis are mutually exclusive by construction."""
    U, A = codes.shape
    E = np.zeros((U, 2 * A), bool)
    E[:, 0::2] = codes > 0
    E[:, 1::2] = codes < 0
    return E


def pole_name(j, axis_names=None):
    a, s = divmod(int(j), 2)
    nm = axis_names[a] if axis_names is not None else f"axis{a + 1:02d}"
    return f"{nm}{'+' if s == 0 else '-'}"


def signature_string(code_row, axis_names=None):
    """"axis03+ axis11- axis27+" — the row a reader can act on. Axes in index
    order; empty string when the place is extreme on nothing."""
    parts = []
    for a, c in enumerate(np.asarray(code_row)):
        if c > 0:
            parts.append(pole_name(2 * a, axis_names))
        elif c < 0:
            parts.append(pole_name(2 * a + 1, axis_names))
    return " ".join(parts)


def size_strata(sizes, n_strata):
    """Quantile bins of frames-per-place, collapsed so every stratum keeps at
    least MIN_STRATUM_UNITS places (a stratum too small makes its permutation
    degenerate and its pooled null unusable). Returns (strata int32, k_eff)."""
    sizes = np.asarray(sizes, dtype=np.float64)
    U = sizes.size
    k = int(max(1, min(int(n_strata), U // MIN_STRATUM_UNITS)))
    if k <= 1:
        return np.zeros(U, np.int32), 1
    edges = np.quantile(sizes, np.linspace(0.0, 1.0, k + 1)[1:-1])
    s = np.searchsorted(edges, sizes, side="right").astype(np.int32)
    uniq, inv = np.unique(s, return_inverse=True)
    # a stratum starved by ties is merged into its neighbour (deterministic)
    while True:
        cnt = np.bincount(inv, minlength=len(uniq))
        small = np.flatnonzero(cnt < MIN_STRATUM_UNITS)
        if small.size == 0 or len(uniq) == 1:
            break
        j = int(small[0])
        tgt = j - 1 if j > 0 else 1
        inv[inv == j] = tgt
        uniq2, inv = np.unique(inv, return_inverse=True)
        uniq = np.arange(len(uniq2))
    return inv.astype(np.int32), int(inv.max()) + 1


def spearman_corr(M):
    """Place-level Spearman correlation of the axes (rank Pearson). Used only to
    parameterise the copula null; rank-based so a handful of extreme places
    cannot dictate the dependence structure the null must reproduce."""
    M = np.asarray(M, dtype=np.float64)
    R = np.apply_along_axis(lambda v: np.argsort(np.argsort(v)).astype(np.float64),
                            0, M)
    R -= R.mean(axis=0)
    sd = R.std(axis=0)
    if np.any(sd <= 0):
        raise ValueError("constant axis in spearman_corr — degenerate input")
    R /= sd
    return (R.T @ R) / R.shape[0]


def _copula_cholesky(M, jitter=1e-8):
    """Gaussian-copula factor from the Spearman matrix: rho_pearson =
    2 sin(pi rho_spearman / 6), eigenvalue-clipped to PSD, unit-diagonalised."""
    rs = np.clip(spearman_corr(M), -1.0, 1.0)
    P = 2.0 * np.sin(np.pi * rs / 6.0)
    P = 0.5 * (P + P.T)
    w, V = np.linalg.eigh(P)
    w = np.clip(w, 1e-10, None)
    P = (V * w) @ V.T
    d = np.sqrt(np.clip(np.diag(P), 1e-12, None))
    P = P / np.outer(d, d)
    return np.linalg.cholesky(P + jitter * np.eye(P.shape[0]))


def _sorted_codes_by_stratum(codes, values, strata, k_strata):
    """Per stratum: the stratum's codes for each axis, ordered by ASCENDING
    observed value. Both nulls are index maps into these arrays, which is what
    makes them exact permutations (marginals — and the per-axis extreme COUNT —
    preserved by construction)."""
    out = []
    for s in range(k_strata):
        m = np.flatnonzero(strata == s)
        o = np.argsort(values[m], axis=0, kind="stable")
        out.append((m, np.take_along_axis(codes[m], o, axis=0)))
    return out


def draw_null_codes(sorted_by_stratum, U, A, kind, rng, chol=None):
    """One null draw of the (U, A) code matrix.

    kind='indep'  : each axis permuted independently within its stratum.
    kind='copula' : within-stratum ranks of a N(0, R) draw index the sorted
                    codes — same marginals, observed LINEAR dependence imposed,
                    zero tail dependence.
    """
    out = np.zeros((U, A), np.int8)
    for m, sc in sorted_by_stratum:
        n = m.size
        if kind == "indep":
            out[m] = rng.permuted(sc, axis=0)
        elif kind == "copula":
            if chol is None:
                raise ValueError("copula null needs a cholesky factor")
            g = rng.standard_normal((n, A)) @ chol.T
            r = np.argsort(np.argsort(g, axis=0), axis=0)
            out[m] = np.take_along_axis(sc, r, axis=0)
        else:
            raise ValueError(f"unknown null kind {kind!r}")
    return out


def poisson_binomial_sf(p, counts_max):
    """P(X >= c) for c = 0..counts_max, X = sum of independent Bernoulli(p_a).
    Exact DP — the closed form of the INDEPENDENT within-stratum permutation
    null (each place is extreme on axis a with probability K_{a,s}/U_s)."""
    p = np.asarray(p, dtype=np.float64)
    pmf = np.zeros(len(p) + 1)
    pmf[0] = 1.0
    for pa in p:
        pmf[1:] = pmf[1:] * (1.0 - pa) + pmf[:-1] * pa
        pmf[0] *= (1.0 - pa)
    sf = np.cumsum(pmf[::-1])[::-1]
    return np.clip(sf[:counts_max + 1], 0.0, 1.0)


def n_combo_hypotheses(A, order):
    """|a-priori family| = C(A, order) * 2**order — every pole set of size
    `order` from DISTINCT axes (the two poles of one axis are mutually exclusive,
    so a same-axis set is not a testable hypothesis). Fixed before any data is
    seen: 1,984 pairs / 39,680 triples at A=32, 16,192 triples at A=24."""
    from math import comb
    return int(comb(int(A), int(order))) * (2 ** int(order))


def combo_family(A, order, max_combos=DEFAULT_MAX_COMBOS):
    """The A-PRIORI hypothesis grid as an (m, order) int16 pole-index array,
    deterministic order, poles ascending within a row.

    This REPLACES enumerating the realized combinations. Screening candidates on
    their observed count and then testing that same count is a selection bias in
    both the p-value and the multiplicity denominator — measured on a pure-null
    heavy-tailed field it declared 12 of 12 admitted order-3 sets significant.
    Enumerating the family instead also makes the observed and the null counts
    come out of the SAME counter (`combo_counts`), so they cannot diverge.
    """
    A, order = int(A), int(order)
    if order < 2:
        raise ValueError("combination order must be >= 2")
    if order > A:
        return np.zeros((0, order), np.int16)
    m = n_combo_hypotheses(A, order)
    if m > int(max_combos):
        raise ValueError(
            f"the a-priori order-{order} family over {A} axes has {m:,} "
            f"hypotheses, above --max-combos {int(max_combos):,}. Refusing to "
            f"test a family this size (raise --max-combos deliberately, or lower "
            f"--combo-order). The family is NEVER silently truncated: a truncated "
            f"family is a screened family.")
    rows = np.empty((m, order), np.int16)
    i = 0
    for axes in itertools.combinations(range(A), order):
        for signs in itertools.product((0, 1), repeat=order):
            for j, (a, s) in enumerate(zip(axes, signs)):
                rows[i, j] = 2 * a + s
            i += 1
    assert i == m
    return rows


def combo_counts(E, idx, order, chunk=4096):
    """Counts of the given combinations in a (U, 2A) pole matrix.

    THE one counter: observed and null counts both come from here, so a place
    with many active poles cannot be counted by two different rules (an earlier
    design enumerated the observed counts per place with a 24-pole cap while the
    null counted every pole, and silently disagreed by 3x on wide places).

    order 2 : the (2A x 2A) co-occurrence matmul — 2A <= 128, never an N x N
              over the corpus.
    order 3 : per leading pole i, restrict to the places carrying i and take that
              submatrix's co-occurrence matmul -> counts for every (i, j, k) at
              once. Cost is sum_i n_i * (2A)^2 with n_i the places carrying pole
              i, i.e. it scales with the SPARSITY of extremity rather than with
              the family size, which is what makes a full 39,680-hypothesis grid
              affordable for every one of B null draws.
    order >3: generic bounded-chunk AND (kept for completeness; the CLI exposes
              only 2 and 3, and both fast paths are gated against this reference
              in --selftest).
    """
    if idx.shape[0] == 0:
        return np.zeros(0, np.int64)
    P = E.shape[1]
    if order == 2:
        F = E.astype(np.float32)
        C = F.T @ F
        return C[idx[:, 0], idx[:, 1]].astype(np.int64)
    if order == 3:
        out = np.zeros(idx.shape[0], np.int64)
        lead = idx[:, 0]
        for i in np.unique(lead):
            sel = np.flatnonzero(lead == i)
            rows = np.flatnonzero(E[:, int(i)])
            if rows.size == 0:
                continue
            Fi = E[rows].astype(np.float32)
            Ci = Fi.T @ Fi                      # (P, P) counts of (i, j, k)
            out[sel] = Ci[idx[sel, 1], idx[sel, 2]].astype(np.int64)
        return out
    out = np.empty(idx.shape[0], np.int64)
    for s in range(0, idx.shape[0], chunk):
        sl = idx[s:s + chunk]
        acc = E[:, sl[:, 0]]
        for j in range(1, order):
            acc = acc & E[:, sl[:, j]]
        out[s:s + chunk] = acc.sum(axis=0)
    return out


def combo_score(counts, exp_ref):
    """Surprise score S = -log10 P(Poisson(E) >= count), the statistic whose
    per-draw grid MAXIMUM calibrates the family-wise p.

    Why a score and not the raw count: the grid mixes combinations whose null
    expectations differ by orders of magnitude, and a raw-count maximum would be
    owned by the few high-prevalence poles. Why this is still EXACT: the Poisson
    term is a fixed monotone rescaling applied identically to observed and null
    counts — the permutation distribution of the maximum does the calibrating, so
    the test does not inherit the Poisson approximation error. E is floored at
    COMBO_LAMBDA_FLOOR so one occurrence of a near-impossible set cannot own the
    maximum (a floor RAISES p, i.e. it is conservative)."""
    from scipy.special import gammainc
    c = np.asarray(counts, dtype=np.float64)
    lam = np.maximum(np.asarray(exp_ref, dtype=np.float64), COMBO_LAMBDA_FLOOR)
    # P(Poisson(lam) >= k) = gammainc(k, lam) (regularized lower incomplete gamma)
    p = np.where(c <= 0, 1.0, gammainc(np.maximum(c, 1.0), lam))
    return -np.log10(np.maximum(p, 1e-300))


def observed_stats(M, tau, combo_order, max_combos, strata=None, k_strata=None):
    """Observed layer for one tau: robust z -> codes -> counts -> the a-priori
    combination grid with its observed counts and its independent-null reference
    expectation. Pure function of the place matrix (no null draws, no I/O)."""
    Z, med, mad = robust_z_columns(M)
    codes = extreme_codes(Z, tau)
    E = pole_matrix(codes)
    counts = (codes != 0).sum(axis=1).astype(np.int32)
    U, A = codes.shape
    cidx = combo_family(A, combo_order, max_combos)
    ccnt = combo_counts(E, cidx, combo_order)
    if strata is None:
        strata, k_strata = np.zeros(U, np.int32), 1
    exp_ref = analytic_indep_combo_expected(codes, cidx, strata, int(k_strata))
    info = {"n_hypotheses": int(cidx.shape[0]),
            "n_realized_ge1": int((ccnt > 0).sum()),
            "family": f"C({A},{combo_order})*2**{combo_order}"}
    return {"Z": Z, "med": med, "mad": mad, "codes": codes, "E": E,
            "counts": counts, "combo_idx": cidx, "combo_obs": ccnt,
            "combo_exp_ref": exp_ref, "combo_info": info}


def null_accumulate(M, codes, obs_counts, combo_idx, obs_combo, combo_exp_ref,
                    strata, k_strata, combo_order, n_null, seed, kind,
                    chol=None, progress_every=0):
    """B null draws -> the accumulators every downstream statistic needs.

    hist        (k_strata, A+1) pooled null count histogram per stratum
    unit_ge     (U,)  #draws whose own null count >= the observed count
    max_count   (B,)  per-draw maximum count over places (FWER-ish diagnostic)
    combo_ge/sum/sumsq (m,) per-combination accumulators over the a-priori grid
    combo_max_score (B,) per-draw MAXIMUM surprise score over the WHOLE a-priori
                grid — the Westfall-Young max statistic that makes the
                combination test family-wise-correct without needing a p
                resolution of alpha/|family|
    """
    U, A = codes.shape
    sorted_by = _sorted_codes_by_stratum(codes, M, strata, k_strata)
    rng = np.random.default_rng(seed)
    hist = np.zeros((k_strata, A + 1), np.int64)
    unit_ge = np.zeros(U, np.int64)
    max_count = np.zeros(n_null, np.int32)
    Mc = combo_idx.shape[0]
    combo_ge = np.zeros(Mc, np.int64)
    combo_sum = np.zeros(Mc, np.float64)
    combo_sumsq = np.zeros(Mc, np.float64)
    combo_max_score = np.zeros(n_null, np.float64)
    for b in range(n_null):
        nc = draw_null_codes(sorted_by, U, A, kind, rng, chol=chol)
        cnt = (nc != 0).sum(axis=1)
        for s in range(k_strata):
            hist[s] += np.bincount(cnt[strata == s], minlength=A + 1)
        unit_ge += (cnt >= obs_counts)
        max_count[b] = int(cnt.max()) if U else 0
        if Mc:
            cc = combo_counts(pole_matrix(nc), combo_idx, combo_order)
            combo_ge += (cc >= obs_combo)
            combo_sum += cc
            combo_sumsq += cc.astype(np.float64) ** 2
            combo_max_score[b] = float(combo_score(cc, combo_exp_ref).max())
        if progress_every and (b + 1) % progress_every == 0:
            log(f"    null[{kind}] draw {b + 1}/{n_null}")
    return {"hist": hist, "unit_ge": unit_ge, "max_count": max_count,
            "combo_ge": combo_ge, "combo_sum": combo_sum,
            "combo_sumsq": combo_sumsq, "combo_max_score": combo_max_score,
            "n_null": int(n_null)}


def pooled_pvalues(hist, obs_counts, strata, k_strata):
    """Pooled within-stratum empirical p = P(null count >= observed), using all
    B x U_s draws of the stratum (exchangeability under the permutation null).
    Also returns the stratum mean null count (the expected count per place)."""
    U = obs_counts.size
    p = np.ones(U)
    expected = np.zeros(U)
    for s in range(k_strata):
        m = np.flatnonzero(strata == s)
        h = hist[s].astype(np.float64)
        tot = h.sum()
        if tot <= 0:
            continue
        tail = np.cumsum(h[::-1])[::-1]                 # tail[c] = #(null >= c)
        c = np.clip(obs_counts[m], 0, len(h) - 1)
        p[m] = (tail[c] + 1.0) / (tot + 1.0)
        expected[m] = float((h * np.arange(len(h))).sum() / tot)
    return p, expected


def analytic_indep_pvalues(codes, obs_counts, strata, k_strata):
    """Exact Poisson-binomial tail of the INDEPENDENT within-stratum permutation
    null (closed form; the shuffled p must reproduce it — battery-gated)."""
    U, A = codes.shape
    p = np.ones(U)
    exp_ = np.zeros(U)
    for s in range(k_strata):
        m = np.flatnonzero(strata == s)
        if m.size == 0:
            continue
        pa = (codes[m] != 0).mean(axis=0)
        sf = poisson_binomial_sf(pa, A)
        p[m] = sf[np.clip(obs_counts[m], 0, A)]
        exp_[m] = float(pa.sum())
    return p, exp_


def analytic_indep_combo_expected(codes, combo_idx, strata, k_strata):
    """E[count] for each combination under the independent null: sum over strata
    of U_s * prod_j P(pole_j | stratum s)."""
    if combo_idx.shape[0] == 0:
        return np.zeros(0)
    U, A = codes.shape
    exp_ = np.zeros(combo_idx.shape[0], np.float64)
    for s in range(k_strata):
        m = np.flatnonzero(strata == s)
        if m.size == 0:
            continue
        pp = pole_matrix(codes[m]).mean(axis=0)         # (2A,)
        pr = np.ones(combo_idx.shape[0], np.float64)
        for j in range(combo_idx.shape[1]):
            pr *= pp[combo_idx[:, j]]
        exp_ += m.size * pr
    return exp_


def analyze_place_matrix(M, sizes, taus, n_null, seed, alpha, n_strata,
                         combo_order, max_combos,
                         nulls=("indep", "copula"), axis_names=None,
                         progress_every=0):
    """The certifiable core: place matrix -> per-tau place table + combination
    table under BOTH nulls. The battery calls this directly on synthetic fields;
    the real stages call the same pieces and persist between them."""
    M = np.asarray(M, dtype=np.float64)
    U, A = M.shape
    strata, k_strata = size_strata(sizes, n_strata)
    chol = _copula_cholesky(M) if "copula" in nulls else None
    out = {"n_units": U, "n_axes": A, "k_strata": k_strata,
           "strata": strata, "per_tau": []}
    for ti, tau in enumerate(taus):
        obs = observed_stats(M, tau, combo_order, max_combos, strata, k_strata)
        rec = {"tau": float(tau), "counts": obs["counts"],
               "codes": obs["codes"], "combo_idx": obs["combo_idx"],
               "combo_obs": obs["combo_obs"],
               "combo_exp_ref": obs["combo_exp_ref"],
               "n_hypotheses": obs["combo_info"]["n_hypotheses"], "nulls": {}}
        for kind in nulls:
            acc = null_accumulate(M, obs["codes"], obs["counts"],
                                  obs["combo_idx"], obs["combo_obs"],
                                  obs["combo_exp_ref"], strata,
                                  k_strata, combo_order, n_null,
                                  seed + 1009 * ti + (0 if kind == "indep" else 7),
                                  kind, chol=chol, progress_every=progress_every)
            rec["nulls"][kind] = _assemble_null(acc, obs, strata, k_strata)
        rec.update(_assemble_tau(rec, obs, strata, k_strata, alpha, nulls,
                                 axis_names))
        out["per_tau"].append(rec)
    return out


def _assemble_null(acc, obs, strata, k_strata):
    p_pool, expected = pooled_pvalues(acc["hist"], obs["counts"], strata,
                                      k_strata)
    p_own = (acc["unit_ge"] + 1.0) / (acc["n_null"] + 1.0)
    q = rigor.benjamini_hochberg(p_pool)
    n = float(acc["n_null"])
    combo_exp = acc["combo_sum"] / max(n, 1.0)
    combo_p = (acc["combo_ge"] + 1.0) / (n + 1.0)     # per-combo, UNCORRECTED
    var = np.maximum(acc["combo_sumsq"] / max(n, 1.0) - combo_exp ** 2, 0.0)
    # Family-wise (Westfall-Young single-step) p over the A-PRIORI grid: how
    # often did the MAXIMUM surprise score anywhere in the grid reach this
    # combination's observed score? No BH here on purpose — BH's denominator
    # would have to be the a-priori family size, and with B permutation draws the
    # p floor is 1/(B+1) >> alpha/|family|, so BH could never reject anything
    # (true signal included). The max statistic needs no such resolution.
    obs_score = combo_score(obs["combo_obs"], obs["combo_exp_ref"])
    ms = np.sort(np.asarray(acc["combo_max_score"], np.float64))
    ge = ms.size - np.searchsorted(ms, obs_score, side="left")
    combo_p_fwer = (ge + 1.0) / (n + 1.0)
    return {"p_pooled": p_pool, "p_own": p_own, "q": q, "expected": expected,
            "max_count": acc["max_count"], "combo_expected": combo_exp,
            "combo_sd": np.sqrt(var), "combo_p": combo_p,
            "combo_score": obs_score, "combo_p_fwer": combo_p_fwer,
            "combo_max_score": np.asarray(acc["combo_max_score"], np.float64),
            "n_null": int(acc["n_null"])}


def _assemble_tau(rec, obs, strata, k_strata, alpha, nulls, axis_names):
    counts = obs["counts"]
    p_exact, exp_exact = analytic_indep_pvalues(obs["codes"], counts, strata,
                                                k_strata)
    # PLACES: intersection-union p = max over nulls, BH ONCE. Intersecting two
    # separately-BH'd rejection sets does NOT control FDP (the numerator shrinks
    # but the denominator shrinks faster); max(p) is a valid p for the composite
    # null "at least one of the two nulls holds", so a single BH on it is
    # FDR-controlled for exactly the claim the conjunction makes.
    p_conj = np.zeros(counts.size)
    for kind in nulls:
        p_conj = np.maximum(p_conj, rec["nulls"][kind]["p_pooled"])
    q_conj = rigor.benjamini_hochberg(p_conj)
    sig = q_conj <= alpha
    # COMBINATIONS: family-wise per null, conjunction across nulls. A false
    # rejection has to survive BOTH family-wise procedures, so the conjunction is
    # FWER-controlled at alpha as well.
    combo_sig = np.ones(obs["combo_obs"].size, bool)
    for kind in nulls:
        combo_sig &= rec["nulls"][kind]["combo_p_fwer"] <= alpha
    prim = rec["nulls"][nulls[0]]
    excess = counts.astype(np.float64) - prim["expected"]
    sig_names = [signature_string(obs["codes"][u], axis_names)
                 for u in range(counts.size)]
    return {"p_exact_indep": p_exact, "expected_exact_indep": exp_exact,
            "p_conjunction": p_conj, "q_conjunction": q_conj,
            "multi_extreme": sig, "combo_multi_extreme": combo_sig,
            "excess": excess, "signatures": sig_names,
            "combo_expected_exact_indep": np.asarray(obs["combo_exp_ref"]),
            "n_multi_extreme": int(sig.sum()),
            "n_sig_per_null": {k: int((rec["nulls"][k]["q"] <= alpha).sum())
                               for k in nulls},
            "n_combo_sig_per_null":
                {k: int((rec["nulls"][k]["combo_p_fwer"] <= alpha).sum())
                 for k in nulls},
            "n_combo_multi_extreme": int(combo_sig.sum())}


# Fingerprinted sets (resolved by NAME at call time).
#  * ESTIMATOR: the code that produces real numbers — changing it stales the
#    certification AND every stage cache.
#  * BATTERY: the code that JUDGES the estimator (+ tolerances + geometry) —
#    changing it stales only the certification (a weakened battery must never
#    keep an old CERTIFIED verdict alive).
_ESTIMATOR_FUNC_NAMES = (
    "robust_z_columns", "extreme_codes", "pole_matrix", "signature_string",
    "size_strata", "spearman_corr", "_copula_cholesky",
    "_sorted_codes_by_stratum", "draw_null_codes", "poisson_binomial_sf",
    "n_combo_hypotheses", "combo_family", "combo_counts", "combo_score",
    "observed_stats", "null_accumulate",
    "pooled_pvalues", "analytic_indep_pvalues", "analytic_indep_combo_expected",
    "analyze_place_matrix", "_assemble_null", "_assemble_tau")
_BATTERY_FUNC_NAMES = ("_battery_field", "_battery_case", "_cert_checks")


def _estimator_fingerprint():
    h = hashlib.sha1()
    for name in _ESTIMATOR_FUNC_NAMES:
        h.update(inspect.getsource(globals()[name]).encode())
    return h.hexdigest()


def _battery_fingerprint():
    h = hashlib.sha1(_estimator_fingerprint().encode())
    for name in _BATTERY_FUNC_NAMES:
        h.update(inspect.getsource(globals()[name]).encode())
    h.update(repr(sorted(CERT_TOL.items())).encode())
    return h.hexdigest()


# --- atomic writes (a kill mid-write must never leave a truncated artifact a
# later skip/gate would trust) ----------------------------------------------
def _atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)
    os.replace(tmp, path)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _atomic_text(path, text):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)


def _atomic_savez(path, **arrays):
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def _atomic_parquet(path, table):
    import pyarrow.parquet as pq
    tmp = path + ".tmp.parquet"
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, path)


# ===========================================================================
# Certification battery
# ===========================================================================
def _cert_dir():
    return os.environ.get("MULTIEXT_CERT_DIR", CERT_DIR_DEFAULT)


def _row(check, status, measured, expected, note=""):
    return {"check": check, "status": status, "measured": measured,
            "expected": expected, "note": note}


def _battery_field(kind, p, rng):
    """One synthetic PLACE-level axis field with a known answer.

    planted        : iid axes + a known set of places pushed to the extreme on
                     k_plant random axes each (per-place random axes/signs).
    planted_combo  : iid axes + a known set sharing ONE signature (axes 0+,1-,2+)
                     -> the combination table must surface it.
    planted_combo_high_prev : the SAME signature at n_plant_high/U prevalence
                     (>= 20%) — the regime where a shared regime stops reading as
                     "extreme" because it moves the median/MAD and the copula
                     null is fitted to a matrix that contains it. Gated, so the
                     ceiling is measured instead of assumed.
    independent    : iid axes, nothing planted (false-positive guard).
    correlated     : one shared factor across axes (rho), nothing planted —
                     naive counting over-fires by construction.
    heavy_tail     : iid Student-t marginals, nothing planted — a nominal
                     gaussian count expectation over-fires; the marginal-
                     preserving shuffle must not.
    size_noise     : iid axes whose per-place scale grows as small places get
                     fewer frames (noise co-occurs across ALL axes) — certifies
                     the size strata.
    Returns (M, sizes, truth_places, truth_combo | None).
    """
    U, A = p["U"], p["A"]
    sizes = np.full(U, 1000.0)
    truth = np.zeros(U, bool)
    truth_combo = None
    if kind == "independent":
        M = rng.standard_normal((U, A))
    elif kind == "heavy_tail":
        M = rng.standard_t(p["df_t"], size=(U, A))
    elif kind == "correlated":
        f = rng.standard_normal((U, 1))
        M = (np.sqrt(p["rho"]) * f
             + np.sqrt(1.0 - p["rho"]) * rng.standard_normal((U, A)))
    elif kind == "size_noise":
        sizes = np.exp(rng.uniform(np.log(5.0), np.log(5000.0), U))
        scale = 1.0 + 6.0 / np.sqrt(sizes)
        M = rng.standard_normal((U, A)) * scale[:, None]
    elif kind == "planted":
        M = rng.standard_normal((U, A))
        pl = rng.choice(U, p["n_plant"], replace=False)
        truth[pl] = True
        for u in pl:
            ax = rng.choice(A, p["k_plant"], replace=False)
            sgn = rng.choice([-1.0, 1.0], p["k_plant"])
            M[u, ax] += p["delta"] * sgn
    elif kind in ("planted_combo", "planted_combo_high_prev"):
        M = rng.standard_normal((U, A))
        n_pl = p["n_plant"] if kind == "planted_combo" else p["n_plant_high"]
        pl = rng.choice(U, int(n_pl), replace=False)
        truth[pl] = True
        sig_axes = np.array([0, 1, 2])
        sig_sgn = np.array([1.0, -1.0, 1.0])
        for u in pl:
            M[u, sig_axes] += p["delta"] * sig_sgn
            extra = rng.choice(np.arange(3, A), max(p["k_plant"] - 3, 0),
                               replace=False)
            M[u, extra] += p["delta"] * rng.choice([-1.0, 1.0], extra.size)
        truth_combo = tuple(sorted(
            [2 * 0 + 0, 2 * 1 + 1, 2 * 2 + 0]))       # axis1+ axis2- axis3+
    else:
        raise ValueError(f"unknown battery field {kind!r}")
    return M, sizes, truth, truth_combo


def _battery_case(kind, p, seed_shift=0, n_strata=None, combo_order=None):
    """Run one battery field through the REAL core and summarise."""
    rng = np.random.default_rng(p["seed"] + seed_shift)
    M, sizes, truth, truth_combo = _battery_field(kind, p, rng)
    order = int(p["combo_order"] if combo_order is None else combo_order)
    res = analyze_place_matrix(
        M, sizes, [p["tau"]], p["n_null"], p["seed"] + seed_shift,
        p["alpha"], p["n_strata"] if n_strata is None else n_strata,
        order, DEFAULT_MAX_COMBOS)
    t0 = res["per_tau"][0]
    sig = t0["multi_extreme"]
    n_sig = int(sig.sum())
    tp = int((sig & truth).sum())
    precision = tp / n_sig if n_sig else float("nan")
    recall = tp / int(truth.sum()) if truth.any() else float("nan")
    # nominal-gaussian expectation of the count (what NAIVE counting assumes)
    from math import erfc
    p_nom = erfc(p["tau"] / np.sqrt(2.0))
    naive_ratio = float(t0["counts"].mean() / max(p_nom * p["A"], 1e-12))
    # own-draw p vs pooled p (finding: p_own was exported but gated by nothing)
    from scipy.stats import spearmanr
    pp = t0["nulls"]["indep"]["p_pooled"]
    po = t0["nulls"]["indep"]["p_own"]
    rho = spearmanr(po, pp).statistic if np.std(pp) > 0 and np.std(po) > 0 else 1.0
    combo_hit = None
    if truth_combo is not None and t0["combo_idx"].shape[0]:
        rows = [tuple(sorted(r.tolist())) for r in t0["combo_idx"]]
        # the a-priori grid ALWAYS contains a valid pole set — a "not found" here
        # would mean the family enumeration is broken, which is itself gated.
        if truth_combo[:order] in rows or truth_combo in rows:
            i = rows.index(truth_combo if truth_combo in rows
                           else truth_combo[:order])
            lifts, fw = {}, {}
            for kk in ("indep", "copula"):
                e = float(t0["nulls"][kk]["combo_expected"][i])
                lifts[kk] = float(t0["combo_obs"][i] / max(e, 1e-9))
                fw[kk] = float(t0["nulls"][kk]["combo_p_fwer"][i])
            combo_hit = {"found": True, "observed": int(t0["combo_obs"][i]),
                         "lift": lifts, "p_fwer": fw,
                         "rank_by_score": int(
                             (t0["nulls"]["indep"]["combo_score"]
                              > t0["nulls"]["indep"]["combo_score"][i]).sum() + 1),
                         "multi_extreme": bool(t0["combo_multi_extreme"][i])}
        else:
            combo_hit = {"found": False}
    return {"kind": kind, "U": int(p["U"]), "A": int(p["A"]),
            "combo_order": order,
            "k_strata": int(res["k_strata"]),
            "n_sig_conjunction": n_sig,
            "n_sig_per_null": t0["n_sig_per_null"],
            "precision": precision, "recall": recall,
            "n_truth": int(truth.sum()),
            "prevalence": float(truth.sum() / max(p["U"], 1)),
            "mean_count": float(t0["counts"].mean()),
            "max_count": int(t0["counts"].max()),
            "naive_gaussian_ratio": naive_ratio,
            "mean_p_indep": float(pp.mean()),
            "max_abs_analytic_minus_pooled": float(np.max(np.abs(
                t0["p_exact_indep"] - pp))),
            "own_vs_pooled_spearman": float(rho),
            "own_vs_pooled_mean_abs_diff": float(np.mean(np.abs(po - pp))),
            "n_combos": int(t0["combo_idx"].shape[0]),
            "n_hypotheses": int(t0["n_hypotheses"]),
            "n_combo_sig": int(t0["n_combo_multi_extreme"]),
            "n_combo_sig_per_null": t0["n_combo_sig_per_null"],
            "combo_hit": combo_hit}


def _cert_checks(stats):
    """Gate rows from the battery stats. certified <=> zero FAIL rows."""
    rows = []
    t = CERT_TOL
    pl = stats["planted"]
    ok = (np.isfinite(pl["precision"]) and pl["precision"] >= t["planted_min_precision"]
          and np.isfinite(pl["recall"]) and pl["recall"] >= t["planted_min_recall"])
    rows.append(_row(
        "planted_places_recovered", "PASS" if ok else "FAIL",
        f"precision={pl['precision']:.2f}, recall={pl['recall']:.2f} "
        f"({pl['n_sig_conjunction']} significant / {pl['n_truth']} planted)",
        f"precision >= {t['planted_min_precision']}, recall >= "
        f"{t['planted_min_recall']} (conjunction of BOTH nulls)"))
    for key, label in (("planted_combo", "planted_combination_surfaces"),
                       ("planted_combo_order2",
                        "planted_combination_surfaces_order2")):
        pc = stats[key]
        hit = pc["combo_hit"] or {"found": False}
        ok = bool(hit.get("found") and hit.get("multi_extreme")
                  and min(hit["lift"].values()) >= t["planted_combo_min_lift"])
        rows.append(_row(
            label, "PASS" if ok else "FAIL",
            (f"order={pc['combo_order']}, observed={hit.get('observed')}, "
             f"lift={ {k: round(v, 1) for k, v in hit['lift'].items()} }, "
             f"p_fwer={hit.get('p_fwer')}, score rank "
             f"{hit.get('rank_by_score')} of {pc['n_hypotheses']:,}")
            if hit.get("found") else
            "planted signature absent from the a-priori family (enumeration bug)",
            f"planted (axis1+ axis2- axis3+) family-wise significant under BOTH "
            f"nulls over the full a-priori grid, with lift >= "
            f"{t['planted_combo_min_lift']}"))
    # PREVALENCE CEILING — the same signature at >= 20% prevalence. The nulls are
    # fitted to a matrix that contains the signal and robust z is relative, so
    # this is where a "shared regime" stops reading as extreme. Gated so the
    # ceiling is a measured property, not a surprise on real data.
    hp = stats["planted_combo_high_prev"]
    hit = hp["combo_hit"] or {"found": False}
    ok = bool(hit.get("found") and hit.get("multi_extreme")
              and np.isfinite(hp["recall"])
              and hp["recall"] >= t["planted_combo_high_prev_min_recall"])
    rows.append(_row(
        "high_prevalence_signature_still_surfaces", "PASS" if ok else "FAIL",
        (f"prevalence={hp['prevalence']:.0%}: observed={hit.get('observed')}, "
         f"lift={ {k: round(v, 1) for k, v in hit['lift'].items()} }, "
         f"p_fwer={hit.get('p_fwer')}, significant="
         f"{hit.get('multi_extreme')}, place recall={hp['recall']:.2f}")
        if hit.get("found") else "planted signature absent from the family",
        f"the shared signature must STILL be family-wise significant under BOTH "
        f"nulls at >= 20% prevalence, with place recall >= "
        f"{t['planted_combo_high_prev_min_recall']} (lift is NOT gated here: "
        f"the copula null legitimately absorbs the linear dependence a "
        f"large-minority regime creates)"))
    ind = stats["independent"]
    cap = max(1, int(t["fp_max_frac"] * ind["U"]))
    ok = ind["n_sig_conjunction"] <= cap and ind["mean_p_indep"] >= t["fp_teeth_min_mean_p"]
    rows.append(_row(
        "independent_field_no_false_multi_extremity", "PASS" if ok else "FAIL",
        f"{ind['n_sig_conjunction']} significant of {ind['U']} places "
        f"(per-null {ind['n_sig_per_null']}), mean pooled p="
        f"{ind['mean_p_indep']:.2f}",
        f"<= {cap} significant AND mean p >= {t['fp_teeth_min_mean_p']} "
        f"(false-positive guard)"))
    ok = ind["max_abs_analytic_minus_pooled"] <= t["analytic_vs_empirical_max"]
    rows.append(_row(
        "shuffled_null_matches_exact_poisson_binomial", "PASS" if ok else "FAIL",
        f"max|exact - pooled| = {ind['max_abs_analytic_minus_pooled']:.4f}",
        f"<= {t['analytic_vs_empirical_max']} (the shuffle machinery must "
        f"reproduce the closed form of its own null)"))
    ht = stats["heavy_tail"]
    cap_h = max(1, int(t["fp_max_frac"] * ht["U"]))
    ok = (ht["n_sig_conjunction"] <= cap_h
          and ht["naive_gaussian_ratio"] >= t["heavy_tail_min_naive_overfire"])
    rows.append(_row(
        "heavy_tail_absorbed_by_marginal_preserving_shuffle",
        "PASS" if ok else "FAIL",
        f"{ht['n_sig_conjunction']} significant of {ht['U']}; naive-gaussian "
        f"over-fire ratio={ht['naive_gaussian_ratio']:.2f}",
        f"<= {cap_h} significant AND naive ratio >= "
        f"{t['heavy_tail_min_naive_overfire']} (teeth: a nominal-gaussian count "
        f"expectation MUST over-fire on this field)"))
    co = stats["correlated"]
    cap_c = max(1, int(t["fp_max_frac"] * co["U"]))
    n_ind = int(co["n_sig_per_null"]["indep"])
    ok = (co["n_sig_conjunction"] <= cap_c
          and n_ind >= t["correlated_min_indep_overfire"])
    rows.append(_row(
        "correlated_axes_absorbed_by_copula_null", "PASS" if ok else "FAIL",
        f"conjunction={co['n_sig_conjunction']} of {co['U']}; independent-null "
        f"alone={n_ind}; copula-null={co['n_sig_per_null']['copula']}",
        f"conjunction <= {cap_c} AND independent-null >= "
        f"{t['correlated_min_indep_overfire']} (teeth: an independent shuffle "
        f"CANNOT absorb genuine axis correlation — the copula null must)"))
    sn = stats["size_noise"]
    snu = stats["size_noise_unstratified"]
    cap_s = max(1, int(t["fp_max_frac"] * sn["U"]))
    ok = (sn["n_sig_conjunction"] <= cap_s
          and snu["n_sig_conjunction"] >= t["size_noise_min_unstrat_overfire"])
    rows.append(_row(
        "size_noise_absorbed_by_strata", "PASS" if ok else "FAIL",
        f"stratified={sn['n_sig_conjunction']} (k={sn['k_strata']}) vs "
        f"unstratified={snu['n_sig_conjunction']} of {sn['U']}",
        f"stratified <= {cap_s} AND unstratified >= "
        f"{t['size_noise_min_unstrat_overfire']} (teeth: small places are noisy "
        f"on every axis at once — the strata must absorb it)"))
    # --- COMBINATION SPECIFICITY (the table itself, not just the places) ------
    # Before this row existed the battery only ever asked whether a PLANTED
    # combination surfaced; on the pure-null heavy-tail field the screened table
    # was 12/12 significant and certification passed anyway. The multiplicity
    # control is family-wise, so ANY significant combination on a null field is a
    # family-wise error — the cap is an absolute count.
    cap_k = int(t["combo_fp_max_count"])
    for key, label in (("independent", "independent"),
                       ("heavy_tail", "heavy_tail"),
                       ("correlated", "correlated"),
                       ("size_noise", "size_noise_stratified"),
                       ("independent_order2", "independent_order2")):
        st = stats[key]
        ok = st["n_combo_sig"] <= cap_k
        rows.append(_row(
            f"no_false_combinations_{label}", "PASS" if ok else "FAIL",
            f"{st['n_combo_sig']} family-wise-significant combinations of "
            f"{st['n_hypotheses']:,} a-priori hypotheses (order "
            f"{st['combo_order']}; per-null {st['n_combo_sig_per_null']}); "
            f"{st['n_combos']:,} tested",
            f"<= {cap_k} on a field with NO planted co-occurrence (family-wise "
            f"error rate, not an FDR share of the grid)"))
    # --- own-draw p vs pooled p (the docstring promised this gate) ------------
    ind = stats["independent"]
    ok = (ind["own_vs_pooled_spearman"] >= t["own_vs_pooled_min_spearman"]
          and ind["own_vs_pooled_mean_abs_diff"]
          <= t["own_vs_pooled_max_mean_abs_diff"])
    rows.append(_row(
        "own_draw_p_agrees_with_pooled", "PASS" if ok else "FAIL",
        f"spearman={ind['own_vs_pooled_spearman']:.3f}, mean|p_own - p_pooled|="
        f"{ind['own_vs_pooled_mean_abs_diff']:.4f}",
        f"spearman >= {t['own_vs_pooled_min_spearman']} AND mean abs diff <= "
        f"{t['own_vs_pooled_max_mean_abs_diff']} (p_indep_own is EXPORTED, so "
        f"the unit_ge accumulation it comes from must be gated)"))
    rows.append(_row(
        "prevalence_ceiling_characterisation", "INFO",
        "; ".join(
            f"{stats[k]['prevalence']:.0%}: place recall="
            f"{stats[k]['recall']:.2f}, combo lift="
            f"{ {kk: round(vv, 1) for kk, vv in (stats[k]['combo_hit'] or {}).get('lift', {}).items()} }, "
            f"significant={(stats[k]['combo_hit'] or {}).get('multi_extreme')}"
            for k in ("planted_combo", "planted_combo_high_prev")),
        "recovery vs planted prevalence — extremity is RELATIVE, so a signature "
        "shared by a large minority of places stops reading as extreme; quote "
        "this ceiling whenever an absence is reported"))
    rows.append(_row(
        "count_scale_characterisation", "INFO",
        "; ".join(f"{k}: mean={v['mean_count']:.2f} max={v['max_count']}"
                  for k, v in stats.items()),
        "extremity counts per field (context for the tau sweep, never gated)"))
    return rows


def run_certify(out_dir=None, scale="full", seed=None, force=False):
    """Known-answer certification battery. Writes multiext_certification.{json,md}
    (+ marker when certified) and returns the report dict. Idempotent: an
    existing report with the current fingerprints + params is not recomputed."""
    out_dir = out_dir or _cert_dir()
    os.makedirs(out_dir, exist_ok=True)
    params = dict(CERT_PARAMS_FULL if scale == "full" else CERT_PARAMS_TINY)
    # json round-trips tuples to lists; normalise BEFORE the fingerprint compare
    # or the "exists, params match" skip can never fire.
    params["combo_orders"] = [int(o) for o in
                              params.get("combo_orders", (params["combo_order"],))]
    if seed is not None:
        params["seed"] = int(seed)
    fp, bfp = _estimator_fingerprint(), _battery_fingerprint()
    rp = os.path.join(out_dir, CERT_REPORT_NAME)
    if os.path.exists(rp) and not force:
        try:
            prev = json.load(open(rp))
        except (json.JSONDecodeError, OSError):
            prev = None                        # corrupt/truncated -> recompute
        if (prev and prev.get("estimator_fingerprint") == fp
                and prev.get("battery_fingerprint") == bfp
                and prev.get("params") == params):
            log(f"SKIP certify (exists, fingerprint match): {rp} "
                f"(certified={prev.get('certified')})")
            return prev
    t0 = time.time()
    orders = tuple(params.get("combo_orders") or (params["combo_order"],))
    log(f"certification battery ({scale}: U={params['U']}, A={params['A']}, "
        f"B={params['n_null']}, tau={params['tau']}, alpha={params['alpha']}, "
        f"orders={orders}, a-priori family "
        + ", ".join(f"order{o}={n_combo_hypotheses(params['A'], o):,}"
                    for o in orders) + ")")
    kinds = ["planted", "planted_combo", "planted_combo_high_prev",
             "independent", "heavy_tail", "correlated", "size_noise"]
    stats = {}
    for i, kind in enumerate(kinds):
        stats[kind] = _battery_case(kind, params, seed_shift=i)
        s = stats[kind]
        log(f"  {kind}: conjunction={s['n_sig_conjunction']} "
            f"per-null={s['n_sig_per_null']} mean_count={s['mean_count']:.2f} "
            f"precision={s['precision']:.2f} recall={s['recall']:.2f} "
            f"combos_sig={s['n_combo_sig']}/{s['n_hypotheses']:,}")
    stats["size_noise_unstratified"] = _battery_case(
        "size_noise", params, seed_shift=kinds.index("size_noise"), n_strata=1)
    log(f"  size_noise (unstratified teeth): conjunction="
        f"{stats['size_noise_unstratified']['n_sig_conjunction']}")
    # SECOND ORDER — the production default is order 2, whose combo_counts branch
    # is the (2A x 2A) co-occurrence matmul, a completely different code path
    # from the order-3 chunked AND. Certifying only order 3 left the deployed
    # branch uncertified.
    other = [o for o in orders if o != params["combo_order"]] or [2]
    for o in other:
        for kind in ("planted_combo", "independent"):
            key = f"{kind}_order{o}"
            stats[key] = _battery_case(kind, params,
                                       seed_shift=kinds.index(kind),
                                       combo_order=o)
            log(f"  {key}: combos_sig={stats[key]['n_combo_sig']}"
                f"/{stats[key]['n_hypotheses']:,}")
    rows = _cert_checks(stats)
    certified = not any(r["status"] == "FAIL" for r in rows)
    report = {"certified": certified, "params": params,
              "estimator_fingerprint": fp, "battery_fingerprint": bfp,
              "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
              "minutes": round((time.time() - t0) / 60.0, 2),
              "stats": stats, "checks": rows,
              "tolerances": dict(CERT_TOL)}
    _atomic_json(rp, report)
    md = [f"# Multi-extremity instrument certification — "
          f"{'CERTIFIED' if certified else 'FAILED (instrument refuses verdicts)'}",
          "",
          f"- scale **{scale}** (U={params['U']}, A={params['A']}, "
          f"B={params['n_null']}, tau={params['tau']}); estimator `{fp[:12]}`, "
          f"battery `{bfp[:12]}`", "",
          "| check | status | measured | expected |", "|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['check']} | **{r['status']}** | {r['measured']} | "
                  f"{r['expected']} |")
    _atomic_text(rp.replace(".json", ".md"), "\n".join(md) + "\n")
    marker = os.path.join(out_dir, CERT_MARKER_NAME)
    if certified:
        _atomic_text(marker, f"{report['timestamp']} fingerprint={fp} "
                             f"battery={bfp}\n")
    elif os.path.exists(marker):
        os.remove(marker)                       # no stale CERTIFIED marker
    n_fail = sum(r["status"] == "FAIL" for r in rows)
    log(f"certification: {'CERTIFIED' if certified else f'FAILED ({n_fail} rows)'}"
        f" -> {rp}  ({report['minutes']:.1f} min)")
    return report


def certification_status():
    """(certified, message, report|None). THE gate for real-data verdicts: the
    report must exist, say certified, and match the CURRENT fingerprints. Reads
    the json — never the marker (marker != validated completion)."""
    rp = os.path.join(_cert_dir(), CERT_REPORT_NAME)
    if not os.path.exists(rp):
        return False, (f"no certification report at {rp} — run "
                       f"`python s25_multi_extremity.py certify` first"), None
    try:
        rep = json.load(open(rp))
    except (json.JSONDecodeError, OSError) as e:
        return False, (f"certification report unreadable/corrupt ({e}) — treat "
                       f"as UNCERTIFIED; re-run certify"), None
    if not rep.get("certified"):
        return False, ("certification battery FAILED — instrument UNCERTIFIED, "
                       "real-data output is report-only (no verdict)"), rep
    if (rep.get("estimator_fingerprint") != _estimator_fingerprint()
            or rep.get("battery_fingerprint") != _battery_fingerprint()):
        return False, ("STALE certification: estimator/battery code or "
                       "tolerances changed since the battery ran — re-run "
                       "certify before quoting verdicts"), rep
    return True, (f"certified ({rep['params']['scale']} scale, "
                  f"{rep.get('timestamp')})"), rep


def _verdict_allowed(certified, cert_rep, n_axes=None, combo_order=None):
    """Real (non-synthetic) variants get a verdict ONLY from a FULL-scale
    certification WHOSE GEOMETRY COVERS THE RUN.

    Scale alone is not a licence: a battery at A=24/order-3 says nothing about a
    production run at A=32/order-2 (different family size, and order 2 takes the
    co-occurrence-matmul branch of combo_counts that order 3 never touches). The
    run's (n_axes, combo_order) must lie inside the certified geometry or the
    verdict is refused — the tables still export, report-only."""
    if not certified:
        return False, None
    prm = (cert_rep or {}).get("params", {})
    scale = prm.get("scale")
    if config.VARIANT != "synthetic" and scale != "full":
        return False, ("certification ran at TINY scale — verdict REFUSED for "
                       "real variants. Re-run `certify --scale full`.")
    cert_A = prm.get("A")
    orders = [int(o) for o in (prm.get("combo_orders")
                               or ([prm["combo_order"]] if "combo_order" in prm
                                   else []))]
    if n_axes is not None and cert_A is not None and int(n_axes) > int(cert_A):
        return False, (f"certification geometry does not cover this run: "
                       f"{int(n_axes)} axes vs a battery at A={int(cert_A)}. "
                       f"Verdict REFUSED — raise CERT_PARAMS A and re-certify.")
    if combo_order is not None and orders and int(combo_order) not in orders:
        return False, (f"certification geometry does not cover this run: "
                       f"combination order {int(combo_order)} was never "
                       f"exercised by the battery (certified orders {orders}). "
                       f"Verdict REFUSED — add the order to CERT_PARAMS "
                       f"combo_orders and re-certify.")
    return True, None


# ===========================================================================
# Real-data paths (variant/tag-scoped via config conventions)
# ===========================================================================
def _anchor_out_dir():
    """The anchor-frame output dir. axis_scores.parquet is keyed in the anchor
    gid frame, so this script is anchor-variant-only (interp_common guard). The
    synthetic variant routes to its isolated SYNTH_OUT dir instead of the v1
    anchor — a battery run must never read or write the registered atlas."""
    if config.VARIANT == "synthetic":
        return config.OUTPUT_DIR
    interp_common.require_anchor_variant("s25_multi_extremity")
    return interp_common.anchor_dir()


def out_dir():
    d = os.path.join(_anchor_out_dir(), "multi_extremity")
    if config.VARIANT != "synthetic" and interp_common.is_v2():
        interp_common.assert_v2_write_dir(d, "multi_extremity")
    return d


def _p(tag, name, ext):
    return os.path.join(out_dir(), f"multi_extremity_{name}_{tag}.{ext}")


def images_path(tag):
    return _p(tag, "images", "parquet")


def score_path(tag):
    return _p(tag, "score", "npz")


def null_path(tag):
    return _p(tag, "null", "npz")


def places_path(tag):
    return _p(tag, "places", "parquet")


def combos_path(tag):
    return _p(tag, "combos", "parquet")


def samples_path(tag):
    return _p(tag, "samples", "parquet")


def report_path(tag):
    return _p(tag, "report", "json")


def meta_path(p):
    """Provenance sidecars live in a `meta/` SUBDIR, not beside the artifacts.
    `multi_extremity/` also holds `multi_extremity_report_{tag}.json`, and this
    repo repeatedly globs `*.json` in an output dir with no shared exclusion
    helper — a sidecar in that namespace gets swallowed as a report sooner or
    later."""
    return os.path.join(os.path.dirname(p), "meta",
                        os.path.basename(p) + ".meta.json")


def axis_scores_path(which):
    """'raw' (the CANONICAL registered scores) | 'resid' (the capture-
    residualized variant built for the atlas plate) | an explicit path."""
    if which not in ("raw", "resid"):
        return which
    atlas = os.path.join(_anchor_out_dir(), "axis_atlas")
    return os.path.join(atlas, "axis_scores.parquet" if which == "raw"
                        else "axis_scores_resid.parquet")


def _parquet_fingerprint(path, key_col=None):
    """Content fingerprint of a parquet: schema + row count + a strided hash of
    the key column (an F8-class same-n REORDER changes it)."""
    import pyarrow.parquet as pq
    f = pq.ParquetFile(path)
    h = hashlib.sha1()
    h.update(repr((os.path.basename(path), f.metadata.num_rows,
                   tuple(f.schema_arrow.names))).encode())
    if key_col and key_col in f.schema_arrow.names:
        v = np.asarray(pq.read_table(path, columns=[key_col]).column(0))
        idx = np.unique(np.linspace(0, len(v) - 1, min(len(v), 4096)).astype(np.int64))
        h.update(np.ascontiguousarray(v[idx]).tobytes())
    return h.hexdigest()


def _check_meta(path, want, force):
    """Checkpoint contract: skip on an exact params match, die loudly on a
    mismatch (never silently reuse an artifact built from other inputs)."""
    mp = meta_path(path)
    if force:
        for q in (path, mp):
            if os.path.exists(q):
                os.remove(q)
        return False
    if not os.path.exists(path):
        return False
    if not os.path.exists(mp):
        _die(f"{path} exists without its meta sidecar {mp} — provenance "
             f"unverifiable. Delete it (or --force) and re-run.")
    prev = json.load(open(mp)).get("params")
    if prev == want:
        log(f"SKIP (exists, params match): {path}")
        return True
    _die(f"{path} was built with DIFFERENT params/inputs (recorded {prev} != "
         f"current {want}). Re-run with --force, or restore the flags.")


def _write_meta(path, params, extra=None):
    os.makedirs(os.path.dirname(meta_path(path)), exist_ok=True)
    _atomic_json(meta_path(path), {"params": params,
                                   "variant": config.VARIANT,
                                   "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                                   **(extra or {})})


# --- unit ("place") assignment ---------------------------------------------
def _unit_assignment(unit, unit_source, n_rows):
    """Per-manifest-row place key (uint64) + a printable key. Sources:
      ws1_units : the registered h3 ladder from s17 (h3_r4..h3_r7)
      derive    : h3 computed from the manifest coords (needs h3 + pyproj)
      grid:<m>  : an LV95 square grid of <m> metres (h3-free; selftest/fallback-
                  free option for variants without the WS1 layer)
    'auto' prefers ws1_units and falls back to derive for an h3 unit — the
    choice is LOGGED and recorded in the artifact meta, never silent."""
    import pandas as pd
    aod = _anchor_out_dir()
    if unit.startswith("grid:"):
        m = float(unit.split(":", 1)[1])
        man = pd.read_parquet(config.manifest_path(),
                              columns=["lv95_easting", "lv95_northing"])
        if len(man) != n_rows:
            _die(f"manifest rows ({len(man):,}) != expected ({n_rows:,})")
        e = man["lv95_easting"].to_numpy(np.float64)
        nn = man["lv95_northing"].to_numpy(np.float64)
        ok = np.isfinite(e) & np.isfinite(nn)
        key = np.zeros(n_rows, np.uint64)
        cx = np.floor(np.where(ok, e, 0) / m).astype(np.int64) + 1_000_000
        cy = np.floor(np.where(ok, nn, 0) / m).astype(np.int64) + 1_000_000
        key[ok] = (cx[ok] * 10_000_000 + cy[ok]).astype(np.uint64)
        return key, ok, f"grid{int(m)}m", "grid"
    if unit not in ("h3_r4", "h3_r5", "h3_r6", "h3_r7"):
        _die(f"--unit {unit!r} unsupported (h3_r4..h3_r7 or grid:<metres>)")
    wp = os.path.join(aod, "ws1_units.parquet")
    src = unit_source
    if src == "auto":
        src = "ws1_units" if os.path.exists(wp) else "derive"
        log(f"unit-source auto -> {src}")
    if src == "ws1_units":
        if not os.path.exists(wp):
            _die(f"{wp} not found — run s17_admin_units.py first, or pass "
                 f"--unit-source derive.")
        u = pd.read_parquet(wp, columns=[unit])
        if len(u) != n_rows:
            _die(f"ws1_units rows ({len(u):,}) != manifest rows ({n_rows:,}) — "
                 f"stale WS1 layer for this variant.")
        key = u[unit].to_numpy(np.uint64)
        return key, key != 0, unit, "ws1_units"
    if src != "derive":
        _die(f"--unit-source {src!r} unsupported (auto|ws1_units|derive)")
    try:
        import h3
        from pyproj import Transformer
    except ImportError as e:
        _die(f"--unit-source derive needs h3 + pyproj ({e}). Use "
             f"--unit-source ws1_units (s17 output) or --unit grid:<m>.")
    res = int(unit.split("_r")[1])
    man = pd.read_parquet(config.manifest_path(),
                          columns=["lv95_easting", "lv95_northing"])
    if len(man) != n_rows:
        _die(f"manifest rows ({len(man):,}) != expected ({n_rows:,})")
    tr = Transformer.from_crs("EPSG:2056", "EPSG:4326", always_xy=True)
    lon, lat = tr.transform(man["lv95_easting"].to_numpy(np.float64),
                            man["lv95_northing"].to_numpy(np.float64))
    ok = np.isfinite(lon) & np.isfinite(lat)
    key = np.zeros(n_rows, np.uint64)
    for i in np.flatnonzero(ok):
        key[i] = np.uint64(h3.str_to_int(h3.latlng_to_cell(lat[i], lon[i], res)))
    return key, ok, unit, "derive"


def _unit_label(keys, unit_name):
    """Printable unit ids. The uint64 h3 key and its hex string are BOTH emitted
    (the h3 uint64-vs-str join pitfall bites every consumer that picks one)."""
    if unit_name.startswith("h3_r"):
        try:
            import h3
            return np.array([h3.int_to_str(int(k)) for k in keys], dtype=object)
        except Exception as e:                 # formatting only, loudly logged
            log(f"NOTE: h3 int->str unavailable ({e}); unit labels are decimal "
                f"strings of the same uint64 keys")
    return np.array([str(int(k)) for k in keys], dtype=object)


# --- stage: score -----------------------------------------------------------
def _popcount64(a):
    """uint64 popcount (numpy 1.26 has no bitwise_count)."""
    lut = np.array([bin(i).count("1") for i in range(256)], np.uint8)
    v = np.asarray(a, np.uint64).copy()
    out = np.zeros(v.shape, np.uint8)
    for _ in range(8):
        out += lut[(v & np.uint64(0xFF)).astype(np.uint8)]
        v >>= np.uint64(8)
    return out


def stage_score(tag, scores_which, unit, unit_source, taus, min_frames,
                place_stat, n_strata, combo_order, min_combo_count, max_combos,
                emit_images, force=False):
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    os.makedirs(out_dir(), exist_ok=True)
    if config.VARIANT != "synthetic":
        interp_common.alignment_marker_gate(_anchor_out_dir())   # B19 gate
    sp = axis_scores_path(scores_which)
    if not os.path.exists(sp):
        _die(f"axis scores {sp} not found — run make_axis_atlas.py first (or "
             f"pass --scores <path>).")
    mp = config.manifest_path()
    if not os.path.exists(mp):
        _die(f"manifest {mp} not found — run s01 first.")
    pf = pq.ParquetFile(sp)
    acols = [c for c in pf.schema_arrow.names if c.startswith("axis_")]
    if not acols:
        _die(f"{sp} has no axis_* columns — not an axis-scores parquet.")
    A = len(acols)
    if A > MAX_AXES:
        _die(f"{A} axes exceeds the {MAX_AXES}-axis pole-bitmask contract.")
    gid_col = "global_index_7b"
    if gid_col not in pf.schema_arrow.names:
        _die(f"{sp} lacks {gid_col} (the anchor gid frame) — refusing to guess "
             f"a row key (F8 class).")
    n_manifest = pq.ParquetFile(mp).metadata.num_rows
    want = {"tag": tag, "scores": os.path.basename(sp),
            "scores_fingerprint": _parquet_fingerprint(sp, gid_col),
            "unit": unit, "unit_source": unit_source, "taus": list(taus),
            "min_frames": int(min_frames), "place_stat": place_stat,
            "n_strata": int(n_strata), "combo_order": int(combo_order),
            "min_combo_count": int(min_combo_count),
            "max_combos": int(max_combos), "n_manifest": int(n_manifest),
            "emit_images": bool(emit_images),
            "estimator_fingerprint": _estimator_fingerprint()}
    if _check_meta(score_path(tag), want, force):
        return
    t0 = time.time()
    gid = np.asarray(pq.read_table(sp, columns=[gid_col]).column(0), np.int64)
    n_scored = gid.size
    if gid.min() < 0 or gid.max() >= n_manifest:
        _die(f"axis-score gids span [{gid.min()}, {gid.max()}] but the manifest "
             f"has {n_manifest:,} rows — mismatched generation/frame (F8 class).")
    # A bounds check is not an identity check: a duplicated gid from a bad atlas
    # merge stays in range and silently double-weights that frame in every place
    # median, every count and every sample list.
    n_uniq_gid = int(np.unique(gid).size)
    if n_uniq_gid != n_scored:
        _die(f"{gid_col} is NOT unique in {os.path.basename(sp)}: {n_scored:,} "
             f"rows but {n_uniq_gid:,} distinct gids ({n_scored - n_uniq_gid:,} "
             f"duplicates). A duplicated frame silently double-weights its place "
             f"— refusing (F8 class). Fix the atlas merge.")
    log(f"axis scores: {n_scored:,} rows x {A} axes from {os.path.basename(sp)}")
    ukey_all, uok_all, unit_name, used_src = _unit_assignment(unit, unit_source,
                                                              n_manifest)
    ukey = ukey_all[gid]
    uok = uok_all[gid]
    uniq, inv = np.unique(ukey[uok], return_inverse=True)
    code = np.full(n_scored, -1, np.int64)
    code[uok] = inv
    n_units_all = uniq.size
    sizes_all = np.bincount(inv, minlength=n_units_all).astype(np.int64)
    keep = sizes_all >= min_frames
    log(f"places: {n_units_all:,} {unit_name} units ({used_src}); "
        f"{int(keep.sum()):,} with >= {min_frames} frames")
    if int(keep.sum()) < MIN_STRATUM_UNITS:
        _die(f"only {int(keep.sum())} places clear --min-frames {min_frames} — "
             f"too few to test. Lower the floor or coarsen --unit.")
    remap = np.full(n_units_all, -1, np.int64)
    remap[keep] = np.arange(int(keep.sum()))
    ucode = np.where(code >= 0, remap[np.clip(code, 0, None)], -1)
    U = int(keep.sum())
    sizes = sizes_all[keep]
    # --- per-axis pass: robust z at IMAGE level + place aggregate ------------
    Mplace = np.zeros((U, A), np.float64)
    # per-image counts for EVERY tau of the sweep (cheap); the pole bitmasks —
    # which the downstream sample list matches against — are at the PRIMARY tau
    # (taus[0]; the CLI places the primary first).
    n_extreme_t = [np.zeros(n_scored, np.uint8) for _ in taus]
    pos_mask = np.zeros(n_scored, np.uint64)
    neg_mask = np.zeros(n_scored, np.uint64)
    ser_code = pd.Series(ucode)
    valid = ucode >= 0
    code_valid = ser_code[valid].to_numpy()
    # place_stat=median_by_coord: median over DISTINCT LV95 coordinates first,
    # then over coordinates. A plain frame median lets one long drive-through
    # sequence own a hex's "character" (frame- vs location-weighting, the
    # distinction s11c exists to control; is_duplicate_coord is known-useless in
    # this repo, so the coordinates themselves are the key).
    coord_key = None
    n_coord_per_place = None
    if place_stat == "median_by_coord":
        man_xy = pd.read_parquet(mp, columns=["lv95_easting", "lv95_northing"])
        ex = np.round(man_xy["lv95_easting"].to_numpy(np.float64)[gid]).astype(np.int64)
        nx = np.round(man_xy["lv95_northing"].to_numpy(np.float64)[gid]).astype(np.int64)
        del man_xy
        ck = (ex - ex.min()) * np.int64(10_000_000) + (nx - nx.min())
        pair = np.stack([ucode, ck], 1)[valid]
        _, coord_key = np.unique(pair, axis=0, return_inverse=True)
        n_coord_per_place = np.bincount(
            ucode[valid][np.unique(coord_key, return_index=True)[1]],
            minlength=U).astype(np.int64)
        log(f"place-stat median_by_coord: {int(coord_key.max()) + 1:,} distinct "
            f"coordinates over {U:,} places (median "
            f"{int(np.median(n_coord_per_place))} coords/place, min "
            f"{int(n_coord_per_place.min())})")
        coord_place = np.zeros(int(coord_key.max()) + 1, np.int64)
        coord_place[coord_key] = ucode[valid]
    img_stats = []
    for j, c in enumerate(acols):
        v = np.asarray(pq.read_table(sp, columns=[c]).column(0), np.float64)
        if not np.isfinite(v).all():
            _die(f"axis column {c} has non-finite values — refusing to threshold.")
        zi, med_i, mad_i = robust_z_columns(v[:, None])
        zi = zi[:, 0]
        img_stats.append({"axis": c, "median": float(med_i[0]),
                          "mad_sigma": float(mad_i[0])})
        for ti, tau in enumerate(taus):
            e_hi = zi > tau
            e_lo = zi < -tau
            n_extreme_t[ti] += (e_hi | e_lo).astype(np.uint8)
            if ti == 0:
                pos_mask |= (e_hi.astype(np.uint64) << np.uint64(j))
                neg_mask |= (e_lo.astype(np.uint64) << np.uint64(j))
        s = pd.Series(v[valid])
        if place_stat == "median_by_coord":
            per_coord = s.groupby(coord_key, sort=True).median()
            agg = pd.Series(per_coord.to_numpy()).groupby(
                coord_place[per_coord.index.to_numpy().astype(np.int64)],
                sort=True).median()
        else:
            g = s.groupby(code_valid, sort=True)
            agg = g.median() if place_stat == "median" else g.mean()
        Mplace[agg.index.to_numpy().astype(np.int64), j] = agg.to_numpy()
        if (j + 1) % 8 == 0 or j == A - 1:
            log(f"  axis pass {j + 1}/{A} ({time.time() - t0:.0f}s)")
    # --- place-level machinery ------------------------------------------------
    strata, k_strata = size_strata(sizes, n_strata)
    log(f"size strata: k={k_strata} "
        f"(sizes {int(sizes.min())}..{int(sizes.max())}, median "
        f"{int(np.median(sizes))})")
    axis_names = [c.replace("axis_", "axis") for c in acols]
    # M is stored float64: the null re-derives the value ORDER from it, and a
    # float32 round-trip could re-tie values whose codes were cut in float64.
    arrays = {"M": Mplace, "sizes": sizes,
              "unit_key": uniq[keep].astype(np.uint64),
              "strata": strata, "k_strata": np.int32(k_strata),
              "axis_names": np.array(axis_names, dtype="<U16"),
              "taus": np.asarray(taus, np.float64)}
    # place centroids (locatability of the deliverable row)
    man = pd.read_parquet(mp, columns=["lv95_easting", "lv95_northing"])
    e_all = man["lv95_easting"].to_numpy(np.float64)[gid]
    n_all = man["lv95_northing"].to_numpy(np.float64)[gid]
    cnt_u = np.bincount(ucode[valid], minlength=U).astype(np.float64)
    arrays["centroid_e"] = (np.bincount(ucode[valid], weights=np.nan_to_num(e_all[valid]),
                                        minlength=U) / np.maximum(cnt_u, 1))
    arrays["centroid_n"] = (np.bincount(ucode[valid], weights=np.nan_to_num(n_all[valid]),
                                        minlength=U) / np.maximum(cnt_u, 1))
    combo_info = []
    for ti, tau in enumerate(taus):
        obs = observed_stats(Mplace, tau, combo_order, max_combos, strata,
                             k_strata)
        arrays[f"codes_t{ti}"] = obs["codes"]
        arrays[f"combo_obs_t{ti}"] = obs["combo_obs"]
        arrays[f"combo_exp_ref_t{ti}"] = obs["combo_exp_ref"]
        if ti == 0:
            # the a-priori grid depends only on (A, order) — one copy, and the
            # SAME array feeds the observed counts and every null draw
            arrays["combo_idx"] = obs["combo_idx"]
        combo_info.append(dict(obs["combo_info"], tau=float(tau)))
        log(f"  tau={tau}: place mean count {obs['counts'].mean():.2f}, max "
            f"{int(obs['counts'].max())}; a-priori order-{combo_order} family "
            f"{obs['combo_info']['n_hypotheses']:,} "
            f"({obs['combo_info']['family']}), of which "
            f"{obs['combo_info']['n_realized_ge1']:,} occur at least once")
    _atomic_savez(score_path(tag), **arrays)
    _write_meta(score_path(tag), want,
                extra={"n_scored": int(n_scored), "n_axes": A, "n_units": U,
                       "unit_name": unit_name, "unit_source_used": used_src,
                       "image_robust_stats": img_stats,
                       "combo_enumeration": combo_info,
                       "n_combo_hypotheses":
                           n_combo_hypotheses(A, combo_order),
                       "n_coords_per_place_median":
                           (None if n_coord_per_place is None
                            else float(np.median(n_coord_per_place))),
                       "image_mean_count_raw_per_tau":
                           {str(t): float(n_extreme_t[i].mean())
                            for i, t in enumerate(taus)},
                       "image_frac_any_extreme_raw_per_tau":
                           {str(t): float((n_extreme_t[i] > 0).mean())
                            for i, t in enumerate(taus)},
                       "minutes": round((time.time() - t0) / 60, 2)})
    if emit_images:
        cols = {"global_index": gid, "unit_key": ukey.astype(np.uint64)}
        for i, t in enumerate(taus):
            cols[f"n_extreme_raw_tau{str(t).replace('.', '')}"] = n_extreme_t[i]
        cols["n_extreme_raw"] = n_extreme_t[0]      # primary-tau convenience
        cols["pos_mask"] = pos_mask
        cols["neg_mask"] = neg_mask
        _atomic_parquet(images_path(tag), pa.table(cols))
        _write_meta(images_path(tag), want,
                    extra={"tau_primary": float(taus[0]), "n_axes": A,
                           "uncorrected": True,
                           "note": "NO NULL IS APPLIED AT IMAGE LEVEL. Every "
                                   "count here is RAW (hence n_extreme_raw*): no "
                                   "shuffle null, no BH, no certification "
                                   "coverage — the whole null/multiplicity "
                                   "apparatus of this module is PLACE-level. Do "
                                   "not rank frames by these columns and call "
                                   "the top ones extreme; they are z-scored "
                                   "against the frame population, which is a "
                                   "different reference distribution from the "
                                   "place table. pos_mask/neg_mask bit a = axis "
                                   "a+1 extreme at the PRIMARY tau."})
        log(f"wrote {images_path(tag)} ({n_scored:,} images, RAW mean count "
            f"{n_extreme_t[0].mean():.2f} at tau={taus[0]}; no null applied at "
            f"image level)")
    log(f"wrote {score_path(tag)} ({U:,} places x {A} axes, "
        f"{(time.time() - t0) / 60:.1f} min)")


# --- stage: null ------------------------------------------------------------
def stage_null(tag, n_null, seed, force=False):
    sp = score_path(tag)
    if not os.path.exists(sp):
        _die(f"{sp} not found — run the `score` stage first.")
    smeta = json.load(open(meta_path(sp)))
    want = {"score_params": smeta["params"], "n_null": int(n_null),
            "seed": int(seed), "estimator_fingerprint": _estimator_fingerprint()}
    if _check_meta(null_path(tag), want, force):
        return
    z = np.load(sp, allow_pickle=False)
    M = z["M"].astype(np.float64)
    strata = z["strata"]
    k_strata = int(z["k_strata"])
    taus = z["taus"]
    combo_order = int(smeta["params"]["combo_order"])
    chol = _copula_cholesky(M)
    t0 = time.time()
    arrays = {}
    cidx = z["combo_idx"]
    for ti, tau in enumerate(taus):
        codes = z[f"codes_t{ti}"]
        counts = (codes != 0).sum(axis=1).astype(np.int32)
        cobs = z[f"combo_obs_t{ti}"]
        cexp = z[f"combo_exp_ref_t{ti}"]
        for kind in ("indep", "copula"):
            log(f"null[{kind}] tau={tau}: {n_null} draws over {M.shape[0]:,} "
                f"places, {cidx.shape[0]:,} a-priori combinations")
            acc = null_accumulate(M, codes, counts, cidx, cobs, cexp, strata,
                                  k_strata, combo_order, n_null,
                                  seed + 1009 * ti + (0 if kind == "indep" else 7),
                                  kind, chol=chol,
                                  progress_every=max(n_null // 4, 1))
            for k, v in acc.items():
                arrays[f"{kind}_t{ti}_{k}"] = np.asarray(v)
    _atomic_savez(null_path(tag), **arrays)
    _write_meta(null_path(tag), want,
                extra={"minutes": round((time.time() - t0) / 60, 2)})
    log(f"wrote {null_path(tag)} ({(time.time() - t0) / 60:.1f} min)")


def _load_tau_results(tag, ti, alpha):
    """Assemble the per-tau place + combination statistics from the persisted
    score/null artifacts (the same assembly the in-memory core performs)."""
    z = np.load(score_path(tag), allow_pickle=False)
    zn = np.load(null_path(tag), allow_pickle=False)
    strata, k_strata = z["strata"], int(z["k_strata"])
    codes = z[f"codes_t{ti}"]
    counts = (codes != 0).sum(axis=1).astype(np.int32)
    cidx = z["combo_idx"]
    cobs, cexp = z[f"combo_obs_t{ti}"], z[f"combo_exp_ref_t{ti}"]
    rec = {"tau": float(z["taus"][ti]), "codes": codes, "counts": counts,
           "combo_idx": cidx, "combo_obs": cobs, "combo_exp_ref": cexp,
           "n_hypotheses": int(cidx.shape[0]), "nulls": {}}
    obs = {"counts": counts, "codes": codes, "combo_idx": cidx,
           "combo_obs": cobs, "combo_exp_ref": cexp}
    for kind in ("indep", "copula"):
        acc = {k: zn[f"{kind}_t{ti}_{k}"] for k in
               ("hist", "unit_ge", "max_count", "combo_ge", "combo_sum",
                "combo_sumsq", "combo_max_score")}
        acc["n_null"] = int(zn[f"{kind}_t{ti}_max_count"].size)
        rec["nulls"][kind] = _assemble_null(acc, obs, strata, k_strata)
    rec.update(_assemble_tau(rec, obs, strata, k_strata, alpha,
                             ("indep", "copula"),
                             [str(x) for x in z["axis_names"]]))
    return z, rec


# --- stage: combinations ----------------------------------------------------
def stage_combinations(tag, alpha, force=False):
    import pyarrow as pa
    np_ = null_path(tag)
    if not os.path.exists(np_):
        _die(f"{np_} not found — run the `null` stage first.")
    nmeta = json.load(open(meta_path(np_)))
    want = {"null_params": nmeta["params"], "alpha": float(alpha)}
    if _check_meta(combos_path(tag), want, force):
        return
    z = np.load(score_path(tag), allow_pickle=False)
    smeta = json.load(open(meta_path(score_path(tag))))
    axis_names = [str(x) for x in z["axis_names"]]
    taus = z["taus"]
    # DISPLAY filter only. The family, the statistic and the family-wise
    # correction all run over the full a-priori grid; this decides which rows are
    # worth writing out (a grid row that never occurs carries no information).
    disp_min = max(1, int(smeta["params"].get("min_combo_count", 1)))
    cols = {k: [] for k in ("tau", "tau_role", "order", "combination",
                            "observed", "expected_indep",
                            "expected_indep_exact", "expected_copula",
                            "lift_indep", "lift_copula", "surprise_score",
                            "p_indep_uncorrected", "p_fwer_indep",
                            "p_copula_uncorrected", "p_fwer_copula",
                            "multi_extreme")}
    n_hyp = int(z["combo_idx"].shape[0])
    n_written_sig = 0
    for ti, tau in enumerate(taus):
        _, rec = _load_tau_results(tag, ti, alpha)
        cidx, cobs = rec["combo_idx"], rec["combo_obs"]
        if cidx.shape[0] == 0:
            continue
        ni, nc = rec["nulls"]["indep"], rec["nulls"]["copula"]
        sig = rec["combo_multi_extreme"]
        keep = np.flatnonzero((cobs >= disp_min) | sig)
        if keep.size == 0:
            continue
        names = [" ".join(pole_name(j, axis_names)
                          for j in sorted(cidx[r].tolist())) for r in keep]
        cols["tau"] += [float(tau)] * len(names)
        cols["tau_role"] += (["primary"] if ti == 0
                             else ["sensitivity"]) * len(names)
        cols["order"] += [int(cidx.shape[1])] * len(names)
        cols["combination"] += names
        cols["observed"] += cobs[keep].astype(np.int64).tolist()
        cols["expected_indep"] += ni["combo_expected"][keep].tolist()
        cols["expected_indep_exact"] += \
            rec["combo_expected_exact_indep"][keep].tolist()
        cols["expected_copula"] += nc["combo_expected"][keep].tolist()
        cols["lift_indep"] += (cobs[keep] / np.maximum(
            ni["combo_expected"][keep], 1e-9)).tolist()
        cols["lift_copula"] += (cobs[keep] / np.maximum(
            nc["combo_expected"][keep], 1e-9)).tolist()
        cols["surprise_score"] += ni["combo_score"][keep].tolist()
        cols["p_indep_uncorrected"] += ni["combo_p"][keep].tolist()
        cols["p_fwer_indep"] += ni["combo_p_fwer"][keep].tolist()
        cols["p_copula_uncorrected"] += nc["combo_p"][keep].tolist()
        cols["p_fwer_copula"] += nc["combo_p_fwer"][keep].tolist()
        cols["multi_extreme"] += sig[keep].tolist()
        n_written_sig += int(sig[keep].sum())
    if not cols["tau"]:
        log(f"no combination of the {n_hyp:,} a-priori hypotheses occurs "
            f"{disp_min}+ times at any tau — writing an EMPTY table (an honest "
            f"result: no set of poles recurs often enough to be worth showing)")
    schema = pa.schema(
        [("tau", pa.float64()), ("tau_role", pa.string()),
         ("order", pa.int32()), ("combination", pa.string()),
         ("observed", pa.int64())]
        + [(c, pa.float64()) for c in
           ("expected_indep", "expected_indep_exact", "expected_copula",
            "lift_indep", "lift_copula", "surprise_score",
            "p_indep_uncorrected", "p_fwer_indep", "p_copula_uncorrected",
            "p_fwer_copula")]
        + [("multi_extreme", pa.bool_())])
    _atomic_parquet(combos_path(tag), pa.table(cols, schema=schema))
    _write_meta(combos_path(tag), want,
                extra={"n_rows": len(cols["tau"]),
                       "n_hypotheses": n_hyp,
                       "display_min_count": disp_min,
                       "n_significant": n_written_sig,
                       "note": "the TEST family is all n_hypotheses a-priori "
                               "pole sets (C(A,order)*2**order); display_min_count "
                               "only decides which rows are written. Significance "
                               "is family-wise (permutation max-statistic over "
                               "that grid) under BOTH nulls — p_fwer_*, not a "
                               "per-combination p. Rows with tau_role="
                               "'sensitivity' are the tau sweep, not results."})
    log(f"wrote {combos_path(tag)} ({len(cols['tau']):,} rows shown of "
        f"{n_hyp:,} a-priori hypotheses per tau; {n_written_sig} family-wise "
        f"significant)")


# --- stage: report ----------------------------------------------------------
def _sample_frames(tag, rec, order_idx, n_places, n_frames, unit_keys):
    """Frames for downstream captioning: within each ranked place, the frames
    whose OWN extreme poles overlap the place signature most (popcount of the
    bitmask intersection). Uses only the per-image artifact — no second pass
    over the axis scores."""
    import pandas as pd
    ip = images_path(tag)
    if not os.path.exists(ip):
        log(f"NOTE: {ip} absent (--no-image-parquet) — sample list skipped")
        return None
    img = pd.read_parquet(ip, columns=["global_index", "unit_key",
                                       "n_extreme_raw", "pos_mask", "neg_mask"])
    sel_units = unit_keys[order_idx[:n_places]]
    want = pd.Series(np.arange(len(sel_units)), index=sel_units)
    rank_of = img["unit_key"].map(want)
    sub = img[rank_of.notna()].copy()
    sub["rank"] = rank_of[rank_of.notna()].astype(int).to_numpy()
    codes = rec["codes"]
    pos_sig = np.zeros(len(sel_units), np.uint64)
    neg_sig = np.zeros(len(sel_units), np.uint64)
    for r, u in enumerate(order_idx[:n_places]):
        for a, c in enumerate(codes[u]):
            if c > 0:
                pos_sig[r] |= np.uint64(1) << np.uint64(a)
            elif c < 0:
                neg_sig[r] |= np.uint64(1) << np.uint64(a)
    rr = sub["rank"].to_numpy()
    match = (_popcount64(sub["pos_mask"].to_numpy(np.uint64) & pos_sig[rr])
             + _popcount64(sub["neg_mask"].to_numpy(np.uint64) & neg_sig[rr]))
    sub["match_poles"] = match.astype(np.int32)
    sub = sub.sort_values(["rank", "match_poles", "n_extreme_raw"],
                          ascending=[True, False, False])
    return sub.groupby("rank", sort=True).head(n_frames).reset_index(drop=True)


def stage_report(tag, alpha, n_sample_places, n_sample_frames, force=False):
    import pandas as pd
    import pyarrow as pa
    cp = combos_path(tag)
    if not os.path.exists(cp):
        _die(f"{cp} not found — run the `combinations` stage first.")
    nmeta = json.load(open(meta_path(null_path(tag))))
    smeta = json.load(open(meta_path(score_path(tag))))
    certified, cert_msg, cert_rep = certification_status()
    want = {"null_params": nmeta["params"], "alpha": float(alpha),
            "n_sample_places": int(n_sample_places),
            "n_sample_frames": int(n_sample_frames),
            "certified": bool(certified),
            "cert_estimator": (cert_rep or {}).get("estimator_fingerprint"),
            "cert_battery": (cert_rep or {}).get("battery_fingerprint"),
            "cert_scale": (cert_rep or {}).get("params", {}).get("scale")}
    rp_json = report_path(tag)
    if force:
        for q in (rp_json, meta_path(rp_json), rp_json.replace(".json", ".md"),
                  places_path(tag), meta_path(places_path(tag)),
                  samples_path(tag), meta_path(samples_path(tag))):
            if os.path.exists(q):
                os.remove(q)
    elif os.path.exists(rp_json) and os.path.exists(places_path(tag)):
        # skip only when the report AND its side artifacts are all present — a
        # crash that lost one must regenerate rather than skip.
        if not os.path.exists(meta_path(rp_json)):
            _die(f"{rp_json} exists without its meta sidecar — provenance "
                 f"unverifiable. Delete it (or --force) and re-run.")
        prev = json.load(open(meta_path(rp_json))).get("params")
        if prev == want:
            log(f"SKIP (exists, inputs+certification unchanged): {rp_json}")
            return json.load(open(rp_json))
        log("report inputs or certification state changed — regenerating")
    z = np.load(score_path(tag), allow_pickle=False)
    taus = z["taus"]
    unit_keys = z["unit_key"]
    labels = _unit_label(unit_keys, smeta.get("unit_name", "unit"))
    sizes = z["sizes"]
    ce, cn = z["centroid_e"], z["centroid_n"]
    rows = {k: [] for k in ("tau", "tau_role", "unit", "unit_key_uint64",
                            "n_frames",
                            "centroid_easting", "centroid_northing",
                            "n_extreme_axes", "expected_indep",
                            "expected_indep_exact", "expected_copula", "excess",
                            "p_indep_pooled", "p_indep_own", "p_indep_exact",
                            "q_indep", "p_copula_pooled", "q_copula",
                            "p_conjunction", "q_conjunction",
                            "multi_extreme", "signature", "stratum")}
    sweep, primary = [], None
    for ti, tau in enumerate(taus):
        _, rec = _load_tau_results(tag, ti, alpha)
        ni, nc = rec["nulls"]["indep"], rec["nulls"]["copula"]
        U = rec["counts"].size
        rows["tau"] += [float(tau)] * U
        rows["tau_role"] += ["primary" if ti == 0 else "sensitivity"] * U
        rows["unit"] += list(labels)
        rows["unit_key_uint64"] += unit_keys.astype(np.uint64).tolist()
        rows["n_frames"] += sizes.astype(np.int64).tolist()
        rows["centroid_easting"] += ce.tolist()
        rows["centroid_northing"] += cn.tolist()
        rows["n_extreme_axes"] += rec["counts"].astype(np.int64).tolist()
        rows["expected_indep"] += ni["expected"].tolist()
        rows["expected_indep_exact"] += rec["expected_exact_indep"].tolist()
        rows["expected_copula"] += nc["expected"].tolist()
        rows["excess"] += rec["excess"].tolist()
        rows["p_indep_pooled"] += ni["p_pooled"].tolist()
        rows["p_indep_own"] += ni["p_own"].tolist()
        rows["p_indep_exact"] += rec["p_exact_indep"].tolist()
        rows["q_indep"] += ni["q"].tolist()
        rows["p_copula_pooled"] += nc["p_pooled"].tolist()
        rows["q_copula"] += nc["q"].tolist()
        rows["p_conjunction"] += rec["p_conjunction"].tolist()
        rows["q_conjunction"] += rec["q_conjunction"].tolist()
        rows["multi_extreme"] += rec["multi_extreme"].tolist()
        rows["signature"] += rec["signatures"]
        rows["stratum"] += z["strata"].astype(np.int64).tolist()
        sweep.append({
            "tau": float(tau), "primary": bool(ti == 0), "n_places": int(U),
            "image_mean_count_raw": (
                smeta.get("image_mean_count_raw_per_tau") or {}
            ).get(str(float(tau))),
            "image_frac_any_extreme_raw": (
                smeta.get("image_frac_any_extreme_raw_per_tau") or {}
            ).get(str(float(tau))),
            "mean_count": float(rec["counts"].mean()),
            "median_count": float(np.median(rec["counts"])),
            "max_count": int(rec["counts"].max()),
            "null_max_count_indep": int(ni["max_count"].max()),
            "n_sig_indep": int(rec["n_sig_per_null"]["indep"]),
            "n_sig_copula": int(rec["n_sig_per_null"]["copula"]),
            "n_multi_extreme": int(rec["n_multi_extreme"]),
            "n_combination_hypotheses": int(rec["n_hypotheses"]),
            "n_combinations_realized": int((rec["combo_obs"] > 0).sum()),
            "n_combinations_multi_extreme": int(rec["n_combo_multi_extreme"]),
            "n_combinations_sig_per_null": rec["n_combo_sig_per_null"]})
        if ti == 0:
            primary = rec
    df = pd.DataFrame(rows)
    prim = df[df["tau"] == float(taus[0])].copy()
    order_idx = np.lexsort((-prim["excess"].to_numpy(),
                            prim["q_indep"].to_numpy()
                            + prim["q_copula"].to_numpy(),
                            -prim["n_extreme_axes"].to_numpy()))
    df = df.sort_values(["tau", "n_extreme_axes", "excess"],
                        ascending=[True, False, False]).reset_index(drop=True)
    _atomic_parquet(places_path(tag), pa.Table.from_pandas(df,
                                                           preserve_index=False))
    _write_meta(places_path(tag), want, extra={"n_rows": len(df)})
    smp = _sample_frames(tag, primary, order_idx, n_sample_places,
                         n_sample_frames, unit_keys)
    if smp is not None and len(smp):
        pmap = prim.reset_index(drop=True)
        sel = pmap.iloc[order_idx[:n_sample_places]].reset_index(drop=True)
        smp = smp.merge(sel[["unit", "unit_key_uint64", "n_frames",
                             "n_extreme_axes", "excess", "q_indep", "q_copula",
                             "signature", "centroid_easting",
                             "centroid_northing"]]
                        .assign(rank=np.arange(len(sel))), on="rank", how="left")
        smp = _attach_manifest_columns(smp)
        _atomic_parquet(samples_path(tag), pa.Table.from_pandas(
            smp, preserve_index=False))
        _write_meta(samples_path(tag), want, extra={"n_rows": len(smp)})
        log(f"wrote {samples_path(tag)} ({len(smp):,} frames over "
            f"{smp['rank'].nunique()} places)")
    # --- diagnostics: how independent ARE the axes at place level? -----------
    M = z["M"].astype(np.float64)
    R = spearman_corr(M)
    w = np.clip(np.linalg.eigvalsh(R), 0, None)
    eff_axes = float(w.sum() ** 2 / max((w ** 2).sum(), 1e-12))
    from scipy.stats import spearmanr
    size_rho = float(spearmanr(sizes, primary["counts"]).statistic)
    diag = {"n_axes": int(M.shape[1]), "effective_independent_axes": eff_axes,
            "max_abs_offdiag_spearman": float(np.abs(R - np.eye(len(R))).max()),
            "spearman_size_vs_count_primary_tau": size_rho,
            "k_strata": int(z["k_strata"])}
    allowed, refusal = _verdict_allowed(
        certified, cert_rep, n_axes=smeta.get("n_axes"),
        combo_order=smeta["params"].get("combo_order"))
    banner, verdict = None, None
    if certified and not allowed:
        banner = refusal
    elif not certified:
        banner = (f"UNCERTIFIED INSTRUMENT — REPORT-ONLY. {cert_msg}. Every "
                  f"table below is exported and descriptive; NO verdict is "
                  f"rendered and 'multi_extreme' rows are CANDIDATES until the "
                  f"known-answer battery passes.")
    s0 = sweep[0]
    if allowed:
        verdict = (
            f"CERTIFIED measurement ({cert_msg}): of {s0['n_places']:,} places "
            f"({smeta.get('unit_name')}, >= {smeta['params']['min_frames']} "
            f"frames), {s0['n_multi_extreme']:,} are MULTI-EXTREME at tau="
            f"{s0['tau']} — extreme on more axes than BOTH nulls explain "
            f"(independent shuffle: {s0['n_sig_indep']:,}; copula shuffle: "
            f"{s0['n_sig_copula']:,}; BH-FDR q <= {alpha}). Observed maximum "
            f"{s0['max_count']} axes vs a null maximum of "
            f"{s0['null_max_count_indep']}. {s0['n_combinations_multi_extreme']:,}"
            f" of the {s0['n_combination_hypotheses']:,} A-PRIORI order-"
            f"{smeta['params']['combo_order']} (axis, pole) pole sets "
            f"({s0['n_combinations_realized']:,} of which occur at all) clear "
            f"the family-wise permutation maximum under BOTH nulls. The count "
            f"is threshold-dependent BY "
            f"CONSTRUCTION — the tau sweep table, not this sentence, is the "
            f"citable record. Axes are not independent at place level "
            f"(effective independent axes {eff_axes:.1f} of {M.shape[1]}), "
            f"which is exactly why the copula null gates the verdict.")
    report = {
        "tag": tag, "variant": config.VARIANT,
        "certified_instrument": bool(certified), "certification": cert_msg,
        "banner": banner, "verdict": verdict, "alpha": float(alpha),
        "score_params": smeta["params"], "score_meta":
            {k: smeta.get(k) for k in ("n_scored", "n_axes", "n_units",
                                       "unit_name", "unit_source_used")},
        "null_params": nmeta["params"], "tau_sweep": sweep,
        "diagnostics": diag,
        "top_places": _top_places_records(prim, order_idx, 40),
        "top_combinations": _top_combos(cp, float(taus[0]), 30),
        "instrument_semantics": [
            "counts are threshold-dependent by construction: quote tau, and "
            "read the sweep table, never one number; only tau_role='primary' "
            "rows are results, the other tau rows are sensitivity",
            "robust z (median/MAD) — mean/sd would let the defining outliers "
            "mask extremity (0% breakdown)",
            "both nulls are exact permutations: per-axis marginals AND per-axis "
            "extreme counts are preserved; only co-occurrence is destroyed",
            "the independent shuffle cannot absorb genuine axis correlation — "
            "the gaussian-copula shuffle is the second, stricter gate, and a "
            "place/combination is 'multi_extreme' only if it beats BOTH",
            "places: the two nulls are combined as the intersection-union p "
            "max(p_indep, p_copula) with BH run ONCE on it — intersecting two "
            "separately-BH'd rejection sets is not FDR-controlled",
            "pooled within-stratum p depends only on (stratum, count): BH "
            "therefore selects a count threshold per stratum — the honest form "
            "of 'more axes than the null explains'",
            "combinations: the hypothesis space is the A-PRIORI grid of all "
            "C(A,order)*2**order pole sets from distinct axes, never the "
            "realized/screened set; --min-combo-count is a display filter only",
            "combination significance is FAMILY-WISE (permutation maximum of "
            "the surprise score over that whole grid), so a significant "
            "combination means 'above the strongest thing the null produced "
            "anywhere in the grid', which is stricter than an FDR claim",
            "size strata absorb the small-place noise that manufactures "
            "multi-extremity across all axes at once",
            "the per-image table is RAW: no null, no multiplicity control and "
            "no certification coverage exist at image level, and its counts are "
            "z-scored against the frame population, not the place population",
            "PREVALENCE CEILING: extremity is relative and both nulls are "
            "fitted to a matrix containing the signal, so a signature shared by "
            "a large minority of places stops reading as extreme. The battery "
            "measures the ceiling — read `prevalence_ceiling_characterisation` "
            "in the certification report before reporting any ABSENCE",
            "places are RANKED, never partitioned: this instrument replaces the "
            "archetype K convention precisely because no K is chosen"],
        "certification_checks": [
            {k: r[k] for k in ("check", "status", "measured")}
            for r in ((cert_rep or {}).get("checks") or [])],
    }
    _atomic_json(report_path(tag), report)
    _write_meta(report_path(tag), want)
    _atomic_text(report_path(tag).replace(".json", ".md"),
                 _render_md(report, prim, order_idx, tag))
    log(f"{'VERDICT rendered' if verdict else 'REPORT-ONLY (uncertified)'} -> "
        f"{report_path(tag)}")
    return report


def _attach_manifest_columns(smp):
    """Passthrough of the manifest columns a captioning leg needs to resolve the
    source JPEG (embedding_file + sample_key + image_type — NEVER the row index;
    the 2026-06-08 archetype-extractor bug). Only columns that exist are added."""
    import pandas as pd
    import pyarrow.parquet as pq
    mp = config.manifest_path()
    pf = pq.ParquetFile(mp)
    have = set(pf.schema_arrow.names)
    cols = [c for c in ("image_id", "sample_key", "embedding_file", "image_type",
                        "source_dataset", "lv95_easting", "lv95_northing")
            if c in have]
    if not cols:
        return smp
    gi = smp["global_index"].to_numpy(np.int64)
    # Row-group-scoped read. `pd.read_parquet(columns=...)` would materialise
    # ~7.1M rows of object-dtype strings (multi-GB) at the last stage of an
    # otherwise cheap step, on a box that runs concurrent GPU lanes, just to
    # index a couple of thousand rows. Peak memory here is one row group.
    starts = np.cumsum([0] + [pf.metadata.row_group(g).num_rows
                              for g in range(pf.num_row_groups)])
    grp = np.searchsorted(starts, gi, side="right") - 1
    out = {c: np.empty(gi.size, object) for c in cols}
    n_rg = 0
    for g in np.unique(grp):
        sel = np.flatnonzero(grp == g)
        tab = pf.read_row_group(int(g), columns=cols)
        loc = gi[sel] - starts[g]
        n_rg += 1
        for c in cols:
            out[c][sel] = np.asarray(tab.column(c))[loc]
    log(f"manifest passthrough: {len(cols)} columns from {n_rg} of "
        f"{pf.num_row_groups} row groups ({gi.size:,} frames)")
    for c in cols:
        v = out[c]
        smp[c] = (pd.to_numeric(v, errors="coerce")
                  if c in ("lv95_easting", "lv95_northing") else v)
    return smp


def _top_places_records(prim, order_idx, n):
    out = []
    p = prim.reset_index(drop=True)
    for r in order_idx[:n]:
        row = p.iloc[int(r)]
        out.append({"unit": row["unit"], "n_frames": int(row["n_frames"]),
                    "easting": float(row["centroid_easting"]),
                    "northing": float(row["centroid_northing"]),
                    "n_extreme_axes": int(row["n_extreme_axes"]),
                    "expected": round(float(row["expected_indep"]), 2),
                    "excess": round(float(row["excess"]), 2),
                    "q_indep": float(row["q_indep"]),
                    "q_copula": float(row["q_copula"]),
                    "multi_extreme": bool(row["multi_extreme"]),
                    "signature": row["signature"]})
    return out


def _top_combos(cp, tau, n):
    import pandas as pd
    c = pd.read_parquet(cp)
    if not len(c):
        return []
    c = c[c["tau"] == tau].sort_values(["multi_extreme", "surprise_score"],
                                       ascending=[False, False]).head(n)
    return c.to_dict("records")


def _render_md(rep, prim, order_idx, tag):
    md = [f"# Multi-extremity — places at the extreme of the most axes "
          f"({tag}, variant {rep['variant']})", ""]
    if rep["banner"]:
        md += [f"> **{rep['banner']}**", ""]
    sm = rep["score_meta"]
    md += [f"- {sm.get('n_units'):,} places (`{sm.get('unit_name')}`, "
           f">= {rep['score_params']['min_frames']} frames) x "
           f"{sm.get('n_axes')} axes; {sm.get('n_scored'):,} scored frames; "
           f"axis scores `{rep['score_params']['scores']}`",
           f"- nulls: {rep['null_params']['n_null']} draws each, within "
           f"{rep['diagnostics']['k_strata']} size strata; alpha={rep['alpha']}. "
           f"PLACES are corrected by one BH-FDR pass on the intersection-union "
           f"p max(p_indep, p_copula); COMBINATIONS by a family-wise "
           f"permutation maximum over all "
           f"{rep['tau_sweep'][0]['n_combination_hypotheses']:,} a-priori pole "
           f"sets (not BH, and not the realized subset)",
           f"- axes are NOT independent at place level: effective independent "
           f"axes **{rep['diagnostics']['effective_independent_axes']:.1f}** of "
           f"{rep['diagnostics']['n_axes']} (max |off-diagonal Spearman| "
           f"{rep['diagnostics']['max_abs_offdiag_spearman']:.2f}) — the reason "
           f"the copula null gates the verdict",
           f"- Spearman(frames per place, count) at the primary tau: "
           f"{rep['diagnostics']['spearman_size_vs_count_primary_tau']:+.2f} "
           f"(characterisation; the size strata are what control it)", "",
           "## tau sensitivity (the registered sweep — read this, not one number)",
           "",
           "The `image mean count (RAW)` column is a frame-level count with NO "
           "null, NO multiplicity control and NO certification coverage, "
           "z-scored against the FRAME population; every other column is "
           "place-level and null-corrected. The two are not comparable — the "
           "column is here for scale, not for inference.", "",
           "| tau | image mean count (RAW, no null) | place mean count | "
           "median | max | null max | sig (indep) | sig (copula) | "
           "MULTI-EXTREME | a-priori combos | combos realized | "
           "combos family-wise significant |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in sorted(rep["tau_sweep"], key=lambda r: r["tau"]):
        imc = s.get("image_mean_count_raw")
        md.append(f"| {s['tau']}{' (primary)' if s.get('primary') else ''} | "
                  f"{'n/a' if imc is None else format(imc, '.2f')} | "
                  f"{s['mean_count']:.2f} | "
                  f"{s['median_count']:.0f} | {s['max_count']} | "
                  f"{s['null_max_count_indep']} | {s['n_sig_indep']:,} | "
                  f"{s['n_sig_copula']:,} | **{s['n_multi_extreme']:,}** | "
                  f"{s['n_combination_hypotheses']:,} | "
                  f"{s['n_combinations_realized']:,} | "
                  f"{s['n_combinations_multi_extreme']:,} |")
    md += ["", f"## top places (tau = {rep['tau_sweep'][0]['tau']})", "",
           "| # | place | frames | E | N | axes | expected | excess | q(indep) "
           "| q(copula) | multi-extreme | signature |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(rep["top_places"], 1):
        md.append(f"| {i} | `{r['unit']}` | {r['n_frames']:,} | "
                  f"{r['easting']:.0f} | {r['northing']:.0f} | "
                  f"**{r['n_extreme_axes']}** | {r['expected']:.2f} | "
                  f"{r['excess']:+.2f} | {r['q_indep']:.3g} | "
                  f"{r['q_copula']:.3g} | "
                  f"{'**YES**' if r['multi_extreme'] else 'no'} | "
                  f"{r['signature']} |")
    md += ["", f"## top combinations (tau = {rep['tau_sweep'][0]['tau']}, "
           f"order {rep['score_params']['combo_order']}; family = "
           f"{rep['tau_sweep'][0]['n_combination_hypotheses']:,} a-priori pole "
           f"sets, family-wise permutation maximum)", "",
           "| combination | observed | expected (indep) | expected (copula) | "
           "lift (copula) | surprise | p_fwer(indep) | p_fwer(copula) | "
           "above both |",
           "|---|---|---|---|---|---|---|---|---|"]
    for c in rep["top_combinations"]:
        md.append(f"| {c['combination']} | {int(c['observed'])} | "
                  f"{c['expected_indep']:.2f} | {c['expected_copula']:.2f} | "
                  f"{c['lift_copula']:.2f} | {c['surprise_score']:.2f} | "
                  f"{c['p_fwer_indep']:.3g} | {c['p_fwer_copula']:.3g} | "
                  f"{'YES' if c['multi_extreme'] else 'no'} |")
    md += ["", "## verdict", ""]
    md += [f"**{rep['verdict']}**" if rep["verdict"] else
           "**None — uncertified instrument or insufficient certification "
           "scale (report-only).**", "", "## instrument semantics", ""]
    md += [f"- {s}" for s in rep["instrument_semantics"]]
    return "\n".join(md) + "\n"


# ===========================================================================
# Selftest (CPU-only, tiny synthetic, no real artifacts, no GPU, no network)
# ===========================================================================
def _write_e2e_dataset(dset, n=6000, A=10, U=120, seed=0):
    """Tiny axis-atlas + manifest + WS1-units dataset in an isolated SYNTH_OUT
    dir, with a KNOWN planted multi-extreme place set, so the real stages run
    end-to-end without touching production artifacts."""
    import pandas as pd
    os.makedirs(os.path.join(dset, "axis_atlas"), exist_ok=True)
    os.makedirs(os.path.join(dset, "logs"), exist_ok=True)
    rng = np.random.default_rng(seed)
    unit_of = rng.integers(0, U, n)
    place = rng.standard_normal((U, A))
    planted = rng.choice(U, 6, replace=False)
    for u in planted:
        ax = rng.choice(A, 5, replace=False)
        place[u, ax] += 4.0 * rng.choice([-1.0, 1.0], ax.size)
    Z = place[unit_of] + 0.5 * rng.standard_normal((n, A))
    cols = {"global_index_7b": np.arange(n, dtype=np.int64)}
    for a in range(A):
        cols[f"axis_{a + 1:02d}"] = Z[:, a].astype(np.float32)
    pd.DataFrame(cols).to_parquet(
        os.path.join(dset, "axis_atlas", "axis_scores.parquet"), index=False)
    E0, N0 = 2_500_000.0, 1_100_000.0
    pd.DataFrame({
        "image_id": [f"e2e_{i:06d}" for i in range(n)],
        "sample_key": [f"k{i:06d}" for i in range(n)],
        "embedding_file": ["shard_000.tar"] * n,
        "image_type": ["e2e"] * n,
        "lv95_easting": E0 + (unit_of % 12) * 5000 + rng.uniform(0, 500, n),
        "lv95_northing": N0 + (unit_of // 12) * 5000 + rng.uniform(0, 500, n),
    }).to_parquet(os.path.join(dset, "manifest.parquet"), index=False)
    pd.DataFrame({"h3_r6": (unit_of.astype(np.uint64) + np.uint64(10 ** 12))
                  }).to_parquet(os.path.join(dset, "ws1_units.parquet"),
                                index=False)
    return planted


def _dup_gid_dataset(dset, seed=11):
    """Same e2e dataset, but with ONE duplicated global_index_7b — the F8-class
    corruption a bounds check cannot see."""
    import pandas as pd
    _write_e2e_dataset(dset, seed=seed)
    ap = os.path.join(dset, "axis_atlas", "axis_scores.parquet")
    df = pd.read_parquet(ap)
    g = df["global_index_7b"].to_numpy().copy()
    g[-1] = g[0]
    df["global_index_7b"] = g
    df.to_parquet(ap, index=False)
    return dset


def _run_stage_subprocess(dset, cert_dir, args_list):
    env = dict(os.environ, LANDSCAPE_VARIANT="synthetic", SYNTH_OUT=dset,
               SYNTH_DIM="16", REDUCTION_TAG="native16",
               CUDA_VISIBLE_DEVICES="", MULTIEXT_CERT_DIR=cert_dir,
               LANDSCAPE_LOG_DIR=os.path.join(dset, "logs"),
               OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4",
               MKL_NUM_THREADS="4")
    r = subprocess.run([sys.executable, os.path.abspath(__file__), *args_list],
                       cwd=BASE, env=env, capture_output=True, text=True,
                       timeout=3600)
    if r.returncode != 0:
        print(r.stdout[-4000:])
        print(r.stderr[-4000:], file=sys.stderr)
    return r


def run_selftest():
    t0 = time.time()
    fails = []

    def _check(name, cond, detail=""):
        print(f"[selftest] {'PASS' if cond else 'FAIL'}: {name}"
              + (f" ({detail})" if detail else ""))
        if not cond:
            fails.append(name)

    def _raises(fn, needle):
        try:
            fn()
        except Exception as e:                     # noqa: BLE001 (test helper)
            return needle in str(e)
        return False

    tmp = tempfile.mkdtemp(prefix="s25_selftest_")
    print(f"[selftest] tmp dir: {tmp}")
    try:
        # 0. primitives -------------------------------------------------------
        x = np.array([[0.0], [1.0], [2.0], [3.0], [100.0]])
        Z, med, mad = robust_z_columns(x)
        _check("robust_z_uses_median_mad",
               abs(med[0] - 2.0) < 1e-9 and abs(mad[0] - 1.4826) < 1e-3
               and Z[4, 0] > 60,
               f"med={med[0]}, mad={mad[0]:.3f}, z_outlier={Z[4, 0]:.1f}")
        xm = np.column_stack([x[:, 0], np.zeros(5)])
        try:
            robust_z_columns(xm)
            _check("zero_mad_is_fatal", False, "no exception raised")
        except ValueError as e:
            _check("zero_mad_is_fatal", "MAD" in str(e))
        codes = extreme_codes(np.array([[-3.0, 0.0, 2.5]]), 2.0)
        _check("extreme_codes_signed",
               codes.tolist() == [[-1, 0, 1]], f"{codes.tolist()}")
        _check("signature_string_format",
               signature_string(codes[0]) == "axis01- axis03+",
               signature_string(codes[0]))
        E = pole_matrix(codes)
        _check("pole_matrix_layout",
               E.shape == (1, 6) and E[0, 1] and E[0, 4]
               and not E[0, 0] and not E[0, 5])
        sf = poisson_binomial_sf(np.array([0.5, 0.5]), 2)
        _check("poisson_binomial_exact",
               np.allclose(sf, [1.0, 0.75, 0.25]), f"{sf}")
        # --- the a-priori combination family (the BH/FWER denominator) -------
        _check("apriori_family_size_formula",
               (n_combo_hypotheses(32, 2), n_combo_hypotheses(32, 3),
                n_combo_hypotheses(24, 3))== (1984, 39680, 16192),
               f"A=32 order2={n_combo_hypotheses(32, 2)}, order3="
               f"{n_combo_hypotheses(32, 3)}, A=24 order3="
               f"{n_combo_hypotheses(24, 3)}")
        fam = combo_family(5, 3)
        ax = fam // 2
        _check("apriori_family_is_complete_and_axis_distinct",
               fam.shape == (n_combo_hypotheses(5, 3), 3)
               and len({tuple(r) for r in fam.tolist()}) == fam.shape[0]
               and bool((np.diff(np.sort(ax, axis=1), axis=1) > 0).all())
               and bool((np.diff(fam, axis=1) > 0).all()),
               f"{fam.shape[0]} unique axis-distinct ascending pole sets")
        _check("apriori_family_refuses_silent_truncation",
               _raises(lambda: combo_family(32, 3, max_combos=1000),
                       "hypotheses"))
        # order-2 branch (the PRODUCTION default) vs the generic order-N branch:
        # the matmul path and the chunked-AND path must agree exactly
        rg0 = np.random.default_rng(7)
        Erand = rg0.random((200, 24)) < 0.15
        fam2 = combo_family(12, 2)
        c_mm = combo_counts(Erand, fam2, 2)
        c_and = np.array([int((Erand[:, a] & Erand[:, b]).sum())
                          for a, b in fam2.tolist()], np.int64)
        _check("combo_counts_order2_matmul_matches_bitwise",
               np.array_equal(c_mm, c_and),
               f"{fam2.shape[0]} pairs, max count {int(c_mm.max())}")
        fam3 = combo_family(12, 3)
        c3 = combo_counts(Erand, fam3, 3)
        c3ref = np.array([int((Erand[:, a] & Erand[:, b] & Erand[:, c]).sum())
                          for a, b, c in fam3.tolist()], np.int64)
        _check("combo_counts_order3_fastpath_matches_bitwise",
               np.array_equal(c3, c3ref),
               f"{c3.size} triples, max count {int(c3.max())}")
        fam4 = combo_family(9, 4)                 # exercises the generic branch
        c4 = combo_counts(Erand, fam4, 4, chunk=11)
        c4ref = np.array([int((Erand[:, a] & Erand[:, b] & Erand[:, c]
                               & Erand[:, d]).sum())
                          for a, b, c, d in fam4.tolist()], np.int64)
        _check("combo_counts_generic_chunked_matches_bitwise",
               np.array_equal(c4, c4ref), f"{c4.size} order-4 sets, chunk=11")
        # THE observed-vs-null counter identity (review's own scenario): 10
        # places on exactly {50,52} plus 20 places active on 30 poles INCLUDING
        # {50,52}. The true count is 30; a per-place enumeration capped at 24
        # active poles reported 10.
        Ebig = np.zeros((30, 64), bool)
        Ebig[:10, [50, 52]] = True
        wide = [j for j in range(0, 64, 2)][:30]
        assert 50 in wide and 52 in wide and len(wide) == 30
        Ebig[10:, wide] = True
        pair = np.array([[50, 52]], np.int16)
        _check("observed_counter_is_the_null_counter_above_24_poles",
               int(combo_counts(Ebig, pair, 2)[0]) == 30
               and int((Ebig[:, 50] & Ebig[:, 52]).sum()) == 30,
               f"count={int(combo_counts(Ebig, pair, 2)[0])} (true 30; the "
               f"retired per-place enumeration reported 10)")
        # A legitimate big-but-cheap configuration must NOT be refused. The
        # retired guard summed len(active)**order over places and refused the
        # review's 5,000-places x 50-active-poles order-3 run at "~6.2e+08 ops";
        # run that exact configuration end to end here and time it.
        Ewide = np.ones((5000, 50), bool)
        t_w = time.time()
        fam_w = combo_family(25, 3)
        cnt_w = combo_counts(Ewide, fam_w, 3)
        dt_w = time.time() - t_w
        _check("cost_guard_admits_5000_places_x_50_poles_at_order3",
               fam_w.shape[0] == n_combo_hypotheses(25, 3) == 18400
               and int(cnt_w.min()) == 5000 and dt_w < 60,
               f"A=25 (50 poles) order 3 -> {fam_w.shape[0]:,} hypotheses "
               f"counted over 5,000 places in {dt_w:.2f}s (the retired guard "
               f"REFUSED this at '~6.2e+08 ops')")
        # surprise score: exact Poisson tail, floored, monotone
        s_ = combo_score(np.array([0, 1, 2]), np.array([1.0, 1.0, 1.0]))
        _check("combo_score_is_exact_poisson_tail",
               abs(s_[0] - 0.0) < 1e-12
               and abs(10 ** (-s_[1]) - (1 - np.exp(-1.0))) < 1e-12
               and abs(10 ** (-s_[2]) - (1 - 2 * np.exp(-1.0))) < 1e-12,
               f"P(>=1)={10 ** -s_[1]:.4f}, P(>=2)={10 ** -s_[2]:.4f}")
        _check("combo_score_floors_impossible_expectations",
               np.isfinite(combo_score(np.array([1]), np.array([0.0]))[0]),
               f"score={combo_score(np.array([1]), np.array([0.0]))[0]:.2f}")
        # both nulls are exact permutations: per-axis extreme counts preserved
        rng = np.random.default_rng(0)
        Mt = rng.standard_normal((300, 6))
        Zt, _, _ = robust_z_columns(Mt)
        ct = extreme_codes(Zt, 1.5)
        st, kst = size_strata(np.full(300, 10.0), 3)
        sb = _sorted_codes_by_stratum(ct, Mt, st, kst)
        ch = _copula_cholesky(Mt)
        keep = True
        for kind in ("indep", "copula"):
            nc = draw_null_codes(sb, 300, 6, kind, np.random.default_rng(1),
                                 chol=ch)
            keep &= bool(np.array_equal(np.sort(nc, axis=0), np.sort(ct, axis=0)))
        _check("nulls_are_exact_permutations", keep,
               "per-axis marginals + extreme counts preserved by both nulls")
        _check("parse_taus_deduplicates",
               _parse_taus("2.0,2.5,2.5,1.5", 2.0) == [2.0, 1.5, 2.5]
               and _parse_taus("2.0,2.0", 2.0) == [2.0],
               f"{_parse_taus('2.0,2.5,2.5,1.5', 2.0)}")
        # manifest passthrough must touch only the row groups that hold the
        # requested rows (it used to materialise ~7.1M object-dtype strings for
        # ~2,400 frames)
        import io
        import contextlib
        import pandas as _pd
        import pyarrow as _pa
        import pyarrow.parquet as _pq
        mtest = os.path.join(tmp, "manifest_rg.parquet")
        NRG, RG = 20, 500
        _pq.write_table(_pa.table({
            "image_id": [f"i{i:06d}" for i in range(NRG * RG)],
            "sample_key": [f"k{i:06d}" for i in range(NRG * RG)],
            "embedding_file": ["s.tar"] * (NRG * RG),
            "image_type": ["t"] * (NRG * RG),
            "lv95_easting": np.arange(NRG * RG, dtype=np.float64),
            "lv95_northing": np.arange(NRG * RG, dtype=np.float64)}),
            mtest, row_group_size=RG)
        _mp_old = config.manifest_path
        want_rows = np.array([3, 7, RG * 19 + 11], np.int64)
        try:
            config.manifest_path = lambda *a, **k: mtest
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                got = _attach_manifest_columns(
                    _pd.DataFrame({"global_index": want_rows}))
        finally:
            config.manifest_path = _mp_old
        line = [l for l in buf.getvalue().splitlines() if "passthrough" in l]
        n_rg_read = int(line[0].split("from ")[1].split(" of ")[0]) if line else -1
        _check("manifest_passthrough_reads_only_needed_row_groups",
               n_rg_read == 2
               and list(got["image_id"]) == [f"i{i:06d}" for i in want_rows]
               and np.allclose(got["lv95_easting"].to_numpy(float), want_rows),
               f"{n_rg_read} of {NRG} row groups for {want_rows.size} rows; "
               f"values correct")
        _check("meta_sidecar_lives_in_meta_subdir",
               meta_path("/x/multi_extremity/a_t.parquet")
               == "/x/multi_extremity/meta/a_t.parquet.meta.json",
               meta_path("/x/multi_extremity/a_t.parquet"))
        # the family-wise combination p: exact by construction on a known
        # max-null (the review's own re-measurement of the BH denominator bug)
        acc_ = {"hist": np.zeros((1, 3), np.int64), "unit_ge": np.zeros(2, np.int64),
                "max_count": np.zeros(9, np.int32),
                "combo_ge": np.zeros(2, np.int64), "combo_sum": np.zeros(2),
                "combo_sumsq": np.zeros(2),
                "combo_max_score": np.arange(9.0), "n_null": 9}
        obs_ = {"counts": np.zeros(2, np.int32), "codes": np.zeros((2, 2), np.int8),
                "combo_idx": np.array([[0, 2], [1, 3]], np.int16),
                "combo_obs": np.array([5, 0]),
                "combo_exp_ref": np.array([1e-9, 1.0])}
        an_ = _assemble_null(acc_, obs_, np.zeros(2, np.int32), 1)
        # obs score for combo 0: count 5 at the floored lambda -> huge; the null
        # maximum never reaches it -> p = (0+1)/10. combo 1 has count 0 -> score
        # 0, which EVERY draw's maximum reaches -> p = (9+1)/10 = 1.
        _check("family_wise_p_counts_draws_whose_grid_max_reached_the_score",
               abs(an_["combo_p_fwer"][0] - 0.1) < 1e-12
               and abs(an_["combo_p_fwer"][1] - 1.0) < 1e-12,
               f"{an_['combo_p_fwer'].tolist()}")

        # 1. tiny known-answer battery (the gate) -----------------------------
        cert_dir = os.path.join(tmp, "cert")
        rep = run_certify(out_dir=cert_dir, scale="tiny")
        for row in rep["checks"]:
            print(f"[selftest]   battery {row['status']}: {row['check']} — "
                  f"{row['measured']}")
        status = {r["check"]: r["status"] for r in rep["checks"]}
        expected = {"planted_places_recovered", "planted_combination_surfaces",
                    "planted_combination_surfaces_order2",
                    "high_prevalence_signature_still_surfaces",
                    "independent_field_no_false_multi_extremity",
                    "shuffled_null_matches_exact_poisson_binomial",
                    "own_draw_p_agrees_with_pooled",
                    "heavy_tail_absorbed_by_marginal_preserving_shuffle",
                    "correlated_axes_absorbed_by_copula_null",
                    "size_noise_absorbed_by_strata",
                    "no_false_combinations_independent",
                    "no_false_combinations_heavy_tail",
                    "no_false_combinations_correlated",
                    "no_false_combinations_size_noise_stratified",
                    "no_false_combinations_independent_order2"}
        _check("battery_has_all_gate_rows", not (expected - set(status)),
               f"missing: {expected - set(status)}")
        bad = [c for c in sorted(expected) if status.get(c) != "PASS"]
        _check("battery_all_gate_rows_pass", not bad, f"failing: {bad}")
        _check("battery_certified_consistent",
               rep["certified"] == (not any(r["status"] == "FAIL"
                                            for r in rep["checks"])))
        rep2 = run_certify(out_dir=cert_dir, scale="tiny")
        _check("certify_idempotent", rep2["timestamp"] == rep["timestamp"])
        _check("marker_matches_verdict",
               os.path.exists(os.path.join(cert_dir, CERT_MARKER_NAME))
               == bool(rep["certified"]))

        # 2. the gate honours failure, staleness and corruption ---------------
        for name, payload, needle in (
                ("gate_refuses_failed_battery",
                 {"certified": False, "params": {"scale": "tiny"}}, "UNCERTIFIED"),
                ("gate_refuses_stale_fingerprint",
                 dict(rep, estimator_fingerprint="deadbeef", certified=True),
                 "STALE")):
            d = os.path.join(tmp, name)
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, CERT_REPORT_NAME), "w") as f:
                json.dump(payload, f, default=_json_default)
            os.environ["MULTIEXT_CERT_DIR"] = d
            ok, msg, _ = certification_status()
            _check(name, ok is False and needle in msg, msg[:70])
        d = os.path.join(tmp, "cert_corrupt")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, CERT_REPORT_NAME), "w") as f:
            f.write('{"certified": true, "par')          # truncated mid-write
        os.environ["MULTIEXT_CERT_DIR"] = d
        ok, msg, _ = certification_status()
        _check("gate_refuses_corrupt_report", ok is False and "corrupt" in msg.lower())
        os.environ.pop("MULTIEXT_CERT_DIR", None)
        old = config.VARIANT
        try:
            config.VARIANT = "unit_test_real"
            geo = {"params": {"scale": "full", "A": 32, "combo_orders": [2, 3]}}
            a1, n1 = _verdict_allowed(True, {"params": {"scale": "tiny"}})
            a2, _ = _verdict_allowed(True, {"params": {"scale": "full"}})
            a3, _ = _verdict_allowed(False, {"params": {"scale": "full"}})
            a4, n4 = _verdict_allowed(True, geo, n_axes=48, combo_order=2)
            a5, n5 = _verdict_allowed(True, geo, n_axes=32, combo_order=4)
            a6, _ = _verdict_allowed(True, geo, n_axes=32, combo_order=2)
        finally:
            config.VARIANT = old
        _check("verdict_requires_full_scale_for_real_variants",
               a1 is False and bool(n1) and a2 is True and a3 is False)
        _check("verdict_requires_certified_geometry",
               a4 is False and "48 axes" in (n4 or "")
               and a5 is False and "order 4" in (n5 or "") and a6 is True,
               f"A>cert refused={a4 is False}, order-not-certified "
               f"refused={a5 is False}, in-geometry allowed={a6}")

        # 3. end-to-end real-stage path, first UNCERTIFIED -> report-only -----
        dset = os.path.join(tmp, "e2e")
        planted = _write_e2e_dataset(dset)
        empty_cert = os.path.join(tmp, "cert_empty")
        os.makedirs(empty_cert, exist_ok=True)
        args = ["run", "--unit", "h3_r6", "--unit-source", "ws1_units",
                "--min-frames", "20", "--n-null", "199", "--taus", "2.0,2.5",
                "--combo-order", "2", "--min-combo-count", "2"]
        r1 = _run_stage_subprocess(dset, empty_cert, args)
        _check("e2e_uncertified_run_rc0", r1.returncode == 0)
        rp = os.path.join(dset, "multi_extremity",
                          "multi_extremity_report_native16.json")
        pp = os.path.join(dset, "multi_extremity",
                          "multi_extremity_places_native16.parquet")
        _check("e2e_outputs_exist", os.path.exists(rp) and os.path.exists(pp))
        if os.path.exists(rp):
            rj = json.load(open(rp))
            _check("e2e_uncertified_no_verdict",
                   rj["certified_instrument"] is False and rj["verdict"] is None
                   and "UNCERTIFIED" in (rj["banner"] or ""))
            _check("e2e_md_banner",
                   "UNCERTIFIED" in open(rp.replace(".json", ".md")).read())
            _check("e2e_tau_sweep_is_a_table", len(rj["tau_sweep"]) == 2,
                   f"{len(rj['tau_sweep'])} tau rows")
        if os.path.exists(pp):
            import pandas as pd
            pdf = pd.read_parquet(pp)
            prim = pdf[pdf.tau == 2.0]
            got = set(prim.loc[prim.multi_extreme, "unit_key_uint64"]
                      .astype(np.uint64) - np.uint64(10 ** 12))
            _check("e2e_planted_places_recovered",
                   len(got) > 0 and got <= set(int(x) for x in planted),
                   f"found {sorted(got)} vs planted {sorted(planted.tolist())}")
            _check("e2e_signature_column_readable",
                   prim.loc[prim.multi_extreme, "signature"].str.contains(
                       "axis").all() if prim.multi_extreme.any() else False)
            _check("e2e_places_conjunction_is_one_bh_on_max_p",
                   np.allclose(pdf["p_conjunction"],
                               np.maximum(pdf["p_indep_pooled"],
                                          pdf["p_copula_pooled"]))
                   and bool((pdf["multi_extreme"]
                             == (pdf["q_conjunction"] <= 0.05)).all()),
                   "multi_extreme == BH(max(p_indep, p_copula)) <= alpha")
            _check("e2e_non_primary_tau_is_stamped_sensitivity",
                   set(pdf.loc[pdf.tau == 2.0, "tau_role"]) == {"primary"}
                   and set(pdf.loc[pdf.tau == 2.5, "tau_role"]) ==
                   {"sensitivity"},
                   f"{sorted(set(zip(pdf.tau, pdf.tau_role)))}")
        ip = os.path.join(dset, "multi_extremity",
                          "multi_extremity_images_native16.parquet")
        if os.path.exists(ip):
            import pandas as pd
            icols = set(pd.read_parquet(ip).columns)
            imeta = json.load(open(meta_path(ip)))
            _check("e2e_image_counts_are_named_raw_and_flagged_uncorrected",
                   {"n_extreme_raw", "n_extreme_raw_tau20",
                    "n_extreme_raw_tau25"} <= icols
                   and not any(c == "n_extreme" or c.startswith("n_extreme_tau")
                               for c in icols)
                   and imeta.get("uncorrected") is True
                   and "NO NULL IS APPLIED AT IMAGE LEVEL" in imeta.get("note", ""),
                   f"{sorted(c for c in icols if c.startswith('n_extreme'))}")
        cbp = os.path.join(dset, "multi_extremity",
                           "multi_extremity_combos_native16.parquet")
        if os.path.exists(cbp):
            import pandas as pd
            cdf = pd.read_parquet(cbp)
            cmeta = json.load(open(meta_path(cbp)))
            # A=10 axes in the e2e dataset, order 2 -> C(10,2)*4 = 180
            _check("e2e_combination_family_is_a_priori_not_screened",
                   cmeta["n_hypotheses"] == n_combo_hypotheses(10, 2) == 180
                   and {"p_fwer_indep", "p_fwer_copula", "tau_role"}
                   <= set(cdf.columns)
                   and not {"q_indep", "q_copula"} & set(cdf.columns),
                   f"family={cmeta['n_hypotheses']} (a-priori 180), "
                   f"{len(cdf)} rows displayed")
            if len(cdf):
                _check("e2e_combination_significance_is_family_wise",
                       bool((cdf["multi_extreme"]
                             == ((cdf["p_fwer_indep"] <= 0.05)
                                 & (cdf["p_fwer_copula"] <= 0.05))).all()))
        sp = os.path.join(dset, "multi_extremity",
                          "multi_extremity_samples_native16.parquet")
        if os.path.exists(sp):
            import pandas as pd
            sdf = pd.read_parquet(sp)
            _check("e2e_sample_list_resolvable",
                   {"global_index", "sample_key", "embedding_file",
                    "image_type", "signature"} <= set(sdf.columns)
                   and len(sdf) > 0, f"{len(sdf)} frames")
        # 3b. the other two place sources (isolated dataset, no ws1_units on
        #     disk so `auto` must resolve to `derive`) -----------------------
        dset2 = os.path.join(tmp, "e2e_units")
        _write_e2e_dataset(dset2, seed=3)
        os.remove(os.path.join(dset2, "ws1_units.parquet"))
        rg = _run_stage_subprocess(dset2, empty_cert,
                                   ["score", "--unit", "grid:5000",
                                    "--min-frames", "20", "--taus", "2.0"])
        _check("e2e_grid_unit_source_rc0", rg.returncode == 0
               and os.path.exists(os.path.join(
                   dset2, "multi_extremity",
                   "multi_extremity_score_native16.npz")))
        rd = _run_stage_subprocess(dset2, empty_cert,
                                   ["score", "--unit", "h3_r6", "--force",
                                    "--min-frames", "20", "--taus", "2.0"])
        _check("e2e_auto_falls_to_derive_when_ws1_absent",
               rd.returncode == 0 and "auto -> derive" in rd.stdout,
               rd.stdout.strip().splitlines()[0] if rd.stdout else "")
        # 3c. LOCATION-weighted place statistic: one burst must not own a place.
        #     The e2e frames are scattered inside each unit, so median_by_coord
        #     must run, report >1 coordinate per place, and produce a DIFFERENT
        #     place matrix from the frame-weighted median.
        dset3 = os.path.join(tmp, "e2e_coord")
        _write_e2e_dataset(dset3, seed=5)
        rc1 = _run_stage_subprocess(dset3, empty_cert,
                                    ["score", "--unit", "h3_r6", "--min-frames",
                                     "20", "--taus", "2.0"])
        Mfr = np.load(os.path.join(dset3, "multi_extremity",
                                   "multi_extremity_score_native16.npz"))["M"]
        rc2 = _run_stage_subprocess(dset3, empty_cert,
                                    ["score", "--unit", "h3_r6", "--force",
                                     "--min-frames", "20", "--taus", "2.0",
                                     "--place-stat", "median_by_coord"])
        Mco = np.load(os.path.join(dset3, "multi_extremity",
                                   "multi_extremity_score_native16.npz"))["M"]
        _check("e2e_place_stat_median_by_coord",
               rc1.returncode == 0 and rc2.returncode == 0
               and "median_by_coord" in rc2.stdout
               and Mco.shape == Mfr.shape and not np.allclose(Mco, Mfr),
               ([ln for ln in rc2.stdout.splitlines()
                 if "median_by_coord" in ln] or ["(no log line)"])[0].strip())
        _check("e2e_duplicate_gid_is_fatal",
               _run_stage_subprocess(
                   _dup_gid_dataset(os.path.join(tmp, "e2e_dupgid")),
                   empty_cert,
                   ["score", "--unit", "h3_r6", "--min-frames", "20",
                    "--taus", "2.0"]).returncode != 0,
               "a repeated global_index_7b must stop the run, not double-weight")

        # 4. idempotency + checkpoint honesty ---------------------------------
        r2 = _run_stage_subprocess(dset, empty_cert, args)
        _check("e2e_second_run_skips",
               r2.returncode == 0 and r2.stdout.count("SKIP") >= 4,
               f"{r2.stdout.count('SKIP')} SKIP lines")
        r3 = _run_stage_subprocess(dset, empty_cert,
                                   ["null", "--n-null", "99"])
        _check("changed_params_die_loudly",
               r3.returncode != 0
               and "DIFFERENT params" in (r3.stdout + r3.stderr))
        # 5. verdict plumbing once the gate is satisfied ----------------------
        vc = cert_dir if rep["certified"] else os.path.join(tmp, "cert_forced")
        if not rep["certified"]:
            os.makedirs(vc, exist_ok=True)
            with open(os.path.join(vc, CERT_REPORT_NAME), "w") as f:
                json.dump(dict(rep, certified=True), f, default=_json_default)
            print("[selftest] tiny battery FAILED — verdict plumbing tested via "
                  "a fabricated certified report (does NOT certify anything)")
        r4 = _run_stage_subprocess(dset, vc, ["report", "--force"])
        _check("e2e_certified_report_rc0", r4.returncode == 0)
        if os.path.exists(rp):
            rj = json.load(open(rp))
            _check("e2e_certified_verdict_rendered",
                   rj["certified_instrument"] is True and rj["verdict"])
        # 6. stale upstream: tamper the score meta -> null must refuse --------
        smp = os.path.join(dset, "multi_extremity", "meta",
                           "multi_extremity_score_native16.npz.meta.json")
        _check("meta_sidecars_are_out_of_the_json_glob_namespace",
               os.path.exists(smp)
               and not any(n.endswith(".meta.json") for n in os.listdir(
                   os.path.join(dset, "multi_extremity"))),
               f"sidecars under meta/, report json alone in the dir")
        m = json.load(open(smp))
        m["params"]["scores_fingerprint"] = "deadbeef"
        json.dump(m, open(smp, "w"))
        r5 = _run_stage_subprocess(dset, empty_cert, ["null"])
        _check("stale_upstream_dies_loudly",
               r5.returncode != 0
               and "DIFFERENT params" in (r5.stdout + r5.stderr))
    finally:
        if fails:
            print(f"[selftest] keeping tmp dir for inspection: {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)
    mins = (time.time() - t0) / 60.0
    if fails:
        print(f"[selftest] FAILED ({len(fails)}): {fails}  ({mins:.1f} min)")
        sys.exit(1)
    print(f"[selftest] ALL PASS  ({mins:.1f} min)")


# ===========================================================================
# CLI
# ===========================================================================
def _parse_taus(s, primary):
    taus = [float(x) for x in str(s).split(",") if x.strip()]
    if not taus:
        _die("--taus parsed to an empty list")
    if any(t <= 0 for t in taus):
        _die("--taus must be positive")
    p = float(primary)
    if p not in taus:
        log(f"NOTE: primary --tau {p} was not in --taus; prepending it")
        taus = [p] + taus
    # primary first (the per-image bitmasks + the ranked view use taus[0]), and
    # DE-DUPLICATED: a repeated tau doubles the null stage's cost and emits
    # duplicate rows in the places and combination parquets.
    return [p] + sorted({t for t in taus if t != p})


def main():
    argv = sys.argv[1:]
    if "--selftest" in argv:
        run_selftest()
        return
    if argv and argv[0] == "--certify":
        argv[0] = "certify"
    ap = argparse.ArgumentParser(
        description="s25: multi-extremity — places at the extreme of the most "
                    "axes (certification-gated)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--tag", default=None,
                        help="reduction tag for the output names (default: active)")
    common.add_argument("--force", action="store_true")

    sc = sub.add_parser("score", parents=[common],
                        help="robust z, extremity counts (image + place), "
                             "a-priori combination grid + observed counts")
    nu = sub.add_parser("null", parents=[common],
                        help="shuffle nulls (independent + copula)")
    cb = sub.add_parser("combinations", parents=[common],
                        help="family-wise-corrected combination table")
    rp_ = sub.add_parser("report", parents=[common],
                         help="ranked places + samples + report")
    run_p = sub.add_parser("run", parents=[common],
                           help="score -> null -> combinations -> report")
    for p in (sc, run_p):
        p.add_argument("--scores", default="raw",
                       help="raw (CANONICAL registered scores) | resid "
                            "(capture-residualized variant) | explicit path")
        p.add_argument("--unit", default=DEFAULT_UNIT,
                       help="place unit: h3_r4..h3_r7 or grid:<metres>")
        p.add_argument("--unit-source", default="auto",
                       choices=("auto", "ws1_units", "derive"))
        p.add_argument("--taus", default=",".join(str(t) for t in DEFAULT_TAUS),
                       help="registered sensitivity sweep (comma-separated)")
        p.add_argument("--tau", type=float, default=DEFAULT_TAU,
                       help="primary tau (reported first; never alone)")
        p.add_argument("--min-frames", type=int, default=DEFAULT_MIN_FRAMES)
        p.add_argument("--place-stat",
                       choices=("median", "mean", "median_by_coord"),
                       default="median",
                       help="median (frame-weighted) | mean | median_by_coord "
                            "(LOCATION-weighted: median over distinct LV95 "
                            "coordinates first, so one drive-through burst "
                            "cannot set a place's character)")
        p.add_argument("--combo-order", type=int, default=DEFAULT_COMBO_ORDER,
                       choices=(2, 3))
        p.add_argument("--min-combo-count", type=int,
                       default=DEFAULT_MIN_COMBO_COUNT,
                       help="DISPLAY filter on the emitted combination table "
                            "only — the tested family is always the full "
                            "a-priori grid")
        p.add_argument("--max-combos", type=int, default=DEFAULT_MAX_COMBOS,
                       help="refusal guard on the A-PRIORI family size "
                            "C(A,order)*2**order (never a silent truncation)")
        p.add_argument("--no-image-parquet", action="store_true",
                       help="skip the per-image artifact (also disables the "
                            "downstream sample list)")
    for p in (sc, nu, run_p):
        p.add_argument("--null-strata", type=int, default=DEFAULT_N_STRATA)
    for p in (nu, run_p):
        p.add_argument("--n-null", type=int, default=DEFAULT_N_NULL)
        p.add_argument("--seed", type=int, default=config.RANDOM_STATE)
    for p in (cb, rp_, run_p):
        p.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    for p in (rp_, run_p):
        p.add_argument("--n-sample-places", type=int,
                       default=DEFAULT_N_SAMPLE_PLACES)
        p.add_argument("--n-sample-frames", type=int,
                       default=DEFAULT_N_SAMPLE_FRAMES)

    cert = sub.add_parser("certify", help="known-answer battery (THE gate)")
    cert.add_argument("--scale", choices=("full", "tiny"), default="full")
    cert.add_argument("--seed", type=int, default=None)
    cert.add_argument("--force", action="store_true")
    cert.add_argument("--out", default=None)
    sub.add_parser("status", help="certification + artifact status")
    sub.add_parser("selftest", help="CPU-only tiny battery + e2e plumbing")

    a = ap.parse_args(argv)
    if a.cmd == "selftest":
        run_selftest()
        return
    if a.cmd == "certify":
        rep = run_certify(out_dir=a.out, scale=a.scale, seed=a.seed,
                          force=a.force)
        sys.exit(0 if rep.get("certified") else 1)
    tag = getattr(a, "tag", None) or config.active_reduction_tag()
    if a.cmd == "status":
        ok, msg, _ = certification_status()
        log(f"certification: {'CERTIFIED' if ok else 'NOT CERTIFIED'} — {msg}")
        for p in (score_path(tag), null_path(tag), places_path(tag),
                  combos_path(tag), samples_path(tag), report_path(tag)):
            log(f"  {'present' if os.path.exists(p) else 'absent '}: {p}")
        return
    # --force CASCADES in `run` (a forced upstream rebuild would otherwise make
    # every downstream stage die on a params mismatch mid-run).
    if a.cmd in ("score", "run"):
        taus = _parse_taus(a.taus, a.tau)
        stage_score(tag, a.scores, a.unit, a.unit_source, taus, a.min_frames,
                    a.place_stat, a.null_strata, a.combo_order,
                    a.min_combo_count, a.max_combos,
                    emit_images=not a.no_image_parquet, force=a.force)
    if a.cmd in ("null", "run"):
        stage_null(tag, a.n_null, a.seed, force=a.force)
    if a.cmd in ("combinations", "run"):
        stage_combinations(tag, a.alpha, force=a.force)
    if a.cmd in ("report", "run"):
        stage_report(tag, a.alpha, a.n_sample_places, a.n_sample_frames,
                     force=a.force)


if __name__ == "__main__":
    main()
