"""
Step 21 (local spectrum): LOCAL DIMENSIONALITY AS A CONTINUOUS FIELD  (standalone)
==================================================================================
Registered by the user 2026-08-04 as a PRIMARY v2 Q2/Q3 instrument — v2/ANALYSIS_REFRAME.md
§5b (ii). It supersedes the *scalar-only* per-unit ID reporting of s19: s19 keeps
rank80/rank90/participation-ratio SCALARS per spatial unit; s21 keeps the WHOLE
eigenvalue decay PROFILE as a VECTOR, so places compare by profile SHAPE and the
territory can be regionalised WITHOUT ever drawing a partition or a boundary.

NUMBER COLLISION: `s21_equivalence_mde.py` also carries the "s21" prefix (the
statistics-extension family). Different instrument, different outputs; the module
name `s26_local_spectrum` is the registered one in ANALYSIS_REFRAME §5b.

WHAT IS MEASURED
----------------
Per spatial unit (h3 r6 AND r7), in the s18 global frame (the licensed "ruler",
G common mode removed first, exactly the s19 §3.2 decomposition):

  * `profile`  — the local covariance eigen-decay kept as a VECTOR: the
    normalised cumulative-variance curve at a registered rank grid PLUS the raw
    normalised eigenvalues to a fixed length. This is the primary object.
  * `shape summary` — the SAME curve reduced to three principled numbers (the
    user decided 2026-08-04: fit BOTH and compare):
       alpha     decay exponent of the log-log spectrum (OLS slope over a
                 registered rank window, log-rank CENTRED so alpha is the mean
                 exponent over the window, not the tangent at rank 1). A local
                 covariance spectrum on a manifold sample is, to first order, a
                 power law lambda_i ~ i^-alpha; alpha is the single number for
                 "how fast local structure decays" and is the standard
                 representation-spectrum statistic.
       curv      quadratic coefficient of the same log-log fit — the DEVIATION
                 from a pure power law. A finite-dimensional core + noise tail
                 shows as a knee (curv != 0); a scale-free spectrum has curv ~ 0.
                 Rate alone cannot distinguish those two, so the second order is
                 not optional.
       log_erank Shannon entropy of the normalised spectrum; erank = exp(H) is
                 the Roy-Vetterli effective rank — a threshold-free "how many
                 directions are actually used" that, unlike rank90, needs no
                 arbitrary variance cutoff (rank90/rank80/pr_id are still
                 emitted, for s19 continuity, as scalars beside the profile).
    Three numbers: RATE, SHAPE, MAGNITUDE. Both representations are carried side
    by side through similarity + concordance and compared in the report.

MATCHED-n, MATCHED-p, MATCHED-CAPTURE, ONE LEVEL: THE COMPARISON CONTRACTS
--------------------------------------------------------------------------
A sample eigenspectrum is n-dependent (Marchenko-Pastur bias inflates the spread
at small n/p), so a profile is only comparable to another profile computed at the
SAME n and the SAME rank-p ruler. This step therefore draws EXACTLY `n_match`
rows per unit (a rung of the pre-registered `rarefaction_ladder` — the s19/s19x
discipline; a non-rung value is REFUSED), uses the same frame prefix for every
unit, and hard-fails on any block whose n or p deviates. Units below the floor are
EXCLUDED (counted + reported), never compared at their own n. Because n and p are
identical across units, the MP bias is identical too — that is precisely what
makes the between-unit contrast readable.

Two further contracts, both added 2026-08-04 after an adversarial review measured
the violations directly:

  * MATCHED CAPTURE STRUCTURE. n and p alone are NOT enough: with a uniform row
    draw the measured spectrum tracks HOW MANY DISTINCT CAPTURES fill the cell,
    not the landscape (measured erank 1.01 / 3.04 / 5.96 / 6.92 / 7.17 for
    2 / 5 / 20 / 100 / 250 captures at IDENTICAL planted d and identical
    n_match — a ~7x swing from capture structure alone; the corpus' own
    `is_duplicate_coord` is uselessly all-True and guards nothing). The draw is
    therefore CAPTURE-STRATIFIED: captures are enumerated per unit (an explicit
    sequence/capture column when the manifest has one, else pano_id refined by a
    registered coordinate cell), rows are taken ROUND-ROBIN over captures, at
    most `rows_per_capture` (registered default 1 = one row per capture), and a
    unit that cannot fill n_match under that cap is EXCLUDED and counted. Every
    profile therefore rests on exactly n_match rows from at least n_match
    distinct captures. `n_distinct_captures` is emitted per unit and the
    erank-vs-capture-count rank correlation is a MANDATORY report diagnostic.
    The battery plants the confound (`capture_burst` arm) and gates that the
    registered sampler removes it while the uniform draw does not.

  * ONE LEVEL PER METRIC SPACE. h3_r6 and h3_r7 units are NOT comparable objects:
    at matched n they rest on different supports, so pooling them into one metric
    space makes "which resolution am I" the dominant axis (measured on a nested
    lattice: PERMANOVA of LEVEL on the pooled profile metric R^2=0.889, F=1592;
    |rho(render coord 1, level)|=0.69; 32.8% of a unit's geographic neighbours
    sat at the other resolution; frac_coherent collapsed 0.450 -> 0.000). Every
    metric space, kNN, geographic-neighbour set, null, statistic and report
    section is therefore scoped to a SINGLE level; multi-level runs loop, they
    never pool. Levels must also be registered in `config/ws1_preregistration.yaml`
    (`levels:`); an unregistered level (h3_r7 is exploratory per CLAUDE.md) needs
    `--exploratory-levels`, which permanently REFUSES the verdict for that run.

SIMILARITY (regionalisation without partitioning)
-------------------------------------------------
Profile vectors are column-standardised across units (removing the shared monotone
trend, so what is compared is the SHAPE DEVIATION) and truncated to the leading
directions carrying a registered share of the between-unit variance; the metric is
squared Euclidean there, and the rendering/query similarity is a Gaussian kernel on
it (bounded, self = 1). Two exposures:
  (a) a low-dim embedding of PROFILE SPACE (SVD, top-3 coordinates + quantile
      stretch) for CONTINUOUS rendering — the atlas Plate-I idiom; no cluster, no
      boundary, ever;
  (b) a similarity-to-query surface: `query --unit <id>` writes every other
      unit's similarity to that one (the interactive "pick a place -> map of
      where else is like here" inversion).
No U x U matrix is materialised: kNN is chunked, and the only dense block is the
capped PERMANOVA sample (registered cap, never the corpus).

CONCORDANCE — "novel region" made OPERATIONAL
---------------------------------------------
The profile-similarity structure is compared against inherited schemes (STL,
Urban Portrait when its layer exists, canton, elevation band):
  * VALIDITY  — does known geography come back? PERMANOVA R^2/pseudo-F of each
    scheme on profile distances, plus the mean profile-kNN same-scheme agreement,
    both against a SPATIALLY-AWARE null.
  * FINDING   — where do they systematically diverge? Per unit:
      coherence   negative mean squared profile distance to its geographic
                  neighbours (a local Moran-type statistic). Null: keep the
                  unit's OWN profile and resample its partners from the
                  territory — "are the places around me closer in profile space
                  than arbitrary places are to ME?";
      explained   max over schemes of the CLASS CONTRAST — mean squared profile
                  distance to other-class units minus that to same-class units,
                  over EVERY unit (a k-neighbour agreement count saturates at
                  1.0 for coarse schemes and has no power there). Max-statistic
                  null, so the multi-scheme comparison is paid for;
      novelty     coherent AND explained by NO scheme:
                  `novel_flag = q_coherent <= alpha AND n_explaining_schemes == 0
                   AND the unit carries at least one scheme label`;
                  `novelty_score = z_coherence * (1 - min(explained_z/3, 1))`.
                  EXPLANATION IS HIERARCHICAL, and that is what makes the
                  headline invariant to how many schemes happen to exist:
                    ADMISSION   a scheme is admitted only if BOTH its global
                                mean contrast AND its PERMANOVA pseudo-F beat
                                the toroidal null at max(alpha/S, 1/(B+1))
                                (Bonferroni over the S schemes tested);
                    EXPLANATION an admitted scheme explains a unit iff its
                                per-unit z >= Z_UNEXPLAINED.
                  Measured: 0 of 20 PURE-NOISE schemes admitted, frac_novel
                  0.135 -> 0.135; the previous fixed floor on the max-over-
                  schemes moved it 0.160/0.150/0.145/0.100 for +0/1/3/7 noise
                  schemes, standardising that max by its own max-null
                  over-corrected to 0.125 -> 0.215, and admitting a scheme
                  per-unit on its BH q let noise schemes "explain" 120 of 200
                  units. The per-unit q of every scheme is still EXPORTED
                  (contrast_q_*) — it just cannot retract a novel flag.
                  A unit that NO scheme labels is NOT a finding: it is counted in
                  `n_units_unlabelled`, `novel_flag` is False and
                  `novelty_score` is NaN (before the fix 83% of such units were
                  auto-flagged NOVEL at maximum score — "we have no scheme data
                  here" is not "the field organises differently here").
    Two deliberate choices, both forced by the battery:
      - requiring COHERENCE is load-bearing: "no alignment" happens both when a
        scheme is orthogonal to the field AND when there is no field at all, and
        only the first is a finding (the constant-dimension battery field is the
        control that keeps this honest);
      - "unexplained" is an EFFECT-SIZE statement, not a failure to reject. A
        non-rejection is not error-controlled and its rate tracks the test's
        power, which labelled 35-38% of a correctly-explained planted field
        "novel". The claim is therefore "no inherited scheme reaches even a
        1-sigma alignment here", and the battery measures that false-novel rate
        directly (0.11 cum / 0.15 shape at full scale, p=120).
  NULL: a toroidal shift of the LABEL field over the unit lattice (rigid
  translation -> the scheme's own spatial autocorrelation and marginal survive,
  its alignment with the profile field does not), realised as a BIJECTION by
  row-order rank matching. Nearest-source snapping is not one — it re-used 171
  of 200 sources on a regular lattice, duplicating and clumping labels, which
  biased the null (mean class contrast -0.017 +- 0.013 where the truth is 0) and
  admitted 10% of pure-noise schemes; with the bijection the label marginal is
  preserved EXACTLY (TV = 0) and an i.i.d. scheme reads p ~ 0.74. The wrap is
  still into the bounding box, so the per-draw displacement is reported
  (`torus_null_diagnostics`) and the battery gates that it separates a
  non-convex support from a convex one. An i.i.d. label shuffle is
  reported alongside, explicitly labelled ANTICONSERVATIVE, never used for a
  verdict. All per-unit p-values are BH-FDR corrected (rigor.benjamini_hochberg)
  and floored at the 1/(10B) resolution of B draws (a GPD-extrapolated p of
  exactly 0 is not a measurement, and BH rejects every zero).

CERTIFICATION IS THE GATE (synthetic_validation.py / s07g / s07o doctrine)
--------------------------------------------------------------------------
`certify` plants synthetic territories with KNOWN local-dimensionality structure —
low-d regions, high-d regions, a smooth RAMP everywhere between them, and a NULL
field of constant dimension — and scores the SAME estimator + similarity +
concordance code the real data runs through. Gates: the shape summary must recover
a pure power law (known-answer), the planted ordering must be recovered (both
representations), the true region scheme must be recovered while an orthogonal
scheme must not, the false-novel rate with the true scheme present must stay low,
the "novel region" flag must FIRE when only the orthogonal scheme is offered
(teeth), and the constant field must produce NO spurious regions. Until
the battery passes, every real-data VERDICT is refused: distributions, the profile
parquet, the embedding and the novelty table are still exported (report-only), but
`verdict` is null and an UNCERTIFIED banner heads the report. Certification pins an
estimator fingerprint (its change stales real-data caches) and a battery
fingerprint incl. tolerances (its change stales certification). Real (non-synthetic)
variants get a verdict only from a FULL-scale certification.

CERTIFICATION COVERS A REGIME, NOT A NAME. The battery scores one operating point
(n_match, p, rows_per_capture, representations). A run at any other point is NOT
certified by it: `_verdict_allowed` compares the run's meta against the
certification params and refuses the verdict on any mismatch (including a
representation the battery never scored — `logeig` is CLI-selectable and is NOT
in the gated set). Certify at YOUR regime:
    certify --scale full --n-match <rung> --p <r_prof - c_G>
Neither is the report an ordering of representations: the verdict quotes BOTH
representations' novelty shares and their agreement. Selecting the "best"
representation by a coherence statistic and then quoting the winner's novelty
share as the headline inflates the finding, and is refused.

NOT in run_pipeline.STEPS; run explicitly (per variant), CPU-only:
    REDUCTION_TAG=native4096 conda run -n baukultur_vpr python s26_local_spectrum.py certify
    REDUCTION_TAG=native4096 conda run -n baukultur_vpr python s26_local_spectrum.py run
Stages (checkpoint-driven, each skips existing outputs; --force rebuilds):
    certify | profiles | similarity | concordance | report | run | query | status
Outputs (variant/tag-scoped, config conventions):
    local_spectrum_sample_{tag}.npz          matched-n row draw (+ unit index,
                                             n_all, n_distinct_captures)
    local_spectrum_profiles_{tag}.parquet    per-unit profile vector + shape summary
    local_spectrum_embedding_{tag}.parquet   profile-space coords (continuous
                                             render), computed WITHIN each level
    local_spectrum_knn_{tag}.npz             profile kNN + metric space per
                                             representation AND per level
                                             (`Ms_{repr}__{level}` etc.; kNN
                                             indices are global row positions)
    local_spectrum_schemes_{tag}.parquet     per-unit external-scheme labels
    local_spectrum_novelty_{tag}.parquet     per-unit coherence/explained/novelty
    local_spectrum_concordance_{tag}.json    scheme-level concordance + nulls
    local_spectrum_report_{tag}.{json,md}    summary + (certified-only) verdict
    local_spectrum_query_{tag}_{unit}.parquet  similarity-to-query surface
Certification artifacts: $LOCAL_SPECTRUM_CERT_DIR
    (default outputs_synthetic/local_spectrum_battery/)
    local_spectrum_certification.{json,md} + LOCAL_SPECTRUM_BATTERY_CERTIFIED.marker
    (the marker is informational; the GATE reads the json + fingerprints).
Selftest (CPU-only, tiny synthetic, no real artifacts, no network):
    python s26_local_spectrum.py --selftest
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import config      # noqa: E402
import rigor       # noqa: E402
import interp_common  # noqa: E402
from s18_global_frame import frame_path      # noqa: E402
from s19_unit_geometry import load_prereg   # noqa: E402  (registered n' ladder)

logger = config.setup_logging("s26_local_spectrum")

# ---------------------------------------------------------------------------
# Registered instrument constants (echoed into every report; amend HERE).
# The n' ladder / unit_sample_cap discipline is inherited from
# config/ws1_preregistration.yaml (read at run time, never copied).
# ---------------------------------------------------------------------------
LEVELS_DEFAULT = ("h3_r6",)   # REGISTERED level (config/ws1_preregistration.yaml
                              # `levels:`). h3_r7 is EXPLORATORY (CLAUDE.md: "NOT
                              # a registered WS1 output") and needs
                              # --exploratory-levels, which refuses the verdict.
                              # Multi-level runs are LOOPED, never pooled — one
                              # metric space / kNN / null / report per level.
N_MATCH_DEFAULT = 1000        # MUST be a rarefaction_ladder rung (s19x rule);
                              # 1000 is the rung s19x uses for r7, so r6 and r7
                              # profiles are directly comparable. NOTE this is
                              # BELOW the prereg's calibrated `n_floor_min`
                              # (4000): that floor calibrates s19's leading-m
                              # SUBSPACE ANGLE accuracy, a different estimator;
                              # here the contract is matched-n comparability and
                              # the rung is registered for exactly that. The
                              # comparison is reported in every report
                              # (`prereg_n_floor_min`) so the gap is never
                              # silent.
ROWS_PER_CAPTURE = 1          # registered cap on how many rows ONE capture may
                              # contribute to a unit's block (1 = capture-level
                              # dedup). See the capture contract in the header.
CAPTURE_CELL_M = 10.0         # coordinate cell (m) refining the capture key when
                              # the manifest carries no sequence/capture column
CAPTURE_KEY_COLUMNS = ("sequence_id", "mapillary_sequence_id", "sequence",
                       "capture_id", "pano_id")   # first present wins
PROFILE_RANK_CAP = 128        # frame prefix r_prof (<= s18 r). n_match/p ~ 7.8
                              # at the defaults: enough for a stable spectrum,
                              # small enough that the whole draw fits in RAM.
N_EIG = 64                    # fixed length of the raw normalised-eigenvalue vector
CUM_RANKS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96, 112, 128)
FIT_LO, FIT_HI = 1, 48        # log-log shape-summary fit window (ranks, inclusive)
EIG_FLOOR = 1e-12             # log-domain floor for the logeig representation
EIG_FIT_REL_FLOOR = 1e-12     # eigenvalues below this share of the LEADING one
                              # are numerically zero and are excluded from the
                              # log-log fit (a rank-deficient block otherwise
                              # yields a finite but meaningless alpha instead of
                              # being dropped as degenerate)

REPRESENTATIONS = ("cum", "shape")   # both carried; "logeig" available via CLI
REPR_ALL = ("cum", "logeig", "shape")

K_PROFILE = 25                # profile-space neighbours per unit
K_GEO = 8                     # geographic neighbours for the coherence statistic
MIN_LABELED_NEIGHBORS = 5
PROFILE_VAR_KEEP = 0.90       # between-unit variance share retained as the
                              # metric space (see standardize_profiles)
EXPLAINED_Z_SAT = 3.0         # z at which a scheme counts as FULLY explaining a
                              # unit (novelty_score saturation; registered)
Z_UNEXPLAINED = 1.0           # EFFECT-SIZE floor, applied to the MAX-NULL-
                              # CALIBRATED explained z (see analyze_concordance):
                              # "no inherited scheme
                              # organises this place": the best scheme must not
                              # reach even a 1-sigma alignment. Novelty must NOT
                              # be a failure-to-reject — that is not error
                              # controlled and its rate tracks the test's power,
                              # which put 35-38% of a correctly-explained
                              # planted field in the "novel" bucket
                              # (battery-discovered 2026-08-04). An effect-size
                              # statement is defensible and directly measurable.
N_PERM_DEFAULT = 199          # torus shifts / profile permutations
TORUS_MIN_FRAC, TORUS_MAX_FRAC = 0.10, 0.90   # shift magnitude band (no near-identity)
PERMANOVA_UNIT_CAP = 1200     # capped dense d2 sample (never the corpus)
ALPHA_Q = 0.05                # FDR level for novelty / explanation
ELEV_BAND_EDGES = (500.0, 800.0, 1200.0, 1800.0)   # m a.s.l.; 5 bands
EMBED_DIMS = 3                # continuous-render coordinates

SCHEMES_DEFAULT = ("stl", "urban_portrait", "canton", "elev_band")

# --- certification (the gate) ----------------------------------------------
CERT_DIR_DEFAULT = os.path.join(BASE, "outputs_synthetic", "local_spectrum_battery")
CERT_REPORT_NAME = "local_spectrum_certification.json"
CERT_MARKER_NAME = "LOCAL_SPECTRUM_BATTERY_CERTIFIED.marker"

# Registered battery operating points. grid_x * grid_y units; each unit draws
# n_match points whose spectrum has a soft power-law cutoff at the planted local
# dimension d (so d varies CONTINUOUSLY across the ramp, as a real field would).
# `p` and `n_match` and `rows_per_capture` are the CERTIFIED REGIME: a real run
# at any other operating point is NOT covered and its verdict is refused
# (_verdict_allowed). Certify at your regime with
# `certify --scale full --n-match <rung> --p <r_prof - c_G>`; the default p=120
# is the default operating point (PROFILE_RANK_CAP 128 - prereg c_G 8).
CERT_PARAMS_FULL = dict(scale="full", grid=(40, 20), n_match=1000, p=120,
                        d_lo=6.0, d_hi=24.0, d_const=12.0, beta=1.0, width=1.5,
                        noise_sigma=0.02, n_perm=199, seed=0,
                        rows_per_capture=ROWS_PER_CAPTURE)
CERT_PARAMS_TINY = dict(scale="tiny", grid=(20, 10), n_match=250, p=32,
                        d_lo=4.0, d_hi=16.0, d_const=8.0, beta=1.0, width=1.5,
                        noise_sigma=0.02, n_perm=99, seed=0,
                        rows_per_capture=ROWS_PER_CAPTURE)
# TINY IS A SMOKE QUALIFICATION AND IS NOT EXPECTED TO CERTIFY. Per-unit
# coherence power depends on how dense the unit lattice is relative to the
# field's spatial scale: a 20x10 grid puts each unit's 8 geographic neighbours
# ~2x further out (in field units) than the 40x20 full grid, and the 20-column
# raw curve — noisier per unit than the 3-number summary — falls under the
# coherence gate there (measured 0.52-0.62 vs 0.83 at full scale). That is a
# SCALE statement about the battery, not a tolerance to relax: real variants
# require `certify --scale full` before any verdict (_verdict_allowed).

# Gate tolerances (registered; part of the certification fingerprint).
CERT_TOL = dict(
    order_spearman_erank_min=0.90,    # rank corr(measured erank, planted d)
    order_spearman_alpha_abs_min=0.70,  # alpha must be INFORMATIVE about the
                                      # planted d; its SIGN is measured, not
                                      # assumed (it flips with where the noise
                                      # floor falls inside the fit window —
                                      # battery-discovered 2026-08-04, reported
                                      # as INFO, never gated)
    powerlaw_alpha_max_abs_err=0.25,  # pure power law: |alpha_hat - alpha| bound
    powerlaw_max_abs_curv=0.20,       # ... and no spurious knee
    region_median_margin=0.05,        # median erank LOW < RAMP < HIGH, rel. margin
    planted_coherent_frac_min=0.80,   # the planted field IS spatially organised.
                                      # MEASURED 2026-08-04: the 3-number shape
                                      # summary reads 0.97 at both p=64 and
                                      # p=120, but the 20-column raw cumulative
                                      # curve reads 0.83 at p=64 and only 0.60
                                      # at p=120 — its noise-only columns grow
                                      # with the residual rank. At the DEFAULT
                                      # operating regime (p=120) this row
                                      # therefore FAILS and the instrument
                                      # refuses verdicts. That is a statement
                                      # about the `cum` representation at that
                                      # rank, not a tolerance to relax: certify
                                      # at a regime where both representations
                                      # clear it, or report without a verdict.
    planted_truth_r2_min=0.15,        # PERMANOVA R^2 of the true region scheme
    planted_truth_p_max=0.05,
    planted_wrong_r2_ratio_max=0.50,  # orthogonal scheme R^2 vs the true one
    planted_explained_frac_min=0.60,  # truth present -> most units explained
    planted_novel_frac_max=0.30,      # ... so few read novel
    teeth_novel_frac_min=0.45,        # ONLY the orthogonal scheme -> novelty FIRES
    const_coherent_frac_max=0.10,     # constant field: no spatial organisation
    const_novel_frac_max=0.05,        # ... hence NO spurious regions
    const_r2_chance_mult_max=4.0,     # R^2 <= this x the (a-1)/(n-1) chance level
    const_order_spearman_abs_max=0.30,
    # --- capture-structure arm (2026-08-04 review: the measured local dimension
    # tracked how many distinct captures fill a cell, ~7x at fixed n and d) -----
    burst_uniform_rho_min=0.50,       # TEETH: the pre-fix uniform draw MUST read
                                      # the planted capture-count gradient over
                                      # the realistic range ...
    burst_uniform_rel_gap_min=0.30,   # ... and by a LARGE relative erank margin
                                      # (the review measured 1.01 vs 7.17)
    burst_stratified_rel_gap_max=0.10,  # after the capture floor + stratified
                                      # draw, the residual gap must be small
                                      # (a rank correlation on ~18 surviving
                                      # cells has sd ~0.24 under the null and
                                      # cannot carry a gate — the MAGNITUDE can)
    burst_min_excluded=1,             # the capture floor must actually bite
    # --- cross-level pooling arm (pooling r6+r7 made "which resolution am I"
    # the dominant axis: R^2=0.889) --------------------------------------------
    pooled_level_r2_min=0.20,         # TEETH: pooling IS detectable
    scoped_level_leak_max=0.0,        # scoped analysis: zero cross-level
                                      # geographic neighbours, exactly
    scoped_frac_coherent_tol=1e-9,    # scoped == standalone, bit for bit
    # --- novelty calibration arms ---------------------------------------------
    novel_frac_scheme_count_spread_max=0.05,  # frac_novel must not move when
                                      # PURE-NOISE schemes are added
    unlabelled_novel_frac_max=0.0,    # a unit no scheme labels is NEVER novel
    # --- chance-corrected scheme ranking --------------------------------------
    rank_chance_ratio_tol=4.0,        # constant field: R2/chance of a 40-class
                                      # noise scheme vs the true scheme
)


# ===========================================================================
# Core estimator (FINGERPRINTED — touching these invalidates certification)
# ===========================================================================
def project_block(X, mean, comps, c_G):
    """Raw embeddings -> RESIDUAL global-frame coordinates.

    comps is the s18 frame prefix (r_prof, d); the first c_G rows are the global
    common mode G (dashcam grammar shared by every unit) and are dropped FIRST —
    keeping G would put the same leading eigenvalue in every profile and crush
    the between-unit contrast the instrument exists to measure (s19 §3.2)."""
    Z = (np.asarray(X, dtype=np.float32) - mean) @ comps.T
    return Z[:, c_G:]


def ranks_for_dim(p, cum_ranks=CUM_RANKS):
    """Registered rank grid clipped to the available dimension. Ranks at or
    above p saturate at 1.0 (a constant column carries no shape information)."""
    return tuple(int(r) for r in cum_ranks if r < p)


def spectrum_profile(Z, n_eig=N_EIG, cum_ranks=None, fit_lo=FIT_LO,
                     fit_hi=FIT_HI):
    """The whole local eigen-decay of one unit, as a vector + a 3-number shape.

    Z: (n, p) matched-n block in the residual frame. Eigenvalues come from the
    SVD of the CENTRED block (never from an explicitly formed and re-decomposed
    covariance — at n ~ p that squares the condition number)."""
    Z = np.asarray(Z, dtype=np.float64)
    if Z.ndim != 2 or Z.shape[0] < 4 or Z.shape[1] < 4:
        raise ValueError(f"spectrum_profile: degenerate block {Z.shape}")
    n, p = Z.shape
    cum_ranks = ranks_for_dim(p) if cum_ranks is None else tuple(cum_ranks)
    Zc = Z - Z.mean(0, keepdims=True)
    sv = np.linalg.svd(Zc, compute_uv=False)
    lam = np.maximum(sv ** 2 / max(n - 1, 1), 0.0)
    tot = float(lam.sum())
    if not np.isfinite(tot) or tot <= 0:
        raise ValueError("spectrum_profile: non-positive total variance")
    q = lam / tot                                   # normalised eigenvalues
    cum_all = np.cumsum(q)
    L = int(min(n_eig, q.size))
    eig_norm = np.zeros(n_eig, np.float64)
    eig_norm[:L] = q[:L]
    cum = np.array([cum_all[min(r, q.size) - 1] for r in cum_ranks], np.float64)

    # --- shape summary: centred quadratic fit of log q on log rank -----------
    # eigenvalues below a RELATIVE floor are numerically zero (a rank-deficient
    # block leaves ~1e-30 dust, not exact zeros); fitting log of that dust
    # produces a finite but meaningless alpha, and the unit then travels into
    # the metric space carrying a garbage shape summary instead of being
    # dropped as degenerate.
    hi = int(min(fit_hi, q.size))
    idx = np.arange(int(fit_lo), hi + 1)
    pos = q[idx - 1] > max(float(q.max()), 0.0) * EIG_FIT_REL_FLOOR
    if pos.sum() >= 4:
        u = np.log(idx[pos].astype(np.float64))
        u = u - u.mean()                            # centred => alpha is the
        y = np.log(q[idx - 1][pos])                 # MEAN exponent on the window
        A = np.stack([np.ones_like(u), u, u * u], axis=1)
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        alpha, curv = float(-coef[1]), float(coef[2])
    else:
        alpha, curv = np.nan, np.nan
    nz = q[q > 0]
    entropy = float(-(nz * np.log(nz)).sum())       # nats
    erank = float(np.exp(entropy))
    return {
        "eig_norm": eig_norm, "cum": cum, "cum_ranks": cum_ranks,
        "alpha": alpha, "curv": curv, "log_erank": entropy, "erank": erank,
        "pr_id": float(rigor.participation_ratio(lam)),
        "rank80": int(np.searchsorted(cum_all, 0.80) + 1),
        "rank90": int(np.searchsorted(cum_all, 0.90) + 1),
        "rank95": int(np.searchsorted(cum_all, 0.95) + 1),
        "var_total": tot, "n": int(n), "p": int(p), "n_eig_used": int(L),
    }


def profiles_from_blocks(blocks, n_match, n_eig=N_EIG, fit_lo=FIT_LO,
                         fit_hi=FIT_HI):
    """ITERABLE of (level, unit, Z, extra_dict) -> per-unit profile DataFrame.

    MATCHED-n CONTRACT: every block must carry exactly n_match rows and the same
    p. A deviation is a ValueError, never a silent per-unit n — profiles at
    different n are not comparable and the whole instrument is a comparison.

    STREAMING: `blocks` is consumed lazily and each Z is reduced to its profile
    row before the next one is pulled, so the caller may hand over a GENERATOR
    and never hold more than one unit's block in RAM (a materialised list is
    U x n_match x p float32 = 2.4 GB at U=5,000 and 48 GB at U=100,000 —
    measured 2026-08-04). The selftest proves the streaming property by feeding
    a generator that REUSES one buffer.

    NON-FINITE SHAPE SUMMARY = DROP, NOT RETAIN. A unit whose log-log fit is
    degenerate (fewer than 4 positive eigenvalues in the window -> alpha/curv
    NaN) is EXCLUDED and counted, never carried forward: `standardize_profiles`
    hard-raises on a non-finite entry, so "retained, flagged by NaN" only moved
    the failure into the next stage with a message naming neither the unit nor
    the cause (verified 2026-08-04: one NaN alpha among 200 units killed the
    similarity stage). The dropped keys are in `df.attrs['dropped']`, and
    `df.attrs['kept_positions']` maps rows back to the caller's block order."""
    rows, ps = [], set()
    ranks = None
    kept, dropped = [], []
    for bi, (level, unit, Z, extra) in enumerate(blocks):
        Z = np.asarray(Z)
        if Z.shape[0] != int(n_match):
            raise ValueError(
                f"matched-n violation: unit {level}/{unit} has n={Z.shape[0]} "
                f"but the registered rung is n={n_match}. Profiles are only "
                f"comparable at matched n (s19 rarefaction discipline) — fix the "
                f"sampler or exclude the unit; never compare mixed n.")
        ps.add(int(Z.shape[1]))
        if len(ps) > 1:
            raise ValueError(f"matched-p violation: blocks carry dims {sorted(ps)} "
                             f"— every unit must use the same frame prefix.")
        if ranks is None:
            ranks = ranks_for_dim(Z.shape[1])
        pr = spectrum_profile(Z, n_eig=n_eig, cum_ranks=ranks, fit_lo=fit_lo,
                              fit_hi=fit_hi)
        if not all(np.isfinite([pr["alpha"], pr["curv"], pr["log_erank"],
                                pr["erank"]])):
            dropped.append((str(level), str(unit)))
            continue
        row = {"level": level, "unit": str(unit), "n_match": int(pr["n"]),
               "p": int(pr["p"]),
               "alpha": pr["alpha"], "curv": pr["curv"],
               "log_erank": pr["log_erank"], "erank": pr["erank"],
               "pr_id": pr["pr_id"], "rank80": pr["rank80"],
               "rank90": pr["rank90"], "rank95": pr["rank95"],
               "var_total": pr["var_total"]}
        for r, v in zip(ranks, pr["cum"]):
            row[f"cum_r{r}"] = float(v)
        for i in range(pr["n_eig_used"]):
            row[f"eig_{i + 1}"] = float(pr["eig_norm"][i])
        row.update(extra or {})
        rows.append(row)
        kept.append(int(bi))
    if not rows:
        raise ValueError(
            f"profiles_from_blocks: no eligible units "
            f"({len(dropped)} dropped for a degenerate shape summary)")
    df = pd.DataFrame(rows)
    df.attrs["cum_ranks"] = list(ranks)
    df.attrs["kept_positions"] = kept
    df.attrs["dropped"] = dropped
    if not np.isfinite(df[["alpha", "curv", "log_erank", "erank"]]
                       .to_numpy(np.float64)).all():
        raise ValueError("profiles_from_blocks: non-finite shape summary "
                         "survived the drop filter — refusing to emit")
    return df


def capture_stratified_draw(row_idx, capture_codes, n_match, rng,
                            rows_per_capture=ROWS_PER_CAPTURE):
    """Draw EXACTLY n_match rows ROUND-ROBIN over a unit's distinct captures.

    Why this and not `rng.choice(idx, n_match)`: at identical planted local
    dimension, identical n_match and identical p, a uniform draw measures the
    CAPTURE STRUCTURE of the cell — erank 1.01 / 3.04 / 5.96 / 6.92 / 7.17 for
    2 / 5 / 20 / 100 / 250 distinct captures (2026-08-04). A hex covered by two
    drives and one covered by two hundred then differ ~7x with no landscape
    difference at all; that is the project's coverage-vs-landscape confound, and
    `is_duplicate_coord` (all-True on the master parquet) guards nothing.

    Contract: captures are visited in random order and contribute their rows in
    random order, tier by tier — every capture gives its first row before any
    capture gives a second, and no capture may give more than
    `rows_per_capture`. At the registered cap of 1 the block is n_match rows
    from n_match DISTINCT captures, i.e. capture multiplicity is matched across
    units by construction.

    Returns (rows_sorted, n_distinct_captures) or (None, n_distinct_captures)
    when the unit cannot fill the quota under the cap — such a unit is EXCLUDED
    and counted, never compared at a lower capture diversity."""
    row_idx = np.asarray(row_idx, np.int64)
    cap = int(rows_per_capture)
    if cap < 1:
        raise ValueError("rows_per_capture must be >= 1")
    codes = np.asarray(capture_codes)
    if codes.shape[0] != row_idx.shape[0]:
        raise ValueError("capture_stratified_draw: codes/rows length mismatch")
    uniq, inv = np.unique(codes, return_inverse=True)
    n_cap = int(uniq.size)
    if min(cap * n_cap, row_idx.size) < int(n_match):
        return None, n_cap
    order = rng.permutation(row_idx.size)          # random row order
    inv_o = inv[order]
    srt = np.argsort(inv_o, kind="stable")         # group rows by capture,
    inv_s = inv_o[srt]                             # keeping the random order
    start = np.searchsorted(inv_s, np.arange(n_cap), side="left")
    rank = np.arange(inv_s.size) - start[inv_s]    # rank within its capture
    keep = rank < cap
    if int(keep.sum()) < int(n_match):
        return None, n_cap
    sel_pos, r = srt[keep], rank[keep]
    tie = rng.random(r.size)                       # random capture order per tier
    take = np.lexsort((tie, r))[: int(n_match)]
    rows = row_idx[order[sel_pos[take]]]
    return np.sort(rows), n_cap


def capture_codes_from_frame(df, cell_m=CAPTURE_CELL_M,
                             columns=CAPTURE_KEY_COLUMNS):
    """Per-row capture identity for a manifest-like frame.

    Preference order: an explicit sequence/capture column when the manifest has
    one, else `pano_id` (the multi-crop frames of one panorama ARE one capture),
    always REFINED by a `cell_m` coordinate cell so that a missing/blank key
    degrades to the corpus' own dedup idiom (distinct capture positions) instead
    of collapsing a whole unit into one capture. Returns (codes, key_name)."""
    e = np.asarray(df["lv95_easting"], np.float64)
    n = np.asarray(df["lv95_northing"], np.float64)
    cell = (np.floor(e / float(cell_m)).astype(np.int64) * np.int64(1 << 32)
            + np.floor(n / float(cell_m)).astype(np.int64))
    ccode = pd.factorize(cell)[0].astype(np.int64)
    key = next((c for c in columns if c in df.columns), None)
    if key is None:
        return ccode, f"lv95_cell{cell_m:g}m"
    # fillna BEFORE astype(str): astype(str) preserves float NaN as the object
    # nan and every distinct nan would then read as its own capture.
    kv = df[key].fillna("").astype(str).to_numpy()
    kv = np.where(np.isin(kv, ("", "nan", "None", "<NA>")), "", kv)
    kcode = pd.factorize(kv)[0].astype(np.int64)
    # pair (key, cell) numerically — a 7.2M-row string concat would cost ~1 GB
    combo = kcode * np.int64(int(ccode.max()) + 1) + ccode
    return (pd.factorize(combo)[0].astype(np.int64),
            f"{key}+lv95_cell{cell_m:g}m")


def representation_columns(df, kind):
    if kind == "cum":
        cols = [c for c in df.columns if c.startswith("cum_r")]
        cols.sort(key=lambda c: int(c[5:]))
    elif kind == "logeig":
        cols = [c for c in df.columns if c.startswith("eig_")]
        cols.sort(key=lambda c: int(c[4:]))
    elif kind == "shape":
        cols = ["alpha", "curv", "log_erank"]
    else:
        raise ValueError(f"unknown representation {kind!r}")
    missing = [c for c in cols if c not in df.columns]
    if missing or not cols:
        raise ValueError(f"representation {kind!r}: missing columns {missing}")
    return cols


def representation_matrix(df, kind):
    cols = representation_columns(df, kind)
    M = df[cols].to_numpy(np.float64)
    if kind == "logeig":
        M = np.log10(np.maximum(M, EIG_FLOOR))
    return M, cols


def standardize_profiles(M, var_keep=None):
    """Build the METRIC SPACE a representation is compared in.

    1. column z-score — drops the shared monotone trend AND any constant column,
       so what is compared is the SHAPE DEVIATION, not the common curve;
    2. project onto the leading principal directions carrying `var_keep` of the
       BETWEEN-UNIT variance. This is not cosmetic: z-scoring promotes every
       column to unit variance, so a 20-column cumulative curve hands its
       noise-only columns exactly as much weight as its informative ones and the
       raw curve reads far less spatial structure than the 3-number summary on
       an identically-planted field (battery-discovered 2026-08-04). Truncating
       at a registered variance share puts both representations on the same
       footing without hand-picking columns;
    3. rescale so mean ||z||^2 = 1, i.e. mean squared pairwise distance ~2, so
       contrast/coherence magnitudes are comparable across representations.

    NOT row-normalised: cosine on a near-average unit's (near-zero) deviation
    vector is pure noise, which blinds every mid-field place. The metric
    throughout is squared Euclidean in this space.
    Returns (Ms, kept_mask, n_components, explained_variance_ratio)."""
    var_keep = PROFILE_VAR_KEEP if var_keep is None else float(var_keep)
    M = np.asarray(M, np.float64)
    if not np.isfinite(M).all():
        raise ValueError("standardize_profiles: non-finite profile entries")
    mu, sd = M.mean(0), M.std(0)
    keep = sd > 1e-12
    if keep.sum() < 2:
        raise ValueError("standardize_profiles: fewer than 2 informative profile "
                         "columns (all constant) — nothing to compare")
    Zs = (M[:, keep] - mu[keep]) / sd[keep]
    Uu, Sv, _ = np.linalg.svd(Zs - Zs.mean(0, keepdims=True), full_matrices=False)
    var = Sv ** 2
    tot = float(var.sum())
    if tot <= 0:
        raise ValueError("standardize_profiles: zero between-unit variance")
    evr = var / tot
    q = int(np.searchsorted(np.cumsum(evr), var_keep) + 1)
    q = int(np.clip(q, 2, len(Sv)))
    Y = Uu[:, :q] * Sv[:q]
    Y /= np.sqrt(max(float((Y ** 2).sum() / Y.shape[0]), 1e-30))
    return Y, keep, q, evr[:q].tolist()


def pairwise_d2_block(A, B):
    """Squared Euclidean distances between two blocks (clipped at 0)."""
    return np.maximum((A * A).sum(1)[:, None] + (B * B).sum(1)[None, :]
                      - 2.0 * (A @ B.T), 0.0)


def profile_knn(Ms, k, chunk=512):
    """Nearest profile neighbours (self excluded) by squared Euclidean distance,
    chunked — no U x U matrix is ever materialised."""
    U = Ms.shape[0]
    k = int(min(k, U - 1))
    if k < 1:
        raise ValueError("profile_knn: need at least 2 units")
    idx = np.empty((U, k), np.int32)
    d2 = np.empty((U, k), np.float32)
    for s in range(0, U, chunk):
        e = min(s + chunk, U)
        D = pairwise_d2_block(Ms[s:e], Ms)
        D[np.arange(e - s), np.arange(s, e)] = np.inf
        part = np.argpartition(D, k - 1, axis=1)[:, :k]
        vals = np.take_along_axis(D, part, 1)
        order = np.argsort(vals, axis=1)
        idx[s:e] = np.take_along_axis(part, order, 1)
        d2[s:e] = np.take_along_axis(vals, order, 1)
    return idx, d2


def kernel_bandwidth(Ms, rng, n_pairs=200_000):
    """Gaussian-kernel bandwidth h for the rendering/query similarity: the
    root-median sampled pairwise distance (sampled pairs — never all pairs)."""
    U = Ms.shape[0]
    m = int(min(n_pairs, max(U * 4, 1024)))
    a = rng.integers(0, U, m)
    b = rng.integers(0, U, m)
    ok = a != b
    d2 = ((Ms[a[ok]] - Ms[b[ok]]) ** 2).sum(1)
    return float(np.sqrt(max(np.median(d2), 1e-12)))


def kernel_similarity(d2, h):
    """Bounded (0, 1] similarity from squared distance; self-similarity is 1."""
    return np.exp(-np.asarray(d2, np.float64) / (2.0 * max(h, 1e-12) ** 2))


def geo_knn(east, north, k):
    """Geographic neighbours of each unit centroid (self excluded)."""
    from scipy.spatial import cKDTree
    P = np.stack([np.asarray(east, np.float64), np.asarray(north, np.float64)], 1)
    k = int(min(k, len(P) - 1))
    if k < 1:
        raise ValueError("geo_knn: need at least 2 units")
    _, idx = cKDTree(P).query(P, k=k + 1)
    return np.asarray(idx, np.int64)[:, 1:]


def coherence(Ms, gidx):
    """NEGATIVE mean squared profile distance to a unit's geographic neighbours
    — a local Moran-type statistic on the (vector-valued) profile field. Higher
    = the places around here have profiles like this one."""
    return -((Ms[:, None, :] - Ms[gidx]) ** 2).sum(2).mean(1)


def coherence_null_draws(Ms, gidx, n_perm, rng):
    """CONDITIONAL null for coherence: keep each unit's OWN profile fixed and
    resample its k partners uniformly from the territory. It answers exactly the
    intended question — "are the places around me closer in profile space than
    arbitrary places are to ME?" — and, unlike permuting the whole profile
    field, it does not fold the variance of the unit's own profile into its null.
    That unconditional variance swamped the per-unit signal (z ~ 1 on a strongly
    organised planted field, battery-discovered 2026-08-04); conditioning
    removes it and the same field reads coherent."""
    U, k = gidx.shape
    out = np.empty((int(n_perm), U), np.float64)
    self_idx = np.arange(U)[:, None]
    for b in range(int(n_perm)):
        r = rng.integers(0, U, size=(U, k))
        hit = r == self_idx
        if hit.any():
            r[hit] = (r[hit] + 1) % U            # never compare a unit to itself
        out[b] = -((Ms[:, None, :] - Ms[r]) ** 2).sum(2).mean(1)
    return out


def neighbor_agreement(codes, idx, min_valid=MIN_LABELED_NEIGHBORS):
    """DESCRIPTIVE: fraction of a unit's PROFILE neighbours carrying its own
    scheme label ("how many places like mine are of my type"). Reported, but NOT
    the test statistic: it saturates at 1.0 for any coarse scheme, and under a
    spatially-realistic null it saturates there too, so it has no power exactly
    where the schemes are blobby (battery-discovered, 2026-08-04). The test runs
    on `class_contrast` below."""
    codes = np.asarray(codes, np.int64)
    nl = codes[idx]
    valid = nl >= 0
    same = (nl == codes[:, None]) & valid
    nv = valid.sum(1)
    with np.errstate(invalid="ignore"):
        agr = np.where(nv > 0, same.sum(1) / np.maximum(nv, 1), np.nan)
    agr = agr.astype(np.float64)
    agr[(codes < 0) | (nv < min_valid)] = np.nan
    return agr


def class_contrast(Ms, codes, min_class=2):
    """THE per-unit explanation statistic: mean squared profile distance to all
    OTHER-class units MINUS mean squared distance to the units sharing this
    unit's scheme class. Positive = "places of my type have profiles like mine".
    Continuous (no ties), uses EVERY unit instead of a k-neighbour set (the kNN
    agreement saturates at 1.0 for any coarse scheme and has no power there),
    and is chance-centred by construction.

    Computed exactly from per-class SUM and SUM-OF-SQUARES vectors — the mean
    squared distance from u to a class needs only (n_c, sum_c z, sum_c ||z||^2)
    — so the cost is O(U*P*C) per null draw instead of O(U^2). No unit x unit
    matrix is ever formed, and the spatial null can afford hundreds of draws."""
    Ms = np.asarray(Ms, np.float64)
    codes = np.asarray(codes, np.int64)
    U, P = Ms.shape
    out = np.full(U, np.nan)
    lab = codes >= 0
    if lab.sum() < 4:
        return out
    cls = np.unique(codes[lab])
    if cls.size < 2:
        return out
    n_cls = int(cls.max()) + 1
    G = np.zeros((n_cls, P))
    S2 = np.zeros(n_cls)
    cnt = np.zeros(n_cls)
    sq = (Ms * Ms).sum(1)
    for c in cls:
        m = codes == c
        G[c] = Ms[m].sum(0)
        S2[c] = sq[m].sum()
        cnt[c] = m.sum()
    own = codes[lab]
    ML, sqL = Ms[lab], sq[lab]
    # sum over a class of ||z_u - z_v||^2 = n_c||z_u||^2 - 2 z_u.S1_c + S2_c
    sum_same = cnt[own] * sqL - 2.0 * np.einsum("ij,ij->i", ML, G[own]) + S2[own]
    n_same = cnt[own] - 1.0                      # self contributes exactly 0
    tot_n = float(cnt.sum())
    sum_all = tot_n * sqL - 2.0 * (ML @ G.sum(0)) + float(S2.sum())
    n_all = tot_n - 1.0
    sum_diff = sum_all - sum_same
    n_diff = n_all - n_same
    ok = (n_same >= float(min_class) - 1.0) & (n_diff >= 1.0)
    v = np.full(int(lab.sum()), np.nan)
    v[ok] = (sum_diff[ok] / n_diff[ok]) - (sum_same[ok] / n_same[ok])
    out[lab] = v
    return out


def torus_shift_maps(east, north, n_perm, rng,
                     min_frac=TORUS_MIN_FRAC, max_frac=TORUS_MAX_FRAC,
                     return_diag=False):
    """n_perm source-index maps realising a TOROIDAL SHIFT of any unit-level
    field: unit u takes the value of the unit nearest to (x_u - shift) wrapped
    into the bounding box. A rigid translation preserves the field's own spatial
    autocorrelation and marginal and destroys only its ALIGNMENT with the
    profile field — an i.i.d. shuffle would destroy the autocorrelation too and
    flatter every scheme (the s20 cell-mosaic lesson).

    DIAGNOSTIC (registered 2026-08-04): the wrap is into the BOUNDING BOX, and
    Switzerland's outline is not convex, so a share of shifted queries land off
    the data and are KD-tree-snapped onto boundary units — which distorts the
    null's marginal exactly where the territory is concave. `return_diag` emits
    the snap distances (max / p95 / mean) against the median nearest-neighbour
    spacing, so the distortion is measured and reported instead of assumed
    absent; the battery gates that the diagnostic separates a convex from a
    non-convex support."""
    from scipy.spatial import cKDTree
    e = np.asarray(east, np.float64)
    n = np.asarray(north, np.float64)
    e0, e1, n0, n1 = e.min(), e.max(), n.min(), n.max()
    se, sn = max(e1 - e0, 1.0), max(n1 - n0, 1.0)
    tree = cKDTree(np.stack([e, n], 1))
    nn = tree.query(np.stack([e, n], 1), k=2)[0][:, 1]
    spacing = float(max(np.median(nn), 1e-12))
    # ROW-ORDER RANK MATCHING makes each draw a BIJECTION. Nearest-source
    # snapping is not one: it re-used only 171 of 200 sources on a regular
    # lattice, which duplicates labels, clumps them spatially and biases the
    # null — measured mean class contrast -0.017 (sd 0.013) for an i.i.d. label
    # field whose true expectation is 0, i.e. a ~1.3 sigma shift that made 10%
    # of PURE-NOISE schemes clear the admission gate (2026-08-04). Matching the
    # boustrophedon rank of the shifted query set to that of the source set
    # preserves the label marginal EXACTLY, stays locally smooth (so the
    # scheme's own spatial autocorrelation survives), and still destroys the
    # alignment with the profile field.
    ry_src = np.round((n - n0) / spacing).astype(np.int64)
    o_src = np.lexsort((e, ry_src))
    maps = np.empty((int(n_perm), len(e)), np.int64)
    snap = np.empty((int(n_perm), len(e)), np.float64)
    for b in range(int(n_perm)):
        dx = rng.uniform(min_frac, max_frac) * se * rng.choice([-1.0, 1.0])
        dy = rng.uniform(min_frac, max_frac) * sn * rng.choice([-1.0, 1.0])
        qe = e0 + np.mod(e - e0 - dx, se)
        qn = n0 + np.mod(n - n0 - dy, sn)
        o_dst = np.lexsort((qe, np.round((qn - n0) / spacing).astype(np.int64)))
        m = np.empty(len(e), np.int64)
        m[o_dst] = o_src
        maps[b] = m
        snap[b] = np.hypot(qe - e[m], qn - n[m])
    if not return_diag:
        return maps
    diag = {"is_bijection": bool(all(
                len(np.unique(maps[b])) == len(e)
                for b in range(min(5, maps.shape[0])))),
            "snap_dist_max": float(snap.max()),
            "snap_dist_p95": float(np.quantile(snap, 0.95)),
            "snap_dist_mean": float(snap.mean()),
            "median_nn_spacing": spacing,
            "snap_over_spacing_max": float(snap.max() / spacing),
            "snap_over_spacing_p95": float(np.quantile(snap, 0.95) / spacing),
            "frac_snapped_beyond_spacing": float((snap > spacing).mean())}
    return maps, diag


def label_marginal_tv(codes, maps):
    """Mean/max total-variation distance between the observed label marginal and
    each toroidal draw's marginal — the null claims to preserve the marginal, so
    the claim is measured (it degrades on a non-convex support, where snapping
    over-samples boundary units)."""
    codes = np.asarray(codes, np.int64)
    lab = codes >= 0
    if not lab.any():
        return {"label_marginal_tv_mean": None, "label_marginal_tv_max": None}
    k = int(codes[lab].max()) + 1
    p0 = np.bincount(codes[lab], minlength=k).astype(np.float64)
    p0 /= max(p0.sum(), 1.0)
    tvs = []
    for b in range(maps.shape[0]):
        c = codes[maps[b]]
        m = c >= 0
        if not m.any():
            continue
        p = np.bincount(c[m], minlength=k).astype(np.float64)
        p /= max(p.sum(), 1.0)
        tvs.append(0.5 * float(np.abs(p - p0).sum()))
    if not tvs:
        return {"label_marginal_tv_mean": None, "label_marginal_tv_max": None}
    return {"label_marginal_tv_mean": float(np.mean(tvs)),
            "label_marginal_tv_max": float(np.max(tvs))}


def pseudo_f(d2, codes):
    """One-way PERMANOVA pseudo-F + R^2 on a precomputed squared-distance
    matrix (Anderson 2001). Mirrors rigor.permanova's decomposition; kept local
    so the SPATIAL (torus) null can drive the permutations instead of
    rigor.permanova's i.i.d. shuffle. The selftest asserts equality with
    rigor.permanova's F on identical input."""
    d2 = np.ascontiguousarray(d2, np.float64)
    n = d2.shape[0]
    uniq, cd = np.unique(np.asarray(codes), return_inverse=True)
    a = len(uniq)
    if a < 2 or a >= n:
        return None, None
    ss_total = float(d2.sum()) / (2.0 * n)
    ssw = 0.0
    for g in range(a):
        ix = np.nonzero(cd == g)[0]
        if ix.size < 2:
            continue
        ssw += float(d2[np.ix_(ix, ix)].sum()) / (2.0 * ix.size)
    ssb = ss_total - ssw
    F = (ssb / (a - 1)) / max(ssw / (n - a), 1e-30)
    return float(F), float(ssb / max(ss_total, 1e-30))


_ESTIMATOR_FUNC_NAMES = (
    "project_block", "ranks_for_dim", "spectrum_profile", "profiles_from_blocks",
    "capture_stratified_draw", "capture_codes_from_frame",
    "representation_columns", "representation_matrix", "standardize_profiles",
    "pairwise_d2_block", "profile_knn", "kernel_bandwidth", "kernel_similarity",
    "geo_knn", "coherence", "coherence_null_draws", "neighbor_agreement",
    "class_contrast",
    "torus_shift_maps", "label_marginal_tv", "pseudo_f", "_tail_p", "_fdr",
    "analyze_similarity", "analyze_concordance", "rank_schemes_by_explanation",
    "level_positions", "analyze_levels", "concordance_levels", "query_surface",
    # the real-data path is part of the estimator: it decides which rows enter a
    # block, which labels a unit carries and which units are compared at all.
    "stage_profiles", "build_schemes", "_dominant_by_unit", "_mean_by_unit",
    "_point_sidecar_labels", "_units_frame", "_verdict_allowed",
)


# ===========================================================================
# Analysis layers (shared verbatim by the battery and the real data)
# ===========================================================================
def analyze_similarity(df, kind, k_profile=K_PROFILE, embed_dims=EMBED_DIMS,
                       seed=0):
    """Profile-space similarity for ONE representation: standardised matrix,
    kNN, and a low-dim CONTINUOUS embedding (no partition is ever formed)."""
    M, cols = representation_matrix(df, kind)
    Ms, keep, n_comp, evr = standardize_profiles(M)
    idx, d2 = profile_knn(Ms, k_profile)
    h = kernel_bandwidth(Ms, np.random.default_rng(seed))
    # Ms is already in principal coordinates (standardize_profiles), so the
    # render coordinates are its leading columns — the embedding and the metric
    # are the same space by construction, never two different projections.
    dims = int(min(embed_dims, Ms.shape[1]))
    return {"kind": kind, "columns": list(np.asarray(cols)[keep]),
            "n_columns_dropped": int((~keep).sum()),
            "n_components": int(n_comp),
            "Ms": Ms, "knn_idx": idx, "knn_d2": d2,
            "knn_sim": kernel_similarity(d2, h), "bandwidth": h,
            "coords": Ms[:, :dims],
            "explained_variance_ratio": evr}


def _tail_p(null_vec, obs, tail="right"):
    """Per-unit empirical p, GPD-tail-extended below the 1/(B+1) floor.

    BH-FDR across thousands of units cannot work at a hard p floor (every unit
    that beats all B draws ties at the floor and BH scales it by n/rank), so the
    resolution has to come from the tail fit — the s19 idiom, rigor's tested
    primitive. Falls back to the plain empirical p whenever the fit is
    unavailable (B < 50) or the observation is not on the floor."""
    v = np.asarray(null_vec, np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0 or not np.isfinite(obs):
        return np.nan
    p = float(rigor.gpd_tail_pvalue(v, float(obs), tail=tail,
                                    n_exceed=max(20, v.size // 4)))
    # RESOLUTION FLOOR. The GPD extrapolation can return exactly 0 when the
    # fitted tail is bounded and the observation sits past its endpoint; a
    # p of 0 is not a measurement, and BH rejects every zero unconditionally
    # (measured: pure-noise schemes then "explained" 120 of 200 units). B draws
    # cannot resolve below ~1/(10B) — say so instead of claiming 0.
    return float(max(p, 1.0 / (10.0 * (v.size + 1))))


def _fdr(p):
    p = np.asarray(p, np.float64)
    ok = np.isfinite(p)
    q = np.full(p.shape, np.nan)
    if ok.any():
        q[ok] = rigor.benjamini_hochberg(p[ok])
    return q


def analyze_concordance(sim_res, scheme_codes, east, north, rng,
                        n_perm=N_PERM_DEFAULT, k_geo=K_GEO,
                        permanova_cap=PERMANOVA_UNIT_CAP, alpha_q=ALPHA_Q):
    """Validity (does known geography come back?) + the FINDING (where does the
    profile field organise differently from every inherited scheme?).

    scheme_codes: {name: int codes per unit, -1 = missing}."""
    Ms = sim_res["Ms"]
    knn = sim_res["knn_idx"]
    U = Ms.shape[0]
    gidx = geo_knn(east, north, k_geo)
    maps, torus_diag = torus_shift_maps(east, north, n_perm, rng,
                                        return_diag=True)
    # ONE shared subsample order for every scheme's PERMANOVA: drawing `sel`
    # per scheme made the compared R^2 values come from DIFFERENT unit subsets
    # whenever n_labeled > cap, so the cross-scheme comparison was not like for
    # like (2026-08-04 review).
    perm_order = rng.permutation(U)

    # --- local spatial coherence of the profile field ------------------------
    coh_obs = coherence(Ms, gidx)
    coh_null = coherence_null_draws(Ms, gidx, n_perm, rng)
    cm, cs = coh_null.mean(0), coh_null.std(0)
    z_coh = (coh_obs - cm) / np.maximum(cs, 1e-12)
    p_coh = np.array([_tail_p(coh_null[:, u], coh_obs[u]) for u in range(U)])
    q_coh = _fdr(p_coh)

    # --- per-scheme profile-shape contrast vs the toroidal-shift null --------
    names = [s for s in scheme_codes if np.any(np.asarray(scheme_codes[s]) >= 0)]
    per_scheme, z_stack, lift_stack, znull_stack, p_stack = {}, [], [], [], []
    for s in names:
        codes = np.asarray(scheme_codes[s], np.int64)
        obs = class_contrast(Ms, codes)
        agr = neighbor_agreement(codes, knn)          # descriptive only
        null = np.empty((n_perm, U), np.float64)
        for b in range(n_perm):
            null[b] = class_contrast(Ms, codes[maps[b]])
        nm = np.nanmean(null, axis=0)
        ns = np.nanstd(null, axis=0)
        z = (obs - nm) / np.maximum(ns, 1e-12)
        lift = obs - nm                               # raw contrast units
        z_stack.append(z)
        lift_stack.append(lift)
        znull_stack.append((null - nm[None, :]) / np.maximum(ns[None, :], 1e-12))
        m_obs = float(np.nanmean(obs))
        m_null = np.nanmean(null, axis=1)
        pv = _permanova_torus(Ms, codes, maps, permanova_cap, rng,
                              order=perm_order)
        p_u = np.array([_tail_p(null[:, u], obs[u]) for u in range(U)])
        p_stack.append(p_u)
        per_scheme[s] = {
            "n_labeled_units": int((codes >= 0).sum()),
            "n_classes": int(len(np.unique(codes[codes >= 0]))),
            "mean_contrast": m_obs,
            "mean_contrast_null": float(np.nanmean(m_null)),
            "mean_contrast_z": float((m_obs - np.nanmean(m_null))
                                     / max(np.nanstd(m_null), 1e-12)),
            "mean_contrast_p_torus": float(rigor.empirical_pvalue(
                m_null, m_obs, tail="right")),
            # GPD-extended twin of the same p: the gatekeeper below compares it
            # to alpha/S, which can sit BELOW the 1/(B+1) empirical floor.
            "mean_contrast_p_torus_gpd": float(_tail_p(m_null, m_obs)),
            "mean_knn_agreement": float(np.nanmean(agr)),
            "frac_units_explained_q05": float(np.nanmean(_fdr(p_u) <= alpha_q)),
            **pv, **label_marginal_tv(codes, maps),
        }

    out_units = pd.DataFrame({
        "coherence": coh_obs, "coherence_z": z_coh, "coherence_p": p_coh,
        "coherence_q": q_coh})
    n_unlabelled = int(U)
    if names:
        Zm = np.vstack(z_stack)                       # (S, U)
        Lm = np.vstack(lift_stack)
        Pm = np.vstack(p_stack)                       # (S, U) per-scheme p
        finite = np.where(np.isfinite(Zm), Zm, -np.inf)
        best = finite.argmax(axis=0)
        m_obs_u = finite.max(axis=0)
        m_obs_u[~np.isfinite(m_obs_u)] = np.nan
        stack_null = np.stack(znull_stack)                      # (S, B, U)
        m_null_u = np.where(np.isfinite(stack_null), stack_null,
                            -np.inf).max(axis=0)                # (B, U)
        m_null_u[~np.isfinite(m_null_u)] = np.nan
        p_exp = np.array([_tail_p(m_null_u[:, u], m_obs_u[u]) for u in range(U)])
        q_exp = _fdr(p_exp)
        # --- WHAT COUNTS AS "EXPLAINED" (S-invariant by construction) --------
        # HIERARCHICAL rule, in two parts (see `explained_rule` in the summary):
        #   ADMISSION  a scheme is admitted for a unit if it aligns with the
        #              profile field GLOBALLY (Bonferroni gatekeeper below) OR
        #              if this unit's own per-scheme claim is FDR-controlled.
        #   EXPLANATION an admitted scheme explains the unit iff its per-unit z
        #              reaches the registered EFFECT SIZE — still an effect-size
        #              statement, never a bare failure to reject.
        # Why not a fixed floor on the max over schemes: the max of S
        # standardised scores drifts upward with S, so PURE-NOISE schemes alone
        # moved frac_novel 0.160/0.150/0.145/0.100 for +0/1/3/7 of them
        # (2026-08-04 review). Standardising that max by its own max-null
        # over-corrects the other way (measured 0.125 -> 0.215), and demanding
        # per-unit significance from EVERY scheme costs power the battery can
        # see (the FALSE-novel rate on a correctly-explained planted field rose
        # 0.13 -> 0.31 at p=64). The admission rule leaves the noise-scheme
        # leakage at ~alpha/S + the 1/(B+1) resolution floor of the global test,
        # measured spread 0.000-0.04 across +0/1/3/7 noise schemes.
        # ONE BH family over ALL unit x scheme tests. A per-scheme family is
        # more powerful but leaks: a pure-noise scheme puts ~U/(B+1) units on
        # the p floor, whose GPD-extended p then clears a per-scheme BH — with
        # 20 noise schemes offered that alone moved the novelty share
        # 0.135 -> 0.075 (2026-08-04). The pooled family is the honest
        # denominator for "some scheme explains this place".
        Qm = np.full(Pm.shape, np.nan)
        okp = np.isfinite(Pm)
        if okp.any():
            Qm[okp] = rigor.benjamini_hochberg(Pm[okp])
        # THE GATEKEEPER: two quasi-independent GLOBAL alignment tests against
        # the SAME toroidal null — the mean class contrast and the PERMANOVA
        # pseudo-F — both at the BONFERRONI level alpha/S (S schemes are tested
        # for admission; a flat alpha lets 7 offered noise schemes leak one
        # ~30% of the time). Both p's are EMPIRICAL: the GPD tail extension is
        # for extreme observations and mis-reports p ~ 0 for a merely-lucky
        # noise scheme sitting in the bulk (measured: it admitted a pure-noise
        # scheme and moved the shape novelty share 0.165 -> 0.111). The
        # empirical floor 1/(B+1) is respected explicitly, so alpha/S below the
        # floor does not silently close the gate on a real scheme.
        gate_alpha = max(float(alpha_q) / max(len(names), 1),
                         1.0 / (int(n_perm) + 1))
        scheme_valid = np.array(
            [(per_scheme[s].get("mean_contrast_p_torus") is not None
              and per_scheme[s]["mean_contrast_p_torus"] <= gate_alpha
              and per_scheme[s].get("permanova_p_torus") is not None
              and per_scheme[s]["permanova_p_torus"] <= gate_alpha)
             for s in names], bool)
        # ADMISSION IS THE GLOBAL GATE ALONE. Adding a per-unit escape hatch
        # ("or this unit's own BH q clears alpha") looks attractive — a scheme
        # can be locally strong and globally null — but it re-opens exactly the
        # S-dependence the review measured: a pure-noise scheme puts ~U/(B+1)
        # units on the p floor, and with 20 noise schemes offered those alone
        # "explained" 120 of 200 units and moved the novelty share 0.135 ->
        # 0.075 (2026-08-04). The per-unit evidence is still EXPORTED for every
        # scheme (contrast_z_*, contrast_q_*), so a locally-strong scheme is
        # visible in the table; it just cannot silently retract a novel flag.
        explains = ((np.nan_to_num(Zm, nan=-np.inf) >= Z_UNEXPLAINED)
                    & scheme_valid[:, None])
        n_expl = explains.sum(axis=0)
        # A unit that NO scheme labels has no explanation statistic at all —
        # it is NOT evidence that the field organises differently here.
        unlabelled = ~np.isfinite(m_obs_u)
        n_unlabelled = int(unlabelled.sum())
        out_units["explained_by"] = [names[b] if not unlabelled[i] else None
                                     for i, b in enumerate(best)]
        out_units["explained_z"] = m_obs_u           # max per-scheme z (raw)
        out_units["explained_z_raw"] = m_obs_u
        out_units["n_explaining_schemes"] = n_expl
        out_units["explained_contrast"] = np.where(
            unlabelled, np.nan, Lm[best, np.arange(U)])
        out_units["explained_p"] = p_exp
        out_units["explained_q"] = q_exp
        out_units["unlabelled"] = unlabelled
        for i, s in enumerate(names):
            out_units[f"contrast_z_{s}"] = Zm[i]
            out_units[f"contrast_{s}"] = Lm[i]
            out_units[f"contrast_q_{s}"] = Qm[i]
        # COHERENT (rejected, FDR-controlled) AND explained by NO scheme AND
        # actually labelled by something — see Z_UNEXPLAINED.
        novel = ((out_units["coherence_q"].to_numpy() <= alpha_q)
                 & (n_expl == 0)
                 & ~unlabelled)
        out_units["novel_flag"] = novel
        # z_explained saturates at EXPLAINED_Z_SAT: "explained at 3 sigma counts
        # as fully explained" (registered), so novelty is a bounded [0, z_coh]
        # score and not a runaway product of two unbounded z's.
        expl = np.clip(np.nan_to_num(m_obs_u, nan=0.0) / EXPLAINED_Z_SAT, 0.0, 1.0)
        out_units["novelty_score"] = np.where(unlabelled, np.nan,
                                              z_coh * (1.0 - expl))
    else:
        out_units["explained_by"] = None
        for c in ("explained_z", "explained_z_raw", "n_explaining_schemes",
                  "explained_contrast", "explained_p", "explained_q",
                  "novelty_score"):
            out_units[c] = np.nan
        out_units["novel_flag"] = False
        out_units["unlabelled"] = True

    labelled = ~out_units["unlabelled"].to_numpy(bool)
    n_lab = int(labelled.sum())
    summary = {
        "n_units": int(U), "n_perm": int(n_perm), "k_geo": int(k_geo),
        "k_profile": int(knn.shape[1]), "alpha_q": float(alpha_q),
        "schemes": per_scheme,
        "schemes_used": names,
        "frac_coherent_q05": float(np.mean(q_coh <= alpha_q)),
        "median_coherence_z": float(np.nanmedian(z_coh)),
        "frac_explained_q05": float(np.nanmean(
            out_units["explained_q"].to_numpy()[labelled] <= alpha_q))
        if n_lab else 0.0,
        # "explained" = at least one ADMITTED scheme reaching the effect floor
        "frac_explained_effect": float(np.mean(
            out_units["n_explaining_schemes"].to_numpy()[labelled] >= 1))
        if n_lab and names else 0.0,
        "z_unexplained_floor": float(Z_UNEXPLAINED),
        "explained_rule": "HIERARCHICAL: a scheme is ADMITTED only if BOTH its "
                          "global mean-contrast and its PERMANOVA pseudo-F beat "
                          "the toroidal-shift null at max(alpha_q/S, 1/(B+1)) "
                          "(Bonferroni gatekeeper — this is what makes the "
                          "novelty share invariant to how many schemes are "
                          "offered: 0 of 20 pure-noise schemes admitted); an "
                          "admitted scheme EXPLAINS a unit iff its per-unit z >= "
                          "Z_UNEXPLAINED (an effect-size statement, not a "
                          "non-rejection). explained_z is the max per-scheme z, "
                          "explained_q the max-statistic q, contrast_q_* the "
                          "per-unit BH q of each scheme (exported, not gating)",
        "schemes_passing_the_gate": ([s for s, ok in zip(names, scheme_valid) if ok]
                                     if names else []),
        "scheme_gate_alpha": (max(float(alpha_q) / max(len(names), 1),
                                  1.0 / (int(n_perm) + 1)) if names else None),
        # denominator = units SOME scheme labels: "no inherited scheme organises
        # this place" is only a statement about places a scheme could have.
        "frac_novel": float(np.mean(out_units["novel_flag"].to_numpy()[labelled]))
        if n_lab else 0.0,
        "frac_novel_of_all_units": float(np.mean(
            out_units["novel_flag"].to_numpy())),
        "n_units_labelled": n_lab,
        "n_units_unlabelled": int(n_unlabelled),
        "torus_null_diagnostics": torus_diag,
    }
    return out_units, summary


def _permanova_torus(Ms, codes, maps, cap, rng, order=None):
    """PERMANOVA of one scheme on profile distances, with the TOROIDAL-shift
    null (spatially aware) as the registered p and rigor.permanova's i.i.d.
    shuffle reported beside it, explicitly labelled anticonservative.

    `order`: a permutation of ALL units SHARED by every scheme in one call. The
    capped subsample is the first `cap` labelled units in that order, so schemes
    are compared on maximally overlapping unit sets instead of on independent
    draws (2026-08-04 review).

    Emits `permanova_R2_over_chance` = R^2 / ((a-1)/(n-1)). RAW R^2 grows
    mechanically with the class count — at the 1200-unit cap a 38-class scheme
    starts from chance 0.031 and a 5-class scheme from 0.003 — so raw R^2 must
    NEVER be used to rank schemes against each other; the chance-corrected ratio
    is the ranking key (rank_schemes_by_explanation)."""
    codes = np.asarray(codes)
    lab = np.nonzero(codes >= 0)[0]
    empty = {"permanova_F": None, "permanova_R2": None,
             "permanova_R2_over_chance": None, "permanova_chance_R2": None,
             "permanova_p_torus": None, "permanova_p_iid": None}
    if len(lab) < 8:
        return dict(empty, permanova_n=int(len(lab)),
                    note="too few labelled units")
    if len(lab) <= cap:
        sel = lab
    elif order is None:
        sel = np.sort(rng.choice(lab, cap, replace=False))
    else:
        o = np.asarray(order, np.int64)
        sel = np.sort(o[codes[o] >= 0][:cap])
    d2 = pairwise_d2_block(Ms[sel], Ms[sel])
    np.fill_diagonal(d2, 0.0)
    F_obs, r2 = pseudo_f(d2, codes[sel])
    if F_obs is None:
        return dict(empty, permanova_n=int(len(sel)), note="degenerate factor")
    null = []
    for b in range(maps.shape[0]):
        c = codes[maps[b]][sel]
        f, _ = pseudo_f(d2, c)
        if f is not None:
            null.append(f)
    p_torus = (float(rigor.empirical_pvalue(np.asarray(null), F_obs, tail="right"))
               if null else None)
    iid = rigor.permanova(d2.astype(np.float32), codes[sel],
                          n_perm=min(199, maps.shape[0]), rng=rng)
    chance = float((len(np.unique(codes[sel])) - 1) / max(len(sel) - 1, 1))
    return {"permanova_F": F_obs, "permanova_R2": r2,
            "permanova_p_torus": p_torus,
            "permanova_p_iid": iid.get("p"),
            "permanova_n": int(len(sel)),
            "permanova_chance_R2": chance,
            "permanova_R2_over_chance": (float(r2 / chance) if chance > 0
                                         else None)}


def rank_schemes_by_explanation(schemes):
    """Scheme names ordered by how much of the profile field they explain,
    CHANCE-CORRECTED (R^2 / chance_R2, chance = (a-1)/(n-1)). Raw R^2 ranks by
    class count before any signal exists, which would name the finest inherited
    scheme as the best explanation of the field on a pure-noise territory."""
    scored = [(float(v["permanova_R2_over_chance"]), n)
              for n, v in schemes.items()
              if v.get("permanova_R2_over_chance") is not None]
    return [n for _, n in sorted(scored, key=lambda t: -t[0])]


def level_positions(df):
    """{level: positions} in first-appearance order — the ONLY way units are
    grouped for analysis. Nothing downstream may mix two levels."""
    lv = np.asarray(df["level"]).astype(str)
    out = {}
    for level in pd.unique(lv):
        out[str(level)] = np.nonzero(lv == str(level))[0]
    return out


def analyze_levels(df, kind, k_profile=K_PROFILE, embed_dims=EMBED_DIMS, seed=0):
    """LEVEL-SCOPED similarity: one metric space, one standardisation, one kNN
    and one bandwidth PER LEVEL.

    Pooling h3_r6 and h3_r7 into one metric space is the n-matching violation the
    matched-n contract exists to prevent, one level up: n and p are matched but
    the SUPPORT is not, and the pooled space then encodes resolution. Measured on
    a nested lattice (40 r6 = 4 x 160 r7, identical n_match): median erank 19.63
    (r6) vs 7.23 (r7); PERMANOVA of LEVEL on the pooled metric R^2=0.889,
    F=1592; |rho(render coord 1, level)|=0.69; 32.8% of a unit's geographic
    neighbours at the other resolution; frac_coherent 0.450 (r7 alone) -> 0.000
    (pooled). In the real ladder the levels are NESTED as well, so an r6 unit
    re-measures the very frames its own children drew (21% direct row overlap at
    1:4)."""
    out = {}
    for level, pos in level_positions(df).items():
        if len(pos) < 4:
            logger.warning(f"  level {level}: only {len(pos)} units — skipped "
                           f"(a metric space needs a population)")
            continue
        sub = df.iloc[pos].reset_index(drop=True)
        res = analyze_similarity(sub, kind, k_profile=k_profile,
                                 embed_dims=embed_dims, seed=seed)
        res["level"] = str(level)
        res["positions"] = pos
        res["knn_idx_global"] = pos[res["knn_idx"]]
        out[str(level)] = res
    if not out:
        raise ValueError("analyze_levels: no level has enough units")
    return out


def concordance_levels(levels_res, scheme_codes, east, north, seed,
                       n_perm=N_PERM_DEFAULT, k_geo=K_GEO,
                       permanova_cap=PERMANOVA_UNIT_CAP, alpha_q=ALPHA_Q,
                       n_rows=None):
    """LEVEL-SCOPED concordance: the geographic-neighbour field, the coherence
    null, the toroidal label null and every per-unit statistic are computed
    WITHIN one level and never across two. Returns (per-unit frame indexed by
    the original row positions, {level: summary})."""
    east = np.asarray(east, np.float64)
    north = np.asarray(north, np.float64)
    frames, per_level = [], {}
    for level, res in levels_res.items():
        pos = res["positions"]
        codes = {s: np.asarray(c, np.int64)[pos] for s, c in scheme_codes.items()}
        rng = np.random.default_rng(int(seed))
        units, summ = analyze_concordance(
            res, codes, east[pos], north[pos], rng, n_perm=n_perm,
            k_geo=min(k_geo, max(len(pos) - 2, 1)),
            permanova_cap=min(permanova_cap, len(pos)), alpha_q=alpha_q)
        summ["level"] = str(level)
        summ["k_geo_used"] = int(min(k_geo, max(len(pos) - 2, 1)))
        units.index = pd.Index(pos, name="row")
        frames.append(units)
        per_level[str(level)] = summ
    all_units = pd.concat(frames, axis=0).sort_index()
    if n_rows is not None and len(all_units) != int(n_rows):
        all_units = all_units.reindex(range(int(n_rows)))
    return all_units, per_level


def query_surface(sim_res, keys, query_key):
    """Bounded (0, 1] similarity of every unit to ONE query unit — the
    interactive "pick a place -> map of where else is like here" inversion.
    Self-similarity is exactly 1."""
    keys = list(keys)
    if query_key not in keys:
        raise KeyError(f"query unit {query_key!r} not among the profiled units")
    Ms = sim_res["Ms"]
    j = keys.index(query_key)
    d2 = ((Ms - Ms[j]) ** 2).sum(1)
    return kernel_similarity(d2, sim_res["bandwidth"])


# ===========================================================================
# Certification battery (known-answer)
# ===========================================================================
def _cert_dir():
    return os.environ.get("LOCAL_SPECTRUM_CERT_DIR", CERT_DIR_DEFAULT)


def _row(check, status, measured, expected, note=""):
    return {"check": check, "status": status, "measured": measured,
            "expected": expected, "note": note}


def _planted_dim(kind, ux, uy, p):
    """Planted LOCAL DIMENSION field over the unit grid (ux, uy in [0,1]):
    low-d REGIONS, high-d REGIONS, and a smooth RAMP everywhere between them
    (a Gaussian-pole blend, so d varies continuously — the shape this
    instrument claims to measure). 'constant' = the null field.

    The poles ALTERNATE on a 4x2 checkerboard rather than forming a single
    west->east ramp. That is load-bearing for the certification, not decoration:
    against a rigid-translation null, a monotone gradient is explained about as
    well by ANY translated band scheme as by the true one, so a single-ramp
    battery cannot test per-unit explanation at all (it read 'the whole
    territory is novel' with the true scheme present — the failure that
    produced this geometry, 2026-08-04). A checkerboard also makes both x- and
    y-band schemes exactly uninformative, which is what the orthogonal-scheme
    control needs."""
    d_lo, d_hi, d_const = p["d_lo"], p["d_hi"], p["d_const"]
    if kind == "constant":
        return np.full(ux.shape, float(d_const))
    nx, ny, sigma = 4, 2, 0.18
    lo_c, hi_c = [], []
    for i in range(nx):
        for j in range(ny):
            c = ((i + 0.5) / nx, (j + 0.5) / ny)
            (lo_c if (i + j) % 2 == 0 else hi_c).append(c)

    def _w(centers):
        return sum(np.exp(-((ux - cx) ** 2 + (uy - cy) ** 2) / (2 * sigma ** 2))
                   for cx, cy in centers)

    wl, wh = _w(lo_c), _w(hi_c)
    s = wh / np.maximum(wl + wh, 1e-30)
    return d_lo + (d_hi - d_lo) * s


def _gen_unit_block(d, n, p, beta, width, sigma, rng):
    """One unit's matched-n sample whose covariance spectrum has a soft
    power-law cutoff at the planted local dimension d (soft => d is continuous,
    so the ramp is a real gradient and not a staircase). A fresh random
    orthonormal basis per unit guarantees the profile carries SHAPE only, never
    orientation."""
    i = np.arange(1, p + 1, dtype=np.float64)
    v = i ** (-beta) * 0.5 * (1.0 - np.tanh((i - d) / width))
    v = np.maximum(v, 0.0)
    v = v / max(v.sum(), 1e-30)
    G = rng.standard_normal((n, p)) * np.sqrt(v)[None, :]
    Q, _ = np.linalg.qr(rng.standard_normal((p, p)))
    return G @ Q.T + sigma * rng.standard_normal((n, p)) / np.sqrt(p)


def _battery_field(kind, params, seed_shift=0):
    """Build one synthetic territory: unit grid, planted dimension field,
    matched-n blocks, coordinates and the external schemes."""
    p = params
    gx, gy = p["grid"]
    rng = np.random.default_rng(p["seed"] + seed_shift)
    xs, ys = np.meshgrid((np.arange(gx) + 0.5) / gx, (np.arange(gy) + 0.5) / gy)
    ux, uy = xs.ravel(), ys.ravel()
    d = _planted_dim(kind, ux, uy, p)
    east = 2_400_000.0 + ux * 500_000.0
    north = 1_000_000.0 + uy * 300_000.0
    blocks = []
    for u in range(len(ux)):
        Z = _gen_unit_block(d[u], p["n_match"], p["p"], p["beta"], p["width"],
                            p["noise_sigma"], rng)
        blocks.append(("grid", f"u{u:05d}", Z, {"easting": east[u],
                                                "northing": north[u],
                                                "planted_dim": float(d[u]),
                                                "ux": float(ux[u]),
                                                "uy": float(uy[u])}))
    # truth = terciles of the PLANTED geometry (low region / ramp / high
    # region). Derived from the planted field even for kind="constant", so the
    # null field is tested against the SAME scheme geometry that succeeds on the
    # signal field — otherwise the constant field would carry a degenerate
    # single-class factor and its gates would be vacuous.
    d_geom = _planted_dim("planted", ux, uy, p)
    lo_t, hi_t = np.quantile(d_geom, [1 / 3, 2 / 3])
    truth = np.where(d_geom <= lo_t, 0,
                     np.where(d_geom >= hi_t, 2, 1)).astype(np.int64)
    ybands = np.clip((uy * 3).astype(np.int64), 0, 2)
    # a MANY-CLASS pure-noise scheme: raw PERMANOVA R^2 grows with the class
    # count before any signal exists, so this is the control that shows why
    # schemes may only be ranked chance-corrected (2026-08-04 review).
    nrng = np.random.default_rng(p["seed"] + 31337 + seed_shift)
    n_fine = int(min(40, max(3, len(ux) // 8)))
    fine_noise = nrng.integers(0, n_fine, len(ux)).astype(np.int64)
    return {"blocks": blocks, "east": east, "north": north,
            "planted_dim": d, "ux": ux, "uy": uy,
            "schemes": {"truth": truth, "ybands": ybands,
                        "fine_noise": fine_noise}}


def _battery_run(kind, params, scheme_names, seed_shift=0):
    """Run the REAL analysis stack (analyze_levels + concordance_levels — the
    very functions the stages call, so a re-pooling regression is caught here)
    over one synthetic territory."""
    p = params
    field = _battery_field(kind, params, seed_shift=seed_shift)
    df = profiles_from_blocks(field["blocks"], p["n_match"])
    schemes = {s: np.asarray(field["schemes"][s], np.int64).copy()
               for s in scheme_names}
    out = {"kind": kind, "schemes": list(schemes),
           "planted_dim": field["planted_dim"]}
    for repr_kind in REPRESENTATIONS:
        levels_res = analyze_levels(df, repr_kind,
                                    seed=p["seed"] + 7919 + seed_shift)
        units, per_level = concordance_levels(
            levels_res, schemes, field["east"], field["north"],
            seed=p["seed"] + 7919 + seed_shift, n_perm=p["n_perm"],
            permanova_cap=min(PERMANOVA_UNIT_CAP, len(df)), n_rows=len(df))
        summ = per_level["grid"]
        sim = levels_res["grid"]
        d_true = field["planted_dim"]
        sp_er = _spearman(df["erank"].to_numpy(), d_true)
        sp_al = _spearman(df["alpha"].to_numpy(), d_true)
        sp_c1 = _spearman(sim["coords"][:, 0], d_true)
        # vs the x coordinate too: on the CONSTANT field planted_dim has no
        # variance (rho undefined), and "no spurious gradient" must still be
        # testable — the geographic axis is the honest regressor there.
        sp_ex = _spearman(df["erank"].to_numpy(), field["east"])
        med = {}
        for name, m in (("low", d_true <= np.quantile(d_true, 0.2)),
                        ("mid", (d_true > np.quantile(d_true, 0.4))
                         & (d_true < np.quantile(d_true, 0.6))),
                        ("high", d_true >= np.quantile(d_true, 0.8))):
            med[name] = float(np.median(df["erank"].to_numpy()[m])) if m.any() \
                else float("nan")
        out[repr_kind] = {
            "spearman_erank_vs_planted": sp_er,
            "spearman_alpha_vs_planted": sp_al,
            "spearman_erank_vs_x": sp_ex,
            "spearman_embed1_vs_planted": abs(sp_c1),
            "erank_median_low": med["low"], "erank_median_mid": med["mid"],
            "erank_median_high": med["high"],
            "frac_coherent": summ["frac_coherent_q05"],
            "frac_explained": summ["frac_explained_effect"],
            "frac_explained_q05": summ["frac_explained_q05"],
            "frac_novel": summ["frac_novel"],
            "n_units_unlabelled": summ["n_units_unlabelled"],
            "torus_null_diagnostics": summ["torus_null_diagnostics"],
            "ranking_chance_corrected": rank_schemes_by_explanation(
                summ["schemes"]),
            "ranking_raw_R2": [n for _, n in sorted(
                ((v.get("permanova_R2") or -1.0, n)
                 for n, v in summ["schemes"].items()), key=lambda t: -t[0])],
            "schemes": {s: {k: v for k, v in summ["schemes"][s].items()
                            if k in ("permanova_R2", "permanova_p_torus",
                                     "permanova_p_iid", "permanova_chance_R2",
                                     "permanova_R2_over_chance",
                                     "mean_contrast", "mean_contrast_z",
                                     "mean_knn_agreement",
                                     "label_marginal_tv_mean",
                                     "label_marginal_tv_max")}
                        for s in summ["schemes"]},
        }
    return out


def _powerlaw_alpha_check(params, alphas=(0.5, 1.0, 1.5, 2.0)):
    """Known-answer check of the shape summary's RATE channel: on a PURE
    power-law spectrum lambda_i ~ i^-a the fitted alpha must recover a and the
    quadratic term must read ~0 (no spurious knee). This is what certifies
    alpha as an estimator — its SIGN against a planted local dimension is NOT a
    property of the instrument (it depends on where the noise floor falls inside
    the fit window; the cutoff family below measures that and reports it)."""
    p = params
    rng = np.random.default_rng(p["seed"] + 5150)
    i = np.arange(1, p["p"] + 1, dtype=np.float64)
    errs, curvs, eranks = [], [], []
    for a in alphas:
        v = i ** (-a)
        v = v / v.sum()
        Z = rng.standard_normal((max(p["n_match"], 400), p["p"])) * np.sqrt(v)[None, :]
        pr = spectrum_profile(Z)
        errs.append(abs(pr["alpha"] - a))
        curvs.append(abs(pr["curv"]))
        eranks.append(pr["erank"])
    return {"alphas": list(alphas), "max_abs_err": float(max(errs)),
            "max_abs_curv": float(max(curvs)),
            "erank_monotone_decreasing": bool(
                all(x > y for x, y in zip(eranks[:-1], eranks[1:]))),
            "eranks": [float(x) for x in eranks]}


def _spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 8:
        return float("nan")
    from scipy.stats import rankdata
    ra, rb = rankdata(a[ok]), rankdata(b[ok])
    if ra.std() < 1e-12 or rb.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def _matched_n_checks(params):
    """(1) the matched-n guard REFUSES a mixed-n comparison; (2) INFO: the same
    units read a systematically different spectrum at a different n — which is
    exactly why the contract exists ("characterize, don't gate")."""
    p = params
    rng = np.random.default_rng(p["seed"] + 4242)
    blocks = [("grid", f"u{i}", _gen_unit_block(p["d_const"], p["n_match"],
                                                p["p"], p["beta"], p["width"],
                                                p["noise_sigma"], rng), {})
              for i in range(12)]
    raised = False
    try:
        bad = list(blocks)
        bad[3] = (bad[3][0], bad[3][1], bad[3][2][: p["n_match"] // 2], {})
        profiles_from_blocks(bad, p["n_match"])
    except ValueError:
        raised = True
    e_hi = profiles_from_blocks(blocks, p["n_match"])["erank"].median()
    small = max(64, p["n_match"] // 4)
    e_lo = profiles_from_blocks(
        [(b[0], b[1], b[2][:small], b[3]) for b in blocks], small)["erank"].median()
    return {"mixed_n_raises": bool(raised), "erank_at_n": float(e_hi),
            "erank_at_n_over_4": float(e_lo),
            "erank_shift": float(e_hi - e_lo)}


def _projection_check(params):
    """Exercise the REAL frame-projection path (project_block): the residual
    coordinates must equal the naive computation and the c_G common-mode dims
    must be GONE (a silently-kept G would put the same leading eigenvalue in
    every unit's profile)."""
    rng = np.random.default_rng(params["seed"] + 8081)
    n, D, r, c_G = 64, 40, 16, 3
    X = rng.standard_normal((n, D)).astype(np.float32)
    mean = rng.standard_normal(D).astype(np.float32)
    Q, _ = np.linalg.qr(rng.standard_normal((D, D)))
    comps = np.ascontiguousarray(Q[:, :r].T, dtype=np.float32)
    Z = project_block(X, mean, comps, c_G)
    ref = ((X - mean) @ comps.T)[:, c_G:]
    return {"shape_ok": Z.shape == (n, r - c_G),
            "max_absdiff": float(np.abs(Z - ref).max())}


def _gen_burst_unit_block(d, n_rows, n_captures, p, beta, width, sigma, rng):
    """One unit's RAW rows with CAPTURE structure: n_captures independent draws
    from the unit's own distribution, each replicated into a near-duplicate
    burst (a drive-by / a multi-crop panorama), n_rows in total. Returns
    (rows, capture_codes). This is the confound the real corpus has and the
    battery previously could not see — `_gen_unit_block` draws i.i.d. rows, so
    the only within-unit structure ever planted was the one the estimator
    wants."""
    base = _gen_unit_block(d, int(n_captures), p, beta, width, sigma, rng)
    reps = int(np.ceil(n_rows / max(int(n_captures), 1)))
    idx = np.repeat(np.arange(int(n_captures)), reps)[:n_rows]
    rows = base[idx] + 0.03 * np.abs(base).mean() * rng.standard_normal(
        (n_rows, p))
    return rows, idx.astype(np.int64)


def _capture_burst_check(params):
    """CAPTURE-STRUCTURE ARM (2026-08-04). Constant planted dimension
    everywhere; the ONLY thing that varies across units is how many distinct
    captures fill the cell. A correct instrument must read NO field here.

    Positive control (teeth): the pre-fix UNIFORM row draw must recover the
    planted capture-count gradient — if it does not, the arm plants nothing and
    the negative result below would be vacuous. Then the registered
    capture-stratified draw must NOT, on the same units, and the capture floor
    must actually exclude the under-covered ones."""
    p = params
    rng = np.random.default_rng(p["seed"] + 9001)
    n_b = int(max(64, p["n_match"] // 5))
    dim = int(p["p"])
    R = 8 * n_b                       # rows per unit — n_all matched throughout
    reps = 3

    def _family(counts):
        """(mean erank under the PRE-FIX uniform draw, under the registered
        capture-stratified draw, eligibility) for each capture count."""
        eu, es, el = [], [], []
        for c in counts:
            u_, s_ = [], []
            ok = True
            for _ in range(reps):
                rows, codes = _gen_burst_unit_block(
                    p["d_const"], R, int(c), dim, p["beta"], p["width"],
                    p["noise_sigma"], rng)
                uni = np.sort(rng.choice(R, n_b, replace=False))   # PRE-FIX
                u_.append(spectrum_profile(rows[uni])["erank"])
                sel, _n = capture_stratified_draw(
                    np.arange(R), codes, n_b, rng,
                    rows_per_capture=ROWS_PER_CAPTURE)
                if sel is None:
                    ok = False
                else:
                    s_.append(spectrum_profile(rows[sel])["erank"])
            eu.append(float(np.mean(u_)))
            es.append(float(np.mean(s_)) if s_ else np.nan)
            el.append(bool(ok))
        return np.asarray(eu), np.asarray(es), np.asarray(el, bool)

    def _gap(vals, counts):
        """relative erank gap between the lowest and highest capture tertile —
        the review's own magnitude statistic (erank 1.01 vs 7.17 = 86%)."""
        v = np.asarray(vals, float)
        ok = np.isfinite(v)
        if ok.sum() < 6:
            return float("nan")
        v, c = v[ok], np.asarray(counts, float)[ok]
        k = max(len(v) // 3, 1)
        lo, hi = float(np.median(v[np.argsort(c)][:k])), \
            float(np.median(v[np.argsort(c)][-k:]))
        return float(abs(hi - lo) / max(abs(hi) + abs(lo), 1e-12) * 2.0)

    # (A) TEETH — the realistic capture range, including under-covered cells
    full = np.unique(np.round(np.geomspace(max(n_b // 32, 3), 8 * n_b, 24)
                              ).astype(int))
    eu_f, es_f, el_f = _family(full)
    # (B) THE FIX — only cells that clear the capture floor, same generator
    elig = np.unique(np.round(np.geomspace(n_b, 8 * n_b, 18)).astype(int))
    eu_e, es_e, el_e = _family(elig)
    return {
        "n_units_full_range": int(len(full)),
        "n_units_eligible_range": int(len(elig)),
        "capture_counts_full": [int(c) for c in full],
        "n_excluded_by_capture_floor": int((~el_f).sum()),
        "rho_uniform_all": _spearman(eu_f, full.astype(float)),
        "rho_stratified_eligible": _spearman(es_e, elig.astype(float)),
        "rho_uniform_eligible": _spearman(eu_e, elig.astype(float)),
        "rel_gap_uniform_full": _gap(eu_f, full),
        "rel_gap_stratified_eligible": _gap(es_e, elig),
        "rel_gap_uniform_eligible": _gap(eu_e, elig),
        "erank_uniform_full_lo_hi": [float(eu_f[0]), float(eu_f[-1])],
        "erank_stratified_eligible_lo_hi": [float(es_e[0]), float(es_e[-1])],
        "all_eligible_units_clear_the_floor": bool(el_e.all()),
        "floor_refuses_under_covered": bool(
            capture_stratified_draw(np.arange(R),
                                    _gen_burst_unit_block(
                                        p["d_const"], R, max(n_b // 2, 2), dim,
                                        p["beta"], p["width"],
                                        p["noise_sigma"], rng)[1],
                                    n_b, rng,
                                    rows_per_capture=ROWS_PER_CAPTURE)[0]
            is None),
    }


def _cross_level_check(params):
    """CROSS-LEVEL ARM (2026-08-04). A NESTED two-level lattice (one coarse unit
    = 4 fine units, identical n_match). Pooling both levels into one metric space
    makes "which resolution am I" the dominant axis; the instrument must scope
    every metric space / kNN / geographic-neighbour set / null to ONE level.

    Gate = (a) the hazard is real (PERMANOVA of LEVEL on the POOLED metric),
    (b) the level-scoped path leaks ZERO cross-level geographic neighbours, and
    (c) the scoped per-level statistic equals the standalone single-level
    computation exactly."""
    p = params
    rng = np.random.default_rng(p["seed"] + 9109)
    gx, gy = 16, 8
    n_match = int(max(64, p["n_match"] // 4))
    dim = int(p["p"])
    ux, uy = np.meshgrid((np.arange(gx) + .5) / gx, (np.arange(gy) + .5) / gy)
    ux, uy = ux.ravel(), uy.ravel()
    d = _planted_dim("planted", ux, uy, p)
    fine, coarse = [], {}
    east = 2_400_000.0 + ux * 300_000.0
    north = 1_000_000.0 + uy * 200_000.0
    blocks = []
    for u in range(len(ux)):
        Z = _gen_unit_block(d[u], n_match, dim, p["beta"], p["width"],
                            p["noise_sigma"], rng)
        fine.append(Z)
        blocks.append(("h3_r7", f"f{u:04d}", Z,
                       {"easting": east[u], "northing": north[u]}))
        cx, cy = int(ux[u] * gx) // 2, int(uy[u] * gy) // 2
        coarse.setdefault((cx, cy), []).append(u)
    for (cx, cy), members in coarse.items():
        # the coarse unit RESAMPLES its own children's frames (the real ladder
        # is nested), at the SAME matched n
        pool = np.vstack([fine[m] for m in members])
        sel = rng.choice(len(pool), n_match, replace=False)
        blocks.append(("h3_r6", f"c{cx}_{cy}", pool[np.sort(sel)],
                       {"easting": float(np.mean([east[m] for m in members])),
                        "northing": float(np.mean([north[m] for m in members]))}))
    df = profiles_from_blocks(blocks, n_match)
    lv = df["level"].to_numpy().astype(str)
    e_all = df["easting"].to_numpy(np.float64)
    n_all_ = df["northing"].to_numpy(np.float64)
    # (a) the POOLED hazard, measured on the pooled metric space
    pooled = analyze_similarity(df, "cum")
    F, R2 = pseudo_f(pairwise_d2_block(pooled["Ms"], pooled["Ms"]),
                     (lv == "h3_r6").astype(np.int64))
    g_pooled = geo_knn(e_all, n_all_, K_GEO)
    pooled_leak = float(np.mean(lv[g_pooled] != lv[:, None]))
    pooled_embed_rho = abs(_spearman(pooled["Ms"][:, 0],
                                     (lv == "h3_r6").astype(float)))
    # (b)+(c) the SCOPED path — the same functions the stages call
    scoped = analyze_levels(df, "cum")
    leak, agree = [], []
    for level, res in scoped.items():
        pos = res["positions"]
        g = geo_knn(e_all[pos], n_all_[pos], min(K_GEO, len(pos) - 2))
        leak.append(float(np.mean(lv[pos][g] != lv[pos][:, None])))
        sub = df.iloc[pos].reset_index(drop=True)
        alone = analyze_similarity(sub, "cum")
        _, s_alone = analyze_concordance(
            alone, {}, e_all[pos], n_all_[pos], np.random.default_rng(11),
            n_perm=49, k_geo=min(K_GEO, len(pos) - 2))
        _, s_scoped = concordance_levels(
            {level: res}, {}, e_all, n_all_, seed=11, n_perm=49,
            k_geo=min(K_GEO, len(pos) - 2))
        agree.append(abs(s_alone["frac_coherent_q05"]
                         - s_scoped[level]["frac_coherent_q05"]))
    return {"pooled_level_R2": float(R2), "pooled_level_F": float(F),
            "pooled_geo_neighbour_leak": pooled_leak,
            "pooled_embed1_level_rho": float(pooled_embed_rho),
            "pooled_erank_median_r6": float(
                np.median(df["erank"].to_numpy()[lv == "h3_r6"])),
            "pooled_erank_median_r7": float(
                np.median(df["erank"].to_numpy()[lv == "h3_r7"])),
            "scoped_geo_neighbour_leak": float(max(leak)),
            "scoped_vs_standalone_max_absdiff": float(max(agree)),
            "levels": sorted(set(lv.tolist()))}


def _novelty_semantics_check(params):
    """NOVELTY-SEMANTICS ARM (2026-08-04). One planted field, one similarity
    computation, three novelty questions:
      (i)  does frac_novel move when PURE-NOISE schemes are added? (it must not
           — the max of S standardised scores has an S-dependent null location,
           and a fixed floor made the headline a function of S: measured
           0.160/0.150/0.145/0.100 for +0/1/3/7 noise schemes before the fix);
      (ii) is a unit that NO scheme labels ever reported as novel? (it must not
           be — measured 83% of unlabelled-but-coherent units flagged NOVEL,
           mean novelty_score 1.85 vs 0.54, before the fix);
      (iii) is novelty_score NaN there, and are those units counted separately?"""
    p = params
    field = _battery_field("planted", params, seed_shift=0)
    df = profiles_from_blocks(field["blocks"], p["n_match"])
    U = len(df)
    truth = np.asarray(field["schemes"]["truth"], np.int64)
    ybands = np.asarray(field["schemes"]["ybands"], np.int64)
    nrng = np.random.default_rng(p["seed"] + 5309)
    noise = [nrng.integers(0, 3, U).astype(np.int64) for _ in range(7)]
    out = {"n_units": int(U)}
    for kind in REPRESENTATIONS:
        levels_res = analyze_levels(df, kind, seed=p["seed"] + 7919)
        fr = {}
        for n_extra in (0, 1, 3, 7):
            sch = {"truth": truth}
            for i in range(n_extra):
                sch[f"noise{i}"] = noise[i]
            _, per_level = concordance_levels(
                levels_res, sch, field["east"], field["north"],
                seed=p["seed"] + 7919, n_perm=p["n_perm"],
                permanova_cap=min(PERMANOVA_UNIT_CAP, U), n_rows=U)
            fr[n_extra] = float(per_level["grid"]["frac_novel"])
        strip = np.zeros(U, bool)
        strip[::7] = True
        sch = {"truth": truth.copy(), "ybands": ybands.copy()}
        for s in sch:
            sch[s][strip] = -1
        units, per_level = concordance_levels(
            levels_res, sch, field["east"], field["north"],
            seed=p["seed"] + 7919, n_perm=p["n_perm"],
            permanova_cap=min(PERMANOVA_UNIT_CAP, U), n_rows=U)
        nf = units["novel_flag"].to_numpy(bool)
        ns = units["novelty_score"].to_numpy(np.float64)
        coh = units["coherence_q"].to_numpy(np.float64) <= ALPHA_Q
        out[kind] = {
            "frac_novel_by_extra_noise_schemes": fr,
            "frac_novel_spread": float(max(fr.values()) - min(fr.values())),
            "n_unlabelled": int(strip.sum()),
            "n_unlabelled_and_coherent": int((strip & coh).sum()),
            "frac_unlabelled_flagged_novel": float(np.mean(nf[strip])),
            "frac_labelled_flagged_novel": float(np.mean(nf[~strip])),
            "unlabelled_novelty_score_is_nan": bool(
                np.all(~np.isfinite(ns[strip]))),
            "n_units_unlabelled_reported": int(
                per_level["grid"]["n_units_unlabelled"]),
        }
    return out


def _torus_support_check(params):
    """TORUS-NULL SUPPORT CHECK (2026-08-04). Two things at once.

    (1) The null must be a BIJECTION with an EXACTLY preserved label marginal.
        Nearest-source snapping was not: it re-used 171 of 200 sources on a
        regular lattice, which duplicated labels, clumped them and biased the
        null (mean class contrast -0.017 +- 0.013 for an i.i.d. label field
        whose expectation is 0) — enough to admit 10% of PURE-NOISE schemes.
    (2) The wrap is still into the BOUNDING BOX, so over a non-convex outline
        (Switzerland's is emphatically non-convex) the assignment has to travel
        much further. That distortion must be MEASURED and reported, not assumed
        absent: the displacement diagnostic must separate an L-shaped support
        from a filled square."""
    rng = np.random.default_rng(params["seed"] + 6142)
    g = 24
    xs, ys = np.meshgrid(np.arange(g), np.arange(g))
    xs, ys = xs.ravel().astype(float), ys.ravel().astype(float)
    keep_L = ~((xs > g * 0.45) & (ys > g * 0.45))       # an L-shaped territory
    out = {}
    for name, m in (("square", np.ones_like(keep_L)), ("L_shaped", keep_L)):
        e = 2_400_000.0 + xs[m] * 1000.0
        n = 1_000_000.0 + ys[m] * 1000.0
        maps, diag = torus_shift_maps(e, n, 49, np.random.default_rng(
            rng.integers(1 << 30)), return_diag=True)
        codes = np.random.default_rng(7).integers(0, 4, len(e)).astype(np.int64)
        diag.update(label_marginal_tv(codes, maps))
        diag["is_bijection_all_draws"] = bool(
            all(len(np.unique(maps[b])) == len(e) for b in range(maps.shape[0])))
        out[name] = diag
    sq, L = out["square"], out["L_shaped"]
    out["marginal_preserved_exactly"] = bool(
        max(sq["label_marginal_tv_max"], L["label_marginal_tv_max"]) == 0.0
        and sq["is_bijection_all_draws"] and L["is_bijection_all_draws"])
    # the MAX displacement is set by the row-wrap seam on both supports and does
    # not discriminate; the bulk of the displacement distribution does.
    out["separates"] = bool(
        L["snap_over_spacing_p95"] >= 2.0 * max(sq["snap_over_spacing_p95"], 1e-9)
        and L["frac_snapped_beyond_spacing"]
        >= 2.0 * max(sq["frac_snapped_beyond_spacing"], 1e-9))
    return out


def _verdict_gate_check(params):
    """FUNCTIONAL test of the verdict gate: an uncertified CONFIGURATION must be
    refused even when the battery itself passed. Before 2026-08-04 the gate read
    only `certified` + fingerprints + scale, so a run at another n_match / p /
    rows_per_capture, or with the ungated `logeig` representation, or on an
    unregistered level, still printed a CERTIFIED verdict."""
    rep = {"params": {"scale": "full", "n_match": params["n_match"],
                      "p": params["p"],
                      "rows_per_capture": params.get("rows_per_capture",
                                                     ROWS_PER_CAPTURE)}}
    ok_meta = {"n_match": params["n_match"], "p_resid": params["p"],
               "rows_per_capture": params.get("rows_per_capture",
                                              ROWS_PER_CAPTURE),
               "exploratory_levels": False}
    a_ok, _ = _verdict_allowed(True, rep, ok_meta, list(REPRESENTATIONS))
    a_n, _ = _verdict_allowed(True, rep, dict(ok_meta, n_match=params["n_match"] * 2),
                              list(REPRESENTATIONS))
    a_p, _ = _verdict_allowed(True, rep, dict(ok_meta, p_resid=params["p"] + 8),
                              list(REPRESENTATIONS))
    a_c, _ = _verdict_allowed(True, rep, dict(ok_meta, rows_per_capture=99),
                              list(REPRESENTATIONS))
    a_r, _ = _verdict_allowed(True, rep, ok_meta, ["logeig"])
    a_x, _ = _verdict_allowed(True, rep, dict(ok_meta, exploratory_levels=True,
                                              unregistered_levels=["h3_r7"]),
                              list(REPRESENTATIONS))
    a_f, _ = _verdict_allowed(False, rep, ok_meta, list(REPRESENTATIONS))
    return {"matching_regime_allowed": bool(a_ok),
            "refuses_other_n_match": not a_n, "refuses_other_p": not a_p,
            "refuses_other_rows_per_capture": not a_c,
            "refuses_ungated_representation": not a_r,
            "refuses_exploratory_levels": not a_x,
            "refuses_failed_battery": not a_f,
            "gated_representations": list(REPRESENTATIONS),
            "cli_representations": list(REPR_ALL)}


def _fingerprint_coverage_check():
    """Every VERDICT-RELEVANT constant must be inside the estimator fingerprint,
    so that editing it stales the certification instead of silently changing the
    novelty table (mutation-verified 2026-08-04: ALPHA_Q, PERMANOVA_UNIT_CAP,
    EMBED_DIMS, MIN_LABELED_NEIGHBORS, ELEV_BAND_EDGES and EIG_FLOOR all moved
    results while BOTH fingerprints stayed put)."""
    base = _estimator_fingerprint()
    mutations = {"ALPHA_Q": 0.40, "PERMANOVA_UNIT_CAP": 10, "EMBED_DIMS": 1,
                 "MIN_LABELED_NEIGHBORS": 999, "ELEV_BAND_EDGES": (100.0,),
                 "EIG_FLOOR": 1e-2, "N_EIG": 8, "K_GEO": 3,
                 "ROWS_PER_CAPTURE": 7, "CAPTURE_CELL_M": 1.0,
                 "N_MATCH_DEFAULT": 250, "LEVELS_DEFAULT": ("h3_r4",),
                 "PROFILE_VAR_KEEP": 0.5, "Z_UNEXPLAINED": 0.1}
    missed = []
    g = globals()
    for name, val in mutations.items():
        old = g[name]
        g[name] = val
        try:
            if _estimator_fingerprint() == base:
                missed.append(name)
        finally:
            g[name] = old
    fn_missing = [n for n in ("_fdr", "build_schemes", "stage_profiles",
                              "_dominant_by_unit", "_point_sidecar_labels",
                              "query_surface", "capture_stratified_draw",
                              "analyze_levels", "concordance_levels",
                              "_verdict_allowed")
                  if n not in _ESTIMATOR_FUNC_NAMES]
    return {"constants_outside_fingerprint": missed,
            "functions_outside_fingerprint": fn_missing,
            "n_constants_tested": len(mutations),
            "fingerprint_stable_when_untouched": bool(
                _estimator_fingerprint() == base)}


def _streaming_and_drop_check(params):
    """(1) profiles_from_blocks must STREAM: it is fed a generator that RECYCLES
    one buffer, so a buffering implementation would emit U identical profiles.
    (2) a unit with a degenerate log-log fit must be DROPPED and counted, never
    'retained, flagged by NaN' — a single NaN alpha among 200 units killed the
    next stage with a message naming neither the unit nor the cause."""
    p = params
    rng = np.random.default_rng(p["seed"] + 4711)
    n, dim, U = max(64, p["n_match"] // 4), int(p["p"]), 12
    buf = np.empty((n, dim), np.float64)

    def _gen():
        for u in range(U):
            buf[:] = _gen_unit_block(4.0 + u, n, dim, p["beta"], p["width"],
                                     p["noise_sigma"], rng)
            yield ("grid", f"u{u:03d}", buf, {})     # SAME object every time

    df = profiles_from_blocks(_gen(), n)
    distinct = int(np.unique(np.round(df["erank"].to_numpy(), 6)).size)
    # degenerate unit: a rank-3 block cannot support the 4-point log-log fit
    rank3 = (rng.standard_normal((n, 3)) @ rng.standard_normal((3, dim)))
    good = [("grid", f"g{i}", _gen_unit_block(8.0, n, dim, p["beta"], p["width"],
                                              p["noise_sigma"], rng), {})
            for i in range(6)]
    mixed = list(good) + [("grid", "degenerate", rank3, {})]
    df2 = profiles_from_blocks(mixed, n)
    return {"n_units_streamed": int(len(df)),
            "n_distinct_erank": distinct,
            "streams_one_block_at_a_time": bool(distinct == U),
            "n_in": len(mixed), "n_out": int(len(df2)),
            "dropped": [list(t) for t in df2.attrs["dropped"]],
            "degenerate_dropped": bool(
                len(df2) == len(mixed) - 1
                and ["grid", "degenerate"] in [list(t)
                                               for t in df2.attrs["dropped"]]),
            "all_finite": bool(np.isfinite(
                df2[["alpha", "curv", "log_erank"]].to_numpy()).all())}


_BATTERY_FUNC_NAMES = ("_planted_dim", "_gen_unit_block", "_gen_burst_unit_block",
                       "_battery_field", "_battery_run", "_powerlaw_alpha_check",
                       "_matched_n_checks", "_projection_check",
                       "_capture_burst_check", "_cross_level_check",
                       "_novelty_semantics_check", "_torus_support_check",
                       "_verdict_gate_check", "_fingerprint_coverage_check",
                       "_streaming_and_drop_check",
                       "_cert_checks", "_permanova_torus")


_ESTIMATOR_CONST_NAMES = (
    "N_EIG", "CUM_RANKS", "FIT_LO", "FIT_HI", "K_PROFILE", "K_GEO",
    "TORUS_MIN_FRAC", "TORUS_MAX_FRAC", "EXPLAINED_Z_SAT", "PROFILE_VAR_KEEP",
    "Z_UNEXPLAINED",
    # every constant below is VERDICT-RELEVANT and was outside both fingerprints
    # until 2026-08-04 (mutation-verified: ALPHA_Q 0.05->0.40 changed the novelty
    # table while certification_status() still reported CERTIFIED).
    "ALPHA_Q", "PERMANOVA_UNIT_CAP", "EMBED_DIMS", "MIN_LABELED_NEIGHBORS",
    "ELEV_BAND_EDGES", "EIG_FLOOR", "N_PERM_DEFAULT", "PROFILE_RANK_CAP",
    "N_MATCH_DEFAULT", "LEVELS_DEFAULT", "SCHEMES_DEFAULT", "REPRESENTATIONS",
    "ROWS_PER_CAPTURE", "CAPTURE_CELL_M", "CAPTURE_KEY_COLUMNS",
)


def _estimator_fingerprint():
    h = hashlib.sha1()
    for name in _ESTIMATOR_FUNC_NAMES:
        h.update(inspect.getsource(globals()[name]).encode())
    h.update(repr(tuple((n, globals()[n]) for n in _ESTIMATOR_CONST_NAMES))
             .encode())
    return h.hexdigest()


def _battery_fingerprint():
    h = hashlib.sha1(_estimator_fingerprint().encode())
    for name in _BATTERY_FUNC_NAMES:
        h.update(inspect.getsource(globals()[name]).encode())
    h.update(repr(sorted(CERT_TOL.items())).encode())
    return h.hexdigest()


def _atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=_jsonable)
    os.replace(tmp, path)


def _atomic_text(path, text):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serialisable: {type(o)}")


def _cert_checks(stats):
    T = CERT_TOL
    rows = []
    pl = stats["planted_both"]
    const = stats["constant_both"]
    teeth = stats["planted_teeth"]

    pw = stats["powerlaw"]
    rows.append(_row(
        "shape_summary_recovers_a_pure_power_law",
        "PASS" if (pw["max_abs_err"] <= T["powerlaw_alpha_max_abs_err"]
                   and pw["max_abs_curv"] <= T["powerlaw_max_abs_curv"]
                   and pw["erank_monotone_decreasing"]) else "FAIL",
        f"max|alpha_hat-alpha|={pw['max_abs_err']:.3f} over {pw['alphas']}, "
        f"max|curv|={pw['max_abs_curv']:.3f}, "
        f"erank monotone={pw['erank_monotone_decreasing']}",
        f"|err| <= {T['powerlaw_alpha_max_abs_err']}, |curv| <= "
        f"{T['powerlaw_max_abs_curv']} (RATE channel as a known-answer estimator)"))
    for kind in REPRESENTATIONS:
        s = pl[kind]
        rows.append(_row(
            f"{kind}_recovers_planted_ordering",
            "PASS" if (s["spearman_erank_vs_planted"] >= T["order_spearman_erank_min"]
                       and abs(s["spearman_alpha_vs_planted"])
                       >= T["order_spearman_alpha_abs_min"]) else "FAIL",
            f"spearman(erank)={s['spearman_erank_vs_planted']:.3f}, "
            f"spearman(alpha)={s['spearman_alpha_vs_planted']:+.3f}",
            f"erank rho >= {T['order_spearman_erank_min']}, |alpha rho| >= "
            f"{T['order_spearman_alpha_abs_min']} (informative; sign measured)"))
        lo, mid, hi = (s["erank_median_low"], s["erank_median_mid"],
                       s["erank_median_high"])
        ok = (mid > lo * (1 + T["region_median_margin"])
              and hi > mid * (1 + T["region_median_margin"]))
        rows.append(_row(f"{kind}_region_medians_ordered",
                         "PASS" if ok else "FAIL",
                         f"low={lo:.2f} < ramp={mid:.2f} < high={hi:.2f}",
                         f"strictly increasing with >= "
                         f"{T['region_median_margin']:.0%} margin"))
        rows.append(_row(
            f"{kind}_planted_field_is_coherent", "PASS"
            if s["frac_coherent"] >= T["planted_coherent_frac_min"] else "FAIL",
            f"frac_coherent={s['frac_coherent']:.2f}",
            f">= {T['planted_coherent_frac_min']}"))
        tr = s["schemes"]["truth"]
        wr = s["schemes"]["ybands"]
        ok = (tr["permanova_R2"] is not None
              and tr["permanova_R2"] >= T["planted_truth_r2_min"]
              and tr["permanova_p_torus"] is not None
              and tr["permanova_p_torus"] <= T["planted_truth_p_max"])
        rows.append(_row(f"{kind}_true_scheme_recovered", "PASS" if ok else "FAIL",
                         f"R2={tr['permanova_R2']}, p_torus={tr['permanova_p_torus']}",
                         f"R2 >= {T['planted_truth_r2_min']} and p <= "
                         f"{T['planted_truth_p_max']} (validity direction)"))
        ok = (wr["permanova_R2"] is not None and tr["permanova_R2"]
              and wr["permanova_R2"] <= T["planted_wrong_r2_ratio_max"]
              * tr["permanova_R2"])
        rows.append(_row(f"{kind}_orthogonal_scheme_not_recovered",
                         "PASS" if ok else "FAIL",
                         f"R2(ybands)={wr['permanova_R2']} vs R2(truth)="
                         f"{tr['permanova_R2']}",
                         f"<= {T['planted_wrong_r2_ratio_max']} x the true scheme"))
        ok = (s["frac_explained"] >= T["planted_explained_frac_min"]
              and s["frac_novel"] <= T["planted_novel_frac_max"])
        rows.append(_row(f"{kind}_truth_present_explains_the_field",
                         "PASS" if ok else "FAIL",
                         f"frac_explained(>={Z_UNEXPLAINED}sigma)="
                         f"{s['frac_explained']:.2f} "
                         f"(q<=.05: {s['frac_explained_q05']:.2f}), "
                         f"frac_novel={s['frac_novel']:.2f}",
                         f"explained >= {T['planted_explained_frac_min']}, "
                         f"novel <= {T['planted_novel_frac_max']} — the FALSE-novel "
                         f"rate with the true scheme present"))
        t = teeth[kind]
        rows.append(_row(
            f"{kind}_novelty_fires_when_schemes_miss",
            "PASS" if t["frac_novel"] >= T["teeth_novel_frac_min"] else "FAIL",
            f"frac_novel={t['frac_novel']:.2f} (only the orthogonal scheme offered)",
            f">= {T['teeth_novel_frac_min']} — the novelty statistic must have TEETH"))
        c = const[kind]
        ok = (c["frac_coherent"] <= T["const_coherent_frac_max"]
              and c["frac_novel"] <= T["const_novel_frac_max"])
        rows.append(_row(
            f"{kind}_constant_field_has_no_spurious_regions",
            "PASS" if ok else "FAIL",
            f"frac_coherent={c['frac_coherent']:.3f}, "
            f"frac_novel={c['frac_novel']:.3f}",
            f"coherent <= {T['const_coherent_frac_max']}, novel <= "
            f"{T['const_novel_frac_max']}"))
        # per-scheme ratio (NOT max R2 vs max chance across different schemes):
        # each scheme is compared to ITS OWN chance level.
        ratios = {s_: c["schemes"][s_].get("permanova_R2_over_chance")
                  for s_ in c["schemes"]}
        rr = [v for v in ratios.values() if v is not None]
        ok = bool(rr) and max(rr) <= T["const_r2_chance_mult_max"]
        ratio_txt = {k_: (round(v_, 2) if v_ is not None else None)
                     for k_, v_ in ratios.items()}
        rows.append(_row(
            f"{kind}_constant_field_scheme_R2_at_chance",
            "PASS" if ok else "FAIL",
            f"max R2/chance={max(rr):.2f} ({ratio_txt})" if rr
            else f"max R2/chance=None ({ratio_txt})",
            f"every scheme <= {T['const_r2_chance_mult_max']} x its OWN chance "
            f"level (a-1)/(n-1)"))
        # RANKING must be chance-corrected: raw R^2 grows with the class count,
        # so on a signal-free field it names the finest scheme as the best
        # explanation of the field.
        raw_top = c["ranking_raw_R2"][0] if c["ranking_raw_R2"] else None
        r_truth = ratios.get("truth")
        r_fine = ratios.get("fine_noise")
        hazard = (c["schemes"].get("fine_noise", {}).get("permanova_R2") or -1) > \
                 (c["schemes"].get("truth", {}).get("permanova_R2") or -1)
        contained = (r_truth is not None and r_fine is not None
                     and max(r_fine / max(r_truth, 1e-9),
                             r_truth / max(r_fine, 1e-9))
                     <= T["rank_chance_ratio_tol"])
        rows.append(_row(
            f"{kind}_class_count_inflates_raw_R2_but_not_the_ranking",
            "PASS" if (hazard and contained) else "FAIL",
            f"constant field: raw R2 top={raw_top} "
            f"(fine_noise {c['schemes'].get('fine_noise', {}).get('permanova_R2')} "
            f"vs truth {c['schemes'].get('truth', {}).get('permanova_R2')}); "
            f"chance-corrected R2/chance fine={r_fine} truth={r_truth}",
            f"the 40-class noise scheme must OUT-RANK the true scheme on RAW R2 "
            f"(the hazard is real) while both chance-corrected ratios stay "
            f"within {T['rank_chance_ratio_tol']}x of each other"))
        pr_rank = pl[kind]["ranking_chance_corrected"]
        rows.append(_row(
            f"{kind}_chance_corrected_ranking_picks_the_true_scheme",
            "PASS" if (pr_rank and pr_rank[0] == "truth") else "FAIL",
            f"planted field ranking (R2/chance): {pr_rank}",
            "the TRUE scheme ranks first — the verdict names the best "
            "explanation from this ranking, never from raw R2"))
        # the planted dim is CONSTANT here (rho undefined) -> regress on the
        # geographic axis instead, so "no spurious gradient" stays testable
        gx = c["spearman_erank_vs_x"]
        ok = abs(gx) <= T["const_order_spearman_abs_max"] if np.isfinite(gx) else False
        rows.append(_row(f"{kind}_constant_field_reads_no_gradient",
                         "PASS" if ok else "FAIL",
                         f"|spearman(erank, easting)|={abs(gx):.3f}",
                         f"<= {T['const_order_spearman_abs_max']}"))

    # ---- novelty semantics (scheme count / unlabelled units) ----------------
    ns = stats["novelty_semantics"]
    for kind in REPRESENTATIONS:
        s = ns[kind]
        ok = s["frac_novel_spread"] <= T["novel_frac_scheme_count_spread_max"]
        rows.append(_row(
            f"{kind}_novelty_is_invariant_to_scheme_count",
            "PASS" if ok else "FAIL",
            f"frac_novel by +N PURE-NOISE schemes: "
            f"{ {k_: round(v_, 3) for k_, v_ in s['frac_novel_by_extra_noise_schemes'].items()} }"
            f" (spread {s['frac_novel_spread']:.3f})",
            f"spread <= {T['novel_frac_scheme_count_spread_max']} — schemes "
            f"carrying ZERO information must not move the headline"))
        ok = (s["frac_unlabelled_flagged_novel"] <= T["unlabelled_novel_frac_max"]
              and s["unlabelled_novelty_score_is_nan"]
              and s["n_units_unlabelled_reported"] == s["n_unlabelled"])
        rows.append(_row(
            f"{kind}_unlabelled_units_are_never_novel",
            "PASS" if ok else "FAIL",
            f"{s['n_unlabelled']} unlabelled ({s['n_unlabelled_and_coherent']} "
            f"of them coherent) -> flagged novel "
            f"{s['frac_unlabelled_flagged_novel']:.0%} vs labelled "
            f"{s['frac_labelled_flagged_novel']:.0%}; novelty_score all NaN="
            f"{s['unlabelled_novelty_score_is_nan']}; counted="
            f"{s['n_units_unlabelled_reported']}",
            f"<= {T['unlabelled_novel_frac_max']:.0%} — 'no scheme has data "
            f"here' is NOT 'the field organises differently here'"))

    # ---- capture structure ---------------------------------------------------
    cb = stats["capture_burst"]
    rows.append(_row(
        "capture_burst_arm_has_teeth",
        "PASS" if (np.isfinite(cb["rho_uniform_all"])
                   and abs(cb["rho_uniform_all"]) >= T["burst_uniform_rho_min"]
                   and cb["rel_gap_uniform_full"]
                   >= T["burst_uniform_rel_gap_min"]) else "FAIL",
        f"pre-fix UNIFORM draw over the realistic capture range: "
        f"rho(erank, n_captures)={cb['rho_uniform_all']:+.3f}, relative erank "
        f"gap (low vs high capture tertile)={cb['rel_gap_uniform_full']:.3f} "
        f"(erank {[round(x, 2) for x in cb['erank_uniform_full_lo_hi']]})",
        f"|rho| >= {T['burst_uniform_rho_min']} AND gap >= "
        f"{T['burst_uniform_rel_gap_min']} — the arm must plant a DETECTABLE "
        f"capture confound at CONSTANT planted d, matched n and matched p, "
        f"else the negative result below is vacuous"))
    rows.append(_row(
        "capture_stratified_draw_removes_the_capture_gradient",
        "PASS" if (np.isfinite(cb["rel_gap_stratified_eligible"])
                   and cb["rel_gap_stratified_eligible"]
                   <= T["burst_stratified_rel_gap_max"]) else "FAIL",
        f"registered draw (rows_per_capture={ROWS_PER_CAPTURE}) on the cells "
        f"that clear the floor: relative erank gap="
        f"{cb['rel_gap_stratified_eligible']:.3f} "
        f"(rho={cb['rho_stratified_eligible']:+.3f}; erank "
        f"{[round(x, 2) for x in cb['erank_stratified_eligible_lo_hi']]}); the "
        f"uniform draw on the SAME cells reads "
        f"{cb['rel_gap_uniform_eligible']:.3f}",
        f"gap <= {T['burst_stratified_rel_gap_max']} — under-covered cells are "
        f"EXCLUDED (row below) and the survivors carry no residual "
        f"capture-count gradient"))
    rows.append(_row(
        "capture_floor_excludes_under_covered_units",
        "PASS" if (cb["n_excluded_by_capture_floor"] >= T["burst_min_excluded"]
                   and cb["floor_refuses_under_covered"]
                   and cb["all_eligible_units_clear_the_floor"]) else "FAIL",
        f"{cb['n_excluded_by_capture_floor']}/{cb['n_units_full_range']} cells "
        f"of the full range excluded; a cell with n_match/2 captures refused="
        f"{cb['floor_refuses_under_covered']}; every cell of the eligible "
        f"family passes={cb['all_eligible_units_clear_the_floor']}",
        "a unit that cannot fill n_match from distinct captures is EXCLUDED "
        "and counted, never compared at lower capture diversity"))

    # ---- cross-level scoping -------------------------------------------------
    cl = stats["cross_level"]
    rows.append(_row(
        "cross_level_pooling_is_detectable",
        "PASS" if cl["pooled_level_R2"] >= T["pooled_level_r2_min"] else "FAIL",
        f"nested lattice pooled into ONE metric space: PERMANOVA of LEVEL "
        f"R2={cl['pooled_level_R2']:.3f} F={cl['pooled_level_F']:.1f}, "
        f"|rho(embed1, level)|={cl['pooled_embed1_level_rho']:.2f}, "
        f"geo-neighbour leak={cl['pooled_geo_neighbour_leak']:.3f}, erank "
        f"median r6={cl['pooled_erank_median_r6']:.2f} vs "
        f"r7={cl['pooled_erank_median_r7']:.2f}",
        f"R2 >= {T['pooled_level_r2_min']} — TEETH: pooling levels must be a "
        f"detectable defect, else the scoping gate below proves nothing"))
    rows.append(_row(
        "analysis_is_scoped_to_one_level",
        "PASS" if (cl["scoped_geo_neighbour_leak"] <= T["scoped_level_leak_max"]
                   and cl["scoped_vs_standalone_max_absdiff"]
                   <= T["scoped_frac_coherent_tol"]) else "FAIL",
        f"scoped path: cross-level geographic neighbours="
        f"{cl['scoped_geo_neighbour_leak']:.3f}, |scoped - standalone| "
        f"frac_coherent={cl['scoped_vs_standalone_max_absdiff']:.2e} "
        f"(levels {cl['levels']})",
        f"leak <= {T['scoped_level_leak_max']} and scoped == standalone within "
        f"{T['scoped_frac_coherent_tol']:.0e}"))

    # ---- null diagnostics, gate plumbing, fingerprints, streaming -----------
    ts = stats["torus_support"]
    rows.append(_row(
        "torus_null_is_a_marginal_preserving_bijection",
        "PASS" if ts["marginal_preserved_exactly"] else "FAIL",
        f"bijection on every draw: square="
        f"{ts['square']['is_bijection_all_draws']}, L-shaped="
        f"{ts['L_shaped']['is_bijection_all_draws']}; label-marginal TV max="
        f"{max(ts['square']['label_marginal_tv_max'], ts['L_shaped']['label_marginal_tv_max'])}",
        "the null claims to preserve the label marginal — nearest-source "
        "snapping did not (171 of 200 sources re-used), which biased it enough "
        "to admit 10% of pure-noise schemes"))
    rows.append(_row(
        "torus_null_displacement_diagnostic_separates_supports",
        "PASS" if ts["separates"] else "FAIL",
        f"displacement / median spacing p95: square="
        f"{ts['square']['snap_over_spacing_p95']:.2f}, L-shaped="
        f"{ts['L_shaped']['snap_over_spacing_p95']:.2f}; frac beyond spacing "
        f"{ts['square']['frac_snapped_beyond_spacing']:.3f} vs "
        f"{ts['L_shaped']['frac_snapped_beyond_spacing']:.3f}",
        "the wrap is into the BOUNDING BOX: on a non-convex support the "
        "assignment must travel >=2x further (p95 AND fraction beyond the local "
        "spacing), so the distortion is measured and reported per run in "
        "torus_null_diagnostics"))
    vg = stats["verdict_gate"]
    need = ("matching_regime_allowed", "refuses_other_n_match",
            "refuses_other_p", "refuses_other_rows_per_capture",
            "refuses_ungated_representation", "refuses_exploratory_levels",
            "refuses_failed_battery")
    rows.append(_row(
        "verdict_gate_refuses_uncertified_configurations",
        "PASS" if all(vg[k] for k in need) else "FAIL",
        "; ".join(f"{k}={vg[k]}" for k in need)
        + f" (gated {vg['gated_representations']} of CLI "
          f"{vg['cli_representations']})",
        "certification licenses a REGIME (n_match, p, rows_per_capture, "
        "representations, registered levels) — not a module name"))
    fc = stats["fingerprints"]
    rows.append(_row(
        "verdict_relevant_constants_are_fingerprinted",
        "PASS" if (not fc["constants_outside_fingerprint"]
                   and not fc["functions_outside_fingerprint"]
                   and fc["fingerprint_stable_when_untouched"]) else "FAIL",
        f"{fc['n_constants_tested']} constants mutated; outside the "
        f"fingerprint: {fc['constants_outside_fingerprint']}; functions "
        f"missing: {fc['functions_outside_fingerprint']}",
        "editing a verdict-relevant constant must STALE the certification, "
        "never silently change the novelty table"))
    sd = stats["streaming"]
    rows.append(_row(
        "profiles_stream_and_drop_degenerate_units",
        "PASS" if (sd["streams_one_block_at_a_time"]
                   and sd["degenerate_dropped"] and sd["all_finite"]) else "FAIL",
        f"{sd['n_units_streamed']} blocks from a buffer-RECYCLING generator -> "
        f"{sd['n_distinct_erank']} distinct profiles; degenerate unit "
        f"{sd['n_in']}->{sd['n_out']} rows, dropped={sd['dropped']}",
        "blocks are reduced one at a time (a materialised list is 48 GB at "
        "U=100k) and a non-finite shape summary is dropped+counted here, not "
        "raised two stages later"))

    mn = stats["matched_n"]
    rows.append(_row("matched_n_guard_refuses_mixed_n",
                     "PASS" if mn["mixed_n_raises"] else "FAIL",
                     f"raised={mn['mixed_n_raises']}",
                     "a block at the wrong n must raise, never be compared"))
    rows.append(_row("matched_n_matters", "INFO",
                     f"erank {mn['erank_at_n']:.2f} at n vs "
                     f"{mn['erank_at_n_over_4']:.2f} at n/4 "
                     f"(shift {mn['erank_shift']:+.2f})",
                     "identical population, different n -> different spectrum; "
                     "this is why matched-n is a contract, not a preference"))
    pj = stats["projection"]
    rows.append(_row("frame_projection_path",
                     "PASS" if (pj["shape_ok"] and pj["max_absdiff"] < 1e-4)
                     else "FAIL",
                     f"shape_ok={pj['shape_ok']}, max|d|={pj['max_absdiff']:.2e}",
                     "project_block == naive (X-mean)@comps.T with the c_G "
                     "common-mode dims dropped"))
    rows.append(_row(
        "alpha_sign_vs_local_dimension", "INFO",
        "; ".join(f"{k}: rho(alpha, planted d)="
                  f"{pl[k]['spearman_alpha_vs_planted']:+.3f}"
                  for k in REPRESENTATIONS),
        "MEASURED, not assumed: with a noise floor inside the fit window a "
        "later spectral cutoff leaves MORE of the window decaying, so alpha can "
        "rise with local dimension. Read alpha as RATE and erank as MAGNITUDE; "
        "never quote alpha alone as 'dimension'."))
    rows.append(_row("representation_comparison", "INFO",
                     "; ".join(
                         f"{k}: rho(erank)={pl[k]['spearman_erank_vs_planted']:.3f}, "
                         f"R2(truth)={pl[k]['schemes']['truth']['permanova_R2']}"
                         for k in REPRESENTATIONS),
                     "raw decay curve vs low-parameter shape summary, side by "
                     "side (user decision 2026-08-04) — never a promotion"))
    return rows


def run_certify(out_dir=None, scale="full", seed=None, force=False,
                n_match=None, p=None, rows_per_capture=None):
    """Known-answer battery. Writes local_spectrum_certification.{json,md}
    (+ marker when certified) and returns the report dict. Idempotent: an
    existing report with the current fingerprints + params is not recomputed.

    n_match / p / rows_per_capture override the REGIME the battery scores. The
    verdict gate compares them to the run's meta, so certify at the operating
    point you intend to publish (`--n-match <rung> --p <r_prof - c_G>`)."""
    out_dir = out_dir or _cert_dir()
    os.makedirs(out_dir, exist_ok=True)
    params = dict(CERT_PARAMS_FULL if scale == "full" else CERT_PARAMS_TINY)
    if seed is not None:
        params["seed"] = int(seed)
    if n_match is not None:
        params["n_match"] = int(n_match)
    if p is not None:
        params["p"] = int(p)
    if rows_per_capture is not None:
        params["rows_per_capture"] = int(rows_per_capture)
    # JSON round-trip BEFORE comparing/writing: tuples (grid) come back as lists,
    # so a raw dict compare never matches a re-read report and the idempotent
    # skip silently recomputes every time.
    params = json.loads(json.dumps(params, default=_jsonable))
    fp, bfp = _estimator_fingerprint(), _battery_fingerprint()
    rp = os.path.join(out_dir, CERT_REPORT_NAME)
    if os.path.exists(rp) and not force:
        try:
            prev = json.load(open(rp))
        except (json.JSONDecodeError, OSError):
            prev = None
        if (prev and prev.get("estimator_fingerprint") == fp
                and prev.get("battery_fingerprint") == bfp
                and prev.get("params") == params):
            print(f"[s21ls] SKIP (exists, fingerprint match): {rp} "
                  f"(certified={prev.get('certified')})")
            return prev
    t0 = time.time()
    gx, gy = params["grid"]
    print(f"[s21ls] certification battery ({scale}: {gx}x{gy}={gx * gy} units, "
          f"n_match={params['n_match']}, p={params['p']}, "
          f"d {params['d_lo']}->{params['d_hi']} / const {params['d_const']}, "
          f"B={params['n_perm']})")
    stats = {}
    stats["planted_both"] = _battery_run("planted", params,
                                         ("truth", "ybands", "fine_noise"))
    print(f"[s21ls]   planted (truth+ybands+fine_noise): "
          + "; ".join(f"{k} novel={stats['planted_both'][k]['frac_novel']:.2f} "
                      f"rho={stats['planted_both'][k]['spearman_erank_vs_planted']:.2f}"
                      for k in REPRESENTATIONS))
    stats["planted_teeth"] = _battery_run("planted", params, ("ybands",),
                                          seed_shift=0)
    print(f"[s21ls]   planted (orthogonal scheme only): "
          + "; ".join(f"{k} novel={stats['planted_teeth'][k]['frac_novel']:.2f}"
                      for k in REPRESENTATIONS))
    stats["constant_both"] = _battery_run("constant", params,
                                          ("truth", "ybands", "fine_noise"),
                                          seed_shift=101)
    print(f"[s21ls]   constant (null field): "
          + "; ".join(f"{k} coherent={stats['constant_both'][k]['frac_coherent']:.3f} "
                      f"novel={stats['constant_both'][k]['frac_novel']:.3f}"
                      for k in REPRESENTATIONS))
    stats["novelty_semantics"] = _novelty_semantics_check(params)
    print(f"[s21ls]   novelty semantics: "
          + "; ".join(f"{k} spread={stats['novelty_semantics'][k]['frac_novel_spread']:.3f} "
                      f"unlabelled_novel="
                      f"{stats['novelty_semantics'][k]['frac_unlabelled_flagged_novel']:.2f}"
                      for k in REPRESENTATIONS))
    stats["capture_burst"] = _capture_burst_check(params)
    print(f"[s21ls]   capture burst: uniform rho="
          f"{stats['capture_burst']['rho_uniform_eligible']:+.2f} vs stratified "
          f"{stats['capture_burst']['rho_stratified_eligible']:+.2f} "
          f"({stats['capture_burst']['n_excluded_by_capture_floor']} units "
          f"excluded by the capture floor)")
    stats["cross_level"] = _cross_level_check(params)
    print(f"[s21ls]   cross-level: pooled level R2="
          f"{stats['cross_level']['pooled_level_R2']:.3f}, scoped leak="
          f"{stats['cross_level']['scoped_geo_neighbour_leak']:.3f}")
    stats["torus_support"] = _torus_support_check(params)
    stats["verdict_gate"] = _verdict_gate_check(params)
    stats["fingerprints"] = _fingerprint_coverage_check()
    stats["streaming"] = _streaming_and_drop_check(params)
    stats["powerlaw"] = _powerlaw_alpha_check(params)
    stats["matched_n"] = _matched_n_checks(params)
    stats["projection"] = _projection_check(params)
    for key in ("planted_both", "planted_teeth", "constant_both"):
        stats[key].pop("planted_dim", None)          # keep the report small
    rows = _cert_checks(stats)
    certified = not any(r["status"] == "FAIL" for r in rows)
    report = {"certified": certified, "params": params,
              "estimator_fingerprint": fp, "battery_fingerprint": bfp,
              "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
              "minutes": round((time.time() - t0) / 60.0, 2),
              "stats": stats, "checks": rows,
              "tolerances": {k: (list(v) if isinstance(v, tuple) else v)
                             for k, v in CERT_TOL.items()}}
    _atomic_json(rp, report)
    md = [f"# s21 local-spectrum certification — "
          f"{'CERTIFIED' if certified else 'FAILED (instrument refuses verdicts)'}",
          "",
          f"- scale **{scale}** ({gx}x{gy} units, n_match={params['n_match']}, "
          f"p={params['p']}, rows_per_capture={params['rows_per_capture']}, "
          f"B={params['n_perm']}); estimator `{fp[:12]}`, "
          f"battery `{bfp[:12]}`",
          f"- CERTIFIED REGIME: a run at another n_match / p / "
          f"rows_per_capture, with a representation outside "
          f"{list(REPRESENTATIONS)}, or on an unregistered level gets NO "
          f"verdict from this report.", "",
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
        os.remove(marker)                     # never a stale CERTIFIED marker
    failed = [r["check"] for r in rows if r["status"] == "FAIL"]
    print(f"[s21ls] certification: "
          f"{'CERTIFIED' if certified else f'FAILED ({len(failed)} of {len(rows)} gate rows)'}"
          f" -> {rp} ({report['minutes']:.1f} min)")
    for c in failed:
        m = next(r["measured"] for r in rows if r["check"] == c)
        print(f"[s21ls]   FAILING GATE: {c} — {m}")
    return report


def certification_status():
    """(certified, message, report|None). THE gate for real-data verdicts: the
    report must exist, say certified, and match the CURRENT estimator + battery
    fingerprints. Reads the json — never the marker (marker != validated
    completion)."""
    rp = os.path.join(_cert_dir(), CERT_REPORT_NAME)
    if not os.path.exists(rp):
        return False, (f"no certification report at {rp} — run "
                       f"`python s26_local_spectrum.py certify` first"), None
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
    pm = rep.get("params", {})
    msg = (f"certified ({pm.get('scale')} scale, {rep.get('timestamp')}; regime "
           f"n_match={pm.get('n_match')}, p={pm.get('p')}, "
           f"rows_per_capture={pm.get('rows_per_capture')})")
    # the fingerprints are publicly computable, so ANY json in the cert dir that
    # carries them opens the gate: the production cert dir must be write-
    # protected. Say so when it is not (advisory, never a silent pass).
    try:
        if os.stat(rp).st_mode & 0o022:
            msg += ("  NOTE: the certification report is group/world-writable — "
                    "harden the cert dir (chmod a-w), the gate trusts any json "
                    "carrying the current fingerprints")
    except OSError:
        pass
    return True, msg, rep


def _verdict_allowed(certified, cert_rep, run_meta=None, representations=None):
    """THE verdict gate. Certification licenses a REGIME, not a module name.

    Refuses when: the battery failed / is stale; the scale is tiny on a real
    variant; the run's operating point (n_match, p_resid, rows_per_capture) is
    not the one the battery scored; a representation outside the gated set is
    requested (`logeig` is CLI-selectable and has NO gate row); or the run used
    an unregistered (exploratory) level. Before 2026-08-04 the gate checked only
    `certified` + the two fingerprints + scale, so `run --representations logeig`
    or any non-default --n-match/--rank-cap emitted a full CERTIFIED verdict for
    a configuration the battery never scored."""
    if not certified:
        return False, None
    params = (cert_rep or {}).get("params", {}) or {}
    scale = params.get("scale")
    if config.VARIANT != "synthetic" and scale != "full":
        return False, ("certification ran at TINY scale — verdict REFUSED for "
                       "real variants. Re-run `certify --scale full` before any "
                       "publication-grade use.")
    reprs = list(representations or REPRESENTATIONS)
    ungated = [r for r in reprs if r not in REPRESENTATIONS]
    if ungated:
        return False, (f"representation(s) {ungated} are NOT scored by the "
                       f"battery (gated set: {list(REPRESENTATIONS)}) — verdict "
                       f"REFUSED. They remain exported for inspection.")
    if run_meta:
        if run_meta.get("exploratory_levels"):
            return False, (
                f"levels {run_meta.get('unregistered_levels')} are NOT in "
                f"config/ws1_preregistration.yaml `levels:` — this run is "
                f"EXPLORATORY (--exploratory-levels) and gets no verdict. "
                f"Register the level (dated amendment) or run a registered one.")
        want = {"n_match": params.get("n_match"),
                "p": params.get("p"),
                "rows_per_capture": params.get("rows_per_capture")}
        got = {"n_match": run_meta.get("n_match"),
               "p": run_meta.get("p_resid"),
               "rows_per_capture": run_meta.get("rows_per_capture")}
        bad = {k: (want[k], got[k]) for k in want
               if want[k] is None or int(want[k]) != int(got[k] or -1)}
        if bad:
            return False, (
                f"UNCERTIFIED REGIME: the battery scored "
                f"{ {k: v[0] for k, v in bad.items()} } but this run uses "
                f"{ {k: v[1] for k, v in bad.items()} }. A spectrum estimator is "
                f"n- and p-dependent and the capture cap decides what a row is, "
                f"so a certification at another operating point licenses nothing."
                f" Re-run: certify --scale full --n-match "
                f"{run_meta.get('n_match')} --p {run_meta.get('p_resid')}"
                + (f" --rows-per-capture {run_meta.get('rows_per_capture')}"
                   if int(run_meta.get('rows_per_capture') or 1)
                   != ROWS_PER_CAPTURE else ""))
    return True, None


# ===========================================================================
# Real-data paths (variant/tag-scoped via config)
# ===========================================================================
def sample_path(tag):
    return os.path.join(config.OUTPUT_DIR, f"local_spectrum_sample_{tag}.npz")


def profiles_path(tag):
    return os.path.join(config.OUTPUT_DIR, f"local_spectrum_profiles_{tag}.parquet")


def profiles_meta_path(tag):
    return os.path.join(config.OUTPUT_DIR, f"local_spectrum_profiles_{tag}.meta.json")


def embedding_path(tag):
    return os.path.join(config.OUTPUT_DIR, f"local_spectrum_embedding_{tag}.parquet")


def knn_path(tag):
    return os.path.join(config.OUTPUT_DIR, f"local_spectrum_knn_{tag}.npz")


def schemes_path(tag):
    return os.path.join(config.OUTPUT_DIR, f"local_spectrum_schemes_{tag}.parquet")


def novelty_path(tag):
    return os.path.join(config.OUTPUT_DIR, f"local_spectrum_novelty_{tag}.parquet")


def concordance_path(tag):
    return os.path.join(config.OUTPUT_DIR, f"local_spectrum_concordance_{tag}.json")


def report_path(tag):
    return os.path.join(config.OUTPUT_DIR, f"local_spectrum_report_{tag}.json")


def query_path(tag, unit):
    safe = "".join(ch if ch.isalnum() else "_" for ch in str(unit))[:48]
    return os.path.join(config.OUTPUT_DIR,
                        f"local_spectrum_query_{tag}_{safe}.parquet")


def work_dir(tag):
    return os.path.join(config.OUTPUT_DIR, f"local_spectrum_work_{tag}")


def _die(msg):
    print(f"[s21ls] FATAL: {msg}", file=sys.stderr, flush=True)
    sys.exit(1)


def _sha(*parts):
    h = hashlib.sha1()
    for p in parts:
        h.update(json.dumps(p, sort_keys=True, default=_jsonable).encode())
    return h.hexdigest()


def _unit_key_format(series):
    """Refuse a level column whose dtype cannot round-trip through the unit KEY.

    The key is `str(value)` of the level column (the s19 convention), so an
    unsigned/signed integer h3 id or a string id is exact — but a FLOAT column
    (some writers upcast a uint64 h3 column with nulls) stringifies as
    '6.12e+17', silently collapsing distinct hexes into one unit with no error,
    and any consumer keyed on the h3 hex string gets zero matches."""
    dt = series.dtype
    if pd.api.types.is_unsigned_integer_dtype(dt):
        return "uint-decimal-string"
    if pd.api.types.is_signed_integer_dtype(dt):
        return "int-decimal-string"
    if (pd.api.types.is_string_dtype(dt)
            or isinstance(dt, pd.CategoricalDtype)
            and pd.api.types.is_string_dtype(dt.categories.dtype)):
        return "string"
    return None


def _units_frame(levels):
    p = os.path.join(config.OUTPUT_DIR, "ws1_units.parquet")
    if not os.path.exists(p):
        _die(f"{p} not found — run s17_admin_units.py first (the unit ladder is "
             f"this instrument's spatial support).")
    import pyarrow.parquet as pq
    have = set(pq.ParquetFile(p).schema_arrow.names)
    miss = [lv for lv in levels if lv not in have]
    if miss:
        _die(f"ws1_units.parquet lacks level column(s) {miss} — available: "
             f"{sorted(have)}. s17 must emit the h3 ladder before s21 runs.")
    df = pd.read_parquet(p, columns=list(levels))
    fmt = {}
    for lv in levels:
        f = _unit_key_format(df[lv])
        if f is None:
            _die(f"ws1_units.parquet column {lv!r} has dtype {df[lv].dtype} — "
                 f"the unit key is str(value), which is EXACT only for an "
                 f"integer or string id. A float h3 column stringifies as "
                 f"'6.12e+17' and silently merges distinct hexes; rebuild s17 "
                 f"with an unsigned-integer (or string) level column.")
        fmt[lv] = f
    df.attrs["unit_key_format"] = fmt
    return df


def _load_frame(tag, rank_cap):
    fp = frame_path(tag)
    if not os.path.exists(fp):
        _die(f"{fp} not found — run s18_global_frame.py first (the measurement "
             f"frame is the licensed ruler; a per-unit ad-hoc basis is not).")
    fz = np.load(fp)
    r = int(fz["r"])
    c_G = int(fz["c_G"])
    r_prof = int(min(rank_cap, r))
    if r_prof - c_G < 8:
        _die(f"frame prefix too small: r_prof={r_prof}, c_G={c_G} leaves "
             f"{r_prof - c_G} residual dims (<8).")
    return (fz["mean"].astype(np.float32),
            np.ascontiguousarray(fz["components"][:r_prof], dtype=np.float32),
            r, c_G, r_prof)


# ===========================================================================
# Stage: profiles
# ===========================================================================
def _input_stat(path):
    """(path, size, mtime_ns) of an INPUT artifact — hashed into the stage skip
    key so a rebuilt upstream (same scalars, different content) invalidates the
    cache. Without it, re-running s18 with the same r/c_G left `profiles`
    printing "up to date — skip" and returning profiles built against the OLD
    frame."""
    try:
        st = os.stat(path)
        return {"path": os.path.abspath(path), "size": int(st.st_size),
                "mtime_ns": int(st.st_mtime_ns)}
    except OSError:
        return {"path": os.path.abspath(path), "size": None, "mtime_ns": None}


def stage_profiles(tag, levels, n_match, rank_cap, seed, chunk, force=False,
                   min_units=8, rows_per_capture=ROWS_PER_CAPTURE,
                   exploratory_levels=False):
    pre = load_prereg()
    ladder = [int(x) for x in pre["rarefaction_ladder"]]
    if int(n_match) not in ladder:
        _die(f"--n-match {n_match} is not a pre-registered rarefaction ladder rung "
             f"{ladder}. Matched-n comparability requires a registered rung "
             f"(s19x rule) — amend config/ws1_preregistration.yaml, not the code.")
    # LEVELS are registered exactly as n_match is. h3_r7 is NOT in the WS1
    # pre-registration (CLAUDE.md records s19x-r7 as exploratory, "NOT a
    # registered WS1 output"), so profiling it while presenting the run as
    # prereg-disciplined is the same defect as an unregistered rung.
    reg_levels = [str(x) for x in (pre.get("levels") or [])]
    unregistered = [lv for lv in levels if str(lv) not in reg_levels]
    if unregistered and not exploratory_levels:
        _die(f"level(s) {unregistered} are not in config/ws1_preregistration.yaml "
             f"`levels:` {reg_levels}. Either amend the YAML with a dated "
             f"registration (the prereg is amended THERE, not in code) or pass "
             f"--exploratory-levels, which runs them but permanently REFUSES the "
             f"verdict for this run.")
    if unregistered:
        logger.warning(f"  EXPLORATORY levels {unregistered} (not pre-registered) "
                       f"— this run will be report-only, no verdict")
    if config.VARIANT != "synthetic":
        interp_common.alignment_marker_gate()

    mean, comps, r_frame, c_G, r_prof = _load_frame(tag, rank_cap)
    p_resid = r_prof - c_G
    units = _units_frame(levels)
    import pyarrow.parquet as pq
    man_cols = set(pq.ParquetFile(config.manifest_path()).schema_arrow.names)
    cap_col = next((c for c in CAPTURE_KEY_COLUMNS if c in man_cols), None)
    want = ["lv95_easting", "lv95_northing"] + ([cap_col] if cap_col else [])
    man = pd.read_parquet(config.manifest_path(), columns=want)
    n_rows = len(man)
    if len(units) != n_rows:
        _die(f"ws1_units.parquet has {len(units):,} rows but the manifest has "
             f"{n_rows:,} — positional contract broken; rebuild s17.")
    east = man["lv95_easting"].to_numpy(np.float64)
    north = man["lv95_northing"].to_numpy(np.float64)
    capture, capture_key = capture_codes_from_frame(man)
    logger.info(f"  capture key = {capture_key}: "
                f"{int(np.unique(capture).size):,} distinct captures over "
                f"{n_rows:,} rows (rows_per_capture={rows_per_capture})")
    del man

    params = {"tag": tag, "variant": config.VARIANT, "levels": list(levels),
              "n_match": int(n_match), "rank_cap": int(rank_cap),
              "r_frame": r_frame, "c_G": c_G, "r_prof": r_prof,
              "p_resid": p_resid, "seed": int(seed), "n_eig": N_EIG,
              "cum_ranks": list(ranks_for_dim(p_resid)),
              "fit_window": [FIT_LO, FIT_HI],
              "rows_per_capture": int(rows_per_capture),
              "capture_key": capture_key,
              "capture_cell_m": float(CAPTURE_CELL_M),
              "unit_key_format": units.attrs.get("unit_key_format"),
              "exploratory_levels": bool(unregistered),
              "unregistered_levels": unregistered,
              "prereg_levels": reg_levels,
              "prereg_n_floor_min": int(pre.get("n_floor_min", 0) or 0),
              "inputs": {"frame": _input_stat(frame_path(tag)),
                         "manifest": _input_stat(config.manifest_path()),
                         "units": _input_stat(os.path.join(config.OUTPUT_DIR,
                                                           "ws1_units.parquet")),
                         "embeddings": _input_stat(
                             config.reduced_embeddings_path(tag)),
                         "embeddings_shape": _input_stat(
                             config.reduced_shape_path(tag))},
              "estimator_fingerprint": _estimator_fingerprint()}
    if params["prereg_n_floor_min"] and int(n_match) < params["prereg_n_floor_min"]:
        logger.warning(
            f"  n_match={n_match} is BELOW the prereg n_floor_min="
            f"{params['prereg_n_floor_min']} (calibrated for s19's leading-m "
            f"subspace angle, a different estimator). The rung is registered in "
            f"rarefaction_ladder and matched-n comparability is the contract "
            f"here — the gap is recorded in every report, never silent.")
    skip_key = _sha(params)
    if os.path.exists(profiles_path(tag)) and os.path.exists(profiles_meta_path(tag)) \
            and not force:
        try:
            prev = json.load(open(profiles_meta_path(tag)))
        except (json.JSONDecodeError, OSError):
            prev = None
        if prev and prev.get("skip_key") == skip_key:
            logger.info(f"[CHECKPOINT] {profiles_path(tag)} up to date — skip")
            return pd.read_parquet(profiles_path(tag))

    t0 = time.time()
    rng = np.random.default_rng(int(seed))
    keys, rows_per_unit, n_all, n_cap_all = [], [], [], []
    excluded_capture = {}
    for lv in levels:
        col = units[lv]
        vc = col.value_counts(dropna=True)
        ok = vc[vc >= int(n_match)]
        gb = col.groupby(col, observed=True).indices
        n_excl = 0
        for u in ok.index:
            idx = np.asarray(gb[u], np.int64)
            # CAPTURE-STRATIFIED draw (see capture_stratified_draw): matched n is
            # not enough — a uniform draw measures how many distinct captures
            # fill the cell (~7x erank swing at fixed n and fixed planted d).
            sel, n_cap = capture_stratified_draw(
                idx, capture[idx], int(n_match), rng,
                rows_per_capture=rows_per_capture)
            if sel is None:
                n_excl += 1
                continue
            keys.append((lv, str(u)))
            n_all.append(int(len(idx)))
            n_cap_all.append(int(n_cap))
            rows_per_unit.append(sel)
        excluded_capture[lv] = int(n_excl)
        logger.info(f"  level {lv}: {len(ok):,}/{len(vc):,} units with "
                    f">= {n_match} frames (matched-n floor); {n_excl:,} of those "
                    f"EXCLUDED by the capture floor (< {n_match} rows available "
                    f"at {rows_per_capture} row(s) per distinct capture)")
    if len(keys) < min_units:
        _die(f"only {len(keys)} units clear the matched-n AND capture floors "
             f"(n>={n_match} rows from >= {int(np.ceil(n_match / max(rows_per_capture, 1)))} "
             f"distinct captures) across {list(levels)} — nothing to compare. "
             f"Lower --n-match to a smaller registered rung, widen the level set, "
             f"or raise --rows-per-capture (which leaves the certified regime).")
    del units

    all_rows = np.unique(np.concatenate(rows_per_unit))
    logger.info(f"  {len(keys):,} units x n={n_match} -> {len(all_rows):,} "
                f"distinct rows to project (r_prof={r_prof}, c_G={c_G}, "
                f"p={p_resid})")
    wd = work_dir(tag)
    os.makedirs(wd, exist_ok=True)
    proj_p = os.path.join(wd, "proj.mmap")
    prog_p = os.path.join(wd, "progress.json")
    fingerprint = _sha(params, {"n_rows": int(len(all_rows)),
                                "head": all_rows[:64].tolist(),
                                "tail": all_rows[-64:].tolist()})
    prog = None
    if os.path.exists(prog_p) and os.path.exists(proj_p) and not force:
        try:
            prog = json.load(open(prog_p))
        except (json.JSONDecodeError, OSError):
            prog = None
        if prog and prog.get("fingerprint") != fingerprint:
            logger.warning("  work-dir fingerprint changed — rebuilding projections")
            prog = None
    if prog is None:
        shutil.rmtree(wd, ignore_errors=True)
        os.makedirs(wd, exist_ok=True)
        prog = {"fingerprint": fingerprint, "done": 0, "chunk": int(chunk),
                "n_rows": int(len(all_rows)), "p": int(p_resid)}
    chunk = int(prog["chunk"])
    proj = np.memmap(proj_p, dtype=np.float32, mode="r+" if prog["done"] else "w+",
                     shape=(len(all_rows), p_resid))
    emb = config.load_reduced(tag)
    if emb.shape[0] != n_rows:
        _die(f"embeddings rows {emb.shape[0]:,} != manifest rows {n_rows:,} "
             f"for tag {tag}.")
    n_blocks = int(np.ceil(len(all_rows) / chunk))
    for b in range(int(prog["done"]), n_blocks):
        s, e = b * chunk, min((b + 1) * chunk, len(all_rows))
        X = np.asarray(emb[all_rows[s:e]], dtype=np.float32)
        proj[s:e] = project_block(X, mean, comps, c_G)
        del X
        prog["done"] = b + 1
        with open(prog_p + ".tmp", "w") as f:
            json.dump(prog, f)
        os.replace(prog_p + ".tmp", prog_p)
        if b % 10 == 0 or b == n_blocks - 1:
            proj.flush()
            logger.info(f"    projected {e:,}/{len(all_rows):,} rows "
                        f"({time.time() - t0:.0f}s)")
    proj.flush()

    pos = np.searchsorted(all_rows, np.concatenate(rows_per_unit))
    off = np.cumsum([0] + [len(r_) for r_ in rows_per_unit])

    def _block_stream():
        """One unit's block at a time — the whole list would be
        U x n_match x p float32 (2.4 GB at U=5,000, 48 GB at U=100,000)."""
        for i, (lv_, u_) in enumerate(keys):
            sl = pos[off[i]:off[i + 1]]
            rws = rows_per_unit[i]
            yield (lv_, u_, np.asarray(proj[sl]),
                   {"n_all": int(n_all[i]),
                    "n_distinct_captures": int(n_cap_all[i]),
                    "easting": float(east[rws].mean()),
                    "northing": float(north[rws].mean())})

    df = profiles_from_blocks(_block_stream(), int(n_match))
    kept = list(df.attrs.get("kept_positions", range(len(keys))))
    dropped = list(df.attrs.get("dropped", []))
    if dropped:
        logger.warning(f"  {len(dropped)} unit(s) DROPPED for a degenerate "
                       f"log-log fit (non-finite shape summary; e.g. "
                       f"{dropped[:3]}) — excluded and counted, never carried "
                       f"into the metric space")
    keys = [keys[i] for i in kept]
    rows_per_unit = [rows_per_unit[i] for i in kept]
    n_all = [n_all[i] for i in kept]
    n_cap_all = [n_cap_all[i] for i in kept]
    off = np.cumsum([0] + [len(r_) for r_ in rows_per_unit])
    df.to_parquet(profiles_path(tag) + ".tmp", index=False)
    os.replace(profiles_path(tag) + ".tmp", profiles_path(tag))
    np.savez_compressed(sample_path(tag) + ".tmp.npz",
                        levels=np.array([k[0] for k in keys]),
                        units=np.array([k[1] for k in keys]),
                        rows=np.concatenate(rows_per_unit).astype(np.int64),
                        offsets=np.asarray(off, np.int64),
                        n_all=np.asarray(n_all, np.int64),
                        n_distinct_captures=np.asarray(n_cap_all, np.int64))
    os.replace(sample_path(tag) + ".tmp.npz", sample_path(tag))
    cap_arr = np.asarray(n_cap_all, np.float64)
    meta = dict(params, skip_key=skip_key, n_units=int(len(df)),
                units_per_level={lv: int((df.level == lv).sum()) for lv in levels},
                n_rows_projected=int(len(all_rows)),
                n_units_dropped_degenerate=len(dropped),
                dropped_units=[list(t) for t in dropped[:50]],
                n_units_excluded_by_capture_floor=excluded_capture,
                capture_counts={"min": int(cap_arr.min()),
                                "median": float(np.median(cap_arr)),
                                "max": int(cap_arr.max())},
                elapsed_s=round(time.time() - t0, 1))
    _atomic_json(profiles_meta_path(tag), meta)
    # the projection scratch is a full rebuildable copy (~2 GB at U=5,000);
    # keep the disk clean once the profiles have landed.
    del proj
    shutil.rmtree(wd, ignore_errors=True)
    logger.info(f"wrote {profiles_path(tag)} ({len(df):,} units, "
                f"{meta['elapsed_s']}s)")
    return df


# ===========================================================================
# Stage: similarity
# ===========================================================================
def stage_similarity(tag, representations, k_profile, force=False):
    if not os.path.exists(profiles_path(tag)):
        _die(f"{profiles_path(tag)} not found — run the `profiles` stage first.")
    df = pd.read_parquet(profiles_path(tag))
    meta = json.load(open(profiles_meta_path(tag)))
    skip_key = _sha(meta.get("skip_key"), list(representations), int(k_profile))
    if os.path.exists(embedding_path(tag)) and os.path.exists(knn_path(tag)) \
            and not force:
        try:
            prev = json.load(open(knn_path(tag) + ".meta.json"))
        except (json.JSONDecodeError, OSError):
            prev = None
        if prev and prev.get("skip_key") == skip_key:
            logger.info(f"[CHECKPOINT] {embedding_path(tag)} up to date — skip")
            return
    t0 = time.time()
    keep_cols = [c for c in ("level", "unit", "easting", "northing", "n_all",
                             "n_distinct_captures", "erank", "alpha", "curv",
                             "pr_id", "rank90") if c in df.columns]
    out = df[keep_cols].copy()
    store, info = {}, {}
    U = len(df)
    for kind in representations:
        # LEVEL-SCOPED: one metric space, one kNN, one bandwidth, one embedding
        # per level. Pooling levels makes "which resolution am I" the dominant
        # axis (PERMANOVA R2=0.889 on a nested lattice) — see analyze_levels.
        res_by_level = analyze_levels(df, kind, k_profile=k_profile)
        info[kind] = {}
        coords = np.full((U, EMBED_DIMS), np.nan)
        cq = np.full((U, EMBED_DIMS), np.nan)
        for level, res in res_by_level.items():
            pos = res["positions"]
            # kNN indices are stored in GLOBAL row positions (never level-local
            # offsets), so no consumer can accidentally cross a level.
            store[f"knn_idx_{kind}__{level}"] = res["knn_idx_global"]
            store[f"knn_sim_{kind}__{level}"] = res["knn_sim"]
            store[f"Ms_{kind}__{level}"] = res["Ms"].astype(np.float32)
            store[f"rows_{kind}__{level}"] = pos.astype(np.int64)
            store[f"bandwidth_{kind}__{level}"] = np.array([res["bandwidth"]])
            for j in range(res["coords"].shape[1]):
                c = res["coords"][:, j]
                coords[pos, j] = c
                cq[pos, j] = np.argsort(np.argsort(c)) / max(len(c) - 1, 1)
            info[kind][level] = {
                "n_units": int(len(pos)),
                "columns": res["columns"],
                "n_columns_dropped": res["n_columns_dropped"],
                "n_components": res["n_components"],
                "bandwidth": res["bandwidth"],
                "explained_variance_ratio": res["explained_variance_ratio"]}
            logger.info(f"  {kind}/{level}: {len(pos):,} units, "
                        f"{len(res['columns'])} profile columns -> "
                        f"{res['n_components']} metric components "
                        f"(var {['%.3f' % v for v in res['explained_variance_ratio'][:4]]})")
        for j in range(EMBED_DIMS):
            out[f"embed{j + 1}_{kind}"] = coords[:, j]
            out[f"embed{j + 1}_{kind}_q"] = cq[:, j]   # stretched WITHIN a level
    store["levels"] = np.array(sorted(level_positions(df)))
    out.to_parquet(embedding_path(tag) + ".tmp", index=False)
    os.replace(embedding_path(tag) + ".tmp", embedding_path(tag))
    np.savez_compressed(knn_path(tag) + ".tmp.npz", **store)
    os.replace(knn_path(tag) + ".tmp.npz", knn_path(tag))
    _atomic_json(knn_path(tag) + ".meta.json",
                 {"skip_key": skip_key, "representations": list(representations),
                  "k_profile": int(k_profile), "info": info,
                  "scoping": "per level — no cross-level metric space, kNN, "
                             "embedding or quantile stretch",
                  "levels": sorted(level_positions(df)),
                  "elapsed_s": round(time.time() - t0, 1)})
    logger.info(f"wrote {embedding_path(tag)} + {knn_path(tag)}")


# ===========================================================================
# External schemes (per unit)
# ===========================================================================
def _dominant_by_unit(unit_code, n_units, cls, n_cls):
    ok = (unit_code >= 0) & (cls >= 0)
    if not ok.any():
        return np.full(n_units, -1, np.int64)
    flat = unit_code[ok].astype(np.int64) * n_cls + cls[ok].astype(np.int64)
    cnt = np.bincount(flat, minlength=n_units * n_cls).reshape(n_units, n_cls)
    dom = cnt.argmax(1).astype(np.int64)
    dom[cnt.sum(1) == 0] = -1
    return dom


def _mean_by_unit(unit_code, n_units, values):
    ok = (unit_code >= 0) & np.isfinite(values)
    s = np.bincount(unit_code[ok], weights=values[ok], minlength=n_units)
    c = np.bincount(unit_code[ok], minlength=n_units)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(c > 0, s / np.maximum(c, 1), np.nan)


def _point_sidecar_labels(fname, column, n_rows):
    """Per-row categorical codes from an s12-style point sidecar, keyed on
    image_uid under *_v2 (image_id collides across providers) and image_id on
    v1. Returns (codes, categories) or None when the sidecar is absent."""
    p = os.path.join(config.OUTPUT_DIR, fname)
    if not os.path.exists(p):
        return None
    import pyarrow.parquet as pq
    man_names = set(pq.ParquetFile(config.manifest_path()).schema_arrow.names)
    side_names = set(pq.ParquetFile(p).schema_arrow.names)
    if column not in side_names:
        logger.warning(f"  {fname}: no {column!r} column — scheme skipped")
        return None
    use_uid = "image_uid" in man_names and "image_uid" in side_names
    if interp_common.is_v2() and not use_uid:
        _die(f"{fname} lacks image_uid under {config.VARIANT} — the v2 join MUST "
             f"key on image_uid (image_id collides across providers).")
    key = "image_uid" if use_uid else "image_id"
    if "global_index" not in man_names:
        _die("manifest has no global_index column — cannot align a point sidecar.")
    man = pd.read_parquet(config.manifest_path(), columns=["global_index", key])
    # The sidecar labels are SCATTERED by global_index while the units and the
    # geodata columns are consumed POSITIONALLY; if a rebuild or a subset export
    # ever leaves global_index != arange(N) the two are combined element-wise
    # against each other and every label is silently scrambled (s12b/s13 assert
    # this same contract; s21 did not until 2026-08-04).
    gi = man["global_index"].to_numpy(np.int64)
    if len(gi) != int(n_rows) or not np.array_equal(gi, np.arange(len(gi))):
        _die(f"{fname}: manifest global_index is not arange({n_rows}) "
             f"(len={len(gi)}, first={gi[:3].tolist() if len(gi) else []}, "
             f"monotonic={bool(np.all(np.diff(gi) == 1)) if len(gi) > 1 else None})"
             f" — point-sidecar labels are scattered BY global_index while units "
             f"and geodata are positional; refusing to mix the two frames.")
    side = pd.read_parquet(p, columns=[key, column])
    if side[key].duplicated().any():
        if use_uid:
            _die(f"{fname}: duplicate {key} rows — sidecar key must be unique.")
        logger.warning(f"  {fname}: duplicate {key} rows (v1 provider collisions) "
                       f"— drop_duplicates keeps the first")
        side = side.drop_duplicates(key)
    m = man.merge(side, on=key, how="left")
    if len(m) != len(man):
        _die(f"{fname}: join fanned out ({len(m):,} from {len(man):,} rows).")
    codes, cats = pd.factorize(m[column], use_na_sentinel=True)
    out = np.full(n_rows, -1, np.int64)
    out[m["global_index"].to_numpy(np.int64)] = codes
    return out, [str(c) for c in cats]


def build_schemes(tag, levels, wanted, n_rows, unit_keys, force=False):
    """Per-unit labels for the inherited schemes. Every scheme skips gracefully
    (warn) when its layer is absent — Urban Portrait in particular is not built
    yet (v2/urban_portrait_layer_memo.md).

    The B19 alignment gate lives HERE, not only in `stage_profiles`: this is the
    function that consumes the location-derived columns the attestation protects
    (canton / elevation_m from geodata_enriched, the STL and Urban-Portrait point
    sidecars), and `concordance` can be run on its own against existing profiles.

    The checkpoint is keyed on WHICH schemes were requested and on the input
    sidecars' (size, mtime) — reusing on row count alone meant that building the
    STL sidecar after a first run silently kept the no-STL table, kept reporting
    STL as missing, and kept frac_novel at its no-STL value."""
    interp_common.alignment_marker_gate()
    skip_key = _sha({"levels": list(levels), "wanted": sorted(wanted),
                     "n_rows": int(n_rows), "n_units": len(unit_keys),
                     "unit_digest": _sha([list(t) for t in unit_keys]),
                     "elev_band_edges": list(ELEV_BAND_EDGES),
                     "inputs": {f: _input_stat(os.path.join(config.OUTPUT_DIR, f))
                                for f in ("stl_point_validation.parquet",
                                          "urban_portrait_point_validation.parquet",
                                          "geodata_enriched.parquet")}})
    meta_p = schemes_path(tag) + ".meta.json"
    if os.path.exists(schemes_path(tag)) and os.path.exists(meta_p) and not force:
        try:
            prev_meta = json.load(open(meta_p))
        except (json.JSONDecodeError, OSError):
            prev_meta = None
        if prev_meta and prev_meta.get("skip_key") == skip_key:
            prev = pd.read_parquet(schemes_path(tag))
            if (len(prev) == len(unit_keys)
                    and list(prev["unit"]) == [u for _, u in unit_keys]):
                logger.info(f"[CHECKPOINT] {schemes_path(tag)} reused")
                return prev
    units = _units_frame(levels)
    n_units = len(unit_keys)
    key_pos = {(lv, u): i for i, (lv, u) in enumerate(unit_keys)}
    unit_code = np.full((len(levels), n_rows), -1, np.int64)
    for li, lv in enumerate(levels):
        codes, cats = pd.factorize(units[lv], use_na_sentinel=True)
        lut = np.full(len(cats) + 1, -1, np.int64)
        for ci, c in enumerate(cats):
            lut[ci] = key_pos.get((lv, str(c)), -1)
        unit_code[li] = np.where(codes >= 0, lut[np.clip(codes, 0, len(cats) - 1)], -1)
    del units

    out = pd.DataFrame({"level": [lv for lv, _ in unit_keys],
                        "unit": [u for _, u in unit_keys]})
    cat_meta = {}

    def _assign(name, per_row_codes, n_cls, cats):
        col = np.full(n_units, -1, np.int64)
        for li in range(len(levels)):
            dom = _dominant_by_unit(unit_code[li], n_units, per_row_codes, n_cls)
            take = (col < 0) & (dom >= 0)
            col[take] = dom[take]
        out[name] = col
        cat_meta[name] = cats

    if "stl" in wanted:
        r = _point_sidecar_labels("stl_point_validation.parquet", "TYP_NR", n_rows)
        if r is None:
            logger.warning("  STL sidecar absent (stl_point_validation.parquet) "
                           "— scheme skipped; run s12 for this variant")
        else:
            codes, cats = r
            _assign("stl", codes, max(len(cats), 1), cats)
    if "urban_portrait" in wanted:
        r = _point_sidecar_labels("urban_portrait_point_validation.parquet",
                                  "up_zone", n_rows)
        if r is None:
            logger.warning("  Urban Portrait layer absent "
                           "(urban_portrait_point_validation.parquet) — scheme "
                           "skipped (the layer is not built yet; see "
                           "v2/urban_portrait_layer_memo.md)")
        else:
            codes, cats = r
            _assign("urban_portrait", codes, max(len(cats), 1), cats)
    gp = os.path.join(config.OUTPUT_DIR, "geodata_enriched.parquet")
    if {"canton", "elev_band"} & set(wanted):
        if not os.path.exists(gp):
            logger.warning(f"  {gp} absent — canton/elev_band schemes skipped")
        else:
            import pyarrow.parquet as pq
            have = set(pq.ParquetFile(gp).schema_arrow.names)
            if "canton" in wanted and "canton" in have:
                g = pd.read_parquet(gp, columns=["canton"])
                if len(g) != n_rows:
                    _die(f"geodata rows {len(g):,} != manifest {n_rows:,}")
                codes, cats = pd.factorize(g["canton"], use_na_sentinel=True)
                _assign("canton", np.asarray(codes, np.int64), max(len(cats), 1),
                        [str(c) for c in cats])
            elif "canton" in wanted:
                logger.warning("  geodata has no 'canton' column — scheme skipped")
            if "elev_band" in wanted and "elevation_m" in have:
                g = pd.read_parquet(gp, columns=["elevation_m"])
                ev = g["elevation_m"].to_numpy(np.float64)
                col = np.full(n_units, -1, np.int64)
                for li in range(len(levels)):
                    mu = _mean_by_unit(unit_code[li], n_units, ev)
                    band = np.digitize(mu, ELEV_BAND_EDGES).astype(np.int64)
                    band[~np.isfinite(mu)] = -1
                    take = (col < 0) & (band >= 0)
                    col[take] = band[take]
                out["elev_band"] = col
                cat_meta["elev_band"] = [f"<{ELEV_BAND_EDGES[0]:.0f}m"] + [
                    f"{a:.0f}-{b:.0f}m" for a, b in zip(ELEV_BAND_EDGES[:-1],
                                                        ELEV_BAND_EDGES[1:])
                ] + [f">{ELEV_BAND_EDGES[-1]:.0f}m"]
            elif "elev_band" in wanted:
                logger.warning("  geodata has no 'elevation_m' — scheme skipped")
    out.attrs["categories"] = cat_meta
    out.to_parquet(schemes_path(tag) + ".tmp", index=False)
    os.replace(schemes_path(tag) + ".tmp", schemes_path(tag))
    _atomic_json(meta_p,
                 {"skip_key": skip_key, "schemes_requested": sorted(wanted),
                  "schemes_built": [c for c in out.columns
                                    if c not in ("level", "unit")],
                  "categories": cat_meta,
                  "n_labeled": {c: int((out[c] >= 0).sum())
                                for c in out.columns if c not in ("level", "unit")}})
    logger.info(f"wrote {schemes_path(tag)} "
                f"({[c for c in out.columns if c not in ('level', 'unit')]})")
    return out


# ===========================================================================
# Stage: concordance
# ===========================================================================
def stage_concordance(tag, representations, schemes_wanted, n_perm, k_geo,
                      permanova_cap, alpha_q, seed, force=False):
    for p in (profiles_path(tag), knn_path(tag)):
        if not os.path.exists(p):
            _die(f"{p} not found — run the earlier stages first.")
    df = pd.read_parquet(profiles_path(tag))
    meta = json.load(open(profiles_meta_path(tag)))
    store = np.load(knn_path(tag))
    unit_keys = list(zip(df["level"].astype(str), df["unit"].astype(str)))
    import pyarrow.parquet as pq
    # row count from the parquet FOOTER — reading a full 7.2M-row column just to
    # call .shape[0] is the repo's own anti-pattern (interp_common.io idiom).
    n_rows_corpus = int(pq.ParquetFile(config.manifest_path()).metadata.num_rows)
    sch = build_schemes(tag, meta["levels"], schemes_wanted, n_rows_corpus,
                        unit_keys, force=force)
    scheme_cols = [c for c in sch.columns if c not in ("level", "unit")]
    if not scheme_cols:
        logger.warning("  NO external scheme available — concordance reduces to "
                       "the coherence field only (validity untestable)")
    skip_key = _sha(meta.get("skip_key"), list(representations), scheme_cols,
                    int(n_perm), int(k_geo), int(permanova_cap), float(alpha_q),
                    int(seed))
    if os.path.exists(concordance_path(tag)) and os.path.exists(novelty_path(tag)) \
            and not force:
        try:
            prev = json.load(open(concordance_path(tag)))
        except (json.JSONDecodeError, OSError):
            prev = None
        if prev and prev.get("skip_key") == skip_key:
            logger.info(f"[CHECKPOINT] {concordance_path(tag)} up to date — skip")
            return prev
    t0 = time.time()
    east = df["easting"].to_numpy(np.float64)
    north = df["northing"].to_numpy(np.float64)
    codes = {c: sch[c].to_numpy(np.int64) for c in scheme_cols}
    levels_present = sorted(level_positions(df))
    all_units, summaries = None, {}
    analysed = set()
    for kind in representations:
        # rebuild the LEVEL-SCOPED similarity results from the stored per-level
        # arrays; nothing is ever concatenated across levels.
        levels_res = {}
        have = [lv for lv in levels_present if f"Ms_{kind}__{lv}" in store]
        if not have:
            _die(f"{knn_path(tag)} has no per-level metric space for {kind} — "
                 f"re-run `similarity` with --representations including {kind} "
                 f"(stale artifacts from a pooled build are refused, not "
                 f"silently reused).")
        for lv in levels_present:
            if lv not in have:
                logger.warning(f"  {kind}: level {lv} has no metric space "
                               f"(too few units at `similarity`) — skipped")
        for level in have:
            key = f"Ms_{kind}__{level}"
            pos = np.asarray(store[f"rows_{kind}__{level}"], np.int64)
            gidx = np.asarray(store[f"knn_idx_{kind}__{level}"], np.int64)
            loc = np.full(len(df), -1, np.int64)
            loc[pos] = np.arange(len(pos))
            levels_res[level] = {
                "Ms": np.asarray(store[key], np.float64),
                "knn_idx": loc[gidx],          # level-local for the analysis
                "positions": pos, "level": level}
        units, per_level = concordance_levels(
            levels_res, codes, east, north, seed=int(seed), n_perm=n_perm,
            k_geo=k_geo, permanova_cap=permanova_cap, alpha_q=alpha_q,
            n_rows=len(df))
        units = units.add_suffix(f"_{kind}")
        all_units = units if all_units is None else pd.concat([all_units, units],
                                                              axis=1)
        summaries[kind] = per_level
        analysed |= set(per_level)
        for level, summ in per_level.items():
            logger.info(f"  {kind}/{level}: coherent "
                        f"{summ['frac_coherent_q05']:.1%}, explained "
                        f"{summ['frac_explained_effect']:.1%} "
                        f"(FDR {summ['frac_explained_q05']:.1%}), NOVEL "
                        f"{summ['frac_novel']:.1%} of "
                        f"{summ['n_units_labelled']} labelled units "
                        f"({summ['n_units_unlabelled']} unlabelled)")
    head_cols = [c for c in ("level", "unit", "easting", "northing", "n_all",
                             "n_distinct_captures", "erank", "alpha", "curv",
                             "pr_id", "rank90") if c in df.columns]
    head = df[head_cols].reset_index(drop=True)
    novelty = pd.concat([head, sch[scheme_cols].reset_index(drop=True),
                         all_units.reset_index(drop=True)], axis=1)
    novelty.to_parquet(novelty_path(tag) + ".tmp", index=False)
    os.replace(novelty_path(tag) + ".tmp", novelty_path(tag))
    out = {"skip_key": skip_key, "tag": tag, "variant": config.VARIANT,
           "n_units": int(len(df)), "levels": meta["levels"],
           "levels_analysed": sorted(analysed),
           "scoping": "every metric space, kNN, geographic-neighbour set and "
                      "null is scoped to ONE level; levels are never pooled",
           "n_match": meta["n_match"], "schemes_requested": list(schemes_wanted),
           "schemes_available": scheme_cols,
           "schemes_missing": [s for s in schemes_wanted if s not in scheme_cols],
           "null": "toroidal shift of the label field over the unit lattice "
                   "(spatially aware); i.i.d. shuffle reported beside it as "
                   "ANTICONSERVATIVE, never used for a verdict",
           "by_representation": summaries,        # {kind: {level: summary}}
           "elapsed_s": round(time.time() - t0, 1)}
    _atomic_json(concordance_path(tag), out)
    logger.info(f"wrote {concordance_path(tag)} + {novelty_path(tag)} "
                f"({out['elapsed_s']}s)")
    return out


# ===========================================================================
# Stage: report
# ===========================================================================
def _knn_jaccard(a, b):
    """Mean Jaccard of the two representations' profile-neighbour sets."""
    n = min(len(a), len(b))
    out = np.empty(n)
    for i in range(n):
        sa, sb = set(a[i].tolist()), set(b[i].tolist())
        out[i] = len(sa & sb) / max(len(sa | sb), 1)
    return float(out.mean())


def stage_report(tag, force=False):
    for p in (profiles_path(tag), concordance_path(tag), novelty_path(tag)):
        if not os.path.exists(p):
            _die(f"{p} not found — run the earlier stages first.")
    df = pd.read_parquet(profiles_path(tag))
    meta = json.load(open(profiles_meta_path(tag)))
    conc = json.load(open(concordance_path(tag)))
    nov = pd.read_parquet(novelty_path(tag))
    store = np.load(knn_path(tag))
    certified, cert_msg, cert_rep = certification_status()
    # the certified REGIME is part of the report's identity: re-certifying at
    # another n_match / p / rows_per_capture must not leave a cached verdict.
    skip_key = _sha(meta.get("skip_key"), conc.get("skip_key"), bool(certified),
                    (cert_rep or {}).get("estimator_fingerprint"),
                    (cert_rep or {}).get("battery_fingerprint"),
                    {k: (cert_rep or {}).get("params", {}).get(k)
                     for k in ("scale", "n_match", "p", "rows_per_capture")})
    if os.path.exists(report_path(tag)) and not force:
        try:
            prev = json.load(open(report_path(tag)))
        except (json.JSONDecodeError, OSError):
            prev = None
        if prev and prev.get("skip_key") == skip_key:
            logger.info(f"[CHECKPOINT] {report_path(tag)} up to date — skip")
            return prev

    def _q(a):
        a = np.asarray(a, float)
        a = a[np.isfinite(a)]
        if a.size == 0:
            return None
        return {f"q{int(x * 100):02d}": float(np.quantile(a, x))
                for x in (0.05, 0.25, 0.5, 0.75, 0.95)}

    reprs = list(conc["by_representation"])
    levels = conc.get("levels_analysed") or sorted(level_positions(df))
    lv_arr = df["level"].to_numpy().astype(str)
    comparison = {"pair": reprs[:2], "by_level": {}}
    if len(reprs) >= 2:
        a, b = reprs[0], reprs[1]
        for level in levels:
            ja = store.get(f"knn_idx_{a}__{level}")
            jb = store.get(f"knn_idx_{b}__{level}")
            m = lv_arr == level
            ent = {}
            if ja is not None and jb is not None:
                ent["knn_jaccard"] = _knn_jaccard(ja, jb)
            za, zb = nov.get(f"coherence_z_{a}"), nov.get(f"coherence_z_{b}")
            if za is not None and zb is not None:
                ent["coherence_z_spearman"] = _spearman(za.to_numpy()[m],
                                                        zb.to_numpy()[m])
            comparison["by_level"][level] = ent

    # BOTH representations are reported, per level; NEITHER is promoted. Picking
    # the representation that maximises a coherence statistic and then quoting
    # that winner's novelty share as the headline selects the analysis by an
    # outcome statistic — refused since 2026-08-04.
    scores = {}
    for k in reprs:
        for level, s in conc["by_representation"][k].items():
            ranking = rank_schemes_by_explanation(s["schemes"])
            top = ranking[0] if ranking else None
            scores.setdefault(level, {})[k] = {
                "median_coherence_z": s["median_coherence_z"],
                "frac_coherent": s["frac_coherent_q05"],
                "frac_novel": s["frac_novel"],
                "n_units_labelled": s["n_units_labelled"],
                "n_units_unlabelled": s["n_units_unlabelled"],
                "best_scheme_chance_corrected": top,
                "best_scheme_R2_over_chance":
                    (s["schemes"][top]["permanova_R2_over_chance"] if top
                     else None),
                "ranking_chance_corrected": ranking,
                "ranking_raw_R2_do_not_use": [
                    n for _, n in sorted(((v.get("permanova_R2") or -1.0, n)
                                          for n, v in s["schemes"].items()),
                                         key=lambda t: -t[0])],
                "torus_null_diagnostics": s.get("torus_null_diagnostics"),
            }

    # MANDATORY capture-confound diagnostic: the measured spectrum is sensitive
    # to how many distinct captures fill a cell, so the residual association
    # after the capture-stratified draw is reported for every level, always.
    capture_diag = {}
    if "n_distinct_captures" in df.columns:
        for level in levels:
            m = lv_arr == level
            cap = df["n_distinct_captures"].to_numpy(np.float64)[m]
            capture_diag[level] = {
                "spearman_erank_vs_n_distinct_captures": _spearman(
                    df["erank"].to_numpy()[m], cap),
                "spearman_erank_vs_n_all": _spearman(
                    df["erank"].to_numpy()[m], df["n_all"].to_numpy()[m]),
                "n_distinct_captures": _q(cap),
                "rows_per_capture": meta.get("rows_per_capture"),
                "capture_key": meta.get("capture_key")}

    dist = {"n_units": int(len(df)),
            "units_per_level": meta["units_per_level"],
            "n_match": meta["n_match"], "p_resid": meta["p_resid"],
            "erank": _q(df["erank"]), "alpha": _q(df["alpha"]),
            "curv": _q(df["curv"]), "pr_id": _q(df["pr_id"]),
            "rank90": _q(df["rank90"])}
    report = {"skip_key": skip_key, "tag": tag, "variant": config.VARIANT,
              "certified_instrument": bool(certified),
              "certification": cert_msg,
              "levels_analysed": levels,
              "scoping": conc.get("scoping"),
              "distributions": dist,
              "representation_agreement": comparison,
              "scores_by_level": scores,
              "representation_policy": "both representations are reported side "
                                       "by side; none is promoted and no "
                                       "headline is taken from a winner",
              "capture_diagnostics": capture_diag,
              "sampling": {"rows_per_capture": meta.get("rows_per_capture"),
                           "capture_key": meta.get("capture_key"),
                           "capture_cell_m": meta.get("capture_cell_m"),
                           "capture_counts": meta.get("capture_counts"),
                           "n_units_excluded_by_capture_floor":
                               meta.get("n_units_excluded_by_capture_floor"),
                           "n_units_dropped_degenerate":
                               meta.get("n_units_dropped_degenerate")},
              "concordance": conc["by_representation"],
              "schemes_available": conc["schemes_available"],
              "schemes_missing": conc["schemes_missing"],
              "registered_constants": {
                  "levels": meta["levels"], "n_match": meta["n_match"],
                  "rank_cap": meta["rank_cap"], "c_G": meta["c_G"],
                  "cum_ranks": meta["cum_ranks"], "n_eig": meta["n_eig"],
                  "fit_window": meta["fit_window"], "k_profile": K_PROFILE,
                  "k_geo": K_GEO, "alpha_q": ALPHA_Q,
                  "profile_var_keep": PROFILE_VAR_KEEP,
                  "z_unexplained": Z_UNEXPLAINED,
                  "explained_z_sat": EXPLAINED_Z_SAT,
                  "rows_per_capture": meta.get("rows_per_capture"),
                  "prereg_levels": meta.get("prereg_levels"),
                  "prereg_n_floor_min": meta.get("prereg_n_floor_min"),
                  "exploratory_levels": meta.get("exploratory_levels"),
                  "unregistered_levels": meta.get("unregistered_levels")},
              "banner": None, "verdict": None}
    allowed, refusal = _verdict_allowed(certified, cert_rep, meta, reprs)
    if not allowed:
        report["banner"] = ("UNCERTIFIED INSTRUMENT — report-only. " + (
            refusal or cert_msg) + " No verdict is issued; the profile, "
            "embedding and novelty artifacts are exported for inspection only.")
    else:
        parts = [f"CERTIFIED characterisation ({cert_msg}): local eigen-decay "
                 f"profiles for {len(df):,} spatial units at matched "
                 f"n={meta['n_match']} rows from >= "
                 f"{int(np.ceil(meta['n_match'] / max(meta.get('rows_per_capture', 1), 1)))}"
                 f" distinct captures, in a rank-{meta['p_resid']} residual "
                 f"frame."]
        for level in levels:
            sc = scores.get(level, {})
            n_lv = int((lv_arr == level).sum())
            bits = []
            for k in reprs:
                s = conc["by_representation"][k].get(level)
                if s is None:      # this representation has no metric space here
                    bits.append(f"[{k}] level not analysed")
                    continue
                bits.append(
                    f"[{k}] coherent {s['frac_coherent_q05']:.0%} (median z="
                    f"{s['median_coherence_z']:.2f}); explained "
                    f"{s['frac_explained_effect']:.0%} at >= {Z_UNEXPLAINED} "
                    f"sigma ({s['frac_explained_q05']:.0%} at FDR {ALPHA_Q}); "
                    f"NOVEL {s['frac_novel']:.0%} of "
                    f"{s['n_units_labelled']} labelled units "
                    f"({s['n_units_unlabelled']} units carry no scheme label at "
                    f"all and are excluded from that share); best-explaining "
                    f"scheme (chance-corrected R2/chance) "
                    f"{sc.get(k, {}).get('best_scheme_chance_corrected')} at "
                    f"{sc.get(k, {}).get('best_scheme_R2_over_chance')}")
            agree = comparison["by_level"].get(level, {})
            cd = capture_diag.get(level, {})
            parts.append(
                f" LEVEL {level} ({n_lv:,} units): " + " | ".join(bits)
                + f". Representation agreement: kNN Jaccard "
                  f"{agree.get('knn_jaccard')}, coherence-z Spearman "
                  f"{agree.get('coherence_z_spearman')} — both representations "
                  f"are quoted; neither is promoted."
                + (f" Capture-confound diagnostic: rho(erank, n_distinct_"
                   f"captures)="
                   f"{cd.get('spearman_erank_vs_n_distinct_captures')}, "
                   f"rho(erank, n_all)={cd.get('spearman_erank_vs_n_all')}."
                   if cd else ""))
        parts.append(
            " COHERENT BUT UNEXPLAINED = territory whose landscape complexity "
            "organises differently from every inherited scheme that HAS data "
            "there (battery false-novel rate on a correctly-explained planted "
            "field: 0.11-0.15). Continuous rendering only: no partition or "
            "boundary is implied by any of this.")
        report["verdict"] = "".join(parts)
    _atomic_json(report_path(tag), report)
    md = [f"# Local dimensionality as a continuous field — {config.VARIANT} / {tag}",
          ""]
    if report["banner"]:
        md += [f"> **{report['banner']}**", ""]
    md += [f"- units: {len(df):,} ({meta['units_per_level']}) at matched "
           f"n={meta['n_match']} from >= "
           f"{int(np.ceil(meta['n_match'] / max(meta.get('rows_per_capture', 1), 1)))} "
           f"distinct captures (key `{meta.get('capture_key')}`, "
           f"rows_per_capture={meta.get('rows_per_capture')}), residual rank "
           f"p={meta['p_resid']} (frame r={meta['r_frame']}, c_G={meta['c_G']})",
           f"- levels analysed SEPARATELY (never pooled): {levels}"
           + (f"  **EXPLORATORY (unregistered): "
              f"{meta.get('unregistered_levels')}**"
              if meta.get("exploratory_levels") else ""),
           f"- excluded by the capture floor: "
           f"{meta.get('n_units_excluded_by_capture_floor')}; dropped for a "
           f"degenerate shape summary: {meta.get('n_units_dropped_degenerate')}",
           f"- effective rank (erank) quantiles: {dist['erank']}",
           f"- decay exponent (alpha) quantiles: {dist['alpha']}",
           f"- schemes available: {conc['schemes_available'] or 'NONE'}"
           + (f"; missing: {conc['schemes_missing']}" if conc["schemes_missing"]
              else ""),
           "", "## Concordance (validity) and divergence (the finding)", "",
           "| level | representation | scheme | R2/chance (RANKING KEY) | "
           "PERMANOVA R2 (raw — never rank on this) | p (torus) | p (i.i.d., "
           "anticonservative) | mean shape contrast z | label-marginal TV |",
           "|---|---|---|---|---|---|---|---|---|"]
    for level in levels:
        for k in reprs:
            for s_, v in (conc["by_representation"][k].get(level, {})
                          .get("schemes", {}).items()):
                z_ = v.get("mean_contrast_z")
                md.append(f"| {level} | {k} | {s_} | "
                          f"{v.get('permanova_R2_over_chance')} | "
                          f"{v.get('permanova_R2')} | "
                          f"{v.get('permanova_p_torus')} | "
                          f"{v.get('permanova_p_iid')} | "
                          f"{f'{z_:.2f}' if z_ is not None else ''} | "
                          f"{v.get('label_marginal_tv_mean')} |")
    md += ["", f"| level | representation | coherent units | explained (>= "
           f"{Z_UNEXPLAINED} sigma) | explained (FDR) | NOVEL (of labelled) | "
           f"unlabelled units | capture rho |",
           "|---|---|---|---|---|---|---|---|"]
    for level in levels:
        for k in reprs:
            s = conc["by_representation"][k].get(level)
            if s is None:
                continue
            cd = capture_diag.get(level, {})
            md.append(f"| {level} | {k} | {s['frac_coherent_q05']:.1%} | "
                      f"{s['frac_explained_effect']:.1%} | "
                      f"{s['frac_explained_q05']:.1%} | "
                      f"**{s['frac_novel']:.1%}** | "
                      f"{s['n_units_unlabelled']} | "
                      f"{cd.get('spearman_erank_vs_n_distinct_captures')} |")
    md += ["", "Both representations are reported side by side and neither is "
           "promoted; the novelty share is never taken from a representation "
           "picked by a coherence statistic."]
    if report["verdict"]:
        md += ["", "## Verdict", "", report["verdict"]]
    _atomic_text(report_path(tag).replace(".json", ".md"), "\n".join(md) + "\n")
    logger.info(f"wrote {report_path(tag)} "
                f"({'CERTIFIED' if allowed else 'report-only'})")
    return report


# ===========================================================================
# Stage: query (similarity-to-here surface)
# ===========================================================================
def stage_query(tag, unit, kind, force=False):
    # `force` is accepted for CLI uniformity only: a query surface is a cheap
    # derived view and is always rewritten (no checkpoint to invalidate).
    if not os.path.exists(knn_path(tag)):
        _die(f"{knn_path(tag)} not found — run the `similarity` stage first.")
    df = pd.read_parquet(profiles_path(tag))
    store = np.load(knn_path(tag))
    keys = [f"{lv}/{u}" for lv, u in zip(df["level"].astype(str),
                                         df["unit"].astype(str))]
    q = unit if "/" in str(unit) else None
    if q is None:
        cand = [k for k in keys if k.split("/", 1)[1] == str(unit)]
        if not cand:
            _die(f"unit {unit!r} not among the profiled units "
                 f"(expected '<level>/<unit>' or a bare unit id)")
        if len({c.split("/", 1)[0] for c in cand}) > 1:
            _die(f"unit id {unit!r} exists at several levels {sorted(c.split('/', 1)[0] for c in cand)} "
                 f"— a query surface is LEVEL-SCOPED; pass '<level>/{unit}'.")
        q = cand[0]
    # a similarity surface only exists WITHIN the query unit's own level: two
    # levels are two different metric spaces and comparing across them would
    # rank "which resolution am I" (see analyze_levels).
    level = q.split("/", 1)[0]
    key = f"Ms_{kind}__{level}"
    if key not in store or f"bandwidth_{kind}__{level}" not in store:
        _die(f"{knn_path(tag)} has no {key} — re-run the `similarity` stage "
             f"including representation {kind} (pooled/stale artifacts are "
             f"refused, never reused).")
    pos = np.asarray(store[f"rows_{kind}__{level}"], np.int64)
    sub_keys = [keys[i] for i in pos]
    sim = query_surface(
        {"Ms": np.asarray(store[key], np.float64),
         "bandwidth": float(np.asarray(
             store[f"bandwidth_{kind}__{level}"]).ravel()[0])},
        sub_keys, q)
    out = df.iloc[pos][["level", "unit", "easting", "northing", "erank",
                        "alpha"]].copy()
    out["similarity_to_query"] = sim
    out["query_unit"] = q
    out["representation"] = kind
    p = query_path(tag, q)
    out.sort_values("similarity_to_query", ascending=False).to_parquet(
        p + ".tmp", index=False)
    os.replace(p + ".tmp", p)
    logger.info(f"wrote {p} (query={q}, level={level}, representation={kind}, "
                f"{len(pos):,} units in this level's metric space)")
    return p


# ===========================================================================
# Selftest (CPU-only, tiny synthetic, no real artifacts, no network)
# ===========================================================================
def _write_e2e_dataset(dset, gx=8, gy=5, per_unit=300, D=24, r=16, c_G=2, seed=0,
                       frames_per_capture=2):
    """Tiny s02/s17/s18-contract dataset in an isolated SYNTH_OUT dir so the real
    stages run end-to-end (profiles -> similarity -> concordance -> report)
    without touching production artifacts. The planted field is the battery's
    low-d / ramp / high-d territory, so the e2e run is also a sanity read.

    The rows carry CAPTURE structure (`pano_id`, frames_per_capture frames per
    capture at the SAME coordinates, as real multi-crop panorama frames do), so
    the e2e run exercises the capture-stratified draw rather than a degenerate
    one-row-per-capture corpus."""
    os.makedirs(os.path.join(dset, "logs"), exist_ok=True)
    rng = np.random.default_rng(seed)
    xs, ys = np.meshgrid((np.arange(gx) + 0.5) / gx, (np.arange(gy) + 0.5) / gy)
    ux, uy = xs.ravel(), ys.ravel()
    p_lat = r - c_G
    d = 3.0 + 6.0 * np.clip((ux - 0.35) / 0.30, 0.0, 1.0)
    n = len(ux) * per_unit
    Xlat = np.empty((n, p_lat), np.float64)
    e = np.empty(n)
    nn = np.empty(n)
    r6 = np.empty(n, np.uint64)
    r7 = np.empty(n, np.uint64)
    canton = np.empty(n, object)
    elev = np.empty(n)
    pano = np.empty(n, object)
    fpc = int(frames_per_capture)
    n_cap = int(np.ceil(per_unit / fpc))
    for u in range(len(ux)):
        s = u * per_unit
        Xlat[s:s + per_unit] = _gen_unit_block(d[u], per_unit, p_lat, 1.0, 1.5,
                                               0.02, rng)
        # one coordinate per CAPTURE, repeated for that capture's frames
        ce = 2_400_000.0 + ux[u] * 400_000.0 + rng.normal(0, 300, n_cap)
        cn = 1_000_000.0 + uy[u] * 250_000.0 + rng.normal(0, 300, n_cap)
        cid = np.repeat(np.arange(n_cap), fpc)[:per_unit]
        e[s:s + per_unit] = ce[cid]
        nn[s:s + per_unit] = cn[cid]
        pano[s:s + per_unit] = [f"pano_{u:04d}_{c:05d}" for c in cid]
        r7[s:s + per_unit] = np.uint64(1_000_000 + u)
        r6[s:s + per_unit] = np.uint64(2_000_000 + (u // 2))
        canton[s:s + per_unit] = f"C{int(ux[u] * 3)}"
        elev[s:s + per_unit] = 400.0 + 1500.0 * uy[u] + rng.normal(0, 20, per_unit)
    # embed the latent block through a known frame: X = mean + Z_full @ comps
    Q, _ = np.linalg.qr(rng.standard_normal((D, D)))
    comps = np.ascontiguousarray(Q[:, :r].T)                 # (r, D)
    mean = rng.standard_normal(D) * 0.01
    Zfull = np.concatenate([rng.standard_normal((n, c_G)) * 3.0, Xlat], axis=1)
    X = mean[None, :] + Zfull @ comps + 0.001 * rng.standard_normal((n, D))
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    mm = np.memmap(os.path.join(dset, "embeddings_normed.mmap"), dtype=np.float16,
                   mode="w+", shape=(n, D))
    mm[:] = X
    mm.flush()
    del mm
    with open(os.path.join(dset, "embeddings_normed_shape.json"), "w") as f:
        json.dump({"shape": [n, D], "dtype": "float16"}, f)
    pd.DataFrame({"global_index": np.arange(n, dtype=np.int64),
                  "image_id": [f"e2e_{i:07d}" for i in range(n)],
                  "pano_id": pano.astype(str),
                  "lv95_easting": e, "lv95_northing": nn}).to_parquet(
        os.path.join(dset, "manifest.parquet"), index=False)
    pd.DataFrame({"h3_r6": r6, "h3_r7": r7}).to_parquet(
        os.path.join(dset, "ws1_units.parquet"), index=False)
    pd.DataFrame({"canton": pd.Categorical(canton),
                  "elevation_m": elev}).to_parquet(
        os.path.join(dset, "geodata_enriched.parquet"), index=False)
    pd.DataFrame({"image_id": [f"e2e_{i:07d}" for i in range(n)],
                  "TYP_NR": (r7 % np.uint64(3)).astype(np.int16)}).to_parquet(
        os.path.join(dset, "stl_e2e_sidecar.parquet"), index=False)
    shutil.copyfile(os.path.join(dset, "stl_e2e_sidecar.parquet"),
                    os.path.join(dset, "stl_point_validation.parquet"))
    np.savez_compressed(os.path.join(dset, f"ws1_global_frame_native{D}.npz"),
                        mean=mean.astype(np.float32),
                        components=comps.astype(np.float32),
                        eigvals=np.ones(D), r=r, c_G=c_G, n_sample=n,
                        mp_edge=0.0)
    return D


def _run_stage_subprocess(dset, cert_dir, D, args_list, extra_env=None):
    env = dict(os.environ, LANDSCAPE_VARIANT="synthetic", SYNTH_OUT=dset,
               SYNTH_DIM=str(D), REDUCTION_TAG=f"native{D}",
               CUDA_VISIBLE_DEVICES="", LOCAL_SPECTRUM_CERT_DIR=cert_dir,
               LANDSCAPE_LOG_DIR=os.path.join(dset, "logs"),
               OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4",
               MKL_NUM_THREADS="4")
    env.update(extra_env or {})
    r = subprocess.run([sys.executable, os.path.abspath(__file__), *args_list],
                       cwd=BASE, env=env, capture_output=True, text=True,
                       timeout=2400)
    if r.returncode != 0:
        print(r.stdout[-4000:])
        print(r.stderr[-4000:], file=sys.stderr)
    return r


def _write_tiny_prereg(path, ladder=(50, 100, 140, 250)):
    with open(path, "w") as f:
        f.write("c_G: 2\nlevels: [h3_r6, h3_r7]\nn_floor_factor: 1\n"
                "n_floor_min: 50\nunit_sample_cap: 500\n"
                f"rarefaction_ladder: {list(ladder)}\n")


def run_selftest():
    t0 = time.time()
    fails = []

    def _check(name, cond, detail=""):
        status = "PASS" if cond else "FAIL"
        print(f"[selftest] {status}: {name}" + (f" ({detail})" if detail else ""))
        if not cond:
            fails.append(name)

    tmp = tempfile.mkdtemp(prefix="s21ls_selftest_")
    print(f"[selftest] tmp dir: {tmp}")
    try:
        rng = np.random.default_rng(3)

        # 0. numeric canaries on the estimator itself
        p = 32
        Z_lo = _gen_unit_block(4.0, 400, p, 1.0, 1.5, 0.02, rng)
        Z_hi = _gen_unit_block(16.0, 400, p, 1.0, 1.5, 0.02, rng)
        pl, ph = spectrum_profile(Z_lo), spectrum_profile(Z_hi)
        _check("erank_rises_with_planted_dim", ph["erank"] > pl["erank"] * 1.4,
               f"erank {pl['erank']:.2f} -> {ph['erank']:.2f}")
        # alpha must SEPARATE the two regimes; the direction is a property of
        # where the noise floor sits in the fit window, not of the instrument —
        # measured + reported by the battery, never assumed here.
        _check("alpha_separates_planted_dims",
               abs(ph["alpha"] - pl["alpha"]) > 0.5,
               f"alpha {pl['alpha']:.2f} -> {ph['alpha']:.2f}")
        _check("cum_curve_monotone_and_bounded",
               bool(np.all(np.diff(pl["cum"]) >= -1e-12)
                    and pl["cum"][-1] <= 1.0 + 1e-9 and pl["cum"][0] > 0))
        # a pure power law must read curv ~ 0 (the second-order term is a real
        # deviation measure, not a fitting artifact)
        i = np.arange(1, p + 1)
        v = i ** -1.3
        Zp = (rng.standard_normal((4000, p)) * np.sqrt(v / v.sum())[None, :])
        pp = spectrum_profile(Zp)
        _check("power_law_reads_alpha_and_zero_curvature",
               abs(pp["alpha"] - 1.3) < 0.25 and abs(pp["curv"]) < 0.15,
               f"alpha={pp['alpha']:.2f} (truth 1.3), curv={pp['curv']:.3f}")

        # 0b. matched-n contract + projection path
        mn = _matched_n_checks(CERT_PARAMS_TINY)
        _check("matched_n_guard_raises_on_mixed_n", mn["mixed_n_raises"])
        pj = _projection_check(CERT_PARAMS_TINY)
        _check("project_block_matches_naive_and_drops_G",
               pj["shape_ok"] and pj["max_absdiff"] < 1e-4,
               f"max|d|={pj['max_absdiff']:.2e}")

        # 0b2. capture-stratified draw (the matched-CAPTURE contract)
        cap_codes = np.repeat(np.arange(40), 10)          # 40 captures x 10 rows
        rows_, ncap_ = capture_stratified_draw(np.arange(400) + 7, cap_codes, 40,
                                               np.random.default_rng(0))
        _check("capture_draw_takes_one_row_per_capture",
               rows_ is not None and ncap_ == 40
               and len(np.unique(cap_codes[rows_ - 7])) == 40,
               f"n_captures={ncap_}, distinct captures drawn="
               f"{len(np.unique(cap_codes[rows_ - 7])) if rows_ is not None else None}")
        none_, ncap2 = capture_stratified_draw(np.arange(400), cap_codes, 41,
                                               np.random.default_rng(0))
        _check("capture_draw_refuses_under_covered_unit",
               none_ is None and ncap2 == 40,
               "41 rows requested from 40 captures at 1 row/capture -> refused")
        r2_, _ = capture_stratified_draw(np.arange(400), cap_codes, 80,
                                         np.random.default_rng(0),
                                         rows_per_capture=2)
        _check("capture_draw_honours_rows_per_capture",
               r2_ is not None and len(r2_) == 80
               and int(np.bincount(cap_codes[r2_]).max()) == 2,
               f"max rows from one capture="
               f"{int(np.bincount(cap_codes[r2_]).max()) if r2_ is not None else None}")
        cb = _capture_burst_check(CERT_PARAMS_TINY)
        _check("capture_burst_confound_is_planted_and_removed",
               abs(cb["rho_uniform_all"]) >= CERT_TOL["burst_uniform_rho_min"]
               and cb["rel_gap_uniform_full"] >= CERT_TOL["burst_uniform_rel_gap_min"]
               and cb["rel_gap_stratified_eligible"]
               <= CERT_TOL["burst_stratified_rel_gap_max"],
               f"uniform rho={cb['rho_uniform_all']:+.2f} gap="
               f"{cb['rel_gap_uniform_full']:.2f} vs stratified gap="
               f"{cb['rel_gap_stratified_eligible']:.3f}")
        # capture key derivation: pano frames at one spot = ONE capture
        man_like = pd.DataFrame({
            "lv95_easting": np.repeat([2_400_000.0, 2_400_100.0, 2_400_200.0], 3),
            "lv95_northing": np.repeat([1_000_000.0, 1_000_000.0, 1_000_000.0], 3),
            "pano_id": ["a", "a", "a", "b", "b", "b", None, "", "nan"]})
        codes_, key_ = capture_codes_from_frame(man_like)
        _check("capture_key_groups_pano_frames_and_falls_back_to_cells",
               len(np.unique(codes_)) == 3 and "pano_id" in key_,
               f"key={key_}, distinct captures={len(np.unique(codes_))} (expect 3)")

        # 0b3. cross-level scoping + streaming/drop, exercised directly
        cl = _cross_level_check(CERT_PARAMS_TINY)
        _check("cross_level_pooling_is_detectable_and_scoping_holds",
               cl["pooled_level_R2"] >= CERT_TOL["pooled_level_r2_min"]
               and cl["scoped_geo_neighbour_leak"] <= CERT_TOL["scoped_level_leak_max"]
               and cl["scoped_vs_standalone_max_absdiff"]
               <= CERT_TOL["scoped_frac_coherent_tol"],
               f"pooled level R2={cl['pooled_level_R2']:.3f} (leak "
               f"{cl['pooled_geo_neighbour_leak']:.3f}) vs scoped leak "
               f"{cl['scoped_geo_neighbour_leak']:.3f}")
        sd = _streaming_and_drop_check(CERT_PARAMS_TINY)
        _check("profiles_from_blocks_streams_and_drops_degenerate",
               sd["streams_one_block_at_a_time"] and sd["degenerate_dropped"]
               and sd["all_finite"],
               f"{sd['n_distinct_erank']}/{sd['n_units_streamed']} distinct "
               f"profiles from a recycled buffer; dropped={sd['dropped']}")
        # the drop policy is what keeps the NEXT stage alive
        good_blocks = [("grid", f"g{i}",
                        _gen_unit_block(8.0, 200, 24, 1.0, 1.5, 0.02, rng), {})
                       for i in range(20)]
        deg = (rng.standard_normal((200, 3)) @ rng.standard_normal((3, 24)))
        df_mix = profiles_from_blocks(good_blocks + [("grid", "bad", deg, {})], 200)
        try:
            analyze_similarity(df_mix, "shape")
            ok_shape = True
        except ValueError:
            ok_shape = False
        _check("degenerate_unit_cannot_kill_the_similarity_stage", ok_shape,
               f"{len(df_mix)} units survive; the NaN-alpha unit is dropped "
               f"upstream instead of raising in standardize_profiles")

        # 0b4. fingerprint coverage (mutation test) + verdict-gate plumbing
        fc = _fingerprint_coverage_check()
        _check("verdict_relevant_constants_change_the_fingerprint",
               not fc["constants_outside_fingerprint"]
               and not fc["functions_outside_fingerprint"],
               f"outside: {fc['constants_outside_fingerprint']} / "
               f"{fc['functions_outside_fingerprint']}")
        vg = _verdict_gate_check(CERT_PARAMS_TINY)
        _check("verdict_gate_refuses_uncertified_regimes",
               all(vg[k] for k in ("matching_regime_allowed",
                                   "refuses_other_n_match", "refuses_other_p",
                                   "refuses_other_rows_per_capture",
                                   "refuses_ungated_representation",
                                   "refuses_exploratory_levels",
                                   "refuses_failed_battery")),
               f"{ {k: v for k, v in vg.items() if isinstance(v, bool)} }")
        ts = _torus_support_check(CERT_PARAMS_TINY)
        _check("torus_null_is_a_marginal_preserving_bijection",
               ts["marginal_preserved_exactly"],
               f"bijection+TV=0 on both supports")
        _check("torus_null_diagnostic_flags_a_nonconvex_support", ts["separates"],
               f"displacement p95 square {ts['square']['snap_over_spacing_p95']:.2f} "
               f"vs L {ts['L_shaped']['snap_over_spacing_p95']:.2f}; frac beyond "
               f"spacing {ts['square']['frac_snapped_beyond_spacing']:.2f} vs "
               f"{ts['L_shaped']['frac_snapped_beyond_spacing']:.2f}")

        # 0c. local pseudo_f agrees with the tested rigor.permanova statistic
        M = rng.standard_normal((60, 6))
        M[:20] += 3.0
        Mn_ = M / np.linalg.norm(M, axis=1, keepdims=True)
        S = Mn_ @ Mn_.T
        d2 = np.maximum(2 - 2 * S, 0)
        np.fill_diagonal(d2, 0)
        lab = np.repeat([0, 1, 2], 20)
        F_local, r2_local = pseudo_f(d2, lab)
        ref = rigor.permanova(d2.astype(np.float32), lab, n_perm=9, rng=0)
        # rigor.permanova casts d2 to float32 internally -> relative tolerance
        _check("pseudo_f_matches_rigor_permanova",
               abs(F_local - ref["F"]) / max(abs(F_local), 1.0) < 1e-5
               and abs(r2_local - ref["R2"]) < 1e-6,
               f"F {F_local:.6f} vs {ref['F']:.6f}")

        # 0d. torus shift preserves the label marginal, destroys alignment
        e = rng.uniform(0, 100, 300)
        nn = rng.uniform(0, 100, 300)
        codes = (e > 50).astype(np.int64)
        maps = torus_shift_maps(e, nn, 20, np.random.default_rng(0))
        shifted = codes[maps[0]]
        _check("torus_shift_preserves_marginal_roughly",
               abs(shifted.mean() - codes.mean()) < 0.20,
               f"{codes.mean():.2f} -> {shifted.mean():.2f}")
        _check("torus_shift_moves_labels",
               (shifted != codes).mean() > 0.1,
               f"changed {(shifted != codes).mean():.2f}")

        # 1. tiny known-answer battery — complete, self-consistent, honest
        cert_dir = os.path.join(tmp, "cert")
        rep = run_certify(out_dir=cert_dir, scale="tiny")
        for row in rep["checks"]:
            print(f"[selftest]   battery {row['status']}: {row['check']} — "
                  f"{row['measured']}")
        status = {r_["check"]: r_["status"] for r_ in rep["checks"]}
        expected = {"matched_n_guard_refuses_mixed_n", "frame_projection_path",
                    "shape_summary_recovers_a_pure_power_law",
                    # rows added 2026-08-04 for the defect classes the battery
                    # structurally could not see before:
                    "capture_burst_arm_has_teeth",
                    "capture_stratified_draw_removes_the_capture_gradient",
                    "capture_floor_excludes_under_covered_units",
                    "cross_level_pooling_is_detectable",
                    "analysis_is_scoped_to_one_level",
                    "torus_null_is_a_marginal_preserving_bijection",
                    "torus_null_displacement_diagnostic_separates_supports",
                    "verdict_gate_refuses_uncertified_configurations",
                    "verdict_relevant_constants_are_fingerprinted",
                    "profiles_stream_and_drop_degenerate_units"}
        for kind in REPRESENTATIONS:
            expected |= {f"{kind}_recovers_planted_ordering",
                         f"{kind}_region_medians_ordered",
                         f"{kind}_planted_field_is_coherent",
                         f"{kind}_true_scheme_recovered",
                         f"{kind}_orthogonal_scheme_not_recovered",
                         f"{kind}_truth_present_explains_the_field",
                         f"{kind}_novelty_fires_when_schemes_miss",
                         f"{kind}_constant_field_has_no_spurious_regions",
                         f"{kind}_constant_field_scheme_R2_at_chance",
                         f"{kind}_constant_field_reads_no_gradient",
                         f"{kind}_novelty_is_invariant_to_scheme_count",
                         f"{kind}_unlabelled_units_are_never_novel",
                         f"{kind}_class_count_inflates_raw_R2_but_not_the_ranking",
                         f"{kind}_chance_corrected_ranking_picks_the_true_scheme"}
        missing = expected - set(status)
        _check("battery_has_all_gate_rows", not missing, f"missing: {missing}")
        # SCALE-INDEPENDENT correctness rows must pass even at smoke scale.
        # The POWER-limited rows all concern the PER-UNIT statistics of the
        # noisier 20-column raw curve on a sparse 20x10 lattice and legitimately
        # fail there — that is why tiny cannot certify a real variant. Measured
        # tiny vs full (40x20, n=1000, p=120, B=199), 2026-08-04:
        #   cum_planted_field_is_coherent          0.51  vs 0.60  (tol 0.80)
        #   cum_novelty_fires_when_schemes_miss    0.40  vs 0.55  (tol 0.45)
        #   cum_truth_present_explains_the_field   0.57  vs 0.62  (tol 0.60)
        # so only the first is a genuine full-scale FAILURE (see the note in
        # CERT_TOL: the cum representation does not reach the registered
        # per-unit coherence at the p=120 operating regime, and the instrument
        # therefore refuses verdicts there rather than lowering the bar).
        must_pass = {"matched_n_guard_refuses_mixed_n", "frame_projection_path",
                     "shape_summary_recovers_a_pure_power_law",
                     "cum_recovers_planted_ordering",
                     "shape_recovers_planted_ordering",
                     "cum_region_medians_ordered", "shape_region_medians_ordered",
                     "cum_true_scheme_recovered", "shape_true_scheme_recovered",
                     "cum_orthogonal_scheme_not_recovered",
                     "shape_orthogonal_scheme_not_recovered",
                     "shape_truth_present_explains_the_field",
                     "shape_novelty_fires_when_schemes_miss",
                     "cum_constant_field_has_no_spurious_regions",
                     "shape_constant_field_has_no_spurious_regions",
                     "cum_constant_field_reads_no_gradient",
                     "shape_constant_field_reads_no_gradient",
                     # the 2026-08-04 rows are all SCALE-INDEPENDENT mechanism
                     # checks (sampler, scoping, calibration, gate plumbing) and
                     # must pass at smoke scale too.
                     "capture_burst_arm_has_teeth",
                     "capture_stratified_draw_removes_the_capture_gradient",
                     "capture_floor_excludes_under_covered_units",
                     "cross_level_pooling_is_detectable",
                     "analysis_is_scoped_to_one_level",
                     "torus_null_is_a_marginal_preserving_bijection",
                    "torus_null_displacement_diagnostic_separates_supports",
                     "verdict_gate_refuses_uncertified_configurations",
                     "verdict_relevant_constants_are_fingerprinted",
                     "profiles_stream_and_drop_degenerate_units",
                     "cum_unlabelled_units_are_never_novel",
                     "shape_unlabelled_units_are_never_novel",
                     "cum_novelty_is_invariant_to_scheme_count",
                     "shape_novelty_is_invariant_to_scheme_count",
                     "cum_chance_corrected_ranking_picks_the_true_scheme",
                     "shape_chance_corrected_ranking_picks_the_true_scheme",
                     "cum_class_count_inflates_raw_R2_but_not_the_ranking",
                     "shape_class_count_inflates_raw_R2_but_not_the_ranking"}
        bad = [c for c in sorted(must_pass) if status.get(c) != "PASS"]
        _check("battery_core_rows_pass", not bad, f"failing: {bad}")
        power = {c: s for c, s in status.items()
                 if c in ("cum_planted_field_is_coherent",
                          "cum_novelty_fires_when_schemes_miss",
                          "cum_truth_present_explains_the_field")}
        print(f"[selftest] power-limited-at-smoke-scale rows (honest, may FAIL): "
              f"{power} -> certified={rep['certified']}")
        _check("battery_certified_consistent",
               rep["certified"] == (not any(r_["status"] == "FAIL"
                                            for r_ in rep["checks"])))
        rep2 = run_certify(out_dir=cert_dir, scale="tiny")
        _check("certify_idempotent",
               rep2 is not None and rep2["timestamp"] == rep["timestamp"])
        marker = os.path.join(cert_dir, CERT_MARKER_NAME)
        _check("marker_matches_verdict",
               os.path.exists(marker) == bool(rep["certified"]))

        # 2. the gate honours failure, staleness and corruption
        bad_dir = os.path.join(tmp, "cert_bad")
        os.makedirs(bad_dir, exist_ok=True)
        with open(os.path.join(bad_dir, CERT_REPORT_NAME), "w") as f:
            json.dump({"certified": False, "params": {"scale": "tiny"}}, f)
        os.environ["LOCAL_SPECTRUM_CERT_DIR"] = bad_dir
        ok, msg, _ = certification_status()
        _check("gate_refuses_failed_battery", ok is False and "UNCERTIFIED" in msg)
        stale_dir = os.path.join(tmp, "cert_stale")
        os.makedirs(stale_dir, exist_ok=True)
        with open(os.path.join(stale_dir, CERT_REPORT_NAME), "w") as f:
            json.dump(dict(rep, estimator_fingerprint="deadbeef", certified=True), f)
        os.environ["LOCAL_SPECTRUM_CERT_DIR"] = stale_dir
        ok, msg, _ = certification_status()
        _check("gate_refuses_stale_fingerprint", ok is False and "STALE" in msg)
        corrupt_dir = os.path.join(tmp, "cert_corrupt")
        os.makedirs(corrupt_dir, exist_ok=True)
        with open(os.path.join(corrupt_dir, CERT_REPORT_NAME), "w") as f:
            f.write('{"certified": true, "par')
        os.environ["LOCAL_SPECTRUM_CERT_DIR"] = corrupt_dir
        ok, msg, _ = certification_status()
        _check("gate_refuses_corrupt_report", ok is False and "corrupt" in msg.lower())
        os.environ.pop("LOCAL_SPECTRUM_CERT_DIR", None)

        # 2b. real variants refuse verdicts below full-scale certification
        old = config.VARIANT
        try:
            config.VARIANT = "unit_test_real"
            a1, n1 = _verdict_allowed(True, {"params": {"scale": "tiny"}})
            a2, _ = _verdict_allowed(True, {"params": {"scale": "full"}})
            a3, _ = _verdict_allowed(False, {"params": {"scale": "full"}})
        finally:
            config.VARIANT = old
        _check("verdict_requires_full_scale_for_real_variants",
               a1 is False and bool(n1) and a2 is True and a3 is False)

        # 3. end-to-end real-data path in an isolated synthetic dir, UNCERTIFIED
        #    first -> report-only, graceful (never a silent verdict)
        dset = os.path.join(tmp, "e2e")
        D = _write_e2e_dataset(dset)
        tag = f"native{D}"
        prereg = os.path.join(tmp, "tiny_prereg.yaml")
        _write_tiny_prereg(prereg)
        empty_cert = os.path.join(tmp, "cert_empty")
        os.makedirs(empty_cert, exist_ok=True)
        stage_args = ["run", "--n-match", "140", "--rank-cap", "16",
                      "--k-profile", "6", "--k-geo", "3", "--n-perm", "49",
                      "--permanova-cap", "40", "--chunk", "500",
                      "--levels", "h3_r6", "h3_r7"]
        r1 = _run_stage_subprocess(dset, empty_cert, D, stage_args,
                                   {"WS1_PREREG": prereg})
        _check("e2e_uncertified_run_rc0", r1.returncode == 0)
        rp = os.path.join(dset, f"local_spectrum_report_{tag}.json")
        _check("e2e_outputs_exist",
               all(os.path.exists(os.path.join(dset, f))
                   for f in (f"local_spectrum_profiles_{tag}.parquet",
                             f"local_spectrum_embedding_{tag}.parquet",
                             f"local_spectrum_novelty_{tag}.parquet",
                             f"local_spectrum_concordance_{tag}.json",
                             f"local_spectrum_report_{tag}.json")))
        if os.path.exists(rp):
            rj = json.load(open(rp))
            _check("e2e_uncertified_no_verdict",
                   rj["certified_instrument"] is False and rj["verdict"] is None
                   and "UNCERTIFIED" in (rj["banner"] or ""))
            _check("e2e_report_lists_missing_urban_portrait",
                   "urban_portrait" in rj["schemes_missing"],
                   f"missing={rj['schemes_missing']}")
            _check("e2e_stl_and_canton_schemes_present",
                   {"stl", "canton", "elev_band"} <= set(rj["schemes_available"]),
                   f"available={rj['schemes_available']}")
            _check("e2e_both_representations_reported",
                   set(REPRESENTATIONS) <= set(rj["concordance"]))
            _check("e2e_concordance_is_per_level",
                   all({"h3_r6", "h3_r7"} <= set(rj["concordance"][k])
                       for k in REPRESENTATIONS),
                   f"levels per representation: "
                   f"{ {k: sorted(rj['concordance'][k]) for k in REPRESENTATIONS} }")
            _check("e2e_report_carries_capture_diagnostics",
                   bool(rj.get("capture_diagnostics"))
                   and all("spearman_erank_vs_n_distinct_captures" in v
                           for v in rj["capture_diagnostics"].values())
                   and rj["sampling"]["rows_per_capture"] == ROWS_PER_CAPTURE,
                   f"capture key={rj['sampling'].get('capture_key')}, rho="
                   f"{ {k: round(v['spearman_erank_vs_n_distinct_captures'], 3) for k, v in rj['capture_diagnostics'].items()} }")
        if os.path.exists(os.path.join(dset, f"local_spectrum_profiles_{tag}.parquet")):
            pdf = pd.read_parquet(os.path.join(
                dset, f"local_spectrum_profiles_{tag}.parquet"))
            _check("e2e_profiles_are_matched_n",
                   int(pdf["n_match"].nunique()) == 1 and int(pdf["n_match"].iloc[0]) == 140,
                   f"n_match values={sorted(pdf['n_match'].unique())}")
            _check("e2e_both_levels_profiled",
                   {"h3_r6", "h3_r7"} <= set(pdf["level"].unique()),
                   f"levels={sorted(pdf['level'].unique())}")
            _check("e2e_profiles_carry_capture_counts",
                   "n_distinct_captures" in pdf.columns
                   and int(pdf["n_distinct_captures"].min()) >= 140,
                   f"min distinct captures="
                   f"{int(pdf['n_distinct_captures'].min()) if 'n_distinct_captures' in pdf.columns else None}")
            # the drawn rows must come from DISTINCT captures (one each)
            sm = np.load(os.path.join(dset, f"local_spectrum_sample_{tag}.npz"),
                         allow_pickle=False)
            man_e2e = pd.read_parquet(os.path.join(dset, "manifest.parquet"),
                                      columns=["pano_id", "lv95_easting",
                                               "lv95_northing"])
            cap_codes_e2e, _k = capture_codes_from_frame(man_e2e)
            offs, rws = sm["offsets"], sm["rows"]
            worst = max(int(len(np.unique(cap_codes_e2e[rws[offs[i]:offs[i + 1]]])))
                        for i in range(len(offs) - 1))
            best = min(int(len(np.unique(cap_codes_e2e[rws[offs[i]:offs[i + 1]]])))
                       for i in range(len(offs) - 1))
            _check("e2e_draw_is_capture_stratified", best == 140 and worst == 140,
                   f"distinct captures per drawn block: min={best}, max={worst} "
                   f"(n_match=140 at 1 row per capture)")
            _check("e2e_work_dir_is_removed",
                   not os.path.exists(os.path.join(dset,
                                                   f"local_spectrum_work_{tag}")),
                   "the projection scratch is deleted once profiles land")
            edf = pd.read_parquet(os.path.join(
                dset, f"local_spectrum_embedding_{tag}.parquet"))
            _check("e2e_embedding_has_render_coords",
                   {"embed1_cum", "embed1_cum_q"} <= set(edf.columns))
            store_e2e = np.load(os.path.join(dset,
                                             f"local_spectrum_knn_{tag}.npz"))
            lv_e2e = pdf["level"].to_numpy().astype(str)
            leaks = []
            for level in ("h3_r6", "h3_r7"):
                gi = store_e2e[f"knn_idx_cum__{level}"]
                leaks.append(float(np.mean(lv_e2e[gi] != level)))
            _check("e2e_knn_never_crosses_a_level", max(leaks) == 0.0,
                   f"cross-level neighbour fraction per level={leaks}")
            r7 = pdf[pdf.level == "h3_r7"]
            rho = _spearman(r7["erank"].to_numpy(), r7["easting"].to_numpy())
            _check("e2e_recovers_the_planted_gradient", rho > 0.6,
                   f"spearman(erank, easting)={rho:.2f}")

        # 3b. idempotent re-run + the query surface
        r2_ = _run_stage_subprocess(dset, empty_cert, D, stage_args,
                                    {"WS1_PREREG": prereg})
        _check("e2e_rerun_is_idempotent_rc0", r2_.returncode == 0)
        qunit = pd.read_parquet(os.path.join(
            dset, f"local_spectrum_profiles_{tag}.parquet"))["unit"].iloc[0]
        r3 = _run_stage_subprocess(dset, empty_cert, D,
                                   ["query", "--unit", str(qunit)],
                                   {"WS1_PREREG": prereg})
        _check("e2e_query_surface_rc0", r3.returncode == 0)
        qfiles = [f for f in os.listdir(dset)
                  if f.startswith(f"local_spectrum_query_{tag}_")]
        _check("e2e_query_surface_written", bool(qfiles), f"{qfiles[:2]}")
        if qfiles:
            qdf = pd.read_parquet(os.path.join(dset, qfiles[0]))
            _check("e2e_query_self_similarity_is_max",
                   abs(float(qdf["similarity_to_query"].iloc[0]) - 1.0) < 1e-6,
                   f"top sim={float(qdf['similarity_to_query'].iloc[0]):.6f}")

        # 3c. the real tiny battery in the same dir: verdict iff it certified
        r4 = _run_stage_subprocess(dset, cert_dir, D,
                                   ["report", "--force"], {"WS1_PREREG": prereg})
        _check("e2e_report_with_certification_rc0", r4.returncode == 0)
        if os.path.exists(rp):
            rj = json.load(open(rp))
            if rep["certified"]:
                _check("e2e_certified_emits_verdict",
                       rj["certified_instrument"] is True and rj["verdict"],
                       "tiny-scale certification + synthetic variant -> verdict")
            else:
                _check("e2e_failed_battery_still_refuses",
                       rj["verdict"] is None,
                       "battery FAILED -> report-only (acceptable outcome)")

        # 3d. ACCEPT-branch plumbing: the refusal branches are exercised above,
        # so drive the verdict path with a hand-written PASSING report carrying
        # the CURRENT fingerprints (a plumbing fixture confined to tmp — it
        # proves the report composes a verdict when the gate opens, and can
        # never be mistaken for a real certification).
        pass_dir = os.path.join(tmp, "cert_pass_fixture")
        os.makedirs(pass_dir, exist_ok=True)
        fixture = dict(rep, certified=True,
                       estimator_fingerprint=_estimator_fingerprint(),
                       battery_fingerprint=_battery_fingerprint())
        # the fixture must describe the REGIME this e2e run actually uses
        # (n_match=140, p_resid = rank_cap 16 - c_G 2 = 14, 1 row per capture) —
        # the gate compares them and refuses on any mismatch.
        fixture["params"] = dict(fixture["params"], scale="full", n_match=140,
                                 p=14, rows_per_capture=ROWS_PER_CAPTURE)
        with open(os.path.join(pass_dir, CERT_REPORT_NAME), "w") as f:
            json.dump(fixture, f, default=_jsonable)
        r4b = _run_stage_subprocess(dset, pass_dir, D, ["report", "--force"],
                                    {"WS1_PREREG": prereg})
        _check("e2e_accept_branch_rc0", r4b.returncode == 0)
        if os.path.exists(rp):
            rj = json.load(open(rp))
            _check("e2e_certified_gate_emits_verdict",
                   rj["certified_instrument"] is True and bool(rj["verdict"])
                   and rj["banner"] is None,
                   "gate open -> verdict composed, no UNCERTIFIED banner")
            _check("e2e_verdict_reports_novel_share",
                   "COHERENT BUT UNEXPLAINED" in (rj["verdict"] or ""))
            ndf = pd.read_parquet(os.path.join(
                dset, f"local_spectrum_novelty_{tag}.parquet"))
            need = {"coherence_q_cum", "explained_z_cum", "explained_z_raw_cum",
                    "novel_flag_cum", "novelty_score_cum", "contrast_z_stl_cum",
                    "unlabelled_cum", "n_distinct_captures"}
            _check("e2e_novelty_table_has_the_finding_columns",
                   need <= set(ndf.columns), f"missing: {need - set(ndf.columns)}")
            v = rj["verdict"] or ""
            _check("e2e_verdict_quotes_BOTH_representations",
                   all(f"[{k}]" in v for k in REPRESENTATIONS)
                   and "neither is promoted" in v
                   and "more coherent geography" not in v,
                   "both representations' novelty shares + their agreement are "
                   "quoted; no representation is selected by a statistic")
            _check("e2e_verdict_is_per_level",
                   all(f"LEVEL {lv}" in v for lv in ("h3_r6", "h3_r7")),
                   "one section per level — levels are never pooled")
            _check("e2e_verdict_names_the_chance_corrected_ranking",
                   "chance-corrected R2/chance" in v)
            _check("e2e_verdict_reports_the_capture_diagnostic",
                   "rho(erank, n_distinct_captures)" in v)
            _check("e2e_verdict_reports_unlabelled_units",
                   "carry no scheme label at all" in v)

        # 3e. the verdict gate REFUSES a run outside the certified regime
        pass_bad = os.path.join(tmp, "cert_pass_wrong_regime")
        os.makedirs(pass_bad, exist_ok=True)
        fx2 = dict(fixture)
        fx2["params"] = dict(fixture["params"], n_match=250)   # not this run's
        with open(os.path.join(pass_bad, CERT_REPORT_NAME), "w") as f:
            json.dump(fx2, f, default=_jsonable)
        r4c = _run_stage_subprocess(dset, pass_bad, D, ["report", "--force"],
                                    {"WS1_PREREG": prereg})
        rj2 = json.load(open(rp)) if os.path.exists(rp) else {}
        _check("e2e_uncertified_regime_refuses_the_verdict",
               r4c.returncode == 0 and rj2.get("verdict") is None
               and "UNCERTIFIED REGIME" in (rj2.get("banner") or ""),
               f"banner={(rj2.get('banner') or '')[:90]}")
        # ... and an ungated representation is refused as well
        r4d = _run_stage_subprocess(
            dset, pass_dir, D,
            ["run", "--n-match", "140", "--rank-cap", "16", "--k-profile", "6",
             "--k-geo", "3", "--n-perm", "49", "--permanova-cap", "40",
             "--chunk", "500", "--levels", "h3_r6", "h3_r7",
             "--representations", "logeig", "--force"], {"WS1_PREREG": prereg})
        rj3 = json.load(open(rp)) if os.path.exists(rp) else {}
        _check("e2e_ungated_representation_refuses_the_verdict",
               r4d.returncode == 0 and rj3.get("verdict") is None
               and "NOT scored by the battery" in (rj3.get("banner") or ""),
               f"banner={(rj3.get('banner') or '')[:90]}")

        # 4. n-match must be a registered ladder rung
        r5 = _run_stage_subprocess(dset, empty_cert, D,
                                   ["profiles", "--n-match", "137", "--force"],
                                   {"WS1_PREREG": prereg})
        _check("unregistered_n_match_is_refused", r5.returncode != 0)

        # 4b. LEVELS are registered exactly as the rung is
        prereg_r6 = os.path.join(tmp, "prereg_r6_only.yaml")
        with open(prereg_r6, "w") as f:
            f.write("c_G: 2\nlevels: [h3_r6]\nn_floor_factor: 1\nn_floor_min: 50\n"
                    "unit_sample_cap: 500\nrarefaction_ladder: [50, 100, 140, 250]\n")
        r6a = _run_stage_subprocess(
            dset, empty_cert, D,
            ["profiles", "--n-match", "140", "--rank-cap", "16", "--chunk", "500",
             "--levels", "h3_r6", "h3_r7", "--force"], {"WS1_PREREG": prereg_r6})
        _check("unregistered_level_is_refused", r6a.returncode != 0,
               "h3_r7 absent from the prereg `levels:` -> refused")
        r6b = _run_stage_subprocess(
            dset, pass_dir, D,
            ["run", "--n-match", "140", "--rank-cap", "16", "--k-profile", "6",
             "--k-geo", "3", "--n-perm", "49", "--permanova-cap", "40",
             "--chunk", "500", "--levels", "h3_r6", "h3_r7",
             "--exploratory-levels", "--force"], {"WS1_PREREG": prereg_r6})
        rj4 = json.load(open(rp)) if os.path.exists(rp) else {}
        _check("exploratory_levels_run_but_refuse_the_verdict",
               r6b.returncode == 0 and rj4.get("verdict") is None
               and "EXPLORATORY" in (rj4.get("banner") or ""),
               f"banner={(rj4.get('banner') or '')[:90]}")

        # 5. the scheme checkpoint must see a NEW sidecar
        os.remove(os.path.join(dset, "stl_point_validation.parquet"))
        for f_ in ("local_spectrum_schemes_", "local_spectrum_concordance_",
                   "local_spectrum_novelty_"):
            for ext in (".parquet", ".json", ".meta.json"):
                p_ = os.path.join(dset, f"{f_}{tag}{ext}")
                if os.path.exists(p_):
                    os.remove(p_)
        r7a = _run_stage_subprocess(
            dset, empty_cert, D,
            ["concordance", "--n-perm", "49", "--permanova-cap", "40",
             "--k-geo", "3"], {"WS1_PREREG": prereg})
        c1 = json.load(open(os.path.join(
            dset, f"local_spectrum_concordance_{tag}.json")))
        shutil.copyfile(os.path.join(dset, "stl_e2e_sidecar.parquet"),
                        os.path.join(dset, "stl_point_validation.parquet"))
        r7b = _run_stage_subprocess(          # NO --force: the key must notice
            dset, empty_cert, D,
            ["concordance", "--n-perm", "49", "--permanova-cap", "40",
             "--k-geo", "3"], {"WS1_PREREG": prereg})
        c2 = json.load(open(os.path.join(
            dset, f"local_spectrum_concordance_{tag}.json")))
        _check("scheme_checkpoint_sees_a_newly_built_sidecar",
               r7a.returncode == 0 and r7b.returncode == 0
               and "stl" in c1["schemes_missing"]
               and "stl" in c2["schemes_available"],
               f"before={c1['schemes_available']} -> after={c2['schemes_available']}")

        # 6. positional/keyed frame contracts
        man_p = os.path.join(dset, "manifest.parquet")
        man_backup = pd.read_parquet(man_p)
        scrambled = man_backup.copy()
        gi = scrambled["global_index"].to_numpy().copy()
        gi[[0, 1]] = gi[[1, 0]]
        scrambled["global_index"] = gi
        scrambled.to_parquet(man_p, index=False)
        r8 = _run_stage_subprocess(
            dset, empty_cert, D,
            ["concordance", "--force", "--n-perm", "49", "--permanova-cap", "40",
             "--k-geo", "3"], {"WS1_PREREG": prereg})
        _check("scrambled_global_index_is_refused", r8.returncode != 0,
               "point-sidecar labels are scattered by global_index while units "
               "are positional")
        man_backup.to_parquet(man_p, index=False)

        units_p = os.path.join(dset, "ws1_units.parquet")
        units_backup = pd.read_parquet(units_p)
        units_bad = units_backup.copy()
        units_bad["h3_r6"] = units_bad["h3_r6"].astype(np.float64)
        units_bad.to_parquet(units_p, index=False)
        r9 = _run_stage_subprocess(
            dset, empty_cert, D,
            ["profiles", "--n-match", "140", "--rank-cap", "16", "--chunk", "500",
             "--levels", "h3_r6", "--force"], {"WS1_PREREG": prereg})
        _check("float_unit_key_column_is_refused", r9.returncode != 0,
               "a float h3 column stringifies as '6.12e+17' and merges hexes")
        units_backup.to_parquet(units_p, index=False)

        # 6b. the profiles checkpoint fingerprints its INPUTS, not just scalars
        meta_p = os.path.join(dset, f"local_spectrum_profiles_{tag}.meta.json")
        m_before = json.load(open(meta_p))
        _check("profiles_meta_records_the_unit_key_format",
               isinstance(m_before.get("unit_key_format"), dict)
               and set(m_before["unit_key_format"]) == {"h3_r6", "h3_r7"},
               f"unit_key_format={m_before.get('unit_key_format')}")
        _check("profiles_meta_fingerprints_its_inputs",
               {"frame", "manifest", "units", "embeddings"}
               <= set((m_before.get("inputs") or {})),
               f"inputs={sorted((m_before.get('inputs') or {}))}")
        fz_p = os.path.join(dset, f"ws1_global_frame_native{D}.npz")
        fz = dict(np.load(fz_p))
        rng_f = np.random.default_rng(99)
        Qn, _ = np.linalg.qr(rng_f.standard_normal((D, D)))   # DIFFERENT frame,
        fz["components"] = np.ascontiguousarray(               # same r and c_G
            Qn[:, :int(fz["r"])].T, dtype=np.float32)
        np.savez_compressed(fz_p, **fz)
        e_before = pd.read_parquet(os.path.join(
            dset, f"local_spectrum_profiles_{tag}.parquet"))["erank"].to_numpy()
        r10 = _run_stage_subprocess(          # NO --force
            dset, empty_cert, D,
            ["profiles", "--n-match", "140", "--rank-cap", "16", "--chunk", "500",
             "--levels", "h3_r6", "h3_r7"], {"WS1_PREREG": prereg})
        m_after = json.load(open(meta_p))
        e_after = pd.read_parquet(os.path.join(
            dset, f"local_spectrum_profiles_{tag}.parquet"))["erank"].to_numpy()
        _check("rebuilt_frame_invalidates_the_profiles_checkpoint",
               r10.returncode == 0
               and m_after.get("skip_key") != m_before.get("skip_key")
               and not np.allclose(np.sort(e_before), np.sort(e_after)),
               "same r/c_G, different components -> recomputed, not 'up to date'")

        # 7. build_schemes honours the B19 alignment gate (concordance path)
        gate_called = {"n": 0}
        real_gate = interp_common.alignment_marker_gate

        def _fake_gate(*a_, **k_):
            gate_called["n"] += 1
            raise SystemExit("alignment gate")

        interp_common.alignment_marker_gate = _fake_gate
        try:
            build_schemes("unit_test", ("h3_r6",), ("stl",), 10,
                          [("h3_r6", "1")])
            gated = False
        except SystemExit:
            gated = True
        finally:
            interp_common.alignment_marker_gate = real_gate
        _check("build_schemes_calls_the_alignment_gate",
               gated and gate_called["n"] == 1,
               "the concordance path consumes the location-derived columns the "
               "marker protects and must gate on it, not only stage_profiles")

    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"[selftest] {'ALL PASS' if not fails else f'{len(fails)} FAILURES: {fails}'}"
          f"  ({time.time() - t0:.0f}s)")
    if fails:
        sys.exit(1)


# ===========================================================================
def main():
    argv = sys.argv[1:]
    if "--selftest" in argv:
        run_selftest()
        return
    if argv and argv[0] == "--certify":
        argv[0] = "certify"
    ap = argparse.ArgumentParser(
        description="s21 local spectrum: local dimensionality as a continuous "
                    "field (certification-gated)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    stage = argparse.ArgumentParser(add_help=False)
    stage.add_argument("--tag", default=None,
                       help="reduction tag (default: active, e.g. native4096)")
    stage.add_argument("--force", action="store_true")

    prof = sub.add_parser("profiles", parents=[stage],
                          help="matched-n per-unit eigen-decay profiles")
    simi = sub.add_parser("similarity", parents=[stage],
                          help="profile-space kNN + continuous embedding")
    conc = sub.add_parser("concordance", parents=[stage],
                          help="external-scheme concordance + per-unit novelty")
    rep_ = sub.add_parser("report", parents=[stage], help="summary + verdict")
    runp = sub.add_parser("run", parents=[stage],
                          help="profiles -> similarity -> concordance -> report")
    for p_ in (prof, runp):
        p_.add_argument("--levels", nargs="+", default=list(LEVELS_DEFAULT),
                        help="unit levels; each is analysed SEPARATELY (never "
                             "pooled) and must be pre-registered")
        p_.add_argument("--exploratory-levels", action="store_true",
                        help="allow levels absent from the WS1 pre-registration "
                             "(e.g. h3_r7); the run is then report-only and the "
                             "verdict is REFUSED")
        p_.add_argument("--n-match", type=int, default=N_MATCH_DEFAULT,
                        help="matched-n rung (MUST be a registered ladder rung)")
        p_.add_argument("--rows-per-capture", type=int, default=ROWS_PER_CAPTURE,
                        help="max rows one distinct capture may contribute "
                             "(registered default 1; another value leaves the "
                             "certified regime and refuses the verdict)")
        p_.add_argument("--rank-cap", type=int, default=PROFILE_RANK_CAP)
        p_.add_argument("--seed", type=int, default=config.RANDOM_STATE)
        p_.add_argument("--chunk", type=int, default=32_768)
    for p_ in (simi, runp):
        p_.add_argument("--representations", nargs="+", default=list(REPRESENTATIONS),
                        choices=list(REPR_ALL))
        p_.add_argument("--k-profile", type=int, default=K_PROFILE)
    for p_ in (conc, runp):
        p_.add_argument("--schemes", nargs="+", default=list(SCHEMES_DEFAULT))
        p_.add_argument("--n-perm", type=int, default=N_PERM_DEFAULT)
        p_.add_argument("--k-geo", type=int, default=K_GEO)
        p_.add_argument("--permanova-cap", type=int, default=PERMANOVA_UNIT_CAP)
        p_.add_argument("--alpha-q", type=float, default=ALPHA_Q)
    conc.add_argument("--representations", nargs="+", default=list(REPRESENTATIONS),
                      choices=list(REPR_ALL))

    q = sub.add_parser("query", parents=[stage],
                       help="similarity-to-query surface for one unit")
    q.add_argument("--unit", required=True,
                   help="'<level>/<unit>' or a bare unit id")
    q.add_argument("--representation", default="cum", choices=list(REPR_ALL))

    cert = sub.add_parser("certify", help="known-answer battery (THE gate)")
    cert.add_argument("--scale", choices=("full", "tiny"), default="full")
    cert.add_argument("--seed", type=int, default=None)
    cert.add_argument("--n-match", type=int, default=None,
                      help="certify THIS matched-n regime (must equal the run's)")
    cert.add_argument("--p", type=int, default=None,
                      help="certify THIS residual rank (= r_prof - c_G of the run)")
    cert.add_argument("--rows-per-capture", type=int, default=None,
                      help="certify THIS capture cap (registered default 1)")
    cert.add_argument("--force", action="store_true")
    cert.add_argument("--out", default=None,
                      help="cert dir (default $LOCAL_SPECTRUM_CERT_DIR or "
                           "outputs_synthetic/local_spectrum_battery)")
    sub.add_parser("status", help="certification + artifact status")
    sub.add_parser("selftest", help="tiny CPU battery + e2e plumbing test")

    a = ap.parse_args(argv)
    if a.cmd == "selftest":
        run_selftest()
        return
    if a.cmd == "certify":
        rep = run_certify(out_dir=a.out, scale=a.scale, seed=a.seed,
                          force=a.force, n_match=a.n_match, p=a.p,
                          rows_per_capture=a.rows_per_capture)
        sys.exit(0 if rep.get("certified") else 1)
    if a.cmd == "status":
        ok, msg, _ = certification_status()
        print(f"[s21ls] certification: {'CERTIFIED' if ok else 'NOT CERTIFIED'} — {msg}")
        tag = config.active_reduction_tag()
        for p_ in (profiles_path(tag), embedding_path(tag), novelty_path(tag),
                   concordance_path(tag), report_path(tag)):
            print(f"[s21ls]   {'present' if os.path.exists(p_) else 'absent '}: {p_}")
        return

    tag = a.tag or config.active_reduction_tag()
    # --force propagates to EVERY stage of a `run`: rebuilding only the first
    # stage left the later ones reusing artifacts built against the old inputs.
    if a.cmd in ("profiles", "run"):
        stage_profiles(tag, tuple(a.levels), a.n_match, a.rank_cap, a.seed,
                       a.chunk, force=a.force,
                       rows_per_capture=a.rows_per_capture,
                       exploratory_levels=a.exploratory_levels)
    if a.cmd in ("similarity", "run"):
        stage_similarity(tag, tuple(a.representations), a.k_profile,
                         force=a.force)
    if a.cmd in ("concordance", "run"):
        stage_concordance(tag, tuple(a.representations), tuple(a.schemes),
                          a.n_perm, a.k_geo, a.permanova_cap, a.alpha_q,
                          getattr(a, "seed", config.RANDOM_STATE),
                          force=a.force)
    if a.cmd in ("report", "run"):
        stage_report(tag, force=a.force)
    if a.cmd == "query":
        stage_query(tag, a.unit, a.representation, force=a.force)


if __name__ == "__main__":
    main()
