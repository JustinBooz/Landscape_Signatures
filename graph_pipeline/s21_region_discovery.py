"""s21_region_discovery — regions discovered from spatial FIELDS via transition zones.

===============================================================================
WHAT THIS IS
===============================================================================
Discover *regions of the territory* as coherent areas delimited by measured
TRANSITION ZONES in a spatial field, in the THREE variants the user registered
(v2/GEOMETRY_COMPLETION_PLAN.md, USER DECISIONS D1-D3, 2026-08-10):

    R_dim    — segmented from the LOCAL-DIMENSION field alone   (complexity regions)
    R_grad   — segmented from the VISUAL-GRADIENT field alone   (appearance regions)
    R_joint  — segmented in the joint (dimension, gradient) feature space

All three are produced, registered and COMPARED. Which is "more meaningful" is
decided by evidence (stability, agreement, downstream coherence), never by
assumption. The DISSOCIATION between R_dim and R_grad — places where appearance
turns over without complexity changing, and vice versa — is a first-class
registered output, not a nuisance.

Because D1 makes discovered regions gate the caption budget, this step also
emits the FINEST COMMON REFINEMENT of the three regionalizations: caption
allocation is sized against the refinement so no variant is pre-judged.

*** NAMING / NUMBER COLLISION — READ THIS ***
`s21_equivalence_mde.py` already occupies the "s21" step number, and
v2/GEOMETRY_COMPLETION_PLAN.md §4.1 registers this instrument under the name
`s27_dimension_regions`. This file was created at the path the coordinator
asked for (`s21_region_discovery.py`); the FILE name does not collide, the STEP
NUMBER does. Every artifact this module writes is prefixed `s21regions_` so no
registered artifact of any other step can be touched. Renaming this module to
`s27_region_discovery.py` is a one-line change (`ART_PREFIX`) and should be
decided by the user, not silently by a lane.

===============================================================================
THE OBJECT (adjudicated against the standing charting contract)
===============================================================================
`v2/design_manifold_charting.md` prohibits calling embedding-space chart
boundaries "discovered regions". That prohibition is about reifying seams in
the MANIFOLD. This step delineates TERRITORY, from a measured geographic field,
with boundaries that carry their own null, their own uncertainty and their own
nuisance attribution. Stated wherever regions are reported:

    a continuous manifold can support a territory with measured boundaries;
    these are boundaries in the territory, not seams in the manifold.

===============================================================================
D3 — THE CAPTURE CONFOUND IS A HARD PRECONDITION, AND THE GATE IS A MEASUREMENT
===============================================================================
The local-dimension field on disk samples UNIFORMLY OVER FRAMES inside a cell.
Swiss street imagery is captured along roads at wildly uneven density, so a
cell's estimate is dominated by whichever road was photographed most (~7x
effective-rank swing from capture count alone at identical planted dimension,
s26 `burst` arm). Regions discovered from that field would partly map where
vehicles drove — and via D1 that bias would decide which places get described.

*** AN ATTESTATION IS NOT A COMPENSATION. *** The first fix — one frame per
capture — was MEASURED INERT on real data: rho(local dimension, capture count)
moved 0.336 -> 0.344 (UP) and the stratified and uniform fields correlated
0.993, because the NUMBER of distinct captures in a cell IS the coverage
variable. A field produced that way would still have carried
`capture_stratified: true`. The correct compensation is a MATCHED STRATUM
COUNT (a FIXED number of distinct captures drawn per cell; cells with too few
are EXCLUDED, never padded) — and the only way a consumer can tell the two
apart is to read the NUMBERS.

So this module gates on measurement, twice over. A channel is consumable only if
  (1) the PRODUCER's own emitted diagnostic for the exact column being consumed,
      and
  (2) this module's INDEPENDENT re-measurement on the analysis lattice (the
      field as actually consumed, fill copies included, against per-cell capture
      counts from the manifest),
are both at or below the registered bar MAX_CAPTURE_RHO (see the constant for
the full justification of the number). `capture_stratified: true` is recorded
and ignored. Where a producer states a STRICTER bar of its own, the stricter
number governs. BOTH channels are gated — the dimension field and the
visual-gradient field — because R_grad and R_joint feed the caption budget under
D2. The qualifying fraction and the excluded-unit count travel with the gate
into every report: resolution was traded for unbiasedness (h3_r6 ~5 km, 67.9%
of cells qualify, over h3_r7 ~2.7 km at 7.3%) and hiding the cost would undo
the point of paying it.

THE SIDECAR CONTRACT (producer writes, this module reads) is defined ONCE, in
`graph_pipeline/field_provenance.py`, and imported by both sides:
    file    <field parquet path> + ".provenance.json"
    schema  "field_provenance/1"  (the `landscape.field_provenance` dialect of
            s16b_gradient_scene_weighted.py is adapted on read)
    keys    sampling.mode / sampling.stratum_kind / sampling.n_strata_matched
            qualification.n_units_total / n_units_qualified / frac_qualified /
                          exclusion_rule
            capture_confound[<value_col>].spearman_vs_n_captures / n_units
A missing, unreadable or incomplete sidecar is a REFUSAL, not a default.
Producers: `field_provenance.write_provenance(...)`, which validates before it
writes so an invalid sidecar can never reach disk.

`--compensation residualize` is an explicit, badged fallback (the failing
channel is residualized on log capture count, s16-style) and `--compensation
none` is an explicit, badged override. BOTH refuse the verdict. The confound
diagnostic is computed and reported in EVERY mode, including the compliant one.

===============================================================================
TRANSITION ZONES — the certified estimator, reused not reinvented
===============================================================================
Channel 1 (isotropic, s16's estimator core verbatim):
    g_i = median_j[ max(d_ij - nugget, 0) / h_ij ]
the robust through-origin slope of the above-nugget variogram. On an image
field d_ij is the embedding distance; on a site field it is |z_i - z_j| (or the
Euclidean norm over channels for R_joint). The function is looked up as
`rigor.above_nugget_slope` when that shared core lands (plan §4.1 lifts it out
of `s16_gradient_field.py`) and falls back to a local copy of the identical
expression until then — `selftest` asserts the two agree bit-for-bit.

The NUGGET is not taken from the shortest lag class (on a lattice the 1-ring
already carries real field variation, so that would over-subtract). It is the
h->0 intercept of the certified `rigor.empirical_variogram`, converted from the
semivariance scale to the distance scale by nugget_dist = sqrt(2 * gamma_0).

Channel 2 (oriented half-plane contrast, the channel a segmenter actually
needs): for each of M orientations, split the disc into two half-planes and
take the standardized difference of the two half-means; the max over
orientations gives edge STRENGTH and edge NORMAL. Its permutation null is
exact by construction (balanced splits of the same disc, same sizes, zero
geographic lag, zero sample sharing).

===============================================================================
THE NULL — and why the existing edge flag is not one
===============================================================================
`s16_gradient_field.py` flags edges as `gradient_corrected >= quantile(1 -
edge_pct/100)`: a FIXED FRACTION of cells is always labelled "edge", whether or
not any real break exists. A perfectly smooth ramp yields exactly 10% "edges".
That defect is inherited by anything built on it and is replaced here by a
two-layer null.

  N1 — per-site balanced-split null (estimator noise).
      M random balanced bipartitions of the SAME disc, at the SAME sizes as
      each orientation's split, scored as max-over-orientations against
      max-over-the-same-number-of-random-splits, so the maximization is paid
      for exactly. Answers: "is there ANY contrast here above estimator
      noise?" BH-FDR across sites; the n_eff deflation is reported beside it.
      N1 alone CANNOT separate a break from a smooth ramp — a ramp beats a
      random split everywhere. Hence N2.

  N2 — matched SMOOTH-FIELD simulation (THE ramp discriminator).
      Simulate stationary Matern Gaussian fields on the SAME lattice — same
      roughness, no breaks — and run the identical edge pipeline on each.
      Three design choices, each forced by a measured failure of the obvious
      alternative (all numbers from the battery, 2026-08-10):

      (i)  MODEL: a Matern with a FITTED smoothness nu, not an exponential.
           An exponential covariance is non-differentiable at the origin, so
           its realizations are locally far rougher than a real smoothed field;
           a structureless control then produced 10% "transition" cells.
      (ii) SCOPE + ESTIMATOR: fitted to a ROBUST (median) variogram over lags
           <= 2.5 x the disc radius — the scales the edge statistic actually
           reads. Fitting the classical mean estimator over the whole domain
           handed the null the break's own variance and made the instrument
           blind to a 3-sigma step.
      (iii) READOUT: every field (observed and simulated) is divided by its OWN
           median contrast before comparison, so a first-order misfit of the
           covariance model cannot masquerade as structure. This alone took the
           false-positive rate on a structureless field from 4/14 to 0/14 with
           no loss of power.

      Why not the alternatives:
        * spatial permutation destroys the autocorrelation -> every lag looks
          like a break -> anti-conservative in the opposite direction;
        * a torus shift preserves the breaks -> no power against them at all;
        * a block bootstrap resamples the observed field, so a real break is
          resampled INTO the null -> it measures uncertainty, not existence
          (it IS used here for stability, which is what it is good for);
        * a PHASE-RANDOMIZED surrogate preserves the variogram exactly, which
          is attractive, but it also inherits the break's own spectral energy
          and can place an equal edge anywhere: 10-25% of surrogate draws
          matched a planted 3-sigma step. It ships as a corroboration arm
          (`--null-model surrogate`), never as the verdict.

      MEASURED OPERATING CHARACTERISTICS (`certify-rates`, 40x26 lattice,
      1 km pitch, R=3.5 km, 99 simulations, alpha=0.05, 8 seeds per arm):
        structureless field   0/8 fire   (p 0.24 - 1.00)
        smooth wave field     0/8 fire   (p 1.00)
        linear ramp           0/8 fire   (p 1.00)   <- the certification arm
        planted 3.0-sigma step 8/8 fire  (p 0.01)
        planted 0.7-sigma step 8/8 fire  (p 0.01)
      Boundary localization on the firing arms: 0.89-1.00 of transition cells
      inside the disc-resolution band around the planted break.
      Those numbers are for a field read DIRECTLY off the lattice. The field
      this instrument actually consumes is not — see the next section.

  N2 MUST BE CERTIFIED ON THE INGESTION PATH, NOT ON THE LATTICE.
      R_dim is measured at sparse SITES (h3 cells: ~1 per 7.8 analysis cells on
      the r7 field; ~1 per 24 on the r6 probe) and NEAREST-FILLED onto the
      lattice, so ~87-96% of the consumed values are copies and the field is
      piecewise-constant with Voronoi seams. A null simulated on the dense
      lattice is smooth at 1 km and has no seams, so the seams read as
      structure. Two routes were available: (i) simulate at site level and apply
      the identical fill; (ii) test at site level and map regions back. (i) is
      implemented — the object tested must be the object consumed, and
      segmentation, contiguity and the boundaries themselves are lattice
      objects, so (ii) would leave the seam artefact untested. See
      `channel_null_sims`.

      MEASURED, `certify-ingestion --seeds 24` (40x26, 1 km, R=3.5 km, 99 sims,
      ~1 site per 7.8 cells, 87-88% fill copies, alpha = 0.05 so a calibrated
      instrument fires on ~1 in 20 structureless fields BY CONSTRUCTION):

        arm                    direct   filled+LEGACY null   filled+FIXED null
        irregular (Poisson) tiles
          structureless         0/24         7/24 (29%)         2/24 (8%)
          smooth wave           0/24         0/24               0/24
          linear ramp           0/24         0/24               0/24
          step 3.0 sigma       24/24        24/24              24/24
          step 0.7 sigma       24/24        24/24              24/24
        near-regular (hex, 10% thinned) tiles
          structureless         0/24         1/24               1/24
          all other arms      identical to the Poisson block

      At 48 seeds the structureless arm reads 11/48 (23%) legacy vs 3/48 (6.3%)
      fixed on Poisson tiles, and 8/48 vs 5/48 on hex tiles. So: the legacy null
      is anti-conservative by 4-5x on the support the field actually has, the
      fix returns it to the nominal 5% (6.3% is inside the binomial noise of 48
      draws), and power is untouched at 48/48 on both planted steps. Tile
      IRREGULARITY is what drives the defect, which is why the certification
      runs both geometries and quotes both.

  The threshold is the (1 - alpha_field) quantile of the POOLED SIMULATED edge
  statistics — "sharper than a smooth field of this roughness ever gets" — not
  a quantile of the observed field. The exceedance fraction is an OUTPUT, never
  an input.

  *** "NO BOUNDARIES EXIST" IS A LEGITIMATE OUTCOME. *** When the observed
  transition count does not beat its own simulated null, `verdict =
  "no_boundaries"`, `n_regions_supported = 0`, and every emitted region carries
  `null_supported = False`. Regions are still written (downstream needs a
  partition to fall back on) but nothing is licensed to call them regions. The
  `ramp` arm of the certification battery asserts exactly this.

===============================================================================
SEGMENTATION — contiguity by construction
===============================================================================
Primary: WATERSHED as a minimum-spanning-forest on the 8-neighbour cell
adjacency graph with edge weight w(i,j) = max(E_i, E_j) (the pass height).
Cutting the top (n - K) MST edges yields the K-region partition; the whole
ladder is nested by construction and every boundary carries its saliency (the
merge weight). This is the drop-of-water watershed (Cousty et al.'s
watershed-cut equivalence), computed with scipy's sparse MST — no skimage
dependency, no dense matrix, deterministic under a rank tie-break.

Comparator: contiguity-constrained WARD agglomeration (sklearn, connectivity =
the same adjacency) on the FEATURE values. Skipped loudly if sklearn is absent.

Why watershed is primary, stated because the plan requires the reason:
  (i)  it segments the MEASURED TRANSITION FIELD, so the object the null tests
       and the object the segmenter cuts are the SAME quantity;
  (ii) contiguity is intrinsic (an MST on the adjacency graph), not a post-hoc
       constraint;
  (iii) it carries no size prior, so a Mittelland/Ticino size asymmetry is
       representable — spectral/Ncut is excluded for exactly the opposite
       reason;
  (iv) it yields the full merge hierarchy for free, so "which K" becomes a
       measured question instead of a chosen one.
Ward is kept as a comparator *because it fails differently* (feature-first,
with a variance/compactness prior): agreement between an edge-first and a
feature-first route is evidence that does not come from shared machinery.
Known weakness carried forward: single-linkage-style chaining can shave
slivers. Region sizes are reported, undersized regions are merged under a
registered rule (never dropped), and BOTH the raw and merged partitions ship.

Primary level rule (pre-registered, not chosen by inspection):
    primary_level = the FINEST K in the ladder at which EVERY boundary of the
    partition is null-supported.
NOTE the plan's prose says "coarsest"; monotonically the supported-K set is a
prefix of the ladder, so "coarsest" would always select K = the number of
connected components and no instrument would ever emit more than one region.
"Finest" is implemented; the discrepancy is flagged for the user below.

===============================================================================
STAGES / CLI
===============================================================================
  fields       common analysis lattice, field resampling, per-cell frame/scene/
               capture counts, the D3 compensation gate + confound diagnostic
  transitions  variogram fits, both edge channels, the N1 per-site null
  null         N2 simulations, the null-calibrated threshold, the transition set
  segment      watershed hierarchy (+ Ward comparator), regions, boundaries
  compare      ARI / VI / boundary agreement, dissociation map, finest common
               refinement
  report       json + md, verdict (or its refusal)
  run          all of the above, in order
  status       artifact + gate status
  selftest     the known-answer battery (CPU, small, ~8 s; 65 checks)
  certify-rates EXTENDED multi-seed false-positive rate + power (minutes).
               Re-run after ANY change to the estimator, the null or the readout
               and copy the numbers back into this docstring.
  certify-ingestion  the same battery run THROUGH the nearest-fill ingestion
               path — direct vs legacy-null vs fixed-null, both site geometries,
               side by side. This is the one that certifies the null for the
               field this instrument actually consumes (~80 s at 24 seeds).

CHECKPOINTS ARE KEYED TO THE INPUT (not just to the reduction tag). Every
artifact name carries an 8-hex fingerprint of the input fields (path + size +
mtime + their sidecars) and every parameter that enters the estimator, the null
or the segmentation, so re-running with a different `--dim-field` can neither
silently reuse nor overwrite the previous field's regions — the failure mode
before 2026-08-10. `s21regions_inputs_<tag>.json` maps each fingerprint to the
exact inputs that made it; `status` prints the fingerprint for the arguments you
pass and lists the others on disk.

Artifacts (all prefixed `s21regions_`, suffixed `_<reduction tag>_<fingerprint>`):
  cells.parquet             one row per analysis cell: field values, both edge
                            channels, N1 p/q, N2 transition flag + null z,
                            per-cell frame/scene/capture counts, primary-level
                            region ids, dissociation class + score, refinement id
  assignment_cells.parquet  long format (variant, method, level_k, cell_code,
                            region_label, region_id) — every ladder level
  summary.parquet           one row per (variant, method, level, region)
  boundaries.parquet        one row per region-pair boundary, with saliency,
                            transition fraction and its support flag
  refinement.parquet        the FINEST COMMON REFINEMENT = the caption-budget unit
  fields / transitions / null / segment / agreement .json   stage records
  report.{json,md}          verdicts (or their refusal) + the whole design record

Run (production is launched by the coordinator, through the memory-gated queue):
  LANDSCAPE_VARIANT=7b_v2 REDUCTION_TAG=native4096 \
    conda run -n baukultur_vpr python s21_region_discovery.py run \
      --dim-field <capture-stratified sites parquet> --dim-value-col <col>

Self-test (fast, CPU-only, safe to run anywhere):
  conda run -n baukultur_vpr python s21_region_discovery.py selftest
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import rigor  # noqa: E402
# THE SIDECAR CONTRACT, shared with the producer (s19c_capture_stratified.py).
# Imported, never re-implemented: if the producer's keys and the consumer's gate
# drift apart, the gate silently stops gating. A failure to import is fatal.
import field_provenance as fprov  # noqa: E402

logger = config.setup_logging("s21_region_discovery")

BASE = os.path.dirname(os.path.abspath(__file__))
ART_PREFIX = "s21regions"          # every artifact this module writes; see the
                                   # naming-collision note in the docstring.

# ---------------------------------------------------------------------------
# REGISTERED CONSTANTS (echoed into every report; amend HERE, never at a call
# site). Changing any of these changes the instrument, not a knob.
# ---------------------------------------------------------------------------
VARIANTS = ("R_dim", "R_grad", "R_joint")
VARIANT_CHANNELS = {"R_dim": ("dim",), "R_grad": ("grad",), "R_joint": ("dim", "grad")}
METHODS = ("watershed", "ward")
PRIMARY_METHOD = "watershed"

PITCH_M = 1000.0            # analysis lattice pitch (LV95 metres). 1 km matches
                            # the registered gradient grid, so R_grad is
                            # resampled by identity and only R_dim is regridded.
DISC_R_M = 4000.0           # neighbourhood radius for both edge channels
H_MIN_FRAC = 0.5            # lag floor as a fraction of the pitch (includes the
                            # 1-ring at h = pitch)
N_ORIENT = 8                # M: half-plane orientations, theta = pi*m/M
MIN_SIDE = 4                # a half-plane needs this many cells to be scored
MIN_NEIGHBORS = 12          # a site with fewer valid neighbours is NaN + counted
NUGGET_FIT_MAX_FRAC = 2.5   # variogram lags <= this x pitch feed the h->0 fit
SITE_NULL_DRAWS = 99        # N1 balanced-split replicates per site
N_SIM_DEFAULT = 99          # N2 variogram-matched simulations
ALPHA_FIELD = 0.01          # N2 pooled-null quantile defining the edge threshold
ALPHA_Q = 0.05              # BH-FDR level for the N1 per-site test
NULL_MODEL = "matern"       # PRIMARY N2 generator; "surrogate" (phase
                            # randomization) is the corroboration arm and is
                            # measured to be underpowered against a single
                            # dominant break — see simulate_matched_fields.
T_MIN = 1.25                # registered EFFECT FLOOR, in units of the field's
                            # OWN MEDIAN contrast (the self-normalized scale).
                            # A transition cell must clear the null threshold
                            # AND be at least 25% above the field's typical
                            # contrast, so a null that is merely tight can never
                            # manufacture boundaries.
MIN_TRANSITION_CELLS = 25   # registered floor on the transition set size
MIN_TRANSITION_FRAC = 0.002 # ... and on its fraction of the support
K_LADDER = (2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)
BOUNDARY_SUPPORT_FRAC = 0.5  # a region boundary is supported when at least this
                             # fraction of its adjacency edges touch a
                             # transition cell AND its saliency clears the
                             # null-calibrated threshold
MIN_COMPONENT_CELLS = 10    # an ISLAND of the adjacency graph smaller than this
                            # is excluded from segmentation and counted. Measured
                            # on the real v2 7B lattice: the gradient support has
                            # 76 connected components, of which 68 are specks
                            # under 10 cells holding 148 cells in total. Left in,
                            # they force every ladder level to at least 76
                            # regions and hijack the hierarchy; they can also
                            # never carry a measured boundary, since they share
                            # no adjacency edge with anything.
MIN_REGION_CELLS = 4        # undersized regions are MERGED (never dropped)
MIN_REFINEMENT_CELLS = 4    # ... same rule for refinement parts
STABILITY_DRAWS = 25        # nugget-scale perturbation replicates for the
                            # per-level stability ARI
NEFF_BLOCK_M = None         # set at run time to the fitted variogram range
CONNECTIVITY = 8            # cell adjacency (8-neighbour; 4 available via CLI)
JOINT_WEIGHTS = (1.0, 1.0)  # (dim, grad) weights AFTER robust standardization.
                            # Equal weight is the registered default; R_joint is
                            # a THIRD MEASUREMENT, not a better one.

COMPENSATION_MODES = ("require_stratified", "residualize", "none")
COMPLIANT_COMPENSATION = "capture_confound_below_bar"

# --- D3, THE MEASUREMENT GATE ------------------------------------------------
# The registered bar on the capture confound: |Spearman(field value, capture
# count)|. A field may be consumed only when BOTH the producer's own emitted
# measurement (the sidecar) AND this module's independent re-measurement on the
# analysis lattice are at or below it.
#
# WHY 0.10, stated so it can be argued with:
#   * it is 3.4x BELOW the measured uncompensated value (rho = 0.336 uniform,
#     0.344 under the inert one-frame-per-capture attempt, 2026-08-10), so the
#     bar cannot be cleared by a nudge — it demands a real reduction;
#   * rho^2 <= 1% — at most one percent of the field's RANK variance can be
#     shared with capture density. The boundary test only licenses a transition
#     whose contrast exceeds the field's own median contrast by T_MIN = 25%, so
#     a residual tilt of 0.1 sd across the whole country cannot manufacture one;
#   * it is the SAME bar the field producers already registered and self-gate on
#     (`s16b_gradient_scene_weighted.py` writes `gate.bar_abs_rho = 0.1` into its
#     sidecar), so producer and consumer cannot disagree about what "clean"
#     means. A consumer bar looser than the producer's would silently re-admit
#     what the producer refused;
#   * it is attainable, and a bar that cannot be met is a bar that gets waived:
#     the scene-weighted gradient already measures 0.097 over all cells and
#     0.130 on the qualifying subset, so 0.10 sits inside the range that real
#     compensation reaches rather than beyond it.
# CAPTURE_RHO_WARN is a badge, not a gate: between it and the bar the field is
# consumed but stamped `marginal` in every artifact.
MAX_CAPTURE_RHO = 0.10
CAPTURE_RHO_WARN = 0.05

# --- D5, THE NULL'S INGESTION PATH -------------------------------------------
# R_dim is not measured on the analysis lattice: it is measured at ~3.7k sparse
# SITES and nearest-filled onto ~28k cells (~87% of cells are copies), which
# makes the consumed field piecewise-constant with Voronoi seams. A null
# simulated directly on the dense lattice has no seams, so the seams read as
# structure. Measured on a structureless field, 6 seeds: 0/6 false positives
# direct, 1/6 after nearest-fill (p_T1 down to 0.02).
#   source_then_fill : (DEFAULT) simulate at the SOURCE cells and push the
#                      simulation through the IDENTICAL fill map, so the
#                      tessellation's short-lag roughness is in the null too.
#   filled_lattice   : the legacy path, MEASURED DEFECTIVE. Retained only so the
#                      battery can quote the before/after. Selecting it badges
#                      the report and REFUSES the verdict.
NULL_INGESTION_MODES = ("source_then_fill", "filled_lattice")

# The default dimension-field source. It is EXPLORATORY (s19x) and is NOT
# capture-stratified, so a default run refuses under D3 and says so.
DEFAULT_DIM_FIELD = "ws1_unit_geometry_r7.parquet"
DEFAULT_DIM_VALUE_COL = "rank90_n1000"   # the matched-n estimator (s19x rule)
DEFAULT_GRAD_FIELD = "gradient_field_grid.parquet"
DEFAULT_GRAD_VALUE_COL = "gradient_corrected"


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
def out_dir():
    """WRITE directory. S21_OUT overrides (selftest / dry-run isolation); under
    a *_v2 variant the override is still forced through the v1-write guard."""
    return os.environ.get("S21_OUT") or config.OUTPUT_DIR


def input_dir():
    """READ directory for default input fields — always the variant dir, never
    the S21_OUT write override (a redirected output must not silently redirect
    where the inputs are looked for)."""
    return config.OUTPUT_DIR


def art(name, tag):
    p = os.path.join(out_dir(), f"{ART_PREFIX}_{name}_{tag}")
    if os.environ.get("S21_OUT") is None:
        try:
            import interp_common
            interp_common.assert_v2_write_dir(p, what=f"s21 {name}")
        except ImportError:      # pragma: no cover - interp_common always present
            pass
    return p


def _write_parquet(df, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_parquet(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)
    logger.info(f"wrote {path} ({len(df):,} rows)")


def _write_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1, default=_json_default)
    os.replace(path + ".tmp", path)
    logger.info(f"wrote {path}")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        v = float(o)
        return None if not np.isfinite(v) else v
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


# ---------------------------------------------------------------------------
# The reused estimator core (s16). Prefers the shared implementation the plan
# lifts into rigor; falls back to a byte-identical local copy until it lands.
# ---------------------------------------------------------------------------
def _above_nugget_slope_local(d, h, nugget):
    """s16_gradient_field.py's estimator, verbatim:
        g = median( max(d - nugget, 0) / h )
    `d` and `h` are 1-D arrays of pair distances (representation, geographic).
    """
    d = np.asarray(d, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64)
    if d.size == 0:
        return float("nan")
    return float(np.median(np.maximum(d - nugget, 0.0) / h))


above_nugget_slope = getattr(rigor, "above_nugget_slope", None) or _above_nugget_slope_local
ABOVE_NUGGET_SOURCE = ("rigor.above_nugget_slope"
                       if getattr(rigor, "above_nugget_slope", None) is not None
                       else "s21 local copy of the s16 core (rigor core not yet lifted)")


def above_nugget_slope_rows(D, H, nugget, mask):
    """Row-wise `above_nugget_slope` over a padded (n, q) neighbour block.

    D, H : (n, q) pair distances / lags; mask : (n, q) validity.
    Returns (n,) float32, NaN where a row has no valid pair.
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.maximum(D - nugget, 0.0) / np.where(H > 0, H, np.nan)
    r = np.where(mask, r, np.nan)
    allnan = ~np.any(mask, axis=1)
    out = np.full(D.shape[0], np.nan, np.float64)
    if (~allnan).any():
        out[~allnan] = np.nanmedian(r[~allnan], axis=1)
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Robust standardization
# ---------------------------------------------------------------------------
def robust_z(v):
    """Median / (1.4826 * MAD) standardization; falls back to sd when MAD = 0."""
    v = np.asarray(v, dtype=np.float64)
    ok = np.isfinite(v)
    if ok.sum() < 3:
        return np.full(v.shape, np.nan), {"center": None, "scale": None, "n": int(ok.sum())}
    med = float(np.median(v[ok]))
    mad = float(np.median(np.abs(v[ok] - med))) * 1.4826
    if not np.isfinite(mad) or mad <= 0:
        mad = float(np.std(v[ok]))
    if not np.isfinite(mad) or mad <= 0:
        mad = 1.0
    z = np.where(ok, (v - med) / mad, np.nan)
    return z, {"center": med, "scale": mad, "n": int(ok.sum())}


# ---------------------------------------------------------------------------
# Field ingestion
# ---------------------------------------------------------------------------
def _provenance(path, value_col):
    """Read `<path>.provenance.json` through the SHARED contract.

    Returns (prov_or_None, status_dict). A missing sidecar is not an error here
    — it is a fact handed to the D3 gate, which decides. A sidecar that EXISTS
    but does not satisfy the contract is recorded as `invalid` with the reason;
    it is never silently treated as absent.
    """
    p = fprov.sidecar_path(path)
    st = {"sidecar_path": p, "present": os.path.exists(p), "valid": None,
          "error": None, "contract": fprov.SCHEMA}
    if not st["present"]:
        return None, st
    try:
        prov = fprov.read_provenance(path, value_col=value_col, required=True)
    except fprov.ProvenanceError as e:
        st["valid"] = False
        st["error"] = str(e)
        logger.warning(f"[s21] provenance sidecar present but NOT CONFORMING: {e}")
        return None, st
    st["valid"] = True
    st["sampling_mode"] = prov["sampling"]["mode"]
    st["frac_qualified"] = float(prov["qualification"]["frac_qualified"])
    return prov, st


def load_site_field(path, value_col, x_col=None, y_col=None, level_col="level",
                    unit_col="unit", n_col="n", capture_col="n_distinct_captures"):
    """Load a field as sites: DataFrame(e, n, value, n_rows, n_captures) + meta.

    Two accepted layouts:
      (A) explicit coordinates: `x_col`/`y_col` name LV95 columns (the layout a
          metric-lattice field such as `dimfield_sites_*.parquet` will use);
      (B) h3 units: a `level` column like 'h3_r7' and a `unit` column carrying
          the h3 index as a decimal string or int (the s19/s19x layout). Unit
          centroids are converted h3 -> WGS84 -> EPSG:2056.
    """
    df = pd.read_parquet(path)
    prov, prov_status = _provenance(path, value_col)
    meta = {"path": os.path.abspath(path), "value_col": value_col,
            "n_rows_in": int(len(df)), "provenance": prov,
            "provenance_status": prov_status}
    if value_col not in df.columns:
        raise SystemExit(f"[s21] field {path}: value column {value_col!r} absent "
                         f"(have: {list(df.columns)[:25]})")
    if not (x_col and y_col):
        # auto-detect a coordinate pair before assuming the h3 layout, so a
        # metric-lattice field never has to be told where its coordinates are
        for cx, cy in (("e_center", "n_center"), ("lv95_easting", "lv95_northing"),
                       ("e", "n"), ("x", "y")):
            if cx in df.columns and cy in df.columns:
                x_col, y_col = cx, cy
                break
    if x_col and y_col:
        if x_col not in df.columns or y_col not in df.columns:
            raise SystemExit(f"[s21] field {path}: coordinate columns "
                             f"{x_col!r}/{y_col!r} absent")
        e = df[x_col].to_numpy(np.float64)
        n = df[y_col].to_numpy(np.float64)
        meta["layout"] = "coords"
        meta["level"] = str(df[level_col].iloc[0]) if level_col in df.columns else None
    else:
        if unit_col not in df.columns:
            raise SystemExit(f"[s21] field {path}: neither explicit coordinates "
                             f"nor a {unit_col!r} column — cannot place the sites")
        levels = sorted(set(df[level_col].astype(str))) if level_col in df.columns else ["?"]
        if len(levels) > 1:
            raise SystemExit(f"[s21] field {path} mixes levels {levels}; levels are "
                             f"separate metric spaces and are never pooled — "
                             f"filter to one level first")
        e, n = _h3_units_to_lv95(df[unit_col])
        meta["layout"] = "h3"
        meta["level"] = levels[0]
    val = df[value_col].to_numpy(np.float64)
    n_rows = (df[n_col].to_numpy(np.float64) if n_col in df.columns
              else np.full(len(df), np.nan))
    n_cap = (df[capture_col].to_numpy(np.float64) if capture_col in df.columns
             else np.full(len(df), np.nan))
    ok = np.isfinite(e) & np.isfinite(n) & np.isfinite(val)
    meta["n_sites_finite"] = int(ok.sum())
    meta["n_sites_dropped_nonfinite"] = int((~ok).sum())
    if meta["n_sites_dropped_nonfinite"]:
        logger.warning(f"[s21] {os.path.basename(path)}: dropped "
                       f"{meta['n_sites_dropped_nonfinite']} non-finite sites (LOGGED, "
                       f"never silent)")
    sites = pd.DataFrame({"e": e[ok], "n": n[ok], "value": val[ok],
                          "n_rows": n_rows[ok], "n_captures": n_cap[ok]})
    meta["has_capture_column"] = bool(np.isfinite(n_cap).any())
    return sites, meta


def _h3_units_to_lv95(units):
    import h3
    import pyproj
    keys = []
    for u in units.astype(str).to_numpy():
        s = u.strip()
        keys.append(h3.int_to_str(int(s)) if s.isdigit() else s)
    lat = np.empty(len(keys)); lon = np.empty(len(keys))
    for i, k in enumerate(keys):
        try:
            la, lo = h3.cell_to_latlng(k)
        except Exception:
            la, lo = np.nan, np.nan
        lat[i], lon[i] = la, lo
    tr = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:2056", always_xy=True)
    e, n = tr.transform(lon, lat)
    return np.asarray(e, np.float64), np.asarray(n, np.float64)


def resample_to_lattice(sites, pitch, agg="mean"):
    """Bin sites onto the analysis lattice. Returns a per-cell frame.

    A source site coarser than the lattice (an h3 hex vs a 1 km cell) lands in
    exactly one cell here; the fill of the surrounding cells is done by
    `nearest_fill_within` so the assignment stays explicit and countable rather
    than being hidden inside an interpolator.
    """
    cx = np.floor(sites["e"].to_numpy() / pitch).astype(np.int64)
    cy = np.floor(sites["n"].to_numpy() / pitch).astype(np.int64)
    df = pd.DataFrame({"cell_x": cx, "cell_y": cy,
                       "value": sites["value"].to_numpy(),
                       "n_rows": sites["n_rows"].to_numpy(),
                       "n_captures": sites["n_captures"].to_numpy()})
    g = df.groupby(["cell_x", "cell_y"], observed=True).agg(
        value=("value", agg), src_rows=("n_rows", "sum"),
        src_captures=("n_captures", "sum"), n_sites=("value", "size")).reset_index()
    return g


def nearest_fill_within(target_xy, src_xy, src_val, max_dist_m):
    """Nearest-site fill with a HARD distance cap.

    Returns (values, dist, n_filled, src_idx) where `src_idx` is the index of
    the site each target took its value FROM (-1 where the cap left it NaN).
    That index is not a diagnostic: D5 requires the N2 null to be pushed
    through the IDENTICAL fill, so the map itself is an output.

    Cells beyond `max_dist_m` stay NaN and are counted — a field is never
    silently extrapolated across a coverage hole.
    """
    from scipy.spatial import cKDTree
    if len(src_xy) == 0:
        return (np.full(len(target_xy), np.nan), np.full(len(target_xy), np.inf), 0,
                np.full(len(target_xy), -1, np.int64))
    tree = cKDTree(src_xy)
    d, i = tree.query(target_xy, k=1, workers=-1)
    keep = d <= max_dist_m
    v = np.where(keep, src_val[i], np.nan)
    return v, d, int(np.isfinite(v).sum()), np.where(keep, i, -1).astype(np.int64)


# ---------------------------------------------------------------------------
# Lattice geometry: adjacency + neighbourhood blocks + oriented operators
# ---------------------------------------------------------------------------
def adjacency_edges(cell_x, cell_y, connectivity=CONNECTIVITY):
    """8- (or 4-) neighbour adjacency over a cell set. Returns (ia, ib) with ia<ib."""
    idx = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(cell_x, cell_y))}
    if connectivity == 4:
        offs = [(1, 0), (0, 1)]
    else:
        offs = [(1, 0), (0, 1), (1, 1), (1, -1)]
    ia, ib = [], []
    for (a, b), i in idx.items():
        for da, db in offs:
            j = idx.get((a + da, b + db))
            if j is not None:
                ia.append(i); ib.append(j)
    ia = np.asarray(ia, np.int64); ib = np.asarray(ib, np.int64)
    lo = np.minimum(ia, ib); hi = np.maximum(ia, ib)
    return lo, hi


def neighbor_block(xy, radius_m, h_min_m):
    """Padded neighbour block for every site: (idx, h, mask), no N x N.

    idx : (n, q_max) int32, -1 padding. h : (n, q_max) float32. mask : (n, q_max) bool.
    """
    from scipy.spatial import cKDTree
    tree = cKDTree(xy)
    lists = tree.query_ball_point(xy, r=radius_m, workers=-1)
    q_max = max((len(l) for l in lists), default=1)
    n = len(xy)
    idx = np.full((n, q_max), -1, np.int32)
    h = np.zeros((n, q_max), np.float32)
    mask = np.zeros((n, q_max), bool)
    for i, l in enumerate(lists):
        j = np.asarray(l, np.int64)
        j = j[j != i]
        if j.size == 0:
            continue
        d = np.hypot(xy[j, 0] - xy[i, 0], xy[j, 1] - xy[i, 1])
        keep = d >= h_min_m
        j, d = j[keep], d[keep]
        if j.size == 0:
            continue
        idx[i, :j.size] = j
        h[i, :j.size] = d
        mask[i, :j.size] = True
    return idx, h, mask


def oriented_operators(xy, nbr_idx, nbr_h, nbr_mask, n_orient=N_ORIENT,
                       min_side=MIN_SIDE):
    """Sparse mean-difference / mean operators for each half-plane orientation.

    For orientation m with normal (cos t, sin t), a site's disc splits into
    A = {j : (p_j - p_i).n > 0} and B = {... < 0}; neighbours exactly on the
    line are EXCLUDED (they are on the boundary and carry no side information).

    Returns lists over orientations of (S, U, a, b) where
        S @ z  = mean_A(z) - mean_B(z)     (n, ...)
        U @ z  = mean_{A u B}(z)
    and a, b are the per-site side sizes (0 when the site is unscored).
    """
    import scipy.sparse as sp
    n, q = nbr_idx.shape
    rows = np.repeat(np.arange(n), q)
    cols = nbr_idx.reshape(-1)
    valid = nbr_mask.reshape(-1)
    dx = np.zeros(rows.shape, np.float64); dy = np.zeros(rows.shape, np.float64)
    dx[valid] = xy[cols[valid], 0] - xy[rows[valid], 0]
    dy[valid] = xy[cols[valid], 1] - xy[rows[valid], 1]
    ops = []
    for m in range(n_orient):
        t = math.pi * m / n_orient
        s = np.zeros(rows.shape, np.float64)
        s[valid] = dx[valid] * math.cos(t) + dy[valid] * math.sin(t)
        sideA = valid & (s > 0)
        sideB = valid & (s < 0)
        a = np.bincount(rows[sideA], minlength=n).astype(np.int64)
        b = np.bincount(rows[sideB], minlength=n).astype(np.int64)
        ok = (a >= min_side) & (b >= min_side)
        a = np.where(ok, a, 0); b = np.where(ok, b, 0)
        keepA = sideA & ok[rows]
        keepB = sideB & ok[rows]
        wA = np.zeros(rows.shape); wB = np.zeros(rows.shape)
        wA[keepA] = 1.0 / a[rows[keepA]]
        wB[keepB] = 1.0 / b[rows[keepB]]
        S = sp.csr_matrix((wA[keepA | keepB] - wB[keepA | keepB],
                           (rows[keepA | keepB], cols[keepA | keepB])), shape=(n, n))
        tot = np.where(ok, a + b, 1)
        wU = np.zeros(rows.shape)
        wU[keepA | keepB] = 1.0 / tot[rows[keepA | keepB]]
        U = sp.csr_matrix((wU[keepA | keepB], (rows[keepA | keepB], cols[keepA | keepB])),
                          shape=(n, n))
        ops.append((S.astype(np.float64), U.astype(np.float64), a, b))
    return ops


def oriented_contrast(Z, ops):
    """Oriented half-plane contrast, max over orientations. THE edge statistic.

    C_i = max_m  || mean_A(Z) - mean_B(Z) ||  /  sqrt(1/a_m + 1/b_m)

    i.e. the half-disc mean difference divided by its DESIGN factor only (so
    sites with different neighbour counts are comparable) and NOT by the local
    within-disc variance. That local standardization was tried first and is
    wrong here: for a clean two-level step the within-disc variance IS the
    between-half variance, so the statistic saturates at ~sqrt(q) no matter how
    sharp the break, and a smooth field reaches the same ceiling. Measured
    consequence: a planted 3-sigma step and its null were separated by 5.48 vs
    5.45 and the arm could not certify. With the design factor alone the
    statistic has no ceiling.

    Returns (C, theta, best_m, a_best, b_best); C is in FIELD units x sqrt(n).
    """
    n, c = Z.shape
    best = np.full(n, -np.inf)
    best_m = np.full(n, -1, np.int32)
    for m, (S, U, a, b) in enumerate(ops):
        ok = (a > 0) & (b > 0)
        if not ok.any():
            continue
        D = S @ Z                                    # (n, c) half-mean difference
        with np.errstate(invalid="ignore", divide="ignore"):
            design = np.sqrt(1.0 / np.where(a > 0, a, 1) + 1.0 / np.where(b > 0, b, 1))
            t = np.linalg.norm(D, axis=1) / design
        t = np.where(ok & np.isfinite(t), t, -np.inf)
        upd = t > best
        best = np.where(upd, t, best)
        best_m = np.where(upd, m, best_m)
    theta = np.where(best_m >= 0, math.pi * best_m.astype(np.float64) / len(ops), np.nan)
    a_best = np.zeros(n, np.int64); b_best = np.zeros(n, np.int64)
    for m, (_, _, a, b) in enumerate(ops):
        sel = best_m == m
        a_best[sel] = a[sel]; b_best[sel] = b[sel]
    C = np.where(np.isfinite(best), best, np.nan)
    return C.astype(np.float64), theta, best_m, a_best, b_best


def self_normalize(C):
    """C divided by the field's OWN median contrast (the registered readout).

    Every comparison in this step is made on this scale, for a measured reason:
    the observed field and its simulated null are compared through a fitted
    covariance model, and any first-order misfit of that model (a slightly wrong
    sill or smoothness) shifts the observed and null contrasts by different
    constants. Dividing each field by its own median removes exactly that
    nuisance and leaves the question that matters — *is the top of this field's
    contrast distribution more extreme, relative to its own typical contrast,
    than a smooth field's is?* Measured on the battery, this took the
    false-positive rate on a structureless field from 4/14 to 0/14 while keeping
    6/6 detection of a planted step down to 0.7 sigma.
    """
    med = float(np.nanmedian(C))
    return C / max(med, 1e-12), med


def site_split_null(Z, nbr_idx, nbr_mask, ops, C_obs, best_m, n_draws=SITE_NULL_DRAWS,
                    seed=0, progress_every=20000):
    """N1: per-site balanced-split null p-value, paying for max-over-orientations.

    For each replicate: for EVERY orientation m draw a random split of the
    site's disc at that orientation's own (a_m, b_m) sizes, compute the same
    contrast, take the max over m. p = (#{null >= obs} + 1)/(R+1). Zero
    geographic lag, zero sample sharing, same sizes, same disc — so this is the
    exact permutation null for "is there ANY contrast here above estimator
    noise?" It cannot separate a break from a smooth ramp (a ramp beats a random
    split everywhere); that is what N2 is for.
    """
    rng = np.random.default_rng(seed)
    n, c = Z.shape
    sizes = np.stack([np.stack([a, b], axis=1) for (_, _, a, b) in ops], axis=1)  # (n,M,2)
    p = np.full(n, np.nan, np.float32)
    t0 = time.time()
    for i in range(n):
        if best_m[i] < 0 or not np.isfinite(C_obs[i]):
            continue
        js = nbr_idx[i][nbr_mask[i]]
        q = js.size
        if q < 2 * MIN_SIDE:
            continue
        Zi = Z[js]                                     # (q, c)
        nullmax = np.full(n_draws, -np.inf)
        for m in range(len(ops)):
            a, b = int(sizes[i, m, 0]), int(sizes[i, m, 1])
            if a <= 0 or b <= 0 or a + b > q:
                continue
            keys = rng.random((n_draws, q))
            order = np.argsort(keys, axis=1)
            A = order[:, :a]; B = order[:, a:a + b]
            D = Zi[A].mean(axis=1) - Zi[B].mean(axis=1)      # (R, c)
            tt = np.linalg.norm(D, axis=1) / math.sqrt(1.0 / a + 1.0 / b)
            nullmax = np.maximum(nullmax, np.where(np.isfinite(tt), tt, -np.inf))
        fin = np.isfinite(nullmax)
        if not fin.any():
            continue
        p[i] = (float((nullmax[fin] >= C_obs[i]).sum()) + 1.0) / (int(fin.sum()) + 1.0)
        if progress_every and (i + 1) % progress_every == 0:
            logger.info(f"    N1 site null {i+1:,}/{n:,} ({time.time()-t0:.0f}s)")
    return p


# ---------------------------------------------------------------------------
# Variogram fit + N2 simulation
# ---------------------------------------------------------------------------
def fit_variogram_model(xy, values, pitch, n_pairs=1_000_000, seed=0):
    """Empirical (certified) variogram -> exponential model (c0, c1, range_a).

    Two fitting decisions, both because the unconstrained 3-parameter fit failed
    loudly on the battery (it returned range = 168 km and sill = 2.3 x the
    sample variance on a field whose true range was 3 km, which made the N2
    null a rough white-noise field and blew the false-positive rate to 51%):

      1. **max lag is DOMAIN-AWARE** (one third of the domain diagonal, the
         standard geostatistical rule). An arbitrary 200 km cap on a 40 km
         domain fills the fit with empty / edge-dominated bins.
      2. **the total sill is FIXED to the sample variance** and only the nugget
         fraction (from the h->0 intercept) and the range are fitted. A
         variogram model whose sill contradicts the field's own variance cannot
         generate a matched null, and the 1-parameter range search is stable.

    Also returns the h->0 nugget on the DISTANCE scale used by the s16
    estimator core: nugget_dist = sqrt(2 * gamma_0).
    """
    ok = np.isfinite(values)
    span = math.hypot(np.ptp(xy[ok, 0]), np.ptp(xy[ok, 1])) if ok.sum() else pitch
    max_m = max(float(span) / 3.0, 4 * pitch)
    emp = rigor.empirical_variogram(xy[ok], values[ok], n_pairs=n_pairs,
                                    n_lags=24, min_m=pitch * 0.8,
                                    max_m=max_m, rng=seed)
    lags = np.asarray(emp["lags_m"], float)
    gam = np.asarray([np.nan if g is None else g for g in emp["gamma"]], float)
    cnt = np.asarray(emp["counts"], float)
    good = np.isfinite(gam) & (cnt > 30)
    var = float(np.nanvar(values[ok]))
    fit = {"empirical": emp, "n_lags_used": int(good.sum()), "max_lag_m": max_m,
           "sample_var": var}
    if good.sum() < 4:
        logger.warning("[s21] variogram: too few usable lags — nugget set to 0, "
                       "model falls back to (sill=var, range=2*pitch) (LOGGED)")
        fit.update({"c0": 0.0, "c1": var, "range_a": 2 * pitch,
                    "nugget_gamma": 0.0, "nugget_dist": 0.0, "degenerate": True,
                    "sill_total": var})
        return fit
    # h -> 0 intercept from the short-lag arm (count-weighted linear fit)
    short = good & (lags <= NUGGET_FIT_MAX_FRAC * pitch)
    if short.sum() >= 2:
        w = cnt[short] / cnt[short].sum()
        A = np.stack([np.ones(int(short.sum())), lags[short]], axis=1)
        AW = A * w[:, None]
        coef = np.linalg.lstsq(A.T @ AW, AW.T @ gam[short], rcond=None)[0]
        gamma0 = float(coef[0])
    else:
        gamma0 = float(np.nanmin(gam[good]))
    gamma0 = float(np.clip(gamma0, 0.0, min(float(np.nanmin(gam[good])), var)))
    c0 = gamma0
    c1 = max(var - c0, 1e-12)

    def model(h, a):
        return c0 + c1 * (1.0 - np.exp(-3.0 * h / max(a, 1e-9)))

    w = cnt[good] / cnt[good].sum()
    grid = np.geomspace(0.5 * pitch, max(lags[good].max(), 2 * pitch), 60)
    sses = np.array([float(np.sum(w * (model(lags[good], a) - gam[good]) ** 2))
                     for a in grid])
    a = float(grid[int(np.argmin(sses))])
    # --- NONPARAMETRIC covariance table for the N2 simulation ----------------
    # The parametric exponential model is kept as a DESCRIPTION (range, nugget
    # fraction) but is NOT what the null is simulated from. Reason, measured on
    # the battery: an exponential covariance is non-differentiable at the
    # origin, so its realizations are locally much rougher than a real smoothed
    # field; the null's oriented contrast then sat far below the observed one
    # and a CONSTANT field produced 10% "transition" cells. The simulation
    # therefore uses C(h) = sill - gamma_hat(h) read straight off the certified
    # empirical variogram (monotone-smoothed), so the null inherits the
    # observed field's ACTUAL smoothness class instead of an assumed one. Any
    # resulting loss of non-negative-definiteness is clipped in the spectrum
    # and the clipped mass fraction is reported.
    gs = gam[good].copy()
    gs = np.maximum.accumulate(gs)                      # monotone smoothing
    cov_lags = np.concatenate([[0.0], lags[good]])
    cov_vals = np.concatenate([[var], np.maximum(var - gs, 0.0)])
    fit.update({"c0": c0, "c1": c1, "range_a": a, "sse": float(sses.min()),
                "nugget_gamma": gamma0, "nugget_dist": float(np.sqrt(2.0 * gamma0)),
                "sill_total": c0 + c1, "degenerate": False,
                "nugget_frac": float(c0 / max(c0 + c1, 1e-12)),
                "empirical_range_m": emp.get("range_m"),
                "cov_lags_m": cov_lags.tolist(), "cov_vals": cov_vals.tolist()})
    return fit


def matern_corr(h, rho, nu):
    """Matern correlation. PSD for every (rho > 0, nu > 0) — no clipping needed."""
    from scipy.special import kv, gamma as gammafn
    h = np.asarray(h, float)
    out = np.ones_like(h)
    m = h > 0
    if m.any():
        x = np.clip(np.sqrt(2.0 * nu) * h[m] / max(rho, 1e-9), 1e-12, 700.0)
        out[m] = (2.0 ** (1.0 - nu) / gammafn(nu)) * x ** nu * kv(nu, x)
    return np.nan_to_num(out, nan=0.0)


def robust_variogram(xy, v, min_m, max_m, n_lags=16, n_pairs=400_000, seed=0):
    """MEDIAN-based semivariance per lag (Cressie-Hawkins family), subsampled
    pairs, linear lag bins. No N x N.

    Why median and not the certified mean estimator here: the null's covariance
    must describe the field WITHOUT its breaks. At the disc scale a break
    straddles only a small fraction of pairs, so the median of squared
    increments is nearly unaffected by it while the mean is dominated by it —
    fitting the mean estimator handed the null the break's own variance and
    made the instrument blind to a 3-sigma step (measured). The classical
    `rigor.empirical_variogram` is still computed and reported beside this one.
    gamma_med = median((z_i - z_j)^2) / (2 * 0.4549), the chi^2_1 median factor.
    """
    rng = np.random.default_rng(seed)
    n = len(v)
    i = rng.integers(0, n, n_pairs); j = rng.integers(0, n, n_pairs)
    k = i != j
    i, j = i[k], j[k]
    d = np.hypot(xy[i, 0] - xy[j, 0], xy[i, 1] - xy[j, 1])
    sq = (v[i] - v[j]) ** 2
    edges = np.linspace(min_m, max_m, n_lags + 1)
    w = np.digitize(d, edges) - 1
    ok = (w >= 0) & (w < n_lags)
    w, sq, d = w[ok], sq[ok], d[ok]
    lags = np.full(n_lags, np.nan); gam = np.full(n_lags, np.nan)
    cnt = np.zeros(n_lags)
    for b in range(n_lags):
        m = w == b
        if m.sum() > 50:
            lags[b] = d[m].mean()
            gam[b] = np.median(sq[m]) / (2.0 * 0.454936)
            cnt[b] = m.sum()
    g = np.isfinite(gam)
    return lags[g], gam[g], cnt[g]


def fit_matern_local(xy, values, pitch, disc_r_m, seed=0, n_pairs=400_000):
    """Fit a Matern (nu, rho, nugget, partial sill) to the ROBUST variogram over
    the lags the edge statistic actually sees (h <= 2.5 x the disc radius).

    Scope, recorded: the edge statistic reads the field inside a disc of radius
    R, so the null only has to be right at scales <= ~2R. Fitting the model on
    the whole domain instead handed a strong break's long-range variance to the
    null and destroyed the power (measured). The sill is therefore whatever the
    local fit implies and is NOT forced to the global variance.
    """
    ok = np.isfinite(values)
    v = values[ok]; X = xy[ok]
    lags, gam, cnt = robust_variogram(X, v, pitch * 0.8, 2.5 * disc_r_m,
                                      n_pairs=n_pairs, seed=seed)
    var = float(np.var(v)) if v.size else 1.0
    if len(lags) < 4:
        logger.warning("[s21] Matern fit: fewer than 4 usable lags — falling back "
                       "to (nu=1.5, rho=2*pitch, sill=var) (LOGGED)")
        return {"c0": 0.0, "sig2": var, "nu": 1.5, "rho": 2 * pitch, "var": var,
                "degenerate": True, "n_lags": int(len(lags))}
    w = cnt / cnt.sum()
    best = (np.inf, None)
    for nu in (0.5, 1.0, 1.5, 2.0, 3.0, 5.0):
        for rho in np.geomspace(0.3 * pitch, 6.0 * disc_r_m, 40):
            cor = matern_corr(lags, rho, nu)
            A = np.stack([np.ones(len(lags)), 1.0 - cor], axis=1)
            AW = A * w[:, None]
            try:
                c = np.linalg.lstsq(A.T @ AW, AW.T @ gam, rcond=None)[0]
            except np.linalg.LinAlgError:                        # pragma: no cover
                continue
            c0 = float(max(c[0], 0.0))
            s2 = float(min(max(c[1], 1e-12), 4.0 * var))
            sse = float(np.sum(w * ((c0 + s2 * (1.0 - cor)) - gam) ** 2))
            if sse < best[0]:
                best = (sse, (nu, float(rho), c0, s2))
    nu, rho, c0, s2 = best[1]
    return {"c0": c0, "sig2": s2, "nu": nu, "rho": rho, "sse": best[0], "var": var,
            "degenerate": False, "n_lags": int(len(lags)),
            "nugget_dist": float(np.sqrt(2.0 * c0)),
            "robust_lags_m": lags.tolist(), "robust_gamma": gam.tolist()}


def simulate_matern_fields(cell_x, cell_y, pitch, mfit, n_sim, seed=0):
    """N2 PRIMARY: stationary Matern Gaussian fields by FFT circulant embedding.

    Break-free by construction, PSD by construction (so nothing is clipped),
    O(N log N), no N x N matrix. This is the null that answers "how sharp does a
    SMOOTH field of this roughness get?" — the question the top-percentile edge
    flag never asked.
    """
    cx0, cy0 = int(cell_x.min()), int(cell_y.min())
    W = int(cell_x.max()) - cx0 + 1
    H = int(cell_y.max()) - cy0 + 1
    pad = int(math.ceil(3.0 * max(mfit["rho"], pitch) / pitch))
    try:
        from scipy.fft import next_fast_len
        Wp, Hp = next_fast_len(W + 2 * pad), next_fast_len(H + 2 * pad)
    except Exception:                                            # pragma: no cover
        Wp, Hp = W + 2 * pad, H + 2 * pad
    fy = np.minimum(np.arange(Hp), Hp - np.arange(Hp)) * pitch
    fx = np.minimum(np.arange(Wp), Wp - np.arange(Wp)) * pitch
    hh = np.hypot(fy[:, None], fx[None, :])
    C = mfit["sig2"] * matern_corr(hh, mfit["rho"], mfit["nu"])
    C[0, 0] += mfit["c0"]
    lam = np.real(np.fft.fft2(C))
    neg = lam < 0
    clipped = float(-lam[neg].sum() / max(np.abs(lam).sum(), 1e-300)) if neg.any() else 0.0
    if clipped > 1e-2:
        logger.warning(f"[s21] Matern embedding clipped {clipped:.2%} of the "
                       f"spectrum (padding too small for rho={mfit['rho']:.0f} m) "
                       f"— LOGGED, never silent")
    lam[neg] = 0.0
    Q = np.sqrt(lam / (Hp * Wp))
    rng = np.random.default_rng(seed)
    row = (cell_y - cy0).astype(np.int64)
    col = (cell_x - cx0).astype(np.int64)
    out = np.empty((n_sim, len(cell_x)), np.float32)
    for s in range(n_sim):
        eps = rng.standard_normal((Hp, Wp)) + 1j * rng.standard_normal((Hp, Wp))
        out[s] = np.real(np.fft.fft2(Q * eps))[:H, :W][row, col]
    return out, {"kind": "matern_grf", "nu": mfit["nu"], "rho_m": mfit["rho"],
                 "c0": mfit["c0"], "sig2": mfit["sig2"],
                 "grid": [H, W], "padded": [Hp, Wp],
                 "spectrum_clipped_frac": clipped}


def simulate_matched_fields(cell_x, cell_y, observed, pitch, fit, n_sim, seed=0,
                            marginal="rank_match"):
    """N2 SECONDARY (corroboration only): PHASE-RANDOMIZED Fourier surrogates.

    THE DESIGN DECISION, and why it is not a fitted-variogram simulation.
    Keeps the observed field's Fourier AMPLITUDE spectrum exactly and replaces
    its phases with random (Hermitian) ones, so the autocovariance is preserved
    EXACTLY rather than through a fitted model, and only phase coherence — what
    a localized boundary IS — is destroyed.

    WHY THIS IS NOT THE PRIMARY NULL (measured, 2026-08-10). A surrogate
    inherits the observed field's spectrum, and a field dominated by ONE strong
    break has a spectrum dominated by that break. Its surrogates therefore carry
    enough energy to place an equally strong edge anywhere: on a planted
    3-sigma step the surrogate null produced an equal-or-larger exceedance count
    in 10-25% of draws, and per-cell surrogate p-values for the true break cells
    were not small. The arm could not certify. This route is retained as a
    CORROBORATION statistic (it answers a genuinely different, stricter
    question: "given the whole power spectrum, is the ARRANGEMENT edge-like?")
    and never carries the verdict. `--null-model surrogate` selects it
    explicitly, which stamps the report accordingly.

    Also measured: rank-matching a BIMODAL marginal onto a smooth surrogate
    manufactures sharp level-set edges and cost the step arm its power
    (p 0.52 vs 0.02 without it), so `marginal="gaussian"` is the default here.

    Irregular support: the field is read into its bounding rectangle, holes are
    nearest-neighbour filled (fraction reported), and the rectangle is
    MIRROR-extended before the transform so the periodic wrap does not inject a
    seam. Surrogate values are read back only at observed cells.
    """
    cx0, cy0 = int(cell_x.min()), int(cell_y.min())
    W = int(cell_x.max()) - cx0 + 1
    H = int(cell_y.max()) - cy0 + 1
    row = (cell_y - cy0).astype(np.int64)
    col = (cell_x - cx0).astype(np.int64)
    grid = np.full((H, W), np.nan)
    grid[row, col] = observed
    holes = ~np.isfinite(grid)
    fill_frac = float(holes.mean())
    if holes.any():
        from scipy.spatial import cKDTree
        obs_rc = np.stack([row, col], axis=1).astype(np.float64)
        tre = cKDTree(obs_rc)
        hr, hc = np.nonzero(holes)
        _, near = tre.query(np.stack([hr, hc], axis=1).astype(np.float64), k=1,
                            workers=-1)
        grid[hr, hc] = observed[near]
    # mirror extension (even symmetry) -> continuous across the periodic wrap
    ext = np.concatenate([grid, grid[::-1, :]], axis=0)
    ext = np.concatenate([ext, ext[:, ::-1]], axis=1)
    A = np.fft.fft2(ext)
    amp = np.abs(A)
    dc = A[0, 0]
    rng = np.random.default_rng(seed)
    obs_sorted = np.sort(observed[np.isfinite(observed)])
    n_cells = len(cell_x)
    out = np.empty((n_sim, n_cells), np.float32)
    for s in range(n_sim):
        # phases of a real white-noise field are automatically Hermitian, so the
        # inverse transform is real without any manual symmetrization
        Wn = np.fft.fft2(rng.standard_normal(ext.shape))
        ph = Wn / np.maximum(np.abs(Wn), 1e-300)
        F = amp * ph
        F[0, 0] = dc                                   # keep the field mean
        g = np.real(np.fft.ifft2(F))[:H, :W]
        v = g[row, col]
        if marginal == "rank_match" and obs_sorted.size:
            r = np.argsort(np.argsort(v))
            pos = (r.astype(np.float64) * (obs_sorted.size - 1)
                   / max(n_cells - 1, 1)).round().astype(np.int64)
            v = obs_sorted[np.clip(pos, 0, obs_sorted.size - 1)]
        out[s] = v.astype(np.float32)
    return out, {"kind": "phase_randomized_fourier_surrogate",
                 "grid": [H, W], "mirror_extended": [2 * H, 2 * W],
                 "hole_fill_frac": fill_frac, "marginal": marginal}


# ---------------------------------------------------------------------------
# D5: the null must travel the SAME INGESTION PATH as the field
# ---------------------------------------------------------------------------
def channel_null_sims(cells, idx, values_full, src_full, args, pitch, seed, n_sim,
                      null_model="matern", null_marginal="gaussian",
                      ingestion="source_then_fill", variogram_pairs=200_000):
    """N2 simulations for ONE channel, generated the way the field was INGESTED.

    THE DEFECT THIS FIXES (measured, 2026-08-10). The dimension field is not
    measured on the analysis lattice: it is measured at sparse SITES (~1 per 7.8
    cells on the r7 field) and nearest-filled onto the lattice, so ~87% of the
    consumed values are copies and the field is piecewise-constant with Voronoi
    seams. A null simulated directly on the dense lattice is smooth at 1 km and
    therefore has no seams — so the seams read as structure. On a structureless
    field the false-positive rate went 0/6 (direct) -> 1/6 (nearest-filled), with
    p_T1 as low as 0.02.

    THE FIX, and why this one. Two routes were available:
      (i)  simulate the null at SITE level and apply the IDENTICAL nearest-fill,
           so the tessellation's short-lag roughness is in the null too;
      (ii) test at site level and map the regions back.
    (i) is implemented, because the object tested must be the object consumed:
    segmentation, contiguity, the disc geometry and the region boundaries are
    all LATTICE objects, and (ii) would test a different support from the one
    that gets cut — leaving exactly the seam artefact untested. (i) also keeps
    the observed and the null on a single code path, which is what the readout's
    self-normalization assumes.

    HOW: the covariance is fitted on the SOURCE cells only (the real degrees of
    freedom; fitting the filled lattice would read the fill's own zero-variance
    plateaus as smoothness), simulated on the full lattice by the same FFT, then
    READ AT THE SOURCE CELLS AND PUSHED THROUGH THE SAME cell -> source map. The
    simulated field is therefore piecewise-constant on exactly the same tiles,
    with exactly the same seam geometry, as the observed one.

    Recorded approximation: a source cell holding several sites averages them in
    the observed field but carries a single simulated value in the null, so the
    null is marginally ROUGHER at the source scale than the observed field —
    which raises the threshold and makes the test conservative, never liberal.

    `ingestion="filled_lattice"` reproduces the legacy (measured-defective) path
    for the battery's before/after; it is badged wherever it is used.
    """
    xy_all = cells[["e_center", "n_center"]].to_numpy(np.float64)
    cxa = cells.cell_x.to_numpy(np.int64)
    cya = cells.cell_y.to_numpy(np.int64)
    idx = np.asarray(idx, np.int64)
    map_absent = ingestion == "source_then_fill" and src_full is None
    if ingestion == "source_then_fill" and src_full is not None:
        take = np.asarray(src_full, np.int64)[idx]
        take = np.where(take >= 0, take, idx)
    else:
        take = idx
    fit_rows = np.unique(take)
    fit_rows = fit_rows[np.isfinite(values_full[fit_rows])]
    if fit_rows.size < 8:                       # degenerate support: fit on idx
        logger.warning(f"[s21] null ingestion: only {fit_rows.size} source cells — "
                       f"falling back to the support itself for the fit (LOGGED)")
        fit_rows = idx[np.isfinite(values_full[idx])]
        take = idx
    field_copy = 0.0
    if src_full is not None and idx.size:
        s_ = np.asarray(src_full, np.int64)[idx]
        field_copy = float(np.mean(np.where(s_ >= 0, s_, idx) != idx))
    meta = {"ingestion": ingestion,
            # A caller can hand in a cells frame with NO fill map (an unfilled
            # field, or a stale pre-2026-08-10 `cells` parquet). That is only
            # legitimate when the field was never filled, so it is RECORDED
            # here and the caller checks it against the field's own copy
            # fraction — the one thing this must never do is quietly become the
            # dense-lattice null again.
            "ingestion_map": "absent" if map_absent else (
                "present" if src_full is not None else "n/a (legacy mode)"),
            "ingestion_effective": ("filled_lattice (NO MAP SUPPLIED)" if map_absent
                                    else ingestion),
            "n_fit_rows": int(fit_rows.size),
            "n_support": int(idx.size),
            "field_copy_frac": field_copy,     # the FIELD's fill fraction
            # the NULL's: identical in source_then_fill, 0 in the legacy mode —
            # the gap between these two numbers IS the defect.
            "copy_frac": float(np.mean(take != idx)) if idx.size else 0.0,
            "cells_per_source": float(idx.size / max(fit_rows.size, 1)),
            "fitted_on": ("source cells (the real degrees of freedom)"
                          if ingestion == "source_then_fill" else
                          "the FILLED lattice (legacy, measured defective)")}
    if null_model == "matern":
        mfit = fit_matern_local(xy_all[fit_rows], values_full[fit_rows], pitch,
                                args.disc_r_m, seed=seed, n_pairs=variogram_pairs)
        S_all, m = simulate_matern_fields(cxa, cya, pitch, mfit, n_sim, seed=seed * 977)
        S = S_all[:, take]
        meta.update({k: mfit[k] for k in ("nu", "rho", "c0", "sig2", "var",
                                          "degenerate", "n_lags") if k in mfit})
    else:
        fitc = fit_variogram_model(xy_all[fit_rows], values_full[fit_rows], pitch,
                                   n_pairs=variogram_pairs, seed=seed)
        S_src, m = simulate_matched_fields(cxa[fit_rows], cya[fit_rows],
                                           values_full[fit_rows], pitch, fitc, n_sim,
                                           seed=seed * 977, marginal=null_marginal)
        pos = np.searchsorted(fit_rows, take)
        pos = np.clip(pos, 0, fit_rows.size - 1)
        S = S_src[:, pos]
    m.update(meta)
    return S.astype(np.float32), m


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------
def _csr_neighbors(n, ia, ib):
    """Symmetric CSR neighbour structure from an undirected edge list."""
    src = np.concatenate([ia, ib]); dst = np.concatenate([ib, ia])
    order = np.argsort(src, kind="stable")
    src, dst = src[order], dst[order]
    indptr = np.searchsorted(src, np.arange(n + 1))
    return indptr.astype(np.int64), dst.astype(np.int64)


def watershed_hierarchy(n_cells, ia, ib, edge_value):
    """Hierarchical watershed = minimum spanning FOREST rooted at the regional
    minima, plus the saliency (saddle) hierarchy over the resulting basins.

    WHY NOT "cut the largest MST edges of the cell graph": every cell must be
    attached to the tree, and the edge attaching the GLOBAL MAXIMUM cell always
    has weight E_max, so the largest MST edge always isolates that single peak.
    Cutting a cell-level single-linkage dendrogram is therefore NOT a watershed
    — it shaves peaks. (Measured on the battery's step field: K=2 returned
    1 cell + 1039.) The correct construction:

      1. seeds  = regional minima under the LEXICOGRAPHIC total order (E, index),
                  so plateaus and float ties cannot explode the seed set and the
                  result is deterministic;
      2. basins = priority flood with key max(level, E_j) — Prim under the
                  bottleneck (minimax) metric, i.e. exactly the MSF watershed
                  cut, so each cell joins the basin of the minimum it drains to;
      3. RAG    = basin adjacency with weight = the SADDLE, min over the shared
                  boundary of max(E_i, E_j) — the height of the lowest pass;
      4. Kruskal over the RAG in increasing saddle = the merge hierarchy. Any K
                  is a cut of it, and the ladder is nested by construction.
    """
    import heapq
    E = np.asarray(edge_value, np.float64)
    finite = np.isfinite(E)
    if not finite.all():
        E = np.where(finite, E, np.nanmax(E[finite]) if finite.any() else 0.0)
    order = np.lexsort((np.arange(n_cells), E))
    rank = np.empty(n_cells, np.int64)
    rank[order] = np.arange(n_cells)
    w = np.maximum(E[ia], E[ib])

    # 1. regional minima under the lex order
    not_min = np.zeros(n_cells, bool)
    lower = rank[ia] < rank[ib]
    not_min[ib[lower]] = True
    not_min[ia[~lower]] = True
    has_nbr = np.zeros(n_cells, bool)
    has_nbr[ia] = True; has_nbr[ib] = True
    seeds = np.nonzero(~not_min)[0]                  # includes isolated cells

    # 2. priority flood (Prim under the bottleneck metric)
    indptr, indices = _csr_neighbors(n_cells, ia, ib)
    lab = np.full(n_cells, -1, np.int64)
    lab[seeds] = np.arange(len(seeds))
    heap = [(float(E[s]), int(rank[s]), int(s)) for s in seeds]
    heapq.heapify(heap)
    while heap:
        lev, _, i = heapq.heappop(heap)
        for k in range(indptr[i], indptr[i + 1]):
            j = int(indices[k])
            if lab[j] < 0:
                lab[j] = lab[i]
                heapq.heappush(heap, (max(lev, float(E[j])), int(rank[j]), j))
    if (lab < 0).any():                                            # pragma: no cover
        left = np.nonzero(lab < 0)[0]
        base = lab.max() + 1
        lab[left] = base + np.arange(len(left))
        logger.warning(f"[s21] watershed: {len(left)} cells unreachable from any "
                       f"minimum — each became its own basin (LOGGED)")
    n_basins = int(lab.max()) + 1

    # 3. region adjacency graph over basins, weight = saddle
    diff = lab[ia] != lab[ib]
    if diff.any():
        lo = np.minimum(lab[ia[diff]], lab[ib[diff]])
        hi = np.maximum(lab[ia[diff]], lab[ib[diff]])
        key = lo * n_basins + hi
        g = pd.DataFrame({"key": key, "w": w[diff]}).groupby("key")["w"].min()
        rag_key = g.index.to_numpy()
        rag_w = g.to_numpy()
        rag_a = (rag_key // n_basins).astype(np.int64)
        rag_b = (rag_key % n_basins).astype(np.int64)
        o = np.lexsort((rag_b, rag_a, rag_w))
        rag_a, rag_b, rag_w = rag_a[o], rag_b[o], rag_w[o]
    else:
        rag_a = rag_b = np.zeros(0, np.int64); rag_w = np.zeros(0)

    # 4. Kruskal over the RAG (ascending saddle) = the merge hierarchy
    uf = _UF(n_basins)
    merges, merge_w = [], []
    for a, b, ww in zip(rag_a, rag_b, rag_w):
        if uf.union(int(a), int(b)):
            merges.append((int(a), int(b))); merge_w.append(float(ww))
    n_comp = n_basins - len(merges)
    return {"basin": lab, "n_basins": n_basins, "merges": merges,
            "merge_w": np.asarray(merge_w), "n_components": int(n_comp),
            "adj_w": w, "rag": (rag_a, rag_b, rag_w)}


def _drop_small_components(cells, idx, connectivity, min_cells):
    """Remove adjacency-graph islands smaller than `min_cells` from a support.

    Returns (kept_idx, n_cells_dropped, n_islands_dropped). Nothing is absorbed
    into a neighbour — an island has no neighbour by definition — so this is a
    countable EXCLUSION and is reported as one.
    """
    if min_cells <= 1 or idx.size == 0:
        return idx, 0, 0
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    sub = cells.loc[idx]
    ia, ib = adjacency_edges(sub.cell_x.to_numpy(), sub.cell_y.to_numpy(), connectivity)
    n = len(idx)
    A = sp.csr_matrix((np.ones(len(ia)), (ia, ib)), shape=(n, n))
    A = A.maximum(A.T)
    _, lab = connected_components(A, directed=False)
    sizes = np.bincount(lab)
    keep = sizes[lab] >= min_cells
    return idx[keep], int((~keep).sum()), int((sizes < min_cells).sum())


class _UF:
    def __init__(self, n):
        self.p = np.arange(n, dtype=np.int64)

    def find(self, x):
        p = self.p
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        self.p[rb] = ra
        return True


def partition_from_merges(n, pairs, n_merges):
    """Labels after applying the first `n_merges` merge pairs (union-find)."""
    uf = _UF(n)
    done = 0
    for a, b in pairs:
        if done >= n_merges:
            break
        if uf.union(int(a), int(b)):
            done += 1
    roots = np.array([uf.find(i) for i in range(n)], np.int64)
    _, lab = np.unique(roots, return_inverse=True)
    return lab.astype(np.int32)


def watershed_partition(hier, n_cells, k):
    """K-region partition = cut the (K - n_components) highest saddles of the
    basin hierarchy. Nested across K by construction. K is capped at the number
    of basins (the finest watershed) and floored at the number of connected
    components; both caps are returned as k_eff, never silently applied."""
    nb = hier["n_basins"]
    k_eff = int(min(max(int(k), hier["n_components"]), nb))
    basin_lab = partition_from_merges(nb, hier["merges"], max(nb - k_eff, 0))
    return basin_lab[hier["basin"]].astype(np.int32), k_eff


def ward_hierarchy(Z, ia, ib, n_cells):
    """Contiguity-constrained Ward comparator. Returns merge pairs or None."""
    try:
        import scipy.sparse as sp
        from sklearn.cluster import AgglomerativeClustering
    except Exception as e:
        logger.warning(f"[s21] Ward comparator SKIPPED — sklearn unavailable ({e}). "
                       f"This is a LOGGED degradation, not a silent one.")
        return None
    conn = sp.csr_matrix((np.ones(len(ia)), (ia, ib)), shape=(n_cells, n_cells))
    conn = conn.maximum(conn.T)
    model = AgglomerativeClustering(n_clusters=None, distance_threshold=0.0,
                                    linkage="ward", connectivity=conn,
                                    compute_full_tree=True)
    model.fit(np.ascontiguousarray(Z, dtype=np.float64))
    # map agglomerative node ids -> a representative leaf, merges in order
    rep = np.arange(n_cells + len(model.children_), dtype=np.int64)
    pairs = []
    for t, (a, b) in enumerate(model.children_):
        pairs.append((rep[a], rep[b]))
        rep[n_cells + t] = rep[a]
    return pairs


def ward_partition(pairs, n_cells, k):
    k_eff = max(int(k), 1)
    return partition_from_merges(n_cells, pairs, max(n_cells - k_eff, 0)), k_eff


def merge_undersized(labels, ia, ib, min_cells, edge_w=None):
    """Absorb regions below `min_cells` into the adjacent region across the
    LOWEST-saliency shared boundary. Never drops a cell. Returns (labels, n_merged)."""
    lab = labels.copy()
    if min_cells <= 1:
        return lab, 0
    n_merged = 0
    for _ in range(50):
        uniq, cnt = np.unique(lab, return_counts=True)
        small = uniq[cnt < min_cells]
        if small.size == 0:
            break
        changed = False
        for s in small:
            mem = lab == s
            touch = (mem[ia] & ~mem[ib]) | (mem[ib] & ~mem[ia])
            if not touch.any():
                continue
            other = np.where(mem[ia[touch]], lab[ib[touch]], lab[ia[touch]])
            w = (edge_w[touch] if edge_w is not None else np.zeros(touch.sum()))
            # lowest saliency wins; ties -> smallest target label (deterministic)
            o = np.lexsort((other, w))
            lab[mem] = other[o[0]]
            n_merged += 1
            changed = True
        if not changed:
            break
    _, lab = np.unique(lab, return_inverse=True)
    return lab.astype(np.int32), n_merged


# ---------------------------------------------------------------------------
# Partition comparison
# ---------------------------------------------------------------------------
def contingency(a, b):
    ua, ia_ = np.unique(a, return_inverse=True)
    ub, ib_ = np.unique(b, return_inverse=True)
    m = np.zeros((ua.size, ub.size), np.int64)
    np.add.at(m, (ia_, ib_), 1)
    return m


def adjusted_rand(a, b):
    m = contingency(a, b)
    n = m.sum()
    if n < 2:
        return float("nan")
    def c2(x):
        x = np.asarray(x, np.float64)
        return (x * (x - 1) / 2).sum()
    sij = c2(m)
    sa = c2(m.sum(1)); sb = c2(m.sum(0))
    tot = n * (n - 1) / 2
    exp = sa * sb / tot
    mx = (sa + sb) / 2
    if mx == exp:
        return float("nan")
    return float((sij - exp) / (mx - exp))


def variation_of_information(a, b, normalized=True):
    """VI in bits; `normalized` divides by log2(n) (0 = identical, 1 = maximal)."""
    m = contingency(a, b).astype(np.float64)
    n = m.sum()
    if n <= 1:
        return float("nan")
    pij = m / n
    pa = pij.sum(1); pb = pij.sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        Ha = -np.sum(pa[pa > 0] * np.log2(pa[pa > 0]))
        Hb = -np.sum(pb[pb > 0] * np.log2(pb[pb > 0]))
        nz = pij > 0
        I = np.sum(pij[nz] * np.log2(pij[nz] / (pa[:, None] * pb[None, :])[nz]))
    vi = float(Ha + Hb - 2 * I)
    return vi / math.log2(n) if normalized else vi


def boundary_sets(labels, ia, ib):
    """Boolean per-adjacency-edge boundary indicator."""
    return labels[ia] != labels[ib]


def boundary_agreement(la, lb, ia, ib):
    ba = boundary_sets(la, ia, ib)
    bb = boundary_sets(lb, ia, ib)
    inter = int((ba & bb).sum())
    return {"n_boundary_a": int(ba.sum()), "n_boundary_b": int(bb.sum()),
            "n_shared": inter,
            "frac_a_in_b": float(inter / ba.sum()) if ba.sum() else None,
            "frac_b_in_a": float(inter / bb.sum()) if bb.sum() else None,
            "jaccard": float(inter / max((ba | bb).sum(), 1))}


def finest_common_refinement(labels_list, ia, ib):
    """Intersection of partitions, split into CONNECTED components.

    A part of the refinement is a maximal contiguous set of cells that all the
    input partitions agree on, so every refinement part is a subset of a part
    of each input partition AND is contiguous.
    """
    n = len(labels_list[0])
    key = np.zeros(n, np.int64)
    for lab in labels_list:
        key = key * (int(lab.max()) + 1) + lab.astype(np.int64)
    _, key = np.unique(key, return_inverse=True)
    uf = _UF(n)
    same = key[ia] == key[ib]
    for a, b in zip(ia[same], ib[same]):
        uf.union(int(a), int(b))
    roots = np.array([uf.find(i) for i in range(n)], np.int64)
    _, lab = np.unique(roots, return_inverse=True)
    return lab.astype(np.int32)


def is_common_refinement(part, labs):
    """Is every part of `part` contained in ONE part of every labeling in `labs`?

    The masks are taken from `part`'s OWN ids. Comparing one partition's ids
    against another partition's masks (the pre-2026-08-10 bug: `for u in
    unique(raw)` with `merged == u`) answers a different question and returns
    False for arbitrary reasons the moment the two id spaces stop matching.
    """
    part = np.asarray(part)
    for u in np.unique(part):
        m = part == u
        for l in labs:
            if pd.Series(np.asarray(l)[m]).nunique() > 1:
                return False
    return True


# ---------------------------------------------------------------------------
# Region identity
# ---------------------------------------------------------------------------
def region_ids(labels, cell_code, variant, method, level):
    """Stable ids: rank by descending cell count, plus a CONTENT HASH.

    Cross-run / cross-backbone matching is by geometry or by the hash, NEVER by
    the rank (a rank is a within-run ordinal and moves when anything moves).
    """
    uniq, cnt = np.unique(labels, return_counts=True)
    order = np.lexsort((uniq, -cnt))
    rank = {int(u): i for i, u in enumerate(uniq[order])}
    ids = np.empty(len(labels), object)
    hashes = {}
    for u in uniq:
        mem = np.sort(cell_code[labels == u])
        h = hashlib.blake2s(mem.tobytes(), digest_size=6).hexdigest()
        hashes[int(u)] = h
    for u in uniq:
        ids[labels == u] = f"{variant}-{method[0].upper()}-L{int(level):03d}-{rank[int(u)]:04d}"
    return ids, {int(u): hashes[int(u)] for u in uniq}, rank


# ---------------------------------------------------------------------------
# STAGE: fields
# ---------------------------------------------------------------------------
def stage_fields(args, tag):
    cells_p = art("cells", tag) + ".parquet"
    meta_p = art("fields", tag) + ".json"
    if os.path.exists(cells_p) and os.path.exists(meta_p) and not args.force:
        logger.info(f"[CHECKPOINT] {cells_p} exists — skip (--force to rebuild)")
        return pd.read_parquet(cells_p), json.load(open(meta_p))

    dim_path, grad_path = resolve_field_paths(args)
    for p in (dim_path, grad_path):
        if not os.path.exists(p):
            raise SystemExit(f"[s21] required field missing: {p}")

    dim_sites, dim_meta = load_site_field(
        dim_path, args.dim_value_col, x_col=args.dim_x_col, y_col=args.dim_y_col)
    grad_sites, grad_meta = load_site_field(
        grad_path, args.grad_value_col,
        x_col=args.grad_x_col, y_col=args.grad_y_col)

    pitch = args.pitch_m
    dim_grid = resample_to_lattice(dim_sites, pitch)
    grad_grid = resample_to_lattice(grad_sites, pitch)

    # ---- the analysis lattice: union of the two supports, with per-variant
    #      support flags. Comparison metrics use the INTERSECTION only; the
    #      fractions are reported, never hidden.
    cells = (dim_grid[["cell_x", "cell_y"]]
             .merge(grad_grid[["cell_x", "cell_y"]], how="outer",
                    on=["cell_x", "cell_y"]).drop_duplicates()
             .sort_values(["cell_x", "cell_y"]).reset_index(drop=True))
    cells["e_center"] = (cells.cell_x + 0.5) * pitch
    cells["n_center"] = (cells.cell_y + 0.5) * pitch
    cells = cells.merge(dim_grid.rename(columns={
        "value": "dim_value", "src_rows": "dim_src_rows",
        "src_captures": "dim_src_captures", "n_sites": "dim_n_sites"}),
        how="left", on=["cell_x", "cell_y"])
    cells = cells.merge(grad_grid.rename(columns={
        "value": "grad_value", "src_rows": "grad_src_rows",
        "src_captures": "grad_src_captures", "n_sites": "grad_n_sites"}),
        how="left", on=["cell_x", "cell_y"])

    # ---- coarse-field fill (an h3 hex covers many 1 km cells): explicit
    #      nearest-site fill with a hard cap, counted.
    xy = cells[["e_center", "n_center"]].to_numpy(np.float64)
    fill_stats = {}
    # site -> its own lattice cell (row position in `cells`), so the fill map can
    # be expressed cell -> SOURCE CELL and replayed on a simulated field (D5).
    cell_row = pd.Series(np.arange(len(cells), dtype=np.int64),
                         index=pd.MultiIndex.from_arrays(
                             [cells.cell_x.to_numpy(), cells.cell_y.to_numpy()]))
    for name, sites, cap in (("dim", dim_sites, args.dim_fill_max_m),
                             ("grad", grad_sites, args.grad_fill_max_m)):
        col = f"{name}_value"
        arr = cells[col].to_numpy(np.float64).copy()
        miss = ~np.isfinite(arr)
        # every directly-binned cell sources itself
        src_cell = np.where(miss, -1, np.arange(len(cells), dtype=np.int64))
        if len(sites):
            scx = np.floor(sites["e"].to_numpy(np.float64) / pitch).astype(np.int64)
            scy = np.floor(sites["n"].to_numpy(np.float64) / pitch).astype(np.int64)
            site_cell = cell_row.reindex(
                pd.MultiIndex.from_arrays([scx, scy])).to_numpy(np.float64)
            site_cell = np.where(np.isfinite(site_cell), site_cell, -1).astype(np.int64)
        else:
            site_cell = np.zeros(0, np.int64)
        if miss.any() and cap > 0:
            v, d, nf, si = nearest_fill_within(
                xy[miss], sites[["e", "n"]].to_numpy(np.float64),
                sites["value"].to_numpy(np.float64), cap)
            where = np.where(miss)[0]
            arr[where] = v
            src_cell[where] = np.where(si >= 0, site_cell[np.maximum(si, 0)], -1)
            cells[col] = arr
            fill_stats[name] = {"n_missing": int(miss.sum()), "n_filled": int(nf),
                                "max_dist_m": cap,
                                "n_still_missing": int(miss.sum() - nf)}
            logger.info(f"  {name}: nearest-fill {nf:,}/{int(miss.sum()):,} cells "
                        f"within {cap:.0f} m; {int(miss.sum()-nf):,} left NaN "
                        f"(counted, never extrapolated)")
        else:
            fill_stats[name] = {"n_missing": int(miss.sum()), "n_filled": 0,
                                "max_dist_m": cap, "n_still_missing": int(miss.sum())}
        # a source cell that did not survive as a value (cap, NaN) points at
        # itself only if it has a value; otherwise the cell has no source.
        bad = (src_cell >= 0) & ~np.isfinite(arr)
        src_cell[bad] = -1
        cells[f"{name}_src_cell"] = src_cell
        sup = np.isfinite(arr)
        n_src = int(np.unique(src_cell[src_cell >= 0]).size)
        copy_frac = float(np.mean(src_cell[sup] != np.arange(len(cells))[sup])) \
            if sup.any() else 0.0
        fill_stats[name].update({
            "n_source_cells": n_src, "n_support_cells": int(sup.sum()),
            "copy_frac": copy_frac,
            "cells_per_source": float(sup.sum() / max(n_src, 1)),
            "ingestion_note": ("the N2 null is simulated at the SOURCE cells and "
                               "pushed through THIS map, so the tessellation's "
                               "short-lag roughness is in the null as well (D5)")})
        if copy_frac > 0.25:
            logger.info(f"  {name}: {copy_frac:.1%} of supported cells are FILL "
                        f"COPIES of {n_src:,} source cells "
                        f"({sup.sum()/max(n_src,1):.1f} cells per source) — the N2 "
                        f"null is built through the same map")

    cells["support_dim"] = np.isfinite(cells["dim_value"].to_numpy(np.float64))
    cells["support_grad"] = np.isfinite(cells["grad_value"].to_numpy(np.float64))
    cells["support_common"] = cells["support_dim"] & cells["support_grad"]
    cells["cell_code"] = np.arange(len(cells), dtype=np.int64)

    # ---- per-cell frame / scene / capture counts (caption sizing + D3) ------
    counts, count_meta = cell_counts(cells, pitch, args)
    for c in ("n_frames", "n_scenes", "n_captures"):
        cells[c] = counts[c].to_numpy()

    # ---- D3: the capture-density confound -----------------------------------
    comp = compensation_gate(cells, {"dim": dim_meta, "grad": grad_meta}, args)

    # ---- robust standardization (the metric both channels share) ------------
    zs = {}
    for name in ("dim", "grad"):
        z, s = robust_z(cells[f"{name}_value"].to_numpy(np.float64))
        cells[f"{name}_z"] = z.astype(np.float32)
        zs[name] = s

    meta = {"variant": config.VARIANT, "tag": tag, "pitch_m": pitch,
            "input_fingerprint": getattr(args, "input_fingerprint", None),
            "input_record": getattr(args, "input_record", None),
            "n_cells": int(len(cells)),
            "n_cells_dim": int(cells.support_dim.sum()),
            "n_cells_grad": int(cells.support_grad.sum()),
            "n_cells_common": int(cells.support_common.sum()),
            "frac_common_of_grad": float(cells.support_common.sum()
                                         / max(cells.support_grad.sum(), 1)),
            "frac_common_of_dim": float(cells.support_common.sum()
                                        / max(cells.support_dim.sum(), 1)),
            "support_note": ("Segmentation runs on EACH variant's own support; "
                             "ARI/VI/refinement/dissociation are computed on the "
                             "COMMON support only. The fractions above are the "
                             "scope of every cross-variant statement."),
            "fields": {"dim": dim_meta, "grad": grad_meta},
            "fill": fill_stats, "standardization": zs,
            "counts": count_meta, "compensation": comp,
            "joint_weights": list(args.joint_weights),
            "above_nugget_source": ABOVE_NUGGET_SOURCE}
    _write_parquet(cells, cells_p)
    _write_json(meta, meta_p)
    return cells, meta


def cell_counts(cells, pitch, args):
    """n_frames / n_scenes / n_captures per analysis cell, from the manifest.

    Scene = an exact-LV95-coordinate group (the registered PRIMARY estimand).
    Capture = the s26 certified capture identity (sequence/pano refined by a
    10 m coordinate cell).
    """
    zero = pd.DataFrame({"n_frames": np.zeros(len(cells), np.int64),
                         "n_scenes": np.zeros(len(cells), np.int64),
                         "n_captures": np.zeros(len(cells), np.int64)})
    if args.no_counts:
        return zero, {"skipped": True, "reason": "--no-counts"}
    mp = args.manifest or config.manifest_path()
    if not os.path.exists(mp):
        logger.warning(f"[s21] manifest {mp} absent — per-cell frame/scene/capture "
                       f"counts are ZERO. Caption sizing MUST NOT consume this run.")
        return zero, {"skipped": True, "reason": f"manifest missing: {mp}"}
    t0 = time.time()
    import pyarrow.parquet as pq
    names = set(pq.ParquetFile(mp).schema_arrow.names)
    cols = ["lv95_easting", "lv95_northing"]
    key = next((c for c in ("sequence_id", "mapillary_sequence_id", "sequence",
                            "capture_id", "pano_id") if c in names), None)
    if key:
        cols.append(key)
    man = pd.read_parquet(mp, columns=cols)
    e = man["lv95_easting"].to_numpy(np.float64)
    n = man["lv95_northing"].to_numpy(np.float64)
    cx = np.floor(e / pitch).astype(np.int64)
    cy = np.floor(n / pitch).astype(np.int64)
    # vectorized cell lookup (a per-row dict lookup over 16.6M rows is minutes)
    ccx = cells.cell_x.to_numpy(np.int64); ccy = cells.cell_y.to_numpy(np.int64)
    span_y = int(ccy.max() - ccy.min()) + 1
    x0, y0 = int(ccx.min()), int(ccy.min())
    cell_key = (ccx - x0) * span_y + (ccy - y0)
    order = np.argsort(cell_key, kind="stable")
    key_sorted = cell_key[order]
    in_box = (cx >= x0) & (cx <= ccx.max()) & (cy >= y0) & (cy <= ccy.max())
    row_key = np.where(in_box, (cx - x0) * span_y + (cy - y0), -1)
    pos = np.searchsorted(key_sorted, row_key)
    pos_c = np.clip(pos, 0, len(key_sorted) - 1)
    hit = in_box & (key_sorted[pos_c] == row_key)
    code = np.where(hit, order[pos_c], -1)
    inside = code >= 0
    nc = len(cells)
    n_frames = np.bincount(code[inside], minlength=nc)
    scene_key = np.stack([e[inside], n[inside]], axis=1)
    sc = pd.DataFrame({"c": code[inside], "e": scene_key[:, 0], "n": scene_key[:, 1]})
    n_scenes = (sc.drop_duplicates(["c", "e", "n"]).groupby("c").size()
                .reindex(range(nc), fill_value=0).to_numpy())
    try:
        from s26_local_spectrum import capture_codes_from_frame
        ccodes, key_name = capture_codes_from_frame(man.loc[inside])
    except Exception as ex:
        logger.warning(f"[s21] s26 capture identity unavailable ({ex}); falling "
                       f"back to the 10 m coordinate cell (LOGGED)")
        ccodes = pd.factorize(np.floor(e[inside] / 10.0).astype(np.int64) * (1 << 32)
                              + np.floor(n[inside] / 10.0).astype(np.int64))[0]
        key_name = "lv95_cell10m"
    cc = pd.DataFrame({"c": code[inside], "k": ccodes})
    n_captures = (cc.drop_duplicates(["c", "k"]).groupby("c").size()
                  .reindex(range(nc), fill_value=0).to_numpy())
    meta = {"skipped": False, "manifest": os.path.abspath(mp),
            "capture_key": key_name, "n_rows": int(len(man)),
            "n_rows_inside_lattice": int(inside.sum()),
            "n_rows_outside_lattice": int((~inside).sum()),
            "elapsed_s": round(time.time() - t0, 1)}
    logger.info(f"  counts: {int(inside.sum()):,} frames inside the lattice, "
                f"{int((~inside).sum()):,} outside (counted) — {meta['elapsed_s']}s")
    return pd.DataFrame({"n_frames": n_frames, "n_scenes": n_scenes,
                         "n_captures": n_captures}), meta


def _spearman(a, b):
    from scipy import stats as sps
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 30:
        return None, int(ok.sum())
    if np.unique(a[ok]).size < 3 or np.unique(b[ok]).size < 3:
        return None, int(ok.sum())          # a constant covariate has no rank order
    r = float(sps.spearmanr(a[ok], b[ok]).statistic)
    return (r if np.isfinite(r) else None), int(ok.sum())


def lattice_confound(cells, name):
    """s21's OWN re-measurement of the capture confound, on the field AS CONSUMED.

    Two scopes, both reported, and the gate reads the WORSE of the two:
      as_consumed    — every supported analysis cell, i.e. exactly the values the
                       segmenter sees (nearest-filled copies included);
      at_source_cells— only the cells that carry an originally measured site, so
                       the fill cannot manufacture or mask a correlation. This is
                       also an independent re-derivation of the producer's own
                       number, which is why it is checked rather than trusted.

    Spearman is rank-based, so rho against a count and against its log are the
    same number; the counts are used raw.
    """
    v = cells[f"{name}_value"].to_numpy(np.float64)
    out = {"scopes": {}, "count_column_used": None, "computable": False}
    counts = {}
    for c in ("n_captures", "n_scenes", "n_frames"):
        if c in cells.columns:
            counts[c] = cells[c].to_numpy(np.float64)
    src_col = f"{name}_src_captures"
    if src_col in cells.columns:
        counts["field_src_captures"] = cells[src_col].to_numpy(np.float64)
    src = (cells[f"{name}_src_cell"].to_numpy(np.int64)
           if f"{name}_src_cell" in cells.columns else None)
    is_source = (np.arange(len(cells)) == src) if src is not None else np.isfinite(v)
    for scope, sel in (("as_consumed", np.isfinite(v)),
                       ("at_source_cells", np.isfinite(v) & is_source)):
        d = {"n_cells": int(sel.sum())}
        for c, arr in counts.items():
            r, n = _spearman(v[sel], np.where(arr[sel] > 0, arr[sel], np.nan))
            d[f"spearman_vs_{c}"] = r
            d[f"n_{c}"] = n
        out["scopes"][scope] = d
    # the count column the gate reads: distinct captures if it carries signal,
    # else the field's own carried capture count, else scenes. Recorded, never
    # silently swapped.
    for c in ("n_captures", "field_src_captures", "n_scenes"):
        if any(out["scopes"][s].get(f"spearman_vs_{c}") is not None
               for s in out["scopes"]):
            out["count_column_used"] = c
            break
    if out["count_column_used"]:
        vals = [out["scopes"][s].get(f"spearman_vs_{out['count_column_used']}")
                for s in out["scopes"]]
        vals = [abs(x) for x in vals if x is not None]
        out["rho_abs_max"] = max(vals) if vals else None
        out["computable"] = bool(vals)
    else:
        out["rho_abs_max"] = None
        out["reason_not_computable"] = (
            "no per-cell capture/scene count carries rank variation "
            "(--no-counts, a missing manifest, or a constant covariate)")
    return out


def compensation_gate(cells, field_meta, args):
    """D3, as a MEASUREMENT.

    A field is consumable only when its capture confound is measured — by the
    PRODUCER (the `<field>.provenance.json` sidecar, contract in
    graph_pipeline/field_provenance.py) and independently by this module on the
    analysis lattice — and BOTH measurements sit at or below the registered bar
    MAX_CAPTURE_RHO. An attestation boolean is never sufficient and is not read:
    the failed 2026-08-10 attempt would have carried `capture_stratified: true`
    while its own diagnostic read rho = 0.344.

    Both channels are gated (D3: "Both fields are gated" — the dimension field
    AND the visual-gradient field, since R_grad and R_joint feed the caption
    budget under D2).
    """
    bar = float(args.max_capture_rho)
    rep = {"mode": args.compensation, "status": None, "bar": bar,
           "bar_registered": MAX_CAPTURE_RHO, "warn_at": CAPTURE_RHO_WARN,
           "gate_is": ("a MEASUREMENT: the producer's own emitted diagnostic AND "
                       "this module's independent re-measurement must both be "
                       "<= the bar. A provenance boolean is ignored."),
           "channels": {}, "diagnostic": {}}
    if bar > MAX_CAPTURE_RHO:
        rep["bar_relaxed"] = True
        logger.warning(f"  D3: --max-capture-rho {bar} is ABOVE the registered bar "
                       f"{MAX_CAPTURE_RHO}. The bar may only be TIGHTENED; this run "
                       f"is badged and its verdict is REFUSED.")

    for name in ("dim", "grad"):
        fm = field_meta[name]
        lat = lattice_confound(cells, name)
        rep["diagnostic"][name] = lat
        prov = fm.get("provenance")
        pstat = fm.get("provenance_status", {})
        block = fprov.capture_confound_for(prov, fm["value_col"]) if prov else None
        ch = {"value_col": fm["value_col"], "field": fm["path"],
              "sidecar": {"present": pstat.get("present"), "valid": pstat.get("valid"),
                          "error": pstat.get("error")},
              "lattice_rho_abs_max": lat.get("rho_abs_max"),
              "lattice_count_column": lat.get("count_column_used"),
              "lattice_computable": lat.get("computable")}
        if block is not None:
            ch["producer_measurement"] = block
            ch["producer_rho"] = float(block["spearman_vs_n_captures"])
            ch["producer_rho_abs"] = abs(ch["producer_rho"])
            ch["sampling"] = prov["sampling"]
            ch["qualification"] = prov["qualification"]
            ch["frac_qualified"] = float(prov["qualification"]["frac_qualified"])
            ch["n_units_excluded"] = int(prov["qualification"]["n_units_total"]
                                         - prov["qualification"]["n_units_qualified"])
            if prov["sampling"]["mode"] in fprov.INERT_MODES:
                ch["sampling_mode_warning"] = fprov.SAMPLING_MODES[
                    prov["sampling"]["mode"]]
                logger.warning(f"  D3 [{name}]: sampling.mode = "
                               f"{prov['sampling']['mode']!r} — "
                               f"{ch['sampling_mode_warning']}")
            # the producer may state its own bar and its own preferred column;
            # both are RECORDED and any disagreement is surfaced, never resolved
            # silently in the consumer's favour.
            # the producer's own per-column gate record, when it keeps one
            # (`field_confound.compensation_effect`): whether the compensation
            # MOVED the confound at all, against the uncompensated reference.
            # Recorded for traceability; the bar still decides, because an inert
            # compensation that is already under the bar had nothing to fix.
            pgate = ((prov.get("gate") or {}).get("per_value_col")
                     or {}).get(fm["value_col"])
            if pgate:
                ch["producer_gate"] = {
                    k: pgate.get(k) for k in
                    ("measured_abs_rho", "reference_value_col", "reference_abs_rho",
                     "compensation_delta", "compensation_inert", "passes", "scope")}
                if pgate.get("compensation_inert"):
                    logger.warning(f"  D3 [{name}]: the producer measured its own "
                                   f"compensation as INERT (delta "
                                   f"{pgate.get('compensation_delta')}) — it changed "
                                   f"the label, not the field")
            pbar = (prov.get("gate") or {}).get("bar_abs_rho")
            if pbar is not None:
                ch["producer_bar"] = float(pbar)
                if float(pbar) < bar:
                    ch["bar_disagreement"] = (
                        f"the producer self-gates at {pbar} — STRICTER than this "
                        f"consumer's {bar}. The stricter number governs.")
                    logger.warning(f"  D3 [{name}]: producer bar {pbar} is stricter "
                                   f"than the consumer bar {bar}; using {pbar}.")
                    bar_ch = float(pbar)
                else:
                    bar_ch = bar
            else:
                bar_ch = bar
            gcol = prov.get("gated_value_col")
            if gcol and gcol != fm["value_col"]:
                ch["gated_value_col_warning"] = (
                    f"the producer marks {gcol!r} as the defensible column but "
                    f"{fm['value_col']!r} is being consumed")
                logger.warning(f"  D3 [{name}]: {ch['gated_value_col_warning']}")
        else:
            bar_ch = bar
            ch["producer_rho"] = None
            ch["producer_rho_abs"] = None
        # --- the decision, per channel -------------------------------------
        ch["bar_applied"] = bar_ch
        ch["n_sites_dropped_nonfinite"] = fm.get("n_sites_dropped_nonfinite")
        reasons = []
        if ch["producer_rho_abs"] is None:
            reasons.append(
                "no producer measurement: the field carries no conforming "
                f"`{fprov.SUFFIX}` sidecar with capture_confound["
                f"{fm['value_col']!r}].spearman_vs_n_captures"
                + (f" — {pstat.get('error')}" if pstat.get("error") else ""))
        elif ch["producer_rho_abs"] > bar_ch:
            reasons.append(f"producer measurement |rho| = {ch['producer_rho_abs']:.3f} "
                           f"> bar {bar_ch:.3f}")
        if lat.get("computable"):
            if lat["rho_abs_max"] > bar_ch:
                reasons.append(f"lattice re-measurement |rho| = {lat['rho_abs_max']:.3f} "
                               f"(vs {lat['count_column_used']}) > bar {bar_ch:.3f}")
        else:
            ch["lattice_recheck"] = ("NOT COMPUTABLE — " + lat.get(
                "reason_not_computable", "")).strip()
            logger.warning(f"  D3 [{name}]: independent lattice re-measurement NOT "
                           f"COMPUTABLE ({lat.get('reason_not_computable')}). The "
                           f"producer measurement stands alone and the report says so.")
        ch["passes"] = not reasons
        ch["reasons"] = reasons
        rho_all = [x for x in (ch["producer_rho_abs"], lat.get("rho_abs_max"))
                   if x is not None]
        ch["rho_abs_max"] = max(rho_all) if rho_all else None
        ch["marginal"] = bool(ch["passes"] and ch["rho_abs_max"] is not None
                              and ch["rho_abs_max"] > CAPTURE_RHO_WARN)
        rep["channels"][name] = ch
        logger.info(
            f"  D3 [{name}] measured: producer |rho|="
            f"{('%.3f' % ch['producer_rho_abs']) if ch['producer_rho_abs'] is not None else 'ABSENT'}"
            f" · lattice |rho|="
            f"{('%.3f' % lat['rho_abs_max']) if lat.get('rho_abs_max') is not None else 'n/a'}"
            f" (vs {lat.get('count_column_used')})"
            f" · bar={bar_ch:.3f} -> {'PASS' if ch['passes'] else 'FAIL'}"
            f"{' (marginal)' if ch['marginal'] else ''}"
            + (f" · qualifying fraction {ch['frac_qualified']:.1%}, "
               f"{ch['n_units_excluded']:,} units excluded"
               if "frac_qualified" in ch else ""))

    failed = [n for n, ch in rep["channels"].items() if not ch["passes"]]
    rep["channels_failed"] = failed
    rep["variant_allowed"] = {
        v: all(rep["channels"][c]["passes"] for c in VARIANT_CHANNELS[v])
        for v in VARIANTS}

    if not failed:
        rep["status"] = (COMPLIANT_COMPENSATION if not rep.get("bar_relaxed")
                         else "bar_relaxed")
        rep["verdict_allowed"] = not rep.get("bar_relaxed")
        rep["marginal_channels"] = [n for n, ch in rep["channels"].items()
                                    if ch["marginal"]]
        logger.info("  D3: capture confound MEASURED BELOW THE BAR on every "
                    "channel — precondition satisfied")
        return rep

    detail = "\n".join(
        f"    [{n}] {rep['channels'][n]['field']} :: {rep['channels'][n]['value_col']}\n"
        + "".join(f"        - {r}\n" for r in rep["channels"][n]["reasons"])
        for n in failed)
    if args.compensation == "require_stratified":
        raise SystemExit(
            "\n[s21] D3 PRECONDITION NOT MET — refusing to discover regions.\n"
            "  The gate is a MEASUREMENT, not an attestation (a field can carry\n"
            "  capture_stratified: true while its own diagnostic reads rho ~ 0.34).\n"
            f"  Registered bar: |Spearman(field, capture count)| <= {bar:.2f}.\n"
            f"  Failing channel(s):\n{detail}"
            "  Uniform-over-frames estimation lets a densely photographed road\n"
            "  dominate a cell (~7x effective-rank swing from capture count alone),\n"
            "  and via D1 that bias would decide which places get captioned.\n"
            "  REMEDY: supply a MATCHED-STRATUM-COUNT field (a fixed number of\n"
            "  distinct captures per cell, cells below it EXCLUDED not padded) whose\n"
            f"  `{fprov.SUFFIX}` sidecar carries the measurement — contract in\n"
            "  graph_pipeline/field_provenance.py — or run explicitly with\n"
            "    --compensation residualize   (badged; verdict refused)\n"
            "    --compensation none          (badged; verdict refused)\n")

    if args.compensation == "residualize":
        rep["residualization"] = {}
        for name in failed:
            c = cells["n_captures"].to_numpy(np.float64)
            v = cells[f"{name}_value"].to_numpy(np.float64)
            ok = np.isfinite(v) & np.isfinite(c) & (c > 0)
            if ok.sum() > 100:
                slope, icpt = np.polyfit(np.log(c[ok]), v[ok], 1)
                pred = slope * np.log(np.where(c > 0, c, np.nan)) + icpt
                cells[f"{name}_value"] = (v - pred).astype(np.float64)
                rep["residualization"][name] = {
                    "slope": float(slope), "intercept": float(icpt),
                    "n_fit": int(ok.sum()), "on": "log n_captures",
                    "post_residual_diagnostic": lattice_confound(cells, name)}
                logger.warning(f"  D3: {name} field RESIDUALIZED on log capture count "
                               f"— a WEAKER fix than a matched stratum count. All "
                               f"artifacts badged; the verdict is REFUSED.")
            else:
                rep["residualization"][name] = {"n_fit": int(ok.sum()), "applied": False}
                logger.warning(f"  D3: residualization NOT applicable to {name} (too "
                               f"few cells) — field left UNCOMPENSATED (LOGGED)")
        rep["status"] = "residualized"
        rep["verdict_allowed"] = False
        return rep

    rep["status"] = "UNCOMPENSATED"
    rep["verdict_allowed"] = False
    logger.warning(f"  D3: --compensation none — channel(s) {failed} are "
                   f"CAPTURE-CONFOUNDED above the bar. Every artifact is badged "
                   f"UNCOMPENSATED and the verdict is REFUSED. Do NOT size captions "
                   f"from this run.")
    return rep


# ---------------------------------------------------------------------------
# STAGE: transitions
# ---------------------------------------------------------------------------
def variant_matrix(cells, variant, weights):
    chans = VARIANT_CHANNELS[variant]
    Z = np.stack([cells[f"{c}_z"].to_numpy(np.float64) for c in chans], axis=1)
    if variant == "R_joint":
        Z = Z * np.asarray(weights, np.float64)[None, :]
    sup = np.ones(len(cells), bool)
    for c in chans:
        sup &= cells[f"support_{c}"].to_numpy(bool)
    sup &= np.isfinite(Z).all(axis=1)
    return Z, sup


def stage_transitions(args, tag, cells, fmeta):
    trans_p = art("transitions", tag) + ".json"
    if os.path.exists(trans_p) and not args.force and all(
            f"{v}_t" in cells.columns for v in VARIANTS):
        logger.info(f"[CHECKPOINT] {trans_p} exists — skip (--force to rebuild)")
        return cells, json.load(open(trans_p))
    pitch = fmeta["pitch_m"]
    rep = {"disc_radius_m": args.disc_r_m, "n_orient": args.n_orient,
           "h_min_m": H_MIN_FRAC * pitch, "site_null_draws": args.site_null_draws,
           "above_nugget_source": ABOVE_NUGGET_SOURCE, "variants": {}}
    for variant in VARIANTS:
        Z, sup = variant_matrix(cells, variant, args.joint_weights)
        idx = np.nonzero(sup)[0]
        n = idx.size
        logger.info(f"  [{variant}] support {n:,}/{len(cells):,} cells")
        for col, dt in ((f"{variant}_t", np.float32), (f"{variant}_jump", np.float32),
                        (f"{variant}_theta", np.float32),
                        (f"{variant}_iso", np.float32), (f"{variant}_p_site", np.float32),
                        (f"{variant}_q_site", np.float32)):
            if col not in cells.columns:
                cells[col] = np.full(len(cells), np.nan, dt)
        if n < max(50, 4 * MIN_SIDE):
            logger.warning(f"  [{variant}] support too small ({n}) — channels left NaN "
                           f"(LOGGED)")
            rep["variants"][variant] = {"n_support": int(n), "skipped": True}
            continue
        xy = cells.loc[idx, ["e_center", "n_center"]].to_numpy(np.float64)
        Zs = Z[idx]
        nbr_idx, nbr_h, nbr_mask = neighbor_block(xy, args.disc_r_m, H_MIN_FRAC * pitch)
        few = nbr_mask.sum(1) < MIN_NEIGHBORS
        if few.any():
            logger.info(f"  [{variant}] {int(few.sum()):,} sites below "
                        f"{MIN_NEIGHBORS} neighbours — NaN + counted")
        # variogram (the certified estimator) on the SCALAR magnitude of the field
        scal = Zs[:, 0] if Zs.shape[1] == 1 else np.linalg.norm(Zs, axis=1)
        fit = fit_variogram_model(xy, scal, pitch, n_pairs=args.variogram_pairs,
                                  seed=args.seed)
        mfit = fit_matern_local(xy, scal, pitch, args.disc_r_m, seed=args.seed)
        # channel 1: isotropic above-nugget slope, s16's core
        D = np.zeros(nbr_idx.shape, np.float64)
        for c in range(Zs.shape[1]):
            v = Zs[:, c]
            diff = np.zeros(nbr_idx.shape, np.float64)
            diff[nbr_mask] = v[nbr_idx[nbr_mask]] - np.repeat(
                v, nbr_idx.shape[1]).reshape(nbr_idx.shape)[nbr_mask]
            D += diff ** 2
        D = np.sqrt(D)
        iso = above_nugget_slope_rows(D, nbr_h.astype(np.float64),
                                      fit["nugget_dist"], nbr_mask)
        iso[few] = np.nan
        # channel 2: oriented half-plane contrast, read on the self-normalized scale
        ops = oriented_operators(xy, nbr_idx, nbr_h, nbr_mask, args.n_orient)
        C, theta, best_m, a_b, b_b = oriented_contrast(Zs, ops)
        C[few] = np.nan
        t, med_C = self_normalize(C)
        jump = C * np.sqrt(1.0 / np.maximum(a_b, 1) + 1.0 / np.maximum(b_b, 1))
        # N1 per-site balanced-split null (on the raw contrast; scale-invariant)
        p = site_split_null(Zs, nbr_idx, nbr_mask, ops, C, best_m,
                            n_draws=args.site_null_draws, seed=args.seed)
        q = np.full(p.shape, np.nan, np.float32)
        fin = np.isfinite(p)
        if fin.any():
            q[fin] = rigor.benjamini_hochberg(p[fin]).astype(np.float32)
        cells.loc[idx, f"{variant}_t"] = t.astype(np.float32)
        cells.loc[idx, f"{variant}_jump"] = jump.astype(np.float32)
        cells.loc[idx, f"{variant}_theta"] = theta.astype(np.float32)
        cells.loc[idx, f"{variant}_iso"] = iso
        cells.loc[idx, f"{variant}_p_site"] = p
        cells.loc[idx, f"{variant}_q_site"] = q
        neff = rigor.neff_blocks(xy, fit["range_a"]) if np.isfinite(fit["range_a"]) else None
        rep["variants"][variant] = {
            "n_support": int(n), "n_few_neighbors": int(few.sum()),
            "q_max": int(nbr_idx.shape[1]), "median_contrast": med_C,
            "variogram": {k: fit[k] for k in
                          ("c0", "c1", "range_a", "nugget_gamma", "nugget_dist",
                           "sill_total", "degenerate", "n_lags_used")
                          if k in fit},
            "matern": {k: mfit[k] for k in ("nu", "rho", "c0", "sig2", "var",
                                            "sse", "degenerate", "n_lags")
                       if k in mfit},
            "t_summary": {"median": float(np.nanmedian(t)),
                          "p90": float(np.nanpercentile(t, 90)) if np.isfinite(t).any() else None,
                          "max": float(np.nanmax(t)) if np.isfinite(t).any() else None},
            "n1_frac_q_lt_alpha": float(np.nanmean(q[fin] < ALPHA_Q)) if fin.any() else None,
            "n_eff_blocks_at_variogram_range": neff,
            "n_eff_note": ("Every geographic p-value below is deflated by this "
                           "block count; ~16-23 effective blocks is the standing "
                           "corpus figure (plan risk 8)."),
        }
        logger.info(f"  [{variant}] variogram range={fit['range_a']:.0f}m "
                    f"nugget_dist={fit['nugget_dist']:.4g} | Matern nu={mfit['nu']} "
                    f"rho={mfit['rho']:.0f}m | t p90="
                    f"{rep['variants'][variant]['t_summary']['p90']} | "
                    f"N1 q<{ALPHA_Q}: {rep['variants'][variant]['n1_frac_q_lt_alpha']}")
    _write_parquet(cells, art("cells", tag) + ".parquet")
    _write_json(rep, trans_p)
    return cells, rep


# ---------------------------------------------------------------------------
# STAGE: null (N2)
# ---------------------------------------------------------------------------
def stage_null(args, tag, cells, fmeta, tmeta):
    null_p = art("null", tag) + ".json"
    if os.path.exists(null_p) and not args.force and all(
            f"{v}_is_transition" in cells.columns for v in VARIANTS):
        logger.info(f"[CHECKPOINT] {null_p} exists — skip (--force to rebuild)")
        return cells, json.load(open(null_p))
    pitch = fmeta["pitch_m"]
    rep = {"design": {
        "primary": ("stationary Matern Gaussian field (nu, rho, nugget, sill fitted "
                    "to the ROBUST median variogram over lags <= 2.5 x the disc "
                    "radius), simulated by FFT circulant embedding"),
        "readout": ("self-normalized oriented contrast: each field's contrast is "
                    "divided by its OWN median, so a first-order misfit of the "
                    "covariance model cannot masquerade as structure"),
        "ingestion": args.null_ingestion,
        "ingestion_why": (
            "D5. The field is measured at sparse SITES and nearest-filled onto the "
            "lattice, so the consumed field is piecewise-constant with Voronoi "
            "seams. The null is therefore fitted on the SOURCE cells and pushed "
            "through the IDENTICAL fill map, so the tessellation's short-lag "
            "roughness is in the null too. Measured on a structureless field: "
            "0/6 false positives when the field is read directly, 1/6 (p_T1 down "
            "to 0.02) when it is nearest-filled and the null is not — and back to "
            "0/6 once the null travels the same path."
            if args.null_ingestion == "source_then_fill" else
            "LEGACY 'filled_lattice' path selected: the null is simulated on the "
            "dense lattice and does NOT carry the fill's seams. MEASURED "
            "DEFECTIVE — retained only for the battery's before/after. The "
            "verdict is REFUSED in this mode."),
        "null_model": args.null_model,
        "n_sim": args.n_sim, "alpha_field": ALPHA_FIELD, "t_min_ratio": T_MIN,
        "min_transition_cells": MIN_TRANSITION_CELLS,
        "min_transition_frac": MIN_TRANSITION_FRAC,
        "why": ("A permutation null destroys the autocorrelation (every lag then "
                "looks like a break); a torus shift preserves the breaks (no "
                "power); a block bootstrap resamples the break INTO the null; and "
                "a phase-randomized surrogate inherits the break's own spectral "
                "energy, so it can place an equal edge anywhere (measured: 10-25% "
                "of surrogate draws matched a planted 3-sigma step). A stationary "
                "field fitted at the DISC scale with a break-insensitive (median) "
                "variogram is break-free by construction and answers the actual "
                "question: how sharp does a SMOOTH field of this roughness get?"),
        "measured_operating_characteristics": {
            "command": "s21_region_discovery.py certify-rates --seeds 8",
            "battery": "40x26 lattice, 1 km pitch, R=3.5 km, 99 sims, alpha=0.05",
            "false_positive_structureless_field": "0/8 (p 0.24-1.00)",
            "false_positive_smooth_wave_field": "0/8 (p 1.00)",
            "false_positive_linear_ramp": "0/8 (p 1.00)",
            "power_planted_step_3sigma": "8/8 (p 0.01)",
            "power_planted_step_0.7sigma": "8/8 (p 0.01)",
            "boundary_localization": "0.89-1.00 within the disc-resolution band",
            "scope_warning": ("those rates are for a field read DIRECTLY off the "
                              "lattice; the consumed field is nearest-filled from "
                              "sparse sites — see on_the_ingestion_path")},
        "measured_on_the_ingestion_path": {
            "command": "s21_region_discovery.py certify-ingestion --seeds 24",
            "battery": ("40x26, 1 km, R=3.5 km, 99 sims, ~1 site per 7.8 cells, "
                        "87-88% fill copies, alpha=0.05"),
            "structureless_irregular_tiles": {"direct": "0/24",
                                              "filled_legacy_null": "7/24 (29%)",
                                              "filled_fixed_null": "2/24 (8%)"},
            "structureless_regular_tiles": {"direct": "0/24",
                                            "filled_legacy_null": "1/24",
                                            "filled_fixed_null": "1/24"},
            "at_48_seeds_irregular": {"filled_legacy_null": "11/48 (23%)",
                                      "filled_fixed_null": "3/48 (6.3%)"},
            "power_unchanged": "48/48 on both planted steps in every mode",
            "reading": ("the legacy null is anti-conservative by 4-5x on the "
                        "support the field actually has; the fix returns the rate "
                        "to the nominal 5% without costing power")},
        "conservatism": ("A real break still inflates the fitted sill somewhat, so "
                         "the test remains conservative against detecting breaks, "
                         "never liberal."),
        "no_boundaries_is_legitimate": True},
        "variants": {}}
    for variant in VARIANTS:
        v_t = tmeta["variants"].get(variant, {})
        if v_t.get("skipped"):
            rep["variants"][variant] = {"skipped": True}
            cells[f"{variant}_is_transition"] = False
            cells[f"{variant}_t_nullz"] = np.nan
            continue
        Z, sup = variant_matrix(cells, variant, args.joint_weights)
        idx = np.nonzero(sup)[0]
        xy = cells.loc[idx, ["e_center", "n_center"]].to_numpy(np.float64)
        Zs = Z[idx]
        nbr_idx, nbr_h, nbr_mask = neighbor_block(xy, args.disc_r_m, H_MIN_FRAC * pitch)
        ops = oriented_operators(xy, nbr_idx, nbr_h, nbr_mask, args.n_orient)
        fitd = v_t["variogram"]
        # per-channel simulation with the channel's own fitted model, THROUGH THE
        # SAME INGESTION PATH as the observed field (D5), then the observed
        # cross-channel correlation re-imposed (linear coregionalization
        # approximation for c = 2; recorded as an approximation).
        sims = []
        sim_meta = []
        chans = VARIANT_CHANNELS[variant]
        for c, chan in enumerate(chans):
            w = args.joint_weights[c] if variant == "R_joint" else 1.0
            vals_full = cells[f"{chan}_z"].to_numpy(np.float64) * float(w)
            src_full = (cells[f"{chan}_src_cell"].to_numpy(np.int64)
                        if f"{chan}_src_cell" in cells.columns else None)
            S, m = channel_null_sims(
                cells, idx, vals_full, src_full, args, pitch, seed=args.seed + c,
                n_sim=args.n_sim, null_model=args.null_model,
                null_marginal=args.null_marginal, ingestion=args.null_ingestion,
                variogram_pairs=args.variogram_pairs)
            m["channel"] = chan
            # D5 guard: a channel that WAS nearest-filled must carry its fill
            # map into the null. Missing it means a stale `cells` parquet from
            # before the fix — refuse rather than silently run the dense null.
            fill_copy = float(((fmeta.get("fill") or {}).get(chan) or {})
                              .get("copy_frac") or 0.0)
            m["field_fill_copy_frac_from_fields_stage"] = fill_copy
            if m.get("ingestion_map") == "absent" and fill_copy > 0:
                raise SystemExit(
                    f"\n[s21] D5 INGESTION MAP MISSING for channel {chan!r}.\n"
                    f"  The fields stage recorded {fill_copy:.1%} of supported cells "
                    f"as nearest-fill copies, but the cells table carries no "
                    f"`{chan}_src_cell` column, so the null would be simulated on the "
                    f"dense lattice and the fill's Voronoi seams would read as "
                    f"structure (measured: 7/24 false positives vs 2/24).\n"
                    f"  This happens when a `cells` parquet written before "
                    f"2026-08-10 is reused. Re-run the fields stage with --force.\n")
            sims.append(S); sim_meta.append(m)
        if Zs.shape[1] == 2:
            obs_corr = float(pd.Series(Zs[:, 0]).corr(pd.Series(Zs[:, 1])))
            if np.isfinite(obs_corr):
                r = np.clip(obs_corr, -0.999, 0.999)
                a = sims[0].astype(np.float64)
                b = sims[1].astype(np.float64)
                za = (a - a.mean(1, keepdims=True)) / np.maximum(a.std(1, keepdims=True), 1e-12)
                zb = (b - b.mean(1, keepdims=True)) / np.maximum(b.std(1, keepdims=True), 1e-12)
                zb = r * za + math.sqrt(1 - r * r) * zb
                order = np.argsort(np.argsort(zb, axis=1), axis=1)
                srt = np.sort(sims[1], axis=1)
                sims[1] = np.take_along_axis(srt, order, axis=1).astype(np.float32)
        # run the identical edge pipeline on every simulation
        t_null = np.empty((args.n_sim, len(idx)), np.float32)
        iso_null = np.empty((args.n_sim, len(idx)), np.float32)
        t0 = time.time()
        for s in range(args.n_sim):
            Zsim = np.stack([sims[c][s].astype(np.float64) for c in range(Zs.shape[1])],
                            axis=1)
            Cs, _, _, _, _ = oriented_contrast(Zsim, ops)
            t_null[s] = self_normalize(Cs)[0]        # SAME readout as the observed
            D = np.zeros(nbr_idx.shape, np.float64)
            for c in range(Zsim.shape[1]):
                v = Zsim[:, c]
                diff = np.zeros(nbr_idx.shape, np.float64)
                diff[nbr_mask] = v[nbr_idx[nbr_mask]] - np.repeat(
                    v, nbr_idx.shape[1]).reshape(nbr_idx.shape)[nbr_mask]
                D += diff ** 2
            iso_null[s] = above_nugget_slope_rows(np.sqrt(D), nbr_h.astype(np.float64),
                                                  fitd["nugget_dist"], nbr_mask)
            if (s + 1) % 25 == 0:
                logger.info(f"    [{variant}] N2 sim {s+1}/{args.n_sim} "
                            f"({time.time()-t0:.0f}s)")
        pooled = t_null[np.isfinite(t_null)]
        tau = float(np.quantile(pooled, 1 - ALPHA_FIELD)) if pooled.size else np.inf
        tau = max(tau, T_MIN)
        t_obs = cells.loc[idx, f"{variant}_t"].to_numpy(np.float64)
        q_obs = cells.loc[idx, f"{variant}_q_site"].to_numpy(np.float64)
        # T1 is computed on the SAME criterion for observed and null (t >= tau)
        # so the comparison is symmetric; the N1 estimator-noise gate is then
        # applied on top to define the reported transition SET.
        exceed = np.isfinite(t_obs) & (t_obs >= tau)
        is_trans = exceed & np.isfinite(q_obs) & (q_obs <= ALPHA_Q)
        T1_null = np.array([int(np.sum(np.isfinite(t_null[s]) & (t_null[s] >= tau)))
                            for s in range(args.n_sim)], np.int64)
        T1_obs = int(exceed.sum())
        p_T1 = float((np.sum(T1_null >= T1_obs) + 1) / (args.n_sim + 1))
        # per-cell z against the pooled null (the comparable scale for the
        # dissociation map: two fields with different noise become commensurate)
        mu, sd = (float(np.mean(pooled)), float(np.std(pooled))) if pooled.size else (0., 1.)
        nullz = (t_obs - mu) / max(sd, 1e-12)
        cells[f"{variant}_is_transition"] = False
        cells[f"{variant}_t_nullz"] = np.nan
        cells.loc[idx, f"{variant}_is_transition"] = is_trans
        cells.loc[idx, f"{variant}_t_nullz"] = nullz.astype(np.float32)
        floor_ok = (T1_obs >= MIN_TRANSITION_CELLS
                    and T1_obs >= MIN_TRANSITION_FRAC * len(idx))
        iso_fin = iso_null[np.isfinite(iso_null)]
        iso_tau = (float(np.quantile(iso_fin, 1 - ALPHA_FIELD)) if iso_fin.size else None)
        rep["variants"][variant] = {
            "n_support": int(len(idx)), "tau": tau,
            "T1_obs": T1_obs, "n_transition_cells": int(is_trans.sum()),
            "T1_null_median": float(np.median(T1_null)),
            "T1_null_p90": float(np.percentile(T1_null, 90)),
            "p_T1": p_T1, "effect_floor_met": bool(floor_ok),
            "transitions_exist": bool(p_T1 <= 0.05 and floor_ok),
            "frac_transition_cells": float(T1_obs / max(len(idx), 1)),
            "pooled_null_mu": mu, "pooled_null_sd": sd,
            "iso_channel": {
                "tau": iso_tau,
                "n_exceed_obs": int(np.nansum(
                    cells.loc[idx, f"{variant}_iso"].to_numpy(np.float64) >= iso_tau))
                if iso_tau is not None else None,
                "note": ("the s16 above-nugget slope read on the same null; its "
                         "AGREEMENT or DISAGREEMENT with the oriented channel is a "
                         "reported diagnostic, not a second gate")},
            "simulation": sim_meta,
        }
        logger.info(f"  [{variant}] N2: tau={tau:.3f} T1_obs={T1_obs} "
                    f"(null median {np.median(T1_null):.0f}) p={p_T1:.4f} "
                    f"floor={'ok' if floor_ok else 'NOT MET'} -> "
                    f"transitions_exist={rep['variants'][variant]['transitions_exist']}")
    _write_parquet(cells, art("cells", tag) + ".parquet")
    _write_json(rep, null_p)
    return cells, rep


# ---------------------------------------------------------------------------
# STAGE: segment
# ---------------------------------------------------------------------------
def stage_segment(args, tag, cells, fmeta, nmeta):
    asg_p = art("assignment_cells", tag) + ".parquet"
    sum_p = art("summary", tag) + ".parquet"
    bnd_p = art("boundaries", tag) + ".parquet"
    seg_p = art("segment", tag) + ".json"
    if all(os.path.exists(p) for p in (asg_p, sum_p, bnd_p, seg_p)) and not args.force:
        logger.info(f"[CHECKPOINT] segmentation artifacts exist — skip (--force)")
        return (pd.read_parquet(asg_p), pd.read_parquet(sum_p),
                pd.read_parquet(bnd_p), json.load(open(seg_p)))
    pitch = fmeta["pitch_m"]
    ladder = [k for k in args.k_ladder]
    asg_rows, sum_rows, bnd_rows = [], [], []
    rep = {"methods": {"watershed": {
        "primary": True,
        "why": ("segments the MEASURED transition field, so the null and the "
                "segmenter test the SAME quantity; contiguity is intrinsic (MST on "
                "the adjacency graph); no size prior, so a Mittelland/Ticino size "
                "asymmetry is representable; yields the full merge hierarchy, so "
                "'which K' is measured, not chosen."),
        "known_weakness": ("single-linkage-style chaining can shave slivers; region "
                           "sizes are reported and undersized regions are MERGED "
                           "(never dropped) under a registered rule.")},
        "ward": {"primary": False,
                 "why": ("feature-first with a variance/compactness prior — it fails "
                         "DIFFERENTLY, so agreement with the edge-first route is "
                         "evidence that does not come from shared machinery."),
                 "excluded_alternative": ("spectral/Ncut is excluded: its equal-size "
                                          "bias is fatal for Mittelland vs Ticino.")}},
        "primary_level_rule": ("the FINEST K at which EVERY boundary is "
                               "null-supported (see the docstring note on the plan's "
                               "'coarsest' wording)"),
        "variants": {}}
    for variant in VARIANTS:
        Z, sup = variant_matrix(cells, variant, args.joint_weights)
        # a cell whose edge statistic is NaN (too few neighbours to score) is
        # EXCLUDED from segmentation and counted — assigning it the field max
        # would make every un-scored cell a peak and the watershed would shave
        # them off one by one.
        tcol = cells[f"{variant}_t"].to_numpy(np.float64)
        seg_sup = sup & np.isfinite(tcol)
        n_unscored = int((sup & ~np.isfinite(tcol)).sum())
        idx = np.nonzero(seg_sup)[0]
        if idx.size < 8:
            rep["variants"][variant] = {"skipped": True, "n_support": int(idx.size)}
            continue
        if n_unscored:
            logger.info(f"  [{variant}] {n_unscored:,} unscored cells excluded from "
                        f"segmentation (counted, never imputed)")
        # drop adjacency-graph islands below the registered floor (see
        # MIN_COMPONENT_CELLS) — counted, never silently absorbed
        idx, n_island_cells, n_islands = _drop_small_components(
            cells, idx, args.connectivity, args.min_component_cells)
        if n_islands:
            logger.info(f"  [{variant}] dropped {n_islands} adjacency islands "
                        f"(<{args.min_component_cells} cells, {n_island_cells} cells "
                        f"total) — counted, they can carry no measured boundary")
        if idx.size < 8:
            rep["variants"][variant] = {"skipped": True, "n_support": int(idx.size)}
            continue
        sub = cells.loc[idx].reset_index(drop=True)
        n = len(sub)
        ia, ib = adjacency_edges(sub.cell_x.to_numpy(), sub.cell_y.to_numpy(),
                                 args.connectivity)
        E = sub[f"{variant}_t"].to_numpy(np.float64)
        hier = watershed_hierarchy(n, ia, ib, E)
        adj_w = hier["adj_w"]
        trans = sub[f"{variant}_is_transition"].to_numpy(bool)
        trans_edge = trans[ia] | trans[ib]
        tau = nmeta["variants"].get(variant, {}).get("tau", np.inf)
        wpairs = ward_hierarchy(Z[idx], ia, ib, n)
        vrep = {"n_support": int(n), "n_unscored_excluded": n_unscored,
                "n_island_cells_excluded": n_island_cells,
                "n_islands_excluded": n_islands,
                "n_basins": hier["n_basins"], "n_components": hier["n_components"],
                "levels": {}, "ward_available": wpairs is not None}
        for method in METHODS:
            if method == "ward" and wpairs is None:
                continue
            for k in ladder:
                if method == "watershed":
                    lab, k_eff = watershed_partition(hier, n, k)
                else:
                    lab, k_eff = ward_partition(wpairs, n, k)
                lab, n_merged = merge_undersized(lab, ia, ib, args.min_region_cells,
                                                 edge_w=adj_w)
                bset = boundary_sets(lab, ia, ib)
                # per region-pair boundary support
                pair_key = (np.minimum(lab[ia], lab[ib]).astype(np.int64) * (lab.max() + 1)
                            + np.maximum(lab[ia], lab[ib]).astype(np.int64))
                bdf = pd.DataFrame({"pair": pair_key[bset], "w": adj_w[bset],
                                    "tr": trans_edge[bset].astype(np.int64)})
                g = bdf.groupby("pair").agg(n_edges=("w", "size"),
                                            saliency=("w", "min"),
                                            saliency_max=("w", "max"),
                                            n_transition=("tr", "sum")).reset_index()
                g["frac_transition"] = g.n_transition / g.n_edges
                g["supported"] = ((g.frac_transition >= BOUNDARY_SUPPORT_FRAC)
                                  & (g.saliency_max >= tau))
                all_supported = bool(len(g) == 0 or g.supported.all())
                ids, hashes, rank = region_ids(lab, sub.cell_code.to_numpy(), variant,
                                               method, k_eff)
                vrep["levels"].setdefault(method, {})[str(k)] = {
                    "k_requested": int(k), "k_effective": int(len(np.unique(lab))),
                    "n_boundaries": int(len(g)),
                    "n_supported_boundaries": int(g.supported.sum()) if len(g) else 0,
                    "all_boundaries_supported": all_supported,
                    "n_regions_merged_undersized": int(n_merged),
                    "mean_boundary_saliency": float(g.saliency.mean()) if len(g) else None,
                }
                asg_rows.append(pd.DataFrame({
                    "variant": variant, "method": method, "level_k": int(k),
                    "cell_code": sub.cell_code.to_numpy(), "region_label": lab,
                    "region_id": ids}))
                # region summaries
                for u in np.unique(lab):
                    mem = lab == u
                    s = sub.loc[mem]
                    _dv = s.dim_value.to_numpy(np.float64)
                    _gv = s.grad_value.to_numpy(np.float64)
                    _dok, _gok = np.isfinite(_dv), np.isfinite(_gv)
                    sum_rows.append({
                        "variant": variant, "method": method, "level_k": int(k),
                        "region_id": f"{variant}-{method[0].upper()}-L{int(k_eff):03d}-"
                                     f"{rank[int(u)]:04d}",
                        "region_hash": hashes[int(u)],
                        "n_cells": int(mem.sum()),
                        "area_km2": float(mem.sum() * pitch * pitch / 1e6),
                        "centroid_e": float(s.e_center.mean()),
                        "centroid_n": float(s.n_center.mean()),
                        "bbox_e0": float(s.e_center.min()), "bbox_e1": float(s.e_center.max()),
                        "bbox_n0": float(s.n_center.min()), "bbox_n1": float(s.n_center.max()),
                        "n_cells_dim_defined": int(_dok.sum()),
                        "dim_mean": float(_dv[_dok].mean()) if _dok.any() else np.nan,
                        "dim_sd": float(_dv[_dok].std()) if _dok.any() else np.nan,
                        "grad_mean": float(_gv[_gok].mean()) if _gok.any() else np.nan,
                        "grad_sd": float(_gv[_gok].std()) if _gok.any() else np.nan,
                        "n_frames": int(s.n_frames.sum()), "n_scenes": int(s.n_scenes.sum()),
                        "n_captures": int(s.n_captures.sum()),
                        "frac_transition_cells": float(trans[mem].mean()),
                        "all_boundaries_supported": all_supported,
                    })
                if len(g):
                    lo = (g.pair // (lab.max() + 1)).to_numpy()
                    hi = (g.pair % (lab.max() + 1)).to_numpy()
                    bnd_rows.append(pd.DataFrame({
                        "variant": variant, "method": method, "level_k": int(k),
                        "region_a": [f"{variant}-{method[0].upper()}-L{int(k_eff):03d}-"
                                     f"{rank[int(x)]:04d}" for x in lo],
                        "region_b": [f"{variant}-{method[0].upper()}-L{int(k_eff):03d}-"
                                     f"{rank[int(x)]:04d}" for x in hi],
                        "n_edges": g.n_edges.to_numpy(),
                        "saliency": g.saliency.to_numpy(),
                        "saliency_max": g.saliency_max.to_numpy(),
                        "frac_transition": g.frac_transition.to_numpy(),
                        "supported": g.supported.to_numpy()}))
        # primary level = FINEST K with all boundaries supported
        wl = vrep["levels"].get(PRIMARY_METHOD, {})
        # FINEST K at which EVERY boundary is null-supported AND at least one
        # boundary exists. The "at least one" clause is not cosmetic: a support
        # made of disconnected pieces has zero adjacency boundaries at coarse K,
        # so "all boundaries supported" would be vacuously true and the rule
        # would report regions that nothing measured delimits.
        ok_ks = [int(k) for k in wl
                 if wl[k]["all_boundaries_supported"] and wl[k]["n_boundaries"] > 0]
        vrep["primary_level"] = max(ok_ks) if ok_ks else None
        pl = str(vrep["primary_level"]) if vrep["primary_level"] is not None else None
        vrep["n_regions_supported"] = wl[pl]["k_effective"] if pl else 0
        vrep["n_supported_boundaries_at_primary"] = (
            wl[pl]["n_supported_boundaries"] if pl else 0)
        vrep["level_support_curve"] = {
            k: {"n_boundaries": wl[k]["n_boundaries"],
                "n_supported": wl[k]["n_supported_boundaries"],
                "frac_supported": (wl[k]["n_supported_boundaries"]
                                   / wl[k]["n_boundaries"]) if wl[k]["n_boundaries"] else None}
            for k in wl}
        # DIAGNOSTIC, NOT A GATE: the strict rule above can legitimately return
        # None on real data (one weak boundary at K=2 is enough). This records
        # where the hierarchy stands without licensing a looser verdict; adopting
        # it as the rule is a USER DECISION, not a lane's.
        relaxed = [int(k) for k in wl
                   if wl[k]["n_boundaries"] > 0
                   and wl[k]["n_supported_boundaries"] / wl[k]["n_boundaries"] >= 0.8]
        vrep["diagnostic_finest_level_80pct_supported"] = max(relaxed) if relaxed else None
        vrep["primary_level_rule_note"] = (
            "primary_level = the FINEST K at which EVERY boundary is null-supported "
            "AND at least one boundary exists. None means no level of the hierarchy "
            "has a fully supported boundary set — a legitimate outcome, not an error.")
        # stability under the field's OWN estimator noise (nugget scale)
        vrep["stability"] = segmentation_stability(
            sub, variant, ia, ib, hier, args, fmeta, nmeta)
        rep["variants"][variant] = vrep
        logger.info(f"  [{variant}] primary_level={vrep['primary_level']} "
                    f"n_regions_supported={vrep['n_regions_supported']} "
                    f"stability_ari={vrep['stability'].get('median_ari')}")
    asg = pd.concat(asg_rows, ignore_index=True) if asg_rows else pd.DataFrame()
    summ = pd.DataFrame(sum_rows)
    bnd = pd.concat(bnd_rows, ignore_index=True) if bnd_rows else pd.DataFrame()
    _write_parquet(asg, asg_p); _write_parquet(summ, sum_p); _write_parquet(bnd, bnd_p)
    _write_json(rep, seg_p)
    return asg, summ, bnd, rep


def segmentation_stability(sub, variant, ia, ib, hier, args, fmeta, nmeta):
    """ARI of the partition against itself under nugget-scale field perturbation.

    The noise scale is MEASURED (the fitted variogram nugget), not invented; this
    is the "stability under resampling" evidence D2 uses to adjudicate the three
    variants against each other.
    """
    n = len(sub)
    k = args.stability_level
    base, _ = watershed_partition(hier, n, k)
    E0 = sub[f"{variant}_t"].to_numpy(np.float64)
    fin = np.isfinite(E0)
    if fin.sum() < 8:
        return {"median_ari": None, "note": "insufficient support"}
    sd = float(np.nanstd(E0[fin])) * args.stability_noise_frac
    rng = np.random.default_rng(args.seed)
    aris = []
    for _ in range(args.stability_draws):
        E = np.where(fin, E0 + rng.standard_normal(n) * sd, np.nanmax(E0[fin]))
        h2 = watershed_hierarchy(n, ia, ib, E)
        lab, _ = watershed_partition(h2, n, k)
        aris.append(adjusted_rand(base, lab))
    ci = rigor.percentile_ci(aris)
    return {"level_k": int(k), "noise_sd": sd, "draws": int(args.stability_draws),
            "median_ari": ci["median"], "ari_lo": ci["lo"], "ari_hi": ci["hi"]}


# ---------------------------------------------------------------------------
# STAGE: compare (agreement, dissociation, finest common refinement)
# ---------------------------------------------------------------------------
def stage_compare(args, tag, cells, asg, smeta, nmeta):
    agr_p = art("agreement", tag) + ".json"
    ref_p = art("refinement", tag) + ".parquet"
    if os.path.exists(agr_p) and os.path.exists(ref_p) and not args.force:
        logger.info(f"[CHECKPOINT] comparison artifacts exist — skip (--force)")
        return json.load(open(agr_p)), pd.read_parquet(ref_p)
    common = cells["support_common"].to_numpy(bool)
    sub = cells.loc[common].reset_index(drop=True)
    ia, ib = adjacency_edges(sub.cell_x.to_numpy(), sub.cell_y.to_numpy(),
                             args.connectivity)
    rep = {"scope": {
        "n_cells_common": int(len(sub)),
        "note": ("All agreement / dissociation / refinement statistics are computed "
                 "on the COMMON support only; each variant's own segmentation used "
                 "its own (larger) support.")},
        "levels": {}, "dissociation": {}}

    def labels_at(variant, method, k):
        m = asg[(asg.variant == variant) & (asg.method == method) & (asg.level_k == k)]
        s = pd.Series(m.region_label.to_numpy(), index=m.cell_code.to_numpy())
        v = s.reindex(sub.cell_code.to_numpy()).to_numpy()
        return v

    # matched-K agreement across the ladder (ARI is K-sensitive; matched K is
    # required or the comparison measures granularity, not agreement)
    for k in args.k_ladder:
        entry = {}
        labs = {}
        for v in VARIANTS:
            l = labels_at(v, PRIMARY_METHOD, k)
            if l is None or np.isnan(np.asarray(l, float)).all():
                continue
            labs[v] = np.nan_to_num(np.asarray(l, float), nan=-1).astype(np.int64)
        for i, a in enumerate(VARIANTS):
            for b in VARIANTS[i + 1:]:
                if a not in labs or b not in labs:
                    continue
                ok = (labs[a] >= 0) & (labs[b] >= 0)
                if ok.sum() < 10:
                    continue
                entry[f"{a}|{b}"] = {
                    "ari": adjusted_rand(labs[a][ok], labs[b][ok]),
                    "vi_norm": variation_of_information(labs[a][ok], labs[b][ok]),
                    "boundary": boundary_agreement(labs[a], labs[b], ia, ib)}
        # method agreement (edge-first vs feature-first) within each variant
        for v in VARIANTS:
            lw = labels_at(v, "watershed", k)
            ld = labels_at(v, "ward", k)
            if lw is None or ld is None:
                continue
            lw = np.nan_to_num(np.asarray(lw, float), nan=-1).astype(np.int64)
            ld = np.nan_to_num(np.asarray(ld, float), nan=-1).astype(np.int64)
            ok = (lw >= 0) & (ld >= 0)
            if ok.sum() < 10:
                continue
            entry[f"{v}:watershed|ward"] = {
                "ari": adjusted_rand(lw[ok], ld[ok]),
                "vi_norm": variation_of_information(lw[ok], ld[ok])}
        if entry:
            rep["levels"][str(k)] = entry

    # ---- DISSOCIATION MAP (a registered finding, not a diagnostic) ----------
    zd = sub.get("R_dim_t_nullz")
    zg = sub.get("R_grad_t_nullz")
    if zd is not None and zg is not None:
        zd = zd.to_numpy(np.float64); zg = zg.to_numpy(np.float64)
        td = sub["R_dim_is_transition"].to_numpy(bool)
        tg = sub["R_grad_is_transition"].to_numpy(bool)
        cls = np.where(td & tg, "both",
              np.where(td & ~tg, "dim_only",
              np.where(~td & tg, "grad_only", "neither")))
        score = zd - zg
        cells["dissoc_class"] = "n/a"
        cells["dissoc_score"] = np.nan
        cells.loc[common, "dissoc_class"] = cls
        cells.loc[common, "dissoc_score"] = score.astype(np.float32)
        from scipy import stats as sps
        ok = np.isfinite(zd) & np.isfinite(zg)
        rep["dissociation"] = {
            "counts": {k: int((cls == k).sum())
                       for k in ("both", "dim_only", "grad_only", "neither")},
            "spearman_zdim_zgrad": float(sps.spearmanr(zd[ok], zg[ok]).statistic)
            if ok.sum() > 30 else None,
            "score_definition": ("R_dim_t_nullz - R_grad_t_nullz: both edge fields "
                                 "are standardized against THEIR OWN pooled null, "
                                 "which is what makes two fields with different "
                                 "noise levels commensurate. Positive = complexity "
                                 "turns over where appearance does not."),
            "reading": ("dim_only / grad_only cells ARE the registered dissociation "
                        "finding; a large 'both' count would instead say the two "
                        "fields are two views of one transition structure.")}

    # ---- FINEST COMMON REFINEMENT (D2 budget rule) -------------------------
    prim = {v: smeta["variants"].get(v, {}).get("primary_level") for v in VARIANTS}
    use_level = {v: (args.refinement_level or prim[v] or max(args.k_ladder))
                 for v in VARIANTS}
    fell_back = [v for v in VARIANTS
                 if args.refinement_level is None and prim.get(v) is None]
    if fell_back:
        logger.warning(
            f"[s21] refinement: {fell_back} have NO null-supported level, so the "
            f"refinement falls back to the finest ladder level K={max(args.k_ladder)} "
            f"for them. The refinement is then a WORKING partition for caption "
            f"sizing, NOT a set of evidenced regions — the report's verdict says so "
            f"and must be quoted with it.")
    rep["refinement_fallback_variants"] = fell_back
    labs = []
    used = {}
    used_variants = []
    for v in VARIANTS:
        l = labels_at(v, PRIMARY_METHOD, use_level[v])
        if l is None:
            continue
        l = np.nan_to_num(np.asarray(l, float), nan=-1).astype(np.int64)
        labs.append(l); used[v] = int(use_level[v]); used_variants.append(v)
    if labs:
        raw = finest_common_refinement(labs, ia, ib)
        merged, n_merged = merge_undersized(raw, ia, ib, args.min_refinement_cells)
        cells["refinement_id"] = -1
        cells["refinement_merged_id"] = -1
        cells.loc[common, "refinement_id"] = raw
        cells.loc[common, "refinement_merged_id"] = merged
        rows = []
        for u in np.unique(merged):
            mem = merged == u
            s = sub.loc[mem]
            mem_codes = np.sort(s.cell_code.to_numpy())
            rows.append({
                "refinement_id": int(u),
                "refinement_hash": hashlib.blake2s(mem_codes.tobytes(),
                                                   digest_size=6).hexdigest(),
                "n_cells": int(mem.sum()),
                "area_km2": float(mem.sum() * args.pitch_m ** 2 / 1e6),
                "centroid_e": float(s.e_center.mean()),
                "centroid_n": float(s.n_center.mean()),
                "n_frames": int(s.n_frames.sum()), "n_scenes": int(s.n_scenes.sum()),
                "n_captures": int(s.n_captures.sum()),
                "raw_parts": int(pd.unique(raw[mem]).size),
                **{f"{v}_region_label": int(pd.Series(labs[i][mem]).mode().iloc[0])
                   for i, v in enumerate(used_variants)}})
        refdf = pd.DataFrame(rows)
        # Verify the contract: every part of THIS partition sits inside one part
        # of each input. The two partitions are checked against their OWN part
        # ids — comparing raw ids against merged masks (the pre-2026-08-10 bug)
        # made the raw answer False whenever anything merged at all.
        raw_pure = is_common_refinement(raw, labs)
        merged_pure = is_common_refinement(merged, labs)
        rep["refinement"] = {
            "levels_used": used, "n_parts_raw": int(np.unique(raw).size),
            "n_parts_merged": int(np.unique(merged).size),
            "n_undersized_merged": int(n_merged),
            "min_part_cells": int(args.min_refinement_cells),
            "raw_is_common_refinement": bool(raw_pure),
            "merged_is_common_refinement": bool(merged_pure),
            "refinement_contract_note": (
                "raw_is_common_refinement is THE contract: every raw part lies "
                "inside one part of every input regionalization. merged_* is "
                "reported beside it and is expected to be False whenever an "
                "undersized part was absorbed across an input boundary — merging "
                "trades the refinement property for a minimum part size, by the "
                "registered MIN_REFINEMENT_CELLS rule, and both partitions ship."),
            "budget_rule": ("D2: caption allocation is sized against THIS table, the "
                            "finest common refinement, so no variant is pre-judged. "
                            "Size on n_scenes (the registered primary estimand); "
                            "n_frames is reported beside it."),
            "size_quantiles_cells": {str(q): float(np.quantile(refdf.n_cells, q))
                                     for q in (0.05, 0.25, 0.5, 0.75, 0.95)}
            if len(refdf) else {}}
    else:
        refdf = pd.DataFrame()
        rep["refinement"] = {"skipped": True}
    _write_json(rep, agr_p)
    _write_parquet(refdf, ref_p)
    _write_parquet(cells, art("cells", tag) + ".parquet")
    return rep, refdf


# ---------------------------------------------------------------------------
# STAGE: report
# ---------------------------------------------------------------------------
def stage_report(args, tag, fmeta, tmeta, nmeta, smeta, ameta):
    comp = fmeta.get("compensation", {}) or {}
    verdict_allowed = bool(comp.get("verdict_allowed"))
    underpowered = args.n_sim < 49 or args.site_null_draws < 49
    legacy_null = args.null_ingestion != "source_then_fill"
    if underpowered or legacy_null:
        verdict_allowed = False
    var_allowed = {v: bool(verdict_allowed
                           and (comp.get("variant_allowed", {}).get(v, True)))
                   for v in VARIANTS}
    rep = {"instrument": "s21_region_discovery", "variant": config.VARIANT, "tag": tag,
           "input_fingerprint": getattr(args, "input_fingerprint", None),
           "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
           "compensation": comp,
           "capture_confound_gate": {
               "kind": "MEASUREMENT (a provenance boolean is never sufficient)",
               "bar_abs_spearman": float(args.max_capture_rho),
               "registered_bar": MAX_CAPTURE_RHO, "warn_at": CAPTURE_RHO_WARN,
               "channels": {k: {"passes": c.get("passes"),
                                "producer_rho": c.get("producer_rho"),
                                "lattice_rho_abs_max": c.get("lattice_rho_abs_max"),
                                "bar_applied": c.get("bar_applied"),
                                "producer_bar": c.get("producer_bar"),
                                "marginal": c.get("marginal"),
                                "frac_qualified": c.get("frac_qualified"),
                                "n_units_excluded": c.get("n_units_excluded"),
                                "n_sites_dropped_nonfinite":
                                    c.get("n_sites_dropped_nonfinite"),
                                "sampling_mode":
                                    (c.get("sampling") or {}).get("mode"),
                                "reasons": c.get("reasons")}
                            for k, c in (comp.get("channels") or {}).items()}},
           "null_ingestion": args.null_ingestion,
           "verdict_allowed": verdict_allowed,
           "variant_verdict_allowed": var_allowed,
           "fields": fmeta, "transitions": tmeta, "null": nmeta,
           "segmentation": smeta, "agreement": ameta,
           "object_statement": ("A continuous manifold can support a territory with "
                                "measured boundaries; these are boundaries in the "
                                "TERRITORY, not seams in the manifold.")}
    verdicts = {}
    for v in VARIANTS:
        nv = nmeta["variants"].get(v, {})
        sv = smeta["variants"].get(v, {})
        if nv.get("skipped") or sv.get("skipped"):
            verdicts[v] = {"verdict": "not_run"}
            continue
        exists = bool(nv.get("transitions_exist"))
        n_sup = int(sv.get("n_regions_supported") or 0)
        n_bnd = int(sv.get("n_supported_boundaries_at_primary") or 0)
        verdicts[v] = {
            "verdict": ("boundaries_present" if (exists and n_sup > 1 and n_bnd >= 1)
                        else "no_boundaries"),
            "p_T1": nv.get("p_T1"), "T1_obs": nv.get("T1_obs"),
            "n_transition_cells": nv.get("n_transition_cells"),
            "effect_floor_met": nv.get("effect_floor_met"),
            "primary_level": sv.get("primary_level"),
            "n_regions_supported": n_sup,
            "n_supported_boundaries": n_bnd,
            "n_islands_excluded": sv.get("n_islands_excluded"),
            "stability": sv.get("stability")}
    rep["verdicts"] = verdicts
    rep["monte_carlo"] = {"n_sim": args.n_sim, "site_null_draws": args.site_null_draws,
                          "n2_p_floor": 1.0 / (args.n_sim + 1),
                          "n1_p_floor": 1.0 / (args.site_null_draws + 1),
                          "underpowered": bool(underpowered)}
    if not verdict_allowed:
        why = []
        if not comp.get("verdict_allowed"):
            ch = comp.get("channels") or {}
            det = "; ".join(
                f"{k}: |rho|={c.get('rho_abs_max')} vs bar "
                f"{c.get('bar_applied', args.max_capture_rho)}"
                for k, c in ch.items() if not c.get("passes"))
            why.append(
                "CAPTURE CONFOUND ABOVE THE MEASURED BAR / UNCOMPENSATED INPUT: "
                f"compensation status = {comp.get('status')}"
                + (f" [{det}]" if det else "")
                + ". D3 requires the measured capture correlation of every consumed "
                  "field to sit at or below the registered bar before it is used for "
                  "discovery or for caption sizing.")
        if legacy_null:
            why.append(
                "LEGACY NULL INGESTION: --null-ingestion filled_lattice simulates the "
                "null on the dense lattice while the field itself is nearest-filled "
                "from sparse sites, so the fill's Voronoi seams are structure the "
                "null cannot produce (measured on a structureless field with "
                "irregular tiles: 7/24 false positives vs 2/24 with the fixed "
                "null, at a nominal 5%). Verdicts refused.")
        if underpowered:
            why.append(
                f"UNDERPOWERED MONTE CARLO: n_sim={args.n_sim}, "
                f"site_null_draws={args.site_null_draws} (p-value floors "
                f"{1.0/(args.n_sim+1):.3f} / {1.0/(args.site_null_draws+1):.3f}) — "
                "plumbing settings, not verdict settings.")
        rep["banner"] = ("REPORT ONLY, VERDICTS REFUSED. " + " ".join(why)
                         + " Regions below are structural output, NOT licensed "
                           "findings, and must not size the caption budget.")
        for v in verdicts:
            verdicts[v]["verdict_refused"] = True
    for v in verdicts:
        if not var_allowed.get(v, False):
            verdicts[v]["verdict_refused"] = True
            bad = [c for c in VARIANT_CHANNELS[v]
                   if not (comp.get("channels", {}).get(c, {}).get("passes", True))]
            if bad:
                verdicts[v]["refused_because_channels"] = bad
    _write_json(rep, art("report", tag) + ".json")
    _write_md(rep, art("report", tag) + ".md")
    return rep


def _write_md(rep, path):
    L = []
    L.append(f"# Region discovery — {rep['variant']} / {rep['tag']}\n")
    if rep.get("banner"):
        L.append(f"> **{rep['banner']}**\n")
    L.append(f"_{rep['object_statement']}_\n")
    f = rep["fields"]
    L.append("## Support\n")
    L.append(f"- analysis lattice pitch: **{f['pitch_m']:.0f} m**, "
             f"{f['n_cells']:,} cells")
    L.append(f"- dimension-field support {f['n_cells_dim']:,} · "
             f"gradient-field support {f['n_cells_grad']:,} · "
             f"common {f['n_cells_common']:,} "
             f"({f['frac_common_of_grad']:.1%} of the gradient support)")
    L.append(f"- compensation: **{f['compensation']['status']}** "
             f"(verdict_allowed = {f['compensation'].get('verdict_allowed')})")
    for nm, fs in (f.get("fill") or {}).items():
        if fs.get("n_source_cells"):
            L.append(f"- {nm} field ingestion: {fs['n_source_cells']:,} source cells "
                     f"-> {fs['n_support_cells']:,} supported cells "
                     f"({fs.get('copy_frac', 0):.1%} nearest-fill copies, "
                     f"{fs.get('cells_per_source', 0):.1f} cells per source); the N2 "
                     f"null is built through the same map "
                     f"(`{rep.get('null_ingestion')}`)")
    L.append("")
    # --- D3: the measurement, the bar, the qualifying fraction, the exclusions
    g = rep.get("capture_confound_gate", {})
    if g:
        L.append("## Capture-confound gate (D3 — a MEASUREMENT, not an attestation)\n")
        L.append(f"Bar: |Spearman(field, capture count)| <= "
                 f"**{g.get('bar_abs_spearman')}** "
                 f"(registered {g.get('registered_bar')}; badged marginal above "
                 f"{g.get('warn_at')}).\n")
        L.append("| channel | producer rho | lattice rho (max) | qualifying units | "
                 "units excluded | cells dropped (no value) | passes |")
        L.append("|---|---|---|---|---|---|---|")

        def _n(x):
            return ("%.3f" % x) if isinstance(x, (int, float)) else "n/a"
        for k, c in (g.get("channels") or {}).items():
            fq = c.get("frac_qualified")
            L.append(f"| {k} | {_n(c.get('producer_rho'))} | "
                     f"{_n(c.get('lattice_rho_abs_max'))} | "
                     f"{('%.1f%%' % (100*fq)) if fq is not None else 'n/a'} | "
                     f"{c.get('n_units_excluded') if c.get('n_units_excluded') is not None else 'n/a'} | "
                     f"{c.get('n_sites_dropped_nonfinite') if c.get('n_sites_dropped_nonfinite') is not None else 'n/a'} | "
                     f"**{'yes' if c.get('passes') else 'NO'}**"
                     f"{' (marginal)' if c.get('marginal') else ''} |")
        for k, c in (g.get("channels") or {}).items():
            for r in (c.get("reasons") or []):
                L.append(f"- **{k} FAILS**: {r}")
        L.append("")
        L.append("_Cells below the matched stratum count are EXCLUDED, never padded; "
                 "the qualifying fraction above is the cost of that choice and is "
                 "reported with every consumption of this field._\n")
    L.append("## Verdicts (per variant)\n")
    L.append("| variant | verdict | p(T1) | transition cells | primary K | "
             "regions | supported boundaries | stability ARI |")
    L.append("|---|---|---|---|---|---|---|---|")
    for v, d in rep["verdicts"].items():
        st = (d.get("stability") or {}).get("median_ari")
        L.append(f"| {v} | **{d['verdict']}**"
                 f"{' (REFUSED)' if d.get('verdict_refused') else ''} | "
                 f"{d.get('p_T1')} | {d.get('n_transition_cells')} | "
                 f"{d.get('primary_level')} | {d.get('n_regions_supported')} | "
                 f"{d.get('n_supported_boundaries')} | "
                 f"{'%.3f' % st if st is not None else 'n/a'} |")
    L.append("")
    dis = rep["agreement"].get("dissociation", {})
    if dis:
        c = dis.get("counts", {})
        L.append("## Dissociation (registered finding)\n")
        L.append(f"- both {c.get('both')} · dim_only {c.get('dim_only')} · "
                 f"grad_only {c.get('grad_only')} · neither {c.get('neither')}")
        L.append(f"- rho(z_dim, z_grad) = {dis.get('spearman_zdim_zgrad')}")
        L.append(f"- {dis.get('reading')}\n")
    ref = rep["agreement"].get("refinement", {})
    if ref and not ref.get("skipped"):
        L.append("## Finest common refinement (the caption-budget unit)\n")
        L.append(f"- levels used: {ref['levels_used']}")
        L.append(f"- parts: {ref['n_parts_raw']} raw -> {ref['n_parts_merged']} after "
                 f"merging {ref['n_undersized_merged']} undersized parts")
        L.append(f"- {ref['budget_rule']}\n")
    L.append("## Null\n")
    L.append(f"- {rep['null']['design']['primary']}, "
             f"{rep['null']['design']['n_sim']} simulations "
             f"(generator: {rep['null']['design']['null_model']})")
    L.append(f"- readout: {rep['null']['design']['readout']}")
    L.append(f"- {rep['null']['design']['why']}")
    L.append(f"- {rep['null']['design']['conservatism']}")
    L.append("- **\"no boundaries exist\" is a legitimate, pre-accepted outcome of "
             "this instrument.**\n")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as fh:
        fh.write("\n".join(L) + "\n")
    os.replace(path + ".tmp", path)
    logger.info(f"wrote {path}")


# ---------------------------------------------------------------------------
# D8: checkpoints are keyed to the INPUT, not just to the reduction tag
# ---------------------------------------------------------------------------
def resolve_field_paths(args):
    """The two input field paths, defaults resolved. One place, so the
    fingerprint and the loader can never disagree about what was read."""
    od = input_dir()
    return (args.dim_field or os.path.join(od, DEFAULT_DIM_FIELD),
            args.grad_field or os.path.join(od, DEFAULT_GRAD_FIELD))


def _stat_record(p):
    try:
        st = os.stat(p)
        return {"path": os.path.abspath(p), "size": int(st.st_size),
                "mtime_ns": int(st.st_mtime_ns)}
    except OSError:
        return {"path": os.path.abspath(p) if p else None, "missing": True}


def input_fingerprint(args):
    """(fp8, record) — everything that can change the result, hashed.

    THE DEFECT THIS FIXES: the stage checkpoints used to be keyed to the
    reduction tag alone, so re-running with a different `--dim-field` silently
    reused the previous field's `cells` / `assignment` / `summary` parquets and
    reported them as the new field's regions. The fingerprint goes into the
    ARTIFACT NAME, so a different input can neither reuse nor overwrite another
    input's artifacts; a stable pointer file records which fingerprint is
    current and what produced it.

    Included: both field paths WITH size + mtime, their provenance sidecars
    (a changed sidecar changes the D3 gate), the value/coordinate columns, the
    fill caps, the manifest, and every parameter that enters the estimator, the
    null or the segmentation. Excluded: --force and --tag (they name the run,
    they do not change what it computes).
    """
    dim_p, grad_p = resolve_field_paths(args)
    man = args.manifest or (None if args.no_counts else config.manifest_path())
    rec = {
        "instrument": "s21_region_discovery",
        "fingerprint_version": 1,
        "variant": config.VARIANT,
        "dim_field": _stat_record(dim_p),
        "dim_provenance": _stat_record(fprov.sidecar_path(dim_p)),
        "grad_field": _stat_record(grad_p),
        "grad_provenance": _stat_record(fprov.sidecar_path(grad_p)),
        "manifest": _stat_record(man) if man else {"path": None, "skipped": True},
        "cols": {"dim_value": args.dim_value_col, "dim_x": args.dim_x_col,
                 "dim_y": args.dim_y_col, "grad_value": args.grad_value_col,
                 "grad_x": args.grad_x_col, "grad_y": args.grad_y_col},
        "params": {
            "pitch_m": args.pitch_m, "disc_r_m": args.disc_r_m,
            "n_orient": args.n_orient, "connectivity": args.connectivity,
            "joint_weights": list(args.joint_weights),
            "dim_fill_max_m": args.dim_fill_max_m,
            "grad_fill_max_m": args.grad_fill_max_m,
            "compensation": args.compensation,
            "max_capture_rho": args.max_capture_rho,
            "null_model": args.null_model, "null_marginal": args.null_marginal,
            "null_ingestion": args.null_ingestion,
            "n_sim": args.n_sim, "site_null_draws": args.site_null_draws,
            "variogram_pairs": args.variogram_pairs,
            "k_ladder": list(args.k_ladder),
            "min_component_cells": args.min_component_cells,
            "min_region_cells": args.min_region_cells,
            "min_refinement_cells": args.min_refinement_cells,
            "refinement_level": args.refinement_level,
            "stability_draws": args.stability_draws,
            "stability_level": args.stability_level,
            "stability_noise_frac": args.stability_noise_frac,
            "seed": args.seed, "no_counts": bool(args.no_counts),
            "alpha_field": ALPHA_FIELD, "alpha_q": ALPHA_Q, "t_min": T_MIN,
            "min_transition_cells": MIN_TRANSITION_CELLS,
            "min_transition_frac": MIN_TRANSITION_FRAC},
    }
    blob = json.dumps(rec, sort_keys=True, default=str).encode()
    return hashlib.blake2s(blob, digest_size=4).hexdigest(), rec


def _write_input_pointer(base_tag, fp, rec):
    """Stable, human-findable index: which fingerprints exist, which is latest."""
    p = art("inputs", base_tag) + ".json"
    book = {}
    if os.path.exists(p):
        try:
            book = json.load(open(p))
        except Exception:                                          # pragma: no cover
            book = {}
    book.setdefault("fingerprints", {})[fp] = {
        "record": rec, "last_run": time.strftime("%Y-%m-%d %H:%M:%S"),
        "artifact_tag": f"{base_tag}_{fp}"}
    book["latest"] = fp
    book["note"] = ("Every artifact of a run is suffixed with the INPUT "
                    "FINGERPRINT, so a different --dim-field can neither reuse "
                    "nor overwrite another input's regions. This file maps each "
                    "fingerprint to the exact inputs and parameters that made it.")
    _write_json(book, p)
    return p


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def run_all(args):
    base_tag = args.tag or config.active_reduction_tag()
    fp, fp_rec = input_fingerprint(args)
    tag = f"{base_tag}_{fp}"
    args.base_tag = base_tag
    args.run_tag = tag
    args.input_fingerprint = fp
    args.input_record = fp_rec
    logger.info(f"s21 region discovery | variant={config.VARIANT} tag={tag} "
                f"out={out_dir()} | above-nugget core: {ABOVE_NUGGET_SOURCE}")
    logger.info(f"  input fingerprint {fp} — artifacts are keyed to it "
                f"(dim={os.path.basename(fp_rec['dim_field'].get('path') or '?')}, "
                f"grad={os.path.basename(fp_rec['grad_field'].get('path') or '?')})")
    _write_input_pointer(base_tag, fp, fp_rec)
    stage = getattr(args, "stage", None) or getattr(args, "cmd", "run")
    args.stage = stage
    # Monte-Carlo resolution guards. Both were caught by a real-data smoke where
    # --site-null-draws 9 put the N1 p-value FLOOR at 0.10, above the FDR level,
    # so NOT ONE cell could ever pass the gate and the run reported zero
    # transitions for a purely arithmetic reason. Refuse rather than degrade.
    if 1.0 / (args.site_null_draws + 1) > ALPHA_Q:
        raise SystemExit(
            f"[s21] --site-null-draws {args.site_null_draws} puts the N1 empirical "
            f"p-value floor at {1.0/(args.site_null_draws+1):.3f}, above the FDR "
            f"level {ALPHA_Q}: no cell could pass the estimator-noise gate for "
            f"arithmetic reasons alone. Use at least {int(math.ceil(1/ALPHA_Q))-1} "
            f"(the registered default is {SITE_NULL_DRAWS}). NOTE the practical "
            f"requirement is stronger — BH across N cells needs a sizeable fraction "
            f"of them at the floor.")
    if 1.0 / (args.n_sim + 1) > 0.05:
        raise SystemExit(
            f"[s21] --n-sim {args.n_sim} puts the N2 p-value floor at "
            f"{1.0/(args.n_sim+1):.3f} > 0.05: the field-level test could never "
            f"reject. Use at least 19; the registered default is {N_SIM_DEFAULT}.")
    if args.n_sim < 49:
        logger.warning(f"[s21] --n-sim {args.n_sim} < 49: the N2 p-value has "
                       f"resolution {1.0/(args.n_sim+1):.3f} — usable for plumbing, "
                       f"NOT for a verdict (LOGGED, and stamped in the report).")
    cells, fmeta = stage_fields(args, tag)
    if args.stage == "fields":
        return
    cells, tmeta = stage_transitions(args, tag, cells, fmeta)
    if args.stage == "transitions":
        return
    cells, nmeta = stage_null(args, tag, cells, fmeta, tmeta)
    if args.stage == "null":
        return
    asg, summ, bnd, smeta = stage_segment(args, tag, cells, fmeta, nmeta)
    if args.stage == "segment":
        return
    cells = pd.read_parquet(art("cells", tag) + ".parquet")
    ameta, refdf = stage_compare(args, tag, cells, asg, smeta, nmeta)
    if args.stage == "compare":
        return
    rep = stage_report(args, tag, fmeta, tmeta, nmeta, smeta, ameta)
    for v, d in rep["verdicts"].items():
        logger.info(f"  VERDICT [{v}] {d['verdict']}"
                    f"{' (REFUSED — uncompensated input)' if d.get('verdict_refused') else ''}")
    return rep


def cmd_status(args):
    base_tag = args.tag or config.active_reduction_tag()
    fp, rec = input_fingerprint(args)
    tag = f"{base_tag}_{fp}"
    names = ["cells.parquet", "fields.json", "transitions.json", "null.json",
             "assignment_cells.parquet", "summary.parquet", "boundaries.parquet",
             "segment.json", "agreement.json", "refinement.parquet",
             "report.json", "report.md"]
    print(f"s21_region_discovery — variant={config.VARIANT} tag={base_tag} "
          f"dir={out_dir()}")
    print(f"  above-nugget estimator core: {ABOVE_NUGGET_SOURCE}")
    print(f"  input fingerprint for THESE arguments: {fp}")
    print(f"    dim  {rec['dim_field'].get('path')}"
          f"{' [MISSING]' if rec['dim_field'].get('missing') else ''} "
          f":: {rec['cols']['dim_value']}")
    print(f"    grad {rec['grad_field'].get('path')}"
          f"{' [MISSING]' if rec['grad_field'].get('missing') else ''} "
          f":: {rec['cols']['grad_value']}")
    for nm in names:
        stem, ext = nm.rsplit(".", 1)
        p = art(stem, tag) + "." + ext
        print(f"  [{'x' if os.path.exists(p) else ' '}] {os.path.basename(p)}")
    ptr = art("inputs", base_tag) + ".json"
    if os.path.exists(ptr):
        try:
            book = json.load(open(ptr))
            other = [k for k in book.get("fingerprints", {}) if k != fp]
            if other:
                print(f"  other input fingerprints on disk for tag {base_tag}: "
                      f"{', '.join(other)} (each keeps its OWN artifacts — a "
                      f"different --dim-field can never reuse these)")
        except Exception:                                          # pragma: no cover
            pass
    rp = art("report", tag) + ".json"
    if os.path.exists(rp):
        r = json.load(open(rp))
        print(f"  compensation: {r.get('compensation', {}).get('status')} | "
              f"verdict_allowed={r.get('verdict_allowed')} | "
              f"null_ingestion={r.get('null_ingestion')}")
        for k, c in (r.get("capture_confound_gate", {}).get("channels") or {}).items():
            print(f"  D3 [{k}]: producer_rho={c.get('producer_rho')} "
                  f"lattice_rho={c.get('lattice_rho_abs_max')} "
                  f"passes={c.get('passes')} "
                  f"qualifying={c.get('frac_qualified')}")
        for v, d in r.get("verdicts", {}).items():
            print(f"  {v}: {d.get('verdict')} (p_T1={d.get('p_T1')}, "
                  f"K={d.get('primary_level')})")


# ---------------------------------------------------------------------------
# SELFTEST — the known-answer battery
# ---------------------------------------------------------------------------
def _synth_cells(nx, ny, dim_vals, grad_vals, pitch=1000.0, rng=None):
    cx, cy = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    cells = pd.DataFrame({"cell_x": cx.ravel().astype(np.int64),
                          "cell_y": cy.ravel().astype(np.int64)})
    cells["e_center"] = (cells.cell_x + 0.5) * pitch
    cells["n_center"] = (cells.cell_y + 0.5) * pitch
    cells["dim_value"] = np.asarray(dim_vals, np.float64).ravel()
    cells["grad_value"] = np.asarray(grad_vals, np.float64).ravel()
    cells["support_dim"] = True; cells["support_grad"] = True
    cells["support_common"] = True
    cells["cell_code"] = np.arange(len(cells), dtype=np.int64)
    for c in ("n_frames", "n_scenes", "n_captures"):
        cells[c] = 100
    for name in ("dim", "grad"):
        z, _ = robust_z(cells[f"{name}_value"].to_numpy(np.float64))
        cells[f"{name}_z"] = z.astype(np.float32)
    return cells


def _site_pattern(nx, ny, ratio, rng, pattern="hex", drop_frac=0.10):
    """Site cells at ~1 per `ratio` lattice cells — the REAL ingestion geometry.

    `hex` reproduces what the dimension field actually is: h3 cell centres are a
    near-regular triangular lattice, thinned where coverage is missing, so the
    fill tiles are near-regular hexagons with irregular holes. `poisson` is the
    harsher stress arm (Voronoi tiles of very unequal size).
    """
    if pattern == "poisson":
        n = max(int(round(nx * ny / ratio)), 4)
        sel = rng.choice(nx * ny, size=n, replace=False)
        return np.stack([sel // ny, sel % ny], axis=1)
    s = math.sqrt(1.1547 * ratio)          # triangular lattice, density 1/ratio
    pts = []
    j = 0
    y = 0.0
    while y < ny:
        x = 0.0 if j % 2 == 0 else s / 2.0
        while x < nx:
            pts.append((int(round(x)) % nx, int(round(y)) % ny))
            x += s
        y += s * math.sqrt(3) / 2.0
        j += 1
    pts = np.unique(np.asarray(pts, np.int64), axis=0)
    if drop_frac > 0 and len(pts) > 8:     # coverage holes
        keep = rng.random(len(pts)) >= drop_frac
        if keep.sum() >= 8:
            pts = pts[keep]
    return pts


def _synth_cells_ingested(nx, ny, field, ratio, rng, pitch=1000.0, pattern="hex"):
    """A cells frame that went through the REAL ingestion path.

    The truth field is observed only at sparse SITE cells and nearest-filled
    onto the full lattice — piecewise-constant, Voronoi seams, ~(1 - 1/ratio) of
    the values are copies — exactly what `stage_fields` produces from a sparse
    h3 dimension field, and the support on which the D5 null must be certified.
    """
    from scipy.spatial import cKDTree
    f = np.asarray(field, np.float64)
    sites = _site_pattern(nx, ny, ratio, rng, pattern)
    cx, cy = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    cx = cx.ravel(); cy = cy.ravel()
    site_row = sites[:, 0] * ny + sites[:, 1]
    tree = cKDTree(sites.astype(np.float64))
    _, near = tree.query(np.stack([cx, cy], axis=1).astype(np.float64), k=1, workers=-1)
    src_cell = site_row[near].astype(np.int64)
    vals = f[sites[near, 0], sites[near, 1]]
    cells = _synth_cells(nx, ny, vals.reshape(nx, ny), vals.reshape(nx, ny), pitch)
    cells["dim_src_cell"] = src_cell
    cells["grad_src_cell"] = src_cell
    return cells, sites


def _smoothed_noise(nx, ny, sigma, rng):
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(rng.standard_normal((nx, ny)), sigma, mode="nearest")


def _field_step(nx, ny, amp, rng, sigma=1.5, noise=0.25):
    f = np.zeros((nx, ny))
    f[nx // 2:, :] = amp
    return f + noise * _smoothed_noise(nx, ny, sigma, rng)


def _field_ramp(nx, ny, amp, rng, sigma=1.5, noise=0.25):
    f = np.linspace(0, amp, nx)[:, None] * np.ones((1, ny))
    return f + noise * _smoothed_noise(nx, ny, sigma, rng)


def _field_const(nx, ny, rng, sigma=1.5, noise=0.25):
    return noise * _smoothed_noise(nx, ny, sigma, rng)


def _run_core(cells, args, variants=VARIANTS):
    """Transitions + null + segmentation on an in-memory cells frame (no IO)."""
    pitch = args.pitch_m
    out = {}
    for variant in variants:
        Z, sup = variant_matrix(cells, variant, args.joint_weights)
        idx = np.nonzero(sup)[0]
        xy = cells.loc[idx, ["e_center", "n_center"]].to_numpy(np.float64)
        Zs = Z[idx]
        nbr_idx, nbr_h, nbr_mask = neighbor_block(xy, args.disc_r_m, H_MIN_FRAC * pitch)
        ops = oriented_operators(xy, nbr_idx, nbr_h, nbr_mask, args.n_orient)
        C, theta, best_m, a_b, b_b = oriented_contrast(Zs, ops)
        t, _ = self_normalize(C)
        if getattr(args, "skip_n1", False):
            # `transitions_exist` is a function of the N2 statistic alone, so the
            # rate battery can skip the per-site permutation loop. Recorded, and
            # never available to a production run (no CLI path sets it).
            p = np.full(len(idx), np.nan)
            q = np.zeros(len(idx))
        else:
            p = site_split_null(Zs, nbr_idx, nbr_mask, ops, C, best_m,
                                n_draws=args.site_null_draws, seed=args.seed,
                                progress_every=0)
            q = np.full(p.shape, np.nan)
        fin = np.isfinite(p)
        if fin.any():
            q[fin] = rigor.benjamini_hochberg(p[fin])
        t_null = np.empty((args.n_sim, len(idx)), np.float32)
        sims = []
        sim_meta = []
        for c, chan in enumerate(VARIANT_CHANNELS[variant]):
            w = args.joint_weights[c] if variant == "R_joint" else 1.0
            vals_full = cells[f"{chan}_z"].to_numpy(np.float64) * float(w)
            src_full = (cells[f"{chan}_src_cell"].to_numpy(np.int64)
                        if f"{chan}_src_cell" in cells.columns else None)
            S, m = channel_null_sims(
                cells, idx, vals_full, src_full, args, pitch, seed=args.seed + c,
                n_sim=args.n_sim, null_model=getattr(args, "null_model", "matern"),
                null_marginal=getattr(args, "null_marginal", "gaussian"),
                ingestion=getattr(args, "null_ingestion", "source_then_fill"),
                variogram_pairs=200_000)
            sims.append(S); sim_meta.append(m)
        for s in range(args.n_sim):
            Zsim = np.stack([sims[c][s].astype(np.float64)
                             for c in range(Zs.shape[1])], axis=1)
            t_null[s] = self_normalize(oriented_contrast(Zsim, ops)[0])[0]
        pooled = t_null[np.isfinite(t_null)]
        tau = max(float(np.quantile(pooled, 1 - ALPHA_FIELD)), T_MIN)
        exceed = np.isfinite(t) & (t >= tau)
        is_trans = exceed & np.isfinite(q) & (q <= ALPHA_Q)
        T1_null = np.array([int(np.sum(np.isfinite(t_null[s]) & (t_null[s] >= tau)))
                            for s in range(args.n_sim)])
        T1 = int(exceed.sum())
        p_T1 = float((np.sum(T1_null >= T1) + 1) / (args.n_sim + 1))
        floor_ok = T1 >= MIN_TRANSITION_CELLS and T1 >= MIN_TRANSITION_FRAC * len(idx)
        ia, ib = adjacency_edges(cells.loc[idx, "cell_x"].to_numpy(),
                                 cells.loc[idx, "cell_y"].to_numpy(), args.connectivity)
        hier = watershed_hierarchy(len(idx), ia, ib, t)
        out[variant] = {"idx": idx, "t": t, "q": q, "tau": tau, "T1": T1,
                        "p_T1": p_T1, "floor_ok": floor_ok,
                        "transitions_exist": bool(p_T1 <= 0.05 and floor_ok),
                        "is_trans": is_trans, "hier": hier, "ia": ia, "ib": ib,
                        "T1_null_median": float(np.median(T1_null)),
                        "sim_meta": sim_meta}
    return out


def certify_rates(seeds_per_arm=8, nx=40, ny=26, n_sim=99, site_ratio=0.0,
                  ingestion="source_then_fill", pattern="hex", skip_n1=True,
                  quiet=False):
    """EXTENDED arm: false-positive rate and power over many seeds.

    `site_ratio > 0` runs every arm THROUGH THE REAL INGESTION PATH: the truth
    field is observed at ~1 site per `site_ratio` cells and nearest-filled onto
    the lattice (the r7 dimension field is ~1 per 7.8), which is the support the
    instrument actually consumes. `ingestion` selects how the NULL is built on
    that support — the certification is only meaningful when both are set.

    N1 is skipped by default here (`skip_n1`): the arm verdict
    (`transitions_exist`) is a function of the N2 statistic alone, so the
    per-site permutation loop only costs time. The selftest still runs it.
    """
    A = argparse.Namespace(
        pitch_m=1000.0, disc_r_m=3500.0, n_orient=N_ORIENT, site_null_draws=49,
        n_sim=n_sim, seed=0, joint_weights=(1.0, 1.0), connectivity=CONNECTIVITY,
        null_model="matern", null_marginal="gaussian", null_ingestion=ingestion,
        skip_n1=bool(skip_n1))

    def wavy(nx, ny, rng):
        x = np.arange(nx)[:, None]; y = np.arange(ny)[None, :]
        return (2.0 * np.sin(2 * np.pi * x / 23.0) * np.cos(2 * np.pi * y / 17.0)
                + 0.25 * _smoothed_noise(nx, ny, 1.5, rng))

    arms = {"constant (must be silent)": lambda r: _field_const(nx, ny, r),
            "smooth wave (must be silent)": lambda r: wavy(nx, ny, r),
            "linear ramp (must be silent)": lambda r: _field_ramp(nx, ny, 3.0, r),
            "step 3.0 sigma (must fire)": lambda r: _field_step(nx, ny, 3.0, r),
            "step 0.7 sigma (must fire)": lambda r: _field_step(nx, ny, 0.7, r)}
    out = {}
    for name, gen in arms.items():
        fires, ps, copyf = 0, [], []
        for s in range(seeds_per_arm):
            rng = np.random.default_rng(1000 + 7 * s)
            f = gen(rng)
            if site_ratio and site_ratio > 1:
                cells, _ = _synth_cells_ingested(nx, ny, f, site_ratio, rng,
                                                 A.pitch_m, pattern)
            else:
                cells = _synth_cells(nx, ny, f, f)
            res = _run_core(cells, A, variants=("R_dim",))["R_dim"]
            ps.append(res["p_T1"])
            copyf.append(res["sim_meta"][0].get("field_copy_frac", 0.0))
            fires += int(res["transitions_exist"])
        out[name] = {"fires": fires, "n": seeds_per_arm,
                     "p_T1": sorted(round(p, 3) for p in ps),
                     "field_copy_frac": round(float(np.mean(copyf)), 3)}
        if not quiet:
            print(f"  {name:32s} fires {fires}/{seeds_per_arm}  "
                  f"p={out[name]['p_T1']}")
    return out


def certify_ingestion(seeds_per_arm=24, nx=40, ny=26, n_sim=99, site_ratio=7.8,
                      pattern=None):
    """D5 CERTIFICATION: the null, on the ingestion path the field actually uses.

    Every arm is run three ways and printed side by side:
      direct           — the field read straight off the lattice (the pre-D5
                         battery; both observed and null are dense)
      filled/legacy    — the field nearest-filled from sparse sites, null still
                         simulated on the dense lattice (THE DEFECT)
      filled/fixed     — the same filled field, null fitted at the SOURCE cells
                         and pushed through the identical fill (the fix)
    ... and, unless a `pattern` is forced, under BOTH site geometries, because
    the defect's size depends on the geometry and quoting only the kinder one
    would hide it:
      poisson — irregular tiles (very unequal Voronoi cells). This is where the
                defect is largest, and it is the honest model of a coverage-
                driven support: h3 cells exist only where somebody drove.
      hex     — near-regular tiles, thinned 10% (h3 centres with coverage holes).

    The constant arm is the false-positive arm. Note its nominal level is
    alpha = 0.05: a correctly calibrated instrument FIRES on ~1 in 20 structureless
    fields by construction, so the target is "indistinguishable from 5%", not
    "zero". Ramp and wave must stay silent; the planted steps must still fire.
    """
    pats = [pattern] if pattern else ["poisson", "hex"]
    print(f"D5 ingestion certification — {nx}x{ny} lattice, 1 km pitch, R=3.5 km, "
          f"{n_sim} sims, {seeds_per_arm} seeds/arm, ~1 site per {site_ratio} cells")
    print(f"  site geometries: {', '.join(pats)}   "
          f"(nominal false-positive level alpha = 0.05)\n")
    runs = {
        "direct (no fill)": dict(site_ratio=0.0, ingestion="source_then_fill"),
        "filled + LEGACY null (defect)": dict(site_ratio=site_ratio,
                                              ingestion="filled_lattice"),
        "filled + FIXED null (D5)": dict(site_ratio=site_ratio,
                                         ingestion="source_then_fill"),
    }
    res = {}
    for pat in pats:
        for label, kw in runs.items():
            key = f"{pat} :: {label}" if len(pats) > 1 else label
            t0 = time.time()
            res[key] = certify_rates(seeds_per_arm=seeds_per_arm, nx=nx, ny=ny,
                                     n_sim=n_sim, pattern=pat, quiet=True, **kw)
            print(f"[{key}] ({time.time()-t0:.0f}s)")
            for a, v in res[key].items():
                print(f"    {a:32s} {v['fires']:3d}/{v['n']}  "
                      f"p_min={min(v['p_T1']):.2f}  "
                      f"fill={v['field_copy_frac']:.0%}")
    arms = list(next(iter(res.values())))
    w = max(len(a) for a in arms)
    print("\n" + f"{'arm'.ljust(w)} | " + " | ".join(f"{k:^24s}"[:24] for k in res))
    print("-" * (w + 3 + 27 * len(res)))
    for a in arms:
        row = " | ".join(f"{res[k][a]['fires']}/{res[k][a]['n']}".center(24) for k in res)
        print(f"{a.ljust(w)} | {row}")
    return res


def selftest(argv=None):
    ok_all = True
    results = []

    def check(name, cond, detail=""):
        nonlocal ok_all
        ok_all &= bool(cond)
        results.append((name, bool(cond), detail))
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}"
              + (f" — {detail}" if detail else ""))

    print("s21_region_discovery selftest (CPU, synthetic)\n")
    t0 = time.time()
    A = argparse.Namespace(
        pitch_m=1000.0, disc_r_m=3500.0, n_orient=N_ORIENT,
        site_null_draws=49, n_sim=99, seed=0, joint_weights=(1.0, 1.0),
        connectivity=CONNECTIVITY, null_model="matern", null_marginal="gaussian",
        null_ingestion="source_then_fill", max_capture_rho=MAX_CAPTURE_RHO,
        k_ladder=list(K_LADDER), min_region_cells=MIN_REGION_CELLS,
        min_component_cells=MIN_COMPONENT_CELLS,
        min_refinement_cells=MIN_REFINEMENT_CELLS, stability_draws=5,
        stability_level=8, stability_noise_frac=0.25, variogram_pairs=200_000)

    # ---- 1. the reused estimator core matches s16's inline expression -------
    rng = np.random.default_rng(0)
    d = rng.random(50) * 2; h = 30 + rng.random(50) * 1970; nug = 0.3
    s16_inline = float(np.median(np.maximum(d - nug, 0.0) / h))
    check("above_nugget_slope == s16 inline expression",
          abs(above_nugget_slope(d, h, nug) - s16_inline) < 1e-15,
          ABOVE_NUGGET_SOURCE)
    D = np.tile(d, (3, 1)); H = np.tile(h, (3, 1)); M = np.ones_like(D, bool)
    check("above_nugget_slope_rows == scalar version",
          np.allclose(above_nugget_slope_rows(D, H, nug, M), s16_inline))

    # ---- 2. partition metrics ----------------------------------------------
    a = np.array([0, 0, 1, 1, 2, 2]); b = np.array([0, 0, 1, 1, 2, 2])
    check("ARI(identical) == 1", abs(adjusted_rand(a, b) - 1.0) < 1e-12)
    check("VI(identical) == 0", abs(variation_of_information(a, b)) < 1e-12)
    r0 = np.random.default_rng(11)
    ra, rb = r0.integers(0, 4, 400), r0.integers(0, 4, 400)
    check("ARI(independent random labelings) ~ 0", abs(adjusted_rand(ra, rb)) < 0.1,
          f"ari={adjusted_rand(ra, rb):.4f}")
    try:
        from sklearn.metrics import adjusted_rand_score, mutual_info_score
        r1, r2 = rng.integers(0, 5, 200), rng.integers(0, 4, 200)
        check("ARI matches sklearn",
              abs(adjusted_rand(r1, r2) - adjusted_rand_score(r1, r2)) < 1e-10)
    except Exception as e:                                        # pragma: no cover
        check("ARI matches sklearn", True, f"sklearn unavailable ({e}) — SKIPPED")

    # ---- 3. STEP field: boundaries MUST be detected + localized ------------
    nx, ny = 40, 26
    rng = np.random.default_rng(1)
    fs = _field_step(nx, ny, amp=3.0, rng=rng)
    cells = _synth_cells(nx, ny, fs, fs)
    # The oriented contrast reads a disc of radius R, so a break is localized to
    # within ~R by construction: the exceedance band is R/pitch cells wide on
    # each side. The tolerance is therefore the INSTRUMENT'S RESOLUTION, not a
    # relaxed threshold (measured: the step+ramp exceedance set is exactly the
    # 6-cell band x in [17, 22] around a break at 19.5).
    LOC_TOL = int(math.ceil(A.disc_r_m / A.pitch_m)) - 1
    res = _run_core(cells, A, variants=("R_dim",))["R_dim"]
    check("step: transitions_exist", res["transitions_exist"],
          f"T1={res['T1']} (null median {res['T1_null_median']:.0f}) p={res['p_T1']:.3f}")
    tx = cells.cell_x.to_numpy()[res["idx"]][res["is_trans"]]
    if tx.size:
        check("step: transition set localizes on the planted break",
              float(np.mean(np.abs(tx - (nx // 2 - 0.5)) <= LOC_TOL)) >= 0.9,
              f"{np.mean(np.abs(tx - (nx//2-0.5)) <= LOC_TOL):.2f} within {LOC_TOL} "
              f"cells = the R={A.disc_r_m:.0f} m disc resolution (n={tx.size})")
    else:
        check("step: transition set localizes on the planted break", False, "empty set")
    lab, _ = watershed_partition(res["hier"], len(res["idx"]), 2)
    truth = (cells.cell_x.to_numpy()[res["idx"]] >= nx // 2).astype(int)
    check("step: 2-region watershed recovers the planted partition",
          adjusted_rand(lab, truth) > 0.8, f"ARI={adjusted_rand(lab, truth):.3f}")

    # ---- 4. RAMP of EQUAL amplitude: the certification arm -----------------
    rng = np.random.default_rng(2)
    fr = _field_ramp(nx, ny, amp=3.0, rng=rng)
    cells_r = _synth_cells(nx, ny, fr, fr)
    res_r = _run_core(cells_r, A, variants=("R_dim",))["R_dim"]
    check("RAMP of equal amplitude yields NO boundaries "
          "(the top-percentile defect's certification arm)",
          not res_r["transitions_exist"],
          f"T1={res_r['T1']} (null median {res_r['T1_null_median']:.0f}) "
          f"p={res_r['p_T1']:.3f}")

    # ---- 5. CONSTANT field: silent ----------------------------------------
    rng = np.random.default_rng(3)
    fc = _field_const(nx, ny, rng)
    cells_c = _synth_cells(nx, ny, fc, fc)
    res_c = _run_core(cells_c, A, variants=("R_dim",))["R_dim"]
    check("constant field yields NO boundaries", not res_c["transitions_exist"],
          f"T1={res_c['T1']} p={res_c['p_T1']:.3f}")

    # ---- 6. STEP + RAMP: the break is still localized ----------------------
    rng = np.random.default_rng(4)
    fsr = _field_step(nx, ny, amp=3.0, rng=rng) + _field_ramp(nx, ny, 3.0, rng, noise=0.0)
    cells_sr = _synth_cells(nx, ny, fsr, fsr)
    res_sr = _run_core(cells_sr, A, variants=("R_dim",))["R_dim"]
    tx = cells_sr.cell_x.to_numpy()[res_sr["idx"]][res_sr["is_trans"]]
    check("step+ramp: break detected", res_sr["transitions_exist"],
          f"T1={res_sr['T1']} p={res_sr['p_T1']:.3f}")
    check("step+ramp: break localized at the step, not spread over the ramp",
          tx.size > 0 and float(np.mean(np.abs(tx - (nx // 2 - 0.5)) <= LOC_TOL)) >= 0.9,
          f"{(np.mean(np.abs(tx-(nx//2-0.5))<=LOC_TOL) if tx.size else 0):.2f} within "
          f"{LOC_TOL} cells")

    # ---- 6b. SMOOTH WAVE field: structured, smooth, NO breaks --------------
    # The adversary the top-percentile edge flag always fails: a field with real
    # spatial organization and no discontinuity anywhere.
    rng = np.random.default_rng(41)
    x_ = np.arange(nx)[:, None]; y_ = np.arange(ny)[None, :]
    fw = 2.0 * np.sin(2 * np.pi * x_ / 23.0) * np.cos(2 * np.pi * y_ / 17.0) \
        + 0.25 * _smoothed_noise(nx, ny, 1.5, rng)
    res_w = _run_core(_synth_cells(nx, ny, fw, fw), A, variants=("R_dim",))["R_dim"]
    check("SMOOTH WAVE field (organized but unbroken) yields NO boundaries",
          not res_w["transitions_exist"],
          f"T1={res_w['T1']} (null median {res_w['T1_null_median']:.0f}) "
          f"p={res_w['p_T1']:.3f}")

    # ---- 7. DISSOCIATION: two channels, boundaries in different places -----
    rng = np.random.default_rng(5)
    fd = _field_step(nx, ny, 3.0, rng)                       # break at x = nx/2
    fg = np.zeros((nx, ny)); fg[:, ny // 2:] = 3.0            # break at y = ny/2
    fg = fg + 0.25 * _smoothed_noise(nx, ny, 1.5, rng)
    cells_d = _synth_cells(nx, ny, fd, fg)
    res_d = _run_core(cells_d, A, variants=("R_dim", "R_grad", "R_joint"))
    ia, ib = adjacency_edges(cells_d.cell_x.to_numpy(), cells_d.cell_y.to_numpy(), 8)
    ld, _ = watershed_partition(res_d["R_dim"]["hier"], len(cells_d), 2)
    lg, _ = watershed_partition(res_d["R_grad"]["hier"], len(cells_d), 2)
    check("dissociation: R_dim and R_grad disagree", adjusted_rand(ld, lg) < 0.3,
          f"ARI(R_dim,R_grad)={adjusted_rand(ld, lg):.3f}")
    td = np.zeros(len(cells_d), bool); tg = np.zeros(len(cells_d), bool)
    td[res_d["R_dim"]["idx"][res_d["R_dim"]["is_trans"]]] = True
    tg[res_d["R_grad"]["idx"][res_d["R_grad"]["is_trans"]]] = True
    check("dissociation: dim_only AND grad_only sets are both non-empty",
          int((td & ~tg).sum()) > 0 and int((tg & ~td).sum()) > 0,
          f"dim_only={int((td&~tg).sum())} grad_only={int((tg&~td).sum())} "
          f"both={int((td&tg).sum())}")
    ref = finest_common_refinement([ld, lg], ia, ib)
    check("finest common refinement is a COMMON refinement (every part inside one "
          "part of each input)",
          all(pd.Series(l[ref == u]).nunique() == 1
              for u in np.unique(ref) for l in (ld, lg)),
          f"{np.unique(ref).size} parts")
    check("finest common refinement is FINER than each input",
          np.unique(ref).size >= max(np.unique(ld).size, np.unique(lg).size))
    from scipy.sparse.csgraph import connected_components
    import scipy.sparse as sp
    contig = True
    for u in np.unique(ref):
        m = ref == u
        sel = m[ia] & m[ib]
        if m.sum() > 1:
            loc = {int(g): i for i, g in enumerate(np.nonzero(m)[0])}
            g = sp.csr_matrix((np.ones(int(sel.sum())),
                               ([loc[int(x)] for x in ia[sel]],
                                [loc[int(x)] for x in ib[sel]])),
                              shape=(int(m.sum()), int(m.sum())))
            if connected_components(g.maximum(g.T), directed=False)[0] != 1:
                contig = False
    check("every refinement part is CONTIGUOUS", contig)

    # ---- 8. hierarchy is nested + deterministic ---------------------------
    h = res_d["R_dim"]["hier"]
    l4, _ = watershed_partition(h, len(cells_d), 4)
    l8, _ = watershed_partition(h, len(cells_d), 8)
    nested = all(pd.Series(l4[l8 == u]).nunique() == 1 for u in np.unique(l8))
    check("watershed hierarchy is NESTED (K=8 refines K=4)", nested)
    h2 = watershed_hierarchy(len(cells_d), ia, ib,
                             np.where(np.isfinite(res_d["R_dim"]["t"]),
                                      res_d["R_dim"]["t"],
                                      np.nanmax(res_d["R_dim"]["t"])))
    l4b, _ = watershed_partition(h2, len(cells_d), 4)
    check("segmentation is DETERMINISTIC", np.array_equal(l4, l4b))

    # ---- 9. region ids are stable + content-hashed ------------------------
    ids1, hs1, _ = region_ids(l4, cells_d.cell_code.to_numpy(), "R_dim", "watershed", 4)
    ids2, hs2, _ = region_ids(l4, cells_d.cell_code.to_numpy(), "R_dim", "watershed", 4)
    check("region ids + content hashes are reproducible",
          np.array_equal(ids1, ids2) and hs1 == hs2)

    # ---- 10. merge_undersized never drops a cell --------------------------
    lab_m, nmg = merge_undersized(l8, ia, ib, 20, edge_w=h["adj_w"])
    check("merge_undersized preserves every cell", len(lab_m) == len(l8))
    check("merge_undersized removes undersized regions",
          all(np.bincount(lab_m) >= 20) or np.unique(lab_m).size == 1,
          f"{nmg} merges, {np.unique(lab_m).size} regions")

    # ---- 11. Ward comparator ---------------------------------------------
    Zd = np.stack([cells_d.dim_z.to_numpy(np.float64)], axis=1)
    wp = ward_hierarchy(Zd, ia, ib, len(cells_d))
    if wp is None:
        check("Ward comparator (optional dep)", True, "sklearn absent — SKIPPED loudly")
    else:
        lw, _ = ward_partition(wp, len(cells_d), 2)
        truth = (cells_d.cell_x.to_numpy() >= nx // 2).astype(int)
        check("Ward comparator recovers the planted 2-region split",
              adjusted_rand(lw, truth) > 0.5, f"ARI={adjusted_rand(lw, truth):.3f}")
        cc = np.zeros(len(cells_d), bool)
        contig_ok = True
        for u in np.unique(lw):
            m = lw == u
            sel = m[ia] & m[ib]
            if m.sum() > 1:
                loc = {int(g): i for i, g in enumerate(np.nonzero(m)[0])}
                g = sp.csr_matrix((np.ones(int(sel.sum())),
                                   ([loc[int(x)] for x in ia[sel]],
                                    [loc[int(x)] for x in ib[sel]])),
                                  shape=(int(m.sum()), int(m.sum())))
                if connected_components(g.maximum(g.T), directed=False)[0] != 1:
                    contig_ok = False
        check("Ward regions are contiguous", contig_ok)

    # ---- 12. D3: the gate is a MEASUREMENT, not an attestation -------------
    def _prov(rho, mode="matched_stratum_count", col="value", frac=0.679):
        return {"schema": fprov.SCHEMA, "producer": "selftest",
                "written_utc": "2026-08-10T00:00:00Z", "field_path": "/x/f.parquet",
                "value_cols": [col],
                "sampling": {"mode": mode, "stratum_kind": "capture",
                             "n_strata_matched": 200},
                "qualification": {"n_units_total": 4909, "n_units_qualified": 3333,
                                  "frac_qualified": frac,
                                  "exclusion_rule": "too few strata -> EXCLUDED"},
                "capture_confound": {col: {"spearman_vs_n_captures": rho,
                                           "n_units": 3333, "measured_on": "test"}},
                "capture_stratified": True}

    def _fm(prov_dim, prov_grad=None, col="value"):
        return {"dim": {"path": "x", "value_col": col, "provenance": prov_dim,
                        "provenance_status": {"present": prov_dim is not None,
                                              "valid": prov_dim is not None}},
                "grad": {"path": "y", "value_col": col,
                         "provenance": prov_grad if prov_grad is not None else _prov(0.02),
                         "provenance_status": {"present": True, "valid": True}}}

    gate_args = argparse.Namespace(compensation="require_stratified",
                                   max_capture_rho=MAX_CAPTURE_RHO)
    # a cells frame whose values carry NO capture correlation (counts constant),
    # so only the producer's number can move the gate
    fake = _synth_cells(8, 8, np.arange(64).reshape(8, 8) * 0.01,
                        np.arange(64).reshape(8, 8) * 0.01)
    try:
        compensation_gate(fake, _fm(None), gate_args)
        check("D3 gate refuses a field with NO producer measurement", False,
              "did NOT refuse")
    except SystemExit as e:
        check("D3 gate refuses a field with NO producer measurement",
              "D3 PRECONDITION" in str(e) and "no producer measurement" in str(e))
    # THE DEFECT THIS FIXES: attestation true, measurement 0.344 -> must refuse
    try:
        compensation_gate(fake, _fm(_prov(0.344, mode="one_per_capture")), gate_args)
        check("D3 gate refuses capture_stratified:true with rho=0.344 "
              "(the attestation-boolean defect)", False, "did NOT refuse")
    except SystemExit as e:
        check("D3 gate refuses capture_stratified:true with rho=0.344 "
              "(the attestation-boolean defect)",
              "0.344" in str(e) and "D3 PRECONDITION" in str(e))
    # just over / just under the bar
    try:
        compensation_gate(fake, _fm(_prov(MAX_CAPTURE_RHO + 0.01)), gate_args)
        check("D3 gate refuses just ABOVE the registered bar", False, "did NOT refuse")
    except SystemExit:
        check("D3 gate refuses just ABOVE the registered bar", True)
    r2 = compensation_gate(fake, _fm(_prov(0.5 * CAPTURE_RHO_WARN)), gate_args)
    check("D3 gate passes a MEASURED-clean field",
          r2["status"] == COMPLIANT_COMPENSATION and r2["verdict_allowed"] is True,
          f"status={r2['status']}")
    check("D3 gate reports the qualifying fraction and the exclusion count",
          abs(r2["channels"]["dim"]["frac_qualified"] - 0.679) < 1e-9
          and r2["channels"]["dim"]["n_units_excluded"] == 4909 - 3333)
    r3 = compensation_gate(fake, _fm(_prov(0.5 * (MAX_CAPTURE_RHO
                                                  + CAPTURE_RHO_WARN))), gate_args)
    check("D3 badges a MARGINAL field (between the warn line and the bar)",
          r3["verdict_allowed"] is True and r3["channels"]["dim"]["marginal"] is True)
    # the gradient channel is gated too (D3: "Both fields are gated")
    try:
        compensation_gate(fake, _fm(_prov(0.02), prov_grad=_prov(0.40)), gate_args)
        check("D3 gate refuses when only the GRADIENT channel fails", False,
              "did NOT refuse")
    except SystemExit as e:
        check("D3 gate refuses when only the GRADIENT channel fails",
              "[grad]" in str(e))
    r4 = compensation_gate(fake, _fm(_prov(0.9)),
                           argparse.Namespace(compensation="none",
                                              max_capture_rho=MAX_CAPTURE_RHO))
    check("D3 override badges the run and refuses the verdict",
          r4["status"] == "UNCOMPENSATED" and r4["verdict_allowed"] is False)
    r5 = compensation_gate(fake, _fm(_prov(0.02)),
                           argparse.Namespace(compensation="require_stratified",
                                              max_capture_rho=0.9))
    check("a RELAXED bar is accepted but badged and refuses the verdict",
          r5.get("bar_relaxed") is True and r5["verdict_allowed"] is False)
    # the lattice re-measurement is a gate in its own right: a clean sidecar
    # cannot rescue a field that is confounded AS CONSUMED
    conf = _synth_cells(10, 10, np.zeros((10, 10)), np.zeros((10, 10)))
    rng_c = np.random.default_rng(9)
    caps = rng_c.integers(1, 500, len(conf))
    conf["n_captures"] = caps
    conf["dim_value"] = np.log(caps) + 0.01 * rng_c.standard_normal(len(conf))
    conf["grad_value"] = 0.01 * rng_c.standard_normal(len(conf))
    try:
        compensation_gate(conf, _fm(_prov(0.01)), gate_args)
        check("D3 gate refuses on its OWN lattice re-measurement even when the "
              "sidecar reads clean", False, "did NOT refuse")
    except SystemExit as e:
        check("D3 gate refuses on its OWN lattice re-measurement even when the "
              "sidecar reads clean", "lattice re-measurement" in str(e))

    # ---- 12b. D7: the refinement contract compares LIKE WITH LIKE ----------
    # 30-cell chain, two inputs whose overlap makes an undersized part that must
    # be merged. The raw refinement is still a common refinement; the merged one
    # is not, and saying so is the point. The pre-fix expression compared raw
    # part ids against merged masks and returned False whenever anything merged.
    n_chain = 30
    ia_c, ib_c = adjacency_edges(np.arange(n_chain), np.zeros(n_chain, np.int64), 8)
    la = (np.arange(n_chain) >= 15).astype(np.int64)
    lb = (np.arange(n_chain) >= 13).astype(np.int64)
    raw_c = finest_common_refinement([la, lb], ia_c, ib_c)
    merged_c, n_mg = merge_undersized(raw_c, ia_c, ib_c, 4)
    check("D7 setup: the 30-cell chain really does merge an undersized part",
          n_mg > 0 and np.unique(merged_c).size < np.unique(raw_c).size,
          f"{np.unique(raw_c).size} raw -> {np.unique(merged_c).size} merged, "
          f"{n_mg} merges")
    check("D7: raw refinement IS a common refinement even when parts merge",
          is_common_refinement(raw_c, [la, lb]) is True)
    old_expr = all(pd.Series(l[merged_c == u]).nunique() == 1
                   for u in np.unique(raw_c) for l in (la, lb))
    check("D7: the pre-fix expression was wrong on this case (it is False here)",
          old_expr is False,
          "raw ids vs merged masks — the bug the fixed check no longer has")
    check("D7: merged partition is correctly reported as NOT a common refinement",
          is_common_refinement(merged_c, [la, lb]) is False)

    # ---- 12c. D5: the null travels the SAME ingestion path -----------------
    nxi, nyi, ratio = 26, 18, 7.8
    rng_i = np.random.default_rng(17)
    f_i = _field_const(nxi, nyi, rng_i)
    cells_i, sites_i = _synth_cells_ingested(nxi, nyi, f_i, ratio, rng_i, A.pitch_m)
    srcs = cells_i.dim_src_cell.to_numpy()
    copy_frac = float(np.mean(srcs != np.arange(len(cells_i))))
    check("D5 setup: the ingested field is mostly nearest-fill COPIES",
          copy_frac > 0.7 and len(np.unique(srcs)) == len(sites_i),
          f"{copy_frac:.1%} copies, {len(np.unique(srcs))} source cells, "
          f"{len(cells_i)/len(np.unique(srcs)):.1f} cells per source")
    idx_i = np.arange(len(cells_i))
    vals_i = cells_i.dim_z.to_numpy(np.float64)
    S_fix, m_fix = channel_null_sims(cells_i, idx_i, vals_i, srcs, A, A.pitch_m,
                                     seed=1, n_sim=8, ingestion="source_then_fill")
    S_leg, m_leg = channel_null_sims(cells_i, idx_i, vals_i, srcs, A, A.pitch_m,
                                     seed=1, n_sim=8, ingestion="filled_lattice")
    # the fixed null must be constant on exactly the same tiles as the field
    same_tile = np.nonzero(srcs == srcs[0])[0]
    check("D5: the fixed null is piecewise-constant on the SAME tiles",
          np.allclose(S_fix[:, same_tile], S_fix[:, [same_tile[0]]]) and
          same_tile.size > 1,
          f"tile of {same_tile.size} cells")
    check("D5: the legacy null is NOT (it has no seams — the defect)",
          not np.allclose(S_leg[:, same_tile], S_leg[:, [same_tile[0]]]))
    _, m_nomap = channel_null_sims(cells_i, idx_i, vals_i, None, A, A.pitch_m,
                                   seed=1, n_sim=2, ingestion="source_then_fill")
    check("D5: a MISSING fill map is recorded, never silently treated as fixed",
          m_nomap["ingestion_map"] == "absent"
          and "NO MAP" in m_nomap["ingestion_effective"],
          m_nomap["ingestion_effective"])
    # ... and must reproduce the observed SHORT-LAG STRUCTURE. The discriminating
    # statistic is not the average increment (the legacy fit absorbs the seams
    # into a big nugget and lands at a similar average) but its SHAPE: on the
    # ingested field most adjacent pairs sit inside one tile and differ by
    # EXACTLY zero, with the whole variation concentrated at the seams. A dense
    # null spreads the same variance over every pair, which is what turns seams
    # into detections.
    ia_i, ib_i = adjacency_edges(cells_i.cell_x.to_numpy(), cells_i.cell_y.to_numpy(), 8)

    def flat_frac(v):
        return float(np.mean(np.abs(np.asarray(v)[ia_i] - np.asarray(v)[ib_i]) < 1e-9))
    p_obs = flat_frac(vals_i)
    p_fix = float(np.mean([flat_frac(s) for s in S_fix]))
    p_leg = float(np.mean([flat_frac(s) for s in S_leg]))
    check("D5: the fixed null reproduces the observed within-tile structure; the "
          "legacy null has none of it",
          abs(p_fix - p_obs) < 0.02 and p_leg < 0.05 and p_obs > 0.4,
          f"flat-pair fraction: observed {p_obs:.3f}, fixed {p_fix:.3f}, "
          f"legacy {p_leg:.3f}")
    # the arm that actually matters, at low replication (the full battery is
    # `certify-ingestion`): a structureless field, ingested, must stay silent
    cr_fix = certify_rates(seeds_per_arm=2, nx=nxi, ny=nyi, n_sim=49,
                           site_ratio=ratio, ingestion="source_then_fill", quiet=True)
    fp_const = cr_fix["constant (must be silent)"]
    check("D5: a structureless field read through the ingestion path stays SILENT "
          "with the fixed null", fp_const["fires"] == 0,
          f"{fp_const['fires']}/{fp_const['n']} fires, p={fp_const['p_T1']}")

    # ---- 12d. D8: checkpoints are keyed to the INPUT field ----------------
    import tempfile as _tf
    _d = _tf.mkdtemp(prefix="s21_fp_")
    pa = os.path.join(_d, "a.parquet"); pb = os.path.join(_d, "b.parquet")
    for p_ in (pa, pb):
        pd.DataFrame({"e": [1.0], "n": [1.0], "value": [1.0]}).to_parquet(p_, index=False)
    mk = lambda dim, extra=(): _parser().parse_args(          # noqa: E731
        ["run", "--dim-field", dim, "--grad-field", pa, "--no-counts",
         "--dim-value-col", "value", "--grad-value-col", "value"] + list(extra))
    fp_a1, _ = input_fingerprint(mk(pa))
    fp_a2, _ = input_fingerprint(mk(pa))
    fp_b, _ = input_fingerprint(mk(pb))
    check("D8: the fingerprint is stable for identical inputs", fp_a1 == fp_a2, fp_a1)
    check("D8: a DIFFERENT --dim-field gives a different artifact key",
          fp_a1 != fp_b, f"{fp_a1} vs {fp_b}")
    fp_par, _ = input_fingerprint(mk(pa, ["--disc-r-m", "5000"]))
    check("D8: a changed estimator parameter gives a different artifact key",
          fp_a1 != fp_par)
    os.utime(pa, ns=(2_000_000_000 * 10**9, 2_000_000_000 * 10**9))
    fp_touch, _ = input_fingerprint(mk(pa))
    check("D8: a REWRITTEN field (same path, new mtime) gives a different key",
          fp_a1 != fp_touch)

    # ---- 13. end-to-end plumbing in an isolated dir ------------------------
    e2e = _selftest_e2e()
    for nm, cond, det in e2e:
        check(nm, cond, det)

    print(f"\n{'ALL PASS' if ok_all else 'FAILURES PRESENT'} — "
          f"{sum(1 for _, c, _ in results if c)}/{len(results)} checks, "
          f"{time.time()-t0:.0f}s")
    return 0 if ok_all else 1


def _selftest_e2e():
    """Full stage chain on synthetic field parquets in an isolated directory."""
    import tempfile
    out = []
    tmp = tempfile.mkdtemp(prefix="s21_selftest_")
    prev = os.environ.get("S21_OUT")
    os.environ["S21_OUT"] = tmp
    try:
        nx, ny, pitch = 34, 24, 1000.0
        rng = np.random.default_rng(7)
        fd = _field_step(nx, ny, 3.0, rng)
        fg = np.zeros((nx, ny)); fg[:, ny // 2:] = 3.0
        fg = fg + 0.25 * _smoothed_noise(nx, ny, 1.5, rng)
        cx, cy = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
        e = (cx.ravel() + 0.5) * pitch + 2_600_000
        n = (cy.ravel() + 0.5) * pitch + 1_200_000
        dp = os.path.join(tmp, "synth_dim.parquet")
        gp = os.path.join(tmp, "synth_grad.parquet")
        # capture counts that carry rank variation but no relation to the field,
        # so the INDEPENDENT lattice re-measurement is computable and clean
        caps = np.random.default_rng(21).integers(5, 400, e.size)
        pd.DataFrame({"e": e, "n": n, "value": fd.ravel(),
                      "n_distinct_captures": caps}).to_parquet(dp, index=False)
        pd.DataFrame({"e": e, "n": n, "value": fg.ravel()}).to_parquet(gp, index=False)

        def _sidecar(path, rho):
            return fprov.write_provenance(
                path, producer="s21 selftest", value_cols=["value"], level="synthetic",
                sampling={"mode": "matched_stratum_count", "stratum_kind": "capture",
                          "n_strata_matched": 200, "rows_per_stratum": 4},
                qualification={"n_units_total": 1000, "n_units_qualified": 679,
                               "frac_qualified": 0.679,
                               "exclusion_rule": "fewer than 200 distinct captures "
                                                 "-> EXCLUDED, never padded"},
                capture_confound={"value": {"spearman_vs_n_captures": rho,
                                            "n_units": 679,
                                            "measured_on": "synthetic"}})
        _sidecar(dp, 0.03)
        _sidecar(gp, 0.02)
        base = ["--dim-field", dp, "--dim-value-col", "value",
                "--dim-x-col", "e", "--dim-y-col", "n",
                "--grad-field", gp, "--grad-value-col", "value",
                "--grad-x-col", "e", "--grad-y-col", "n",
                "--no-counts", "--n-sim", "49", "--site-null-draws", "49",
                "--disc-r-m", "3500", "--k-ladder", "2,4,8",
                "--stability-draws", "3", "--tag", "selftest"]
        A = _parser().parse_args(["run"] + base)
        rep = run_all(A)
        T = A.run_tag
        out.append(("e2e: artifacts are keyed to the input fingerprint",
                    T.endswith("_" + A.input_fingerprint)
                    and os.path.exists(art("report", T) + ".json"), T))
        out.append(("e2e: verdict allowed on a MEASURED-clean field",
                    rep["verdict_allowed"] is True,
                    json.dumps(rep["capture_confound_gate"]["channels"])[:160]))
        out.append(("e2e: the report carries the qualifying fraction (never hidden)",
                    abs((rep["capture_confound_gate"]["channels"]["dim"]
                         .get("frac_qualified") or 0) - 0.679) < 1e-9, ""))
        out.append(("e2e: the null records the fixed ingestion path",
                    rep["null"]["design"]["ingestion"] == "source_then_fill", ""))
        out.append(("e2e: R_dim reads boundaries_present",
                    rep["verdicts"]["R_dim"]["verdict"] == "boundaries_present",
                    json.dumps(rep["verdicts"]["R_dim"])[:120]))
        agr = rep["agreement"]
        out.append(("e2e: dissociation table emitted",
                    bool(agr.get("dissociation", {}).get("counts")),
                    str(agr.get("dissociation", {}).get("counts"))))
        out.append(("e2e: finest common refinement emitted + is a refinement",
                    agr.get("refinement", {}).get("raw_is_common_refinement") is True,
                    str(agr.get("refinement", {}).get("n_parts_merged"))))
        asg = pd.read_parquet(art("assignment_cells", T) + ".parquet")
        out.append(("e2e: per-cell assignment covers all 3 variants",
                    set(asg.variant.unique()) == set(VARIANTS),
                    str(sorted(asg.variant.unique()))))
        summ = pd.read_parquet(art("summary", T) + ".parquet")
        out.append(("e2e: region summary + boundary tables non-empty",
                    len(summ) > 0 and os.path.exists(
                        art("boundaries", T) + ".parquet"), f"{len(summ)} rows"))
        dup = summ.duplicated(["variant", "method", "level_k", "region_id"]).sum()
        out.append(("e2e: region ids unique per (variant, method, level)",
                    dup == 0, f"{int(dup)} duplicates"))
        bnd = pd.read_parquet(art("boundaries", T) + ".parquet")
        out.append(("e2e: boundary rows carry a support flag",
                    "supported" in bnd.columns and len(bnd) > 0,
                    f"{len(bnd)} boundary rows"))
        # rerun is a no-op checkpoint (same inputs -> same fingerprint -> reuse)
        A2 = _parser().parse_args(["run"] + base)
        rep2 = run_all(A2)
        out.append(("e2e: rerun is checkpoint-idempotent",
                    A2.run_tag == T and rep2["verdicts"]["R_dim"]["verdict"]
                    == rep["verdicts"]["R_dim"]["verdict"],
                    f"{A2.run_tag} / {rep2['verdicts']['R_dim']['verdict']}"))
        # D8 END TO END: a DIFFERENT dimension field cannot reuse these artifacts
        dp2 = os.path.join(tmp, "synth_dim_other.parquet")
        pd.DataFrame({"e": e, "n": n, "value": fg.ravel(),
                      "n_distinct_captures": caps}).to_parquet(dp2, index=False)
        _sidecar(dp2, 0.01)
        base2 = ["--dim-field" if x == "--dim-field" else x for x in base]
        base2[base2.index(dp)] = dp2
        A3 = _parser().parse_args(["fields"] + base2)
        run_all(A3)
        out.append(("e2e (D8): a different --dim-field writes its OWN artifacts, "
                    "it does not reuse the previous field's",
                    A3.run_tag != T and os.path.exists(art("cells", A3.run_tag)
                                                       + ".parquet"),
                    f"{T} vs {A3.run_tag}"))
        c_old = pd.read_parquet(art("cells", T) + ".parquet")
        c_new = pd.read_parquet(art("cells", A3.run_tag) + ".parquet")
        out.append(("e2e (D8): the two runs really hold different fields",
                    not np.allclose(c_old.dim_value.to_numpy(),
                                    c_new.dim_value.to_numpy()), ""))
        book = json.load(open(art("inputs", "selftest") + ".json"))
        out.append(("e2e (D8): the pointer file indexes every fingerprint",
                    set(book["fingerprints"]) >= {A.input_fingerprint,
                                                  A3.input_fingerprint},
                    str(sorted(book["fingerprints"]))))
        # LAST, because it rewrites the sidecar (which is part of the key): the
        # s19c -> s21 chain must REFUSE when the producer's own number is over
        # the bar. This is the path that used to die at SystemExit for the wrong
        # reason (no sidecar at all) and now dies for the right one.
        _sidecar(dp, 0.344)
        try:
            run_all(_parser().parse_args(["fields"] + base))
            out.append(("e2e: the chain REFUSES a field measured at rho=0.344",
                        False, "did not refuse"))
        except SystemExit as ex:
            out.append(("e2e: the chain REFUSES a field measured at rho=0.344",
                        "D3 PRECONDITION" in str(ex) and "0.344" in str(ex),
                        str(ex).strip().splitlines()[0][:90]))
    except Exception as ex:                                        # pragma: no cover
        import traceback
        traceback.print_exc()
        out.append(("e2e: chain runs end to end", False, f"{type(ex).__name__}: {ex}"))
    finally:
        if prev is None:
            os.environ.pop("S21_OUT", None)
        else:
            os.environ["S21_OUT"] = prev
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _kladder(s):
    return [int(x) for x in str(s).split(",") if x.strip()]


def _weights(s):
    v = [float(x) for x in str(s).split(",")]
    if len(v) != 2:
        raise argparse.ArgumentTypeError("--joint-weights needs 2 comma-separated values")
    return tuple(v)


def _parser():
    ap = argparse.ArgumentParser(
        description="Region discovery from spatial fields via measured transition zones "
                    "(R_dim / R_grad / R_joint).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--tag", default=None, help="reduction tag (default: active)")
    common.add_argument("--dim-field", default=None,
                        help="dimension-field parquet (default: the EXPLORATORY "
                             "s19x r7 table, which is NOT capture-stratified and "
                             "therefore refuses under D3)")
    common.add_argument("--dim-value-col", default=DEFAULT_DIM_VALUE_COL)
    common.add_argument("--dim-x-col", default=None)
    common.add_argument("--dim-y-col", default=None)
    common.add_argument("--dim-fill-max-m", type=float, default=3000.0)
    common.add_argument("--grad-field", default=None)
    common.add_argument("--grad-value-col", default=DEFAULT_GRAD_VALUE_COL)
    common.add_argument("--grad-x-col", default=None)
    common.add_argument("--grad-y-col", default=None)
    common.add_argument("--grad-fill-max-m", type=float, default=0.0)
    common.add_argument("--manifest", default=None)
    common.add_argument("--no-counts", action="store_true",
                        help="skip per-cell frame/scene/capture counts (they are "
                             "REQUIRED for caption sizing; skipping is badged)")
    common.add_argument("--compensation", choices=COMPENSATION_MODES,
                        default="require_stratified",
                        help="D3. Default REFUSES a field whose MEASURED capture "
                             "confound exceeds --max-capture-rho (an attestation "
                             "boolean is never sufficient).")
    common.add_argument("--max-capture-rho", type=float, default=MAX_CAPTURE_RHO,
                        help=f"D3 BAR: the largest |Spearman(field value, capture "
                             f"count)| a consumed field may carry, measured both by "
                             f"the producer (its `{fprov.SUFFIX}` sidecar) and "
                             f"independently on the analysis lattice. Registered "
                             f"value {MAX_CAPTURE_RHO} (the uncompensated field "
                             f"measures 0.34). The bar may be TIGHTENED; a looser "
                             f"value is accepted but badges the run and refuses "
                             f"every verdict.")
    common.add_argument("--null-ingestion", choices=NULL_INGESTION_MODES,
                        default="source_then_fill",
                        help="D5. 'source_then_fill' (default, certified) fits and "
                             "simulates the N2 null at the SOURCE cells and pushes it "
                             "through the identical nearest-fill, so the "
                             "tessellation's seams are in the null too. "
                             "'filled_lattice' is the legacy path, MEASURED "
                             "DEFECTIVE (1/6 false positives on a structureless "
                             "field); it is retained for the battery and refuses "
                             "the verdict.")
    common.add_argument("--pitch-m", type=float, default=PITCH_M)
    common.add_argument("--disc-r-m", type=float, default=DISC_R_M)
    common.add_argument("--n-orient", type=int, default=N_ORIENT)
    common.add_argument("--connectivity", type=int, choices=(4, 8), default=CONNECTIVITY)
    common.add_argument("--joint-weights", type=_weights, default=JOINT_WEIGHTS)
    common.add_argument("--site-null-draws", type=int, default=SITE_NULL_DRAWS)
    common.add_argument("--n-sim", type=int, default=N_SIM_DEFAULT)
    common.add_argument("--null-model", choices=("matern", "surrogate"),
                        default=NULL_MODEL,
                        help="N2 generator. 'matern' (default) is the certified "
                             "primary; 'surrogate' (phase randomization) is the "
                             "corroboration arm and is measured to be underpowered "
                             "against a single dominant break.")
    common.add_argument("--null-marginal", choices=("rank_match", "gaussian"),
                        default="gaussian",
                        help="surrogate arm only; rank_match measured to cost the "
                             "step arm its power")
    common.add_argument("--variogram-pairs", type=int, default=1_000_000)
    common.add_argument("--k-ladder", type=_kladder, default=list(K_LADDER))
    common.add_argument("--min-component-cells", type=int, default=MIN_COMPONENT_CELLS,
                        help="adjacency islands smaller than this are EXCLUDED from "
                             "segmentation and counted (they can carry no boundary)")
    common.add_argument("--min-region-cells", type=int, default=MIN_REGION_CELLS)
    common.add_argument("--min-refinement-cells", type=int, default=MIN_REFINEMENT_CELLS)
    common.add_argument("--refinement-level", type=int, default=None)
    common.add_argument("--stability-draws", type=int, default=STABILITY_DRAWS)
    common.add_argument("--stability-level", type=int, default=8)
    common.add_argument("--stability-noise-frac", type=float, default=0.25)
    common.add_argument("--seed", type=int, default=config.RANDOM_STATE)
    common.add_argument("--force", action="store_true")
    for name in ("fields", "transitions", "null", "segment", "compare", "report", "run"):
        sub.add_parser(name, parents=[common], help=f"stage: {name}")
    sub.add_parser("status", parents=[common], help="artifact + gate status")
    sub.add_parser("selftest", help="known-answer battery (CPU, small, fast)")
    cr = sub.add_parser("certify-rates",
                        help="EXTENDED: multi-seed false-positive rate + power "
                             "(minutes; re-run after ANY change to the estimator, "
                             "the null or the readout)")
    cr.add_argument("--seeds", type=int, default=8)
    cr.add_argument("--n-sim", type=int, default=99)
    cr.add_argument("--site-ratio", type=float, default=0.0,
                    help="lattice cells per measured SITE (0 = read the field "
                         "directly). The r7 dimension field is ~7.8.")
    cr.add_argument("--null-ingestion", choices=NULL_INGESTION_MODES,
                    default="source_then_fill")
    cr.add_argument("--site-pattern", choices=("hex", "poisson"), default="hex")
    ci = sub.add_parser("certify-ingestion",
                        help="D5: the same battery run THROUGH the nearest-fill "
                             "ingestion path, direct vs legacy-null vs fixed-null, "
                             "printed side by side")
    ci.add_argument("--seeds", type=int, default=24)
    ci.add_argument("--n-sim", type=int, default=99)
    ci.add_argument("--site-ratio", type=float, default=7.8)
    ci.add_argument("--site-pattern", choices=("hex", "poisson"), default=None,
                    help="default: run BOTH geometries (quoting only the kinder "
                         "one would hide the defect's size)")
    return ap


def main(argv=None):
    args = _parser().parse_args(argv)
    if args.cmd == "selftest":
        return selftest()
    if args.cmd == "certify-rates":
        certify_rates(seeds_per_arm=args.seeds, n_sim=args.n_sim,
                      site_ratio=args.site_ratio, ingestion=args.null_ingestion,
                      pattern=args.site_pattern)
        return 0
    if args.cmd == "certify-ingestion":
        certify_ingestion(seeds_per_arm=args.seeds, n_sim=args.n_sim,
                          site_ratio=args.site_ratio, pattern=args.site_pattern)
        return 0
    if args.cmd == "status":
        return cmd_status(args)
    args.stage = args.cmd
    run_all(args)
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
