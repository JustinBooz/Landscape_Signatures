"""s19c — CAPTURE-STRATIFIED local-dimension field (+ its bias diagnostic).

WHY THIS STEP EXISTS (user decision D3, 2026-08-10)
---------------------------------------------------
`s19_unit_geometry.py` and `s19x_h3r7.py` draw each unit's matched-n block with
``rng.choice(idx, size=min(cap, len(idx)), replace=False)`` — a UNIFORM draw over
FRAMES. Swiss street imagery is captured along roads with wildly uneven density,
so a cell's block is dominated by whichever position/road was photographed most.
`s26_local_spectrum.py` measured the consequence directly in its own
certification: effective rank 1.01 / 3.04 / 5.96 / 6.92 / 7.17 for
2 / 5 / 20 / 100 / 250 distinct captures at IDENTICAL planted dimension and
IDENTICAL matched n — a ~7x swing from capture structure alone. The registered
local-dimension field on disk is therefore partly a capture-density map, and it
is a caption-sizing input and a region-discovery input: the bias would propagate
into WHICH PLACES GET DESCRIBED.

This step re-measures the same field with EQUAL WEIGHT PER STRATUM instead of
per frame, measures the uniform-vs-stratified difference on the SAME cells at
the SAME n (turning the inferred confound into a measured one), and writes
everything to SUFFIXED artifacts. The registered `ws1_unit_geometry.parquet` /
`ws1_unit_geometry_r7.parquet` are NEVER touched (a hard guard refuses).

THE STRATUM (choice + justification)
------------------------------------
Registered nesting of the candidate groupings (each coarser than the previous,
so they form a ladder rather than alternatives in different directions):

  frame  <  scene            <  site(M)
  frame  <  capture(pano,10m) <  site(M)          [M a multiple of 10 m]

  * ``frame``   — every row its own stratum. This IS the current uniform draw;
                  kept as the explicit control arm.
  * ``scene``   — exact-LV95-coordinate group (the REGISTERED primary estimand,
                  M4; identical to `scripts/one_off/build_scene_collapsed.py`:
                  coordinates rounded to 3 decimals, hashed). Collapses the 4
                  crops of one panorama and any co-located frames.
  * ``capture`` — the s26-certified key: sequence/capture column when present,
                  else ``pano_id``, refined by a 10 m coordinate cell.
  * ``site``    — a metric cell of ``--site-cell-m`` metres. DEFAULT.

DEFAULT = ``site``, and here is why. The confound to be removed is not only
multi-crop redundancy (which `scene` and `capture` already remove) but REPEATED
TRAVERSAL: a road driven 200 times yields 200 distinct pano_ids at 200 slightly
different coordinates, so it survives BOTH `scene` and `capture` intact and keeps
dominating the cell. Measured on the frozen v2 manifest (16,576,564 rows,
2026-08-10): the s26 capture key equals THE FRAME ITSELF for **41.9%** of rows
(100% of `mapillary_expansion` 40.1%, `flickr` 1.5%, `commons` 0.4% — those
sources carry one pano_id per image), and the exact-coordinate scene equals the
frame for **26.1%** of rows (7,572,xxx scenes, reproducing the registered M4
count). For those rows `scene` and `capture` stratify NOTHING. Only a metric
cell collapses repeat traversals of the same position. The estimand this
implements is explicit: *the local dimension under a measure that is uniform
over the OBSERVED SUPPORT (occupied positions), not over the capture measure
(frames)* — a coarse areal reweighting restricted to where imagery exists. A
sequence/drive stratum (one traversal = one stratum) was REJECTED as primary: no
corpus-wide sequence column exists (only `mapillary_sequence` rows carry a
sequence prefix inside `pano_id`), and equalising drives rather than positions
would under-weight long roads and over-weight a stationary contributor. Every
alternative is a CLI option (`--stratum`), so the choice is falsifiable by
re-running.

THE FIRST FIX FAILED, AND WHY — WATER-FILLING IS INERT (2026-08-10, MEASURED)
------------------------------------------------------------------------------
The first implementation of this step drew rows by the s26 water-filling rule
(visit every stratum in random order, tier by tier, at most ``cap`` rows each,
until ``n_match`` rows are collected). On REAL data that compensation did
NOTHING: rho(local dimension, capture count) moved 0.336 -> 0.344 (UP), and the
stratified and uniform fields correlated 0.993. MECHANISM: water-filling holds
the rows-per-stratum CEILING fixed but lets the NUMBER of distinct strata in the
block float with what the cell happens to have — and the number of distinct
captures in a cell IS the coverage variable. A cell with 1,284 sites still
contributes ~1,000 distinct positions to its block while a cell with 60 sites
contributes 60, at identical n. The block's stratum diversity, hence its
measured rank, still tracked coverage.

THE COMPENSATION THIS STEP IMPLEMENTS: MATCHED STRATUM COUNT (D3 RESOLVED)
--------------------------------------------------------------------------
Hold the number of distinct strata drawn per cell FIXED across cells — matched-n
at the STRATUM level, not only at the frame level:

    every block = EXACTLY ``S`` distinct strata x EXACTLY ``c`` rows each,
    n = S * c rows, identical composition in every cell of the run.

  * the S strata are drawn uniformly WITHOUT replacement from the cell's
    QUALIFYING strata (those holding >= c rows);
  * each chosen stratum contributes exactly c rows, drawn uniformly without
    replacement from that stratum;
  * a cell with fewer than S qualifying strata is EXCLUDED — never padded, never
    estimated at a lower stratum diversity, since a block resting on 60 positions
    is a measurement of those 60 positions, not of the place.

By construction every emitted block has ``strata_used == S``,
``max_rows_one_stratum == c`` and ``strata_effective == S``: the composition
statistics that drove the old bias are CONSTANT, so they cannot correlate with
anything. What remains free is WHICH positions were photographed, i.e. the
geographic support itself — that is the estimand, not the confound.

THE COST, MEASURED, AND THE USER'S DECISION: TAKE THE COARSER, CLEAN FIELD
--------------------------------------------------------------------------
Qualifying fraction under the registered constants (site 50 m strata, c = 1),
measured 2026-08-10 over all 814 registered h3_r6 and 3,661 exploratory h3_r7
units of `outputs_v2_7b`:

  level  S      n = S*c   qualifying cells
  h3_r6  1000   1000      67.9%          <- REGISTERED FIELD (~5 km pitch)
  h3_r6   500    500      95.3%
  h3_r7   500    500       7.3%          <- finer, but 93% of cells excluded
  h3_r7  1000   1000       0.3%

User decision (2026-08-10): take the COARSER, CLEAN field (h3_r6) over the finer
biased one. Resolution is sacrificed for unbiasedness. The qualifying fraction
and the excluded cells are REPORTED, never hidden: they go into the report, into
`ws1_capture_excluded{sfx}.parquet`, and into the provenance sidecar.

CELL SIZE AND S ARE CALIBRATED, NOT CHOSEN (the `census` subcommand)
--------------------------------------------------------------------
`census` measures, per unit, the distinct-stratum count under every candidate
stratum before any embedding is touched (`ws1_capture_census_*.parquet`):

  level  stratum     median strata  frames/stratum
  h3_r6  site50m     1,284          8.0
  h3_r6  site100m      816         13.6
  h3_r7  site50m       249          7.8
  h3_r7  site25m       368          5.2

At c = 1 the qualifying test is simply ``n_strata >= S``, so the census table
gives the qualifying fraction for any S directly; at c > 1 the exact test
(``#{strata with >= c rows} >= S``) is recomputed per unit at plan time.

MATCHED-n AND MATCHED-STRATUM DISCIPLINE (dimension estimators are n-dependent)
-------------------------------------------------------------------------------
  (1) every block is EXACTLY ``n_match = S * c`` rows AND exactly S strata — no
      unit is ever estimated at its own n or its own stratum diversity;
      ``n_match`` must be a rung of the pre-registered ``rarefaction_ladder``
      (a non-rung value is refused);
  (2) the same frame prefix p = r (the full s18 frame) for every unit, every
      mode and every rep, so the Marchenko-Pastur bias is identical everywhere
      and only the CONTRAST between cells is read;
  (3) the arms are compared only on the INTERSECTION of eligibility (a unit
      enters the diagnostic only if EVERY arm can fill its quota), so the paired
      difference is never contaminated by a different unit set;
  (4) the same estimator code path, the same TwoNN <=1000-point rule, and
      ``--reps`` independent draws per (unit, mode) give a WITHIN-mode noise
      floor — the uniform-vs-stratified difference is reported against it, so a
      difference smaller than draw-to-draw noise cannot be read as a fix;
  (5) an IDENTITY GATE compares this step's uniform arm against the registered
      `ws1_unit_geometry*.parquet` values on shared units: if the uniform arm
      does not reproduce the registered estimator, the delta is an
      implementation artefact and the run refuses to write. A gate that CANNOT
      BE MEASURED (artifact absent, column absent, < 8 shared units) also
      refuses to write — passing `--allow-ungated-identity` is the only way
      through and it stamps the report and forbids the verdict.

  The legacy water-filling arm is available as `--with-waterfill-arm` — not as
  a compensation (it is measured inert) but as the falsifiable CONTROL that
  shows, on the same cells, that matched-stratum sampling is what moves the
  diagnostic.

THE GATE IS A MEASUREMENT, NOT AN ATTESTATION
----------------------------------------------
The report and the provenance sidecar carry the field's OWN capture-confound
correlations — rho(rank90_stratified, n_strata), rho(rank90_stratified,
n_frames) — beside the uniform arm's on the identical cells. A consumer must
gate on those NUMBERS; `capture_stratified: true` alone means nothing (the
inert first attempt would have carried it while reading rho ~ 0.34).

OUTPUTS (all suffixed; suffix must be non-empty)
-------------------------------------------------
  ws1_unit_geometry{sfx}.parquet          the FIELD — stratified arm only, one
                                          row per (level, unit), registered
                                          column names (rank90_n{N}, ...) so
                                          consumers work unchanged, plus
                                          provenance + stratum columns
  ws1_unit_geometry{sfx}.parquet.provenance.json   the consumer-facing sidecar:
                                          capture_stratified, strata_match,
                                          rows_per_capture, qualifying fraction,
                                          and the MEASURED confound rho values

THE SIDECAR CONTRACT (this file WRITES it; `s21_region_discovery.py` READS it)
------------------------------------------------------------------------------
Defined once, in `graph_pipeline/field_provenance.py`, and imported by both
sides so the producer's numbers and the consumer's gate cannot drift apart.
    file    <field parquet path> + ".provenance.json"
    schema  "field_provenance/1"
    written by `field_provenance.write_provenance(...)`, which VALIDATES before
            it writes — an invalid sidecar can never reach disk
    keys the consumer's gate requires (a missing one is a REFUSAL, not a default)
            sampling.mode                (registered vocabulary)
            sampling.stratum_kind
            sampling.n_strata_matched    (the FIXED strata-per-unit count)
            qualification.n_units_total / n_units_qualified / frac_qualified
            qualification.exclusion_rule
            capture_confound[<value_col>].spearman_vs_n_captures  <- THE NUMBER
            capture_confound[<value_col>].n_units
`capture_stratified: true` may also be written, but the consumer IGNORES it:
s21 gates on the measured rho against a registered bar (currently |rho| <= 0.10)
and re-measures the field independently on its own analysis lattice. This is
deliberate — the inert one-frame-per-capture attempt (2026-08-10) would have
attested `capture_stratified: true` while its own diagnostic read rho = 0.344.
Emit the measurement for the exact column a consumer will read: a rho for a
different column does not describe what is being consumed, and is refused.
  ws1_capture_bias_diagnostic{sfx}.parquet  one row per (level, unit): every arm,
                                          paired deltas, noise floor, covariates
  ws1_capture_bias_draws{sfx}.parquet     one row per (level, unit, mode, rep) —
                                          the raw per-draw values
  ws1_capture_excluded{sfx}.parquet       EVERY excluded cell with its available
                                          and qualifying stratum counts
  ws1_capture_bias_report{sfx}.json/.md   distributions, rank correlations of the
                                          delta with capture count / density,
                                          exclusions, identity gate
  ws1_capture_census_{level}{sfx}.parquet  (census subcommand) per-unit distinct
                                          strata under every candidate stratum

GPU: the projection stream is CUDA (the s19 family is GPU-only by project rule);
S19C_CPU=1 permits CPU for smoke tests ONLY. `selftest` needs no GPU and no
embeddings at all.

Run (the exact production commands; env prefix
``LANDSCAPE_VARIANT=7b_v2 REDUCTION_TAG=native4096``, conda env baukultur_vpr):

  # 0. known-answer battery (CPU, ~10 s) — run after touching any of this code
  python s19c_capture_stratified.py selftest \
      --out-json outputs_v2_7b/ws1_capture_stratified_selftest.json

  # 1. stratum census (CPU, ~35 s, no embeddings) — the calibration table
  python s19c_capture_stratified.py census --levels h3_r6,h3_r7

  # 2. THE FIELD, registered level, S=1000 strata x 1 row = n 1000 rung  (GPU)
  python s19c_capture_stratified.py field --levels h3_r6 \
      --stratum site --site-cell-m 50 --strata-match 1000 \
      --rows-per-stratum 1 --n-match 1000 --reps 2 --out-suffix _capstrat

  # 3. THE FIELD, exploratory r7 level, S=500 x 1 = n 500 rung   (GPU)
  #    NOTE only 7.3% of r7 cells qualify — the user's decision is to consume
  #    the r6 field; this run exists to REPORT that cost, not to be consumed.
  python s19c_capture_stratified.py field --levels h3_r7 --exploratory-levels \
      --stratum site --site-cell-m 50 --strata-match 500 \
      --rows-per-stratum 1 --n-match 500 --reps 2 --out-suffix _capstrat_r7

Both field runs hold their draws in RAM (logged before the stream, split into
extra passes above --ram-budget-gb). Set CUDA_VISIBLE_DEVICES=1 to keep the
projection off the display GPU.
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
import field_provenance as fprov  # noqa: E402  (the sidecar CONTRACT, shared
                                  #  with the consumer s21 — never hand-rolled)
import rigor  # noqa: E402
from s18_global_frame import frame_path  # noqa: E402
from s19_unit_geometry import load_prereg  # noqa: E402
# CERTIFIED SAMPLER — imported, never reimplemented (s26 battery marker
# LOCAL_SPECTRUM_BATTERY_CERTIFIED covers this function).
from s26_local_spectrum import (  # noqa: E402
    CAPTURE_CELL_M,
    capture_codes_from_frame,
    capture_stratified_draw,
)

logger = config.setup_logging("s19c_capture_stratified")

# arms. "stratified" = MATCHED STRATUM COUNT (the compensation of record);
# "waterfill" = the s26 tiered draw, kept ONLY as the measured-inert control.
MODES = ("uniform", "stratified")
WATERFILL_MODE = "waterfill"
ALL_MODES = ("uniform", "stratified", WATERFILL_MODE)
STRATUM_KINDS = ("site", "scene", "capture", "frame")
SITE_CELL_M_DEFAULT = 50.0        # see the census report for the calibration
STRATA_MATCH_DEFAULT = 1000       # S — the REGISTERED matched stratum count:
                                  # every block rests on exactly S distinct
                                  # strata (67.9% of h3_r6 cells qualify)
ROWS_PER_STRATUM_DEFAULT = 1      # c — rows taken from EACH chosen stratum;
                                  # n_match = S * c, exactly, in every cell
N_MATCH_DEFAULT = 1000            # rung of the registered rarefaction ladder;
                                  # the rung the webapp's field consumes
REPS_DEFAULT = 2                  # independent draws per (unit, mode) -> the
                                  # WITHIN-mode noise floor for the delta
TWONN_MAX = 1000                  # repo rule: TwoNN on <= 1000 points
CENSUS_SITE_GRID = (25.0, 50.0, 100.0, 200.0)


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serialisable: {type(o)}")


def _spearman(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 4:
        return float("nan")
    from scipy.stats import spearmanr
    return float(spearmanr(a[ok], b[ok]).statistic)


def _shannon_effective(counts):
    """exp(Shannon entropy) of a count vector = the EFFECTIVE number of strata
    the block actually rests on. 200 rows from one road and 1 from each of 40
    others is 41 strata but ~2 effective strata; that is the number the
    dimension estimate tracks."""
    c = np.asarray(counts, np.float64)
    c = c[c > 0]
    if c.size == 0:
        return float("nan")
    p = c / c.sum()
    return float(np.exp(-(p * np.log(p)).sum()))


def _pack2(a, b):
    """Two int64 lattices -> one int64 code (no string keys).

    D11 GUARD: a non-finite coordinate cast through ``np.floor(...).astype(
    int64)`` becomes INT64_MIN, whose span blows past int64 and silently folds
    DISTINCT 50 m cells onto one stratum code. This function therefore REFUSES
    sentinel values and REFUSES a product that would overflow; callers must
    mask non-finite rows BEFORE packing (see ``stratum_codes``)."""
    a = np.asarray(a, np.int64)
    b = np.asarray(b, np.int64)
    if a.size == 0:
        return a.copy()
    lim = np.iinfo(np.int64)
    if (a.min() == lim.min) or (b.min() == lim.min):
        raise ValueError(
            "_pack2: INT64_MIN sentinel in a lattice coordinate — this is the "
            "signature of np.floor(nan/inf).astype(int64); mask non-finite "
            "coordinates BEFORE packing")
    amin, bmin = int(a.min()), int(b.min())
    span = int(b.max()) - bmin + 1
    if (int(a.max()) - amin) * span + span - 1 > lim.max:
        raise ValueError(f"_pack2: lattice product overflows int64 "
                         f"(a-range {int(a.max())-amin}, b-span {span})")
    return (a - np.int64(amin)) * np.int64(span) + (b - np.int64(bmin))


def _finite_coord_mask(df):
    e = np.asarray(df["lv95_easting"], np.float64)
    n = np.asarray(df["lv95_northing"], np.float64)
    return np.isfinite(e) & np.isfinite(n)


def stratum_codes(df, kind, site_cell_m=SITE_CELL_M_DEFAULT,
                  capture_cell_m=CAPTURE_CELL_M):
    """Per-row stratum identity for a manifest-like frame -> (codes, name).

    Codes are dense int64 and only ever compared WITHIN a unit; a metric cell
    that straddles a unit boundary therefore contributes one partial stratum to
    each side (stated, not silently merged).

    Rows with a NON-FINITE coordinate carry NO stratum and are returned as -1
    (D11): they are masked BEFORE the lattice is packed, never floored into the
    INT64_MIN sentinel that would collide distinct cells into one code. Callers
    drop code -1 rows from every pool (``group_rows`` already does)."""
    n = len(df)
    if kind == "frame":
        return np.arange(n, dtype=np.int64), "frame"
    ok = _finite_coord_mask(df)
    if kind == "scene":
        # M4 convention, identical to scripts/one_off/build_scene_collapsed.py
        h = pd.util.hash_pandas_object(
            df[["lv95_easting", "lv95_northing"]].round(3), index=False
        ).to_numpy()
        codes = pd.factorize(h)[0].astype(np.int64)
        codes[~ok] = -1
        return codes, "scene_exact_lv95"
    if kind == "capture":
        # sanitise the coordinates the CERTIFIED s26 helper will floor (it is
        # imported, never modified), then void the offending rows afterwards.
        if not ok.all():
            df = df.copy()
            df.loc[~ok, ["lv95_easting", "lv95_northing"]] = 0.0
        codes, key = capture_codes_from_frame(df, cell_m=capture_cell_m)
        codes = np.asarray(codes, np.int64).copy()
        codes[~ok] = -1
        return codes, f"capture[{key}]"
    if kind == "site":
        e = np.asarray(df["lv95_easting"], np.float64)
        nn = np.asarray(df["lv95_northing"], np.float64)
        ex = np.floor(np.where(ok, e, 0.0) / float(site_cell_m)).astype(np.int64)
        ny = np.floor(np.where(ok, nn, 0.0) / float(site_cell_m)).astype(np.int64)
        codes = pd.factorize(_pack2(ex, ny))[0].astype(np.int64)
        codes[~ok] = -1
        return codes, f"site{site_cell_m:g}m"
    raise ValueError(f"unknown stratum kind {kind!r} (expected {STRATUM_KINDS})")


def qualifying_strata(codes, rows_per_stratum):
    """(n_qualifying, n_strata_total) for a row pool.

    A stratum QUALIFIES when it holds at least ``rows_per_stratum`` rows — only
    those can contribute the fixed per-stratum quota of a matched-stratum block.
    Rows with code -1 (no stratum) are ignored. This replaces the old
    water-filling capacity ``sum_s min(count_s, cap)``, which answered a
    different (and, as measured, inert) question: how many ROWS could be
    scraped together, rather than how many distinct STRATA are available."""
    codes = np.asarray(codes)
    codes = codes[codes >= 0]
    if codes.size == 0:
        return 0, 0
    _, cnt = np.unique(codes, return_counts=True)
    return int((cnt >= int(rows_per_stratum)).sum()), int(cnt.size)


def waterfill_capacity(codes, rows_per_stratum):
    """EXACT row capacity of the LEGACY water-filling draw: sum_s min(cnt, cap).
    Kept only for the `--with-waterfill-arm` control."""
    codes = np.asarray(codes)
    codes = codes[codes >= 0]
    if codes.size == 0:
        return 0, 0
    _, cnt = np.unique(codes, return_counts=True)
    return int(np.minimum(cnt, int(rows_per_stratum)).sum()), int(cnt.size)


def _sample_offsets(count, c, rng):
    """c distinct offsets in [0, count) without materialising a permutation of
    a possibly huge stratum (a single 50 m site can hold 10^4 frames)."""
    count = int(count)
    c = int(c)
    if c >= count:
        return np.arange(count, dtype=np.int64)
    if count <= 4096:
        return rng.choice(count, size=c, replace=False).astype(np.int64)
    picked = set()
    while len(picked) < c:                       # c is tiny; collisions ~ c/count
        picked.update(int(x) for x in rng.integers(0, count, size=c * 2))
    return np.fromiter(sorted(picked)[:c], np.int64, c)


def matched_stratum_draw(row_idx, codes, n_strata_match, rows_per_stratum, rng):
    """THE COMPENSATION. Draw EXACTLY ``n_strata_match`` distinct strata and
    EXACTLY ``rows_per_stratum`` rows from each -> a block of
    ``n_strata_match * rows_per_stratum`` rows whose stratum composition is
    IDENTICAL in every cell of the run.

    Contract, checked by the caller and by the selftest:
      * strata are chosen uniformly without replacement among the QUALIFYING
        strata (>= rows_per_stratum rows); rows within a stratum likewise;
      * a cell with fewer qualifying strata is REFUSED -> (None, n_qual, n_tot),
        counted and reported, NEVER padded from the strata it does have;
      * the returned block therefore has strata_used == n_strata_match and
        max_rows_one_stratum == rows_per_stratum, always.

    Why not the s26 water-filling draw: that one fixes only the per-stratum
    CEILING and lets the stratum COUNT float with coverage — measured inert on
    real data (rho 0.336 -> 0.344, uniform/stratified fields r = 0.993)."""
    row_idx = np.asarray(row_idx, np.int64)
    codes = np.asarray(codes, np.int64)
    if codes.shape[0] != row_idx.shape[0]:
        raise ValueError("matched_stratum_draw: codes/rows length mismatch")
    S, c = int(n_strata_match), int(rows_per_stratum)
    if S < 1 or c < 1:
        raise ValueError("n_strata_match and rows_per_stratum must be >= 1")
    valid = np.nonzero(codes >= 0)[0]
    if valid.size == 0:
        return None, 0, 0
    cv, rv = codes[valid], row_idx[valid]
    order = np.argsort(cv, kind="stable")
    cs, rs = cv[order], rv[order]
    starts = np.r_[0, np.nonzero(np.diff(cs))[0] + 1]
    counts = np.diff(np.r_[starts, cs.size])
    n_tot = int(starts.size)
    qual = np.nonzero(counts >= c)[0]
    n_qual = int(qual.size)
    if n_qual < S:
        return None, n_qual, n_tot
    pick = rng.choice(n_qual, size=S, replace=False)
    chosen = qual[pick]
    if c == 1:                                   # vectorised registered default
        off = (rng.random(S) * counts[chosen]).astype(np.int64)
        rows = rs[starts[chosen] + off]
    else:
        parts = [rs[starts[g] + _sample_offsets(counts[g], c, rng)]
                 for g in chosen]
        rows = np.concatenate(parts)
    if rows.size != S * c:
        raise RuntimeError(f"matched_stratum_draw: built {rows.size} rows, "
                           f"expected {S * c}")
    return np.sort(rows), n_qual, n_tot


def group_rows(codes):
    """int codes (-1 = missing) -> {code: sorted row-index array}. No groupby
    on a 16.6M-row frame; argsort + split."""
    codes = np.asarray(codes)
    valid = np.nonzero(codes >= 0)[0]
    if valid.size == 0:
        return {}
    c = codes[valid]
    order = np.argsort(c, kind="stable")
    cs = c[order]
    rows = valid[order]
    bounds = np.nonzero(np.diff(cs))[0] + 1
    out = {}
    for part, key in zip(np.split(rows, bounds), cs[np.r_[0, bounds]]):
        out[int(key)] = np.sort(part)
    return out


# ---------------------------------------------------------------------------
# estimator core (matched-n block -> the dimension panel)
# ---------------------------------------------------------------------------
def block_metrics(Z, c_G, twonn_seed=0, twonn_max=TWONN_MAX):
    """One matched-n block -> the dimension panel.

    Eigenvalues come from the SVD of the CENTRED block (never from an explicitly
    formed and re-decomposed covariance — at n ~ p that squares the condition
    number). ``rank90``/``pr_id``/``twonn`` reproduce s19's convention on the
    FULL frame; the ``resid_*`` twins repeat it with the s18 common mode G
    (first c_G frame directions) removed."""
    Z = np.ascontiguousarray(np.asarray(Z, dtype=np.float64))
    if Z.ndim != 2 or Z.shape[0] < 8 or Z.shape[1] < 8:
        raise ValueError(f"block_metrics: degenerate block {Z.shape}")
    n, p = Z.shape
    out = {}
    for prefix, M in (("", Z), ("resid_", Z[:, int(c_G):])):
        Mc = M - M.mean(0, keepdims=True)
        sv = np.linalg.svd(Mc, compute_uv=False)
        lam = np.maximum(sv ** 2 / max(n - 1, 1), 0.0)
        tot = float(lam.sum())
        if not np.isfinite(tot) or tot <= 0:
            raise ValueError("block_metrics: non-positive total variance")
        cum = np.cumsum(lam) / tot
        q = lam / tot
        nz = q[q > 0]
        out[f"{prefix}rank80"] = int(np.searchsorted(cum, 0.80) + 1)
        out[f"{prefix}rank90"] = int(np.searchsorted(cum, 0.90) + 1)
        out[f"{prefix}rank95"] = int(np.searchsorted(cum, 0.95) + 1)
        out[f"{prefix}pr_id"] = float(rigor.participation_ratio(lam))
        out[f"{prefix}erank"] = float(np.exp(-(nz * np.log(nz)).sum()))
    out["twonn"] = float(rigor.twonn_intrinsic_dimension(
        Z[:min(n, twonn_max)], seed=twonn_seed))
    out["curvature_gap"] = out["rank90"] - out["twonn"]
    out["n"] = int(n)
    out["p"] = int(p)
    return out


def draw_composition(strat_of_rows, src_of_rows=None):
    """Realised stratum (and source) composition of ONE drawn block."""
    _, cnt = np.unique(strat_of_rows, return_counts=True)
    d = {"strata_used": int(cnt.size),
         "strata_effective": _shannon_effective(cnt),
         "max_rows_one_stratum": int(cnt.max()),
         "mean_rows_per_stratum": float(cnt.mean())}
    if src_of_rows is not None and len(src_of_rows):
        _, sc = np.unique(src_of_rows, return_counts=True)
        d["top_source_share"] = float(sc.max() / sc.sum())
        d["source_effective"] = _shannon_effective(sc)
    return d


def _assert_matched_composition(long_df, strata_match, rows_per_stratum):
    """THE CONTRACT, verified on the realised blocks (not assumed): every
    stratified draw rests on exactly S strata with at most c rows each. If this
    ever fails the field is NOT matched-stratum and must not be written."""
    s = long_df[long_df["mode"] == "stratified"]
    if not len(s):
        return
    bad_s = s[s["strata_used"] != int(strata_match)]
    bad_c = s[s["max_rows_one_stratum"] > int(rows_per_stratum)]
    if len(bad_s) or len(bad_c):
        raise RuntimeError(
            f"MATCHED-STRATUM CONTRACT VIOLATED: {len(bad_s)} draws do not use "
            f"exactly {strata_match} strata (observed "
            f"{sorted(set(bad_s['strata_used']))[:5]}), {len(bad_c)} exceed "
            f"{rows_per_stratum} rows in one stratum — nothing written")


# ---------------------------------------------------------------------------
# draw planning (needs NO embeddings — pure index work)
# ---------------------------------------------------------------------------
def plan_unit_draws(row_idx, strat_codes, strata_match, rows_per_stratum, reps,
                    rng, modes=MODES):
    """Plan every arm for ONE unit.

    Returns a dict with a per-mode list of row arrays (len == reps, each exactly
    ``strata_match * rows_per_stratum`` rows) plus eligibility + availability
    records. A unit ineligible in an arm gets empty draws for that arm and an
    explicit, counted reason — never a padded or shortened block."""
    row_idx = np.asarray(row_idx, np.int64)
    codes = np.asarray(strat_codes, np.int64)
    n_match = int(strata_match) * int(rows_per_stratum)
    have = codes >= 0
    n_rows = int(have.sum())                      # rows carrying a stratum
    n_qual, n_strata = qualifying_strata(codes, rows_per_stratum)
    rec = {"n_frames": int(row_idx.size), "n_frames_with_stratum": n_rows,
           "n_strata": n_strata, "n_strata_qualifying": n_qual,
           "strata_match": int(strata_match),
           "eligible_uniform": bool(n_rows >= n_match),
           "eligible_stratified": bool(n_qual >= int(strata_match)),
           "draws": {m: [] for m in modes}}
    pool = row_idx[have]
    if rec["eligible_uniform"] and "uniform" in modes:
        for _ in range(reps):
            rec["draws"]["uniform"].append(
                np.sort(rng.choice(pool, size=n_match, replace=False)))
    if rec["eligible_stratified"] and "stratified" in modes:
        for _ in range(reps):
            sel, nq, nt = matched_stratum_draw(row_idx, codes,
                                               int(strata_match),
                                               int(rows_per_stratum), rng)
            if sel is None:
                # qualification said this is fillable, so a None here is an
                # internal inconsistency, never a quiet degradation.
                raise RuntimeError(
                    f"matched_stratum_draw refused a unit with {nq} qualifying "
                    f"strata >= S {strata_match} ({nt} strata, {n_rows} rows)")
            rec["draws"]["stratified"].append(np.asarray(sel, np.int64))
    if WATERFILL_MODE in modes:
        cap_rows, _ = waterfill_capacity(codes, rows_per_stratum)
        rec["waterfill_capacity"] = cap_rows
        rec["eligible_waterfill"] = bool(cap_rows >= n_match)
        if rec["eligible_waterfill"]:
            for _ in range(reps):
                sel, _nc = capture_stratified_draw(
                    row_idx[have], codes[have], n_match, rng,
                    rows_per_capture=int(rows_per_stratum))
                if sel is None:
                    raise RuntimeError(
                        f"capture_stratified_draw refused a unit with exact "
                        f"capacity {cap_rows} >= n_match {n_match}")
                rec["draws"][WATERFILL_MODE].append(np.asarray(sel, np.int64))
    return rec


def plan_draws(units, strata_of_row, strata_match, rows_per_stratum, reps, seed,
               modes=MODES):
    """units: {(level, unit_key): row_idx}. Deterministic per-unit rng streams,
    keyed by a STABLE hash of the unit key (not its position), so the draws of a
    given unit do not change when the unit SET changes (--unit-cap, an added
    level) or when the run is split into RAM batches."""
    import zlib
    plans = {}
    for key, rows in sorted(units.items(), key=lambda kv: str(kv[0])):
        tag = f"{key[0]}|{key[1]}".encode()
        rng = np.random.default_rng([int(seed), int(zlib.crc32(tag))])
        plans[key] = plan_unit_draws(rows, strata_of_row[rows], strata_match,
                                     rows_per_stratum, reps, rng, modes=modes)
    return plans


# ---------------------------------------------------------------------------
# measurement (plan + a way to fetch frame coordinates -> per-draw metrics)
# ---------------------------------------------------------------------------
def measure_plans(plans, fetch_Z, strata_of_row, c_G, src_of_row=None,
                  progress_every=200, modes=MODES):
    """plans -> LONG dataframe, one row per (level, unit, mode, rep).

    ``fetch_Z(rows)`` returns the (len(rows), p) frame coordinates for those
    global row indices. Every block is asserted to carry exactly the planned
    n_match rows and the same p (matched-n contract, checked not assumed)."""
    out = []
    p_seen = None
    t0 = time.time()
    for i, (key, rec) in enumerate(plans.items()):
        level, unit = key
        for mode in modes:
            for rep, rows in enumerate(rec["draws"].get(mode, [])):
                Z = fetch_Z(rows)
                if p_seen is None:
                    p_seen = int(Z.shape[1])
                elif int(Z.shape[1]) != p_seen:
                    raise ValueError(
                        f"matched-p violated: {Z.shape[1]} vs {p_seen}")
                met = block_metrics(Z, c_G, twonn_seed=rep)
                comp = draw_composition(
                    strata_of_row[rows],
                    None if src_of_row is None else src_of_row[rows])
                out.append({"level": level, "unit": str(unit), "mode": mode,
                            "rep": int(rep), **met, **comp,
                            "n_frames": rec["n_frames"],
                            "n_strata": rec["n_strata"],
                            "n_strata_qualifying": rec["n_strata_qualifying"]})
        if progress_every and (i + 1) % progress_every == 0:
            logger.info(f"    measured {i+1}/{len(plans)} units "
                        f"({time.time()-t0:.0f}s)")
    return pd.DataFrame(out)


METRIC_COLS = ("rank80", "rank90", "rank95", "pr_id", "erank", "twonn",
               "curvature_gap", "resid_rank90", "resid_pr_id", "resid_erank")
COMP_COLS = ("strata_used", "strata_effective", "max_rows_one_stratum",
             "mean_rows_per_stratum", "top_source_share", "source_effective")


def aggregate_modes(long_df, modes=MODES):
    """LONG (per draw) -> WIDE (per unit): per-mode mean + sd across reps."""
    have = [c for c in METRIC_COLS + COMP_COLS if c in long_df.columns]
    g = long_df.groupby(["level", "unit", "mode"], observed=True)
    mean = g[list(have)].mean()
    sd = g[list(have)].std(ddof=1)
    n_frames = g[["n_frames", "n_strata", "n_strata_qualifying"]].first()
    wide = None
    for mode in modes:
        if mode not in mean.index.get_level_values("mode"):
            continue
        m = mean.xs(mode, level="mode").add_suffix(f"_{mode}")
        s = sd.xs(mode, level="mode").add_suffix(f"_{mode}_sd")
        part = m.join(s)
        wide = part if wide is None else wide.join(part, how="outer")
    base = n_frames.reset_index().drop(columns=["mode"]).drop_duplicates(
        subset=["level", "unit"]).set_index(["level", "unit"])
    return base.join(wide, how="right").reset_index()


def bias_diagnostic(wide, n_match, modes=MODES):
    """Paired uniform-vs-stratified table + the summary statistics.

    Only units eligible in EVERY requested arm carry a delta (matched
    comparison set), so the arms are never compared over different unit sets."""
    d = wide.copy()
    present = [m for m in modes if f"rank90_{m}" in d.columns]
    both = d[[f"rank90_{m}" for m in present]].notna().all(axis=1)
    d["eligible_both"] = both
    for col in ("rank90", "pr_id", "erank", "twonn", "resid_rank90"):
        a, b = f"{col}_uniform", f"{col}_stratified"
        if a in d.columns and b in d.columns:
            d[f"delta_{col}"] = d[b] - d[a]
    if WATERFILL_MODE in present and "rank90_uniform" in d.columns:
        d["delta_rank90_waterfill"] = (d[f"rank90_{WATERFILL_MODE}"]
                                       - d["rank90_uniform"])
    # noise floor: the within-mode sd of the SAME quantity, pooled over arms
    sds = [c for c in (f"rank90_{m}_sd" for m in present) if c in d.columns]
    if sds and "delta_rank90" in d.columns:
        d["rank90_noise_sd"] = d[sds].mean(axis=1)
        if not np.isfinite(d["rank90_noise_sd"].to_numpy(np.float64)).any():
            logger.warning("within-mode noise floor is undefined (reps < 2) — "
                           "the delta cannot be scored against draw noise")
        d["delta_rank90_over_noise"] = d["delta_rank90"] / d["rank90_noise_sd"]
    d["frames_per_stratum"] = d["n_frames"] / d["n_strata"].clip(lower=1)
    sub = d[d.eligible_both]
    summary = {"n_match": int(n_match),
               "n_units_total": int(len(d)),
               "n_units_eligible_both": int(len(sub))}
    for level, s in [("ALL", sub)] + [(lv, sub[sub.level == lv])
                                      for lv in sorted(sub.level.unique())]:
        if not len(s):
            continue
        row = {"n_units": int(len(s))}
        for col in ("rank90", "pr_id", "erank", "twonn"):
            k = f"delta_{col}"
            if k not in s.columns:
                continue
            v = s[k].to_numpy(np.float64)
            row[f"{col}_delta_median"] = float(np.nanmedian(v))
            row[f"{col}_delta_iqr"] = float(np.nanpercentile(v, 75)
                                            - np.nanpercentile(v, 25))
            row[f"{col}_delta_p05_p95"] = [float(np.nanpercentile(v, 5)),
                                           float(np.nanpercentile(v, 95))]
            row[f"{col}_frac_positive"] = float(np.nanmean(v > 0))
            row[f"{col}_median_abs"] = float(np.nanmedian(np.abs(v)))
        if "delta_rank90_over_noise" in s.columns:
            row["delta_rank90_median_over_noise"] = float(
                np.nanmedian(np.abs(s["delta_rank90_over_noise"])))
            row["rank90_noise_sd_median"] = float(
                np.nanmedian(s["rank90_noise_sd"]))
        # THE measurement D3 asks for: does the delta track capture structure?
        for cov in ("n_frames", "n_strata", "n_strata_qualifying",
                    "frames_per_stratum", "strata_effective_uniform",
                    "max_rows_one_stratum_uniform", "top_source_share_uniform"):
            if cov in s.columns and "delta_rank90" in s.columns:
                row[f"rho_delta_rank90_vs_{cov}"] = _spearman(
                    s["delta_rank90"], s[cov])
        # THE GATED NUMBERS: every arm's own capture-confound correlation, on
        # the SAME cells. A consumer gates on these, not on a provenance flag.
        confound = {}
        for m in present:
            if f"rank90_{m}" not in s.columns:
                continue
            confound[m] = {
                cov: _spearman(s[f"rank90_{m}"], s[cov])
                for cov in ("n_strata", "n_strata_qualifying", "n_frames",
                            "frames_per_stratum")
                if cov in s.columns}
            for cov, val in confound[m].items():
                row[f"rho_rank90_{m}_vs_{cov}"] = val
        row["capture_confound"] = confound
        for m in present:
            if m == "uniform" or f"rank90_{m}" not in s.columns:
                continue
            row[f"rho_rank90_uniform_vs_{m}"] = _spearman(
                s["rank90_uniform"], s[f"rank90_{m}"])
        summary[level] = row
    return d, summary


# ---------------------------------------------------------------------------
# manifest / units loading
# ---------------------------------------------------------------------------
def _torch_device():
    import torch
    if os.environ.get("S19C_CPU") == "1":
        logger.warning("S19C_CPU=1 — CPU projection path (smoke tests ONLY; "
                       "production is GPU-only by project rule)")
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise RuntimeError("s19c requires CUDA (the s19 family is GPU-only by "
                           "project rule); set S19C_CPU=1 only for smoke tests")
    return torch.device("cuda")


def load_manifest_cols(kind, need_source=True):
    cols = ["lv95_easting", "lv95_northing"]
    if kind == "capture":
        cols += [c for c in ("sequence_id", "mapillary_sequence_id", "sequence",
                             "capture_id", "pano_id")]
    if need_source:
        cols.append("source")
    path = os.path.join(config.OUTPUT_DIR, "manifest.parquet")
    import pyarrow.parquet as pq
    have = set(pq.ParquetFile(path).schema_arrow.names)
    cols = [c for c in dict.fromkeys(cols) if c in have]
    df = pd.read_parquet(path, columns=cols)
    logger.info(f"  manifest columns {cols} -> {len(df):,} rows")
    return df


def assert_positional_contract():
    path = os.path.join(config.OUTPUT_DIR, "manifest.parquet")
    gi = pd.read_parquet(path, columns=["global_index"])["global_index"].to_numpy()
    if not (gi == np.arange(len(gi))).all():
        raise RuntimeError("manifest global_index is not positional — every "
                           "row-index contract in this step depends on it")
    return len(gi)


def build_units(levels, floors, exploratory_ok, prereg_levels, unit_cap=0, seed=42):
    upath = os.path.join(config.OUTPUT_DIR, "ws1_units.parquet")
    import pyarrow.parquet as pq
    cols = set(pq.ParquetFile(upath).schema_arrow.names)
    missing = [lv for lv in levels if lv not in cols]
    if missing:
        raise RuntimeError(f"levels {missing} absent from {upath} ({sorted(cols)})")
    units = pd.read_parquet(upath, columns=list(levels))
    out, meta = {}, {}
    rng = np.random.default_rng(seed)
    for lv in levels:
        if lv not in prereg_levels and not exploratory_ok:
            raise RuntimeError(
                f"level {lv!r} is NOT in the pre-registered level list "
                f"{prereg_levels}; pass --exploratory-levels to run it (the "
                f"report will then refuse the verdict for that level)")
        codes, cats = pd.factorize(units[lv], use_na_sentinel=True)
        groups = group_rows(codes)
        floor = int(floors.get(lv, 0))
        keep = {cats[c]: r for c, r in groups.items() if r.size >= floor}
        if unit_cap and len(keep) > unit_cap:
            ks = list(keep)
            pick = rng.choice(len(ks), size=unit_cap, replace=False)
            keep = {ks[i]: keep[ks[i]] for i in sorted(pick)}
            logger.warning(f"  level {lv}: --unit-cap {unit_cap} -> unit SAMPLE "
                           f"(not the full level); report records it")
        meta[lv] = {"n_units_total": len(groups), "n_units_kept": len(keep),
                    "floor": floor, "registered": lv in prereg_levels}
        for u, rows in keep.items():
            out[(lv, u)] = rows
        logger.info(f"  level {lv}: {len(keep)}/{len(groups)} units >= {floor} frames")
    return out, meta


# ---------------------------------------------------------------------------
# subcommand: census (no embeddings, CPU)
# ---------------------------------------------------------------------------
def cmd_census(args):
    pre = load_prereg()
    levels = [x.strip() for x in args.levels.split(",") if x.strip()]
    floors = {lv: (args.floor_r7 if lv == "h3_r7" else args.floor) for lv in levels}
    t0 = time.time()
    n_rows = assert_positional_contract()
    units, meta = build_units(levels, floors, True, list(pre["levels"]),
                              unit_cap=args.unit_cap, seed=int(pre.get("seed", 42)))
    if not units:
        raise RuntimeError("census: no units passed the floor")
    rows_needed = np.unique(np.concatenate(list(units.values())))
    logger.info(f"  census over {len(units)} units / {len(rows_needed):,} rows "
                f"of {n_rows:,}")
    man = load_manifest_cols("capture")
    man = man.iloc[rows_needed].reset_index(drop=True)
    pos = np.full(n_rows, -1, np.int64)
    pos[rows_needed] = np.arange(len(rows_needed))

    kinds = {"frame": ("frame", None), "scene": ("scene", None),
             "capture": ("capture", None)}
    for m in CENSUS_SITE_GRID:
        kinds[f"site{m:g}m"] = ("site", m)
    codes = {}
    for name, (kind, m) in kinds.items():
        c, label = stratum_codes(man, kind, site_cell_m=(m or SITE_CELL_M_DEFAULT))
        codes[name] = c
        logger.info(f"    strata {name} ({label}): "
                    f"{np.unique(c).size:,} distinct over the census rows")

    recs = []
    for (lv, u), rows in units.items():
        loc = pos[rows]
        rec = {"level": lv, "unit": str(u), "n_frames": int(rows.size)}
        for name, c in codes.items():
            cc = c[loc]
            _, cnt = np.unique(cc, return_counts=True)
            rec[f"n_{name}"] = int(cnt.size)
            rec[f"eff_{name}"] = _shannon_effective(cnt)
            rec[f"maxshare_{name}"] = float(cnt.max() / cnt.sum())
            for cap in args.cap_grid:
                # EXACT stratified capacity, not the optimistic cap * n_strata
                rec[f"cap{cap}_{name}"] = int(np.minimum(cnt, cap).sum())
        recs.append(rec)
    cen = pd.DataFrame(recs)

    report = {"variant": config.VARIANT, "levels": meta,
              "n_match_grid": list(args.n_match_grid),
              "rows_per_stratum_grid": list(args.cap_grid), "eligibility": {}}
    for lv, s in cen.groupby("level"):
        e = {}
        for name in kinds:
            col = f"n_{name}"
            e[name] = {
                "median_strata": float(s[col].median()),
                "median_frames_per_stratum": float(
                    (s.n_frames / s[col].clip(lower=1)).median()),
                "median_effective_strata_uniform": float(s[f"eff_{name}"].median()),
                "median_top_stratum_share": float(s[f"maxshare_{name}"].median()),
            }
            for nm in args.n_match_grid:
                for cap in args.cap_grid:
                    frac = float(np.mean(s[f"cap{cap}_{name}"] >= nm))
                    e[name][f"eligible_frac_n{nm}_cap{cap}"] = frac
        report["eligibility"][lv] = e
        out = os.path.join(config.OUTPUT_DIR,
                           f"ws1_capture_census_{lv}{args.out_suffix}.parquet")
        s.to_parquet(out, index=False)
        logger.info(f"  wrote {out} ({len(s)} units)")
    report["elapsed_s"] = round(time.time() - t0, 1)
    rp = os.path.join(config.OUTPUT_DIR,
                      f"ws1_capture_census_report{args.out_suffix}.json")
    with open(rp, "w") as f:
        json.dump(report, f, indent=1, default=_json_default)
    logger.info(f"  wrote {rp} ({report['elapsed_s']}s)")
    return report


# ---------------------------------------------------------------------------
# subcommand: field (GPU projection stream)
# ---------------------------------------------------------------------------
def _guard_suffix(sfx):
    if not sfx:
        raise RuntimeError("--out-suffix must be NON-EMPTY: this step must "
                           "never write over the registered "
                           "ws1_unit_geometry*.parquet")
    for reserved in ("_r7",):
        if sfx == reserved:
            raise RuntimeError(f"--out-suffix {sfx!r} collides with the "
                               f"registered artifact ws1_unit_geometry{sfx}.parquet")
    return sfx


def _identity_gate(wide, level_files, corr_min, n_match, allow_unmeasurable=False):
    """This step's UNIFORM arm vs the registered field on shared units.

    D12: a gate that cannot be MEASURED is not a passed gate. Any condition that
    prevents the measurement (registered artifact absent, column absent, fewer
    than 8 shared units) RAISES and nothing is written. `allow_unmeasurable`
    (CLI `--allow-ungated-identity`) is the only way through; it stamps the
    report with the reason and forces `verdict_allowed` False."""
    gate = {"corr_min": corr_min, "levels": {},
            "allow_unmeasurable": bool(allow_unmeasurable),
            "unmeasurable_levels": []}

    def _unmeasurable(lv, status, **extra):
        gate["levels"][lv] = {"status": status, **extra}
        gate["unmeasurable_levels"].append(lv)
        if not allow_unmeasurable:
            raise RuntimeError(
                f"IDENTITY GATE CANNOT BE MEASURED at {lv}: {status}. The "
                f"uniform arm is the only evidence that this step reproduces "
                f"the registered estimator, so an unmeasurable gate is a "
                f"REFUSAL, not a pass — nothing written. Re-run with "
                f"--allow-ungated-identity to record the degradation instead "
                f"(the report then refuses the verdict).")
        logger.warning(f"  identity gate {lv}: {status} — "
                       f"--allow-ungated-identity given, degradation RECORDED "
                       f"and the verdict is refused")

    col = f"rank90_n{n_match}"
    for lv, path in level_files.items():
        if not os.path.exists(path):
            _unmeasurable(lv, "registered artifact ABSENT", path=path)
            continue
        reg = pd.read_parquet(path)
        reg = reg[reg.level == lv][["unit", col]].rename(
            columns={col: "reg_rank90"}) if col in reg.columns else None
        if reg is None:
            _unmeasurable(lv, f"registered artifact has no column {col}",
                          path=path)
            continue
        mine = wide[wide.level == lv][["unit", "rank90_uniform"]]
        j = mine.merge(reg, on="unit", how="inner").dropna()
        if len(j) < 8:
            _unmeasurable(lv, "fewer than 8 shared units", path=path,
                          n_shared=int(len(j)))
            continue
        c = float(np.corrcoef(j.rank90_uniform, j.reg_rank90)[0, 1])
        r = _spearman(j.rank90_uniform, j.reg_rank90)
        gate["levels"][lv] = {"status": "measured", "n_shared": int(len(j)),
                              "pearson": c, "spearman": r,
                              "mean_abs_diff": float(
                                  (j.rank90_uniform - j.reg_rank90).abs().mean())}
        logger.info(f"  identity gate {lv}: n={len(j)} corr={c:.3f} "
                    f"rho={r:.3f} |d|mean="
                    f"{(j.rank90_uniform - j.reg_rank90).abs().mean():.2f}")
        if c < corr_min:
            raise RuntimeError(
                f"IDENTITY GATE FAILED at {lv}: this step's uniform arm "
                f"correlates {c:.3f} < {corr_min} with the registered "
                f"{col} — the uniform-vs-stratified delta would be an "
                f"implementation artefact; nothing written")
    return gate


def cmd_field(args):
    if args.smoke_rows:
        # SMOKE PATH: the corpus is truncated to the first N rows so the whole
        # step can be exercised without a full memmap stream. It can never
        # collide with a production artifact (the suffix is forced), the
        # identity gate is skipped (units are truncated, so they legitimately
        # do NOT reproduce the registered values) and the verdict is refused.
        args.out_suffix = f"{args.out_suffix}_smoke{args.smoke_rows}"
        logger.warning(f"--smoke-rows {args.smoke_rows}: TRUNCATED corpus, "
                       f"artifacts suffixed {args.out_suffix}, identity gate "
                       f"SKIPPED, verdict REFUSED — smoke test only")
    sfx = _guard_suffix(args.out_suffix)
    pre = load_prereg()
    tag = config.active_reduction_tag()
    ladder = [int(x) for x in pre["rarefaction_ladder"]]
    if int(args.n_match) not in ladder:
        raise ValueError(f"--n-match {args.n_match} is not a pre-registered "
                         f"rarefaction rung {ladder} — matched-n comparability "
                         f"requires a rung")
    # MATCHED STRATUM COUNT: n is a CONSEQUENCE of (S, c), never an independent
    # knob. A command that states an n which S*c cannot produce is refused —
    # that mismatch is exactly how the inert water-filling design slipped in.
    if int(args.strata_match) * int(args.rows_per_stratum) != int(args.n_match):
        raise ValueError(
            f"--strata-match {args.strata_match} x --rows-per-stratum "
            f"{args.rows_per_stratum} = "
            f"{int(args.strata_match) * int(args.rows_per_stratum)} != "
            f"--n-match {args.n_match}. Every block is exactly S strata x c "
            f"rows; state S and c so the block composition is explicit.")
    modes = ALL_MODES if args.with_waterfill_arm else MODES
    out_field = os.path.join(config.OUTPUT_DIR, f"ws1_unit_geometry{sfx}.parquet")
    out_diag = os.path.join(config.OUTPUT_DIR,
                            f"ws1_capture_bias_diagnostic{sfx}.parquet")
    out_draws = os.path.join(config.OUTPUT_DIR,
                             f"ws1_capture_bias_draws{sfx}.parquet")
    out_rep = os.path.join(config.OUTPUT_DIR,
                           f"ws1_capture_bias_report{sfx}.json")
    out_excl = os.path.join(config.OUTPUT_DIR,
                            f"ws1_capture_excluded{sfx}.parquet")
    out_prov = out_field + ".provenance.json"   # the sidecar s21 reads
    out_md = out_rep[:-5] + ".md"
    for p in (out_field, out_diag):
        if os.path.abspath(p) in (
                os.path.abspath(os.path.join(config.OUTPUT_DIR,
                                             "ws1_unit_geometry.parquet")),
                os.path.abspath(os.path.join(config.OUTPUT_DIR,
                                             "ws1_unit_geometry_r7.parquet"))):
            raise RuntimeError(f"refusing to write the REGISTERED artifact {p}")
    if all(os.path.exists(p) for p in (out_field, out_diag, out_rep)) and not args.force:
        logger.info("[CHECKPOINT] s19c outputs present — skip (--force to redo)")
        return

    t0 = time.time()
    levels = [x.strip() for x in args.levels.split(",") if x.strip()]
    floors = {lv: (args.floor_r7 if lv == "h3_r7" else args.floor) for lv in levels}
    n_rows_total = assert_positional_contract()
    units, meta = build_units(levels, floors, args.exploratory_levels,
                              list(pre["levels"]), unit_cap=args.unit_cap,
                              seed=int(pre.get("seed", config.RANDOM_STATE)))
    if not units:
        raise RuntimeError("no units passed the floor")

    if args.smoke_rows:
        lim = int(args.smoke_rows)
        units = {k: v[v < lim] for k, v in units.items()}
        units = {k: v for k, v in units.items() if v.size >= args.n_match}
        n_rows_total = min(n_rows_total, lim)
        logger.warning(f"  smoke: {len(units)} units survive inside the first "
                       f"{lim:,} rows")
        if not units:
            raise RuntimeError("smoke: no unit has enough rows in the truncated "
                               "corpus — raise --smoke-rows or lower --floor")

    man = load_manifest_cols(args.stratum)
    if len(man) < n_rows_total:
        raise RuntimeError("manifest length changed under us")
    man = man.iloc[:n_rows_total]
    # D11: stratum_codes itself masks non-finite coordinates BEFORE the lattice
    # is packed (a NaN floored to INT64_MIN used to overflow the span and fold
    # distinct 50 m cells onto one stratum). Here we only COUNT them.
    n_bad = int((~_finite_coord_mask(man)).sum())
    strata, strat_name = stratum_codes(man, args.stratum,
                                       site_cell_m=args.site_cell_m)
    if n_bad:
        logger.warning(f"  {n_bad:,} rows have non-finite coordinates — they "
                       f"carry NO stratum (code -1) and are DROPPED from every "
                       f"unit pool")
        units = {k: v[strata[v] >= 0] for k, v in units.items()}
        units = {k: v for k, v in units.items() if v.size}
    src_codes = (pd.factorize(man["source"])[0].astype(np.int32)
                 if "source" in man.columns else None)
    del man

    logger.info(f"s19c | tag={tag} stratum={strat_name} S={args.strata_match} x "
                f"c={args.rows_per_stratum} = n_match {args.n_match} "
                f"reps={args.reps} levels={levels} modes={modes}")
    plans = plan_draws(units, strata, args.strata_match, args.rows_per_stratum,
                       args.reps, int(pre.get("seed", config.RANDOM_STATE)),
                       modes=modes)
    n_el_u = sum(1 for r in plans.values() if r["eligible_uniform"])
    n_el_s = sum(1 for r in plans.values() if r["eligible_stratified"])
    n_both = sum(1 for r in plans.values()
                 if r["eligible_uniform"] and r["eligible_stratified"])
    qual_frac_by_level = {}
    for lv in levels:
        ks = [k for k in plans if k[0] == lv]
        if ks:
            qual_frac_by_level[lv] = {
                "n_units_planned": len(ks),
                "n_qualifying": int(sum(plans[k]["eligible_stratified"]
                                        for k in ks)),
                "qualifying_fraction": float(
                    np.mean([plans[k]["eligible_stratified"] for k in ks])),
                "median_strata_available": float(np.median(
                    [plans[k]["n_strata"] for k in ks])),
                "median_strata_qualifying": float(np.median(
                    [plans[k]["n_strata_qualifying"] for k in ks])),
            }
            q = qual_frac_by_level[lv]
            logger.info(f"  QUALIFYING {lv}: {q['n_qualifying']}/"
                        f"{q['n_units_planned']} cells "
                        f"({100*q['qualifying_fraction']:.1f}%) reach S="
                        f"{args.strata_match} strata of >= "
                        f"{args.rows_per_stratum} rows "
                        f"(median available {q['median_strata_available']:.0f})")
    logger.info(f"  eligibility: uniform {n_el_u}/{len(plans)} | stratified "
                f"{n_el_s}/{len(plans)} | BOTH {n_both}")
    if n_both == 0:
        raise RuntimeError("no unit is eligible in both arms — lower "
                           "--strata-match (and --n-match) to another "
                           "registered rung, or coarsen --site-cell-m")

    # EXCLUSIONS ARE REPORTED, NEVER HIDDEN: every refused cell with its
    # covariates, written as its own artifact before any measurement runs.
    excl_df = pd.DataFrame(
        [{"level": k[0], "unit": str(k[1]), "n_frames": v["n_frames"],
          "n_frames_with_stratum": v["n_frames_with_stratum"],
          "n_strata": v["n_strata"],
          "n_strata_qualifying": v["n_strata_qualifying"],
          "strata_match_required": int(args.strata_match),
          "shortfall": int(args.strata_match) - int(v["n_strata_qualifying"]),
          "eligible_uniform": bool(v["eligible_uniform"])}
         for k, v in plans.items() if not v["eligible_stratified"]])

    # measurement subsample (DIAGNOSTIC ONLY — qualification above is measured
    # on every planned unit, so the reported qualifying fraction stays honest)
    n_planned = len(plans)
    if args.measure_cap and len(plans) > args.measure_cap:
        rng_m = np.random.default_rng(int(pre.get("seed", config.RANDOM_STATE)))
        ks = sorted(plans, key=str)
        pick = rng_m.choice(len(ks), size=int(args.measure_cap), replace=False)
        plans = {ks[i]: plans[ks[i]] for i in sorted(pick)}
        logger.warning(f"  --measure-cap {args.measure_cap}: measuring a "
                       f"SAMPLE of {len(plans)} units (verdict refused)")

    fz = np.load(frame_path(tag))
    mean = fz["mean"].astype(np.float32)
    comps = fz["components"].astype(np.float32)
    r = int(fz["r"])
    c_G = int(pre.get("c_G", int(fz["c_G"])))

    # ---- unit batching under a RAM budget (loud, never silent) -------------
    keys = list(plans)
    rows_per_unit = {k: (np.unique(np.concatenate(
        [x for m in modes for x in plans[k]["draws"].get(m, [])]))
        if any(plans[k]["draws"].get(m) for m in modes)
        else np.empty(0, np.int64))
        for k in keys}
    bytes_per_row = 4 * r
    budget = int(args.ram_budget_gb * (1 << 30))
    batches, cur, cur_rows = [], [], 0
    for k in keys:
        need = rows_per_unit[k].size * bytes_per_row
        if cur and cur_rows + need > budget:
            batches.append(cur)
            cur, cur_rows = [], 0
        cur.append(k)
        cur_rows += need
    if cur:
        batches.append(cur)
    total_gb = sum(rows_per_unit[k].size for k in keys) * bytes_per_row / (1 << 30)
    logger.info(f"  draws hold {total_gb:.1f} GB of frame coordinates at r={r}; "
                f"RAM budget {args.ram_budget_gb} GB -> {len(batches)} pass(es) "
                f"over the {n_rows_total:,}-row memmap")

    import torch
    dev = _torch_device()
    if dev.type == "cpu" and args.torch_threads:
        torch.set_num_threads(int(args.torch_threads))
    comps_t = torch.from_numpy(comps).to(dev)
    mean_t = torch.from_numpy(mean).to(dev)
    emb = config.load_reduced(tag)
    n_needed_total = int(sum(rows_per_unit[k].size for k in keys))
    gather = args.gather
    if gather == "auto":
        # a scattered draw set far smaller than the corpus is cheaper to fetch
        # by RANDOM ACCESS than by streaming every chunk it touches
        gather = "index" if n_needed_total < 0.02 * n_rows_total else "stream"
    logger.info(f"  gather mode = {gather} ({n_needed_total:,} rows needed of "
                f"{n_rows_total:,})")
    long_parts = []
    for bi, batch in enumerate(batches):
        need = np.unique(np.concatenate([rows_per_unit[k] for k in batch]))
        Zs = np.empty((need.size, r), np.float32)
        pos = np.full(n_rows_total, -1, np.int32)      # < 2^31 gathered rows
        pos[need] = np.arange(need.size)
        logger.info(f"  pass {bi+1}/{len(batches)}: gathering {need.size:,} rows")
        if gather == "index":
            step = 8192
            for s in range(0, need.size, step):
                idx = need[s:s + step]
                X = torch.from_numpy(np.asarray(emb[idx], dtype=np.float32)).to(dev)
                Zs[s:s + idx.size] = ((X - mean_t) @ comps_t.T).cpu().numpy()
                del X
                if (s // step) % 20 == 0:
                    logger.info(f"    index-gather {min(s+step, need.size):,}/"
                                f"{need.size:,} ({time.time()-t0:.0f}s)")
        else:
            for s in range(0, n_rows_total, args.chunk):
                e = min(s + args.chunk, n_rows_total)
                in_chunk = need[(need >= s) & (need < e)]
                if not in_chunk.size:
                    continue
                X = torch.from_numpy(np.asarray(emb[s:e], dtype=np.float32)).to(dev)
                Z = ((X - mean_t) @ comps_t.T).cpu().numpy()
                del X
                Zs[pos[in_chunk]] = Z[in_chunk - s]
                if (s // args.chunk) % 20 == 0:
                    logger.info(f"    stream {e:,}/{n_rows_total:,} "
                                f"({time.time()-t0:.0f}s)")

        def fetch(rows, _Zs=Zs, _pos=pos):
            loc = _pos[rows]
            if (loc < 0).any():
                raise RuntimeError("fetch_Z: row outside the gathered set")
            return _Zs[loc]

        sub_plans = {k: plans[k] for k in batch}
        long_parts.append(measure_plans(sub_plans, fetch, strata, c_G,
                                        src_of_row=src_codes, modes=modes))
        del Zs, pos
    long_df = pd.concat(long_parts, ignore_index=True)

    # ---- assemble ----------------------------------------------------------
    wide = aggregate_modes(long_df, modes=modes)
    diag, summary = bias_diagnostic(wide, args.n_match, modes=modes)
    _assert_matched_composition(long_df, args.strata_match,
                                args.rows_per_stratum)
    if args.smoke_rows:
        gate = {"status": "SKIPPED — smoke run on a truncated corpus",
                "unmeasurable_levels": list(levels), "allow_unmeasurable": True}
    else:
        gate = _identity_gate(
            wide, {lv: os.path.join(
                config.OUTPUT_DIR,
                "ws1_unit_geometry_r7.parquet" if lv == "h3_r7"
                else "ws1_unit_geometry.parquet") for lv in levels},
            args.gate_corr_min, args.n_match,
            allow_unmeasurable=args.allow_ungated_identity)

    N = int(args.n_match)
    field = diag[diag["rank90_stratified"].notna()].copy()
    # registered column names (rank90_n{N}, twonn_n{N}, ...) so the existing
    # consumers read this file unchanged; values are the MEAN over --reps
    # independent stratified draws (float, not the single-draw int of s19),
    # with the per-unit draw sd beside them.
    ren = {}
    for c in METRIC_COLS:
        if f"{c}_stratified" in field.columns:
            ren[f"{c}_stratified"] = f"{c}_n{N}"
            if f"{c}_stratified_sd" in field.columns:
                ren[f"{c}_stratified_sd"] = f"{c}_n{N}_sd"
    keep = ["level", "unit", "n_frames", "n_strata", "n_strata_qualifying"] + \
        list(ren) + [
        c for c in ("strata_used_stratified", "strata_effective_stratified",
                    "max_rows_one_stratum_stratified",
                    "mean_rows_per_stratum_stratified",
                    "top_source_share_stratified") if c in field.columns]
    field = field[keep].rename(columns=ren)
    field["n"] = field["n_frames"]
    field["n_match"] = N
    field["sampling_mode"] = "matched_stratum_count"
    field["capture_stratified"] = True
    field["strata_match"] = int(args.strata_match)
    field["n_distinct_captures"] = int(args.strata_match)   # constant, by design
    field["rows_per_capture"] = int(args.rows_per_stratum)
    field["stratum_kind"] = args.stratum
    field["stratum_name"] = strat_name
    field["rows_per_stratum"] = int(args.rows_per_stratum)
    field["site_cell_m"] = (float(args.site_cell_m) if args.stratum == "site"
                            else np.nan)
    field["registered_level"] = field.level.isin(pre["levels"])

    field.to_parquet(out_field + ".tmp", index=False)
    os.replace(out_field + ".tmp", out_field)
    diag.to_parquet(out_diag + ".tmp", index=False)
    os.replace(out_diag + ".tmp", out_diag)
    long_df.to_parquet(out_draws + ".tmp", index=False)
    os.replace(out_draws + ".tmp", out_draws)
    excl_df.to_parquet(out_excl + ".tmp", index=False)
    os.replace(out_excl + ".tmp", out_excl)

    verdict_allowed = bool(all(meta[lv]["registered"] for lv in meta)
                           and not args.unit_cap and not args.measure_cap
                           and not args.smoke_rows
                           and not gate.get("unmeasurable_levels"))
    report = {
        "variant": config.VARIANT, "tag": tag, "r": r, "c_G": c_G,
        "levels": meta, "stratum_kind": args.stratum, "stratum_name": strat_name,
        "compensation": "matched_stratum_count",
        "strata_match": int(args.strata_match),
        "rows_per_stratum": int(args.rows_per_stratum),
        "site_cell_m": float(args.site_cell_m),
        "n_match": N, "reps": int(args.reps), "modes": list(modes),
        "n_units_planned": n_planned,
        "n_units_measured": len(plans),
        "n_eligible_uniform": n_el_u, "n_eligible_stratified": n_el_s,
        "n_eligible_both": n_both,
        # THE COST OF THE FIX, stated as numbers and never hidden
        "qualifying_by_level": qual_frac_by_level,
        "n_lost_to_the_fix_uniform_only": int(n_el_u - n_both),
        "n_rows_dropped_non_finite_coords": n_bad,
        "n_excluded_by_stratum_floor": int(len(excl_df)),
        "excluded_by_stratum_floor": (
            excl_df.head(2000).to_dict("records") if len(excl_df) else []),
        "excluded_median_n_strata": (float(excl_df["n_strata"].median())
                                     if len(excl_df) else None),
        "identity_gate": gate,
        "bias_summary": summary,
        "smoke_rows": int(args.smoke_rows),
        "measure_cap": int(args.measure_cap),
        "verdict_allowed": verdict_allowed,
        "artifacts": {"field": out_field, "diagnostic": out_diag,
                      "draws": out_draws, "excluded": out_excl,
                      "provenance": out_prov},
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(out_rep, "w") as f:
        json.dump(report, f, indent=1, default=_json_default)

    # ---- provenance sidecar: what a consumer (s21) GATES ON ------------------
    # Written through the shared contract (field_provenance) so the producer's
    # numbers and the consumer's gate cannot drift. It carries the MEASURED
    # confound, not only the attestation — a boolean alone is exactly what let
    # an inert compensation pass before.
    conf_all = summary.get("ALL", {}).get("capture_confound", {}).get(
        "stratified", {})
    n_units_conf = int(summary.get("ALL", {}).get("n_units", 0))
    cc = {}
    for col in (f"rank90_n{N}", f"twonn_n{N}"):
        if col not in field.columns:
            continue
        if col.startswith("rank90"):
            cc[col] = {
                "spearman_vs_n_captures": conf_all.get("n_strata"),
                "spearman_vs_n_frames": conf_all.get("n_frames"),
                "spearman_vs_frames_per_stratum": conf_all.get(
                    "frames_per_stratum"),
                "n_units": n_units_conf,
                "measured_on": ("qualifying units, matched-stratum-count draws; "
                                "n_captures = distinct strata available in the "
                                "unit (the coverage variable)")}
    n_tot_lv = sum(v["n_units_planned"] for v in qual_frac_by_level.values())
    n_qual_lv = sum(v["n_qualifying"] for v in qual_frac_by_level.values())
    prov_path = fprov.write_provenance(
        out_field, producer="s19c_capture_stratified",
        value_cols=[c for c in (f"rank90_n{N}",) if c in field.columns],
        level=",".join(levels),
        producer_cmd=" ".join(sys.argv),
        sampling={"mode": "matched_stratum_count",
                  "stratum_kind": args.stratum,
                  "stratum_name": strat_name,
                  "n_strata_matched": int(args.strata_match),
                  "rows_per_stratum": int(args.rows_per_stratum),
                  "site_cell_m": float(args.site_cell_m),
                  "n_match": N, "reps": int(args.reps)},
        qualification={"n_units_total": int(n_tot_lv),
                       "n_units_qualified": int(n_qual_lv),
                       "frac_qualified": (float(n_qual_lv) / n_tot_lv
                                          if n_tot_lv else 0.0),
                       "exclusion_rule": (
                           f"a unit qualifies only with >= "
                           f"{args.strata_match} distinct {strat_name} strata "
                           f"holding >= {args.rows_per_stratum} rows; units "
                           f"below that are EXCLUDED, never padded"),
                       "excluded_units_artifact": out_excl,
                       "by_level": qual_frac_by_level},
        capture_confound=cc,
        extra={"capture_stratified": True,          # attestation only, ignored
               "arms_measured": list(modes),
               "capture_confound_all_arms":
                   summary.get("ALL", {}).get("capture_confound", {}),
               "identity_gate": gate,
               "verdict_allowed": verdict_allowed,
               "report": out_rep, "variant": config.VARIANT, "tag": tag})
    if os.path.abspath(prov_path) != os.path.abspath(out_prov):
        raise RuntimeError(f"sidecar path drift: {prov_path} != {out_prov}")

    _write_md(out_md, report)
    logger.info(f"wrote {out_field} ({len(field)} units) + provenance + "
                f"diagnostic + {len(excl_df)} excluded cells + report "
                f"({report['elapsed_s']}s)")
    return report


def _write_md(path, rep):
    s = rep["bias_summary"]
    L = ["# Matched-stratum local-dimension field — capture-bias diagnostic", "",
         f"variant `{rep['variant']}` · tag `{rep['tag']}` · frame r={rep['r']} "
         f"(c_G={rep['c_G']})", "",
         f"* compensation: **matched stratum count** — every block is exactly "
         f"**S = {rep['strata_match']}** distinct **{rep['stratum_name']}** "
         f"strata x **c = {rep['rows_per_stratum']}** rows = "
         f"**n = {rep['n_match']}** rows, identical composition in every cell",
         f"* {rep['reps']} independent reps per (unit, mode); arms measured: "
         f"{', '.join(rep.get('modes', []))}",
         f"* units planned {rep['n_units_planned']} (measured "
         f"{rep.get('n_units_measured', rep['n_units_planned'])}) · eligible "
         f"uniform {rep['n_eligible_uniform']} · stratified "
         f"{rep['n_eligible_stratified']} · **both {rep['n_eligible_both']}** "
         f"(the comparison set)", ""]
    L.append("## The cost of the fix (qualifying cells, never hidden)")
    L.append("")
    for lv, q in (rep.get("qualifying_by_level") or {}).items():
        L.append(f"* **{lv}: {q['n_qualifying']}/{q['n_units_planned']} cells "
                 f"qualify ({100*q['qualifying_fraction']:.1f}%)** — median "
                 f"strata available {q['median_strata_available']:.0f}, "
                 f"qualifying {q['median_strata_qualifying']:.0f}")
    L += [f"* excluded (too few qualifying strata): "
          f"{rep['n_excluded_by_stratum_floor']} cells, median distinct strata "
          f"{rep['excluded_median_n_strata']} — listed in "
          f"`ws1_capture_excluded*.parquet`",
          f"* verdict allowed: {rep['verdict_allowed']}", ""]
    for lv, g in rep["identity_gate"].get("levels", {}).items():
        L.append(f"* identity gate {lv}: {g}")
    if "levels" not in rep["identity_gate"]:
        L.append(f"* identity gate: {rep['identity_gate'].get('status')}")
    L += ["", "## The gated numbers — each arm's OWN capture confound, "
          "same cells, same n", ""]
    for k, v in s.items():
        if not isinstance(v, dict):
            continue
        L += [f"### {k} (n={v['n_units']})", ""]
        conf = v.get("capture_confound") or {}
        for arm, dd in conf.items():
            L.append(f"* **{arm}**: " + ", ".join(
                f"rho(rank90, {c}) = {vv:.3f}" if vv == vv else
                f"rho(rank90, {c}) = nan" for c, vv in dd.items()))
        L += [f"* rank90 delta (stratified - uniform): median "
              f"{v.get('rank90_delta_median')}, IQR {v.get('rank90_delta_iqr')}, "
              f"p05-p95 {v.get('rank90_delta_p05_p95')}",
              f"* |delta| median {v.get('rank90_median_abs')} vs within-mode "
              f"noise sd {v.get('rank90_noise_sd_median')} "
              f"(|delta|/noise median {v.get('delta_rank90_median_over_noise')})",
              f"* rho(delta, n_strata) "
              f"{v.get('rho_delta_rank90_vs_n_strata')}; "
              f"rho(delta, n_frames) {v.get('rho_delta_rank90_vs_n_frames')}",
              f"* field agreement rho(uniform, stratified) "
              f"{v.get('rho_rank90_uniform_vs_stratified')}"
              + (f" · rho(uniform, waterfill) "
                 f"{v.get('rho_rank90_uniform_vs_waterfill')}"
                 if 'rho_rank90_uniform_vs_waterfill' in v else ""), ""]
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


# ---------------------------------------------------------------------------
# subcommand: selftest — KNOWN-ANSWER synthetic (CPU, no embeddings, fast)
# ---------------------------------------------------------------------------
def _synth_unit(rng, d_true, n_strata, rows_per_site, p, dominance=0.0,
                thin_frac=0.0, burst_sigma=0.02):
    """One synthetic unit with a KNOWN local dimension and a PLANTED capture
    structure. ``n_strata`` distinct positions ("sites"), each an independent
    draw from the unit's own d_true-dimensional Gaussian subspace of R^p; rows
    within a site are near-duplicates (a burst), exactly the corpus' structure.

      * ``rows_per_site``  frames photographed at each site (the corpus' burst)
      * ``dominance``      >0 puts that FRACTION of the unit's rows on ONE site
                           (the road driven 200 times)
      * ``thin_frac``      that fraction of sites keep only ONE row — these do
                           NOT qualify when c > 1, which is what the
                           qualification rule (not the raw stratum count) must
                           see."""
    basis = np.linalg.qr(rng.standard_normal((p, d_true)))[0]
    scale = np.linspace(1.0, 0.35, d_true)
    sites = (rng.standard_normal((n_strata, d_true)) * scale) @ basis.T
    per = np.full(n_strata, int(rows_per_site), np.int64)
    if thin_frac > 0:
        n_thin = int(round(thin_frac * n_strata))
        per[rng.choice(n_strata, size=n_thin, replace=False)] = 1
    codes = np.repeat(np.arange(n_strata, dtype=np.int64), per)
    if dominance > 0:
        n_rows = int(codes.size)
        n_dom = int(round(dominance * n_rows))
        codes = np.r_[np.zeros(n_dom, np.int64), codes[:n_rows - n_dom]]
    rows = sites[codes] + burst_sigma * rng.standard_normal((codes.size, p))
    perm = rng.permutation(codes.size)
    return rows[perm], codes[perm]


def _synth_corpus(rng, spec, p):
    """spec: list of dicts with level/unit/d_true/n_strata/rows_per_site and
    optional dominance/thin_frac -> (Z, stratum codes, units, truth)."""
    Zs, codes, units, truth = [], [], {}, []
    off = 0
    for i, s in enumerate(spec):
        X, c = _synth_unit(rng, s["d_true"], s["n_strata"], s["rows_per_site"],
                           p, dominance=s.get("dominance", 0.0),
                           thin_frac=s.get("thin_frac", 0.0))
        Zs.append(X)
        codes.append(c + i * 10_000_000)         # keep unit strata disjoint
        units[(s["level"], str(s["unit"]))] = np.arange(off, off + c.size)
        off += c.size
        truth.append({"level": s["level"], "unit": str(s["unit"]),
                      "d_true": s["d_true"], "n_strata_planted": s["n_strata"],
                      "rows_per_site": s["rows_per_site"],
                      "dominance": s.get("dominance", 0.0),
                      "n_rows_planted": int(c.size)})
    return (np.concatenate(Zs).astype(np.float32),
            np.concatenate(codes).astype(np.int64), units, pd.DataFrame(truth))


def _run_arm(rng_seed, spec, p, strata_match, cap, reps, c_G, modes=MODES):
    rng = np.random.default_rng(rng_seed)
    Z, codes, units, truth = _synth_corpus(rng, spec, p)
    n_match = int(strata_match) * int(cap)
    plans = plan_draws(units, codes, strata_match, cap, reps, rng_seed,
                       modes=modes)
    for k, rec in plans.items():
        for m in modes:
            for rows in rec["draws"].get(m, []):
                if rows.size != n_match:
                    raise AssertionError(
                        f"matched-n violated: {k} {m} drew {rows.size}")
    long_df = measure_plans(plans, lambda rows: Z[rows], codes, c_G,
                            progress_every=0, modes=modes)
    _assert_matched_composition(long_df, strata_match, cap)
    wide = aggregate_modes(long_df, modes=modes)
    diag, summary = bias_diagnostic(wide, n_match, modes=modes)
    return diag.merge(truth, on=["level", "unit"], how="left"), summary, plans


def _rel_gap(vals, driver):
    """s26's own magnitude statistic, reused verbatim in spirit: the RELATIVE
    gap between the lowest- and highest-tertile medians of `vals`, ordered by
    `driver`. A rank correlation over ~12 cells has sd ~0.3 under the null and
    cannot carry a gate; the magnitude can (the same argument the certified
    s26 burst arm records for `burst_stratified_rel_gap_max`)."""
    v = np.asarray(vals, float)
    d = np.asarray(driver, float)
    ok = np.isfinite(v) & np.isfinite(d)
    if ok.sum() < 6:
        return float("nan")
    v, d = v[ok], d[ok]
    k = max(len(v) // 3, 1)
    order = np.argsort(d)
    lo, hi = float(np.median(v[order][:k])), float(np.median(v[order][-k:]))
    return float(abs(hi - lo) / max(abs(hi) + abs(lo), 1e-12) * 2.0)


# Gate thresholds. The magnitude statistic (`_rel_gap`) carries the gate, as in
# the certified s26 capture-burst arm; the rank correlation is gated too because
# THE DEFECT THIS BATTERY EXISTS TO CATCH showed up as rho = +0.913 with a
# rel_gap of only 0.125.
SELFTEST_TOL = {"uniform_rho_min": 0.50, "uniform_rel_gap_min": 0.20,
                "stratified_rel_gap_max": 0.10, "stratified_rho_max": 0.50,
                "truth_rho_min": 0.90, "uniform_truth_rho_max": 0.50}


def cmd_selftest(args):
    """Known-answer battery for the MATCHED-STRATUM-COUNT compensation.

    THE REGIME THAT MATTERS (ARM A) VARIES THE STRATUM COUNT ACROSS AND BELOW
    THE MATCHED COUNT — n_strata 50 -> 600 at S = 50, c = 4 (n_match = 200).
    An earlier version of this battery held n_strata = 300 fixed while
    n_match = 200, i.e. it only ever exercised cells that were already far
    above the matched count; that test COULD NOT FAIL and it certified a
    compensation later measured inert on real data (rho 0.336 -> 0.344,
    uniform/stratified field correlation 0.993). DO NOT REINTRODUCE a
    constant-n_strata arm: if every cell has the same stratum count, holding
    the stratum count fixed is a no-op by construction.

    Fast, CPU-only, no embeddings."""
    t0 = time.time()
    p, c_G = 96, 4
    S, cap, reps = 50, 4, 2                       # n_match = S * cap = 200
    T = SELFTEST_TOL
    checks = []

    def chk(name, ok, measured, expected):
        checks.append({"check": name, "status": "PASS" if ok else "FAIL",
                       "measured": measured, "expected": expected})
        logger.info(f"  [{'PASS' if ok else 'FAIL'}] {name}: "
                    f"measured={measured} expected={expected}")

    # ---- ARM A: THE REGRESSION TEST. CONSTANT true dimension; only the number
    # of distinct strata varies, 50 -> 600 (1x -> 12x the matched count S=50),
    # with the burst size held at 8 frames per site. A correct instrument must
    # read NO field here. Teeth first: the uniform draw MUST track the planted
    # stratum-count gradient, else the arm plants nothing and the negative
    # result below would be vacuous. The waterfill arm is measured alongside as
    # the CONTROL that failed on real data.
    counts = [50, 75, 100, 150, 300, 600]
    specA = [{"level": "synthA", "unit": f"A{ns}_{j}", "d_true": 40,
              "n_strata": ns, "rows_per_site": 8}
             for ns in counts for j in range(2)]
    dA, sA, _ = _run_arm(101, specA, p, S, cap, reps, c_G, modes=ALL_MODES)
    if dA.rank90_stratified.isna().any():
        raise AssertionError("ARM A lost a unit to the stratum floor — the "
                             "no-field claim must be tested on the FULL range")
    rho_u = _spearman(dA.rank90_uniform, dA.n_strata_planted)
    gap_u = _rel_gap(dA.rank90_uniform, dA.n_strata_planted)
    rho_s = _spearman(dA.rank90_stratified, dA.n_strata_planted)
    gap_s = _rel_gap(dA.rank90_stratified, dA.n_strata_planted)
    rho_w = _spearman(dA[f"rank90_{WATERFILL_MODE}"], dA.n_strata_planted)
    gap_w = _rel_gap(dA[f"rank90_{WATERFILL_MODE}"], dA.n_strata_planted)
    chk("A/teeth: uniform arm tracks the planted STRATUM COUNT (50->600)",
        rho_u >= T["uniform_rho_min"] and gap_u >= T["uniform_rel_gap_min"],
        {"rho": round(rho_u, 3), "rel_gap": round(gap_u, 3)},
        f"rho >= {T['uniform_rho_min']} AND rel_gap >= "
        f"{T['uniform_rel_gap_min']}")
    chk("A/fix: matched-stratum arm reads NO stratum-count field",
        gap_s <= T["stratified_rel_gap_max"]
        and abs(rho_s) <= T["stratified_rho_max"],
        {"rho": round(rho_s, 3), "rel_gap": round(gap_s, 3)},
        f"|rho| <= {T['stratified_rho_max']} AND rel_gap <= "
        f"{T['stratified_rel_gap_max']}")
    chk("A/control: the LEGACY water-filling draw still carries the defect "
        "(this is what makes the arm above falsifiable)",
        gap_w > gap_s, {"waterfill": {"rho": round(rho_w, 3),
                                      "rel_gap": round(gap_w, 3)},
                        "matched": {"rho": round(rho_s, 3),
                                    "rel_gap": round(gap_s, 3)}},
        "waterfill rel_gap > matched rel_gap")
    spread_u = float(dA.rank90_uniform.max() - dA.rank90_uniform.min())
    spread_s = float(dA.rank90_stratified.max() - dA.rank90_stratified.min())
    chk("A/magnitude: capture-driven spread collapses under matched strata",
        spread_s < 0.5 * spread_u, [spread_u, spread_s],
        "matched spread < 1/2 of uniform")

    # ---- ARM A2: the SAME no-field claim against BURST CONCENTRATION (one
    # road driven hundreds of times) at a constant stratum count — the failure
    # mode the first design did address. Kept so the fix cannot regress on it.
    doms = [0.05, 0.35, 0.60, 0.80, 0.90]
    specA2 = [{"level": "synthA2", "unit": f"A2_{i}_{j}", "d_true": 40,
               "n_strata": 300, "rows_per_site": 8, "dominance": dom}
              for i, dom in enumerate(doms) for j in range(2)]
    dA2, sA2, _ = _run_arm(102, specA2, p, S, cap, reps, c_G)
    rho_u2 = _spearman(dA2.rank90_uniform, dA2.dominance)
    gap_u2 = _rel_gap(dA2.rank90_uniform, dA2.dominance)
    gap_s2 = _rel_gap(dA2.rank90_stratified, dA2.dominance)
    chk("A2/teeth: uniform arm tracks the planted burst concentration",
        rho_u2 <= -T["uniform_rho_min"] and gap_u2 >= T["uniform_rel_gap_min"],
        {"rho": round(rho_u2, 3), "rel_gap": round(gap_u2, 3)},
        f"rho <= -{T['uniform_rho_min']} AND rel_gap >= "
        f"{T['uniform_rel_gap_min']}")
    chk("A2/fix: matched-stratum arm reads NO burst field",
        gap_s2 <= T["stratified_rel_gap_max"], {"rel_gap": round(gap_s2, 3)},
        f"rel_gap <= {T['stratified_rel_gap_max']}")

    # ---- ARM B: VARYING true dimension, constant capture structure.
    # The fix must not destroy real signal.
    specB = [{"level": "synthB", "unit": f"B{d}_{j}", "d_true": d,
              "n_strata": 300, "rows_per_site": 8}
             for d in (5, 10, 20, 40) for j in range(3)]
    dB, sB, _ = _run_arm(202, specB, p, S, cap, reps, c_G)
    rho_bs = _spearman(dB.rank90_stratified, dB.d_true)
    rho_bu = _spearman(dB.rank90_uniform, dB.d_true)
    chk("B: matched-stratum arm recovers the planted dimension ordering",
        rho_bs >= T["truth_rho_min"], round(rho_bs, 3),
        f"rho >= {T['truth_rho_min']}")
    chk("B: uniform arm also fine when capture structure is flat "
        "(the fix is not a global shift)", rho_bu >= T["truth_rho_min"],
        round(rho_bu, 3), f"rho >= {T['truth_rho_min']}")

    # ---- ARM C: THE CONFOUND. True dimension and coverage move in OPPOSITE
    # directions (the richest landscapes are the least photographed), so a
    # coverage-driven estimator gets the ordering wrong.
    pairs = [(40, 55), (32, 80), (24, 150), (16, 350), (8, 800)]
    specC = [{"level": "synthC", "unit": f"C{d}_{j}", "d_true": d,
              "n_strata": ns, "rows_per_site": 8}
             for (d, ns) in pairs for j in range(3)]
    dC, sC, plansC = _run_arm(303, specC, p, S, cap, reps, c_G)
    if dC.rank90_stratified.isna().any():
        raise AssertionError("ARM C lost a unit to the stratum floor — the "
                             "recovery claim must be tested on the full family")
    rho_cs = _spearman(dC.rank90_stratified, dC.d_true)
    rho_cu = _spearman(dC.rank90_uniform, dC.d_true)
    chk("C: matched-stratum arm recovers the TRUE dimension despite the "
        "confound", rho_cs >= T["truth_rho_min"], round(rho_cs, 3),
        f"rho >= {T['truth_rho_min']}")
    chk("C: uniform arm is DEGRADED by the confound (this is the defect)",
        rho_cu < rho_cs, {"uniform": round(rho_cu, 3),
                          "matched": round(rho_cs, 3)},
        "uniform rho < matched rho")

    # ---- ARM D: QUALIFICATION. A cell that cannot supply S distinct strata of
    # >= c rows is REFUSED, not padded — and the test is on QUALIFYING strata,
    # not on the raw stratum count (D_thin2 has 200 strata but 90% of them hold
    # a single row, so only ~20 qualify at c = 4).
    specD = [{"level": "synthD", "unit": "D_ok", "d_true": 20,
              "n_strata": 300, "rows_per_site": 8},
             {"level": "synthD", "unit": "D_thin", "d_true": 20,
              "n_strata": 30, "rows_per_site": 40},
             {"level": "synthD", "unit": "D_thin2", "d_true": 20,
              "n_strata": 200, "rows_per_site": 8, "thin_frac": 0.9}]
    dD, sD, plansD = _run_arm(404, specD, p, S, cap, reps, c_G)
    thin = plansD[("synthD", "D_thin")]
    thin2 = plansD[("synthD", "D_thin2")]
    okd = plansD[("synthD", "D_ok")]
    chk("D: a cell with too few strata is REFUSED (uniform would have run it)",
        (not thin["eligible_stratified"]) and thin["eligible_uniform"],
        {"n_strata": thin["n_strata"], "qualifying": thin["n_strata_qualifying"],
         "eligible_stratified": thin["eligible_stratified"],
         "eligible_uniform": thin["eligible_uniform"]},
        "stratified False, uniform True")
    chk("D: qualification counts strata with >= c rows, not raw strata",
        (thin2["n_strata"] >= S) and (thin2["n_strata_qualifying"] < S)
        and (not thin2["eligible_stratified"]),
        {"n_strata": thin2["n_strata"],
         "qualifying": thin2["n_strata_qualifying"], "S": S},
        "raw >= S but qualifying < S -> refused")
    chk("D: the refused cells carry NO estimate (not a low-diversity one)",
        bool(dD[dD.unit.isin(["D_thin", "D_thin2"])]
             .rank90_stratified.isna().all()), "NaN", "NaN")
    chk("D: a qualifying cell in the same arm is estimated",
        okd["eligible_stratified"], okd["eligible_stratified"], True)

    # ---- ARM E: the composition contract, read off the realised draws --------
    strata_used = sorted(set(dA.strata_used_stratified.dropna().round(6)))
    maxrows = sorted(set(dA.max_rows_one_stratum_stratified.dropna().round(6)))
    chk("E: EVERY matched block rests on exactly S distinct strata",
        strata_used == [float(S)], strata_used, [float(S)])
    chk("E: no stratum contributes more than c rows",
        maxrows == [float(cap)], maxrows, [float(cap)])
    eff_u = float(dA.strata_effective_uniform.min())
    eff_s = float(dA.strata_effective_stratified.min())
    chk("E: the effective stratum count is CONSTANT under matched sampling",
        float(dA.strata_effective_stratified.std()) < 1e-9,
        {"sd": float(dA.strata_effective_stratified.std()),
         "min_uniform": round(eff_u, 1), "min_matched": round(eff_s, 1)},
        "sd == 0")

    # ---- ARM F: D11 — non-finite coordinates must NOT collide distinct cells
    man = pd.DataFrame({
        "lv95_easting": [2600000.0, 2600100.0, 2600200.0, np.nan, np.inf],
        "lv95_northing": [1200000.0, 1200000.0, 1200000.0, 1200000.0, np.nan]})
    codes_f, _ = stratum_codes(man, "site", site_cell_m=50.0)
    ok_f = (codes_f[3] == -1 and codes_f[4] == -1
            and len(set(codes_f[:3].tolist())) == 3)
    chk("F/D11: non-finite coords are voided BEFORE packing; distinct 50 m "
        "cells stay distinct", ok_f, codes_f.tolist(),
        "three distinct codes then -1, -1")
    try:
        _pack2(np.array([np.iinfo(np.int64).min, 3]), np.array([1, 2]))
        raised = False
    except ValueError:
        raised = True
    chk("F/D11: _pack2 REFUSES the INT64_MIN sentinel instead of overflowing",
        raised, raised, True)

    # ---- ARM G: D12 — an identity gate that cannot be measured must refuse ---
    wide_g = pd.DataFrame({"level": ["h3_r6"] * 3, "unit": list("abc"),
                           "rank90_uniform": [1.0, 2.0, 3.0]})
    missing = {"h3_r6": os.path.join(config.OUTPUT_DIR,
                                     "__does_not_exist__.parquet")}
    try:
        _identity_gate(wide_g, missing, 0.85, 1000)
        refused = False
    except RuntimeError:
        refused = True
    chk("G/D12: an unmeasurable identity gate REFUSES to write", refused,
        refused, True)
    g = _identity_gate(wide_g, missing, 0.85, 1000, allow_unmeasurable=True)
    chk("G/D12: with the explicit opt-out it RECORDS the degradation",
        g["unmeasurable_levels"] == ["h3_r6"], g["unmeasurable_levels"],
        ["h3_r6"])

    n_fail = sum(1 for c in checks if c["status"] == "FAIL")
    rep = {"checks": checks, "n_checks": len(checks), "n_fail": n_fail,
           "compensation": "matched_stratum_count",
           "params": {"p": p, "c_G": c_G, "strata_match": S,
                      "rows_per_stratum": cap, "n_match": S * cap,
                      "reps": reps,
                      "arm_A_stratum_counts": counts},
           "arm_summaries": {"A_stratum_count_varies": sA.get("ALL"),
                             "A2_burst_concentration": sA2.get("ALL"),
                             "B_varying_dim": sB.get("ALL"),
                             "C_inverse_confound": sC.get("ALL")},
           "elapsed_s": round(time.time() - t0, 1)}
    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(rep, f, indent=1, default=_json_default)
        logger.info(f"  wrote {args.out_json}")
    logger.info(f"SELFTEST {'PASSED' if n_fail == 0 else 'FAILED'} "
                f"({len(checks)-n_fail}/{len(checks)} checks, "
                f"{rep['elapsed_s']}s)")
    if n_fail:
        raise SystemExit(1)
    return rep


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(q):
        q.add_argument("--levels", default="h3_r6,h3_r7")
        q.add_argument("--floor", type=int, default=4000,
                       help="min frames per unit at registered levels "
                            "(prereg n_floor_min)")
        q.add_argument("--floor-r7", type=int, default=1000,
                       help="exploratory floor for h3_r7 (s19x convention)")
        q.add_argument("--unit-cap", type=int, default=0,
                       help="sample at most N units per level (DIAGNOSTIC "
                            "ONLY — sets verdict_allowed False)")
        q.add_argument("--out-suffix", default="_capstrat")

    c = sub.add_parser("census", help="per-unit stratum counts (CPU, no embeddings)")
    common(c)
    c.add_argument("--n-match-grid", type=int, nargs="+", default=[250, 500, 1000])
    c.add_argument("--cap-grid", type=int, nargs="+", default=[1, 2, 4, 8])
    c.set_defaults(fn=cmd_census)

    f = sub.add_parser("field", help="the matched-stratum field + bias diagnostic")
    common(f)
    f.add_argument("--stratum", choices=STRATUM_KINDS, default="site")
    f.add_argument("--site-cell-m", type=float, default=SITE_CELL_M_DEFAULT)
    f.add_argument("--strata-match", type=int, default=STRATA_MATCH_DEFAULT,
                   help="S — the FIXED number of distinct strata every cell "
                        "contributes; cells with fewer qualifying strata are "
                        "EXCLUDED (registered default 1000 at h3_r6)")
    f.add_argument("--rows-per-stratum", type=int, default=ROWS_PER_STRATUM_DEFAULT,
                   help="c — rows drawn from EACH chosen stratum; n = S * c")
    f.add_argument("--n-match", type=int, default=N_MATCH_DEFAULT,
                   help="must equal S * c and be a registered rarefaction rung")
    f.add_argument("--reps", type=int, default=REPS_DEFAULT)
    f.add_argument("--chunk", type=int, default=100_000)
    f.add_argument("--ram-budget-gb", type=float, default=24.0)
    f.add_argument("--gate-corr-min", type=float, default=0.85)
    f.add_argument("--with-waterfill-arm", action="store_true",
                   help="also measure the LEGACY s26 water-filling draw as a "
                        "control (it is measured INERT; never the field)")
    f.add_argument("--measure-cap", type=int, default=0,
                   help="measure only N units (DIAGNOSTIC probe; qualification "
                        "is still counted over every unit; verdict refused)")
    f.add_argument("--gather", choices=("auto", "index", "stream"), default="auto",
                   help="how to fetch draw rows from the memmap: random access "
                        "(index) or a full chunked stream")
    f.add_argument("--torch-threads", type=int, default=0,
                   help="cap CPU threads for the projection (S19C_CPU probes)")
    f.add_argument("--allow-ungated-identity", action="store_true",
                   help="proceed when the identity gate CANNOT be measured "
                        "(records the reason, refuses the verdict). Without "
                        "it an unmeasurable gate refuses to write.")
    f.add_argument("--smoke-rows", type=int, default=0,
                   help="SMOKE ONLY: truncate the corpus to the first N rows "
                        "(forces a _smoke suffix, skips the identity gate, "
                        "refuses the verdict)")
    f.add_argument("--exploratory-levels", action="store_true",
                   help="permit levels outside the pre-registered list "
                        "(h3_r7); the report then refuses the verdict")
    f.add_argument("--force", action="store_true")
    # the registered level by default; h3_r7 needs --exploratory-levels
    f.set_defaults(fn=cmd_field, levels="h3_r6")

    s = sub.add_parser("selftest", help="known-answer synthetic battery (CPU, fast)")
    s.add_argument("--out-json", default="")
    s.set_defaults(fn=cmd_selftest)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
