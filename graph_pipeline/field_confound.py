"""field_confound — the MEASUREMENT primitives behind the D3 capture-confound gate.

Division of labour, so nothing is defined twice:

  `field_provenance.py`  THE CONTRACT — the sidecar file name, the
                         `field_provenance/1` schema, the validator, and the
                         reader/writer. Owned by the consumer lane (s21).
  `field_confound.py`    THE MEASUREMENTS a producer puts INTO that sidecar:
                         rho(field value, log capture count) per column, the
                         top-decile agreement between aggregation conventions,
                         the matched-count qualification arithmetic, and the
                         "did the compensation do anything at all?" check.

This file writes no sidecar and decides no verdict. It computes the numbers,
and `field_provenance.write_provenance` carries them to the gate in
`s21_region_discovery.compensation_gate`.

WHY THE LAST ONE (`compensation_effect`) EXISTS
-----------------------------------------------
The first D3 attempt shipped a field that ATTESTED capture-stratified sampling
while its own rho moved 0.336 -> 0.344 -- the compensation was inert and
nothing measured that it was inert. An absolute-value bar alone cannot catch
this: a field can sit under the bar without the compensation having done
anything, and a field can do a lot of work and still sit over it. So every
compensated column is measured AGAINST the uncompensated one on the SAME units,
and the delta travels in the sidecar beside the value.

Spearman is rank-based, so rho against `n_captures` and against
`log n_captures` are the same number. The key names here use the `log` form and
`field_provenance.normalize()` reads them as aliases of the plain form.
"""

from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------------
# Registered constants
# --------------------------------------------------------------------------
#: The count the gate is taken against. Captures (not frames, not scenes) are
#: the coverage variable identified in D3: the NUMBER of distinct captures in a
#: cell IS how much a place was driven.
GATE_COUNT_COL = "n_captures"

#: Every count a diagnostic reports, so a reader can see whether a residual
#: correlation is capture-shaped or frame-shaped.
COUNT_COLS = ("n_captures", "n_frames", "n_scenes")

#: MIRRORS of the consumer's bar, for producer-side reporting only. The
#: AUTHORITY is `s21_region_discovery.MAX_CAPTURE_RHO` / `CAPTURE_RHO_WARN`;
#: `assert_bar_in_sync()` fails loudly if these ever drift apart.
BAR_ABS_RHO_MIRROR = 0.10
WARN_ABS_RHO_MIRROR = 0.05

#: A compensation that moves |rho| by less than this, measured on the SAME
#: units against the SAME count, is INERT -- it changed the label, not the
#: field. The failed 2026-08-10 attempt moved it by -0.008.
INERT_DELTA = 0.02


class BarUnavailable(RuntimeError):
    """The consumer module could not be imported, so the bar could not be checked.

    Distinct from a drift: "I could not look" and "the numbers disagree" are
    different facts and a caller must be able to tell them apart. Neither is
    ever silently treated as agreement.
    """


def assert_bar_in_sync():
    """Fail loudly if the producer's mirrored bar has drifted from the consumer's.

    Called from self-tests, not from the hot path (importing the consumer is
    expensive). A silent divergence here would let a producer certify a field
    against a bar the consumer does not use.

    Raises AssertionError on a DRIFT, BarUnavailable when the consumer cannot
    be imported at all (e.g. it is mid-edit in another session).
    """
    try:
        import s21_region_discovery as s21
    except Exception as ex:
        raise BarUnavailable(
            f"could not import the consumer to compare bars ({type(ex).__name__}: "
            f"{ex}). The mirrors ({BAR_ABS_RHO_MIRROR}/{WARN_ABS_RHO_MIRROR}) are "
            f"UNVERIFIED for this run — check them before certifying a field.")
    if (float(s21.MAX_CAPTURE_RHO) != BAR_ABS_RHO_MIRROR
            or float(s21.CAPTURE_RHO_WARN) != WARN_ABS_RHO_MIRROR):
        raise AssertionError(
            f"capture-confound bar drift: s21 has bar={s21.MAX_CAPTURE_RHO} "
            f"warn={s21.CAPTURE_RHO_WARN}, field_confound mirrors "
            f"{BAR_ABS_RHO_MIRROR}/{WARN_ABS_RHO_MIRROR}. The consumer is the "
            f"authority — update the mirrors.")
    return {"bar": BAR_ABS_RHO_MIRROR, "warn": WARN_ABS_RHO_MIRROR,
            "authority": "s21_region_discovery.MAX_CAPTURE_RHO"}


# --------------------------------------------------------------------------
# Measurement primitives
# --------------------------------------------------------------------------
def _spearman(a, b):
    """Spearman rho with ties. None when there is not enough to measure."""
    from scipy import stats as sps
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 30:
        return None
    r = sps.spearmanr(a[ok], b[ok]).statistic
    return None if not np.isfinite(r) else float(r)


def confound_diagnostic(values, counts, mask=None, scope="all"):
    """rho(value, log count) for every count column. The measurement the gate reads.

    `counts` is a mapping {count_col: array}. Counts <= 0 are dropped (a log of
    zero is not a number, and a unit with no captures has no estimate anyway).
    """
    v = np.asarray(values, np.float64)
    if mask is None:
        mask = np.ones(len(v), bool)
    mask = np.asarray(mask, bool) & np.isfinite(v)
    d = {"scope": scope, "n_cells": int(mask.sum())}
    for col in COUNT_COLS:
        if col not in counts:
            d[f"spearman_vs_log_{col}"] = None
            continue
        c = np.asarray(counts[col], np.float64)
        ok = mask & np.isfinite(c) & (c > 0)
        d[f"spearman_vs_log_{col}"] = (
            _spearman(v[ok], np.log(c[ok])) if ok.sum() >= 30 else None)
    return d


def top_decile_agreement(a, b, frac=0.10, weights_n=None, small_n=5):
    """How much do two conventions agree about WHICH cells are extreme?

    The gradient field's "edges" are a top-percentile ranking by construction,
    so the operational question is not whether two conventions correlate but
    whether they flag the same cells. `weights_n` (e.g. scenes per cell), when
    given, also reports how much of `a`'s top decile rests on < `small_n`
    scenes -- the flags that are sampling noise rather than landscape.
    """
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    out = {"n_common": int(ok.sum()), "frac": float(frac)}
    if ok.sum() < 30:
        out["status"] = "too few common cells"
        return out
    av, bv = a[ok], b[ok]
    k = max(int(round(frac * ok.sum())), 1)
    ta = np.zeros(ok.sum(), bool); ta[np.argsort(-av, kind="stable")[:k]] = True
    tb = np.zeros(ok.sum(), bool); tb[np.argsort(-bv, kind="stable")[:k]] = True
    inter = int((ta & tb).sum()); union = int((ta | tb).sum())
    out.update({
        "n_top": int(k),
        "top_decile_jaccard": float(inter / union) if union else None,
        "top_decile_overlap_frac": float(inter / k),
        "spearman": _spearman(av, bv),
        "pearson": float(np.corrcoef(av, bv)[0, 1]),
    })
    if weights_n is not None:
        w = np.asarray(weights_n, np.float64)[ok]
        out[f"frac_a_top_decile_with_lt{small_n}_scenes"] = float(np.mean(w[ta] < small_n))
        out[f"frac_b_top_decile_with_lt{small_n}_scenes"] = float(np.mean(w[tb] < small_n))
    return out


def qualification_block(counts, min_count, rule_col=GATE_COUNT_COL,
                        excluded_artifact=None):
    """The matched-stratum-count qualification, in the sidecar's own key names.

    Units below the floor are EXCLUDED (never padded); the fraction that
    qualifies and the median coverage of what was dropped are reported so the
    cost of the fix is visible in the sidecar itself. Key names match
    `field_provenance` (`n_units_total` / `n_units_qualified` /
    `frac_qualified` / `exclusion_rule`).
    """
    c = np.asarray(counts, np.float64)
    qual = np.isfinite(c) & (c >= float(min_count))
    excl = ~qual
    return {
        "n_units_total": int(len(c)),
        "n_units_qualified": int(qual.sum()),
        "frac_qualified": float(qual.sum() / max(len(c), 1)),
        "exclusion_rule": (
            f"a unit is consumable only with {rule_col} >= {int(min_count)} "
            f"distinct captures; units below that floor are EXCLUDED, never "
            f"padded (D3 matched stratum count)"),
        "rule_col": rule_col,
        "min_count": int(min_count),
        "n_units_excluded": int(excl.sum()),
        "excluded_median_count": (float(np.median(c[excl & np.isfinite(c)]))
                                  if (excl & np.isfinite(c)).any() else None),
        "excluded_units_artifact": excluded_artifact,
    }


def compensation_effect(reference_rho, rho):
    """Did the compensation move anything? (the D1 inertness check)

    Both arguments are signed rhos measured on the SAME units against the SAME
    count; the delta is in |rho|, so a compensation that merely flips the sign
    without shrinking the magnitude is not credited.
    """
    if reference_rho is None or rho is None:
        return {"compensation_delta": None, "compensation_inert": None,
                "reference_abs_rho": (abs(reference_rho)
                                      if reference_rho is not None else None)}
    delta = abs(float(reference_rho)) - abs(float(rho))
    return {"reference_abs_rho": abs(float(reference_rho)),
            "compensation_delta": float(delta),
            "compensation_inert": bool(delta < INERT_DELTA)}


def capture_confound_block(diag, sampling_mode, measured_on,
                           reference_rho=None, reference_value_col=None):
    """Turn a `confound_diagnostic` result into one `capture_confound[col]` entry.

    Emits the contract's required keys (`spearman_vs_n_captures` via the `log`
    alias `field_provenance.normalize()` resolves, plus `n_units`) and carries
    the per-column sampling mode and the inertness measurement alongside, so a
    consumer pointed at any column reads what that column actually is.
    """
    block = {
        "spearman_vs_log_n_captures": diag.get("spearman_vs_log_n_captures"),
        "spearman_vs_log_n_frames": diag.get("spearman_vs_log_n_frames"),
        "spearman_vs_log_n_scenes": diag.get("spearman_vs_log_n_scenes"),
        "n_units": int(diag.get("n_cells", 0)),
        "measured_on": measured_on,
        "sampling_mode": sampling_mode,
        "reference_value_col": reference_value_col,
    }
    block.update(compensation_effect(reference_rho,
                                     diag.get("spearman_vs_log_n_captures")))
    return block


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
