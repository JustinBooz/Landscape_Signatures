"""CPU-only unit tests for the WS2 field defect fixes (geometry audit A5 / L5+L6).

Covers
  * s15 zero-spread censoring: `standard_distance == 0` used to make
    `localizability_corrected` literally +inf (8,116 rows at k=50 in v2 7B) while
    `localizability_raw` was NaN on the SAME rows, and one +inf voided the field's
    own permutation residual-collapse diagnostic (it read `Infinity`).
  * s15 negative control: per-n_used null medians, effect size, p direction.
  * s16 edge determination: the quantile flag is a top-X% ranking BY CONSTRUCTION;
    the new balanced-pool + BH-FDR + effect-floor flag is an actual test.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import s15_localizability as s15   # noqa: E402
import s16_gradient_field as s16   # noqa: E402
import rigor                        # noqa: E402


# ---------------------------------------------------------------------------
# s15 — zero spread is CENSORED, never infinite
# ---------------------------------------------------------------------------
def test_zero_spread_used_to_produce_positive_infinity():
    """The defect, reproduced: -(log(0) - pred) = +inf."""
    with np.errstate(divide="ignore"):
        legacy = -(np.log(np.array([0.0, 10.0])) - np.array([1.0, 1.0]))
    assert np.isposinf(legacy[0])


def test_censor_flags_and_floors_zero_spread():
    sd = np.array([0.0, 5.0, np.nan, 1000.0])
    out, cens = s15.censor_standard_distance(sd, 1.0)
    assert cens.tolist() == [True, False, False, False]
    assert out[0] == 1.0 and out[1] == 5.0 and np.isnan(out[2])


def test_censor_floor_zero_gives_nan_not_inf():
    out, cens = s15.censor_standard_distance(np.array([0.0, 5.0]), 0.0)
    assert np.isnan(out[0]) and cens[0]
    assert not np.isinf(out).any()


def test_residualize_never_emits_infinity():
    rng = np.random.default_rng(0)
    sd = np.concatenate([[0.0, 0.0], np.exp(rng.normal(6.0, 0.7, 500))])
    rho = np.exp(rng.normal(-9.0, 1.0, len(sd)))
    corr, fit = s15.residualize(sd, rho)
    assert not np.isinf(corr).any()
    assert np.isnan(corr[:2]).all()          # raw zeros must not sneak through
    assert fit["n_nonfinite_out"] == 2


def test_censored_rows_are_the_field_maximum_so_they_must_be_flagged():
    rng = np.random.default_rng(1)
    sd = np.concatenate([[0.0], np.exp(rng.normal(6.0, 0.7, 500))])
    rho = np.exp(rng.normal(-9.0, 1.0, len(sd)))
    sd_c, cens = s15.censor_standard_distance(sd, 1.0)
    corr, _ = s15.residualize(sd_c, rho)
    assert int(np.nanargmax(corr)) == 0 and cens[0]


# ---------------------------------------------------------------------------
# s15 — the diagnostic that read Infinity
# ---------------------------------------------------------------------------
def test_nanmean_is_destroyed_by_a_single_infinity():
    x = np.arange(1000.0)
    x[7] = np.inf
    with np.errstate(invalid="ignore"):
        assert not np.isfinite(np.nanmean(np.abs(x - np.nanmean(x))))


def test_finite_mean_abs_dev_survives_and_counts_the_exclusions():
    rng = np.random.default_rng(2)
    x = rng.normal(size=200_000)
    clean, nbad, nfin = s15.finite_mean_abs_dev(x)
    x2 = x.copy()
    x2[:34] = np.inf
    bad, nbad2, nfin2 = s15.finite_mean_abs_dev(x2)
    assert nbad == 0 and nbad2 == 34 and nfin2 == len(x) - 34
    assert np.isfinite(bad) and abs(bad - clean) < 0.01


def test_finite_mean_abs_dev_all_nonfinite_is_nan():
    v, nbad, nfin = s15.finite_mean_abs_dev(np.full(5, -np.inf))
    assert np.isnan(v) and nbad == 5 and nfin == 0


# ---------------------------------------------------------------------------
# s15 — negative control
# ---------------------------------------------------------------------------
def test_negative_control_direction_and_null_median():
    rng = np.random.default_rng(3)
    n = 4000
    ex = rng.uniform(0, 200_000, n)
    ey = rng.uniform(0, 100_000, n)
    out_k = np.zeros((4, 6))
    out_k[:, 0] = 12                       # same n_used -> same null
    out_k[:, 1] = [2.0, 200.0, 20_000.0, 150_000.0]
    p, null_med, info = s15.negative_control(out_k, ex, ey, pool_size=n,
                                             draws=999, seed=5)
    assert np.allclose(null_med, null_med[0]) and np.isfinite(null_med).all()
    assert p[0] < 0.01 < p[-1] and p[-1] > 0.9      # left-tailed on spread
    assert p.min() >= info["p_floor"] - 1e-12
    eff = np.log(null_med) - np.log(out_k[:, 1])
    assert eff[0] > 0 > eff[-1]


def test_effect_floor_can_veto_a_significant_pvalue():
    p = np.array([0.0005, 0.0005, 0.4])
    eff = np.array([5.0, 0.01, 3.0])
    q = rigor.benjamini_hochberg(p)
    sig = (q <= 0.05) & (eff >= 0.693)
    assert sig.tolist() == [True, False, False]


# ---------------------------------------------------------------------------
# s16 — scene units (capture-density compensation)
# ---------------------------------------------------------------------------
def test_scene_ids_group_exact_coordinates_only():
    ex = np.array([1.0, 1.0, 1.0000001, 9.0])
    ey = np.array([2.0, 2.0, 2.0, 2.0])
    sid, n = s16.scene_ids(ex, ey)
    assert n == 3 and sid[0] == sid[1] and sid[2] != sid[0]


def test_scene_units_collapse_a_burst_to_one_vote():
    # 100 frames at one coordinate + 1 frame elsewhere: frame-weighting is
    # dominated by the burst, scene-weighting is not.
    ex = np.concatenate([np.full(100, 10.0), [20.0]])
    ey = np.concatenate([np.full(100, 10.0), [20.0]])
    v = np.concatenate([np.full(100, 1.0), [5.0]])
    uv, uex, uey, unf = s16.aggregate_units(v, ex, ey, "scene")
    assert len(uv) == 2 and sorted(uv.tolist()) == [1.0, 5.0]
    assert sorted(unf.tolist()) == [1, 100]
    fv, _, _, _ = s16.aggregate_units(v, ex, ey, "frame")
    assert len(fv) == 101
    assert abs(fv.mean() - 105.0 / 101.0) < 1e-9   # frame view: burst dominates
    assert abs(uv.mean() - 3.0) < 1e-9             # scene view: one vote each


def test_aggregate_units_drops_only_non_finite_values():
    ex = np.array([1.0, 1.0, 2.0])
    ey = np.array([1.0, 1.0, 2.0])
    v = np.array([np.nan, 4.0, np.nan])
    uv, uex, _, unf = s16.aggregate_units(v, ex, ey, "scene")
    assert uv.tolist() == [4.0] and uex.tolist() == [1.0] and unf.tolist() == [1]


# ---------------------------------------------------------------------------
# s16 — the null and the two flags
# ---------------------------------------------------------------------------
def _lattice(n_side=24, per_cell=10, pitch=1000.0):
    gx, gy = np.meshgrid(np.arange(n_side), np.arange(n_side))
    x = np.repeat(gx.ravel(), per_cell) * pitch + 500.0
    y = np.repeat(gy.ravel(), per_cell) * pitch + 500.0
    return x, y, pitch


def _args(**kw):
    import types
    base = dict(sig_unit="frame", sig_block_m=6000.0, sig_rounds=199,
                sig_alpha=0.05, sig_effect_floor=0.0, sig_min_units=5,
                sig_min_pool=50)
    base.update(kw)
    return types.SimpleNamespace(**base)


def test_quantile_flag_fires_the_same_fraction_on_pure_noise():
    """The defect being renamed: 10% 'edges' whatever the data are."""
    import pandas as pd
    rng = np.random.default_rng(4)
    x, y, pitch = _lattice()
    for scale in (0.001, 1.0, 1000.0):
        v = rng.normal(0.0, scale, x.size)
        cm = pd.Series(v).groupby([np.floor(x / pitch), np.floor(y / pitch)]).mean()
        assert abs((cm >= cm.quantile(0.9)).mean() - 0.10) < 0.02


def test_significance_flag_is_quiet_on_a_structureless_field():
    rng = np.random.default_rng(5)
    x, y, pitch = _lattice()
    v = rng.normal(size=x.size)
    df, info = s16.significance_edges(v, x, y, pitch, _args(), 11)
    assert info["n_tested"] == len(df)
    assert df.gradient_excess_significant.mean() <= 0.02


def test_significance_flag_recovers_a_planted_patch():
    rng = np.random.default_rng(6)
    x, y, pitch = _lattice()
    hot = (x >= 10_000) & (x < 12_000) & (y >= 10_000) & (y < 12_000)
    v = rng.normal(size=x.size) + 3.0 * hot
    df, info = s16.significance_edges(v, x, y, pitch, _args(), 11)
    key = df.cell_x.to_numpy() * 1000 + df.cell_y.to_numpy()
    hot_cells = np.unique(np.floor(x[hot] / pitch).astype(int) * 1000
                          + np.floor(y[hot] / pitch).astype(int))
    is_hot = np.isin(key, hot_cells)
    fired = df.gradient_excess_significant.to_numpy()
    assert fired[is_hot].mean() > 0.8
    assert fired[~is_hot].mean() < 0.02
    assert info["n_gpd_escalated"] > 0          # floor escalation actually used


def test_thin_cells_are_not_tested_rather_than_flagged():
    rng = np.random.default_rng(7)
    x, y, pitch = _lattice(per_cell=6)
    v = rng.normal(size=x.size) + 5.0 * (x < 3_000)
    df, info = s16.significance_edges(v, x, y, pitch, _args(sig_min_units=20), 11)
    assert info["n_tested"] == 0
    assert not df.gradient_excess_significant.any()
    assert (df.sig_skip_reason == "min_units").all()


def test_effect_floor_suppresses_a_tiny_but_significant_effect():
    rng = np.random.default_rng(8)
    x, y, pitch = _lattice()
    hot = (x >= 10_000) & (x < 12_000) & (y >= 10_000) & (y < 12_000)
    v = rng.normal(size=x.size) + 3.0 * hot
    df, _ = s16.significance_edges(v, x, y, pitch,
                                   _args(sig_effect_floor=10.0), 11)
    assert not df.gradient_excess_significant.any()


def test_null_refuses_cells_that_straddle_a_block():
    with pytest.raises(ValueError):
        s16.balanced_pool_null(np.zeros(4), np.array([0, 0, 1, 1]),
                               np.array([0, 1, 0, 1]), 2, 5,
                               np.random.default_rng(0))


def test_by_is_never_below_bh():
    rng = np.random.default_rng(9)
    p = rng.uniform(size=300)
    q = rigor.benjamini_hochberg(p)
    assert np.all(s16.by_from_bh(q, 300) >= q - 1e-12)
    assert np.all(s16.by_from_bh(q, 300) <= 1.0)


def test_reservoir_is_uniform_over_the_stream_not_its_prefix():
    res = s16.Reservoir(400, np.random.default_rng(10))
    for blk in np.array_split(np.arange(40_000, dtype=np.float64), 500):
        res.push(blk)
    v = res.values()
    assert len(v) == 400
    assert abs(v.mean() - 19_999.5) < 2_000      # prefix-only would give ~200
