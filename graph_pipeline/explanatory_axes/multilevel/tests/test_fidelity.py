"""Fidelity table (amendment §3): D_eval denominator, decisive rung, undefined ratio, replication invariance."""
import numpy as np
import pytest

from explanatory_axes.multilevel import config as C, fidelity as F
from explanatory_axes.multilevel.store import Store


def _data(seed=0, P=40, D=12, cells=4):
    rng = np.random.default_rng(seed)                     # test data only
    X = rng.normal(size=(P, cells, D)); X /= np.linalg.norm(X, axis=2, keepdims=True)
    return X


def _ladder(X, mu_c, V):
    """Direct T(H) = A||x - mu_c - V_H V_H^T (x - mu_c)||^2 and denominators for equal-mass captures of one view."""
    P, cells, D = X.shape
    w = 1.0 / (P * cells)
    r = X - mu_c[None]
    y = r @ V
    T = np.array([w * np.sum(r ** 2) - w * np.sum(y[..., :h] ** 2) for h in range(V.shape[1] + 1)])
    mu = w * X.sum((0, 1))
    cs = w * X.sum(0)
    pi = np.full(cells, 1.0 / cells)
    tr = w * np.sum(X ** 2)
    return T, dict(trace=tr, D_eval=tr - mu @ mu, D3=T[0], D2=tr - mu @ mu, D3_own=F.own_cell_denominator(tr, cs, pi))


def test_table_rungs_crossings_and_baseline():
    X = _data()
    mu_c = X.mean(0) + 0.01
    V = np.linalg.qr(np.random.default_rng(1).normal(size=(12, 12)))[0]
    T, den = _ladder(X, mu_c, V)
    tab, R = F.ladder_table(T, den, F.doubling_rungs(2, 12), 0.95, 0.90, 'x')
    assert tab['defined'] and abs(tab['framing_baseline'] - (1 - den['D3'] / den['D_eval'])) < 1e-15
    assert R[-1] == pytest.approx(1.0, abs=1e-12) and np.all(np.diff(R) >= -1e-15)          # full rank, monotone
    assert tab['crossing_target'] == int(np.flatnonzero(R >= 0.95)[0])
    assert tab['H_cov'] == next((h for h in (2, 4, 8) if R[h] >= 0.95), None)
    assert F.doubling_rungs(64, 5000) == [64, 128, 256, 512, 1024, 2048, 4096]
    own = (X - X.mean(0)[None])
    assert den['D3_own'] == pytest.approx(np.sum(own ** 2) / (X.shape[0] * X.shape[1]), rel=1e-12)


def test_replicating_identical_observations_changes_nothing():
    X = _data(seed=3)
    mu_c = X.mean(0)
    V = np.linalg.qr(np.random.default_rng(2).normal(size=(12, 6)))[0]
    T1, d1 = _ladder(X, mu_c, V)
    T2, d2 = _ladder(np.concatenate([X, X, X]), mu_c, V)                        # every capture present three times
    assert np.allclose(T1, T2, rtol=0, atol=1e-15) and d1['D_eval'] == pytest.approx(d2['D_eval'], abs=1e-15)
    a, Ra = F.ladder_table(T1, d1, [2, 4], 0.95, 0.90, 'a')
    b, Rb = F.ladder_table(T2, d2, [2, 4], 0.95, 0.90, 'b')
    assert a['H_cov'] == b['H_cov'] and a['crossing_target'] == b['crossing_target'] and np.allclose(Ra, Rb, atol=1e-14)
    # the partial rule (T - T_best)/D_eval is a ratio of the same means: unchanged as well
    assert (T1[2] - T1[4]) / d1['D_eval'] == pytest.approx((T2[2] - T2[4]) / d2['D_eval'], abs=1e-14)


def test_zero_variation_is_undefined_not_fabricated():
    T = np.array([0.0, 0.0])
    tab, R = F.ladder_table(T, dict(D_eval=0.0, D3=0.0, D2=0.0), [1], 0.95, 0.90, 'z')
    assert R is None and tab['defined'] is False and 'R_T_at_rungs' not in tab and F.retention(T, 0.0) is None


def test_production_refuses_until_certified(tmp_path):
    from argparse import Namespace
    gen = C.Generation(name=C.GEN_PRODUCTION, smoke=False, out=tmp_path / 'o', fast=tmp_path / 'f', cold=tmp_path / 'c',
                       root_cap_bytes=1 << 30)
    with pytest.raises(C.AmendmentPending):
        F.run(Store(gen), Namespace())
    assert not (tmp_path / 'o' / 'fidelity').exists()
