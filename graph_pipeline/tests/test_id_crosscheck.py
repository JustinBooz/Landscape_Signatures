"""CPU-only tests for s07j's streaming ID cross-check core.

Fabricates a tiny s04-format neighbors/distances pair (descending cosine inner
products, col 0 = self) from a known-intrinsic-dimension spherical dataset WITH
the real data's near-duplicate pathology (30% twin clones), and checks the
documented behavior of each duplicate-handling convention:

  - raw (tol ~ 0): both estimators COLLAPSE (own-twin r1 ~ 0);
  - prefix-masked (s07g convention): LB recovers the true ID (pools k-1 ratios)
    but TwoNN is biased UP (neighbor's-twin makes r2 ~ r1) — the 2026-06-05
    finding this test exists to pin down;
  - dedup-collapsed (scene-level union-find): both estimators recover the ID.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import rigor
import s07j_id_crosscheck as s07j


def _spherical_dataset_with_duplicates(n=1500, d=6, D=16, dup_frac=0.3, seed=0):
    """Uniform on S^{d-1} embedded in D dims (true ID = d-1 = 5) + near-duplicate
    clones at distance ~5e-3 (above the old 1e-3 cutoff, below the 0.05 tol)."""
    rng = np.random.default_rng(seed)
    B = np.linalg.qr(rng.standard_normal((D, d)))[0]
    X = rng.standard_normal((n, d)) @ B.T
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    n_dup = int(n * dup_frac)
    src = rng.choice(n - n_dup, n_dup, replace=False)
    # per-dimension scaling: ||jitter|| ~ 5e-3 regardless of D
    clones = X[src] + (5e-3 / np.sqrt(D)) * rng.standard_normal((n_dup, D))
    clones /= np.linalg.norm(clones, axis=1, keepdims=True)
    X[n - n_dup:] = clones
    return X


def _write_s04_format(X, K, dist_path, nbr_path):
    """Descending cosine sims + matching neighbor ids, like the s04 artifacts."""
    sims = (X @ X.T).astype(np.float64)
    np.fill_diagonal(sims, 1.0)
    order = np.argsort(-sims, axis=1)[:, :K]
    np.save(nbr_path, order.astype(np.int64))
    np.save(dist_path, np.take_along_axis(sims, order, axis=1).astype(np.float32))


@pytest.fixture()
def s04_fixture(tmp_path, monkeypatch):
    X = _spherical_dataset_with_duplicates()
    K = 32
    dp = tmp_path / "distances_k32_testtag.npy"
    npth = tmp_path / "neighbors_k32_testtag.npy"
    _write_s04_format(X, K, dp, npth)
    monkeypatch.setattr(s07j.config, "knn_distances_path_tag",
                        lambda tag, k: str(dp))
    monkeypatch.setattr(s07j.config, "knn_neighbors_path_tag",
                        lambda tag, k: str(npth))
    return X, K


def _twonn_of(r1r2, tol):
    r1, r2 = r1r2[tol]
    ok = np.isfinite(r2) & (r1 > 0)
    return rigor.twonn_from_neighbor_distances(r1[ok].astype(np.float64),
                                               r2[ok].astype(np.float64))


def _lb_of(lb, tol, k=10):
    st = lb[(tol, k)]
    return st["n_used"] * (k - 1) / st["sum_U"]


def test_prefix_masked_conventions_reproduce_known_biases(s04_fixture):
    _, K = s04_fixture
    tol_raw, tol_masked = 1e-3, 0.05
    r1r2, lb, n = s07j._stream_neighbor_stats("testtag", K, (tol_raw, tol_masked),
                                              (10,), chunk=400)
    assert n == 1500
    # LB prefix-masked recovers the true ID (= 5): robust to twin neighbors
    assert 3.5 < _lb_of(lb, tol_masked) < 7.0, _lb_of(lb, tol_masked)
    # TwoNN prefix-masked is biased UP by the neighbor's-twin mechanism
    assert _twonn_of(r1r2, tol_masked) > 1.4 * _lb_of(lb, tol_masked), \
        (_twonn_of(r1r2, tol_masked), _lb_of(lb, tol_masked))
    # raw (own-twin unmasked): both collapse DOWN
    assert _twonn_of(r1r2, tol_raw) < 0.5 * _twonn_of(r1r2, tol_masked)
    assert _lb_of(lb, tol_raw) < 0.8 * _lb_of(lb, tol_masked)
    # chunked streaming == single-chunk (no chunk-boundary artifacts)
    r1r2_one, lb_one, _ = s07j._stream_neighbor_stats(
        "testtag", K, (tol_masked,), (10,), chunk=10_000)
    assert np.allclose(r1r2[tol_masked][0], r1r2_one[tol_masked][0])
    assert lb[(tol_masked, 10)]["sum_U"] == pytest.approx(
        lb_one[(tol_masked, 10)]["sum_U"])


def test_dedup_collapsed_recovers_true_id(s04_fixture):
    _, K = s04_fixture
    keep, n_collapsed = s07j._dedup_keep_mask("testtag", K, tol=0.05, chunk=400)
    # exactly the 30% clones collapse into their source scenes
    assert n_collapsed == pytest.approx(450, abs=10)
    assert keep.sum() == 1500 - n_collapsed
    r1r2, lb, _ = s07j._stream_neighbor_stats("testtag", K, (0.05,), (10,),
                                              chunk=400, keep=keep)
    tw = _twonn_of(r1r2, 0.05)
    lbv = _lb_of(lb, 0.05)
    # both estimators in the true-ID band (5; TwoNN runs high on curved supports)
    assert 3.5 < lbv < 7.0, lbv
    assert 3.5 < tw < 9.0, tw
    # non-kept rows must not contribute
    assert not np.isfinite(r1r2[0.05][0][~keep]).any()
    # and dedup must undo most of the prefix-masked TwoNN inflation
    r1r2_p, _, _ = s07j._stream_neighbor_stats("testtag", K, (0.05,), (10,),
                                               chunk=400)
    assert tw < 0.8 * _twonn_of(r1r2_p, 0.05)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
