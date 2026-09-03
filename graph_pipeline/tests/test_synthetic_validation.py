"""Fast CPU tests for the synthetic-validation generators and scoring helpers
(no pipeline subprocesses — the battery itself is exercised by running
synthetic_validation.py)."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import synthetic_validation as sv


def test_generators_unit_norm_and_labels():
    for name, gen, has_modes in [
        ("blobs", lambda: sv.gen_blobs(2000, 32, K=5, seed=0), True),
        ("continuum", lambda: sv.gen_continuum(2000, 32, seed=0), False),
        ("idim", lambda: sv.gen_idim(2000, 32, d=6, seed=0), False),
        ("overlap", lambda: sv.gen_overlap(2000, 32, sigma=0.2, seed=0), True),
        ("bridged", lambda: sv.gen_bridged(2000, 32, seed=0), True),
    ]:
        X, y, truth = gen()
        assert X.shape == (2000, 32) and y.shape == (2000,), name
        assert np.allclose(np.linalg.norm(X, axis=1), 1.0, atol=1e-3), name
        assert X.dtype == np.float32 and "kind" in truth, name
        if has_modes:
            ids = np.unique(y[y >= 0])
            assert len(ids) == truth["K"], name
            assert np.bincount(y[y >= 0]).min() > 20, name
        else:
            assert (y == -1).all(), name


def test_blobs_are_separated_and_overlap_scales():
    X, y, _ = sv.gen_blobs(3000, 32, K=5, sigma=0.05, seed=1)
    # within-blob cosine >> cross-blob cosine for tight blobs
    within, cross = [], []
    rng = np.random.default_rng(0)
    idx = rng.choice(len(X), 500, replace=False)
    for i in idx[:250]:
        j = rng.integers(len(X))
        (within if y[i] == y[j] else cross).append(float(X[i] @ X[j]))
    assert np.mean(within) > 0.9 and np.mean(cross) < 0.6

    tight = sv.gen_overlap(2000, 32, sigma=0.10, seed=2)[0]
    loose = sv.gen_overlap(2000, 32, sigma=0.80, seed=2)[0]

    def _mean_center_sim(X, y, K=8):
        return np.mean([np.linalg.norm(X[y == c].mean(0)) for c in range(K)])
    # looser blobs -> centers less concentrated (lower mean resultant norm)
    yt = sv.gen_overlap(2000, 32, sigma=0.10, seed=2)[1]
    yl = sv.gen_overlap(2000, 32, sigma=0.80, seed=2)[1]
    assert _mean_center_sim(tight, yt) > _mean_center_sim(loose, yl)


def test_bridged_geodesic_points_lie_between_centers():
    X, y, truth = sv.gen_bridged(4000, 16, seed=3)
    bridge = X[y == -1]
    assert len(bridge) == pytest.approx(2 * int(4000 * truth["bridge_frac"]), abs=2)
    # bridge points are interior: not concentrated at any blob center
    core_means = [X[y == c].mean(0) for c in range(truth["K"])]
    sims = np.stack([bridge @ sv._l2(m[None])[0] for m in core_means])
    assert sims.max(axis=0).mean() < 0.97


def test_idim_dup_plants_twins():
    X, _, truth = sv.gen_idim(1000, 16, d=5, dup_frac=0.3, seed=4)
    n_dup = int(1000 * 0.3)
    sims = X[1000 - n_dup:] @ X[:1000 - n_dup].T
    d_min = np.sqrt(np.maximum(0, 2 - 2 * sims.max(axis=1)))
    assert (d_min < 0.02).mean() > 0.95     # twins sit ~5e-3 from a source
    assert truth["intrinsic_dim"] == 4


def test_overlap_sweep_scoring_monotone_logic():
    meas = [
        {"sigma": 0.1, "leiden_ari": 0.99, "softmix_ambiguity": 0.05,
         "h0_components": 8, "h0_gap_ratio": 0.2, "verdict": "archipelago"},
        {"sigma": 0.3, "leiden_ari": 0.7, "softmix_ambiguity": 0.5,
         "h0_components": 1, "h0_gap_ratio": 0.4, "verdict": "continuum/mixed"},
        {"sigma": 0.8, "leiden_ari": 0.1, "softmix_ambiguity": 0.9,
         "h0_components": 1, "h0_gap_ratio": 0.1, "verdict": "continuum/mixed"},
    ]
    rows = sv.checks_overlap_sweep(meas)
    by = {r["check"]: r for r in rows}
    assert by["sweep_leiden_ari_decreases_with_overlap"]["status"] == "PASS"
    # one-directional semantics (battery amendment): low separated baseline + material rise
    assert by["sweep_softmix_ambiguity_rises_off_separated_baseline"]["status"] == "PASS"
    assert by["sweep_h0_separates_extremes"]["status"] == "PASS"
    assert "0.3" in by["sweep_verdict_flip_point"]["measured"]
    # a non-monotone ARI series must FAIL
    bad = [dict(m) for m in meas]
    bad[1]["leiden_ari"] = 0.05
    bad[2]["leiden_ari"] = 0.5
    rows_bad = sv.checks_overlap_sweep(bad)
    by_bad = {r["check"]: r for r in rows_bad}
    assert by_bad["sweep_leiden_ari_decreases_with_overlap"]["status"] == "FAIL"
    # merged-end FALL must still PASS under the one-directional semantics (the exact s55->s80
    # fall the battery amendment tolerates — distinguishes the new check from the old monotone one)
    fall = [dict(m) for m in meas]
    fall[1]["softmix_ambiguity"] = 0.53
    fall[2]["softmix_ambiguity"] = 0.44
    by_fall = {r["check"]: r for r in sv.checks_overlap_sweep(fall)}
    assert by_fall["sweep_softmix_ambiguity_rises_off_separated_baseline"]["status"] == "PASS"
    # a high separated baseline must FAIL (exercises the check's FAIL branch)
    hi = [dict(m) for m in meas]
    hi[0]["softmix_ambiguity"] = 0.40
    hi[1]["softmix_ambiguity"] = 0.55
    hi[2]["softmix_ambiguity"] = 0.60
    by_hi = {r["check"]: r for r in sv.checks_overlap_sweep(hi)}
    assert by_hi["sweep_softmix_ambiguity_rises_off_separated_baseline"]["status"] == "FAIL"


def test_write_dataset_contract(tmp_path, monkeypatch):
    monkeypatch.setattr(sv, "SYNTH_ROOT", str(tmp_path))
    X, y, truth = sv.gen_blobs(500, 16, K=3, seed=5)
    dset = sv.write_dataset("unit_blobs", X, y, truth)
    import json as _json
    import pandas as pd
    meta = _json.load(open(os.path.join(dset, "embeddings_normed_shape.json")))
    assert meta == {"shape": [500, 16], "dtype": "float16"}
    mm = np.memmap(os.path.join(dset, "embeddings_normed.mmap"),
                   dtype=np.float16, shape=(500, 16))
    assert np.allclose(np.asarray(mm, np.float32), X, atol=2e-3)
    man = pd.read_parquet(os.path.join(dset, "manifest.parquet"))
    assert len(man) == 500 and man["image_id"].is_unique
    assert man["lv95_easting"].between(sv.E0 - 1e4, sv.E1 + 1e4).all()
    tj = _json.load(open(os.path.join(dset, "truth.json")))
    assert tj["K"] == 3 and tj["n"] == 500


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
