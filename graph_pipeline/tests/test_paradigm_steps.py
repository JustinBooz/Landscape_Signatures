"""CPU-only end-to-end smoke tests for the cross-paradigm layer (s09c, s07i, s07e).

Isolated: config paths are monkeypatched to a tmp dir and a synthetic 3-blob
fixture, so nothing touches the real 7.2M outputs. Validates that each new step
runs, recovers the obvious structure, and writes the expected schema.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


N_PER, D, NB = 200, 8, 3            # 3 blobs of 200 points in 8-D, k=50 kNN
TAG = "testblob"


def _make_blobs(seed=0):
    rng = np.random.default_rng(seed)
    centers = np.eye(NB, D)
    Z, y = [], []
    for c in range(NB):
        p = centers[c] + 0.05 * rng.standard_normal((N_PER, D))
        p /= np.linalg.norm(p, axis=1, keepdims=True)
        Z.append(p); y.append(np.full(N_PER, c))
    return np.concatenate(Z).astype(np.float32), np.concatenate(y).astype(np.int32)


@pytest.fixture()
def env(tmp_path, monkeypatch):
    """Point config at a tmp OUTPUT_DIR with a synthetic fixture."""
    out = tmp_path
    Z, y = _make_blobs()
    n = Z.shape[0]

    monkeypatch.setattr(config, "OUTPUT_DIR", str(out))
    monkeypatch.setattr(config, "REPORTS_DIR", str(out))
    monkeypatch.setattr(config, "VARIANT", "7b")
    monkeypatch.setattr(config, "load_reduced", lambda tag, mode="r": Z)
    man = out / "manifest.parquet"
    pd.DataFrame({"image_id": [f"img{i}" for i in range(n)]}).to_parquet(man)
    monkeypatch.setattr(config, "manifest_path", lambda: str(man))
    monkeypatch.setattr(config, "all_variant_output_dirs", lambda: {"7b": str(out)})

    # reference Leiden labels = the true blobs (3 clusters) at the reference config.
    np.save(config.leiden_labels_path_tag(TAG, config.REF_K, config.REF_GRAPH,
                                          config.REF_RES, config.REF_SEED), y)

    # k=50 kNN artifact (cosine sims), as s04 would write it; all NN are within-blob
    # so the blobs are disconnected -> s07i must bridge.
    k = 50
    sims_full = Z @ Z.T
    np.fill_diagonal(sims_full, -np.inf)
    nbr = np.argsort(-sims_full, axis=1)[:, :k].astype(np.int32)
    dist = np.take_along_axis(sims_full, nbr, axis=1).astype(np.float32)
    np.save(config.knn_neighbors_path_tag(TAG, k), nbr)
    np.save(config.knn_distances_path_tag(TAG, k), dist)
    monkeypatch.setattr(config, "KNN_K_VALUES", [k])

    return out, Z, y, n


def test_s09c_soft_mixture_recovers_blobs_and_writes_schema(env, monkeypatch):
    import importlib
    s09c = importlib.import_module("s09c_soft_mixture")
    importlib.reload(s09c)
    out, Z, y, n = env
    s09c.run(tag=TAG, max_iter=15)

    pw = pd.read_parquet(config.softmix_pointwise_path(TAG))
    assert len(pw) == n
    # both families x K in {2,3,6}; the K=3 models should recover the 3 blobs.
    from sklearn.metrics import adjusted_rand_score
    for fam in ("vmf", "gmm"):
        col = f"{fam}_K3_label"
        assert col in pw.columns
        assert adjusted_rand_score(y, pw[col].to_numpy()) > 0.9
        for suff in ("top", "second", "entropy"):
            assert f"{fam}_K3_{suff}" in pw.columns
    summ = pd.read_csv(config.softmix_summary_path(TAG))
    assert {"model", "family", "K", "ari_vs_ref_leiden"}.issubset(summ.columns)


def test_s07i_persistent_homology_finds_three_components(env):
    import importlib
    s07i = importlib.import_module("s07i_persistent_homology")
    importlib.reload(s07i)
    rep = s07i.run(tag=TAG)
    assert rep is not None
    # F1 semantics (2026-06-04): the verdict is computed on the REAL barcode with
    # the artificial inter-component bridges stripped. For 3 tight DISCONNECTED
    # blobs the archipelago evidence is the raw component structure (3 components
    # of ~1/3 mass each, 2 bridges removed); the real barcode contains only the
    # within-blob merges, so its gap_ratio is SMALL. The bridged gap_ratio is
    # kept for transparency and stays large (it reads the bridge weight).
    # (This test asserted the pre-F1 bridged semantics until 2026-06-05.)
    assert rep["raw_connected_components"] == 3
    assert rep["n_bridge_edges_removed"] == 2
    assert abs(rep["largest_component_fraction"] - 1 / 3) < 0.05
    assert rep["gap_ratio_lumpiness"] < 1.0                  # within-blob barcode
    assert rep["gap_ratio_lumpiness_with_bridges"] > 1.0     # the F1 artifact, kept
    # rule v2 (2026-06-05): 3 substantial components -> archipelago verdict TEXT
    assert "archipelago" in rep["verdict"]
    assert os.path.exists(config.persistent_homology_path(TAG))


def test_s07e_includes_paradigms(env, monkeypatch):
    import importlib
    s09c = importlib.import_module("s09c_soft_mixture")
    importlib.reload(s09c)
    s09c.run(tag=TAG, max_iter=15)               # produces softmix_pointwise_*

    out, Z, y, n = env
    # a fake HDBSCAN pointwise labelling (one setting), with some noise.
    hy = y.copy().astype(np.int32); hy[:10] = -1
    pd.DataFrame({"image_id": [f"img{i}" for i in range(n)],
                  "hdbscan_mcs100_ms10": hy}).to_parquet(
        config.hdbscan_pointwise_labels_path())

    monkeypatch.setenv("REDUCTION_TAG", TAG)
    s07e = importlib.import_module("s07e_cross_method_consensus")
    importlib.reload(s07e)
    df = s07e.run(anchor_variant="7b", anchor_tag=TAG, include_paradigms=True)
    assert df is not None
    methods = df["methods"].iloc[0]
    assert "density" in methods and "softmix" in methods      # paradigms wired in
    assert (df["consensus_co_association"] >= 0).all()
