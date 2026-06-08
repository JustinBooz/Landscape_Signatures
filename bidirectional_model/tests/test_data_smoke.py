"""Synthetic smoke tests for data.py.

These tests build a tiny in-memory dataset that mirrors the real on-disk
schema, exercising:
  - Standardizer fit/transform/save/load
  - CategoricalEncoders +1 shift, missing -> 0, cardinality overflow handling
  - hash_string_to_bucket determinism
  - build_burst_keys (pano vs. grid namespaces)
  - LandscapeDataset.__getitem__ shapes + collate_fn -> JointModel.forward
  - StratifiedBurstAwareBatchSampler: batches have unique burst keys
"""

from __future__ import annotations

import json
import os
import tempfile

import numpy as np
import pandas as pd
import torch

from bidirectional_model import (
    ClusterSoftmaxHead,
    ContextTower,
    EmbeddingTower,
    JointModel,
    coords_only_feature_spec,
    default_feature_spec,
)
from bidirectional_model.data import (
    BatchIterator,
    CategoricalEncoders,
    LandscapeDataset,
    PrefetchingBatchIterator,
    Standardizer,
    StratifiedBurstAwareBatchSampler,
    build_burst_keys,
    collate_fn,
    hash_string_to_bucket,
)
from bidirectional_model.feature_spec import (
    CategoricalField,
    FeatureSpec,
    HashCategoricalField,
    NumericField,
)


def _tiny_spec() -> FeatureSpec:
    return FeatureSpec(
        coord_fourier_bands=4,
        coord_fourier_wavelength_min=0.01,
        coord_fourier_wavelength_max=1.0,
        numerics=(
            NumericField("elevation_m", nullable=True),
            NumericField("nearest_road_distance_m"),
            NumericField("labes_ind1_wald", nullable=True),
        ),
        categoricals=(
            CategoricalField("canton", cardinality=4, embed_dim=4),
            CategoricalField("in_forest", cardinality=2, embed_dim=4),
        ),
        hash_categoricals=(
            HashCategoricalField("pano_id", n_hash=64, embed_dim=4),
        ),
        nuisance_categoricals=(
            CategoricalField("source", cardinality=2, embed_dim=4),
        ),
    )


def _tiny_frames(n: int = 24, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, np.memmap, str]:
    rng = np.random.default_rng(seed)
    gi = np.arange(n, dtype=np.int64)
    # half panos (shared pano_id pairs), half street-level (Mapillary sequence triples).
    cantons = ["ZH", "BE", "GR", "VS"]
    sources = ["mapillary_pano"] * (n // 2) + ["mapillary_sequence"] * (n - n // 2)
    pano_ids = []
    east, north = [], []
    for i in range(n):
        if sources[i] == "mapillary_pano":
            # pair up consecutive panos: rows 0,1 share a pano, rows 2,3 share, etc.
            pid = f"pano_{i // 2}"
            pano_ids.append(pid)
            east.append(2_600_000.0 + rng.uniform(0, 1_000))
            north.append(1_200_000.0 + rng.uniform(0, 1_000))
        else:
            # cluster three frames in the same 50m cell for street-level
            base_e = 2_700_000.0 + (i // 3) * 1_000
            base_n = 1_150_000.0 + (i // 3) * 1_000
            pano_ids.append(f"seq_{i // 3}_{i}")
            east.append(base_e + rng.uniform(0, 10))  # within same 50m cell
            north.append(base_n + rng.uniform(0, 10))

    east = np.asarray(east, dtype=np.float64)
    north = np.asarray(north, dtype=np.float64)

    manifest = pd.DataFrame(
        {
            "global_index": gi,
            "pano_id": pano_ids,
            "source": sources,
            "lv95_easting": east,
            "lv95_northing": north,
            "norm_easting": (east - 2_650_000.0) / 250_000.0,
            "norm_northing": (north - 1_175_000.0) / 175_000.0,
        }
    )

    geo = pd.DataFrame(
        {
            "global_index": gi,
            "elevation_m": rng.normal(800, 300, n).astype(np.float32),
            "nearest_road_distance_m": rng.exponential(50, n).astype(np.float32),
            "canton": [cantons[i % 4] for i in range(n)],
            "in_forest": (rng.random(n) > 0.5),
        }
    )
    # inject some NaNs in elevation
    geo.loc[[2, 7, 11], "elevation_m"] = np.nan

    labes = pd.DataFrame(
        {
            "global_index": gi,
            "labes_ind1_wald": rng.uniform(0, 1, n).astype(np.float32),
        }
    )
    labes.loc[[5, 9], "labes_ind1_wald"] = np.nan

    # cluster labels: 4 clusters, deterministic mod
    cluster_labels = (gi % 4).astype(np.int32)

    # embedding memmap: write a small float16 file in a temp dir
    tmpdir = tempfile.mkdtemp(prefix="bm_data_smoke_")
    emb_path = os.path.join(tmpdir, "embeddings.mmap")
    arr = rng.standard_normal((n, 4096)).astype(np.float16)
    # L2-normalize to mirror the on-disk format
    norms = np.linalg.norm(arr.astype(np.float32), axis=1, keepdims=True)
    arr = (arr.astype(np.float32) / np.clip(norms, 1e-6, None)).astype(np.float16)
    arr.tofile(emb_path)
    memmap = np.memmap(emb_path, dtype="float16", mode="r", shape=(n, 4096))
    return manifest, geo, labes, cluster_labels, memmap, tmpdir


# ---------------------------------------------------------------------------
# Standardizer
# ---------------------------------------------------------------------------
def test_standardizer_fit_transform_roundtrip():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(100, 10, 1000), "y": rng.uniform(0, 1, 1000)})
    df.loc[[0, 3, 7], "x"] = np.nan
    std = Standardizer.fit(df, ["x", "y"])
    assert abs(std.mean["x"] - df["x"].mean()) < 1e-6
    # transform with NaN already replaced by 0 (caller's responsibility)
    raw = df["x"].fillna(0.0).to_numpy()
    out = std.transform(raw, "x")
    assert out.dtype == np.float32
    # constant column -> std clamped to 1
    df2 = pd.DataFrame({"k": np.ones(50)})
    std2 = Standardizer.fit(df2, ["k"])
    assert std2.std["k"] == 1.0


def test_standardizer_save_load_roundtrip(tmp_path):
    std = Standardizer(mean={"a": 1.0}, std={"a": 2.0})
    p = tmp_path / "s.json"
    std.save(str(p))
    loaded = Standardizer.load(str(p))
    assert loaded.mean == std.mean and loaded.std == std.std


# ---------------------------------------------------------------------------
# Categorical encoders
# ---------------------------------------------------------------------------
def test_categorical_encoders_shift_and_missing():
    df = pd.DataFrame({"canton": ["ZH", "BE", "BE", None, "GR"]})
    enc = CategoricalEncoders.fit(df, (CategoricalField("canton", cardinality=10, embed_dim=4),))
    out = enc.transform(df["canton"], "canton")
    assert out.dtype == np.int64
    assert out[3] == 0  # missing -> 0
    assert out[0] >= 1 and out[1] >= 1 and out[2] >= 1 and out[4] >= 1
    # determinism: same input -> same indices
    out2 = enc.transform(df["canton"], "canton")
    assert (out == out2).all()


def test_categorical_overflow_routes_rare_to_missing(capsys):
    # cardinality=2 but data has 4 unique strings -> top-2 kept; rest -> 0.
    df = pd.DataFrame({"x": ["a"] * 10 + ["b"] * 6 + ["c"] * 2 + ["d"] * 1})
    enc = CategoricalEncoders.fit(df, (CategoricalField("x", cardinality=2, embed_dim=4),))
    captured = capsys.readouterr()
    assert "WARNING" in captured.out
    out = enc.transform(df["x"], "x")
    assert (out > 0).sum() == 16  # a + b kept
    assert (out == 0).sum() == 3   # c, d routed to missing


# ---------------------------------------------------------------------------
# Hash
# ---------------------------------------------------------------------------
def test_hash_is_deterministic_and_bounded():
    h1 = hash_string_to_bucket("foo", 1000)
    h2 = hash_string_to_bucket("foo", 1000)
    assert h1 == h2
    assert 0 <= h1 < 1000


# ---------------------------------------------------------------------------
# Burst keys
# ---------------------------------------------------------------------------
def test_burst_keys_panos_share_keys():
    # Two rows with the same pano_id should share a burst key.
    mf = pd.DataFrame(
        {
            "pano_id": ["p1", "p1", "p2"],
            "source": ["google", "google", "google"],
            "lv95_easting": [2.6e6, 2.6e6 + 5000, 2.7e6],
            "lv95_northing": [1.2e6, 1.2e6 + 5000, 1.1e6],
        }
    )
    keys = build_burst_keys(
        mf["pano_id"], mf["source"], mf["lv95_easting"], mf["lv95_northing"]
    )
    assert keys[0] == keys[1]
    assert keys[0] != keys[2]


def test_burst_keys_street_collapses_by_grid():
    mf = pd.DataFrame(
        {
            "pano_id": ["a", "b", "c"],
            "source": ["mapillary_sequence"] * 3,
            "lv95_easting": [2_600_000.0, 2_600_010.0, 2_600_500.0],
            "lv95_northing": [1_200_000.0] * 3,
        }
    )
    keys = build_burst_keys(
        mf["pano_id"], mf["source"], mf["lv95_easting"], mf["lv95_northing"]
    )
    assert keys[0] == keys[1]  # within 50m
    assert keys[0] != keys[2]  # 500m away


def test_burst_keys_namespaces_dont_collide():
    mf = pd.DataFrame(
        {
            "pano_id": ["1234"],
            "source": ["mapillary_sequence"],
            "lv95_easting": [2_600_000.0],
            "lv95_northing": [1_200_000.0],
        }
    )
    keys_street = build_burst_keys(
        mf["pano_id"], mf["source"], mf["lv95_easting"], mf["lv95_northing"]
    )
    mf2 = mf.copy()
    mf2["source"] = ["google"]
    keys_pano = build_burst_keys(
        mf2["pano_id"], mf2["source"], mf2["lv95_easting"], mf2["lv95_northing"]
    )
    assert keys_street[0] != keys_pano[0]


# ---------------------------------------------------------------------------
# Dataset + collate + model wiring
# ---------------------------------------------------------------------------
def _build_dataset_and_encoders(n: int = 24):
    spec = _tiny_spec()
    manifest, geo, labes, cluster_labels, memmap, _ = _tiny_frames(n)
    combined = pd.concat(
        [
            manifest[["pano_id", "source"]],
            geo[["elevation_m", "nearest_road_distance_m", "canton", "in_forest"]],
            labes[["labes_ind1_wald"]],
        ],
        axis=1,
    )
    standardizer = Standardizer.fit(combined, ["elevation_m", "nearest_road_distance_m", "labes_ind1_wald"])
    encoders = CategoricalEncoders.fit(combined, spec.categoricals)
    nui_encoders = CategoricalEncoders.fit(combined, spec.nuisance_categoricals)
    ds = LandscapeDataset(
        spec=spec,
        manifest=manifest,
        geo=geo,
        labes=labes,
        cluster_labels=cluster_labels,
        embeddings_memmap=memmap,
        encoders=encoders,
        nuisance_encoders=nui_encoders,
        standardizer=standardizer,
    )
    return ds, spec


def test_dataset_getitem_shapes():
    ds, spec = _build_dataset_and_encoders()
    item = ds[0]
    assert item["embedding"].shape == (4096,)
    assert item["coords"].shape == (2,)
    assert set(item["nums"].keys()) == {n.name for n in spec.numerics}
    assert set(item["num_masks"].keys()) == {n.name for n in spec.numerics if n.nullable}
    assert set(item["cats"].keys()) == {c.name for c in spec.categoricals}
    assert set(item["nuisances"].keys()) == {c.name for c in spec.nuisance_categoricals}
    assert set(item["hash_cats"].keys()) == {h.name for h in spec.hash_categoricals}


def test_collate_then_forward():
    ds, spec = _build_dataset_and_encoders()
    items = [ds[i] for i in range(8)]
    batch = collate_fn(items)
    assert batch["embedding"].shape == (8, 4096)
    assert batch["coords"].shape == (8, 2)
    assert batch["cluster_id"].shape == (8,)
    # Plug into a real model with the tiny spec
    model = JointModel(
        embedding_tower=EmbeddingTower(in_dim=4096, hidden_dims=(64,), out_dim=32),
        context_tower=ContextTower(spec=spec, hidden_dims=(64,), out_dim=32),
        head=ClusterSoftmaxHead(in_dim=32, n_clusters=4),
    )
    out = model(
        batch["embedding"],
        batch["coords"],
        batch["nums"],
        batch["num_masks"],
        batch["cats"],
        batch["hash_cats"],
        batch["nuisances"],
    )
    assert out.z_img.shape == (8, 32)
    assert out.z_ctx.shape == (8, 32)
    assert out.logits.shape == (8, 8)
    assert out.head_logits.shape == (8, 4)
    assert torch.isfinite(out.logits).all()


def test_dataset_missing_numeric_masked_to_zero():
    ds, _ = _build_dataset_and_encoders()
    # rows 2, 7, 11 had NaN elevation_m
    for i in [2, 7, 11]:
        item = ds[i]
        assert item["num_masks"]["elevation_m"] == 0.0
        assert item["nums"]["elevation_m"] == 0.0


# ---------------------------------------------------------------------------
# Sampler
# ---------------------------------------------------------------------------
def test_stratified_burst_aware_batch_sampler_yields_disjoint_bursts():
    ds, _ = _build_dataset_and_encoders(n=48)
    sampler = StratifiedBurstAwareBatchSampler(
        dataset=ds, batch_size=8, num_batches=4, seed=42
    )
    for batch in sampler:
        assert len(batch) == 8
        bursts = [int(ds.burst_keys[i]) for i in batch]
        assert len(set(bursts)) == len(bursts), f"burst collision in batch: {bursts}"
    # length is the number of batches
    assert len(sampler) == 4


def test_coords_only_spec_drives_model_end_to_end():
    """Phase-1 path: empty numerics/cats/hash/nuisances should still flow
    through Dataset -> collate_fn -> JointModel cleanly.
    """
    spec = coords_only_feature_spec()
    assert spec.numeric_feature_dim() == 0
    assert spec.categorical_feature_dim() == 0
    assert spec.hash_categorical_feature_dim() == 0
    assert spec.nuisance_feature_dim() == 0
    assert spec.context_input_dim() == spec.coord_feature_dim()

    manifest, geo, labes, cluster_labels, memmap, _ = _tiny_frames(n=16)
    ds = LandscapeDataset(
        spec=spec,
        manifest=manifest,
        geo=geo,
        labes=labes,
        cluster_labels=cluster_labels,
        embeddings_memmap=memmap,
        encoders=CategoricalEncoders(),
        nuisance_encoders=CategoricalEncoders(),
        standardizer=Standardizer(),
    )
    items = [ds[i] for i in range(4)]
    batch = collate_fn(items)
    assert batch["nums"] == {}
    assert batch["cats"] == {}
    assert batch["hash_cats"] == {}
    assert batch["nuisances"] == {}

    model = JointModel(
        embedding_tower=EmbeddingTower(in_dim=4096, hidden_dims=(64,), out_dim=32),
        context_tower=ContextTower(spec=spec, hidden_dims=(64,), out_dim=32),
        head=ClusterSoftmaxHead(in_dim=32, n_clusters=4),
    )
    out = model(
        batch["embedding"],
        batch["coords"],
        batch["nums"],
        batch["num_masks"],
        batch["cats"],
        batch["hash_cats"],
        batch["nuisances"],
    )
    assert out.z_img.shape == (4, 32)
    assert out.z_ctx.shape == (4, 32)
    assert out.head_logits.shape == (4, 4)
    assert torch.isfinite(out.z_ctx).all()


def test_sampler_seed_is_deterministic():
    ds, _ = _build_dataset_and_encoders(n=48)
    s1 = list(StratifiedBurstAwareBatchSampler(ds, 8, 3, seed=7))
    s2 = list(StratifiedBurstAwareBatchSampler(ds, 8, 3, seed=7))
    assert s1 == s2


# ---------------------------------------------------------------------------
# fetch_batch + BatchIterator (vectorized hot path)
# ---------------------------------------------------------------------------
def test_fetch_batch_matches_getitem_collate():
    """fetch_batch must produce the same per-row tensors as the per-item path.

    fetch_batch sorts indices internally (huge memmap speedup); we compare
    after reordering rows by global_index so both views are in canonical
    order regardless of fetch_batch's internal permutation.
    """
    ds, _ = _build_dataset_and_encoders(n=32)
    indices = [17, 12, 0, 7, 3]  # deliberately unsorted to exercise the sort
    a = ds.fetch_batch(indices)
    b = collate_fn([ds[i] for i in indices])

    def _sort_by_gidx(batch):
        order = torch.argsort(batch["global_index"])
        out = {}
        for k, v in batch.items():
            if isinstance(v, dict):
                out[k] = {kk: vv[order] for kk, vv in v.items()}
            else:
                out[k] = v[order]
        return out

    a, b = _sort_by_gidx(a), _sort_by_gidx(b)
    for k in a:
        if isinstance(a[k], dict):
            for kk in a[k]:
                assert torch.allclose(a[k][kk].float(), b[k][kk].float()), f"mismatch at {k}.{kk}"
        else:
            assert torch.equal(a[k], b[k]) or torch.allclose(a[k].float(), b[k].float()), f"mismatch at {k}"
    assert a["embedding"].shape == (5, 4096)
    assert a["coords"].shape == (5, 2)


def test_fetch_batch_handles_active_subset():
    """When a dataset is restricted to a sub-active set, fetch_batch must
    resolve indices through ``_active`` like __getitem__ does.
    """
    ds, _ = _build_dataset_and_encoders(n=32)
    ds._active = np.array([10, 11, 12, 13, 14], dtype=np.int64)
    # fetch_batch(0) should read row 10, fetch_batch(4) row 14.
    batch = ds.fetch_batch([0, 4])
    assert batch["global_index"][0].item() == 10
    assert batch["global_index"][1].item() == 14


def test_batch_iterator_yields_burst_disjoint_batches():
    ds, _ = _build_dataset_and_encoders(n=48)
    sampler = StratifiedBurstAwareBatchSampler(ds, batch_size=8, num_batches=3, seed=0)
    loader = BatchIterator(ds, sampler)
    seen = 0
    for batch in loader:
        assert batch["embedding"].shape == (8, 4096)
        bursts = [int(ds.burst_keys[int(g)]) for g in batch["global_index"].tolist()]
        assert len(set(bursts)) == len(bursts), bursts
        seen += 1
    assert seen == 3
    assert len(loader) == 3


def test_prefetching_batch_iterator_yields_same_batches_in_order():
    ds, _ = _build_dataset_and_encoders(n=32)
    sampler_a = StratifiedBurstAwareBatchSampler(ds, batch_size=4, num_batches=4, seed=0)
    sampler_b = StratifiedBurstAwareBatchSampler(ds, batch_size=4, num_batches=4, seed=0)
    plain = list(BatchIterator(ds, sampler_a))
    prefetched = list(PrefetchingBatchIterator(BatchIterator(ds, sampler_b), queue_size=2))
    assert len(plain) == len(prefetched)
    for a, b in zip(plain, prefetched):
        assert torch.equal(a["global_index"], b["global_index"])
        assert torch.equal(a["cluster_id"], b["cluster_id"])


def test_fetch_batch_returns_float16_embedding():
    ds, _ = _build_dataset_and_encoders(n=16)
    batch = ds.fetch_batch([0, 1, 2, 3])
    assert batch["embedding"].dtype == torch.float16


def test_batch_iterator_moves_to_device_if_requested():
    ds, _ = _build_dataset_and_encoders(n=16)
    sampler = StratifiedBurstAwareBatchSampler(ds, batch_size=4, num_batches=1, seed=0)
    loader = BatchIterator(ds, sampler, device="cpu")
    batch = next(iter(loader))
    # cpu is a no-op move; still confirm dtypes survive.
    assert batch["embedding"].device.type == "cpu"
    # Embedding stays in on-disk float16 (see fetch_batch); EmbeddingTower
    # promotes on entry.
    assert batch["embedding"].dtype == torch.float16
    assert batch["cluster_id"].dtype == torch.int64


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-x", "-q"]))
