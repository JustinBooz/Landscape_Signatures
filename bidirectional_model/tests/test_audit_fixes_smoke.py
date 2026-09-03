"""Regression tests for the 2026-07-06 audit fixes. CPU-only, synthetic data.

Covers, by audit finding number:
  1. ``spatial_block_split`` — burst integrity, buffer separation, determinism;
     ``eval_field._mask_excluded_neighbors`` — the query exclusion radius.
  2. metric geo kernel — ``geo_sigma_m`` requires ``coords_lv95`` (loud, not silent).
  3. true-fp32 head outputs under bf16 autocast (a bare ``.float()`` is NOT enough:
     autocast re-casts matmul/Linear inputs — these asserts fail on the old code).
  4. sampler ``skip_batches`` — a resumed run CONTINUES the stream, not replays it.
  5. positional aux loads refuse a non-global_index-ordered parquet.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from bidirectional_model import (
    ContextTower,
    EmbeddingTower,
    JointLoss,
    JointLossConfig,
    JointModel,
    MDNHead,
    RankHead,
    StabilityHead,
    TextureHead,
    coords_only_feature_spec,
)
from bidirectional_model.data import (
    CategoricalEncoders,
    LandscapeDataset,
    Standardizer,
    StratifiedBurstAwareBatchSampler,
)
from bidirectional_model.train import spatial_block_split
from bidirectional_model.tests.test_data_smoke import _tiny_frames

JOINT = 32


# ---------------------------------------------------------------------------
# Finding 1a: spatial-block split
# ---------------------------------------------------------------------------
def _tight_burst_field(n_bursts: int = 300, rows_per_burst: int = 2, seed: int = 0):
    """Bursts are spatially TIGHT (<=30 m jitter), like real panos/50 m cells."""
    rng = np.random.default_rng(seed)
    centers = rng.uniform(0.0, 20_000.0, size=(n_bursts, 2))
    coords = np.repeat(centers, rows_per_burst, axis=0) + rng.uniform(
        -15.0, 15.0, size=(n_bursts * rows_per_burst, 2)
    )
    burst_keys = np.repeat(np.arange(n_bursts, dtype=np.int64), rows_per_burst)
    return burst_keys, coords


def test_spatial_block_split_bursts_intact_and_buffered():
    burst_keys, coords = _tight_burst_field()
    train_idx, val_idx = spatial_block_split(
        burst_keys, coords, val_fraction=0.2, block_m=2000.0, buffer_m=1000.0, seed=0
    )
    # Disjoint, non-empty, buffer rows dropped from both sides.
    assert len(set(train_idx) & set(val_idx)) == 0
    assert len(val_idx) > 0 and len(train_idx) > 0
    assert len(train_idx) + len(val_idx) < len(burst_keys)  # ring was dropped
    # No burst straddles the split.
    assert set(burst_keys[train_idx]) & set(burst_keys[val_idx]) == set()
    # Buffer guarantee: no train row within buffer_m of any val row
    # (the ring gives > block_m minus the <=30 m burst jitter here).
    d = np.linalg.norm(
        coords[val_idx][:, None, :] - coords[train_idx][None, :, :], axis=2
    )
    assert d.min() >= 1000.0, f"min val-train separation {d.min():.1f} m < buffer"
    # Roughly the requested fraction (block granularity makes it approximate).
    frac = len(val_idx) / len(burst_keys)
    assert 0.05 < frac < 0.5, frac


def test_spatial_block_split_deterministic_and_validates():
    burst_keys, coords = _tight_burst_field(seed=1)
    a = spatial_block_split(burst_keys, coords, 0.2, seed=7)
    b = spatial_block_split(burst_keys, coords, 0.2, seed=7)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    c = spatial_block_split(burst_keys, coords, 0.2, seed=8)
    assert not (np.array_equal(a[1], c[1]))
    with pytest.raises(ValueError):
        spatial_block_split(burst_keys, coords, 0.0)
    with pytest.raises(ValueError):
        spatial_block_split(burst_keys, coords[:, :1], 0.2)


# ---------------------------------------------------------------------------
# Finding 1b: eval_field exclusion radius
# ---------------------------------------------------------------------------
def test_mask_excluded_neighbors():
    from bidirectional_model.eval_field import _mask_excluded_neighbors

    q = np.zeros((2, 2), dtype=np.float64)
    nbr_lv95 = np.array(
        [
            [[10.0, 0.0], [5_000.0, 0.0], [6_000.0, 0.0]],   # 1 co-located, 2 far
            [[10.0, 0.0], [20.0, 0.0], [30.0, 0.0]],          # all co-located
        ]
    )
    nbr_sim = np.array([[0.9, 0.8, 0.7], [0.9, 0.8, 0.7]], dtype=np.float32)

    masked, valid = _mask_excluded_neighbors(nbr_sim, nbr_lv95, q, radius_m=1_000.0)
    assert masked[0, 0] == -np.inf and np.isfinite(masked[0, 1:]).all()
    assert valid.tolist() == [True, False]
    # top-1 moves to the first NON-excluded neighbor.
    assert int(np.argmax(masked[0])) == 1

    # radius 0 = byte-identical passthrough, everything valid.
    same, all_valid = _mask_excluded_neighbors(nbr_sim, nbr_lv95, q, radius_m=0.0)
    assert same is nbr_sim and all_valid.all()


def test_prior_floor_bounds_gain_without_rigging():
    import math as _m

    from bidirectional_model.eval_field import _apply_prior_floor

    prior = np.array([-20.0, -20.0, -20.0])
    cond = np.array([-60.0, -20.0, -15.0])  # confident miss / null / genuine win
    eps = 0.05
    floored = _apply_prior_floor(cond, prior, eps)
    gain = floored - prior
    # A confident regional miss is bounded at log(eps), not -40 nats.
    assert gain[0] == pytest.approx(_m.log(eps), abs=1e-6)
    # A null field (cond == prior) gains ~0 — the floor cannot rig the gate.
    assert abs(gain[1]) < 0.06
    # A genuine positive shrinks by at most |log(1-eps)|.
    assert 5.0 - abs(_m.log1p(-eps)) - 1e-6 <= gain[2] <= 5.0
    # eps=0 is the identity.
    assert _apply_prior_floor(cond, prior, 0.0) is cond


# ---------------------------------------------------------------------------
# Finding 2: metric geo kernel is loud about its input
# ---------------------------------------------------------------------------
def _tiny_model(**heads):
    spec = coords_only_feature_spec()
    emb = EmbeddingTower(in_dim=64, hidden_dims=(32,), out_dim=JOINT)
    ctx = ContextTower(spec=spec, hidden_dims=(32,), out_dim=JOINT)
    return JointModel(emb, ctx, **heads)


def _tiny_inputs(B: int = 8):
    torch.manual_seed(0)
    emb = torch.randn(B, 64)
    emb = emb / emb.norm(dim=-1, keepdim=True)
    coords = torch.empty(B, 2).uniform_(-1.0, 1.0)
    return emb, coords, {}, {}, {}, {}, {}


def test_geo_sigma_m_requires_coords_lv95():
    model = _tiny_model()
    out = model(*_tiny_inputs())
    loss_fn = JointLoss(JointLossConfig(geo_sigma_m=2_500.0, cluster_ce_weight=0.0))
    with pytest.raises(ValueError, match="coords_lv95"):
        loss_fn(out, coords=_tiny_inputs()[1])


def test_geo_kernel_is_isotropic_in_metres():
    """Same metric distance => same target mass, regardless of direction."""
    from bidirectional_model.loss import gaussian_geo_target

    # Row 0 at origin; row 1 is 1 km east; row 2 is 1 km north.
    coords_m = torch.tensor([[0.0, 0.0], [1_000.0, 0.0], [0.0, 1_000.0]])
    T = gaussian_geo_target(coords_m, sigma=2_500.0)
    assert torch.allclose(T[0, 1], T[0, 2], atol=1e-6), (
        "east and north neighbors at equal metric distance must get equal mass"
    )


# ---------------------------------------------------------------------------
# Finding 3: heads + logits are TRUE fp32 under bf16 autocast
# ---------------------------------------------------------------------------
def test_heads_true_fp32_under_bf16_autocast():
    model = _tiny_model(
        density_head=MDNHead(in_dim=JOINT, n_components=4, hidden_dim=16),
        stability_head=StabilityHead(in_dim=JOINT, hidden_dim=16),
        texture_head=TextureHead(in_dim=JOINT, n_axes=3, hidden_dim=16),
        rank_head=RankHead(in_dim=JOINT, hidden_dim=16),
    )
    model.train()
    inputs = _tiny_inputs()
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out = model(*inputs)
    # The towers run bf16 (intended mixed precision) ...
    # ... but the logit matrix and every head output must be genuine fp32:
    # pre-fix, autocast re-cast the heads' Linear inputs to bf16 despite the
    # .float() calls, quantizing MDN means ~0.4% relative.
    assert out.logits.dtype == torch.float32
    assert out.density_params.means.dtype == torch.float32
    assert out.density_params.scale_tril.dtype == torch.float32
    assert out.density_params.logits.dtype == torch.float32
    assert out.stability_logit.dtype == torch.float32
    assert out.texture_pred.dtype == torch.float32
    assert out.rank_pred.dtype == torch.float32


# ---------------------------------------------------------------------------
# Finding 4: sampler skip_batches continues the stream
# ---------------------------------------------------------------------------
def _tiny_dataset(n: int = 24):
    spec = coords_only_feature_spec()
    manifest, geo, labes, cluster_labels, memmap, _ = _tiny_frames(n, seed=0)
    return LandscapeDataset(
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


def test_sampler_skip_batches_continues_stream():
    ds = _tiny_dataset()
    full = list(
        StratifiedBurstAwareBatchSampler(ds, batch_size=4, num_batches=5, seed=3)
    )
    resumed = StratifiedBurstAwareBatchSampler(
        ds, batch_size=4, num_batches=5, seed=3, skip_batches=2
    )
    assert len(resumed) == 3
    assert list(resumed) == full[2:], (
        "a resumed sampler must yield the TAIL of the same stream, not replay it"
    )
    with pytest.raises(ValueError):
        StratifiedBurstAwareBatchSampler(ds, batch_size=4, num_batches=5, skip_batches=6)


# ---------------------------------------------------------------------------
# Finding 5: positional aux loads verify global_index order
# ---------------------------------------------------------------------------
def test_aux_loader_rejects_unordered_parquet(monkeypatch, tmp_path):
    import pandas as pd
    from bidirectional_model import data

    n = 10
    shuffled = pd.DataFrame(
        {
            "global_index": np.random.default_rng(0).permutation(n),
            "localizability_corrected_k100": np.arange(n, dtype=np.float32),
        }
    )
    bad = tmp_path / "loc_bad.parquet"
    shuffled.to_parquet(bad, index=False)
    monkeypatch.setattr(data, "LOCALIZABILITY_PATH", str(bad))
    with pytest.raises(ValueError, match="global_index-ordered"):
        data.load_aux_targets(["localizability"], n_expected=n)

    ordered = shuffled.sort_values("global_index").reset_index(drop=True)
    good = tmp_path / "loc_good.parquet"
    ordered.to_parquet(good, index=False)
    monkeypatch.setattr(data, "LOCALIZABILITY_PATH", str(good))
    out = data.load_aux_targets(["localizability"], n_expected=n)
    assert out["localizability"].shape == (n,)
    assert out["localizability"].dtype == np.float32


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
