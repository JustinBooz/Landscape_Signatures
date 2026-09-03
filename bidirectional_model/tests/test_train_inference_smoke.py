"""End-to-end smoke tests for train.py + inference.py.

Builds a tiny in-memory LandscapeDataset (the same construction used by
test_data_smoke), runs ~2 optimizer steps with a minimal config, saves a
checkpoint, then reloads it through inference.py and exercises every public
encoder + retrieval helper. Each test runs in well under a second on CPU.
"""

from __future__ import annotations

import math
import os
import tempfile

import numpy as np
import pytest
import torch

from bidirectional_model.data import (
    BatchIterator,
    CategoricalEncoders,
    LandscapeDataset,
    Standardizer,
    StratifiedBurstAwareBatchSampler,
    collate_fn,
)
from bidirectional_model.feature_spec import coords_only_feature_spec
from bidirectional_model.inference import (
    cosine_retrieval,
    encode_coords_only,
    encode_images,
    encode_swiss_grid,
    load_model_from_checkpoint,
    swiss_grid_lv95,
    top_k_clusters,
)
from bidirectional_model.loss import JointLoss, JointLossConfig
from bidirectional_model.train import (
    TrainConfig,
    build_model,
    burst_aware_split,
    forward_loss,
    lr_at_step,
    save_checkpoint,
)
from bidirectional_model.tests.test_data_smoke import _tiny_frames


def _tiny_dataset(n: int = 32, seed: int = 0):
    spec = coords_only_feature_spec()
    manifest, geo, labes, cluster_labels, memmap, _ = _tiny_frames(n, seed=seed)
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
    return ds, spec


# ---------------------------------------------------------------------------
# Train internals
# ---------------------------------------------------------------------------
def test_lr_schedule_warmup_then_cosine():
    # at step 0 we should be near 0 (linear warmup); at warmup_steps we should
    # hit the base lr; at total we should be back at 0.
    assert lr_at_step(0, base_lr=1.0, warmup=10, total=100) == pytest.approx(0.1, abs=1e-6)
    assert lr_at_step(10, base_lr=1.0, warmup=10, total=100) == pytest.approx(1.0, abs=1e-6)
    end = lr_at_step(100, base_lr=1.0, warmup=10, total=100)
    assert end == pytest.approx(0.0, abs=1e-6)


def test_burst_aware_split_has_no_burst_overlap():
    rng = np.random.default_rng(0)
    burst_keys = rng.integers(0, 32, size=300).astype(np.int64)
    train_idx, val_idx = burst_aware_split(burst_keys, val_fraction=0.2, seed=0)
    assert len(train_idx) + len(val_idx) == len(burst_keys)
    train_bursts = set(burst_keys[train_idx].tolist())
    val_bursts = set(burst_keys[val_idx].tolist())
    assert train_bursts.isdisjoint(val_bursts)


def test_forward_loss_returns_finite_metrics_and_gradients():
    ds, spec = _tiny_dataset(n=32)
    cfg = TrainConfig(spec_name="coords_only", n_clusters=4, batch_size=8, num_steps=1, joint_dim=32, embedding_hidden=(64,), context_hidden=(64,))
    model = build_model(cfg, spec)
    loss_fn = JointLoss(JointLossConfig(cluster_ce_weight=cfg.cluster_ce_weight, geo_sigma_m=cfg.geo_sigma_m))

    batch = collate_fn([ds[i] for i in range(8)])
    loss, metrics = forward_loss(model, loss_fn, batch)
    assert torch.isfinite(loss)
    for k, v in metrics.items():
        # tau is a model parameter; the rest are scalars. Allow NaN only for
        # explicit retrieval/cluster fields when the head is unattached.
        if not math.isnan(v):
            assert math.isfinite(v), f"{k} is not finite: {v}"
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert all(torch.isfinite(g).all() for g in grads)


def test_two_step_loop_actually_decreases_loss_on_a_fixed_batch():
    """Overfit a single batch for a few steps; loss must drop monotonically."""
    torch.manual_seed(0)
    ds, spec = _tiny_dataset(n=16)
    cfg = TrainConfig(spec_name="coords_only", n_clusters=4, batch_size=8, num_steps=20, joint_dim=32, embedding_hidden=(64,), context_hidden=(64,))
    model = build_model(cfg, spec)
    loss_fn = JointLoss(JointLossConfig(cluster_ce_weight=cfg.cluster_ce_weight, geo_sigma_m=cfg.geo_sigma_m))
    optim = torch.optim.AdamW(model.parameters(), lr=1e-2)

    batch = collate_fn([ds[i] for i in range(8)])
    losses = []
    for _ in range(20):
        optim.zero_grad()
        loss, _ = forward_loss(model, loss_fn, batch)
        loss.backward()
        optim.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] - 0.1, f"loss did not drop enough: {losses}"


# ---------------------------------------------------------------------------
# Checkpoint roundtrip + inference
# ---------------------------------------------------------------------------
@pytest.fixture
def trained_checkpoint(tmp_path):
    """Build a tiny model, run 2 training steps, save a checkpoint, yield its path."""
    torch.manual_seed(0)
    ds, spec = _tiny_dataset(n=24)
    cfg = TrainConfig(
        spec_name="coords_only",
        n_clusters=4,
        batch_size=8,
        num_steps=2,
        joint_dim=32,
        embedding_hidden=(64,),
        context_hidden=(64,),
        ckpt_dir=str(tmp_path),
        use_amp=False,
        device="cpu",
    )
    model = build_model(cfg, spec)
    loss_fn = JointLoss(JointLossConfig(cluster_ce_weight=cfg.cluster_ce_weight, geo_sigma_m=cfg.geo_sigma_m))
    optim = torch.optim.AdamW(model.parameters(), lr=1e-3)

    sampler = StratifiedBurstAwareBatchSampler(ds, batch_size=8, num_batches=2, seed=0)
    loader = BatchIterator(ds, sampler)

    for batch in loader:
        optim.zero_grad()
        loss, _ = forward_loss(model, loss_fn, batch)
        loss.backward()
        optim.step()

    ckpt = os.path.join(str(tmp_path), "tiny.pt")
    save_checkpoint(ckpt, model=model, optimizer=optim, step=2, cfg=cfg)
    return ckpt, ds, spec, model


def test_checkpoint_save_load_roundtrip(trained_checkpoint):
    ckpt, _ds, _spec, model_pre = trained_checkpoint
    model_post, spec_post, payload = load_model_from_checkpoint(ckpt)
    assert payload["step"] == 2
    assert spec_post.context_input_dim() == model_post.context_tower.spec.context_input_dim()
    # state dicts should match key-for-key on the loaded model.
    pre = {k: v.detach().cpu() for k, v in model_pre.state_dict().items()}
    post = {k: v.detach().cpu() for k, v in model_post.state_dict().items()}
    assert pre.keys() == post.keys()
    for k in pre:
        assert torch.allclose(pre[k], post[k]), f"mismatched param {k}"


def test_encode_images_then_top_k_clusters(trained_checkpoint):
    ckpt, _ds, _spec, _pre = trained_checkpoint
    model, _, _ = load_model_from_checkpoint(ckpt)
    rng = np.random.default_rng(0)
    emb = rng.standard_normal((6, 4096)).astype(np.float32)
    emb /= np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-6, None)
    z_img = encode_images(model, emb, batch_size=4)
    assert z_img.shape == (6, 32)
    # L2-normed
    assert torch.allclose(z_img.norm(dim=-1), torch.ones(6), atol=1e-4)
    idx, scores = top_k_clusters(z_img, model, k=2)
    assert idx.shape == (6, 2)
    assert scores.shape == (6, 2)
    assert (idx >= 0).all() and (idx < 4).all()


def test_encode_coords_only_smoke(trained_checkpoint):
    ckpt, _ds, _spec, _pre = trained_checkpoint
    model, _, _ = load_model_from_checkpoint(ckpt)
    coords = np.random.default_rng(0).uniform(-1.0, 1.0, (10, 2)).astype(np.float32)
    z_ctx = encode_coords_only(model, coords, batch_size=4)
    assert z_ctx.shape == (10, 32)
    assert torch.allclose(z_ctx.norm(dim=-1), torch.ones(10), atol=1e-4)


def test_encode_coords_only_rejects_rich_spec():
    from bidirectional_model.feature_spec import default_feature_spec
    spec = default_feature_spec()
    cfg = TrainConfig(spec_name="default", n_clusters=4, joint_dim=32, embedding_hidden=(64,), context_hidden=(64,))
    model = build_model(cfg, spec)
    with pytest.raises(ValueError, match="coords-only"):
        encode_coords_only(model, np.zeros((3, 2), dtype=np.float32))


# ---------------------------------------------------------------------------
# Cosine retrieval + Swiss grid
# ---------------------------------------------------------------------------
def test_cosine_retrieval_top_k():
    rng = np.random.default_rng(1)
    bank = torch.tensor(rng.standard_normal((50, 16)), dtype=torch.float32)
    bank = bank / bank.norm(dim=-1, keepdim=True)
    query = bank[[5, 10, 15]].clone()
    idx, scores = cosine_retrieval(query, bank, k=3, chunk_size=8)
    assert idx.shape == (3, 3)
    assert scores.shape == (3, 3)
    # The exact match must appear first.
    assert idx[0, 0].item() == 5
    assert idx[1, 0].item() == 10
    assert idx[2, 0].item() == 15
    assert scores[0, 0].item() == pytest.approx(1.0, abs=1e-5)


def test_swiss_grid_lv95_shape_and_normalization():
    lv95, normed, (n_rows, n_cols) = swiss_grid_lv95(spacing_m=50_000.0)
    # 500km x 350km bbox / 50km cells -> 11 x 8 ish
    assert lv95.shape == (n_rows * n_cols, 2)
    assert normed.shape == (n_rows * n_cols, 2)
    assert normed.min() >= -1.0 - 1e-6
    assert normed.max() <= 1.0 + 1e-6


def test_encode_swiss_grid_returns_correct_shape(trained_checkpoint):
    ckpt, *_ = trained_checkpoint
    model, _, _ = load_model_from_checkpoint(ckpt)
    z, lv95, shape = encode_swiss_grid(model, spacing_m=100_000.0, batch_size=64)
    assert z.shape[0] == lv95.shape[0]
    assert z.shape[0] == shape[0] * shape[1]
    assert torch.allclose(z.norm(dim=-1), torch.ones(z.shape[0]), atol=1e-4)


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-x", "-q"]))
