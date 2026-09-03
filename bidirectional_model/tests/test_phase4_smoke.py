"""Smoke tests for the phase-4 additions (2026-07-06). CPU-only, synthetic.

  - MDN learned hedge component: shapes, fixed broad component, bounded NLL on
    a far target, checkpoint roundtrip via the stored config (missing key = off)
  - vectorized StratifiedBurstAwareBatchSampler: bit-identical batches to the
    original sequential acceptance walk (incl. the stream top-up path)
  - coords_hires spec: dims + end-to-end forward
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from bidirectional_model import (
    ContextTower,
    EmbeddingTower,
    JointModel,
    MDNHead,
    MDNParams,
    coords_hires_feature_spec,
    mdn_nll,
)
from bidirectional_model.data import (
    CategoricalEncoders,
    LandscapeDataset,
    Standardizer,
    StratifiedBurstAwareBatchSampler,
)
from bidirectional_model.tests.test_data_smoke import _tiny_frames


# ---------------------------------------------------------------------------
# MDN hedge
# ---------------------------------------------------------------------------
def test_mdn_hedge_shapes_and_bounded_nll():
    torch.manual_seed(0)
    head = MDNHead(in_dim=16, n_components=4, hidden_dim=16, hedge=True)
    z = F.normalize(torch.randn(6, 16), dim=-1)
    p = head(z)
    # K learned components + 1 hedge
    assert p.logits.shape == (6, 5)
    assert p.means.shape == (6, 5, 2)
    assert p.scale_tril.shape == (6, 5, 2, 2)
    # The hedge component is FIXED: mean 0, isotropic scale hedge_scale.
    assert torch.all(p.means[:, -1] == 0.0)
    assert torch.all(p.scale_tril[:, -1, 0, 0] == head.hedge_scale)
    assert torch.all(p.scale_tril[:, -1, 1, 1] == head.hedge_scale)
    assert torch.all(p.scale_tril[:, -1, 1, 0] == 0.0)
    # A target far outside every learned component stays boundedly surprising.
    far = torch.full((6, 2), 2.0)
    nll = mdn_nll(head(z), far)
    assert torch.isfinite(nll) and nll.item() < 25.0
    # Gradients flow to the hedge logit (last output unit of the final linear).
    nll.backward()
    final_lin = head.net[-1]
    assert final_lin.weight.grad is not None
    assert final_lin.weight.grad[-1].abs().sum() > 0


def test_mdn_hedge_checkpoint_roundtrip(tmp_path):
    from bidirectional_model.inference import load_model_from_checkpoint
    from bidirectional_model.train import TrainConfig, build_model, save_checkpoint

    cfg = TrainConfig(
        device="cpu", embedding_dim=64, joint_dim=32,
        embedding_hidden=(32,), context_hidden=(32,),
        n_clusters=4, density_components=4, density_hidden=16,
        density_hedge=True,
    )
    spec_model = build_model(cfg, __import__(
        "bidirectional_model.feature_spec", fromlist=["coords_only_feature_spec"]
    ).coords_only_feature_spec())
    assert spec_model.density_head.hedge is True
    opt = torch.optim.AdamW(spec_model.parameters())
    path = str(tmp_path / "hedge.pt")
    save_checkpoint(path, model=spec_model, optimizer=opt, step=1, cfg=cfg)

    loaded, _, _ = load_model_from_checkpoint(path)
    assert loaded.density_head is not None and loaded.density_head.hedge is True
    w0 = spec_model.density_head.net[-1].weight
    w1 = loaded.density_head.net[-1].weight
    assert torch.equal(w0, w1)

    # A pre-hedge checkpoint (no density_hedge key, trained without) loads
    # with the hedge OFF — missing key means off, never a phantom component.
    payload = torch.load(path, weights_only=False)
    cfg_nohedge = TrainConfig(
        device="cpu", embedding_dim=64, joint_dim=32,
        embedding_hidden=(32,), context_hidden=(32,),
        n_clusters=4, density_components=4, density_hidden=16,
        density_hedge=False,
    )
    m2 = build_model(cfg_nohedge, __import__(
        "bidirectional_model.feature_spec", fromlist=["coords_only_feature_spec"]
    ).coords_only_feature_spec())
    opt2 = torch.optim.AdamW(m2.parameters())
    path2 = str(tmp_path / "nohedge.pt")
    save_checkpoint(path2, model=m2, optimizer=opt2, step=1, cfg=cfg_nohedge)
    payload = torch.load(path2, weights_only=False)
    payload["config"].pop("density_hedge", None)  # simulate pre-hedge ckpt
    torch.save(payload, path2)
    loaded2, _, _ = load_model_from_checkpoint(path2)
    assert loaded2.density_head is not None and loaded2.density_head.hedge is False


# ---------------------------------------------------------------------------
# Ensemble dtype: >32k-cluster partitions must load (2026-07-06 launch failure)
# ---------------------------------------------------------------------------
def test_partition_ensemble_accepts_beyond_int16(tmp_path):
    from bidirectional_model.ensemble import load_partition_ensemble

    a = str(tmp_path / "leiden_native4096_k100_mutual_res100_seed0.npy")
    np.save(a, np.array([0, 56_575, 3], dtype=np.int64))  # the real overflow value
    ens = load_partition_ensemble(paths=[a])
    assert ens.labels.dtype == np.int32
    assert int(ens.labels[1, 0]) == 56_575
    # the int32 range guard still refuses a genuinely pathological file
    b = str(tmp_path / "leiden_bogus_k1_x_res1_seed0.npy")
    np.save(b, np.array([0, 2**31, 1], dtype=np.int64))
    with pytest.raises(ValueError, match="int32"):
        load_partition_ensemble(paths=[b])


# ---------------------------------------------------------------------------
# Vectorized sampler == sequential reference
# ---------------------------------------------------------------------------
def _tiny_dataset(n: int = 40):
    spec = coords_hires_feature_spec()
    manifest, geo, labes, cluster_labels, memmap, _ = _tiny_frames(n, seed=0)
    return LandscapeDataset(
        spec=spec, manifest=manifest, geo=geo, labes=labes,
        cluster_labels=cluster_labels, embeddings_memmap=memmap,
        encoders=CategoricalEncoders(), nuisance_encoders=CategoricalEncoders(),
        standardizer=Standardizer(),
    )


def _reference_sequential_batches(smp: StratifiedBurstAwareBatchSampler) -> list[list[int]]:
    """The pre-phase-4 per-item acceptance walk, verbatim, as the oracle."""
    ds = smp.dataset
    rng = np.random.default_rng(smp.seed)
    n = len(ds)
    burst_keys = ds.burst_keys[ds._active]
    budget = int(smp.num_batches * smp.batch_size * smp.oversample)
    stream = rng.choice(n, size=budget, replace=True, p=smp._weights)
    cursor, out = 0, []
    for _ in range(smp.num_batches):
        batch: list[int] = []
        used: set[int] = set()
        while len(batch) < smp.batch_size:
            if cursor >= len(stream):
                extra = rng.choice(n, size=smp.batch_size * 4, replace=True, p=smp._weights)
                stream = np.concatenate([stream, extra])
            idx = int(stream[cursor])
            cursor += 1
            b = int(burst_keys[idx])
            if b in used:
                continue
            used.add(b)
            batch.append(idx)
        out.append(batch)
    return out


@pytest.mark.parametrize("oversample", [1.5, 1.02])  # 1.02 forces the top-up path
def test_vectorized_sampler_matches_sequential_reference(oversample):
    ds = _tiny_dataset(n=40)
    smp = StratifiedBurstAwareBatchSampler(
        ds, batch_size=8, num_batches=6, seed=11, oversample=oversample
    )
    assert list(smp) == _reference_sequential_batches(smp)


def test_vectorized_sampler_burst_disjoint_and_seeded():
    ds = _tiny_dataset(n=40)
    smp = StratifiedBurstAwareBatchSampler(ds, batch_size=8, num_batches=4, seed=5)
    burst_keys = ds.burst_keys[ds._active]
    batches = list(smp)
    for b in batches:
        keys = burst_keys[np.asarray(b)]
        assert len(set(keys.tolist())) == len(b)  # no burst repeats in a batch
    assert batches == list(
        StratifiedBurstAwareBatchSampler(ds, batch_size=8, num_batches=4, seed=5)
    )


# ---------------------------------------------------------------------------
# coords_hires spec
# ---------------------------------------------------------------------------
def test_coords_hires_spec_end_to_end():
    from bidirectional_model.train import SPEC_FACTORIES

    assert "coords_hires" in SPEC_FACTORIES
    spec = coords_hires_feature_spec()
    assert spec.coord_feature_dim() == 64  # 4 * 16 bands
    assert spec.context_input_dim() == 64  # coords only, no other fields
    emb_t = EmbeddingTower(in_dim=64, hidden_dims=(32,), out_dim=32)
    ctx_t = ContextTower(spec=spec, hidden_dims=(32,), out_dim=32)
    model = JointModel(emb_t, ctx_t)
    torch.manual_seed(0)
    emb = F.normalize(torch.randn(4, 64), dim=-1)
    coords = torch.empty(4, 2).uniform_(-1.0, 1.0)
    out = model(emb, coords, {}, {}, {}, {}, {})
    assert out.z_ctx.shape == (4, 32)
    assert torch.allclose(out.z_ctx.norm(dim=-1), torch.ones(4), atol=1e-5)


# ---------------------------------------------------------------------------
# Deliverables helpers (eval_field_deliverables)
# ---------------------------------------------------------------------------
def test_mdn_logprob_over_grid_matches_looped_reference():
    from bidirectional_model.eval_field_deliverables import _mdn_logprob_over_grid
    from bidirectional_model.loss import mdn_log_prob

    torch.manual_seed(0)
    Q, K, G = 5, 3, 17
    logits = torch.randn(Q, K)
    means = torch.randn(Q, K, 2) * 0.3
    tril = torch.zeros(Q, K, 2, 2)
    tril[..., 0, 0] = 0.2 + torch.rand(Q, K) * 0.3
    tril[..., 1, 1] = 0.2 + torch.rand(Q, K) * 0.3
    params = MDNParams(logits=logits, means=means, scale_tril=tril)
    grid = np.random.default_rng(0).uniform(-1, 1, (G, 2)).astype(np.float32)

    got = _mdn_logprob_over_grid(params, grid, device="cpu", chunk=2)
    # reference: evaluate one query's mixture at every grid point via mdn_log_prob
    for q in range(Q):
        ref_params = MDNParams(
            logits=logits[q].expand(G, -1),
            means=means[q].expand(G, -1, -1),
            scale_tril=tril[q].expand(G, -1, -1, -1),
        )
        ref = mdn_log_prob(ref_params, torch.as_tensor(grid)).numpy()
        assert np.allclose(got[q], ref, atol=1e-5), f"query {q} mismatch"


def test_hpd_coverage_quantiles_exact():
    from bidirectional_model.eval_field_deliverables import _hpd_coverage_quantiles

    # strictly decreasing cell probabilities -> unambiguous HPD ordering
    p = np.exp(-np.arange(10, dtype=np.float64))
    p /= p.sum()
    logp = np.log(p)[None, :].repeat(3, axis=0)
    true_cell = np.array([0, 3, 9])
    u = _hpd_coverage_quantiles(logp, true_cell)
    csum = np.cumsum(p)
    assert np.allclose(u, csum[true_cell], atol=1e-12)


def test_true_cell_index_layout():
    from bidirectional_model.eval_field_deliverables import _true_cell_index

    east = np.array([0.0, 10.0, 20.0])
    north = np.array([100.0, 110.0])
    shape = (2, 3)  # (rows=len(north), cols=len(east))
    pts = np.array([
        [0.5, 100.5],    # col 0, row 0 -> 0
        [15.0, 100.0],   # col 1, row 0 -> 1
        [25.0, 115.0],   # clipped to col 2, row 1 -> 5
    ])
    assert _true_cell_index(pts, east, north, shape).tolist() == [0, 1, 5]


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
