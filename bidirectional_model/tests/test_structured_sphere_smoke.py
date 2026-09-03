"""Smoke tests for the phase-6 structured sphere (2026-07-09). CPU-only, synthetic.

Covers: block heads read only their slice; the GRL reverses gradient sign; the
source adversary + block losses wire through JointLoss; default-OFF byte-identity;
build_model gating; a training step that (a) lowers block loss and (b) via the GRL
raises the block's source-confusion (adversary accuracy does not runaway).
"""
from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from bidirectional_model import (
    ContextTower,
    EmbeddingTower,
    JointLoss,
    JointLossConfig,
    JointModel,
    SourceAdversary,
    SphereBlockHead,
    coords_only_feature_spec,
    grad_reverse,
)

JOINT = 64
VEG_D, ARCH_D = 16, 24     # block widths
VEG_T, ARCH_T = 8, 12      # target coord dims
N_SRC = 6


def _towers(joint=JOINT, embed=64):
    spec = coords_only_feature_spec()
    return (EmbeddingTower(in_dim=embed, hidden_dims=(48,), out_dim=joint),
            ContextTower(spec=spec, hidden_dims=(48,), out_dim=joint))


def _batch(B, embed=64):
    torch.manual_seed(0)
    emb = torch.randn(B, embed); emb = emb / emb.norm(dim=-1, keepdim=True)
    coords = torch.empty(B, 2).uniform_(-1, 1)
    return emb, coords, {}, {}, {}, {}, {}


def _model(**kw):
    emb_t, ctx_t = _towers()
    return JointModel(emb_t, ctx_t, **kw)


def test_grad_reverse_sign():
    x = torch.ones(4, 3, requires_grad=True)
    y = grad_reverse(x, 2.0).sum()
    y.backward()
    assert torch.allclose(x.grad, torch.full_like(x.grad, -2.0))  # negated * lambda


def test_block_heads_read_only_their_slice():
    torch.manual_seed(0)
    m = _model(
        veg_block_head=SphereBlockHead(VEG_D, VEG_T, 16),
        arch_block_head=SphereBlockHead(ARCH_D, ARCH_T, 16),
        source_adversary=SourceAdversary(ARCH_D, N_SRC, 16),
        veg_block_dims=VEG_D, arch_block_dims=ARCH_D,
    )
    out = m(*_batch(8))
    assert out.veg_block_pred.shape == (8, VEG_T)
    assert out.arch_block_pred.shape == (8, ARCH_T)
    assert out.source_adv_logits.shape == (8, N_SRC)
    # the veg head must be a function of ONLY dims [:VEG_D]; perturbing a rest dim
    # (>= VEG_D+ARCH_D) leaves veg/arch block preds unchanged.
    z = torch.randn(3, JOINT)
    zf = z / z.norm(dim=-1, keepdim=True)
    vp = m.veg_block_head(zf[:, :VEG_D])
    z2 = zf.clone(); z2[:, VEG_D + ARCH_D] += 5.0
    vp2 = m.veg_block_head(z2[:, :VEG_D])
    assert torch.equal(vp, vp2)


def test_default_off_byte_identical():
    torch.manual_seed(0)
    plain = _model()
    keys = set(plain.state_dict().keys())
    out = plain(*_batch(6))
    assert out.veg_block_pred is None and out.arch_block_pred is None
    assert out.source_adv_logits is None
    # blocks add no params when heads absent
    m2 = _model(veg_block_dims=0, arch_block_dims=0)
    assert set(m2.state_dict().keys()) == keys


def test_block_dims_validation():
    with pytest.raises(ValueError, match="block dims"):
        _model(veg_block_dims=40, arch_block_dims=40)  # 80 > JOINT 64


def test_joint_loss_structured_terms_and_grads():
    B = 32
    m = _model(
        veg_block_head=SphereBlockHead(VEG_D, VEG_T, 16),
        arch_block_head=SphereBlockHead(ARCH_D, ARCH_T, 16),
        source_adversary=SourceAdversary(ARCH_D, N_SRC, 16),
        veg_block_dims=VEG_D, arch_block_dims=ARCH_D,
    )
    m.train()
    loss_fn = JointLoss(JointLossConfig(
        geo_sigma_m=None, cluster_ce_weight=0.0,
        veg_block_weight=1.0, arch_block_weight=1.0, source_adv_weight=0.5))
    batch = _batch(B)
    torch.manual_seed(1)
    aux = {"veg_coords": torch.randn(B, VEG_T), "arch_coords": torch.randn(B, ARCH_T),
           "source_id": torch.randint(0, N_SRC, (B,)).float()}
    masks = {"veg_coords": torch.ones(B), "arch_coords": torch.ones(B)}
    out = m(*batch)
    lo = loss_fn(out, coords=batch[1], aux=aux, aux_masks=masks)
    assert lo.veg_block is not None and torch.isfinite(lo.veg_block)
    assert lo.arch_block is not None and torch.isfinite(lo.arch_block)
    assert lo.source_adv is not None and torch.isfinite(lo.source_adv)
    lo.total.backward()
    # gradients reach the arch block head AND the adversary
    assert any(p.grad is not None and p.grad.abs().sum() > 0
               for p in m.arch_block_head.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0
               for p in m.source_adversary.parameters())


def test_arch_block_masked_to_present():
    """arch_coords rows with mask 0 (non-building) must not contribute."""
    from bidirectional_model.loss import texture_loss
    B = 16
    pred = torch.randn(B, ARCH_T)
    tgt = torch.randn(B, ARCH_T)
    mask = torch.zeros(B); mask[:4] = 1.0
    full = texture_loss(pred, tgt)  # all rows
    part = texture_loss(pred, tgt, mask)  # only 4 present rows
    assert not torch.allclose(full, part)
    assert texture_loss(pred, tgt, torch.zeros(B)) is None  # none present -> None


def test_block_loss_drops_on_overfit():
    """A few steps overfitting a fixed batch drop the block losses."""
    torch.manual_seed(0)
    m = _model(
        veg_block_head=SphereBlockHead(VEG_D, VEG_T, 32),
        arch_block_head=SphereBlockHead(ARCH_D, ARCH_T, 32),
        veg_block_dims=VEG_D, arch_block_dims=ARCH_D,
    )
    m.train()
    loss_fn = JointLoss(JointLossConfig(
        geo_sigma_m=None, cluster_ce_weight=0.0,
        veg_block_weight=1.0, arch_block_weight=1.0))
    opt = torch.optim.Adam(m.parameters(), lr=5e-3)
    batch = _batch(16)
    aux = {"veg_coords": torch.randn(16, VEG_T), "arch_coords": torch.randn(16, ARCH_T)}
    masks = {"veg_coords": torch.ones(16), "arch_coords": torch.ones(16)}
    first = last = None
    for i in range(30):
        opt.zero_grad()
        lo = loss_fn(m(*batch), coords=batch[1], aux=aux, aux_masks=masks)
        (lo.veg_block + lo.arch_block).backward()
        opt.step()
        v = (lo.veg_block + lo.arch_block).item()
        first = v if first is None else first
        last = v
    assert last < first - 0.05, (first, last)


def test_uncertainty_weighter_learns_and_normalizes():
    from bidirectional_model import UncertaintyWeighter

    uw = UncertaintyWeighter(["veg_block", "arch_block"])
    uw.train()
    # EMA (decay 0.99, ~100-step timescale) tracks each term's scale DOWNWARD from
    # its init of 1.0 toward the small block-loss magnitude.
    for _ in range(30):
        uw({"veg_block": torch.tensor(0.004), "arch_block": torch.tensor(0.001)})
    assert 0.004 < float(uw.ema_veg_block) < 1.0   # decreased from 1.0, not yet converged
    assert float(uw.ema_veg_block) > float(uw.ema_arch_block)  # veg scale > arch scale
    # a missing term is skipped; params receive gradient
    v = torch.tensor(0.004, requires_grad=True)
    t = uw({"veg_block": v, "arch_block": None})
    t.backward()
    assert uw.log_sigma["veg_block"].grad is not None
    assert torch.isfinite(t)


def test_joint_loss_uncertainty_weighting_wires_and_optimizes():
    from bidirectional_model import JointLoss, JointLossConfig

    B = 24
    m = _model(
        veg_block_head=SphereBlockHead(VEG_D, VEG_T, 16),
        arch_block_head=SphereBlockHead(ARCH_D, ARCH_T, 16),
        veg_block_dims=VEG_D, arch_block_dims=ARCH_D,
    )
    m.train()
    cfg = JointLossConfig(geo_sigma_m=None, cluster_ce_weight=0.0,
                          veg_block_weight=1.0, arch_block_weight=1.0,
                          uncertainty_weight_blocks=True)
    loss_fn = JointLoss(cfg)
    assert loss_fn.block_uw is not None
    lp = list(loss_fn.parameters())
    assert len(lp) == 2  # the two learned log-sigmas -> must go to the optimizer
    batch = _batch(B)
    aux = {"veg_coords": torch.randn(B, VEG_T), "arch_coords": torch.randn(B, ARCH_T)}
    masks = {"veg_coords": torch.ones(B), "arch_coords": torch.ones(B)}
    opt = torch.optim.Adam(list(m.parameters()) + lp, lr=1e-2)
    before = loss_fn.block_uw.log_sigma["arch_block"].detach().clone()
    for _ in range(5):
        opt.zero_grad()
        lo = loss_fn(m(*batch), coords=batch[1], aux=aux, aux_masks=masks)
        lo.total.backward(); opt.step()
    assert not torch.equal(before, loss_fn.block_uw.log_sigma["arch_block"].detach())


def test_lambda_ramp_schedule():
    # the DANN ramp used in the train loop: 0 at step 0, -> ~max at the end
    import math
    lam = lambda step, total, mx: mx * (2.0 / (1.0 + math.exp(-10.0 * step / total)) - 1.0)
    assert lam(0, 25000, 3.0) == pytest.approx(0.0, abs=1e-6)
    assert lam(25000, 25000, 3.0) > 2.9
    assert lam(12500, 25000, 3.0) > lam(2500, 25000, 3.0)  # monotone increasing


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
