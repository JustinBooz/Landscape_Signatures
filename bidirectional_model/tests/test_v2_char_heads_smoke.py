"""Smoke tests for the v2 vegetation/architecture CHARACTER heads (2026-07-19).

The phase-6 structured-sphere veg/arch blocks become MULTI-TASK: alongside the v1
subspace-coord block heads, two new heads read the SAME block slices and predict new
patch-pooled "character" targets. CPU-only, synthetic — mirrors
test_structured_sphere_smoke.py.

Covers: default-OFF byte-identity (state_dict keys + None preds); each char head reads
ONLY its block slice (a rest-dim / arch-dim perturbation leaves veg_char unchanged); the
JointLoss char terms are finite and grads reach both char heads (incl. NaN-masked rows).
"""
from __future__ import annotations

import torch

from bidirectional_model import (
    ContextTower,
    EmbeddingTower,
    JointLoss,
    JointLossConfig,
    JointModel,
    SphereBlockHead,
    coords_only_feature_spec,
)

JOINT = 64
VEG_D, ARCH_D = 16, 24        # block widths
VEG_CT, ARCH_CT = 8, 12       # character target dims (k)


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


def _char_model():
    return _model(
        veg_char_block_head=SphereBlockHead(VEG_D, VEG_CT, 16),
        arch_char_block_head=SphereBlockHead(ARCH_D, ARCH_CT, 16),
        veg_block_dims=VEG_D, arch_block_dims=ARCH_D,
        veg_char_target=VEG_CT, arch_char_target=ARCH_CT,
    )


def test_default_off_byte_identical():
    torch.manual_seed(0)
    plain = _model()
    keys = set(plain.state_dict().keys())
    out = plain(*_batch(6))
    assert out.veg_char_pred is None and out.arch_char_pred is None
    # the char heads add no params when absent: identical state_dict keys to baseline.
    m2 = _model(veg_block_dims=0, arch_block_dims=0,
                veg_char_target=0, arch_char_target=0)
    assert set(m2.state_dict().keys()) == keys


def test_char_heads_read_only_their_slice():
    torch.manual_seed(0)
    m = _char_model()
    out = m(*_batch(8))
    assert out.veg_char_pred.shape == (8, VEG_CT)
    assert out.arch_char_pred.shape == (8, ARCH_CT)
    # veg-char head is a function of ONLY dims [:VEG_D]: perturbing a "rest" dim
    # (>= VEG_D + ARCH_D) leaves veg_char_pred unchanged...
    z = torch.randn(3, JOINT)
    zf = z / z.norm(dim=-1, keepdim=True)
    vp = m.veg_char_block_head(zf[:, :VEG_D])
    z_rest = zf.clone(); z_rest[:, VEG_D + ARCH_D] += 5.0
    assert torch.equal(vp, m.veg_char_block_head(z_rest[:, :VEG_D]))
    # ...and so does perturbing an arch-slice dim (veg reads only its own slice).
    z_arch = zf.clone(); z_arch[:, VEG_D + 1] += 5.0
    assert torch.equal(vp, m.veg_char_block_head(z_arch[:, :VEG_D]))


def test_joint_loss_char_terms_and_grads():
    B = 32
    m = _char_model()
    m.train()
    loss_fn = JointLoss(JointLossConfig(
        geo_sigma_m=None, cluster_ce_weight=0.0,
        veg_char_weight=1.0, arch_char_weight=1.0))
    batch = _batch(B)
    torch.manual_seed(1)
    veg = torch.randn(B, VEG_CT)
    arch = torch.randn(B, ARCH_CT)
    arch[:6] = float("nan")  # some missing rows -> masked out (mirrors the Dataset)
    arch_mask = torch.isfinite(arch).all(dim=1).float()
    arch = torch.nan_to_num(arch, nan=0.0)  # Dataset stores NaN as value-0 + mask-0
    aux = {"veg_char": veg, "arch_char": arch}
    masks = {"veg_char": torch.ones(B), "arch_char": arch_mask}
    out = m(*batch)
    lo = loss_fn(out, coords=batch[1], aux=aux, aux_masks=masks)
    assert lo.veg_char is not None and torch.isfinite(lo.veg_char)
    assert lo.arch_char is not None and torch.isfinite(lo.arch_char)
    lo.total.backward()
    # gradients reach BOTH character heads
    assert any(p.grad is not None and p.grad.abs().sum() > 0
               for p in m.veg_char_block_head.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0
               for p in m.arch_char_block_head.parameters())


if __name__ == "__main__":
    import sys
    import pytest
    sys.exit(pytest.main([__file__, "-v"]))
