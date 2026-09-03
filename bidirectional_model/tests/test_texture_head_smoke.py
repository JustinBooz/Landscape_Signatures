"""Smoke tests for the TextureHead (full-composition texture aux target). CPU-only.

Covers: head contract, masked texture_loss, plug-in to JointModel, end-to-end
JointLoss with the term ON (finite + grads flow), and the default-off contract
(texture_weight=0 => aux ignored, total byte-identical, no texture_pred when
no head). The composition is location-derived but enters ONLY as supervision on
z_img (sec.6.4 leakage contract).
"""

from __future__ import annotations

import pytest
import torch

from bidirectional_model import (
    ContextTower,
    EmbeddingTower,
    TextureHead,
    JointLoss,
    JointLossConfig,
    JointModel,
    coords_only_feature_spec,
    texture_loss,
)

JOINT = 32
K_AXES = 6


def _towers(joint: int = JOINT, embed_dim: int = 64):
    spec = coords_only_feature_spec()
    emb = EmbeddingTower(in_dim=embed_dim, hidden_dims=(32,), out_dim=joint)
    ctx = ContextTower(spec=spec, hidden_dims=(32,), out_dim=joint)
    return spec, emb, ctx


def _batch(B: int, embed_dim: int = 64):
    torch.manual_seed(0)
    emb = torch.randn(B, embed_dim)
    emb = emb / emb.norm(dim=-1, keepdim=True)
    coords = torch.empty(B, 2).uniform_(-1.0, 1.0)
    return emb, coords, {}, {}, {}, {}, {}


# ---------------------------------------------------------------------------
# Head contract
# ---------------------------------------------------------------------------
def test_texture_head_contract():
    torch.manual_seed(0)
    head = TextureHead(in_dim=JOINT, n_axes=K_AXES, hidden_dim=16)
    z = torch.randn(12, JOINT)
    pred = head(z)
    assert pred.shape == (12, K_AXES)
    assert torch.isfinite(pred).all()
    pred.sum().backward()  # grads flow
    with pytest.raises(ValueError):
        TextureHead(in_dim=JOINT, n_axes=0)


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------
def test_texture_loss_direction_and_skips():
    torch.manual_seed(0)
    target = torch.randn(16, K_AXES)
    perfect = texture_loss(target.clone(), target)
    off = texture_loss(target + 2.0, target)
    assert perfect is not None and perfect.item() == pytest.approx(0.0, abs=1e-6)
    assert off.item() > perfect.item()
    # all-missing mask -> None (keeps combined loss finite)
    assert texture_loss(target, target, torch.zeros(16)) is None
    # partial mask restricts to valid rows
    mask = torch.zeros(16)
    mask[:4] = 1.0
    partial = texture_loss(target + 1.0, target, mask)
    assert partial is not None and torch.isfinite(partial)


# ---------------------------------------------------------------------------
# Plug-in to JointModel
# ---------------------------------------------------------------------------
def test_texture_head_plugs_into_joint_model():
    _, emb_t, ctx_t = _towers()
    model = JointModel(emb_t, ctx_t, texture_head=TextureHead(JOINT, K_AXES))
    out = model(*_batch(8))
    assert out.texture_pred is not None
    assert out.texture_pred.shape == (8, K_AXES)
    # Without the head, the field is None (no new outputs).
    _, emb_t2, ctx_t2 = _towers()
    plain = JointModel(emb_t2, ctx_t2)
    assert plain(*_batch(8)).texture_pred is None


# ---------------------------------------------------------------------------
# JointLoss end-to-end: ON
# ---------------------------------------------------------------------------
def test_joint_loss_texture_term_end_to_end():
    B = 16
    _, emb_t, ctx_t = _towers()
    model = JointModel(emb_t, ctx_t, texture_head=TextureHead(JOINT, K_AXES))
    model.train()
    loss_fn = JointLoss(
        JointLossConfig(geo_sigma_m=2_500.0, cluster_ce_weight=0.0, texture_weight=0.5)
    )
    batch = _batch(B)
    aux = {"texture": torch.randn(B, K_AXES)}
    masks = {"texture": torch.ones(B)}
    out = model(*batch)
    # metric geo kernel needs LV95-like metres (audit #2)
    lo = loss_fn(out, coords=batch[1], aux=aux, aux_masks=masks,
                 coords_lv95=batch[1] * 10_000.0)
    assert lo.texture is not None and torch.isfinite(lo.texture)
    assert torch.isfinite(lo.total)
    lo.total.backward()
    grads = [p.grad for p in model.texture_head.parameters()]
    assert all(g is not None for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)


# ---------------------------------------------------------------------------
# Default-off contract: weight 0 => aux ignored, total byte-identical
# ---------------------------------------------------------------------------
def test_joint_loss_texture_weight0_is_identity():
    B = 12
    _, emb_t, ctx_t = _towers()
    model = JointModel(emb_t, ctx_t, texture_head=TextureHead(JOINT, K_AXES))
    model.eval()
    loss_fn = JointLoss(JointLossConfig(geo_sigma_m=2_500.0, cluster_ce_weight=0.0))  # weight 0
    batch = _batch(B)
    coords_lv95 = batch[1] * 10_000.0
    aux = {"texture": torch.randn(B, K_AXES)}
    masks = {"texture": torch.ones(B)}
    with torch.no_grad():
        out = model(*batch)
        lo_with = loss_fn(out, coords=batch[1], aux=aux, aux_masks=masks,
                          coords_lv95=coords_lv95)
        lo_without = loss_fn(out, coords=batch[1], coords_lv95=coords_lv95)
    assert lo_with.texture is None
    assert torch.equal(lo_with.total, lo_without.total)


# ---------------------------------------------------------------------------
# data.py vector-aux plumbing (texture is a (B,k) aux, unlike the scalar ones)
# ---------------------------------------------------------------------------
def test_collate_handles_vector_aux():
    from bidirectional_model.data import collate_fn

    def item(i):
        return {
            "global_index": i, "embedding": torch.randn(8), "coords": torch.zeros(2),
            "coords_lv95": torch.zeros(2), "cluster_id": 0,
            "nums": {}, "num_masks": {}, "cats": {}, "nuisances": {}, "hash_cats": {},
            "aux": {
                "texture": torch.arange(K_AXES, dtype=torch.float32) + i,  # vector
                "localizability": float(i),                                  # scalar
            },
            "aux_masks": {"texture": 1.0, "localizability": 1.0},
        }

    out = collate_fn([item(0), item(1), item(2)])
    assert out["aux"]["texture"].shape == (3, K_AXES)    # vector stacked -> (B, k)
    assert out["aux"]["localizability"].shape == (3,)      # scalar still (B,)
    assert out["aux_masks"]["texture"].shape == (3,)     # row-level mask
    assert torch.equal(out["aux"]["texture"][1], torch.arange(K_AXES, dtype=torch.float32) + 1)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
