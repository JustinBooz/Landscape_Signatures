"""Smoke tests for the WS4 plumbing (future_work.md WS4). CPU-only, no real data.

Covers the flag-gated additions and their byte-identical-when-off contract:
  - OrderedLatent truncation semantics; training-only application; same rank on
    both towers; rank_pred computed from the FULL (pre-truncation) z_ctx
  - RankHead output contract
  - defaults-off identity: no new state_dict keys, no new loss terms, batches
    without aux keys
  - WS2a/WS2b/WS1 supervision terms (spread / edge / rank) + adaptive geo sigma
  - collate plumbing of aux targets
  - the F8 alignment + provenance gates and the §6.3 field gate in train.py
  - checkpoint round-trips, including pre-WS4 config dicts
"""

from __future__ import annotations

import dataclasses
import json

import pytest
import torch

from bidirectional_model import (
    ContextTower,
    EmbeddingTower,
    JointLoss,
    JointLossConfig,
    JointModel,
    MDNHead,
    MDNParams,
    OrderedLatent,
    RankHead,
    adaptive_sigma_scale,
    coords_only_feature_spec,
    default_feature_spec,
    edge_preservation_loss,
    gaussian_geo_target,
    mdn_spread_proxy,
    pairwise_rank_loss,
    rank_supervision_loss,
)
from bidirectional_model.data import collate_fn
from bidirectional_model.train import TrainConfig, build_model, check_field_gate, resolve_n_clusters

JOINT = 32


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
# Defaults-off identity
# ---------------------------------------------------------------------------
def test_defaults_off_no_new_state_or_outputs():
    _, emb_t, ctx_t = _towers()
    plain = JointModel(emb_t, ctx_t)
    explicit = JointModel(emb_t, ctx_t, ordered_latent=None, rank_head=None)
    assert list(plain.state_dict().keys()) == list(explicit.state_dict().keys())

    out = plain(*_batch(8))
    assert out.rank_pred is None
    assert out.active_rank is None


def test_ordered_latent_adds_no_parameters():
    _, emb_t, ctx_t = _towers()
    plain = JointModel(emb_t, ctx_t)
    keys_plain = set(plain.state_dict().keys())
    _, emb_t2, ctx_t2 = _towers()
    with_ord = JointModel(emb_t2, ctx_t2, ordered_latent=OrderedLatent(JOINT))
    assert set(with_ord.state_dict().keys()) == keys_plain


# ---------------------------------------------------------------------------
# OrderedLatent semantics
# ---------------------------------------------------------------------------
def test_truncate_zeroes_and_renorms():
    torch.manual_seed(0)
    z = torch.randn(16, JOINT)
    z = z / z.norm(dim=-1, keepdim=True)
    t = OrderedLatent.truncate(z, 5)
    assert torch.all(t[:, 5:] == 0.0)
    assert torch.allclose(t.norm(dim=-1), torch.ones(16), atol=1e-5)
    # rank >= dim is the identity
    assert torch.equal(OrderedLatent.truncate(z, JOINT), z)
    assert torch.equal(OrderedLatent.truncate(z, JOINT + 7), z)


def test_ordered_latent_validation_and_rank_range():
    with pytest.raises(ValueError):
        OrderedLatent(dim=JOINT, min_rank=0)
    with pytest.raises(ValueError):
        OrderedLatent(dim=JOINT, min_rank=JOINT + 1)
    with pytest.raises(ValueError):
        OrderedLatent(dim=JOINT, geom_p=0.0)
    ol = OrderedLatent(dim=JOINT, min_rank=4, geom_p=0.5)
    torch.manual_seed(0)
    ranks = [ol.sample_rank() for _ in range(200)]
    assert all(4 <= m <= JOINT for m in ranks)
    assert len(set(ranks)) > 1  # actually stochastic


def test_eval_identity_train_truncates_both_towers():
    _, emb_t, ctx_t = _towers()
    plain = JointModel(emb_t, ctx_t)
    _, emb_t2, ctx_t2 = _towers()
    orded = JointModel(
        emb_t2, ctx_t2, ordered_latent=OrderedLatent(JOINT, min_rank=2, geom_p=0.9)
    )
    orded.load_state_dict(plain.state_dict())  # param-free module: keys identical
    batch = _batch(8)

    # Eval: the ordered latent is inactive — outputs bit-identical to plain.
    plain.eval()
    orded.eval()
    out_p = plain(*batch)
    out_o = orded(*batch)
    assert torch.equal(out_p.z_img, out_o.z_img)
    assert torch.equal(out_p.z_ctx, out_o.z_ctx)
    assert out_o.active_rank is None

    # Train: one shared rank truncates BOTH towers (geom_p=0.9 keeps it tiny).
    orded.train()
    torch.manual_seed(1)
    seen_truncated = False
    for _ in range(5):
        out_t = orded(*batch)
        m = out_t.active_rank
        assert m is not None and 2 <= m <= JOINT
        if m < JOINT:
            seen_truncated = True
            assert torch.all(out_t.z_img[:, m:] == 0.0)
            assert torch.all(out_t.z_ctx[:, m:] == 0.0)
            assert torch.allclose(
                out_t.z_img.norm(dim=-1), torch.ones(8), atol=1e-4
            )
    assert seen_truncated


# ---------------------------------------------------------------------------
# RankHead
# ---------------------------------------------------------------------------
def test_rank_head_contract():
    torch.manual_seed(0)
    head = RankHead(in_dim=JOINT, hidden_dim=16)
    z = torch.randn(12, JOINT)
    r = head(z)
    assert r.shape == (12,)
    assert torch.all(r >= head.min_rank)
    assert torch.isfinite(r).all()
    r.sum().backward()  # grads flow


def test_rank_pred_uses_full_pretruncation_z_ctx():
    # No dropout/batchnorm in the towers, so train vs eval forward differs ONLY
    # via nested-dropout truncation. rank_pred must be computed from the FULL
    # z_ctx (rank is a property of the place, not of the sampled prefix), so it
    # must be identical across modes even while z_ctx itself gets truncated.
    _, emb_t, ctx_t = _towers()
    model = JointModel(
        emb_t,
        ctx_t,
        ordered_latent=OrderedLatent(JOINT, min_rank=1, geom_p=0.99),
        rank_head=RankHead(in_dim=JOINT, hidden_dim=16),
    )
    batch = _batch(16)
    model.eval()
    rank_eval = model(*batch).rank_pred
    model.train()
    torch.manual_seed(2)
    out_t = model(*batch)
    assert out_t.active_rank is not None and out_t.active_rank < JOINT
    assert torch.allclose(out_t.rank_pred, rank_eval, atol=1e-6)


# ---------------------------------------------------------------------------
# WS2a: spread proxy + ranking losses
# ---------------------------------------------------------------------------
def _mdn_params(means: torch.Tensor, scale: float) -> MDNParams:
    B, K, _ = means.shape
    tril = torch.eye(2).expand(B, K, 2, 2) * scale
    return MDNParams(logits=torch.zeros(B, K), means=means, scale_tril=tril)


def test_mdn_spread_proxy_orders_wide_vs_narrow():
    means = torch.zeros(4, 1, 2)
    narrow = mdn_spread_proxy(_mdn_params(means, 0.1))
    wide = mdn_spread_proxy(_mdn_params(means, 10.0))
    assert narrow.shape == (4,)
    assert torch.all(wide > narrow)


def test_mdn_spread_proxy_sees_between_component_dispersion():
    # Two tight components far apart must read as more spread than co-located.
    apart = torch.tensor([[[-5.0, 0.0], [5.0, 0.0]]]).expand(3, 2, 2)
    together = torch.zeros(3, 2, 2)
    s_apart = mdn_spread_proxy(_mdn_params(apart, 0.1))
    s_together = mdn_spread_proxy(_mdn_params(together, 0.1))
    assert torch.all(s_apart > s_together)


def test_pairwise_rank_loss_direction_and_skips():
    torch.manual_seed(0)
    t = torch.arange(64, dtype=torch.float32)
    aligned = pairwise_rank_loss(t.clone(), t, n_pairs=2048)
    anti = pairwise_rank_loss(-t, t, n_pairs=2048)
    assert aligned is not None and anti is not None
    assert aligned.item() < anti.item()
    # < 2 valid rows -> None
    mask = torch.zeros(64)
    mask[0] = 1.0
    assert pairwise_rank_loss(t, t, mask) is None
    # all-equal targets -> every gap dropped -> None
    assert pairwise_rank_loss(t, torch.ones(64)) is None


def test_adaptive_sigma_scale_monotone_and_masked():
    loc = torch.arange(8, dtype=torch.float32)
    scale = adaptive_sigma_scale(loc, None, strength=1.0)
    # Most localizable -> tightest kernel; least -> widest.
    assert scale[7] < 1.0 < scale[0]
    assert torch.allclose(scale[7], torch.tensor(2.0 ** -0.5))
    assert torch.allclose(scale[0], torch.tensor(2.0 ** 0.5))
    # Masked rows keep the plain kernel.
    mask = torch.ones(8)
    mask[3] = 0.0
    scale_m = adaptive_sigma_scale(loc, mask, strength=1.0)
    assert scale_m[3] == 1.0
    # strength 0 is the identity.
    assert torch.all(adaptive_sigma_scale(loc, None, strength=0.0) == 1.0)


def test_gaussian_geo_target_row_scale_keeps_row_stochastic():
    torch.manual_seed(0)
    coords = torch.rand(16, 2)
    base = gaussian_geo_target(coords, 0.1)
    assert torch.allclose(base.sum(dim=-1), torch.ones(16), atol=1e-5)
    row_scale = torch.ones(16)
    row_scale[0] = 0.25  # 4x tighter kernel for row 0
    scaled = gaussian_geo_target(coords, 0.1, row_scale)
    assert torch.allclose(scaled.sum(dim=-1), torch.ones(16), atol=1e-5)

    def _entropy(p):
        return -(p.clamp_min(1e-12).log() * p).sum(dim=-1)

    assert _entropy(scaled[0]) < _entropy(base[0])  # tighter => lower entropy
    assert torch.allclose(scaled[1:], base[1:], atol=1e-6)  # others untouched


# ---------------------------------------------------------------------------
# WS2b: edge preservation
# ---------------------------------------------------------------------------
def test_edge_preservation_loss_basic_and_skips():
    torch.manual_seed(0)
    B = 8
    coords = torch.stack(
        [torch.arange(B, dtype=torch.float32) * 100.0, torch.zeros(B)], dim=-1
    )  # a 100 m-spaced line: C(8,2)=28 pairs, all <= 700 m
    z = torch.randn(B, JOINT)
    z = z / z.norm(dim=-1, keepdim=True)
    grad = torch.rand(B)
    loss = edge_preservation_loss(z, coords, grad, None, max_dist_m=2000.0)
    assert loss is not None
    assert torch.isfinite(loss)
    assert 0.0 <= loss.item() <= 2.0  # 1 - Pearson r

    # Too few nearby pairs -> None.
    far = torch.tensor([[0.0, 0.0], [1e6, 0.0]])
    assert edge_preservation_loss(z[:2], far, grad[:2], None) is None
    # Constant z -> zero-variance speed -> None (guarded denominator).
    z_const = z[:1].expand(B, JOINT)
    assert edge_preservation_loss(z_const, coords, grad, None) is None
    # Mask everything -> None.
    assert edge_preservation_loss(z, coords, grad, torch.zeros(B)) is None


# ---------------------------------------------------------------------------
# WS1: rank supervision
# ---------------------------------------------------------------------------
def test_rank_supervision_loss():
    pred = torch.tensor([4.0, 11.0, 21.0])
    perfect = rank_supervision_loss(pred, pred.clone())
    assert perfect is not None and perfect.item() == pytest.approx(0.0, abs=1e-7)
    off = rank_supervision_loss(pred, pred + 30.0)
    assert off.item() > perfect.item()
    assert rank_supervision_loss(pred, pred, torch.zeros(3)) is None


# ---------------------------------------------------------------------------
# JointLoss end-to-end
# ---------------------------------------------------------------------------
def _ws4_model():
    _, emb_t, ctx_t = _towers()
    return JointModel(
        emb_t,
        ctx_t,
        density_head=MDNHead(in_dim=JOINT, n_components=4, hidden_dim=16),
        ordered_latent=OrderedLatent(JOINT, min_rank=4, geom_p=0.2),
        rank_head=RankHead(in_dim=JOINT, hidden_dim=16),
    )


def _aux(B: int):
    torch.manual_seed(3)
    aux = {
        "localizability": torch.rand(B),
        "gradient": torch.rand(B),
        "local_id": 5.0 + 10.0 * torch.rand(B),
    }
    masks = {k: torch.ones(B) for k in aux}
    return aux, masks


def test_joint_loss_ws4_terms_end_to_end():
    B = 16
    model = _ws4_model()
    model.train()
    loss_fn = JointLoss(
        JointLossConfig(
            geo_sigma_m=200.0,  # metres, on coords_lv95 (metric kernel, audit #2)
            cluster_ce_weight=0.0,
            density_weight=1.0,
            spread_weight=0.1,
            edge_weight=0.1,
            rank_weight=0.1,
            adaptive_geo_sigma=True,
        )
    )
    batch = _batch(B)
    aux, masks = _aux(B)
    coords_lv95 = torch.rand(B, 2) * 500.0  # everything within ~700 m
    torch.manual_seed(4)
    out = model(*batch)
    lo = loss_fn(
        out,
        coords=batch[1],
        cluster_labels=torch.zeros(B, dtype=torch.long),
        aux=aux,
        aux_masks=masks,
        coords_lv95=coords_lv95,
    )
    assert torch.isfinite(lo.total)
    assert lo.density_spread is not None and torch.isfinite(lo.density_spread)
    assert lo.edge_preservation is not None and torch.isfinite(lo.edge_preservation)
    assert lo.rank_sup is not None and torch.isfinite(lo.rank_sup)
    lo.total.backward()
    rank_grads = [p.grad for p in model.rank_head.parameters()]
    assert all(g is not None for g in rank_grads)
    assert any(g.abs().sum() > 0 for g in rank_grads)


def test_joint_loss_default_config_ignores_aux():
    B = 12
    _, emb_t, ctx_t = _towers()
    model = JointModel(emb_t, ctx_t, density_head=MDNHead(JOINT, n_components=4))
    model.eval()
    loss_fn = JointLoss(JointLossConfig(geo_sigma_m=200.0, cluster_ce_weight=0.0))
    batch = _batch(B)
    aux, masks = _aux(B)
    coords_lv95 = torch.rand(B, 2) * 500.0
    with torch.no_grad():
        out = model(*batch)
        lo_with = loss_fn(
            out,
            coords=batch[1],
            aux=aux,
            aux_masks=masks,
            coords_lv95=coords_lv95,
        )
        lo_without = loss_fn(out, coords=batch[1], coords_lv95=coords_lv95)
    assert lo_with.density_spread is None
    assert lo_with.edge_preservation is None
    assert lo_with.rank_sup is None
    assert torch.equal(lo_with.total, lo_without.total)


# ---------------------------------------------------------------------------
# Collate plumbing
# ---------------------------------------------------------------------------
def _item(i: int, with_aux: bool):
    item = {
        "global_index": i,
        "embedding": torch.randn(8),
        "coords": torch.zeros(2),
        "coords_lv95": torch.zeros(2),
        "cluster_id": 0,
        "nums": {},
        "num_masks": {},
        "cats": {},
        "nuisances": {},
        "hash_cats": {},
    }
    if with_aux:
        item["aux"] = {"localizability": float(i)}
        item["aux_masks"] = {"localizability": 1.0}
    return item


def test_collate_aux_plumbing():
    out = collate_fn([_item(0, True), _item(1, True)])
    assert out["aux"]["localizability"].shape == (2,)
    assert out["aux"]["localizability"].dtype == torch.float32
    assert out["aux_masks"]["localizability"].tolist() == [1.0, 1.0]
    # Without aux requested, the batch dict is byte-identical to the legacy one.
    legacy = collate_fn([_item(0, False), _item(1, False)])
    assert "aux" not in legacy and "aux_masks" not in legacy


# ---------------------------------------------------------------------------
# Gates: F8 alignment, provenance, §6.3 field
# ---------------------------------------------------------------------------
def test_alignment_gate_raises_without_marker(monkeypatch, tmp_path):
    from bidirectional_model import data

    monkeypatch.delenv("BIDIR_SKIP_ALIGNMENT_GATE", raising=False)
    monkeypatch.setattr(data.gp_config, "VARIANT", "7b")
    monkeypatch.setattr(data, "ALIGNMENT_MARKER_PATH", str(tmp_path / "missing.marker"))
    with pytest.raises(RuntimeError, match="META_ALIGNMENT_REPAIRED"):
        data.require_alignment_repair()
    # Escape hatch (forensics only) and the synthetic variant are exempt.
    monkeypatch.setenv("BIDIR_SKIP_ALIGNMENT_GATE", "1")
    data.require_alignment_repair()
    monkeypatch.delenv("BIDIR_SKIP_ALIGNMENT_GATE")
    monkeypatch.setattr(data.gp_config, "VARIANT", "synthetic")
    data.require_alignment_repair()


def test_provenance_stamp_roundtrip_and_refusals(tmp_path):
    from bidirectional_model import data

    spec = coords_only_feature_spec()
    path = str(tmp_path / "provenance.json")
    # No stamp => pre-F8 by definition => refused.
    with pytest.raises(RuntimeError, match="predate"):
        data.check_artifact_provenance(spec, path=path)
    # Fresh stamp round-trips.
    data.write_artifact_provenance(spec, path=path)
    data.check_artifact_provenance(spec, path=path)
    # A different spec's field lists are refused.
    with pytest.raises(RuntimeError, match="spec"):
        data.check_artifact_provenance(default_feature_spec(), path=path)
    # Tampered variant is refused.
    with open(path) as f:
        stamp = json.load(f)
    stamp["variant"] = "bogus"
    with open(path, "w") as f:
        json.dump(stamp, f)
    with pytest.raises(RuntimeError, match="variant"):
        data.check_artifact_provenance(spec, path=path)


def _field_report(tmp_path, gain: float, frac: float) -> str:
    path = tmp_path / "field_report.json"
    path.write_text(
        json.dumps(
            {
                "spaces": {
                    "joint": {
                        "headline_conditional_minus_prior": {
                            "mean_gain_nats": gain,
                            "frac_queries_positive_gain": frac,
                        }
                    }
                }
            }
        )
    )
    return str(path)


def test_field_gate_paths(tmp_path):
    # Missing report -> refuse to train.
    cfg = TrainConfig(device="cpu", field_report=str(tmp_path / "absent.json"))
    with pytest.raises(RuntimeError, match="no eval_field report"):
        check_field_gate(cfg)
    # Coverage-dominated report -> refuse.
    cfg = dataclasses.replace(cfg, field_report=_field_report(tmp_path, 0.0, 0.2))
    with pytest.raises(RuntimeError, match="NO passing"):
        check_field_gate(cfg)
    # Passing report -> proceed.
    cfg = dataclasses.replace(cfg, field_report=_field_report(tmp_path, 0.5, 0.9))
    check_field_gate(cfg)
    # Explicit bypass (debug only) skips the check entirely.
    cfg = TrainConfig(
        device="cpu",
        field_report=str(tmp_path / "absent.json"),
        allow_unverified_field=True,
    )
    check_field_gate(cfg)


# ---------------------------------------------------------------------------
# TrainConfig plumbing
# ---------------------------------------------------------------------------
def test_required_aux_targets_mapping():
    assert TrainConfig(device="cpu").required_aux_targets() == ()
    assert TrainConfig(device="cpu", spread_weight=0.1).required_aux_targets() == (
        "localizability",
    )
    assert TrainConfig(device="cpu", adaptive_geo_sigma=True).required_aux_targets() == (
        "localizability",
    )
    assert TrainConfig(device="cpu", edge_weight=0.1).required_aux_targets() == (
        "gradient",
    )
    assert TrainConfig(
        device="cpu", use_rank_head=True, rank_weight=0.1
    ).required_aux_targets() == ("local_id",)
    assert TrainConfig(
        device="cpu", spread_weight=0.1, edge_weight=0.1, rank_weight=0.1
    ).required_aux_targets() == ("localizability", "gradient", "local_id")


def test_resolve_n_clusters_skips_without_head():
    cfg = TrainConfig(device="cpu", use_cluster_head=False, n_clusters=None)
    # Must return without touching the label file (which may not exist here).
    assert resolve_n_clusters(cfg) is cfg


def test_build_model_head_demotion_and_validation():
    cfg = TrainConfig(
        device="cpu",
        embedding_dim=64,
        joint_dim=JOINT,
        embedding_hidden=(32,),
        context_hidden=(32,),
        use_density_head=False,
        use_cluster_head=False,
    )
    spec = coords_only_feature_spec()
    model = build_model(cfg, spec)
    assert model.head is None
    assert model.rank_head is None and model.ordered_latent is None
    # With the head on, an unresolved K must fail loudly.
    cfg_on = dataclasses.replace(cfg, use_cluster_head=True, n_clusters=None)
    with pytest.raises(ValueError, match="n_clusters"):
        build_model(cfg_on, spec)
    # WS4 flags build the modules.
    cfg_ws4 = dataclasses.replace(
        cfg, ordered_latent=True, use_rank_head=True, rank_head_hidden=16
    )
    model = build_model(cfg_ws4, spec)
    assert model.ordered_latent is not None and model.rank_head is not None


# ---------------------------------------------------------------------------
# Checkpoint round-trips (incl. pre-WS4 configs)
# ---------------------------------------------------------------------------
def _small_cfg(**overrides) -> TrainConfig:
    return TrainConfig(
        device="cpu",
        embedding_dim=64,
        joint_dim=JOINT,
        embedding_hidden=(32,),
        context_hidden=(32,),
        n_clusters=5,
        use_density_head=False,
        **overrides,
    )


def test_checkpoint_roundtrip_pre_ws4_config(tmp_path):
    from bidirectional_model.inference import load_model_from_checkpoint
    from bidirectional_model.train import save_checkpoint

    cfg = _small_cfg()
    spec = coords_only_feature_spec()
    model = build_model(cfg, spec)
    opt = torch.optim.AdamW(model.parameters())
    path = str(tmp_path / "ckpt.pt")
    save_checkpoint(path, model=model, optimizer=opt, step=1, cfg=cfg)

    # Simulate a checkpoint written before WS4: strip the new config keys.
    payload = torch.load(path, weights_only=False)
    for key in (
        "use_cluster_head",
        "ordered_latent",
        "ordered_min_rank",
        "ordered_geom_p",
        "use_rank_head",
        "rank_head_hidden",
        "rank_weight",
        "spread_weight",
        "spread_pairs",
        "edge_weight",
        "edge_max_dist_m",
        "adaptive_geo_sigma",
        "adaptive_geo_strength",
        "field_report",
        "allow_unverified_field",
    ):
        payload["config"].pop(key, None)
    torch.save(payload, path)

    loaded, spec_l, payload_l = load_model_from_checkpoint(path)
    assert loaded.ordered_latent is None and loaded.rank_head is None
    assert not loaded.training
    assert payload_l["step"] == 1
    p0 = next(iter(model.state_dict().values()))
    l0 = next(iter(loaded.state_dict().values()))
    assert torch.equal(p0, l0)


def test_checkpoint_roundtrip_ws4_on(tmp_path):
    from bidirectional_model.inference import load_model_from_checkpoint
    from bidirectional_model.train import save_checkpoint

    cfg = _small_cfg(
        ordered_latent=True,
        ordered_min_rank=4,
        use_rank_head=True,
        rank_head_hidden=16,
        rank_weight=0.1,
    )
    spec = coords_only_feature_spec()
    model = build_model(cfg, spec)
    opt = torch.optim.AdamW(model.parameters())
    path = str(tmp_path / "ckpt_ws4.pt")
    save_checkpoint(path, model=model, optimizer=opt, step=7, cfg=cfg)

    # Main branch: rank head restored with its trained weights.
    loaded, _, _ = load_model_from_checkpoint(path)
    assert loaded.rank_head is not None and loaded.ordered_latent is not None
    want = model.rank_head.net[1].weight
    got = loaded.rank_head.net[1].weight
    assert torch.equal(want, got)

    # Head-swap branch must not drop the trained rank head either.
    loaded_none, _, _ = load_model_from_checkpoint(path, head="none")
    assert loaded_none.rank_head is not None
    assert torch.equal(loaded_none.rank_head.net[1].weight, want)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
