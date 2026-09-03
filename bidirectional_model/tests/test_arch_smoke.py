"""Smoke tests for the ARCHITECTURE channel (2026-07-06). CPU-only, synthetic.

The buildings twin of the texture stack: "arch" aux target (geodata building
attributes, gwr<=50 m mask, z-scored), arch head on JointModel (same generic
TextureHead module), loss term + defaults-off identity, config plumbing, and
the extract_varch class-id selector.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from bidirectional_model import (
    ContextTower,
    EmbeddingTower,
    JointLoss,
    JointLossConfig,
    JointModel,
    TextureHead,
    coords_only_feature_spec,
)

JOINT = 32
K_ARCH = 4


def _towers():
    spec = coords_only_feature_spec()
    emb = EmbeddingTower(in_dim=64, hidden_dims=(32,), out_dim=JOINT)
    ctx = ContextTower(spec=spec, hidden_dims=(32,), out_dim=JOINT)
    return emb, ctx


def _batch(B: int):
    torch.manual_seed(0)
    emb = torch.randn(B, 64)
    emb = emb / emb.norm(dim=-1, keepdim=True)
    coords = torch.empty(B, 2).uniform_(-1.0, 1.0)
    return emb, coords, {}, {}, {}, {}, {}


# ---------------------------------------------------------------------------
# aux loader: mask semantics + standardization
# ---------------------------------------------------------------------------
def test_arch_aux_loader_mask_and_standardization(monkeypatch, tmp_path):
    from bidirectional_model import data

    n = 400
    rng = np.random.default_rng(0)
    year = rng.uniform(1850, 2025, n)
    year[0] = 1700.0          # out of range -> masked
    year[1] = np.nan          # missing -> masked
    gwr = rng.uniform(0, 40, n)
    gwr[2] = 500.0            # too far from a building -> masked
    d100 = rng.uniform(1, 40, n)
    d100[3] = 0.0             # density < 1 -> masked
    df = pd.DataFrame(
        {
            "global_index": np.arange(n),
            "nearest_gwr_distance_m": gwr,
            "nearest_building_year": year,
            "building_density_100m": d100,
            "building_density_250m": rng.uniform(1, 80, n),
            "nearest_building_area_m2": rng.uniform(40, 900, n),
        }
    )
    path = tmp_path / "geo.parquet"
    df.to_parquet(path, index=False)
    monkeypatch.setattr(data, "GEODATA_PATH", str(path))

    out = data.load_aux_targets(["arch"], n_expected=n)["arch"]
    assert out.shape == (n, K_ARCH) and out.dtype == np.float32
    defined = np.isfinite(out).all(axis=1)
    assert not defined[0] and not defined[1] and not defined[2] and not defined[3]
    assert defined[4:].mean() > 0.9
    # z-scored over defined rows
    assert np.allclose(out[defined].mean(axis=0), 0.0, atol=1e-5)
    assert np.allclose(out[defined].std(axis=0), 1.0, atol=1e-4)

    # unordered geodata is refused (positional-load guard)
    shuffled = df.sample(frac=1.0, random_state=1).reset_index(drop=True)
    bad = tmp_path / "geo_bad.parquet"
    shuffled.to_parquet(bad, index=False)
    monkeypatch.setattr(data, "GEODATA_PATH", str(bad))
    with pytest.raises(ValueError, match="global_index-ordered"):
        data.load_aux_targets(["arch"], n_expected=n)


# ---------------------------------------------------------------------------
# head + loss plumbing (mirror of the texture-head contract)
# ---------------------------------------------------------------------------
def test_arch_head_end_to_end_and_weight0_identity():
    B = 12
    emb_t, ctx_t = _towers()
    model = JointModel(emb_t, ctx_t, arch_head=TextureHead(JOINT, K_ARCH, hidden_dim=16))
    model.train()
    batch = _batch(B)
    out = model(*batch)
    assert out.arch_pred is not None and out.arch_pred.shape == (B, K_ARCH)
    assert out.texture_pred is None  # heads are independent

    aux = {"arch": torch.randn(B, K_ARCH)}
    masks = {"arch": torch.ones(B)}
    coords_lv95 = batch[1] * 10_000.0
    on = JointLoss(JointLossConfig(geo_sigma_m=2_500.0, cluster_ce_weight=0.0, arch_weight=0.5))(
        out, coords=batch[1], aux=aux, aux_masks=masks, coords_lv95=coords_lv95
    )
    assert on.arch is not None and torch.isfinite(on.arch)
    on.total.backward()
    grads = [p.grad for p in model.arch_head.parameters()]
    assert all(g is not None for g in grads) and any(g.abs().sum() > 0 for g in grads)

    # weight 0 => aux ignored, total byte-identical
    model.eval()
    with torch.no_grad():
        out2 = model(*batch)
        cfg0 = JointLossConfig(geo_sigma_m=2_500.0, cluster_ce_weight=0.0)  # arch_weight 0
        lo_with = JointLoss(cfg0)(out2, coords=batch[1], aux=aux, aux_masks=masks,
                                  coords_lv95=coords_lv95)
        lo_without = JointLoss(cfg0)(out2, coords=batch[1], coords_lv95=coords_lv95)
    assert lo_with.arch is None
    assert torch.equal(lo_with.total, lo_without.total)


def test_train_config_arch_plumbing():
    from bidirectional_model.train import TrainConfig, build_model

    cfg = TrainConfig(
        device="cpu", embedding_dim=64, joint_dim=JOINT,
        embedding_hidden=(32,), context_hidden=(32,),
        use_cluster_head=False, use_density_head=False,
        use_arch_head=True, arch_weight=0.3, arch_axes=K_ARCH, arch_hidden=16,
    )
    assert cfg.required_aux_targets() == ("arch",)
    model = build_model(cfg, coords_only_feature_spec())
    assert model.arch_head is not None
    assert model.arch_head.n_axes == K_ARCH
    # OFF by default: no head, no aux requirement
    cfg_off = TrainConfig(device="cpu", use_cluster_head=False, use_density_head=False)
    assert cfg_off.required_aux_targets() == ()


# ---------------------------------------------------------------------------
# extract_varch class-id selection
# ---------------------------------------------------------------------------
def test_arch_class_ids_selects_buildings_not_bridges():
    from bidirectional_model.extract_varch import arch_class_ids

    class FakeCfg:
        id2label = {
            1: "construction--structure--building",
            2: "nature--vegetation",
            3: "construction--barrier--wall",
            4: "construction--structure--bridge",
            5: "construction--structure--tunnel",
        }

    assert arch_class_ids(FakeCfg) == {1}
    assert arch_class_ids(FakeCfg, include_walls=True) == {1, 3}


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
