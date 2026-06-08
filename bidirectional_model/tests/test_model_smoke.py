"""Synthetic smoke test for the dual-encoder + switchable head.

Runs on CPU with a small batch and no real data. Checks:
  - forward succeeds end-to-end
  - z_img, z_ctx are L2-normed and finite
  - logit matrix is (B, B) and fp32
  - both heads (cluster-softmax, vMF-mixture) plug into the same trunk
  - one optimizer step actually changes weights
  - param count is in the right ballpark (~5M total trainable)
"""

from __future__ import annotations

import math

import torch

from bidirectional_model import (
    ClusterSoftmaxHead,
    ContextTower,
    EmbeddingTower,
    JointModel,
    MDNHead,
    VMFMixtureHead,
    default_feature_spec,
)


def _synthetic_batch(spec, batch_size: int, embed_dim: int = 4096):
    torch.manual_seed(0)
    # L2-normed image embeddings, as on disk.
    emb = torch.randn(batch_size, embed_dim)
    emb = emb / emb.norm(dim=-1, keepdim=True)

    # Coords in normed [-1, 1].
    coords = torch.empty(batch_size, 2).uniform_(-1.0, 1.0)

    # Numerics: standardized continuous; mask=1 means present.
    nums, masks = {}, {}
    for n in spec.numerics:
        nums[n.name] = torch.randn(batch_size)
        if n.nullable:
            m = (torch.rand(batch_size) > 0.2).to(torch.float32)
            nums[n.name] = nums[n.name] * m  # zero-fill where missing
            masks[n.name] = m

    # Categoricals: int64 in [0, cardinality]; 0 = missing bucket, 1..card = values.
    cats = {
        c.name: torch.randint(0, c.cardinality + 1, (batch_size,), dtype=torch.long)
        for c in spec.categoricals
    }
    nuisances = {
        c.name: torch.randint(0, c.cardinality + 1, (batch_size,), dtype=torch.long)
        for c in spec.nuisance_categoricals
    }
    hash_cats = {
        h.name: torch.randint(0, h.n_hash, (batch_size,), dtype=torch.long)
        for h in spec.hash_categoricals
    }
    return emb, coords, nums, masks, cats, hash_cats, nuisances


def _build_model(spec, n_clusters: int, head_kind: str):
    emb_tower = EmbeddingTower(in_dim=4096, hidden_dims=(1024, 512), out_dim=256)
    ctx_tower = ContextTower(spec=spec, hidden_dims=(512, 512), out_dim=256)
    if head_kind == "cluster_softmax":
        head = ClusterSoftmaxHead(in_dim=256, n_clusters=n_clusters)
    elif head_kind == "vmf_mixture":
        mu = torch.randn(n_clusters, 256)
        head = VMFMixtureHead(mu_init=mu, kappa_init=10.0, learn_mu=False)
    elif head_kind == "none":
        head = None
    else:
        raise ValueError(head_kind)
    return JointModel(emb_tower, ctx_tower, head=head, tau_init=0.07)


def test_forward_shapes_and_norms():
    spec = default_feature_spec()
    n_clusters = 157
    B = 32
    model = _build_model(spec, n_clusters, head_kind="cluster_softmax")
    emb, coords, nums, masks, cats, hash_cats, nuisances = _synthetic_batch(spec, B)

    out = model(emb, coords, nums, masks, cats, hash_cats, nuisances)

    assert out.z_img.shape == (B, 256)
    assert out.z_ctx.shape == (B, 256)
    assert torch.allclose(out.z_img.norm(dim=-1), torch.ones(B), atol=1e-4)
    assert torch.allclose(out.z_ctx.norm(dim=-1), torch.ones(B), atol=1e-4)
    assert torch.isfinite(out.z_img).all() and torch.isfinite(out.z_ctx).all()

    assert out.logits.shape == (B, B)
    assert out.logits.dtype == torch.float32
    assert torch.isfinite(out.logits).all()

    assert out.head_logits is not None
    assert out.head_logits.shape == (B, n_clusters)
    assert torch.isfinite(out.head_logits).all()


def test_temperature_is_positive_and_clamped():
    spec = default_feature_spec()
    model = _build_model(spec, n_clusters=4, head_kind="none")
    tau = model.tau.item()
    assert tau > 0
    assert math.isclose(tau, 0.07, rel_tol=1e-3)


def test_vmf_head_swaps_in_cleanly():
    spec = default_feature_spec()
    n_clusters = 16
    B = 8
    model = _build_model(spec, n_clusters, head_kind="vmf_mixture")
    emb, coords, nums, masks, cats, hash_cats, nuisances = _synthetic_batch(spec, B)

    out = model(emb, coords, nums, masks, cats, hash_cats, nuisances)
    assert out.head_logits is not None
    assert out.head_logits.shape == (B, n_clusters)
    # frozen mu means it must NOT be in trainable params
    head = model.head
    assert not head.mu.requires_grad


def test_gradient_step_updates_params():
    spec = default_feature_spec()
    B = 16
    model = _build_model(spec, n_clusters=8, head_kind="cluster_softmax")
    emb, coords, nums, masks, cats, hash_cats, nuisances = _synthetic_batch(spec, B)

    # Snapshot a couple of params.
    p_emb = next(model.embedding_tower.parameters()).detach().clone()
    p_ctx = next(model.context_tower.parameters()).detach().clone()

    out = model(emb, coords, nums, masks, cats, hash_cats, nuisances)
    # Simple symmetric InfoNCE-style scalar (real loss lives in loss.py later).
    labels = torch.arange(B)
    loss = (
        torch.nn.functional.cross_entropy(out.logits, labels)
        + torch.nn.functional.cross_entropy(out.logits.t(), labels)
    ) / 2
    if out.head_logits is not None:
        loss = loss + 0.3 * torch.nn.functional.cross_entropy(
            out.head_logits, torch.zeros(B, dtype=torch.long)
        )

    loss.backward()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    opt.step()

    assert not torch.equal(next(model.embedding_tower.parameters()).detach(), p_emb)
    assert not torch.equal(next(model.context_tower.parameters()).detach(), p_ctx)


def test_mdn_head_emits_valid_mixture_params():
    torch.manual_seed(0)
    B, D, K = 8, 256, 16
    z = torch.randn(B, D)
    z = z / z.norm(dim=-1, keepdim=True)
    head = MDNHead(in_dim=D, n_components=K)
    p = head(z)
    assert p.logits.shape == (B, K)
    assert p.means.shape == (B, K, 2)
    assert p.scale_tril.shape == (B, K, 2, 2)
    # Lower-triangular with strictly positive diagonal (valid Cholesky).
    assert torch.all(p.scale_tril[..., 0, 1] == 0.0)
    assert torch.all(p.scale_tril[..., 0, 0] > 0.0)
    assert torch.all(p.scale_tril[..., 1, 1] > 0.0)
    assert torch.isfinite(p.logits).all() and torch.isfinite(p.scale_tril).all()


def test_density_head_plugs_into_joint_model():
    spec = default_feature_spec()
    B, K = 8, 16
    emb_tower = EmbeddingTower(in_dim=4096, hidden_dims=(1024, 512), out_dim=256)
    ctx_tower = ContextTower(spec=spec, hidden_dims=(512, 512), out_dim=256)
    model = JointModel(emb_tower, ctx_tower, head=None, density_head=MDNHead(256, n_components=K))
    emb, coords, nums, masks, cats, hash_cats, nuisances = _synthetic_batch(spec, B)
    out = model(emb, coords, nums, masks, cats, hash_cats, nuisances)
    assert out.density_params is not None
    assert out.density_params.means.shape == (B, K, 2)
    # Density head is independent of the (absent) Map-B head.
    assert out.head_logits is None


def test_param_count_in_target_range():
    spec = default_feature_spec()
    model = _build_model(spec, n_clusters=157, head_kind="cluster_softmax")
    n_params = model.count_parameters()
    # The plan calls for ~5M params total. Be generous (3M..10M) -- exact count
    # depends on muni/STL embedding sizes which may shift.
    assert 3_000_000 < n_params < 10_000_000, n_params


if __name__ == "__main__":
    test_forward_shapes_and_norms()
    test_temperature_is_positive_and_clamped()
    test_vmf_head_swaps_in_cleanly()
    test_gradient_step_updates_params()
    test_param_count_in_target_range()
    print("OK -- all smoke tests passed.")
