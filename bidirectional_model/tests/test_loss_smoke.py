"""Synthetic smoke tests for the joint-model loss.

CPU-only, small batches. Each test pins down one property that we'd want to
defend in a paper or a code review:

- ``test_gaussian_target_is_row_stochastic_and_diag_dominant``
  T sums to 1 per row and T[i, i] >= T[i, j] for j != i, for any sigma > 0.

- ``test_soft_targets_collapse_to_identity_as_sigma_shrinks``
  As sigma -> 0, the kernel target approaches the identity matrix and the
  soft InfoNCE matches hard InfoNCE.

- ``test_symmetric_info_nce_matches_clip_formula_on_identity``
  Hard-target path equals the canonical CLIP loss
  ``0.5 * (CE(logits, arange) + CE(logits.T, arange))`` exactly.

- ``test_joint_loss_runs_under_both_heads``
  JointLoss composes cleanly with both ClusterSoftmaxHead and VMFMixtureHead,
  and one optimizer step actually moves parameters.

- ``test_cluster_ce_ignores_masked_labels``
  Long-tail samples flagged with ignore_index do not contribute; if every
  label is ignored, cluster_ce is None and the total loss is finite.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from bidirectional_model import (
    ClusterSoftmaxHead,
    ContextTower,
    EmbeddingTower,
    JointLoss,
    JointLossConfig,
    JointModel,
    MDNHead,
    VMFMixtureHead,
    default_feature_spec,
    gaussian_geo_target,
    mdn_log_prob,
    mdn_nll,
    symmetric_info_nce,
)


def _synthetic_batch(spec, batch_size: int, embed_dim: int = 4096, seed: int = 0):
    torch.manual_seed(seed)
    emb = torch.randn(batch_size, embed_dim)
    emb = emb / emb.norm(dim=-1, keepdim=True)
    coords = torch.empty(batch_size, 2).uniform_(-1.0, 1.0)
    nums, masks = {}, {}
    for n in spec.numerics:
        nums[n.name] = torch.randn(batch_size)
        if n.nullable:
            m = (torch.rand(batch_size) > 0.2).to(torch.float32)
            nums[n.name] = nums[n.name] * m
            masks[n.name] = m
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
    else:
        raise ValueError(head_kind)
    return JointModel(emb_tower, ctx_tower, head=head, tau_init=0.07)


# ---------------------------------------------------------------------------
def test_gaussian_target_is_row_stochastic_and_diag_dominant():
    torch.manual_seed(0)
    B = 16
    coords = torch.empty(B, 2).uniform_(-1.0, 1.0)
    for sigma in (1e-3, 1e-2, 0.1, 1.0):
        T = gaussian_geo_target(coords, sigma=sigma)
        assert T.shape == (B, B)
        # Row-stochastic.
        row_sums = T.sum(dim=-1)
        assert torch.allclose(row_sums, torch.ones(B), atol=1e-5), (sigma, row_sums)
        # Diagonal-dominant (per-row).
        diag = T.diag()
        off_max = (T - torch.diag(diag)).max(dim=-1).values
        assert torch.all(diag + 1e-7 >= off_max), (sigma, (diag - off_max).min())
        # Finite, non-negative.
        assert torch.isfinite(T).all()
        assert (T >= 0).all()


def test_soft_targets_collapse_to_identity_as_sigma_shrinks():
    torch.manual_seed(0)
    B = 12
    coords = torch.empty(B, 2).uniform_(-1.0, 1.0)
    T = gaussian_geo_target(coords, sigma=1e-6)
    eye = torch.eye(B)
    assert torch.allclose(T, eye, atol=1e-5)

    logits = torch.randn(B, B) * 5.0
    soft_total, _, _, ent = symmetric_info_nce(logits, coords=coords, geo_sigma=1e-6)
    hard_total, _, _, hard_ent = symmetric_info_nce(logits, coords=None, geo_sigma=None)
    assert torch.allclose(soft_total, hard_total, atol=1e-4)
    assert torch.allclose(hard_ent, torch.zeros(()), atol=1e-7)
    # Soft entropy at sigma->0 is essentially zero too.
    assert ent.item() < 1e-3


def test_symmetric_info_nce_matches_clip_formula_on_identity():
    torch.manual_seed(0)
    B = 32
    logits = torch.randn(B, B) * 3.0
    total, loss_a, loss_b, ent = symmetric_info_nce(logits, coords=None, geo_sigma=None)
    labels = torch.arange(B)
    expected_a = F.cross_entropy(logits, labels)
    expected_b = F.cross_entropy(logits.t(), labels)
    expected_total = 0.5 * (expected_a + expected_b)
    assert torch.allclose(loss_a, expected_a, atol=1e-6)
    assert torch.allclose(loss_b, expected_b, atol=1e-6)
    assert torch.allclose(total, expected_total, atol=1e-6)
    assert ent.item() == 0.0


def test_joint_loss_runs_under_both_heads():
    spec = default_feature_spec()
    B = 16
    n_clusters = 24
    for head_kind in ("cluster_softmax", "vmf_mixture"):
        model = _build_model(spec, n_clusters, head_kind=head_kind)
        emb, coords, nums, masks, cats, hash_cats, nuisances = _synthetic_batch(spec, B)

        out = model(emb, coords, nums, masks, cats, hash_cats, nuisances)
        cluster_labels = torch.randint(0, n_clusters, (B,))

        # The geo kernel is metric now (metres from coords_lv95, audit #2);
        # scale the synthetic normed coords to LV95-like metres for the kernel.
        loss_fn = JointLoss(JointLossConfig(geo_sigma_m=12_500.0))
        result = loss_fn(
            out, coords=coords, cluster_labels=cluster_labels,
            coords_lv95=coords * 50_000.0,
        )

        assert torch.isfinite(result.total)
        assert torch.isfinite(result.info_nce)
        assert result.cluster_ce is not None and torch.isfinite(result.cluster_ce)
        assert result.used_soft_targets is True
        assert result.target_entropy.item() > 0.0  # non-trivial soft target

        # One optimizer step should change params.
        p_before = next(model.embedding_tower.parameters()).detach().clone()
        result.total.backward()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        opt.step()
        assert not torch.equal(next(model.embedding_tower.parameters()).detach(), p_before)


def test_cluster_ce_ignores_masked_labels():
    spec = default_feature_spec()
    B = 8
    n_clusters = 6
    model = _build_model(spec, n_clusters, head_kind="cluster_softmax")
    emb, coords, nums, masks, cats, hash_cats, nuisances = _synthetic_batch(spec, B)
    out = model(emb, coords, nums, masks, cats, hash_cats, nuisances)

    # Mix of valid and ignored labels.
    labels = torch.tensor([0, 1, -100, 2, -100, -100, 3, -100])
    loss_fn = JointLoss(JointLossConfig(geo_sigma_m=None))
    result = loss_fn(out, coords=coords, cluster_labels=labels)
    assert result.cluster_ce is not None and torch.isfinite(result.cluster_ce)

    # All-ignored: cluster_ce short-circuits to None; total = info_nce only.
    labels_all_ignored = torch.full((B,), -100, dtype=torch.long)
    result_all = loss_fn(out, coords=coords, cluster_labels=labels_all_ignored)
    assert result_all.cluster_ce is None
    assert torch.isfinite(result_all.total)
    assert torch.allclose(result_all.total, result_all.info_nce)


def test_mdn_log_prob_integrates_to_one_on_a_grid():
    """A known centered Gaussian must integrate to ~1 over a grid that covers it."""
    from bidirectional_model.model import MDNParams

    g = torch.linspace(-1.0, 1.0, 400)
    gx, gy = torch.meshgrid(g, g, indexing="ij")
    grid = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=1)
    G = grid.shape[0]
    # Single component, mean 0, isotropic scale 0.12 -> ~±8 sigma inside [-1, 1].
    params = MDNParams(
        logits=torch.zeros(G, 1),
        means=torch.zeros(G, 1, 2),
        scale_tril=torch.eye(2).mul(0.12).reshape(1, 1, 2, 2).expand(G, 1, 2, 2),
    )
    logp = mdn_log_prob(params, grid)
    cell = (2.0 / 399) ** 2
    integral = torch.exp(logp).sum().item() * cell
    assert 0.97 < integral < 1.03, integral


def test_mdn_nll_is_differentiable_and_minimizes_in_param_space():
    """Optimize the mixture params directly toward a target; NLL must fall sharply.

    This isolates the loss (closed-form GMM NLL) from the MLP that produces the
    params, so it is a clean, fast test of differentiability + correctness:
    pulling a component's mean onto the target and shrinking its scale drives the
    NLL down monotonically. Tiny 2-D tensors -> microsecond steps.
    """
    from bidirectional_model.model import MDNParams

    torch.manual_seed(0)
    B, K = 8, 4
    target = torch.full((B, 2), 0.3)
    logits = torch.zeros(B, K, requires_grad=True)
    means = torch.randn(B, K, 2).mul(0.1).requires_grad_(True)
    # parameterize scale via a free diag in log-space so it stays positive
    log_diag = torch.zeros(B, K, 2, requires_grad=True)
    opt = torch.optim.Adam([logits, means, log_diag], lr=5e-2)

    def _params():
        tril = torch.zeros(B, K, 2, 2)
        d = log_diag.exp() + 1e-3
        tril = tril.clone()
        tril[..., 0, 0] = d[..., 0]
        tril[..., 1, 1] = d[..., 1]
        return MDNParams(logits=logits, means=means, scale_tril=tril)

    first = last = None
    for step in range(120):
        opt.zero_grad()
        nll = mdn_nll(_params(), target)
        nll.backward()
        assert means.grad is not None and torch.isfinite(means.grad).all()
        opt.step()
        if step == 0:
            first = nll.item()
        last = nll.item()
    assert math.isfinite(last)
    assert last < first - 1.0, (first, last)


def test_mdn_nll_gradients_reach_the_head_params():
    """One backward through MDNHead must produce finite, non-trivial gradients."""
    torch.manual_seed(0)
    B, D = 8, 32
    z = torch.randn(B, D)
    z = z / z.norm(dim=-1, keepdim=True)
    target = torch.empty(B, 2).uniform_(-0.5, 0.5)
    head = MDNHead(in_dim=D, n_components=8)
    nll = mdn_nll(head(z), target)
    nll.backward()
    grads = [p.grad for p in head.parameters() if p.grad is not None]
    assert grads, "no gradients reached the head"
    assert all(torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)


def test_joint_loss_adds_density_term_only_when_weighted():
    spec = default_feature_spec()
    B, K = 12, 8
    emb_tower = EmbeddingTower(in_dim=4096, hidden_dims=(1024, 512), out_dim=256)
    ctx_tower = ContextTower(spec=spec, hidden_dims=(512, 512), out_dim=256)
    model = JointModel(
        emb_tower, ctx_tower,
        head=ClusterSoftmaxHead(256, n_clusters=K),
        density_head=MDNHead(256, n_components=8),
    )
    emb, coords, nums, masks, cats, hash_cats, nuisances = _synthetic_batch(spec, B)
    out = model(emb, coords, nums, masks, cats, hash_cats, nuisances)
    labels = torch.randint(0, K, (B,))

    # density_weight=0: density term is computed-but-excluded (None reported).
    off = JointLoss(JointLossConfig(geo_sigma_m=None, density_weight=0.0))(
        out, coords=coords, cluster_labels=labels
    )
    assert off.density_nll is None

    # density_weight>0: term is present, finite, and lifts the total.
    on = JointLoss(JointLossConfig(geo_sigma_m=None, density_weight=1.0))(
        out, coords=coords, cluster_labels=labels
    )
    assert on.density_nll is not None and torch.isfinite(on.density_nll)
    expected = on.info_nce + 0.3 * on.cluster_ce + 1.0 * on.density_nll
    assert torch.allclose(on.total, expected, atol=1e-5)


if __name__ == "__main__":
    test_gaussian_target_is_row_stochastic_and_diag_dominant()
    test_soft_targets_collapse_to_identity_as_sigma_shrinks()
    test_symmetric_info_nce_matches_clip_formula_on_identity()
    test_joint_loss_runs_under_both_heads()
    test_cluster_ce_ignores_masked_labels()
    test_mdn_log_prob_integrates_to_one_on_a_grid()
    test_mdn_nll_is_differentiable_and_minimizes_in_param_space()
    test_mdn_nll_gradients_reach_the_head_params()
    test_joint_loss_adds_density_term_only_when_weighted()
    print("OK -- all loss smoke tests passed.")
