"""Synthetic smoke tests for the partition-ensemble training paradigm
(overview.md sec.6.7: co-association contrastive + stability/boundary-ness).

CPU-only, tiny tensors, no data load. Each test pins one property:

- ``test_coassociation_matrix_matches_hand_computation``
  C[i, j] is the weighted fraction of partitions where i, j co-cluster, among
  jointly-valid partitions; the diagonal is 1.

- ``test_coassociation_ignores_negative_labels``
  Negative ids (HDBSCAN noise / ignore) are excluded from numerator AND
  denominator, so they never spuriously co-cluster.

- ``test_load_partition_ensemble_aligns_and_weights``
  Stacks aligned npy files into (N, P) int16 with per-file weights; rejects
  misaligned lengths.

- ``test_coassoc_loss_runs_and_drops_empty_rows``
  The contrastive term is finite, differentiable, and ignores rows with no
  off-diagonal co-association mass.

- ``test_stability_target_core_vs_boundary``
  Core points (high co-association with cluster-mates) score above boundary
  points; singletons / ignored labels are masked out.

- ``test_joint_loss_adds_ensemble_terms_only_when_weighted``
  coassoc/stability enter the total iff their weights > 0 and inputs are present.
"""

from __future__ import annotations

import os
import tempfile

import numpy as np
import torch

from bidirectional_model import (
    ClusterSoftmaxHead,
    ContextTower,
    EmbeddingTower,
    JointLoss,
    JointLossConfig,
    JointModel,
    MDNHead,
    StabilityHead,
    coassociation_contrastive_loss,
    coassociation_matrix,
    default_feature_spec,
    load_partition_ensemble,
    stability_bce,
    stability_target,
)
from bidirectional_model.tests.test_loss_smoke import _synthetic_batch


# ---------------------------------------------------------------------------
def test_coassociation_matrix_matches_hand_computation():
    # 3 points, 2 partitions.
    labels = torch.tensor([[0, 1], [0, 2], [1, 1]])
    C = coassociation_matrix(labels, torch.ones(2))
    # (0,1): co-cluster in p0 only -> 1/2; (0,2): in p1 only -> 1/2; (1,2): never -> 0.
    assert abs(C[0, 1].item() - 0.5) < 1e-6
    assert abs(C[0, 2].item() - 0.5) < 1e-6
    assert abs(C[1, 2].item() - 0.0) < 1e-6
    assert torch.allclose(C.diag(), torch.ones(3))
    assert torch.allclose(C, C.t())  # symmetric

    # Weighting p1 twice as much shifts the graded pairs.
    Cw = coassociation_matrix(labels, torch.tensor([1.0, 2.0]))
    assert abs(Cw[0, 1].item() - (1.0 / 3.0)) < 1e-6  # p0 weight 1 of total 3
    assert abs(Cw[0, 2].item() - (2.0 / 3.0)) < 1e-6  # p1 weight 2 of total 3


def test_coassociation_ignores_negative_labels():
    # Row 0 is noise (-1) in partition 0; that partition must not count for any
    # pair involving row 0.
    labels = torch.tensor([[-1, 1], [0, 1]])
    C = coassociation_matrix(labels, torch.ones(2))
    # Only partition 1 is jointly valid for (0,1), and they match there -> 1.0.
    assert abs(C[0, 1].item() - 1.0) < 1e-6


def test_load_partition_ensemble_aligns_and_weights():
    with tempfile.TemporaryDirectory() as d:
        a = os.path.join(d, "leiden_native4096_k100_snn_jaccard_res100_seed0.npy")
        b = os.path.join(d, "leiden_pca256_k100_snn_jaccard_res100_seed0.npy")
        np.save(a, np.array([0, 0, 1, 2], dtype=np.int32))
        np.save(b, np.array([0, 1, 1, 2], dtype=np.int32))
        ens = load_partition_ensemble(paths=[a, b])
        assert ens.labels.shape == (4, 2)
        # int32 since 2026-07-06: the native4096 mutual-graph runs have >56k
        # communities, which overflowed the original int16.
        assert ens.labels.dtype == np.int32
        # native run weighted 1.0, pca baseline 0.25 (default).
        w = dict(zip(ens.names, ens.weights))
        assert abs(w[os.path.basename(a)] - 1.0) < 1e-6
        assert abs(w[os.path.basename(b)] - 0.25) < 1e-6

        # Misaligned length is rejected.
        c = os.path.join(d, "leiden_pca512_k100_snn_jaccard_res100_seed0.npy")
        np.save(c, np.array([0, 1, 2], dtype=np.int32))
        try:
            load_partition_ensemble(paths=[a, c])
            assert False, "expected misalignment to raise"
        except ValueError:
            pass


def test_coassoc_loss_runs_and_drops_empty_rows():
    torch.manual_seed(0)
    B, D = 8, 16
    z = torch.randn(B, D, requires_grad=True)
    z_n = torch.nn.functional.normalize(z, dim=-1)
    # Two cluster blocks + one isolated point (row B-1 co-clusters with nobody).
    C = torch.zeros(B, B)
    C[:4, :4] = 1.0
    C[4:7, 4:7] = 1.0
    C.fill_diagonal_(1.0)
    loss = coassociation_contrastive_loss(z_n, C, tau=0.2)
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()

    # All-zero off-diagonal target -> no positives anywhere -> None.
    eye = torch.eye(B)
    assert coassociation_contrastive_loss(z_n.detach(), eye, tau=0.2) is None


def test_stability_target_core_vs_boundary():
    # 4 points: cluster 0 = {0,1,2}, point 3 is a singleton (cluster 1).
    cluster = torch.tensor([0, 0, 0, 1])
    C = torch.tensor(
        [
            [1.0, 0.9, 0.8, 0.0],   # row 0: core (high coassoc with mates)
            [0.9, 1.0, 0.85, 0.0],
            [0.1, 0.15, 1.0, 0.0],  # row 2: boundary (low coassoc with mates)
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    tgt, mask = stability_target(C, cluster, ignore_index=-100)
    assert mask[0] and mask[1] and mask[2]
    assert not mask[3]  # singleton has no in-batch cluster-mate
    assert tgt[0] > tgt[2]  # core scores above boundary
    assert 0.0 <= tgt.min() and tgt.max() <= 1.0

    # Masked BCE only scores valid rows and is finite.
    pred = torch.zeros(4, requires_grad=True)
    bce = stability_bce(pred, tgt, mask)
    assert bce is not None and torch.isfinite(bce)
    bce.backward()
    assert pred.grad is not None

    # Everything ignored -> None.
    none_bce = stability_bce(pred.detach(), tgt, torch.zeros(4, dtype=torch.bool))
    assert none_bce is None


def test_joint_loss_adds_ensemble_terms_only_when_weighted():
    spec = default_feature_spec()
    B, K, P = 12, 6, 3
    emb_tower = EmbeddingTower(in_dim=4096, hidden_dims=(1024, 512), out_dim=256)
    ctx_tower = ContextTower(spec=spec, hidden_dims=(512, 512), out_dim=256)
    model = JointModel(
        emb_tower, ctx_tower,
        head=ClusterSoftmaxHead(256, n_clusters=K),
        density_head=MDNHead(256, n_components=8),
        stability_head=StabilityHead(256),
    )
    emb, coords, nums, masks, cats, hash_cats, nuisances = _synthetic_batch(spec, B)
    out = model(emb, coords, nums, masks, cats, hash_cats, nuisances)
    assert out.stability_logit is not None and out.stability_logit.shape == (B,)

    labels = torch.randint(0, K, (B,))
    part = torch.randint(0, 4, (B, P))
    weights = torch.ones(P)

    # Weights 0: terms computed-but-excluded (None).
    off = JointLoss(JointLossConfig(geo_sigma_m=None, density_weight=0.0))(
        out, coords=coords, cluster_labels=labels,
        partition_labels=part, partition_weights=weights,
    )
    assert off.coassoc is None and off.stability is None

    # Weights > 0: both present, finite, and lift the total.
    cfg = JointLossConfig(
        geo_sigma_m=None, density_weight=0.0,
        coassoc_weight=0.5, stability_weight=0.2,
    )
    on = JointLoss(cfg)(
        out, coords=coords, cluster_labels=labels,
        partition_labels=part, partition_weights=weights,
    )
    assert on.coassoc is not None and torch.isfinite(on.coassoc)
    assert on.stability is not None and torch.isfinite(on.stability)
    expected = (
        on.info_nce + 0.3 * on.cluster_ce + 0.5 * on.coassoc + 0.2 * on.stability
    )
    assert torch.allclose(on.total, expected, atol=1e-5)


if __name__ == "__main__":
    test_coassociation_matrix_matches_hand_computation()
    test_coassociation_ignores_negative_labels()
    test_load_partition_ensemble_aligns_and_weights()
    test_coassoc_loss_runs_and_drops_empty_rows()
    test_stability_target_core_vs_boundary()
    test_joint_loss_adds_ensemble_terms_only_when_weighted()
    print("OK -- all ensemble smoke tests passed.")
