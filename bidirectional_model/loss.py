"""Losses for the bidirectional image-context model.

Three terms compose the training objective:

1. **Symmetric InfoNCE** on the joint sphere (CLIP-style; Radford et al., ICML 2021).
   Given a B x B logit matrix ``logits[i, j] = <z_img_i, z_ctx_j> / tau``, we
   compute the symmetric cross-entropy

       L_nce = 0.5 * ( H(T,     softmax_row(logits)  )
                     + H(T_sym, softmax_row(logits.T)) )

   where ``T`` is the row-stochastic target. With hard targets ``T = I``, this
   reduces to the standard CLIP InfoNCE.

2. **Geo-Gaussian label smoothing** (soft positives over geographic neighbors).
   Optional. When enabled, ``T`` is built from pairwise distances on input-space
   coordinates with a Gaussian kernel

       T[i, j] = softmax_j( -||c_i - c_j||^2 / (2 sigma^2) ).

   The diagonal d_ii = 0 always carries the highest mass (so degenerate
   ``sigma -> 0`` recovers identity / hard InfoNCE). The kernel is symmetric in
   (i, j), which lets the same ``T`` serve both directions of the symmetric NCE
   without re-derivation. This is the kernel-target generalization used by
   Khosla et al. (SupCon, NeurIPS 2020) and the geo-contrastive variants in
   GeoCLIP / StreetCLIP. The target's row entropy ``H(T_row)`` is an
   irreducible floor on the soft-CE; we report it as a diagnostic so the
   absolute loss number stays interpretable.

3. **Map-B cluster cross-entropy** (Leiden-cluster classification head on the
   joint sphere). A standard categorical CE with ``ignore_index`` support so
   long-tail samples without a stable cluster assignment do not contribute.

4. **Mixture-density negative log-likelihood** (continuous p(location | image)).
   The exactly-evaluable NLL of the true normalized LV95 coordinate under the
   per-row Gaussian mixture emitted by ``MDNHead``. This is the term that turns
   the joint manifold into a continuous, differentiable geographic density
   (overview.md sec.6.2). Disabled by default (weight 0) so the contrastive
   backbone trains unchanged unless a density head is attached.

The combined loss is
``L = L_nce + lambda_cluster * L_cluster + lambda_density * L_mdn`` with
``lambda_cluster = 0.3`` and ``lambda_density`` set by the caller (1.0 when a
density head is present).

Numerical conventions
---------------------
- ``logits`` arrive as fp32 from the JointModel (see model.py); we never
  downcast inside the loss.
- Soft-target CE is implemented as ``-(T * log_softmax(logits)).sum`` rather
  than ``F.cross_entropy(..., soft_target)`` so the path stays explicit and
  the per-row reduction is unambiguous.
- All reductions are mean over the batch; per-sample arrays are available via
  ``reduction='none'`` if a caller wants them.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ensemble import coassociation_matrix
from .model import JointForward, MDNParams


# ---------------------------------------------------------------------------
# Mixture-density log-likelihood (continuous p(location | image))
# ---------------------------------------------------------------------------
def mdn_log_prob(params: MDNParams, coords_normed: torch.Tensor) -> torch.Tensor:
    """Closed-form log p(coord | image) under the per-row Gaussian mixture.

    Parameters
    ----------
    params : MDNParams with ``logits`` (B, K), ``means`` (B, K, 2),
        ``scale_tril`` (B, K, 2, 2).
    coords_normed : (B, 2) normalized LV95 coordinates (the same normed space the
        context tower / Fourier features use), the target the density is scored at.

    Returns
    -------
    (B,) per-row log-density in nats. Computed in float32 for the Cholesky-based
    ``MultivariateNormal`` so it is safe under bf16 autocast.
    """
    if coords_normed.dim() != 2 or coords_normed.shape[-1] != 2:
        raise ValueError(f"coords_normed must be (B, 2), got {tuple(coords_normed.shape)}")
    logits = params.logits.float()
    means = params.means.float()
    scale_tril = params.scale_tril.float()
    mix = torch.distributions.Categorical(logits=logits)
    comp = torch.distributions.MultivariateNormal(loc=means, scale_tril=scale_tril)
    gmm = torch.distributions.MixtureSameFamily(mix, comp)
    return gmm.log_prob(coords_normed.float())


def mdn_nll(
    params: MDNParams,
    coords_normed: torch.Tensor,
    *,
    reduction: str = "mean",
) -> torch.Tensor:
    """Negative log-likelihood of ``coords_normed`` under the mixture.

    ``reduction='mean'`` (default) returns a scalar; ``'none'`` the (B,) vector.
    """
    nll = -mdn_log_prob(params, coords_normed)
    if reduction == "none":
        return nll
    if reduction == "mean":
        return nll.mean()
    if reduction == "sum":
        return nll.sum()
    raise ValueError(f"unknown reduction: {reduction}")


# ---------------------------------------------------------------------------
# Soft target construction
# ---------------------------------------------------------------------------
def gaussian_geo_target(coords: torch.Tensor, sigma: float) -> torch.Tensor:
    """Build a row-stochastic, symmetric B x B target from pairwise coord distances.

    Parameters
    ----------
    coords : (B, D) tensor of coordinates in any consistent unit (we pass the
        same normed coords the context tower sees, so ``sigma`` lives in
        normed-coord units too).
    sigma : Gaussian bandwidth in the same units as ``coords``. Must be > 0.

    Returns
    -------
    (B, B) row-stochastic tensor. ``T[i, i]`` is always >= ``T[i, j]`` for
    ``j != i`` because the squared-distance kernel peaks on the diagonal.
    """
    if sigma <= 0:
        raise ValueError(f"sigma must be > 0, got {sigma}")
    # Squared L2 distances; clamp negatives that can appear from fp roundoff.
    d2 = torch.cdist(coords, coords).pow(2).clamp_min(0.0)
    log_kernel = -d2 / (2.0 * sigma * sigma)
    return F.softmax(log_kernel, dim=-1)


# ---------------------------------------------------------------------------
# Loss configuration and structured output
# ---------------------------------------------------------------------------
@dataclass
class JointLossConfig:
    """Knobs for the combined training objective.

    Attributes
    ----------
    info_nce_weight :
        Multiplier on the symmetric InfoNCE term. Kept as a knob mainly for
        ablations; the default 1.0 matches the CLIP scaling.
    cluster_ce_weight :
        ``lambda_cluster`` on the Map-B head loss. Default 0.3 per the
        scaffolding-day plan.
    geo_sigma :
        Bandwidth of the Gaussian label-smoothing kernel, in the same units as
        the coords passed to ``JointLoss.forward``. ``None`` disables soft
        targets (i.e., hard CLIP-style InfoNCE).
    cluster_ignore_index :
        Integer used in ``cluster_labels`` to mark "no stable assignment";
        these samples are skipped in the cluster-CE term.
    """
    info_nce_weight: float = 1.0
    cluster_ce_weight: float = 0.3
    geo_sigma: float | None = None
    cluster_ignore_index: int = -100
    # lambda_density on the mixture-density NLL term. 0.0 keeps the contrastive
    # backbone byte-identical when no density head is attached; the trainer sets
    # this > 0 once an MDNHead is present.
    density_weight: float = 0.0
    # lambda on the ensemble co-association contrastive term (overview.md sec.6.7).
    # 0.0 (default) keeps the objective unchanged; needs per-row partition labels.
    coassoc_weight: float = 0.0
    coassoc_tau: float = 0.2
    # lambda on the stability/boundary-ness BCE. 0.0 (default) off; needs both a
    # StabilityHead on the model and per-row partition labels in the batch.
    stability_weight: float = 0.0


@dataclass
class JointLossOutput:
    """All components of the loss, exposed for logging and ablations."""
    total: torch.Tensor                  # scalar
    info_nce: torch.Tensor               # scalar
    info_nce_img_to_ctx: torch.Tensor    # scalar (per-direction CE)
    info_nce_ctx_to_img: torch.Tensor    # scalar
    cluster_ce: torch.Tensor | None      # scalar or None
    target_entropy: torch.Tensor         # scalar; mean H(T_row), informational
    used_soft_targets: bool
    density_nll: torch.Tensor | None = None  # scalar mean NLL or None
    coassoc: torch.Tensor | None = None      # scalar co-association contrastive or None
    stability: torch.Tensor | None = None    # scalar stability BCE or None


# ---------------------------------------------------------------------------
# Per-component helpers
# ---------------------------------------------------------------------------
def _soft_cross_entropy(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """``-(target * log_softmax(logits, -1)).sum(-1).mean()``.

    Assumes ``target`` is row-stochastic. We use log_softmax rather than
    softmax+log to keep numerical stability matching ``F.cross_entropy``.
    """
    log_p = F.log_softmax(logits, dim=-1)
    return -(target * log_p).sum(dim=-1).mean()


def _row_entropy(target: torch.Tensor, eps: float = 1e-30) -> torch.Tensor:
    """Mean Shannon entropy across rows of a row-stochastic matrix (nats)."""
    return -(target * (target.clamp_min(eps).log())).sum(dim=-1).mean()


def symmetric_info_nce(
    logits: torch.Tensor,
    coords: torch.Tensor | None = None,
    geo_sigma: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetric InfoNCE with optional Gaussian-on-coords soft targets.

    Parameters
    ----------
    logits : (B, B) fp32 logits ``z_img @ z_ctx.T / tau``.
    coords : (B, D) coordinates used to build the soft target. Required iff
        ``geo_sigma is not None``.
    geo_sigma : kernel bandwidth in coord units. ``None`` uses identity targets.

    Returns
    -------
    (loss_total, loss_a, loss_b, target_entropy)
        ``loss_total = 0.5 * (loss_a + loss_b)``. ``loss_a`` is the
        image-anchored direction (rows of ``logits``); ``loss_b`` the
        context-anchored direction.
    """
    batch = logits.shape[0]
    if logits.shape != (batch, batch):
        raise ValueError(f"expected square logits, got {tuple(logits.shape)}")
    device = logits.device

    if geo_sigma is None:
        labels = torch.arange(batch, device=device)
        loss_a = F.cross_entropy(logits, labels)
        loss_b = F.cross_entropy(logits.t(), labels)
        # Hard targets have zero entropy.
        target_entropy = torch.zeros((), device=device, dtype=logits.dtype)
    else:
        if coords is None:
            raise ValueError("coords required when geo_sigma is not None")
        target = gaussian_geo_target(coords, geo_sigma).to(logits.dtype)
        # Kernel is symmetric in (i, j) because squared distance is symmetric,
        # so we can use the same matrix for both directions.
        loss_a = _soft_cross_entropy(logits, target)
        loss_b = _soft_cross_entropy(logits.t(), target)
        target_entropy = _row_entropy(target)

    loss_total = 0.5 * (loss_a + loss_b)
    return loss_total, loss_a, loss_b, target_entropy


def cluster_cross_entropy(
    head_logits: torch.Tensor,
    cluster_labels: torch.Tensor,
    ignore_index: int = -100,
) -> torch.Tensor | None:
    """Map-B head loss, returning ``None`` if every label is ``ignore_index``.

    PyTorch's ``F.cross_entropy`` returns ``nan`` (mean over zero valid
    samples) in that case, which would poison the combined loss; we detect
    and short-circuit instead.
    """
    valid = cluster_labels.ne(ignore_index)
    if not valid.any():
        return None
    return F.cross_entropy(head_logits, cluster_labels, ignore_index=ignore_index)


# ---------------------------------------------------------------------------
# Ensemble co-association contrastive loss (overview.md sec.6.7, option 1)
# ---------------------------------------------------------------------------
def coassociation_contrastive_loss(
    z_img: torch.Tensor,
    coassoc: torch.Tensor,
    tau: float = 0.2,
) -> torch.Tensor | None:
    """SupCon-style soft-target contrastive loss pulling co-clustered images together.

    The target ``coassoc`` (B x B in [0, 1], from
    ``ensemble.coassociation_matrix``) says how robustly each pair co-clusters
    across the partition ensemble. We score the image self-similarity matrix
    ``z_img @ z_img.T / tau`` against the row-normalized co-association as a soft
    target, so the joint sphere learns the partition-*invariant* visual structure
    rather than any single arbitrary Leiden partition.

    This is an image<->image objective: it reads ``z_img`` only and the target is
    derived from the visual clustering, so it raises no location-leakage concern.

    The diagonal is excluded from both the logits (self-similarity is not a
    positive to predict) and the target. Rows with no off-diagonal co-association
    mass (a point that co-clusters with nobody else in the batch) carry no
    learning signal and are dropped; if every row is empty the term is ``None``.
    """
    B = z_img.shape[0]
    if B < 2:
        return None
    device = z_img.device
    sims = (z_img.float() @ z_img.float().t()) / max(tau, 1e-6)  # (B, B)

    diag = torch.eye(B, device=device, dtype=torch.bool)
    # Mask self out of the softmax denominator.
    sims = sims.masked_fill(diag, float("-inf"))

    target = coassoc.to(sims.dtype).clone()
    target = target.masked_fill(diag, 0.0)
    row_mass = target.sum(dim=-1)
    valid = row_mass > 0
    if not valid.any():
        return None
    target = target[valid] / row_mass[valid].unsqueeze(-1)
    log_p = F.log_softmax(sims[valid], dim=-1)
    # Only the diagonal carries log_p = -inf (self masked out of the denominator),
    # where target = 0; guard the 0 * -inf = NaN by accumulating positive-target
    # entries only.
    terms = torch.where(target > 0, target * log_p, torch.zeros_like(log_p))
    return -terms.sum(dim=-1).mean()


# ---------------------------------------------------------------------------
# Stability / boundary-ness target + loss (overview.md sec.6.7, option 3)
# ---------------------------------------------------------------------------
def stability_target(
    coassoc: torch.Tensor,
    cluster_labels: torch.Tensor,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row stability target from the batch co-association.

    For row ``i``, the target is the mean co-association with its *cluster-mates*
    in the batch (rows sharing ``i``'s canonical cluster, excluding self): high for
    "core" images that consistently co-cluster with their type, low for boundary /
    transition images. Returns ``(target, mask)`` where ``mask`` is False for rows
    with no in-batch cluster-mate or an ``ignore_index`` label (no defined target).

    Note the target is batch-local — noisy per step, but an unbiased regression
    target in expectation over the stratified sampler. A precomputed full-data
    stability column can be substituted later if a sharper target is wanted.
    """
    B = coassoc.shape[0]
    same = cluster_labels.unsqueeze(0) == cluster_labels.unsqueeze(1)  # (B, B)
    eye = torch.eye(B, device=coassoc.device, dtype=torch.bool)
    same = same & ~eye
    if ignore_index is not None:
        keep = cluster_labels != ignore_index
        same = same & keep.unsqueeze(0) & keep.unsqueeze(1)
    peer_count = same.sum(dim=-1)
    mask = peer_count > 0
    summed = (coassoc * same.to(coassoc.dtype)).sum(dim=-1)
    target = summed / peer_count.clamp_min(1).to(coassoc.dtype)
    return target.clamp(0.0, 1.0), mask


def stability_bce(
    pred_logit: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor | None:
    """Masked BCE-with-logits of the stability head against the target.

    Returns ``None`` when no row has a defined target (keeps the combined loss
    finite, mirroring ``cluster_cross_entropy``).
    """
    if not mask.any():
        return None
    return F.binary_cross_entropy_with_logits(
        pred_logit[mask].float(), target[mask].float()
    )


# ---------------------------------------------------------------------------
# Combined loss module
# ---------------------------------------------------------------------------
class JointLoss(nn.Module):
    """Compose InfoNCE (with optional geo soft targets) and Map-B cluster CE."""

    def __init__(self, cfg: JointLossConfig | None = None):
        super().__init__()
        self.cfg = cfg or JointLossConfig()

    def forward(
        self,
        out: JointForward,
        coords: torch.Tensor | None = None,
        cluster_labels: torch.Tensor | None = None,
        partition_labels: torch.Tensor | None = None,
        partition_weights: torch.Tensor | None = None,
    ) -> JointLossOutput:
        info_nce, loss_a, loss_b, target_entropy = symmetric_info_nce(
            logits=out.logits,
            coords=coords,
            geo_sigma=self.cfg.geo_sigma,
        )

        cluster_ce: torch.Tensor | None = None
        if (
            out.head_logits is not None
            and cluster_labels is not None
            and self.cfg.cluster_ce_weight > 0.0
        ):
            cluster_ce = cluster_cross_entropy(
                out.head_logits,
                cluster_labels,
                ignore_index=self.cfg.cluster_ignore_index,
            )

        # Mixture-density NLL: needs the density params, the target coords, and a
        # positive weight. The target is the same normed coord the context tower
        # sees (image -> location, so the image-derived density is scored at the
        # row's true location).
        density_nll: torch.Tensor | None = None
        if (
            out.density_params is not None
            and coords is not None
            and self.cfg.density_weight > 0.0
        ):
            density_nll = mdn_nll(out.density_params, coords)

        # Ensemble co-association terms. The B x B co-association is built once from
        # the per-row partition labels and shared by both the contrastive and the
        # stability targets, so we only pay for it when at least one is weighted.
        coassoc_loss: torch.Tensor | None = None
        stability_loss: torch.Tensor | None = None
        need_coassoc = (
            partition_labels is not None
            and (self.cfg.coassoc_weight > 0.0 or self.cfg.stability_weight > 0.0)
        )
        if need_coassoc:
            C = coassociation_matrix(partition_labels, partition_weights)
            if self.cfg.coassoc_weight > 0.0:
                coassoc_loss = coassociation_contrastive_loss(
                    out.z_img, C, tau=self.cfg.coassoc_tau
                )
            if (
                self.cfg.stability_weight > 0.0
                and out.stability_logit is not None
                and cluster_labels is not None
            ):
                tgt, mask = stability_target(
                    C, cluster_labels, ignore_index=self.cfg.cluster_ignore_index
                )
                stability_loss = stability_bce(out.stability_logit, tgt, mask)

        total = self.cfg.info_nce_weight * info_nce
        if cluster_ce is not None:
            total = total + self.cfg.cluster_ce_weight * cluster_ce
        if density_nll is not None:
            total = total + self.cfg.density_weight * density_nll
        if coassoc_loss is not None:
            total = total + self.cfg.coassoc_weight * coassoc_loss
        if stability_loss is not None:
            total = total + self.cfg.stability_weight * stability_loss

        return JointLossOutput(
            total=total,
            info_nce=info_nce,
            info_nce_img_to_ctx=loss_a,
            info_nce_ctx_to_img=loss_b,
            cluster_ce=cluster_ce,
            target_entropy=target_entropy,
            used_soft_targets=self.cfg.geo_sigma is not None,
            density_nll=density_nll,
            coassoc=coassoc_loss,
            stability=stability_loss,
        )


__all__ = [
    "JointLoss",
    "JointLossConfig",
    "JointLossOutput",
    "cluster_cross_entropy",
    "coassociation_contrastive_loss",
    "gaussian_geo_target",
    "mdn_log_prob",
    "mdn_nll",
    "stability_bce",
    "stability_target",
    "symmetric_info_nce",
]
