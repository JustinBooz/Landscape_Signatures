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
   Optional. When enabled, ``T`` is built from pairwise distances on **LV95
   metres** (``coords_lv95``, batch-centered) with a Gaussian kernel

       T[i, j] = softmax_j( -||c_i - c_j||^2 / (2 sigma^2) ),   sigma in metres.

   Metres, not the normed coords: the coord normalization divides easting by
   250 km but northing by 175 km, so a kernel that is isotropic in normed
   units is 1.43x anisotropic on the ground (2026-07-06 audit finding 2).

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
from typing import Mapping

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


def mdn_hpd_mass_at_truth(
    params: MDNParams,
    coords_normed: torch.Tensor,
    *,
    n_samples: int = 64,
    logp_temp: float = 0.0,
) -> torch.Tensor:
    """Monte-Carlo estimate of the HPD mass needed to cover the true coordinate.

    For each row, ``u_i = P_{x ~ q_i}( q_i(x) >= q_i(truth_i) )`` — the highest-
    posterior-density mass whose region first includes the truth. This is the
    same per-query calibration quantity ``eval_field_deliverables`` computes by
    grid enumeration (there normalized over the CH grid; here estimated by
    ``n_samples`` draws from the mixture itself, so off-grid mass is included).
    A calibrated density gives ``u ~ Uniform(0, 1)`` and coverage@x = x.

    ``logp_temp > 0`` replaces the hard indicator with a sigmoid of the
    log-density difference (temperature in nats), which makes ``u``
    differentiable w.r.t. the mixture parameters *through the density
    evaluations* (the sample locations are detached — a deliberate,
    documented approximation: the gradient reshapes densities at fixed
    points rather than moving the sample cloud).

    Returns a (B,) tensor in [0, 1]. fp32 throughout (safe under bf16 autocast).
    """
    logits = params.logits.float()
    means = params.means.float()
    scale_tril = params.scale_tril.float()
    mix = torch.distributions.Categorical(logits=logits)
    comp = torch.distributions.MultivariateNormal(loc=means, scale_tril=scale_tril)
    gmm = torch.distributions.MixtureSameFamily(mix, comp)
    with torch.no_grad():
        samples = gmm.sample((n_samples,))              # (M, B, 2), detached
    logp_samples = gmm.log_prob(samples)                # (M, B), grad via params
    logp_truth = gmm.log_prob(coords_normed.float())    # (B,)
    diff = logp_samples - logp_truth.unsqueeze(0)
    if logp_temp > 0:
        ind = torch.sigmoid(diff / logp_temp)
    else:
        ind = (diff >= 0).float()
    return ind.mean(dim=0)


def coverage_calibration_loss(
    params: MDNParams,
    coords_normed: torch.Tensor,
    *,
    n_samples: int = 64,
    levels: tuple[float, ...] = (0.5, 0.9),
    logp_temp: float = 0.1,
    level_temp: float = 0.05,
) -> torch.Tensor | None:
    """Interval-coverage calibration term for the MDN (v2 retrain, §B2 item 1).

    The standing open item: the trained density is overconfident — HPD coverage
    at nominal 90% sits at ~0.69-0.70 across phases 4-6. This term penalizes the
    squared deviation of the batch's *soft* empirical coverage from its nominal
    level:

        u_i    = soft HPD mass covering the truth   (mdn_hpd_mass_at_truth)
        cov(a) = mean_i sigmoid((a - u_i) / level_temp)   ~ P(u <= a)
        L      = mean_a (cov(a) - a)^2

    An overconfident mixture puts the truth in a relatively low-density region,
    so u concentrates near 1, cov(0.9) < 0.9, and the gradient widens the
    density; an underconfident one is pushed the other way — the term is
    two-sided, unlike a plain variance-inflation prior. It is a *batch-level*
    statistic (coverage is a population property), so it complements — never
    replaces — the per-row NLL.

    Returns ``None`` for degenerate batches (B < 8: the empirical coverage of a
    handful of rows is meaningless and would inject noise).
    """
    if coords_normed.shape[0] < 8:
        return None
    u = mdn_hpd_mass_at_truth(
        params, coords_normed, n_samples=n_samples, logp_temp=logp_temp
    )
    loss = u.new_zeros(())
    for a in levels:
        cov = torch.sigmoid((a - u) / max(level_temp, 1e-6)).mean()
        loss = loss + (cov - a) ** 2
    return loss / max(len(levels), 1)


# ---------------------------------------------------------------------------
# Soft target construction
# ---------------------------------------------------------------------------
def gaussian_geo_target(
    coords: torch.Tensor,
    sigma: float,
    row_sigma_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build a row-stochastic B x B target from pairwise coord distances.

    Parameters
    ----------
    coords : (B, D) tensor of coordinates in any consistent unit. ``JointLoss``
        passes batch-centered LV95 metres so the kernel is isotropic on the
        ground (the normed coords are axis-anisotropic; audit 2026-07-06 #2).
    sigma : Gaussian bandwidth in the same units as ``coords``. Must be > 0.
    row_sigma_scale : optional (B,) positive per-row multiplier on ``sigma``
        (WS2a localizability-adaptive kernel: tighter where localizability is
        high). Row ``i``'s kernel uses ``sigma * row_sigma_scale[i]``.

    Returns
    -------
    (B, B) row-stochastic tensor. ``T[i, i]`` is always >= ``T[i, j]`` for
    ``j != i`` because the squared-distance kernel peaks on the diagonal.
    With ``row_sigma_scale`` the matrix is no longer symmetric, but it stays
    row-stochastic per *anchor*; the same matrix still serves both InfoNCE
    directions because anchors index rows in both (d² itself is symmetric).
    """
    if sigma <= 0:
        raise ValueError(f"sigma must be > 0, got {sigma}")
    # Squared L2 distances; clamp negatives that can appear from fp roundoff.
    d2 = torch.cdist(coords, coords).pow(2).clamp_min(0.0)
    if row_sigma_scale is None:
        log_kernel = -d2 / (2.0 * sigma * sigma)
    else:
        s2 = (sigma * row_sigma_scale.float().clamp_min(1e-6)).pow(2)  # (B,)
        log_kernel = -d2 / (2.0 * s2.unsqueeze(-1))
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
    geo_sigma_m :
        Bandwidth of the Gaussian label-smoothing kernel in **metres** (the
        kernel is built from ``coords_lv95``, so it is isotropic on the ground).
        ``None`` disables soft targets (i.e., hard CLIP-style InfoNCE).
    cluster_ignore_index :
        Integer used in ``cluster_labels`` to mark "no stable assignment";
        these samples are skipped in the cluster-CE term.
    """
    info_nce_weight: float = 1.0
    cluster_ce_weight: float = 0.3
    geo_sigma_m: float | None = None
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
    # WS2/WS1 supervision terms (future_work.md WS4). All 0.0 by default so the
    # objective is byte-identical unless explicitly enabled; each needs its aux
    # target in the batch (data.build_dataset(aux_target_names=...)).
    spread_weight: float = 0.0       # WS2a localizability -> density-spread ranking
    spread_pairs: int = 4096
    edge_weight: float = 0.0         # WS2b gradient -> edge preservation (z_ctx)
    edge_max_dist_m: float = 2000.0
    rank_weight: float = 0.0         # WS1 local ID -> RankHead supervision
    # lambda on the texture composition aux target (TextureHead). 0.0 (default) keeps
    # the objective byte-identical; needs a TextureHead + the "texture" (B,k) aux target.
    texture_weight: float = 0.0
    # lambda on the ARCHITECTURE aux target (identical masked-Huber contract; targets
    # = ARCH_AXES building attributes from geodata). 0.0 (default) = byte-identical.
    arch_weight: float = 0.0
    # Structured-sphere blocks (phase-6). Block heads read only their slice of the
    # sphere and predict the veg/arch subspace COORDS (aux "veg_coords"/"arch_coords");
    # arch is masked to building-present frames. The source adversary (GRL) strips
    # capture-source from the arch block. All 0.0 (default) => byte-identical.
    veg_block_weight: float = 0.0
    arch_block_weight: float = 0.0
    # v2 character targets (patch-pooled veg/arch "character") predicted from the
    # SAME veg/arch block slices — the blocks become multi-task (v1 subspace coords
    # + these v2 character targets). All 0.0 (default) => byte-identical.
    veg_char_weight: float = 0.0
    arch_char_weight: float = 0.0
    source_adv_weight: float = 0.0
    # phase-6b: learned uncertainty weighting of the block terms (replaces the
    # fixed veg/arch block weights; the block terms just need to be enabled >0).
    uncertainty_weight_blocks: bool = False
    # Localizability-adaptive geo kernel (future_work.md WS4: "tighter where
    # localizability is high"). Needs geo_sigma_m set + the localizability aux.
    adaptive_geo_sigma: bool = False
    adaptive_geo_strength: float = 1.0
    # v2 retrain (DEFERRED_BACKLOG §B2): MDN interval-COVERAGE calibration term.
    # Targets the standing cov@90 ~0.69 open item (phases 4-6): penalizes the
    # squared deviation of the (soft, within-batch) HPD coverage from its nominal
    # level at each level in cov_calib_levels. 0.0 (default) keeps the objective
    # byte-identical; needs the density head. See coverage_calibration_loss.
    cov_calib_weight: float = 0.0
    cov_calib_samples: int = 64
    cov_calib_levels: tuple[float, ...] = (0.5, 0.9)
    cov_calib_logp_temp: float = 0.1
    cov_calib_level_temp: float = 0.05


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
    cov_calib: torch.Tensor | None = None    # scalar coverage-calibration term or None
    coassoc: torch.Tensor | None = None      # scalar co-association contrastive or None
    stability: torch.Tensor | None = None    # scalar stability BCE or None
    density_spread: torch.Tensor | None = None  # WS2a spread-ranking term or None
    edge_preservation: torch.Tensor | None = None  # WS2b edge term or None
    rank_sup: torch.Tensor | None = None     # WS1 rank-supervision term or None
    texture: torch.Tensor | None = None    # texture composition Huber or None
    arch: torch.Tensor | None = None       # architecture-attributes Huber or None
    veg_block: torch.Tensor | None = None  # structured-sphere veg-block Huber or None
    arch_block: torch.Tensor | None = None # structured-sphere arch-block Huber or None
    veg_char: torch.Tensor | None = None   # v2 veg-character block Huber or None
    arch_char: torch.Tensor | None = None  # v2 arch-character block Huber or None
    source_adv: torch.Tensor | None = None # source-adversary CE (GRL) or None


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
    geo_sigma_row_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetric InfoNCE with optional Gaussian-on-coords soft targets.

    Parameters
    ----------
    logits : (B, B) fp32 logits ``z_img @ z_ctx.T / tau``.
    coords : (B, D) coordinates used to build the soft target. Required iff
        ``geo_sigma is not None``.
    geo_sigma : kernel bandwidth in coord units. ``None`` uses identity targets.
    geo_sigma_row_scale : optional (B,) per-row bandwidth multiplier (the
        localizability-adaptive kernel; see ``gaussian_geo_target``).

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
        target = gaussian_geo_target(coords, geo_sigma, geo_sigma_row_scale).to(logits.dtype)
        # The same matrix serves both directions: anchors index rows in both,
        # and the kernel uses the anchor row's bandwidth over symmetric d².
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
# WS2/WS1 supervision terms (future_work.md WS4: consume the measured fields)
# ---------------------------------------------------------------------------
def mdn_spread_proxy(params: MDNParams) -> torch.Tensor:
    """Differentiable per-row spread of the predicted location density.

    Log total variance of the 2-D Gaussian mixture via the law of total
    variance: ``tr(Cov) = sum_k w_k (tr(Sigma_k) + ||mu_k - mu_bar||^2)``.
    Captures both within-component width and between-component dispersion, so
    a mixture of tight-but-scattered modes correctly reads as spread out.
    Computed in fp32 (safe under bf16 autocast, mirroring ``mdn_log_prob``).
    """
    w = F.softmax(params.logits.float(), dim=-1)              # (B, K)
    means = params.means.float()                              # (B, K, 2)
    tr = params.scale_tril.float().pow(2).sum(dim=(-1, -2))   # (B, K) tr(L Lᵀ)
    mu_bar = (w.unsqueeze(-1) * means).sum(dim=1)             # (B, 2)
    disp = (means - mu_bar.unsqueeze(1)).pow(2).sum(dim=-1)   # (B, K)
    total_var = (w * (tr + disp)).sum(dim=-1)                 # (B,)
    return total_var.clamp_min(1e-12).log()


def pairwise_rank_loss(
    scores: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    n_pairs: int = 4096,
    min_gap: float = 0.0,
) -> torch.Tensor | None:
    """RankNet-style logistic ranking: scores should order like targets.

    Samples ``n_pairs`` random (i, j) pairs among masked-valid rows and applies
    ``softplus(-sign(t_i - t_j) * (s_i - s_j))``. Scale-free in the targets, so
    no calibration of the supervision field is needed — only its ordering is
    consumed. Pairs whose target gap is <= ``min_gap`` are dropped; returns
    ``None`` when nothing remains (mirrors the other optional terms).
    """
    if mask is not None:
        valid = torch.nonzero(mask.bool(), as_tuple=False).squeeze(-1)
    else:
        valid = torch.arange(scores.shape[0], device=scores.device)
    if valid.numel() < 2:
        return None
    device = scores.device
    i = valid[torch.randint(0, valid.numel(), (n_pairs,), device=device)]
    j = valid[torch.randint(0, valid.numel(), (n_pairs,), device=device)]
    gap = targets[i].float() - targets[j].float()
    keep = gap.abs() > min_gap
    if not keep.any():
        return None
    sign = torch.sign(gap[keep])
    margin = scores[i][keep].float() - scores[j][keep].float()
    return F.softplus(-sign * margin).mean()


def adaptive_sigma_scale(
    localizability: torch.Tensor,
    mask: torch.Tensor | None = None,
    strength: float = 1.0,
) -> torch.Tensor:
    """Per-row geo-sigma multiplier from within-batch localizability percentile.

    ``scale_i = 2 ** (strength * (0.5 - p_i))`` with ``p_i`` the row's rank in
    [0, 1] among masked-valid rows: the most localizable image gets a kernel
    ~``2**(strength/2)`` times *tighter* than sigma, the least localizable the
    same factor wider. Rank-based, so no calibration of the localizability
    units is required; masked rows keep scale 1.0 (the plain kernel).
    """
    loc = localizability.float()
    valid = mask.bool() if mask is not None else torch.ones_like(loc, dtype=torch.bool)
    scale = torch.ones_like(loc)
    n = int(valid.sum())
    if n >= 2:
        v = loc[valid]
        ranks = v.argsort().argsort().float() / (n - 1)  # percentile in [0, 1]
        scale[valid] = torch.pow(
            torch.tensor(2.0, device=loc.device), strength * (0.5 - ranks)
        )
    return scale


def density_spread_loss(
    params: MDNParams,
    localizability: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    n_pairs: int = 4096,
) -> torch.Tensor | None:
    """WS2a supervision: density tight where localizability is high.

    Ranking (not regression): the measured localizability field supplies the
    *ordering* of spread across images; the absolute scale stays free for the
    NLL term to set. ``score = -spread`` so high localizability ranks with low
    spread. Localizability is a statistic of the density head's own output
    field, so this carries no new leakage (future_work.md WS4 gate 5).
    """
    spread = mdn_spread_proxy(params)
    return pairwise_rank_loss(-spread, localizability, mask, n_pairs=n_pairs)


def edge_preservation_loss(
    z_ctx: torch.Tensor,
    coords_lv95: torch.Tensor,
    gradient: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    max_dist_m: float = 2000.0,
    min_pairs: int = 8,
) -> torch.Tensor | None:
    """WS2b supervision: the learned map's geographic gradient tracks the measured one.

    For within-batch pairs closer than ``max_dist_m`` (LV95 metres), the learned
    local "speed" ``||z_ctx_i - z_ctx_j|| / d_ij`` should correlate with the
    measured perceptual-gradient magnitude at the pair (mean of the two rows'
    nugget-corrected WS2b values). Loss = 1 - Pearson r over the selected pairs:
    scale-free, so it penalizes smoothing across measured edges (Röstigraben,
    lakeshores, urban fringes) without dictating absolute Lipschitz constants.

    Reads z_ctx + location-derived gradient only — entirely on the
    location->signature side of the sec.6.4 leakage contract. Returns ``None``
    when the batch has fewer than ``min_pairs`` nearby valid pairs (geographic
    stratification makes that legitimately possible; the term just skips).
    """
    B = z_ctx.shape[0]
    if B < 2:
        return None
    d = torch.cdist(coords_lv95.float(), coords_lv95.float())  # (B, B) metres
    valid = mask.bool() if mask is not None else torch.ones(
        B, dtype=torch.bool, device=z_ctx.device
    )
    pair_ok = valid.unsqueeze(0) & valid.unsqueeze(1)
    upper = torch.triu(torch.ones_like(pair_ok), diagonal=1)
    # d > 1 m guards exact-duplicate coords (speed would blow up / divide by ~0).
    sel = upper & pair_ok & (d > 1.0) & (d <= max_dist_m)
    if int(sel.sum()) < min_pairs:
        return None
    dz = torch.cdist(z_ctx.float(), z_ctx.float())
    speed = dz[sel] / d[sel]
    g = 0.5 * (gradient.unsqueeze(0) + gradient.unsqueeze(1)).float()[sel]
    sc = speed - speed.mean()
    gc = g - g.mean()
    denom = sc.norm() * gc.norm()
    if denom < 1e-12:
        return None
    return 1.0 - (sc * gc).sum() / denom


def rank_supervision_loss(
    rank_pred: torch.Tensor,
    local_id: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """WS1 supervision: predicted active rank ~ measured local intrinsic dimension.

    Huber on log1p so the canton-vs-municipality scale difference doesn't let
    thick units dominate, and single noisy TwoNN estimates can't blow up the
    gradient. Rows without a defined local ID (mask 0) are skipped.
    """
    keep = mask.bool() if mask is not None else torch.ones_like(
        rank_pred, dtype=torch.bool
    )
    if not keep.any():
        return None
    pred = rank_pred[keep].float().clamp_min(0.0).log1p()
    tgt = local_id[keep].float().clamp_min(0.0).log1p()
    return F.huber_loss(pred, tgt)


def texture_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Masked Huber on the texture composition axes (``TextureHead`` aux target).

    ``pred`` and ``target`` are (B, k) ordination-axis tensors; ``mask`` is a (B,)
    indicator that the row's cell has a defined composition (frames in low-data cells
    carry no target). Huber so a few noisy axes can't dominate the term. Returns
    ``None`` when no row has a target (keeps the combined loss finite, like the other
    optional terms). The target is location-derived but enters only here as supervision
    on z_img — never as an image->location input (sec.6.4 leakage contract).
    """
    if mask is not None:
        keep = mask.bool()
        if keep.dim() > 1:
            keep = keep.any(dim=-1)
        if not keep.any():
            return None
        pred = pred[keep]
        target = target[keep]
    if pred.numel() == 0:
        return None
    return F.huber_loss(pred.float(), target.float())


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
# Learned uncertainty weighting for the structured-sphere block terms
# ---------------------------------------------------------------------------
class UncertaintyWeighter(nn.Module):
    """Kendall & Gal (CVPR 2018) homoscedastic-uncertainty weighting over named
    terms, with EMA scale-normalization so terms of very different magnitude (the
    block Huber ~1e-3 vs the primary losses ~1) combine stably.

    total = Σ_i [ 0.5 * exp(-2·s_i) * (L_i / ema_i) + s_i ]   (s_i = log σ_i, learned)

    The learned s_i auto-balance the blocks (adding a semantic category = one more
    scalar, no hand-tuned weight — phase-6b, 2026-07-09). The EMA normalizes scale
    so the log σ optimization is well-conditioned. Params live here and must be
    added to the optimizer (train.py includes loss_fn.parameters()).
    """

    def __init__(self, names: list[str], ema_decay: float = 0.99):
        super().__init__()
        self.names = list(names)
        self.log_sigma = nn.ParameterDict(
            {n: nn.Parameter(torch.zeros(())) for n in self.names}
        )
        self.ema_decay = ema_decay
        for n in self.names:
            self.register_buffer(f"ema_{n}", torch.ones(()))

    def forward(self, losses: Mapping[str, torch.Tensor | None]) -> torch.Tensor:
        total = None
        for n in self.names:
            l = losses.get(n)
            if l is None:
                continue
            ema = getattr(self, f"ema_{n}")
            if self.training:
                ema.mul_(self.ema_decay).add_(
                    (1 - self.ema_decay) * l.detach().clamp_min(1e-8)
                )
            ln = l / ema.clamp_min(1e-8)                 # scale-normalized ~O(1)
            s = self.log_sigma[n]
            term = 0.5 * torch.exp(-2.0 * s) * ln + s
            total = term if total is None else total + term
        return total if total is not None else torch.zeros((), device=next(iter(
            (v for v in losses.values() if v is not None)), torch.zeros(())).device)


# ---------------------------------------------------------------------------
# Combined loss module
# ---------------------------------------------------------------------------
class JointLoss(nn.Module):
    """Compose InfoNCE (with optional geo soft targets) and Map-B cluster CE."""

    def __init__(self, cfg: JointLossConfig | None = None):
        super().__init__()
        self.cfg = cfg or JointLossConfig()
        # Learned uncertainty weighting over the block terms (phase-6b). When on,
        # it replaces the fixed veg/arch block weights (the adversary stays a
        # fixed-weight + λ-ramp min-max term — uncertainty weighting must not
        # auto-down-weight it). Params are optimized via loss_fn.parameters().
        # v2 char terms join the uncertainty weighting ONLY when their weight is set,
        # so a blocks-only run keeps exactly two learned log-sigmas.
        block_uw_names = ["veg_block", "arch_block"]
        if getattr(self.cfg, "veg_char_weight", 0.0) > 0.0:
            block_uw_names.append("veg_char")
        if getattr(self.cfg, "arch_char_weight", 0.0) > 0.0:
            block_uw_names.append("arch_char")
        self.block_uw = (
            UncertaintyWeighter(block_uw_names)
            if getattr(self.cfg, "uncertainty_weight_blocks", False)
            else None
        )

    def forward(
        self,
        out: JointForward,
        coords: torch.Tensor | None = None,
        cluster_labels: torch.Tensor | None = None,
        partition_labels: torch.Tensor | None = None,
        partition_weights: torch.Tensor | None = None,
        aux: Mapping[str, torch.Tensor] | None = None,
        aux_masks: Mapping[str, torch.Tensor] | None = None,
        coords_lv95: torch.Tensor | None = None,
        geo_sigma_row_scale: torch.Tensor | None = None,
    ) -> JointLossOutput:
        aux = aux or {}
        aux_masks = aux_masks or {}
        if (
            geo_sigma_row_scale is None
            and self.cfg.adaptive_geo_sigma
            and self.cfg.geo_sigma_m is not None
            and "localizability" in aux
        ):
            geo_sigma_row_scale = adaptive_sigma_scale(
                aux["localizability"],
                aux_masks.get("localizability"),
                self.cfg.adaptive_geo_strength,
            )
        # Kernel coords are LV95 METRES, batch-centered (pairwise distances are
        # translation-invariant; centering just keeps the fp32 magnitudes small).
        # NOT the normed coords: 1 normed unit = 250 km E but 175 km N, so a
        # normed-isotropic kernel is 1.43x anisotropic on the ground.
        geo_coords = None
        if self.cfg.geo_sigma_m is not None:
            if coords_lv95 is None:
                raise ValueError(
                    "coords_lv95 is required when geo_sigma_m is set: the geo "
                    "kernel is metric (metres), not normed-coord based"
                )
            geo_coords = coords_lv95.float()
            geo_coords = geo_coords - geo_coords.mean(dim=0, keepdim=True)
        info_nce, loss_a, loss_b, target_entropy = symmetric_info_nce(
            logits=out.logits,
            coords=geo_coords,
            geo_sigma=self.cfg.geo_sigma_m,
            geo_sigma_row_scale=geo_sigma_row_scale,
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

        # Interval-coverage calibration on the MDN (v2 retrain; default-off).
        cov_calib_loss: torch.Tensor | None = None
        if (
            out.density_params is not None
            and coords is not None
            and self.cfg.cov_calib_weight > 0.0
        ):
            cov_calib_loss = coverage_calibration_loss(
                out.density_params,
                coords,
                n_samples=self.cfg.cov_calib_samples,
                levels=tuple(self.cfg.cov_calib_levels),
                logp_temp=self.cfg.cov_calib_logp_temp,
                level_temp=self.cfg.cov_calib_level_temp,
            )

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

        # WS2a: density spread ranked by measured localizability.
        spread_loss: torch.Tensor | None = None
        if (
            self.cfg.spread_weight > 0.0
            and out.density_params is not None
            and "localizability" in aux
        ):
            spread_loss = density_spread_loss(
                out.density_params,
                aux["localizability"],
                aux_masks.get("localizability"),
                n_pairs=self.cfg.spread_pairs,
            )

        # WS2b: learned geographic gradient tracks the measured edge field.
        edge_loss: torch.Tensor | None = None
        if (
            self.cfg.edge_weight > 0.0
            and coords_lv95 is not None
            and "gradient" in aux
        ):
            edge_loss = edge_preservation_loss(
                out.z_ctx,
                coords_lv95,
                aux["gradient"],
                aux_masks.get("gradient"),
                max_dist_m=self.cfg.edge_max_dist_m,
            )

        # WS1: location-conditioned active rank vs measured local ID.
        rank_loss: torch.Tensor | None = None
        if (
            self.cfg.rank_weight > 0.0
            and out.rank_pred is not None
            and "local_id" in aux
        ):
            rank_loss = rank_supervision_loss(
                out.rank_pred, aux["local_id"], aux_masks.get("local_id")
            )

        # Texture composition: z_img -> local composition axes (leakage-safe aux target).
        texture_l: torch.Tensor | None = None
        if (
            self.cfg.texture_weight > 0.0
            and out.texture_pred is not None
            and "texture" in aux
        ):
            texture_l = texture_loss(
                out.texture_pred, aux["texture"], aux_masks.get("texture")
            )

        # Architecture attributes: identical contract (texture_loss is the generic
        # masked vector-Huber; only the target differs).
        arch_l: torch.Tensor | None = None
        if (
            self.cfg.arch_weight > 0.0
            and out.arch_pred is not None
            and "arch" in aux
        ):
            arch_l = texture_loss(out.arch_pred, aux["arch"], aux_masks.get("arch"))

        # Structured-sphere block supervision (texture_loss = generic masked Huber).
        # veg block over all frames; arch block masked to building-present (its aux
        # mask is arch_present, set in data.load_aux_targets).
        veg_block_l: torch.Tensor | None = None
        if (
            self.cfg.veg_block_weight > 0.0
            and out.veg_block_pred is not None
            and "veg_coords" in aux
        ):
            veg_block_l = texture_loss(out.veg_block_pred, aux["veg_coords"],
                                       aux_masks.get("veg_coords"))
        arch_block_l: torch.Tensor | None = None
        if (
            self.cfg.arch_block_weight > 0.0
            and out.arch_block_pred is not None
            and "arch_coords" in aux
        ):
            arch_block_l = texture_loss(out.arch_block_pred, aux["arch_coords"],
                                        aux_masks.get("arch_coords"))
        # v2 character terms: the SAME veg/arch block slices predict the patch-pooled
        # character targets (texture_loss = generic masked vector-Huber, like the blocks).
        veg_char_l: torch.Tensor | None = None
        if (
            self.cfg.veg_char_weight > 0.0
            and out.veg_char_pred is not None
            and "veg_char" in aux
        ):
            veg_char_l = texture_loss(out.veg_char_pred, aux["veg_char"],
                                      aux_masks.get("veg_char"))
        arch_char_l: torch.Tensor | None = None
        if (
            self.cfg.arch_char_weight > 0.0
            and out.arch_char_pred is not None
            and "arch_char" in aux
        ):
            arch_char_l = texture_loss(out.arch_char_pred, aux["arch_char"],
                                       aux_masks.get("arch_char"))
        # Source adversary: CE against the true source (the GRL inside the model
        # flips the gradient to the arch block, so the block is trained to CONFUSE
        # this classifier). None when no source-id aux / no adversary.
        source_adv_l: torch.Tensor | None = None
        if (
            self.cfg.source_adv_weight > 0.0
            and out.source_adv_logits is not None
            and "source_id" in aux
        ):
            source_adv_l = F.cross_entropy(
                out.source_adv_logits.float(), aux["source_id"].long()
            )

        total = self.cfg.info_nce_weight * info_nce
        if cluster_ce is not None:
            total = total + self.cfg.cluster_ce_weight * cluster_ce
        if density_nll is not None:
            total = total + self.cfg.density_weight * density_nll
        if cov_calib_loss is not None:
            total = total + self.cfg.cov_calib_weight * cov_calib_loss
        if coassoc_loss is not None:
            total = total + self.cfg.coassoc_weight * coassoc_loss
        if stability_loss is not None:
            total = total + self.cfg.stability_weight * stability_loss
        if spread_loss is not None:
            total = total + self.cfg.spread_weight * spread_loss
        if edge_loss is not None:
            total = total + self.cfg.edge_weight * edge_loss
        if rank_loss is not None:
            total = total + self.cfg.rank_weight * rank_loss
        if texture_l is not None:
            total = total + self.cfg.texture_weight * texture_l
        if arch_l is not None:
            total = total + self.cfg.arch_weight * arch_l
        block_terms = {
            "veg_block": veg_block_l, "arch_block": arch_block_l,
            "veg_char": veg_char_l, "arch_char": arch_char_l,
        }
        if self.block_uw is not None and any(v is not None for v in block_terms.values()):
            # learned uncertainty weighting replaces the fixed block weights (the
            # UncertaintyWeighter ignores names it wasn't constructed with)
            total = total + self.block_uw(block_terms)
        else:
            if veg_block_l is not None:
                total = total + self.cfg.veg_block_weight * veg_block_l
            if arch_block_l is not None:
                total = total + self.cfg.arch_block_weight * arch_block_l
            if veg_char_l is not None:
                total = total + self.cfg.veg_char_weight * veg_char_l
            if arch_char_l is not None:
                total = total + self.cfg.arch_char_weight * arch_char_l
        if source_adv_l is not None:
            total = total + self.cfg.source_adv_weight * source_adv_l

        return JointLossOutput(
            total=total,
            info_nce=info_nce,
            info_nce_img_to_ctx=loss_a,
            info_nce_ctx_to_img=loss_b,
            cluster_ce=cluster_ce,
            target_entropy=target_entropy,
            used_soft_targets=self.cfg.geo_sigma_m is not None,
            density_nll=density_nll,
            cov_calib=cov_calib_loss,
            coassoc=coassoc_loss,
            stability=stability_loss,
            density_spread=spread_loss,
            edge_preservation=edge_loss,
            rank_sup=rank_loss,
            texture=texture_l,
            arch=arch_l,
            veg_block=veg_block_l,
            arch_block=arch_block_l,
            veg_char=veg_char_l,
            arch_char=arch_char_l,
            source_adv=source_adv_l,
        )


__all__ = [
    "JointLoss",
    "JointLossConfig",
    "JointLossOutput",
    "adaptive_sigma_scale",
    "cluster_cross_entropy",
    "coassociation_contrastive_loss",
    "coverage_calibration_loss",
    "mdn_hpd_mass_at_truth",
    "density_spread_loss",
    "edge_preservation_loss",
    "texture_loss",
    "gaussian_geo_target",
    "mdn_log_prob",
    "mdn_nll",
    "mdn_spread_proxy",
    "pairwise_rank_loss",
    "rank_supervision_loss",
    "stability_bce",
    "stability_target",
    "symmetric_info_nce",
]
