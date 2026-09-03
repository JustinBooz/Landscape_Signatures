"""Dual-encoder for image embeddings <-> spatial context, the backbone of the
continuous Swiss landscape-signature field (see overview.md sec.6).

The shared joint sphere IS the continuous high-dimensional representation:
continuous Fourier-encoded coordinates aligned to DINOv3 visual signatures.
With the WS1-parameterized ``OrderedLatent`` attached, the sphere's dimensions
are importance-ordered (nested dropout) and ``RankHead`` predicts the
location-conditioned active rank — realizing the measured adaptive local
dimensionality (future_work.md WS4) instead of one fixed global width. The
Map-B cluster head is a demoted interpretive overlay (anchors on the
continuum, optional, never the primary output); the mixture-density head turns
the field into an exactly-evaluable, differentiable density p(location | image)
with no discretization.

Architecture
------------
EmbeddingTower : 4096 -> 1024 -> 512 -> 256, LayerNorm + GELU, L2-norm output.
ContextTower   : Fourier(coords) | numerics+masks | cat-embeds | hash-embeds | nuisance-embeds
                 -> concat -> 512 -> 512 -> 256, LayerNorm + GELU, L2-norm output.
Map-B head (shares the joint 256-D sphere); two modes:
  - ClusterSoftmaxHead : Linear(256, K) for K Leiden clusters (ship first).
  - VMFMixtureHead     : K vMF kernels with frozen mu_k initialized from medoids.
MDNHead (continuous density) : z_img -> K-component full-covariance Gaussian mixture
  over normalized LV95 coords in R^2. Continuous, differentiable, exactly evaluable.
  Conditions on z_img ONLY (image-derived), honoring the sec.6.4 leakage contract.

JointModel returns L2-normed projections z_img, z_ctx, the scaled logit matrix
B x B used by InfoNCE, (if a Map-B head is attached) per-row cluster logits, and
(if a density head is attached) the per-row mixture-density parameters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from .feature_spec import (
    CategoricalField,
    FeatureSpec,
    HashCategoricalField,
    NumericField,
)


# ---------------------------------------------------------------------------
# Feature encoders
# ---------------------------------------------------------------------------
class FourierFeatures(nn.Module):
    """Deterministic Fourier features over 2-D coordinates with log-spaced wavelengths.

    Frequencies are non-trainable. Each band contributes (sin, cos) for each axis,
    giving 4 * n_bands outputs per input. The parameter names refer to *wavelengths*
    (periods) in the same units as the input coordinates, not the Gaussian std
    used in random-Fourier-feature parameterizations (Tancik et al., NeurIPS 2020).
    """

    def __init__(self, n_bands: int, wavelength_min: float, wavelength_max: float):
        super().__init__()
        if not (0 < wavelength_min <= wavelength_max):
            raise ValueError(
                f"wavelength_min ({wavelength_min}) must be > 0 and <= "
                f"wavelength_max ({wavelength_max})"
            )
        # log-spaced wavelengths in input-coord units; ascending so freqs descend.
        wavelengths = torch.logspace(
            math.log10(wavelength_min), math.log10(wavelength_max), steps=n_bands
        )
        # angular frequencies in radians per unit
        freqs = (2.0 * math.pi) / wavelengths
        self.register_buffer("freqs", freqs, persistent=False)
        self.n_bands = n_bands

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        # coords: (B, 2) in normed [-1, 1]-ish range
        proj = coords.unsqueeze(-1) * self.freqs  # (B, 2, n_bands)
        return torch.cat([proj.sin(), proj.cos()], dim=-1).flatten(1)  # (B, 4*n_bands)


class CategoricalBank(nn.Module):
    """Bank of embedding tables for a list of categorical fields.

    Each table is sized (cardinality + 1) to reserve index 0 as the
    missing/unknown bucket; data values must live in 1..cardinality.
    """

    def __init__(self, fields: Iterable[CategoricalField]):
        super().__init__()
        fields = list(fields)
        self.names = [f.name for f in fields]
        self.embeddings = nn.ModuleDict(
            {f.name: nn.Embedding(f.cardinality + 1, f.embed_dim) for f in fields}
        )
        self.out_dim = sum(f.embed_dim for f in fields)

    def forward(self, cats: Mapping[str, torch.Tensor]) -> torch.Tensor:
        if not self.names:
            # Return a width-0 tensor on the right device for clean concat downstream.
            ref = next(iter(cats.values())) if cats else None
            device = ref.device if ref is not None else torch.device("cpu")
            batch = ref.shape[0] if ref is not None else 0
            return torch.empty(batch, 0, device=device)
        return torch.cat([self.embeddings[n](cats[n]) for n in self.names], dim=-1)


class HashEmbeddingBank(nn.Module):
    """Hash-modulo embedding tables for high-cardinality string fields.

    Hashing is done upstream in data.py (string -> int64 in [0, n_hash)).
    """

    def __init__(self, fields: Iterable[HashCategoricalField]):
        super().__init__()
        fields = list(fields)
        self.names = [f.name for f in fields]
        self.embeddings = nn.ModuleDict(
            {f.name: nn.Embedding(f.n_hash, f.embed_dim) for f in fields}
        )
        self.out_dim = sum(f.embed_dim for f in fields)

    def forward(self, hashes: Mapping[str, torch.Tensor]) -> torch.Tensor:
        if not self.names:
            ref = next(iter(hashes.values())) if hashes else None
            device = ref.device if ref is not None else torch.device("cpu")
            batch = ref.shape[0] if ref is not None else 0
            return torch.empty(batch, 0, device=device)
        return torch.cat([self.embeddings[n](hashes[n]) for n in self.names], dim=-1)


# ---------------------------------------------------------------------------
# MLP block
# ---------------------------------------------------------------------------
class MLPBlock(nn.Module):
    """LayerNorm -> Linear -> GELU. Optional residual via projection."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.lin = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.lin(self.norm(x)))


# ---------------------------------------------------------------------------
# Towers
# ---------------------------------------------------------------------------
class EmbeddingTower(nn.Module):
    """4096 -> 1024 -> 512 -> 256, L2-normed output."""

    def __init__(
        self,
        in_dim: int = 4096,
        hidden_dims: tuple[int, ...] = (1024, 512),
        out_dim: int = 256,
    ):
        super().__init__()
        dims = [in_dim, *hidden_dims, out_dim]
        self.blocks = nn.ModuleList(
            [MLPBlock(dims[i], dims[i + 1]) for i in range(len(dims) - 2)]
        )
        # Final projection: LayerNorm -> Linear, no activation (then L2-norm).
        self.final_norm = nn.LayerNorm(dims[-2])
        self.final = nn.Linear(dims[-2], dims[-1])
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Accept on-disk float16 embeddings without surprise CPU errors.
        # Under AMP autocast this is a free op; without autocast it materializes
        # one fp32 buffer at entry, which is well worth the halved PCIe traffic.
        if x.dtype == torch.float16:
            x = x.float()
        for blk in self.blocks:
            x = blk(x)
        x = self.final(self.final_norm(x))
        return F.normalize(x, dim=-1)


class ContextTower(nn.Module):
    """Spec-driven feature builder followed by an MLP, L2-normed output."""

    def __init__(
        self,
        spec: FeatureSpec,
        hidden_dims: tuple[int, ...] = (512, 512),
        out_dim: int = 256,
    ):
        super().__init__()
        self.spec = spec
        self.fourier = FourierFeatures(
            n_bands=spec.coord_fourier_bands,
            wavelength_min=spec.coord_fourier_wavelength_min,
            wavelength_max=spec.coord_fourier_wavelength_max,
        )
        self.cat_bank = CategoricalBank(spec.categoricals)
        self.hash_bank = HashEmbeddingBank(spec.hash_categoricals)
        self.nuisance_bank = CategoricalBank(spec.nuisance_categoricals)

        in_dim = spec.context_input_dim()
        dims = [in_dim, *hidden_dims, out_dim]
        self.blocks = nn.ModuleList(
            [MLPBlock(dims[i], dims[i + 1]) for i in range(len(dims) - 2)]
        )
        self.final_norm = nn.LayerNorm(dims[-2])
        self.final = nn.Linear(dims[-2], dims[-1])
        self.out_dim = out_dim

    def _numeric_features(
        self,
        nums: Mapping[str, torch.Tensor],
        masks: Mapping[str, torch.Tensor] | None,
    ) -> torch.Tensor:
        masks = masks or {}
        spec_nums: list[NumericField] = list(self.spec.numerics)
        if not spec_nums:
            ref = next(iter(nums.values())) if nums else None
            device = ref.device if ref is not None else torch.device("cpu")
            batch = ref.shape[0] if ref is not None else 0
            return torch.empty(batch, 0, device=device)
        parts: list[torch.Tensor] = []
        for n in spec_nums:
            v = nums[n.name]
            if n.nullable:
                m = masks[n.name].to(v.dtype)
                # m=1 means present, m=0 means missing; the value is expected to
                # already be zero-filled upstream so we don't leak garbage.
                parts.append(v.unsqueeze(-1))
                parts.append(m.unsqueeze(-1))
            else:
                parts.append(v.unsqueeze(-1))
        return torch.cat(parts, dim=-1)

    def forward(
        self,
        coords: torch.Tensor,
        nums: Mapping[str, torch.Tensor],
        num_masks: Mapping[str, torch.Tensor] | None,
        cats: Mapping[str, torch.Tensor],
        hash_cats: Mapping[str, torch.Tensor],
        nuisances: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        f_coord = self.fourier(coords)
        B = f_coord.shape[0]
        f_num = self._numeric_features(nums, num_masks)
        f_cat = self.cat_bank(cats)
        f_hash = self.hash_bank(hash_cats)
        f_nui = self.nuisance_bank(nuisances)
        # If the spec has no fields of a given kind AND the input dict is
        # empty, the bank/numeric-features returns a (0, 0) cpu tensor;
        # reshape it onto the coord's device with the right batch dim so
        # torch.cat works on GPU too.
        parts = []
        for p in (f_coord, f_num, f_cat, f_hash, f_nui):
            if p.shape[0] != B or p.device != f_coord.device:
                p = f_coord.new_empty(B, p.shape[1])
            parts.append(p)
        x = torch.cat(parts, dim=-1)
        for blk in self.blocks:
            x = blk(x)
        x = self.final(self.final_norm(x))
        return F.normalize(x, dim=-1)


# ---------------------------------------------------------------------------
# WS1-parameterized adaptive latent: ordered dimensions + location-conditioned rank
# ---------------------------------------------------------------------------
class OrderedLatent(nn.Module):
    """Nested-dropout ordering of the joint sphere (Rippel et al., ICML 2014).

    WS1 measured a flat continuum whose local intrinsic dimension varies by
    place (canton ~21 -> municipality ~11, adaptive thickness 2-4x the null)
    with local frames that ROTATE rather than nest — so the right latent is an
    *ordered* flat one (leading dims carry coarse shared structure, trailing
    dims local detail), NOT a hierarchy and NOT hyperbolic (future_work.md WS4).

    Training: per batch, sample a truncation rank m from a geometric
    distribution floored at ``min_rank``; zero dims >= m on BOTH towers (the
    same m, so InfoNCE compares matched prefixes) and re-L2-normalize. Every
    prefix of the latent is then itself a working representation, which is what
    makes a location-conditioned active rank meaningful at query time.

    Eval: identity (full rank). ``truncate`` serves rank-limited queries, e.g.
    truncating to ``RankHead``'s predicted local rank.

    Attach via ``JointModel(ordered_latent=...)``; ``None`` (default) is
    byte-identical to the fixed-width sphere.
    """

    def __init__(self, dim: int, min_rank: int = 16, geom_p: float = 0.02):
        super().__init__()
        if not (1 <= min_rank <= dim):
            raise ValueError(f"min_rank must be in [1, {dim}], got {min_rank}")
        if not (0.0 < geom_p < 1.0):
            raise ValueError(f"geom_p must be in (0, 1), got {geom_p}")
        self.dim = dim
        self.min_rank = min_rank
        self.geom_p = geom_p

    def sample_rank(self) -> int:
        """min_rank + Geometric(geom_p), capped at dim (cap mass keeps full rank common)."""
        # torch.Geometric counts FAILURES before the first success (support {0, 1, ...}),
        # so min_rank itself is reachable.
        g = int(torch.distributions.Geometric(probs=self.geom_p).sample().item())
        return min(self.min_rank + g, self.dim)

    @staticmethod
    def truncate(z: torch.Tensor, rank: int) -> torch.Tensor:
        """Keep the leading ``rank`` dims, zero the rest, re-L2-normalize."""
        if rank >= z.shape[-1]:
            return z
        mask = torch.zeros(z.shape[-1], device=z.device, dtype=z.dtype)
        mask[:rank] = 1.0
        return F.normalize(z * mask, dim=-1, eps=1e-8)

    def forward(self, z: torch.Tensor, rank: int | None = None) -> torch.Tensor:
        if rank is None:
            return z
        return self.truncate(z, rank)


class RankHead(nn.Module):
    """Location-conditioned active rank: z_ctx -> positive scalar local rank.

    Predicts how many leading ordered dimensions a *place* needs — the learned
    counterpart of WS1's per-unit intrinsic dimension, supervised by the
    measured ``local_id`` aux target (municipality/h3_r6 TwoNN at matched n).
    Reads z_ctx ONLY: it conditions capacity on location, which is the
    location->signature direction; no image->location leakage is possible.

    Output is softplus-positive and offset by ``min_rank`` so the prediction
    lives in [min_rank, inf); pair with ``OrderedLatent.truncate`` at query
    time (rounded, capped at the latent dim).
    """

    def __init__(self, in_dim: int, hidden_dim: int = 64, min_rank: int = 1):
        super().__init__()
        self.min_rank = float(min_rank)
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, z_ctx: torch.Tensor) -> torch.Tensor:
        return self.min_rank + F.softplus(self.net(z_ctx).squeeze(-1))  # (B,)


# ---------------------------------------------------------------------------
# Map-B heads on the shared 256-D sphere
# ---------------------------------------------------------------------------
class ClusterSoftmaxHead(nn.Module):
    """Linear classifier over Leiden clusters acting on the joint sphere.

    Inputs are L2-normed, so the linear weights act as per-cluster prototypes.
    """

    def __init__(self, in_dim: int, n_clusters: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, n_clusters, bias=True)
        self.n_clusters = n_clusters

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.linear(z)


class VMFMixtureHead(nn.Module):
    """Mixture of von Mises-Fisher kernels with frozen directions mu_k.

    The full vMF mixture posterior on the unit sphere S^{D-1} is:

        log p(c | z) = log pi_c + kappa_c <mu_c, z> + log C_D(kappa_c)
                        - logsumexp_{c'}[ log pi_{c'} + kappa_{c'} <mu_{c'}, z>
                                          + log C_D(kappa_{c'}) ]

    When kappa varies across clusters, the normalization constant log C_D(kappa_c)
    does NOT cancel in the softmax, so a head that returns only
    `kappa_c <mu_c, z>` is mis-specified (larger-kappa clusters get a free
    boost regardless of geometry).

    Rather than evaluate log C_D(kappa) — which involves modified Bessel
    functions and is awkward to keep differentiable — we expose a per-cluster
    learnable bias b_c. The bias is unconstrained and absorbs both the class
    prior log pi_c and the vMF normalizer log C_D(kappa_c):

        logit_c(z) = kappa_c <mu_c, z> + b_c.

    This is a faithful reparameterization of the full mixture posterior up to
    an additive constant that drops out under softmax. kappa_c retains its
    role as the concentration controlling how sharply z is pulled toward mu_c;
    b_c absorbs everything else.

    mu_k is L2-normed and frozen by default (initialised from medoids);
    kappa_k is a learnable per-cluster softplus-parameterised positive scalar;
    b_k is a learnable per-cluster scalar initialised at zero.
    """

    def __init__(
        self,
        mu_init: torch.Tensor,
        kappa_init: float = 10.0,
        learn_mu: bool = False,
        use_bias: bool = True,
    ):
        super().__init__()
        mu = F.normalize(mu_init, dim=-1)
        self.mu = nn.Parameter(mu, requires_grad=learn_mu)
        n_clusters, dim = mu.shape
        # Softplus-parameterised kappa, initialised to kappa_init.
        log_kappa = math.log(math.expm1(kappa_init))
        self.log_kappa_raw = nn.Parameter(torch.full((n_clusters,), log_kappa))
        if use_bias:
            self.bias = nn.Parameter(torch.zeros(n_clusters))
        else:
            self.register_parameter("bias", None)
        self.n_clusters = n_clusters
        self.in_dim = dim

    @property
    def kappa(self) -> torch.Tensor:
        return F.softplus(self.log_kappa_raw)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # (B, D) @ (D, K) -> (B, K), then per-cluster kappa-scale + bias.
        # Renormalize mu in case learn_mu=True drifted it.
        mu = F.normalize(self.mu, dim=-1)
        logits = (z @ mu.t()) * self.kappa.unsqueeze(0)
        if self.bias is not None:
            logits = logits + self.bias.unsqueeze(0)
        return logits


# ---------------------------------------------------------------------------
# Continuous mixture-density head: p(location | image) over normalized R^2
# ---------------------------------------------------------------------------
@dataclass
class MDNParams:
    """Per-row parameters of a full-covariance 2-D Gaussian mixture.

    All tensors carry a leading batch dim B and a component dim K.
    - ``logits``: (B, K) unnormalized mixture weights.
    - ``means``:  (B, K, 2) component means in normalized LV95 coords.
    - ``scale_tril``: (B, K, 2, 2) lower-triangular Cholesky factors L with
      Sigma = L Lᵀ (positive diagonal guaranteed by construction).

    Closed-form log-prob / sampling live in ``loss.mdn_log_prob`` and
    ``inference`` so this stays a plain parameter container.
    """
    logits: torch.Tensor
    means: torch.Tensor
    scale_tril: torch.Tensor


class MDNHead(nn.Module):
    """Mixture-Density head: continuous p(location | image) over normalized R^2.

    A K-component full-covariance Gaussian mixture in normalized LV95 coords,
    predicted from the joint-sphere image projection z_img. This is the
    continuous, differentiable, exactly-evaluable density that replaces a
    discrete grid (which would break differentiability at cell boundaries).
    Full 2x2 covariance lets a component align to oriented spatial spread
    (valley axes, lakeshores) rather than only axis-aligned blobs, so sharp,
    anisotropic structure survives — "differentiable" without "over-smoothed".

    Leakage contract (overview.md sec.6.4): conditions on z_img ALONE, which is a
    function of the image embedding only — no location-derived covariates.
    """

    def __init__(
        self,
        in_dim: int,
        n_components: int = 64,
        hidden_dim: int = 256,
        min_scale: float = 1e-3,
        hedge: bool = False,
        hedge_scale: float = 0.5,
    ):
        super().__init__()
        if n_components < 1:
            raise ValueError("n_components must be >= 1")
        self.n_components = n_components
        self.min_scale = float(min_scale)
        # Learned hedge (2026-07-06, phase-4): one FIXED broad component
        # (mean 0, isotropic scale `hedge_scale` in normed coords ~ most of CH)
        # whose mixture logit is predicted per image. The model then owns its
        # own "I can't localize this" mass — phase-3 showed the un-hedged
        # mixture sharpens onto train localities and its held-out NLL degrades
        # monotonically (best -1.37 at ~6k -> +1.04 at 99k); with a hedge, a
        # confident regional miss is bounded instead of unbounded, in TRAINING
        # (not patched post-hoc like the eval-side prior-floor).
        self.hedge = bool(hedge)
        self.hedge_scale = float(hedge_scale)
        # Per component: 1 mixture logit + 2 mean + 3 Cholesky (2 diag, 1 off);
        # +1 output for the hedge component's logit when enabled.
        self._per_comp = 6
        out_dim = n_components * self._per_comp + (1 if self.hedge else 0)
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, z: torch.Tensor) -> MDNParams:
        raw = self.net(z)
        hedge_logit = None
        if self.hedge:
            hedge_logit = raw[..., -1]
            raw = raw[..., :-1]
        raw = raw.view(-1, self.n_components, self._per_comp)
        logits = raw[..., 0]
        means = raw[..., 1:3]
        # Positive diagonal via softplus + floor; free off-diagonal term.
        diag = F.softplus(raw[..., 3:5]) + self.min_scale
        off = raw[..., 5]
        B = z.shape[0]
        scale_tril = z.new_zeros(B, self.n_components, 2, 2)
        scale_tril[..., 0, 0] = diag[..., 0]
        scale_tril[..., 1, 1] = diag[..., 1]
        scale_tril[..., 1, 0] = off
        if self.hedge:
            logits = torch.cat([logits, hedge_logit.unsqueeze(-1)], dim=-1)
            means = torch.cat([means, means.new_zeros(B, 1, 2)], dim=1)
            ht = means.new_zeros(B, 1, 2, 2)
            ht[..., 0, 0] = self.hedge_scale
            ht[..., 1, 1] = self.hedge_scale
            scale_tril = torch.cat([scale_tril, ht], dim=1)
        return MDNParams(logits=logits, means=means, scale_tril=scale_tril)


# ---------------------------------------------------------------------------
# Stability / boundary-ness head: per-image typicality from the ensemble
# ---------------------------------------------------------------------------
class StabilityHead(nn.Module):
    """Predicts a scalar per-image stability / typicality score from z_img.

    The target (built in ``loss.stability_target``) is how consistently an image
    co-clusters with its cluster-mates across the partition ensemble: high for
    "core" landscapes that survive every clustering config, low for "boundary"
    images sitting in a transition zone (Roestigraben, urban/rural fringe,
    lakeshore). This turns the continuum-vs-archipelago finding (s07g) into a
    queryable model output — landscape-transition detection rather than a caveat.

    Reads z_img only (the image-side projection), so it stays on the leakage-safe
    side of the sec.6.4 contract: it predicts a property of the *visual* clustering,
    not of location-derived sidecars. Returns a raw logit; apply a sigmoid for the
    [0, 1] score (``loss`` uses BCE-with-logits).
    """

    def __init__(self, in_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z).squeeze(-1)  # (B,)


# ---------------------------------------------------------------------------
# Texture head: local pattern-composition axes from the image projection
# ---------------------------------------------------------------------------
class TextureHead(nn.Module):
    """Predicts the local texture composition (k ordination axes) from z_img.

    Makes pattern composition a load-bearing dimension of the joint signature:
    supervising z_img to predict the full effort-corrected composition field (axes
    1..k — the alpine<->lowland gradient plus finer composition) bakes texture
    structure — which co-varies with culture and geography — into the shared sphere,
    alongside the LABES/geodata cultural aux targets. Composition's correlation with
    culture+geography is the POINT of a landscape signature, not a confound.

    Reads z_img ONLY => leakage-safe (sec.6.4): the composition is location-derived and
    enters as a SUPERVISION TARGET, never as an input to image->location. The gate
    (eval_texture_arch_gate) showed z_img predicts the composition out-of-block (axes 1-3
    R^2 0.16-0.62) — but that recovery is largely TOPOGRAPHY-coupled (axis_1 ~= an
    elevation gradient, r~0.75; elevation alone predicts axis_1 about as well as the image),
    and the stringent control (vs geo+NDVI+elevation) leaves only a small (~0.05)
    beyond-topography residual. So this head bakes in a real, geography-correlated composition
    target (the intended decomposition); it does NOT by itself establish that the *visible*
    texture adds texture signal beyond topography — that remains open (the L3 teacher).
    """

    def __init__(self, in_dim: int, n_axes: int, hidden_dim: int = 256):
        super().__init__()
        if n_axes < 1:
            raise ValueError("n_axes must be >= 1")
        self.n_axes = n_axes
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, n_axes),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)  # (B, n_axes)


# ---------------------------------------------------------------------------
# Structured sphere: semantic blocks + source-adversary (phase-6, 2026-07-09)
# ---------------------------------------------------------------------------
class _GradReverse(torch.autograd.Function):
    """Identity forward, negated-and-scaled gradient backward (DANN)."""
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = float(lambd)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return g.neg() * ctx.lambd, None


def grad_reverse(x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
    return _GradReverse.apply(x, lambd)


class SphereBlockHead(nn.Module):
    """Predicts a subspace-coordinate target from ONLY its block slice of the joint
    sphere — the supervision forces that semantic content (vegetation / architecture)
    into the designated dimensions, making the learned representation's axes
    interpretable and steerable rather than entangled across the whole sphere.
    """

    def __init__(self, block_dim: int, target_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(block_dim), nn.Linear(block_dim, hidden_dim),
            nn.GELU(), nn.Linear(hidden_dim, target_dim),
        )

    def forward(self, block: torch.Tensor) -> torch.Tensor:
        return self.net(block)


class SourceAdversary(nn.Module):
    """Gradient-reversal capture-source classifier on the architecture block: trains
    the block to make ``source`` UNpredictable (Ganin DANN), so the arch axis encodes
    building CHARACTER, not camera signature. The 2026-07-09 reorg showed the raw arch
    subspace splits communities by capture source — this removes that nuisance.
    """

    def __init__(self, block_dim: int, n_sources: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(block_dim), nn.Linear(block_dim, hidden_dim),
            nn.GELU(), nn.Linear(hidden_dim, n_sources),
        )

    def forward(self, block: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
        return self.net(grad_reverse(block, lambd))


# ---------------------------------------------------------------------------
# Joint model
# ---------------------------------------------------------------------------
@dataclass
class JointForward:
    z_img: torch.Tensor          # (B, D), L2-normed (prefix-truncated when ordered)
    z_ctx: torch.Tensor          # (B, D), L2-normed (prefix-truncated when ordered)
    logits: torch.Tensor         # (B, B), z_img @ z_ctx.T / tau, fp32
    tau: torch.Tensor            # scalar
    head_logits: torch.Tensor | None  # (B, K) if Map-B head is attached
    density_params: MDNParams | None = None  # if a density head is attached
    stability_logit: torch.Tensor | None = None  # (B,) if a stability head is attached
    rank_pred: torch.Tensor | None = None  # (B,) if a rank head is attached
    texture_pred: torch.Tensor | None = None  # (B, k) if a texture head is attached
    arch_pred: torch.Tensor | None = None  # (B, k) if an architecture head is attached
    veg_block_pred: torch.Tensor | None = None  # (B, veg_target) structured-sphere veg block
    arch_block_pred: torch.Tensor | None = None  # (B, arch_target) structured-sphere arch block
    veg_char_pred: torch.Tensor | None = None  # (B, veg_char_target) v2 veg-character block
    arch_char_pred: torch.Tensor | None = None  # (B, arch_char_target) v2 arch-character block
    source_adv_logits: torch.Tensor | None = None  # (B, n_sources) GRL source adversary
    active_rank: int | None = None  # this batch's sampled nested-dropout rank


class JointModel(nn.Module):
    """Dual encoder + optional heads.

    The Map-B cluster ``head`` is an *interpretive overlay* (anchors on the
    continuum), never the primary output — pass ``head=None`` to drop it
    entirely (WS4 demotion). ``ordered_latent``/``rank_head`` enable the
    WS1-parameterized adaptive latent; both default ``None`` so the fixed
    256-D sphere is byte-identical unless explicitly enabled.
    """

    def __init__(
        self,
        embedding_tower: EmbeddingTower,
        context_tower: ContextTower,
        head: nn.Module | None = None,
        density_head: nn.Module | None = None,
        stability_head: nn.Module | None = None,
        texture_head: nn.Module | None = None,
        arch_head: nn.Module | None = None,
        veg_block_head: SphereBlockHead | None = None,
        arch_block_head: SphereBlockHead | None = None,
        veg_char_block_head: SphereBlockHead | None = None,
        arch_char_block_head: SphereBlockHead | None = None,
        source_adversary: SourceAdversary | None = None,
        veg_block_dims: int = 0,
        arch_block_dims: int = 0,
        veg_char_target: int = 0,
        arch_char_target: int = 0,
        ordered_latent: OrderedLatent | None = None,
        rank_head: RankHead | None = None,
        tau_init: float = 0.07,
        tau_min: float = 0.01,
        tau_max: float = 1.0,
        source_adv_lambda: float = 1.0,
    ):
        super().__init__()
        assert embedding_tower.out_dim == context_tower.out_dim, (
            "embedding and context towers must share the joint-sphere dim"
        )
        if ordered_latent is not None and ordered_latent.dim != embedding_tower.out_dim:
            raise ValueError(
                f"ordered_latent.dim ({ordered_latent.dim}) must equal the "
                f"joint-sphere dim ({embedding_tower.out_dim})"
            )
        self.embedding_tower = embedding_tower
        self.context_tower = context_tower
        self.head = head
        self.density_head = density_head
        self.stability_head = stability_head
        self.texture_head = texture_head
        # Architecture twin of the texture head (same TextureHead module class):
        # z_img -> building-attribute axes (year, densities, footprint). The
        # targets are location-derived => supervision-only (sec.6.4), and the
        # recoverability gate showed building year has real beyond-geography
        # signal in z_img — measured headroom, unlike the texture aux.
        self.arch_head = arch_head
        # Structured sphere (phase-6): the first `veg_block_dims` dims are the
        # vegetation block, the next `arch_block_dims` the architecture block, the
        # rest is unconstrained. Block heads read ONLY their slice; the source
        # adversary reads the arch block. dims=0 => off, byte-identical.
        self.veg_block_head = veg_block_head
        self.arch_block_head = arch_block_head
        # v2 character heads: read the SAME veg/arch block slices as the block heads
        # above but predict NEW patch-pooled "character" targets, multi-tasking the
        # blocks. None (default) => byte-identical, no extra params.
        self.veg_char_block_head = veg_char_block_head
        self.arch_char_block_head = arch_char_block_head
        self.source_adversary = source_adversary
        self.veg_block_dims = int(veg_block_dims)
        self.arch_block_dims = int(arch_block_dims)
        self.veg_char_target = int(veg_char_target)
        self.arch_char_target = int(arch_char_target)
        self.source_adv_lambda = float(source_adv_lambda)
        if self.veg_block_dims + self.arch_block_dims > embedding_tower.out_dim:
            raise ValueError(
                f"veg+arch block dims ({self.veg_block_dims}+{self.arch_block_dims}) "
                f"exceed the joint-sphere dim ({embedding_tower.out_dim})"
            )
        self.ordered_latent = ordered_latent
        self.rank_head = rank_head
        # Learnable log-temperature; the exposed tau is exp(log_tau), clamped.
        self.log_tau = nn.Parameter(torch.tensor(math.log(tau_init)))
        self._tau_min = tau_min
        self._tau_max = tau_max

    @property
    def tau(self) -> torch.Tensor:
        return self.log_tau.exp().clamp(self._tau_min, self._tau_max)

    def forward(
        self,
        embeddings: torch.Tensor,
        coords: torch.Tensor,
        nums: Mapping[str, torch.Tensor],
        num_masks: Mapping[str, torch.Tensor] | None,
        cats: Mapping[str, torch.Tensor],
        hash_cats: Mapping[str, torch.Tensor],
        nuisances: Mapping[str, torch.Tensor],
    ) -> JointForward:
        z_img = self.embedding_tower(embeddings)
        z_ctx = self.context_tower(coords, nums, num_masks, cats, hash_cats, nuisances)

        # The heads and the logit matrix below run with autocast DISABLED. A bare
        # ``.float()`` is not enough: inside a bf16 autocast region, matmul/Linear
        # inputs are re-cast to bf16 regardless of their dtype, which quantized
        # the MDN means to ~0.4% relative (~1 km near the bbox edge) and the
        # InfoNCE logits likewise (2026-07-06 audit finding 3). The towers stay
        # under autocast — that is the intended mixed precision.
        def _no_amp():
            return torch.autocast(device_type=z_img.device.type, enabled=False)

        # Location-conditioned rank prediction reads the FULL z_ctx: the local
        # rank is a property of the place, not of this batch's sampled prefix.
        rank_pred = None
        if self.rank_head is not None:
            with _no_amp():
                rank_pred = self.rank_head(z_ctx.float())

        # Nested dropout (training only): one rank per batch, the SAME prefix on
        # both towers so InfoNCE compares matched sub-spheres; everything
        # downstream (heads included) consumes the truncated latent, making all
        # outputs prefix-robust for rank-limited queries.
        active_rank: int | None = None
        if self.ordered_latent is not None and self.training:
            active_rank = self.ordered_latent.sample_rank()
            z_img = self.ordered_latent.truncate(z_img, active_rank)
            z_ctx = self.ordered_latent.truncate(z_ctx, active_rank)

        tau = self.tau
        # fp32 logit matrix per the architecture spec (autocast disabled: see above)
        with _no_amp():
            logits = (z_img.float() @ z_ctx.float().t()) / tau.float()
        head_logits = self.head(z_img) if self.head is not None else None
        # Density head reads the image projection only (leakage contract). True
        # fp32 (autocast disabled) so the mixture means/scales are not bf16-
        # quantized and the Cholesky / log-prob downstream is numerically safe.
        density_params = None
        if self.density_head is not None:
            with _no_amp():
                density_params = self.density_head(z_img.float())
        # Stability head also reads the image projection only (leakage-safe);
        # true fp32 so the BCE downstream is stable.
        stability_logit = None
        if self.stability_head is not None:
            with _no_amp():
                stability_logit = self.stability_head(z_img.float())
        # Texture head reads the image projection only (leakage-safe); true fp32
        # for a numerically stable regression target.
        texture_pred = None
        if self.texture_head is not None:
            with _no_amp():
                texture_pred = self.texture_head(z_img.float())
        # Architecture head: identical contract to the texture head.
        arch_pred = None
        if self.arch_head is not None:
            with _no_amp():
                arch_pred = self.arch_head(z_img.float())
        # Structured-sphere blocks: each head reads ONLY its slice of z_img, so the
        # supervision forces vegetation / architecture into those dims. The source
        # adversary reads the arch block (GRL) to strip capture-source. fp32.
        veg_block_pred = None
        arch_block_pred = None
        veg_char_pred = None
        arch_char_pred = None
        source_adv_logits = None
        if (
            self.veg_block_head is not None
            or self.arch_block_head is not None
            or self.veg_char_block_head is not None
            or self.arch_char_block_head is not None
        ):
            with _no_amp():
                zf = z_img.float()
                if self.veg_block_head is not None:
                    veg_block_pred = self.veg_block_head(zf[:, : self.veg_block_dims])
                # v2 veg-character head reads the SAME veg block slice.
                if self.veg_char_block_head is not None:
                    veg_char_pred = self.veg_char_block_head(zf[:, : self.veg_block_dims])
                if self.arch_block_head is not None or self.arch_char_block_head is not None:
                    ab = zf[:, self.veg_block_dims : self.veg_block_dims + self.arch_block_dims]
                    if self.arch_block_head is not None:
                        arch_block_pred = self.arch_block_head(ab)
                        if self.source_adversary is not None:
                            source_adv_logits = self.source_adversary(ab, self.source_adv_lambda)
                    # v2 arch-character head reuses the SAME arch block slice `ab`.
                    if self.arch_char_block_head is not None:
                        arch_char_pred = self.arch_char_block_head(ab)
        return JointForward(
            z_img=z_img,
            z_ctx=z_ctx,
            logits=logits,
            tau=tau,
            head_logits=head_logits,
            density_params=density_params,
            stability_logit=stability_logit,
            rank_pred=rank_pred,
            texture_pred=texture_pred,
            arch_pred=arch_pred,
            veg_block_pred=veg_block_pred,
            arch_block_pred=arch_block_pred,
            veg_char_pred=veg_char_pred,
            arch_char_pred=arch_char_pred,
            source_adv_logits=source_adv_logits,
            active_rank=active_rank,
        )

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
