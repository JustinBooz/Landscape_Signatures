"""Dual-encoder for image embeddings <-> spatial context, the backbone of the
continuous Swiss landscape-signature field (see overview.md sec.6).

The shared 256-D joint sphere IS the continuous high-dimensional representation:
continuous Fourier-encoded coordinates aligned to DINOv3 visual signatures. The
Map-B cluster head provides interpretable anchors (a partition of the field); the
mixture-density head turns the field into an exactly-evaluable, differentiable
density p(location | image) with no discretization.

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
    ):
        super().__init__()
        if n_components < 1:
            raise ValueError("n_components must be >= 1")
        self.n_components = n_components
        self.min_scale = float(min_scale)
        # Per component: 1 mixture logit + 2 mean + 3 Cholesky (2 diag, 1 off).
        self._per_comp = 6
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, n_components * self._per_comp),
        )

    def forward(self, z: torch.Tensor) -> MDNParams:
        raw = self.net(z).view(-1, self.n_components, self._per_comp)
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
# Joint model
# ---------------------------------------------------------------------------
@dataclass
class JointForward:
    z_img: torch.Tensor          # (B, D), L2-normed
    z_ctx: torch.Tensor          # (B, D), L2-normed
    logits: torch.Tensor         # (B, B), z_img @ z_ctx.T / tau, fp32
    tau: torch.Tensor            # scalar
    head_logits: torch.Tensor | None  # (B, K) if Map-B head is attached
    density_params: MDNParams | None = None  # if a density head is attached
    stability_logit: torch.Tensor | None = None  # (B,) if a stability head is attached


class JointModel(nn.Module):
    def __init__(
        self,
        embedding_tower: EmbeddingTower,
        context_tower: ContextTower,
        head: nn.Module | None = None,
        density_head: nn.Module | None = None,
        stability_head: nn.Module | None = None,
        tau_init: float = 0.07,
        tau_min: float = 0.01,
        tau_max: float = 1.0,
    ):
        super().__init__()
        assert embedding_tower.out_dim == context_tower.out_dim, (
            "embedding and context towers must share the joint-sphere dim"
        )
        self.embedding_tower = embedding_tower
        self.context_tower = context_tower
        self.head = head
        self.density_head = density_head
        self.stability_head = stability_head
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
        tau = self.tau
        # fp32 logit matrix per the architecture spec
        logits = (z_img.float() @ z_ctx.float().t()) / tau.float()
        head_logits = self.head(z_img) if self.head is not None else None
        # Density head reads the image projection only (leakage contract). Run it
        # in fp32 so the Cholesky / log-prob downstream is numerically safe even
        # under bf16 autocast.
        density_params = (
            self.density_head(z_img.float()) if self.density_head is not None else None
        )
        # Stability head also reads the image projection only (leakage-safe) and
        # runs in fp32 so the BCE downstream is stable under bf16 autocast.
        stability_logit = (
            self.stability_head(z_img.float()) if self.stability_head is not None else None
        )
        return JointForward(
            z_img=z_img,
            z_ctx=z_ctx,
            logits=logits,
            tau=tau,
            head_logits=head_logits,
            density_params=density_params,
            stability_logit=stability_logit,
        )

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
