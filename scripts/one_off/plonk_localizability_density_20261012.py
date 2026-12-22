"""Continuous location densities conditioned on complete observed image latents.

API: ``ConditionalDensity(training_mean, training_rms, ...)(raw_z)`` and
``UnconditionalPrior(...)(batch_size)`` return the existing ``MDNParams``.
``log_prob(p, xy)`` accepts truth ``(B, 2)`` or per-row points ``(B, S, 2)``;
``shared=True`` accepts shared points ``(S, 2)`` and returns ``(B, S)``.
``sample(p, S, generator=...)`` returns ``(B, S, 2)``. ``estimate_entropy``
returns per-row (entropy, Monte Carlo standard error); ``hpd_truth_mass``
returns P[p(X) >= p(truth)]. ``scale_covariance(p, T)`` multiplies covariance
by T, equivalently the Cholesky factor by sqrt(T).

Locations must already use the caller's declared affine coordinate transform.
Log densities and differential entropies use natural logarithms in those
normalized units; conversion to physical area units belongs to the caller.
These are normalized densities over R^2, without clipping to a country mask.
The default 1e-5 Cholesky-diagonal floor is a numerical floor (1 metre when
one normalized unit is 100 km), not an asserted landscape resolution or a
lower bound on every covariance eigenvalue.

The conditional input is (z - training_mean) / training_rms, using one fixed
positive scalar RMS for *all* coordinates and rows. It preserves pairwise
raw Euclidean distances up to that common scale. All 2112 coordinates are
consumed by default: no truncation, whitening, per-coordinate scaling,
per-image normalization, or geographic covariates. The MLP learns the
conditional density; it does not redefine the input geometry.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F

from bidirectional_model.model import MDNParams


def _positive_float(value: float, name: str) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return value


def _initial_raw(
    n_components: int,
    initial_means: torch.Tensor | None,
    initial_scale: float,
    min_scale: float,
) -> torch.Tensor:
    if n_components < 1:
        raise ValueError("n_components must be >= 1")
    if initial_scale <= min_scale:
        raise ValueError("initial_scale must exceed min_scale")
    raw = torch.zeros(n_components, 6)
    if initial_means is None:
        # Break component symmetry. These are free learned parameters, not
        # permanently assigned geographic modes or regional boundaries.
        raw[:, 1:3] = torch.randn(n_components, 2) * initial_scale
    else:
        means = torch.as_tensor(initial_means, dtype=raw.dtype)
        if means.shape != (n_components, 2) or not torch.isfinite(means).all():
            raise ValueError("initial_means must be finite (n_components, 2)")
        raw[:, 1:3] = means
    positive = initial_scale - min_scale
    inverse_softplus = positive + math.log(-math.expm1(-positive))
    raw[:, 3:5] = inverse_softplus
    return raw


def _unpack(raw: torch.Tensor, min_scale: float) -> MDNParams:
    # Predict in model precision, then keep covariance arithmetic at least fp32.
    if raw.dtype in (torch.float16, torch.bfloat16):
        raw = raw.float()
    diag = F.softplus(raw[..., 3:5]) + min_scale
    zero = torch.zeros_like(raw[..., 5])
    scale_tril = torch.stack(
        (diag[..., 0], zero, raw[..., 5], diag[..., 1]), dim=-1
    ).reshape(*raw.shape[:-1], 2, 2)
    return MDNParams(logits=raw[..., 0], means=raw[..., 1:3], scale_tril=scale_tril)


class ConditionalDensity(nn.Module):
    """Image-only full-covariance Gaussian mixture; fixed scalar input rescaling.

    ``training_mean`` and the centered scalar ``training_rms`` must be computed
    from the training split only. They are persistent buffers in checkpoints.
    ``initial_means`` optionally seeds free component means from training-only
    coordinate centers; it is initialization, never a coordinate input.
    ``input_dim`` is an explicit schema check, defaulting to the complete 2112.
    An empty ``hidden_dims`` requests a linear mixture-parameter predictor.
    """

    def __init__(
        self,
        training_mean: torch.Tensor,
        training_rms: float | torch.Tensor,
        *,
        input_dim: int = 2112,
        n_components: int = 16,
        hidden_dims: Sequence[int] = (256, 128),
        min_scale: float = 1e-5,
        initial_scale: float = 0.5,
        initial_means: torch.Tensor | None = None,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.n_components = int(n_components)
        self.min_scale = _positive_float(min_scale, "min_scale")
        initial_scale = _positive_float(initial_scale, "initial_scale")
        mean = torch.as_tensor(training_mean, dtype=torch.float32).detach().clone()
        rms = torch.as_tensor(training_rms, dtype=torch.float32).detach().clone()
        if mean.shape != (self.input_dim,) or not torch.isfinite(mean).all():
            raise ValueError("training_mean must be a finite vector of input_dim values")
        if rms.numel() != 1 or not torch.isfinite(rms).all() or rms.item() <= 0:
            raise ValueError("training_rms must be one positive finite scalar")
        self.register_buffer("training_mean", mean)
        self.register_buffer("training_rms", rms.reshape(()))
        dims = [self.input_dim, *(int(d) for d in hidden_dims)]
        if any(d < 1 for d in dims):
            raise ValueError("input and hidden dimensions must be positive")
        layers: list[nn.Module] = []
        for left, right in zip(dims[:-1], dims[1:]):
            layers.extend((nn.Linear(left, right), nn.GELU()))
        self.features = nn.Sequential(*layers)
        self.output = nn.Linear(dims[-1], self.n_components * 6)
        raw = _initial_raw(self.n_components, initial_means, initial_scale, self.min_scale)
        with torch.no_grad():
            # Small nonzero weights allow gradients to reach every hidden layer
            # on the first step, while means start near the chosen centers.
            nn.init.normal_(self.output.weight, std=1e-3)
            self.output.bias.copy_(raw.flatten())

    def normalize_input(self, raw_z: torch.Tensor) -> torch.Tensor:
        if raw_z.ndim != 2 or raw_z.shape[1] != self.input_dim:
            raise ValueError(f"raw_z must be (B, {self.input_dim}), got {tuple(raw_z.shape)}")
        return (raw_z.to(dtype=self.training_mean.dtype) - self.training_mean) / self.training_rms

    def forward(self, raw_z: torch.Tensor) -> MDNParams:
        hidden = self.features(self.normalize_input(raw_z))
        raw = self.output(hidden).reshape(raw_z.shape[0], self.n_components, 6)
        return _unpack(raw, self.min_scale)


class UnconditionalPrior(nn.Module):
    """Learnable mixture reference with independent logits, means and full covariance."""

    def __init__(
        self,
        n_components: int = 16,
        *,
        min_scale: float = 1e-5,
        initial_scale: float = 0.5,
        initial_means: torch.Tensor | None = None,
    ):
        super().__init__()
        self.n_components = int(n_components)
        self.min_scale = _positive_float(min_scale, "min_scale")
        self.raw = nn.Parameter(_initial_raw(
            self.n_components, initial_means,
            _positive_float(initial_scale, "initial_scale"), self.min_scale,
        ))

    def forward(self, batch_size: int = 1) -> MDNParams:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        return _unpack(self.raw.unsqueeze(0).expand(batch_size, -1, -1), self.min_scale)


def _params(params: MDNParams) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    logits, means, scale = params.logits, params.means, params.scale_tril
    if logits.ndim != 2 or min(logits.shape) < 1:
        raise ValueError("logits must be (B, K) with B, K >= 1")
    if means.shape != (*logits.shape, 2) or scale.shape != (*logits.shape, 2, 2):
        raise ValueError("means / scale_tril must have shapes (B, K, 2) / (B, K, 2, 2)")
    dtype = torch.float64 if any(t.dtype == torch.float64 for t in (logits, means, scale)) else torch.float32
    return logits.to(dtype=dtype), means.to(dtype=dtype), scale.to(dtype=dtype)


def log_prob(
    params: MDNParams,
    locations: torch.Tensor,
    *,
    shared: bool = False,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Exact normalized 2-D mixture log density, with bounded point chunks.

    ``(B,2) -> (B,)``; ``(B,S,2) -> (B,S)``; when ``shared=True``,
    ``(S,2) -> (B,S)``. A shared set is explicit even when S happens to equal B.
    Component arithmetic uses fp64 when parameters are fp64, otherwise fp32.
    Each forward chunk uses O(B * min(S, chunk_size) * K) working memory;
    the returned tensor is O(B * S). Use no_grad for bounded evaluation since
    autograd otherwise retains each chunk's backward state. No location
    all-pairs distances or location covariance matrix are formed.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    logits, means, scale = _params(params)
    locations = locations.to(device=means.device, dtype=means.dtype)
    truth = not shared and locations.ndim == 2
    if shared:
        if locations.ndim != 2 or locations.shape[-1] != 2:
            raise ValueError("shared locations must be (S, 2)")
        locations = locations.unsqueeze(0)
    elif truth:
        if locations.shape != (logits.shape[0], 2):
            raise ValueError("truth locations must be (B, 2)")
        locations = locations.unsqueeze(1)
    elif locations.ndim != 3 or locations.shape[0] != logits.shape[0] or locations.shape[-1] != 2:
        raise ValueError("per-row locations must be (B, S, 2)")
    if locations.shape[1] == 0:
        return means.new_empty(logits.shape[0], 0)
    logweights = F.log_softmax(logits, dim=-1).unsqueeze(1)
    a = scale[:, None, :, 0, 0]
    b = scale[:, None, :, 1, 0]
    c = scale[:, None, :, 1, 1]
    lognormalizer = -math.log(2 * math.pi) - torch.log(a) - torch.log(c)
    chunks = []
    for start in range(0, locations.shape[1], chunk_size):
        points = locations[:, start:start + chunk_size]
        # Solve L u = x - mean explicitly; avoids forming/inverting Sigma.
        u = (points[:, :, None, 0] - means[:, None, :, 0]) / a
        v = ((points[:, :, None, 1] - means[:, None, :, 1]) - b * u) / c
        component = lognormalizer - 0.5 * (u.square() + v.square())
        chunks.append(torch.logsumexp(logweights + component, dim=-1))
    answer = torch.cat(chunks, dim=1)
    return answer[:, 0] if truth else answer


@torch.no_grad()
def sample(
    params: MDNParams,
    n_samples: int,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Independent non-reparameterized draws, shape (B, S, 2), using the supplied RNG.

    The generator must be on the same device as the mixture parameters. The
    caller controls RNG seeding; these functions never alter the global seed.
    """
    if n_samples < 1:
        raise ValueError("n_samples must be >= 1")
    logits, means, scale = _params(params)
    components = torch.multinomial(F.softmax(logits, dim=-1), n_samples, replacement=True, generator=generator)
    row = torch.arange(logits.shape[0], device=logits.device)[:, None]
    chosen_mean = means[row, components]
    chosen_scale = scale[row, components]
    eps = torch.randn(*chosen_mean.shape, device=means.device, dtype=means.dtype, generator=generator)
    return chosen_mean + torch.matmul(chosen_scale, eps.unsqueeze(-1)).squeeze(-1)


@torch.no_grad()
def estimate_entropy(
    params: MDNParams,
    n_samples: int,
    *,
    generator: torch.Generator | None = None,
    chunk_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Estimate E[-log p(X)] and its Monte Carlo standard error, both (B,).

    Samples are streamed in chunks. Standard error describes numerical Monte
    Carlo uncertainty only, not training, population or model uncertainty.
    At least two samples are required. Returned tensors are detached.
    """
    if n_samples < 2 or chunk_size < 1:
        raise ValueError("entropy requires n_samples >= 2 and chunk_size >= 1")
    logits, _, _ = _params(params)
    total = torch.zeros(logits.shape[0], dtype=torch.float64, device=logits.device)
    total_sq = torch.zeros_like(total)
    for start in range(0, n_samples, chunk_size):
        points = sample(params, min(chunk_size, n_samples - start), generator=generator)
        surprise = -log_prob(params, points, chunk_size=chunk_size).double()
        total += surprise.sum(dim=1)
        total_sq += surprise.square().sum(dim=1)
    mean = total / n_samples
    variance = ((total_sq - total.square() / n_samples) / (n_samples - 1)).clamp_min(0)
    return mean.to(logits.dtype), (variance / n_samples).sqrt().to(logits.dtype)


@torch.no_grad()
def hpd_truth_mass(
    params: MDNParams,
    truth: torch.Tensor,
    n_samples: int,
    *,
    generator: torch.Generator | None = None,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Estimate P[p(X) >= p(truth)] for each row; samples include all R^2 mass."""
    if n_samples < 1 or chunk_size < 1:
        raise ValueError("n_samples and chunk_size must be >= 1")
    logp_truth = log_prob(params, truth)
    if logp_truth.ndim != 1:
        raise ValueError("truth must be (B, 2)")
    count = torch.zeros_like(logp_truth, dtype=torch.int64)
    for start in range(0, n_samples, chunk_size):
        points = sample(params, min(chunk_size, n_samples - start), generator=generator)
        count += (log_prob(params, points, chunk_size=chunk_size) >= logp_truth[:, None]).sum(dim=1)
    return count.to(logp_truth.dtype) / n_samples


def scale_covariance(params: MDNParams, temperature: float | torch.Tensor) -> MDNParams:
    """Return parameters with Sigma' = temperature * Sigma; means/weights unchanged."""
    temp = torch.as_tensor(temperature, dtype=params.scale_tril.dtype, device=params.scale_tril.device)
    if temp.numel() != 1 or not torch.isfinite(temp).all() or temp.detach().item() <= 0:
        raise ValueError("temperature must be one positive finite scalar")
    return MDNParams(params.logits, params.means, params.scale_tril * temp.reshape(()).sqrt())
