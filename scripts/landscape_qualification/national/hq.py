"""Bound, batch-local recovery of frozen visual content/configuration coefficients.

This is an interface qualification, not a population or production certificate.
It never opens scores, photographs, model tensors or identity ledgers on its own.
Callers must separately authorize rows and bind the producing visual state.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np


def arrays_digest(scene_V: np.ndarray, scene_mean: np.ndarray) -> str:
    """Content identity includes shapes, dtype and bytes; no precision conversion."""
    digest = hashlib.sha256()
    for name, value in (("scene_V", scene_V), ("scene_mean", scene_mean)):
        a = np.asarray(value)
        if a.dtype != np.dtype("float64"):
            raise ValueError("Frozen transform arrays must retain float64 precision")
        digest.update(json.dumps([name, a.shape, a.dtype.str], separators=(",", ":")).encode())
        digest.update(np.ascontiguousarray(a).tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class TransformBinding:
    """Source identities supplied by the external release/score contract.

    ``visual_state_sha256`` identifies the patch-rotated visual state, not a
    geographic-head state or an unrotated trial checkpoint. These names are
    compared here; verifying the state/row producer belongs to the caller.
    """
    generation: str
    model_id: str
    visual_state_sha256: str
    axes_file_sha256: str
    arrays_sha256: str
    h: int
    q: int
    score_definition: str = "visual_raw_unscaled_row_scores_v1"

    def __post_init__(self):
        if not isinstance(self.generation, str) or not self.generation.strip():
            raise ValueError("An explicit source generation is required")
        for field in ("model_id", "visual_state_sha256", "axes_file_sha256", "arrays_sha256"):
            text = getattr(self, field)
            if not isinstance(text, str) or len(text) != 64 or any(c not in "0123456789abcdef" for c in text):
                raise ValueError(f"{field} must be a SHA-256 identity")
        if type(self.h) is not int or type(self.q) is not int or self.h <= 0 or self.q <= 0:
            raise ValueError("Explicit positive integer H and Q dimensions are required")
        if self.score_definition != "visual_raw_unscaled_row_scores_v1":
            raise ValueError("Only original unscaled visual scores are recoverable here")


@dataclass(frozen=True)
class RecoveredHQ:
    h: np.ndarray
    q: np.ndarray
    storage_error_bound_h: np.ndarray
    storage_error_bound_q: np.ndarray
    storage_kind: str
    binding: TransformBinding


def single_rounding_bound(stored: np.ndarray) -> np.ndarray:
    """Conservative componentwise error for one nearest FP16/FP32 cast.

    Includes subnormal rounding. This is NOT a bound for a mean of previously
    rounded values: cancellation can hide large constituent errors. It assumes
    IEEE nearest rounding without flushing subnormals; no overflow is accepted.
    """
    a = np.asarray(stored)
    if a.dtype not in (np.dtype("float16"), np.dtype("float32")):
        raise ValueError("Single-rounding bounds require FP16 or FP32 stored values")
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite/overflowed stored scores cannot be inverted")
    info = np.finfo(a.dtype)
    u = float(info.eps) / 2
    eta = float(info.smallest_subnormal) / 2
    return (u * np.abs(a.astype(np.float64)) + eta) / (1 - u)


class FrozenHQTransform:
    """Recover ``theta = z @ V.T + mean`` before splitting theta into H and Q.

    All coordinates must be retained. The infinity norm of ``V.T V - I`` is
    checked: a value below one proves full rank; a tight tolerance additionally
    justifies the transpose inverse to floating-point precision. No PCA rank
    truncation, score scaling, whitening, renaming or coefficient normalization
    is inferred. A zero *variance* axis remains invertible if V remains full.
    """
    def __init__(self, scene_V: np.ndarray, scene_mean: np.ndarray, binding: TransformBinding,
                 *, orthogonality_tolerance: float = 1e-10, max_batch_rows: int = 4096):
        if not isinstance(binding, TransformBinding):
            raise ValueError("Explicit transform binding is required")
        if not np.isfinite(orthogonality_tolerance) or not 0 < orthogonality_tolerance <= 1e-8:
            raise ValueError("Orthogonality tolerance must be positive and at most 1e-8")
        if type(max_batch_rows) is not int or max_batch_rows <= 0:
            raise ValueError("A positive bounded batch size is required")
        V, mean = np.asarray(scene_V), np.asarray(scene_mean)
        k = binding.h + binding.q
        if V.shape != (k, k) or mean.shape != (k,):
            raise ValueError("Full square H+Q transform and matching mean required; truncated scores cannot recover H/Q")
        if arrays_digest(V, mean) != binding.arrays_sha256:
            raise ValueError("Transform array content does not match its binding")
        if not np.isfinite(V).all() or not np.isfinite(mean).all():
            raise ValueError("Transform arrays must be finite")
        gram_error = V.T @ V - np.eye(k, dtype=np.float64)
        residual = float(np.max(np.sum(np.abs(gram_error), axis=1)))
        if residual > orthogonality_tolerance:
            raise ValueError("Transform is rank deficient, scaled, or not the bound orthonormal rotation")
        self._V, self._mean = V.copy(), mean.copy()
        self._V.flags.writeable = self._mean.flags.writeable = False
        self.binding, self.max_batch_rows = binding, max_batch_rows
        self.orthogonality_inf_error = residual
        self.rank = k  # certified by ||V.T V - I||_inf < 1, not covariance rank

    @classmethod
    def from_npz(cls, path: str | Path, binding: TransformBinding, **kwargs):
        """Verify complete small transform-file identity before loading arrays."""
        path = Path(path)
        # Axes are small; reject accidental feature-bank paths before reading.
        if path.stat().st_size > 256 * 2**20:
            raise ValueError("Transform file exceeds the 256 MiB interface bound")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
            if digest.hexdigest() != binding.axes_file_sha256:
                raise ValueError("Axes file identity mismatch")
            stream.seek(0)
            with np.load(stream, allow_pickle=False) as archive:
                return cls(archive["scene_V"], archive["scene_mean"], binding, **kwargs)

    def recover(self, scores: np.ndarray, *, binding: TransformBinding, storage_kind: str,
                score_error_bound: np.ndarray | None = None) -> RecoveredHQ:
        """Invert one authorized batch with explicit precision provenance.

        ``inference_float64``: fresh raw scene scores, storage error zero.
        ``view_float16``: one archived cast; compute its conservative bound.
        ``view_float32``: one cast of each complete visual score; compute its
        conservative bound. This covers score storage only, not upstream
        inference accuracy (which may include int8/FP16 model arithmetic).
        ``capture_mean_float32``: caller MUST supply a bound incorporating the
        constituent FP16 views, reduction and FP32 cast, not just the final mean.

        Returned bounds cover STORAGE error propagated through V.T only. They do
        not certify source inference accuracy, matrix multiplication roundoff,
        model identifiability, independent samples, or unseen-place transfer.
        """
        if binding != self.binding:
            raise ValueError("Score producer/transform binding mismatch")
        z = np.asarray(scores)
        if z.ndim != 2 or z.shape[1] != self.rank or not 0 < z.shape[0] <= self.max_batch_rows:
            raise ValueError("Expected a nonempty bounded row batch containing every frozen axis")
        dtypes = {"inference_float64": np.dtype("float64"), "view_float16": np.dtype("float16"),
                  "view_float32": np.dtype("float32"), "capture_mean_float32": np.dtype("float32")}
        if storage_kind not in dtypes or z.dtype != dtypes[storage_kind]:
            raise ValueError("Score dtype must match explicit supported storage provenance")
        if not np.isfinite(z).all():
            raise ValueError("Nonfinite/overflowed scores cannot be recovered")
        if storage_kind == "capture_mean_float32":
            if score_error_bound is None:
                raise ValueError("Capture means require bounds from their constituent rounded views")
            error = np.asarray(score_error_bound, dtype=np.float64)
            if error.shape != z.shape or not np.isfinite(error).all() or np.any(error < 0):
                raise ValueError("Storage error bound must be finite, nonnegative and score-shaped")
        else:
            if score_error_bound is not None:
                raise ValueError("Do not override the registered single-cast precision bound")
            error = (single_rounding_bound(z) if storage_kind in ("view_float16", "view_float32")
                     else np.zeros(z.shape))
        theta = z.astype(np.float64) @ self._V.T + self._mean
        propagated = error @ np.abs(self._V.T)
        if not np.isfinite(theta).all() or not np.isfinite(propagated).all():
            raise ValueError("Transform produced nonfinite coefficients or bounds")
        h = self.binding.h
        return RecoveredHQ(theta[:, :h], theta[:, h:], propagated[:, :h], propagated[:, h:],
                           storage_kind, self.binding)
