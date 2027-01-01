"""Exact frozen H/Q geographic loss from retained capture sufficient statistics.

For each capture row r, ``cells[r, c]`` is the capture-weighted distribution
over the 64 observed cells. With ``A_c = [I_H, B_c]`` and ``f = [a, q]``, the
cached target is ``d1 - 2 h @ f + f @ M(cells) @ f`` where
``M(cells) = sum_c cells[c] A_c.T @ A_c``. The data weight is exactly
``weight * delta``. The frozen W projection is already present in cached h;
this module never opens image features, scene scores, or the cache itself.

``BasisMoments`` stores exact spatial-basis Grams. It uses O(64 P² + P K)
memory for P basis columns and K=H+Q, never an N×N or N×K×K matrix.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

import numpy as np


CELLS = 64


def _as_f64(name: str, value: np.ndarray, shape: tuple[int | None, ...]) -> np.ndarray:
    a = np.asarray(value, dtype=np.float64)
    if a.ndim != len(shape) or any(s is not None and a.shape[i] != s for i, s in enumerate(shape)):
        raise ValueError(f"{name} must have shape {shape}; got {a.shape}")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} contains non-finite values")
    return a


def _weights(weight: np.ndarray, delta: np.ndarray, n: int) -> np.ndarray:
    w = _as_f64("weight", weight, (n,))
    d = np.asarray(delta)
    if d.shape != (n,) or d.dtype != np.dtype("bool"):
        raise ValueError("delta must be a boolean vector matching the rows")
    if (w < 0).any():
        raise ValueError("weight must be nonnegative")
    return w * d


class FrozenFieldQuadratic:
    """The frozen ``M(cells)`` action in original coefficient order ``[H, Q]``."""

    def __init__(self, B: np.ndarray):
        b = _as_f64("B", B, (CELLS, None, None))
        self.B = b
        self.H, self.Q = b.shape[1:]
        self.K = self.H + self.Q
        self.Bcat = np.ascontiguousarray(b.transpose(1, 0, 2).reshape(self.H, CELLS * self.Q))
        self.Kd = np.einsum("chp,chq->cpq", b, b, optimize=True)
        self.Kdflat = self.Kd.reshape(CELLS, self.Q * self.Q)

    def _cells(self, cells: np.ndarray) -> np.ndarray:
        c = _as_f64("cells", cells, (None, CELLS))
        if (c < -1e-12).any() or not np.allclose(c.sum(axis=1), 1.0, rtol=0, atol=1e-9):
            raise ValueError("each cell row must be a nonnegative distribution summing to one")
        return c

    def apply(self, cells: np.ndarray, f: np.ndarray) -> np.ndarray:
        """Return M_r f_r in O(N·64·H·Q), without forming a dense per-row M."""
        c = self._cells(cells)
        v = _as_f64("f", f, (len(c), self.K))
        if self.Q == 0:
            return v.copy()
        a, q = v[:, : self.H], v[:, self.H :]
        top = a + (c[:, :, None] * q[:, None, :]).reshape(len(c), CELLS * self.Q) @ self.Bcat.T
        cross = np.einsum("nc,ncq->nq", c, (a @ self.Bcat).reshape(len(c), CELLS, self.Q))
        cb = (c @ self.Kdflat).reshape(len(c), self.Q, self.Q)
        bottom = cross + np.einsum("npq,nq->np", cb, q, optimize=True)
        return np.concatenate((top, bottom), axis=1)

    def row_loss(self, cells: np.ndarray, h: np.ndarray, d1: np.ndarray, f: np.ndarray) -> np.ndarray:
        mf = self.apply(cells, f)
        hh = _as_f64("h", h, mf.shape)
        dd = _as_f64("d1", d1, (len(mf),))
        return dd - 2.0 * np.einsum("nk,nk->n", hh, f) + np.einsum("nk,nk->n", mf, f)

    def weighted_terms(
        self, cells: np.ndarray, h: np.ndarray, d1: np.ndarray,
        weight: np.ndarray, delta: np.ndarray, f: np.ndarray,
    ) -> dict[str, float]:
        loss = self.row_loss(cells, h, d1, f)
        g = _weights(weight, delta, len(loss))
        total = float(g @ loss)
        mass = float(g.sum())
        return {"data_sum": total, "mass": mass, "G": total / mass if mass > 0 else float("nan")}

    def gradient_f(
        self, cells: np.ndarray, h: np.ndarray, weight: np.ndarray,
        delta: np.ndarray, f: np.ndarray,
    ) -> np.ndarray:
        mf = self.apply(cells, f)
        hh = _as_f64("h", h, mf.shape)
        return 2.0 * _weights(weight, delta, len(mf))[:, None] * (mf - hh)


@dataclass
class BasisMoments:
    """Exact reusable normal-equation statistics for a fixed regional basis."""

    gram0: np.ndarray       # P × P, sum g phi phi^T
    gram_cells: np.ndarray  # 64 × P × P, sum g cells_c phi phi^T
    rhs: np.ndarray         # P × (H+Q), sum g phi h^T
    d1_sum: float           # sum g d1
    mass: float             # sum g

    @classmethod
    def from_blocks(
        cls, blocks: Iterable[Mapping[str, np.ndarray]], field: FrozenFieldQuadratic,
        *, max_gram_bytes: int = 1 << 30,
    ) -> "BasisMoments":
        """Accumulate each supplied row block once; callers enforce region/split access."""
        out = None
        for block in blocks:
            phi = _as_f64("phi", block["phi"], (None, None))
            n, p = phi.shape
            if (CELLS + 1) * p * p * 8 > max_gram_bytes:
                raise MemoryError("64 cell Grams exceed max_gram_bytes")
            cells = field._cells(block["cells"])
            if len(cells) != n:
                raise ValueError("phi and cells row counts differ")
            h = _as_f64("h", block["h"], (n, field.K))
            d1 = _as_f64("d1", block["d1"], (n,))
            g = _weights(block["weight"], block["delta"], n)
            if out is None:
                out = cls(np.zeros((p, p)), np.zeros((CELLS, p, p)), np.zeros((p, field.K)), 0.0, 0.0)
            elif out.gram0.shape != (p, p):
                raise ValueError("basis column count changed between blocks")
            out.gram0 += phi.T @ (g[:, None] * phi)
            for c in range(CELLS):
                out.gram_cells[c] += phi.T @ ((g * cells[:, c])[:, None] * phi)
            out.rhs += phi.T @ (g[:, None] * h)
            out.d1_sum += float(g @ d1)
            out.mass += float(g.sum())
        if out is None:
            raise ValueError("no blocks supplied")
        return out

    def action(self, U: np.ndarray, field: FrozenFieldQuadratic, ridge: float = 0.0) -> np.ndarray:
        """Return ``sum g phi phi.T U M(cells) + ridge U`` exactly."""
        p = self.gram0.shape[0]
        u = _as_f64("U", U, (p, field.K))
        if ridge < 0 or not np.isfinite(ridge):
            raise ValueError("ridge must be finite and nonnegative")
        ua, uq = u[:, : field.H], u[:, field.H :]
        top = self.gram0 @ ua
        bottom = np.zeros((p, field.Q))
        for c in range(CELLS):
            gc = self.gram_cells[c]
            if field.Q:
                gq = gc @ uq
                top += gq @ field.B[c].T
                bottom += gc @ (ua @ field.B[c]) + gq @ field.Kd[c]
        return np.concatenate((top, bottom), axis=1) + ridge * u

    def objective(self, U: np.ndarray, field: FrozenFieldQuadratic, ridge: float = 0.0) -> float:
        u = _as_f64("U", U, (self.gram0.shape[0], field.K))
        action = self.action(u, field, ridge)
        return self.d1_sum - 2.0 * float(np.sum(u * self.rhs)) + float(np.sum(u * action))

    def gradient(self, U: np.ndarray, field: FrozenFieldQuadratic, ridge: float = 0.0) -> np.ndarray:
        return 2.0 * (self.action(U, field, ridge) - self.rhs)
