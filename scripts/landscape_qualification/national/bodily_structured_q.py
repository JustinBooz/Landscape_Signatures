"""Exact coupled-Q normal action in component constant/deviation coordinates.

For each component root r, physical q_i = u_r + d_i, with d_r=0. The
observation Hessian retains its full 64-by-64 cross-coordinate blocks; the
spatial Alpha2 penalty is applied to each column with difference-form S and a
checked consistent-mass solve. Output is T.T times the physical normal action.

All national Q arrays are caller-owned: ``u``, ``out`` and ``physical_scratch``
are distinct float64 (n,64) arrays or memmaps. ``QObservationOperator`` itself
uses bounded capture/candidate tiles but the caller must bind/replay all fit
chunks on each action. This adapter allocates no implicit full (n,64) array.
Per-column spatial work keeps c, d, Sd and the mass solution (four n-scalar
arrays) and creates further n-scalar sparse-matvec/expression temporaries;
the mass solver and SciPy may use more. The mixed preconditioner uses one persistent 2n scalar RHS and a
transient 2n scalar factor result; factor.solve's internal memory is additional.
For n=17,136,631, each Q array is 8,773,955,072 bytes, each scalar array is
137,093,048 bytes, and the explicit preconditioner scratch peaks at four
scalar arrays (548,372,192 bytes). If coupled PCG owns its five work arrays,
this adapter adds one full-Q physical scratch, plus bounded observation tiles
and per-column scalar/mass/factor scratch. Caller-owned physical RHS and
residual output, when requested, each add another full-Q array.

The scalar mixed factor is applied only as a fixed preconditioner. Its
upper-left inverse block is SPD when its Schur complement T.T H T is SPD;
the coupled Q objective is never split into 64 independent solves. Lambda_Q
is explicit and is never inferred from the scalar factor's lambda.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np

from .bodily_mixed_direct import DirectStructuredMixed
from .bodily_metric_operator import Alpha2Action
from .bodily_q_action import AttachmentChunk, Q, QObservationOperator


def _array(a, n: int, label: str):
    arr = np.asarray(a)
    if arr.shape != (n, Q) or arr.dtype != np.float64:
        raise ValueError(f'{label} must be float64 ({n},{Q})')
    return arr


def _finite_q(a: np.ndarray, rows: int, label: str) -> None:
    for lo in range(0, a.shape[0], rows):
        if not np.isfinite(a[lo:min(lo + rows, a.shape[0])]).all():
            raise FloatingPointError(f'nonfinite {label}')


class StructuredQAction:
    """One bound, full-Q spatial-plus-observation action with ``out=`` storage."""

    def __init__(self, observation: QObservationOperator,
                 chunks_factory: Callable[[], Iterable[AttachmentChunk]],
                 metric: Alpha2Action, mixed: DirectStructuredMixed,
                 physical_scratch: np.ndarray, *, lambda_q: float,
                 mass_rtol: float = 1e-13, mass_maxiter: int = 100,
                 tile_rows: int = 8192):
        if observation.n_nodes != mixed.n or metric.n != mixed.n:
            raise ValueError('observation, metric and mixed factor node counts differ')
        if metric.M is not mixed.M or metric.S is not mixed.S:
            raise ValueError('metric M/S must be the same bound objects as mixed factor M/S')
        if metric.kappa != mixed.kappa:
            raise ValueError('metric and mixed kappa differ')
        if not np.isfinite(lambda_q) or lambda_q <= 0:
            raise ValueError('lambda_q must be finite and positive')
        if not 0 < mass_rtol < 1 or mass_maxiter < 1 or tile_rows < 1:
            raise ValueError('invalid mass solver or tile settings')
        self.observation = observation
        self.chunks_factory = chunks_factory
        self.metric = metric
        self.mixed = mixed
        self.n = mixed.n
        self.physical = _array(physical_scratch, self.n, 'physical_scratch')
        if not self.physical.flags.writeable:
            raise ValueError('physical_scratch is read-only')
        self.lambda_q = float(lambda_q)
        self.mass_rtol = float(mass_rtol)
        self.mass_maxiter = int(mass_maxiter)
        self.tile_rows = int(tile_rows)
        self.roots = mixed.coords.roots
        self.labels = mixed.coords.labels
        self.last_mass_diagnostics = None

    def _tiles(self):
        for lo in range(0, self.n, self.tile_rows):
            yield slice(lo, min(self.n, lo + self.tile_rows))

    def _reconstruct(self, u: np.ndarray) -> None:
        for sl in self._tiles():
            rows = np.arange(sl.start, sl.stop)
            roots = self.roots[self.labels[sl]]
            tile = self.physical[sl]
            tile[:] = u[sl]
            nonroot = rows != roots
            tile[nonroot] += u[roots[nonroot]]

    def _physical_normal(self, u: np.ndarray, out: np.ndarray) -> None:
        self._reconstruct(u)
        out[:] = 0.0  # QObservationOperator accumulates into its supplied output.
        self.observation.action_q(self.physical, self.chunks_factory(), out=out)
        if not self.observation.last_action_diagnostics['full_model_treatment_complete']:
            raise RuntimeError('Q observation lacks full-model connector treatment')
        diagnostics = []
        k2 = self.metric.kappa ** 2
        for j in range(Q):
            # Avoid cancellation of short-edge deviations in the spatial term.
            c = np.asarray(u[self.roots, j])[self.labels]
            d = np.array(u[:, j], dtype=np.float64, copy=True)
            d[self.roots] = 0.0
            sd = self.metric.stiffness(d)
            mass_solution = self.metric.solve_mass(
                sd, rtol=self.mass_rtol, maxiter=self.mass_maxiter)
            diagnostics.append(dict(self.metric.last_mass_solve))
            out[:, j] += self.lambda_q * (
                k2 * k2 * (self.metric.M @ c + self.metric.M @ d)
                + 2 * k2 * sd + self.metric.stiffness(mass_solution))
        self.last_mass_diagnostics = diagnostics

    def action(self, u: np.ndarray, out: np.ndarray) -> None:
        """Fill ``out = T.T (O + lambda_q Alpha2) T u``; no Q split."""
        u = _array(u, self.n, 'u')
        out = _array(out, self.n, 'out')
        if np.shares_memory(u, out) or np.shares_memory(u, self.physical) or np.shares_memory(out, self.physical):
            raise ValueError('u, out and physical_scratch must be distinct')
        self._physical_normal(u, out)
        # Root entries already contain their own physical derivative. Add each
        # nonroot derivative exactly once to its component root.
        for sl in self._tiles():
            rows = np.arange(sl.start, sl.stop)
            roots = self.roots[self.labels[sl]]
            nonroot = rows != roots
            if np.any(nonroot):
                values = np.array(out[sl][nonroot], copy=True)
                np.add.at(out, roots[nonroot], values)
        _finite_q(out, self.tile_rows, 'structured Q action')

    def physical_residual(self, u: np.ndarray, physical_rhs: np.ndarray,
                          out: np.ndarray) -> float:
        """Fresh original physical residual, separate from PCG's T.T residual.

        The supplied physical_rhs must be independently bound to the original
        physical equations; it is not reconstructed from a structured RHS.
        Returns ||physical_rhs - (O+lambda_q Alpha2)Tu||/||physical_rhs||.
        """
        u = _array(u, self.n, 'u')
        b = _array(physical_rhs, self.n, 'physical_rhs')
        out = _array(out, self.n, 'out')
        if any(np.shares_memory(a, c) for a, c in ((u, out), (u, self.physical),
                (b, out), (b, self.physical), (out, self.physical))):
            raise ValueError('physical residual arrays must be distinct')
        self._physical_normal(u, out)
        norm_b2 = 0.0
        norm_r2 = 0.0
        for sl in self._tiles():
            norm_b2 += float(np.einsum('ij,ij->', b[sl], b[sl]))
            np.subtract(b[sl], out[sl], out=out[sl])
            norm_r2 += float(np.einsum('ij,ij->', out[sl], out[sl]))
        if norm_b2 <= 0 or not np.isfinite(norm_b2 + norm_r2):
            raise FloatingPointError('invalid physical Q residual')
        return float(np.sqrt(norm_r2 / norm_b2))


class MixedUpperLeftPreconditioner:
    """Fixed scalar mixed-LU upper-left block, applied columnwise to residuals."""

    def __init__(self, mixed: DirectStructuredMixed):
        if mixed.factor is None:
            raise RuntimeError('numeric mixed LU is not admitted or ready')
        self.mixed = mixed
        self.factor_id = id(mixed.factor)
        self.n = mixed.n
        self.scaled_rhs = np.empty(2 * self.n, dtype=np.float64)

    def apply(self, residual: np.ndarray, out: np.ndarray) -> None:
        r = _array(residual, self.n, 'residual')
        out = _array(out, self.n, 'out')
        if np.shares_memory(r, out):
            raise ValueError('preconditioner input and output must be distinct')
        if id(self.mixed.factor) != self.factor_id:
            raise RuntimeError('mixed factor changed during fixed PCG preconditioning')
        _finite_q(r, 8192, 'Q preconditioner residual')
        e = self.mixed.equilibration
        for j in range(Q):
            np.multiply(e[:self.n], r[:, j], out=self.scaled_rhs[:self.n])
            self.scaled_rhs[self.n:] = 0.0
            solved = self.mixed.factor.solve(self.scaled_rhs)
            np.multiply(e[:self.n], solved[:self.n], out=out[:, j])
        _finite_q(out, 8192, 'mixed Q preconditioner result')
