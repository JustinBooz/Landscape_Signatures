"""Exact scalar H normal action with an explicitly approximate auxiliary AMG inverse.

The fitted objective is never mass-lumped.  The preconditioner uses one
observation-shifted second-order graph operator and two symmetric V cycles.
Its quality has to be measured; unlike an exact solve with the lumped fourth-
order matrix, it has no asserted national spectral bound.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Callable

import numpy as np
import scipy.sparse as sp
from scipy.sparse import csgraph
from scipy.sparse.linalg import LinearOperator, cg

try:
    from .bodily_metric_operator import Alpha2Action
except ImportError:  # direct execution / tests from repository root
    from bodily_metric_operator import Alpha2Action


def _csr_bytes(a: sp.spmatrix) -> int:
    return int(a.data.nbytes + a.indices.nbytes + a.indptr.nbytes)


@dataclass(frozen=True)
class AMGGuard:
    max_levels: int = 16
    max_coarse: int = 20_000
    max_operator_complexity: float = 5.0
    max_coarse_nnz: int = 2_000_000
    max_coarse_component: int = 2_048
    max_coarse_dense_fill_bytes: int = 1_000_000_000
    max_estimated_build_bytes: int = 24 * 2**30


def forecast_amg_build_bytes(n: int, graph_nnz: int, r_nnz: int,
                             guard: AMGGuard = AMGGuard()) -> dict:
    """Conservative admission forecast, not a measurement or factor guarantee.

    Count retained M, S, R, B, a 5x-B hierarchy/setup allowance and 12
    double-precision vectors.  A run must still monitor actual peak RSS.
    """
    if min(n, graph_nnz, r_nnz) < 0:
        raise ValueError('negative matrix dimensions')
    csr = lambda nnz: 12 * nnz + 4 * (n + 1)  # float64 data, int32 indices
    retained = 2 * csr(graph_nnz) + csr(r_nnz) + csr(graph_nnz)
    allowance = 5 * csr(graph_nnz) + 12 * 8 * n
    return dict(n=n, graph_nnz=graph_nnz, r_nnz=r_nnz,
                estimated_live_bytes=retained + allowance,
                guard_bytes=guard.max_estimated_build_bytes,
                admitted=(retained + allowance <= guard.max_estimated_build_bytes),
                scope='retained CSR + 5x B hierarchy/setup allowance + 12 scalar vectors; excludes fit cache and GPU copies')


class HNormal:
    """Float64 R + lambda * exact consistent-mass alpha-2 graph precision."""

    def __init__(self, R: sp.csr_matrix, metric: Alpha2Action, lam: float):
        if not sp.issparse(R) or R.shape != (metric.n, metric.n):
            raise ValueError('R must be a sparse square matrix over original node IDs')
        if not math.isfinite(lam) or lam <= 0:
            raise ValueError('lambda must be finite and positive')
        self.R = R.tocsr().astype(np.float64, copy=False)
        self.metric = metric
        self.lam = float(lam)
        self.n = metric.n
        if not np.isfinite(self.R.data).all():
            raise ValueError('nonfinite observation Gram')
        # Cheap structural symmetry check; full PSD follows attachment construction.
        asym = self.R - self.R.T
        if asym.nnz and np.max(np.abs(asym.data)) > 1e-10 * max(1.0, np.max(np.abs(self.R.data))):
            raise ValueError('R is not symmetric')

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, np.float64)
        if x.shape != (self.n,):
            raise ValueError('wrong scalar vector size')
        return self.R @ x + self.lam * self.metric(x, rtol=1e-10)

    def aslinearoperator(self) -> LinearOperator:
        return LinearOperator((self.n, self.n), matvec=self, dtype=np.float64)

    def objective(self, x: np.ndarray, rhs: np.ndarray) -> float:
        """Quadratic normal objective excluding observation-only constant."""
        return 0.5 * float(np.dot(x, self(x))) - float(np.dot(rhs, x))


class AuxiliaryAMG:
    """One hierarchy for B=S+kappa²M+diag(sqrt(D*diag(R)/lambda)).

    A symmetric V cycle G approximates B^-1.  G D G / lambda is then a
    graph-aware symmetric preconditioner.  It is approximate and the R shift
    only uses diag(R); the actual H action keeps the full R and consistent M.
    """

    def __init__(self, normal: HNormal, guard: AMGGuard = AMGGuard()):
        try:
            import pyamg
        except ImportError as exc:
            raise RuntimeError('PyAMG is required for auxiliary national preconditioning') from exc
        self.normal = normal
        self.guard = guard
        m, s, r = normal.metric.M, normal.metric.S, normal.R
        forecast = forecast_amg_build_bytes(normal.n, int(s.nnz), int(r.nnz), guard)
        if not forecast['admitted']:
            raise MemoryError(f'AMG setup forecast exceeds declared guard: {forecast}')
        self.forecast = forecast
        self.d = np.asarray(m.sum(axis=1), np.float64).ravel()
        if np.any(self.d <= 0):
            raise ValueError('AMG requires positive-mass nodes; massless isolates need an explicit active-subspace solve')
        rdiag = np.asarray(r.diagonal(), np.float64)
        if np.any(rdiag < -1e-12):
            raise ValueError('R diagonal must be nonnegative')
        safe_d = np.where(self.d > 0, self.d, 1.0)
        shift = np.sqrt(safe_d * np.maximum(rdiag, 0) / normal.lam)
        shift[(self.d == 0) & (rdiag == 0)] = 1.0
        b = (s + normal.metric.kappa**2 * m + sp.diags(shift, format='csr')).tocsr()
        b.sort_indices()
        self.b_nnz = int(b.nnz)
        self.b_bytes = _csr_bytes(b)
        if self.b_bytes > guard.max_estimated_build_bytes // 4:
            raise MemoryError('B itself exceeds one-quarter of the setup guard')
        start = time.monotonic()
        self.ml = pyamg.smoothed_aggregation_solver(
            b, B=np.ones((normal.n, 1), dtype=np.float64),
            symmetry='hermitian', max_levels=guard.max_levels,
            max_coarse=guard.max_coarse, keep=False,
            presmoother=('gauss_seidel', {'sweep': 'forward'}),
            postsmoother=('gauss_seidel', {'sweep': 'backward'}),
            coarse_solver='splu')
        self.build_seconds = time.monotonic() - start
        self.levels = len(self.ml.levels)
        self.level_nnz = [int(level.A.nnz) for level in self.ml.levels]
        self.operator_complexity = sum(self.level_nnz) / max(1, self.level_nnz[0])
        if self.operator_complexity > guard.max_operator_complexity:
            raise MemoryError(f'AMG operator complexity {self.operator_complexity:.2f} exceeds guard')
        coarse = self.ml.levels[-1].A.tocsr()
        self.coarse_nnz = int(coarse.nnz)
        if self.coarse_nnz > guard.max_coarse_nnz:
            raise MemoryError('coarse matrix nnz exceeds sparse LU guard')
        _, labels = csgraph.connected_components(coarse, directed=False)
        sizes = np.bincount(labels)
        self.coarse_largest_component = int(sizes.max())
        # Dense upper bound for L and U storage; sparse factors should be smaller.
        self.coarse_dense_fill_forecast_bytes = int(16 * np.dot(sizes.astype(np.int64), sizes.astype(np.int64)))
        if self.coarse_largest_component > guard.max_coarse_component or \
                self.coarse_dense_fill_forecast_bytes > guard.max_coarse_dense_fill_bytes:
            raise MemoryError(f'coarse component/fill forecast exceeds sparse LU guard: {self.receipt()}')
        self.cycle = self.ml.aspreconditioner(cycle='V')

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, np.float64)
        y = self.cycle @ x
        return (self.cycle @ (self.d * y)) / self.normal.lam

    def aslinearoperator(self) -> LinearOperator:
        n = self.normal.n
        return LinearOperator((n, n), matvec=self, dtype=np.float64)

    def receipt(self) -> dict:
        return dict(method='observation-shifted auxiliary second-order PyAMG; two symmetric V cycles',
                    exact_H_unchanged=True, spectral_bound_claimed=False,
                    forecast=self.forecast, b_nnz=self.b_nnz, b_bytes=self.b_bytes,
                    levels=self.levels, level_nnz=self.level_nnz,
                    operator_complexity=self.operator_complexity,
                    coarse_nnz=self.coarse_nnz,
                    coarse_largest_component=self.coarse_largest_component,
                    coarse_dense_fill_forecast_bytes=self.coarse_dense_fill_forecast_bytes,
                    build_seconds=self.build_seconds)


def solve_scalar(normal: HNormal, rhs: np.ndarray, preconditioner: AuxiliaryAMG,
                 *, rtol: float = 1e-8, maxiter: int = 300,
                 checkpoint_every: int = 25,
                 callback: Callable[[dict], None] | None = None) -> tuple[np.ndarray, dict]:
    """CG with periodic exact fresh residuals; a failed fresh check never passes."""
    rhs = np.asarray(rhs, np.float64)
    if rhs.shape != (normal.n,) or not np.isfinite(rhs).all():
        raise ValueError('invalid rhs')
    if not (0 < rtol < 1) or maxiter < 1 or checkpoint_every < 1:
        raise ValueError('invalid stopping configuration')
    norm_rhs = max(float(np.linalg.norm(rhs)), 1e-300)
    history = []
    count = 0
    start = time.monotonic()

    def cb(xk):
        nonlocal count
        count += 1
        if count == 1 or count % checkpoint_every == 0:
            # Fresh normal action also verifies inner mass solves.
            rel = float(np.linalg.norm(rhs - normal(xk)) / norm_rhs)
            item = dict(iteration=count, fresh_relative_residual=rel,
                        elapsed_s=time.monotonic() - start)
            history.append(item)
            if callback is not None:
                callback(item)

    x, info = cg(normal.aslinearoperator(), rhs, M=preconditioner.aslinearoperator(),
                 rtol=rtol, atol=0.0, maxiter=maxiter, callback=cb)
    fresh = float(np.linalg.norm(rhs - normal(x)) / norm_rhs)
    obj = normal.objective(x, rhs)
    report = dict(iterations=count, scipy_info=int(info), fresh_relative_residual=fresh,
                  requested_rtol=rtol, converged=bool(info == 0 and fresh <= rtol),
                  normal_objective=obj, elapsed_s=time.monotonic() - start,
                  checkpoints=history, mass_solve_last=normal.metric.last_mass_solve)
    return x, report
