"""Two fresh-checked physical-B chain solves as a variable H preconditioner.

The consistent mass and original fourth-order H action are unchanged. D=M1
appears only in the auxiliary approximation B^-1 D B^-1 / lambda.
"""
from __future__ import annotations

import time
from typing import Callable
import numpy as np
from scipy.sparse.linalg import LinearOperator, cg

try:
    from .bodily_stable_chain_preconditioner import StablePhysicalChainB
except ImportError:
    from bodily_stable_chain_preconditioner import StablePhysicalChainB


class _FreshTarget(Exception):
    def __init__(self, reduced_solution):
        self.reduced_solution = reduced_solution.copy()


class ChainAuxInverse:
    """Variable preconditioner; use only with flexible outer Krylov.

    The reduced Krylov operator is the stable difference-form Schur action.
    The assembled reduced CSR is permitted only in `cycle` as an AMG aid.
    Acceptance uses a fresh full-node physical-B residual after reconstruction.
    """

    def __init__(self, chain: StablePhysicalChainB, mass_row: np.ndarray,
                 lam: float, cycle: LinearOperator, *, inner_rtol: float = 1e-8,
                 inner_maxiter: int = 200, check_every: int = 5,
                 stop_check: Callable[[], None] | None = None):
        if not isinstance(chain, StablePhysicalChainB):
            raise TypeError('expected stable physical chain B')
        d = np.asarray(mass_row, np.float64)
        if d.shape != (chain.n,) or not np.isfinite(d).all() or np.any(d <= 0):
            raise ValueError('positive M row sums required')
        if not np.isfinite(lam) or lam <= 0 or not 0 < inner_rtol <= 1e-8:
            raise ValueError('invalid lambda or inner target')
        if inner_maxiter < 1 or check_every < 1:
            raise ValueError('invalid inner bounds')
        if cycle.shape != chain.reduced_for_amg.shape:
            raise ValueError('AMG cycle/reduced operator shape mismatch')
        self.chain, self.d, self.lam, self.cycle = chain, d, float(lam), cycle
        self.inner_rtol, self.inner_maxiter, self.check_every = inner_rtol, inner_maxiter, check_every
        self.stop_check = stop_check
        self.A = LinearOperator(cycle.shape, matvec=chain.reduced_action, dtype=np.float64)
        self.last_solves: list[dict] = []
        self.total_calls = 0

    def _solve_B(self, rhs: np.ndarray, stage: int) -> np.ndarray:
        if self.stop_check is not None:
            self.stop_check()
        b = np.asarray(rhs, np.float64)
        if b.shape != (self.chain.n,) or not np.isfinite(b).all():
            raise ValueError('invalid physical B right-hand side')
        norm = float(np.linalg.norm(b))
        start = time.monotonic()
        if norm == 0:
            rec = dict(stage=stage, iterations=0, scipy_info=0,
                       fresh_physical_relative_residual=0.0,
                       reduced_relative_residual=0.0, elapsed_s=time.monotonic()-start,
                       status='zero_rhs')
            self.last_solves.append(rec)
            return np.zeros_like(b)
        state = self.chain.condense_rhs(b)
        count = 0
        checkpoints = []

        def fresh(xr):
            x = self.chain.reconstruct(xr, b)
            r = b - self.chain.action(x)
            return x, float(np.linalg.norm(r) / norm)

        def callback(xr):
            nonlocal count
            count += 1
            if self.stop_check is not None and (count == 1 or count % self.check_every == 0):
                self.stop_check()
            if count == 1 or count % self.check_every == 0:
                _, rel = fresh(xr)
                checkpoints.append(dict(iteration=count, physical_relative_residual=rel))
                if not np.isfinite(rel):
                    raise FloatingPointError('nonfinite inner physical B residual')
                if rel <= self.inner_rtol:
                    raise _FreshTarget(xr)

        try:
            xr, info = cg(self.A, state.reduced_rhs, M=self.cycle,
                          rtol=min(self.inner_rtol * .1, 1e-12), atol=0.0,
                          maxiter=self.inner_maxiter, callback=callback)
        except _FreshTarget as done:
            xr, info = done.reduced_solution, 'fresh_physical_target'
        except Exception as exc:
            self.last_solves.append(dict(stage=stage, iterations=count,
                elapsed_s=time.monotonic()-start, checkpoints=checkpoints,
                status='interrupted_or_failed', error_type=type(exc).__name__,
                error=str(exc)))
            raise
        x, rel = fresh(xr)
        reduced_residual = state.reduced_rhs - self.chain.reduced_action(xr)
        reduced_rel = float(np.linalg.norm(reduced_residual) /
                            max(np.linalg.norm(state.reduced_rhs), 1e-300))
        rec = dict(stage=stage, iterations=count, scipy_info=info,
                   fresh_physical_relative_residual=rel,
                   reduced_relative_residual=reduced_rel,
                   elapsed_s=time.monotonic()-start,
                   checkpoints=checkpoints,
                   status='passed' if np.isfinite(rel) and rel <= self.inner_rtol else 'failed')
        self.last_solves.append(rec)
        if rec['status'] != 'passed':
            raise RuntimeError(f'chain physical B stage did not reach fresh target: {rec}')
        if float(np.dot(b, x)) <= 0:
            rec['status'] = 'nonpositive_energy'
            raise RuntimeError(f'chain B inverse lost positive energy: {rec}')
        return x

    def __call__(self, rhs: np.ndarray) -> np.ndarray:
        self.last_solves = []
        self.total_calls += 1
        first = self._solve_B(np.asarray(rhs, np.float64), stage=1)
        second = self._solve_B(self.d * first, stage=2)
        return second / self.lam
