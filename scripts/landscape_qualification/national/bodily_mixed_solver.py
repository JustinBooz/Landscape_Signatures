"""Matrix-free mixed second-order candidate for the original bodily-field H.

K = [[R, sqrt(lambda) B], [sqrt(lambda) B, -M]], B = S + kappa**2 M.
Eliminating the auxiliary variable gives H = R + lambda B M**-1 B.
The stiffness callback must implement the qualified difference-form action.
Block inverse callbacks must be fixed, linear, symmetric and positive definite
for ordinary preconditioned MINRES; this module does not certify that property
for a national multigrid implementation.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from typing import Callable

import numpy as np
import scipy.sparse.linalg as spla


VectorAction = Callable[[np.ndarray], np.ndarray]


def _vector(value, size: int, label: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f'{label} must be a finite float64 vector of length {size}')
    return array


@dataclass
class MixedOperator:
    M: object
    R: object
    stiffness: VectorAction
    lam: float
    kappa: float

    def __post_init__(self) -> None:
        if self.M.shape != self.R.shape or len(self.M.shape) != 2 or self.M.shape[0] != self.M.shape[1]:
            raise ValueError('M and R must be square and equal-sized')
        if not math.isfinite(self.lam) or self.lam <= 0 or not math.isfinite(self.kappa) or self.kappa <= 0:
            raise ValueError('lambda and kappa must be finite and positive')
        self.n = self.M.shape[0]
        self.g = math.sqrt(self.lam)

    def b_action(self, x: np.ndarray) -> np.ndarray:
        x = _vector(x, self.n, 'B input')
        return _vector(self.stiffness(x), self.n, 'stiffness output') + self.kappa**2 * (self.M @ x)

    def action(self, pair: np.ndarray) -> np.ndarray:
        pair = _vector(pair, 2*self.n, 'mixed input')
        x, t = pair[:self.n], pair[self.n:]
        return np.concatenate((self.R @ x + self.g*self.b_action(t),
                               self.g*self.b_action(x) - self.M @ t))

    def as_linear_operator(self) -> spla.LinearOperator:
        return spla.LinearOperator((2*self.n, 2*self.n), matvec=self.action, dtype=np.float64)

    def balanced_block_actions(self, alpha: float) -> tuple[VectorAction, VectorAction]:
        """SPD candidate blocks P1=R+alpha*g*B, P2=M+(g/alpha)*B.

        These actions do not alter K. Their inverse implementation and
        spectral adequacy require separate qualification on the bound graph.
        """
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError('alpha must be finite and positive')
        return (lambda x: self.R @ x + alpha*self.g*self.b_action(x),
                lambda t: self.M @ t + (self.g/alpha)*self.b_action(t))


@dataclass
class FixedBlockInverse:
    solve_p1: VectorAction
    solve_p2: VectorAction

    def action(self, pair: np.ndarray) -> np.ndarray:
        n = pair.size // 2
        pair = _vector(pair, 2*n, 'preconditioner input')
        x = _vector(self.solve_p1(pair[:n]), n, 'P1 inverse output')
        t = _vector(self.solve_p2(pair[n:]), n, 'P2 inverse output')
        out = np.concatenate((x, t))
        if not np.any(pair) and not np.any(out):
            return out
        if np.dot(pair, out) <= 0:
            raise FloatingPointError('nonpositive block-preconditioner energy')
        return out

    def as_linear_operator(self, n: int) -> spla.LinearOperator:
        return spla.LinearOperator((2*n, 2*n), matvec=self.action, dtype=np.float64)


def _write_candidate(prefix: Path | None, pair: np.ndarray, report: dict) -> None:
    if prefix is None:
        return
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    candidate = prefix.with_suffix('.npy')
    temp = prefix.with_suffix('.npy.tmp')
    with temp.open('wb') as handle:
        np.save(handle, pair, allow_pickle=False)
    os.replace(temp, candidate)
    receipt = prefix.with_suffix('.json')
    temp = prefix.with_suffix('.json.tmp')
    temp.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    os.replace(temp, receipt)


def solve_mixed(op: MixedOperator, rhs: np.ndarray, inverse: FixedBlockInverse,
                original_h: VectorAction, *, original_rtol: float = 1e-8,
                constraint_rtol: float = 1e-8, mixed_rtol: float = 1e-8,
                minres_rtol: float = 1e-9,
                maxiter: int = 300, max_restarts: int = 0,
                progress: Callable[[dict], None] | None = None,
                candidate_prefix: Path | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    """Run one MINRES candidate; accept only fresh original, constraint and mixed checks.

    `original_h` must independently apply R+lambda B M**-1 B with a fresh
    consistent-mass solve. It must not reuse the mixed recurrence or a lumped M.
    The returned report retains iteration-limit/breakdown evidence and the
    optional candidate files are written even when acceptance fails.
    """
    rhs = _vector(rhs, op.n, 'right-hand side')
    norm_rhs = float(np.linalg.norm(rhs))
    if norm_rhs == 0:
        raise ValueError('zero right-hand side is not a qualification case')
    if not (0 < original_rtol < 1 and 0 < constraint_rtol < 1 and 0 < mixed_rtol < 1 and
            0 < minres_rtol < 1 and maxiter > 0 and max_restarts >= 0):
        raise ValueError('invalid solver tolerances or iteration bound')
    mixed_rhs = np.concatenate((rhs, np.zeros(op.n, dtype=np.float64)))
    history = []
    latest = np.zeros(2*op.n, dtype=np.float64)

    def callback(pair: np.ndarray) -> None:
        np.copyto(latest, pair)
        item = {'iteration': len(history)+1,
                'fresh_mixed_relative_residual': float(np.linalg.norm(mixed_rhs-op.action(pair))/norm_rhs),
                'callback_original_H_relative_residual': float(np.linalg.norm(
                    rhs-_vector(original_h(pair[:op.n]), op.n, 'callback original H output'))/norm_rhs)}
        history.append(item)
        if progress is not None:
            progress(item)

    def fresh_checks(pair: np.ndarray) -> tuple[float, float, float]:
        x, t = pair[:op.n], pair[op.n:]
        original = float(np.linalg.norm(rhs-_vector(original_h(x), op.n, 'original H output'))/norm_rhs)
        gbx = op.g*op.b_action(x)
        mt = op.M @ t
        constraint = float(np.linalg.norm(gbx-mt)/max(np.linalg.norm(gbx), np.linalg.norm(mt), 1e-300))
        mixed = float(np.linalg.norm(mixed_rhs-op.action(pair))/norm_rhs)
        return original, constraint, mixed

    candidate = latest.copy()
    original_residual = constraint_residual = mixed_residual = None
    error = None
    info = None
    cycles = []
    for cycle in range(max_restarts+1):
        if len(history) >= maxiter:
            break
        np.copyto(latest, candidate)
        before = len(history)
        try:
            candidate, info = spla.minres(op.as_linear_operator(), mixed_rhs,
                                          x0=candidate if cycle else None,
                                          M=inverse.as_linear_operator(op.n),
                                          rtol=minres_rtol, maxiter=maxiter-len(history),
                                          callback=callback, check=True)
        except Exception as exc:
            candidate = latest.copy()
            error = {'type': type(exc).__name__, 'message': str(exc)}
        try:
            original_residual, constraint_residual, mixed_residual = fresh_checks(candidate)
        except Exception as exc:
            error = {'type': type(exc).__name__, 'message': f'fresh check: {exc}'}
            original_residual = constraint_residual = mixed_residual = None
        cycles.append({'cycle': cycle+1, 'iterations': len(history)-before,
                       'minres_info': info, 'fresh_original_H_relative_residual': original_residual,
                       'fresh_scaled_constraint_residual': constraint_residual,
                       'fresh_mixed_relative_residual': mixed_residual})
        if (error is None and original_residual is not None and math.isfinite(original_residual)
                and original_residual <= original_rtol and constraint_residual is not None
                and math.isfinite(constraint_residual) and constraint_residual <= constraint_rtol
                and mixed_residual is not None and math.isfinite(mixed_residual)
                and mixed_residual <= mixed_rtol):
            break
        if error is not None or len(history) == before:
            break
    x, t = candidate[:op.n], candidate[op.n:]
    accepted = (error is None and original_residual is not None and math.isfinite(original_residual)
                and original_residual <= original_rtol and constraint_residual is not None
                and math.isfinite(constraint_residual) and constraint_residual <= constraint_rtol
                and mixed_residual is not None and math.isfinite(mixed_residual)
                and mixed_residual <= mixed_rtol)
    report = {'schema': 'bodily_mixed_solver_candidate/1', 'accepted': bool(accepted),
              'minres_info': info, 'iterations': len(history), 'history': history,
              'cycles': cycles, 'total_cycles': len(cycles),
              'fresh_original_H_relative_residual': original_residual,
              'fresh_scaled_constraint_residual': constraint_residual,
              'fresh_mixed_relative_residual': mixed_residual,
              'original_rtol': original_rtol, 'constraint_rtol': constraint_rtol,
              'mixed_rtol': mixed_rtol,
              'minres_rtol': minres_rtol, 'maxiter': maxiter,
              'max_restarts': max_restarts, 'error': error}
    _write_candidate(candidate_prefix, candidate, report)
    return x, t, report


def minres_vector_forecast(n: int = 17_136_631, q: int = 64) -> dict:
    """Conservative float64 vector count from SciPy 1.17.1 minres source.

    At a mature iteration b,x,r1,r2,y,v,w,w1,w2 are nine distinct live
    2*n entries. The wrapper adds mixed_rhs, latest and the held candidate;
    matvec/preconditioner
    temporaries, sparse matrices and multigrid hierarchy are additional.
    """
    if n <= 0 or q <= 0:
        raise ValueError('positive n and q required')
    mixed = 2*n*8
    return {'scipy_version_inspected': '1.17.1',
            'scipy_minres_live_mixed_vector_equivalents': 9,
            'wrapper_additional_mixed_vector_equivalents': 3,
            'scalar_mixed_vector_bytes': mixed,
            'scalar_twelve_vector_bytes': 12*mixed,
            'q64_mixed_vector_bytes': q*mixed,
            'q64_twelve_vector_bytes': 12*q*mixed,
            'excludes': 'matvec/preconditioner temporaries, arrays in linear actions, sparse M/R, multigrid hierarchy and output'}
