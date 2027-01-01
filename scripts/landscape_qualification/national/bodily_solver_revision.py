"""Bounded numerical candidates for the unchanged national alpha-2 normal system.

The mixed operator is an exact symmetric reformulation, with no mass inverse
inside its action.  Its scaling is a congruence, so it does not change the
solution or the observation normalizer.  The auxiliary B solves are a *tested
candidate* for flexible right preconditioning, not a convergence claim.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Callable

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, cg

try:
    from .bodily_conditional_solver import HNormal, AuxiliaryAMG
except ImportError:
    from bodily_conditional_solver import HNormal, AuxiliaryAMG


def national_memory_count(n: int, m_nnz: int, s_nnz: int, r_nnz: int,
                          restart: int = 20) -> dict:
    """Lower-bound live float64/int32 count; excludes GPU and AMG setup scratch."""
    if min(n, m_nnz, s_nnz, r_nnz) < 0 or restart < 1:
        raise ValueError('negative dimensions or invalid restart')
    csr = lambda nnz: 12 * nnz + 4 * (n + 1)
    scalar = 8 * n
    return dict(n=n, scalar_vector_bytes=scalar, mixed_vector_bytes=2 * scalar,
                retained_m_s_r_bytes=csr(m_nnz) + csr(s_nnz) + csr(r_nnz),
                explicit_mixed_block_csr_lower_bytes=3 * csr(s_nnz) + csr(m_nnz),
                scalar_fgmres_basis_bytes=(2 * restart + 1) * scalar,
                mixed_fgmres_basis_bytes=(2 * restart + 1) * 2 * scalar,
                note='FGMRES basis counts V[restart+1] and Z[restart]; add residual, work, AMG hierarchy and setup scratch')


@dataclass(frozen=True)
class MixedScale:
    rho: float
    alpha: float
    kappa: float
    lam: float


class BalancedMixed:
    """Mass-whitened K with Schur complement equal to the original H.

    Physical K = [[C, alpha*S], [alpha*S, -rho*M]],
    C = R + lambda*(kappa**4*M + 2*kappa**2*S),
    alpha**2/rho = lambda.  The scaled action is
    diag(W,W) K diag(W,W) / rho, W=diag(M*1)**(-1/2).
    The right-hand side is (W*b/rho, 0) and physical x=W*u.
    """

    def __init__(self, normal: HNormal, rho: float):
        if not math.isfinite(rho) or rho <= 0:
            raise ValueError('rho must be positive and finite')
        self.normal = normal
        self.n = normal.n
        self.scale = MixedScale(float(rho), math.sqrt(normal.lam * rho),
                                normal.metric.kappa, normal.lam)
        m = normal.metric.M
        d = np.asarray(m.sum(axis=1), np.float64).ravel()
        if np.any(d <= 0):
            raise ValueError('mixed scaling requires positive mass; isolate subspace must be handled explicitly')
        self.w = 1.0 / np.sqrt(d)

    def physical_action(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
        if x.shape != (self.n,) or y.shape != (self.n,):
            raise ValueError('wrong mixed vector size')
        met = self.normal.metric
        sc = self.scale
        sx = met.stiffness(x)
        sy = met.stiffness(y)
        top = (self.normal.R @ x + sc.lam * sc.kappa**4 * (met.M @ x)
               + 2 * sc.lam * sc.kappa**2 * sx + sc.alpha * sy)
        bottom = sc.alpha * sx - sc.rho * (met.M @ y)
        return top, bottom

    def __call__(self, uv: np.ndarray) -> np.ndarray:
        uv = np.asarray(uv, np.float64)
        if uv.shape != (2 * self.n,):
            raise ValueError('wrong scaled mixed vector size')
        top, bottom = self.physical_action(self.w * uv[:self.n], self.w * uv[self.n:])
        return np.concatenate((self.w * top / self.scale.rho,
                               self.w * bottom / self.scale.rho))

    def rhs(self, b: np.ndarray) -> np.ndarray:
        b = np.asarray(b, np.float64)
        if b.shape != (self.n,):
            raise ValueError('wrong scalar rhs size')
        return np.concatenate((self.w * b / self.scale.rho,
                               np.zeros(self.n, np.float64)))

    def solution(self, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        uv = np.asarray(uv, np.float64)
        if uv.shape != (2 * self.n,):
            raise ValueError('wrong scaled mixed vector size')
        return self.w * uv[:self.n], self.w * uv[self.n:]

    def aslinearoperator(self) -> LinearOperator:
        return LinearOperator((2 * self.n, 2 * self.n), matvec=self, dtype=np.float64)

    def fresh_residuals(self, uv: np.ndarray, b: np.ndarray) -> dict:
        """Report mixed and original Schur residuals separately.

        A small mixed residual alone is insufficient: its bottom block can be
        amplified by S*M^-1 when projected back into the original normal.
        """
        b = np.asarray(b, np.float64)
        x, y = self.solution(uv)
        top, bottom = self.physical_action(x, y)
        mixed_rhs = self.rhs(b)
        mixed_rel = np.linalg.norm(mixed_rhs - self(uv)) / max(np.linalg.norm(mixed_rhs), 1e-300)
        schur_rel = np.linalg.norm(b - self.normal(x)) / max(np.linalg.norm(b), 1e-300)
        return dict(mixed_relative_residual=float(mixed_rel),
                    original_schur_relative_residual=float(schur_rel),
                    physical_top_relative_residual=float(np.linalg.norm(b - top) / max(np.linalg.norm(b), 1e-300)),
                    physical_bottom_norm=float(np.linalg.norm(bottom)))


class ConvergedAuxiliary:
    """Variable right preconditioner: two independently checked B solves.

    B uses the existing observation shift and AMG hierarchy.  Each solve is
    driven to a fresh residual; the outer method must be flexible (FGMRES),
    since inner CG iteration counts can vary between calls.
    """

    def __init__(self, normal: HNormal, auxiliary: AuxiliaryAMG,
                 *, inner_rtol: float = 1e-9, inner_maxiter: int = 100):
        if auxiliary.normal is not normal:
            raise ValueError('auxiliary hierarchy belongs to another normal')
        if not 0 < inner_rtol < 1 or inner_maxiter < 1:
            raise ValueError('invalid inner solve settings')
        self.normal = normal
        self.auxiliary = auxiliary
        self.inner_rtol = inner_rtol
        self.inner_maxiter = inner_maxiter
        m, s = normal.metric.M, normal.metric.S
        d = auxiliary.d
        shift = np.sqrt(d * np.maximum(normal.R.diagonal(), 0.0) / normal.lam)
        self.B = (s + normal.metric.kappa**2 * m + sp.diags(shift, format='csr')).tocsr()
        self.last_solves: list[dict] = []

    def _solve_B(self, b: np.ndarray) -> np.ndarray:
        count = 0

        def cb(_):
            nonlocal count
            count += 1

        x, info = cg(self.B, b, M=self.auxiliary.cycle,
                     rtol=self.inner_rtol, atol=0.0,
                     maxiter=self.inner_maxiter, callback=cb)
        rel = float(np.linalg.norm(b - self.B @ x) / max(np.linalg.norm(b), 1e-300))
        rec = dict(iterations=count, scipy_info=int(info), fresh_relative_residual=rel)
        self.last_solves.append(rec)
        if info != 0 or rel > self.inner_rtol:
            raise RuntimeError(f'auxiliary B solve did not converge: {rec}')
        return x

    def __call__(self, b: np.ndarray) -> np.ndarray:
        self.last_solves = []
        v = self._solve_B(np.asarray(b, np.float64))
        return self._solve_B(self.auxiliary.d * v) / self.normal.lam


class ChebyshevMassInverse:
    """Fixed polynomial inverse for positive P1 mass, using row-lumped D.

    A=D^-1/2 M D^-1/2 has spectrum in [1/3,1], including parallel edges
    and positive self-loops.  The degree terms form a deterministic linear
    polynomial.  Its truncation is approximate; final acceptance still uses
    the original consistent-mass action at a tighter solve tolerance.
    """

    def __init__(self, M: sp.csr_matrix, degree: int = 30):
        if degree < 0:
            raise ValueError('degree must be nonnegative')
        self.M = M
        self.n = M.shape[0]
        d = np.asarray(M.sum(axis=1), np.float64).ravel()
        if M.shape != (self.n, self.n) or np.any(d <= 0):
            raise ValueError('Chebyshev mass inverse requires positive-mass square M')
        self.w = 1 / np.sqrt(d)
        self.degree = degree
        self.center = 2 / 3
        self.halfwidth = 1 / 3
        root = math.sqrt(self.center**2 - self.halfwidth**2)
        self.coeff0 = 1 / root
        self.q = self.halfwidth / (self.center + root)
        self.uniform_truncation_bound = (2 * self.coeff0 * self.q**(degree + 1)
                                         / (1 - self.q))
        self.last_mass_solve = None

    def _normalized(self, v: np.ndarray) -> np.ndarray:
        return self.w * (self.M @ (self.w * v))

    def _t(self, v: np.ndarray) -> np.ndarray:
        return (self.center * v - self._normalized(v)) / self.halfwidth

    def __call__(self, b: np.ndarray) -> np.ndarray:
        b = np.asarray(b, np.float64)
        if b.shape != (self.n,):
            raise ValueError('wrong mass rhs size')
        u = self.w * b
        t0 = u
        accum = t0.copy()
        if self.degree:
            t1 = self._t(t0)
            accum += 2 * self.q * t1
            for j in range(2, self.degree + 1):
                t2 = 2 * self._t(t1) - t0
                accum += 2 * self.q**j * t2
                t0, t1 = t1, t2
        x = self.w * (self.coeff0 * accum)
        rel = float(np.linalg.norm(b - self.M @ x) / max(np.linalg.norm(b), 1e-300))
        self.last_mass_solve = dict(method='fixed_chebyshev', degree=self.degree,
                                    relative_residual=rel,
                                    uniform_truncation_bound=self.uniform_truncation_bound)
        return x


class FixedMassAlpha2:
    """Same alpha-2 expansion with a fixed Chebyshev approximation to M^-1."""

    def __init__(self, metric, degree: int = 30, mass_residual_guard: float = 1e-12):
        if not 0 < mass_residual_guard < 1:
            raise ValueError('invalid mass residual guard')
        self.M, self.S, self.kappa, self.n = metric.M, metric.S, metric.kappa, metric.n
        self.metric = metric
        self.inverse = ChebyshevMassInverse(self.M, degree)
        self.mass_residual_guard = mass_residual_guard
        self.last_mass_solve = None

    def stiffness(self, x: np.ndarray) -> np.ndarray:
        return self.metric.stiffness(x)

    def __call__(self, x: np.ndarray, *, rtol: float | None = None) -> np.ndarray:
        x = np.asarray(x, np.float64)
        if x.shape != (self.n,):
            raise ValueError('wrong vector size')
        sx = self.stiffness(x)
        z = self.inverse(sx)
        self.last_mass_solve = self.inverse.last_mass_solve
        if self.last_mass_solve['relative_residual'] > self.mass_residual_guard:
            raise RuntimeError(f'fixed mass action exceeded fresh residual guard: {self.last_mass_solve}')
        return self.kappa**4 * (self.M @ x) + 2 * self.kappa**2 * sx + self.stiffness(z)


class FixedAuxiliary:
    """Fixed odd stationary cycles for B^-1 D B^-1 / lambda.

    For an SPD symmetric V-cycle G and SPD B, the odd-cycle polynomial
    sum_j (I-G B)^j G is SPD even if a mode overshoots.  Its quality, and
    the symmetry of the actual national cycle, must still be measured.
    """

    def __init__(self, normal: HNormal, auxiliary: AuxiliaryAMG, cycles: int):
        if auxiliary.normal is not normal:
            raise ValueError('fixed auxiliary requires matching normal and positive odd cycle count')
        self.normal, self.auxiliary = normal, auxiliary
        self.set_cycles(cycles)
        m, s = normal.metric.M, normal.metric.S
        d = auxiliary.d
        shift = np.sqrt(d * np.maximum(normal.R.diagonal(), 0.0) / normal.lam)
        self.B = (s + normal.metric.kappa**2 * m + sp.diags(shift, format='csr')).tocsr()
        self.last_solves = []

    def set_cycles(self, cycles: int) -> None:
        if cycles < 1 or cycles % 2 != 1:
            raise ValueError('fixed auxiliary requires a positive odd cycle count')
        self.cycles = cycles

    def _stationary(self, b: np.ndarray) -> np.ndarray:
        x = np.zeros_like(b)
        residual = b.copy()
        for _ in range(self.cycles):
            correction = self.auxiliary.cycle @ residual
            x += correction
            residual -= self.B @ correction
        denom = max(np.linalg.norm(b), 1e-300)
        recurrence_rel = float(np.linalg.norm(residual) / denom)
        fresh_rel = float(np.linalg.norm(b - self.B @ x) / denom)
        self.last_solves.append(dict(cycles=self.cycles,
                                     recurrence_relative_residual=recurrence_rel,
                                     fresh_relative_residual=fresh_rel))
        return x

    def __call__(self, b: np.ndarray) -> np.ndarray:
        self.last_solves = []
        v = self._stationary(np.asarray(b, np.float64))
        return self._stationary(self.auxiliary.d * v) / self.normal.lam

    def aslinearoperator(self) -> LinearOperator:
        return LinearOperator((self.normal.n, self.normal.n), matvec=self,
                              dtype=np.float64)


class BalancedMixedPreconditioner:
    """Flexible block-diagonal right preconditioner for the scaled mixed K.

    First block uses the converged auxiliary H inverse candidate, transformed
    through the exact mass/observation congruence.  Second block uses identity:
    W*M*W is a uniformly bounded P1 consistent-mass matrix on positive-mass
    nodes (its diagonal lies near 2/3 for ordinary segments).  This remains a
    candidate; no bound on the first block is asserted for national R.
    """

    def __init__(self, mixed: BalancedMixed, auxiliary: ConvergedAuxiliary):
        if auxiliary.normal is not mixed.normal:
            raise ValueError('preconditioner and mixed operator use different normal systems')
        self.mixed = mixed
        self.auxiliary = auxiliary
        self.sqrt_d = 1.0 / mixed.w

    def __call__(self, uv: np.ndarray) -> np.ndarray:
        uv = np.asarray(uv, np.float64)
        if uv.shape != (2 * self.mixed.n,):
            raise ValueError('wrong scaled mixed vector size')
        n = self.mixed.n
        top = (self.mixed.scale.rho * self.sqrt_d
               * self.auxiliary(self.sqrt_d * uv[:n]))
        return np.concatenate((top, uv[n:]))


def flexible_gmres(A: Callable[[np.ndarray], np.ndarray], b: np.ndarray,
                   M: Callable[[np.ndarray], np.ndarray], *, restart: int = 20,
                   maxiter: int = 40, rtol: float = 1e-8,
                   x0: np.ndarray | None = None,
                   callback: Callable[[dict], None] | None = None) -> tuple[np.ndarray, dict]:
    """Restarted right FGMRES; maxiter counts outer matvecs, not restarts.

    The candidate at each Arnoldi step is checked with a fresh A action.
    Thus residual estimates cannot silently accept an inexact H action.
    """
    b = np.asarray(b, np.float64)
    if b.ndim != 1 or not np.isfinite(b).all() or not 0 < rtol < 1 or restart < 1 or maxiter < 1:
        raise ValueError('invalid flexible GMRES inputs')
    x = np.zeros_like(b) if x0 is None else np.asarray(x0, np.float64).copy()
    if x.shape != b.shape:
        raise ValueError('x0 shape mismatch')
    denom = max(float(np.linalg.norm(b)), 1e-300)
    history = []
    start = time.monotonic()
    count = 0
    while count < maxiter:
        r = b - A(x)
        beta = float(np.linalg.norm(r))
        if beta / denom <= rtol:
            return x, dict(converged=True, iterations=count,
                           fresh_relative_residual=beta / denom,
                           elapsed_s=time.monotonic() - start, checkpoints=history)
        width = min(restart, maxiter - count)
        V = np.zeros((width + 1, b.size), np.float64)
        Z = np.zeros((width, b.size), np.float64)
        h = np.zeros((width + 1, width), np.float64)
        V[0] = r / beta
        for j in range(width):
            z = np.asarray(M(V[j]), np.float64)
            if z.shape != b.shape or not np.isfinite(z).all():
                raise RuntimeError('preconditioner returned invalid vector')
            Z[j] = z
            w = np.asarray(A(z), np.float64)
            for i in range(j + 1):
                h[i, j] = np.dot(V[i], w)
                w -= h[i, j] * V[i]
            # A second pass controls loss of orthogonality on ill-scaled graphs.
            for i in range(j + 1):
                correction = np.dot(V[i], w)
                h[i, j] += correction
                w -= correction * V[i]
            h[j + 1, j] = np.linalg.norm(w)
            if h[j + 1, j] > 0:
                V[j + 1] = w / h[j + 1, j]
            target = np.zeros(j + 2, np.float64)
            target[0] = beta
            coeff = np.linalg.lstsq(h[:j + 2, :j + 1], target, rcond=None)[0]
            candidate = x + coeff @ Z[:j + 1]
            fresh = float(np.linalg.norm(b - A(candidate)) / denom)
            count += 1
            rec = dict(iteration=count, fresh_relative_residual=fresh,
                       elapsed_s=time.monotonic() - start)
            history.append(rec)
            if callback is not None:
                callback(rec)
            if fresh <= rtol:
                return candidate, dict(converged=True, iterations=count,
                                       fresh_relative_residual=fresh,
                                       elapsed_s=time.monotonic() - start, checkpoints=history)
            if h[j + 1, j] <= 1e-14 * max(np.linalg.norm(h[:j + 1, j]), 1e-300):
                x = candidate
                break
        else:
            x = candidate
    fresh = float(np.linalg.norm(b - A(x)) / denom)
    return x, dict(converged=False, iterations=count,
                   fresh_relative_residual=fresh,
                   elapsed_s=time.monotonic() - start, checkpoints=history)
