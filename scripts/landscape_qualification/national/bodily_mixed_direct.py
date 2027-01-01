"""Fixture-scale sparse direct mixed solve in component coordinates.

K=[R,gB;gB,-M], B=S+kappa^2 M, g=sqrt(lambda). The coordinate congruence
diag(T,I)^T K diag(T,I) stores each component constant at its root and each
nonroot deviation separately. No H or squared-precision matrix is assembled.
Sparse LU fill and coordinate representation remain unqualified nationally.
"""
from __future__ import annotations

import math
import time
from typing import Callable

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.sparse.csgraph import connected_components


class LinearComponentCoordinates:
    """One root per component in O(nodes + edges) time and O(nodes) memory."""

    def __init__(self, stiffness_matrix):
        self.count, self.labels = connected_components(stiffness_matrix, directed=False)
        self.n = len(self.labels)
        self.roots = np.full(self.count, self.n, dtype=np.int32)
        np.minimum.at(self.roots, self.labels, np.arange(self.n, dtype=np.int32))

    def parts(self, u):
        u = np.asarray(u, np.float64)
        constant = u[self.roots][self.labels]
        deviation = u.copy()
        deviation[self.roots] = 0.0
        return constant, deviation

    def transpose(self, y):
        out = np.asarray(y, np.float64).copy()
        out[self.roots] = np.bincount(self.labels, weights=y, minlength=self.count)
        return out


class DirectStructuredMixed:
    """Reusable factor with up to six fixed original-equation corrections."""

    def __init__(self, M, S, R, stiffness: Callable[[np.ndarray], np.ndarray],
                 *, kappa: float, lam: float, factorize_now: bool = True):
        M, S, R = (a.tocsc().astype(np.float64) for a in (M, S, R))
        if M.shape != S.shape or M.shape != R.shape or M.shape[0] != M.shape[1]:
            raise ValueError('M, S, R must have matching square shapes')
        if not np.isfinite(kappa) or kappa <= 0 or not np.isfinite(lam) or lam <= 0:
            raise ValueError('positive finite kappa and lambda required')
        self.M, self.S, self.R = M, S, R
        self.stiffness = stiffness
        self.kappa, self.lam, self.g = float(kappa), float(lam), math.sqrt(lam)
        self.n = M.shape[0]
        self.coords = LinearComponentCoordinates(S)
        n, roots = self.n, self.coords.roots
        nonroot = np.ones(n, dtype=bool)
        nonroot[roots] = False
        rows = np.r_[np.arange(n), np.flatnonzero(nonroot)]
        cols = np.r_[roots[self.coords.labels], np.flatnonzero(nonroot)]
        T = sp.coo_matrix((np.ones(rows.size), (rows, cols)), shape=(n, n)).tocsc()
        # Rebuild physical S diagonals from off-diagonals: the difference-form
        # stiffness annihilates component constants even where stored diagonals
        # have rounding noise. The root columns of S*T are exactly zero.
        off = S.copy().tocsr()
        off.setdiag(0)
        off.eliminate_zeros()
        physical_S = (off-sp.diags(np.asarray(off.sum(axis=1)).ravel())).tocsc()
        S_deviation = physical_S @ sp.diags(nonroot.astype(np.float64), format='csc')
        BT = (S_deviation + self.kappa**2 * (M @ T)).tocsc()
        upper = (T.T @ R @ T).tocsc()
        self.K = sp.bmat([[upper, self.g*BT.T], [self.g*BT, -M]], format='csc')
        self.K_nnz = int(self.K.nnz)
        self.K_bytes = int(self.K.data.nbytes+self.K.indices.nbytes+self.K.indptr.nbytes)
        rowmax = np.asarray(abs(self.K).max(axis=1).toarray()).ravel()
        if np.any(rowmax <= 0) or not np.isfinite(rowmax).all():
            raise ValueError('zero or nonfinite mixed row')
        self.equilibration = 1/np.sqrt(rowmax)
        self.factor = None
        self.factor_seconds = None
        self.factor_nnz = None
        if factorize_now:
            self.factorize()

    def factorize(self) -> None:
        """Numeric sparse LU; caller must admit resources before national use."""
        if self.factor is not None:
            raise RuntimeError('direct factor already exists')
        D = sp.diags(self.equilibration, format='csc')
        started = time.monotonic()
        self.factor = splu(D @ self.K @ D, permc_spec='MMD_AT_PLUS_A',
                           diag_pivot_thresh=0.01)
        self.factor_seconds = time.monotonic()-started
        self.factor_nnz = int(self.factor.L.nnz+self.factor.U.nnz)

    def b_action(self, v: np.ndarray) -> np.ndarray:
        return self.stiffness(v) + self.kappa**2 * (self.M @ v)

    def b_structured(self, u: np.ndarray) -> np.ndarray:
        c, d = self.coords.parts(u)
        return self.stiffness(d) + self.kappa**2 * (self.M @ c + self.M @ d)

    def action(self, pair: np.ndarray) -> np.ndarray:
        u, t = pair[:self.n], pair[self.n:]
        c, d = self.coords.parts(u)
        upper = self.coords.transpose(self.R@c + self.R@d + self.g*self.b_action(t))
        lower = self.g*self.b_structured(u) - self.M@t
        return np.r_[upper, lower]

    def solve_factor(self, rhs: np.ndarray) -> np.ndarray:
        """One equilibrated LU application in structured mixed coordinates."""
        rhs = np.asarray(rhs, np.float64)
        if rhs.shape != (2*self.n,) or not np.isfinite(rhs).all():
            raise ValueError('invalid structured mixed RHS')
        if self.factor is None:
            raise RuntimeError('direct factor not admitted or ready')
        return self.equilibration * self.factor.solve(self.equilibration * rhs)

    def solve(self, rhs: np.ndarray, original_h: Callable[[np.ndarray], np.ndarray],
              *, max_refinement: int = 6, rtol: float = 1e-8,
              progress: Callable[[int, np.ndarray, np.ndarray, dict], None] | None = None):
        """Correct fresh structured K residuals; qualify on fresh original H."""
        b = np.asarray(rhs, np.float64)
        if b.shape != (self.n,) or not np.isfinite(b).all() or not np.linalg.norm(b):
            raise ValueError('invalid nonzero original RHS')
        if not 0 <= max_refinement <= 6 or not 0 < rtol < 1:
            raise ValueError('invalid predeclared refinement bound or target')
        target = np.r_[self.coords.transpose(b), np.zeros(self.n)]
        pair = self.solve_factor(target)
        history = []
        for step in range(max_refinement+1):
            u, t = pair[:self.n], pair[self.n:]
            mixed_residual = target-self.action(pair)
            original_residual = b-np.asarray(original_h(u), np.float64)
            gbu = self.g*self.b_structured(u)
            mt = self.M@t
            rec = dict(refinement=step,
                       original_relative_residual=float(np.linalg.norm(original_residual)/np.linalg.norm(b)),
                       mixed_relative_residual=float(np.linalg.norm(mixed_residual)/np.linalg.norm(target)),
                       constraint_relative_residual=float(np.linalg.norm(gbu-mt)/
                           max(np.linalg.norm(gbu),np.linalg.norm(mt),1e-300)))
            history.append(rec)
            if progress is not None:
                progress(step, u, t, rec)
            if (np.isfinite(list(rec.values())).all() and
                    max(rec[k] for k in ('original_relative_residual',
                                           'mixed_relative_residual',
                                           'constraint_relative_residual')) <= rtol):
                break
            if step == max_refinement:
                break
            correction = self.solve_factor(mixed_residual)
            updated = pair+correction
            if np.array_equal(updated,pair):
                break
            pair = updated
        final = history[-1]
        return pair[:self.n].copy(), pair[self.n:].copy(), dict(
            schema='bodily_mixed_direct_fixture/1',
            accepted=all(final[k] <= rtol for k in ('original_relative_residual',
                   'mixed_relative_residual','constraint_relative_residual')),
            history=history, refinement_steps=len(history)-1,
            factor_nnz=self.factor_nnz, K_nnz=self.K_nnz,
            factor_seconds=self.factor_seconds,
            coordinate_components=int(self.coords.count),
            max_refinement=max_refinement, rtol=rtol)
