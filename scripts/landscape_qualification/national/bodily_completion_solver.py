"""Bounded oracle for the original bodily-field H and its row-lumped P.

This module does not load national data or claim that sparse direct factors of
P scale nationally. It supplies an exact-small-P reference and a fresh
original-H stopping check for evaluating a later national P inverse.
"""
from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu


@dataclass
class FixtureOperator:
    M: sp.csc_matrix
    S: sp.csc_matrix
    R: sp.csc_matrix
    kappa: float
    lam: float

    def __post_init__(self) -> None:
        self.M = self.M.tocsc()
        self.S = self.S.tocsc()
        self.R = self.R.tocsc()
        n = self.M.shape[0]
        if self.M.shape != (n, n) or self.S.shape != (n, n) or self.R.shape != (n, n):
            raise ValueError("M, S, R must be square and equal sized")
        if self.kappa <= 0 or self.lam <= 0:
            raise ValueError("kappa and lambda must be positive")
        self.d = np.asarray(self.M.sum(axis=1)).ravel()
        if np.any(self.d <= 0):
            raise ValueError("fixture needs positive mass on every node")
        self.B = (self.S + self.kappa**2 * self.M).tocsc()
        self.P = (self.R + self.lam * self.B @ sp.diags(1 / self.d) @ self.B).tocsc()
        self._mass_lu = splu(self.M)
        self._p_lu = splu(self.P)
        self._b_lu = splu(self.B)
        self.last_prior_stages = []

    def h(self, x: np.ndarray) -> np.ndarray:
        """Original expanded consistent-mass action, including all of R."""
        x = np.asarray(x, dtype=np.float64)
        sx = self.stiffness(x)
        return self.R @ x + self.lam * (
            self.kappa**4 * (self.M @ x)
            + 2 * self.kappa**2 * sx
            + self.stiffness(self._mass_lu.solve(sx))
        )

    def stiffness(self, x: np.ndarray) -> np.ndarray:
        """Difference-form stiffness, matching the national physical action."""
        s = self.S.tocsr()
        y = np.empty_like(x)
        for i in range(x.size):
            total = 0.0
            for j, value in zip(s.indices[s.indptr[i]:s.indptr[i+1]],
                                s.data[s.indptr[i]:s.indptr[i+1]]):
                if j != i:
                    total += -value * (x[i] - x[j])
            y[i] = total
        return y

    def pinv(self, x: np.ndarray) -> np.ndarray:
        return self._p_lu.solve(np.asarray(x, dtype=np.float64))

    def physical_b(self, x: np.ndarray) -> np.ndarray:
        return self.kappa**2 * (self.M @ x) + self.stiffness(x)

    def prior_inverse(self, rhs: np.ndarray, *, stage_rtol: float = 1e-8) -> np.ndarray:
        """Unshifted, consistent-M K^-1; both B stages checked physically."""
        self.last_prior_stages = []
        target = np.asarray(rhs, np.float64)
        for stage in (1, 2):
            sol = self._b_lu.solve(target)
            rel = float(np.linalg.norm(target-self.physical_b(sol)) /
                        max(np.linalg.norm(target), 1e-300))
            self.last_prior_stages.append(dict(stage=stage, physical_B_relative_residual=rel))
            if rel > stage_rtol:
                raise RuntimeError(f"prior-only B stage {stage} failed fresh residual: {rel}")
            if stage == 1:
                target = self.M @ sol
        return sol / self.lam

    def fresh_residual(self, x: np.ndarray, rhs: np.ndarray) -> float:
        return float(np.linalg.norm(rhs - self.h(x)) / np.linalg.norm(rhs))


def exact_p_pcg(op: FixtureOperator, rhs: np.ndarray, *, rtol: float = 1e-8,
                maxiter: int = 30, inverse=None) -> tuple[np.ndarray, dict]:
    """Fixed preconditioner short-recurrence reference; fresh original H check.

    The fixture inverses use direct factors. A national replacement must be
    measured, fixed, symmetric and sufficiently accurate before using PCG.
    Variable inverses require a flexible method and a separate memory count.
    """
    b = np.asarray(rhs, dtype=np.float64)
    if b.ndim != 1 or b.size != op.M.shape[0] or not np.isfinite(b).all():
        raise ValueError("invalid right-hand side")
    norm = float(np.linalg.norm(b))
    if norm == 0:
        raise ValueError("zero right-hand side is not a qualification case")
    x = np.zeros_like(b)
    r = b.copy()
    pre = op.pinv if inverse is None else inverse
    z = pre(r)
    rz = float(np.dot(r, z))
    if rz <= 0:
        raise FloatingPointError("nonpositive P energy")
    p = z.copy()
    history = []
    started = time.monotonic()
    for iteration in range(1, maxiter + 1):
        hp = op.h(p)
        curvature = float(np.dot(p, hp))
        if curvature <= 0:
            raise FloatingPointError("nonpositive original-H curvature")
        alpha = rz / curvature
        x += alpha * p
        # Recompute from the original operator rather than trusting recurrence.
        r = b - op.h(x)
        fresh = float(np.linalg.norm(r) / norm)
        history.append(dict(iteration=iteration, original_relative_residual=fresh))
        if fresh <= rtol:
            break
        z = pre(r)
        rz_next = float(np.dot(r, z))
        if rz_next <= 0:
            raise FloatingPointError("nonpositive preconditioned residual energy")
        p = z + (rz_next / rz) * p
        rz = rz_next
    return x, dict(converged=history[-1]["original_relative_residual"] <= rtol,
                   iterations=len(history), history=history,
                   elapsed_s=time.monotonic() - started,
                   original_relative_residual=history[-1]["original_relative_residual"])


def make_p1_fixture(lengths: np.ndarray, *, branch: bool = False,
                    kappa: float = .001, lam: float = 110.0333503301481) -> FixtureOperator:
    """Assemble a line and an optional branch, with observation off-diagonals."""
    lengths = np.asarray(lengths, dtype=np.float64)
    if lengths.ndim != 1 or not np.isfinite(lengths).all() or np.any(lengths <= 0):
        raise ValueError("positive finite lengths required")
    n = lengths.size + 1 + int(branch)
    edges = [(i, i + 1, float(l)) for i, l in enumerate(lengths)]
    if branch:
        edges.append((lengths.size // 2, n - 1, .37))
    rows_m, cols_m, vals_m = [], [], []
    rows_s, cols_s, vals_s = [], [], []
    rows_r, cols_r, vals_r = [], [], []
    for u, v, l in edges:
        for i, j, value in ((u, u, l/3), (v, v, l/3), (u, v, l/6), (v, u, l/6)):
            rows_m.append(i); cols_m.append(j); vals_m.append(value)
        for i, j, value in ((u, u, 1/l), (v, v, 1/l), (u, v, -1/l), (v, u, -1/l)):
            rows_s.append(i); cols_s.append(j); vals_s.append(value)
        # The attachment integral contributes genuine endpoint cross terms.
        weight = 1e-4 * (1 + ((u * 7 + v) % 5))
        for i, j, value in ((u, u, weight/3), (v, v, weight/3),
                            (u, v, weight/6), (v, u, weight/6)):
            rows_r.append(i); cols_r.append(j); vals_r.append(value)
    def mat(rows, cols, vals):
        return sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsc()
    return FixtureOperator(mat(rows_m, cols_m, vals_m),
                           mat(rows_s, cols_s, vals_s),
                           mat(rows_r, cols_r, vals_r), kappa, lam)


def spectrum_bound(op: FixtureOperator) -> dict:
    """Small independent generalized-spectrum check of P <= H <= 3P."""
    n = op.M.shape[0]
    if n > 128:
        raise ValueError("dense spectrum check is fixture-only")
    eye = np.eye(n)
    h = np.column_stack([op.h(eye[:, i]) for i in range(n)])
    p = op.P.toarray()
    eig = np.linalg.eigvalsh(np.linalg.solve(np.linalg.cholesky(p),
        h @ np.linalg.solve(np.linalg.cholesky(p).T, eye)))
    return dict(min=float(eig.min()), max=float(eig.max()))


def national_vector_bytes(n: int = 17_136_631, q: int = 64) -> dict:
    scalar = n * 8
    coupled = scalar * q
    return dict(scalar_vector=scalar, coupled_q64_vector=coupled,
                scalar_six_vector_pcg=6*scalar,
                coupled_q64_six_vector_pcg=6*coupled,
                scalar_restart20_fgmres_basis=42*scalar,
                coupled_q64_restart20_fgmres_basis=42*coupled,
                note="Counts vectors only; exclude M/S/R, P inverse, temporaries, transfers and output")
