"""Tiny high-precision diagnosis and algebraic scaling of the bodily mixed solve.

This module never loads national data. High-precision matrices use the fixture's
stored float64 M/R/off-diagonal S coefficients interpreted exactly, with S's
diagonal reconstituted from endpoint differences. This matches the physical
difference-form action rather than a rounded sparse diagonal sum.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as la
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import connected_components
import mpmath as mp

from bodily_mixed_solver import MixedOperator, FixedBlockInverse


def high_precision_reference(fixture, rhs: np.ndarray, *, dps: int = 80) -> dict:
    """Reference exact assembled-coefficient H, then quantify float64 rounding."""
    with mp.workdps(dps):
        n = fixture.M.shape[0]
        def matrix(a):
            dense = a.toarray()
            return mp.matrix([[mp.mpf(float(dense[i, j])) for j in range(n)] for i in range(n)])
        mass, observation = matrix(fixture.M), matrix(fixture.R)
        sparse_s = fixture.S.tocsr()
        stiff = mp.matrix(n)
        for i in range(n):
            for j, value in zip(sparse_s.indices[sparse_s.indptr[i]:sparse_s.indptr[i+1]],
                                sparse_s.data[sparse_s.indptr[i]:sparse_s.indptr[i+1]]):
                if j != i:
                    off = mp.mpf(float(value))
                    stiff[i,j] += off
                    stiff[i,i] -= off
        kappa, lam = mp.mpf(float(fixture.kappa)), mp.mpf(float(fixture.lam))
        B = stiff + kappa*kappa*mass
        H = observation + lam*B*mp.inverse(mass)*B
        target = mp.matrix([mp.mpf(float(v)) for v in rhs])
        x = mp.lu_solve(H, target)
        rounded = np.array([float(v) for v in x], dtype=np.float64)
        def residual(v):
            with mp.workdps(dps):
                mv = mp.matrix([mp.mpf(float(z)) for z in v])
                return float(mp.norm(target-H*mv)/mp.norm(target))
        def structured_residual(u, coords):
            with mp.workdps(dps):
                v = mp.matrix([mp.mpf(float(u[coords.roots[coords.labels[i]]])) +
                               (mp.mpf(float(u[i])) if i not in coords.roots else 0)
                               for i in range(n)])
                return float(mp.norm(target-H*v)/mp.norm(target))
        ref_residual = float(mp.norm(target-H*x)/mp.norm(target))
        return {'x_float64': rounded, 'reference_residual': ref_residual,
                'x_high_precision_decimal': [mp.nstr(v, dps) for v in x],
                'rounded_x_high_precision_original_residual': residual(rounded),
                'float64_original_action_residual_at_rounded_x': float(
                    np.linalg.norm(rhs-fixture.h(rounded))/np.linalg.norm(rhs)),
                'high_precision_candidate_residual': residual,
                'high_precision_structured_residual': structured_residual,
                'H_condition_float64': float(np.linalg.cond(np.asarray(H.tolist(), dtype=np.float64)))}


def fixed_dense_balanced_blocks(op: MixedOperator, alpha: float = 1.0) -> FixedBlockInverse:
    """Fixture-only exact SPD inverse for the already selected balanced blocks."""
    p1, p2 = op.balanced_block_actions(alpha)
    eye = np.eye(op.n)
    a = np.column_stack([p1(eye[:, j]) for j in range(op.n)])
    b = np.column_stack([p2(eye[:, j]) for j in range(op.n)])
    ca, cb = la.cho_factor(a), la.cho_factor(b)
    return FixedBlockInverse(lambda x: la.cho_solve(ca, x),
                             lambda x: la.cho_solve(cb, x))


class ComponentCoordinates:
    """Invertible x=T u: one constant and n_c-1 deviations per component.

    The root slot stores the constant. A nonroot slot stores its deviation from
    that constant. T is never materialized and S(Tu)=S(deviation) exactly.
    """
    def __init__(self, stiffness_matrix):
        self.count, self.labels = connected_components(stiffness_matrix, directed=False)
        self.n = len(self.labels)
        self.roots = np.array([np.flatnonzero(self.labels == c)[0] for c in range(self.count)])

    def parts(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        u = np.asarray(u, np.float64)
        constant = u[self.roots][self.labels]
        deviation = u.copy()
        deviation[self.roots] = 0.0
        return constant, deviation

    def transpose(self, y: np.ndarray) -> np.ndarray:
        out = np.asarray(y, np.float64).copy()
        sums = np.bincount(self.labels, weights=y, minlength=self.count)
        out[self.roots] = sums
        return out

    def encode_high_precision(self, x_decimal: list[str]) -> np.ndarray:
        with mp.workdps(80):
            x = [mp.mpf(v) for v in x_decimal]
            u = np.empty(self.n, np.float64)
            for c, root in enumerate(self.roots):
                u[root] = float(x[root])
                for i in np.flatnonzero(self.labels == c):
                    if i != root:
                        u[i] = float(x[i] - x[root])
            return u


class ScaledMixedFixture:
    """Exact congruence diag(T,I)^T K diag(T,I), fixture-only solver path."""
    def __init__(self, fixture):
        self.fixture = fixture
        self.op = MixedOperator(fixture.M, fixture.R, fixture.stiffness,
                                fixture.lam, fixture.kappa)
        self.coords = ComponentCoordinates(fixture.S)
        self.n = self.op.n

    def b_structured(self, u: np.ndarray) -> np.ndarray:
        c, d = self.coords.parts(u)
        return self.fixture.stiffness(d) + self.op.kappa**2*(self.fixture.M@c + self.fixture.M@d)

    def r_structured(self, u: np.ndarray) -> np.ndarray:
        c, d = self.coords.parts(u)
        return self.fixture.R@c + self.fixture.R@d

    def action(self, pair: np.ndarray) -> np.ndarray:
        u, t = pair[:self.n], pair[self.n:]
        upper = self.coords.transpose(self.r_structured(u) + self.op.g*self.op.b_action(t))
        lower = self.op.g*self.b_structured(u) - self.fixture.M@t
        return np.r_[upper, lower]

    def original_action(self, u: np.ndarray) -> np.ndarray:
        c, d = self.coords.parts(u)
        sd = self.fixture.stiffness(d)
        return (self.fixture.R@c + self.fixture.R@d + self.fixture.lam*(
            self.fixture.kappa**4*(self.fixture.M@c + self.fixture.M@d)
            + 2*self.fixture.kappa**2*sd
            + self.fixture.stiffness(self.fixture._mass_lu.solve(sd))))

    def rhs(self, rhs: np.ndarray) -> np.ndarray:
        return np.r_[self.coords.transpose(rhs), np.zeros(self.n)]

    def exact_balanced_inverse(self, alpha: float = 1.0) -> spla.LinearOperator:
        """Dense fixture factor only; no national inverse or setup claim."""
        eye = np.eye(self.n)
        p1 = np.column_stack([
            self.coords.transpose(self.r_structured(eye[:,j]) +
                alpha*self.op.g*self.b_structured(eye[:,j])) for j in range(self.n)])
        p2_action = self.op.balanced_block_actions(alpha)[1]
        p2 = np.column_stack([p2_action(eye[:,j]) for j in range(self.n)])
        c1, c2 = la.cho_factor(p1), la.cho_factor(p2)
        return spla.LinearOperator((2*self.n,2*self.n), dtype=np.float64,
            matvec=lambda z: np.r_[la.cho_solve(c1,z[:self.n]),la.cho_solve(c2,z[self.n:])])

    def solve(self, rhs: np.ndarray, *, rtol: float = 1e-12, maxiter: int = 120) -> dict:
        target = self.rhs(rhs)
        K = spla.LinearOperator((2*self.n,2*self.n),matvec=self.action,dtype=np.float64)
        pair, info = spla.minres(K,target,M=self.exact_balanced_inverse(),rtol=rtol,
                                maxiter=maxiter,check=True)
        u,t = pair[:self.n],pair[self.n:]
        original = float(np.linalg.norm(rhs-self.original_action(u))/np.linalg.norm(rhs))
        mixed = float(np.linalg.norm(target-self.action(pair))/np.linalg.norm(target))
        c = self.op.g*self.b_structured(u)
        mt = self.fixture.M@t
        constraint = float(np.linalg.norm(c-mt)/max(np.linalg.norm(c),np.linalg.norm(mt),1e-300))
        return {'coordinates':u,'auxiliary':t,'minres_info':info,
                'original_residual':original,'mixed_residual':mixed,
                'constraint_residual':constraint}
