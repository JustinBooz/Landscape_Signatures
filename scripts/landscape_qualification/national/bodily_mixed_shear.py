"""Exact component-coordinate shear of the original mixed scalar system.

This is a candidate factor geometry, not a national-qualified inverse.  The
matrix has Schur complement equal to the unchanged original H.  A caller must
independently qualify its factor and every physical H residual.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


class ShearedStructuredMixed:
    """K in variables (structured u, w), where t=w+sqrt(lambda)*kappa²*x."""

    def __init__(self, base):
        self.base = base
        n = base.n
        roots = base.coords.roots
        nonroot = np.ones(n, dtype=bool)
        nonroot[roots] = False
        ids = np.flatnonzero(nonroot)
        rows = np.r_[np.arange(n), ids]
        cols = np.r_[roots[base.coords.labels], ids]
        self.T = sp.coo_matrix((np.ones(len(rows)), (rows, cols)),
                               shape=(n, n)).tocsc()
        off = base.S.tocsr().copy()
        off.setdiag(0)
        off.eliminate_zeros()
        physical_s = (off - sp.diags(np.asarray(off.sum(axis=1)).ravel())).tocsc()
        # S*T has identically zero root columns. Construct those zeros exactly,
        # avoiding a rounded sum of every edge in a huge root column.
        s_nonroot = physical_s @ sp.diags(nonroot.astype(np.float64), format='csc')
        mass_t = base.M @ self.T
        rt = base.R @ self.T
        upper = (self.T.T @ rt + base.lam * (
            2 * base.kappa**2 * (s_nonroot.T @ sp.diags(
                nonroot.astype(np.float64), format='csc')) +
            base.kappa**4 * (self.T.T @ mass_t))).tocsc()
        cross = (base.g * s_nonroot).tocsc()
        self.K = sp.bmat([[upper, cross.T], [cross, -base.M]], format='csc')
        self.K.sum_duplicates()
        rowmax = np.asarray(abs(self.K).max(axis=1).toarray()).ravel()
        if not np.isfinite(rowmax).all() or np.any(rowmax <= 0):
            raise ValueError('zero or nonfinite sheared mixed row')
        self.equilibration = 1 / np.sqrt(rowmax)
        self.root_cross_nnz = int(cross[:, roots].nnz)
        if self.root_cross_nnz:
            raise AssertionError('sheared root cross must be structurally zero')

    def original_pair(self, sheared_pair):
        """Recover original mixed (u,t), retaining u as structured coefficients."""
        z = np.asarray(sheared_pair, dtype=np.float64)
        n = self.base.n
        if z.shape != (2*n,):
            raise ValueError('expected full sheared pair')
        u = z[:n]
        return np.r_[u, z[n:] + self.base.g * self.base.kappa**2 * (self.T @ u)]

    def upper_inverse(self, rhs_working, factor):
        """Apply one fixed factor to [T.T physical_rhs,0], or a working RHS.

        rhs_working is already T.T-transformed.  No internal refinement or
        convergence claim is made; the returned u remains structured.
        """
        r = np.asarray(rhs_working, dtype=np.float64)
        n = self.base.n
        if r.shape != (n,) or not np.isfinite(r).all():
            raise ValueError('invalid transformed RHS')
        d = self.equilibration
        target = np.r_[r, np.zeros(n, dtype=np.float64)]
        return (d * factor.solve(d * target))[:n].copy()

    def fixed_polynomial(self, rhs_working, factor, action_working, *, passes: int):
        """Fixed linear residual polynomial; does not certify SPD or convergence.

        For symmetric F and A, sum_{j=0}^{passes-1}(I-F A)^j F is symmetric.
        The caller must check finite output, positive curvature and fresh
        original physical H residual before use as a CG preconditioner.
        """
        if not isinstance(passes, int) or not 1 <= passes <= 6:
            raise ValueError('passes must be fixed in 1..6')
        r = np.asarray(rhs_working, dtype=np.float64)
        u = np.zeros_like(r)
        for _ in range(passes):
            residual = r - np.asarray(action_working(u), dtype=np.float64)
            u += self.upper_inverse(residual, factor)
        if not np.isfinite(u).all():
            raise FloatingPointError('nonfinite polynomial inverse')
        return u
