"""Train-only constant H/Q field in the same integrated quadratic objective.

The caller supplies exact fitting sufficient statistics, never selection/test
targets. This is a national constant comparator, not a network field fit.
For a constant, Alpha2 contributes kappa**4 times total consistent mass.
"""
from __future__ import annotations

import numpy as np


def solve_constant(B, cell_mass, h_rhs_sum, q_rhs_sum, *, mass_total,
                   lam, kappa):
    B = np.asarray(B, dtype=np.float64)
    weights = np.asarray(cell_mass, dtype=np.float64)
    bh = np.asarray(h_rhs_sum, dtype=np.float64)
    bq = np.asarray(q_rhs_sum, dtype=np.float64)
    if (B.ndim != 3 or weights.shape != (B.shape[0],)
            or bh.shape != (B.shape[1],) or bq.shape != (B.shape[2],)
            or not all(np.isfinite(a).all() for a in (B, weights, bh, bq))
            or np.any(weights < 0) or weights.sum() <= 0
            or not np.isfinite([mass_total, lam, kappa]).all()
            or min(mass_total, lam, kappa) <= 0):
        raise ValueError('finite original fitting moments and positive penalty required')
    penalty = float(lam * kappa**4 * mass_total)
    diagonal = float(weights.sum() + penalty)
    cross = np.einsum('c,chq->hq', weights, B, optimize=True)
    q_normal = np.einsum('c,chq,chr->qr', weights, B, B, optimize=True)
    q_normal.flat[::q_normal.shape[0]+1] += penalty
    schur = q_normal - cross.T @ cross / diagonal
    # Positive Cholesky is an explicit check of the retained joint objective.
    factor = np.linalg.cholesky(schur)
    reduced_rhs = bq - cross.T @ bh / diagonal
    q = np.linalg.solve(factor.T, np.linalg.solve(factor, reduced_rhs))
    h = (bh - cross @ q) / diagonal
    rh = diagonal*h + cross@q - bh
    rq = cross.T@h + q_normal@q - bq
    residual = np.linalg.norm(np.r_[rh,rq]) / max(np.linalg.norm(np.r_[bh,bq]), 1e-300)
    if not np.isfinite(residual) or residual > 1e-10:
        raise FloatingPointError('constant normal equations failed')
    return h, q, dict(relative_normal_residual=float(residual),
                     fitting_mass=float(weights.sum()), spatial_penalty=penalty,
                     observation_scope='fitting statistics only')
