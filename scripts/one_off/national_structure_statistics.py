"""Small deterministic statistical references for frozen-profile discovery.

These helpers fit no visual model. A Gaussian copula is a descriptive reference
for ordinary monotone coordinate association, not a validated landscape null.
Its marginals and correlation are conditional on the caller's recorded strata.
Unmodelled strata remain missing rather than silently pooled or assumed independent.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata

MIN_STRATUM_N = 32  # Declared engineering floor, not an independence/sample-size claim.


def rank_gaussian(values):
    """Normal-score midranks, returned as a standardized float32 vector.

    Ties receive their average rank. Probabilities are (rank - 0.5) / n.
    Standardization uses population variance. A constant vector returns zeros;
    its correlation is undefined and must not be interpreted as independence.
    """
    values = np.asarray(values)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError('Rank Gaussian input must be a nonempty finite vector')
    if np.min(values) == np.max(values):
        return np.zeros(len(values), np.float32)
    z = ndtri((rankdata(values, method='average') - .5) / len(values))
    z -= z.mean()
    scale = np.sqrt(np.mean(z * z))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Invalid normal-score variance')
    return (z / scale).astype(np.float32)


@lru_cache(maxsize=8)
def _quadrature(order):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    return nodes, weights


def _joint_at_order(a, b, rho, order):
    """Integrate Plackett's correlation derivative after rho=sin(theta)."""
    nodes, weights = _quadrature(order)
    angle = np.arcsin(rho)
    theta = angle[:, None] * (nodes[None, :] + 1.) * .5
    sine = np.sin(theta)
    # Algebraically equal to (a²-2sin(theta)ab+b²)/(2cos²(theta)),
    # but stable for nearly identical a,b and correlations close to +/-1.
    exponent = (-np.square(a[:, None] - b[:, None]) / (4. * (1. - sine))
                -np.square(a[:, None] + b[:, None]) / (4. * (1. + sine)))
    return angle * .5 * (np.exp(exponent) @ weights) / (2. * np.pi)


def gaussian_joint(pA, pB, rho, *, atol=1e-10, rtol=1e-7, max_order=1024):
    """Broadcast P(Z<=Phi^-1(pA), W<=Phi^-1(pB)) for a normal copula.

    The event-oriented latent correlation is rho. High/high and low/low retain
    the raw rank-Gaussian correlation; mixed poles reverse its sign. Inputs must
    be finite, including rho even when a marginal is deterministic. Endpoints
    and rho=0,+/-1 have exact formulas. Interior probabilities use deterministic
    Gauss-Legendre quadrature, doubling order until convergence; failure raises.
    Calculation batches cap temporary memory, including for large input arrays.
    """
    pA, pB, rho = np.broadcast_arrays(np.asarray(pA, np.float64),
                                     np.asarray(pB, np.float64), np.asarray(rho, np.float64))
    if (not np.isfinite(pA).all() or not np.isfinite(pB).all() or not np.isfinite(rho).all()
            or np.any((pA < 0) | (pA > 1)) or np.any((pB < 0) | (pB > 1))
            or np.any(np.abs(rho) > 1)):
        raise ValueError('Copula marginals must be in [0,1] and finite rho in [-1,1]')
    if atol <= 0 or rtol < 0 or max_order < 64 or max_order & (max_order - 1):
        raise ValueError('Require positive tolerance and power-of-two max_order >=64')
    shape = pA.shape
    pa, pb, rr = pA.ravel(), pB.ravel(), rho.ravel()
    out = pa * pb
    positive, negative = rr == 1, rr == -1
    out[positive] = np.minimum(pa[positive], pb[positive])
    out[negative] = np.maximum(pa[negative] + pb[negative] - 1., 0.)
    active = np.flatnonzero((pa > 0) & (pa < 1) & (pb > 0) & (pb < 1)
                           & (rr != 0) & (np.abs(rr) < 1))
    for start in range(0, len(active), 2048):
        indices = active[start:start + 2048]
        a, b, r = ndtri(pa[indices]), ndtri(pb[indices]), rr[indices]
        previous = _joint_at_order(a, b, r, 32)
        remaining = np.arange(len(indices))
        order = 64
        while len(remaining):
            current = _joint_at_order(a[remaining], b[remaining], r[remaining], order)
            joint = pa[indices[remaining]] * pb[indices[remaining]] + current
            converged = np.abs(current - previous[remaining]) <= atol + rtol * np.abs(joint)
            done = remaining[converged]
            out[indices[done]] += current[converged]
            previous[remaining] = current
            remaining = remaining[~converged]
            if not len(remaining):
                break
            if order >= max_order:
                raise ArithmeticError(f'Normal-copula quadrature failed for {len(remaining)} probabilities')
            order *= 2
    lower, upper = np.maximum(pa + pb - 1., 0.), np.minimum(pa, pb)
    if np.any(out < lower - 4 * atol) or np.any(out > upper + 4 * atol):
        raise ArithmeticError('Normal-copula probability exceeds Frechet bounds')
    # Numerical cancellation at the probability endpoints only.
    out = np.clip(out, lower, upper).reshape(shape)
    return float(out) if shape == () else out


def baseline_transfer(rho_discovery, pAcheck, pBcheck):
    """Marginal-calibrated check reference with frozen event-oriented rho.

    Returns probabilities, not counts. Missing rho produces NaN, except when
    a marginal is exactly 0 or 1, where the joint is known without correlation.
    Changing check marginals is deliberately distinguished from dependence drift.
    """
    rho, pa, pb = np.broadcast_arrays(np.asarray(rho_discovery, np.float64),
                                     np.asarray(pAcheck, np.float64), np.asarray(pBcheck, np.float64))
    if (not np.isfinite(pa).all() or not np.isfinite(pb).all()
            or np.any((pa < 0) | (pa > 1)) or np.any((pb < 0) | (pb > 1))
            or np.any(np.isinf(rho)) or np.any(np.abs(rho[np.isfinite(rho)]) > 1)):
        raise ValueError('Invalid transferred copula marginals/correlation')
    shape = pa.shape
    rho, pa, pb = rho.ravel(), pa.ravel(), pb.ravel()
    out = np.full(len(pa), np.nan, np.float64)
    deterministic = (pa == 0) | (pa == 1) | (pb == 0) | (pb == 1)
    out[deterministic] = (pa * pb)[deterministic]
    known = ~deterministic & np.isfinite(rho)
    out[known] = gaussian_joint(pa[known], pb[known], rho[known])
    out = out.reshape(shape)
    return float(out) if shape == () else out


def _event_pole(values, mask, explicit):
    if explicit is not None and explicit not in ('high', 'low'):
        raise ValueError('Pole must be high or low')
    if mask.all() or not mask.any():
        return explicit
    high = np.min(values[mask]) > np.max(values[~mask])
    low = np.max(values[mask]) < np.min(values[~mask])
    inferred = 'high' if high else 'low' if low else None
    if inferred is None or (explicit is not None and explicit != inferred):
        raise ValueError('Conditions must be whole-tie monotone threshold events')
    return inferred


def conditional_copula(xA, xB, mA, mB, strata, *, min_count=MIN_STRATUM_N,
                       poleA=None, poleB=None):
    """Compute a same-sample conditional Gaussian-copula reference.

    The returned rho is event-oriented; rho_raw is before reversing mixed poles.
    Sparse/nonconstant nontrivial strata require min_count observations. Constant
    or sparse nontrivial strata stay unmodelled; deterministic marginals need no
    correlation estimate. Expected counts and observed counts cover exactly the
    modelled rows; separately reported unmodelled counts must not be added as zero.
    """
    xa, xb = np.asarray(xA, np.float64), np.asarray(xB, np.float64)
    ma, mb, groups = np.asarray(mA), np.asarray(mB), np.asarray(strata)
    if (xa.ndim != 1 or not len(xa) or xb.shape != xa.shape or ma.shape != xa.shape
            or mb.shape != xa.shape or groups.shape != xa.shape or ma.dtype != bool or mb.dtype != bool
            or not np.isfinite(xa).all() or not np.isfinite(xb).all()):
        raise ValueError('Aligned finite vectors, boolean masks and stratum identities are required')
    if np.issubdtype(groups.dtype, np.number) and not np.isfinite(groups).all():
        raise ValueError('Stratum identities must not be missing')
    if isinstance(min_count, bool) or not isinstance(min_count, (int, np.integer)) or min_count < 2:
        raise ValueError('Stratum floor must be an integer >=2')
    poleA, poleB = _event_pole(xa, ma, poleA), _event_pole(xb, mb, poleB)
    records = []
    for group in np.unique(groups):
        selected = groups == group
        a, b, aa, bb = xa[selected], xb[selected], ma[selected], mb[selected]
        n, countA, countB, joint = len(a), int(aa.sum()), int(bb.sum()), int((aa & bb).sum())
        pa, pb = countA / n, countB / n
        record = dict(stratum=group.item() if isinstance(group, np.generic) else group,
                      n=n, countA=countA, countB=countB, joint_count=joint,
                      pA=pa, pB=pb, rho_raw=None, rho=None, pjoint=None, expected=None,
                      modelled=False, status=None)
        if pa in (0., 1.) or pb in (0., 1.):
            record.update(pjoint=pa * pb, expected=n * pa * pb, modelled=True,
                          status='deterministic_marginal')
        elif n < min_count:
            record['status'] = 'below_declared_stratum_floor'
        elif np.ptp(a) == 0 or np.ptp(b) == 0:
            record['status'] = 'constant_coordinate'
        else:
            za, zb = rank_gaussian(a), rank_gaussian(b)
            raw = float(np.mean(za.astype(np.float64) * zb.astype(np.float64)))
            # Float32 rank-cache rounding can put identical vectors a few ulps
            # beyond one. Refuse a larger violation instead of silently clipping.
            if abs(raw) > 1 + 2e-7:
                raise ArithmeticError('Rank-Gaussian correlation exceeds rounding tolerance')
            raw = float(np.clip(raw, -1., 1.))
            rho = raw if poleA == poleB else -raw
            probability = gaussian_joint(pa, pb, rho)
            record.update(rho_raw=raw, rho=rho, pjoint=probability, expected=n * probability,
                          modelled=True, status='rank_gaussian')
        records.append(record)
    modelled = [r for r in records if r['modelled']]
    missed = [r for r in records if not r['modelled']]
    return dict(strata=records, n=len(xa), poleA=poleA, poleB=poleB,
                min_stratum_n=int(min_count), modelled_n=sum(r['n'] for r in modelled),
                unmodelled_n=sum(r['n'] for r in missed),
                observed_modelled=sum(r['joint_count'] for r in modelled),
                observed_unmodelled=sum(r['joint_count'] for r in missed),
                expected_modelled=sum(r['expected'] for r in modelled),
                meaning='Same-sample conditional rank-Gaussian reference; descriptive, not a significance test or a landscape null.')
