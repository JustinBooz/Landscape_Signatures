"""Exact reference-to-place invariant distances and added scalar-field contexts.

No moment phases are pooled across places and no all-pairs matrix is built.
The context is the mean of a reference-distance field, not the distance to a
mean invariant feature. All arithmetic is float64/complex128.
"""
from __future__ import annotations

import numpy as np


def invariant_distances(moments, reference: int, block: str, batch_size=32, *, return_terms=False):
    """One exact kernel query over all observed rows, in bounded row batches."""
    if len(moments.shape) != 4 or moments.shape[2:] != (3, 3):
        raise ValueError('Expected [observations, channels, elevation, azimuth]')
    if moments.dtype != np.complex128:
        raise ValueError('complex128 source coefficients required')
    q = np.asarray(moments[reference])
    if not np.isfinite(q).all():
        raise ValueError('Reference has no supported descriptor in this family')
    result = np.full(len(moments), np.nan, np.float64)
    terms = {k: np.full(len(moments), np.nan, np.float64)
             for k in ('self', 'reference_self', 'twice_cross', 'unit_distance')}
    for start in range(0, len(moments), batch_size):
        stop = min(start+batch_size, len(moments))
        a = np.asarray(moments[start:stop])
        good = np.isfinite(a).all(axis=(1, 2, 3))
        if not good.any():
            continue
        a = a[good]
        if block in ('content', 'vertical1', 'vertical2'):
            ell = {'content': 0, 'vertical1': 1, 'vertical2': 2}[block]
            delta = a[:, :, ell, 0]-q[None, :, ell, 0]
            dist = np.einsum('nc,nc->n', delta.conj(), delta).real
            x, y = a[:, :, ell, 0], q[:, ell, 0]
            own = np.einsum('nc,nc->n', x.conj(), x).real
            ref = float(np.vdot(y, y).real)
            inner = np.einsum('nc,c->n', x.conj(), y).real
        elif block in ('K2', 'K3'):
            cross = []
            norms = []
            qnorms = []
            for m in (1, 2):
                x = a[:, :, :, m]
                y = q[:, :, m]
                cross.append(np.einsum('ncl,cl->n', x.conj(), y))
                norms.append(np.einsum('ncl,ncl->n', x.conj(), x).real)
                qnorms.append(float(np.vdot(y.ravel(), y.ravel()).real))
            if block == 'K2':
                own = norms[0]**2+norms[1]**2
                ref = qnorms[0]**2+qnorms[1]**2
                inner = abs(cross[0])**2+abs(cross[1])**2
            else:
                own = norms[0]**2*norms[1]
                ref = qnorms[0]**2*qnorms[1]
                inner = (cross[0]**2*cross[1].conj()).real
            dist = own+ref-2*inner
            tolerance = 256*np.finfo(np.float64).eps*np.maximum(
                np.maximum(abs(own)+abs(ref), 2*abs(inner)), np.finfo(np.float64).tiny)
            if np.any(dist < -tolerance):
                raise ArithmeticError('Negative kernel distance exceeds roundoff allowance')
            dist = np.maximum(dist, 0)
        else:
            raise ValueError('Unknown block: '+block)
        ix = start+np.flatnonzero(good)
        result[ix] = dist
        terms['self'][ix], terms['reference_self'][ix] = own, ref
        terms['twice_cross'][ix] = 2*inner
        supported = (own > 0) & (ref > 0)
        unit = np.full(len(own), np.nan)
        unit[supported] = 2-2*inner[supported]/np.sqrt(own[supported]*ref)
        if np.any(unit[supported] < -1e-12) or np.any(unit[supported] > 4+1e-12):
            raise ArithmeticError('Unit kernel distance exceeds roundoff allowance')
        terms['unit_distance'][ix] = np.clip(unit, 0, 4)
    return dict(distance=result, **terms) if return_terms else result


def scalar_contexts(values, target_index, contributor_index, euclidean_m,
                    network_m, targets: int, radii):
    """Mean of the same scalar field on the saved relation rows.

    Finite source values alone enter family-specific denominators. An empty
    context is NaN. Exact-location and protected-population rules are already
    bound in the supplied relation table; no new eligibility rule is invented.
    """
    field = np.asarray(values, np.float64)
    target_index = np.asarray(target_index, np.int64)
    contributor_index = np.asarray(contributor_index, np.int64)
    if not (len(target_index) == len(contributor_index) == len(euclidean_m) == len(network_m)):
        raise ValueError('Relationship arrays disagree')
    if len(target_index) and (target_index.min() < 0 or target_index.max() >= targets):
        raise ValueError('Target index out of range')
    observed = field[contributor_index]
    finite = np.isfinite(observed)
    result = {}
    for name, distances in [('network', network_m), ('euclidean', euclidean_m)]:
        distances = np.asarray(distances, np.float64)
        means = np.full((targets, len(radii)), np.nan)
        counts = np.zeros((targets, len(radii)), np.int32)
        sds = np.full_like(means, np.nan)
        for ri, radius in enumerate(radii):
            mask = finite & np.isfinite(distances) & (distances <= radius)
            n = np.bincount(target_index[mask], minlength=targets)
            sums = np.bincount(target_index[mask], weights=observed[mask], minlength=targets)
            np.divide(sums, n, out=means[:, ri], where=n > 0)
            # Two-pass centered accumulation avoids cancellation for almost
            # constant fields, including high-magnitude kernel distances.
            centered = observed[mask]-means[target_index[mask], ri]
            ss = np.bincount(target_index[mask], weights=centered**2, minlength=targets)
            np.divide(ss, n, out=sds[:, ri], where=n > 0)
            sds[:, ri] = np.sqrt(sds[:, ri])
            counts[:, ri] = n
        result[name+'_mean'] = means
        result[name+'_count'] = counts
        result[name+'_sd'] = sds
    return result
