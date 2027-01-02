"""Stream the original 2112-entry H/Q attachment objective.

Stored targets are (h_H,h_Q), with h_H=sum_c p_c y_c,
h_Q=sum_c p_c B_c.T y_c and d1=sum_c p_c ||y_c||².  The original loss at
each attachment is sum_c p_c ||y_c-H-B_c Q||².  Its Q quadratic therefore
uses sum_c p_c B_c.T B_c, not Bbar.T Bbar.  Candidate first/second moments
integrate over attachment locations.  The caller binds all original targets,
physical fields and frozen B; this module never opens outcomes or selects rows.
"""
from __future__ import annotations

import numpy as np


CELLS = 64
Q = 64


def _field(chunk, name):
    return chunk[name] if isinstance(chunk, dict) else getattr(chunk, name)


class FieldScoreAccumulator:
    """One attachment chunk, ascending H blocks, and original Q64 target."""

    def __init__(self, chunk, d1, q_nodes, q_target, *, h_width, candidate_tile=8192):
        ptr = np.asarray(_field(chunk, 'candidate_ptr'))
        u = np.asarray(_field(chunk, 'u'))
        v = np.asarray(_field(chunk, 'v'))
        first = np.asarray(_field(chunk, 'first'))
        second = np.asarray(_field(chunk, 'second'))
        cells = np.asarray(_field(chunk, 'cells'))
        d1 = np.asarray(d1)
        n = len(d1)
        if (d1.dtype != np.float64 or d1.shape != (n,) or
                np.any(~np.isfinite(d1)) or np.any(d1 < 0) or
                ptr.shape != (n + 1,) or ptr.dtype.kind not in 'iu' or
                ptr[0] != 0 or ptr[-1] != len(u) or np.any(np.diff(ptr) < 0) or
                len(v) != len(u) or u.dtype.kind not in 'iu' or v.dtype.kind not in 'iu' or
                first.shape != (len(u), 2) or first.dtype != np.float64 or
                second.shape != (len(u), 3) or second.dtype != np.float64 or
                cells.shape != (n, CELLS) or cells.dtype != np.float64 or
                np.any(~np.isfinite(first)) or np.any(~np.isfinite(second)) or
                np.any(~np.isfinite(cells)) or np.any(cells < 0) or
                np.any(np.diff(ptr) == 0) or
                # The original H/H block is I, requiring normalized cell
                # mass. Reject inconsistent input; never renormalize it here.
                np.any(np.abs(cells.sum(axis=1) - 1.) > 1e-12)):
            raise ValueError('invalid original attachment moments, cells or d1')
        if (not isinstance(h_width, int) or h_width < 1 or
                not isinstance(candidate_tile, int) or candidate_tile < 1):
            raise ValueError('positive H width and candidate tile required')
        if (np.any(u < 0) or np.any(v < 0) or
                np.any(first < -1e-14) or np.any(second < -1e-14)):
            raise ValueError('negative attachment endpoint or moment')
        row = np.searchsorted(ptr[1:], np.arange(len(u)), side='right')
        first_mass = np.zeros(n, np.float64)
        second_mass = np.zeros(n, np.float64)
        np.add.at(first_mass, row, first.sum(axis=1))
        np.add.at(second_mass, row, second[:, 0] + 2*second[:, 1] + second[:, 2])
        if (np.any(np.abs(first_mass - 1.) > 1e-10) or
                np.any(np.abs(second_mass - 1.) > 1e-10)):
            raise ValueError('original attachment moment mass differs from one')
        q = None if q_nodes is None else np.asarray(q_nodes)
        qt = None if q_target is None else np.asarray(q_target)
        if (q is None) != (qt is None):
            raise ValueError('physical Q64 and original h_Q must be supplied together')
        if q is not None and (q.ndim != 2 or q.shape[1] != Q or q.dtype != np.float64 or
                              qt.shape != (n, Q) or qt.dtype != np.float64 or
                              np.any(~np.isfinite(qt)) or
                              np.any(u >= len(q)) or np.any(v >= len(q))):
            raise ValueError('physical Q64 or original h_Q differs from moments')
        self.chunk, self.d1, self.q, self.q_target = chunk, d1, q, qt
        self.ptr, self.u, self.v = ptr, u, v
        self.first, self.second, self.cells = first, second, cells
        self.h_width, self.candidate_tile = h_width, candidate_tile
        self.next_column = 0
        self.h_linear = np.zeros(n, np.float64)
        self.q_linear = np.zeros(n, np.float64)
        self.h_quadratic = np.zeros(n, np.float64)
        self.cross_quadratic = np.zeros(n, np.float64)
        self.q_quadratic = np.zeros(n, np.float64)
        if q is not None:
            for lo in range(0, len(u), candidate_tile):
                hi = min(lo+candidate_tile, len(u))
                row = np.searchsorted(ptr[1:], np.arange(lo, hi), side='right')
                weighted_q = (first[lo:hi, 0, None]*q[u[lo:hi]] +
                              first[lo:hi, 1, None]*q[v[lo:hi]])
                np.add.at(self.q_linear, row,
                          np.einsum('rq,rq->r', qt[row], weighted_q))

    def add_block(self, first_column, h_nodes, h_target, b_cells=None):
        """Add physical H, original h_H, and frozen B[c,Hblock,q] slice."""
        h = np.asarray(h_nodes)
        y = np.asarray(h_target)
        width = h.shape[1] if h.ndim == 2 else 0
        if (first_column != self.next_column or width < 1 or
                first_column + width > self.h_width or
                h.ndim != 2 or h.dtype != np.float64 or
                y.shape != (len(self.d1), width) or y.dtype != np.float64 or
                np.any(~np.isfinite(y)) or
                np.any(self.u >= len(h)) or np.any(self.v >= len(h))):
            raise ValueError('H block/target shape or column order differs')
        if self.q is None:
            if b_cells is not None:
                raise ValueError('B cannot be supplied for scalar H-only score')
            b = None
        else:
            b = np.asarray(b_cells)
            if b.shape != (CELLS, width, Q) or b.dtype != np.float64 or np.any(~np.isfinite(b)):
                raise ValueError('frozen B block must be float64 (64,Hblock,64)')
        active = np.flatnonzero(np.any(self.cells != 0., axis=0)) if b is not None else []
        for lo in range(0, len(self.u), self.candidate_tile):
            hi = min(lo + self.candidate_tile, len(self.u))
            row = np.searchsorted(self.ptr[1:], np.arange(lo, hi), side='right')
            hu = np.asarray(h[self.u[lo:hi]], np.float64)
            hv = np.asarray(h[self.v[lo:hi]], np.float64)
            m1, m2 = self.first[lo:hi], self.second[lo:hi]
            linear = np.einsum('rh,rh->r', y[row], m1[:, 0, None]*hu+m1[:, 1, None]*hv)
            hh = (m2[:, 0]*np.einsum('rh,rh->r', hu, hu) +
                  2*m2[:, 1]*np.einsum('rh,rh->r', hu, hv) +
                  m2[:, 2]*np.einsum('rh,rh->r', hv, hv))
            np.add.at(self.h_linear, row, linear)
            np.add.at(self.h_quadratic, row, hh)
            if b is not None:
                qu, qv = self.q[self.u[lo:hi]], self.q[self.v[lo:hi]]
                mixu = np.zeros_like(hu); mixv = np.zeros_like(hv)
                qquad = np.zeros(hi-lo, np.float64)
                for c in active:
                    p = self.cells[row, c]
                    if not np.any(p): continue
                    bu = qu@b[c].T; bv = qv@b[c].T
                    mixu += p[:, None]*bu; mixv += p[:, None]*bv
                    qquad += p*(m2[:, 0]*np.einsum('rh,rh->r', bu, bu) +
                                2*m2[:, 1]*np.einsum('rh,rh->r', bu, bv) +
                                m2[:, 2]*np.einsum('rh,rh->r', bv, bv))
                cross = 2*(m2[:, 0]*np.einsum('rh,rh->r', hu, mixu) +
                           m2[:, 1]*(np.einsum('rh,rh->r', hu, mixv) +
                                     np.einsum('rh,rh->r', hv, mixu)) +
                           m2[:, 2]*np.einsum('rh,rh->r', hv, mixv))
                np.add.at(self.cross_quadratic, row, cross)
                np.add.at(self.q_quadratic, row, qquad)
        self.next_column += width
        return self

    def finish(self):
        if self.next_column != self.h_width:
            raise ValueError('incomplete H width; expected-loss score cannot be finalized')
        linear = self.h_linear+self.q_linear
        quadratic = self.h_quadratic+self.cross_quadratic+self.q_quadratic
        loss = self.d1-2*linear+quadratic
        if np.any(~np.isfinite(loss)):
            raise FloatingPointError('nonfinite original expected loss')
        return dict(model='original_H_Q_cell_quadratic' if self.q is not None else
                    'scalar_H_projection_only', expected_loss=loss, d1=self.d1.copy(),
                    linear=linear, quadratic=quadratic, h_linear=self.h_linear.copy(),
                    q_linear=self.q_linear.copy(), h_quadratic=self.h_quadratic.copy(),
                    cross_quadratic=self.cross_quadratic.copy(),
                    q_quadratic=self.q_quadratic.copy(), captures=len(loss),
                    columns=self.h_width)


def score_scalar_h_projection(chunk, nodal_scalar, target_scalar, *, candidate_tile=8192):
    """H-only surrogate MSE against the projected saved linear statistic.

    The omitted within-capture target variance is constant across candidate
    fields, so their score differences are valid for this H-only proxy. This
    absolute MSE is not the full original reconstruction loss or a Q64 score.
    """
    h = np.asarray(nodal_scalar)
    y = np.asarray(target_scalar)
    if h.ndim != 1 or y.ndim != 1 or h.dtype != np.float64 or y.dtype != np.float64:
        raise ValueError('scalar H and scalar targets must be float64 vectors')
    return (FieldScoreAccumulator(chunk, y*y, None, None, h_width=1,
                                  candidate_tile=candidate_tile)
            .add_block(0, h[:, None], y[:, None]).finish())


def weighted_score_sums(expected_loss, original_weight, original_delta):
    """Additive chunk totals; divide summed numerators by summed mass once.

    This preserves capture weighting across differently sized chunks. Callers
    must bind the population and compare total mass with its frozen normalizer.
    """
    loss, weight, delta = map(np.asarray,
                             (expected_loss, original_weight, original_delta))
    if (loss.ndim != 1 or weight.shape != loss.shape or delta.shape != loss.shape
            or any(a.dtype != np.float64 for a in (loss, weight, delta))
            or any(not np.isfinite(a).all() for a in (loss, weight, delta))
            or np.any(weight < 0) or np.any(delta < 0)):
        raise ValueError('finite original float64 loss, weight and delta required')
    g = weight * delta
    numerator = float(np.dot(g, loss))
    mass = float(np.sum(g, dtype=np.float64))
    if not np.isfinite(numerator + mass):
        raise FloatingPointError('nonfinite weighted score totals')
    return dict(weighted_loss_sum=numerator, weight_sum=mass, captures=len(loss))
