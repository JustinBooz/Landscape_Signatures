"""Exact block-streamed Schur actions for the coupled H/Q normal equations.

All arrays, including the Q-sized accumulator and H block scratch, belong to
the caller. Callbacks use the caller's working coordinates. The outer fixed
preconditioned Q iteration is deliberately separate from these exact actions.
"""

from dataclasses import dataclass
from itertools import combinations
from typing import Callable

import numpy as np


def _finite_chunked(array):
    for lo in range(0, array.shape[0], 8192):
        if not np.isfinite(array[lo:lo+8192]).all():
            return False
    return True


def _check_buffers(*arrays):
    if any(not isinstance(a, np.ndarray) or a.dtype != np.float64 or a.ndim != 2
           for a in arrays):
        raise ValueError('all H/Q buffers must be 2D float64 arrays')
    if any(np.shares_memory(a, b) for a, b in combinations(arrays, 2)):
        raise ValueError('H/Q input and scratch buffers must not alias')


def _norm_sq_tiled(array):
    total = 0.
    for lo in range(0, array.shape[0], 8192):
        tile = array[lo:lo+8192]
        total += float(np.sum(tile * tile, dtype=np.float64))
    return total


@dataclass(frozen=True)
class JointSchur:
    h_columns: int
    block_width: int
    AQaction: Callable
    J_block: Callable
    JT_block: Callable
    Hsolve: Callable
    rhsH_reader: Callable

    def __post_init__(self):
        if self.h_columns <= 0 or not 8 <= self.block_width <= 32:
            raise ValueError('positive H columns and block width 8..32 required')

    def blocks(self):
        for lo in range(0, self.h_columns, self.block_width):
            yield lo, min(lo + self.block_width, self.h_columns)

    @staticmethod
    def _check(q, out_q, work_q, block_rhs, block_sol, width):
        _check_buffers(q, out_q, work_q, block_rhs, block_sol)
        if q.shape != out_q.shape or q.shape != work_q.shape:
            raise ValueError('Q input/output/work shapes differ')
        if block_sol.shape != block_rhs.shape or block_rhs.shape[1] < width:
            raise ValueError('H scratch must be distinct n by block-width arrays')
        if block_rhs.shape[0] != q.shape[0]:
            raise ValueError('H scratch node dimension differs')

    def action(self, q, out_q, work_q, block_rhs, block_sol):
        """out_q <- (AQ - JT Hsolve J)q; no full-H materialization."""
        self._check(q, out_q, work_q, block_rhs, block_sol, self.block_width)
        self.AQaction(q, out_q)
        for lo, hi in self.blocks():
            rhs = block_rhs[:, :hi-lo]; sol = block_sol[:, :hi-lo]
            self.J_block(q, lo, hi, rhs)
            self.Hsolve(rhs, sol)
            work_q.fill(0)
            self.JT_block(sol, lo, hi, work_q)
            out_q -= work_q
        if not _finite_chunked(out_q):
            raise FloatingPointError('nonfinite Schur action')

    def rhs(self, b_q, out_q, work_q, block_rhs, block_sol):
        """out_q <- bQ - JT Hsolve bH, reading each H RHS block once."""
        self._check(b_q, out_q, work_q, block_rhs, block_sol, self.block_width)
        out_q[:] = b_q
        for lo, hi in self.blocks():
            rhs = block_rhs[:, :hi-lo]; sol = block_sol[:, :hi-lo]
            self.rhsH_reader(lo, hi, rhs)
            self.Hsolve(rhs, sol)
            work_q.fill(0)
            self.JT_block(sol, lo, hi, work_q)
            out_q -= work_q
        if not _finite_chunked(out_q):
            raise FloatingPointError('nonfinite Schur RHS')

    def recover_h(self, q, block_rhs, block_sol, writer):
        """Yield Hsolve(bH-Jq) blocks to a versioned writer once Q is solved."""
        _check_buffers(q, block_rhs, block_sol)
        if block_sol.shape != block_rhs.shape or block_rhs.shape[0] != q.shape[0]:
            raise ValueError('H scratch shape differs from Q node dimension')
        if block_rhs.shape[1] < self.block_width:
            raise ValueError('H scratch width invalid')
        for lo, hi in self.blocks():
            rhs = block_rhs[:, :hi-lo]; sol = block_sol[:, :hi-lo]
            self.rhsH_reader(lo, hi, rhs)
            self.J_block(q, lo, hi, sol)
            rhs -= sol
            self.Hsolve(rhs, sol)
            if not _finite_chunked(sol):
                raise FloatingPointError('nonfinite recovered H block')
            writer(lo, hi, sol)


def joint_relative_residual(*, q, b_q, h_columns, block_width, AQaction,
                            AH_block, J_block, JT_block, rhsH_reader, H_reader,
                            q_residual, q_work, h_in, h_work, h_rhs):
    """Fresh physical H/Q residual; returns component and global relative norms.

    Three caller-owned H block arrays are reused, never an H bank. Q-only
    residuals cannot be passed off as this joint acceptance criterion.
    """
    if h_columns <= 0 or not 8 <= block_width <= 32:
        raise ValueError('invalid H block specification')
    _check_buffers(q,b_q,q_residual,q_work,h_in,h_work,h_rhs)
    if q.shape != b_q.shape or q.shape != q_residual.shape or q.shape != q_work.shape:
        raise ValueError('Q shapes differ')
    if (h_in.shape != h_work.shape or h_in.shape != h_rhs.shape or
            h_in.shape[0] != q.shape[0] or h_in.shape[1] < block_width):
        raise ValueError('H scratch shape differs')
    AQaction(q, q_residual)
    q_residual *= -1
    q_residual += b_q
    q_rhs_sq = _norm_sq_tiled(b_q)
    h_rhs_sq = 0.; h_res_sq = 0.
    for lo in range(0, h_columns, block_width):
        hi = min(lo + block_width, h_columns); width = hi-lo
        x = h_in[:, :width]; ax = h_work[:, :width]; rhs = h_rhs[:, :width]
        H_reader(lo, hi, x)
        AH_block(x, lo, hi, ax)
        q_work.fill(0)
        JT_block(x, lo, hi, q_work)
        q_residual -= q_work
        J_block(q, lo, hi, x)
        rhsH_reader(lo, hi, rhs)
        h_rhs_sq += _norm_sq_tiled(rhs)
        rhs -= ax
        rhs -= x
        h_res_sq += _norm_sq_tiled(rhs)
    q_res_sq = _norm_sq_tiled(q_residual)
    denom = h_rhs_sq + q_rhs_sq
    if not np.isfinite([denom,h_res_sq,q_res_sq]).all():
        raise FloatingPointError('invalid joint residual norm')
    return {'relative': float(np.sqrt((h_res_sq+q_res_sq)/(denom if denom else 1.))),
            'h_relative_to_h_rhs': float(np.sqrt(h_res_sq/(h_rhs_sq if h_rhs_sq else 1.))),
            'q_relative_to_q_rhs': float(np.sqrt(q_res_sq/(q_rhs_sq if q_rhs_sq else 1.))),
            'h_residual_sq': h_res_sq, 'q_residual_sq': q_res_sq,
            'h_rhs_sq': h_rhs_sq, 'q_rhs_sq': q_rhs_sq, 'joint_rhs_sq': denom,
            'zero_rhs_rule': 'component with zero RHS uses absolute residual norm; zero joint RHS uses absolute joint residual norm'}


def require_joint_accuracy(result, *, rtol):
    """Fail closed unless a fresh, two-component joint residual meets rtol."""
    fields=('relative','h_relative_to_h_rhs','q_relative_to_q_rhs',
            'h_residual_sq','q_residual_sq','h_rhs_sq','q_rhs_sq','joint_rhs_sq')
    if not 0 < rtol < 1 or not all(k in result for k in fields):
        raise ValueError('full joint residual and registered 0<rtol<1 required')
    h,q,hb,qb,b=(float(result[k]) for k in
                 ('h_residual_sq','q_residual_sq','h_rhs_sq','q_rhs_sq','joint_rhs_sq'))
    if not np.isfinite([float(result[k]) for k in fields]).all() or min(h,q,hb,qb)<0 or b<0:
        raise ValueError('invalid full joint residual components')
    if not np.isclose(b,hb+qb,rtol=1e-12,atol=1e-15):
        raise ValueError('inconsistent full joint RHS components')
    exact=float(np.sqrt((h+q)/(b if b else 1.)))
    h_own=float(np.sqrt(h/(hb if hb else 1.)))
    q_own=float(np.sqrt(q/(qb if qb else 1.)))
    if not all(np.isclose(result[k],v,rtol=1e-12,atol=1e-15) for k,v in
               (('relative',exact),('h_relative_to_h_rhs',h_own),
                ('q_relative_to_q_rhs',q_own))):
        raise ValueError('inconsistent full joint residual components')
    if max(exact,h_own,q_own) > rtol:
        raise ValueError('full joint residual exceeds registered tolerance')
    return True
