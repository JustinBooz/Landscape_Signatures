"""Stream exact H/Q cross blocks in the common component coordinates.

The fit binding owns the original attachment stream and physical H right-hand
side. StructuredQAction owns the original Q objective (observation plus its
separately declared lambda_q penalty). This module does not choose either
penalty coefficient or factorization. All national-sized buffers are supplied
by the caller, and the frozen B tensor is copied only in H-column blocks.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .bodily_joint_schur import JointSchur, joint_relative_residual
from .bodily_q_action import CELLS, Q
from .bodily_structured_q import StructuredQAction


def _array(value, shape, name, *, writable=False):
    a = np.asarray(value)
    if a.shape != shape or a.dtype != np.float64 or a.ndim != 2:
        raise ValueError(f'{name} must be float64 {shape}')
    if writable and not a.flags.writeable:
        raise ValueError(f'{name} must be writable')
    return a


def _distinct(*arrays):
    if any(np.shares_memory(a, b) for i, a in enumerate(arrays) for b in arrays[i+1:]):
        raise ValueError('joint input and scratch arrays must not alias')


class JointComponentAdapters:
    """Bind exact working cross actions and fresh original physical residual.

    ``physical_h_scratch`` is one caller-owned n×block_width buffer. The Q
    physical scratch is already caller-owned by ``StructuredQAction``. The
    supplied B scratch is only 64×block_width×64; B itself is the frozen,
    already-bound tensor inside the Q observation operator.
    """

    def __init__(self, fit_inputs, q_action: StructuredQAction,
                 physical_h_scratch: np.ndarray, b_block_scratch: np.ndarray,
                 *, tile_rows: int = 8192):
        n, fit_width = int(fit_inputs.nodes), int(fit_inputs.width)
        width = fit_width - Q
        if q_action.n != n or q_action.observation.n_nodes != n:
            raise ValueError('fit and Q graph node counts differ')
        if (width < 1 or width != q_action.observation.H or
                fit_inputs.G != q_action.observation.known_mass):
            raise ValueError('frozen H/Q width or original G differs from fit binding')
        h = np.asarray(physical_h_scratch)
        b = np.asarray(b_block_scratch)
        if (h.ndim != 2 or h.shape[0] != n or h.dtype != np.float64 or
                h.shape[1] < 8 or h.shape[1] > 32 or not h.flags.writeable):
            raise ValueError('physical_h_scratch must be writable float64 n×8..32')
        if (b.shape != (CELLS, h.shape[1], Q) or b.dtype != np.float64 or
                not b.flags.writeable):
            raise ValueError('b_block_scratch must be writable float64 64×block_width×64')
        if np.shares_memory(b, q_action.observation.B):
            raise ValueError('B block scratch must not alias frozen B')
        if tile_rows < 1:
            raise ValueError('tile_rows must be positive')
        if not callable(fit_inputs.chunks_factory) or not callable(fit_inputs.fill_rhs_block):
            raise ValueError('full-fit attachment and H RHS readers required')
        _distinct(h, q_action.physical)
        self.fit = fit_inputs
        self.q_action = q_action
        self.n, self.h_columns, self.block_width = n, width, h.shape[1]
        self.physical_h = h
        self.b_block = b
        self.roots = np.asarray(q_action.roots)
        self.labels = np.asarray(q_action.labels)
        if (self.labels.shape != (n,) or self.roots.ndim != 1 or
                self.roots.size < 1 or np.any(self.roots < 0) or
                np.any(self.roots >= n) or np.any(self.labels < 0) or
                np.any(self.labels >= len(self.roots)) or
                not np.array_equal(self.labels[self.roots], np.arange(len(self.roots)))):
            raise ValueError('invalid common component coordinates')
        self.tile_rows = int(tile_rows)

    def _b(self, lo: int, hi: int):
        if not 0 <= lo < hi <= self.h_columns or hi-lo > self.block_width:
            raise ValueError('H block outside frozen B width')
        view = self.b_block[:, :hi-lo, :]
        view[:] = self.q_action.observation.B[:, lo:hi, :]
        return view

    def _reconstruct(self, working, physical):
        """physical=T working; root constants and nonroot deviations."""
        if working.shape != physical.shape:
            raise ValueError('coordinate reconstruction shape differs')
        for lo in range(0, self.n, self.tile_rows):
            hi = min(lo+self.tile_rows, self.n)
            rows = np.arange(lo, hi)
            roots = self.roots[self.labels[lo:hi]]
            physical[lo:hi] = working[lo:hi]
            mask = rows != roots
            physical[lo:hi][mask] += working[roots[mask]]

    def _transpose_inplace(self, physical):
        """physical <- T.T physical, adding nonroot derivatives at roots."""
        for lo in range(0, self.n, self.tile_rows):
            hi = min(lo+self.tile_rows, self.n)
            rows = np.arange(lo, hi)
            roots = self.roots[self.labels[lo:hi]]
            mask = rows != roots
            if np.any(mask):
                values = np.array(physical[lo:hi][mask], copy=True)
                np.add.at(physical, roots[mask], values)

    def physical_rhs_q_to_working(self, physical_bq, out):
        b = _array(physical_bq, (self.n, Q), 'physical_bq')
        result = _array(out, b.shape, 'working_bq', writable=True)
        _distinct(b, result)
        result[:] = b
        self._transpose_inplace(result)

    def aq_working(self, q_working, out_working):
        self.q_action.action(q_working, out_working)

    def j_working(self, q_working, lo, hi, out_h):
        q = _array(q_working, (self.n, Q), 'q_working')
        out = _array(out_h, (self.n, hi-lo), 'out_h', writable=True)
        _distinct(q, out, self.q_action.physical, self.physical_h)
        b = self._b(lo, hi)
        self._reconstruct(q, self.q_action.physical)
        out.fill(0)
        self.q_action.observation.action_q_to_h_block(
            self.q_action.physical, b, self.fit.chunks_factory(), out=out)
        self._require_complete()
        self._transpose_inplace(out)

    def jt_working(self, h_working, lo, hi, out_q):
        h = _array(h_working, (self.n, hi-lo), 'h_working')
        out = _array(out_q, (self.n, Q), 'out_q', writable=True)
        _distinct(h, out, self.physical_h, self.q_action.physical)
        b = self._b(lo, hi)
        physical = self.physical_h[:, :hi-lo]
        self._reconstruct(h, physical)
        q_physical = self.q_action.physical
        q_physical.fill(0)
        self.q_action.observation.action_h_block_to_q(
            physical, b, self.fit.chunks_factory(), out=q_physical)
        self._require_complete()
        self._transpose_inplace(q_physical)
        np.add(out, q_physical, out=out)

    def rhs_h_working(self, lo, hi, out_h):
        out = _array(out_h, (self.n, hi-lo), 'out_h', writable=True)
        self.fit.fill_rhs_block(out, lo)
        self._transpose_inplace(out)

    def schur(self, h_solve: Callable) -> JointSchur:
        """Fixed exact linear H solve must be separately bound by the caller."""
        if not callable(h_solve):
            raise ValueError('Hsolve must be a fixed linear callable')
        return JointSchur(self.h_columns, self.block_width, self.aq_working,
                          self.j_working, self.jt_working, h_solve,
                          self.rhs_h_working)

    def _require_complete(self):
        diagnostics = self.q_action.observation.last_action_diagnostics
        if diagnostics is None or not diagnostics['full_model_treatment_complete']:
            raise RuntimeError('cross action lacks full-model connector treatment')

    def original_joint_residual(self, *, q_working, physical_bq, h_working_reader,
                                original_ah_from_working, q_residual, q_work,
                                h_in, h_work, h_rhs):
        """Fresh original-physical residual for *both* coupled equations.

        ``original_ah_from_working(working, physical, lo, hi, out)`` must
        evaluate original H observation on physical H and the independently
        registered lambda_h penalty from the unrounded component constant and
        deviation. A physical-only callback is deliberately incompatible:
        reconstructing c+d can erase a small deviation beside a large c.
        The H reader supplies working component coordinates one block at a time.
        """
        u = _array(q_working, (self.n, Q), 'q_working')
        bq = _array(physical_bq, u.shape, 'physical_bq')
        qphys = self.q_action.physical
        _distinct(u, bq, qphys, q_residual, q_work, h_in, h_work, h_rhs,
                  self.physical_h)
        self._reconstruct(u, qphys)

        def aq_physical(_q, out):
            # StructuredQAction preserves its lambda_q decomposition here;
            # its physical normal is before T.T and uses the original moments.
            self.q_action._physical_normal(u, out)
            self._require_complete()

        def j_physical(_q, lo, hi, out):
            out.fill(0)
            self.q_action.observation.action_q_to_h_block(
                qphys, self._b(lo, hi), self.fit.chunks_factory(), out=out)
            self._require_complete()

        def jt_physical(h, lo, hi, out):
            self.q_action.observation.action_h_block_to_q(
                h, self._b(lo, hi), self.fit.chunks_factory(), out=out)
            self._require_complete()

        def h_physical_reader(lo, hi, out):
            h_working_reader(lo, hi, out)
            self.physical_h[:, :hi-lo] = out
            self._reconstruct(out, out)

        def ah_original(physical, lo, hi, out):
            original_ah_from_working(
                self.physical_h[:, :hi-lo], physical, lo, hi, out)

        def h_rhs_reader(lo, hi, out):
            self.fit.fill_rhs_block(out, lo)

        return joint_relative_residual(
            q=qphys, b_q=bq, h_columns=self.h_columns,
            block_width=self.block_width, AQaction=aq_physical,
            AH_block=ah_original, J_block=j_physical,
            JT_block=jt_physical, rhsH_reader=h_rhs_reader,
            H_reader=h_physical_reader, q_residual=q_residual,
            q_work=q_work, h_in=h_in, h_work=h_work, h_rhs=h_rhs)
