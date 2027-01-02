"""Exact observed-support Schur action for the full national H/Q field.

O is the sorted set of nodes incident to the fitting observation operator R.
J=E J and bH=E bH are supported on O, but A_H and its mixed factor retain
all graph nodes and all spatial coupling. Each compact H inverse is exactly
E A_H^-1 E.T; no unseen node or edge is removed from the field. This module
does not replace the final full-H recovery and original physical residual.
"""
from __future__ import annotations

from collections.abc import Callable
from itertools import combinations

import numpy as np

from .bodily_q_action import CELLS, Q
from .bodily_scalar_factor_adapter import ScalarFactorAdapter
from .bodily_structured_q import StructuredQAction


def _matrix(value, shape, name, writable=False):
    a = np.asarray(value)
    if a.ndim != 2 or a.dtype != np.float64 or a.shape != shape:
        raise ValueError(f'{name} must be float64 {shape}')
    if writable and not a.flags.writeable:
        raise ValueError(f'{name} must be writable')
    return a


def _no_alias(*arrays):
    if any(np.shares_memory(a, b) for a, b in combinations(arrays, 2)):
        raise ValueError('compact Schur input and scratch arrays must not alias')


def _observed(nodes, n):
    o = np.asarray(nodes)
    if (o.ndim != 1 or o.dtype.kind not in 'iu' or not len(o) or
            np.any(o < 0) or np.any(o >= n) or np.any(o[1:] <= o[:-1])):
        raise ValueError('observed node IDs must be sorted, unique and in graph range')
    return o.astype(np.int64, copy=False)


def _positions(observed, node_ids):
    pos = np.searchsorted(observed, node_ids)
    if np.any(pos == len(observed)) or np.any(observed[pos] != node_ids):
        raise ValueError('attachment endpoint outside exact observation support')
    return pos


class CompactObservedInverse:
    """Apply E H^-1 E.T to compact physical H columns with one 2n RHS.

    The bound scalar factor is the full graph mixed K in component coordinates.
    We embed physical compact b at observed nodes, apply T.T *once* to the
    upper mixed RHS, solve the unchanged equilibrated factor, and extract
    physical E T u. No full n×Hblock array is created. Opt-in PARDISO mode
    uses the scalar adapter's declared 2n×batch scratch and one transient
    factor result of the same shape. This is a fixed linear inverse only
    while ScalarFactorAdapter's bound factor and matrices remain unchanged.
    """

    def __init__(self, scalar: ScalarFactorAdapter, observed_nodes,
                 *, max_columns: int = 128, tile_rows: int = 65536):
        if not isinstance(scalar, ScalarFactorAdapter):
            raise ValueError('bound scalar factor adapter required')
        if max_columns < 1 or tile_rows < 1:
            raise ValueError('positive compact batch and tile bounds required')
        self.scalar = scalar
        self.n = scalar.n
        self.observed = _observed(observed_nodes, self.n)
        self.count = len(self.observed)
        # The compressed H data term is exact only if all nonzero R rows and
        # columns belong to O. The scalar factor stores R in CSC already;
        # scan its index arrays in bounded tiles without constructing a mask.
        R = scalar.mixed.R
        if R.format != 'csc' or R.shape != (self.n, self.n):
            raise ValueError('bound full-graph R must be CSC')
        for col_lo in range(0, self.n, tile_rows):
            col_hi = min(col_lo+tile_rows, self.n)
            ptr = R.indptr[col_lo:col_hi+1]
            active = col_lo + np.flatnonzero(ptr[1:] > ptr[:-1])
            if len(active):
                _positions(self.observed, active)
            for row_lo in range(int(ptr[0]), int(ptr[-1]), tile_rows):
                row_hi = min(row_lo+tile_rows, int(ptr[-1]))
                _positions(self.observed, R.indices[row_lo:row_hi])
        self.max_columns = int(max_columns)
        self.tile_rows = int(tile_rows)
        self.roots = np.asarray(scalar.roots[self.scalar.labels[self.observed]], np.int64)
        self.nonroot = self.observed != self.roots
        self.last_apply = None

    def apply(self, physical_compact_rhs, out_compact):
        b = np.asarray(physical_compact_rhs)
        if b.ndim != 2:
            raise ValueError('physical compact RHS must be two dimensional')
        b = _matrix(b, (self.count, b.shape[1]), 'physical_compact_rhs')
        out = _matrix(out_compact, b.shape, 'out_compact', writable=True)
        _no_alias(b, out, self.scalar.batch_rhs if self.scalar.batch_rhs is not None
                  else self.scalar.scaled_rhs)
        if not 1 <= b.shape[1] <= self.max_columns:
            raise ValueError('compact column count exceeds declared bound')
        scalar = self.scalar
        scalar._fixed()
        e = scalar.equilibration
        for first in range(0,b.shape[1],scalar.batch_columns):
            count=min(scalar.batch_columns,b.shape[1]-first)
            rhs=(scalar.batch_rhs[:,:count] if scalar.batch_rhs is not None
                 else scalar.scaled_rhs[:,None])
            rhs.fill(0.)
            for local in range(count):
                j=first+local
                for lo in range(0,self.count,self.tile_rows):
                    hi=min(lo+self.tile_rows,self.count)
                    ids=self.observed[lo:hi]
                    values=b[lo:hi,j]
                    if not np.isfinite(values).all():
                        raise FloatingPointError('nonfinite compact physical H RHS')
                    rhs[ids,local]=e[ids]*values
                # Physical compact b receives T.T exactly once, including
                # nonroot contributions to its component root.
                for lo in range(0,self.count,self.tile_rows):
                    hi=min(lo+self.tile_rows,self.count)
                    mask=self.nonroot[lo:hi]
                    if np.any(mask):
                        roots=self.roots[lo:hi][mask]
                        values=b[lo:hi,j][mask]
                        np.add.at(rhs[:,local],roots,e[roots]*values)
            solved=scalar.mixed.factor.solve(rhs if scalar.batch_rhs is not None
                                             else scalar.scaled_rhs)
            if (solved.shape!=((2*self.n,count) if scalar.batch_rhs is not None
                               else (2*self.n,)) or not np.isfinite(solved).all()):
                raise FloatingPointError('nonfinite or malformed full-graph mixed solution')
            for local in range(count):
                j=first+local
                solution=solved[:,local] if scalar.batch_rhs is not None else solved
                for lo in range(0,self.count,self.tile_rows):
                    hi=min(lo+self.tile_rows,self.count)
                    roots=self.roots[lo:hi];ids=self.observed[lo:hi]
                    out[lo:hi,j]=e[roots]*solution[roots]
                    mask=self.nonroot[lo:hi]
                    if np.any(mask):
                        out[lo:hi,j][mask]+=e[ids[mask]]*solution[ids[mask]]
            del solved
        scalar._fixed()
        self.last_apply = dict(columns=b.shape[1], observed_nodes=self.count,
            native_batch_columns=scalar.batch_columns,
            native_factor_calls=(b.shape[1]+scalar.batch_columns-1)//scalar.batch_columns,
            graph_nodes=self.n, physical_compact_rhs=True,
            transform='T.T E.T then unchanged full mixed factor, extract E T',
            full_h_block_allocated=False, original_physical_residual_checked=False)

    def memory_contract(self, columns: int):
        if not 1 <= columns <= self.max_columns:
            raise ValueError('compact column count exceeds declared bound')
        return dict(compact_input_bytes=8*self.count*columns,
            compact_output_bytes=8*self.count*columns,
            persistent_2n_rhs_bytes=16*self.n*self.scalar.batch_columns,
            transient_2n_factor_solution_bytes=16*self.n*self.scalar.batch_columns,
            native_batch_columns=self.scalar.batch_columns,
            full_n_by_hblock_bytes=0,
            excludes='numeric factor, sparse M/S/R/K, UMFPACK internal workspace')


class CompactCrossAction:
    """Exact P J T_Q and T_Q.T J.T P.T using original fit moments.

    QObservationOperator supplies the frozen B, original G, tile settings and
    chunk validation. Its full-node output method cannot target compact O, so
    the same second-moment cross formula is scattered to O directly. Endpoint
    membership in O is checked on every source chunk; no connection is dropped.
    The Q physical scratch is caller-owned by StructuredQAction.
    """

    def __init__(self, q_action: StructuredQAction, chunks_factory: Callable,
                 observed_nodes, b_block_scratch: np.ndarray, *,
                 candidate_tile: int = 512, tile_rows: int = 8192):
        obs = q_action.observation
        self.q_action = q_action
        self.observation = obs
        self.chunks_factory = chunks_factory
        self.n = q_action.n
        self.observed = _observed(observed_nodes, self.n)
        self.count = len(self.observed)
        b = np.asarray(b_block_scratch)
        if (b.ndim != 3 or b.shape[0] != CELLS or b.shape[2] != Q or
                b.shape[1] < 1 or b.dtype != np.float64 or not b.flags.writeable or
                np.shares_memory(b, obs.B)):
            raise ValueError('distinct writable float64 64×block_width×64 B scratch required')
        if candidate_tile < 1 or tile_rows < 1 or not callable(chunks_factory):
            raise ValueError('positive tiles and fit chunk factory required')
        self.b_block = b
        self.block_width = b.shape[1]
        self.h_columns = obs.H
        self.candidate_tile = int(candidate_tile)
        self.tile_rows = int(tile_rows)
        self.roots = np.asarray(q_action.roots)
        self.labels = np.asarray(q_action.labels)
        if self.labels.shape != (self.n,):
            raise ValueError('Q component coordinates differ from graph')

    def _b(self, lo, hi):
        if not 0 <= lo < hi <= self.h_columns or hi-lo > self.block_width:
            raise ValueError('frozen B H block outside range')
        view = self.b_block[:, :hi-lo, :]
        view[:] = self.observation.B[:, lo:hi, :]
        return view

    def _reconstruct_q(self, working):
        out = self.q_action.physical
        for lo in range(0, self.n, self.tile_rows):
            hi = min(lo+self.tile_rows, self.n)
            rows = np.arange(lo, hi)
            roots = self.roots[self.labels[lo:hi]]
            out[lo:hi] = working[lo:hi]
            mask = rows != roots
            out[lo:hi][mask] += working[roots[mask]]

    def _transpose_q(self, physical):
        for lo in range(0, self.n, self.tile_rows):
            hi = min(lo+self.tile_rows, self.n)
            rows = np.arange(lo, hi)
            roots = self.roots[self.labels[lo:hi]]
            mask = rows != roots
            if np.any(mask):
                np.add.at(physical, roots[mask], np.array(physical[lo:hi][mask], copy=True))

    def _scatter(self, source, lo, hi, out, *, mode):
        obs = self.observation
        B = self._b(lo, hi)
        torch = obs.torch
        B_gpu = torch.as_tensor(B, dtype=torch.float64, device=obs.device) if torch else None
        for chunk in self.chunks_factory():
            missing, _ = obs._validate_chunk(chunk)
            if missing:
                raise RuntimeError('positive fit connector remains unresolved')
            ptr = chunk.candidate_ptr
            for a in range(0, len(chunk.g), obs.capture_tile):
                z = min(a+obs.capture_tile, len(chunk.g))
                cells = chunk.cells[a:z]
                if torch:
                    cell_gpu = torch.as_tensor(cells, dtype=torch.float64, device=obs.device)
                    bars = torch.einsum('ic,chq->ihq', cell_gpu, B_gpu)
                else:
                    bars = np.einsum('ic,chq->ihq', cells, B, optimize=True)
                for start in range(int(ptr[a]), int(ptr[z]), self.candidate_tile):
                    stop = min(int(ptr[z]), start+self.candidate_tile)
                    row = np.searchsorted(ptr[a+1:z+1], np.arange(start, stop), side='right')
                    uu, vv = chunk.u[start:stop], chunk.v[start:stop]
                    pu, pv = _positions(self.observed, uu), _positions(self.observed, vv)
                    m = chunk.second[start:stop]
                    gu = source[uu] if mode == 'qh' else source[pu]
                    gv = source[vv] if mode == 'qh' else source[pv]
                    zu = m[:, 0, None]*gu + m[:, 1, None]*gv
                    zv = m[:, 1, None]*gu + m[:, 2, None]*gv
                    weight = chunk.g[a+row] / obs.known_mass
                    if torch:
                        bar = bars[torch.as_tensor(row, dtype=torch.long, device=obs.device)]
                        zu_gpu = torch.as_tensor(zu, dtype=torch.float64, device=obs.device)
                        zv_gpu = torch.as_tensor(zv, dtype=torch.float64, device=obs.device)
                        if mode == 'qh':
                            ou = torch.bmm(bar, zu_gpu.unsqueeze(-1)).squeeze(-1)
                            ov = torch.bmm(bar, zv_gpu.unsqueeze(-1)).squeeze(-1)
                        else:
                            ou = torch.bmm(bar.transpose(1,2), zu_gpu.unsqueeze(-1)).squeeze(-1)
                            ov = torch.bmm(bar.transpose(1,2), zv_gpu.unsqueeze(-1)).squeeze(-1)
                        ou, ov = ou.cpu().numpy(), ov.cpu().numpy()
                    else:
                        bar = bars[row]
                        if mode == 'qh':
                            ou = np.einsum('ihq,iq->ih', bar, zu, optimize=True)
                            ov = np.einsum('ihq,iq->ih', bar, zv, optimize=True)
                        else:
                            ou = np.einsum('ihq,ih->iq', bar, zu, optimize=True)
                            ov = np.einsum('ihq,ih->iq', bar, zv, optimize=True)
                    if mode == 'qh':
                        np.add.at(out, pu, weight[:, None]*ou)
                        np.add.at(out, pv, weight[:, None]*ov)
                    else:
                        np.add.at(out, uu, weight[:, None]*ou)
                        np.add.at(out, vv, weight[:, None]*ov)

    def j_compact(self, q_working, lo, hi, out_h_compact):
        q = _matrix(q_working, (self.n, Q), 'q_working')
        out = _matrix(out_h_compact, (self.count, hi-lo), 'out_h_compact', writable=True)
        _no_alias(q, out, self.q_action.physical)
        self._reconstruct_q(q)
        out.fill(0.)
        self._scatter(self.q_action.physical, lo, hi, out, mode='qh')

    def jt_compact(self, h_compact, lo, hi, out_q_working):
        h = _matrix(h_compact, (self.count, hi-lo), 'h_compact')
        out = _matrix(out_q_working, (self.n, Q), 'out_q_working', writable=True)
        _no_alias(h, out, self.q_action.physical)
        physical = self.q_action.physical
        physical.fill(0.)
        self._scatter(h, lo, hi, physical, mode='hq')
        self._transpose_q(physical)
        np.add(out, physical, out=out)


class CompactFitRHS:
    """Direct original-fit H RHS on O; never creates a full-node H block."""

    def __init__(self, fit_inputs, observed_nodes, *, candidate_tile: int = 8192,
                 max_columns: int = 128):
        self.fit = fit_inputs
        self.observed = _observed(observed_nodes, int(fit_inputs.nodes))
        self.h_columns = int(fit_inputs.width)-Q
        if self.h_columns < 1 or candidate_tile < 1 or max_columns < 1:
            raise ValueError('invalid original fit H width or tile')
        self.candidate_tile = int(candidate_tile)
        self.max_columns = int(max_columns)
        self._stage = None

    def fill(self, lo, hi, out_compact):
        out = _matrix(out_compact, (len(self.observed), hi-lo), 'compact H RHS', writable=True)
        if not 0 <= lo < hi <= self.h_columns or hi-lo > self.max_columns:
            raise ValueError('H RHS block outside full original fit')
        fit = self.fit
        fit._assert_file('stage_target'); fit._assert_file('stage_source')
        if self._stage is None:
            stage = np.load(fit.paths['stage_target'], mmap_mode='r', allow_pickle=False)
            if (stage.shape != (fit.fit_rows, fit.width) or
                    stage.dtype != np.float32 or not stage.flags.f_contiguous):
                raise ValueError('bound staged H source shape/order differs')
            self._stage = stage
        out.fill(0.)
        for chunk, ids in fit._fit_chunks():
            ptr = chunk.candidate_ptr
            for start in range(0, len(chunk.u), self.candidate_tile):
                stop = min(start+self.candidate_tile, len(chunk.u))
                row = np.searchsorted(ptr[1:], np.arange(start, stop), side='right')
                pu = _positions(self.observed, chunk.u[start:stop])
                pv = _positions(self.observed, chunk.v[start:stop])
                hrows = np.asarray(self._stage[ids[row], lo:hi], np.float64)
                weight = chunk.g[row] / fit.G
                np.add.at(out, pu, weight[:, None]*hrows*chunk.first[start:stop, 0, None])
                np.add.at(out, pv, weight[:, None]*hrows*chunk.first[start:stop, 1, None])
        fit._assert_file('stage_target'); fit._assert_file('stage_source')


class CompactSchur:
    """Full-Q exact Schur action with only compact physical H block scratch."""

    def __init__(self, h_columns: int, block_width: int, n_observed: int,
                 aq_action: Callable, j_compact: Callable, jt_compact: Callable,
                 h_inverse: Callable, rhs_h_reader: Callable):
        if min(h_columns, block_width, n_observed) < 1:
            raise ValueError('positive H dimension, compact support and block width required')
        self.h_columns, self.block_width, self.n_observed = h_columns, block_width, n_observed
        self.aq_action, self.j_compact, self.jt_compact = aq_action, j_compact, jt_compact
        self.h_inverse, self.rhs_h_reader = h_inverse, rhs_h_reader

    def blocks(self):
        for lo in range(0, self.h_columns, self.block_width):
            yield lo, min(lo+self.block_width, self.h_columns)

    def _check(self, q, out_q, work_q, block_rhs, block_sol):
        q = np.asarray(q)
        if q.ndim != 2 or q.dtype != np.float64:
            raise ValueError('Q must be two-dimensional float64')
        _matrix(out_q, q.shape, 'out_q', writable=True)
        _matrix(work_q, q.shape, 'work_q', writable=True)
        _matrix(block_rhs, (self.n_observed, self.block_width), 'compact block RHS', writable=True)
        _matrix(block_sol, (self.n_observed, self.block_width), 'compact block solution', writable=True)
        _no_alias(q, out_q, work_q, block_rhs, block_sol)

    def action(self, q, out_q, work_q, block_rhs, block_sol):
        """AQ q - J.T E.T (E H^-1 E.T) E J q in working Q coordinates."""
        self._check(q, out_q, work_q, block_rhs, block_sol)
        self.aq_action(q, out_q)
        for lo, hi in self.blocks():
            rhs, sol = block_rhs[:, :hi-lo], block_sol[:, :hi-lo]
            self.j_compact(q, lo, hi, rhs)
            self.h_inverse(rhs, sol)
            work_q.fill(0.)
            self.jt_compact(sol, lo, hi, work_q)
            np.subtract(out_q, work_q, out=out_q)
        self._check_finite_q(out_q)

    def rhs(self, b_q_working, out_q, work_q, block_rhs, block_sol):
        """Working bQ - J.T E.T (E H^-1 E.T) compact physical bH."""
        self._check(b_q_working, out_q, work_q, block_rhs, block_sol)
        out_q[:] = b_q_working
        for lo, hi in self.blocks():
            rhs, sol = block_rhs[:, :hi-lo], block_sol[:, :hi-lo]
            self.rhs_h_reader(lo, hi, rhs)
            self.h_inverse(rhs, sol)
            work_q.fill(0.)
            self.jt_compact(sol, lo, hi, work_q)
            np.subtract(out_q, work_q, out=out_q)
        self._check_finite_q(out_q)

    @staticmethod
    def _check_finite_q(q):
        for lo in range(0, q.shape[0], 8192):
            if not np.isfinite(q[lo:lo+8192]).all():
                raise FloatingPointError('nonfinite compact Schur Q output')

    def recover_observed_h(self, q, block_rhs, block_sol, writer):
        """Recover E H; full-node H recovery and physical gate remain separate."""
        q = np.asarray(q)
        if q.ndim != 2 or q.dtype != np.float64:
            raise ValueError('Q must be two-dimensional float64')
        _matrix(block_rhs, (self.n_observed, self.block_width), 'compact block RHS', writable=True)
        _matrix(block_sol, (self.n_observed, self.block_width), 'compact block solution', writable=True)
        _no_alias(q, block_rhs, block_sol)
        for lo, hi in self.blocks():
            rhs, sol = block_rhs[:, :hi-lo], block_sol[:, :hi-lo]
            self.rhs_h_reader(lo, hi, rhs)
            self.j_compact(q, lo, hi, sol)
            np.subtract(rhs, sol, out=rhs)
            self.h_inverse(rhs, sol)
            writer(lo, hi, sol)
