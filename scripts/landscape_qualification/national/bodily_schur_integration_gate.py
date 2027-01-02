"""Live-factor H8 Schur coupling gate against original full-fit capture actions.

This callable retains the caller's one numeric scalar factor. It compares two
seeded dense Q probes for C=J.T A_H^-1 J using (a) resident compact cell
moments and (b) fresh original capture-level full-graph J/J.T actions. Every
H solve is checked by a separately bound original physical A_H callback.
Passing this gate is not a full fit or a substitute for final H/Q residuals.
"""
from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Callable

import numpy as np

from .bodily_cell_schur_adapters import CellCrossAdapter
from .bodily_q_action import QObservationOperator
from .bodily_scalar_factor_adapter import ScalarFactorAdapter

H_WIDTH=8
Q_WIDTH=64
ARRAY_RTOL=1e-8
MAX_SCALE_RTOL=1e-8
MAX_ABS_FLOOR=1e-12
SYMMETRY_RTOL=1e-8
H_RESIDUAL_RTOL=1e-8


def _array(a, shape, label, writable=False):
    v=np.asarray(a)
    if v.shape!=shape or v.dtype!=np.float64 or (writable and not v.flags.writeable):
        raise ValueError(f'{label} must be float64 {shape}'+(' and writable' if writable else ''))
    return v


def _digest(B):
    return hashlib.sha256(np.ascontiguousarray(B).tobytes()).hexdigest()


def _tile_dot(a,b,tile):
    total=0.
    for lo in range(0,len(a),tile):
        hi=min(len(a),lo+tile)
        total+=float(np.einsum('ij,ij->',a[lo:hi],b[lo:hi]))
    return total


def _tile_norm(a,tile):
    return math.sqrt(_tile_dot(a,a,tile))


def _parity(a,b,tile):
    ss=rr=0.;max_diff=max_ref=0.
    for lo in range(0,len(a),tile):
        hi=min(len(a),lo+tile)
        x=np.asarray(a[lo:hi]);y=np.asarray(b[lo:hi]);d=x-y
        ss+=float(np.einsum('ij,ij->',d,d))
        rr+=float(np.einsum('ij,ij->',y,y))
        max_diff=max(max_diff,float(np.max(np.abs(d),initial=0)))
        max_ref=max(max_ref,float(np.max(np.abs(y),initial=0)))
    rel=math.sqrt(ss/rr) if rr>0 else math.inf
    threshold=MAX_SCALE_RTOL*max_ref+MAX_ABS_FLOOR
    passed=bool(np.isfinite(rel) and rel<=ARRAY_RTOL and max_diff<=threshold)
    return dict(passed=passed,relative_l2=rel,max_abs_difference=max_diff,
                max_abs_reference=max_ref,max_abs_tolerance=threshold,
                relative_tolerance=ARRAY_RTOL)


def seeded_probe_rows(lo,hi,width,seed):
    """Deterministic dense float64 rows keyed by global node and Q column."""
    if not 0<=lo<=hi or width!=Q_WIDTH or seed<0:
        raise ValueError('invalid probe range/seed')
    row=(np.arange(lo,hi,dtype=np.uint64)+np.uint64(1))[:,None]
    col=np.arange(1,width+1,dtype=np.uint64)[None,:]
    with np.errstate(over='ignore'):
        x=(row*np.uint64(0x9e3779b97f4a7c15)) ^ (col*np.uint64(0xbf58476d1ce4e5b9))
        x^=np.uint64(seed)
        x^=x>>np.uint64(30);x*=np.uint64(0xbf58476d1ce4e5b9)
        x^=x>>np.uint64(27);x*=np.uint64(0x94d049bb133111eb)
        x^=x>>np.uint64(31)
    return 2.*((x>>np.uint64(11)).astype(np.float64)*(2.**-53))-1.


class LiveH8SchurGate:
    """No factorization or national allocation; all large arrays caller-owned.

    ``original_h_action(u,out)`` must fill physical ``A_H(Tu)`` using the
    independently bound original R, M, physical difference S and checked
    consistent-mass solve. It must not use the cell cache or mixed K as its
    residual oracle. ``original_chunks_factory`` must replay the frozen full
    fitting population on each of four original J/J.T actions. The supplied
    original observation operator is QObservationOperator, not a cell adapter.
    """

    def __init__(self, cross: CellCrossAdapter, scalar: ScalarFactorAdapter,
                 original_observation: QObservationOperator,
                 original_chunks_factory: Callable,
                 original_h_action: Callable, *, fit_binding_sha256: str,
                 h_first: int=0, tile_rows: int=65536):
        if not isinstance(cross,CellCrossAdapter) or not isinstance(scalar,ScalarFactorAdapter):
            raise ValueError('bound cache cross and live scalar factor required')
        if not isinstance(original_observation,QObservationOperator):
            raise ValueError('original capture-level QObservationOperator required')
        obs=cross.obs;n=cross.n
        if (scalar.n!=n or original_observation.n_nodes!=n or
                original_observation.H!=obs.H or
                original_observation.known_mass!=obs.G or
                _digest(original_observation.B)!=_digest(obs.B) or
                fit_binding_sha256!=obs.fit_binding_sha256 or
                not callable(original_chunks_factory) or not callable(original_h_action)):
            raise ValueError('original full-fit, B, G, graph or H callback binding differs')
        if not 0<=h_first or h_first+H_WIDTH>obs.H or H_WIDTH>cross.max_h_block or tile_rows<1:
            raise ValueError('registered H8 range or tile differs')
        scalar._fixed()
        self.cross=cross;self.scalar=scalar;self.original=original_observation
        self.chunks=original_chunks_factory;self.original_h_action=original_h_action
        self.n=n;self.o=cross.count;self.nodes=cross.observed
        self.lo=h_first;self.hi=h_first+H_WIDTH;self.tile=int(tile_rows)
        self.Bblock=np.ascontiguousarray(obs.B[:,self.lo:self.hi,:])
        self.fit_binding_sha256=fit_binding_sha256

    def _check_h(self,rhs,u,evaluated):
        evaluated.fill(0.)
        self.original_h_action(u,evaluated)
        ss=rr=0.
        for lo in range(0,self.n,self.tile):
            hi=min(self.n,lo+self.tile)
            ref=rhs[lo:hi];d=ref-evaluated[lo:hi]
            ss+=float(np.einsum('ij,ij->',d,d))
            rr+=float(np.einsum('ij,ij->',ref,ref))
        rel=math.sqrt(ss/rr) if rr>0 else math.inf
        if not np.isfinite(rel) or rel>H_RESIDUAL_RTOL:
            raise RuntimeError(f'fresh original H residual {rel} exceeds 1e-8')
        return rel

    def _extract_compact_h(self,u,out):
        roots=self.scalar.roots[self.scalar.labels[self.nodes]]
        for lo in range(0,self.o,self.tile):
            hi=min(self.o,lo+self.tile)
            ids=self.nodes[lo:hi];r=roots[lo:hi]
            out[lo:hi]=u[r]
            mask=ids!=r
            out[lo:hi][mask]+=u[ids[mask]]

    def _transpose_q(self,physical,out):
        out[:]=physical
        roots=self.scalar.roots;labels=self.scalar.labels
        for lo in range(0,self.n,self.tile):
            hi=min(self.n,lo+self.tile)
            rows=np.arange(lo,hi)
            r=roots[labels[lo:hi]]
            mask=rows!=r
            if np.any(mask):
                np.add.at(out,r[mask],np.array(physical[lo:hi][mask],copy=True))

    def _one(self,q,cached_out,reference_out,h_rhs,h_u,h_eval,
             compact_rhs,compact_solution):
        cross=self.cross;scalar=self.scalar;nodes=self.nodes
        cached_out.fill(0.)
        cross.j_compact(q,self.lo,self.hi,compact_rhs)
        h_rhs.fill(0.)
        for lo in range(0,self.o,self.tile):
            hi=min(self.o,lo+self.tile)
            h_rhs[nodes[lo:hi]]=compact_rhs[lo:hi]
        scalar.apply(h_rhs,h_u)
        cached_h_residual=self._check_h(h_rhs,h_u,h_eval)
        self._extract_compact_h(h_u,compact_solution)
        cross.jt_compact(compact_solution,self.lo,self.hi,cached_out)
        # Independent original full-graph J, then the same live factor and
        # fresh H oracle. No cache action participates in this reference path.
        cross.q_action._reconstruct(q)
        h_rhs.fill(0.)
        original=self.original
        original.action_q_to_h_block(cross.q_action.physical,self.Bblock,
                                     self.chunks(),out=h_rhs)
        first_diag=original.last_action_diagnostics
        if (not first_diag['full_model_treatment_complete'] or
                first_diag['unresolved_positive_rows']):
            raise RuntimeError('original J lacks complete fit population')
        scalar.apply(h_rhs,h_u)
        reference_h_residual=self._check_h(h_rhs,h_u,h_eval)
        scalar.reconstruct_physical(h_u,h_eval)
        cross.q_action.physical.fill(0.)
        original.action_h_block_to_q(h_eval,self.Bblock,self.chunks(),
                                     out=cross.q_action.physical)
        second_diag=original.last_action_diagnostics
        if (not second_diag['full_model_treatment_complete'] or
                second_diag['unresolved_positive_rows']):
            raise RuntimeError('original J.T lacks complete fit population')
        self._transpose_q(cross.q_action.physical,reference_out)
        return dict(cached_h_original_residual=cached_h_residual,
                    reference_h_original_residual=reference_h_residual,
                    array_parity=_parity(cached_out,reference_out,self.tile),
                    original_q_to_h_diagnostics=first_diag,
                    original_h_to_q_diagnostics=second_diag)

    def run(self,q_input,cached_out,reference_out,h_rhs,h_u,h_eval,
            compact_rhs,compact_solution,*,seeds=(20270101,20270102),
            full_aq_action: Callable|None=None):
        """Two probes; production may retain the same factor after passing.

        All arrays are writable caller-owned float64. ``q_input`` is filled
        from seeded global-ID tiles, so only one full Q input is needed. The
        original Q physical scratch belongs to ``cross.q_action``. The two
        full Q outputs are reused between probes. ``full_aq_action(q,out)``
        must include the full graph spatial penalty and observation and may
        overwrite reference_out only after array parity was measured.
        """
        n=self.n;o=self.o
        q=_array(q_input,(n,Q_WIDTH),'q_input',True)
        cached=_array(cached_out,(n,Q_WIDTH),'cached_out',True)
        reference=_array(reference_out,(n,Q_WIDTH),'reference_out',True)
        hr=_array(h_rhs,(n,H_WIDTH),'h_rhs',True)
        hu=_array(h_u,(n,H_WIDTH),'h_u',True)
        he=_array(h_eval,(n,H_WIDTH),'h_eval',True)
        cr=_array(compact_rhs,(o,H_WIDTH),'compact_rhs',True)
        cs=_array(compact_solution,(o,H_WIDTH),'compact_solution',True)
        arrays=(q,cached,reference,hr,hu,he,cr,cs,self.cross.q_action.physical)
        for i,a in enumerate(arrays):
            if any(np.shares_memory(a,b) for b in arrays[:i]):
                raise ValueError('H8 gate input/output/scratch arrays must not alias')
        if (len(seeds)!=2 or not all(isinstance(s,int) and s>=0 for s in seeds) or
                seeds[0]==seeds[1]):
            raise ValueError('two distinct predeclared nonnegative seeds required')
        self.scalar._fixed();factor_id=id(self.scalar.mixed.factor)
        records=[];cross_dot=[];cross_norm=[];probe_norm=[];curvature=[]
        started=time.monotonic()
        for index,seed in enumerate(seeds):
            for lo in range(0,n,self.tile):
                hi=min(n,lo+self.tile)
                q[lo:hi]=seeded_probe_rows(lo,hi,Q_WIDTH,seed)
            probe_norm.append(_tile_norm(q,self.tile))
            rec=self._one(q,cached,reference,hr,hu,he,cr,cs)
            if not rec['array_parity']['passed']:
                raise RuntimeError('cached and original coupling arrays differ')
            # Dot with the other seeded probe without storing a second full Q.
            opposite=seeds[1-index];dot=norm2=0.
            for lo in range(0,n,self.tile):
                hi=min(n,lo+self.tile)
                other=seeded_probe_rows(lo,hi,Q_WIDTH,opposite)
                dot+=float(np.einsum('ij,ij->',other,cached[lo:hi]))
                norm2+=float(np.einsum('ij,ij->',cached[lo:hi],cached[lo:hi]))
            cross_dot.append(dot);cross_norm.append(math.sqrt(norm2))
            if full_aq_action is not None:
                reference.fill(0.)
                full_aq_action(q,reference)
                aq_energy=_tile_dot(q,reference,self.tile)
                cross_energy=_tile_dot(q,cached,self.tile)
                schur_energy=aq_energy-cross_energy
                if (not np.isfinite(schur_energy) or schur_energy<=0):
                    raise RuntimeError('full Schur curvature is not positive')
                curvature.append(dict(aq_energy=aq_energy,coupling_energy=cross_energy,
                                      schur_energy=schur_energy,passed=True))
            records.append(rec)
        defect=abs(cross_dot[0]-cross_dot[1])
        norm_scale=max(probe_norm[1]*cross_norm[0],
                       probe_norm[0]*cross_norm[1],1e-300)
        normalized=defect/norm_scale
        dot_relative=defect/max(abs(cross_dot[0]),abs(cross_dot[1]),1e-300)
        if not np.isfinite(normalized) or normalized>SYMMETRY_RTOL:
            raise RuntimeError('coupling bilinear symmetry defect exceeds 1e-8')
        if id(self.scalar.mixed.factor)!=factor_id:
            raise RuntimeError('live factor changed during H8 gate')
        return dict(status='passed_h8_coupling_gate',h_columns=[self.lo,self.hi],
                    probes=list(seeds),probe_records=records,
                    coupling_symmetry=dict(normalized_defect=normalized,
                        dot_relative_defect=dot_relative,dot_values=cross_dot,
                        tolerance=SYMMETRY_RTOL,passed=True),
                    full_schur_curvature=curvature if full_aq_action is not None else 'not_supplied',
                    wall_s=time.monotonic()-started,
                    original_capture_actions=4,scalar_h8_solves=4,
                    factor_reused=True,original_physical_h_residual_checked=True,
                    final_full_H_Q_physical_residual_checked=False)

    def memory_contract(self):
        n=self.n;o=self.o
        full_q=8*n*64;full_h=8*n*8;compact_q=8*o*64;compact_h=8*o*8
        scalar_pair=32*n
        return dict(full_q_arrays_caller_owned=3,full_q_bytes_each=full_q,
            additional_q_action_physical_scratch_bytes=8*n*64,
            full_h8_arrays_caller_owned=3,full_h8_bytes_each=full_h,
            compact_h8_arrays_caller_owned=2,compact_h8_bytes_each=compact_h,
            compact_q_arrays_total=3,compact_q_bytes_each=compact_q,
            scalar_scaled_rhs_bytes=16*n,scalar_solve_result_bytes=16*n,
            explicit_scratch_bytes_upper_account=4*full_q+3*full_h+2*compact_h+3*compact_q+scalar_pair,
            excludes='resident cell CUDA arrays, host cache, numeric factor/K/M/S/R, original capture stream tiles, metric action scratch and OS page cache',
            disk='caller may use versioned memmaps for three full Q and H8 scratch; no factor serialization')
