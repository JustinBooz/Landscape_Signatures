"""Bind the exact resident cell moments to full-graph structured Q Schur actions.

Only direct observation work is gathered to compact support. The graph penalty,
scalar mixed inverse, working Q coefficients and physical residual stay on the
entire graph. These adapters never inspect capture chunks. A final fit still
requires a fresh, independently bound original physical H/Q residual gate.
"""
from __future__ import annotations

import hashlib
import numpy as np

from .bodily_cell_cuda import ResidentCompactCUDAOperator


def _matrix(a, shape, name, writable=False):
    v=np.asarray(a)
    if v.shape!=shape or v.dtype!=np.float64 or (writable and not v.flags.writeable):
        raise ValueError(f'{name} must be writable float64 {shape}' if writable else
                         f'{name} must be float64 {shape}')
    return v


class CellObservationAdapter:
    """QObservationOperator-compatible observation-only full-graph action.

    ``compact_input`` and ``compact_output`` are distinct caller-owned O×64
    float64 arrays. ``chunks`` is ignored intentionally; pass a null factory to
    StructuredQAction so no fit capture stream is opened on each action.
    """

    def __init__(self, resident: ResidentCompactCUDAOperator, B, G: float,
                 global_nodes, compact_input, compact_output, *,
                 fit_binding_sha256: str, cache_complete_sha256: str):
        n=resident.global_n; o=resident.n
        nodes=np.asarray(global_nodes)
        b=np.asarray(B)
        if (nodes.shape!=(o,) or nodes.dtype!=np.int64 or
                hashlib.sha256(np.ascontiguousarray(nodes).tobytes()).hexdigest()!=resident.support_sha256):
            raise ValueError('resident observation support differs')
        if (b.shape!=(64,resident.H,64) or b.dtype!=np.float64 or
                hashlib.sha256(np.ascontiguousarray(b).tobytes()).hexdigest()!=resident.B_sha256):
            raise ValueError('frozen B differs from resident cache')
        if not np.isfinite(G) or G<=0:
            raise ValueError('invalid full-fit G')
        if any(not isinstance(x,str) or len(x)!=64 or any(c not in '0123456789abcdef' for c in x)
               for x in (fit_binding_sha256,cache_complete_sha256)):
            raise ValueError('fit/cache binding digests required')
        if (resident.source_binding.get('cache_payload_sha256') is None or
                resident.source_binding.get('fit_binding_sha256')!=fit_binding_sha256 or
                resident.source_binding.get('cache_complete_sha256')!=cache_complete_sha256 or
                resident.source_binding.get('full_fit_G')!=float(G)):
            raise ValueError('resident full-fit/cache binding differs')
        self.resident=resident;self.B=b;self.G=float(G)
        self.n_nodes=n;self.H=resident.H;self.known_mass=float(G)
        self.nodes=nodes;self.count=o
        self.compact_input=_matrix(compact_input,(o,64),'compact_input',True)
        self.compact_output=_matrix(compact_output,(o,64),'compact_output',True)
        if np.shares_memory(self.compact_input,self.compact_output):
            raise ValueError('compact input and output alias')
        self.fit_binding_sha256=fit_binding_sha256
        self.cache_complete_sha256=cache_complete_sha256
        self.last_action_diagnostics=None

    def action_q(self, global_physical_q, chunks=None, *, out):
        q=_matrix(global_physical_q,(self.n_nodes,64),'global_physical_q')
        result=_matrix(out,(self.n_nodes,64),'out',True)
        if np.shares_memory(q,result):
            raise ValueError('global observation source and output alias')
        for lo in range(0,self.count,65536):
            hi=min(self.count,lo+65536)
            self.compact_input[lo:hi]=q[self.nodes[lo:hi]]
        self.compact_output.fill(0.)
        self.resident.action_q(self.compact_input,self.compact_output)
        result.fill(0.)
        for lo in range(0,self.count,65536):
            hi=min(self.count,lo+65536)
            result[self.nodes[lo:hi]]=self.compact_output[lo:hi]
        self.last_action_diagnostics=dict(full_model_treatment_complete=True,
            unresolved_positive_rows=0,source='bound_exact_cell_cache',
            capture_chunks_consumed=0,fit_binding_sha256=self.fit_binding_sha256,
            cache_complete_sha256=self.cache_complete_sha256)
        return result


class CellCrossAdapter:
    """Compact J and working-coordinate J.T using the same resident cache.

    q_action.physical is the caller-owned global n×64 reconstruction/transpose
    scratch. ``compact_q`` is distinct O×64 input/output; no full n×H block is
    allocated. The reverse action applies T.T exactly once after scattering.
    """

    def __init__(self, q_action, compact_q, *, max_h_block: int=128,
                 tile_rows: int=65536):
        obs=q_action.observation
        if not isinstance(obs,CellObservationAdapter):
            raise ValueError('StructuredQAction must use bound cell observation')
        if max_h_block<1 or max_h_block>obs.resident.max_h_block or tile_rows<1:
            raise ValueError('H block outside resident registration')
        self.q_action=q_action;self.obs=obs;self.resident=obs.resident
        self.observed=obs.nodes;self.count=obs.count;self.n=obs.n_nodes
        self.h_columns=obs.H;self.max_h_block=max_h_block;self.tile_rows=tile_rows
        self.compact_q=_matrix(compact_q,(self.count,64),'compact_q',True)
        if np.shares_memory(self.compact_q,obs.compact_input) or np.shares_memory(self.compact_q,obs.compact_output):
            raise ValueError('cross compact scratch aliases observation scratch')
        self.roots=q_action.roots;self.labels=q_action.labels

    def _block(self, lo, hi):
        if not 0<=lo<hi<=self.h_columns or hi-lo>self.max_h_block:
            raise ValueError('H block outside registered range')
        return np.ascontiguousarray(self.obs.B[:,lo:hi,:])

    def j_compact(self, q_working, lo, hi, out_h_compact):
        q=_matrix(q_working,(self.n,64),'q_working')
        h=_matrix(out_h_compact,(self.count,hi-lo),'out_h_compact',True)
        if np.shares_memory(q,h) or np.shares_memory(q,self.q_action.physical):
            raise ValueError('cross input/output aliases physical scratch')
        self.q_action._reconstruct(q)
        for a in range(0,self.count,self.tile_rows):
            z=min(self.count,a+self.tile_rows)
            self.compact_q[a:z]=self.q_action.physical[self.observed[a:z]]
        h.fill(0.)
        self.resident.action_q_to_h_block(self.compact_q,self._block(lo,hi),h)

    def jt_compact(self, h_compact, lo, hi, out_q_working):
        h=_matrix(h_compact,(self.count,hi-lo),'h_compact')
        out=_matrix(out_q_working,(self.n,64),'out_q_working',True)
        if np.shares_memory(h,out) or np.shares_memory(out,self.q_action.physical):
            raise ValueError('cross input/output aliases physical scratch')
        self.compact_q.fill(0.)
        self.resident.action_h_block_to_q(h,self._block(lo,hi),self.compact_q)
        physical=self.q_action.physical
        physical.fill(0.)
        for a in range(0,self.count,self.tile_rows):
            z=min(self.count,a+self.tile_rows)
            physical[self.observed[a:z]]=self.compact_q[a:z]
        # At a component root, T.T adds every nonroot physical derivative.
        # Copy each tile before root updates, so the transpose occurs once.
        for a in range(0,self.n,self.tile_rows):
            z=min(self.n,a+self.tile_rows)
            rows=np.arange(a,z)
            roots=self.roots[self.labels[a:z]]
            mask=rows!=roots
            if np.any(mask):
                values=np.array(physical[a:z][mask],copy=True)
                np.add.at(physical,roots[mask],values)
        np.add(out,physical,out=out)

    def memory_contract(self, block_width: int):
        if not 1<=block_width<=self.max_h_block:
            raise ValueError('block outside bound')
        return dict(global_physical_q_scratch_bytes=8*self.n*64,
                    compact_q_scratch_bytes=8*self.count*64,
                    compact_h_input_output_bytes_each=8*self.count*block_width,
                    resident_cuda=self.resident.memory_contract(block_width),
                    external_full_q_arrays='caller-owned; full graph retained',
                    original_physical_residual='separate fresh original H/Q gate required')
