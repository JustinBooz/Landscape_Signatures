"""Exact cell-separated capture observation on one shared sparse node pattern.

For c=0..63, R_c[a,b] is the sum of (g_i/G)*cells[i,c] times the
capture-normalized P1 second moment of candidate i at endpoint pair (a,b).
The data actions are sum_c R_c Q (B_c.T B_c), sum_c R_c Q B_c.T,
and sum_c R_c H B_c. No coordinate or capture coupling is dropped.

The builder requires a pre-existing, sorted shared CSR pattern. Its values
array is float64 (nnz,64), with a single deterministic capture pass in source
order. The actions keep source/output on host and bound each transient by a
row block and its nnz count. CUDA is optional and uses only bounded row blocks.
"""
from __future__ import annotations

import hashlib

import numpy as np
import scipy.sparse as sp

from scripts.landscape_qualification.national.bodily_q_action import (AttachmentChunk,
    QObservationOperator)


CELLS=64


def pattern_from_endpoint_pairs(n_nodes: int, u: np.ndarray, v: np.ndarray):
    """Fixture/small-graph pattern helper; national callers supply bounded CSR.

    This helper sorts and deduplicates four endpoint pairs per candidate. It
    must not be used to hold the full national capture stream in memory.
    """
    u=np.asarray(u,np.int64);v=np.asarray(v,np.int64)
    if n_nodes<1 or u.shape!=v.shape or u.ndim!=1 or n_nodes*n_nodes>=2**63:
        raise ValueError('invalid endpoint/pattern dimensions')
    if np.any(u<0) or np.any(v<0) or np.any(u>=n_nodes) or np.any(v>=n_nodes):
        raise ValueError('endpoint outside graph')
    keys=np.unique(np.concatenate((u*n_nodes+u,u*n_nodes+v,
                                    v*n_nodes+u,v*n_nodes+v)))
    rows=keys//n_nodes;cols=keys%n_nodes
    indptr=np.bincount(rows,minlength=n_nodes).cumsum(dtype=np.int64)
    indptr=np.r_[np.int64(0),indptr]
    return indptr,cols.astype(np.int64,copy=False)


class CellMomentBuilder:
    """Accumulate original capture moments into caller-owned (nnz,64) values."""

    def __init__(self, indptr, indices, values, n_nodes, known_mass,
                 *, source_binding: dict, global_nodes=None,
                 allow_unresolved_network_block=False, candidate_tile=8192):
        self.global_n=int(n_nodes)
        self.global_nodes=(np.arange(self.global_n,dtype=np.int64) if global_nodes is None
                           else np.asarray(global_nodes,dtype=np.int64))
        self.n=len(self.global_nodes)
        self.indptr=np.asarray(indptr)
        self.indices=np.asarray(indices)
        self.values=np.asarray(values)
        if (self.n<1 or self.global_n<self.n or self.n*self.n>=2**63 or
                not np.isfinite(known_mass) or known_mass<=0 or
                np.any(self.global_nodes<0) or np.any(self.global_nodes>=self.global_n) or
                np.any(np.diff(self.global_nodes)<=0)):
            raise ValueError('invalid graph or known mass')
        if (self.indptr.shape!=(self.n+1,) or self.indptr[0]!=0 or
                self.indptr[-1]!=len(self.indices) or np.any(np.diff(self.indptr)<0) or
                self.values.shape!=(len(self.indices),CELLS) or
                self.values.dtype!=np.float64 or not self.values.flags.writeable):
            raise ValueError('invalid caller-owned common CSR pattern/values')
        if not source_binding or not isinstance(source_binding,dict):
            raise ValueError('source binding required')
        if candidate_tile<1:
            raise ValueError('candidate tile must be positive')
        if np.any(self.indices<0) or np.any(self.indices>=self.n):
            raise ValueError('invalid CSR column')
        rows=np.repeat(np.arange(self.n,dtype=np.int64),np.diff(self.indptr))
        self.keys=rows*self.n+self.indices
        if len(self.keys)>1 and np.any(self.keys[1:]<=self.keys[:-1]):
            raise ValueError('CSR entries must be unique and row sorted')
        self.known_mass=float(known_mass)
        self.source_binding=dict(source_binding)
        self.candidate_tile=int(candidate_tile)
        self.validator=QObservationOperator(np.zeros((CELLS,1,CELLS)),self.global_n,
            self.known_mass,allow_unresolved_network_block=allow_unresolved_network_block)
        self.processed_mass=0.0
        self.unresolved_positive_rows=0
        self.unresolved_g_mass=0.0

    def add_chunk(self, chunk: AttachmentChunk):
        missing_n,missing_g=self.validator._validate_chunk(chunk)
        self.unresolved_positive_rows+=missing_n
        self.unresolved_g_mass+=missing_g
        self.processed_mass+=float(np.sum(chunk.g,dtype=np.float64))
        ptr=chunk.candidate_ptr
        for lo in range(0,len(chunk.u),self.candidate_tile):
            hi=min(len(chunk.u),lo+self.candidate_tile)
            capture=np.searchsorted(ptr[1:],np.arange(lo,hi,dtype=np.int64),side='right')
            m=hi-lo
            base=np.empty(4*m,np.float64)
            base[0::4]=chunk.second[lo:hi,0]
            base[1::4]=chunk.second[lo:hi,1]
            base[2::4]=chunk.second[lo:hi,1]
            base[3::4]=chunk.second[lo:hi,2]
            if np.any(base<0):
                raise ValueError('negative nonzero attachment second moment')
            capture4=np.repeat(capture,4)
            base*=chunk.g[capture4]/self.known_mass
            active=base!=0
            if not np.any(active):
                continue
            rows=np.empty(4*m,np.int64);cols=np.empty(4*m,np.int64)
            rows[0::4]=chunk.u[lo:hi];cols[0::4]=chunk.u[lo:hi]
            rows[1::4]=chunk.u[lo:hi];cols[1::4]=chunk.v[lo:hi]
            rows[2::4]=chunk.v[lo:hi];cols[2::4]=chunk.u[lo:hi]
            rows[3::4]=chunk.v[lo:hi];cols[3::4]=chunk.v[lo:hi]
            row_local=np.searchsorted(self.global_nodes,rows[active])
            col_local=np.searchsorted(self.global_nodes,cols[active])
            if (np.any(row_local==self.n) or np.any(col_local==self.n) or
                    np.any(self.global_nodes[row_local]!=rows[active]) or
                    np.any(self.global_nodes[col_local]!=cols[active])):
                raise ValueError('nonzero candidate endpoint outside compact observation support')
            keys=row_local*self.n+col_local
            pos=np.searchsorted(self.keys,keys)
            if np.any(pos==len(self.keys)) or np.any(self.keys[pos]!=keys):
                raise ValueError('shared CSR pattern omits a nonzero candidate endpoint pair')
            weighted=base[active,None]*chunk.cells[capture4[active]]
            order=np.argsort(pos,kind='stable')
            pos_sorted=pos[order]
            starts=np.r_[0,1+np.flatnonzero(pos_sorted[1:]!=pos_sorted[:-1])]
            sums=np.add.reduceat(weighted[order],starts,axis=0)
            self.values[pos_sorted[starts]]+=sums

    def finish(self):
        if not np.isclose(self.processed_mass,self.known_mass,rtol=1e-11,atol=0):
            raise ValueError('builder did not consume the registered whole-fit mass')
        if not np.isfinite(self.values).all() or np.any(self.values < -1e-13):
            raise FloatingPointError('nonfinite or negative cell moment')
        return dict(processed_mass=self.processed_mass,
                    unresolved_positive_rows=self.unresolved_positive_rows,
                    unresolved_g_mass=self.unresolved_g_mass,
                    full_model_treatment_complete=self.unresolved_positive_rows==0,
                    source_binding=self.source_binding)


class CellObservationOperator:
    """Cell-separated action with caller-owned output and bounded row scratch.

    `values` is shared CSR pattern by cell; it is not copied. Each row block
    forms at most max_block_nnz float64 values and a temporary block×source
    width sparse product. CUDA additionally holds unique input rows for the
    block, a remapped int64 column index, and two block outputs on device.
    """

    def __init__(self,B,indptr,indices,values,n_nodes,*,source_binding: dict,
                 global_nodes=None,row_block=4096,max_block_nnz=250_000,
                 backend='cpu',device='cuda:0'):
        b=np.asarray(B,np.float64)
        if b.ndim!=3 or b.shape[0]!=CELLS or b.shape[2]!=CELLS or b.shape[1]<1 or not np.isfinite(b).all():
            raise ValueError('B must be finite (64,H,64)')
        self.n=int(n_nodes);self.H=b.shape[1]
        self.global_nodes=(np.arange(self.n,dtype=np.int64) if global_nodes is None
                           else np.asarray(global_nodes,dtype=np.int64))
        self.support_n=len(self.global_nodes)
        self.indptr=np.asarray(indptr);self.indices=np.asarray(indices);self.values=np.asarray(values)
        if (self.n<1 or self.support_n<1 or self.support_n>self.n or
                np.any(self.global_nodes<0) or np.any(self.global_nodes>=self.n) or
                np.any(np.diff(self.global_nodes)<=0) or
                self.indptr.shape!=(self.support_n+1,) or self.indptr[0]!=0 or
                self.indptr[-1]!=len(self.indices) or np.any(np.diff(self.indptr)<0) or
                self.values.shape!=(len(self.indices),CELLS) or
                self.values.dtype!=np.float64 or not source_binding):
            raise ValueError('invalid bound shared CSR arrays')
        if np.any(self.indices<0) or np.any(self.indices>=self.support_n):
            raise ValueError('CSR column outside observation support')
        if self.support_n*self.support_n>=2**63:
            raise ValueError('CSR key range exceeds int64')
        rows=np.repeat(np.arange(self.support_n,dtype=np.int64),np.diff(self.indptr))
        keys=rows*self.support_n+self.indices
        if len(keys)>1 and np.any(keys[1:]<=keys[:-1]):
            raise ValueError('CSR columns must be unique and sorted')
        del rows,keys
        if row_block<1 or max_block_nnz<1 or backend not in ('cpu','cuda'):
            raise ValueError('invalid block or backend')
        self.B=np.ascontiguousarray(b)
        self.Gc=np.einsum('chq,chr->cqr',self.B,self.B,optimize=True)
        self.source_binding=dict(source_binding)
        self.B_sha256=hashlib.sha256(self.B.tobytes()).hexdigest()
        self.row_block=int(row_block);self.max_block_nnz=int(max_block_nnz)
        self.backend=backend;self.device=device
        self.torch=None
        if backend=='cuda':
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA unavailable')
            self.torch=torch

    def _blocks(self):
        lo=0
        while lo<self.support_n:
            hi=min(self.support_n,lo+self.row_block)
            while hi>lo+1 and self.indptr[hi]-self.indptr[lo]>self.max_block_nnz:
                hi=lo+(hi-lo)//2
            nnz=int(self.indptr[hi]-self.indptr[lo])
            if nnz>self.max_block_nnz:
                raise MemoryError('single CSR row exceeds max_block_nnz')
            yield lo,hi,int(self.indptr[lo]),int(self.indptr[hi])
            lo=hi

    def _action(self,mode,source,out,B_block=None):
        width_in=CELLS if mode!='hq' else B_block.shape[1]
        width_out=CELLS if mode!='qh' else B_block.shape[1]
        source=np.asarray(source);out=np.asarray(out)
        if (source.shape!=(self.n,width_in) or out.shape!=(self.n,width_out) or
                source.dtype!=np.float64 or out.dtype!=np.float64 or not out.flags.writeable or
                np.shares_memory(source,out)):
            raise ValueError('caller-owned disjoint float64 source/output required')
        if B_block is not None and (B_block.shape[0]!=CELLS or B_block.shape[2]!=CELLS or
                                    not np.isfinite(B_block).all()):
            raise ValueError('invalid frozen B block')
        if mode in ('qh','hq') and B_block is None:
            raise ValueError('B block required')
        if self.backend=='cpu':
            self._cpu(mode,source,out,B_block)
        else:
            self._cuda(mode,source,out,B_block)
        return out

    def _cpu(self,mode,source,out,B_block):
        for lo,hi,a,b in self._blocks():
            if b==a:continue
            ptr=np.asarray(self.indptr[lo:hi+1]-a,dtype=np.int64)
            cols,inv=np.unique(self.indices[a:b],return_inverse=True)
            src=np.ascontiguousarray(source[self.global_nodes[cols]])
            for c in range(CELLS):
                mat=sp.csr_matrix((self.values[a:b,c],inv,ptr),shape=(hi-lo,len(cols)))
                block=mat@src  # transient only (row_block, width_in)
                transform=self.Gc[c] if mode=='qq' else (B_block[c].T if mode=='hq' else B_block[c])
                out[self.global_nodes[lo:hi]]+=block@transform.T

    def _cuda(self,mode,source,out,B_block):
        torch=self.torch;device=self.device
        for lo,hi,a,b in self._blocks():
            if b==a:continue
            ptr=np.asarray(self.indptr[lo:hi+1]-a,dtype=np.int64)
            cols,inv=np.unique(self.indices[a:b],return_inverse=True)
            src=torch.as_tensor(np.ascontiguousarray(source[self.global_nodes[cols]]),dtype=torch.float64,device=device)
            crow=torch.as_tensor(ptr,dtype=torch.int64,device=device)
            col=torch.as_tensor(inv,dtype=torch.int64,device=device)
            for c in range(CELLS):
                val=torch.as_tensor(np.ascontiguousarray(self.values[a:b,c]),dtype=torch.float64,device=device)
                mat=torch.sparse_csr_tensor(crow,col,val,size=(hi-lo,len(cols)),device=device)
                block=torch.sparse.mm(mat,src)
                transform=self.Gc[c] if mode=='qq' else (B_block[c].T if mode=='hq' else B_block[c])
                t=torch.as_tensor(transform,dtype=torch.float64,device=device)
                out[self.global_nodes[lo:hi]]+=((block@t.T).cpu().numpy())

    def action_q(self,q_nodes,out):
        """O_Q Q = sum_c R_c Q (B_c.T B_c). Output accumulates."""
        return self._action('qq',q_nodes,out)

    def action_q_to_h_block(self,q_nodes,B_block,out):
        """JQ = sum_c R_c Q B_c.T. Output accumulates."""
        return self._action('qh',q_nodes,out,np.asarray(B_block,np.float64))

    def action_h_block_to_q(self,h_nodes,B_block,out):
        """J.T H = sum_c R_c H B_c. Output accumulates."""
        return self._action('hq',h_nodes,out,np.asarray(B_block,np.float64))

    def memory_contract(self,source_width,output_width):
        rows=self.row_block;nnz=self.max_block_nnz
        return dict(values_bytes=8*len(self.indices)*CELLS,
                    global_nodes_bytes=8*self.support_n,
                    caller_source_bytes=8*self.n*source_width,
                    caller_output_bytes=8*self.n*output_width,
                    host_block_value_copy_bytes=8*nnz,
                    host_unique_source_bytes=8*nnz*source_width,
                    host_unique_indices_bytes=16*nnz,
                    host_sparse_product_bytes=8*rows*source_width,
                    host_dense_product_bytes=8*rows*output_width,
                    cuda_extra_upper_bytes=8*nnz+8*nnz+8*nnz+8*nnz*source_width+
                        8*rows*(source_width+output_width),
                    caveat='CUDA bound includes worst-case unique input rows; framework overhead excluded')
