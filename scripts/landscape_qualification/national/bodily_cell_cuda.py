"""Resident compact CUDA actions for the exact 64-cell observation Hessian.

The graph field and spatial penalty remain in the full global node namespace.
Only the direct-observation support is compacted. Values are one float64
(64,nnz) CUDA allocation; all cell CSR matrices share it without duplicating
their values. Inputs and outputs use compact observed-node order. Host inputs
are copied once per action and host outputs once after all 64 cells.
"""
from __future__ import annotations

import hashlib

import numpy as np


CELLS=64


class ResidentCompactCUDAOperator:
    """Exact compact QQ/JQ/J.T H actions with explicit device UUID binding."""

    def __init__(self,B,indptr,indices,values,global_nodes,global_n,*,
                 source_binding: dict,device: str,expected_device_uuid: str,
                 max_h_block: int=128,min_free_bytes: int=8<<30):
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable')
        dev=torch.device(device)
        if dev.type!='cuda' or dev.index is None:
            raise ValueError('explicit CUDA device index required')
        props=torch.cuda.get_device_properties(dev)
        if not expected_device_uuid or str(props.uuid).lower()!=expected_device_uuid.lower():
            raise RuntimeError('CUDA device UUID differs from registered device')
        b=np.asarray(B)
        ptr=np.asarray(indptr);col=np.asarray(indices);val=np.asarray(values)
        nodes=np.asarray(global_nodes)
        n=len(nodes);global_n=int(global_n)
        if (b.ndim!=3 or b.shape[0]!=CELLS or b.shape[2]!=CELLS or
                b.dtype!=np.float64 or not np.isfinite(b).all() or
                n<1 or global_n<n or nodes.ndim!=1 or
                nodes.dtype.kind not in 'iu' or ptr.dtype.kind not in 'iu' or col.dtype.kind not in 'iu' or
                np.any(nodes<0) or np.any(nodes>=global_n) or np.any(np.diff(nodes)<=0) or
                ptr.shape!=(n+1,) or ptr[0]!=0 or ptr[-1]!=len(col) or
                np.any(np.diff(ptr)<0) or np.any(col<0) or np.any(col>=n) or
                val.shape!=(len(col),CELLS) or val.dtype!=np.float64):
            raise ValueError('invalid compact CSR, values, B or support nodes')
        if not source_binding or max_h_block<1 or max_h_block>b.shape[1] or min_free_bytes<0:
            raise ValueError('invalid binding, H block bound or headroom')
        rows=np.repeat(np.arange(n,dtype=np.int64),np.diff(ptr))
        keys=rows*n+col
        if len(keys)>1 and np.any(keys[1:]<=keys[:-1]):
            raise ValueError('CSR columns must be sorted and unique')
        del rows,keys
        self.B_sha256=hashlib.sha256(np.ascontiguousarray(b).tobytes()).hexdigest()
        self.support_sha256=hashlib.sha256(np.ascontiguousarray(nodes,dtype=np.int64).tobytes()).hexdigest()
        if source_binding.get('B_sha256',self.B_sha256)!=self.B_sha256:
            raise ValueError('frozen B digest differs')
        if source_binding.get('global_nodes_sha256',self.support_sha256)!=self.support_sha256:
            raise ValueError('compact support digest differs')
        self.source_binding=dict(source_binding)
        self.n=n;self.global_n=global_n;self.H=b.shape[1]
        self.max_h_block=int(max_h_block);self.device=dev;self.device_uuid=str(props.uuid)
        self.torch=torch;self.nnz=len(col)
        self.resident_bytes=8*CELLS*self.nnz+8*(n+1+self.nnz)
        q=8*n*CELLS;h=8*n*self.max_h_block
        self.peak_logical_bytes=self.resident_bytes+max(3*q,2*q+h,q+2*h)
        free,_=torch.cuda.mem_get_info(dev)
        if free < self.peak_logical_bytes+min_free_bytes:
            raise MemoryError('CUDA free memory below largest action forecast plus registered headroom')
        self.crow=torch.as_tensor(np.ascontiguousarray(ptr,dtype=np.int64),device=dev)
        self.col=torch.as_tensor(np.ascontiguousarray(col,dtype=np.int64),device=dev)
        self.values=torch.empty((CELLS,self.nnz),dtype=torch.float64,device=dev)
        # Each host column is packed into <=8*nnz transient CPU bytes. No
        # second resident CUDA copy of the 6.07 GB national values is formed.
        for c in range(CELLS):
            column=np.ascontiguousarray(val[:,c])
            if not np.isfinite(column).all():
                raise FloatingPointError('nonfinite resident cell values')
            self.values[c].copy_(torch.as_tensor(column,device=dev))
        self.B=torch.as_tensor(np.ascontiguousarray(b),device=dev)
        self.Gc=torch.einsum('chq,chr->cqr',self.B,self.B)
        self.mats=[]
        for c in range(CELLS):
            mat=torch.sparse_csr_tensor(self.crow,self.col,self.values[c],size=(n,n),device=dev)
            if mat.values().data_ptr()!=self.values[c].data_ptr():
                raise RuntimeError('CSR construction duplicated resident values')
            self.mats.append(mat)

    def _array(self,a,width,label):
        torch=self.torch
        if isinstance(a,torch.Tensor):
            if a.device!=self.device or a.dtype!=torch.float64 or a.shape!=(self.n,width):
                raise ValueError(f'{label} must be compact CUDA float64 ({self.n},{width})')
            return a,False
        arr=np.asarray(a)
        if arr.dtype!=np.float64 or arr.shape!=(self.n,width):
            raise ValueError(f'{label} must be compact host float64 ({self.n},{width})')
        return torch.as_tensor(np.ascontiguousarray(arr),device=self.device),True

    def _out(self,out,width):
        gpu,host=self._array(out,width,'output')
        if host and not np.asarray(out).flags.writeable:
            raise ValueError('host output must be writable')
        return gpu,host

    def _action(self,mode,source,out,B_block=None):
        torch=self.torch
        if mode=='qq':
            width_in=width_out=CELLS
        else:
            bb=np.asarray(B_block) if not isinstance(B_block,torch.Tensor) else B_block
            if bb.shape[0]!=CELLS or bb.shape[2]!=CELLS or not 1<=bb.shape[1]<=self.max_h_block:
                raise ValueError('B block outside registered width')
            width_in=CELLS if mode=='qh' else bb.shape[1]
            width_out=bb.shape[1] if mode=='qh' else CELLS
        src,src_host=self._array(source,width_in,'source')
        dst,dst_host=self._out(out,width_out)
        if src.data_ptr()==dst.data_ptr() or (src_host and dst_host and np.shares_memory(source,out)):
            raise ValueError('source and output may not alias')
        if mode!='qq':
            if isinstance(B_block,torch.Tensor):
                if B_block.device!=self.device or B_block.dtype!=torch.float64:
                    raise ValueError('B block must be CUDA float64 on bound device')
                bdev=B_block
            else:
                if bb.dtype!=np.float64 or not np.isfinite(bb).all():
                    raise ValueError('B block must be finite float64')
                bdev=torch.as_tensor(np.ascontiguousarray(bb),device=self.device)
        for c,mat in enumerate(self.mats):
            block=torch.sparse.mm(mat,src)
            transform=(self.Gc[c] if mode=='qq' else
                       (bdev[c].T if mode=='hq' else bdev[c]))
            torch.addmm(dst,block,transform.T,beta=1.,alpha=1.,out=dst)
            del block
        if dst_host:
            np.copyto(out,dst.cpu().numpy())
        return out

    def action_q(self,q_compact,out_compact):
        """Accumulate sum_c R_c Q (B_c.T B_c)."""
        return self._action('qq',q_compact,out_compact)

    def action_q_to_h_block(self,q_compact,B_block,out_compact):
        """Accumulate sum_c R_c Q B_c.T for a bounded H block."""
        return self._action('qh',q_compact,out_compact,B_block)

    def action_h_block_to_q(self,h_compact,B_block,out_compact):
        """Accumulate sum_c R_c H B_c for a bounded H block."""
        return self._action('hq',h_compact,out_compact,B_block)

    def memory_contract(self,h_block_width=128):
        if not 1<=h_block_width<=self.max_h_block:
            raise ValueError('H block outside registered width')
        q=8*self.n*CELLS;h=8*self.n*h_block_width
        return dict(resident_csr_bytes=self.resident_bytes,
                    resident_B_and_Gram_bytes=int(self.B.numel()*8+self.Gc.numel()*8),
                    qq_peak_logical_bytes=self.resident_bytes+3*q,
                    qh_peak_logical_bytes=self.resident_bytes+2*q+h,
                    hq_peak_logical_bytes=self.resident_bytes+q+2*h,
                    transient_host_column_pack_bytes=8*self.nnz,
                    transient_cuda_column_staging_bytes=8*self.nnz,
                    caveat='CUDA allocator/workspace and caller-owned host arrays excluded; stage only one action at a time')
