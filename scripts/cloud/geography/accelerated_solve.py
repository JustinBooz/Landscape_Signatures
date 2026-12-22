"""Reviewed execution candidates: mixed CSR, bounded kernel reuse, wider GPU Schwarz.

Independent float64 acceptance remains owned by geo_large. No population or
objective changes. This module must be SHA-pinned by its deployment wrapper.
"""
import time
import hashlib
from pathlib import Path
import numpy as np
import torch
SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
GIB = 1 << 30


def stronger_plan(LG, head, result):
    """Try wider overlap with float32 stored factors under original GPU admission.

Assembly remains float64. This is approximate preconditioning only; the true
operator, master iterates, residual target and acceptance stay float64.
    """
    p = dict(result, bytes=dict(result['bytes']))
    if p['route'] != 'schwarz' or head.device.type != 'cuda':
        return p
    b = p['bytes']; space = p['device_free']
    base = (b['C'] if p['c_mode']=='stored' else 0)+b['factors']+b['blocks']+b['iterates']+b['rows']+.15*space
    room = .85*space-base
    old = p['schwarz_margin']
    # More overlap is a candidate, never an asserted runtime improvement.
    for margin in (.25, .21875):
        if margin <= old: continue
        subs,_ = LG.subdomains(head,margin,p['schwarz_b'])
        sizes=np.array([len(f) for f in subs])
        size=int(4*(LG._bucket(sizes)**2).sum())
        if size <= room:
            p.update(schwarz_margin=margin,schwarz_dtype='float32',schwarz_store=str(head.device),
                     schwarz_subdomains=len(sizes),schwarz_size_max=int(sizes.max()),
                     stronger_preconditioner=dict(code=SHA,previous_margin=old,device_room=room,factor_bytes=size))
            p['bytes']['schwarz_factors']=size
            break
    return p


def install(LG, cache_bytes=2*GIB):
    BaseDense=LG.Operator
    BaseCSR=LG.CompactCSROperator
    class CachedDense(BaseDense):
        """Bounded immutable block values reused across PCG passes and ridges."""
        def __init__(self,*a,**kw):
            super().__init__(*a,**kw)
            # Cache belongs to this immutable layout, shared across ridge operators.
            if not hasattr(self.lay,'_accelerated_kernels'):
                self.lay._accelerated_kernels={};self.lay._accelerated_bytes=0
                original=self.lay.kernels
                def kernels(block):
                    key=tuple((w[2],w[3]) for w in block.wins)+(block.rows.start,block.rows.stop,block.n)
                    if key in self.lay._accelerated_kernels:return self.lay._accelerated_kernels[key]
                    values=original(block)
                    size=sum(x.numel()*x.element_size() for x in values)
                    free=torch.cuda.mem_get_info(self.head.device)[0] if self.head.device.type=='cuda' else cache_bytes*5
                    if size<=min(cache_bytes-self.lay._accelerated_bytes,int(free*.10)):
                        self.lay._accelerated_kernels[key]=values;self.lay._accelerated_bytes+=size
                    return values
                self.lay.kernels=kernels

    class MixedCSR(BaseCSR):
        # LSolver's existing mixed eligibility accepts 'dense'; implementation is
        # explicitly identified in execution provenance and cache_record.
        mode='dense'
        def apply32(self,L,rp,lam,check=None):
            t=time.time();hd=self.head;beta=hd.to_beta(L);cb=hd.center_raw@beta
            bf=beta.float();cf=cb.float();acc=torch.zeros_like(beta);colsum=torch.zeros(L.shape[1],dtype=L.dtype,device=L.device)
            for sl,(csr,cols,known),g,cells in self._blocks(check):
                s=csr.float();f=torch.sparse.mm(s,bf[cols])-known.float()[:,None]*cf[None,:]
                y=g[:,None]*rp._Ng(cells,f.double())
                acc.index_add_(0,cols,torch.sparse.mm(s.t(),y.float()).double())
                colsum+=known.double()@y
            acc-=hd.center_raw[:,None]*colsum[None,:]
            self.passes32=getattr(self,'passes32',0)+1
            self.seconds32=getattr(self,'seconds32',0.)+time.time()-t
            return float(lam)*L+hd.from_rows(acc)
        def cache_record(self):
            return dict(super().cache_record(),mixed_csr_code=SHA,arithmetic='float64 exact / float32 correction')
    class AutoOperator:
        mode='dense'
        def __init__(self,layout,head,Q):
            self.head=head
            self.dense=CachedDense(layout,head,Q)
            self.sparse=MixedCSR(layout,head,Q,layout.block_elems)
            self.chosen=None
            self.decision=None
        def __getattr__(self,name):
            return getattr(self.chosen or self.dense,name)
        def apply(self,L,rp,lam,stats=False,check=None,keep_f=False):
            if self.chosen is not None:
                return self.chosen.apply(L,rp,lam,stats,check,keep_f)
            def run(op):
                if L.is_cuda:torch.cuda.synchronize(L.device)
                t=time.time();value=op.apply(L,rp,lam,stats,check,keep_f)
                if L.is_cuda:torch.cuda.synchronize(L.device)
                return value,time.time()-t
            ref,td=run(self.dense)
            try:
                candidate,ts=run(self.sparse)
                torch.testing.assert_close(candidate[0],ref[0],rtol=1e-10,atol=1e-12)
                if stats:
                    for key in ('GG','GGc','F'):
                        if ref[1][key] is not None:
                            torch.testing.assert_close(candidate[1][key],ref[1][key],rtol=1e-10,atol=1e-12)
                self.chosen=self.sparse if ts<td*.9 else self.dense
                self.decision=dict(code=SHA,dense_seconds=td,csr_seconds=ts,
                    selected='csr' if self.chosen is self.sparse else 'dense',reference_check=True)
            except (RuntimeError,AssertionError) as error:
                self.chosen=self.dense
                self.decision=dict(code=SHA,selected='dense',reason=str(error)[:300])
                error.__traceback__=None
            if self.chosen is self.dense:
                self.sparse.cache.clear();self.sparse.lay._compact_rows_bytes=0
                self.sparse=None
            LG._log('Operator selection '+str(self.decision))
            return ref
        def apply32(self,*a,**kw):
            assert self.chosen is not None,'Exact operator must run before a correction'
            return self.chosen.apply32(*a,**kw)
        def cache_record(self):
            return dict(selection=self.decision,dense_cached_bytes=self.dense.lay._accelerated_bytes)
    LG.Operator=AutoOperator
    LG.CompactCSROperator=MixedCSR
    return CachedDense,MixedCSR
