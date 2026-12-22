"""Bounded float64 GPU window products; independent of solver RowLayout kernels."""
import hashlib
from pathlib import Path
import torch
SHA=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

def install(GL,H,block_bytes=64<<20):
    G=GL.G; reference=GL.LocalHead.rows
    class WindowRows(G.SparseRows):
        def __init__(self,head,coords):
            self.head=head;self.c=coords.to(head.device,torch.float64)
            row,win,v,known,_,_=head.pairs(self.c)
            self.known=known;self.center=head.center_raw;self.shape=(len(self.c),head.m)
            order=torch.argsort(win,stable=True);self.row=row[order];self.win=win[order];self.v=v[order]
            ids,counts=torch.unique_consecutive(self.win,return_counts=True)
            off=0;self.groups=[]
            for wid,n in zip(ids.tolist(),counts.tolist()):
                lo,hi=int(head.off[wid]),int(head.off[wid+1]);self.groups.append((off,off+n,lo,hi));off+=n
        def blocks(self):
            for a,b,lo,hi in self.groups:
                step=max(1,block_bytes//(8*max(1,hi-lo)*4))
                for x in range(a,b,step):
                    rr=self.row[x:min(b,x+step)];vv=self.v[x:min(b,x+step)]
                    # Eager, independent expression: avoid reusing fused CSR values.
                    d=torch.sqrt(((self.c[rr,None,:]-self.head.Z[None,lo:hi,:])**2).sum(2))
                    yield rr,lo,hi,vv[:,None]*G.matern32(d,self.head.length)
        def mm(self,X):
            out=torch.zeros(self.shape[0],X.shape[1],device=X.device,dtype=X.dtype)
            for rr,lo,hi,K in self.blocks():out.index_add_(0,rr,K@X[lo:hi])
            return out-self.known.to(X.dtype)[:,None]*(self.center@X)[None,:]
        def tmm(self,Y):
            out=torch.zeros(self.shape[1],Y.shape[1],device=Y.device,dtype=Y.dtype)
            for rr,lo,hi,K in self.blocks():out[lo:hi].addmm_(K.T,Y[rr])
            return out-self.center[:,None]*(self.known.to(Y.dtype)@Y)[None,:]
        def dense(self):
            if self.shape[0]*self.shape[1]*8>block_bytes:raise MemoryError('Dense diagnostic exceeds window budget')
            out=torch.zeros(self.shape,device=self.c.device,dtype=self.c.dtype)
            for rr,lo,hi,K in self.blocks():out[rr,lo:hi]+=K
            return out-self.known.double()[:,None]*self.center[None,:]
    def rows(self,coords,centred=True):
        if not centred:return reference(self,coords,centred=False)
        if not self.centred:raise ValueError('Local head is not centred')
        return WindowRows(self,coords)
    oldbytes=H._rows_bytes
    H._rows_bytes=lambda r:sum(x.numel()*x.element_size() for x in (r.c,r.row,r.win,r.v,r.known)) if isinstance(r,WindowRows) else oldbytes(r)
    # Function name differs between compatible scientific packages.
    for name in ('_rows_dense',):
        if hasattr(H,name):
            original=getattr(H,name)
            setattr(H,name,lambda r,_original=original:r.dense() if isinstance(r,WindowRows) else _original(r))
    GL.LocalHead.rows=rows
    return WindowRows,reference
