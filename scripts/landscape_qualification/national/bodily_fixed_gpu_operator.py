"""Fixed float64 Chebyshev mass action on a verified GPU; no adaptive inner solve."""
from __future__ import annotations
import math,time
import numpy as np
import torch
from bodily_gpu_resource_probe import _gpu_csr,_stiff


class FixedGPUAlpha2:
    def __init__(self,M,S,kappa,device,degree=30,mass_guard=1e-12):
        d=np.asarray(M.sum(axis=1)).ravel()
        if np.any(d<=0) or degree<0 or M.shape!=S.shape:raise ValueError('positive-mass matching P1 matrices required')
        self.M,self.S,self.kappa,self.n=M,S,float(kappa),M.shape[0]
        self.device=device;torch.cuda.set_device(device)
        self.gm=_gpu_csr(M,device);self.gs=_gpu_csr(S,device)
        self.w=torch.as_tensor(1/np.sqrt(d),dtype=torch.float64,device=device)[:,None]
        self.degree,self.mass_guard=degree,mass_guard
        self.center,self.width=2/3,1/3;root=math.sqrt(self.center**2-self.width**2)
        self.c0=1/root;self.q=self.width/(self.center+root)
        self.calls=0;self.seconds=0.;self.last_mass_solve=None

    def _t(self,x):
        return (self.center*x-self.w*torch.sparse.mm(self.gm,self.w*x))/self.width

    def action_tensor(self,x):
        if x.ndim!=2 or x.shape[0]!=self.n or x.dtype!=torch.float64 or x.device!=self.device:
            raise ValueError('expected device-bound float64 N by block tensor')
        sx=_stiff(self.gs,x);t0=self.w*sx;acc=t0.clone()
        if self.degree:
            t1=self._t(t0);acc.add_(2*self.q*t1)
            for j in range(2,self.degree+1):
                t2=2*self._t(t1)-t0;acc.add_(2*self.q**j*t2);t0,t1=t1,t2
        z=self.w*(self.c0*acc)
        residual=torch.linalg.vector_norm(torch.sparse.mm(self.gm,z)-sx,dim=0)/torch.linalg.vector_norm(sx,dim=0).clamp_min(1e-300)
        values=residual.cpu().tolist();self.last_mass_solve=dict(method='fixed_gpu_chebyshev',degree=self.degree,relative_residual=values)
        if not all(math.isfinite(v) and v<=self.mass_guard for v in values):raise RuntimeError(f'mass guard failed: {values}')
        return self.kappa**4*torch.sparse.mm(self.gm,x)+2*self.kappa**2*sx+_stiff(self.gs,z)

    def __call__(self,x,*,rtol=None):
        t=time.monotonic();x=np.asarray(x,np.float64)
        if x.shape!=(self.n,):raise ValueError('wrong scalar shape')
        gx=torch.as_tensor(np.ascontiguousarray(x[:,None]),dtype=torch.float64,device=self.device)
        result=self.action_tensor(gx)[:,0].cpu().numpy().copy()
        self.calls+=1;self.seconds+=time.monotonic()-t
        return result
