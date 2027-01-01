"""Finite national normal-system benchmark; never launches full field training."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import resource
import time
import traceback
import numpy as np
import scipy.sparse as sp
import torch
from bodily_conditional_solver import HNormal, AuxiliaryAMG, AMGGuard, solve_scalar
from bodily_metric_operator import Alpha2Action
import bodily_gpu_resource_probe as gpu


class GPUMetric(Alpha2Action):
    def __init__(self,M,S,kappa,device):
        super().__init__(M,S,kappa)
        if kappa!=gpu.KAPPA: raise ValueError('GPU kernel probe kappa differs')
        self.device=device; self.gm=gpu._gpu_csr(M,device); self.gs=gpu._gpu_csr(S,device)
        self.gd=torch.as_tensor(self.mass_diag,dtype=torch.float64,device=device)
        self.calls=0; self.seconds=0.
    def __call__(self,x,*,rtol=1e-10,maxiter=40):
        if rtol!=gpu.RTOL or maxiter!=gpu.MAXITER:
            raise ValueError('requested mass solver settings differ from qualified GPU kernel')
        t=time.monotonic()
        gx=torch.as_tensor(np.ascontiguousarray(x[:,None]),dtype=torch.float64,device=self.device)
        y,it,res=gpu._action(self.gm,self.gs,self.gd,gx)
        self.last_mass_solve=dict(iterations=it,relative_residual=res,converged=max(res)<=rtol)
        if not self.last_mass_solve['converged']: raise RuntimeError('GPU fresh mass residual failed')
        result=y[:,0].cpu().numpy().copy()
        self.calls+=1; self.seconds+=time.monotonic()-t
        return result


def build_rhs(s,fit,stage,n,G):
    staged=json.loads((stage/'receipt.json').read_text())
    if staged['status']!='complete' or staged['columns'][:4]!=[0,512,1024,1536]:
        raise ValueError('RHS staging incomplete or columns changed')
    h=np.load(stage/'h68.npy',mmap_mode='r'); g=np.load(fit/'weight.npy')*np.load(fit/'delta.npy')
    rhs=np.zeros((n,4),np.float64)
    for ci in range(96):
        rows=np.load(s/'observation'/f'fit_rows_{ci:05d}.npy')
        with np.load(s/'attachment'/'moments_v1'/f'chunk_{ci:05d}.npz') as z:
            ptr=z['candidate_ptr']; first=z['first']; u=z['u']; v=z['v']
        values=np.zeros((len(rows),4)); valid=rows>=0
        values[valid]=h[rows[valid],:4].astype(np.float64)*(g[rows[valid]]/G)[:,None]
        repeated=np.repeat(values,np.diff(ptr),axis=0)
        np.add.at(rhs,u,repeated*first[:,0,None]); np.add.at(rhs,v,repeated*first[:,1,None])
    return rhs


def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,required=True)
    p.add_argument('--fit',type=Path,required=True);p.add_argument('--stage',type=Path,required=True)
    p.add_argument('--version',default='national_v1');p.add_argument('--max-coarse',type=int,default=20000)
    p.add_argument('--max-coarse-component',type=int,default=2048)
    a=p.parse_args(); s=a.root/'solver_readiness'; out=s/'solver'/a.version;out.mkdir(parents=True,exist_ok=True)
    if (out/'receipt.json').exists():raise RuntimeError('national receipt already exists')
    t=time.monotonic(); report=dict(status='running',scope='resolved network block with full original fit G; latent model pending',
                                  kappa_per_m=.001,columns=[0,512,1024,1536],seed=20270101,
                                  numerical_only=True,full_training_launched=False,solves=[])
    report['source_sha256']={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                            for name in ['bodily_national_solver_readiness.py','bodily_conditional_solver.py','bodily_gpu_resource_probe.py']}
    report['AMG_max_coarse']=a.max_coarse
    report['AMG_max_coarse_component']=a.max_coarse_component
    def save():
        report['elapsed_s']=time.monotonic()-t
        report['peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        (out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    try:
        obs=json.loads((s/'observation'/'receipt.json').read_text())
        M=sp.load_npz(a.root/'operator'/'M_p1.npz');S=sp.load_npz(a.root/'operator'/'S_p1.npz')
        R=sp.load_npz(s/'observation'/'R_network.npz')
        mass=np.asarray(M.sum(axis=1)).ravel(); rsum=np.asarray(R.sum(axis=1)).ravel()
        if np.any(mass<=0):raise ValueError('massless nodes need explicit active-subspace handling')
        density=float(np.median(rsum[rsum>0]/mass[rsum>0]));lam=density/(4*.001**4*10)
        report.update(lambda_value=lam,lambda_density=density,original_G=obs['original_G'],
                      unresolved_G=obs['unresolved_G'],unresolved_fit_rows=obs['unresolved_fit_rows'],
                      zero_mass_nodes=int((mass<=0).sum()),R_nnz=R.nnz)
        device,name,snapshot=gpu.select_device(1,'NVIDIA GeForce RTX 5090',gpu.UUID_5090)
        report['gpu_before']=snapshot
        metric=GPUMetric(M,S,.001,device);normal=HNormal(R,metric,lam)
        print(json.dumps(dict(phase='AMG_setup',lambda_value=lam)),flush=True); save()
        pre=AuxiliaryAMG(normal,AMGGuard(max_coarse=a.max_coarse,max_coarse_component=a.max_coarse_component))
        report['preconditioner']=pre.receipt();save()
        print(json.dumps(dict(phase='AMG_complete',**pre.receipt())),flush=True)
        # One actual fit column first: constant/smooth RHS is harder than only
        # white planted fields and avoids a misleading high-frequency-only pass.
        rhs=build_rhs(s,a.fit,a.stage,metric.n,obs['original_G'])
        for j,col in enumerate(report['columns']):
            def callback(item):
                print(json.dumps(dict(column=col,**item)),flush=True)
            x,rec=solve_scalar(normal,rhs[:,j],pre,rtol=1e-8,maxiter=300,checkpoint_every=25,callback=callback)
            rec['column']=col; rec['x_norm']=float(np.linalg.norm(x));report['solves'].append(rec)
            if j==0 and rec['converged']:
                independent=Alpha2Action(M,S,.001)
                err=float(np.linalg.norm(rhs[:,j]-(R@x+lam*independent(x)))/np.linalg.norm(rhs[:,j]))
                rec['independent_CPU_fresh_relative_residual']=err
                rec['converged']=bool(rec['converged'] and err<=1e-8)
            np.save(out/f'H_{col:04d}.npy',x)
            report['gpu_peak_reserved_bytes']=torch.cuda.max_memory_reserved(device)
            report['metric_calls']=metric.calls;report['metric_seconds']=metric.seconds;save()
            if not rec['converged']:
                report['status']='nonconvergence_requires_solver_revision';save();return
        rng=np.random.default_rng(report['seed']);planted=rng.normal(size=metric.n)
        planted+=np.sin(np.arange(metric.n)*1e-5)+1.
        b=normal(planted)
        x,rec=solve_scalar(normal,b,pre,rtol=1e-8,maxiter=300,checkpoint_every=25,
                           callback=lambda it:print(json.dumps(dict(planted=True,**it)),flush=True))
        rec['relative_solution_error']=float(np.linalg.norm(x-planted)/np.linalg.norm(planted))
        report['planted']=rec
        report['status']='complete_conditional_H_probe' if rec['converged'] else 'planted_nonconvergence'
        report['metric_calls']=metric.calls;report['metric_seconds']=metric.seconds;save()
    except Exception as exc:
        report['status']='failed';report['error']=repr(exc);report['traceback']=traceback.format_exc();save();raise


if __name__=='__main__':main()
