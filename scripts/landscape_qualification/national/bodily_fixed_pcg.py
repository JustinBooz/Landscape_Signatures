"""Short-recurrence fixed-PCG with separately checked original-system residuals."""
import time
import numpy as np


def fixed_pcg(action,pre,b,reference,*,rtol=1e-8,maxiter=60,check_every=10,callback=None):
    b=np.asarray(b,dtype=np.float64);x=np.zeros_like(b);r=b.copy();z=pre(r);p=z.copy()
    rz=float(np.dot(r,z));norm=max(float(np.linalg.norm(b)),1e-300)
    history=[];curvatures=[];rzes=[];t=time.monotonic();success=False
    if not np.isfinite(rz) or rz<=0:raise RuntimeError('initial preconditioner curvature is not positive')
    for k in range(1,maxiter+1):
        ap=action(p);pap=float(np.dot(p,ap))
        if not np.isfinite(pap) or pap<=0:raise RuntimeError('operator curvature is not positive')
        alpha=rz/pap;x+=alpha*p;r-=alpha*ap;curvatures.append(pap);rzes.append(rz)
        recurrence=float(np.linalg.norm(r)/norm)
        if k==1 or k%check_every==0 or k==maxiter or recurrence<=rtol:
            ax=action(x);original=reference(x)
            rec=dict(iteration=k,recurrence_relative_residual=recurrence,
                     fresh_relative_residual=float(np.linalg.norm(b-original)/norm),
                     fixed_action_relative_residual=float(np.linalg.norm(b-ax)/norm),
                     fixed_vs_original_action_over_rhs=float(np.linalg.norm(ax-original)/norm),
                     objective=float(.5*np.dot(x,original)-np.dot(b,x)),elapsed_s=time.monotonic()-t)
            history.append(rec)
            if callback:callback(rec)
            if rec['fresh_relative_residual']<=rtol:
                success=True;break
        if k==maxiter or recurrence==0.0:
            break
        z=pre(r);new=float(np.dot(r,z))
        if not np.isfinite(new) or new<=0:raise RuntimeError('preconditioned residual curvature is not positive')
        p=z+(new/rz)*p;rz=new
    return x,dict(converged=success,iterations=k,fresh_relative_residual=history[-1]['fresh_relative_residual'],
                  requested_rtol=rtol,elapsed_s=time.monotonic()-t,minimum_operator_curvature=min(curvatures),
                  minimum_preconditioned_residual_curvature=min(rzes),checkpoints=history)
