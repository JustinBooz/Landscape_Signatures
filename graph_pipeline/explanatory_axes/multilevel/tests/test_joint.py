"""Direct amended objective identity, missing coordinates, gradients and step acceptance."""
from dataclasses import replace
import numpy as np
import pytest
import torch
from explanatory_axes.multilevel import joint as J, model as M,synth_engine as SE
DEVICES=['cpu',pytest.param('cuda',marks=pytest.mark.skipif(not torch.cuda.is_available(),reason='no CUDA'))]


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('beta',[0.,.1,10.])
def test_joint_identity_and_descent(device,beta):
    batch=SE.make_batch(seed=39,n_captures=8,D=16,max_views=3)
    batch.coords[0]=np.nan
    st=SE.make_state([batch],H=4,Q=2,device=device)
    bank=SE.make_bank([batch],width=6,m=4,device=device)
    st=replace(st,heads=bank,pen=replace(st.pen,alpha=.5,beta=beta))
    fixed=M.fixed_dense([batch],st.mu_c)
    stats=J.statistics(lambda:iter([batch]),st,fixed)
    theta=[M.view_solve(batch,st,gemm=torch.float64)]
    ref=M.objective_direct([batch],st,theta=theta)
    obj=J.objective(stats,st)
    torch.testing.assert_close(obj['total'],ref['total'],rtol=1e-6,atol=1e-7)
    for key in ('T','F_visual','F_geo'):
        torch.testing.assert_close(obj[key],ref[key],rtol=1e-6,atol=1e-7)
    W=st.W.clone().requires_grad_(True)
    ss=replace(st,W=W)
    derivative=torch.autograd.grad(J.objective(stats,ss)['total'],W)[0]
    torch.testing.assert_close(derivative,J.gradient_W(stats,st),atol=1e-11,rtol=1e-10)
    st1,_,a,b=J.update_B(st,stats,iters=20)
    assert b<=a+1e-12
    st2,_,a,b=J.update_W(st1,stats)
    assert b<=a+1e-12
    c=M.constraint_residuals(st2)
    assert max(float(v) for v in c.values())<1e-8
    frozen=replace(st,pen=replace(st.pen,alpha=0.))
    assert J.update_W(frozen,stats)[0] is frozen and J.update_B(frozen,stats)[0] is frozen
