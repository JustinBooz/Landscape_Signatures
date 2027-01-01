import numpy as np
import scipy.sparse as sp
import torch
from bodily_fixed_gpu_operator import FixedGPUAlpha2


def test_gpu_polynomial_independent_element_oracle():
    # Manual element assembly, including parallel paths, self-loop and a separate component.
    edges=[(0,1,1.3),(0,1,2.1),(1,2,.13),(2,3,3.7),(3,3,.8),(4,5,5.1),(5,6,.07)]
    m=np.zeros((7,7));s=np.zeros((7,7))
    for u,v,l in edges:
        for i,j,mv,sv in [(u,u,l/3,1/l),(v,v,l/3,1/l),(u,v,l/6,-1/l),(v,u,l/6,-1/l)]:m[i,j]+=mv;s[i,j]+=sv
    device=torch.device('cuda:1');op=FixedGPUAlpha2(sp.csr_matrix(m),sp.csr_matrix(s),.001,device)
    x=np.stack([np.ones(7),np.linspace(-1,1,7),np.array([.4,-1.3,2.1,-.2,.8,3.2,-2.4])],axis=1)
    a=s+.001**2*m;expected=a@np.linalg.solve(m,a@x)
    got=op.action_tensor(torch.tensor(x,dtype=torch.float64,device=device)).cpu().numpy()
    assert np.allclose(got,expected,rtol=2e-12,atol=3e-12)
    assert max(op.last_mass_solve['relative_residual'])<1e-13
    assert np.array_equal(got[:,0],.001**4*m.sum(axis=1))
