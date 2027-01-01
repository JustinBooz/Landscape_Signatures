import numpy as np
from bodily_observation_system import accumulate, assemble, bind_rows


def test_interval_quadrature_parallel_and_loop():
    # Independent Gauss quadrature: two candidate segments for capture 0,
    # one self-loop for capture 1, with nonuniform candidate masses.
    u=np.array([0,0,2]); v=np.array([1,1,2]); edges=np.array([0,1,2])
    intervals=[(.1,.8,.3),(.2,.9,.7),(0.,1.,1.)]
    nodes, weights=np.polynomial.legendre.leggauss(5)
    seconds=[]; expected=np.zeros((3,3)); g=[.25,.75]
    for j,(lo,hi,mass) in enumerate(intervals):
        tt=(nodes+1)*(hi-lo)/2+lo
        phi=np.stack([1-tt,tt],axis=1)
        sec=(phi.T*(weights/2*mass))@phi
        seconds.append([sec[0,0],sec[0,1],sec[1,1]])
        for k in range(5):
            p=np.zeros(3); p[u[j]]+=1-tt[k]; p[v[j]]+=tt[k]
            expected+=g[0 if j<2 else 1]*mass*weights[k]/2*np.outer(p,p)
    ch=dict(u=u,v=v,source_segment_row=edges,candidate_ptr=np.array([0,2,3]),second=np.array(seconds))
    d=np.zeros(3); o=np.zeros(3); eu=np.full(3,-1); ev=eu.copy()
    accumulate(d,o,eu,ev,ch,g)
    got=assemble(d,o,eu,ev).toarray()
    np.testing.assert_allclose(got,expected,atol=2e-16,rtol=1e-14)
    np.testing.assert_allclose(got.sum(),sum(g),atol=2e-16)


def test_fit_row_binding_keeps_original_order_and_missing():
    ids=np.array([8,2,15]); order=np.argsort(ids)
    np.testing.assert_array_equal(bind_rows(np.array([2,99,8]),ids,order),[1,-1,0])
