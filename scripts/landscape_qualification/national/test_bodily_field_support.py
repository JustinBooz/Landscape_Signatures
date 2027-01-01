import numpy as np
import scipy.sparse as sp

from bodily_field_support import support_arrays


def test_known_path_and_disconnected_zero_fit_component():
    # Unit edges 0--1--2 and a length-two edge 3--4, with consistent mass.
    M=sp.csr_matrix(np.array([
        [1/3,1/6,0,0,0],
        [1/6,2/3,1/6,0,0],
        [0,1/6,1/3,0,0],
        [0,0,0,2/3,1/3],
        [0,0,0,1/3,2/3]],dtype=np.float64))
    R=sp.diags([.4,0,.6,0,0],format='csr',dtype=np.float64)
    mass,fit,ratio,label,comp_fit,comp_mass=support_arrays(M,R)
    np.testing.assert_allclose(mass,[.5,1,.5,1,1],atol=1e-15)
    np.testing.assert_allclose(fit,[.4,0,.6,0,0],atol=1e-15)
    np.testing.assert_allclose(ratio,[.8,0,1.2,0,0],atol=1e-15)
    assert label.dtype==np.int32 and label.tolist()==[0,0,0,1,1]
    np.testing.assert_allclose(comp_fit,[1,0],atol=1e-15)
    np.testing.assert_allclose(comp_mass,[2,2],atol=1e-15)
    assert np.count_nonzero(comp_fit[label]==0)==2
    assert np.isclose(mass.sum(),4) and np.isclose(fit.sum(),1)
