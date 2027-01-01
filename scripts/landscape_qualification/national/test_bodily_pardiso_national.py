"""Tiny preparation checks only; never opens the national union arrays."""
import json
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from scripts.landscape_qualification.national.bodily_mixed_direct import DirectStructuredMixed
from scripts.landscape_qualification.national.bodily_pardiso64 import Pardiso64
from scripts.landscape_qualification.national.bodily_pardiso_national import (
    upper_equilibrated, raw_inverse_adjoint, repeated_h0_batch_timing,
    npy_payload_sha256)


def tiny_unobserved_case():
    M=sp.diags([2.,3.,4.,5.],format='csc')
    S=sp.csc_matrix(np.array([[1.,-1.,0.,0.],[-1.,2.,-1.,0.],
                              [0.,-1.,1.,0.],[0.,0.,0.,0.]]))
    R=sp.diags([1.,0.,0.,0.],format='csc')
    return DirectStructuredMixed(M,S,R,lambda x:S@x,kappa=.001,
                                 lam=110.0333503301481,factorize_now=False)


def test_upper_preserves_exact_mixed_operator_and_unobserved_diagonals():
    solver=tiny_unobserved_case()
    upper=upper_equilibrated(solver)
    n=2*solver.n
    assert upper.shape==(n,n)
    assert upper.dtype==np.float64
    for row in range(n):
        assert upper.indices[upper.indptr[row]]==row
    # R has no diagonal at nodes 1..3. The zero diagonals must be structural;
    # no observation mass or penalty may be invented to satisfy PARDISO.
    assert upper[1,1]==0 and upper[2,2]==0
    d=solver.equilibration
    expected=sp.diags(d)@solver.K@sp.diags(d)
    np.testing.assert_allclose((upper+upper.T-sp.diags(upper.diagonal())).toarray(),
                               expected.toarray(),rtol=1e-15,atol=1e-15)
    with Pardiso64(upper,threads=2) as factor:
        factor.analyze();factor.factorize()
        solver.factor=factor
        result=raw_inverse_adjoint(solver,factor)
        assert result['nrhs']==2
        assert result['relative_bilinear_error']<1e-12
        timing=repeated_h0_batch_timing(solver,factor,np.array([1.,0.,0.,0.]))
        assert timing['columns']==8 and timing['all_repeated_columns_bit_equal']
        assert timing['rhs_bytes']==2*solver.n*8*8
        assert timing['solution_bytes']==timing['rhs_bytes']
    assert factor.state=='freed'


def test_payload_hash_excludes_npy_header(tmp_path: Path):
    path=tmp_path/'x.npy'
    data=np.arange(12.,dtype=np.float64).reshape(4,3)
    np.save(path,data,allow_pickle=False)
    import hashlib
    assert npy_payload_sha256(path)==hashlib.sha256(memoryview(data).cast('B')).hexdigest()


def test_wrapper_rejects_missing_diagonal():
    a=sp.csr_matrix(np.array([[1.,1.],[0.,0.]]))
    with pytest.raises(ValueError,match='diagonal'):
        Pardiso64(a,threads=2)
