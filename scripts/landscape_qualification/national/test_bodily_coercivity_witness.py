"""Tiny coefficient proofs; no national payload or target arrays."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import scipy.sparse as sp

sys.path.insert(0,str(Path(__file__).parent))
from bodily_coercivity_witness import (gamma_up,mass_witness,
    stiffness_witness,observation_witness)


def test_stored_coefficient_witness_and_exact_quadratic():
    m=sp.csr_matrix(np.array([[2.,1.],[1.,2.]]))
    s=sp.csr_matrix(np.array([[1.,-1.],[-1.,1.]]))
    r=sp.csr_matrix(np.array([[.64,.16],[.16,.04]])*1e-7)
    d,rows,md=mass_witness(m)
    sd=stiffness_witness(s)
    alpha,rd=observation_witness(r,d,lam=110.0333503301481,kappa=.001)
    assert min(d)>0 and min(rows)>0 and md['minimum_d_lower']>0
    assert sd['positive_offdiagonal_entries']==0
    assert 0<alpha<=1 and rd['maximum_negative_envelope_over_lambda_kappa4_mass_lower']<1
    b=s.toarray()+.001**2*m.toarray()
    h=r.toarray()+110.0333503301481*b@np.linalg.inv(m.toarray())@b
    baseline=alpha*110.0333503301481*b@np.linalg.inv(m.toarray())@b
    assert np.linalg.eigvalsh(h-baseline).min()>=-1e-18
    assert gamma_up(100)>0


def test_invalid_sign_and_mass_are_rejected():
    from pytest import raises
    with raises(ValueError):
        mass_witness(sp.csr_matrix(np.array([[1.,2.],[2.,1.]])))
    with raises(ValueError):
        stiffness_witness(sp.csr_matrix(np.array([[1.,1.],[1.,1.]])))
