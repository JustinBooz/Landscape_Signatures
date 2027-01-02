"""Small independent scalar certificate and fail-closed binding fixtures."""
from __future__ import annotations

import copy
from pathlib import Path

import mpmath as mp
import numpy as np
import pytest

try:
    from .bodily_national_energy_certificate import validate_metadata, _float_lower, legacy_original_H_diagnostic
    from .bodily_sharp_energy_certificate import certify_sharpened_energy
except ImportError:
    from bodily_national_energy_certificate import validate_metadata, _float_lower, legacy_original_H_diagnostic
    from bodily_sharp_energy_certificate import certify_sharpened_energy


WITNESS = {key: 'fixture proved' for key in (
    'mass_lower','mass_row_upper','mass_nonnegative_symmetric','stiffness_psd',
    'r1_evaluation_error','r2_evaluation_error','Bz_evaluation_error',
    'approximate_H_energy_lower','H_coercivity')}


def test_dense_100_digit_reference_energy_bound():
    mp.mp.dps = 100
    M = np.array([[2., .25],[.25, 1.5]],np.float64)
    S = np.array([[1., -1.],[-1., 1.]],np.float64)
    R = np.diag([.2,.3]).astype(np.float64)
    lam, kappa = 2., .5
    B = S+kappa**2*M
    H = R+lam*B@np.linalg.solve(M,B)
    xstar = np.array([1.,.3]); xhat = np.array([1.000001,.299999])
    b = H@xstar
    g = np.sqrt(lam); t = g*np.linalg.solve(M,B@xhat)
    r1 = b-R@xhat-g*B@t
    r2 = g*B@xhat-M@t
    z = np.linalg.solve(B,r1); bz = B@z
    d = np.array([3.*(M[0,0]-M[0,1]),3.*(M[1,1]-M[1,0])])
    row = M.sum(axis=1)
    err = np.full(2,1e-13)
    def mm(a): return mp.matrix([[mp.mpf(float(y)) for y in row_] for row_ in a])
    mh, mx, mb = mm(H), mm(xhat[:,None]), mm(b[:,None])
    true = mp.lu_solve(mh, mb)
    e = true-mx
    true_rel = mp.sqrt((e.T*mh*e)[0]/(true.T*mh*true)[0])
    energy_lower = float(mp.sqrt((mx.T*mh*mx)[0])-mp.mpf('1e-12'))
    cert=certify_sharpened_energy(r1,r2,z,bz,err,err,err,d,row,
        lam=lam,kappa=kappa,approximate_H_energy_lower=energy_lower,
        coercivity_fraction=.99,coefficient_witness=WITNESS)
    assert mp.mpf(cert['relative_H_energy_error_upper']) >= true_rel
    assert cert['relative_H_energy_error_upper'] < 1e-3


def _documents():
    keys=('coercivity','frozen_candidates','frozen_first_estimator','shear_registration',
          'shear_receipt','B_registration','B_receipt')
    receipts={k:{'path':'/tmp/'+k+'/receipt.json','sha256':k*3,'bytes':10} for k in keys}
    receipts['shear_receipt']['path']='/tmp/shear/receipt.json'
    receipts['B_receipt']['path']='/tmp/bs/receipt.json'
    coef={k:{'path':'/tmp/'+k+'.npz','bytes':123,'sha256':k*64} for k in ('M','S','R')}
    vectors={k:{'path':'/tmp/shear/'+k+'.npy','sha256':k*10} for k in ('r1','r1_error','r2','r2_error')}
    vectors.update(z={'path':'/tmp/bs/z.npy','sha256':'z'*64},
                   d_lower={'path':'/tmp/d.npy','sha256':'d'*64},
                   mass_row_sum_upper={'path':'/tmp/row.npy','sha256':'a'*64})
    reg={'schema':'bodily_national_energy_certificate_registration/1','status':'registered_before_run',
         'n':2,'lambda':2.,'kappa':.5,'receipts':receipts,'coefficients':coef,'vectors':vectors,
         'code_sha256':{'bodily_interval_residual.cpp':'c'*64},
         'diagnostic':{'h0_u':{'path':'/tmp/shear/h0_u.npy'},
                       'root_of_node':{'path':'/tmp/shear/root_of_node.npy'},
                       'h0_rhs':{'path':'/tmp/h0.npy'}}}
    reg['coefficient_witness']={
        'mass_lower':receipts['coercivity']['sha256'],
        'mass_row_upper':receipts['coercivity']['sha256'],
        'mass_nonnegative_symmetric':receipts['coercivity']['sha256'],
        'stiffness_psd':receipts['coercivity']['sha256'],
        'H_coercivity':receipts['frozen_candidates']['sha256'],
        'r1_evaluation_error':receipts['shear_receipt']['sha256'],
        'r2_evaluation_error':receipts['shear_receipt']['sha256'],
        'Bz_evaluation_error':reg['code_sha256']['bodily_interval_residual.cpp'],
        'approximate_H_energy_lower':receipts['shear_receipt']['sha256']}
    witness={'status':'complete','coefficient_sha256':{k:v['sha256'] for k,v in coef.items()},
             'arrays':{k:{'path':vectors[k]['path'],'sha256':vectors[k]['sha256']}
                       for k in ('d_lower','mass_row_sum_upper')}}
    policy={'status':'analytic_rescaling_complete','source_witness_sha256':receipts['coercivity']['sha256'],
            'frozen_policy_sha256':receipts['frozen_first_estimator']['sha256'],
            'new_lambda_kappa4_lower_decimal':'0.124999999999', 'shared_alpha_lower':'0.99'}
    sr={'schema':'bodily_national_sheared_factor_registration/1','n':2,'lambda':2.,'kappa':.5,
        'sources':{**{k:{'path':v['path'],'bytes':v['bytes']} for k,v in coef.items()},
                   'h0':{'path':'/tmp/h0.npy'}}}
    srec={'schema':'bodily_sheared_national/1','status':'H0_intervals_ready_factor_resident',
          'registration_sha256':receipts['shear_registration']['sha256'],'n':2,'lambda':2.,'kappa':.5,
          'approximate_H_energy_squared_lower':1.0}
    br={'schema':'bodily_certificate_B_solve_registration/1','n':2,'lambda':2.,'kappa':.5,
        'sources':{'M':{'sha256':coef['M']['sha256']},'S':{'sha256':coef['S']['sha256']},
                   'r1':{'sha256':vectors['r1']['sha256']}}}
    brec={'schema':'bodily_certificate_B_solve_receipt/1','registration_sha256':receipts['B_registration']['sha256'],
          'z_sha256':vectors['z']['sha256'],'status':'limited_20'}
    return reg,witness,policy,sr,srec,br,brec


def test_binding_and_missing_normalizer_fail_closed():
    docs=_documents()
    alpha,energy=validate_metadata(docs[0],witness=docs[1],policy=docs[2],
        shear_registration=docs[3],shear_receipt=docs[4],b_registration=docs[5],b_receipt=docs[6])
    assert alpha <= .99 and energy < 1
    wrong=copy.deepcopy(docs[0]);wrong['coefficients']['R']['sha256']='wrong'
    with pytest.raises(ValueError,match='coercivity'):
        validate_metadata(wrong,witness=docs[1],policy=docs[2],shear_registration=docs[3],
            shear_receipt=docs[4],b_registration=docs[5],b_receipt=docs[6])
    missing=copy.deepcopy(docs[4]);missing.pop('approximate_H_energy_squared_lower')
    with pytest.raises(ValueError,match='normalizer'):
        validate_metadata(docs[0],witness=docs[1],policy=docs[2],shear_registration=docs[3],
            shear_receipt=missing,b_registration=docs[5],b_receipt=docs[6])


def test_decimal_lower_never_rounds_up():
    exact='0.9925649906952905916604459845740519367225224417907762522371914078'
    assert mp.mpf(_float_lower(exact)) <= mp.mpf(exact)


def test_legacy_diagnostic_is_separate_from_energy_gate():
    import scipy.sparse as sp
    M=sp.csr_matrix(np.array([[2.,.25],[.25,1.5]]))
    S=sp.csr_matrix(np.array([[1.,-1.],[-1.,1.]]))
    R=sp.diags([.2,.3],format='csr')
    roots=np.array([0,0],np.int32)
    u=np.array([1.,.3])
    x=np.array([1.,1.3])
    B=S+.25*M
    Bd=B.toarray();Md=M.toarray()
    H=R.toarray()+2*(Bd@np.linalg.solve(Md,Bd))
    b=np.asarray(H@x).reshape(-1)
    diagnostic=legacy_original_H_diagnostic(M,S,R,roots,u,b,lam=2.,kappa=.5)
    assert diagnostic['status']=='computed'
    assert diagnostic['original_H_Euclidean_relative_residual']<1e-12
