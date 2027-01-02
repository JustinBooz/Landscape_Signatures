import math
import hashlib
import json

import mpmath as mp
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
import scripts.landscape_qualification.national.bodily_original_residual_from_mixed as diagnostic_module

from scripts.landscape_qualification.national.bodily_coercivity_witness import mass_witness
from scripts.landscape_qualification.national.bodily_interval_residual import sheared_residual_intervals
from scripts.landscape_qualification.national.bodily_original_residual_from_mixed import (
    diagnose_original_from_mixed, tiny_interval_library, STIFFNESS_DEFINITION,
    _validate_frozen_candidate)


def _mpvec(v):
    return mp.matrix([mp.mpf(float(x)) for x in v])


def _mpmat(a):
    return mp.matrix([[mp.mpf(float(x)) for x in row] for row in a])


def _fixture(tmp_path, short_edge):
    mp.mp.dps = 100
    M = sp.csr_matrix(np.array([[2.,.5,0.,0.],[.5,2.,.5,0.],
                                [0.,.5,2.,.5],[0.,0.,.5,2.]],np.float64))
    wt = 1.0/short_edge
    S = sp.csr_matrix(np.array([[wt,-wt,0,0],[-wt,wt+2,-2,0],
                                [0,-2,3,-1],[0,0,-1,1]],np.float64))
    R = sp.diags([.3,.7,.2,.5],format='csr')
    b = np.array([.012,-.004,.006,.011],np.float64)
    x = np.array([.7,.7000003,-.2,.1],np.float64)
    t = np.array([.01,-.02,.04,-.03],np.float64)
    kappa, lam = .001, 105.83689546047088
    mm, ss, rr = _mpmat(M.toarray()), _mpmat(S.toarray()), _mpmat(R.toarray())
    kk, ll = mp.mpf(kappa), mp.mpf(lam)
    B = ss + kk**2*mm
    g = mp.sqrt(ll)
    bb, xx, tt = _mpvec(b), _mpvec(x), _mpvec(t)
    r1_true = bb-rr*xx-g*B*tt
    r2_true = g*B*xx-mm*tt
    H = rr+ll*B*mm**-1*B
    physical = bb-H*xx
    assert max(abs(a-c) for a,c in zip(physical,r1_true-g*B*mm**-1*r2_true)) < mp.mpf('1e-85')
    r1=np.array([float(v) for v in r1_true]);r2=np.array([float(v) for v in r2_true])
    # One binary64 ulp plus exact reference rounding difference encloses both.
    e1=np.array([float(abs(v-mp.mpf(float(m)))+mp.mpf('1e-80')) for v,m in zip(r1_true,r1)])
    e2=np.array([float(abs(v-mp.mpf(float(m)))+mp.mpf('1e-80')) for v,m in zip(r2_true,r2)])
    e1=np.nextafter(e1,np.inf); e2=np.nextafter(e2,np.inf)
    d, row, _ = mass_witness(M)
    lib=tiny_interval_library(tmp_path)
    exact=float(mp.sqrt(sum(v*v for v in physical))/mp.sqrt(sum(v*v for v in bb)))
    return M,S,r1,e1,r2,e2,b,d,row,kappa,lam,lib,exact


def test_high_precision_exact_residual_is_inside_interval(tmp_path):
    for edge in (1.0,1e-4):
        M,S,r1,e1,r2,e2,b,d,row,kappa,lam,lib,exact=_fixture(tmp_path,edge)
        for z in (None, np.zeros_like(r2), sla.spsolve(M,r2)):
            result=diagnose_original_from_mixed(M,S,r1,e1,r2,e2,b,d,row,
                kappa=kappa,lam=lam,interval_library=lib,z=z,threads=2,
                stiffness_definition=STIFFNESS_DEFINITION)
            assert result['original_H_relative_Euclidean_lower'] <= exact
            assert exact <= result['original_H_relative_Euclidean_upper']
            assert result['acceptance_role']=='diagnostic_only'
            assert result['comparison_theta_upper'] < 1


def test_rejects_unproved_mass(tmp_path):
    M,S,r1,e1,r2,e2,b,d,row,kappa,lam,lib,_=_fixture(tmp_path,1)
    d[0]=0
    try:
        diagnose_original_from_mixed(M,S,r1,e1,r2,e2,b,d,row,
            kappa=kappa,lam=lam,interval_library=lib,
            stiffness_definition=STIFFNESS_DEFINITION)
    except ValueError:
        pass
    else:
        raise AssertionError('unproved mass lower bound accepted')


def test_saved_sheared_mixed_residual_identity(tmp_path):
    mp.mp.dps=100
    M,S,_,_,_,_,b,d,row,kappa,lam,lib,_=_fixture(tmp_path,1e-4)
    R=sp.diags([.3,.7,.2,.5],format='csr')
    roots=np.zeros(4,dtype=np.int32)
    u=np.array([.7,3e-7,-.2,.1],dtype=np.float64)
    w=np.array([.01,-.02,.04,-.03],dtype=np.float64)
    intervals=sheared_residual_intervals(lib,M,S,R,roots,u,w,b,row,
        kappa=kappa,lam=lam,threads=2,coefficient_witness={
            'stored_M_S_R_finite':'tiny exact',
            'mass_nonnegative_symmetric':'tiny exact',
            'mass_row_upper':'tiny witness',
            'stiffness_psd':'difference form'})
    mm,ss,rr=_mpmat(M.toarray()),_mpmat(S.toarray()),_mpmat(R.toarray())
    x=mp.matrix([mp.mpf(float(u[0]))]+[
        mp.mpf(float(u[0]))+mp.mpf(float(u[i])) for i in range(1,4)])
    bb=_mpvec(b); kk=mp.mpf(kappa); ll=mp.mpf(lam)
    B=ss+kk**2*mm
    H=rr+ll*B*mm**-1*B
    physical=bb-H*x
    exact=float(mp.sqrt(sum(v*v for v in physical))/mp.sqrt(sum(v*v for v in bb)))
    result=diagnose_original_from_mixed(M,S,
        intervals['r1'],intervals['r1_error'],intervals['r2'],intervals['r2_error'],
        b,d,row,kappa=kappa,lam=lam,interval_library=lib,threads=2,
        stiffness_definition=STIFFNESS_DEFINITION)
    assert result['stiffness_definition']==STIFFNESS_DEFINITION
    assert result['original_H_relative_Euclidean_lower'] <= exact
    assert exact <= result['original_H_relative_Euclidean_upper']


def test_non_p1_strictly_dominant_mass(tmp_path):
    mp.mp.dps=100
    M=sp.csr_matrix(np.array([[10.,4.],[4.,5.]],np.float64))
    S=sp.csr_matrix(np.array([[7.,-7.],[-7.,7.]],np.float64))
    d,row,_=mass_witness(M)
    r1=np.array([.25,-.125],np.float64)
    r2=np.array([.003,-.002],np.float64)
    b=np.array([.2,.3],np.float64)
    kappa,lam=.001,105.83689546047088
    lib=tiny_interval_library(tmp_path)
    result=diagnose_original_from_mixed(M,S,r1,np.zeros(2),r2,np.zeros(2),
        b,d,row,kappa=kappa,lam=lam,interval_library=lib,z=np.zeros(2),threads=2,
        stiffness_definition=STIFFNESS_DEFINITION)
    mm,ss=_mpmat(M.toarray()),_mpmat(S.toarray())
    bb=_mpvec(b); aa=_mpvec(r1); rr=_mpvec(r2)
    physical=aa-mp.sqrt(mp.mpf(lam))*(ss+mp.mpf(kappa)**2*mm)*mm**-1*rr
    exact=float(mp.sqrt(sum(v*v for v in physical))/mp.sqrt(sum(v*v for v in bb)))
    assert result['original_H_relative_Euclidean_lower'] <= exact
    assert exact <= result['original_H_relative_Euclidean_upper']
    assert .7 < result['comparison_theta_upper'] < 1


def test_defective_stored_diagonal_requires_physical_edge_difference(tmp_path):
    mp.mp.dps=100
    M=sp.csr_matrix(np.array([[2.,.5],[.5,2.]],np.float64))
    S=sp.csr_matrix(np.array([[9.,-7.],[-7.,7.]],np.float64))
    L=sp.csr_matrix(np.array([[7.,-7.],[-7.,7.]],np.float64))
    d,row,_=mass_witness(M)
    r1=np.array([.2,-.1],np.float64)
    r2=np.array([.003,-.002],np.float64)
    b=np.array([.2,.3],np.float64)
    lib=tiny_interval_library(tmp_path)
    kwargs=dict(kappa=.001,lam=105.83689546047088,interval_library=lib,
                z=np.zeros(2),threads=2)
    result=diagnose_original_from_mixed(M,S,r1,np.zeros(2),r2,np.zeros(2),
        b,d,row,stiffness_definition=STIFFNESS_DEFINITION,**kwargs)
    mm,ll=_mpmat(M.toarray()),_mpmat(L.toarray())
    physical=_mpvec(r1)-mp.sqrt(mp.mpf(kwargs['lam']))*(ll+mp.mpf(kwargs['kappa'])**2*mm)*mm**-1*_mpvec(r2)
    exact=float(mp.sqrt(sum(v*v for v in physical))/mp.sqrt(sum(v*v for v in _mpvec(b))))
    assert result['original_H_relative_Euclidean_lower'] <= exact
    assert exact <= result['original_H_relative_Euclidean_upper']
    try:
        diagnose_original_from_mixed(M,S,r1,np.zeros(2),r2,np.zeros(2),b,d,row,
            stiffness_definition='literal_csr',**kwargs)
    except ValueError as exc:
        assert 'literal CSR' in str(exc)
    else:
        raise AssertionError('literal CSR stiffness interpretation accepted')


def test_frozen_five_candidate_binding_and_legacy_route(tmp_path,monkeypatch):
    lengths=[10,30,100,300,1000]
    rho=4.233475818418836e-9
    policy={'schema':'national_bodily_first_estimator/1',
            'population':{'graph_nodes':23816751},
            'selection':{'candidate_inverse_kappa_metres':lengths,
                'kappa_definition':'1 / listed length, in inverse metres',
                'shared_lambda_H_Q':True}}
    rows=[]
    for length in lengths:
        k=1.0/length;lam=rho/(40*k**4)
        rows.append({'inverse_kappa_m':length,'kappa':k,'lambda_H':lam,'lambda_Q':lam})
    first={'schema':'first_estimator_outcome_blind_inputs/1',
           'outcomes_read':False,'candidate_parameters':rows}
    bindings={}
    for name,obj in (('frozen_policy',policy),('first_estimator_inputs',first)):
        path=tmp_path/(name+'.json')
        path.write_text(json.dumps(obj))
        bindings[name]={'path':str(path),'bytes':path.stat().st_size,
                        'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    monkeypatch.setattr(diagnostic_module,'FROZEN_POLICY_SHA256',bindings['frozen_policy']['sha256'])
    monkeypatch.setattr(diagnostic_module,'FIRST_INPUTS_SHA256',bindings['first_estimator_inputs']['sha256'])
    reg={'n':23816751,'kappa':rows[0]['kappa'],'lambda':rows[0]['lambda_H'],
         'candidate_index':0,**bindings}
    result=_validate_frozen_candidate(reg)
    assert result['inverse_kappa_m']==10
    for i,row in enumerate(rows):
        reg.update(candidate_index=i,kappa=row['kappa'],**{'lambda':row['lambda_H']})
        assert _validate_frozen_candidate(reg)['candidate_index']==i
    reg['lambda']*=2
    try:
        _validate_frozen_candidate(reg)
    except ValueError:
        pass
    else:
        raise AssertionError('wrong frozen lambda accepted')
    reg.pop('frozen_policy')
    try:
        _validate_frozen_candidate(reg)
    except ValueError:
        pass
    else:
        raise AssertionError('partial bound accepted')
    assert _validate_frozen_candidate({'n':23816751,'kappa':.001,
        'lambda':105.83689546047088})['mode']=='historical_1000m'
