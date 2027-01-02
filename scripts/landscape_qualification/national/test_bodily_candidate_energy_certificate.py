import hashlib
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from scripts.landscape_qualification.national.bodily_candidate_energy_certificate import (
    _rhs, _valid_metadata, add_projection_fields, bound_file, certify_one,
    certify_original_euclidean_one,
    energy_lower_from_squared,
)
from scripts.landscape_qualification.national.bodily_interval_residual import compile_evaluator
from scripts.landscape_qualification.national.bodily_projected_candidate import verify_energy_certificates


def _bound(path):
    path = Path(path)
    return dict(path=str(path),bytes=path.stat().st_size,
                mtime_ns=path.stat().st_mtime_ns,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def _case(tmp_path):
    M=sp.diags([2.0,3.0],format='csr')
    S=sp.csr_matrix([[1.,-1.],[-1.,1.]])
    R=sp.diags([.2,.4],format='csr')
    roots=np.array([0,0],np.int32)
    lam,kappa=2.,.3
    g=np.sqrt(lam);B=S+kappa*kappa*M
    x=np.array([.3,.5]);u=np.array([.3,.2]);w=np.linalg.solve(M.toarray(),g*(S@x))
    b=R@x+lam*(2*kappa*kappa*(S@x)+kappa**4*(M@x))+g*(S@w)
    d=np.array([6.,9.]);rows=np.array([2.,3.])
    witness={k:'fixture' for k in ('mass_lower','mass_row_upper','mass_nonnegative_symmetric',
            'stiffness_psd','H_coercivity','r1_evaluation_error','r2_evaluation_error',
            'Bz_evaluation_error','approximate_H_energy_lower')}
    lib=compile_evaluator(tmp_path/'native')
    return M,S,R,roots,u,w,b,d,rows,lib,lam,kappa,witness,B


def test_zero_auxiliary_accepts_exact_stored_solution_without_solver(tmp_path):
    M,S,R,roots,u,w,b,d,rows,lib,lam,kappa,witness,B=_case(tmp_path)
    calls=[]
    result,evidence=certify_one(M,S,R,roots,u,w,b,d,rows,lib=lib,lam=lam,
        kappa=kappa,alpha=.99,witness=witness,
        solve_b=lambda rhs:calls.append(rhs) or None,threads=1)
    assert result['status']=='accepted'
    assert result['method']=='analytic_z_zero'
    assert result['certificate']['relative_H_energy_error_upper'] < 1e-8
    assert calls==[]
    assert evidence['approximate_H_energy_squared_lower']>0


def test_perturbed_solution_calls_B_once_and_retains_failure(tmp_path):
    M,S,R,roots,u,w,b,d,rows,lib,lam,kappa,witness,B=_case(tmp_path)
    bad=u.copy();bad[1]+=.001
    calls=[]
    def solve(rhs):
        calls.append(rhs.copy())
        return np.linalg.solve(B.toarray(),rhs),dict(status='reached',approximate_only=True)
    result,evidence=certify_one(M,S,R,roots,bad,w,b,d,rows,lib=lib,lam=lam,
        kappa=kappa,alpha=.99,witness=witness,solve_b=solve,threads=1)
    assert len(calls)==1 and result['auxiliary_solve_called']
    assert result['status'] in ('failed_accuracy','failed_normalizer')
    assert 'z' in evidence and 'Bz_error' in evidence
    assert not result['status']=='accepted'


def test_no_solver_zero_failure_is_not_accepted(tmp_path):
    M,S,R,roots,u,w,b,d,rows,lib,lam,kappa,witness,B=_case(tmp_path)
    bad=u.copy();bad[1]+=.001
    result,_=certify_one(M,S,R,roots,bad,w,b,d,rows,lib=lib,lam=lam,
        kappa=kappa,alpha=.99,witness=witness,threads=1)
    assert result['status']=='unresolved_requires_B_solve'


def test_primary_original_euclidean_interval_is_separate_from_energy(tmp_path):
    M,S,R,roots,u,w,b,d,rows,lib,lam,kappa,witness,B=_case(tmp_path)
    primary=dict(stiffness_definition='symmetric_offdiagonal_edge_difference',
                 relative_threshold=1e-8,mass_rtol=1e-13,mass_maxiter=100)
    binding=dict(stiffness_definition=primary['stiffness_definition'])
    energy,evidence=certify_one(M,S,R,roots,u,w,b,d,rows,lib=lib,lam=lam,
        kappa=kappa,alpha=.99,witness=witness,threads=1)
    original=certify_original_euclidean_one(M,S,evidence,b,d,rows,lib=lib,
        lam=lam,kappa=kappa,primary=primary,source_binding=binding,threads=1)
    assert energy['status']=='accepted'
    assert original['primary_original_H_Euclidean_1e-8_passed']
    assert original['original_H_Euclidean_certificate']['original_H_relative_Euclidean_upper']<=1e-8
    bad=u.copy();bad[1]+=.001
    energy_bad,evidence_bad=certify_one(M,S,R,roots,bad,w,b,d,rows,
        lib=lib,lam=lam,kappa=kappa,alpha=.99,witness=witness,threads=1)
    original_bad=certify_original_euclidean_one(M,S,evidence_bad,b,d,rows,
        lib=lib,lam=lam,kappa=kappa,primary=primary,source_binding=binding,threads=1)
    assert not original_bad['primary_original_H_Euclidean_1e-8_passed']
    assert energy_bad['status']!='accepted'


def test_source_changes_and_missing_normalizer_fail_closed(tmp_path):
    for name in ('u','w','rhs'):
        path=tmp_path/(name+'.npy');np.save(path,np.array([1.,2.]))
        binding=_bound(path)
        assert bound_file(binding)==path
        np.save(path,np.array([1.,3.]))
        with pytest.raises(ValueError,match='changed'):
            bound_file(binding)
    with pytest.raises(ValueError,match='strictly positive'):
        energy_lower_from_squared(0.)


def test_compact_rhs_scatter_and_changed_nodes_rejected(tmp_path):
    nodes=tmp_path/'nodes.npy';values=tmp_path/'values.npy'
    np.save(nodes,np.array([0,3],np.int64))
    np.save(values,np.array([[2.,4.],[7.,8.]],np.float64))
    column=dict(rhs=dict(mode='compact',file=_bound(values),index=1,
                         global_nodes=_bound(nodes)))
    assert np.array_equal(_rhs(column,5,{}),[4.,0.,0.,8.,0.])
    np.save(nodes,np.array([0,4],np.int64))
    with pytest.raises(ValueError,match='changed'):
        _rhs(column,5,{})


def test_corrected_H0_receipt_and_numeric_recipe_are_distinctly_bound(tmp_path):
    out=tmp_path/'corrected';out.mkdir()
    rhs=dict(path=str(tmp_path/'h0.npy'),sha256='h0')
    col=dict(column=0,u=dict(file=dict(path=str(out/'h0_u.npy'),sha256='u')),
             w=dict(file=dict(path=str(out/'h0_w.npy'),sha256='w')),
             rhs=dict(mode='dense',file=rhs,index=0))
    manifest=dict(schema='bodily_energy_candidate_manifest/1',status='immutable_candidate',
                  mode='h0_corrected',n=2,**{'lambda':2.,'kappa':.3},
                  columns=[col],factor_receipt_sha256='factor',numeric_refactor_sha256='numeric')
    receipts={k:dict(sha256=v,path=str(out/(k+'.json'))) for k,v in
              {'coercivity':'coerce','frozen_policy':'policy','frozen_candidates':'scale',
               'factor_registration':'factor_reg','factor_receipt':'factor',
               'parent_factor_registration':'parent','numeric_refactor':'numeric'}.items()}
    receipts['factor_receipt']['path']=str(out/'receipt.json')
    reg=dict(schema='bodily_candidate_energy_certificate_registration/1',
             status='registered_before_run',n=2,**{'lambda':2.,'kappa':.3},
             receipts=receipts,coefficients={k:dict(path=k,bytes=1,sha256=k) for k in ('M','S','R')},
             root_of_node=dict(path=str(out/'root_of_node.npy'),sha256='root'),
             relative_H_energy_threshold=1e-8,joint_H_Q_qualification=False)
    witness=dict(status='complete',coefficient_sha256={k:k for k in ('M','S','R')})
    policy=dict(status='analytic_rescaling_complete',source_witness_sha256='coerce',
                frozen_policy_sha256='policy',new_lambda_kappa4_lower_decimal='0.01',
                shared_alpha_lower='0.9')
    parent=dict(schema='bodily_national_sheared_factor_registration/1',n=2,
                **{'lambda':2.,'kappa':.3},sources={k:dict(path=k,bytes=1,sha256=k) for k in ('M','S','R')})
    correction=dict(schema='bodily_refactor_pivot13_resident_command/1',
                    action='refactor_pivot13_fresh_H0',new_pivot_exponent=13,
                    parent_registration_sha256='parent',h0_rhs=rhs)
    factor=dict(schema='bodily_refactor_fresh_H0/1',
                status='fresh_H0_intervals_pending_independent_B_certificate',
                same_K_and_symbolic_handle=True,parent_registration_sha256='parent',
                refactor=dict(pivot=13),output_sha256={'h0_u':'u','h0_w':'w','root_of_node':'root'})
    numeric=dict(schema='bodily_refactor_fresh_H0/1',status='numeric_refactored_pending_H0',
                 refactor=dict(pivot=13))
    assert _valid_metadata(reg,manifest,witness,policy,correction,factor,parent,numeric) <= .9
    col['u']['file']['sha256']='changed'
    with pytest.raises(ValueError,match='output vector differs'):
        _valid_metadata(reg,manifest,witness,policy,correction,factor,parent,numeric)


def test_interval_refined_H0_binds_input_receipt_numeric_and_output(tmp_path):
    out=tmp_path/'refined';out.mkdir()
    reg=dict(schema='bodily_candidate_energy_certificate_registration/1',
             status='registered_before_run',n=2,**{'lambda':2.,'kappa':.3},
             receipts={key:dict(sha256=key,path=str(out/(key+'.json'))) for key in
               ('coercivity','frozen_policy','frozen_candidates','factor_registration',
                'factor_receipt','parent_factor_registration','numeric_refactor','input_H0_receipt')},
             coefficients={k:dict(path=k,bytes=1,sha256=k) for k in ('M','S','R')},
             root_of_node=dict(path=str(out/'root_of_node.npy'),sha256='root'),
             witness_arrays={'mass_row_sum_upper':dict(sha256='mass')},
             relative_H_energy_threshold=1e-8,joint_H_Q_qualification=False)
    reg['receipts']['factor_receipt']['path']=str(out/'receipt.json')
    rhs=dict(path='h0.npy',sha256='h0')
    col=dict(column=0,u=dict(file=dict(path=str(out/'h0_u.npy'),sha256='u')),
             w=dict(file=dict(path=str(out/'h0_w.npy'),sha256='w')),
             rhs=dict(mode='dense',file=rhs,index=0))
    manifest=dict(schema='bodily_energy_candidate_manifest/1',status='immutable_candidate',
                  mode='h0_interval_refined',n=2,**{'lambda':2.,'kappa':.3},columns=[col],
                  factor_receipt_sha256='factor_receipt',numeric_refactor_sha256='numeric_refactor')
    witness=dict(status='complete',coefficient_sha256={k:k for k in ('M','S','R')})
    policy=dict(status='analytic_rescaling_complete',source_witness_sha256='coercivity',
                frozen_policy_sha256='frozen_policy',new_lambda_kappa4_lower_decimal='0.01',
                shared_alpha_lower='0.9')
    parent=dict(schema='bodily_national_sheared_factor_registration/1',n=2,
                **{'lambda':2.,'kappa':.3},sources={k:dict(path=k,bytes=1,sha256=k) for k in ('M','S','R')})
    ref=dict(new_phase22={'error':0})
    numeric=dict(refactor=ref)
    old=dict(schema='bodily_refactor_fresh_H0/1',
             status='fresh_H0_intervals_pending_independent_B_certificate',refactor=ref,
             output_sha256={'root_of_node':'oldroot'})
    command=dict(schema='bodily_interval_refined_H0_command/1',
                 action='refine_existing_H0_fixed_two_outer',outer_corrections=2,
                 initial_mixed_passes=2,inner_mixed_passes=2,
                 parent_registration_sha256='parent_factor_registration',
                 input_H0_receipt=dict(sha256='input_H0_receipt'),
                 numeric_refactor=dict(sha256='numeric_refactor'),h0_rhs=rhs,
                 mass_row_upper=dict(sha256='mass'),roots=dict(sha256='oldroot'))
    receipt=dict(schema='bodily_interval_refined_H0/1',status='pending_independent_accuracy',
                 correction=dict(outer_corrections=2,additional_factor_calls=4,
                                 lower_correction_sign='minus_s2'),
                 original_factor_registration_sha256='parent_factor_registration',
                 input_H0_receipt_sha256='input_H0_receipt',
                 numeric_refactor_sha256='numeric_refactor',
                 output_sha256={'h0_u':'u','h0_w':'w','root_of_node':'root'})
    assert _valid_metadata(reg,manifest,witness,policy,command,receipt,parent,numeric,
                           input_h0_receipt=old) <= .9
    receipt['correction']['lower_correction_sign']='plus_s2'
    with pytest.raises(ValueError,match='correction chain differs'):
        _valid_metadata(reg,manifest,witness,policy,command,receipt,parent,numeric,
                        input_h0_receipt=old)
    receipt['correction']['lower_correction_sign']='minus_s2'
    reg['receipts']['numeric_factor']=dict(sha256='numeric_factor',path=str(out/'numeric_factor.json'))
    manifest.pop('numeric_refactor_sha256')
    manifest['numeric_factor_sha256']='numeric_factor'
    command.pop('numeric_refactor')
    command['numeric_factor']=dict(sha256='numeric_factor')
    command['roots']=dict(path=str(out/'root_of_node.npy'),sha256='root')
    receipt.pop('numeric_refactor_sha256')
    receipt['numeric_factor_sha256']='numeric_factor'
    direct=dict(schema='bodily_sheared_numeric_factor/1',
                status='factorized_resident_pending_independent_accuracy',
                pivot_exponent=13,registration_sha256='parent_factor_registration',
                iparm={'9':13},phase22={'error':0})
    old_direct=dict(schema='bodily_sheared_national/1',
                    status='H0_intervals_ready_factor_resident',
                    registration_sha256='parent_factor_registration',
                    numeric_factor_sha256='numeric_factor')
    assert _valid_metadata(reg,manifest,witness,policy,command,receipt,parent,
                           input_h0_receipt=old_direct,numeric_factor=direct) <= .9
    direct['iparm']['9']=8
    with pytest.raises(ValueError,match='direct pivot13 numeric'):
        _valid_metadata(reg,manifest,witness,policy,command,receipt,parent,
                        input_h0_receipt=old_direct,numeric_factor=direct)


def test_H8_receipts_pass_actual_projected_score_verifier(tmp_path):
    import json
    fit_sha='f'*64;code_sha='c'*64
    fit=dict(columns=8,files=[],candidate_index=2,candidate=dict(kappa=.001,lambda_H=105.))
    manifest=dict(mode='fit_h8',exact_fit_sha256=fit_sha,candidate_index=2)
    reg=dict(adopted_relative_energy_threshold=1e-8)
    paths=[]
    for j in range(8):
        pair={}
        for key in ('u','w'):
            path=tmp_path/f'{key}{j}.npy';np.save(path,np.array([j+1.,j+2.]))
            pair[key]=_bound(path)
        fit['files'].append(pair)
        item=dict(column=j,u=dict(file=pair['u']),w=dict(file=pair['w']))
        result=dict(schema='bodily_sharp_energy_candidate_certificate/1',status='accepted',
                    certifier_code_sha256=code_sha,
                    certificate=dict(absolute_H_energy_error_upper=1e-12,
                                     relative_H_energy_error_upper=1e-11,
                                     true_H_energy_normalizer_lower=1.))
        add_projection_fields(result,manifest,item,reg,lam=105.,kappa=.001)
        path=tmp_path/f'cert{j}.json';path.write_text(json.dumps(result))
        paths.append(path)
    found=verify_energy_certificates(fit,paths,threshold=1e-8,
             fit_complete_sha256=fit_sha,certifier_code_sha256=code_sha)
    assert len(found)==8
    fit['files'][3]['w']['sha256']='0'*64
    with pytest.raises(ValueError,match='lacks an exact accepted'):
        verify_energy_certificates(fit,paths,threshold=1e-8,
             fit_complete_sha256=fit_sha,certifier_code_sha256=code_sha)
