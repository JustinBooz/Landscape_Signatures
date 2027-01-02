"""Tiny native-eight fit and hard certificate gate before proxy scoring."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from scripts.landscape_qualification.national.bodily_mixed_direct import DirectStructuredMixed
from scripts.landscape_qualification.national.bodily_mixed_shear import ShearedStructuredMixed
from scripts.landscape_qualification.national.bodily_sheared_inverse import FixedShearedInverse
from scripts.landscape_qualification.national.bodily_projected_candidate import (
    CERT_SCHEMA,fit_arrays,run_resident,run_score,verify_energy_certificates,
    verify_original_h_certificates,
    score_bound_chunks,_verified_corrected_numeric_factor)


def _write(path,obj):
    Path(path).write_text(json.dumps(obj)+'\n')
    return {'path':str(path),'sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest()}


def _file(path):
    return {'path':str(path),'sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest()}


def _fixture():
    n=4;M=np.zeros((n,n));S=np.zeros((n,n))
    for i,j,length in ((0,1,.5),(2,3,1.)):
        m=length/6;s=1/length
        M[i,i]+=2*m;M[j,j]+=2*m;M[i,j]+=m;M[j,i]+=m
        S[i,i]+=s;S[j,j]+=s;S[i,j]-=s;S[j,i]-=s
    R=np.diag([.2,0.,.3,0.])
    def stiffness(v):
        out=np.zeros(n)
        for i,j,length in ((0,1,.5),(2,3,1.)):
            t=(v[i]-v[j])/length;out[i]+=t;out[j]-=t
        return out
    lam=.01058368954604709;kappa=.01
    base=DirectStructuredMixed(sp.csr_matrix(M),sp.csr_matrix(S),sp.csr_matrix(R),
                               stiffness,kappa=kappa,lam=lam,factorize_now=False)
    base.M=base.M.tocsr();base.S=base.S.tocsr();base.R=base.R.tocsr()
    shear=ShearedStructuredMixed(base);d=sp.diags(shear.equilibration)
    native=splu((d@shear.K@d).tocsc(),permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0.)
    class TaggedFactor:
        def __init__(self):
            self.n=2*n;self.state='factorized';self.iparm=np.zeros(64,np.int64)
            self.iparm[9]=13;self.iparm[20]=3
            self.phase_info={22:{'error':0,'iparm_13_perturbed_pivots':0}}
        def solve(self,rhs):return native.solve(rhs)
    factor=TaggedFactor()
    inverse=FixedShearedInverse(shear,factor)
    return base,shear,factor,inverse


class ProjectedCandidateTests(unittest.TestCase):
    def test_driver_spec_import_without_sys_modules_insertion(self):
        path=Path(__file__).with_name('bodily_projected_candidate.py')
        name='_bodily_resident_successor'
        prior=sys.modules.get(name)
        # A driver invoked by its script path has this directory on sys.path.
        sys.path.insert(0,str(path.parent))
        try:
            spec=importlib.util.spec_from_file_location(name,path)
            module=importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        finally:
            sys.path.pop(0)
        self.assertIs(sys.modules.get(name),prior)
        self.assertTrue(callable(module.run_resident))

    def test_physical_rhs_transpose_unobserved_component_root(self):
        n=3;M=np.zeros((n,n));S=np.zeros((n,n))
        for i,j,length in ((0,1,.7),(1,2,1.3)):
            m=length/6;s=1/length
            M[i,i]+=2*m;M[j,j]+=2*m;M[i,j]+=m;M[j,i]+=m
            S[i,i]+=s;S[j,j]+=s;S[i,j]-=s;S[j,i]-=s
        R=np.diag([.2,.5,.3])
        base=DirectStructuredMixed(sp.csc_matrix(M),sp.csc_matrix(S),sp.csc_matrix(R),
            lambda v:S@v,kappa=.01,lam=.1,factorize_now=False)
        shear=ShearedStructuredMixed(base);d=sp.diags(shear.equilibration)
        factor=splu((d@shear.K@d).tocsc(),permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0.)
        inverse=FixedShearedInverse(shear,factor)
        nodes=np.array([1,2],np.int32)
        compact=np.arange(16,dtype=np.float64).reshape(2,8)*.013+.1
        with tempfile.TemporaryDirectory() as temp:
            result=fit_arrays(base=base,shear=shear,inverse=inverse,
                compact_rhs=compact,global_nodes=nodes,
                root_of_node=np.zeros(n,np.int32),output=temp)
            B=S+base.kappa**2*M
            H=R+base.lam*B@np.linalg.solve(M,B)
            for j,pair in enumerate(result['files']):
                u=np.load(pair['u']['path']);x=u.copy();x[1:]+=u[0]
                physical_b=np.zeros(n);physical_b[nodes]=compact[:,j]
                np.testing.assert_allclose(x,np.linalg.solve(H,physical_b),rtol=1e-10,atol=1e-10)

    def test_native_eight_fixed_outer_refinement_preserves_original_h(self):
        base,shear,factor,inverse=_fixture();n=base.n
        nodes=np.array([0,2],np.int32)
        compact=np.arange(16,dtype=np.float64).reshape(2,8)*.013+.1
        roots=np.array([0,0,2,2],np.int32)
        mass_row=np.asarray(base.M.sum(axis=1)).ravel()
        with tempfile.TemporaryDirectory() as temp:
            result=fit_arrays(base=base,shear=shear,inverse=inverse,
                compact_rhs=compact,global_nodes=nodes,root_of_node=roots,
                row_upper=mass_row,outer_corrections=2,threads=2,output=temp)
            self.assertEqual(result['factor_calls'],6)
            self.assertEqual(result['refinement_diagnostic']['lower_correction_sign'],'minus_s2')
            M=base.M.toarray();S=base.S.toarray();R=base.R.toarray()
            B=S+base.kappa**2*M;H=R+base.lam*B@np.linalg.solve(M,B)
            for j,pair in enumerate(result['files']):
                u=np.load(pair['u']['path']);x=u[roots].copy();x[[1,3]]+=u[[1,3]]
                b=np.zeros(n);b[nodes]=compact[:,j]
                self.assertLess(np.linalg.norm(H@x-b)/np.linalg.norm(b),1e-8)

    def test_direct_pivot13_factor_receipt_and_mass_witness_bound(self):
        base,shear,factor,inverse=_fixture()
        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp)
            source={k:{'path':k,'bytes':1,'mtime_ns':1} for k in ('M','S','R')}
            parent={'schema':'bodily_national_sheared_factor_registration/1',
                    'n':base.n,'kappa':base.kappa,'lambda':base.lam,
                    'numeric_pivot_exponent':13,'sources':source}
            parent_bound=_write(directory/'parent.json',parent)
            numeric={'schema':'bodily_sheared_numeric_factor/1',
                     'status':'factorized_resident_pending_independent_accuracy',
                     'registration_sha256':parent_bound['sha256'],
                     'pivot_exponent':13,'n':base.n,'kappa':base.kappa,
                     'lambda':base.lam,'source_coefficients':source,
                     'phase22':factor.phase_info[22],
                     'iparm':{str(i):int(factor.iparm[i]) for i in (3,7,9,10,12,20,38)}}
            numeric_bound=_write(directory/'numeric.json',numeric)
            h0={'schema':'bodily_sheared_national/1',
                'status':'H0_intervals_ready_factor_resident',
                'registration_sha256':parent_bound['sha256'],
                'numeric_factor_sha256':numeric_bound['sha256']}
            witness={'status':'complete','arrays':{'mass_row_sum_upper':{'sha256':'m'*64}},
                     'coefficient_sha256':{k:k*64 for k in ('M','S','R')}}
            reg={'numeric_factor':numeric_bound,
                 'parent_factor_registration':parent_bound,
                 'parent_registration_sha256':parent_bound['sha256'],
                 'input_H0_receipt':_write(directory/'h0.json',h0),
                 'coercivity_complete':_write(directory/'witness.json',witness),
                 'mass_row_upper':{'path':'mass.npy','sha256':'m'*64},
                 'coefficient_sha256':witness['coefficient_sha256']}
            got=_verified_corrected_numeric_factor(reg,base,factor,inverse)
            self.assertEqual(got['numeric_factor_sha256'],numeric_bound['sha256'])
            factor.iparm[9]=8
            with self.assertRaisesRegex(ValueError,'live direct pivot13 factor'):
                _verified_corrected_numeric_factor(reg,base,factor,inverse)

    def test_resident_fit_certificate_gate_then_original_score(self):
        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp);base,shear,factor,inverse=_fixture()
            nodes=np.array([0,2],np.int32);compact=np.arange(16,dtype=np.float64).reshape(2,8)*.01+.1
            roots=np.array([0,0,2,2],np.int32)
            for name,array in (('nodes',nodes),('compact',compact),('roots',roots)):
                np.save(directory/f'{name}.npy',array)
            policy={'schema':'national_bodily_first_estimator/1',
                    'population':{'graph_nodes':4,'selection':3},
                    'estimator':{'H_width':2048},
                    'selection':{'H_projection':{'columns':8},
                                 'candidate_inverse_kappa_metres':[10,30,100,300,1000]}}
            candidates=[{'inverse_kappa_m':d,'kappa':1/d,'lambda_H':base.lam if d==100 else float(d),
                         'lambda_Q':base.lam if d==100 else float(d)} for d in (10,30,100,300,1000)]
            inputs={'candidate_parameters':candidates}
            p=_write(directory/'policy.json',policy)
            i=_write(directory/'inputs.json',inputs)
            projection=_write(directory/'projection.json',
                              {'status':'complete','registration':{'scientific_policy_sha256':p['sha256']}})
            selection=_write(directory/'selection.json',
                             {'status':'complete','selection_rows':3,
                              'projected_fit_rhs_sha256':_file(directory/'compact.npy')['sha256']})
            moment=_write(directory/'moment.json',{'status':'complete','observed_nodes':2,
                  'output_sha256':{'global_nodes':_file(directory/'nodes.npy')['sha256']}})
            reg={'action':'fit_projected_H8','fixed_passes':2,'candidate_index':2,
                 'policy':p,'first_inputs':i,'projection_complete':projection,
                 'selection_complete':selection,'first_moment_complete':moment,
                 'compact_rhs':_file(directory/'compact.npy'),
                 'global_nodes':_file(directory/'nodes.npy'),
                 'root_of_node':_file(directory/'roots.npy'),
                 'observed_nodes':2,'parent_registration_sha256':'parent-fixture'}
            phase=factor.phase_info[22]
            ref={'status':'refactored_pending_independent_accuracy',
                 'unchanged_matrix_and_handle':True,'old_pivot_exponent':8,
                 'new_pivot_exponent':13,'new_phase22':phase}
            correction={'schema':'bodily_refactor_pivot13_resident_command/1',
                        'action':'refactor_pivot13_fresh_H0','parent_registration_sha256':'parent-fixture',
                        'n':4,'lambda':base.lam,'kappa':base.kappa,'fixed_passes':2,
                        'new_pivot_exponent':13}
            numeric={'schema':'bodily_refactor_fresh_H0/1','status':'numeric_refactored_pending_H0',
                     'refactor':ref}
            receipt={'schema':'bodily_refactor_fresh_H0/1',
                     'status':'fresh_H0_intervals_pending_independent_B_certificate',
                     'parent_registration_sha256':'parent-fixture','refactor':ref,
                     'same_K_and_symbolic_handle':True}
            for name,doc in (('correction',correction),('numeric',numeric),('receipt',receipt)):
                reg[{'correction':'corrected_factor_registration',
                     'numeric':'numeric_refactor','receipt':'corrected_factor_receipt'}[name]] = (
                         _write(directory/(name+'.json'),doc))
            fitdir=directory/'fit'
            answer=run_resident(base=base,shear=shear,factor=factor,inverse=inverse,
                                registration=reg,output=fitdir)
            manifest=json.loads(Path(answer['fit_complete']).read_text())
            fit_sha=answer['fit_complete_sha256']
            certifier_sha='a'*64
            self.assertEqual(manifest['factor_calls'],2)
            self.assertEqual(manifest['live_iparm']['9'],13)
            self.assertEqual(manifest['numeric_refactor_sha256'],reg['numeric_refactor']['sha256'])
            factor.iparm[9]=8
            with self.assertRaisesRegex(ValueError,'resident factor state/options'):
                _verified_corrected_numeric_factor(reg,base,factor,inverse)
            factor.iparm[9]=13
            (directory/'numeric.json').write_text('{}\n')
            with self.assertRaisesRegex(ValueError,'corrected numeric phase content changed'):
                _verified_corrected_numeric_factor(reg,base,factor,inverse)
            self.assertEqual(len(manifest['files']),8)
            for pair in manifest['files']:
                self.assertEqual(np.load(pair['u']['path']).shape,(4,))
                self.assertEqual(np.load(pair['w']['path']).shape,(4,))
            with self.assertRaisesRegex(ValueError,'eight certificates'):
                verify_energy_certificates(manifest,[],threshold=.01,
                    fit_complete_sha256=fit_sha,certifier_code_sha256=certifier_sha)
            # The public scoring entry point must reject before opening a
            # deliberately nonexistent selection-outcome source.
            with self.assertRaisesRegex(ValueError,'eight original-H certificates'):
                run_score({'action':'score_projected_H8','proxy_Q':0,
                    'fit_complete':_file(Path(answer['fit_complete'])),
                    'certifier_code':_file(Path(__file__).with_name('bodily_sharp_energy_certificate.py')),
                    'certificate_paths':[],'adopted_relative_energy_threshold':.01,
                    'selection_inputs_root':str(directory/'no_selection_outcomes')},
                    directory/'must_not_score')
            paths=[]
            source_binding=dict(stiffness_definition='symmetric_offdiagonal_edge_difference',
                coercivity_receipt_sha256='a'*64,M_sha256='b'*64,S_sha256='c'*64,
                R_sha256='d'*64,interval_cpp_sha256='e'*64,diagnostic_code_sha256='f'*64)
            for j,pair in enumerate(manifest['files']):
                cert={'schema':CERT_SCHEMA,'status':'accepted','projection_column':j,
                      'objective':'original_H_energy','candidate_index':2,
                      'fit_complete_sha256':fit_sha,'certifier_code_sha256':certifier_sha,
                      'kappa':base.kappa,'lambda_H':base.lam,
                      'u_sha256':pair['u']['sha256'],'w_sha256':pair['w']['sha256'],
                      'u_path':pair['u']['path'],'w_path':pair['w']['path'],
                      'adopted_relative_energy_threshold':.01,
                      'relative_H_energy_error_upper':.001,
                      'absolute_H_energy_error_upper':.0001,
                      'true_H_energy_normalizer_lower':1.}
                cert.update({key:manifest[key] for key in
                    ('parent_registration_sha256','corrected_factor_registration_sha256',
                     'numeric_refactor_sha256','corrected_factor_receipt_sha256',
                     'compact_rhs_sha256','global_nodes_sha256','root_of_node_sha256')})
                cert['source_sha256']={'u_file':pair['u']['sha256'],'w_file':pair['w']['sha256'],
                                       'rhs_file':manifest['compact_rhs_sha256']}
                cert['original_Euclidean_criterion_relabelled']=False
                cert['primary_original_H_Euclidean_1e-8_passed']=True
                cert['original_euclidean_source_binding']=source_binding
                cert['interval_sha256']={k:'1'*64 for k in ('r1','r1_error','r2','r2_error')}
                cert['original_H_Euclidean_certificate']={
                    'schema':'bodily_original_residual_from_mixed_diagnostic/1',
                    'acceptance_role':'diagnostic_only',
                    'stiffness_definition':'symmetric_offdiagonal_edge_difference',
                    'original_H_relative_Euclidean_lower':1e-9,
                    'original_H_relative_Euclidean_upper':3e-9,
                    'physical_rhs_norm_lower':1.}
                cert['legacy_original_H_Euclidean_diagnostic']={
                    'status':'computed','acceptance_role':'original_primary',
                    'original_H_Euclidean_relative_residual':2e-9,
                    'mass_solve':{'converged':True,'scipy_info':0,
                                  'requested_rtol':1e-13,'relative_residual':2e-14}}
                path=directory/f'cert_{j}.json';_write(path,cert);paths.append(path)
            bad=json.loads(paths[3].read_text());bad['w_sha256']='0'*64;_write(paths[3],bad)
            with self.assertRaisesRegex(ValueError,'projection 3'):
                verify_energy_certificates(manifest,paths,threshold=.01,
                    fit_complete_sha256=fit_sha,certifier_code_sha256=certifier_sha)
            bad['w_sha256']=manifest['files'][3]['w']['sha256'];_write(paths[3],bad)
            self.assertEqual(len(verify_energy_certificates(manifest,paths,threshold=.01,
                fit_complete_sha256=fit_sha,certifier_code_sha256=certifier_sha)),8)
            self.assertEqual(len(verify_original_h_certificates(manifest,paths,
                fit_complete_sha256=fit_sha,certifier_code_sha256=certifier_sha,
                original_euclidean_source_binding=source_binding)),8)
            failed=json.loads(paths[0].read_text());failed['status']='failed_accuracy'
            failed['relative_H_energy_error_upper']=.02;_write(paths[0],failed)
            # A failed sharp-energy bound is retained evidence; it does not
            # replace the registered original-Euclidean primary criterion.
            self.assertEqual(len(verify_original_h_certificates(manifest,paths,
                fit_complete_sha256=fit_sha,certifier_code_sha256=certifier_sha,
                original_euclidean_source_binding=source_binding)),8)
            failed['legacy_original_H_Euclidean_diagnostic']['original_H_Euclidean_relative_residual']=2e-8
            _write(paths[0],failed)
            # Legacy diagnostics cannot admit or veto the certified interval.
            self.assertEqual(len(verify_original_h_certificates(manifest,paths,
                fit_complete_sha256=fit_sha,certifier_code_sha256=certifier_sha,
                original_euclidean_source_binding=source_binding)),8)
            failed['original_H_Euclidean_certificate']['original_H_relative_Euclidean_upper']=2e-8
            _write(paths[0],failed)
            with self.assertRaisesRegex(ValueError,'projection 0'):
                verify_original_h_certificates(manifest,paths,
                    fit_complete_sha256=fit_sha,certifier_code_sha256=certifier_sha,
                    original_euclidean_source_binding=source_binding)
            ptr=np.array([0,1,2,3],np.int32)
            end_u=np.array([0,1,2],np.int32);end_v=np.array([1,0,3],np.int32)
            chunk={'candidate_ptr':ptr,'u':end_u,'v':end_v,
                   'first':np.tile([.5,.5],(3,1)).astype(np.float64),
                   'second':np.tile([1/3,1/6,1/3],(3,1)).astype(np.float64),
                   'cells':np.column_stack((np.ones(3),np.zeros((3,63)))),
                   'g':np.array([1.,2.,0.])}
            target=np.arange(24,dtype=np.float64).reshape(3,8)*.02
            weights=np.array([1.,2.,3.]);delta=np.array([True,True,False])
            def chunks():yield chunk,np.arange(3,dtype=np.int32)
            score=score_bound_chunks(fit_manifest=manifest,root_of_node=roots,
                 selection_h8=target,weight=weights,delta=delta,
                 chunks_factory=chunks,output=directory/'score')
            self.assertEqual(score['selection_rows'],3)
            got=np.load(score['per_capture_path'])
            for j,pair in enumerate(manifest['files']):
                u=np.load(pair['u']['path']);x=u[roots].copy();x[[1,3]]+=u[[1,3]]
                a=x[end_u];b=x[end_v];y=target[:,j]
                expected=y*y-y*(a+b)+(a*a+a*b+b*b)/3
                np.testing.assert_allclose(got[:,j],expected,rtol=1e-13,atol=1e-13)
                expected_mean=(expected[0]+2*expected[1])/3
                self.assertAlmostEqual(score['per_projection'][j]['weighted_mean_H_only_proxy_mse'],expected_mean)

    def test_direct_numeric_route_requires_eight_certified_original_intervals(self):
        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp)
            fit=dict(columns=8,files=[],candidate_index=4,
                candidate=dict(kappa=.001,lambda_H=105.83689546047088),
                parent_registration_sha256='1'*64,numeric_factor_sha256='2'*64,
                input_H0_receipt_sha256='3'*64,coercivity_complete_sha256='4'*64,
                mass_row_upper_sha256='5'*64,compact_rhs_sha256='6'*64,
                global_nodes_sha256='7'*64,root_of_node_sha256='8'*64)
            binding=dict(stiffness_definition='symmetric_offdiagonal_edge_difference',
                coercivity_receipt_sha256='4'*64,M_sha256='a'*64,S_sha256='b'*64,
                R_sha256='c'*64,interval_cpp_sha256='d'*64,diagnostic_code_sha256='e'*64)
            paths=[]
            for j in range(8):
                pair={}
                for key in ('u','w'):
                    p=directory/f'{key}_{j}.npy';np.save(p,np.array([float(j),float(j+1)]))
                    pair[key]=_file(p)
                fit['files'].append(pair)
                cert=dict(schema=CERT_SCHEMA,projection_column=j,objective='original_H_energy',
                    fit_complete_sha256='f'*64,certifier_code_sha256='0'*64,
                    candidate_index=4,kappa=.001,lambda_H=105.83689546047088,
                    source_sha256={'u_file':pair['u']['sha256'],'w_file':pair['w']['sha256'],
                                   'rhs_file':fit['compact_rhs_sha256']},
                    interval_sha256={k:'9'*64 for k in ('r1','r1_error','r2','r2_error')},
                    original_euclidean_source_binding=binding,
                    original_H_Euclidean_certificate=dict(
                        schema='bodily_original_residual_from_mixed_diagnostic/1',
                        acceptance_role='diagnostic_only',
                        stiffness_definition='symmetric_offdiagonal_edge_difference',
                        original_H_relative_Euclidean_lower=1e-9,
                        original_H_relative_Euclidean_upper=2e-9,
                        physical_rhs_norm_lower=.1),
                    **{'primary_original_H_Euclidean_1e-8_passed':True},
                    original_Euclidean_criterion_relabelled=False,
                    status='failed_accuracy',relative_H_energy_error_upper=.1)
                cert.update({k:fit[k] for k in fit if k.endswith('_sha256')})
                for key in ('u','w'):
                    cert[key+'_path']=pair[key]['path'];cert[key+'_sha256']=pair[key]['sha256']
                p=directory/f'cert_{j}.json';_write(p,cert);paths.append(p)
            self.assertEqual(len(verify_original_h_certificates(fit,paths,
                fit_complete_sha256='f'*64,certifier_code_sha256='0'*64,
                original_euclidean_source_binding=binding)),8)
            cert['original_euclidean_source_binding']=dict(binding,S_sha256='z'*64)
            _write(paths[-1],cert)
            with self.assertRaisesRegex(ValueError,'projection 7'):
                verify_original_h_certificates(fit,paths,fit_complete_sha256='f'*64,
                    certifier_code_sha256='0'*64,original_euclidean_source_binding=binding)

    def test_wrong_frozen_candidate_rejected_before_fit(self):
        # The resident route must never infer scale from a nearby candidate.
        from scripts.landscape_qualification.national.bodily_projected_candidate import _candidate
        policy={'schema':'national_bodily_first_estimator/1','population':{'graph_nodes':4},
                'estimator':{'H_width':2048},'selection':{'H_projection':{'columns':8},
                'candidate_inverse_kappa_metres':[10,30,100,300,1000]}}
        candidates=[{'inverse_kappa_m':d,'kappa':1/d,'lambda_H':1.,'lambda_Q':1.}
                    for d in (10,30,100,300,1000)]
        with self.assertRaisesRegex(ValueError,'live factor'):
            _candidate(policy,{'candidate_parameters':candidates},2,.01001,1.,4)


if __name__=='__main__':unittest.main()
