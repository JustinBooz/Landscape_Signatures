"""Frozen first-estimator H8 proxy fit and certificate-gated selection score.

`run_resident` fits one registered candidate using the live sheared factor and
returns immediately with eight structured u/w pairs. `run_score` is a later,
separate invocation: it refuses selection-outcome reads until all eight fresh
original-H Euclidean residuals and independent mass solves pass. Sharp energy
bounds remain separately reported evidence.
This is an H-only, Q=0 proxy, not the final nationally coupled model fit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import resource
import time
from pathlib import Path

import numpy as np

if __package__:
    from .bodily_field_score import score_scalar_h_projection, weighted_score_sums
    from .bodily_selection_inputs import SelectionInputs
    from .bodily_interval_refinement import refine_columns
else:
    from bodily_field_score import score_scalar_h_projection, weighted_score_sums
    from bodily_interval_refinement import refine_columns
    SelectionInputs=None  # Scoring imports its package-only reader after certification.


WIDTH=8
CERT_SCHEMA='bodily_sharp_energy_candidate_certificate/1'


def _sha(path, tile=8<<20):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(tile),b''):digest.update(chunk)
    return digest.hexdigest()


def _json(path,max_bytes=128_000):
    path=Path(path)
    if path.stat().st_size>max_bytes:raise ValueError(f'oversized bound receipt: {path}')
    return json.loads(path.read_text())


def _write_new(path,obj):
    path=Path(path)
    if path.exists():raise FileExistsError(path)
    temp=path.with_name(path.name+'.tmp')
    with temp.open('x') as stream:
        json.dump(obj,stream,sort_keys=True,indent=2,allow_nan=False)
        stream.write('\n');stream.flush();os.fsync(stream.fileno())
    os.link(temp,path);temp.unlink()


def _bound_file(spec,label):
    if set(spec)!={'path','sha256'} or not isinstance(spec['sha256'],str) or len(spec['sha256'])!=64:
        raise ValueError(f'{label} requires exact path and SHA-256')
    path=Path(spec['path'])
    if _sha(path)!=spec['sha256']:raise ValueError(f'{label} content changed')
    return path


def _candidate(policy,inputs,index,kappa,lam,n):
    if (policy.get('schema')!='national_bodily_first_estimator/1' or
        policy['population']['graph_nodes']!=n or
        policy['estimator']['H_width']!=2048 or
        policy['selection']['H_projection']['columns']!=WIDTH or
        index not in range(5) or len(inputs['candidate_parameters'])!=5):
        raise ValueError('frozen first-estimator population or candidate grid differs')
    fixed=inputs['candidate_parameters'][index]
    lengths=policy['selection']['candidate_inverse_kappa_metres']
    if (fixed['inverse_kappa_m']!=lengths[index] or
        float(fixed['kappa'])!=float(1/lengths[index]) or
        float(fixed['kappa'])!=float(kappa) or
        float(fixed['lambda_H'])!=float(lam) or
        float(fixed['lambda_Q'])!=float(lam)):
        raise ValueError('live factor is not the indexed frozen candidate')
    return fixed


def _verified_corrected_numeric_factor(reg,base,factor,inverse):
    """Bind the live factor to the exact corrected phase-22 evidence."""
    if 'numeric_factor' in reg:
        parent=_json(_bound_file(reg['parent_factor_registration'],
                                 'direct factor registration'),16_000)
        numeric=_json(_bound_file(reg['numeric_factor'],
                                  'direct pivot13 numeric factor'),16_000)
        h0=_json(_bound_file(reg['input_H0_receipt'],
                             'immutable direct pivot13 H0 snapshot'),16_000)
        if (parent.get('schema')!='bodily_national_sheared_factor_registration/1' or
            reg['parent_registration_sha256']!=reg['parent_factor_registration']['sha256'] or
            parent.get('n')!=base.n or parent.get('kappa')!=base.kappa or
            parent.get('lambda')!=base.lam or parent.get('numeric_pivot_exponent')!=13 or
            numeric.get('schema')!='bodily_sheared_numeric_factor/1' or
            numeric.get('status')!='factorized_resident_pending_independent_accuracy' or
            numeric.get('registration_sha256')!=reg['parent_registration_sha256'] or
            numeric.get('pivot_exponent')!=13 or
            (numeric.get('n'),numeric.get('kappa'),numeric.get('lambda')) !=
              (base.n,base.kappa,base.lam) or
            numeric.get('source_coefficients') != {k:parent['sources'][k] for k in ('M','S','R')} or
            h0.get('schema')!='bodily_sheared_national/1' or
            h0.get('status')!='H0_intervals_ready_factor_resident' or
            h0.get('registration_sha256')!=reg['parent_registration_sha256'] or
            h0.get('numeric_factor_sha256')!=reg['numeric_factor']['sha256']):
            raise ValueError('direct pivot13 factor/source evidence differs')
        iparm=getattr(factor,'iparm',None)
        if (inverse.factor is not factor or getattr(factor,'state',None)!='factorized' or
            getattr(factor,'n',None)!=2*base.n or iparm is None or len(iparm)<39 or
            getattr(factor,'phase_info',{}).get(22)!=numeric.get('phase22') or
            any(int(iparm[int(j)])!=v for j,v in numeric.get('iparm',{}).items()) or
            int(iparm[9])!=13):
            raise ValueError('live direct pivot13 factor differs')
        witness=_json(_bound_file(reg['coercivity_complete'],
                                  'mass-row witness receipt'),16_000)
        if (witness.get('status')!='complete' or
            witness['arrays']['mass_row_sum_upper']['sha256']!=reg['mass_row_upper']['sha256'] or
            any(witness['coefficient_sha256'][k]!=reg['coefficient_sha256'][k] for k in ('M','S','R'))):
            raise ValueError('fixed-refinement mass/coefficient witness differs')
        return {'parent_registration_sha256':reg['parent_registration_sha256'],
                'numeric_factor_sha256':reg['numeric_factor']['sha256'],
                'input_H0_receipt_sha256':reg['input_H0_receipt']['sha256'],
                'coercivity_complete_sha256':reg['coercivity_complete']['sha256'],
                'mass_row_upper_sha256':reg['mass_row_upper']['sha256'],
                'live_phase22':numeric['phase22'],
                'live_iparm':{str(j):int(iparm[j]) for j in (3,7,9,10,12,20,38)},
                'factor_state':'factorized'}
    correction=_json(_bound_file(reg['corrected_factor_registration'],
                                 'corrected factor command'),16_000)
    numeric=_json(_bound_file(reg['numeric_refactor'],
                              'corrected numeric phase'),16_000)
    receipt=_json(_bound_file(reg['corrected_factor_receipt'],
                              'fresh corrected H0 receipt'),16_000)
    ref=numeric.get('refactor',{})
    if (correction.get('schema')!='bodily_refactor_pivot13_resident_command/1' or
        correction.get('action')!='refactor_pivot13_fresh_H0' or
        correction.get('parent_registration_sha256')!=reg['parent_registration_sha256'] or
        correction.get('n')!=base.n or correction.get('lambda')!=base.lam or
        correction.get('kappa')!=base.kappa or correction.get('fixed_passes')!=2 or
        correction.get('new_pivot_exponent')!=13 or
        numeric.get('schema')!='bodily_refactor_fresh_H0/1' or
        numeric.get('status')!='numeric_refactored_pending_H0' or
        receipt.get('schema')!='bodily_refactor_fresh_H0/1' or
        receipt.get('status')!='fresh_H0_intervals_pending_independent_B_certificate' or
        receipt.get('parent_registration_sha256')!=reg['parent_registration_sha256'] or
        receipt.get('refactor')!=ref or
        not receipt.get('same_K_and_symbolic_handle') or
        ref.get('status')!='refactored_pending_independent_accuracy' or
        not ref.get('unchanged_matrix_and_handle') or
        ref.get('old_pivot_exponent')!=8 or ref.get('new_pivot_exponent')!=13 or
        ref.get('new_phase22',{}).get('error')!=0 or
        ref.get('new_phase22',{}).get('iparm_13_perturbed_pivots')!=0):
        raise ValueError('corrected numeric factor evidence differs')
    iparm=getattr(factor,'iparm',None)
    phase=getattr(factor,'phase_info',{}).get(22)
    if (inverse.factor is not factor or getattr(factor,'state',None)!='factorized' or
        getattr(factor,'n',None)!=2*base.n or iparm is None or len(iparm)<39 or
        any(int(iparm[j])!=v for j,v in {3:0,7:0,9:13,10:0,12:0,20:3,38:0}.items()) or
        phase!=ref['new_phase22']):
        raise ValueError('resident factor state/options differ from corrected numeric evidence')
    return {'corrected_factor_registration_sha256':reg['corrected_factor_registration']['sha256'],
            'numeric_refactor_sha256':reg['numeric_refactor']['sha256'],
            'corrected_factor_receipt_sha256':reg['corrected_factor_receipt']['sha256'],
            'live_phase22':dict(phase),'live_iparm':{str(j):int(iparm[j]) for j in
                (3,7,9,10,12,20,38)},'factor_state':'factorized'}


def _save_column(path,column):
    path=Path(path)
    if path.exists():raise FileExistsError(path)
    temp=path.with_name(path.stem+'.tmp.npy')
    if temp.exists():raise FileExistsError(temp)
    np.save(temp,np.asarray(column,dtype=np.float64),allow_pickle=False)
    os.replace(temp,path)
    return {'path':str(path),'sha256':_sha(path),'bytes':path.stat().st_size}


def fit_arrays(*,base,shear,inverse,compact_rhs,global_nodes,root_of_node,
               output,passes=2,row_upper=None,outer_corrections=0,threads=8):
    """One native eight-RHS solve; caller has bound the fitting inputs."""
    start=time.monotonic();cpu_start=time.process_time()
    def snapshot():
        with open('/proc/self/statm') as stream:
            rss=int(stream.read().split()[1])*os.sysconf('SC_PAGE_SIZE')
        with open('/proc/meminfo') as stream:
            available=next(int(line.split()[1])*1024 for line in stream
                           if line.startswith('MemAvailable:'))
        return dict(wall_seconds=time.monotonic()-start,
                    process_cpu_seconds=time.process_time()-cpu_start,
                    process_rss_bytes=rss,
                    process_lifetime_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                    host_available_bytes=available)
    timing={'start':snapshot()}
    n=int(base.n);compact=np.asarray(compact_rhs);nodes=np.asarray(global_nodes)
    root=np.asarray(root_of_node)
    if (compact.dtype!=np.float64 or compact.ndim!=2 or compact.shape!=(len(nodes),WIDTH)
        or nodes.ndim!=1 or nodes.dtype.kind not in 'iu' or
        root.shape!=(n,) or root.dtype!=np.int32 or
        np.any(nodes<0) or np.any(nodes>=n) or
        (len(nodes)>1 and np.any(nodes[1:]<=nodes[:-1])) or
        np.any(root<0) or np.any(root>=n) or
        np.any(root[root]!=root) or not np.isfinite(compact).all() or
        passes!=2 or inverse.shear is not shear or inverse.factor is None or
        inverse.max_columns<WIDTH):
        raise ValueError('compact fitting RHS, roots or fixed native batch differs')
    for lo in range(0,n,1_000_000):
        hi=min(n,lo+1_000_000)
        if not np.array_equal(root[lo:hi],base.coords.roots[base.coords.labels[lo:hi]]):
            raise ValueError('root map differs from resident component coordinates')
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    if (out/'fit_complete.json').exists() or any(out.glob('h8_*_*.npy')):
        raise FileExistsError('candidate fit already exists; preserve it')
    rhs=np.zeros((n,WIDTH),np.float64)
    rhs[nodes]=compact
    # First moments are physical node loads. The sheared inverse accepts the
    # component-coordinate upper RHS T' b; transform each column exactly once
    # before passing it in. Reuse this buffer rather than keeping n x 8 copies.
    for j in range(WIDTH):
        rhs[:,j]=base.coords.transpose(rhs[:,j])
    u=np.empty((n,WIDTH),np.float64);w=np.empty((n,WIDTH),np.float64)
    residual=np.empty((2*n,WIDTH),np.float64)
    factor_rhs=np.empty((2*n,WIDTH),np.float64,order='F')
    timing['before_initial_F2']=snapshot()
    solve=inverse.solve_working(rhs,u,w,residual,factor_rhs,passes=passes)
    timing['after_initial_F2']=snapshot()
    refinement=None
    if outer_corrections:
        rows=np.asarray(row_upper)
        if (outer_corrections!=2 or rows.shape!=(n,) or rows.dtype!=np.float64 or
            not np.isfinite(rows).all() or np.any(rows<=0) or not 1<=threads<=16):
            raise ValueError('bound fixed-two-outer mass-row witness required')
        refinement=refine_columns(inverse,rhs,u,w,np.ascontiguousarray(root),rows,
            directory=out/'refinement_native',threads=threads,outer_corrections=2,
            residual_scratch=residual,factor_rhs_scratch=factor_rhs)
    timing['after_fixed_refinement']=snapshot()
    del residual,factor_rhs
    files=[]
    for j in range(WIDTH):
        files.append({'column':j,
          'u':_save_column(out/f'h8_u_{j}.npy',u[:,j]),
          'w':_save_column(out/f'h8_w_{j}.npy',w[:,j])})
    timing['after_output']=snapshot()
    return {'schema':'bodily_projected_H8_fit/1','status':'structured_candidate_pending_energy_certificates',
            'n':n,'columns':WIDTH,'fixed_passes':passes,
            'outer_corrections':outer_corrections,
            'factor_calls':solve['factor_calls']+(refinement['additional_factor_calls'] if refinement else 0),
            'solve_diagnostic':solve,'refinement_diagnostic':refinement,'files':files,
            'measured_phases':timing,
            'scratch_profile':'same residual/factor RHS reuse as production adapter',
            'interpretation':'Q=0 H-only first-estimator selection proxy; no selection outcomes read'}


def run_resident(*,base,shear,factor,inverse,registration,output):
    """Resident hook entry point; fit only, never score or touch selection outcomes."""
    reg=registration
    if (reg.get('action')!='fit_projected_H8' or reg.get('fixed_passes')!=2 or
        inverse.factor is not factor or inverse.shear is not shear or shear.base is not base):
        raise ValueError('resident factor or fixed-fit action differs')
    direct='numeric_factor' in reg
    if direct and reg.get('outer_corrections')!=2:
        raise ValueError('direct pivot13 H8 requires fixed two outer corrections')
    numeric_binding=_verified_corrected_numeric_factor(reg,base,factor,inverse)
    policy_path=_bound_file(reg['policy'],'scientific policy')
    inputs_path=_bound_file(reg['first_inputs'],'first estimator inputs')
    projection_path=_bound_file(reg['projection_complete'],'projection completion')
    selection_path=_bound_file(reg['selection_complete'],'selection input completion')
    moment_path=_bound_file(reg['first_moment_complete'],'first-moment completion')
    policy=_json(policy_path,16_000);inputs=_json(inputs_path,16_000)
    projection=_json(projection_path,16_000);selection=_json(selection_path,128_000)
    moment=_json(moment_path,16_000)
    index=int(reg['candidate_index'])
    chosen=_candidate(policy,inputs,index,base.kappa,base.lam,base.n)
    if (projection.get('status')!='complete' or
        projection['registration']['scientific_policy_sha256']!=reg['policy']['sha256'] or
        selection.get('status') not in ('complete','complete_after_targeted_recovery') or
        selection.get('selection_rows')!=policy['population']['selection'] or
        selection.get('projected_fit_rhs_sha256')!=reg['compact_rhs']['sha256'] or
        moment.get('status')!='complete' or
        moment.get('observed_nodes')!=reg['observed_nodes'] or
        moment.get('output_sha256',{}).get('global_nodes')!=reg['global_nodes']['sha256']):
        raise ValueError('completed first-estimator inputs differ')
    compact_path=_bound_file(reg['compact_rhs'],'compact projected fit RHS')
    nodes_path=_bound_file(reg['global_nodes'],'observed global node IDs')
    roots_path=_bound_file(reg['root_of_node'],'component root map')
    rows=np.load(_bound_file(reg['mass_row_upper'],'mass-row witness'),
                 mmap_mode='r',allow_pickle=False) if direct else None
    compact=np.load(compact_path,mmap_mode='r',allow_pickle=False)
    nodes=np.load(nodes_path,mmap_mode='r',allow_pickle=False)
    roots=np.load(roots_path,mmap_mode='r',allow_pickle=False)
    result=fit_arrays(base=base,shear=shear,inverse=inverse,
        compact_rhs=compact,global_nodes=nodes,root_of_node=roots,
        output=output,passes=2,row_upper=rows,
        outer_corrections=2 if direct else 0,threads=reg['threads'] if direct else 8)
    result.update(candidate_index=index,candidate=chosen,
        policy_sha256=reg['policy']['sha256'],
        first_inputs_sha256=reg['first_inputs']['sha256'],
        first_moment_complete_sha256=reg['first_moment_complete']['sha256'],
        projection_complete_sha256=reg['projection_complete']['sha256'],
        selection_complete_sha256=reg['selection_complete']['sha256'],
        compact_rhs_sha256=reg['compact_rhs']['sha256'],
        global_nodes_sha256=reg['global_nodes']['sha256'],
        root_of_node_sha256=reg['root_of_node']['sha256'],
        parent_registration_sha256=reg['parent_registration_sha256'],
        **numeric_binding)
    _write_new(Path(output)/'fit_complete.json',result)
    return {'status':result['status'],'fit_complete':str(Path(output)/'fit_complete.json'),
            'fit_complete_sha256':_sha(Path(output)/'fit_complete.json')}


def verify_energy_certificates(fit_manifest,certificate_paths,*,threshold,
                               fit_complete_sha256,certifier_code_sha256):
    """Reject before scoring unless all eight exact u/w files are certified."""
    if (not math.isfinite(float(threshold)) or not 0<float(threshold)<1 or
        len(certificate_paths)!=WIDTH or fit_manifest.get('columns')!=WIDTH or
        len(fit_manifest.get('files',[]))!=WIDTH or
        any(len(v)!=64 for v in (fit_complete_sha256,certifier_code_sha256))):
        raise ValueError('eight certificates and adopted energy threshold required')
    accepted=[]
    for j,path in enumerate(certificate_paths):
        cert=_json(path,32_000)
        pair=fit_manifest['files'][j]
        upper=cert.get('relative_H_energy_error_upper')
        absolute=cert.get('absolute_H_energy_error_upper')
        normalizer=cert.get('true_H_energy_normalizer_lower')
        if (cert.get('schema')!=CERT_SCHEMA or cert.get('status')!='accepted' or
            cert.get('projection_column')!=j or cert.get('objective')!='original_H_energy' or
            cert.get('fit_complete_sha256')!=fit_complete_sha256 or
            cert.get('certifier_code_sha256')!=certifier_code_sha256 or
            cert.get('candidate_index')!=fit_manifest['candidate_index'] or
            cert.get('kappa')!=fit_manifest['candidate']['kappa'] or
            cert.get('lambda_H')!=fit_manifest['candidate']['lambda_H'] or
            cert.get('u_sha256')!=pair['u']['sha256'] or
            cert.get('w_sha256')!=pair['w']['sha256'] or
            cert.get('u_path')!=pair['u']['path'] or cert.get('w_path')!=pair['w']['path'] or
            cert.get('adopted_relative_energy_threshold')!=threshold or
            upper is None or absolute is None or normalizer is None or
            not all(math.isfinite(float(v)) for v in (upper,absolute,normalizer)) or
            float(absolute)<0 or float(normalizer)<=0 or
            float(upper)<float(absolute)/float(normalizer) or
            float(upper)>threshold):
            raise ValueError(f'projection {j} lacks an exact accepted original-H-energy certificate')
        for key in ('u','w'):
            if _sha(pair[key]['path'])!=pair[key]['sha256']:
                raise ValueError(f'projection {j} {key} file changed after certification')
        accepted.append({'column':j,'certificate_path':str(path),
                         'certificate_sha256':_sha(path),
                         'relative_H_energy_error_upper':float(cert['relative_H_energy_error_upper'])})
    return accepted


def verify_original_h_certificates(fit_manifest,certificate_paths,*,
                                   fit_complete_sha256,certifier_code_sha256,
                                   original_euclidean_source_binding):
    """Primary certified original Euclidean gate, before selection outcomes."""
    if (len(certificate_paths)!=WIDTH or fit_manifest.get('columns')!=WIDTH or
        len(fit_manifest.get('files',[]))!=WIDTH or
        any(len(v)!=64 for v in (fit_complete_sha256,certifier_code_sha256))):
        raise ValueError('eight original-H certificates required')
    accepted=[]
    common=('parent_registration_sha256','compact_rhs_sha256',
            'global_nodes_sha256','root_of_node_sha256')
    direct='numeric_factor_sha256' in fit_manifest
    route=(('numeric_factor_sha256','input_H0_receipt_sha256',
            'coercivity_complete_sha256','mass_row_upper_sha256') if direct else
           ('corrected_factor_registration_sha256','numeric_refactor_sha256',
            'corrected_factor_receipt_sha256'))
    binding_keys=common+route
    if any(not fit_manifest.get(key) for key in binding_keys):
        raise ValueError('candidate fit lacks numeric/source bindings')
    source_keys={'stiffness_definition','coercivity_receipt_sha256','M_sha256',
                 'S_sha256','R_sha256','interval_cpp_sha256','diagnostic_code_sha256'}
    if (not isinstance(original_euclidean_source_binding,dict) or
            set(original_euclidean_source_binding)!=source_keys or
            original_euclidean_source_binding['stiffness_definition']!=
                'symmetric_offdiagonal_edge_difference' or
            any(not isinstance(original_euclidean_source_binding[k],str) or
                len(original_euclidean_source_binding[k])!=64
                for k in source_keys-{'stiffness_definition'}) or
            (direct and original_euclidean_source_binding['coercivity_receipt_sha256']!=
                fit_manifest['coercivity_complete_sha256'])):
        raise ValueError('bound physical operator/evaluator source required')
    for j,path in enumerate(certificate_paths):
        cert=_json(path,32_000);pair=fit_manifest['files'][j]
        diagnostic=cert.get('original_H_Euclidean_certificate',{})
        lower=diagnostic.get('original_H_relative_Euclidean_lower')
        upper=diagnostic.get('original_H_relative_Euclidean_upper')
        source=cert.get('source_sha256',{})
        intervals=cert.get('interval_sha256',{})
        if (cert.get('schema')!=CERT_SCHEMA or cert.get('projection_column')!=j or
            cert.get('objective')!='original_H_energy' or
            cert.get('fit_complete_sha256')!=fit_complete_sha256 or
            cert.get('certifier_code_sha256')!=certifier_code_sha256 or
            cert.get('candidate_index')!=fit_manifest['candidate_index'] or
            cert.get('kappa')!=fit_manifest['candidate']['kappa'] or
            cert.get('lambda_H')!=fit_manifest['candidate']['lambda_H'] or
            any(cert.get(key)!=fit_manifest[key] for key in binding_keys) or
            source.get('rhs_file')!=fit_manifest['compact_rhs_sha256'] or
            any(cert.get(key+'_path')!=pair[key]['path'] or
                cert.get(key+'_sha256')!=pair[key]['sha256'] or
                source.get(key+'_file')!=pair[key]['sha256'] for key in ('u','w')) or
            cert.get('original_euclidean_source_binding')!=original_euclidean_source_binding or
            diagnostic.get('schema')!='bodily_original_residual_from_mixed_diagnostic/1' or
            diagnostic.get('acceptance_role')!='diagnostic_only' or
            diagnostic.get('stiffness_definition')!=original_euclidean_source_binding['stiffness_definition'] or
            any(not isinstance(intervals.get(k),str) or len(intervals[k])!=64
                for k in ('r1','r1_error','r2','r2_error')) or
            lower is None or upper is None or
            not all(math.isfinite(float(v)) for v in (lower,upper)) or
            float(lower)<0 or float(lower)>float(upper) or float(upper)>1e-8 or
            not math.isfinite(float(diagnostic.get('physical_rhs_norm_lower',float('nan')))) or
            float(diagnostic.get('physical_rhs_norm_lower',0))<=0 or
            cert.get('primary_original_H_Euclidean_1e-8_passed') is not True or
            cert.get('original_Euclidean_criterion_relabelled') is not False):
            raise ValueError(f'projection {j} lacks an exact accepted original-H Euclidean certificate')
        for key in ('u','w'):
            if _sha(pair[key]['path'])!=pair[key]['sha256']:
                raise ValueError(f'projection {j} {key} file changed after certification')
        accepted.append({'column':j,'certificate_path':str(path),
                         'certificate_sha256':_sha(path),
                         'original_H_Euclidean_relative_upper':float(upper),
                         'original_H_Euclidean_relative_lower':float(lower),
                         'legacy_original_H_Euclidean_diagnostic':cert.get('legacy_original_H_Euclidean_diagnostic'),
                         'sharp_energy_status':cert.get('status'),
                         'relative_H_energy_error_upper':cert.get('relative_H_energy_error_upper')})
    return accepted


def score_bound_chunks(*,fit_manifest,root_of_node,selection_h8,weight,delta,
                       chunks_factory,output):
    """Score all original selection rows once per projection after certification."""
    n=fit_manifest['n'];root=np.asarray(root_of_node)
    targets=np.asarray(selection_h8);weights=np.asarray(weight);deltas=np.asarray(delta)
    rows=len(weights)
    if (root.shape!=(n,) or root.dtype!=np.int32 or
        targets.shape!=(rows,WIDTH) or targets.dtype!=np.float64 or
        weights.shape!=(rows,) or weights.dtype!=np.float64 or
        deltas.shape!=(rows,) or deltas.dtype not in (np.dtype('bool'),np.dtype('float64')) or
        not np.isfinite(targets).all() or not np.isfinite(weights).all() or
        np.any(weights<0)):
        raise ValueError('original selection population or precision differs')
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    loss_path=output/'per_capture_H8_proxy_mse.npy'
    if loss_path.exists() or (output/'score_complete.json').exists():
        raise FileExistsError('selection score output already exists')
    losses=np.lib.format.open_memmap(loss_path,mode='w+',dtype=np.float64,shape=(rows,WIDTH))
    per=[]
    for j in range(WIDTH):
        pair=fit_manifest['files'][j]
        u=np.load(pair['u']['path'],mmap_mode='r',allow_pickle=False)
        if u.shape!=(n,) or u.dtype!=np.float64:raise ValueError('structured H column differs')
        x=np.empty(n,np.float64)
        for lo in range(0,n,250_000):
            hi=min(n,lo+250_000);ids=np.arange(lo,hi)
            x[lo:hi]=u[root[lo:hi]]
            mask=ids!=root[lo:hi]
            x[lo:hi][mask]+=u[lo:hi][mask]
        seen=np.zeros(rows,bool);total=0.;mass=0.;captures=0
        for chunk,ids in chunks_factory():
            ids=np.asarray(ids)
            if (ids.dtype.kind not in 'iu' or np.any(ids<0) or np.any(ids>=rows) or
                np.any(seen[ids]) or len(np.unique(ids))!=len(ids)):
                raise ValueError('duplicate/out-of-range selection rows')
            expected_g=np.asarray(weights[ids])*np.asarray(deltas[ids],np.float64)
            chunk_g=chunk.get('g') if isinstance(chunk,dict) else getattr(chunk,'g',None)
            if chunk_g is not None and not np.array_equal(np.asarray(chunk_g),expected_g):
                raise ValueError('attachment chunk changed original weight*delta')
            seen[ids]=True
            score=score_scalar_h_projection(chunk,x,np.asarray(targets[ids,j]))
            losses[ids,j]=score['expected_loss']
            sums=weighted_score_sums(score['expected_loss'],
                                     np.asarray(weights[ids]),np.asarray(deltas[ids],np.float64))
            total+=sums['weighted_loss_sum'];mass+=sums['weight_sum'];captures+=len(ids)
        if captures!=rows or not seen.all() or not np.isfinite(total+mass) or mass<=0:
            raise ValueError('incomplete or zero-mass original selection score')
        per.append({'column':j,'weighted_loss_sum':total,'original_weight_delta_sum':mass,
                    'weighted_mean_H_only_proxy_mse':total/mass,'captures':captures})
    losses.flush();del losses
    return {'schema':'bodily_projected_H8_selection_score/1',
            'status':'complete_H_only_proxy_Q_zero','selection_rows':rows,
            'per_projection':per,'pooled_weighted_mean_H_only_proxy_mse':
                sum(r['weighted_loss_sum'] for r in per)/sum(r['original_weight_delta_sum'] for r in per),
            'per_capture_path':str(loss_path),'per_capture_sha256':_sha(loss_path),
            'interpretation':'H-only surrogate; omitted projected within-capture variance constant across candidates'}


def run_score(registration,output):
    """Independent post-certificate stage; never requires a resident factor."""
    reg=registration
    if reg.get('action')!='score_projected_H8' or reg.get('proxy_Q')!=0:
        raise ValueError('only frozen H8/Q=0 proxy scoring admitted')
    fit_path=_bound_file(reg['fit_complete'],'candidate fit manifest')
    manifest=_json(fit_path,64_000)
    if manifest.get('status')!='structured_candidate_pending_energy_certificates':
        raise ValueError('completed structured H8 candidate required')
    _bound_file(reg['certifier_code'],'independent certifier code')
    if len(reg.get('certificate_paths',()))!=WIDTH:
        raise ValueError('eight original-H certificates required')
    operator=reg['original_euclidean_operator']
    if (set(operator)!={'stiffness_definition','coercivity_receipt',
                       'diagnostic_code','interval_cpp'} or
            operator['stiffness_definition']!='symmetric_offdiagonal_edge_difference'):
        raise ValueError('frozen physical stiffness definition required')
    witness=_json(_bound_file(operator['coercivity_receipt'],'coercivity witness'),16_000)
    _bound_file(operator['diagnostic_code'],'original Euclidean evaluator code')
    _bound_file(operator['interval_cpp'],'interval evaluator code')
    coeff=witness.get('coefficient_sha256',{})
    if (witness.get('status')!='complete' or
            any(not isinstance(coeff.get(k),str) or len(coeff[k])!=64
                for k in ('M','S','R')) or
            'Rounded stored diagonals are not used' not in
                witness.get('stiffness',{}).get('identity','')):
        raise ValueError('physical edge-difference witness differs')
    source_binding=dict(stiffness_definition=operator['stiffness_definition'],
        coercivity_receipt_sha256=operator['coercivity_receipt']['sha256'],
        M_sha256=coeff['M'],S_sha256=coeff['S'],R_sha256=coeff['R'],
        diagnostic_code_sha256=operator['diagnostic_code']['sha256'],
        interval_cpp_sha256=operator['interval_cpp']['sha256'])
    certs=verify_original_h_certificates(manifest,reg['certificate_paths'],
        fit_complete_sha256=reg['fit_complete']['sha256'],
        certifier_code_sha256=reg['certifier_code']['sha256'],
        original_euclidean_source_binding=source_binding)
    # First protected selection-outcome read occurs only after certs pass.
    if SelectionInputs is None:
        raise RuntimeError('score stage must be invoked as a repository package')
    if _sha(Path(reg['selection_inputs_root'])/'complete.json')!=manifest['selection_complete_sha256']:
        raise ValueError('selection input completion changed since candidate fit')
    if reg['projection_complete']['sha256']!=manifest['projection_complete_sha256'] or reg['root_of_node']['sha256']!=manifest['root_of_node_sha256']:
        raise ValueError('projection or root-map binding differs from candidate fit')
    select=SelectionInputs(root=reg['selection_inputs_root'])
    projection=_json(_bound_file(reg['projection_complete'],'projection complete'),16_000)
    path=Path(projection['populations']['selection']['output'])
    if _sha(path)!=projection['populations']['selection']['file_sha256']:
        raise ValueError('projected selection H8 changed')
    roots_path=_bound_file(reg['root_of_node'],'component root map')
    result=score_bound_chunks(fit_manifest=manifest,
       root_of_node=np.load(roots_path,mmap_mode='r',allow_pickle=False),
       selection_h8=np.load(path,mmap_mode='r',allow_pickle=False),
       weight=select.weight,delta=select.delta,
       chunks_factory=select.chunks_factory,output=output)
    result.update(candidate_fit_sha256=reg['fit_complete']['sha256'],
                  accepted_certificates=certs,
                  projection_complete_sha256=reg['projection_complete']['sha256'])
    _write_new(Path(output)/'score_complete.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('score',))
    parser.add_argument('registration')
    parser.add_argument('output')
    args=parser.parse_args()
    print(json.dumps(run_score(_json(args.registration,64_000),args.output),
                     sort_keys=True,indent=2))
