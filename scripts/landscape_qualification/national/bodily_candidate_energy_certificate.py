"""Bound scalar or H8 candidate error in the unchanged stored H energy.

This is an outcome-blind certificate, not a replacement for the registered
Euclidean residual or a joint H/Q accuracy claim. An exact zero auxiliary
vector is tried before building the reusable physical B chain.
"""
from __future__ import annotations

import argparse
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import time

import numpy as np
import scipy.sparse as sp
from threadpoolctl import threadpool_limits

from .bodily_interval_residual import compile_evaluator, sheared_residual_intervals, bz_intervals
from .bodily_sharp_energy_certificate import certify_sharpened_energy
from .bodily_certificate_bsolve import (available_bytes, rss_bytes, _existing_build_amg,
                                         solve_chain_B)
from .bodily_stable_chain_preconditioner import StablePhysicalChainB
from .bodily_national_energy_certificate import legacy_original_H_diagnostic
from .bodily_original_residual_from_mixed import diagnose_original_from_mixed

SCHEMA = 'bodily_candidate_energy_certificate_registration/1'
MANIFEST_SCHEMA = 'bodily_energy_candidate_manifest/1'
THRESHOLD = 1e-8


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def bound_file(binding: dict, *, hash_cache: dict | None = None) -> Path:
    path = Path(binding['path'])
    st = path.stat()
    if st.st_size != binding['bytes'] or ('mtime_ns' in binding and st.st_mtime_ns != binding['mtime_ns']):
        raise ValueError(f'changed size/time binding: {path}')
    digest = (hash_cache or {}).get(str(path))
    if digest is None:
        digest = file_sha256(path)
        if hash_cache is not None:
            hash_cache[str(path)] = digest
    if digest != binding['sha256']:
        raise ValueError(f'changed hash binding: {path}')
    return path


def bound_json(binding: dict, cache: dict) -> dict:
    return json.loads(bound_file(binding, hash_cache=cache).read_text())


def lower_float(decimal_text: str) -> float:
    exact = Decimal(decimal_text)
    x = float(exact)
    if Decimal.from_float(x) > exact:
        x = math.nextafter(x, -math.inf)
    if not math.isfinite(x) or x <= 0:
        raise ValueError('positive finite lower bound required')
    return x


def energy_lower_from_squared(squared: float) -> float:
    if not math.isfinite(squared) or squared <= 0:
        raise ValueError('missing strictly positive interval H-energy squared lower bound')
    return math.nextafter(math.sqrt(math.nextafter(squared, -math.inf)), -math.inf)


def _column(path: Path, index: int | None, rows: int) -> np.ndarray:
    a = np.load(path, mmap_mode='r', allow_pickle=False)
    if a.dtype != np.float64 or (a.ndim == 1 and (a.shape != (rows,) or index not in (None, 0))) or (
            a.ndim == 2 and (a.shape[0] != rows or index is None or not 0 <= index < a.shape[1])):
        raise ValueError(f'invalid binary64 column: {path}')
    return np.ascontiguousarray(a if a.ndim == 1 else a[:, index])


def _rhs(column: dict, n: int, cache: dict) -> np.ndarray:
    spec = column['rhs']
    source = bound_file(spec['file'], hash_cache=cache)
    if spec['mode'] == 'dense':
        return _column(source, spec.get('index'), n)
    if spec['mode'] != 'compact':
        raise ValueError('rhs must be dense or compact')
    nodes = np.load(bound_file(spec['global_nodes'], hash_cache=cache), mmap_mode='r', allow_pickle=False)
    if nodes.ndim != 1 or nodes.dtype not in (np.int32, np.int64) or (
            len(nodes) and (nodes[0] < 0 or nodes[-1] >= n or np.any(nodes[1:] <= nodes[:-1]))):
        raise ValueError('invalid sorted unique compact global nodes')
    compact = _column(source, spec.get('index'), len(nodes))
    b = np.zeros(n, np.float64)
    b[nodes] = compact
    return b


def _array_sha(a: np.ndarray) -> str:
    h = hashlib.sha256()
    for lo in range(0, len(a), 1_000_000):
        h.update(np.ascontiguousarray(a[lo:lo+1_000_000]).view(np.uint8))
    return h.hexdigest()


def _witness_map(reg: dict) -> dict:
    docs = reg['receipts']
    return dict(mass_lower=docs['coercivity']['sha256'],
                mass_row_upper=docs['coercivity']['sha256'],
                mass_nonnegative_symmetric=docs['coercivity']['sha256'],
                stiffness_psd=docs['coercivity']['sha256'],
                H_coercivity=docs['frozen_candidates']['sha256'],
                r1_evaluation_error=reg['code_sha256']['bodily_interval_residual.cpp'],
                r2_evaluation_error=reg['code_sha256']['bodily_interval_residual.cpp'],
                Bz_evaluation_error=reg['code_sha256']['bodily_interval_residual.cpp'],
                approximate_H_energy_lower=reg['code_sha256']['bodily_interval_residual.cpp'])


def add_projection_fields(result: dict, manifest: dict, item: dict,
                          reg: dict, *, lam: float, kappa: float) -> None:
    """Use the projected scorer's exact, top-level verification vocabulary."""
    if manifest['mode'] != 'fit_h8':
        return
    result.update(projection_column=int(item['column']),objective='original_H_energy',
        fit_complete_sha256=manifest['exact_fit_sha256'],
        candidate_index=manifest['candidate_index'],kappa=kappa,lambda_H=lam,
        u_path=item['u']['file']['path'],u_sha256=item['u']['file']['sha256'],
        w_path=item['w']['file']['path'],w_sha256=item['w']['file']['sha256'],
        adopted_relative_energy_threshold=reg['adopted_relative_energy_threshold'])
    if result['status'] == 'accepted':
        result.update({key:result['certificate'][key] for key in
            ('absolute_H_energy_error_upper','relative_H_energy_error_upper',
             'true_H_energy_normalizer_lower')})


def _valid_metadata(reg: dict, manifest: dict, witness: dict, policy: dict,
                    factor_registration: dict, factor_receipt: dict,
                    parent_factor_registration: dict | None = None,
                    numeric_refactor: dict | None = None,
                    fit_complete: dict | None = None,
                    input_h0_receipt: dict | None = None,
                    numeric_factor: dict | None = None) -> float:
    if reg.get('schema') != SCHEMA or reg.get('status') != 'registered_before_run':
        raise ValueError('frozen candidate registration required')
    if manifest.get('schema') != MANIFEST_SCHEMA or manifest.get('status') != 'immutable_candidate' or not manifest.get('columns'):
        raise ValueError('bound immutable fit/H0 manifest required')
    if manifest['n'] != reg['n'] or manifest['lambda'] != reg['lambda'] or manifest['kappa'] != reg['kappa']:
        raise ValueError('candidate dimensions/parameters differ')
    if witness.get('status') != 'complete' or policy.get('status') != 'analytic_rescaling_complete':
        raise ValueError('incomplete coercivity proof')
    if (policy['source_witness_sha256'] != reg['receipts']['coercivity']['sha256'] or
            policy['frozen_policy_sha256'] != reg['receipts']['frozen_policy']['sha256']):
        raise ValueError('policy/witness source mismatch')
    if Decimal.from_float(reg['lambda'])*Decimal.from_float(reg['kappa'])**4 < Decimal(policy['new_lambda_kappa4_lower_decimal']):
        raise ValueError('candidate lambda*kappa^4 below proved frozen lower bound')
    corrected_h0 = manifest.get('mode') == 'h0_corrected'
    refined_h0 = manifest.get('mode') == 'h0_interval_refined'
    corrected_factor = factor_registration.get('schema') == 'bodily_refactor_pivot13_resident_command/1'
    refined_factor = factor_registration.get('schema') == 'bodily_interval_refined_H0_command/1'
    direct_fit = (manifest.get('mode') == 'fit_h8' and
                  factor_registration.get('schema') == 'bodily_national_sheared_factor_registration/1' and
                  numeric_factor is not None)
    if refined_h0:
        direct_numeric = numeric_factor is not None
        numeric_key = 'numeric_factor' if direct_numeric else 'numeric_refactor'
        numeric_doc = numeric_factor if direct_numeric else numeric_refactor
        if (not refined_factor or parent_factor_registration is None or
                numeric_doc is None or input_h0_receipt is None or
                factor_registration.get('action') != 'refine_existing_H0_fixed_two_outer' or
                factor_registration.get('outer_corrections') != 2 or
                factor_registration.get('initial_mixed_passes') != 2 or
                factor_registration.get('inner_mixed_passes') != 2 or
                factor_receipt.get('schema') != 'bodily_interval_refined_H0/1' or
                factor_receipt.get('status') != 'pending_independent_accuracy' or
                factor_receipt.get('correction',{}).get('outer_corrections') != 2 or
                factor_receipt.get('correction',{}).get('additional_factor_calls') != 4 or
                factor_receipt.get('correction',{}).get('lower_correction_sign') != 'minus_s2' or
                factor_receipt.get('original_factor_registration_sha256') != reg['receipts']['parent_factor_registration']['sha256'] or
                factor_registration.get('parent_registration_sha256') != reg['receipts']['parent_factor_registration']['sha256'] or
                factor_receipt.get('input_H0_receipt_sha256') != reg['receipts']['input_H0_receipt']['sha256'] or
                factor_registration['input_H0_receipt']['sha256'] != reg['receipts']['input_H0_receipt']['sha256'] or
                factor_receipt.get(numeric_key+'_sha256') != reg['receipts'][numeric_key]['sha256'] or
                factor_registration[numeric_key]['sha256'] != reg['receipts'][numeric_key]['sha256'] or
                manifest.get(numeric_key+'_sha256') != reg['receipts'][numeric_key]['sha256']):
            raise ValueError('interval-refined H0 correction chain differs')
        if direct_numeric:
            if (numeric_factor.get('schema') != 'bodily_sheared_numeric_factor/1' or
                    numeric_factor.get('status') != 'factorized_resident_pending_independent_accuracy' or
                    numeric_factor.get('pivot_exponent') != 13 or
                    numeric_factor.get('registration_sha256') != reg['receipts']['parent_factor_registration']['sha256'] or
                    numeric_factor.get('iparm',{}).get('9') != 13 or
                    numeric_factor.get('phase22',{}).get('error') != 0 or
                    input_h0_receipt.get('schema') != 'bodily_sheared_national/1' or
                    input_h0_receipt.get('status') != 'H0_intervals_ready_factor_resident' or
                    input_h0_receipt.get('numeric_factor_sha256') != reg['receipts']['numeric_factor']['sha256'] or
                    input_h0_receipt.get('registration_sha256') != reg['receipts']['parent_factor_registration']['sha256']):
                raise ValueError('direct pivot13 numeric factor evidence differs')
        elif (input_h0_receipt.get('schema') != 'bodily_refactor_fresh_H0/1' or
                input_h0_receipt.get('status') != 'fresh_H0_intervals_pending_independent_B_certificate' or
                input_h0_receipt.get('refactor') != numeric_refactor.get('refactor')):
            raise ValueError('pivot13 refactor input evidence differs')
        source_factor = parent_factor_registration
        if (source_factor.get('schema') != 'bodily_national_sheared_factor_registration/1' or
                len(manifest['columns']) != 1 or manifest['columns'][0]['column'] != 0):
            raise ValueError('interval-refined H0 requires original factor and column zero')
        col=manifest['columns'][0];outdir=Path(reg['receipts']['factor_receipt']['path']).parent
        for name,spec in (('h0_u',col['u']['file']),('h0_w',col['w']['file']),
                          ('root_of_node',reg['root_of_node'])):
            if (Path(spec['path']) != outdir/(name+'.npy') or
                    spec['sha256'] != factor_receipt['output_sha256'][name]):
                raise ValueError('interval-refined H0 output vector differs')
        if (col['rhs']['mode'] != 'dense' or col['rhs'].get('index') not in (0,None) or
                factor_registration['h0_rhs']['sha256'] != col['rhs']['file']['sha256'] or
                factor_registration['h0_rhs']['path'] != col['rhs']['file']['path'] or
                factor_registration['mass_row_upper']['sha256'] != reg['witness_arrays']['mass_row_sum_upper']['sha256'] or
                factor_registration['roots']['sha256'] != (
                    input_h0_receipt['output_sha256']['root_of_node'] if not direct_numeric else
                    reg['root_of_node']['sha256']) or
                (direct_numeric and Path(factor_registration['roots']['path']) !=
                 Path(reg['receipts']['input_H0_receipt']['path']).parent/'root_of_node.npy')):
            raise ValueError('interval-refined H0 source proof differs')
    elif corrected_factor:
        if (factor_registration.get('schema') != 'bodily_refactor_pivot13_resident_command/1' or
                factor_registration.get('action') != 'refactor_pivot13_fresh_H0' or
                factor_registration.get('new_pivot_exponent') != 13 or
                factor_receipt.get('schema') != 'bodily_refactor_fresh_H0/1' or
                factor_receipt.get('status') != 'fresh_H0_intervals_pending_independent_B_certificate' or
                not factor_receipt.get('same_K_and_symbolic_handle') or
                factor_receipt.get('parent_registration_sha256') != reg['receipts']['parent_factor_registration']['sha256'] or
                factor_registration.get('parent_registration_sha256') != reg['receipts']['parent_factor_registration']['sha256'] or
                manifest.get('numeric_refactor_sha256') != reg['receipts']['numeric_refactor']['sha256']):
            raise ValueError('corrected H0 factor recipe/evidence differs')
        if parent_factor_registration is None or numeric_refactor is None:
            raise ValueError('missing bound original factor or numeric refactor evidence')
        source_factor = parent_factor_registration
        if source_factor['schema'] != 'bodily_national_sheared_factor_registration/1':
            raise ValueError('wrong original factor registration')
        if (numeric_refactor.get('schema') != 'bodily_refactor_fresh_H0/1' or
                numeric_refactor.get('status') != 'numeric_refactored_pending_H0' or
                numeric_refactor.get('refactor') != factor_receipt.get('refactor')):
            raise ValueError('corrected numeric refactor receipt differs')
        if corrected_h0:
            if len(manifest['columns']) != 1 or manifest['columns'][0]['column'] != 0:
                raise ValueError('corrected H0 requires exactly column zero')
            col = manifest['columns'][0]
            outdir = Path(reg['receipts']['factor_receipt']['path']).parent
            for name,spec in (('h0_u',col['u']),('h0_w',col['w']),('root_of_node',reg['root_of_node'])):
                file_bound = spec['file'] if name != 'root_of_node' else spec
                if (Path(file_bound['path']) != outdir/(name+'.npy') or
                        file_bound['sha256'] != factor_receipt['output_sha256'][name]):
                    raise ValueError('corrected H0 output vector differs')
            if (col['rhs']['mode'] != 'dense' or col['rhs'].get('index') not in (0,None) or
                    factor_registration['h0_rhs']['sha256'] != col['rhs']['file']['sha256'] or
                    factor_registration['h0_rhs']['path'] != col['rhs']['file']['path']):
                raise ValueError('corrected H0 must bind original dense H0 RHS')
    else:
        source_factor = factor_registration
    if not corrected_h0 and not refined_h0:
        if (manifest.get('mode') != 'fit_h8' or not manifest.get('exact_fit_sha256') or
                not (corrected_factor or direct_fit) or
                fit_complete is None or
                manifest['exact_fit_sha256'] != reg['receipts']['fit_complete']['sha256'] or
                fit_complete.get('schema') != 'bodily_projected_H8_fit/1' or
                fit_complete.get('status') != 'structured_candidate_pending_energy_certificates' or
                len(manifest['columns']) != 8 or fit_complete.get('columns') != 8 or
                sorted(c['column'] for c in manifest['columns']) != list(range(8)) or
                reg.get('adopted_relative_energy_threshold') != THRESHOLD):
            raise ValueError('bound exact-fit H8 manifest required')
        if (fit_complete['candidate']['kappa'] != reg['kappa'] or
                fit_complete['candidate']['lambda_H'] != reg['lambda'] or
                fit_complete['candidate_index'] != manifest['candidate_index']):
            raise ValueError('fit candidate parameters differ')
        if direct_fit:
            if (factor_registration.get('numeric_pivot_exponent') != 13 or
                    factor_receipt.get('schema') != 'bodily_sheared_national/1' or
                    factor_receipt.get('status') != 'H0_intervals_ready_factor_resident' or
                    factor_receipt.get('numeric_factor_sha256') != reg['receipts']['numeric_factor']['sha256'] or
                    numeric_factor.get('schema') != 'bodily_sheared_numeric_factor/1' or
                    numeric_factor.get('status') != 'factorized_resident_pending_independent_accuracy' or
                    numeric_factor.get('registration_sha256') != reg['receipts']['factor_registration']['sha256'] or
                    numeric_factor.get('pivot_exponent') != 13 or
                    numeric_factor.get('source_coefficients') !=
                      {k:factor_registration['sources'][k] for k in ('M','S','R')} or
                    numeric_factor.get('phase22',{}).get('error') != 0 or
                    manifest.get('numeric_factor_sha256') != reg['receipts']['numeric_factor']['sha256'] or
                    fit_complete.get('parent_registration_sha256') != reg['receipts']['factor_registration']['sha256'] or
                    fit_complete.get('numeric_factor_sha256') != reg['receipts']['numeric_factor']['sha256'] or
                    fit_complete.get('input_H0_receipt_sha256') != reg['receipts']['factor_receipt']['sha256'] or
                    fit_complete.get('coercivity_complete_sha256') != reg['receipts']['coercivity']['sha256'] or
                    fit_complete.get('mass_row_upper_sha256') != reg['witness_arrays']['mass_row_sum_upper']['sha256'] or
                    fit_complete.get('outer_corrections') != 2 or
                    fit_complete.get('factor_calls') != 6 or
                    fit_complete.get('refinement_diagnostic',{}).get('lower_correction_sign') != 'minus_s2' or
                    fit_complete.get('live_phase22') != numeric_factor['phase22']):
                raise ValueError('fit did not use bound direct pivot13 and fixed-two-outer factor')
        elif (fit_complete.get('parent_registration_sha256') != reg['receipts']['parent_factor_registration']['sha256'] or
              fit_complete.get('corrected_factor_registration_sha256') != reg['receipts']['factor_registration']['sha256'] or
              fit_complete.get('numeric_refactor_sha256') != reg['receipts']['numeric_refactor']['sha256'] or
              fit_complete.get('corrected_factor_receipt_sha256') != reg['receipts']['factor_receipt']['sha256'] or
              fit_complete.get('live_phase22') != numeric_refactor['refactor']['new_phase22']):
            raise ValueError('fit did not use the bound corrected numeric refactor')
        if (fit_complete.get('root_of_node_sha256') != reg['root_of_node']['sha256'] or
                fit_complete.get('factor_state') != 'factorized' or
                fit_complete.get('live_iparm',{}).get('9') != 13):
            raise ValueError('fit root or live pivot state differs')
        for j,item in enumerate(sorted(manifest['columns'],key=lambda c:c['column'])):
            pair=fit_complete['files'][j]
            if any(item[k]['file']['path'] != pair[k]['path'] or
                   item[k]['file']['sha256'] != pair[k]['sha256'] for k in ('u','w')):
                raise ValueError('fit u/w differs from exact completed fit')
            rhs=item['rhs']
            if (rhs.get('mode') != 'compact' or rhs.get('index') != j or
                    rhs['file']['sha256'] != fit_complete['compact_rhs_sha256'] or
                    rhs['global_nodes']['sha256'] != fit_complete['global_nodes_sha256']):
                raise ValueError('fit compact physical RHS differs')
    for key in ('M','S','R'):
        if reg['coefficients'][key]['sha256'] != witness['coefficient_sha256'][key]:
            raise ValueError(f'candidate {key} differs from coercivity witness')
        source = source_factor['sources'][key]
        target = reg['coefficients'][key]
        if (source['path'] != target['path'] or source['bytes'] != target['bytes'] or
                ('mtime_ns' in source and source['mtime_ns'] != target.get('mtime_ns')) or
                ('sha256' in source and source['sha256'] != target['sha256'])):
            raise ValueError(f'candidate {key} differs from corrected factor')
    if (source_factor['n'] != reg['n'] or source_factor['lambda'] != reg['lambda'] or
            source_factor['kappa'] != reg['kappa'] or
            (not corrected_factor and not refined_factor and (factor_receipt.get('registration_sha256') != reg['receipts']['factor_registration']['sha256'] or
             factor_receipt.get('status') not in ('H0_intervals_ready_factor_resident','factor_released','candidate_intervals_ready_factor_resident')))):
        raise ValueError('corrected factor recipe/receipt not bound')
    if manifest['factor_receipt_sha256'] != reg['receipts']['factor_receipt']['sha256']:
        raise ValueError('candidate not tied to corrected factor receipt')
    if not 1 <= len(manifest['columns']) <= 8 or len({c['column'] for c in manifest['columns']}) != len(manifest['columns']):
        raise ValueError('scalar/H8 columns required')
    if reg['relative_H_energy_threshold'] != THRESHOLD or reg['joint_H_Q_qualification'] is not False:
        raise ValueError('unchanged prospective scalar threshold and scope required')
    if manifest.get('mode') == 'fit_h8':
        primary=reg.get('original_euclidean',{})
        if (primary.get('stiffness_definition')!='symmetric_offdiagonal_edge_difference' or
                'Rounded stored diagonals are not used' not in
                    witness.get('stiffness',{}).get('identity','') or
                primary.get('relative_threshold')!=1e-8 or
                primary.get('mass_rtol')!=1e-13 or
                not isinstance(primary.get('mass_maxiter'),int) or
                not 1<=primary['mass_maxiter']<=1000 or
                'bodily_original_residual_from_mixed.py' not in reg.get('code_sha256',{})):
            raise ValueError('registered original Euclidean interval diagnostic required for H8')
    return lower_float(policy['shared_alpha_lower'])


def certify_one(M, S, R, roots, u, w, b, d_lower, row_upper, *, lib,
                lam: float, kappa: float, alpha: float, witness: dict,
                solve_b=None, threads: int = 8) -> tuple[dict, dict]:
    """Certify one actual stored column; solve_b is called only after zero bound fails."""
    n = len(roots)
    if any(x.shape != (n,) or x.dtype != np.float64 for x in (u,w,b,d_lower,row_upper)):
        raise ValueError('binary64 full-node vectors required')
    intervals = sheared_residual_intervals(lib,M,S,R,roots,u,w,b,row_upper,
        kappa=kappa,lam=lam,coefficient_witness=dict(stored_M_S_R_finite='bound',
        mass_nonnegative_symmetric=witness['mass_nonnegative_symmetric'],
        mass_row_upper=witness['mass_row_upper'],stiffness_psd=witness['stiffness_psd']),
        threads=threads)
    normalizer = energy_lower_from_squared(intervals['approximate_H_energy_squared_lower'])
    zero = np.zeros(n,np.float64)
    def compute(z,bz,eb):
        return certify_sharpened_energy(intervals['r1'],intervals['r2'],z,bz,
            intervals['r1_error'],intervals['r2_error'],eb,d_lower,row_upper,
            lam=lam,kappa=kappa,approximate_H_energy_lower=normalizer,
            coercivity_fraction=alpha,coefficient_witness=witness)
    zero_failure = None
    try:
        cert = compute(zero,zero,zero)
        if cert['relative_H_energy_error_upper'] <= THRESHOLD:
            return dict(status='accepted',method='analytic_z_zero',certificate=cert,
                        approximate_H_energy_squared_lower=intervals['approximate_H_energy_squared_lower'],
                        auxiliary_solve_called=False), intervals
    except ValueError as exc:
        zero_failure = str(exc)
    if solve_b is None:
        return dict(status='unresolved_requires_B_solve',method='analytic_z_zero',
                    zero_bound_failure=zero_failure,
                    zero_relative_H_energy_upper=(None if zero_failure else cert['relative_H_energy_error_upper']),
                    approximate_H_energy_squared_lower=intervals['approximate_H_energy_squared_lower'],
                    auxiliary_solve_called=False), intervals
    z, solve = solve_b(intervals['r1'])
    if z.shape != (n,) or z.dtype != np.float64 or not np.isfinite(z).all():
        raise ValueError('invalid approximate B solve vector')
    bz,eb = bz_intervals(lib,M,S,z,kappa=kappa,threads=threads)
    try:
        cert = compute(z,bz,eb)
        accepted = cert['relative_H_energy_error_upper'] <= THRESHOLD
        result = dict(status='accepted' if accepted else 'failed_accuracy',
                      method='bounded_approximate_B_inverse',certificate=cert,
                      approximate_H_energy_squared_lower=intervals['approximate_H_energy_squared_lower'],
                      auxiliary_solve_called=True,auxiliary_solve=solve,
                      zero_bound_failure=zero_failure)
    except ValueError as exc:
        result = dict(status='failed_normalizer',method='bounded_approximate_B_inverse',
                      reason=str(exc),auxiliary_solve_called=True,auxiliary_solve=solve,
                      approximate_H_energy_squared_lower=intervals['approximate_H_energy_squared_lower'])
    return result, dict(intervals, z=z, Bz=bz, Bz_error=eb)


def certify_original_euclidean_one(M, S, evidence, b, d_lower, row_upper,
                                   *, lib, lam, kappa, primary, source_binding,
                                   threads=8, resource_guard=None) -> dict:
    """Primary H8 gate from saved mixed intervals, independent of energy status."""
    if (primary.get('stiffness_definition')!='symmetric_offdiagonal_edge_difference' or
            primary.get('relative_threshold')!=1e-8 or
            source_binding.get('stiffness_definition')!=primary['stiffness_definition']):
        raise ValueError('registered physical original-Euclidean operator required')
    original=diagnose_original_from_mixed(M,S,evidence['r1'],evidence['r1_error'],
        evidence['r2'],evidence['r2_error'],b,d_lower,row_upper,
        kappa=kappa,lam=lam,interval_library=lib,
        stiffness_definition=primary['stiffness_definition'],
        mass_rtol=primary['mass_rtol'],mass_maxiter=primary['mass_maxiter'],
        threads=threads,resource_guard=resource_guard)
    upper=original['original_H_relative_Euclidean_upper']
    return dict(original_H_Euclidean_certificate=original,
        original_euclidean_source_binding=source_binding,
        **{'primary_original_H_Euclidean_1e-8_passed':bool(
            math.isfinite(upper) and upper<=primary['relative_threshold'])})


def run_registered(registration_path: Path) -> dict:
    path = Path(registration_path)
    reg = json.loads(path.read_text())
    if reg.get('schema') != SCHEMA or reg.get('status') != 'registered_before_run':
        raise ValueError('wrong registration')
    output = Path(reg['output_dir'])
    if output.exists():
        raise FileExistsError('candidate receipt exists; no implicit replay')
    admission = json.loads(Path(reg['admission_path']).read_text())
    if admission != {'admit':'candidate_energy_certificate','registration_sha256':file_sha256(path)}:
        raise ValueError('coordinator admission mismatch')
    start = time.monotonic()
    if available_bytes() < reg['host_available_start_min_bytes']:
        raise MemoryError('candidate certificate host start gate')
    cache: dict[str,str] = {}
    for name,digest in reg['code_sha256'].items():
        if file_sha256(Path(__file__).parent/name) != digest:
            raise ValueError(f'changed code: {name}')
    docs = {k:bound_json(v,cache) for k,v in reg['receipts'].items()}
    manifest = bound_json(reg['manifest'],cache)
    alpha = _valid_metadata(reg,manifest,docs['coercivity'],docs['frozen_candidates'],
                            docs['factor_registration'],docs['factor_receipt'],
                            docs.get('parent_factor_registration'),docs.get('numeric_refactor'),
                            docs.get('fit_complete'),docs.get('input_H0_receipt'),
                            docs.get('numeric_factor'))
    n = reg['n']; lam=reg['lambda']; kappa=reg['kappa']
    if n < 1 or not 1 <= reg['threads'] <= 8 or reg['max_rss_bytes'] > 24 << 30 or reg['host_available_floor_bytes'] < 16 << 30:
        raise ValueError('unregistered dimensions/physical safeguards')
    unique_sources = {v['path']:v['bytes'] for v in reg['coefficients'].values()}
    for v in list(reg['witness_arrays'].values())+[reg['root_of_node'],reg['manifest'],*reg['receipts'].values()]:
        unique_sources[v['path']] = v['bytes']
    for item in manifest['columns']:
        for key in ('u','w'):
            v=item[key]['file'];unique_sources[v['path']]=v['bytes']
        v=item['rhs']['file'];unique_sources[v['path']]=v['bytes']
        if item['rhs']['mode']=='compact':
            v=item['rhs']['global_nodes'];unique_sources[v['path']]=v['bytes']
    # One hash of each immutable source, one matrix load, plus conservative
    # per-column logical traversals by interval and certificate routines.
    logical_read_forecast = (sum(unique_sources.values())+
        sum(x['bytes'] for x in reg['coefficients'].values())+
        len(manifest['columns'])*n*8*20)
    if manifest['mode']=='fit_h8':
        # The certified Euclidean bound adds a bounded mass CG and 64
        # comparison-matrix sweeps per column. Count resident CSR traversals
        # as logical reads; compressed NPZ bytes alone understate this work.
        mass_nnz=int(docs['coercivity']['mass']['nnz'])
        stiffness_nnz=int(docs['coercivity']['stiffness']['nnz'])
        csr_mass=mass_nnz*12+(n+1)*4
        csr_stiffness=stiffness_nnz*12+(n+1)*4
        per_column=((reg['original_euclidean']['mass_maxiter']+66)*csr_mass+
                    4*csr_stiffness+100*n*8)
        logical_read_forecast+=len(manifest['columns'])*per_column
    if logical_read_forecast > reg['max_logical_source_read_bytes']:
        raise ValueError('registered logical source-read forecast exceeded')
    for k in ('M','S','R'):
        bound_file(reg['coefficients'][k],hash_cache=cache)
    for k in ('d_lower','mass_row_sum_upper'):
        if reg['witness_arrays'][k] != docs['coercivity']['arrays'][k]:
            raise ValueError('mass witness array differs')
    roots = np.load(bound_file(reg['root_of_node'],hash_cache=cache),mmap_mode='r',allow_pickle=False)
    if roots.shape != (n,) or roots.dtype != np.int32 or np.any(roots < 0) or np.any(roots >= n) or np.any(roots[roots] != roots):
        raise ValueError('invalid bound component roots')
    d = np.load(bound_file(reg['witness_arrays']['d_lower'],hash_cache=cache),mmap_mode='r')
    rows = np.load(bound_file(reg['witness_arrays']['mass_row_sum_upper'],hash_cache=cache),mmap_mode='r')
    if any(x.shape != (n,) or x.dtype != np.float64 for x in (d,rows)):
        raise ValueError('wrong mass witness vectors')
    def guard():
        if (rss_bytes() > reg['max_rss_bytes'] or available_bytes() < reg['host_available_floor_bytes'] or
                time.monotonic()-start > reg['max_seconds']):
            raise MemoryError('candidate certificate resource/time guard')
    output.mkdir(parents=True,exist_ok=False)
    with threadpool_limits(limits=reg['threads']):
        M = sp.load_npz(reg['coefficients']['M']['path']).tocsr()
        S = sp.load_npz(reg['coefficients']['S']['path']).tocsr()
        R = sp.load_npz(reg['coefficients']['R']['path']).tocsr()
        guard()
        if any(x.shape != (n,n) or x.dtype != np.float64 for x in (M,S,R)):
            raise ValueError('wrong original matrices')
        lib = compile_evaluator(output/'native')
        chain_state = {}
        def solve_b(rhs):
            if not chain_state:
                mass = np.asarray(M.sum(axis=1)).ravel()
                if not np.isfinite(mass).all() or np.any(mass <= 0):
                    raise ValueError('physical B requires positive unshifted mass rows')
                chain = StablePhysicalChainB(M,S,np.zeros(n,np.float64),kappa=kappa,lam=lam)
                if not np.array_equal(chain.ground,kappa*kappa*mass):
                    raise ValueError('physical B chain ground differs')
                cycle,amg = _existing_build_amg(chain.reduced_for_amg,reg['amg_seed'])
                chain_state.update(chain=chain,cycle=cycle,mass=mass,amg=amg)
                guard()
            z,meta = solve_chain_B(chain_state['chain'],rhs,chain_state['cycle'],chain_state['mass'],
                kappa=kappa,target_rtol=reg['B_solve']['target_rtol'],
                reduced_rtol=reg['B_solve']['reduced_rtol'],
                maxiter_per_pass=reg['B_solve']['maxiter_per_pass'],
                max_defect_corrections=reg['B_solve']['max_defect_corrections'],
                max_seconds=reg['B_solve']['max_seconds'],max_rss_bytes=reg['max_rss_bytes'],
                host_floor_bytes=reg['host_available_floor_bytes'])
            return z,meta
        witness = _witness_map(reg)
        completed=[]
        for item in manifest['columns']:
            guard()
            col=int(item['column'])
            u=_column(bound_file(item['u']['file'],hash_cache=cache),item['u'].get('index'),n)
            w=_column(bound_file(item['w']['file'],hash_cache=cache),item['w'].get('index'),n)
            b=_rhs(item,n,cache)
            result, evidence = certify_one(M,S,R,roots,u,w,b,d,rows,lib=lib,
                lam=lam,kappa=kappa,alpha=alpha,witness=witness,
                solve_b=solve_b,threads=reg['threads'])
            result.update(schema='bodily_sharp_energy_candidate_certificate/1',column=col,
                parameter_id=manifest['parameter_id'],policy_sha256=reg['receipts']['frozen_policy']['sha256'],
                exact_fit_sha256=manifest.get('exact_fit_sha256'),
                candidate_manifest_sha256=reg['manifest']['sha256'],
                factor_receipt_sha256=reg['receipts']['factor_receipt']['sha256'],
                certifier_code_sha256=reg['code_sha256']['bodily_candidate_energy_certificate.py'],
                source_sha256={'u_file':item['u']['file']['sha256'],'w_file':item['w']['file']['sha256'],
                               'rhs_file':item['rhs']['file']['sha256'],'u_column':_array_sha(u),
                               'w_column':_array_sha(w),'physical_rhs_column':_array_sha(b)},
                interval_sha256={k:_array_sha(evidence[k]) for k in ('r1','r1_error','r2','r2_error')},
                relative_H_energy_threshold=THRESHOLD,original_Euclidean_criterion_relabelled=False,
                joint_H_Q_qualification=False)
            add_projection_fields(result,manifest,item,reg,lam=lam,kappa=kappa)
            if manifest['mode'] == 'fit_h8':
                fit=docs['fit_complete']
                common=('parent_registration_sha256','compact_rhs_sha256',
                        'global_nodes_sha256','root_of_node_sha256')
                route=(('numeric_factor_sha256','input_H0_receipt_sha256',
                        'coercivity_complete_sha256','mass_row_upper_sha256')
                       if docs.get('numeric_factor') is not None else
                       ('corrected_factor_registration_sha256','numeric_refactor_sha256',
                        'corrected_factor_receipt_sha256'))
                result.update({key:fit[key] for key in common+route})
                primary=reg['original_euclidean']
                source_binding=dict(
                    stiffness_definition=primary['stiffness_definition'],
                    coercivity_receipt_sha256=reg['receipts']['coercivity']['sha256'],
                    M_sha256=reg['coefficients']['M']['sha256'],
                    S_sha256=reg['coefficients']['S']['sha256'],
                    R_sha256=reg['coefficients']['R']['sha256'],
                    interval_cpp_sha256=reg['code_sha256']['bodily_interval_residual.cpp'],
                    diagnostic_code_sha256=reg['code_sha256']['bodily_original_residual_from_mixed.py'])
                result.update(certify_original_euclidean_one(M,S,evidence,b,d,rows,lib=lib,
                    lam=lam,kappa=kappa,primary=primary,source_binding=source_binding,
                    threads=reg['threads'],resource_guard=guard))
            if manifest['mode'] in ('h0_corrected','h0_interval_refined','fit_h8'):
                try:
                    legacy = legacy_original_H_diagnostic(M,S,R,roots,u,b,lam=lam,kappa=kappa)
                    legacy['acceptance_role'] = 'diagnostic_only'
                    legacy['original_Euclidean_1e-8_passed'] = bool(
                        legacy['mass_solve']['converged'] and
                        legacy['original_H_Euclidean_relative_residual'] <= 1e-8)
                except Exception as exc:
                    legacy = dict(status='diagnostic_failed',reason=f'{type(exc).__name__}: {exc}',
                                  acceptance_role='diagnostic_only')
                result['legacy_original_H_Euclidean_diagnostic'] = legacy
                if manifest['mode'] != 'fit_h8':
                    result['primary_original_H_Euclidean_1e-8_passed'] = False
            if result['status'] != 'accepted':
                failed = output/f'column_{col}_failed';failed.mkdir()
                for k in ('r1','r1_error','r2','r2_error','z','Bz','Bz_error'):
                    if k in evidence:
                        np.save(failed/(k+'.npy'),evidence[k],allow_pickle=False)
                result['failed_intermediate_dir']=str(failed)
            tmp=output/f'column_{col}.tmp.json'
            tmp.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
            os.replace(tmp,output/f'column_{col}.json')
            completed.append({'column':col,'status':result['status'],
                'primary_original_H_Euclidean_1e-8_passed':result.get(
                    'primary_original_H_Euclidean_1e-8_passed',False),
                'receipt_sha256':file_sha256(output/f'column_{col}.json')})
            del u,w,b,evidence
            guard()
    summary=dict(schema='bodily_candidate_energy_certificate_run/1',
        status='accepted' if all(c['status']=='accepted' for c in completed) else 'failed_accuracy',
        columns=completed,registration_sha256=file_sha256(path),
        manifest_sha256=reg['manifest']['sha256'],B_chain_built=bool(chain_state),
        logical_read_forecast_bytes=logical_read_forecast,
        elapsed_seconds=time.monotonic()-start,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        full_training=False,joint_H_Q_qualification=False)
    summary['primary_original_H_Euclidean_all_passed']=bool(
        all(c['primary_original_H_Euclidean_1e-8_passed'] for c in completed))
    tmp=output/'receipt.tmp.json';tmp.write_text(json.dumps(summary,indent=2)+'\n');os.replace(tmp,output/'receipt.json')
    return summary


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('registration',type=Path)
    print(json.dumps(run_registered(parser.parse_args().registration)))
