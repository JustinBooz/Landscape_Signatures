"""Bound national scalar-H energy certificate; never an accuracy-policy change.

The bound sheared solve supplies interval r1/r2 and a proved lower H-energy.
An independent B solve supplies only z; this driver evaluates fresh interval Bz
from the original M/S, then applies the sharpened analytic certificate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from decimal import Decimal
from pathlib import Path
import resource
import time

import numpy as np
import scipy.sparse as sp

try:
    from .bodily_interval_residual import bz_intervals, compile_evaluator
    from .bodily_sharp_energy_certificate import certify_sharpened_energy
    from .bodily_metric_operator import Alpha2Action
except ImportError:
    from bodily_interval_residual import bz_intervals, compile_evaluator
    from bodily_sharp_energy_certificate import certify_sharpened_energy
    from bodily_metric_operator import Alpha2Action


VECTOR_NAMES = ('r1', 'r1_error', 'r2', 'r2_error', 'z',
                'd_lower', 'mass_row_sum_upper')


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _load_bound_json(binding: dict) -> dict:
    path = Path(binding['path'])
    if path.stat().st_size != binding['bytes'] or sha256(path) != binding['sha256']:
        raise ValueError(f'changed JSON binding: {path}')
    return json.loads(path.read_text())


def _check_file(binding: dict) -> Path:
    path = Path(binding['path'])
    if path.stat().st_size != binding['bytes'] or sha256(path) != binding['sha256']:
        raise ValueError(f'changed array/coefficient binding: {path}')
    return path


def _array(binding: dict, n: int):
    path = _check_file(binding)
    a = np.load(path, mmap_mode='r', allow_pickle=False)
    if a.shape != (n,) or a.dtype != np.float64:
        raise ValueError(f'wrong vector shape/precision: {path}')
    return a


def _float_lower(decimal_text: str) -> float:
    exact = Decimal(decimal_text)
    value = float(exact)
    if Decimal.from_float(value) > exact:
        value = math.nextafter(value, -math.inf)
    if not math.isfinite(value) or value <= 0:
        raise ValueError('nonpositive finite lower bound required')
    return value


def validate_metadata(reg: dict, *, witness: dict, policy: dict,
                      shear_registration: dict, shear_receipt: dict,
                      b_registration: dict, b_receipt: dict) -> tuple[float, float]:
    """Fail closed on coefficient, source, parameter, and normalizer identities."""
    if reg.get('schema') != 'bodily_national_energy_certificate_registration/1' or reg.get('status') != 'registered_before_run':
        raise ValueError('frozen certificate registration required')
    if witness.get('status') != 'complete' or policy.get('status') != 'analytic_rescaling_complete':
        raise ValueError('incomplete coercivity witness or policy rescaling')
    if policy['source_witness_sha256'] != reg['receipts']['coercivity']['sha256']:
        raise ValueError('policy rescaling does not bind coercivity receipt')
    if policy['frozen_policy_sha256'] != reg['receipts']['frozen_first_estimator']['sha256']:
        raise ValueError('policy rescaling does not bind frozen policy')
    expected_witness = {
        'mass_lower':reg['receipts']['coercivity']['sha256'],
        'mass_row_upper':reg['receipts']['coercivity']['sha256'],
        'mass_nonnegative_symmetric':reg['receipts']['coercivity']['sha256'],
        'stiffness_psd':reg['receipts']['coercivity']['sha256'],
        'H_coercivity':reg['receipts']['frozen_candidates']['sha256'],
        'r1_evaluation_error':reg['receipts']['shear_receipt']['sha256'],
        'r2_evaluation_error':reg['receipts']['shear_receipt']['sha256'],
        'Bz_evaluation_error':reg['code_sha256']['bodily_interval_residual.cpp'],
        'approximate_H_energy_lower':reg['receipts']['shear_receipt']['sha256'],
    }
    if reg.get('coefficient_witness') != expected_witness:
        raise ValueError('coefficient and interval witness identities differ')
    if shear_registration.get('schema') != 'bodily_national_sheared_factor_registration/1' or shear_receipt.get('schema') != 'bodily_sheared_national/1':
        raise ValueError('wrong original sheared source schema')
    if shear_receipt.get('status') not in ('H0_intervals_ready_factor_resident', 'factor_released') or shear_receipt.get('registration_sha256') != reg['receipts']['shear_registration']['sha256']:
        raise ValueError('sheared interval source is incomplete or unbound')
    if b_registration.get('schema') != 'bodily_certificate_B_solve_registration/1' or b_receipt.get('schema') != 'bodily_certificate_B_solve_receipt/1':
        raise ValueError('wrong B-solve source schema')
    if b_receipt.get('registration_sha256') != reg['receipts']['B_registration']['sha256']:
        raise ValueError('B-solve registration differs')
    if not isinstance(b_receipt.get('status'), str) or not b_receipt['status']:
        raise ValueError('B-solve must have an explicit status')
    n = reg['n']; lam = reg['lambda']; kappa = reg['kappa']
    if any(int(source['n']) != n or float(source['lambda']) != lam or float(source['kappa']) != kappa
           for source in (shear_registration, b_registration)):
        raise ValueError('different national dimensions or original coefficients')
    if any(shear_receipt.get(key) != val for key, val in (('n', n), ('lambda', lam), ('kappa', kappa))):
        raise ValueError('sheared receipt parameters differ')
    for name in ('M', 'S', 'R'):
        sw = witness['coefficient_sha256'][name]
        if reg['coefficients'][name]['sha256'] != sw:
            raise ValueError(f'{name} differs from coercivity witness')
        if shear_registration['sources'][name]['path'] != reg['coefficients'][name]['path'] or shear_registration['sources'][name]['bytes'] != reg['coefficients'][name]['bytes']:
            raise ValueError(f'{name} differs from original sheared solve')
    for name in ('M', 'S'):
        if b_registration['sources'][name]['sha256'] != reg['coefficients'][name]['sha256']:
            raise ValueError(f'{name} differs from independent B solve')
    if b_registration['sources']['r1']['sha256'] != reg['vectors']['r1']['sha256'] or b_receipt['z_sha256'] != reg['vectors']['z']['sha256']:
        raise ValueError('B solve r1/z differs from certificate vectors')
    shear_dir = Path(reg['receipts']['shear_receipt']['path']).parent
    for name in ('r1', 'r1_error', 'r2', 'r2_error'):
        if Path(reg['vectors'][name]['path']) != shear_dir/(name+'.npy'):
            raise ValueError(f'{name} does not come from bound original interval source')
    if Path(reg['vectors']['z']['path']) != Path(reg['receipts']['B_receipt']['path']).parent/'z.npy':
        raise ValueError('z does not come from bound independent B solve')
    if Path(reg['diagnostic']['h0_u']['path']) != shear_dir/'h0_u.npy':
        raise ValueError('diagnostic structured u differs from bound sheared solve')
    if reg['diagnostic']['h0_rhs']['path'] != shear_registration['sources']['h0']['path']:
        raise ValueError('diagnostic RHS differs from original sheared solve')
    if Path(reg['diagnostic']['root_of_node']['path']) != shear_dir/'root_of_node.npy':
        raise ValueError('diagnostic root map differs from bound sheared solve')
    for name in ('d_lower', 'mass_row_sum_upper'):
        if reg['vectors'][name]['sha256'] != witness['arrays'][name]['sha256'] or reg['vectors'][name]['path'] != witness['arrays'][name]['path']:
            raise ValueError(f'{name} differs from coercivity witness')
    source_lower = Decimal(policy['new_lambda_kappa4_lower_decimal'])
    actual_product = Decimal.from_float(lam) * Decimal.from_float(kappa)**4
    if actual_product < source_lower:
        raise ValueError('actual lambda*kappa**4 violates frozen-policy lower bound')
    if not math.isfinite(float(shear_receipt.get('approximate_H_energy_squared_lower', math.nan))) or shear_receipt['approximate_H_energy_squared_lower'] <= 0:
        raise ValueError('missing positive proved H-energy squared normalizer')
    alpha = _float_lower(policy['shared_alpha_lower'])
    energy2 = math.nextafter(float(shear_receipt['approximate_H_energy_squared_lower']), -math.inf)
    energy_lower = math.nextafter(math.sqrt(energy2), -math.inf)
    if energy_lower <= 0:
        raise ValueError('positive H-energy lower bound underflow')
    return alpha, energy_lower


def legacy_original_H_diagnostic(M, S, R, root_of_node, u, b, *, lam: float, kappa: float):
    """Diagnostic float64 Euclidean residual; never used to admit energy bound."""
    n = len(u)
    if any(a.shape != (n,) or a.dtype != np.float64 for a in (u,b)) or root_of_node.shape != (n,):
        raise ValueError('invalid diagnostic vectors')
    if np.any(root_of_node < 0) or np.any(root_of_node >= n) or np.any(root_of_node[root_of_node] != root_of_node):
        raise ValueError('invalid root map')
    c = u[root_of_node]
    d = np.array(u,copy=True)
    d[root_of_node == np.arange(n)] = 0.0
    metric = Alpha2Action(M,S,kappa)
    action_d = metric(d,rtol=1e-13,maxiter=100)
    action = (R@c)+(R@d)+lam*((kappa**4)*(M@c)+action_d)
    residual = float(np.linalg.norm(action-b)/max(float(np.linalg.norm(b)),1e-300))
    return {'status':'computed','original_H_Euclidean_relative_residual':residual,
            'mass_solve':metric.last_mass_solve,'acceptance_role':'diagnostic_only'}


def run_registered(registration_path: Path) -> dict:
    path = Path(registration_path)
    reg = json.loads(path.read_text())
    if reg.get('schema') != 'bodily_national_energy_certificate_registration/1' or reg.get('status') != 'registered_before_run':
        raise ValueError('wrong registration')
    if Path(reg['output_dir']).exists():
        raise FileExistsError('certificate output exists; no implicit replay')
    admit = json.loads(Path(reg['admission_path']).read_text())
    if admit != {'admit': 'national_energy_certificate', 'registration_sha256': sha256(path)}:
        raise ValueError('coordinator admission differs')
    for filename,digest in reg['code_sha256'].items():
        code = Path(__file__).parent/filename
        if code.name != filename or sha256(code) != digest:
            raise ValueError(f'changed certificate code: {filename}')
    started = time.monotonic()
    docs = {name: _load_bound_json(bound) for name, bound in reg['receipts'].items()}
    witness = docs['coercivity']; policy = docs['frozen_candidates']
    alpha, energy_lower = validate_metadata(reg, witness=witness, policy=policy,
        shear_registration=docs['shear_registration'], shear_receipt=docs['shear_receipt'],
        b_registration=docs['B_registration'], b_receipt=docs['B_receipt'])
    n = int(reg['n'])
    if not 0 < n <= 2**31-1 or reg['max_rss_bytes'] <= 0:
        raise ValueError('invalid registered national resources')
    available = next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()
                     if line.startswith('MemAvailable:'))
    if available < reg['host_available_start_min_bytes']:
        raise MemoryError('registered host available gate failed')
    logical_read = (sum(v['bytes'] for v in reg['coefficients'].values())
                    + reg['coefficients']['M']['bytes'] + reg['coefficients']['S']['bytes']
                    + 2*sum(v['bytes'] for v in reg['vectors'].values())
                    + 2*sum(v['bytes'] for v in reg['diagnostic'].values())
                    + 2*sum(v['bytes'] for v in reg['receipts'].values()))
    if logical_read > reg['max_logical_source_read_bytes']:
        raise ValueError('registered source read cap exceeded')
    for name in ('M', 'S', 'R'):
        _check_file(reg['coefficients'][name])
    arrays = {name: _array(reg['vectors'][name], n) for name in VECTOR_NAMES}
    if any(not np.isfinite(a).all() for a in arrays.values()):
        raise ValueError('nonfinite bound vector')
    M = sp.load_npz(reg['coefficients']['M']['path']).tocsr()
    S = sp.load_npz(reg['coefficients']['S']['path']).tocsr()
    if any(a.shape != (n, n) or a.dtype != np.float64 or a.indptr.dtype != np.int32 or a.indices.dtype != np.int32 for a in (M,S)):
        raise ValueError('wrong original M/S shape or CSR precision')
    lib = compile_evaluator(Path(reg['output_dir']).parent/'certificate_native')
    bz, eb = bz_intervals(lib, M, S, arrays['z'], kappa=reg['kappa'], threads=reg['threads'])
    if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 > reg['max_rss_bytes']:
        raise MemoryError('registered certificate RSS cap exceeded')
    cert = certify_sharpened_energy(arrays['r1'],arrays['r2'],arrays['z'],bz,
        arrays['r1_error'],arrays['r2_error'],eb,arrays['d_lower'],arrays['mass_row_sum_upper'],
        lam=reg['lambda'],kappa=reg['kappa'],approximate_H_energy_lower=energy_lower,
        coercivity_fraction=alpha,coefficient_witness=reg['coefficient_witness'])
    # Diagnostic floor from evaluation radii alone, with no second B solve.
    zero = np.zeros(n, np.float64)
    try:
        radii_only = certify_sharpened_energy(zero,zero,zero,zero,
            arrays['r1_error'],arrays['r2_error'],eb,arrays['d_lower'],arrays['mass_row_sum_upper'],
            lam=reg['lambda'],kappa=reg['kappa'],approximate_H_energy_lower=energy_lower,
            coercivity_fraction=alpha,coefficient_witness=reg['coefficient_witness'])
        radii_diagnostic = {'status':'bounded','absolute_H_energy_error_upper':radii_only['absolute_H_energy_error_upper'],
                            'relative_H_energy_error_upper':radii_only['relative_H_energy_error_upper']}
    except ValueError as exc:
        radii_diagnostic = {'status':'normalizer_unproved','reason':str(exc)}
    del zero
    try:
        u = _array(reg['diagnostic']['h0_u'],n)
        roots = np.load(_check_file(reg['diagnostic']['root_of_node']),mmap_mode='r',allow_pickle=False)
        rhs = np.load(_check_file(reg['diagnostic']['h0_rhs']),mmap_mode='r',allow_pickle=False)
        if roots.shape != (n,) or roots.dtype != np.int32 or rhs.shape[0] != n or rhs.dtype != np.float64 or rhs.ndim != 2:
            raise ValueError('wrong legacy diagnostic root/RHS shape')
        R = sp.load_npz(reg['coefficients']['R']['path']).tocsr()
        if R.shape != (n,n) or R.dtype != np.float64:
            raise ValueError('wrong original R diagnostic source')
        legacy = legacy_original_H_diagnostic(M,S,R,roots,u,np.asarray(rhs[:,0]),
                                               lam=reg['lambda'],kappa=reg['kappa'])
    except Exception as exc:
        legacy = {'status':'diagnostic_failed','reason':type(exc).__name__+': '+str(exc),
                  'acceptance_role':'diagnostic_only'}
    out = Path(reg['output_dir']); out.mkdir(parents=True, exist_ok=False)
    np.save(out/'Bz.npy', bz, allow_pickle=False)
    np.save(out/'Bz_error.npy', eb, allow_pickle=False)
    result = {'schema':'bodily_national_energy_certificate/1','status':'certified',
        'registration_sha256':sha256(path),'prospective_threshold':reg['prospective_relative_H_energy_threshold'],
        'prospective_threshold_passed':bool(cert['relative_H_energy_error_upper'] <= reg['prospective_relative_H_energy_threshold']),
        'original_Euclidean_residual_relabelled':False,'full_training':False,
        'certificate':cert,'Bz_sha256':sha256(out/'Bz.npy'),'Bz_error_sha256':sha256(out/'Bz_error.npy'),
        'source_receipt_sha256':{k:v['sha256'] for k,v in reg['receipts'].items()},
        'coefficient_sha256':witness['coefficient_sha256'],
        'logical_source_read_upper_bytes':logical_read,
        'evaluation_radii_only_diagnostic':radii_diagnostic,
        'legacy_original_H_Euclidean_diagnostic':legacy,
        'threads':reg['threads'],'long_double_mantissa_bits':int(lib.interval_mantissa()),
        'scope':'scalar H0 certificate only; no joint H/Q or Euclidean residual acceptance',
        'elapsed_seconds':time.monotonic()-started,
        'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024}
    if result['peak_rss_bytes'] > reg['max_rss_bytes']:
        raise MemoryError('registered certificate RSS cap exceeded')
    tmp = out/'receipt.tmp.json'; tmp.write_text(json.dumps(result,indent=2)+'\n'); os.replace(tmp,out/'receipt.json')
    return result


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('registration',type=Path)
    print(json.dumps(run_registered(p.parse_args().registration)))
