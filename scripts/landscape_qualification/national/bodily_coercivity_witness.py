"""Coefficient-level H coercivity witness for the bound float64 M/S/R.

No fitting or target access.  The observation proof treats each stored
nonnegative capture weight as exact and compares the rounded nonnegative
assembly to the PSD Gram of the corresponding affine endpoint basis.  It
does not assume that the rounded R itself is PSD.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import time

import numpy as np
import scipy.sparse as sp


_U = 2.0**-53
_MIN_SUBNORMAL = float(np.nextafter(0.0, 1.0))
_CANDIDATES = 29_583_847
_SEGMENTS = 24_851_295


def _up(x):
    return np.nextafter(x, np.inf)


def _down(x):
    return np.nextafter(x, -np.inf)


def gamma_up(operations: int) -> float:
    """Outward standard gamma_n, with n*u computed exactly for this range."""
    if not 0 <= operations < 2**53 or operations * _U >= .5:
        raise ValueError('invalid finite accumulation count')
    t = operations * _U
    return float(_up(t / _down(1.0-t)))


def row_sum_upper(matrix: sp.csr_matrix) -> np.ndarray:
    """Upper bound the exact sum of nonnegative stored row entries."""
    if np.any(matrix.data < 0) or not np.isfinite(matrix.data).all():
        raise ValueError('row-sum proof requires nonnegative finite entries')
    summed = np.asarray(matrix.sum(axis=1), dtype=np.float64).ravel()
    denominator = float(_down(1.0-gamma_up(matrix.nnz)))
    upper = _up(summed / denominator)
    if not np.isfinite(upper).all():
        raise ValueError('nonfinite row-sum bound')
    return upper


def exact_symmetric(matrix: sp.csr_matrix) -> bool:
    difference = matrix-matrix.T
    return difference.nnz == 0 or bool(np.all(difference.data == 0))


def mass_witness(matrix: sp.csr_matrix) -> tuple[np.ndarray, np.ndarray, dict]:
    """Gershgorin: M>=diag(Mii-sum_{j!=i}|Mij|)>=diag(d_lower)/3."""
    if matrix.dtype != np.float64 or not exact_symmetric(matrix):
        raise ValueError('stored mass must be exactly symmetric float64')
    row_upper = row_sum_upper(matrix)
    diag = matrix.diagonal()
    gap = _down(_down(2.0*diag) - row_upper)
    d_lower = _down(3.0*gap)
    if not np.isfinite(d_lower).all() or np.any(d_lower <= 0):
        raise ValueError('nonpositive Gershgorin mass lower bound')
    return d_lower, row_upper, {'nnz':int(matrix.nnz),
        'minimum_d_lower':float(d_lower.min()),
        'maximum_mass_row_sum_upper':float(row_upper.max()),
        'maximum_global_row_sum_gamma':gamma_up(matrix.nnz)}


def stiffness_witness(matrix: sp.csr_matrix) -> dict:
    """Prove the bound difference-form S is a nonnegative edge Laplacian."""
    if matrix.dtype != np.float64 or not np.isfinite(matrix.data).all() or not exact_symmetric(matrix):
        raise ValueError('stored stiffness must be exactly symmetric finite float64')
    positive_off = 0
    off_nnz = 0
    for lo in range(0, matrix.shape[0], 250_000):
        hi = min(matrix.shape[0], lo+250_000)
        a, b = int(matrix.indptr[lo]), int(matrix.indptr[hi])
        rows = np.repeat(np.arange(lo,hi,dtype=np.int32), np.diff(matrix.indptr[lo:hi+1]))
        off = rows != matrix.indices[a:b]
        positive_off += int(np.count_nonzero(matrix.data[a:b][off] > 0))
        off_nnz += int(off.sum())
    if positive_off:
        raise ValueError('positive stored off-diagonal prevents difference-form PSD witness')
    return {'nnz':int(matrix.nnz),'offdiagonal_stored_nnz':off_nnz,
        'positive_offdiagonal_entries':0,
        'identity':'For exact symmetric stored off-diagonals Sij<=0, the physical difference action has v.T S v=sum_{i<j}(-Sij)*(vi-vj)^2>=0. Rounded stored diagonals are not used.'}


def observation_witness(matrix: sp.csr_matrix, d_lower: np.ndarray,
                        *, lam: float, kappa: float) -> tuple[float, dict]:
    """Bound R below without asserting rounded R is PSD.

    Each ideal candidate Gram uses the *rounded stored nonnegative* endpoint
    basis and weights, but exact arithmetic thereafter.  Its 2x2 Gram is PSD.
    Every path into a stored R entry has at most candidate_count add.at terms,
    segment_count CSR coalescing terms and 32 local positive arithmetic steps.
    Adding R.nnz row-sum steps gives a global bound with ample path count.
    Nonnegative operations make the standard relative gamma bound applicable;
    the explicit subnormal term also covers gradual underflow.
    """
    if matrix.dtype != np.float64 or not exact_symmetric(matrix):
        raise ValueError('stored observation must be exactly symmetric float64')
    row_upper = row_sum_upper(matrix)
    operations = _CANDIDATES+_SEGMENTS+matrix.nnz+64
    gamma = gamma_up(operations)
    eta = float(_up(gamma/_down(1.0-gamma)))
    # Deliberately overcount every possible pair contribution per row.
    subnormal_row = 4.0*_MIN_SUBNORMAL*operations*_CANDIDATES
    eps_upper = _up(_up(eta*row_upper) + subnormal_row)
    k2 = float(_down(kappa*kappa))
    k4 = float(_down(k2*k2))
    factor = float(_down(lam*k4))
    baseline = _down(factor*_down(d_lower/3.0))
    if np.any(baseline <= 0):
        raise ValueError('coercivity baseline underflow or nonpositive mass')
    ratios = _up(eps_upper/baseline)
    worst = float(ratios.max())
    alpha = float(_down(1.0-worst))
    details = {'nnz':int(matrix.nnz),'candidate_count_upper':_CANDIDATES,
        'segment_count_upper':_SEGMENTS,'positive_arithmetic_path_operations':int(operations),
        'gamma_upper':gamma,'relative_entry_error_upper':eta,
        'underflow_row_error_upper':subnormal_row,
        'maximum_R_row_sum_upper':float(row_upper.max()),
        'maximum_negative_envelope_over_lambda_kappa4_mass_lower':worst,
        'coercivity_fraction_lower':alpha,
        'minimum_baseline_diagonal':float(baseline.min()),
        'maximum_negative_envelope_diagonal':float(eps_upper.max()),
        'identity':'R_stored >= -diag(eta*R_row_sum_upper+subnormal_row) in quadratic form; B M^-1 B >= kappa^4 M >= kappa^4 diag(d_lower)/3; hence H >= alpha*lambda*B M^-1 B if alpha>0.'}
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError(f'global gamma observation bound fails: {details}')
    return alpha, details


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):
            h.update(block)
    return h.hexdigest()


def _available() -> int:
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1])*1024
    raise RuntimeError('MemAvailable unavailable')


def run(registration: Path, output: Path) -> dict:
    reg=json.loads(registration.read_text())
    registration_sha=_sha(registration)
    if reg['schema']!='coercivity_witness_registration/1' or output.exists():
        raise ValueError('wrong registration or completed output exists')
    if _available()<reg['preflight_host_available_min_bytes']:
        raise MemoryError('host available memory below registered gate')
    source=reg['sources']
    if sum(v['bytes'] for v in source.values())*2 > reg['logical_read_forecast_bytes']:
        raise ValueError('source read forecast changed')
    for v in source.values():
        st=Path(v['path']).stat()
        if (st.st_size,st.st_mtime_ns)!=(v['bytes'],v['mtime_ns']):
            raise ValueError('registered coefficient file changed')
    started=time.monotonic()
    hashes={k:_sha(Path(v['path'])) for k,v in source.items()}
    work=output.parent
    m=sp.load_npz(source['M']['path']).tocsr()
    if m.shape!=(reg['population_nodes'],reg['population_nodes']):
        raise ValueError('mass shape differs from registered graph')
    d_lower,row_upper,mass=mass_witness(m)
    del m;gc.collect()
    np.save(work/'d_lower.npy.tmp',d_lower)
    np.save(work/'mass_row_sum_upper.npy.tmp',row_upper)
    del row_upper;gc.collect()
    s=sp.load_npz(source['S']['path']).tocsr()
    if s.shape!=(reg['population_nodes'],reg['population_nodes']):
        raise ValueError('stiffness shape differs from registered graph')
    stiffness=stiffness_witness(s)
    del s;gc.collect()
    r=sp.load_npz(source['R']['path']).tocsr()
    if r.shape!=(reg['population_nodes'],reg['population_nodes']):
        raise ValueError('observation shape differs from registered graph')
    alpha,observation=observation_witness(r,d_lower,lam=reg['lambda'],kappa=reg['kappa'])
    del r,d_lower;gc.collect()
    for name in ('d_lower','mass_row_sum_upper'):
        os.replace(work/(name+'.npy.tmp.npy'),work/(name+'.npy'))
    for v in source.values():
        st=Path(v['path']).stat()
        if (st.st_size,st.st_mtime_ns)!=(v['bytes'],v['mtime_ns']):
            raise ValueError('coefficient file changed during witness')
    if _sha(registration)!=registration_sha:
        raise ValueError('registration changed during witness')
    result={'schema':'coercivity_witness_complete/1','status':'complete',
        'alpha_lower':alpha,'coefficient_sha256':hashes,
        'registration_sha256':registration_sha,
        'mass':mass,'stiffness':stiffness,'observation':observation,
        'arrays':{name:{'path':str(work/(name+'.npy')),'bytes':(work/(name+'.npy')).stat().st_size,
                        'sha256':_sha(work/(name+'.npy'))} for name in ('d_lower','mass_row_sum_upper')},
        'logical_source_read_bytes':2*sum(v['bytes'] for v in source.values()),
        'elapsed_seconds':time.monotonic()-started,
        'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'host_available_final_bytes':_available(),
        'population_nodes':reg['population_nodes'],
        'full_training':False,'outcome_payload_read':False}
    if result['peak_rss_bytes']>reg['max_process_rss_bytes'] or _available()<reg['host_available_floor_bytes']:
        raise MemoryError('registered memory cap/floor breached')
    if sum(x['bytes'] for x in result['arrays'].values())>reg['max_output_bytes']:
        raise ValueError('registered output byte cap breached')
    output.write_text(json.dumps(result,indent=2)+'\n')
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--registration',type=Path,required=True)
    p.add_argument('--complete',type=Path,required=True)
    args=p.parse_args()
    print(json.dumps(run(args.registration,args.complete)),flush=True)


if __name__=='__main__':main()
