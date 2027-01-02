"""Bounded auxiliary B solve for the sharp mixed-residual certificate.

This computes an approximate z for Bz=r1, B=S+kappa**2 M. It does not
certify z: a separate outward-interval Bz evaluation bounds its defect.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, cg
from threadpoolctl import threadpool_limits

from .bodily_stable_chain_preconditioner import StablePhysicalChainB


def _existing_build_amg(A, seed):
    # The historical probe uses a script-local absolute import. Load its AMG
    # builder without changing that accepted source file.
    directory = str(Path(__file__).resolve().parent)
    added = directory not in sys.path
    if added:
        sys.path.insert(0, directory)
    try:
        from .bodily_chain_auxiliary_probe import build_amg
        return build_amg(A, dict(seed=seed))
    finally:
        if added:
            sys.path.remove(directory)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(8 << 20):
            digest.update(block)
    return digest.hexdigest()


def available_bytes() -> int:
    return int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                    if line.startswith('MemAvailable:'))) * 1024


def rss_bytes() -> int:
    return int(Path('/proc/self/statm').read_text().split()[1]) * os.sysconf('SC_PAGE_SIZE')


class _RunLimit(Exception):
    pass


def solve_chain_B(chain: StablePhysicalChainB, rhs: np.ndarray, cycle: LinearOperator,
                  mass_row: np.ndarray, *, kappa: float,
                  target_rtol: float = 1e-10, reduced_rtol: float = 1e-12,
                  maxiter_per_pass: int = 400, max_defect_corrections: int = 2,
                  max_seconds: float = 900., max_rss_bytes: int = 8 << 30,
                  host_floor_bytes: int = 16 << 30) -> tuple[np.ndarray, dict]:
    """Use stable Schur action and fresh *unshifted* physical B residuals.

    A reduced CG convergence flag is only a working signal. The returned
    status is reached/unmet/limited; none is a certificate of B inverse error.
    """
    b = np.asarray(rhs, np.float64)
    mass_row = np.asarray(mass_row, np.float64)
    if b.shape != (chain.n,) or not np.isfinite(b).all():
        raise ValueError('finite full-node float64 right-hand side required')
    if (not np.isfinite(kappa) or kappa <= 0 or mass_row.shape != (chain.n,) or
            not np.isfinite(mass_row).all() or np.any(mass_row <= 0) or
            not np.array_equal(chain.ground,kappa**2*mass_row)):
        raise ValueError('chain must be the unshifted physical B with positive mass')
    if cycle.shape != chain.reduced_for_amg.shape:
        raise ValueError('reduced AMG/preconditioner shape differs')
    if (not 0 < target_rtol <= 1e-10 or not 0 < reduced_rtol <= target_rtol or
            maxiter_per_pass < 1 or max_defect_corrections not in (0, 1, 2) or
            max_seconds <= 0 or max_rss_bytes <= 0 or host_floor_bytes <= 0):
        raise ValueError('invalid registered solve limits')
    start = time.monotonic()
    norm = float(np.linalg.norm(b))
    counts = []
    z = np.zeros_like(b)
    if norm == 0:
        return z, dict(status='reached',fresh_physical_relative_residual=0.,
                       passes=[],total_iterations=0,elapsed_s=0.,approximate_only=True)
    A = LinearOperator(cycle.shape, matvec=chain.reduced_action, dtype=np.float64)
    status = 'unmet'
    def check():
        if time.monotonic()-start > max_seconds:
            raise _RunLimit('runtime')
        if rss_bytes() > max_rss_bytes or available_bytes() < host_floor_bytes:
            raise _RunLimit('memory_or_host_floor')
    try:
        check()
        for index in range(max_defect_corrections+1):
            residual = b-chain.action(z)
            physical_rel = float(np.linalg.norm(residual)/norm)
            if not np.isfinite(physical_rel):
                raise FloatingPointError('nonfinite fresh physical B residual')
            if physical_rel <= target_rtol:
                status = 'reached'
                break
            condensed = chain.condense_rhs(residual)
            its = 0
            def callback(_):
                nonlocal its
                its += 1
                check()
            reduced, info = cg(A, condensed.reduced_rhs, M=cycle,
                               rtol=reduced_rtol, atol=0.,
                               maxiter=maxiter_per_pass, callback=callback)
            correction = chain.reconstruct(reduced, residual)
            if not np.isfinite(correction).all():
                raise FloatingPointError('nonfinite reconstructed B correction')
            z += correction
            fresh = b-chain.action(z)
            fresh_rel = float(np.linalg.norm(fresh)/norm)
            reduced_rel = float(np.linalg.norm(
                condensed.reduced_rhs-chain.reduced_action(reduced)) /
                max(np.linalg.norm(condensed.reduced_rhs), 1e-300))
            counts.append(dict(pass_index=index, iterations=its, scipy_info=int(info),
                               reduced_relative_residual=reduced_rel,
                               fresh_physical_relative_residual=fresh_rel,
                               elapsed_s=time.monotonic()-start))
            if not np.isfinite(fresh_rel):
                raise FloatingPointError('nonfinite corrected physical B residual')
            if fresh_rel <= target_rtol:
                status = 'reached'
                break
    except _RunLimit as exc:
        status = 'limited_'+str(exc)
    final = b-chain.action(z)
    rel = float(np.linalg.norm(final)/norm)
    return z, dict(status=status if rel > target_rtol else 'reached',
                   fresh_physical_relative_residual=rel,
                   max_absolute_residual=float(np.max(np.abs(final),initial=0.)),
                   passes=counts,total_iterations=sum(item['iterations'] for item in counts),
                   elapsed_s=time.monotonic()-start,approximate_only=True,
                   interval_Bz_still_required=True,
                   original_operator='B=S+kappa**2 M; rdiag=0, no shift')


def run_registered(registration_path: Path) -> dict:
    """One-shot national entry; never silently reuse or overwrite outputs."""
    path = Path(registration_path)
    reg = json.loads(path.read_text())
    if reg.get('schema') != 'bodily_certificate_B_solve_registration/1' or reg.get('status') != 'registered_before_run':
        raise ValueError('frozen B-solve registration required')
    out = Path(reg['output_dir'])
    if out.exists():
        raise FileExistsError('B-solve attempt already exists; no implicit retry')
    for name in ('M', 'S', 'r1'):
        bound = reg['sources'][name]
        source = Path(bound['path'])
        st = source.stat()
        if (st.st_size != bound['bytes'] or st.st_mtime_ns != bound['mtime_ns'] or
                file_sha256(source) != bound['sha256']):
            raise ValueError(f'changed bound {name}')
    if available_bytes() < reg['start_available_bytes']:
        raise MemoryError('B-solve host start gate')
    out.mkdir(parents=True, exist_ok=False)
    began = time.monotonic()
    def phase_guard():
        if (time.monotonic()-began > reg['max_seconds'] or
                rss_bytes() > reg['max_rss_bytes'] or
                available_bytes() < reg['host_floor_bytes']):
            raise MemoryError('B-solve phase resource/time guard')
    with threadpool_limits(limits=reg['cpu_threads']):
        M = sp.load_npz(reg['sources']['M']['path']).tocsr()
        S = sp.load_npz(reg['sources']['S']['path']).tocsr()
        r1 = np.load(reg['sources']['r1']['path'], mmap_mode='r', allow_pickle=False)
        phase_guard()
        n = reg['n']
        if (M.shape != (n,n) or S.shape != (n,n) or r1.shape != (n,) or
                r1.dtype != np.float64):
            raise ValueError('bound national B shapes/dtypes differ')
        mass = np.asarray(M.sum(axis=1)).ravel()
        if not np.isfinite(mass).all() or np.any(mass <= 0):
            raise ValueError('positive M rows required: StablePhysicalChainB would shift isolates')
        chain = StablePhysicalChainB(M,S,np.zeros(n,np.float64),
                                     kappa=reg['kappa'],lam=reg['lambda'])
        phase_guard()
        if not np.array_equal(chain.ground, reg['kappa']**2*mass):
            raise ValueError('unexpected B ground/shift')
        del M,S
        cycle, amg = _existing_build_amg(chain.reduced_for_amg,reg['amg_seed'])
        phase_guard()
        z, solve = solve_chain_B(chain,r1,cycle,mass,kappa=reg['kappa'],
            target_rtol=reg['target_rtol'],reduced_rtol=reg['reduced_rtol'],
            maxiter_per_pass=reg['maxiter_per_pass'],
            max_defect_corrections=reg['max_defect_corrections'],
            max_seconds=max(1e-6,reg['max_seconds']-(time.monotonic()-began)),
            max_rss_bytes=reg['max_rss_bytes'],
            host_floor_bytes=reg['host_floor_bytes'])
    for name in ('M','S','r1'):
        bound=reg['sources'][name];stat=Path(bound['path']).stat()
        if stat.st_size!=bound['bytes'] or stat.st_mtime_ns!=bound['mtime_ns']:
            raise ValueError(f'bound {name} changed during B solve')
    if not np.isfinite(z).all():
        raise FloatingPointError('nonfinite auxiliary z output')
    temp = out/'z.tmp.npy'
    np.save(temp,z,allow_pickle=False)
    os.replace(temp,out/'z.npy')
    result = dict(schema='bodily_certificate_B_solve_receipt/1',
        status=solve['status'],registration_sha256=file_sha256(path),
        z_sha256=file_sha256(out/'z.npy'),solve=solve,amg=amg,
        chain=chain.memory_count(),elapsed_s=time.monotonic()-began,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        minimum_required_interval_followup=True)
    receipt_tmp=out/'receipt.tmp.json'
    with receipt_tmp.open('x') as stream:
        stream.write(json.dumps(result,sort_keys=True,indent=2)+'\n')
        stream.flush();os.fsync(stream.fileno())
    os.replace(receipt_tmp,out/'receipt.json')
    return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--registration',required=True,type=Path)
    print(json.dumps(run_registered(parser.parse_args().registration),sort_keys=True))
