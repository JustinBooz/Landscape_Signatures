"""Registered national diagnostic of chain-condensed auxiliary B; never fits H.

The physical difference-form operator owns residual checks. An assembled
reduced CSR supplies only an approximate AMG cycle. All original nodes are
reconstructed. A failed residual remains a failed check, including when the
reduced CG recurrence reports convergence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import resource
import time

import numpy as np
import pyamg
import scipy.sparse as sp
from scipy.sparse import csgraph
from scipy.sparse.linalg import LinearOperator, cg
from threadpoolctl import threadpool_limits

from bodily_stable_chain_preconditioner import StablePhysicalChainB


def write(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2) + '\n')
    tmp.replace(path)


def available_bytes():
    return int(next(s.split()[1] for s in Path('/proc/meminfo').read_text().splitlines()
                    if s.startswith('MemAvailable:'))) * 1024


class ReachedTarget(Exception):
    def __init__(self, x, reason):
        self.x, self.reason = x.copy(), reason


def build_amg(A, reg):
    t = time.monotonic()
    np.random.seed(reg['seed'])
    ml = pyamg.smoothed_aggregation_solver(
        A, B=np.ones((A.shape[0], 1)), symmetry='hermitian',
        max_levels=16, max_coarse=15000, keep=False,
        presmoother=('gauss_seidel', {'sweep': 'forward'}),
        postsmoother=('gauss_seidel', {'sweep': 'backward'}),
        coarse_solver='splu')
    nnz = [int(level.A.nnz) for level in ml.levels]
    coarse = ml.levels[-1].A.tocsr()
    _, labels = csgraph.connected_components(coarse, directed=False)
    sizes = np.bincount(labels).astype(np.int64)
    result = dict(build_seconds=time.monotonic() - t, levels=len(nnz),
                  level_nnz=nnz, operator_complexity=sum(nnz)/nnz[0],
                  coarse_nnz=int(coarse.nnz),
                  coarse_largest_component=int(sizes.max()),
                  coarse_dense_fill_forecast_bytes=int(16 * (sizes @ sizes)))
    if (result['operator_complexity'] > 5 or coarse.nnz > 2_000_000 or
            sizes.max() > 4096 or result['coarse_dense_fill_forecast_bytes'] > 1_000_000_000):
        raise MemoryError(f'reduced AMG coarse/fill guard: {result}')
    return ml.aspreconditioner(cycle='V'), result


def solve_stage(chain, cycle, original_csr, rhs, name, reg, report, output):
    t = time.monotonic()
    b = np.asarray(rhs, np.float64)
    norm = max(float(np.linalg.norm(b)), 1e-300)
    condensed = chain.condense_rhs(b)
    rec = dict(name=name, rhs_norm=norm, status='running', iterations=0,
               condense_seconds=time.monotonic()-t, target_hits={}, checkpoints=[])
    report['stages'].append(rec)
    write(output/'receipt.json', report)
    A = LinearOperator(chain.reduced_for_amg.shape, matvec=chain.reduced_action, dtype=np.float64)

    def measure(xr):
        x = chain.reconstruct(xr, b)
        r = b-chain.action(x)
        rel = float(np.linalg.norm(r)/norm)
        if not np.isfinite(rel):
            raise FloatingPointError('nonfinite physical residual')
        return x, r, rel

    def callback(xr):
        rec['iterations'] += 1
        if rec['iterations'] == 1 or rec['iterations'] % 5 == 0:
            x, _, rel = measure(xr)
            item = dict(iteration=rec['iterations'], physical_relative_residual=rel,
                        elapsed_s=time.monotonic()-t)
            for tol in [1e-3, 1e-6, 1e-8]:
                if rel <= tol and str(tol) not in rec['target_hits']:
                    rec['target_hits'][str(tol)] = item.copy()
            rec['checkpoints'].append(item)
            # One replaceable diagnostic checkpoint; no duplicated field bank.
            path = output/'latest_diagnostic_iterate.npy'
            tmp = output/'latest_diagnostic_iterate.tmp.npy'
            np.save(tmp, x, allow_pickle=False); tmp.replace(path)
            report['elapsed_s'] = time.monotonic()-report['_monotonic_start']
            write(output/'receipt.json', report)
            print(json.dumps(dict(stage=name, **item)), flush=True)
            if rel <= reg['target_rtol']:
                raise ReachedTarget(xr, 'fresh_physical_target')
            if (output/'STOP').exists() or available_bytes() < reg['minimum_headroom_bytes']:
                raise ReachedTarget(xr, 'cooperative_resource_stop')

    try:
        xr, info = cg(A, condensed.reduced_rhs, M=cycle, rtol=1e-12, atol=0,
                      maxiter=reg['maxiter_per_stage'], callback=callback)
    except ReachedTarget as done:
        xr, info = done.x, done.reason
    x, residual, rel = measure(xr)
    reduced_res = np.linalg.norm(condensed.reduced_rhs-chain.reduced_action(xr))
    reduced_res /= max(np.linalg.norm(condensed.reduced_rhs), 1e-300)
    csr_res = float(np.linalg.norm(b-original_csr@x)/norm)
    row_offdiag_abs = np.asarray(abs(chain.W).sum(axis=1)).ravel()
    physical_diagonal = np.asarray(chain.W.sum(axis=1)).ravel()+chain.ground
    infinity_norm = np.max(abs(physical_diagonal)+row_offdiag_abs)
    backward = np.max(abs(residual))/(infinity_norm*np.max(abs(x))+np.max(abs(b)))
    rec.update(status='target_met' if rel <= reg['target_rtol'] else 'target_not_met',
               scipy_info=info, physical_relative_residual=rel,
               supplied_CSR_relative_residual=csr_res,
               reduced_physical_relative_residual=float(reduced_res),
               normwise_infinity_backward_error=float(backward),
               stage_seconds=time.monotonic()-t,
               peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    for tol in [1e-3, 1e-6, 1e-8]:
        if rel <= tol and str(tol) not in rec['target_hits']:
            rec['target_hits'][str(tol)] = dict(iteration=rec['iterations'],
                physical_relative_residual=rel, elapsed_s=time.monotonic()-t)
    np.save(output/(name+'.npy'), x, allow_pickle=False)
    write(output/'receipt.json', report)
    return x, rec


def main():
    p = argparse.ArgumentParser(); p.add_argument('--registration', type=Path, required=True)
    reg = json.loads(p.parse_args().registration.read_text())
    if reg['status'] != 'registered_before_run':
        raise RuntimeError('registration missing')
    if not (np.isfinite(reg['kappa']) and reg['kappa'] > 0 and
            np.isfinite(reg['lambda']) and reg['lambda'] > 0):
        raise ValueError('invalid registered numerical parameters')
    out = Path(reg['output']); out.mkdir(parents=True, exist_ok=True)
    if (out/'receipt.json').exists():
        raise RuntimeError('attempt already exists; no implicit repeat')
    for name, binding in reg['sources'].items():
        source = Path(binding['path'])
        if source.stat().st_size != binding['bytes']:
            raise RuntimeError(f'changed source size {name}')
        if binding.get('sha256') and hashlib.sha256(source.read_bytes()).hexdigest() != binding['sha256']:
            raise RuntimeError(f'changed source hash {name}')
    if available_bytes() < reg['minimum_available_bytes']:
        raise MemoryError('host admission failed')
    t = time.monotonic()
    report = dict(schema='bodily_chain_auxiliary_probe/1', status='running',
                  _monotonic_start=t, stages=[], cases=[], full_H_solve=False,
                  full_training=False, protected_outcome_reads=0,
                  auxiliary_representation='physical grounding and symmetric conductances',
                  original_objective_unchanged=True, available_before_bytes=available_bytes())
    write(out/'receipt.json', report)
    try:
        with threadpool_limits(limits=reg['cpu_threads']):
            sources = reg['sources']
            M = sp.load_npz(sources['M']['path']); S = sp.load_npz(sources['S']['path'])
            R = sp.load_npz(sources['R']['path'])
            if any(A.shape != (reg['n'], reg['n']) for A in (M, S, R)):
                raise ValueError('national matrix shape mismatch')
            rhsmap = np.load(sources['rhs']['path'], mmap_mode='r', allow_pickle=False)
            if rhsmap.shape != (reg['n'], 4) or rhsmap.dtype != np.float64:
                raise ValueError('cached RHS binding mismatch')
            actual = np.array(rhsmap[:, 0]); del rhsmap
            if not np.isclose(np.linalg.norm(actual), reg['rhs_norm'], rtol=1e-12, atol=0):
                raise ValueError('RHS norm mismatch')
            d = np.asarray(M.sum(axis=1)).ravel()
            if np.any(d <= 0):
                raise ValueError('original positive-mass national population changed')
            rdiag = R.diagonal()
            if not np.isfinite(rdiag).all() or np.any(rdiag < 0):
                raise ValueError('invalid bound observation diagonal')
            original = (S + reg['kappa']**2*M + sp.diags(np.sqrt(d*rdiag/reg['lambda']))).tocsr()
            setup = time.monotonic()
            chain = StablePhysicalChainB(M, S, rdiag, kappa=reg['kappa'], lam=reg['lambda'])
            report.update(chain=chain.memory_count(), chain_setup_seconds=time.monotonic()-setup,
                          max_pair_asymmetry=chain.max_pair_asymmetry,
                          max_pair_relative_asymmetry=chain.max_pair_relative_asymmetry)
            one = np.ones(reg['n'])
            report['constant_action_relative_error'] = float(np.linalg.norm(chain.action(one)-chain.ground)/np.linalg.norm(chain.ground))
            del one, M, S, R
            write(out/'receipt.json', report)
            cycle, amg = build_amg(chain.reduced_for_amg, reg)
            report['reduced_amg'] = amg; write(out/'receipt.json', report)
            diagnosis = json.loads(Path(sources['diagnosis']['path']).read_text())
            hotspot = np.zeros(reg['n'])
            for item in diagnosis['top32']:
                hotspot[item['node_row']] = item['residual']
            completed = []
            for name, raw in [('actual', actual), ('hotspot', hotspot)]:
                if (out/'STOP').exists() or available_bytes() < reg['minimum_headroom_bytes']:
                    report['status'] = 'cooperatively_stopped'; break
                b = raw / np.linalg.norm(raw)
                x1, r1 = solve_stage(chain, cycle, original, b, name+'_stage1', reg, report, out)
                if r1['scipy_info'] == 'cooperative_resource_stop':
                    report['status'] = 'cooperatively_stopped'; break
                if r1['physical_relative_residual'] > reg['continuation_rtol']:
                    report['status'] = 'incomplete_first_stage_'+name; break
                if (out/'STOP').exists() or available_bytes() < reg['minimum_headroom_bytes']:
                    report['status'] = 'cooperatively_stopped'; break
                x2, r2 = solve_stage(chain, cycle, original, d*x1, name+'_stage2', reg, report, out)
                if r2['scipy_info'] == 'cooperative_resource_stop':
                    report['status'] = 'cooperatively_stopped'; break
                pp = x2/reg['lambda']; energy = float(b@pp)
                report['cases'].append(dict(name=name, energy=energy, positive_energy=energy>0))
                completed.append((b, pp))
                if r2['physical_relative_residual'] > reg['continuation_rtol']:
                    report['status'] = 'incomplete_second_stage_'+name; break
            else:
                report['status'] = 'completed_diagnostic'
            if len(completed) == 2:
                (u, pu), (v, pv) = completed
                uv, vu = float(u@pv), float(v@pu)
                scale = max(abs(uv), abs(vu), np.sqrt(abs((u@pu)*(v@pv))), 1e-300)
                report['cross_symmetry_relative_defect'] = abs(uv-vu)/scale
            report['all_stages_met_1e_8'] = len(report['stages'])==4 and all(s['physical_relative_residual']<=1e-8 for s in report['stages'])
    except Exception as exc:
        report.update(status='failed', error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        report.pop('_monotonic_start', None)
        report.update(elapsed_s=time.monotonic()-t,
                      peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        write(out/'receipt.json', report)


if __name__ == '__main__':
    main()
