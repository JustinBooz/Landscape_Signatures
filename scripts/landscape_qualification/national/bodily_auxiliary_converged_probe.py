"""Bounded national B-only AMG-CG accuracy/cost probe; never solves H."""

from __future__ import annotations

import json
import math
from pathlib import Path
import resource
import signal
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import cg
from threadpoolctl import threadpool_limits

from bodily_metric_operator import Alpha2Action
from bodily_conditional_solver import AMGGuard, AuxiliaryAMG, HNormal
from bodily_solver_revision import ConvergedAuxiliary


V = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/bodily_network_field_20270101')
OUT = V / 'solver_revision/preconditioner_converged_probe'
REG = OUT / 'registration.json'
SOURCES = {
    'M_p1.npz': V / 'operator/M_p1.npz',
    'S_p1.npz': V / 'operator/S_p1.npz',
    'R_network.npz': V / 'solver_readiness/observation/R_network.npz',
    'rhs_H4.npy': Path('/media/jubooz/DISK_1/landscape_bodily_solver_20270101/h68/rhs_H4.npy'),
    'action_diagnosis_receipt.json': V / 'solver_revision/action_diagnosis/receipt.json',
    'previous_preconditioner_receipt.json': V / 'solver_revision/preconditioner_probe/receipt.json',
}


def _mem_available() -> int:
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) * 1024
    raise RuntimeError('MemAvailable unavailable')


def _rss() -> int:
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith('VmRSS:'):
            return int(line.split()[1]) * 1024
    raise RuntimeError('VmRSS unavailable')


def _save(report: dict) -> None:
    p = OUT / 'receipt.json'
    tmp = OUT / 'receipt.json.tmp'
    tmp.write_text(json.dumps(report, indent=2) + '\n')
    tmp.replace(p)


class _ReachedTarget(Exception):
    def __init__(self, x: np.ndarray):
        self.x = x.copy()


def _alarm(_signum, _frame):
    raise TimeoutError('registered cumulative 600-second wall limit reached')


def _stage(B: sp.csr_matrix, cycle, b: np.ndarray, name: str,
           report: dict, t0: float, maxiter: int) -> tuple[np.ndarray | None, dict]:
    b = np.asarray(b, np.float64)
    denom = max(float(np.linalg.norm(b)), 1e-300)
    stage_t0 = time.monotonic()
    rec = dict(name=name, rhs_norm=denom, status='running', iterations=0,
               target_hits={}, checkpoints=[])
    report['stages'].append(rec)
    _save(report)

    def callback(xk):
        rec['iterations'] += 1
        fresh = float(np.linalg.norm(b - B @ xk) / denom)
        if not np.isfinite(fresh):
            raise FloatingPointError(f'nonfinite fresh B residual in {name}')
        elapsed = time.monotonic() - stage_t0
        for target, key in [(1e-3, '1e-3'), (1e-6, '1e-6')]:
            if fresh <= target and key not in rec['target_hits']:
                rec['target_hits'][key] = dict(iteration=rec['iterations'],
                                               elapsed_s=elapsed,
                                               fresh_relative_residual=fresh)
        if rec['iterations'] == 1 or rec['iterations'] % 5 == 0 or fresh <= 1e-6:
            rec['checkpoints'].append(dict(iteration=rec['iterations'],
                                           fresh_relative_residual=fresh,
                                           elapsed_s=elapsed))
            _save(report)
        if fresh <= 1e-6:
            raise _ReachedTarget(xk)

    info = None
    try:
        x, info = cg(B, b, M=cycle, rtol=1e-12, atol=0.0,
                     maxiter=maxiter, callback=callback)
    except _ReachedTarget as done:
        x = done.x
        info = 'stopped_on_fresh_1e-6'
    fresh_final = float(np.linalg.norm(b - B @ x) / denom)
    rec.update(status='converged' if fresh_final <= 1e-6 else 'incomplete',
               scipy_info=info, fresh_original_B_relative_residual=fresh_final,
               stage_seconds=time.monotonic() - stage_t0,
               cumulative_wall_seconds=time.monotonic() - t0,
               current_rss_bytes=_rss(),
               peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    _save(report)
    return (x if rec['status'] == 'converged' else None), rec


def main() -> None:
    reg = json.loads(REG.read_text())
    if reg['status'] != 'registered_before_run':
        raise RuntimeError('probe registration missing')
    sizes = {key: path.stat().st_size for key, path in SOURCES.items()}
    if sizes != reg['source_paths_and_size_bytes']:
        raise RuntimeError('registered source sizes changed')
    if sum(sizes.values()) > reg['logical_source_read_budget_bytes']:
        raise RuntimeError('logical source budget exceeded')
    available = _mem_available()
    if available < 32 * 2**30:
        raise MemoryError('available host memory below 32 GiB gate')
    if (OUT / 'receipt.json').exists():
        raise RuntimeError('probe already started; no blind repeat')
    t0 = time.monotonic()
    report = dict(schema='bodily_auxiliary_converged_probe/1', status='running',
                  source_sizes=sizes, logical_source_bytes=sum(sizes.values()),
                  available_before_bytes=available, stages=[], cases=[],
                  full_H_solve=False, full_training=False, gpu_used=False,
                  protected_outcome_reads=0)
    _save(report)
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(600)
    try:
        with threadpool_limits(limits=8):
            M = sp.load_npz(SOURCES['M_p1.npz']).tocsr()
            S = sp.load_npz(SOURCES['S_p1.npz']).tocsr()
            R = sp.load_npz(SOURCES['R_network.npz']).tocsr()
            rhs_map = np.load(SOURCES['rhs_H4.npy'], mmap_mode='r', allow_pickle=False)
            if rhs_map.shape != (17_136_631, 4) or rhs_map.dtype != np.float64:
                raise ValueError('cached H RHS binding changed')
            actual = np.array(rhs_map[:, 0], dtype=np.float64, copy=True)
            del rhs_map
            action_receipt = json.loads(SOURCES['action_diagnosis_receipt.json'].read_text())
            previous = json.loads(SOURCES['previous_preconditioner_receipt.json'].read_text())
            if (action_receipt['schema'] != 'bodily_action_diagnosis/1'
                    or previous['status'] != 'complete_no_admitted_candidate'
                    or len(action_receipt['top32']) != 32):
                raise ValueError('prior diagnostic bindings changed')
            if not np.isclose(np.linalg.norm(actual), action_receipt['rhs_norm'], rtol=1e-10):
                raise ValueError('H0 RHS norm changed')
            hot = np.zeros(len(actual), np.float64)
            for item in action_receipt['top32']:
                hot[item['node_row']] = item['residual']
            hot /= np.linalg.norm(hot)
            actual /= np.linalg.norm(actual)
            report['bindings'] = dict(n=int(len(actual)), m_nnz=int(M.nnz),
                                      s_nnz=int(S.nnz), r_nnz=int(R.nnz),
                                      actual_rhs_original_norm=action_receipt['rhs_norm'],
                                      hotspot_support=int(np.count_nonzero(hot)),
                                      kappa=0.001, lambda_value=110.0333503301481,
                                      rho=4.401334013205924e-9)
            report['load_seconds'] = time.monotonic() - t0
            report['rss_after_load_bytes'] = _rss()
            _save(report)

            normal = HNormal(R, Alpha2Action(M, S, 0.001), 110.0333503301481)
            amg = AuxiliaryAMG(normal, AMGGuard(max_coarse=15000,
                                                max_coarse_component=4096))
            report['amg'] = amg.receipt()
            report['rss_after_amg_bytes'] = _rss()
            _save(report)
            candidate = ConvergedAuxiliary(normal, amg, inner_rtol=1e-6,
                                           inner_maxiter=300)
            B = candidate.B
            report['b_nnz'] = int(B.nnz)
            report['rss_after_B_bytes'] = _rss()
            _save(report)

            completed = []
            for label, vec in [('actual_rhs', actual), ('hotspot', hot)]:
                x1, rec1 = _stage(B, amg.cycle, vec, label + '_B_inverse_1',
                                  report, t0, 300)
                if x1 is None:
                    report['status'] = 'incomplete_first_B_stage_' + label
                    break
                stage2_rhs = amg.d * x1
                x2, rec2 = _stage(B, amg.cycle, stage2_rhs,
                                  label + '_B_inverse_2', report, t0, 300)
                if x2 is None:
                    report['status'] = 'incomplete_second_B_stage_' + label
                    break
                p = x2 / normal.lam
                energy = float(np.dot(vec, p))
                case = dict(name=label, stage_iterations=[rec1['iterations'], rec2['iterations']],
                            preconditioned_energy=energy,
                            energy_positive=bool(np.isfinite(energy) and energy > 0))
                report['cases'].append(case)
                completed.append((vec, p))
                _save(report)
                print(json.dumps(dict(case=case, cumulative_wall_s=time.monotonic() - t0)), flush=True)
            else:
                report['status'] = 'complete_both_cases'
            if len(completed) == 2:
                (u, pu), (v, pv) = completed
                a = float(np.dot(u, pv))
                b = float(np.dot(v, pu))
                scale = max(math.sqrt(abs(completed[0][0] @ completed[0][1]
                                          * (completed[1][0] @ completed[1][1]))),
                            abs(a), abs(b), 1e-300)
                report['cross_bilinear_symmetry'] = dict(u_P_v=a, v_P_u=b,
                                                         relative_defect=abs(a - b) / scale)
            report['all_completed_energies_positive'] = bool(report['cases'] and
                                                               all(x['energy_positive'] for x in report['cases']))
    except TimeoutError as exc:
        report['status'] = 'incomplete_wall_limit'
        report['error'] = repr(exc)
    except Exception as exc:
        report['status'] = 'failed'
        report['error'] = repr(exc)
        raise
    finally:
        signal.alarm(0)
        report['elapsed_s'] = time.monotonic() - t0
        report['peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        _save(report)


if __name__ == '__main__':
    main()
