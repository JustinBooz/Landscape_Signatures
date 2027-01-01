"""Finite full-national B-preconditioner probe; does not solve any H field.

Run only after the adjacent registration has been written and admitted.  This
reads exactly M, S, R, cached H0 RHS and the saved hotspot receipt once.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import resource
import signal
import time

import numpy as np
import scipy.sparse as sp
from threadpoolctl import threadpool_limits

from bodily_metric_operator import Alpha2Action
from bodily_conditional_solver import AMGGuard, AuxiliaryAMG, HNormal
from bodily_solver_revision import FixedAuxiliary


ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/bodily_network_field_20270101')
M_PATH = ROOT / 'operator/M_p1.npz'
S_PATH = ROOT / 'operator/S_p1.npz'
R_PATH = ROOT / 'solver_readiness/observation/R_network.npz'
RHS_PATH = Path('/media/jubooz/DISK_1/landscape_bodily_solver_20270101/h68/rhs_H4.npy')
HOT_PATH = ROOT / 'solver_revision/action_diagnosis/receipt.json'
OUT = ROOT / 'solver_revision/preconditioner_probe'
REGISTRATION = ROOT / 'solver_revision/preconditioner_probe_registration.json'
LAMBDA = 110.0333503301481
KAPPA = 0.001


def _available_bytes() -> int:
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) * 1024
    raise RuntimeError('MemAvailable unavailable')


def _rss_bytes() -> int:
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith('VmRSS:'):
            return int(line.split()[1]) * 1024
    raise RuntimeError('VmRSS unavailable')


def _timeout(_signum, _frame):
    raise TimeoutError('pre-registered 10-minute wall limit reached')


def _save(report: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / 'receipt.json.tmp'
    tmp.write_text(json.dumps(report, indent=2) + '\n')
    tmp.replace(OUT / 'receipt.json')


def main() -> None:
    reg = json.loads(REGISTRATION.read_text())
    if reg['status'] != 'registered_before_run':
        raise RuntimeError('preconditioner probe was not registered')
    sources = {'M_p1.npz': M_PATH, 'S_p1.npz': S_PATH,
               'R_network.npz': R_PATH, 'rhs_H4.npy': RHS_PATH,
               'action_diagnosis_receipt.json': HOT_PATH}
    sizes = {name: path.stat().st_size for name, path in sources.items()}
    if sizes != reg['source_paths_and_size_bytes']:
        raise RuntimeError(f'registered source sizes changed: {sizes}')
    if sum(sizes.values()) > reg['logical_source_read_budget_bytes']:
        raise RuntimeError('logical source-byte budget exceeded')
    available = _available_bytes()
    if available < 32 * 2**30:
        raise MemoryError(f'pre-run available memory below 32 GiB: {available}')
    if (OUT / 'receipt.json').exists():
        raise RuntimeError('probe receipt already exists; no blind retry')

    start = time.monotonic()
    report = dict(schema='bodily_auxiliary_probe/1', status='running',
                  source_sizes=sizes, logical_source_bytes=sum(sizes.values()),
                  available_before_bytes=available, cycles=list(reg['cycle_counts']),
                  cases=[], full_H_solve=False, full_training=False,
                  protected_outcome_reads=0)
    _save(report)
    signal.signal(signal.SIGALRM, _timeout)
    signal.alarm(600)
    try:
        with threadpool_limits(limits=8):
            M = sp.load_npz(M_PATH).tocsr()
            S = sp.load_npz(S_PATH).tocsr()
            R = sp.load_npz(R_PATH).tocsr()
            rhs_map = np.load(RHS_PATH, mmap_mode='r', allow_pickle=False)
            if rhs_map.shape != (17_136_631, 4) or rhs_map.dtype != np.float64:
                raise ValueError('cached H0 RHS binding changed')
            actual = np.array(rhs_map[:, 0], dtype=np.float64, copy=True)
            del rhs_map
            hot_receipt = json.loads(HOT_PATH.read_text())
            if hot_receipt['schema'] != 'bodily_action_diagnosis/1' or len(hot_receipt['top32']) != 32:
                raise ValueError('hotspot receipt binding changed')
            if not np.isclose(np.linalg.norm(actual), hot_receipt['rhs_norm'], rtol=1e-10):
                raise ValueError('cached H0 RHS differs from action diagnosis')
            hot = np.zeros(len(actual), np.float64)
            for item in hot_receipt['top32']:
                hot[item['node_row']] = item['residual']
            hot /= np.linalg.norm(hot)
            actual /= np.linalg.norm(actual)
            report['bindings'] = dict(n=int(len(actual)), m_nnz=int(M.nnz),
                                      s_nnz=int(S.nnz), r_nnz=int(R.nnz),
                                      actual_rhs_original_norm=hot_receipt['rhs_norm'],
                                      hotspot_support=int(np.count_nonzero(hot)),
                                      kappa=KAPPA, lambda_value=LAMBDA)
            report['load_seconds'] = time.monotonic() - start
            report['rss_after_load_bytes'] = _rss_bytes()
            _save(report)

            metric = Alpha2Action(M, S, KAPPA)
            normal = HNormal(R, metric, LAMBDA)
            amg = AuxiliaryAMG(normal, AMGGuard(max_coarse=15000,
                                                max_coarse_component=4096))
            report['amg'] = amg.receipt()
            report['rss_after_amg_bytes'] = _rss_bytes()
            _save(report)
            fixed = FixedAuxiliary(normal, amg, cycles=1)
            report['b_nnz'] = int(fixed.B.nnz)
            report['rss_after_B_bytes'] = _rss_bytes()
            _save(report)

            for k in reg['cycle_counts']:
                if time.monotonic() - start >= 600:
                    raise TimeoutError('pre-registered 10-minute wall limit reached')
                fixed.set_cycles(k)
                pu = fixed(actual)
                u_stages = [dict(item) for item in fixed.last_solves]
                pv = fixed(hot)
                v_stages = [dict(item) for item in fixed.last_solves]
                eu, ev = float(np.dot(actual, pu)), float(np.dot(hot, pv))
                cross_uv, cross_vu = float(np.dot(actual, pv)), float(np.dot(hot, pu))
                scale = max(math.sqrt(abs(eu * ev)) if np.isfinite(eu * ev) else 0.0,
                            abs(cross_uv), abs(cross_vu), 1e-300)
                defect = abs(cross_uv - cross_vu) / scale
                row = dict(cycles=k,
                           actual_rhs=dict(stages=u_stages, preconditioned_energy=eu),
                           hotspot=dict(stages=v_stages, preconditioned_energy=ev),
                           bilinear_cross_actual_hotspot=cross_uv,
                           bilinear_cross_hotspot_actual=cross_vu,
                           relative_bilinear_symmetry_defect=defect,
                           elapsed_s=time.monotonic() - start,
                           current_rss_bytes=_rss_bytes(),
                           peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
                report['cases'].append(row)
                _save(report)
                print(json.dumps(dict(cycles=k, actual_stages=u_stages,
                                      hotspot_stages=v_stages, energies=[eu, ev],
                                      symmetry_defect=defect, elapsed_s=row['elapsed_s'])), flush=True)
                if row['current_rss_bytes'] > 24 * 2**30:
                    raise MemoryError('measured RSS exceeded registered 24 GiB forecast')

            viable = []
            for row in report['cases']:
                residuals = [x['fresh_relative_residual']
                             for name in ('actual_rhs', 'hotspot') for x in row[name]['stages']]
                good = (all(np.isfinite(v) and v <= 0.01 for v in residuals)
                        and row['actual_rhs']['preconditioned_energy'] > 0
                        and row['hotspot']['preconditioned_energy'] > 0
                        and np.isfinite(row['relative_bilinear_symmetry_defect'])
                        and row['relative_bilinear_symmetry_defect'] <= 1e-8)
                row['passes_registered_gate'] = bool(good)
                if good:
                    viable.append(row['cycles'])
            report['selected_cycles'] = min(viable) if viable else None
            report['status'] = 'complete_selected_candidate' if viable else 'complete_no_admitted_candidate'
    except Exception as exc:
        report['status'] = 'failed'
        report['error'] = repr(exc)
        raise
    finally:
        signal.alarm(0)
        report['elapsed_s'] = time.monotonic() - start
        report['peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        _save(report)


if __name__ == '__main__':
    main()
