"""Bounded actual-H0 diagnostic with chain B inverse and flexible GMRES.

No full field fit or training. The original consistent-mass CPU H action at 1e-13
owns final acceptance; fixed float64 GPU H is the outer iteration action.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import resource
import time

import numpy as np
import scipy.sparse as sp
import torch
from threadpoolctl import threadpool_limits

from bodily_metric_operator import Alpha2Action
from bodily_conditional_solver import HNormal
from bodily_solver_revision import flexible_gmres, national_memory_count
from bodily_fixed_gpu_operator import FixedGPUAlpha2
from bodily_stable_chain_preconditioner import StablePhysicalChainB
from bodily_chain_inverse import ChainAuxInverse
from bodily_chain_auxiliary_probe import build_amg


def atomic_json(path: Path, value: dict):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def atomic_array(path: Path, value: np.ndarray):
    tmp = path.with_suffix('.tmp.npy')
    np.save(tmp, np.asarray(value, np.float64), allow_pickle=False)
    tmp.replace(path)


def available_bytes() -> int:
    return int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                    if line.startswith('MemAvailable:'))) * 1024


class CooperativeStop(Exception):
    pass


class CapturedAction:
    """Capture each A input/output; callback follows A(candidate) exactly."""

    def __init__(self, action):
        self.action = action
        self.latest_x = None
        self.latest_y = None
        self.calls = 0

    def __call__(self, x):
        y = np.asarray(self.action(x), np.float64)
        self.latest_x = np.asarray(x, np.float64).copy()
        self.latest_y = y.copy()
        self.calls += 1
        return y


def checkpointed_flexible_gmres(action, rhs, preconditioner, checkpoint: Path,
                                *, restart: int, maxiter: int, rtol: float,
                                stop_check, progress):
    """Return last saved candidate on stop or preconditioner failure.

    FGMRES calls A(z), then A(candidate), then callback(record). The last
    captured action is therefore the fresh candidate action at callback time.
    """
    b = np.asarray(rhs, np.float64)
    x0 = np.zeros_like(b)
    atomic_array(checkpoint, x0)
    captured = CapturedAction(action)
    latest = x0
    checkpoints = []
    denom = max(float(np.linalg.norm(b)), 1e-300)

    def checked_pre(v):
        stop_check()
        return preconditioner(v)

    def callback(rec):
        nonlocal latest
        if captured.latest_x is None or captured.latest_y is None:
            raise RuntimeError('candidate action was not captured')
        measured = float(np.linalg.norm(b - captured.latest_y) / denom)
        if not np.isclose(measured, rec['fresh_relative_residual'], rtol=2e-12, atol=1e-14):
            raise RuntimeError('captured action does not match FGMRES candidate')
        latest = captured.latest_x.copy()
        atomic_array(checkpoint, latest)
        item = dict(rec, captured_relative_residual=measured,
                    action_calls=captured.calls)
        checkpoints.append(item)
        progress(item)
        stop_check()

    try:
        x, result = flexible_gmres(captured, b, checked_pre,
            restart=restart, maxiter=maxiter, rtol=rtol, x0=x0, callback=callback)
        status = 'outer_converged' if result['converged'] else 'outer_limit'
    except CooperativeStop as exc:
        x, result, status = latest, dict(converged=False, iterations=len(checkpoints)), f'stopped:{exc}'
    except Exception as exc:
        x, result, status = latest, dict(converged=False, iterations=len(checkpoints)), f'failed:{type(exc).__name__}:{exc}'
    # The saved file remains authoritative even if the exception occurred in
    # the first preconditioner application or between two outer callbacks.
    return x, dict(result, status=status, checkpoints=checkpoints,
                   captured_action_calls=captured.calls,
                   saved_checkpoint=str(checkpoint))


def qualify_original_candidate(x, rhs, fixed_action, original_action,
                               outer_converged: bool, rtol: float) -> dict:
    """Never accept a fixed-GPU candidate without the original CPU H check."""
    b = np.asarray(rhs, np.float64)
    original = np.asarray(original_action(x), np.float64)
    fixed = np.asarray(fixed_action(x), np.float64)
    if original.shape != b.shape or fixed.shape != b.shape:
        raise ValueError('candidate action shape mismatch')
    norm = max(float(np.linalg.norm(b)), 1e-300)
    original_rel = float(np.linalg.norm(b-original)/norm)
    discrepancy = float(np.linalg.norm(original-fixed)/norm)
    converged = bool(outer_converged and np.isfinite(original_rel) and original_rel <= rtol)
    return dict(original_fresh_relative_residual=original_rel,
                gpu_vs_original_cpu_action_discrepancy_relative_rhs=discrepancy,
                original_objective=float(.5*np.dot(x, original)-np.dot(b,x)),
                converged=converged)


def _validate_registration(reg):
    if reg['status'] != 'registered_before_run':
        raise RuntimeError('unregistered H diagnostic')
    if (reg['restart'], reg['maxiter']) != (20, 20) or reg['rtol'] != 1e-8:
        raise ValueError('this bounded diagnostic requires restart=maxiter=20 and original rtol=1e-8')
    if not 0 < reg['inner_rtol'] <= 1e-8 or not 1 <= reg['inner_maxiter'] <= 200:
        raise ValueError('inner physical B target/maxiter outside registered bounds')
    if not 1 <= reg['cpu_threads'] <= 8:
        raise ValueError('CPU thread bound exceeded')
    if reg['gpu_index'] < 0 or not reg['gpu_uuid']:
        raise ValueError('GPU must be selected and bound by UUID')
    for name, binding in reg['source_bindings'].items():
        path = Path(binding['path'])
        if path.stat().st_size != binding['bytes']:
            raise RuntimeError(f'changed source size: {name}')
        if binding.get('sha256') and hashlib.sha256(path.read_bytes()).hexdigest() != binding['sha256']:
            raise RuntimeError(f'changed source hash: {name}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--registration', type=Path, required=True)
    args = p.parse_args()
    reg = json.loads(args.registration.read_text())
    _validate_registration(reg)
    out = Path(reg['output'])
    out.mkdir(parents=True, exist_ok=True)
    receipt = out/'receipt.json'
    if receipt.exists():
        raise RuntimeError('existing diagnostic attempt; no implicit retry')
    if available_bytes() < reg['min_available_host_bytes']:
        raise MemoryError('host admission failed')
    start = time.monotonic()
    report = dict(schema='bodily_chain_flexible_probe/1', status='running',
                  registration=str(args.registration), protected_outcome_reads=0,
                  full_training=False, original_objective_unchanged=True,
                  available_before_bytes=available_bytes(), checkpoints=[])
    atomic_json(receipt, report)
    try:
        with threadpool_limits(limits=reg['cpu_threads']):
            paths = reg['source_bindings']
            M = sp.load_npz(paths['M']['path'])
            S = sp.load_npz(paths['S']['path'])
            R = sp.load_npz(paths['R']['path'])
            if M.shape != S.shape or M.shape != R.shape or M.shape != (reg['n'], reg['n']):
                raise ValueError('national matrix binding mismatch')
            rhsmap = np.load(paths['rhs']['path'], mmap_mode='r', allow_pickle=False)
            if rhsmap.shape != (reg['n'], 4) or rhsmap.dtype != np.float64:
                raise ValueError('cached RHS binding mismatch')
            b = np.array(rhsmap[:, 0]); del rhsmap
            if not np.isclose(np.linalg.norm(b), reg['rhs_norm'], rtol=1e-12, atol=0):
                raise ValueError('actual H0 RHS norm mismatch')
            device = torch.device(f"cuda:{reg['gpu_index']}")
            torch.cuda.set_device(device)
            if str(torch.cuda.get_device_properties(device).uuid) != reg['gpu_uuid']:
                raise RuntimeError('selected GPU UUID changed')
            torch.cuda.reset_peak_memory_stats(device)
            metric = FixedGPUAlpha2(M, S, reg['kappa'], device, degree=30)
            normal = HNormal(R, metric, reg['lambda'])
            cpu = Alpha2Action(M, S, reg['kappa'])
            setup = time.monotonic()
            chain = StablePhysicalChainB(M, S, R.diagonal(),
                                         kappa=reg['kappa'], lam=reg['lambda'])
            cycle, amg = build_amg(chain.reduced_for_amg, reg)
            d = np.asarray(M.sum(axis=1)).ravel()

            def stop_check():
                if (out/'STOP').exists():
                    raise CooperativeStop('STOP file')
                if available_bytes() < reg['minimum_headroom_bytes']:
                    raise CooperativeStop('host headroom')
                if time.monotonic() - start > reg['max_wall_seconds']:
                    raise CooperativeStop('wall limit')

            pre = ChainAuxInverse(chain, d, reg['lambda'], cycle,
                inner_rtol=reg['inner_rtol'], inner_maxiter=reg['inner_maxiter'],
                stop_check=stop_check)
            report.update(chain=chain.memory_count(), reduced_amg=amg,
                          setup_seconds=time.monotonic()-setup,
                          memory_lower_bound=national_memory_count(len(b), M.nnz, S.nnz,
                                                                    R.nnz, restart=reg['restart']))
            atomic_json(receipt, report)
            pre_history = []

            def apply_pre(v):
                try:
                    z = pre(v)
                except Exception:
                    pre_history.append(dict(call=pre.total_calls, stages=list(pre.last_solves),
                                            status='failed_or_stopped'))
                    raise
                pre_history.append(dict(call=pre.total_calls, stages=list(pre.last_solves),
                                        directional_curvature=float(np.dot(v, z)), status='completed'))
                return z

            def progress(item):
                report['checkpoints'].append(item)
                report.update(preconditioner_history=pre_history,
                              elapsed_s=time.monotonic()-start)
                atomic_json(receipt, report)
                print(json.dumps(item), flush=True)

            checkpoint = out/'latest_actual_H0.npy'
            x, outer = checkpointed_flexible_gmres(normal, b, apply_pre, checkpoint,
                restart=reg['restart'], maxiter=reg['maxiter'], rtol=reg['rtol'],
                stop_check=stop_check, progress=progress)
            report.update(outer=outer, preconditioner_history=pre_history)
            if outer['status'].startswith('stopped:'):
                report.update(status='cooperatively_stopped', converged=False,
                              preserved_iterate=str(checkpoint))
                atomic_json(receipt, report)
                return
            # Independently evaluate the untouched consistent-mass original H.
            def reference(v):
                return R @ v + reg['lambda'] * cpu(v, rtol=1e-13)
            qualification = qualify_original_candidate(
                x, b, normal, reference, bool(outer.get('converged')), reg['rtol'])
            converged = qualification['converged']
            if outer['status'].startswith('failed:'):
                final_status = 'preconditioner_or_outer_failure'
            else:
                final_status = 'passed' if converged else 'not_converged'
            report.update(qualification, status=final_status)
            if not converged:
                (out/'NOT_A_CONVERGED_FIELD.md').write_text(
                    'Diagnostic iterate only. Original H residual criterion was not met.\n')
            atomic_json(receipt, report)
    except Exception as exc:
        report.update(status='failed', error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        report.update(elapsed_s=time.monotonic()-start,
                      peak_host_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        if torch.cuda.is_initialized():
            report['gpu_peak_reserved_bytes'] = torch.cuda.max_memory_reserved(reg['gpu_index'])
        atomic_json(receipt, report)


if __name__ == '__main__':
    main()
