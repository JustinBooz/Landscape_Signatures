"""Registered scalar actual-H0 CPU energy diagnostic; never fits the full field.

Only the original expanded consistent-mass H action is used. This driver is
conditional preparation; the coordinator owns admission and launch.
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
from threadpoolctl import threadpool_limits

from bodily_metric_operator import Alpha2Action
from bodily_stable_chain_preconditioner import StablePhysicalChainB
from bodily_chain_inverse import ChainAuxInverse
from bodily_chain_auxiliary_probe import build_amg
from bodily_energy_solver import EnergyStop, energy_minimizing_flexible_cg


N = 17_136_631
KAPPA = .001
LAM = 110.0333503301481
RTOL = 1e-8
INNER_RTOL = 1e-8
DATA_BYTES = 2_154_895_831
READ_ALLOWANCE = 2_300_000_000
OUTPUT_FORECAST = 350_000_000
BASE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/bodily_network_field_20270101')
EXPECTED_OUTPUT = BASE/'solver_revision/energy_solver_candidate/national_energy_H0_v1'
EXPECTED_DATA_PATHS = {
    'M': BASE/'operator/M_p1.npz',
    'S': BASE/'operator/S_p1.npz',
    'R': BASE/'solver_readiness/observation/R_network.npz',
    'rhs': Path('/media/jubooz/DISK_1/landscape_bodily_solver_20270101/h68/rhs_H4.npy'),
}


def atomic_json(path: Path, obj: dict) -> None:
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def available_bytes() -> int:
    return int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                    if line.startswith('MemAvailable:'))) * 1024


def physical_read_bytes() -> int | None:
    try:
        return int(next(line.split(':', 1)[1] for line in Path('/proc/self/io').read_text().splitlines()
                        if line.startswith('read_bytes:')))
    except (OSError, StopIteration):
        return None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def validate_registration(reg: dict) -> None:
    expected = dict(schema='bodily_energy_H0_registration/1',
                    status='registered_before_run', n=N, kappa=KAPPA,
                    **{'lambda': LAM}, q_column=0, q_count=64,
                    maxiter=20, rtol=RTOL, inner_rtol=INNER_RTOL,
                    inner_maxiter=200, cpu_threads=8,
                    min_available_host_bytes=40 * 2**30,
                    minimum_headroom_bytes=16 * 2**30,
                    max_wall_seconds=5400, seed=20270101,
                    logical_source_read_allowance_bytes=READ_ALLOWANCE,
                    output_forecast_bytes=OUTPUT_FORECAST, full_training=False,
                    gpu_used=False, original_mass_rtol=1e-13,
                    rhs_norm=0.0002674286424885181,
                    output=str(EXPECTED_OUTPUT))
    for key, value in expected.items():
        if reg.get(key) != value:
            raise ValueError(f'frozen energy registration mismatch: {key}')
    if not reg.get('output') or not reg.get('source_bindings'):
        raise ValueError('missing output or source bindings')
    sources = reg['source_bindings']
    if reg.get('source_file_bytes') != sum(binding['bytes'] for binding in sources.values()):
        raise ValueError('total source byte binding changed')
    if reg['source_file_bytes'] > READ_ALLOWANCE:
        raise ValueError('source byte allowance exceeded')
    if not {'M', 'S', 'R', 'rhs'} <= sources.keys():
        raise ValueError('missing national source binding')
    if sum(sources[k]['bytes'] for k in ('M', 'S', 'R', 'rhs')) != DATA_BYTES:
        raise ValueError('national logical source byte binding changed')
    for name, expected_path in EXPECTED_DATA_PATHS.items():
        if sources[name]['path'] != str(expected_path):
            raise ValueError(f'full G source path binding changed: {name}')
    for name, binding in sources.items():
        path = Path(binding['path'])
        if path.stat().st_size != binding['bytes']:
            raise RuntimeError(f'changed source size: {name}')
        if name not in ('M', 'S', 'R', 'rhs'):
            if not binding.get('sha256') or _sha256(path) != binding['sha256']:
                raise RuntimeError(f'changed source hash: {name}')
    if not np.isfinite(reg.get('rhs_norm', np.nan)) or reg['rhs_norm'] <= 0:
        raise ValueError('invalid actual-H0 RHS norm binding')


def run_energy_case(original_action, rhs, preconditioner, checkpoint: Path,
                    *, maxiter: int, rtol: float, stop_check,
                    progress=lambda item: None):
    """Injected small-SPD fixture interface; also used by national driver."""
    b = np.asarray(rhs, np.float64)
    action_calls = []
    pre_calls = []

    def measured_action(v):
        start = time.monotonic()
        y = original_action(v)
        action_calls.append(time.monotonic() - start)
        return y

    def measured_pre(v):
        start = time.monotonic()
        try:
            z = preconditioner(v)
        except Exception:
            pre_calls.append(dict(elapsed_s=time.monotonic()-start,
                                  status='failed_or_stopped',
                                  stages=list(getattr(preconditioner, 'last_solves', []))))
            raise
        pre_calls.append(dict(elapsed_s=time.monotonic()-start, status='completed',
                              directional_energy=float(np.dot(v, z)),
                              stages=list(getattr(preconditioner, 'last_solves', []))))
        return z

    def checked_progress(item):
        item['original_action_count_at_checkpoint'] = len(action_calls)
        item['preconditioner_count_at_checkpoint'] = len(pre_calls)
        item['latest_preconditioner'] = pre_calls[-1] if pre_calls else None
        progress(item)

    x, outer = energy_minimizing_flexible_cg(measured_action, b, measured_pre,
        checkpoint, maxiter=maxiter, rtol=rtol, stop_check=stop_check,
        progress=checked_progress)
    final = dict(performed=False, converged=False)
    if not outer['status'].startswith('stopped:'):
        # The saved file, not an in-memory candidate, owns final qualification.
        saved = np.load(checkpoint, allow_pickle=False)
        if saved.shape != b.shape or not np.array_equal(saved, x):
            raise RuntimeError('saved candidate disagrees with returned iterate')
        original_y = np.asarray(measured_action(saved), np.float64)
        relative = float(np.linalg.norm(b-original_y)/max(np.linalg.norm(b), 1e-300))
        final = dict(performed=True, fresh_original_relative_residual=relative,
                     original_objective=float(.5*np.dot(saved, original_y)-np.dot(b,saved)),
                     converged=bool(outer['converged'] and np.isfinite(relative) and relative <= rtol))
    return x, outer, final, action_calls, pre_calls


def run_registered(registration: Path) -> dict:
    reg = json.loads(registration.read_text())
    validate_registration(reg)
    out = Path(reg['output'])
    out.mkdir(parents=True, exist_ok=True)
    receipt = out/'receipt.json'
    checkpoint = out/'latest_actual_H0.npy'
    if receipt.exists() or checkpoint.exists():
        raise FileExistsError('existing energy attempt; no implicit retry or overwrite')
    if available_bytes() < reg['min_available_host_bytes']:
        raise MemoryError('host admission failed')
    start = time.monotonic()
    cpu_start = time.process_time()
    io_start = physical_read_bytes()
    report = dict(schema='bodily_energy_H0_probe/1', status='running',
                  registration=str(registration), source_bindings=reg['source_bindings'],
                  logical_source_file_bytes=reg['source_file_bytes'],
                  logical_national_data_bytes=DATA_BYTES,
                  logical_source_read_allowance_bytes=READ_ALLOWANCE,
                  logical_source_reads_permitted=['M', 'S', 'R', 'rhs'],
                  source_code_hashes={k:v['sha256'] for k,v in reg['source_bindings'].items()
                                      if 'sha256' in v},
                  full_training=False, full_field_fit=False, q_column=0,
                  network_domain='full G', gpu_used=False, checkpoints=[],
                  available_before_bytes=available_bytes(),
                  saved_checkpoint=str(checkpoint))
    atomic_json(receipt, report)
    try:
        with threadpool_limits(limits=reg['cpu_threads']):
            src = reg['source_bindings']
            M, S, R = (sp.load_npz(src[k]['path']) for k in ('M', 'S', 'R'))
            if any(a.shape != (N, N) for a in (M, S, R)):
                raise ValueError('full G matrix binding mismatch')
            mapped = np.load(src['rhs']['path'], mmap_mode='r', allow_pickle=False)
            if mapped.shape != (N, 4) or mapped.dtype != np.float64:
                raise ValueError('actual H0 cached RHS binding mismatch')
            b = np.array(mapped[:, 0], dtype=np.float64)
            del mapped
            if not np.isclose(np.linalg.norm(b), reg['rhs_norm'], rtol=1e-12, atol=0):
                raise ValueError('actual H0 RHS norm mismatch')
            setup_start = time.monotonic()
            metric = Alpha2Action(M, S, KAPPA)
            chain = StablePhysicalChainB(M, S, R.diagonal(), kappa=KAPPA, lam=LAM)
            cycle, amg = build_amg(chain.reduced_for_amg, reg)
            d = np.asarray(M.sum(axis=1)).ravel()

            def stop_check():
                if (out/'STOP').exists():
                    raise EnergyStop('STOP file')
                if available_bytes() < reg['minimum_headroom_bytes']:
                    raise EnergyStop('host headroom')
                if time.monotonic()-start > reg['max_wall_seconds']:
                    raise EnergyStop('wall limit')

            pre = ChainAuxInverse(chain, d, LAM, cycle,
                inner_rtol=INNER_RTOL, inner_maxiter=reg['inner_maxiter'],
                stop_check=stop_check)
            report.update(chain=chain.memory_count(), reduced_amg=amg,
                          setup_seconds=time.monotonic()-setup_start)
            atomic_json(receipt, report)

            def original_action(v):
                return R @ v + LAM * metric(v, rtol=reg['original_mass_rtol'])

            def progress(item):
                report['checkpoints'].append(item)
                report['elapsed_s'] = time.monotonic()-start
                atomic_json(receipt, report)

            _, outer, final, actions, pres = run_energy_case(
                original_action, b, pre, checkpoint, maxiter=reg['maxiter'],
                rtol=reg['rtol'], stop_check=stop_check, progress=progress)
            status = ('cooperatively_stopped' if outer['status'].startswith('stopped:')
                      else 'preconditioner_or_action_failure' if outer['status'].startswith('failed:')
                      else 'passed' if final['converged']
                      else 'outer_limit' if outer['status'] == 'iteration_limit'
                      else 'not_converged')
            report.update(status=status, outer=outer, final_original_check=final,
                          original_action_count=len(actions),
                          original_action_elapsed_s=sum(actions),
                          original_action_times_s=actions,
                          preconditioner_history=pres,
                          preconditioner_elapsed_s=sum(v['elapsed_s'] for v in pres),
                          converged=final['converged'])
    except Exception as exc:
        report.update(status='failed', error_type=type(exc).__name__, error=str(exc),
                      converged=False)
        raise
    finally:
        io_end = physical_read_bytes()
        report.update(elapsed_s=time.monotonic()-start,
                      cpu_seconds=time.process_time()-cpu_start,
                      peak_host_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                      process_physical_read_bytes=(io_end-io_start if io_end is not None
                                                   and io_start is not None else None))
        atomic_json(receipt, report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--registration', type=Path, required=True)
    run_registered(parser.parse_args().registration)
