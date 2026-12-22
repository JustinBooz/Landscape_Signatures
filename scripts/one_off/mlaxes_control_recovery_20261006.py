#!/usr/bin/env python3
"""Isolated, resumable recovery of the alpha=.5 orthogonality-only failure.

Never promotes a result or edits the failed original. Resets only the convergence
streak/status, preserving objective history and the original maximum pass count.
The normal fitter must establish fresh convergence and pass all original checks.
"""
import copy
from dataclasses import replace
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'graph_pipeline'), str(ROOT / 'scripts/one_off')]


def retract(W):
    import torch
    gram = W.T @ W
    error = float((gram - torch.eye(W.shape[1], dtype=W.dtype, device=W.device)).abs().max())
    if not 1e-12 < error < 1e-10:
        raise ValueError(f'Outside bounded roundoff recovery: {error}')
    step = W @ ((torch.eye(W.shape[1], dtype=W.dtype, device=W.device) - gram) * .5)
    result = W + step
    after = float((result.T @ result - torch.eye(W.shape[1], dtype=W.dtype, device=W.device)).abs().max())
    relative = float(step.norm() / W.norm())
    if after > 1e-12 or relative > 1e-10:
        raise ValueError('Retraction failed original constraint or perturbation guard')
    return result, dict(before=error, after=after, relative_change=relative)


def prepare(store, source, destination):
    from explanatory_axes.multilevel import fit as F
    from explanatory_axes.multilevel.store import atomic_json, sha
    trace = json.loads((source / 'trace.json').read_text())
    cfg = F.TrialConfig.from_dict(trace['config'])
    assert cfg.alpha == .5 and cfg.visual
    assert trace['status'] == 'failed'
    failures = trace['final']['failures']
    assert len(failures) == 1 and failures[0].startswith('constraint violation')
    state, extra = F._load(source / 'checkpoint.pt', 'cpu')
    constraints = F.constraints(state)
    assert constraints['finite'] and constraints['centring'] <= F.CONS_TOL and constraints['whitening'] <= F.CONS_TOL
    W, correction = retract(state.W)
    extra = copy.deepcopy(extra)
    assert extra['tracker']['status'] == 'converged'
    assert len(extra['tracker']['trace']) + extra['tracker']['passes'] < extra['tracker']['max_passes']
    extra['tracker']['status'] = 'running'
    extra['tracker']['streak'] = 0
    receipt = dict(source=str(source), source_sha256=sha(source / 'checkpoint.pt'),
                   runner_sha256=sha(Path(__file__)), correction=correction,
                   original_constraints=constraints, original_passes=extra['passes'],
                   acceptance='unchanged; fresh full-data convergence and selection evaluation required',
                   status='isolated recovery; original failure preserved')
    destination.mkdir(parents=True, exist_ok=False)
    F._save(destination / 'checkpoint.pt', replace(state, W=W), extra)
    F._write_trace(destination / 'trace.json', cfg, extra, 'running')
    atomic_json(destination / 'config.json', json.loads((source / 'config.json').read_text()))
    atomic_json(destination / 'recovery.json', receipt)
    return cfg


def main():
    import torch
    from explanatory_axes.multilevel import config as C, fit as F
    from explanatory_axes.multilevel.store import Store, atomic_json
    import mlaxes_readahead_v2_20261003 as RA
    from mlaxes_visual_memory_20261006 import install
    from explanatory_axes.multilevel.certification import load_certifications
    load_certifications()
    torch.set_num_threads(8)
    store = Store(C.generation('mlaxes_20261002'))
    source = next((store.out / 'trials').glob('e01cf89c5c26*'))
    root = store.out / 'orchestration/control_recovery_20261006'
    destination = root / source.name
    cfg = F.TrialConfig.from_dict(json.loads((source / 'config.json').read_text())['config'])
    if not destination.exists():
        prepare(store, source, destination)
    assert RA.certified(), 'Checked reader certification required'
    store.verify('select')
    install()
    provider = RA.provider_class()(store, readers=8, depth=24)
    provider.fit_batch = provider.eval_batch = 128
    result = F.run_trial(store, cfg, device='cuda:0', provider=provider, root=root, decisive=True)
    atomic_json(destination / 'recovery_result.json', dict(result=result,
                original_trial_unchanged=True, promoted=False))
    print(json.dumps(dict(status=result['status'], directory=str(destination), promoted=False)), flush=True)


if __name__ == '__main__':
    main()
