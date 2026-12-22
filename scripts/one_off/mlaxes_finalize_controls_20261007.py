#!/usr/bin/env python3
"""Finalize converged controls after a bounded float64 constraint correction.

Preserve the complete failed evidence. Never reset convergence or perform another
training pass. The original fitter rechecks every constraint and evaluates the
corrected state. No model module, tolerance, sample or objective is changed.
"""
import argparse
import copy
import json
import shutil
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'graph_pipeline'), str(ROOT / 'scripts/one_off')]


def correct(W):
    import torch
    I = torch.eye(W.shape[1], dtype=W.dtype, device=W.device)
    G = W.T @ W
    error = float((G-I).abs().max())
    if not torch.isfinite(W).all() or not 1e-12 < error <= 1e-10:
        raise ValueError(f'Not a bounded orthogonality-only roundoff correction: {error}')
    delta = W @ ((I-G)*0.5)
    relative = float(delta.norm()/W.norm())
    corrected = W + delta
    after = float((corrected.T @ corrected-I).abs().max())
    if after > 1e-12 or relative > 1e-10:
        raise ValueError(f'Correction failed unchanged constraint/perturbation guards: {after}, {relative}')
    return corrected, dict(before=error, after=after, relative_frobenius_change=relative)


def prepare(store, d, device):
    from explanatory_axes.multilevel import fit as F
    from explanatory_axes.multilevel.store import atomic_json, sha
    receipt = d/'final_roundoff_correction.json'
    if receipt.exists():
        rec = json.loads(receipt.read_text())
        if rec.get('prepared'):
            return rec
        # An interrupted preparation is replayed from immutable originals.
        with F._lock(d):
            for name, expected in rec['preserved_sha256'].items():
                src = Path(rec['preserved'])/name
                if sha(src) != expected:
                    raise ValueError('Preserved recovery input changed')
                shutil.copy2(src, d/name)
    with F._lock(d):
        done = F.read_done(d)
        if done is None or done['status'] != 'failed':
            raise ValueError('Only a preserved final failure is eligible')
        cfg = F.TrialConfig.from_dict(done['config'])
        state, extra, trace = F._open_checkpoint(cfg, d, device)
        cons = F.constraints(state)
        failures = done['fit']['failures']
        if not (cfg.visual and cfg.alpha > 0 and extra['tracker']['status'] == 'converged'
                and not extra['tracker']['rises'] and len(failures) == 1
                and failures[0].startswith('constraint violation')
                and cons['finite'] and cons['centring'] <= F.CONS_TOL
                and cons['whitening'] <= F.CONS_TOL):
            raise ValueError('Failure is not solely final orthogonality after convergence')
        W, correction = correct(state.W)
        preserved = d/'preserved_before_final_correction_20261007'
        preserved.mkdir(exist_ok=True)
        hashes = {}
        for name in ('checkpoint.pt', 'trace.json', 'done.json', 'config.json'):
            dst = preserved/name
            if not dst.exists():
                shutil.copy2(d/name, dst)
            hashes[name] = sha(dst)
            if hashes[name] != sha(d/name):
                raise ValueError(f'Preservation mismatch: {name}')
        rec = dict(correction=correction, original_constraints=cons, original_passes=extra['passes'],
                   original_tracker=copy.deepcopy(extra['tracker']), preserved=str(preserved),
                   preserved_sha256=hashes, implementation_sha256=sha(Path(__file__)), time=time.time(),
                   policy='final-state correction only; original convergence and all acceptance tolerances retained; selection reevaluated')
        extra = copy.deepcopy(extra)
        extra['final_roundoff_correction'] = rec
        atomic_json(receipt, dict(rec, prepared=False))
        F._save(d/'checkpoint.pt', replace(state, W=W), extra)
        # A non-final trace makes the original fitter run only its end checks:
        # the unchanged converged tracker prevents entry into run_passes.
        F._write_trace(d/'trace.json', cfg, extra, 'running')
        (d/'done.json').unlink()
        rec['prepared'] = True
        atomic_json(receipt, rec)
        return rec


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--prefix', required=True)
    a.add_argument('--batch', type=int, default=128)
    args = a.parse_args()
    logfile = ROOT/'v2_data/logs'/('mlaxes_finalize_'+args.prefix+'_20261007.log')
    sys.stdout = sys.stderr = open(logfile, 'a', buffering=1)
    print('Finalization started', time.strftime('%Y-%m-%d %H:%M:%S'), flush=True)
    import torch
    from explanatory_axes.multilevel import config as C, fit as F
    from explanatory_axes.multilevel.store import Store, atomic_json
    from explanatory_axes.multilevel.execution import run_resilient_trial
    from explanatory_axes.multilevel.certification import load_certifications
    import mlaxes_readahead_v2_20261003 as RA
    import mlaxes_initmemo_20261003 as MEMO
    from mlaxes_eval_tables_20261007 import install as cache_tables
    torch.set_num_threads(8)
    load_certifications()
    store = Store(C.generation('mlaxes_20261002'))
    store.verify('select')
    matches = list((store.out/'trials').glob(args.prefix+'*'))
    assert len(matches) == 1
    d = matches[0]
    assert RA.certified()
    correction = prepare(store, d, 'cuda:0')
    table_stats = cache_tables()
    cfg = F.TrialConfig.from_dict(json.loads((d/'config.json').read_text())['config'])
    provider = RA.provider_class()(store, readers=8, depth=24)
    provider.fit_batch = provider.eval_batch = args.batch
    scratch=Path('/media/jubooz/Data_1/mlaxes_eval_recovery_20261007')
    legacy=Path(MEMO.EVAL_ROOT)/cfg.hash()
    memo_root=Path(MEMO.EVAL_ROOT) if any(legacy.glob('part_*.pt')) and not (scratch/cfg.hash()).exists() else scratch
    memo = MEMO.EvalMemo(cfg.hash(), root=memo_root, log=lambda m: print(m, flush=True)).install()
    try:
        result = run_resilient_trial(store, cfg, device='cuda:0', provider=provider, decisive=True)
        assert result['status'] == 'converged', result['reason']
        assert result['passes'] == correction['original_passes'], 'Recovery performed training passes'
        result['final_roundoff_correction'] = correction
        from explanatory_axes.multilevel.store import sha
        result['evaluation_table_cache'] = dict(table_stats, implementation_sha256=sha(ROOT/'scripts/one_off/mlaxes_eval_tables_20261007.py'))
        result['fit']['objective_provenance'] = 'last original training pass; final roundoff correction recorded separately; selection evaluated on corrected state'
        result.pop('dir', None)
        atomic_json(d/'done.json', result)
        atomic_json(d/'finalization_verified.json', dict(status=result['status'], passes=result['passes'],
                    constraints=result['fit']['constraints'], selection=result['eval'].get('selection'),
                    no_extra_training_passes=True, time=time.time()))
        memo.flush()
        memo.clear()
        print(json.dumps(dict(trial=d.name, status=result['status'], passes=result['passes'])), flush=True)
    finally:
        memo.flush()


if __name__ == '__main__':
    main()
