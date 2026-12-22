#!/usr/bin/env python3
"""Second-card worker for the local_extensions stage (Claude, 2026-10-10; user "Finish it", "Can you speed it up somehow?").

Fits, with the stage's own engine (local_fast, certified with the release preflight) and into the stage's own paths, models
the stage needs regardless of any test outcome, so the stage (main process, card 0) finds them converged and only evaluates:
  1. the shared global configuration controls, ranks 1 and 2 (the content sweep of the stage runs meanwhile);
  2. then, walking the registered contexts from the last one backwards, the local fits at ranks 1 and 2 of both routes
     (every context fits rank 1 and rank 2; higher ranks and half fits depend on the stage's tests and stay with the stage).
Exclusive claims (<fit>.claim) keep the two processes from fitting the same model; the worker stops when it reaches contexts
whose fits the stage already holds, or when the stage writes claims.json. It writes no ledger, no test, no receipt.
"""
import json, os, sys, time
from dataclasses import replace
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / 'graph_pipeline'), str(ROOT / 'scripts/one_off')]
OUT = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007'); COLD = Path('/media/jubooz/Data_1/mlaxes_local2048_release_20261007')


def log(m):
    print(f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] local_worker: {m}', flush=True)


def main():
    import torch
    from explanatory_axes.multilevel import config as C, evaluate as E, local as L, local_fast as LF
    from explanatory_axes.multilevel.store import Store, sha
    from explanatory_axes.multilevel.release_utils import instrument
    from explanatory_axes.multilevel.certify_release import verify
    verify()                                                     # the same certified implementation as the stage
    torch.set_num_threads(int(os.environ.get('MLAXES_THREADS', '8')))
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '1', 'the worker runs on the 4090 (card 1)'
    dev = torch.device('cuda:0'); log(f'device {torch.cuda.get_device_name(0)}; engine {sha(Path(LF.__file__))[:12]}')
    gen = replace(C.generation('mlaxes_20261002'), out=OUT, cold=COLD / 'cold'); store = Store(gen)
    key = json.loads((OUT / 'release' / 'freeze.json').read_text())['primary']; state = instrument(store, key, dev)[0]
    directory = LF.stage_directory(store, key); (directory / 'global').mkdir(parents=True, exist_ok=True)
    frozen = directory / 'claims.json'
    stop = lambda: frozen.exists()
    routes = [r for r in os.environ.get('MLAXES_WORKER_ROUTES', 'content,configuration').split(',') if r]
    log(f'routes {routes}')
    gsrc = E.stream_source(store, 'fit', LF.BATCH_CONFIG)
    for rank in ((1, 2) if 'configuration' in routes else ()):
        if stop(): return
        t = time.time(); _, rec = LF.ROUTES['configuration']['fit'](gsrc, state, rank, directory / 'global' / f'configuration-{rank}.pt')
        log(f'global configuration rank {rank}: status {rec["status"]}, passes {rec["passes"]}, {time.time() - t:.0f} s')
    root, contexts = L.registered_contexts()
    for family, label, name in reversed(contexts):
        labels = np.load(root / f'{family}.npy', mmap_mode='r')
        for route in routes:
            R = LF.ROUTES[route]; cid = f'{family}-{label}-{route}'; d = directory / cid
            if stop(): return
            if (d / 'development.json').exists():         # the stage has reached this context-route
                if route == routes[-1]:                   # the stage's last sweep runs forward: everything before is its own
                    log(f'{cid}: the stage holds this context; worker done'); return
                continue
            d.mkdir(exist_ok=True)
            try:
                src = L.context_source(store, 'fit', labels, label, batch_views=R['batch'])
                if len(src.views) == 0:
                    continue
                for rank in (1, 2):
                    p = d / f'rank{rank}{R["ext"]}'; t = time.time()
                    if route == 'content':
                        _, rec = LF.fit_outside(src, state, rank, p, directory=directory)
                    else:
                        _, rec = LF.ROUTES['configuration']['fit'](src, state, rank, p)
                    log(f'{cid} rank {rank}: converged {rec.get("converged")}, {time.time() - t:.0f} s')
            except (torch.cuda.OutOfMemoryError, torch.linalg.LinAlgError) as e:
                log(f'{cid}: {type(e).__name__} {e}; left to the stage'); torch.cuda.empty_cache()
    log('all contexts visited')


if __name__ == '__main__':
    main()
