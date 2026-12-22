#!/usr/bin/env python3
"""Configuration setup by shared block LOBPCG against the stage's subspace iteration on real contexts (Claude, 2026-10-12):
setup scans, leading Ritz values, subspace agreement of the initial fields, and the final fit (50 field steps per pass) from
each setup: passes, F, field difference, time. Scratch outputs only."""
import dataclasses, json, sys, time
from dataclasses import replace
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / 'graph_pipeline')]
OUT = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007'); COLD = Path('/media/jubooz/Data_1/mlaxes_local2048_release_20261007')
SCR = Path(sys.argv[1]); SCR.mkdir(parents=True, exist_ok=True)


def main():
    from explanatory_axes.multilevel import config as C, local as L, local_fast as LF, model as M
    from explanatory_axes.multilevel.store import Store
    from explanatory_axes.multilevel.release_utils import instrument
    LF.THETA_DIR = SCR / 'theta'; LF.BATCH_DIR = SCR / 'batches'; LF.GRAM_DIR = SCR / 'grams'
    dev = torch.device('cuda:0'); torch.cuda.set_per_process_memory_fraction(0.30)
    gen = replace(C.generation('mlaxes_20261002'), out=OUT, cold=COLD / 'cold'); store = Store(gen)
    key = json.loads((OUT / 'release' / 'freeze.json').read_text())['primary']; state = instrument(store, key, 'cpu')[0]
    state = dataclasses.replace(state, **{f.name: getattr(state, f.name).to(dev) for f in dataclasses.fields(state) if torch.is_tensor(getattr(state, f.name))})
    root, _ = L.registered_contexts(); labels = np.load(root / 'source_x_region_h5_K10.npy', mmap_mode='r')
    for lab in (52, 49):
        src = L.context_source(store, 'fit', labels, lab, batch_views=256)
        for rank in (1, 2):
            res = {}
            for how in ('stage', 'lobpcg'):
                LF.CONFIG_INIT = how
                t = time.time(); fit, rec = LF.fit_configuration_implicit(src, state, rank, SCR / f'c{lab}_r{rank}_{how}.pt'); dt = time.time() - t
                F = float(torch.load(SCR / f'c{lab}_r{rank}_{how}.pt', map_location='cpu', weights_only=False)['extra']['tracker']['series']['F'][-1])
                res[how] = dict(rec=rec, F=F, t=dt, B=fit.B.detach().cpu())
            a, b = res['stage'], res['lobpcg']
            ia, ib = a['rec']['init'], b['rec']['init']
            print(f"context {lab} rank {rank}: setup scans stage {ia['iterations']} / lobpcg {ib.get('scans')} (shared {ib['shared_subspace']['reused']}); "
                  f"ritz rel {abs(ib['ritz'][0] - ia['ritz'][0]) / abs(ia['ritz'][0]):.1e}; passes {a['rec']['passes']}/{b['rec']['passes']}; "
                  f"F rel {(b['F'] - a['F']) / abs(a['F']):+.1e}; field diff {float(torch.linalg.norm(b['B'] - a['B']) / torch.linalg.norm(a['B'])):.1e}; "
                  f"time {a['t']:.0f}/{b['t']:.0f} s", flush=True)


if __name__ == '__main__':
    main()
