#!/usr/bin/env python3
"""Configuration fits with several MM field steps per data pass against one (the stage's call) on real contexts (Claude,
2026-10-12). Same objective, stall rule (rel 1e-5 x 3 passes), pass limit 100 and initialisation; every MM step accepted
only if the evaluated objective does not rise. Reports passes, status, final F, field agreement and time. Scratch outputs."""
import json, sys, time
from dataclasses import replace
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / 'graph_pipeline')]
OUT = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007'); COLD = Path('/media/jubooz/Data_1/mlaxes_local2048_release_20261007')
SCR = Path(sys.argv[1]); SCR.mkdir(parents=True, exist_ok=True)


def main():
    from explanatory_axes.multilevel import config as C, local as L, local_fast as LF
    from explanatory_axes.multilevel.store import Store
    from explanatory_axes.multilevel.release_utils import instrument
    LF.THETA_DIR = SCR / 'theta'; LF.BATCH_DIR = SCR / 'batches'; LF.GRAM_DIR = SCR / 'grams'
    dev = torch.device('cuda:0'); torch.cuda.set_per_process_memory_fraction(0.35)
    gen = replace(C.generation('mlaxes_20261002'), out=OUT, cold=COLD / 'cold'); store = Store(gen)
    key = json.loads((OUT / 'release' / 'freeze.json').read_text())['primary']; state = instrument(store, key, 'cpu')[0]
    import dataclasses
    state = dataclasses.replace(state, **{f.name: getattr(state, f.name).to(dev) for f in dataclasses.fields(state)
                                          if torch.is_tensor(getattr(state, f.name))})
    root, _ = L.registered_contexts(); labels = np.load(root / 'source_x_region_h5_K10.npy', mmap_mode='r'); out = {}
    for lab in (52, 49):
        src = L.context_source(store, 'fit', labels, lab, batch_views=256)
        for rank in (1, 2):
            res = {}
            for iters in (1, 10, 50):
                LF.CONFIG_B_ITERS = iters; LF.CONFIG_B_REL_STOP = 1e-10 if iters > 1 else 0.0
                t = time.time(); fit, rec = LF.fit_configuration_implicit(src, state, rank, SCR / f'c{lab}_r{rank}_i{iters}.pt'); dt = time.time() - t
                F = float(torch.load(SCR / f'c{lab}_r{rank}_i{iters}.pt', map_location='cpu', weights_only=False)['extra']['tracker']['series']['F'][-1])
                res[iters] = dict(passes=rec['passes'], status=rec['status'], F=F, seconds=dt, B=fit.B.detach().cpu())
            ref = res[1]
            for iters, r in res.items():
                Bd = float(torch.linalg.norm(r['B'] - ref['B']) / torch.linalg.norm(ref['B']))
                print(f'context {lab} rank {rank} iters {iters}: passes {r["passes"]} {r["status"]} F {r["F"]:.10f} '
                      f'(vs 1 step: {(r["F"] - ref["F"]) / abs(ref["F"]):+.2e}) field diff {Bd:.2e} time {r["seconds"]:.0f} s', flush=True)
            out[f'{lab}-{rank}'] = {k: {kk: vv for kk, vv in v.items() if kk != 'B'} for k, v in res.items()}
    (SCR / 'mmiters.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
