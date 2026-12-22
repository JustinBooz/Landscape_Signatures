#!/usr/bin/env python3
"""Profile local.fit_configuration (unchanged) on a 1,024-view slice of the 'fit' stream, batch 64, rank 1, max_passes 1
(Claude, 2026-10-10). Scratch output only. Prints the operators that take the most CUDA and CPU time, plus a wall-clock
split per phase from instrumented wrappers (residual_configuration, token_moments, init_B, fixed_dense, run_passes)."""
import json, os, sys, time
from dataclasses import replace
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / 'graph_pipeline'), str(ROOT / 'scripts/one_off')]
OUT = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007'); COLD = Path('/media/jubooz/Data_1/mlaxes_local2048_release_20261007')
N = int(os.environ.get('BENCH_VIEWS', '1024')); B = int(os.environ.get('BENCH_BATCH', '64')); SCR = Path(os.environ['BENCH_SCRATCH'])


def main():
    from explanatory_axes.multilevel import config as C, archive as A, evaluate as E, identity as ID, local as L, model as M, local_fast as LF
    from explanatory_axes.multilevel.store import Store
    from explanatory_axes.multilevel.release_utils import instrument
    torch.set_num_threads(16); dev = torch.device('cuda:0'); print('device', torch.cuda.get_device_name(0), flush=True)
    gen = replace(C.generation('mlaxes_20261002'), out=OUT, cold=COLD / 'cold'); store = Store(gen)
    key = json.loads((OUT / 'release' / 'freeze.json').read_text())['primary']; state = instrument(store, key, dev)[0]
    views = ID.load_views(store, 'fit', stage='local_extensions'); start = int(np.random.default_rng(2).integers(0, len(views) - N))
    sl = views.iloc[start:start + N].reset_index(drop=True); om = sl['omega'].to_numpy(np.float64); flat = A.open_flat(); amap = A.load_atom_map(store)
    for _ in A.flat_batches(flat, sl, om, B, amap): pass
    src = E.StreamSource('prof', sl, lambda: A.flat_batches(flat, sl, om, B, amap), int(store.gen.atom_dim), dict(batch_views=B))
    timing = {}
    def wrap(mod, name):
        f = getattr(mod, name)
        def g(*a, **k):
            torch.cuda.synchronize(); t = time.time(); r = f(*a, **k); torch.cuda.synchronize()
            timing[name] = timing.get(name, 0) + time.time() - t; timing[name + '_calls'] = timing.get(name + '_calls', 0) + 1; return r
        setattr(mod, name, g)
    for name in ('residual_configuration', 'global_theta'): wrap(LF, name)
    for name in ('token_moments', 'init_B', 'fixed_dense', 'run_passes', 'view_solve', 'as_torch'): wrap(M, name)
    from torch.profiler import profile, ProfilerActivity
    t = time.time()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        st, rec = LF.fit_configuration(src, state, 1, SCR / 'prof.pt', max_passes=1)
    torch.cuda.synchronize(); wall = time.time() - t
    print(f'wall {wall:.1f} s for {N} views, batch {B}; passes {rec["passes"]}', flush=True)
    print('phase seconds (nested; view_solve and as_torch also inside the others):', json.dumps({k: round(v, 2) if isinstance(v, float) else v for k, v in timing.items()}), flush=True)
    print(prof.key_averages().table(sort_by='cuda_time_total', row_limit=25), flush=True)
    print(prof.key_averages().table(sort_by='cpu_time_total', row_limit=15), flush=True)


if __name__ == '__main__':
    main()
