#!/usr/bin/env python3
"""Cost of the configuration route of local_extensions (Claude, 2026-10-10). local.fit_configuration unchanged, on a fixed
slice of the 'fit' stream, rank 1, max_passes 3, at batch sizes 16 (the stage's) and 1024; outputs to a scratch directory
outside the workspace. Reports wall time, passes recorded, views/s per pass-equivalent, and the agreement of the two fits."""
import json, os, sys, time, tempfile
from dataclasses import replace
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / 'graph_pipeline'), str(ROOT / 'scripts/one_off')]
OUT = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007'); COLD = Path('/media/jubooz/Data_1/mlaxes_local2048_release_20261007')
N = int(os.environ.get('BENCH_VIEWS', '32768')); SCR = Path(os.environ['BENCH_SCRATCH'])


def main():
    from explanatory_axes.multilevel import config as C, archive as A, evaluate as E, identity as ID, local as L, model as M
    from explanatory_axes.multilevel.store import Store
    from explanatory_axes.multilevel.release_utils import instrument
    torch.set_num_threads(16); dev = torch.device('cuda:0'); print('device', torch.cuda.get_device_name(0), flush=True)
    gen = replace(C.generation('mlaxes_20261002'), out=OUT, cold=COLD / 'cold'); store = Store(gen)
    key = json.loads((OUT / 'release' / 'freeze.json').read_text())['primary']; state = instrument(store, key, dev)[0]
    views = ID.load_views(store, 'fit', stage='local_extensions'); start = int(np.random.default_rng(1).integers(0, len(views) - N))
    sl = views.iloc[start:start + N].reset_index(drop=True); om = sl['omega'].to_numpy(np.float64); flat = A.open_flat(); amap = A.load_atom_map(store)
    for _ in A.flat_batches(flat, sl, om, 1024, amap): pass
    res = {}
    for b in [int(x) for x in os.environ.get("BENCH_SIZES", "128,16").split(",")]:
        src = E.StreamSource(f'bench{b}', sl, lambda b=b: A.flat_batches(flat, sl, om, b, amap), int(store.gen.atom_dim))
        path = SCR / f'cfg_b{b}.pt'; torch.cuda.synchronize(); t = time.time()
        st, rec = L.fit_configuration(src, state, 1, path, max_passes=3); torch.cuda.synchronize(); dt = time.time() - t
        res[b] = dict(seconds=dt, passes=rec['passes'], status=rec['status'], peak_gib=torch.cuda.max_memory_allocated() / 2**30, B=st.B.detach().cpu().numpy())
        print(f'batch {b}: {dt:.1f} s, passes {rec["passes"]}, status {rec["status"]}, peak {res[b]["peak_gib"]:.1f} GiB', flush=True)
    k = sorted(res); d = float(np.linalg.norm(res[k[0]]['B'] - res[k[-1]]['B']) / max(np.linalg.norm(res[k[0]]['B']), 1e-300))
    print(json.dumps(dict(views=N, rel_diff_B=d, **{str(b): {k: v for k, v in r.items() if k != 'B'} for b, r in res.items()})), flush=True)


if __name__ == '__main__':
    main()
