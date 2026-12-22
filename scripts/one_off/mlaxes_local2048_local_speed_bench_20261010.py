#!/usr/bin/env python3
"""Where does a local_extensions pass spend its time? (Claude, 2026-10-10; user: "Finish it", "Can you speed it up somehow?")

Read-only benchmark on the release workspace: the frozen primary state, the 'fit' stream views the stage uses, the flat
archive. (1) cold read throughput of archive.flat_batches on a fresh slice; (2) on the now-cached slice, local.residual_operator
(the outside-W operator of fit_outside, unchanged) at several batch sizes, with the relative difference of its output against
batch 16 (the stage's hard-coded size), which can differ only by summation order. Writes nothing to the workspace.
"""
import json, os, sys, time
from dataclasses import replace
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / 'graph_pipeline'), str(ROOT / 'scripts/one_off')]
OUT = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007'); COLD = Path('/media/jubooz/Data_1/mlaxes_local2048_release_20261007')
N = int(os.environ.get('BENCH_VIEWS', '65536')); SIZES = [int(x) for x in os.environ.get('BENCH_SIZES', '16,128,1024,4096').split(',')]


def main():
    from explanatory_axes.multilevel import config as C, archive as A, evaluate as E, identity as ID, local as L
    from explanatory_axes.multilevel.store import Store
    from explanatory_axes.multilevel.release_utils import instrument
    torch.set_num_threads(16)
    gen = replace(C.generation('mlaxes_20261002'), out=OUT, cold=COLD / 'cold'); store = Store(gen)
    dev = torch.device('cuda:0'); print('device', torch.cuda.get_device_name(0), flush=True)
    key = json.loads((OUT / 'release' / 'freeze.json').read_text())['primary']; state = instrument(store, key, dev)[0]
    views = ID.load_views(store, 'fit', stage='local_extensions'); print('fit views', len(views), flush=True)
    flat = A.open_flat(); amap = A.load_atom_map(store)
    rng = np.random.default_rng(0); starts = rng.choice(len(views) - N, 2, replace=False)
    cold = views.iloc[starts[0]:starts[0] + N].reset_index(drop=True); warm = views.iloc[starts[1]:starts[1] + N].reset_index(drop=True)

    def src(v, b):
        om = v['omega'].to_numpy(np.float64)
        return E.StreamSource('bench', v, lambda: A.flat_batches(flat, v, om, b, amap), int(store.gen.atom_dim))
    t = time.time(); nb = sum(1 for _ in src(cold, 1024).batches()); dt = time.time() - t
    print(f'cold read only, batch 1024: {N / dt:,.0f} views/s ({nb} batches, {dt:.1f} s)', flush=True)
    for _ in src(warm, 1024).batches(): pass                                   # cache the measured slice
    t = time.time(); [None for _ in src(warm, 16).batches()]; dt = time.time() - t
    print(f'warm read only, batch 16: {N / dt:,.0f} views/s', flush=True)
    g = torch.Generator(device=dev); g.manual_seed(0)
    q = torch.linalg.qr(L.project_out(state.W, torch.randn((state.W.shape[0], 9), generator=g, device=dev, dtype=torch.float64)), mode='reduced')[0]
    ref = None; out = {}
    for b in SIZES:
        torch.cuda.synchronize(); t = time.time(); r = L.residual_operator(src(warm, b), state, q); torch.cuda.synchronize(); dt = time.time() - t
        if ref is None: ref = r
        rel = float(torch.linalg.norm(r - ref) / torch.linalg.norm(ref))
        out[b] = dict(views_per_s=N / dt, seconds=dt, rel_diff_vs_first=rel, peak_gib=torch.cuda.max_memory_allocated() / 2**30)
        print(f'residual_operator batch {b}: {N / dt:,.0f} views/s ({dt:.1f} s), rel diff vs batch {SIZES[0]} {rel:.2e}, peak {out[b]["peak_gib"]:.1f} GiB', flush=True)
    print(json.dumps(dict(fit_views=len(views), sample=N, results=out)), flush=True)


if __name__ == '__main__':
    main()
