#!/usr/bin/env python3
"""Real-data check of local_fast.residual_operator (sparse products) against local.residual_operator (Claude, 2026-10-11):
fit stream of context leiden_res1-150, a random 16-column block; relative Frobenius difference and timings. CPU, read-only."""
import json, sys, time
from dataclasses import replace
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / 'graph_pipeline')]
OUT = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007'); COLD = Path('/media/jubooz/Data_1/mlaxes_local2048_release_20261007')


def main():
    from explanatory_axes.multilevel import config as C, local as L, local_fast as LF
    from explanatory_axes.multilevel.store import Store
    from explanatory_axes.multilevel.release_utils import instrument
    torch.set_num_threads(16); LF.BATCH_CAP = 0
    gen = replace(C.generation('mlaxes_20261002'), out=OUT, cold=COLD / 'cold'); store = Store(gen)
    key = json.loads((OUT / 'release' / 'freeze.json').read_text())['primary']; state = instrument(store, key, 'cpu')[0]
    root, _ = L.registered_contexts(); labels = np.load(root / 'leiden_res1.npy', mmap_mode='r')
    src = L.context_source(store, 'fit', labels, 150, batch_views=1024).cache()
    Y = torch.randn(state.W.shape[0], 16, generator=torch.Generator().manual_seed(11), dtype=torch.float64)
    t = time.time(); a = L.residual_operator(src, state, Y); ts = time.time() - t
    t = time.time(); b = LF.residual_operator(src, state, Y); tf = time.time() - t
    print(json.dumps(dict(views=len(src.views), rel=float(torch.linalg.norm(a - b) / torch.linalg.norm(a)), stage_s=ts, sparse_s=tf)))


if __name__ == '__main__':
    main()
