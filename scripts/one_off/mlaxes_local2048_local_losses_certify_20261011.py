#!/usr/bin/env python3
"""Real-data check of local_fast.content_losses (base once per source, CSR projections) against local.content_losses
(Claude, 2026-10-11). Selection source of context leiden_res1-150; vectors = the recorded global content controls of ranks
4 and 64. CPU only, read-only. Reports the largest relative difference per column and both timings."""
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
    sel = L.context_source(store, 'selection', labels, 150, batch_views=1024); out = dict(views=len(sel.views))
    G = OUT / 'release/local/9cccd25cb955-7777ac27c7e4ac28/global'
    for r in (4, 64):
        with np.load(G / f'content-{r}.npz') as z:
            v = torch.from_numpy(z['vectors']).to(torch.float64)
        t = time.time(); ref = L.content_losses(sel, state, v); ts = time.time() - t
        t = time.time(); got = LF.content_losses(sel, state, v); tf = time.time() - t
        t = time.time(); LF.content_losses(sel, state, v); tf2 = time.time() - t
        rel = {c: float(np.nanmax(np.abs(got[c].to_numpy() - ref[c].to_numpy()) / np.maximum(np.abs(ref[c].to_numpy()), 1e-300))) for c in ('base', 'loss')}
        out[f'rank{r}'] = dict(rel=rel, same_captures=bool(np.array_equal(got.capture_id, ref.capture_id)), stage_s=ts, fast_first_s=tf, fast_cached_base_s=tf2)
        print(r, json.dumps(out[f'rank{r}']), flush=True)
    print(json.dumps(out))


if __name__ == '__main__':
    main()
