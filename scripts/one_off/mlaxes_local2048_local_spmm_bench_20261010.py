#!/usr/bin/env python3
"""y_t = W^T x_t for every token of a batch: model._tok_dots(tb, W, float64) (gather + index_add) against a float64 CSR x dense
product (torch.sparse_csr_tensor @ W, cuSPARSE). Same products, other summation order; reports the relative difference and
the time per 1,000 views (Claude, 2026-10-10). Read-only."""
import json, os, sys, time
from dataclasses import replace
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / 'graph_pipeline'), str(ROOT / 'scripts/one_off')]
OUT = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007'); COLD = Path('/media/jubooz/Data_1/mlaxes_local2048_release_20261007')


def main():
    from explanatory_axes.multilevel import config as C, archive as A, identity as ID, model as M
    from explanatory_axes.multilevel.store import Store
    from explanatory_axes.multilevel.release_utils import instrument
    dev = torch.device('cuda:0'); print('device', torch.cuda.get_device_name(0), flush=True)
    gen = replace(C.generation('mlaxes_20261002'), out=OUT, cold=COLD / 'cold'); store = Store(gen)
    key = json.loads((OUT / 'release' / 'freeze.json').read_text())['primary']; state = instrument(store, key, 'cpu')[0]
    views = ID.load_views(store, 'fit', stage='local_extensions'); s0 = int(np.random.default_rng(9).integers(0, len(views) - 4096))
    sl = views.iloc[s0:s0 + 4096].reset_index(drop=True); flat = A.open_flat(); amap = A.load_atom_map(store)
    batches = [M.as_torch(b, dev) for b in A.flat_batches(flat, sl, sl['omega'].to_numpy(np.float64), 256, amap)]
    W = state.W.to(dev, torch.float64)
    def spmm(tb):
        X = torch.sparse_csr_tensor(tb.indptr, tb.idx, tb.val.to(torch.float64), size=(tb.T, W.shape[0]))
        return X @ W
    spmm(batches[0]); torch.cuda.synchronize(); tg = ts = 0.0; rel = mx = 0.0
    for tb in batches:
        torch.cuda.synchronize(); t = time.time(); r = M._tok_dots(tb, W, torch.float64, cell=False); torch.cuda.synchronize(); tg += time.time() - t
        t = time.time(); o = spmm(tb); torch.cuda.synchronize(); ts += time.time() - t
        rel = max(rel, float(torch.linalg.norm(o - r) / torch.linalg.norm(r))); mx = max(mx, float((o - r).abs().max() / r.abs().max()))
        del r, o; torch.cuda.empty_cache()
    print(json.dumps(dict(views=4096, gather_s=tg, spmm_s=ts, speedup=tg / ts, rel_fro=rel, rel_max=mx,
                          gather_ms_per_1k=1000 * tg / 4.096, spmm_ms_per_1k=1000 * ts / 4.096)), flush=True)


if __name__ == '__main__':
    main()
