#!/usr/bin/env python3
"""Real-data certification of the local_fast Gram route (Claude, 2026-10-11), CPU only, read-only (scratch fit paths).
(a) leiden_res1 context 150 (fit stream): G by local_fast.source_gram (moments.Accumulator on CPU) -> P_perp G P_perp Y
    against local.residual_operator(source, state, Y) on a random 6-column block (relative Frobenius difference);
    then the Gram route's rank-1 and rank-2 fits against local.fit_outside on the data (eigenvalues, subspace cosines).
(b) global fit stream: G from the stored moments -> the recorded, data-accepted global controls content-{64,256}: Rayleigh
    quotients against their recorded eigenvalues and the stage ratio max ||G v - theta v|| / ||G v|| under the Gram operator."""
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
    torch.set_num_threads(16); LF.BATCH_CAP = 0
    gen = replace(C.generation('mlaxes_20261002'), out=OUT, cold=COLD / 'cold'); store = Store(gen)
    key = json.loads((OUT / 'release' / 'freeze.json').read_text())['primary']; state = instrument(store, key, 'cpu')[0]
    out = {}
    root, _ = L.registered_contexts(); labels = np.load(root / 'leiden_res1.npy', mmap_mode='r')
    src = L.context_source(store, 'fit', labels, 150, batch_views=1024)
    t = time.time(); entry = LF.source_gram(src, state); tg = time.time() - t
    Y = torch.randn(state.W.shape[0], 6, generator=torch.Generator().manual_seed(7), dtype=torch.float64)
    t = time.time(); a = LF.gram_apply(entry['G'], state.W, Y); b = L.residual_operator(src, state, Y); td = time.time() - t
    out['context'] = dict(views=len(src.views), gram_seconds=tg, operator_rel_diff=float(torch.linalg.norm(a - b) / torch.linalg.norm(b)))
    for r in (1, 2):
        g, gr = LF.fit_outside_gram(src, state, r, SCR / f'gram{r}.npz')
        s, sr = L.fit_outside(src, state, r, SCR / f'stage{r}.npz', max_passes=300)
        out['context'][f'rank{r}'] = dict(gram_ratio=gr['trace'][-1]['max_relative_residual'], stage_converged=sr['converged'],
                                          stage_passes=len(sr['trace']), eig_rel=float(np.max(np.abs(np.array(gr['eigenvalues']) - np.array(sr['eigenvalues'])) / np.array(sr['eigenvalues']))),
                                          min_cos=float(torch.linalg.svdvals(g.T @ s).min()))
    print('context', json.dumps(out['context']), flush=True)
    LF._GRAMS.clear()
    t = time.time(); G, how = LF._global_gram(state); out['global'] = dict(load_seconds=time.time() - t)
    R = OUT / 'release/local/9cccd25cb955-7777ac27c7e4ac28/global'
    for r in (64, 256):
        with np.load(R / f'content-{r}.npz') as z:
            V = torch.from_numpy(z['vectors']).to(torch.float64); ev = z['eigenvalues']
        AV = LF.gram_apply(G, state.W, V)
        th = (V * AV).sum(0)
        ratio = torch.linalg.vector_norm(AV - V * th, dim=0) / torch.linalg.vector_norm(AV, dim=0)
        rec = json.loads((R / f'content-{r}.json').read_text())
        out['global'][f'content-{r}'] = dict(recorded_data_ratio=rec['trace'][-1]['max_relative_residual'], gram_ratio_max=float(ratio.max()),
                                             rayleigh_vs_recorded_rel=float(np.max(np.abs(th.numpy() - ev) / ev)))
    print('global', json.dumps(out['global']), flush=True)
    (SCR / 'gram_certification.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
