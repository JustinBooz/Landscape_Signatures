#!/usr/bin/env python3
"""Real-data certification of local_fast against local.py on the target card (Claude, 2026-10-10). Scratch outputs only.

(a) content: local_fast.fit_outside on region_h5_K10 label 0 (fit stream, batch 1024), rank 1 and 2, against the stage's
    converged rank-1 fit in the release directory (|cos|, eigenvalue) and against local.fit_outside at rank 2 (subspace overlap).
(b) configuration: local_fast.fit_configuration (batch 256, cached global solves) against local.fit_configuration (batch 16)
    on the same 4,096-view slice of the fit stream, rank 1, max_passes 3: B, pi, passes, status, wall time.
(c) held-out configuration losses of (b)'s fits on a 2,048-view selection slice: local_fast vs local.
"""
import json, os, sys, time
from dataclasses import replace
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / 'graph_pipeline'), str(ROOT / 'scripts/one_off')]
OUT = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007'); COLD = Path('/media/jubooz/Data_1/mlaxes_local2048_release_20261007')
SCR = Path(os.environ['CERT_SCRATCH']); SCR.mkdir(parents=True, exist_ok=True)


def main():
    from explanatory_axes.multilevel import config as C, archive as A, evaluate as E, identity as ID, local as L, local_fast as LF, model as M
    from explanatory_axes.multilevel.store import Store
    from explanatory_axes.multilevel.release_utils import instrument
    torch.set_num_threads(16); dev = torch.device('cuda:0'); print('device', torch.cuda.get_device_name(0), flush=True)
    gen = replace(C.generation('mlaxes_20261002'), out=OUT, cold=COLD / 'cold'); store = Store(gen)
    key = json.loads((OUT / 'release' / 'freeze.json').read_text())['primary']; state = instrument(store, key, dev)[0]
    out = {}
    # (a)
    root, _ = L.registered_contexts(); labels = np.load(root / 'region_h5_K10.npy', mmap_mode='r')
    src = L.context_source(store, 'fit', labels, 0, batch_views=1024)
    d = LF.stage_directory(store, key) / 'region_h5_K10-0-content'
    with np.load(d / 'rank1.npz') as z: ref = torch.as_tensor(z['vectors'], device=dev); ref_ev = float(z['eigenvalues'][0])
    t = time.time(); f1, r1 = LF.fit_outside(src, state, 1, SCR / 'c_rank1.npz'); s1 = time.time() - t
    cos = float(torch.abs(f1[:, 0] @ ref[:, 0]))
    out['content_rank1'] = dict(passes=len(r1['trace']), seconds=s1, abs_cos_vs_stage=cos, eig_rel=abs(r1['eigenvalues'][0] - ref_ev) / ref_ev,
                                stage_passes=len(json.loads((d / 'rank1.json').read_text())['trace']))
    print('content rank 1', out['content_rank1'], flush=True)
    t = time.time(); f2, r2 = LF.fit_outside(src, state, 2, SCR / 'c_rank2.npz'); s2 = time.time() - t
    src16 = L.context_source(store, 'fit', labels, 0, batch_views=16)
    t = time.time(); g2, q2 = L.fit_outside(src16, state, 2, SCR / 'c_rank2_stage.npz'); s2s = time.time() - t
    ov = torch.linalg.svdvals(f2.T @ g2).cpu().numpy()
    out['content_rank2'] = dict(passes=len(r2['trace']), seconds=s2, stage_passes=len(q2['trace']), stage_seconds=s2s,
                                overlap_singular_values=ov.tolist(), eig_rel=(np.abs(np.array(r2['eigenvalues']) - np.array(q2['eigenvalues'])) / np.array(q2['eigenvalues'])).tolist())
    print('content rank 2', out['content_rank2'], flush=True)
    # (b)
    views = ID.load_views(store, 'fit', stage='local_extensions'); s0 = int(np.random.default_rng(3).integers(0, len(views) - 4096))
    sl = views.iloc[s0:s0 + 4096].reset_index(drop=True); om = sl['omega'].to_numpy(np.float64); flat = A.open_flat(); amap = A.load_atom_map(store)
    mk = lambda b, nm: E.StreamSource(nm, sl, lambda: A.flat_batches(flat, sl, om, b, amap), int(store.gen.atom_dim), dict(batch_views=b))
    t = time.time(); fb, fr = LF.fit_configuration(mk(256, 'slice'), state, 1, SCR / 'cfg_fast.pt', max_passes=3); tf = time.time() - t
    t = time.time(); sb, sr = L.fit_configuration(mk(16, 'slice'), state, 1, SCR / 'cfg_stage.pt', max_passes=3); ts = time.time() - t
    rel = float(torch.linalg.norm(fb.B - sb.B) / torch.linalg.norm(sb.B))
    out['configuration'] = dict(fast_seconds=tf, stage_seconds=ts, speedup=ts / tf, B_rel_diff=rel, pi_equal=bool(torch.allclose(fb.pi, sb.pi, rtol=1e-12, atol=0)),
                                passes=(fr['passes'], sr['passes']), status=(fr['status'], sr['status']))
    print('configuration', out['configuration'], flush=True)
    # (c)
    sv = ID.load_views(store, 'selection', stage='local_extensions'); s1_ = int(np.random.default_rng(4).integers(0, len(sv) - 2048))
    ss = sv.iloc[s1_:s1_ + 2048].reset_index(drop=True); oms = ss['omega'].to_numpy(np.float64)
    sel = lambda b: E.StreamSource('sel', ss, lambda: A.flat_batches(flat, ss, oms, b, amap), int(store.gen.atom_dim), dict(batch_views=b))
    t = time.time(); lf = LF.configuration_losses(sel(256), state, fb); tlf = time.time() - t
    t = time.time(); ls = L.configuration_losses(sel(16), state, fb); tls = time.time() - t
    diff = {k: float(np.nanmax(np.abs(lf[k].to_numpy() - ls[k].to_numpy()) / np.maximum(np.abs(ls[k].to_numpy()), 1e-300))) for k in ('base', 'loss', 'mean_adjusted')}
    out['configuration_losses'] = dict(max_rel_diff=diff, fast_seconds=tlf, stage_seconds=tls, nan_pattern_equal=bool((lf['loss'].isna() == ls['loss'].isna()).all()))
    print('configuration losses', out['configuration_losses'], flush=True)
    (SCR / 'certification.json').write_text(json.dumps(out, indent=1)); print(json.dumps(out), flush=True)


if __name__ == '__main__':
    main()
