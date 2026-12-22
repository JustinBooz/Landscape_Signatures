#!/usr/bin/env python3
"""Real-data certification of the implicit configuration engine (local_fast.fit_configuration_implicit) against the stage's
local.fit_configuration on the target card (Claude, 2026-10-10). Scratch outputs only.

Same 4,096-view slice of the fit stream as mlaxes_local2048_local_fast_certify_20261010.py (rng 3), rank 1, max_passes 3;
the stage's fit is read from that run's scratch (cfg_stage.pt/.json). Reports B relative difference, passes, status,
initialisation iterations, objective trace, wall time; then the implicit pass time per view for a 32,768-view slice.
"""
import json, os, sys, time
from dataclasses import replace
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / 'graph_pipeline'), str(ROOT / 'scripts/one_off')]
OUT = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007'); COLD = Path('/media/jubooz/Data_1/mlaxes_local2048_release_20261007')
SCR = Path(os.environ['CERT_SCRATCH']); REF = Path(os.environ['CERT_REFERENCE'])


def main():
    from explanatory_axes.multilevel import config as C, archive as A, evaluate as E, identity as ID, local_fast as LF, model as M
    from explanatory_axes.multilevel.store import Store
    from explanatory_axes.multilevel.release_utils import instrument
    LF.THETA_DIR = SCR / 'theta'
    torch.set_num_threads(16); dev = torch.device('cuda:0'); print('device', torch.cuda.get_device_name(0), flush=True)
    gen = replace(C.generation('mlaxes_20261002'), out=OUT, cold=COLD / 'cold'); store = Store(gen)
    key = json.loads((OUT / 'release' / 'freeze.json').read_text())['primary']; state = instrument(store, key, dev)[0]
    views = ID.load_views(store, 'fit', stage='local_extensions'); flat = A.open_flat(); amap = A.load_atom_map(store)
    s0 = int(np.random.default_rng(3).integers(0, len(views) - 4096)); sl = views.iloc[s0:s0 + 4096].reset_index(drop=True)
    om = sl['omega'].to_numpy(np.float64)
    src = E.StreamSource('slice', sl, lambda: A.flat_batches(flat, sl, om, 256, amap), int(store.gen.atom_dim), dict(batch_views=256))
    stage, _, _ = M.load_checkpoint(REF / 'cfg_stage.pt', dev); srec = json.loads((REF / 'cfg_stage.json').read_text())
    torch.cuda.reset_peak_memory_stats(); t = time.time()
    fit, rec = LF.fit_configuration_implicit(src, state, 1, SCR / 'cfg_implicit.pt', max_passes=3); ti = time.time() - t
    out = dict(implicit_seconds=ti, peak_gib=torch.cuda.max_memory_allocated() / 2**30,
               B_rel_diff=float(torch.linalg.norm(fit.B - stage.B) / torch.linalg.norm(stage.B)),
               passes=(rec['passes'], srec['passes']), status=(rec['status'], srec['status']),
               init_iterations=(rec['init']['iterations'], srec['init']['iterations']),
               trace_rel_diff=float(np.max(np.abs(np.array(rec['trace']) - np.array(srec['trace'])) / np.maximum(np.abs(np.array(srec['trace'])), 1e-300))))
    print('implicit vs stage', json.dumps(out), flush=True)
    # pass cost on a larger slice: rows cached on the first pass, then one implicit pass timed
    s1 = int(np.random.default_rng(5).integers(0, len(views) - 32768)); big = views.iloc[s1:s1 + 32768].reset_index(drop=True); omb = big['omega'].to_numpy(np.float64)
    bsrc = E.StreamSource('big', big, lambda: A.flat_batches(flat, big, omb, 256, amap), int(store.gen.atom_dim), dict(batch_views=256))
    cache = LF.ThetaCache(bsrc, state, kind='rows')
    def pairs():
        off = 0
        for k, b in enumerate(bsrc.batches()):
            tb = M.as_torch(b, dev); r = cache.get(k, off, tb); off += tb.V; yield tb, r
    with torch.no_grad():
        t = time.time(); pi = LF.implicit_pi(pairs, dev); t_rows = time.time() - t
        ls = M.State(torch.eye(state.H, dtype=torch.float64, device=dev), fit.B.clone(), torch.zeros((64, state.H), dtype=torch.float64, device=dev),
                     torch.zeros(state.H, dtype=torch.float64, device=dev), pi, replace(state.pen, alpha=0., beta=0., lambda_f=0.))
        mat = lambda: (LF.residual_configuration(tb, state, r[:, :state.H + state.Q]) for tb, r in pairs())
        t = time.time(); fx = LF.implicit_fixed(pairs, mat, state, ls, bsrc); t_fixed = time.time() - t
        t = time.time(); LF.implicit_pass_stats(pairs, state, ls, fx); torch.cuda.synchronize(); t_pass = time.time() - t
        t = time.time(); LF.implicit_residual_apply(pairs, state, replace(ls, B=ls.B[:, :, :0]), torch.randn(64, state.H, 9, dtype=torch.float64, device=dev)); torch.cuda.synchronize(); t_apply = time.time() - t
    cost = dict(views=32768, first_pass_with_global_solves_s=t_rows, fixed_once_s=t_fixed, implicit_pass_s=t_pass, init_apply_s=t_apply,
                pass_ms_per_1k_views=1000 * t_pass / 32.768, projected_family_pass_min=t_pass / 32768 * 11.2e6 / 60)
    print('implicit cost', json.dumps(cost), flush=True)
    (SCR / 'implicit_certification.json').write_text(json.dumps(dict(compare=out, cost=cost), indent=1))


if __name__ == '__main__':
    main()
