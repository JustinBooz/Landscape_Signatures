#!/usr/bin/env python3
"""Warm-started configuration fits against the cold-started ones on a real climbing context (Claude, 2026-10-13; user: implement
the warm start). Context source_x_region_h5_K10-56 (fit stream): for r in 4, 8, 16 a scratch folder holds copies of the
production cold fit of rank r/2 only; local_fast.fit_configuration_implicit with CONFIG_WARM_MIN_RANK=2 fits rank r from it.
Compared with the production cold fit of rank r: final F, passes, setup scans, time. Production files are only read."""
import dataclasses, json, shutil, sys, time
from dataclasses import replace
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / 'graph_pipeline')]
OUT = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007'); COLD = Path('/media/jubooz/Data_1/mlaxes_local2048_release_20261007')
SCR = Path(sys.argv[1]); SCR.mkdir(parents=True, exist_ok=True)
P = OUT / 'release/local/9cccd25cb955-7777ac27c7e4ac28/source_x_region_h5_K10-56-configuration'


def F_of(pt):
    return float(torch.load(pt, map_location='cpu', weights_only=False)['extra']['tracker']['series']['F'][-1])


def main():
    from explanatory_axes.multilevel import config as C, local as L, local_fast as LF
    from explanatory_axes.multilevel.store import Store
    from explanatory_axes.multilevel.release_utils import instrument
    LF.BATCH_DIR = SCR / 'batches'; LF.GRAM_DIR = SCR / 'grams'; LF.CONFIG_WARM_MIN_RANK = 2
    dev = torch.device('cuda:0'); torch.cuda.set_per_process_memory_fraction(0.30)
    gen = replace(C.generation('mlaxes_20261002'), out=OUT, cold=COLD / 'cold'); store = Store(gen)
    key = json.loads((OUT / 'release' / 'freeze.json').read_text())['primary']; state = instrument(store, key, 'cpu')[0]
    state = dataclasses.replace(state, **{f.name: getattr(state, f.name).to(dev) for f in dataclasses.fields(state) if torch.is_tensor(getattr(state, f.name))})
    root, _ = L.registered_contexts(); labels = np.load(root / 'source_x_region_h5_K10.npy', mmap_mode='r')
    for lab in (52, 49):
        src = L.context_source(store, 'fit', labels, lab, batch_views=256); cold = SCR / f'c{lab}_cold'; cold.mkdir(exist_ok=True)
        print('context', lab, 'views', len(src.views), flush=True)
        LF.CONFIG_WARM_MIN_RANK = 0; ct = {}
        for r in (1, 2, 4, 8):
            t = time.time(); _, rec = LF.fit_configuration_implicit(src, state, r, cold / f'rank{r}.pt'); ct[r] = (time.time() - t, rec)
        LF.CONFIG_WARM_MIN_RANK = 2
        for r in (4, 8):
            d = SCR / f'c{lab}_warm{r}'; d.mkdir(exist_ok=True)
            for ext in ('.pt', '.json'):
                shutil.copy2(cold / f'rank{r // 2}{ext}', d / f'rank{r // 2}{ext}')
            t = time.time(); _, rec = LF.fit_configuration_implicit(src, state, r, d / f'rank{r}.pt'); dt = time.time() - t
            Fw, Fc = F_of(d / f'rank{r}.pt'), F_of(cold / f'rank{r}.pt'); crec = ct[r][1]
            print(f"context {lab} rank {r}: warm passes {rec['passes']} setup scans {rec['init'].get('scans')} {dt:.0f} s | cold passes {crec['passes']} "
                  f"setup scans {crec['init'].get('scans')} {ct[r][0]:.0f} s | F warm {Fw:.12f} cold {Fc:.12f} rel {(Fw - Fc) / abs(Fc):+.2e}", flush=True)

if __name__ == '__main__':
    main()
