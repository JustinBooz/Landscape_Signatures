#!/usr/bin/env python3
"""Pre-compute the primary instrument's place-calibration datasets on the idle card (user 2026-10-07: use the 4090). Identical
calls to those place_calibrate.calibrate_model makes (selection / calibration x footprint / intact), on the same scoped Store,
the same frozen two-component state and the same code, so the calibrate stage reuses the per-batch shards by identity
(place_calibrate.dataset checks identity + file identity). No receipt, no selection, no test block (streams 'selection' and
'calibration' only)."""
import os, sys, json, time
from dataclasses import replace
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'graph_pipeline'), str(ROOT / 'scripts/one_off')]
OUT = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007'); COLD = Path('/media/jubooz/Data_1/mlaxes_local2048_release_20261007')

def main():
    import torch; torch.set_num_threads(int(os.environ.get('MLAXES_THREADS', '6')))
    from explanatory_axes.multilevel import config as C, place_calibrate as PC
    from explanatory_axes.multilevel.store import Store, atomic_json
    from explanatory_axes.multilevel.certification import load_certifications
    from mlaxes_local2048_scope_20261007 import install
    load_certifications(); install()
    gen = replace(C.generation('mlaxes_20261002'), out=OUT, cold=COLD / 'cold', root_cap_bytes=70 << 30); store = Store(gen)
    final = json.loads((OUT / 'production' / 'final.json').read_text()); key = final['primary']
    assert final['models'][key].get('kind') == 'two_component', 'primary is not the two-component instrument'
    name = torch.cuda.get_device_name(0); assert '4090' in name, f'must run on the 4090; got {name}'
    t0 = time.time(); print(f'[{time.strftime("%H:%M:%S")}] place-calibration prebuild for {key[:12]} on {name}', flush=True)
    index = PC.training_support(store)
    done = {}
    for reference in ('footprint', 'intact'):
        for stream in ('selection', 'calibration'):
            t1 = time.time(); rec = PC.dataset(store, key, stream, 'cuda', index, reference)
            done[f'{stream}/{reference}'] = dict(seconds=time.time() - t1, captures=rec.get('captures'), files=len(rec.get('files', [])))
            print(f'[{time.strftime("%H:%M:%S")}] {stream}/{reference}: {done[f"{stream}/{reference}"]}', flush=True)
            atomic_json(OUT / 'calibration' / 'place_prebuild_20261007.json', dict(primary=key, done=done, seconds=time.time() - t0))
    print(f'[{time.strftime("%H:%M:%S")}] all four place-calibration datasets in place ({(time.time()-t0)/3600:.2f} h)', flush=True)

if __name__ == '__main__': main()
