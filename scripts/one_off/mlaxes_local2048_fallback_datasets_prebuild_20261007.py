#!/usr/bin/env python3
"""After the place-calibration prebuild, pre-compute the three fallback models' mask-calibration dataset shards
(calibrate.dataset for streams 'selection' and 'calibration') on the 4090, so the queued fallback addendum reuses them by
identity. Same scoped Store, same instruments (final.json), same code; no receipt, no test block."""
import os, sys, json, time, subprocess
from dataclasses import replace
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'graph_pipeline'), str(ROOT / 'scripts/one_off')]
OUT = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007'); COLD = Path('/media/jubooz/Data_1/mlaxes_local2048_release_20261007')

def main():
    while subprocess.run(['systemctl', '--user', 'is-active', '--quiet', 'mlaxes-local2048-place-prebuild-20261007.service']).returncode == 0:
        time.sleep(120)
    import torch; torch.set_num_threads(int(os.environ.get('MLAXES_THREADS', '6')))
    from explanatory_axes.multilevel import config as C, calibrate as CAL
    from explanatory_axes.multilevel.store import Store, atomic_json
    from explanatory_axes.multilevel.certification import load_certifications
    from mlaxes_local2048_scope_20261007 import install
    load_certifications(); install()
    gen = replace(C.generation('mlaxes_20261002'), out=OUT, cold=COLD / 'cold', root_cap_bytes=70 << 30); store = Store(gen)
    final = json.loads((OUT / 'production' / 'final.json').read_text()); primary = final['primary']
    fallbacks = [k for k in final['models'] if k != primary]
    only = os.environ.get('MLAXES_PREBUILD_MODELS', '')            # e.g. '6559d866': models the card-0 addendum reaches last (no shared writes)
    if only: fallbacks = [k for k in fallbacks if any(k.startswith(x) for x in only.split(','))]
    name = torch.cuda.get_device_name(0); assert '4090' in name, f'must run on the 4090; got {name}'
    t0 = time.time(); print(f'[{time.strftime("%H:%M:%S")}] fallback dataset prebuild on {name}: {[k[:8] for k in fallbacks]}', flush=True)
    done = {}
    for key in fallbacks:
        for stream in ('selection', 'calibration'):
            t1 = time.time(); rec = CAL.dataset(store, key, stream, 'cuda')
            done[f'{key[:12]}/{stream}'] = dict(seconds=time.time() - t1, files=len(rec.get('files', [])))
            print(f'[{time.strftime("%H:%M:%S")}] {key[:12]}/{stream}: {done[f"{key[:12]}/{stream}"]}', flush=True)
            atomic_json(OUT / 'calibration' / 'fallback_datasets_prebuild_20261007.json', dict(done=done, seconds=time.time() - t0))
    print(f'[{time.strftime("%H:%M:%S")}] fallback dataset shards in place ({(time.time()-t0)/3600:.2f} h)', flush=True)

if __name__ == '__main__': main()
