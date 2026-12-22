#!/usr/bin/env python3
"""Precompute passes of the primary's deferred place-error calibration on the free card (Claude, 2026-10-10; the 4090 helps the chain).

The addendum (mlaxes_local2048_fallback_calibration_addendum_20261008.py, on the 5090) runs place_calibrate.calibrate_model and then
place_calibrate.confirmation for the primary: six dataset passes (selection, calibration and test x footprint, intact), each checkpointed
per batch with receipts keyed by the input identity (model, stream, views, reference, state, axes, code, metadata; not the device). The
main process is single-core bound (~1 core, GPU ~10 %), so this worker computes the passes the main process reaches last, through the
same place_calibrate.dataset call with the same arguments; the main process then finds every batch receipt valid and skips the work.
The test block is opened through release_utils.open_confirmation for the same stage ('final_test'), which the guard treats as the
checkpoint continuation of the same frozen analysis (the addendum opens it identically); no outcome is computed here.

Stop rule: before writing a batch, if its receipt exists and this worker did not write it, the main process has caught up in this pass;
the worker leaves the pass to it and moves to the next one. Passes in PLACE_PASSES order (default: test/footprint, test/intact,
calibration/intact).
"""
import json, os, sys, time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'graph_pipeline'), str(ROOT / 'scripts/one_off')]
OUT = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007'); COLD = Path('/media/jubooz/Data_1/mlaxes_local2048_release_20261007')
PASSES = [tuple(p.split('/')) for p in os.environ.get('PLACE_PASSES', 'test/footprint,test/intact,calibration/intact').split(',')]


class MainCaughtUp(Exception):
    pass


def log(m): print(f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] place_prebuild: {m}', flush=True)


def main():
    import torch; torch.set_num_threads(int(os.environ.get('MLAXES_THREADS', '4')))
    from explanatory_axes.multilevel import config as C, place_calibrate as PC
    from explanatory_axes.multilevel.store import Store
    from explanatory_axes.multilevel.release_utils import open_confirmation
    from explanatory_axes.multilevel.certification import load_certifications
    from mlaxes_local2048_scope_20261007 import install
    load_certifications(); install()
    store = Store(replace(C.generation('mlaxes_20261002'), out=OUT, cold=COLD / 'cold', root_cap_bytes=70 << 30))
    store.verify('freeze')
    primary = json.loads((OUT / 'production' / 'final.json').read_text())['primary']
    log(f'device {torch.cuda.get_device_name(0)}; primary {primary[:12]}; passes {PASSES}')
    written = set(); npz0, json0 = PC.atomic_npz, PC.atomic_json

    def guarded_npz(path, **kw):
        receipt = Path(path).with_suffix('.json')
        if receipt.exists() and str(receipt) not in written: raise MainCaughtUp(str(path))
        return npz0(path, **kw)

    def tracking_json(path, obj, *a, **k):
        out = json0(path, obj, *a, **k); written.add(str(path)); return out

    PC.atomic_npz, PC.atomic_json = guarded_npz, tracking_json
    index = PC.training_support(store)
    for stream, reference in PASSES:
        t0 = time.time()
        try:
            if stream == 'test':
                open_confirmation(store, 'capture_track_test', 'final_test')
                rec = PC.dataset(store, primary, 'test', 'cuda', index, reference, 'final_test', 'capture_track_test')
            else:
                rec = PC.dataset(store, primary, stream, 'cuda', index, reference)
            log(f'{stream}/{reference}: complete, {rec["rows"]} views of {rec["captures"]} captures ({(time.time() - t0) / 60:.1f} min)')
        except MainCaughtUp as caught:
            log(f'{stream}/{reference}: the main process caught up at {Path(str(caught)).name}; pass left to it ({(time.time() - t0) / 60:.1f} min)')
        torch.cuda.empty_cache()
    log('done')


if __name__ == '__main__':
    main()
