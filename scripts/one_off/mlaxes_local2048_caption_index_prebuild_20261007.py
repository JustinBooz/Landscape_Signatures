#!/usr/bin/env python3
"""Pre-build the characterization stage's caption index snapshots (naming.inventory) on the idle card/CPU, so the stage
finds its snapshot copies in place (user 2026-10-07 17:4x: "start the caption index on the 4090"). Read-only except the
snapshot copies under <trials>/_language_inputs/<sha>.parquet, which naming.inventory writes identically and reuses
(`if not saved.exists()`); no receipt, no selection, no scores touched."""
import os, sys, json, time
from dataclasses import replace
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'graph_pipeline'), str(ROOT / 'scripts/one_off')]
OUT = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007'); COLD = Path('/media/jubooz/Data_1/mlaxes_local2048_release_20261007')

def main():
    import torch; torch.set_num_threads(int(os.environ.get('MLAXES_THREADS', '6')))
    from explanatory_axes.multilevel import config as C, fit as F, naming as N
    from explanatory_axes.multilevel.store import Store, atomic_json
    from explanatory_axes.multilevel.certification import load_certifications
    from mlaxes_local2048_scope_20261007 import install
    load_certifications(); install()
    gen = replace(C.generation('mlaxes_20261002'), out=OUT, cold=COLD / 'cold', root_cap_bytes=70 << 30); store = Store(gen)
    target = F.trials_root(store) / '_language_inputs'
    t0 = time.time(); print(f'[{time.strftime("%H:%M:%S")}] caption index prebuild -> {target}', flush=True)
    index, ledger = N.inventory(store, target)
    rec = dict(seconds=time.time() - t0, rows=int(len(index)), eligible=int(index.association_eligible.sum()), caches=len(ledger), ledger=ledger,
               note='prebuild of naming.inventory snapshots; the characterize stage recomputes the index and reuses these snapshot files by sha')
    atomic_json(target / 'prebuild_20261007.json', rec)
    print(f'[{time.strftime("%H:%M:%S")}] done: {rec["rows"]} caption rows ({rec["eligible"]} association-eligible) from {rec["caches"]} caches in {rec["seconds"]:.0f} s', flush=True)

if __name__ == '__main__': main()
