#!/usr/bin/env python3
"""Real-data check of local_fast archive read hints (Claude, 2026-10-10): the batch rows the hint thread plans (_warm_rows)
equal the rows of the batches archive.flat_batches yields, for two contexts (batch 1024 and 256) and the first 2,000 batches
of the global fit stream (batch 256); batches through local_fast.warmed equal the plain ones; cold pass time per batch with
and without hints on fresh contexts (decoded-batch files off). CPU only, read-only."""
import json, sys, time
from dataclasses import replace
from itertools import islice
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / 'graph_pipeline')]
OUT = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007'); COLD = Path('/media/jubooz/Data_1/mlaxes_local2048_release_20261007')
F = ('rows', 'capture', 'omega', 'n_cells', 'bits', 'tok_view', 'tok_cell', 'indptr', 'idx', 'val', 'coords')


def eq(x, y):
    return x.dim == y.dim and all((getattr(x, f) is None and getattr(y, f) is None) or np.array_equal(getattr(x, f), getattr(y, f)) for f in F)


def main():
    from explanatory_axes.multilevel import config as C, evaluate as E, local as L, local_fast as LF
    from explanatory_axes.multilevel.store import Store
    LF.BATCH_CAP = 0
    gen = replace(C.generation('mlaxes_20261002'), out=OUT, cold=COLD / 'cold'); store = Store(gen)
    root, _ = L.registered_contexts(); out = {}
    for fam, lab, bv in (('canton', 20, 1024), ('leiden_res0.1', 30, 256)):
        src = L.context_source(store, 'fit', np.load(root / f'{fam}.npy', mmap_mode='r'), lab, batch_views=bv)
        _, chunks = LF._warm_rows(src); n = same = plan = 0
        for c, a, b in zip(chunks, src.batches(), LF.warmed(src.make, src)()):
            n += 1; plan += np.array_equal(c, a.rows); same += eq(a, b)
        out[f'{fam}-{lab}'] = dict(views=len(src.views), batches=n, chunks=len(chunks), plan_equal=plan == n == len(chunks), batches_equal=same)
        print(fam, lab, out[f'{fam}-{lab}'], flush=True)
    g = E.stream_source(store, 'fit', 256); _, chunks = LF._warm_rows(g)
    out['global_fit_first_2000'] = dict(plan_equal=all(np.array_equal(c, b.rows) for c, b in zip(chunks[:2000], islice(g.batches(), 2000))))
    print('global', out['global_fit_first_2000'], flush=True)
    for fam, lab, lead in (('leiden_res1', 140, 0), ('leiden_res1', 141, 12), ('region_h2_K20', 11, 0), ('region_h2_K20', 13, 12)):
        LF.WARM_LEAD = lead
        src = L.context_source(store, 'fit', np.load(root / f'{fam}.npy', mmap_mode='r'), lab, batch_views=1024)
        t = time.time(); m = sum(1 for _ in LF.prefetched(src).batches()); dt = time.time() - t
        out[f'time {fam}-{lab} lead {lead}'] = dict(views=len(src.views), batches=m, us_per_view=1e6 * dt / len(src.views))
        print(fam, lab, lead, out[f'time {fam}-{lab} lead {lead}'], flush=True)
    print(json.dumps(out))
    assert all(v.get('plan_equal', True) for v in out.values()) and all(v['batches_equal'] == v['batches'] for k, v in out.items() if 'batches_equal' in v)


if __name__ == '__main__':
    main()
