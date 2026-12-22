#!/usr/bin/env python3
"""Real-data check of local_fast read-ahead (Claude, 2026-10-10): on 1,000 batches of the fit stream (batch 256, from a seeded
offset), the batches decoded by local_fast._prefetch are the batches flat_batches yields (every array equal), and the rows
ThetaCache.read returns from the global configuration row cache (the worker's 373 GB file) are the bytes its memmap holds. CPU
only; read-only. Also times decode and row reads serially and with read-ahead (both on cold ranges)."""
import json, sys, time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / 'graph_pipeline')]
OUT = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007'); COLD = Path('/media/jubooz/Data_1/mlaxes_local2048_release_20261007')
NB, BV = 1000, 256


def main():
    from explanatory_axes.multilevel import config as C, archive as A, identity as ID, local_fast as LF
    from explanatory_axes.multilevel.store import Store
    gen = replace(C.generation('mlaxes_20261002'), out=OUT, cold=COLD / 'cold'); store = Store(gen)
    views = ID.load_views(store, 'fit', stage='local_extensions'); flat = A.open_flat(); amap = A.load_atom_map(store)
    files = sorted(LF.THETA_DIR.glob('*.f64'), key=lambda p: p.stat().st_size); P = files[-1]; K = 2048 + 64 + 2048
    n = P.stat().st_size // (8 * K); assert n == len(views), (n, len(views))
    done = np.load(str(P).replace('.f64', '.done.npy')); assert done.all()
    mm = np.memmap(P, dtype=np.float64, mode='r', shape=(n, K))
    cache = LF.ThetaCache.__new__(LF.ThetaCache); cache.path, cache.K = P, K       # only .read() is used
    rng = np.random.default_rng(20261010); out = {}

    def batches(o):
        sl = views.iloc[o:o + NB * BV].reset_index(drop=True)
        return lambda: A.flat_batches(flat, sl, sl['omega'].to_numpy(np.float64), BV, amap)

    o1, o2, o3 = (int(rng.integers(0, (n - NB * BV) // BV)) * BV for _ in range(3))
    # identity on range 1: serial decode + memmap rows vs prefetch decode + pread rows
    eq_b = eq_r = n_b = 0
    with ThreadPoolExecutor(3) as ex:
        def ahead():
            pend = []
            for k, b in enumerate(LF._prefetch(batches(o1), 4)):
                pend.append((b, ex.submit(cache.read, o1 + k * BV, len(b.rows))))
                if len(pend) > 6:
                    b0, f0 = pend.pop(0); yield b0, f0.result()
            for b0, f0 in pend:
                yield b0, f0.result()
        for k, (sb, (pb, pr)) in enumerate(zip(batches(o1)(), ahead())):
            sr = np.array(mm[o1 + k * BV:o1 + k * BV + len(sb.rows)]); n_b += 1
            eq_b += all(np.array_equal(getattr(sb, f), getattr(pb, f)) for f in ('rows', 'capture', 'omega', 'n_cells', 'bits', 'tok_view',
                                                                                 'tok_cell', 'indptr', 'idx', 'val'))
            eq_r += np.array_equal(sr, pr)
    out['identity'] = dict(batches=n_b, batches_equal=eq_b, rows_equal=eq_r)
    # timing on cold ranges 2 (serial) and 3 (read-ahead): decode + row read per batch, no GPU work
    t = time.time()
    for k, b in enumerate(batches(o2)()):
        r = np.array(mm[o2 + k * BV:o2 + k * BV + len(b.rows)])
    out['serial_ms_per_batch'] = 1000 * (time.time() - t) / NB
    t = time.time()
    with ThreadPoolExecutor(3) as ex:
        pend = []
        for k, b in enumerate(LF._prefetch(batches(o3), 4)):
            pend.append(ex.submit(cache.read, o3 + k * BV, len(b.rows)))
            if len(pend) > 6: pend.pop(0).result()
        for f in pend: f.result()
    out['read_ahead_ms_per_batch'] = 1000 * (time.time() - t) / NB
    out['row_cache'] = str(P)
    print(json.dumps(out), flush=True)
    assert eq_b == eq_r == NB


if __name__ == '__main__':
    main()
