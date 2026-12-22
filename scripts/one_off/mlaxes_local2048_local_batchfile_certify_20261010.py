#!/usr/bin/env python3
"""Real-data check of local_fast decoded-batch files (Claude, 2026-10-10): for the content context region_h2_K20-3 (fit stream,
195,227 views, batch 1024) and a configuration-size batch (256), pass 1 through local_fast.prefetched writes the file, pass 2
reads it back; every array of every batch is compared with archive.flat_batches (the stage's reader). Times pass 2 against a
direct decode. Writes only under a scratch BatchCache directory, removed at the end. CPU only."""
import json, os, shutil, sys, time
from dataclasses import replace
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT / 'graph_pipeline')]
OUT = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007'); COLD = Path('/media/jubooz/Data_1/mlaxes_local2048_release_20261007')
SCR = Path('/media/jubooz/DISK_4/mlaxes_local2048_release_20261007/local_batches_certify_20261010')


def main():
    from explanatory_axes.multilevel import config as C, local as L, local_fast as LF
    from explanatory_axes.multilevel.store import Store
    LF.BATCH_DIR = SCR
    gen = replace(C.generation('mlaxes_20261002'), out=OUT, cold=COLD / 'cold'); store = Store(gen)
    root, _ = L.registered_contexts(); labels = np.load(root / 'region_h2_K20.npy', mmap_mode='r'); out = {}
    for bv in (1024, 256):
        src = L.context_source(store, 'fit', labels, 3, batch_views=bv)
        t = time.time(); ref = list(src.batches()); t_dec = time.time() - t
        t = time.time(); first = list(LF.prefetched(src).batches()); t1 = time.time() - t
        bc = LF.BatchCache(src); assert bc.complete()
        t = time.time(); second = list(LF.prefetched(src).batches()); t2 = time.time() - t
        same = 0
        for x, y, z in zip(ref, first, second):
            same += all((getattr(x, f) is None and getattr(y, f) is None and getattr(z, f) is None) or
                        (np.array_equal(getattr(x, f), getattr(y, f)) and np.array_equal(getattr(x, f), getattr(z, f))
                         and getattr(x, f).dtype == getattr(z, f).dtype) for f in LF._BATCH_FIELDS) and x.dim == z.dim
        out[bv] = dict(views=len(src.views), batches=len(ref), equal=same, file_bytes=bc.bin.stat().st_size,
                       bytes_per_view=bc.bin.stat().st_size / len(src.views), decode_s=t_dec, write_pass_s=t1, read_pass_s=t2)
        print(bv, json.dumps(out[bv]), flush=True)
        assert same == len(ref) == len(first) == len(second)
        del ref, first, second
    shutil.rmtree(SCR)
    print(json.dumps(out))


if __name__ == '__main__':
    main()
