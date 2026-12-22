#!/usr/bin/env python3
"""Read-ahead of flat-archive batches for the multilevel-axes trials (generation mlaxes_20261002). Claude, 2026-10-03.

Measured 2026-10-03: about 73 % of a full-training pass is single-threaded archive decoding (57 of 78 us per view);
8 decoding threads run it 3.9x faster. This module only overlaps and parallelises that decoding. It does not edit
or replace a tested module: the batches are produced by the tested archive functions (FlatArchive.read_rows,
archive._batch), in the tested order of archive.flat_part_batches, on worker threads up to `depth` batches ahead of
the consumer, and handed over in order. The tested StoreProvider is subclassed only to swap the flat-stream batch
factory; subset streams, moments, bases, batch sizes and the host-cache rule are the tested provider's.
`certify` compares the batches with the tested reader bit for bit (a complete stream plus the leading batches of
the others) and must pass before production use; the orchestrator checks this module's sha256 against it.
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, threading, time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields
from pathlib import Path

import numpy as np

GP = Path('/home/jubooz/landscape_signatures/graph_pipeline')
sys.path.insert(0, str(GP))
GEN = 'mlaxes_20261002'
ORCH = GP / 'outputs_v2_vitl_multilevel_axes_20261002' / 'orchestration'
CERT = ORCH / 'readahead_certification.json'
READERS, DEPTH = 8, 24


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


MODULE_SHA256 = sha_file(__file__)


def _tasks(part, bv):
    """(v0, v1) view ranges in the order of archive.flat_part_batches (part by part, bv views per batch)."""
    cut = np.flatnonzero(part[1:] != part[:-1]) + 1
    for s, e in zip(np.r_[0, cut], np.r_[cut, len(part)]):
        for v0 in range(int(s), int(e), bv):
            yield v0, min(int(e), v0 + bv)


def readahead_batches(views, omega, bv, amap, threads=READERS, depth=DEPTH):
    """The batches of archive.flat_batches(open_flat(), views, omega, bv, amap): same objects, same order, produced
    by FlatArchive.read_rows / archive._batch on `threads` threads (one FlatArchive each), up to `depth` ahead."""
    from explanatory_axes.multilevel import archive
    vw = archive._views(views, omega)
    if not len(vw.rows):
        return
    part = archive.open_flat().part_of(vw.rows)
    local = threading.local()

    def work(task):
        flat = getattr(local, 'flat', None)
        if flat is None:
            flat = local.flat = archive.open_flat()
        v0, v1 = task
        return archive._batch(vw, v0, v1, flat.read_rows(vw.rows[v0:v1], vw.bits[v0:v1], amap))

    ex = ThreadPoolExecutor(int(threads), thread_name_prefix='readahead')
    pending = deque()
    try:
        for task in _tasks(part, bv):
            pending.append(ex.submit(work, task))
            if len(pending) >= depth:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()
    finally:
        for f in pending:
            f.cancel()
        ex.shutdown(wait=True, cancel_futures=True)


def provider_class():
    from explanatory_axes.multilevel import fit as F, evaluate as EV, archive

    class ReadAheadProvider(F.StoreProvider):
        """The tested StoreProvider with flat-archive streams read ahead (see module docstring)."""

        def __init__(self, store, readers=READERS, depth=DEPTH, **kw):
            super().__init__(store, **kw)
            self.readers, self.depth = int(readers), int(depth)

        def source(self, stream, role='fit'):
            bv = self.fit_batch if role == 'fit' else self.eval_batch
            key = (stream, bv)
            if key not in self._src:
                src = EV.stream_source(self.store, stream, bv, verify=self.verify)
                if src.info.get('reader') == 'flat':
                    views = src.views
                    omega = views['omega'].to_numpy(np.float64)
                    amap = archive.load_atom_map(self.store)
                    readers, depth = self.readers, self.depth
                    src = EV.StreamSource(src.name, views,
                                          (lambda: readahead_batches(views, omega, bv, amap, readers, depth)),
                                          src.dim, dict(src.info))
                tokens = float(src.views['n_usable'].to_numpy(np.int64).sum())
                if tokens * (21.0 + 8.0 * archive.MEAN_NNZ_PER_TOKEN) <= self.host_cache_bytes:
                    src.cache()
                self._src[key] = src
            return self._src[key]

    return ReadAheadProvider


def certified():
    """True when the certification receipt passed for this exact module."""
    try:
        c = json.loads(CERT.read_text())
    except Exception:
        return False
    return bool(c.get('passed')) and c.get('module_sha256') == MODULE_SHA256


def _same(a, b):
    """Bitwise equality of two ViewBatch objects: every field; float arrays compared as raw bytes."""
    for f in fields(a):
        x, y = getattr(a, f.name), getattr(b, f.name)
        if x is None or y is None:
            if not (x is None and y is None):
                return False, f.name
            continue
        if isinstance(x, np.ndarray):
            if x.shape != y.shape or x.dtype != y.dtype:
                return False, f.name
            if x.dtype.kind == 'f':
                x, y = np.ascontiguousarray(x).view(np.uint8), np.ascontiguousarray(y).view(np.uint8)
            if not np.array_equal(x, y):
                return False, f.name
        elif x != y:
            return False, f.name
    return True, None


def atomic_json(p, d):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_name(p.name + '.tmp'); t.write_text(json.dumps(d, indent=2, default=str) + '\n'); os.replace(t, p)


def cmd_certify(a):
    """Bitwise comparison with the tested StoreProvider at the production batch size (1024 views: the bound that
    execution.run_resilient_trial applies at H = 2048): the complete fitB stream, the leading batches of fit and
    fitA; then the read-ahead throughput alone."""
    from explanatory_axes.multilevel import config as C, fit as F
    from explanatory_axes.multilevel.store import Store
    store = Store(C.generation(GEN))
    RP = provider_class()
    out = dict(module=str(Path(__file__)), module_sha256=MODULE_SHA256, readers=a.readers, depth=a.depth,
               batch_views=1024, streams={}, started=time.strftime('%Y-%m-%d %H:%M:%S'))
    for stream, limit in (('fitB', None), ('fit', a.leading), ('fitA', a.leading)):
        t0 = time.time()
        ref = F.StoreProvider(store, fit_batch=1024).source(stream, 'fit').batches()
        new = RP(store, readers=a.readers, depth=a.depth, fit_batch=1024).source(stream, 'fit').batches()
        n = tokens = nnz = views = 0
        complete = False
        while True:
            x = next(ref, None); y = next(new, None)
            if x is None or y is None:
                if (x is None) != (y is None):
                    atomic_json(CERT, dict(out, passed=False, failure=f'{stream}: streams differ in length at batch {n}'))
                    raise SystemExit(f'{stream}: streams differ in length at batch {n}')
                complete = True
                break
            ok, field = _same(x, y)
            if not ok:
                atomic_json(CERT, dict(out, passed=False, failure=f'{stream}: batch {n} differs in {field}'))
                raise SystemExit(f'{stream}: batch {n} differs in {field}')
            n += 1; tokens += len(y.tok_view); nnz += len(y.idx); views += len(y.rows)
            if limit and n >= limit:
                break
            if n % 500 == 0:
                print(f'[certify {time.strftime("%H:%M:%S")}] {stream}: {n} batches identical', flush=True)
        if limit is None:
            if not complete:
                raise SystemExit(f'{stream}: comparison did not reach the end')
            expected = len(F.StoreProvider(store, fit_batch=1024).source(stream, 'fit').views)
            if views != expected:
                atomic_json(CERT, dict(out, passed=False, failure=f'{stream}: {views} views compared, {expected} expected'))
                raise SystemExit(f'{stream}: {views} views compared, {expected} in the stream')
        out['streams'][stream] = dict(equal=True, batches=n, views=views, tokens=tokens, nnz=nnz, complete=limit is None,
                                      seconds=round(time.time() - t0, 1))
        print(f'[certify {time.strftime("%H:%M:%S")}] {stream}: {n} batches, {views:,} views, {tokens:,} tokens, '
              f'{nnz:,} nnz identical (complete={limit is None})', flush=True)
    t0 = time.time(); nv = 0
    for i, b in enumerate(RP(store, readers=a.readers, depth=a.depth, fit_batch=1024).source('fitA', 'fit').batches()):
        nv += len(b.rows)
        if i + 1 >= a.leading:
            break
    el = time.time() - t0
    out['throughput_readahead_alone'] = dict(views=nv, seconds=round(el, 2), us_per_view=round(el / max(nv, 1) * 1e6, 1))
    out['passed'] = True
    out['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    atomic_json(CERT, out)
    print(json.dumps(out, indent=1), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['certify'])
    ap.add_argument('--readers', type=int, default=READERS)
    ap.add_argument('--depth', type=int, default=DEPTH)
    ap.add_argument('--leading', type=int, default=400)
    a = ap.parse_args()
    cmd_certify(a)
