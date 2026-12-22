#!/usr/bin/env python3
"""Read-ahead of flat-archive batches for the multilevel-axes trials (generation mlaxes_20261002). Claude, 2026-10-03.
Version 2 (09:35): every batch is range-checked when made and its atom indices again when handed over; a batch that
fails (host memory on this machine shows rare single-bit flips under large CUDA jobs, reference memory 2026-09-05;
the 09:20 candidate failure was a GPU gather of an out-of-range index) is read again with the tested reader, logged in
orchestration/readahead_repairs.log, and refused if the second read also fails. A valid batch is passed unchanged.
Subset streams (dev, selection: evaluation) keep the tested subset reader; each of its batches gets the same check,
and a failing batch is taken again from a fresh tested generator (advanced to that batch), else refused.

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
CERT = ORCH / 'readahead_v2_certification.json'
REPAIRS = ORCH / 'readahead_repairs.log'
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


def check_batch(b):
    """None if the ViewBatch is structurally sound and in range, else the first failing check (cheap, vectorised)."""
    n = len(b.rows)
    if n == 0:
        return None
    if np.any(np.diff(b.rows) <= 0):
        return 'rows not increasing'
    if len(b.n_cells) != n or int(np.asarray(b.n_cells, np.int64).sum()) != len(b.tok_view):
        return 'token count'
    ip = b.indptr
    if len(ip) != len(b.tok_view) + 1 or int(ip[0]) != 0 or int(ip[-1]) != len(b.idx) or np.any(np.diff(ip) < 0):
        return 'indptr'
    if len(b.idx) and (int(b.idx.min()) < 0 or int(b.idx.max()) >= int(b.dim)):
        return 'atom index range'
    tc = b.tok_cell
    if len(tc) and (int(tc.min()) < 0 or int(tc.max()) >= 64):
        return 'cell range'
    tv = b.tok_view
    if len(tv) and (int(tv.min()) < 0 or int(tv.max()) >= n or np.any(np.diff(tv) < 0)):
        return 'token view'
    v = b.val
    if len(v) and not (np.isfinite(v).all() and float(np.abs(v).max()) <= 1.0 + 1e-5):
        return 'value range'
    if not np.all(np.isfinite(b.omega)) or np.any(b.omega < 0):
        return 'omega'
    return None


def _repair_log(msg):
    try:
        with open(REPAIRS, 'a') as f:
            f.write(f'[{time.strftime("%m-%d %H:%M:%S")} pid {os.getpid()}] {msg}\n')
    except OSError:
        pass


def readahead_batches(views, omega, bv, amap, threads=READERS, depth=DEPTH):
    """The batches of archive.flat_batches(open_flat(), views, omega, bv, amap): same objects, same order, produced
    by FlatArchive.read_rows / archive._batch on `threads` threads (one FlatArchive each), up to `depth` ahead."""
    from explanatory_axes.multilevel import archive
    vw = archive._views(views, omega)
    if not len(vw.rows):
        return
    part = archive.open_flat().part_of(vw.rows)
    local = threading.local()

    def read(task, flat):
        v0, v1 = task
        return archive._batch(vw, v0, v1, flat.read_rows(vw.rows[v0:v1], vw.bits[v0:v1], amap))

    def work(task):
        flat = getattr(local, 'flat', None)
        if flat is None:
            flat = local.flat = archive.open_flat()
        b = read(task, flat)
        bad = check_batch(b)
        if bad:
            _repair_log(f'views {task[0]}:{task[1]}: {bad} when made; read again')
            b = read(task, archive.open_flat())
            bad = check_batch(b)
            if bad:
                raise RuntimeError(f'read-ahead: views {task[0]}:{task[1]} fail "{bad}" on two reads')
        return task, b

    def handover(task, b):
        """Atom indices checked again at hand-over (the batch may have waited in the queue); one re-read if needed."""
        if len(b.idx) and (int(b.idx.min()) < 0 or int(b.idx.max()) >= int(b.dim)):
            _repair_log(f'views {task[0]}:{task[1]}: atom index range at hand-over; read again')
            b = read(task, archive.open_flat())
            bad = check_batch(b)
            if bad:
                raise RuntimeError(f'read-ahead: views {task[0]}:{task[1]} fail "{bad}" after a re-read')
        return b

    ex = ThreadPoolExecutor(int(threads), thread_name_prefix='readahead')
    pending = deque()
    try:
        for task in _tasks(part, bv):
            pending.append(ex.submit(work, task))
            if len(pending) >= depth:
                yield handover(*pending.popleft().result())
        while pending:
            yield handover(*pending.popleft().result())
    finally:
        for f in pending:
            f.cancel()
        ex.shutdown(wait=True, cancel_futures=True)


def validated(make, label):
    """Batches of the tested factory `make`, each checked; a failing batch k is taken again from a fresh make() advanced to
    k (the tested reader again), else refused. Valid batches are passed unchanged."""
    def gen():
        k = 0
        for b in make():
            bad = check_batch(b)
            if bad:
                _repair_log(f'{label} batch {k}: {bad}; taken again from a fresh tested reader')
                again = make()
                for _ in range(k):
                    next(again)
                b = next(again)
                del again
                bad = check_batch(b)
                if bad:
                    raise RuntimeError(f'{label} batch {k} fails "{bad}" on two reads')
            k += 1
            yield b
    return gen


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
                else:
                    src = EV.StreamSource(src.name, src.views, validated(src.make, f'{stream} {src.info.get("reader")}'),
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
    t0 = time.time()
    ref = F.StoreProvider(store, eval_batch=1024).source('selection', 'eval').batches()
    new = RP(store, eval_batch=1024).source('selection', 'eval').batches()
    n = 0
    for x, y in zip(ref, new):
        ok, field = _same(x, y)
        if not ok:
            atomic_json(CERT, dict(out, passed=False, failure=f'selection: batch {n} differs in {field}'))
            raise SystemExit(f'selection: batch {n} differs in {field}')
        n += 1
        if n >= a.leading:
            break
    out['streams']['selection'] = dict(equal=True, batches=n, complete=False, seconds=round(time.time() - t0, 1),
                                       reader='tested subset reader, checked')
    print(f'[certify {time.strftime("%H:%M:%S")}] selection: {n} batches identical', flush=True)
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
