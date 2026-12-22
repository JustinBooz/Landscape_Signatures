"""Bounded, ordered raw-CPU reads for the unchanged place-model collator.

``prefetch_workers`` in the training cfg is opt-in (0 by default, at most 8).
``prefetch_batches`` bounds outstanding batches, including the batch being
consumed (default 2, at most 8). Workers use spawn, never inherit CUDA, and have
one BLAS/OpenMP thread. No worker imports the model, samples masks, dequantizes
vectors or truncates atom coefficients.

File arrays are reopened read-only in each worker, not pickled with their data.
Lazy teacher views receive only the assigned index records and retain the
tensor_store masking/read semantics. Ordinary arrays (including sliced memmaps)
are selected in the parent, one bounded batch at a time. Thus synthetic callers
need no staging files or whole-dataset copies in every worker. Memory for raw
payloads/IPC is O(prefetch_batches * batch_bytes), plus read-only file mappings,
bounded per-worker stacking scratch and the main collated batch. There is no
epoch-sized cache. Effective worker count is min(workers, prefetch_batches).
"""
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
import mmap
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np

from tensor_store import TeacherFieldView


# Exactly the raw fields read by TR.batch_tensors; no model computations here.
BATCH_FIELDS = (
    'e_cell', 'atom_act', 'cell_index', 'pos', 'logd', 'disp', 'valid_share',
    'tier', 'normal', 'horizon', 'part_labels', 'camera', 'band_shares',
    'pair_a', 'pair_b', 'rel_depth', 'rel_occl', 'rel_touch', 'pair_attention',
    'atom_ids_raw', 'al_q', 'al_s',
)
_THREAD_ENV = (
    'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
    'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS',
    'GOTO_NUM_THREADS',
)
_WORKER_FILES = {}


def _integer(value, name, lo, hi):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f'{name} must be an integer in [{lo}, {hi}]')
    if not lo <= value <= hi:
        raise ValueError(f'{name} must be in [{lo}, {hi}]')
    return int(value)


def prefetch_options(cfg):
    """Validate without mutating cfg (the exact cfg remains checkpoint-bound)."""
    return dict(workers=_integer(cfg.get('prefetch_workers', 0), 'prefetch_workers', 0, 8),
                depth=_integer(cfg.get('prefetch_batches', 2), 'prefetch_batches', 1, 8))


@dataclass(frozen=True)
class _FileArray:
    path: str
    dtype: np.dtype
    shape: tuple
    offset: int
    order: str

    def open(self):
        return np.memmap(self.path, dtype=self.dtype, mode='r', shape=self.shape,
                         offset=self.offset, order=self.order)


@contextmanager
def _worker_environment():
    # spawn imports __main__/NumPy before its initializer. Set these at process
    # creation, then restore the parent's environment and leave its pools alone.
    values = dict.fromkeys(_THREAD_ENV, '1')
    values['CUDA_VISIBLE_DEVICES'] = ''
    previous = {k: os.environ.get(k) for k in values}
    try:
        os.environ.update(values)
        yield
    finally:
        for k, value in previous.items():
            if value is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = value


def _init_reader(files):
    global _WORKER_FILES
    _WORKER_FILES = {k: spec.open() for k, spec in files.items()}


def _read_batch(rows, inline, teachers):
    """Spawn entry point: returns NumPy only, retaining every stored dtype."""
    raw = {k: np.asarray(value[rows]) for k, value in _WORKER_FILES.items()}
    raw.update(inline)
    local_rows = np.arange(len(rows))
    for k, view in teachers.items():
        raw[k] = view[local_rows]
    return raw


class _BatchField:
    """Let the original collator index a raw batch with the original row IDs.

    Avoid a second fancy-index copy, and preserve any row-based diagnostics or
    seeds in the collator. Reject unexpected indexing instead of misaligning it.
    """
    def __init__(self, rows, values):
        self.rows, self.values = rows, values

    def __getitem__(self, rows):
        if not np.array_equal(rows, self.rows):
            raise ValueError('prefetched batch row order changed')
        return self.values


class BatchPrefetch:
    """One persistent reader pool per fit; a separate ordered stream per phase.

    Only the trainer owns its consumed cursor/RNG state. Submitted/finished
    reads never advance that cursor. On resume, start a fresh stream from the
    checkpoint cursor and discard all earlier speculative reads. Always use a
    context manager or close() in the trainer's finally block. Closing cancels
    queued futures and joins the bounded in-flight reads before returning.
    """
    def __init__(self, tensors, workers=0, depth=2):
        self.workers = _integer(workers, 'prefetch_workers', 0, 8)
        self.depth = _integer(depth, 'prefetch_batches', 1, 8)
        self.tensors = tensors
        self.files, self.inline, self.teachers = {}, {}, {}
        self._pool = None
        self._pending = deque()
        self._active = False
        self.closed = False
        if not self.workers:
            return  # The original synchronous T/row indexing is untouched.
        for k in BATCH_FIELDS:
            value = tensors[k]
            if isinstance(value, TeacherFieldView):
                self.teachers[k] = value
            elif (isinstance(value, np.memmap) and isinstance(value.base, mmap.mmap)
                  and (value.flags.c_contiguous or value.flags.f_contiguous)):
                self.files[k] = _FileArray(str(Path(value.filename).resolve()), value.dtype,
                                           value.shape, value.offset,
                                           'C' if value.flags.c_contiguous else 'F')
            elif isinstance(value, np.ndarray) and not value.dtype.hasobject:
                self.inline[k] = value
            else:
                raise TypeError(f'unsupported prefetch tensor {k}: {type(value).__name__}')

    @property
    def pending_count(self):
        """Submitted but not yielded batches, including completed out-of-order reads."""
        return len(self._pending)

    def _submit(self, rows):
        if self.closed:
            raise RuntimeError('prefetch is closed')
        inline = {k: np.asarray(value[rows]) for k, value in self.inline.items()}
        teachers = {k: TeacherFieldView(view.root, [view.index[int(i)] for i in rows], view.field)
                    for k, view in self.teachers.items()}
        with _worker_environment():
            if self._pool is None:
                self._pool = ProcessPoolExecutor(
                    max_workers=min(self.workers, self.depth),
                    mp_context=mp.get_context('spawn'), initializer=_init_reader,
                    initargs=(self.files,))
            future = self._pool.submit(_read_batch, rows, inline, teachers)
        self._pending.append((rows, future))

    def batches(self, order, batch, cursor=0):
        """Yield (sorted original row IDs, collator input), strictly in plan order."""
        if self.closed or self._active:
            raise RuntimeError('prefetch is closed or already has an active stream')
        order = np.asarray(order)
        batch = _integer(batch, 'batch', 1, np.iinfo(np.intp).max)
        if order.ndim != 1 or order.dtype.kind not in 'iu':
            raise ValueError('batch row IDs must be a one-dimensional integer array')
        cursor = _integer(cursor, 'cursor', 0, len(order))
        if len(order) and (order.min() < 0 or order.max() >= self.tensors['e_cell'].shape[0]):
            raise ValueError('batch row ID out of range')
        if len(np.unique(order)) != len(order):
            raise ValueError('duplicate batch row IDs')
        if cursor != len(order) and cursor % batch:
            raise ValueError('cursor must be a consumed batch boundary')
        self._active = True
        try:
            rows = (np.sort(order[s:s + batch]) for s in range(cursor, len(order), batch))
            if not self.workers:
                for ii in rows:
                    if self.closed:
                        return
                    yield ii, self.tensors
                return
            exhausted = False
            while not self.closed:
                while not exhausted and len(self._pending) < self.depth:
                    ii = next(rows, None)
                    if ii is None:
                        exhausted = True
                    else:
                        self._submit(ii)
                if not self._pending:
                    break
                ii, future = self._pending.popleft()
                raw = future.result()  # Worker exceptions/BrokenProcessPool propagate.
                view = {k: _BatchField(ii, value) for k, value in raw.items()}
                del raw, future
                yield ii, view
                del view  # Release the consumed raw batch before replenishing.
        except BaseException:
            self.close()
            raise
        finally:
            for _, future in self._pending:
                future.cancel()
            self._pending.clear()
            self._active = False

    def close(self):
        if self.closed:
            return
        self.closed = True
        for _, future in self._pending:
            future.cancel()
        self._pending.clear()
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
