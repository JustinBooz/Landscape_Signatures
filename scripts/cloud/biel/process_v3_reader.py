"""Ordered spawn readers for v3; bounded shared-memory slots, unchanged collator.

Workers reopen file-backed arrays read-only, run exactly data3.batch_numpy,
and copy quantized NumPy batches to shared slots. Only small completion messages
cross IPC. CUDA, dequantization, masks, RNG and optimizer stay in the trainer.
A yielded batch remains valid until the next iteration or close. This module
does not modify the running thread-based adapter or upstream model files.
"""
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from multiprocessing import shared_memory
from pathlib import Path
import mmap
import os

import numpy as np

from prefetch import _FileArray, _worker_environment
from tensor_store import TeacherFieldView

_WORK = {}


def _describe(value):
    if isinstance(value, TeacherFieldView):
        return ('teacher', str(value.root), value.index, value.field)
    if (isinstance(value, np.memmap) and isinstance(value.base, mmap.mmap)
            and (value.flags.c_contiguous or value.flags.f_contiguous)):
        return ('file', _FileArray(str(Path(value.filename).resolve()), value.dtype,
                                  value.shape, value.offset,
                                  'C' if value.flags.c_contiguous else 'F'))
    if isinstance(value, np.ndarray) and not value.dtype.hasobject and value.nbytes <= 16*1024**2:
        return ('inline', value)
    raise TypeError('reader requires contiguous file arrays or small in-memory arrays')


def _open(spec):
    if spec[0] == 'file':
        return spec[1].open()
    if spec[0] == 'teacher':
        return TeacherFieldView(*spec[1:])
    return spec[1]


def _init(source, tensors, atoms, grid, slots, layout):
    import torch
    import train_v3_cloud as C
    torch.set_num_threads(1)
    if torch.cuda.is_initialized():
        raise RuntimeError('reader inherited CUDA')
    t3 = C.import_v3(source)
    t3.M.set_grid(grid)
    _WORK.update(T={k: _open(v) for k, v in tensors.items()},
                 vocab=t3.TR.VocabMap(atoms[None, :], np.ones(1, bool)), data=t3.D3,
                 slots=[shared_memory.SharedMemory(name=n) for n in slots], layout=layout)


def _read(slot, rows):
    b = _WORK['data'].batch_numpy(_WORK['T'], rows, _WORK['vocab'])
    for name, (shape, dtype, offset) in _WORK['layout'].items():
        dest = np.ndarray(shape, dtype=dtype, buffer=_WORK['slots'][slot].buf, offset=offset)
        value = b[name]
        if value.dtype != dest.dtype or value.shape != (len(rows), *dest.shape[1:]):
            raise ValueError(f'changed collator schema: {name}')
        np.copyto(dest[:len(rows)], value, casting='no')
    return slot, len(rows), os.getpid()


class ProcessPrefetcher:
    def __init__(self, T, vocab, workers=6, depth=8, *, data3, source, batch_capacity=None):
        if (type(workers) is not int or type(depth) is not int
                or not 1 <= workers <= 8 or not 1 <= depth <= 8):
            raise ValueError('workers/depth must be integers in [1,8]')
        self.T, self.vocab, self.data3, self.source = T, vocab, data3, str(source)
        self.workers, self.depth = min(workers, depth), depth
        self.pool = None
        self.slots, self.layout = [], {}
        self.closed = False
        self.active = False
        self.worker_pids = set()
        self.capacity = 0
        self.shared_bytes = 0
        if batch_capacity is not None and (type(batch_capacity) is not int or batch_capacity < 1):
            raise ValueError('batch_capacity must be a positive integer')
        self.batch_capacity = batch_capacity

    def _start(self, rows):
        prototype = self.data3.batch_numpy(self.T, rows, self.vocab)
        self.capacity = max(len(rows), self.batch_capacity or 0)
        size = 0
        for name, value in prototype.items():
            size = (size + 63) // 64 * 64
            shape = (self.capacity, *value.shape[1:])
            self.layout[name] = (shape, value.dtype, size)
            size += int(np.prod(shape))*value.dtype.itemsize
        fields = (*self.data3.SMALL, 'atom_ids_raw', 'al_q', 'al_s', 'part_raw_q')
        specs = {k: _describe(self.T[k]) for k in fields}
        try:
            # Retain every handle immediately so partial allocation failures
            # also release the slots that were allocated successfully.
            for _ in range(self.depth):
                self.slots.append(shared_memory.SharedMemory(create=True, size=size))
            self.shared_bytes = size*self.depth
            with _worker_environment():
                self.pool = ProcessPoolExecutor(max_workers=self.workers,
                    mp_context=mp.get_context('spawn'), initializer=_init,
                    initargs=(self.source, specs, self.vocab.atoms,
                              int(round(self.T['e_cell'].shape[1]**.5)),
                              [s.name for s in self.slots], self.layout))
        except BaseException:
            self.close()
            raise

    def batches(self, idx_list):
        if self.closed or self.active:
            raise RuntimeError('reader closed or already active')
        self.active = True
        pending, free = deque(), deque(range(self.depth))
        it = iter(idx_list)
        exhausted = False
        try:
            while True:
                while free and not exhausted:
                    rows = next(it, None)
                    if rows is None:
                        exhausted = True
                        break
                    rows = np.asarray(rows)
                    if rows.ndim != 1 or rows.dtype.kind not in 'iu' or not len(rows):
                        raise ValueError('invalid batch rows')
                    if rows.min() < 0 or rows.max() >= self.T['e_cell'].shape[0]:
                        raise ValueError('batch row out of range')
                    if self.pool is None:
                        self._start(rows)
                    if len(rows) > self.capacity:
                        raise ValueError('batch exceeds shared slot capacity')
                    slot = free.popleft()
                    with _worker_environment():
                        future = self.pool.submit(_read, slot, rows)
                    pending.append((slot, rows, future))
                if not pending:
                    break
                slot, rows, future = pending.popleft()
                returned, n, pid = future.result()
                if (returned, n) != (slot, len(rows)):
                    raise RuntimeError('reader completion identity mismatch')
                self.worker_pids.add(pid)
                b = {k: np.ndarray(shape, dtype=dtype, buffer=self.slots[slot].buf,
                                   offset=offset)[:n] for k,(shape,dtype,offset) in self.layout.items()}
                if not np.array_equal(b['rows'], rows):
                    raise RuntimeError('reader changed row order')
                yield b
                del b, future
                free.append(slot)
        except GeneratorExit:
            # A consumer may stop at a phase boundary without asking for the
            # final StopIteration. Drain outstanding writes in finally, while
            # retaining the pool for the next phase. Explicit close owns it.
            raise
        except BaseException:
            self.close()
            raise
        finally:
            # Do not reuse slots before outstanding writes finish.
            for _, _, future in pending:
                if not future.cancel():
                    try:
                        future.result()
                    except Exception:
                        pass
            self.active = False

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = None
        for slot in self.slots:
            slot.close()
            slot.unlink()
        self.slots.clear()
