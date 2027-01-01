"""Explicit ctypes binding to installed Intel oneMKL PARDISO64.

Only upper-CSR real symmetric indefinite matrices (mtype=-2) are accepted.
The input arrays, 64 pointer slots and all PARDISO integers remain alive from
analysis through release. This is a local alternative to the fixed mixed
factor, not a national qualification or a replacement for original residuals.
"""
from __future__ import annotations

import ctypes as ct
import os
from pathlib import Path

import numpy as np
import scipy.sparse as sp


LIBRARY = Path('/home/jubooz/anaconda3/envs/baukultur_vpr/lib/libmkl_rt.so.2')
I64 = ct.c_longlong
P64 = ct.POINTER(I64)
VOID = ct.c_void_p


class Pardiso64:
    """Process-resident oneMKL factor with explicit 64-bit C ABI and lifecycle."""

    def __init__(self, upper_csr: sp.csr_matrix, *, threads: int = 1,
                 library: Path = LIBRARY):
        if not isinstance(threads, int) or not 1 <= threads <= 16:
            raise ValueError('MKL thread count must be 1..16')
        if not sp.isspmatrix_csr(upper_csr):
            raise ValueError('PARDISO64 requires upper CSR input')
        A = upper_csr
        if (A.shape[0] < 1 or A.shape[0] != A.shape[1] or
                not np.issubdtype(A.data.dtype, np.floating) or
                not np.isfinite(A.data).all()):
            raise ValueError('finite square real upper CSR required')
        n = A.shape[0]
        # Copy to canonical dtypes and hold each buffer for the entire handle.
        self.a = np.ascontiguousarray(A.data, dtype=np.float64)
        self.ia = np.ascontiguousarray(A.indptr, dtype=np.int64)
        self.ja = np.ascontiguousarray(A.indices, dtype=np.int64)
        if self.ia.shape != (n+1,) or self.ia[0] != 0 or self.ia[-1] != len(self.a):
            raise ValueError('invalid zero-based CSR row pointer')
        # National CSR has tens of millions of rows: validate in bounded tiles,
        # never one Python callback per row or an O(nnz) temporary mask.
        for lo in range(0, n, 1_000_000):
            hi = min(n, lo+1_000_000)
            ptr = self.ia[lo:hi+1]
            if np.any(ptr[1:] <= ptr[:-1]):
                raise ValueError('every upper CSR row requires explicit diagonal')
            if np.any(self.ja[ptr[:-1]] != np.arange(lo, hi, dtype=np.int64)):
                raise ValueError('sorted upper CSR with explicit first diagonal required')
        for lo in range(0, len(self.ja), 1_000_000):
            hi = min(len(self.ja), lo+1_000_000)
            cols = self.ja[lo:hi]
            if np.any(cols < 0) or np.any(cols >= n):
                raise ValueError('upper CSR column outside matrix')
            bad = cols[1:] <= cols[:-1]
            if len(bad):
                row = int(np.searchsorted(self.ia, lo, side='right')-1)
                next_row = int(np.searchsorted(self.ia, hi-1, side='right')-1)
                ends = self.ia[row+1:next_row+1]-lo-1
                ends = ends[(ends >= 0) & (ends < len(bad))]
                bad[ends] = False
                if np.any(bad):
                    raise ValueError('upper CSR columns must be strictly sorted within rows')
        self.n = n
        self.threads = threads
        self.library = Path(library)
        self.lib = ct.CDLL(str(self.library))
        self._pardiso = self.lib.pardiso_64
        self._pardiso.argtypes = [ct.POINTER(VOID), P64, P64, P64, P64, P64,
                                  VOID, P64, P64, P64, P64, P64, P64,
                                  VOID, VOID, P64]
        self._pardiso.restype = None
        self._get_threads = self.lib.mkl_get_max_threads
        self._get_threads.argtypes = []
        self._get_threads.restype = ct.c_int
        # A tested lowercase thread-setter call segfaulted; its precise ABI
        # cause was not established. Use a process-wide launch setting instead.
        configured = os.environ.get('MKL_NUM_THREADS')
        if configured is None or int(configured) != threads:
            raise ValueError('set MKL_NUM_THREADS to the requested count before launch')
        if self._get_threads() != threads:
            raise RuntimeError('MKL effective thread count differs from requested count')
        self.pt = (VOID * 64)()
        self.perm = np.zeros(n, np.int64)
        self.iparm = np.zeros(64, np.int64)
        self.iparm[0] = 1    # honor explicit options
        self.iparm[1] = 3    # parallel nested dissection
        self.iparm[7] = 0    # no built-in iterative refinement
        self.iparm[9] = 8    # symmetric-indefinite default pivot perturbation
        self.iparm[10] = 1   # scaling for indefinite systems
        self.iparm[12] = 1   # symmetric weighted matching
        self.iparm[17] = -1  # report factor nnz after analysis
        self.iparm[20] = 3   # Bunch-Kaufman, no automatic pivot refinement
        self.iparm[26] = 1   # check sorted CSR structure
        self.iparm[34] = 1   # zero-based CSR indices
        self.iparm[59] = 0   # in-core; no implicit OOC output
        self.maxfct, self.mnum, self.mtype = I64(1), I64(1), I64(-2)
        self._n, self.msglvl = I64(n), I64(0)
        self._dummy_b = np.zeros(n, np.float64)
        self._dummy_x = np.zeros(n, np.float64)
        self.state = 'new'
        self.phase_info = {}

    def _call(self, phase: int, b: np.ndarray, x: np.ndarray, nrhs: int):
        if self._get_threads() != self.threads:
            raise RuntimeError('MKL thread count changed during factor lifecycle')
        p, count, error = I64(phase), I64(nrhs), I64(0)
        self._pardiso(self.pt, ct.byref(self.maxfct), ct.byref(self.mnum),
                      ct.byref(self.mtype), ct.byref(p), ct.byref(self._n),
                      self.a.ctypes.data_as(VOID), self.ia.ctypes.data_as(P64),
                      self.ja.ctypes.data_as(P64), self.perm.ctypes.data_as(P64),
                      ct.byref(count), self.iparm.ctypes.data_as(P64),
                      ct.byref(self.msglvl), b.ctypes.data_as(VOID),
                      x.ctypes.data_as(VOID), ct.byref(error))
        self.phase_info[phase] = {'error': int(error.value),
            'mkl_threads': int(self._get_threads()),
            'iparm_14_symbolic_peak_kb': int(self.iparm[14]),
            'iparm_15_symbolic_permanent_kb': int(self.iparm[15]),
            'iparm_16_numeric_factor_peak_kb': int(self.iparm[16]),
            'iparm_17_factor_nnz': int(self.iparm[17]),
            'iparm_13_perturbed_pivots': int(self.iparm[13])}
        if error.value != 0:
            raise RuntimeError(f'PARDISO64 phase {phase} error {error.value}')

    def analyze(self):
        if self.state != 'new':
            raise RuntimeError('analysis requires a new PARDISO handle')
        self._call(11, self._dummy_b, self._dummy_x, 1)
        self.state = 'analyzed'
        return self.memory_forecast()

    def memory_forecast(self):
        if self.state not in ('analyzed', 'factorized'):
            raise RuntimeError('phase 11 required for memory forecast')
        p = self.phase_info[11]
        kb = max(p['iparm_14_symbolic_peak_kb'],
                 p['iparm_15_symbolic_permanent_kb']+
                 p['iparm_16_numeric_factor_peak_kb'])
        return {'mkl_phase11_reported_peak_bytes': 1024*kb,
                'raw_kb': {k:v for k,v in p.items() if k.endswith('_kb')},
                'excludes': 'input CSR, 64-bit index copies, permutation, RHS/solution, Python and external concurrent processes'}

    def factorize(self):
        if self.state != 'analyzed':
            raise RuntimeError('phase 22 requires completed phase 11')
        self._call(22, self._dummy_b, self._dummy_x, 1)
        self.state = 'factorized'

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        if self.state != 'factorized':
            raise RuntimeError('phase 33 requires completed phase 22')
        b = np.asarray(rhs)
        vector = b.ndim == 1
        if vector:
            b = b.reshape(self.n, 1)
        if (b.ndim != 2 or b.shape[0] != self.n or b.shape[1] < 1 or
                b.dtype != np.float64 or not b.flags.f_contiguous or
                not np.isfinite(b).all()):
            raise ValueError('RHS must be finite float64 vector or Fortran n×nrhs')
        x = np.empty(b.shape, dtype=np.float64, order='F')
        self._call(33, b, x, b.shape[1])
        if not np.isfinite(x).all():
            raise FloatingPointError('nonfinite PARDISO64 solution')
        return x[:, 0].copy() if vector else x

    def free(self):
        if self.state == 'freed':
            return
        if self.state != 'new':
            self._call(-1, self._dummy_b, self._dummy_x, 1)
        self.state = 'freed'

    def __enter__(self):
        return self

    def __exit__(self, _kind, _value, _traceback):
        self.free()

    def mkl_version(self):
        fn = self.lib.mkl_get_version_string
        fn.argtypes = [ct.c_char_p, ct.c_int]
        fn.restype = None
        buffer = ct.create_string_buffer(256)
        fn(buffer, len(buffer))
        return buffer.value.decode(errors='replace')
