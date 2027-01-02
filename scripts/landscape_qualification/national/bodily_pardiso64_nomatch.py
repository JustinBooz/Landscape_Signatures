"""Versioned PARDISO64 strategy: externally equilibrated K, no MKL match/scale.

This is a prospective same-objective factor strategy. The live original
PARDISO64 wrapper remains unchanged; no permutation is reused on input.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from bodily_pardiso64 import LIBRARY, Pardiso64


class Pardiso64NoMatch(Pardiso64):
    """Documented phase-11 controls explicitly set before first MKL call."""

    def __init__(self, upper_csr, *, threads: int = 1, library: Path = LIBRARY):
        super().__init__(upper_csr, threads=threads, library=library)
        self.iparm[4] = 2   # return computed fill-reducing permutation
        self.iparm[10] = 0  # no additional MKL internal scaling
        self.iparm[12] = 0  # no value-dependent weighted matching
        if self.iparm[1] != 3 or self.iparm[20] != 3 or self.iparm[34] != 1:
            raise RuntimeError('parallel ND, fixed BK pivoting or zero indexing changed')

    def permutation_report(self) -> dict:
        """Validate computed zero-based P and hash it; never treat as reusable."""
        if self.state not in ('analyzed','factorized'):
            raise RuntimeError('phase 11 required for permutation')
        if self.iparm[4] != 2 or self.iparm[30] != 0 or self.iparm[35] != 0:
            raise RuntimeError('computed-permutation control changed')
        p=self.perm
        if p.dtype != np.int64 or p.shape != (self.n,) or np.any(p<0) or np.any(p>=self.n):
            raise ValueError('PARDISO did not return zero-based int64 permutation')
        seen=np.zeros(self.n,dtype=np.int32)
        for lo in range(0,self.n,1_000_000):
            np.add.at(seen,p[lo:lo+1_000_000],1)
        if not np.all(seen==1):
            raise ValueError('PARDISO permutation is not a bijection')
        digest=hashlib.sha256(memoryview(p).cast('B')).hexdigest()
        return {'entries':self.n,'dtype':'int64','zero_based':True,
                'sha256_payload':digest,
                'reuse_admitted':False,
                'note':'Computed ordering only; reuse would require exact sparsity and value-dependency analysis'}
