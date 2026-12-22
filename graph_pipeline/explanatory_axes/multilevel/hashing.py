"""Deterministic assignment hashing (reading R51), bound by the code identity of every stage that draws with it.

H(purpose, key) = uint64_be(sha256(f"{NS}|{purpose}|{key}")[:8]); u = H / 2**64. Per-cell and per-resample draws use a
counter-based splitmix64 salted by H(purpose, ""), so they are independent of platform and library version.
"""
from __future__ import annotations
import hashlib

import numpy as np

from .config import NS

_M64 = (1 << 64) - 1


def hkey(purpose, key):
    """H(purpose, key) for one key."""
    return int.from_bytes(hashlib.sha256(f'{NS}|{purpose}|{key}'.encode()).digest()[:8], 'big')


def hkeys(purpose, keys):
    """Vectorised H over a sequence of keys (str or int); returns uint64."""
    pre = f'{NS}|{purpose}|'.encode()
    out = np.empty(len(keys), np.uint64)
    for i, k in enumerate(keys):
        out[i] = int.from_bytes(hashlib.sha256(pre + str(k).encode()).digest()[:8], 'big')
    return out


def hunit(purpose, keys):
    """u = H / 2**64 in [0, 1) as float64 (compare the uint64 itself where exact ordering matters)."""
    return hkeys(purpose, keys).astype(np.float64) / 2.0 ** 64


def splitmix64(x):
    """Counter-based splitmix64 mix of uint64 values (numpy, wrapping arithmetic)."""
    z = np.asarray(x, dtype=np.uint64).copy()
    with np.errstate(over='ignore'):
        z = z + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return z


def stream(purpose, counters):
    """Deterministic uint64 draws for integer counters, salted by H(purpose, '')."""
    salt = np.uint64(hkey(purpose, ''))
    return splitmix64(np.asarray(counters, dtype=np.uint64) ^ salt)
