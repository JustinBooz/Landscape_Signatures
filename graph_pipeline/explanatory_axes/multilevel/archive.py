"""Flat sparse-atom archive readers, view batches, pooled vectors, compact subset archives and the identity spot-check
(generation mlaxes_20261002; contract "Code to build": archive.py; INTERFACES.md archive.py).

Verified idioms kept from scripts/one_off/sparse_atom_full_gram.py (open_archive, read_part; data_contracts.md A2, B, C):
  - indices_uint16.mmap and values_uint16.mmap are padded on disk: they are opened with shape=(nnz,);
  - values are float16 BITS stored as uint16, decoded with .view(np.float16) (never a numeric cast);
  - a token is divided by its stored token_l2 (L2 of its fp16 code values): the unit token of spec §3;
  - indptr.npy is global and absolute (token t = 64*row + cell spans indptr[t]:indptr[t+1]);
  - atom indices are unsorted within a token and never repeated within a token;
  - mask bit c of the little-endian uint64 is cell c; primary_bits 1 = retained, invalid_bits 1 = no patch data.
Only usable cells (ledger usable_bits = retained & nonzero code; R06, R54) are returned. A usable cell outside the retained
mask, inside the invalid mask, or with token_l2 = 0 is an identity error (StageRefused).

Recorded deviation: the contract lists read_part under "Reused, not rewritten". read_part decodes a whole part under the
primary mask, while these stages read sparse row picks under the ledger's usable bits (the development sample is a small
fraction of the rows), so the slice reader is re-implemented with the same idioms (FlatArchive._span) and is tested bit for
bit against read_part on real parts (tests/test_archive.py::test_real_read_rows_equals_read_part).
"""
from __future__ import annotations
import errno
import hashlib
import inspect
import json
import os
import re
import shutil
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import config as C
from . import schema
from .schema import TRACK_CODE, ViewBatch, popcount64, unpack_bits
from .store import StageRefused, require, hkeys, log, atomic_json, atomic_npy, clean, digest, sha

D = C.D_ATOMS
CELLS = C.CELLS
MEAN_NNZ_PER_TOKEN = 64.64          # data_contracts.md B (68,573,431,153 / 1,060,900,096): fallback storage projection only
COALESCE_GAP_ROWS = 16              # engineering: unselected rows read through to merge two spans of one part
MAX_SPAN_ROWS = 4096                # engineering: bound on the row extent of one memmap read
CHUNK_NNZ = 1 << 26                 # engineering: target nonzeros per subset-build chunk (whole parts)
PRIOR_INVENTORY = C.GP / 'outputs_v2_7b/landscape_signal_index_20260923/inventory.json'
SUBSET_FILES = {'indptr.npy': np.int64, 'indices.npy': np.uint16, 'values.npy': np.uint16, 'token_l2.npy': np.float32,
                'tok_row.npy': np.int64, 'tok_cell.npy': np.int8}
TOKEN_FILES = ('indptr.npy', 'token_l2.npy', 'tok_row.npy', 'tok_cell.npy')      # indexed by token; the others by nonzero
SUBSET_LAYOUT = 2                   # 2: plan binds the build code; views.parquet bound to the manifest on every open
SUBSET_STREAMS = dict(dev='fit', selection='selection')                         # stream -> capture track it must hold
L2_RTOL = 1e-6                      # spot-check: stored token L2 against the builder's float32 norm of the codes shard
ATOM_TOTALS = ['summed_activation', 'active_tokens', 'capture_weighted_activation']   # rows of atom_map_totals.npy
_NO_PREALLOC = {errno.EOPNOTSUPP, errno.ENOTSUP, errno.ENOSYS, errno.EINVAL}       # posix_fallocate unsupported here


def source_of(stem):
    """Source cohort of a shard stem (sparse_atom_full_gram.source)."""
    return re.sub(r'-\d{6}$', '', stem.split('__')[-1])


def _sha_arrays(*arrays):
    """sha256 over the raw bytes of contiguous arrays in order (== B.sha_bytes of the archive part receipts)."""
    h = hashlib.sha256()
    for a in arrays:
        a = np.asarray(a)
        h.update(memoryview(np.ascontiguousarray(a)).cast('B') if a.size else b'')
    return h.hexdigest()

# ------------------------------------------------------------------------------------------------------------ blocks
@dataclass
class TokenBlock:
    """Usable tokens of sorted rows: row-major, cells ascending; values unit-normalised float32 (fp16 bits / token_l2)."""
    rows: np.ndarray        # (R,) int64 requested rows
    bits: np.ndarray        # (R,) uint64 usable bits
    n_cells: np.ndarray     # (R,) int16 |E_i|
    tok_row: np.ndarray     # (T,) int64
    tok_cell: np.ndarray    # (T,) int8
    indptr: np.ndarray      # (T+1,) int64
    idx: np.ndarray         # (nnz,) int32 atom index (after an atom map: compact index)
    val: np.ndarray         # (nnz,) float32
    l2: np.ndarray          # (T,) float32 stored token L2 of the full fp16 code
    dim: int = D

    @property
    def n_tokens(self):
        return len(self.tok_row)

    @property
    def nnz(self):
        return len(self.idx)


@dataclass
class RawBlock:
    """As TokenBlock with the stored representation: uint16 atom indices and fp16 bits (exact)."""
    rows: np.ndarray
    bits: np.ndarray
    n_cells: np.ndarray
    tok_row: np.ndarray
    tok_cell: np.ndarray
    indptr: np.ndarray
    idx: np.ndarray         # (nnz,) uint16
    vbits: np.ndarray       # (nnz,) uint16 float16 bits
    l2: np.ndarray
    dim: int = D

    @property
    def n_tokens(self):
        return len(self.tok_row)

    def decode(self):
        """x_ic = view(fp16 bits) / token_l2 in float32 (fp16 is exact in fp32; IEEE division correctly rounded)."""
        return TokenBlock(self.rows, self.bits, self.n_cells, self.tok_row, self.tok_cell, self.indptr,
                          self.idx.astype(np.int32), decode_values(self.vbits, self.l2, np.diff(self.indptr)),
                          self.l2, self.dim)


def decode_values(vbits, l2, lens):
    """float32 unit-token values from fp16 bits: vbits.view(float16) / repeat(token_l2, lens)."""
    vbits = np.asarray(vbits)
    require(vbits.dtype == np.uint16, f'fp16 bits must be stored as uint16 (got {vbits.dtype}); never cast values')
    val = vbits.view(np.float16).astype(np.float32)
    if len(val):
        val /= np.repeat(np.asarray(l2, np.float32), lens)
    return val


def check_atom_map(atom_map):
    """Validate an atom map (int32 (32768,), -1 = drop, kept atoms -> a permutation of 0..dim-1); returns dim."""
    m = np.asarray(atom_map)
    require(m.shape == (D,) and m.dtype == np.int32, 'atom map must be int32 of shape (32768,)')
    kept = np.sort(m[m >= 0])
    require(np.array_equal(kept, np.arange(len(kept), dtype=np.int32)) and np.all(m >= -1),
            'atom map must send kept atoms to a permutation of 0..dim-1 and dropped atoms to -1')
    return int(len(kept))


def _remap(idx, vbits, lens, atom_map):
    """Apply an atom map inside each token: dropped atoms vanish, order and stored values of the others are kept."""
    m = atom_map[idx]
    keep = m >= 0
    tok = np.repeat(np.arange(len(lens)), lens)
    return m[keep].astype(np.uint16), vbits[keep], np.bincount(tok[keep], minlength=len(lens)).astype(np.int64)

# ------------------------------------------------------------------------------------------------------------ the archive
class FlatArchive:
    """Memmaps of the flat archive and the primary/invalid mask bits; the parts table in row order."""

    def __init__(self, root, mask_dir, check_pointers=True):
        self.root, self.mask_dir = Path(root), Path(mask_dir)
        L = self.layout = json.loads((self.root / 'layout.json').read_text())
        done = self.complete = json.loads((self.root / 'complete.json').read_text())
        self.layout_sha256 = sha(self.root / 'layout.json')
        require(done.get('complete') is True and done.get('layout_sha256') == self.layout_sha256,
                f'flat archive {self.root}: complete.json absent, incomplete or bound to another layout')
        self.n_rows, self.n_tokens, self.nnz = int(L['rows']), int(L['tokens']), int(L['nnz'])
        require(all(int(done[k]) == int(L[k]) for k in ('rows', 'tokens', 'nnz')) and self.n_tokens == CELLS * self.n_rows,
                'flat archive counts disagree between layout.json and complete.json')
        require((L['index_dtype'], L['value_dtype'], L['pointer_dtype']) == ('uint16', 'float16_bits_uint16', 'int64'),
                'unexpected flat archive dtypes')
        parts = sorted(L['parts'], key=lambda p: p['row_start'])
        self.parts = parts
        self.stems = [p['stem'] for p in parts]
        for k in ('row_start', 'row_end', 'token_start', 'token_end', 'nnz_start', 'nnz_end'):
            setattr(self, k, np.array([p[k] for p in parts], np.int64))
        rs, re_ = self.row_start, self.row_end
        require(len(parts) > 0 and rs[0] == 0 and re_[-1] == self.n_rows and np.all(rs[1:] == re_[:-1])
                and np.all(re_ > rs), 'archive parts must tile the rows contiguously')
        require(np.array_equal(self.token_start, CELLS * rs) and np.array_equal(self.token_end, CELLS * re_)
                and self.nnz_start[0] == 0 and self.nnz_end[-1] == self.nnz
                and np.all(self.nnz_start[1:] == self.nnz_end[:-1]), 'archive part token/nnz ranges inconsistent')
        self.indptr = np.load(self.root / 'indptr.npy', mmap_mode='r')
        require(self.indptr.shape == (self.n_tokens + 1,) and self.indptr.dtype == np.int64, 'indptr shape/dtype')
        for name in ('indices_uint16.mmap', 'values_uint16.mmap'):
            require((self.root / name).stat().st_size >= 2 * self.nnz, f'{name} shorter than its logical length')
        self.indices = np.memmap(self.root / 'indices_uint16.mmap', dtype=np.uint16, mode='r', shape=(self.nnz,))
        self.values = np.memmap(self.root / 'values_uint16.mmap', dtype=np.uint16, mode='r', shape=(self.nnz,))
        self.token_l2 = np.load(self.root / 'token_l2.npy', mmap_mode='r')
        require(self.token_l2.shape == (self.n_tokens,) and self.token_l2.dtype == np.float32, 'token_l2 shape/dtype')
        self.primary_bits = np.load(self.mask_dir / 'primary_bits.npy', mmap_mode='r')
        self.invalid_bits = np.load(self.mask_dir / 'invalid_bits.npy', mmap_mode='r')
        for b in (self.primary_bits, self.invalid_bits):
            require(b.shape == (self.n_rows,) and b.dtype == np.uint64, 'mask bits shape/dtype')
        if check_pointers:
            ip = self.indptr
            require(int(ip[0]) == 0 and int(ip[-1]) == self.nnz
                    and np.array_equal(np.asarray(ip[self.token_start]), self.nnz_start)
                    and np.array_equal(np.asarray(ip[self.token_end]), self.nnz_end),
                    'indptr disagrees with the part nnz ranges')
        self.stats = dict(bytes=0, seconds=0.0, spans=0, rows=0, tokens=0, nnz=0)

    # identity and parts
    def identity(self, full=False):
        """Archive identity: sha256 of complete.json (binds the product hashes) and layout.json; mask files by size, and
        by sha256 when full (mtime omitted so the identity is content-only)."""
        x = dict(archive=str(self.root), complete_sha256=sha(self.root / 'complete.json'),
                 layout_sha256=self.layout_sha256, rows=self.n_rows, tokens=self.n_tokens, nnz=self.nnz,
                 parts=len(self.stems), mask_dir=str(self.mask_dir))
        for name in ('primary_bits.npy', 'invalid_bits.npy'):
            p = self.mask_dir / name
            x[name] = dict(bytes=p.stat().st_size, **({'sha256': sha(p)} if full else {}))
        return x

    def part_of(self, rows):
        """Archive part index of each global row."""
        return np.searchsorted(self.row_start, np.asarray(rows, np.int64), side='right') - 1

    def cohorts(self):
        """[name, first part, last part + 1] per source cohort in row order (sparse_atom_full_gram.cohorts)."""
        out = []
        for j, s in enumerate(self.stems):
            c = source_of(s)
            if out and out[-1][0] == c:
                out[-1][2] = j + 1
            else:
                out.append([c, j, j + 1])
        require(len({c[0] for c in out}) == len(out), 'source cohorts must be contiguous')
        return out

    # reading
    def _prep(self, rows, bits, check):
        rows = np.ascontiguousarray(rows, dtype=np.int64)
        bits = np.ascontiguousarray(bits, dtype=np.uint64)
        require(rows.ndim == 1 and bits.shape == rows.shape, 'rows and usable_bits must be 1-D of equal length')
        if len(rows):
            require(rows[0] >= 0 and rows[-1] < self.n_rows, 'rows out of range')
            require(np.all(rows[1:] > rows[:-1]), 'rows must be sorted and unique')
            if check:
                ret = np.asarray(self.primary_bits[rows]); inv = np.asarray(self.invalid_bits[rows])
                bad = np.flatnonzero((bits & ~ret) | (bits & inv))
                require(not len(bad), f'identity: usable cells outside the retained mask (or invalid) at rows '
                                      f'{rows[bad[:5]].tolist()}')
        return rows, bits

    def _spans(self, rows):
        """(k0, k1) ranges of rows read by one memmap slice: one part, gaps <= COALESCE_GAP_ROWS, extent <= MAX_SPAN_ROWS."""
        if not len(rows):
            return []
        part = self.part_of(rows)
        cut = np.flatnonzero((part[1:] != part[:-1]) | (np.diff(rows) > COALESCE_GAP_ROWS + 1)) + 1
        out = []
        for a, b in zip(np.r_[0, cut], np.r_[cut, len(rows)]):
            a, b = int(a), int(b)
            if rows[b - 1] - rows[a] < MAX_SPAN_ROWS:
                out.append((a, b))
                continue
            k = (rows[a:b] - rows[a]) // MAX_SPAN_ROWS
            sub = np.flatnonzero(k[1:] != k[:-1]) + 1
            out += [(a + int(s), a + int(e)) for s, e in zip(np.r_[0, sub], np.r_[sub, b - a])]
        return out

    def _span(self, rows, bits, check, want):
        """Usable tokens of one span: global token ids, lengths, and (want) indices / fp16 bits, with token_l2."""
        t_start = time.perf_counter()
        a, b = int(rows[0]), int(rows[-1]) + 1
        t0, t1 = CELLS * a, CELLS * b
        ptr = np.array(self.indptr[t0:t1 + 1], np.int64)
        rb = np.zeros(b - a, np.uint64)
        rb[rows - a] = bits
        tm = unpack_bits(rb).ravel()
        sel = np.flatnonzero(tm)
        lens_all = np.diff(ptr)
        lens = lens_all[sel]
        l2 = np.array(self.token_l2[t0:t1], np.float32)[sel]
        nbytes = 8 * (t1 - t0 + 1) + 4 * (t1 - t0)
        if check and len(sel) and not np.all(l2 > 0):
            t = int(sel[np.flatnonzero(~(l2 > 0))[0]]) + t0
            raise StageRefused(f'identity: usable cell with token_l2 = 0 (zero code) at row {t // CELLS} cell {t % CELLS}')
        ix = vb = None
        if want != 'counts' and len(sel):
            lo, hi = int(ptr[0]), int(ptr[-1])
            keep = np.repeat(tm, lens_all)
            ix = np.asarray(self.indices[lo:hi])[keep]
            nbytes += 2 * (hi - lo)
            if want == 'all':
                vb = np.asarray(self.values[lo:hi])[keep]
                nbytes += 2 * (hi - lo)
            if check and len(ix):
                require(int(ix.max()) < D, f'identity: atom index out of range in rows {a}..{b - 1}')
        elif want != 'counts':
            ix = np.zeros(0, np.uint16); vb = np.zeros(0, np.uint16)
        st = self.stats
        st['bytes'] += nbytes; st['seconds'] += time.perf_counter() - t_start; st['spans'] += 1
        return sel + t0, lens, ix, vb, l2

    def read_raw(self, rows, usable_bits, atom_map=None, check=True):
        """Stored representation of the usable cells of sorted unique rows (RawBlock); atom_map applied in place."""
        rows, bits = self._prep(rows, usable_bits, check)
        dim = D if atom_map is None else check_atom_map(atom_map)
        got = [self._span(rows[k0:k1], bits[k0:k1], check, 'all') for k0, k1 in self._spans(rows)]
        cat = lambda i, dt: np.concatenate([g[i] for g in got]).astype(dt, copy=False) if got else np.zeros(0, dt)
        tok, lens, ix, vb, l2 = cat(0, np.int64), cat(1, np.int64), cat(2, np.uint16), cat(3, np.uint16), cat(4, np.float32)
        if atom_map is not None:
            ix, vb, lens = _remap(ix, vb, lens, np.asarray(atom_map))
        ptr = np.zeros(len(lens) + 1, np.int64)
        np.cumsum(lens, out=ptr[1:])
        n = popcount64(bits).astype(np.int16)
        require(len(tok) == int(n.sum()), 'identity: token count differs from the usable-bit count')
        st = self.stats
        st['rows'] += len(rows); st['tokens'] += len(tok); st['nnz'] += len(ix)
        return RawBlock(rows, bits, n, tok // CELLS, (tok % CELLS).astype(np.int8), ptr, ix, vb, l2, dim)

    def read_rows(self, rows, usable_bits, atom_map=None, check=True):
        """Usable unit tokens x_ic of sorted unique rows (spec §3; R06): only cells with bit set in usable_bits, values
        float16 bits viewed as float16 / stored token L2, atom indices int32 (remapped by atom_map, -1 = drop)."""
        return self.read_raw(rows, usable_bits, atom_map, check).decode()

    def row_nnz(self, rows, usable_bits, atom_map=None, check=True):
        """Nonzeros of the usable cells of each row (after the atom map when given); reads indptr only without a map."""
        rows, bits = self._prep(rows, usable_bits, check)
        out = np.zeros(len(rows), np.int64)
        for k0, k1 in self._spans(rows):
            r = rows[k0:k1]
            tok, lens, ix, _, _ = self._span(r, bits[k0:k1], check, 'counts' if atom_map is None else 'indices')
            if atom_map is not None and len(tok):
                keep = np.asarray(atom_map)[ix] >= 0
                lens = np.bincount(np.repeat(np.arange(len(lens)), lens)[keep], minlength=len(lens))
            w = np.bincount(tok // CELLS - r[0], weights=lens, minlength=int(r[-1] - r[0]) + 1)
            out[k0:k1] = np.rint(w[r - r[0]]).astype(np.int64)
        return out

    def part_receipt(self, j):
        p = self.root / 'parts' / f'{self.stems[j]}.json'
        return json.loads(p.read_text()) if p.exists() else None


def open_flat(archive=None, mask_dir=None, check_pointers=True):
    """The flat archive (config.INPUTS['archive']) with the frozen exterior mask v1 bits (config.INPUTS['mask_dir'])."""
    return FlatArchive(archive or C.INPUTS['archive'], mask_dir or C.INPUTS['mask_dir'], check_pointers)

# ------------------------------------------------------------------------------------------------------------ view batches
@dataclass
class _Views:
    rows: np.ndarray
    capture: np.ndarray
    omega: np.ndarray
    bits: np.ndarray
    n: np.ndarray
    coords: np.ndarray | None


def _views(views_df, omega=None):
    """Views sorted by global_index (stable); omega aligned with views_df rows (default: its omega column)."""
    g = views_df['global_index'].to_numpy(np.int64)
    order = np.argsort(g, kind='stable')
    if omega is None:
        require('omega' in views_df.columns, 'views have no omega column; pass the stream omega')
        omega = views_df['omega'].to_numpy(np.float64)
    omega = np.asarray(omega, np.float64)
    require(omega.shape == g.shape and np.all(np.isfinite(omega)) and np.all(omega >= 0), 'omega must be finite >= 0')
    bits = views_df['usable_bits'].to_numpy(np.uint64)[order]
    n = popcount64(bits).astype(np.int16)
    if 'n_usable' in views_df.columns:
        require(np.array_equal(views_df['n_usable'].to_numpy(np.int64)[order], n.astype(np.int64)),
                'identity: n_usable differs from popcount(usable_bits)')
    rows = g[order]
    require(len(rows) < 2 or np.all(rows[1:] > rows[:-1]), 'views must have unique global_index')
    coords = None
    if {'capture_e', 'capture_n'} <= set(views_df.columns):
        coords = np.stack([views_df['capture_e'].to_numpy(np.float64), views_df['capture_n'].to_numpy(np.float64)], 1)[order]
    cap = views_df['capture_id'].to_numpy(np.int64)[order] if 'capture_id' in views_df.columns else np.full(len(g), -1)
    return _Views(rows, cap, omega[order], bits, n, coords)


def _cells_match(tok_view, tok_cell, n, bits):
    """Token cells of each view strictly ascending and equal to its usable bits (the token count per view is n)."""
    if not len(tok_cell):
        return True
    c = np.asarray(tok_cell).astype(np.int64)
    if c.min() < 0 or c.max() >= CELLS or np.any(np.diff(np.asarray(tok_view, np.int64) * CELLS + c) <= 0):
        return False
    n = np.asarray(n, np.int64)
    starts = (np.cumsum(n) - n)[n > 0]
    ors = np.bitwise_or.reduceat(np.left_shift(np.uint64(1), c.astype(np.uint64)), starts)
    return np.array_equal(ors, np.asarray(bits, np.uint64)[n > 0])


def _batch(vw, v0, v1, blk):
    """ViewBatch of views v0:v1 from a block of exactly their rows (tokens checked to belong to their view and cell)."""
    rows, n = vw.rows[v0:v1], vw.n[v0:v1]
    tok_view = np.repeat(np.arange(v1 - v0, dtype=np.int32), n)
    require(np.array_equal(blk.rows, rows) and len(blk.tok_row) == len(tok_view)
            and np.array_equal(blk.tok_row, rows[tok_view]), 'identity: tokens do not belong to their views')
    require(_cells_match(tok_view, blk.tok_cell, n, vw.bits[v0:v1]),
            'identity: token cells differ from the usable bits of their views')
    return ViewBatch(rows=rows, capture=vw.capture[v0:v1], omega=vw.omega[v0:v1], n_cells=n, bits=vw.bits[v0:v1],
                     tok_view=tok_view, tok_cell=blk.tok_cell, indptr=blk.indptr, idx=blk.idx, val=blk.val,
                     coords=None if vw.coords is None else vw.coords[v0:v1], dim=blk.dim)


def flat_part_batches(flat, views_df, omega, batch_views, atom_map=None, parts=None):
    """(part, ViewBatch) straight from the flat archive, part by part in row order; batches never span parts, so a
    consumer can checkpoint per part. parts restricts to the given archive parts."""
    vw = _views(views_df, omega)
    if not len(vw.rows):
        return
    part = flat.part_of(vw.rows)
    cut = np.flatnonzero(part[1:] != part[:-1]) + 1
    keep = None if parts is None else {int(j) for j in parts}
    for s, e in zip(np.r_[0, cut], np.r_[cut, len(part)]):
        j = int(part[s])
        if keep is not None and j not in keep:
            continue
        for v0 in range(int(s), int(e), batch_views):
            v1 = min(int(e), v0 + batch_views)
            yield j, _batch(vw, v0, v1, flat.read_rows(vw.rows[v0:v1], vw.bits[v0:v1], atom_map))


def flat_batches(flat, views_df, omega, batch_views, atom_map=None, parts=None):
    """schema.ViewBatch of the given views straight from the flat archive (tokens view-major, cells ascending)."""
    for _, b in flat_part_batches(flat, views_df, omega, batch_views, atom_map, parts):
        yield b

# ------------------------------------------------------------------------------------------------------------ subset archives
def _npy_header(path):
    with open(path, 'rb') as f:
        major, _ = np.lib.format.read_magic(f)
        shape, fortran, dtype = getattr(np.lib.format, f'read_array_header_{major}_0')(f)
        return f.tell(), shape, dtype, fortran


def _npy_create(path, dtype, n):
    """An .npy file of exact final size (header + n elements) whose data blocks are reserved with posix_fallocate. A
    filesystem that cannot preallocate (EOPNOTSUPP, ENOSYS, EINVAL) leaves a sparse file; any other failure (ENOSPC,
    EFBIG, EIO, ...) removes the file and refuses (StageRefused), so a build never fills the disk while writing."""
    dtype = np.dtype(dtype)
    nbytes = int(n) * dtype.itemsize
    err = None
    with open(path, 'wb') as f:
        np.lib.format.write_array_header_1_0(f, dict(descr=np.lib.format.dtype_to_descr(dtype), fortran_order=False,
                                                     shape=(int(n),)))
        off = f.tell()
        f.truncate(off + nbytes)
        if nbytes:
            try:
                os.posix_fallocate(f.fileno(), off, nbytes)
            except AttributeError:
                pass
            except OSError as e:
                if e.errno not in _NO_PREALLOC:
                    err = e
        if err is None:
            f.flush(); os.fsync(f.fileno())
    if err is not None:
        Path(path).unlink(missing_ok=True)
        st = os.statvfs(Path(path).parent)
        raise StageRefused(f'{path}: cannot reserve {nbytes / 2**30:.3f} GiB ({errno.errorcode.get(err.errno, err.errno)}: '
                           f'{err.strerror}); {st.f_bavail * st.f_frsize / 2**30:.1f} GiB free; file removed')
    return off


def _npy_write(path, off, start, a):
    a = np.ascontiguousarray(a)
    if not a.size:
        return
    with open(path, 'r+b') as f:
        f.seek(off + int(start) * a.itemsize)
        f.write(memoryview(a).cast('B'))
        f.flush(); os.fsync(f.fileno())


def _range_sha(path, off, itemsize, start, count):
    h = hashlib.sha256()
    left = int(count) * itemsize
    with open(path, 'rb') as f:
        f.seek(off + int(start) * itemsize)
        while left > 0:
            b = f.read(min(left, 16 << 20))
            if not b:
                return None
            h.update(b); left -= len(b)
    return h.hexdigest()


def _mem_sha(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(memoryview(a).cast('B') if a.size else b'').hexdigest()


def views_digest(views):
    """sha256 of the per-row pandas hashes of a views table (content identity of the stream's view rows)."""
    import pandas as pd
    return hashlib.sha256(pd.util.hash_pandas_object(views, index=False).to_numpy().tobytes()).hexdigest()


def projected_bytes(views_df, flat=None):
    """Projected subset-archive bytes from the usable-cell counts and the mean nonzeros per token of each view's archive
    part (layout.json; the whole-archive mean 64.64 without an archive). The build checks the exact plan sizes again."""
    t = popcount64(views_df['usable_bits'].to_numpy(np.uint64)).astype(np.int64)
    if flat is not None and len(t):
        part = flat.part_of(views_df['global_index'].to_numpy(np.int64))
        mean = (flat.nnz_end - flat.nnz_start) / np.maximum(flat.token_end - flat.token_start, 1)
        nnz = float((t * mean[part]).sum())
    else:
        nnz = float(t.sum()) * MEAN_NNZ_PER_TOKEN
    return int(t.sum() * (8 + 8 + 1 + 4) + 8 + nnz * 4 + 256 * len(views_df))


class SubsetArchive:
    """Compact on-disk archive of one stream's usable tokens (development sample, selection) under gen.fast/<name>/.

    Files: views.parquet (the stream's view rows, sorted by global_index), indptr.npy int64 (T+1), indices.npy uint16,
    values.npy uint16 (fp16 bits, exact), token_l2.npy float32, tok_row.npy int64, tok_cell.npy int8, manifest.json (row
    and bit list sha256, views.parquet sha256, build code, counts, source archive identity, per-chunk hashes). Tokens are
    view-major, cells ascending. views.parquet is checked against the manifest whenever it is read.
    """

    def __init__(self, path, verify=False):
        self.path = Path(path)
        mp = self.path / 'manifest.json'
        require(mp.exists(), f'subset archive {self.path}: no manifest.json (incomplete build)')
        self.manifest = json.loads(mp.read_text())
        m = self.manifest
        require(m.get('complete') is True and m.get('layout') == SUBSET_LAYOUT, f'subset archive {self.path}: incomplete '
                f'or of another layout ({m.get("layout")} != {SUBSET_LAYOUT})')
        self.dim, self.n_views, self.n_tokens, self.nnz = int(m['dim']), int(m['n_views']), int(m['n_tokens']), int(m['nnz'])
        shapes = {'indptr.npy': self.n_tokens + 1, 'indices.npy': self.nnz, 'values.npy': self.nnz,
                  'token_l2.npy': self.n_tokens, 'tok_row.npy': self.n_tokens, 'tok_cell.npy': self.n_tokens}
        self.arrays = {}
        for f, dt in SUBSET_FILES.items():
            a = np.load(self.path / f, mmap_mode='r')
            require(a.shape == (shapes[f],) and a.dtype == np.dtype(dt), f'subset archive {self.path}: {f} shape/dtype')
            self.arrays[f[:-4]] = a
        require(int(self.arrays['indptr'][-1]) == self.nnz and int(self.arrays['indptr'][0]) == 0,
                f'subset archive {self.path}: indptr ends')
        self._views = None
        if verify:
            self.verify()

    @classmethod
    def build(cls, store, name, views_df, flat, atom_map=None, chunk_nnz=CHUNK_NNZ, progress=None, replace_stale=False,
              stop_after=None, rebuild=False):
        """Build (or resume) the subset archive gen.fast/<name>/ from the flat archive; see build_subset."""
        return build_subset(store, name, views_df, flat, atom_map, chunk_nnz, progress, replace_stale, stop_after, rebuild)

    @property
    def views(self):
        """views.parquet, refused unless its sha256 is the manifest's and its global_index / usable_bits columns hash to
        the manifest's row and bit lists (the rows the tokens were written for)."""
        if self._views is None:
            import pandas as pd
            p, m = self.path / 'views.parquet', self.manifest
            require(p.exists() and sha(p) == m.get('views_parquet_sha256'),
                    f'subset archive {self.path}: views.parquet absent or differs from its manifest')
            v = pd.read_parquet(p)
            g = v['global_index'].to_numpy(np.int64)
            require(len(v) == self.n_views and (len(g) < 2 or np.all(g[1:] > g[:-1])) and _mem_sha(g) == m['rows_sha256']
                    and _mem_sha(v['usable_bits'].to_numpy(np.uint64)) == m['bits_sha256'],
                    f'subset archive {self.path}: views.parquet rows or usable bits differ from the manifest')
            self._views = v
        return self._views

    def files(self):
        return [self.path / f for f in ['views.parquet', *SUBSET_FILES, 'manifest.json']]

    def counts(self):
        m = self.manifest
        return dict(views=m['n_views'], captures=m['n_captures'], tokens=m['n_tokens'], nnz=m['nnz'], bytes=m['bytes'],
                    dim=m['dim'], chunks=len(m['chunks']))

    def verify(self):
        """Deep check: the chunk list against its content hash and tiling, every chunk range re-hashed against the
        manifest, the final indptr entry, and views.parquet against its sha256 and the row / bit lists."""
        m = self.manifest
        require(digest(m['chunks']) == m.get('content_sha256'), f'subset archive {self.path}: chunk list differs from '
                                                                 'its content hash')
        for key, total in (('tokens', self.n_tokens), ('nnz', self.nnz)):
            a, b = [c[key][0] for c in m['chunks']], [c[key][1] for c in m['chunks']]
            require(a == [0] + b[:-1] if a else total == 0, f'subset archive {self.path}: chunk {key} ranges do not tile '
                                                             f'0..{total}')
            require(not b or b[-1] == total, f'subset archive {self.path}: chunk {key} ranges end before {total}')
        for ch in m['chunks']:
            for f, h in ch['sha256'].items():
                off, _, dt, _ = _npy_header(self.path / f)
                start, end = ch['tokens'] if f in TOKEN_FILES else ch['nnz']
                require(_range_sha(self.path / f, off, dt.itemsize, start, end - start) == h,
                        f'subset archive {self.path}: {f} chunk {ch["k"]} differs from its manifest hash')
        off = _npy_header(self.path / 'indptr.npy')[0]
        require(_range_sha(self.path / 'indptr.npy', off, 8, self.n_tokens, 1) == _mem_sha(np.array([self.nnz], np.int64)),
                f'subset archive {self.path}: final indptr entry')
        self._views = None
        _ = self.views
        return True

    def batches(self, batch_views, omega=None):
        """schema.ViewBatch of consecutive views (global_index order): values fp16 bits / token_l2 in float32, tokens
        view-major, cells ascending. omega aligned with self.views (default: its omega column)."""
        vw = _views(self.views, omega)
        A = self.arrays
        vptr = np.zeros(self.n_views + 1, np.int64)
        np.cumsum(vw.n, out=vptr[1:])
        require(vptr[-1] == self.n_tokens, f'subset archive {self.path}: views and tokens disagree')
        for v0 in range(0, self.n_views, batch_views):
            v1 = min(self.n_views, v0 + batch_views)
            t0, t1 = int(vptr[v0]), int(vptr[v1])
            ip = np.array(A['indptr'][t0:t1 + 1], np.int64)
            lo, hi = int(ip[0]), int(ip[-1])
            l2 = np.array(A['token_l2'][t0:t1])
            lens = np.diff(ip)
            blk = TokenBlock(vw.rows[v0:v1], vw.bits[v0:v1], vw.n[v0:v1], np.array(A['tok_row'][t0:t1]),
                             np.array(A['tok_cell'][t0:t1]), ip - lo, np.array(A['indices'][lo:hi]).astype(np.int32),
                             decode_values(np.array(A['values'][lo:hi]), l2, lens), l2, self.dim)
            yield _batch(vw, v0, v1, blk)


def build_code():
    """sha256 of the source text that defines the bytes and receipts of a subset archive (row selection and order, slice
    reads, atom map, plan, writes, chunk hashes, views digest, bit helpers). A plan binds it, so chunk receipts written by
    other code are never reused (build handoff: "A success marker is reusable only when its upstream bindings match")."""
    src = ''.join(inspect.getsource(f) for f in (
        FlatArchive, RawBlock, _remap, check_atom_map, _views, _plan, _chunk_ok, _sizes, prepare_subset, execute_subset,
        _npy_header, _npy_create, _npy_write, _range_sha, _mem_sha, views_digest, schema.popcount64, schema.unpack_bits))
    src += repr((SUBSET_LAYOUT, [(f, np.dtype(t).str) for f, t in SUBSET_FILES.items()], TOKEN_FILES, D, CELLS))
    return hashlib.sha256(src.encode()).hexdigest()


def _plan(name, vw, row_nnz, flat, atom_map, dim, chunk_nnz, views_sha256):
    """Deterministic build plan: chunk = whole consecutive archive parts with about chunk_nnz nonzeros."""
    V = len(vw.rows)
    tok_ptr = np.zeros(V + 1, np.int64); np.cumsum(vw.n, out=tok_ptr[1:])
    nnz_ptr = np.zeros(V + 1, np.int64); np.cumsum(row_nnz, out=nnz_ptr[1:])
    chunks = []
    if V:
        part = flat.part_of(vw.rows)
        cut = np.flatnonzero(part[1:] != part[:-1]) + 1
        for s, e in zip(np.r_[0, cut], np.r_[cut, V]):
            s, e = int(s), int(e)
            if chunks and nnz_ptr[e] - nnz_ptr[chunks[-1]['views'][0]] <= chunk_nnz:
                chunks[-1]['views'][1] = e; chunks[-1]['parts'][1] = int(part[s]) + 1
            else:
                chunks.append(dict(views=[s, e], parts=[int(part[s]), int(part[s]) + 1]))
    for k, ch in enumerate(chunks):
        s, e = ch['views']
        ch.update(k=k, tokens=[int(tok_ptr[s]), int(tok_ptr[e])], nnz=[int(nnz_ptr[s]), int(nnz_ptr[e])],
                  rows_sha256=_mem_sha(vw.rows[s:e]))
    return dict(layout=SUBSET_LAYOUT, name=name, code_sha256=build_code(), n_views=V,
                n_captures=int(len(np.unique(vw.capture))), n_tokens=int(tok_ptr[-1]), nnz=int(nnz_ptr[-1]),
                rows_sha256=_mem_sha(vw.rows), bits_sha256=_mem_sha(vw.bits), views_sha256=views_sha256, dim=dim,
                atom_map_sha256=None if atom_map is None else _mem_sha(np.asarray(atom_map)),
                smoke_only_representation=atom_map is not None, source=flat.identity(full=True),
                chunk_nnz=int(chunk_nnz), coalesce_gap_rows=COALESCE_GAP_ROWS, max_span_rows=MAX_SPAN_ROWS,
                chunks=chunks)


def _chunk_ok(d, plan_sha, ch, offs):
    """A chunk receipt is reusable only if it binds this plan and its ranges still hash to the recorded values."""
    rp = d / 'build' / f'chunk_{ch["k"]:05d}.json'
    if not rp.exists():
        return False
    try:
        r = json.loads(rp.read_text())
    except ValueError:
        return False
    if r.get('plan_sha256') != plan_sha or r.get('tokens') != ch['tokens'] or r.get('nnz') != ch['nnz']:
        return False
    for f, dt in SUBSET_FILES.items():
        start, end = ch['tokens'] if f in TOKEN_FILES else ch['nnz']
        if _range_sha(d / f, offs[f], np.dtype(dt).itemsize, start, end - start) != r['sha256'].get(f):
            return False
    return True


def _sizes(plan):
    return {'indptr.npy': plan['n_tokens'] + 1, 'indices.npy': plan['nnz'], 'values.npy': plan['nnz'],
            'token_l2.npy': plan['n_tokens'], 'tok_row.npy': plan['n_tokens'], 'tok_cell.npy': plan['n_tokens']}


@dataclass
class SubsetBuild:
    """A planned subset build: plan and hash, the verified complete archive (if any), valid files and the chunks
    verified on disk (reused) or still to write (todo)."""
    store: object
    name: str
    path: Path
    flat: FlatArchive
    views: object                   # DataFrame sorted by global_index
    vw: _Views
    atom_map: np.ndarray | None
    plan: dict
    plan_sha: str
    complete: object = None         # SubsetArchive when a verified complete archive exists
    offs: dict = field(default_factory=dict)        # valid existing file -> data offset
    missing: list = field(default_factory=list)     # files to create
    reused: list = field(default_factory=list)      # chunk ids verified on disk
    todo: list = field(default_factory=list)        # chunk ids to write

    def _nnz(self, ks):
        ks = set(ks)
        return int(sum(ch['nnz'][1] - ch['nnz'][0] for ch in self.plan['chunks'] if ch['k'] in ks))

    @property
    def todo_nnz(self):
        return 0 if self.complete is not None else self._nnz(self.todo)

    @property
    def need_bytes(self):
        s = _sizes(self.plan)
        return 0 if self.complete is not None else int(sum(s[f] * np.dtype(SUBSET_FILES[f]).itemsize for f in self.missing))

    def status(self):
        n = len(self.plan['chunks'])
        done = self.complete is not None
        return dict(chunks=n, chunks_reused=n if done else len(self.reused), chunks_todo=0 if done else len(self.todo),
                    nnz_reused=self.plan['nnz'] if done else self._nnz(self.reused), nnz_todo=self.todo_nnz,
                    complete_verified=done)


def prepare_subset(store, name, views_df, flat, atom_map=None, chunk_nnz=CHUNK_NNZ, replace_stale=False, rebuild=False):
    """Plan the subset archive gen.fast/<name>/ and find what is already on disk: a verified complete archive (plan hash,
    every chunk range re-hashed, views.parquet sha256), or the chunks whose receipts bind this plan and still hash. The
    plan binds the build code, the input views, the archive and mask identities and the atom map. rebuild removes any
    existing build first (cli --rebuild); a build with a different plan is refused unless replace_stale. An atom map is a
    smoke-only representation (spec §3: all 32,768 coordinates) and must give the generation's atom_dim."""
    gen = store.gen
    dim = D if atom_map is None else check_atom_map(atom_map)
    require(atom_map is None or (gen.smoke and dim < D), f'subset {name}: an atom map is a smoke-only representation '
                                                         f'(generation {gen.name}, smoke={gen.smoke})')
    require(dim == int(gen.atom_dim), f'subset {name}: representation dimension {dim} differs from the generation atom_dim '
                                      f'{gen.atom_dim}')
    d = Path(gen.fast) / name
    if rebuild and d.exists():
        log('subsets', f'{name}: rebuild requested: removing the existing build at {d}')
        shutil.rmtree(d)
    (d / 'build').mkdir(parents=True, exist_ok=True)
    views = views_df.sort_values('global_index', kind='stable').reset_index(drop=True)
    vw = _views(views, views['omega'].to_numpy(np.float64) if 'omega' in views.columns else np.zeros(len(views)))
    require(np.all(vw.n >= 1), f'subset {name}: views without usable cells (not supported views)')
    row_nnz = flat.row_nnz(vw.rows, vw.bits, atom_map)
    plan = _plan(name, vw, row_nnz, flat, atom_map, dim, chunk_nnz, views_digest(views))
    plan_sha = digest(plan)
    pp = d / 'build' / 'plan.json'
    if pp.exists():
        old, new = json.loads(pp.read_text()), json.loads(json.dumps(clean(plan)))
        if old != new:
            changed = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
            require(replace_stale, f'subset {name}: an existing build at {d} has a different plan ({", ".join(changed)} '
                                   'changed); rebuild with --rebuild to replace it')
            log('subsets', f'{name}: replacing a stale build at {d} ({", ".join(changed)} changed)')
            shutil.rmtree(d); (d / 'build').mkdir(parents=True)
    b = SubsetBuild(store, name, d, flat, views, vw, atom_map, plan, plan_sha)
    mp = d / 'manifest.json'
    if mp.exists():
        try:
            sub = SubsetArchive(d)
            offs = {f: _npy_header(d / f)[0] for f in SUBSET_FILES}
            if sub.manifest.get('plan_sha256') == plan_sha and all(_chunk_ok(d, plan_sha, ch, offs) for ch in plan['chunks']):
                _ = sub.views                    # views.parquet against the manifest; refused -> rewritten below
                b.complete = sub
                return b
        except (StageRefused, OSError, ValueError, KeyError):
            pass
        mp.unlink()
    atomic_json(pp, plan)
    sizes = _sizes(plan)
    for f, dt in SUBSET_FILES.items():
        p = d / f
        if p.exists():
            try:                                       # a file cut short by a crash during creation is recreated
                off, shape, pdt, fo = _npy_header(p)
                ok = (shape == (sizes[f],) and pdt == np.dtype(dt) and not fo
                      and p.stat().st_size == off + sizes[f] * np.dtype(dt).itemsize)
            except (ValueError, OSError, EOFError):
                ok = False
            if ok:
                b.offs[f] = off
                continue
            p.unlink()
        b.missing.append(f)
    for ch in plan['chunks']:
        (b.reused if not b.missing and _chunk_ok(d, plan_sha, ch, b.offs) else b.todo).append(ch['k'])
    return b


def execute_subset(b, progress=None, stop_after=None):
    """Write the chunks of a prepared build (progress counts the nonzeros written; verified chunks are not re-read), then
    re-verify every chunk, write views.parquet and the manifest. stop_after=k stops after k newly written chunks (tests).
    Returns the SubsetArchive (None when stopped)."""
    if b.complete is not None:
        log('subsets', f'{b.name}: complete archive verified ({b.complete.n_views} views)')
        return b.complete
    d, plan, name = b.path, b.plan, b.name
    offs, sizes = dict(b.offs), _sizes(plan)
    if b.need_bytes:
        b.store.require_space('fast', b.need_bytes)
    for f in b.missing:
        offs[f] = _npy_create(d / f, SUBSET_FILES[f], sizes[f])
    _npy_write(d / 'indptr.npy', offs['indptr.npy'], plan['n_tokens'], np.array([plan['nnz']], np.int64))
    todo, built, t0 = set(b.todo), 0, time.time()
    for ch in plan['chunks']:
        if ch['k'] not in todo:
            continue
        if stop_after is not None and built >= stop_after:
            return None
        tc = time.time()
        s, e = ch['views']
        raw = b.flat.read_raw(b.vw.rows[s:e], b.vw.bits[s:e], b.atom_map)
        n0, n1 = ch['nnz']; tk0, tk1 = ch['tokens']
        require(raw.n_tokens == tk1 - tk0 and len(raw.idx) == n1 - n0, f'subset {name}: chunk {ch["k"]} counts differ '
                                                                       'from its plan')
        arrays = {'indptr.npy': raw.indptr[:-1] + n0, 'indices.npy': raw.idx, 'values.npy': raw.vbits,
                  'token_l2.npy': raw.l2, 'tok_row.npy': raw.tok_row, 'tok_cell.npy': raw.tok_cell}
        hashes = {}
        for f, dt in SUBSET_FILES.items():
            a = np.ascontiguousarray(arrays[f], dtype=dt)
            _npy_write(d / f, offs[f], tk0 if f in TOKEN_FILES else n0, a)
            hashes[f] = _mem_sha(a)
        atomic_json(d / 'build' / f'chunk_{ch["k"]:05d}.json',
                    dict(k=ch['k'], plan_sha256=b.plan_sha, parts=ch['parts'], views=ch['views'], tokens=ch['tokens'],
                         nnz=ch['nnz'], rows_sha256=ch['rows_sha256'], sha256=hashes, seconds=time.time() - tc))
        built += 1
        if progress is not None:
            progress.update(add=n1 - n0, **{f'{name}_chunks_built': built})
    for ch in plan['chunks']:
        require(_chunk_ok(d, b.plan_sha, ch, offs), f'subset {name}: chunk {ch["k"]} failed re-verification')
    require(_range_sha(d / 'indptr.npy', offs['indptr.npy'], 8, plan['n_tokens'], 1)
            == _mem_sha(np.array([plan['nnz']], np.int64)), f'subset {name}: final indptr entry')
    tmp = d / 'views.parquet.tmp'
    b.views.to_parquet(tmp, index=False)
    os.replace(tmp, d / 'views.parquet')
    chunk_hashes = [dict(k=ch['k'], parts=ch['parts'], tokens=ch['tokens'], nnz=ch['nnz'],
                         sha256=json.loads((d / 'build' / f'chunk_{ch["k"]:05d}.json').read_text())['sha256'])
                    for ch in plan['chunks']]
    nbytes = sum((d / f).stat().st_size for f in ['views.parquet', *SUBSET_FILES])
    atomic_json(d / 'manifest.json', dict(
        complete=True, layout=SUBSET_LAYOUT, name=name, plan_sha256=b.plan_sha,
        **{k: plan[k] for k in ('code_sha256', 'n_views', 'n_captures', 'n_tokens', 'nnz', 'rows_sha256', 'bits_sha256',
                                'views_sha256', 'dim', 'atom_map_sha256', 'smoke_only_representation', 'source')},
        views_parquet_sha256=sha(d / 'views.parquet'), bytes=nbytes, chunks=chunk_hashes,
        content_sha256=digest(chunk_hashes)))
    log('subsets', f'{name}: {plan["n_views"]} views, {plan["n_tokens"]} tokens, {plan["nnz"]} nnz; chunks written {built}, '
                   f'reused {len(b.reused)}, {time.time() - t0:.1f} s')
    return SubsetArchive(d)


def build_subset(store, name, views_df, flat, atom_map=None, chunk_nnz=CHUNK_NNZ, progress=None, replace_stale=False,
                 stop_after=None, rebuild=False):
    """Compact subset archive of the usable tokens of views_df (spec §3 tokens; contract 'subsets'): prepare_subset then
    execute_subset. Resumable per chunk of whole parts; every chunk receipt binds the plan hash (which binds the build
    code) and the sha256 of each written range and is re-verified on resume and again before the manifest is written."""
    return execute_subset(prepare_subset(store, name, views_df, flat, atom_map, chunk_nnz, replace_stale, rebuild),
                          progress, stop_after)


def open_subset(store, name, verify=False):
    """The completed subset archive gen.fast/<name>/ of this generation."""
    return SubsetArchive(Path(store.gen.fast) / name, verify=verify)

# ------------------------------------------------------------------------------------------------------------ torch side
@dataclass
class TorchBatch:
    """Tensors of a ViewBatch on one device (int64 indices, float32 values, float64 weights)."""
    idx: object             # (nnz,) int64
    val: object             # (nnz,) float32
    tok_view: object        # (T,) int64
    tok_cell: object        # (T,) int64
    indptr: object          # (T+1,) int64
    omega: object           # (V,) float64
    n_cells: object         # (V,) float64
    bits: object            # (V,) int64 (uint64 bits reinterpreted)
    coords: object          # (V,2) float64 or None
    tok_of_nnz: object      # (nnz,) int64 token of each nonzero
    n_views: int
    n_tokens: int
    dim: int
    rows: np.ndarray        # host (V,) int64 global_index
    capture: np.ndarray     # host (V,) int64


def to_torch(batch, device='cpu'):
    """TorchBatch of a schema.ViewBatch on device (CPU and GPU paths are the same code)."""
    import torch
    dev = torch.device(device)
    t = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a), device=dev).to(dt)
    indptr = t(batch.indptr, torch.int64)
    lens = indptr[1:] - indptr[:-1]
    return TorchBatch(idx=t(batch.idx, torch.int64), val=t(batch.val, torch.float32),
                      tok_view=t(batch.tok_view, torch.int64), tok_cell=t(batch.tok_cell, torch.int64), indptr=indptr,
                      omega=t(batch.omega, torch.float64), n_cells=t(batch.n_cells, torch.float64),
                      bits=t(np.asarray(batch.bits, np.uint64).view(np.int64), torch.int64),
                      coords=None if batch.coords is None else t(batch.coords, torch.float64),
                      tok_of_nnz=torch.repeat_interleave(torch.arange(len(lens), device=dev), lens),
                      n_views=int(batch.n_views), n_tokens=int(batch.n_tokens), dim=int(batch.dim),
                      rows=np.asarray(batch.rows), capture=np.asarray(batch.capture))


def _scatter_sum(out, key, val, deterministic):
    """out[key] += val. index_add_ sums with atomics on CUDA (order-dependent rounding); deterministic=True first sums the
    duplicates of each key in sorted order (sparse coalesce), then adds each unique key once (one addition per element,
    identical across runs). Both paths accumulate into the existing values of out."""
    import torch
    if not deterministic:
        return out.index_add_(0, key, val)
    with torch.sparse.check_sparse_tensor_invariants(enable=True):
        s = torch.sparse_coo_tensor(key[None], val, (out.numel(),)).coalesce()
    return out.index_add_(0, s.indices()[0], s.values())


def _out_dim(tb, dim):
    """Output width: the batch's atom range by default; a wider override pads with zero columns, a narrower one is refused
    (flat keys v*dim+idx would fold one row's atoms into the next)."""
    dim = tb.dim if dim is None else int(dim)
    require(dim >= tb.dim, f'dim {dim} is below the batch atom range {tb.dim}')
    return dim


def pooled_dense(tb, dim=None, deterministic=False):
    """p_i = (1/|E_i|) sum_{c in E_i} x_ic, dense (V, dim) float32 (no centring; solver_engine_review 2.3 pooled vector).
    Atom indices may repeat across cells of a view (summed), never within a token."""
    import torch
    dim = _out_dim(tb, dim)
    v = tb.tok_view[tb.tok_of_nnz]
    inv = torch.where(tb.n_cells > 0, 1.0 / tb.n_cells.clamp(min=1), torch.zeros_like(tb.n_cells)).to(torch.float32)
    out = torch.zeros(tb.n_views * dim, dtype=torch.float32, device=tb.val.device)
    _scatter_sum(out, v * dim + tb.idx, tb.val * inv[v], deterministic)
    return out.view(tb.n_views, dim)


def cell_sums(tb, dim=None, deterministic=False):
    """sum_i w_ic x_ic per cell c, (64, dim) float64, w_ic = omega_i / |E_i| (spec §3 A[.]; numerator of mu_c, §4.1)."""
    import torch
    dim = _out_dim(tb, dim)
    t = tb.tok_of_nnz
    v = tb.tok_view[t]
    w = torch.where(tb.n_cells > 0, tb.omega / tb.n_cells.clamp(min=1), torch.zeros_like(tb.omega))
    out = torch.zeros(CELLS * dim, dtype=torch.float64, device=tb.val.device)
    _scatter_sum(out, tb.tok_cell[t] * dim + tb.idx, tb.val.to(torch.float64) * w[v], deterministic)
    return out.view(CELLS, dim)


def cell_mass(tb):
    """pi_c contribution sum_{i: c in E_i} w_ic, (64,) float64 (spec §4.1; sums to sum omega over the batch)."""
    import torch
    w = torch.where(tb.n_cells > 0, tb.omega / tb.n_cells.clamp(min=1), torch.zeros_like(tb.omega))
    out = torch.zeros(CELLS, dtype=torch.float64, device=tb.omega.device)
    out.index_add_(0, tb.tok_cell, w[tb.tok_view])
    return out

# ------------------------------------------------------------------------------------------------------------ identity check
def spot_check_parts(flat, n_hash=16):
    """First and last part of every source cohort plus the n_hash other parts with the smallest H('spot-check', stem)."""
    fixed = sorted({j for _, a, b in flat.cohorts() for j in (a, b - 1)})
    rest = np.array([j for j in range(len(flat.stems)) if j not in set(fixed)], np.int64)
    if not len(rest):
        return fixed
    h = hkeys('spot-check', [flat.stems[j] for j in rest])
    return sorted(set(fixed) | {int(j) for j in rest[np.lexsort((rest, h))[:n_hash]]})


def _npz_array(path, name):
    """One array of an .npz without loading the others: a read-only memmap at the member's data offset when the member is
    stored uncompressed (np.savez, as the dictionary's codes shards are), else the decompressed member."""
    import zipfile
    with zipfile.ZipFile(path) as z:
        info = z.getinfo(name)
        if info.compress_type != zipfile.ZIP_STORED:
            with z.open(name) as f:
                return np.lib.format.read_array(f, allow_pickle=False)
    with open(path, 'rb') as f:
        f.seek(info.header_offset)
        head = f.read(30)
        require(head[:4] == b'PK\x03\x04', f'{path}: no local zip header for {name}')
        nlen, xlen = struct.unpack('<HH', head[26:30])
        f.seek(info.header_offset + 30 + nlen + xlen)
        major, _ = np.lib.format.read_magic(f)
        shape, fortran, dtype = getattr(np.lib.format, f'read_array_header_{major}_0')(f)
        off = f.tell()
    if not int(np.prod(shape)):
        return np.zeros(shape, dtype)
    return np.memmap(path, dtype=dtype, mode='r', offset=off, shape=shape, order='F' if fortran else 'C')


def spot_check_rows(stem, n):
    """Local rows compared by content: the part's first and last row (shard boundaries) and H('spot-check-row', stem) mod
    n (a deterministic interior row)."""
    return sorted({0, n - 1, int(hkeys('spot-check-row', [stem])[0]) % n})


def _content_rows(flat, j, codes, rows):
    """Stored tokens (all 64 cells) of local rows of part j against the dictionary's codes shard, through the builder's
    transforms (direct_atom_flat_codes.run): nonzeros per token, indices.astype(uint16), data.astype(float16) bits, and
    the stored token L2 against float32(sqrt(sequential float64 sum of float32 squares)) within L2_RTOL.
    Returns (ok, detail, max relative L2 difference)."""
    cp, ci, cd, shape = (_npz_array(codes, f'{k}.npy') for k in ('indptr', 'indices', 'data', 'shape'))
    n = int(flat.row_end[j] - flat.row_start[j])
    if len(cp) != CELLS * n + 1 or [int(x) for x in np.asarray(shape)] != [CELLS * n, D]:
        return False, 'codes shard shape differs from the archive part', None
    worst = 0.0
    for r in rows:
        c = np.asarray(cp[CELLS * r:CELLS * (r + 1) + 1], np.int64)
        g = int(flat.token_start[j]) + CELLS * r
        a = np.asarray(flat.indptr[g:g + CELLS + 1], np.int64)
        if not np.array_equal(np.diff(c), np.diff(a)):
            return False, f'local row {r}: nonzeros per token differ', None
        dv = np.asarray(cd[int(c[0]):int(c[-1])])
        if not (np.array_equal(np.asarray(flat.indices[int(a[0]):int(a[-1])]),
                               np.asarray(ci[int(c[0]):int(c[-1])]).astype(np.uint16))
                and np.array_equal(np.asarray(flat.values[int(a[0]):int(a[-1])]), dv.astype(np.float16).view(np.uint16))):
            return False, f'local row {r}: atom indices or value bits differ', None
        sq, cut = dv.astype(np.float32) ** 2, c - c[0]
        l2 = np.array([np.sqrt(np.cumsum(sq[s:e].astype(np.float64))[-1]) if e > s else 0.0
                       for s, e in zip(cut[:-1], cut[1:])], np.float32)
        st = np.asarray(flat.token_l2[g:g + CELLS], np.float64)
        rel = float(np.max(np.abs(st - l2) / np.maximum(l2.astype(np.float64), 1e-30)))
        worst = max(worst, rel)
        if rel > L2_RTOL:
            return False, f'local row {r}: stored token L2 differs from the codes (relative {rel:.2e})', worst
    return True, 'match', worst


def spot_check_identity(flat, parts=None, codes_dir=None, prior=None, rehash_archive=True, rehash_source=True):
    """Row identity of the flat archive on the given parts (default spot_check_parts; build handoff: "Verify original
    identities against source .global_index.npy at shard boundaries and a deterministic handful of rows, reusing prior
    receipts"). Per part, the chain dictionary codes shard -> archive bytes is closed:
      1. {stem}.global_index.npy == arange(row_start, row_end) (int64); its sha256 against the prior inventory
         (landscape_signal_index_20260923/inventory.json; match / absent / mismatch reported, the file's absence too);
      2. the archive part receipt parts/{stem}.json exists, its ranges equal the layout's, and (rehash_archive) its
         output_sha256 = sha256(ptr | ix | val | norm) is recomputed from the archive bytes;
      3. (rehash_source) sha256 of the codes shard {stem}.codes.npz equals the receipt's source_sha256 (its size and
         mtime against layout.json are reported);
      4. the stored tokens of spot_check_rows (first, last, one hashed row) equal the codes shard's (_content_rows).
    Any global_index, receipt, source or content failure refuses (StageRefused); a dict for the inventory receipt."""
    t_start = time.time()
    default = parts is None
    parts = spot_check_parts(flat) if default else sorted({int(j) for j in parts})
    codes_dir = Path(codes_dir) if codes_dir is not None else Path(C.INPUTS['dictionary']) / 'codes'
    prior = Path(prior) if prior is not None else PRIOR_INVENTORY
    recorded = {}
    if prior.exists():
        for e in json.loads(prior.read_text()):
            for k, v in e.get('inputs', {}).items():
                if k.endswith('.global_index.npy'):
                    recorded[e['stem']] = v.get('sha256')
    per, fails, hashed, src_hashed, worst = [], [], 0, 0, 0.0
    for j in parts:
        stem, lp = flat.stems[j], flat.parts[j]
        rs, re_ = int(flat.row_start[j]), int(flat.row_end[j])
        gpath, cpath = codes_dir / f'{stem}.global_index.npy', codes_dir / f'{stem}.codes.npz'
        rec = dict(part=j, stem=stem, cohort=source_of(stem), row_start=rs, row_end=re_, global_index='absent',
                   prior='absent', archive_receipt='absent', source='absent', content='absent')
        if gpath.exists():
            gi = np.load(gpath, allow_pickle=False)
            ok = gi.dtype == np.int64 and gi.shape == (re_ - rs,) and np.array_equal(gi, np.arange(rs, re_, dtype=np.int64))
            h, pr = sha(gpath), recorded.get(stem)
            rec.update(global_index='arange' if ok else 'mismatch', global_index_sha256=h,
                       prior='absent' if pr is None else ('match' if pr == h else 'mismatch'))
            if not ok:
                fails.append(f'{stem}: global_index != arange({rs}, {re_})')
        else:
            fails.append(f'{stem}: {gpath} absent')
        ar = flat.part_receipt(j)
        if ar is None:
            fails.append(f'{stem}: no archive part receipt parts/{stem}.json')
        else:
            tl, th, lo, hi = (int(x[j]) for x in (flat.token_start, flat.token_end, flat.nnz_start, flat.nnz_end))
            same = (ar.get('token_start'), ar.get('token_end'), ar.get('nnz_start'), ar.get('nnz_end')) == (tl, th, lo, hi)
            if not same:
                rec['archive_receipt'] = 'mismatch'
            elif rehash_archive:
                hh = _sha_arrays(flat.indptr[tl:th], flat.indices[lo:hi], flat.values[lo:hi], flat.token_l2[tl:th])
                hashed += 12 * (th - tl) + 4 * (hi - lo)
                rec['archive_receipt'] = 'match' if hh == ar.get('output_sha256') else 'mismatch'
            else:
                rec['archive_receipt'] = 'skipped'
            if rec['archive_receipt'] == 'mismatch':
                fails.append(f'{stem}: archive bytes or ranges differ from parts/{stem}.json')
        if cpath.exists():
            st = cpath.stat()
            rec['source_layout'] = dict(bytes=st.st_size == lp.get('source_bytes'),
                                        mtime=st.st_mtime_ns == lp.get('source_mtime_ns'))
            if ar is not None and rehash_source:
                hs = sha(cpath)
                src_hashed += st.st_size
                rec['source'] = 'match' if hs == ar.get('source_sha256') else 'mismatch'
                if rec['source'] == 'mismatch':
                    fails.append(f'{stem}: codes shard differs from the archive receipt source_sha256')
            elif ar is not None:
                rec['source'] = 'skipped'
            rows = spot_check_rows(stem, re_ - rs)
            try:
                ok, detail, rel = _content_rows(flat, j, cpath, rows)
            except (OSError, ValueError, KeyError, StageRefused) as e:
                ok, detail, rel = False, f'codes shard unreadable: {e!r}'[:200], None
            rec.update(content='match' if ok else 'mismatch', content_rows=rows, content_detail=detail, l2_max_rel=rel)
            worst = max(worst, rel or 0.0)
            if not ok:
                fails.append(f'{stem}: stored tokens differ from the codes shard ({detail})')
        else:
            fails.append(f'{stem}: codes shard {cpath} absent')
        per.append(rec)
    require(not fails, 'identity spot-check failed: ' + '; '.join(fails[:8]))
    tally = lambda key: {s: sum(1 for p in per if p[key] == s) for s in ('match', 'absent', 'mismatch', 'skipped')}
    return dict(passed=True, parts=parts, n_parts=len(parts),
                rows_checked=int(sum(p['row_end'] - p['row_start'] for p in per)),
                checks=dict(global_index='arange on every checked part', archive_receipt='present with layout ranges'
                            + (', output_sha256 re-hashed' if rehash_archive else ' (bytes not re-hashed)'),
                            source=('codes shard sha256 == receipt source_sha256' if rehash_source else 'not re-hashed'),
                            content='stored tokens of the first, last and one hashed row == codes shard'),
                global_index='arange verified on every checked part', codes_dir=str(codes_dir),
                prior_inventory='present' if prior.exists() else 'absent',
                prior_receipt=dict(path=str(prior), sha256=sha(prior) if prior.exists() else None), prior=tally('prior'),
                archive_receipts=dict(tally('archive_receipt'), bytes_hashed=hashed),
                source_receipts=dict(tally('source'), bytes_hashed=src_hashed),
                content=dict(tally('content'), rows=int(sum(len(p.get('content_rows', [])) for p in per)),
                             l2_max_rel=worst),
                selection='first and last part of each source cohort + 16 smallest H(spot-check, stem)' if default
                else 'given', per_part=per, seconds=round(time.time() - t_start, 3))

# ------------------------------------------------------------------------------------------------------------ stage
def _load_views(store, stream):
    from . import identity
    return identity.load_views(store, stream)


def smoke_atom_map(store, flat, fit_views):
    """Smoke-only compaction (contract, generation table: "4,096, through an atom map of the most active atoms of its fit
    stream"; config Generation.atom_dim: "the atoms with the largest summed activation of its fit stream"). Literal
    reading: the gen.atom_dim atoms with the largest unweighted sum of unit-token values over the usable tokens of the
    smoke fit stream (ties by atom id), mapped to 0..atom_dim-1 in atom-id order; dropped atoms vanish, kept values keep
    their full-norm normalisation. Two alternative rankings are saved beside it (atom_map_totals.npy, float64 rows
    ATOM_TOTALS): the number of usable tokens in which the atom is active, and the capture-weighted sum (w_ic =
    omega_i/|E_i|). Production uses no atom map (spec §3: all 32,768 coordinates)."""
    gen = store.gen
    require(gen.smoke and gen.atom_dim < D, 'an atom map is a smoke-only representation')
    omega = fit_views['omega'].to_numpy(np.float64) if 'omega' in fit_views.columns else np.zeros(len(fit_views))
    vw = _views(fit_views, omega)
    act, freq, capw = np.zeros(D), np.zeros(D), np.zeros(D)
    part = flat.part_of(vw.rows)
    cut = np.flatnonzero(part[1:] != part[:-1]) + 1
    for s, e in zip(np.r_[0, cut], np.r_[cut, len(part)]):
        for v0 in range(int(s), int(e), C.NUMERICS['view_batch']):
            v1 = min(int(e), v0 + C.NUMERICS['view_batch'])
            blk = flat.read_rows(vw.rows[v0:v1], vw.bits[v0:v1])
            x = blk.val.astype(np.float64)
            view = np.searchsorted(vw.rows[v0:v1], blk.tok_row) + v0
            w = (vw.omega / np.maximum(vw.n, 1))[view][np.repeat(np.arange(blk.n_tokens), np.diff(blk.indptr))]
            act += np.bincount(blk.idx, weights=x, minlength=D)
            freq += np.bincount(blk.idx, minlength=D)
            capw += np.bincount(blk.idx, weights=x * w, minlength=D)
    top = lambda tot: np.sort(np.lexsort((np.arange(D), -tot))[:gen.atom_dim])
    kept = top(act)
    amap = np.full(D, -1, np.int32)
    amap[kept] = np.arange(gen.atom_dim, dtype=np.int32)
    path, tpath = Path(gen.fast) / 'atom_map.npy', Path(gen.fast) / 'atom_map_totals.npy'
    atomic_npy(path, amap)
    atomic_npy(tpath, np.stack([act, freq, capw]))                     # .npy, not .npz: byte-identical on a rerun
    share = lambda tot, ks: float(tot[ks].sum() / max(tot.sum(), 1e-300))
    info = dict(path=str(path), sha256=sha(path), totals_path=str(tpath), totals_sha256=sha(tpath), totals_rows=ATOM_TOTALS,
                atom_dim=int(gen.atom_dim), fit_views=int(len(vw.rows)), retained_activation_share=share(act, kept),
                atoms_with_activation=int((act > 0).sum()),
                rule='largest unweighted summed unit-token activation over the usable tokens of the smoke fit stream; '
                     'ties by atom id; atom-id order',
                alternatives={k: dict(shared_atoms=int(np.intersect1d(kept, top(t)).size),
                                      retained_share_of_own_total=share(t, top(t)), retained_share_by_adopted=share(t, kept))
                              for k, t in (('active_tokens', freq), ('capture_weighted_activation', capw))},
                representation='smoke-only: dropped atoms vanish; kept values keep their full-norm normalisation')
    return amap, info


def load_atom_map(store):
    """The smoke generation's atom map (None in production), sha-checked against the subsets receipt when present."""
    gen = store.gen
    if not (gen.smoke and gen.atom_dim < D):
        return None
    path = Path(gen.fast) / 'atom_map.npy'
    require(path.exists(), f'smoke atom map {path} absent: run subsets first')
    r = store.read_receipt('subsets')
    if r is not None and r.get('extra', {}).get('atom_map'):
        require(sha(path) == r['extra']['atom_map']['sha256'], 'smoke atom map differs from the subsets receipt')
    amap = np.load(path)
    check_atom_map(amap)
    return amap


def check_inputs(store, flat):
    """The flat archive and mask opened here are the inputs the inventory froze in out/inputs.json (spec §6: "Freeze
    hashes and identities before any new fit"): complete.json, layout.json, primary_bits.npy and invalid_bits.npy by
    sha256. Returns the archive identity (full)."""
    p = store.out / 'inputs.json'
    require(p.exists(), f'{p} absent: the inventory freezes the input identities first')
    ins = json.loads(p.read_text())
    ident = flat.identity(full=True)
    now = dict(archive_complete=ident['complete_sha256'], archive_layout=ident['layout_sha256'],
               primary_bits=ident['primary_bits.npy']['sha256'], invalid_bits=ident['invalid_bits.npy']['sha256'])
    bad = sorted(k for k, h in now.items() if not isinstance(ins.get(k), dict) or ins[k].get('sha256') != h)
    require(not bad, f'subsets: {", ".join(bad)} of {flat.root} / {flat.mask_dir} differ from the identities the inventory '
                     f'froze in {p}')
    return ident


def _read_rates(a, b, what):
    """FlatArchive.stats difference with its rates (None where nothing of that kind was read)."""
    d = {k: b[k] - a[k] for k in a}
    sec = d['seconds']
    rate = lambda x: (x / sec) if (sec > 0 and x) else None
    return dict(d, what=what, gb_per_s=None if not rate(d['bytes']) else rate(d['bytes']) / 1e9, nnz_per_s=rate(d['nnz']),
                rows_per_s=rate(d['rows']))


def run_subsets(store, args):
    """Stage 'subsets': compact archives of the development sample ('dev') and the selection stream ('selection') under
    gen.fast. Requires a valid partitions receipt and the archive / mask identities frozen by the inventory; plans both
    streams first (progress total = nonzeros still to write; verified chunks are reported as reused, not counted), checks
    space for the exact sizes, then writes. --rebuild removes and rebuilds both archives."""
    started = time.time()
    gen = store.gen
    pr = store.verify('partitions')
    flat = open_flat(getattr(args, 'archive', None), getattr(args, 'mask_dir', None))
    ident = check_inputs(store, flat)
    rebuild = bool(getattr(args, 'rebuild', False))
    views = {s: _load_views(store, s) for s in SUBSET_STREAMS}
    for s, v in views.items():                       # test (and calibration) rows never enter a subset archive (R16)
        track = SUBSET_STREAMS[s]
        if 'capture_track' in v.columns:
            require(np.all(v['capture_track'].to_numpy(np.int64) == TRACK_CODE[track]),
                    f'subsets: the {s} stream holds views outside the {track} capture track')
        if s == 'dev' and 'dev_sample' in v.columns:
            require(bool(v['dev_sample'].to_numpy(bool).all()), 'subsets: the dev stream holds views outside the sample')
    proj = {s: projected_bytes(v, flat) for s, v in views.items()}
    have = sum(f.stat().st_blocks * 512 for s in views for f in (Path(gen.fast) / s).glob('*') if f.is_file())
    store.require_space('fast', max(0, sum(proj.values()) - have))      # existing files are reused or freed (rebuild)
    amap = info = None
    with store.progress('subsets', total=None, unit='nnz', checkpoint=str(gen.fast), dependency='partitions') as pg:
        s0 = dict(flat.stats)
        if gen.smoke and gen.atom_dim < D:
            pg.update(force=True, phase='smoke atom map')
            amap, info = smoke_atom_map(store, flat, _load_views(store, 'fit'))
        s1 = dict(flat.stats)
        pg.update(force=True, phase='planning')
        builds = {s: prepare_subset(store, s, views[s], flat, atom_map=amap, replace_stale=rebuild, rebuild=rebuild)
                  for s in SUBSET_STREAMS}
        s2 = dict(flat.stats)
        need = sum(b.need_bytes for b in builds.values())
        if need:
            store.require_space('fast', need)
        pg.total = int(sum(b.todo_nnz for b in builds.values()))
        status = {s: b.status() for s, b in builds.items()}
        pg.update(force=True, phase='writing', **{f'{s}_{k}': v for s, st in status.items() for k, v in st.items()})
        subs = {s: execute_subset(b, progress=pg) for s, b in builds.items()}
        s3 = dict(flat.stats)
        pg.update(force=True, phase='written')
    read = dict(atom_map=_read_rates(s0, s1, 'smoke atom-map pass over the fit stream (smoke only)'),
                planning=_read_rates(s1, s2, 'indptr / token_l2 (and indices under an atom map) for the build plans'),
                chunks=_read_rates(s2, s3, 'chunk reads of the tokens written'), wall_seconds=time.time() - started)
    if not s3['spans'] - s2['spans']:
        read['chunks']['note'] = 'no chunk read: every chunk was verified on disk and reused'
    products = [f for sub in subs.values() for f in sub.files()]
    if info:
        products += [Path(info['path']), Path(info['totals_path'])]
    counts = {s: dict(sub.counts(), **status[s]) for s, sub in subs.items()}
    counts['projected_bytes'] = proj
    counts['read'] = read
    store.write_receipt('subsets', products, counts=counts, split_sha256=pr.get('split_sha256'), started=started,
                        extra=dict(atom_map=info, source=ident, code_sha256=builds['dev'].plan['code_sha256'],
                                   chunk_nnz=CHUNK_NNZ, coalesce_gap_rows=COALESCE_GAP_ROWS, max_span_rows=MAX_SPAN_ROWS,
                                   mean_nnz_per_token_projection='per archive part (layout.json)', rebuild=rebuild,
                                   representation=('smoke-only atom map: dropped atoms vanish; kept values keep their '
                                                   'full-norm normalisation') if info else 'all 32,768 atoms'))
    ch = read['chunks']
    log('subsets', ' '.join(f'{s}: {c["views"]} views {c["tokens"]} tokens {c["nnz"]} nnz {c["bytes"] / 2**30:.2f} GiB '
                            f'(chunks written {c["chunks_todo"]}, reused {c["chunks_reused"]});'
                            for s, c in counts.items() if s in subs)
        + (f' chunk reads {ch["gb_per_s"]:.2f} GB/s' if ch['gb_per_s'] else ' no chunk read'))
    return counts
