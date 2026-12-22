"""archive.py: synthetic known answers (identity across parts and listing order, fp16 bits decoded by view, normalisation,
usable-cell filtering, token cells against usable bits, atom map, subset build + resume + rebuild + build-code binding,
views.parquet bound to its manifest, space reservation, pooled vectors and scatter sums, the identity spot-check chain
global_index -> archive receipt -> codes shard -> stored tokens, the subsets stage with inputs.json, progress and read
rates) and real-data checks on three archive parts (0, 174, 2027): read_rows == sparse_atom_full_gram.read_part decoding,
unit norms, identity spot-check."""
import dataclasses
import errno
import json
import os
import sys
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from explanatory_axes.multilevel import archive as A
from explanatory_axes.multilevel import config as C
from explanatory_axes.multilevel import schema
from explanatory_axes.multilevel import synth_data as S
from explanatory_axes.multilevel.store import Store, StageRefused, atomic_json

REAL_PARTS = (0, 174, 2027)


@pytest.fixture(scope='module')
def world(tmp_path_factory):
    return S.build(tmp_path_factory.mktemp('world'))


@pytest.fixture(scope='module')
def flat(world):
    return A.open_flat(world.archive, world.mask_dir)


def fresh(tmp_path, **kw):
    syn = S.build(tmp_path / 'w', **kw)
    return syn, A.open_flat(syn.archive, syn.mask_dir)


def block_eq(a, b):
    return all(np.array_equal(getattr(a, k), getattr(b, k)) for k in ('tok_row', 'tok_cell', 'indptr', 'idx', 'val'))


def cat_batches(batches):
    """Concatenated content of ViewBatches (batch boundaries removed; every batch checked)."""
    bs = list(batches)
    assert all(b.check() for b in bs)
    out = {k: np.concatenate([getattr(b, k) for b in bs]) for k in
           ('rows', 'capture', 'omega', 'n_cells', 'bits', 'tok_cell', 'idx', 'val')}
    out['coords'] = None if any(b.coords is None for b in bs) else np.concatenate([b.coords for b in bs])
    out['lens'] = np.concatenate([np.diff(b.indptr) for b in bs])
    out['tok_row'] = np.concatenate([b.rows[b.tok_view] for b in bs])
    out['dim'] = {b.dim for b in bs}
    return out


def cat_eq(x, y):
    same = lambda a, b: (a is None and b is None) if (a is None or b is None) else np.array_equal(a, b)
    return x.keys() == y.keys() and all(same(x[k], y[k]) if k != 'dim' else x[k] == y[k] for k in x)


def smoke_store(tmp_path, atom_dim=C.D_ATOMS):
    gen = C.Generation(name=C.GEN_SMOKE, smoke=True, out=tmp_path / 'out', fast=tmp_path / 'out' / 'fast',
                       cold=tmp_path / 'out' / 'cold', root_cap_bytes=1 << 30, atom_dim=atom_dim, dev_sample_captures=4)
    return Store(gen)


def chain_store(tmp_path, syn, monkeypatch, atom_dim=64):
    """A smoke store with the inventory's inputs.json (identity.input_identities on the synthetic inputs), an inventory
    receipt, views.parquet and a partitions receipt: the upstream chain run_subsets verifies."""
    from explanatory_axes.multilevel import identity
    for k, v in dict(archive=syn.archive, mask_dir=syn.mask_dir, manifest=syn.manifest, census=syn.census).items():
        monkeypatch.setitem(C.INPUTS, k, v)
    store = smoke_store(tmp_path, atom_dim=atom_dim)
    atomic_json(store.out / 'inputs.json', identity.input_identities(store.gen))
    store.write_receipt('inventory', [store.out / 'inputs.json'])
    views = S.views_frame(syn)
    vp = store.out / 'views.parquet'
    views.to_parquet(vp, index=False)
    store.write_receipt('partitions', [vp], split_sha256='synthetic-split')
    return store, views


def read_spy(monkeypatch, flip=False):
    """Count FlatArchive.read_raw calls (optionally flipping the low fp16 bit: a reader whose bytes changed)."""
    calls, real = [], A.FlatArchive.read_raw

    def spy(self, *a, **k):
        calls.append(1)
        r = real(self, *a, **k)
        if flip:
            r.vbits = r.vbits ^ np.uint16(1)
        return r
    monkeypatch.setattr(A.FlatArchive, 'read_raw', spy)
    return calls, lambda: monkeypatch.setattr(A.FlatArchive, 'read_raw', real)

# ------------------------------------------------------------------------------------------------------------ synthetic
def test_open_padding_and_parts(world, flat):
    assert flat.indices.shape == (flat.nnz,) and flat.values.shape == (flat.nnz,)
    assert (world.archive / 'indices_uint16.mmap').stat().st_size > 2 * flat.nnz
    tail = np.fromfile(world.archive / 'values_uint16.mmap', np.uint16)[flat.nnz:]
    assert len(tail) and np.all(tail == S.PAD)
    assert flat.stems == world.stems and np.array_equal(flat.row_start, world.row_start)
    assert [c[0] for c in flat.cohorts()] == ['corrected-google', 'corrected-flickrcore', 'corrected-mapillary_sequence',
                                              'expansion-mapillary_expansion']
    assert np.array_equal(flat.part_of(np.arange(world.n_rows)), np.repeat(np.arange(5), [2, 3, 1, 4, 3]))


def test_identity_across_part_boundaries(world, flat):
    rows = np.arange(world.n_rows)
    bits = world.usable_bits()
    blk = flat.read_rows(rows, bits)
    exp = world.expected(rows, bits)
    assert all(np.array_equal(getattr(blk, k), exp[k]) for k in exp)
    first = blk.idx[blk.indptr[:-1]]
    assert np.array_equal(first, 64 * blk.tok_row + blk.tok_cell)                    # atom 0 encodes (row, cell)
    assert np.array_equal(blk.idx[blk.indptr[:-1] + 1], 32767 - blk.tok_cell)      # atom 1 encodes the cell
    assert np.array_equal(blk.idx[blk.indptr[:-1] + 2], 16384 + blk.tok_row)       # atom 2 encodes the row
    key = blk.tok_row * 64 + blk.tok_cell
    assert np.all(np.diff(key) > 0)                                                  # row-major, cells ascending
    assert np.array_equal(np.bincount(blk.tok_row, minlength=world.n_rows), schema.popcount64(bits))
    assert np.array_equal(blk.n_cells, schema.popcount64(bits))
    # atoms unsorted within tokens (stored in descending activation order)
    assert any(np.any(np.diff(blk.idx[a:b].astype(np.int64)) < 0) for a, b in zip(blk.indptr[:-1], blk.indptr[1:]))


def test_part_reordering_and_request_splits(world, flat, tmp_path):
    rows = np.arange(world.n_rows)
    bits = world.usable_bits()
    ref = flat.read_rows(rows, bits)
    syn2, flat2 = fresh(tmp_path, listing_order=[3, 0, 4, 2, 1])
    assert [p['stem'] for p in flat2.layout['parts']] != flat2.stems                  # listed out of row order
    assert block_eq(flat2.read_rows(rows, bits), ref)
    pieces = [flat.read_rows(rows[a:b], bits[a:b]) for a, b in zip(world.row_start[::-1], world.row_end[::-1])]
    tr = np.concatenate([p.tok_row for p in pieces]); tc = np.concatenate([p.tok_cell for p in pieces])
    order = np.lexsort((tc, tr))
    vals = [p.val[p.indptr[t]:p.indptr[t + 1]] for p in pieces for t in range(p.n_tokens)]
    assert np.array_equal(tr[order], ref.tok_row) and np.array_equal(tc[order], ref.tok_cell)
    assert all(np.array_equal(vals[o], ref.val[ref.indptr[k]:ref.indptr[k + 1]]) for k, o in enumerate(order))
    cross = flat.read_rows(rows[1:7], bits[1:7])                                      # spans three part boundaries
    assert block_eq(cross, A.TokenBlock(**{**world.expected(rows[1:7], bits[1:7]), 'rows': rows[1:7], 'bits': bits[1:7],
                                           'n_cells': cross.n_cells, 'l2': cross.l2}))


def test_fp16_bits_decoded_by_view_not_cast(world, flat):
    raw = np.fromfile(world.archive / 'values_uint16.mmap', np.uint16)[:flat.nnz]
    assert S.F16_1_BITS == 15360 and S.F16_03_BITS == 13517
    assert np.any(raw == 15360) and np.any(raw == 13517)
    rows = np.arange(world.n_rows)
    bits = world.usable_bits()
    rb = flat.read_raw(rows, bits)
    blk = rb.decode()
    starts = blk.indptr[:-1]
    assert np.all(rb.vbits[starts] == 15360) and np.all(rb.vbits[starts + 1] == 13517)
    assert np.array_equal(blk.val[starts], np.float32(1.0) / blk.l2)
    assert np.array_equal(blk.val[starts + 1], np.float32(np.float16(0.3)) / blk.l2)
    norms = np.add.reduceat(blk.val.astype(np.float64) ** 2, starts)
    assert np.abs(norms - 1).max() < 1e-6
    cast = rb.vbits.astype(np.float32) / np.repeat(blk.l2, np.diff(blk.indptr))   # the forbidden numeric cast
    assert np.abs(np.add.reduceat(cast.astype(np.float64) ** 2, starts) - 1).min() > 1e3


def test_normalisation_and_usable_cell_filtering(world, flat):
    usable = world.usable_bits()
    retained_zero = world.primary & world.zero_code
    assert int(retained_zero[4]).bit_count() == 2 and int(retained_zero[11]).bit_count() == 3
    blk = flat.read_rows(np.arange(world.n_rows), usable)
    assert not np.any([(int(retained_zero[r]) >> int(c)) & 1 for r, c in zip(blk.tok_row, blk.tok_cell)])
    assert np.all(blk.l2 > 0)
    assert int(usable[2]).bit_count() == 1 and int(usable[3]) == 0 and int(usable[11]) == 0 and int(usable[12]) == 0
    assert np.all(world.l2[64 * 12:64 * 13] > 0) and int(world.invalid[12]) == (1 << 64) - 1   # no patch data, coded
    one = flat.read_rows([2], usable[[2]])
    assert one.n_tokens == 1 and one.tok_cell[0] == 37
    none = flat.read_rows([3, 11, 12], usable[[3, 11, 12]])
    assert none.n_tokens == 0 and none.nnz == 0 and list(none.indptr) == [0]
    with pytest.raises(StageRefused, match='zero code'):
        flat.read_rows([4], [int(usable[4]) | (1 << 9)])                              # retained zero-code cell 9
    with pytest.raises(StageRefused, match='outside the retained mask'):
        flat.read_rows([3], [1])                                                      # fully masked row
    with pytest.raises(StageRefused, match='outside the retained mask'):
        flat.read_rows([12], [1 << 7])                                                # no patch data (invalid)
    with pytest.raises(StageRefused, match='sorted'):
        flat.read_rows([4, 2], usable[[4, 2]])
    sub = flat.read_rows([0], [0b1011])
    assert list(sub.tok_cell) == [0, 1, 3]


def test_atom_map(world, flat):
    rows = np.arange(world.n_rows)
    bits = world.usable_bits()
    ref = flat.read_rows(rows, bits)
    keep_atoms = np.unique(ref.idx)
    keep_atoms = keep_atoms[(keep_atoms % 3 != 0) | (keep_atoms >= 16384)]        # drop some atom-0 (row/cell) atoms
    amap = np.full(C.D_ATOMS, -1, np.int32)
    amap[keep_atoms] = np.arange(len(keep_atoms), dtype=np.int32)
    got = flat.read_rows(rows, bits, amap)
    assert got.dim == len(keep_atoms) and got.n_tokens == ref.n_tokens
    assert np.array_equal(got.n_cells, ref.n_cells) and np.array_equal(got.tok_row, ref.tok_row)
    tok = np.repeat(np.arange(ref.n_tokens), np.diff(ref.indptr))
    kept = amap[ref.idx] >= 0
    assert np.array_equal(got.idx, amap[ref.idx][kept]) and np.array_equal(got.val, ref.val[kept])
    assert np.array_equal(np.diff(got.indptr), np.bincount(tok[kept], minlength=ref.n_tokens))
    norms = np.zeros(ref.n_tokens); np.add.at(norms, tok[kept], ref.val[kept].astype(np.float64) ** 2)
    assert norms.max() <= 1 + 1e-6 and norms.min() < 0.99                             # full-norm normalisation kept
    assert np.array_equal(flat.row_nnz(rows, bits, amap), np.bincount(got.tok_row, weights=np.diff(got.indptr),
                                                                      minlength=world.n_rows).astype(np.int64))
    assert np.array_equal(flat.row_nnz(rows, bits), np.bincount(ref.tok_row, weights=np.diff(ref.indptr),
                                                                minlength=world.n_rows).astype(np.int64))
    with pytest.raises(StageRefused):
        bad = amap.copy(); bad[keep_atoms[0]] = 5; flat.read_rows(rows, bits, bad)  # not a permutation


def test_flat_batches_viewbatch(world, flat):
    views = S.views_frame(world)
    assert abs(views['omega'].sum() - 1) < 1e-12 and list(views['global_index']) == [0, 1, 2, 4, 5, 6, 7, 9]
    got = list(A.flat_part_batches(flat, views, None, 2))
    parts = flat.part_of(views['global_index'].to_numpy())
    for j, b in got:
        assert b.check() and np.all(flat.part_of(b.rows) == j) and b.n_views <= 2
        assert b.coords is not None and np.all(np.isfinite(b.coords))
    assert [j for j, _ in got] == [0, 1, 2, 3, 3]
    rows = np.concatenate([b.rows for _, b in got])
    assert np.array_equal(rows, views['global_index'].to_numpy())
    assert np.allclose(np.concatenate([b.omega for _, b in got]), views['omega'])
    ref = flat.read_rows(rows, views['usable_bits'].to_numpy(np.uint64))
    assert np.array_equal(np.concatenate([b.val for _, b in got]), ref.val)
    assert np.array_equal(np.concatenate([b.idx for _, b in got]), ref.idx)
    only = list(A.flat_part_batches(flat, views, None, 8, parts=[3]))
    assert [j for j, _ in only] == [3] and np.array_equal(only[0][1].rows, rows[parts == 3])
    shuffled = views.iloc[::-1].reset_index(drop=True)                              # any input order; omega follows
    sb = list(A.flat_batches(flat, shuffled, shuffled['omega'].to_numpy() * 2, 100))
    assert np.allclose(np.concatenate([b.omega for b in sb]), 2 * views['omega'].to_numpy())


def test_batch_cells_must_match_usable_bits(world, flat):
    views = S.views_frame(world)
    vw = A._views(views)
    blk = flat.read_rows(vw.rows[:3], vw.bits[:3])
    assert A._batch(vw, 0, 3, blk).check()
    with pytest.raises(StageRefused, match='token cells'):                          # cells out of order within a view
        A._batch(vw, 0, 3, dataclasses.replace(blk, tok_cell=blk.tok_cell[::-1].copy()))
    one = flat.read_rows(vw.rows[2:3], vw.bits[2:3])                                  # row 2: the one-cell view (cell 37)
    assert list(one.tok_cell) == [37]
    with pytest.raises(StageRefused, match='token cells'):                          # same count, another cell
        A._batch(vw, 2, 3, dataclasses.replace(one, tok_cell=np.array([36], np.int8)))


def test_pooled_dense_and_cell_sums(world, flat):
    import torch
    views = S.views_frame(world)
    b = next(A.flat_batches(flat, views, None, 100))
    tb = A.to_torch(b, 'cpu')
    p = A.pooled_dense(tb).numpy()
    X = np.zeros((b.n_tokens, C.D_ATOMS))
    for t in range(b.n_tokens):
        X[t, b.idx[b.indptr[t]:b.indptr[t + 1]]] = b.val[b.indptr[t]:b.indptr[t + 1]]
    P = np.stack([X[b.tok_view == v].mean(0) for v in range(b.n_views)])
    assert p.shape == (b.n_views, C.D_ATOMS) and p.dtype == np.float32 and np.abs(p - P).max() < 1e-6
    w = (b.omega / b.n_cells)[b.tok_view]
    ref = np.zeros((64, C.D_ATOMS)); np.add.at(ref, b.tok_cell.astype(np.int64), w[:, None] * X)
    cs = A.cell_sums(tb).numpy()
    assert cs.dtype == np.float64 and np.abs(cs - ref).max() < 1e-12
    pi = A.cell_mass(tb).numpy()
    assert abs(pi.sum() - b.omega.sum()) < 1e-12 and np.allclose(pi, np.bincount(b.tok_cell, weights=w, minlength=64))
    assert tb.bits.dtype == torch.int64 and np.array_equal(tb.bits.numpy().view(np.uint64), b.bits)
    pd_det, cs_det = A.pooled_dense(tb, deterministic=True), A.cell_sums(tb, deterministic=True)
    assert torch.allclose(pd_det, A.pooled_dense(tb), rtol=0, atol=1e-6) and np.abs(cs_det.numpy() - ref).max() < 1e-12
    assert torch.equal(pd_det, A.pooled_dense(tb, deterministic=True))               # identical across runs
    # dim override: a wider output pads zero columns; a narrower one would fold atoms into the next row and is refused
    wide = A.pooled_dense(tb, dim=tb.dim + 5)
    assert torch.equal(wide[:, :tb.dim], A.pooled_dense(tb)) and not wide[:, tb.dim:].any()
    for fn in (A.pooled_dense, A.cell_sums):
        with pytest.raises(StageRefused, match='below the batch atom range'):
            fn(tb, dim=tb.dim - 1)


def test_scatter_sum_accumulates_on_both_paths():
    import torch
    for det in (False, True):
        out = torch.tensor([10.0, 20.0, 30.0], dtype=torch.float64)
        A._scatter_sum(out, torch.tensor([0, 2, 2]), torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64), det)
        assert out.tolist() == [11.0, 20.0, 35.0], det                                # out[key] += val, never overwrite
    a = torch.zeros(4, dtype=torch.float64); key = torch.tensor([3, 1, 3, 0, 1]); val = torch.arange(5.0, dtype=torch.float64)
    for _ in range(2):                                                                 # accumulation across batches
        A._scatter_sum(a, key, val, True)
    assert a.tolist() == [6.0, 10.0, 0.0, 4.0]


def test_npy_create_reserves_or_refuses(tmp_path, monkeypatch):
    off = A._npy_create(tmp_path / 'x.npy', np.uint16, 1000)
    assert np.load(tmp_path / 'x.npy', mmap_mode='r').shape == (1000,) and (tmp_path / 'x.npy').stat().st_size == off + 2000

    def enospc(fd, offset, length):
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
    monkeypatch.setattr(A.os, 'posix_fallocate', enospc)
    with pytest.raises(StageRefused, match='ENOSPC'):
        A._npy_create(tmp_path / 'y.npy', np.uint16, 50_000_000)
    assert not (tmp_path / 'y.npy').exists()                                           # no sparse file left to fill

    def unsupported(fd, offset, length):
        raise OSError(errno.EOPNOTSUPP, os.strerror(errno.EOPNOTSUPP))
    monkeypatch.setattr(A.os, 'posix_fallocate', unsupported)
    off = A._npy_create(tmp_path / 'z.npy', np.uint16, 1000)                          # cannot preallocate: sparse file
    assert (tmp_path / 'z.npy').stat().st_size == off + 2000


def test_subset_build_resume_identical_bytes(world, flat, tmp_path, monkeypatch):
    views = S.views_frame(world)
    sa = smoke_store(tmp_path / 'a')
    full = A.SubsetArchive.build(sa, 'dev', views, flat, chunk_nnz=600)
    assert len(full.manifest['chunks']) >= 3 and full.verify() and full.manifest['code_sha256'] == A.build_code()
    sb = smoke_store(tmp_path / 'b')
    assert A.SubsetArchive.build(sb, 'dev', views, flat, chunk_nnz=600, stop_after=2) is None   # interrupted
    d = Path(sb.gen.fast) / 'dev'
    assert not (d / 'manifest.json').exists() and len(list((d / 'build').glob('chunk_*.json'))) == 2
    off = A._npy_header(d / 'values.npy')[0]
    with open(d / 'values.npy', 'r+b') as f:                                          # corrupt chunk 0 on disk
        f.seek(off + 3); f.write(b'\x00\x7f')
    rec = {k: (d / 'build' / f'chunk_{k:05d}.json').stat().st_mtime_ns for k in (0, 1)}
    time.sleep(0.01)
    resumed = A.SubsetArchive.build(sb, 'dev', views, flat, chunk_nnz=600)
    for f in [p.name for p in full.files()]:
        assert (full.path / f).read_bytes() == (resumed.path / f).read_bytes(), f
    assert (d / 'build' / 'chunk_00000.json').stat().st_mtime_ns != rec[0]          # corrupted chunk rewritten
    assert (d / 'build' / 'chunk_00001.json').stat().st_mtime_ns == rec[1]          # verified chunk reused
    sc = smoke_store(tmp_path / 'c')
    assert A.SubsetArchive.build(sc, 'dev', views, flat, chunk_nnz=600, stop_after=1) is None
    (Path(sc.gen.fast) / 'dev' / 'tok_row.npy').write_bytes(b'\x93NUMPY')           # header cut short by a crash
    cut = A.SubsetArchive.build(sc, 'dev', views, flat, chunk_nnz=600)
    assert all((full.path / f.name).read_bytes() == f.read_bytes() for f in cut.files())
    mt = (d / 'values.npy').stat().st_mtime_ns
    calls, restore = read_spy(monkeypatch)
    again = A.SubsetArchive.build(sb, 'dev', views, flat, chunk_nnz=600)          # complete archive is reused
    assert (d / 'values.npy').stat().st_mtime_ns == mt and again.manifest == resumed.manifest and not calls
    restore()
    m = resumed.manifest
    assert m['n_views'] == 8 and m['n_captures'] == 7 and m['rows_sha256'] == A._mem_sha(views['global_index'].to_numpy())
    assert m['source']['complete_sha256'] == flat.identity()['complete_sha256']
    assert cat_eq(cat_batches(resumed.batches(3)), cat_batches(A.flat_batches(flat, views, None, 3)))
    assert cat_eq(cat_batches(resumed.batches(1)), cat_batches(resumed.batches(100)))
    assert list(resumed.views['global_index']) == list(views['global_index'])
    # rebuild (cli --rebuild) re-reads and rewrites every chunk even when the plan is unchanged: with a reader whose bytes
    # changed, the rebuilt archive carries the new bytes (the old archive is not returned)
    calls, restore = read_spy(monkeypatch, flip=True)
    reb = A.SubsetArchive.build(sb, 'dev', views, flat, chunk_nnz=600, rebuild=True)
    restore()
    assert len(calls) == len(reb.manifest['chunks']) and reb.verify()
    assert (reb.path / 'values.npy').read_bytes() != (full.path / 'values.npy').read_bytes()
    # the plan binds the build code: chunks written by other code are never reused; refused until rebuilt
    monkeypatch.setattr(A, 'build_code', lambda: 'another build code')
    with pytest.raises(StageRefused, match='code_sha256'):
        A.SubsetArchive.build(sb, 'dev', views, flat, chunk_nnz=600)
    calls, restore = read_spy(monkeypatch)
    redone = A.SubsetArchive.build(sb, 'dev', views, flat, chunk_nnz=600, rebuild=True)
    restore()
    assert redone.manifest['code_sha256'] == 'another build code' and len(calls) == len(redone.manifest['chunks'])
    assert all((full.path / f.name).read_bytes() == f.read_bytes() for f in redone.files() if f.name != 'manifest.json')
    monkeypatch.undo()
    other = views.iloc[:4].reset_index(drop=True)                                    # a different stream, same name
    sd = smoke_store(tmp_path / 'd')
    A.SubsetArchive.build(sd, 'dev', views, flat, chunk_nnz=600)
    with pytest.raises(StageRefused, match='different plan'):
        A.SubsetArchive.build(sd, 'dev', other, flat, chunk_nnz=600)
    rebuilt = A.SubsetArchive.build(sd, 'dev', other, flat, chunk_nnz=600, replace_stale=True)
    assert rebuilt.n_views == 4 and rebuilt.verify()
    empty = A.SubsetArchive.build(sd, 'empty', views.iloc[:0], flat)                 # an empty stream builds and opens
    assert empty.n_views == 0 and empty.verify() and len(empty.views) == 0


def test_subset_views_parquet_bound_to_manifest(world, flat, tmp_path, monkeypatch):
    views = S.views_frame(world)
    st = smoke_store(tmp_path)
    sub = A.SubsetArchive.build(st, 'dev', views, flat, chunk_nnz=600)
    vp = sub.path / 'views.parquet'
    good = vp.read_bytes()
    v = pd.read_parquet(vp)
    v['omega'] = v['omega'].to_numpy()[::-1]
    v.to_parquet(vp, index=False)                                                     # omega permuted on disk
    with pytest.raises(StageRefused, match='views.parquet'):
        _ = A.SubsetArchive(sub.path).views
    with pytest.raises(StageRefused, match='views.parquet'):
        A.SubsetArchive(sub.path, verify=True)
    calls, restore = read_spy(monkeypatch)
    again = A.SubsetArchive.build(st, 'dev', views, flat, chunk_nnz=600)            # rewritten from the input views
    assert vp.read_bytes() == good and np.allclose(again.views['omega'], views['omega']) and again.verify() and not calls
    vp.unlink()
    again = A.SubsetArchive.build(st, 'dev', views, flat, chunk_nnz=600)            # missing: rewritten, no chunk re-read
    restore()
    assert vp.read_bytes() == good and not calls
    v = pd.read_parquet(vp)                                                           # consistent sha, other bits
    v['usable_bits'] = v['usable_bits'].to_numpy()[[1, 0, *range(2, len(v))]]
    v.to_parquet(vp, index=False)
    m = json.loads((sub.path / 'manifest.json').read_text())
    m['views_parquet_sha256'] = A.sha(vp)
    (sub.path / 'manifest.json').write_text(json.dumps(m))
    with pytest.raises(StageRefused, match='rows or usable bits'):
        _ = A.SubsetArchive(sub.path).views


def test_subset_with_atom_map(world, flat, tmp_path):
    views = S.views_frame(world)
    amap = np.full(C.D_ATOMS, -1, np.int32)
    keep = np.arange(0, C.D_ATOMS, 2)
    amap[keep] = np.arange(len(keep), dtype=np.int32)
    sub = A.SubsetArchive.build(smoke_store(tmp_path / 'a', atom_dim=len(keep)), 'dev', views, flat, atom_map=amap,
                                chunk_nnz=500)
    assert sub.dim == len(keep) and sub.manifest['smoke_only_representation'] is True
    x, y = cat_batches(sub.batches(4)), cat_batches(A.flat_batches(flat, views, None, 4, atom_map=amap))
    assert cat_eq(x, y) and x['dim'] == {len(keep)}
    prod = C.Generation(name='production_like', smoke=False, out=tmp_path / 'p', fast=tmp_path / 'p' / 'fast',
                        cold=tmp_path / 'p' / 'cold', root_cap_bytes=1 << 30)
    with pytest.raises(StageRefused, match='smoke-only'):                            # spec §3: all 32,768 coordinates
        A.SubsetArchive.build(Store(prod), 'dev', views, flat, atom_map=amap)
    with pytest.raises(StageRefused, match='atom_dim'):                              # map dimension != generation's
        A.SubsetArchive.build(smoke_store(tmp_path / 'b', atom_dim=64), 'dev', views, flat, atom_map=amap)
    with pytest.raises(StageRefused, match='atom_dim'):                              # compacted generation, no map
        A.SubsetArchive.build(smoke_store(tmp_path / 'c', atom_dim=64), 'dev', views, flat)


def test_projected_bytes_per_part(world, flat, tmp_path):
    views = S.views_frame(world)
    sub = A.SubsetArchive.build(smoke_store(tmp_path), 'dev', views, flat)
    actual = sub.manifest['bytes']
    per_part, fallback = A.projected_bytes(views, flat), A.projected_bytes(views)
    assert abs(per_part - actual) < abs(fallback - actual) and abs(per_part / actual - 1) < 0.5


def _rewrite_codes(syn, j, change):
    """Rewrite part j's codes shard with change(indptr, indices, data) applied; returns its new sha256."""
    p = syn.codes_dir / f'{syn.stems[j]}.codes.npz'
    with np.load(p) as z:
        ptr, ix, dat = z['indptr'].copy(), z['indices'].copy(), z['data'].copy()
    change(ptr, ix, dat)
    S.write_codes(p, ptr, ix.astype(np.uint16), dat.view(np.uint16))
    return A.sha(p)


def test_spot_check_identity_synthetic(tmp_path):
    syn, flat = fresh(tmp_path)
    out = A.spot_check_identity(flat, codes_dir=syn.codes_dir, prior=syn.prior_inventory)
    assert out['parts'] == [0, 1, 2, 3, 4] and out['prior'] == dict(match=4, absent=1, mismatch=0, skipped=0)
    assert out['prior_inventory'] == 'present' and out['rows_checked'] == syn.n_rows
    assert out['archive_receipts']['match'] == 5 and out['source_receipts']['match'] == 5
    assert out['content']['match'] == 5 and out['content']['l2_max_rel'] == 0.0
    assert out['content']['rows'] == sum(len(A.spot_check_rows(s, int(b - a)))
                                         for s, a, b in zip(syn.stems, syn.row_start, syn.row_end))
    assert all(p['source_layout'] == dict(bytes=True, mtime=True) for p in out['per_part'])
    nop = A.spot_check_identity(flat, codes_dir=syn.codes_dir, prior=tmp_path / 'no_prior.json')
    assert nop['prior_inventory'] == 'absent' and nop['prior']['absent'] == 5               # reported, explicit
    f = syn.codes_dir / f'{syn.stems[1]}.global_index.npy'
    gi = np.load(f); np.save(f, gi[[1, 0, 2]])                                       # two rows swapped
    with pytest.raises(StageRefused, match='global_index'):
        A.spot_check_identity(flat, parts=[1], codes_dir=syn.codes_dir, prior=syn.prior_inventory)
    np.save(f, gi)
    assert A.spot_check_identity(flat, parts=[1], codes_dir=syn.codes_dir, prior=syn.prior_inventory)['prior']['match'] == 1
    rp = syn.archive / 'parts' / f'{syn.stems[2]}.json'                               # no archive receipt: nothing links
    keep = rp.read_text(); rp.unlink()                                                 # the archive bytes to the codes
    with pytest.raises(StageRefused, match='no archive part receipt'):
        A.spot_check_identity(flat, parts=[2], codes_dir=syn.codes_dir, prior=syn.prior_inventory)
    rp.write_text(keep)

    def bump(ptr, ix, dat):                                                           # first value of local row 0
        dat[int(ptr[0])] = np.float16(0.5)
    new = _rewrite_codes(syn, 3, bump)                                                 # codes shard replaced
    with pytest.raises(StageRefused, match='source_sha256'):
        A.spot_check_identity(flat, parts=[3], codes_dir=syn.codes_dir, prior=syn.prior_inventory)
    rp = syn.archive / 'parts' / f'{syn.stems[3]}.json'
    r = json.loads(rp.read_text()); r['source_sha256'] = new; rp.write_text(json.dumps(r))   # receipt follows it
    with pytest.raises(StageRefused, match='stored tokens differ'):                  # the content check still refuses
        A.spot_check_identity(flat, parts=[3], codes_dir=syn.codes_dir, prior=syn.prior_inventory)
    (syn.codes_dir / f'{syn.stems[4]}.codes.npz').unlink()
    with pytest.raises(StageRefused, match='codes shard .* absent'):
        A.spot_check_identity(flat, parts=[4], codes_dir=syn.codes_dir, prior=syn.prior_inventory)
    lo = int(flat.nnz_start[0])
    with open(syn.archive / 'values_uint16.mmap', 'r+b') as fh:                       # archive bytes changed
        fh.seek(2 * lo); fh.write(b'\x01\x3c')
    flat = A.open_flat(syn.archive, syn.mask_dir)
    with pytest.raises(StageRefused, match='archive bytes'):
        A.spot_check_identity(flat, parts=[0], codes_dir=syn.codes_dir, prior=syn.prior_inventory)


def test_run_subsets_synthetic_smoke(tmp_path, monkeypatch):
    syn, flat = fresh(tmp_path)
    store, views = chain_store(tmp_path / 's', syn, monkeypatch, atom_dim=64)
    sel = views.iloc[[2, 3, 5, 6]].reset_index(drop=True)
    sel['capture_track'] = np.int8(schema.TRACK_CODE['selection'])
    streams = dict(fit=views, dev=views.iloc[[0, 1, 4]].reset_index(drop=True), selection=sel)
    monkeypatch.setattr(A, '_load_views', lambda st, s: streams[s])
    args = Namespace(archive=syn.archive, mask_dir=syn.mask_dir, rebuild=False)
    leak = sel.copy()
    leak.loc[1, 'capture_track'] = np.int8(schema.TRACK_CODE['test'])               # a planted held-out view
    monkeypatch.setitem(streams, 'selection', leak)
    with pytest.raises(StageRefused, match='outside the selection capture track'):
        A.run_subsets(store, args)
    monkeypatch.setitem(streams, 'selection', sel)
    syn2 = S.build(tmp_path / 'w2', listing_order=[3, 0, 4, 2, 1])                   # another archive than the frozen one
    with pytest.raises(StageRefused, match='archive_complete, archive_layout'):
        A.run_subsets(store, Namespace(archive=syn2.archive, mask_dir=syn2.mask_dir, rebuild=False))
    counts = A.run_subsets(store, args)
    r = store.verify('subsets')
    assert r['split_sha256'] == 'synthetic-split' and r['extra']['atom_map']['atom_dim'] == 64
    assert counts['dev']['views'] == 3 and counts['selection']['views'] == 4 and counts['dev']['dim'] == 64
    assert counts['dev']['chunks_todo'] == counts['dev']['chunks'] and counts['dev']['chunks_reused'] == 0
    amap = A.load_atom_map(store)
    assert (amap >= 0).sum() == 64
    dev = A.open_subset(store, 'dev', verify=True)
    assert dev.manifest['atom_map_sha256'] == A._mem_sha(amap)
    # the map keeps the 64 atoms of largest summed activation over the fit stream (ties by atom id); the alternative
    # rankings (active-token count, capture-weighted activation) are saved beside it
    blk = flat.read_rows(views['global_index'].to_numpy(), views['usable_bits'].to_numpy(np.uint64))
    tot = np.bincount(blk.idx, weights=blk.val.astype(np.float64), minlength=C.D_ATOMS)
    assert np.array_equal(np.flatnonzero(amap >= 0), np.sort(np.lexsort((np.arange(C.D_ATOMS), -tot))[:64]))
    tz = dict(zip(r['extra']['atom_map']['totals_rows'], np.load(r['extra']['atom_map']['totals_path'])))
    assert np.allclose(tz['summed_activation'], tot) and np.array_equal(tz['active_tokens'], np.bincount(blk.idx, minlength=C.D_ATOMS))
    w = (views['omega'].to_numpy() / views['n_usable'].to_numpy())[np.searchsorted(views['global_index'].to_numpy(),
                                                                                    blk.tok_row)]
    capw = np.bincount(blk.idx, weights=blk.val.astype(np.float64) * np.repeat(w, np.diff(blk.indptr)), minlength=C.D_ATOMS)
    assert np.allclose(tz['capture_weighted_activation'], capw, rtol=1e-12, atol=0)
    assert set(r['extra']['atom_map']['alternatives']) == {'active_tokens', 'capture_weighted_activation'}
    # progress counts the nonzeros written; read rates keep planning reads apart from chunk reads
    prog = json.loads((store.progress_dir / 'subsets.json').read_text())
    nnz = counts['dev']['nnz'] + counts['selection']['nnz']
    assert prog['state'] == 'done' and prog['unit'] == 'nnz' and prog['done'] == prog['total'] == nnz
    rd = r['counts']['read']
    assert rd['planning']['spans'] > 0 and rd['planning']['rows'] == 0 and rd['planning']['nnz_per_s'] is None
    assert rd['chunks']['rows'] == 7 and rd['chunks']['nnz'] == nnz and rd['chunks']['nnz_per_s'] > 0
    assert rd['atom_map']['rows'] == len(views)
    # a resumed run over complete archives reads no chunk: 0 of 0 nonzeros to write, reuse reported separately
    first = {p: i['sha256'] for p, i in r['products'].items()}
    counts2 = A.run_subsets(store, args)
    r2 = store.verify('subsets')
    prog = json.loads((store.progress_dir / 'subsets.json').read_text())
    assert prog['done'] == 0 and prog['total'] == 0 and prog['extra']['dev_complete_verified'] is True
    assert prog['extra']['selection_chunks_reused'] == counts2['selection']['chunks']
    assert r2['counts']['read']['chunks']['spans'] == 0 and 'no chunk read' in r2['counts']['read']['chunks']['note']
    assert {p: i['sha256'] for p, i in r2['products'].items()} == first
    # --rebuild rebuilds both archives (same bytes from the same code and inputs)
    A.run_subsets(store, Namespace(archive=syn.archive, mask_dir=syn.mask_dir, rebuild=True))
    r3 = store.verify('subsets')
    assert r3['counts']['dev']['chunks_todo'] == r3['counts']['dev']['chunks'] and r3['counts']['read']['chunks']['rows'] == 7
    assert {p: i['sha256'] for p, i in r3['products'].items()} == first


def test_synth_tables_match_production_schema(world):
    import pyarrow.parquet as pq
    for mine, real in ((world.manifest, C.INPUTS['manifest']), (world.census, C.INPUTS['census'])):
        if not Path(real).exists():
            pytest.skip(f'{real} absent')
        a, b = pq.read_schema(mine), pq.read_schema(real)                          # footers only
        assert [(f.name, str(f.type)) for f in a] == [(f.name, str(f.type)) for f in b]
    m = pd.read_parquet(world.manifest)
    assert list(m['global_index']) == list(range(world.n_rows)) and m['image_id'].is_unique
    assert m.loc[12, 'is_zero_vector'] and m.loc[12, 'embedding_norm'] == 0.0 and not m['is_zero_vector'].iloc[:12].any()
    seq = m[m['source'] == 'mapillary_sequence']
    assert list(seq['dup_group_size']) == [1, 2, 2, 1]                               # frame b exported twice
    assert (seq.groupby('pano_id')[['lv95_easting', 'lv95_northing']].nunique() == 1).all().all()


def test_synth_codes_match_production_format(world):
    real = Path(C.INPUTS['dictionary']) / 'codes' / 'fov90__corrected-google-000000.codes.npz'
    if not real.exists():
        pytest.skip(f'{real} absent')
    mine = world.codes_dir / f'{world.stems[0]}.codes.npz'
    for p in (mine, real):                                                           # member names, order, dtypes
        with np.load(p) as z:
            assert z.files == ['shape', 'indptr', 'indices', 'data']
            assert [str(z[k].dtype) for k in z.files] == ['int64', 'int64', 'int16', 'float16']
    import zipfile
    assert all(i.compress_type == zipfile.ZIP_STORED for i in zipfile.ZipFile(mine).infolist())

# ------------------------------------------------------------------------------------------------------------ real data
@pytest.fixture(scope='module')
def real():
    if not (Path(C.INPUTS['archive']) / 'complete.json').exists():
        pytest.skip('flat archive not mounted')
    t = time.time()
    flat = A.open_flat()
    print(f'\n[real] open_flat {time.time() - t:.3f} s')
    return flat


def real_usable(flat, j, rows=None):
    """usable = retained & nonzero code, computed from the archive (the ledger is not built here)."""
    p = flat.layout['parts'][j]
    rows = np.arange(p['row_start'], p['row_end']) if rows is None else np.asarray(rows, np.int64)
    l2 = np.asarray(flat.token_l2[64 * rows[0]:64 * (rows[-1] + 1)]).reshape(-1, 64)[rows - rows[0]]
    return rows, np.asarray(flat.primary_bits[rows]) & schema.pack_bits(l2 > 0)


def test_real_read_rows_equals_read_part(real):
    sys.path[:0] = [str(C.OO), str(C.GP)]
    import sparse_atom_full_gram as G
    for j, pick in ((0, None), (2027, None), (174, [3, 4, 5, 900, 901, 4100, 19999])):
        part = real.layout['parts'][j]
        p, a, v, n, b, _ = G.read_part(part, real.indptr, real.indices, real.values, real.token_l2, real.primary_bits,
                                       np.zeros(part['row_end'], np.int8))
        local = np.arange(part['row_end'] - part['row_start']) if pick is None else np.array(pick)
        rows, bits = real_usable(real, j, part['row_start'] + local)
        blk = real.read_rows(rows, bits)
        tr, tc, ptr, ix, val = [], [], [0], [], []
        for r, lr, ub in zip(rows, local, bits):
            for c in range(64):
                if (int(ub) >> c) & 1:
                    t = 64 * int(lr) + c
                    tr.append(r); tc.append(c); ix.append(a[p[t]:p[t + 1]].astype(np.int32))
                    val.append(v[p[t]:p[t + 1]] / n[t]); ptr.append(ptr[-1] + p[t + 1] - p[t])
        cat = lambda xs, dt: np.concatenate(xs).astype(dt) if xs else np.zeros(0, dt)
        assert np.array_equal(blk.tok_row, np.array(tr, np.int64)) and np.array_equal(blk.tok_cell, np.array(tc, np.int8))
        assert np.array_equal(blk.indptr, ptr)
        assert np.array_equal(blk.idx, cat(ix, np.int32)) and np.array_equal(blk.val, cat(val, np.float32))
        assert np.array_equal(np.asarray(b)[local], np.asarray(real.primary_bits[rows]))
        print(f'[real] part {j}: {len(rows)} rows, {blk.n_tokens} usable tokens, {blk.nnz} nnz == read_part decoding')
    # part 2027 holds only no-patch-data rows (invalid bits set, nothing retained) that still carry SAE codes:
    # usable cells must come from the retained mask; asking for one is an identity error
    p = real.layout['parts'][2027]
    rows = np.arange(p['row_start'], p['row_end'])
    assert np.all(np.asarray(real.invalid_bits[rows]) != 0) and not np.any(np.asarray(real.primary_bits[rows]))
    assert np.all(np.asarray(real.token_l2[p['token_start']:p['token_end']]) > 0)
    with pytest.raises(StageRefused, match='outside the retained mask'):
        real.read_rows(rows[:1], [1])


def test_real_unit_norms_and_throughput(real):
    rows, bits = real_usable(real, 174)
    s0 = dict(real.stats)
    t = time.time()
    blk = real.read_rows(rows, bits)
    dt = time.time() - t
    norms = np.add.reduceat(blk.val.astype(np.float64) ** 2, blk.indptr[:-1])
    err = float(np.abs(norms - 1).max())
    assert blk.n_tokens == int(schema.popcount64(bits).astype(np.int64).sum()) and err < 1e-6
    rd = {k: real.stats[k] - s0[k] for k in s0}
    print(f'[real] part 174: {len(rows)} rows, {blk.n_tokens} tokens, {blk.nnz} nnz in {dt:.3f} s wall '
          f'({blk.nnz / dt / 1e6:.1f} M nnz/s, {len(rows) / dt:.0f} rows/s); slice reads {rd["bytes"] / 1e9:.3f} GB in '
          f'{rd["seconds"]:.3f} s ({rd["bytes"] / max(rd["seconds"], 1e-9) / 1e9:.2f} GB/s, {rd["spans"]} spans); '
          f'max | ||x||^2 - 1 | = {err:.3e}; mean nnz/token {blk.nnz / blk.n_tokens:.2f}')
    sparse = rows[::97]                                                              # a sparse dev-like pick
    t = time.time(); sb = real.read_rows(sparse, bits[::97]); dt = time.time() - t
    print(f'[real] part 174 sparse pick: {len(sparse)} rows, {sb.nnz} nnz in {dt * 1e3:.1f} ms')


def test_real_spot_check_identity(real):
    out = A.spot_check_identity(real, parts=list(REAL_PARTS))
    assert out['n_parts'] == 3 and out['prior'] == dict(match=3, absent=0, mismatch=0, skipped=0)
    assert out['prior_inventory'] == 'present' and out['archive_receipts']['match'] == 3
    assert out['source_receipts']['match'] == 3 and out['content']['match'] == 3
    assert out['content']['l2_max_rel'] <= A.L2_RTOL
    print(f'[real] spot-check {REAL_PARTS}: global_index == arange on all; prior inventory sha {out["prior"]}; '
          f'archive receipts {out["archive_receipts"]}; codes shards {out["source_receipts"]}; stored tokens of '
          f'{out["content"]["rows"]} rows == codes (max L2 rel {out["content"]["l2_max_rel"]:.1e}); '
          f'layout size/mtime {[p["source_layout"] for p in out["per_part"]]}; {out["seconds"]} s')


def test_real_subset_build(real, tmp_path):
    r0, b0 = real_usable(real, 0)
    p = real.layout['parts'][174]
    r1, b1 = real_usable(real, 174, np.arange(p['row_start'], p['row_start'] + 500))
    rows, bits = np.r_[r0, r1], np.r_[b0, b1]
    ok = schema.popcount64(bits) > 0
    rows, bits = rows[ok], bits[ok]
    views = pd.DataFrame(dict(global_index=rows, capture_id=np.arange(len(rows)), usable_bits=bits,
                              n_usable=schema.popcount64(bits), omega=np.full(len(rows), 1.0 / len(rows))))
    t = time.time()
    sub = A.SubsetArchive.build(smoke_store(tmp_path), 'dev', views, real, chunk_nnz=1 << 20)
    dt = time.time() - t
    assert sub.verify() and sub.n_views == len(rows) and len(sub.manifest['chunks']) >= 2
    assert sub.manifest['source']['complete_sha256'] == A.sha(Path(C.INPUTS['archive']) / 'complete.json')
    assert cat_eq(cat_batches(sub.batches(64)), cat_batches(A.flat_batches(real, views, None, 64)))
    proj = A.projected_bytes(views, real)
    print(f'[real] subset build: {sub.n_views} views, {sub.n_tokens} tokens, {sub.nnz} nnz, '
          f'{sub.manifest["bytes"] / 1e6:.1f} MB (projected per part {proj / 1e6:.1f} MB, at 64.64 nnz/token '
          f'{A.projected_bytes(views) / 1e6:.1f} MB), {len(sub.manifest["chunks"])} chunks in {dt:.2f} s '
          f'({sub.manifest["bytes"] / dt / 1e6:.0f} MB/s incl. planning, hashing and re-verification)')
