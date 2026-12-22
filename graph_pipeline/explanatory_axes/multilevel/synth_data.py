"""Deterministic tiny synthetic flat archive with masks, codes, manifest and census (known answers for archive/identity
checks; solver_engine_review.md 2.8 "row and cell identity across shard boundaries and part reordering", "half-float
values decoded by view, not cast").

Files mirror the production inputs (design note data_contracts.md B, C, E1, F):
  archive/  layout.json (parts: stem, row/token/nnz ranges, source_bytes / source_mtime_ns of the codes shard),
            complete.json, indptr.npy (global absolute int64), indices_uint16.mmap and values_uint16.mmap (padded past
            nnz with 0xFFFF; values are float16 BITS), token_l2.npy (float32 L2 of the fp16 code values),
            parts/{stem}.json with source_sha256 = sha256 of the codes shard and
            output_sha256 = sha256(ptr[tl:th] | ix[lo:hi] | val[lo:hi] | norm[tl:th]) as the production builder writes them
  mask/     primary_bits.npy, invalid_bits.npy (bit c of the little-endian uint64 = cell c), retained_regions.npy,
            eligible.npy, complete.json
  codes/    {stem}.global_index.npy == arange(row_start, row_end); {stem}.codes.npz in the dictionary's format (np.savez,
            stored members shape [64 n, 32768] int64, indptr int64 local, indices int16, data float16)
  manifest.parquet (the 35 production columns and pandas dtypes), census.parquet (production census columns),
  prior_inventory.json (list of {stem, shard, frames, inputs}; the last part records no sha256: the 'absent' case).

Known answers: the token (row, cell) of a coded cell carries atoms [64*row + cell, 32767 - cell, 16384 + row, extras]
with float16 values [1.0, 0.3, 0.25, ...] in descending order, so atom indices are unsorted within a token. The default
world has 13 rows in 5 parts (2, 3, 1, 4, 3 rows): an intact view, a partial view, a one-cell view, a fully masked view
with codes, retained zero-code cells, a single photograph, a two-corner view, Mapillary sequence pairs whose second frame
repeats the first frame's coordinate, a frame exported twice (sequence pair and expansion), a view whose retained cells
are all zero-code, and a no-patch-data row (all 64 cells invalid, nothing retained) whose every cell carries the constant
blank-input code, as all 80,294 such rows of the production archive do (6 atoms per token, token_l2 0.454).
"""
from __future__ import annotations
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .store import splitmix64

D = 32768
F16_03_BITS = int(np.float16(0.3).view(np.uint16))      # 13517
F16_1_BITS = int(np.float16(1.0).view(np.uint16))       # 15360
VALUES = [1.0, 0.3, 0.25, 0.2, 0.15, 0.1, 0.07, 0.05]
PAD = 0xFFFF                                            # padding sentinel: atom 65535 is out of range, fp16 0xFFFF is NaN
BLANK_ATOMS = np.array([494, 1587, 2307, 3978, 3221, 2165], np.uint16)            # production no-patch-data token code
BLANK_VALUES = np.array([0.396484375, 0.13134765625, 0.12066650390625, 0.0941162109375, 0.07513427734375,
                         0.052001953125], np.float16)

IDS = dict(a=1001405447065465, b=466445944421922, c=1000033215548928, d=1000216952166809, e=1000317245913584)
PANOS = dict(A='---JQYJruWK_ciAXyJoZ-g', B='-0aZ7cQkJ3n1tQm7X2bYxw', C='-1bC4dEfGhIjKlMnOpQrSt')
XY = dict(A=(2687390.999495983, 1087704.1779458523), B=(2613117.0108914375, 1185556.6586367786),
          C=(2600123.5, 1200456.25), F1=(2571894.796192646, 1082116.6574954987),
          a=(2659585.8946442604, 1145015.762746334), b=(2610952.926427126, 1082596.5374708176),
          c=(2610958.926427126, 1082603.1374708176), d=(2705090.8111035824, 1227909.7400605),
          e=(2753264.1232013702, 1211697.9360580))

# (stem, rows); a row: kind, identity fields, retained cells ('all', list, ('hash', k), or an int bit pattern),
# zero-code cells (retained or not), invalid (no patch data)
WORLD = [
    ('fov90__corrected-google-000000', [
        dict(kind='google', pano='A', suffix='0_180', cells='all'),
        dict(kind='google', pano='A', suffix='90_270', cells=0xbfd1ffffffffffff)]),
    ('fov90__corrected-google-000001', [
        dict(kind='google', pano='B', suffix='0_180', cells=[37]),
        dict(kind='google', pano='B', suffix='90_270', cells=[]),
        dict(kind='google', pano='C', suffix='0_180', cells=list(range(8, 64)), zero=[9, 20])]),
    ('native__corrected-flickrcore-000000', [
        dict(kind='flickr', photo='F1', cells=('hash', 48))]),
    ('native__corrected-mapillary_sequence-000000', [
        dict(kind='seq', pair=('a', 'b'), role='img1', cells=[0, 63]),
        dict(kind='seq', pair=('b', 'c'), role='img1', cells='all'),
        dict(kind='seq', pair=('a', 'b'), role='img2', cells=('hash', 40)),
        dict(kind='seq', pair=('b', 'c'), role='img2', cells=('hash', 20), zero=[1, 2], zero_first_retained=True)]),
    ('native_corrected__expansion-mapillary_expansion-000000', [
        dict(kind='exp', frame='c', cells=('hash', 30)),
        dict(kind='exp', frame='d', cells=[10, 11, 12], zero=[10, 11, 12]),
        dict(kind='exp', frame='e', cells=[], invalid=True)]),
]


def _sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def sha_bytes(*arrays):
    """sha256 over the raw bytes of contiguous arrays in order (production part receipts: B.sha_bytes)."""
    h = hashlib.sha256()
    for a in arrays:
        h.update(memoryview(np.ascontiguousarray(a)).cast('B'))
    return h.hexdigest()


def _save_json(path, x):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(x, indent=2) + '\n')
    os.replace(tmp, path)


def _mix(*keys):
    """Deterministic uint64 from small integers (platform independent)."""
    z = np.uint64(0x5EED)
    for k in keys:
        z = splitmix64(np.array([int(z) ^ (int(k) & ((1 << 64) - 1))], np.uint64))[0]
    return int(z)


def _cells(spec, row):
    if spec == 'all':
        return list(range(64))
    if isinstance(spec, int):
        return [c for c in range(64) if (spec >> c) & 1]
    if isinstance(spec, tuple) and spec[0] == 'hash':
        order = sorted(range(64), key=lambda c: (_mix(row, c, 7), c))
        return sorted(order[:spec[1]])
    return sorted(int(c) for c in spec)


def _bits(cells):
    b = 0
    for c in cells:
        b |= 1 << int(c)
    return b


def token_atoms(row, cell):
    """Known-answer atoms and float16 values of the coded token (row, cell)."""
    t = 64 * row + cell
    assert t < 16384 and row < 16384 - 64
    extra = _mix(row, cell, 1) % 6
    atoms = [t, D - 1 - cell, 16384 + row]
    j = 0
    while len(atoms) < 3 + extra:
        a = 20000 + _mix(row, cell, 2, j) % 12000
        j += 1
        if a not in atoms:
            atoms.append(a)
    return np.array(atoms, np.uint16), np.array(VALUES[:len(atoms)], np.float16)


def write_codes(path, indptr, indices, fp16_bits):
    """A codes shard in the dictionary's format (s36: np.savez of shape, local indptr int64, indices int16, data float16;
    members stored uncompressed); returns its path."""
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp.npz')
    np.savez(tmp, shape=np.array([len(indptr) - 1, D], np.int64), indptr=np.asarray(indptr, np.int64),
             indices=np.asarray(indices).astype(np.int16), data=np.asarray(fp16_bits, np.uint16).view(np.float16))
    os.replace(tmp, path)
    return path


def _token_l2(v16):
    """float32(sqrt(sum_j float32(x_j)^2)) accumulated in float64, sequentially (direct_atom_flat_codes.token_norms)."""
    s = 0.0
    for x in v16.astype(np.float32):
        s += float(np.float32(x * x))
    return np.float32(np.sqrt(s))


@dataclass
class Synth:
    root: Path
    archive: Path
    mask_dir: Path
    codes_dir: Path
    manifest: Path
    census: Path
    prior_inventory: Path
    stems: list
    row_start: np.ndarray
    row_end: np.ndarray
    primary: np.ndarray          # (rows,) uint64 retained bits
    invalid: np.ndarray          # (rows,) uint64
    zero_code: np.ndarray        # (rows,) uint64 cells whose stored code is empty (retained or not)
    indptr: np.ndarray           # (tokens+1,) int64
    idx: np.ndarray              # (nnz,) uint16
    bits16: np.ndarray           # (nnz,) uint16 fp16 bits
    l2: np.ndarray               # (tokens,) float32
    rows: list                   # per-row spec dicts (with 'global_index')

    @property
    def n_rows(self):
        return len(self.primary)

    def usable_bits(self):
        """Retained cells with a nonzero code (R06)."""
        return self.primary & ~self.zero_code & ~self.invalid

    def expected(self, rows, bits):
        """Reference decoder (plain loops): usable tokens of the given rows, values = fp16 bits viewed / stored L2."""
        tr, tc, ptr, ix, val = [], [], [0], [], []
        for r, b in zip(np.asarray(rows, np.int64), np.asarray(bits, np.uint64)):
            for c in range(64):
                if (int(b) >> c) & 1:
                    t = 64 * int(r) + c
                    lo, hi = int(self.indptr[t]), int(self.indptr[t + 1])
                    tr.append(int(r)); tc.append(c)
                    ix.extend(int(a) for a in self.idx[lo:hi])
                    val.extend((self.bits16[lo:hi].view(np.float16).astype(np.float32) / self.l2[t]).tolist())
                    ptr.append(ptr[-1] + hi - lo)
        return dict(tok_row=np.array(tr, np.int64), tok_cell=np.array(tc, np.int8), indptr=np.array(ptr, np.int64),
                    idx=np.array(ix, np.int32), val=np.array(val, np.float32))


def build(root, world=None, listing_order=None, pad=4096, prior_absent=(-1,), write_tables=True):
    """Write the synthetic world under root; returns Synth with the truth arrays.

    listing_order: permutation of part positions as they are LISTED in layout.json (rows stay contiguous in row order).
    pad: indices/values files are padded with 0xFFFF to a multiple of `pad` elements past nnz (production pads to 32 GiB).
    prior_absent: positions of parts whose prior-inventory entry records no sha256.
    """
    world = WORLD if world is None else world
    root = Path(root)
    arch, mdir, cdir = root / 'archive', root / 'mask', root / 'codes'
    for d in (arch / 'parts', mdir, cdir):
        d.mkdir(parents=True, exist_ok=True)
    rows, stems, rs, re_ = [], [], [], []
    for stem, specs in world:
        stems.append(stem); rs.append(len(rows))
        for s in specs:
            rows.append(dict(s, part=len(stems) - 1, stem=stem, local=len(rows) - rs[-1], global_index=len(rows)))
        re_.append(len(rows))
    n = len(rows)
    primary = np.zeros(n, np.uint64); invalid = np.zeros(n, np.uint64); zero = np.zeros(n, np.uint64)
    for r in rows:
        g = r['global_index']
        cells = _cells(r['cells'], g)
        z = set(int(c) for c in r.get('zero', []))
        if r.get('zero_first_retained'):
            z.add(min(c for c in cells if c not in z))
        if r.get('invalid'):
            invalid[g] = np.uint64((1 << 64) - 1); z = set(); cells = []
        primary[g] = np.uint64(_bits(cells)); zero[g] = np.uint64(_bits(z))
        r.update(cells=cells, zero=sorted(z))
    tokens = 64 * n
    ptr = np.zeros(tokens + 1, np.int64); ix, vb, l2 = [], [], np.zeros(tokens, np.float32)
    for t in range(tokens):
        g, c = divmod(t, 64)
        if (int(zero[g]) >> c) & 1:
            ptr[t + 1] = ptr[t]
            continue
        a, v = (BLANK_ATOMS, BLANK_VALUES) if rows[g].get('invalid') else token_atoms(g, c)
        ix.append(a); vb.append(v.view(np.uint16)); l2[t] = _token_l2(v)
        ptr[t + 1] = ptr[t] + len(a)
    ix = np.concatenate(ix); vb = np.concatenate(vb); nnz = int(ptr[-1])
    assert np.all(l2[np.diff(ptr) > 0] > 0)
    padded = ((nnz + pad - 1) // pad) * pad if pad else nnz
    for name, arr in (('indices_uint16.mmap', ix), ('values_uint16.mmap', vb)):
        full = np.full(max(padded, nnz), PAD, np.uint16); full[:nnz] = arr
        full.tofile(arch / name)
    np.save(arch / 'indptr.npy', ptr); np.save(arch / 'token_l2.npy', l2)
    parts = [dict(stem=stems[j], row_start=rs[j], row_end=re_[j], token_start=64 * rs[j], token_end=64 * re_[j],
                  nnz_start=int(ptr[64 * rs[j]]), nnz_end=int(ptr[64 * re_[j]]), source_bytes=0, source_mtime_ns=0)
             for j in range(len(stems))]
    for j, p in enumerate(parts):
        tl, th, lo, hi = p['token_start'], p['token_end'], p['nnz_start'], p['nnz_end']
        code = write_codes(cdir / f'{p["stem"]}.codes.npz', ptr[tl:th + 1] - lo, ix[lo:hi], vb[lo:hi])
        st = code.stat()
        p.update(source_bytes=st.st_size, source_mtime_ns=st.st_mtime_ns)
        _save_json(arch / 'parts' / f'{p["stem"]}.json', dict(
            nnz_start=lo, nnz_end=hi, token_start=tl, token_end=th, source_sha256=_sha(code),
            output_sha256=sha_bytes(ptr[tl:th], ix[lo:hi], vb[lo:hi], l2[tl:th])))
    order = list(range(len(parts))) if listing_order is None else list(listing_order)
    assert sorted(order) == list(range(len(parts)))
    layout = dict(rows=n, tokens=tokens, nnz=nnz, parts=[parts[j] for j in order], inventory_sha256='synthetic',
                  script_sha256='synthetic', spec_sha256='synthetic', index_dtype='uint16',
                  value_dtype='float16_bits_uint16', pointer_dtype='int64')
    _save_json(arch / 'layout.json', layout)
    _save_json(arch / 'complete.json', dict(
        complete=True, rows=n, tokens=tokens, nnz=nnz, layout_sha256=_sha(arch / 'layout.json'),
        products={str(arch / f): _sha(arch / f) for f in ('indptr.npy', 'indices_uint16.mmap', 'values_uint16.mmap',
                                                           'token_l2.npy')},
        scope='synthetic known-answer archive (synth_data.py)'))
    np.save(mdir / 'primary_bits.npy', primary); np.save(mdir / 'invalid_bits.npy', invalid)
    pop = np.array([int(b).bit_count() for b in primary], np.uint8)
    np.save(mdir / 'retained_regions.npy', pop); np.save(mdir / 'eligible.npy', pop >= 8)
    _save_json(mdir / 'complete.json', dict(complete=True, rows=n, eligible=int((pop >= 8).sum()),
                                            intact=int((pop == 64).sum()), E_cells=int(pop.sum()),
                                            invalid_cells=int(sum(int(b).bit_count() for b in invalid))))
    prior = []
    for j, p in enumerate(parts):
        f = cdir / f'{p["stem"]}.global_index.npy'
        np.save(f, np.arange(p['row_start'], p['row_end'], dtype=np.int64))
        st = f.stat()
        rec = dict(path=str(f.resolve()), bytes=st.st_size, mtime_ns=st.st_mtime_ns)
        if j not in [k % len(parts) for k in prior_absent]:
            rec['sha256'] = _sha(f)
        prior.append(dict(stem=p['stem'], shard=j, frames=p['row_end'] - p['row_start'], inputs={str(f): rec}))
    _save_json(root / 'prior_inventory.json', prior)
    syn = Synth(root=root, archive=arch, mask_dir=mdir, codes_dir=cdir, manifest=root / 'manifest.parquet',
                census=root / 'census.parquet', prior_inventory=root / 'prior_inventory.json', stems=stems,
                row_start=np.array(rs, np.int64), row_end=np.array(re_, np.int64), primary=primary, invalid=invalid,
                zero_code=zero, indptr=ptr, idx=ix, bits16=vb, l2=l2, rows=rows)
    if write_tables:
        write_manifest(syn); write_census(syn)
    return syn

# ------------------------------------------------------------------------------------------------ manifest and census
MANIFEST_COLUMNS = [
    ('image_id', 'str'), ('global_index', 'int64'), ('embedding_file', 'str'), ('file_index', 'int64'),
    ('row_index_in_file', 'int64'), ('norm_easting', 'float64'), ('norm_northing', 'float64'),
    ('lv95_easting', 'float64'), ('lv95_northing', 'float64'), ('source_dataset', 'str'), ('embedding_norm', 'float64'),
    ('is_zero_vector', 'bool'), ('is_low_norm', 'bool'), ('sample_key', 'str'), ('image_type', 'str'),
    ('image_uid', 'str'), ('source', 'str'), ('pano_id', 'str'), ('suffix', 'str'), ('is_ugc', 'bool'),
    ('capture_date', 'str'), ('lat', 'float64'), ('lon', 'float64'), ('license', 'str'), ('crop_version', 'int8'),
    ('fov', 'float64'), ('fov_variant', 'str'), ('resolve', 'str'), ('camera_type', 'object'),
    ('camera_make', 'object'), ('camera_model', 'object'), ('mapillary_image_id', 'object'),
    ('dup_group_size', 'Int64'), ('is_duplicate_coord', 'bool'), ('spatial_split', 'str')]
CENSUS_COLUMNS = [
    ('id', 'int64'), ('lon', 'float64'), ('lat', 'float64'), ('captured_at', 'int64'), ('sequence_id', 'string'),
    ('is_pano', 'bool'), ('foot', 'bool'), ('compass_angle', 'float32'), ('creator_id', 'int64'),
    ('organization_id', 'int64'), ('quality_score', 'float32'), ('tile_x', 'int32'), ('tile_y', 'int32'),
    ('lv95_e', 'float64'), ('lv95_n', 'float64'), ('inside_ch', 'bool'), ('dist_motorway_m', 'float64'),
    ('dist_major_m', 'float64'), ('dist_carroad_m', 'float64'), ('anyroad_class', 'str'), ('dist_anyroad_m', 'float64'),
    ('already_ingested', 'bool')]
SOURCE_DATASET = dict(google='corrected-google', flickr='corrected-flickrcore', seq='corrected-mapillary_sequence',
                      exp='expansion-mapillary_expansion')


def _lonlat(e, n):
    """Coarse planar approximation (diagnostic columns only)."""
    return 7.4386 + (e - 2600000.0) / 76600.0, 46.9511 + (n - 1200000.0) / 111200.0


def manifest_rows(syn):
    """One dict per archive row with the production manifest's columns (values patterned on its first rows)."""
    seq_counts = {}
    for r in syn.rows:
        if r['kind'] == 'seq':
            own = r['pair'][0] if r['role'] == 'img1' else r['pair'][1]
            seq_counts[own] = seq_counts.get(own, 0) + 1
    out = []
    for r in syn.rows:
        g, k = r['global_index'], r['kind']
        base = dict(image_id=f'{r["stem"]}_{r["local"]:06d}', global_index=g, embedding_file=f'{r["stem"]}.pt',
                    file_index=r['part'], row_index_in_file=r['local'], source_dataset=SOURCE_DATASET[k],
                    embedding_norm=1.0 + ((_mix(g, 3) % 2001) - 1000) * 2e-6, is_zero_vector=False, is_low_norm=False,
                    image_uid=hashlib.sha1(f'synthetic|{g}'.encode()).hexdigest(), camera_type=None, camera_make=None,
                    camera_model=None, mapillary_image_id=None, dup_group_size=None,
                    spatial_split=['dev', 'buffer', 'holdout'][g % 3])
        if k == 'google':
            e, nn = XY[r['pano']]
            base.update(sample_key=f'unified_{PANOS[r["pano"]]}_{r["suffix"]}', image_type='img1', source='google',
                        pano_id=PANOS[r['pano']], suffix=r['suffix'], is_ugc=False,
                        capture_date=dict(A='2024-10', B='2023-05', C='2019-07')[r['pano']],
                        license='proprietary-restricted', crop_version=2, fov=90.0, fov_variant='fov90',
                        resolve='id_match', is_duplicate_coord=True)
        elif k == 'flickr':
            e, nn = XY[r['photo']]
            base.update(sample_key='48871441933', image_type='img', source='flickr', pano_id='48871441933', suffix='',
                        is_ugc=True, capture_date='2019-08-09 13:15:39', license='All-Rights-Reserved', crop_version=0,
                        fov=np.nan, fov_variant='native', resolve='flickr_download', camera_type='flickr-fullframe',
                        is_duplicate_coord=False)
        elif k == 'seq':
            i1, i2 = r['pair']
            own = i1 if r['role'] == 'img1' else i2
            e, nn = XY[i1]                                  # the pair's second frame carries the first frame's coordinate
            base.update(sample_key=f'unified_{IDS[i1]}_{IDS[i2]}_seq', image_type=r['role'], source='mapillary_sequence',
                        pano_id=f'{IDS[i1]}_{IDS[i2]}', suffix='seq', is_ugc=True,
                        capture_date=str(1536250208000 + 1000 * 'abcde'.index(i1)), license='CC-BY-SA-4.0',
                        crop_version=3, fov=np.nan, fov_variant='native', resolve='native_lens_undistort',
                        camera_type='perspective', camera_make='GoPro', camera_model='HERO5 Black',
                        mapillary_image_id=str(IDS[own]), dup_group_size=seq_counts[own], is_duplicate_coord=True)
        else:
            f = r['frame']
            e, nn = XY[f]
            base.update(sample_key=str(IDS[f]), image_type='img', source='mapillary_expansion', pano_id=str(IDS[f]),
                        suffix='expansion', is_ugc=True, capture_date='2025-05-24T15:48:58.966000+00:00',
                        license='CC-BY-SA-4.0', crop_version=3, fov=np.nan, fov_variant='native',
                        resolve='native_verbatim', camera_type='perspective', camera_make='Apple',
                        camera_model='iPhone 13 Pro', mapillary_image_id=str(IDS[f]), is_duplicate_coord=False)
        if r.get('invalid'):                            # no patch data: zero CLS row (data_contracts.md B)
            base.update(is_zero_vector=True, embedding_norm=0.0)
        lon, lat = _lonlat(e, nn)
        base.update(lv95_easting=e, lv95_northing=nn, norm_easting=(e - 2660000.0) / 180000.0,
                    norm_northing=(nn - 1190000.0) / 180000.0, lon=lon, lat=lat)
        out.append(base)
    return out


def _frame(records, columns):
    import pandas as pd
    df = pd.DataFrame({c: [rec[c] for rec in records] for c, _ in columns})
    for c, t in columns:
        if t == 'object':
            df[c] = pd.Series([rec[c] for rec in records], dtype=object)
        else:
            df[c] = df[c].astype(t)
    return df


def write_manifest(syn, path=None):
    path = Path(path or syn.manifest)
    tmp = path.with_name(path.name + '.tmp')
    _frame(manifest_rows(syn), MANIFEST_COLUMNS).to_parquet(tmp, index=False)
    os.replace(tmp, path)
    return path


def census_rows(syn):
    """Census entries of the Mapillary frames (own positions; frame c lies 8.9 m from the coordinate its pair row carries)."""
    out = []
    for name in ('a', 'b', 'c', 'd', 'e'):
        e, n = XY[name]
        lon, lat = _lonlat(e, n)
        out.append(dict(id=IDS[name], lon=lon, lat=lat, captured_at=1536250208000 + 1000 * 'abcde'.index(name),
                        sequence_id='70y3bo6w48xy0gbi2z84a1' if name in 'abc' else '8kq2c1pd0x7m5v3s9r4t6u',
                        is_pano=False, foot=False, compass_angle=251.5 + 'abcde'.index(name),
                        creator_id=100562292188203 if name in 'abc' else 104000000000001, organization_id=-1,
                        quality_score=0.667, tile_x=8464, tile_y=5817, lv95_e=e, lv95_n=n, inside_ch=True,
                        dist_motorway_m=5473.9, dist_major_m=106.7, dist_carroad_m=3.3, anyroad_class='4m Strasse',
                        dist_anyroad_m=3.3, already_ingested=name in 'abc'))
    return out


def write_census(syn, path=None):
    path = Path(path or syn.census)
    tmp = path.with_name(path.name + '.tmp')
    _frame(census_rows(syn), CENSUS_COLUMNS).to_parquet(tmp, index=False)
    os.replace(tmp, path)
    return path


def views_frame(syn, rows=None):
    """A synthetic views table (schema.VIEW_COLUMNS + omega and the identity extras) for archive / moments tests.

    NOT the identity rules (identity.py owns them): every row with a usable cell is a view; capture = Google panorama,
    Mapillary frame id or Flickr photo; of two exports of one capture view slot only the lowest global_index is kept
    (here: frame b exported twice in the sequence cohort, frame c in the sequence and expansion cohorts); omega_i =
    1/(P |V_p|) over the kept views (spec §3).
    """
    import pandas as pd
    from .schema import SOURCE_CODE, popcount64
    usable = syn.usable_bits()
    seen, keep = {}, []
    for r in syn.rows:
        g = r['global_index']
        if int(usable[g]) == 0 or (rows is not None and g not in set(int(x) for x in rows)):
            continue
        k = r['kind']
        cap = (f'google:{PANOS[r["pano"]]}' if k == 'google' else f'flickr:{r["photo"]}' if k == 'flickr'
               else f'mapillary:{IDS[r["pair"][0] if r["role"] == "img1" else r["pair"][1]]}' if k == 'seq'
               else f'mapillary:{IDS[r["frame"]]}')
        slot = f'{r["suffix"]}|img1' if k == 'google' else 'image' if k == 'flickr' else 'frame'
        if (cap, slot) in seen:
            continue
        seen[(cap, slot)] = g
        src = dict(google='google', flickr='flickr', seq='mapillary_sequence', exp='mapillary_expansion')[k]
        xy = XY[r['pano']] if k == 'google' else XY[r['photo']] if k == 'flickr' else \
            XY[r['pair'][0]] if k == 'seq' else XY[r['frame']]
        keep.append(dict(global_index=g, capture_key=cap, source_code=SOURCE_CODE[src], capture_e=xy[0], capture_n=xy[1]))
    df = pd.DataFrame(keep)
    keys = sorted(df['capture_key'].unique())
    df['capture_id'] = df['capture_key'].map({k: i for i, k in enumerate(keys)}).astype(np.int64)
    df['group_id'] = df['capture_id']
    df['source_code'] = df['source_code'].astype(np.int8)
    df['usable_bits'] = usable[df['global_index'].to_numpy()].astype(np.uint64)
    df['n_usable'] = popcount64(df['usable_bits'].to_numpy(np.uint64)).astype(np.int8)
    nv = df.groupby('capture_id')['global_index'].transform('size').to_numpy()
    df['n_views_capture'] = nv.astype(np.int8)
    df['view_in_capture'] = df.groupby('capture_id').cumcount().astype(np.int8)
    df['capture_track'] = np.int8(0)
    df['s_eligible'] = df['n_usable'] >= 2
    df['s25_query_bits'] = np.uint64(0); df['s50_query_bits'] = np.uint64(0)
    df['dev_sample'] = True; df['half'] = np.int8(-1); df['identity_stratum'] = np.int8(0)
    df['omega'] = 1.0 / (len(keys) * nv)
    return df.drop(columns=['capture_key']).sort_values('global_index', kind='stable').reset_index(drop=True)
