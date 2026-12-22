"""Known-answer tests of identity.py (inventory, partitions, load_views) on synthetic manifests, CPU only.

The small world covers: capture keys per source (exact integer ids above 2**53 and 2**63, leading zeros), view slots,
duplicate exports with and without support (R02), alternate renderings, mapillary_sequence pairs whose second frame
carries the first frame's coordinate (R07: own / census / pair anchor), a frame exported as a pair frame and as an
expansion row, census sequences and sample-pair edges (R04, R56), badge and creator never unioned (R57), group keys and
ids (R53), strata (R05), the panel override (R58), support codes and zero-code cells (R06), one-cell views, capture mass,
S query cells (R10), dev-sample nesting (R09), halves (R14), the R50 listing and the stream guard. The large world (20,000
singleton captures) checks the 70/10/10/10 capture-track shares; a 240-capture world checks the test-row guard after a
simulated claims freeze. Further: the dictionary binding, input re-checks after the inventory, the production spot-check,
the extended reading guard and non-finite token norms.
"""
from __future__ import annotations
import argparse
import dataclasses
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from explanatory_axes.multilevel import config as C, schema as S, store as ST, identity as I

ALL = (1 << 64) - 1
A, B, Cc, D, E, F, G, H, J, K = (9007199254740993, 466445944421922, 1000216952166809, 111, 222, 333, 444, 555, 666, 777)
P1, P2, P3 = 1702342156635423, 861086574750810, 2001
SEQ = {'s1': 'seq1', 's2': 'seq2', 's3': 'seq3', 's4': 'seq4'}


def _bits(cells):
    b = 0
    for c in cells:
        b |= 1 << c
    return b


def _row(stem, source, pano, suffix='', image_type='img', mid=None, date='2021-04-02 14:33:56', make=None, model=None,
         xy=(2600000.0, 1200000.0), dup=None, cells=range(64), zero=(), invalid=False, split='dev'):
    if source == 'mapillary_expansion':                                          # production: pano_id == image id
        mid, suffix = pano, 'expansion'
    return dict(stem=stem, source=source, pano_id=pano, suffix=suffix, image_type=image_type,
                mapillary_image_id=None if mid is None else str(mid), capture_date=date, camera_make=make,
                camera_model=model, lv95_easting=xy[0], lv95_northing=xy[1], dup_group_size=dup,
                retained=_bits(cells), zero=list(zero), invalid=invalid, spatial_split=split)


ATLAS_FILES = {'atlas_receipts': 'receipts.json', 'atlas_selection': 'selection.json', 'atlas_missing': 'missing.json'}


def write_world(root, rows, census, panel=(), audit=(), atlas=(), nested=()):
    """Manifest, census, mask bits, a flat-archive layout with token norms, the panel frames and the R50 sources (the
    mask audit's validation/selected.parquet; an atlas receipt list and a nested atlas selection, both keyed by
    original_global_index), as production lays them out (parts contiguous in row order; 64 tokens per row; token_l2 = 0
    marks a zero-code cell)."""
    root.mkdir(parents=True, exist_ok=True)
    arch, mask = root / 'archive', root / 'mask'
    arch.mkdir(exist_ok=True); mask.mkdir(exist_ok=True)
    n = len(rows)
    for i, r in enumerate(rows):
        r['global_index'] = i
        if r['source'] == 'mapillary_sequence':
            r['sample_key'] = f'unified_{r["pano_id"]}_seq'
        else:
            r['sample_key'] = r['pano_id']
    parts, stems = [], []
    for i, r in enumerate(rows):
        if not stems or stems[-1] != r['stem']:
            stems.append(r['stem']); parts.append(dict(stem=r['stem'], row_start=i, row_end=i + 1))
        else:
            parts[-1]['row_end'] = i + 1
    for p in parts:
        p.update(token_start=64 * p['row_start'], token_end=64 * p['row_end'], nnz_start=0, nnz_end=0)
    (arch / 'layout.json').write_text(json.dumps(dict(rows=n, tokens=64 * n, nnz=0, parts=parts)))
    (arch / 'complete.json').write_text(json.dumps(dict(complete=True, rows=n, layout_sha256=ST.sha(arch / 'layout.json'))))
    l2 = np.ones((n, 64), np.float32)
    prim, inval = np.zeros(n, np.uint64), np.zeros(n, np.uint64)
    for i, r in enumerate(rows):
        prim[i] = np.uint64(0 if r['invalid'] else r['retained'])
        if r['invalid']:
            inval[i] = np.uint64(ALL); l2[i] = 0
        for c in r['zero']:
            l2[i, c] = 0
    np.save(arch / 'token_l2.npy', l2.ravel())
    np.save(mask / 'primary_bits.npy', prim); np.save(mask / 'invalid_bits.npy', inval)
    cols = ['global_index', 'source', 'pano_id', 'suffix', 'image_type', 'sample_key', 'mapillary_image_id', 'capture_date',
            'camera_make', 'camera_model', 'lv95_easting', 'lv95_northing', 'dup_group_size', 'spatial_split']
    types = dict(global_index=pa.int64(), lv95_easting=pa.float64(), lv95_northing=pa.float64(), dup_group_size=pa.int64())
    man = pa.table({c: pa.array([r[c] for r in rows], types.get(c, pa.large_string())) for c in cols})
    pq.write_table(man, root / 'manifest.parquet', row_group_size=7)
    cen = pa.table(dict(id=pa.array([c[0] for c in census], pa.int64()), sequence_id=[c[1] for c in census],
                        creator_id=pa.array([c[2] for c in census], pa.int64()),
                        captured_at=pa.array([c[3] for c in census], pa.int64()),
                        lv95_e=[c[4][0] for c in census], lv95_n=[c[4][1] for c in census]))
    pq.write_table(cen, root / 'census.parquet', row_group_size=3)
    pr = [rows[i] for i in panel]
    pq.write_table(pa.table(dict(stem=[r['stem'] for r in pr], row=pa.array(
        [r['global_index'] - next(p['row_start'] for p in parts if p['stem'] == r['stem']) for r in pr], pa.int64()),
        global_row=pa.array([r['global_index'] for r in pr], pa.int64()))), root / 'frames.parquet')
    (mask / 'validation').mkdir(exist_ok=True)
    pq.write_table(pa.table(dict(global_index=pa.array(list(audit), pa.int64()))), mask / 'validation/selected.parquet')
    (root / 'atlas').mkdir(exist_ok=True)
    (root / 'atlas/receipts.json').write_text(json.dumps([dict(status='extracted', original_global_index=g) for g in atlas]))
    (root / 'atlas/selection.json').write_text(json.dumps(dict(complete=True, directions={
        str(k): [[dict(decile=1, original_global_index=g)]] for k, g in enumerate(nested)})))
    return dict(manifest=root / 'manifest.parquet', census=root / 'census.parquet', mask_dir=mask, archive=arch,
                panel_frames=root / 'frames.parquet', dictionary=root / 'no_dictionary')


def _gen(root, **kw):
    kw = dict(dict(row_parts=None, population_captures=None, dev_sample_captures=4), **kw)
    return C.Generation(name='mlaxes_test', smoke=True, out=root / 'out', fast=root / 'out/fast', cold=root / 'out/cold',
                        root_cap_bytes=1 << 30, **kw)


def _use_world(paths, monkeypatch):
    """Point config.INPUTS and the R50 atlas registry at a synthetic world."""
    for k, v in paths.items():
        monkeypatch.setitem(C.INPUTS, k, v)
    atlas = Path(paths['manifest']).parent / 'atlas'
    monkeypatch.setattr(I, 'ATLAS_PHOTOS', {k: (str(atlas / f), 'original_global_index') for k, f in ATLAS_FILES.items()})


def _run(tmp, paths, monkeypatch, partitions=True, **kw):
    _use_world(paths, monkeypatch)
    st = ST.Store(_gen(tmp, **kw))
    args = argparse.Namespace(spot_check=False)
    inv = I.run_inventory(st, args)
    part = I.run_partitions(st, args) if partitions else None
    return st, inv, part


def _non_fit_key(prefix, start=0):
    """First integer id whose singleton group 'g:<prefix><id>' does not hash into fit (for the panel override)."""
    i = start
    while I.track_of(ST.hkeys('capture-track', [f'g:{prefix}{i}']))[0] == I.FIT:
        i += 1
    return i


def small_world():
    panel_id = _non_fit_key('mapillary:', 10 ** 15)          # smaller key than P1 = 1702342156635423 in byte order
    g, ap, mp, mc = ('fov90__corrected-google-000000', 'fov_capped__corrected-apple-000000',
                     'fov90__corrected-mapillary_pano-000000', 'fov90__corrected-mapillary_pano_ch-000000')
    cm, fl, sq, ex = ('native__corrected-commonscore-000000', 'native__corrected-flickrcore-000000',
                      'native__corrected-mapillary_sequence-000000', 'native_corrected__expansion-mapillary_expansion-000000')
    xa, xb, xc, xd, xf, xj = (2611000.0, 1201000.0), (2611010.0, 1201002.0), (2611020.0, 1201004.0), \
        (2655000.0, 1150000.0), (2700000.0, 1250000.0), (2500000.0, 1100000.0)
    rows = [
        _row(g, 'google', 'GA-x_1', '0_180', 'img1', date='2024-10', cells=range(64)),                      # 0
        _row(g, 'google', 'GA-x_1', '90_270', 'img1', date='2024-10', cells=range(10, 50)),                 # 1
        _row(g, 'google', 'GA-x_1', '0_180', 'img2', date='2024-10', cells=[]),                             # 2 masked
        _row(g, 'google', 'GA-x_1', '90_270', 'img2', date='2024-10', cells=[37]),                          # 3 one cell
        _row(g, 'google', 'GB-y_2', '0_180', 'img1', date='2023-05', invalid=True),                          # 4 no data
        _row(g, 'google', 'GB-y_2', '90_270', 'img1', date='2023-05', cells=range(8, 64), zero=[9, 20]),    # 5 zero code
        _row(ap, 'apple', '015037131527627384842', 'face0_face2', 'img1', date='2020-09-01T09:45:31.402000+00:00',
             cells=range(0, 64, 2)),                                                                         # 6
        _row(ap, 'apple', '015037131527627384842', 'face1_face3', 'img1', date='2020-09-01T09:45:31.402000+00:00',
             cells=[3, 4], zero=[3, 4]),                                                                     # 7 all zero
        _row(mp, 'mapillary_pano', str(panel_id), '0_180', 'img1', date='1704117964125', cells=range(64)),  # 8 panel
        _row(mc, 'mapillary_pano_ch', str(P1), '0_180', 'img1', date='1538578678000', cells=range(30)),     # 9 seq s1
        _row(mc, 'mapillary_pano_ch', str(P2), '0_180', 'img1', date='1538578678000', cells=range(30)),     # 10 unmatched
        _row(cm, 'commons', '102921143', date='25 August 2014, 03:05:13 (UTC)', cells=range(64)),           # 11
        _row(fl, 'flickr', '0048871441933', date='2019-08-09 13:15:39', make='NIKON', model='D90'),         # 12
        _row(fl, 'flickr', '48872167297', date='2019-08-09 17:19:22', make='NIKON', model='D90'),           # 13 same badge
        _row(sq, 'mapillary_sequence', f'{A}_{B}', 'seq', 'img1', mid=A, date='1536250208000', xy=xa, dup=1),   # 14
        _row(sq, 'mapillary_sequence', f'{A}_{B}', 'seq', 'img2', mid=B, date='1536250208000', xy=xa, dup=2,
             cells=[]),                                                                                      # 15 masked
        _row(sq, 'mapillary_sequence', f'{B}_{Cc}', 'seq', 'img1', mid=B, date='1536250209000', xy=xb, dup=2,
             cells=range(20)),                                                                               # 16
        _row(sq, 'mapillary_sequence', f'{B}_{Cc}', 'seq', 'img2', mid=Cc, date='1536250209000', xy=xb, dup=1,
             cells=range(5, 15)),                                                                            # 17
        _row(sq, 'mapillary_sequence', f'{D}_{E}', 'seq', 'img1', mid=D, date='1536250210000', xy=xd, dup=3),  # 18 mismatch
        _row(sq, 'mapillary_sequence', f'{D}_{E}', 'seq', 'img2', mid=E, date='1536250210000', xy=xd, dup=1,
             cells=[2, 3]),                                                                                  # 19
        _row(sq, 'mapillary_sequence', f'{F}_{G}', 'seq', 'img1', mid=F, date='1536250211000', xy=xf, dup=1),  # 20
        _row(sq, 'mapillary_sequence', f'{F}_{G}', 'seq', 'img2', mid=G, date='1536250211000', xy=xf, dup=1),  # 21
        _row(sq, 'mapillary_sequence', f'{J}_{K}', 'seq', 'img1', mid=J, date='1536250212000', xy=xj, dup=1),  # 22
        _row(sq, 'mapillary_sequence', f'{J}_{K}', 'seq', 'img2', mid=K, date='1536250212000', xy=xj, dup=1),  # 23
        _row(ex, 'mapillary_expansion', str(H), date='2025-05-24T15:48:58.966000+00:00', xy=(2700100.0, 1250100.0)),  # 24
        _row(ex, 'mapillary_expansion', str(Cc), date='2025-05-24T15:48:58.966000+00:00', xy=xc, cells=[63]),  # 25
        _row('native__corrected-flickrcore-000001', 'flickr', '999', cells=[]),                            # 26 no support
    ]
    t0 = 1536250208000
    census = [(panel_id, SEQ['s1'], 7, 1704117964125, (2550000.0, 1110000.0)),
              (P1, SEQ['s1'], 7, 1538578678000, (2550100.0, 1110100.0)),
              (A, SEQ['s2'], 8, t0, xa), (B, SEQ['s2'], 8, t0 + 1000, (xb[0] + 0.2, xb[1])),
              (Cc, SEQ['s2'], 8, t0 + 2000, (xc[0] + 3.0, xc[1] + 4.0)),
              (F, SEQ['s3'], 9, t0, xf), (H, SEQ['s3'], 9, t0, (2700100.0, 1250100.0)),
              (J, SEQ['s4'], 10, t0, xj), (K, SEQ['s4'], 10, t0 + 1000, (xj[0] + 6.0, xj[1] + 8.0)),
              (5, 'unrelated', 11, t0, (2600000.0, 1200000.0))]
    return rows, census, [8], panel_id


AUDIT, ATLAS, NESTED = [8, 11, 24, 26, 999], [0, 12, 12, 3], [14, 25, 14]       # R50 lists of the small world


@pytest.fixture
def small(tmp_path, monkeypatch):
    rows, census, panel, panel_id = small_world()
    paths = write_world(tmp_path / 'w', rows, census, panel, audit=AUDIT, atlas=ATLAS, nested=NESTED)
    st, inv, part = _run(tmp_path, paths, monkeypatch)
    out = st.out
    return dict(st=st, inv=inv, part=part, panel_id=panel_id, paths=paths,
                rows=pq.read_table(out / 'rows.parquet').to_pandas(),
                caps=pq.read_table(out / 'captures_partition.parquet').to_pandas(),
                grps=pq.read_table(out / 'groups_partition.parquet').to_pandas(),
                views=pq.read_table(out / 'views.parquet').to_pandas())


def _cap(w, key):
    c = w['caps']
    return c[c['capture_key'] == key].iloc[0]

# ------------------------------------------------------------------------------------------------------------ tests
def test_capture_keys_byte_order_and_columns(small):
    caps, rows = small['caps'], small['rows']
    keys = caps['capture_key'].tolist()
    assert keys == sorted(keys, key=lambda s: s.encode())                       # capture_id = byte-order rank (R53)
    assert np.array_equal(caps['capture_id'].to_numpy(), np.arange(len(caps)))
    for k in ('google:GA-x_1', 'apple:15037131527627384842', f'mapillary:{A}', 'flickr:48871441933', 'commons:102921143',
              f'mapillary:{small["panel_id"]}', f'mapillary:{P1}'):
        assert k in keys, k
    assert f'mapillary:{A - 1}' not in keys                                     # 2**53+1 parsed exactly, never via float
    assert np.array_equal(rows['global_index'].to_numpy(), np.arange(len(rows)))  # position == global_index
    for c in S.ROW_COLUMNS:
        assert c in rows.columns, c
    for c in S.CAPTURE_COLUMNS:
        assert c in caps.columns, c
    for c in S.GROUP_COLUMNS:
        assert c in small['grps'].columns, c
    for c in list(S.VIEW_COLUMNS) + ['half', 'capture_e', 'capture_n', 'source_code', 'identity_stratum',
                                     'development_only']:
        assert c in small['views'].columns, c
    slots = rows.set_index('global_index')['view_slot']
    assert slots[0] == '0_180|img1' and slots[3] == '90_270|img2' and slots[14] == 'frame' and slots[12] == 'image'
    assert slots[6] == 'face0_face2|img1'


def test_support_codes_zero_code_and_one_cell(small):
    r = small['rows'].set_index('global_index')
    sc = S.SUPPORT_CODE
    assert r.loc[2, 'support_status'] == sc['fully_masked'] and r.loc[4, 'support_status'] == sc['no_patch_data']
    assert r.loc[7, 'support_status'] == sc['all_zero_code']
    assert int(r.loc[5, 'zero_code_bits']) == (1 << 9) | (1 << 20)
    assert int(r.loc[5, 'usable_bits']) == _bits(c for c in range(8, 64) if c not in (9, 20)) and r.loc[5, 'n_usable'] == 54
    assert r.loc[0, 'intact'] and not r.loc[1, 'intact'] and r.loc[3, 'n_usable'] == 1
    assert r.loc[3, 'legacy_ineligible'] and not r.loc[0, 'legacy_ineligible']
    assert small['inv']['support']['zero_code_cells'] == 4 and small['inv']['support']['zero_code_rows'] == 2
    v = small['views'].set_index('global_index')
    assert 3 in v.index and not v.loc[3, 's_eligible']                          # one-cell view: supported, no S task
    for gi in (2, 4, 7, 15):
        assert gi not in v.index                                                # unsupported rows are not views


def test_canonical_export_duplicates_and_alternate_renderings(small):
    r = small['rows'].set_index('global_index')
    # frame B: row 15 (img2 of A_B, fully masked) and row 16 (img1 of B_C, supported) -> canonical is row 16 (R02)
    assert r.loc[15, 'capture_id'] == r.loc[16, 'capture_id']
    assert r.loc[16, 'row_role'] == 0 and r.loc[15, 'row_role'] == 1
    assert r.loc[15, 'canonical_row'] == 16 and r.loc[15, 'n_exports'] == 2 and r.loc[15, 'export_rank'] == 0
    # frame C: pair img2 (row 17) and expansion (row 25), both supported -> lowest index 17 canonical
    assert r.loc[17, 'capture_id'] == r.loc[25, 'capture_id'] and r.loc[17, 'row_role'] == 0 and r.loc[25, 'row_role'] == 1
    dup = small['inv']['duplicate_exports']
    assert dup['R02_canonical_choice_matters'] == 1 and dup['slots_with_several_exports'] == 2
    assert dup['surplus_rows'] == 2 and dup['alternate_renderings_retained_bits_differ'] == 2
    # row 17's dup_group_size (1) counts sequence exports only; frame C also has an expansion export -> mismatch
    assert r.loc[18, 'dup_mismatch'] and r.loc[17, 'dup_mismatch'] and not r.loc[16, 'dup_mismatch']
    assert small['inv']['dup_group_size']['mismatches'] == 2
    cb = _cap(small, f'mapillary:{B}')
    assert cb['n_rows'] == 2 and cb['n_canonical_views'] == 1 and cb['n_supported_views'] == 1


def test_pairs_coordinates_and_census(small):
    kx = lambda x: _cap(small, f'mapillary:{x}')
    COORD = S.COORD_CODE
    a, b, c, e, k = kx(A), kx(B), kx(Cc), kx(E), kx(K)
    assert a['coord_basis'] == COORD['own_manifest'] and a['capture_e'] == 2611000.0
    # B: lowest row is the pair-second frame carrying A's coordinate; the own coordinate comes from its img1 row
    assert b['coord_basis'] == COORD['own_manifest'] and b['capture_e'] == 2611010.0 and b['raw_e'] == 2611000.0
    # C: own coordinate from its expansion export (a non-pair source), raw = B's coordinate carried by the pair row
    assert c['coord_basis'] == COORD['own_manifest'] and c['capture_e'] == 2611020.0 and c['raw_e'] == 2611010.0
    assert abs(c['coord_discrepancy_m'] - np.hypot(2611010.0 - 2611023.0, 1201002.0 - 1201008.0)) < 1e-9
    # K: matched pair-second frame -> census position; E: unmatched pair-second frame -> pair anchor
    assert k['coord_basis'] == COORD['census'] and k['capture_e'] == 2500006.0 and k['raw_e'] == 2500000.0
    assert abs(k['coord_discrepancy_m'] - 10.0) < 1e-9 and k['coord_version'] == 'coordfix_v1'
    assert e['coord_basis'] == COORD['pair_anchor'] and e['capture_e'] == 2655000.0 and np.isnan(e['census_e'])
    r = small['rows'].set_index('global_index')
    assert r.loc[14, 'pair_role'] == 1 and r.loc[15, 'pair_role'] == 2 and r.loc[24, 'pair_role'] == 0
    assert a['census_matched'] and a['sequence_id'] == SEQ['s2'] and a['creator_id'] == 8
    assert not e['census_matched'] and e['creator_id'] == -1 and pd.isna(e['sequence_id'])
    cs = small['inv']['census']
    assert cs['matched'] == 9 and cs['mapillary_captures'] == 13


def test_groups_strata_keys_and_badge(small):
    caps, grps = small['caps'], small['grps']
    gk = lambda key: grps.loc[_cap(small, key)['group_id'], 'group_key']
    ST_ = S.STRATUM_CODE
    # verified sequence via census s2; C joins through its sequence (and the B-C pair edge)
    assert gk(f'mapillary:{A}') == gk(f'mapillary:{B}') == gk(f'mapillary:{Cc}')
    assert gk(f'mapillary:{A}') == 'g:' + min(f'mapillary:{x}' for x in (A, B, Cc))
    assert _cap(small, f'mapillary:{A}')['identity_stratum'] == ST_['verified_sequence']
    # D-E: sample-pair edge only (R56) -> pair_only; F-G-H: s3 + pair, mixed match -> pair_only, mixed
    assert gk(f'mapillary:{D}') == gk(f'mapillary:{E}') and _cap(small, f'mapillary:{D}')['identity_stratum'] == ST_['pair_only']
    assert not _cap(small, f'mapillary:{D}')['mixed']
    assert gk(f'mapillary:{F}') == gk(f'mapillary:{G}') == gk(f'mapillary:{H}')
    fcap = _cap(small, f'mapillary:{G}')
    assert fcap['identity_stratum'] == ST_['pair_only'] and fcap['mixed']
    assert _cap(small, f'mapillary:{P2}')['identity_stratum'] == ST_['parent_only']
    assert _cap(small, 'google:GA-x_1')['identity_stratum'] == ST_['parent_only']
    assert _cap(small, 'flickr:48871441933')['identity_stratum'] == ST_['image_fallback']
    # the panorama sequence s1 spans two sources: one verified group
    assert gk(f'mapillary:{small["panel_id"]}') == gk(f'mapillary:{P1}')
    # badge (same day, same camera, same source) and creator are diagnostics only (R57)
    f1, f2 = _cap(small, 'flickr:48871441933'), _cap(small, 'flickr:48872167297')
    assert f1['badge_key'] == f2['badge_key'] != -1 and f1['group_id'] != f2['group_id']
    assert _cap(small, 'google:GA-x_1')['badge_key'] == -1                        # month resolution: no day, no badge
    # group ids = byte-order ranks of group keys; position == group_id
    gkeys = grps['group_key'].tolist()
    assert gkeys == sorted(gkeys, key=lambda s: s.encode()) and np.array_equal(grps['group_id'], np.arange(len(grps)))
    assert (grps['n_captures'].sum() == len(caps)) and small['inv']['sequences']['spanning_several_sources'] >= 1
    assert small['inv']['pairs']['sample_pair'] == 5 and small['inv']['pairs']['sample_key_mismatch'] == 0
    assert small['inv']['pairs']['pair_frame_id_mismatch'] == 0


def test_dates_and_seasons(small):
    r = small['rows'].set_index('global_index')
    dr = {s: i for i, s in enumerate(I.DATE_RESOLUTION)}
    assert r.loc[0, 'date_resolution'] == dr['month'] and r.loc[0, 'season'] == 3 and r.loc[0, 'year'] == 2024
    assert r.loc[11, 'date_resolution'] == dr['s'] and r.loc[11, 'season'] == 2 and r.loc[11, 'year'] == 2014
    assert r.loc[6, 'date_resolution'] == dr['ms'] and r.loc[6, 'season'] == 3
    assert r.loc[9, 'year'] == 2018 and r.loc[9, 'season'] == 3                 # epoch ms 1538578678000 = 2018-10-03
    c = _cap(small, f'mapillary:{A}')
    assert c['date_basis'] == 1 and c['year'] == 2018                            # census time for matched captures


def test_panel_override_and_partitions(small):
    caps, grps = small['caps'], small['grps']
    pk = f'mapillary:{small["panel_id"]}'
    pc_ = _cap(small, pk)
    g = grps.loc[pc_['group_id']]
    assert g['panel'] and g['track_hash'] != I.FIT and g['capture_track'] == I.FIT and g['development_only']
    for key in (pk, f'mapillary:{P1}'):                                        # every capture of the panel group
        c = _cap(small, key)
        assert c['panel'] and c['development_only'] and c['capture_track'] == I.FIT
    assert _cap(small, pk)['panel_photo'] and not _cap(small, f'mapillary:{P1}')['panel_photo']
    assert small['inv']['panel']['panel_groups'] == 1 and small['inv']['panel']['captures_in_panel_groups'] == 2
    # all captures follow their group; all views their capture
    assert (caps['capture_track'].to_numpy() == grps['capture_track'].to_numpy()[caps['group_id']]).all()
    v = small['views']
    assert (v['capture_track'].to_numpy() == caps['capture_track'].to_numpy()[v['capture_id']]).all()
    exp = I.track_of(ST.hkeys('capture-track', grps['group_key'].tolist()))
    assert np.array_equal(grps['track_hash'].to_numpy(), exp)
    nonpanel = ~grps['panel'].to_numpy()
    assert np.array_equal(grps['capture_track'].to_numpy()[nonpanel], exp[nonpanel])


def test_capture_mass_streams_and_guard(small, tmp_path):
    st = small['st']
    caps = small['caps']
    allv = pq.read_table(st.out / 'views.parquet').to_pandas()
    P = int(caps['capture_supported'].sum())
    assert allv['capture_id'].nunique() == P                                     # zero-support captures excluded from P
    z = _cap(small, 'flickr:999')                                                # ... but kept in every ledger
    assert not z['capture_supported'] and z['n_supported_views'] == 0 and z['capture_id'] not in set(allv['capture_id'])
    assert small['rows'].set_index('global_index').loc[26, 'support_status'] == S.SUPPORT_CODE['fully_masked']
    assert small['inv']['captures']['zero_support'] == 1 and small['inv']['captures']['supported_P'] == P
    for stream in ('fit', 'fitA', 'fitB', 'dev', 'selection', 'calibration'):
        df = I.load_views(st, stream)
        if len(df):
            assert abs(df['omega'].sum() - 1) < 1e-12, stream
            assert (df.groupby('capture_id')['omega'].sum() - 1 / df['capture_id'].nunique()).abs().max() < 1e-15
    # a duplicated export adds no mass: frame B has two manifest rows but one view of capture mass 1/P
    for key in (f'mapillary:{B}', f'mapillary:{Cc}'):
        cid = _cap(small, key)['capture_id']
        vb = allv[allv['capture_id'] == cid]
        assert len(vb) == 1 and vb['n_views_capture'].iloc[0] == 1 and _cap(small, key)['n_rows'] == 2
    ga = allv[allv['capture_id'] == _cap(small, 'google:GA-x_1')['capture_id']]
    assert len(ga) == 3 and (ga['n_views_capture'] == 3).all()                    # a masked view carries no mass
    assert sorted(ga['view_in_capture']) == [0, 1, 2]
    with pytest.raises(ST.StageRefused, match='explicit stage'):
        I.load_views(st, 'test')
    with pytest.raises(ST.StageRefused, match='explicit stage'):
        I.load_views(st, 'all')                                                  # test rows inside; claims not frozen
    with pytest.raises(ST.StageRefused, match='not opened'):
        I.load_views(st, 'test', stage='final_test', block='capture_track_test')  # block never opened


def test_s_query_bits_reference_and_nesting():
    rng = np.random.default_rng(0)
    gi = rng.choice(10 ** 7, 600, replace=False).astype(np.int64)
    usable = np.zeros(600, np.uint64)
    for i, n in enumerate(rng.integers(1, 65, 600)):
        usable[i] = np.uint64(_bits(rng.choice(64, n, replace=False).tolist()))
    usable[:3] = np.uint64(_bits([5])), np.uint64(_bits([1, 2])), np.uint64(ALL)
    elig, s25, s50 = I.s_query_bits(gi, usable, chunk=128)
    for i in range(600):
        cells = [c for c in range(64) if (int(usable[i]) >> c) & 1]
        n = len(cells)
        assert elig[i] == (n >= 2)
        if n < 2:
            assert s25[i] == 0 and s50[i] == 0
            continue
        h = ST.stream('s-task', np.array([64 * int(gi[i]) + c for c in cells], np.uint64))
        order = [cells[j] for j in sorted(range(n), key=lambda j: (int(h[j]), cells[j]))]
        q25, q50 = max(1, (n + 2) // 4), min(n - 1, max(1, (n + 1) // 2))
        assert int(s25[i]) == _bits(order[:q25]) and int(s50[i]) == _bits(order[:q50])
        assert int(s25[i]) & ~int(s50[i]) == 0 and int(s50[i]) & ~int(usable[i]) == 0 and int(s50[i]) != int(usable[i])
    n = I.popcount(usable).astype(int)
    assert (I.popcount(s25)[n == 64] == 16).all() and (I.popcount(s50)[n == 64] == 32).all()


def test_track_thresholds_exact():
    T = I.track_thresholds()
    assert int(T[0]) == -(-7 * 2 ** 64 // 10) and int(T[2]) == -(-9 * 2 ** 64 // 10)
    H = np.array([0, int(T[0]) - 1, int(T[0]), int(T[1]) - 1, int(T[1]), int(T[2]) - 1, int(T[2]), ALL], np.uint64)
    assert I.track_of(H).tolist() == [0, 0, 1, 1, 2, 2, 3, 3]


def test_population_restriction(tmp_path, monkeypatch):
    rows, census, panel, _ = small_world()
    paths = write_world(tmp_path / 'w', rows, census, panel)
    st, inv, part = _run(tmp_path, paths, monkeypatch, population_captures=5)
    caps = pq.read_table(st.out / 'captures_partition.parquet').to_pandas()
    views = pq.read_table(st.out / 'views.parquet').to_pandas()
    sup = caps[caps['capture_supported']]
    h = ST.hkeys('smoke-population', sup['capture_key'].tolist())
    want = set(sup['capture_id'].to_numpy()[np.lexsort((sup['capture_id'].to_numpy(), h))[:5]])
    assert set(caps.loc[caps['population'], 'capture_id']) == want and set(views['capture_id']) == want
    assert (caps.loc[~caps['population'], 'capture_track'] == -1).all()
    assert part['population']['captures'] == 5


@pytest.fixture(scope='module')
def large(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('large')
    mp = pytest.MonkeyPatch()
    rng = np.random.default_rng(1)
    rows = [_row(f'native__corrected-flickrcore-{i // 5000:06d}', 'flickr', str(10 ** 9 + i),
                 xy=(2480000.0 + rng.uniform(0, 350000), 1070000.0 + rng.uniform(0, 230000)),
                 cells=sorted(rng.choice(64, int(rng.integers(1, 65)), replace=False).tolist())) for i in range(20000)]
    paths = write_world(tmp / 'w', rows, [(1, 'x', 1, 1, (0.0, 0.0))])
    st, inv, part = _run(tmp, paths, mp, dev_sample_captures=1000)
    caps = pq.read_table(st.out / 'captures_partition.parquet').to_pandas()
    yield dict(st=st, inv=inv, part=part, caps=caps, paths=paths, tmp=tmp, mp=mp)
    mp.undo()


def test_partition_shares(large):
    sh = large['part']['tracks']['captures']
    for t, want in zip(S.CAPTURE_TRACK, (0.7, 0.1, 0.1, 0.1)):
        assert abs(sh[t]['share'] - want) < 0.015, (t, sh[t])
    caps = large['caps']
    assert (caps['identity_stratum'] == S.STRATUM_CODE['image_fallback']).all()


def test_dev_sample_ranks_and_nesting(large):
    caps = large['caps']
    cand = caps[(caps['capture_track'] == I.FIT) & caps['capture_supported']]
    h = ST.hkeys('dev-sample', cand['capture_key'].tolist())
    o = np.lexsort((cand['capture_id'].to_numpy(), h))
    assert np.array_equal(cand['dev_sample_rank'].to_numpy()[o], np.arange(len(cand)))
    assert (caps.loc[caps['capture_track'] != I.FIT, 'dev_sample_rank'] == -1).all()
    dev1 = set(caps.loc[caps['dev_sample'], 'capture_id'])
    assert len(dev1) == 1000
    # nested prefixes: a larger sample from the same order contains the smaller one
    st2 = ST.Store(_gen(large['tmp'] / 'g2', dev_sample_captures=1500))
    _use_world(large['paths'], large['mp'])
    I.run_inventory(st2, argparse.Namespace(spot_check=False))
    I.run_partitions(st2, argparse.Namespace(spot_check=False))
    c2 = pq.read_table(st2.out / 'captures_partition.parquet').to_pandas()
    dev2 = set(c2.loc[c2['dev_sample'], 'capture_id'])
    assert len(dev2) == 1500 and dev1 <= dev2


def _halves_group_disjoint(caps):
    g = caps.groupby('group_id')['half'].nunique()
    assert (g == 1).all()                                                        # one half per group
    fit = caps['capture_track'] == I.FIT
    assert (caps.loc[~fit, 'half'] == S.NO_HALF).all() and caps.loc[fit, 'half'].isin([0, 1]).all()


def test_halves_group_disjoint_small(small):
    _halves_group_disjoint(small['caps'])


def test_halves_group_disjoint_and_footprints(large):
    _use_world(large['paths'], large['mp'])                                      # receipts bind the world's INPUTS
    _halves_group_disjoint(large['caps'])
    caps = large['caps']
    fit = caps[caps['capture_track'] == I.FIT]
    bx, by = np.floor(fit['capture_e'] / 10000).astype(int), np.floor(fit['capture_n'] / 10000).astype(int)
    exp = [ST.hkey('half', f'{x}_{y}') & 1 for x, y in zip(bx, by)]              # singleton groups: own block
    assert np.array_equal(fit['half'].to_numpy(), exp)
    fp = pq.read_table(large['st'].out / 'footprints.parquet').to_pandas()
    v = I.load_views(large['st'], 'fit')
    part = v[v['n_usable'] < 64]
    assert fp['n_views'].sum() == len(part) and abs(fp['fit_mass'].sum() - part['omega'].sum()) < 1e-12
    assert fp.groupby(['source_code', 'usable_bits']).ngroups == len(fp)
    assert ((I.band_of(fp['n_cells']) - 1) == fp['cell_stratum']).all()


def test_weight_shares_formula():
    n = np.array([1, 64, 64, 4]); vp = np.array([1, 2, 2, 1]); P = 3
    w = I.weight_shares(n, vp, P)
    om = 1 / (P * vp)
    assert abs(w['capture_mass']['1'] - om[0] / om.sum()) < 1e-15
    lam = 0.01
    g = (64 / n) * lam / (1 + (64 / n) * lam)
    assert abs(w['profiled'][repr(lam)]['1-7'] - (om * g)[[0, 3]].sum() / (om * g).sum()) < 1e-15
    g1, g64 = 64 * lam / (1 + 64 * lam), lam / (1 + lam)                         # review §3: .390244 and .009901
    assert round(g1, 6) == 0.390244 and round(g64, 6) == 0.009901 and round(w['g_ratio_1_vs_64'][repr(lam)], 2) == 39.41
    assert abs(w['g_ratio_1_vs_64'][repr(lam)] - g1 / g64) < 1e-12


def test_receipts_verify(small):
    st = small['st']
    assert st.verify('inventory') and st.verify('partitions')
    r = st.read_receipt('partitions')
    assert r['split_sha256'] == small['part']['split_sha256'] and len(r['split_sha256']) == 64
    ins = json.loads((st.out / 'inputs.json').read_text())
    assert ins['archive_layout']['sha256'] and 'sha256' in ins['manifest'] and 'parse_ids_module' in ins
    assert ins['dictionary_location']['params'] == 'absent'                       # smoke world: no dictionary, recorded
    assert 'other_panels.parquet' in ' '.join(r['products'])


def test_reading_guard_and_stale_views(small, monkeypatch):
    st = small['st']
    with open(st.out / 'views.parquet', 'ab') as f:                              # a changed partition product
        f.write(b'x')
    with pytest.raises(ST.StageRefused):
        I.load_views(st, 'fit')
    r10 = dict(C.READINGS['R10_S_task'], value=dict(C.READINGS['R10_S_task']['value'], withheld='round(.25n)'))
    monkeypatch.setitem(C.READINGS, 'R10_S_task', r10)
    with pytest.raises(ST.StageRefused):
        I.run_partitions(st, argparse.Namespace(spot_check=False))


def test_other_panels_listed(small):
    """R50: the audit and atlas photographs are listed with capture, group and track; nothing is reassigned."""
    st = small['st']
    op = pq.read_table(st.out / 'other_panels.parquet').to_pandas()
    rows = small['rows'].set_index('global_index')
    caps = small['caps'].set_index('capture_id')
    want = {'mask_audit_80': sorted(set(AUDIT)), 'atlas_receipts': sorted(set(ATLAS)), 'atlas_selection': sorted(set(NESTED))}
    for name, gis in want.items():
        d = op[op['panel'] == name].sort_values('global_index')
        assert d['global_index'].tolist() == gis, name
        for _, r in d.iterrows():
            gi = int(r['global_index'])
            assert r['present'] == (gi in rows.index)
            if not r['present']:
                assert r['capture_id'] == -1 and r['group_id'] == -1 and r['capture_track'] == -1
                continue
            cid = int(rows.loc[gi, 'capture_id'])
            assert r['capture_id'] == cid and r['group_id'] == caps.loc[cid, 'group_id']
            assert r['capture_track'] == caps.loc[cid, 'capture_track'] and r['in_population']
            assert r['development_only'] == bool(caps.loc[cid, 'panel'])            # only through a 512-panel group
    a = op[op['panel'] == 'mask_audit_80'].set_index('global_index')
    assert a.loc[8, 'development_only'] and not a.loc[11, 'development_only'] and not a.loc[999, 'present']
    sel = op[op['panel'] == 'atlas_selection'].set_index('global_index')
    assert sel.loc[25, 'capture_id'] == rows.loc[17, 'capture_id']                 # a duplicate export maps to its capture
    summ = json.loads((st.out / 'partitions_summary.json').read_text())['other_panels']
    assert summ['atlas_missing']['status'] == 'absent' and 'atlas_missing' not in set(op['panel'])
    s = summ['mask_audit_80']
    assert (s['entries'], s['photographs'], s['present'], s['absent']) == (5, 5, 4, 1)
    assert sum(s['photographs_by_track'].values()) == s['in_population'] == 4 and s['development_only'] == 1
    assert (summ['atlas_receipts']['entries'], summ['atlas_receipts']['photographs']) == (4, 3)
    assert (summ['atlas_selection']['entries'], summ['atlas_selection']['photographs']) == (3, 2)
    assert summ['atlas_receipts']['source']['sha256'] == ST.sha(Path(I.ATLAS_PHOTOS['atlas_receipts'][0]))


def _singleton_world(root, n=240):
    rng = np.random.default_rng(3)
    rows = [_row(f'native__corrected-flickrcore-{i // 120:06d}', 'flickr', str(10 ** 6 + i),
                 xy=(2480000.0 + rng.uniform(0, 350000), 1070000.0 + rng.uniform(0, 230000)),
                 cells=sorted(rng.choice(64, int(rng.integers(1, 65)), replace=False).tolist())) for i in range(n)]
    return write_world(root, rows, [(1, 'x', 1, 1, (0.0, 0.0))])


def test_test_rows_guard_after_claims_freeze(tmp_path, monkeypatch):
    """Contract Verification / R16 / R42: test rows ('test', and 'all' which holds them) only for final_test and later
    stages, through opened confirmation blocks under the current claims freeze; a planted leak through 'all' before the
    capture-track test block is opened, or by an earlier stage, is refused."""
    st, _, _ = _run(tmp_path, _singleton_world(tmp_path / 'w'), monkeypatch, dev_sample_captures=16)
    views = pq.read_table(st.out / 'views.parquet').to_pandas()
    ntest = int((views['capture_track'] == I.TEST).sum())
    assert ntest > 0
    not_opened, early, no_stage = 'not opened', 'may not read test rows', 'explicit stage'
    with pytest.raises(ST.StageRefused, match=not_opened):
        I.load_views(st, 'all', stage='corpus_score')                            # before the claims freeze
    with pytest.raises(ST.StageRefused, match='closed until the claims freeze'):
        st.open_test_block('capture_track_test', 'final_test')
    from explanatory_axes.multilevel.checks import plant_upstream
    plant_upstream(st, 'production_fit')                                          # the receipt chain the freeze verifies
    st.write_receipt('production_fit', [], extra=dict(claims_freeze_sha256='f' * 64))
    for kw, why in ((dict(), no_stage), (dict(stage='calibrate'), early), (dict(stage='check'), early),
                    (dict(stage='calibrate', block='capture_track_test'), early), (dict(stage='corpus_score'), not_opened),
                    (dict(stage='final_test'), not_opened)):
        with pytest.raises(ST.StageRefused, match=why):
            I.load_views(st, 'all', **kw)                                        # frozen, but no block opened
    with pytest.raises(ST.StageRefused, match=not_opened):
        I.load_views(st, 'test', stage='final_test', block='capture_track_test')
    st.open_test_block('capture_track_test', 'final_test')
    t = I.load_views(st, 'test', stage='final_test', block='capture_track_test')
    assert len(t) == ntest and (t['capture_track'] == I.TEST).all() and abs(t['omega'].sum() - 1) < 1e-12
    for stream, kw, why in (('all', dict(), no_stage), ('all', dict(stage='calibrate'), early),
                            ('all', dict(stage='select'), early),
                            ('test', dict(stage='calibrate', block='capture_track_test'), early),
                            ('test', dict(block='capture_track_test'), no_stage),
                            ('test', dict(stage='final_test'), 'opened confirmation block'),
                            ('all', dict(stage='characterize', block='language'), not_opened)):
        with pytest.raises(ST.StageRefused, match=why):
            I.load_views(st, stream, **kw)                                       # earlier stage / no stage / block unopened
    a = I.load_views(st, 'all', stage='corpus_score')
    assert len(a) == len(views) and abs(a['omega'].sum() - 1) < 1e-12 and (a['capture_track'] == I.TEST).sum() == ntest
    st.write_receipt('production_fit', [], extra=dict(claims_freeze_sha256='e' * 64))   # a new claims freeze
    for stream, kw in (('test', dict(stage='final_test', block='capture_track_test')), ('all', dict(stage='corpus_score'))):
        with pytest.raises(ST.StageRefused, match='another claims freeze'):
            I.load_views(st, stream, **kw)
    with pytest.raises(ST.StageRefused, match='already read'):
        st.open_test_block('capture_track_test', 'final_test')                   # read once


def _fake_dictionary(root):
    d = root / 'dict'
    (d / 'codes_real').mkdir(parents=True)
    (d / 'params.pt').write_bytes(np.random.default_rng(0).bytes(1 << 16))
    (d / 'summary.json').write_text('{"k": 64}')
    (d / 'score_meta.json').write_text('{"rows": 27}')
    os.symlink(d / 'codes_real', d / 'codes')
    return d


def test_dictionary_bound_and_cross_checked(tmp_path, monkeypatch):
    """Contract inventory row: "receipts of archive, mask, dictionary bound"."""
    rows, census, panel, _ = small_world()
    paths = write_world(tmp_path / 'w', rows, census, panel)
    d = _fake_dictionary(tmp_path)
    ref = tmp_path / 'contract.json'
    ref.write_text(json.dumps(dict(decoder_sha256=ST.sha(d / 'params.pt'))))
    monkeypatch.setattr(I, 'DICTIONARY_REFERENCE', ref)
    st, inv, _ = _run(tmp_path, dict(paths, dictionary=d), monkeypatch)
    ins = json.loads((st.out / 'inputs.json').read_text())
    assert ins['dictionary_params']['sha256'] == ST.sha(d / 'params.pt') and ins['dictionary_reference']['match']
    assert ins['dictionary_summary']['sha256'] == ST.sha(d / 'summary.json') and 'dictionary_score_meta' in ins
    assert ins['dictionary_location']['codes_resolved'] == os.path.realpath(d / 'codes_real')
    assert st.read_receipt('inventory')['extra']['dictionary_reference_match'] is True
    assert inv['dictionary']['dictionary_reference']['match']
    prod = dataclasses.replace(st.gen, smoke=False)
    assert I.dictionary_identity(prod)['dictionary_reference']['match']
    ref.write_text(json.dumps(dict(decoder_sha256='0' * 64)))                    # not the registered decoder
    with pytest.raises(ST.StageRefused, match='decoder_sha256'):
        I.dictionary_identity(prod)
    assert I.dictionary_identity(st.gen)['dictionary_reference']['match'] is False   # smoke: recorded
    os.remove(d / 'codes'); os.symlink(tmp_path, d / 'codes')                     # retargeted codes symlink
    with pytest.raises(ST.StageRefused, match='dictionary_location'):
        I.load_views(st, 'fit')
    os.remove(d / 'codes'); os.symlink(d / 'codes_real', d / 'codes')
    assert len(I.load_views(st, 'fit'))
    (d / 'params.pt').write_bytes(b'another dictionary')                         # changed after the inventory
    with pytest.raises(ST.StageRefused, match='dictionary_params'):
        I.load_views(st, 'fit')
    monkeypatch.setitem(C.INPUTS, 'dictionary', tmp_path / 'absent')
    with pytest.raises(ST.StageRefused, match='dictionary params absent'):
        I.dictionary_identity(prod)
    assert I.dictionary_identity(st.gen)['dictionary_location']['params'] == 'absent'


def test_inputs_rechecked_after_inventory(small):
    st, paths = small['st'], small['paths']
    assert {'manifest', 'census', 'primary_bits', 'archive_layout', 'archive_token_l2'} <= set(I.inputs_unchanged(st))
    f = Path(paths['mask_dir']) / 'primary_bits.npy'
    s = os.stat(f)
    os.utime(f, ns=(s.st_atime_ns, s.st_mtime_ns + 10 ** 9))                    # touched, same bytes: still valid
    assert len(I.load_views(st, 'fit'))
    b = np.load(f)
    b[0] ^= np.uint64(1)
    np.save(f, b)                                                                # mask bits changed after the inventory
    with pytest.raises(ST.StageRefused, match='primary_bits'):
        I.load_views(st, 'fit')
    with pytest.raises(ST.StageRefused, match='primary_bits'):
        I.run_partitions(st, argparse.Namespace(spot_check=False))
    assert len(I.load_views(st, 'fit', verify=False))                            # explicit opt-out only


def test_spot_check_required_in_production(tmp_path, monkeypatch):
    rows, census, panel, _ = small_world()
    _use_world(write_world(tmp_path / 'w', rows, census, panel), monkeypatch)
    pgen = C.Generation(name='mlaxes_test', smoke=False, out=tmp_path / 'p', fast=tmp_path / 'p/fast',
                        cold=tmp_path / 'p/cold', root_cap_bytes=1 << 30)
    pst = ST.Store(pgen)
    with pytest.raises(ST.StageRefused, match='spot-check may be disabled only'):
        I.run_inventory(pst, argparse.Namespace(spot_check=False))
    assert not (pst.out / 'rows.parquet').exists()
    monkeypatch.setattr(I, '_archive', lambda: (_ for _ in ()).throw(ImportError('archive absent')))
    with pytest.raises(ST.StageRefused, match='required in production'):
        I._spot_check(pgen)
    assert I._spot_check(_gen(tmp_path / 's'))['status'] == 'skipped'           # smoke: recorded
    monkeypatch.setattr(pst, 'verify', lambda stage, **k: dict(extra=dict(spot_check='disabled')))
    with pytest.raises(ST.StageRefused, match='spot-check ran'):
        I.run_partitions(pst, argparse.Namespace())


def test_reading_guard_covers_every_implemented_reading(small, monkeypatch):
    st, args = small['st'], argparse.Namespace(spot_check=False)
    changes = [('R01_capture_key', dict(C.READINGS['R01_capture_key']['value'], flickr='image:{pano_id}')),
               ('R06_support', dict(C.READINGS['R06_support']['value'], s_min_cells=3)),
               ('R50_other_panels', 'forced to development'), ('R51_hashing', dict(H='sha1')),
               ('R53_group_key', 'algorithm root'), ('R54_zero_code', 'masked'), ('R56_sample_pair_edge', 'omitted'),
               ('R57_badge_creator', 'in the union'), ('R58_panel_groups', 'panel captures only')]
    for key, value in changes:
        old = C.READINGS[key]
        monkeypatch.setitem(C.READINGS, key, dict(old, value=value))
        for run in (I.run_inventory, I.run_partitions):
            with pytest.raises(ST.StageRefused, match=key):
                run(st, args)
        monkeypatch.setitem(C.READINGS, key, old)
    for key, value in (('S_withheld_fraction', 0.3), ('S_robustness_fraction', 0.4), ('zero_code_tokens', 'masked')):
        old = C.CONTRACT[key]
        monkeypatch.setitem(C.CONTRACT, key, dict(old, value=value))
        with pytest.raises(ST.StageRefused, match=key):
            I.run_partitions(st, args)
        monkeypatch.setitem(C.CONTRACT, key, old)
    with pytest.raises(ST.StageRefused, match='development sample'):
        I.check_readings(dataclasses.replace(st.gen, smoke=False))               # 4 != 65,536 in production
    # the dependence protocol recorded while R14 is still provisional: no silent re-run on the provisional halves
    monkeypatch.setitem(C.PENDING, 'geographic_holdout_dependence',
                        dict(C.PENDING['geographic_holdout_dependence'], value=dict(kind='recorded')))
    with pytest.raises(ST.StageRefused, match='R14'):
        I.run_partitions(st, args)
    assert len(I.load_views(st, 'fit'))                                          # the existing receipt stays valid
    monkeypatch.setitem(C.READINGS, 'R14_halves', dict(C.READINGS['R14_halves'], status='adopted'))
    assert I.run_partitions(st, args)['halves']['status'] == 'adopted'


def test_nonfinite_token_l2(tmp_path, monkeypatch):
    rows, census, panel, _ = small_world()
    paths = write_world(tmp_path / 'w', rows, census, panel)
    f = paths['archive'] / 'token_l2.npy'
    l2 = np.load(f).reshape(-1, 64)
    l2[1, 0] = np.nan                                                            # row 1 retains cells 10-49 only
    np.save(f, l2.ravel())
    _, inv, _ = _run(tmp_path / 'a', paths, monkeypatch, partitions=False)
    assert inv['support']['token_l2_nonfinite'] == 1 and inv['support']['token_l2_nonfinite_retained'] == 0
    l2[1, 20] = np.inf                                                           # a retained cell
    np.save(f, l2.ravel())
    with pytest.raises(ST.StageRefused, match='non-finite'):
        _run(tmp_path / 'b', paths, monkeypatch, partitions=False)
