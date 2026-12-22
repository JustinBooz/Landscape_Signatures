#!/usr/bin/env python3
"""Refit three-family F3 with the UID-audited exterior-v1 ViT-L regional mean."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / 'graph_pipeline'
sys.path.insert(0, str(GP))
import s32_axis_discovery as S
from f3_landscape_anchor import save_receipt

PRIOR = GP / 'outputs_v2_vitl_iso/f3_landscape_anchor_20260924'
GEOM = GP / 'outputs_v2_vitl_exterior_v1_geometry'
OUT = GEOM / 'f3_exterior_v1_20260925'
SPEC = ROOT / 'v2/f3_exterior_v1_20260925.md'
D = 1024


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def battery():
    wanted = pd.Index(['a', 'c', 'e'])
    seen = np.full(3, -1, np.int64)
    for uids, start in [(['x', 'c'], 0), (['a', 'z', 'e'], 2)]:
        j = wanted.get_indexer(uids)
        good = j >= 0
        assert (seen[j[good]] < 0).all()
        seen[j[good]] = np.arange(start, start + len(uids))[good]
    assert seen.tolist() == [2, 1, 4]
    old = np.array([1, 1, 0], bool)
    present = seen >= 0
    nonzero = np.array([1, 0, 1], bool)
    assert (old & present & nonzero).tolist() == [True, False, False]
    OUT.mkdir(parents=True, exist_ok=True)
    save_receipt(OUT / 'battery.json', dict(complete=True, checks=4,
        inputs={str(p): sha(p) for p in [SPEC, Path(__file__)]}))
    print('region-masked F3 mapping battery PASS 4', flush=True)


def verify_prior():
    p = json.loads((PRIOR / 'prepared.json').read_text())
    a = json.loads((PRIOR / 'input_audit.json').read_text())
    assert p['complete'] and a['ok'] and a['prepared_sha256'] == sha(PRIOR / 'prepared.json')
    assert all(int(v['mismatches']) == 0 for v in a['uid_audit'].values())
    assert all(int(v) == 257 for v in a['embedding_rows_exact'].values())
    for name in ['alignment.parquet', 'eligible.npy', 'blocks.npy',
                 'aim_v2.npy', 'vjepa2_v2.npy']:
        assert sha(PRIOR / name) == p['products'][name], name
    return p


def prepare():
    assert S.marker_valid(), 's32 certificate stale'
    b = json.loads((OUT / 'battery.json').read_text())
    assert b['complete'] and b['inputs'] == {
        str(p): sha(p) for p in [SPEC, Path(__file__)]}
    old = verify_prior()
    source = json.loads((GEOM / 'complete.json').read_text())
    audit = json.loads((GEOM / 'audit.json').read_text())
    assert source['complete'] and audit['ok'] and source['rows'] == audit['rows']
    assert audit['full_uid_index_rows'] == source['rows']
    inputs = [Path(__file__), SPEC, PRIOR / 'prepared.json', PRIOR / 'input_audit.json',
              GEOM / 'complete.json', GEOM / 'audit.json', GEOM / 'manifest.parquet',
              GEOM / 'original_row.npy', PRIOR / 'alignment.parquet',
              PRIOR / 'eligible.npy', PRIOR / 'blocks.npy']
    source_shas = {str(p): sha(p) for p in inputs}
    if (OUT / 'prepared.json').exists():
        verify(source_shas)
        print('region-masked F3 prepared checkpoint verified', flush=True)
        return
    align = pd.read_parquet(PRIOR / 'alignment.parquet',
        columns=['image_uid', 'global_index_7b_v2', 'confident'])
    n = len(align)
    assert n == old['aligned'] and align.image_uid.is_unique and align.confident.all()
    wanted = pd.Index(align.image_uid.astype(str))
    compact = np.full(n, -1, np.int64)
    original_vitl = np.full(n, -1, np.int64)
    mf = pq.ParquetFile(GEOM / 'manifest.parquet')
    seen = 0
    for rg in range(mf.num_row_groups):
        t = mf.read_row_group(rg,
            columns=['image_uid', 'global_index', 'original_global_index']).to_pandas()
        idx = wanted.get_indexer(t.image_uid.astype(str))
        good = idx >= 0
        assert (compact[idx[good]] < 0).all(), 'duplicate exterior UID'
        compact[idx[good]] = t.global_index.to_numpy(np.int64)[good]
        original_vitl[idx[good]] = t.original_global_index.to_numpy(np.int64)[good]
        seen += int(good.sum())
        print('F3 exterior UID group', rg + 1, '/', mf.num_row_groups,
              'mapped', seen, flush=True)
    assert seen == int((compact >= 0).sum()) and seen > 0
    rowmap = np.load(GEOM / 'original_row.npy', mmap_mode='r')
    hit = compact >= 0
    assert np.array_equal(rowmap[compact[hit]], original_vitl[hit])
    # The old peer arrays retain the certified one-million-UID order.
    mm = np.memmap(GEOM / 'embeddings_normed.mmap', dtype=np.float16,
                   mode='r', shape=(source['rows'], D))
    dst = np.lib.format.open_memmap(OUT / 'vitl_exterior.npy', mode='w+',
                                    dtype=np.float32, shape=(n, D))
    dst[:] = 0
    valid_new = np.zeros(n, bool)
    present_idx = np.flatnonzero(hit)
    for start in range(0, len(present_idx), 8192):
        ix = present_idx[start:start + 8192]
        x = np.asarray(mm[compact[ix]], np.float32)
        dst[ix] = x
        valid_new[ix] = np.isfinite(x).all(1) & (np.linalg.norm(x, axis=1) > 0)
    dst.flush()
    sample = present_idx[np.unique(np.linspace(0, len(present_idx)-1, 257,
                                               dtype=np.int64))]
    assert len(sample) == 257
    assert np.array_equal(dst[sample].astype(np.float16), mm[compact[sample]])
    old_valid = np.load(PRIOR / 'eligible.npy').astype(bool)
    keep = old_valid & hit & valid_new
    assert len(keep) == n and 0 < keep.sum() <= old['eligible']
    np.save(OUT / 'eligible.npy', keep)
    pd.DataFrame(dict(image_uid=align.image_uid,
        global_index_7b_v2=align.global_index_7b_v2,
        global_index_vitl_exterior_v1_v2=compact,
        original_global_index_vitl_v2=original_vitl,
        eligible=keep)).to_parquet(OUT / 'uid_mapping.parquet', index=False)
    products = {p.name: sha(p) for p in [OUT / 'vitl_exterior.npy',
        OUT / 'eligible.npy', OUT / 'uid_mapping.parquet']}
    save_receipt(OUT / 'prepared.json', dict(complete=True, aligned=n,
        mapped=seen, eligible=int(keep.sum()), old_eligible=int(old_valid.sum()),
        old_eligible_unmapped=int((old_valid & ~hit).sum()),
        mapped_invalid_vector=int((hit & ~valid_new).sum()),
        vector_exact_samples=257, products=products, inputs=source_shas,
        prior_peer_products={k:old['products'][k] for k in ['aim_v2.npy','vjepa2_v2.npy']},
        peer_filtering='AIM and V-JEPA2 remain original scene embeddings'))
    print('region-masked F3 prepared', int(keep.sum()), 'eligible', flush=True)


def verify(expected_inputs=None):
    r = json.loads((OUT / 'prepared.json').read_text())
    assert r['complete'] and r['vector_exact_samples'] == 257
    if expected_inputs is not None: assert r['inputs'] == expected_inputs
    for p, h in r['inputs'].items(): assert sha(p) == h, p
    for name, h in r['products'].items(): assert sha(OUT / name) == h, name
    for name, h in r['prior_peer_products'].items():
        assert sha(PRIOR / name) == h, name
    return r


def derive():
    r = verify()
    assert S.marker_valid(), 's32 certificate stale'
    import s38_environment_axes as E
    cert = json.loads(Path(E.MARKER).read_text())
    assert cert.get('gpu_certified') and all(
        cert.get(k) == v for k, v in E.module_shas().items())
    E.S32_DEVICE = 'cuda'
    E.use_gpu_null(True)
    dest = OUT / 'fit'
    dest.mkdir(exist_ok=True)
    if (dest / 'complete.json').exists():
        d = json.loads((dest / 'complete.json').read_text())
        assert d['prepared_sha256'] == sha(OUT / 'prepared.json')
        for name,h in d['products'].items(): assert sha(dest / name) == h
        print('region-masked F3 fit checkpoint verified', flush=True)
        return
    keep = np.load(OUT / 'eligible.npy')
    blocks = np.load(PRIOR / 'blocks.npy')[keep]
    paths = [OUT / 'vitl_exterior.npy', PRIOR / 'aim_v2.npy',
             PRIOR / 'vjepa2_v2.npy']
    views = [np.load(p, mmap_mode='r')[keep] for p in paths]
    assert all(len(v) == r['eligible'] for v in views)
    k, axes, report = S.discover(views, blocks, ranks=(128,256,512),
        n_perm=100, cos_bar=.8, pair_floor=.3, seed=20260824,
        max_k=128, progress=True)
    for name,x,a in zip(['vitl_exterior_v1','aim_v2','vjepa2_v2'],views,axes):
        np.savez(dest / f'{name}_axes.npz', basis=a,
                 mean=x.mean(0,dtype=np.float64))
    report.update(frame='F3 exterior-v1 region-masked', anchor='ViT-L retained-cell mean',
        peers='unfiltered AIM/V-JEPA2', eligible=r['eligible'],
        mask_generation=str(GEOM / 'complete.json'),
        null_backend='certified s38 strict-fp32 GPU')
    save_receipt(dest / 'discovery_report.json', report)
    save_receipt(dest / 'complete.json', dict(complete=True,
        prepared_sha256=sha(OUT / 'prepared.json'),
        products={p.name:sha(p) for p in dest.iterdir()
                  if p.suffix in ['.npz','.json']}))
    print('region-masked F3 fit complete', flush=True)


if __name__ == '__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=['battery','prepare','verify','derive'])
    args=ap.parse_args()
    {'battery':battery,'prepare':prepare,'verify':verify,'derive':derive}[args.stage]()
