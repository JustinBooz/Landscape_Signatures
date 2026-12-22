#!/usr/bin/env python3
"""Checkpointed 64-bit maps of high-mass capture/tunnel region evidence."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / 'graph_pipeline'
BASE = GP / 'outputs_v2_vitl_tunnel_filtered_20260924/full_corpus_region_evidence'
INDEX = GP / 'outputs_v2_7b/landscape_signal_index_20260923'
OUT = BASE / 'part_index'
SPEC = ROOT / 'v2/full_corpus_region_part_index_20260924.md'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    os.replace(tmp, path)


def bits(mask):
    assert mask.ndim == 2 and mask.shape[1] == 64
    return np.packbits(mask, axis=1, bitorder='little').copy().view('<u8').reshape(-1)


def extract(shares, valid):
    assert shares.ndim == 3 and shares.shape[1:] == (64, 5)
    assert valid.shape == shares.shape[:2]
    assert np.isfinite(shares[valid]).all()
    capture = valid & (shares[:, :, 1] >= np.float16(.25))
    tunnel = valid & (shares[:, :, 3] >= np.float16(.20))
    return pd.DataFrame(dict(
        valid_regions=valid.sum(axis=1).astype(np.uint8),
        capture_bits=bits(capture),
        tunnel_bits=bits(tunnel),
        capture_cells=capture.sum(axis=1).astype(np.uint8),
        tunnel_cells=tunnel.sum(axis=1).astype(np.uint8),
        capture_top=capture[:, :32].sum(axis=1).astype(np.uint8),
        capture_bottom=capture[:, 32:].sum(axis=1).astype(np.uint8),
        tunnel_top=tunnel[:, :32].sum(axis=1).astype(np.uint8),
        tunnel_bottom=tunnel[:, 32:].sum(axis=1).astype(np.uint8),
    ))


def battery():
    x = np.zeros((3, 64, 5), np.float16)
    v = np.ones((3, 64), bool)
    v[2] = False
    x[0, 0, 1] = .25
    x[0, 63, 3] = .20
    x[1, 31, 1] = np.nextafter(np.float16(.25), np.float16(0))
    x[1, 32, 3] = np.nextafter(np.float16(.20), np.float16(0))
    d = extract(x, v)
    assert d.capture_bits.tolist() == [1, 0, 0]
    assert d.tunnel_bits.tolist() == [1 << 63, 0, 0]
    assert d.capture_cells.tolist() == [1, 0, 0]
    assert d.tunnel_cells.tolist() == [1, 0, 0]
    assert d.capture_top.tolist() == [1, 0, 0]
    assert d.tunnel_bottom.tolist() == [1, 0, 0]
    assert d.valid_regions.tolist() == [64, 64, 0]
    OUT.mkdir(exist_ok=True)
    write_json(OUT / 'battery.json', dict(complete=True, checks=7,
        inputs={str(p): sha(p) for p in (SPEC, Path(__file__))}))
    print('battery PASS 7')


def run():
    cert = json.loads((OUT / 'battery.json').read_text())
    assert cert['complete']
    assert cert['inputs'] == {str(p): sha(p) for p in (SPEC, Path(__file__))}
    parent = json.loads((BASE / 'complete.json').read_text())
    assert parent['complete'] and parent['shards'] == 2028
    inventory = json.loads((INDEX / 'inventory.json').read_text())
    assert len(inventory) == 2028
    (OUT / 'parts').mkdir(exist_ok=True)
    totals = []
    for i, item in enumerate(inventory, 1):
        stem = item['stem']
        inp = BASE / 'parts' / f'{stem}.npz'
        target = OUT / 'parts' / f'{stem}.parquet'
        receipt = OUT / 'parts' / f'{stem}.done.json'
        key = [sha(SPEC), sha(Path(__file__)), inp.stat().st_size, inp.stat().st_mtime_ns]
        if receipt.exists():
            r = json.loads(receipt.read_text())
            assert r['key'] == key and target.exists() and sha(target) == r['output_sha256']
            totals.append(r)
            continue
        with np.load(inp, allow_pickle=False) as z:
            gi, shares, valid = z['global_index'], z['shares'], z['valid']
        assert len(gi) == item['frames'] and len(shares) == len(valid) == len(gi)
        d = extract(shares, valid)
        assert d.valid_regions.isin([0, 64]).all()
        assert ((d.capture_top + d.capture_bottom) == d.capture_cells).all()
        assert ((d.tunnel_top + d.tunnel_bottom) == d.tunnel_cells).all()
        assert (d.loc[d.valid_regions == 0, ['capture_bits', 'tunnel_bits']] == 0).all().all()
        d.insert(0, 'global_index', gi)
        tmp = target.with_suffix('.tmp.parquet')
        d.to_parquet(tmp, index=False, compression='zstd')
        os.replace(tmp, target)
        r = dict(key=key, stem=stem, frames=len(d),
            valid_frames=int((d.valid_regions == 64).sum()),
            valid_regions=int(d.valid_regions.sum()),
            capture_flagged_frames=int((d.capture_cells > 0).sum()),
            tunnel_flagged_frames=int((d.tunnel_cells > 0).sum()),
            tunnel_8plus_frames=int((d.tunnel_cells >= 8).sum()),
            output_sha256=sha(target))
        write_json(receipt, r)
        totals.append(r)
        if i % 100 == 0 or i == len(inventory):
            write_json(OUT / 'progress.json', dict(shards=i, total=2028,
                frames=sum(t['frames'] for t in totals)))
            print(f'{i}/2028 part-index shards', flush=True)
    assert len(totals) == 2028
    assert sum(t['frames'] for t in totals) == 16576564
    assert sum(t['valid_frames'] for t in totals) == 16496270
    assert sum(t['valid_regions'] for t in totals) == 1055761280
    report = dict(complete=True, shards=2028, frames=16576564,
        valid_frames=16496270, valid_regions=1055761280,
        capture_flagged_frames=sum(t['capture_flagged_frames'] for t in totals),
        tunnel_flagged_frames=sum(t['tunnel_flagged_frames'] for t in totals),
        tunnel_8plus_frames=sum(t['tunnel_8plus_frames'] for t in totals),
        inputs={str(p): sha(p) for p in (SPEC, Path(__file__), BASE / 'complete.json',
                                        INDEX / 'inventory.json')},
        scope='Per-part evidence lookup; thresholded atom shares, not a semantic exterior mask.')
    write_json(OUT / 'complete.json', report)
    print(json.dumps({k: report[k] for k in ('capture_flagged_frames',
        'tunnel_flagged_frames', 'tunnel_8plus_frames')}))


if __name__ == '__main__':
    import sys
    assert len(sys.argv) == 2 and sys.argv[1] in ('battery', 'run')
    battery() if sys.argv[1] == 'battery' else run()
