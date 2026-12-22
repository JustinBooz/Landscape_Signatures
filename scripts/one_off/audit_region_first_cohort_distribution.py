#!/usr/bin/env python3
"""Independent all-row bitmask/eligibility oracle plus source distribution."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from summarize_full_corpus_region_evidence import source

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / 'graph_pipeline'
INDEX = GP / 'outputs_v2_7b/landscape_signal_index_20260923'
BASE = GP / 'outputs_v2_vitl_tunnel_filtered_20260924'
PART = BASE / 'full_corpus_region_evidence/part_index'
ARM = BASE / 'region_first_exterior_sensitivity'
OUT = ARM / 'cohort_audit'
SPEC = ROOT / 'v2/region_first_cohort_audit_20260924.md'
N, D = 16_576_564, 1024


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def popcount(bits):
    return np.unpackbits(np.ascontiguousarray(bits, dtype=np.uint64)
        .view(np.uint8).reshape(-1, 8), axis=1, bitorder='little').sum(1)


def battery():
    a = np.array([0, 1, np.uint64(1)<<np.uint64(63)], np.uint64)
    b = np.array([0, 1, 0], np.uint64)
    assert popcount(a).tolist() == [0, 1, 1]
    assert popcount(a | b).tolist() == [0, 1, 1]
    assert np.array_equal(64-popcount(a | b), [64, 63, 63])
    OUT.mkdir(exist_ok=True)
    (OUT / 'battery.json').write_text(json.dumps(dict(complete=True, checks=3,
        inputs={str(p): sha(p) for p in (SPEC, Path(__file__))}), indent=2)+'\n')
    print('region-first cohort audit battery PASS 3')


def main():
    r = json.loads((OUT / 'battery.json').read_text())
    assert r['complete'] and r['inputs'] == {
        str(p): sha(p) for p in (SPEC, Path(__file__))}
    done = json.loads((ARM / 'complete.json').read_text())
    assert done['complete'] and done['rows'] == N and done['shards'] == 2028
    assert json.loads((PART / 'complete.json').read_text())['complete']
    inventory = json.loads((INDEX / 'inventory.json').read_text())
    assert len(inventory) == 2028
    eligible = np.load(ARM / 'eligible.npy', mmap_mode='r')
    retained = np.load(ARM / 'retained_regions.npy', mmap_mode='r')
    baseline = np.memmap(BASE / 'iso_embeddings_normed.mmap',
                         dtype=np.float16, mode='r', shape=(N, D))
    counts = {}
    checked = explained_zero = 0
    for j, item in enumerate(inventory, 1):
        frame = pd.read_parquet(PART / 'parts' / (item['stem']+'.parquet'),
            columns=['global_index','valid_regions','capture_bits','tunnel_bits',
                     'tunnel_cells'])
        idx = frame.global_index.to_numpy(np.int64)
        assert len(idx) == item['frames'] and np.array_equal(idx,
            np.arange(idx[0], idx[0]+len(idx)))
        c = frame.capture_bits.to_numpy(np.uint64)
        t = frame.tunnel_bits.to_numpy(np.uint64)
        valid = frame.valid_regions.to_numpy() == 64
        kept = np.where(valid, 64-popcount(c | t), 0).astype(np.uint8)
        assert np.array_equal(np.asarray(retained[idx]), kept)
        candidate = valid & (frame.tunnel_cells.to_numpy() < 8) & (kept >= 48)
        actual = np.asarray(eligible[idx], bool)
        assert not np.any(actual & ~candidate)
        missed = np.flatnonzero(candidate & ~actual)
        if len(missed):
            assert not np.any(baseline[idx[missed]] != 0)
        explained_zero += len(missed)
        checked += len(idx)
        name = source(item['stem'])
        group = counts.setdefault(name, dict(total=0, valid=0, candidate=0,
            eligible=0, marked_eligible=0, intact_eligible=0,
            baseline_zero_exception=0, retained_cells=0))
        group['total'] += len(idx)
        group['valid'] += int(valid.sum())
        group['candidate'] += int(candidate.sum())
        group['eligible'] += int(actual.sum())
        group['marked_eligible'] += int((actual & ((c|t)!=0)).sum())
        group['intact_eligible'] += int((actual & ((c|t)==0)).sum())
        group['baseline_zero_exception'] += len(missed)
        group['retained_cells'] += int(kept[actual].sum(dtype=np.int64))
        if j % 100 == 0 or j == len(inventory):
            print('cohort audited', j, '/', len(inventory), flush=True)
    assert checked == N and sum(v['eligible'] for v in counts.values()) == done['eligible']
    assert sum(v['marked_eligible'] for v in counts.values()) == done['affected']
    for group in counts.values():
        group['eligible_given_valid'] = group['eligible']/group['valid']
        group['marked_given_eligible'] = group['marked_eligible']/group['eligible']
        group['mean_retained_regions'] = group['retained_cells']/group['eligible']
    OUT.mkdir(exist_ok=True)
    report = dict(complete=True, rows=checked, shards=len(inventory),
        eligible=done['eligible'], baseline_zero_exceptions=explained_zero,
        sources=counts, inputs={str(p): sha(p) for p in (
            SPEC, Path(__file__), ARM / 'complete.json',
            PART / 'complete.json', INDEX / 'inventory.json')},
        scope='All-row operational audit; no semantic exterior prevalence claim')
    target = OUT / 'complete.json'
    if target.exists():
        assert json.loads(target.read_text()) == report
    else:
        target.write_text(json.dumps(report, indent=2)+'\n')
    print('region-first cohort all-row audit PASS', done['eligible'], flush=True)


if __name__ == '__main__':
    import sys
    assert len(sys.argv) == 2 and sys.argv[1] in ('battery','run')
    {'battery': battery, 'run': main}[sys.argv[1]]()
