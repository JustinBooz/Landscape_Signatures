#!/usr/bin/env python
"""Capture-balanced all-atom geographic fields; atomic checkpoints by season.

Consumes the completed pooled response cache and independently frozen metadata.
No image/atom selection by response and no semantic classification occurs here.
"""
from pathlib import Path
import argparse
import fcntl
import hashlib
import json
import resource
import time
import numpy as np
import pandas as pd
from numba import njit
import replicate_atom_geography as R

ROOT = R.ROOT
META = ROOT / 'metadata'
POOL = ROOT.parent / 'pooled_region_responses'
OUT = ROOT / 'fields'
M = 32768
SEASONS = ['DJF', 'MAM', 'JJA', 'SON']


def verify_receipt(path):
    receipt = json.loads(Path(path).read_text())
    for r in receipt['outputs']:
        actual = R.identity(r['path'])
        assert actual['bytes'] == r['bytes'] and actual['sha256'] == r['sha256'], f'Output drift: {r["path"]}'
    return receipt


@njit(cache=True)
def add_responses(fields, indptr, indices, values, observed, local_group, weights):
    used = 0
    for i in range(len(local_group)):
        g = local_group[i]
        if g < 0:
            continue
        assert observed[i], 'Unobserved response entered field denominator'
        assert weights[i] > 0 and np.isfinite(weights[i])
        used += 1
        for j in range(indptr[i], indptr[i + 1]):
            assert indices[j] < fields.shape[1]
            assert np.isfinite(values[j]) and values[j] >= 0
            fields[g, indices[j]] += weights[i] * values[j]
    return used


def battery():
    tests = []
    def yes(name, value):
        assert value, name
        tests.append(name)
    # Two acquisitions: three photos of value 0, one photo of value 4.
    # Equal-acquisition mean is 2, not the image-weighted mean of 1.
    ip = np.array([0, 0, 0, 0, 1], np.int64)
    ix = np.array([0], np.uint16)
    val = np.array([4], np.float32)
    observed = np.ones(4, np.bool_)
    groups = np.zeros(4, np.int32)
    weights = np.array([1/6, 1/6, 1/6, .5])
    fields = np.zeros((1, 3), np.float64)
    used = add_responses(fields, ip, ix, val, observed, groups, weights)
    yes('valid zero photos enter capture-balanced denominator', used == 4 and fields[0, 0] == 2)
    yes('inactive atoms retained as observed zero', np.array_equal(fields[0, 1:], [0, 0]))
    separate = np.zeros((1, 3), np.float64)
    add_responses(separate, ip[:3], np.empty(0, np.uint16), np.empty(0, np.float32), observed[:2], groups[:2], weights[:2])
    add_responses(separate, ip[2:] - ip[2], ix, val, observed[2:], groups[2:], weights[2:])
    yes('shard boundary invariant', np.array_equal(fields, separate))
    missing = observed.copy(); missing[0] = False
    refused = False
    try:
        add_responses(np.zeros_like(fields), ip, ix, val, missing, groups, weights)
    except AssertionError:
        refused = True
    yes('missing response cannot silently become zero observation', refused)
    omitted = groups.copy(); omitted[0] = -1
    yes('out-of-scope missing response ignored', add_responses(np.zeros_like(fields), ip, ix, val, missing, omitted, weights) == 3)
    d = np.array([[0, 2, 0], [1, 0, 0], [0, 0, 3], [2, 1, 0]], np.float32)
    from scipy import sparse
    x = sparse.csr_matrix(d)
    g = np.array([0, 1, 0, 1], np.int32)
    w = np.array([.4, .3, .6, .7])
    out = np.zeros((2, 3), np.float64)
    add_responses(out, x.indptr, x.indices, x.data, observed, g, w)
    oracle = np.stack([(d[g == k] * w[g == k, None]).sum(0) for k in range(2)])
    yes('independent dense weighted oracle', np.allclose(out, oracle))
    result = {'status': 'PASS', 'checks': len(tests), 'tests': tests,
              'script': R.identity(__file__), 'registration': R.identity(R.SPEC),
              'scope': 'All-atom field accumulator numerics; no statistical or semantic certification.'}
    R.atomic_json(OUT / 'certificate.json', result)
    return result


def completed_pool():
    complete = json.loads((POOL / 'complete.json').read_text())
    assert complete['complete'] is True, 'Pooled corpus not complete'
    sr = complete['summary']
    assert R.identity(sr['path'])['sha256'] == sr['sha256']
    parts = []
    for path, expected in complete['receipts'].items():
        assert R.identity(path)['sha256'] == expected['sha256'], f'Pooling receipt drift: {path}'
        part = json.loads(Path(path).read_text())
        output = part['output']
        p = Path(output['path'])
        # Hash checked before consuming each contributing season/shard below.
        assert p.stat().st_size == output['bytes'] and p.stat().st_mtime_ns == output['mtime_ns']
        parts.append(part)
    assert len(parts) == 2028
    return complete, parts


def run(season_indices):
    OUT.mkdir(parents=True, exist_ok=True)
    # A live build must never be mistaken for a failed checkpoint and restarted.
    lock = (OUT / 'build.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    verify_receipt(META / 'complete.json')
    pooled, parts = completed_pool()
    certificate = battery()
    key = hashlib.sha256(json.dumps([R.identity(__file__), R.identity(R.SPEC),
        R.identity(META / 'complete.json'), R.identity(POOL / 'complete.json')], sort_keys=True).encode()).hexdigest()
    groups = pd.read_parquet(META / 'groups.parquet').sort_values('field_group')
    full_group = np.load(META / 'field_group.npy', mmap_mode='r')
    weight = np.load(META / 'frame_weight.npy', mmap_mode='r')
    expected_regions = np.load(META / 'valid_regions.npy', mmap_mode='r')
    assert len(full_group) == len(weight) == len(expected_regions)
    max_gid = int(groups.field_group.max())
    for s in season_indices:
        started = time.time()
        done = OUT / f'{SEASONS[s]}.complete.json'
        if done.exists():
            r = verify_receipt(done)
            assert r['key'] == key, 'Field generation changed; use a new output generation'
            print(json.dumps({'season': SEASONS[s], 'resumed': True}), flush=True)
            continue
        gs = groups[groups.season == s].reset_index(drop=True)
        lookup = np.full(max_gid + 1, -1, np.int32)
        lookup[gs.field_group.to_numpy()] = np.arange(len(gs), dtype=np.int32)
        # Memory-mapped, compact observed groups, one season at a time. A failed
        # season is recomputed; completed seasons remain atomic checkpoints.
        temporary = OUT / f'{SEASONS[s]}.incomplete.npy'
        fields = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.float64, shape=(len(gs), M))
        fields[:] = 0
        seen = np.zeros(len(full_group), np.bool_)
        mass = np.zeros(len(gs), np.float64)
        used = 0
        relevant_shards = 0
        for part in parts:
            p = Path(part['output']['path'])
            with np.load(p) as z:
                gi = z['global_index']
                assert np.all((gi >= 0) & (gi < len(full_group))) and len(np.unique(gi)) == len(gi)
                fg = full_group[gi]
                local = np.full(len(gi), -1, np.int32)
                eligible = fg >= 0
                local[eligible] = lookup[fg[eligible]]
                selected = local >= 0
                if not selected.any():
                    continue
                assert not seen[gi[selected]].any(), 'Native row duplicated across pooled shards'
                assert R.identity(p)['sha256'] == part['output']['sha256'], f'Pooled response corruption: {p}'
                observed = z['response_observed']
                assert np.array_equal(z['valid_regions'][selected], expected_regions[gi[selected]]), 'Validity denominator drift'
                assert np.array_equal(z['shape'], [len(gi), M])
                ip, ix, values = z['indptr'], z['indices'], z['data']
                assert len(ip) == len(gi) + 1 and ip[0] == 0 and ip[-1] == len(ix) == len(values)
                assert np.all(np.diff(ip) >= 0)
                w = weight[gi]
                used += add_responses(fields, ip, ix, values, observed, local, w)
                seen[gi[selected]] = True
                mass += np.bincount(local[selected], weights=w[selected], minlength=len(gs))
                relevant_shards += 1
            if relevant_shards % 25 == 0:
                R.atomic_json(OUT / 'progress.json', {'season': SEASONS[s], 'shards': relevant_shards,
                    'images': used, 'expected_images': int(gs.n_images.sum()), 'elapsed_seconds': time.time() - started})
                print(json.dumps({'season': SEASONS[s], 'shards': relevant_shards, 'images': used}), flush=True)
        assert used == int(gs.n_images.sum())
        assert np.allclose(mass, 1, atol=1e-9, rtol=0), 'Response weights do not sum to one'
        fields.flush()
        for begin in range(0, len(fields), 128):
            block = fields[begin:begin + 128]
            assert np.isfinite(block).all() and np.all(block >= 0)
        del fields
        target = OUT / f'{SEASONS[s]}.npy'
        temporary.replace(target)
        group_path = OUT / f'{SEASONS[s]}.groups.parquet'
        tmp_group = group_path.with_suffix('.tmp.parquet')
        gs.to_parquet(tmp_group, index=False)
        tmp_group.replace(group_path)
        record = {'key': key, 'season': SEASONS[s], 'images': used, 'observed_groups': len(gs),
                  'metadata_receipt': R.identity(META / 'complete.json'),
                  'pool_receipt': R.identity(POOL / 'complete.json'),
                  'registration': R.identity(R.SPEC), 'builder': R.identity(__file__),
                  'atoms': M, 'field_bytes': target.stat().st_size,
                  'max_weight_error': float(np.max(np.abs(mass - 1))),
                  'seconds': time.time() - started, 'peak_rss_gib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
                  'outputs': [R.identity(target), R.identity(group_path)]}
        R.atomic_json(done, record)
        print(json.dumps(record), flush=True)
    fcntl.flock(lock, fcntl.LOCK_UN)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['battery', 'run'])
    parser.add_argument('--seasons', nargs='+', choices=SEASONS, default=SEASONS)
    args = parser.parse_args()
    if args.stage == 'battery':
        cert = battery(); print(json.dumps({'status': cert['status'], 'checks': cert['checks']}))
    else:
        run([SEASONS.index(s) for s in args.seasons])
