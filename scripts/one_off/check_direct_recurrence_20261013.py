#!/usr/bin/env python3
"""Independent bounded checks for the direct analogue-distance instrument."""
from __future__ import annotations
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
import direct_recurrence_20261013 as producer


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def splitmix(value):
    mask = (1 << 64) - 1
    z = (int(value) + 0x9e3779b97f4a7c15) & mask
    z = ((z ^ (z >> 30)) * 0xbf58476d1ce4e5b9) & mask
    z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & mask
    return z ^ (z >> 31)


def eligible(q, r, variant, radius):
    if int(q.capture_id) == int(r.capture_id):
        return False
    if q.group_id >= 0 and r.group_id >= 0 and q.group_id == r.group_id:
        return False
    if np.hypot(q.capture_e-r.capture_e, q.capture_n-r.capture_n) < radius:
        return False
    families = {0: 0, 1: 1, 2: 1, 3: 2, 4: 3, 5: 4, 6: 1, 7: 1}
    key = int(r.group_id) if r.group_id >= 0 else -int(r.capture_id)-1
    h = splitmix(key)
    return {'all': True,
            'different_family': families[int(q.source_code)] != families[int(r.source_code)],
            'verified_reference': bool(r.independent_support_eligible),
            'fit_track': r.capture_track == 0,
            'half0': h % 2 == 0,
            'half1': h % 2 == 1,
            'quarter0': h % 4 == 0}[variant]


def brute(qx, qm, x, meta, radii):
    distances = cdist(np.asarray(qx, dtype=np.float64), np.asarray(x, dtype=np.float64), 'sqeuclidean')
    shape = (len(qm), len(producer.VARIANTS), len(radii))
    out = np.full(shape, np.inf)
    ids = np.full(shape, -1, dtype=np.int64)
    counts = np.zeros(shape, dtype=np.int64)
    for qi, q in enumerate(qm.itertuples(index=False)):
        for vi, variant in enumerate(producer.VARIANTS):
            for ri, radius in enumerate(radii):
                choices = [(distances[qi, j], int(r.capture_id))
                           for j, r in enumerate(meta.itertuples(index=False))
                           if eligible(q, r, variant, radius)]
                counts[qi, vi, ri] = len(choices)
                if choices:
                    out[qi, vi, ri], ids[qi, vi, ri] = min(choices)
    return out, ids, counts


def metadata(ids, east, groups=None):
    n = len(ids)
    return pd.DataFrame(dict(capture_id=np.array(ids, dtype=np.int64),
        capture_e=np.array(east, dtype=float), capture_n=np.zeros(n),
        group_id=np.array(ids if groups is None else groups, dtype=np.int64),
        source_code=np.arange(n, dtype=np.int8) % 8,
        independent_support_eligible=(np.arange(n) % 2 == 0),
        capture_track=np.arange(n, dtype=np.int8) % 4))


def compare(qx, qm, x, m, radii):
    actual = producer.best_block(qx, qm, x, m, radii)
    expected = brute(qx, qm, x, m, radii)
    np.testing.assert_allclose(actual[0], expected[0], rtol=2e-12, atol=2e-12)
    np.testing.assert_array_equal(actual[1], expected[1])
    np.testing.assert_array_equal(actual[2], expected[2])
    assert np.all(actual[2][:, 4] + actual[2][:, 5] == actual[2][:, 0])
    assert np.all(actual[2][:, 6] <= actual[2][:, 4])
    assert np.all(actual[0][:, 6] >= actual[0][:, 4])
    assert np.all(actual[0][:, 0] == np.minimum(actual[0][:, 4], actual[0][:, 5]))
    for ri in range(1, len(radii)):
        assert np.all(actual[0][:, :, ri] >= actual[0][:, :, ri-1])
        assert np.all(actual[2][:, :, ri] <= actual[2][:, :, ri-1])
    finite = np.isfinite(actual[0])
    return float(np.max(np.abs(actual[0][finite]-expected[0][finite]), initial=0)), actual


def known_answers():
    rng = np.random.default_rng(20261013)
    qx = rng.normal(size=(6, 2112))
    x = rng.normal(size=(29, 2112))
    qm = metadata([0, 1, 2, 3, 4, 5], [0, 1500, 6000, 30000, 80000, 150000], [20, 21, -1, 23, -1, 25])
    m = metadata(np.arange(29), np.arange(29)*11000, [20, 21, -1, 23, -1, 25]+list(range(26, 49)))
    # Best visual matches are deliberately inadmissible by self, group and distance.
    x[0] = qx[0]
    x[10] = qx[0]
    m.loc[10, 'group_id'] = 20
    x[11] = qx[0]
    m.loc[11, 'capture_e'] = 999
    max_error, _ = compare(qx, qm, x, m, producer.RADII)
    q = metadata([100], [0], [10]); a = np.zeros((1, 2112))
    refs = metadata([200, 201, 202, 203], [500, 50000, 120000, 200000], [11, 12, 13, 10])
    xx = np.zeros((4, 2112)); xx[1, 0] = 3; xx[2, 0] = 5
    err, answer = compare(a, q, xx, refs, producer.RADII)
    np.testing.assert_array_equal(answer[0][0, 0], [9, 9, 9, 9, 25])
    # No-good-match: candidates remain at a large native distance.
    poor = xx + 100
    _, poor_answer = compare(a, q, poor, refs, producer.RADII)
    assert np.all(poor_answer[0][0, 0] > 1e7)
    # Distant exact repetition is recovered, without spatial smoothing.
    repeated = xx.copy(); repeated[2] = 0
    _, repeated_answer = compare(a, q, repeated, refs, producer.RADII)
    np.testing.assert_array_equal(repeated_answer[0][0, 0], np.zeros(5))
    # Duplicating a reference does not alter analogue distance (counts remain capture counts).
    duplicate_meta = pd.concat([refs, refs.iloc[[2]].assign(capture_id=204)], ignore_index=True)
    _, duplicated = compare(a, q, np.vstack([xx, xx[2]]), duplicate_meta, producer.RADII)
    np.testing.assert_array_equal(duplicated[0][0, 0], answer[0][0, 0])
    # All references excluded: explicit infinity/-1/zero, never a fabricated match.
    only_local = refs.iloc[[0]].copy()
    _, empty = compare(a, q, xx[[0]], only_local, producer.RADII)
    assert np.isinf(empty[0]).all() and (empty[1] == -1).all() and (empty[2] == 0).all()
    # Identical vectors belonging to unknown groups remain distinct unverified records.
    unknown_q = q.assign(group_id=-1)
    unknown_refs = refs.assign(group_id=-1)
    compare(a, unknown_q, xx, unknown_refs, producer.RADII)
    return dict(passed=True, coordinates=2112, maximum_cdist_squared_distance_error=max(max_error, err),
        checks=['independent scipy cdist and Python eligibility', 'self and known group exclusion',
                'geographic radii and exact boundary inclusion', 'poor matches retain large distances',
                'local-only and distant exact repetition', 'duplicate-reference distance invariance',
                'empty eligible population', 'unknown-group identity hashing', 'nested half/quarter populations',
                'monotone distance and eligible-count curves'],
        api_note='best_block requires a nonempty reference block; production scan skips physically empty blocks.')


def raw_profiles(plan, ids):
    b = plan['binding']; ids = np.asarray(ids, dtype=np.int64)
    result = np.empty((len(ids), 2112), dtype=np.float64); found = np.zeros(len(ids), bool)
    for shard in b['shards']:
        with np.load(shard['shard']) as z:
            sid = z['capture_id']
        assert np.all(np.diff(sid) > 0)
        pos = np.searchsorted(sid, ids)
        present = (pos < len(sid)) & (sid[np.minimum(pos, len(sid)-1)] == ids)
        rows = np.flatnonzero(present)
        if len(rows):
            assert not found[rows].any()
            st = Path(shard['mean']).stat()
            assert st.st_size == shard['mean_identity']['bytes'] and st.st_mtime_ns == shard['mean_identity']['mtime_ns']
            assert sha(shard['shard']) == shard['shard_sha256']
            scores = np.load(shard['mean'], mmap_mode='r')
            assert scores.shape == (len(sid), 2112) and scores.dtype == np.float32
            result[rows] = scores[pos[rows]]; found[rows] = True
    assert found.all() and np.isfinite(result).all()
    return result


def verify_results(out):
    plan = json.loads(producer.PLAN.read_text())
    receipt = json.loads((out/'RESULTS.json').read_text())
    assert receipt['complete'] and sha(out/'RESULTS.npz') == receipt['results_sha256']
    assert sha(out/'INPUTS.json') == receipt['inputs_sha256']
    qbind = json.loads((out/'QUERY_BINDING.json').read_text())
    assert sha(out/'queries.npy') == qbind['query_profiles_sha256']
    assert sha(out/'queries.parquet') == qbind['query_meta_sha256']
    with np.load(out/'RESULTS.npz') as z:
        qids=z['query_capture_id']; ids=z['candidate_id']; dd=z['distance_squared']; nn=z['eligible_count']; radii=z['radii_m']; variants=z['variants'].tolist()
    assert variants == producer.VARIANTS and len(set(qids)) == len(qids)
    allids=np.unique(np.r_[qids, ids[ids>=0]])
    x=raw_profiles(plan,allids); xidx={int(v):i for i,v in enumerate(allids)}
    meta=pd.read_parquet(plan['binding']['metadata'], columns=producer.COLS,
                         filters=[('capture_id','in',allids.tolist())]).set_index('capture_id',drop=False)
    assert len(meta)==len(allids) and not meta.index.duplicated().any()
    errors=[]; checked=0
    for qi, qid in enumerate(qids):
        for vi, variant in enumerate(variants):
            for ri,radius in enumerate(radii):
                rid=int(ids[qi,vi,ri])
                if rid<0:
                    assert np.isinf(dd[qi,vi,ri]) and nn[qi,vi,ri]==0
                    continue
                assert eligible(meta.loc[qid],meta.loc[rid],variant,radius)
                exact=cdist(x[[xidx[int(qid)]]],x[[xidx[rid]]],'sqeuclidean')[0,0]
                errors.append(abs(float(dd[qi,vi,ri])-exact)); checked+=1
    np.testing.assert_array_equal(x[[xidx[int(v)] for v in qids]],np.load(out/'queries.npy').astype(np.float64))
    assert max(errors,default=0)<1e-10
    assert np.all(dd[:,:,1:]>=dd[:,:,:-1]-1e-12)
    assert np.all(nn[:,:,1:]<=nn[:,:,:-1])
    np.testing.assert_array_equal(nn[:,4]+nn[:,5],nn[:,0])
    np.testing.assert_array_equal(np.minimum(dd[:,4],dd[:,5]),dd[:,0])
    assert np.all(nn[:,6]<=nn[:,4]) and np.all(dd[:,6]>=dd[:,4]-1e-12)
    total_nn=np.zeros_like(nn); total_dd=np.full_like(dd,np.inf); total_rows=total_inside=0
    for i in range(len(plan['binding']['shards'])):
        pr=json.loads((out/'parts'/f'{i:03d}.json').read_text()); pp=out/'parts'/f'{i:03d}.npz'
        assert pr['inputs_sha256']==receipt['inputs_sha256'] and sha(pp)==pr['output_sha256']
        with np.load(pp) as z:
            total_nn+=z['eligible_count']; total_dd=np.minimum(total_dd,z['distance_squared'])
        total_rows+=pr['rows']; total_inside+=pr['inside']
    np.testing.assert_array_equal(total_nn,nn); np.testing.assert_array_equal(total_dd,dd)
    assert total_rows==plan['binding']['observed_captures']==receipt['source_captures']
    assert total_inside==receipt['inside_captures']
    return dict(passed=True,queries=len(qids),selected_pairs_checked=checked,unique_raw_profiles=len(allids),
                maximum_cdist_squared_distance_error=max(errors,default=0),source_shards=len(plan['binding']['shards']),
                source_captures=total_rows,inside_reference_captures=total_inside,
                scope='Independent selected-pair distance/eligibility/raw-profile binding and part reduction; not an independent repeat of every corpus distance.')


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=producer.OUT);p.add_argument('--verify-results',action='store_true');a=p.parse_args()
    start=time.monotonic()
    with threadpool_limits(limits=2):
        report=dict(producer_sha256=sha(producer.__file__),checker_sha256=sha(__file__),known_answers=known_answers())
        if a.verify_results:report['actual_results']=verify_results(a.output)
    report['seconds']=time.monotonic()-start
    directory=a.output/'review';directory.mkdir(parents=True,exist_ok=True)
    target=directory/('INDEPENDENT_RESULTS_CHECK.json' if a.verify_results else 'KNOWN_ANSWERS.json')
    target.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(output=str(target),**report),indent=2))


if __name__=='__main__':main()
