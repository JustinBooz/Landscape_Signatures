#!/usr/bin/env python3
"""Frozen Step 4 incremental, out-of-component native-contrast prediction.

Preflight is synthetic only. The run subcommand is forbidden until coordinator GO.
"""
import argparse
import hashlib
import io
import json
import math
import os
import resource
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

FRACTIONS = (0.1, 0.25, 0.5, 0.75, 0.9)
ENCODERS = (('7b', 4096), ('aim', 4096), ('vjepa2', 1664))
EPS = np.finfo(np.float64).eps
READ_BYTES = 0


def dump(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n')


def read_bound(record, limit=256 * 1024 * 1024):
    global READ_BYTES
    p = Path(record['path'])
    assert p.stat().st_size == record['bytes'] <= limit, (p, 'size/limit')
    raw = p.read_bytes()
    READ_BYTES += len(raw)
    assert READ_BYTES <= 256 * 1024 * 1024, READ_BYTES
    assert hashlib.sha256(raw).hexdigest() == record['sha256'], (p, 'hash')
    return raw


def block_scale(x):
    scale = math.sqrt(float(np.sum(x * x, dtype=np.float64)) / len(x))
    assert np.isfinite(scale) and scale > 0
    return scale


def factor(x):
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    rank = int(np.count_nonzero(s > EPS * max(x.shape) * s[0]))
    assert rank > 0
    return u[:, :rank], s[:rank], vt[:rank], rank, float(s[0])


def solve_alpha(s, target):
    q = s * s
    assert 0 < target < len(s)
    def edf(loga):
        return float(np.sum(1.0 / (1.0 + np.exp(np.clip(loga - np.log(q), -745, 745)))))
    lo, hi = float(np.log(q[-1]) - 80), float(np.log(q[0]) + 80)
    for _ in range(200):
        mid = (lo + hi) / 2
        if edf(mid) > target:
            lo = mid
        else:
            hi = mid
    loga = (lo + hi) / 2
    achieved = edf(loga)
    assert abs(achieved - target) <= 1e-10, (achieved, target)
    return float(np.exp(loga)), achieved


def fitted(xtrain, ytrain, xtest, target, qstart=None):
    u, s, vt, rank, smax = factor(xtrain)
    alpha, achieved = solve_alpha(s, target)
    shrink = s * s / (s * s + alpha)
    pred = (xtest @ vt.T) @ ((shrink / s)[:, None] * (u.T @ ytrain))
    qshare = None if qstart is None else float(np.sum(shrink * np.sum(vt[:, qstart:] ** 2, axis=1)) / achieved)
    return pred, {'alpha': alpha, 'edf_achieved': achieved, 'rank': rank,
                  'smax': smax, 'q_share': qshare}


def synthetic_preflight():
    rng = np.random.default_rng(429)
    h = rng.normal(size=(12, 7)); q = rng.normal(size=(12, 2))
    y = h @ rng.normal(size=(7, 5)) + q @ rng.normal(size=(2, 5))
    tr = np.arange(8); te = np.arange(8, 12)
    def loss(hh, qq, yy, train=tr, test=te):
        ch, cq = block_scale(hh[train]), block_scale(qq[train])
        x = np.column_stack((hh / ch, qq / cq))
        p, meta = fitted(x[train], yy[train], x[test], 2.3, hh.shape[1])
        return np.sum((yy[test] - p) ** 2, axis=1), meta
    orig, m = loss(h, q, y)
    flips = rng.choice(np.array([-1., 1.]), len(h))
    flipped, _ = loss(h * flips[:, None], q * flips[:, None], y * flips[:, None])
    assert np.allclose(orig, flipped, rtol=1e-9, atol=1e-12)
    h2, q2, y2 = h.copy(), q.copy(), y.copy()
    h2[te] *= 1.5; q2[te] *= 0.7; y2[te] += 0.3
    _, m2 = loss(h2, q2, y2)
    assert m['alpha'] == m2['alpha'] and m['edf_achieved'] == m2['edf_achieved']
    assert 0 <= m['q_share'] <= 1
    h_known = np.tile(np.array([[1.],[-1.]]), (6,1))
    q_known = np.tile(np.array([[1.],[1.],[-1.],[-1.]]), (3,1))
    y_known = q_known.copy()
    xh = h_known / block_scale(h_known[:8]); xhq = np.column_stack((xh, q_known / block_scale(q_known[:8])))
    ph,_ = fitted(xh[:8], y_known[:8], xh[8:], .9)
    pq,_ = fitted(xhq[:8], y_known[:8], xhq[8:], .9, 1)
    known_h = float(np.sum((y_known[8:]-ph)**2)); known_hq = float(np.sum((y_known[8:]-pq)**2))
    assert known_hq < known_h, (known_h, known_hq)
    return {'status': 'PASS', 'seed': 429, 'orientation_loss_max_abs': float(np.max(np.abs(orig - flipped))),
            'training_parameter_isolation': True, 'edf_abs_error': abs(m['edf_achieved'] - 2.3),
            'synthetic_incremental_fixture': {'h_loss':known_h,'hq_loss':known_hq}, 'actual_feature_reads': 0}


def edges_and_metadata(bound):
    roster = [json.loads(x) for x in read_bound(bound['roster.jsonl']).decode().splitlines()]
    graph = [json.loads(x) for x in read_bound(bound['contrast_graph.jsonl']).decode().splitlines()]
    assert len(roster) == 335 and len(graph) == 135
    places = {r['place_id']: r for r in roster}
    assert len(places) == 335
    seen, edges = set(), []
    for g in graph:
        a, b = places[g['place_1']], places[g['place_2']]
        assert a['component_id'] == b['component_id']
        assert a['type'] == b['type'] == g['type']
        assert a['sequence_id_A'] == b['sequence_id_A'] and a['sequence_id_B'] == b['sequence_id_B']
        for r in (a, b):
            assert r['id_A'] != r['id_B'] and r['capture_key_A'] != r['capture_key_B']
            if r['date_ms_A'] is not None and r['date_ms_B'] is not None:
                assert r['date_ms_A'] < r['date_ms_B']
            assert r['place_id'] not in seen
            seen.add(r['place_id'])
        edges.append((g, a, b))
    counts = Counter(a['component_id'] for _, a, _ in edges)
    assert sorted(counts.values()) == [15, 27, 93], counts
    ids = {r[f'id_{v}'] for r in roster for v in 'AB'}
    assert len(ids) == 670
    return roster, edges, counts, ids


def load_arrays(bound, ids):
    hqraw = read_bound(bound['endpoint_hq_means_and_storage_bounds.npz'])
    with np.load(io.BytesIO(hqraw), allow_pickle=False) as z:
        hq_ids = z['capture_id']
        hq = z['hq_mean']
    assert hq_ids.dtype.kind in 'iu' and hq.dtype == np.float64
    assert len(hq_ids) == 670 and set(hq_ids.tolist()) == ids
    assert hq.shape == (670, 2112) and np.isfinite(hq).all()
    hqmap = {int(v): i for i, v in enumerate(hq_ids)}
    assert len(hqmap) == 670
    native = {}
    reference_order = hq_ids.tolist()
    for name, width in ENCODERS:
        summary = json.loads(read_bound(bound[f'{name}_summary.json']).decode())
        nids = [int(x) for x in summary['capture_ids_in_means_row_order']]
        assert len(nids) == 670 and nids == reference_order and set(nids) == ids
        arr = np.load(io.BytesIO(read_bound(bound[f'{name}_panorama_means.npy'])), allow_pickle=False)
        assert arr.dtype == np.float64 and arr.shape == (670, width) and np.isfinite(arr).all()
        native[name] = (arr, {v: i for i, v in enumerate(nids)})
    return hq, hqmap, native


def build_deltas(edges, hq, hqmap, native):
    xs, ys = {}, {}
    for visit in 'AB':
        hx, qx, yy = [], [], []
        for _, a, b in edges:
            ia, ib = int(a[f'id_{visit}']), int(b[f'id_{visit}'])
            d = hq[hqmap[ia]] - hq[hqmap[ib]]
            hx.append(d[:2048]); qx.append(d[2048:])
            yy.append(np.concatenate([arr[lookup[ia]] - arr[lookup[ib]] for arr, lookup in native.values()]))
        xs[visit] = (np.stack(hx), np.stack(qx)); ys[visit] = np.stack(yy)
    return xs, ys


def aggregate(rows, edges, direction, fraction, encoder):
    selected = [r for r in rows if r['direction'] == direction and r['fraction'] == fraction and r['encoder'] == encoder]
    def calc(rs):
        if not rs: return None
        h = sum(r['h_loss'] for r in rs); q = sum(r['hq_loss'] for r in rs); z = sum(r['zero_energy'] for r in rs)
        assert z > 0 and h > 0
        skill = 1 - h/z
        return {'edges': len(rs), 'h_loss': h, 'hq_loss': q, 'zero_energy': z,
                'h_skill': skill, 'hq_skill':1-q/z, 'relative_reduction': (h-q)/h,
                'supported': bool(skill > 0), 'hq_better_edges': sum(r['hq_loss'] < r['h_loss'] for r in rs)}
    pooled = calc(selected)
    comps = {c: calc([r for r in selected if r['component'] == c]) for c in sorted({r['component'] for r in selected})}
    assert len(comps) == 3 and all(x['zero_energy'] > 0 for x in comps.values())
    equal = sum(v['relative_reduction'] for v in comps.values()) / 3
    loo = {c:calc([r for r in selected if r['component'] != c]) for c in comps}
    types = {str(t):calc([r for r in selected if r['type'] == t]) for t in sorted({r['type'] for r in selected})}
    panel = calc([r for r in selected if not r['panel']])
    dev = calc([r for r in selected if not r['dev']])
    clean = calc([r for r in selected if not (r['panel'] or r['dev'])])
    return {'direction': direction, 'fraction': fraction, 'encoder': encoder, 'pooled': pooled,
            'components': comps, 'component_equal_mean_reduction': equal,
            'leave_one_component_out':loo,'types':types,
            'panel_excluded': panel, 'development_excluded': dev,'panel_and_development_excluded':clean}


def run(bound, out, protocol):
    t0 = time.monotonic()
    c0 = time.process_time()
    assert protocol.exists(), 'frozen protocol missing'
    protocol_raw = protocol.read_bytes()
    protocol_hash = hashlib.sha256(protocol_raw).hexdigest()
    assert bound == json.loads(protocol_raw)['inputs'], 'bound inputs differ from frozen protocol'
    roster, edges, counts, ids = edges_and_metadata(bound)
    hq, hqmap, native = load_arrays(bound, ids)
    xs, ys = build_deltas(edges, hq, hqmap, native)
    rows, fits = [], []
    slices = {'7b': (0,4096), 'aim': (4096,8192), 'vjepa2': (8192,9856)}
    comps = sorted(counts)
    for direction, (visit_x, visit_y) in {'A_to_B':('A','B'), 'B_to_A':('B','A')}.items():
        h, q = xs[visit_x]; y = ys[visit_y]
        for component in comps:
            te = np.array([i for i,(_,a,_) in enumerate(edges) if a['component_id'] == component])
            tr = np.array([i for i,(_,a,_) in enumerate(edges) if a['component_id'] != component])
            assert len(te) in (15,27,93) and len(tr) == 135-len(te)
            ch, cq = block_scale(h[tr]), block_scale(q[tr])
            designs = {'H': h/ch, 'HQ': np.column_stack((h/ch,q/cq))}
            ranks = {k: factor(x[tr])[3] for k,x in designs.items()}
            minrank = min(ranks.values())
            assert minrank > 0
            for fraction in FRACTIONS:
                target = fraction * minrank
                predictions = {}
                for model, design in designs.items():
                    pred, meta = fitted(design[tr], y[tr], design[te], target, 2048 if model=='HQ' else None)
                    predictions[model] = pred
                    fits.append({'direction':direction,'held_out_component':component,'fraction':fraction,
                                 'model':model,'edf_target':target,'n_train':len(tr),'n_test':len(te),
                                 'c_H':ch,'c_Q':cq if model=='HQ' else None,**meta})
                for j,i in enumerate(te):
                    g,a,b = edges[int(i)]
                    for name,(s,e) in slices.items():
                        truth = y[i,s:e]
                        h_loss=float(np.sum((truth-predictions['H'][j,s:e])**2))
                        hq_loss=float(np.sum((truth-predictions['HQ'][j,s:e])**2))
                        zero=float(np.sum(truth**2))
                        assert np.isfinite([h_loss,hq_loss,zero]).all() and h_loss>0 and zero>0
                        rows.append({'direction':direction,'component':component,'fraction':fraction,
                                     'encoder':name,'contrast_id':g['contrast_id'],'type':g['type'],
                                     'creator_1':a['creator'],'creator_2':b['creator'],
                                     'panel':bool(a['panel_A'] or a['panel_B'] or b['panel_A'] or b['panel_B']),
                                     'dev':bool(a['dev_sample_A'] or a['dev_sample_B'] or b['dev_sample_A'] or b['dev_sample_B'] or
                                                a['development_only_A'] or a['development_only_B'] or b['development_only_A'] or b['development_only_B']),
                                     'h_loss':h_loss,'hq_loss':hq_loss,'zero_energy':zero})
    assert len(fits) == 60 and len(rows) == 135*2*5*3
    summaries = [aggregate(rows, edges, direction, f, name) for direction in ('A_to_B','B_to_A') for f in FRACTIONS for name,_ in ENCODERS]
    with (out/'per_edge.jsonl').open('w') as f:
        for r in rows: f.write(json.dumps(r, separators=(',', ':'), allow_nan=False)+'\n')
    dump(out/'fits.json', fits)
    dump(out/'summary.json', {'schema':'task4_incremental_prediction_v1','protocol_path':str(protocol),
         'protocol_sha256':protocol_hash,'input_bindings':bound,'components':dict(counts),
         'fits':len(fits),'edges':len(edges),'directions':['A_to_B','B_to_A'],
         'capacities':FRACTIONS,'encoder_slices':slices,'summaries':summaries,
         'logical_input_bytes':READ_BYTES,'elapsed_wall_s':time.monotonic()-t0,
         'process_cpu_s':time.process_time()-c0,'maxrss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024})
    assert sum(p.stat().st_size for p in out.iterdir() if p.is_file()) <= 32*1024*1024


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('mode', choices=('preflight','run'))
    ap.add_argument('--bound', default='/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task4_incremental_choice_20261229/bound_inputs.json')
    ap.add_argument('--out', default='/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task4_incremental_prediction_20261229')
    ap.add_argument('--protocol', default='v2/task4_incremental_prediction_protocol_20261229.json')
    a=ap.parse_args(); out=Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.mode=='preflight': dump(out/'preflight.json', synthetic_preflight()); return
    bound=json.loads(Path(a.bound).read_text())
    run(bound,out,Path(a.protocol))


if __name__=='__main__': main()
