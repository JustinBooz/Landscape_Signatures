#!/usr/bin/env python3
"""Bounded, metadata-only Google repeat-site expansion around known repeat sites.

No images or model features are fetched. The saved, outcome-exposed r3 capture IDs
are excluded from confirmatory candidate contrasts. A fresh graph is descriptive
until a separate pre-effect qualification freezes its population and QC rules.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import math
import os
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace

from pyproj import Transformer
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
BASE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex')
OLD = BASE / 'apple_google_repeat_harvest_20261229'
R3 = BASE / 'panorama_quantity_matched_20261229/panorama_repeat_analysis_final_r3/graph.json'
OUT = BASE / 'panorama_repeat_expansion_20261229/google'
MAX_REQUESTS = 2000
MAX_BYTES = 256 * 2**20
MAX_SECONDS = 1800
PER_RESPONSE_MIB = 4


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def put(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def previous_exposure():
    g = json.loads(R3.read_text())
    by_id = {r['id']: r for r in g['roster']}
    places = {e[k] for graph in g['graphs'] for e in graph['selected_edges'] for k in ('place_a', 'place_b')}
    selected = [by_id[p] for p in places]
    captures = set()
    for p in selected:
        captures.update((p['a'], p['b']))
    return {x.split(':', 1)[1] for x in captures if x.startswith('google:')}, selected, g


def saved_pairs():
    r = json.loads((OLD / 'resolved_google_repeat_candidates_v1.json').read_text())
    pairs = r['primary_pairs'] + r['other_month_pairs']
    exposed, _, _ = previous_exposure()
    pairs = [p for p in pairs if p['a_id'] not in exposed and p['b_id'] not in exposed]
    pairs.sort(key=lambda p: (p['distance_m'], p['seed_id'], p['a_id'], p['b_id']))
    chosen = []
    for p in pairs:
        center = [(p['a_EN'][i] + p['b_EN'][i]) / 2 for i in (0, 1)]
        if any(p['stl_type'] == q['stl_type'] and math.dist(center, q['center_EN']) < 20 for q in chosen):
            continue
        chosen.append({'seed_id': p['seed_id'], 'stl_type': int(p['stl_type']), 'center_EN': center,
                       'known_pair_ids': sorted([p['a_id'], p['b_id']]), 'known_pair_offset_m': p['distance_m']})
    return pairs, chosen


def baseline_observations():
    pairs, _ = saved_pairs()
    obs = {}
    for p in pairs:
        for side in ('a', 'b'):
            pid = p[side + '_id']
            key = f"{p['stl_type']}:{pid}"
            if key not in obs:
                obs[key] = {'id': pid, 'stl_type': int(p['stl_type']), 'E': p[side + '_EN'][0],
                            'N': p[side + '_EN'][1], 'capture_date': p[side + '_date'],
                            'eligible_position': True, 'source_probe': None,
                            'saved_candidate_source': str(OLD / 'resolved_google_repeat_candidates_v1.json')}
    return obs


def make_plan():
    from apple_google_repeat_harvest import load_geo, position_check
    pairs, anchors = saved_pairs()
    exposed, selected, _ = previous_exposure()
    geo = load_geo()
    tr = Transformer.from_crs(2056, 4326, always_xy=True)
    back = Transformer.from_crs(4326, 2056, always_xy=True)
    offsets = [(r, 2 * math.pi * k / 8) for r in (120, 220, 340, 460) for k in range(8)]
    proposed = []
    for a in anchors:
        x, y = a['center_EN']
        for radius, angle in offsets:
            e, n = x + radius * math.cos(angle), y + radius * math.sin(angle)
            lon, lat = tr.transform(e, n)
            check = position_check(lon, lat, a['stl_type'], back, *geo[:4])
            if not check['eligible_position']:
                continue
            if any(math.dist([e, n], z['midpoint_EN']) < 20 for z in selected):
                continue
            proposed.append({'probe_id': f"{a['seed_id']}:{radius}:{round(math.degrees(angle))}",
                             'anchor_seed_id': a['seed_id'], 'stl_type': a['stl_type'],
                             'E': e, 'N': n, 'lat': lat, 'lon': lon, 'radius_m': radius,
                             'anchor_pair_ids': a['known_pair_ids']})
    # Round-robin across STL type and anchor; limit to a fixed first wave.
    proposed.sort(key=lambda q: (q['radius_m'], q['stl_type'], q['anchor_seed_id'], q['probe_id']))
    probes = []
    for p in proposed:
        if any(math.dist([p['E'], p['N']], [q['E'], q['N']]) < 60 for q in probes):
            continue
        probes.append(p)
        if len(probes) == 900:
            break
    doc = {'schema': 'google_repeat_expansion_plan_v1',
           'created_at_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
           'source_sha256': sha(__file__), 'saved_candidates_sha256': sha(OLD / 'resolved_google_repeat_candidates_v1.json'),
           'r3_graph_sha256': sha(R3), 'excluded_effect_exposed_google_ids': sorted(exposed),
           'saved_unexposed_pair_rows': len(pairs), 'distinct_unexposed_anchor_sites_20m': len(anchors),
           'probes': probes, 'probe_count': len(probes),
           'rule': 'Outcome-blind radii 120/220/340/460 m × 8 bearings from previously known repeat sites; exact STL/training/protected/human seed checks, >=60 m probe spacing. Google result positions independently rechecked. Current r3 selected Google captures excluded. No image/model reads.',
           'caps': {'http_attempts': MAX_REQUESTS, 'response_bytes': MAX_BYTES, 'wall_seconds': MAX_SECONDS, 'rps': 2.0}}
    put(OUT / 'plan.json', doc)
    return doc


def pair_inventory(observations, plan):
    from google_repeat_metadata_enrichment import date_gap
    by_type = {}
    for g in observations.values():
        if g.get('eligible_position') and g.get('capture_date', {}).get('value'):
            by_type.setdefault(g['stl_type'], []).append(g)
    pairs = []
    for typ, rows in by_type.items():
        if len(rows) < 2:
            continue
        for i, j in cKDTree([(r['E'], r['N']) for r in rows]).query_pairs(10.0):
            a, b = rows[i], rows[j]
            gap, same_month, _ = date_gap(a['capture_date'], b['capture_date'])
            if gap is None or gap < 365 or a['id'] == b['id']:
                continue
            if a['capture_date']['value'][:7] > b['capture_date']['value'][:7]:
                a, b = b, a
            center = [(a['E'] + b['E']) / 2, (a['N'] + b['N']) / 2]
            pairs.append({'stl_type': typ, 'a_id': a['id'], 'b_id': b['id'],
                          'ordered_months': [a['capture_date']['value'][:7], b['capture_date']['value'][:7]],
                          'same_calendar_month': same_month, 'gap_days': gap,
                          'repeat_offset_m': math.dist([a['E'], a['N']], [b['E'], b['N']]),
                          'midpoint_EN': center, 'stratum': [typ, a['capture_date']['value'][:7], b['capture_date']['value'][:7], 'google', 'standard64']})
    pairs.sort(key=lambda p: (p['repeat_offset_m'], p['stratum'], p['a_id'], p['b_id']))
    # One repeat pair per physical 20 m place within the same ordered-month stratum.
    places = []
    for p in pairs:
        if any(p['stratum'] == q['stratum'] and math.dist(p['midpoint_EN'], q['midpoint_EN']) < 20 for q in places):
            continue
        places.append(p)
    contrast_edges = []
    by_stratum = {}
    for p in places:
        by_stratum.setdefault(tuple(p['stratum']), []).append(p)
    for st, rows in by_stratum.items():
        if len(rows) < 2:
            continue
        for i, j in cKDTree([p['midpoint_EN'] for p in rows]).query_pairs(2000.0):
            a, b = rows[i], rows[j]
            d = math.dist(a['midpoint_EN'], b['midpoint_EN'])
            if d < 100 or set((a['a_id'], a['b_id'])) & set((b['a_id'], b['b_id'])):
                continue
            contrast_edges.append({'stratum': list(st), 'distance_m': d, 'a': a, 'b': b})
    contrast_edges.sort(key=lambda e: (e['distance_m'], e['stratum'], e['a']['a_id'], e['b']['a_id']))
    selected = []
    used_ids = set()
    used_centers = []
    for e in contrast_edges:
        ids = {e['a']['a_id'], e['a']['b_id'], e['b']['a_id'], e['b']['b_id']}
        centers = [e['a']['midpoint_EN'], e['b']['midpoint_EN']]
        if ids & used_ids or any(math.dist(c, z) < 20 for c in centers for z in used_centers):
            continue
        selected.append(e)
        used_ids.update(ids)
        used_centers.extend(centers)
    return {'all_repeat_pairs': pairs, 'dedup_places': places, 'raw_contrast_edges': contrast_edges,
            'greedy_disjoint_contrast_edges': selected,
            'counts': {'observations': len(observations), 'eligible_observations': sum(g.get('eligible_position', False) for g in observations.values()),
                       'repeat_pairs': len(pairs), 'dedup_places': len(places), 'raw_contrast_edges': len(contrast_edges),
                       'greedy_disjoint_contrasts': len(selected), 'STL_types_with_places': len({p['stl_type'] for p in places}),
                       'matched_strata_with_edges': len({tuple(e['stratum']) for e in contrast_edges})}}


def discover(plan):
    from streetlevel import streetview
    from apple_google_repeat_harvest import load_geo, position_check, date_record
    spec = importlib.util.spec_from_file_location('zug_acquisition', REPO / 'scripts/zug_wsl/acquisition.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    OUT.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(OUT / 'request_ledger.sqlite')
    db.row_factory = sqlite3.Row
    db.executescript('create table if not exists state(key text primary key,value text); create table if not exists requests(key text,attempt integer,url text,status integer,charged_bytes integer,created text,provider text,path text,sha256 text,headers text,primary key(key,attempt));')
    args = SimpleNamespace(max_requests=MAX_REQUESTS, max_gib=MAX_BYTES / 2**30,
                           response_mib=PER_RESPONSE_MIB, min_free_gib=40, retries=2, rps=2.0)
    session = mod.Session(db, OUT, args)
    geo = load_geo()
    tr = Transformer.from_crs(4326, 2056, always_xy=True)
    excluded = set(plan['excluded_effect_exposed_google_ids'])
    observations = baseline_observations()
    results = []
    done = OUT / 'progress.json'
    if done.exists():
        progress = json.loads(done.read_text())
        if progress['plan_sha256'] != sha(OUT / 'plan.json'):
            raise RuntimeError('Plan changed; refusing resume')
        observations = progress['observations']
        results = progress['probe_results']
    prior = {r['probe_id'] for r in results}
    detail_requested = {g['id'] for g in observations.values()}
    start = time.monotonic()
    for probe in plan['probes']:
        if probe['probe_id'] in prior:
            continue
        if time.monotonic() - start > MAX_SECONDS:
            break
        if db.execute('select count(*) from requests').fetchone()[0] >= MAX_REQUESTS:
            break
        row = {'probe_id': probe['probe_id'], 'stl_type': probe['stl_type'], 'status': 'running', 'fetched_ids': []}
        try:
            session.context = 'google_expansion_coverage'; session.provider = 'google'
            tile = streetview.get_coverage_tile_by_latlon(probe['lat'], probe['lon'], session=session)
            row['coverage_wire'] = {'path': str(session.last_path), 'sha256': sha(session.last_path), 'bytes': session.last_path.stat().st_size}
            nearby = []
            for q in tile:
                if getattr(q, 'is_third_party', False):
                    continue
                e, n = tr.transform(float(q.lon), float(q.lat))
                d = math.dist([e, n], [probe['E'], probe['N']])
                if d <= 150 and str(q.id) not in excluded:
                    nearby.append((d, str(q.id)))
            nearby.sort()
            row['nearby_official_count'] = len(nearby)
            for _, pid in nearby:
                if pid in detail_requested:
                    continue
                session.context = 'google_expansion_detail'; session.provider = 'google'
                p = streetview.find_panorama_by_id(pid, download_depth=False, locale='en', session=session)
                detail_requested.add(pid)
                if p is None:
                    continue
                wire = {'path': str(session.last_path), 'sha256': sha(session.last_path), 'bytes': session.last_path.stat().st_size}
                for hist in [p] + list(getattr(p, 'historical', None) or []):
                    hid = str(hist.id)
                    if hid in excluded:
                        continue
                    check = position_check(hist.lon, hist.lat, probe['stl_type'], tr, *geo[:4])
                    if not check['eligible_position']:
                        continue
                    rec = {'id': hid, 'stl_type': probe['stl_type'], 'E': check['E'], 'N': check['N'],
                           'lat': float(hist.lat), 'lon': float(hist.lon), 'capture_date': date_record(getattr(hist, 'date', None)),
                           'eligible_position': True, 'source_probe': probe['probe_id'], 'detail_wire': wire,
                           'is_historical': hid != str(p.id)}
                    key = f"{probe['stl_type']}:{hid}"
                    observations.setdefault(key, rec)
                    row['fetched_ids'].append(hid)
                # One exact detail response per probe. Nearby probes may find other sites.
                break
            row['status'] = 'complete'
        except (mod.Stop, mod.Deferred) as ex:
            row['status'] = 'budget_or_cooldown_stop'; row['error'] = type(ex).__name__ + ': ' + str(ex)[:150]
            results.append(row)
            put(done, {'schema': 'google_expansion_progress_v1', 'plan_sha256': sha(OUT / 'plan.json'), 'probe_results': results, 'observations': observations})
            break
        except Exception as ex:
            row['status'] = 'failed'; row['error'] = type(ex).__name__ + ': ' + str(ex)[:150]
        results.append(row)
        put(done, {'schema': 'google_expansion_progress_v1', 'plan_sha256': sha(OUT / 'plan.json'), 'probe_results': results, 'observations': observations})
    inventory = pair_inventory(observations, plan)
    put(OUT / 'contrast_candidates.json', inventory)
    spent = db.execute('select count(*),coalesce(sum(charged_bytes),0) from requests').fetchone()
    receipt = {'schema': 'google_repeat_expansion_receipt_v1', 'plan_sha256': sha(OUT / 'plan.json'),
               'source_sha256': sha(__file__), 'progress_sha256': sha(done),
               'contrast_candidates_sha256': sha(OUT / 'contrast_candidates.json'),
               'started_probe_count': len(results), 'completed_probes': sum(r['status'] == 'complete' for r in results),
               'failed_probes': sum(r['status'] == 'failed' for r in results), 'http_attempts': spent[0],
               'http_response_bytes': spent[1], 'active_wall_seconds': time.monotonic() - start,
               'caps': plan['caps'], 'counts': inventory['counts'],
               'status': 'complete' if len(results) == len(plan['probes']) else 'partial'}
    put(OUT / 'receipt.json', receipt)
    return receipt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=('plan', 'discover', 'inventory'), required=True)
    args = ap.parse_args()
    if args.mode == 'plan':
        q = make_plan()
        print(json.dumps({'probes': q['probe_count'], 'anchors': q['distinct_unexposed_anchor_sites_20m'],
                          'saved_unexposed_pairs': q['saved_unexposed_pair_rows']}))
    elif args.mode == 'discover':
        plan = json.loads((OUT / 'plan.json').read_text())
        if plan['source_sha256'] != sha(__file__):
            raise RuntimeError('Source changed after plan')
        print(json.dumps(discover(plan)))
    else:
        plan = json.loads((OUT / 'plan.json').read_text())
        progress = json.loads((OUT / 'progress.json').read_text())
        q = pair_inventory(progress['observations'], plan)
        put(OUT / 'contrast_candidates.json', q)
        print(json.dumps(q['counts']))


if __name__ == '__main__':
    main()
