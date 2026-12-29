#!/usr/bin/env python3
"""Resolve Google near-neighbor panorama references from saved expansion metadata.

This is a separate, one-pass follow-up to the stopped r1 probe discovery. The
same persistent HTTP ledger and first-wave deadline bound cumulative cost.
Only exact-ID responses with own date, coordinates, and image sizes enter the
new candidate graph; no imagery or model features are accessed.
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
from streetlevel import streetview
from streetlevel.streetview.parse import parse_panorama_id_response
from streetlevel.streetview.util import is_third_party_panoid

import panorama_expansion_google as old
from apple_google_repeat_harvest import load_geo, position_check, date_record

OUT = old.OUT / 'google_refs_r1'
LEDGER_ROOT = old.OUT
PROGRESS = old.OUT / 'progress.json'
MAX_REQUESTS = 2000
MAX_BYTES = 256 * 2**20
PER_RESPONSE_MIB = 4


def deadline():
    d = json.loads((old.OUT / 'first_wave_deadline.json').read_text())
    if d['plan_sha256'] != old.sha(old.OUT / 'plan.json'):
        raise RuntimeError('r1 plan/deadline binding changed')
    return dt.datetime.fromisoformat(d['do_not_resume_after_utc'])


def exact_meta(p):
    sizes = []
    for z in getattr(p, 'image_sizes', None) or []:
        sizes.append({'width': int(z.x), 'height': int(z.y)})
    return sizes


def read_wire(path):
    b = Path(path).read_bytes()
    if not b.startswith(b")]}\'\n"):
        raise ValueError('unexpected saved Google response prefix')
    return parse_panorama_id_response(json.loads(b[5:]))


def make_plan():
    progress = json.loads(PROGRESS.read_text())
    excluded = set(json.loads((old.OUT / 'plan.json').read_text())['excluded_effect_exposed_google_ids'])
    wires = {}
    for q in progress['observations'].values():
        if q.get('detail_wire'):
            wires[q['detail_wire']['path']] = q['detail_wire']
    tr = Transformer.from_crs(4326, 2056, always_xy=True)
    refs = {}
    verified = {}
    for wire in wires.values():
        path = Path(wire['path'])
        if old.sha(path) != wire['sha256']:
            raise RuntimeError('saved detail body changed: ' + str(path))
        q = read_wire(path)
        if q is None or q.lat is None or q.lon is None:
            continue
        own = next((r for r in progress['observations'].values() if r['id'] == str(q.id) and r.get('detail_wire', {}).get('sha256') == wire['sha256']), None)
        if own is None:
            continue
        typ = int(own['stl_type'])
        if str(q.id) not in excluded:
            verified[f'{typ}:{q.id}'] = {'id': str(q.id), 'stl_type': typ, 'E': own['E'], 'N': own['N'],
                'lat': float(q.lat), 'lon': float(q.lon), 'capture_date': date_record(q.date),
                'image_sizes': exact_meta(q), 'eligible_position': True, 'exact_id_verified': True,
                'detail_wire': wire, 'source': 'r1_exact_detail'}
        E, N = tr.transform(q.lon, q.lat)
        for family, arr in (('neighbors', q.neighbors or []), ('links', [z.pano for z in (q.links or [])]),
                            ('historical', q.historical or [])):
            for ref in arr:
                if ref.lat is None or ref.lon is None or not ref.id or str(ref.id) in excluded:
                    continue
                e, n = tr.transform(ref.lon, ref.lat)
                distance = math.dist((E, N), (e, n))
                if distance > 10:
                    continue
                rid = str(ref.id)
                if is_third_party_panoid(rid):
                    continue
                refs.setdefault(rid, []).append({'parent_id': str(q.id), 'stl_type': typ,
                    'listed_distance_m': distance, 'family': family, 'listed_EN': [e, n]})
    for q in old.baseline_observations().values():
        if q['id'] not in excluded:
            refs.setdefault(q['id'], []).append({'parent_id': None, 'stl_type': q['stl_type'],
                'listed_distance_m': 0, 'family': 'saved_baseline_exact_recheck',
                'listed_EN': [q['E'], q['N']]})
    ids = sorted(refs, key=lambda pid: (min(z['listed_distance_m'] for z in refs[pid]), pid))
    doc = {'schema': 'google_expansion_near_reference_plan_v1',
        'source_sha256': old.sha(__file__), 'r1_source_sha256': old.sha(old.__file__),
        'r1_progress_sha256': old.sha(PROGRESS), 'r1_plan_sha256': old.sha(old.OUT / 'plan.json'),
        'first_wave_deadline_utc': deadline().isoformat(), 'prior_http_attempts_and_bytes': prior_cost(),
        'input_wire_count': len(wires), 'exact_r1_observations': verified,
        'reference_ids': ids, 'reference_contexts': refs,
        'description': 'Near neighbors/links/historical refs within 10 m of exact saved Google detail coordinates; exact IDs/date/position/image sizes independently resolved before candidate counting. Existing r3 selected IDs excluded. No imagery/features.'}
    old.put(OUT / 'plan.json', doc)
    return doc


def prior_cost():
    db = sqlite3.connect(LEDGER_ROOT / 'request_ledger.sqlite')
    return list(db.execute('select count(*),coalesce(sum(charged_bytes),0) from requests').fetchone())


def run(plan):
    spec = importlib.util.spec_from_file_location('zug_acquisition', old.REPO / 'scripts/zug_wsl/acquisition.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    db = sqlite3.connect(LEDGER_ROOT / 'request_ledger.sqlite')
    db.row_factory = sqlite3.Row
    session = mod.Session(db, LEDGER_ROOT, SimpleNamespace(max_requests=MAX_REQUESTS,
        max_gib=MAX_BYTES / 2**30, response_mib=PER_RESPONSE_MIB, min_free_gib=40, retries=2, rps=2.0))
    geo = load_geo()
    tr = Transformer.from_crs(4326, 2056, always_xy=True)
    observations = dict(plan['exact_r1_observations'])
    outcomes = []
    status_path = OUT / 'progress.json'
    if status_path.exists():
        prior = json.loads(status_path.read_text())
        if prior['plan_sha256'] != old.sha(OUT / 'plan.json'):
            raise RuntimeError('reference plan changed before resume')
        observations = prior['observations']
        outcomes = prior['outcomes']
    done = {q['requested_id'] for q in outcomes}
    started = time.monotonic()
    for pid in plan['reference_ids']:
        if pid in done:
            continue
        if dt.datetime.now(dt.timezone.utc) >= deadline():
            break
        if db.execute('select count(*) from requests').fetchone()[0] >= MAX_REQUESTS:
            break
        result = {'requested_id': pid, 'status': 'running', 'contexts': plan['reference_contexts'][pid]}
        try:
            session.context = 'google_expansion_detail'; session.provider = 'google'
            p = streetview.find_panorama_by_id(pid, download_depth=False, locale='en', session=session)
            if p is None or str(p.id) != pid:
                result['status'] = 'not_found_or_id_mismatch'
            else:
                wire = {'path': str(session.last_path), 'sha256': old.sha(session.last_path),
                        'bytes': session.last_path.stat().st_size}
                result['status'] = 'resolved'; result['wire'] = wire
                result['image_sizes'] = exact_meta(p)
                result['capture_date'] = date_record(p.date)
                result['position_EN'] = list(tr.transform(p.lon, p.lat))
                result['source'] = getattr(p, 'source', None)
                for typ in sorted({int(z['stl_type']) for z in plan['reference_contexts'][pid]}):
                    check = position_check(p.lon, p.lat, typ, tr, *geo[:4])
                    if not check['eligible_position']:
                        continue
                    observations[f'{typ}:{pid}'] = {'id': pid, 'stl_type': typ,
                        'E': check['E'], 'N': check['N'], 'lat': float(p.lat), 'lon': float(p.lon),
                        'capture_date': date_record(p.date), 'image_sizes': exact_meta(p),
                        'eligible_position': True, 'exact_id_verified': True,
                        'detail_wire': wire, 'source': 'reference_exact_detail'}
        except (mod.Stop, mod.Deferred) as ex:
            result['status'] = 'budget_or_cooldown_stop'; result['error'] = type(ex).__name__ + ': ' + str(ex)[:160]
            outcomes.append(result)
            old.put(status_path, {'schema': 'google_expansion_ref_progress_v1',
                'plan_sha256': old.sha(OUT / 'plan.json'), 'outcomes': outcomes,
                'observations': observations})
            break
        except Exception as ex:
            result['status'] = 'failed'; result['error'] = type(ex).__name__ + ': ' + str(ex)[:160]
        outcomes.append(result)
        old.put(status_path, {'schema': 'google_expansion_ref_progress_v1',
            'plan_sha256': old.sha(OUT / 'plan.json'), 'outcomes': outcomes,
            'observations': observations})
    candidates = old.pair_inventory(observations, plan)
    candidates['qualification'] = 'Exact-ID resolved metadata, position/date/image-size only; image availability and tunnel/pixel QC pending. Candidate counts are not feature outcomes.'
    old.put(OUT / 'contrast_candidates.json', candidates)
    spent = prior_cost()
    receipt = {'schema': 'google_expansion_ref_receipt_v1', 'source_sha256': old.sha(__file__),
        'plan_sha256': old.sha(OUT / 'plan.json'), 'progress_sha256': old.sha(status_path),
        'candidate_sha256': old.sha(OUT / 'contrast_candidates.json'),
        'status': 'complete' if len(outcomes) == len(plan['reference_ids']) else 'partial',
        'reference_ids': len(plan['reference_ids']), 'attempted_reference_ids': len(outcomes),
        'resolved_reference_ids': sum(q['status'] == 'resolved' for q in outcomes),
        'eligible_exact_observations': len(observations), 'http_attempts_cumulative': spent[0],
        'response_bytes_cumulative': spent[1], 'elapsed_seconds_this_attempt': time.monotonic() - started,
        'first_wave_deadline_utc': deadline().isoformat(), 'candidate_counts': candidates['counts']}
    old.put(OUT / 'receipt.json', receipt)
    return receipt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=('plan', 'resolve'), required=True)
    a = ap.parse_args()
    if a.mode == 'plan':
        p = make_plan()
        print(json.dumps({'reference_ids': len(p['reference_ids']), 'prior_cost': p['prior_http_attempts_and_bytes'],
                          'exact_r1_observations': len(p['exact_r1_observations'])}))
    else:
        p = json.loads((OUT / 'plan.json').read_text())
        if p['source_sha256'] != old.sha(__file__) or p['r1_progress_sha256'] != old.sha(PROGRESS):
            raise RuntimeError('source or frozen r1 progress changed')
        if dt.datetime.now(dt.timezone.utc) >= deadline():
            raise RuntimeError('first wave deadline passed')
        print(json.dumps(run(p)))


if __name__ == '__main__':
    main()
