#!/usr/bin/env python3
"""Bounded metadata-only continuation of the frozen Step 9 72-anchor frame.

The discovery plan is the only task source. Every HTTP attempt is reserved in
the durable Zug request ledger before transport; raw successful bodies are kept.
No images, features, or numerical outcomes are read or written here.
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import importlib.util
import json
import math
import os
import signal
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from pyproj import Transformer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from apple_google_repeat_harvest import load_geo, position_check, date_record, atomic_json  # noqa: E402
import other_panorama_sources as other  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
BASE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex')
DISCOVERY = BASE / 'step9_repeat_validation_20261230/discovery'
PLAN = DISCOVERY / 'missing_query_plan.json'
CACHE = DISCOVERY / 'cache_reuse.json'
OUT = DISCOVERY / 'collection'
MAX_HTTP = 2000
MAX_BYTES = 512 << 20
MAX_SINGLE = 16 << 20
MAX_WALL = 1800
RPS = 2.0
MIN_FREE_GIB = 40


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def binding(path):
    p = Path(path)
    return {'path': str(p), 'bytes': p.stat().st_size, 'sha256': digest(p)}


def load_inputs():
    plan = json.loads(PLAN.read_text())
    cache = json.loads(CACHE.read_text())
    if plan.get('cache_reuse_sha256') != digest(CACHE):
        raise RuntimeError('discovery cache changed after query planning')
    if cache['counts']['anchors'] != 72 or cache['counts']['areas'] != 24:
        raise RuntimeError('frozen allocation changed')
    if plan['google']['missing_exact_id_count'] != len(plan['google']['missing_exact_ids']):
        raise RuntimeError('Google by-ID plan count mismatch')
    if plan['logical_lookup_count'] != len(plan['missing_anchor_provider_lookups']):
        raise RuntimeError('provider lookup plan count mismatch')
    return plan, cache


def sources(plan, cache):
    paths = [Path(__file__), PLAN, CACHE, REPO / 'scripts/zug_wsl/acquisition.py',
             REPO / 'scripts/landscape_qualification/national/other_panorama_sources.py',
             REPO / 'scripts/landscape_qualification/national/apple_google_repeat_harvest.py']
    return [binding(p) for p in paths]


def simple_seed(row, by_id):
    a = by_id[row['seed_id']]
    return {'seed_id': row['seed_id'], 'area_id': row['area_id'], 'stl_type': row['stl_type'],
            'E': a['anchor_EN'][0], 'N': a['anchor_EN'][1], 'lat': a['lat'], 'lon': a['lon']}


def geocheck(lon, lat, typ, tr, geo):
    return position_check(lon, lat, int(typ), tr, *geo[:4])


def panorama_google(p):
    return bool(getattr(p, 'image_sizes', None) and
                any(int(z.x) == 2 * int(z.y) for z in p.image_sizes))


def google_record(p, ids, typ, tr, geo, wire, context):
    if p is None or getattr(p, 'lat', None) is None or getattr(p, 'lon', None) is None:
        return None
    check = geocheck(p.lon, p.lat, typ, tr, geo)
    return {'provider': 'google', 'provider_id': str(p.id), 'capture_date': date_record(getattr(p, 'date', None)),
            'E': check['E'], 'N': check['N'], 'lat': float(p.lat), 'lon': float(p.lon),
            'position_checks': check, 'panorama_verified': panorama_google(p),
            'image_sizes': [{'width': int(z.x), 'height': int(z.y)} for z in (p.image_sizes or [])],
            'source': getattr(p, 'source', None), 'heading_radians': getattr(p, 'heading', None),
            'anchor_ids': sorted(ids), 'stl_type': int(typ), 'detail_wire': wire,
            'context': context, 'campaign_id': None, 'sequence_id': None}


def near_google_refs(p, tr):
    from streetlevel.streetview.util import is_third_party_panoid
    if p is None or p.lat is None or p.lon is None:
        return []
    e0, n0 = tr.transform(p.lon, p.lat)
    out = {}
    for family, arr in (('neighbor', p.neighbors or []),
                        ('link', [z.pano for z in (p.links or [])]),
                        ('historical', p.historical or [])):
        for q in arr:
            if q.lat is None or q.lon is None or not q.id or is_third_party_panoid(str(q.id)):
                continue
            e, n = tr.transform(q.lon, q.lat)
            if math.hypot(e - e0, n - n0) <= 10:
                item = out.setdefault(str(q.id), {'families': set(), 'listed_EN': [e, n]})
                item['families'].add(family)
    return [{'provider_id': k, 'families': sorted(v['families']), 'listed_EN': v['listed_EN']}
            for k, v in sorted(out.items())]


def panoramax_safe(seed, meter):
    """Existing Panoramax route with safe unknown-FOV count."""
    to_wgs = Transformer.from_crs(2056, 4326, always_xy=True)
    corners = [to_wgs.transform(seed['E'] + dx, seed['N'] + dy)
               for dx in (-other.SEARCH_RADIUS_M, other.SEARCH_RADIUS_M)
               for dy in (-other.SEARCH_RADIUS_M, other.SEARCH_RADIUS_M)]
    lons, lats = zip(*corners)
    url = 'https://api.panoramax.xyz/api/search?bbox=' + ','.join(f'{v:.6f}' for v in
        (min(lons), min(lats), max(lons), max(lats))) + '&limit=500'
    items, page = [], 0
    while url and page < 5:
        data = json.loads(meter.get('panoramax', seed['seed_id'], url, 'json'))
        items.extend(data.get('features', []))
        url = next((x.get('href') for x in data.get('links', []) if x.get('rel') == 'next'), None)
        page += 1
    rows = []
    for f in items:
        props = f.get('properties') or {}
        io = props.get('pers:interior_orientation') or {}
        coords = f.get('geometry', {}).get('coordinates') or []
        if len(coords) < 2:
            continue
        captured = props.get('datetime')
        fov = io.get('field_of_view')
        is_pano = True if fov == 360 else (False if fov is not None else None)
        rows.append({'provider': 'panoramax', 'provider_id': str(f.get('id')),
                     'collection_id': f.get('collection'), 'lon': coords[0], 'lat': coords[1],
                     'captured_at': captured, 'year': int(str(captured)[:4]) if str(captured)[:4].isdigit() else None,
                     'is_pano': is_pano, 'field_of_view': fov,
                     'panorama_status': 'full_sphere' if is_pano is True else ('not_full_sphere' if is_pano is False else 'unknown'),
                     'camera_manufacturer': io.get('camera_manufacturer'),
                     'camera_model': io.get('camera_model'), 'heading_deg': props.get('view:azimuth'),
                     'asset_url_status': 'absolute' if str(props.get('geovisio:image') or '').startswith('http') else 'unresolved',
                     'visibility': props.get('geovisio:visibility')})
    return rows, {'returned': len(rows), 'pages': page, 'complete': not bool(url),
                  'panoramic': sum(x['is_pano'] is True for x in rows)}


def run():
    plan, cache = load_inputs()
    frame = json.loads(Path(cache['frame']['path']).read_text())
    selected = {r['seed_id']: r for r in frame['seeds'] if r['seed_id'] in {a['seed_id'] for a in cache['anchors']}}
    if len(selected) != 72 or digest(cache['frame']['path']) != cache['frame']['sha256']:
        raise RuntimeError('frozen seed frame changed')
    frozen_sources = sources(plan, cache)
    OUT.mkdir(parents=True, exist_ok=True)
    freeze = OUT / 'source_freeze.json'
    contract = {'schema': 'step9_repeat_collection_source_freeze_v1',
                'sources': frozen_sources, 'allocation_sha256': cache['allocation']['sha256'],
                'anchor_ids': [a['seed_id'] for a in cache['anchors']],
                'limits': {'http_attempts': MAX_HTTP, 'response_bytes': MAX_BYTES,
                           'single_response_bytes': MAX_SINGLE, 'wall_seconds': MAX_WALL,
                           'requests_per_second': RPS, 'min_free_gib': MIN_FREE_GIB,
                           'automatic_retries': 0}, 'network_scope': 'metadata only'}
    if freeze.exists() and json.loads(freeze.read_text()) != contract:
        raise RuntimeError('source freeze changed; cannot resume old collection ledger')
    if not freeze.exists():
        atomic_json(freeze, contract)
    lock = (OUT / 'process.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    spec = importlib.util.spec_from_file_location('zug_acquisition', REPO / 'scripts/zug_wsl/acquisition.py')
    runtime = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime)
    db = sqlite3.connect(OUT / 'request_ledger.sqlite')
    db.row_factory = sqlite3.Row
    db.executescript('create table if not exists state(key text primary key,value text); '
                   'create table if not exists requests(key text,attempt integer,url text,status integer,charged_bytes integer,created text,provider text,path text,sha256 text,headers text,primary key(key,attempt));')
    args = SimpleNamespace(max_requests=MAX_HTTP, max_gib=MAX_BYTES / 2**30,
                           response_mib=MAX_SINGLE / 2**20, min_free_gib=MIN_FREE_GIB,
                           retries=1, rps=RPS)
    session = runtime.Session(db, OUT, args)
    geo = load_geo()
    tr = Transformer.from_crs(4326, 2056, always_xy=True)
    stopped = json.loads((OUT / 'provider_stops.json').read_text()) if (OUT / 'provider_stops.json').exists() else {}

    class Meter:
        queries = None
        def get(self, source, seed_id, url, suffix):
            session.provider = source
            session.context = 'step9_repeat_metadata'
            response = session.get(url)
            self.queries.append({'provider': source, 'seed_id': seed_id,
                                 'request_key': response._zug_request_key, 'attempt': response._zug_attempt,
                                 'body_path': str(session.last_path), 'body_sha256': hashlib.sha256(response.content).hexdigest(),
                                 'body_bytes': len(response.content)})
            return response.content
    meter = Meter()

    def latest_code(provider):
        q = db.execute('select status from requests where provider=? order by created desc limit 1', (provider,)).fetchone()
        return int(q[0]) if q and q[0] is not None else None

    def counts():
        return db.execute('select count(*),coalesce(sum(charged_bytes),0) from requests').fetchone()

    start = time.monotonic()
    def timeout(_sig, _frame):
        raise TimeoutError('30-minute collection wall cap')
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(MAX_WALL)
    results = OUT / 'metadata'
    results.mkdir(exist_ok=True)
    def save(task, provider, seed_ids, fn):
        p = results / (task + '.json')
        if p.exists() or provider in stopped:
            return False
        before = counts()
        meter.queries = []
        row = {'schema': 'step9_repeat_metadata_task_v1', 'task': task, 'provider': provider,
               'seed_ids': sorted(seed_ids), 'started_utc': now(), 'status': 'running'}
        stop_all = False
        try:
            payload = fn()
            row.update(payload)
            row['status'] = payload.get('status', 'complete')
        except Exception as ex:
            code = latest_code(provider)
            row.update(status='blocked' if code in (401, 403, 429) else 'failed',
                       http_status=code, error_class=type(ex).__name__,
                       error='access denied/cooldown' if code in (401, 403, 429) else 'transport, budget or parse failure')
            if isinstance(ex, (runtime.Stop, runtime.Deferred)) and any(x in str(ex) for x in ('ceiling', 'Disk free-space floor')):
                stop_all = True
            elif code in (401, 403, 429) or isinstance(ex, (runtime.Stop, runtime.Deferred)):
                stopped[provider] = {'status': row['status'], 'http_status': code, 'at_task': task}
            else:
                stopped[provider] = {'status': 'failed_once_no_blind_retry', 'http_status': code, 'at_task': task}
            atomic_json(OUT / 'provider_stops.json', stopped)
        row['request_provenance'] = meter.queries
        row['finished_utc'] = now()
        after = counts()
        row['request_attempts_delta'] = after[0] - before[0]
        row['response_bytes_delta'] = after[1] - before[1]
        atomic_json(p, row)
        atomic_json(OUT / 'progress.json', {'updated_utc': now(), 'last_task': task,
            'elapsed_seconds': time.monotonic() - start, 'http_attempts': after[0],
            'response_bytes': after[1], 'stopped_providers': stopped})
        if stop_all:
            raise runtime.Stop('persistent HTTP, byte, or disk guard reached')
        return True

    try:
        # First resolve every uncovered official tile ID. Existing exact records are
        # in cache; the plan contains only genuinely missing IDs.
        pending = list(plan['google']['missing_exact_ids'])
        queue = [(x['provider_id'], x['anchor_ids'], 'saved_coverage') for x in pending]
        seen = {x[0] for x in queue}
        idx = 0
        while idx < len(queue):
            if time.monotonic() - start >= MAX_WALL:
                raise TimeoutError('30-minute collection wall cap')
            pid, anchor_ids, origin = queue[idx]
            idx += 1
            task = 'google_id_' + hashlib.sha256(pid.encode()).hexdigest()[:24]
            def get_google():
                from streetlevel import streetview
                session.provider = 'google'
                session.context = 'step9_repeat_google_exact_id'
                p = streetview.find_panorama_by_id(pid, download_depth=False, locale='en', session=session)
                wire = binding(session.last_path) if session.last_path else None
                if p is None or str(p.id) != pid:
                    return {'status': 'not_found_or_id_mismatch', 'requested_id': pid, 'wire': wire, 'references': []}
                records = []
                for typ in sorted({selected[s]['stl_type'] for s in anchor_ids}):
                    rec = google_record(p, anchor_ids, typ, tr, geo, wire, origin)
                    if rec:
                        records.append(rec)
                return {'status': 'complete', 'requested_id': pid, 'records': records,
                        'references': near_google_refs(p, tr), 'wire': wire}
            did = save(task, 'google', anchor_ids, get_google)
            if not did:
                if 'google' in stopped:
                    break
                prior = json.loads((results / (task + '.json')).read_text())
            else:
                prior = json.loads((results / (task + '.json')).read_text())
            if prior['status'] == 'complete':
                for ref in prior.get('references', []):
                    rid = ref['provider_id']
                    e, n = ref['listed_EN']
                    valid_anchors = [sid for sid in anchor_ids if math.hypot(e - selected[sid]['E'], n - selected[sid]['N']) <= 150]
                    if rid not in seen and valid_anchors:
                        seen.add(rid)
                        queue.append((rid, valid_anchors, 'near_' + ','.join(ref['families'])))
        # Only the frozen missing provider/anchor tasks are queried. Round-robin
        # by point round, area/type and provider to preserve broad early coverage.
        lookup = sorted(plan['missing_anchor_provider_lookups'],
                        key=lambda r: (int(r['seed_id'].rsplit('-P', 1)[1]), int(selected[r['seed_id']]['stl_type']),
                                       r['area_id'], r['seed_id'], r['provider']))
        from streetlevel import lookaround
        for item in lookup:
            if time.monotonic() - start >= MAX_WALL:
                raise TimeoutError('30-minute collection wall cap')
            sid, provider = item['seed_id'], item['provider']
            seed = selected[sid]
            task = provider + '_' + sid
            if provider == 'apple':
                def fetch_apple():
                    session.provider = 'apple'; session.context = 'step9_repeat_apple_tile'
                    tile = lookaround.get_coverage_tile_by_latlon(seed['lat'], seed['lon'], session=session)
                    wire = binding(session.last_path)
                    rows = []
                    for p in tile.panos:
                        check = geocheck(p.lon, p.lat, seed['stl_type'], tr, geo)
                        d = math.hypot(check['E'] - seed['E'], check['N'] - seed['N'])
                        if d <= 150:
                            rows.append({'provider': 'apple', 'provider_id': str(p.id) + '_' + str(p.build_id),
                                'capture_date': date_record(p.date), 'E': check['E'], 'N': check['N'],
                                'lat': float(p.lat), 'lon': float(p.lon), 'distance_to_anchor_m': d,
                                'position_checks': check, 'panorama_verified': True,
                                'coverage_type': getattr(getattr(p, 'coverage_type', None), 'name', None),
                                'build_id': str(p.build_id), 'sequence_id': None, 'campaign_id': None})
                    return {'status': 'complete', 'wire': wire, 'records': rows, 'returned_within150m': len(rows)}
                save(task, provider, [sid], fetch_apple)
            else:
                def fetch_other():
                    if provider == 'bing':
                        rows, info = other.bing(seed, meter, refine=False)
                    elif provider == 'mapillary':
                        rows, info = other.mapillary(seed, meter)
                    else:
                        rows, info = panoramax_safe(seed, meter)
                    filtered = []
                    for r in rows:
                        if r.get('lat') is None or r.get('lon') is None:
                            continue
                        check = geocheck(r['lon'], r['lat'], seed['stl_type'], tr, geo)
                        d = math.hypot(check['E'] - seed['E'], check['N'] - seed['N'])
                        if d <= other.SEARCH_RADIUS_M:
                            r['position_checks'] = check
                            r['distance_to_anchor_m'] = d
                            r['anchor_id'] = sid
                            filtered.append(r)
                    return {'status': 'complete' if info.get('complete') else 'partial',
                            'search_info': info, 'records': filtered,
                            'eligible_panorama_count': sum(r.get('is_pano') is True and r['position_checks']['eligible_position'] for r in filtered)}
                save(task, provider, [sid], fetch_other)
    except (TimeoutError, runtime.Stop, runtime.Deferred) as ex:
        atomic_json(OUT / 'stop.json', {'at_utc': now(), 'class': type(ex).__name__, 'reason': str(ex)[:160]})
    finally:
        signal.alarm(0)
        files = sorted(results.glob('*.json'))
        status = Counter()
        for p in files:
            r = json.loads(p.read_text())
            status[r['provider'] + ':' + r['status']] += 1
        q, b = counts()
        summary = {'schema': 'step9_repeat_metadata_collection_summary_v1',
                   'updated_utc': now(), 'source_freeze': binding(freeze),
                   'http_attempts': q, 'response_bytes': b,
                   'elapsed_seconds_this_process': time.monotonic() - start,
                   'task_count': len(files), 'status_counts': dict(status),
                   'provider_stops': stopped, 'image_downloads': 0,
                   'limits': contract['limits'],
                   'scope': 'metadata only; candidate population requires subsequent dedup, position/date/panorama/exposure checks'}
        atomic_json(OUT / 'summary.json', summary)
        print(json.dumps(summary))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--execute', action='store_true')
    args = p.parse_args()
    if args.dry_run == args.execute:
        raise SystemExit('choose exactly one of --dry-run or --execute')
    plan, cache = load_inputs()
    if args.dry_run:
        print(json.dumps({'source_sha256': digest(__file__), 'plan_sha256': digest(PLAN),
            'cache_sha256': digest(CACHE), 'google_missing_exact_ids': plan['google']['missing_exact_id_count'],
            'other_missing_lookup_count': plan['logical_lookup_count'],
            'limits': {'http_attempts': MAX_HTTP, 'response_bytes': MAX_BYTES,
                       'wall_seconds': MAX_WALL, 'rps': RPS}, 'network_requests': 0}))
    else:
        run()


if __name__ == '__main__':
    main()
