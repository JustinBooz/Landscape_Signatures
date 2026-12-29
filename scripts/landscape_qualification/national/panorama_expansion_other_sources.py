#!/usr/bin/env python3
"""Bounded, resumable Mapillary metadata expansion at new official-STL areas.

This is a metadata discovery instrument. It never downloads imagery or reads
model outputs. Candidate quartets remain conditional on later image eligibility,
common rendering and independent visual review.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import math
import os
import re
import signal
import sqlite3
import sys
import time
from pathlib import Path

import mercantile
import requests
from pyproj import Transformer
from scipy.spatial import cKDTree
from shapely.geometry import Point

ROOT = Path('/home/jubooz/landscape_signatures')
BASE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex')
OUT = BASE / 'panorama_repeat_expansion_20261229/other_sources'
OLD = BASE / 'other_panorama_sources_full_20261229'
SEEDS = BASE / 'apple_google_repeat_harvest_20261229/seeds.json'
PRIOR = BASE / 'panorama_repeat_expansion_20261229/prior_effect_exposed_captures.json'
OLD_PAIRS = BASE / 'panorama_quantity_matched_20261229/other_provider_repeat_flat_catalog.jsonl'
MAX_HTTP = 2000
MAX_BYTES = 256 << 20
MAX_SINGLE = 16 << 20
MAX_WALL = 1800
MIN_INTERVAL = 1.0
RADIUS = 500
OFFSETS = ((0, 0), (300, 0), (150, 260))


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def binding(path: Path) -> dict:
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': digest(path)}


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    os.replace(tmp, path)


def guard_and_old():
    sys.path.insert(0, str(ROOT / 'scripts/landscape_qualification/national'))
    import other_panorama_sources as other
    guard = other.geometry_guard()
    old = json.loads(SEEDS.read_text())['seeds']
    return other, guard, old


def prepare() -> dict:
    other, guard, old = guard_and_old()
    allowed, reserved, human, polys, tree = guard
    by_type = collections.defaultdict(list)
    for feature_id, typ, name, geom in [(i + 1, t, None, g) for i, (t, g) in enumerate(polys)]:
        xmin, ymin, xmax, ymax = geom.bounds
        for x in range(math.ceil(xmin / 1000) * 1000, math.floor(xmax / 1000) * 1000 + 1, 1000):
            for y in range(math.ceil(ymin / 1000) * 1000, math.floor(ymax / 1000) * 1000 + 1, 1000):
                if not geom.contains(Point(x, y)):
                    continue
                for rot in range(4):
                    points = []
                    for dx, dy in OFFSETS:
                        if rot == 0: xx, yy = x + dx, y + dy
                        elif rot == 1: xx, yy = x - dy, y + dx
                        elif rot == 2: xx, yy = x - dx, y - dy
                        else: xx, yy = x + dy, y - dx
                        points.append((xx, yy))
                    block = (x // 10000, y // 10000)
                    if any((xx // 10000, yy // 10000) != block for xx, yy in points):
                        continue
                    pp = [Point(xx, yy) for xx, yy in points]
                    if not all(geom.contains(p) and allowed.contains(p) and
                               min((p.distance(h) for h in human), default=float('inf')) > 1000
                               for p in pp):
                        continue
                    if any({polys[int(j)][0] for j in tree.query(p) if polys[int(j)][1].covers(p)} != {typ}
                           for p in pp):
                        continue
                    if min(p.distance(r) for p in pp for r in reserved) <= 2500:
                        continue
                    by_type[typ].append({'feature_id': feature_id, 'block': block,
                                         'points': points, 'reserved_distance_m': min(p.distance(r) for p in pp for r in reserved)})
                    break
    old_by_type = collections.defaultdict(list)
    for s in old:
        if s['seed_id'].endswith('-P1'):
            old_by_type[int(s['stl_type'])].append((float(s['E']), float(s['N'])))
    to_wgs = Transformer.from_crs('EPSG:2056', 'EPSG:4326', always_xy=True)
    areas = []
    seeds = []
    unsupported = []
    for typ in sorted(set(int(s['stl_type']) for s in old)):
        old_centers = old_by_type[typ]
        candidates = [c for c in by_type[typ] if all(math.dist(c['points'][0], p) >= 10000 for p in old_centers)]
        candidates.sort(key=lambda c: (-min(math.dist(c['points'][0], p) for p in old_centers),
                                        -c['reserved_distance_m'], c['block'], c['feature_id'], c['points']))
        chosen = []
        for c in candidates:
            if all(math.dist(c['points'][0], p['points'][0]) >= 10000 and c['block'] != p['block'] for p in chosen):
                chosen.append(c)
            if len(chosen) == 2:
                break
        if not chosen:
            unsupported.append({'stl_type': typ, 'reason': 'no additional qualified area at least 10 km from old anchors'})
        for n, c in enumerate(chosen, 1):
            area_id = f'STL{typ:02d}-X{n}'
            areas.append({'area_id': area_id, 'stl_type': typ, 'block_id': f'{c["block"][0]}:{c["block"][1]}',
                          'feature_id': c['feature_id'], 'min_reserved_distance_m': c['reserved_distance_m'],
                          'min_old_area_separation_m': min(math.dist(c['points'][0], p) for p in old_centers)})
            for j, (e, nn) in enumerate(c['points'], 1):
                lon, lat = to_wgs.transform(e, nn)
                seeds.append({'seed_id': f'{area_id}-P{j}', 'area_id': area_id, 'stl_type': typ,
                              'E': e, 'N': nn, 'lat': lat, 'lon': lon, 'block_id': areas[-1]['block_id'],
                              'search_anchor_only': True})
    assert len(seeds) <= 186
    document = {'schema': 'other_panorama_expansion_seeds_v1', 'areas': areas, 'seeds': seeds,
                'unsupported': unsupported, 'selection': 'official STL 1 km grid, three points per area, at least 10 km from previous same-type anchors and each chosen new area; no model outcomes'}
    write_json(OUT / 'seeds.json', document)
    summarize_saved_apple()
    return document


def summarize_saved_apple() -> None:
    """Mine the existing all-186-seed qualified Apple pair summary, not raw tiles."""
    compact = BASE / 'apple_google_repeat_harvest_20261229/compact_candidates_v1.json'
    coverage = BASE / 'apple_google_repeat_harvest_20261229/metadata_coverage_all186_v1.json'
    viewpoint = BASE / 'panorama_quantity_matched_20261229/matched_views_r1/viewpoint_qc.json'
    pairs = json.loads(compact.read_text())['apple_temporal_primary_pairs']
    cover = json.loads(coverage.read_text())
    review = json.loads(viewpoint.read_text())
    prior = set(json.loads(PRIOR.read_text())['capture_keys'])
    qc = {frozenset(p['members']): p for p in review['pairs']}
    by = collections.defaultdict(list)
    for p in pairs:
        keys = ['apple:' + p['a_id'], 'apple:' + p['b_id']]
        dates = [p['a_date']['value'], p['b_date']['value']]
        coords = [p['a_EN'], p['b_EN']]
        order = sorted(range(2), key=lambda i: dates[i])
        keys, dates, coords = [[v[i] for i in order] for v in (keys, dates, coords)]
        mid = [(coords[0][i] + coords[1][i]) / 2 for i in (0, 1)]
        label = qc.get(frozenset(keys), {}).get('same_physical_road_level_visual')
        record = {'capture_keys': keys, 'capture_dates': dates, 'ordered_months': [v[:7] for v in dates],
                  'coordinates_EN': coords, 'center_EN': mid, 'same_place_offset_m': p['distance_m'],
                  'stl_type': p['stl_type'], 'road_level_visual': label, 'source_metadata_path': p['path']}
        by[(p['stl_type'], *record['ordered_months'])].append(record)
    quartets = []
    for group, pp in by.items():
        for i, a in enumerate(pp):
            for b in pp[i + 1:]:
                keys = a['capture_keys'] + b['capture_keys']
                sep = math.dist(a['center_EN'], b['center_EN'])
                if len(set(keys)) != 4 or sep < 100 or a['road_level_visual'] != 'yes' or b['road_level_visual'] != 'yes':
                    continue
                quartets.append({'stl_type': group[0], 'ordered_months': list(group[1:]),
                                 'capture_keys': keys, 'place_separation_m': sep, 'places': [a, b],
                                 'prior_effect_exposed_count': len(set(keys) & prior)})
    write_json(OUT / 'apple_saved_yield.json', {
        'schema': 'apple_saved_metadata_quartet_yield_v1',
        'sources': [binding(p) for p in (compact, coverage, viewpoint, PRIOR)],
        'seed_count': cover['seed_count'], 'eligible_apple_observations': cover['eligible_apple_observations_total_with_tile_overlap'],
        'qualified_repeat_pairs': len(pairs), 'road_level_yes_pairs': sum(p['road_level_visual'] == 'yes' for pp in by.values() for p in pp),
        'same_month_four_capture_quartets_100m_plus': len(quartets),
        'new_quartets_without_any_prior_effect_exposed_capture': sum(q['prior_effect_exposed_count'] == 0 for q in quartets),
        'quartets': quartets,
        'limitation': 'The frozen 186-seed Apple source summary finds only 36 qualified long-gap pairs; raw tiles may include more observations but no additional qualified pair is established by this saved all-seed harvest. Apple build IDs and tile availability do not prove complete historical coverage.'})


def old_tile_cache() -> dict:
    db = sqlite3.connect(f'file:{OLD / "request_ledger.sqlite"}?mode=ro', uri=True)
    result = {}
    for url, path, sha, status in db.execute("SELECT url,path,sha256,status FROM requests WHERE provider='mapillary'"):
        match = re.search(r'/14/(\d+)/(\d+)', url)
        if status == 200 and match and path:
            result[(int(match[1]), int(match[2]))] = (OLD / path, sha)
    db.close()
    return result


def token_value() -> str:
    token = os.environ.get('MAPILLARY_TOKEN')
    if not token:
        env = ROOT / '.env'
        if env.exists():
            for line in env.read_text().splitlines():
                if line.startswith('MAPILLARY_TOKEN='):
                    token = line.split('=', 1)[1].strip().strip('"').strip("'")
                    break
    if not token:
        raise RuntimeError('Mapillary credential unavailable')
    return token


def init_ledger():
    db = sqlite3.connect(OUT / 'request_ledger.sqlite')
    db.execute('CREATE TABLE IF NOT EXISTS requests (tile_x INTEGER, tile_y INTEGER, started_utc TEXT, status INTEGER, charged_bytes INTEGER, sha256 TEXT, body_path TEXT, error_class TEXT, PRIMARY KEY(tile_x,tile_y))')
    db.commit()
    return db


def tile_body(x, y, old_cache, db, token, meter):
    key = (x, y)
    if key in old_cache:
        path, sha = old_cache[key]
        if path.exists() and digest(path) == sha:
            meter['old_cache_hits'] += 1
            return path.read_bytes()
    row = db.execute('SELECT status,sha256,body_path FROM requests WHERE tile_x=? AND tile_y=?', key).fetchone()
    if row and row[0] == 200 and row[2]:
        path = Path(row[2])
        if path.exists() and digest(path) == row[1]:
            meter['new_cache_hits'] += 1
            return path.read_bytes()
    if row:
        raise RuntimeError('A prior incomplete or failed tile request requires a diagnosed targeted retry')
    calls, bytes_used = db.execute('SELECT count(*),coalesce(sum(charged_bytes),0) FROM requests').fetchone()
    if calls >= MAX_HTTP or bytes_used >= MAX_BYTES or time.monotonic() - meter['start'] >= MAX_WALL:
        raise RuntimeError('registered request, response-byte, or wall ceiling')
    wait = MIN_INTERVAL - (time.monotonic() - meter['last_request'])
    if wait > 0: time.sleep(wait)
    meter['last_request'] = time.monotonic()
    db.execute('INSERT INTO requests (tile_x,tile_y,started_utc,status,charged_bytes) VALUES (?,?,?,?,?)',
               (x, y, dt.datetime.now(dt.timezone.utc).isoformat(), None, 0))
    db.commit()
    url = f'https://tiles.mapillary.com/maps/vtp/mly1_public/2/14/{x}/{y}?access_token={token}'
    body = bytearray(); status = None; error = None
    try:
        with requests.get(url, stream=True, timeout=30, headers={'User-Agent': 'SwissLandscapeSignatures-metadata/1'}) as response:
            status = response.status_code
            for chunk in response.iter_content(1 << 16):
                body.extend(chunk)
                if len(body) > MAX_SINGLE or bytes_used + len(body) > MAX_BYTES:
                    raise RuntimeError('single-response or cumulative byte ceiling')
        if status != 200:
            raise RuntimeError(f'provider HTTP status {status}')
    except Exception as exc:
        error = type(exc).__name__
    raw = bytes(body)
    path = OUT / 'responses' / f'z14_{x}_{y}.pbf'
    if raw:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    db.execute('UPDATE requests SET status=?,charged_bytes=?,sha256=?,body_path=?,error_class=? WHERE tile_x=? AND tile_y=?',
               (status, len(raw), hashlib.sha256(raw).hexdigest() if raw else None,
                str(path) if raw else None, error, x, y))
    db.commit()
    meter['new_requests'] += 1
    meter['new_response_bytes'] += len(raw)
    if error:
        raise RuntimeError(f'Mapillary tile {x}/{y} failed ({error}, status {status}); no automatic retry')
    return raw


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    import fcntl
    with (OUT / 'process.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        seeds_doc = json.loads((OUT / 'seeds.json').read_text())
        seeds = seeds_doc['seeds']
        other, guard, _ = guard_and_old()
        src = Path(__file__)
        sources = [src, OUT / 'seeds.json', SEEDS, PRIOR, OLD_PAIRS, ROOT / 'graph_pipeline/outputs_v2_vitl_multilevel_axes_20261002/territories/territories.json',
                   BASE / 'apple_google_repeat_harvest_20261229/excluded_human_sites.json',
                   ROOT / 'geodata/STL/landschaftstypologie_extracted/Shape/Landschaftstypologie_Schweiz.shp',
                   OLD / 'request_ledger.sqlite']
        freeze = {'schema': 'other_panorama_expansion_freeze_v1', 'inputs': [binding(p) for p in sources],
                  'limits': {'max_http': MAX_HTTP, 'max_response_bytes': MAX_BYTES, 'max_single_response_bytes': MAX_SINGLE,
                             'max_wall_seconds': MAX_WALL, 'min_interval_seconds': MIN_INTERVAL, 'automatic_retries': 0},
                  'seed_count': len(seeds), 'provider': 'Mapillary z14 public panorama metadata',
                  'old_cache_reuse': True, 'no_image_downloads': True}
        fp = OUT / 'source_freeze_r2.json'
        if fp.exists() and json.loads(fp.read_text()) != freeze:
            raise RuntimeError('source or input freeze changed')
        if not fp.exists(): write_json(fp, freeze)
        db = init_ledger(); old_cache = old_tile_cache(); token = token_value()
        # The established decoder imports its token from the environment.
        # Keep the value in memory only; receipts contain tile coordinates.
        os.environ['MAPILLARY_TOKEN'] = token
        from mercantile import tiles
        sys.path.insert(0, str(ROOT / 'scripts/archive_ingestion'))
        from mapillary_census import _decode_tile
        to_wgs = Transformer.from_crs('EPSG:2056', 'EPSG:4326', always_xy=True)
        to_lv95 = Transformer.from_crs('EPSG:4326', 'EPSG:2056', always_xy=True)
        meter = {'start': time.monotonic(), 'last_request': 0.0, 'old_cache_hits': 0,
                 'new_cache_hits': 0, 'new_requests': 0, 'new_response_bytes': 0}
        status = 'complete'; reason = None
        signal.signal(signal.SIGALRM, lambda _signum, _frame: (_ for _ in ()).throw(TimeoutError('1720-second query alarm')))
        signal.alarm(1720)
        for seed in seeds:
            target = OUT / 'sites' / f'{seed["seed_id"]}.json'
            if target.exists(): continue
            corners = [to_wgs.transform(seed['E'] + dx, seed['N'] + dy)
                       for dx in (-RADIUS, RADIUS) for dy in (-RADIUS, RADIUS)]
            lon, lat = zip(*corners)
            tilelist = list(tiles(min(lon), min(lat), max(lon), max(lat), 14))
            found = {}; used = []
            try:
                for tile in tilelist:
                    raw = tile_body(tile.x, tile.y, old_cache, db, token, meter)
                    decoded = _decode_tile((tile.x, tile.y, raw))
                    if decoded['error']:
                        raise RuntimeError('Mapillary vector tile decode error')
                    used.append([tile.x, tile.y])
                    for rec in decoded['records']:
                        pid = str(rec[0])
                        if pid in found or not rec[5]: continue
                        e, n = to_lv95.transform(rec[1], rec[2])
                        if math.hypot(e - seed['E'], n - seed['N']) > RADIUS:
                            continue
                        ts = rec[3]
                        captured = dt.datetime.fromtimestamp(ts / 1000, dt.timezone.utc).isoformat() if ts > 0 else None
                        item = {'provider': 'mapillary', 'provider_id': pid, 'lon': rec[1], 'lat': rec[2],
                                'captured_at': captured, 'year': int(captured[:4]) if captured else None,
                                'sequence_id': rec[4], 'is_pano': bool(rec[5]), 'creator_id': rec[8],
                                'organization_id': rec[9], 'seed_id': seed['seed_id'], 'stl_type': seed['stl_type']}
                        item.update(other.classify(item['lon'], item['lat'], seed, guard))
                        if item['eligible_geography']:
                            found[pid] = item
                write_json(target, {'schema': 'other_panorama_expansion_site_v1', 'seed': seed,
                                    'status': 'complete', 'tiles': used, 'eligible_panoramas': list(found.values()),
                                    'returned_eligible_count': len(found)})
            except Exception as exc:
                status = 'partial'; reason = str(exc)[:200]
                write_json(target, {'schema': 'other_panorama_expansion_site_v1', 'seed': seed,
                                    'status': 'partial', 'tiles_complete': used,
                                    'error_class': type(exc).__name__, 'eligible_panoramas': list(found.values())})
                break
            q, bytes_now = db.execute('SELECT count(*),coalesce(sum(charged_bytes),0) FROM requests').fetchone()
            write_json(OUT / 'progress.json', {'completed_seeds': len(list((OUT / 'sites').glob('*.json'))),
                        'planned_seeds': len(seeds), 'new_http_attempts': q, 'charged_response_bytes': bytes_now,
                        'old_cache_hits': meter['old_cache_hits'], 'new_cache_hits': meter['new_cache_hits'],
                        'elapsed_wall_seconds_this_process': time.monotonic() - meter['start']})
        signal.alarm(0)
        db.close()
        analyze()
        write_json(OUT / 'final.json', {'schema': 'other_panorama_expansion_final_v1', 'status': status,
                    'reason': reason, 'planned_seeds': len(seeds), 'new_http_attempts': meter['new_requests'],
                    'charged_response_bytes': meter['new_response_bytes'], 'old_cache_hits': meter['old_cache_hits'],
                    'new_cache_hits': meter['new_cache_hits'], 'elapsed_wall_seconds_this_process': time.monotonic() - meter['start'],
                    'source_freeze': binding(fp), 'quartets': binding(OUT / 'candidate_quartets.json')})


def analyze():
    prior = set(json.loads(PRIOR.read_text())['capture_keys'])
    rows = {}
    for path in sorted((OUT / 'sites').glob('*.json')):
        doc = json.loads(path.read_text())
        if doc['status'] != 'complete': continue
        for r in doc['eligible_panoramas']:
            rows.setdefault((r['provider'], r['provider_id']), r)
    # Existing all-provider long-gap candidates are retained separately; this
    # function scores only newly searched Mapillary areas.
    rr = [r for r in rows.values() if r.get('captured_at')]
    pairs = []
    if rr:
        tree = cKDTree([(r['lv95_e'], r['lv95_n']) for r in rr])
        for i, j in tree.query_pairs(10.0):
            a, b = rr[i], rr[j]
            if a['stl_type'] != b['stl_type'] or a['provider_id'] == b['provider_id']: continue
            da = dt.datetime.fromisoformat(a['captured_at']); db = dt.datetime.fromisoformat(b['captured_at'])
            if da > db: a, b, da, db = b, a, db, da
            if (db - da).total_seconds() < 365 * 86400: continue
            pa = (a['lv95_e'], a['lv95_n']); pb = (b['lv95_e'], b['lv95_n'])
            pairs.append({'capture_keys': [f'mapillary:{a["provider_id"]}', f'mapillary:{b["provider_id"]}'],
                          'ordered_months': [a['captured_at'][:7], b['captured_at'][:7]],
                          'capture_dates': [a['captured_at'], b['captured_at']], 'provider': 'mapillary',
                          'stl_type': a['stl_type'], 'offset_m': math.dist(pa, pb),
                          'center_EN': [(pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2],
                          'sequence_ids': [a['sequence_id'], b['sequence_id']],
                          'creator_ids': [a['creator_id'], b['creator_id']],
                          'organization_ids': [a['organization_id'], b['organization_id']],
                          'sources': [a, b], 'origin': 'new_expansion'})
    old_pairs = {}
    with OLD_PAIRS.open() as f:
        for line in f:
            q = json.loads(line)
            for place in (q['place_a'], q['place_b']):
                keys = [f'{q["provider"]}:{x}' for x in place['capture_ids']]
                if len(keys) != 2 or set(keys) & prior:
                    continue
                key = tuple(keys)
                old_pairs.setdefault(key, {'capture_keys': keys, 'ordered_months': place['months'],
                    'capture_dates': place['capture_dates'], 'provider': q['provider'], 'stl_type': q['stl_type'],
                    'offset_m': place['offset_m'], 'center_EN': place['center_EN'],
                    'sequence_ids': [s.get('sequence_id') for s in place['sources']],
                    'creator_ids': [s.get('creator_id') for s in place['sources']],
                    'organization_ids': [s.get('organization_id') for s in place['sources']],
                    'sources': place['sources'], 'origin': 'saved_prior_other_source'})
    pairs.extend(old_pairs.values())
    groups = collections.defaultdict(list)
    for p in pairs:
        if set(p['capture_keys']) & prior:
            continue
        groups[(p['provider'], p['stl_type'], *p['ordered_months'])].append(p)
    quartets = []
    for group, pp in sorted(groups.items()):
        pp.sort(key=lambda p: (p['offset_m'], p['center_EN'], p['capture_keys']))
        for i, a in enumerate(pp):
            for b in pp[i + 1:]:
                if len(set(a['capture_keys'] + b['capture_keys'])) != 4: continue
                sep = math.dist(a['center_EN'], b['center_EN'])
                if sep < 100: continue
                quartets.append({'provider': group[0], 'stl_type': group[1], 'ordered_months': list(group[2:]),
                                 'place_separation_m': sep, 'distance_band_m': '100-500' if sep <= 500 else ('500-2000' if sep <= 2000 else 'over_2000'),
                                 'place_a': a, 'place_b': b, 'capture_keys': a['capture_keys'] + b['capture_keys'],
                                 'same_acquisition_sequences': a['sequence_ids'] == b['sequence_ids'],
                                 'contains_new_expansion_place': a['origin'] == 'new_expansion' or b['origin'] == 'new_expansion',
                                 'known_tunnel_status': 'unknown_until_image_review',
                                 'image_resolution_status': 'unmeasured; apply matched-resolution condition later'})
    quartets.sort(key=lambda q: (q['distance_band_m'] != '100-500', q['stl_type'], q['ordered_months'],
                                 q['place_separation_m'], q['capture_keys']))
    out = {'schema': 'other_panorama_expansion_candidates_v1', 'source': 'new Mapillary z14 tile metadata at frozen new official-STL areas plus previously qualified other-source places',
           'bindings': [binding(p) for p in (PRIOR, OLD_PAIRS)],
           'prior_effect_exposed_capture_count': len(prior),
           'unique_new_eligible_capture_ids': len(rows), 'same_place_long_gap_pairs': len(pairs),
           'exact_month_two_place_quartets': len(quartets), 'group_counts': [
               {'provider': k[0], 'stl_type': k[1], 'ordered_months': list(k[2:]), 'pairs': len(v)}
               for k, v in sorted(groups.items())], 'quartets': quartets,
           'qualification':'metadata candidate only; >=365 days, <=10 m same-place, >=100 m between places, exact ordered months, same official STL and protected geography; excludes all 59 prior effect-exposed capture IDs. No imagery or source-resolution gate. Independence of acquisition campaigns and image content remains to be assessed.'}
    write_json(OUT / 'candidate_quartets.json', out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['prepare', 'run', 'analyze'])
    args = parser.parse_args()
    if args.mode == 'prepare':
        d = prepare()
        print(json.dumps({'new_areas': len(d['areas']), 'new_seeds': len(d['seeds']), 'unsupported_types': len(d['unsupported'])}))
    elif args.mode == 'run': run()
    else: analyze()
