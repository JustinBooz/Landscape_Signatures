#!/usr/bin/env python3
"""Frozen, metadata-qualified Google repeat imagery and visual-review sheets.

The existing panorama_expansion_collect tile transport is reused unchanged.
Only exact IDs in the outcome-blind Step 9 quartet manifest enter this plan.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

from PIL import Image, ImageDraw
from streetlevel.streetview.parse import parse_panorama_id_response

REPO = Path(__file__).resolve().parents[3]
BASE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_repeat_validation_20261230')
DISCOVERY = BASE / 'discovery'
OUT = BASE / 'images'
TILE_SOURCE = REPO / 'scripts/landscape_qualification/national/panorama_expansion_collect.py'
TRANSPORT = REPO / 'scripts/zug_wsl/acquisition.py'
MAX_REQUESTS = 3312
MAX_BYTES = 2 << 30
MAX_WALL_SECONDS = 3600
SHEET_COLUMNS = 4
SHEET_ROWS = 8


def sha(data):
    return hashlib.sha256(data).hexdigest()


def binding(path):
    p = Path(path)
    raw = p.read_bytes()
    return {'path': str(p.resolve()), 'bytes': len(raw), 'sha256': sha(raw)}


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + '\n')
    os.replace(temp, path)


def read_bound(path, expected):
    b = binding(path)
    if b != expected:
        raise RuntimeError('frozen input changed: ' + str(path))
    return json.loads(Path(path).read_text())


def tile_module():
    spec = importlib.util.spec_from_file_location('step9_existing_google_tile_route', TILE_SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def candidate_order(quartets):
    primary, other = [], []
    seen_primary, seen_other = set(), set()
    for q in quartets:
        if q['provider'] != 'google' or q['matching_policy'] != 'source_precision' or q['band'] != 'primary_100_500m':
            continue
        target = primary if q['temporal_arm'] == 'primary_same_month_long_gap' else other
        seen = seen_primary if target is primary else seen_other
        for key in q['place_a_pair'] + q['place_b_pair']:
            if key not in seen:
                target.append(key)
                seen.add(key)
    return primary + [key for key in other if key not in seen_primary], set(primary)


def exact_metadata(obs, source_cache):
    path = Path(obs['source_record'])
    doc = source_cache.setdefault(str(path), json.loads(path.read_text()))
    pid = obs['provider_id']
    if path.name == 'progress.json':
        matches = [r for r in doc['observations'].values() if r['id'] == pid]
        if len(matches) != 1:
            raise RuntimeError('cached exact ID missing or ambiguous: ' + pid)
        r = matches[0]
        sizes = r['image_sizes']
        tile = {'x': int(r['tile_size']['width']), 'y': int(r['tile_size']['height'])}
        wire = r['detail_wire']
    else:
        matches = [r for r in doc.get('records', []) if r['provider_id'] == pid]
        if len(matches) != 1:
            raise RuntimeError('collected exact ID missing or ambiguous: ' + pid)
        r = matches[0]
        wire = r['detail_wire']
        raw_path = Path(wire['path'])
        raw = raw_path.read_bytes()
        if len(raw) != wire['bytes'] or sha(raw) != wire['sha256'] or not raw.startswith(b")]}'\n"):
            raise RuntimeError('exact Google metadata wire binding failed: ' + pid)
        p = parse_panorama_id_response(json.loads(raw[5:]))
        if p is None or str(p.id) != pid:
            raise RuntimeError('exact Google metadata ID mismatch: ' + pid)
        sizes = [{'width': int(v.x), 'height': int(v.y)} for v in p.image_sizes]
        tile = {'x': int(p.tile_size.x), 'y': int(p.tile_size.y)}
    normalized = [{'width': int(v['width']), 'height': int(v['height'])} for v in sizes]
    if not obs['panorama_verified'] or not any(v['width'] == 2 * v['height'] for v in normalized):
        raise RuntimeError('candidate lacks verified 2:1 panorama: ' + pid)
    if not wire or not Path(wire['path']).is_file():
        raise RuntimeError('missing exact metadata wire: ' + pid)
    return normalized, tile, wire, binding(path)


def plan():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'image_selection_plan.json').exists():
        raise RuntimeError('image selection plan already frozen')
    support_path = DISCOVERY / 'support_census.json'
    obs_path = DISCOVERY / 'normalized_observations.jsonl'
    quartet_path = DISCOVERY / 'candidate_quartets.jsonl'
    support = json.loads(support_path.read_text())
    observations = {q['key']: q for q in map(json.loads, obs_path.open())}
    quartets = [json.loads(line) for line in quartet_path.open()]
    order, primary = candidate_order(quartets)
    if len(order) != 414 or len(primary) != 61 or set(order) != set(support['google_exact_candidate_keys_in_quartets']):
        raise RuntimeError('qualified Google candidate set changed')
    source_cache = {}
    captures = {}
    selected = []
    source_bindings = {}
    wire_bindings = {}
    count = 0
    tiers = {}
    for index, key in enumerate(order, 1):
        obs = observations[key]
        if obs['provider'] != 'google' or obs['prior_effect_exposed']:
            raise RuntimeError('candidate provider/exposure mismatch: ' + key)
        sizes, tile, wire, src_binding = exact_metadata(obs, source_cache)
        source_bindings[src_binding['path']] = src_binding
        wire_bindings[wire['path']] = {'path': wire['path'], 'bytes': wire['bytes'], 'sha256': wire['sha256']}
        levels = [(i, v['width'], v['height']) for i, v in enumerate(sizes) if v['width'] == 2 * v['height']]
        eligible = [v for v in levels if v[1] >= 1024]
        level = min(eligible, key=lambda v: v[1]) if eligible else max((v for v in levels if v[1] >= 512), key=lambda v: v[1])
        z, w, h = level
        assets = math.ceil(w / tile['x']) * math.ceil(h / tile['y'])
        if assets > 8:
            raise RuntimeError('native level exceeds preregistered eight-tile cap: ' + key)
        count += assets
        tier = 'native_at_least_1024' if w >= 1024 else 'matched_512_native_under_1024'
        tiers[tier] = tiers.get(tier, 0) + 1
        captures[key] = {'provider': 'google', 'id': obs['provider_id'],
                         'image_sizes': sizes, 'tile_size': tile, 'detail_wire': wire,
                         'capture_date': obs['capture_date'], 'position_checks': obs['position_checks']}
        selected.append({'index': index, 'key': key, 'provider_id': obs['provider_id'],
                         'priority': 'primary_same_month' if key in primary else 'other_month_secondary',
                         'native_zoom': z, 'native_width': w, 'native_height': h,
                         'tile_width': tile['x'], 'tile_height': tile['y'], 'tile_count': assets,
                         'resolution_tier': tier, 'capture_date': obs['capture_date'],
                         'metadata_source': src_binding, 'exact_detail_wire': wire})
    if count > MAX_REQUESTS:
        raise RuntimeError('tile request forecast exceeds admitted generation')
    capture_path = OUT / 'capture_input.json'
    write(capture_path, {'captures': captures, 'quartets': []})
    plan_doc = {'schema': 'step9_repeat_images_plan_v1', 'scope': 'exact metadata-qualified Google IDs; no outcomes',
                'inputs': [binding(p) for p in (support_path, obs_path, quartet_path)],
                'source_bindings': [binding(p) for p in (Path(__file__), TILE_SOURCE, TRANSPORT)],
                'metadata_receipt_bindings': sorted(source_bindings.values(), key=lambda q:q['path']),
                'exact_detail_wire_bindings': sorted(wire_bindings.values(), key=lambda q:q['path']),
                'capture_input': binding(capture_path), 'captures': selected,
                'capture_count': len(selected), 'primary_capture_count': len(primary),
                'request_forecast': count, 'native_resolution_tiers': tiers,
                'limits': {'http_attempts': MAX_REQUESTS, 'response_bytes': MAX_BYTES,
                           'wall_seconds': MAX_WALL_SECONDS, 'requests_per_second': 2,
                           'min_free_gib': 40, 'automatic_retries': 0},
                'image_rule': 'smallest native 2:1 level with width >=1024; else highest native >=512; no upscaling',
                'review_rule': 'retain original JPEG tile responses, native lossless assembly and derived 1024/512 review copies'}
    write(OUT / 'image_selection_plan.json', plan_doc)
    # The pre-existing source-bound transport is frozen separately and reused as-is.
    tile_module().plan(SimpleNamespace(input=str(capture_path), out=str(OUT),
        max_requests=MAX_REQUESTS, max_bytes=MAX_BYTES, max_response_bytes=16 << 20,
        wall_seconds=MAX_WALL_SECONDS))
    tile_plan = json.loads((OUT / 'plan.json').read_text())
    actual = {q['key']: q for q in tile_plan['captures']}
    for q in selected:
        t = actual[q['key']]
        if (t['zoom'], t['width'], t['height'], t['asset_count']) != (
            q['native_zoom'], q['native_width'], q['native_height'], q['tile_count']):
            raise RuntimeError('existing tile adapter selected a different native level')
    print(json.dumps({'selection_plan': str(OUT / 'image_selection_plan.json'),
                      'capture_count': len(selected), 'primary_capture_count': len(primary),
                      'request_forecast': count, 'native_resolution_tiers': tiers,
                      'network_requests': 0}))


def verify_plan():
    p = json.loads((OUT / 'image_selection_plan.json').read_text())
    for item in p['inputs'] + p['source_bindings'] + p['metadata_receipt_bindings'] + p['exact_detail_wire_bindings'] + [p['capture_input']]:
        b = binding(item['path'])
        if b['bytes'] != item['bytes'] or b['sha256'] != item['sha256']:
            raise RuntimeError('frozen image input changed: ' + item['path'])
    return p


def fetch():
    p = verify_plan()
    if p['request_forecast'] > MAX_REQUESTS:
        raise RuntimeError('request forecast changed')
    return tile_module().fetch(SimpleNamespace(out=str(OUT)))


def assemble():
    p = verify_plan()
    tile_plan = json.loads((OUT / 'plan.json').read_text())
    by_key = {q['key']: q for q in tile_plan['captures']}
    records = []
    for q in p['captures']:
        key, pid = q['key'], q['provider_id']
        manifest_path = OUT / 'panoramas' / ('google_' + pid + '.json')
        if not manifest_path.exists():
            records.append({'index': q['index'], 'key': key, 'status': 'missing_tile_manifest'}); continue
        manifest = json.loads(manifest_path.read_text())
        c = by_key[key]
        expected = {(x,y) for x in range(math.ceil(c['width']/c['tile_width']))
                           for y in range(math.ceil(c['height']/c['tile_height']))}
        assets = manifest.get('assets', [])
        if not manifest.get('complete') or {(a['x'],a['y']) for a in assets} != expected:
            records.append({'index': q['index'], 'key': key, 'status': 'incomplete_tile_grid',
                            'tiles_present': len(assets), 'tiles_expected': len(expected),
                            'tile_manifest': binding(manifest_path)}); continue
        image = Image.new('RGB', (c['width'], c['height']))
        for a in assets:
            raw = Path(a['path']).read_bytes()
            if sha(raw) != a['sha256']:
                raise RuntimeError('retained tile changed: ' + a['path'])
            with Image.open(io.BytesIO(raw)) as im:
                im.load()
                if im.size != (c['tile_width'], c['tile_height']) or im.format != 'JPEG':
                    raise RuntimeError('retained tile geometry/format mismatch: ' + key)
                image.paste(im.convert('RGB'), (a['x'] * c['tile_width'], a['y'] * c['tile_height']))
        native_path = OUT / 'native' / ('google_' + pid + '.png')
        native_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(native_path, 'PNG')
        copies = []
        for width in (1024, 512):
            if c['width'] < width:
                continue
            derived = image if c['width'] == width else image.resize((width,width//2),Image.Resampling.LANCZOS)
            cp = OUT / 'review' / (str(width) + 'w') / ('google_' + pid + '.jpg')
            cp.parent.mkdir(parents=True, exist_ok=True)
            derived.save(cp, 'JPEG', quality=92, subsampling=0)
            copies.append({'width': width, 'binding': binding(cp),
                           'derived_from_native': c['width'] != width})
        records.append({'index': q['index'], 'key': key, 'status': 'complete',
                        'native_dimensions': [c['width'],c['height']],
                        'native_assembly': binding(native_path), 'review_copies': copies,
                        'tile_manifest': binding(manifest_path),
                        'original_tiles': [{'x': a['x'], 'y': a['y'], 'path': a['path'],
                                            'sha256': a['sha256'], 'bytes': a['bytes']} for a in assets]})
    write(OUT / 'assembly_index.json', {'schema': 'step9_repeat_assembly_index_v1',
        'selection_plan': binding(OUT / 'image_selection_plan.json'),
        'tile_plan': binding(OUT / 'plan.json'), 'records': records,
        'complete': sum(q['status']=='complete' for q in records),
        'incomplete': sum(q['status']!='complete' for q in records)})
    print(json.dumps({'assembly_index': str(OUT / 'assembly_index.json'),
                      'complete': sum(q['status']=='complete' for q in records),
                      'incomplete': sum(q['status']!='complete' for q in records)}))


def sheets():
    p = verify_plan()
    index_path = OUT / 'assembly_index.json'
    index = json.loads(index_path.read_text())
    records = {q['key']:q for q in index['records']}
    sheet_records = []
    for start in range(0, len(p['captures']), SHEET_COLUMNS * SHEET_ROWS):
        group = p['captures'][start:start+SHEET_COLUMNS*SHEET_ROWS]
        canvas = Image.new('RGB', (2048,2048), (35,35,35))
        draw = ImageDraw.Draw(canvas)
        for offset, q in enumerate(group):
            x, y = (offset % SHEET_COLUMNS) * 512, (offset // SHEET_COLUMNS) * 256
            row = records[q['key']]
            if row['status'] == 'complete':
                copies = row['review_copies']
                chosen = next((z for z in copies if z['width']==512), None)
                if chosen:
                    with Image.open(chosen['binding']['path']) as im:
                        canvas.paste(im.convert('RGB'), (x,y))
            draw.rectangle((x,y,x+512,y+21), fill=(0,0,0))
            draw.text((x+4,y+4), f"{q['index']:03d} {q['provider_id'][:12]} {row['status']}", fill='white')
        path = OUT / 'contact_sheets' / f"sheet_{start//32+1:02d}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(path,'PNG')
        sheet_records.append({'binding':binding(path), 'indices':[q['index'] for q in group],
                              'keys':[q['key'] for q in group]})
    write(OUT / 'contact_sheet_index.json', {'schema':'step9_repeat_contact_sheets_v1',
        'assembly_index':binding(index_path), 'selection_plan':binding(OUT/'image_selection_plan.json'),
        'cell_pixels':[512,256], 'sheet_pixels':[2048,2048], 'sheets':sheet_records})
    print(json.dumps({'contact_sheet_index':str(OUT/'contact_sheet_index.json'),
                      'sheets':len(sheet_records)}))


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('stage',choices=('plan','fetch','assemble','sheets'))
    stage=ap.parse_args().stage
    result=globals()[stage]()
    if isinstance(result,int) and result:
        raise SystemExit(result)


if __name__=='__main__':
    main()
