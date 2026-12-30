#!/usr/bin/env python3
"""Acquire only the frozen Step 9T2 Apple cohort, retaining original bytes once."""
from __future__ import annotations

import argparse
import fcntl
import io
import json
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace

from panorama_original_bytes_pilot import BASE, REPO, digest, now, read_bound, runtime, save

OUT = BASE / 'step9_second_provider_20261230' / 'acquisition'
ROSTER = BASE / 'step9_transfer_readiness_20261230/apple_readiness/roster.json'


def freeze():
    if (OUT / 'plan.json').exists():
        raise RuntimeError('Plan already exists; resume acquisition instead')
    roster, binding = read_bound(ROSTER)
    captures = roster['captures']
    assert len(captures) == len({r['key'] for r in captures}) == 15
    # Named capture-keyed original-image stores, not a recursive data-tree scan.
    stores = [BASE / 'panorama_original_bytes_pilot_20261229/panoramas',
              BASE / 'panorama_quantity_matched_20261229/panoramas',
              BASE / 'panorama_repeat_expansion_20261229/other_sources/apple_collection/panoramas']
    reuse = []
    for row in captures:
        for store in stores:
            path = store / ('apple_' + row['provider_id'] + '.json')
            if path.exists():
                old, b = read_bound(path)
                reuse.append({'key': row['key'], 'manifest': b,
                              'complete': old.get('complete', False)})
    # A partial pre-existing capture needs explicit reconciliation, never overwrite.
    if reuse:
        save(OUT / 'reuse_candidates.json', reuse)
        raise RuntimeError('Existing capture receipts require explicit reuse binding')
    code = Path(__file__).read_bytes()
    save(OUT / 'plan.json', {
        'schema': 'step9_second_provider_acquisition_v1', 'frozen_at': now(),
        'source_sha256': digest(code), 'roster': binding,
        'transport': read_bound_source(REPO / 'scripts/zug_wsl/acquisition.py'),
        'captures': [{'key': r['key'], 'provider_id': r['provider_id'],
                      'faces': list(range(6)), 'zoom': 2} for r in captures],
        'reuse_search': {'named_stores': list(map(str, stores)), 'matches': reuse},
        'forecast': {'image_requests': 90, 'bytes': 60000000, 'seconds': 180},
        'safeguards': {'source': 'coordinator finite cohort/resource guard, not user monetary cap',
                       'requests': 100, 'response_bytes': 2**30,
                       'one_response_bytes': 16 * 2**20, 'min_free_gib': 40,
                       'rps': 2, 'attempts_per_request': 1},
        'scope': 'All six original lens faces; no source quality exclusion or re-encoding; geometry and eligibility remain unqualified.'})
    (OUT / 'executed_source.py').write_bytes(code)
    print(json.dumps({'captures': 15, 'faces': 90, 'plan': str(OUT / 'plan.json')}))


def read_bound_source(path):
    raw = path.read_bytes()
    return {'path': str(path), 'bytes': len(raw), 'sha256': digest(raw)}


def fetch():
    plan, binding = read_bound(OUT / 'plan.json')
    assert digest(Path(__file__).read_bytes()) == plan['source_sha256']
    for b in [plan['roster'], plan['transport']]:
        assert read_bound_source(Path(b['path'])) == b
    lock = (OUT / 'fetch.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    db = sqlite3.connect(OUT / 'request_ledger.sqlite')
    db.row_factory = sqlite3.Row
    db.executescript('create table if not exists state(key text primary key,value text);'
                    'create table if not exists requests(key text,attempt integer,url text,status integer,charged_bytes integer,created text,provider text,path text,sha256 text,headers text,primary key(key,attempt));')
    lim = plan['safeguards']
    mod = runtime()
    session = mod.Session(db, OUT, SimpleNamespace(
        max_requests=lim['requests'], max_gib=lim['response_bytes']/2**30,
        response_mib=lim['one_response_bytes']/2**20,
        min_free_gib=lim['min_free_gib'], retries=lim['attempts_per_request'], rps=lim['rps']))
    session.context = 'step9_second_provider_original'
    session.provider = 'apple'
    from PIL import Image
    from streetlevel import lookaround
    import pillow_heif
    pillow_heif.register_heif_opener()
    auth = lookaround.Authenticator()
    started = time.monotonic()
    complete, failed, stop = [], [], None
    try:
        for cap in plan['captures']:
            path = OUT / 'panoramas' / (cap['provider_id'] + '.json')
            rec = json.loads(path.read_text()) if path.exists() else {
                'key': cap['key'], 'zoom': cap['zoom'], 'assets': [], 'complete': False}
            assets = {a['face']: a for a in rec['assets']}
            for face, a in assets.items():
                assert digest(Path(a['path']).read_bytes()) == a['sha256']
            for face in cap['faces']:
                if face in assets:
                    continue
                pid, build = map(int, cap['provider_id'].split('_'))
                data = lookaround.get_panorama_face((pid, build), face, cap['zoom'], auth, session=session)
                with Image.open(io.BytesIO(data)) as im:
                    width, height = im.size
                    fmt = im.format
                    im.verify()
                assert fmt in ('HEIF', 'HEIC') and width > 0 and height > 0
                a = {'face': face, 'path': str(session.last_path), 'bytes': len(data),
                     'sha256': digest(data), 'width': width, 'height': height,
                     'format': fmt, 'original_response_bytes': True}
                rec['assets'].append(a)
                save(path, rec)
                save(OUT / 'progress.json', {'at': now(), 'current': cap['key'],
                     'current_faces': len(rec['assets']), 'complete_captures': len(complete),
                     'requests': session.budget_attempts, 'bytes': session.budget_bytes})
            rec['complete'] = len(rec['assets']) == len(cap['faces'])
            save(path, rec)
            complete.append(cap['key'])
    except Exception as exc:
        # URLs and provider authentication values never enter public error text.
        stop = {'exception': type(exc).__name__, 'detail':
                str(exc) if isinstance(exc, (mod.Stop, mod.Deferred, AssertionError)) else
                'Acquisition/decode failed; retained transport records permit diagnosis.'}
    receipt = {'schema': 'step9_second_provider_acquisition_receipt_v1',
               'finished_at': now(), 'wall_seconds': time.monotonic()-started,
               'plan': binding, 'complete_captures': complete, 'stop': stop,
               'requests': session.budget_attempts, 'charged_response_bytes': session.budget_bytes,
               'all_complete': len(complete) == len(plan['captures']) and stop is None,
               'automatic_retries': 0, 'comparison_ready': False}
    save(OUT / 'receipt.json', receipt)
    print(json.dumps(receipt))
    return 0 if receipt['all_complete'] else 2


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--freeze', action='store_true')
    ap.add_argument('--fetch', action='store_true')
    args = ap.parse_args()
    if args.freeze:
        freeze()
    elif args.fetch:
        raise SystemExit(fetch())
