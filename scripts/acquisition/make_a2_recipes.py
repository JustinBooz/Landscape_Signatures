#!/usr/bin/env python3
"""Write the a2-line recipes: exact-id refresh (plan only), image pilot scope, and image pilot fetch (network off until review). Every input is pinned:
  * with --refresh-record, the executed exact_refresh stage record whose ok items pin the refreshed Google captures (a5);
  * the a2 screen recipe and stage record;
  * the reviewed selection and envelope;
  * the producer files (m4 reference copies, digest-equal to the corpus producer), the pinned streetlevel files and the authenticator;
  * caps / storage / stopping rules, and the exposure-history state.
Data paths come from the fixed data roots of acquisition.common, never from the source tree. Prints each recipe's sha256."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO, providers as P

ap = argparse.ArgumentParser(); ap.add_argument('--screen-recipe', required=True); ap.add_argument('--screen-out', required=True); ap.add_argument('--pilot-root', required=True); ap.add_argument('--out-dir', required=True)
ap.add_argument('--image-ledger', required=True); ap.add_argument('--tag', default='a2'); ap.add_argument('--refresh-record', default=None, help='the stage record (exact_refresh.json) of an EXECUTED refresh; its ok items pin the refreshed Google captures'); a = ap.parse_args()
W, B = CO.WORK, CO.BULK; DATA = CO.WORK.parents[1]; MiB = 1 << 20; f = lambda p: dict(path=str(p), sha256=CO.sha(p)); out = Path(a.out_dir)
screen = CO.load_json(a.screen_recipe); anchor = CO.load_json(B / 'exposure_history_anchor.json'); M4 = DATA / 'v2_data/predictive_landscape_metadata_recovery_20261027/generations/m4/reference/producer'

refresh = json.loads(json.dumps(screen)); refresh['revision'] = f'{a.tag}-refresh-r1'; refresh['written'] = CO.now(); refresh['provider_screen']['network'] = False
refresh['exact_refresh'] = dict(items=[dict(provider='google', pano='nEzPKPFj3q61J9AsxHGB3Q', plan_id='excluded_settings:04:23624', needed_fields=['image_sizes', 'tile_size'], reason='the selected pilot capture: its tile grid needs the exact-id source fields that a1 discarded (A1-P1)',
                                            linked=dict(a1_key='pano_nEzPKPFj3q61J9AsxHGB3Q', a1_attempt=307, a1_body_sha256='2778e2863a8924a0c0da675f48c32f6cabb69f420580274b172054e1d0c1bb01'))],
                                statement='finite exact-id supplementary metadata: one key, at most two attempts, shared authorization allowance; executed only after review')
CO.save_json(out / f'acquisition_recipe_{a.tag}_refresh.json', refresh)

sel = [dict(plan_id='excluded_settings:01:26683', provider='apple', capture_key='18325222181718960715_2147486411'), dict(plan_id='excluded_settings:01:26683', provider='apple', capture_key='18325222181718961717_2147486411'),
       dict(plan_id='excluded_settings:03:12164', provider='apple', capture_key='4004103172783779067_2147487438'), dict(plan_id='excluded_settings:03:12164', provider='apple', capture_key='4004103172783778623_2147487438'),
       dict(plan_id='excluded_settings:04:23624', provider='google', capture_key='nEzPKPFj3q61J9AsxHGB3Q')]
root = Path(a.pilot_root)
google_refresh = {}
if a.refresh_record:   # read from the executed stage's own report (never hand-typed); image_pilot re-authenticates record, outputs and item
    rr = Path(a.refresh_record); rec = CO.load_json(rr); outs = rec['receipt']['outputs']
    for k, e in outs.items():
        if CO.sha(rr.parent / e['path']) != e['sha256']: sys.exit(f'refused: refresh output {k} differs from its receipt')
    rep = CO.load_json(rr.parent / outs['report']['path'])
    if rep.get('network') is not True: sys.exit('refused: the refresh record is a plan, not an executed refresh')
    for it in rep['items']:
        if it['state'] == 'ok' and it['key'].startswith('a2refresh_pano_'):
            google_refresh[it['key'][len('a2refresh_pano_'):]] = dict(source_record_sha256=it['source_record_sha256'], attempt=it['attempt'], body_sha256=it['body_sha256'], refresh_record=f(rr))
pilot = dict(schema='a2-image-pilot-recipe-v1', revision=f'{a.tag}-pilot-r1', written=CO.now(), m6=screen['m6'], exposure_history=dict(screen['exposure_history'], expected=anchor),
             image_pilot=dict(stage='pilot_scope', screen=dict(record=f(Path(a.screen_out) / 'provider_screen/provider_screen.json')), reviewed_selection=sel,
                              reviewed_envelope=dict(captures=5, images=20, max_bytes=160 * MiB, settings=3, components=4, review='reviews/a1/review.md: five captures / 20 images / 160 MiB at three excluded-plan settings in four components'),
                              producer=dict(reproject_fix=f(M4 / 'reproject_fix.py'), fetch_async=f(M4 / 'fetch_async.py')), streetlevel_pins=P.pinned_digests(), raw_store_root=screen['provider_screen']['raw_store_root'],
                              apple=dict(zoom=0, auth_sha256=CO.sha(P.PIN / 'lookaround/auth.py'), face_endpoint='https://gspe72-ssl.ls.apple.com/mnn_us/'), google=dict(max_tiles=32), exposure_link_m=15.0,
                              google_refresh=google_refresh,
                              caps=dict(total=dict(attempts=100, decoded_bytes=160 * MiB, wire_bytes=160 * MiB, active_s=7200), per_attempt=dict(decoded_bytes=12 * MiB, wire_bytes=12 * MiB, deadline_s=120.0), per_key_attempts=2, capability_attempts=2, max_wait_s=900.0,
                                        providers=dict(apple=dict(attempts=32, interval_s=1.0, per_attempt=dict(decoded_bytes=12 * MiB, wire_bytes=12 * MiB)), google=dict(attempts=66, interval_s=1.0, per_attempt=dict(decoded_bytes=1 * MiB, wire_bytes=1 * MiB)))),
                              storage=dict(raw_root=str(root / 'assets'), crop_root=str(root / 'crops'), max_raw_bytes=160 * MiB, max_crop_bytes=20 * MiB, bulk_min_free_gib=150),
                              stopping=['authentication failure (401 / 403) stops that provider', 'a provider\'s first asset fails (non-auth 4xx, decode probe): that provider stops (unproductive path, recorded)', 'Retry-After beyond max_wait or the active allowance: deferred, never shortened',
                                        'the next reservation would exceed total attempts / received or decoded bytes / active time: stop', 'per-asset overflow (received or decoded > its cap): refused, no body kept', 'a capture with any missing asset is not rendered (no partial capture)',
                                        'magenta-glitch source: the whole capture is dropped (producer rule)', 'producer / library / scope identity drift: refused', 'a stored asset missing or corrupt on resume: refused (no silent re-fetch)', 'BULK free space below 150 GiB: stop'],
                              retry=dict(backoff_s=30.0, unparsed_retry_after_s=900.0), timeouts=dict(connect_timeout=10.0, read_timeout=30.0, deadline_s=120.0),
                              authorization=dict(id='predictive-acquisition-a2-image-pilot', scope='the reviewed five captures only (20 images, <= 160 MiB raw); remote execution only after Codex a2 review', dispatch_sha256=CO.sha(W / 'dispatch_a2_repair_and_driver.txt')),
                              ledger=dict(path=a.image_ledger, registered_state=dict(events=0, head='0' * 64)), network=False, scope_dir=str(root / 'pilot_scope')))
CO.save_json(out / f'acquisition_recipe_{a.tag}_pilot_scope.json', pilot)
fetch = json.loads(json.dumps(pilot)); fetch['image_pilot']['stage'] = 'pilot_fetch'; CO.save_json(out / f'acquisition_recipe_{a.tag}_pilot_fetch.json', fetch)
for n in (f'acquisition_recipe_{a.tag}_refresh.json', f'acquisition_recipe_{a.tag}_pilot_scope.json', f'acquisition_recipe_{a.tag}_pilot_fetch.json'): print(n, CO.sha(out / n))
