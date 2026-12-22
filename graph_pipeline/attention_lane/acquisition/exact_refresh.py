"""Stage `exact_refresh`: the finite, metered exact-id supplementary metadata plan of review A1-P1.

Only records that are selected for the image pilot, whose a1 source object is unavailable (an a1 projection only) and whose missing fields the pilot
needs are refreshed. Today that is the Google panorama, whose tile grid needs image_sizes / tile_size. Each item:
  * is linked to its a1 attempt (key, attempt id, body sha256), authenticated against the authorization ledger before anything else;
  * spends the SAME authorization ledger: shared, already spent allowances, with no reset and no new budget;
  * is one exact-id key with at most two attempts and at most one 4 MiB response per attempt. The broad screen is not replayed.
A response is NEW EVIDENCE: it is persisted as a new source record (raw store) with its own request / body / parser identity, labelled with its
attempt and time, and never presented as the lost a1 bytes. Without network authorization the stage writes the plan only, makes no request and writes
no reservation."""
import json, time
from pathlib import Path
from urllib.parse import urlsplit, parse_qsl
import pandas as pd
from metadata_intake import mapillary_meta as MM
from . import common as CO, providers as P, provider_screen as PS, raw_records as RR, screen_budget as SB, screen_requests as SR, transport as TR

STAGE = 'exact_refresh'
OUTPUTS = dict(plan='refresh_plan.json', report='refresh_report.json')
CODE = {**PS.CODE, 'acquisition/exact_refresh.py': CO.HERE / 'exact_refresh.py'}
PACKAGES = ('acquisition', 'metadata_intake')
S = CO.Stage(STAGE, OUTPUTS, CODE, PACKAGES)


def entry_for(item, mods):
    if item['provider'] != 'google': raise RuntimeError(f'exact refresh of provider {item["provider"]} is not part of the reviewed plan: refused')
    u = urlsplit(mods['streetview.api'].build_find_panorama_by_id_request_url(item['pano'], False, 'en'))
    return f'a2refresh_pano_{item["pano"]}', dict(kind='pano', url=f'{u.scheme}://{u.netloc}{u.path}', params=dict(parse_qsl(u.query, keep_blank_values=True)), header_names=['User-Agent'], plan_id=item['plan_id'], pano=item['pano'])


def linkage(L, item, allowed):
    """The a1 attempt this item refreshes, authenticated in the ledger (key, attempt, body digest, executing identity)."""
    H = L.history(item['provider'], item['linked']['a1_key'])
    done = [(r, c) for r, c in H if c is not None and c['record']['state'] == 'ok']
    if not done: raise RuntimeError(f'{item["linked"]["a1_key"]}: no completed a1 attempt in the authorization ledger: refused')
    r, c = done[-1]
    if c['attempt'] != item['linked']['a1_attempt'] or c['record'].get('sha256') != item['linked']['a1_body_sha256'] or r['request'].get('deps') not in allowed: raise RuntimeError(f'{item["linked"]["a1_key"]}: declared a1 linkage differs from the ledger: refused')
    return dict(a1_key=item['linked']['a1_key'], a1_attempt=c['attempt'], a1_body_sha256=c['record']['sha256'], a1_executed_by=r['request']['deps'], a1_source_record='unavailable (a1 projection only; body discarded)')


def run(recipe, rsha, out, log=print, http=None, sleep=time.sleep, clock=time.time, registry=None):
    sd = Path(out) / STAGE; sd.mkdir(parents=True, exist_ok=True); CO.import_closure(CODE, PACKAGES)
    paths, ident = PS.authenticate(recipe); cfg = recipe['provider_screen']; rc = recipe['exact_refresh']; mods = P.pinned(cfg['streetlevel_pins']); allowed = SR.executed_identities(cfg)
    L = SB.ledger_for(recipe, registry)
    try:
        deps = SR.request_deps(cfg); inputs = dict(identities=ident, request_deps=deps, items=rc['items'], network=bool(cfg['network']), ledger_binding=SB.binding(recipe))
        rp = sd / f'{STAGE}.json'
        if rp.exists():
            SB.verify_receipt_ledger(CO.load_json(rp)['receipt'], L); r0 = S.complete(sd, rsha, inputs, log)
            if r0 is not None:   # A2-P1: an executed refresh's new source records must still authenticate
                for it in CO.load_json(sd / OUTPUTS['report'])['items']:
                    if it.get('source_record_sha256'): RR.Store(cfg['raw_store_root']).get(it['source_record_sha256'])
                return r0
        remote = pd.read_parquet(paths['plan_remote_subset']); V = pd.read_parquet(paths['m6_views'], columns=['split', 'block']); g = V.groupby('block').split.agg(lambda s: sorted(set(s))); pos = {b: r[0] for b, r in g.items() if len(r) == 1 and r[0] in ('train', 'val')}
        env = P.Envelopes(remote, pos, float(cfg['envelope_m'])); before = L.summary()['total']; store = RR.Store(cfg['raw_store_root'])
        plan, report = [], []
        for item in rc['items']:
            key, e = entry_for(item, mods); link = linkage(L, item, set(allowed))
            per = L.per_attempt(item['provider']); n = L.totals(item['provider'], key=key)[0]
            plan.append(dict(provider=item['provider'], key=key, pano=item['pano'], plan_id=item['plan_id'], reason=item['reason'], needed_fields=item['needed_fields'], linkage=link, max_attempts=int(L.caps['per_key_attempts']), attempts_so_far=n,
                             max_wire_bytes_per_attempt=per['wire_bytes'], max_decoded_bytes_per_attempt=per['decoded_bytes'], request=P.request_identity(item['provider'], key, e, deps)))
            if not cfg['network']: report.append(dict(key=key, state='planned_not_executed')); continue
            ctx = dict(network=True, cfg=cfg, mods=mods, http=http or TR.get, sleep=sleep, clock=clock, log=log, secrets=lambda p: {}, allowed_deps=None, store=store, allowed=P.allowlist({(item['provider'], key): e}))
            with TR.guard(): st, comp, H = SR.attempt(L, item['provider'], key, e, P.request_identity(item['provider'], key, e, deps), P.interpreter(item['provider'], e, env, mods, SR.sink(ctx, item['provider'], key, e)), ctx)
            res = (comp or {}).get('result') or {}; recs = res.get('records') or []; rec = recs[0] if recs else {}
            report.append(dict(key=key, state=st, attempt=(comp or {}).get('attempt'), body_sha256=((comp or {}).get('record') or {}).get('sha256'), source_record_sha256=rec.get('source_record_sha256'), image_sizes=rec.get('image_sizes'), tile_size=rec.get('tile_size'),
                               missing_source_fields=rec.get('missing_source_fields'), evidence=f'NEW a2 response (attempt {(comp or {}).get("attempt")}); not the a1 body {link["a1_body_sha256"][:16]}…, which stays unavailable'))
        after = L.summary()['total']
        CO.save_json(sd / OUTPUTS['plan'], dict(schema='a2-exact-refresh-plan-v1', items=plan, shared_allowance=dict(authorization=cfg['authorization']['id'], before=before, caps=L.caps['total'], remaining_attempts=L.caps['total']['attempts'] - before['attempts'],
                                                remaining_wire_bytes=L.caps['total']['wire_bytes'] - before['wire_bytes'], remaining_decoded_bytes=L.caps['total']['decoded_bytes'] - before['decoded_bytes'], statement='the a1 metadata authorization ledger: spent attempts and bytes stay spent; this plan draws on the remainder only')))
        CO.save_json(sd / OUTPUTS['report'], dict(schema='a2-exact-refresh-report-v1', network=bool(cfg['network']), items=report, ledger_before=before, ledger_after=after))
        rec = S.write(sd, rsha, inputs, dict(items=report), log); rec['receipt']['ledger'] = dict(path=str(L.path), **L.state()); CO.save_json(rp, rec); return rec
    finally: L.close()
