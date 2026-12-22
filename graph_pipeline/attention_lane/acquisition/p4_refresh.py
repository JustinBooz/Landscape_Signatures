"""Stage `p4_refresh` (a15; Codex a14 review: an exact, finite, metadata-only driver and preflight; NO request until review). The exact-id Google
photometa (orientation) refresh of the frozen a14 P4 scope:
  * scope A: the 61 Google captures of the 55 planned settings;
  * the fresh validation cohort: 100 Google captures in 16 complete groups.

Budget: the ONE authorization ledger of the a1 metadata screen (shared, already spent, persistent, no new allowance). Every attempt is reserved at the
per-attempt maxima BEFORE it is sent:
  * a retry is another attempt (the accepted per-key cap of 2 applies);
  * a redirect is refused unread by the transport and charged as a failed attempt;
  * a server wait is charged durably before sleeping.
The ledger itself refuses any reservation beyond a cap, so a plan can stop early but can never overspend.

Admission (predeclared, deterministic, outcome-free). Capacity C = the smaller of the remaining Google attempts and the remaining total attempts at the
pinned ledger state. First attempts are admitted in the frozen order:
  1. scope A by (setting, capture);
  2. then complete cohort groups in the a14 seeded group order, a group only when all its captures still fit; a group that does not fit is skipped,
     never split.
Pass 1 sends one first attempt per admitted key. Pass 2 retries keys left retryable, in the same order, only from the slack C - admitted. So every
admitted key is guaranteed its first attempt, unless a per-attempt byte or active-time maximum binds; the preflight states that condition exactly.

Exact identity: the request names one panorama id. The accepted interpreter refuses a response for another panorama (final failure,
returned_another_panorama) and admits a record only inside that capture's own position envelope (m6 position +- tolerance) in a positive (train / val)
block; nothing else is stored. Each admitted response is NEW source evidence (raw store, own request / body / parser identity). For the 11 scope-A
panoramas the a1 screen already answered, the a1 interpreted projection (no source record) is kept beside the plan as a cross-check, never as the
refresh.

Stages:
  * 'plan' (provider_screen.network false): authenticates the inputs and the ledger binding, then writes the exact key list, the admission and the
    remaining-budget statement. No reservation is written.
  * 'run' (network true, not released): requires the reviewed base (differing only in EXECUTION_FIELDS), the reviewed plan record and the ledger
    still at its pinned state, or extended only by this plan's own keys.

Source evidence (a16; Codex a15 review A15-P1). Every source record that an admitted ledger answer of this plan references is authenticated:
  * its digest (RR.Store.get: a missing or corrupt record refuses);
  * the exact binding: provider, kind, panorama id, request key, endpoint and parameters, response-body digest equal to the ledger's, parser
    identity, admission to this capture's own envelope.
This happens before completed reuse, before a ledger-only rebuild, and before any new reservation in a partial resume; again after execution, before
the receipt. An admitted answer without a source record refuses too. A failing check refuses outright: no silent refetch, no dropped evidence. The
run receipt binds the verified source manifest, and completed reuse recomputes and compares it."""
import copy, hashlib, json, math, time
from pathlib import Path
from urllib.parse import urlsplit, parse_qsl
import pandas as pd
from metadata_intake import provider as PV
from . import common as CO, providers as P, raw_records as RR, screen_budget as SB, screen_requests as SR, transport as TR

S_PLAN_NAME, S_RUN_NAME = 'p4_plan', 'p4_refresh'
REQUEST_CODE = {**SR.REQUEST_CODE, 'acquisition/p4_refresh.py': CO.HERE / 'p4_refresh.py'}
CODE = dict(REQUEST_CODE)
PACKAGES = ('acquisition', 'metadata_intake')
S_PLAN = CO.Stage(S_PLAN_NAME, dict(plan='plan.json', keys='keys.parquet'), CODE, PACKAGES)
S_RUN = CO.Stage(S_RUN_NAME, dict(report='report.json'), CODE, PACKAGES)
EXECUTION_FIELDS = (('p4_refresh', 'stage'), ('p4_refresh', 'reviewed_base'), ('p4_refresh', 'preflight_record'), ('provider_screen', 'network'))


class NetworkNotReleased(RuntimeError): pass
class SourceEvidenceRefused(RuntimeError): pass


def _order(seed, key): return hashlib.sha256(f'{seed}|{key}'.encode()).hexdigest()


def accepted_record(pin, name):
    g = Path(pin['generation']); mp = g / 'source_manifest.json'
    if CO.sha(mp) != pin['manifest_sha256']: raise RuntimeError(f'{name}: generation manifest differs from its pin: refused')
    man = CO.load_json(mp)['files']; rel = pin['frozen_record']; rp = Path(pin['record'])
    if man.get(rel) is None or CO.sha(rp) != man[rel]: raise RuntimeError(f'{name}: stage record is not the frozen copy: refused')
    r = CO.load_json(rp)['receipt']; paths, outs = {}, {}
    for k, e in r['outputs'].items():
        f = rp.parent / e['path']; h = CO.sha(f); fr = str(Path(rel).parent / e['path'])
        if h != e['sha256'] or (fr in man and man[fr] != h): raise RuntimeError(f'{name}: output {k} differs from its receipt / frozen copy: refused')
        paths[k] = f; outs[k] = h
    return paths, dict(record_sha256=man[rel], generation_manifest_sha256=pin['manifest_sha256'], outputs=outs)


def authenticate(recipe):
    pr = recipe['p4_refresh']; paths, ident = {}, {}
    p, i = accepted_record(pr['prep'], 'prep_a14'); paths.update(scope=p['p4_scope'], cohort=p['p4_cohort'], proposal=p['p4_proposal']); ident['prep'] = i
    p, i = CO.authenticate_m6(recipe['m6']['consume']); paths.update({f'm6.{k}': v for k, v in p.items()}); ident['m6'] = dict(manifest=CO.M6_MANIFEST, consumed=i)
    return paths, ident


def request_deps(cfg): return SR.request_deps(cfg, CO.code_hashes(REQUEST_CODE))


def entry_for(pano, mods):
    u = urlsplit(mods['streetview.api'].build_find_panorama_by_id_request_url(pano, False, 'en'))
    return dict(kind='pano', url=f'{u.scheme}://{u.netloc}{u.path}', params=dict(parse_qsl(u.query, keep_blank_values=True)), header_names=['User-Agent'], pano=pano)


def keys_table(paths, pr):
    """The exact, ordered key list of the frozen a14 P4 scope (digests re-checked)."""
    A = pd.read_parquet(paths['scope']); C = pd.read_parquet(paths['cohort']); x = pr['expected']
    if CO.digest(sorted(A.capture)) != x['scope_a_digest'] or CO.digest(sorted(C.capture)) != x['cohort_digest'] or (len(A), len(C), C.group.nunique()) != (x['scope_a'], x['cohort'], x['cohort_groups']): raise RuntimeError('P4 scope / cohort differ from the reviewed a14 lists: refused')
    cap = pd.read_parquet(paths['m6.captures'], columns=['capture', 'e', 'n', 'setting']).set_index('capture'); V = pd.read_parquet(paths['m6.views'], columns=['split', 'block'])
    g = V.groupby('block').split.agg(lambda s: sorted(set(s))); pos = {b: r[0] for b, r in g.items() if len(r) == 1 and r[0] in ('train', 'val')}
    a = A.sort_values(['setting', 'capture']).assign(scope='planned_setting_capture', group='', group_order='', setting=A.setting.astype(int))
    c = C.assign(scope='fresh_validation_cohort', setting=-1, group_order=C.group.map(lambda g_: _order(pr['seed'], f'p4|{g_}'))).sort_values(['group_order', 'capture'])
    K = pd.concat([a[['capture', 'provider_id', 'scope', 'setting', 'group', 'group_order']], c[['capture', 'provider_id', 'scope', 'setting', 'group', 'group_order']]], ignore_index=True)
    K['provider_id'] = K.provider_id.astype(str); K['key'] = pr['key_prefix'] + K.provider_id; K['e'] = K.capture.map(cap.e).astype(float); K['n'] = K.capture.map(cap.n).astype(float)
    K['block'] = [f'{int(math.floor(e / 500))}:{int(math.floor(n / 500))}' for e, n in zip(K.e, K.n)]; K['block_positive'] = K.block.isin(set(pos))
    if K.key.duplicated().any() or K.provider_id.isin(['', 'nan', 'None']).any(): raise RuntimeError('P4 keys are not unique exact panorama ids: refused')
    K.insert(0, 'order', range(len(K))); return K, pos


def admit(K, capacity):
    """First-attempt admission in the frozen order: scope A keys while capacity remains, then whole cohort groups that fit (skipped, never split).
    Keys in non-positive blocks are never requested (protection)."""
    K = K.copy(); K['admitted'] = False; K['why_not'] = ''; left = int(capacity)
    K.loc[~K.block_positive, 'why_not'] = 'own block not positive (protected): never requested'
    for i in K.index[(K.scope == 'planned_setting_capture') & K.block_positive]:
        if left >= 1: K.at[i, 'admitted'] = True; left -= 1
        else: K.at[i, 'why_not'] = 'authorization allowance: no first attempt left'
    for g, gg in K[(K.scope == 'fresh_validation_cohort') & K.block_positive].groupby('group_order', sort=True):
        if len(gg) <= left: K.loc[gg.index, 'admitted'] = True; left -= len(gg)
        else: K.loc[gg.index, 'why_not'] = 'authorization allowance: the complete group does not fit (skipped, never split)'
    return K, left


def budget_state(L, provider='google'):
    c = L.caps; ta, td, tw = L.totals(); pa, _, _ = L.totals(provider); per = L.per_attempt(provider)
    rem = dict(total_attempts=c['total']['attempts'] - ta, provider_attempts=c['providers'][provider]['attempts'] - pa, decoded_bytes=c['total']['decoded_bytes'] - td, wire_bytes=c['total']['wire_bytes'] - tw, active_s=round(float(c['total']['active_s']) - L.active_seconds(), 3))
    return dict(caps=dict(total=c['total'], provider=c['providers'][provider], per_attempt=per, per_key_attempts=c['per_key_attempts']), used=dict(total_attempts=ta, provider_attempts=pa, decoded_bytes=td, wire_bytes=tw, active_s=round(L.active_seconds(), 3)), remaining=rem, ledger=L.state())


def a1_projection(L, K, provider='google'):
    """The a1 screen's interpreted answer for panoramas it already requested (projection only; never the refresh)."""
    rows = []
    for r in K.itertuples(index=False):
        H = L.history(provider, f'pano_{r.provider_id}'); done = [c for q, c in H if c is not None and c['record']['state'] == 'ok']
        if not done: continue
        recs = (done[-1].get('result') or {}).get('records') or []; rec = recs[0] if recs else {}
        rows.append(dict(capture=r.capture, provider_id=r.provider_id, a1_key=f'pano_{r.provider_id}', a1_attempt=done[-1]['attempt'], a1_body_sha256=done[-1]['record'].get('sha256'), heading_rad=rec.get('heading_rad'), pitch_rad=rec.get('pitch_rad'), roll_rad=rec.get('roll_rad'), source_record=rec.get('source_record_sha256')))
    return rows


def plan_record(K, st, capacity, left, cfg, pr):
    adm = K[K.admitted]; per = st['caps']['per_attempt']; n = int(len(adm)); slack = int(capacity - n); rb = min(st['remaining']['decoded_bytes'], st['remaining']['wire_bytes'])
    return dict(schema='a15-p4-plan-v1', status='plan only: NO request sent, no reservation written', ledger=st['ledger'], budget=st, capacity_first_attempts=int(capacity),
                admitted=dict(keys=n, scope_a=int((adm.scope == 'planned_setting_capture').sum()), cohort=int((adm.scope == 'fresh_validation_cohort').sum()), cohort_groups=int(adm[adm.scope == 'fresh_validation_cohort'].group.nunique()), digest=CO.digest(adm.key.tolist())),
                not_admitted={k: int(v) for k, v in K[~K.admitted].why_not.value_counts().items()}, full_scope=dict(keys=int(len(K)), first_attempts_needed=int(K.block_positive.sum()), fits=bool(K.block_positive.sum() <= capacity),
                                                                                                   statement='the frozen a13 / a14 P4 scope (161 keys) was sized against the TOTAL remaining attempts only; the authorization also caps Google at 200 attempts, of which the remaining number is binding here'),
                attempts=dict(first_attempts=n, retry_slack=slack, max_attempts=n + slack, per_key_cap=int(st['caps']['per_key_attempts']), retry_rule='pass 2 retries keys left retryable, in the frozen order, only from the slack; a retry or a refused redirect is a charged attempt'),
                bytes=dict(per_attempt_reservation=per, remaining_min_of_wire_decoded=int(rb), guarantee=f'the ledger reserves {per["decoded_bytes"]} B per open attempt and charges measured bytes on completion; all admitted first attempts fit while the mean measured response stays <= {int((rb - per["decoded_bytes"]) // max(1, n + slack))} B (the a1 Google photometa answers measured <= ~7.2 kB on the wire); otherwise the ledger refuses further attempts (stop, never overspend)'),
                active_time=dict(remaining_s=st['remaining']['active_s'], worst_case_s=round((n + slack) * (float(per['deadline_s']) + float(st['caps']['provider']['interval_s'])), 1), fits=bool((n + slack) * (float(per['deadline_s']) + float(st['caps']['provider']['interval_s'])) <= st['remaining']['active_s'])),
                pacing=dict(interval_s=st['caps']['provider']['interval_s'], minimum_wall_s=round((n + slack) * float(st['caps']['provider']['interval_s']), 1), statement='interval_s is the minimum spacing between consecutive requests; minimum_wall_s is the AGGREGATE minimum wall time of all planned attempts at that spacing'),
                exact_identity=dict(rule='one exact panorama id per key; a response for another panorama is a final failure (returned_another_panorama); a record is admitted only inside its own capture envelope (+-' + f'{pr["position_tolerance_m"]} m) in a positive block; nothing else is stored', key_prefix=pr['key_prefix']),
                request=dict(endpoint='the accepted exact-id Google photometa request (streetview.api find-panorama-by-id)', deps=request_deps(cfg)), network=bool(cfg['network']))


def verify_sources(L, K, store, cfg, mods, provider='google'):
    """{key: [source record digest]} of every admitted ('ok' with records) ledger answer of the admitted keys, each record authenticated (digest +
    exact binding); raises SourceEvidenceRefused / RR.SourceRecordRefused. Reads the ledger and the store only: no reservation, no request."""
    pins = hashlib.sha256(json.dumps(cfg['streetlevel_pins'], sort_keys=True).encode()).hexdigest(); prov = CO.sha(CO.HERE / 'providers.py'); out = {}
    for r in K[K.admitted].sort_values('order').itertuples(index=False):
        e = entry_for(r.provider_id, mods); u = urlsplit(e['url'])
        for q, c in L.history(provider, r.key):
            if c is None or (c.get('record') or {}).get('state') != 'ok': continue
            for rec in ((c.get('result') or {}).get('records') or []):
                d = rec.get('source_record_sha256')
                if not d: raise SourceEvidenceRefused(f'{r.key}: the admitted answer of attempt {c["attempt"]} references no source record: refused (a projection is not evidence)')
                s = store.get(d); req = s.get('request') or {}; par = s.get('parser') or {}; adm = s.get('admission') or {}
                checks = (('provider / kind', s.get('provider') == provider and s.get('kind') == 'google_photometa_pano' and req.get('provider') == provider),
                          ('panorama', s.get('provider_id') == r.provider_id and str(rec.get('provider_id')) == r.provider_id),
                          ('request key', req.get('key') == r.key), ('endpoint / parameters', (req.get('host'), req.get('path')) == (u.hostname, u.path) and req.get('params') == e['params']),
                          ('response body', bool(req.get('body_sha256')) and req.get('body_sha256') == (c.get('record') or {}).get('sha256')),
                          ('parser', par.get('providers_py_sha256') == prov and par.get('streetlevel_pins_sha256') == pins),
                          ('admission envelope', f'p4:{r.capture}' in str(adm.get('plan_ids', '')).split('|')))
                bad = [n for n, ok in checks if not ok]
                if bad: raise SourceEvidenceRefused(f'{r.key}: source record {d[:16]} does not match its {", ".join(bad)} binding: refused')
                out.setdefault(r.key, []).append(d)
    return out


def own_extension(L, state, keys, provider='google'):
    """The ledger extends `state` only by reservations / completions of `keys` and charged waits of `provider` (a resumed run of this plan)."""
    if not L.has_prefix(state): return False
    for e in L.events[int(state['events']):]:
        if e['event'] == 'reserve' and e.get('kind') == 'wait' and e.get('provider') == provider: continue
        if e['event'] in ('reserve', 'complete') and e.get('provider') == provider and e.get('key') in keys: continue
        return False
    return True


def gate(recipe, L, K):
    """Release, reviewed plan-only base (only EXECUTION_FIELDS differ), the reviewed plan record (this code, outputs per receipt, same keys), and the
    ledger at the plan's state or extended only by this plan's own keys. Returns (release, plan, capacity)."""
    pr = recipe['p4_refresh']
    if pr.get('stage') != 'run' or recipe['provider_screen'].get('network') is not True: raise NetworkNotReleased('P4 requests are not released (p4_refresh.stage run + provider_screen.network true required): refused before any reservation')
    rb = pr.get('reviewed_base') or {}
    if not rb.get('path') or CO.sha(rb['path']) != rb.get('sha256'): raise RuntimeError('the reviewed base recipe is missing or differs from its pin: refused')
    base = CO.load_json(rb['path']); a, b = copy.deepcopy(base), copy.deepcopy(recipe)
    for sec, k in EXECUTION_FIELDS: a[sec].pop(k, None); b[sec].pop(k, None)
    if a != b or base['provider_screen'].get('network') is not False or base['p4_refresh'].get('stage') != 'plan': raise RuntimeError('the execution recipe differs from the reviewed plan-only base beyond the release fields: refused')
    rec = pr.get('preflight_record') or {}
    if not rec.get('path') or CO.sha(rec['path']) != rec.get('sha256'): raise RuntimeError('the reviewed plan record is missing or differs from its pin: refused')
    p = Path(rec['path']); r = CO.load_json(p)
    if r['receipt']['stage'] != S_PLAN_NAME or r['receipt']['code'] != CO.code_hashes(CODE) or r['recipe_sha256'] != rb['sha256']: raise RuntimeError('the plan record was made by other code / under another recipe: refused')
    for k, e in r['receipt']['outputs'].items():
        if CO.sha(p.parent / e['path']) != e['sha256']: raise RuntimeError(f'plan output {k} differs from its receipt: refused')
    pl = CO.load_json(p.parent / r['receipt']['outputs']['plan']['path']); cap = int(pl['capacity_first_attempts']); Ka, _ = admit(K, cap)
    if CO.digest(Ka[Ka.admitted].key.tolist()) != pl['admitted']['digest']: raise RuntimeError('the live admitted key list differs from the reviewed plan: refused')
    if not own_extension(L, pl['ledger'], set(Ka[Ka.admitted].key)): raise RuntimeError('the authorization ledger moved since the reviewed plan other than by this plan\'s own keys: refused (re-plan)')
    return dict(reviewed_base=rb, preflight_record=rec), pl, cap


def attempt_once(L, key, entry, request, interpret, ctx, provider='google'):
    """At most ONE reservation for this key (the accepted SR.attempt body, one iteration): (state, completion, history)."""
    state, comp, H = SR.resolve(L, provider, entry['kind'], key, request, None)
    if state != 'open': return state, comp, H
    if any(r['request'].get('deps') != request['deps'] for r, c in H): raise RuntimeError(f'{provider} {key}: holds attempts executed by another code version: refused')
    if not ctx['network']: raise SR.NetworkNotAuthorized(f'{provider} {key}: network use is not authorized: refused (no reservation written)')
    why = SR.resources_ok(ctx['cfg'])
    if why: raise SR.ResourceStop('; '.join(why))
    SB.wait_turn(L, provider, ctx['sleep'], ctx['clock']); a, per = L.reserve(provider, entry['kind'], key, request, ctx['clock'])
    res = ctx['http'](entry['url'], P.live_params(provider, entry, {}), P.headers(provider, entry, ctx['mods'], {}), ctx['allowed'], P.bound_entry(provider, entry, {}), per['decoded_bytes'], per['wire_bytes'], **ctx['cfg']['timeouts'])
    try: st, result, note = interpret(res)
    except Exception as ex: st, result, note = 'final_failure', None, f'interpreter_failed:{type(ex).__name__}'
    ra = PV.retry_after_s((res.get('headers') or {}).get('retry-after'), ctx['clock']()); rc = ctx['cfg']['retry']
    delay = float(rc['unparsed_retry_after_s']) if ra == 'unparsed' else (max(ra, float(rc['backoff_s']) if st == 'retryable' else 0.0) if ra is not None else (float(rc['backoff_s']) if st == 'retryable' else None))
    L.complete(a, res['accounted_bytes'], dict(key=key, state=st, note=note, retry_after=ra, **TR.record(res)), result=result, next_allowed=None if delay is None else ctx['clock']() + delay)
    ctx['log'](f'{provider} {key}: attempt {a} -> {st} ({res["status"]}, {res["wire_bytes"]} B)'); return SR.resolve(L, provider, entry['kind'], key, request, None)


def envelope(r, pos, tol):
    S = pd.DataFrame([dict(plan_id=f'p4:{r.capture}', setting=int(r.setting), role=r.scope, block=r.block, block_role=pos.get(r.block, ''), e=r.e, n=r.n, e0=r.e, n0=r.n, e1=r.e, n1=r.n)]); return P.Envelopes(S, pos, float(tol))


def execute(L, K, pos, recipe, ctx, capacity):
    """Pass 1: one first attempt for every admitted key without history, in order. Pass 2: retries in order, only from the slack = capacity minus
    every attempt already spent on the admitted keys. Returns per-key report rows."""
    cfg = recipe['provider_screen']; pr = recipe['p4_refresh']; mods = ctx['mods']; deps = request_deps(cfg); rows = {}
    adm = K[K.admitted].sort_values('order'); ent = {r.key: entry_for(r.provider_id, mods) for r in adm.itertuples(index=False)}; ctx['allowed'] = P.allowlist({('google', k): e for k, e in ent.items()})
    def one(r):
        e = ent[r.key]; req = P.request_identity('google', r.key, e, deps); itp = P.interpreter('google', e, envelope(r, pos, pr['position_tolerance_m']), mods, SR.sink(ctx, 'google', r.key, e))
        with TR.guard(): return attempt_once(L, r.key, e, req, itp, ctx)
    for r in adm.itertuples(index=False):
        st, comp, H = SR.resolve(L, 'google', 'pano', r.key, P.request_identity('google', r.key, ent[r.key], deps), None)
        if st == 'open' and not H: st, comp, H = one(r)
        rows[r.key] = (st, comp, H)
    slack = int(capacity) - sum(L.totals('google', key=k)[0] for k in adm.key)
    for r in adm.itertuples(index=False):
        st, comp, H = rows[r.key]
        while st == 'open' and slack > 0: slack -= 1; st, comp, H = one(r)
        rows[r.key] = (st, comp, H)
    out = []
    for r in adm.itertuples(index=False):   # final states from the ledger alone (a key left retryable resolves to its budget state)
        st, comp, H = SR.resolve(L, 'google', 'pano', r.key, P.request_identity('google', r.key, ent[r.key], deps), None); res = (comp or {}).get('result') or {}; recs = res.get('records') or []; rec = recs[0] if recs else {}
        out.append(dict(key=r.key, capture=r.capture, scope=r.scope, state=st, attempts=len(H), body_sha256=((comp or {}).get('record') or {}).get('sha256'), note=((comp or {}).get('record') or {}).get('note'), source_record_sha256=rec.get('source_record_sha256'),
                        heading_rad=rec.get('heading_rad'), pitch_rad=rec.get('pitch_rad'), roll_rad=rec.get('roll_rad'), admitted_record=bool(rec)))
    return out, slack


def run(recipe, rsha, out, log=print, http=None, sleep=time.sleep, clock=time.time, registry=None):
    CO.import_closure(CODE, PACKAGES); pr = recipe['p4_refresh']; cfg = recipe['provider_screen']
    if pr.get('stage') not in ('plan', 'run'): raise RuntimeError(f'unknown p4_refresh stage {pr.get("stage")}: refused')
    paths, ident = authenticate(recipe); K, pos = keys_table(paths, pr); mods = P.pinned(cfg['streetlevel_pins'])
    L = SB.ledger_for(recipe, registry)
    try:
        base_inputs = dict(identities=ident, ledger_binding=SB.binding(recipe), keys_digest=CO.digest(K.key.tolist()), request_deps=request_deps(cfg))
        if pr['stage'] == 'plan':
            if cfg.get('network') is not False: raise RuntimeError('a plan recipe must carry provider_screen.network false: refused')
            sd = Path(out) / S_PLAN_NAME; sd.mkdir(parents=True, exist_ok=True); st = L.state()
            rec = S_PLAN.complete(sd, rsha, dict(base_inputs, ledger=st), log)
            if rec is not None: SB.verify_receipt_ledger(rec['receipt'], L); return rec
            bs = budget_state(L); capacity = min(bs['remaining']['provider_attempts'], bs['remaining']['total_attempts']); Ka, left = admit(K, capacity)
            plan = plan_record(Ka, bs, capacity, left, cfg, pr); plan['a1_projection_cross_check'] = a1_projection(L, Ka)
            if L.state() != bs['ledger']: raise RuntimeError('the ledger changed during planning: refused')
            CO.save_parquet(Ka, sd / S_PLAN.outputs['keys']); CO.save_json(sd / S_PLAN.outputs['plan'], plan)
            rec = S_PLAN.write(sd, rsha, dict(base_inputs, ledger=st), dict(plan=dict(admitted=plan['admitted'], capacity=capacity, ledger=st)), log); rec['receipt']['ledger'] = dict(path=str(L.path), **L.state()); CO.save_json(sd / f'{S_PLAN_NAME}.json', rec)
            log(f'p4 plan: capacity {capacity}, admitted {plan["admitted"]}'); return rec
        rel, plan, capacity = gate(recipe, L, K); Ka, _ = admit(K, capacity); sd = Path(out) / S_RUN_NAME; sd.mkdir(parents=True, exist_ok=True); store = RR.Store(cfg['raw_store_root'])
        src = verify_sources(L, Ka, store, cfg, mods)   # BEFORE completed reuse, a ledger-only rebuild or any new reservation
        rec = S_RUN.complete(sd, rsha, dict(base_inputs, release=rel), log)
        if rec is not None:
            SB.verify_receipt_ledger(rec['receipt'], L); rep = CO.load_json(sd / S_RUN.outputs['report'])
            if (rec.get('sources') or {}).get('digest') != CO.digest(src) or {x['key']: [x['source_record_sha256']] for x in rep['items'] if x['source_record_sha256']} != src: raise SourceEvidenceRefused('completed report / receipt names other source records than the authenticated ledger answers: refused')
            return rec
        ctx = dict(network=True, cfg=cfg, mods=mods, http=http or TR.get, sleep=sleep, clock=clock, log=log, store=store)
        rows, slack = execute(L, Ka, pos, recipe, ctx, capacity)
        src = verify_sources(L, Ka, store, cfg, mods)   # every new answer authenticated before the receipt
        if {x['key']: [x['source_record_sha256']] for x in rows if x['source_record_sha256']} != src: raise SourceEvidenceRefused('report rows and authenticated source records differ: refused')
        for x in rows: x['source_verified'] = bool(x['source_record_sha256'])
        CO.save_json(sd / S_RUN.outputs['report'], dict(schema='a16-p4-report-v1', network=True, plan_ledger=plan['ledger'], items=rows, slack_left=slack, sources=dict(n=sum(len(v) for v in src.values()), digest=CO.digest(src)), ledger_after=L.state(), totals_after=L.summary()['total']))
        rec = S_RUN.write(sd, rsha, dict(base_inputs, release=rel), dict(report=dict(states=pd.Series([r['state'] for r in rows]).value_counts().astype(int).to_dict() if rows else {}), sources=dict(n=sum(len(v) for v in src.values()), digest=CO.digest(src))), log)
        rec['receipt']['ledger'] = dict(path=str(L.path), **L.state()); CO.save_json(sd / f'{S_RUN_NAME}.json', rec); return rec
    finally: L.close()
