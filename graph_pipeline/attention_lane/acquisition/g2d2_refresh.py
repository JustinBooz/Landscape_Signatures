"""Stage `g2d2_refresh` (a28; Codex a27 review): exact-id Google photometa for the G2-D2 stage-1 DEVELOPMENT tranche, under its OWN new
authorization and ledger. The tranche is 375 exact panorama ids of 100 whole order-tail groups (prep_a27). An append-only whole-group development
allocation is registered BEFORE the first reservation. Built and certified on scratch; a28 executes only the no-network, no-registration preflight.

Reused unchanged by import:
  - the G2-D request path (g2_refresh): request identity / deps, the accepted p4_refresh attempt body, the interpreter and position envelope,
    source-evidence verification, the per-key loop with retries only from the slack, the capacity statement, prior-phase accounting;
  - the ledger (screen_budget): every cap below is a ledger cap, persisted with the binding and enforced at reservation.

Caps (one authorization, one ledger; review a27):
  - 375 keys;
  - 413 aggregate attempts, counting first attempts, retries and charged refused redirects; <= 2 attempts per key;
  - 262,144 decoded AND wire bytes per attempt; 108,265,472 decoded AND wire bytes in total;
  - 90 s deadline per attempt; >= 1 s pacing; server-directed and backoff waits are charged before sleeping, each <= 900 s;
  - a persistent ACTIVE-TIME cap of 413 x (90 + 1) = 37,583 s: every attempt at its full deadline plus pacing. Waits count against it, and a wait
    that would not leave room for the next deadline defers instead, so the phase stops early and never overruns.
The transport is plain http.client, one connection per reserved attempt. Redirects are refused unread and charged; there is no library retry and
no endpoint fallback (allowlisted exact host / path / parameters).

Stages:
  * 'preflight' (network false). Authenticates:
      - the prep_a27 tranche (exact pins), the a14 closure, the frozen order / cap / buffer, the exposure history, and every closed ledger at its
        final state.
    Builds:
      - the exact key list and the allocation entry: whole groups, every capture, every dependence unit; disjoint from every other group and from
        every exposed unit.
    Checks:
      - the allocation register, read-only: absent, or not yet holding a conflicting entry;
      - the binding that release would register: this authorization must not be registered yet, and its ledger path must not exist;
      - the caps priced against an empty ledger, and resources.
    Writes nothing outside its own output directory.
  * 'run' (network true). Requires:
      - the reviewed preflight-only base differing only in EXECUTION_FIELDS, and the reviewed preflight record (this code, every output);
      - the registered binding equal to the preflighted one;
      - the ledger empty or extended only by this tranche's own keys, and every closed ledger unchanged.
    Then the allocation is registered (or exactly recovered) BEFORE any reservation. Source records are authenticated before any reuse or new
    reservation. Then the G2-D loop runs; a crash resumes from the ledger."""
import copy, math, time
from pathlib import Path
import numpy as np, pandas as pd
from . import common as CO, providers as P, raw_records as RR, screen_budget as SB, screen_requests as SR, transport as TR, p4_refresh as PR, g2_refresh as GR, exposure as EX, dev_allocation as DA

S_PRE_NAME, S_RUN_NAME = 'g2d2_preflight', 'g2d2_refresh'
CODE = {**GR.CODE, **{f'acquisition/{n}': CO.HERE / n for n in ('exposure.py', 'dev_allocation.py', 'g2d2_refresh.py')}}
PACKAGES = ('acquisition', 'metadata_intake')
PRE_OUTPUTS = dict(preflight='preflight.json', keys='keys.parquet', allocation='allocation_entry.json', budget='budget.json')
S_PRE = CO.Stage(S_PRE_NAME, PRE_OUTPUTS, CODE, PACKAGES)
S_RUN = CO.Stage(S_RUN_NAME, dict(report='report.json', allocation='allocation.json'), CODE, PACKAGES)
EXECUTION_FIELDS = (('g2', 'stage'), ('g2', 'reviewed_base'), ('g2', 'preflight_record'), ('provider_screen', 'network'))
PHASE = 'G2-D2'
NetworkNotReleased, SourceEvidenceRefused = PR.NetworkNotReleased, PR.SourceEvidenceRefused


class Refused(RuntimeError): pass


# ------------------------------------------------------------------------------------------------------------------------ inputs
def tranche_outputs(pin):
    """{output: path} of the prep_a27 record: through its frozen generation (accepted_record) or a record digest pin (scratch)."""
    if 'generation' in pin: paths, _ = PR.accepted_record(pin, 'prep_a27'); return paths
    rp = Path(pin['record'])
    if CO.sha(rp) != pin['record_sha256']: raise Refused('the tranche stage record differs from its pin: refused')
    out = {}
    for k, e in CO.load_json(rp)['receipt']['outputs'].items():
        f = rp.parent / e['path']
        if CO.sha(f) != e['sha256']: raise Refused(f'tranche output {k} differs from its receipt: refused')
        out[k] = f
    return out


def keys_table(recipe, pos):
    """The exact G2-D2 key list: the reviewed dev_keys / dev_plan digests, 375 unique exact ids, whole order-tail groups beyond cap + buffer,
    positive blocks, no existing record."""
    g = recipe['g2']; t = g['tranche']; x = t['expected']; o = tranche_outputs(t['pin'])
    for k in ('dev_keys', 'dev_plan', 'groups'):
        if CO.sha(o[k]) != x[f'{k}_sha256']: raise Refused(f'the tranche {k} differs from the reviewed digest: refused')
    K = pd.read_parquet(o['dev_keys']).sort_values('order').reset_index(drop=True); K['provider_id'] = K.provider_id.astype(str); K['group'] = K.group.astype(str); K['key'] = g['key_prefix'] + K.provider_id
    plan = CO.load_json(o['dev_plan']); tr = plan['tranche']; od = g['order']; floor = int(od['cap_groups']) + int(od['buffer_groups'])
    if set(K.phase) != {PHASE} or len(K) != x['keys'] or CO.digest(K.key.tolist()) != x['keys_digest'] or CO.digest(K.capture.tolist()) != tr['digest']: raise Refused('the G2-D2 key list differs from the reviewed tranche: refused')
    if K.key.duplicated().any() or K.capture.duplicated().any() or K.provider_id.isin(['', 'nan', 'None']).any(): raise Refused('G2-D2 keys are not unique exact panorama ids: refused')
    if not (K.tier == 'order_tail').all() or K.order_rank.min() < floor or (int(K.order_rank.min()), int(K.order_rank.max())) != (x['ranks'][0], x['ranks'][1]) or K.group.nunique() != x['groups']: raise Refused('a G2-D2 key lies outside the reviewed order-tail ranks / groups (held cap and buffer are protected): refused')
    if (K.existing_record != '').any() or not K.split.isin(['train', 'val']).all(): raise Refused('a G2-D2 key holds an existing record or a non train / val role: refused')
    if not K.block.isin(set(pos)).all(): raise Refused('a G2-D2 key lies in a non-positive block: refused (protection)')
    return K, plan


def history_exact(cfg):
    """The exposure history, read-only, EXACTLY at its recipe-pinned state: (entries, state)."""
    H = EX.History(cfg['root'], cfg.get('anchors', ())); H.__enter__()
    try:
        H.load()
        if H.state() != dict(events=int(cfg['expected']['events']), head=cfg['expected']['head']): raise EX.HistoryRefused(f'exposure history is not at its pinned state ({H.state()}): refused (re-plan)')
        return [dict(e) for e in H.entries()], H.state()
    finally: H.__exit__()


def closed_ledgers(recipe):
    """Every closed earlier ledger, opened read-only through its own binding (a recipe section other than provider_screen is adapted), EXACTLY at
    its pinned final state; their totals (as g2_refresh.prior_phases)."""
    out = []
    for ph in recipe['g2']['prior_phases']:
        rp = Path(ph['recipe']['path'])
        if CO.sha(rp) != ph['recipe']['sha256']: raise Refused(f'closed ledger {ph["name"]}: its recipe differs from the pin: refused')
        r = CO.load_json(rp); sec = ph.get('section', 'provider_screen'); r = dict(r, provider_screen=r[sec])
        with SB.ledger_for(r, ph.get('registry')) as L:
            st = L.state()
            if st != ph['final_state']: raise Refused(f'closed ledger {ph["name"]} is not at its pinned final state ({st}): refused (a closed allowance never moves)')
            t = L.totals(); gg = L.totals('google')
            out.append(dict(name=ph['name'], state='final', ledger=dict(path=str(L.path), **st), attempts=int(t[0]), google_attempts=int(gg[0]), decoded_bytes=int(t[1]), wire_bytes=int(t[2]), active_s=round(L.active_seconds(), 3)))
    return out


def allocation_entry(recipe, K, entries, log=print):
    """The whole-group development allocation: every capture of the selected groups (a14 closure, all providers) and every dependence unit
    (m6 closure); refuses a unit shared with any capture outside those groups, an exposed unit, a reserved / protected group, or a held-cap /
    buffer group of the frozen order."""
    g = recipe['g2']; c = g['closure']; od = g['order']
    paths, i14 = PR.accepted_record(c['prep_a14'], 'prep_a14'); G14 = pd.read_parquet(paths['closure_groups']); G14['group'] = G14.group.astype(str)
    if CO.sha(od['path']) != od['sha256']: raise Refused('the frozen G2-V order differs from its pin: refused (the failed order is immutable evidence)')
    O = pd.read_parquet(od['path']); O['group'] = O.group.astype(str); cap, buf = int(od['cap_groups']), int(od['buffer_groups'])
    groups = sorted(set(K.group)); rank = dict(zip(O.group, O['rank']))
    if any(gr not in rank for gr in groups): raise Refused('a G2-D2 group is not in the frozen order: refused')
    if set(groups) & set(O.group.iloc[:cap + buf]): raise Refused('a G2-D2 group lies in the held cap or the buffer of the frozen order: refused')
    A = G14[G14.group.isin(groups)]
    if set(A.group) != set(groups): raise Refused('a G2-D2 group is missing from the accepted a14 closure: refused')
    bad = A[(A.reserved_role.fillna('') != '') | A.quarantined.astype(bool) | A.eval_held.astype(bool) | A.bad_role.astype(bool) | A.exposed.astype(bool)]
    if len(bad): raise Refused(f'{len(bad)} captures of the G2-D2 groups are reserved / quarantined / eval-held / role-excluded / exposed in a14: refused')
    m6, _ = CO.authenticate_m6(recipe['m6']['consume']); cap6 = pd.read_parquet(m6['captures'], columns=['capture', 'e', 'n', 'm6_component'])
    cl = EX.Closure(cap6.capture, cap6.m6_component, cap6.e, cap6.n, float(c['link_radius_m']), CO.M6_MANIFEST[:12]); U = {r.capture: cl.units(r.capture, r.e, r.n) for r in cap6.itertuples(index=False)}
    caps_ = sorted(A.capture.astype(str)); mine = set(caps_); units = set().union(*[U[x] for x in caps_])
    if set(G14.capture.astype(str)) != set(U): raise Refused('the a14 closure and the m6 captures differ: refused')
    outside = {u for x, us in U.items() if x not in mine for u in us} & units
    if outside: raise Refused(f'{len(outside)} dependence units of the G2-D2 captures belong to captures outside the selected groups: refused (closure incomplete)')
    exposed = set().union(*[set(e['units']) for e in entries]) if entries else set()
    if units & exposed: raise Refused(f'{len(units & exposed)} dependence units of the G2-D2 captures are already exposed: refused')
    x = g['tranche']['expected']
    if len(caps_) != x['captures'] or len(units) != x['units']: raise Refused(f'the allocation covers {len(caps_)} captures / {len(units)} units, not the reviewed {x["captures"]} / {x["units"]}: refused')
    entry = DA.make_entry('development', PHASE, groups, caps_, sorted(units), [rank[gr] for gr in groups], dict(path=od['path'], sha256=od['sha256'], cap_groups=cap, buffer_groups=buf),
                          dict(tranche={k: v for k, v in x.items() if k.endswith('_sha256')}, keys_digest=x['keys_digest'], prep_a14=i14['record_sha256']), dict(m6=CO.M6_MANIFEST, link_radius_m=float(c['link_radius_m'])),
                          statement='G2-D2 stage-1 development groups: metadata first; these groups never return to validation')
    return entry


def budget(recipe, K, priors):
    """The caps priced against an EMPTY ledger (no binding is opened before release), as g2_refresh.capacity_check would state them."""
    c = recipe['provider_screen']['caps']; pa = c['per_attempt']; cap = min(int(c['providers']['google']['attempts']), int(c['total']['attempts']))
    if cap < len(K): raise Refused(f'the caps carry {cap} first attempts for {len(K)} keys: refused (re-size the tranche)')
    worst = cap * (float(pa['deadline_s']) + float(c['providers']['google']['interval_s']))
    att = dict(first_attempts=int(len(K)), retry_slack=int(cap - len(K)), max_attempts=int(cap), worst_case_active_s=round(worst, 1), active_fits=bool(worst <= float(c['total']['active_s'])))
    if not att['active_fits']: raise Refused('the active-time cap cannot hold every attempt at its full deadline plus pacing: refused')
    if int(c['total']['decoded_bytes']) < cap * int(pa['decoded_bytes']) or int(c['total']['wire_bytes']) < cap * int(pa['wire_bytes']): raise Refused('the byte caps cannot hold every attempt at its per-attempt maximum: refused')
    keys = ('attempts', 'google_attempts', 'decoded_bytes', 'wire_bytes', 'active_s'); cur = dict(name=PHASE, state='cap', attempts=int(c['total']['attempts']), google_attempts=int(c['providers']['google']['attempts']), decoded_bytes=int(c['total']['decoded_bytes']), wire_bytes=int(c['total']['wire_bytes']), active_s=int(c['total']['active_s']))
    return dict(caps=c, attempts=att, per_key_attempts=int(c['per_key_attempts']), pacing_s=float(c['providers']['google']['interval_s']), max_wait_s=float(c['max_wait_s']), retry=recipe['provider_screen']['retry'], timeouts=recipe['provider_screen']['timeouts'],
                cumulative=dict(prior=priors, current_caps=cur, spent={k: sum(p[k] for p in priors) for k in keys}, maximum_after_this_phase={k: sum(p[k] for p in priors) + cur[k] for k in keys}),
                forecast=forecast(recipe, len(K), cap, priors),
                stop='the phase stops when every key is resolved or a cap binds (the ledger refuses the next reservation, a wait that does not fit defers): it never overspends and never adds keys')


def forecast(recipe, n, cap, priors):
    """Throughput forecast from the measured rate of a named closed ledger (the executed G2-D metadata phase): never a budget."""
    name = recipe['g2']['forecast_basis']; b = next((p for p in priors if p['name'] == name), None)
    if b is None or not b['attempts']: raise Refused(f'the forecast basis {name!r} is not a closed ledger with attempts: refused')
    iv = float(recipe['provider_screen']['caps']['providers']['google']['interval_s']); rate = b['active_s'] / b['attempts']
    return dict(basis=dict(name=name, attempts=b['attempts'], active_s=b['active_s'], seconds_per_attempt=round(rate, 3)), first_pass_s=round(n * (iv + rate), 1), all_attempts_s=round(cap * (iv + rate), 1), pacing_only_s=round(n * iv, 1),
                statement='a throughput forecast (pacing + the measured G2-D active time per attempt) only; the persistent active-time cap is the worst-case budget')


def inputs_identity(recipe, K, entry, priors, hstate):
    return dict(ledger_binding=SB.binding(recipe), keys_digest=CO.digest(K.key.tolist()), request_deps=GR.request_deps(recipe['provider_screen']), prior_phases=[{k: p[k] for k in ('name', 'ledger')} for p in priors],
                allocation_identity=entry['identity'], exposure_history=hstate, tranche={k: v for k, v in recipe['g2']['tranche']['expected'].items()}, order=dict(sha256=recipe['g2']['order']['sha256'], cap=recipe['g2']['order']['cap_groups'], buffer=recipe['g2']['order']['buffer_groups']))


# ------------------------------------------------------------------------------------------------------------------------ stages
def run(recipe, rsha, out, log=print, http=None, sleep=time.sleep, clock=time.time, registry=None):
    CO.import_closure(CODE, PACKAGES); g = recipe['g2']; cfg = recipe['provider_screen']
    if g.get('stage') not in ('preflight', 'run'): raise Refused(f'unknown g2d2 stage {g.get("stage")!r}: refused')
    if g.get('phase') != PHASE: raise Refused(f'the recipe phase {g.get("phase")!r} is not {PHASE}: refused')
    auth = cfg.get('authorization') or {}
    if auth.get('tranche') != 'G2' or auth.get('phase') != PHASE: raise Refused('the authorization does not name G2-D2: refused (one authorization per phase)')
    pos = GR.positive_blocks(recipe); K, plan = keys_table(recipe, pos); priors = closed_ledgers(recipe)
    if any(str(Path(cfg['ledger']['path'])) == p['ledger']['path'] for p in priors): raise Refused('the G2-D2 ledger is a closed earlier ledger: refused (a new tranche never extends an old allowance)')
    entries, hstate = history_exact(recipe['exposure_history']); entry = allocation_entry(recipe, K, entries, log); base_inputs = inputs_identity(recipe, K, entry, priors, hstate)
    if g['stage'] == 'preflight': return preflight(recipe, rsha, out, K, plan, entry, priors, base_inputs, log, registry)
    rel, pre = gate(recipe, K, entry, base_inputs, registry)
    return execute_run(recipe, rsha, out, K, pos, entry, priors, base_inputs, rel, pre, log, http, sleep, clock, registry)


def preflight(recipe, rsha, out, K, plan, entry, priors, base_inputs, log, registry):
    cfg = recipe['provider_screen']; sd = Path(out) / S_PRE_NAME; sd.mkdir(parents=True, exist_ok=True)
    if cfg.get('network') is not False: raise Refused('a preflight recipe must carry provider_screen.network false: refused')
    rec = S_PRE.complete(sd, rsha, base_inputs, log)
    if rec is not None: return rec
    f, af = SB.files(recipe, registry); lp = Path(cfg['ledger']['path'])
    if f.exists() or af.exists(): raise Refused('the G2-D2 authorization is already registered: refused (registration belongs to the reviewed release)')
    if lp.exists() or Path(str(lp) + '.anchor.json').exists() or cfg['ledger']['registered_state'] != dict(events=0, head='0' * 64): raise Refused('the G2-D2 ledger already exists or is not pinned empty: refused')
    st, rstate, rentries = DA.peek(recipe['g2']['allocation']); how = DA.check_entry(rentries, entry)
    if how == 'recovered': raise Refused('the G2-D2 allocation is already registered: refused (registration belongs to the reviewed release)')
    bud = budget(recipe, K, priors); why = SR.resources_ok(cfg)
    pre = dict(schema='a28-g2d2-preflight-v1', status='preflight: no request, no reservation, no authorization or allocation registration', phase=PHASE, keys=dict(n=int(len(K)), digest=base_inputs['keys_digest'], captures_digest=plan['tranche']['digest'], groups=int(K.group.nunique()),
               ranks=[int(K.order_rank.min()), int(K.order_rank.max())]), allocation=dict(name=entry['name'], identity=entry['identity'], groups=len(entry['groups']), captures=len(entry['captures']), units=len(entry['units']), register_state=st, register=rstate, check=how),
               binding_to_register=base_inputs['ledger_binding'], registry_file=str(f), attempts=bud['attempts'], resources=dict(ok=not why, problems=why), exposure_history=base_inputs['exposure_history'],
               protection=dict(held_cap_groups=int(recipe['g2']['order']['cap_groups']), buffer_groups=int(recipe['g2']['order']['buffer_groups']), frozen_order_sha256=recipe['g2']['order']['sha256'], statement='the held cap, the buffer and the failed frozen order stay unchanged; the selected groups leave validation for good'),
               request=dict(endpoint='the accepted exact-id Google photometa request (find-panorama-by-id)', deps=base_inputs['request_deps'], transport='plain http.client, one connection per reserved attempt; redirects refused unread and charged; no library retry; no endpoint fallback'),
               passed=not why)
    CO.save_parquet(K, sd / S_PRE.outputs['keys']); CO.save_json(sd / S_PRE.outputs['allocation'], entry); CO.save_json(sd / S_PRE.outputs['budget'], bud); CO.save_json(sd / S_PRE.outputs['preflight'], pre)
    if why: raise Refused(f'resources: {why}: refused')
    return S_PRE.write(sd, rsha, base_inputs, dict(preflight=dict(keys=pre['keys'], attempts=bud['attempts'], allocation=pre['allocation']['identity'])), log)


def gate(recipe, K, entry, base_inputs, registry):
    """Release fields, the reviewed preflight-only base, the reviewed preflight record (this code, every output, same inputs), the registered
    binding equal to the preflighted one. Returns (release, preflight)."""
    g = recipe['g2']; cfg = recipe['provider_screen']
    if g.get('stage') != 'run' or cfg.get('network') is not True: raise NetworkNotReleased('G2-D2 requests are not released (g2.stage run + provider_screen.network true required): refused before any registration or reservation')
    rb = g.get('reviewed_base') or {}
    if not rb.get('path') or CO.sha(rb['path']) != rb.get('sha256'): raise Refused('the reviewed base recipe is missing or differs from its pin: refused')
    base = CO.load_json(rb['path']); a, b = copy.deepcopy(base), copy.deepcopy(recipe)
    for sec, k in EXECUTION_FIELDS: a[sec].pop(k, None); b[sec].pop(k, None)
    if a != b or base['provider_screen'].get('network') is not False or base['g2'].get('stage') != 'preflight': raise Refused('the execution recipe differs from the reviewed preflight-only base beyond the release fields: refused')
    pr = g.get('preflight_record') or {}
    if not pr.get('path') or CO.sha(pr['path']) != pr.get('sha256'): raise Refused('the reviewed preflight record is missing or differs from its pin: refused')
    p = Path(pr['path']); r = CO.load_json(p); rc = r['receipt']
    if rc['stage'] != S_PRE_NAME or rc['code'] != CO.code_hashes(CODE) or rc['recipe_sha256'] != rb['sha256']: raise Refused('the preflight record was made by other code / under another recipe: refused')
    if set(rc['outputs']) != set(PRE_OUTPUTS): raise Refused('the preflight receipt does not name exactly the registered outputs: refused')
    for k, e in rc['outputs'].items():
        if CO.sha(p.parent / e['path']) != e['sha256']: raise Refused(f'preflight output {k} differs from its receipt: refused')
    if rc['inputs'] != base_inputs: raise Refused('the preflight was made from other inputs (binding, keys, deps, closed ledgers, allocation, history, tranche or order): refused')
    pre = CO.load_json(p.parent / rc['outputs']['preflight']['path'])
    if not pre['passed'] or CO.load_json(p.parent / rc['outputs']['allocation']['path']) != entry: raise Refused('the preflight did not pass or names another allocation: refused')
    f, af = SB.files(recipe, registry)
    if not f.exists() or CO.load_json(f) != pre['binding_to_register']: raise Refused('the registered G2-D2 binding is missing or differs from the preflighted one: refused')
    return dict(reviewed_base=rb, preflight_record=pr), pre


def execute_run(recipe, rsha, out, K, pos, entry, priors, base_inputs, rel, pre, log, http, sleep, clock, registry):
    cfg = recipe['provider_screen']; sd = Path(out) / S_RUN_NAME; sd.mkdir(parents=True, exist_ok=True); store = RR.Store(cfg['raw_store_root']); mods = P.pinned(cfg['streetlevel_pins'])
    L = SB.ledger_for(recipe, registry)
    try:
        if not PR.own_extension(L, cfg['ledger']['registered_state'], set(K.key)): raise Refused('the G2-D2 ledger moved other than by this tranche\'s own keys: refused')
        R = DA.open_register(recipe['g2']['allocation'], recipe['g2']['allocation'].get('initialize'))
        try: e, how = DA.register(R, entry); alloc = dict(entry=e['name'], identity=e['identity'], how=how, register=R.state())   # BEFORE any reservation (or recovered on resume)
        finally: R.__exit__()
        src = GR.verify_sources(L, K, store, cfg, mods, PHASE)   # BEFORE completed reuse or any new reservation
        rec = S_RUN.complete(sd, rsha, dict(base_inputs, release=rel), log)
        if rec is not None:
            SB.verify_receipt_ledger(rec['receipt'], L); rep = CO.load_json(sd / S_RUN.outputs['report'])
            if (rec.get('sources') or {}).get('digest') != CO.digest(src) or {x['key']: [x['source_record_sha256']] for x in rep['items'] if x['source_record_sha256']} != src: raise SourceEvidenceRefused('completed report / receipt names other source records than the authenticated ledger answers: refused')
            return rec
        ctx = dict(network=True, cfg=cfg, mods=mods, http=http or TR.get, sleep=sleep, clock=clock, log=log, store=store)
        rows, slack = GR.execute(L, K, pos, recipe, ctx, int(pre['attempts']['max_attempts']))
        src = GR.verify_sources(L, K, store, cfg, mods, PHASE)
        if {x['key']: [x['source_record_sha256']] for x in rows if x['source_record_sha256']} != src: raise SourceEvidenceRefused('report rows and authenticated source records differ: refused')
        if closed_ledgers(recipe) != priors: raise Refused('a closed earlier ledger moved during this run: refused')
        for x in rows: x['source_verified'] = bool(x['source_record_sha256'])
        t = L.totals(); gg = L.totals('google'); spent = dict(attempts=int(t[0]), google_attempts=int(gg[0]), decoded_bytes=int(t[1]), wire_bytes=int(t[2]), active_s=round(L.active_seconds(), 3))
        CO.save_json(sd / S_RUN.outputs['allocation'], alloc)
        CO.save_json(sd / S_RUN.outputs['report'], dict(schema='a28-g2d2-report-v1', network=True, phase=PHASE, items=rows, slack_left=slack, sources=dict(n=sum(len(v) for v in src.values()), digest=CO.digest(src)), ledger_after=L.state(), allocation=alloc,
                                                        cumulative=dict(prior=priors, this_phase=spent, total={k: sum(p[k] for p in priors) + spent[k] for k in spent})))
        rec = S_RUN.write(sd, rsha, dict(base_inputs, release=rel), dict(report=dict(states=pd.Series([r['state'] for r in rows]).value_counts().astype(int).to_dict() if rows else {}), sources=dict(n=sum(len(v) for v in src.values()), digest=CO.digest(src))), log)
        rec['receipt']['ledger'] = dict(path=str(L.path), **L.state()); CO.save_json(sd / f'{S_RUN_NAME}.json', rec); return rec
    finally: L.close()
