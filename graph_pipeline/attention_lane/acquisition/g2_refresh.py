"""Stage `g2_refresh` (a19; Codex a18 review A18-P1): the exact-id Google photometa refresh of ONE G2 metadata phase (G2-D development or G2-V
validation) under that phase's OWN authorization and ledger. Built and certified on scratch ledgers; NO request is released by a19.

What is new against p4_refresh (whose request path, attempt body and source-evidence binding are reused unchanged):
  * the key list comes from the frozen prep_a19 phase table (exact panorama ids, digest-pinned), not from the a14 lists;
  * the phase's ledger is a NEW authorization (`provider_screen.authorization`: tranche G2, phase id). The registry binding is created explicitly at
    release (never by the plan of a19), one ledger per authorization, so the initial a1 authorization is never extended;
  * cumulative phase accounting: every closed earlier phase (the a1 authorization ledger first) is pinned at its FINAL state. Plan and run open each
    one read-only and refuse unless it is byte-for-byte at that state, before any reservation; the plan and the report state the cumulative spend;
  * admission: every key of the phase has exactly one first attempt (the phase is sized to fit its caps; a plan whose caps cannot carry every key
    refuses); retries come only from the slack (caps attempts - keys), in the frozen order; the per-key cap of 2 applies;
  * the position envelope plan id is `<phase>:<capture>`.
Stages: 'plan' (provider_screen.network false; authenticates inputs, the binding and every prior phase; writes the exact key list and budget; no
reservation) and 'run' (network true; the reviewed plan-only base differing only in EXECUTION_FIELDS, the reviewed plan record, the phase ledger at
the plan's state or extended only by this phase's own keys, every prior phase unchanged)."""
import copy, hashlib, json, time
from pathlib import Path
from urllib.parse import urlsplit
import pandas as pd
from . import common as CO, providers as P, raw_records as RR, screen_budget as SB, screen_requests as SR, transport as TR, p4_refresh as PR

S_PLAN_NAME, S_RUN_NAME = 'g2_plan', 'g2_refresh'
REQUEST_CODE = {**SR.REQUEST_CODE, 'acquisition/p4_refresh.py': CO.HERE / 'p4_refresh.py', 'acquisition/g2_refresh.py': CO.HERE / 'g2_refresh.py'}
CODE = dict(REQUEST_CODE)
PACKAGES = ('acquisition', 'metadata_intake')
S_PLAN = CO.Stage(S_PLAN_NAME, dict(plan='plan.json', keys='keys.parquet'), CODE, PACKAGES)
S_RUN = CO.Stage(S_RUN_NAME, dict(report='report.json'), CODE, PACKAGES)
EXECUTION_FIELDS = (('g2', 'stage'), ('g2', 'reviewed_base'), ('g2', 'preflight_record'), ('provider_screen', 'network'))
PHASES = ('G2-D', 'G2-V')
NetworkNotReleased, SourceEvidenceRefused = PR.NetworkNotReleased, PR.SourceEvidenceRefused


def request_deps(cfg): return SR.request_deps(cfg, CO.code_hashes(REQUEST_CODE))


def stage_output(pin, name, output):
    """A prep_a19 output, authenticated through its stage record (and, when given, the frozen generation that holds it)."""
    if 'generation' in pin: paths, _ = PR.accepted_record(pin, name); return paths[output]
    rp = Path(pin['record'])
    if CO.sha(rp) != pin['record_sha256']: raise RuntimeError(f'{name}: stage record differs from its pin: refused')
    e = CO.load_json(rp)['receipt']['outputs'][output]; f = rp.parent / e['path']
    if CO.sha(f) != e['sha256']: raise RuntimeError(f'{name}: output {output} differs from its receipt: refused')
    return f


def keys_table(recipe):
    g = recipe['g2']
    if g.get('phase') not in PHASES: raise RuntimeError(f'unknown G2 phase {g.get("phase")!r}: refused')
    K = pd.read_parquet(stage_output(g['keys'], 'prep_a19', g['keys']['output'])); x = g['expected']
    if 'phase' in K.columns and set(K.phase) != {g['phase']}: raise RuntimeError('the key table belongs to another phase: refused')
    K = K.sort_values('order').reset_index(drop=True); K['provider_id'] = K.provider_id.astype(str); K['key'] = g['key_prefix'] + K.provider_id
    if len(K) != x['keys'] or CO.digest(K.key.tolist()) != x['digest']: raise RuntimeError('the G2 key list differs from the reviewed phase table: refused')
    if K.key.duplicated().any() or K.provider_id.isin(['', 'nan', 'None']).any(): raise RuntimeError('G2 keys are not unique exact panorama ids: refused')
    if not K.block_positive.all(): raise RuntimeError('a G2 key lies in a non-positive block: refused (protection)')
    return K


def prior_phases(recipe):
    """Each closed earlier phase opened read-only through its own binding; it must be EXACTLY at its pinned final state. Returns their totals."""
    out = []
    for ph in recipe['g2']['prior_phases']:
        rp = Path(ph['recipe']['path'])
        if CO.sha(rp) != ph['recipe']['sha256']: raise RuntimeError(f'prior phase {ph["name"]}: its recipe differs from the pin: refused')
        r = CO.load_json(rp)
        with SB.ledger_for(r, ph.get('registry')) as L:   # its own registered binding (None: the default registry)
            st = L.state()
            if st != ph['final_state']: raise RuntimeError(f'prior phase {ph["name"]} is not at its pinned final state ({st}): refused (a closed allowance never moves)')
            t = L.totals(); g = L.totals('google')
            out.append(dict(name=ph['name'], state='final', ledger=dict(path=str(L.path), **st), attempts=int(t[0]), google_attempts=int(g[0]), decoded_bytes=int(t[1]), wire_bytes=int(t[2]), active_s=round(L.active_seconds(), 3)))
    return out


def envelope(r, pos, tol, phase):
    S = pd.DataFrame([dict(plan_id=f'{phase}:{r.capture}', setting=-1, role=phase, block=r.block, block_role=pos.get(r.block, ''), e=r.e, n=r.n, e0=r.e, n0=r.n, e1=r.e, n1=r.n)]); return P.Envelopes(S, pos, float(tol))


def positive_blocks(recipe):
    V = pd.read_parquet(CO.authenticate_m6(recipe['m6']['consume'])[0]['views'], columns=['split', 'block']); g = V.groupby('block').split.agg(lambda s: sorted(set(s)))
    return {b: r[0] for b, r in g.items() if len(r) == 1 and r[0] in ('train', 'val')}


def verify_sources(L, K, store, cfg, mods, phase):
    """As p4_refresh.verify_sources, with the phase's envelope plan id."""
    pins = hashlib.sha256(json.dumps(cfg['streetlevel_pins'], sort_keys=True).encode()).hexdigest(); prov = CO.sha(CO.HERE / 'providers.py'); out = {}
    for r in K.sort_values('order').itertuples(index=False):
        e = PR.entry_for(r.provider_id, mods); u = urlsplit(e['url'])
        for q, c in L.history('google', r.key):
            if c is None or (c.get('record') or {}).get('state') != 'ok': continue
            for rec in ((c.get('result') or {}).get('records') or []):
                d = rec.get('source_record_sha256')
                if not d: raise SourceEvidenceRefused(f'{r.key}: the admitted answer of attempt {c["attempt"]} references no source record: refused')
                s = store.get(d); req = s.get('request') or {}; par = s.get('parser') or {}; adm = s.get('admission') or {}
                checks = (('provider / kind', s.get('provider') == 'google' and s.get('kind') == 'google_photometa_pano' and req.get('provider') == 'google'), ('panorama', s.get('provider_id') == r.provider_id and str(rec.get('provider_id')) == r.provider_id),
                          ('request key', req.get('key') == r.key), ('endpoint / parameters', (req.get('host'), req.get('path')) == (u.hostname, u.path) and req.get('params') == e['params']),
                          ('response body', bool(req.get('body_sha256')) and req.get('body_sha256') == (c.get('record') or {}).get('sha256')), ('parser', par.get('providers_py_sha256') == prov and par.get('streetlevel_pins_sha256') == pins),
                          ('admission envelope', f'{phase}:{r.capture}' in str(adm.get('plan_ids', '')).split('|')))
                bad = [n for n, ok in checks if not ok]
                if bad: raise SourceEvidenceRefused(f'{r.key}: source record {d[:16]} does not match its {", ".join(bad)} binding: refused')
                out.setdefault(r.key, []).append(d)
    return out


def capacity_check(L, K):
    """Every key must have its first attempt inside the phase caps: refuses otherwise (a phase is sized to fit, never trimmed silently)."""
    bs = PR.budget_state(L); cap = min(bs['remaining']['provider_attempts'], bs['remaining']['total_attempts'])
    if cap < len(K): raise RuntimeError(f'the phase caps carry {cap} first attempts for {len(K)} keys: refused (re-size the phase)')
    per = bs['caps']['per_attempt']; worst = cap * (float(per['deadline_s']) + float(bs['caps']['provider']['interval_s']))
    return bs, cap, dict(first_attempts=len(K), retry_slack=int(cap - len(K)), max_attempts=int(cap), worst_case_active_s=round(worst, 1), active_fits=bool(worst <= bs['remaining']['active_s']))


def plan_record(recipe, K, bs, cap, att, priors):
    g = recipe['g2']; cur = dict(name=g['phase'], state='cap', attempts=int(bs['caps']['total']['attempts']), google_attempts=int(bs['caps']['provider']['attempts']), decoded_bytes=int(bs['caps']['total']['decoded_bytes']),
                                 wire_bytes=int(bs['caps']['total']['wire_bytes']), active_s=int(bs['caps']['total']['active_s']))
    keys = ('attempts', 'google_attempts', 'decoded_bytes', 'wire_bytes', 'active_s')
    return dict(schema='a19-g2-plan-v1', status='plan only: NO request sent, no reservation written', phase=g['phase'], tranche='G2', authorization=recipe['provider_screen']['authorization'], ledger=bs['ledger'], budget=bs,
                keys=dict(n=int(len(K)), digest=CO.digest(K.key.tolist()), groups=int(K.group.nunique()) if 'group' in K else None), attempts=att,
                cumulative=dict(prior=priors, current_caps=cur, spent={k: sum(p[k] for p in priors) for k in keys}, maximum_after_this_phase={k: sum(p[k] for p in priors) + cur[k] for k in keys}),
                stop='the phase stops when every key is resolved or a cap binds (the ledger refuses the next reservation: never overspends); it never adds keys',
                exact_identity=dict(rule=f'one exact panorama id per key; another panorama in the answer is a final failure; a record is admitted only inside its own capture envelope (+-{g["position_tolerance_m"]} m) in a positive block', key_prefix=g['key_prefix']),
                request=dict(endpoint='the accepted exact-id Google photometa request (streetview.api find-panorama-by-id)', deps=request_deps(recipe['provider_screen'])), network=bool(recipe['provider_screen']['network']))


def gate(recipe, L, K):
    g = recipe['g2']
    if g.get('stage') != 'run' or recipe['provider_screen'].get('network') is not True: raise NetworkNotReleased('G2 requests are not released (g2.stage run + provider_screen.network true required): refused before any reservation')
    rb = g.get('reviewed_base') or {}
    if not rb.get('path') or CO.sha(rb['path']) != rb.get('sha256'): raise RuntimeError('the reviewed base recipe is missing or differs from its pin: refused')
    base = CO.load_json(rb['path']); a, b = copy.deepcopy(base), copy.deepcopy(recipe)
    for sec, k in EXECUTION_FIELDS: a[sec].pop(k, None); b[sec].pop(k, None)
    if a != b or base['provider_screen'].get('network') is not False or base['g2'].get('stage') != 'plan': raise RuntimeError('the execution recipe differs from the reviewed plan-only base beyond the release fields: refused')
    rec = g.get('preflight_record') or {}
    if not rec.get('path') or CO.sha(rec['path']) != rec.get('sha256'): raise RuntimeError('the reviewed plan record is missing or differs from its pin: refused')
    p = Path(rec['path']); r = CO.load_json(p)
    if r['receipt']['stage'] != S_PLAN_NAME or r['receipt']['code'] != CO.code_hashes(CODE) or r['recipe_sha256'] != rb['sha256']: raise RuntimeError('the plan record was made by other code / under another recipe: refused')
    for k, e in r['receipt']['outputs'].items():
        if CO.sha(p.parent / e['path']) != e['sha256']: raise RuntimeError(f'plan output {k} differs from its receipt: refused')
    pl = CO.load_json(p.parent / r['receipt']['outputs']['plan']['path'])
    if CO.digest(K.key.tolist()) != pl['keys']['digest']: raise RuntimeError('the live key list differs from the reviewed plan: refused')
    if not PR.own_extension(L, pl['ledger'], set(K.key)): raise RuntimeError('the phase ledger moved since the reviewed plan other than by this phase\'s own keys: refused (re-plan)')
    return dict(reviewed_base=rb, preflight_record=rec), pl, int(pl['attempts']['max_attempts'])


def execute(L, K, pos, recipe, ctx, capacity):
    cfg = recipe['provider_screen']; g = recipe['g2']; mods = ctx['mods']; deps = request_deps(cfg); rows = {}; phase = g['phase']
    K = K.sort_values('order'); ent = {r.key: PR.entry_for(r.provider_id, mods) for r in K.itertuples(index=False)}; ctx['allowed'] = P.allowlist({('google', k): e for k, e in ent.items()})
    def one(r):
        e = ent[r.key]; req = P.request_identity('google', r.key, e, deps); itp = P.interpreter('google', e, envelope(r, pos, g['position_tolerance_m'], phase), mods, SR.sink(ctx, 'google', r.key, e))
        with TR.guard(): return PR.attempt_once(L, r.key, e, req, itp, ctx)
    for r in K.itertuples(index=False):
        st, comp, H = SR.resolve(L, 'google', 'pano', r.key, P.request_identity('google', r.key, ent[r.key], deps), None)
        if st == 'open' and not H: st, comp, H = one(r)
        rows[r.key] = (st, comp, H)
    slack = int(capacity) - sum(L.totals('google', key=k)[0] for k in K.key)
    for r in K.itertuples(index=False):
        st, comp, H = rows[r.key]
        while st == 'open' and slack > 0: slack -= 1; st, comp, H = one(r)
    out = []
    for r in K.itertuples(index=False):
        st, comp, H = SR.resolve(L, 'google', 'pano', r.key, P.request_identity('google', r.key, ent[r.key], deps), None); res = (comp or {}).get('result') or {}; recs = res.get('records') or []; rec = recs[0] if recs else {}
        out.append(dict(key=r.key, capture=r.capture, phase=phase, state=st, attempts=len(H), body_sha256=((comp or {}).get('record') or {}).get('sha256'), note=((comp or {}).get('record') or {}).get('note'), source_record_sha256=rec.get('source_record_sha256'),
                        heading_rad=rec.get('heading_rad'), pitch_rad=rec.get('pitch_rad'), roll_rad=rec.get('roll_rad'), admitted_record=bool(rec)))
    return out, slack


def run(recipe, rsha, out, log=print, http=None, sleep=time.sleep, clock=time.time, registry=None):
    CO.import_closure(CODE, PACKAGES); g = recipe['g2']; cfg = recipe['provider_screen']
    if g.get('stage') not in ('plan', 'run'): raise RuntimeError(f'unknown g2 stage {g.get("stage")!r}: refused')
    if g.get('phase') not in PHASES: raise RuntimeError(f'unknown G2 phase {g.get("phase")!r}: refused')
    auth = cfg.get('authorization') or {}
    if auth.get('tranche') != 'G2' or auth.get('phase') != g['phase']: raise RuntimeError('the authorization does not name this G2 phase: refused (one authorization per phase)')
    K = keys_table(recipe); pos = positive_blocks(recipe); mods = P.pinned(cfg['streetlevel_pins'])
    priors = prior_phases(recipe)   # every closed phase at its pinned final state, BEFORE the phase ledger is opened
    L = SB.ledger_for(recipe, registry)
    try:
        if any(str(L.path) == p['ledger']['path'] for p in priors): raise RuntimeError('the phase ledger is a closed earlier phase\'s ledger: refused (a new tranche never extends an old allowance)')
        base_inputs = dict(ledger_binding=SB.binding(recipe), keys_digest=CO.digest(K.key.tolist()), request_deps=request_deps(cfg), prior_phases=[{k: p[k] for k in ('name', 'ledger')} for p in priors])
        if g['stage'] == 'plan':
            if cfg.get('network') is not False: raise RuntimeError('a plan recipe must carry provider_screen.network false: refused')
            sd = Path(out) / S_PLAN_NAME; sd.mkdir(parents=True, exist_ok=True); st = L.state()
            rec = S_PLAN.complete(sd, rsha, dict(base_inputs, ledger=st), log)
            if rec is not None: SB.verify_receipt_ledger(rec['receipt'], L); return rec
            bs, cap, att = capacity_check(L, K); plan = plan_record(recipe, K, bs, cap, att, priors)
            if L.state() != bs['ledger']: raise RuntimeError('the ledger changed during planning: refused')
            CO.save_parquet(K, sd / S_PLAN.outputs['keys']); CO.save_json(sd / S_PLAN.outputs['plan'], plan)
            rec = S_PLAN.write(sd, rsha, dict(base_inputs, ledger=st), dict(plan=dict(keys=plan['keys'], attempts=att, ledger=st)), log); rec['receipt']['ledger'] = dict(path=str(L.path), **L.state()); CO.save_json(sd / f'{S_PLAN_NAME}.json', rec)
            log(f'g2 plan {g["phase"]}: {len(K)} keys, max attempts {cap}'); return rec
        rel, plan, capacity = gate(recipe, L, K); sd = Path(out) / S_RUN_NAME; sd.mkdir(parents=True, exist_ok=True); store = RR.Store(cfg['raw_store_root'])
        src = verify_sources(L, K, store, cfg, mods, g['phase'])   # BEFORE completed reuse, a ledger-only rebuild or any new reservation
        rec = S_RUN.complete(sd, rsha, dict(base_inputs, release=rel), log)
        if rec is not None:
            SB.verify_receipt_ledger(rec['receipt'], L); rep = CO.load_json(sd / S_RUN.outputs['report'])
            if (rec.get('sources') or {}).get('digest') != CO.digest(src) or {x['key']: [x['source_record_sha256']] for x in rep['items'] if x['source_record_sha256']} != src: raise SourceEvidenceRefused('completed report / receipt names other source records than the authenticated ledger answers: refused')
            return rec
        ctx = dict(network=True, cfg=cfg, mods=mods, http=http or TR.get, sleep=sleep, clock=clock, log=log, store=store)
        rows, slack = execute(L, K, pos, recipe, ctx, capacity)
        src = verify_sources(L, K, store, cfg, mods, g['phase'])
        if {x['key']: [x['source_record_sha256']] for x in rows if x['source_record_sha256']} != src: raise SourceEvidenceRefused('report rows and authenticated source records differ: refused')
        if prior_phases(recipe) != priors: raise RuntimeError('a closed earlier phase moved during this run: refused')
        for x in rows: x['source_verified'] = bool(x['source_record_sha256'])
        t = L.totals(); gg = L.totals('google'); spent = dict(attempts=int(t[0]), google_attempts=int(gg[0]), decoded_bytes=int(t[1]), wire_bytes=int(t[2]), active_s=round(L.active_seconds(), 3))
        CO.save_json(sd / S_RUN.outputs['report'], dict(schema='a19-g2-report-v1', network=True, phase=g['phase'], plan_ledger=plan['ledger'], items=rows, slack_left=slack, sources=dict(n=sum(len(v) for v in src.values()), digest=CO.digest(src)), ledger_after=L.state(),
                                                        cumulative=dict(prior=priors, this_phase=spent, total={k: sum(p[k] for p in priors) + spent[k] for k in spent})))
        rec = S_RUN.write(sd, rsha, dict(base_inputs, release=rel), dict(report=dict(states=pd.Series([r['state'] for r in rows]).value_counts().astype(int).to_dict() if rows else {}), sources=dict(n=sum(len(v) for v in src.values()), digest=CO.digest(src))), log)
        rec['receipt']['ledger'] = dict(path=str(L.path), **L.state()); CO.save_json(sd / f'{S_RUN_NAME}.json', rec); return rec
    finally: L.close()
