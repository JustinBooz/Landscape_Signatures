"""Stage `g2d2_refresh` v2 (a29; Codex a28 review A28-P1 / A28-P2): g2d2_refresh with strict allocation evidence. Reused unchanged by import:
the tranche authentication, the keys, the allocation entry, the closed ledgers, the caps / budget / forecast, the inputs identity, and the G2-D
request path and ledger (all caps as in a28). The changes are the stage code identity (this module and dev_allocation_v2) and the evidence rule.

Allocation evidence rule (run stage). It is decided FIRST, before any register initialization, allocation registration, reservation, request or
output write:
  * FRESH = the ledger is exactly at its registered empty state AND the run directory holds no stage record and no output. Only then may the
    register be initialized (once, by this recipe) and the allocation registered. An allocation-first crash (allocation registered, no request
    yet) is fresh too: the exact full entry is recovered from the existing register.
  * ATTEMPTED or COMPLETED = any ledger event, or any record / output in the run directory. Then:
      - the validated EXISTING register (never created), made by this recipe's initialization, must already hold exactly this allocation (full
        entry: dev_allocation_v2);
      - a completed record's allocation output must name that allocation, and a register state that the register extends;
      - missing, truncated, replaced or changed evidence refuses. Nothing is recreated or repaired, and no output is rewritten.
  A ledger-only output rebuild (outputs removed, ledger intact) is ATTEMPTED and therefore needs the intact allocation."""
import copy, time
from pathlib import Path
import pandas as pd
from . import common as CO, providers as P, raw_records as RR, screen_budget as SB, screen_requests as SR, transport as TR, p4_refresh as PR, g2_refresh as GR, exposure as EX, g2d2_refresh as G1, dev_allocation_v2 as DA

S_PRE_NAME, S_RUN_NAME, PRE_OUTPUTS, EXECUTION_FIELDS, PHASE = G1.S_PRE_NAME, G1.S_RUN_NAME, G1.PRE_OUTPUTS, G1.EXECUTION_FIELDS, G1.PHASE
CODE = {**G1.CODE, **{f'acquisition/{n}': CO.HERE / n for n in ('dev_allocation_v2.py', 'g2d2_refresh_v2.py')}}
PACKAGES = G1.PACKAGES
RUN_OUTPUTS = dict(report='report.json', allocation='allocation.json')
S_PRE = CO.Stage(S_PRE_NAME, PRE_OUTPUTS, CODE, PACKAGES)
S_RUN = CO.Stage(S_RUN_NAME, RUN_OUTPUTS, CODE, PACKAGES)
Refused, NetworkNotReleased, SourceEvidenceRefused = G1.Refused, G1.NetworkNotReleased, G1.SourceEvidenceRefused
tranche_outputs, keys_table, history_exact, closed_ledgers, allocation_entry, budget, inputs_identity = G1.tranche_outputs, G1.keys_table, G1.history_exact, G1.closed_ledgers, G1.allocation_entry, G1.budget, G1.inputs_identity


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
    """As g2d2_refresh.preflight, with the full-entry register check (a same-identity entry with other content refuses)."""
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
    pre = dict(schema='a29-g2d2-preflight-v2', status='preflight: no request, no reservation, no authorization or allocation registration', phase=PHASE, keys=dict(n=int(len(K)), digest=base_inputs['keys_digest'], captures_digest=plan['tranche']['digest'], groups=int(K.group.nunique()),
               ranks=[int(K.order_rank.min()), int(K.order_rank.max())]), allocation=dict(name=entry['name'], identity=entry['identity'], full_digest=DA.full_digest(entry), groups=len(entry['groups']), captures=len(entry['captures']), units=len(entry['units']), register_state=st, register=rstate, check=how),
               binding_to_register=base_inputs['ledger_binding'], registry_file=str(f), attempts=bud['attempts'], resources=dict(ok=not why, problems=why), exposure_history=base_inputs['exposure_history'],
               protection=dict(held_cap_groups=int(recipe['g2']['order']['cap_groups']), buffer_groups=int(recipe['g2']['order']['buffer_groups']), frozen_order_sha256=recipe['g2']['order']['sha256'], statement='the held cap, the buffer and the failed frozen order stay unchanged; the selected groups leave validation for good'),
               request=dict(endpoint='the accepted exact-id Google photometa request (find-panorama-by-id)', deps=base_inputs['request_deps'], transport='plain http.client, one connection per reserved attempt; redirects refused unread and charged; no library retry; no endpoint fallback'),
               evidence_rule='run: fresh only with an empty ledger and an empty run directory; otherwise the existing register must already hold the exact full allocation entry (never recreated)', passed=not why)
    CO.save_parquet(K, sd / S_PRE.outputs['keys']); CO.save_json(sd / S_PRE.outputs['allocation'], entry); CO.save_json(sd / S_PRE.outputs['budget'], bud); CO.save_json(sd / S_PRE.outputs['preflight'], pre)
    if why: raise Refused(f'resources: {why}: refused')
    return S_PRE.write(sd, rsha, base_inputs, dict(preflight=dict(keys=pre['keys'], attempts=bud['attempts'], allocation=pre['allocation']['full_digest'])), log)


def gate(recipe, K, entry, base_inputs, registry):
    """As g2d2_refresh.gate, against this code identity; the preflight's allocation must equal the live entry in full."""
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
    if not pre['passed'] or DA.full_digest(CO.load_json(p.parent / rc['outputs']['allocation']['path'])) != DA.full_digest(entry): raise Refused('the preflight did not pass or names another allocation (full entry): refused')
    f, af = SB.files(recipe, registry)
    if not f.exists() or CO.load_json(f) != pre['binding_to_register']: raise Refused('the registered G2-D2 binding is missing or differs from the preflighted one: refused')
    return dict(reviewed_base=rb, preflight_record=pr), pre


def prior_evidence(L, cfg, sd):
    """(attempted, completed, evidence): any ledger event beyond the registered state, any stage record or output in the run directory."""
    reg = cfg['ledger']['registered_state']; moved = L.state() != dict(events=int(reg['events']), head=reg['head'])
    files = sorted(p.name for p in sd.iterdir()) if sd.exists() else []; completed = (sd / f'{S_RUN_NAME}.json').exists()
    return moved, completed, dict(ledger=L.state(), run_dir_files=files)


def strict_allocation(recipe, entry, sd, completed):
    """ATTEMPTED / COMPLETED execution: the existing register must hold exactly this allocation; a completed allocation output must name it and a
    register state the register extends. Reads only."""
    a = recipe['g2']['allocation']; R = DA.open_existing(a, a.get('initialize'))
    try:
        e = DA.require_registered(R, entry); st = R.state()
        if completed:
            ao = sd / RUN_OUTPUTS['allocation']
            if not ao.exists(): raise DA.AllocationRefused('the completed run directory has no allocation output: refused')
            x = CO.load_json(ao)
            if x.get('identity') != entry['identity'] or x.get('full_digest') != DA.full_digest(entry) or not R.has_prefix(x.get('register') or {}): raise DA.AllocationRefused('the completed allocation output names another allocation or a register state this register does not extend: refused')
        return dict(entry=e['name'], identity=e['identity'], full_digest=DA.full_digest(e), how='required (existing)', register=st)
    finally: R.__exit__()


def execute_run(recipe, rsha, out, K, pos, entry, priors, base_inputs, rel, pre, log, http, sleep, clock, registry):
    cfg = recipe['provider_screen']; sd = Path(out) / S_RUN_NAME; store = RR.Store(cfg['raw_store_root']); mods = P.pinned(cfg['streetlevel_pins'])
    L = SB.ledger_for(recipe, registry)
    try:
        if not PR.own_extension(L, cfg['ledger']['registered_state'], set(K.key)): raise Refused('the G2-D2 ledger moved other than by this tranche\'s own keys: refused')
        attempted, completed, ev = prior_evidence(L, cfg, sd)
        if attempted or completed or ev['run_dir_files']:   # FIRST: never initialize or register after requests or outputs exist
            alloc = strict_allocation(recipe, entry, sd, completed)
        else:
            a = recipe['g2']['allocation']; R = DA.open_register(a, a.get('initialize'))
            try: e, how = DA.register(R, entry); alloc = dict(entry=e['name'], identity=e['identity'], full_digest=DA.full_digest(e), how=how, register=R.state())   # BEFORE any reservation; an allocation-first crash recovers here
            finally: R.__exit__()
        sd.mkdir(parents=True, exist_ok=True)
        src = GR.verify_sources(L, K, store, cfg, mods, PHASE)   # BEFORE completed reuse or any new reservation
        rec = S_RUN.complete(sd, rsha, dict(base_inputs, release=rel), log)
        if rec is not None:
            SB.verify_receipt_ledger(rec['receipt'], L); rep = CO.load_json(sd / S_RUN.outputs['report'])
            if (rec.get('sources') or {}).get('digest') != CO.digest(src) or {x['key']: [x['source_record_sha256']] for x in rep['items'] if x['source_record_sha256']} != src: raise SourceEvidenceRefused('completed report / receipt names other source records than the authenticated ledger answers: refused')
            return rec
        if completed: raise Refused('a stage record exists but does not authenticate as completed: refused (never rewritten)')
        ctx = dict(network=True, cfg=cfg, mods=mods, http=http or TR.get, sleep=sleep, clock=clock, log=log, store=store)
        rows, slack = GR.execute(L, K, pos, recipe, ctx, int(pre['attempts']['max_attempts']))
        src = GR.verify_sources(L, K, store, cfg, mods, PHASE)
        if {x['key']: [x['source_record_sha256']] for x in rows if x['source_record_sha256']} != src: raise SourceEvidenceRefused('report rows and authenticated source records differ: refused')
        if closed_ledgers(recipe) != priors: raise Refused('a closed earlier ledger moved during this run: refused')
        for x in rows: x['source_verified'] = bool(x['source_record_sha256'])
        t = L.totals(); gg = L.totals('google'); spent = dict(attempts=int(t[0]), google_attempts=int(gg[0]), decoded_bytes=int(t[1]), wire_bytes=int(t[2]), active_s=round(L.active_seconds(), 3))
        CO.save_json(sd / S_RUN.outputs['allocation'], alloc)
        CO.save_json(sd / S_RUN.outputs['report'], dict(schema='a29-g2d2-report-v2', network=True, phase=PHASE, items=rows, slack_left=slack, sources=dict(n=sum(len(v) for v in src.values()), digest=CO.digest(src)), ledger_after=L.state(), allocation=alloc,
                                                        cumulative=dict(prior=priors, this_phase=spent, total={k: sum(p[k] for p in priors) + spent[k] for k in spent})))
        rec = S_RUN.write(sd, rsha, dict(base_inputs, release=rel), dict(report=dict(states=pd.Series([r['state'] for r in rows]).value_counts().astype(int).to_dict() if rows else {}), sources=dict(n=sum(len(v) for v in src.values()), digest=CO.digest(src))), log)
        rec['receipt']['ledger'] = dict(path=str(L.path), **L.state()); CO.save_json(sd / f'{S_RUN_NAME}.json', rec); return rec
    finally: L.close()
