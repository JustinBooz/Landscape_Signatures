"""Bounded provider metadata recovery stages `provider_apple` and `provider_mapillary` (provider_metadata_handoff.md; m2 preflight reviews
PRE-M2-A1..A4 and PRE-M2-R1..R3; m2 review M2-A1 / M2-A2).

Single process (the ledger lock), requests strictly sequential, >= 1 s between request starts across providers (persisted reservation times), and
server-directed backoff: a numeric or HTTP-date Retry-After is honoured in full (never shortened) and persisted with the attempt's completion; a wait
longer than the configured maximum DEFERS the stage (it returns without requesting; a later invocation waits until the persisted time). A transient
failure without a server delay waits the configured backoff. An unreadable Retry-After defers for the configured conservative time.

One budget per authorization (M2-A1): the ledger is obtained only through the authorization's registered binding (dispatch.ledger_for), never from the
output root; another output root replays the same ledger. Network use is a recipe declaration (`provider.network_authorized`); without it no attempt
is ever reserved and an open key refuses.

Transactions (R1 / R2): the ledger (budget.py) is the only durable result record. An attempt is reserved before the request; its completion line
carries the interpreted result (identity-filtered selected records only) atomically, so there is no checkpoint / index layer that can be lost or
diverge from the accounting. The logical state of every request key is read from the ledger before any request: a key with a terminal completion is
never requested again (zero transport on resume, no duplicate response selection); reservations recorded for another request identity (ordered IDs /
tile pairs, fields, code, config, parser) refuse (no mixed resume) unless that identity is an authenticated migration (dispatch.migrated_deps), which
is read-only: a key holding migrated attempts never receives a new attempt. An interrupted attempt keeps its charge and slot. Per key at most two
attempts: only a transient failure (transport, deadline, 429 / 5xx) may use the second; a parsed response, a malformed response, an overflow or another
4xx is terminal. Authentication failure (401 / 403 / invalid token) stops that provider, also for every later invocation (read from the ledger);
remaining keys become explicit `not_attempted_provider_stopped`. Budget exhaustion makes remaining keys `budget_exhausted`. Nothing is widened.

Completed reuse (M2-A2): a completed stage is returned only after its receipt's ledger prefix is authenticated against the bound ledger and its
registered outputs are rebuilt from the ledger and found byte-identical.

Phases: Apple `pilot` (at most four manifest tiles chosen from the manifest only, covering every build x day) then `rest` only after an operator
review record approving the exact pilot report; Mapillary `probe` (capability probes on the first manifest batch, fixed before any response) then
`refresh` or `skip` per the operator review record of the exact probe report. Under a migration, absent review records are imported from the declared
frozen generation (digests attested by its manifest) and must still equal the reports re-derived from the ledger. Reports and stage outputs are
deterministic functions of the ledger. Stage records name the code that EXECUTED every attempt separately from the code that replays them."""
import email.utils, json, re, shutil, time
from datetime import timezone
from pathlib import Path
import pandas as pd
from .common import REPO, WORK, CODE, OUTPUTS, iso_ms, sha_file, sha_bytes, digest, now, save_json, save_parquet, load_json, code_hashes, stage_receipt, stage_complete
from . import budget as BU, dispatch as DS, fetch as FE

TRANSIENT = ('request_failed', 'read_failed', 'deadline', 'http_429', 'http_500', 'http_502', 'http_503', 'http_504')
GATES = dict(provider_apple=('pilot_report.json', 'pilot_review.json'), provider_mapillary=('probe_report.json', 'probe_review.json'))


class ProviderStopped(RuntimeError): pass
class NetworkNotAuthorized(RuntimeError): pass


def no_network(*a, **k): raise NetworkNotAuthorized('a provider request was attempted although the recipe does not authorize network use: refused')


# ------------------------------------------------------------------------------------------------------------------------ inputs
def provider_inputs(recipe, work=WORK):
    """Authenticate the provider manifest (pinned sha), every file it lists, and the two request manifests it names."""
    root = Path(work); pv = recipe['provider']; mp = root / pv['manifest']; h = sha_file(mp)
    if h != pv['manifest_sha256']: raise RuntimeError(f'provider manifest {h[:12]} differs from the pinned {pv["manifest_sha256"][:12]}: refused')
    man = load_json(mp); bad = {rel: 'missing' if not (root / rel).exists() else 'differs' for rel, s in man['files'].items() if not (root / rel).exists() or sha_file(root / rel) != s}
    if bad: raise RuntimeError(f'provider inputs failed authentication: {bad}')
    for k in ('apple', 'mapillary'):
        rel = pv[k]['requests']
        if rel not in man['files'] or man['files'][rel] != pv[k]['requests_sha256']: raise RuntimeError(f'{k} request manifest is not the one the provider manifest pins: refused')
    if man.get('new_images') is not False or man.get('experiment_authorized') is not False: raise RuntimeError('provider manifest scope is not metadata-only: refused')
    return dict(manifest_sha256=h, files=man['files'], apple_requests=pv['apple']['requests_sha256'], mapillary_requests=pv['mapillary']['requests_sha256'])


def stage_inputs(recipe, name, work=WORK):
    """The input identity a provider stage records and its consumers expect: authenticated provider inputs, the provider / rate / timeout / caps config,
    the ledger binding, the declared migrations and the network declaration."""
    cfg = recipe['provider']
    if cfg['caps'] != BU.CAPS: raise RuntimeError('recipe request / byte caps differ from the enforced ledger caps: refused')
    if not isinstance(cfg.get('network_authorized'), bool): raise RuntimeError('recipe does not declare provider.network_authorized: refused')
    return dict(provider=provider_inputs(recipe, work), config=digest(cfg['apple' if name == 'provider_apple' else 'mapillary']), rate=digest(cfg['rate']), timeouts=digest(cfg['timeouts']), caps=digest(cfg['caps']),
                ledger=digest(DS.binding(recipe)), migrations=digest(cfg.get('migrations', [])), network_authorized=cfg['network_authorized'])


def allowed_deps(recipe, stage):
    """{deps: provenance}: the current request identity plus every authenticated migrated one."""
    cur = DS.request_deps(stage, code_hashes(CODE[stage]), recipe['provider'])
    return cur, dict({cur: dict(generation='current', code=code_hashes(CODE[stage]))}, **DS.migrated_deps(recipe, stage))


def empty_ledger_beside_artifacts(ledger, stage, sd):
    """A ledger without events beside this root's provider artifacts means the budget record was lost: refuse (never a fresh budget over work)."""
    if not ledger.events and any((sd / g).exists() for g in GATES[stage] + (f'{stage}.json',)): raise RuntimeError(f'{stage}: the authorization ledger is empty although this output root holds provider artifacts: refused (no fresh budget over existing work)')


def import_gates(recipe, stage, sd, log):
    """Under a migration, operator review records absent from this output root are imported from the declared frozen generation (manifest-attested)."""
    got = {}
    for name in GATES[stage]:
        if (sd / name).exists(): got[name] = dict(sha256=sha_file(sd / name), source='this output root'); continue
        for m in recipe['provider'].get('migrations', []):
            G = Path(m['generation']); man = load_json(G / 'source_manifest.json'); rel = f'outputs/{stage}/{name}'
            if sha_file(G / 'source_manifest.json') != m['source_manifest_sha256'] or rel not in man['files'] or sha_file(G / rel) != man['files'][rel]: continue
            shutil.copyfile(G / rel, sd / name); got[name] = dict(sha256=sha_file(sd / name), source=f'{G}/{rel} (source manifest {m["source_manifest_sha256"][:12]})'); log(f'{stage}: imported {name} from {G.name}'); break
    return got


# ------------------------------------------------------------------------------------------------------------------------ one logical request
def retry_after_s(value, now_wall):
    """Seconds requested by a Retry-After value: numeric delta-seconds or an HTTP-date; None when absent; 'unparsed' when present but unreadable."""
    if value is None: return None
    v = str(value).strip()
    if re.fullmatch(r'\d+(\.\d+)?', v): return float(v)
    try: dt = email.utils.parsedate_to_datetime(v)
    except (TypeError, ValueError, IndexError): dt = None
    if dt is None: return 'unparsed'
    if dt.tzinfo is None: dt = dt.replace(tzinfo=timezone.utc)
    return max(0.0, dt.timestamp() - float(now_wall))


def _same_request(recorded, request, allowed):
    if {k: v for k, v in recorded.items() if k != 'deps'} != {k: v for k, v in request.items() if k != 'deps'}: return False
    return recorded.get('deps') == request.get('deps') or (allowed is not None and recorded.get('deps') in allowed)


def key_status(ledger, provider, kind, key, request, allowed=None):
    """(history, terminal completion or None) of one logical key from the ledger alone; refuses other request identities (except authenticated
    migrations) and several terminal results."""
    H = ledger.history(provider, key)
    for r, c in H:
        if r['kind'] != kind or not _same_request(r['request'], request, allowed): raise RuntimeError(f'{provider} {key}: recorded attempt {r["attempt"]} was made for another request identity (ordered ids / fields / code / config / parser): refused (no mixed resume)')
    term = [c for r, c in H if c is not None and (kind == 'probe' or c['record']['state'] != 'retryable')]
    if len(term) > 1: raise RuntimeError(f'{provider} {key}: several terminal completions: refused (no duplicate response selection)')
    return H, (term[0] if term else None)


def provider_stopped(ledger, provider):
    return any(e['event'] == 'complete' and e['provider'] == provider and e['record'].get('state') == 'auth_failure' for e in ledger.events)


def resolve(ledger, provider, kind, key, request, allowed=None):
    """The resolved state of a key WITHOUT any request: (state, completion used, history); state 'open' when another attempt may still be made."""
    H, term = key_status(ledger, provider, kind, key, request, allowed)
    if term is not None: return term['record']['state'], term, H
    last = next((c for r, c in reversed(H) if c is not None), None)
    if provider_stopped(ledger, provider): return ('not_attempted_provider_stopped' if not H else 'provider_stopped_after_transient_failure'), last, H
    why = ledger.refusal(provider, kind, key)
    if why is None: return 'open', last, H
    if kind != 'probe' and ledger.totals(provider, key=key)[0] >= ledger.caps[provider]['per_key_attempts']: return 'unresolved_attempts_exhausted', last, H
    return 'budget_exhausted', last, H


def attempt_loop(ledger, provider, kind, key, request, call, interpret, cfg, log, sleep=time.sleep, clock=time.time, allowed=None, network=True):
    """Bring one logical key to a resolved state: zero transport when the ledger already resolves it; otherwise (network authorized, no migrated
    history) wait (persisted spacing / server delay, deferring beyond max_wait_s) -> reserve -> request -> interpret -> complete WITH the interpreted
    result and next-allowed time, atomically. Returns (state, completion used, history). Raises ProviderStopped after an authentication failure,
    BU.ProviderDeferred on a long server delay and NetworkNotAuthorized for an open key without network authorization (before any ledger write)."""
    while True:
        state, comp, H = resolve(ledger, provider, kind, key, request, allowed)
        if state != 'open': return state, comp, H
        if any(r['request'].get('deps') != request.get('deps') for r, c in H): raise RuntimeError(f'{provider} {key}: holds attempts executed by an earlier code version (migrated, read-only): no new attempt is reserved: refused')
        if not network: raise NetworkNotAuthorized(f'{provider} {key} is unresolved and the recipe does not authorize network use: refused (no reservation written)')
        BU.wait_turn(ledger, provider, cfg['min_interval_s'], cfg['max_wait_s'], sleep, clock)
        a, per = ledger.reserve(provider, kind, key, request, clock)
        res = call(per); state, result, note = interpret(res)
        ra = retry_after_s((res.get('headers') or {}).get('retry-after'), clock())
        if ra == 'unparsed': delay = float(cfg['unparsed_retry_after_s'])
        elif ra is not None: delay = max(ra, float(cfg['backoff_s']) if state == 'retryable' else 0.0)   # the server delay in full; never shortened
        else: delay = float(cfg['backoff_s']) if state == 'retryable' else None
        rec = dict(key=key, state=state, note=note, retry_after=ra, **FE.record(res))
        ledger.complete(a, res['accounted_bytes'], rec, result=result, next_allowed=None if delay is None else clock() + delay)
        log(f'{provider} {key}: attempt {a} -> {state} ({res["status"]}, {res["decoded_bytes"]} B' + (f', next request after {delay:.0f} s)' if delay else ')'))
        if state == 'auth_failure': raise ProviderStopped(f'{provider}: authentication failure on {key}')


def classify(res):
    o = res['outcome']
    if o == 'ok': return 'ok'
    if res['status'] in (401, 403): return 'auth_failure'
    if o.startswith(TRANSIENT) or o in TRANSIENT: return 'retryable'
    return 'final_failure'


def attempts_summary(H):
    return [dict(attempt=r['attempt'], completed=c is not None, **({k: c['record'].get(k) for k in ('state', 'status', 'outcome', 'decoded_bytes', 'accounted_bytes', 'wire_bytes', 'sha256', 'headers', 'seconds', 'note', 'retry_after')} if c else dict(state='interrupted_reservation_retained', reserved_bytes=r['reserved_bytes']))) for r, c in H]


def keys_accounting(ledger, provider, keys):
    """Attempts and accounted bytes of a fixed key set (stable once those keys are resolved)."""
    n = b = 0
    for k in keys: x, y = ledger.totals(provider, key=k); n += x; b += y
    return dict(attempts=n, accounted_bytes=b)


def execution_provenance(ledger, provider, keys, allowed):
    """Which code version executed the attempts of these keys (from each reservation's recorded request identity), counted per version."""
    out = {}
    for k in keys:
        for r, c in ledger.history(provider, k):
            p = allowed.get(r['request'].get('deps'), {}); g = p.get('generation', 'unknown')
            e = out.setdefault(g, dict(source_manifest_sha256=p.get('source_manifest_sha256'), request_deps=r['request'].get('deps'), attempts=0, first_attempt=r['attempt'], last_attempt=r['attempt'], first_reserved_at=r.get('at'), last_reserved_at=r.get('at')))
            e['attempts'] += 1; e['first_attempt'] = min(e['first_attempt'], r['attempt']); e['last_attempt'] = max(e['last_attempt'], r['attempt']); e['first_reserved_at'] = min(e['first_reserved_at'], r.get('at')); e['last_reserved_at'] = max(e['last_reserved_at'], r.get('at'))
    return out


def verify_rebuild(sd, receipt, write, log):
    """M2-A2: rebuild the registered outputs from the ledger into a scratch folder and require byte identity with the receipt's outputs."""
    tmp = sd / '.verify_rebuild'; shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir()
    try:
        outs = write(tmp); bad = sorted(k for k, p in outs.items() if sha_file(p) != receipt['outputs'][k]['sha256'])
        if bad or set(outs) != set(receipt['outputs']): raise RuntimeError(f'completed stage outputs {bad} differ from their rebuild from the request ledger: refused')
    finally: shutil.rmtree(tmp, ignore_errors=True)
    log(f'{sd.name}: completed outputs equal their rebuild from the ledger ({len(outs)} outputs)')


# ------------------------------------------------------------------------------------------------------------------------ Apple
def apple_requests(recipe, work=WORK):
    A = pd.read_parquet(Path(work) / recipe['provider']['apple']['requests']); A['timestamp_ms'] = iso_ms(A.expected_captured_at_utc)   # mixed ISO strings parsed explicitly as ISO8601 / UTC, exact milliseconds
    if A.duplicated(['pano_id', 'build_id']).any() or A.pano_id.duplicated().any(): raise RuntimeError('Apple request manifest holds duplicate panoramas: refused')
    return A


def pilot_tiles(A, n):
    """At most n manifest tiles, chosen from the manifest only (no outcome): greedy cover of every build x day combination by the tile holding most
    pairs of a still uncovered combination (ties: tile x, y)."""
    combos = sorted(set(zip(A.build_id, A.day))); chosen = []
    while combos and len(chosen) < n:
        b, d = combos[0]; g = A[(A.build_id == b) & (A.day == d)].groupby(['tile_x', 'tile_y']).size().reset_index(name='n').sort_values(['n', 'tile_x', 'tile_y'], ascending=[False, True, True])
        t = (int(g.tile_x.iloc[0]), int(g.tile_y.iloc[0])); chosen.append(t); sub = A[(A.tile_x == t[0]) & (A.tile_y == t[1])]; cov = set(zip(sub.build_id, sub.day)); combos = [c for c in combos if c not in cov]
    return chosen


def _pano(p):
    tp = p.tile_position; return dict(panoid=str(p.panoid), revision=int(p.revision), timestamp_ms=int(p.timestamp), build_table_idx=int(p.build_table_idx), camera_metadata_idx=[int(i) for i in p.camera_metadata_idx], tile_position=dict(x=int(tp.x), y=int(tp.y), altitude=int(tp.altitude), yaw=int(tp.yaw), pitch=int(tp.pitch), roll=int(tp.roll)), rig_occlusion_score=[int(v) for v in p.rig_metrics.occlusion_score])


def _build(b): return dict(index=int(b.index), build_id=str(b.build_id), data_format_version=int(b.data_format_version), coverage_type=int(b.coverage_type), bucket_id=int(b.bucket_id), lod_with_textures=int(b.lod_with_textures), metrics_version=int(b.metrics_version), data_output_version=int(b.data_output_version))


LENS_KEYS = ('type', 'fov_s', 'fov_h', 'k2', 'k3', 'k4', 'cx', 'cy', 'lx', 'ly'); POSITION_KEYS = ('x', 'y', 'z', 'yaw', 'pitch', 'roll')
BUILD_KEYS = ('index', 'build_id', 'data_format_version', 'coverage_type', 'bucket_id', 'lod_with_textures', 'metrics_version', 'data_output_version')   # output column orders are explicit, never a dict's key order


def _camera(c):
    lp, po = c.lens_projection, c.position
    return dict(camera_number=int(c.camera_number), texture_id=int(c.texture_id), lens=dict(type=int(lp.type), fov_s=float(lp.fov_s), fov_h=float(lp.fov_h), k2=float(lp.k2), k3=float(lp.k3), k4=float(lp.k4), cx=float(lp.cx), cy=float(lp.cy), lx=float(lp.lx), ly=float(lp.ly)), position=dict(x=float(po.x), y=float(po.y), z=float(po.z), yaw=float(po.yaw), pitch=float(po.pitch), roll=float(po.roll)))


def apple_plan(A, deps):
    """{key: (tile, expected pairs, request identity)} in tile order; the identity binds the exact ordered pairs and the dependencies (not the phase)."""
    plan = {}
    for t in sorted({(int(x), int(y)) for x, y in zip(A.tile_x, A.tile_y)}):
        sub = A[(A.tile_x == t[0]) & (A.tile_y == t[1])].sort_values('pano_id'); exp = {int(p): dict(build_id=int(b), timestamp_ms=int(ms), source_id=s) for p, b, ms, s in zip(sub.pano_id, sub.build_id, sub.timestamp_ms, sub.source_id)}
        plan[f'tile_{t[0]}_{t[1]}'] = (t, exp, dict(path='/api/tile', tile=list(t), pairs=len(exp), pairs_sha256=digest([[p, e['build_id'], e['timestamp_ms']] for p, e in sorted(exp.items())]), deps=deps))
    return plan


def apple_interpret(AT, t, exp):
    def interpret(res):
        c = classify(res)
        if c != 'ok': return c, None, res['outcome']
        try: outcomes, selected, receipt = AT.select(res['body'], t, exp)
        except AT.MalformedTile as ex: return 'malformed_response', None, str(ex)[:200]
        sel = {str(p): dict(pano=_pano(s['pano']), raw_pano=AT.b64(s['raw_pano']), pano_index=s['pano_index'], build=_build(s['build']), raw_build=AT.b64(s['raw_build']), build_index=s['build_index'], cameras=[dict(table_index=i, raw=AT.b64(r), **_camera(cc)) for i, r, cc in s['cameras']], other_revisions_in_tile=s['other_revisions_in_tile'], identical_duplicates=s['identical_duplicates']) for p, s in selected.items()}
        return 'parsed', dict(outcomes={str(p): o for p, o in outcomes.items()}, selected=sel, receipt=receipt), ''
    return interpret


def apple(recipe, rsha, out, phase, log=print, http=None, sleep=time.sleep, clock=time.time, work=WORK, registry=None):
    from . import apple_tiles as AT
    out = Path(out); sd = out / 'provider_apple'; sd.mkdir(parents=True, exist_ok=True); cfg = recipe['provider']; ac = cfg['apple']; network = cfg.get('network_authorized') is True
    http = (http or FE.get) if network else no_network
    inputs = stage_inputs(recipe, 'provider_apple', work)
    pb, api = AT.pinned(); endpoint = api.COVERAGE_TILE_ENDPOINT
    if endpoint != ac['endpoint']: raise RuntimeError('pinned coverage endpoint differs from the recipe: refused')
    host = endpoint.split('/')[2]; allowed_hosts = {('https', host, '/api/tile'): frozenset()}
    A = apple_requests(recipe, work); pilot = [f'tile_{x}_{y}' for x, y in pilot_tiles(A, int(ac['pilot_max_tiles']))]
    cur, allowed = allowed_deps(recipe, 'provider_apple'); plan = apple_plan(A, cur)
    rec = stage_complete(sd, 'provider_apple', rsha, inputs, log)
    if rec is not None:
        with DS.ledger_for(recipe, registry) as ledger:
            if rec['receipt']['ledger']['path'] != str(ledger.path): raise RuntimeError('completed stage is bound to another ledger than the authorization binding: refused')
            verify_rebuild(sd, rec['receipt'], lambda dest: apple_tables(A, plan, ledger, allowed, dest)[0], log)
        return rec
    if phase == 'rest':
        gates = import_gates(recipe, 'provider_apple', sd, log); rv = sd / 'pilot_review.json'; pr = sd / 'pilot_report.json'
        if not rv.exists() or not pr.exists(): raise RuntimeError('rest phase requires the pilot report and its operator review: refused')
        r = load_json(rv)
        if r.get('decision') != 'continue' or r.get('pilot_report_sha256') != sha_file(pr): raise RuntimeError('pilot review does not approve the exact pilot report: refused')
        todo = pilot + [k for k in plan if k not in pilot]
    elif phase == 'pilot': todo = pilot; gates = {}
    else: raise ValueError(phase)
    with DS.ledger_for(recipe, registry) as ledger:
        empty_ledger_beside_artifacts(ledger, 'provider_apple', sd); n0 = len(ledger.events)
        if phase == 'rest' and load_json(sd / 'pilot_report.json') != pilot_report(ledger, plan, pilot, allowed): raise RuntimeError('the pilot report differs from the ledger: refused')
        for key in todo:
            t, exp, request = plan[key]
            try: attempt_loop(ledger, 'apple', 'tile', key, request, lambda per, t=t: http(endpoint, None, api._build_coverage_tile_request_headers(t[0], t[1]), allowed_hosts, per, **cfg['timeouts']), apple_interpret(AT, t, exp), cfg['rate'], log, sleep, clock, allowed, network)
            except ProviderStopped as ex: log(f'{ex}: provider stopped; remaining tiles not attempted')
            except BU.ProviderDeferred as ex: log(str(ex)); return dict(deferred=True, provider='apple', until=ex.until, wait_s=ex.wait, ledger=ledger.summary())
        if phase == 'pilot':
            rep = pilot_report(ledger, plan, pilot, allowed); save_json(sd / 'pilot_report.json', rep); log(f'pilot report written: {sha_file(sd / "pilot_report.json")[:12]}'); return rep
        outs, summ = apple_tables(A, plan, ledger, allowed, sd)
        rec = dict(stage='provider_apple', written=now(), recipe_sha256=rsha, **summ, ledger=ledger.summary(), gates=gates, network_authorized=network, requests_this_invocation=sum(e['event'] == 'reserve' for e in ledger.events[n0:]),
                   executed_by=execution_provenance(ledger, 'apple', list(plan), allowed), replayed_by=dict(code=code_hashes(CODE['provider_apple'])),
                   statement='metadata only; exact pano + build + millisecond timestamp; nonselected panoramas counted, never materialised; no camera / calibration / trip claim')
        rec['receipt'] = stage_receipt('provider_apple', rsha, inputs, outs, sd); rec['receipt']['ledger'] = DS.stage_ledger_state(ledger); save_json(sd / 'provider_apple.json', rec)
        log(json.dumps({k: rec[k] for k in ('states', 'tile_states', 'selected_panos', 'selected_camera_rows', 'requests_this_invocation')})); return rec


def pilot_report(ledger, plan, pilot, allowed=None):
    rep = dict(schema='apple-pilot-report-v2', pilot_tiles=pilot, tiles=[], accounting=keys_accounting(ledger, 'apple', pilot))
    for key in pilot:
        t, exp, request = plan[key]; state, comp, H = resolve(ledger, 'apple', 'tile', key, request, allowed); res = (comp or {}).get('result') if state == 'parsed' else None
        rep['tiles'].append(dict(key=key, state=state, pairs=len(exp), receipt=(res or {}).get('receipt'), outcome_states=pd.Series([o['state'] for o in (res or {}).get('outcomes', {}).values()], dtype=object).value_counts().astype(int).to_dict(), attempts=attempts_summary(H)))
    return json.loads(json.dumps(rep, default=str))


def apple_tables(A, plan, ledger, allowed, dest):
    """Write the registered Apple outputs (a deterministic function of the ledger) into `dest`; returns ({key: path}, summary)."""
    rows, P, C, B, T = [], [], [], [], {}
    for key, (t, exp, request) in plan.items():
        state, comp, H = resolve(ledger, 'apple', 'tile', key, request, allowed)
        if state == 'open': raise RuntimeError(f'{key} is unresolved (another attempt is still permitted): run the rest phase to completion before finalising')
        res = comp['result'] if state == 'parsed' else None; rr = (comp or {}).get('record') or {}; hd = rr.get('headers') or {}
        T[key] = dict(state=state, attempt_used=(comp or {}).get('attempt'), receipt=(res or {}).get('receipt'), attempts=attempts_summary(H))
        for _, r in A[(A.tile_x == t[0]) & (A.tile_y == t[1])].iterrows():
            o = res['outcomes'][str(int(r.pano_id))] if res else dict(state=f'tile_{state}')
            rows.append(dict(pano_id=str(r.pano_id), build_id=str(r.build_id), source_id=r.source_id, tile_x=t[0], tile_y=t[1], expected_captured_at_utc=r.expected_captured_at_utc, expected_timestamp_ms=int(r.timestamp_ms), state=o['state'], detail=json.dumps({k: v for k, v in o.items() if k != 'state'}, sort_keys=True), tile_state=state, attempts=len(H), attempt_used=(comp or {}).get('attempt'), response_sha256=rr.get('sha256'), etag=hd.get('etag'), last_modified=hd.get('last-modified')))
        for p, s in ((res or {}).get('selected') or {}).items():
            P.append(dict(pano_id=p, build_id=s['build']['build_id'], tile_x=t[0], tile_y=t[1], pano_index_in_tile=s['pano_index'], revision=s['pano']['revision'], timestamp_ms=s['pano']['timestamp_ms'], build_table_idx=s['pano']['build_table_idx'], camera_metadata_idx=json.dumps(s['pano']['camera_metadata_idx']),
                          tp_x=s['pano']['tile_position']['x'], tp_y=s['pano']['tile_position']['y'], tp_altitude=s['pano']['tile_position']['altitude'], raw_yaw=s['pano']['tile_position']['yaw'], raw_pitch=s['pano']['tile_position']['pitch'], raw_roll=s['pano']['tile_position']['roll'], rig_occlusion_score=json.dumps(s['pano']['rig_occlusion_score']),
                          other_revisions_in_tile=s['other_revisions_in_tile'], identical_duplicates=s['identical_duplicates'], raw_pano_b64=s['raw_pano'], raw_pano_sha256=sha_bytes(s['raw_pano'].encode()), attempt=comp['attempt'], response_sha256=rr.get('sha256'), etag=hd.get('etag')))
            B.append(dict(pano_id=p, build_index=s['build_index'], raw_build_b64=s['raw_build'], **{k: s['build'][k] for k in BUILD_KEYS}))
            for order, c in enumerate(s['cameras']): C.append(dict(pano_id=p, build_id=s['build']['build_id'], camera_order=order, camera_table_index=c['table_index'], camera_number=c['camera_number'], texture_id=c['texture_id'], **{f'lens_{k}': c['lens'][k] for k in LENS_KEYS}, **{f'position_{k}': c['position'][k] for k in POSITION_KEYS}, raw_camera_b64=c['raw']))
    O = pd.DataFrame(rows); outs = {k: Path(dest) / v for k, v in OUTPUTS['provider_apple'].items()}
    if len(O) != len(A) or set(zip(O.pano_id, O.build_id)) != set(zip(A.pano_id.astype(str), A.build_id.astype(str))): raise RuntimeError('Apple outcome ledger does not cover the exact request population: refused')
    for k, rows_ in (('selected_panos', P), ('selected_cameras', C), ('selected_builds', B)): save_parquet(pd.DataFrame(rows_) if rows_ else pd.DataFrame(columns=['pano_id']), outs[k])
    save_parquet(O, outs['outcomes']); save_json(outs['tiles'], T)
    return outs, dict(states=O.state.value_counts().astype(int).to_dict(), tile_states=pd.Series([v['state'] for v in T.values()]).value_counts().astype(int).to_dict(), selected_panos=len(P), selected_camera_rows=len(C))


# ------------------------------------------------------------------------------------------------------------------------ Mapillary
def mapillary_requests(recipe, work=WORK, expected=9776):
    M = pd.read_parquet(Path(work) / recipe['provider']['mapillary']['requests'])
    if M.source_id.duplicated().any() or len(M) != expected: raise RuntimeError(f'Mapillary request manifest is not the exact {expected:,} unique IDs: refused')
    return M


def _probe_result(recs, st, fields):
    """A probe keeps counts only (field presence / validity), never the probe values."""
    return dict(returned=len(recs), missing=len(st.get('missing') or []), unexpected=len(st.get('unexpected_id_digests') or []), inconsistent=len(st.get('inconsistent_duplicates') or []),
                field_values={f: sum(f in r for r in recs.values()) for f in fields}, field_malformed={f: sum(f in b for b in (st.get('malformed_fields') or {}).values()) for f in fields}, status=st.get('status'), error=st.get('error'))


def mapillary_interpret(MM, ids, fields, kind):
    def interpret(res):
        c = classify(res); recs, st = MM.parse(res, ids, fields)
        if st.get('auth_failure'): return 'auth_failure', dict(status=st.get('status'), error=st.get('error')), ''
        state = ('parsed' if st['outcome'] == 'ok' else 'malformed_response') if c == 'ok' else c
        if kind == 'probe': return state, _probe_result(recs, st, fields), json.dumps(st.get('error') or {})
        return state, (dict(recs=recs, st=st) if state == 'parsed' else dict(status=st.get('status'), error=st.get('error'))), json.dumps(st.get('error') or {})
    return interpret


def mapillary(recipe, rsha, out, phase, log=print, http=None, sleep=time.sleep, clock=time.time, tok=None, work=WORK, registry=None):
    from . import mapillary_meta as MM
    out = Path(out); sd = out / 'provider_mapillary'; sd.mkdir(parents=True, exist_ok=True); cfg = recipe['provider']; mc = cfg['mapillary']; network = cfg.get('network_authorized') is True
    http = (http or FE.get) if network else no_network
    inputs = stage_inputs(recipe, 'provider_mapillary', work)
    if mc['base_fields'] != MM.BASE_FIELDS or mc['probe_fields'] != MM.PROBE_FIELDS or any('thumb' in f or 'url' in f for f in mc['base_fields'] + mc['probe_fields']): raise RuntimeError('Mapillary field allowlist differs from the code / contains media fields: refused')
    if phase not in ('probe', 'refresh', 'skip'): raise ValueError(phase)
    M = mapillary_requests(recipe, work, int(mc['expected_ids'])); ids = M.source_id.astype(str).tolist(); bs = int(mc['batch_size'])
    if not 0 < bs <= 50: raise RuntimeError('batch size outside 1..50: refused')
    probe_ids = ids[:bs]   # the first manifest batch, fixed before any response
    cur, allowed = allowed_deps(recipe, 'provider_mapillary')
    probes = [('probe_base', MM.BASE_FIELDS)] + [(f'probe_{f}', ['id', f]) for f in MM.PROBE_FIELDS]
    preq = {k: dict(path='/images', ids_sha256=digest(probe_ids), n=len(probe_ids), fields=f, deps=cur) for k, f in probes}
    def batch_plan(rep):
        fields = MM.BASE_FIELDS + rep['useful_new_fields'] if phase == 'refresh' else []
        batches = [(f'batch_{b // bs:03d}', ids[b:b + bs]) for b in range(0, len(ids), bs)]
        return fields, batches, {k: dict(path='/images', ids_sha256=digest(bi), n=len(bi), fields=fields, deps=cur) for k, bi in batches}
    rec = stage_complete(sd, 'provider_mapillary', rsha, inputs, log)
    if rec is not None:
        with DS.ledger_for(recipe, registry) as ledger:
            if rec['receipt']['ledger']['path'] != str(ledger.path): raise RuntimeError('completed stage is bound to another ledger than the authorization binding: refused')
            rep, r = load_json(sd / 'probe_report.json'), load_json(sd / 'probe_review.json'); fields, batches, breq = batch_plan(rep)
            verify_rebuild(sd, rec['receipt'], lambda dest: mapillary_tables(phase, ids, batches, breq, fields, rep, r, ledger, allowed, dest)[0], log)
        return rec
    gates = import_gates(recipe, 'provider_mapillary', sd, log) if phase != 'probe' else {}
    with DS.ledger_for(recipe, registry) as ledger:
        empty_ledger_beside_artifacts(ledger, 'provider_mapillary', sd); n0 = len(ledger.events)
        tok = tok if tok is not None else (MM.token(REPO) if network and phase in ('probe', 'refresh') and not provider_stopped(ledger, 'mapillary') else None); hdr = MM.headers(tok) if tok else {}
        def run(key, kind, batch_ids, fields, request):
            return attempt_loop(ledger, 'mapillary', kind, key, request, lambda per: http(MM.ENDPOINT, {'image_ids': ','.join(batch_ids), 'fields': ','.join(fields)}, hdr, MM.ALLOWED, per, **cfg['timeouts']), mapillary_interpret(MM, batch_ids, fields, kind), cfg['rate'], log, sleep, clock, allowed, network)
        if phase == 'probe':
            for key, fields in probes:
                try: run(key, 'probe', probe_ids, fields, preq[key])
                except ProviderStopped as ex: log(f'{ex}: provider stopped')
                except BU.ProviderDeferred as ex: log(str(ex)); return dict(deferred=True, provider='mapillary', until=ex.until, wait_s=ex.wait, ledger=ledger.summary())
            rep = probe_report(ledger, probes, preq, probe_ids, MM, allowed); save_json(sd / 'probe_report.json', rep); log(f'probe report: useful new fields {rep["useful_new_fields"]}'); return rep
        rv = sd / 'probe_review.json'; pr = sd / 'probe_report.json'
        if not rv.exists() or not pr.exists(): raise RuntimeError('refresh / skip requires the probe report and its operator review: refused')
        r = load_json(rv); rep = load_json(pr)
        if rep != probe_report(ledger, probes, preq, probe_ids, MM, allowed): raise RuntimeError('the probe report differs from the ledger: refused')
        if r.get('probe_report_sha256') != sha_file(pr) or r.get('decision') != phase: raise RuntimeError('probe review does not approve this phase for the exact probe report: refused')
        if phase == 'refresh' and not rep['useful_new_fields']: raise RuntimeError('refresh refused: the probes found no useful new field (skip the redundant refresh)')
        fields, batches, breq = batch_plan(rep)
        if phase == 'refresh':
            for key, bi in batches:
                try: run(key, 'batch', bi, fields, breq[key])
                except ProviderStopped as ex: log(f'{ex}: provider stopped; remaining batches not attempted')
                except BU.ProviderDeferred as ex: log(str(ex)); return dict(deferred=True, provider='mapillary', until=ex.until, wait_s=ex.wait, ledger=ledger.summary())
        outs, summ = mapillary_tables(phase, ids, batches, breq, fields, rep, r, ledger, allowed, sd)
        rec = dict(stage='provider_mapillary', written=now(), recipe_sha256=rsha, phase=phase, useful_new_fields=rep['useful_new_fields'], **summ, ledger=ledger.summary(), gates=gates, network_authorized=network, requests_this_invocation=sum(e['event'] == 'reserve' for e in ledger.events[n0:]),
                   executed_by=execution_provenance(ledger, 'mapillary', [k for k, _ in probes] + [k for k, _ in batches], allowed), replayed_by=dict(code=code_hashes(CODE['provider_mapillary'])),
                   statement='metadata only; exact IDs and a field allowlist; creator / organization ids only; returned pose-like fields are provider estimates; no camera / campaign claim')
        rec['receipt'] = stage_receipt('provider_mapillary', rsha, inputs, outs, sd); rec['receipt']['ledger'] = DS.stage_ledger_state(ledger); save_json(sd / 'provider_mapillary.json', rec)
        log(json.dumps({k: rec[k] for k in ('phase', 'useful_new_fields', 'states', 'requests_this_invocation')})); return rec


def probe_report(ledger, probes, preq, probe_ids, MM, allowed=None):
    rep = dict(schema='mapillary-probe-report-v2', probe_ids_sha256=digest(probe_ids), probe_ids=len(probe_ids), probes=[], accounting=keys_accounting(ledger, 'mapillary', [k for k, _ in probes]))
    for key, fields in probes:
        state, comp, H = resolve(ledger, 'mapillary', 'probe', key, preq[key], allowed); res = (comp or {}).get('result') or {}; f = None if key == 'probe_base' else fields[-1]
        rep['probes'].append(dict(key=key, fields=fields, state=state, status=((comp or {}).get('record') or {}).get('status'), error=res.get('error'), field_values=res.get('field_values'), field_malformed=res.get('field_malformed'), returned=res.get('returned'), missing=res.get('missing'), unexpected=res.get('unexpected'), attempts=len(H),
                                 field_returned=None if f is None else bool(state == 'parsed' and (res.get('field_values') or {}).get(f, 0) > 0)))
    rep['useful_new_fields'] = sorted(p['fields'][-1] for p in rep['probes'] if p['key'] != 'probe_base' and p['field_returned'] and p['fields'][-1] in MM.USEFUL)
    return json.loads(json.dumps(rep, default=str))


def mapillary_tables(phase, ids, batches, breq, fields, rep, review, ledger, allowed, dest):
    """Write the registered Mapillary outputs (a deterministic function of the ledger and the probe gate records) into `dest`; returns ({key: path}, summary)."""
    rows, ret, B = [], [], {}
    for key, bi in batches:
        if phase == 'skip':
            rows += [dict(provider_id=i, batch=key, state='not_requested_refresh_skipped', attempts=0, attempt_used=None, response_sha256=None) for i in bi]; continue
        state, comp, H = resolve(ledger, 'mapillary', 'batch', key, breq[key], allowed)
        if state == 'open': raise RuntimeError(f'{key} is unresolved (another attempt is still permitted): run the refresh to completion before finalising')
        res = (comp or {}).get('result') or {}; recs = res.get('recs') or {} if state == 'parsed' else {}; st = res.get('st') or {}; rr = (comp or {}).get('record') or {}
        B[key] = dict(state=state, n=len(bi), attempt_used=(comp or {}).get('attempt'), returned=len(recs), missing=len(st.get('missing') or []), unexpected=len(st.get('unexpected_id_digests') or []), inconsistent=len(st.get('inconsistent_duplicates') or []), malformed_ids=len(st.get('malformed_fields') or {}), attempts=attempts_summary(H))
        for i in bi:
            s = 'returned' if i in recs else ('quarantined_inconsistent_duplicate' if i in (st.get('inconsistent_duplicates') or []) else ('missing_in_response' if state == 'parsed' else f'batch_{state}'))
            rows.append(dict(provider_id=i, batch=key, state=s, attempts=len(H), attempt_used=(comp or {}).get('attempt'), response_sha256=rr.get('sha256')))
            if i in recs: ret.append(dict(provider_id=i, batch=key, attempt=comp['attempt'], response_sha256=rr.get('sha256'), retrieved_by='m2_graph_refresh', fields_requested=','.join(fields), values=json.dumps(recs[i], sort_keys=True), malformed_fields=json.dumps((st.get('malformed_fields') or {}).get(i, {}), sort_keys=True)))
    O = pd.DataFrame(rows); R = pd.DataFrame(ret, columns=['provider_id', 'batch', 'attempt', 'response_sha256', 'retrieved_by', 'fields_requested', 'values', 'malformed_fields'])
    if set(O.provider_id) != set(ids) or len(O) != len(ids): raise RuntimeError('Mapillary outcome ledger does not cover the exact request population: refused')
    outs = {k: Path(dest) / v for k, v in OUTPUTS['provider_mapillary'].items()}
    save_json(outs['probes'], dict(report=rep, review=review)); save_parquet(O, outs['outcomes']); save_parquet(R, outs['returned']); save_json(outs['batches'], B)
    return outs, dict(states=O.state.value_counts().astype(int).to_dict())
