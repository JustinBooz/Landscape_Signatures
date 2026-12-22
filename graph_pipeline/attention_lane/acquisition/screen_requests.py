"""Request execution of the a1 metadata screen: ledger-resolved keys, one bounded attempt at a time, frozen request phases, and the request identity
(the code / config that executes requests, kept apart from the output builder so builder repairs never change an executed request's identity).

Every new interpretation persists the admitted source-native records (acquisition/raw_records.py, A1-P1) before its ledger completion.
Executed identities of earlier code versions are accepted READ-ONLY when the recipe declares them with an archive of the exact executing code:
every archived file re-hashes to its manifest, and the declared identity recomputes from that manifest, the pinned parser files and the unchanged
request configuration. A key holding such history never receives a new attempt from other code (no mixed resume)."""
import shutil, time
from pathlib import Path
from metadata_intake import provider as PV
from . import common as CO, providers as P, transport as TR

ORDER = ('apple', 'google', 'mapillary', 'panoramax', 'commons', 'flickr', 'kartaview')
GiB = 1 << 30
REQUEST_CODE = {**{f'acquisition/{n}': CO.HERE / n for n in ('__init__.py', 'common.py', 'transport.py', 'screen_budget.py', 'providers.py', 'raw_records.py', 'screen_requests.py')},
                **{f'metadata_intake/{n}': CO.LANE / 'metadata_intake' / n for n in ('__init__.py', 'common.py', 'budget.py', 'fetch.py', 'provider.py', 'dispatch.py', 'apple_tiles.py', 'mapillary_meta.py')}}


class NetworkNotAuthorized(RuntimeError): pass
class ResourceStop(RuntimeError): pass


def request_config(cfg): return {k: cfg[k] for k in ('envelope_m', 'google_per_setting', 'timeouts', 'retry')}
def request_deps(cfg, code=None): return CO.digest(dict(code=code if code is not None else CO.code_hashes(REQUEST_CODE), streetlevel=cfg['streetlevel_pins'], config=request_config(cfg)))


def executed_identities(cfg):
    """{deps: provenance} of declared earlier executing code versions, each authenticated against its archive; refuses any mismatch."""
    out = {}
    for x in cfg.get('executed_identities', []):
        mp = Path(x['archive_manifest']['path'])
        if CO.sha(mp) != x['archive_manifest']['sha256']: raise RuntimeError('executed-code archive manifest differs from its pin: refused')
        man = CO.load_json(mp)
        for k, h in man['code'].items():
            if CO.sha(mp.parent / k) != h: raise RuntimeError(f'archived executing code {k} differs from its manifest: refused')
        d = CO.digest(dict(code=man['code'], streetlevel=cfg['streetlevel_pins'], config=request_config(cfg)))
        if d != x['deps'] or man['request_deps'] != d: raise RuntimeError('declared executed request identity does not recompute from its archive and the unchanged request configuration: refused')
        out[d] = dict(archive=str(mp.parent), archive_manifest_sha256=x['archive_manifest']['sha256'], note=x.get('note'))
    return out


def resources_ok(cfg):
    lim = cfg['resources']; why = []
    if shutil.disk_usage(lim['bulk_root']).free < lim['bulk_min_free_gib'] * GiB: why.append(f'{lim["bulk_root"]} free below {lim["bulk_min_free_gib"]} GiB')
    if shutil.disk_usage(lim['home_root']).free < lim['home_reserve_gib'] * GiB: why.append(f'{lim["home_root"]} free below the {lim["home_reserve_gib"]} GiB reserve')
    used = sum(f.stat().st_size for f in Path(lim['work_root']).rglob('*') if f.is_file())
    if used > lim['work_max_gib'] * GiB: why.append(f'workflow metadata {used / GiB:.2f} GiB above {lim["work_max_gib"]} GiB')
    return why


def resolve(L, provider, kind, key, request, allowed=None):
    """(state, completion, history) from the ledger alone; 'open' when one more attempt may be made under every cap."""
    H, term = PV.key_status(L, provider, kind, key, request, allowed)
    if term is not None: return term['record']['state'], term, H
    last = next((c for r, c in reversed(H) if c is not None), None)
    if PV.provider_stopped(L, provider): return ('not_attempted_provider_stopped' if not H else 'provider_stopped_after_transient_failure'), last, H
    why = L.refusal(provider, kind, key)
    if why is None: return 'open', last, H
    if L.totals(provider, key=key)[0] >= L.caps['per_key_attempts']: return 'unresolved_attempts_exhausted', last, H
    return 'budget_exhausted', last, H


def attempt(L, provider, key, entry, request, interpret, ctx):
    """Bring one key to a resolved state (zero transport when the ledger resolves it)."""
    from . import screen_budget as SB
    while True:
        state, comp, H = resolve(L, provider, entry['kind'], key, request, ctx['allowed_deps'])
        if state != 'open': return state, comp, H
        if any(r['request'].get('deps') != request['deps'] for r, c in H): raise RuntimeError(f'{provider} {key}: holds attempts executed by another code version (read-only history): no new attempt is reserved: refused')
        if not ctx['network']: raise NetworkNotAuthorized(f'{provider} {key} is unresolved and network use is not authorized by the recipe: refused (no reservation written)')
        why = resources_ok(ctx['cfg'])
        if why: raise ResourceStop('; '.join(why))
        secrets = ctx['secrets'](provider)
        SB.wait_turn(L, provider, ctx['sleep'], ctx['clock'])
        a, per = L.reserve(provider, entry['kind'], key, request, ctx['clock'])
        res = ctx['http'](entry['url'], P.live_params(provider, entry, secrets), P.headers(provider, entry, ctx['mods'], secrets), ctx['allowed'], P.bound_entry(provider, entry, secrets), per['decoded_bytes'], per['wire_bytes'], **ctx['cfg']['timeouts'])
        try: st, result, note = interpret(res)
        except Exception as ex: st, result, note = 'final_failure', None, f'interpreter_failed:{type(ex).__name__}'
        ra = PV.retry_after_s((res.get('headers') or {}).get('retry-after'), ctx['clock']()); rc = ctx['cfg']['retry']
        if ra == 'unparsed': delay = float(rc['unparsed_retry_after_s'])
        elif ra is not None: delay = max(ra, float(rc['backoff_s']) if st == 'retryable' else 0.0)
        else: delay = float(rc['backoff_s']) if st == 'retryable' else None
        rec = dict(key=key, state=st, note=note, retry_after=ra, **TR.record(res))
        L.complete(a, res['accounted_bytes'], rec, result=result, next_allowed=None if delay is None else ctx['clock']() + delay)
        ctx['log'](f'{provider} {key}: attempt {a} -> {st} ({res["status"]}, {res["wire_bytes"]} B received / {res["decoded_bytes"]} B decoded' + (f', next after {delay:.0f} s)' if delay else ')'))


def sink(ctx, provider, key, entry):
    """The raw source-record sink of one request (A1-P1): records are written before the completion that references them."""
    return P.Sink(ctx['store'], provider, key, entry, CO.sha(CO.HERE / 'providers.py'), ctx['cfg']['streetlevel_pins'])


def phase(L, M, deps, env, mods, ctx, gate, name):
    """One frozen request phase in provider order. Unproductive-path stop: when a provider's FIRST key of the phase ends in a non-authentication 4xx
    (other than 429), its remaining keys of the phase are not attempted and the exact failed condition is recorded (deterministic on replay)."""
    first = set()
    for (prov, key), e in sorted(M.items(), key=lambda kv: (ORDER.index(kv[0][0]), kv[0][1])):
        if (prov, name) in gate: continue
        st, comp, H = attempt(L, prov, key, e, P.request_identity(prov, key, e, deps), P.interpreter(prov, e, env, mods, sink(ctx, prov, key, e)), ctx)
        if prov in first: continue
        first.add(prov); rr = (comp or {}).get('record') or {}
        if st == 'final_failure' and rr.get('status') is not None and 400 <= int(rr['status']) < 500 and int(rr['status']) != 429:
            gate[(prov, name)] = dict(first_key=key, status=int(rr['status']), note=rr.get('note'), statement='first request of the phase failed: provider path stopped as unproductive (no retry loop, no workaround)'); ctx['log'](f'{prov}: {name} stopped after its first request ({rr["status"]})')


def ledger_results(L, manifest, deps, states, gate=None, allowed=None):
    """{(provider, key): interpreted result or None} and per-key (state, attempts, executing identities) from the ledger alone."""
    out = {}; gated = {p for p, _ in (gate or {})}
    for (prov, key), e in manifest.items():
        st, comp, H = resolve(L, prov, e['kind'], key, P.request_identity(prov, key, e, deps), allowed)
        if st == 'open' and prov in gated and not H: st = 'not_attempted_provider_unproductive'
        rr = (comp or {}).get('record') or {}
        states[(prov, key)] = (st, len(H), sorted({r['request'].get('deps') for r, c in H}), dict(attempt=(comp or {}).get('attempt'), body_sha256=rr.get('sha256'), decoded_bytes=rr.get('decoded_bytes'), host=rr.get('host'), path=rr.get('path')))
        out[(prov, key)] = (comp or {}).get('result') if st == 'ok' else None
    return out
