"""The a1 metadata budget and its single authorization binding (a1 handoff remote limits; transport review cases A1-T01, T02, T04, T08..T10).

`ScreenLedger` extends the accepted hash-chained ledger (metadata_intake/budget.Ledger: append-only, fsynced, chained, anchored, exclusive lock, fail
closed; its event validation is reused unchanged) with the a1 accounting:
  * every reserved attempt counts against the attempt caps (total, per provider, per key, and the capability cap of an UNCERTAIN provider: all apply);
  * RECEIVED (wire) and DECODED bytes are budgeted separately, each per attempt and cumulatively; an unreconciled reservation keeps both maxima;
  * ACTIVE RETRIEVAL time: completed attempts count their measured transport seconds, unreconciled reservations their full deadline, and every
    pacing / server-directed wait counts in full. A wait is charged DURABLY before sleeping (a `reserve` event of kind 'wait', which is never an
    attempt and carries no bytes), so an interrupted wait keeps its full charge; a wait that, together with the next request's deadline, does not fit
    the remaining allowance defers instead (review A1-T-P2). The allowance is a property of the ledger, so a restart or another output root never
    opens a new one;
  * pacing: the next request waits >= the provider's interval after the latest reservation of ANY provider (overall <= 1 / s) and >= every persisted
    server-directed time of that provider; a wait is never shortened, and a wait beyond max_wait (or beyond the active allowance) defers.
One process at a time (the accepted exclusive lock): serialized transport, so a second worker or CLI refuses instead of keeping its own counters.

Binding: one authorization has exactly ONE ledger. WORK/provider_authorizations/<authorization digest>.json is created once (exclusive) with the
ledger path, caps digest and registered state; the ledger's anchor lives beside the binding (not beside the ledger). Every stage obtains the ledger only
through `ledger_for`; the CLI output root never selects a ledger."""
import json, os, time
from pathlib import Path
from metadata_intake import budget as BU
from . import common as CO

REGISTRY = CO.WORK / 'provider_authorizations'


class ScreenLedger(BU.Ledger):
    def totals(self, provider=None, key=None, kind=None):
        """(attempts, decoded bytes, wire bytes); an unreconciled reservation counts at its full maxima."""
        res, done = self.attempts(); n = d = w = 0
        for a, r in res.items():
            if r['kind'] == 'wait': continue   # a charged wait is never an attempt and carries no bytes
            if provider and r['provider'] != provider: continue
            if key is not None and r['key'] != key: continue
            if kind is not None and r['kind'] != kind: continue
            n += 1; c = done.get(a)
            d += c['measured_bytes'] if c else r['reserved_bytes']; w += c['measured_wire_bytes'] if c else r['reserved_wire_bytes']
        return n, d, w

    def active_seconds(self):
        res, done = self.attempts(); s = 0.0
        for a, r in res.items(): s += float(r['wait_s']) if r['kind'] == 'wait' else (float(done[a]['active_s']) if a in done else float(r['reserved_deadline_s']))
        return s

    def charge_wait(self, provider, seconds, clock=time.time):
        """Durable active-time charge of a wait, written BEFORE sleeping (full planned seconds; an interruption keeps it)."""
        self._check(); res, _ = self.attempts(); a = (max(res) + 1) if res else 1
        self._append(dict(event='reserve', attempt=a, provider=provider, kind='wait', key='__wait__', reserved_bytes=0, reserved_wire_bytes=0, reserved_deadline_s=0.0, wait_s=float(seconds), request=None, at=time.strftime('%Y-%m-%dT%H:%M:%S%z'), t_wall=float(clock())))

    def next_allowed(self, provider, interval):
        """As the accepted rule (>= interval after the latest REQUEST reservation of any provider, >= every persisted server-directed time of this provider); charged waits are not requests."""
        ts = [e['t_wall'] + interval for e in self.events if e['event'] == 'reserve' and e.get('kind') != 'wait'] + [e['next_allowed'] for e in self.events if e['event'] == 'complete' and e['provider'] == provider and e.get('next_allowed') is not None]
        return max(ts) if ts else 0.0

    def per_attempt(self, provider):
        """Per-attempt maxima of a provider: its own override (e.g. image assets of different sizes) or the global per-attempt caps."""
        return dict(self.caps['per_attempt'], **self.caps['providers'][provider].get('per_attempt', {}))

    def refusal(self, provider, kind, key, wait_s=0.0):
        self._check(); c = self.caps; t = c['total']; p = c['providers'][provider]; per = self.per_attempt(provider); why = []
        na, nd, nw = self.totals(provider); ta, td, tw = self.totals()
        if na + 1 > p['attempts']: why.append(f'{provider} attempts {na} of {p["attempts"]}')
        if ta + 1 > t['attempts']: why.append(f'total attempts {ta} of {t["attempts"]}')
        if td + per['decoded_bytes'] > t['decoded_bytes']: why.append(f'total decoded bytes {td} + {per["decoded_bytes"]} > {t["decoded_bytes"]}')
        if tw + per['wire_bytes'] > t['wire_bytes']: why.append(f'total received bytes {tw} + {per["wire_bytes"]} > {t["wire_bytes"]}')
        if self.totals(provider, key=key)[0] + 1 > c['per_key_attempts']: why.append(f'{provider} attempts for {key} exhausted ({c["per_key_attempts"]})')
        if p.get('uncertain') and na + 1 > c['capability_attempts']: why.append(f'{provider} capability calls exhausted ({c["capability_attempts"]})')
        if self.active_seconds() + float(wait_s) + float(per['deadline_s']) > float(t['active_s']): why.append(f'active retrieval {self.active_seconds():.0f} s + wait {wait_s:.0f} s + deadline {per["deadline_s"]} s > {t["active_s"]} s')
        return '; '.join(why) if why else None

    def reserve(self, provider, kind, key, request, clock=time.time, waited_s=0.0):
        """waited_s: seconds the caller waited; they must already be charged durably (charge_wait), and the refusal check includes them."""
        if kind == 'wait': raise BU.LedgerRefused('a wait is charged with charge_wait, never reserved as an attempt')
        res0, _ = self.attempts(); charged = sum(r['wait_s'] for r in res0.values() if r['kind'] == 'wait' and r['provider'] == provider)
        if float(waited_s) > charged + 1e-6: raise BU.LedgerRefused(f'{provider}: {waited_s:.1f} s waited but only {charged:.1f} s charged: refused (waits are charged before sleeping)')
        why = self.refusal(provider, kind, key)   # every charged wait is already part of active_seconds
        if why: raise BU.BudgetExhausted(why)
        per = self.per_attempt(provider); res, _ = self.attempts(); a = (max(res) + 1) if res else 1
        self._append(dict(event='reserve', attempt=a, provider=provider, kind=kind, key=key, reserved_bytes=int(per['decoded_bytes']), reserved_wire_bytes=int(per['wire_bytes']), reserved_deadline_s=float(per['deadline_s']),
                          request=request, at=time.strftime('%Y-%m-%dT%H:%M:%S%z'), t_wall=float(clock())))
        self._mono_last = time.monotonic(); return a, per

    def complete(self, attempt, measured_bytes, record, result=None, next_allowed=None):
        self._check(); res, done = self.attempts()
        if attempt not in res or attempt in done: raise BU.LedgerRefused(f'attempt {attempt} is not an open reservation')
        r = res[attempt]; w = int(record.get('wire_bytes') or 0); s = float(record.get('seconds') or 0.0)
        if not 0 <= int(measured_bytes) <= r['reserved_bytes'] or not 0 <= w <= r['reserved_wire_bytes']: raise BU.LedgerRefused(f'attempt {attempt} measured bytes outside its reservation')
        self._append(dict(event='complete', attempt=attempt, provider=r['provider'], key=r['key'], measured_bytes=int(measured_bytes), measured_wire_bytes=w, active_s=min(s, r['reserved_deadline_s']), record=record, result=result,
                          result_sha256=BU.result_digest(result), next_allowed=None if next_allowed is None else float(next_allowed), at=time.strftime('%Y-%m-%dT%H:%M:%S%z')))

    def summary(self):
        res, done = self.attempts(); waits = {a for a, r in res.items() if r['kind'] == 'wait'}; n, d, w = self.totals(); out = dict(attempts=len(set(res) - waits), completed=len(done), interrupted=len(set(res) - set(done) - waits), charged_waits=len(waits), waited_s=round(sum(res[a]['wait_s'] for a in waits), 3), damaged=self.damage, events=len(self.events), head=self.head,
                                                                         total=dict(attempts=n, decoded_bytes=d, wire_bytes=w, active_s=round(self.active_seconds(), 3), caps=self.caps['total']), providers={})
        for p in self.caps['providers']:
            a, d, w = self.totals(p); out['providers'][p] = dict(attempts=a, decoded_bytes=d, wire_bytes=w, cap_attempts=self.caps['providers'][p]['attempts'])
        return out


def wait_turn(ledger, provider, sleep=time.sleep, clock=time.time):
    """Wait the persisted spacing / server delay in full (never shortened). Before each sleep the remaining active allowance must hold the wait AND the
    next request's deadline (else ProviderDeferred) and the wait is charged durably. Returns seconds waited."""
    p = ledger.caps['providers'][provider]; interval = float(p['interval_s']); max_wait = float(ledger.caps['max_wait_s']); waited = 0.0
    w_mono = interval - (time.monotonic() - ledger._mono_last) if ledger._mono_last is not None else 0.0   # in-process spacing, satisfied once slept
    for _ in range(1000):
        until = ledger.next_allowed(provider, interval); w = max(w_mono - waited, until - clock(), 0.0)
        if w <= 0: return waited
        room = float(ledger.caps['total']['active_s']) - ledger.active_seconds() - float(ledger.per_attempt(provider)['deadline_s'])
        if w > max_wait or w > room: raise BU.ProviderDeferred(provider, clock() + w, w)   # deferred, never shortened
        ledger.charge_wait(provider, w, clock); sleep(w); waited += w
    raise BU.ProviderDeferred(provider, ledger.next_allowed(provider, interval), ledger.next_allowed(provider, interval) - clock())


# ------------------------------------------------------------------------------------------------------------------------ binding
def binding(recipe):
    pv = recipe['provider_screen']; pin = pv.get('ledger') or {}
    if not pin.get('path') or not pin.get('registered_state'): raise RuntimeError('recipe pins no a1 request ledger (provider_screen.ledger path + registered state): refused (an output root never selects a ledger)')
    if not Path(pin['path']).is_absolute(): raise RuntimeError('the a1 request ledger path must be absolute (a working directory never selects a ledger): refused')
    return dict(schema='a1-authorization-ledger-binding-v1', authorization_sha256=CO.digest(pv['authorization']), authorization_id=pv['authorization']['id'], ledger_path=str(Path(pin['path'])), caps_sha256=CO.digest(pv['caps']),
                registered_state=dict(events=int(pin['registered_state']['events']), head=pin['registered_state']['head']))


def files(recipe, registry=None):
    d = Path(registry or REGISTRY); h = CO.digest(recipe['provider_screen']['authorization']); return d / f'{h}.json', d / f'{h}.anchor.json'


def register(recipe, log=print, registry=None):
    """Create the authorization's ledger binding once (explicit); an existing binding is accepted only when identical."""
    b = binding(recipe); f, af = files(recipe, registry)
    if f.exists():
        if CO.load_json(f) != b: raise RuntimeError('this authorization is already bound to another ledger / caps: refused (one budget per authorization)')
        log(f'a1 ledger binding already registered: {f.name}'); return b
    p = Path(b['ledger_path'])
    if b['registered_state']['events'] > 0 and not p.exists(): raise RuntimeError(f'pinned ledger {p} is missing: refused')
    if af.exists(): raise RuntimeError(f'a registry anchor {af.name} exists without its binding: refused')
    if p.exists() or Path(str(p) + '.anchor.json').exists():
        if b['registered_state']['events'] == 0: raise RuntimeError(f'a ledger already exists at {p} although the binding registers an empty one: refused')
    f.parent.mkdir(parents=True, exist_ok=True)
    for path, obj in ((af, b['registered_state']), (f, b)):
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644 if path == af else 0o444)
        with os.fdopen(fd, 'w') as fh: json.dump(obj, fh, indent=1, sort_keys=True); fh.flush(); os.fsync(fh.fileno())
    log(f'registered a1 ledger binding {f.name} -> {p} at {b["registered_state"]}'); return b


def ledger_for(recipe, registry=None):
    """The one ledger of this authorization (open, locked, undamaged, extending the registered state). Caller closes it."""
    b = binding(recipe); f, af = files(recipe, registry)
    if not f.exists(): raise RuntimeError('no a1 ledger binding is registered for this authorization: refused (register explicitly; a stage never opens a fresh budget)')
    if CO.load_json(f) != b: raise RuntimeError('recipe ledger pin / caps / authorization differ from the registered binding: refused (one budget per authorization)')
    if not af.exists(): raise RuntimeError('the registry anchor of the a1 binding is missing: refused')
    L = ScreenLedger(b['ledger_path'], caps=recipe['provider_screen']['caps'], anchor=af)
    try:
        if L.damage: raise RuntimeError(f'a1 ledger damaged ({L.damage}): refused')
        if not L.has_prefix(b['registered_state']): raise RuntimeError('a1 ledger does not extend its registered state (missing, truncated or replaced): refused')
    except BaseException: L.close(); raise
    return L


def verify_receipt_ledger(receipt, L):
    """Completed reuse: the receipt's ledger state must be a prefix of the bound, undamaged ledger (later appends are legitimate)."""
    led = receipt.get('ledger') or {}
    if not {'path', 'events', 'head'} <= set(led) or str(L.path) != led['path']: raise RuntimeError('completed screen receipt does not bind the authorization ledger: refused')
    if not L.has_prefix(led): raise RuntimeError('completed screen receipt ledger state is not a prefix of the current ledger (changed history): refused')
