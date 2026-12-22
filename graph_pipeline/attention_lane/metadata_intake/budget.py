"""Persistent request / byte budget and the ONLY durable result record of the provider metadata recovery (provider_metadata_handoff.md, 'Fixed
limits and recovery'; m2 preflight reviews PRE-M2-A1 and PRE-M2-R1..R3).

An append-only JSON-lines ledger. Every event is ONE complete line written with a single write to an O_APPEND descriptor and fsynced; each event
carries `prev`, the sha256 of the previous line (a hash chain), and an anchor file beside the ledger records the event count and chain head after
every append, so interior edits, deletions and truncation to an earlier line boundary are detected. Before every request an attempt and its MAXIMUM
decoded-byte allowance are reserved durably (`reserve`). The later `complete` event reconciles it to the measured decoded bytes exactly once AND
carries the attempt's interpreted result (the identity-filtered selected records, never a raw mixed response) with its digest and any server-directed
next-allowed time, in the same atomic line: there is no window in which a response is accounted complete but its interpreted result is not durable,
so a completed logical request is never requested again. A reservation without completion (crash before / during transport, partial read, crash
before the completion line) keeps its full maximum forever and still occupies its per-key / probe slot; a retry is a new attempt ID.

Fail closed: a torn final line, a malformed / duplicate / dangling event, a broken chain, a result digest mismatch, a ledger shorter than its anchor,
or a missing ledger whose anchor exists refuses every further reservation or completion; the ledger is never truncated, reset or re-initialised. One
process at a time: an exclusive non-blocking lock is held for the ledger's lifetime; a second owner refuses. Events carry no credential, header value
or token-bearing URL."""
import fcntl, hashlib, json, os, time
from pathlib import Path

CAPS = dict(apple=dict(attempts=82, bytes=343932928, per_attempt_bytes=4194304, per_key_attempts=2), mapillary=dict(attempts=408, bytes=427819008, per_attempt_bytes=1048576, per_key_attempts=2, probe_attempts=16),
            total=dict(attempts=490, bytes=771751936))
GENESIS = '0' * 64


class BudgetExhausted(RuntimeError): pass
class LedgerRefused(RuntimeError): pass
class ProviderDeferred(RuntimeError):
    def __init__(self, provider, until, wait):
        self.provider, self.until, self.wait = provider, until, wait; super().__init__(f'{provider}: next request not allowed for {wait:.0f} s (persisted server-directed backoff / spacing): deferred, not shortened')


def _sha(b): return hashlib.sha256(b).hexdigest()
def result_digest(result): return _sha(json.dumps(result, sort_keys=True).encode())


class Ledger:
    def __init__(self, path, caps=None, anchor=None):
        self.path = Path(path); self.path.parent.mkdir(parents=True, exist_ok=True); self.caps = caps or CAPS; self.anchor = Path(anchor) if anchor else Path(str(self.path) + '.anchor.json')   # a dispatch binding keeps its anchor in its registry, away from the ledger
        self.events = []; self.heads = []; self.damage = None; self._mono_last = None; self.head = GENESIS
        self._lock = open(str(self.path) + '.lock', 'w')
        try: fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError: self._lock.close(); raise LedgerRefused(f'budget ledger {self.path} is owned by another process: refused (no parallel acquisition)')
        anc = json.loads(self.anchor.read_text()) if self.anchor.exists() else None
        if not self.path.exists() and anc is not None and anc['events'] > 0: self.damage = f'ledger missing although its anchor records {anc["events"]} events'
        raw = self.path.read_bytes() if self.path.exists() else b''
        if raw and not raw.endswith(b'\n'): self.damage = self.damage or 'torn final line (interrupted append)'
        lines = [] if not raw else raw.split(b'\n')[:-1] if raw.endswith(b'\n') else raw.split(b'\n')[:-1]
        res, done = set(), set()
        for i, line in enumerate(lines):
            try: ev = json.loads(line)
            except ValueError: self.damage = self.damage or f'malformed line {i + 1}'; break
            if ev.get('prev') != self.head: self.damage = self.damage or f'hash chain broken at line {i + 1}'; break
            e = ev.get('event')
            if e == 'reserve':
                if ev['attempt'] in res: self.damage = self.damage or f'duplicate attempt id {ev["attempt"]}'
                res.add(ev['attempt'])
            elif e == 'complete':
                if ev['attempt'] not in res or ev['attempt'] in done: self.damage = self.damage or f'completion without an open reservation (attempt {ev["attempt"]})'
                if result_digest(ev.get('result')) != ev.get('result_sha256'): self.damage = self.damage or f'result digest mismatch (attempt {ev["attempt"]})'
                done.add(ev['attempt'])
            else: self.damage = self.damage or f'unknown event at line {i + 1}'
            self.events.append(ev); self.head = _sha(line); self.heads.append(self.head)
        if anc is not None and not self.damage:
            if len(self.events) < anc['events']: self.damage = f'ledger holds {len(self.events)} events but its anchor recorded {anc["events"]} (truncated)'
            elif len(self.events) == anc['events'] and self.head != anc['head']: self.damage = 'ledger chain head differs from its anchor'
            elif anc['events'] and _sha(lines[anc['events'] - 1]) != anc['head']: self.damage = 'ledger prefix differs from its anchor'
        if anc is None and self.events and not self.damage: self.damage = 'ledger holds events but its anchor is missing'

    def close(self):
        try: fcntl.flock(self._lock, fcntl.LOCK_UN)
        finally: self._lock.close()

    def __enter__(self): return self
    def __exit__(self, *a): self.close()

    def _check(self):
        if self.damage: raise LedgerRefused(f'budget ledger {self.path} is damaged ({self.damage}): every further reservation is refused; it is not truncated, reset or re-initialised')

    def _write_anchor(self):
        tmp = self.anchor.with_name(self.anchor.name + '.tmp')
        with tmp.open('w') as f: json.dump(dict(events=len(self.events), head=self.head), f); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, self.anchor); d = os.open(self.path.parent, os.O_RDONLY)
        try: os.fsync(d)
        finally: os.close(d)

    def _append(self, ev):
        self._check()
        if not self.anchor.exists() and not self.events: self.anchor.parent.mkdir(parents=True, exist_ok=True); self._write_anchor()   # the empty anchor precedes the first event: a crash after the first append is 'ledger ahead', not 'anchor missing'
        ev = dict(ev, prev=self.head); line = json.dumps(ev, sort_keys=True).encode(); data = line + b'\n'
        fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            if os.write(fd, data) != len(data): self.damage = 'short ledger write'; raise LedgerRefused('short ledger write: refused')
            os.fsync(fd)
        finally: os.close(fd)
        self.events.append(json.loads(line)); self.head = _sha(line); self.heads.append(self.head); self._write_anchor()   # kept exactly as serialised: an in-process event equals its reloaded form (deterministic consumers)

    def attempts(self):
        return {e['attempt']: e for e in self.events if e['event'] == 'reserve'}, {e['attempt']: e for e in self.events if e['event'] == 'complete'}

    def history(self, provider, key):
        """[(reserve event, complete event or None)] of one logical request key, in attempt order."""
        res, done = self.attempts(); return [(r, done.get(a)) for a, r in sorted(res.items()) if r['provider'] == provider and r['key'] == key]

    def totals(self, provider=None, key=None, kind=None):
        """Attempts and accounted bytes; an unreconciled reservation counts at its full maximum."""
        res, done = self.attempts(); n = 0; b = 0
        for a, r in res.items():
            if provider and r['provider'] != provider: continue
            if key is not None and r['key'] != key: continue
            if kind is not None and r['kind'] != kind: continue
            n += 1; b += done[a]['measured_bytes'] if a in done else r['reserved_bytes']
        return n, b

    def refusal(self, provider, kind, key):
        """None when one more attempt of this key may be reserved, else the exhausted caps."""
        self._check(); c = self.caps[provider]; per = c['per_attempt_bytes']; na, nb = self.totals(provider); ta, tb = self.totals(); why = []
        if na + 1 > c['attempts']: why.append(f'{provider} attempts {na} of {c["attempts"]}')
        if nb + per > c['bytes']: why.append(f'{provider} bytes {nb} + {per} > {c["bytes"]}')
        if ta + 1 > self.caps['total']['attempts']: why.append(f'total attempts {ta} of {self.caps["total"]["attempts"]}')
        if tb + per > self.caps['total']['bytes']: why.append(f'total bytes {tb} + {per} > {self.caps["total"]["bytes"]}')
        if kind == 'probe':
            if self.totals(provider, kind='probe')[0] + 1 > c.get('probe_attempts', 0): why.append(f'{provider} probe attempts exhausted ({c.get("probe_attempts", 0)})')
        elif self.totals(provider, key=key)[0] + 1 > c['per_key_attempts']: why.append(f'{provider} attempts for {key} exhausted ({c["per_key_attempts"]})')
        return '; '.join(why) if why else None

    def reserve(self, provider, kind, key, request, clock=time.time):
        """Reserve one attempt (kind 'tile' / 'batch' / 'probe') at the per-attempt maximum; BudgetExhausted when any cap would be exceeded."""
        why = self.refusal(provider, kind, key)
        if why: raise BudgetExhausted(why)
        per = self.caps[provider]['per_attempt_bytes']; res, _ = self.attempts(); a = (max(res) + 1) if res else 1
        self._append(dict(event='reserve', attempt=a, provider=provider, kind=kind, key=key, reserved_bytes=per, request=request, at=time.strftime('%Y-%m-%dT%H:%M:%S%z'), t_wall=float(clock()))); self._mono_last = time.monotonic(); return a, per

    def complete(self, attempt, measured_bytes, record, result=None, next_allowed=None):
        """Reconcile one reservation exactly once, atomically with its interpreted result and any server-directed next-allowed wall time."""
        self._check(); res, done = self.attempts()
        if attempt not in res or attempt in done: raise LedgerRefused(f'attempt {attempt} is not an open reservation')
        if not 0 <= int(measured_bytes) <= res[attempt]['reserved_bytes']: raise LedgerRefused(f'attempt {attempt} measured {measured_bytes} B outside its reservation')
        self._append(dict(event='complete', attempt=attempt, provider=res[attempt]['provider'], key=res[attempt]['key'], measured_bytes=int(measured_bytes), record=record, result=result, result_sha256=result_digest(result),
                          next_allowed=None if next_allowed is None else float(next_allowed), at=time.strftime('%Y-%m-%dT%H:%M:%S%z')))

    def next_allowed(self, provider, interval):
        """Earliest wall time of the next request of `provider`: >= interval after the latest persisted reservation of ANY provider (one request per
        second overall) and >= every persisted server-directed time of this provider."""
        ts = [e['t_wall'] + interval for e in self.events if e['event'] == 'reserve'] + [e['next_allowed'] for e in self.events if e['event'] == 'complete' and e['provider'] == provider and e.get('next_allowed') is not None]
        return max(ts) if ts else 0.0

    def state(self):
        return dict(events=len(self.events), head=self.head)

    def has_prefix(self, state):
        """True when a recorded (events, head) state is a prefix of this ledger's chain."""
        n = int(state['events']); return n == 0 and state['head'] == GENESIS or 0 < n <= len(self.heads) and self.heads[n - 1] == state['head']

    def summary(self):
        res, done = self.attempts(); out = dict(attempts=len(res), completed=len(done), interrupted=len(set(res) - set(done)), damaged=self.damage, events=len(self.events), head=self.head)
        for p in ('apple', 'mapillary'):
            n, b = self.totals(p); out[p] = dict(attempts=n, accounted_bytes=b, cap_attempts=self.caps[p]['attempts'], cap_bytes=self.caps[p]['bytes'])
        n, b = self.totals(); out['total'] = dict(attempts=n, accounted_bytes=b, cap_attempts=self.caps['total']['attempts'], cap_bytes=self.caps['total']['bytes']); return out


def wait_turn(ledger, provider, interval, max_wait, sleep=time.sleep, clock=time.time):
    """Block until the persisted spacing / server-directed time allows the next request (never shortened); defer (ProviderDeferred) instead of
    sleeping longer than max_wait. In-process spacing is also kept on the monotonic clock."""
    if ledger._mono_last is not None:
        d = time.monotonic() - ledger._mono_last
        if d < interval: sleep(interval - d)
    for _ in range(1000):
        until = ledger.next_allowed(provider, interval); w = until - clock()
        if w <= 0: return
        if w > max_wait: raise ProviderDeferred(provider, until, w)
        sleep(w)
    raise ProviderDeferred(provider, ledger.next_allowed(provider, interval), ledger.next_allowed(provider, interval) - clock())
