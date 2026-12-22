"""Append-only role allocation register (a28; Codex a27 review). Whole closure groups are allocated to ONE role, once, before any request that
uses them. A later step may never reuse an allocated group, capture or dependence unit for another role; in particular a validation planner must
call `guard`.

Storage: the exposure history's machinery, reused unchanged (exposure.History):
  - a hash-chained, append-only chain.jsonl and entry files bound by their digests;
  - anchors beside the root and on another disk;
  - an exclusive lock beside the root;
  - an explicit one-time initialization.
An allocation is a `register` event.

Rules:
  * Entry content: role, phase, the whole groups, every capture of every group (all providers), every dependence unit of those captures, the
    frozen order / cap / buffer it respects, and its source pins. Its identity is the digest of (role, phase, groups, captures, units).
  * An identical identity recovers. Otherwise a group, capture or unit shared with any existing entry refuses (append-only: no entry is ever
    changed, removed or split).
  * Groups of the frozen order's held cap or buffer (rank < cap + buffer) are never allocatable here.
  * `guard(R, role, ...)` refuses using an allocated group / capture / unit for another role."""
from pathlib import Path
from . import common as CO, exposure as EX

SCHEMA = 'a28-role-allocation-v1'
ROLES = ('development', 'validation', 'fit')


class AllocationRefused(RuntimeError): pass


def _wrap(fn, *a, **k):
    try: return fn(*a, **k)
    except EX.HistoryRefused as ex: raise AllocationRefused(f'allocation register: {ex}') from None


def identity(role, phase, groups, captures, units): return CO.digest(dict(role=role, phase=phase, groups=sorted(map(str, groups)), captures=sorted(map(str, captures)), units=sorted(map(str, units))))


def make_entry(role, phase, groups, captures, units, ranks, order, source, closure, statement=''):
    if role not in ROLES: raise AllocationRefused(f'unknown role {role!r}: refused')
    tid = identity(role, phase, groups, captures, units)
    return dict(schema=SCHEMA, name=f'{role[:3]}_{phase.lower().replace("-", "")}_{tid[:16]}', identity=tid, role=role, phase=phase, groups=sorted(map(str, groups)), captures=sorted(map(str, captures)), units=sorted(map(str, units)),
                ranks=dict(min=int(min(ranks)), max=int(max(ranks))), frozen_order=order, source=source, closure=closure, statement=statement)


def open_register(cfg, initialize=None):
    """Locked, validated register extending its pinned state; initializes once only on an explicit genesis declaration. Caller closes it."""
    return _wrap(EX.open_history, cfg, initialize)


def peek(cfg):
    """Read-only state for a preflight: ('absent', genesis) when nothing exists yet (release initializes it), else the validated state and entries.
    Refuses a partial or diverging register."""
    R = EX.History(cfg['root'], cfg.get('anchors', ()))
    if not R.exists(): return 'absent', dict(events=0, head=EX.GENESIS), []   # nothing is created (not even a lock file)
    R.__enter__()
    try:
        _wrap(R.load)
        if not R.has_prefix(cfg['expected']): raise AllocationRefused(f'allocation register does not extend its pinned state ({cfg["expected"]["events"]} events): refused')
        return 'present', R.state(), R.entries()
    finally: R.__exit__()


def check_entry(entries, entry):
    """'recovered' for the identical identity; else refuse any shared group / capture / unit; 'new' otherwise."""
    for e in entries:
        if e['identity'] == entry['identity']:
            if (e['role'], e['phase'], e['groups'], e['captures'], e['units']) != (entry['role'], entry['phase'], entry['groups'], entry['captures'], entry['units']): raise AllocationRefused('an entry with this identity holds other content: refused')
            return 'recovered'
    for e in entries:
        for k in ('groups', 'captures', 'units'):
            ov = set(e[k]) & set(entry[k])
            if ov: raise AllocationRefused(f'{len(ov)} {k} are already allocated to {e["role"]} ({e["name"]}): refused (append-only; never reallocated or split)')
    return 'new'


def register(R, entry):
    """Under the held lock: identical recovery returns the recorded entry; overlap refuses; otherwise append."""
    how = check_entry(R.entries(), entry)
    if how == 'recovered': return next(e for e in R.entries() if e['identity'] == entry['identity']), 'recovered'
    _wrap(R._append, dict(event='register', name=entry['name'], entry=entry, entry_sha256=EX.entry_digest(entry)), entry); return entry, 'registered'


def require_registered(R, entry):
    for e in R.entries():
        if e['identity'] == entry['identity'] and e == entry: return e
    raise AllocationRefused(f'allocation {entry["name"]} is not in the validated register: refused (a completed stage is never reused without its allocation)')


def guard(entries, role, groups=(), captures=(), units=()):
    """Refuse using any group / capture / unit allocated to ANOTHER role (e.g. a validation planner on development groups)."""
    want = dict(groups=set(map(str, groups)), captures=set(map(str, captures)), units=set(map(str, units)))
    for e in entries:
        if e['role'] == role: continue
        for k, v in want.items():
            ov = v & set(e[k])
            if ov: raise AllocationRefused(f'{len(ov)} {k} are allocated to {e["role"]} ({e["name"]}): refused for {role}')
    return True
