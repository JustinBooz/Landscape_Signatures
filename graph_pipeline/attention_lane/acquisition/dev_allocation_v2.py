"""Role allocation register, v2 (a29; Codex a28 review A28-P1 / A28-P2). Same storage and rules as dev_allocation (reused by import), with two
repairs:
  * A28-P2: recovery requires the COMPLETE canonical entry, compared by its full digest: role, phase, groups, captures and units, AND schema,
    name, source, closure, frozen order, ranks and statement. An entry with the same component identity but any other content refuses, because
    component identity is not complete evidence identity.
  * A28-P1: `open_existing` returns a validated EXISTING register made by this recipe's initialization, and never creates one. Completed or
    already-attempted execution must find its recorded allocation there; missing or changed history is never recreated or repaired."""
from . import common as CO, exposure as EX, dev_allocation as DA1

SCHEMA, ROLES, AllocationRefused = DA1.SCHEMA, DA1.ROLES, DA1.AllocationRefused
identity, make_entry, peek, guard, open_register, _wrap = DA1.identity, DA1.make_entry, DA1.peek, DA1.guard, DA1.open_register, DA1._wrap


def full_digest(entry): return EX.entry_digest(entry)


def check_entry(entries, entry):
    """'recovered' only for an entry whose COMPLETE content is already registered; same identity with other content refuses; any shared group /
    capture / unit with another entry refuses; 'new' otherwise."""
    for e in entries:
        if e['identity'] == entry['identity']:
            if full_digest(e) != full_digest(entry):
                diff = sorted(k for k in set(e) | set(entry) if e.get(k) != entry.get(k))
                raise AllocationRefused(f'an allocation with this identity is registered with other content ({", ".join(diff)}): refused (component identity is not complete evidence identity)')
            return 'recovered'
    for e in entries:
        for k in ('groups', 'captures', 'units'):
            ov = set(e[k]) & set(entry[k])
            if ov: raise AllocationRefused(f'{len(ov)} {k} are already allocated to {e["role"]} ({e["name"]}): refused (append-only; never reallocated or split)')
    return 'new'


def register(R, entry):
    """Under the held lock: exact full-entry recovery returns the recorded entry; overlap or changed content refuses; otherwise append."""
    how = check_entry(R.entries(), entry)
    if how == 'recovered': return next(e for e in R.entries() if full_digest(e) == full_digest(entry)), 'recovered'
    _wrap(R._append, dict(event='register', name=entry['name'], entry=entry, entry_sha256=EX.entry_digest(entry)), entry); return entry, 'registered'


def require_registered(R, entry):
    """The exact full entry must be in the validated register (completed / attempted execution); never registers."""
    for e in R.entries():
        if e['identity'] == entry['identity']:
            if full_digest(e) != full_digest(entry): raise AllocationRefused(f'allocation {entry["name"]} is registered with other content: refused')
            return e
    raise AllocationRefused(f'allocation {entry["name"]} is not in the validated register although this execution already recorded requests or outputs: refused (never re-registered after the fact)')


def open_existing(cfg, initialize):
    """A locked, validated, EXISTING register extending its pinned state and made by this recipe's initialization (same authorization). Never
    initializes. Caller closes it."""
    R = EX.History(cfg['root'], cfg.get('anchors', ()))
    if not R.exists(): raise AllocationRefused(f'allocation register {R.root} is missing although this execution already recorded requests or outputs: refused (missing history is never recreated)')
    R.__enter__()
    try:
        _wrap(R.load)
        if not R.has_prefix(cfg['expected']): raise AllocationRefused(f'allocation register does not extend its pinned state ({cfg["expected"]["events"]} events): refused')
        if not R.events or R.events[0].get('authorization') != (initialize or {}).get('authorization'): raise AllocationRefused('allocation register was initialized under another authorization: refused')
    except BaseException: R.__exit__(); raise
    return R
