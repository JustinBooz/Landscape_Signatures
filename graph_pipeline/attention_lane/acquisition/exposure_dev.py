"""PROPOSED exposure-history rule `development-on-exposed-v1` (a19; for review, not yet used on the live history). `exposure.py` is unchanged.

The accepted history refuses any test whose dependence units meet another test's units, and a reanalysis may not read new pixels. A development
diagnostic (G2-DX, G2-P) must read new pixels of captures whose units are ALREADY exposed, so it has no registration path. This rule adds one:
  * mode 'development', role 'development_only'; it may read new pixels;
  * EVERY unit of the entry is already a unit of some registered entry: a development read never exposes a fresh unit (stricter than the group
    rule, under which any unit of an exposed group would do);
  * every capture of the entry is a capture of some registered entry's closure units (capture:<id> present), i.e. it was reserved or read before;
  * the entry names the entries whose units it reuses (`reuses`), each present in the history;
  * an identical development test recovers with identical units; differing units refuse.
Later tests that meet a development entry's units refuse under the accepted rule (development units stay exposed), so development evidence can never
re-enter as validation. Development outcomes are never qualification evidence; they may only fix predeclared readings and sizes for a later test."""
from . import exposure as EX

MODE, ROLE, RULE = 'development', 'development_only', 'development-on-exposed-v1'


def check(H, entry):
    """Raise HistoryRefused unless `entry` satisfies the rule against the loaded history H. Returns the reused entry names."""
    if entry.get('mode') != MODE or entry.get('role') != ROLE or entry.get('rule') != RULE: raise EX.HistoryRefused(f'a development entry needs mode {MODE!r}, role {ROLE!r} and rule {RULE!r}: refused')
    if entry.get('reanalysis_of'): raise EX.HistoryRefused('a development entry is not a reanalysis: refused')
    E = {e['name']: e for e in H.entries()}; reuses = list(entry.get('reuses') or [])
    if not reuses or any(n not in E for n in reuses): raise EX.HistoryRefused('a development entry must name registered entries whose units it reuses: refused')
    known = set().union(*[set(e['units']) for e in E.values()]) if E else set(); named = set().union(*[set(E[n]['units']) for n in reuses])
    new = set(entry['units']) - known
    if new: raise EX.HistoryRefused(f'{len(new)} dependence units are not yet exposed: a development read would expose fresh units: refused')
    if set(entry['units']) - named: raise EX.HistoryRefused('the entry uses exposed units of entries it does not name: refused (name every reused entry)')
    caps = {f'capture:{c}' for c in entry['captures']}
    if caps - named: raise EX.HistoryRefused('a development capture was never reserved or read by a named entry: refused')
    return reuses


def register(H, entry):
    """Register a development entry under the held lock (identical recovery returns the recorded entry)."""
    for e in H.entries():
        if e['test_identity'] == entry['test_identity']:
            if set(e['units']) != set(entry['units']) or e['captures'] != entry['captures'] or e['mode'] != entry['mode']: raise EX.HistoryRefused(f'development test {entry["test_identity"][:16]} is registered with other captures / units / mode: refused')
            return e, 'recovered', []
    reuses = check(H, entry); H._append(dict(event='register', name=entry['name'], entry=entry, entry_sha256=EX.entry_digest(entry)), entry); return entry, 'registered', reuses
