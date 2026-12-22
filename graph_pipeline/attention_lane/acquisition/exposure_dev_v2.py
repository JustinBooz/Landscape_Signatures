"""PROPOSED exposure-history rule `development-on-exposed-v2` (a20; Codex a19 review A19-P1). Supersedes the a19 proposal `exposure_dev`
(`development-on-exposed-v1`, frozen unchanged in generations/a19), whose same-identity recovery compared only units, captures and mode, and so
returned 'recovered' for an entry with a changed role, rule, parent or reanalysis claim. `exposure.py` is unchanged.

The rule (unchanged in substance):
  * mode 'development', role 'development_only', no reanalysis claim; it may read new pixels;
  * EVERY unit of the entry is already a unit of a registered entry that the entry NAMES (`reuses`), and every capture is a capture unit of such an
    entry: a development read never exposes a fresh unit;
  * later tests meeting development units refuse under the accepted rule, so development evidence never re-enters as validation.
What v2 repairs:
  * `validate` checks the COMPLETE entry before anything else, registration and recovery alike: every field of the immutable identity is present,
    typed, canonical (sorted, unique) and carries the exact rule constants;
  * the immutable identity includes the recipe and source (code) identity of the run that reads the pixels (`recipe_sha256`, `source_identity`),
    the parents (`reuses`), the closure and the read count;
  * recovery of an already registered test identity requires the EXACT canonical entry (equal digest). Any difference refuses and names the
    differing fields. No field is exempt: an entry has no non-semantic field;
  * a different test identity under an already used name refuses.
`check_units` is the rule core alone (read-only), usable before a run's recipe exists."""
import re
from . import exposure as EX

MODE, ROLE, RULE = 'development', 'development_only', 'development-on-exposed-v2'
IDENTITY_FIELDS = ('schema', 'name', 'test_identity', 'mode', 'role', 'rule', 'reuses', 'captures', 'units', 'new_pixel_reads', 'reanalysis_of', 'recipe_sha256', 'source_identity', 'closure')
HEX64 = re.compile(r'^[0-9a-f]{64}$')


def validate(entry):
    """Refuse an incomplete, non-canonical or foreign entry (HistoryRefused)."""
    if not isinstance(entry, dict): raise EX.HistoryRefused('a development entry must be a mapping: refused')
    miss = [k for k in IDENTITY_FIELDS if k not in entry]; extra = sorted(set(entry) - set(IDENTITY_FIELDS) - {'statement'})
    if miss: raise EX.HistoryRefused(f'a development entry lacks {miss}: refused')
    if extra: raise EX.HistoryRefused(f'a development entry carries undeclared fields {extra}: refused (every field is part of its identity)')
    if entry['schema'] != EX.SCHEMA: raise EX.HistoryRefused('a development entry carries another history schema: refused')
    if (entry['mode'], entry['role'], entry['rule']) != (MODE, ROLE, RULE): raise EX.HistoryRefused(f'a development entry needs mode {MODE!r}, role {ROLE!r} and rule {RULE!r}: refused')
    if entry['reanalysis_of'] is not None: raise EX.HistoryRefused('a development entry is not a reanalysis: refused')
    for k in ('reuses', 'captures', 'units'):
        v = entry[k]
        if not isinstance(v, list) or not v or not all(isinstance(x, str) and x for x in v) or v != sorted(set(v)): raise EX.HistoryRefused(f'{k} must be a non-empty sorted list of unique names: refused')
    if not isinstance(entry['new_pixel_reads'], int) or isinstance(entry['new_pixel_reads'], bool) or entry['new_pixel_reads'] < 0: raise EX.HistoryRefused('new_pixel_reads must be a non-negative integer: refused')
    for k in ('recipe_sha256', 'source_identity', 'test_identity'):
        if not isinstance(entry[k], str) or not HEX64.match(entry[k]): raise EX.HistoryRefused(f'{k} must be a sha256 hex digest: refused (the run identity is part of the entry)')
    if not isinstance(entry['name'], str) or not entry['name'] or not isinstance(entry['closure'], dict) or not entry['closure']: raise EX.HistoryRefused('name and closure are required: refused')
    return entry


def check_units(H, captures, units, reuses):
    """The rule core, read-only: named parents exist; every unit and every capture unit lies inside them. Returns the parents."""
    E = {e['name']: e for e in H.entries()}
    if not reuses or any(n not in E for n in reuses): raise EX.HistoryRefused('a development entry must name registered entries whose units it reuses: refused')
    known = set().union(*[set(e['units']) for e in E.values()]); named = set().union(*[set(E[n]['units']) for n in reuses])
    new = set(units) - known
    if new: raise EX.HistoryRefused(f'{len(new)} dependence units are not yet exposed: a development read would expose fresh units: refused')
    if set(units) - named: raise EX.HistoryRefused('the entry uses exposed units of entries it does not name: refused (name every reused entry)')
    if {f'capture:{c}' for c in captures} - named: raise EX.HistoryRefused('a development capture was never reserved or read by a named entry: refused')
    return list(reuses)


def check(H, entry): validate(entry); return check_units(H, entry['captures'], entry['units'], entry['reuses'])


def register(H, entry):
    """Validate, then recover an identical registration or register a new one under the held lock. Returns (entry, how, parents)."""
    validate(entry); d = EX.entry_digest(entry)
    for e in H.entries():
        if e['test_identity'] == entry['test_identity']:
            if EX.entry_digest(e) != d:
                diff = sorted(k for k in set(e) | set(entry) if e.get(k) != entry.get(k)); raise EX.HistoryRefused(f'development test {entry["test_identity"][:16]} is registered with another identity (differs in {diff}): refused')
            check_units(H, e['captures'], e['units'], e['reuses']); return e, 'recovered', list(e['reuses'])
        if e['name'] == entry['name']: raise EX.HistoryRefused(f'the name {entry["name"]} is registered for another test: refused')
    parents = check_units(H, entry['captures'], entry['units'], entry['reuses'])
    H._append(dict(event='register', name=entry['name'], entry=entry, entry_sha256=d), entry); return entry, 'registered', parents
