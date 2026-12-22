"""PROPOSED exposure-history rule `development-fresh-v1` (a31; Codex a30 review). For a development read of FRESH units, i.e. units no test has
exposed, which `development-on-exposed-v2` cannot register. It applies only to units that a registered DEVELOPMENT ALLOCATION already holds.
`exposure.py` and `exposure_dev_v2.py` are unchanged.

The rule:
  * mode 'development', role 'development_only', no reanalysis claim; it may read new pixels;
  * the entry names ONE registered development allocation of the role allocation register (dev_allocation_v2) by name, identity and full-entry
    digest, and its captures and units are EXACTLY that allocation's captures and units: whole groups, complete closure, every provider;
  * none of its units is a unit of any other registered exposure entry: the read is fresh, and it never re-reads exposed units under a fresh claim;
  * the immutable identity includes the run's recipe and source (code) identity, the closure, the read count and the allocation binding;
  * recovery of a registered test identity requires the EXACT canonical entry (equal digest); any difference refuses and names the fields; a
    different test identity under a used name refuses.
Afterwards the accepted rule refuses any later test meeting these units (development units stay exposed). So development evidence never re-enters
as validation, and the allocation's validation guard (dev_allocation_v2.guard) refuses the same groups independently."""
import re
from . import exposure as EX, dev_allocation_v2 as DA

MODE, ROLE, RULE = 'development', 'development_only', 'development-fresh-v1'
IDENTITY_FIELDS = ('schema', 'name', 'test_identity', 'mode', 'role', 'rule', 'allocation', 'captures', 'units', 'new_pixel_reads', 'reanalysis_of', 'recipe_sha256', 'source_identity', 'closure')
HEX64 = re.compile(r'^[0-9a-f]{64}$')


def validate(entry):
    """Refuse an incomplete, non-canonical or foreign entry (HistoryRefused)."""
    if not isinstance(entry, dict): raise EX.HistoryRefused('a fresh development entry must be a mapping: refused')
    miss = [k for k in IDENTITY_FIELDS if k not in entry]; extra = sorted(set(entry) - set(IDENTITY_FIELDS) - {'statement'})
    if miss: raise EX.HistoryRefused(f'a fresh development entry lacks {miss}: refused')
    if extra: raise EX.HistoryRefused(f'a fresh development entry carries undeclared fields {extra}: refused (every field is part of its identity)')
    if entry['schema'] != EX.SCHEMA: raise EX.HistoryRefused('a fresh development entry carries another history schema: refused')
    if (entry['mode'], entry['role'], entry['rule']) != (MODE, ROLE, RULE): raise EX.HistoryRefused(f'a fresh development entry needs mode {MODE!r}, role {ROLE!r} and rule {RULE!r}: refused')
    if entry['reanalysis_of'] is not None: raise EX.HistoryRefused('a fresh development entry is not a reanalysis: refused')
    for k in ('captures', 'units'):
        v = entry[k]
        if not isinstance(v, list) or not v or not all(isinstance(x, str) and x for x in v) or v != sorted(set(v)): raise EX.HistoryRefused(f'{k} must be a non-empty sorted list of unique names: refused')
    if not isinstance(entry['new_pixel_reads'], int) or isinstance(entry['new_pixel_reads'], bool) or entry['new_pixel_reads'] < 0: raise EX.HistoryRefused('new_pixel_reads must be a non-negative integer: refused')
    for k in ('recipe_sha256', 'source_identity', 'test_identity'):
        if not isinstance(entry[k], str) or not HEX64.match(entry[k]): raise EX.HistoryRefused(f'{k} must be a sha256 hex digest: refused (the run identity is part of the entry)')
    a = entry['allocation']
    if not isinstance(a, dict) or set(a) != {'name', 'identity', 'full_digest', 'register'} or not HEX64.match(str(a.get('identity'))) or not HEX64.match(str(a.get('full_digest'))): raise EX.HistoryRefused('the allocation binding needs name, identity, full_digest and register state: refused')
    if not isinstance(entry['name'], str) or not entry['name'] or not isinstance(entry['closure'], dict) or not entry['closure']: raise EX.HistoryRefused('name and closure are required: refused')
    return entry


def check(H, entry, allocations):
    """The rule core, read-only, against the loaded exposure history H and the validated allocation entries. Returns the allocation entry."""
    validate(entry); a = entry['allocation']; hit = [x for x in allocations if x['identity'] == a['identity']]
    if len(hit) != 1 or DA.full_digest(hit[0]) != a['full_digest'] or hit[0]['name'] != a['name']: raise EX.HistoryRefused('the named development allocation is not registered with exactly this full entry: refused')
    al = hit[0]
    if al['role'] != 'development': raise EX.HistoryRefused(f'the named allocation has role {al["role"]!r}, not development: refused')
    if entry['captures'] != al['captures'] or entry['units'] != al['units']: raise EX.HistoryRefused('the entry captures / units are not exactly the allocation\'s (whole groups, complete closure): refused')
    for e in H.entries():
        if e.get('test_identity') == entry['test_identity']: continue
        ov = set(entry['units']) & set(e['units'])
        if ov: raise EX.HistoryRefused(f'{len(ov)} dependence units were exposed by another test ({e["name"]}): a fresh development read cannot claim them: refused')
    return al


def register(H, entry, allocations):
    """Validate, then recover an identical registration or register a new one under the held lock. Returns (entry, how, allocation name)."""
    validate(entry); d = EX.entry_digest(entry)
    for e in H.entries():
        if e.get('test_identity') == entry['test_identity']:
            if EX.entry_digest(e) != d:
                diff = sorted(k for k in set(e) | set(entry) if e.get(k) != entry.get(k)); raise EX.HistoryRefused(f'fresh development test {entry["test_identity"][:16]} is registered with another identity (differs in {diff}): refused')
            al = check(H, e, allocations); return e, 'recovered', al['name']
        if e['name'] == entry['name']: raise EX.HistoryRefused(f'the name {entry["name"]} is registered for another test: refused')
    al = check(H, entry, allocations); H._append(dict(event='register', name=entry['name'], entry=entry, entry_sha256=d), entry); return entry, 'registered', al['name']


def exact_registration(H, entry):
    """Completed reuse: the exact entry must be registered (read-only)."""
    reg = [e for e in H.entries() if e.get('test_identity') == entry['test_identity'] or e.get('name') == entry['name']]
    if len(reg) != 1 or EX.entry_digest(reg[0]) != EX.entry_digest(entry): raise EX.HistoryRefused('the completed run has no exact registration of its fresh development entry: refused (reuse never registers)')
    return reg[0]
