"""PROPOSED exposure-history rule `principal-correspondence-v1` (a35; Codex a34 review, the local correspondence tranche). For a pixel read that
QUALIFIES principal-data pairs (correspondence), not a camera test. `exposure.py` and every earlier rule module are unchanged.

Why a principal read is registered at all: the bound feature producer also writes tilt estimates of every crop it decodes, so the read captures are
no longer fresh for a later camera test. Registering their whole dependence units makes the accepted rule refuse any later camera test that meets
them (exposure.overlap_check), which keeps camera-validation freshness honest.

The rule:
  * mode 'principal_qualification', role 'principal_qualification_only', no reanalysis claim; it reads new pixels;
  * captures = exactly the read captures; units = their complete closure units (exposure.Closure on the m6 components and link radius);
  * it may meet units that earlier camera tests exposed (it claims no freshness), but NONE of its units may be a protected unit: a unit of the frozen
    camera-validation holdout, of a camera reservation, or of any registered role allocation. The protected unit set and its digest are part of the
    entry, so a changed protection set changes the identity;
  * recovery of a registered test identity requires the EXACT canonical entry; a different identity under a used name refuses.
  * method_development declares the frozen alignment-parameter digest and the pairs whose outputs the run will read (eval-role pairs counted):
    after the run they are method-development exposed, and a later parameter change marks them tuned-on.
Afterwards these units are exposed: no later camera test may present them as fresh."""
import re
from . import exposure as EX

MODE, ROLE, RULE = 'principal_qualification', 'principal_qualification_only', 'principal-correspondence-v1'
IDENTITY_FIELDS = ('schema', 'name', 'test_identity', 'mode', 'role', 'rule', 'captures', 'units', 'new_pixel_reads', 'reanalysis_of', 'recipe_sha256', 'source_identity', 'closure', 'protected_units', 'method_development')
HEX64 = re.compile(r'^[0-9a-f]{64}$')


def validate(entry):
    if not isinstance(entry, dict): raise EX.HistoryRefused('a principal-qualification entry must be a mapping: refused')
    miss = [k for k in IDENTITY_FIELDS if k not in entry]; extra = sorted(set(entry) - set(IDENTITY_FIELDS) - {'statement'})
    if miss: raise EX.HistoryRefused(f'a principal-qualification entry lacks {miss}: refused')
    if extra: raise EX.HistoryRefused(f'a principal-qualification entry carries undeclared fields {extra}: refused (every field is part of its identity)')
    if entry['schema'] != EX.SCHEMA or (entry['mode'], entry['role'], entry['rule']) != (MODE, ROLE, RULE): raise EX.HistoryRefused(f'a principal-qualification entry needs schema {EX.SCHEMA}, mode {MODE!r}, role {ROLE!r}, rule {RULE!r}: refused')
    if entry['reanalysis_of'] is not None: raise EX.HistoryRefused('a principal-qualification entry is not a reanalysis: refused')
    for k in ('captures', 'units'):
        v = entry[k]
        if not isinstance(v, list) or not v or not all(isinstance(x, str) and x for x in v) or v != sorted(set(v)): raise EX.HistoryRefused(f'{k} must be a non-empty sorted list of unique names: refused')
    if not isinstance(entry['new_pixel_reads'], int) or isinstance(entry['new_pixel_reads'], bool) or entry['new_pixel_reads'] <= 0: raise EX.HistoryRefused('new_pixel_reads must be a positive integer: refused')
    for k in ('recipe_sha256', 'source_identity', 'test_identity'):
        if not isinstance(entry[k], str) or not HEX64.match(entry[k]): raise EX.HistoryRefused(f'{k} must be a sha256 hex digest: refused')
    pu = entry['protected_units']
    if not isinstance(pu, dict) or set(pu) != {'digest', 'count', 'sources'} or not HEX64.match(str(pu.get('digest'))): raise EX.HistoryRefused('protected_units needs digest, count and sources: refused')
    if not isinstance(entry['closure'], dict) or not entry['closure'] or not isinstance(entry['name'], str) or not entry['name']: raise EX.HistoryRefused('name and closure are required: refused')
    md = entry['method_development']
    if not isinstance(md, dict) or not HEX64.match(str(md.get('params_digest'))) or not HEX64.match(str(md.get('pairs_digest'))) or not isinstance(md.get('eval_role_pairs'), int): raise EX.HistoryRefused('method_development must name the frozen parameter digest, the pair digest and the eval-role pair count: refused')
    return entry


def check(entry, protected):
    """protected: the frozen protected unit set; its digest and size must equal the entry's; no entry unit may be protected."""
    validate(entry); pu = entry['protected_units']
    if EX.entry_digest(sorted(protected)) != pu['digest'] or len(protected) != pu['count']: raise EX.HistoryRefused('the protected unit set differs from the one the entry was made against: refused (re-plan)')
    hit = sorted(set(entry['units']) & set(protected))
    if hit: raise EX.HistoryRefused(f'{len(hit)} units of the principal read are protected (camera-validation holdout / reservation / role allocation): refused')
    return entry


def register(H, entry, protected):
    validate(entry); d = EX.entry_digest(entry)
    for e in H.entries():
        if e.get('test_identity') == entry['test_identity']:
            if EX.entry_digest(e) != d:
                diff = sorted(k for k in set(e) | set(entry) if e.get(k) != entry.get(k)); raise EX.HistoryRefused(f'principal-qualification test {entry["test_identity"][:16]} is registered with another identity (differs in {diff}): refused')
            check(e, protected); return e, 'recovered'
        if e['name'] == entry['name']: raise EX.HistoryRefused(f'the name {entry["name"]} is registered for another test: refused')
    check(entry, protected); H._append(dict(event='register', name=entry['name'], entry=entry, entry_sha256=d), entry); return entry, 'registered'


def exact_registration(H, entry):
    reg = [e for e in H.entries() if e.get('test_identity') == entry['test_identity'] or e.get('name') == entry['name']]
    if len(reg) != 1 or EX.entry_digest(reg[0]) != EX.entry_digest(entry): raise EX.HistoryRefused('the completed run has no exact registration of its principal-qualification entry: refused (reuse never registers)')
    return reg[0]
