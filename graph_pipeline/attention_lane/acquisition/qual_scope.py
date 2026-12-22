"""P2 v2 (a14; Codex a13 review A13-P2): the level full-query label of Apple views under an AUTHENTICATED per-face qualification contract. Design
only: nothing here writes into a consumer or promotes a view. The a13 `level_label` module stays unchanged as the superseded design.

Nothing a caller asserts is authority. Every scope is rebuilt here from pinned files:
  * generation pins: frozen generation directory + its source-manifest sha256; each file must equal its manifest entry;
  * the images ledger: path + sha256.

`qualification(pins, ledger)`: per qualified face, the exact tested contract. It is derived from that face's estimator-ok views of the executed
native_te run (results + per-view tilt outcomes) joined with its tested membership and the images ledger:
  * route (apple_sidecar_source), producer generation, crop_version, fov_variant and stored width (each single-valued per face, else refused);
  * the recorded FOV values with evidence (estimator-ok views) on that face;
  * that face's own evidence days.
Days and FOVs are kept per face, never shared. The scope carries an identity digest.

`resolve_extension(pin, qual, ledger)`: a route outside the tested contract is admissible ONLY through a review artifact that
  * lies under the pinned reviews root (no symlink);
  * equals its pinned sha256;
  * has schema `acquisition-domain-extension-review-v1` and decision `accepted`;
  * names the CURRENT qualification identity (otherwise stale);
  * cites validation evidence (generation pins of an executed results / tilt / membership set) that itself qualifies each face in scope under
    unchanged thresholds;
  * gives a per-face scope inside that evidence's own contract (route, generation, crop_version, fov_variant, width; FOV and day subsets).

`label(V, pins, ledger, level_limit_deg, extension=None)`: a view is `level_qualified` only when it is an own-record Apple view with finite
orientation and a finite, POSITIVE recorded FOV, its face is qualified, it matches one admissible per-face contract exactly (FOV within 0.006 deg
of an evidence FOV, an evidence day of that face), and its recorded face tilt is within the level limit on both axes. The qualification is rebuilt
from `pins`; an extension is resolved from its pin, never from a caller dict. Every refusal carries its reason.

`hypothetical_count(V, scope)` returns PLANNING counts for an explicitly hypothetical per-face scope. It returns counts, never labels, and
confers no capability."""
import math
from pathlib import Path
import numpy as np, pandas as pd
from . import common as CO, rotation as RO

FACE_NAME = {0: 'back', 2: 'front', 1: 'left', 3: 'right'}
FACE_CODE = {v: k for k, v in FACE_NAME.items()}
EXT_SCHEMA = 'acquisition-domain-extension-review-v1'
EVIDENCE_SCHEMAS = ('a11-native-te-results-v1',)
CONTRACT_KEYS = ('route', 'generation', 'crop_version', 'fov_variant', 'stored_width')
SCOPE_KEYS = CONTRACT_KEYS + ('fov_set', 'days')
FOV_TOL = 0.006
V_COLUMNS = ('observation_id', 'provider', 'apple_sidecar_source', 'generation', 'fov_variant', 'stored_width', 'resolve', 'crop_version', 'face', 'captured_at', 'heading_rad', 'pitch_rad', 'roll_rad', 'fov_deg_recorded')


class ScopeRefused(RuntimeError): pass


def _none(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) or x is pd.NA else x


def _num(x):
    return isinstance(x, (int, float, np.floating, np.integer)) and not isinstance(x, bool) and math.isfinite(float(x))


def _frozen(pin, rel, what):
    """A file read from a frozen generation whose source manifest equals its pinned digest."""
    if not isinstance(pin, dict) or not {'generation', 'manifest_sha256'} <= set(pin): raise ScopeRefused(f'{what}: no generation pin: refused')
    g = Path(pin['generation']); mp = g / 'source_manifest.json'
    if not mp.is_file() or CO.sha(mp) != pin['manifest_sha256']: raise ScopeRefused(f'{what}: generation manifest {mp} differs from its pin: refused')
    man = CO.load_json(mp)['files']; p = g / rel
    if rel not in man or not p.is_file() or p.is_symlink() or CO.sha(p) != man[rel]: raise ScopeRefused(f'{what}: {rel} is not the frozen file of {g}: refused')
    return p


def _ledger(ledger, ids):
    if not isinstance(ledger, dict) or not {'path', 'sha256'} <= set(ledger): raise ScopeRefused('images ledger: no pin: refused')
    p = Path(ledger['path'])
    if not p.is_file() or CO.sha(p) != ledger['sha256']: raise ScopeRefused('images ledger differs from its pin: refused')
    import pyarrow.dataset as ds
    return ds.dataset(str(p)).to_table(columns=['observation_id', 'generation', 'fov_variant', 'stored_width'], filter=ds.field('observation_id').isin(sorted(ids))).to_pandas()


def contract(pins, ledger):
    """The per-face contract of one executed run. pins: dict(results=gen pin + rel, tilt=gen pin + rel, membership=gen pin + rel)."""
    for k in ('results', 'tilt', 'membership'):
        if not isinstance(pins, dict) or k not in pins or 'rel' not in pins[k]: raise ScopeRefused(f'evidence pin {k} missing: refused')
    r = CO.load_json(_frozen(pins['results'], pins['results']['rel'], 'results'))
    if r.get('schema') not in EVIDENCE_SCHEMAS or r.get('thresholds_unchanged') is not True: raise ScopeRefused('the results record is not an accepted unchanged-threshold validation result: refused')
    T = pd.read_parquet(_frozen(pins['tilt'], pins['tilt']['rel'], 'tilt outcomes')); M = pd.read_parquet(_frozen(pins['membership'], pins['membership']['rel'], 'tested membership'))
    if not set(T.observation_id) <= set(M.observation_id): raise ScopeRefused('per-view outcomes name views outside the tested membership: refused')
    L = _ledger(ledger, set(M.observation_id)); X = T[T.est_ok.astype(bool)].merge(M[['observation_id', 'apple_sidecar_source', 'crop_version', 'fov_deg_recorded', 'resolve', 'captured_at']], on='observation_id', how='left').merge(L, on='observation_id', how='left')
    faces = {}
    for n in sorted(r.get('faces_general_rotation_qualified_d3_anchor_rule') or []):
        pf = (r.get('per_face') or {}).get(n) or {}
        if n not in FACE_CODE or pf.get('general_rotation_qualified_d3_anchor_rule') is not True: raise ScopeRefused(f'face {n} is listed but not qualified in its own record: refused')
        xv = X[X.face.astype(int) == FACE_CODE[n]]
        if not len(xv): raise ScopeRefused(f'qualified face {n} has no estimator-ok tested view: refused')
        if set(xv.resolve) != {'metadata'}: raise ScopeRefused(f'face {n} evidence includes non-own-record views: refused')
        c = {}
        for k, col in (('route', 'apple_sidecar_source'), ('generation', 'generation'), ('crop_version', 'crop_version'), ('fov_variant', 'fov_variant'), ('stored_width', 'stored_width')):
            vals = {_none(v) for v in xv[col]}
            if len(vals) != 1: raise ScopeRefused(f'face {n}: the tested {k} is not single-valued ({sorted(map(str, vals))}): refused')
            v = vals.pop(); c[k] = int(v) if k in ('crop_version', 'stored_width') and v is not None else v
        fov = xv.fov_deg_recorded.astype(float)
        if not np.isfinite(fov).all() or (fov <= 0).any(): raise ScopeRefused(f'face {n}: invalid tested FOV: refused')
        c['fov_set'] = sorted({round(float(x), 2) for x in fov}); c['days'] = sorted(set(xv.day.astype(str)))
        c['evidence'] = dict(estimator_ok_views=int(len(xv)), by_fov={f'{k:.2f}': int(v) for k, v in fov.round(2).value_counts().sort_index().items()}, by_day={str(k): int(v) for k, v in xv.day.astype(str).value_counts().sort_index().items()},
                             record_days=sorted(pf.get('capture_days') or []))
        faces[n] = c
    if not faces: raise ScopeRefused('no qualified face: refused')
    return dict(test_identity=r.get('test_identity'), faces=faces, pins={k: dict(pins[k]) for k in ('results', 'tilt', 'membership')}, ledger_sha256=ledger['sha256'])


def qualification(pins, ledger):
    q = contract(pins, ledger); q['identity'] = CO.digest(q); return q


def resolve_extension(pin, qual, ledger):
    """The authenticated per-face scope of an accepted domain-extension review artifact, or ScopeRefused."""
    if not isinstance(pin, dict) or not {'path', 'sha256', 'reviews_root'} <= set(pin): raise ScopeRefused('extension: a pin (path, sha256, reviews_root) is required; a claim is not authority: refused')
    p = Path(pin['path']); root = Path(pin['reviews_root']).resolve()
    if p.is_symlink() or not p.is_file(): raise ScopeRefused(f'extension review {p} is missing or a link: refused')
    if root not in p.resolve().parents: raise ScopeRefused(f'extension review {p} is not under the reviews root {root}: refused')
    if CO.sha(p) != pin['sha256']: raise ScopeRefused('extension review differs from its pinned digest: refused (forged or changed)')
    a = CO.load_json(p)
    if a.get('schema') != EXT_SCHEMA: raise ScopeRefused('extension review has another schema: refused')
    if a.get('decision') != 'accepted': raise ScopeRefused(f'extension review decision is {a.get("decision")!r}, not accepted: refused')
    if a.get('qualification_identity') != qual['identity']: raise ScopeRefused('extension review names another qualification identity: refused (stale or mismatched)')
    ev = contract(a.get('evidence'), ledger); scope = a.get('scope')
    if not isinstance(scope, dict) or not scope: raise ScopeRefused('extension review gives no scope: refused')
    out = {}
    for n, s in scope.items():
        if n not in qual['faces']: raise ScopeRefused(f'extension scope names face {n}, which is not qualified: refused')
        if n not in ev['faces']: raise ScopeRefused(f'extension evidence does not qualify face {n}: refused')
        if not isinstance(s, dict) or set(s) != set(SCOPE_KEYS): raise ScopeRefused(f'extension scope for {n} must give exactly {SCOPE_KEYS}: refused')
        e = ev['faces'][n]
        if any(s[k] != e[k] for k in CONTRACT_KEYS): raise ScopeRefused(f'extension scope for {n} is outside its evidence contract: refused')
        if not s['fov_set'] or any(not (_num(x) and float(x) > 0) for x in s['fov_set']): raise ScopeRefused(f'extension scope for {n} has an invalid FOV set: refused')
        if not all(any(abs(float(x) - y) < FOV_TOL for y in e['fov_set']) for x in s['fov_set']): raise ScopeRefused(f'extension scope for {n} names an untested FOV: refused')
        if not s['days'] or not set(s['days']) <= set(e['days']): raise ScopeRefused(f'extension scope for {n} names an untested day: refused')
        out[n] = {k: s[k] for k in SCOPE_KEYS}
    return dict(scope=out, review_sha256=pin['sha256'], evidence_identity=CO.digest(ev))


def _matches(r, s):
    return (r.apple_sidecar_source == s['route'] and _none(r.generation) == s['generation'] and int(r.crop_version) == int(s['crop_version']) and _none(r.fov_variant) == s['fov_variant']
            and _num(r.stored_width) and int(r.stored_width) == int(s['stored_width']) and any(abs(float(r.fov_deg_recorded) - float(x)) < FOV_TOL for x in s['fov_set']) and str(r.captured_at)[:10] in set(s['days']))


def _check_columns(V):
    miss = [c for c in V_COLUMNS if c not in V.columns]
    if miss: raise ScopeRefused(f'views lack {miss}: refused')


def _level(face, r, lim):
    p, ro = RO.face_tilt(face, r.pitch_rad, r.roll_rad); return abs(p) <= lim and abs(ro) <= lim, p, ro


def label(V, pins, ledger, level_limit_deg=3.0, extension=None):
    """Returns (observation_id, label, reason) per view; the qualification and any extension are rebuilt from their pins."""
    _check_columns(V); qual = qualification(pins, ledger); ext = resolve_extension(extension, qual, ledger) if extension is not None else None
    out = []
    for r in V.itertuples(index=False):
        why = None; face = FACE_NAME.get(int(r.face)) if _num(r.face) else None
        if r.provider != 'apple': why = 'not an Apple view'
        elif r.resolve != 'metadata': why = 'orientation is not the own record (donor / fallback / missing)'
        elif not all(_num(x) for x in (r.heading_rad, r.pitch_rad, r.roll_rad)): why = 'non-finite orientation'
        elif not (_num(r.fov_deg_recorded) and float(r.fov_deg_recorded) > 0): why = 'invalid recorded FOV (non-finite, zero or negative)'
        elif face not in qual['faces']: why = f'face {face} is not qualified'
        else:
            scopes = [qual['faces'][face]] + ([ext['scope'][face]] if ext and face in ext['scope'] else [])
            if not any(_matches(r, s) for s in scopes): why = 'outside every admissible per-face contract (route / generation / crop version / FOV variant / width / evidence FOV / evidence day of this face)'
            else:
                ok, p, ro = _level(face, r, level_limit_deg)
                if not ok: why = f'recorded face tilt ({p:.2f}, {ro:.2f}) deg beyond the level limit'
        out.append(dict(observation_id=r.observation_id, label='refused' if why else 'level_qualified', reason=why or ''))
    return pd.DataFrame(out, columns=['observation_id', 'label', 'reason']), qual, ext


def hypothetical_count(V, scope, level_limit_deg=3.0):
    """PLANNING ONLY: views that WOULD meet an explicitly hypothetical per-face scope {face: SCOPE_KEYS}. Counts, never labels; no capability."""
    _check_columns(V); n = {f: 0 for f in scope}
    for r in V.itertuples(index=False):
        face = FACE_NAME.get(int(r.face)) if _num(r.face) else None
        if face not in scope or r.provider != 'apple' or r.resolve != 'metadata' or not all(_num(x) for x in (r.heading_rad, r.pitch_rad, r.roll_rad)) or not (_num(r.fov_deg_recorded) and float(r.fov_deg_recorded) > 0): continue
        if _matches(r, scope[face]) and _level(face, r, level_limit_deg)[0]: n[face] += 1
    return n
