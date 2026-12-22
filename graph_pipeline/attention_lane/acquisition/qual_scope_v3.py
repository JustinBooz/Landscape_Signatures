"""P2 v3 (a18; Codex a17 review): the authenticated per-face qualification scope with a17 T1b evidence support, a CANDIDATE domain-extension
review artifact, and a consumer role gate. Design only: nothing here writes into a consumer, and nothing approves anything. The accepted a14 module
(`qual_scope`) is unchanged; its helpers are reused.

Added over qual_scope:
  * Evidence schemas. The executed native T1 result (a11-native-te-results-v1) and the executed archive-route T1b result (a15-t1b-front-results-v1)
    are both accepted as evidence. A face's contract is still derived only from that face's own estimator-ok, own-record views of the pinned
    run: route, producer generation, crop_version, fov_variant, width, evidence FOVs, evidence days, plus that face's own TA basis.
  * `candidate_extension`. Builds the proposed extension artifact (decision 'proposed', never 'accepted') from the pinned native qualification and
    pinned T1b evidence. Its scope is exactly the evidence contract: route / generation / crop version / FOV variant / width / FOVs / days.
    `write_candidate` refuses any path under the reviews root (Codex-owned).
  * `label(..., roles=...)`. An optional consumer gate refuses a view whose capture is m6-quarantined (protected), has a non train / val role,
    or is exposed (a camera-validation capture of the exposure history). Every refusal keeps its reason.
The native base qualification is the a14 one (identity unchanged). Unchanged: an extension resolves only from a pin (path, sha256, reviews root) to an ACCEPTED artifact under the reviews root, naming the current
qualification identity. A caller claim is never authority."""
import math
from pathlib import Path
import numpy as np, pandas as pd
from . import common as CO, qual_scope as QS, rotation as RO

FACE_NAME, FACE_CODE = QS.FACE_NAME, QS.FACE_CODE
EXT_SCHEMA, CONTRACT_KEYS, SCOPE_KEYS, FOV_TOL = QS.EXT_SCHEMA, QS.CONTRACT_KEYS, QS.SCOPE_KEYS, QS.FOV_TOL
EVIDENCE_SCHEMAS = ('a11-native-te-results-v1', 'a15-t1b-front-results-v1')
ScopeRefused = QS.ScopeRefused
V_COLUMNS = QS.V_COLUMNS


def _ta_basis(r, n):
    pf = (r.get('per_face') or {}).get(n) or {}
    if r['schema'] == 'a11-native-te-results-v1': return dict(source='a1 r3 reanalysis (d3 anchor rule)', supported=bool(pf.get('ta_supported_a1_r3')))
    ta = pf.get('ta_fresh_t1b') or {}
    return dict(source='own fresh T1b TA under the a1-fixed reading', supported=bool(ta.get('supported')), observations=ta.get('observations'), median_abs_deg=ta.get('median_abs_deg'), share_within_10deg=ta.get('share_within_10deg'))


def contract(pins, ledger):
    """The per-face contract of one executed run (native T1 or archive T1b). pins: results / tilt / membership, each a generation pin + rel."""
    for k in ('results', 'tilt', 'membership'):
        if not isinstance(pins, dict) or k not in pins or 'rel' not in pins[k]: raise ScopeRefused(f'evidence pin {k} missing: refused')
    r = CO.load_json(QS._frozen(pins['results'], pins['results']['rel'], 'results'))
    if r.get('schema') not in EVIDENCE_SCHEMAS or r.get('thresholds_unchanged') is not True: raise ScopeRefused('the results record is not an accepted unchanged-threshold validation result: refused')
    T = pd.read_parquet(QS._frozen(pins['tilt'], pins['tilt']['rel'], 'tilt outcomes')); M = pd.read_parquet(QS._frozen(pins['membership'], pins['membership']['rel'], 'tested membership'))
    for what, D, need in (('per-view outcomes', T, ('observation_id', 'face', 'day', 'est_ok')), ('tested membership', M, ('observation_id', 'apple_sidecar_source', 'crop_version', 'fov_deg_recorded', 'resolve', 'captured_at'))):
        if set(need) - set(D.columns): raise ScopeRefused(f'the pinned {what} lack {sorted(set(need) - set(D.columns))}: refused (wrong or substituted record)')
    if not set(T.observation_id) <= set(M.observation_id): raise ScopeRefused('per-view outcomes name views outside the tested membership: refused')
    L = QS._ledger(ledger, set(M.observation_id)); X = T[T.est_ok.astype(bool)].merge(M[['observation_id', 'apple_sidecar_source', 'crop_version', 'fov_deg_recorded', 'resolve', 'captured_at']], on='observation_id', how='left').merge(L, on='observation_id', how='left')
    faces = {}
    for n in sorted(r.get('faces_general_rotation_qualified_d3_anchor_rule') or []):
        pf = (r.get('per_face') or {}).get(n) or {}
        if n not in FACE_CODE or pf.get('general_rotation_qualified_d3_anchor_rule') is not True: raise ScopeRefused(f'face {n} is listed but not qualified in its own record: refused')
        ta = _ta_basis(r, n)
        if not ta['supported']: raise ScopeRefused(f'face {n}: its own TA basis is not supported: refused')
        xv = X[X.face.astype(int) == FACE_CODE[n]]
        if not len(xv): raise ScopeRefused(f'qualified face {n} has no estimator-ok tested view: refused')
        if set(xv.resolve) != {'metadata'}: raise ScopeRefused(f'face {n} evidence includes non-own-record views: refused')
        c = {}
        for k, col in (('route', 'apple_sidecar_source'), ('generation', 'generation'), ('crop_version', 'crop_version'), ('fov_variant', 'fov_variant'), ('stored_width', 'stored_width')):
            vals = {QS._none(v) for v in xv[col]}
            if len(vals) != 1: raise ScopeRefused(f'face {n}: the tested {k} is not single-valued ({sorted(map(str, vals))}): refused')
            v = vals.pop(); c[k] = int(v) if k in ('crop_version', 'stored_width') and v is not None else v
        fov = xv.fov_deg_recorded.astype(float)
        if not np.isfinite(fov).all() or (fov <= 0).any(): raise ScopeRefused(f'face {n}: invalid tested FOV: refused')
        c['fov_set'] = sorted({round(float(x), 2) for x in fov}); c['days'] = sorted(set(xv.day.astype(str)))
        c['evidence'] = dict(estimator_ok_views=int(len(xv)), by_fov={f'{k:.2f}': int(v) for k, v in fov.round(2).value_counts().sort_index().items()}, by_day={str(k): int(v) for k, v in xv.day.astype(str).value_counts().sort_index().items()},
                             record_days=sorted(pf.get('capture_days') or []), ta_basis=ta)
        faces[n] = c
    if not faces: raise ScopeRefused('no qualified face: refused')
    return dict(schema=r['schema'], test_identity=r.get('test_identity'), faces=faces, pins={k: dict(pins[k]) for k in ('results', 'tilt', 'membership')}, ledger_sha256=ledger['sha256'])


def qualification(pins, ledger):
    """The native base qualification, delegated UNCHANGED to the accepted a14 module (same contract, same identity), so the native contracts are
    preserved and the base never silently widens. The v3 contract is cross-checked against it."""
    q = QS.qualification(pins, ledger); c = contract(pins, ledger)
    if c['schema'] != 'a11-native-te-results-v1': raise ScopeRefused('the base qualification must be the executed native T1 result: refused')
    if set(c['faces']) != set(q['faces']) or any({k: c['faces'][n][k] for k in SCOPE_KEYS} != {k: q['faces'][n][k] for k in SCOPE_KEYS} for n in q['faces']): raise ScopeRefused('the v3 contract disagrees with the accepted a14 contract: refused')
    return q


def candidate_extension(qual, evidence_pins, ledger, faces=('front',)):
    """The PROPOSED extension artifact for review: scope = exactly the evidence's own per-face contract. Decision 'proposed'; never 'accepted'."""
    ev = contract(evidence_pins, ledger); scope = {}
    for n in faces:
        if n not in ev['faces']: raise ScopeRefused(f'the evidence does not qualify face {n}: no candidate for it')
        if n not in qual['faces']: raise ScopeRefused(f'face {n} is not in the base qualification: no candidate for it')
        scope[n] = {k: ev['faces'][n][k] for k in SCOPE_KEYS}
    return dict(schema=EXT_SCHEMA, decision='proposed', qualification_identity=qual['identity'], evidence=ev['pins'], scope=scope, evidence_identity=CO.digest(ev),
                evidence_summary={n: ev['faces'][n]['evidence'] for n in scope}, written_by='implementation session (candidate only; NOT a review, NOT an approval)',
                statement='a candidate for Codex review: unusable as authority (decision proposed; outside the reviews root); an accepted artifact can only be made by the reviewer under its own reviews root')


def write_candidate(path, artifact, reviews_root):
    p = Path(path).resolve(); root = Path(reviews_root).resolve()
    if root == p or root in p.parents: raise ScopeRefused(f'{p} lies under the Codex-owned reviews root: refused (the implementation never writes reviews)')
    if artifact.get('decision') != 'proposed': raise ScopeRefused('a candidate must carry decision proposed: refused')
    CO.save_json(p, artifact); return CO.sha(p)


def resolve_extension(pin, qual, ledger):
    """As qual_scope.resolve_extension, with the extended evidence schemas (an accepted artifact citing the executed T1b result)."""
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
        if not s['fov_set'] or any(not (QS._num(x) and float(x) > 0) for x in s['fov_set']): raise ScopeRefused(f'extension scope for {n} has an invalid FOV set: refused')
        if not all(any(abs(float(x) - y) < FOV_TOL for y in e['fov_set']) for x in s['fov_set']): raise ScopeRefused(f'extension scope for {n} names an untested FOV: refused')
        if not s['days'] or not set(s['days']) <= set(e['days']): raise ScopeRefused(f'extension scope for {n} names an untested day: refused')
        out[n] = {k: s[k] for k in SCOPE_KEYS}
    return dict(scope=out, review_sha256=pin['sha256'], evidence_identity=CO.digest(ev))


def label(V, pins, ledger, level_limit_deg=3.0, extension=None, roles=None, hypothetical_scope=None):
    """Returns (labels, qual, ext). V needs V_COLUMNS (+ 'capture' when roles are given). roles: dict(quarantined=set, exposed=set, split={capture:
    split}). hypothetical_scope: a per-face scope used ONLY to label 'hypothetical_pending_review' (never 'level_qualified')."""
    QS._check_columns(V); qual = qualification(pins, ledger); ext = resolve_extension(extension, qual, ledger) if extension is not None else None
    if roles is not None and 'capture' not in V.columns: raise ScopeRefused('a role gate needs the capture column: refused')
    out = []
    for r in V.itertuples(index=False):
        why = None; face = FACE_NAME.get(int(r.face)) if QS._num(r.face) else None
        if r.provider != 'apple': why = 'not an Apple view'
        elif r.resolve != 'metadata': why = 'orientation is not the own record (donor / fallback / missing)'
        elif not all(QS._num(x) for x in (r.heading_rad, r.pitch_rad, r.roll_rad)): why = 'invalid own rotation (non-finite orientation)'
        elif not (QS._num(r.fov_deg_recorded) and float(r.fov_deg_recorded) > 0): why = 'invalid recorded FOV (non-finite, zero or negative)'
        elif not QS._num(r.crop_version): why = 'no recorded crop version'
        elif roles is not None and r.capture in roles.get('quarantined', ()): why = 'protected role (m6 quarantine)'
        elif roles is not None and roles.get('split', {}).get(r.capture) not in ('train', 'val'): why = 'role is not train / val'
        elif roles is not None and r.capture in roles.get('exposed', ()): why = 'exposed role (a camera-validation capture)'
        elif face not in qual['faces']: why = f'face {face} is not qualified'
        lab = 'refused' if why else None
        if not why:
            scopes = [('base', qual['faces'][face])] + ([('extension', ext['scope'][face])] if ext and face in ext['scope'] else [])
            hit = [n for n, s in scopes if QS._matches(r, s)]
            hyp = bool(not hit and hypothetical_scope and face in hypothetical_scope and QS._matches(r, hypothetical_scope[face]))
            if not hit and not hyp: why = 'outside every admissible per-face contract (route / generation / crop version / FOV variant / width / evidence FOV / evidence day of this face)'
            else:
                ok, p, ro = QS._level(face, r, level_limit_deg)
                if not ok: why = f'recorded face tilt ({p:.2f}, {ro:.2f}) deg beyond the level limit'
                else: lab = 'level_qualified' if hit else 'hypothetical_pending_review'
            if why: lab = 'refused'
        out.append(dict(observation_id=r.observation_id, label=lab, reason=why or '', basis=('' if lab != 'level_qualified' else '+'.join(hit))))
    return pd.DataFrame(out, columns=['observation_id', 'label', 'reason', 'basis']), qual, ext
