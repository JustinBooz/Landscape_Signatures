"""Acquisition-event evidence intake `a35-event-evidence-v2` (a35; Codex a34 review A34-P4). Pure functions plus one authenticated file read.
event_evidence (v1) is unchanged; its segmentation is reused. What changes is the IDENTITY a review binds and the AUTHORITY of a review:

Identity. Every record is normalised to its complete canonical evidence: every column of the record (source pin, provider and capture ids, all
timestamps, positions, device and sequence fields, and anything else the caller supplies), NaN / None as null, numbers as exact JSON values.
  * record_digest = sha256 of one canonical record;
  * evidence_digest of a segment = sha256 of its records' digests in segment order;
  * rule_digest = sha256 of the canonical rule (max_gap_s, max_step_m) plus the rule schema;
  * segment_id = sha256 of (schema, implementation version, implementation code digest, rule_digest, creator, evidence_digest).
So a changed source pin, device, position, interior time, extra field, rule or implementation produces a different segment id.

Authority. A review is a reviewer-owned decision artifact, never a caller claim: a pin (path, sha256, reviews_root) to a regular file (not a link)
under the reviews root whose bytes equal the pinned digest, schema REVIEW_SCHEMA, and per-segment decisions that name segment_id, evidence_digest,
rule_digest and implementation exactly. A review naming a segment this evidence does not produce, or any digest that differs, refuses. A string
`pin` is not authority. Statuses: proposed_source_supported (default), reviewed_event_segment (accepted decision), review_rejected.
`campaign_identity_verified` is never set; campaign verification stays a separate consumer decision."""
import hashlib, json, math
from pathlib import Path
import numpy as np, pandas as pd
from . import event_evidence as EV

SCHEMA = 'a35-event-evidence-v2'
VERSION = 'event-evidence-v2'
RULE_SCHEMA = 'a35-event-segment-rule-v1'
REVIEW_SCHEMA = 'a35-event-segment-review-v1'
EvidenceRefused = EV.EvidenceRefused


def _norm(v):
    if v is None: return None
    if isinstance(v, (bool, np.bool_)): return bool(v)
    if isinstance(v, (int, np.integer)): return int(v)
    if isinstance(v, (float, np.floating)): return None if math.isnan(float(v)) else float(v)
    if v is pd.NA or v is pd.NaT: return None
    if isinstance(v, pd.Timestamp): return v.isoformat()
    if isinstance(v, (list, tuple, np.ndarray)): return [_norm(x) for x in v]
    return str(v)


def canonical(obj): return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
def sha(obj): return hashlib.sha256(canonical(obj)).hexdigest()


def record_evidence(R):
    """{provider_id: canonical record} over EVERY column of R (complete normalised source evidence)."""
    cols = sorted(R.columns); out = {}
    for row in R[cols].itertuples(index=False, name=None):
        rec = {c: _norm(v) for c, v in zip(cols, row)}; out[str(rec['provider_id'])] = rec
    return out


def rule_digest(rule): return sha(dict(schema=RULE_SCHEMA, max_gap_s=float(rule['max_gap_s']), max_step_m=float(rule['max_step_m'])))


def segment(R, rule, code_sha256):
    """v1 segmentation, with v2 identities. Returns (segments, per-record assignment)."""
    if not isinstance(code_sha256, str) or len(code_sha256) != 64: raise EvidenceRefused('the implementation code digest is part of the segment identity: refused')
    S, X = EV.segment(R, float(rule['max_gap_s']), float(rule['max_step_m'])); ev = record_evidence(R); rd = rule_digest(rule); impl = dict(schema=SCHEMA, version=VERSION, code_sha256=code_sha256)
    X = X.assign(record_digest=[sha(ev[str(p)]) for p in X.provider_id])
    ids, evd = {}, {}
    for s, g in X.sort_values(['segment', 'captured_at_ms', 'provider_id']).groupby('segment', sort=True):
        e = hashlib.sha256('\n'.join(g.record_digest).encode()).hexdigest(); evd[int(s)] = e
        ids[int(s)] = sha(dict(implementation=impl, rule_digest=rd, creator=str(g.creator.iloc[0]), evidence_digest=e))
    S = S.rename(columns={'segment_id': 'v1_segment_id'}); S['segment_id'] = S.segment.map(ids); S['evidence_digest'] = S.segment.map(evd); S['rule_digest'] = rd; S['implementation'] = f'{VERSION}:{code_sha256}'
    return S, X


def load_review(pin):
    """The reviewer-owned decision artifact named by `pin` (path, sha256, reviews_root): regular file under the root, exact bytes, review schema."""
    if not isinstance(pin, dict) or not {'path', 'sha256', 'reviews_root'} <= set(pin): raise EvidenceRefused('a review is a pinned reviewer-owned artifact (path, sha256, reviews_root); a claim or a pin string is not authority: refused')
    p = Path(pin['path']); root = Path(pin['reviews_root']).resolve()
    if p.is_symlink() or not p.is_file(): raise EvidenceRefused(f'review artifact {p} is missing or a link: refused')
    if root not in p.resolve().parents: raise EvidenceRefused(f'review artifact {p} is not under the reviews root {root}: refused')
    if hashlib.sha256(p.read_bytes()).hexdigest() != pin['sha256']: raise EvidenceRefused('review artifact differs from its pinned digest: refused (forged or changed)')
    a = json.loads(p.read_text())
    if a.get('schema') != REVIEW_SCHEMA or not isinstance(a.get('decisions'), list): raise EvidenceRefused('review artifact has another schema or no decision list: refused')
    return a


def intake(R, rule, code_sha256, review=None):
    """Proposals under one rule; reviewed status only through an authenticated reviewer artifact whose decisions match the evidence exactly."""
    S, X = segment(R, rule, code_sha256); S['status'] = 'proposed_source_supported'; S['review_sha256'] = None
    if review is not None:
        a = load_review(review); by = S.set_index('segment_id')
        for d in a['decisions']:
            if not isinstance(d, dict) or set(d) != {'segment_id', 'evidence_digest', 'rule_digest', 'implementation', 'decision'}: raise EvidenceRefused('a review decision must name exactly segment_id, evidence_digest, rule_digest, implementation and decision: refused')
            if d['segment_id'] not in by.index: raise EvidenceRefused('the review names a segment this evidence does not produce: refused (changed evidence, rule or implementation)')
            s = by.loc[d['segment_id']]
            if (d['evidence_digest'], d['rule_digest'], d['implementation']) != (s.evidence_digest, s.rule_digest, s.implementation): raise EvidenceRefused('the review decision names other evidence, rule or implementation digests: refused')
            if d['decision'] not in ('accepted_event', 'rejected'): raise EvidenceRefused(f'unknown review decision {d["decision"]!r}: refused')
            S.loc[S.segment_id == d['segment_id'], 'status'] = 'reviewed_event_segment' if d['decision'] == 'accepted_event' else 'review_rejected'; S.loc[S.segment_id == d['segment_id'], 'review_sha256'] = review['sha256']
    S['campaign_identity_verified'] = False   # never promoted here
    return S, X
