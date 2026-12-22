"""Acquisition-event evidence intake (a34; Codex a33 review). Pure functions; no I/O.

Input: explicitly reviewable provider records. Each record names its capture, provider id, creator, millisecond capture time and the pin of the
source record it came from; device make / model, provider sequence and position are optional. Output: source-supported event SEGMENTS
(maximal time-ordered runs of one creator, and of one device where the device is recorded) with their boundary, completeness and device
uncertainty. Nothing more is claimed:
  * a segment is a PROPOSAL (`proposed_source_supported`). It is never a verified campaign identity. This module never writes
    `campaign_identity_verified` and never promotes any flag;
  * a segment becomes `reviewed_event_segment` only when a review decision names its exact digest; even then campaign verification remains a
    separate consumer decision;
  * effective independent groups are conservative: every segment of one creator falls in one group (several sequences can be one trip, and one
    person / device across days is not independent), merged further across creators that share a dependence component;
  * missing values stay missing: a literal make / model 'none' is missing data, not a device."""
import hashlib, json, math
import pandas as pd

SCHEMA = 'a34-event-evidence-v1'
REQUIRED = ('provider', 'provider_id', 'capture', 'creator', 'captured_at_ms', 'source_pin')
MISSING_DEVICE = {'', 'none', 'null', 'nan', 'unknown'}


class EvidenceRefused(ValueError): pass


def _digest(o): return hashlib.sha256(json.dumps(o, sort_keys=True, default=str).encode()).hexdigest()


def _device(make, model):
    if make is None or model is None or pd.isna(make) or pd.isna(model): return None
    m, d = str(make).strip(), str(model).strip()
    return None if m.lower() in MISSING_DEVICE or d.lower() in MISSING_DEVICE else f'{m.lower()}|{d}'


def _metres(a, b):
    if any(x is None or (isinstance(x, float) and math.isnan(x)) for x in (*a, *b)): return float('nan')
    (lon1, lat1), (lon2, lat2) = a, b; k = math.pi / 180
    x = (lon2 - lon1) * k * math.cos((lat1 + lat2) * k / 2); y = (lat2 - lat1) * k; return 6371008.8 * math.hypot(x, y)


def validate(R):
    """Refuse incomplete or ambiguous records (EvidenceRefused)."""
    miss = [c for c in REQUIRED if c not in R.columns]
    if miss: raise EvidenceRefused(f'event records lack {miss}: refused')
    bad = R[R[list(REQUIRED)].isna().any(axis=1) | (R.creator.astype(str).str.strip().isin(['', 'none', 'null']))]
    if len(bad): raise EvidenceRefused(f'{len(bad)} records lack a required value (creator, capture time or source pin): refused (no proxy is substituted)')
    if R.provider_id.duplicated().any(): raise EvidenceRefused('a provider id appears twice: refused')
    if (R.groupby('capture').provider_id.nunique() > 1).any(): raise EvidenceRefused('a capture maps to several provider records: refused')
    return R


def segment(R, max_gap_s, max_step_m):
    """Segments under one rule (max time gap, max step). Within a creator, ordered by time, a new segment starts at a gap above max_gap_s, a step
    above max_step_m, or a change between two RECORDED devices; an unrecorded device never splits or joins by itself and is reported. Returns
    (segments, per-record assignment)."""
    validate(R); X = R.copy(); X['device'] = [_device(a, b) for a, b in zip(X.get('make', ''), X.get('model', ''))]; X = X.sort_values(['creator', 'captured_at_ms', 'provider_id']).reset_index(drop=True)
    seg, rows, k = [], [], -1
    for cr, g in X.groupby('creator', sort=True):
        prev = None
        for r in g.itertuples(index=False):
            pos = (getattr(r, 'lon', None), getattr(r, 'lat', None))
            if prev is None: k += 1; gap = step = float('nan')
            else:
                gap = (r.captured_at_ms - prev.captured_at_ms) / 1000.0; step = _metres((getattr(prev, 'lon', None), getattr(prev, 'lat', None)), pos)
                dev_change = isinstance(prev.device, str) and isinstance(r.device, str) and prev.device != r.device   # an unrecorded device (None / NaN) never splits
                if gap > max_gap_s or (step == step and step > max_step_m) or dev_change: k += 1; gap = step = float('nan')
            rows.append(dict(provider_id=r.provider_id, capture=r.capture, segment=k, gap_s=gap, step_m=step)); prev = r
    A = pd.DataFrame(rows); X = X.merge(A, on=['provider_id', 'capture'])
    for s, g in X.groupby('segment', sort=True):
        devs = sorted(set(d for d in g.device if isinstance(d, str))); seqs = sorted(set(str(x) for x in g.get('sequence', pd.Series(dtype=str)).dropna()))
        body = dict(creator=str(g.creator.iloc[0]), first_ms=int(g.captured_at_ms.min()), last_ms=int(g.captured_at_ms.max()), captures=sorted(map(str, g.capture)))
        seg.append(dict(segment=int(s), segment_id=_digest(body), creator=body['creator'], captures=len(g), provider_ids=len(g), first_utc=pd.Timestamp(body['first_ms'], unit='ms', tz='UTC').isoformat(), last_utc=pd.Timestamp(body['last_ms'], unit='ms', tz='UTC').isoformat(),
                        duration_s=round((body['last_ms'] - body['first_ms']) / 1000.0, 3), max_gap_s=round(float(g.gap_s.max()), 3) if g.gap_s.notna().any() else 0.0, max_step_m=round(float(g.step_m.max()), 3) if g.step_m.notna().any() else 0.0,
                        devices=devs, device_missing=int(sum(1 for d in g.device if not isinstance(d, str))), sequences=seqs, n_sequences=len(seqs), source_pins=sorted(set(map(str, g.source_pin)))))
    return pd.DataFrame(seg), X


def boundaries(X, max_gap_s, max_step_m):
    """Boundary uncertainty: the gaps that start a new segment within one creator, with their margin over the rule (a boundary a small margin
    above the threshold, or a segment ending within the margin, is ambiguous)."""
    out = []
    for cr, g in X.sort_values(['creator', 'captured_at_ms']).groupby('creator'):
        t = g.captured_at_ms.values; segs = g.segment.values
        for i in range(1, len(g)):
            if segs[i] != segs[i - 1]: out.append(dict(creator=cr, gap_s=round((t[i] - t[i - 1]) / 1000.0, 3), gap_over_rule=round((t[i] - t[i - 1]) / 1000.0 / max_gap_s, 3)))
    return pd.DataFrame(out, columns=['creator', 'gap_s', 'gap_over_rule'])


def effective_groups(S, X, component_of):
    """Conservative independent groups: union of all segments of one creator, merged across creators sharing a dependence component."""
    parent = {}
    def find(a):
        while parent.setdefault(a, a) != a: parent[a] = parent[parent[a]]; a = parent[a]
        return a
    def union(a, b): ra, rb = find(a), find(b); parent[max(ra, rb)] = min(ra, rb)
    by_comp = {}
    for r in X.itertuples(index=False):
        find(f'creator:{r.creator}'); c = component_of.get(r.capture)
        if c is not None: by_comp.setdefault(str(c), set()).add(f'creator:{r.creator}')
    for comp, crs in by_comp.items():
        crs = sorted(crs)
        for c in crs[1:]: union(crs[0], c)
    roots = {c: find(c) for c in parent}; return len(set(roots.values())), roots


def intake(R, rule, review=None):
    """Proposals under one rule, plus reviewed status where (and only where) a review decision names a segment's exact digest. review: dict(pin,
    decisions={segment_id: 'accepted_event' | 'rejected'}). Unknown digests in a review refuse; no flag is ever promoted."""
    S, X = segment(R, float(rule['max_gap_s']), float(rule['max_step_m'])); S['status'] = 'proposed_source_supported'; S['review_pin'] = None
    if review:
        if not review.get('pin') or not isinstance(review.get('decisions'), dict): raise EvidenceRefused('a review needs its pin and explicit per-segment decisions: refused')
        unknown = sorted(set(review['decisions']) - set(S.segment_id))
        if unknown: raise EvidenceRefused(f'the review names {len(unknown)} segment digests this evidence does not produce: refused (changed evidence or rule)')
        for sid, dec in review['decisions'].items():
            if dec not in ('accepted_event', 'rejected'): raise EvidenceRefused(f'unknown review decision {dec!r}: refused')
            S.loc[S.segment_id == sid, 'status'] = 'reviewed_event_segment' if dec == 'accepted_event' else 'review_rejected'; S.loc[S.segment_id == sid, 'review_pin'] = review['pin']
    S['campaign_identity_verified'] = False   # never promoted here
    return S, X
