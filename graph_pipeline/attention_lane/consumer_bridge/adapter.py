"""Consumption adapter `consumption-adapter-v1` (m6 handoff steps 1-2): the accepted d3 cohort manifest, corrected by the m6 source-integration
records, in the exact table format the accepted encounter_field consumers read (views / captures / pairs / ordered_pairs / protocols).

Views: every d3 view keeps its identity, bundle row, FOV and provider fields. Only the query fields change, and the d3 values are kept beside them
(d3_heading_rad, d3_heading_source). The new heading_source names the consumed evidence class and its validation state. All consumed headings are in
ONE frame: clockwise azimuth from north in radians. The accepted d3 table mixed frames: r4 views carried the heading-frame value plus H2
(face x 90), later views the clockwise azimuth. Rules, per view:
  * Apple, own recorded orientation (resolve == metadata, own pano_orientation, face known): azimuth = s * (heading_deg + H1[face]) under the
    accepted d2 reading (west positive, H1 offsets recovered from the camera template), labelled by capture and validation state:
      - a d3 view already carrying an accepted FULL-QUERY label keeps that label and value (the accepted whitelist is never widened or created here);
      - later capture in the accepted qualified_yaw state (face convention supported on the INSPECTED d2 holdout): APPLE_YAW_SUPPORTED (yaw only,
        never level; a face / cohort rule, not a per-view verification);
      - later capture, face not supported (left / right): APPLE_YAW_FAILED;
      - r4 / 2021 anchor view in the accepted qualified_yaw state of the INSPECTED d3 anchor cohort: APPLE_R4_ANCHOR_YAW_SUPPORTED (yaw only;
        cohort / face support: 186 of the 228 views have a direct retained match observation, 42 inherit the accepted rule; the per-view
        direct-evidence flag is kept in the decision table);
      - r4 / 2021 view on a face the d3 anchor test does not support (left / right): APPLE_R4_FACE_FAILED;
      - other r4 / 2021 views (back / front, not among the inspected anchors): APPLE_R4_FACE_SUPPORTED_NOT_INSPECTED. The d3 anchor test (572 pairs
        endpoint azimuth observations from 286 same-face matches on 2021 anchors) supports the same west-positive H1 reading for back / front and
        rejects the H2 offsets the accepted r4 consumer applied.
  * Apple donor crops (resolve == metadata_nearest): the donor pose is cleared (NaN, CLEARED_DONOR) and is never kept as this capture's pose. A
    recovered own source-capture heading stays provenance only (own_source_capture_heading_rad), because it does not establish valid donor crop geometry.
  * Apple without an own orientation (fallback / not joined): CLEARED_NO_OWN.
  * Google: panorama-local face only, with no authenticated relation to another capture: CLEARED_GOOGLE (FOV kept).
  * Mapillary sequence / expansion centre crops with a recorded census compass: MAPILLARY_COMPASS (recorded device compass; unvalidated).
    Mapillary panorama faces: CLEARED_MLY_PANO (face-render transform not derived). No compass: NO_HEADING.
  * Flickr / Commons: NO_HEADING.
Target-image-derived MoGe geometry and provider SfM rotations never enter a view's query fields.

Captures: d3 captures plus the m6 (= m5 primary) closure flags. Protocols: every d3 list (fit / eval / principal_fit / principal_eval), FILTERED by
removing pairs that touch a quarantined capture. Lists are never regenerated and settings, roles, held-out groups and held-out target captures are
never reallocated. The leakage checks run again on the filtered lists."""
import math
import numpy as np, pandas as pd

VERSION = 'consumption-adapter-v1'
APPLE_YAW_SUPPORTED = 'm6_apple_own_heading_later_yaw_only_face_rule_supported'
APPLE_YAW_FAILED = 'm6_apple_own_heading_later_yaw_convention_failed'
APPLE_LATER_UNVALIDATED = 'm6_apple_own_heading_later_unvalidated'
APPLE_R4_ANCHOR_YAW_SUPPORTED = 'm6_apple_own_heading_r4_anchor_cohort_yaw_only_supported'
APPLE_R4_FACE_FAILED = 'm6_apple_own_heading_r4_face_convention_failed'
APPLE_R4_FACE_SUPPORTED_NOT_INSPECTED = 'm6_apple_own_heading_r4_face_convention_supported_not_inspected'
MAPILLARY_COMPASS = 'm6_mapillary_recorded_compass_unvalidated'
CLEARED_DONOR = 'm6_cleared_donor_metadata_not_own_pose'
CLEARED_NO_OWN = 'm6_cleared_no_own_recorded_orientation'
CLEARED_GOOGLE = 'm6_cleared_google_panorama_local_face_only'
CLEARED_MLY_PANO = 'm6_cleared_mapillary_panorama_face_transform_not_derived'
NO_HEADING = 'm6_no_recorded_heading'
YAW_ONLY = (APPLE_YAW_SUPPORTED, APPLE_R4_ANCHOR_YAW_SUPPORTED)
CLEARED = (CLEARED_DONOR, CLEARED_NO_OWN, CLEARED_GOOGLE, CLEARED_MLY_PANO, NO_HEADING)


def _fin(x): return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool) and bool(np.isfinite(x))


def azimuth_rad(heading_rad, face, sign, offsets): return math.radians((sign * (math.degrees(heading_rad) + offsets[int(face)])) % 360.0)


FACE_NAME = {0: 'back', 1: 'left', 2: 'front', 3: 'right'}


def view_decision(v, r, compass, full_query, sign, offsets, holdout=None, anchor=None):
    """(heading_rad, heading_source, evidence_class, validation_state, reason, source_sha256) of one d3 view v (row) given its m6 record r (row or None)
    and the census compass of its provider id (or None)."""
    pv = v.provider; g = (lambda k: getattr(r, k, None)) if r is not None else (lambda k: None); later = str(g('capture') if g('capture') is not None else v.source_capture_group).startswith('later:')
    src = g('apple_sidecar_sha256') if pv == 'apple' else None
    if pv == 'apple':
        res, h, face = g('resolve'), g('heading_rad'), g('face')
        if res == 'metadata' and _fin(h) and _fin(face) and int(face) in offsets:
            if str(v.heading_source) in set(full_query): return (v.heading_rad, v.heading_source, 'accepted_full_query', 'accepted_full_query', 'accepted full-query label kept unchanged', src)
            az = azimuth_rad(float(h), int(face), sign, offsets)
            if later and g('d2_query_state') == 'qualified_yaw': return (az, APPLE_YAW_SUPPORTED, 'apple_recorded_heading', 'yaw_only_face_rule_inspected_holdout', 'own recorded heading; accepted qualified_yaw state (face convention supported on the INSPECTED d2 holdout); yaw only, tilt map failed (no level geometry)', src)
            if later and (holdout or {}).get(FACE_NAME[int(face)]) is False: return (az, APPLE_YAW_FAILED, 'apple_recorded_heading', 'relative_yaw_convention_failed', 'own recorded heading; face convention NOT supported on the d2 holdout', src)
            if later: return (az, APPLE_LATER_UNVALIDATED, 'apple_recorded_heading', 'unvalidated', f'own recorded heading; later capture outside the qualified states ({g("d2_query_state")})', src)
            if str(getattr(v, 'query_state', '')) == 'qualified_yaw': return (az, APPLE_R4_ANCHOR_YAW_SUPPORTED, 'apple_recorded_heading', 'yaw_only_inspected_anchor_cohort_rule', 'own recorded heading of a 2021 anchor view; accepted qualified_yaw state of the INSPECTED d3 anchor cohort (cohort / face rule, not per-view verification unless a direct observation exists); yaw only (no level geometry)', src)
            if (anchor or {}).get(FACE_NAME[int(face)]) is False: return (az, APPLE_R4_FACE_FAILED, 'apple_recorded_heading', 'relative_yaw_convention_failed', 'own recorded heading of a 2021 capture; face convention NOT supported on the d3 anchor test', src)
            return (az, APPLE_R4_FACE_SUPPORTED_NOT_INSPECTED, 'apple_recorded_heading', 'face_convention_supported_view_not_inspected', 'own recorded heading of a 2021 capture; the d3 anchor test supports the reading for this face, this view was not inspected (accepted r4 consumer applied H2, rejected there)', src)
        if res == 'metadata_nearest': return (np.nan, CLEARED_DONOR, 'apple_donor_metadata', 'cleared', 'donor capture pose cleared: not this capture pose (own source-capture heading kept as provenance only)', src)
        return (np.nan, CLEARED_NO_OWN, 'none', 'cleared', f'no own recorded orientation (resolve {res})', src)
    if pv == 'google': return (np.nan, CLEARED_GOOGLE, 'google_relative_face_only', 'cleared', 'panorama-local face only; no authenticated relation to another capture', None)
    if pv == 'mapillary':
        if v.source in ('mapillary_pano', 'mapillary_pano_ch'): return (np.nan, CLEARED_MLY_PANO, 'mapillary_panorama_face', 'cleared', 'panorama face render transform relative to the recorded compass is not derived', None)
        if _fin(compass): return (math.radians(float(compass) % 360.0), MAPILLARY_COMPASS, 'mapillary_recorded_compass', 'unvalidated', 'census compass_angle of the centre-cropped frame (device compass; not validated)', None)
        return (np.nan, NO_HEADING, 'none', 'none', 'no recorded compass', None)
    return (np.nan, NO_HEADING, 'none', 'none', 'no recorded heading', None)


def adapt_views(V, R, census_compass, full_query, sign, offsets, holdout=None, anchor=None):
    """The corrected views table (accepted schema; heading_rad / heading_source replaced; d3 values and the decision kept) and the per-view decision table."""
    Ri = R.set_index('observation_id'); rows = []
    for v in V.itertuples(index=False):
        r = Ri.loc[v.observation_id] if v.observation_id in Ri.index else None
        if r is not None and isinstance(r, pd.DataFrame): raise RuntimeError(f'{v.observation_id}: several m6 records: refused')
        h, s, cls, state, why, src = view_decision(v, r, census_compass.get(str(v.provider_id)) if v.provider == 'mapillary' else None, full_query, sign, offsets, holdout, anchor)
        own = getattr(r, 'source_capture_heading_rad', None) if r is not None and getattr(r, 'resolve', None) == 'metadata_nearest' else None
        rows.append(dict(observation_id=v.observation_id, m6_heading_rad=float(h) if _fin(h) else np.nan, m6_heading_source=s, evidence_class=cls, validation_state=state, reason=why, source_sha256=src, record_found=r is not None,
                         direct_azimuth_evidence=(getattr(r, 'direct_azimuth_evidence', None) if r is not None else None),
                         own_source_capture_heading_rad=float(own) if _fin(own) else np.nan))
    D = pd.DataFrame(rows)
    if len(D) != len(V) or not (D.observation_id.values == V.observation_id.values).all(): raise RuntimeError('adapter decisions do not cover the views one to one: refused')
    W = V.copy(); W['d3_heading_rad'] = V.heading_rad.values; W['d3_heading_source'] = V.heading_source.values; W['heading_rad'] = D.m6_heading_rad.values; W['heading_source'] = D.m6_heading_source.values
    W['m6_evidence_class'] = D.evidence_class.values; W['m6_validation_state'] = D.validation_state.values; return W, D


def filter_protocols(prot, O, quarantined):
    """Every d3 list minus the pairs touching a quarantined capture. Nothing is added, regenerated or reallocated. Returns (protocols, removed counts)."""
    q = set(quarantined); bad = set(O.pair_id[O.context.isin(q) | O.target.isin(q)]); out, rem = {}, {}
    for p, e in prot.items():
        if p == 'principal_qualification': out[p] = list(e); continue
        e2 = dict(e)
        for k in ('fit', 'eval', 'principal_fit', 'principal_eval'):
            e2[k] = [x for x in e[k] if x not in bad]; rem[f'{p}.{k}'] = dict(before=len(e[k]), after=len(e2[k]), removed=len(e[k]) - len(e2[k]))
        out[p] = e2
    return out, rem
