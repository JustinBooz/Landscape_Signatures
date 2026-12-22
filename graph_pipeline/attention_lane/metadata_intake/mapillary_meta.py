"""Mapillary exact-ID image metadata (provider_metadata_handoff.md, Mapillary input). GET https://graph.mapillary.com/images with exact `image_ids` and a
field allowlist; the token travels ONLY in the Authorization header (never in a URL, log or artifact). No thumbnail / media field is ever requested
and no returned URL is followed; no sequence enumeration or profile query. Responses are reduced to the allowlisted fields before anything is kept:
creator / organization keep their `id` only (never a username or profile detail), any key naming a URL or thumbnail is dropped, unexpected IDs are
quarantined (never admitted), duplicates with inconsistent content are quarantined. Every kept value has its documented shape: a value of another
shape (for example a sequence that is an array / object instead of an identifier string) is dropped from the record and reported per ID in the state,
never stringified into a key; geometry keeps only its GeoJSON type and coordinates. A record holds only requested fields. Returned pose-like fields
stay provider estimates: no field becomes camera_qualified or verified_campaign by being returned."""
import hashlib, json
from pathlib import Path

ENDPOINT = 'https://graph.mapillary.com/images'; ALLOWED = {('https', 'graph.mapillary.com', '/images'): frozenset({'image_ids', 'fields'})}   # exact ids and the field list only: no token parameter
BASE_FIELDS = ['id', 'camera_type', 'camera_parameters', 'make', 'model', 'sequence', 'captured_at', 'height', 'width', 'is_pano']   # the known working local field set (proposal), no thumb_* field
PROBE_FIELDS = ['computed_rotation', 'rotation', 'computed_geometry', 'geometry', 'computed_altitude', 'altitude', 'computed_compass_angle', 'compass_angle', 'exif_orientation', 'creator', 'organization']   # candidate names, tested one at a time
USEFUL = set(PROBE_FIELDS)   # any of these returned with a value is new metadata beyond the cached sequence / lens snapshot
ID_ONLY = {'creator', 'organization'}
SEMANTICS = dict(computed_rotation='SfM angle-axis rotation vector (radians), world (local ENU) to camera (x right, y down, z forward); a provider estimate, not independent calibration or gravity',
                 camera_parameters='[focal, k1, k2] in coordinates normalised by the larger image dimension for perspective / fisheye; empty for spherical; an SfM estimate',
                 sequence='provider capture / upload grouping (upload tools may split one acquisition by time / distance gaps); not a verified trip or campaign',
                 creator='contributor identifier only; not an acquisition event')


def _finite(x):
    import math
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _ident(v): return (isinstance(v, str) and v.strip() != '' and v.strip().lower() not in ('none', 'null', 'nan', '<na>')) or (isinstance(v, int) and not isinstance(v, bool))


def validate(f, v):
    """'' when the value has the documented shape, else the reason (the field is then dropped and reported, never silently kept or stringified)."""
    if f in ('computed_rotation', 'rotation'): return '' if isinstance(v, list) and len(v) == 3 and all(_finite(x) for x in v) else 'not a finite 3-vector'
    if f in ('computed_geometry', 'geometry'): return '' if isinstance(v, dict) and v.get('type') == 'Point' and isinstance(v.get('coordinates'), list) and len(v['coordinates']) == 2 and all(_finite(x) for x in v['coordinates']) else 'not a GeoJSON point'
    if f == 'camera_parameters': return '' if isinstance(v, list) and all(_finite(x) for x in v) else 'not a numeric list'
    if f in ('computed_altitude', 'altitude', 'computed_compass_angle', 'compass_angle'): return '' if _finite(v) else 'not a finite number'
    if f in ('exif_orientation', 'height', 'width', 'captured_at'): return '' if isinstance(v, int) and not isinstance(v, bool) else 'not an integer'
    if f in ('id', 'sequence', 'creator', 'organization'): return '' if _ident(v) else 'not an identifier (string / integer)'
    if f in ('camera_type', 'make', 'model'): return '' if isinstance(v, str) else 'not a string'
    if f == 'is_pano': return '' if isinstance(v, bool) else 'not a boolean'
    return 'field without a registered shape'


def token(repo):
    """The configured MAPILLARY_TOKEN from the repository .env (the existing configuration); the value is returned to the caller only."""
    for ln in (Path(repo) / '.env').read_text().splitlines():
        if ln.startswith('MAPILLARY_TOKEN='): return ln.split('=', 1)[1].strip()
    raise RuntimeError('MAPILLARY_TOKEN is not configured: provider stopped (dependency)')


def headers(tok): return {'Authorization': f'OAuth {tok}'}


def clean(obj, fields):
    """(record, malformed) for one returned image object: only requested fields of their documented shape; creator / organization -> their id only
    (a missing id drops the field, never the profile); geometry -> {type, coordinates}; absent / null fields stay absent."""
    out, bad = {}, {}
    for f in fields:
        if f not in obj or obj[f] is None: continue
        v = obj[f]
        if f in ID_ONLY:
            if not isinstance(v, dict) or v.get('id') is None: continue
            v = v['id']
            if not _ident(v): bad[f] = 'identifier missing or malformed'; continue
            out[f] = str(v); continue
        why = validate(f, v)
        if why: bad[f] = why; continue
        out[f] = dict(type=v['type'], coordinates=list(v['coordinates'])) if f in ('computed_geometry', 'geometry') else v
    return out, bad


def error_kind(body):
    """Type / code of a Graph API error body (the message text is not kept: it can echo request details)."""
    try: e = json.loads(body.decode('utf-8', 'replace')).get('error', {}); return dict(type=str(e.get('type', ''))[:64], code=e.get('code'), subcode=e.get('error_subcode'))
    except Exception: return dict(type='unparseable', code=None, subcode=None)


def parse(res, ids, fields):
    """Batch / probe response -> (records {id: cleaned fields}, state record). Unexpected IDs and inconsistent duplicates are quarantined."""
    st = dict(outcome=res['outcome'], status=res['status'])
    if res['outcome'] != 'ok':
        if res.get('body') and res['status'] and res['status'] >= 400: st['error'] = error_kind(res['body'])
        st['auth_failure'] = bool(res['status'] in (401, 403) or (st.get('error') or {}).get('code') == 190)   # an unknown field is a 400 / code 100, not an authentication failure; code 190 = invalid token
        return {}, st
    try: data = json.loads(res['body'].decode('utf-8'))['data']
    except Exception: st['outcome'] = 'malformed_response'; return {}, st
    if not isinstance(data, list): st['outcome'] = 'malformed_response'; return {}, st
    want = set(map(str, ids)); recs, malformed, unexpected, inconsistent = {}, {}, [], set()
    for obj in data:
        if not isinstance(obj, dict) or not _ident(obj.get('id')): unexpected.append(hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]); continue
        i = str(obj['id'])
        if i not in want: unexpected.append(hashlib.sha256(i.encode()).hexdigest()[:16]); continue   # never admitted; only a digest of the identity is kept
        c, bad = clean(obj, fields)
        if i in recs and (recs[i] != c or malformed.get(i, {}) != bad): inconsistent.add(i)
        recs[i] = c; malformed[i] = bad
    for i in inconsistent: recs.pop(i, None); malformed.pop(i, None)
    st.update(returned=len(recs), missing=sorted(want - set(recs) - inconsistent), unexpected_id_digests=unexpected, inconsistent_duplicates=sorted(inconsistent),
              malformed_fields={i: b for i, b in sorted(malformed.items()) if b}, empty_camera_parameters=sorted(i for i, r in recs.items() if r.get('camera_parameters') == []))
    return recs, st
