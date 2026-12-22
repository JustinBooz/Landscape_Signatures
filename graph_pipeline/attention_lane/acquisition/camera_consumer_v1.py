"""Qualified-camera consumer adapter `camera-lane-consumer-adapter-v1` (a35; Codex a34 review A34-P2). The accepted camera-lane qualification
(the a12 native T1 record, the a17 T1b evidence and the reviewer-accepted a18 front domain extension, all authenticated by qual_scope_v3.label)
materialised as the NUMERIC query the accepted encounter_field consumer reads. It never relabels a recorded value: every qualified view's query is
DERIVED again from its own source record and exact crop, and the m6 value it replaces is kept beside it with the difference.

Per view (`derive`), only for a view qual_scope_v3.label calls `level_qualified` (own record, qualified face, inside the face's per-route contract,
recorded face tilt within the level limit):
  * rotation: R_cw = rotation.apple_face_camera(own heading, pitch, roll, face) (relative-rotation-v2, the accepted source composition); the
    consumer heading is the clockwise azimuth from north of the crop's forward axis, in radians (the m6 consumer frame);
  * level contract: the face tilt by the pinned empirical signed map AND by the composition, both within the level limit. The consumer's
    pinhole reference assumes pitch = roll = 0; the contract bounds that error. Unknown tilt is never zero (non-finite orientation refuses);
  * FOV: the ledger's stored horizontal FOV of the exact crop. It must equal the own record's recorded FOV and the m6 consumed FOV, and lie in the
    face contract's tested FOV set;
  * crop: square stored crop of the consumer's crop size (pinhole square-crop projection); the m6 view's pixel digest equals the ledger's; the
    ledger payload (archive, member, offset, size) and JPEG / pixel digests are the crop identity (the teacher bundle's manifest pins this ledger);
  * features: the view's bundle row is an r4 row whose index entry names this observation.
Any failed condition refuses the view with its reason; nothing is defaulted. Views outside the camera lane keep their m6 query unchanged.

`views_v2` writes the derived values into a copy of the m6 views table (heading_source = SOURCE for qualified views only; m6 values kept in
m6_heading_rad / m6_heading_source). `qualified_sources` is the versioned whitelist: the unchanged m6 full-query list plus SOURCE.

`QualifiedViewCache` serves the consumer a capture record restricted to its qualified views, in record order. The accepted items_from_pairs judges
the relative query from EVERY context view of a record, so an unrestricted record with refused siblings is never query-qualified; restricting the
record is the explicit metadata-selected context subset. Refused siblings are therefore never context and never targets, and a target capture's
other views are never context (a different capture is). `collation_parity` proves that the restricted collation equals the consumer's own
`context_views` subset collation on the full record, tensor for tensor."""
import math
import numpy as np, pandas as pd
from . import qual_scope as QS, rotation as RO

VERSION = 'camera-lane-consumer-adapter-v1'
SOURCE = 'a35_camera_lane_level_qualified_v1'
FACE_NAME = QS.FACE_NAME
PER_VIEW = ('Q', 'S', 'X', 'heading', 'face', 'hfov', 'heading_source', 'provider', 'observation_id', 'bundle_row', 'al_sha256', 'provider_view', 'shard', 'shard_sha256')
DECISION_COLUMNS = ('observation_id', 'capture', 'face', 'state', 'reason', 'basis', 'contract_digest', 'azimuth_cw_deg', 'heading_rad', 'hfov_deg', 'face_tilt_map_pitch_deg', 'face_tilt_map_roll_deg',
                    'composition_pitch_deg', 'composition_roll_deg', 'r_cw', 'm6_heading_rad', 'm6_heading_source', 'm6_azimuth_diff_deg', 'apple_sidecar_sha256', 'metadata_json_sha256', 'payload_archive', 'payload_member',
                    'payload_offset', 'payload_size', 'jpeg_sha256', 'pixel_sha256', 'stored_width', 'stored_height', 'bundle_row')


class AdapterRefused(RuntimeError): pass


def _fin(x): return QS._num(x)
def wrap_deg(a): return (float(a) + 180.0) % 360.0 - 180.0


def contract_of(face, basis, qual, ext):
    """The per-face contract(s) the label matched (base and / or extension), as one record."""
    out = {}
    for b in basis.split('+'):
        if b == 'base': out['base'] = {k: qual['faces'][face][k] for k in QS.SCOPE_KEYS}
        elif b == 'extension': out['extension'] = dict(ext['scope'][face])
        else: raise AdapterRefused(f'unknown contract basis {b!r}: refused')
    return out


def derive_view(v, r, led, label, qual, ext, level_limit_deg, crop_px, r4_offset, bundle_obs, digest):
    """One decision row. v: m6 view row, r: own record row (record_evidence), led: ledger row, label: qual_scope_v3 label row."""
    base = dict(observation_id=str(v.observation_id), capture=str(v.source_capture_group), face=int(r.face) if _fin(r.face) else -1, m6_heading_rad=float(v.heading_rad) if _fin(v.heading_rad) else np.nan, m6_heading_source=str(v.heading_source), bundle_row=int(v.bundle_row))
    def refuse(why): return dict(base, state='refused', reason=why)
    if label.label != 'level_qualified': return refuse(f'camera lane: {label.reason or label.label}')
    if led is None: return refuse('no images-ledger row for the crop: refused (no crop identity)')
    face = FACE_NAME[int(r.face)]; vals = (r.heading_rad, r.pitch_rad, r.roll_rad)
    if not all(_fin(x) for x in vals): return refuse('own recorded orientation incomplete (unknown tilt is never zero)')
    try: Rcw = RO.apple_face_camera(float(r.heading_rad), float(r.pitch_rad), float(r.roll_rad), face)
    except ValueError as ex: return refuse(str(ex))
    az = RO.forward_azimuth(Rcw); pm, rm = RO.face_tilt(face, float(r.pitch_rad), float(r.roll_rad)); pc, rc = RO.tilt_of(Rcw)
    if max(abs(pm), abs(rm), abs(pc), abs(rc)) > level_limit_deg + 1e-9: return refuse(f'face tilt map ({pm:.3f}, {rm:.3f}) / composition ({pc:.3f}, {rc:.3f}) deg beyond the level limit {level_limit_deg}')
    con = contract_of(face, label.basis, qual, ext); fov = float(led.stored_hfov_deg) if _fin(led.stored_hfov_deg) else np.nan
    if not _fin(fov) or not _fin(r.fov_deg_recorded) or abs(fov - float(r.fov_deg_recorded)) > 1e-9: return refuse(f'stored crop FOV {fov} differs from the own record FOV {r.fov_deg_recorded}')
    if not _fin(v.hfov_deg) or abs(fov - float(v.hfov_deg)) > 1e-9: return refuse(f'stored crop FOV {fov} differs from the m6 consumed FOV {v.hfov_deg}')
    if not any(any(abs(fov - float(x)) < QS.FOV_TOL for x in c['fov_set']) for c in con.values()): return refuse(f'FOV {fov} is outside every matched contract FOV set')
    if not (_fin(led.stored_width) and _fin(led.stored_height) and int(led.stored_width) == int(led.stored_height) == int(crop_px)): return refuse(f'crop {led.stored_width} x {led.stored_height} is not the square {crop_px} px crop of the pinhole projection')
    if not isinstance(led.pixel_sha256, str) or len(led.pixel_sha256) != 64 or str(v.pixel_sha256) != led.pixel_sha256: return refuse('the m6 view pixel digest differs from the ledger crop digest')
    if not isinstance(led.jpeg_sha256, str) or len(led.jpeg_sha256) != 64 or not isinstance(led.payload_archive, str) or not _fin(led.payload_offset) or not _fin(led.payload_size): return refuse('ledger crop payload identity incomplete')
    br = int(v.bundle_row)
    if br < 0 or br >= int(r4_offset) or br >= len(bundle_obs) or str(bundle_obs[br]) != str(v.observation_id): return refuse(f'bundle row {br} is not the r4 teacher row of this observation')
    m6az = math.degrees(float(v.heading_rad)) if _fin(v.heading_rad) else np.nan
    return dict(base, state='qualified', reason='', basis=str(label.basis), contract_digest=digest(con), azimuth_cw_deg=float(az), heading_rad=math.radians(az), hfov_deg=fov, face_tilt_map_pitch_deg=float(pm), face_tilt_map_roll_deg=float(rm),
                composition_pitch_deg=float(pc), composition_roll_deg=float(rc), r_cw=[float(x) for x in Rcw.reshape(-1)], m6_azimuth_diff_deg=wrap_deg(m6az - az) if _fin(m6az) else np.nan, apple_sidecar_sha256=str(r.apple_sidecar_sha256), metadata_json_sha256=str(r.metadata_json_sha256),
                payload_archive=str(led.payload_archive), payload_member=str(led.payload_member), payload_offset=int(led.payload_offset), payload_size=int(led.payload_size), jpeg_sha256=str(led.jpeg_sha256), pixel_sha256=str(led.pixel_sha256),
                stored_width=int(led.stored_width), stored_height=int(led.stored_height))


def derive(V6, R, L, labels, qual, ext, level_limit_deg, crop_px, r4_offset, bundle_obs, digest):
    """Decision table, one row per camera-lane-labelled view (Apple views with an own record in R and a label)."""
    v = V6.set_index('observation_id', drop=False); rr = R.set_index('observation_id', drop=False); ll = L.set_index('observation_id', drop=False); lb = labels.set_index('observation_id', drop=False)
    for name, T in (('own records', rr), ('ledger rows', ll), ('labels', lb)):
        if T.index.duplicated().any(): raise AdapterRefused(f'duplicate {name}: refused')
    rows = []
    for o in labels.observation_id:
        if o not in v.index or o not in rr.index: raise AdapterRefused(f'{o}: labelled view without its m6 view or own record: refused')
        rows.append(derive_view(v.loc[o], rr.loc[o], ll.loc[o] if o in ll.index else None, lb.loc[o], qual, ext, level_limit_deg, crop_px, r4_offset, bundle_obs, digest))
    D = pd.DataFrame(rows)
    for c in DECISION_COLUMNS:
        if c not in D: D[c] = None
    return D[list(DECISION_COLUMNS)]


def views_v2(V6, D):
    """The m6 views table with the derived numeric query of every qualified view (heading_source = SOURCE); every other view unchanged."""
    q = D[D.state == 'qualified'].set_index('observation_id')
    if not set(q.index) <= set(V6.observation_id): raise AdapterRefused('a qualified decision names a view outside the m6 views: refused')
    W = V6.copy(); W['m6_heading_rad'] = V6.heading_rad.values; W['m6_heading_source'] = V6.heading_source.values; hit = W.observation_id.isin(q.index)
    W.loc[hit, 'heading_rad'] = W.loc[hit, 'observation_id'].map(q.heading_rad).astype(float).values; W.loc[hit, 'heading_source'] = SOURCE
    if not np.allclose(W.loc[hit, 'hfov_deg'].astype(float).values, W.loc[hit, 'observation_id'].map(q.hfov_deg).astype(float).values, atol=1e-9): raise AdapterRefused('derived FOV differs from the consumed FOV: refused')
    return W


def qualified_sources(full_query): return sorted(set(str(x) for x in full_query) | {SOURCE})


class QualifiedViewCache:
    """A consumer cache restricted to the qualified views of each capture (record order kept). read(c) refuses a capture without a kept view."""
    def __init__(self, cache, keep):
        self.c = cache; self.keep = {str(c): set(map(str, v)) for c, v in keep.items()}; self.index_of = {}
    def full_indices(self, capture):
        rec = self.c.read(capture); idx = [i for i, o in enumerate(rec['observation_id']) if str(o) in self.keep.get(str(capture), set())]
        if not idx: raise AdapterRefused(f'capture {capture}: no qualified view: refused')
        return idx
    def read(self, capture):
        rec = self.c.read(capture); idx = self.full_indices(capture); out = {k: (np.asarray(v)[idx] if k in PER_VIEW else v) for k, v in rec.items()}
        if any(str(s) != SOURCE for s in out['heading_source']): raise AdapterRefused(f'capture {capture}: a kept view does not carry the adapter source: refused')
        return out
    def has(self, capture): return str(capture) in self.keep


def subset_items(items, qcache):
    """The same items expressed on the FULL record: target_view = full index of the target observation, context_views = full indices of the
    qualified context views (the consumer's own subset mechanism)."""
    out = []
    for it in items:
        full = qcache.c.read(it['target']); tv = [i for i, o in enumerate(full['observation_id']) if str(o) == it['target_observation']]
        if len(tv) != 1: raise AdapterRefused(f'{it["item_key"]}: target observation not unique in the full record: refused')
        out.append(dict(it, target_view=tv[0], context_views=qcache.full_indices(it['context'])))
    return out


def collation_parity(items, qcache, collate, seed=0):
    """Restricted-record collation vs the full-record context_views collation (all retained cells, so no sampling stream depends on view indices)."""
    import torch
    a = collate(items, qcache, None, seed); b = collate(subset_items(items, qcache), qcache.c, None, seed); bad = []
    for grp in ('ctx', 'qry'):
        for k in a[grp]:
            if a[grp][k].shape != b[grp][k].shape or not torch.equal(a[grp][k], b[grp][k]): bad.append(f'{grp}.{k}')
    for k in ('obs', 'scored'):
        if a[k].shape != b[k].shape or not torch.equal(a[k], b[k]): bad.append(k)
    return dict(items=len(items), equal=not bad, differing=bad, ctx_tokens=int(a['ctx']['mask'].sum()), shapes={k: list(a['ctx'][k].shape) for k in a['ctx']}), a


def query_parity(items, batch, D, qcache, atol_rad=1e-6):
    """Every collated query and context token carries the adapter-derived numbers of its own view; context token counts equal the retained cells
    of the qualified context views; no token comes from a refused view."""
    d = D[D.state == 'qualified'].set_index('observation_id'); bad = []
    for i, it in enumerate(items):
        th = float(d.at[it['target_observation'], 'heading_rad']); tf = float(d.at[it['target_observation'], 'hfov_deg'])
        if abs(float(batch['qry']['heading'][i, 0]) - th) > atol_rad or abs(float(batch['qry']['hfov'][i, 0]) - tf) > 1e-4: bad.append((it['item_key'], 'query'))
        crec = qcache.read(it['context']); n = int(crec['S'].sum()); m = int(batch['ctx']['mask'][i].sum())
        if n != m: bad.append((it['item_key'], f'context tokens {m} != retained qualified cells {n}'))
        hs = batch['ctx']['heading'][i][batch['ctx']['mask'][i]].numpy(); want = np.concatenate([np.full(int(s.sum()), float(d.at[str(o), 'heading_rad']), np.float32) for o, s in zip(crec['observation_id'], crec['S'])])
        if hs.shape != want.shape or not np.allclose(hs, want, atol=atol_rad): bad.append((it['item_key'], 'context headings'))
    return dict(items=len(items), equal=not bad, failures=bad[:20])
