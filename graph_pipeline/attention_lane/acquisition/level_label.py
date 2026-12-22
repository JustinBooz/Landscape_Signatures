"""P2 (a13 DESIGN, not promoted): the level full-query label for Apple 2021 views, derived from an executed camera qualification record.

A view is labelled `level_qualified` only when EVERY condition holds; otherwise it is refused with the first failing reason:
  1. provider apple, own recorded orientation (resolve == metadata), finite heading / pitch / roll and recorded FOV;
  2. its face is a qualified face of the record (general-rotation qualified under the d3 anchor rule: own TA + own fresh TE);
  3. its crop route is the record's tested route (native archive sidecar, crop_version 2, fov_capped). Another route (for example the
     archive-metadata-JSON route) is admitted ONLY through an extension record that names that route, is marked accepted and pins its review
     (digest); identical orientation values or an equal crop_version label never admit a route by themselves (Codex a12 review);
  4. its capture day is one of the record's tested capture days;
  5. its recorded face tilt (pinned signed face map, acquisition.rotation.face_tilt) lies within the level limit on both axes.
Nothing here writes into a consumer manifest or changes an admission: promotion is a separate, reviewed consumer-bridge version. The functions are
pure (inputs -> decisions) so they can be certified on synthetic fixtures."""
import math
import numpy as np, pandas as pd
from . import rotation as RO

FACE_NAME = {0: 'back', 2: 'front', 1: 'left', 3: 'right'}
TESTED_ROUTE = 'native_archive_sidecar'


def qualification_from(results):
    """The qualification scope of an executed native_te results record (faces, route, crop version, FOV variant, tested days)."""
    faces = sorted(results['faces_general_rotation_qualified_d3_anchor_rule']); days = None
    for n in faces: days = sorted(results['per_face'][n]['capture_days'])
    return dict(faces=faces, route=TESTED_ROUTE, crop_version=2, fov_variant='fov_capped', days=days or [], test_identity=results['test_identity'], statement=results['statement'])


def _extension_routes(extension):
    if not extension: return set()
    if extension.get('accepted') is not True or not extension.get('review_sha256') or not extension.get('route'): raise ValueError('an extension must be accepted, name its route and pin its review digest: refused')
    return {extension['route']}


def label(V, qual, level_limit_deg=3.0, extension=None):
    """V columns: observation_id, provider, apple_sidecar_source, resolve, crop_version, face, captured_at, heading_rad, pitch_rad, roll_rad,
    fov_deg_recorded. Returns a frame of (observation_id, label, reason) in the order of V."""
    routes = {qual['route']} | _extension_routes(extension); out = []
    for r in V.itertuples(index=False):
        why = None
        fin = all(isinstance(x, (int, float, np.floating, np.integer)) and math.isfinite(float(x)) for x in (r.heading_rad, r.pitch_rad, r.roll_rad, r.fov_deg_recorded))
        face = FACE_NAME.get(int(r.face)) if pd.notna(r.face) else None
        if r.provider != 'apple': why = 'not an Apple view'
        elif r.resolve != 'metadata': why = 'orientation is not the own record (donor / fallback / missing)'
        elif not fin: why = 'non-finite orientation or FOV'
        elif face not in qual['faces']: why = f'face {face} is not qualified'
        elif r.apple_sidecar_source not in routes: why = f'crop route {r.apple_sidecar_source} is outside the qualified route (no accepted extension)'
        elif int(r.crop_version) != int(qual['crop_version']): why = f'crop_version {r.crop_version} differs from the qualified domain'
        elif str(r.captured_at)[:10] not in set(qual['days']): why = 'capture day outside the tested days'
        else:
            p, ro = RO.face_tilt(face, r.pitch_rad, r.roll_rad)
            if abs(p) > level_limit_deg or abs(ro) > level_limit_deg: why = f'recorded face tilt ({p:.2f}, {ro:.2f}) deg beyond the level limit'
        out.append(dict(observation_id=r.observation_id, label='refused' if why else 'level_qualified', reason=why or ''))
    return pd.DataFrame(out, columns=['observation_id', 'label', 'reason'])
