"""Source-defined frame conventions and the relative-query adapter `relative-query-v1` (m5 handoff step 3).

Conventions, each traced to a pinned source (units / handedness / rotation order / pixel centre):
  * Apple panorama orientation: radians; raw codes x 2 pi / 16383; the pinned streetlevel parser (lookaround/geo.convert_pano_orientation) builds
    R = basis(lat, lon) * Q(raw) with Q = from_euler('xyz', (yaw, pitch, roll)) * quat(0.5, 0.5, -0.5, -0.5), reordered (w, -z, -x, y), and reports
    heading, pitch, roll = e[2], -e[1], -e[0] of R.as_euler('zxy'). `photosphere_rotation` re-implements it exactly and is checked against the
    pinned function and against every stored heading / pitch / roll.
  * Face azimuth: the producer centres each crop on its own face (m4); the recovered camera template places face f at photosphere longitude
    pi + yaw_f (streetlevel to_equirectangular, image centre = backwards). The face offset in the HEADING frame is therefore 180 deg - yaw_f, which
    equals the accepted d2 H1 offsets (back 180, front 0, left 90, right -90): checked, not assumed.
  * Absolute azimuth (clockwise from north): az = s * (heading_deg + offset_f) mod 360 with s the accepted d2 reading (west positive -> s = -1).
    That reading is empirical (resolved on calibration, supported on the INSPECTED holdout for back / front only); it is consumed as accepted.
  * Crop camera: x right, y down, z forward; f = (W / 2) / tan(fov / 2), W = 518. Principal point: the reference crop implementation (m4) puts the
    principal ray through pixel index 259, i.e. continuous 259.5 when pixel i spans [i, i + 1); the accepted d2 geometry assumed continuous 259.0
    (a 0.5 px / ~0.06 deg convention difference, reported, not changed). Reference-camera JSON crops (corpus_pass.frame_geometry): shortest edge
    -> 518, centre crop, principal point at the stored frame centre in continuous coordinates (cx_crop / cy_crop as recorded).
  * Mapillary provider SfM (m3 refresh): computed_rotation is an angle-axis (radians) WORLD-TO-CAMERA rotation, camera x right / y down / z forward
    (provider documentation; m2 semantics review). Perspective crops are centre crops of the undistorted frame (principal point at the frame
    centre), so a crop shares its source camera's axes.

relative-query-v1 kinds (both endpoints must carry the SAME evidence class; target-image-derived inputs are never accepted):
  * relative_yaw: clockwise yaw of camera b relative to camera a from recorded headings (Apple own heading + face template; Mapillary recorded
    compass, centre crop). 'validated' only when both endpoints sit on faces whose sign / offset convention the d2 holdout supported; that is a
    relative-yaw statement: a relative check cannot fix a common absolute offset, so it never validates ABSOLUTE bearing (M5-P4).
  * relative_rotation: full R_ab = R_b R_a^T from provider SfM rotations (Mapillary perspective crops only). A provider SfM endpoint requires
    camera_type 'perspective', a centre-crop source (sequence / expansion) and the DEFAULT EXIF orientation (1): for any other or unknown
    orientation the transform between the provider camera axes and the stored / cropped frame is not derived and the endpoint refuses (m5
    preliminary review M5-P2). Results are labelled diagnostic provider estimates: never a recorded, target-independent admitted query.
  * Apple full rotation (pitch / roll into crop axes) is NOT uniquely defined by the pinned sources (see UNSUPPORTED) and raises."""
import math
import numpy as np
from scipy.spatial.transform import Rotation

VERSION = 'relative-query-v1'
APPLE_FACE = {('face0_face2', 'img1'): 0, ('face0_face2', 'img2'): 2, ('face1_face3', 'img1'): 1, ('face1_face3', 'img2'): 3}
TARGET_DERIVED = {'moge_gravity', 'moge_horizon', 'target_image_derived', 'target_features'}
UNSUPPORTED = dict(
    apple_full_rotation='the pinned parser defines the photosphere rotation R (heading / pitch / roll = zxy decomposition), but no pinned source states how R is applied to the face textures (direction of application, mapping of equirectangular longitude / latitude to R body axes) and streetlevel applies no pitch / roll to side faces; the only crop-axis mapping in use (APPLE_RIG_MAP) is an empirical signed permutation whose later-capture tilt validation failed (d2): not derived',
    mapillary_pano_rotation='provider SfM rotation of a spherical frame and the rendered-face yaw of its crop are not tied by a documented crop convention in the pinned sources: not derived',
    google_absolute_bearing='Google records only the face of the panorama (relative); no absolute heading is stored in the local sources',
    cross_class='endpoints of different evidence classes (e.g. Apple recorded heading vs Mapillary compass / SfM) have no shared documented convention: refused')


class Unsupported(ValueError): pass


def wrap(a): return (np.asarray(a, float) + 180.0) % 360.0 - 180.0


# ------------------------------------------------------------------------------------------------------------------------ Apple orientation
def _basis(lat, lon):
    lat, lon = math.radians(lat), math.radians(lon); cl, sl, co, so = math.cos(lat), math.sin(lat), math.cos(lon), math.sin(lon)
    return np.array([[-so, co, 0.0], [co * cl, so * cl, sl], [co * sl, so * sl, -cl]])


def photosphere_rotation(raw_yaw, raw_pitch, raw_roll, lat, lon):
    """(R as 3x3, heading, pitch, roll), exactly as the pinned geo.convert_pano_orientation."""
    t = math.tau / 16383.0; rot = Rotation.from_euler('xyz', (raw_yaw * t, raw_pitch * t, raw_roll * t)) * Rotation.from_quat((0.5, 0.5, -0.5, -0.5))
    q = rot.as_quat(); q2 = (q[3], -q[2], -q[0], q[1]); mult = Rotation.from_matrix(_basis(lat, lon)) * Rotation.from_quat(q2); e = mult.as_euler('zxy')
    return mult.as_matrix(), float(e[2]), float(-e[1]), float(-e[0])


def heading_offsets(template_yaw_deg):
    """Face offsets in the heading frame from the recovered camera template: 180 - yaw_f, wrapped to (-180, 180]."""
    return {int(f): float(wrap(180.0 - y)) if wrap(180.0 - y) != -180.0 else 180.0 for f, y in template_yaw_deg.items()}


def apple_azimuth(heading_rad, face, sign, offsets):
    return float((sign * (math.degrees(heading_rad) + offsets[int(face)])) % 360.0)


# ------------------------------------------------------------------------------------------------------------------------ provider SfM
def sfm_world_to_camera(rotvec):
    v = np.asarray(rotvec, float)
    if v.shape != (3,) or not np.isfinite(v).all(): raise Unsupported('provider rotation missing or malformed')
    return Rotation.from_rotvec(v).as_matrix()


def yaw_of_relative(R_ab):
    """Clockwise yaw (deg) of camera b relative to camera a for a rotation mapping camera-a coordinates to camera-b coordinates (y down axis)."""
    return float(-math.degrees(math.atan2(R_ab[0, 2], R_ab[2, 2])))


# ------------------------------------------------------------------------------------------------------------------------ adapter
def endpoint(record):
    """A query endpoint from one evidence record (dict). Refuses target-image-derived classes, donor-only metadata and missing values."""
    cls = record.get('evidence_class')
    if cls in TARGET_DERIVED: raise Unsupported(f'{record.get("record_key")}: target-image-derived evidence never enters a recorded query')
    if cls == 'apple_own_heading':
        if record.get('heading_rad') is None or not np.isfinite(record['heading_rad']) or record.get('face') not in (0, 1, 2, 3): raise Unsupported(f'{record.get("record_key")}: no own recorded heading / face')
        return dict(cls=cls, key=record.get('record_key'), heading_rad=float(record['heading_rad']), face=int(record['face']), validated=bool(record.get('yaw_convention_validated')), source=record.get('heading_source'))
    if cls == 'apple_donor_metadata_only': raise Unsupported(f'{record.get("record_key")}: donor metadata is not this capture\'s pose')
    if cls == 'mapillary_recorded_compass':
        if record.get('compass_deg') is None or not np.isfinite(record['compass_deg']): raise Unsupported(f'{record.get("record_key")}: no recorded compass')
        return dict(cls=cls, key=record.get('record_key'), compass_deg=float(record['compass_deg']), validated=False, source=record.get('heading_source'))
    if cls == 'mapillary_provider_sfm':
        if record.get('camera_type') != 'perspective': raise Unsupported(f'{record.get("record_key")}: provider SfM endpoint needs camera_type perspective (got {record.get("camera_type")!r})')
        if record.get('source') not in ('mapillary_sequence', 'mapillary_expansion'): raise Unsupported(f'{record.get("record_key")}: crop of source {record.get("source")!r} is not a documented centre crop')
        eo = record.get('exif_orientation')
        if eo is None or (isinstance(eo, float) and not np.isfinite(eo)) or int(eo) != 1: raise Unsupported(f'{record.get("record_key")}: EXIF orientation {eo!r} is not the default (1); the provider-axis to stored / cropped frame transform is not derived: refused')
        return dict(cls=cls, key=record.get('record_key'), R=sfm_world_to_camera(record.get('computed_rotation')), validated=False, diagnostic=True, source='m3 graph refresh computed_rotation')
    raise Unsupported(f'{record.get("record_key")}: evidence class {cls!r} supports no relative query')


def relative_query(a, b, kind, sign=None, offsets=None):
    """relative-query-v1 between two endpoints. Returns dict(kind, value, validated, classes) or raises Unsupported."""
    if a['cls'] != b['cls']: raise Unsupported(UNSUPPORTED['cross_class'])
    if kind == 'relative_yaw':
        if a['cls'] == 'apple_own_heading':
            if sign is None or offsets is None: raise Unsupported('Apple azimuth needs the accepted reading (sign, offsets)')
            za, zb = apple_azimuth(a['heading_rad'], a['face'], sign, offsets), apple_azimuth(b['heading_rad'], b['face'], sign, offsets)
        elif a['cls'] == 'mapillary_recorded_compass': za, zb = a['compass_deg'], b['compass_deg']
        elif a['cls'] == 'mapillary_provider_sfm': return dict(kind=kind, version=VERSION, value=yaw_of_relative(b['R'] @ a['R'].T), validated=False, diagnostic=True, classes=a['cls'])
        else: raise Unsupported(f'no relative yaw for {a["cls"]}')
        return dict(kind=kind, version=VERSION, value=float(wrap(zb - za)), validated=bool(a['validated'] and b['validated']), classes=a['cls'])
    if kind == 'relative_rotation':
        if a['cls'] == 'apple_own_heading': raise Unsupported(UNSUPPORTED['apple_full_rotation'])
        if a['cls'] != 'mapillary_provider_sfm': raise Unsupported(f'no full rotation for {a["cls"]}')
        R = b['R'] @ a['R'].T; return dict(kind=kind, version=VERSION, value=R.tolist(), angle_deg=float(np.degrees(Rotation.from_matrix(R).magnitude())), validated=False, diagnostic=True, classes=a['cls'])
    raise Unsupported(f'unknown query kind {kind}')
