"""General relative-rotation adapter `relative-rotation-v2` (a1; original design: permitted when own source-defined crop-camera rotations are
independently validated). Pure functions; no data access. v1 (superseded, A1-C4) built tilt by a minimal rotation from the up vector, so a tilted
crop's forward azimuth drifted from the recorded heading; it is retained in no consumer.

SOURCE COMPOSITION (Apple Look Around, pinned streetlevel geo.convert_pano_orientation):
  * the photosphere rotation R_rig maps rig body axes into the local frame L = (east, up, south) and decomposes with scipy's extrinsic 'zxy' Euler sequence:
    R_rig = Ry(heading) @ Rx(-pitch) @ Rz(-roll) (heading, pitch, roll as stored). Heading turns about the local vertical (counter-clockwise from above: west
    positive), applied LAST, so the rig's reference forward axis keeps the heading's azimuth for any pitch / roll;
  * a face is a yaw about the RIG body vertical: at R_rig = I the faces look front = north (-z_L), back = south (+z_L), left = west (-x_L), right =
    east (+x_L), i.e. the accepted west-positive H1 reading (clockwise azimuth = -(heading_deg + offset), offsets back 180 / front 0 / left 90 / right -90);
  * the crop camera is the face camera: x right, y down (= -rig up), z forward (the face direction); intrinsics f = (W / 2) / tan(fov / 2).
CHECK (independent evidence): this composition predicts every face's tilt (vertical-vanishing convention p = atan2(-u_z, -u_y), r = atan2(u_x, -u_y) of
the world-up direction u in camera axes) equal to the EMPIRICAL signed map corpus_pass.APPLE_RIG_MAP (fit on the 479-face pilot, validated on the a1
native tilt holdout) to second order: `composition_check` reports the maximum difference over a tilt grid. A failed check refuses the adapter.

World frame for reporting: W = (east, down, north) = diag(1, -1, -1) L (a proper rotation). The relative rotation of crop b with respect to crop a in the
accepted matcher's convention x_b = R x_a + t is R_ab = R_cw(b)^T R_cw(a); a common world yaw cancels. Only own recorded orientation
(resolve == metadata) of a validated face / rig / crop domain may feed it. Unknown tilt is never zero; target-derived rotations are never inputs."""
import math
import numpy as np
from scipy.spatial.transform import Rotation

VERSION = 'relative-rotation-v2'
RIG_MAP = {'front': np.array(((1, 0), (0, -1))), 'back': np.array(((-1, 0), (0, 1))), 'left': np.array(((0, -1), (-1, 0))), 'right': np.array(((0, 1), (1, 0)))}   # corpus_pass.APPLE_RIG_MAP (pinned, identity-checked)
FACE_FORWARD_L = {'front': np.array([0.0, 0.0, -1.0]), 'back': np.array([0.0, 0.0, 1.0]), 'left': np.array([-1.0, 0.0, 0.0]), 'right': np.array([1.0, 0.0, 0.0])}
UP_L = np.array([0.0, 1.0, 0.0]); L_TO_W = np.diag([1.0, -1.0, -1.0])


def rig_rotation(heading_rad, pitch_rad, roll_rad):
    """R_rig (rig body -> local east-up-south) exactly as the pinned parser's decomposition: extrinsic 'zxy' angles (-roll, -pitch, heading)."""
    return Rotation.from_euler('zxy', [-float(roll_rad), -float(pitch_rad), float(heading_rad)]).as_matrix()


def face_camera_in_rig(face_name):
    """Crop camera -> rig body (columns: camera x right, y down, z forward in rig axes)."""
    z = FACE_FORWARD_L[face_name]; y = -UP_L; x = np.cross(y, z); return np.stack([x, y, z], 1)


def apple_face_camera(heading_rad, pitch_rad, roll_rad, face_name):
    """R_cw (crop camera -> world east-down-north) of an Apple face crop from its own recorded rig orientation. Unknown tilt refuses."""
    vals = (heading_rad, pitch_rad, roll_rad)
    if any(v is None or not np.isfinite(v) for v in vals): raise ValueError('own recorded orientation incomplete: unknown tilt is never treated as zero')
    return L_TO_W @ rig_rotation(heading_rad, pitch_rad, roll_rad) @ face_camera_in_rig(face_name)


def up_in_camera(R_cw): return R_cw.T @ np.array([0.0, -1.0, 0.0])   # world up (W: y down) in camera axes


def tilt_of(R_cw):
    """(pitch_down_deg, roll_deg) in the vertical-vanishing estimator's convention."""
    u = up_in_camera(R_cw); return math.degrees(math.atan2(-u[2], -u[1])), math.degrees(math.atan2(u[0], -u[1]))


def forward_azimuth(R_cw):
    f = R_cw[:, 2]; return math.degrees(math.atan2(f[0], f[2])) % 360.0   # clockwise from north of the forward axis' horizontal projection


def relative(R_cw_a, R_cw_b): return R_cw_b.T @ R_cw_a


def angle_deg(R):
    c = (np.trace(R) - 1.0) / 2.0; return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def yaw_of(R): return -math.degrees(math.atan2(R[0, 2], R[2, 2]))   # the accepted matcher's clockwise yaw of camera b relative to camera a
def pitch_of(R): return math.degrees(math.atan2(-R[1, 2], R[1, 1]))   # the accepted matcher's extraction formulas
def roll_of(R): return math.degrees(math.atan2(R[1, 0], R[0, 0]))


def face_tilt(face_name, rig_pitch_rad, rig_roll_rad):
    """(pitch_down_deg, roll_deg) of a face from the recorded rig pitch / roll through the pinned EMPIRICAL signed map."""
    pr = np.degrees([float(rig_pitch_rad), float(rig_roll_rad)]); p, r = RIG_MAP[face_name] @ pr; return float(p), float(r)


def composition_check(max_tilt_deg=6.0, step_deg=1.0):
    """Maximum |source-composition face tilt - empirical signed-map face tilt| (deg) per face over a heading x pitch x roll grid within +-max_tilt."""
    g = np.arange(-max_tilt_deg, max_tilt_deg + 1e-9, step_deg); out = {}
    for f in FACE_FORWARD_L:
        worst = 0.0
        for h in (-2.5, -0.7, 0.0, 1.1, 2.9):
            for p in g:
                for r in g:
                    pe, re = tilt_of(apple_face_camera(h, math.radians(p), math.radians(r), f)); pm, rm = face_tilt(f, math.radians(p), math.radians(r)); worst = max(worst, abs(pe - pm), abs(re - rm))
        out[f] = worst
    return out


def residual_deg(R_est, R_pred): return angle_deg(R_est.T @ R_pred)
