"""Reference model of the Apple crop path, written as plain arithmetic from the REFERENCE implementation (the current reproject_fix.py producer source
and the installed equilib Equi2Pers numpy backend; m4 handoff step 3). It is the deterministic implementation claim that the synthetic checks test
against that reference code; it is not a physical camera calibration and it does not establish which library build ran historically.

Producer (reproject_fix._apple_face_to_rect_p): the stored face (any size) is resized with Pillow to (ceil(fw), ceil(fh)), fw = fov_s * EH / pi,
fh = fov_h * EH / pi, and pasted on a black EW x EH = 4096 x 2048 equirectangular canvas at column ceil((pi - fov_s / 2) * EH / pi) and row
ceil((pi / 2 - fov_h / 2 - cy) * EH / pi): the face is treated as an angle-linear segment of fov_s x fov_h whose optical centre sits cy above the
canvas horizon. position.yaw / pitch / roll and k2 / k3 / k4 / cx / lx / ly are NOT used. The crop is Equi2Pers(518, 518, fov_x = achieved fov) at
yaw = pitch = roll = 0 with bilinear sampling: a pinhole with focal f = 259 / tan(fov / 2) px, principal point (259, 259) in 0-based pixel-index
coordinates, ray (1, (x - 259) / f, (y - 259) / f) in equilib's x-forward frame; theta = atan2(Y, X), phi = asin(Z / |M|); canvas index
ui = (theta - pi) * EW / 2pi + 0.5 (mod EW), uj = (phi - pi / 2) * EH / pi + 0.5 (mod EH), sampled bilinearly at integer pixel-centre indices.
Pillow's resize maps resized pixel k to source position (k + 0.5) * W_src / W_dst, i.e. face-normalised u = (k + 0.5) / W_dst."""
import math
import numpy as np

EW, EH, OUT = 4096, 2048, 518
FACE_MAP_SOURCE = 'reproject_fix.APPLE_FACES'


def achieved_fov(fov_s, fov_h, cy):
    """Unrounded achieved crop FOV (degrees), the producer's formula: min(2 * below * 0.95, deg(fov_s) * 0.95, 72), below = deg(fov_h / 2 - cy)."""
    below = math.degrees(fov_h / 2 - cy)
    return min(2 * below * 0.95, math.degrees(fov_s) * 0.95, 72.0)


def placement(fov_s, fov_h, cy):
    """(resized width, resized height, column offset, row offset) of the face on the producer's canvas."""
    fw = fov_s * (EH / math.pi); fh = fov_h * (EH / math.pi)
    return math.ceil(fw), math.ceil(fh), math.ceil((math.pi - fov_s / 2) * (EH / math.pi)), math.ceil(((math.pi / 2) - (fov_h / 2) - cy) * (EH / math.pi))


def streetlevel_side_offset(fov_s, fov_h, cy, yaw):
    """Column / row offset of the same face in streetlevel's own to_equirectangular stitcher (lookaround.reproject._paste_side_face), which ADDS the
    camera's position.yaw; the producer omits it (per-face canvas centred on the face)."""
    phi = math.pi + yaw - fov_s / 2
    if phi < 0: phi += 2 * math.pi
    return math.ceil(phi * (EH / math.pi)), math.ceil(((math.pi / 2) - (fov_h / 2) - cy) * (EH / math.pi))


def focal(fov):
    return OUT / (2.0 * math.tan(math.radians(fov) / 2.0))


def crop_to_angles(x, y, fov):
    """Crop pixel index (x right, y down) -> (theta, phi) in the canvas frame: theta = azimuth right of the face centre direction, phi = angle below
    the canvas horizon (radians)."""
    f = focal(fov); X, Y, Z = 1.0, (np.asarray(x, float) - OUT / 2) / f, (np.asarray(y, float) - OUT / 2) / f
    return np.arctan2(Y, X), np.arcsin(Z / np.sqrt(X * X + Y * Y + Z * Z))


def angles_to_canvas(theta, phi):
    ui = (theta - math.pi) * EW / (2 * math.pi) + 0.5; uj = (phi - math.pi / 2) * EH / math.pi + 0.5
    return np.mod(ui, EW), np.mod(uj, EH)


def canvas_to_face(ui, uj, fov_s, fov_h, cy):
    """Canvas pixel-centre index -> face-normalised (u, v) in [0, 1] (Pillow resize centre convention)."""
    W, H, ox, oy = placement(fov_s, fov_h, cy)
    return (ui - ox + 0.5) / W, (uj - oy + 0.5) / H


def crop_to_face(x, y, fov_s, fov_h, cy, fov=None):
    fov = achieved_fov(fov_s, fov_h, cy) if fov is None else fov
    return canvas_to_face(*angles_to_canvas(*crop_to_angles(x, y, fov)), fov_s, fov_h, cy)


def face_to_crop(u, v, fov_s, fov_h, cy, fov=None):
    """Inverse of crop_to_face (exact, no iteration): face-normalised (u, v) -> crop pixel index (x, y)."""
    fov = achieved_fov(fov_s, fov_h, cy) if fov is None else fov
    W, H, ox, oy = placement(fov_s, fov_h, cy)
    ui = np.asarray(u, float) * W + ox - 0.5; uj = np.asarray(v, float) * H + oy - 0.5
    theta = (ui - 0.5) * 2 * math.pi / EW + math.pi; theta = np.where(theta > math.pi, theta - 2 * math.pi, theta)
    phi = (uj - 0.5) * math.pi / EH + math.pi / 2; phi = np.where(phi > math.pi / 2, phi - math.pi, phi)
    f = focal(fov)
    return f * np.tan(theta) + OUT / 2, f * np.tan(phi) / np.cos(theta) + OUT / 2


def principal_ray_face_point(fov_s, fov_h, cy, fov=None):
    """Face-normalised point seen by the crop's principal pixel (259, 259)."""
    u, v = crop_to_face(OUT / 2, OUT / 2, fov_s, fov_h, cy, fov); return float(u), float(v)
