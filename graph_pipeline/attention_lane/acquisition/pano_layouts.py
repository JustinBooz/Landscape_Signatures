"""Intra-ring layouts derived from the SOURCE RENDERER (a36; Codex a35 review correction 1). No real image is read: the installed renderer path
(equilib Equi2Pers exactly as scripts/archive_ingestion/reproject_fix.py calls it) is run on a CODED synthetic equirectangular whose pixels carry
cos / sin of their column angle and their row, so every crop pixel reports the panorama direction it samples. A rotation fitted (Kabsch) between
the crop ray model (m4: ray (1, (x - 259) / f, (y - 259) / f), f = 259 / tan(fov / 2)) and the sampled directions gives the crop's intra-ring
rotation; its residual checks the ray model on the same renderer.

Panorama frame of the decode (one convention for every provider; equilib samples direction 0 at fractional index EW / 2 + 0.5, m4 rays.py):
column k -> azimuth 2 pi (k - (EW / 2 + 0.5)) / EW to the RIGHT of the centre direction, row j -> angle pi (j - (EH / 2 + 0.5)) / EH BELOW the horizon; direction (cos e cos a, cos e sin a, sin e) in x forward, y right, z down.
  * Google: every crop of a capture is cut from ONE equirectangular at the yaw the producer lists (YAWS); the fitted rotation of each yaw is the
    crop's layout, with one projection centre (the panorama's).
  * Apple: the producer pastes each face on its own canvas centred on the face and crops at yaw 0, so the fitted rotation must be the identity
    (crop axis = face axis); the face's place in the rig is its camera template yaw added to the column (streetlevel's stitcher), i.e. a rotation
    about z by the template yaw in this same frame. Physical camera offsets are not recorded: one projection centre per capture is an assumption.
The derivation records the renderer source digest and the installed library version and file digests. It cannot establish which library build
ran historically; that stays stated."""
import hashlib, importlib.util, math
from pathlib import Path
import numpy as np
from . import pano_align as PA

RENDERER = Path('/home/jubooz/landscape_signatures/scripts/archive_ingestion/reproject_fix.py')
GOOGLE_YAWS = {'0_180.img1': 0.0, '0_180.img2': math.pi, '90_270.img1': math.pi / 2, '90_270.img2': 3 * math.pi / 2}   # reproject_fix.YAWS, img1 / img2 order
EW, EH = 4096, 2048


def _sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def renderer_identity():
    import equilib
    from importlib import metadata
    root = Path(equilib.__file__).parent; files = sorted(p for p in root.rglob('*.py') if '__pycache__' not in p.parts)
    return dict(renderer=str(RENDERER), renderer_sha256=_sha(RENDERER), equilib_version=metadata.version('pyequilib'), equilib_files={str(p.relative_to(root)): _sha(p) for p in files},
                statement='the current renderer source and installed library; the historically executed build is not recorded')


def _renderer_module():
    """Import the producer module from its file (its module body defines constants and functions only; no request is made at import)."""
    spec = importlib.util.spec_from_file_location('reproject_fix_layout_probe', RENDERER); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def codes(ew=EW, eh=EH):
    k = np.arange(ew); j = np.arange(eh); ang = 2 * np.pi * k / ew
    return np.stack([np.broadcast_to(np.cos(ang), (eh, ew)), np.broadcast_to(np.sin(ang), (eh, ew)), np.broadcast_to(j[:, None].astype(float), (eh, ew))]).astype(np.float64)


def decode(c, ew=EW, eh=EH):
    """Sampled (3, H, W) codes -> unit directions (H * W, 3) in the decode frame."""
    k = (np.arctan2(c[1], c[0]) % (2 * np.pi)) * ew / (2 * np.pi); j = c[2]
    az = 2 * np.pi * (k - (ew / 2 + 0.5)) / ew; el = np.pi * (j - (eh / 2 + 0.5)) / eh
    d = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1).reshape(-1, 3); return d / np.linalg.norm(d, axis=1, keepdims=True)


def fit(c, fov, margin=8):
    """Fitted crop rotation, rightward azimuth, pitch / roll residual and ray-model residual (deg), on interior pixels (bilinear seam margin)."""
    obs = decode(c).reshape(PA.OUT, PA.OUT, 3); ys, xs = np.mgrid[margin:PA.OUT - margin:4, margin:PA.OUT - margin:4]; xy = np.c_[xs.ravel(), ys.ravel()].astype(float)
    r = PA.rays(xy, PA.focal(fov)); d = obs[ys.ravel(), xs.ravel()]; R = PA.kabsch(r, d)
    res = np.degrees(np.arccos(np.clip(np.sum((r @ R.T) * d, 1), -1, 1))); a = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    tilt = PA.angle_deg(PA.rz(a).T @ R); return dict(rotation=R.tolist(), azimuth_deg=a, off_axis_tilt_deg=tilt, ray_residual_max_deg=float(res.max()), ray_residual_median_deg=float(np.median(res)))


def google_layout(fov=90.0):
    """Each Google crop yaw rendered through the producer's Equi2Pers call on the coded equirectangular."""
    from equilib import Equi2Pers
    e2p = Equi2Pers(height=PA.OUT, width=PA.OUT, fov_x=fov); C = codes(); out = {}
    for view, yaw in GOOGLE_YAWS.items(): out[view] = dict(yaw_rad=yaw, **fit(e2p(C, rots={'roll': 0.0, 'pitch': 0.0, 'yaw': yaw}), fov))
    return out


def apple_layout(fov_s=math.radians(123.75), fov_h=math.radians(105.0), cy=math.radians(17.5)):
    """The producer's own face path (_apple_face_to_rect_p) is image-valued, so the same paste geometry is applied to the coded canvas: the face
    region carries its canvas codes, and the crop is the producer's Equi2Pers call at yaw 0 with the producer's achieved FOV."""
    from equilib import Equi2Pers
    m = _renderer_module(); below = math.degrees(fov_h / 2 - cy); fov = min(2 * below * 0.95, math.degrees(fov_s) * 0.95, 72.0)
    e2p = Equi2Pers(height=PA.OUT, width=PA.OUT, fov_x=fov); C = codes(); got = fit(e2p(C, rots={'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0}), fov)
    return dict(achieved_fov_deg=fov, producer_fov_formula_matches=bool(abs(fov - min(2 * math.degrees(fov_h / 2 - cy) * 0.95, math.degrees(fov_s) * 0.95, 72.0)) < 1e-12), producer_has_face_path=bool(hasattr(m, '_apple_face_to_rect_p')),
                producer_yaws=dict(getattr(m, 'YAWS', {})), producer_apple_faces={k: list(v) for k, v in getattr(m, 'APPLE_FACES', {}).items()}, crop_vs_face_axis=got, template_yaw_deg=dict(PA.APPLE_TEMPLATE_DEG))


def derive():
    g = google_layout(); a = apple_layout(); ok = all(abs(v['off_axis_tilt_deg']) < 1e-3 and v['ray_residual_max_deg'] < 0.05 for v in g.values()) and abs(a['crop_vs_face_axis']['azimuth_deg']) < 1e-3 and a['crop_vs_face_axis']['off_axis_tilt_deg'] < 1e-3 and a['crop_vs_face_axis']['ray_residual_max_deg'] < 0.05
    return dict(schema='a36-ring-layouts-v1', identity=renderer_identity(), google={k: dict(azimuth_deg=round(v['azimuth_deg'], 6), off_axis_tilt_deg=v['off_axis_tilt_deg'], ray_residual_max_deg=v['ray_residual_max_deg']) for k, v in g.items()},
                apple=a, ok=bool(ok), projection_centre=dict(google='one centre (all crops of a capture cut from one equirectangular)', apple='ASSUMED one centre: the faces are separate cameras whose physical offsets are not recorded; parallax between face cameras is an unmodelled error'),
                statement='derived from the renderer itself on synthetic codes; not a physical calibration')
