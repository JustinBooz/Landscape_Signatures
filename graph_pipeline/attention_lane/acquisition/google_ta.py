"""Google corresponding-face camera validation (a18; Codex a17 review): conventions, exact pair construction and scoring for an order-free absolute-
azimuth (TA) test of the corpus Google crops against the refreshed exact-id orientation. CPU only; nothing here reads a corpus pixel or sends a
request (the executor is a later, separately released stage).

Producer conventions (source-verified, `scripts/archive_ingestion/reproject_fix.py`):
  * a Google crop is `equi_to_pers(equirect, yaw, fov=90)` with yaw = 0 / pi / pi/2 / 3 pi/2 for 0_180.img1 / .img2 / 90_270.img1 / .img2;
  * the renderer gets roll = pitch = 0: no levelling, the recorded heading / pitch / roll are never applied to the pixels;
  * the stored face_deg (0 / 180 / 90 / 270) is that yaw in degrees.
Measured by `yaw_control` (synthetic equirect through the producer's own `equi_to_pers` and the installed equilib): yaw 0 looks at the equirect
centre column, yaw +90 deg at the column a quarter turn LEFT of it; crops are not mirrored.
Google heading (pinned streetlevel): compass bearing of the panorama (0 N, 90 E). With the equirect's columns increasing clockwise and its centre
at the heading, a face looks at azimuth heading - face_deg. That alignment is a stated HYPOTHESIS. So the test scores the whole reading family
az = heading + s * face_deg + c (s = +-1, c = 0 / 180); the predeclared reading is the producer-derived one (s = -1, c = 0).

Pairs (order-free, reading-free selection): two captures of one complete validation group, 2..15 m apart. A face pair (A face a, B face b) is a
candidate when, under EITHER sign, the two faces look within 45 deg of the same direction. The union over both signs is taken, so the selection
cannot favour a reading: c cancels in the correspondence.

Scoring: the accepted matcher's geometry gives az_obs per endpoint (encounter_data.camera.azimuth_observations rule: phi_AB - atan2(c_x, c_z));
the residuals use every reading. A face (0 / 90 / 180 / 270) is supported only when, under the PREDECLARED reading, it has >= min_pairs_per_face
observations, median |residual| <= support_median_abs_deg and share within 10 deg >= support_share_within_10deg; the reading also needs >=
min_pairs observations in total and must be the best reading. These are the unchanged d3 absolute-azimuth criteria.

Tilt (TE) geometry: the producer renders each face with pitch = roll = 0 in the equirect's own frame, so a face's tilt is the equirect frame's tilt
seen at that face's yaw. `google_face_camera` composes it like the source-verified Apple composition (rotation.py): R = Ry(-heading_cw) Rx(-pitch)
Rz(-roll), the face a yaw about the panorama's own vertical. `tilt_control` checks that composition against the producer's own renderer on a
synthetic tilted equirect (horizon measured in the rendered pixels). What the recorded Google pitch / roll MEAN (pinned streetlevel: 'offset for
upright correction', pitch = 90 deg - raw tilt) is not source-verified, so TE is a reading family: level (offsets already applied by the
provider), applied, or applied with either sign flipped. The predeclared TE reading is a proposal for review, not evidence."""
import math
import numpy as np, pandas as pd
from . import rotation as RO

FACES = (0.0, 90.0, 180.0, 270.0)
READINGS = {'producer: az = heading - face_deg (centre = heading)': (-1.0, 0.0), 'az = heading + face_deg (centre = heading)': (1.0, 0.0),
            'az = heading - face_deg + 180 (edge = heading)': (-1.0, 180.0), 'az = heading + face_deg + 180 (edge = heading)': (1.0, 180.0)}
PREDECLARED = 'producer: az = heading - face_deg (centre = heading)'
CORR_TOL_DEG = 45.0


def wrap(a): return (np.asarray(a, float) + 180.0) % 360.0 - 180.0


def predicted(heading_deg, face_deg, reading):
    s, c = READINGS[reading]; return (np.asarray(heading_deg, float) + s * np.asarray(face_deg, float) + c) % 360.0


def yaw_control(equi_to_pers, size=(512, 1024)):
    """Where each producer yaw looks, measured on a synthetic equirect whose red channel encodes the column. Returns {yaw_deg: centre column
    fraction, right_of_centre_fraction}; the producer convention holds when 0 -> 0.5, 90 -> 0.25, 180 -> 0 (or 1), 270 -> 0.75 and right-of-centre >
    centre (no mirroring)."""
    from PIL import Image
    H, Wd = size; img = np.zeros((H, Wd, 3), np.uint8); img[:, :, 0] = (255 * np.arange(Wd) / (Wd - 1)).astype(np.uint8)[None, :]; img[:, :, 1] = (255 * np.arange(H) / (H - 1)).astype(np.uint8)[:, None]
    pil = Image.fromarray(img); out = {}
    for yd in FACES:
        c = np.array(equi_to_pers(pil, math.radians(yd), 90.0)); h, w, _ = c.shape
        out[int(yd)] = dict(centre_column=round(float(c[h // 2, w // 2, 0]) / 255, 3), right_of_centre_column=round(float(c[h // 2, int(w * 0.75), 0]) / 255, 3), centre_row=round(float(c[h // 2, w // 2, 1]) / 255, 3))
    exp = {0: 0.5, 90: 0.25, 180: 0.0, 270: 0.75}
    ok = all(min(abs(out[k]['centre_column'] - v), abs(out[k]['centre_column'] - (v + 1.0))) < 0.01 for k, v in exp.items()) and all(abs(out[k]['centre_row'] - 0.5) < 0.01 for k in out) \
        and all(((out[k]['right_of_centre_column'] - out[k]['centre_column']) % 1.0) < 0.5 for k in out)
    return dict(measured=out, expected_centre_columns=exp, producer_convention_holds=bool(ok), reading=PREDECLARED if ok else None)


def corresponding_pairs(C, faces, min_m=2.0, max_m=15.0):
    """C: captures with capture, group, e, n, heading_deg. faces: {capture: {face_deg: observation_id}}. Returns the exact candidate face pairs
    (union over both signs), deterministic order."""
    from scipy.spatial import cKDTree
    C = C.sort_values('capture').reset_index(drop=True); xy = C[['e', 'n']].to_numpy(float); rows = {}
    for i, j in sorted(cKDTree(xy).query_pairs(float(max_m))):
        A, B = C.iloc[i], C.iloc[j]; d = math.hypot(*(xy[j] - xy[i]))
        if d < float(min_m) or A.group != B.group: continue
        for s in (1.0, -1.0):
            for fa, va in sorted(faces.get(A.capture, {}).items()):
                target = (float(A.heading_deg) + s * fa - float(B.heading_deg)) * s
                for fb, vb in sorted(faces.get(B.capture, {}).items()):
                    if abs(float(wrap(fb - target))) <= CORR_TOL_DEG:
                        k = (A.capture, B.capture, fa, fb); r = rows.setdefault(k, dict(capture_a=A.capture, capture_b=B.capture, group=A.group, view_a=va, view_b=vb, face_a=fa, face_b=fb, dist_m=d,
                                                                                      phi_ab_deg=math.degrees(math.atan2(xy[j][0] - xy[i][0], xy[j][1] - xy[i][1])) % 360.0, heading_a=float(A.heading_deg), heading_b=float(B.heading_deg), signs=''))
                        r['signs'] = '|'.join(sorted(set(filter(None, r['signs'].split('|'))) | {'+' if s > 0 else '-'}))
    P = pd.DataFrame(list(rows.values()), columns=['capture_a', 'capture_b', 'group', 'view_a', 'view_b', 'face_a', 'face_b', 'dist_m', 'phi_ab_deg', 'heading_a', 'heading_b', 'signs'])
    return P.sort_values(['capture_a', 'capture_b', 'face_a', 'face_b']).reset_index(drop=True)


def ceiling(P, thr):
    """Structural ceiling: every candidate pair GRANTED admission (no yield). Observations per face, against the d3 minima."""
    obs = pd.concat([P.face_a, P.face_b]).value_counts().reindex(FACES, fill_value=0)
    return dict(pairs=int(len(P)), observations_by_face={f'{int(k)}': int(v) for k, v in obs.items()}, observations=int(obs.sum()), min_pairs_per_face=int(thr['min_pairs_per_face']), min_pairs=int(thr['min_pairs']),
                faces_reaching_minimum=[f'{int(k)}' for k, v in obs.items() if v >= int(thr['min_pairs_per_face'])], total_reaches_minimum=bool(obs.sum() >= int(thr['min_pairs'])))


def observations(M):
    """Per-endpoint observed absolute azimuths from admitted matches (columns as `corresponding_pairs` plus the matcher's cx, cz, cbx, cbz)."""
    rows = []
    for r in M.itertuples(index=False):
        rows.append(dict(capture=r.capture_a, face=float(r.face_a), heading_deg=float(r.heading_a), az_obs_deg=float(wrap(r.phi_ab_deg - math.degrees(math.atan2(r.cx, r.cz)))) % 360.0, n_inl=int(r.n_inl)))
        rows.append(dict(capture=r.capture_b, face=float(r.face_b), heading_deg=float(r.heading_b), az_obs_deg=float(wrap(r.phi_ab_deg + 180.0 - math.degrees(math.atan2(r.cbx, r.cbz)))) % 360.0, n_inl=int(r.n_inl)))
    return pd.DataFrame(rows, columns=['capture', 'face', 'heading_deg', 'az_obs_deg', 'n_inl'])


def scores(O, thr, predeclared=PREDECLARED):
    out = {}
    for name in READINGS:
        res = wrap(O.az_obs_deg.values - predicted(O.heading_deg.values, O.face.values, name)) if len(O) else np.array([])
        pf = {}
        for f in FACES:
            m = O.face.values == f if len(O) else np.array([], bool); x = np.abs(res[m]) if len(O) else np.array([])
            pf[f'{int(f)}'] = dict(pairs=int(m.sum()) if len(O) else 0, median_abs_deg=float(np.median(x)) if len(x) else None, share_within_10deg=float((x <= 10).mean()) if len(x) else None)
            pf[f'{int(f)}']['supported'] = bool(pf[f'{int(f)}']['pairs'] >= thr['min_pairs_per_face'] and (pf[f'{int(f)}']['median_abs_deg'] if pf[f'{int(f)}']['median_abs_deg'] is not None else 1e9) <= thr['support_median_abs_deg'] and (pf[f'{int(f)}']['share_within_10deg'] or 0) >= thr['support_share_within_10deg'])
        out[name] = dict(pairs=int(len(res)), median_abs_deg=float(np.median(np.abs(res))) if len(res) else None, share_within_10deg=float((np.abs(res) <= 10).mean()) if len(res) else None, per_face=pf)
    best = min(out, key=lambda k: out[k]['median_abs_deg'] if out[k]['median_abs_deg'] is not None else 1e9) if len(O) else None; fx = out[predeclared]
    faces = {f: bool(v['supported'] and fx['pairs'] >= thr['min_pairs'] and best == predeclared) for f, v in fx['per_face'].items()}
    return dict(readings=out, best=best, predeclared=predeclared, best_equals_predeclared=best == predeclared, faces_supported=faces)


TE_READINGS = {'applied: R = Ry(-h) Rx(-pitch) Rz(-roll) (Apple composition)': (1.0, 1.0), 'level: provider tiles already upright': (0.0, 0.0),
               'applied, pitch sign flipped': (-1.0, 1.0), 'applied, roll sign flipped': (1.0, -1.0), 'applied, both signs flipped': (-1.0, -1.0)}
TE_PREDECLARED = 'applied: R = Ry(-h) Rx(-pitch) Rz(-roll) (Apple composition)'


def google_face_camera(heading_deg, pitch_rad, roll_rad, face_deg, te_reading=TE_PREDECLARED):
    """R_cw (crop camera -> world east-down-north) of a Google face under the predeclared TA reading (az = heading - face) and a TE reading. The
    face is a counter-clockwise yaw of face_deg about the panorama's own vertical (the measured producer convention)."""
    from scipy.spatial.transform import Rotation
    if any(v is None or not np.isfinite(v) for v in (heading_deg, pitch_rad, roll_rad, face_deg)): raise ValueError('own recorded orientation incomplete: unknown tilt is never treated as zero')
    sp, sr = TE_READINGS[te_reading]
    R = Rotation.from_euler('zxy', [-sr * float(roll_rad), -sp * float(pitch_rad), -math.radians(float(heading_deg))]).as_matrix() @ Rotation.from_euler('y', math.radians(float(face_deg))).as_matrix()
    return RO.L_TO_W @ R @ RO.face_camera_in_rig('front')


def face_tilt(heading_deg, pitch_rad, roll_rad, face_deg, te_reading=TE_PREDECLARED): return RO.tilt_of(google_face_camera(heading_deg, pitch_rad, roll_rad, face_deg, te_reading))


def _tilted_equirect(pitch_rad, roll_rad, size=(1024, 2048), gain=10.0):
    """Synthetic equirect in the producer's frame (centre = panorama forward, columns increasing clockwise, row 0 up); channel 0 encodes world-up
    . ray (steep around the horizon) for a panorama frame tilted by R = Rx(-pitch) Rz(-roll)."""
    from scipy.spatial.transform import Rotation
    H, Wd = size; lon = (np.arange(Wd) + 0.5) / Wd * 2 * np.pi - np.pi; lat = np.pi / 2 - (np.arange(H) + 0.5) / H * np.pi
    lo, la = np.meshgrid(lon, lat); d = np.stack([np.cos(la) * np.sin(lo), np.sin(la), -np.cos(la) * np.cos(lo)], -1)
    up = Rotation.from_euler('zx', [-float(roll_rad), -float(pitch_rad)]).as_matrix().T @ np.array([0.0, 1.0, 0.0])
    v = np.clip(127.5 + 127.5 * gain * (d @ up), 0, 255).astype(np.uint8); return np.stack([v, v, v], -1)


def horizon_tilt(crop, fov_deg=90.0):
    """(pitch_down_deg, roll_deg) of the rendered horizon in the vertical-vanishing estimator's convention: the horizon is u . d = 0; along each
    column the 127.5 crossing is located; a line Y = a X + b (pixel offsets from the centre) gives roll = atan(a), pitch = atan(-b / f)."""
    c = np.asarray(crop)[:, :, 0].astype(float); h, w = c.shape; f = (w / 2) / math.tan(math.radians(fov_deg) / 2); X, Y = [], []
    for j in range(w):
        col = c[:, j] - 127.5; k = np.where((col[:-1] > 0) & (col[1:] <= 0))[0]
        if len(k) != 1: continue
        i = k[0]; t = col[i] / (col[i] - col[i + 1]); X.append(j + 0.5 - w / 2); Y.append(i + t + 0.5 - h / 2)
    if len(X) < w // 2: return None
    a, b = np.polyfit(np.array(X), np.array(Y), 1); return math.degrees(math.atan(-b / f)), math.degrees(math.atan(a))


def tilt_control(equi_to_pers, cases=((2.0, 0.0), (0.0, 2.0), (1.5, -2.5), (-3.0, 1.0)), size=(1664, 3328), tol_deg=0.02):
    """For each synthetic panorama tilt (deg) and each producer face: the horizon tilt measured in the producer's rendered crop vs the composition's
    prediction (TE_PREDECLARED at heading 0). The renderer's pixel-centre convention adds a constant pitch offset (measured on the level panorama,
    about one equirect row; it shrinks with the equirect height; size defaults to the producer's zoom-3 Google equirect). The face map holds when,
    after that offset, every |difference| <= tol_deg and the offset is the same for every face."""
    from PIL import Image
    base = {}
    pil = Image.fromarray(_tilted_equirect(0.0, 0.0, size))
    for fd in FACES: base[int(fd)] = horizon_tilt(np.array(equi_to_pers(pil, math.radians(fd), 90.0)))
    rows = []
    for p, r in cases:
        pil = Image.fromarray(_tilted_equirect(math.radians(p), math.radians(r), size))
        for fd in FACES:
            m = horizon_tilt(np.array(equi_to_pers(pil, math.radians(fd), 90.0))); pe, re = face_tilt(0.0, math.radians(p), math.radians(r), fd); b = base[int(fd)]
            d = None if (m is None or b is None) else max(abs(m[0] - b[0] - pe), abs(m[1] - b[1] - re))
            rows.append(dict(pitch_deg=p, roll_deg=r, face=int(fd), measured=None if m is None else [round(m[0], 4), round(m[1], 4)], predicted=[round(pe, 4), round(re, 4)], max_abs_diff_after_offset_deg=None if d is None else round(d, 4)))
    offs = [b for b in base.values() if b is not None]
    same = len(offs) == len(FACES) and (max(o[0] for o in offs) - min(o[0] for o in offs)) <= tol_deg and max(abs(o[1]) for o in offs) <= tol_deg
    ok = same and all(x['max_abs_diff_after_offset_deg'] is not None and x['max_abs_diff_after_offset_deg'] <= tol_deg for x in rows)
    return dict(equirect_size=list(size), level_pitch_offset_deg={k: (None if v is None else round(v[0], 4)) for k, v in base.items()}, cases=rows, tol_deg=tol_deg, composition_matches_renderer=bool(ok),
                worst_after_offset_deg=max((x['max_abs_diff_after_offset_deg'] if x['max_abs_diff_after_offset_deg'] is not None else 99) for x in rows),
                statement='the face map (which face sees the panorama pitch / roll, with which sign) is the composition; the constant pitch offset is the renderer pixel-centre convention, far below the 1 deg TE criterion')


def te_ceiling(views_by_face, min_faces):
    """Structural TE ceiling: every cohort view of a face granted estimator-ok. A face below min_faces cannot qualify from this cohort at any yield."""
    return {f'{int(k)}': dict(views=int(v), min_faces=int(min_faces), reachable=bool(v >= min_faces)) for k, v in views_by_face.items()}
