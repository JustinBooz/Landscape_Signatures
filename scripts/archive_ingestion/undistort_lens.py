#!/usr/bin/env python
"""
undistort_lens.py — remove lens barrel/pincushion from Mapillary 'perspective' frames using the
camera model Mapillary's own OpenSfM pipeline estimated (camera_parameters = [focal, k1, k2]).

WHY (2026-07-16): mapillary_sequence (M1, the gate-scoring corpus) is ~38% visibly barreled and the
expansion action-cams likewise — all declaring camera_type='perspective' (the projection model, not
lens quality), so the fisheye gate passes them. v2 exists to remove geometric capture artifacts;
these frames carry one the gate cannot see. Every affected frame has a per-image [focal,k1,k2] we
never requested.

THE MODEL (verified against OpenSfM main):
  PerspectiveCamera = ProjectGeneric<PerspectiveProjection, Disto24, UniformScale>
  Disto24::Distortion(r2,k1,k2) = 1 + k1*r2 + k2*r2^2
  denormalize: size = max(w,h); p = n*size - 0.5 + w/2       (focal normalized by max(w,h))
  principal point pinned to the exact frame centre (no cx/cy in this camera).

We resample OUTPUT->SOURCE (undistort), which is the FORWARD distortion direction — closed form, NO
Newton iteration per pixel. (OpenSfM's Disto24::Backward is Newton, but that is source->output for
sparse features; image resampling never needs it. Reaching for Backward means the warp is inverted.)

lens_status ladder (a HARD column, never inferred from pixels):
  estimated   params present, (k1,k2)!=(0,0) bit-exact, focal in [0.2,1.5] -> undistort with own params
  imputed     default-prior (k1==0 and k2==0) WITH an estimated same-sequence sibling nearest-in-time
              -> undistort with the sibling's (k1,k2), keep own focal
  unestimated no params, or default with no sibling, or focal out of range -> IDENTITY, badge,
              never label "corrected" (a default-prior GoPro is exactly the frame most needing it)
  excluded    camera_type != 'perspective' (Policy B, handled upstream)

DETECTION of the unestimated default: k1==0.0 AND k2==0.0, BIT-EXACT. Do NOT test focal — the
default focal is the EXIF prior (~30 distinct values), not a constant. Evidence: over n>3,600 frames
k1==0 and k2==0 are perfectly coincident (XOR==0); a real bundle adjustment landing on exactly 0.0
in float64 is measure-zero.
"""
import math

import cv2
import numpy as np

FOCAL_RANGE = (0.2, 1.5)      # plausible normalized focal; outside -> unestimated (bad SfM)


def is_default_prior(k1, k2):
    """The unestimated OpenSfM default: both distortion coeffs bit-exactly zero."""
    return float(k1) == 0.0 and float(k2) == 0.0


def classify_lens(camera_type, params):
    """-> (status, focal, k1, k2). Only classifies from OWN params; imputation (borrowing a
    sibling's coeffs) is a sequence-level decision made by the caller, which then passes the
    borrowed (k1,k2) back in as if estimated."""
    if camera_type != "perspective":
        return "excluded", None, None, None
    if not params or len(params) != 3:
        return "unestimated", None, None, None
    focal, k1, k2 = (float(x) for x in params)
    if is_default_prior(k1, k2):
        return "default", focal, k1, k2          # caller may promote to 'imputed' via a sibling
    if not (FOCAL_RANGE[0] <= focal <= FOCAL_RANGE[1]):
        return "unestimated", focal, k1, k2
    return "estimated", focal, k1, k2


def fold_radius2(k1, k2):
    """Smallest r^2 where the radial map folds (derivative of r*d(r) changes sign): beyond it two
    bearings alias to one source pixel. MONO(r2) = 1 + 3*k1*r2 + 5*k2*r2^2 > 0. Returns +inf if the
    map is monotone everywhere on the frame."""
    # roots of 5*k2*x^2 + 3*k1*x + 1 = 0 in x=r2>0
    a, b, c = 5.0 * k2, 3.0 * k1, 1.0
    if a == 0.0:
        return math.inf if b >= 0 else (-c / b)
    disc = b * b - 4 * a * c
    if disc < 0:
        return math.inf
    r = (-b - math.sqrt(disc)) / (2 * a), (-b + math.sqrt(disc)) / (2 * a)
    pos = [x for x in r if x > 0]
    return min(pos) if pos else math.inf


def _solve_output_focal_scale(focal, k1, k2, w, h):
    """f_out = focal * s, where s>=1 is the smallest scale that keeps the whole output canvas mapping
    to valid (in-frame, pre-fold) source pixels. Barrel/identity -> s=1 (discard the worst corner
    periphery); pincushion -> s>1 (shrink so corners land inside the source). Feasible set in s is an
    up-set, so bisection is exact."""
    S = max(w, h)
    r_c = math.hypot(w / 2.0, h / 2.0)
    fr2 = fold_radius2(k1, k2)

    def dist(r2):
        return 1.0 + k1 * r2 + k2 * r2 * r2

    def feasible(s):
        rn2 = (r_c / (focal * s * S)) ** 2
        return rn2 < fr2 and dist(rn2) <= s
    if feasible(1.0):
        return 1.0
    lo, hi = 1.0, 8.0
    if not feasible(hi):
        hi = 64.0                     # pathological params; keep bisection well-bracketed
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        if feasible(mid):
            hi = mid
        else:
            lo = mid
    return hi


def undistort_image(img_bgr, focal, k1, k2):
    """Undistort a perspective frame in place on its own canvas. img_bgr: HxWx3 uint8 (cv2 order).
    Returns (out_bgr, meta). meta carries f_out, output_scale, fov_h_deg, fov_v_deg and the fold
    radius, for recording as covariates. A pure identity (k1==k2==0) returns the input untouched."""
    h, w = img_bgr.shape[:2]
    S = float(max(w, h))
    if is_default_prior(k1, k2):
        return img_bgr, {"output_scale": 1.0, "f_out": focal, "identity": True,
                         "fov_h_deg": 2 * math.degrees(math.atan((w / 2.0) / (focal * S))),
                         "fov_v_deg": 2 * math.degrees(math.atan((h / 2.0) / (focal * S)))}
    s = _solve_output_focal_scale(focal, k1, k2, w, h)
    f_out = focal * s
    j = np.arange(w, dtype=np.float64)
    i = np.arange(h, dtype=np.float64)
    jj, ii = np.meshgrid(j, i)
    u = (jj + 0.5 - w / 2.0) / S
    v = (ii + 0.5 - h / 2.0) / S
    x_n = u / f_out
    y_n = v / f_out
    r2 = x_n * x_n + y_n * y_n
    dd = 1.0 + k1 * r2 + k2 * r2 * r2
    px = focal * dd * x_n * S - 0.5 + w / 2.0
    py = focal * dd * y_n * S - 0.5 + h / 2.0
    out = cv2.remap(img_bgr, px.astype(np.float32), py.astype(np.float32),
                    interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out, {"output_scale": s, "f_out": f_out, "identity": False,
                 "fold_r2": fold_radius2(k1, k2),
                 "fov_h_deg": 2 * math.degrees(math.atan((w / 2.0) / (f_out * S))),
                 "fov_v_deg": 2 * math.degrees(math.atan((h / 2.0) / (f_out * S)))}


def impute_from_siblings(frames):
    """frames: list of dicts with keys id, captured_at, status, focal, k1, k2 (status from
    classify_lens, all in ONE sequence). Promotes each 'default' frame to 'imputed' by borrowing the
    NEAREST-IN-TIME estimated sibling's (k1,k2) — keeping the default frame's own focal — else demotes
    to 'unestimated'. Nearest-in-time, NOT the sequence median (the median's reconstruction-boundary
    tail is the spurious-error artifact). Mutates and returns `frames`.

    Licensed only by the within-sequence k1-SD~=0 finding: a sequence is one physical lens."""
    est = sorted([f for f in frames if f["status"] == "estimated"], key=lambda f: f["captured_at"])
    if not est:
        for f in frames:
            if f["status"] == "default":
                f["status"] = "unestimated"
        return frames
    ts = [f["captured_at"] for f in est]
    for f in frames:
        if f["status"] != "default":
            continue
        import bisect
        p = bisect.bisect_left(ts, f["captured_at"])
        cands = []
        if p < len(est):
            cands.append(est[p])
        if p > 0:
            cands.append(est[p - 1])
        sib = min(cands, key=lambda s: abs(s["captured_at"] - f["captured_at"]))
        f["status"] = "imputed"
        f["k1"], f["k2"] = sib["k1"], sib["k2"]     # borrow coeffs; keep own focal
        f["imputed_from"] = sib["id"]
    return frames
