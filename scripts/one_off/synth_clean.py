#!/usr/bin/env python
"""Boundary-free synthetic residual surface for the Apple lens sweep.

WHY THIS EXISTS. The first-pass sweep pasted the face into a black canvas and pinned the render
window, so any lens perturbation that shrank/moved the face let the face/black BOUNDARY into
frame. Canny reads that boundary as a long curved chain, so 45/81 grid cells measured frame-edge
artifact rather than line bow — and because the production point is one of the few cells with no
leak, "the minimum sits at production" was partly circular. (It also explains the impossible
"pitch bows lines x35": a rigid rotation cannot bend a great circle under gnomonic projection;
it was pulling the boundary into view.)

THE FIX. Paint the scene over the WHOLE canvas instead of pasting a bounded face: for every
equirect pixel, invert the ASSUMED lens placement back to the TRUE ray angle and test great-circle
membership there. At assumed==true the map is the identity and lines render dead straight; at
assumed!=true the same affine angle error applies as in production — but the canvas is fully
painted, so there is no boundary and no leak. This isolates pure straightness over the full
parameter range.
"""
import os, sys, math, json
os.environ.setdefault("OMP_NUM_THREADS", "2"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import numpy as np, pandas as pd
from PIL import Image
sys.path.insert(0, "/home/jubooz/landscape_signatures/scripts/archive_ingestion")
sys.path.insert(0, "/home/jubooz/landscape_signatures/graph_pipeline")
from reproject_fix import equi_to_pers
from qc_archetype_images import bow_metrics
from apple_lens_sweep import production_fov, REAL_RIGS, OUT_SIZE
EW, EH = 4096, 2048


def _pencil(fov_s, fov_h, cy, n_lines, seed):
    """Non-crossing great-circle pencil in the TRUE frame (see apple_lens_sweep.synth_face)."""
    rng = np.random.default_rng(seed)
    c_th = (math.pi / 2) - cy
    c = np.array([math.sin(c_th) * math.cos(math.pi), math.sin(c_th) * math.sin(math.pi),
                  math.cos(c_th)])
    b1 = np.cross(c, [0, 0, 1.0]); b1 /= np.linalg.norm(b1)
    b2 = np.cross(c, b1); b2 /= np.linalg.norm(b2)
    psi = rng.uniform(0, 2 * math.pi); beta = math.radians(75.0)
    d = math.cos(beta) * c + math.sin(beta) * (math.cos(psi) * b1 + math.sin(psi) * b2)
    d /= np.linalg.norm(d)
    u = np.cross(d, c)
    if np.linalg.norm(u) < 1e-6:
        u = np.cross(d, [0, 0, 1.0])
    u /= np.linalg.norm(u); w = np.cross(d, u); w /= np.linalg.norm(w)
    cu, cw = float(c @ u), float(c @ w); A = math.hypot(cu, cw); a0 = math.atan2(cw, cu)
    ns = []
    for t in np.linspace(-0.30, 0.30, n_lines):
        if abs(t) > A:
            continue
        a = a0 + math.acos(max(-1.0, min(1.0, t / A)))
        n = math.cos(a) * u + math.sin(a) * w
        ns.append(n / np.linalg.norm(n))
    return np.array(ns)


def render_clean(true_p, asm_p, out_fov, seed, n_lines=13, bg=245, fg=25):
    fs_t, fh_t, cy_t = true_p
    fs_a, fh_a, cy_a = asm_p
    ns = _pencil(fs_t, fh_t, cy_t, n_lines, seed)
    half_w = 1.5 / (OUT_SIZE / math.radians(out_fov))
    canvas = np.full((EH, EW), bg, np.uint8)
    # only the render window needs painting (yaw=0 looks at phi=pi, theta=pi/2)
    wrad = math.radians(out_fov)
    x0 = int((math.pi - wrad) * (EH / math.pi)); x1 = int((math.pi + wrad) * (EH / math.pi))
    y0 = int((math.pi / 2 - wrad) * (EH / math.pi)); y1 = int((math.pi / 2 + wrad) * (EH / math.pi))
    X = np.arange(x0, x1); Y = np.arange(y0, y1)
    phi_a = X * (math.pi / EH); theta_a = Y * (math.pi / EH)
    # invert the ASSUMED placement -> TRUE ray angle (identity when assumed == true)
    ps_a = math.pi - fs_a / 2; ps_t = math.pi - fs_t / 2
    ts_a = (math.pi / 2) - fh_a / 2 - cy_a; ts_t = (math.pi / 2) - fh_t / 2 - cy_t
    phi_t = ps_t + ((phi_a - ps_a) / fs_a) * fs_t
    theta_t = ts_t + ((theta_a - ts_a) / fh_a) * fh_t
    PH, TH = np.meshgrid(phi_t.astype(np.float32), theta_t.astype(np.float32))
    v = np.stack([np.sin(TH) * np.cos(PH), np.sin(TH) * np.sin(PH), np.cos(TH)], -1)
    sub = np.full(PH.shape, bg, np.uint8)
    for n in ns:
        sub[np.abs(v @ n.astype(np.float32)) < half_w] = fg
    canvas[y0:y1, x0:x1] = sub
    return equi_to_pers(Image.fromarray(np.stack([canvas] * 3, -1)), 0.0, out_fov)


def _cell(args):
    rig, true_p, sd, dcys, sfovs = args
    out_fov = production_fov(*true_p)
    fs, fh, cy = true_p
    rows = []
    for d in dcys:
        for s in sfovs:
            m = bow_metrics(render_clean(true_p, (fs * s, fh * s, cy + d), out_fov, sd))
            m.update(dict(rig=rig, seed=sd, d_cy=round(float(d), 4), s_fov=round(float(s), 4)))
            rows.append(m)
    return rows


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    dcys = np.round(np.linspace(-0.15, 0.15, 9), 4)
    sfovs = np.round(np.linspace(0.85, 1.05, 9), 4)
    # identity check: assumed == true must render dead straight
    for rig, p in REAL_RIGS.items():
        m = bow_metrics(render_clean(p, p, production_fov(*p), 0))
        print(f"identity {rig}: n_lines={m['n_lines']} bow_p50={m['bow_p50']:.5f} "
              f"bow_p90={m['bow_p90']:.5f}", flush=True)
        assert m["n_lines"] >= 6 and m["bow_p50"] < 0.008, f"clean scene broken for {rig}: {m}"
    jobs = [(rig, p, sd, dcys, sfovs) for rig, p in REAL_RIGS.items() for sd in range(4)]
    rows = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for r in ex.map(_cell, jobs):
            rows.extend(r)
    df = pd.DataFrame(rows)
    out = "/home/jubooz/landscape_signatures/graph_pipeline/outputs/qc/_apple_lens_sweep_cache/synth_clean.parquet"
    df.to_parquet(out, index=False)
    print("wrote", out, len(df), "rows", flush=True)
