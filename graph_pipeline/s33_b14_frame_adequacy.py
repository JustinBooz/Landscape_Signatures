#!/usr/bin/env python
"""s33_b14_frame_adequacy — B14: is the discovered global axis frame locally
adequate everywhere, and do chart transitions compose consistently?
(prereg: v2/axis_discovery_prereg.md §B14, registered 2026-08-24.)

Instrument (i): per-place adequacy skill — matched-n split-half evaluation of
variance captured by the GLOBAL frame vs the place's own LOCAL frame vs a
RANDOM-frame baseline (adequacy_skill = (Vg-Vr)/(Vl-Vr)).
Instrument (ii): chart holonomy — spanning-tree gauge fixing + fundamental-
cycle chord residuals (arXiv:2601.21653, 2603.00824) vs a split-half
frame-jitter ceiling scaled by sqrt(cycle length).
Battery-first; `derive` REFUSES without the sha-pinned marker.
NOTE (registered): local-frame extraction uses plain top-r SVD of the fit
half — Ledoit-Wolf shrinkage toward identity rescales eigenvalues but leaves
eigenVECTORS unchanged, and only the frame is consumed; the split-half
evaluation carries the small-n bias correction.
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

BATTERY_DIR = os.path.join(HERE, "outputs_synthetic", "b14_battery")
MARKER = os.path.join(BATTERY_DIR, "B14_BATTERY_CERTIFIED.marker")
N_MATCH = 256          # registered matched-n ladder rung
R_FRAME = 30           # the discovered K
N_RAND = 8             # random-frame baseline seeds
R_HOL_COS = 0.9        # holonomy runs at the MEASURED reliable rank: the
                       # largest r whose within-cell split-half top-r SPANS
                       # agree at median min-principal-cos >= this bar.
                       # (Battery-forced three times: full-rank readout
                       # drowns in weak-direction noise; a FIXED sub-rank is
                       # either noise-contaminated or signal-blind depending
                       # on the data's own estimation SNR. Span-level
                       # selection is ordering-robust — s32 Amendment 4.)


def log(m):
    print(f"[s33] {m}", flush=True)


# ---------------------------------------------------------------------------
# Instrument (i): adequacy skill
# ---------------------------------------------------------------------------
def top_frame(X, r):
    """Top-r right-singular frame of the centered rows (see module NOTE)."""
    Xc = X - X.mean(0)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Vt[:r].T                                   # (D, r)


def var_captured(Xc, Q):
    """Fraction of centered rows' variance captured by orthonormal frame Q."""
    tot = float((Xc ** 2).sum())
    if tot <= 0:
        return 0.0
    return float(((Xc @ Q) ** 2).sum()) / tot


def cell_adequacy(X, Qg, rng, r=R_FRAME, n_match=N_MATCH):
    """One cell: matched-n split-half adequacy skill + principal angles.
    Returns None if the cell lacks 2*n_match rows."""
    if len(X) < 2 * n_match:
        return None
    idx = rng.permutation(len(X))[:2 * n_match]
    A, B = X[idx[:n_match]], X[idx[n_match:]]
    Ql = top_frame(A, r)                              # local frame (fit half)
    Bc = B - B.mean(0)                                # eval half
    D = X.shape[1]
    frames = Qg if isinstance(Qg, dict) else {"glob": Qg}
    vl = var_captured(Bc, Ql)
    vr = float(np.mean([var_captured(
        Bc, np.linalg.qr(rng.standard_normal((D, r)))[0]) for _ in range(N_RAND)]))
    out = {"v_loc": vl, "v_rand": vr,
           "Q_A": Ql, "Q_B": top_frame(B, r)}
    for name, Q in frames.items():
        vg = var_captured(Bc, Q)
        skill = (vg - vr) / (vl - vr) if vl > vr else float("nan")
        sv = np.linalg.svd(Q.T @ Ql, compute_uv=False)
        suf = "" if name == "glob" else f"_{name}"
        out[f"skill{suf}"] = float(skill)
        out[f"v_glob{suf}"] = vg
        out[f"prin_cos_min{suf}"] = float(sv.min())
        out[f"prin_cos_med{suf}"] = float(np.median(sv))
    return out


# ---------------------------------------------------------------------------
# Instrument (ii): spanning-tree gauge + chord holonomy
# ---------------------------------------------------------------------------
def _procrustes_rot(Qi, Qj):
    U, _, Vt = np.linalg.svd(Qi.T @ Qj)
    return U @ Vt                                      # rotation r x r


def reliable_rank(fa, fb, bar=R_HOL_COS, r_max=None):
    """Largest r such that the median (over charts) of the SMALLEST principal
    cosine between the two halves' top-r spans is >= bar. Span-level, so
    near-tied ordering swaps cannot fail it; floor 2."""
    keys = list(fa)
    r_max = r_max or fa[keys[0]].shape[1]
    best = 2
    for r in range(2, r_max + 1):
        cos_r = []
        for c in keys:
            sv = np.linalg.svd(fa[c][:, :r].T @ fb[c][:, :r],
                               compute_uv=False)
            cos_r.append(sv.min())
        if float(np.median(cos_r)) >= bar:
            best = r
        else:
            break
    return best


def _procrustes_rot(Qi, Qj):
    U, _, Vt = np.linalg.svd(Qi.T @ Qj)
    return U @ Vt                                      # rotation r x r


def build_charts(cells, halves):
    """Overlapping 2x2-cell charts (stride 1). Returns chart member map,
    per-chart split-half frames (PCA of the members' half-rows), and rook
    adjacency (charts sharing 2 cells). WHY OVERLAPPING: transitions between
    DISJOINT charts defined by frame-pair Procrustes telescope to identity
    around every cycle — the residual is vacuously zero for ANY field
    (battery-caught). Holonomy only exists for alignments estimated on chart
    OVERLAPS (arXiv:2601.21653's neighborhood-alignment step)."""
    keys = set(cells)
    charts = {}
    for (x, y) in keys:
        mem = [(x + dx, y + dy) for dx in (0, 1) for dy in (0, 1)]
        if all(m in keys for m in mem):
            charts[(x, y)] = mem
    fa, fb = {}, {}
    for c, mem in charts.items():
        A = np.concatenate([cells[m][halves[m]] for m in mem], 0)
        B = np.concatenate([cells[m][~halves[m]] for m in mem], 0)
        fa[c] = top_frame(A, R_FRAME)
        fb[c] = top_frame(B, R_FRAME)
    adj = {}
    for (x, y) in charts:
        adj[(x, y)] = {n for n in [(x + 1, y), (x - 1, y), (x, y + 1),
                                   (x, y - 1)] if n in charts}
    return charts, fa, fb, adj


def _overlap_transition(cells, halves, charts, ci, cj, Qi, Qj, use_a):
    shared = [m for m in charts[ci] if m in charts[cj]]
    S = np.concatenate([cells[m][halves[m] if use_a else ~halves[m]]
                        for m in shared], 0)
    S = S - S.mean(0)
    return _procrustes_rot(S @ Qi, S @ Qj)


def holonomy(cells, halves, charts, fa, fb, adj, r_hol):
    """Spanning-tree gauge + fundamental-cycle chord residuals over the
    overlapping-chart graph; transitions aligned ON THE OVERLAP rows.
    Ceiling per chord = quadrature sum of per-edge A/B transition
    disagreement along its fundamental cycle."""
    keys = list(charts)
    pos = {c: i for i, c in enumerate(keys)}
    fah = {c: q[:, :r_hol] for c, q in fa.items()}
    fbh = {c: q[:, :r_hol] for c, q in fb.items()}
    # per-chart sign convention map A<->B (PCA column signs are arbitrary per
    # fit; without this the ceiling measures random sign flips at ~2 per flip
    # — battery-caught: flat-field "noise" 3.46 was almost entirely signs)
    sgn = {c: np.sign(np.diag(fah[c].T @ fbh[c])) for c in charts}
    edge_T, edge_noise = {}, {}

    def _edge(i, j):
        k = (i, j) if pos[i] < pos[j] else (j, i)
        if k not in edge_T:
            Ta = _overlap_transition(cells, halves, charts, k[0], k[1],
                                     fah[k[0]], fah[k[1]], True)
            Tb = _overlap_transition(cells, halves, charts, k[0], k[1],
                                     fbh[k[0]], fbh[k[1]], False)
            Tb = (sgn[k[0]][:, None] * Tb) * sgn[k[1]][None, :]
            edge_T[k] = Ta
            edge_noise[k] = float(np.linalg.norm(Ta - Tb))
        return edge_T[k] if (i, j) == k else edge_T[k].T

    G, parent, depth = {}, {}, {}
    chords, visited = [], set()
    for root in keys:
        if root in visited:
            continue
        G[root] = np.eye(r_hol)
        depth[root] = 0
        visited.add(root)
        queue = [root]
        while queue:
            i = queue.pop(0)
            for j in adj.get(i, ()):
                if j not in visited:
                    G[j] = G[i] @ _edge(i, j)
                    parent[j] = i
                    depth[j] = depth[i] + 1
                    visited.add(j)
                    queue.append(j)
                elif pos[j] > pos[i] and parent.get(i) != j:
                    chords.append((i, j))

    def _cycle_edges(i, j):
        ai, aj = [i], [j]
        u, v = i, j
        while depth[u] > depth[v]:
            u = parent[u]; ai.append(u)
        while depth[v] > depth[u]:
            v = parent[v]; aj.append(v)
        while u != v:
            u = parent[u]; ai.append(u)
            v = parent[v]; aj.append(v)
        edges = [(ai[t], ai[t + 1]) for t in range(len(ai) - 1)]
        edges += [(aj[t], aj[t + 1]) for t in range(len(aj) - 1)]
        edges.append((i, j))
        return edges

    resid = []
    for i, j in chords:
        Rp = G[i] @ _edge(i, j) @ G[j].T
        h = float(np.linalg.norm(Rp - np.eye(r_hol)))
        ce = _cycle_edges(i, j)
        ceil = float(np.sqrt(sum(
            edge_noise[(a, b) if pos[a] < pos[b] else (b, a)] ** 2
            for a, b in ce if ((a, b) if pos[a] < pos[b] else (b, a))
            in edge_noise or _edge(a, b) is not None)))
        resid.append({"i": str(i), "j": str(j), "cycle_len": len(ce),
                      "residual": h, "ceiling": ceil})
    return resid


# ---------------------------------------------------------------------------
# Battery
# ---------------------------------------------------------------------------
def _grid_adjacency(g):
    adj = {}
    for x in range(g):
        for y in range(g):
            s = set()
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == dy == 0:
                        continue
                    if 0 <= x + dx < g and 0 <= y + dy < g:
                        s.add((x + dx, y + dy))
            adj[(x, y)] = s
    return adj


def gen_field(g=8, n_cell=512, D=256, r=R_FRAME, rot_x=0.0, rot_y=0.0,
              twist_x=0.0, twist_y=0.0, seed=0):
    """Planted latent field over a g x g grid inside a 2r-dim envelope.
    rot_x rotates ALL r latent directions into the disjoint spare block as a
    function of x (full-rank inadequacy — a partial-rank rotation inside a
    coverable envelope was battery-rejected); rot_y rotates a SHIFTED plane
    pairing as a function of y, NON-commuting with the x-rotation (fixed-
    plane rotation is a flat connection with zero holonomy by construction —
    battery-forced amendment)."""
    rng = np.random.default_rng(seed)
    A0 = np.linalg.qr(rng.standard_normal((D, D)))[0]
    env = A0[:, :2 * r]                                # D x 2r envelope
    scales = 1.0 / np.sqrt(np.arange(1, r + 1))

    def _rot(theta, shift):
        R = np.eye(2 * r)
        for i in range(r):
            j = r + (i + shift) % r
            c, sn = np.cos(theta), np.sin(theta)
            Ri = np.eye(2 * r)
            Ri[i, i] = c; Ri[j, j] = c; Ri[i, j] = -sn; Ri[j, i] = sn
            R = R @ Ri
        return R

    def _twist(theta, offset):
        """IN-SPAN twist: rotate latent planes (offset, offset+1),
        (offset+2, offset+3), ... inside the first r coords. The span is
        UNCHANGED (adequacy blind to it); offset 0 vs 1 plane sets share
        indices, hence non-commuting -> genuine curvature. (Battery-forced:
        out-of-span rotation into private spare partners produces ZERO
        in-span transition signal — chart holonomy can only see in-span
        twist, which is exactly what it is FOR.)"""
        R = np.eye(2 * r)
        for a in range(offset, r - 1, 2):
            b = a + 1
            c, sn = np.cos(theta), np.sin(theta)
            Ri = np.eye(2 * r)
            Ri[a, a] = c; Ri[b, b] = c; Ri[a, b] = -sn; Ri[b, a] = sn
            R = R @ Ri
        return R

    cells = {}
    mid = (g - 1) / 2.0
    for x in range(g):
        for y in range(g):
            # anchored ramp: left half unrotated (anchors the pooled frame),
            # right half ramps 0 -> rot_x; y likewise for rot_y
            tx = rot_x * max(0.0, x - mid) / mid
            ty = rot_y * max(0.0, y - mid) / mid
            wx = twist_x * x / max(g - 1, 1)
            wy = twist_y * y / max(g - 1, 1)
            R = _rot(tx, 0) @ _rot(ty, 7) @ _twist(wx, 0) @ _twist(wy, 1)
            M = env @ R[:, :r]
            L = rng.standard_normal((n_cell, r)) * scales
            X = L @ M.T + 0.10 * rng.standard_normal((n_cell, D))
            cells[(x, y)] = X.astype(np.float32)
    return cells


def _run_field(cells, seed=0):
    """Both instruments over a cell dict. Global frame = pooled top-r (the
    battery stand-in for the discovered axes). Halves are split ONCE per
    cell and shared by both instruments."""
    rng = np.random.default_rng(seed)
    halves = {c: rng.permutation(len(X)) < len(X) // 2
              for c, X in cells.items()}
    pooled = np.concatenate([v[:64] for v in cells.values()], 0)
    Qg = top_frame(pooled, R_FRAME)
    res = {}
    for c, X in cells.items():
        r = cell_adequacy(X, Qg, rng)
        if r is None:
            continue
        r.pop("Q_A"); r.pop("Q_B")
        res[c] = r
    charts, fa, fb, adj = build_charts(cells, halves)
    r_hol = reliable_rank(fa, fb)
    chords = holonomy(cells, halves, charts, fa, fb, adj, r_hol)
    return res, chords, r_hol


def run_battery():
    os.makedirs(BATTERY_DIR, exist_ok=True)
    out = {}
    # Arm 1 — globally linear: skill ~1, chords within ceiling
    cells = gen_field(seed=0)
    res, chords, rh1 = _run_field(cells, seed=0)
    sk = np.array([r["skill"] for r in res.values()])
    over = [c for c in chords if c["residual"] > 2 * c["ceiling"]]
    out["arm1"] = {"skill_median": float(np.median(sk)),
                   "chords_over_2x_ceiling": len(over), "n_chords": len(chords),
                   "r_hol": rh1}
    # Arm 2a — adequacy: full-rank rotation along x (180 deg across the map,
    # fully disjoint extremes;
    # pooled frame sits mid-rotation, so skill declines with |x - mid|)
    cells2 = gen_field(rot_x=np.pi / 2, seed=1)
    res2, _, _ = _run_field(cells2, seed=1)
    g2 = int(np.sqrt(len(cells2))); mid2 = (g2 - 1) / 2.0
    th = np.array([max(0.0, c[0] - mid2) / mid2 for c in res2])
    sk2 = np.array([res2[c]["skill"] for c in res2])
    corr2 = float(np.corrcoef(th, sk2)[0, 1])
    out["arm2a"] = {"skill_min": float(np.nanmin(sk2)),
                    "skill_theta_corr": corr2}
    # Arm 2b — holonomy as an ORDERING-certified diagnostic: at feasible
    # per-place n the propagated noise ceiling EXCEEDS the statistic's
    # algebraic maximum (2*sqrt(r_hol) at rank r_hol), so an absolute
    # fire-gate is unsatisfiable — a measured limitation, recorded as such.
    # Certified property: the diagnostic must ORDER a flat vs a strongly
    # curved (non-commuting in-span twist) field; the measured floor ships
    # with every real-data readout.
    cells2b = gen_field(twist_x=2 * np.pi, twist_y=2 * np.pi, seed=3)
    _, chords2b, rh2b = _run_field(cells2b, seed=3)
    cells_fl = gen_field(seed=3)
    _, chords_fl, _ = _run_field(cells_fl, seed=3)
    med_resid = float(np.median([c["residual"] for c in chords2b]))
    med_flat = float(np.median([c["residual"] for c in chords_fl]))
    med_ceil = float(np.median([c["ceiling"] for c in chords2b]))
    out["arm2b"] = {"chord_median_residual": med_resid,
                    "chord_median_residual_flat": med_flat,
                    "ordering_ratio": med_resid / max(med_flat, 1e-9),
                    "chord_median_ceiling_floor": med_ceil, "r_hol": rh2b}
    # Arm 3 — arm-2a data, cell positions permuted: no spatial structure
    rng = np.random.default_rng(9)
    keys = list(cells2)
    perm = rng.permutation(len(keys))
    cells3 = {keys[i]: cells2[keys[perm[i]]] for i in range(len(keys))}
    res3, _, _ = _run_field(cells3, seed=2)
    g3 = int(np.sqrt(len(cells3))); mid3 = (g3 - 1) / 2.0
    th3 = np.array([max(0.0, c[0] - mid3) / mid3 for c in res3])
    sk3 = np.array([res3[c]["skill"] for c in res3])
    out["arm3"] = {"skill_theta_corr": float(np.corrcoef(th3, sk3)[0, 1])}
    gates = {
        "arm1_skill": out["arm1"]["skill_median"] >= 0.9,
        "arm1_holonomy_quiet": out["arm1"]["chords_over_2x_ceiling"]
        <= max(1, out["arm1"]["n_chords"] // 20),
        "arm2a_skill_degrades": (out["arm2a"]["skill_min"] < 0.7
                                 and out["arm2a"]["skill_theta_corr"] < -0.5),
        "arm2b_orders_fields": out["arm2b"]["ordering_ratio"] >= 1.5,
        "arm3_no_spatial_structure": abs(out["arm3"]["skill_theta_corr"])
        < 2.58 / np.sqrt(max(len(res3) - 1, 1)),
    }
    out["gates"] = gates
    out["verdict"] = "PASS" if all(gates.values()) else "FAIL"
    for gname, v in gates.items():
        log(f"gate {gname}: {'PASS' if v else 'FAIL'}")
    log(f"battery verdict: {out['verdict']} (arm1 skill "
        f"{out['arm1']['skill_median']:.3f}, arm2a min {out['arm2a']['skill_min']:.3f} "
        f"corr {out['arm2a']['skill_theta_corr']:.2f}, arm2b ordering "
        f"{out['arm2b']['ordering_ratio']:.2f} (floor "
        f"{out['arm2b']['chord_median_ceiling_floor']:.2f}), arm3 corr "
        f"{out['arm3']['skill_theta_corr']:.2f})")
    with open(os.path.join(BATTERY_DIR, "battery_report.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)
    if out["verdict"] == "PASS":
        sha = hashlib.sha1(open(__file__, "rb").read()).hexdigest()
        with open(MARKER, "w") as f:
            json.dump({"verdict": "PASS", "module_sha1": sha}, f)
        log(f"marker written: {MARKER}")
    elif os.path.exists(MARKER):
        os.remove(MARKER)
    return 0 if out["verdict"] == "PASS" else 1


def marker_valid():
    if not os.path.exists(MARKER):
        return False
    rec = json.load(open(MARKER))
    return rec.get("module_sha1") == hashlib.sha1(
        open(__file__, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["battery", "derive"])
    a = ap.parse_args()
    if a.cmd == "battery":
        return run_battery()
    if not marker_valid():
        log("REFUSED: no valid B14_BATTERY_CERTIFIED.marker — run battery")
        return 1
    return run_derive()


def run_derive():
    """Real B14: the 1M shared derivation corpus, 7B view, 5 km cells;
    global frame = the 30 discovered axes (orthonormalized — the SPAN is the
    object; MCCA axes are unit-norm, not mutually orthogonal)."""
    sys.path.insert(0, os.path.join(HERE, "interrogation"))
    from interrogation import io as iio
    ax_dir = os.path.join(iio.out_dir("7b_v2"), "axis_discovery")
    out = os.path.join(iio.out_dir("7b_v2"), "b14")
    os.makedirs(out, exist_ok=True)
    rows = np.load(os.path.join(ax_dir, "sample_rows_anchor.npy"))
    rep_ax = json.load(open(os.path.join(ax_dir, "discovery_report.json")))
    K = int(rep_ax["K"])
    axes = np.load(os.path.join(ax_dir, "axes_7b_v2.npy"))[:, :K]
    Qg, _ = np.linalg.qr(axes.astype(np.float64))
    xy = iio.lv95("7b_v2")[rows]
    bx = np.floor(xy[:, 0] / 5000).astype(np.int64)
    by = np.floor(xy[:, 1] / 5000).astype(np.int64)
    keys = {}
    for t, (a, b) in enumerate(zip(bx, by)):
        keys.setdefault((int(a), int(b)), []).append(t)
    cells_idx = {c: np.asarray(v) for c, v in keys.items()
                 if len(v) >= 2 * N_MATCH}
    log(f"{len(cells_idx)}/{len(keys)} 5 km cells with >= {2*N_MATCH} rows "
        f"({sum(len(v) for v in cells_idx.values()):,} rows used)")
    rng = np.random.default_rng(20260824)
    cells = {}
    for c, v in cells_idx.items():
        take = v if len(v) <= 4 * N_MATCH else rng.choice(
            v, size=4 * N_MATCH, replace=False)
        srt = np.sort(rows[take])
        cells[c] = iio.load_rows("7b_v2", srt)
    log("cell rows loaded")
    halves = {c: rng.permutation(len(X)) < len(X) // 2
              for c, X in cells.items()}
    # pooled variance-optimal top-30 reference (B14 Amendment 2 — reported
    # decomposition: agreement-frame vs ANY-global-frame inadequacy)
    pooled = np.concatenate([X[:64] for X in cells.values()], 0)
    Qp = top_frame(pooled, K)
    frames = {"glob": Qg, "pca30": Qp.astype(np.float64)}
    res = {}
    for c, X in cells.items():
        r = cell_adequacy(X, frames, rng)
        if r is None:
            continue
        r.pop("Q_A"); r.pop("Q_B")
        res[c] = r
    sk = np.array([r["skill"] for r in res.values()])
    skp = np.array([r["skill_pca30"] for r in res.values()])
    log(f"adequacy: n_cells={len(res)} skill median {np.median(sk):.3f} "
        f"q10 {np.quantile(sk, .1):.3f} q90 {np.quantile(sk, .9):.3f} "
        f"min {sk.min():.3f} | pca30 reference median {np.median(skp):.3f} "
        f"q10 {np.quantile(skp, .1):.3f} q90 {np.quantile(skp, .9):.3f}")
    charts, fa, fb, adj = build_charts(cells, halves)
    r_hol = reliable_rank(fa, fb)
    chords = holonomy(cells, halves, charts, fa, fb, adj, r_hol)
    resid = np.array([c["residual"] for c in chords]) if chords else np.array([0.0])
    ceil = np.array([c["ceiling"] for c in chords]) if chords else np.array([0.0])
    log(f"holonomy: {len(charts)} charts, {len(chords)} chords, r_hol={r_hol}, "
        f"median residual {np.median(resid):.3f} vs floor {np.median(ceil):.3f}")
    import pandas as pd
    df = pd.DataFrame([{"bx": c[0], "by": c[1],
                        "easting": c[0] * 5000 + 2500,
                        "northing": c[1] * 5000 + 2500,
                        "n_rows": len(cells_idx[c]), **r}
                       for c, r in res.items()])
    df.to_parquet(os.path.join(out, "b14_adequacy.parquet"), index=False)
    rep = {"K": K, "n_cells": len(res), "n_match": N_MATCH,
           "skill_median": float(np.median(sk)),
           "skill_q10": float(np.quantile(sk, .1)),
           "skill_q90": float(np.quantile(sk, .9)),
           "skill_min": float(sk.min()),
           "frac_below_0_7": float((sk < 0.7).mean()),
           "pca30_reference": {"median": float(np.median(skp)),
                               "q10": float(np.quantile(skp, .1)),
                               "q90": float(np.quantile(skp, .9))},
           "holonomy": {"n_charts": len(charts), "n_chords": len(chords),
                        "r_hol": int(r_hol),
                        "median_residual": float(np.median(resid)),
                        "median_floor": float(np.median(ceil)),
                        "interpretation": "ordering-certified diagnostic; "
                        "absolute verdicts not licensed at this n (B14 "
                        "Amendment 1 item 5)"},
           "marker_sha1": json.load(open(MARKER))["module_sha1"],
           "chords": chords}
    with open(os.path.join(out, "b14_report.json"), "w") as f:
        json.dump(rep, f, indent=1, default=float)
    log(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
