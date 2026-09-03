#!/usr/bin/env python
"""
bow_chains.py — the SAME instrument, exposed at chain level.

Why: qc_archetype_images.bow_metrics aggregates to per-IMAGE numbers, but landscape imagery
yields a median of only ~7 usable edge chains per image. The per-image edge/center ratio is then
a ratio of medians of ~3 chains each = mostly noise, and the audit is underpowered: a gross
k1=0.18 barrel injected into real crops reads Wilcoxon p=0.098 at n=257 images.

Pooling chains across images (n_images x ~7) restores power. This module does NOT reinvent the
measurement: chain extraction below is bow_metrics' own loop, copied verbatim, returning the
intermediate per-chain arrays instead of the aggregates. `selftest_matches_instrument()` asserts
that re-aggregating these chains reproduces bow_metrics' certified outputs bit-for-bit, so the
pooled statistics are the certified instrument's, only aggregated at a level that has power.

Adds one clearly-labeled SECONDARY quantity the per-image version lacks: each chain's RADIAL
distance from the frame centre. Barrel/pincushion distortion is radial by construction; the
certified edge/center split is a vertical-band (x<W/3 | x>2W/3) proxy for it.
"""
import numpy as np

MIN_CHORD = 80.0    # identical to qc_archetype_images.MIN_CHORD


def bow_chains(pil518):
    """Per-chain measurements. Extraction identical to qc_archetype_images.bow_metrics.
    Returns dict of arrays: bow, chord, mid_x, mid_y, radius (normalized 0..~1)."""
    import cv2
    g = np.asarray(pil518.convert("L"), np.uint8)
    edges = cv2.Canny(g, 60, 160)
    n_lab, labels = cv2.connectedComponents((edges > 0).astype(np.uint8), connectivity=8)
    H, W = g.shape
    ys, xs = np.nonzero(labels)
    labs = labels[ys, xs]
    order = np.argsort(labs, kind="stable")
    ys, xs, labs = ys[order], xs[order], labs[order]
    bounds = np.searchsorted(labs, np.arange(1, n_lab + 1))
    bows, chords, mids, midys = [], [], [], []
    for i in range(1, n_lab):
        s, e = bounds[i - 1], bounds[i]
        if e - s < MIN_CHORD:
            continue
        pts = np.stack([xs[s:e], ys[s:e]], 1).astype(np.float64)
        mu = pts.mean(0)
        X = pts - mu
        cov = (X.T @ X) / len(X)
        evals, evecs = np.linalg.eigh(cov)
        lam2, lam1 = float(evals[0]), float(evals[1])
        if lam1 <= 0 or np.sqrt(max(lam2, 0) / lam1) > 0.25:
            continue
        major = evecs[:, 1]
        proj = X @ major
        p0 = pts[int(np.argmin(proj))]
        p1 = pts[int(np.argmax(proj))]
        d = p1 - p0
        chord = float(np.hypot(*d))
        if chord < MIN_CHORD:
            continue
        n = np.array([-d[1], d[0]]) / (chord + 1e-9)
        dev = np.abs((pts - p0) @ n)
        bows.append(float(dev.max()) / chord)
        chords.append(chord)
        mids.append(float(pts[:, 0].mean()))
        midys.append(float(pts[:, 1].mean()))
    bows = np.array(bows); chords = np.array(chords)
    mids = np.array(mids); midys = np.array(midys)
    if len(bows):
        rx = (mids - W / 2) / (W / 2)
        ry = (midys - H / 2) / (H / 2)
        radius = np.hypot(rx, ry)
    else:
        radius = np.array([])
    return dict(bow=bows, chord=chords, mid_x=mids, mid_y=midys, radius=radius, W=W)


def aggregate(ch):
    """Re-aggregate chains exactly as bow_metrics does (used to prove equivalence)."""
    bows, chords, mids, W = ch["bow"], ch["chord"], ch["mid_x"], ch["W"]
    if not len(bows):
        return dict(n_lines=0, bow_p50=np.nan, bow_p90=np.nan,
                    bow_edge_p50=np.nan, bow_center_p50=np.nan, bow_edge_ratio=np.nan)
    order = np.argsort(bows)
    cw = np.cumsum(chords[order]) / chords.sum()
    q = lambda p: float(bows[order][np.searchsorted(cw, p)])
    edge_m = (mids < W / 3) | (mids > 2 * W / 3)
    med = lambda m: float(np.median(bows[m])) if m.any() else np.nan
    be, bc = med(edge_m), med(~edge_m)
    return dict(n_lines=int(len(bows)), bow_p50=q(0.5), bow_p90=q(0.9),
                bow_edge_p50=be, bow_center_p50=bc,
                bow_edge_ratio=float((be + 1e-4) / (bc + 1e-4))
                if np.isfinite(be) and np.isfinite(bc) else np.nan)


def selftest_matches_instrument(images):
    """Assert re-aggregated chains == qc_archetype_images.bow_metrics on real images."""
    import sys
    sys.path.insert(0, "/home/jubooz/landscape_signatures/graph_pipeline")
    from qc_archetype_images import bow_metrics
    n = 0
    for im in images:
        a = bow_metrics(im)
        b = aggregate(bow_chains(im))
        for k in ("n_lines", "bow_p50", "bow_p90", "bow_edge_ratio"):
            x, y = a[k], b[k]
            if isinstance(x, float) and np.isnan(x) and np.isnan(y):
                continue
            assert abs(float(x) - float(y)) < 1e-9, f"MISMATCH {k}: instrument {x} vs chains {y}"
        n += 1
    print(f"bow_chains selftest PASS: re-aggregation reproduces bow_metrics on {n} real images")
    return True
