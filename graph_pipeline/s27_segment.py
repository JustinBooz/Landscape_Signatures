#!/usr/bin/env python
"""s27_segment — region discovery from the certified transition fields.

Registered design (GEOMETRY_COMPLETION_PLAN §4.1; prereg
config/s27_region_discovery_preregistration.yaml). Consumes, per backbone:
  variety_field_sites.parquet        (G1 field: matched-n variety + rotation)
  variety_field_transitions.parquet  (certified contrast magnitudes + orientations)
  variety_field_splithalf.parquet    (disjoint-half re-measurements, R_dim CV)

Three variants (user decision D2): R_dim (complexity contrast), R_grad
(character contrast), R_joint (joint z-field). For each: marker-controlled
priority-flood watershed on the edge field (primary route), agglomerative
merge over the basin graph -> FULL merge hierarchy; the primary level is fixed
by the pre-registered rule — the COARSEST level at which every surviving
boundary's contrast exceeds 1.5x the estimator noise floor measured along that
boundary (the per-site balanced-split null medians; for R_dim additionally
cross-validated against the disjoint-half field). Morphology null: smooth
Gaussian fields matched to the observed field's variogram, same lattice —
distinguishes localized-break exceedance (thin, elongated) from smooth-ramp
exceedance (blobby). Zero regions / one region is a pre-accepted outcome.

Certification (certify subcommand, house pattern): planted step -> exactly two
regions at the planted line; equal-amplitude ramp -> ONE region (the defect
arm); constant -> one region; step+ramp -> break localized. Marker
DIMREGION_SEGMENT_CERTIFIED.marker pins the code sha1; `segment` refuses
without it. Nuisance attribution of discovered boundaries (coverage, capture
composition, season, heading) is REQUIRED before any boundary is advanced as a
finding and is the registered next stage — regions may size the caption budget
meanwhile (D2 budget rule uses the finest common refinement).

CPU-only; the lattice is ~10k sites.
"""
import argparse
import hashlib
import heapq
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402

MARKER = os.path.join(config.BASE_DIR, "DIMREGION_SEGMENT_CERTIFIED.marker")
NOISE_MULT = 1.5          # registered boundary floor: contrast >= 1.5x noise floor
MORPH_SIMS = 200
EXCEED_PCT = 90.0         # exceedance set = top 10% of the edge field
SEED = 20260813


def log(m):
    print(f"[s27seg] {m}", flush=True)


def _code_sha1():
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha1(f.read()).hexdigest()


# --------------------------------------------------------------------------
# core segmentation on a site lattice
# --------------------------------------------------------------------------
def _neighbors(pos):
    """8-adjacency among existing sites. pos: dict (gx,gy)->idx."""
    nbr = [[] for _ in range(len(pos))]
    for (gx, gy), i in pos.items():
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                j = pos.get((gx + dx, gy + dy))
                if j is not None:
                    nbr[i].append(j)
    return nbr


def smooth(v, nbr, rounds=1):
    """8-neighborhood mean smoothing — used ONLY to form watershed basins
    (ranking device); boundary certification always tests RAW content. At
    moderate contrast (~3x noise) unsmoothed per-pair edges drown in noise and
    basins never align with true boundaries (battery arm step_moderate)."""
    out = np.asarray(v, np.float64).copy()
    for _ in range(rounds):
        acc = out.copy()
        cnt = np.ones(len(out))
        for i in range(len(out)):
            for j in nbr[i]:
                acc[i] += out[j]
                cnt[i] += 1
        out = acc / cnt
    return out


def watershed(edge, nbr, marker_pct=25.0):
    """Marker-controlled priority flood. Markers = connected components of the
    calm quartile; flood order = ascending edge strength. Returns labels."""
    n = len(edge)
    thr = np.percentile(edge, marker_pct)
    lab = np.full(n, -1, np.int32)
    nxt = 0
    for s in np.argsort(edge):
        if edge[s] > thr or lab[s] >= 0:
            continue
        stack = [s]
        lab[s] = nxt
        while stack:
            u = stack.pop()
            for v in nbr[u]:
                if lab[v] < 0 and edge[v] <= thr:
                    lab[v] = nxt
                    stack.append(v)
        nxt += 1
    heap = []
    for i in range(n):
        if lab[i] >= 0:
            for j in nbr[i]:
                if lab[j] < 0:
                    heapq.heappush(heap, (edge[j], j, i))
    while heap:
        _, j, src = heapq.heappop(heap)
        if lab[j] >= 0:
            continue
        lab[j] = lab[src]
        for k in nbr[j]:
            if lab[k] < 0:
                heapq.heappush(heap, (edge[k], k, j))
    return lab, nxt


def merge_hierarchy(lab, n_regions, edge, nbr):
    """Agglomerate basins by ascending boundary contrast (mean edge value on the
    shared boundary). Returns merge list [(contrast, a, b)] and a function to
    cut the tree at any step."""
    bnd = {}
    for i in range(len(lab)):
        for j in nbr[i]:
            a, b = lab[i], lab[j]
            if a < b:
                bnd.setdefault((a, b), []).append(max(edge[i], edge[j]))
    parent = list(range(n_regions))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    merges = []
    pairs = sorted(((float(np.mean(v)), a, b) for (a, b), v in bnd.items()))
    # iterative: after each merge, boundaries between merged groups combine;
    # process ascending — a classic single-linkage over the region graph
    for c, a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
            merges.append((c, a, b))
    return merges


def cut_labels(lab, n_regions, merges, k_step):
    """Labels after applying the first k_step merges."""
    parent = list(range(n_regions))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for c, a, b in merges[:k_step]:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    m = {r: i for i, r in enumerate(sorted({find(r) for r in range(n_regions)}))}
    return np.array([m[find(l)] for l in lab], np.int32)


MIN_BOUNDARY_PAIRS = 8    # registered: shorter boundaries cannot be certified


def boundary_floor_ok(labels, pairdiff, noise, nbr, mult=NOISE_MULT):
    """Every boundary between adjacent distinct regions must (a) have at least
    MIN_BOUNDARY_PAIRS supporting site pairs and (b) carry mean content
    difference >= mult * noise floor + one standard error. `pairdiff(i, j)`
    returns the CONTENT difference for an adjacent site pair (scalar-field
    |delta| for R_dim; embedding-mean distance for R_grad; ratio-combined for
    R_joint) — the 2026-08-13 rewiring: content, never edge strength. `noise`
    is per-site, from the matched split-half repeatability scaled to full n
    (not the inflated half-sample statistic of the first cut). A site-pair
    difference of two independent measurements carries sqrt(2)x site noise."""
    def band(i):
        """i plus its same-label neighbors — the 1-deep region-side band.
        Band contrast survives a meandering boundary (single site pairs
        dilute: battery step_moderate, 2026-08-13) yet stays local enough
        that a ramp's cross-boundary contrast remains ~the local slope."""
        return [i] + [j for j in nbr[i] if labels[j] == labels[i]]

    acc = {}
    for i in range(len(labels)):
        for j in nbr[i]:
            a, b = labels[i], labels[j]
            if a < b:
                acc.setdefault((a, b), [[], []])
                acc[(a, b)][0].append(pairdiff(band(i), band(j)))
                acc[(a, b)][1].append(np.sqrt(2.0) * 0.5 * (noise[i] + noise[j]))
    if not acc:
        return True, {}
    detail = {}
    ok = True
    for (a, b), (d, nz) in acc.items():
        n = len(d)
        md, sd = float(np.mean(d)), float(np.std(d))
        bar = mult * float(np.nanmean(nz)) + sd / np.sqrt(max(n, 1))
        passed = n >= MIN_BOUNDARY_PAIRS and md >= bar
        detail[f"{a}-{b}"] = (md, bar, n, passed)
        ok = ok and passed
    return ok, detail


def primary_level(lab, n_regions, merges, pairdiff, noise, nbr):
    """Coarsest cut at which EVERY boundary passes the floor. Walk from the
    fully merged end (1 region, trivially passes) backwards to finer cuts and
    keep the finest cut that still passes — equivalently the coarsest set of
    boundaries all of which survive."""
    best = len(merges)                       # fully merged: 1 region
    for k in range(len(merges), -1, -1):
        L = cut_labels(lab, n_regions, merges, k)
        ok, _ = boundary_floor_ok(L, pairdiff, noise, nbr)
        if ok:
            best = k
        else:
            break
    return best


# --------------------------------------------------------------------------
# morphology null
# --------------------------------------------------------------------------
def morphology_null(edge, gx, gy, seed=SEED, sims=MORPH_SIMS):
    """Simulate smooth Gaussian fields with the observed field's variogram on
    the full lattice grid (FFT), sample at the sites, and compare exceedance-
    set morphology (component count, anisotropy) with the observed field's."""
    W, H = gx.max() + 1, gy.max() + 1
    rng = np.random.default_rng(seed)

    def exceed_stats(v):
        thr = np.percentile(v, EXCEED_PCT)
        m = v >= thr
        pos = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(gx, gy))}
        seen = np.zeros(len(v), bool)
        comps = []
        for i in np.flatnonzero(m):
            if seen[i]:
                continue
            stack, comp = [i], [i]
            seen[i] = True
            while stack:
                u = stack.pop()
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        j = pos.get((int(gx[u]) + dx, int(gy[u]) + dy))
                        if j is not None and m[j] and not seen[j]:
                            seen[j] = True
                            stack.append(j)
                            comp.append(j)
            comps.append(comp)
        if not comps:
            return 0, 0.0
        aniso = []
        for comp in comps:
            if len(comp) < 3:
                continue
            P = np.column_stack([gx[comp], gy[comp]]).astype(float)
            w = np.linalg.eigvalsh(np.cov(P.T))
            aniso.append(float(np.sqrt(max(w[1], 1e-9) / max(w[0], 1e-9))))
        return len(comps), float(np.mean(aniso)) if aniso else 0.0

    # empirical semivariogram -> exponential fit (range by least squares grid)
    d1 = []
    pos = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(gx, gy))}
    for (a, b), i in pos.items():
        j = pos.get((a + 1, b))
        if j is not None:
            d1.append((edge[i] - edge[j]) ** 2)
    gamma1 = 0.5 * float(np.mean(d1)) if d1 else np.var(edge)
    sill = float(np.var(edge))
    frac = min(max(gamma1 / max(sill, 1e-12), 0.05), 0.95)
    rng_cells = -1.0 / np.log(1.0 - frac)     # gamma(1)=sill*(1-exp(-1/r))

    ky = np.fft.fftfreq(H)[:, None]
    kx = np.fft.fftfreq(W)[None, :]
    spec = 1.0 / (1.0 + (2 * np.pi * rng_cells) ** 2 * (kx ** 2 + ky ** 2)) ** 1.5
    spec /= spec.sum()
    obs_n, obs_a = exceed_stats(edge)
    null_n, null_a = [], []
    for _ in range(sims):
        z = np.fft.ifft2(np.sqrt(spec) * (rng.standard_normal((H, W)) +
                                          1j * rng.standard_normal((H, W)))).real
        z = (z - z.mean()) / max(z.std(), 1e-12)
        v = z[gy, gx]
        n_, a_ = exceed_stats(v)
        null_n.append(n_)
        null_a.append(a_)
    p_aniso = float((1 + sum(a >= obs_a for a in null_a)) / (sims + 1))
    return {"observed_components": obs_n, "observed_anisotropy": round(obs_a, 3),
            "null_components_med": float(np.median(null_n)),
            "null_anisotropy_med": round(float(np.median(null_a)), 3),
            "p_anisotropy": p_aniso, "variogram_range_cells": round(rng_cells, 2),
            "verdict": ("localized-break structure"
                        if p_aniso < 0.05 else "not distinguishable from smooth field")}


# --------------------------------------------------------------------------
# variant runner
# --------------------------------------------------------------------------
def run_variant(name, edge, pairdiff, noise, gx, gy, pos, nbr, out_dir, extra=None):
    edge = smooth(edge, nbr, rounds=2)
    lab, n0 = watershed(edge, nbr)
    merges = merge_hierarchy(lab, n0, edge, nbr)
    k = primary_level(lab, n0, merges, pairdiff, noise, nbr)
    L = cut_labels(lab, n0, merges, k)
    n_primary = len(np.unique(L))
    morph = morphology_null(edge, gx, gy)
    rep = {"variant_field": name, "basins": int(n0),
           "merge_steps": len(merges), "primary_cut_step": int(k),
           "primary_regions": int(n_primary), "morphology_null": morph}
    if extra:
        rep.update(extra)
    log(f"  {name}: basins {n0} -> primary regions {n_primary} "
        f"(morphology: {morph['verdict']}, p={morph['p_anisotropy']:.3f})")
    return L, lab, merges, rep


def stage_segment(a):
    if not os.path.exists(MARKER):
        raise SystemExit("[s27seg] segment renders regions but the segmenter is "
                         "UNCERTIFIED — run certify first")
    with open(MARKER) as f:
        if json.load(f).get("code_sha1") != _code_sha1():
            raise SystemExit("[s27seg] certification marker is for different code — "
                             "re-run certify")
    tag = config.active_reduction_tag()
    out_dir = os.path.join(config.OUTPUT_DIR, "variety_field", tag)
    F = pd.read_parquet(os.path.join(out_dir, "variety_field_sites.parquet"))
    T = pd.read_parquet(os.path.join(out_dir, "variety_field_transitions.parquet"))
    M = F.merge(T, on="site_id", suffixes=("", "_t"))
    gx = M.gx.to_numpy(np.int64)
    gy = M.gy.to_numpy(np.int64)
    pos = {(int(a_), int(b_)): i for i, (a_, b_) in enumerate(zip(gx, gy))}
    nbr = _neighbors(pos)

    logpr = np.log(M.variety_pr.to_numpy(np.float64))
    cx = M.complexity_obs.to_numpy(np.float64)
    ch = M.character_obs.to_numpy(np.float64)

    def z(v):
        return (v - v.mean()) / max(v.std(), 1e-12)

    # CONTENT noise floors (2026-08-13 rewiring — full-n scaled, per site):
    # R_dim: per-site split-half of log PR, |h0-h1|/2 (n=200 halves -> n=400)
    S = pd.read_parquet(os.path.join(out_dir, "variety_field_splithalf.parquet"))
    W = S.pivot_table(index="site_id", columns="half", values="pr")
    Wm = M[["site_id"]].merge(W, on="site_id", how="left")
    nz_dim = np.abs(np.log(Wm[0].to_numpy(np.float64)) -
                    np.log(Wm[1].to_numpy(np.float64))) / 2.0
    nz_dim = np.where(np.isfinite(nz_dim), nz_dim, np.nanmedian(nz_dim))
    # R_grad: per-site half-mean distance scaled to full n (appearance stage)
    AP = pd.read_parquet(os.path.join(out_dir, "variety_field_appearance.parquet"))
    APm = M[["site_id"]].merge(AP, on="site_id", how="left")
    nz_app = APm.appearance_noise.to_numpy(np.float64)
    nz_app = np.where(np.isfinite(nz_app), nz_app, np.nanmedian(nz_app))
    means = np.load(os.path.join(out_dir, "variety_field_site_means_fp16.npy"))
    means_f = np.ascontiguousarray(means, dtype=np.float32)
    sid_to_row = pd.Series(np.arange(len(AP)), index=AP.site_id)
    mrow = sid_to_row.reindex(M.site_id).to_numpy()

    def pd_dim(bi, bj):
        return abs(float(np.mean(logpr[bi])) - float(np.mean(logpr[bj])))

    def pd_app(bi, bj):
        return float(np.linalg.norm(means_f[mrow[bi]].mean(0) -
                                    means_f[mrow[bj]].mean(0)))

    ONE = np.ones(len(M))

    def pd_joint(bi, bj):
        # mean of the two channels' floor-normalized contrasts; certifies when
        # that mean beats the SAME registered bar (site noise := 1/sqrt(2))
        i, j = bi[0], bj[0]
        rd = pd_dim(bi, bj) / max(np.sqrt(2.0) * 0.5 * (nz_dim[i] + nz_dim[j]), 1e-9)
        ra = pd_app(bi, bj) / max(np.sqrt(2.0) * 0.5 * (nz_app[i] + nz_app[j]), 1e-9)
        return 0.5 * (rd + ra)

    results, assign = {}, {}
    specs = {
        "R_dim": (cx, pd_dim, nz_dim),
        "R_grad": (ch, pd_app, nz_app),
        "R_joint": (np.sqrt(np.clip(z(cx), 0, None) ** 2 +
                            np.clip(z(ch), 0, None) ** 2),
                    pd_joint, ONE / np.sqrt(2.0)),
    }
    for name, (edge, pairdiff, noise) in specs.items():
        L, lab0, merges, rep = run_variant(name, edge, pairdiff, noise, gx, gy,
                                           pos, nbr, out_dir)
        results[name] = rep
        assign[name] = L
    A = pd.DataFrame({"site_id": M.site_id, "gx": gx, "gy": gy,
                      "e": M.e, "n": M.n,
                      **{f"region_{k.lower()}": v for k, v in assign.items()}})
    A.to_parquet(os.path.join(out_dir, "dimregions_assignment.parquet"), index=False)
    # finest common refinement (the D2 budget object)
    fcr = pd.factorize(pd.Series(
        [f"{a_}|{b_}|{c_}" for a_, b_, c_ in
         zip(assign["R_dim"], assign["R_grad"], assign["R_joint"])]))[0]
    A["region_fcr"] = fcr
    A.to_parquet(os.path.join(out_dir, "dimregions_assignment.parquet"), index=False)
    results["finest_common_refinement_regions"] = int(len(np.unique(fcr)))
    results["prereg"] = "config/s27_region_discovery_preregistration.yaml"
    results["marker_sha1"] = _code_sha1()
    results["nuisance_attribution"] = "REQUIRED before boundaries are advanced (next stage)"
    with open(os.path.join(out_dir, "dimregions_report.json"), "w") as f:
        json.dump(results, f, indent=2)
    log(f"wrote dimregions_assignment.parquet + report "
        f"(FCR regions: {results['finest_common_refinement_regions']})")


# --------------------------------------------------------------------------
# certification battery
# --------------------------------------------------------------------------
def stage_certify(a):
    rng = np.random.default_rng(SEED)
    G = 48
    gx, gy = np.meshgrid(np.arange(G), np.arange(G))
    gx, gy = gx.ravel(), gy.ravel()
    pos = {(int(a_), int(b_)): i for i, (a_, b_) in enumerate(zip(gx, gy))}
    nbr = _neighbors(pos)
    noise_scale = 0.05
    results = {}

    def make(kind):
        # site "measurement noise" (what the split-half floor would report) is
        # noise_scale; planted amplitudes are expressed as multiples of it
        if kind == "step":
            f = np.where(gx >= G // 2, 20.0 * noise_scale, 0.0)
        elif kind == "step_moderate":
            # 3x the noise floor — an OVER-STRICT floor merges this and FAILS
            # certification (the degenerate-first-cut lesson, 2026-08-13)
            f = np.where(gx >= G // 2, 3.0 * noise_scale, 0.0)
        elif kind == "ramp":
            f = 20.0 * noise_scale * gx / (G - 1.0)
        elif kind == "constant":
            f = np.zeros(len(gx))
        else:  # step_plus_ramp
            f = 10.0 * noise_scale * gx / (G - 1.0) + \
                np.where(gx >= G // 2, 20.0 * noise_scale, 0.0)
        f = f + rng.normal(0, noise_scale, len(gx))
        # edge from the SMOOTHED content field — max of raw pair diffs makes
        # noise indistinguishable from a 3x step (max |N| over 8 ~ the step);
        # the real instrument's edge comes from 200-scene half-disc averages,
        # so smoothing-first is the fair miniature, not a relaxation
        fs = smooth(f, nbr, rounds=2)
        edge = np.zeros(len(gx))
        for i in range(len(gx)):
            diffs = [abs(fs[i] - fs[j]) for j in nbr[i]]
            edge[i] = max(diffs) if diffs else 0.0
        noise = np.full(len(gx), noise_scale)
        return f, edge, noise

    for kind in ("step", "step_moderate", "ramp", "constant", "step_plus_ramp"):
        f, edge, noise = make(kind)
        edge = smooth(edge, nbr, rounds=2)
        lab, n0 = watershed(edge, nbr)
        merges = merge_hierarchy(lab, n0, edge, nbr)
        pdiff = lambda bi, bj: abs(float(np.mean(f[bi])) -   # noqa: E731
                                   float(np.mean(f[bj])))
        k = primary_level(lab, n0, merges, pdiff, noise, nbr)
        L = cut_labels(lab, n0, merges, k)
        n_reg = len(np.unique(L))
        r = {"basins": int(n0), "primary_regions": int(n_reg)}
        if kind in ("step", "step_moderate"):
            side = gx >= G // 2
            if n_reg == 2:
                maj = [np.bincount(L[side]).argmax(), np.bincount(L[~side]).argmax()]
                pur = float(((L == maj[0]) == side).mean())
                r["purity"] = round(pur, 4)
                r["pass"] = bool(pur >= 0.9 and maj[0] != maj[1])
            else:
                r["pass"] = False
        elif kind in ("ramp", "constant"):
            r["pass"] = bool(n_reg == 1)
        else:
            if n_reg == 2:
                bcols = sorted(set(gx[i] for i in range(len(L))
                                   for j in nbr[i] if L[j] != L[i]))
                r["boundary_cols"] = [int(c) for c in bcols[:6]]
                r["pass"] = bool(all(abs(c - (G // 2 - 0.5)) <= 1.5 for c in bcols))
            else:
                r["pass"] = False
        results[kind] = r
        log(f"battery {kind}: {r}")

    ok = all(results[k]["pass"] for k in results)
    out = {"certified": bool(ok), "code_sha1": _code_sha1(),
           "date": "2026-08-13", "battery": results,
           "params": {"noise_mult": NOISE_MULT, "exceed_pct": EXCEED_PCT,
                      "morph_sims": MORPH_SIMS}}
    with open(os.path.join(config.BASE_DIR, "dimregion_segment_battery.json"),
              "w") as f:
        json.dump(out, f, indent=2)
    if ok:
        with open(MARKER, "w") as f:
            json.dump(out, f, indent=2)
        log(f"CERTIFIED — marker written: {MARKER}")
    else:
        if os.path.exists(MARKER):
            os.remove(MARKER)
        log("BATTERY FAILED — no marker; segment will refuse to run")


# --------------------------------------------------------------------------
# ZONES — the regionalization (2026-08-13, after the wall-census misfire).
# Walls answer "where are the cliffs" (rare, by the continuum finding);
# zones answer "what are the coherent visual regimes" — climate-zone logic:
# real without cliffs between them. Boundary sharpness is an attribute.
# --------------------------------------------------------------------------
ZONES_MARKER = os.path.join(config.BASE_DIR, "DIMREGION_ZONES_CERTIFIED.marker")
K_MAX = 48                   # raised 20->48 (2026-08-13, user): covers the
                             # STL-39 and archetype-48 reference cardinalities
# externally imposed reference cardinalities (principled: chosen by OUTSIDE
# partitions, never by our results): 4 language regions · 5 STL Naturraum ·
# 6 BAFU biogeographic · 26 cantons (comparison-only) · 39 STL types (count
# verified from the shapefile) · 48 archetype convention; 2-20 = the
# coarse-cut agreement curve
REF_KS = (2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 26, 39, 48)
N_REPS = 12
# frozen from the 2026-08-13 planted-truth sweep (dimzones_sweep_report.json,
# 4/48 cells pass; most conservative passer): PAIRWISE replicate agreement,
# replicate perturbation 0.5x site noise, bar 0.6, largest passing K.
# Stated sensitivity scope: zones must differ by >= ~3x site noise (the 2-sigma
# planted case is NOT detected by any passing cell).
ARI_BAR = 0.6
NOISE_MULT_REP = 0.5


def ward_tree(feats, nbr):
    """Contiguity-constrained Ward agglomeration. feats (n, d). Returns the
    merge sequence [(cost, ra, rb)] over region ids (union-find roots)."""
    n = feats.shape[0]
    parent = np.arange(n)
    cnt = np.ones(n)
    mu = feats.astype(np.float64).copy()

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def cost(a, b):
        d = mu[a] - mu[b]
        return (cnt[a] * cnt[b] / (cnt[a] + cnt[b])) * float(d @ d)

    heap = []
    seen = set()
    for i in range(n):
        for j in nbr[i]:
            if i < j:
                heapq.heappush(heap, (cost(i, j), i, j))
    adj = {i: set(nbr[i]) for i in range(n)}
    merges = []
    while heap:
        c, a, b = heapq.heappop(heap)
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        if abs(c - cost(ra, rb)) > 1e-9 or rb not in adj.get(ra, ()):  # stale
            if rb in adj.get(ra, ()):
                heapq.heappush(heap, (cost(ra, rb), ra, rb))
            continue
        tot = cnt[ra] + cnt[rb]
        mu[ra] = (cnt[ra] * mu[ra] + cnt[rb] * mu[rb]) / tot
        cnt[ra] = tot
        parent[rb] = ra
        newadj = (adj.pop(ra) | adj.pop(rb)) - {ra, rb}
        adj[ra] = set()
        for x in newadj:
            rx = find(x)
            if rx != ra:
                adj[ra].add(rx)
                adj.setdefault(rx, set()).discard(rb)
                adj[rx].add(ra)
                heapq.heappush(heap, (cost(ra, rx), ra, rx))
        merges.append((c, ra, rb))
    return merges


def zone_labels(n, merges, K):
    parent = np.arange(n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    stop = max(len(merges) - (K - 1), 0)
    for c, a, b in merges[:len(merges) - (K - 1)] if K > 1 else merges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    _ = stop
    roots = {}
    out = np.empty(n, np.int32)
    for i in range(n):
        r = find(i)
        out[i] = roots.setdefault(r, len(roots))
    return out


def ari(a, b):
    from sklearn.metrics import adjusted_rand_score
    return float(adjusted_rand_score(a, b))


def core_ari(a, b, nbr):
    """ARI over CORE sites — excluding sites within 1 lattice step of either
    labeling's own boundary. Zone membership is the claim; boundary position
    inside a transition ramp is genuinely ambiguous and should not count
    against reproducibility (registered metric, swept 2026-08-13)."""
    def boundary(lab):
        m = np.zeros(len(lab), bool)
        for i in range(len(lab)):
            for j in nbr[i]:
                if lab[j] != lab[i]:
                    m[i] = True
                    break
        return m
    core = ~(boundary(a) | boundary(b))
    if core.sum() < max(20, 0.2 * len(a)):
        return 0.0
    from sklearn.metrics import adjusted_rand_score
    return float(adjusted_rand_score(a[core], b[core]))


N_NULL_SIMS = 99
NULL_PCT = 95.0


def _sse_at(feats, labels):
    sse = 0.0
    for z in np.unique(labels):
        m = labels == z
        if m.sum() > 1:
            X = feats[m]
            sse += float(((X - X.mean(0)) ** 2).sum())
    return sse


def _ve_profile(feats, nbr, k_max):
    tree = ward_tree(feats, nbr)
    n = len(feats)
    sse1 = _sse_at(feats, np.zeros(n, np.int32))
    ve = {1: 0.0}
    for K in range(2, k_max + 1):
        ve[K] = 1.0 - _sse_at(feats, zone_labels(n, tree, K)) / max(sse1, 1e-12)
    return ve, tree


def _null_sim(args):
    noise_per_feat, nbr, k_max, seed = args
    rng = np.random.default_rng(seed)
    eps = rng.standard_normal(noise_per_feat.shape) * noise_per_feat
    ve, _ = _ve_profile(eps, nbr, k_max)
    return ve


def pick_k(feats, noise_per_feat, nbr, rng, k_max=K_MAX, n_reps=None):
    """Gap-against-measured-noise design (2026-08-13, third design; the
    replicate-agreement family failed its own robustness gate 0/96). H0: the
    field is constant plus the MEASURED per-site noise. For each K, the
    marginal explained-variance gain of the K-th zone on the data is compared
    to the same quantity on H0 simulations (contiguity-Ward applied to pure
    noise — Ward extracts spurious VE from noise, and the null prices exactly
    that). K* = largest K reached by sequentially accepting gains above the
    null's 95th percentile; a constant field stops at K=1 by construction."""
    from multiprocessing import Pool
    ve, tree = _ve_profile(feats, nbr, k_max)
    seeds = [int(rng.integers(2 ** 31)) for _ in range(N_NULL_SIMS)]
    with Pool(min(20, N_NULL_SIMS)) as p:
        nulls = p.map(_null_sim, [(noise_per_feat, nbr, k_max, s)
                                  for s in seeds])
    scores = {1: 1.0}
    K_star = 1
    for K in range(2, k_max + 1):
        gain = ve[K] - ve[K - 1]
        null_gains = np.array([nv[K] - nv[K - 1] for nv in nulls])
        thr = float(np.percentile(null_gains, NULL_PCT))
        scores[K] = float(gain - thr)
        if gain > thr:
            K_star = K
        else:
            break
    return K_star, scores, tree


def build_zone_features(od, tag):
    """CANONICAL zone feature construction (2026-08-13 rebuild): complexity =
    z-scored log PR; appearance = FULL untruncated site means, centered and
    scaled to unit total variance — NO PCA, no chosen or discovered
    truncation. Justification (dimension_discovery_site512): every site-level
    subspace criterion (noise-replicate, site-resampling, cross-model)
    saturates the 512 ceiling — when discovery keeps answering 'all of it',
    the principled endpoint is no truncation. Noise floors are the measured
    full-space per-site distances, scaled consistently. Returns
    {variant: (features, per_feature_noise)}."""
    base = os.path.dirname(os.path.abspath(__file__))
    d = f"{base}/{od}/variety_field/{tag}"
    F = pd.read_parquet(f"{d}/variety_field_sites.parquet")
    logpr = np.log(F.variety_pr.to_numpy(np.float64))
    S_h = pd.read_parquet(f"{d}/variety_field_splithalf.parquet")
    W = S_h.pivot_table(index="site_id", columns="half", values="pr")
    Wm = F[["site_id"]].merge(W, on="site_id", how="left")
    nz_dim = np.abs(np.log(Wm[0].to_numpy(np.float64)) -
                    np.log(Wm[1].to_numpy(np.float64))) / 2.0
    nz_dim = np.where(np.isfinite(nz_dim), nz_dim, np.nanmedian(nz_dim))
    AP = pd.read_parquet(f"{d}/variety_field_appearance.parquet")
    APm = F[["site_id"]].merge(AP, on="site_id", how="left")
    nz_app = APm.appearance_noise.to_numpy(np.float64)
    nz_app = np.where(np.isfinite(nz_app), nz_app, np.nanmedian(nz_app))
    means = np.load(f"{d}/variety_field_site_means_fp16.npy").astype(np.float32)
    sid = pd.Series(np.arange(len(AP)), index=AP.site_id)
    Msite = means[sid.reindex(F.site_id).to_numpy()]
    Mc = Msite - Msite.mean(0, keepdims=True)
    s_app = 1.0 / max(np.sqrt((Mc ** 2).sum(1).mean()), 1e-12)  # unit tot var
    dim_sd = max(logpr.std(), 1e-12)
    f_dim = (logpr / dim_sd)[:, None]
    f_app = Mc * s_app
    d_app = f_app.shape[1]
    n_dim = (nz_dim / dim_sd)[:, None]
    n_app = np.repeat((nz_app * s_app / np.sqrt(d_app))[:, None], d_app, axis=1)
    return {"z_dim": (f_dim, n_dim), "z_grad": (f_app, n_app),
            "z_joint": (np.hstack([f_dim, f_app]),
                        np.hstack([n_dim, n_app]))}


def stage_zones(a):
    if not os.path.exists(ZONES_MARKER):
        raise SystemExit("[s27seg] zones renders the regionalization but is "
                         "UNCERTIFIED — run --stage certify-zones first")
    with open(ZONES_MARKER) as f:
        if json.load(f).get("code_sha1") != _code_sha1():
            raise SystemExit("[s27seg] zones marker is for different code — "
                             "re-run certify-zones")
    tag = config.active_reduction_tag()
    out_dir = os.path.join(config.OUTPUT_DIR, "variety_field", tag)
    F = pd.read_parquet(os.path.join(out_dir, "variety_field_sites.parquet"))
    gx = F.gx.to_numpy(np.int64)
    gy = F.gy.to_numpy(np.int64)
    pos = {(int(a_), int(b_)): i for i, (a_, b_) in enumerate(zip(gx, gy))}
    nbr = _neighbors(pos)
    rng = np.random.default_rng(SEED)

    od_rel = os.path.relpath(config.OUTPUT_DIR, config.BASE_DIR)
    featmap = build_zone_features(od_rel, tag)

    results, assign = {}, {}
    for name, (feats, nzf) in (("Z_dim", featmap["z_dim"]),
                               ("Z_grad", featmap["z_grad"]),
                               ("Z_joint", featmap["z_joint"])):
        K, scores, tree = pick_k(feats, nzf, nbr, rng)
        L = zone_labels(len(F), tree, K)
        results[name] = {"K": int(K),
                         "ari_by_k": {str(k): round(v, 3)
                                      for k, v in scores.items()},
                         "ref_k_certified": {str(k): bool(k <= K)
                                             for k in REF_KS}}
        assign[name] = L
        for k_ref in REF_KS:                 # reference-cardinality cuts of the
            assign[f"{name}_k{k_ref}"] = zone_labels(len(F), tree, k_ref)
        log(f"  {name}: K*={K} (ARI bar {ARI_BAR}; "
            f"k-curve {[f'{k}:{v:.2f}' for k, v in sorted(scores.items())][:8]})")
    A = pd.DataFrame({"site_id": F.site_id, "gx": gx, "gy": gy,
                      "e": F.e, "n": F.n,
                      **{f"zone_{k.lower()}": v for k, v in assign.items()}})
    fcr = pd.factorize(pd.Series([f"{a_}|{b_}|{c_}" for a_, b_, c_ in
                                  zip(assign["Z_dim"], assign["Z_grad"],
                                      assign["Z_joint"])]))[0]
    A["zone_fcr"] = fcr
    A.to_parquet(os.path.join(out_dir, "dimzones_assignment.parquet"), index=False)
    results["fcr_zones"] = int(len(np.unique(fcr)))
    results["prereg"] = "config/s27_region_discovery_preregistration.yaml (amendment 3)"
    with open(os.path.join(out_dir, "dimzones_report.json"), "w") as f:
        json.dump(results, f, indent=2)
    log(f"wrote dimzones_assignment.parquet (FCR {results['fcr_zones']})")


def stage_certify_zones(a):
    rng = np.random.default_rng(SEED)
    G = 40
    gx, gy = np.meshgrid(np.arange(G), np.arange(G))
    gx, gy = gx.ravel(), gy.ravel()
    pos = {(int(a_), int(b_)): i for i, (a_, b_) in enumerate(zip(gx, gy))}
    nbr = _neighbors(pos)
    ns = 1.0
    results = {}

    def zones_of(f, nz):
        feats = f[:, None]
        K, scores, tree = pick_k(feats, np.full((len(f), 1), nz), nbr, rng,
                                 k_max=6, n_reps=8)
        return K, zone_labels(len(f), tree, K), scores

    # levels2: two regimes 3x noise apart joined by a 6-cell RAMP — no wall
    t = np.clip((gx - (G // 2 - 3)) / 6.0, 0, 1)
    f2 = 3.0 * ns * t + rng.normal(0, ns, len(gx))
    K2, L2, s2 = zones_of(f2, ns)
    side = gx >= G // 2
    pur = np.nan
    if K2 == 2:
        maj = [np.bincount(L2[side]).argmax(), np.bincount(L2[~side]).argmax()]
        pur = float(((L2 == maj[0]) == side)[np.abs(gx - G // 2 + 0.5) > 4].mean())
    results["levels2_no_wall"] = {"K": int(K2), "purity_outside_ramp":
                                  None if np.isnan(pur) else round(pur, 3),
                                  "pass": bool(K2 == 2 and pur >= 0.9)}
    # constant: stability must select K=1
    fc = rng.normal(0, ns, len(gx))
    Kc, _, sc = zones_of(fc, ns)
    results["constant"] = {"K": int(Kc), "pass": bool(Kc == 1)}
    for k, r in results.items():
        log(f"zones battery {k}: {r}")
    ok = all(r["pass"] for r in results.values())
    out = {"certified": bool(ok), "code_sha1": _code_sha1(),
           "date": "2026-08-13", "battery": results,
           "params": {"ari_bar": ARI_BAR, "n_reps": N_REPS, "k_max": K_MAX}}
    with open(os.path.join(config.BASE_DIR, "dimzones_battery.json"), "w") as f:
        json.dump(out, f, indent=2)
    if ok:
        with open(ZONES_MARKER, "w") as f:
            json.dump(out, f, indent=2)
        log(f"ZONES CERTIFIED — {ZONES_MARKER}")
    else:
        if os.path.exists(ZONES_MARKER):
            os.remove(ZONES_MARKER)
        log("ZONES BATTERY FAILED — no marker")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("segment", "certify", "zones",
                                        "certify-zones"), default="segment")
    a = ap.parse_args()
    if a.stage == "certify":
        stage_certify(a)
    elif a.stage == "zones":
        stage_zones(a)
    elif a.stage == "certify-zones":
        stage_certify_zones(a)
    else:
        stage_segment(a)


if __name__ == "__main__":
    main()
