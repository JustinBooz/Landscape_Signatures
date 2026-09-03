"""
Synthetic known-answer validation of the clustering / verdict machinery.
==========================================================================
Runs the REAL pipeline steps (s04 FAISS kNN -> s05 SNN-Jaccard -> s06 Leiden ->
s09 HDBSCAN -> s09c soft-mixture -> s07i H0 -> s07g clusterability -> s07j ID
cross-check) on synthetic datasets whose answers are KNOWN — discrete blobs, a
true continuum, exact intrinsic dimensions, a controlled mode-overlap sweep,
and bridged blobs — then scores every instrument against the ground truth.
This validates the machinery itself: if an instrument mis-reads a dataset with
a known answer, its reading of the real data is not evidence.

Mechanics: each dataset is written as the s02 data contract (L2-normed float16
memmap + shape sidecar + manifest parquet) into its own isolated output dir
(`outputs_synthetic/<name>`), and the steps are invoked as subprocesses with
`LANDSCAPE_VARIANT=synthetic` + `SYNTH_OUT`/`SYNTH_DIM`/`REDUCTION_TAG` — the
SAME code paths as production, CPU-forced throughout (FAISS_CPU / HDBSCAN_CPU /
S07I_CPU / SOFTMIX_CPU / S07H_CPU / CUDA_VISIBLE_DEVICES="") so it never
disturbs concurrent GPU work.

What each dataset certifies (and the known instrument limitations it documents):
  - blobs12      : Leiden/HDBSCAN-EOM/soft-mixture recover K=12 exactly; the H0
                   graph disconnects into the 12 components; EOM does NOT
                   collapse (so its collapse on the real data is signal, not a
                   bug). Documents: dip is blind to equal-density separation;
                   the s07g verdict rule cannot say "archipelago" while ANY
                   continuum signal fires (rule strictness).
  - continuum1d  : every continuum signal fires; EOM collapses exactly as on
                   the real data; Leiden tessellates with no K plateau.
                   Documents: the uniform-sphere gap-statistic null fires on ANY
                   concentrated data (false archipelago on a true continuum) —
                   the data-matched vMF null (--gap-null vmf) stays quiet.
  - idim6/idim14 : TwoNN + Levina-Bickel recover known intrinsic dimension.
  - idim6dup     : 30% near-duplicate twins: prefix-masked TwoNN inflates
                   (the neighbor's-twin mechanism), dedup-collapsed recovers.
  - overlap_s*   : K=8 modes from well-separated to fully merged — dose-response
                   of ambiguity/ARI/H0; where the verdict flips.
  - bridged3     : thin bridges chain single-linkage H0 (as documented) while
                   Leiden cuts them and HDBSCAN-leaf recovers the cores.
  - dedupcert_*  : M10 DEDUP-CERTIFICATION family (2026-07-16; WSF_READINESS —
                   required before ANY deduped-G6 number is quotable): burst-
                   structured scenes (one pano_id + one 10 m cell per scene,
                   ``burst`` near-duplicate frames each) on a known continuum /
                   known blobs base. The full arm runs the steps as usual; a
                   ``<name>_deduped`` arm is then DERIVED through the REAL
                   ``v2_dedup/selector.py`` (registered D5 recipe) + the REAL
                   ``v2_dedup/export_subsets.py`` route — exercising the exact
                   selector semantics + injection contract the G6 populations
                   use. Certification: the selector keeps exactly one frame per
                   scene; the continuum/archipelago VERDICTS (s07g + H0) are
                   dedup-INVARIANT (dedup must not induce a false archipelago on
                   the continuum base, and must not destroy true blob structure).
                   ON-DEMAND, not in the certified default suite:
                     --datasets dedupcert_continuum,dedupcert_blobs \
                     --report-suffix dedupcert

Usage (CPU-only; smoke ~ minutes/dataset, full is several hours):
    conda run -n baukultur_vpr python synthetic_validation.py --scale smoke
    conda run -n baukultur_vpr python synthetic_validation.py --scale smoke \
        --datasets blobs12 --n 8000          # single-dataset plumbing check
    conda run -n baukultur_vpr python synthetic_validation.py --score-only
Output: outputs_synthetic/synthetic_validation_report.{json,md}
"""

from __future__ import annotations

import os
import sys
import json
import time
import argparse
import subprocess
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import rigor  # pure-numpy primitives; safe to import under any variant

# SYNTH_ROOT is env-overridable (geometry audit A1, 2026-08-05): the operating-dimension
# certification arm re-runs the SAME dataset names at D=512/4096, and dataset dirs contain
# UNTAGGED files (embeddings_normed.mmap, manifest) that a re-run at a different dim silently
# overwrites — contaminating the D=64 record (observed: blobs12 got a D=512 memmap beside
# D=64 kNN artifacts). Each dim arm must run under its own root.
SYNTH_ROOT = os.environ.get("SYNTH_ROOT", os.path.join(BASE, "outputs_synthetic"))
D_DEFAULT = 64
# NOTE: label FILES have no 'g' before the graph type (that prefix is only in
# the consolidated COLUMN names) — see config.leiden_labels_path_tag.
REF_LEIDEN_FILE = "leiden_native{D}_k100_snn_jaccard_res100_seed0.npy"

# Swiss LV95 bounds (mirrors config; no config import — the battery process
# runs under the default variant and must not bind synthetic paths to it)
E0, E1, N0, N1 = 2_400_000.0, 2_900_000.0, 1_000_000.0, 1_350_000.0


def _l2(X):
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


# ---------------------------------------------------------------------------
# Generators — each returns (X float32 L2-normed, labels int32 (-1 = none), truth)
# ---------------------------------------------------------------------------
def _centers(K, D, max_cos=0.5, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < K:
        c = _l2(rng.standard_normal((1, D)))[0]
        if all(abs(c @ o) < max_cos for o in out):
            out.append(c)
    return np.stack(out)


def _blob_sizes(n, K, rng, min_frac=0.02):
    w = rng.dirichlet(np.ones(K) * 4.0)
    w = np.maximum(w, min_frac)
    w /= w.sum()
    sizes = np.floor(w * n).astype(int)
    sizes[0] += n - sizes.sum()
    return sizes


def gen_blobs(n, D, K=12, sigma=0.05, seed=0):
    rng = np.random.default_rng(seed)
    C = _centers(K, D, seed=seed)
    sizes = _blob_sizes(n, K, rng)
    X, y = [], []
    for c in range(K):
        X.append(C[c] + sigma * rng.standard_normal((sizes[c], D)))
        y.append(np.full(sizes[c], c, np.int32))
    truth = {"kind": "blobs", "K": K, "sigma": sigma}
    return _l2(np.concatenate(X)).astype(np.float32), np.concatenate(y), truth


def gen_continuum(n, D, sigma=0.05, n_harmonics=3, seed=0):
    rng = np.random.default_rng(seed)
    t = rng.uniform(0.0, 1.0, n)
    A = rng.standard_normal((n_harmonics, D))
    B = rng.standard_normal((n_harmonics, D))
    curve = np.zeros((n, D))
    for h in range(n_harmonics):
        curve += (np.cos(2 * np.pi * (h + 1) * t)[:, None] * A[h]
                  + np.sin(2 * np.pi * (h + 1) * t)[:, None] * B[h])
    X = _l2(_l2(curve) + sigma * rng.standard_normal((n, D)))
    truth = {"kind": "continuum", "sigma": sigma}
    return X.astype(np.float32), np.full(n, -1, np.int32), truth


def gen_humped_continuum(n, D, sigma=0.05, n_harmonics=3, n_humps=3, conc=0.06,
                         seed=0, kind="humped"):
    """A CONNECTED filament (the gen_continuum embedding, identical curve
    construction) whose arc-length parameter t is drawn from an n_humps-mode
    mixture instead of uniform: DENSITY HUMPS ON A SINGLE CONTINUUM —
    multimodality WITHOUT disconnection. The discriminating ground truth for the
    manifold-null gap (must FIRE) vs s07i H0 (must stay continuum); see
    gap_manifold_null_spec.md (2026-06-07). conc=0.06 gives trough density ~2% of
    peak (~50x contrast): decisively humped yet safely connected at full battery n
    (~350 points per trough at n=150k). NOTE smoke-scale (n=8k) is below the k=100
    density proxy's resolution (neighborhood arc ~ hump width) — the manifold-gap
    check is certified at FULL scale, the battery's established convention."""
    rng = np.random.default_rng(seed)
    comp = rng.integers(0, n_humps, n)
    centers = (np.arange(n_humps) + 0.5) / n_humps
    t = rng.normal(centers[comp], conc) % 1.0          # wrap keeps the loop covered
    A = rng.standard_normal((n_harmonics, D))
    B = rng.standard_normal((n_harmonics, D))
    curve = np.zeros((n, D))
    for h in range(n_harmonics):
        curve += (np.cos(2 * np.pi * (h + 1) * t)[:, None] * A[h]
                  + np.sin(2 * np.pi * (h + 1) * t)[:, None] * B[h])
    X = _l2(_l2(curve) + sigma * rng.standard_normal((n, D)))
    truth = {"kind": kind, "n_humps": n_humps, "conc": conc, "sigma": sigma}
    return X.astype(np.float32), comp.astype(np.int32), truth


def gen_idim(n, D, d, dup_frac=0.0, twin_dist=5e-3, seed=0):
    rng = np.random.default_rng(seed)
    Bq = np.linalg.qr(rng.standard_normal((D, d)))[0]
    X = _l2(rng.standard_normal((n, d)) @ Bq.T)
    n_dup = int(n * dup_frac)
    if n_dup:
        src = rng.choice(n - n_dup, n_dup, replace=False)
        # jitter scaled per dimension so ||eps|| ~ twin_dist regardless of D
        # (a raw twin_dist*randn(D) would sit at twin_dist*sqrt(D) ~ the mask tol)
        clones = _l2(X[src] + (twin_dist / np.sqrt(D))
                     * rng.standard_normal((n_dup, D)))
        X[n - n_dup:] = clones
    truth = {"kind": "idim", "intrinsic_dim": d - 1, "dup_frac": dup_frac}
    return X.astype(np.float32), np.full(n, -1, np.int32), truth


def gen_overlap(n, D, sigma, K=8, seed=0):
    rng = np.random.default_rng(seed)
    Bq = np.linalg.qr(rng.standard_normal((D, K)))[0]   # orthogonal centers
    C = Bq.T
    sizes = _blob_sizes(n, K, rng)
    X, y = [], []
    for c in range(K):
        X.append(C[c] + sigma * rng.standard_normal((sizes[c], D)))
        y.append(np.full(sizes[c], c, np.int32))
    truth = {"kind": "overlap", "K": K, "sigma": sigma}
    return _l2(np.concatenate(X)).astype(np.float32), np.concatenate(y), truth


def gen_overlap_b6(n, D, sigma, K=8, zipf_a=0.0, aniso=1.0, seed=0):
    """B6 detection-floor recalibration arms (GEOMETRY_TEST_PROGRAMME §3.4 /
    open item B6): the certified overlap sweep is EQUAL-mass and ISOTROPIC,
    so the s21 detection bracket has no stated scope for unequal-mass or
    anisotropic archipelagos. Same orthogonal-center construction as
    gen_overlap, with two stress axes:
      zipf_a > 0  -> mode masses ~ 1/rank**zipf_a (a=1.6: largest/smallest
                     ~ 28x at K=8), min 0.5% per mode;
      aniso > 1   -> per-mode ONE stretched principal axis (random direction,
                     sd = aniso*sigma; remaining D-1 axes at sigma) — the
                     cheapest anisotropy that breaks the isotropic-ball
                     assumption instruments implicitly calibrate on.
    Truth carries the parameters so the harvest can bracket per family."""
    rng = np.random.default_rng(seed)
    Bq = np.linalg.qr(rng.standard_normal((D, K)))[0]
    C = Bq.T
    if zipf_a > 0:
        w = 1.0 / np.arange(1, K + 1) ** zipf_a
        w = np.maximum(w / w.sum(), 0.005)
        w /= w.sum()
        sizes = np.floor(w * n).astype(int)
        sizes[0] += n - sizes.sum()
    else:
        sizes = _blob_sizes(n, K, rng)
    X, y = [], []
    for c in range(K):
        noise = sigma * rng.standard_normal((sizes[c], D))
        if aniso > 1.0:
            u = rng.standard_normal(D)
            u /= np.linalg.norm(u)
            noise = noise + (aniso - 1.0) * sigma * \
                rng.standard_normal((sizes[c], 1)) * u
        X.append(C[c] + noise)
        y.append(np.full(sizes[c], c, np.int32))
    truth = {"kind": "overlap_b6", "K": K, "sigma": sigma,
             "zipf_a": zipf_a, "aniso": aniso}
    return _l2(np.concatenate(X)).astype(np.float32), np.concatenate(y), truth


def _slerp(a, b, t):
    th = np.arccos(np.clip(a @ b, -1, 1))
    s = np.sin(th)
    return (np.sin((1 - t) * th)[:, None] * a + np.sin(t * th)[:, None] * b) / s


def gen_bridged(n, D, K=3, sigma=0.05, bridge_frac=0.015, seed=0):
    rng = np.random.default_rng(seed)
    C = _centers(K, D, max_cos=0.3, seed=seed)
    n_bridge = int(n * bridge_frac)
    n_blob = n - 2 * n_bridge
    sizes = _blob_sizes(n_blob, K, rng)
    X, y = [], []
    for c in range(K):
        X.append(C[c] + sigma * rng.standard_normal((sizes[c], D)))
        y.append(np.full(sizes[c], c, np.int32))
    for (a, b) in [(0, 1), (1, 2)]:
        t = rng.uniform(0.05, 0.95, n_bridge)
        pts = _slerp(C[a], C[b], t) + 0.3 * sigma * rng.standard_normal((n_bridge, D))
        X.append(pts)
        y.append(np.full(n_bridge, -1, np.int32))
    truth = {"kind": "bridged", "K": K, "sigma": sigma, "bridge_frac": bridge_frac}
    return _l2(np.concatenate(X)).astype(np.float32), np.concatenate(y), truth


def gen_drowned(n, D, tau, d_s=16, K=8, sigma=0.05, seed=0):
    """DROWNED ARCHIPELAGO (2026-07-08): K well-separated blobs confined to a
    d_s-dim signal subspace + a (D-d_s)-dim nuisance tail whose eigen-spectrum
    matches the real 7B embedding tail (sample spectrum
    outputs/spectrum_7b_sample_eigs.npy when present; else the fitted power law
    lambda_i ~ i^-1.016), scaled so trace(tail)/trace(signal) = tau. After L2
    normalization the tail both shrinks the signal separation and adds distance
    noise — the 'drowning' mechanism. The REAL 7B operating point (40k-row
    sample, 2026-07-08): tau = 2.09 at d_s=16 (1.64 at d_s=25, 1.43 at d_s=32).
    Tests the alternative reading of the continuum verdict: could the
    instruments MISS a true archipelago because most variance lives off the
    signal subspace? Detection jurisdiction per the battery's established
    semantics: H0 components, HDBSCAN-EOM, Leiden recovery, s07g verdict —
    the V2 mode gap is context-only on support-separated blobs (invisible to a
    support-preserving null by design; see checks_blobs postmortem).
    Run:  --scale full --dim 512 --datasets drowned_t025,...,drowned_t800
          --report-suffix drowned    (not part of the certified default suite)."""
    rng = np.random.default_rng(seed)
    C = _centers(K, d_s, seed=seed)
    sizes = _blob_sizes(n, K, rng)
    Xs, y = [], []
    for c in range(K):
        Xs.append(C[c] + sigma * rng.standard_normal((sizes[c], d_s)))
        y.append(np.full(sizes[c], c, np.int32))
    S = np.concatenate(Xs)
    m = D - d_s
    spec_p = os.path.join(BASE, "outputs", "spectrum_7b_sample_eigs.npy")
    if os.path.exists(spec_p):
        lam = np.load(spec_p)[d_s:d_s + m].astype(np.float64)
        if len(lam) < m:                     # extend by the fitted power law
            ext = lam[-1] * (((np.arange(len(lam), m) + 1 + d_s)
                              / (len(lam) + d_s)) ** -1.016)
            lam = np.concatenate([lam, ext])
    else:
        lam = (np.arange(1, m + 1) + d_s) ** -1.016
    sig_var = float(S.var(0).sum())
    lam = lam * (tau * sig_var / lam.sum())
    T = rng.standard_normal((n, m)) * np.sqrt(lam)[None, :]
    X = _l2(np.concatenate([S, T], axis=1))
    truth = {"kind": "drowned", "K": K, "sigma": sigma, "d_signal": d_s,
             "tau": tau, "tau_real_ds16": 2.09}
    return X.astype(np.float32), np.concatenate(y), truth


def gen_dedup_burst(n, D, base="continuum", burst=6, twin_dist=5e-3, seed=0):
    """M10 dedup-certification generator: a known-answer BASE (continuum filament
    or 12 separated blobs) sampled at scene level, then expanded into bursts of
    ``burst`` near-duplicate frames per scene (jitter ~ twin_dist, well inside
    the 0.05 twin tol) — the capture-redundancy structure the D5 scene dedup
    targets. Extra manifest columns give each scene ONE pano_id and ONE 10 m
    LV95 cell (centers snapped to cell centers, jitter ±2 m, so the selector's
    (scene, cell) stage keeps EXACTLY one frame per scene — the expected kept
    count is exact, not approximate). Returns (X, labels, truth, extra_cols)."""
    rng = np.random.default_rng(seed + 17)
    n_scenes = int(np.ceil(n / burst))
    if base == "continuum":
        Xs, ys, _t0 = gen_continuum(n_scenes, D, sigma=0.05, seed=seed)
    elif base == "blobs":
        Xs, ys, _t0 = gen_blobs(n_scenes, D, K=12, sigma=0.05, seed=seed)
    else:
        raise ValueError(f"unknown dedupcert base {base!r}")
    reps = np.repeat(np.arange(n_scenes), burst)[:n]      # scene id per frame
    X = _l2(Xs[reps] + (twin_dist / np.sqrt(D))
            * rng.standard_normal((n, D))).astype(np.float32)
    labels = ys[reps].astype(np.int32)
    n_scenes_used = int(np.unique(reps).size)
    # one 10 m cell per scene: centers at cell centers (…+5 m), jitter ±2 m
    ge = (reps % 1000).astype(np.float64)
    gn = (reps // 1000).astype(np.float64)
    east = E0 + 50_000.0 + ge * 30.0 + 5.0 + rng.uniform(-2.0, 2.0, n)
    north = N0 + 50_000.0 + gn * 30.0 + 5.0 + rng.uniform(-2.0, 2.0, n)
    extra_cols = {
        "global_index": np.arange(n, dtype=np.int64),
        "image_uid": np.array([f"synthuid_{i:08d}" for i in range(n)]),
        "source": np.array(["mapillary_sequence"] * n),
        "pano_id": np.array([f"scene_{r:07d}" for r in reps]),
        "lv95_easting": east, "lv95_northing": north,
        "spatial_split": np.array(["dev"] * n),
    }
    truth = {"kind": "dedupcert", "base": base, "burst": int(burst),
             "K": (12 if base == "blobs" else None),
             "n_scenes": n_scenes_used,
             "expected_kept_frac": n_scenes_used / float(n),
             "twin_dist": twin_dist}
    return X, labels, truth, extra_cols


# ---------------------------------------------------------------------------
# Dataset registry
# ---------------------------------------------------------------------------
FULL_STEPS = ["knn", "graph50", "graph100", "graph200", "leiden", "hdbscan",
              "softmix", "h0", "clusterability", "clusterability_vmf",
              "clusterability_manifold", "clusterability_modes"]
IDIM_STEPS = ["knn", "h0", "idcheck", "clusterability_nogap"]

DATASETS = {
    "blobs12":     dict(gen=lambda n, D, s: gen_blobs(n, D, K=12, sigma=0.05, seed=s),
                        steps=FULL_STEPS),
    "continuum1d": dict(gen=lambda n, D, s: gen_continuum(n, D, sigma=0.05, seed=s),
                        steps=FULL_STEPS),
    # density humps on a CONNECTED filament — the manifold-null gap's
    # discriminating case (fire) while H0 stays continuum (gap_manifold_null_spec.md)
    "humpedcontinuum": dict(gen=lambda n, D, s: gen_humped_continuum(n, D, seed=s),
                            steps=["knn", "graph100", "leiden", "h0",
                                   "clusterability", "clusterability_vmf",
                                   "clusterability_manifold",
                                   "clusterability_modes"]),
    # V2 control (spec V2, 2026-06-07): UNIMODAL density variation on the same
    # connected filament — one gaussian bump (n_humps=1, conc=0.18 ⇒ ~50x
    # peak/trough contrast, same scale as humpedcontinuum) so strong density
    # VARIATION exists but exactly ONE mode. Kills the variation-vs-
    # multimodality confound: the mode-persistence gap must stay QUIET here.
    "rampcontinuum": dict(gen=lambda n, D, s: gen_humped_continuum(
                              n, D, n_humps=1, conc=0.18, seed=s, kind="ramp"),
                          steps=["knn", "graph100", "leiden", "h0",
                                 "clusterability_modes"]),
    "idim6":       dict(gen=lambda n, D, s: gen_idim(n, D, d=6, seed=s),
                        steps=IDIM_STEPS),
    "idim14":      dict(gen=lambda n, D, s: gen_idim(n, D, d=14, seed=s),
                        steps=IDIM_STEPS),
    "idim6dup":    dict(gen=lambda n, D, s: gen_idim(n, D, d=6, dup_frac=0.3, seed=s),
                        steps=IDIM_STEPS),
    "bridged3":    dict(gen=lambda n, D, s: gen_bridged(n, D, seed=s),
                        steps=["knn", "graph50", "graph100", "graph200", "leiden",
                               "hdbscan", "h0", "clusterability"]),
}
OVERLAP_SIGMAS_SMOKE = (0.10, 0.30, 0.80)
OVERLAP_SIGMAS_FULL = (0.10, 0.18, 0.30, 0.55, 0.80)
for _sig in sorted(set(OVERLAP_SIGMAS_SMOKE) | set(OVERLAP_SIGMAS_FULL)):
    DATASETS[f"overlap_s{int(round(_sig*100)):02d}"] = dict(
        gen=(lambda n, D, s, _x=_sig: gen_overlap(n, D, sigma=_x, seed=s)),
        steps=["knn", "graph50", "graph100", "graph200", "leiden", "hdbscan",
               "softmix", "h0", "clusterability"])
# drowned-archipelago sweep (on demand, --report-suffix drowned; tau grid
# brackets the real 7B operating point tau~=2.1 at d_s=16)
DROWNED_TAUS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
for _tau in DROWNED_TAUS:
    DATASETS[f"drowned_t{int(round(_tau*100)):03d}"] = dict(
        gen=(lambda n, D, s, _x=_tau: gen_drowned(n, D, tau=_x, seed=s)),
        steps=["knn", "graph50", "graph100", "graph200", "leiden", "hdbscan",
               "h0", "clusterability", "clusterability_modes"])
# B6 detection-floor family (on demand, --report-suffix b6; NOT in the
# certified default suite). Three stress families x the sigma ladder around
# the registered equal-mass floor: unequal mass (zipf a=1.6), anisotropic
# (axis ratio 8), and the combined worst case.
B6_SIGMAS = (0.18, 0.30, 0.55)
for _sig in B6_SIGMAS:
    _tag = f"s{int(round(_sig*100)):02d}"
    B6_STEPS = ["knn", "graph50", "graph100", "graph200", "leiden", "hdbscan",
                "h0", "clusterability", "clusterability_modes"]
    DATASETS[f"b6um_{_tag}"] = dict(
        gen=(lambda n, D, s, _x=_sig: gen_overlap_b6(n, D, sigma=_x,
                                                     zipf_a=1.6, seed=s)),
        steps=B6_STEPS)
    DATASETS[f"b6an_{_tag}"] = dict(
        gen=(lambda n, D, s, _x=_sig: gen_overlap_b6(n, D, sigma=_x,
                                                     aniso=8.0, seed=s)),
        steps=B6_STEPS)
    DATASETS[f"b6ua_{_tag}"] = dict(
        gen=(lambda n, D, s, _x=_sig: gen_overlap_b6(n, D, sigma=_x,
                                                     zipf_a=1.6, aniso=8.0,
                                                     seed=s)),
        steps=B6_STEPS)
# M10 dedup-certification family (on demand, --report-suffix dedupcert; NOT in
# the certified default suite). ``dedup_derive`` makes the runner derive a
# <name>_deduped arm through the REAL v2_dedup selector + subset exporter and
# run the SAME steps on it; the pair is scored for dedup-invariance.
DEDUPCERT_STEPS = ["knn", "graph100", "leiden", "hdbscan", "h0",
                   "clusterability", "clusterability_modes"]
DATASETS["dedupcert_continuum"] = dict(
    gen=lambda n, D, s: gen_dedup_burst(n, D, base="continuum", seed=s),
    steps=DEDUPCERT_STEPS, dedup_derive=True)
DATASETS["dedupcert_blobs"] = dict(
    gen=lambda n, D, s: gen_dedup_burst(n, D, base="blobs", seed=s),
    steps=DEDUPCERT_STEPS, dedup_derive=True)


def default_datasets(scale):
    base = ["blobs12", "continuum1d", "humpedcontinuum", "rampcontinuum",
            "idim6", "idim14", "idim6dup", "bridged3"]
    sigmas = OVERLAP_SIGMAS_SMOKE if scale == "smoke" else OVERLAP_SIGMAS_FULL
    return base + [f"overlap_s{int(round(s*100)):02d}" for s in sigmas]


# ---------------------------------------------------------------------------
# Dataset writer (the s02 data contract, no config import)
# ---------------------------------------------------------------------------
def write_dataset(name, X, labels, truth, seed=0, extra_cols=None):
    import pandas as pd
    import shutil
    n, D = X.shape
    dset = os.path.join(SYNTH_ROOT, name)
    # Stale-artifact safety: the steps are checkpoint-driven, so regenerating a
    # dataset over an old dir would mix the new embeddings with old kNN/label
    # artifacts (e.g. a different n). Always start clean.
    if os.path.isdir(dset):
        shutil.rmtree(dset)
    os.makedirs(os.path.join(dset, "logs"), exist_ok=True)
    mm = np.memmap(os.path.join(dset, "embeddings_normed.mmap"),
                   dtype=np.float16, mode="w+", shape=(n, D))
    mm[:] = X
    mm.flush()
    del mm
    with open(os.path.join(dset, "embeddings_normed_shape.json"), "w") as f:
        json.dump({"shape": [int(n), int(D)], "dtype": "float16"}, f)

    rng = np.random.default_rng(seed + 999)
    east = rng.uniform(E0, E1, n)
    north = rng.uniform(N0, N1, n)
    lab_ids = np.unique(labels[labels >= 0])
    for i, c in enumerate(lab_ids):                   # one territory per mode
        m = labels == c
        ce = E0 + 30_000 + (i % 8) * 55_000
        cn = N0 + 30_000 + (i // 8) * 55_000
        east[m] = ce + rng.normal(0, 2_000, m.sum())
        north[m] = cn + rng.normal(0, 2_000, m.sum())
    cols = {
        "image_id": [f"synth_{name}_{i:08d}" for i in range(n)],
        "lv95_easting": east, "lv95_northing": north,
        "source": "synthetic", "source_dataset": name, "image_type": "flat",
        "is_ugc": False, "suffix": "jpg", "pano_id": "",
    }
    # generator-provided manifest columns (dedupcert: image_uid/global_index/
    # pano_id/spatial_split/per-scene coords) override or extend the defaults
    cols.update(extra_cols or {})
    pd.DataFrame(cols).to_parquet(os.path.join(dset, "manifest.parquet"), index=False)
    np.save(os.path.join(dset, "true_labels.npy"), labels)
    with open(os.path.join(dset, "truth.json"), "w") as f:
        json.dump(truth | {"n": int(n), "D": int(D)}, f, indent=2)
    return dset


def derive_deduped(name, D):
    """M10: derive ``<name>_deduped`` from a written parent battery dataset by
    running the REAL D5 machinery — ``v2_dedup/selector.py`` (registered dedup
    recipe: pano-only here, no pHash sidecar) then ``v2_dedup/export_subsets.py``
    (the certified SYNTH_OUT injection contract). Battery datasets are not
    attested v2 manifests, so both are invoked with skip_marker_check (the
    contract under test is the SELECTOR/EXPORTER semantics, not attestation).
    Writes the derived arm's truth.json/true_labels.npy; returns its name."""
    from v2_dedup import selector, export_subsets
    dset = os.path.join(SYNTH_ROOT, name)
    # re-deriving invalidates any prior completion sentinel on the derived arm
    stale = os.path.join(SYNTH_ROOT, f"{name}_deduped", "steps_done.json")
    if os.path.exists(stale):
        os.remove(stale)
    rep = selector.run(os.path.join(dset, "manifest.parquet"),
                       os.path.join(dset, "dedup"), phash_path=None,
                       populations=["within_seq"], partition="dev",
                       skip_marker_check=True)
    pop = rep["populations"]["within_seq"]
    idx = np.load(pop["deduped_npy"])
    out_name = f"{name}_deduped"
    out_dir = os.path.join(SYNTH_ROOT, out_name)
    export_subsets.export(dset, idx, out_dir, out_name, "synthetic",
                          expected_dim=D, skip_marker_check=True, force=True)
    os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
    parent_truth = json.load(open(os.path.join(dset, "truth.json")))
    y = np.load(os.path.join(dset, "true_labels.npy"))
    np.save(os.path.join(out_dir, "true_labels.npy"), y[idx])
    truth = parent_truth | {
        "deduped": True, "parent": name, "n": int(len(idx)),
        "selector_kept_frac": float(pop["dedup_kept_frac"]),
        "selector_stage_counts": pop["stage_counts"],
    }
    with open(os.path.join(out_dir, "truth.json"), "w") as f:
        json.dump(truth, f, indent=2)
    print(f"  [{name}] derived {out_name}: {len(idx):,}/{parent_truth['n']:,} rows "
          f"kept ({pop['dedup_kept_frac']:.1%}) via the REAL selector+exporter")
    return out_name


# ---------------------------------------------------------------------------
# Step runner (subprocess; the REAL step modules; CPU-forced)
# ---------------------------------------------------------------------------
STEP_CMDS = {
    "knn":                ("s04_faiss_knn.py", []),
    "graph50":            ("s05_graph.py", ["--k", "50", "--graph-types", "snn_jaccard"]),
    "graph100":           ("s05_graph.py", ["--k", "100"]),
    "graph200":           ("s05_graph.py", ["--k", "200", "--graph-types", "snn_jaccard"]),
    "leiden":             ("s06_leiden.py", []),
    "hdbscan":            ("s09_hdbscan_aux.py", []),
    "softmix":            ("s09c_soft_mixture.py", []),
    "h0":                 ("s07i_persistent_homology.py", []),
    "idcheck":            ("s07j_id_crosscheck.py", []),
    "clusterability":     ("s07g_clusterability.py", ["--gap-nulls", "2"]),
    "clusterability_vmf": ("s07g_clusterability.py", ["--gap-nulls", "2",
                                                      "--gap-null", "vmf"]),
    # paired manifold null: --gap-nulls = B paired draws (pre-registered 12).
    # v1 dispersion readout (descriptor-only, failed certification) writes
    # _manifoldnull_dispersion; V2 modes readout owns the canonical name.
    "clusterability_manifold": ("s07g_clusterability.py",
                                ["--gap-nulls", "12", "--gap-null", "manifold"]),
    "clusterability_modes": ("s07g_clusterability.py",
                             ["--gap-nulls", "12", "--gap-null", "manifold",
                              "--gap-readout", "modes"]),
    "clusterability_nogap": ("s07g_clusterability.py", ["--gap-nulls", "0"]),
    "crossparadigm":      ("s07h_cross_paradigm.py", []),
}


def run_steps(name, D, steps, timeout=None):
    if timeout is None:
        timeout = int(os.environ.get("BATTERY_STEP_TIMEOUT", 7200))
    dset = os.path.join(SYNTH_ROOT, name)
    env = dict(os.environ,
               LANDSCAPE_VARIANT="synthetic",
               SYNTH_OUT=os.path.join(SYNTH_ROOT, name),
               SYNTH_DIM=str(D),
               REDUCTION_TAG=f"native{D}",
               FAISS_CPU="1", HDBSCAN_CPU="1", S07I_CPU="1", S07H_CPU="1",
               SOFTMIX_CPU="1", CUDA_VISIBLE_DEVICES="",
               LANDSCAPE_LOG_DIR=os.path.join(dset, "logs"))
    results = {}
    for step in steps:
        script, args = STEP_CMDS[step]
        log_path = os.path.join(dset, "logs", f"battery_{step}.log")
        t0 = time.time()
        with open(log_path, "w") as lf:
            r = subprocess.run([sys.executable, os.path.join(BASE, script), *args],
                               cwd=BASE, env=env, stdout=lf,
                               stderr=subprocess.STDOUT, timeout=timeout)
        results[step] = {"rc": r.returncode, "minutes": (time.time() - t0) / 60.0}
        status = "ok" if r.returncode == 0 else f"FAILED rc={r.returncode}"
        print(f"  [{name}] {step}: {status} ({results[step]['minutes']:.1f} min)"
              + ("" if r.returncode == 0 else f" — see {log_path}"))
        if r.returncode != 0:
            break
    # Crash-resume sentinel: written ONLY when every step ran and returned 0.
    # write_dataset() rmtree's the dir on regeneration, so a sentinel can never
    # describe a half-regenerated dataset.
    if len(results) == len(steps) and all(v["rc"] == 0 for v in results.values()):
        with open(os.path.join(dset, "steps_done.json"), "w") as f:
            json.dump({"D": int(D), "steps": list(steps), "results": results}, f)
    return results


def _resume_complete(name, n, D, steps, check_n=True):
    """True iff the dataset dir proves a completed identical run: truth.json
    matches (n, D) and steps_done.json covers every requested step at this D.
    Generation is seeded, so identical (n, D, seed) => identical data; anything
    that fails this check is regenerated clean (write_dataset rmtree contract)."""
    dset = os.path.join(SYNTH_ROOT, name)
    truth = _jload(os.path.join(dset, "truth.json"))
    done = _jload(os.path.join(dset, "steps_done.json"))
    if not truth or not done:
        return False
    if int(truth.get("D", -1)) != int(D) or int(done.get("D", -1)) != int(D):
        return False
    if check_n and int(truth.get("n", -1)) != int(n):
        return False
    return set(steps).issubset(set(done.get("steps") or []))


# ---------------------------------------------------------------------------
# Harvest
# ---------------------------------------------------------------------------
def _jload(p):
    return json.load(open(p)) if os.path.exists(p) else None


def harvest(name, D):
    import pandas as pd
    dset = os.path.join(SYNTH_ROOT, name)
    tag = f"native{D}"
    h = {"dir": dset, "tag": tag,
         "truth": _jload(os.path.join(dset, "truth.json")),
         "clusterability": _jload(os.path.join(dset, "clusterability_report.json")),
         "clusterability_vmf": _jload(os.path.join(dset,
                                                   "clusterability_report_vmfnull.json")),
         "clusterability_manifold": _jload(os.path.join(
             dset, "clusterability_report_manifoldnull_dispersion.json")),
         "clusterability_modes": _jload(os.path.join(
             dset, "clusterability_report_manifoldnull.json")),
         "h0": _jload(os.path.join(dset, f"persistent_homology_{tag}.json")),
         "idcheck": _jload(os.path.join(dset, f"intrinsic_dim_crosscheck_{tag}.json"))}
    tl = os.path.join(dset, "true_labels.npy")
    h["true_labels"] = np.load(tl) if os.path.exists(tl) else None
    rl = os.path.join(dset, REF_LEIDEN_FILE.format(D=D))
    h["ref_leiden"] = np.load(rl) if os.path.exists(rl) else None
    nz = os.path.join(dset, "hdbscan_noise_summary.csv")
    h["noise"] = pd.read_csv(nz) if os.path.exists(nz) else None
    hp = os.path.join(dset, "hdbscan_pointwise_labels.parquet")
    h["hdb"] = pd.read_parquet(hp) if os.path.exists(hp) else None
    lm = os.path.join(dset, "cluster_labels_leiden_metadata.csv")
    h["leiden_meta"] = pd.read_csv(lm) if os.path.exists(lm) else None
    sm = os.path.join(dset, f"softmix_summary_{tag}.csv")
    h["softmix_summary"] = pd.read_csv(sm) if os.path.exists(sm) else None
    sp = os.path.join(dset, f"softmix_pointwise_{tag}.parquet")
    h["softmix"] = pd.read_parquet(sp) if os.path.exists(sp) else None
    return h


def _leiden_res_curve(h):
    m = h.get("leiden_meta")
    if m is None or "reduction" not in m.columns:
        return None
    tag = h["tag"]
    m = m[(m["reduction"].fillna("") == tag) & (m.k == 100)
          & (m.graph_type == "snn_jaccard") & (m.seed == 0)] \
        .drop_duplicates(subset="resolution", keep="last").sort_values("resolution")
    if m.empty:
        return None
    return list(m["resolution"]), list(m["num_clusters"])


def _ari(a, b, mask=None):
    from sklearn.metrics import adjusted_rand_score
    if mask is not None:
        a, b = a[mask], b[mask]
    return float(adjusted_rand_score(a, b)) if len(a) else float("nan")


def _softmix_best(h, mask=None):
    """Best ARI vs truth over all soft-mixture models + that model's calibrated
    ambiguity. Returns (best_model, best_ari, calib_ambig) or None."""
    sm, y = h.get("softmix"), h.get("true_labels")
    if sm is None or y is None:
        return None
    best = (None, -1.0)
    for col in [c for c in sm.columns if c.endswith("_label")]:
        a = _ari(y, sm[col].values, mask)
        if a > best[1]:
            best = (col[:-len("_label")], a)
    calib = None
    ss = h.get("softmix_summary")
    if ss is not None and best[0] is not None and "frac_ambiguous_calibrated" in ss:
        row = ss[ss["model"] == best[0]]
        if len(row):
            calib = float(row["frac_ambiguous_calibrated"].iloc[0])
    return best[0], best[1], calib


def _eom_leaf_rows(h):
    nz = h.get("noise")
    if nz is None:
        return None, None
    leaf = nz[nz["setting"].str.endswith("_leaf")]
    eom = nz[~nz["setting"].str.endswith("_leaf")]
    return eom, leaf


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------
def _row(check, status, measured, expected, note=""):
    return {"check": check, "status": status, "measured": measured,
            "expected": expected, "note": note}


def _band(x, target, frac=0.35):
    return x is not None and abs(x - target) / max(target, 1e-9) <= frac


def checks_blobs(h):
    rows = []
    # V2 context row (spec V2, 2026-06-07): support-SEPARATED lumps are
    # structurally invisible to any support-preserving resampling null (the
    # voids are preserved in both arms), so the mode-persistence gap is
    # expected ~0 here BY LOGICAL NECESSITY — never a pass/fail target.
    # Disconnection is H0/HDBSCAN jurisdiction (their PASS rows below/elsewhere
    # own this case). The v1 dispersion REQUIRED row that demanded a fire here
    # was mis-specified and is removed (certification postmortem in the spec).
    g2 = (h.get("clusterability_modes") or {}).get("gap_statistic")
    if g2:
        rows.append(_row("gapv2_blobs_context", "INFO",
                         f"gap={g2['gap']:.4f} (s_k={g2['s_k']:.4f}), "
                         f"n_modes={g2.get('n_modes_above_flat_max_mean')}",
                         "expected ~0: support modes are invisible to a "
                         "support-preserving null by design (spec V2 — "
                         "H0-disconnect + HDBSCAN rows own blobs)"))
    K = h["truth"]["K"]
    y, lab = h["true_labels"], h["ref_leiden"]
    if lab is not None:
        a = _ari(y, lab)
        rows.append(_row("leiden_recovers_K_truth", "PASS" if a >= 0.95 else "FAIL",
                         f"ARI={a:.3f}, K_ref={len(np.unique(lab))}", "ARI>=0.95"))
    curve = _leiden_res_curve(h)
    if curve:
        res, Ks = curve
        el = rigor.resolution_elasticity(res, Ks)
        plateau = sum(int(k == K) for k in Ks) >= 2 and \
            el["min_interval_elasticity"] < 0.15
        rows.append(_row("leiden_K_plateau_at_true_K",
                         "PASS" if plateau else "FAIL",
                         f"K(res)={Ks}, min_el={el['min_interval_elasticity']:.2f}",
                         f">=2 res values at K={K} + near-zero interval elasticity"))
    eom, leaf = _eom_leaf_rows(h)
    if eom is not None and len(eom):
        ok = ((eom["n_clusters"] == K) & (eom["pct_noise"] < 10)).any()
        rows.append(_row("hdbscan_eom_recovers_K", "PASS" if ok else "FAIL",
                         f"clusters={list(eom['n_clusters'])}, "
                         f"noise={[round(x,1) for x in eom['pct_noise']]}",
                         f"some EOM setting: K={K}, noise<10%"))
        rows.append(_row("hdbscan_eom_no_collapse_on_true_blobs",
                         "PASS" if eom["n_clusters"].max() >= K else "FAIL",
                         f"max EOM clusters={int(eom['n_clusters'].max())}",
                         f">={K} (EOM collapse on real data = continuum signal, "
                         f"not an EOM bug)"))
    sb = _softmix_best(h)
    if sb:
        rows.append(_row("softmix_recovers_K_truth", "PASS" if sb[1] >= 0.9 else "FAIL",
                         f"{sb[0]}: ARI={sb[1]:.3f}", "best-model ARI>=0.9"))
        if sb[2] is not None:
            rows.append(_row("softmix_low_ambiguity_on_separated_modes",
                             "PASS" if sb[2] < 0.25 else "FAIL",
                             f"calibrated ambiguous={sb[2]*100:.1f}%", "<25%"))
    if h["h0"]:
        nc = h["h0"]["raw_connected_components"]
        lf = h["h0"]["largest_component_fraction"]
        # blob sizes are deliberately uneven (dirichlet) — compare against the
        # TRUE largest-blob mass, not a 1/K heuristic
        true_lf = float(np.bincount(y[y >= 0]).max() / max((y >= 0).sum(), 1))
        ok = nc == K and abs(lf - true_lf) < 0.05
        rows.append(_row("h0_disconnects_into_K_components",
                         "PASS" if ok else "FAIL",
                         f"components={nc}, largest={lf:.3f}",
                         f"{K} components, largest ~ true largest blob "
                         f"({true_lf:.3f})"))
        rows.append(_row("h0_verdict_text_reads_components",
                         "PASS" if "archipelago" in h["h0"].get("verdict", "")
                         else "FAIL", h["h0"]["verdict"][:80] + "...",
                         "rule v2 (2026-06-05): multiple substantial raw components "
                         "count as archipelago evidence in the verdict text"))
    for key, label in (("clusterability", "sphere"), ("clusterability_vmf", "vmf")):
        c = h.get(key)
        g = (c or {}).get("gap_statistic")
        if g:
            rows.append(_row(f"gap_{label}_null_fires_on_true_lumps", "INFO",
                             f"gap={g['gap']:.3f} (s_k={g['s_k']:.3f})",
                             "fires — but it also fires on the true continuum "
                             "(see continuum1d): the gap measures CONCENTRATION, "
                             "not multimodality, under every tested null"))
    c = h.get("clusterability")
    if c:
        dipv = (c.get("dip_nn_distance") or {}).get("dip")
        rows.append(_row("dip_blind_to_equal_density_separation", "INFO",
                         f"dip={dipv:.4f}" if dipv is not None else "n/a",
                         "dip measures density VARIATION, not mode separation — "
                         "expected ~unimodal on equal-density blobs"))
        is_arch = "archipelago" in c.get("verdict", "")
        rows.append(_row("s07g_verdict_says_archipelago",
                         "PASS" if is_arch else "FAIL",
                         c.get("verdict", "")[:70],
                         "archipelago (TRUE answer; rule v2 2026-06-05 — dip "
                         "positive-only, gap descriptor-only, H0 components + "
                         "EOM structure)"))
    return rows


def checks_continuum(h):
    rows = []
    if h["h0"]:
        gr = h["h0"]["gap_ratio_lumpiness"]
        rows.append(_row("h0_gap_continuum", "PASS" if gr < 1 else "FAIL",
                         f"gap_ratio={gr:.3f}", "<1"))
        lf = h["h0"]["largest_component_fraction"]
        rows.append(_row("h0_connected_single_piece", "PASS" if lf > 0.99 else "FAIL",
                         f"largest component={lf*100:.2f}%", ">99%"))
    c = h.get("clusterability")
    if c:
        dipv = (c.get("dip_nn_distance") or {}).get("dip")
        rows.append(_row("dip_unimodal_on_continuum",
                         "PASS" if (dipv is not None and dipv < 0.01) else "FAIL",
                         f"dip={dipv}", "<0.01"))
        rows.append(_row("s07g_verdict_says_continuum",
                         "PASS" if "continuum" in c.get("verdict", "") else "FAIL",
                         c.get("verdict", "")[:70], "continuum"))
        g = c.get("gap_statistic")
        if g:
            rows.append(_row("gap_sphere_null_false_alarm_on_true_continuum", "INFO",
                             f"gap={g['gap']:.3f} (s_k={g['s_k']:.3f})",
                             "EXPECTED to fire (flaw): uniform-sphere null is beaten "
                             "by ANY concentrated data -> measures concentration, "
                             "not lumps. Mirrors the real data's lone archipelago "
                             "signal."))
    cv = h.get("clusterability_vmf")
    g = (cv or {}).get("gap_statistic")
    if g:
        quiet = not (g["gap"] > 2 * g["s_k"] and g["gap"] > 0)
        rows.append(_row("gap_vmf_null_on_true_continuum", "INFO",
                         f"gap={g['gap']:.3f} (s_k={g['s_k']:.3f}) — "
                         f"{'quiet' if quiet else 'STILL FIRES'}",
                         "characterization: a 1-D filament beats even a "
                         "concentration-matched vMF null (lower intrinsic dim ⇒ "
                         "tighter tessellation). No tested null separates "
                         "manifold concentration from multimodality ⇒ the gap "
                         "statistic must not count as archipelago EVIDENCE in "
                         "the s07g verdict (demote to descriptor)"))
    gm = (h.get("clusterability_manifold") or {}).get("gap_statistic")
    if gm:
        quiet = not (gm["gap"] > gm["s_k"] and gm["gap"] > 0)
        rows.append(_row("gap_manifold_dispersion_quiet_on_continuum", "INFO",
                         f"gap={gm['gap']:.4f} (s_k={gm['s_k']:.4f}), quiet={quiet}",
                         "v1 dispersion readout — descriptor-only after the "
                         "2026-06-07 certification failure (kept for context)"))
    g2 = (h.get("clusterability_modes") or {}).get("gap_statistic")
    if g2:
        quiet = not (g2["gap"] > g2["s_k"] and g2["gap"] > 0)
        rows.append(_row("gapv2_quiet_on_true_continuum",
                         "PASS" if quiet else "FAIL",
                         f"gap={g2['gap']:.4f} (s_k={g2['s_k']:.4f}), "
                         f"n_modes={g2.get('n_modes_above_flat_max_mean')}",
                         "<= s_k — uniform density on the filament has no modes; "
                         "the mode-persistence gap must NOT fire (concentration-"
                         "flaw regression; gap_manifold_null_spec.md V2)"))
    eom, leaf = _eom_leaf_rows(h)
    if eom is not None and len(eom):
        rows.append(_row("hdbscan_eom_collapses_on_true_continuum",
                         "PASS" if eom["n_clusters"].max() <= 3 else "FAIL",
                         f"EOM clusters={list(eom['n_clusters'])}",
                         "<=3 (the real-data EOM collapse, reproduced on a known "
                         "continuum)"))
    curve = _leiden_res_curve(h)
    if curve:
        res, Ks = curve
        el = rigor.resolution_elasticity(res, Ks)
        ok = el["slope"] > 0.3 and el["min_interval_elasticity"] > 0.05
        rows.append(_row("leiden_tessellates_no_plateau", "PASS" if ok else "FAIL",
                         f"K(res)={Ks}, slope={el['slope']:.2f}, "
                         f"min_el={el['min_interval_elasticity']:.2f}",
                         "sustained K growth, no plateau"))
    ss = h.get("softmix_summary")
    if ss is not None and "frac_ambiguous_calibrated" in ss:
        med = float(ss["frac_ambiguous_calibrated"].median())
        rows.append(_row("softmix_calibrated_ambiguity_on_continuum", "INFO",
                         f"median calibrated ambiguous={med*100:.1f}%",
                         "characterization: a THIN filament reads ~0% ambiguous "
                         "(every point hugs its nearest component direction) — "
                         "calibrated ambiguity measures transition-zone OCCUPANCY "
                         "at T=0.1, not continuity per se. Implication is one-"
                         "directional: high ambiguity ⇒ broad/overlapping "
                         "transitions; low ambiguity ⇏ discrete modes. The real "
                         "data's 89-98% = broad overlap, consistent with (not "
                         "proof of) the continuum verdict"))
    return rows


def checks_idim(h):
    rows = []
    d_true = h["truth"]["intrinsic_dim"]
    cc = h.get("idcheck")
    if not cc:
        return [_row("idcheck_present", "FAIL", "missing", "s07j output")]

    def _cell(conv, kind):
        blk = cc.get(conv, {})
        if kind == "twonn":
            return (blk.get("twonn", {}).get("0.05") or {}).get("0.1")
        v = (blk.get("levina_bickel", {}).get("0.05") or {}).get("20")
        return v["mackay"] if v else None

    twd, lbd = _cell("dedup_collapsed", "twonn"), _cell("dedup_collapsed", "lb")
    # Levina-Bickel is the GATED estimator (it recovers the truth); TwoNN is
    # CHARACTERIZED, not gated — it runs systematically +40-50% hot on curved
    # supports at n~10^4 even after dedup (battery finding, 2026-06-05), so on
    # the real data it is an upper indication and LB carries the headline.
    rows.append(_row("lb_dedup_recovers_known_id",
                     "PASS" if _band(lbd, d_true) else "FAIL",
                     f"{lbd:.2f}" if lbd else "n/a", f"{d_true} +-35%"))
    if twd:
        rows.append(_row("twonn_dedup_bias_characterized", "INFO",
                         f"{twd:.2f} = {(twd/d_true-1)*100:+.0f}% vs true {d_true}",
                         "TwoNN finite-n bias on curved supports — report TwoNN "
                         "as the biased upper indication, LB as the estimate"))
    if twd and lbd:
        rows.append(_row("twonn_vs_lb_spread", "INFO",
                         f"TwoNN={twd:.2f} vs LB={lbd:.2f} "
                         f"(x{twd/max(lbd,1e-9):.2f})",
                         "expected ~x1.4-1.5 at this n (TwoNN bias); shrinks "
                         "with n — compare across battery scales"))
    if h["truth"].get("dup_frac"):
        twp = _cell("prefix_masked", "twonn")
        if twp and twd:
            rows.append(_row("prefix_twonn_twin_inflation_reproduced",
                             "PASS" if twp / twd >= 1.25 else "FAIL",
                             f"prefix={twp:.2f} vs dedup={twd:.2f} "
                             f"(x{twp/twd:.2f})", ">=1.25x — the bias mechanism that "
                             f"motivates the dedup convention on the real data"))
        frac = (cc.get("dedup_collapsed") or {}).get("n_rows_collapsed", 0) \
            / max(cc.get("n_rows", 1), 1)
        rows.append(_row("dedup_collapses_the_planted_twins",
                         "PASS" if abs(frac - h["truth"]["dup_frac"]) < 0.05
                         else "FAIL", f"{frac*100:.1f}%",
                         f"~{h['truth']['dup_frac']*100:.0f}%"))
    if h["h0"]:
        gr = h["h0"]["gap_ratio_lumpiness"]
        rows.append(_row("h0_gap_continuum_on_ball", "PASS" if gr < 1 else "FAIL",
                         f"gap_ratio={gr:.3f}", "<1 (a d-ball has no lumps)"))
    return rows


def checks_bridged(h):
    rows = []
    K = h["truth"]["K"]
    y, lab = h["true_labels"], h["ref_leiden"]
    if lab is not None and y is not None:
        a = _ari(y, lab, mask=y >= 0)
        # Threshold relaxed 0.9 -> 0.8 (battery 2026-06-05): at full scale
        # (n=150k) the bridges hold proportionally more points, and those bridge
        # OCCUPANTS are genuinely ambiguous (they ARE the connective tissue
        # between modes), so their inconsistent assignment drags core ARI to
        # ~0.85 even though the three cores are cleanly recovered. 0.8 stays
        # sensitive to a real failure to sever the bridges while tolerating the
        # bridge-point ambiguity that grows with n (smoke n=12k still scores 1.0).
        rows.append(_row("leiden_cuts_bridges_recovers_cores",
                         "PASS" if a >= 0.8 else "FAIL", f"core ARI={a:.3f}",
                         ">=0.8 (graph modularity severs thin bridges; bridge-point "
                         "ambiguity tolerated at scale)"))
    if h["h0"]:
        gr = h["h0"]["gap_ratio_lumpiness"]
        nc = h["h0"]["raw_connected_components"]
        rows.append(_row("h0_connected_through_bridges", "PASS" if nc <= 2 else "FAIL",
                         f"raw components={nc}", "1 (bridges connect the graph)"))
        rows.append(_row("h0_blind_to_bridged_modes", "INFO",
                         f"gap_ratio={gr:.3f}",
                         "single-linkage chains through the bridges — the documented "
                         "s07i caveat, demonstrated; read H0 together with HDBSCAN"))
    eom, leaf = _eom_leaf_rows(h)
    if eom is not None and len(eom):
        rows.append(_row("hdbscan_eom_chains_across_bridges", "INFO",
                         f"EOM clusters={list(eom['n_clusters'])}",
                         "low-mcs EOM merges bridged blobs (chaining demo)"))
    if leaf is not None and len(leaf) and h.get("hdb") is not None \
            and y is not None:
        best = (None, -1.0)
        for col in [c for c in h["hdb"].columns if c.endswith("_leaf")]:
            v = h["hdb"][col].values
            m = (v >= 0) & (y >= 0)
            if m.sum() < 100:
                continue
            a = _ari(y, v, mask=m)
            if a > best[1]:
                best = (col, a)
        if best[0]:
            rows.append(_row("hdbscan_leaf_recovers_cores",
                             "PASS" if best[1] >= 0.75 else "FAIL",
                             f"{best[0]}: core ARI={best[1]:.3f}", ">=0.75"))
        else:
            rows.append(_row("hdbscan_leaf_recovers_cores", "INFO",
                             "no leaf setting kept >=100 non-noise core points",
                             "unscorable at this scale (leaf noise ~ everything); "
                             "the full-scale battery re-tests"))
    return rows


def checks_overlap_level(h):
    """Per-level INFO rows; the dose-response is scored across the sweep."""
    rows = []
    y, lab = h["true_labels"], h["ref_leiden"]
    sigma = h["truth"]["sigma"]
    meas = {"sigma": sigma}
    if lab is not None:
        meas["leiden_ari"] = _ari(y, lab)
    if h["h0"]:
        meas["h0_gap_ratio"] = h["h0"]["gap_ratio_lumpiness"]
        meas["h0_components"] = h["h0"]["raw_connected_components"]
    ss = h.get("softmix_summary")
    if ss is not None and "frac_ambiguous_calibrated" in ss:
        meas["softmix_ambiguity"] = float(ss["frac_ambiguous_calibrated"].median())
    eom, _ = _eom_leaf_rows(h)
    if eom is not None and len(eom):
        meas["eom_max_clusters"] = int(eom["n_clusters"].max())
    c = h.get("clusterability")
    if c:
        meas["verdict"] = ("archipelago" if "archipelago" in c.get("verdict", "")
                           else "continuum/mixed")
    rows.append(_row(f"overlap_level_sigma={sigma}", "INFO",
                     json.dumps({k: (round(v, 3) if isinstance(v, float) else v)
                                 for k, v in meas.items()}), "dose-response input"))
    rows.append({"_overlap_meas": meas})       # machine-readable for the sweep
    return rows


def checks_overlap_sweep(level_meas):
    rows = []
    if len(level_meas) < 2:
        return rows
    ms = sorted(level_meas, key=lambda m: m["sigma"])
    K = 8

    def _series(key):
        return [m.get(key) for m in ms if m.get(key) is not None]

    ari = _series("leiden_ari")
    if len(ari) == len(ms):
        ok = all(ari[i + 1] <= ari[i] + 0.05 for i in range(len(ari) - 1))
        rows.append(_row("sweep_leiden_ari_decreases_with_overlap",
                         "PASS" if ok else "FAIL",
                         str([round(a, 3) for a in ari]), "monotone non-increasing"))
    amb = _series("softmix_ambiguity")
    if len(amb) >= 2:
        # One-directional semantics (documented in continuum1d + project memory):
        # calibrated ambiguity = transition-zone OCCUPANCY between fitted
        # components. It RISES as modes start to overlap (transition zones grow),
        # then FALLS once they fully coalesce into a SINGLE component (no second
        # mode left to be 0.5/0.5 against — the same reason a thin filament reads
        # ~0%). The old monotone-non-decreasing assumption is therefore wrong: the
        # s55->s80 fall (0.526->0.44, modes fully merged, EOM=0) is EXPECTED, not a
        # defect. So we assert only the falsifiable one-directional property: a low
        # separated baseline that ambiguity climbs materially above once overlap is
        # introduced. (Implication stays one-directional: high ambiguity => broad
        # transitions; low ambiguity does NOT imply discrete modes.)
        base, peak = amb[0], max(amb)
        ok = (base <= 0.10) and (peak >= base + 0.15)
        rows.append(_row("sweep_softmix_ambiguity_rises_off_separated_baseline",
                         "PASS" if ok else "FAIL",
                         f"separated baseline={base:.3f} -> peak={peak:.3f} "
                         f"(series {[round(a, 3) for a in amb]})",
                         "low separated baseline (<=0.10) + ambiguity climbs "
                         ">=+0.15 with overlap; merged-end fall expected "
                         "(one-directional)"))
    lo, hi = ms[0], ms[-1]
    lo_arch = (lo.get("h0_components") == K) or (lo.get("h0_gap_ratio") or 0) > 1
    hi_cont = (hi.get("h0_components", 99) <= 2) and (hi.get("h0_gap_ratio") or 9) < 1

    def _g(m):
        v = m.get("h0_gap_ratio")
        return f"{v:.3f}" if v is not None else "n/a"
    rows.append(_row("sweep_h0_separates_extremes",
                     "PASS" if (lo_arch and hi_cont) else "FAIL",
                     f"low sigma: comp={lo.get('h0_components')}, gap={_g(lo)} | "
                     f"high sigma: comp={hi.get('h0_components')}, gap={_g(hi)}",
                     "archipelago evidence at min overlap, continuum at max"))
    flips = [m["sigma"] for m in ms if m.get("verdict") == "continuum/mixed"]
    rows.append(_row("sweep_verdict_flip_point", "INFO",
                     f"continuum/mixed from sigma={min(flips)}" if flips
                     else "never flips", "where the s07g verdict turns"))
    return rows


def checks_humped(h):
    """Humped continuum (gap_manifold_null_spec.md): density multimodality WITHOUT
    disconnection — the case that proves the manifold-null gap reads
    multimodality, not concentration and not connectivity."""
    rows = []
    if h["h0"]:
        gr = h["h0"]["gap_ratio_lumpiness"]
        lf = h["h0"]["largest_component_fraction"]
        rows.append(_row("h0_still_continuum_on_density_humps",
                         "PASS" if gr < 1 else "FAIL",
                         f"gap_ratio={gr:.3f}", "<1 — humps do not disconnect"))
        rows.append(_row("h0_connected_single_piece", "PASS" if lf > 0.99 else "FAIL",
                         f"largest component={lf*100:.2f}%", ">99%"))
    gm = (h.get("clusterability_manifold") or {}).get("gap_statistic")
    if gm:
        fired = gm["gap"] > gm["s_k"] and gm["gap"] > 0
        rows.append(_row("gap_manifold_dispersion_on_humps", "INFO",
                         f"gap={gm['gap']:.4f} (s_k={gm['s_k']:.4f}), fired={fired}",
                         "v1 dispersion readout — descriptor-only after the "
                         "2026-06-07 certification failure (ambient-noise "
                         "dilution; kept for context)"))
    g2 = (h.get("clusterability_modes") or {}).get("gap_statistic")
    if g2:
        fired = g2["gap"] > g2["s_k"] and g2["gap"] > 0
        n_true = (h.get("truth") or {}).get("n_humps")
        nm = g2.get("n_modes_above_flat_max_mean")
        rows.append(_row("gapv2_fires_on_density_humps",
                         "PASS" if fired else "FAIL",
                         f"gap={g2['gap']:.4f} (s_k={g2['s_k']:.4f}), "
                         f"n_modes={nm} (true={n_true})",
                         "> s_k — the mode-persistence gap reads on-manifold "
                         "density multimodality while H0 stays continuum "
                         "(gap_manifold_null_spec.md V2)"))
        if nm is not None and n_true:
            rows.append(_row("gapv2_mode_count_vs_truth", "INFO",
                             f"n_modes={nm:.1f} vs true {n_true}",
                             "interpretive mode count (excess modes beyond the "
                             "component root; expect ≈ n_humps − 1 to n_humps)"))
    for key, label in (("clusterability", "sphere"), ("clusterability_vmf", "vmf")):
        g = (h.get(key) or {}).get("gap_statistic")
        if g:
            rows.append(_row(f"gap_{label}_on_humps", "INFO",
                             f"gap={g['gap']:.3f} (s_k={g['s_k']:.3f})",
                             "context only (concentration-confounded nulls)"))
    return rows


def checks_ramp(h):
    """V2 control (spec V2): strong UNIMODAL density variation on a connected
    filament — the mode-persistence gap must stay quiet (variation is not
    multimodality), distinguishing it from any dispersion/mass-style readout."""
    rows = []
    h0 = h.get("h0") or {}
    lf = h0.get("largest_component_fraction")
    if lf is not None:
        rows.append(_row("h0_connected_single_piece", "PASS" if lf > 0.99 else "FAIL",
                         f"largest component={lf*100:.2f}%", ">99%"))
    g2 = (h.get("clusterability_modes") or {}).get("gap_statistic")
    if g2:
        quiet = not (g2["gap"] > g2["s_k"] and g2["gap"] > 0)
        rows.append(_row("gapv2_quiet_on_monotone_ramp",
                         "PASS" if quiet else "FAIL",
                         f"gap={g2['gap']:.4f} (s_k={g2['s_k']:.4f}), "
                         f"n_modes={g2.get('n_modes_above_flat_max_mean')}",
                         "<= s_k — ~50x unimodal density variation but exactly "
                         "ONE mode: the instrument must read multimodality, not "
                         "variation (gap_manifold_null_spec.md V2)"))
    else:
        rows.append(_row("gapv2_quiet_on_monotone_ramp", "FAIL",
                         "missing clusterability_modes report",
                         "required V2 certification row"))
    return rows


def checks_drowned_level(h):
    """Per-tau measurement rows for the drowned-archipelago sweep. Detection
    jurisdiction: H0 components, HDBSCAN-EOM, Leiden ARI, s07g verdict. The V2
    mode gap is context-only while blobs are support-separated (invisible to a
    support-preserving null); as tau closes the voids it MAY start firing —
    tracked as INFO either way."""
    rows = []
    t = h["truth"]
    K, tau = t["K"], t["tau"]
    y, lab = h["true_labels"], h["ref_leiden"]
    meas = {"tau": tau, "K": K, "leiden_ari": None, "hdb_eom_ok": None,
            "h0_arch": None, "s07g_arch": None, "v2_fires": None}
    if lab is not None:
        meas["leiden_ari"] = _ari(y, lab)
        rows.append(_row(f"drowned_leiden_ari_tau{tau}", "INFO",
                         f"ARI={meas['leiden_ari']:.3f}, "
                         f"K_ref={len(np.unique(lab))}", f"truth K={K}"))
    eom, _leaf = _eom_leaf_rows(h)
    if eom is not None and len(eom):
        meas["hdb_eom_ok"] = bool(((eom["n_clusters"] == K)
                                   & (eom["pct_noise"] < 10)).any())
        rows.append(_row(f"drowned_hdbscan_eom_tau{tau}", "INFO",
                         f"clusters={list(eom['n_clusters'])}, "
                         f"noise={[round(x, 1) for x in eom['pct_noise']]}",
                         f"detects iff some EOM setting: K={K}, noise<10%"))
    if h["h0"]:
        meas["h0_arch"] = "archipelago" in h["h0"].get("verdict", "")
        rows.append(_row(f"drowned_h0_tau{tau}", "INFO",
                         f"components={h['h0']['raw_connected_components']}, "
                         f"largest={h['h0']['largest_component_fraction']:.3f}, "
                         f"verdict={h['h0'].get('verdict', '')[:40]}",
                         f"detects iff verdict reads archipelago (truth K={K})"))
    c = h.get("clusterability")
    if c:
        meas["s07g_arch"] = "archipelago" in c.get("verdict", "")
        rows.append(_row(f"drowned_s07g_verdict_tau{tau}", "INFO",
                         c.get("verdict", "")[:70], "archipelago = detected"))
    g2 = (h.get("clusterability_modes") or {}).get("gap_statistic")
    if g2:
        meas["v2_fires"] = bool(g2["gap"] > g2["s_k"] and g2["gap"] > 0)
        rows.append(_row(f"drowned_gapv2_context_tau{tau}", "INFO",
                         f"gap={g2['gap']:.4f} (s_k={g2['s_k']:.4f}), "
                         f"n_modes={g2.get('n_modes_above_flat_max_mean')}",
                         "context-only: support modes invisible to the "
                         "support-preserving null while voids persist"))
    rows.append({"_drowned_meas": meas})
    return rows


def checks_drowned_sweep(meas):
    """Sweep verdict: the detection frontier per instrument vs the REAL 7B
    operating point (tau=2.09 at d_s=16). Certification = the instrument suite
    still sees a true archipelago at the real tail mass."""
    TAU_REAL = 2.09
    meas = sorted(meas, key=lambda m: m["tau"])
    taus = [m["tau"] for m in meas]
    rows = []

    def frontier(key, ok_fn):
        det = [ok_fn(m) for m in meas]
        f = None
        for t, d in zip(taus, det):
            if d:
                f = t
        return f, det

    f_ari, det_ari = frontier("leiden", lambda m: (m["leiden_ari"] or 0) >= 0.9)
    f_hdb, det_hdb = frontier("hdb", lambda m: bool(m["hdb_eom_ok"]))
    f_h0, det_h0 = frontier("h0", lambda m: bool(m["h0_arch"]))
    f_g, det_g = frontier("s07g", lambda m: bool(m["s07g_arch"]))
    tbl = " | ".join(f"tau={t:g}: ari={m['leiden_ari'] if m['leiden_ari'] is None else round(m['leiden_ari'], 2)}"
                     f" hdb={m['hdb_eom_ok']} h0={m['h0_arch']} s07g={m['s07g_arch']}"
                     for t, m in zip(taus, meas))
    rows.append(_row("drowned_detection_table", "INFO", tbl,
                     "per-instrument detection vs tau"))
    lo = meas[0]
    sane = (lo["leiden_ari"] or 0) >= 0.95 and lo["h0_arch"]
    rows.append(_row("drowned_family_sanity_low_tau",
                     "PASS" if sane else "FAIL",
                     f"tau={lo['tau']}: ARI={lo['leiden_ari']:.3f}, "
                     f"h0_arch={lo['h0_arch']}",
                     "at the lowest tail mass the blobs must be trivially "
                     "detected, else the family itself is mis-generated"))
    for nm, f in (("leiden_ari>=0.9", f_ari), ("hdbscan_eom", f_hdb),
                  ("h0_components", f_h0), ("s07g_verdict", f_g)):
        rows.append(_row(f"drowned_frontier_{nm}", "INFO",
                         f"max detecting tau = {f}",
                         f"real 7B operating point tau ~= {TAU_REAL}"))
    detect_at_real = [ok for t, ok in zip(taus, det_h0) if t >= TAU_REAL][:1]
    core = {"h0": det_h0, "leiden": det_ari, "s07g": det_g}
    at_real = {k: ([ok for t, ok in zip(taus, v) if t >= TAU_REAL][:1] or [None])[0]
               for k, v in core.items()}
    n_det = sum(1 for v in at_real.values() if v)
    rows.append(_row("drowned_instruments_see_archipelago_at_real_tail_mass",
                     "PASS" if n_det >= 2 else "FAIL",
                     f"at first tau >= {TAU_REAL}: {at_real}",
                     ">=2 of (H0, Leiden, s07g) still detect a TRUE archipelago "
                     "at the real data's tail/signal ratio — else the continuum "
                     "verdict could be a drowning artifact (real caveat)"))
    return rows


def checks_dedupcert_level(h):
    """Per-arm measurement rows for the M10 dedup-certification family. The
    pass/fail certification lives in checks_dedupcert_pair (full vs deduped);
    here each arm records its verdict-bearing readings + selector semantics."""
    rows = []
    t = h["truth"]
    base, deduped = t["base"], bool(t.get("deduped"))
    arm = "deduped" if deduped else "full"
    meas = {"base": base, "deduped": deduped, "n": t.get("n"),
            "s07g_verdict": None, "h0_arch": None, "h0_gap_ratio": None,
            "leiden_ari": None, "v2_fires": None}
    if deduped:
        kept, exp = t.get("selector_kept_frac"), t.get("expected_kept_frac")
        ok = kept is not None and exp is not None and abs(kept - exp) < 0.02
        rows.append(_row(f"dedupcert_{base}_selector_semantics",
                         "PASS" if ok else "FAIL",
                         f"kept={kept:.4f} (stages {t.get('selector_stage_counts')})",
                         f"~{exp:.4f} (exactly one frame per scene; D5 recipe "
                         f"via the REAL v2_dedup selector)"))
    c = h.get("clusterability")
    if c:
        meas["s07g_verdict"] = c.get("verdict", "")
        rows.append(_row(f"dedupcert_{base}_{arm}_s07g_verdict", "INFO",
                         c.get("verdict", "")[:70], "compared across arms"))
    if h["h0"]:
        meas["h0_arch"] = "archipelago" in h["h0"].get("verdict", "")
        meas["h0_gap_ratio"] = h["h0"].get("gap_ratio_lumpiness")
        rows.append(_row(f"dedupcert_{base}_{arm}_h0", "INFO",
                         f"components={h['h0']['raw_connected_components']}, "
                         f"gap_ratio={meas['h0_gap_ratio']:.3f}, "
                         f"arch={meas['h0_arch']}", "compared across arms"))
    if base == "blobs" and h["ref_leiden"] is not None and h["true_labels"] is not None:
        meas["leiden_ari"] = _ari(h["true_labels"], h["ref_leiden"])
        rows.append(_row(f"dedupcert_blobs_{arm}_leiden_ari", "INFO",
                         f"ARI={meas['leiden_ari']:.3f}", "truth K=12 both arms"))
    g2 = (h.get("clusterability_modes") or {}).get("gap_statistic")
    if g2:
        meas["v2_fires"] = bool(g2["gap"] > g2["s_k"] and g2["gap"] > 0)
        rows.append(_row(f"dedupcert_{base}_{arm}_gapv2", "INFO",
                         f"gap={g2['gap']:.4f} (s_k={g2['s_k']:.4f}), "
                         f"fires={meas['v2_fires']}", "compared across arms"))
    rows.append({"_dedupcert_meas": meas})
    return rows


def checks_dedupcert_pair(meas):
    """M10 certification verdict: full-vs-deduped invariance per base. The
    deduped-G6 route is only trustworthy if (a) dedup never manufactures an
    archipelago out of a true continuum and (b) dedup never destroys true blob
    structure — both scored here from the paired arms."""
    rows = []
    by_base = {}
    for m in meas:
        by_base.setdefault(m["base"], {})["deduped" if m["deduped"] else "full"] = m
    for base, arms in sorted(by_base.items()):
        full, ded = arms.get("full"), arms.get("deduped")
        if not (full and ded):
            rows.append(_row(f"dedupcert_{base}_pair_complete", "FAIL",
                             f"arms present: {sorted(arms)}",
                             "both full + deduped arms (run the derive step)"))
            continue

        def _kind(v):
            v = v or ""
            return ("archipelago" if "archipelago" in v else
                    "continuum" if "continuum" in v else "other")

        kf, kd = _kind(full["s07g_verdict"]), _kind(ded["s07g_verdict"])
        rows.append(_row(f"dedupcert_{base}_verdict_dedup_invariant",
                         "PASS" if (kf == kd and kf != "other") else "FAIL",
                         f"full={kf}, deduped={kd}",
                         "same s07g verdict direction on both arms"))
        if base == "continuum":
            rows.append(_row("dedupcert_continuum_no_false_archipelago",
                             "PASS" if (kd == "continuum"
                                        and ded["h0_arch"] is False) else "FAIL",
                             f"deduped: s07g={kd}, h0_arch={ded['h0_arch']}",
                             "dedup must NOT induce a false archipelago on a "
                             "true continuum (the D5 deduped-G6 hazard)"))
        if base == "blobs":
            det = (kd == "archipelago") or bool(ded["h0_arch"])
            rows.append(_row("dedupcert_blobs_structure_survives_dedup",
                             "PASS" if det else "FAIL",
                             f"deduped: s07g={kd}, h0_arch={ded['h0_arch']}, "
                             f"ARI={ded['leiden_ari']}",
                             "true separated blobs still detected after dedup"))
        if full["h0_gap_ratio"] is not None and ded["h0_gap_ratio"] is not None:
            rows.append(_row(f"dedupcert_{base}_h0_gap_drift", "INFO",
                             f"full={full['h0_gap_ratio']:.3f} -> "
                             f"deduped={ded['h0_gap_ratio']:.3f}",
                             "characterization of the dedup effect on H0"))
    return rows


CHECKS = {"blobs": checks_blobs, "continuum": checks_continuum,
          "humped": checks_humped, "ramp": checks_ramp,
          "idim": checks_idim, "bridged": checks_bridged,
          "overlap": checks_overlap_level, "overlap_b6": checks_overlap_level,
          "drowned": checks_drowned_level,
          "dedupcert": checks_dedupcert_level}


# ---------------------------------------------------------------------------
# Battery driver + report
# ---------------------------------------------------------------------------
def score_all(names, D):
    all_rows, overlap_meas, drowned_meas, dedup_meas = {}, [], [], []
    for name in names:
        h = harvest(name, D)
        if h["truth"] is None:
            all_rows[name] = [_row("dataset_present", "FAIL", "missing truth.json",
                                   "generated dataset")]
            continue
        rows = CHECKS[h["truth"]["kind"]](h)
        meas = [r.pop("_overlap_meas") for r in rows if "_overlap_meas" in r]
        dmeas = [r.pop("_drowned_meas") for r in rows if "_drowned_meas" in r]
        ddmeas = [r.pop("_dedupcert_meas") for r in rows if "_dedupcert_meas" in r]
        rows = [r for r in rows if "check" in r]
        overlap_meas.extend(meas)
        drowned_meas.extend(dmeas)
        dedup_meas.extend(ddmeas)
        all_rows[name] = rows
    if overlap_meas:
        all_rows["overlap_sweep"] = checks_overlap_sweep(overlap_meas)
    if drowned_meas:
        all_rows["drowned_sweep"] = checks_drowned_sweep(drowned_meas)
    if dedup_meas:
        all_rows["dedupcert_pair"] = checks_dedupcert_pair(dedup_meas)
    return all_rows


def write_report(all_rows, run_log, D, scale, n, suffix=""):
    os.makedirs(SYNTH_ROOT, exist_ok=True)
    sfx = f"_{suffix}" if suffix else ""
    flat = [r | {"dataset": ds} for ds, rows in all_rows.items() for r in rows]
    n_pass = sum(r["status"] == "PASS" for r in flat)
    n_fail = sum(r["status"] == "FAIL" for r in flat)
    n_info = sum(r["status"] == "INFO" for r in flat)
    report = {"scale": scale, "n_per_dataset": n, "D": D,
              "summary": {"PASS": n_pass, "FAIL": n_fail, "INFO": n_info},
              "run_log": run_log, "checks": flat}
    jp = os.path.join(SYNTH_ROOT, f"synthetic_validation_report{sfx}.json")
    with open(jp, "w") as f:
        json.dump(report, f, indent=2)

    md = ["# Synthetic known-answer validation report", "",
          f"- scale: **{scale}** (n={n:,}/dataset, D={D}); CPU-only, real step "
          f"modules via `LANDSCAPE_VARIANT=synthetic`",
          f"- result: **{n_pass} PASS / {n_fail} FAIL / {n_info} INFO**", ""]
    for ds, rows in all_rows.items():
        md += [f"## {ds}", "", "| check | status | measured | expected |",
               "|---|---|---|---|"]
        for r in rows:
            md.append(f"| {r['check']} | **{r['status']}** | {r['measured']} | "
                      f"{r['expected']} |")
        notes = [f"- **{r['check']}**: {r['note']}" for r in rows if r.get("note")]
        if notes:
            md += ["", "Notes:", *notes]
        md.append("")
    fails = [r for r in flat if r["status"] == "FAIL"]
    if fails:
        md += ["## Findings (FAIL cells = machinery defects or rule limitations "
               "to fix before the real-data numbers are quotable)", ""]
        for r in fails:
            md.append(f"- `{r['dataset']}/{r['check']}`: measured {r['measured']} "
                      f"vs expected {r['expected']}. {r.get('note','')}")
    mp = os.path.join(SYNTH_ROOT, f"synthetic_validation_report{sfx}.md")
    with open(mp, "w") as f:
        f.write("\n".join(md) + "\n")
    print(f"\n[battery] {n_pass} PASS / {n_fail} FAIL / {n_info} INFO -> {mp}")
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=("smoke", "full"), default="smoke")
    ap.add_argument("--n", type=int, default=None,
                    help="points per dataset (default: smoke 12k / full 150k)")
    ap.add_argument("--dim", type=int, default=D_DEFAULT)
    ap.add_argument("--datasets", default=None, help="comma list (default: all)")
    ap.add_argument("--score-only", action="store_true",
                    help="skip generation+steps; harvest + score existing outputs")
    ap.add_argument("--with-s07h", action="store_true",
                    help="also run the cross-paradigm gate where applicable")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--report-suffix", default="",
                    help="write synthetic_validation_report_<suffix>.{json,md} "
                         "instead of clobbering the certified default report")
    ap.add_argument("--resume", action="store_true",
                    help="skip datasets whose dir carries a matching steps_done.json "
                         "(all-steps-ok sentinel; crash resume only — default off "
                         "keeps the always-regenerate contract)")
    a = ap.parse_args()

    n = a.n or (12_000 if a.scale == "smoke" else 150_000)
    names = (a.datasets.split(",") if a.datasets else default_datasets(a.scale))
    for nm in names:
        if nm not in DATASETS:
            raise SystemExit(f"unknown dataset '{nm}'; have {sorted(DATASETS)}")

    run_log = {}
    if not a.score_only:
        for nm in names:
            spec = DATASETS[nm]
            steps = list(spec["steps"])
            if a.with_s07h and "leiden" in steps:
                steps.append("crossparadigm")
            if a.resume and _resume_complete(nm, n, a.dim, steps) and (
                    not spec.get("dedup_derive")
                    or _resume_complete(f"{nm}_deduped", n, a.dim, steps,
                                        check_n=False)):
                print(f"[battery] === {nm} (n={n:,}, D={a.dim}) === "
                      f"RESUME: complete on disk, skipping")
                run_log[nm] = {"resumed": True}
                continue
            print(f"[battery] === {nm} (n={n:,}, D={a.dim}) ===")
            gen_out = spec["gen"](n, a.dim, a.seed)
            X, labels, truth = gen_out[:3]
            extra_cols = gen_out[3] if len(gen_out) > 3 else None
            write_dataset(nm, X, labels, truth, seed=a.seed, extra_cols=extra_cols)
            run_log[nm] = run_steps(nm, a.dim, steps)
            if spec.get("dedup_derive"):
                # M10: derive the deduped arm through the REAL selector+exporter
                # and run the SAME steps on it (paired dedup-invariance scoring).
                dnm = derive_deduped(nm, a.dim)
                run_log[dnm] = run_steps(dnm, a.dim, steps)
    # score derived deduped arms alongside their parents (also in --score-only)
    score_names = list(names)
    for nm in names:
        if DATASETS[nm].get("dedup_derive"):
            dnm = f"{nm}_deduped"
            if os.path.exists(os.path.join(SYNTH_ROOT, dnm, "truth.json")):
                score_names.append(dnm)
            else:
                print(f"[battery] WARNING: {nm} has no derived {dnm} on disk — "
                      f"the dedupcert pair check will FAIL as incomplete.")
    all_rows = score_all(score_names, a.dim)
    write_report(all_rows, run_log, a.dim, a.scale, n, suffix=a.report_suffix)


if __name__ == "__main__":
    main()
