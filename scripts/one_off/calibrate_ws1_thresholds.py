"""
WS1 threshold calibration  (run BEFORE the first real WS1 run; CPU-only)
=========================================================================
Derives the two ws1_preregistration.yaml knobs that are measurable without
circularity, and writes them back into the yaml with dated provenance:

A. curvature_gap_min  — INSTRUMENT SEMANTICS, calibrated on the synthetic
   known-answer battery's generators: flat linear manifolds of known ID
   (idim6, idim14 — rank90 ≈ ID ⇒ gap ≈ small) vs the curved harmonics
   manifold (continuum1d — TwoNN ≈ 1-2 but high linear rank ⇒ gap large).
   Registered rule: midpoint between the flat p95 and curved p5 gap.

B. n_floor_min — ESTIMATOR QUALITY (auxiliary statistic, not the hypothesis):
   for the largest cantons, treat the full-sample leading-m residual subspace
   (in the s18 frame, G removed) as truth; subsample at an n grid and measure
   the median principal angle to truth. Registered rule: smallest n with
   median angle < 10 deg at m = max(subspace_m_sensitivity). Requires
   s17+s18 for the calibration variant (default 7b).

Usage:
  conda run -n baukultur_vpr python scripts/one_off/calibrate_ws1_thresholds.py \
      [--part A|B|both] [--variant 7b]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

import numpy as np

BASE = "/home/jubooz/landscape_signatures"
GP = os.path.join(BASE, "graph_pipeline")
sys.path.insert(0, GP)
YAML_PATH = os.path.join(BASE, "config", "ws1_preregistration.yaml")


def _load_yaml():
    import yaml
    with open(YAML_PATH) as f:
        return yaml.safe_load(f)


def _patch_yaml(key, value, provenance):
    """Replace `key: <old>` with the calibrated value + a dated provenance line."""
    with open(YAML_PATH) as f:
        txt = f.read()
    stamp = time.strftime("%F")
    line = f"{key}: {value}  # CALIBRATED {stamp} — {provenance}"
    new, n = re.subn(rf"(?m)^{key}:.*$", line, txt, count=1)
    assert n == 1, f"key {key} not found in yaml"
    with open(YAML_PATH, "w") as f:
        f.write(new)
    print(f"[calibrate] yaml <- {line}")


# ---------------------------------------------------------------------------
def part_a(seeds=(0, 1, 2), n=20_000, D=64, n_eval=1000, reps=8):
    """Curvature-gap separator from the battery's own generators."""
    import rigor
    sys.path.insert(0, GP)
    import synthetic_validation as sv

    def gap_samples(X, rng):
        out = []
        for _ in range(reps):
            sub = X[rng.choice(len(X), n_eval, replace=False)].astype(np.float64)
            twonn = rigor.twonn_intrinsic_dimension(sub, seed=0)
            Z = sub - sub.mean(0, keepdims=True)
            w = np.linalg.eigvalsh((Z.T @ Z) / (len(Z) - 1))[::-1]
            w = np.maximum(w, 0)
            cum = np.cumsum(w) / max(w.sum(), 1e-12)
            rank90 = int(np.searchsorted(cum, 0.90) + 1)
            out.append(rank90 - twonn)
        return out

    flat, curved = [], []
    for s in seeds:
        rng = np.random.default_rng(1000 + s)
        for name in ("idim6", "idim14"):
            X, _ = _gen(sv, name, n, D, s)
            flat += gap_samples(X, rng)
        # Purpose-built CURVED testbeds: low ambient noise (noise must be << the
        # curvature radius or TwoNN reads the noise ball, not the manifold — the
        # battery's continuum1d at sigma=0.05 fails exactly that way, measured
        # gap ~ -24) and enough harmonics that the 1-D curve FILLS many linear
        # dims (TwoNN ~1-2, rank90 ~harmonics -> strongly positive gap).
        for n_h in (8, 16):
            X, _l, _t = sv.gen_continuum(n, D, sigma=0.005, n_harmonics=n_h, seed=s)
            curved += gap_samples(X, rng)
    flat = np.asarray(flat)
    curved = np.asarray(curved)
    sep = float((np.percentile(flat, 95) + np.percentile(curved, 5)) / 2.0)
    rep = {"flat_gaps": {"median": float(np.median(flat)),
                         "p95": float(np.percentile(flat, 95)), "n": len(flat)},
           "curved_gaps": {"median": float(np.median(curved)),
                           "p5": float(np.percentile(curved, 5)), "n": len(curved)},
           "separator": sep,
           "separable": bool(np.percentile(curved, 5) > np.percentile(flat, 95))}
    print(f"[calibrate A] flat gap median={np.median(flat):.1f} (p95="
          f"{np.percentile(flat,95):.1f}); curved median={np.median(curved):.1f} "
          f"(p5={np.percentile(curved,5):.1f}) -> separator={sep:.1f} "
          f"(separable={rep['separable']})")
    if rep["separable"]:
        _patch_yaml("curvature_gap_min", round(sep, 1),
                    "flat(idim6,idim14) p95 vs curved(low-noise 8/16-harmonic curves, "
                    f"sigma=0.005) p5 midpoint, n_eval={n_eval}, reps={reps}x{len(seeds)} seeds")
    else:
        print("[calibrate A] WARNING: distributions overlap — yaml NOT patched; "
              "inspect before registering")
    return rep


def _gen(sv, name, n, D, seed):
    # battery generators return (X float32 L2-normed, labels, truth)
    g = sv.DATASETS[name]["gen"]
    X, _labels, _truth = g(n, D, seed)
    return X, sv.DATASETS[name]


# ---------------------------------------------------------------------------
def part_b(variant, n_cantons=4, m=None, grid=(500, 1000, 2000, 4000, 8000, 16000),
           reps=5, angle_deg=10.0, chunk=200_000):
    """n_floor from subspace-estimation error vs n on the largest cantons."""
    os.environ["LANDSCAPE_VARIANT"] = variant
    import importlib
    import config
    importlib.reload(config)
    import pandas as pd
    from scipy.linalg import subspace_angles
    pre = _load_yaml()
    m = m or max(pre["subspace_m_sensitivity"])
    tag = {"7b": "native4096", "vith16plus": "native1280",
           "vjepa2": "native1664"}[variant]
    os.environ["REDUCTION_TAG"] = tag

    fz = np.load(os.path.join(config.OUTPUT_DIR, f"ws1_global_frame_{tag}.npz"))
    mean = fz["mean"].astype(np.float32)
    comps = fz["components"].astype(np.float32)
    r = int(fz["r"])
    c_G = int(pre["c_G"])
    units = pd.read_parquet(os.path.join(config.OUTPUT_DIR, "ws1_units.parquet"),
                            columns=["canton"])
    emb = config.load_reduced(tag)
    vc = units.canton.value_counts()
    cantons = list(vc.index[:n_cantons])
    print(f"[calibrate B] variant={variant} r={r} m={m} cantons={cantons}")

    rng = np.random.default_rng(int(pre.get("seed", 42)))
    rows_by_canton = units.groupby("canton", observed=True).indices
    results = {}
    for ct in cantons:
        idx = np.asarray(rows_by_canton[ct])
        # full-sample residual covariance (stream) = TRUTH
        S = np.zeros((r, r), np.float64)
        mu = np.zeros(r, np.float64)
        srt = np.sort(idx)
        for s in range(0, len(srt), chunk):
            X = np.asarray(emb[srt[s:s + chunk]], dtype=np.float32)
            Z = ((X - mean) @ comps.T).astype(np.float64)
            mu += Z.sum(0)
            S += Z.T @ Z
        mu /= len(srt)
        cov = (S / len(srt) - np.outer(mu, mu))[c_G:, c_G:]
        w, V = np.linalg.eigh(cov)
        F_true = V[:, ::-1][:, :m]
        # subsampled estimates (single gather of the union keeps IO sane)
        need = sorted({n for n in grid if n < len(idx)})
        per_n = {}
        samp_union = np.sort(rng.choice(idx, size=min(max(need) * reps, len(idx)),
                                        replace=False))
        Xu = np.asarray(emb[samp_union], dtype=np.float32)
        Zu = ((Xu - mean) @ comps.T).astype(np.float64)[:, c_G:]
        for n_s in need:
            angs = []
            for _ in range(reps):
                Zc = Zu[rng.choice(len(Zu), n_s, replace=False)]
                Zc = Zc - Zc.mean(0, keepdims=True)
                wv, Vv = np.linalg.eigh((Zc.T @ Zc) / (n_s - 1))
                F_hat = Vv[:, ::-1][:, :m]
                angs.append(np.degrees(np.median(subspace_angles(F_true, F_hat))))
            per_n[n_s] = float(np.median(angs))
        results[str(ct)] = per_n
        print(f"  {ct} (n={len(idx):,}): " +
              ", ".join(f"n={k}:{v:.1f}°" for k, v in per_n.items()))

    # registered rule: smallest n whose ACROSS-canton median angle < angle_deg
    all_n = sorted({n for d in results.values() for n in d})
    med_curve = {n: float(np.median([d[n] for d in results.values() if n in d]))
                 for n in all_n}
    passing = [n for n in all_n if med_curve[n] < angle_deg]
    n_floor = int(passing[0]) if passing else None
    rep = {"variant": variant, "m": m, "rule_deg": angle_deg,
           "per_canton": results, "median_curve": med_curve, "n_floor": n_floor}
    print(f"[calibrate B] median angle curve: {med_curve} -> n_floor={n_floor}")
    if n_floor:
        _patch_yaml("n_floor_min", n_floor,
                    f"median principal angle <{angle_deg}deg vs full-canton subspace "
                    f"at m={m}, {n_cantons} largest cantons x {reps} reps, variant={variant}")
    else:
        print("[calibrate B] WARNING: no grid point passes — yaml NOT patched")
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["A", "B", "both"], default="both")
    ap.add_argument("--variant", default="7b")
    args = ap.parse_args()
    out = {}
    if args.part in ("A", "both"):
        out["A_curvature"] = part_a()
    if args.part in ("B", "both"):
        out["B_n_floor"] = part_b(args.variant)
    p = os.path.join(GP, "ws1_calibration_report.json")
    with open(p, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[calibrate] wrote {p}")
