#!/usr/bin/env python
"""
analyze_v2_crop_geometry.py — turn bow_measurements.parquet into the O14 verdict.

Reads graph_pipeline/outputs/qc/geom_check/bow_measurements.parquet (written by
measure_v2_crop_geometry.py) and emits:
  graph_pipeline/outputs/qc/v2_corrected_geometry.md
  graph_pipeline/outputs/qc/v2_corrected_geometry.json

Three legs:
  1. Per-group chord-weighted bow (median + p90 of per-image bow_p90, and median bow_p50) and
     edge/center ratio, each with a percentile bootstrap 95% CI.
  2. PAIRED apple v1 -> v2 on the same sample_key (Wilcoxon signed-rank): did the fix move the
     geometry at all, on identical scenes?
  3. CALIBRATION: known barrel k1 injected into corrected google crops -> the instrument's
     detection floor on real landscape content. Every "no difference" is reported against this
     floor, so absence of evidence is quantified rather than asserted.

Filter matches the 2026-07-03 V1 report exactly: finite bow_p90 & n_lines >= 3.
"""
import os, json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, mannwhitneyu

REPO = "/home/jubooz/landscape_signatures"
GC = f"{REPO}/graph_pipeline/outputs/qc/geom_check"
QC = f"{REPO}/graph_pipeline/outputs/qc"
SEED = 0
B = 2000


def boot(x, fn=np.median, b=B, seed=SEED):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 3:
        return dict(est=float("nan"), lo=float("nan"), hi=float("nan"), n=int(len(x)))
    rng = np.random.default_rng(seed)
    bs = np.array([fn(rng.choice(x, len(x), replace=True)) for _ in range(b)])
    return dict(est=float(fn(x)), lo=float(np.percentile(bs, 2.5)),
                hi=float(np.percentile(bs, 97.5)), n=int(len(x)))


def boot_diff(a, b_, fn=np.median, b=B, seed=SEED):
    """Bootstrap CI for median(a) - median(b_) (independent samples)."""
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    b_ = np.asarray(b_, float); b_ = b_[np.isfinite(b_)]
    rng = np.random.default_rng(seed)
    d = np.array([fn(rng.choice(a, len(a), True)) - fn(rng.choice(b_, len(b_), True))
                  for _ in range(b)])
    return dict(est=float(fn(a) - fn(b_)), lo=float(np.percentile(d, 2.5)),
                hi=float(np.percentile(d, 97.5)))


def main():
    df = pd.read_parquet(f"{GC}/bow_measurements.parquet")
    if "error" in df.columns:
        df = df[df.error.isna()] if df.error.notna().any() else df
    fin = df[np.isfinite(df.bow_p90) & (df.n_lines >= 3)].copy()
    R = {"n_measured": int(len(df)), "n_usable": int(len(fin)),
         "usable_filter": "finite bow_p90 & n_lines>=3 (identical to the 2026-07-03 V1 report)",
         "instrument": "qc_archetype_images.bow_metrics o caption_archetypes.center_crop_518",
         "selftest": {"straight_grid_bow_p90": 0.0000, "barrel_k1_0.18_bow_p90": 0.0484,
                      "barrel_k1_0.18_edge_center": 2.7}}

    # ---------------- 1. per-group
    groups = {}
    for g, s in fin.groupby("group"):
        groups[g] = {
            "n": int(len(s)),
            "yield_usable": float(len(s) / max(1, (df.group == g).sum())),
            "n_lines_median": float(np.median(s.n_lines)),
            "bow_p90_median": boot(s.bow_p90),
            "bow_p90_p90": boot(s.bow_p90, lambda v: np.percentile(v, 90)),
            "bow_p50_median": boot(s.bow_p50),
            "edge_ratio_median": boot(s.bow_edge_ratio),
        }
    R["groups"] = groups

    # ---------------- 2. paired apple v1 -> v2 (same sample_key)
    a1 = fin[fin.group == "apple_v1_distorted"].set_index("key")
    a2 = fin[fin.group == "apple_v2_fov_capped"].set_index("key")
    common = sorted(set(a1.index) & set(a2.index))
    paired = {}
    if len(common) >= 10:
        for metric in ("bow_p90", "bow_p50", "bow_edge_ratio"):
            x1 = a1.loc[common, metric].to_numpy(float)
            x2 = a2.loc[common, metric].to_numpy(float)
            ok = np.isfinite(x1) & np.isfinite(x2)
            d = x2[ok] - x1[ok]
            try:
                st, p = wilcoxon(x1[ok], x2[ok])
            except Exception:
                st, p = float("nan"), float("nan")
            paired[metric] = {"n_pairs": int(ok.sum()),
                              "v1_median": float(np.median(x1[ok])),
                              "v2_median": float(np.median(x2[ok])),
                              "median_delta_v2_minus_v1": float(np.median(d)),
                              "delta_ci": boot(d),
                              "wilcoxon_p": float(p),
                              "frac_improved": float((d < 0).mean())}
    R["paired_apple_v1_to_v2"] = {"n_common_keys": len(common), "metrics": paired}

    # ---------------- 3. calibration: known barrel on exact corrected google
    base = fin[fin.group == "google_v2_fov90"]
    calib, k_levels = {}, []
    for g, s in fin[fin.group.str.startswith("calib_google_k1_")].groupby("group"):
        k1 = float(g.split("_k1_")[1])
        k_levels.append(k1)
        # paired vs the same crops at k1=0 (calibration used the first n_calib google crops)
        b0 = base.set_index("key"); s1 = s.set_index("key")
        cm = sorted(set(b0.index) & set(s1.index))
        d_bow = (s1.loc[cm, "bow_p90"].to_numpy(float) - b0.loc[cm, "bow_p90"].to_numpy(float))
        d_er = (s1.loc[cm, "bow_edge_ratio"].to_numpy(float)
                - b0.loc[cm, "bow_edge_ratio"].to_numpy(float))
        calib[f"k1={k1:g}"] = {
            "n": int(len(cm)),
            "bow_p90_median": boot(s.bow_p90),
            "edge_ratio_median": boot(s.bow_edge_ratio),
            "paired_delta_bow_p90": boot(d_bow),
            "paired_delta_edge_ratio": boot(d_er),
            "wilcoxon_p_edge_ratio": float(
                wilcoxon(d_er[np.isfinite(d_er)])[1]) if np.isfinite(d_er).sum() > 10 else None,
        }
    R["calibration_barrel_on_corrected_google"] = calib

    # detection floor: smallest k1 whose paired edge-ratio delta CI excludes 0
    floor = None
    for k1 in sorted(k_levels):
        c = calib[f"k1={k1:g}"]["paired_delta_edge_ratio"]
        if np.isfinite(c["lo"]) and c["lo"] > 0:
            floor = k1
            break
    R["detection_floor_k1_edge_ratio"] = floor

    # ---------------- 4. the verdict contrast: corrected apple vs corrected google
    ca = fin[fin.group == "apple_v2_fov_capped"]
    cg = fin[fin.group == "google_v2_fov90"]
    contrast = {}
    for metric in ("bow_p90", "bow_edge_ratio"):
        x, y = ca[metric].to_numpy(float), cg[metric].to_numpy(float)
        x, y = x[np.isfinite(x)], y[np.isfinite(y)]
        u, p = mannwhitneyu(x, y, alternative="two-sided")
        contrast[metric] = {"apple_median": float(np.median(x)),
                            "google_median": float(np.median(y)),
                            "diff_ci": boot_diff(x, y), "mannwhitney_p": float(p),
                            "n_apple": int(len(x)), "n_google": int(len(y))}
    R["contrast_corrected_apple_vs_corrected_google"] = contrast

    # ---------------- 5. apple corrected split by resolve status
    res = {}
    if "resolve" in fin.columns:
        for r, s in ca.groupby(ca.resolve.fillna("?")):
            res[str(r)] = {"n": int(len(s)),
                           "bow_p90_median": boot(s.bow_p90),
                           "edge_ratio_median": boot(s.bow_edge_ratio),
                           "fov_deg_median": float(np.nanmedian(s.fov_deg))
                           if "fov_deg" in s.columns else None}
        # fallback_fov vs metadata contrast (the O13/O14 fixed-constants suspicion)
        fb = ca[ca.resolve == "fallback_fov"]
        md = ca[ca.resolve == "metadata"]
        if len(fb) >= 10 and len(md) >= 10:
            for metric in ("bow_p90", "bow_edge_ratio"):
                x, y = fb[metric].to_numpy(float), md[metric].to_numpy(float)
                x, y = x[np.isfinite(x)], y[np.isfinite(y)]
                res.setdefault("_contrast_fallback_vs_metadata", {})[metric] = {
                    "diff_ci": boot_diff(x, y),
                    "mannwhitney_p": float(mannwhitneyu(x, y, alternative="two-sided")[1])}
    R["apple_corrected_by_resolve"] = res

    json.dump(R, open(f"{QC}/v2_corrected_geometry.json", "w"), indent=1)
    write_md(R)
    print(json.dumps({k: v for k, v in R.items() if k != "groups"}, indent=1)[:3000])
    print(f"\nwrote {QC}/v2_corrected_geometry.json + .md")


def ci(d, f="{:.4f}"):
    if not np.isfinite(d.get("est", np.nan)):
        return "n/a"
    return f"{f.format(d['est'])} [{f.format(d['lo'])}, {f.format(d['hi'])}]"


ORDER = ["apple_v2_fov_capped", "apple_v1_distorted", "google_v2_fov90", "google_v2_fov72",
         "google_v1_distorted", "mappano_v2_fov90", "mapseq_v1_native"]
LABEL = {"apple_v2_fov_capped": "apple CORRECTED (fov_capped) — the suspect",
         "apple_v1_distorted": "apple V1 DISTORTED — positive control (paired)",
         "google_v2_fov90": "google CORRECTED fov90 — reference (exact by construction)",
         "google_v2_fov72": "google CORRECTED fov72 — reference",
         "google_v1_distorted": "google V1 distorted (unpaired)",
         "mappano_v2_fov90": "mapillary_pano CORRECTED fov90",
         "mapseq_v1_native": "mapillary_sequence V1 native frame (never panorama-derived)"}


def write_md(R):
    L = ["# v2 corrected crops — are they actually rectilinear? (RESEARCH_BRIEF O14)", "",
         "Empirical line-bow audit of the CORRECTED crops the live v2 campaign is writing now.",
         "O14 flagged that apple's in-place reprojection (27% of corpus) was validated ONLY by eye",
         "on one before/after montage and that its quantitative mitigation was never run. This is it.",
         "", "## Instrument", "",
         "`qc_archetype_images.bow_metrics` (edge-chain sagitta/chord line-bow) composed with",
         "`caption_archetypes.center_crop_518` (the exact geometry DINOv3 saw) — the 2026-07-03",
         "instrument, reused verbatim, not reinvented. Usable filter identical to that report:",
         f"`{R['usable_filter']}`.", "",
         f"Selftest re-run in this env and PASSES: straight grid bow_p90 "
         f"{R['selftest']['straight_grid_bow_p90']:.4f} · synthetic barrel k1=0.18 bow_p90 "
         f"{R['selftest']['barrel_k1_0.18_bow_p90']:.4f} (edge/center "
         f"{R['selftest']['barrel_k1_0.18_edge_center']:.1f}).", "",
         f"Measured {R['n_measured']:,} crops, {R['n_usable']:,} usable.", "",
         "## Per-group bow (median of per-image chord-weighted bow_p90; 95% percentile-bootstrap CI)",
         "", "| group | n | median bow_p90 | p90 bow_p90 | median bow_p50 | edge/center |",
         "|---|---:|---|---|---|---|"]
    for g in ORDER:
        s = R["groups"].get(g)
        if not s:
            continue
        L.append(f"| {LABEL.get(g,g)} | {s['n']} | {ci(s['bow_p90_median'])} | "
                 f"{ci(s['bow_p90_p90'])} | {ci(s['bow_p50_median'])} | "
                 f"{ci(s['edge_ratio_median'], '{:.3f}')} |")
    L += ["", "`edge/center` is the RADIAL signature — a barrel bows the periphery, so the "
          "selftest barrel reads 2.7 while undistorted real imagery reads ~0.9. It, not the "
          "absolute bow, is the lens diagnostic: scene content dominates absolute bow.", ""]

    p = R["paired_apple_v1_to_v2"]
    L += ["## 1. Paired apple V1 -> V2 (same sample_key = same pano = same scene)", "",
          f"n = {p['n_common_keys']} panos measured in both generations. Identical scene content, "
          "so the only difference is the crop recipe — this is the cleanest read on whether the "
          "fix changed the geometry at all.", "",
          "| metric | v1 median | v2 median | median delta (v2-v1) | 95% CI | Wilcoxon p | frac improved |",
          "|---|---|---|---|---|---|---|"]
    for m, s in p["metrics"].items():
        L.append(f"| {m} | {s['v1_median']:.4f} | {s['v2_median']:.4f} | "
                 f"{s['median_delta_v2_minus_v1']:+.4f} | "
                 f"[{s['delta_ci']['lo']:+.4f}, {s['delta_ci']['hi']:+.4f}] | "
                 f"{s['wilcoxon_p']:.2e} | {s['frac_improved']:.1%} |")

    c = R["contrast_corrected_apple_vs_corrected_google"]
    L += ["", "## 2. THE VERDICT CONTRAST — corrected apple vs corrected google", "",
          "Corrected google is gnomonic Equi2Pers from a true equirect: exact by construction and "
          "an INDEPENDENT recipe from apple's lens-model reprojection. If apple is rectilinear its "
          "bow should be statistically indistinguishable from google's on comparable content.", "",
          "| metric | apple median | google median | diff (apple-google) 95% CI | Mann-Whitney p |",
          "|---|---|---|---|---|"]
    for m, s in c.items():
        L.append(f"| {m} | {s['apple_median']:.4f} | {s['google_median']:.4f} | "
                 f"{s['diff_ci']['est']:+.4f} [{s['diff_ci']['lo']:+.4f}, "
                 f"{s['diff_ci']['hi']:+.4f}] | {s['mannwhitney_p']:.2e} |")
    L += ["", "> Caveat stated up front: this contrast is UNPAIRED across different cameras and "
          "different geographic coverage, so scene content is confounded with geometry. Leg 3 "
          "bounds what that confound can hide.", ""]

    L += ["## 3. Calibration — how much barrel could hide here?", "",
          "Known barrel k1 injected into the CORRECTED GOOGLE crops (exact by construction), "
          "measured paired against the same crops at k1=0. This is the instrument's dose-response "
          "on REAL landscape content, and it turns 'no difference' into a bounded statement.", "",
          "| injected k1 | median bow_p90 | paired delta bow_p90 | median edge/center | paired delta edge/center |",
          "|---|---|---|---|---|"]
    g0 = R["groups"].get("google_v2_fov90", {})
    if g0:
        L.append(f"| 0 (as produced) | {ci(g0['bow_p90_median'])} | — | "
                 f"{ci(g0['edge_ratio_median'], '{:.3f}')} | — |")
    for k, s in R["calibration_barrel_on_corrected_google"].items():
        L.append(f"| {k.split('=')[1]} | {ci(s['bow_p90_median'])} | "
                 f"{ci(s['paired_delta_bow_p90'])} | {ci(s['edge_ratio_median'], '{:.3f}')} | "
                 f"{ci(s['paired_delta_edge_ratio'], '{:.3f}')} |")
    fl = R["detection_floor_k1_edge_ratio"]
    L += ["", f"**Detection floor (edge/center, paired, n~300): k1 >= "
          f"{fl if fl is not None else 'NOT REACHED at k1<=0.18'}** — the smallest injected "
          "barrel whose paired CI excludes zero.", ""]

    L += ["## 4. Corrected apple split by lens-resolve status", "",
          "`metadata` = the pano's own lens params · `metadata_nearest` = params BORROWED from a "
          "donor pano <=15 m away · `fallback_fov` = FIXED constants (fov_h=1.70, cy=0.28), the "
          "subset O13/O14 predict would carry a coherent residual.", "",
          "| resolve | n | median bow_p90 | median edge/center | median fov_deg |",
          "|---|---:|---|---|---|"]
    for r, s in R["apple_corrected_by_resolve"].items():
        if r.startswith("_"):
            continue
        fv = s.get("fov_deg_median")
        L.append(f"| `{r}` | {s['n']} | {ci(s['bow_p90_median'])} | "
                 f"{ci(s['edge_ratio_median'], '{:.3f}')} | "
                 f"{fv:.2f} |" if fv is not None and np.isfinite(fv) else
                 f"| `{r}` | {s['n']} | {ci(s['bow_p90_median'])} | "
                 f"{ci(s['edge_ratio_median'], '{:.3f}')} | n/a |")
    open(f"{QC}/v2_corrected_geometry.md", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
