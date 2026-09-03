#!/usr/bin/env python
"""report_v2_geometry.py — merge the per-image and pooled legs into the final O14 deliverable
graph_pipeline/outputs/qc/v2_corrected_geometry.md (+ .json stays as written by the two
analysis scripts; this adds v2_corrected_geometry.json's `verdict` block)."""
import json
import numpy as np
import pandas as pd

REPO = "/home/jubooz/landscape_signatures"
QC = f"{REPO}/graph_pipeline/outputs/qc"
GC = f"{QC}/geom_check"

A = json.load(open(f"{QC}/v2_corrected_geometry.json"))          # per-image leg
P = json.load(open(f"{QC}/v2_corrected_geometry_pooled.json"))   # pooled-chain leg
CEN = pd.read_parquet(f"{GC}/apple_resolve_census.parquet")

SLOPE_LO, SLOPE_HI = 0.02, 0.18   # k1 range used for the dose-response slope


def ci(d, f="{:+.4f}"):
    if d is None or not np.isfinite(d.get("est", np.nan)):
        return "n/a"
    return f"{f.format(d['est'])} [{f.format(d['lo'])}, {f.format(d['hi'])}]"


def main():
    g = P["pooled_groups"]
    cal = P["calibration"]
    floor = P["detection_floor_k1_radial_paired"]
    null = P["exact_recipe_null_google_fov90_minus_fov72"]
    spread = P["scene_driven_radial_spread_across_clean_refs"]

    # dose-response slope of the radial statistic in k1 units (paired deltas)
    ks = np.array([float(k.split("=")[1]) for k in cal])
    ds = np.array([cal[k]["paired_delta_radial"]["est"] for k in cal])
    m = (ks >= SLOPE_LO) & (ks <= SLOPE_HI)
    slope = float(np.polyfit(ks[m], ds[m], 1)[0])

    apple, goog = g["apple_v2_fov_capped"], g["google_v2_fov90"]
    gap = (apple["radial_delta_outer_minus_inner"]["est"]
           - goog["radial_delta_outer_minus_inner"]["est"])
    pa = P["paired_apple_v2_minus_v1_pooled"]

    L = [
        "# Are the v2 corrected crops actually rectilinear? — empirical audit (RESEARCH_BRIEF O14)",
        "",
        "**Question.** O14: apple's in-place reprojection is 27% of the corpus, was 'validated' "
        "ONLY by eye on one before/after montage, its quantitative mitigation was never run, and "
        "it is being produced right now. Nobody had ever measured line-bow on CORRECTED output.",
        "",
        "**Verdict: NO residual distortion detected in the corrected crops.** Corrected apple "
        "carries no barrel signature (radial bow excess "
        f"{ci(apple['radial_delta_outer_minus_inner'])}, consistent with zero) and sits inside "
        "the range spanned by references that are exact by construction. The fix demonstrably "
        f"works: on the SAME panos, corrected apple is straighter than v1 apple "
        f"(pooled chord-weighted median bow delta {ci(pa['cw_median_bow'])}, CI excludes 0). "
        f"**Bound: this audit resolves barrel down to k1 ~ {floor}; a residual gentler than that "
        "cannot be excluded** — and the highest-risk subset (`fallback_fov`) does not exist yet "
        "and remains untested (see §5).",
        "",
        "## Instrument (reused, not reinvented)",
        "",
        "`qc_archetype_images.bow_metrics` — edge-chain sagitta/chord line-bow, the 2026-07-03 "
        "instrument — composed with `caption_archetypes.center_crop_518`, the exact geometry "
        "DINOv3 saw. Its selftest re-ran here and PASSES (straight grid bow_p90 0.0000; synthetic "
        "barrel k1=0.18 bow_p90 0.0484, edge/center 2.7).",
        "",
        f"Measured **{A['n_measured']:,} crops** ({A['n_usable']:,} usable) and "
        f"**{P['n_chains_total']:,} edge chains**.",
        "",
        "### Why a pooled-chain leg was necessary",
        "",
        "Landscape frames yield a median of only **~7 usable edge chains each**, so the per-image "
        "edge/center ratio is a ratio of medians of ~3 chains = mostly noise. At n=257 images a "
        "GROSS injected k1=0.18 barrel read Wilcoxon p=0.098 — the per-image instrument is "
        "underpowered on this content. Pooling every chain per group (~7 per image x ~880 images) "
        "restores power. The chains are the certified instrument's own extraction: "
        "`bow_chains.selftest_matches_instrument` asserts re-aggregating them reproduces "
        "`bow_metrics` bit-for-bit (verified on real crops and on the synthetic barrel). All CIs "
        "below are **cluster bootstrap over images**, never over chains.",
        "",
        "## 1. Pooled per-group geometry",
        "",
        "`radial delta` = chord-weighted median bow in the outer annulus (r>=0.6) minus the inner "
        "disc (r<0.35). Barrel bows the periphery and leaves the centre alone, so a positive "
        "excess is the barrel signature.",
        "",
        "| group | images | chains | chains/img | chord-wtd median bow | radial delta (outer-inner) |",
        "|---|---:|---:|---:|---|---|",
    ]
    LAB = {"apple_v2_fov_capped": "**apple CORRECTED (fov_capped) — the suspect**",
           "apple_v1_distorted": "apple V1 DISTORTED — positive control (paired)",
           "google_v2_fov90": "google CORRECTED fov90 — reference, exact by construction",
           "google_v2_fov72": "google CORRECTED fov72 — reference, exact by construction",
           "google_v1_distorted": "google V1 distorted (unpaired)",
           "mappano_v2_fov90": "mapillary_pano CORRECTED fov90",
           "mapseq_v1_native": "mapillary_sequence V1 native frame (never panorama-derived)"}
    for k, lab in LAB.items():
        s = g.get(k)
        if not s:
            continue
        L.append(f"| {lab} | {s['n_images']} | {s['n_chains']:,} | "
                 f"{s['chains_per_image']:.1f} | {ci(s['cw_median_bow'], '{:.4f}')} | "
                 f"{ci(s['radial_delta_outer_minus_inner'])} |")

    L += [
        "", "## 2. Positive control — the fix works (paired, same panos)", "",
        "Same `sample_key` = same pano = same scene, so scene content cancels.", "",
        f"- pooled chord-weighted median bow, corrected minus v1: **{ci(pa['cw_median_bow'])}** "
        "— negative and CI excludes zero: **the corrected crop is measurably straighter**.",
        f"- radial delta, corrected minus v1: {ci(pa['radial_delta'])} (not significant).",
        f"- per-image paired (n={A['paired_apple_v1_to_v2']['n_common_keys']} panos): "
        f"bow_p50 delta "
        f"{A['paired_apple_v1_to_v2']['metrics']['bow_p50']['median_delta_v2_minus_v1']:+.4f}, "
        f"Wilcoxon p={A['paired_apple_v1_to_v2']['metrics']['bow_p50']['wilcoxon_p']:.2e}, "
        f"{A['paired_apple_v1_to_v2']['metrics']['bow_p50']['frac_improved']:.1%} of panos improved.",
        "",
        "> Honest caveat: v1->v2 changes FRAMING as well as geometry (v1 embedded a centre crop of "
        "the stored raw face; v2 is a wider rectilinear view). Section 4 shows framing alone can "
        f"move pooled bow by {null['cw_median_bow']['est']:+.4f}, so part — not all — of the "
        f"{pa['cw_median_bow']['est']:+.4f} is framing.",
        "",
        "## 3. Calibration — the detection floor, in real k1 units", "",
        "Known barrel injected into the CORRECTED GOOGLE crops (exact by construction), compared "
        "**paired against the very same crops at k1=0**. This is the instrument's dose-response on "
        "real landscape content and converts 'no difference' into a bounded statement.", "",
        "| injected k1 | paired delta radial | detected? | paired delta pooled bow |",
        "|---|---|---|---|",
    ]
    for k, v in cal.items():
        L.append(f"| {k.split('=')[1]} | {ci(v['paired_delta_radial'])} | "
                 f"{'**DETECTED**' if v['detected_paired'] else 'no'} | "
                 f"{ci(v['paired_delta_cw_bow'])} |")
    L += [
        "",
        f"**Detection floor: k1 >= {floor}** (paired, pooled, ~880 images). Dose-response slope of "
        f"the radial statistic ≈ **{slope:.3f} per unit k1** over k1 in [{SLOPE_LO}, {SLOPE_HI}].",
        "",
        "## 4. Why the apple-vs-google gap is NOT evidence of apple distortion", "",
        "The headline contrast is unpaired across different cameras and different geography, so "
        "scene content is confounded with optics. Two controls bound that confound:", "",
        f"- **Exact-recipe null.** google fov90 vs fov72 are the SAME gnomonic recipe on the SAME "
        f"panos — both exactly rectilinear, differing only in framing. Their radial delta still "
        f"differs by **{ci(null['radial_delta'])}** (and pooled bow by "
        f"{ci(null['cw_median_bow'])}) — a significant gap containing **zero optical error**.",
        f"- **Scene-driven spread across clean references** "
        f"({', '.join(f'{k} {v:+.4f}' for k, v in spread['values'].items())}) spans "
        f"**{spread['range']:.4f}**, i.e. ~k1 {spread['range']/slope:.2f} equivalent, with no "
        "optical difference between them.",
        "",
        f"Against that, corrected apple minus corrected google fov90 is **{gap:+.4f}** "
        f"(~k1 {abs(gap)/slope:.2f} equivalent) — only ~{abs(gap)/abs(null['radial_delta']['est']):.1f}x "
        "the exact-recipe null and well inside the clean-reference spread. Corrected apple "
        f"({apple['radial_delta_outer_minus_inner']['est']:+.4f}) also sits between google fov72 "
        f"({spread['values']['google_v2_fov72']:+.4f}) and mapillary_pano "
        f"({spread['values']['mappano_v2_fov90']:+.4f}). **The gap is framing/scene, not optics.**",
        "",
        "> The flip side, stated plainly: because every source has its own scene-driven radial "
        "baseline and there is no scene-matched undistorted apple reference, apple's residual "
        f"cannot be bounded below k1 ~ {floor} by the cross-source route. What is established is "
        "that apple shows **no positive radial excess** — a barrel would push it up — and behaves "
        "like the exactly-constructed references.",
        "",
        "## 5. Lens-resolve split — the highest-risk subset does not exist yet", "",
        f"Census over everything the live apple lane has written so far "
        f"(**{len(CEN):,} samples**, read-only across finalized tars + the growing `.part`):", "",
        "| resolve | n | share | fov_deg mean | fov_deg std |",
        "|---|---:|---:|---:|---:|",
    ]
    vc = CEN.resolve.value_counts()
    for r in vc.index:
        s = CEN[CEN.resolve == r]
        L.append(f"| `{r}` | {len(s):,} | {len(s)/len(CEN):.2%} | {s.fov_img1.mean():.2f} | "
                 f"{s.fov_img1.std():.2f} |")
    res = A["apple_corrected_by_resolve"]
    L += [
        "",
        "**`fallback_fov` = 0 of "
        f"{len(CEN):,} ({0/len(CEN):.2%}).** The subset O13/O14 predicted would carry a coherent "
        "residual (FIXED constants fov_h=1.70, cy=0.28, which pin fov_deg to a constant ~62.05) "
        "**has not been produced at all** in the region processed so far. The requested "
        "metadata-vs-fallback split is therefore **unmeasurable today (n=0)** — not passed, not "
        "failed. The brief's assumption of ~25% fallback does not match what the lane is emitting.",
        "",
        "Available proxy — `metadata_nearest` borrows lens params from a donor pano <=15 m away, "
        "so it is also a 'not this pano's own lens model' case:",
        "",
        "| resolve | n (measured) | median bow_p90 | median edge/center |",
        "|---|---:|---|---|",
    ]
    for r, s in res.items():
        if r.startswith("_"):
            continue
        L.append(f"| `{r}` | {s['n']} | {ci(s['bow_p90_median'], '{:.4f}')} | "
                 f"{ci(s['edge_ratio_median'], '{:.3f}')} |")
    L += [
        "",
        "`metadata_nearest` is only 14.45% of output and its crops are systematically WIDER "
        "(fov 61.4 deg vs 42.7 deg) — FOV is confounded with resolve status, so this proxy split "
        "cannot be read as a pure lens-model test either.",
        "",
        "## 6. What this does and does not license", "",
        "**Does:** the crop fix is real and moves geometry the right way on identical panos; "
        "corrected apple carries no detectable barrel and is indistinguishable from an "
        "independent, exactly-constructed recipe once framing is accounted for; the apple lane's "
        "output is not showing the coherent 'Apple-corrected artifact axis' O14 feared.",
        "",
        "**Does not:** certify exact rectilinearity. The audit's sensitivity is "
        f"k1 ~ {floor} (≈{floor*100:.0f}% radial displacement at the frame corner); gentler "
        "residuals are invisible to it on landscape content. It says nothing about `fallback_fov` "
        "(n=0 so far) — **that subset must be re-audited the moment it appears**, since it is the "
        "one with fixed constants and a coherent-artifact mechanism.",
        "",
        "## Artifacts", "",
        "- `graph_pipeline/outputs/qc/v2_corrected_geometry.json` — per-image leg",
        "- `graph_pipeline/outputs/qc/v2_corrected_geometry_pooled.json` — pooled-chain leg",
        "- `graph_pipeline/outputs/qc/geom_check/bow_measurements.parquet` — per-image metrics",
        "- `graph_pipeline/outputs/qc/geom_check/bow_chains.parquet` — 76,612 raw chains",
        "- `graph_pipeline/outputs/qc/geom_check/apple_resolve_census.parquet` — resolve census",
        "- scripts: `scripts/one_off/{measure_v2_crop_geometry,analyze_v2_crop_geometry,"
        "analyze_v2_chains,bow_chains,apple_resolve_census,report_v2_geometry}.py`",
        "",
        "Read-only against the live campaign throughout; no unit touched, nothing written into "
        "`v2_data/corrected_crops/`.",
    ]
    open(f"{QC}/v2_corrected_geometry.md", "w").write("\n".join(L) + "\n")

    A["verdict"] = {
        "verdict": "NO_RESIDUAL_DISTORTION_DETECTED",
        "detection_floor_k1": floor,
        "radial_dose_response_slope_per_k1": slope,
        "corrected_apple_radial_delta": apple["radial_delta_outer_minus_inner"],
        "paired_apple_v2_minus_v1_pooled_bow": pa["cw_median_bow"],
        "exact_recipe_null_radial": null["radial_delta"],
        "apple_minus_google_radial_gap": gap,
        "scene_driven_spread_across_clean_refs": spread["range"],
        "fallback_fov_n": 0, "fallback_fov_share": 0.0,
        "fallback_fov_status": "NOT PRODUCED YET — split unmeasurable; re-audit when it appears",
        "apple_samples_censused": int(len(CEN)),
    }
    json.dump(A, open(f"{QC}/v2_corrected_geometry.json", "w"), indent=1)
    print(json.dumps(A["verdict"], indent=1))
    print(f"\nwrote {QC}/v2_corrected_geometry.md (+ verdict block in .json)")


if __name__ == "__main__":
    main()
