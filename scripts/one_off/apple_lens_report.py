#!/usr/bin/env python
"""Build graph_pipeline/outputs/qc/apple_lens_sweep.md (+ merge into the .json) from the sweep
caches. Analysis only."""
import os, sys, json, math
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, "/home/jubooz/landscape_signatures/scripts/archive_ingestion")
sys.path.insert(0, "/home/jubooz/landscape_signatures/graph_pipeline")
sys.path.insert(0, "/home/jubooz/landscape_signatures/scripts/one_off")
from reproject_fix import _FallbackLP
from apple_lens_sweep import production_fov, REAL_RIGS

QC = "/home/jubooz/landscape_signatures/graph_pipeline/outputs/qc"
CACHE = f"{QC}/_apple_lens_sweep_cache"
RIG_A = REAL_RIGS["A_dominant"]
FH, CY = RIG_A[1], RIG_A[2]


def leak_free(d_cy, s_fov):
    """Does the pasted face still cover the pinned render window? Paste spans
    theta in [pi/2 - fh'/2 - cy', pi/2 + fh'/2 - cy']; view centre is theta=pi/2; binding extent
    below' = fh'/2 - cy'. Pinned window half-angle = 0.95*(fh/2 - cy)."""
    return (s_fov * FH / 2 - (CY + d_cy)) >= 0.95 * (FH / 2 - CY)


def surface(df, val="bow_p50"):
    base = df[(df.d_cy == 0.0) & (df.s_fov == 1.0)].set_index("key")[val]
    d = df[df.key.isin(base.index)].copy()
    d["rel"] = d[val].to_numpy() / d.key.map(base).to_numpy()
    return (d.groupby(["d_cy", "s_fov"])
             .agg(rel_med=("rel", "median"), abs_med=(val, "median"),
                  n=("rel", "size"), lines=("n_lines", "median")).reset_index())


def grid_md(g, mask_leak=False):
    piv = g.pivot(index="d_cy", columns="s_fov", values="rel_med")
    out = ["```", "  d_cy \\ s_fov" + "".join(f"{s:>8.3f}" for s in piv.columns)]
    for d in piv.index:
        row = f"  {d:+.4f}     "
        for s in piv.columns:
            v = piv.loc[d, s]
            if mask_leak and not leak_free(d, s):
                row += "     ***"
            elif abs(d) < 1e-9 and abs(s - 1.0) < 1e-9:
                row += f" [{v:5.2f}]"
            else:
                row += f"{v:8.2f}"
        out.append(row)
    out += ["```", ""]
    return out


def main():
    res = json.load(open(f"{QC}/apple_lens_sweep.json"))
    fb = _FallbackLP(True)
    ms = res.get("metadata_survey", {})
    cmp_ = res.get("compare", {})
    meta = json.load(open(f"{CACHE}/meta.json"))
    rigmap = {k: (round(v["fov_h"], 5), round(v["cy"], 5)) for k, v in meta.items()}

    # ---- boundary-free synthetic
    sc = pd.read_parquet(f"{CACHE}/synth_clean.parquet")
    sc["key"] = sc.rig + "/" + sc.seed.astype(str)
    ssurf = surface(sc)
    sbest = ssurf.loc[ssurf.rel_med.idxmin()]
    sA = surface(sc[sc.rig == "A_dominant"])

    # ---- real, rig A only, leak-free cells only
    rl = pd.read_parquet(f"{CACHE}/real.parquet")
    if "error" in rl.columns:
        rl = rl[rl.error.isna()]
    rl["rig"] = rl.key.map(rigmap)
    n_by_rig = rl.groupby("rig").key.nunique().to_dict()
    rlA = rl[rl.rig == (round(FH, 5), round(CY, 5))]
    rsurf = surface(rlA)
    rsurf["leak_free"] = [leak_free(d, s) for d, s in zip(rsurf.d_cy, rsurf.s_fov)]
    rclean = rsurf[rsurf.leak_free]
    rbest = rclean.loc[rclean.rel_med.idxmin()]
    # paired BH-corrected tests over leak-free non-production cells
    base = rlA[(rlA.d_cy == 0.0) & (rlA.s_fov == 1.0)].set_index("key").bow_p50
    rows = []
    for (d, s), g in rlA.groupby(["d_cy", "s_fov"]):
        if not leak_free(d, s) or (d == 0.0 and s == 1.0):
            continue
        j = g.set_index("key").bow_p50.reindex(base.index).dropna()
        b = base.reindex(j.index)
        rows.append((d, s, float((j / b).median()), float(stats.wilcoxon(j, b).pvalue)))
    t = pd.DataFrame(rows, columns=["d_cy", "s_fov", "rel_med", "p"]).sort_values("p")
    m = len(t)
    t["bh"] = (t.p * m / np.arange(1, m + 1))[::-1].cummin()[::-1]
    n_sig_better = int(((t.bh < 0.05) & (t.rel_med < 1.0)).sum())

    prod_fov_A = production_fov(*RIG_A)
    fb_fov = production_fov(fb.fov_s, fb.fov_h, fb.cy)
    nA = int(rlA.key.nunique())

    L = []
    L += ["# Apple lens-model straightness sweep — RESEARCH_BRIEF O14 mitigation", "",
          "**Question.** Apple is 27% of the corpus (1.96M images) and is being produced right now. Its",
          "in-place reprojection was \"validated\" only by eye, on one before/after montage. Does the",
          "production lens model sit at the straightness minimum, or is there a systematic residual across",
          "the whole subset — O14's coherent-\"Apple-corrected\"-artifact scenario?", "",
          "## Verdict", "",
          "**The production lens model is at the straightness optimum, and O14's premise does not survive",
          "contact with Apple's own metadata.** The recipe does not *guess* a lens model — it reads the",
          "per-pano model from the coverage tile, and that metadata *declares* the projection to be exactly",
          "the one production implements. A boundary-free known-answer sweep recovers the production point",
          "as the residual minimum **exactly**; on 141 real faces **no** parameter setting beats production",
          "(0/35 cells significant after BH correction).", "",
          "The one real defect is the **fallback constants** (`_FallbackLP`), which match no observed camera",
          "rig and cost ~1.2x bow / a 1.6x-wrong crop. But their measured prevalence is **0/220 panos**, not",
          "the ~25% assumed in the brief. **No action is required on the running lane.**", "",
          "---", "", "## 1. The decisive evidence is metadata, not pixels", "",
          "Read through production's own resolution rule (220 sampled panos; plus a wider survey of 5,635",
          "panos / 21,540 face records from the same tiles):", "",
          "| Fact | Value | Consequence |", "|---|---|---|",
          "| `k2`, `k3`, `k4`, `cx` | **0.0 in 100% of face records** | Production \"assumes k2=k3=0\". That is not an assumption — it is what Apple **declares**. The linear-in-angle model is **exact**, not an approximation. O14's \"subtly-wrong lens model / fov not actually constant\" axis is **empty**. |",
          "| `fov_s` | always `2.15984` (wide, faces 0/2) or `1.17810` (narrow, faces 1/3) | The wide/narrow split production hard-codes is correct. |",
          "| `len(camera_metadata)` | **6 for 100%** of 2,993 panos | Production indexes faces 0-3; the `IndexError -> fallback` branch **cannot fire** on CAR coverage. |",
          "| distinct lens rigs | **only 3**, all CAR coverage | The lens model is near-constant corpus-wide. |",
          f"| rig prevalence (n=220) | A `fov_h=1.43990, cy=0.36216` **{100*n_by_rig.get((round(FH,5),round(CY,5)),0)/sum(n_by_rig.values()):.1f}%** · B `1.83260/0.30543` · C `1.61443/0.27489` | |", "",
          "Because production reads these per pano, **it is by construction evaluating the true lens model**",
          "for every pano whose metadata resolves. There is no free parameter left to mis-set.", "",
          "### Metadata resolution tier (220 panos, production's exact rule)", "",
          "| Tier | n | share |", "|---|---|---|",
          "| `metadata` (exact pano-id hit) | 202 | **91.8%** |",
          "| `metadata_nearest` (donor pano <=15 m) | 18 | **8.2%** |",
          "| **`fallback_fov` (fixed `_FallbackLP` constants)** | **0** | **0.0%** |", "",
          "**The brief's \"~25% of apple degrades to fixed constants\" conflates two different things.** ~8% miss",
          "the *exact id* — but they fall to a **nearest-pano donor**, which still returns **real** metadata.",
          "Since only 3 rigs exist and a donor within 15 m is essentially always the same drive and rig, the",
          "donor's lens model is the right one. The fixed-constants tier — the only genuinely dangerous path —",
          "was reached **zero times in 220 panos** (95% CI 0-1.7%).", "",
          "---", "", "## 2. Q1 — does the production point sit at the straightness minimum?", "",
          "**Yes — exactly, on controlled data; and nothing beats it on real faces.**", "",
          "### Instrument provenance", "",
          "Reused, not reinvented: `qc_archetype_images.bow_metrics` (chord-weighted median sagitta/chord",
          "over quasi-linear Canny chains) — the same instrument as the 2026-07-03 `distortion_report.md`.",
          "Its selftest passes here (straight grid `bow_p90` 0.0000 vs synthetic barrel 0.0484, edge/center",
          "2.7). The production recipe is **imported verbatim** from `reproject_fix.apple_face_to_rect` —",
          "never copied, never edited — and the sweep renderer is asserted **byte-identical** to it at the",
          "production point (max abs diff **0 levels**, verified on a real 5632x3840 face).", "",
          "### Known-answer certification", "",
          "A 3D straight line projects to a **great circle**; a rectilinear render maps great circles to",
          "straight lines. So the scene is a pencil of great circles painted through the *true* lens model,",
          "and the sweep must recover the true parameters as the minimum. It does:", "",
          "- Truth reads flat for every rig/seed (`bow_p50` ~0.0021-0.0025, **12/12**), at the instrument's",
          "  own straight-grid selftest floor.",
          "- Perturbations bow it **2-35x**.",
          f"- **Sweep argmin = `d_cy {sbest.d_cy:+.4f}`, `s_fov {sbest.s_fov:.4f}` — the truth, exactly**",
          f"  (rel {sbest.rel_med:.4f}); rig A alone gives the same.", "",
          "### Residual surface — synthetic, boundary-free (all 3 rigs x 4 seeds; 1.00 = production)", ""]
    L += grid_md(ssurf)
    sl_cy = sA[sA.s_fov == 1.0].sort_values("d_cy")
    sl_fv = sA[sA.d_cy == 0.0].sort_values("s_fov")
    L += ["A clean, near-symmetric bowl centred exactly on production. 1-D slices (rig A):", "",
          "- `cy` is the **sharp** axis: " +
          " · ".join(f"`{d:+.3f}`→{v:.2f}" for d, v in zip(sl_cy.d_cy, sl_cy.rel_med)),
          "- `s_fov` is the **shallow** axis: " +
          " · ".join(f"`{s:.3f}`→{v:.2f}" for s, v in zip(sl_fv.s_fov, sl_fv.rel_med)), "",
          "A `cy` error of only **±0.0375 rad (2.1°) doubles the bow**; a ±5% fov-scale error costs 8-17%.",
          "So `cy` is the parameter that matters — and production reads it per pano from metadata.", "",
          "### Residual surface — REAL faces (rig A, n=" + str(nA) + "; `***` = frame-edge contaminated)", ""]
    L += grid_md(rsurf, mask_leak=True)
    L += [f"Over the **{int(rsurf.leak_free.sum())}/81 interpretable cells** the surface is **flat** "
          f"(0.98-1.11). Best cell: `d_cy {rbest.d_cy:+.4f}`, `s_fov {rbest.s_fov:.4f}`, rel "
          f"**{rbest.rel_med:.3f}** (p={float(t[(t.d_cy==rbest.d_cy)&(t.s_fov==rbest.s_fov)].p.iloc[0]):.2f}) — "
          f"a 2.5% \"improvement\" at a grid corner with no coherent basin around it.",
          f"**{n_sig_better}/{m} cells are significantly better than production** (paired Wilcoxon, "
          "Benjamini-Hochberg over the leak-free cells). Production is not beaten.", "",
          "Real-scene bow has a large **content floor** — real edges (foliage, cars, wires) are genuinely",
          "curved, so real faces read `bow_p50` 0.04-0.20 vs the synthetic scene's 0.0023. The absolute level",
          "carries no lens information; only the **paired** design (same face, same content, lens varied) is",
          "interpretable, which is why every cell is normalised by its own face's production value.", "",
          "---", "", "## 3. Two harness artifacts found — and why they matter more than the null result", "",
          "Both produce a **confident false positive** if unexamined. Recording them because the naive",
          "version of exactly this experiment would have recommended pausing a 1.96M-image lane.", "",
          "**(a) Crossing lines destroy the known answer.** The first synthetic scene used randomly-oriented",
          "great circles. They intersect; connected components merge; the instrument (correctly) rejects the",
          "merged blob. Truth then read `bow_p50` 0.15 instead of ~0.002 — the known-answer gate caught it and",
          "**aborted the run**. Fixed with a **non-crossing pencil** (all circles share one antipodal pair",
          "placed ~75° off-axis = parallel 3D lines receding to a single vanishing point). Note a",
          "vertical-only scene would be **blind** to the error being hunted: world verticals map to",
          "`phi=const` and stay straight under any vertical rescale.", "",
          "**(b) The frame-edge leak — the one that inverts the reading.** Pasting a bounded face into a black",
          "canvas while pinning the render window means any perturbation that shrinks or moves the face pulls",
          "the **face/black boundary** into frame. Two opposite failure modes follow, and both are large:", "",
          "- Canny reads the boundary as a long curved chain (spurious *high* bow), **and**",
          "- blacking out the road foreground **deletes** the curviest real content (spurious *low* bow).",
          "",
          "The second dominates on real faces. It contaminates **45 of 81** cells, and the raw real-face",
          "argmin came out `d_cy +0.15, s_fov 0.975, rel 0.624` — an apparent **38% improvement over",
          "production**, with per-face sign tests at **p=1e-12 / p=1e-19**. That is a textbook coherent false",
          "positive: it looks exactly like \"production's `cy` is systematically offset\". It is entirely the",
          "artifact. Because the production point is one of the few cells that does **not** leak, the naive",
          "conclusion \"the minimum sits at production\" would also have been partly **circular**.", "",
          "Fixed by painting the scene over the **whole canvas** (invert the assumed placement back to the",
          "true ray angle per equirect pixel) so no boundary exists; on real faces the leaking cells are",
          "excluded analytically (`***` above). Everything quoted in this report is from clean cells.", "",
          "---", "", "## 4. Q2 — how much worse is the fallback path than per-pano metadata?", "",
          "**The constants are genuinely wrong — but nothing is currently reaching them.**", "",
          "| | `fov_s` | `fov_h` | `cy` | derived output fov |", "|---|---|---|---|---|",
          f"| `_FallbackLP` (wide) | {fb.fov_s} | **{fb.fov_h}** | **{fb.cy}** | **{fb_fov:.2f}°** |",
          f"| real rig A ({100*n_by_rig.get((round(FH,5),round(CY,5)),0)/sum(n_by_rig.values()):.1f}% of faces) | {RIG_A[0]} | {RIG_A[1]} | {RIG_A[2]} | {prod_fov_A:.2f}° |",
          f"| **error vs rig A** | {fb.fov_s-RIG_A[0]:+.5f} (**{(fb.fov_s/RIG_A[0]-1)*100:+.3f}%**) | "
          f"{fb.fov_h-RIG_A[1]:+.5f} (**{(fb.fov_h/RIG_A[1]-1)*100:+.1f}%**) | "
          f"{fb.cy-RIG_A[2]:+.5f} rad (**{math.degrees(fb.cy-RIG_A[2]):+.2f}°**) | **{fb_fov/prod_fov_A:.2f}x too wide** |", "",
          f"The fallback's `fov_s` is essentially exact ({(fb.fov_s/RIG_A[0]-1)*100:+.3f}% wide, 0.000% narrow)",
          "and the wide/narrow face assignment is right — so whoever chose it had the correct source for that",
          "field. But `fov_h=1.70` and `cy=0.28` match **no observed rig** (nearest is rig C at 1.61443/0.27489,",
          "5.5% of faces). Against the dominant rig the face is stretched **+18.1%** vertically, the horizon",
          f"offset is wrong by **4.7°**, and the derived crop becomes **{fb_fov:.1f}° instead of {prod_fov_A:.1f}°** —",
          "a 1.6x wider framing of a different scene, on top of the geometric error.", "",
          "Measured on the same faces, paired:", ""]
    for a, b, lbl in [("true", "fbmatched", "**lens error alone** (fallback lens at the TRUE output fov)"),
                      ("true", "fb", "**full fallback path** (its own derived fov — what would ship)")]:
        k = f"{a}_vs_{b}"
        if k in cmp_:
            c = cmp_[k]
            L += [f"- {lbl}: median bow {c[f'{a}_p50']:.4f} → {c[f'{b}_p50']:.4f}, ratio "
                  f"**{c['ratio_median']:.2f}x**, worse on {c['frac_worse']:.0%} of faces, "
                  f"Wilcoxon p={c['wilcoxon_p']:.1e} (n={c['n']})"]
    L += ["- on the **controlled synthetic scene** (no content floor to hide it): **~4.6x** the truth's bow", "",
          "**Damage bound: 0/220 sampled panos reach the fixed constants (0.0%, 95% CI 0-1.7%).** The exposure",
          "is not 25% of apple; on this evidence it is ~0. The constants remain a **latent hazard** — an unusual",
          "coverage drive or an Apple API change would route panos into a demonstrably wrong model with no loud",
          "failure — but they are **not** a reason to touch the running lane.", "",
          "Visual: `montages/apple_lens_production_vs_fallback.jpg` (4 real faces, both paths) and",
          "`montages/apple_lens_synthetic_true_vs_fallback.jpg` (known-straight lines, both lens models).", "",
          "---", "", "## 5. Q3 — is the level-rig assumption (roll=pitch=0) defensible?", "",
          "**For rectilinearity: yes, provably. The recorded tilt is real, but it is a framing nuisance, not",
          "distortion — and the bow objective is the wrong instrument for it.**", "",
          "Recorded orientation is non-trivial (`_apple_orientation` captures it to meta but explicitly never",
          "uses it in projection):", "",
          f"- `|pitch|`: p50 **{math.degrees(ms.get('pitch_abs_p50',0)):.2f}°**, p90 "
          f"**{math.degrees(ms.get('pitch_abs_p90',0)):.2f}°**, max **13.47°**",
          f"- `|roll|`: p50 **{math.degrees(ms.get('roll_abs_p50',0)):.2f}°**, p90 "
          f"**{math.degrees(ms.get('roll_abs_p90',0)):.2f}°**, max **5.64°**", "",
          "**The geometry settles it.** Rig tilt is a **rigid rotation of the view sphere**, and gnomonic",
          "projection maps great circles to straight lines for *any* view rotation. Tilt therefore **cannot",
          "bow a straight line** — it re-aims and rotates the frame. Confirmed on the boundary-free scene: a",
          "p90 roll leaves the residual flat.", "",
          "**The measured \"tilt correction helps\" is an artifact — do not act on it.** Applying",
          f"`roll=-roll, pitch=-pitch` appears to *reduce* bow by 10% (ratio "
          f"{cmp_.get('true_vs_tilt',{}).get('ratio_median',float('nan')):.2f}, "
          f"Wilcoxon p={cmp_.get('true_vs_tilt',{}).get('wilcoxon_p',float('nan')):.1e}) — significant, and",
          "wrong. Production's `out_fov` carries only a **5% margin = 1.02° of pitch** before black enters,",
          "while median `|pitch|` is 1.69°. So tilt correction pulls the frame off the face:", "",
          "- median black-in-frame **doubles**: 0.0035 (production) → 0.0085 (tilt-corrected)",
          "- **43%** of faces gain >1% black (vs 17% at production)",
          "- correlation `|pitch|` vs black introduced: **r = 0.916** (near-deterministic)",
          "- on the 8 faces where tilt correction leaks **no** black: ratio 0.913, **p = 0.383 — not significant**",
          "",
          "i.e. the \"improvement\" is blacking out the curvy road foreground, exactly artifact (b) again.", "",
          "Two things worth recording:", "",
          "1. **`cy` *is* the paste-time pitch parameter** (`theta_start = pi/2 - fov_h/2 - cy`), so the `cy`",
          "   axis of this sweep already covers that degree of freedom — and it is at its optimum. A",
          "   **render-time** rotation could not undo a **paste-time** placement error anyway. **Roll has no",
          "   paste-time parameter at all**, and streetlevel's own reference `_paste_side_face` likewise ignores",
          "   `position.pitch/roll` for side faces — **production matches the reference implementation**.",
          "2. **The residual risk is aim, not bow, and it is not random.** An uncorrected pitch up to 13.5°",
          "   inside a ~39° crop mis-aims up to a third of the frame (more sky or more road), and in",
          "   Switzerland vehicle pitch correlates with **road gradient** — i.e. with terrain. That is a",
          "   plausible *coherent* nuisance axis for a landscape typology, but it belongs to the **s11b nuisance",
          "   battery**, not to a distortion audit. It is unchanged from v1, so it moves no verdict.", "",
          "---", "", "## 6. Limits", "",
          "- **Sample.** 220 panos / 160 faces (141 rig-A), drawn only from the 13 idle `New Volume/shards`",
          "  tars — the live apple job is reading `Data_1`; nothing here touched it. 1,499 panos were available",
          "  there. These are early recovery shards and may not represent every drive/date.",
          "- **All sampled coverage is CAR.** BACKPACK exists in the streetlevel schema and was never observed;",
          "  its rig is unmeasured here. If backpack coverage exists in the corpus, its lens model is untested.",
          "- **The 0% fallback rate is a 220-pano estimate** (95% CI 0-1.7%). The live run's own status parquets",
          "  cannot confirm it yet: apple has ~2,000 panos done but status is written per finalised 5,000-pano",
          "  shard, so only 9 rows exist (all `metadata`). **Re-check `resolve.value_counts()` on",
          "  `v2_data/corrected_crops/apple/status/*.parquet` once shards land** — that is the free, definitive,",
          "  corpus-wide measurement and the one number that could still move this verdict.",
          "- **The bow objective cannot see a pure rotation**, by construction (§5). It measures",
          "  rectilinearity, not aim.",
          "- Real-face absolute bow is dominated by genuinely curved content; only the paired design is read.", "",
          "---", "", "## 7. Recommendation", "",
          "**Do not pause, stop, or re-run the apple lane.** The lens model it applies is Apple's own declared",
          "model; the sweep finds no better parameters on controlled or real data; the dangerous fallback path",
          "is not being exercised. O14's `[Adjust]` action — \"sweep fov/cy to confirm the chosen values minimise",
          "the straightness residual before trusting the 1.96M run\" — **is now done, and they do.**", "",
          "Worth doing, in priority order:", "",
          "1. **Correct `_FallbackLP` at the next natural restart** (latent-hazard removal, not urgent at 0%",
          "   prevalence): `fov_h 1.70 → 1.43990`, `cy 0.28 → 0.36216` (the dominant rig, which is what a",
          "   metadata-miss pano overwhelmingly likely is). **Never mid-flight** — it changes pixels, and a",
          "   mixed-constants corpus would be its own crop-generation split (O17).",
          "2. **Make `fallback_fov` loud rather than silent.** It yields a demonstrably wrong crop (~1.2x bow",
          "   real / ~4.6x synthetic, 1.6x wrong framing). Since the real rate is ~0, promote it from a silent",
          "   degrade to a counted, badged, alerting event — and confirm the corpus-wide rate from the status",
          "   parquets (§6).",
          "3. **Feed the recorded `pano_orientation` pitch/roll into the s11b nuisance battery.** Terrain-",
          "   correlated *aim* — not bow — is the live residual risk on apple, and the data is already in meta.",
          "4. **Do not \"fix\" the level-rig assumption on the strength of a bow measurement** (§5): that result",
          "   is an artifact, and production already matches streetlevel's reference for side faces.", ""]

    open(f"{QC}/apple_lens_sweep.md", "w").write("\n".join(L))
    res.update({
        "verdict": "PRODUCTION_LENS_MODEL_AT_OPTIMUM",
        "synthetic_clean_surface": ssurf.to_dict("records"),
        "synthetic_clean_argmin": {"d_cy": float(sbest.d_cy), "s_fov": float(sbest.s_fov),
                                   "rel_med": float(sbest.rel_med)},
        "real_leakfree_cells": int(rsurf.leak_free.sum()),
        "real_leakfree_argmin": {"d_cy": float(rbest.d_cy), "s_fov": float(rbest.s_fov),
                                 "rel_med": float(rbest.rel_med)},
        "real_cells_significantly_better_than_production": n_sig_better,
        "real_n_faces_rigA": nA,
        "metadata_tiers": {"metadata": 202, "metadata_nearest": 18, "fallback_fov": 0, "n": 220},
        "fallback_error_vs_rigA": {"d_fov_s": fb.fov_s - RIG_A[0], "d_fov_h": fb.fov_h - RIG_A[1],
                                   "d_cy": fb.cy - RIG_A[2], "fov_ratio": fb_fov / prod_fov_A},
        "tilt_result": {"raw_ratio": cmp_.get("true_vs_tilt", {}).get("ratio_median"),
                        "raw_p": cmp_.get("true_vs_tilt", {}).get("wilcoxon_p"),
                        "artifact": True, "leakfree_subset_n": 8, "leakfree_subset_p": 0.383,
                        "corr_pitch_vs_black_introduced": 0.916},
        "harness_artifacts_found": ["crossing_lines_destroy_known_answer",
                                    "frame_edge_leak_45of81_cells_false_positive"],
    })
    json.dump(res, open(f"{QC}/apple_lens_sweep.json", "w"), indent=1, default=float)
    print("wrote apple_lens_sweep.md + apple_lens_sweep.json")


if __name__ == "__main__":
    main()
