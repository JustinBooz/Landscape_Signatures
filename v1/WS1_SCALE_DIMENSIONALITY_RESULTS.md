> **FROZEN v1 RECORD** (moved to `v1/` on 2026-09-02). This is the v1 finding, valid until v2 validates; it is NOT a live document. Live state: [`v2/README.md`](../v2/README.md).

# WS1 results — Geographic scale vs. embedding dimensionality ("zoom-in" analysis)

**Date:** run 2026-06-06→10, doc updated 2026-07-06 · **Steps:** s17 (admin units) → s18 (global frame) → s19 (unit geometry / nesting), pre-registered in `config/ws1_preregistration.yaml` · **Backbones:** DINOv3 7B (native4096), DINOv3 ViT-H/16+ (native1280), V-JEPA 2.1 ViT-G (native1664) · **Source artifacts:** `outputs*/ws1_unit_geometry.parquet`, `ws1_nesting.parquet`, `ws1_report.json`, `ws1_global_frame_report.json`.

**Question:** how does intrinsic dimensionality relate to geographic area: do the number of axes grow as one "zooms in" / circumscribes smaller areas?

**Answer in one line:** zooming in *shrinks* effective dimensionality monotonically, but the surviving axes are not a subset of the regional ones: local frames **rotate** rather than nest, and *how many* axes a place needs is itself an adaptive, place-specific property.

---

## 1. Smaller area ⇒ fewer effective dimensions (all three backbones)

Median intrinsic dimension (TwoNN) per spatial unit at **matched n = 2000**: same estimator, same sample size at every scale, so the sample-size confound is controlled:

| Level (≈ area) | DINOv3 7B | ViT-H/16+ | V-JEPA 2.1 |
|---|---|---|---|
| canton | 20.8 | 21.0 | 15.2 |
| H3 r4 (~1,770 km²) | 18.3 | 18.9 | 13.2 |
| H3 r5 (~253 km²) | 14.8 | 15.7 | 11.7 |
| H3 r6 (~36 km²) | 11.8 | 12.8 | 9.9 |
| municipality | 10.8 | 11.3 | 9.2 |
| Leiden community (visual, non-geographic) | 7.8 | 11.2 | 7.0 |

The decline is monotone with area on every backbone (representation-general, including the cross-family V-JEPA 2.1). The matched-n linear proxy agrees (7B rank-90% of variance: canton 162 → H3 r4 153 → r5 136 → r6 127 → municipality 122 dimensions; Leiden community 106).

The last row is its own finding: a *visual* community is thinner than any geographic circumscription; geography is a noisy proxy for visual regime, so cutting by visual similarity removes more variation than cutting by location.

**Why this direction:** a canton is a *mixture* of landscape regimes (lakeshore + alpine + urban + agrarian); between-regime variation is what consumes axes. A 36-km² hexagon has mostly one regime left, and its within-regime variation lives on a thinner slice.

## 2. The twist: fewer axes, but *different* axes — local frames do not nest

Parent-frame vs child-frame comparison (Horn-corrected principal angles vs a pseudo-children null), chains canton→municipality, H3 r4→r5, r5→r6:

- **Noise-corrected shared dimensions: 0** at every chain, every backbone (median `dim_R_horn` = 0; intersection ratio 0.0).
- Median parent↔child principal angle **0.35–0.66 rad (≈20–38°)**, substantially rotated.
- z(shared variance) ≈ **−46 to −58** (7B chain medians): children share *less* variance with their parent's frame than random pseudo-children would.
- Fraction of parents passing nesting at q < 0.05: **0.0**.

Zooming in does not select a sub-slice of the regional axes; each locality **rotates into its own locally-adapted frame**. A lakeshore town and a high-alpine valley in the same canton each vary along a handful of directions, *different* handfuls.

## 3. Axis count is adaptive — places genuinely differ in dimensional "thickness"

The spread of local ID across same-scale units is 2–4× wider than the matched null (real IQR 3.2–7.4 vs null ≈1.9; empirical p ≈ 0.01 at every level, all levels significant). Some municipalities need ~6 axes, others ~20. Dimensional thickness is itself a landscape property: visually monotone places are thin, heterogeneous places are thick.

## 4. Caveats (read before quoting numbers)

- Absolute values are TwoNN estimates. The s07m known-answer battery pinned both estimator biases: TwoNN runs **~40–50% hot on curved supports** (an upper indication only), while the Levina–Bickel neighbour-MLE runs **~2× low at high true ID** (Eckmann–Ruelle sample-size ceiling). The *trend* across levels (matched-n, single estimator) is the defensible result; absolute levels should be read against the bias-robust full-data anchors from s07m: **7B ≈ 25, ViT-H ≈ 20, V-JEPA2 ≈ 13**.
- Within a unit, the TwoNN estimate drops as n grows (e.g. H3 r6: 16.3 at n=250 → 11.8 at n=2000): the known reads-hot-at-small-n behaviour on curved supports. Only matched-n columns are ever compared across levels; the rarefaction "ID keeps climbing with n" alternative is rejected (p = 1.0 at every level).
- Unit counts (7B): 26 cantons, 44 H3 r4, 219 r5, 737 r6, 510 municipalities, 107 Leiden communities (units below the pre-registered n-floor excluded).

## 5. Relation to the global frame and the 32-axis atlas

The s18 global frame (7B): rank-384 "ruler" captures 75.3% of variance; 8 common-mode components hold 25.0%. The 32 cross-model atlas axes are *global, shared* directions (the atlas was expanded 16→32; axes 1–16 reproduce the registered v1 set exactly). Locally, a unit expresses only a few of those global factors plus its own idiosyncratic directions, which is exactly why local frames rotate rather than nest. The global axes do not multiply as you zoom in; they fade out, replaced by fewer, locally-specific ones.

**Synthesis:** the Swiss landscape field, as seen by all three representations, is a globally connected continuum whose local tangent spaces are thin and locally oriented: scale behaves like a dimensionality *dial* (coarse = thick mixture, fine = thin regime), and the orientation of the local frame plus its thickness are part of a place's signature. Consistent with (and mechanistically explanatory of) the continuum-not-archipelago verdict: nested discrete categories would predict frame nesting, which is exactly what is *not* observed.
