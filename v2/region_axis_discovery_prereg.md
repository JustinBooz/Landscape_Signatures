# v2 region-level axis discovery — pre-registration (v0.1, 2026-09-02)

**Status: REGISTERED 2026-09-02 17:15 (user answered §9 Q1–Q4; decisions recorded there).
The battery (§7) runs BEFORE any real-data use, and its forced amendments land as dated
edits BEFORE first use, never after.** Registration 1 of the patch
downstream chain (`v2/patch_stream_prereg.md` §7); requires `PATCH_STREAM_CERTIFIED.marker`
(the whole ViT-L stream) and the 7B fit-sample 8×8 pass (`patch_sample_7b_index.json`).

## 1. Object
The region-level interpretive frame: shared linear directions ("region axes") in region-token
space with the axis COUNT DISCOVERED, not chosen (the standard set for the CLS frame:
`v2/axis_discovery_prereg.md`, Amendment 5 — K is a CURVE over the stability-bar grid;
0.8 is the operating convention, not a finding). Regions are the unit that can name
*objects and elements*; the CLS frame names *scenes*. This registration produces NUMBERED
axes and their scores only — no labels; labels come from measured caption terms through
registration 3 (Ø prompts, verbatim measured terms).

## 2. Data
- **Fit sample** (the ONLY subsample; dictionary/axis fitting only): the registered 200,000
  frames (`training_data_v2_7b/patch_fit_sample_uids_2026-09-02.txt`; source × 5 km block,
  seed 0). Region rows = frame uid × cell index.
- **Lattice 4×4** (16 rows/frame, 3.2M fit rows; scored on ALL 16,576,564 × 16 rows):
  four views joined by uid — ViT-L aligned 8×8 pooled to 4×4 by exact 2×2 means (1024-d,
  dequantized int8), and the three Layer-A sidecars 7B / AIM / V-JEPA2 (256-d, the
  sha-pinned sparse projections of their native 4×4 block means; reported as PROJECTED
  views). Framing identity across the four views is a certified property of the stream
  (certification arm C4).
- **Lattice 8×8** (64 rows/frame, 12.8M fit rows; scored on ALL rows × 64): **ViT-L
  aligned only** (1024-d; user decision Q2). The 7B fit-sample 8×8 pass (4096-d fp16,
  `x_norm_patchtokens` 32×32 → 8×8 exact means) is a REPORTED cross-check of the 8×8 frame
  (§5), never part of its derivation.
- ViT-L **raw** tokens (pre-head) are a registered SENSITIVITY view at both lattices
  (arm E: the head re-embeds globally but keeps within-image geometry) — reported, never
  the frame of record.

## 3. Instrument (s32 machinery verbatim; new step `s35_region_axes.py`)
MAXVAR multiset CCA over PCA-whitened views (covariance path; whitening rank SELECTED by
held-out correlation), dimension rule = the registered CLS rule, sequential, K as a curve:
1. **Null** — stepwise-DEFLATED spatial-block permutation null (all views but one
   independently block-permuted; blocks = the registered 5 km blocks; a block moves ALL
   regions of ALL frames inside it — regions of one image, and images of one place, are
   never independent), 95th percentile, with the null-resolution guard.
2. **Stability** — HALF-vs-FULL subspace containment (principal angles, margin), halves =
   disjoint spatial-block halves.
3. **Agreement** — in-sample AND held-out pairwise-agreement floors. Cross-family
   requirement carried: **7B ↔ V-JEPA2**. ViT-L is DINO-family and AIM is one-directional —
   neither confirms anything alone.
The discovered count is published as K(bar) over the registered grid 0.95 … 0.5 (continue
floor 0.5; curve uncensored); 0.8 = operating convention for downstream artifacts.

**8×8 (single view) — the reproducibility rule** (the s31-B machinery, single-view because
MCCA needs ≥ 2 views): PCA of the ViT-L regions on each of two DISJOINT spatial-block halves
of the fit sample; component k is reproducible iff the mean canonical cosine between the
half-A and half-B top-k score subspaces ≥ bar, sequential; K(bar) over the same 0.95 … 0.5
grid, 0.8 the operating convention; the shipped 8×8 projector = the full-fit PCA truncated at
K(0.8). Spectral profile reported. 8×8 axes are **single-model directions** (ViT-L) and are
labelled so everywhere; their cross-model standing is inherited only through the 8×8 ↔ 4×4
map (§5) or the 7B cross-check (§5).

## 4. Position (the region-specific confound — CHARACTERIZED, never filtered)
Region tokens carry lattice position (sky above, road below). Per axis, report the variance
explained by cell index (one-way R² over the 16 / 64 cells); axes with R² ≥ 0.5 are BADGED
`layout` (layout IS landscape content — badged, not removed). A second registered variant,
**cell-centered** (each cell's corpus mean subtracted — a fixed linear operator fitted on the
fit sample), is derived in full alongside; both variants ship with their K curves. **RAW is the
default the Element Atlas consumes** (user decision, §9 Q3); cell-centered is the "what" channel.

## 5. Cross-lattice and cross-frame relations (reported, no gate)
- **8×8 ↔ 4×4**: each 8×8 axis's best cosine to the 4×4 ViT-L-side axes after 2×2 pooling of
  the projector (exact — pooling is linear); the 8×8 axes that map at |cos| ≥ 0.8 inherit
  the 4×4 axis's cross-family standing.
- **8×8 7B cross-check** (fit sample only): two-view CCA ViT-L × 7B 8×8 under the §3 rule,
  reported as K(bar) and as per-8×8-axis held-out correlation with its best 7B direction —
  characterizes how much of the ViT-L 8×8 frame the 7B tokens share; no gate.
- **Containment of the CLS frame** (`patch_stream_prereg.md` §7.1): frame-level CLS axis
  scores (the registered s32 frame, all K at the 0.8 convention) regressed on the
  region-mean axis scores of the same frame, held-out spatial blocks, both directions:
  per-CLS-axis R² from region means (high ⇒ a compositional "what is present" scene axis;
  low ⇒ configuration/global content the regions do not sum to), and per-region-axis R² from
  the CLS scores (low ⇒ element content invisible at frame level — the atlas's reason to
  exist). Also the canonical correlations between the two score matrices. Findings, not
  gates.
- Per-source and per-image_type axis-score distributions (nuisance characterization as for
  the CLS frame; the s11b pattern).

## 6. Outputs (`graph_pipeline/outputs_v2_vitl/region_axes/<lattice>/<variant>/`)
projectors per view (npz, sha-pinned) · `k_curve.json` · null spectra · stability + agreement
tables · position R² table · `region_axis_scores_<lattice>.f16` corpus-wide scores at the 0.8
convention (memmap, rows = global_index × cell; 8×8 K≈30 ⇒ ~64 GB, SSD root via `pick_root`)
· the containment report (§5) · `REGION_AXES_DONE.marker` (code-sha + input-marker pinned).
Every consumer refuses without the marker.

## 7. Certification (battery BEFORE real data; marker-gated)
The s32 planted-truth battery, extended and re-certified for this instrument:
(a) **n_views = 4** (4×4) and **n_views = 2** (the 7B cross-check) planted K_true shared
latents (decaying 1/√j spectrum) + per-view private components + noise → recovered count =
K_true at the 0.8 bar, axes match planted at |cos| ≥ 0.9, independent-views control → ZERO
axes, private components never enter; (a′) **single-view reproducibility** (8×8): planted
K_true latents with a decaying spectrum + isotropic noise, rows split by planted blocks →
K(0.8) = K_true, the shipped projector spans the planted latents at |cos| ≥ 0.9, and pure
noise → K = 0;
(b) **nested rows** — planted frame latent shared by all cells of a frame + per-cell private
latent + a planted position factor, rows blocked frame ⊂ cell ⊂ 5 km block: the block null
must sit at λ ≈ 1 (no inflation from within-frame dependence), and the position R² badge
must fire on the planted position factor and stay quiet on the others;
(c) **containment** — planted CLS scores that are exact linear functions of region means →
R² ≈ 1; independent → R² ≈ 0, both under the held-out-block protocol;
(d) **scoring identity** — pooling-then-projecting == projecting-then-pooling for the 8×8→4×4
map (linear), to 1e-5.
Marker `outputs_synthetic/region_axis_battery/REGION_AXIS_BATTERY_CERTIFIED.marker`.

## 8. Cost and ordering
CPU covariance path (d ≤ 4096; 12.8M × 4096 fp16 = 105 GB streamed from the 7B sample
files; cross-covariance accumulation may use a GPU through the gated queue). Deflated null
at 12.8M rows is the dominant cost (~12× the CLS run) — the registered mitigation is
accumulating the null's cross-covariances on the GPU, never subsampling the rows. Runs after
`PATCH_STREAM_CERTIFIED.marker` + the 7B pass; before registrations 2 (region SAEs) and 3
(region ↔ term scoring), which consume the frame.

## 9. Decisions (user, 2026-09-02 17:15)
- **Q1 block scale → 5 km** (the certified CLS null) for the permutation null and the
  held-out/split halves; 500 m reported as a sensitivity. (Supersedes the "500 m cells"
  wording in `patch_stream_prereg.md` §7.1.)
- **Q2 the 8×8 frame → ViT-L only** (single-view reproducibility rule, §3); the 7B fit-sample
  8×8 is a reported cross-check (§5), not part of the frame.
- **Q3 position → both variants derived; RAW is the default** the Element Atlas consumes
  (layout badged, never removed); cell-centered ships as the "what" channel.
- **Q4 4×4 corpus scoring → all four views** (ViT-L + Layer-A 7B / AIM / V-JEPA2 exist on
  every row): the three-backbone check at every image.

## Amendment 1 (2026-09-02 17:46, battery-forced, BEFORE first real-data use)
The §7 battery (`s35_region_axes.py battery`) rejected two parts of v0.1 on planted truth:
1. **8×8 single-view rule → MIN canonical cosine.** The s31-B *mean* canonical cosine over the
   top-k score subspaces over-counted (K 16 vs 12 planted): k perfect dimensions dilute one
   unreproducible one. The sequential rule now uses the **minimum** canonical cosine (cos of the
   largest principal angle — the same subspace criterion as the CLS rule); the mean curve is
   still reported. Corrected: K 12/12, alignment 0.999, pure noise → K 0.
2. **Nested-row null → block permutation of FRAMES + within-frame CELL-ORDER shuffle** in the
   permuted views. A plain block permutation keeps every frame's cells in order, so a per-cell
   position factor is invariant under it and the null SATURATES (measured null95 2.98 of max 3
   under a planted position factor → nothing certifiable past component 1). The amended null
   keeps the rows of a frame together (within-frame dependence preserved) while breaking the
   cross-view alignment of position, which is then tested like any other shared structure and
   badged `layout`. Measured: null95 ≈ 1.20, K 9 = 6 frame + 3 position, exactly 3 components
   badged, ΣR² 2.97, planted position factor inside the score span at min canonical cos 0.995;
   cell-centered variant K 6 (frame only), null95 ≈ 1.21. The null swap is applied to the
   certified `s32.discover` for the duration of the call only (`discover_nested`); s32 is not
   edited. Battery (b) gates restated to exactly these checks; the generator's position factor
   is planted at unit-scale std (real position effects are strong).
Battery: 19/19 gates PASS (incl. a GPU-vs-CPU null identity gate — the permutation null may be
accumulated on a GPU, `S35_GPU=1`, same permutations ⇒ same statistic to 1e-5); marker
`REGION_AXIS_BATTERY_CERTIFIED.marker` (module-sha pinned; re-run after any code change).
Stages: `battery → gather → derive → crosscheck (7B two-view, RAM-heavy, separate) → score`;
`score` carries a self-check (fit frames through the corpus int8 path reproduce the derive path,
p99 rel. err < 0.02) that gates `REGION_AXES_DONE.marker`.

## Amendment 2 (2026-09-05 01:50, data-forced, before any consumer uses the 8×8 frame)
The first real 8×8 run stopped at K = 7 with a cliff: min canonical cos 0.98 at k=7, **0.08 at k=8, 0.905 at k=9**;
eigenvalues 8 and 9 are tied (ratio 1.009), so the two halves' top-8 spans include different members — ordering
jitter, the failure the CLS rule handles with a containment margin (s32 Amendments 2+4) and which the v0.1 single-view
rule (half-A vs half-B top-k) lacked; the battery's planted spectrum had no ties. **The 8×8 rule is now the registered
containment form:** c_k = min canonical cos between the shipped FULL-fit top-k score span and each half's top-(k+3)
span; K(bar) as before. Battery arm (a′) gains a planted equal-eigenvalue pair (must recover K = 12; the half-half
curve is reported to show the collapse). The 4×4 four-view results are unaffected (s32 rule). The 8×8 lattice is
re-derived and re-scored with this rule; the K = 7 numbers are void.

## Note 2026-09-05 02:10 (ceiling → max_k 128; reporting only)
First real run: 4×4 four-view K(0.8) = 64 in both variants (raw K(0.95)=34, K(0.9)=53; cell-centered
K(0.95)=30, K(0.9)=58) and 8×8 under Amendment 2 K(0.8) = 63 (K(0.95)=42) — all at the instrument's
default `max_k` 64, i.e. right-censored. Per Amendment 5 of the CLS prereg (K is a CURVE, uncensored),
both lattices are re-derived at `max_k` 128 (ranks 64/128/256 swept) before any scoring; if 128 is
reached the count is reported as "≥ 128 (censored)". No rule change.

## Note 2026-09-04 21:20 (null strength — measured, reported; no gate change)
The pipeline/local-axes sessions measured that the certified `s32._block_perm` swaps blocks only within
exactly-equal-size classes, so on real block-size distributions most rows never move (25.5 % movable on
the 1M CLS anchor rows) and `null_ok` is close to vacuous at corpus scale; it was never the binding gate
(stability + pair floors bind). On the s35 fit-sample rows the frame-level swap moves **54.4 % of rows** at
5 km (2,161 blocks; sizes q10/50/90 = 2/37/216 frames) and 93.7 % at the 500 m sensitivity scale; the
nested null's within-frame cell shuffle moves every row for position-type structure regardless
(`region_axes/null_movable_fraction.json`). `null_ok` is read as CHARACTERIZATION in the s35 report; a
size-tolerant swap is a pending s32 amendment (theirs) that `discover_nested` inherits automatically.

## 10. Language
"Region axes are shared linear directions of region-token space with a discovered count;
they are numbered, not named. Names, where they appear downstream, are measured caption
terms." Never: "the model found N elements".
