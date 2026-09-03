# v2 local axis discovery — pre-registration (v0.1, 2026-09-02)

**Status: REGISTERED BEFORE THE BATTERY AND BEFORE ANY REAL-DATA RUN.** Written after
the user's rulings of 2026-09-02 ("discover the local axes not described by the global
axes … derived from the smallest or most stable discovered regions"; regions =
**joint zones**). Amendments land as dated edits BEFORE first real-data use, never after.

## Object
Shared cross-backbone linear directions that exist INSIDE a discovered region but are
NOT in the span of the 30 global axes (`v2/axis_discovery_prereg.md`, s32; the frame
B14 found locally inadequate — global-30 adequacy skill median 0.184, all 402 cells
< 0.7, pooled-PCA reference 0.551 ⇒ ~half of local top-30 variance is place-specific).
The local axis COUNT per region is DISCOVERED by the same registered rule as the global
count and published as a CURVE over the containment bar (0.8 = operating convention).

## Regions (fixed)
- The certified **joint-scheme zones of the 7B variety field at the K = 48 cut**:
  `outputs_v2_7b/variety_field/native4096/dimzones_assignment.parquet::zone_z_joint_k48`
  (prereg `config/s27_region_discovery_preregistration.yaml` amendment 3; K* = 48 is
  the certified ceiling of that instrument). Contiguity-Ward on a disconnected lattice
  yields 53 labels at this cut; all labels are zones — none merged, none dropped.
- Sites are the 2 km EPSG:2056 lattice nodes of the variety field; a frame belongs to
  the zone of its NEAREST lattice node (`round((e − e0)/2000)`), the Voronoi cell of the
  lattice. Frames whose nearest node is not a site (excluded below the matched-scene
  floor in s27) are unassigned and not used.
- **Ranking (report order + the "stable set" badge, never a filter):** ladder
  persistence = fraction of the cuts K ∈ {20, …, 48} of `zones_fullk.parquet` at which
  the zone's site set is intact (identical to a zone of that cut); tie-break = mean
  best-Jaccard of the site set against the AIM and V-JEPA2 joint-K48 zones. A zone is
  badged `stable` if persistence ≥ 0.5. Every zone is analysed; ranking orders reporting.
- Sensitivity (reported, not gating): none pre-registered; an AIM- or V-JEPA2-defined
  zone set would be a dated amendment.

## Frames
- 7B-anchored: rows kept by the registered corpus selector (dedup + content gate,
  `sae_fitpath.train_selector("7b_v2")`) ∩ `confident` rows of
  `outputs_v2_7b/cross_variant_alignment.parquet` (uid-joined `global_index_*` of all
  three backbones; positional identity is forbidden).
- Exchangeability blocks = **500 m cells** (EPSG:2056) within the zone; a block draws
  exactly B frames (seeded); cells with < B kept frames are dropped. Whole-block
  permutation therefore has ONE size class — the block permutation is complete, never
  degenerate.
- **Matched n (the s27 rule, verbatim):** every zone in a rung draws the SAME number of
  blocks; zones below the rung's block count are EXCLUDED from that rung and listed,
  never padded. Ladder (set from the measured coverage of the kept corpus — a design
  input, not an outcome: 9,487,963 kept+confident+assigned frames; blocks/zone at B=20
  q10 11 / median 543 / max 6,595; the smallest zones are sparsely captured):
  **rung A = 40 blocks × B = 10 (n = 400)** — exists to include the smallest zones; its
  power is MEASURED by battery arm 5 and reported, never assumed;
  **rung B = 150 blocks × B = 20 (n = 3,000)**; **rung C = 1,000 blocks × B = 20
  (n = 20,000)**. Every zone is analysed at every rung it qualifies for; the SHIPPED axes
  are from the highest rung; cross-zone comparison of counts is only within a rung.

## Residualization (what "not described by the global axes" means)
Per backbone v: Q_v = orthonormal basis of `axes_{v}_v2.npy[:, :30]` (the span is the
object). X_res = X − (X Q_v) Q_vᵀ on the raw L2-normed native embeddings; the per-zone
MCCA runs on the residual views. This is the s32 stepwise deflation with the global
frame as the pre-deflated block. Local axes are re-orthogonalized against Q_v before
use in any joint frame.

## Discovery (unchanged from s32 — the certified instrument is imported, not re-written)
MAXVAR MCCA over PCA-whitened residual views; per component: stepwise-deflated
whole-block permutation null (n_perm = 100, 95th pct), HALF-vs-FULL subspace containment
(halves by block, margin 3), in-sample and held-out (20 % of blocks) pairwise floors
(0.3). K_local(bar) published for bar ∈ {0.95 … 0.5}; **K@0.8 = operating convention**.
Whitening rank selected by held-out score from the grid: rung A {16, 32}, rung B
{32, 64}, rung C {64, 128, 256}. max_k: rung A 8, rung B 16, rung C 32. Seed 20260902.

## Tests (all reported; characterize, never gate — the count is a measurement)
1. **Not-global classification.** Each local axis (per view) is evaluated in every OTHER
   zone of the same rung at the same matched n: min pairwise |corr| of the three views'
   projections. Present in a zone iff min-pair ≥ 0.3. Class: `global-missed` if present in
   ≥ 80 % of other zones (a corpus-wide direction the global rank/count rule missed —
   itself a finding about the global frame), `shared-local` if present in 20–80 %,
   `zone-specific` if < 20 %.
2. **B14 adequacy closure.** On the B14 cells (`s33_b14_frame_adequacy` construction,
   same seed, 402 five-km cells, matched n = 256 split-half) the cell's zone-local axes
   are appended to the global frame; skill is recomputed with rank-MATCHED random and
   local baselines (frame rank r = 30 + K_local): closure = skill(global+local) −
   skill(global). Reported per cell and as median / q10 / q90.
3. **Nuisance badging.** Per local axis (7B projection within the zone): η² by capture
   source, by capture month, by UGC flag. Badge `nuisance-suspect` if any η² ≥ 0.10
   (the s27 capture-gate bar). Badged axes are reported with the badge — never dropped.
4. **Battery (marker-gated; `derive` REFUSES without a sha-pinned marker):**
   - arm 1 planted: 3 views, 4 zones, K_global = 8 shared latents everywhere + 3
     zone-specific shared latents per zone + private + noise; residualize on the PLANTED
     global frame → per zone K_local = 3 exactly; axes in the planted local subspace
     (min alignment ≥ 0.9); all classified `zone-specific`.
   - arm 2 shared-local: one extra shared latent present in ALL zones but withheld from
     the residualization frame → found in every zone and classified `global-missed`.
   - arm 3 negative control: global-only field → K_local = 0 in every zone.
   - arm 4 closure: on arm 1, the found axes' closure (rank-matched skill gain of
     global+local over global) must be > 0 and reach ≥ 0.9 of the closure the PLANTED
     local frame achieves on the same split. (Amendment 2026-09-02, before first real
     use: the first draft gated an absolute gain ≥ 0.3 — that number is a property of
     the generator's private/noise share, not of the instrument; measured 0.24 with the
     found axes matching the planted ceiling.)
   - arm 5 power (measured, not gated): arm-1 field at the rung-A size (n = 400,
     B = 10) and the rung-B size (n = 3,000) — K_local found per zone is the recorded
     detection floor of each rung (contiguity of the prefix is the only requirement).

## Outputs
`outputs_v2_7b/local_axes/`: `zones_ranked.parquet`, `zone_<id>/axes_<v>.npy` +
`discovery_report.json` (+ `.md`), `local_axes_summary.parquet` (zone, rung, n, n_blocks,
K@0.8, K@0.7, K_curve, persistence, xb_jaccard, badges), `axis_classes.parquet`,
`adequacy_closure.parquet`, `nuisance_badges.parquet`, `local_axes_report.{json,md}`.
Script `graph_pipeline/s34_local_axes.py`; driver `scripts/one_off/_run_local_axes.sh`;
battery marker `outputs_synthetic/local_axis_battery/LOCAL_AXIS_BATTERY_CERTIFIED.marker`.

## Language
No prompts, no names: axes are cited by zone id + index and by measured terms only.
