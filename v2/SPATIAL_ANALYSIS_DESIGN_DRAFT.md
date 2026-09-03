# Spatial analysis (LiDAR) — design draft

**Status: v0.4 DRAFT (2026-09-02: THE SPATIAL LEG IS A FROZEN 3-D FOUNDATION ENCODER — §2A supersedes the rendered panorama record as the primary artifact; v0.3 2026-08-26; v0.2 2026-08-23; v0.1 same day, revised on user request "review and
improve" after a five-agent research + review pass: SOTA descriptors, SOTA learned-geometry /
cross-modal methods, repo grounding, adversarial technical review, methodology review). The
user is iterating on this design elsewhere — this document records the current best design and
was not executed until 2026-08-26, when the user gave the go for the stage-0 one-tile pilot (§12), now running at `v2/spatial/pilot/` (Montreux tile 2559-1142); nothing beyond stage 0 is being executed. Supersedes nothing; `future_work.md` §2a-1/§2a-1.1
remain the registered idea record. §0 summarizes what changed from v0.1 so the parallel
iteration can diff quickly.**

## 0. What changed v0.1 → v0.2, in one block

**v0.2 → v0.3 (2026-08-26).** §2.2 rewritten from fixed radial regimes (R_pts 200 m / R_dsm /
R_far) to a **resolution law — constant angular sampling**, s\*(r) = β·r·tan δθ, with a source
ladder (raw returns → DSM overviews → GLO-30) selected per range by the rule; "regime" becomes a
per-bin provenance code; the near field is the full cloud (user ruling: 0.5 m is not good enough
close in, and the cloud is better than that); cost ∝ log radius; β is the single stage-0 knob
(§12 items 11–13). The stage-0 pilot is DELIVERED at `v2/spatial/pilot/`. **2026-08-27 (user ruling):** the record augments PLACE-based data and is never aligned to individual photos (§11 demoted to a nuisance covariate); §2.2 gained the measured per-consumer angular-adequacy constraint; cantonal/municipal point clouds finer than swissSURFACE3D are being inventoried (`v2/spatial/POINT_CLOUD_SOURCES.md`).

1. **Epistemic inversion.** v0.1 analyzed ~100 hand-named channels (openness, enclosure,
   canopy…) and demoted the distribution panorama to a model-facing target — predetermined
   qualities as the analysis substrate. v0.2 makes the **panorama the primary record**, builds a
   **geometry representation space (G-space) from it, run through the same certified instrument
   suite as a FOURTH representation co-equal with the three visual backbones**, and makes
   **cross-modal concordance the central discovery stage**. The named channels survive as a
   derived compatibility sidecar + interpretation vocabulary — they annotate results, never
   define them (§3–§7).
2. **The v0.1 panorama format was unbuildable.** fp16 linear metres overflow at 65,504 m — the
   245 km true-horizon ruling is unrepresentable; a single fp16 "class" channel is incoherent
   for a categorical; (nearest, spread) collapses the registered distance-DISTRIBUTION ruling
   (cannot see bimodality — the ruling's own motivating case). v0.2: log-depth quantile
   sketches, class fractions, explicit radial-regime provenance, asymmetric elevation bins
   densified at the horizon (§2).
3. **Heading/alignment is now a load-bearing section** (§11) — absent from v0.1 despite being
   registered in §2a-1.1. Measured facts: a national Mapillary census on disk carries
   `compass_angle` for 18.5M images; joined to the corpus it covers **65.6% of frames / 78.4%
   of scenes**; the Mapillary pano lanes get absolute per-crop azimuth from census heading +
   suffix yaw.
   Skyline registration closes google/apple. Without this the SLFM decode target is ill-posed
   and the form-vs-appearance comparison loses its per-frame view geometry.
4. **Corrected claims:** "zero new plumbing" is true for site/place instruments and the s26
   point-sidecar loader, **false for s24** (leakage-safe manifest-only by design + prereg
   block) and **partly false for s11b** (registered `NUISANCE_FIELDS` extension needed);
   storage is ~3–5× the quoted 92 GB in the repaired format and the ~830 GB scene asset had no
   home; EXTERNAL_4 siting collides with the SLFM shard-cache earmark (§13–§15). A
   post-rewrite verification pass (arithmetic recomputed independently) is folded in: uint16
   fixed-point depth encoding, the source-sufficiency regime-boundary rule, corrected
   horizon-artifact pricing, the s25-extremity-not-archetypes correction, the Q1–Q4 mapping.
5. **New content:** exhaustive discovery program incl. eight programs only this modality can
   run (change field, seasonal transmittance, heading recovery, coverage-bias audit, hidden-
   context field, cycle-seam natural experiment, urban-morphology × arch-block, STL/LABES
   enrichment) (§6); a 10-arm certification battery incl. planted-nuisance detectors (§8); a
   gate-risk register with wording rules (§9); a literature-anchored channel taxonomy with the
   canonical citations (§7); physics conventions (curvature/refraction, DSM/DTM cross-border
   seam) (§2.3).

## 1. Fixed rulings (design constraints, not review targets)

1. **Viewpoints = the existing 7,571,599 scene coordinates** (exact-LV95 groups over the frozen
   16,576,564-frame corpus, `build_scene_collapsed.py` convention — this is also **M4, the
   registered scene-level primary estimand**, a clean alignment). The path-network extension
   (20 m snapped) waits until there is a reason to speak about unimaged places; the
   coverage-bias audit (§6 C4) works within this ruling via read-time queries of the scene
   asset, persisting nothing.
2. **No occlusion modeling.** Bin points by (azimuth, elevation); store the **distance
   DISTRIBUTION per bin**. Occlusion = derived readout (nearest cluster = first surface);
   transmittance = measured, not modeled; the descriptor carries its own uncertainty; the named
   cost (context, not visibility) is converted into a measurement (§6 C5).
3. **Radius = the true horizon** (4.5 km flat geometric, 4.8 km refracted; ~245 km refracted
   for 4,000 m peaks ⇒ cross-border DEM required).
4. **Full 360°, never a 90° window.** Rotation handling is a pair of registered metrics (§3),
   not a crop.
5. **Scene as asset, viewsheds as views**: national scene model rasterized once; per-scene
   persisted artifacts compact; full-res descriptors re-renderable (re-render determinism is a
   stage-0 measurement).
6. **Eye-level datum = DTM + camera height** (per-source height table, not a global constant —
   the ruling fixes the formula, not the constant; §2.4).

## 2A. THE SPATIAL LEG (v0.4, user ruling 2026-09-02) — frozen 3-D foundation encoders, an equal leg

**Ruling.** The spatial representation is NOT a hand-built record. It is the embedding of the point cloud around
each scene position under a **frozen 3-D foundation backbone**, exactly parallel to the image leg (DINOv3-7B /
AIM-7B / V-JEPA2 on a crop) and the language leg (text encoder on captions). One vector per scene; no
fine-tuning; instrument, never evidence. §2–§2.6 below (the panorama record) are retained only as an
interpretation/compatibility aid and as the source of the measured near-field facts that fix the input support.

**Backbones (decided).** (i) **Utonia** (Zhang, Wu et al., ICML 2026; PTv3 + RoPE, 137 M; self-supervised
across five domains incl. a real airborne-LiDAR domain, "HK Remote", 6,136 scenes — the only candidate with
nadir-survey data in pretraining) = **primary leg**. (ii) **Sonata** (Wu et al., CVPR 2025; PTv3, indoor-heavy)
= same-family control. (iii) **Concerto** (NeurIPS 2025; PTv3, joint 2D–3D self-distillation against DINOv2) =
the deliberately **image-aligned probe**: its spatial–visual concordance is partly inherited by construction, so
the Utonia-vs-Concerto contrast measures how much of any shared spatial–visual subspace is real correspondence.
Object-scale models (Uni3D, PointLLM, StruMamba3D, PointChain) are out of scope. All three: code Apache-2.0,
weights CC-BY-NC 4.0 (academic use only — recorded). Representation-generality across a second *family* (non-PTv3
scene-level SSL) is an open item, not a blocker.

**Input contract (place-based, per the 2026-08-27 ruling).** For scene s at (x, y, z_DTM): the classified
point cloud within a horizontal radius R of (x, y), all returns, noise classes removed, densest available
source per the best-density rule (§2.2, `sources_registry.json`), `coord` centred on the scene (CenterShift,
z included), optional `color` (none for swissSURFACE3D — intensity is NOT colour; left absent), optional
`normal` (estimated or absent — stage-0 measurand). No heading, no view window, no crop alignment. R and the
voxel grid are stage-0 measurands with defaults R = 100 m, grid = the encoder's granularity-rescaled 0.02 m
equivalent. Point budget per scene ≈ π R² × density (100 m at 18 pts/m² ≈ 0.57 M returns) — within PTv3
inference range; the GridSample voxelisation is the only thinning, and it is the encoder's own.

**Granularity.** Utonia's *Perceptual Granularity Rescale* — «we rescale coordinates so that each point cloud
matches a shared perceptual granularity before positional encoding … the rescaling factor can be adjusted to
match the desired granularity» — is the single knob that maps our 15–120 pts/m² nadir clouds onto the encoder's
expected scale. Its value is stage-0 measurand #1 (swept; chosen by frozen-feature structure, never by a label).

**Pooling to a scene vector.** From the encoder's hierarchical output: (a) mean over the coarsest level, (b)
mean over the finest level mapped back to input points, (c) the concatenation of level means (multi-scale) —
all three persisted; which one G-space uses is chosen by the instrument suite (stability/kNN structure), not
by hand. Multi-radius (R ∈ {50, 100, 200} m) yields the form-scale ladder for free.

**Provenance per scene:** encoder id + checkpoint hash, source id/density/year/class schema, R, grid, rescale
factor, normal on/off, n_points in, n_points after voxelisation, wall-clock.

**Stage 0 (spike, Montreux tile 2559-1142, both LiDAR cycles, GPU 1).** Measurands: (1) rescale-factor sweep
per encoder; (2) frozen-feature structure through the project's own instruments (PCA spectrum, intrinsic
dimension, kNN structure, H0) — characterised, not gated; (3) **place-level** relation to the image
embeddings of the frames at those scenes — full-scene embedding vs DINOv3-7B, partial on geographic
separation, shuffle null (the test that survived the 2026-08-27 ruling); (4) cross-encoder agreement
(kNN-overlap / CKA, Utonia↔Sonata↔Concerto; Concerto's excess agreement with the image leg is the inherited
part); (5) 2018↔2024 cycle stability of the embedding (a place descriptor must be survey-invariant beyond
real change); (6) R and pooling sensitivity; (7) cost per scene → national GPU-hours. Everything is a
measurement; nothing is a finding about Switzerland.

**What this replaces.** §3–§4 (G-space built from the sketch; the certified suite on G-space) now run on the
encoder embeddings unchanged — the suite consumes vectors, and these are vectors. §5–§6 (concordance,
disagreement programs) are unchanged in logic and cleaner in practice: four embedding blocks. §7 (named
channels) survives only as an interpretation vocabulary for probing the embedding, computed from the rendered
record where needed. §8 (battery) shrinks to encoder-level certification (planted-structure recovery through
the frozen encoder) — to be rewritten. §10 (SLFM) gains a native third tower: the frozen spatial embedding is
a direct contrastive/decode target.

## 2. The rendered record — DEMOTED (v0.4): interpretation/compat aid only

### 2.1 Grid and per-bin content

- **Grid:** 72 azimuth × 16 elevation bins (default; stage 0 measures the information curve and
  may revise). Azimuth **north-anchored absolute** (LV95 grid north; grid-vs-true-north
  convergence documented) — absolute orientation is physically meaningful in an Alpine country
  (aspect, insolation, valley axes); geometry has no camera-heading nuisance, so anchoring
  costs nothing. 72 nests exactly onto the 36-bin compatibility channels. Elevation edges
  **asymmetric and densified at the horizon** (e.g. −90…−45…−15…−6…−2…0…+2…+6…+15…+45…+90 —
  exact edges fixed by the stage-0 information-content curve): flat-terrain horizons live at
  0–5°, valley walls at 10–30°, and below-horizon terrain is most of the near field on any
  slope; equal-angle ±90° would put nearly all signal into 1–2 bins. (The edge list above is a
  10-bin illustration; the 16-bin default densifies further within ±10° of the horizon.) Bin
  edges recorded in the artifact metadata. Every scalar reduction declares its angular weighting — bin-uniform,
  solid-angle, radiation (sin 2θ, the SVF convention), or distance-decay — never mixed silently
  (the classic SVF-literature comparability failure).
- **Per bin:** (i) **K-quantile sketch of log-depth** (default K=8; stage 0 fixes K from
  {8,16} by the W2-reconstruction curve; equispaced quantiles ⇒ L2 between sketches =
  discretized 2-Wasserstein distance, up to a fixed 1/√K normalization and in log-depth space —
  the metric property that makes the raw record an honest distributional representation every
  existing instrument consumes unchanged); (ii) **log1p(return count)** (fp16 loses integer
  exactness above 2048 — near-field bins exceed it); (iii) **class-group fractions** over a
  cycle-robust superset {ground, vegetation, building (façade+roof merged — forced by the
  cycle-1/2 schema split, a documented acquisition constraint), water-synthetic,
  bridge/structure, other}; (iv) **sky fraction** (solid-angle fraction above the terrain
  horizon — sky is a censored observation, never a zero distance; sky vs no-data kept
  distinguishable); (v) **regime/provenance code** and (vi) **synthetic-point fraction** — both
  packed uint8 side channels, not fp16 arithmetic channels (a 3-valued code in fp16 would
  repeat v0.1's class-channel mistake).
- **Depth encoding: log-depth everywhere, forced not stylistic.** fp16 max = 65,504 — linear
  metres cannot represent the 245 km horizon at all. Preferred encoding: **uint16 fixed-point
  over a declared range** (log₂(d/1 m) ∈ [0, 18] → uniform ~0.01% relative depth error; the
  de-quantization is affine, so the W2/L2 property is preserved exactly). fp16 log-depth is
  the fallback (≤ ~0.5% worst-case, binade-sawtooth, worst in the 65–245 km band — the
  "uniform relative error" folklore is false for fp16-of-log). Log over inverse depth matches
  MDE practice; inverse rejected — it starves the far field that defines Alpine scenes.
  Spreads as log-ratios. Encode/decode round-trip check in the battery.

### 2.2 Resolution law — constant angular sampling (replaces the fixed radial regimes)

**Rule.** The record is angular, so the resolution it needs is angular. At range r the finest
angular bin that consumes that range, δθ, needs linear sampling

  s\*(r) = β · r · tan δθ    (β ≤ 1: oversampling factor; 1/β samples across a bin footprint),

and at every range the renderer uses the **coarsest available source level whose spacing ≤
s\*(r)**. β is the single free parameter and is fixed by stage 0 from the sketch-
reconstruction-vs-cost curve (§12 item 11). Nothing else — no radius — is chosen by hand.

**Source ladder** (spacing → range beyond which it suffices, β = 1; halving β doubles every
radius):

| source | spacing | 5° panorama bin | 0.1° horizon bin |
|---|---|---|---|
| raw returns (swissSURFACE3D) | s₀ = the cloud's **measured** spacing per tile: ~0.22–0.26 m at the nominal 15–20 pts/m²; cycle-1 floor 5 pts/m² ⇒ 0.45 m; cycle-2 floor 10 ⇒ 0.32 m; new-generation (2026) finer | 2.9 m | 143 m |
| 0.5 m DSM (swissSURFACE3D raster) | 0.5 m | 5.7 m | 286 m |
| DSM overview / swissALTI3D 2 m | 2 m | 23 m | 1.15 km |
| DSM overview | 10 m | 114 m | 5.7 km |
| Copernicus GLO-30 (cross-border) | 30 m | 343 m | 17.2 km |

**Consequences.**
- **The near field is the full point cloud, never a 2.5-D raster.** 0.5 m is insufficient
  inside ~6 m for the panorama and ~300 m for the horizon, and a raster has no façades, trunks
  or under-canopy structure — the content of eye-level near views. The cloud's multi-return
  vertical structure is what the distribution descriptor exists for.
- An **inner undersampled zone** r < s₀/(β·tan δθ) (≈3 m at 5°, β = 1) where even the sensor
  is coarser than a bin — carried by the count channel, never interpolated. Also carried, not
  fixable: airborne LiDAR samples vertical surfaces sparsely regardless of ground density, and
  cycle 1 merged façades into roofs.
- **Cost per viewpoint ∝ log(r_h / r₀)**: shell area ∝ r, required density ∝ 1/r². The v0.2
  200 m point cut was a cost heuristic and is gone; the point regime extends as far as the
  octree has a level finer than s\*(r).
- **Regime boundaries are no longer constants but consequences of the source list.** "Regime"
  survives as a **per-bin provenance code** (which source/level served the weighted majority of
  the bin) — still persisted, still never mixed silently; the planted seam-ring test (§8)
  applies to every ladder seam, not one.
- **Achieved angular resolution is recorded** per scene and azimuth, δθ_eff(r) = s_source(r)/(β·r):
  new-generation tiles get a finer near field automatically; near-border scenes get
  GLO-30-limited horizon resolution — recorded, not hidden.

**Near-field density rule (user ruling 2026-09-01): the near field always takes the BEST AVAILABLE DENSITY at
each place.** This is a design constraint, not an option to be traded against cost, and it needs no
density-comparison experiment to justify it. The ladder therefore resolves per scene against a registry of
sources (`v2/spatial/sources_registry.json`, verbatim provenance in `v2/spatial/POINT_CLOUD_SOURCES.md`):
highest density first, national swissSURFACE3D as the floor, source id + density + year + class schema persisted
as provenance on every scene. Measured consequence for the frozen 7,571,599-scene corpus, open sources only:
**0.7 % of scenes at 120 pts/m² (NE), 1.3 % at 100 (GE), 13.2 % at 85 (AG), 39.5 % at 25–40 (gen-2
swissSURFACE3D), 45.3 % at 15–20 (gen-1)** — weighted mean 34, median 32 pts/m², rising to a national 25–40 as
the 2024–2029 gen-2 rollout completes (per-canton assignment: `v2/spatial/canton_source_assignment.csv`). The
paid Riviera (50–150 pts/m², covers the Montreux pilot tile) and Lausanne clouds are the only places where the
rule is blocked by licensing rather than by data.

**Angular adequacy is a SECOND constraint, and in the near field it is the binding one (pilot-measured
2026-08-26).** s\*(r) picks a source by LINEAR resolution; a source of spacing s can only *fill* a bin of width
δθ beyond r_adeq = s/tan δθ. For the 2024 cloud (0.205 m measured spacing): 2.3 m for the 5° record bins, 23 m
for 0.5°, **118 m for the 0.1° horizon bin** (2018 cloud, 0.244 m: 2.8 / 28 / 140 m). Inside r_adeq no source
resolves the bin — 0.1° at 5 m is a 9 mm footprint — so the ladder must be chosen **per consumer**: the 5°
distribution channels take the points (adequate beyond ~2.3 m), while the **0.1° horizon and first-layer
channels take the continuous surface inside ~120–140 m**, or are cut at a coarser angular scale there. Measured
on the pilot tile: point coverage of 0.5° blocks inside 300 m is 0.68–0.79 near the horizon, 0.04 below −10°
(eye-level nadir directions subtend centimetre footprints — physics, not a defect), against 0.59 of blocks for
the 0.5 m DSM; where both see a surface the DSM is nearer in 79 % of adequately-sampled blocks, because airborne
returns sample vertical faces sparsely while a raster is continuous by construction. What the points alone give:
**60 % of sampled directions carry ≥ 2 depth layers > 1 m apart** (median gap 14 m) — the content a 2.5-D raster
cannot represent and the record exists to store. Grid check: first-layer depth spread *within* a 5° × el bin is
a factor 1.33 against 1.68 across bins — the coarse bin aggregates real structure, which is why the per-bin
DISTRIBUTION rather than a per-bin scalar is the record.

**Measured channels are never subsampled.** Return count and transmittance are computed on the
full-density returns wherever points serve; if the point regime is thinned for cost, thinning
is importance-weighted (w = 1/p_keep) so the record estimates the full-resolution quantity,
and a stage-0 arm certifies thinned ≡ full within a stated tolerance (§12 item 12).

**Implementation.** Points: an octree LoD — swisstopo publishes swissSURFACE3D as zipped LAS
per STAC item; the scene asset converts it to **COPC** (PDAL), whose levels halve spacing, and
node selection at level ⌊log₂(s\*(r)/s₀)⌋ by node distance is Potree's screen-space-error rule
applied to a 360° viewpoint. Surfaces: COG overview pyramids (0.5 → 1 → 2 → … m) of the DSM,
then GLO-30. Far field: geometric range stepping (§2.3) — the same rule in the along-ray
direction. The stage-0 pilot (`v2/spatial/pilot/`, 2026-08-26) implements the ladder with
full-density points out to the horizon-driven point range and 0.5 m DSM → 2 m DTM → GLO-30
beyond, and measures the DTM-vs-DSM mid-field horizon bias for the production decision.

### 2.3 Physics conventions

- **Curvature + refraction corrected everywhere**: el = atan(Δh/d − d/2R_eff), R_eff = R/(1−k),
  k = 0.13, recorded in metadata. At 245 km the drop is ~4.7 km geometric (~4.1 km with
  k = 0.13) — degrees of horizon error if ignored; not a correction but the signal. Verify
  SwissRad10's convention before using it as the external check.
- **Far-field sweep**: constant angular step ⇒ geometric range steps (multi-resolution; naive
  0.5 m stepping to 245 km × 3,600 azimuths is arithmetically impossible — §2a-1.1's own
  point). Accuracy vs an exact reference on ~100 viewpoints is a stage-0 measurand.
- **Cross-border consistency**: inside CH the surface model is the 0.5 m DSM (the skyline IS
  canopy + buildings); Copernicus GLO-30 is also a DSM — construct-consistent — but in EGM2008
  heights vs LN02: the vertical-datum shift applied at the border is recorded; the border seam
  is a registered negative-control layer for every field map.
- **Horizon profile at high resolution is REINSTATED** (v0.1 dropped it; §2a-1.1 persists it):
  per-scene 3,600-bin horizon elevation + the **horizon distance profile** r_h(φ), log-encoded
  per §2.1 (linear fp16 overflows) — the channel that separates a 3 km ridge from an 80 km
  one, which horizon angle alone cannot. Angle-only ~7 KB/scene ≈ 55 GB; angle + r_h ~14 KB ≈
  109 GB national. It is the source of truth for all horizon-derived channels, the input to
  skyline registration (§11), and the SwissRad10 concordance check at 1°.

### 2.4 Measurement-model channels (the descriptor carries its own uncertainty — as named data)

Per scene: dominant tile id + **survey cycle id + flight date** (mixed-cycle flag; for
double-covered tiles a deterministic selection rule — **closest-to-image-date**, with the other
cycle retained as a per-scene change probe feeding §6 C6); local point density; `lidar_date`
and per-frame `delta_t_days` (image date − LiDAR date, signed — buildings appear/disappear and
vegetation grows ~0.3–0.5 m/yr across Δt; a GWR-derived `built_change_flag` turns predictable
mismatch into a measured mask and feeds §6 C1); **embeddedness** =
DSM − (DTM + h_cam) (positive ⇒ viewpoint inside the surface volume — badge, never silently
render); `datum_case` ∈ {open, bridge, tunnel/gallery, indoor-suspect} from TLM3D (kunstbaute —
tunnels put the synthetic viewpoint hundreds of metres above the camera; bridges put it under
the deck); per-source **h_cam table** (phone ~1.5 m, vehicle mast 2–3 m; ruling 6 licenses
per-source heights; Mapillary's SfM `computed_altitude` is API-available and never harvested —
a candidate height/position-quality source, noted in §15); `position_quality` tier (Mapillary GPS ~3–10 m ≈ the near-field structure
scale; Flickr retained rows are accuracy 15–16 = street/block; Commons coordinates are often
the SUBJECT, not the camera — badged subject-coordinate-suspect). Near-field channels carry the
tier; horizon/far-field channels are insensitive to it and stay universal. LAS noise classes
excluded from all statistics; powerline class excluded from nearest/verticality, counted in
fractions; synthetic water contributes to horizon/SVF but is excluded from spread/transmittance
calibration. **Transmittance is named `transmittance_leafoff`** — all flights are leaf-off; the
deciduous/conifer asymmetry is a usable species signal only if named (SwissRad10's paired
leaf-on/off modeling is the citable treatment).

### 2.5 Persisted artifacts and honest storage

| artifact | key | size |
|---|---|---|
| Panorama record (72×16; K=8: 16 fp16 ch + 2 uint8 → 38 KB/scene; K=16 → 56 KB) | scene | **~300–440 GB** |
| High-res horizon (3,600 bins; angle-only 7 KB vs + log-encoded r_h 14 KB) | scene | ~55–109 GB |
| Named-channel vector (~120 ch fp32, §7) | scene (+frame-broadcast view) | ~3.6 GB (+~8 GB) |
| National scene asset: the classified cloud as a **COPC octree** (the §2.2 LoD structure; the registered sparse point-statistics / vegetation-density voxel layer is a derived view of it) + 0.5 m DSM + class raster with COG overviews **(the voxel layer stays registered** (without a persisted point-level asset, ruling-5 re-renderability holds only for the raster-served ranges — the panorama record would be the sole persisted artifact for the point-served range; the COPC/voxel asset is what makes near-field re-render and the multi-radius form-scale spectrum exact) | — | **~830 GB (the registered planning figure — future_work's compacted product, not "raw"); any COG compression gain is a stage-0 MEASUREMENT, not a planning assumption** |

v0.1's "~12 KB/scene, ~92 GB" was the impoverished format only. Siting per §13. Full-res
anything re-renders from the scene asset (ruling 5).

### 2.6 Keys, joins, coverage

- **Scene-keyed parquet is canonical** (M4 estimand alignment); a **frame-broadcast
  manifest-aligned view** ships for drop-in consumption, with the written rule that scene-level
  estimands consume the scene table or collapse first (~2.19 frames/scene would otherwise
  inject pseudo-replication — exactly what the s23 n_eff audit exists to catch). Both carry
  `image_uid` AND `global_index` (PROGRAM_SPEC §5 declares `image_uid` the join key; shipped
  sidecars are still positional; s26's point-sidecar loader hard-requires `image_uid` under
  `*_v2` — carrying both serves every consumer).
- **Flickr/Commons scenes (227,719 = 3.0% of scenes, exclusively theirs) get geometry too** —
  never dropped; near-field channels badged by `position_quality` (the battery's GPS-jitter arm
  yields the honest per-channel tolerance that calibrates the badge). Coverage fraction
  reported per source lane.
- **"Zero new plumbing", corrected:** true for the site/place instruments (variety field,
  zones, transitions, s25/s26) and the s26 point-sidecar loader; **false for s24** (manifest-
  only leakage-safe by design + `permanova_v2` prereg block required); **partly false for
  s11b** (registered `NUISANCE_FIELDS` extension = a dated prereg amendment). §13.

## 3. G-space — geometry as the fourth representation

- **G-raw = the concatenated per-bin quantile record is the canonical geometry
  representation** — the project's own canonical ruling (raw representation, zero DR, DR
  diagnostic-only) applied to the new modality. The W2 property (§2.1) makes plain L2 on G-raw
  an honest distributional metric that FAISS/kNN/Leiden/HDBSCAN/H0 consume unchanged.
  **Standardization is per channel-TYPE block, not per channel**: the depth-quantile block
  stays in raw log-depth units (preserving the W2 property within it); count/fraction blocks
  get their own documented scaling; the block weights are declared and their sensitivity is a
  battery arm (GB-8) — mixed-unit block weighting is exactly the kind of choice that must be
  characterized, not hidden.
- **Two registered metrics, disagreement a readout, not a choice:** **M-abs** (north-anchored,
  as stored — anisotropy is signal: south-facing slopes, valley axes) and **M-rot**
  (rotation-set: min over cyclic azimuth shifts, or L2 on per-elevation circular-Fourier
  magnitudes — exactly SO(2)-invariant; the Scan-Context store-oriented/compare-invariant
  convention). The **M-abs vs M-rot neighborhood-divergence field** measures how much of
  geometric identity is orientation — a discovery object. First-harmonic phases (direction of
  max obstruction, drift azimuth) are kept as named channels: the anchored information the
  magnitudes discard. Escalation if a complete invariant is ever needed: the bispectrum.
- **Spectral views** (derived, not primary): circular-Fourier per elevation band; per-degree
  spherical-harmonic power spectra per log-depth shell (Kazhdan) — a mathematically complete
  basis answering "did you predetermine?" from the other side; truncation is a documented,
  sweepable smoothing parameter.
- **Learned encoders: policy.** No learned geometry encoder in the analysis path. If the raw
  record's instruments prove insensitive, a small geometry-only MAE/JEPA encoder (circular
  padding; geometric-shortcut countermeasures per Sonata) may be added later as a separately
  battery-certified fifth representation. **No image co-training, no nearby-viewpoint
  contrastive positives by default** (spatial positives build geography into the space and
  inflate every image↔geometry concordance through the common spatial confounder). **Banned as
  geometry representations: image-distilled or joint 2D-3D pretrained encoders**
  (SLidR/ScaLR/SEAL/Concerto/CLIP-3D) — they import the visual space and poison
  form-vs-appearance. Pure-3D pretrained (Sonata, ALS-BEV-MAE) at most as comparators with the
  domain gap documented.
- G-space gets the full backbone treatment: its own tag (`geom_pano` beside
  `native4096`/`native1664`/…), kNN graphs, manifest alignment (trivially exact — same rows).

## 4. The certified instrument suite runs ON G-space

Same instruments, same conventions, before any cross-modal question — each battery-recertified
on distributional supports (§8):

- **Intrinsic dimension** (LB gated, TwoNN upper indication, DANCo/FisherS/PH-dim cross-check;
  the A4 single-ID moratorium applies to geometry scalars too). *What is the intrinsic
  dimensionality of Swiss terrain-form as seen from eye level — vs the visual ~13–25?*
- **Topology/clusterability** (full-data H0, certified V2 gap, dip, HDBSCAN regimes). *Is form
  a continuum too, or does form have modes (Alps/Plateau/Jura) that appearance smooths over —
  or vice versa?* No pre-registered answer; either outcome is a finding.
- **Co-equal partition paradigms** (Leiden/HDBSCAN/soft-mixture; disagreements are findings).
  The primary characterful-forms instrument is **form extremity via the s25 idiom**
  (independent-shuffle null; QC contract on constructed extremes) — per the user's 2026-08-04
  decision that retired archetypes as the characterful-places answer; AA on G-space runs only
  as the declared legacy comparator, mirroring its visual-space status. It inherits the
  M3-analog dependency: the support-boundary geometry of G-space must be measured first (a
  boundary vs merely running out of samples licenses or denies the extremity reading, exactly
  as M3 does for s25).
- **Fields**: form localizability (s15 analog), form gradient field (s16 analog with the nugget
  from the battery's jitter floor), form variety field, soft-mixture entropy as the transition
  representation.
- **Cross-representation axis derivation**: geometry joins the MCCA/axis machinery as a fourth
  view — **producing a NEW, separately named axis frame that sits BESIDE the registered
  32-axis frame; the registered frame is never re-derived, renumbered, or revised** (it stays
  the atlas/interpretation anchor; adding a view changes every MCCA solution, so the four-view
  frame is a new instrument, not an update). Axes shared by all four = strongest candidate
  real structure; visual-only axes = appearance axes (a finding, not a failure); geometry-only
  axes = **latent form axes vision misses** (a finding nothing else could produce). Gated
  behind B14 (ruler validity) like all axis characterization.

## 5. Cross-modal concordance — the central discovery stage

Machinery: the pairwise-generic s07l pattern with geometry as one side of every pair; alignment
is exact row identity. All measures vs **spatial-block permutation nulls** (row-permutation is
insufficient — spatial autocorrelation is a common cause of image↔geometry concordance; s23
n_eff machinery applies), and against within-modality ceilings (self-pairs).

- **Neighborhoods:** full-data kNN-overlap Jaccard@k/recall@k — reported **as curves over
  gallery size**, never a single number (mutual-kNN agreement collapses at million-scale
  galleries; 2025–26 representational-alignment corrections adopted, incl. privileging
  local-structure measures after null calibration).
- **Global space geometry:** debiased/minibatch CKA (unbiased HSIC — the naive estimator is
  upward-biased in high-d), SVCCA, orthogonal Procrustes, 20M-pair distance Spearman, plus
  **geodesic concordance** (do the manifolds agree on paths, not just neighborhoods — s07n
  idiom).
- **Shared-vs-specific decomposition (the discovery core):** AJIVE/DIVAS multi-block
  decomposition over the FOUR blocks (DINOv3-7B × AIM × V-JEPA2 × geometry) — data-estimated
  joint / partially-shared / individual structure, where "shared by the three visual models AND
  geometry" vs "shared by the visual family only" is exactly the Q3 headline distinction
  (candidate real structure vs appearance-family structure); rCCA/PLS as the classical
  cross-check, **the canonical-correlation spectrum itself the finding** (report the decay
  curve, never a count of shared components). Both directions symmetrically, with buffered
  spatial-block-CV intervals.
- **Predictive-skill fields, both directions:** where is appearance form-predictable; where
  does form under-determine appearance — continuous maps, Plate-I idiom.
- **Per-visual-axis form-groundedness spectrum:** for each registered axis, the
  geometry-predictable fraction with CI — a spectrum over axes, ordered, **never dichotomized**
  into form vs surface axes (the dichotomy is permissible prose about the spectrum's ends,
  never a variable in downstream computation).
- **Four-quadrant reading** (s07l precedent): spaces-agree + partitions-disagree ⇒ shared
  continuum, cuts arbitrary; both high ⇒ form-grounded structure; visual-only ⇒
  appearance-borne (surface, culture, materials — the interesting residual, not noise);
  geometry-only ⇒ form structure the backbones do not encode.
- **Directional probing/stitching** (frozen-encoder probes geometry→z_img and z_img→G) for the
  form-vs-surface attribution readouts — leakage-safe (probes are readouts, not representation
  builders). Explicitly-labeled shared-space constructions (DCCA/multimodal-contrastive) are
  instruments only; their geometry tower is never "the geometry embedding."
- **Extremity concordance:** do form extremes host appearance extremes — form-extremity ×
  appearance-extremity via the s25 idiom (independent-shuffle null preserving each channel's
  marginal; QC contract on any constructed-extreme sampling).
- **Form-scale spectrum:** descriptors re-rendered at multiple radii from the scene asset
  (near-field / mid / horizon — ruling 5 makes this nearly free) → **per-visual-axis form-scale
  spectrum**: which spatial scale of terrain each axis reads.
- **s26 concordance scheme:** G-space profile-similarity joins the s26 local-spectrum
  concordance panel as a new scheme beside canton / elevation / STL / Urban Portrait — one
  line of plumbing, and "territory whose complexity organizes like its FORM vs unlike it"
  becomes measurable.

## 6. Disagreement & residual programs (only this modality can run these)

- **C1 Change field:** per-row (image date, LiDAR date) are known; localized image-vs-geometry
  disagreement indexed by the date pair = a **dated change field** (construction, forestry,
  landslides) — disagreement as signal, no single modality has it.
- **C2 Seasonal transmittance:** leaf-off LiDAR porosity × leaf-on/off photo dates → the
  seasonal appearance delta as a measured covariate (upgrades the month-FE nuisance treatment
  to a physically grounded one).
- **C3 Heading recovery** (§11): skyline registration → per-frame viewing azimuth as a
  **measured covariate** — converts the project's largest nuisance (axis-1 within-place
  R² = 0.81 viewing direction) into an analyzable variable; enables direction-resolved fields.
- **C4 Coverage-bias audit:** geometry is computable anywhere from the scene asset (read-time
  queries; ruling 1 intact). G-space distribution at image viewpoints vs an area-weighted
  sample of Switzerland = **the coverage bias of the visual atlas measured in form terms** —
  the standing landscape-vs-coverage question, characterized as a distributional shift, not a
  verdict.
- **C5 Hidden-context field** (ruling 2's named cost, converted): visible-subset readout
  (read-time visibility query) vs full-context descriptor; the divergence maps how much of each
  scene's terrain context is invisible from eye level — landscape secretiveness/enclosure no
  photograph carries.
- **C6 Cycle-seam natural experiment:** scenes straddling the cycle-1/2 seam = same form,
  different acquisition — the real-data complement of battery GB-5.
- **C7 Urban morphology × the architecture subspace:** canyon/enclosure geometry vs the phase-6
  arch block — is the regional building-character signal (canton-lift 3.66×) form-carried or
  surface-carried?
- **C8 STL/LABES grounding:** chance-aware enrichment (s12b machinery) of G-space structure vs
  the official typologies — description, not validation.

## 7. Named channels — interpretation + compatibility layer (demoted, and made citable)

The ~120-channel vector survives with changed roles: (1) **compatibility sidecar** — computed
FROM the panorama+horizon record (single source of truth; it can never disagree with the
record), manifest-aligned, consumed by the existing statistical instruments; (2)
**interpretation vocabulary** — G-space axes/regions/archetypes are *named* by regressing onto
the channels, exactly how VLM naming annotates visual axes; **no analysis result may be defined
in terms of a named channel**; (3) **literature bridges** to the landscape-perception canon.
Channel families are declared in metadata (multivariate consumers take one block per family —
~half the v0.1 list was near-collinear by construction).

Taxonomy (each channel = a named, citable functional of the record; [DTM] = terrain-raster
sidecar at the viewpoint, a documented different projection domain):

- **A. Sky & horizon:** h(φ) 36-bin (decimated from the 3,600 record); **horizon distance
  profile r_h(φ)**; radiation-weighted SVF (Zakšek/Steyn sin²-annulus) AND geometric sky
  fraction (both named — they differ); positive AND negative openness per radius (Yokoyama —
  negative openness needs the deep elevation floor §2.1 provides); circular-Fourier magnitudes
  + first-harmonic phase; skyline variation + jaggedness Σ|Δh|; horizon class fractions
  (terrain/canopy/building skyline); solar-arc obstruction (solstice arcs, SwissRad10/CanRad
  idiom).
- **B. Depth structure (isovist family):** radial log-depth quantiles per sector and per
  USFS distance zone (fg/mg/bg 0–0.8/0.8–8/8+ km); 2D/3D isovist area/volume; **drift vector**
  (magnitude + azimuth); radial skewness/dispersion/circularity/convex deficiency;
  **occlusivity** (solid angle of radial discontinuities — how much hidden space borders the
  view); depth-shell occupancy spectrum; SH power per shell; incidence-angle channel (enables
  visual magnitude, Chamberlain & Meitner); view depth/vdepth; Shannon diversity of the
  visible mosaic (Benedikt 1979; Batty 2001;
  Morello & Ratti 2009; Tabrizian 2018/2020; `viewscape` R).
- **C. Vegetation structure (the ecology vocabulary — this literature IS the interpretation
  theory of the record):** directional gap probability **Pgap(φ,θ)** + Beer–Lambert effective
  PAI (Jupp et al. 2009 hemispherical-scanning lidar = formally our per-bin object, with
  estimation theory incl. MacArthur–Horn); within-bin attenuation spread (the "tight vs wide
  cluster", named); FHD/VCI entropy; canopy cover in view (>2 m convention); canopy height
  percentiles [CHM/NFI sidecar]; green horizon fraction; VGVI-compatible distance-decay green
  visibility (Labib).
- **D. Built form:** building solid-angle fraction; façade angular-height distribution; canyon
  H/W equivalent (Oke); **façade continuity** (run-length, momepy-streetscape 2025);
  directional frontal profile (per-scene λ_F analogue, Grimmond & Oke); built-horizon fraction
  + building skyline jaggedness; nearest-façade log-distance; λ_P/footprint stats [GWR/TLM
  sidecar]. Verticality derived GEOMETRICALLY (elevation extent of building returns at
  near-constant range), robust to the cycle-1/2 façade schema split.
- **E. Terrain form [DTM]:** multi-scale TPI (100 m/1 km/10 km); geomorphon class (10-form;
  itself an openness functional); slope, eastness/northness (the circular-safe aspect
  convention); Minár-named curvatures; VRM; terrain-only vs full-surface horizon delta
  (h_DTM − h: how much enclosure is terrain vs objects); visible-terrain relief.
- **F. Water:** water-in-view fraction by distance zone (Nutsford blue-space); nearest water
  distance + azimuth; lake-horizon flat-arc length; synthetic-point share as its uncertainty
  twin.
- **G. Acquisition & uncertainty (§2.4 as named channels):** cycle id, flight year, density,
  per-bin count, empty-bin-below-horizon fraction, synthetic fraction, ground-return fraction,
  range-truncation/GLO-30 azimuth mask, embeddedness, datum_case, position_quality, h_cam
  source, delta_t, built_change_flag.

**Vocabulary discipline (Q4 tie-in):** where a channel measures a construct in the registered
Rodewald/Leg-C indicator set (openness, enclosure, human-relative scale…), it is cited by the
registered indicator NAME (the named-never-coded ruling) — the geometry channels become the
*measured* leg of those constructs, never a parallel invented vocabulary.

Related-work anchors (novelty statement): SwissRad10 (national synthetic hemispherical images
from the same point cloud — hemisphere-only), Moser & Grêt-Regamey 2025 (national cumulative
building viewsheds), Visual Capital 2023, the 86M-viewpoint VGVI line, the 3D Isovist World
Model (2026 — spherical depth maps as world-model targets, 100 m radius, buildings only), and
the image-paired-geometry datasets HoliCity (panorama + CAD-model depth, London) and Workman &
Jacobs 2021 (DSM-rendered geometry supervising street-level depth). **Nothing published stores
a full-sphere, true-horizon, class-resolved distance-DISTRIBUTION record at national scale —
that combination is the claim.**

## 8. Certification battery (stage 1) — certifies instruments, never findings

Planted-answer datasets through the REAL extraction + instrument code (`LANDSCAPE_VARIANT=
synthetic` pattern, isolated outputs; certification markers per house convention). Scope of
"all tuning on planted truth only": **instrument and verdict-threshold tuning** — the stage-0
FORMAT decisions (K, grid, edges) are measurements on real data of which no verdict is a
function, the same distinction as the probe-calibrated QC thresholds:

- **GB-1 planted form families**: discrete landforms / morphing ramp / **drowned-form** (form +
  realistic nuisance tail) → H0/V2-gap/Leiden/HDBSCAN response on G-raw, separation floors.
- **GB-2 known intrinsic dimension** on distributional records (the estimators were certified on
  embeddings; the quantile-sketch support needs its own pass).
- **GB-3 analytic scenes** (cones/planes/ridges with closed-form horizons): horizon, sky
  fraction, far-field splice, curvature/refraction exact to tolerance; a known peak at 200 km.
- **GB-4 viewpoint perturbation**: jitter 1–20 m + camera-height error → per-channel sensitivity
  = the **measurement nugget** every spatial instrument carries, and the honest Flickr/Commons
  badge calibration.
- **GB-5 acquisition nuisance response**: same scene at cycle-1 vs cycle-2 density and schema →
  per-channel sensitivity table (quoted with findings, never a scene-exclusion rule).
- **GB-6 transmittance semantics**: known-porosity synthetic canopies → expect ONE-DIRECTIONAL
  semantics (wide ⇒ porous; tight ⇒ solid only within certified density regimes) — the
  soft-mix-ambiguity precedent.
- **GB-7 rotation-metric behavior**: M-abs vs M-rot on anisotropic vs isotropic scenes.
- **GB-8 metric-choice characterization**: log vs linear, K∈{8,16,32}, and the §3
  block-standardization weights → **characterizes the stage-0-frozen choices** (stage 0 fixes
  K from {8,16}; GB-8's wider sweep is a documented revision trigger, not a default-setter).
- **GB-9 concordance-instrument nulls**: planted shared/specific subspaces across paired
  synthetic modalities → CKA/CCA/kNN-overlap recover the planted shared fraction; spatial-block
  nulls calibrated.
- **GB-10 external cross-instruments**: sky-fraction/SVF vs **SwissRad10**, horizon vs
  **HORAYZON**, on real tiles — instrument certification against independent national products,
  zero field work.
- **Nuisance-detector plants** (the badges are instruments too): synthetic water sheet,
  powerline string, salt-and-pepper noise, regime-boundary ring, schema-boundary step,
  encode/decode round-trip. Certification report = per-channel recovery AND per-badge
  precision/recall (qc_thresholds.json pattern).

**The battery never gates findings:** no battery threshold becomes a real-data filter; no
real-data finding is conditioned on a battery verdict; "pass/fail" may only ever modify
"instrument." Standing conventions carried: excluded/under-covered sites are reported, never
padded (NaN and counted); split-half by capture ID, never by frame.

## 9. Characterization discipline (gate-risk register)

Every stage-3-style deliverable is a **field, spectrum, or distribution with uncertainty**.
Banned in findings prose: "passes/fails/confirms/validated", "physically grounded" as a binary
predicate ("grounded" appears only with a degree and an interval). Specific recasts:

| v0.1 phrasing | risk | recast |
|---|---|---|
| "which visual zones are physically grounded" | grounded/ungrounded badge | per-zone **groundedness field** + CI; ordering allowed, classification banned |
| "where form-edges and appearance-edges coincide" | binary coincidence | **co-gradient field** (angle+magnitude concordance, continuous, mapped) at 2–3 MATCHED bandwidths (reuse s16 machinery on the geometry vector — different supports/smoothing manufacture or erase coincidence), tile-vintage stripes as negative control; cross-edge distance distributions; spatial lag (do appearance edges lead/lag/offset form edges — the Röstigraben question in form terms) |
| "channels that carry landscape signal" (SLFM) | carries/doesn't threshold | continuous supervision weights from the measured shared-variance spectrum (§10) |
| nuisance panel | quality filter dropping scenes | covariates characterized + residualized; scenes badged, never excluded (QC contract) |
| pilot | pilot concordance quoted as validation | pilot outputs = instrument readings + cost curves only; no Switzerland-level claims at pilot n |
| shared-by-all-four | requirement | the strongest tier of a graded evidence ladder; modality-specific structure is a finding at its own tier |

## 10. Folding into SLFM

- **Primary: geometry as DECODE TARGETS** — unchanged, and now precedented (4M's tokenized
  geometric targets; SLidR/ScaLR/SEAL evidence the signal exists; probe3d: DINO-family features
  decode visible-surface depth well, cross-view consistency weakly — so the decode-failure map
  is itself informative). Geometry is never an input to the image tower; deployment stays
  image-only; leakage contract untouched.
- **The target contract is TIERED (fixes v0.1's ill-posedness — a 360° target from a ~90°
  vehicle-relative crop is undefined without heading):** (i) rotation-invariant channels
  (Fourier magnitudes, SVF, quantile summaries) = universal decode target for ALL frames;
  (ii) ~~heading-masked visible-window panorama loss~~ — **NOT pursued (user ruling 2026-08-27: no
  per-photo alignment; heading is unreliable)**; the place-level target is the full scene record
  marginalized over view direction; (iii) full-context 360° prediction runs as a **probe, not a
  training promise** — its spatial skill map (where the unseen landscape is predictable from
  one view) is a finding; its confound (the model can succeed by internally localizing) is
  controlled by the mandatory companion baseline: **every "sees form" number is reported as the
  increment over a location-only baseline** (predict geometry from coordinates alone, no
  image). Per-channel loss types declared (log-depth L1, count Poisson/log-L2, class fractions
  CE/Dirichlet) — an L2 grid loss on a categorical channel is incoherent. Escalations named:
  a generative head (flow matching, the amodal-depth SOTA answer and the project's existing
  Tier-C idiom) if sharp multimodal decode ambiguity appears (which side of the ridge?); a
  HEALPix/DeepSphere spherical decoder if equirectangular pole distortion ever measurably
  biases training (not adopted now — the scene is horizon-band-dominated where the distortion
  is minimal).
- **Promotion is discovery-driven, not gated:** the §5 shared-subspace analysis IS the
  supervision specification — the geometry-supervised structured block (phase-6 pattern)
  predicts the record projected onto the discovered shared directions, **weighted continuously
  by the measured concordance spectrum**; weak directions get weak weight, not exclusion; any
  compute floor is an engineering budget, documented as such, never quoted as evidence about a
  channel. Geometry-specific (vision-orthogonal) structure is left to the location tower.
- **Guards, pre-registered before training:** geometry-block dims' relationship to the MDN
  location head declared; field-quality metrics reported with AND without geometry blocks; the
  landscape-vs-coverage probe (§6.3 idiom) re-run after adding geometry supervision (aux
  supervision must not launder memorized location identity — all p(location|image) eval on
  buffered spatial-block splits). The **location tower consuming the geometry vector directly
  is clean** (location-side, like geodata/LABES). Distillation direction is one-way forever:
  image→geometry heads fine; geometry→image-space distillation would void §5.
- SLFM eval gains a seventh panel: G-space concordance of the student (the §4.6-style
  host-space question inherits a fourth reference).

## 11. Heading — a nuisance covariate, NOT an alignment (user ruling 2026-08-27)

**The record augments place-based data. It is never aligned to individual photographs.** Heading metadata is
unreliable (crop suffixes are vehicle-frame yaws; the census `compass_angle` is a proxy), and a precise per-photo
view alignment is not achievable — the registered position stands: scene level (M4) with 4-crop-mean
marginalization. Consequences for this design: the record is scene-keyed, north-anchored, and consumed as a
PLACE descriptor — full 360°, either rotation-invariant summaries (azimuth-marginal distributions, horizon
statistics, azimuthal power spectrum) or the full rotation-equivariant record where an instrument can handle it;
no heading-window slicing, no skyline registration for alignment, no per-photo depth comparison. Heading survives
only as the registered **B8 nuisance covariate** (comparison axis, never a promotion) where a consumer needs a
capture-direction stratum. Measured for the record (2026-08-23): census heading exists for 65.6 % of frames /
78.4 % of scenes; it is not load-bearing anywhere in this design.

## 12. Sequencing (revised arc)

**Stage 0 — one-tile spike (real data, precedes the battery — the battery must run on the
frozen format, and the format decisions are stage-0 measurements).** One hard tile (high
relief + forest + urban + lake; a cycle seam if available). Pre-stated measurands: (1) per-
viewpoint wall-clock by regime + national extrapolation (100 ms ⇒ ~210 machine-hours; 1 s ⇒
~2,100 — the build-scale decision this informs is an engineering budget, the user's); (2) I/O
under tile-batched vs scene-ordered traversal (scenes
are geographically shuffled; rendering must be tile-clustered); (3) actual bytes/scene + the
scene-asset compression ratio (the 830 GB planning figure is only revised by this
measurement); (4)
bin-resolution + quantile-K information curves (fixes the grid and K); (5) descriptor
sensitivity under jitter/height arms; (6) far-field sweep accuracy vs exact reference; (7)
SwissRad10 concordance on the tile; (8) re-render determinism per regime (persisted sketch ≡ re-render, bit-tolerance stated;
exact in the point-served range only if the COPC/voxel asset ships — §2.5); (9) **the registered first empirical question: does the distribution
descriptor predict image content better than a clean depth map** — dual criteria, stated: for
the SLFM decode role, cross-modal predictiveness; for the independent-modality role, physical
fidelity + jitter stability (the two roles may prefer different K — then both are kept, and
the roles cite their own); (10) **G-space instrument cost** — G-raw at 72×16 is ~18,000-D ×
7.57M scenes (~4.5× the width of native4096): extrapolate the kNN/FAISS build, MST, and memmap
traffic at the candidate K/grid points — the information curve may argue for K=8/smaller grid
as a *measured* trim (a measurement, not a DR). (11) **β** — the §2.2 oversampling factor — from the
sketch-reconstruction-vs-cost curve, separately for the 5° panorama and the 0.1° horizon
consumers; (12) **LoD-thinned vs full-density record difference** (importance-weighted thinning,
§2.2) at a stated tolerance — the certification that thinning is a computational device, not a
change of the record; (13) the **cost-vs-radius curve** (confirming the log law) and the
**DTM-vs-DSM mid-field horizon bias** in the ladder's overlap band — the measurement behind the
production choice between DSM overviews everywhere and DTM + VHM + buildings.

**Stage 1 — battery** (§8) on the frozen format. **Stage 2 — designed pilot: 3–4 tiles**
spanning Jura/Plateau/Alps/south-of-Alps, both cycles, ≥1 seam (not one 50×50 km square — a
single block cannot span the acquisition strata). Deliverables are measurements: national cost
with error bars; real-data viewpoint nugget (co-located frame pairs) vs the synthetic floor;
seam characterization (C6 first data); G-space dry-run with small-n caveats; end-to-end
sidecar plumbing consumed by one existing instrument unchanged; concordance first-light
labeled instrument-shakeout. **Declared now: the pilot yields no quotable findings about
Switzerland.** **Stage 3 — national build** (7,571,599 viewpoints) → **Stage 4 — G-space
instrument suite** (§4) → **Stage 5 — concordance + disagreement programs** (§5–§6) →
**Stage 6 — interpretation, SLFM supervision spec, atlas plates** (new checkbox layers under
the existing Swiss-border-occlusion and axis-numbering contracts). Every stage
checkpoint-driven, resumable, skippable; heavy lanes via the serial memory-gated queue with
`ManagedOOMPreference=avoid`.

## 13. Registered-apparatus alignment (hard constraints from the grounding pass)

- **Q1–Q4 mapping (ANALYSIS_REFRAME):** the epistemic guard below ("cannot revise the
  continuum verdict") is the **Q1** guard; the G-space instrument suite (§4) extends **Q2**
  (manifold geometry as measurement) to a fourth representation; the concordance/shared-
  subspace program (§5) feeds **Q3** directly (shared-by-four = the strongest construct tier);
  the interpretation vocabulary (§7) is a **Q4** object tied to the registered Rodewald/Leg-C
  indicator names.
- **Estimand:** scene-level = M4, the registered primary estimand — the scene-keyed artifact
  aligns by construction; frame-level consumers get the broadcast view + the written collapse
  rule. Corpus frozen at 16,576,564 frames; no new rows (audit points in C4 are read-time
  queries, never rows).
- **Leakage contract (§6.4):** geometry is location-derived ⇒ decode-targets + location-tower
  input are compliant; image-tower input is forbidden. `default_feature_spec()` precedent
  noted.
- **SLFM epistemic contract:** instrument, never evidence — no v2 finding re-derived through
  the geometry modality; G-space cannot revise the continuum verdict, zones, or axes; it is a
  fourth representation and a supervision source.
- **Prereg mechanics:** s24 geometry factors require a dated `permanova_v2` block (currently
  absent — paperwork launch-blocking); s11b vintage/density/leaf-state columns require a dated
  `NUISANCE_FIELDS` amendment; B8 is the registered home for heading (reuse its wording:
  comparison axis, never a promotion; no materialized residual memmaps); **B14 gates axis
  characterization** — "axes × geometry" waits on ruler validity; A8: every emitted p states
  its n_eff definition.
- **Naming:** step numbers 27/28 are TAKEN (s27 dimension-regions, s28 region-eigenstructure);
  s30/s31 also taken ⇒ the lane takes **s32+** or a named module (recommend `geom_*` named
  modules + the `geom_pano` tag); the geometry-programme B*/M*/A* register and WSF_READINESS
  B* are different namespaces — never cross-reference by bare number; artifacts disambiguate
  by VARIANT name, never by tag.
- **Storage policy (lsblk-before-bulk; drive facts measured 2026-08-23):** root 300 G free —
  no; DISK_2 (NVMe ext4) 785 G; EXTERNAL_4 (USB-SSD ext4) 860 G but is the HF-cache/Flickr
  home; **EXTERNAL_3 (932 G, empty) is now exfat — the policy line calling it vfat/4 GiB-capped
  is stale — but it is a SPINNING USB disk (ROTA=1; policy: spinning = archives only)**, so it
  can only be the COLD store (reformat ext4), with the hot working tile set staged on DISK_2
  ("actively-written path is NVMe"). **Named conflict for the user:** SLFM_SPEC earmarks
  EXTERNAL_3/4 for a 1.5–2 TB shard cache — scene asset + panoramas + shard cache do not
  co-exist; decide explicitly. The vector sidecar (~4–8 GB) lives beside
  the other sidecars in `graph_pipeline/outputs_v2_*`. swissALTI3D is NOT downloaded
  (`dem_cache/` empty — tile list only): the DSM/DTM bytes are net-new either way.

## 14. Data notes carried + extended

**Point-cloud sources finer than swissSURFACE3D (inventoried 2026-08-27, user request):**
`v2/spatial/POINT_CLOUD_SOURCES.md` — cantonal/municipal airborne LiDAR at 16–120+ pts/m² (Geneva 2023/2025
≥ 100 pts/m² open; Neuchâtel 2022 ~120 pts/m² open COPC via STAC; Aargau 2024 85 pts/m² open; Zürich 2021/22,
Luzern 2024, BL 2024 ≥ 16 pts/m² open with façade classes; Lausanne 2024 and Cartoriviera 2024 (the pilot tile!)
50–150 pts/m² but paid/no-republication), plus the new-generation swissSURFACE3D (2024–2029, min 15 / mean
25–40 pts/m², COPC). The ladder (§2.2) takes the densest available source per place; the record carries the
source, its density and its year as provenance — a mixed-source national record is the design, not a compromise.

swissSURFACE3D ships in two cycles (5 vs 10+ pts/m² minimums; cycle 1 merges façades into
roofs, cycle 2 splits; leaf-off, snow-free; synthetic points over water/bridges) — per-tile
vintage from STAC ids; cycle id + flight date are first-class channels (§2.4), the seam a
negative control (§8) and a natural experiment (§6 C6). swissALTI3D (0.5 m/2 m products) is the
DTM datum; the mid-field surface is the 0.5 m DSM rasterized from swissSURFACE3D; Copernicus
GLO-30 (DSM, EGM2008) is the cross-border far field with the datum shift recorded. SwissRad10
(national CC0, synthetic hemispherical images from the same point cloud, leaf-on/off,
hemiphoto-validated) and HORAYZON are the external certification instruments (§8 GB-10).
Vegetationshöhenmodell NFI 1 m is the canopy sidecar for §7 C. GWR gstat/gbauj feed
`built_change_flag`. TLM3D kunstbaute feeds `datum_case` (ties into the registered Control C
tunnel probe). 9.08% of frames sit outside CH (the scrape margin) — outside-CH scenes carry
the same outside-CH treatment as every other sidecar (badged, excluded from CH-masked maps by
the standing border-occlusion contract).

## 15. Open decisions (for the user; everything else above has a stated default)

1. **Storage allocation** between the scene asset, the panorama family, and the SLFM shard
   cache (the EXTERNAL_3/4 conflict, §13). Two routes: (a) reformat EXTERNAL_3 ext4 as the
   cold store (it is spinning — cold only) + DISK_2 hot staging; (b) DISK_2 as the single
   home — but note the reclaim levers live on OTHER volumes (421 GiB v1 outputs on ROOT;
   73 GiB flickr duplicates on EXTERNAL_4; ~304 GiB per-shard CLS `.pt` not on DISK_2, and
   pending its consumer audit), so (b) only works with an explicit migration step (e.g.
   offload DISK_2's cold tars into root space freed by the v1 purge); without that, (a) is
   the only arithmetically coherent route.
2. **K, grid and β** defaults are stage-0-measured; confirm the two-role rule (§12 stage 0, item
   9) that SLFM-target K and analysis-record K may differ.
3. **Heading materialization** as manifest columns (a manifest-touching change → needs its
   registered amendment slot), the skyline-registration build order vs the expansion identity
   screen, and whether to harvest Mapillary SfM `computed_altitude` (API-available, never
   harvested) as a height/position-quality source.
4. **Whether C4 (coverage-bias audit) runs in the first national pass** or waits for the
   path-network extension it naturally previews.
5. **Prereg amendments** to author when this leaves draft: `permanova_v2` geometry block,
   `NUISANCE_FIELDS` extension, the B8 heading lane, the G-space tag registration.
6. **Sequencing authority:** when stage 0 (real-data GPU/CPU work + net-new downloads) may
   enter the serial queue relative to the running campaign and the HELD SLFM / Element Atlas
   design sessions — a user call under the no-heavy-processes rule, not a default.
