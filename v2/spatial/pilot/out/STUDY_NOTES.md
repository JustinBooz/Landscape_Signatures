# Stage-0 spatial pilot — study notes (tile 2559-1142, Montreux; rendered 2026-08-26 15:22:41)

Everything below is a MEASUREMENT on one tile; nothing is a finding about Switzerland (draft §12: the pilot yields no quotable findings).

## 1. What the dataset is

- Scenes (viewpoints, M4 exact-coordinate groups): **1814**; frames: 2157; frames/scene 1.19.
- Sources (scene main source): {'mapillary_expansion': 1575, 'mapillary_sequence': 117, 'apple': 36, 'google': 35, 'flickr': 27, 'commons': 21, 'mapillary_pano_ch': 3}.
- Heading (census compass_angle, §11 route): frames 83.6% / scenes 92.8% (not used by the render — the record is north-anchored and rotation-free; heading joins at read time).
- LiDAR: both swissSURFACE3D cycles over the same tile — 2018 (LAS 1.2 pf1, 0.245 m mean spacing at the viewpoints) and 2024 (COPC 1.4 pf6, 0.206 m) — a cycle seam / change probe inside one tile. Classes: 2018 {1,2,3,6,9,17}; 2024 adds 14/15 (wire/tower), 26 = **façades** (pilot-measured: median 7.9 m above ground, 98 % co-located with roof points, 55 % single-return — the cycle-2 roof/façade split), 27 (small, building-related) and flags synthetic water.
- Ladder (β = 1.0, δθ = 0.1°): points < 300 m | dsm05 < 286 m | alti2 < 1146 m | GLO-30 to 250 km; γ = 0.001 (samples/ray 6729), k = 0.13.
- Rasters: alti2 NaN 9.9% (lake/France → GLO-30 fallback, recorded as provenance); GLO-30 box ±250 km, 40 tiles.
- Datum check GLO-30 (EGM2008, DSM 30 m) − swissALTI3D 2 m (LN02, DTM) on 180189 land samples: median +1.30 m, mean +4.89 m, p05/p95 -4.3/+26.1 m — no gross datum error (an ellipsoidal mistake would read ≈ +47 m); the spread is canopy/buildings + 30 m smoothing, not datum.

## 2. Cost (single core, numba, CPU only)

- Sweep (3,600 rays × 6729 geometric samples to 250 km): median 1.88 s/scene (p90 2.52).
- Points 2018: median 0.32 s/scene for median 4.21 M returns within 300 m (full density, no thinning).
- Points 2024: median 0.48 s/scene for median 6.24 M returns within 300 m (full density, no thinning).
- One cycle, all regimes: **≈2.4 s/scene** → 7,571,599 scenes ≈ **4,970 core-hours** (10.4 days on 20 cores); the sweep is 80% of it and is the target for the octree/COG-overview implementation (and GPU).
- Bytes/scene, compact record (one cycle): view+vis+ret sketches K=8 → 54 KB; K=16 → 108 KB; + horizon 3,600×(el f16 + log2r f16 + src u8) = 17.6 KB; + fractions/complexity/classes ≈ 47 KB. Full 500-bin histograms (study only): 6.9 MB/scene/cycle uncompressed.

## 3. What the record looks like (structure measurements)

| el bin | depth complexity (layers/sr) | visible coverage | sky | no-data (below horizon) |
|---|---|---|---|---|
| -90…-45° | 0.77 | 0.77 | 0.00 | 0.23 |
| -45…-25° | 0.87 | 0.87 | 0.00 | 0.13 |
| -25…-15° | 0.86 | 0.85 | 0.00 | 0.15 |
| -15…-10° | 0.88 | 0.83 | 0.00 | 0.17 |
| -10…-6° | 0.92 | 0.80 | 0.00 | 0.20 |
| -6…-3° | 1.14 | 0.83 | 0.00 | 0.17 |
| -3…-1° | 1.53 | 0.85 | 0.00 | 0.15 |
| -1…+0° | 9.64 | 0.99 | 0.00 | 0.01 |
| +0…+1° | 12.28 | 1.00 | 0.00 | 0.00 |
| +1…+3° | 9.53 | 0.98 | 0.01 | 0.02 |
| +3…+6° | 5.75 | 0.95 | 0.03 | 0.03 |
| +6…+10° | 4.45 | 0.89 | 0.09 | 0.07 |
| +10…+15° | 4.03 | 0.83 | 0.15 | 0.09 |
| +15…+25° | 1.47 | 0.72 | 0.28 | 0.13 |
| +25…+45° | 0.65 | 0.63 | 0.52 | 0.10 |
| +45…+90° | 0.55 | 0.55 | 0.83 | 0.00 |

Median depth per elevation bin, tile-wide (m): unoccluded VIEW vs first-layer VIS (2024):

| el bin | -90…-45 | -45…-25 | -25…-15 | -15…-10 | -10…-6 | -6…-3 | -3…-1 | -1…+0 | +0…+1 | +1…+3 | +3…+6 | +6…+10 | +10…+15 | +15…+25 | +25…+45 | +45…+90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| view | 2 | 3 | 5 | 8 | 15 | 61 | 311 | 117313 | 51063 | 22227 | 9410 | 2487 | 1552 | 388 | 23 | 14 |
| vis | 2 | 2 | 4 | 7 | 13 | 27 | 50 | 78 | 82 | 82 | 76 | 64 | 49 | 32 | 17 | 8 |

**Reading:** near the horizon (−1…+3°) the unoccluded record stacks ~8–12 terrain layers per steradian and its mass sits at 20–130 km — hidden context, exactly the ruling's semantics — while the visible surface (first layer) stays at 30–80 m in this tile: at eye level in a built lakeside town almost every direction is closed by a nearby façade or tree, and what the unoccluded channel reports is the terrain behind it. The two channels are not redundant: their RATIO is the enclosure measurement, and the first-layer channel is what an image can be compared against. Both are in the compact record; which one G-space is built on is a stage-1 question.

- Adaptive-bandwidth weighting (points): share of solid-angle weight assigned at the 0.1° / 0.5° / bin scale = [0.13, 0.17, 0.7] — the near field is mostly block/bin-scale, i.e. the sensor IS coarser than a 0.1° grid there (the §2.2 inner zone, now weighted rather than dropped).
- Provenance share of solid-angle weight (2024, bins with any weight): points 0.65, dsm05 0.00, alti2 0.06, GLO-30 0.29.
- Horizon source (2024): points 0.87, dsm05 0.00, alti2 0.02, GLO-30 0.11 of azimuths; mean horizon el 35.7°, min 4.2°, max 73.0° (scene means).
- Embeddedness DSM − eye: median -1.6 m; 29% of viewpoints sit inside the surface volume (under canopy/roof overhang/in a street canyon per the DSM) — badge, never filter.

## 4. K (sketch size) reconstruction curve

W1 = mean |CDF difference| in log2-depth units between the K-quantile sketch and the full 500-bin distribution, over occupied bins (2024). 0.1 log2 ≈ 7 % depth.

| K | view | vis | ret |
|---|---|---|---|
| 4 | 0.291 | 0.144 | 0.080 |
| 8 | 0.151 | 0.078 | 0.044 |
| 16 | 0.074 | 0.041 | 0.024 |
| 32 | 0.038 | 0.021 | 0.013 |
| 64 | 0.019 | 0.011 | 0.007 |

- uint16 fixed-point round trip over log2 ∈ [-2, 18]: max abs error 1.54e-04 log2 units (0.011 % depth) — the encoding is not a limiting factor.

## 5. β (LoD thinning) curve — the §2.2 knob, measured

Thinning p_keep = min(1, (s0 / (β r tan 5°))²); solid-angle weights self-normalise on the kept sample; importance weights 1/p on count channels. Same projected points, first 100 scenes, both cycles.

| β | kept fraction | W1 view (log2) | W1 ret (log2) | Σweight rel. err view | Σcount rel. err ret |
|---|---|---|---|---|---|
| 0.0625 | 0.1015 | 0.145 | 0.021 | 0.006 | 0.000 |
| 0.125 | 0.0330 | 0.258 | 0.078 | 0.028 | 0.001 |
| 0.25 | 0.0102 | 0.502 | 0.279 | 0.052 | 0.003 |
| 0.5 | 0.0030 | 1.113 | 0.892 | 0.061 | 0.011 |
| 1 | 0.0009 | 2.625 | 2.472 | 0.023 | 0.053 |

- Compare with the K row above: β must be chosen so that thinning error ≲ the sketch's own quantisation error at the chosen K; the panorama consumer (5° bins) needs β ≲ 1/8–1/16 for a K=8 sketch. Cost scales as ~β².

## 6. Mid-field surface model: DSM 0.5 m vs DTM 2 m horizon in the 1.15–3 km overlap band

- Per-scene mean (DSM − DTM) horizon elevation in the band: median 0.64°, p90 1.00°; fraction of azimuths where the DSM raises the band horizon by > 0.5°: 0.34; by > 1°: 0.22.
- Reading: a bare-earth DTM under-reads the skyline by ~1° (canopy + buildings) at 1–3 km — several 0.1° horizon bins. Production ladder: DSM overviews everywhere inside CH (never DTM), or DTM + VHM + buildings; GLO-30 is a DSM so the far field is consistent.

## 7. Cycle 2018 → 2024 inside one tile (change probe, near field < 300 m)

| class | share 2018 | share 2024 |
|---|---|---|
| ground | 0.380 | 0.375 |
| vegetation | 0.265 | 0.207 |
| building_roof | 0.295 | 0.226 |
| water | 0.016 | 0.092 |
| bridge | 0.005 | 0.004 |
| facade26 | 0.000 | 0.068 |
| unclassified | 0.039 | 0.026 |
| **building_all (roof+façade+27)** | 0.295 | 0.296 |

- Reading: building_all is identical across cycles — class 26 is the schema split (façades), not change. Water rises because 2024 carries 10 % synthetic water returns vs 0 % (flagged; exclude via p_synthetic). Vegetation share drops 0.265 → 0.207 (0.28 → 0.24 of ground+veg+building) — leaf-off timing, density-dependent classification, or real; a change-probe observation, not a conclusion.
- Horizon el (2024 − 2018) where both cycles' points define it: per-azimuth median +0.40°, per-scene median of medians +0.40° (p10/p90 +0.00/+2.20°); but |Δ| > 5° in 37 % of azimuths — the horizon MAX is set by the nearest tall object (median 22 m away) and flips with return density (2024/2018 returns ratio median 1.49). Stage-1 item: the horizon profile must be a robust first-layer statistic (e.g. the elevation where first-layer coverage ends, or a high quantile), not a max.

## 8. First look at a geometry space (NOT an analysis — instrument shakeout)

- vis_K8 (9216-D): variance in PC1/2/3 = 0.20/0.07/0.06; PCs for 90 % = 317.
- view_K8 (9216-D): variance in PC1/2/3 = 0.22/0.08/0.06; PCs for 90 % = 253.
- horizon (72-D): variance in PC1/2/3 = 0.47/0.15/0.11; PCs for 90 % = 7.
- vis_K8 PC1 correlates with mean sky fraction r = +0.65 and mean horizon el r = -0.73; PC2: +0.55 / -0.40.
- With ~1.8 k scenes in 1 km² this says nothing about Switzerland; it confirms the record feeds the instruments unchanged (vectors, distances, PCA) and that the low-order structure is openness/enclosure — the expected first axis of any isovist-like space.

## 9. What this pilot cannot tell yet / caveats

- h_cam is a per-source default (google/apple 2.5 m, Mapillary pano 2.0 m, else 1.6 m); the jitter/height sensitivity arm (battery GB-4) is not run here.
- datum_case (tunnel/bridge/indoor) from TLM3D is not attached; embeddedness is the only viewpoint badge.
- Points serve only < 300 m; the 300 m–1.15 km band is the 0.5 m DSM (no multi-return structure there). Extending points via the COPC octree is the production route (§2.2).
- Class fractions are count-weighted returns (2024 schema adds classes the 2018 cycle lacks); the sweep has no classes (no class raster in the pilot).
- The far field uses GLO-30 without a datum shift (measured offset above); the border seam control is not built.

Compact record written: `out/record_compact.npz` (584.5 MB compressed for 1814 scenes × 2 cycles = 157 KB/scene/cycle incl. both K and all three distributions).

## 10. Verification: is the near field actually at the highest resolution, and is the record spatially meaningful?

Two questions asked of the delivered data (2026-08-26), each answered by measurement.

### 10.1 The near field IS the raw cloud — but angular adequacy, not linear resolution, is what binds

Every return is consumed at full density (median **6.24 M returns per scene** inside 300 m at the 2024 cycle's
0.205 m spacing; no thinning in the delivered run), and the ladder puts points where the 0.5 m raster would be
2.4× coarser. But a second constraint governs the near field, and the resolution law as written (§2.2) does not
state it: a source with spacing s can only *fill* an angular bin of width δθ beyond

  r_adeq = s / tan δθ    (the range where one bin's footprint equals the sample spacing)

| source spacing | 5° record bin | 0.5° block | 0.1° horizon bin |
|---|---|---|---|
| 0.205 m (2024 cloud) | 2.3 m | 23 m | **118 m** |
| 0.244 m (2018 cloud) | 2.8 m | 28 m | **140 m** |
| 0.5 m raster | 5.7 m | 57 m | 287 m |

So the point cloud is more than adequate for the record's own 5° distribution bins essentially everywhere
(> 2.3 m), and *inadequate for the 0.1° horizon/first-layer channels inside ~120 m* — not because a better
source exists, but because no airborne survey resolves a 0.1° direction at close range (9 mm at 5 m).

Measured consequences (24 scenes, 2024 cycle, < 300 m):

| | 0.1° | 0.5° | 5° azimuth |
|---|---|---|---|
| directions with ≥ 1 return, −10…−2° | 0.38 | 0.68 | 0.76 |
| −2…+2° | 0.47 | 0.75 | 0.82 |
| +2…+10° | 0.54 | 0.79 | 0.86 |
| below −10° | 0.00 | 0.04 | 0.06 |
| above +10° | 0.06 | 0.21 | 0.24 |

- **Below −10° the near field is essentially unsampled in angle** — at eye level a 0.5° block at −45° subtends a
  2 cm ground footprint. This is geometry, not a defect: the ground under one's feet is information-poor and the
  record's own numbers agree (depth complexity 0.8 below the horizon vs 9–12 at it).
- **The 0.5 m DSM covers 0.59 of 0.5° blocks where the points cover 0.20**, and where both see a surface the DSM
  is nearer in 79 % of adequately-sampled blocks (median disagreement 2.3× in depth). A rasterised surface is
  *continuous*; airborne points sample vertical faces sparsely and near-nadir directions not at all.
- **What only the points can give:** 60 % of directions with a return carry ≥ 2 depth layers separated by > 1 m
  (median gap 14 m) — canopy over ground, foreground objects against a far wall. A 2.5-D raster can represent
  none of it, and it is exactly the distribution the record exists to store.
- **Grid adequacy:** first-layer log2-depth spread *within* one 5° × el bin is 0.41 (factor 1.33) against 0.75
  across bins (factor 1.68) — the 5° grid aggregates real angular structure, which is why the per-bin
  distribution (not a per-bin mean) is the right record.

**Design correction for §2.2:** the ladder must be chosen **per consumer**, not once per range. The 5°
distribution channels take the points; the 0.1° horizon and first-layer channels must take the continuous
surface inside ~120–140 m (or be cut at a coarser angular scale there). The delivered pilot uses points alone
inside 300 m for both, so its first-layer/horizon channels are sparse in the near field — visible directly in
`figures/nearfield_points_vs_raster.png` (saturated = a LiDAR return, pale = only the raster reaches it).

### 10.2 Spatially meaningful: yes as a place record; direction-specific correspondence is NOT established here

**A. Coherence.** Record distance between scene pairs against their geographic separation (400 k pairs):

| separation | 2–5 m | 5–10 | 10–25 | 25–50 | 50–100 | 100–200 | 200–400 | 400–800 | 800–1600 |
|---|---|---|---|---|---|---|---|---|---|
| record distance / global median | 0.59 | 0.68 | 0.78 | 0.86 | 0.89 | 0.92 | 0.97 | 1.05 | 1.08 |

Monotone, Spearman +0.34; with records shuffled across space the same pairs give 1.00 flat and ρ = −0.00. The
record measures a place, and neighbouring viewpoints agree — the viewpoint-nugget measurand, at 0.59 of the
global scale for 2–5 m neighbours (parallax, not noise).

**B. Against the images taken at the same places — place-level only (user ruling 2026-08-27: the record
augments place-based data; it is never aligned to individual photos, whose heading metadata is unreliable).**
Using the full 360° scene record (no view window), pairs of frames from different scenes: geometry distance
predicts DINOv3-7B embedding distance with partial Spearman **+0.15 given geographic separation** (separation
alone +0.18; records reshuffled between scenes −0.01). The record carries information about what photographs
at a place look like beyond mere proximity — which is what an augmentation needs. A direction-specific version
of this test was run and discarded: it is confounded by capture covariates on one tile and is outside the
registered scope (M4 scene level, 4-crop marginalization).
