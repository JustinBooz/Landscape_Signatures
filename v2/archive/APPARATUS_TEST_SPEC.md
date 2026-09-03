> **ARCHIVED 2026-09-02** — superseded; kept for the record, NOT a live document. Current state: [`v2/README.md`](../README.md) · decisions: [`v2/DECISIONS.md`](../DECISIONS.md) · results: [`v2/RESULTS.md`](../RESULTS.md).

# Apparatus separation test — specification

Status: SPEC. Nothing has been run. Registers as the estimation half of the capture-geometry
residualized comparison lane already registered in `v2/GEOMETRY_TEST_PROGRAMME.md`; inherits its
gate verbatim — **comparison axis, never a promotion**.

---

## 1. What this test decides

Whether the capture apparatus enters the embedding as one fixed vector per camera that can be
subtracted once, or as a shift whose size and direction depend on the place being photographed.
If it is one fixed vector, it cancels in place-to-place differences, a small linear operator removes
it, and concepts can be defined against the raw embedding space with that operator applied.
If it depends on place, no projection rescues it, and every downstream concept — axes, archetypes,
patch-level concepts in Leg C — inherits the contamination and must be defined against something
else (paired within-place contrasts, or a representation built to be apparatus-invariant).

---

## 2. The estimand

For two captures of the **same place** — two positions ≤ 25 m apart, matched on month-of-year,
matched on solar geometry, matched on viewing bearing — with apparatus A and B:

```
d = e_B − e_A = [ g_B − g_A ]  +  [ I_B(x) − I_A(x) ]  +  [ f(x_B) − f(x_A) ]  +  ε
                  offset            place-dependent          residual place        capture
                  (additive)        apparatus term           mismatch              noise
                                    (interaction)
```

Three reported quantities, none of them a single ratio (ratios of these terms were rejected: their
value is set by the choice of noise floor, not by the data):

- **Offset energy** `‖ĝ_AB‖²`, estimated as a cross-half inner product `⟨d̄⁽¹⁾, d̄⁽²⁾⟩` over
  geographically disjoint halves (unbiased; the naive `‖d̄‖²` carries a `tr Σ / P` inflation).
- **Removal ratio** `R_r` — the share of cross-apparatus displacement energy that a rank-r operator
  fitted out-of-fold removes, **divided by** the share of same-apparatus displacement energy the
  same operator removes. Common place-mismatch cancels in the ratio, so this needs no noise floor.
- **Place-dependence of the residual** `S` — out-of-fold R² of `(d − ĝ)` on place attributes,
  incremental over the measured capture deltas, reported as the excess over (a) a location-only
  placebo outcome and (b) the same regression on a second contrast at the same places.

**Plain sentence.** How big is the average shift caused by swapping the camera while standing in the
same place at the same time of year looking the same way, how much of it does one small linear
operator remove, and how much of what is left is predictable from the place itself.

**Definitional choice (judgment, not measurement).** *Apparatus* = everything that differs between
two captures once distance, month, solar elevation/azimuth, bearing and field of view are matched.
*Landscape* = everything a location determines. This is a choice, and it costs three things.
(i) Where a camera goes is landscape by this definition, so systematic micro-siting differences
between two lanes (carriageway vs cycle path) land inside `ĝ` — measured, small but non-zero:
google→pano_ch paired slope difference +1.53° (0.194 σ), nearest-road-class agreement 86.2%.
(ii) Anything the manifest cannot see — vehicle, windscreen, JPEG/ISP chain, upload resampling —
is inside apparatus and cannot be attributed further.
(iii) For the provider contrasts, provider / licence / UGC status / camera-type annotation / FOV /
crop geometry move together (verified: `license`, `is_ugc`, `camera_type` presence, `suffix` and
`fov` are all functions of `source` for the four full-angle sources), so what is estimable there is a
**lane offset**, not a camera offset. The outputs must say so.

---

## 3. What is actually identifiable

| Entangled effect | Measured magnitude / exposure | Treatment |
|---|---|---|
| **Season (month-of-year)** | Within-google, apparatus held constant, co-located, summer vs Mar/Apr/Oct/Nov: ‖d‖ = 0.1275 — 63% of the apple→google lane offset (0.2038) | **Matched** (same month-of-year required in every contrast), then reported per month |
| **Time of day / solar geometry** | Within pano_ch, same apparatus, same month AND same year: \|Δh\| 1.5–3 h → ‖d‖ = 0.1072. Hour recoverable on 0 of 770,262 google positions (`capture_date` = `YYYY-MM`) | **Matched** on solar elevation ≤5° / azimuth ≤20° wherever both sides carry an hour. **NOT SEPARABLE on any google contrast** — google contrasts are labelled time-of-day-unidentified |
| **Year / landscape change** | Median cross-source capture gap 2.0–4.2 y; 90.5% of google×pano_ch pairs ≥1 y apart, 50.8% ≥3 y. Same-apparatus year placebo **does not exist**: within-google and within-pano_ch co-located same-month pairs at every year gap 1–9 y returned n = 0 | **NOT SEPARABLE.** Bounded only by the primary lane (same-provider, same-day-capable pairs). Provider contrasts report offset = apparatus + epoch, explicitly |
| **Viewing bearing** | No heading column in the 35-column manifest. Crops cut at fixed yaw in the vehicle frame (`reproject_fix.py` YAWS 0/π and π/2/3π/2; apple faces 0=BACK,1=LEFT,2=FRONT,3=RIGHT) — google img1 is pano-forward, apple img1 is pano-backward. Track-axis mismatch google×pano_ch: 39.2% >15°, 25.8% >30° | **Controlled** in the primary lane (Mapillary `compass_angle`, on disk for 100% of expansion frames). **Marginalized** in the panorama lane by the 4-crop mean (exact to the 4th circular harmonic). Never paired by `suffix` |
| **Field of view** | google / mapillary_pano / mapillary_pano_ch exactly 90.0°; apple per-image 38.95–66.50 (mean 58.42) varying **within** 63.7% of apple positions; expansion centre-square median 54.56° (p05 35.37, p95 78.58), reconstructible from focal on 94.5% of frames | **Held constant** in the panorama triangle; **covariate** in the primary lane; **confounded with provider** in every apple contrast — apple arm labelled provider+FOV+angular-coverage |
| **Angular support** | apple's 4 cube faces cover ~232° with gaps vs a full 360° for the three fov90 lanes; expansion 1 crop, sequence 2 crops | Only same-support contrasts enter a given estimate. Cross-support transfer is a separate reported arm |
| **Micro-siting / route position** | apple×google balanced (95.1% same road class, all paired geodata effects ≤0.007 σ); google→pano_ch slope +1.53° (0.194 σ), road class 86.2%; apple→pano_ch +1.30° (0.200 σ) | **Absorbed into `ĝ`** by definition; residualized on the observed geodata delta and reported both ways; measured by a location-only placebo |
| **Camera generation within a lane** | google 34.1% ≤2016 vs 61.2% ≥2022; pano_ch `camera_type` is a metadata vintage (equirectangular 99.4% of 2017 → 0.0% of 2022+) | **Split before fitting**: google estimated per epoch block, pano_ch per `camera_type`; disagreement between blocks means the lane label is not an apparatus and is reported as such |
| **Provider bundle collinearity** | 4 full-angle sources ⇒ at most 3 independent between-source directions, each changing provider+licence+UGC+FOV+suffix at once | **Not separable.** Named as a lane offset in every output |
| **Photographer-framed strata** | flickr + commons = 299,929 frames (1.81%): no FOV, no pose, no camera metadata | **Excluded** from estimation |

---

## 4. Subset

Two lanes. The primary lane is inside one provider, where bearing, time and pipeline are all
matchable. The panorama lane tests whether the primary result transfers to cross-provider contrasts.

**Filtering ladder (all measured unless marked estimate).**

| Step | n |
|---|---|
| Frozen v2 corpus | 16,576,564 frames / 9,583,904 positions |
| Full-angle positions (4 frames = 2 suffixes × 2 image types) | 2,177,676 positions / 8,710,704 frames |
| — of which fov90 + crop_version 2 (google 770,262 · mapillary_pano_ch 885,166 · mapillary_pano 37,658) | 1,693,086 positions / 6,774,402 frames |
| — apple (fov_capped, 4 faces) | 484,590 positions |
| mapillary_expansion, single view, real `camera_make` (not the literal placeholder `none`) | 3,463,643 positions, 86 makes |
| Restrict everything to `spatial_split == 'dev'` (dev fraction 0.72215) | ×0.72 on every count below *(estimate)* |

**Primary lane — inside mapillary_expansion** (one provider, one licence, one UGC population,
per-frame bearing and per-frame FOV available):

| Contrast | pairs ≤25 m | + same month | + time/bearing matched | frames |
|---|---|---|---|---|
| Lens-corrected vs uncorrected pipeline (`crop_version` 3 vs 0; 5,796,494 vs 850,173 frames) | — | — | **145,516** (same month, \|Δh\| ≤ 0.5 h) | 291,032 |
| Differing `camera_make` | 143,700 from a 5.8% query sample ⇒ ≈2.5M available | 15,611 in-sample | ≈22,000 after \|Δbearing\| ≤ 15° *(estimate)* | ≈44,000 |
| Three-camera closed triangle (Apple 992,611 · samsung 879,225 · GoPro 397,987 frames) | subset of the above | — | three legs, each ≥ 2,000 *(estimate)* | — |

**Panorama lane — transfer arm** (mutual-nearest-neighbour pairs at ≤25 m, one pair per position):

| Contrast | mutual pairs | same month | frames | confound label |
|---|---|---|---|---|
| apple × google | 292,974 | 47,062 | 376,496 | provider + FOV + coverage; **summer only** (apple 99.08% Jul–Sep, 0.00% Dec–Feb) |
| google × mapillary_pano_ch | 27,758 | 2,072 | 16,576 | FOV- and pipeline-matched; **time-of-day unidentified** |
| apple × mapillary_pano_ch | 23,672 | 1,345 | 10,760 | provider + FOV; both sides timestamped |
| mapillary_pano × mapillary_pano_ch | 19,744 | ≈19,073 | — | **declared null contrast** (see §6) |
| google × mapillary_pano | 4,310 | — | — | underpowered leg |
| apple × mapillary_pano | 3,379 | — | — | underpowered leg |

**Usable headline sample** (after the dev-only restriction, estimate ×0.72): ≈105,000 solar-matched
pipeline pairs plus ≈16,000 bearing- and season-matched camera-make pairs inside mapillary_expansion
(primary), plus ≈34,000 season-matched apple×google, ≈1,500 google×pano_ch and ≈970 apple×pano_ch
panorama pairs (transfer).

---

## 5. Procedure

Files: `graph_pipeline/outputs_v2_7b/manifest.parquet` (16,576,564 rows, 16 row groups);
`.../embeddings_normed.mmap` (float16, 16,576,564 × 4096, 135,795,212,288 B);
`outputs_v2_aim/embeddings_normed.mmap` (same shape); `outputs_v2_vjepa2/embeddings_normed.mmap`
(float16, 16,576,564 × 1664, 55,166,804,992 B);
`.../cross_variant_alignment.parquet`; `.../geodata_enriched.parquet` (32 cols, `global_index ==
arange`); `.../ws1_units.parquet` (`h3_r4..r7`, `canton`; **no** h3 column exists in
`geodata_enriched.parquet`); `v2_data/expansion_crops/mapillary_expansion/status/status-*.parquet`
(1,336 files; `image_id`, `compass_angle`, `make`, `model`, `width`, `height`);
`exp_lens_params.parquet` + `exp_lens_refetch.parquet` (focal). New code:
`graph_pipeline/capture_time.py`, `graph_pipeline/apparatus_displacement.py`. Outputs to a new
directory `outputs_v2_{7b,aim,vjepa2}/apparatus_displacement/`. Everything else is opened read-only.
Do **not** use step numbers 27 or 28 — both are registered to other lanes.

1. **Normalize capture time.** Build `capture_time.py`: `capture_date` carries four incompatible
   encodings (google `YYYY-MM`; apple/flickr/expansion ISO8601; mapillary_pano / pano_ch / sequence
   13-digit epoch milliseconds; commons free text). 99.85% of positions parse into 1990–2026.
   Emit `year`, `month`, `epoch_day`, `hour`, `precision_flag`. Unit-tested; committed to the repo.
2. **Solar geometry.** From `lat`, `lon` and the timestamp compute solar elevation and azimuth
   (NOAA closed form, no new dependency). Mark google rows `hour_missing` — no google contrast may
   claim solar matching.
3. **Heading.** Join `compass_angle` from the status parquets on `mapillary_image_id` (populated for
   100% of expansion frames). Filter by **range** `[0,360)`, not by non-null: 0.180% are the `−1`
   sentinel and 0.105% are ≥360. This gives a true per-frame bearing for the primary lane.
4. **Per-frame FOV for the primary lane.** Reconstruct from the OpenSfM focal and `(width, height)`
   as the extractor's centre-square field (94.5% coverage); carry it as a continuous covariate and
   carry `crop_version` (0 vs 3) as a separate factor.
5. **Position table.** Group the manifest by `pano_id` (within-position LV95 spread is exactly
   0.000 m, so a position is a point). Keep the fixed `(suffix, image_type)` order. Attach `h3_r6`
   and `canton` from `ws1_units.parquet` positionally — that file carries no index column, so first
   verify by recomputing h3 from `lat`/`lon` on ≥10,000 random rows and requiring exact agreement.
   Attach place attributes from `geodata_enriched.parquet` (`road_density_250m`,
   `building_density_250m`, `landcover_class`, `in_forest`, nearest water/forest/building distance,
   `elevation_m`, `slope_deg`, each with a missingness indicator — elevation and slope are ~25% null
   in the pano lanes). Note the M4 convention explicitly: a position is **not** a scene — 14.7% of
   positions share an exact LV95 coordinate with another position — so report position-pair as the
   primary unit and the exact-coordinate scene collapse beside it, using
   `s16_gradient_field.scene_ids()`.
6. **Restrict to `spatial_split == 'dev'`** before any pair is enumerated.
7. **Enumerate pairs.** `scipy.spatial.cKDTree`, mutual-nearest-neighbour at ≤25 m so each position
   is used at most once per contrast. Record distance, Δmonth, Δyear, Δepoch_day, Δsolar elevation
   and azimuth, Δbearing, Δfov, Δcrop_version, `h3_r6`, and a **25 km** block id (the difference
   field's spatial correlation is still 0.13 at 5 km, 0.092 at 10 km, 0.064 at 20 km — 10 km blocks
   would be inside the dependence range). Apply matching: same month-of-year always; |Δsolar
   elevation| ≤ 5° and |Δazimuth| ≤ 20° wherever both sides have an hour; |Δbearing| ≤ 15° in the
   primary lane. Sensitivity rungs r ∈ {5, 10, 25} m, bearing ∈ {5, 15, 30}°.
8. **Heading correspondence — explicit.** Primary lane: bearings are matched directly, never
   assumed. Panorama lane: form the place vector as the unnormalized mean of the four crops, which
   is invariant to bearing rotations that are multiples of 90°; keep the antipodal half-means
   (`0_180` / `90_270`, `face0_face2` / `face1_face3`) and the within-position anisotropy as
   diagnostics, and stratify every panorama result by the measured track-axis mismatch. Never pair by
   `suffix` or `image_type`: google img1 is pano-forward, apple img1 is the BACK cube face.
9. **Read embeddings.** Sort the required `global_index` ascending, read in one forward chunked pass
   (8 reader threads), cast float16→float32, reduce immediately to per-position vectors. Never
   materialize the full pair matrix.
10. **Split apparatus labels before fitting.** google → pre-2016 / 2016–2020 / 2021+; pano_ch →
    spherical / equirectangular; expansion → `camera_make` × `crop_version`. Require the offsets
    estimated per block to agree within CI. Disagreement means the label is a mixture, not an
    apparatus, and the contrast is reported as mis-specified rather than estimated.
11. **Offset.** `ĝ_AB` = mean pair difference; its energy by the cross-half inner product over
    disjoint 25 km halves. Report also the version residualized on the observed geodata delta.
12. **Rank and removal ratio.** Randomized SVD (q=64) of the centered differences on half the
    blocks; build `B̂` from the contrast means plus the retained components; evaluate on held-out
    blocks. Report `R_r` for r ∈ {1, 2, 5, 8, 16, 32} as a curve, plus the raw removal fractions for
    the cross and same-apparatus lanes separately.
13. **Place-dependence `S`.** Reduce `(d − ĝ)` to 64 PCs (fit on half the blocks), ridge-regress on
    place attributes under 5-fold 25 km spatial-block CV, reporting the **increment** over the
    capture-delta covariates. Run the identical regression on (a) a location-only placebo outcome
    built from geodata features alone and (b) a second contrast at the same places. Report
    `S − S_placebo` and the contrast-specific part.
14. **Cycle closure inside the primary lane.** Three camera makes (Apple, samsung, GoPro), three
    legs on disjoint block sets, all same-provider, same-pipeline, bearing- and time-matched.
    Report `κ / κ_noise`, where `κ_noise` comes from building the cycle out of independent half-leg
    estimates. Do **not** use the google/mapillary_pano/mapillary_pano_ch triangle for this: the
    mapillary_pano leg is measurably not a distinct apparatus (its offset energy is 0.10% of the
    google leg and cosine 0.943 with it).
15. **Materiality.** Report `‖ĝ‖²` against the kNN scale the graph pipeline actually consumes
    (`distances_k50_native4096.npy` stores descending cosine similarity: median 0.9394 to the 1st
    neighbour, 0.7632 to the 50th ⇒ squared-L2 radii 0.121 and 0.474), and report the fraction of
    frames whose k=50 neighbour list changes under the projection.
16. **Nonlinear companion.** Linear and MLP-64 apparatus probes before and after applying `B̂`,
    reported as a gap. The v1 precedent (linear source balanced accuracy 0.821 → 0.171 at chance
    0.167, nonlinear 0.827 → 0.815) is the reason a good `R_r` must never be read as "apparatus
    removed".
17. **Emit** `apparatus_basis.npy` (D × r, ≈160 KB), the decomposition table, the pair tables, and
    the per-contrast confound ledger. No residualized memmap is written — the registered lane forbids
    it and `/` has only ~200 GB free.

---

## 6. Null and ceiling

**Null (primary).** Spatial-block sign flip: one Rademacher draw per 25 km block, applied to the
pair differences, **shared across backbones** (the correct question is "is the apparatus contrast
more concordant than an arbitrary random contrast of the same images?"; independent draws move the
floor by 0.11–0.15 and manufacture significance). ≥ 9,999 draws, computed in the 64-PC space;
p = (#extreme + 1) / (N + 1), so the floor is 1e-4.

**Additional nulls, all mandatory.**
- *Same-apparatus directional placebo.* One lane split against itself, co-located, season-matched:
  measured ‖d‖ = 0.0064 (google) against lane offsets of 0.0799–0.2763.
- *Declared null contrast.* mapillary_pano × mapillary_pano_ch — measured ‖d‖ = 0.0051, **below** the
  google placebo. Both lanes run through the identical crop code at fov90, crop_version 2, the same
  licence and the same suffix scheme. It is the zero-point ruler; it is **not** a positive control
  and must not enter any basis.
- *Location-only placebo.* Directions fitted from geodata features inside a single source, pushed
  through the identical estimator. Necessary because such a subspace already scores 0.665 mean
  canonical correlation across backbones — an uncalibrated cross-backbone statistic cannot tell it
  from apparatus.
- *Spatially segregated pseudo-apparatus.* One lane split by trajectory or by alternating 25 km
  tiles, so the two labels have different coverage but identical optics. This is the only null that
  measures the micro-siting bias.

**Positive control.** `crop_version` 3 vs 0 inside mapillary_expansion — a documented pixel-level
pipeline difference: measured ‖d‖ = 0.1192 against a matched within-lane placebo of 0.0061
(signal-to-noise 19.5). Any run in which this fails to register is void. A synthetic control
(re-render known frames at a second FOV or JPEG quality, re-embed, recover the injected direction)
is required before the thresholds in §7 are frozen.

**Ceiling.** The same-apparatus displacement floor, measured on same-lane pairs reweighted to the
cross-pair joint distribution of (distance, |Δdays|, Δmonth, solar Δ, |Δbearing|). Publish the
overlap diagnostic with every floor: measured, 38.3% (google) and 24.9% (pano_ch) of cross-pair mass
sits in cells with **zero** within-source support and the maximum uncapped weight is 755. Where
overlap fails the contrast is declared **floor-unidentified** and its `R_r` is reported without any
floor-dependent quantity. This is why the primary lane is inside one provider: there, same-day
same-camera controls exist at the same distances.

---

## 7. Falsifier

Pre-stated. Primary cell: backbone `7b_v2`, primary lane (mapillary_expansion, bearing- and
solar-matched), r = 25 m, `dev` partition only, blocks = 25 km, CIs = 2,000-resample block bootstrap.

**Preconditions (failing any one voids the run; no verdict in either direction).**
- Positive control registers: pipeline-contrast offset energy ≥ 10× the same-apparatus placebo.
- Declared null contrast does not register: its offset energy ≤ 2× the placebo.
- Location-only placebo's `S` is reported and the observed `S` exceeds it.
- Primary offset clears the sign-flip null at p ≤ 1e-3.

**APPARATUS IS AN ADDITIVE SEPARABLE COMPONENT** if all three hold:
`R_r ≥ 5` at some r ≤ 8, with lower 95% bound ≥ 5; the operator removes ≥ 70% of cross-apparatus
displacement energy out-of-fold; and contrast-specific `S ≤ 0.05` with upper 95% bound ≤ 0.05.

**APPARATUS IS NOT ADDITIVELY SEPARABLE** if any one holds:
contrast-specific `S ≥ 0.20` with lower 95% bound ≥ 0.20; **or** no r ≤ 32 removes ≥ 40% of
cross-apparatus displacement energy out-of-fold; **or** `κ / κ_noise ≥ 3` with lower 95% bound ≥ 3
on the three-camera triangle.

**PARTIALLY SEPARABLE** otherwise — the expected outcome given the v1 precedent. Deliverable is the
`R_r` curve, `S`, `κ/κ_noise`, the rank at which removal saturates, and the fraction of frames whose
k=50 neighbour list changes. No verdict badge.

The 5 / 70% / 0.05 / 0.20 / 40% / 3 numbers are pre-registered judgments, not measurements; they are
to be re-derived from the synthetic certification battery (§9) **before** the real run, and frozen in
`v2/PREREG_AMENDMENTS.md` with the v2 outcomes already seen enumerated, as that log requires.
One Benjamini–Hochberg family covers every reported test outside the single primary cell.

---

## 8. Cross-backbone extension

The identical pair sets, translated through `graph_pipeline/outputs_v2_7b/cross_variant_alignment.parquet`
(16,576,564 rows, `confident` True on all; index identity between `7b_v2` and each peer is 43.12%, so
translation is mandatory — reading row *i* from two memmaps returns different images more than half
the time). Use the int64 `global_index_{aim_v2,vjepa2_v2}` columns as lookup arrays; disambiguate
`7b_v2` from `aim_v2` by **variant**, never by the shared tag string `native4096`; never apply the v1
map to v2 rows. `global_index` is source-ordered, so every split (block halves, CV folds, placebo
draws) must be randomized or spatially defined — a contiguous index slice yields source-empty halves.

Compared on the **pair-difference field**, never on the raw score field (a score field is dominated
by place content and a purely landscape-derived subspace already reaches 0.665 mean canonical
correlation across 7b_v2 and vjepa2_v2 — indistinguishable from an apparatus result).

Reported per backbone: `‖ĝ‖²` as a share of that backbone's own displacement energy, `R_r`, `S`,
`κ/κ_noise`, and the participation ratio of the centered displacement (measured 114.7 for `7b_v2`,
15.5 for `vjepa2_v2` — any statistic that scales with effective dimension is not comparable across
them and must be reported beside it).

Compared across backbones: per-pair scalar `⟨d, ĝ⟩ / ‖ĝ‖` Spearman; top-32 canonical correlation
between the centered difference coordinates on the shared pairs; correlation of the between-contrast
cosine Gram. **Null** = the same shared-draw sign flip plus the location-only placebo directions
(the content floor: measured 0.665 mean canonical correlation, reliability ceilings 0.994 / 0.944;
random floors measured at 0.159 Haar and 0.347 spectrum-matched, both far below the content floor
and therefore not the operative reference). **Ceiling** = split-half reliability estimated on
geographically disjoint halves at the *same* n as the numerator, reported before any attenuation
correction. Concordance is concluded only when the observed statistic exceeds the location-only
placebo's 95th percentile by a margin fixed in the certification battery. Primary cross-family
comparison is `7b_v2` ↔ `vjepa2_v2`; `aim_v2` is falsifier-only and cannot supply positive evidence.

---

## 9. Cost and sequencing

**Must exist before anything runs** (none of it does today):
`graph_pipeline/capture_time.py`; the expansion bearing + focal join over 1,336 status parquets and
two lens parquets; the solar-geometry helper; the `ws1_units.parquet` positional-alignment
verification; the mutual-nearest-neighbour pair enumerator; the synthetic certification battery that
fixes the §7 thresholds; the pre-registration amendment entry. Engineering estimate: 2–3 days.

**Compute.** CPU only; the optional nonlinear probe runs on the 4090 (GPU 0 is the display GPU and
long kernels there get watchdog-killed). Measured scattered-gather throughput: 13,332–13,906 rows/s
(`7b_v2`), 5,949–6,316 (`aim_v2`), 6,610–6,925 (`vjepa2_v2`) single-threaded; 79,985 rows/s sorted
and warm on `7b_v2`. Rows read ≈ 1.5M frames per backbone *(estimate)*. Honest I/O caveat: at ~10%
row density the kernel readahead pulls most of each file, so budget a near-full-file scan —
135.8 GB + 135.8 GB + 55.2 GB — not the nominal gathered bytes.

| Stage | Wall clock *(estimate)* |
|---|---|
| Position table + time/bearing/FOV joins | 15 min |
| Pair enumeration, all contrasts, all rungs | 10 min |
| Embedding reads + place vectors, three backbones | 45–90 min |
| Offsets, rank curve, removal ratio, place regression | 20 min per backbone |
| Nulls (9,999 draws) + bootstraps in 64-PC space | 10 min per backbone |
| Probes + cross-backbone comparison | 30 min |
| **Total** | **3–4 h**, one sequential job |

Launch through the single memory-gated queue (`scripts/archive_ingestion/_serial_queue.sh`) with
`systemd-run --user -p ManagedOOMPreference=avoid` and an absolute conda path. `/` is at 95% with
~200 GB free, so no memmap may be materialized under any circumstance.

**Also unbuilt and out of scope, but blocking downstream use:** `config.load_reduced()` returns a
plain `np.memmap` and ~18 modules index it directly, so a fitted basis cannot be consumed by
`s07g` / `s07i` / `s07j` / the axis fit without a lazy-tag dispatch. This spec delivers the operator
and the decomposition; the plumbing is a separate piece of work and nothing here promotes anything.

---

## 10. Open decisions for the user

1. **Does "apparatus" include season and time of day?** Options: absorb them into apparatus
   (simpler, larger measured effect, but a projection would then delete the phenological axis —
   season alone measures 0.1275 against lane offsets of 0.08–0.28), or treat them as separate
   nuisances to be matched. **Recommend: separate and match.**
2. **Which contrast carries the verdict?** Within-provider camera and pipeline contrasts inside
   mapillary_expansion (well powered, bearing- and time-controlled, but only UGC hardware) versus
   cross-provider lane contrasts (what the concept programme actually worries about, but
   time-of-day-unidentified for google and confounded with FOV for apple). **Recommend: primary =
   within-provider; provider contrasts reported as a transfer arm with their confound ledger.**
3. **Spend the registered confirmatory holdout, or not?** **Recommend: dev partition only
   (11,970,834 rows), holdout and buffer untouched.**
4. **Pay for ~1.69M panorama-level heading refetches** (google, pano_ch, mapillary_pano) so the
   provider contrasts become bearing-controlled rather than bearing-marginalized? **Recommend: no
   now; revisit only if the transfer arm turns out to be the deciding evidence.**
5. **What counts as "removed enough"?** Fraction of displacement energy removed, or fraction of
   frames whose k=50 neighbour list changes. **Recommend: the neighbour-list unit, because the kNN
   graph is what the pipeline consumes; report the energy share beside it.**
6. **Does a "partially separable" outcome license anything downstream?** **Recommend: no promotion
   under any outcome — the deliverable stays a comparison operator plus a decomposition, per the
   registered gate.**

---

## 11. Known limits

This measures the **linear, mean-shift** part of the apparatus effect only. The v1 precedent is
explicit about the cost: a rank-5 source subspace drove linear provider predictability from 0.821 to
0.171 (chance 0.167) while a nonlinear probe barely moved, 0.827 to 0.815. A clean removal result
therefore means "the additive part is removable", never "apparatus is gone".

It puts **no bound on landscape change**. No same-apparatus year placebo exists in this corpus —
co-located same-month within-lane pairs at year gaps of 1 to 9 years returned zero pairs at every
threshold — so for the panorama lane the offset is apparatus plus epoch, permanently.

**Google contrasts are unidentified on time of day** (hour recoverable on 0 of 770,262 positions).
**Apple offsets are summer-only** (99.08% Jul–Sep, 0.00% Dec–Feb) and cannot be extrapolated.
**Provider contrasts estimate a lane offset, not a camera offset** — provider, licence, UGC status,
FOV and crop geometry are collinear with only three independent between-source directions available.

It says nothing about **flickr and commons** (299,929 frames, 1.81%), which have no pose and no FOV,
and nothing about whether an offset fitted on four-crop panoramas transfers to the single-view lanes
that make up the corpus majority — that transfer is a reported arm, not a settled property.

Every number is a property of the **co-located, time-matched subset**, not of the corpus. And it does
not deliver the downstream half: re-running the geometry instruments on a corrected comparison tag,
and reporting the change per instrument, remains open.
