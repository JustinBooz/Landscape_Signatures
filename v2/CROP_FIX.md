# v2 crop fix — diagnosis + validated recipes

_Consolidated from the crop-distortion audit. Validation artifacts (montages, QC calibration) are in `graph_pipeline/outputs/crop_audit/`._

# Panorama crop-distortion diagnosis

Generated 2026-07-14 from a visual audit of the local 73,854-image archetype cache
(`graph_pipeline/outputs/archetype_images/`, pulled from the WebDataset tars) +
tar-content/dimension inspection. Montages: `montage_<source>__<suffix>.jpg`.

## The problem

The corpus was built by cropping panoramic captures into **perspective image pairs**
(`img1`/`img2`, opposing yaws) at scrape time. The crop logic is **source-specific and
geometrically wrong for ~77% of the corpus**, in three distinct failure modes. The
extractor's own `Resize(518)+CenterCrop` is standard preprocessing and is *not* the cause —
the damage is baked into the stored crops.

The crop code lives in `scripts/archive_ingestion/reconstruct_missing_shards.py`
(`extract_perspective_pair` / `extract_perspective_pair_from_cube` / `fetch_apple_images`);
the original bulk-crop script predates the repo (not in git) but reconstruct reproduces its
exact stored format.

## Per-source verdict

| source | suffix | count | % | stored as | crop path | verdict |
|---|---|--:|--:|---|---|---|
| mapillary_sequence | seq | 1,531,942 | 21.2% | 1024×768 native frame | none (no crop logic ever applied) | **NOT panorama-derived — but NOT "clean": 4.99% is `camera_type=fisheye`** (measured, see below) |
| apple | face0_face2 | 978,824 | 13.6% | **5632×3840 raw face** | raw Look-Around face, no reprojection | **DISTORTED** — barrel/fisheye, curved horizon, tunnel vortex, magenta corner fringe |
| apple | face1_face3 | 976,968 | 13.5% | **3072×3840 raw face (portrait)** | raw narrow side face | **DISTORTED** — barrel + odd portrait framing |
| google | 0_180 | 1,629,848 | 22.6% | 518² | `Equi2Pers(fov_x=90)` square | **MIXED** — horizon crops OK; ground-heavy crops warp (radial swoosh + bottom bulge from the 90° square over-stretching the lower field) |
| google | 90_270 | 1,626,870 | 22.5% | 518² | same | **MIXED** (same) |
| mapillary_pano | 0_180 / 90_270 | 248,190 | 3.4% | 518² | `Equi2Pers(fov_x=90)` | **MIXED** — like Google, quality varies (UGC 360s) |
| bing | 0_180 / 90_270 | 113,538 | 1.6% | 518² | `cube2equi(cube_format='horizon')` → `Equi2Pers` | **CATASTROPHIC** — wrong cube layout ⇒ seam-split garbage, black wedges, mismatched triangular halves; ~all unusable |
| (none) | — | 108,962 | 1.5% | — | — | unknown (zero-vector/failed rows) |

The user's example — axis 1 "rural wilderness" (axis01+) — is 398/400 Google `90_270`
ground-heavy crops, i.e. exactly the warped subset; the opposite pole (axis01−) is 400/400
raw Apple faces. Both poles are crop-distortion artifacts.

## What decides the fix: what is recoverable in place

The stored resolution is the whole game:

- **Apple (1,955,792 / 27.1%) — FIXABLE IN PLACE, no re-download.** The tars hold the
  **full-resolution raw faces**. We can reproject those faces to correct rectilinear
  perspective views ourselves. Zero provider dependency, no attrition, fully reversible.
  (Design task: Apple Look-Around face → rectilinear needs Apple's face camera/lens model,
  not a plain gnomonic unwarp — `streetlevel.lookaround` carries the projection.)
- **Google + Bing + mapillary_pano (3,618,446 / 50.1%) — SOURCE LOST, must RE-DOWNLOAD.**
  Only the lossy 518² crop survives; the warp/seam is baked in and cannot be undone. Fixing
  these means re-fetching the source panorama by `pano_id` (streetview tiles / bing
  streetside / Mapillary) and re-cropping. Real cost: a ~3.6M-panorama re-scrape, provider
  rate limits/ToS, and attrition (2019-era panos may be deleted).
- **mapillary_sequence (1,531,942 / 21.2%) — NO CROP LOGIC TO UNDO, crops left as-is; but NOT
  "clean".** These are native camera frames, so none of the three panorama-crop failure modes above
  applies. That is *not* the same as clean geometry: **4.99% [4.70–5.30%] is `camera_type=fisheye`
  by the provider's own Graph-API metadata (~76,443 frames)**, plus 2.23% `null` (unverified) and 2
  `brown` — measured on 20,000 random seq rows, 100% API resolution
  (`graph_pipeline/outputs/qc/seq_and_expansion_geometry.md` §1; amendment #6). The fisheye devices
  are a small closed set (GoPro HERO7 Black, GoPro Max, BlackVue DR900S-1CH, DR900M-1CH). For scale,
  ~76k fisheye seq frames is **67% of the entire `bing` source (113,538) that v2 drops as
  geometrically unfixable**. Re-extraction proceeds (D6), but on a **stated `camera_type` gate, never
  on an "already clean" claim**: per the user decision of 2026-07-15, seq/expansion fisheye frames
  **must be corrected or filtered — never ingested silently as "clean native"** (amendment #6; gate
  contract + the Policy A/B variants and their exact counts in `WSC_SCRAPE_SPEC.md` §0–§1;
  `reshard_sequence_v2.py` defaults to `--fisheye exclude --null exclude` and pins the choice via
  `gate_policy.json`, refusing to change it mid-corpus). The gate is **metadata, not pixels** — and
  that is forced: per-image line-bow is inert on photographs (AUC 0.478, p=0.71; injected barrel
  undetected to k1=0.30), so do not build a pixel detector.

## Re-extraction footprint

The original changed-pixels count was **5,574,238 per backbone**, but it included bing (dropped) and
assumed seq reuse: post-bing-drop the corrected core is **5,460,700 pre-attrition**, and with the
seq-reuse drop (D6) v2 re-extracts **everything — ~13.8M pre-attrition** (corrected core + 1.53M
mapillary_sequence + ~6.84M expansion) across all three backbones (7B 4096-D, AIM-7B native,
V-JEPA2 1664-D) — ~17–18 GPU-days incl. the milestone ladder (D14 as measured 2026-07-15;
the third backbone is now AIM-7B @224, D17, not ViT-H/16+ — see STAGING.md's budget table).
Everything downstream (kNN → graph → Leiden → axes/clusters/communities → bidirectional
model) is computed on these embeddings, so a re-extraction re-opens the whole finding — which
is the point of fixing it.

## Recommended sequencing

1. **Apple in-place** first — biggest single bucket (27%), zero provider risk, CPU-only
   reprojection. Design + validate the correct face→rectilinear transform on samples
   (before/after) before the full 1.96M run.
2. In parallel, **prototype the re-download + correct reprojection** for Bing (most broken)
   and Google, confirm pano_id resolvability + attrition on a sample, then decide the scale.
3. **Re-extract** the fixed images (7B canonical first, then AIM-7B + vjepa2).
4. Rebuild the pipeline on corrected embeddings; treat as a new corpus revision (canonical
   7,215,142-row artifacts untouched until the revision validates).

---

# Crop fix — validation results + production plan

Follows the diagnosis above. Corrected reprojection validated on samples per source (before/after
montages in this folder). Prototypes: `scripts/archive_ingestion/_proto_*.py`.

## Validation results (all GO)

| source | share | fix | evidence | verdict |
|---|--:|---|---|---|
| **apple** | 27% | **in-place** — reproject stored full-res raw faces to rectilinear (center face in equirect patch, `Equi2Pers` head-on, FOV from below-horizon room: `fov = min(2·below·0.95, fov_s·0.95, 72°)`, `reproject_fix.py:211`). **MEASURED on live output (n=4,249): mean 45.41°, median 38.95°, range 38.95–66.50°** — see §"Apple FOV, measured". Needs only a light coverage-tile **metadata** fetch (fov/orientation), NOT image re-download. | `apple_before_after.jpg`; `qc/v2_corrected_geometry.md` §5 | **dramatic** — barrel/vortex → clean rectilinear |
| **google** | 45% | **re-download** source equirect + reproject at fov90 (was fov90 square + 2048-downscale). | `google_before_after.jpg`, `google_moneyshot.jpg` (the exact axis-1 "rural wilderness" vortex → clean forest paths) | **dramatic** |
| **bing** | 1.6% | **re-download** cube + take the two **side faces** for the suffix yaw pair, center-crop to ~72° (cube faces are already rectilinear; skips the broken `cube2equi(horizon)`). | `bing_before_after.jpg` | catastrophic stored garbage was a **download/stitch corruption** in the original ingestion — re-download alone fixes it; side-face is cleanest. **Lane validated, then DROPPED from v2 (composition decision)** |
| **mapillary_pano** | 3.4% | **re-download** equirect (Mapillary API, `thumb_original_url` when available, 2048 fallback) + reproject. | `mapillary_pano_after.jpg` | clean |
| mapillary_sequence | 21% | none — native camera frames, no panorama crop logic to undo (NOT a claim of clean geometry: **4.99% is `camera_type=fisheye`**, measured) | `qc/seq_and_expansion_geometry.md` §1 (20k rows, 100% resolved) | crops unchanged (`crop_version=0`); embeddings re-extracted with everything else (D6) under the **`camera_type` gate — fisheye must be corrected or filtered, never silently ingested (user, 2026-07-15; amendment #6; `WSC_SCRAPE_SPEC.md` §0–§1)** |

## Feasibility findings (from live sampling)

- **Google by-id is broken** in this streetlevel (returns None even for valid current ids). Resolve
  instead by **exact stored coordinates** → matched the stored `pano_id` in current+`historical`
  6/6 (low attrition). Tile fetch needs a **browser `User-Agent`+`Referer`** (default endpoint 403s;
  `streetviewpixels-pa.googleapis.com` returns 200 with UA). Full-res available (zoom 3 = 4096×2048).
- **Bing by-id works**; cube at zoom 2 = 6144×1024 (6 faces).
- **Apple** metadata resolves for stored 2019 panos (≈3/4 exact-id; need a nearest-pano fallback);
  `k2=k3=0` (faces are linear-in-angle), `fov_s/fov_h/cy` near-constant, `raw_orientation` per pano.
- **mapillary_pano** token works; ~1/6 sampled were deleted (attrition). Fetched at
  `thumb_original_url` when available (2048 fallback); 2048-only sources render below the output
  Nyquist (a ~1.26× upscale) — recorded per-image as `source_res`.
- **Attrition** (panos deleted since the ~2019–2025 scrape) is the main re-download risk. Policy
  (locked): un-resolvable images are **dropped + logged**; the attrition rate is measured by the
  stratified pre-download pilot (D13).

## Production pipeline (`reproject_fix.py` — overhauled 2026-07-15)

A checkpointed/resumable script `scripts/archive_ingestion/reproject_fix.py` (census-style stages),
canonical artifacts untouched, output as a **corpus revision**. Contract:

1. **apple** — stream stored tars, batch coverage-tile metadata by tile, reproject both faces per
   pano, write corrected 518² crops. CPU + light metadata net. In-place (no image download). Emits its
   **single achievable capped variant** (measured mean **45.41°**, median 38.95° — the pure
   distortion arm) (D8).
2. **google / mapillary_pano** — worklist by `pano_id`+coords → resolve → download source →
   reproject → write corrected 518² crops. Network-bound; a **concurrent worker pool with
   retry/requeue** — errors are retried and never marked done, so they cannot poison the worklist —
   single-instance lock, per-shard checkpoints. (Bing's code path exists but the lane is excluded
   and unmaintained.)
3. **`--fov-mode {72, original, both}`, default `both`** — dual-FOV emission for google/mapillary_pano
   (fov90 "original" + fov72 from the same equirect, isolating the FOV lever google-internally) (D8).
4. **Google resolution is strict id-match** with distinct drop reasons
   (`dropped_id_not_in_historical` / `dropped_no_pano_at_coords` / transient-retry); optional
   `--allow-coord-fallback` (≤8 m nearest) exists but is **OFF by default** (D9).
5. Preserve the `img1`/`img2` pair convention + `sample_key`; emit `crop_version=2`, per-image
   `image_uid`/provenance/license, and resolve status; **write-time QC flags** (black/near-uniform
   fraction, border bands) are badged into meta/status.
6. **Pilot mode `--pilot N --pilot-seed`** — seeded random sample of the worklist, powering the two
   launch-gate pilots (attrition + throughput) (D13).
7. **`OUT_ROOT` defaults to `/home/jubooz/landscape_signatures/v2_data/corrected_crops`** (D12).
8. **Re-extract** embeddings AFTER re-crop, on explicit go — v2 re-extracts everything (~13.8M
   pre-attrition, D6): 7B (4096-D) first, then AIM-7B + vjepa2.
9. Rebuild pipeline (kNN→graph→Leiden→axes/clusters→bidir) on corrected embeddings as revision v2.

## Costs / open decisions

- **Storage**: see `PROGRAM_SPEC.md §4` (the D14 allocation; crop root
  `/home/jubooz/landscape_signatures/v2_data/corrected_crops`, D12).
- **Time**: the re-download schedule is **to be re-baselined by the 10k-pano throughput pilot** (D13);
  the production script now runs a concurrent worker pool with retry/requeue (see the
  `reproject_fix.py` docstring). Apple reproject ~1–2 days CPU; re-extraction (3 backbones)
  ≈ ~17–18 GPU-days incl. the milestone ladder (measured; STAGING.md budget table).
- **FOV standardization**: ~72° where coverage allows, with dual-FOV emission for
  google/mapillary_pano (D8). Original was fov90 everywhere (over-wide). **Residual — LARGER THAN
  PREVIOUSLY DOCUMENTED:** apple's achieved FOV is capped by face coverage at a **measured mean
  45.41° / median 38.95°** (not the "~58–66°" this doc previously asserted; only **8.17%** of crops
  land in 58–66°, **83.67% fall below 58°**), and mapillary_sequence keeps its native framing. So
  the post-fix apple-vs-google framing gap is **≈45° vs 72° — roughly a 27° / 1.6× linear-FOV
  difference**, not the ~10° the old text implied. FOV/framing therefore remains **substantially
  source-discriminating after the fix** — a registered alternative explanation, handled in
  `PREREGISTRATION.md` (V2-11), whose weight this measurement materially increases.

### Apple FOV, measured (supersedes the "~58–66°" estimate)

Census of every crop the live apple lane had written at 2026-07-15 15:31 (**n=4,249**,
`graph_pipeline/outputs/qc/geom_check/apple_resolve_census.parquet`, achieved `fov_deg.img1` from
the emitted `meta.json`; report `qc/v2_corrected_geometry.md` §5):

| lens resolve | n | share | fov mean | fov std |
|---|---:|---:|---:|---:|
| `metadata` | 3,635 | **85.55%** | **42.71°** | 8.19 |
| `metadata_nearest` (donor pano ≤15 m) | 614 | **14.45%** | **61.39°** | 9.31 |
| `fallback_fov` (fixed constants) | **0** | **0.00%** | — | — |
| **pooled** | 4,249 | 100% | **45.41°** | 10.63 |

Pooled median **38.95°**, range 38.95–66.50°. **`fallback_fov` = 0 of 4,249** — the fixed-constant
tier (`fov_h=1.70, cy=0.28`, which would pin `fov_deg` to a constant 62.05°) that O13/RESEARCH_BRIEF
predicted at **~25% of apple has not been produced at all** in the region processed so far. That
subset remains **untested (n=0)** — not passed, not failed — and **must be re-audited the moment it
appears**, since it is the one with a coherent-artifact mechanism.
