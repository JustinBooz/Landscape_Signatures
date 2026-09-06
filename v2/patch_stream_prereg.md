# v2 patch-level stream — pre-registration (v0.1, 2026-09-02)

**Status: REGISTERED 2026-09-02 14:30 — both §9 items answered by the user ("we will go with
int8 then"; "the fit sample rule is fine"). Nothing ran before this line.** Written after the
user's rulings of 2026-09-02:
- patch-level work is at least as important as the CLS work for the Element Atlas — patches
  are what identify specific objects and elements;
- the patch-level data must be as complete as the frame-level data (16,576,564 frames), not a
  limited subsample, and the patches must align across every model used — "full stop";
- storage of ~24 TB and a two-week 7B re-pass are both excluded;
- **decision: the patch-level PRIMARY is the dino.txt-aligned DINOv3 ViT-L/16, corpus-wide,
  so that regions are directly comparable with the dino.txt language channel** ("yes, we will
  do it this way"). The three-backbone programme is retained at 4×4 (existing Layer A) as the
  representation-generality check, and 7B at 8×8 on the matched-block fit sample only.

Amendments land as dated edits BEFORE first real-data use, never after.

## 1. Object
A corpus-wide, geometrically aligned, native-dimension **region-token stream** for every frame
of the v2 corpus, on one shared **8×8 lattice** over the common 518-px center square, from
which the downstream patch chain (region axes, region SAEs, region↔term scoring, the Element
Atlas) is computed with **no subsample anywhere except dictionary/axis fitting**, which uses
a registered matched-block sample exactly as the global axes did.

## 2. Why alignment is exact (verified in the extractors, 2026-09-02)
Every backbone sees the same center square of the same corrected v2 crop; only the input
resize differs (`extract_aim_embeddings.py` header: "FRAMING IS IDENTICAL ACROSS BACKBONES"):
7B short-side 518 → 32×32 · AIM 224 → 16×16 · V-JEPA2 438→384 → 24×24 · ViT-L 518→528
(bicubic stretch, Meta geometry) → 33×33. All grids are regular lattices over one square, so
a region lattice is a **fixed linear pooling operator per model** in normalized image
coordinates — a geometric fact, not an estimate. Receptive fields still differ by model;
that residual is MEASURED (§6 arm C), never assumed away.

**Lattice operator (registered):** fractional-area pooling. For a model grid of G×G patches
and the L×L lattice (L = 8), region (i, j) = area-weighted mean of every patch whose cell
overlaps [i/L, (i+1)/L) × [j/L, (j+1)/L), weights = overlap area. Exact for G ∈ {32, 16, 24}
(integer ratios); fractional for G = 33 (4.125 patches per region edge). Computed in f32 on
the GPU before the `.cpu()` transfer (the Layer-A idiom). The 4×4 Layer-A lattice is the same
operator with L = 4; pooling 8×8 → 4×4 by equal 2×2 means is exact.

## 3. Instrument
- Model: `dinov3_vitl16_dinotxt_tet1280d20h24l` — the certified bridge's model, same backbone
  (`*pretrain_lvd1689m*.pth`) and head (`*dinotxt_vision_head_and_text_encoder*.pth`) files
  from the pinned HF snapshot on DISK_2; file sha1s recorded in the run manifest. Frozen, as
  released. The bridge module sha (`5d6f068d…`) and its `DINOTXT_BRIDGE_CERTIFIED.marker` are
  the provenance anchor; the new extractor imports the bridge's loader, never re-implements it.
- Forward: `encode_image_with_patch_tokens(x)` → (global 2048-d, **text-aligned patch tokens
  N×1024**, raw backbone patch tokens N×1024) — implemented as the vision tower's own
  `get_backbone_features` → `head` composition (the exact code of
  `get_class_and_patch_tokens`) so the raw backbone CLS (last layer, pre-head) is available
  from the same forward; equality with `encode_image_with_patch_tokens` is asserted on the
  first batch of every run. ImageNet mean/std; 518 crop → 528 bicubic
  (`align_corners=False`), 33×33 = 1,089 patches. **Precision (amendment 2026-09-02 14:30,
  before first real use):** the certified bridge runs fp32 (no autocast). The corpus pass may
  use bf16 autocast ONLY under a pre-stated measured rule on the first shard: bf16 kept iff
  per-region cosine vs fp32 ≥ 0.999 (median) AND ≥ 0.995 (min over ≥ 2,000 frames) AND the
  speed-up is ≥ 1.5×; otherwise fp32. The measurement and the choice are written to the run
  manifest before shard 2 starts.
- Decode/crop path: the 7B extractor's tar reader + 518 center square (byte-identical framing
  to the CLS streams; canonical expansion root `/media/jubooz/Data_1/v2_expansion_corrected/
  native_corrected`; joins by `image_uid` = `sample_key::image_type`, never by row).

## 4. What is persisted (per frame, all 16,576,564 rows)
| product | dim | dtype | per frame | corpus |
|---|---|---|---|---|
| **region tokens, text-aligned, 8×8** (primary) | 64 × 1024 | **int8, per-token max-abs scale** (user decision 2026-09-02: int8): q = round(x / s), s = max|x| / 127 per region token, stored as fp16 alongside (64 × 2 B / frame). Region tokens are pooled UN-normalized (linear operator on the model output); consumers dequantize x̂ = q · s and normalize as they need. Measured on the bridge's tokens: cos(x̂, x) ≈ 0.9999, term-score Spearman ≈ 1; the earlier draft's "unit-norm ×127" recipe (cos ≈ 0.997) is withdrawn. Fallback if any shard's median cos < 0.999: per-dimension scale for that shard (recorded in its rows.json). | 64 KB + 128 B | **1.06 TB** |
| global (dino.txt) embedding | 2048 | fp16 | 4 KB | 68 GB |
| raw backbone CLS | 1024 | fp16 | 2 KB | 34 GB |
| 4×4 pooled text-aligned regions (derived, for the Layer-A comparison) | 16 × 1024 | fp16 | 32 KB | 540 GB — **NOT persisted**; computed on the fly from 8×8 by exact 2×2 means |

Raw backbone patch tokens (3rd return) are NOT persisted corpus-wide (recomputable; the head
is frozen and deterministic); their effect on region geometry is measured on the fit sample
(arm E). Layout: per-shard sidecars next to the CLS shards, `<stem>.vitl.patch8x8_1024.pt`
(+ `.rows.json`: rows, dtype, lattice, model shas, code sha) and `<stem>.vitl.cls.pt`;
resume rule = the Layer-A rule (rows AND shas match ⇒ keep). Placement (amendment 2026-09-02
14:30 — measured free space: DISK_1 694 GB, EXTERNAL_4 860 GB, DISK_2 441 GB, `/` 427 GB;
the full product incl. sample references is ~1.33 TB, so DISK_1 + `/` alone do not fit):
SSD only, in order DISK_1 (ntfs3 NVMe) → EXTERNAL_4 (ext4 USB-SSD) → DISK_2 (ext4 NVMe),
each root filled to a 40 GB floor; `/` is NOT used. Shard → root is recorded in one index
file (`patch_stream_index.json`) under `graph_pipeline/outputs_v2_vitl/`; never a spinning
drive (storage policy). Frame-level ViT-L CLS then enters the existing frame-level
machinery as a **fourth backbone** (`outputs_v2_vitl/`), which is what quantifies the
ViT-L↔7B relation with instruments we already have (s07l geometry concordance, SAE atom
matching, axis containment) instead of assuming it.

## 5. Fit sample (the ONLY subsample; dictionary/axis fitting only)
- Rule = `make_patch_sample_list.py` verbatim: seeded (0), stratified jointly over
  **source × 5 km block**, proportional, min 1 per occupied stratum, n = 200,000 uids.
- **Rebuilt from the CURRENT manifest** before use: the 2026-08-02 list predates the Flickr
  and Commons lanes (0 of 300k such rows) and is void for this purpose (`VOID_` rename).
- Persisted for the sample only: **7B native 8×8** (64 × 4096 fp16 = 512 KB/frame ≈ 102 GB;
  one ~4 h pass on GPU 0 after the clustering chain drains; same tar reader, same 518 square,
  `x_norm_patchtokens` 32×32 → 8×8 exact pooling), and ViT-L **raw backbone** 8×8 fp16
  (≈ 26 GB). Every corpus-wide product is scored on ALL rows; only the bases come from here.

## 6. Certification (marker `PATCH_STREAM_CERTIFIED.marker`, code-sha-pinned; every
downstream step refuses without it; arms A, B, D, F gate — C, E characterize)
- **A. Glue identity.** (i) The new 7B 8×8 sample pass, pooled 8×8 → 4×4 → pinned sparse
  projection (`patch_projection_d4096_k256_seed0.npz`, sha-verified), reproduces the stored
  Layer-A 7B sidecars: per-region cosine ≥ 0.999 on ≥ 5,000 frames spanning every source —
  proves the new extractor's geometry IS the existing stream's. (ii) The ViT-L global
  embedding reproduces the certified bridge's embeddings on the 55,971 caption frames
  (cosine ≥ 0.999) — proves the model/preprocessing IS the certified bridge's.
- **B. Language reproduction.** The bridge's 24-term photograph-content certification
  (positives = frames where ANY caption model named the term, as the bridge does — the
  phrase "geodata-grounded" in the 14:30 text was a wording error, corrected 2026-09-02 14:58
  before first use; `certification.json`) recomputed from the PERSISTED 8×8 tokens
  (max over 64 regions instead of 1,089 patches): same gates as the bridge — median frame AUC
  ≥ 0.70, ≥ 75 % of terms > 0.55, all three bridge gates — and the per-term AUC delta
  (1,089-patch vs 64-region) reported. Text queries = the measured vocabulary embedded exactly
  as the certified bridge does (Meta's template averaging is the text-tower protocol, not an
  elicitation prompt — recorded verbatim, as before).
- **C. Cross-model region correspondence (characterize).** Fit sample, 8×8: for each frame,
  7B regions vs ViT-L regions after per-model whitening; statistic = rank of the same-region
  match among the 64 candidates (and CKA of the 64×64 within-image Gram matrices) vs a
  within-image region-shuffle null; distributions per source and per lattice position
  (center vs edge). Corpus-wide, 4×4: ViT-L pooled regions vs the 7B / AIM / V-JEPA2 Layer-A
  projected regions, same statistic, on ALL rows (streaming). Sanity floor only: the
  aggregate same-region rank must beat the shuffle null; everything else is reported.
- **D. Quantization (if int8).** Per-token cosine int8-vs-fp16 ≥ 0.999 on ≥ 100k tokens;
  term-score (max-region cosine vs the measured vocabulary) Spearman ≥ 0.99; the fp16 tokens
  of the fit sample are kept as the reference.
- **E. Head effect (characterize).** Raw-backbone vs text-aligned region geometry on the fit
  sample: kNN-overlap Jaccard@k, linear CKA, and whether within-image region ranks (arm C)
  change — reported.
- **F. Invariance + throughput.** Batch-size invariance (cosine ≥ 0.9999 across batch sizes,
  the 7B extractor idiom); the first shard's measured img/s and the projected corpus time are
  recorded in the run manifest before the run continues.

## Amendment 2026-09-04 15:05 (certification arm A2 — reference input; after the first full run)
The first full A2 run (14:56) failed at 82.6 % of caption frames ≥ 0.999 (median 1.0, p00 0.82). Diagnosis
(`scripts/one_off/_diag_a2.py`, 200 frames/source): the failures are confined to **mapillary_expansion (68 %)
and mapillary_sequence (28 %)** caption frames, whose s30 caption jpgs have the same size as the corrected
tar members but different pixels (mean |diff| 12–39/255 — different processing, not re-encoding); apple,
google, flickr, commons and both pano sources are pixel-identical. The stream is on the corpus tars by
construction; the arm's *reference* was wrong for those frames. A2 now gates on the same pixels: (i) the
s30 jpgs of the pixel-identical sources (~42k frames) + (ii) a seeded source-stratified sample of 20,000
fit-sample frames decoded from their stored TAR BYTES by the stream's own decoder (every source, incl.
mapillary). The mapillary s30 frames are measured on a 2,000-frame sample and **reported as a finding**
(captions for those frames describe a different image version than the corpus embeddings — handed to the
caption/bridge lane), never gated. Gate floors unchanged (median ≥ 0.999, ≥ 99 % ≥ 0.999).

## Amendment 2026-09-04 15:40 (certification arm B — region-level bar; after the first full run; user "yes")
First full run: frame-level bars all PASS (median AUC 0.775, 18/24 > 0.55, per-term delta vs the bridge median
−0.0004); region-max median 0.72 PASS; **the absolute bar "≥ 75 % of terms > 0.55 at region-max" FAILED at 16/24**.
The 8 misses (white, blue, asia, manicure, particular, controlled-access, travel blog, the contrast) are colour and
abstract words that do not localize — and the certified bridge itself reaches only 15/24 on the same bar at its
own 1,089-patch max. The bar exceeded the reference instrument; it is replaced by a REPRODUCTION bar for the region
level: per-term |region-max AUC − bridge patch-max AUC| median ≤ 0.02 and ≥ 75 % of terms within ±0.05 (measured
0.009 and 22/24; the two outside, "mini" +0.15 and "controlled-access" +0.07, are mapillary-heavy terms whose bridge
numbers came from the off-copy s30 pixels — F16). The old fraction is reported, not gated. No data changes.

## 7. Downstream chain (each gets its own registration; listed here for ordering only)
1. Region dimension + axis discovery (s31/s32 machinery on 8×8 ViT-L regions; exchangeability
   blocks = images within 500 m cells — regions of one image are never independent);
   containment of the global-30 CLS span in the region-axis span.
   → REGISTERED 2026-09-02 17:15 as `v2/region_axis_discovery_prereg.md`; blocks = **5 km**
   (user decision, 500 m reported as sensitivity), 4×4 four-view MCCA + 8×8 ViT-L-only
   reproducibility rule.
2. Region SAEs (TopK; the registered m/k grid; spatial-block held-out) fit on the sample,
   scored on all rows → sparse codes persisted (~270 GB); atom ↔ 7B CLS-atom linking through
   image co-firing (the existing `sae_match` machinery); Layer-A 4×4 three-backbone check.
   → REGISTERED 2026-09-02 19:20 as `v2/region_sae_prereg.md`.
3. Region ↔ term scoring from the measured vocabulary (all four caption models' terms), per
   region and per atom; caption-term localization through atom firing regions; agreement per
   element reported, disagreements as findings.
   → REGISTERED 2026-09-02 19:20 as `v2/region_term_scoring_prereg.md`.
4. Element Atlas consumes (registration rewritten then).

## 8. Cost and ordering
> **Amendment 2026-09-02 22:20 (user-directed, precision rule; BEFORE any TF32 shard was written):**
> TF32 (fp32 weights/activations/accumulation; tensor-core matmul inputs at 10-bit mantissa) added as a
> third precision candidate under the registered floors (median ≥ 0.999, min ≥ 0.995) plus the user's
> condition "≥ bf16 on every accuracy statistic". Measured on the arm-F shard (2,048 frames): region-cos
> min **0.99999**, median 0.9999998, p01 0.999999, frame-min median 0.9999995 — below the int8
> quantization noise the stream already accepts (int8-vs-fp32 min 0.9991) — at **1.37–1.40×** fp32
> throughput (34.0 vs 24.4–24.9 img/s); bf16 re-measured min 0.970 (rejected again). The **1.5× speed-up
> floor is WAIVED when a candidate is lossless relative to int8 noise** (its purpose was to justify a
> precision cost; here there is none) — decision **tf32**, `run_manifest.json::bench`. Shards 1–69 were
> written in fp32 and stay (each `rows.json` carries its `precision`; `run_manifest.precision_history`
> records every worker start); the mix is far below the int8 noise. Workers restarted 22:15 under tf32.
> **Amendment 2026-09-02 16:30 (measured, non-gating):** the registered precision rule chose **fp32** (bf16 region-cos
> min 0.970 < 0.995 on the bench shard; median 0.99995). GPU 1 is occupied by the user's spatial encoder, so the
> pass runs on **GPU 0 shared with the exp-screen screener**: 23.7–25 img/s measured ⇒ ~190 h at current
> co-tenancy (faster once the screener drains). Storage measured **71.8 KB/row ⇒ ~1.21 TB**, placed
> DISK_1 → EXTERNAL_4 → DISK_2 (1.99 TB across the three SSD roots; `/` unused). The fit-sample rows' raw JPEG
> bytes are captured in the sample sidecars during this single sweep, so the 7B fit-sample pass never
> re-scans the tars; it runs on GPU 0 after the sweep and after the peer's missing-pass second pass.
- ViT-L corpus pass: **GPU 1 (4090)**, est. 60–100 img/s ⇒ ~2–3 days; launched through the
  memory-gated queue (`_gated_run.sh`), `systemd-run --user -p ManagedOOMPreference=avoid`,
  alongside the refill chain if GPU-1 VRAM ≥ 12 GB free, else behind it. JPEG decode from
  the tars at ~100 img/s ≈ 11 MB/s — I/O is not a constraint.
- 7B fit-sample pass: GPU 0, ~4 h, after the clustering chain (s07e → s14 → aim → vjepa2)
  drains — the sample list rebuild (CPU) precedes it.
- Disk: 1.06 TB (int8) on DISK_1 + `/`; fp16 needs a new drive. The partial Layer-B stream
  (11 GB) is superseded and reclaimed after arm A; Layer A (3 × 136 GB) is NOT superseded —
  it is the three-backbone 4×4 check and stays.

## 9. Decisions (were open for the user; answered 2026-09-02)
1. int8 vs fp16 — **int8** ("we will go with int8 then"), per-token max-abs recipe of §4;
   arm D certifies. The user asked what int8 vs int16 costs: per-token max-abs int8 cos ≈
   0.9999 vs fp16 (fp16 itself ≈ 5e-4 relative; the 256-D random projection of Layer A is
   ≈ 6 % inner-product error, i.e. the quantization is ~100× below the coarsest approximation
   already in the programme).
2. Fit-sample rule (200k, source × 5 km block, seed 0, rebuilt on the current manifest) —
   **confirmed** ("the fit sample rule is fine").

## 10. Language
No prompts, no names. Regions and atoms are cited by lattice position / atom id and by
measured terms only; the dino.txt open-web vocabulary remains an annexed comparator
(bridge prereg annex (a)), never the naming source.
