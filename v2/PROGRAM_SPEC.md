# Dataset v2 — program specification

**Status:** planning complete, **EXECUTING/LIVE — v2 campaign running autonomously (2026-07-17)** (planning complete 2026-07-14); **2026-07-15 fix pass applied** per
the external audit (`AUDIT_2026-07-15.md`) and decision register (`DECISIONS_2026-07-15.md`).
Supersedes the earlier crop-only framing — the crop recipes live in `CROP_FIX.md`, the end-to-end
integrity map in `REVISION_PLAN.md`. This is the master spec.

## 1. Goal

Rebuild the Swiss Landscape Signatures corpus as **v2**: a clean, correctly-aligned, expanded,
industry-standard-managed dataset that (a) corrects the scrape-time panorama crop distortion,
(b) fixes the manifest, (c) expands with Mapillary off-road + urban density. **v2 replaces the
canonical 7,215,142-row corpus once validated; canonical stays byte-untouched until then.**

## 2. Sources (locked 2026-07-14)

| provider | keep? | license | v2 handling |
|---|---|---|---|
| Mapillary (sequence) | ✅ | **CC-BY-SA** (redistributable) | native camera frames (no panorama crop logic to undo) — **NOT "already clean": 4.99% is `camera_type=fisheye`** (~76k frames, measured, `qc/seq_and_expansion_geometry.md` §1); crops unchanged at **`crop_version=0`**, embeddings re-extracted (D6) under the **`camera_type` gate — fisheye corrected-or-filtered, never silently ingested (user, 2026-07-15; amendment #6; `WSC_SCRAPE_SPEC.md` §0–§1)**; + expansion (**3.15% fisheye on the thinned pool = 215,313 frames**, +`null` stratum measured 100% perspective by sequence-mates) |
| Mapillary (pano) | ✅ | CC-BY-SA | equirect reproject, dual-FOV 90/72 (re-download at `thumb_original` where available) (D8) |
| Google Street View | ✅ | restrictive (ToS, non-redistributable) | crop-fix via re-download + reproject, fov90 only (fov72/dual-FOV retired, user decision) |
| Apple Look Around | ✅ | restrictive (proprietary) | crop-fix **in-place** from stored full-res faces |
| Bing Streetside | ❌ **DROPPED** | restrictive | 1.6%, catastrophic corruption, lowest value |

**License posture:** v2 is an **internal, non-redistributable** research corpus (Google + Apple are
restrictive). Per-image `license` is a first-class column → a **Mapillary-only CC-BY-SA subset is a
derivable shareable view** for any future publication.

## 3. Workstreams

- **WS-A — Corrected core** (primary): reproject Apple in place + re-download Google/mapillary_pano;
  drop unresolvable + log. Corrected core = **5,460,700 images pre-attrition** (google 3,256,718 +
  apple 1,955,792 + mapillary_pano 248,190; bing dropped); attrition measured by the D13 pilot.
- **WS-B — Clean manifest + datasheet** (industry standards): §5 schema.
- **WS-C — FULL new-Mapillary expansion (take-all):** take **ALL new CH Mapillary at ~10 m thinning
  MINUS `is_pano` frames ≈ 6.84M** (census `motorway/0/new/thinned` = 7,177,901, of which ~336k are
  360° panos — excluded; exact recount owed by the WS-C scrape spec) (D7). Panos may enter later only
  via the mapillary_pano reprojection lane (`crop_version=2`). Native flat frames, cleanly licensed
  (CC-BY-SA), no crop fix. The earlier off-road and urban density-fill sets are **scrape-prioritization
  orderings** within this pool, not caps (D11). (24M every-frame ceiling declined: mostly
  near-duplicates at ~3.5 m.) **Scrape contract:** persist `camera_type`/`make`/`model` per frame
  (O9 fisheye-audit input), pin `thumb_1024` for flat frames, and process the worklist in a **seeded
  global random order** so any truncation is composition-unbiased (D7, D11).
- **WS-E — Unified re-extract, ALL THREE backbones on EVERYTHING** — **three distinct SSL paradigms**
  (D17): **DINOv3-7B 4096-D** (self-distillation) · **AIM-7B `native<width>` @224 native**
  (autoregressive pure-pixel; width read from the loaded checkpoint, never assumed) · **V-JEPA2
  1664-D @384 native** (masked-latent). AIM-7B **replaces** DINOv3 ViT-H/16+ (`vith16plus`), which was
  only a within-DINOv3-family *scale* control — see D17 for what that costs.
  **Extraction contract (per-backbone input resize; framing is identical everywhere):** every backbone
  reads the *same* corrected 518 crop, and only the model's input resize differs — 7B at 518;
  **AIM at its NATIVE 224px (patch-14 → 256 tokens), readout = MEAN-POOL of blocks 14–19 (AIM has NO
  CLS) → L2-norm**, **bf16 weights + the required SinCos patch** (unpatched bf16 cannot run; cos 0.999982 vs fp32, 12.97 GB — fp32+autocast is supported but its 26.54 GB of weights do not fit the pinned throughput config). Rationale
  for 224: AIM was trained at 224/256 tokens, and 518 costs ~5× for no measured gain. (Two earlier
  arguments for 224 are **measured-false and withdrawn**: AIM's pos-embeds are analytic **SinCos**, so
  they need no interpolation at any resolution, and attention is **non-causal at inference** —
  `PREREG_AMENDMENTS.md` #4.) V-JEPA2 at 384 native via its image path. Pooling fixed study-wide.
  **AIM is a deliberately-weaker robustness control, not a quality peer** — its frozen probe reads
  0.196 vs DINOv3's 0.300 in-domain (STL kNN, chance 0.030), and its G6 evidence is registered
  one-directional (`PEER_BACKBONE.md`, `PREREGISTRATION.md §0`).
  Measured 7B throughput **12.0 img/s eager → 14.87 img/s with `--compile`** (+22%, VRAM 30.2→22.5 GB,
  cos 0.999879). The old "~1.5–2× headroom via larger batch + compile" claim is **false and
  withdrawn**: measured headroom is **1.22× (compile only)**; larger batch buys **nothing** once
  compiled and OOMs eager ≥128. **Fusion (decode-once → 3 backbones) is REJECTED by measurement**
  (3 sequential forwards = 3 passes; decode was never the bottleneck at 518²: ~292 img/s/core).
  **Everything re-extracts on the frozen v2 stack — including the 1.53M clean mapillary_sequence rows
  (embedding reuse DROPPED, D6):** one extraction generation, no hybrid memmap, no generation split
  aligned with source. Total ≈ **~13.8M pre-attrition** (~5.46M corrected core + 1.53M seq + ~6.84M
  expansion). Extraction ≈ **~17–18 GPU-days incl. the milestone ladder** (single 5090, near-24/7) —
  all three figures now **measured**, not estimated: 7B ladder ≈ **13.5** (compiled), AIM-7B @224 with
  the stop-at-block-19 early exit ≈ **1.5** (104.9 img/s — blocks 20–32 are dead compute under the
  registered blocks-14–19 readout), V-JEPA2 ≈ **2.1–2.6** (compile not yet validated against its
  fp32+autocast RoPE path). **The D17 swap SAVES ~1 GPU-day** (AIM 1.5 vs vith16plus's ~2.5); the
  earlier "+1.5 days / 23–26" figures are withdrawn. Budget table: `STAGING.md`.
- **WS-F — Downstream rebuild** (clustering → axes → archetypes → VLM → bidirectional → webapp),
  interpretation re-derived from scratch. ~1–2 weeks, ~fixed vs corpus size; kNN/Leiden at ~13.8M is ~2×
  the 7.2M scale (FAISS-GPU + cuGraph — memory-bound but feasible on 32 GB).

**v2 scale:** ~5.46M corrected core + 1.53M re-extracted seq + **~6.84M Mapillary expansion ≈ ~13.8M
images pre-attrition × 3 backbones** (D6, D7). Storage per §4 (D14). Availability + storage are not
the limit; **GPU-extraction time (~17–18 GPU-days, measured) is.**

## 4. Storage — D14 allocation (recomputed at the committed ~13.8M scale)

Crop root: **`/home/jubooz/landscape_signatures/v2_data/corrected_crops`** (root volume; gitignored;
writers assert the output root is NOT under `graph_pipeline/outputs/`) (D12).

- **Persistent** (kept until v2 validates): corrected crops **~0.80 TB for the core+seq ALONE**
  (MEASURED 2026-07-15 from the live tars — the old 0.6 TB figure assumed **43.4 kB/crop**; the
  real bytes/img incl. tar+meta are **88.6 kB** (apple) / **92.3 kB** (google 518²) / **135.1 kB**
  (seq native 1024×): a **2.0–3.1× under-budget** on the one allocation that is running out.
  `qc`/`WSC_FEASIBILITY.md` §3.1) · embeddings **~0.39 TB**
  (~195 GB `.pt` + ~195 GB mmaps) · pipeline artifacts (kNN/graphs) **~0.3 TB** (D14). Corrected-core
  crops are written once, no mid-run deletes → each stage independently resumable/debuggable, and any
  backbone re-extractable without re-downloading.
  **Width RESOLVED (2026-07-15): AIM is 4096-wide** (read from the checkpoint,
  `v2/aim_lane/aim_contract_report.json`; pinned in `config.py::aim_v2`). Per-copy mmap at 13.8M fp16:
  7B 4096 → 113 GB + AIM 4096 → 113 GB + V-JEPA2 1664 → 46 GB = **~272 GB/copy → ~0.54 TB** across
  `.pt` + mmap (the old ~0.39 TB assumed vith's 1280). **+~0.16 TB vs the D14 line — absorbed:**
  persistent total ≈ 0.80 (crops, measured) + 0.54 (embeddings) + 0.3 (pipeline) ≈ **1.64 TB**
  against **1.15 TB free on root** (`df`, 2026-07-15 — the "~1.85 TB" this section reasoned from is
  stale by 0.7 TB, so its "not a blocker" conclusion does NOT survive; the campaign as-is fits with
  only ~+72 GB of headroom and the expansion does NOT fit without reclaim + chunked
  stream-and-delete — `WSC_FEASIBILITY.md` §3.3). Not a blocker; no longer a placeholder.
- **Transient:** fov90 variant crops (dual-FOV emission, D8) are **deleted after the M1 7B
  extraction**; expansion crops are **deleted after all-3-backbone extraction** with a retained QC
  sample — Mapillary is re-downloadable by pinned id list.
- **Apple/Google source tars are never deleted** (they bundle irreplaceable Apple faces); reclaim
  external space only *after* v2 fully validates.
- **Fused retrieve‖extract for speed** — retrieve workers produce shard N while the GPU extracts shard
  N−1 (keeps the single 5090 fed during the multi-day download). Fusion is a throughput choice, not a
  disk-pressure necessity.

## 5. Industry-standard manifest schema (WS-B)

- **`image_uid`** — stable unique id: sha1 of provider+pano_id+suffix+image_type+**`crop_version`**
  (the crop generation is part of identity, so v1 and v2 crops of the same view can never collide).
  The join key for **every** table. Positional `global_index` is retired as an identity (kept only as
  a convenience row-order). **This permanently kills the F8 positional-misalignment class.** A
  per-image **perceptual/pixel hash** is a first-class manifest column (computed by the identity
  bridge — content lineage + the scene-level-dedup input), and the **embedding mmap/`.pt` sidecar
  carries `image_uid`**, so embedding rows are self-describing. **All three v2 backbones (7B, AIM,
  V-JEPA2) key on `image_uid`** — including AIM, whose extractor must persist keys from day one
  (it has no legacy row-order to inherit). Because `image_uid` is the join key, **v2 needs no
  hub-variant rowmap**: v1's `cross_variant_alignment.parquet` existed only because positional
  `image_id` was not a cross-backbone key and had to be translated through a hub (vith16plus) —
  with `image_uid` the hub problem dissolves, and cross-backbone joins are exact key joins.
- **Relational integrity** — manifest ⋈ geodata ⋈ LABES ⋈ embeddings all key on `image_uid` with
  validated foreign keys; per-file checksums; the `|Δlv95|<1 m` coords-equality gate as a standing check.
- **Provenance / lineage** — `provider`, `source_pano_id`, `suffix`, `capture_date`, `is_ugc`,
  `license`, `crop_version`, `processing_run`.
- **Real dedup** — coord dedup + perceptual-hash near-dup flags (retires the all-True `is_duplicate_coord`).
- **The 108,962 `source=NaN` rows** — characterized + classified (or dropped with logged reason).
- **Versioning + Datasheet** — `dataset_version=2.x`, changelog, and a *Datasheet for Datasets*
  (composition · collection · preprocessing · splits · uses · licensing · maintenance).
- **Reproducible splits** — seeded, buffered spatial-block train/val/test stored *with* the dataset.

## 6. Sequencing — the staged ladder

Milestones + merge points are defined in `STAGING.md`; the gates they feed are in `PREREGISTRATION.md`.

Phase 0 scaffold + guards — **now exists in code** (config v2 variant space; extractor `--v2` mode;
canonical untouched) → Phase 1 re-crop (batched; dual-FOV emission per D8) → Phase 2 build clean
manifest / identity bridge → Phase 3 re-extract 3 backbones in extractor `--v2` mode — the **vjepa2
extractor edits are in scope (D16)**, **`extract_aim_embeddings.py` is NEW and unwritten (D17: it
must load the checkpoint, PIN the trunk width, run the pre-registered frozen probe, and persist
`image_uid`/keys)**, and the phase exits through the **post-extraction provenance
audit gate** (every v2 `.pt` stem ↔ a **`crop_version ∈ {0, 2}`** tar: **2** = corrected
google/apple/mapillary_pano, **0** = clean-native mapillary_sequence copied verbatim + sha1-verified;
**NO row may carry `crop_version=1`**, the v1 distorted generation — D16 as amended, amendment #8;
a bare `== 2` audit would fail all 1.53M seq rows) → Phase 4 downstream rebuild (delete stale
first) → Phase 5 interpretation re-derive → Phase 6 validate + swap.
**The WS-C expansion scrape may run in parallel with Phase 1 but MERGES ONLY AFTER the M1 verdict**
(see `STAGING.md`) — the first v2 clustering sees the corrected core alone, never all levers at once.

## 7. Decisions locked (2026-07-14, amended 2026-07-15 per `DECISIONS_2026-07-15.md`)

full-fix all kept sources · validate-crops-first (done) · **drop unresolvable + re-index (N2)** ·
**all three backbones, everything re-extracted — no seq embedding reuse (D6)** · **v2 replaces
canonical** · sources = **Mapillary + Google + Apple, drop Bing** (bing-named prereg sub-gates struck,
D3) · manifest = 5 fixes + industry standards · expansion = **take-ALL thinned minus `is_pano` ≈ 6.84M
(D7)**; off-road/urban-density are scrape-prioritization orderings only (D11) · **dual-FOV emission for
google/mapillary_pano (fov90-only; fov72 retired); apple = the pure distortion arm** · **google strict id-match, coord
fallback OFF for M1 (D9)** · crop root = `v2_data/corrected_crops`, storage per §4 (D12, D14) ·
**third backbone = AIM-7B @224 native, REPLACING vith16plus — three SSL paradigms (D17, reversing
D10's deferral)** · gates scored on the M1 milestone corpus (see `PREREGISTRATION.md`).

## 8. Open items

- **Attrition pilot + throughput pilot** — both are launch gates and themselves need explicit user go
  (provider network) (D13).
- **s07g-V2 + full-data H0 on sequence-thinned mapillary_sequence** — pre-launch probe, driver
  prepared, gated on explicit go (GPU/hours) (D5).
- **Exact `is_pano` recount** — owed by the WS-C scrape spec (D7).
- **o3b baseline run** — the pinned G7 ID-protocol baselines measured on v1 before Phase 1; the gate
  is inactive until they land (D4).
- **AIM setup lane (NEW, D17)** — nothing AIM exists yet: no weights, no env, no extractor. Owed
  before Phase 3: fetch `apple/aim-7B` (apple-sample-code license — read it), stand up the loader
  (`aim.v1.utils.load_pretrained`; needs its own env resolution against the cu128 stack), **read the
  trunk width from the loaded checkpoint and pin it in `config.py::_VARIANT_CONFIG['aim_v2']`**
  (until then the variant fails loudly at import — by design), write
  `scripts/archive_ingestion/extract_aim_embeddings.py` at the registered protocol (224 native,
  patch-token mean-pool, L2, `image_uid`/key persistence, `--v2` allow-list + refusal rules per D16),
  and run the **pre-registered frozen linear/kNN probe** on a labeled slice before any AIM field is
  trusted. The D13 throughput pilot must re-baseline AIM (the ~4 GPU-day figure is an estimate).
- Whether to git-track this program spec + datasheet.
- Nothing GPU-heavy or provider-heavy starts without explicit go.


---
**Dated note 2026-09-02 (consolidation):** §2 still reads "dual-FOV 90/72" for mapillary_pano; the executed lanes emitted **fov90 only** after the user ruling (fov72 reclaimed) — see `DECISIONS.md` §Corpus. Text left as registered; this note is the amendment.
