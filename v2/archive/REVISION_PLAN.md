> **ARCHIVED 2026-09-02** — superseded; kept for the record, NOT a live document. Current state: [`v2/README.md`](../README.md) · decisions: [`v2/DECISIONS.md`](../DECISIONS.md) · results: [`v2/RESULTS.md`](../RESULTS.md).

# Holistic understanding: crop-fix → re-extraction → revision v2

## 0. TL;DR

The 7,215,142-image corpus was cropped into `img1`/`img2` perspective pairs **at scrape time**, and the crop logic is source-specific and geometrically wrong for ~77% of images (apple barrel/tunnel-vortex, google ground-warp, bing catastrophic wrong cube layout, mapillary_pano mixed UGC). Only mapillary_sequence (1,531,942 rows / 21.2%, native 1024×768 frames) escapes the crop logic entirely — though it is **not "clean" either: 4.99% is `camera_type=fisheye`** (measured, `qc/seq_and_expansion_geometry.md` §1) and must be corrected or filtered, never silently ingested (user, 2026-07-15; amendment #6). The fix (`scripts/archive_ingestion/reproject_fix.py`, `crop_version=2`) re-projects source pixels correctly and writes **new** WebDataset tars. But because the fix **re-shards** the corpus into per-source, pano-ordered tars, it destroys the manifest's positional `(embedding_file, file_index, row_index_in_file)` / `global_index` alignment — which is the single load-bearing contract of the entire project. **Revision v2 must therefore be a new variant on a fresh `global_index` space, built end-to-end, with the canonical 7,215,142-row artifacts left byte-untouched until v2 validates.** The pixel-fix recipes are sound; the unbuilt work is the *bridge* from corrected tars back to an aligned corpus (new manifest via tar re-scan + one-to-many fan-out identity join + sidecar re-projection by key; the dropped-pano cardinality is DECIDED — drop + re-index; with the seq-reuse drop (D6) there is no hybrid memmap).

---

## 1. End-to-end data flow (and where the distortion enters)

```
                          ┌─ DISTORTION ENTERS HERE ─┐
  street-level sources    │  scrape-time crop into    │
  (google / apple / bing  │  img1/img2 perspective     │
   / mapillary pano+seq) ─┤  pairs — source-specific   │
                          │  crop logic wrong for 77%  │
                          └───────────┬────────────────┘
                                      ▼
   WebDataset .tar shards (baukultur_vpr/data/shards/dataset-unified-*.tar,
       dataset-apple-recovery-*.tar)
       members: {sample_key}.img1.jpg / .img2.jpg / .meta.json
       __key__ = sample_key = unified_{pano_id}_{suffix}
                                      ▼
   PER-BACKBONE EXTRACTION (scripts/archive_ingestion/extract_*_embeddings.py)
       7b     → training_data_7b/*.pt      {embeddings bf16, coords f32}          (NO keys)
       vith   → training_data_vith16plus/  {embeddings, coords, sample_keys, image_type}
       vjepa2 → training_data_vjepa2/      {…, sample_keys, image_type}
                                      ▼
   s01_manifest.py  → graph_pipeline/outputs/manifest.parquet   (7,215,142 rows)
       global_index = positional row index across sorted .pt set
   s02_normalize.py → embeddings_normed.mmap (N×4096 fp16, L2-normed) + shape sidecar
                                      ▼
   ┌──────────────── positional global_index = row identity ────────────────┐
   │  geodata_enriched.parquet   (34 cols, ONLY global_index — no image_id)   │
   │  labes/labes_enriched.parquet (36 indicators, ONLY global_index)         │
   └─────────────────────────────────────────────────────────────────────────┘
                                      ▼
   s03 PCA (baseline only) → s04 FAISS kNN → s05 SNN-Jaccard graph
       → s06 Leiden (native4096, K=116) → s07* rigor/gates → s08 medoids
       → s09* aux paradigms → s11/s12/s13 spatial/STL/negative-control → s14 assembly
                                      ▼
   INTERPRETATION LAYER (reads raw mmap or embedding-derived products):
       make_axis_atlas (32 axes) · s_axes_extra (ICA) · s_archetypes (48 AA)
       · qc_archetype_images · build/extract_archetype_samples
       · caption_archetypes + stage_b + pole_terms · ws3d_causal_ablation
       · s15–s20 WS1/WS2 fields
                                      ▼
   bidirectional_model/ (dual-encoder, conditions on RAW 4096-D + coords)
       → checkpoints/phase6_structured/best_val_nll.pt  (MODEL OF RECORD)
                                      ▼
   webapp/ atlas (prepare_data.py → points.bin v3, rasters, JSON payloads)
       + inference_server.py (live DINOv3 + phase6 checkpoint)
```

**Where distortion enters:** at the very first step — the scrape-time crop that produced `img1.jpg`/`img2.jpg`. Everything downstream faithfully embeds and clusters those wrong pixels. The distortion is baked into `embeddings_normed.mmap` and therefore into every value-derived artifact. Forensic confirmation: the axis01 pole example is *entirely* a crop artifact (axis01+ = 398/400 google `90_270` ground-warp; axis01− = 400/400 raw apple faces). This is why a re-crop re-opens the entire finding.

**The two positional contracts to hold in your head:**
1. **Within-variant positional:** `manifest[i] ↔ geodata[i] ↔ labes[i] ↔ mmap row i` for all `i ∈ [0, 7,215,142)`. `global_index == np.arange(N)`. geodata/LABES have **no image_id column** — position is the *only* key. This is the sharpest fragility in the whole system.
2. **Cross-variant (F8) — a v1 contract that v2 retires.** In **v1**, `image_id` is **not** a cross-backbone key — the extractor families wrote different within-shard row orders (7B batch-blocked `[B img1s | B img2s]`, vith/vjepa pair-interleaved). Any **v1** cross-backbone join must translate through `graph_pipeline/outputs/cross_variant_alignment.parquet` (**hub = vith16plus**, 7,215,436 rows, `confident==True` only, 98.715%).
   **In v2 the join key is `image_uid` (WS-B), so this whole contract dissolves:** cross-backbone joins are exact key joins, there is **no rowmap and no hub variant**, and the ~1.3% unmappable rows (Constraint 9) have no v2 analogue. Note this is *why* retiring vith16plus (D17) costs v2 nothing structurally — vith16plus was v1's **hub** by accident of being the key-storing extractor, not by design, and the hub role does not transfer to AIM. **Never apply the v1 rowmap to v2 rows** (`config.py`'s `all_variant_output_dirs()` is generation-scoped for the same reason).

---

## 2. Full work required for revision v2 (dependency order)

### Stage A — Re-crop per source (`reproject_fix.py`, `crop_version=2`)

All decisions are LOCKED/GO (per `CROP_FIX.md` + `DECISIONS_2026-07-15.md`):

| Source | Rows | % | Fix strategy |
|---|---|---|---|
| **mapillary_sequence** | 1,531,942 | 21.2% | **NO RE-CROP (native camera frames, `crop_version=0`) — but NOT "clean": 4.99% fisheye (~76k), 2.23% null (measured). Embeddings re-extracted with everything else (D6) under the `camera_type` gate — fisheye corrected-or-filtered, never silently ingested (user, 2026-07-15; amendment #6; `WSC_SCRAPE_SPEC.md` §0–§1)** |
| **apple** | 1,955,792 | 27.1% | **In-place** reproject of stored full-res faces (5632×3840 / 3072×3840) from ORIGINAL tars — no re-download. Needs "DISK_1" drive mounted. CPU-only, zero provider risk → **do first**. |
| **google** | 3,256,718 | 45.0% | **Re-download** source equirect + Equi2Pers, fov90 only (fov72 emission stopped and reclaimed); strict id-match (D9). |
| **mapillary_pano** | 248,190 | — | **Re-download** (mixed UGC 360s; `thumb_original_url` when available) + reproject, fov90 only (fov72 emission stopped and reclaimed). Heaviest duplicator: 248,190 rows → 167,550 unique images. |
| **bing** | 113,538 | — | **DROPPED from v2** (composition decision; the reproject code path exists but is excluded and unmaintained). |
| **unresolvable/deleted panos** | — | — | **DROPPED + logged** (`resolve=dropped_*`). |

Sequencing within Stage A: **apple first** (CPU-only), then network-bound sources (google/mapillary_pano). Output: `/home/jubooz/landscape_signatures/v2_data/corrected_crops/<source>/<fov_variant>/corrected-<source>-NNNNNN.tar` (D12, D8) with members `{sample_key}.img1.jpg` / `.img2.jpg` / `.meta.json`.

### Stage B — Build the identity bridge (THE UNBUILT WORK)

This is the real engineering gap. `reproject_fix.py` emits **no row-level identity mapping** (no `global_index`/`image_id` in output; status sidecar is per-pano only). Before re-extraction can produce aligned artifacts you must build:

1. **New manifest via tar re-scan** — `build_corrected_manifest.py` (s01-style scan of corrected tars' `meta.json` + member names) → recover `sample_key`, `image_type`, `row_index_in_file`. New fresh `global_index` space `0..N2-1` (v2 variant dir). **`build_corrected_manifest.py` supersedes s01 for v2**; s01 itself now hard-fails on unknown stems unless `S01_ALLOW_UNKNOWN=1` (V2-28).
2. **One-to-many fan-out identity join** on `(source, sample_key, image_type)` back to canonical rows — **NOT a uniqueness-assuming merge**. `(sample_key, image_type)` is **non-unique**: 652,240 duplicate rows (heaviest in mapillary_pano). `reproject_fix` dedups by `pano_id`, so one corrected crop must broadcast to every canonical row sharing that key.
3. **Sidecar re-projection** — `reproject_fix`'s `meta.json` emits the full identity/provenance set (`is_ugc`, `capture_date`, lat/lon, `license`, `crop_version=2`, per-image `image_uid`, resolve status — V2-21), so the manifest columns rebuild from the tars directly. The location-derived `geodata_enriched.parquet` / `labes/labes_enriched.parquet` are still re-projected by exact key join, exactly the `scripts/one_off/project_sidecars_vjepa2.py` pattern (guarded by coords-equality + refusal-without-marker).
4. **Dropped-pano cardinality — DECIDED:** unresolvable panos are **dropped → full `global_index` re-index** (N2 < old N), logged via `resolve` status with a `crop_version`/`legacy_reason` audit trail (locked; §6 Q1). This fixes N2 for everything downstream.

### Stage C — Re-extract embeddings (3 backbones: **7B · AIM-7B · V-JEPA2**)

The v2 trio spans **three distinct SSL paradigms** — DINOv3-7B self-distillation (`7b_v2`, 4096-D @518), **AIM-7B autoregressive pure-pixel** (`aim_v2`, `native<width>` @**224 native**), V-JEPA2 masked-latent (`vjepa2_v2`, 1664-D @384 native). **AIM-7B replaces DINOv3 ViT-H/16+ (D17, reversing D10)**; there is no `vith16plus_v2` variant, and v1's `vith16plus` is untouched. Framing is identical across backbones (the same corrected 518 crop) — only each model's input resize differs.

Re-extract corrected + expansion tars through each backbone into **fresh** per-variant OUTPUT_DIRs (v2), one uniform extraction generation (D6). The extractors now carry a **`--v2` mode (D16)**: explicit allow-listed shard dirs (no auto-scan), hard refusal of `dataset-*` basenames and canonical output dirs, per-shard saves only on full tar consumption, and tar-vs-`.pt` row-count reconciliation.

- **All three v2 extractors are key-storing.** `extract_vjepa2_embeddings.py` already stored `sample_keys` + `image_type`; `extract_7b_embeddings.py` **now persists them too** (D16); the new `extract_aim_embeddings.py` must do so from the start (D17) — identity is recovered by key, never from 7B batch-blocked row order (the F8 failure class).
- **Required `--v2` edits, per extractor:**
  - `extract_7b_embeddings.py` — allow-listed dirs replace the hardcoded `SHARDS_DIR` + `dataset-*.tar` glob; key persistence added.
  - **`extract_aim_embeddings.py` — NEW, UNWRITTEN (D17).** AIM-7B **replaces vith16plus** as the v2 third backbone, so `extract_vith16plus_embeddings.py` is **out of the v2 edit list entirely** (it stays as-is for v1). The new extractor must be built to the same `--v2` contract (allow-listed dirs, `dataset-*` + canonical-dir refusal, full-consumption saves, row-count reconciliation, `image_uid`/`sample_keys`/`image_type` persistence from day one — it has no legacy row-order to inherit) **plus** the registered AIM protocol: same corrected 518 crop in, resized to **224 native** (patch-14 → 256 tokens; **no** pos-embed interpolation), **patch-token mean-pool** (no CLS) → L2. It must also **read the trunk width from the loaded checkpoint and pin it** in `config.py::_VARIANT_CONFIG['aim_v2']` (which holds a PLACEHOLDER and fails loudly at import until then), and the **pre-registered frozen linear/kNN probe** must pass before AIM fields are trusted (`PEER_BACKBONE.md §4`).
  - `extract_vjepa2_embeddings.py` — **both** its `dataset-*` basename filter **and** its `target_stems()` v1-output-dir derivation need the `--v2` flags (this omission was audit V2-02).
  - All three: fresh OUTPUT_DIR per revision (extractors resume by "skip tar whose `.pt` exists" — a re-run into a stale dir skips everything).
- **Mandatory Stage-C exit gate — post-extraction provenance audit:** every v2 `.pt` stem must map to a **`crop_version ∈ {0, 2}`** tar — **2** = corrected google/apple/mapillary_pano, **0** = clean-native mapillary_sequence (verbatim copy, sha1-verified) — and **no row may carry `crop_version=1`** (the v1 distorted generation). Fail closed (D16 as amended, amendment #8). A bare `== 2` audit would fail all 1.53M seq rows.
- **Preserve:** LV95 normalization bounds (identical across extractors); `img1`+`img2` both present per `sample_key` (half-pairs are silently dropped by `warn_and_continue`); the `embedding_file→tar` + `sample_key` + `image_type` resolver for source pixels (**never** `image_id` row-index — 2026-06-08 archetype extractor pulled 100% wrong images that way).

### Stage D — Rebuild downstream (delete-then-rerun)

Force a clean v2 by **deleting** stale artifacts (or wiping the gitignored v2 variant dir) then running from step 1 — the delete-stale-first advice stands. **s02/s03/s04 now record content fingerprints in their checkpoint metadata and hard-refuse a resume on recorded mismatch (D16)**, turning the old silent-corrupt traps into loud failures: s01 (`os.path.exists(manifest)`; superseded by `build_corrected_manifest.py` for v2, hard-fails on unknown stems unless `S01_ALLOW_UNKNOWN=1` — V2-28), s02 (`normalize_row_counts.json`), s03 (IncrementalPCA `n_samples_seen_` resume), s04 (`_sharded_ckpt_*`).

Rebuild order:
- **Pipeline core:** s02 normalize → s03 PCA (baseline only) → s04 kNN → s05 graph → s06 Leiden → s08 medoids → s09* aux.
- **Rigor chain (standalone, load-bearing order):** `s09c → s11b → s12b → s07i → s07g → s07h → s07e → s07f → s11c → s14` (s07i before s07g; s07k after s07j; s09c/s11b/s12b/s07h before s14 — s14 consumes them as gates).
- **Interpretation:** `make_axis_atlas` → `check_axis_identity` (**EXPECT FAIL** — see §3) → `s_axes_extra` → `s_archetypes --assign-full` → `qc_archetype_images` (score-full → train → annotate; **retrain the LR, don't reuse `qc_lr_model.npz`**) → `build_archetype_samples` → `extract_archetype_images` → `build_archetype_samples --finalize`.
- **VLM (very expensive, `vlm_gemma4` env):** `caption_archetypes` → `stage_b_patch` → `pole_terms`. Then `ws3d_causal_ablation` (57,458 DINOv3-7b forwards + SAM3) + `merge_ws3d_causal`; `make_persistence_atlas`; `candidate_correspondence`.
- **WS1/WS2 (parallel with rigor, only depend on core):** `s15 → s16 → s17 → s18 → s19_gpu (GPU-ONLY) → s20`.
- **Cross-variant:** **v2 needs no rowmap** — `image_uid` is the join key, so cross-backbone joins (7B ↔ AIM ↔ V-JEPA2) are exact key joins with no hub variant and no `confident` filter (§1 contract 2). `build_cross_variant_rowmap.py` / `repair_meta_alignment.py` / `project_sidecars_vjepa2.py` and the `META_ALIGNMENT_REPAIRED` / `POST_ALIGNMENT_REFRESH_DONE` markers are **v1 machinery**; do not port them to v2, and never apply the v1 rowmap to v2 rows. What v2 *does* owe in their place: the `image_uid` foreign-key validation + the `|Δlv95| < 1 m` coords-equality gate as standing checks after every join.
- **Bidirectional model:** re-run `eval_field.py` §6.3 gate **first** (train.check_field_gate refuses to start without a passing `field_report.json`; a stale GO is a real hazard), rebuild encoder caches (`rebuild_artifacts` / `fit_and_save_encoders(overwrite=True)`), retrain the whole chain phase1→phase6, re-select `best_val_nll`.
- **Webapp:** `prepare_data.py` (heavy) → `prepare_extras.py` (needs rebuilt `archetype_images/` cache) → `prepare_field3d_*` → `_run_ch_refilter.sh` → `_build_dist.sh` → `_deploy_pages.sh` → restart `inference_server.py` on new checkpoint. **Manually re-transcribe** `evidence_extra.json` headline/pyramid numbers from `FINAL_ANALYSIS.md` (hand-transcribed, no code dependency forces update). Update hardcoded `TOTAL_IMAGES` (`prepare_data.py:34`) and `N_TOTAL` (`prepare_extras.py:47`) if N2 ≠ 7,215,142.

### What can be reused

- **mapillary_sequence crops** (1,531,942 rows) — unchanged (native frames, `crop_version=0`; **not "clean" — 4.99% fisheye, gated per amendment #6: corrected-or-filtered, never silently ingested**); their embeddings are **NOT reused** (D6 — everything re-extracts on the frozen v2 stack), so there is no hybrid sharding and no memmap-assembly work: one uniform extraction generation, with the identity bridge still fanning out by `(source, sample_key, image_type)`.
- **Location sidecars** (`geodata_enriched.parquet`, `labes/labes_enriched.parquet`, `stl_point_validation.parquet`, canton/muni/H3 columns, `cross_variant_alignment.parquet` since it's coord-keyed) — **only if coords + row-order are preserved**. Since v2 re-shards, these must be **re-projected by key** onto the new frame, not reused positionally.
- **`rigor.py`** — pure tested library, no data, just re-import.
- **`extract_archetype_images.py` resolver** — manifest/tar-keyed, reusable (the *set* of gids it pulls is embedding-derived, so it re-runs, but the resolver logic stands).

---

## 3. Hard integrity constraints & silent-failure modes

**Constraint 1 — Within-variant positional alignment.** `manifest[i] ↔ geodata[i] ↔ labes[i] ↔ mmap row i`. geodata/LABES have no fallback key.
- *Silent break:* corrected tars re-shard with entirely new internal row order; reusing old geodata/LABES positionally against a new manifest assigns every row **another image's** location features with **no error thrown** (positional joins never fail loudly — exactly F8 Layer 1+2, where 300/300 sampled rows got the scrambled partner's values). **Cheap catch:** a 30-second cross-source coords-equality probe (`|Δlv95| < 1 m`) before trusting any sidecar-dependent result.

**Constraint 2 — 7B row order is not an identity.** Re-aligning 7B output by row order reintroduces F8.
- *Mitigation — DONE (D16):* `extract_7b_embeddings.py` now persists `sample_keys`+`image_type`; re-identify by key only.

**Constraint 3 — `(sample_key, image_type)` is non-unique** (652,240 dup rows).
- *Silent break:* a naive merge multiplies/misaligns rows. The re-join **must** be an explicit one-to-many fan-out.

**Constraint 4 — Existence-based checkpoints.**
- *Silent break:* s01/s02 skip on same file-count; s03 PCA + s04 kNN used to **resume from stale state and corrupt** on same-n new-values. **Mitigation:** delete stale artifacts explicitly; **s02/s03/s04 now record content fingerprints and hard-refuse recorded-mismatch resumes (D16)**.

**Constraint 5 — Axis identity is not stable.** `check_axis_identity.py` (MIN_CORR 0.999) is **designed to fail** after a genuine re-extraction.
- *Silent break:* if a refresher force-ports old axis names forward, the entire VLM / `pole_terms.json` / ws3d causal interpretation silently describes **different axes**. Names, ICA orientation, archetype vocabulary, pole concepts, ws3d verdicts must be **re-derived, not carried forward**.

**Constraint 6 — Trained checkpoints encode the OLD input distribution.** Any genuine re-extraction invalidates phase1→phase6 (and the served `phase6_structured/best_val_nll.pt`), regardless of dim match.
- *Silent break #1:* `check_artifact_provenance` stamps `manifest_mtime` + `alignment_marker_mtime`, **not the mmap** — re-extracting only the mmap (manifest untouched) does **not** trip the encoder-cache guard. Nothing auto-flags that checkpoints are stale.
- *Silent break #2:* the only runtime mmap guard is `shape[0]==n` (count). A reorder with same N passes silently and mis-binds every image. The mmap carries no self-describing `global_index`. **Row-order preservation (or a fresh explicit key-join) is the top invariant.**
- *Silent break #3:* `inference_server.py` runs live DINOv3; its 518-crop / L2-norm(CLS) protocol must match the training extraction **exactly** or the served model gets OOD inputs.

**Constraint 7 — Marker gates.** manifest meta + geodata/LABES valid ONLY with `META_ALIGNMENT_REPAIRED.marker`; results valid ONLY after `POST_ALIGNMENT_REFRESH_DONE.marker`; bidir `require_alignment_repair()` hard-raises without the marker.
- *Silent break:* rebuilding embeddings without regenerating the rowmap + re-running repair leaves **stale markers falsely certifying alignment** (the F9 "marker ≠ validated completion" trap). Never trust a `*_DONE.marker` — health-gate on artifacts.

**Constraint 8 — Canonical untouched.** The machinery is already variant-isolated by output dir (`outputs/` 7b, `outputs_vith16plus/`, `outputs_vjepa2/`).
- **v2 must be a NEW variant dir on a fresh `global_index` space (0..N2-1) with its OWN manifest/mmap/geodata/LABES/markers.** Never append to, reorder, or in-place edit the 7,215,142-row artifacts. Editing canonical in place destroys the untouched-baseline guarantee and makes markers attest to mixed state.

**Constraint 9 — Cross-variant drop rows (a v1 hazard v2 designs out).** In **v1**, ~1.3% (91,302 unsolved + ~92,700 non-confident) have no cross-variant mapping; any v1 cross-variant metric forgetting to drop them understates agreement (pre-fix understated AMI ~13× → 0.05 vs corrected 0.68). **v2 has no such rows** — `image_uid` joins are exact, so there is nothing to drop and no hub to route through. What still binds in v2: all three backbones must be re-extracted + re-clustered **consistently** (one generation, D6) or alignment/AMI numbers mix generations. **Register what the D17 swap costs here:** v1's headline cross-backbone AMI 0.68 was **7B-vs-vith16plus** — a *within-DINOv3-family* number with **no v2 counterpart**. v2's cross-backbone AMIs (7B↔AIM, 7B↔V-JEPA2) are both **cross-paradigm** and should be read against v1's cross-family 7B-vs-vjepa2 comparison, never against 0.68.

**Constraint 10 — `is_duplicate_coord` is uselessly all-True.** Dedup via `drop_duplicates` on lv95 coords, never that flag.

---

## 4. Proven ingestion patterns to reuse for the re-crop scrapers

From `scripts/archive_ingestion/reconstruct_missing_shards.py` (the canonical scrape/reproject reference):

- **Concurrency:** async fetch per source guarded by `dl_sem = asyncio.Semaphore(10)`; CPU-bound reprojection offloaded via `loop.run_in_executor(None, extract_perspective_pair, …)` against a module-level `ProcessPoolExecutor(max_workers=4)`.
- **Session:** `aiohttp.ClientSession(connector=TCPConnector(limit=20, keepalive_timeout=45), headers={browser UA})`.
- **Retry / 429:** `download_image_direct` retries 4× with `if status==429: await asyncio.sleep(2**attempt)`.
- **Pano dedup:** per-shard `pano_cache={}` keyed by `(provider, pano_id)` to avoid re-fetching a pano for its second yaw.
- **Atomic tar writes:** `wds.TarWriter(tar+'.tmp'); writer.write({'__key__':s_key, 'img1.jpg':bytes_a, 'img2.jpg':bytes_b, 'meta.json':…}); writer.close(); os.rename(tmp, final)` — rename only if `downloaded_count > 0`.
- **Provider specifics:** Google monkeypatch `streetlevel._generate_tile_list` → `streetviewpixels-pa.googleapis.com/v1/tile` with UA+Referer (default endpoint 403s; by-id is broken → resolve by stored lat/lon then match `pano.id`); Bing `streetside.get_panorama_async(zoom=2)`; Apple `lookaround.get_panorama_face`; Mapillary Graph API `thumb_2048_url`.
- **Reprojection (corrected recipes in `reproject_fix.py`, validated in `_proto_*` prototypes):** `Equi2Pers(height=518, width=518, fov_x=72)` (NOT the broken fov90+2048-downscale); apple `apple_face_to_rect` (center full-res face in 4096×2048 equirect, head-on Equi2Pers, FOV = min(2·below-horizon·0.95, fov_s·0.95, 72°)); bing `bing_side_face` (rectilinear side faces, skip `cube2equi(horizon)`).
- **Crash-safe ordering:** finalize tar → write status parquet → append `done_panos.txt` **last** (per-source `flock`). **Watch:** a crash between tar-finalize and done-append re-processes those panos into a NEW shard → **duplicate corrected crops for the same `sample_key` across two tars** → duplicate embeddings at re-extraction; the rebuild must dedup. Orphan `.tar.part` files are never cleaned (harmless to `*.tar` globs).
- **Fresh-scrape helpers** (from `scrape_missing.py`, if new coverage needed): H3-r7 adaptive scraper, `wds.ShardWriter(maxsize=1e9, maxcount=5000, start_shard=max_existing+1)`, `ProcessPoolExecutor(max_workers=min(cpu-2,20))`, `multiprocessing.set_start_method('spawn')`.

---

## 5. Critical assessment of `reproject_fix.py`

**Does its output slot into re-extraction cleanly? Partially — at the member level only.** The pixel-fix recipes are validated and the WebDataset member/key format (`{sample_key}.img1.jpg`/`.img2.jpg`/`.meta.json`, dot-free `sample_key`, both crops present) is byte-compatible with what both extractors decode. The docstring claim that "the extractors consume them unchanged" is **overstated in three concrete, fixable ways**:

1. **Extractor edits are required — now realized as the `--v2` mode (D16).** The stock globs never see the corrected tars (`extract_7b_embeddings.py`: `dataset-*.tar` under a hardcoded `SHARDS_DIR`; `extract_vjepa2_embeddings.py`: SHARD_ROOTS/auto-scan without `v2_data/corrected_crops/`); the `--v2` mode replaces them with explicit allow-listed dirs, refuses `dataset-*` basenames + canonical output dirs, and pairs with fresh OUTPUT_DIRs (vjepa2's `target_stems()` v1-dir derivation included — V2-02). The third v2 extractor, `extract_aim_embeddings.py`, does not exist yet and must be **born** with these rules rather than retrofitted (D17); `extract_vith16plus_embeddings.py` is no longer in the v2 edit list at all.

2. **Re-sharding destroys positional alignment.** Corrected tars are per-source, pano-ordered; their names (`corrected-google-000000`) don't match the manifest's `embedding_file` (`dataset-unified-*.pt`), and internal row order is entirely new. The only carried identifiers are `sample_key` + member-derived `image_type` — and that pair is **non-unique** (652,240 dup rows). `reproject_fix`'s `groupby("pano_id")` collapses cross-shard duplicates to ONE corrected crop, so the corrected embedding **must fan out** to every canonical row sharing the key. `reproject_fix` emits **no row-level identity mapping** (no `global_index`/`image_id`; status sidecar is per-pano). **This fan-out + identity re-attach + sidecar re-projection is unbuilt.**

3. **7B key persistence — added (D16).** The 7B extractor now writes `sample_keys`+`image_type` like vith, so corrected 7B rows are re-identified by key; the order-fragile F8 failure class is closed.

**Additional scope/ordering risks:**
- `meta.json` **emits the full identity/provenance set** (`is_ugc`, `capture_date`, lat/lon, `license`, `crop_version=2`, per-image `image_uid`, resolve status — V2-21): the manifest columns rebuild from the tars directly; only the location-derived geodata/LABES sidecars still re-project by key.
- **Dropped-pano cardinality — DECIDED:** drop + re-index (§2 Stage B item 4; §6 Q1).
- **No hybrid sharding (D6)** — everything re-extracts in one generation; the 108,962 NaN/failed rows are classified-or-dropped in WS-B; the memmap assembles from a single uniform `.pt` set.
- **Apple depends on the "DISK_1" drive** being mounted (full-res face tars) + Apple coverage-tile metadata resolving. **MEASURED on n=4,249 live crops (amendment #8): 85.55% exact-id `metadata` (fov mean 42.71°), 14.45% `metadata_nearest` (≤15 m donor pano, fov mean 61.39°), and `fallback_fov` = 0 of 4,249 (0.00%)** — the "~¾ exact-id" estimate understated resolution, and the fixed-constant tier has not been produced at all so far (it remains untested, n=0, and must be re-audited the moment it appears).
- **Half-pair tolerance:** `ShardWriter.add_pano` can write `img1` without `img2`; extractors silently drop incomplete samples via `warn_and_continue` → latent silent row loss if any path emits a half-pair.

**Verdict:** the *fix* is sound; the *bridge* to re-extraction is the remaining work.

---

## 6. Recommended end-to-end plan + open questions

### Recommended plan

**Phase 0 — Decisions & guards (before any heavy compute).**
- **Decide N2** (the dropped-pano cardinality question) — this fixes the whole downstream contract. Recommendation: DROP unresolvable panos and re-index to a clean `0..N2-1`; keep a `crop_version` + `legacy_reason` audit column so the drop is logged, not silent.
- **Set up v2 as a new `LANDSCAPE_VARIANT`** (`outputs_v2_7b/` etc. or a `_v2` suffix), leaving all 7,215,142-row canonical artifacts byte-untouched.
- **Add a coords-equality probe** as a mandatory gate after any re-join (`|Δlv95| < 1 m`, sampled cross-source) — the cheap F8 catch.

**Phase 1 — Re-crop.** apple in-place first (CPU, zero provider risk) → google → mapillary_pano (bing dropped). `reproject_fix.py` now implements the `reconstruct_missing_shards.py` concurrency/retry patterns (§4) as a concurrent worker pool with retry/requeue + fov90-only emission (fov72 retired, user decision). Dedup corrected crops on `sample_key` (crash-window duplicates).

**Phase 2 — Build the identity bridge (the new work).** Write `build_corrected_manifest.py` (supersedes s01 for v2 — V2-28): tar re-scan → `sample_key`/`image_type`/`row_index_in_file` recovery → explicit one-to-many fan-out join on `(source, sample_key, image_type)` → fresh `global_index` → re-project geodata + LABES by key (the `project_sidecars_vjepa2.py` pattern, with coords-equality guard + refusal-without-marker).

**Phase 3 — Re-extract in `--v2` mode.** All three extractors (7B key persistence added; allow-listed dirs + refusal rules + full-consumption saves + row-count reconciliation — D16; vjepa2's `dataset-*` filter + `target_stems()` edits included). Fresh OUTPUT_DIRs. Extract **7b → aim → vjepa2** — everything, one generation (D6). **Prerequisite (D17): the AIM setup lane** — weights (`apple/aim-7B`, apple-sample-code license), a working loader/env, the trunk width **read from the checkpoint and pinned** in `config.py` (the `aim_v2` variant fails loudly at import until then), `extract_aim_embeddings.py` written to the registered protocol, and the **pre-registered frozen linear/kNN probe** passed. None of it exists yet. Exit through the post-extraction provenance audit (every v2 `.pt` stem ↔ a `crop_version ∈ {0, 2}` tar: seq → 0, reprojected sources → 2, none → 1 — D16 as amended, amendment #8).

**Phase 4 — Rebuild downstream** per §2 Stage D, deleting stale artifacts first, gating each tier on artifact presence (not markers). Serialize GPU lanes (s19 GPU-only, s07i MST, s07h, s09c, s_archetypes, qc, VLM, ws3d all contend). Run the §6.3 field gate before retraining bidir.

**Phase 5 — Interpretation re-derivation.** Let `check_axis_identity` fail; **re-assign all axis names, ICA orientations, archetype vocabulary, pole_terms, ws3d verdicts from scratch.** Do NOT port names forward.

**Phase 6 — Validate v2, then swap.** Only after v2 passes its markers + gates, decide whether v2 *replaces* canonical or coexists as the reported revision.

### Open questions — two remain live (Q4, Q6); the rest are decided

1. **Cardinality — DECIDED:** DROP unresolvable panos + re-index to a clean `0..N2-1` (locked; logged, not silent).
2. **Backbone scope — DECIDED:** all three backbones, one v2 extraction generation (D6); the trio is **7B · AIM-7B @224 native · V-JEPA2** — three distinct SSL paradigms, AIM-7B replacing vith16plus (D17, reversing D10). Owed: the AIM setup lane (Phase 3 prerequisite above).
3. **7B extractor — DECIDED:** `sample_keys`/`image_type` persistence added (D16).
4. **Interpretation budget (LIVE):** the VLM layer (caption_archetypes ~100k+ captions) and ws3d (57,458 forwards + SAM3) are the most expensive re-runs and are forced by the cheapest embedding change — full re-derivation now, or defer VLM/ws3d until the core clustering verdict is confirmed on v2?
5. **Apple metadata — ANSWERED + MEASURED:** coverage-tile misses fall to the **nearest-pano fallback tier** (≤15 m donor), then fixed constants, badged `fallback_fov` per image. **The fallback fraction is no longer an estimate — census of n=4,249 live crops: 85.55% `metadata` / 14.45% `metadata_nearest` / `fallback_fov` 0.00% (0 rows)** (`qc/geom_check/apple_resolve_census.parquet`, amendment #8). "DISK_1" mount is a pre-flight check.
6. **Replace vs coexist (LIVE):** is v2 intended to supersede the canonical corpus as the reported finding, or stand alongside it as a robustness/sensitivity revision?

**Key paths recap:** re-crop `scripts/archive_ingestion/reproject_fix.py` (+ `_proto_*`); scrape patterns `scripts/archive_ingestion/reconstruct_missing_shards.py`; extractors — v2 trio `scripts/archive_ingestion/extract_{7b,aim,vjepa2}_embeddings.py` (**`extract_aim_embeddings.py` is unwritten — D17**; `extract_vith16plus_embeddings.py` stays v1-only); manifest `graph_pipeline/s01_manifest.py` → `graph_pipeline/outputs/manifest.parquet`; mmap `graph_pipeline/s02_normalize.py` → `embeddings_normed.mmap`; sidecar re-projection template `scripts/one_off/project_sidecars_vjepa2.py`; cross-variant `scripts/one_off/build_cross_variant_rowmap.py` + `repair_meta_alignment.py`; diagnosis + validated recipes `v2/CROP_FIX.md` (evidence artifacts in `graph_pipeline/outputs/crop_audit/`); forensic archive `results_1_audit.md` (F8–F11); model of record `bidirectional_model/checkpoints/phase6_structured/best_val_nll.pt`.