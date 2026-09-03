> **ARCHIVED 2026-09-02** — superseded; kept for the record, NOT a live document. Current state: [`v2/README.md`](../README.md) · decisions: [`v2/DECISIONS.md`](../DECISIONS.md) · results: [`v2/RESULTS.md`](../RESULTS.md).

# WS-F readiness — audit findings + build plan

Synthesized from the five family audits (core s05–s10, rigor suite, validation/assembly/stats, WS1/WS2 probes, interpretation/VLM, new-code inventory). Scope: everything required before the v2 (7b_v2 / aim_v2 / vjepa2_v2, N≈13.8M, M1→M2→M3 ladder) campaign can launch. Constants used throughout: v2 trio tags `native4096 / native4096 / native1664` (7b_v2 and aim_v2 **share the tag string** — disambiguate by VARIANT everywhere, never by tag); vith16plus has **no** v2 counterpart; the v1 rowmap `outputs/cross_variant_alignment.parquet` must **never** touch v2 rows; `crop_version ∈ {0,2}` (seq→0, reprojected→2, never assert `==2`); AIM's G6/consensus evidence is **one-directional** (falsifier only).

---

## 1. Blockers (crash or silent corruption of a v2 run) — ranked

Ranked by: (a) blocks everything downstream, (b) silent corruption of results/registered artifacts, (c) hard crash.

**B1 — `build_corrected_manifest.py` does not exist** (referenced by `config.py:57`, delegated to by `s01_manifest.py:64-89`, which hard-fails on v2 stems).
No v2 variant can produce a manifest; every gate scorer, dedup pass, sidecar, and pipeline step has no substrate.
*Fix:* Build per PROGRAM_SPEC §5 + D16: consume reshard/reproject tar `meta.json`, emit per-variant manifests (primary key `image_uid`; row order pinned == extraction order; columns `image_id`, `image_uid`, `source`, `pano_id`, `source_dataset`, `is_ugc`, `suffix`, `capture_date`, `embedding_norm`/`is_zero_vector`, `norm_easting`/`norm_northing`, `lv95_*`, `camera_type`, `crop_version`, `license`, `fov`, `global_index`=arange(N)); run the `{0,2}` crop_version assertion (seq→0, reprojected→2, NO row ==1); store the spatial-block split; and write the v2 alignment-attestation marker (`META_ALIGNMENT_REPAIRED.marker` or v2 equivalent) into each `outputs_v2_*` dir after image_uid-keyed re-join validation of meta + geodata/LABES sidecars. **Schema decision made now:** keep v1 column names (`source`, `pano_id`, `image_id`) alongside the new v2 columns — cheapest for the ~10 readers that hardcode them. Never set `S01_ALLOW_V2_STEMS`.

**B2 — REDUCTION_TAG default silently runs the canonical grid on pca256** — `config.py:391-392` (+ `leiden_parallel.py:54` computes ACTIVE_TAG once at import).
A driver that forgets `export REDUCTION_TAG=native4096/native1664` runs the ENTIRE canonical s04→s10 on the demoted PCA baseline.
*Fix:* Guard in `config.active_reduction_tag()`: when `VARIANT.endswith('_v2')` and REDUCTION_TAG unset, raise (or default to `f"native{EMBEDDING_DIM}"`). Driver still exports it on every invocation (inherited by the s09 GPU-MST subprocess).

**B3 — M-ladder checkpoint staleness: every checkpoint in s05–s10, the rigor family, and s15–s20 is bare existence-based** — `s05_graph.py:189`, `s06_leiden.py:86+211`, `leiden_parallel.py:197+541`, `s08_medoids.py:138`, `s09_hdbscan_aux.py:214+234+284+345`, `s09b:118`, `s10:152`, `s03b:108-116`; `s09c:244-252,287-292,337-339`, `s07i:69-75`, `s07m:187-190`, `s07k:318-335`, `s07g:536-543`; `s15:287`, `s16:53`, `s17:41`, `s18:70`, `s19:133`, `s19x:73`, s20 per-component. Nothing calls `config.check_input_fingerprint` (only s02/s03/s04 do).
M1→M2 swaps fov72 embeddings at the **same N, same tag, same filenames** — every artifact silently reuses M1 state, and merge-by-key files (`graph_stats.csv`, `cluster_labels_leiden.parquet`) silently **mix milestones in one file**. No shape check saves you.
*Fix:* Per-milestone isolation, one of: (a) per-milestone OUTPUT_DIR (extend `_VARIANT_CONFIG` or an env override analogous to SYNTH_OUT — **preferred**), or (b) orchestrator archive+delete of the full downstream artifact set between milestones (deletion lists in §4, Phase M). Longer-term: wire `pt_set_fingerprint` into s05/s06/s09/s09c/MST-meta/s07m/s07k caches.

**B4 — s05 k=200 graph build OOMs at 13.8M on 125 GB** — `s05_graph.py:210-234` (also 199-201, 161).
~2.24B undirected / 4.47B stored nnz; `directed.maximum(directed.T)` + int64-upcast temporaries peak ≈120 GB, plus `astype` copies push past 125 GB. Blocks the k-perturbation Leiden axis and (via s04 arrays) s07i.
*Fix (before launch):* Rewrite symmetric-union to stream per-row-chunk from the kNN arrays (accumulate reverse edges via a chunked transpose pass), never materializing directed + transpose + result concurrently; or prune weak directed edges before symmetrization at k=200; or compute SNN on the directed edge set via the existing `_numba_snn_jaccard_masked`. Also fix the silently-upcast int32 `indices` prealloc at line 161.

**B5 — no v2 cross-variant rowmap; the only builder is v1-hardcoded** — `scripts/one_off/build_cross_variant_rowmap.py:18-20,63-70,139` (hub=vith16plus, which has no v2 counterpart).
s07e, s07l, s22 pairs, the G5(e) bridge, persistence atlas, and mode-sample translation are all blocked.
*Fix:* New `build_cross_variant_rowmap_v2.py` (see MUST-BUILD M2): exact image_uid key join across the three v2 manifests, hub=7b_v2, all rows confident-by-construction, hard-fail on any uid missing from a peer; emit `outputs_v2_7b/cross_variant_alignment.parquet`; consumers use `CROSS_VARIANT_ALIGNMENT` env.

**B6 — s07e F8-repeat: hardcoded vith hub + silent positional fallback** — `s07e_cross_method_consensus.py:119-159, 163-172`.
(a) hub column `image_id_vith16plus` hardcoded → KeyError/never-identity on v2 maps; (b) with `CROSS_VARIANT_ALIGNMENT` unset it silently falls back to positional joins — in v2 all three manifests have the **same N**, so a full-coverage scrambled cross-backbone comparison (the exact pre-F8 ~13× understatement class).
*Fix:* Parameterize the hub (read from parquet metadata or detect the `image_uid`/`image_id_<hub>` column); hard guard: `VARIANT.endswith('_v2')` + cross-variant labeling + no alignment set ⇒ **raise**, never positional. Or re-key `_variant_image_ids` on `image_uid` directly.

**B7 — s07f F8-repeat: positional cross-variant ARI feeds the config scoreboard** — `s07f_config_benchmark.py:170-183`.
Same-N v2 variants pass the length-mismatch skip → `mean_ari_to_others` becomes a scrambled cross-backbone ARI.
*Fix:* Restrict `mean_ari_to_others` pairs to SAME-variant configs (cross-variant belongs to s07e via the rowmap), or translate through the v2 alignment before subsampling; at minimum raise/skip cross-variant pairs under `*_v2`.

**B8 — G6 is unscorable: scene-dedup machinery absent + s07g has no subset support** — repo-wide (no phash anywhere; `reshard_sequence_v2.py:154,393` explicitly declines it); `s07g_clusterability.py` (whole step, full-corpus only; its tol=0.05 mask is neighbor-level, NOT D5 dedup). Per PREREGISTRATION.md:170 an unscorable gate = prereg-process FAIL.
*Fix:* Build M3 (phash sidecar + dedup selector + population subset exporter, see MUST-BUILD); run deduped populations through the certified subset-injection route (`_run_seqprobe_s07g.sh` pattern: subset memmap → real s04 → s05/s06 REFERENCE_ONLY=1 → s07i → s07g). Note the certified s07g invocation is NOT the argparse default: must pass `--gap-nulls 12 --gap-null manifold --gap-readout modes --gap-ensemble-verdict` (defaults at s07g:784-806 are retired descriptors), and s07g's V2 gap needs the ref Leiden labels (s07g:269-274) — without s06 the modes readout silently returns None.

**B9 — G1–G5 gate scorer does not exist as code** — `graph_pipeline/outputs/crop_audit/` has o2 outputs only, the script is gone; the G2 transfer-route axis refit (per-axis linear scorers, corr ≥0.999 hard gate; raw projectors npz explicitly disqualified) and G3 Hungarian matcher are uncoded; the committed `confirmatory_holdout_r6.json` has **no consumer** anywhere.
*Fix:* Build M4 (`graph_pipeline/v2_gates/score_gates.py` + holdout module + transfer scorer + D15 decision-table emitter). Validate the rebuilt o2 logic by reproducing the committed v1 numbers (o2_source_purity_table.csv, AMI 0.3407) from v1 inputs first.

**B10 — o3b paired-arm mode absent (G7 primary prediction)** — `o3b_id_protocol.py` has no A0↔A1 cross-generation paired ΔID (same panos, v1 vs corrected v2 embeddings) and no Arm-2 fov90→fov72 selector.
*Fix:* Build the `--paired` companion (MUST-BUILD M5): resolve pairs via the image_uid/(source, sample_key) bridge, same thinning protocol both sides, paired Δ; reuse for Arm 2.

**B11 — interrogation Tier-1 modules absent** — only `interrogation/io.py` exists; `cav.py`, `leace.py`, `curvature.py`, `hubness.py` uncoded, and the D15 G1/G4/G5-FAIL action row depends on LEACE.
*Fix:* Build M6 per INTERROGATION_METHODS.md specs (details in MUST-BUILD). Bake in scale guards: int64 edge indices (k=200 @13.8M = 2.76G > 2³¹), ~113 GB disk for the erased mmap.

**B12 — no WS-F orchestrator exists** — no `_run_wsf*`/`run_v2*` anywhere; `run_pipeline.py` is 16 of ~40 steps; without one strict-sequential driver the launch reproduces F9 (parallel lanes, lying markers).
*Fix:* Build M7 per §4 below.

**B13 — s14 terminal master-parquet merge can silently corrupt positional alignment** — `s14_final_assembly.py:209`: `merge(on='image_id')` with no validate; image_id is known non-unique across providers. F8 class at the terminal step, poisoning every downstream consumer.
*Fix:* Merge on `image_uid` with `validate='1:1'` and assert `len(df)` unchanged (raise otherwise).

**B14 — s11c collapses all M3 expansion frames into ONE "location"** — `s11c_location_weighted.py:45-55` + `config.py:588`: sources not in `LOC_STREET_SOURCES=("mapillary_sequence",)` take the pano branch; NaN pano_id → fillna("") → factorize maps ~6.6M expansion rows to a single location id, destroying location_count/redundancy/coherence.
*Fix:* Add the v2 expansion source value to `LOC_STREET_SOURCES`; make `location_ids` defensive (missing/empty pano_id → grid cell regardless of source); assert no single location id exceeds ~1% of rows.

**B15 — s22 crashes/corrupts on v2** — `s22_bootstrap_ci.py:47` NATIVE_TAG hardcodes the v1 trio (KeyError on `7b_v2`); `:48-49` HUB_OUT + ALIGNMENT_PATH pin the v1 outputs dir and the **forbidden** v1 rowmap; ignores `CROSS_VARIANT_ALIGNMENT`.
*Fix:* Derive tag per variant from config (`_VARIANT_CONFIG` embedding_dim / `--tag` override); honor `CROSS_VARIANT_ALIGNMENT`; refuse the v1 file under `*_v2`; route pair outputs to `outputs_v2_7b/stats_ext`.

**B16 — s21 issues v1 statements and writes into v1 state** — `s21_equivalence_mde.py:42-44,146`: VARIANT_DIRS/NATIVE_DIM v1-hardcoded, `_harvest_real()` reads v1 s07g/s07k artifacts, out_dir = v1 `outputs/stats_ext`.
*Fix:* Generation-scope the maps via `config.all_variant_output_dirs()` + per-variant dims; harvest `outputs_v2_*` (prefer the D5 deduped s07g reports once they exist); write to the v2 hub dir; carry the AIM one-directional caveat in `_statement()` text.

**B17 — NUISANCE_FIELDS misses every registered v2 nuisance** — `config.py:607` lacks `camera_type` (fisheye amendment), `crop_version`, `license`, binned `fov` (§3 registration). s11b reads this list, so the registered battery silently doesn't run — and s11b (`s11b:63-65`) silently skips missing columns anyway.
*Fix:* Extend NUISANCE_FIELDS (v2-conditional list ok; fov BINNED before categorical enrichment; check heading/O6 register); make s11b hard-fail on any missing registered column when `VARIANT.endswith('_v2')`. Log a PREREG_AMENDMENTS entry (s24's factor list is registered).

**B18 — `_run_stats_extension.sh` cannot run v2** — `:36,50,56-58,60` v1 TAGS/loop/pairs (all pairs involve vith16plus); `:29` gates on the generation-unscoped `FINISH_ALL_DONE.marker` already on disk from v1 (would open instantly).
*Fix:* New v2 stats driver: variants 7b_v2/aim_v2/vjepa2_v2; pairs 7b_v2×aim_v2, 7b_v2×vjepa2_v2, aim_v2×vjepa2_v2 (AIM lines labeled one-directional control); gate on v2 **artifacts** in `outputs_v2_*` (ref Leiden seeds 0+1, s07g/s07k reports, stl sidecar), never the BASE_DIR marker.

**B19 — WS1 family dies or silently skips on v2** — `s15_localizability.py:292`, `s16:56-58`, `s17:44-46`, `s20:570-572` hard-gate on the v1-only `META_ALIGNMENT_REPAIRED.marker` (SystemExit); `_run_ws12_after_vjepa.sh:40` hardcodes the v1 trio, `:33` gates on the already-present v1 `VJEPA2_CHAIN_DONE.marker`, `:86` writes an unscoped done-marker.
*Fix:* Generation-scope the gate: `*_v2` variants accept the v2 attestation written by build_corrected_manifest (B1); new v2 WS1 driver with the v2 trio, artifact gates, variant-scoped markers.

**B20 — s20/s12 image_id STL join mis-assigns TYP_NR silently** — `s20_stl_concordance.py:191-199` + `s12_external.py:196-217`: `drop_duplicates('image_id')` + left-merge on a known-colliding key.
*Fix:* Key the STL sidecar and joins on `image_uid` (s12 and s20 change together), or join positionally on global_index within-variant; assert key uniqueness before drop_duplicates.

**B21 — interpretation family wholesale v1-hardcoded: silent v1 reuse, silent 7.2M-prefix truncation, AND destructive overwrite of registered v1 artifacts.** None of these import config:
- `make_axis_atlas.py:28-35,62-81,247,303` — v1 trio dirs, v1 rowmap join, v1 Leiden path, generation-less `global_index_7b` keys; would overwrite the registered `outputs/axis_atlas`.
- `s_axes_extra.py:31-34` and `s_archetypes.py:51-54` — `N_ROWS, DIM = 7_215_142, 4096`: `np.memmap` prefix-reads the first 7.2M of a 13.8M file **silently** (~48% corpus drop); overwrite v1 `axes_extra`/`archetypes`.
- `build_archetype_samples.py:57-78` — every input path v1 (incl. the rowmap and `neighbors_k100_native1280`).
- `qc_archetype_images.py:55-79` — v1 paths + hardcoded N/D; overwrites v1 qc artifacts.
- `ws3d_causal_ablation.py:78-105` — all paths v1 + hardcoded N; skip-if-artifact would **re-emit the completed v1 verdicts as v2 results**.
- `make_persistence_atlas.py:41-46,57-80,221-224` — v1 trio + rowmap + vith tier semantics.
*Fix:* Refactor the whole family to `config.OUTPUT_DIR` + `active_reduction_tag()` + `all_variant_output_dirs()`; N/dtype from `embeddings_normed_shape.json`; cross-backbone alignment = exact image_uid join; refuse to open the v1 rowmap under `*_v2`; write v2 outputs into `outputs_v2_7b/...`; the orchestrator `chmod a-w`-protects `graph_pipeline/outputs/` registered artifacts before Phase 1.

**B22 — cross-generation image-cache collision** — `extract_archetype_images.py:39-52,168-171`: jpg cache keyed by bare gid with skip-existing; v1 and v2 gids collide numerically with DIFFERENT images (the 2026-06-08 wrong-images bug class, cross-generation).
*Fix:* Fresh variant-scoped cache (`outputs_v2_7b/archetype_images`); FRAMES from v2 manifests; extend DRIVES to the v2 shard roots; verify member identity by meta.json `image_uid` (fallback coord tol); assert the phase-3 `.pt`-stem == tar-stem contract; accept `crop_version ∈ {0,2}`.

**B23 — VLM caption caches leak v1 captions into v2** — `caption_archetypes.py:53-57,432-433,492-493`: OUTDIR hardcoded; stage-A/B caches keyed by bare positional gid with skip-if-done (the samples_fingerprint guards only stage-Σ). Same class: `stage_b_patch.py:50-77` gid-keyed npz/json caches.
*Fix:* Variant-scope OUTDIR/IMG_DIR/SAMPLES so v2 caches start empty; longer-term key by image_uid; re-verify the MODELS registry before the run.

**B24 — no AIM Stage-B extractor exists** — `stage_b_patch.py:152-239`: `BACKBONES=('7b','vith16plus','vjepa2')`; AIM (causal ViT, no CLS, native 224, 16×16 tokens, mean-over-queries attention on a causal mask, readout blocks 14–19 per D17) has no extraction path; projector npz key names won't match v2 atlas variant names.
*Fix:* Build the AIM extractor honoring the D17 pinned protocol; parameterize BACKBONES from the v2 trio; add an aim selftest leg.

**B25 — `_run_vlm_refresh.sh` would run the forbidden identity/name-port stage and overwrite the v1 atlas** — `:31-35,203-238`: all gates on v1 artifacts; `check_axis_identity.py` defaults (`:33,117-118`) false-green against v1 paths inside a v2 log and would port v1 names.
*Fix:* v2 clone of the driver minus the identity/name-port stage, all paths from the v2 OUTPUT_DIR; guard check_axis_identity to refuse under `*_v2` without explicit `--old/--new`. **Never port v1 axis names, pole_terms, or ws3d verdicts forward.**

---

## 2. Majors (wrong results / missing required machinery)

### Core pipeline
- **`config.py:208` + `leiden_parallel.py:41-50` + `s06_leiden.py:51-55` — prune-threshold inconsistency at v2 scale.** At 13.8M the reference k=100 graph (~1.11B upper-tri) crosses PRUNE_EDGE_THRESHOLD while k=50 doesn't → reference clustering silently pruned, k-stability confounded. *Fix:* pre-register `PRUNE_ALWAYS=True` for all v2 runs (uniform Jaccard≥0.08); fix the s06 phase-2 fallback's hardcoded 800M/0.08 to call `_should_prune`/config constants.
- **`run_pipeline.py:25-42` + `leiden_parallel.py:566-569` + `s07b:131-141` — missing k-graphs are silently swallowed.** run_pipeline builds only k=100; leiden_parallel WARNs-and-skips k∈{50,200}; s07b scores k_stability **0.0** from an empty list. *Fix:* driver runs s05 three times (`--k 100` all types; `--k 50/--k 200 --graph-types snn_jaccard`) and artifact-gates on all six graph files; patch s07b to emit NaN + s07 to warn loudly on a zero-run axis.
- **`leiden_parallel.py:25-31` — env routing.** baukultur_vpr has no RAPIDS → silent multi-day CPU Leiden (and RUN_TIMEOUT_MIN=720 may kill legit runs). *Fix:* driver env-split: s02–s05 baukultur_vpr; `--only 6` rapids_umap; s07–s14 baukultur_vpr. s09 stays in baukultur_vpr (self-launches the rapids_umap MST subprocess).
- **`s09_gpu_mst.py:69-103` — MST VRAM/UVM at 13.8M** ≈45–60 GB device vs 32 GB VRAM + 50–60 GB host. *Fix:* schedule s09 as the ONLY GPU job; budget hours per ms tier; do NOT drop HDBSCAN_KNN_K to 50 without a prereg amendment; consider chunked host edge-array build.
- **`s09b_aux_comparators.py:99-109,136-143` — FINCH level-2 GPU faiss OOM (~52 GB flat index) halts the whole pipeline** via run_pipeline.py:82-88 (the 60 GB budget guard checks host RAM, the wrong resource). *Fix:* useFloat16 GpuClonerOptions / chunked-CPU-index queries; run s09b as a tolerated-failure lane or after s10–s14.
- **`s10_umap_viz.py:121-129` — hardcoded PCA input** (crashes on raw-only v2 runs, or silently embeds a different space than the labels). *Fix:* `config.load_reduced(config.active_reduction_tag())` with per-sample fp32 cast (s08 pattern).
- **Manifest schema contract unenforced** (`s06:139-140`, `s08:142-143+221`, `s09:192`, `s09b:160`, `s10:132+145` need `image_id`, `norm_easting/northing` positionally aligned; outputs carry only image_id, not image_uid). *Fix:* pin in the B1 manifest spec; patch these steps to carry `image_uid` through outputs.
- **`s05_graph.py:266,273-311` — all four k=100 graphs resident (~66 GB) + full-array permutation for stats sampling.** *Fix:* stats-then-del per graph; `randint` sampling instead of `choice(replace=False)`.
- **`run_pipeline.py:25-42` — v2 must never `--start 1`;** driver runs build_corrected_manifest then `--start 2 --end 14`, then the B1 finish explicitly.

### Rigor suite
- **`s07l_geometry_concordance.py:362-375` — live v1 correctness bug: twin_mask reads cosine inner products as distances** → twin_fraction=0.0 in both existing v1 reports; "twin-free" kNN-Jaccard numbers are unmasked raw means. *Fix:* convert IP→distance (`d=sqrt(max(0,2-2S))`), detect self via S≥0.999, twins via first non-self d≤0.05 (matching s07j); re-run v1 pairs if quoting twin-free numbers; certify in the battery.
- **`rigor.py:249-299` via `s07e:374-377` — dense contingency vs singleton-heavy labelings ≈37 GB/labeling at full N.** *Fix:* cap the per-method Jaccard loop (`--per-cluster ~2000`; co-association stays full-N) or make best_match_jaccard sparse.
- **`s07i:51-88,151-156` + `s09_gpu_mst:68-82` — k=200 H0 impossible at 13.8M** (2.76B directed edges > int32 in cuGraph; CPU fallback guard raises). *Fix:* pin `s07i --k 100` at M3, document as max feasible scale.
- **s07e AMI pooling contaminates the headline with AIM** (`s07e:360,397-400,419-423`): *Fix:* split the cross-backbone axis per partner variant (`__vjepa2_v2` / `__aim_v2`); AIM readings falsifier-only; print `<variant>/<tag>` everywhere.
- **v2 manifest reads** (`s07e:170`, `s09c:372`, `s07f:191,219-224`): move to image_uid keys + NUISANCE_FIELDS presence (covered by B1/B17 contract).
- **Battery re-certification REQUIRED** (`synthetic_validation.py` + B1 backlog rule): the mandated fixes touch verdict-adjacent code, and the scene-dedup G6 variant is a never-certified instrument configuration. *Fix:* re-run the battery full-scale post-edits + ADD a dedup-variant certification dataset (twins/burst-structured; verdicts must be dedup-invariant; dedup-induced false archipelago must be caught). No deduped-G6 numbers quoted before this.
- **`s07l:73-74,567-572` defaults are v1** (fails loud — every v2 invocation must pass `--variant-a/b`, `--tag-a/b`, `--alignment`).

### Validation / assembly / stats
- **Stale tag-agnostic checkpoints** — `s11_spatial.py:47-50` (bare `cluster_spatial_validation.parquet`; s13 then computes p-values for the WRONG clustering), `s13:152-154` (stale p-values into s14's REQUIRED FDR gate), s11b/s11c same class. *Fix:* tag-aware paths or cluster-count validation (the s12 pattern); orchestrator deletes/verifies-fresh before each milestone.
- **Positional joins without asserts** — `s11:54-59`, `s12b:52-55`, `s13:163-168`, `s11c:96-98` (STL fan-out), `s12:205-210` (fan-out inflates coverage past 0.99). *Fix:* assert `len(labels)==len(manifest)`, `global_index == arange(N)`, post-merge coverage ≥0.99; image_uid joins with `validate=`.
- **`s14:229` — missing s07b/s11/s13 inputs silently produce "0 candidates"** (no summary parquet, all flags False). *Fix:* orchestrator artifact-gates the terminal s14 (summary exists + ACTIVE-gates log lists not_nuisance_confounded, cross_paradigm_pass, BH-FDR); ideally add `--require-gates`.
- **`s14:39,62-67` — v1-calibrated criteria yaml + native-wildcard provenance hole.** *Fix:* v2 criteria edition recalibrated from the v2 M1 s13 null (incl. activating the two TBD gates per B3 backlog); exact-match tag check.
- **`s24_permanova.py:62-72`** — unconditional `man["source"]` indexing + registered factor list missing v2 nuisances. *Fix:* schema pin (B1) + dated prereg amendment for factors.
- **§5 holdout discipline unenforceable in this family** (s11b/s12b/s13 are full-data by construction). *Fix:* score G-gates exclusively through the WP5 masked machinery (declare these outputs engineering artifacts), or add an optional holdout-exclusion mask; decide + log before M1 scoring.
- **`stats_extension_preregistration.yaml`** — v2 amendment block required BEFORE the first v2 stats run (factors, s22 translation artifact = v2 image_uid join, scope text at N2).
- **s23 transitively blocked** (`s23:56-58` needs s18's npz, whose chain needs the marker — resolved by B1's attestation + driver ordering s17→s18 before s23).
- **s22 needs ref Leiden seeds {0,1}** per v2 backbone or the paired ceiling-minus-cross CI silently degrades.

### WS1/WS2
- **`s15:151-165` — pano_id→source_pano_id rename silently disables the registered same-pano mask.** *Fix:* accept synonyms + WARN + record which column fed the mask (moot if B1 keeps `pano_id`).
- **`s15:169-182` — no `nbrs.shape[0]==len(ex)` assert; stale s04 kNN vs new manifest = silent numba garbage** (no bounds check). Same for s20 C3 (`s20:405-414`). *Fix:* add both asserts (+ the k0 reload at s15:360).
- **`s17:57-68` — missing geodata is a warning, silently dropping two pre-registered WS1 levels.** *Fix:* order geodata enrichment before s17; make absence an error under `*_v2`; gate on len==N + columns.
- **`_run_s19x_r7.sh:25`** — never sets LANDSCAPE_VARIANT (defaults v1) and triggers a webapp refresh that would mix v1 plate data. *Fix:* explicit variant, run after s19, decouple the webapp block.
- **`ws1_preregistration.yaml:34`** — v1-calibrated `n_floor_min`/`curvature_gap_min`: decide re-calibration vs dated retain-amendment before the first real v2 s19.

### Interpretation / VLM / gates
- **`qc_archetype_images.py:92-95,326-356` — v1-specific LR seed constants (POS/NEG/GUARD parts) invalid for v2.** *Fix:* full QC re-calibration campaign: metrics+montages on v2 cache → HUMAN montage review to pick v2 seeds (json config, not code constants) → train (precision≥0.98, guard FP<2%) → score-full → annotate → HUMAN QC_APPROVED threshold pin. Pixel detectors remain valid. Add the generation assert at `annotate()` entry (`qc:447-529`).
- **`build_archetype_samples.py:233-290`** — mode-root translation only handles 7b/vith; both v2 partners silently skipped. *Fix:* generic image_uid translator partner→7b_v2.
- **`webapp/prepare_data.py:30,765,816-826`** — resid build reads v1 OUT_DIR; SIG_RESID_FACTORS schema must be asserted; register whether `crop_version` joins the factor list before the v2 plate.
- **`o2b_spatial_null.py:30-37,155-158`** — v1-pinned manifest/Leiden paths, POLE_N/ARCH_N as 7.2M constants, stale expansion count, no holdout mode; **plus both o2b/o3b write next to themselves, overwriting registered v1 baselines.** *Fix:* parameterize (manifest, leiden dir, N-derived constants, `--holdout exclude`), route outputs to `outputs_v2_7b/gates/`, `chmod a-w` the v1 crop_audit artifacts.
- **`o3b_id_protocol.py:25-29,38,63`** — v1 paths, pre-attrition marginal, unchecked DIM. *Fix:* thin logged parameterization changing NO protocol constant; shape-sidecar + filesize check; marginal from the realized M1 manifest; log as scoring-mechanics amendment.
- **`interrogation/io.py:83-84,114-128`** — fallback NATIVE_DIM/VARIANT_OUT lack v2 variants (blocks cross-variant interrogation, loud); marker contract needs the B1 v2 attestation. *Fix:* extend fallbacks (`7b_v2:4096, aim_v2:4096, vjepa2_v2:1664` + dirs), config-wins precedence, variant-keyed artifact names.
- **`pole_terms.py:50-55`** — v1 paths; v2 pole_terms.json must never inherit v1 `causal` fields (merge only after the v2 ws3d battery).
- **`make_persistence_atlas` tier semantics** — a low J against AIM must not demote a community; restate tiers (registered) before quoting.
- **`_run_ws3d.sh:33-41`** — env routing correct (preserve it) but gates hardcode `outputs/ws3d`; clone with variant paths.

Minor/info items (do during the same touches): s07 report header prints REF_PCA (`s07_stability.py:34`); leiden meta lacks `variant` field; s05 reference_only builds all 4 graph types; s09 contingency uses HDBSCAN k as Leiden k (`s09:115-137,332` — compare vs REF_K); s09 whole-step skip on the pointwise parquet; leiden_parallel dead upper-tri converter (wire it — it halves the CPU-path peak); s03b default input foot-gun (off the v2 critical path — don't schedule, or `--precomputed-knn`); s05 unused checkpoint_dir; 500M-nnz CC-stats skip now hits mutual graphs (document); s15 hardcoded k tuple → `config.KNN_K_VALUES`; per-image parquets gain image_uid passthrough; s18 report not tag-suffixed; s19 dead `var_G` line; s20 stale int32 comment; s14 method-text templates; docstring "7.2M" sweep; exclude from v2: `check_axis_identity`, `candidate_correspondence`, `s_archetypes_ksweep` (keep K=48), distortion re-run.

---

## 3. MUST-BUILD inventory

**M1 — `build_corrected_manifest.py` (+ provenance auditor + attestation writer)** — scripts/archive_ingestion/.
*Inputs:* reshard/reproject/expansion tar meta.json payloads, `v2_reconcile.py` PASS. *Outputs:* per-variant `outputs_v2_*/manifest.parquet` (schema per B1; row order == extraction order), spatial-block split column, `{0,2}` crop_version audit report, per-dir v2 attestation marker after image_uid-keyed sidecar validation. *CLI:* `--variant`, `--audit-only`, `--write-marker`. Note `v2_reconcile.py` does NOT check crop_version — the audit lives here. **Effort: L (3–5 d). Blocks everything.**

**M2 — `build_cross_variant_rowmap_v2.py`** — scripts/one_off/.
Exact image_uid inner join across the three v2 manifests, hub=7b_v2; columns `image_id_7b_v2|image_id_aim_v2|image_id_vjepa2_v2|image_uid|confident` (confident-by-construction; hard-fail on any uid missing from a peer — that is a real extraction gap); int64 indices. *Output:* `outputs_v2_7b/cross_variant_alignment.parquet`, consumed via `CROSS_VARIANT_ALIGNMENT`. **Effort: S (0.5–1 d).**

**M3 — phash sidecar + scene-dedup selector + population subset exporter** (new module, e.g. `graph_pipeline/v2_dedup/`).
(1) 64-bit perceptual hash per v2 crop — at crop/reshard write time or a retrofit streaming pass over the corrected tars (~13.8M jpgs, CPU-parallel, 1–2 d at 24 cores); manifest sidecar keyed by image_uid. (2) Deterministic selector: group by (pano_id-or-phash-bucket, 10 m LV95 cell), keep lowest image_uid (mirror o3b `thinned_indices`); emits row-index npy per population. (3) Subset exporter: materializes deduped/population rowsets as s02-contract memmap+manifest in isolated dirs (generalize `_run_seqprobe_s07g.sh`'s SYNTH_OUT injection to the five registered G6 populations × {full, deduped} × dev-partition). **Effort: M (3–4 d + compute). Blocks G6.**

**M4 — G1–G5 gate scorer + decision layer** — `graph_pipeline/v2_gates/score_gates.py` (+ `holdout.py`, `transfer_axes.py`, committed, seeded).
*Inputs:* realized M1 manifest, v2 Leiden labels/axis scores/archetype mixtures from outputs_v2_7b, `confirmatory_holdout_r6.json`, v1 registered artifacts (read-only). *Components:* v1 baselines RECOMPUTED at the M1 footprint (bing removed, marginal renormalized); M1 marginal re-derived from the realized manifest at scoring time; per-structure dom_frac/dom_lift/TVD + 0.60 lock rule; per-family locked-count fractions (G1/G4/G5); AMI(community, source); G5e descriptive AMI(v1_comm, v2_comm) on the M1∩v1 intersection via the image_uid↔(source, sample_key, image_type) bridge with fan-out repetition; one-table multiplicity publication; **G2 transfer route**: per-axis ridge/OLS refit on v1 mmap vs registered axis_scores, HARD-FAIL any axis under corr 0.999, persist fitted scorers (npz + fingerprint), apply to the v2 mmap (streamed matmul); **G3** Hungarian max-|score-corr| matcher on shared rows; **holdout module**: r6/r7 cell lists → dev/holdout/buffer masks (h3 uint64-vs-str pitfall!), consumed by every gate computation; **D15 decision-table emitter** with the machine-enforced HALT row. *CLI:* `--holdout exclude|confirmatory`, `--milestone M1|M3`, `--gate G1..G5|all`. *Validation:* reproduce the committed v1 o2 numbers (AMI 0.3407) from v1 inputs before trusting on M1. **Effort: L (5–8 d). Blocks gate scoring.**

**M5 — o3b paired-arm extension** — `o3b_paired_arms.py` or `--paired` mode.
A0↔A1 pairs via the identity bridge, same thinning/dedup protocol both sides, LB-ID each side + paired Δ; Arm-2 fov90→fov72 selector from the v2 manifest fov/variant field. Plus the thin o3b/o2b parameterization (`--outputs-dir`, `--marginal-from-manifest`, `--holdout`, N-derived POLE_N/ARCH_N, new output paths; protocol constants untouched; logged as scoring-mechanics amendments). **Effort: M (2–3 d).**

**M6 — interrogation Tier-1: `cav.py`, `leace.py`, `curvature.py`, `hubness.py`** — graph_pipeline/interrogation/, on top of the extended io.py.
Per INTERROGATION_METHODS.md: cav = ridge/logistic CAVs + TCAV random-CAV + spatial torus-shift null + spatial-block generalization + MDL selectivity + principal angles to ICA; leace = closed-form whiten+rank-r projection from class means on the registered 1M sample → `outputs/erased/native{D}_noprovider.mmap` (~113 GB disk) + re-run make_axis_atlas/s07g via REDUCTION_TAG; curvature = Forman (O(E), all backbones, **int64 edges**) + Ollivier-via-POT on a neighbor sample over the existing s04/snn graphs; hubness = N_k skewness + mutual-proximity/local-scaling clusterability rerun (int64 accumulation). **Effort: L (6–10 d). Required before any gate decision cites interrogation.**

**M7 — the WS-F orchestrator** (§4) + subsidiary v2 drivers: main sequential driver, v2 stats driver (replaces `_run_stats_extension.sh`), v2 WS1 driver (replaces `_run_ws12_after_vjepa.sh`), v2 VLM driver (replaces `_run_vlm_refresh.sh` minus identity stage), v2 ws3d driver (clone `_run_ws3d.sh`). All: systemd-run --user -p ManagedOOMPreference=avoid, absolute conda paths, `/usr/bin/grep` pinned, artifact-gated, strictly sequential, one GPU job at a time. **Effort: M–L (4–6 d incl. dry-runs).**

**M8 — s05 streaming symmetrization rewrite** (B4) + the prune/consistency fixes. **Effort: M (2–4 d incl. a k=200 validation against the v1 result at 7.2M).**

**M9 — AIM Stage-B patch extractor** (B24). **Effort: M (2–3 d incl. selftest leg).**

**M10 — battery re-certification + dedup-cert dataset** in `synthetic_validation.py` (rigor major above). **Effort: M (1–2 d code + battery compute).**

Also required, not code: v2 criteria yaml edition (B3 backlog: calibrate the two TBD gates from the v2 M1 s13 null); dated PREREG_AMENDMENTS entries (nuisance factors, PRUNE_ALWAYS, o2b/o3b scoring mechanics, s22 translation artifact, WS1 threshold decision, persistence-atlas tier restatement); the QC human gates.

---

## 4. WS-F orchestrator design

One strict-sequential driver (`systemd-run --user --unit wsf-v2 -p ManagedOOMPreference=avoid`), artifact-gated (file existence + row counts, **never markers**), absolute conda paths, `/usr/bin/grep`, OMP/BLAS caps on CPU lanes, **one GPU job at a time** on the 5090. Envs: `baukultur_vpr` (faiss/numba/hdbscan/torch), `rapids_umap` (cuGraph Leiden + GPU MST subprocess only), `vlm_gemma4` (VLM/SAM3 only). Every invocation exports `LANDSCAPE_VARIANT` + `REDUCTION_TAG` explicitly. `graph_pipeline/outputs*`(v1) is read-only: `chmod a-w` the registered v1 calibration artifacts (crop_audit jsons, axis_atlas, axes_extra, archetypes, qc, vlm_characterization, ws3d) before Phase 1. Disk: per 4096-D variant ≈113 GB mmap + ~58 GB kNN + ~120 GB transient graphs — delete graph .npz after s06 consumes them before starting the next variant. Require a quiet box for s05 (check `free -g`).

### Phase 0 — pre-flight (once per generation/milestone; CPU, baukultur_vpr)
1. `v2_reconcile.py` exits 0 (completeness proof).
2. **M1 build:** `build_corrected_manifest.py` per variant → manifests + `{0,2}` provenance audit PASS + attestation marker in each `outputs_v2_*`. Gate: marker + row-order==memmap + columns `image_id/image_uid/norm_easting/norm_northing/pano_id/source/...`.
3. **M2 build:** `build_cross_variant_rowmap_v2.py` → `outputs_v2_7b/cross_variant_alignment.parquet`. Export `CROSS_VARIANT_ALIGNMENT` for every cross-backbone step thereafter.
4. Assert `outputs_v2_*` dirs start EMPTY of s03/s04 artifacts.
5. Code-fix gate: B2 config guard, B4 s05 rewrite, s07e/s07f/s07l fixes landed; **battery re-run + dedup-cert PASSED** (M10) before any verdict-bearing phase.
6. phash sidecar + dedup selector artifacts present (M3) — may run in parallel wall-clock with Phase 1 extraction but must exist before Phase 3.

### Phase 1 — base pipeline, per variant (order: 7b_v2 → aim_v2 → vjepa2_v2; gates score on 7B)
Env per step; `export LANDSCAPE_VARIANT=<v> REDUCTION_TAG=native{4096|4096|1664}`.
1. `run_pipeline.py --start 2 --end 5` — baukultur_vpr (s04 FAISS GPU). Never `--start 1`.
2. `s05_graph.py --k 50 --graph-types snn_jaccard` and `--k 200 --graph-types snn_jaccard` — baukultur_vpr, quiet box (k=200 requires the M8 rewrite). Gate: all six graph files exist.
3. `run_pipeline.py --only 6` — **rapids_umap** (GPU cuGraph Leiden, `LEIDEN_MAX_PARALLEL=1`, `PRUNE_ALWAYS=True` pre-registered). Gate: full 13-run grid label files + meta (with `variant` field).
4. `run_pipeline.py --start 7 --end 14` — baukultur_vpr. Within: s09 self-launches the rapids_umap GPU-MST subprocess — **only GPU job**; s09b as tolerated-failure lane (or deferred after s14); s10 only after the input fix. Gate per step on artifacts.
5. Delete consumed graph .npz before the next variant.

### Phase 2 — B1 rigor finish, per variant (explicit; NOT in run_pipeline.STEPS)
Order (s07i BEFORE s07g; s14 re-run terminal):
`s09c` (GPU torch, baukultur_vpr — streams at 13.8M, days-scale, budget it) → `s11b` (after NUISANCE_FIELDS extension + hard-fail-on-missing) → `s12b` (s12 already ran in Phase 1) → `s07i` (spawns rapids_umap MST; GPU-exclusive; **pin --k 100 at M3**) → `s07g` (**certified flags only:** `--gap-nulls 12 --gap-null manifold --gap-readout modes --gap-ensemble-verdict`) → `s07h` (GPU torch; no concurrent heavy CPU) → `s07e` (CPU; CROSS_VARIANT_ALIGNMENT set; per-method Jaccard loop capped; per-partner consensus axes) → `s07f` (CPU) → `s11c` (after LOC_STREET_SOURCES fix) → **s14 terminal re-run SOLO** (~50–70 GB; afterwards artifact-verify `cluster_signatures_summary.parquet` + ACTIVE-gates log lists not_nuisance_confounded, cross_paradigm_pass, BH-FDR).
Then: `s07j` → `s07k` (strictly after s07j), `s07m`, and `s07l` last (CPU; explicit `--variant-a/b --tag-a/b --alignment`; pairs: 7b_v2↔vjepa2_v2 headline, 7b_v2↔aim_v2 falsifier-only, within-model ceilings).

### Phase 3 — G6 population/dedup runs (after M3; serialized; GPU for kNN)
For each population {M1-pooled, within-corrected-google, within-corrected-apple, within-seq; at M3 + within-expansion} × {full, scene-deduped} × dev-partition-only (holdout r6 cells + r7 buffer excluded until the logged freeze): subset exporter → isolated SYNTH_OUT-style dir → real `s04` → `s05`/`s06` REFERENCE_ONLY=1 → `s07i` → `s07g` (certified flags). Budget: hours per population (s04 on ~5–7M×4096). AIM populations recorded one-directional.

### Phase 4 — gate scoring at M1 (**before ANY M3 expansion merge** — D1/D15)
1. o2b re-run (parameterized: M1 manifest, v2 Leiden dir, seed 0, N-derived constants, `--holdout exclude`, output → `outputs_v2_7b/gates/`).
2. `score_gates.py` G1–G5 on the dev partition (holdout module).
3. o3b re-run (parameterized) + A0/A1 paired arm + Arm-2 fov ΔID (G7).
4. G6 verdict from the Phase-3 deduped s07g/H0 runs.
5. Emit the D15 decision table. **Machine-enforced HALT:** any of G1/G4/G5 FAIL ⇒ stop all interpretation stages (Phase 6 onward); run only the §3 attribution probes (matched-FOV seq probe, M1-vs-M2, LEACE erasure). Any unscorable gate = hard FAIL + logged amendment, never a skip. After the freeze commit: one confirmatory full-data pass, publish dev-vs-full deltas. Program GO gate before the M3 merge and before promoting v2 to corpus of record.
Interrogation Tier-1 (M6) runs after the M1 canonical clustering exists and **before** any gate decision cites its outputs; LEACE re-runs ride REDUCTION_TAG.

### Phase 5 — stats extension (new v2 driver; all CPU; gate on v2 artifacts, never FINISH_ALL_DONE.marker)
Prereq: ref Leiden seeds {0,1} per backbone. Per backbone: `s23` (needs s17→s18 done first — see Phase 6 ordering, or run s17/s18 before) → `s24` → `s22 --within`; then `s22` pairs 7b_v2×aim_v2, 7b_v2×vjepa2_v2, aim_v2×vjepa2_v2 (CROSS_VARIANT_ALIGNMENT = v2 rowmap); `s21` last, after s07g/s07k reports exist for all three (prefer deduped-variant s07g reports for the G6-facing statement). AIM lines labeled one-directional; every table `<variant>/<tag>`.

### Phase 6 — WS1/WS2, per variant (fixed variant order for the opportunistic cross-backbone Spearman)
Prereqs per dir: attestation marker (v2-scoped gate fix), geodata_enriched (v2, image_uid-keyed, before s17), stl_point_validation (v2), ref Leiden labels, s04 arrays.
Order: `s15` → `s16` (CPU, niced; 15–16 GB transients — no concurrent heavy lanes) → `s17` → `s18` (CPU) → `s19` (**GPU-ONLY**: `S19_DEVICE=cuda`, raises on CPU; only GPU job) → `s20` (CPU). `s19x` optional, after s19, with LANDSCAPE_VARIANT explicit, webapp refresh decoupled. Prereg threshold decision (recalibrate vs retain-amendment) logged before the first real s19.

### Phase 7 — interpretation + VLM (7b_v2 anchor; only after Phase 4 GO)
Prereqs: v2 geodata/LABES/STL sidecars in outputs_v2_7b with row-count==N asserts; all family refactors (B21–B25) landed.
1. `make_axis_atlas` (CPU, hours, IO-bound over two 113 GB mmaps; niced). **Never** run check_axis_identity/name-port — v2 axes named fresh.
2. `s_axes_extra` fit (CPU) + `--score-full` (GPU baukultur_vpr).
3. `s_archetypes --assign-full` (GPU; K=48 kept; no K-sweep).
4. `make_persistence_atlas` (CPU; needs v2 s07e/s14/s11b/s07g; AIM tier semantics restated first).
5. Sampling+QC loop with TWO HUMAN GATES: `build_archetype_samples --no-prefilter` → `extract_archetype_images` (fresh v2 cache; .pt-stem==tar-stem asserted; meta.json image_uid identity; crop_version∈{0,2}) → qc metrics+montages → **HUMAN seed-set pick** → qc train (precision≥0.98, guard FP<2%) → score-full → annotate → **HUMAN QC_APPROVED pin** → prefiltered rebuild → extract remainder → `--finalize`.
6. `caption_archetypes` stage A+Σ (**vlm_gemma4**, one model resident, MODELS registry re-verified).
7. `stage_b_patch extract` ×3 (GPU baukultur_vpr; AIM extractor built) → regions (CPU) → `caption_archetypes --patch --no-synth` (vlm_gemma4).
8. `pole_terms` (CPU; no v1 causal inheritance).
9. ws3d (v2 driver clone): plan (CPU baukultur_vpr) → probe-concepts/localize (GPU vlm_gemma4) → embed (GPU baukultur_vpr) → stats (CPU); merge causal verdicts into v2 pole_terms.json only.
10. webapp `build_axis_scores_resid` against outputs_v2_7b (schema assert; crop_version factor decision registered first).
Excluded from v2: check_axis_identity, candidate_correspondence, s_archetypes_ksweep, distortion re-run.

### Phase M — milestone ladder (M1 → M2 → M3)
- **M1 (~7.0M):** Phases 0–5 (+ Phase 6 outputs treated as M1-scoped if run). Gates G1–G5+G7 scored here; G6 on M1 populations.
- **M2 REMOVED (fov72 deleted; fov90 is the sole FOV — milestones are M1 core + M3 expansion):** ~~the nastiest staleness case~~ — before re-scoring, either switch to the per-milestone OUTPUT_DIR mechanism or delete the FULL downstream set: `graph_*.npz, checkpoints_*snn*, leiden_*.npy(+.meta.json), cluster_labels_leiden.parquet(+_metadata.csv), stability_summary.*, cluster_confidence.parquet, cluster_medoids_res*.parquet, hdbscan_mst_*/hdbscan_sl_*/hdbscan_full_*/hdbscan_pointwise_labels.parquet(+CSVs), finch_*, umap_sample_*.parquet, graph_stats.csv, dr_*`; rigor: `softmix_*, hdbscan_mst_*_ms*, persistent_homology_*, clusterability_report*, intrinsic_dim_crosscheck_*, tooling_sensitivity_*, id_extra_*, cross_method_consensus*, cross_paradigm_support*, config_benchmark*/canonical_config.json, geometry_concordance_*`; validation: `cluster_spatial_validation, cluster_nuisance_control, cluster_location_weighted, negative_control_pvalues, stl_point_validation, external_validation_summary_*`; WS1: `localizability_*, gradient_*, ws1_*, stl_partition_sweep/geometry/knn_purity/edges/localizability_by_type/stl_concordance_report`. Then re-run the affected chain (M2 scoring = G3-M2 + o3b Arm-2 primarily).
- **M3 (13.8M expansion merge — only after the M1 GO):** full re-run (reported, not gated); s12's coverage check correctly forces the re-sjoin; s07i pinned k=100; within-expansion G6 population added; the M3 s14/atlas/WS1/VLM outputs are the deliverables of record.

---

## 5. Build assignment table (~6 disjoint work packages)

| WP | Scope / owner files (disjoint) | Deliverables | Depends on | Effort |
|----|-------------------------------|--------------|-----------|--------|
| **WP1 — v2 substrate** | `scripts/archive_ingestion/build_corrected_manifest.py` (new), provenance auditor + attestation writer, `scripts/one_off/build_cross_variant_rowmap_v2.py` (new), `graph_pipeline/v2_dedup/` (phash pass, selector, population exporter) (new) | M1, M2, M3; manifest schema pinned (v1 names + image_uid/camera_type/crop_version/license/fov); attestation markers | — (first) | L |
| **WP2 — core pipeline + config** | `s05_graph.py` (streaming symmetrization B4, stats-then-del, reference_only), `config.py` (B2 REDUCTION_TAG guard, PRUNE_ALWAYS, **NUISANCE_FIELDS + LOC_STREET_SOURCES per WP4's spec**, per-milestone OUTPUT_DIR mechanism), `s06_leiden.py` (prune consistency), `leiden_parallel.py` (meta `variant`, wire upper-tri converter), `run_pipeline.py`, `s09b` (FINCH fp16/chunked + tolerated-failure), `s10` (active-tag input), `s07_stability.py`/`s07b` (NaN k_stability, header), `s08`/`s09` (image_uid passthrough, REF_K contingency, parquet re-consolidation), `s03b` | M8; a v2-safe canonical grid; milestone isolation mechanism | WP1 schema | L |
| **WP3 — rigor suite** | `s07e` (hub + hard guard + per-partner axes + capped loop), `s07f` (cross-variant block), `s07l` (twin_mask bug + v1 re-run), `s09c`/`s07i`/`s07m`/`s07k` (fingerprints/fresh-dir), `s07g`/`s07j` (asserts, docstrings), `rigor.py` (sparse contingency optional), `synthetic_validation.py` (M10 dedup-cert dataset + full battery re-run) | F8-proof cross-backbone layer; certified battery incl. dedup variant | WP1 (rowmap), WP2 (config mechanism) | M–L |
| **WP4 — validation/assembly/stats** | `s11`, `s11b` (hard-fail nuisances), `s11c` (location_ids + STL join), `s12`, `s12b`, `s13` (tag-aware checkpoints, asserts), `s14` (B13 merge, criteria selection, --require-gates, templates), `s21`, `s22` (B15), `s23` (gate), `s24` (alias/factors), new v2 stats driver, `config/candidate_signature_criteria` v2 edition, `stats_extension_preregistration` v2 amendment | Gate-safe terminal assembly; v2 stats lane | WP1 (schema, rowmap), WP2 (config constants — spec handed to WP2 owner) | L |
| **WP5 — gates + interrogation** | `graph_pipeline/v2_gates/` (M4: score_gates, holdout, transfer_axes, D15 emitter), `o2b_spatial_null.py` + `o3b_id_protocol.py` parameterization + `o3b_paired_arms.py` (M5), `interrogation/io.py` extension + `cav.py`/`leace.py`/`curvature.py`/`hubness.py` (M6) | M4, M5, M6; v1-number reproduction validation | WP1 (manifest, holdout rows), Phase-1 clustering for LEACE re-runs | L |
| **WP6 — WS1/WS2 + interpretation/VLM** | `s15`–`s20` + `s19x` (marker gate generation-scoping, pano synonym, kNN asserts, s17 error, KNN_K_VALUES, image_uid passthrough), WS1 drivers; interpretation family config-routing refactor (`make_axis_atlas`, `s_axes_extra`, `_build_axes32`, `make_persistence_atlas` incl. AIM tier restatement, `s_archetypes`, `build_archetype_samples` + generic mode translator, `extract_archetype_images`, `qc_archetype_images` + json seed config + generation assert, `caption_archetypes`, `stage_b_patch` **+ AIM extractor (M9)**, `pole_terms`, `ws3d_causal_ablation`, `check_axis_identity` guard), v2 VLM/ws3d drivers, `webapp/prepare_data.py` resid | v2-runnable field-probe + interpretation layers; QC recal harness (human gates scheduled separately) | WP1 (schema/attestation), Phase-2 outputs to run against | L (mostly mechanical routing; AIM extractor + QC recal are the genuinely new parts) |
| **WP7 — WS-F orchestrator** (integration; owner = WP2 or a dedicated integrator) | `graph_pipeline/_run_wsf_v2.sh` (+ per-phase sub-drivers per §4), deletion lists, artifact gates, v1-artifact write-protection, HALT-rule enforcement | M7; dry-run on the synthetic variant before M1 | ALL of WP1–WP6 landing; can be scaffolded in parallel | M–L |

**Critical path:** WP1 → (WP2 ∥ WP3 ∥ WP4 ∥ WP5 ∥ WP6) → WP3's battery re-cert (gates every verdict) → WP7 dry-run → M1 launch. The single scariest classes to verify in review: the three F8-repeat surfaces (s07e positional fallback, s07f positional ARI, s14 image_id fan-out), the M2 same-N staleness (no failure mode exists — only isolation prevents it), and the silent memmap prefix-reads behind every hardcoded `7_215_142`.