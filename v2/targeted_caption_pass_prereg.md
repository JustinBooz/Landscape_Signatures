# Targeted caption pass — zone-specific 7B atoms (registration)

**Registered 2026-09-06 18:10** (pipeline session, caption lane). **Authorised:** user ruling 2026-09-06 ~17:40
(DECISIONS §8, "all three routes", route 3: *a targeted caption pass over these atoms' firing frames with the
existing prompt-free captioners* — explicit go for new caption work on this scope; the 2026-08-25 "no new
caption campaign" ruling concerned axis labels). **Launch of the GPU stages needs the user's go to the
pipeline session** (heavy-job rule); the CPU selection ran first to size the pass.

## 1. Why

The 414 zone-specific 7B atoms (layer `zone_k48`, geo_class *zone-specific*; `s39` regional-atom test,
RESULTS §…) are **unnamed by construction**: the stratified campaign draws ~300 scenes per K=193 zone, so an atom
concentrated in one K=48 zone meets a median of 4 captioned frames (40 reach the 30-frame floor, 13 named).
Captioning their own top-firing in-zone frames gives channel A (caption-term association, `ea05`) the frames it
never had. Nothing else changes: same Ø elicitation, same families, same extractor, same test.

## 2. What is drawn (`graph_pipeline/s40_targeted_caption_select.py`)

- **Atoms:** `atom_layer_class.parquet` rows with layer `zone_k48` and geo_class `zone-specific` (414).
- **Zone(s) per atom:** its member classes in `membership.parquet` (layer `zone_k48`, member, log2 lift ≥ 0.5;
  fallback: `top_class_by_indval`).
- **Frames per atom:** `frame_units` rows whose `zone_k48` is one of those zones, ranked by the atom's selector
  activation (`fields/codes_selector.npz`), **top N = 300** (N is the one free parameter; a 150 variant is
  sized in the report).
- **Eligibility as the campaign sampler** (`config/caption_allocation_criteria.yaml`): `is_zero_vector` /
  `is_low_norm` excluded; flickr / commons only through the subset content gate; **one frame per exact-LV95
  scene** — the top-firing one (deviation from the M4 lowest-row representative, stated: the caption is joined
  to *its own* code row, so the captioned frame must be the firing frame).
- Frames already in the stratified campaign are **not re-captioned** (their captions are in the main cache).
- **Capture-sequence cap (amendment 2026-09-06 19:50, from the montage finding RESULTS §3f — 215 of the 414 atoms are
  single-drive concentrated):** at most **10 frames per (atom, capture day × camera make|model)** key, filled from the
  next keys in activation order (candidate depth 20 × N); the atom's badge (`zone_specific_capture_check.parquet`:
  sequence_concentrated / multi_sequence) is carried per atom and per frame. Day parsing per source as the check
  (ISO for apple / expansion, timestamp text for flickr / commons, epoch ms for the mapillary pano / sequence
  sources, month for google; unparseable → unknown).
- Deduplicated across atoms; `atoms` (list) and `n_atoms` recorded per frame.
- Stratification columns (`zone_k193/39/10/4`, `site_id`) recomputed exactly as `s30_caption_sample`
  (7B appearance tree, nearest variety-field site ≤ 3.5 km; −1 outside) so the consumers' match strata
  (`zone_k39`, `source`) exist for every row.

## 3. Instrument (unchanged)

- Pixels: `s30_extract_images.py` through `corpus_tars` (canonical tar, identity verified at open — audit F16).
- **Identity gate:** `s30_identity_check.py`, 200 re-embeds, PASS bar median ≥ 0.98 and min ≥ 0.90; the caption
  lanes refuse without PASS.
- Elicitation: **Ø** (image only), registered decode configs, pinned revisions, engine vLLM 0.27.1 with the
  PASS engine probes of 2026-08-14/15 (same build; probes are per (model, engine)).
- **Families:** gemma4 (12B), qwen35, molmo2 — the three single-card families. **gemma4_26b is not run** in
  this pass: it needs both cards pipeline-parallel and ran at ~0.08 captions/s in August (8 days for 56k);
  the consensus rule (`min_z_over_models_present`) tolerates an absent family. Recorded deviation.
- Terms: `legc_corpus_extract.py` (certified A5 extractor, marker-gated) into the pass's own cache.

## 4. Store contract (nothing in the stratified campaign is edited)

`v2_data/caption_campaign/targeted/regional_atoms/`: `sample.parquet`, `frames.parquet` (campaign schema +
`campaign='regional_atoms'`), `images/`, `images_manifest.parquet`, `identity_check.json`,
`captions/arm-empty_<family>.jsonl` (+ `.DONE.json`), `caption_terms_cache.parquet` (+ provenance),
`select_report.json`, `TARGETED_CAPTIONS_DONE.marker`.

**Consumer:** the `s39` `terms` step (Euler session's code) unions `frames.parquet` and
`caption_terms_cache.parquet` of this store with the main ones **when asked to** (opt-in flag; `ea05`
unchanged; the main-campaign-only run stays reproducible). Selector codes for the new frames come from the
same `codes_selector.npz` rows (`frames.parquet.row`).

## 5. What is reported

Per atom: frames achieved (of N), zones, firing frames in zone / total; per family: captions, refusals,
throughput; the identity gate result; the store sizes. Names stay **measured terms verbatim** (no prompts —
Ø discipline binds).

## 6. Cost (from the August rates on the same engine)

Per 100k frames: molmo2 ≈ 20 h, qwen35 ≈ 50 h, gemma4 ≈ 55 h (gemma4 fits the 5090 only). Real counts are
in `select_report*.json` beside the store.

Sized 2026-09-06 19:47 with the cap: **N = 300 → 70,655 frames** (121 atoms reach 300; 44 below 30 — single-drive atoms
bounded by keys × 10; 45,427 frames belong to at least one multi-sequence atom); **N = 150 → 45,870**. Lane mix 85 %
mapillary_expansion, then sequence / pano_ch / flickr / google / apple / commons.
