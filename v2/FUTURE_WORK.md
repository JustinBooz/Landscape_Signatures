# v2 Future Work (consolidated 2026-09-02)

Qualifies: ideas that have been talked about, recorded or specced but NOT developed — no code, or code that exists only as a seed/stub with nothing run. Finished, queued, developed (built + battery) and designed-and-registered (prereg exists) items live in `v2/CAMPAIGN_STATUS.md`, not here.
Supersedes the root `future_work.md` (v1-era index) and `v2/DEFERRED_BACKLOG.md` (the 2026-07-15 v1→v2 backlog); both are archived as records, neither is an input any more.
Each item: what · why it matters · trigger/prerequisite · source. Ordering follows the user's priority stars as recorded in the sources.


## 0. Held or open as of 2026-09-15 (one line each; nothing here is developed)
- **Region names beyond verbatim terms** — user approval required (no-prompts rule); the profiles carry measured terms only.
- **Coarse-layer (F3 K 12) profiles on the enlarged caption union** — cheap re-run, not requested.
- **Lineage linking inside STL subtypes; a scale-matched validation for the coherent failure patches** (RESULTS §11 caveats).
- **Path-network extension of the spatial record** — parked 2026-09-10.
- **Rung-selection rule** — Amendment 1's chain rule stands as registered-then-superseded by persistence (Amendment 2); a stability
  criterion that is robust to single dips is an open design question.
- **Spatial stages 4–6, the field model's v2 retrain, SLFM** — designed only (sections below).

## 0b. Parked from the research-standards review of 2026-09-17 (user 13:00: "everything else: parked")

Material: `v2/review_2026-09-17/research_review_material.md` (167 verified citations; every gap with evidence, standard, recommendation, cost). None of this is needed for the seeds, the masks or the names. Costs are CPU unless stated; all CPU items can run beside the GPU work.

| area | proposed | why | cost |
|---|---|---|---|
| Regions (41 lineages) | GRF null drawn in the axes' PCA basis (cross-axis covariance); persistence bar swept {0.3…0.7} and the admission rule certified on the synthetic battery; word profiles source-stratified; a pseudo-drive key for undated Google frames; expected-false count per rung | the region tests are slightly easier to pass than registered; the 41 count is unswept | 6–10 h |
| Cross-model matches | partnered fractions normalised by the within-backbone seed ceiling at matched budget; the registered within-5-km partial correlation implemented; reporting by firing-frequency decile; the T1/T2/T3 tier table; Matryoshka-prefix (split/merge) reads; the s07l geometry battery on the cross-family pairs | the "11 % / 23 % / 73 %" fractions lack a ceiling and a co-location control | 1–2 CPU-days after the scene dictionaries cool; s07l ≈ 1 CPU-day per pair |
| Capture keys | contributor-identity badge (one Mapillary account ≈ 20 % of the corpus) with a leave-top-creator-out arm; one drive proxy across sources (Google: chained pano ids; Mapillary: provider sequence id) | confounds badged at drive level, not contributor level | 2–8 h per frame of regions |
| Dictionaries | a downstream metric (lineage recoverability from codes) beside FVU at the stopping point; subspace-level seed reproducibility reported; the 4×4 Layer-A comparison arms refit to convergence; nesting level per atom; threshold sensitivity of "seed-stable"; the random-dictionary baseline pushed through s39 and the seed matcher | reporting, plus one budget mismatch in a comparison arm | mostly CPU hours; 4×4 refit 15–25 GPU h |
| Naming | channel A re-run with a0 = n_ON (the s37c convention) and a small-ON battery arm; a name-recall (absorption) measure beside precision | the "captions cannot ground patch atoms" verdict is instrument-confounded | 1–2 GPU h + minutes |
| Typology check | a distance-buffered spatial hold-out (5 / 10 km) beside the block hold-out | autocorrelation share of the recovery | 1 h per width |
| Seeds lane (from the design panel) | native-resolution dictionary — only if the §7 trigger of `v2/native_decomposition_seeds_prereg.md` fires; mask-level object dictionary on the stored mask-pooled vectors; the SAM 3 text-verifier arm (pending the user's ruling on measured terms as queries); an AIMv2 LiT patch source as a second text-aligned witness | second inventories and a text route, each needing its own registration | 1–2 GPU-days each |

## 1. ⭐⭐⭐ SLFM — Swiss Landscape Foundation Model (terminal goal; HELD)

- **The design session itself.** Adversarial design pass + pre-registered evaluation protocol BEFORE any training; nothing (no dataloader, shard cache, smoke fit) may start until the user convenes it. Source: `v2/SLFM_SPEC.md` §5–7, memory `project_slfm`.
- **Q1–Q6 open design questions.** Scratch vs DINOv3-B init (provenance vs speed) · patch-distillation source (7B tokens vs own SSL objective) · ViT-B→L escalation gate · frozen A2 text embedder vs trained text head · corpus weighting (scene-dedup, lane balance — interacts with the registered estimand) · atlas host space (own patch tokens vs 7B; decide AFTER eval §4.6). Source: `SLFM_SPEC.md` §6.
- **Multi-teacher distillation student** (ViT-B/16, 256 px, bf16, DDP on 5090+4090) with the staged loss stack L1 embedding distillation → L2 SigLIP-style image↔location↔caption → L3 structured subspaces + source adversary → L4 optional MDN field head. Cost fact: teacher forwards are already on disk. Source: §3.
- **Data path**: corrected tars → 24-core decode → both GPUs; 256 px re-encoded shard cache (~1.5–2 TB, EXTERNAL_3/4 — storage conflict with the spatial scene asset, `SPATIAL_ANALYSIS_DESIGN_DRAFT.md` §15.1) if measured decode <600 img/s. Source: §3.
- **Pre-registered eval = the certified apparatus**: continuum must reproduce in SLFM space (archipelago reading = training-artifact alarm); s07l teacher-affinity spread (teacher-collapse alarm); zone-tree AMI / axis recovery / field concordance; bidir metric suite ≥ phase-6; source-probe AUC + capture-leakage panel; SAE-fit sanity on own patch tokens. Plus a seventh panel — G-space concordance — once the spatial leg exists. Source: §4; `SPATIAL_ANALYSIS_DESIGN_DRAFT.md` §10.
- **Geometry as tiered decode targets** in SLFM (rotation-invariant channels for all frames; full-context 360° prediction as a probe reported as the increment over a location-only baseline; escalations: flow-matching head, HEALPix decoder). Prerequisite: spatial stage 5 shared-subspace analysis. Source: `SPATIAL_ANALYSIS_DESIGN_DRAFT.md` §10.
- **Named risks to budget for**: GPU contention with clustering/SAE lanes, teacher collapse, 256-vs-518 res-mismatch artifacts, schedule vs rigor (rigor wins — stated at registration). Source: §7.

## 2. ⭐⭐ Element Atlas — prerequisites NOT started (atlas code ea00–ea06 + battery exist; registration DRAFT; runs LAST)

- **Layer-B raw-token decision.** Layer-B full-grid tokens are 21,525/200,000 rows (10.8 %), fov90+fov_capped only, and PROJECTED 256-D; the SAE design §2 specifies RAW tokens. Decide raw-streaming refit vs projected reference before any patch-SAE fit. Source: `CAMPAIGN_STATUS.md` LIVE STATE "Open for the user"; `ELEMENT_ATLAS_SPEC.md` §3.
- **Patch-SAE token path.** `interrogation/sae.py` has no token data path; patch SAEs are unfitted. Prerequisite: ViT-L patch stream complete + certified, Layer-B decision above. Source: `CAMPAIGN_STATUS.md` 2026-09-02 13:00 gap inventory.
- **DINO.txt atom pass.** The delivered bridge annotates the 30 axes only; scoring SAE atoms (and later patch atoms) against DINO.txt terms is the prereg §4 scoring extension — a later step, not scheduled. Source: `v2/dinotxt_bridge_prereg.md` §4; `CAMPAIGN_STATUS.md`.
- **Spatial form channel** of the per-element record — waits for the spatial leg's stage-0 spike verdict and the stage-1 encoder-level battery (design v0.4 §2A/§8/§12, user-owned); the atlas carries only the interface until then. Source: `ELEMENT_ATLAS_SPEC.md` §3; `SPATIAL_ANALYSIS_DESIGN_DRAFT.md`.
- **Registration #1 — the cultural-geography layer set.** Register per layer: source, vintage, licence, spatial unit, join contract, null model. Absent today: Urban Portrait zones (§8.3 below), Rodewald indicator geography (municipality survey means, route A), cantonal/historical-territory layers, BLN/ISOS-class inventoried cultural landscapes, terrace/pasture inventories. Present: STL, language regions, biogeoregions. No layer may be added after results are seen. Source: `ELEMENT_ATLAS_SPEC.md` §5.
- **Registration #2 — the atlas deliverable shape** (per-element sheet, synthesis plates incl. the "unnamed structure" plate, `element_atlas.parquet`, internal/public audience split). Source: §6.
- **Registration rewrite for the reframed scope** (patch atoms, DINO.txt patch terms, spatial form channel) → `config/element_atlas_registration.yaml` REGISTERED (ea04+ refuse on DRAFT). Source: `CAMPAIGN_STATUS.md` LANE MAP; `v2/ELEMENT_ATLAS_WORKFLOW.md`.
- **Open design questions 1–6** (do not resolve casually): element granularity (atom vs A2-collapsed concept group — sets the multiplicity family); membership statistic (enrichment vs calibrated field overlap; power rule for small layers); whether patch-level within-frame localization adds geographic information beyond frame coords; ~~ONE primary signature frame (zones vs final partition)~~ — RESOLVED 2026-09-12: the FD persistent content regions (DECISIONS); VLM-language ↔ atom-language authority per claim type; public interactivity contract. Source: §7.
- **Named risks**: multiplicity explosion (atoms × layers × rungs), name→identity leakage in readers, layer vintage mismatch, seductive cartography (uncertainty rendering is a hard contract). Source: §8.

## 3. ⭐⭐ Spatial leg — beyond the running stage-0 spike (design v0.4 is DECIDED and recorded in `DECISIONS.md` §8; stages 1–6 are designed, none built)
- **Path-network extension — PARKED 2026-09-10 by user ruling** ("Forget the path network extension for now"); revisit after the national per-viewpoint record exists.

- **§15 six open decisions** (user): storage allocation (scene asset vs panorama family vs SLFM shard cache; EXTERNAL_3 reformat vs DISK_2-only with migration); K/grid/β defaults + two-role rule; heading materialization as manifest columns + Mapillary `computed_altitude` harvest; whether C4 coverage-bias audit runs in the first national pass; prereg amendments (`permanova_v2` geometry block, `NUISANCE_FIELDS`, B8 heading lane, G-space tag); sequencing authority vs the running campaign. Source: `SPATIAL_ANALYSIS_DESIGN_DRAFT.md` §15.
- **Stage 1 — certification battery** on the frozen record format (format decisions are stage-0 measurements). Source: §8, §12.
- **Stage 2 — designed pilot, 3–4 tiles** spanning Jura/Plateau/Alps/south-of-Alps, both LiDAR cycles, ≥1 seam; deliverables are measurements only (no quotable Swiss findings). Source: §12.
- **Stage 3 — national build** (7,571,599 viewpoints; spike run 1 measures 0.75 s/scene ⇒ ~1,576 GPU-h; scene asset ~1 TB; per-viewpoint persisted horizon profile ~58 GB nationally). Prerequisite: stages 0–2 + user go under the serial queue. Source: §12; `future_work.md` §2a-1.1.
- **Stage 4 — G-space instrument suite**: the certified geometry instruments run ON the geometry representation (G-raw ~18,000-D × 7.57M; K/grid trim is a measured decision, not DR). Source: §3–4.
- **Stage 5 — cross-modal concordance + disagreement programs C1–C8**: dated change field, seasonal transmittance, heading recovery as covariate (C3 — demoted by the 2026-08-27 place-based ruling), coverage-bias audit, hidden-context field, cycle-seam natural experiment, urban morphology × arch subspace, STL/LABES grounding. Source: §5–6, §11.
- **Stage 6 — interpretation, SLFM supervision spec, atlas plates** (new checkbox layers under the CH-occlusion + axis-numbering contracts). Source: §12.
- **Path-network viewpoint extension**: viewpoints at 20 m along swissTLM3D roads/tracks/trails (~7.5–12.5M) — ruled a coverage IMPROVEMENT, not a bias; needs cross-border far-field DEM (Copernicus 30 m) because the skyline is continental. Source: `future_work.md` §2a-1.1.
- **The registered first empirical question**: does the distance-DISTRIBUTION descriptor predict image content better than a clean depth map (dual criteria: SLFM decode role vs independent-modality role)? Answered by stage-0 measurand 9. Source: §12 item 9.

## 4. ⭐⭐ Patch stream — follow-ons (stream + certification + 7B fit-sample pass are registered/queued, not listed)

- ~~Region axes on the 8×8 lattice and region↔term scoring~~ — DONE 2026-09-05/06 (RESULTS §8, §8c); the follow-ons still open are the **subspace-level cross-family standing of the 8×8 axes** (the registered direction map was uninformative by construction) and, if channel B stays empty after the hygiene re-run, a **targeted caption pass over region-atom firing frames** (same design as the zone-specific-atom pass).
- **Patch-SAE co-localization as an atlas language channel** (element ↔ caption term ↔ patch term agreement). Prerequisite: §2 patch-SAE path. Source: `CAMPAIGN_STATUS.md` 2026-09-02 13:00.
- **Patch-level geographic aggregation** — whether within-frame localization (e.g. elements systematically far from the camera) carries geographic information beyond frame coords; register only if it does. Source: `ELEMENT_ATLAS_SPEC.md` §7.3.
- **7B-token vs own-SSL patch distillation** for SLFM (Q2) — the 7B fit-sample 8×8 pass has landed (Layer-A views of the 4×4 frame). Source: `SLFM_SPEC.md` §6.

## 5. Language follow-ons (Rodewald request CLOSED 2026-08-23 — the vocabulary is the 31 registered indicators + the data-driven pole terms; nothing below waits on external terms)

- **§18 naming/zone language profiles after the SAE cross-model match**: measured terms verbatim, no prompts; may COMPUTE once A4 certifies, QUOTABLE only after the caption→concept battery marker. Prerequisite: match pairs 2–3 done. Source: `CAMPAIGN_STATUS.md` LANE MAP; `v2/LEGC_DESIGN.md` A4–A8.
- **WS3b formal external-variable probing on the v2 axes/archetypes** — per-axis regression on elevation/built density/distance-to-{urban, road, water, forest}/land cover/LABES; the language-free interpretation backbone, only "previewed" in v1 atlas tables. Source: `future_work.md` WS3b; `DEFERRED_BACKLOG.md` B3.
- **Classify emergent concepts against the 31 indicators AFTER THE FACT** (direction of inference is fixed: never define→detect→map); an indicatorless concept is a finding about the vocabulary. Open sub-questions: D2 authenticity = localizability-weighted + perceived VLM reading (weighting open — ask first; blocked on v2 s15); D4 weather/light residualized out of every indicator and reported as an explicitly PARTIAL ID_09 channel. Source: memory `project_indirect_indicators_deferred`; `v2/feature_indicator_map.md` (DRAFT, not agreed).
- **WS3d insertion arm** ("add the concept") — the ablation arm was delivered in v1; insertion is unbuilt; NOT_SUPPORTED names keep the "descriptive, not causally validated" caveat. Source: `future_work.md` WS3d; `DEFERRED_BACKLOG.md` D.
- **Contrastive zero-shot scoring over the indicator vocabulary** (SigLIP-class, same archetype sets) — formerly gated on the Rodewald list; now runnable against the 31 indicators if wanted. Source: `future_work.md` WS3c.
- **Dense-feature SAE for naming (DN-CBM-style auto-naming of atoms)** — optional; largely subsumed by the dino.txt bridge + patch SAEs. Source: `future_work.md` WS3c/WS3d.
- **Human-coding study linkage**: the parallel study codes participant statements with the same 31 indicators; triangulation (image-derived vs human-coded vs proxy) becomes possible only when coded statements exist. Source: `v2/design_indicator_proxies.md` preamble.

- **Recurring environmental features beyond linear axes (2026-09-05, ordered by the user; DRAFT design note
  `v2/regional_features_design_note.md`, briefs in `v2/research_briefs/`)** — sparse-atom regional test on place
  cells with ecology indicator statistics (IndVal.g A/B, equalised phi, combinations), dictionary completeness
  audit, naming hygiene (SpLiCE centering + hub null in channel B), co-activation families/motifs, local-geometry
  field + cross-modal agreement map, patch-level element mining; stages S0–S6 await the user's approval before any
  registration; S6 (shared-dictionary / matching-pursuit SAEs, diffusion neighbourhoods) stays here until S0–S3 report.

## 6. Clustering / statistics follow-ons
- **Smoothness-preserving null for the multi-scale reading (2026-09-09; blocks the significance layer of design-note Amendment 1)** —
  the block permutation fails both ways: peak z has no power (the marginal tail is preserved), concentration gives 22.5 % false
  positives (a smooth field's own autocorrelation is destroyed). Needed: Moran spectral randomisation (Wagner & Dray 2015) or
  variogram-matched Gaussian surrogates, with concentration measured relative to a matched-smoothness reference; the battery's four
  concentration arms (planted, smooth null, spiky null, global) must pass before the significance columns return.

- **Image-level known-answer control (Controls C→A→B)** — certifies the TRANSDUCTION (images→embeddings→verdict), not just vectors: C = in-corpus tunnel/gallery island check via TLM3D `kunstbaute` (hours); A = ~100k stratified Swiss + 6 alien classes ≈148k through the battery harness, all four instruments must flip; B = provider-matched alien-fraction dose-response → image-level MDE. Open decision first: 100k base composition (dedup-by-coords, one frame per location). Best run on the v2 extraction; nothing exists as a runnable module. Source: `graph_pipeline/image_level_control_spec.md`; `future_work.md` §2b; memory `project_image_level_control`.
- **Calibrate the two inactive s14 gates** (`spatial_coherence_min`, `geodata_purity_min`) from s13 null percentiles so the terminal s14 actually constrains candidates. Source: `DEFERRED_BACKLOG.md` B3; `config/candidate_signature_criteria.yaml`.
- **Per-community local ID × s07h gate cross-tab** (high local dim + HDBSCAN-noise = quantified fragile gradient slice) and **s20 STL×scale interpretive fold-in**. Cheap, unrun on v2. Source: `DEFERRED_BACKLOG.md` B3.
- **s21 unequal-mass / anisotropic MDE extension** — the current bound covers equal-mass isotropic modes. Source: `DEFERRED_BACKLOG.md` D.
- **Representation fusion F0–F3** (7B × V-JEPA2/AIM: AJIVE gate → whitened concat → SNN-edge merge → learned tower fusion), a fourth comparison axis never crowned; F0 is the cheap go/no-go. Source: `bidirectional_model/fusion_spec.md`; `future_work.md` WS4.
- **Parked geometry items** listed in the §18/§19/§20 registers (B2, B6 σ-recal, M2(ii), alien-class control, macro-class read) — frozen under the 08-15 subquest freeze, never resumed. Source: `CAMPAIGN_STATUS.md` 2026-08-1x plan block.
- **Comparison of clustering across ontologies** (STL, Urban Portrait, …) at phase (3) and the "tests TBD — we will discuss when we get there" at phase (4) of the CORE-FIRST plan. Source: `CAMPAIGN_STATUS.md` 2026-08-01 user plan.

## 7. Bidirectional model — v2 retrain

- The retrain recipe (MDN calibration term + post-hoc σ temperature, phase-6c fold-in + eval pass, StabilityHead on) is designed: see `bidirectional_model/V2_RETRAIN_PLAN.md` (cite only; manual launch after the v2 clustering finish).
- **Not in that plan, still open**: RankHead/OrderedLatent adaptive-rank latent (needs the v2 s19 local-ID artifact + a decision that adaptive rank is a wanted deliverable); Phase D cross-backbone field benchmarks (same recipe on AIM/V-JEPA2 embeddings); Tier-C ℝ² conditional flow matching (escalation only, no code); F-1 `archregional4096` region-vs-type split of the arch subspace; nonlinear capture-source invariance (parked — linear nulling and phases 6/6b/6c failed); hyperbolic hierarchy (empirically deprioritized). Source: `DEFERRED_BACKLOG.md` B2/B3/D; memory `project_semantic_subspaces`.

## 8. Data / corpus

- **Off-road census cut**: SUPERSEDED — the take-all thinned expansion (D7, 6.65M downloaded) replaced the cut pick; census matrix survives only as a prioritization ordering (D11). No open work. Source: `v2/README.md` D7/D11; memory `project_mapillary_offroad_census`.
- **Locals-vs-tourists micro-study**: code launch-ready + selftested but DATA-GATED — the Tier-2 YFCC fetch (`fetch_grounding_data.py --only yfcc`) has never run; then analyses (a)–(d) on the 32-axis fields (relaxed mode primary, strict = Fischer-faithful sensitivity; Zurich the only Fischer-verified window). Also the Flickr 3.71M-photo tourists/locals use (metadata-only) at phase (4). Source: `v2/LOCALS_TOURISTS_STUDY.md`; `CAMPAIGN_STATUS.md` 2026-07-20 decision.
- **Indicator proxies (indirect route) — DEFERRED, revisit**: `s27_indicator_proxies` unbuilt (design: local embedding structure vs external proxies above a geography-only baseline; cell-mosaic null, n_eff, blocked CV, BH-FDR; pure-spatial-confound battery case is the real test). Group-A proxies (33/33, 4.66 GB) sit unconsumed on DISK_2. **Revisit when** any of: v2 s25/s26/s15/s16 fields exist; Leg-C probes fitted; human-coded statements arrive; the user asks about sense-of-place/social indicators. **Resume requires** user sign-off on the feature→indicator map, a PER-INDICATOR unit of analysis, and the confound-case battery. Also: reconcile `swiss_spatial_data_inventory.md` against `proxy_acquisition_report.md` §5 before resuming. Source: `v2/design_indicator_proxies.md`; `v2/indicator_derivation_plan.md`; memory `project_indirect_indicators_deferred`.
- **Urban Portrait layer** (ETH Studio Basel five-zone typology) as a second external validation layer and atlas cultural layer: extract → georeference → clip → GPKG (`build_urban_portrait_layer.py`), `s12c_urban_portrait.py` + s20-style battery, `config/urban_portrait_prereg.yaml` BEFORE any join; Gemeindetypologie 2012 as commune-exact companion; key test = Alpine Resorts vs Alpine Fallow Lands within matched STL strata. Nothing run. Source: `v2/urban_portrait_layer_memo.md`.
- **Flickr + Commons content gate at phase (4)** (`qc_archetype_images` semantic gate, off-road-weighted subset) and every gate run road-only vs +Flickr. Source: `CAMPAIGN_STATUS.md` 2026-07-20/08-01.
- **GBIF flora-teacher image download** (~66k imgs / ~10 GB; `download_flora_teacher_images.py` must be repointed to `flora.parquet`) — scheduled post-validation, not run. Source: `CAMPAIGN_STATUS.md` Post-validation §3.
- **Repeat-view routes for ID_17/ID_21** (Smapshot 6-DoF, LUBIS, Zeitreise) — change magnitude in embedding space; idea only. Source: `v2/indicator_derivation_plan.md` §1.

## 9. Webapp (FROZEN until v2 concludes; style-only e-flux restyle was the one exception)

- **Full payload rebuild from `outputs_v2_*`** via `prepare_data.py`/`prepare_extras.py`: points.bin, rasters, axis maps (30 v2 axes, not 32), zones/K-rung ladder instead of the 116 v1 communities, archetypes only if re-derived, public docs re-authored from v2 findings (no port of v1 names/numbers). Source: `v2/PROGRAM_SPEC.md` WS-F; `CLAUDE.md`.
- **Predict view → v2 checkpoint of record** (post-retrain), with the dense p(location|image) raster returned only once properly tooled; optional transition/boundary-ness layer if StabilityHead ships. Source: `V2_RETRAIN_PLAN.md`; `CLAUDE.md` webapp.
- **Deeper analytical panels never built**: adaptive/local-dimension map from v2 s19, trace-through-the-stack mode, live learned-field query (location → expected signature), clusterability evidence inline, backbone toggle through the v2 alignment. Source: `future_work.md` WS5.
- **New layers as lanes land**: local axes per zone (s34), element-atlas plates (ID-first, uncertainty-faded, CH-occluded), G-space/spatial plates (stage 6), Urban Portrait statistics (overlay only if permitted). Source: §2–3, §8.

## 10. Housekeeping

- **Data_2 100 % full** — storage decision open for the user (interacts with §3 storage allocation and the SLFM shard cache). Source: `CAMPAIGN_STATUS.md` LIVE STATE.
- **v1 purge** (delete distorted crops/embeddings/caches; archive one compressed `outputs*`; Apple raw faces into faces-only tars first) — runs ONLY after WS-F gates pass + user go. Source: `CAMPAIGN_STATUS.md` Post-validation §1.
- **swissBOUNDARIES3D acquisition** — unblocks s17 Bezirk/BFS-Nr levels and `coverage_gap.py` v2. Source: `DEFERRED_BACKLOG.md` C.
- **F7 workspace hygiene**: clean commit; decide restore/remove of deleted `coding_agent_instructions.md`, `master_ingestion.py`; dead code `var_G` (`s19_unit_geometry.py:230`), `characterize_reorg._match_relabel` placeholder. Source: `DEFERRED_BACKLOG.md` A/D.
- **Root `future_work.md` + `v2/DEFERRED_BACKLOG.md`** → archive (this file replaces them); keep `swiss_spatial_data_inventory.md` current even while §8 proxies stay deferred. Source: `future_work.md` "Indirect indicators".

- **s32 block-permutation null, size-tolerant swap (raised 2026-09-04).** The deflated null swaps only exactly-equal-size 5 km blocks; at n = 1M only 25.5 % of rows can move (RESULTS §3 caveat). Options talked about, not built: swap within size BANDS (e.g. ±10 %) with row subsampling to the smaller block; or draw equal-size blocks as in s34. Would need a registered s32 amendment + battery re-certification; the null has never been the binding gate, so this is instrument hygiene, not a result change.

### 2026-09-05 — region axes follow-ups (talked about, not developed)
- **Subspace-level 8×8 ↔ 4×4 map.** The registered direction-cosine map between the 8×8 PCA loadings and the 4×4 MCCA axes is uninformative (median |cos| 0.18): the two bases are not axis-aligned. The right comparison is principal angles between the K-dim SPANS (or canonical correlation of the score matrices on the fit frames), which would also let 8×8 axes inherit cross-family standing at subspace level.
- **8×8 single-view ceiling.** K(0.8) hit 128 on both variants; the reproducibility rule keeps passing deep into a single model's spectrum. Either extend max_k until the curve turns (cheap, minutes) or register a second criterion for the single-view frame (e.g. cross-model containment via the 4×4 four-view frame), so the reported count has a meaning beyond 'reproducible PCA'.
- **`explained_frac_topK` relative to the full trace** (currently relative to the top-max_k eigenvalues; a reporting fix).
- **Corpus-wide axis-score storage policy** (fp16 at K(0.8) needs ~630 GB): int8 with per-region scale, restricted views/variants, or a lower bar — decided per the user's ruling of 2026-09-05; whatever is chosen should become the registered §6 of the region-axis prereg.
- **s37 channel-B hygiene (2026-09-05, pipeline/Euler research brief A, awaiting the user's approval):** channel B ranks terms by the raw cosine of the mean region token vs the text vectors — no modality-gap centering, no hub-corrected null (channel C got one in bridge Amendment 3). Proposed dated amendment: subtract per-modality means (text vectors / region tokens) before cosine and rank by a per-term hub-corrected z (expected similarity over random regions). Until approved, channel-B outputs are written with `provisional: true` and the statistic named in `channel_b_meta.json`. Decoder-direction naming is valid only for ViT-L region atoms, never for 7B/AIM/V-JEPA2 CLS atoms.

- **Region-SAE fit-budget sensitivity (proposed 2026-09-06, awaiting ruling).** The registered region grid ran the streaming trainer's default 2 epochs (2,916 steps); atom-level seed reproducibility is ~14× below the CLS SAEs fitted at 45k–181k steps (RESULTS §8b). Proposed: refit the primary (32768/64) at 20 epochs for seeds 0 and 1 (~2.7 h GPU each), report FVU/dead/seed-cos against the 2-epoch fits; only if stability moves materially, re-score the corpus codes (~6 h) and re-run link (~6.5 h) as a dated amendment to `v2/region_sae_prereg.md`.

- **Selection-aware null for channel B (opened 2026-09-07).** The Amendment-2 bar compares a condition's mean centered cosine to sets of the same size drawn at RANDOM; atom/pole region sets are selected for co-activation and are far more homogeneous, so every condition clears the bar (32,762 / 32,762 atoms, median 3,606 terms each). Options to register: (a) a null over region sets matched on within-set coherence (mean pairwise cosine) rather than size only; (b) permuting term identity while holding the set fixed; (c) reporting the ranking without a significance claim (current state). Until one is registered, channel B's numbers are RANKINGS, and no "n significant terms" from it may be quoted.
