> **ARCHIVED 2026-09-02** — superseded; kept for the record, NOT a live document. Current state: [`v2/README.md`](../README.md) · decisions: [`v2/DECISIONS.md`](../DECISIONS.md) · results: [`v2/RESULTS.md`](../RESULTS.md).

# Pre-registration amendment DRAFTS (not yet registered)

Draft lines produced during the WP build pass, to be reviewed and (if adopted) moved into
`PREREG_AMENDMENTS.md` as numbered entries with the standard "v2 outcomes seen?" column.
The registered file is never edited directly by build agents.

- **DRAFT (WP1, 2026-07-16) — G6 scene-dedup recipe pinned (scoring mechanics, pre-outcome).**
  D5/G6 register the deduped populations as "one frame per pano per 10 m cell, deterministic via
  `image_uid` + perceptual hash" without pinning the mechanics. `graph_pipeline/v2_dedup/`
  realizes it as: stage 0a — exact-duplicate collapse on `mapillary_image_id` (the seq
  cross-pano physical key, reshard_sequence_v2 O12 contract), cell-independent; stage 0b —
  exact-duplicate collapse on an identical 64-bit pHash (recipe pinned in `v2_dedup/phash.py`:
  grayscale → 32×32 LANCZOS → DCT-II ortho → top-left 8×8 → median over the 63 AC coefficients →
  64 bits; EXACT hash equality only, no Hamming-radius bucketing); stage 1 — one frame per
  (pano_id-or-phash-bucket × 10 m LV95 cell, cell key bit-identical to `o3b_id_protocol`).
  Keep-rule everywhere: lowest `image_uid` per group (deterministic, order-independent).
  Populations emitted dev-partition-only until the holdout freeze (§5). No threshold or
  population changes; no v2 outcome existed when drafted.

- **DRAFT (WP2, 2026-07-16) — PRUNE_ALWAYS=True registered for all v2 runs (analysis
  mechanics, pre-outcome).** At N2≈13.8M the legacy memory-driven prune rule (only graphs
  above 800M upper-tri edges) would prune the REFERENCE k=100 SNN-Jaccard graph while
  leaving k=50 unpruned, confounding the pre-registered k-stability axis. All `*_v2`
  variants therefore prune EVERY graph uniformly at Jaccard ≥ 0.08
  (`config.PRUNE_ALWAYS = True` under `*_v2`; identical rule on the GPU cuGraph, CPU COO,
  and CPU upper-triangle Leiden paths, logged per run in each label's meta.json). v1
  variants keep the legacy default; no threshold or population changes; no v2 outcome
  existed when drafted.

- **DRAFT (WP2, 2026-07-16) — v2 nuisance battery fields + fov binning recipe pinned
  (scoring mechanics, pre-outcome; touches the registered s24 factor list).** Under `*_v2`,
  `config.NUISANCE_FIELDS` extends the registered v1 set with `camera_type` (fisheye
  amendment #6), `crop_version` (D16 {0,2} provenance), `license`, and `fov_binned`.
  The continuous manifest `fov` (degrees) is binned BEFORE categorical enrichment by the
  single pinned recipe `config.bin_fov()`: right-open edges (0, 45, 60, 80, 100, 180],
  labels fov_0_45 / fov_45_60 / fov_60_80 / fov_80_100 / fov_100_180, NaN/out-of-range →
  "missing" (edges bracket the measured apple capped band (median 38.95°), fov72, fov90,
  and variable native seq/expansion frames). s11b hard-fails on any missing registered
  column under `*_v2`; s24's v2 factor list adds the same fields. v1 outputs unchanged
  (v2-conditional). No v2 outcome existed when drafted.
  (process, pre-outcome).** The v2 manifests are built by
  `scripts/archive_ingestion/build_corrected_manifest.py` from the extraction `.pt` shards
  (row order == extraction order == mmap order; identity payload joined from tar `meta.json`
  by (sample_key, image_type)); the D16 `{0,2}` crop_version audit (seq/expansion→0,
  reprojected→2, none→1) is enforced there. The generation-scoped replacement for
  `META_ALIGNMENT_REPAIRED.marker` is **`V2_ALIGNMENT_ATTESTED.marker`** (written only after
  the audits + image_uid-keyed sidecar re-join validation pass); WS1 gates accept it under
  `*_v2`. The §5 dev/holdout/buffer partition is materialized as a per-row `spatial_split`
  column computed from the committed `confirmatory_holdout_r6.json` (seed 0), replicating
  `make_confirmatory_holdout.py` membership exactly (holdout r6 children at r7 count as
  buffer). Cross-variant alignment among v2 backbones is the exact image_uid join
  `outputs_v2_7b/cross_variant_alignment.parquet` (hub 7b_v2, hard-fail on any uid missing
  from a peer; `scripts/one_off/build_cross_variant_rowmap_v2.py`); the v1 rowmap remains
  forbidden on v2 rows. No gate threshold, population, or scoring frame changes.

- **DRAFT (WP4, 2026-07-16) — stats-extension v2 amendment block (scope + factors + translation
  artifact; scoring mechanics, pre-outcome).** `config/stats_extension_preregistration.yaml` needs
  a dated v2 block BEFORE the first v2 stats run (WSF_READINESS majors): (a) **scope**: the s21–s24
  battery runs per v2 backbone (7b_v2 / aim_v2 / vjepa2_v2) at N2≈13.8M (M3) / ≈7.0M (M1), outputs
  under `outputs_v2_*/stats_ext` with the cross-variant hub at `outputs_v2_7b/stats_ext`; (b)
  **s24 factors**: add a `permanova_v2` block whose factor list = the v1 list + the registered v2
  nuisances `camera_type`, `crop_version`, `license`, `fov_binned` (fov binned by the SINGLE pinned
  recipe `config.bin_fov` / `FOV_BIN_EDGES=(0,45,60,80,100,180)` — deterministic edges bracketing
  the measured apple ≈45°, fov72/fov90 reprojection modes, and variable native frames; same recipe
  as the s11b battery). `s24_permanova.py` HARD-FAILS under `*_v2` until this block exists — the v1
  factor list must never silently score a v2 corpus; (c) **s22 translation artifact**: for v2 pairs
  the registered alignment = the exact image_uid rowmap `outputs_v2_7b/cross_variant_alignment.parquet`
  (all rows confident-by-construction; `global_index_<variant>` columns used directly), env
  `CROSS_VARIANT_ALIGNMENT`; the v1 rowmap is refused in code; (d) **AIM labeling**: every s21/s22
  output involving aim_v2 carries the registered one-directional-control caveat (amendment #4) and
  cites `<variant>/<tag>` (aim_v2/native4096 vs 7b_v2/native4096 — same tag string, unrelated
  spaces); s21's equivalence claim is CARRIED by 7b_v2 + vjepa2_v2 only (AIM continuum = recorded
  non-falsification; AIM modes = claim blocked). No threshold changes; no v2 outcome existed when
  drafted.

- **DRAFT (WP4, 2026-07-16) — candidate-signature criteria v2 edition (provisional; recalibration
  owed; pre-outcome).** `config/candidate_signature_criteria_v2.yaml` is created as a CLONE of the
  v1 edition with: `generation: v2`; per-variant EXACT reference tags
  (`tag_by_variant: {7b_v2: native4096, aim_v2: native4096, vjepa2_v2: native1664}` — s14's v1
  native-wildcard tag match is closed under `*_v2`); `calibration_status:
  PROVISIONAL_V1_VALUES_PENDING_V2_M1_S13_NULL`. REGISTERED OBLIGATION: before any v2 candidate
  list is quoted, the numeric thresholds are recalibrated from the v2 M1 s13 null and the two
  perpetually-TBD gates (`spatial_coherence_min`, `geodata_purity_min`) are ACTIVATED from that
  null's percentiles (B3 backlog); the recalibration is its own dated amendment entry. s14 gains
  `--require-gates` (DEFAULT under `*_v2`): missing s07b/s11/s13-q/s11b/s07h/s09c/s12 inputs are a
  hard error, never a silent "0 candidates". No v2 outcome existed when drafted.

- **DRAFT (WP4, 2026-07-16) — s11c location-unit defensive fallback (scoring mechanics,
  pre-outcome).** The s11c "location" unit gains a defensive rule: a row with a MISSING/EMPTY
  pano_id uses its 50 m LV95 grid cell regardless of source (previously all NaN-pano rows of a
  non-street source collapsed into ONE factorized "" location — at v2 scale ~6.6M expansion rows →
  one id, destroying location_count/redundancy/coherence; WSF_READINESS B14). Integrity guard: any
  single location id holding >1% of rows raises under `*_v2`. `config.LOC_STREET_SOURCES` gains the
  v2 expansion source (WP2). Pure mechanics — no metric definition, threshold, or population
  changes; no v2 outcome existed when drafted.

- **DRAFT (WP6, 2026-07-16) — persistence-atlas tier restatement for the v2 trio (AIM
  one-directional; pre-outcome).** `make_persistence_atlas.py` tiers are RESTATED for v2:
  STRONG/MODERATE are computed over the BIDIRECTIONAL peer(s) only — in v2 that is
  `vjepa2_v2` alone (STRONG = best-match J ≥ 0.5, MODERATE ≥ 0.3 in vjepa2_v2). AIM (`aim_v2`,
  the deliberately-weaker one-directional control per D17/amendment #4) has its best-match
  partner + J REPORTED in the same table and dossiers, explicitly labeled one-directional: a
  HIGH J on AIM corroborates, a LOW J on AIM NEVER demotes a community (it is uninformative).
  v1 tier semantics (J in BOTH vith16plus and vjepa2) are unchanged and remain the registered
  behavior for v1 artifacts. Thresholds (0.5/0.3) unchanged. No v2 outcome existed when drafted.

- **DRAFT (WP6, 2026-07-16) — WS1 prereg threshold decision owed BEFORE the first real v2 s19
  (process note).** `config/ws1_preregistration.yaml` `n_floor_min` / `curvature_gap_min` were
  calibrated on the v1 corpus (7.2M, v1 density). Before the first non-smoke v2
  `s19_unit_geometry` run, ONE of the following must be logged as a dated amendment: (a)
  recalibrate the floors from the realized v2 per-unit occupancy distribution (same percentile
  rule as v1), or (b) retain the v1 values with an explicit dated retain-decision. The v2 WS1
  driver (`_run_ws12_v2.sh`) carries this note at the s19 stage; neither option is exercised in
  code yet. No v2 outcome existed when drafted.

- **DRAFT (WP6, 2026-07-16) — QC artifact-classifier seed sets are GENERATION-SCOPED
  (scoring mechanics; human-gated).** `qc_archetype_images.py`'s LR seed sets (POS/NEG/GUARD
  parts) are v1-axis-named constants and are REFUSED under `*_v2`; v2 seeds come from
  `outputs_v2_7b/qc/qc_seed_parts.json`, filled by a HUMAN montage review of the v2 image cache
  (`recalibrate` subcommand scaffolds the file and re-runs training). Unchanged and still
  binding: the pixel detectors + `qc_thresholds.json` (generation-valid), the precision ≥ 0.98
  τ rule, the recall ≥ 0.5 and guard-FP < 2% training gates, and the contract that exclusion
  happens only at sampling and only for constructed-extreme kinds. No v2 outcome existed when
  drafted.

- **DRAFT (WP6, 2026-07-16) — s20 STL join re-keyed to image_uid under v2 (scoring mechanics,
  pre-outcome; pairs with WP4's s12 change).** `s20_stl_concordance.py` joins the
  `stl_point_validation` sidecar on `image_uid` with a hard uniqueness assert whenever both the
  manifest and the sidecar carry it (the v2 contract); under `*_v2` an image_uid-less sidecar is
  a hard error (image_id collides across providers — a colliding left-merge silently mis-assigns
  TYP_NR). v1 behavior (image_id + drop_duplicates) is preserved byte-identically, with the
  duplicate count now logged. Statistics, nulls, and thresholds unchanged. No v2 outcome existed
  when drafted.

- **DRAFT (WP3, 2026-07-16) — s07l twin convention corrected: every published v1 "twin-free"
  kNN-Jaccard number is retracted pending re-run (measurement-mechanics correction,
  pre-v2-outcome).** Live v1 bug (WSF_READINESS rigor major): `s07l_geometry_concordance.py::
  twin_mask` read the s04 "distances" arrays — which store COSINE INNER PRODUCTS (descending,
  col 0 = self at S≈1) — as distances, probing self with `S == 0` and twins with `S <= 0`;
  both are impossible on the similarity scale, so `twin_fraction = 0.0` in BOTH existing v1
  geometry-concordance reports and the reported "twin-free" means are unmasked raw means.
  Corrected convention (now in code + a runnable `--selftest-twin-mask` known-answer check;
  battery certification owed with the M10 re-cert): self = S ≥ 0.999 (col-0 probe), twin =
  first non-self neighbor at d = sqrt(max(0, 2−2S)) ≤ 0.05 — matching s07j. ACTION: the v1
  pairs must be re-run before any twin-free number is quoted; until then quote only the raw
  (twin-inclusive) means, which were computed correctly. The headline v1 conclusions did not
  rest on twin-free values, but the record is corrected. No threshold/population changes; no
  v2 outcome existed when drafted.

- **DRAFT (WP3, 2026-07-16) — cross-backbone consensus reported PER PARTNER; one-directional
  (aim_v2) readings excluded from every pooled/headline number (reporting mechanics,
  pre-outcome).** `s07e_cross_method_consensus.py` now (a) detects the rowmap hub key from the
  parquet itself (`image_uid` v2 / `image_id_vith16plus` v1; v2 translation is POSITIONAL via
  `global_index_<variant>` because v2 `image_id` collides across providers), (b) HARD-RAISES
  on any *_v2 cross-variant comparison without `CROSS_VARIANT_ALIGNMENT` (same-N manifests
  make the positional fallback a full-coverage scramble — the pre-F8 class), and (c) splits
  the cross-backbone Leiden axis per partner variant (`consensus_leiden_cross_backbone__
  vjepa2_v2` / `__aim_v2`), with aim_v2 methods flagged `one_directional` in the methods
  sidecar and EXCLUDED from the comparable/headline pool and the pooled cross-backbone column
  (D17/amendment #4: falsifier only). `s07f_config_benchmark.py` correspondingly restricts
  mean_ari_to_others + nuisance/geo AMI to same-variant configs (B7). Pure
  reporting/anti-corruption mechanics; no metric definition, threshold, or population
  changes; no v2 outcome existed when drafted.

- **DRAFT (WP3, 2026-07-16) — G6 instrument invocation pinned in code (`--g6`) + subset
  provenance recorded (process, pre-outcome).** `s07g_clusterability.py` gains `--g6`, which
  PINS the battery-certified verdict flags (`--gap-nulls 12 --gap-null manifold --gap-readout
  modes --gap-ensemble-verdict`, reference density scale k=REF_K) and RAISES on any
  conflicting flag — the argparse defaults remain the retired sphere/dispersion descriptors
  (amendment #2f) and can no longer be mistaken for the verdict instrument in a G6 run.
  `--subset-dir` (env `S07G_SUBSET_DIR`) verifies the process is actually env-routed at the
  exported G6 population dataset (v2_dedup/export_subsets.py contract) and folds the subset
  provenance (parent variant, population, dedup kind) into `clusterability_report*.json`;
  an aim_v2 parent stamps the report `one_directional_control` (D17/amendment #4). No
  instrument, threshold, or population changes — the certified flags themselves are
  unchanged; no v2 outcome existed when drafted.

- **DRAFT (WP3, 2026-07-16) — M10 battery re-certification scope + the dedup-cert family
  (certification obligation, pre-outcome).** The 2026-07-16 WP3 edits touch verdict-adjacent
  code (s07g G6 plumbing, s07l twin convention, rigor.py sparse contingency paths, s07e/s07f
  cross-backbone joins, checkpoint fingerprints in s09c/s07i/s07k/s07m), so per the standing
  battery rule the FULL synthetic battery must be re-run and PASS before any v2
  verdict-bearing number is quoted. `synthetic_validation.py` additionally gains the
  **dedupcert family** (`dedupcert_continuum` / `dedupcert_blobs`, on-demand
  `--report-suffix dedupcert`): burst-structured scenes (one pano_id + one 10 m cell per
  scene) on known continuum/blob bases, with a `<name>_deduped` arm derived through the REAL
  `v2_dedup/selector.py` (registered D5 recipe) + `v2_dedup/export_subsets.py` route.
  Certification bars: the selector keeps exactly one frame per scene; the s07g+H0 verdicts
  are dedup-INVARIANT (no dedup-induced false archipelago on the continuum base; true blob
  structure survives dedup). **NO deduped-G6 number is quotable before this family passes at
  full battery scale.** The battery itself is NOT run in this pass (code + wiring only). No
  v2 outcome existed when drafted.

- **DRAFT (WP5, 2026-07-16) — o2b/o3b scoring-mechanics parameterization (pre-outcome; NO
  protocol constant changed).** `o2b_spatial_null.py` and `o3b_id_protocol.py` gained argparse
  parameterization so v2 scoring can rerun the IDENTICAL machinery on the v2 manifest/mmap:
  `--manifest/--mmap/--leiden/--out-dir`, `--dim` from the s02 shape sidecar with an exact
  filesize check (the audit's unchecked-DIM fix), `--holdout exclude` (dev-partition-only per
  §5, via the manifest `spatial_split` column or the committed holdout artifact),
  o3b `--marginal-from-manifest` (pooled group at the REALIZED post-attrition M1 marginal,
  origin recorded in the output), and o2b N-derived `POLE_N`/`ARCH_N` on non-v1 manifests
  (1% of source rows / source-rows÷48 — the same definitions that produced 71k/150k at v1
  scale). Registered protocol constants (LB k=20, thin 10 m, dup 0.02, n=60k, seed 0; o2b
  seed 0, ball counts) are NOT CLI-settable. Both scripts now REFUSE to overwrite the
  registered v1 baselines in crop_audit/ without `--force`; v2 outputs route to
  `outputs_v2_7b/gates/`. No threshold, population, or scoring frame changed.

- **DRAFT (WP5, 2026-07-16) — G7 paired-arm mechanics pinned (pre-outcome).**
  `o3b_paired_arms.py` realizes D4's primary Apple A0↔A1 paired ΔID and D8/G7(iii)'s Arm-2
  fov90→fov72 ΔID: pairs resolve via the identity bridge `(source, sample_key, image_type)`
  (Arm 2 default `(source, pano_id, image_type)` — sample_key embeds the fov token); side-A
  fan-out keeps the LOWEST row index (deterministic, counted); paired coordinates must agree
  within 15 m on a 1k sample (misjoin ⇒ raise); the registered ≥10 m thinning runs ON THE
  SHARED PAIR SET (one pair per cell, lowest v2 row kept) so both arms score byte-identical
  frames; estimator/n/seed are IMPORTED from `o3b_id_protocol.py`, never redefined. Optional
  seeded resample ΔIDs are labeled diagnostic; the seed-0 matched-n value is the registered
  reading. Selftest-certified (planted high→low ID reads ΔID<0; deterministic).

- **DRAFT (WP5, 2026-07-16) — G2 transfer-scorer implementation convention (pre-outcome).**
  `v2_gates/transfer_axes.py` realizes the registered transfer route: per-axis ridge refit
  (α=1.0 on the raw normal-equation scale ≈ OLS at 6.4M rows, intercept unpenalized) of the
  registered `axis_scores` / `axes_extra_scores_full` on the v1 mmap; the corr ≥ 0.999 hard
  gate is evaluated OUT-OF-SAMPLE on the deterministic `global_index % 10 == 0` validation
  rows (never fit on); scorers persisted with input stat-fingerprints; apply refuses a
  variant whose space differs from the fit variant (7b-fit scorers apply to 7b_v2 ONLY —
  aim_v2 shares the 4096 width but not the space, D17 tag-collision note). Gate-scorer
  validation: `score_gates.py validate-v1` reproduced the committed o2 numbers from v1
  artifacts on 2026-07-16 — all 292 structures within tolerance, AMI(Leiden, source) 0.3407
  exact (report: `outputs_v2_7b/gates/validation/o2_revalidation_report.json`). Pole
  convention pinned by that reproduction: membership = score ≥ q(0.99) / ≤ q(0.01) (ties in),
  table n = member rows WITH a source. No threshold, population, or scoring frame changed;
  no v2 outcome existed when drafted.

- **DRAFT (2026-07-16, gap review): `capture_year` added as a derived nuisance** in the s11b battery
  (mirrors the existing capture-month derivation). Rationale: the corpus spans 2013–2026 and provider
  vintages are geographically correlated — year-locked structure could masquerade as landscape. Scoring
  mechanics only; no gate thresholds change. s24's registered factor list is NOT amended (year is
  reported via s11b, not the PERMANOVA partition).
- **DRAFT (2026-07-16, gap review): `creator_id` should be persisted by the WS-C expansion scrape**
  (the census already captures it; camera make/model are persisted, creator is not). Rationale:
  contributor-dominance in off-road Mapillary (one hiker/cyclist covering a whole valley) is an
  uncontrolled style nuisance for ~half of v2; passthrough + an s11b diagnostic when present. Requires
  a WSC_SCRAPE_SPEC.md addendum before the expansion scrape runs.
- **DRAFT (2026-07-16, compute trim, no science change): v2 PCA baselines trimmed to pca256 only**
  (128/512 dropped — no v2 consumer; the no-DR-promoted verdict was settled in v1); **s10 UMAP-viz
  excluded from the v2 canonical campaign** (viz-only; post-validation, sample-based if needed).
- **DRAFT (2026-07-16) — layered PATCH-TOKEN persistence added to the WS-E extraction contract
  (extraction mechanics, pre-outcome; user decision 2026-07-16: persist as many tokens as feasible).**
  All three v2 extractors persist, per shard and atomically, **Layer A on ALL images**: the model's
  final token grid — 7B = final-norm patch tokens excl. CLS/registers (32×32 @518), AIM = the
  per-token mean over the SAME registered readout window blocks 14–19 (16×16 @224; disabled under
  the label-trained attentive diagnostic), V-JEPA2 = the final image-path tokens (24×24 @384) —
  pooled to 4×4 equal blocks (16 region tokens), projected to 256-D, stored fp16 as
  `<stem>.patch16x256.pt` sidecars row-aligned 1:1 with the embedding `.pt` rows (~8.2 kB/img;
  ~113 GB/backbone, ~339 GB trio @13.8M — storage-budget amendment owed vs D14); **Layer B** (full
  token grid at 256-D, same projection) only for images on the `PATCH_FULL_SAMPLE` uid list, keyed
  by `sample_key::image_type` uid NEVER row position, to `<stem>.patchfull256.pt` with an explicit
  uid index (off until the stratified list is committed); **Layer C not built** (post-validation
  decision). Env `PATCH_TOKENS` gates the whole layer: DEFAULT ON under `--v2`, OFF in legacy (v1
  byte-behavior unchanged); sidecars are written only for shards whose `.pt` survives
  reconciliation, with resume = skip on matching rows + projection sha1. Embeddings, gates,
  thresholds, and populations are untouched; no v2 outcome existed when drafted. Spec:
  `scripts/archive_ingestion/PATCH_TOKENS.md`; shared code `patch_token_layers.py` (selftested).
- **DRAFT (2026-07-16) — fixed-seed sparse random projection pinned for all patch-token layers
  (scoring mechanics, pre-outcome).** One projection per backbone width, shared by Layers A and B:
  very sparse random projection (Li, Hastie & Church 2006) with `s = sqrt(dim_in)`,
  `P_ij = sqrt(s/256) · m_ij`, `m_ij ∈ {+1, 0, −1}` at probabilities `{1/(2s), 1−1/s, 1/(2s)}`,
  drawn in ONE uniform stream from `numpy.random.default_rng(seed=0)` (PCG64); norm-preserving in
  expectation, JL distortion ≈ `sqrt(8 ln N / 256)` (≤ ~30% at N ~ 1e9 token vectors — documented
  in PATCH_TOKENS.md). The matrix is persisted as `patch_projection_d{dim}_k256_seed0.npz` in each
  extraction output dir; **the on-disk artifact is authoritative** — every run sha1-verifies its
  regenerated matrix against it and hard-errors on drift (a numpy-generation change can never
  silently rotate the space); application = f32 matmul, fp16 storage. 7B and AIM share dim 4096 so
  their artifacts are byte-identical (same recipe, unrelated spaces — disambiguate by variant/output
  dir, per the D17 tag-collision rule). No thresholds, populations, or gates touched; no v2 outcome
  existed when drafted.

- **DRAFT (Tier-3 grounding, 2026-07-16) — crowdsourced-aesthetics transfer-probe mechanics
  (pre-outcome; proxy validation of THE CONSTRUCT, no gate threshold touched).**
  `graph_pipeline/grounding/transfer_probes.py` realizes the ScenicOrNot/PlacePulse proxy: a
  ridge probe (fixed alpha=100; the alpha grid is diagnostic-only so the gate is never scored on
  a CV-picked setting) from the FROZEN backbone embedding to the human rating, trained on the
  external dataset embedded through the BYTE-IDENTICAL v2 extraction path (documented GPU stage,
  data-gated on `v2_data/grounding/<dataset>/fetch_manifest.json`, never auto-run). Registered
  interpretation gate: the probe must beat an EXPLICIT train-mean predictor on held SPATIAL
  BLOCKS of its OWN domain (5 folds split by block, mean skill > 0.05 and >= 4/5 folds positive)
  before any Swiss transfer is interpreted; `apply` refuses a gate-FAILED probe without a flagged
  diagnostic override. Swiss field = streamed mmap application (row-aligned .npy + 1 km cell
  means); concordance vs the registered axes = Spearman on a seeded 300k sample with the SPATIAL
  TORUS-SHIFT null (interrogation.cav primitive, 20 shifts, 10 km cells — the s13 convention) +
  BH-FDR across axes. Every report embeds the honest cross-domain caveat verbatim (in-domain
  validation only; Swiss readings are a directional perception proxy, never measured Swiss
  scenicness). Orchestrator wiring: optional `WSF_RUN_GROUNDING=1` phase-6 block in
  `_run_wsf_v2.sh` (labes_perception from sidecars; inventories/photo_density/transfer_probes
  each skip+warn on an absent fetched-data manifest). Selftest-certified (planted rating
  recovered; noise rating FAILS the gate; torus null keeps pace on an independently-placed
  smooth spatial field while the planted carrier axis scores at the floor; a genuinely shared
  field rightly stays significant). No v2 outcome existed when drafted.
- **DRAFT (2026-07-16, grounding Tier 2): BLN/ISOS institutional-designation concordance —
  analysis conventions pinned pre-data.** `graph_pipeline/grounding/inventories.py`: membership by
  point-in-polygon on the fetched federal inventories; the comparison is member vs non-member
  MATCHED on (elevation band [100 m] × STL class) strata — the naive contrast is reported alongside
  with its `elevation_share`, so the trivial-Alps channel is measured, never hidden. Null = torus
  shift of the cell-level membership field (5 km lattice) with the FULL match-then-measure pipeline
  re-run per shift; two-sided empirical p. ISOS axis relevance (architecture axes) is an explicit
  `--highlight-axes` input, never hard-coded. All outcomes are CHARACTERIZATION (per-axis
  standardized effects + spatial-block probe BA), not pass/fail gates. These proxies are interim
  perception proxies for the construct (embedding ≈ human landscape perception); no G1–G7 threshold
  changes. Selftest-certified (matching kills a planted pure-elevation effect d 1.13→0.02; a planted
  inventory-specific effect survives at the torus-null floor).
- **DRAFT (2026-07-16, grounding Tier 2): YFCC photo-density revealed-behavior concordance —
  conventions pinned pre-data.** `graph_pipeline/grounding/photo_density.py`: burst dedup
  (user × day × 1 km cell = one photographer-visit), log1p density, accessibility residualization on
  the Tier-1 registered covariate set (`common.ACCESSIBILITY_GEODATA_COLS`; the access R² is itself
  reported), Spearman concordance of raw AND residual density vs the registered axis fields + s15
  localizability, each against a torus-shift null on the cell lattice. Acquisition
  (`scripts/one_off/fetch_grounding_data.py`: BLN + ISOS via the data.geo.admin.ch STAC API,
  ScenicOrNot dump, YFCC100M stream-filtered to the CH bbox with user/timestamp/latlon/accuracy/
  license fields) is written and checksummed-manifest-resumable but NOT executed — data-gated like
  every acquisition lane; mirror URLs must be re-verified at GO. Selftest-certified (residualization
  kills a planted pure-access field rho 0.52→−0.02; a planted multi-site attention field survives at
  the torus-null floor). No thresholds, no gate populations touched.

- **DRAFT (grounding CORE+Tier1, 2026-07-16) — perception-proxy grounding layer registered as
  CHARACTERIZATION, never a gate (analysis mechanics, pre-outcome).** New standalone layer
  `graph_pipeline/grounding/` (NOT in run_pipeline.STEPS; read-only w.r.t. canonical artifacts;
  reports to `<anchor_dir>/grounding/`): interim human-perception proxies validating that the
  embedding space measures human landscape perception/attention (real lab/field experiments are
  future work; STL-39 remains the existing expert proxy via s12/s20). Shared machinery pinned in
  `grounding/common.py`: LV95 grid-cell density fields; accessibility residualization on the
  registered geodata covariates (log1p nearest_road_distance_m, road_density_250m,
  building_density_250m [+ log coverage at unit level] — building density is the population
  proxy); the CONTINUOUS cell-mosaic spatial null mirroring s20's pre-registered
  cell_mosaic_permutation (per-cell means permuted across populated cells; i.i.d. p reported as
  reference only, never verdict-carrying); Spearman concordance with two-sided empirical p and
  its 1/(1+n) floor; BH-FDR within families; and the beyond-geography test (f(lon,lat)
  tensor-B-spline baseline vs baseline+embedding terms, per-fold RidgeCV, scored on held
  SPATIAL BLOCKS — never random row splits). Tier 1 `grounding/labes_perception.py`: the LABES
  perception-survey indicators (identified from config/labes_indicators.yaml category=perception;
  the 10 scalar municipality-mean indices enter; neu_17/neu_18 pipe-delimited vector compressions
  are excluded-and-listed) vs per-axis + full-sphere municipality-mean embedding, unit-weighted,
  with an explicit MAUP caveat embedded verbatim in every report and a within-municipality-std
  boundary-mismatch diagnostic. `geography_only` is a documented convenience flag
  (mosaic-significant AND per-axis delta-R^2 < 0.01), all underlying numbers always published.
  No gate thresholds anywhere; no v2 outcome existed when drafted.

- **DRAFT (grounding tier-2, 2026-07-16) — Fischer locals-vs-tourists micro-study pre-stated
  (pre-outcome; DATA-GATED, nothing has run on real data).** New standalone probe
  `graph_pipeline/grounding/locals_tourists.py` + design doc `v2/LOCALS_TOURISTS_STUDY.md`.
  Registered question: *is touristic-vs-everyday attention linearly decodable from the visual
  embedding field?* Pinned before any YFCC row is fetched: the Fischer rule verbatim (local =
  span >= 30 d of date_taken in a 25 km LV95 region; tourist = short span AND local to a
  different region; else undetermined — his yellow), the CH-bbox two-mode split (registered
  primary = `relaxed` [undetermined counted as tourist], `strict` = Fischer-faithful
  sensitivity, both always reported), distinct-photographer fields at 2 km, Monroe-style
  shrunken log-ratio contrast (alpha0=100), accessibility residualization on the
  photo_density covariate set + log coverage, per-axis Spearman vs the torus-shift lattice
  null (99 shifts) with BH-FDR, Lasso spatial-block-CV decodability (25 km blocks, 5 folds)
  with the same-protocol torus null + beyond_geography spline complement, city windows
  (Zurich = the only Fischer-verified Swiss map, "Locals and Tourists #66 (GTWA #58)"; 5
  labeled extensions; < 30 photographers => skip). Reporting is characterization, never a
  gate; selftest-certified on planted locals/tourists (classification recovered, contrast
  sign correct, planted axis at the null floor, decodability recovered). No v2 outcome
  existed when drafted; no registered threshold, population, or scoring frame changed.

- **DRAFT (2026-07-17, takeover sweep): the G3 FOV-standardization lever is relocated** — fov72 was eliminated for google (user decision 2026-07-16: fov90 kept as the sole/production framing; fov72 crops deleted+reclaimed), so the M2 milestone is REMOVED from the ladder and the FOV lever survives only on the mapillary_pano dual-emission lane (fov90 x4 vs fov72 x4, same equirects). G3's 'no new artifact via FOV standardization' sub-reading is scored there, at reduced n, or reported descriptively if underpowered. Ladder = M1 core -> M3 expansion.
- **DRAFT (2026-07-17, operator): crop_version contract extended {0,2} → {0,2,3}.** The lens
  undistorter (`undistort_expansion.py`) writes **3** for Disto24-corrected seq/expansion frames
  (identity passthrough stays 0; image_uid recomputed with crop_version in the key so 0/3 never
  collide); `mapillary_pano_ch` added to the reprojected→2 set. The D16 invariant is unchanged in
  spirit: NO v2 embedding traces to crop_version=1 (v1 distorted). Manifest builder audit updated.
