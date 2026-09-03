# SPEC: Image-Level Known-Answer Control (transduction fidelity)

## Purpose
The existing synthetic battery certifies the verdict statistics on vectors. This control certifies the transduction: that the embedding pipeline maps a discrete-by-construction IMAGE corpus to embeddings the verdict battery reads as archipelago. Output is (a) a pass/fail verdict table and (b) an image-level detection curve, the analogue of the vector-level MDE in §3.5.

## Hard constraints
- Identical pipeline to the canonical run: same preprocessing, same backbones (DINOv3 7B primary; ViT-H and V-JEPA2 if budget allows, 7B alone is sufficient for the colloquium claim), raw embeddings, no dimensionality reduction, same kNN k, same SNN-Jaccard construction, same Leiden settings, same verdict battery (dip, H0 persistent homology, HDBSCAN density regimes read per-regime, gap-V2 density-mode persistence). Any deviation voids the control.
- Fixed seeds; log every parameter; one marker file per stage in the existing convention (CONTROL_A_DONE.marker etc.).
- n per condition matched to the synthetic-battery convention (~150k total) so detection power statements are comparable. Do not run at 7.2M; the claim is about the instrument, not the corpus.

## Control A — discrete-by-construction corpus (the headline test)
1. Sample 100k Swiss street-level images, stratified by the existing 50 km grid (reuse canonical stratified sampler).
2. Add K = 6 alien classes, ~8k images each, chosen for pairwise visual distinctness and license cleanliness (e.g. from ImageNet-1k or Open Images: microscopy/cells, deep-sea, astronomical, food close-ups, document scans, indoor sports halls). Log exact class list and source.
3. Embed all through the canonical path. Run the full verdict battery on the union.
4. PASS iff: dip significant multimodal; H0 giant-component share drops materially with gap-ratio ≫ the continuum values (0.03–0.04); HDBSCAN recovers ≥ K separated dense clusters in both regimes; gap-V2 persistent modes ≥ K. Record per-instrument verdicts; the claim requires all four to flip.
5. Also run the battery on the 100k Swiss subsample alone as the within-control continuum check (expected: continuum, replicating the main result at reduced n).

## Control B — dose-response detection curve
1. Fix the 100k Swiss base. Sweep alien fraction f ∈ {0.5%, 1%, 2%, 5%, 10%, 25%, 50%} using ONE alien class per sweep.
2. Two sweeps by domain distance: far (e.g. microscopy) and near (e.g. non-Swiss street-level imagery from a visually distinct region, or interior scenes). Near-domain is the informative curve.
3. For each (f, distance) cell: run the battery, record each instrument's verdict and test statistic. 3 seeds per cell for the transition region only.
4. Deliverable: detection-threshold table (smallest f at which each instrument flips, per domain distance) and one figure, statistic vs f with the flip point marked. This is the image-level MDE statement.

## Control C — in-corpus island check (cheap, run first)
1. Identify tunnel/gallery-interior images in the existing corpus (use existing VLM region captions / characterization.json, or a lightweight classifier on a caption keyword match; fall back to OSM tunnel geometry buffers against image coordinates).
2. In EXISTING outputs (no recompute): check whether these images concentrate in specific Leiden communities / HDBSCAN structures, and compute their separation statistics against the main body (same instruments where reusable).
3. If they form separated structure: report as an in-corpus demonstration that the pipeline isolates genuinely discrete image populations. If they do not: report honestly; Controls A/B carry the claim alone.

## Reporting
Single markdown report, structure mirroring LANDSCAPE_SIGNATURES_RESULTS.txt sections: purpose, method deltas (should be none beyond corpus composition), verdict table (A), detection curve (B), in-corpus check (C), one-paragraph interpretation. Every number with seed and config hash. Add one line to §5 of the main results file referencing the control once complete.

## Budget guidance
Control C: hours, existing artifacts only. Control A: one embedding pass over ~148k images plus one battery run per backbone; well within single-5090 days. Control B: the expensive item; run 7B only, near-domain sweep first, far-domain if time allows. Priority order if time-constrained before the colloquium: C, then A on 7B, then B near-domain.

---

## Repo grounding — implementation notes (2026-07-03, pre-implementation)

Recorded when the spec was moved into the repo, after auditing it against the actual codebase.
These corrections are binding for the implementation; each is a place where the spec's assumption
and the repo diverge, or where a known project result constrains the design.

1. **Harness = the existing battery injection mechanism, unchanged.** `synthetic_validation.py`
   already injects datasets by writing the real s02 data contract (`embeddings_normed.mmap`
   float16 + `manifest.parquet` + `truth.json`) into an isolated dir via `SYNTH_OUT`, then runs
   the REAL step scripts as CPU-forced subprocesses (`SYNTH_DIM`, `REDUCTION_TAG=native{D}`,
   `FAISS_CPU/HDBSCAN_CPU/S07I_CPU/S07H_CPU/SOFTMIX_CPU=1`, `CUDA_VISIBLE_DEVICES=""`). Controls
   A/B reuse this at `SYNTH_DIM=4096`, `REDUCTION_TAG=native4096` (a 148k×4096 float16 matrix is
   ~1.2 GB), with isolated dirs per cell (e.g. `outputs_controls/<cell>`), the battery's
   `FULL_STEPS` order, and its existing verdict readouts. Battery full-scale is n = 150,000 per
   dataset, so the spec's ~148k keeps the §3.5 MDE-comparability statement valid.
2. **Instrument readouts (exact files):** dip = `clusterability_report.json →
   dip_nn_distance.dip` (battery continuum convention dip < 0.01); H0 =
   `persistent_homology_native4096.json` (`gap_ratio_lumpiness`, `largest_component_fraction`,
   `h0_n_persistent`); HDBSCAN = `hdbscan_noise_summary.csv` split EOM vs `_leaf` rows (read
   per-regime, never the blended mean); gap-V2 = `clusterability_report_manifoldnull.json →
   gap_statistic.n_modes_above_flat_max_mean`. Record the EXACT V2 mode count, not only "≥ K" —
   the certified instrument reads n_modes ≈ K exactly on genuine modes.
3. **Sampler correction: no 50 km stratified sampler exists.** The canonical reusable sampler is
   `stratified_subsample` in `bidirectional_model/eval_texture_arch_gate.py` (parameterizable LV95
   grid; the project convention everywhere is `--strat-km 5`). Use it with the cell size logged,
   and with coordinate-dedup done UPSTREAM via `drop_duplicates` on the lv95 coords —
   `is_duplicate_coord` is all-True and useless.
4. **The Swiss base needs NO embedding pass.** Its embeddings already exist in
   `embeddings_normed.mmap`; gather rows by `global_index`. Only the alien images are embedded.
5. **Alien embedding path:** no batch embedder for arbitrary JPEGs exists. Pack alien images into
   the canonical WebDataset tar convention (img1 = img2 duplicated, one manifest row kept each;
   fake LV95 coords in a per-class offshore pseudo-territory, battery style — the spatial steps
   are not in the battery list, so coords are cosmetic) and run
   `scripts/archive_ingestion/extract_7b_embeddings.py` byte-unmodified (shortest-edge 518 resize
   → center-crop 518 → ImageNet norm, bf16, CLS token, L2-norm). Do NOT use
   `scripts/one_off/extract_embeddings_external1.py` — its squash-resize (no center crop) voids
   the control.
6. **Provider confound (spec gap, Control B near-domain).** The corpus is multi-provider (google
   3.26M / apple 1.96M / mapillary 1.78M / bing 113k) and s24 established that provider
   statistics shift embeddings model-intrinsically. Near-domain aliens MUST be provider-matched
   (e.g. Mapillary imagery from a non-Swiss region), and the report must log the provider
   composition of base and aliens — otherwise the flip point conflates domain distance with
   provider shift and biases the image-level MDE optimistic.
7. **Control B economics:** embed each alien pool ONCE; every (f, seed) cell is then pure
   row-sampling + one battery run (~17 runs; serialize them with capped OMP/BLAS threads per the
   lane-oversubscription lesson). The A.5 within-control continuum check doubles as Control B's
   f = 0 anchor. Acquisition of the near-domain pool (~100k images for f = 50%) is the long pole,
   not compute.
8. **Control C route correction:** bare "tunnel" caption grep is contaminated — tree-canopy
   "tunnel of trees" phrasing dominates (e.g. 5,633 raw hits in the gemma image captions) — and
   caption coverage is only ~40k images (~0.5% of corpus). PRIMARY identifier = the TLM3D
   `kunstbaute` attribute (Tunnel/Galerie) on the `tlm_strassen_strasse` layer of
   `geodata/SWISSTLM3D_2026_LV95_LN02.gpkg` (present on disk; never extracted by
   `geodata_enrich_v2.py`): one filtered layer read + buffer join against image coordinates, with
   phrase-disambiguated captions confirming a sample of hits. Report caveats: buffered alignments
   can catch surface images above shallow urban underpasses (use `stufe`), and in-tunnel GPS is
   interpolated. Per-image labels already exist in
   `landscape_embedding_analysis_master.parquet` (`primary_leiden_cluster_id`, seven HDBSCAN
   regimes each ×{eom, leaf}, FINCH levels; per-image soft-mixture entropy in
   `softmix_pointwise_native4096.parquet`); separation statistics =
   `rigor.categorical_enrichment` + `benjamini_hochberg` + `permanova`.
9. **MDE harvest:** clone the `s21_equivalence_mde.py` pattern (`rigor.detection_bracket`) for
   Control B's flip-point table + figure.
10. **Open design decision — pin before building:** composition of the 100k Swiss base. The
    canonical 7.2M run includes paired views + exact-coord duplicates; every existing sampler
    dedups. Recommended: dedup-by-coords + one frame per location (the s07j dedup-collapsed
    convention), logged in the report as the only intentional composition delta. Twin pairs at
    n = 100k would otherwise disproportionately shape the first-neighbor statistics (dip, H0
    births).
