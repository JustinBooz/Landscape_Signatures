# Audit of `pipeline_run_summary_1.md` — Scientific-Validity Review

> ⚠️ **MAJOR REVISION (2026-06-05, see F8 below; later entries F9–F11 follow it).** This audit verified that cross-backbone
> comparisons join *by image_id* and endorsed them, but `image_id` itself was not a stable key:
> the extractors wrote different within-shard row orders, so the same image_id names DIFFERENT
> physical images across backbones (and 7B's own meta columns were misaligned with its own rows by
> a third, independent layout bug). **The cross-backbone findings endorsed below ("NOT
> model-invariant", "candidates are backbone-specific", cross-backbone AMI 0.05, Jaccard 0.000)
> are WITHDRAWN**: after the verified row-map fix, cross-backbone Leiden AMI = **0.6838** (~76% of
> the seed ceiling) and the backbones share manifold geometry (CKA 0.90, pair-Spearman 0.91).
> Within-backbone findings (F1–F7 fixes, continuum verdict, ID, seed stability) are unaffected.
> Details, evidence, and the repair: **F8**; corrected numbers: `pipeline_run_summary_1.md` §5/§5b.

**Date:** 2026-06-04 (F1–F7) · revised 2026-06-05 (F8) · 2026-06-08 (F9) · 2026-07-02 (F10) · 2026-07-06 (F11)
**Auditor:** Claude (code + output audit)
**Role of this document:** the project's **designated forensic archive**. Per policy
(2026-06-05), superseded/invalid numbers are purged from all living docs
(`pipeline_run_summary_1.md`, `overview.md`, `methods_summary.md`, `CLAUDE.md`) and survive
ONLY here, in their audit context, so the record of what was wrong (and how it was caught
and repaired) is never lost while the working docs stay current.
**Scope:** The 14-step graph pipeline (`graph_pipeline/`), the standalone rigor/triangulation
steps (s07e–s07i, s09c, s11b/c, s12b), the shared primitives in `rigor.py`, the pre-registered
criteria YAML, and the headline numbers in `pipeline_run_summary_1.md` (the "Run Summary"),
verified against the actual output artifacts in `outputs/` (native4096 / 7B) and
`outputs_vith16plus/` (native1280 / ViT-H).

**Method.** I read every analytical step end-to-end, then re-derived or re-loaded the headline
numbers from the on-disk artifacts (parquet/csv/json/`.npy` MST) in a CPU-only `baukultur_vpr`
session. Where I claim a number, I either read it from the output file or recomputed it. The
reproduction commands are listed at the end.

---

## 1. Executive verdict

**The core engineering is sound, and the *qualitative* headline conclusion is well-supported,
but three of the summary's *quantitative* headline results are partly or wholly artifacts, one of
which is a clear bug.** In order of consequence:

| # | Finding | Class | Severity | Effect on the summary |
|---|---------|-------|----------|-----------------------|
| F1 | **s07i H0 "archipelago" verdict is 100% a bridge-edge artifact** | Bad code | **High** | §3 H0 line is invalid; corrected reading is *continuum* (reinforces the thesis) |
| F2 | **"1 candidate signature" is an artifact of uncalibrated thresholds**, not a robust count | Bad method | **High** | §4 headline number is not defensible as stated |
| F3 | **7B STL external validation is stale (PCA-256, 157 clusters)** merged onto 116 native clusters | Bad code (known) | **High** | §4/§Output 7B STL columns are mismatched-cluster garbage |
| F4 | **Two "soft-assignment" ambiguity numbers contradict (0% vs 95%)**; the headline one is a high-D artifact | Bad method | Medium | §3 soft-mixture line is misleading & internally inconsistent |
| F5 | **s07e consensus (0.306; "0 clusters ≥0.8") is not chance-corrected** and is dominated by degenerate HDBSCAN labelings | Bad method | Medium | §5 numbers are partly method-composition artifacts |
| F6 | **Dip test mis-read at n=7.2M** (p≈0 with dip≈0.004 = essentially unimodal) and only run for one backbone | Bad stats | Medium | §3 "dip rejects unimodality" is backwards as evidence |
| F7 | Negative-control framing; s14 score uses raw p; minor hygiene | Minor | Low | clarify wording |

**What this means:** the dissertation-level story the summary tells (*"DINOv3 landscape structure
is a low-dimensional continuum; Leiden communities are gradient slices, weakly stable across k/graph,
~~and NOT model-invariant across backbones~~"*) is **correct and supported by multiple independent,
soundly-computed signals** *for its within-backbone parts*. **[F8, 2026-06-05: the "NOT
model-invariant" clause is WITHDRAWN. It rested on the scrambled cross-variant join; corrected,
the backbones agree at AMI 0.68 (~76% of seed ceiling) and share geometry at CKA 0.90.]** The problems are concentrated in (a) one genuine bug in the topology step
that happens to point the *wrong way* (it claims archipelago when the data say continuum), (b) over-
precise reporting of threshold-driven counts as if they were findings, and (c) a known stale-file bug
in the 7B STL join. Fixing F1 and F6 *strengthens* the continuum conclusion; fixing F2/F4/F5 mostly
changes the *language* from "1 signature / 0 invariant" to "≈0 robustly-discrete signatures, count is
threshold-dependent."

---

## 2. What is sound (verified, no action needed)

These are the load-bearing results, and they hold up:

- **Foundational graph + clustering.** `s05_graph.py` SNN-Jaccard is a correct two-pointer Jaccard
  over the symmetric adjacency, with the `sort_indices()` contract made explicit (a genuinely good
  defensive choice: an unsorted row would silently undercount). Leiden (s06) and the resolution
  sweep are standard. Verified: native1280 res 0.25→4.0 = 33→65→103→182→314 communities, 0 singletons;
  `mutual`/`mutual_snn` fragment to ~61–63k communities (`s06_leiden.log`). The "snn_jaccard@k=100 is
  the defensible reference graph" conclusion is well-earned.
- **Intrinsic dimension: TwoNN ≈ 12–14, bias-robustly corrected to ~13–25 (`s07m`).**
  `clusterability_report.json`: 12.39 (native4096), 13.85 (native1280), full-data TwoNN on all 7.2M
  points — later shown (`s07m`, 2026-06-10; DANCo + persistent-homology dimension) to be a
  neighbour-MLE under-read at high true-ID; the bias-robust anchor is **7B ~25 / ViT-H ~20 /
  V-JEPA2 ~13**. The near-duplicate masking (`tol=0.05`, sitting in
  the empty bimodal gap between the ~0.01 duplicate spike and the ~0.5 manifold scale,
  `s07g_clusterability.py:49`) is well-reasoned and only drops ~0.01% of points. **Strong, valid
  evidence of a low-dimensional manifold**: the single most important clusterability fact, and it is sound.
- **Seed stability.** Recomputed seed-vs-seed0 ARI from the label files: 7B = [0.78, 0.75, 0.82, 0.84]
  (mean 0.80); native1280 = [0.88, 0.75, 0.81, 0.85] (mean 0.82, matches §2).
- ~~**Cross-backbone non-correspondence.** §5's "7B-c110 vs ViT-H-c97 Jaccard = 0.000" comes from a
  correctly image_id-aligned comparison (`s07e` `_align_to`, `s07e_cross_method_consensus.py:108`). The
  *direction* of the conclusion (candidates are backbone-specific) is sound; only the pooled consensus
  scalar (F5) is questionable.~~ **[OVERTURNED 2026-06-05 — F8.]** The audit verified the join *used*
  image_id but not that image_id *names the same image* in both manifests. It does not (zero shards
  share row order). Corrected cross-backbone Leiden AMI = 0.6838 (was 0.0507); the "backbone-specific"
  direction was the artifact.
- ~~**Nuisance control.** AMI(cluster, nuisance) ≈ 0.006 max across source/UGC/image_type/suffix/month
  for both backbones; 0/116 and 0/103 flagged confounded. The gate is non-binding **because the data
  are genuinely not capture-driven**, not because the test is broken. Sound.~~ **[INVALIDATED
  2026-06-05 — F8 Layer 3.]** The nuisance labels themselves (source/UGC/type/suffix; pano_id) were
  misaligned with the rows they describe on BOTH backbones (7B by the enrichment-layout bug; vith
  doubly, via the scrambled copy). Misalignment *deflates* AMI, so "not capture-driven" was not
  established. `s11b`/`s11c` were re-run on the repaired manifests (post-alignment refresh,
  complete 2026-06-07) and the nuisance verdicts stand on the repaired inputs.
- **Negative controls (s13).** Size-stratified label-permutation null + a spatially-matched purity null
  + GPD tail + BH-FDR (`rigor.py`) is careful, well-above-typical rigor. The primitives in `rigor.py`
  (BH, empirical p with (N+1) flooring, categorical enrichment, vMF normalizer via scaled `ive`) are
  correct and unit-tested.

---

## 3. Findings (detailed)

### F1 — The H0 "archipelago" verdict is a pure bridge-edge artifact  *(bad code, HIGH)*

**Claim audited.** §3: *"H0 persistent homology (s07i) … native4096: 5 raw components, large
persistence gap"*; the JSON verdict is literally `"archipelago-leaning"` with
`gap_ratio_lumpiness = 21.76` (native4096) / 25.24 (native1280). `s07g` folds
`"H0 lumpiness gap_ratio 21.76"` in as an **archipelago signal**.

**Evidence (recomputed from the MST `.npy`).**
```
native4096 MST: 7,215,141 edges, max weight 13.73
  edges with weight > 2.0 (impossible for cosine dist on unit vectors): 4
  LARGEST gap: 1.314 -> 13.73  (gap 12.42)  => "archipelago"
  n deaths above that gap: 4  => n_persistent = 4+1 = 5  (== raw component count)
  REAL barcode (drop the 4 bridges): max death 1.314, largest real gap 0.018,
      gap_ratio = max_real_gap / median = 0.032   => CONTINUUM
native1280: identical pattern, real gap_ratio = 0.043
```

**Diagnosis.** `s09_gpu_mst.py:88` bridges the kNN graph's disconnected components with edges of weight
`10 × max_real_distance` (≈13.7). On L2-normed vectors the maximum possible cosine/Euclidean distance is
**2.0**, so the 4 edges > 2.0 are *exactly* the artificial bridges connecting 5 raw components. `h0_verdict`
(`rigor.py:415`) finds the largest gap in the full sorted death array, which is unavoidably the jump from
the largest real death (1.31) to the first bridge (13.7). So:
- `gap_ratio_lumpiness = 21.76` **is the bridge weight**, not data structure;
- `n_persistent = 5` **is just the raw kNN component count** (`4 bridges + 1`), almost certainly 1 giant
  component + 4 tiny specks (isolated near-duplicate groups), **not** 5 landscape "lumps";
- the **real** barcode merges continuously (gap_ratio ≈ 0.03 ≪ 1.0), which by the code's own threshold is
  **continuum-leaning**.

The summary half-caught this ("that gap is bridge-edge influenced"), but the s07i JSON still emits
`"archipelago-leaning"` and s07g still counts it as archipelago evidence. As written, the topology step
reports the **opposite** of what the data show.

**Fix.**
- In `s07i_persistent_homology.py`, before calling `rigor.h0_verdict`, drop the
  `n_components_raw − 1` bridge edges (or all `mst_weights > 2.0` for a cosine graph: they cannot be real).
  Compute `gap_ratio`/`merge_scale`/verdict on the **real** barcode.
- Report the raw component count **with component sizes** (1 giant + k specks) so "5 components" is not
  mistaken for "5 clusters." A handful of disconnected specks in a 7.2M kNN graph is expected and is not
  topological lumpiness.
- In `s07g_clusterability.py:241`, do not treat the (now-corrected) H0 gap as an archipelago signal unless
  the *real-barcode* gap_ratio exceeds the threshold.
- Net effect: both backbones become unambiguously continuum across **all** clusterability signals.

---

### F2 — "1 candidate signature" is an artifact of uncalibrated thresholds  *(bad method, HIGH)*

**Claim audited.** §4: native4096 → **1** candidate (cluster 110); native1280 → **1** (cluster 97).

**Evidence (loaded from `cross_paradigm_support.parquet` + `cluster_signatures_summary.parquet`).**
The candidate flag is an AND of stability + `negative_control_qvalue ≤ 0.05` + `not_nuisance` +
`cross_paradigm_pass`. The binding gate is **cross_paradigm_pass**, and it collapses the set:
```
native4096: cross_paradigm_pass = 3/116   (modally_separated 6/116, density_recovered 12/116)
native1280: cross_paradigm_pass = 5/103   (modally_separated 10/103, density_recovered 15/103)
nc_qvalue<=0.05: 40/116 (7B), 23/103 (ViT-H)  ->  intersection with the 3/5 = 1 each
```
The `modally_separated` gate (`s07h_cross_paradigm.py:240`) is `mean_top_responsibility ≥ 0.5` where
responsibility = `softmax(cos(z, centroid)/temperature)` with **`temperature = 0.1`** over the K Leiden
cluster-mean centroids. Measured `mean_top_responsibility` median is **0.188** (7B) / 0.212 (ViT-H); i.e.
the gate is *far* from trivially satisfied and is set right in the steep part of the temperature response.
The `density_recovered` gate needs a **single** HDBSCAN setting with best-Jaccard ≥ 0.5 **and** member-noise
≤ 0.5; but HDBSCAN on this continuum is bimodal (EOM → 2–5 mega-clusters with low noise but ~0 Jaccard;
leaf → 94–98% global noise; see `hdbscan_noise_summary.csv`), so the joint condition is structurally hard
and only the few Leiden clusters that coincide with a dense leaf mode pass.

**Diagnosis.** The candidate **count** is the product of three arbitrary, **uncalibrated** thresholds:
`temperature=0.1`, `tau=nu=rho=0.5` (all round numbers, `config/candidate_signature_criteria.yaml:65`),
interacting with HDBSCAN's EOM-vs-leaf behavior. Unlike s13 (which calibrates against a null), none of
these are calibrated, and the modal gate in particular is a smooth function of `temperature`: a smaller
temperature would pass more clusters, a larger one fewer. So **"1" is not a measurement; it is where these
knobs happen to sit.** The defensible statement is the *qualitative* one ("very few Leiden communities
survive a genuinely different inductive bias → continuum"), which the data support; the specific integer
should not be a headline.

**Fix.**
- Report a **sensitivity curve**: number of cross-paradigm passers vs `temperature ∈ {0.03…0.3}` and vs
  `(tau, nu, rho)`, instead of a single count. Or calibrate `rho`/`temperature` against a null (e.g. the
  mean top-responsibility of points under a structureless uniform-on-sphere mixture at the same K, which
  s07g/s07h already know how to generate).
- State the result as *"0–N candidates depending on the modal/density thresholds; even the most generous
  setting yields only a handful, consistent with a continuum"* and stop reporting "1" as the finding.
- Separately: the `modally_separated` metric is mis-named: it checks that a point's **max** responsibility
  over all K centroids exceeds 0.5, not that the point is assigned to **its own** cluster. Consider using
  the self-cluster responsibility instead.

---

### F3 — 7B external STL validation is stale (PCA-256, 157 clusters)  *(bad code, known, HIGH)*

**Claim audited.** §4/§Output: per-cluster STL typology columns in the 7B master
(`dominant_typology_*`, `typology_purity`, `prop_touristic/naturnahe/seelandschaften`).

**Evidence.** `outputs/external_validation_summary.csv` has **157 rows, cluster_id 0–156**, but the
native4096 reference clustering has **116 clusters (0–115)**. The ViT-H file correctly has 103 rows. The
chance-corrected `stl_enrichment_summary.parquet` (s12b) **was** recomputed correctly (116 rows, cid≤115),
as was the point-level `stl_point_validation.parquet`.

**Diagnosis.** `s12_external.py:132` short-circuits on a **filename-based, tag-agnostic checkpoint**
(`if os.path.exists(external_validation_summary.csv): return`). When the native4096 run reached s12, the
old PCA-256 file (157 clusters, from the superseded "157 communities" run) already existed, so s12 skipped,
and the tag-aware reference-column fix below it (`s12_external.py:151`) never executed. The ViT-H run
produced the correct file only because its output dir was fresh. Then `s14_final_assembly.py:177` merges
the 157-row table onto the 116 native clusters **by `cluster_id`**, so native cluster *i* silently inherits
PCA-256 cluster *i*'s STL profile: a **different physical cluster**. Every cluster-level STL descriptor in
the 7B master is therefore mismatched-cluster data. (The candidate flag is unaffected because the STL gate
is inactive; the corruption is in the *descriptive/interpretive* STL columns.) The summary already lists
this under "remaining work," but the artifacts on disk are wrong **now** and should not be reported.

**Fix.**
- Make the s12 checkpoint **tag-aware**: write `external_validation_summary_{tag}.csv` (or stamp the active
  tag/cluster-count in the file and re-run if it doesn't match). This is the same class of bug the memory
  note "Audit ALL steps for REF_PCA" warns about: s12's *column* read was fixed but its *checkpoint* was not.
- Delete `outputs/external_validation_summary.csv` and re-run s12 for native4096; re-run s14.
- Add a guard in `s14._build_master_parquet`: assert `ext_df['cluster_id'].max() == primary clusters − 1`
  (or merge with `validate='m:1'` and check coverage) so a row-count mismatch raises instead of silently
  misaligning.

---

### F4 — The two "soft-assignment" ambiguity numbers contradict each other  *(bad method, MEDIUM)*

**Claim audited.** §3: *"Soft-mixture (s09c) … Mean entropy ≈ 0 / ~0% ambiguous … the 'soft transition'
signal is null at this scale."*

**Evidence.** `softmix_summary_*.csv` and `s09c` logs: `frac_ambiguous_top_lt_0.5 ≈ 1e-5`, entropy
0.005–0.019 bits → **~0% ambiguous**. But the s07h gate that **decides candidates** reports, over the same
7.2M points, `frac_points_ambiguous = 0.948` (7B) / 0.938 (ViT-H) → **~95% ambiguous**. Same data, same
"soft membership" idea, **opposite** conclusion.

**Diagnosis.** The s09c "0% ambiguous" is a **high-dimensional concentration artifact**, not evidence that
points are confidently assigned. The vMF concentration is set by the Banerjee estimator
`kappa = rbar(d − rbar²)/(1 − rbar²)` (`rigor.py:572`); at d=4096 the `d` factor makes kappa enormous even
for diffuse clusters — verified:
```
d=4096: rbar=0.1 -> kappa≈414 ;  rbar=0.3 -> kappa≈1,350 ;  rbar=0.5 -> kappa≈2,730
```
A vMF with kappa in the hundreds–thousands is razor-sharp, so responsibilities saturate to ~1 regardless of
real separation; the diagonal-Gaussian has the same pathology (per-dim variance ~1/d → spiky). So "~0%
ambiguous" measures the **estimator saturating in high-D**, not the geometry. The s07h version (fixed
temperature 0.1) says 95% ambiguous. Neither is a *calibrated* transition measure, and the summary
headlines the artifact while burying the contradictory number that actually drives the candidate gate.

**Fix.**
- Stop reporting s09c "~0% ambiguous / soft signal is null" as a substantive finding; label it explicitly
  as a high-D vMF/Gaussian concentration artifact.
- Reconcile the two: report a single, **temperature-/concentration-calibrated** ambiguity (e.g. tune
  temperature so a structureless null reaches a target entropy, then measure the data), and use the same
  notion in s07h and s09c. As it stands, the "probabilistic paradigm" contributes no trustworthy transition
  signal in either direction.

---

### F5 — s07e consensus (0.306; "0 clusters ≥0.8") is not chance-corrected  *(bad method, MEDIUM)*

**Claim audited.** §5: mean consensus 0.306, "clusters with consensus ≥0.8: 0," "no cluster is strongly
model-invariant."

**Evidence.** The consensus pools **45 labelings**: composition = **5 Leiden** (4 PCA tags of 7B + only
**1** from the other backbone) + **28 HDBSCAN** + **12 soft-mixture**. Co-association
(`rigor.co_association_stability`) is the raw fraction of methods in which a cluster's member-pairs share a
label: **not chance-corrected**.

**Diagnosis.** 62% of the pool (28/45) is HDBSCAN labelings of pathological, non-comparable granularity:
EOM settings are 2–5 mega-clusters (member-pairs trivially co-cluster → co-association ≈ 1) while leaf
settings are 94–98% noise → distinct singletons (co-association ≈ 0). Averaging a co-association across
labelings whose chance co-association ranges from ~0.5 (2 clusters) to ~0 (95% singletons) is comparing
quantities on different scales, so **0.306 has no clean interpretation**, and the **≥0.8 bar is structurally
unreachable** the moment the 94–98%-noise leaf labelings are in the pool (they subtract from every cluster).
"0 clusters ≥0.8" is therefore partly *baked in by method composition*, not a pure data finding. Also, the
"cross-backbone" Leiden evidence reduces to a **single** labeling (native1280) out of 45.

**Fix.**
- Use a **chance-corrected** agreement: `rigor.adjusted_mutual_information_labels` (already present) per
  method, or restrict the pool to **comparable-granularity** labelings (e.g. ±2× the anchor's K), or weight
  each labeling by its informativeness. Drop or down-weight the degenerate EOM-2-cluster and 95%-noise leaf
  labelings — or report them as a separate row, not blended into one scalar.
- Report consensus **per paradigm/axis** (Leiden×DR within backbone; cross-backbone Leiden; density; soft),
  not one pooled number. The cross-backbone non-correspondence (F2/§5 Jaccard = 0) already makes the point
  cleanly without the fragile 0.306.

---

### F6 — Dip test mis-read at n = 7.2M  *(bad statistics, MEDIUM)*

**Claim audited.** §3: "dip test p≈0 (n=7.2M)"; s07g records "dip rejects unimodality of NN distances" as an
**archipelago** signal.

**Evidence.** `clusterability_report.json` (native1280): `dip = 0.00389, pvalue = 0.0`. For native4096,
`dip_nn_distance = null`. The dip was **never recomputed** after `diptest` was installed (§6 says it's
"now active," but only ViT-H has it).

**Diagnosis.** At n = 7.2M the dip test is absurdly over-powered: it returns p ≈ 0 for *any* infinitesimal
departure from perfect unimodality. The **effect size** is what matters, and a dip statistic of **0.0039**
is essentially unimodal (the dip ranges to ~0.25; values < ~0.01 indicate no meaningful multimodality). So
the dip actually **supports the continuum**, yet `s07g_clusterability.py:233` counts it as evidence *for*
archipelago. This is the classic "significance ≠ effect size at huge n" error, pointed the wrong way.

**Fix.**
- Judge the dip by its **statistic magnitude** against a calibrated null (bootstrap the dip of a unimodal
  reference at n=7.2M), or subsample to a sane n; do not treat the n=7.2M p-value as evidence.
- Flip the sign of its contribution in the s07g verdict (dip≈0.004 → continuum signal), and recompute it for
  native4096 so the two backbones are reported on equal footing.

---

### F7 — Lower-severity items  *(minor)*

- **Negative-control framing.** `negative_control_pvalue = max(p_coh, p_pur, p_pur_spatial)`
  (`s13_negative_controls.py:249`), so the BH q-value gate **is** a spatial-coherence + geodata-purity test.
  The summary's framing that the `spatial_coherence`/`geodata_purity` gates are "inactive" is technically
  true (those *named* gates are TBD) but misleading: the same signals enter through `negative_control_qvalue`.
  Worth one clarifying sentence.
- **s14 `overall_candidate_signature_score`** uses the **raw p** (`s14:348`) and `geodata_purity_score`
  (uncalibrated) in a hand-weighted product; it's a soft ranking only, but should use the BH **q** for
  consistency with the gate, and the score's components should be documented as heuristic.
- **`s11b_nuisance_control.py:55`** has dead code (`["capture_date"] if True else []`) and reads the entire
  manifest while `cols` is computed-but-unused. Harmless; tidy up.
- **Workspace hygiene / reproducibility.** `master_ingestion.py` and `coding_agent_instructions.md` are
  **deleted in the working tree** (the latter is the source CLAUDE.md cites for "Conventions & constraints");
  many stray `.pid`/`.marker`/`_*.sh`/`*.log` files and large uncommitted edits are present. None affect the
  science, but the run is not currently in a clean, reproducible commit. Recommend committing the analysis
  code state that produced these artifacts (data stays gitignored) and restoring or intentionally removing
  the two deleted docs.

---

## 4. Net effect on the summary's conclusions

- **Continuum verdict (§3): CONFIRMED and *strengthened* after fixes.** ID ~13–25 (bias-robust
  `s07m`; the F1-era TwoNN read ≈12–14), seed-stable but
  k-/graph-unstable (median k-stability 0.59, graph 0.45), 95% soft-ambiguous (s07h), HDBSCAN 63% noise,
  and (once F1 is fixed) H0 gap_ratio ≈ 0.03. Every *soundly-computed* signal says continuum. The only
  signals that said "archipelago" (H0 gap, dip-rejects-unimodality) are the two artifacts F1 and F6.
- **"1 candidate signature" (§4): NOT defensible as a number.** It is a threshold artifact (F2). The honest
  version is "essentially no Leiden community is robustly recovered as a discrete density+modal peak; the
  exact count is threshold-dependent." Direction = fine; the integer = remove.
- ~~**Model-invariance (§5): direction CONFIRMED, scalar NOT.** Backbone-specific candidates (Jaccard 0.000)
  is a clean, valid result. The pooled consensus 0.306 / "0 ≥0.8" should be replaced with chance-corrected,
  per-axis numbers (F5).~~ **[OVERTURNED 2026-06-05 — F8: direction NOT confirmed either.** The Jaccard
  0.000 was computed over scrambled image pairs; corrected cross-backbone Leiden AMI = 0.6838.
  Candidate correspondence recomputed 2026-06-06 (corrected alignment, 7.12M confident rows): 7B
  candidate c110 ↔ vith c93 **Jaccard 0.958** (scrambled best-match 0.124). The candidate has a
  near-twin in the other backbone; the "backbone-specific" direction is overturned.]
- **7B STL profiles (§4/Output): currently INVALID** (F3): do not report 7B `dominant_typology_*` until
  s12 is re-run.

In short: ~~**no result needs to be retracted as a wrong scientific conclusion; the *thesis* survives.**~~
**[Revised by F8: ONE scientific conclusion WAS retracted: "candidates are backbone-specific / not
model-invariant" (corrected cross-backbone AMI 0.68 vs scrambled 0.05). The continuum thesis itself
survives and is now *stronger*: the two backbones share both geometry and, corrected, their cuts.]**
But three headline *artifacts* (F1 archipelago, F2 "1 signature," F3 7B STL) must be corrected before this is
reportable, and F4–F6 should be cleaned up so the evidence is presented honestly.

---

## 5. Prioritized fix list

1. **F1 (bug):** strip bridge edges (`> 2.0`, i.e. `n_components_raw − 1` of them) before `h0_verdict` in
   `s07i`; report component **sizes**; stop counting the bridged gap as archipelago in `s07g`. *(Re-run s07i
   + s07g for both backbones; ~minutes.)*
2. **F3 (bug):** tag-aware checkpoint + s14 row-count assertion in `s12`/`s14`; delete the stale
   `outputs/external_validation_summary.csv`; re-run s12 + s14 for native4096.
3. **F2 (method):** replace the single candidate count with a threshold-sensitivity curve and/or null-
   calibrated `rho`/`temperature`; re-word §4.
4. **F6 (stats):** flip the dip's sign in the s07g verdict, judge by effect size, recompute for native4096.
5. **F4 (method):** label s09c "0% ambiguous" as a high-D artifact; report one calibrated ambiguity used by
   both s09c and s07h.
6. **F5 (method):** report chance-corrected (AMI) / per-axis consensus; drop degenerate HDBSCAN labelings
   from the pooled scalar.
7. **F7:** clarify the negative-control wording; use q in the s14 score; tidy s11b; commit a clean code state.

---

## 6. Reproduction notes

All checks were CPU-only in `baukultur_vpr` (no GPU, no heavy compute):

- Reports read directly: `outputs[/ _vith16plus]/clusterability_report.json`,
  `persistent_homology_*.json`, `hdbscan_noise_summary.csv`, `softmix_summary_*.csv`.
- MST bridge artifact (F1): loaded `hdbscan_mst_native{4096,1280}_k100_ms0.npy`, sorted column 2, counted
  edges > 2.0 (=4), recomputed the gap on the real (≤2.0) barcode.
- Gate chain (F2): loaded `cross_paradigm_support.parquet` (pass counts, `mean_top_responsibility`,
  `frac_points_ambiguous`) and `cluster_signatures_summary.parquet` (per-gate pass counts, the surviving
  candidate row).
- Stale STL (F3): row count / `cluster_id.max()` of `external_validation_summary.csv` (157, 0–156) vs the
  116 native clusters; confirmed `stl_enrichment_summary.parquet` is 116 rows.
- Seed ARI, nuisance AMI (§2): recomputed ARI from the `leiden_native*_seed{0..4}.npy` files; read AMIs from
  `cluster_nuisance_control.parquet`.
- vMF kappa (F4): evaluated the Banerjee formula at d=4096.
- Consensus composition (F5): parsed the `methods` string in `cross_method_consensus.parquet` (5 Leiden /
  28 HDBSCAN / 12 softmix).

---

## F8 (2026-06-05) — Cross-variant alignment was scrambled at THREE layers  *(bad data-handling, CRITICAL)*

**How it was found.** While building the cross-model geometry test (`s07l`), an empirical row-order
check showed the per-variant extractors wrote each shard's rows in DIFFERENT orders. Everything below
was verified on the artifacts (commands analogous to the F1–F7 reproductions; full quantification in
`pipeline_run_summary_1.md` §5/§5b).

**Layer 1: positional `image_id` is not a cross-variant key.** `extract_7b_embeddings.py` appends
whole batches (48 img1s then the same pairs' 48 img2s → blocked-48; 366 shards blocked-32), while
`extract_vith16plus_embeddings.py` appends pair-interleaved. Same per-shard coordinate multisets,
`rowwise_equal=False`; the blocked-48 permutation matches `dataset-unified` shards at exactly 1.0000;
**zero** common shards match under identity. ⇒ every cross-backbone-by-image_id comparison (s07e's
`leiden_cross_backbone` axis, the §5 candidate-correspondence Jaccard) compared different images.
*Fix:* `scripts/one_off/build_cross_variant_rowmap.py` → `outputs/cross_variant_alignment.parquet`
(exact-coords criterion, 98.715% confident; 118 apple-recovery shards unsolvable → excluded;
hub = vith16plus). Consumers: `s07e` via env `CROSS_VARIANT_ALIGNMENT` (unset = legacy), `s07l`.
*Corrected result:* cross-backbone Leiden **AMI 0.0507 → 0.6838** (ARI 0.512; seed ceilings
0.889/0.903); geometry CKA-debiased 0.899, SVCCA top-32 0.968, Procrustes m² 0.257 (null 0.999),
pair-distance Spearman 0.910. **The audited "NOT model-invariant / backbone-specific" conclusion is
withdrawn**: geometry AND (corrected) partitions are shared; the residual gap is real but modest.

**Layer 2: vith16plus sidecars were copied through the Layer-1 join.** The vith
geodata/LABES/nuisance columns were "remapped from 7B by image_id": 300/300 sampled vith geodata
values equal the 7B value at the *scrambled* partner; within-same-coord-group consistency ≈ 20/236
(chance) for road-distance, elevation, slope. ⇒ every vith row carried another image's location
metadata.

**Layer 3: 7B's own meta was misaligned with its own embeddings.** `scripts/legacy/enrich_manifest.py`
assumed `.pt` rows were ordered `[all img1s | all img2s]` per shard (its own comment). The real 7B
layout is blocked-per-batch. Verified: 7B `image_type` is a perfect shard-half split (1.000/1.000 vs
0.538 under the true layout); **0/238** 7B pano quads share coordinates. ⇒ `sample_key, image_type,
lat, lon, capture_date, source, is_ugc, pano_id, suffix` did not describe their own rows on any
unified shard with >48 pairs, for BOTH backbones.

**Repair** (`scripts/one_off/repair_meta_alignment.py`, order-free; markers
`outputs*/META_ALIGNMENT_REPAIRED.marker`): enrichment records are internally consistent, so they are
re-placed by **(sample_key, image_type)** onto vith rows using the vith `.pt` ground-truth keys
(unmatched = records that never existed → NULL, ~0.5%), and 7B rows take their coord-validated
rowmap partner's meta (non-confident → NULL). vith geodata/LABES re-projected from 7B (the coord-
derived truth source, itself unaffected) via the corrected map. Hard gates: rebuilt keys ≡ `.pt`
keys on sampled shards; pano-quad coord-consistency ≈ 1.0; vith geodata ≡ 7B@corrected-partner.

**Blast radius.**
- *Invalid & re-run (all reruns since completed: `POST_ALIGNMENT_REFRESH_DONE` 2026-06-07 +
  the finish-all driver 2026-06-10):* `s11b` nuisance control (both backbones, including this audit's §2
  "nuisance AMI ≤ 0.006 / 0 confounded" endorsement), `s11c` location-weighted (pano_id burst keys
  were broken), vith `s11` (geodata-fed dominant-category/purity/canton enrichment), vith `s13`,
  the `s07f` nuisance-coupling pillar (composite input; its cross-variant centrality was merely
  ABSENT — a length guard skipped cross-variant configs — never wrong), both `s14` masters' merged
  nuisance/geodata/LABES/consensus columns, and all cross-backbone consensus numbers (corrected
  `s07e` re-runs landed with the finish-all driver). The bidirectional phase-1 checkpoint's retrieval@1 ≈ 0.50 used a
  pano_id-keyed train/val split → near-duplicate leakage; unreliable until re-split post-repair.
- *Unaffected:* embeddings, s01-native coords/`source_dataset`, ALL within-backbone
  clustering/stability/topology/ID results (F1–F7 fixes included), 7B geodata + LABES, 7B `s11`,
  7B `s13`, `s12`/`s12b` STL (coord-driven), within-variant `s07f` pillars except nuisance.

**Lesson for future audits:** verifying that a join *uses* a key is not verifying that the key
*means the same thing* on both sides. The audit checked `_align_to` joins by image_id (F5 follow-up)
and stopped there; a 30-second coords-equality probe across variants would have caught all three
layers. That probe is now institutionalized (the rowmap's exact-coords criterion and the repair's
V1–V3 gates).

---

## F9 (2026-06-08) — Overnight parallel orchestration mis-sequenced + crashed; replaced by one sequential driver  *(bad run-management — operational, not a science finding)*

Recorded so the 2026-06-08 "finish" chaos (and its recovery) is not relitigated. **No
within-backbone science result is affected**: every failure below is GPU-contention,
CPU-oversubscription, or step-ordering, on diagnostic/assembly steps.

**What broke:**
1. **Parity "FINISHED WITH FAILURES".** `_run_backbone_parity.sh` touched `BACKBONE_PARITY_DONE.marker`
   and exited 0 (systemd `Result=success`) *despite* a failed step: `backbone_parity.log` ends
   `=== PARITY LANE FINISHED WITH FAILURES: A_s04_pca1024 rc=134`. The failed step was vjepa2
   `pca1024` s04 (faiss kNN): **CUDA error 702 (launch-timeout watchdog)** while sharing the GPU with
   ws12's `s19`. Trusting `Result=success`/the marker over the step log briefly produced a false
   "everything completed" report: the same marker-≠-validated-completion trap as F1/F8.
2. **Salvage raced its consumer.** `_rebuild_vjepa2_pca1024.sh` DID recompute the tier cleanly
   (s04/s05/s06 rc=0, leiden seed0 @ 20:38), but parity's phase-C `s07e` for **7b (19:53) and vith
   (20:24) ran BEFORE 20:38**, so both built cross-method consensus over **14 labelings, silently
   dropping `vjepa2:pca1024`** (vjepa2's own s07e @ 20:52 had all 15). Verified:
   `grep -c vjepa2:pca1024 parity_s07e_{7b,vith16plus}.log` = 0.
3. **`s19_7b` OOM.** `ws12_s19_7b.log` = `torch.OutOfMemoryError` at `s19_gpu.chains_null_batched`
   (tried 2.8 GiB, 2.53 free) because **parity's faiss held 25.57 GiB concurrently**. s19 *was* on
   GPU (`device=GPU(cuda)`): its covariance-streaming phase is CPU-bound by design; the GPU
   null-loops come after. Fix is non-overlap, not code (s19_gpu already sets `expandable_segments` +
   shrink-on-OOM).
4. **`s07k_7b` segfault (rc=139)**: BLAS-thread oversubscription from too many concurrent niced CPU
   lanes. And **`s14` was stale on all three** (7b/vith 06-05, vjepa2 06-07), predating every refresh.

**Verification before recompute.** The salvaged vjepa2 `pca1024` files were checked and found
*valid* (full 7,215,132 rows; graph nnz 1.09 B, symmetric; 5 seeds @ 104–113 clusters). They were
regenerated from scratch anyway (user decision) for clean, in-sequence provenance; the valid files
were backed up first so a recompute crash could not lose them.

**Resolution.** All parallel lanes (`_overnight_supervisor.sh`, `_deferred_cpu_reruns.sh`,
`_rebuild_vjepa2_pca1024.sh`, `_run_s20_redo.sh`, `_run_vlm_caption.sh`, `_rerun_stale_s07e.sh`,
`_gpu_run.sh`) were stopped and **superseded by one strict-sequential driver**,
`graph_pipeline/_finish_all_sequential.sh` (unit `finish-all`): PARITY (regen vjepa2 pca1024 →
s07e ×3 → s20 ×2) → WS1/WS2 (s19 7B GPU → s07k ×3 → s14 ×3) → VLM, **one GPU job at a time** (each
step its own subprocess, so VRAM is released between), artifact-verified per step, `.fa_*.done`
idempotent + `Restart=on-failure`. Monitor/resume: `pipeline_run_summary_1.md` STATUS.

**Lesson.** Concurrent GPU jobs on one card cause watchdog-timeout (702) and OOM crashes, and
marker-gated parallel lanes race their own consumers; a single sequential driver with
artifact-verified gates is the right shape for a multi-step finish on one GPU. And again: judge
completion from the *step log + the output artifact*, never the done-marker or systemd `Result`.

## F10 (2026-07-02) — v1 VLM axis/community names contaminated by capture artifacts  *(bad input data reached the naming layer; names superseded)*

**Finding (user-reported, montage-verified).** Three of the 16 v1 axis-pole name sets were driven
by capture artifacts, not landscape content:

1. **axis08 "Abstraction vs. Realism"**. The + pole's dominance-isolated extreme band is
   **corrupted Google Street-View tunnel frames**: full-frame magenta color cast, vertical
   banding, kaleidoscopic mirroring, rainbow pixel noise. Bright and sharp — invisible to
   naive dark/blur heuristics. 94% of the sampled pole members carry the glitch signature
   (magenta-band hue share 0.46–0.69 vs ≤0.063 p90 on every genuine set).
2. **axis15 "Natural Openness vs. Human Infrastructure"**. The + pole is **mis-projected Bing
   Streetside composites** (NOT Apple, as first guessed): a large skewed sky polygon pasted over
   scene strips with flat dark padding wedges. qwen read them as open nature, gemma as
   "stylized/composite". The cross-model disagreement was the tell. 82–88% of pole members flag.
3. **axis16 "… vs. Abstract/Fragmented Urbanism"**. The − pole is the **same Bing composite
   family** (72% flag rate); found by the detector, not the user.

Additionally ~4% of the axis10+ snow pole are **helmet-cam equipment-blob selfies** (large flat
black occluder), and community_qc confirms ≥1 pure tunnel-interior community (honest capture
content, flagged, never filtered).

**Root cause.** The extreme-band + dominance-isolation sampler had no image-quality layer, and
glitch/composite frames form their own tight embedding regions, exactly what extreme-band
sampling amplifies. The v1 names were then synthesized from junk-dominated pole caption sets.

**Fix (2026-07-02, `qc_archetype_images.py`).** Probe-calibrated visual detectors on the 518
model-input crop: `glitch` = unnatural magenta-band hue share > 0.30; `composite` = sky share
> 0.12 ∧ sky reaching the bottom third > 0.08 ∧ one flat-dark connected component > 0.035;
`black` = unrecoverable darkness. Selftest-gated (synthetic glitch/composite/black must flag;
whiteout, dark forest, green scenes must pass). On top: a logistic artifact classifier on the
raw 4096-D embeddings (seeds = the three bad poles + rule flags; negatives include dark-forest
axis02+ and snow axis10+ guards), held-out **precision 0.983 / recall 0.717 / guard FP 0.000,
AUC 0.971**, τ = 0.81, streamed over all 7.2M (global artifact rate 0.42%). Exclusion applies
ONLY at sampling and only to constructed-extreme kinds (MCCA/ICA poles, AA archetypes);
communities/modes are badged, never filtered. Whiteouts and genuine dark scenes pass by design.

**Supersession.** The v1 `characterization.json` axis names (incl. the three contaminated ones),
the 16-axis pole sample sets, and the 16-axis Stage-B region tags are superseded by the 2026-07
VLM refresh (32-axis atlas: axes 1-16 reproduce identically, identity-gated; QC-prefiltered
bigger pole samples; full re-naming; Stage B re-grounded on 32 axes). Per the no-stale-results
policy the v1 artifacts are deleted after the replacement validates; this entry is the forensic
record. Magnitudes above are the citable numbers.

**Lesson.** Constructed-extreme sample sets (pole bands, hull corners) MUST pass an image-QC
layer before any naming/captioning: extreme-band selection actively concentrates capture
artifacts. Design detectors from the actual failure images (montage first), not assumed failure
modes: the real glitches were bright/sharp/magenta, the opposite of the assumed dark/blurry; and
generic "low-quality" heuristics over-fire on genuine whiteouts and dark forests, which must be
protected as guard sets. Cross-model naming disagreement (qwen "openness" vs gemma "composite")
is itself an artifact signal worth monitoring.

## F11 (2026-07-06) — bidirectional-model train/val split not spatially independent  *(retrieval + §6.3 metrics were place-recognition leakage; corrected on a spatial-block split)*

**Finding (2026-07-06 audit, `bidirectional_model/AUDIT_2026-07-06.md`).** The dual encoder's held-out
metrics were inflated by a train/val split that grouped by *burst* (`pano_id`, or a 50 m grid cell for
street/missing panos) but was **not spatially independent**. Measured: **61.0% of rows share their
50 m cell with ≥1 other burst** (pano 65.2%, street 46.8%; 39.7% of the 1.04 M occupied cells are
multi-burst), so co-located Google+Apple captures of the *same spot* landed on both sides of the split;
i.e. ~6 in 10 held-out images had a training image within ≤50 m. This is what produced phase-2's
within-batch image→coord **retrieval@1 0.339** (and phase-1's earlier ≈0.50): near-duplicate **place
recognition**, not landscape→location generalization. The §6.3 landscape-vs-coverage gain was inflated
at both ends too: the on-disk phase-2 probe read **+1.678 nats** (the widely-quoted "1.741" was a
*crashed pre-training* probe value), leak-inflated because co-located twins rescued the hardest queries.

**Root cause.** `burst_aware_split` stops a single pano straddling train/val but does nothing about
*different* bursts photographing the same location; on a corpus with dense multi-provider coverage
that leaves a large near-duplicate bridge across the split. High capacity then memorizes it (phase-3
train i2c@1 0.79 vs val ≈0.03).

**Fix (default from 2026-07-06).** A **buffered spatial-block split** (`train.spatial_block_split`):
partition LV95 into 2 km blocks assigned whole to train or val, and drop a 1 km buffer ring from train
so no training point sits within 1 km of a val block. On this leak-free split the honest numbers are:
val image→coord retrieval@1 **≈0.026–0.031 (~70× chance)**, cluster-from-coords acc 0.83, and (after an
ε-prior floor bounds the kNN-KDE's unbounded log-loss: the probe first read a spurious NO-GO of
−0.762) the §6.3 test is **GO at +1.14 nats raw / +2.08 nats trained** (phase-3 joint; the phase-4
joint probe reads +2.00 — saturated). The model of record is the leak-free
`bidirectional_model/checkpoints/phase4_field/best_val_nll.pt`; phase-1 / phase-2 are forensic only. The same
audit also fixed an anisotropic geo kernel (normed `geo_sigma` → metric `geo_sigma_m`), bf16-quantized
"fp32" heads, `--resume` batch-stream replay, and aux-target order guards; test suite 91→118 green
over the same day (audit fixes + the arch-channel/phase-4/texture-resume regression tests).

**Corrected citations.** Any §6.3 figure = **+1.14 nats raw / +2.08 trained (phase-3) / +2.00
(phase-4, saturated)**, spatial split, floored, NOT +1.68 / +1.74; image→location is genuinely
coarse (median modal error ~20 km), consistent with a
continuous field rather than a geolocator. The 0.339 / 0.50 retrieval numbers are leakage artifacts.

**Lesson.** For a geo-referenced corpus, "no shared pano across the split" is not "no shared *place*
across the split": dense multi-provider coverage leaks location through near-duplicates unless the
split is spatially blocked with a buffer. A retrieval@1 that looks like real localization on such a
split is itself the tell; validate the split geometry before trusting any held-out geo metric.

## F12 (2026-09-01/02) — v2 confirm chain: sub-floor fragment rows wrapped onto the last cluster  *(s07g gap statistic / s07h / s14 consumed `-1` labels as cluster K−1; s07g 7b_v2 report voided and re-run)*

**Finding (2026-09-01 audit of the v2 confirm chain).** `rigor.effective_partition(labels, min_size)`
returns a COMPACT inverse over the kept rows; callers scatter it into a full-length array with `-1`
for rows in sub-floor fragments (`CLUSTER_MIN_SIZE=100`). Three consumers then indexed with that
array unmasked: s07g's gap statistic (`np.add.at` silently wraps `-1` onto cluster K−1, so the
206,312 fragment rows of 7b_v2 native4096 were folded into one arbitrary community's within-cluster
dispersion; the voided report carries `k=324, gap=0.430` from that fold), s07h's density-recovery
bincount (a negative bincount → crash, so it never produced a wrong number, only no number) and
s14's BH family. s07e additionally ran with `CROSS_VARIANT_ALIGNMENT` unset (pre-F8 join path).

**Fix.** Every consumer masks `>= 0` before bincount/`np.add.at`; s07g reports a `fragment_floor`
block (`k_effective`, `k_raw`, `n_rows_sub_floor`, frac); the refill driver
(`scripts/archive_ingestion/_run_v2_confirm_refill.sh`, unit `v2-confirm-refill`, GPU 1,
`CLUSTER_MIN_SIZE=100`, `CROSS_VARIANT_ALIGNMENT` exported) forces s07g → s07h → s07e → s14 for all
three backbones. Voided artifact: `outputs_v2_7b/VOID_fragment_fold_2026-09-01/clusterability_report.json`.
`_gated_run.sh` was also fixed to start the job while HOLDING the flock and settle before release
(previously released first — two heavy jobs could start together).

**Lesson.** A compact inverse plus a `-1` sentinel is a contract that every downstream indexer
has to honour; NumPy's negative-index wrap turns a dropped row into a wrongly-attributed row with
no error. Grep the WHOLE consumer set when a partition convention changes (cf. the REF_PCA lesson).

## F13 (2026-09-02) — SAE cross-model match: anti-conservative GPD tail + float32 OT overflow  *(pair-1 7b×aim json voided; instrument Amendment 5; battery re-certified; all pairs re-run)*

**Finding (adversarial re-audit of the match instrument, 2026-09-02).** The 2026-09-01 pair-1 json
(`n_significant_a 3466 / 32,755 live`, `n_significant_b 2584 / 5,287`) was produced by (i) a GPD
tail fit on `n_exceed=250` of 500 permutation maxima with an UNCLAMPED shape — negative fitted shapes
gave a finite upper endpoint and hence EXACT-ZERO p-values for any observation beyond it, i.e. the
"GPD-primary" route was anti-conservative by construction; and (ii) a float32 Sinkhorn kernel
`exp(-C/reg)` that overflowed at the registered `reg` → NaN coupling → the artifacts
`ot_distinct_partners_for_live_a = 1`, `ot_concentration_vs_shuffled = 0.0`. An earlier 09-01 pair of
jsons (`VOID_broken_null_2026-09-01/`, both anchors) had a degenerate block-shuffle null and were
already voided.

**Fix (Amendment 5, `graph_pipeline/interrogation/sae_match.py`; text in
`v2/design_sae_crossmodel.md` §8c).** PRIMARY significance = pooled-standardised permutation p: each
live atom's observed max |corr| is standardised by its own 500-draw null (μ_i, sd_i), the reference
pool is ALL live atoms' standardised draws (floor 1/(n_perm·n_live+1)), BH over the live family at
q=0.01. GPD stays as a REPORTED route with a 15 % tail (75/500), shape clamped ≥ 0 (exponential MLE
fallback), p clamped to floor/10; the plain empirical route is reported too; a homogeneity diagnostic
(spread of per-atom standardised 95th percentiles) states whether pooling is admissible. OT kernel is
float64, row-max-stabilised, and a non-finite coupling is EMITTED (partner −1, NaN ratio) rather
than silently read as concentration 0. `rigor.gpd_tail_pvalue` gained an opt-in `shape_floor`
(default None keeps s19/s20 byte-identical). Evidence is now persisted per pair (`*_evidence.npz`,
`*_atoms_{a,b}.parquet`) so any route can be recomputed. The SAE known-answer battery
(`outputs_synthetic/sae_battery/`, sha-pinned marker) re-certified 12/12 after the amendment
(`outputs_synthetic/sae_match_battery_amend5.log`). Voided artifact:
`outputs_v2_7b/interrogation/VOID_pre_amendment5_2026-09-02/`. All three pairs re-run sequentially by
`scripts/one_off/_match_sequential_v2.sh` (unit `sae-match-seq2`, ~7 h/pair; the old driver's
skip-path wrote pair 3 under the wrong anchor dir — renamed `_VOID_match_sequential_v1.sh`).

**Lesson.** A tail model that can return exactly 0 is not a p-value; clamp the shape, keep the
permutation floor, and never let the extrapolating route be the primary one when a pooled exact
route exists. Overflow in a matching kernel produces *plausible-looking* degenerate summaries
(one partner, zero concentration) — emit NaN, never a number.

## F14 (2026-09-02) — dino.txt bridge run of 2026-09-01: wrong frames for every pole  *(index bug + uncertified + raw tokens + sub-noise threshold; outputs voided; module rewritten)*

**Finding.** `annotate` selected pole frames as `uid_of[pos]` where `pos` is a POSITION in the 1 M
anchor sample, not the manifest row (`rows[pos]`); every axis pole therefore embedded the same
random low-row (corrected-google) frames, so all reported term "hits" were noise. Compounding: no
certification marker existed and the run did not refuse; patch features were the RAW backbone tokens
(3rd return of `encode_image_with_patch_tokens`, not the text-aligned head tokens); hits were counted
against a fixed 0.15 cosine below the instrument's measured noise floor (0.17–0.20, so nearly every
patch "hit" nearly every term); and the script exited 0 on an empty result.

**Fix.** Module rewritten (`graph_pipeline/dinotxt_bridge.py`; dated deviation annex in
`v2/dinotxt_bridge_prereg.md`): certify → sha-pinned marker → annotate (refuses without it, rc 2);
photograph-content ground truth (ANY-model caption terms) with a frame-AUC gate; Meta-notebook image
geometry (518→528, 33×33, 80 templates); head patch tokens; contrastive statistics (frame: pole-minus-
opposite-pole cosine; patch: Welch z of max-patch cosine) instead of a threshold; pole frames = the
55,971 caption frames' top/bottom decile (prereg rule 3 pilot scope, frame-identical with the caption
channel) read from the s30 disk extraction (the tar path cost ~6 s per tar and was the reason the old
run took 150 frames/pole); a ≥1 sd embedded-pole separation self-check; overlap@10 + Spearman vs the
caption T1 ranking (rule 5); per-term score table + word→patch index with 518-frame pixel centres.
Voided artifacts + the old log: `outputs_v2_7b/dinotxt_bridge/VOID_index_bug_2026-09-02/`.

**Lesson.** A pole-selection step must carry a self-check that the selected frames actually sit on
the pole in the scoring units; an index that is "a position into a sample" and an index that is "a
row in the manifest" must never share a variable name. Certification gates exist to be enforced by
the code, not by the runbook.

## F15 — s07e was computationally infeasible at v2 scale (found 2026-09-02 16:50, fixed same day)

**Symptom.** `s07e_cross_method_consensus` ran 2 h 10 min at 100 % CPU with no output after "62 methods aligned"
(unit `v2-confirm-refill8`); the two earlier v2 attempts had died before reaching this point (rowmap env 09-01;
OOM 13:39 09-02), so the step had never completed on v2 data.

**Cause (two loops, both O(raw K) on the UNMASKED anchor).** (1) The chance-corrected AMI per method (F5) called
sklearn `adjusted_mutual_info_score(anchor_s, lab_s)` on the raw anchor (194,577 Leiden labels incl. 194,253
sub-floor fragments) against labelings whose HDBSCAN noise is mapped to distinct singletons (C ≈ 13.7 M for the
leaf settings). sklearn's expected-MI is a Cython loop over every R × C contingency cell: measured ≈ 220 ns/cell
⇒ ≈ 6.6 days PER labeling at R = 194,577, ≈ 1,000 s at R = 324. (2) Every per-cluster loop
(`for cid in np.unique(anchor): anchor == cid`) scanned all 16.5 M rows per cluster ⇒ 3.2 × 10¹² comparisons.

**Fix (arithmetic unchanged, scope made F12-consistent).** (a) After alignment the anchor and every aligned
labeling are restricted to the rows of effective communities (`rigor.effective_partition`, `CLUSTER_MIN_SIZE=100`);
sub-floor fragments were never candidates (s14 leaves them NaN) and are now excluded here exactly as in s07g/s07h
(F12); `fragment_floor_min_size` / `fragment_rows_excluded` are written on every output row. (b) `_ami_fast`
computes sklearn's AMI exactly but handles singleton columns analytically (for b_j = 1 the EMI contribution is
Σ_i (a_i/N)(1/N) log(N/a_i), identical for every singleton column), running sklearn's EMI only on the
non-singleton columns; equality with sklearn asserted to 1e-9 on singleton-heavy, all-singleton and identity
cases (`scripts/one_off/test_s07e_ami_fast.py`); 4.0 s at n = 3 M / 2.55 M singletons ⇒ ~25 s per labeling
at v2 scale. (c) Earlier the same day: co-association streamed per labeling (`_coassoc_streamed`, equality with
`rigor.co_association_stability` to 1e-12), paradigm parquets read one at a time, no duplicate full copies
(the 13:39 OOM). No s07e output existed before the fix, so nothing is voided. Relaunched as `v2-confirm-refill9`.

## F16 — caption-campaign images for Mapillary frames are NOT the corpus pixels (found 2026-09-04 by the patch session's arm A2; verified + root-caused here)

**Symptom.** Arm A2 of the patch-stream certification (bridge-forward reproduction on the 55,971 caption frames) found
that `v2_data/caption_campaign/images/<uid>.jpg` differs from the corrected tar member for **68 % of mapillary_expansion
and 28 % of mapillary_sequence** caption frames (same size; mean |pixel diff| 12–39 of 255 on its sample); apple, google,
flickr, commons and pano frames are pixel-identical (`scripts/one_off/_diag_a2.py`, 1,600 frames, 200 per source).

**Verification here (10 frames, `s30`'s own tar resolver over its roots).** Every mapillary_expansion caption image is
pixel-identical (mean |diff| 0.0) to the member in the SECONDARY root `v2_data/corrected_crops` and differs from the
CANONICAL member in `/media/jubooz/Data_1/v2_expansion_corrected/native_corrected` by 2.1–17.7; mapillary_sequence
frames likewise match one of two `v2_data` copies and differ (0.8–11.0) from the other; google frames match (0.0).

**Cause.** The caption images were extracted on 2026-08-13/14 by `s30_extract_images.py` BEFORE its canonical-first
root order (2026-09-01): a first-wins glob over roots holding duplicate tar basenames with DIFFERENT pixels — the same
defect class as the corpus-wide screener's voided 9 % "failures" (2026-08-29). The corpus embeddings are of the canonical
pixels (screener pass@0.90 = 1.000 against the canonical root). So for roughly 40 % of the caption frames the VLM captions
describe a sibling image version (different crop/processing pass of the same scene), not the corpus member.

**What inherits it.** The 167,913-caption corpus and every consumer of its Mapillary rows: axis pole concepts (caption T1
channel), the DINO.txt bridge's certification ground truth and its embedded frames (it read the same disk images; its
pole SELECTION used corpus 7B scores — a mixed reference), SAE-match naming (§18, pending), local/environment-axis names
via the caption→concept chain. Not affected: anything computed from the tars directly (embeddings, patch stream, screener).

**Status.** Recorded; nothing voided yet. Expected effect on caption CONTENT is small (same scene, mean |diff| single- to
low-double-digit grey levels) but unmeasured. Two routes for the user (`CAMPAIGN_STATUS` 2026-09-04): (a) MEASURE first —
re-embed the affected frames from the canonical tars and re-run the bridge frame-AUC certification against the existing
captions (GPU ~30 min); accept with a dated deviation if the gates hold; (b) re-extract from the canonical tars and
re-caption the affected ~22k frames × 4 models (GPU-days). `s30` is already canonical-first for any new extraction.

### F16 — structural guarantee (2026-09-04 15:40, user: "find a way of guaranteeing that this tar mixup will never happen again")

Three layers, all in place today:
1. **One resolver with identity at open time.** `graph_pipeline/corpus_tars.py` is the only sanctioned way from a corpus row
   to a tar: `resolve(embedding_file)` / `resolve_basename()` use the canonical index built from the embeddings' OWN extraction
   records (`<stem>.rows.json`: tar_path, size, mtime_ns, sha1); `open_tar()` / `verify_identity()` re-check size + (mtime_ns or
   sha1) against that record every time a tar is opened (re-corrected expansion tars must sit under the screener-certified
   canonical root) and RAISE on any drift. A secondary copy with the same basename is refused (self-test 2026-09-04). The index
   build also writes `canonical_tar_candidates.parquet` — every copy seen per basename with its identity verdict — the evidence
   for any quarantine (user go required).
2. **A lint that fails new offenders.** `scripts/one_off/lint_no_tar_globs.py` scans scripts/, graph_pipeline/ and v2/ for
   `*.tar` globs or hardcoded tar roots; anything not in `config/tar_reader_allowlist.yaml` (each entry with a reason: the
   resolver, producers/extractors that define provenance, and 40 pre-2026-09-04 one-offs GRANDFATHERED by name — new files
   are never exempt) fails the lint. It runs from the versioned pre-commit hook (`scripts/git-hooks/pre-commit`,
   `core.hooksPath` set) together with the secret scan, so an offending reader cannot be committed.
3. **Readers migrated.** `s30_extract_images.py` (caption images), `screen_expansion_corpuswide.py` (identity screener) and
   `screen_expansion_missing_pass.py` (relocated frames by basename) now resolve through `corpus_tars` and verify identity
   before every open. Still to migrate, sha-pinned by the running patch chain until `PATCH_STREAM_CERTIFIED`:
   `dinotxt_bridge._tar_index` (fallback path only; disk-first) and the glob fallback in `extract_vitl_patch_stream.py`
   (its primary path already reads `rows.json::tar_path`). Allowlisted with that reason and a deadline.
Data repair (route (a)): `scripts/one_off/f16_repair_caption_images.py` replaces the caption JPEGs of the two Mapillary
sources with the exact canonical member bytes (old files → `caption_campaign/images_VOID_F16/`; per-uid audit parquet/json),
after which the DINO.txt bridge is re-certified on the corpus pixels and compared with the 2026-09-02 certification.

**F16 repair outcome (2026-09-04 21:07).** 17,409 caption frames of the two Mapillary sources checked byte-for-byte against the
member of the tar their embeddings came from (`corpus_tars.resolve`): **12,543 replaced** — expansion 10,399 / 11,812 (88.0 %;
grey-level |diff| median 5.1, p90 18.8) and sequence 2,144 / 5,597 (38.3 %; median 5.6, p90 19.2); the diagnostic sample had
under-read the fraction (68 % / 28 %). All expansion frames resolved to the screener-certified canonical root
(`equivalent_not_identical`, 11,777) or an identical copy (35); every sequence frame to an identical copy. 0 unresolved, 0 tar
errors. Old files kept in `caption_campaign/images_VOID_F16/`; audit tables `outputs_v2_7b/f16_caption_image_audit.{parquet,json}`.
Next: bridge `certify` on the repaired images vs the 2026-09-02 certification (`f16_certification_comparison.json`).

**F16 closed (2026-09-04 21:48).** Re-certification of the DINO.txt bridge on the repaired images (module unchanged):
median frame AUC 0.7706 → 0.7753, 75 % > 0.55 in both, all gates PASS; per-term ΔAUC median −0.0004 (min −0.006, max +0.109).
Accepted with deviation annex 2 in `v2/dinotxt_bridge_prereg.md`; captions stand; annotate re-run for consistency. The
non-canonical expansion copies (577 GB, quarantined 15:51) deleted 21:49 on that acceptance (user: "reclaim as soon as safe"); they lived on DISK_1 (`v2_redownload/mapillary_expansion`, reached through the `v2_data/corrected_crops/mapillary_expansion` symlink), which went 192 → 707 GB free.

## F17 — region-terms vocabulary rebuilt in a different row order while its text matrices were kept (found 2026-09-06 23:20 by the pipeline session while certifying the DINO.txt atom pass)

**What was wrong.** `outputs_v2_vitl/region_terms/vocabulary.parquet` (11,571 measured terms, `term_id` = row) was rebuilt by
the s37 relaunches of 2026-09-06 16:16 / 16:41 with an order that differs from the one the text matrices were built for
(`text_full_matrix.npy` 09-05 10:15, `text_patch_matrix.npy` 09-04 23:25; the stage skips an existing matrix). Only 2,235 of
11,571 rows kept their position. Beyond row ≈ 1,500 a text row is therefore the embedding of a *different* term: re-embedding
40 vocabulary rows with `dinotxt_bridge.embed_texts` gave cos 0.53–0.90 to their own row and cos 1.000 to another nearby row
(row 2100 "lingering snow" = row 2098 "boot"; row 5400 "bernina range" = row 5369 "ski lift infrastructure"; row 11100
"traditional half-timbered house" = row 11239). The offsets are irregular — an order-unstable sort among `n_frames` ties in the
vocab stage, not a shift.

**How it was found.** The atom-pass battery planted pseudo-atoms from caption frames and ranked the planted term in the
thousands; per-term AUCs matched the bridge's certified values for frequent terms (sky 0.831 vs 0.833) but not for rare ones
(garda 0.45 vs 0.91, mini 0.29 vs 0.83). Per-source AUCs excluded a row misalignment of the ViT-L gather (road 0.85–0.94 in
every source); embedding the discrepant terms fresh showed the text rows themselves were wrong.

**What is affected.** The provisional channel-B run of 16:41–18:39 (already voided under Amendment 2) was scrambled. The s38c
direction-naming runs on FDt (09-06 04:04) and FDp (09-05 22:35) are **valid**: their `term_coordinates.parquet` record the
term order they saw, and the text rows are exactly the embeddings of the terms in that order (25 sampled rows ≥ 1,500, all
cos 1.000). Channel A (captions) never reads the text matrices. The 09-04 bridge certification and annotation are unaffected
(they embed their own 418-term vocabulary).

**What changed.** (1) `scripts/one_off/build_text_matrix.py` embeds a vocabulary with the certified function and writes
`vocab_sha1` + provenance into both matrix metas; (2) the atom pass (`s42`) refuses any text matrix without a matching
fingerprint; (3) fingerprinted matrices for the current vocabulary are built for the atom pass; the region-terms owner (patch
session) rebuilds theirs (or copies these), recomputes `channel_b_reference.npz`, makes the vocab order deterministic and adds
the sha check to every reader before the hygiene re-run. **Rule:** a derived matrix keyed by the rows of another table carries
that table's fingerprint, and readers refuse on a mismatch — the F16 guarantee, applied to vocabularies.

**F17b (2026-09-09 02:40, local-axes session).** A second derivative of the vocabulary row order was found reused across the
16:41 re-sort: the environment-axes channel-B cache, a 200,000 × 11,571 frame × term profile matrix built 09-04. The F3 channel-B
re-run of 02:22 read it under the new order (cached-vs-fresh profile correlation 0.18; agreement fell from 18 to 9 of 70 poles) —
caught by the drop, verified by recomputation, stopped before FDt was touched. The cache is now keyed by `vocab_sha1` and rebuilt,
batteries re-pinned, the chain relaunched (channel B F3 → full terms FDt → FD). The 09-05/09-06 channel-B results (F3, FD, FDt)
predate the re-sort and stand; only the 02:22 F3 file is void until the re-run lands. **Rule restated for every consumer: any
artefact derived from the vocabulary row order — matrices, caches, profiles — carries the vocabulary sha and refuses on mismatch.**

## F18 — the certified SAE trainer ignored the caller's learning rate on resume (found 2026-09-17 by the research-standards review; verified in the checkpoints)

**What was wrong.** `interrogation/sae_fitpath.fit_streaming` restores the optimizer state from the checkpoint on resume; the learning rate is written into the optimizer only inside the 400-step warm-up branch. On any resume past warm-up the caller's `lr` was silently ignored and training continued at the checkpoint's rate. Two lines later the restored BatchTopK threshold EMA was overwritten with `None`, so every resume restarted that estimate. **How it was found.** The review's statistics and SAE-training auditors read the resume path; the pipeline session confirmed it by reading the optimizer state of the three running region checkpoints (all at 0.001 after their "cooled" increments, including seed 1 after both cooldown increments). **What changed.** The rate is applied to every parameter group at resume when the checkpoint is past warm-up; the threshold is kept; every summary records `lr` and `lr_effective`; the region-SAE battery gained a resume-lr arm (checkpoint past warm-up at 1e-3 → resume at 1e-4 → optimizer and summary at 1e-4, threshold present on both sides) which PASSES; the trainer battery re-PASSES. Every cooldown marker was cleared and the cooldowns relaunched from the checkpoints' actual epochs. The constant-rate convergence phase is unaffected (it wanted 0.001); every curve point stands.

## F19 — the capture-day parser dropped one ISO date style, so every Flickr and Commons frame was "undated" and split at frame level (found 2026-09-17 13:30 while measuring the Google pseudo-drive sensitivity)

**What was wrong.** `s44_content_regions._parse_day` parsed all ISO-style strings with one `pd.to_datetime(..., errors="coerce")` call; pandas 3 infers a single format from the first element of the series, so the second style — Flickr / Commons `2019-08-09 13:15:39` beside Apple `2020-09-01T09:45:31.402000+00:00` — was coerced to NaT. Verified: `_parse_day(['2020-09-01T09:45:31…', '2019-08-09 13:15:39'])` → `['2020-09-01', NaT]`; in the registered s44 draw 100 % of Flickr and Commons frames were undated (Apple, Mapillary and expansion 0 %). **What it affected.** The capture-sequence key (source | day | camera) fell back to frame level for those frames in: the s44 split-half halves of every region test (the test is weaker where UGC dominates — the roadless alpine lineages), the s37b split-half halves of the channel-B validation, and the s37c / s37d ≤ 2-per-sequence caps on the crop selection (no cap on Flickr / Commons crops). Region PARTITIONS are unaffected (the key enters only the halves and the badges). **What changed.** `format="mixed"`; the s44 battery re-run to re-pin; the FD fields + regions + persistence re-run on the fixed key into `content_regions_fixedkey/` as a sensitivity (the adopted outputs untouched until the user rules); s37b re-runs on the converged dictionary anyway; the crop selection is re-drawn on the converged core with the fixed key before any captioning.

## F20 — the channel-B name validation measured a property of directions, not of atoms (found 2026-09-17 14:53 by its own random-dictionary baseline)

**What was wrong.** Amendment 3 of `v2/region_term_scoring_prereg.md` validated an element name when the atom's two capture-drive halves put the same term at the top of the ranking, beyond what halves of DIFFERENT atoms achieve. The research-standards review (2026-09-17) called this a blocking gap: split-half reproducibility is expected for ANY fixed direction. The baseline was built as registered and run: unmatched, random atoms pass at 80.1 % and real atoms at 41.5 %. **The first reading of that comparison ("names are below chance") was itself wrong and is corrected here:** the two populations differ in power — a random direction always fills its top-2,000-region quota (median 2,000 regions) while real atoms have a median of 282 — and the pass rate rises steeply with region count. Matched on region count the rates are close (top band: real 84.1 %, random 88.0 %; lowest band: 18.9 % vs 40.9 %), and the reproducible core exceeds the matched baseline modestly (95.9 % vs 88.0 %). **The defensible conclusion is narrower and still disqualifying for the claim that was made:** the statistic mostly measures how many regions were averaged, so passing it is not evidence that a name describes an atom, and "13,579 validated names" cannot stand. **What it affected.** That count and every statement resting on it, including the labels in the 2026-09-16 explainer page (published there as candidate rankings, which they are). Region partitions, atom identities and the crop statistic are unaffected. **What changed.** The bar is withdrawn as naming evidence (RESULTS §8c rewritten); channel B keeps its RANKING, usable with an independent witness (source 3) or the precision measure; a contrastive replacement — the atom's regions against other atoms' regions, matched on region count — is to be registered and battery-certified before any re-run. The baseline artefacts stay at `region_terms/*_random.*` as the reference.

