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


## F21 — one per-shard region-code archive was written with a corrupt member and stopped the region-dictionary chain (found 2026-09-18 21:10 by the chain's own crash; whole-corpus scan 2026-09-18 23:20)

**What was wrong.** `s37_region_terms channel-a` aborted with `zipfile.BadZipFile: Bad CRC-32 for file 'data.npy'` while reading the converged corpus codes. A checksum scan of all 2,028 per-shard archives of `lattice8_vitl_m32768_k64_s0_conv` found exactly one bad member: `native__corrected-flickrcore-000015.codes.npz::data.npy` (2,000 frames, 128,000 region rows), written 2026-09-18 00:39 during the corpus re-score onto EXTERNAL_3. The shard's `norms.npy` and `global_index.npy` in the same directory are intact, as are the other 2,027 archives. **What it affected.** Nothing that had been reported: the archive is a read-once input to the final term-scoring stage, and that stage never completed on the converged dictionary. The scoring accumulators (`panel_acc.npz`) were computed from the in-memory matrix before the archive was written, so the panel, the link stage and the consensus atoms are unaffected. **What changed.** The shard was re-encoded through the certified path (`s36_region_sae.load_params` → `interrogation.sae.encode_csr` → `save_codes`, same parameters, same converged fit) by `scripts/one_off/_rescore_one_codes_shard.py`, which reads the new archive back in full before replacing the old one and does NOT touch `score_progress.json` or the panel accumulators — re-adding the shard there would double-count it. Verified 2026-09-18 23:36: `zipfile.testzip()` clean, 11,471,724 stored coefficients over 128,000 rows. The chain's last stage was relaunched on the repaired codes.

## F22 — the native-seed certification gated two quantities it did not intend to measure (found 2026-09-18 04:15 by its own first run; corrected 2026-09-18 23:40)

**What was wrong.** The first fit-sample pass of `s40_native_seeds` failed certification on two gates, both because of the gate, not the seeds. (1) **G1** (pooled 33×33 tokens vs the stream's stored 8×8 tokens) reported a minimum cosine of 0.0 against a median of 0.9999998. The frames responsible carry no pixels at all: their tar member was absent at extraction time, so the sidecar holds `None` for the JPEG and all-zero stored tokens; 652 of 2,023 shards contain at least one. The pass was decoding those as black images and scoring the resulting zero against zero. (2) **G3** was set at a 1 % deviation but computed the *home-token-only* pooled contribution — the region's own tokens renormalized — which is not the identity the decomposition claims and drops the straddling tokens' share of every region. Its real value is p99 ≈ 0.27 on synthetic data with an exactly known answer, where the exact identity holds to 1.3e-08. **What it affected.** Nothing downstream: certification failed, so no SAM 3 stage, no corpus pass and no result ran on these seeds. **What changed.** Frames without pixels are now excluded from the pass and from every statistic, counted per shard as `frames_without_pixels`; the per-shard seed file records only the frames that were processed. G3 now gates the exact identity (`contributions_region_norm`: full pooling over all 1,089 tokens with the region's own norm) at 1 %, referenced against the frame's OWN pre-activation rather than the code of record — the codes were encoded from the stream's int8 tokens while these are recomputed at full precision, so referencing the code would fold the quantization difference (G1's business) into the identity. The home-norm deviation is kept as characterisation, never a gate. The battery re-passed all fifteen arms on the corrected code (2026-09-18 23:43). The fit-sample pass is being re-run on the first card that frees; the stale per-shard outputs are overwritten in place.

## F23 — three defects in the DINO.txt atom pass kept it from producing anything after 2026-09-07 (found 2026-09-20 12:10 and 12:27 while moving it onto the converged dictionary; repaired, re-certified 13:01 and re-run 13:13)

**What was wrong.** `graph_pipeline/s42_dinotxt_atom_pass.py` last completed on 2026-09-07, 00:04:08 to 00:08:26 (`v2_data/logs/s42_atom_pass.log`), and could not run to completion again until today, for three unrelated reasons that had to be cleared in turn. (1) Line 68 hardcodes `CODES` to `outputs_v2_7b/interrogation/sae_native4096_m32768_k64_codes.npz`, the pre-convergence scene fit, which the "delete tier 2" ruling of 2026-09-16 11:38 reclaimed ("the 7B scene codes (5.7 GB; re-encoded by the converged fit)", `v2/DECISIONS.md` line 317); that file is absent from the interrogation directory, so the module could not open a dictionary at all and ignored the `SCENE_TAG=native4096conv` its drivers passed it. (2) `pass_stats()` at line 137 returns the cached `pass_stats.npz` whenever that file exists and carries `sd_null` (line 144), with no check that the cached per-term arrays belong to the live vocabulary; the cached copy had been written 2026-09-06 23:57:11 for the 11,571-term vocabulary while the live one carries 13,460 terms, and the battery died in `score_sets` at line 193 with `ValueError: operands could not be broadcast together with shapes (13460,) (11571,)` (`v2_data/logs/conv_fixups.log` line 15). (3) Commit d4e5187 of 2026-09-07 00:09:49, one minute after that last successful run, renamed the meta key `n_named` to `n_named_z3_vacuous_at_N1000` in the meta dict (line 449) but not in the report string that reads it, so `cmd_run` raised `KeyError: 'n_named'` at line 461 of the committed module, inside the report header it assembles after `meta.json` is written and before `report.md` is written: when it raised, the four data outputs had already landed and `report.md` never did. **How it was found.** Defects (1) and (2) were found 2026-09-20 12:10 while preparing the run onto the converged dictionary and are written down in the docstring of `scripts/one_off/s42_conv_run.py`; defect (3) surfaced only at 12:27:01, when the repaired pass first reached that header. **What it affected.** Directly, nothing: from 2026-09-07 to today the pass wrote no output at all. What that silence cost is F24. **What changed.** Defects (1) and (2) are repaired outside the module, by the runtime-patch pattern already used for s39 (`s39_conv_run.py`): `scripts/one_off/s42_conv_run.py`, written 12:11:12, repoints `CODES` at the converged codes at import time and refuses when the cached term count does not match the live vocabulary. The stale cache was renamed `pass_stats_vocab11571_2026-09-06.npz` rather than deleted, and the reference was rebuilt on the live vocabulary at 12:16:44 (300,000 kept rows of 9,525,693; set sizes 100 and 1,000; 200 sets; sd ratio 100/1000 median 3.27 against the 3.16 of 1/√N). Defect (3) is the only module edit: 4 insertions and 1 deletion in the hunk `@@ -458,7 +458,10 @@`, the inserted lines 461 to 464 (module mtime 12:28:12), where the report line now reads `meta['n_named_z3_vacuous_at_N1000']`, labels the count VACUOUS in the printed text and carries a three-line comment dating the rename. That edit moved the module sha, which the battery marker pins, so the report-only re-run refused at 12:52:57 on a stale marker and the battery had to certify first: gate A planted-by-cosine median rank 15.0 with 79.2 % inside top-100, against a bar of median rank ≤ 25 and ≥ 75 % inside top-100; gate B 200 sets of 1,000, frac z ≥ 3 0.0018, z sd 1.011; `DINOTXT_ATOM_PASS_CERTIFIED.marker` written 13:01:08 (file mtime 13:01:08.34; `v2_data/logs/conv_fixups.log` line 140, "BATTERY PASS"), the marker's own `at` field recording 13:01:04, four seconds earlier, which is the timestamp taken when the verdict was assembled and not the write. Quote the write time. The certified pass then ran to rc=0 in 387.6 s and wrote its four data outputs and `report.md` at 13:13:55. The queue timeline of the whole repair is the dated log of `v2/CAMPAIGN_STATUS.md`. **What is now true.** The accepted numbers of the re-run pass and their provenance belong to RESULTS §4b and are not repeated here. Three facts of the repair are forensic and belong here. First, `code_sha1` e5adaea6778a8bf0dc9d9fe23eac165e921897c9 is carried alike by `meta.json`, `battery_report.json` and the marker, and it is the sha1 of the edited working-tree module, not of anything committed (HEAD's version hashes to f09a2156): the module edit is uncommitted and the wrapper untracked, so every output and the marker are valid only for that working-tree content, and reverting the edit re-stales the marker and the pass refuses. Second, the vocabulary is 13,460 terms at sha 42d4ae94, matching the fingerprinted text matrix, and the Ø audit is clean. Third, the renamed count is vacuous by construction, as its new name says: `n_named_z3_vacuous_at_N1000` 32,761 equals the tested-atom count and `n_named_powered` 22,527 equals the powered count, so the z ≥ 3 bar clears every atom and no count from this pass may be quoted as naming evidence; the reading is the top-5 by z, an annotation. Three design gaps this repair worked around rather than closed are recorded here only for the record, and are owed to `v2/FUTURE_WORK.md` as a separate edit that this batch does not perform: the marker's `_sha()` hashes `__file__` only, so it pins the module and not the wrapper that chooses the codes archive; `meta.json` records the selector, the vocabulary and the code sha but no codes path, so the only record that this pass read the converged dictionary is the wrapper's stdout line in `v2_data/logs/conv_fixups.log`, "codes -> .../sae_native4096conv_m32768_k64_codes.npz"; and `pass_stats.npz` still carries no vocabulary sha of its own (an F17-family gap), so the wrapper can compare term counts only and a rebuilt vocabulary of the same length would pass that guard silently. Until that FUTURE_WORK edit is written, those three gaps have no home outside this paragraph.

## F24 — the atom pass never re-ran after the 7B scene dictionary converged, and three instruments that read it reported success on its 2026-09-07 output (found 2026-09-20 12:20 while auditing run order; consumers re-run on the certified pass by 13:26, one of them still stale)

**What was wrong.** The 7B scene dictionary `native4096conv` reached its convergence marker at epoch 135 on 2026-09-18 17:59:51 and cooled at epoch 145 on 2026-09-18 21:07:04, with the corpus codes re-encoded the same minute (`sae_native4096conv_m32768_k64_codes.npz`, mtime 21:07:02), but the DINO.txt atom pass that reads those codes had not run since 2026-09-07 and could not run at all (F23). Nothing caught that. The three instruments that consume the pass join on the bare integer atom id, with no dictionary identity and no freshness check (`s39e_regional_atom_annex.py:55-58`, `s43_zone_concept_profiles.py:286`, `s52_stl_discovery.py:247`), and the queue that ran them is written non-fatal, so when s42 refused at 07:17:39 today on its missing-or-stale battery marker the queue logged "WARNING: s42 rc!=0" and closed green; that queue's behaviour and its other two failures of the same morning are F25. The conv-tail queue then ran the regional-atom annex at 07:52:29 to 07:57:29 rc=0 (`v2_data/logs/gated_queue.log:895-896`; `conv_queue_tail.log:11`), joining the converged-dictionary atom membership rebuilt at 00:31:56 to the 2026-09-07 `atom_terms.parquet`. s43 had last been written on 2026-09-11 and s52 on 2026-09-12 (RESULTS §4d heading at line 240 and §11 heading at line 423), both pre-convergence, so their accepted outputs stood on that same 09-07 pass. **How it was found.** The ordering failure was found at 12:20 while auditing order, the pass having never run since convergence "yet three instruments that read it had already run and reported success on its 2026-09-07 output" (header of `scripts/one_off/_run_post_s42_dependents.sh`). **What it affected, and what is VOID.** Everything read off the 2026-09-07 pass and off its consumers is void, and is to be replaced by the certified re-run of 2026-09-20 13:13:55 and the consumer runs behind it rather than annotated in place: the DINO.txt reading bullet of RESULTS line 158, dated 2026-09-07 00:10, under the regional sparse features section whose heading is line 148 (top-5 by z over the 11,571 measured terms; agreement with channel A over 3,356 atoms, 32 % beating the decoy null, Spearman 0.21); the whole of §4b, lines 202 to 218 (32,758 atoms tested, 13,564 powered, all 414 zone-specific atoms read, the same agreement block); the zone-concept readings and the convergence-with-the-atom-route bullet of §4d, lines 251 and 257; and §11 bullets (a) to (e), lines 426 to 430. The artefacts behind them are already overwritten: `regional_atoms/regional_atoms_annex.md` and `regional_atoms/zone_specific_atoms_annotated.parquet` at 12:29:32, `zone_concepts/zone_concepts.md` at 12:44:09, and the §11 tables at 13:22:20 to 13:24:51. **The §11 scope, exactly.** Bullets (a) to (e) are superseded and no more. The s51 probe bullet, line 425, is untouched and stands: `stl_discovery/probe/` was not re-run, its artefacts still carrying 2026-09-12 12:06:39 to 12:08:19 mtimes, so coordinates-only kNN 0.719, 7B linear 0.368, 7B MLP-512 0.433, ViT-L linear 0.320 against a majority of 0.143 remain accepted. Everything under (a) to (e) was rewritten today by the s52 run: `subtypes/type*_admitted.parquet` from 13:22:20, then `subtypes.parquet`, `merges.parquet`, `variants.parquet`, `novel_failure_regions.parquet` and `cells_failures.parquet` at 13:23:51, then `vocabulary.parquet`, `meta.json` and `report.md` at 13:24:51. The new run reproduces (a) 26 types subtyped, (b) 118 merges and (d) 87 coherent failure regions with 0 validated, and moves (c): `meta.json` records 195 of 256 (type, lineage) variant cells significant, where the standing bullet reads 168. **What this batch does not do.** None of the RESULTS edits above are performed by this batch. They are a separate owed action: delete or rewrite line 158, lines 202 to 218, lines 251 and 257, and lines 426 to 430, and add one line each to the "Voided results" section at line 432, tagged F24. Until that edit is made, this archive records the supersession and `v2/RESULTS.md` still presents the superseded figures as accepted, which is the state a reader should assume. **What changed.** The consumers were re-run in order behind the repaired pass by `scripts/one_off/_run_post_s42_dependents.sh`, which waits on the pass actually succeeding: the annex rc=0 at 12:34:28 (1,948 rows over 1,944 atoms), s43 rc=0 at 12:44:09 (53 zones over 125,936 frames and 13,460 terms, 200 clusters), and s52, which first refused on its own missing battery marker at 12:50:39, then certified (battery PASS 13:15:49) and ran rc=0 at 13:26:56. Per-unit queue times are in the dated log of `v2/CAMPAIGN_STATUS.md`. The joins themselves were not scrambled: the converged fit continues the same seed-0 run (the e20 summary carries tag `native4096`, the e25 summary `native4096conv`), so atom indices are inherited rather than re-randomised. But the fit moved 125 further epochs (holdout FVU 0.1804 to 0.1639, dead fraction 0.0794 to 0.1553), and the readings do move: a3147, quoted in §4b as *dark window · water droplet · bokeh*, now reads *lit window · dark window · bokeh · tear · starry*, while a6242 keeps its boat terms (*motorboat · small boat · sailboat · boating · boat*); agreement with channel A now covers 1,265 atoms, of which 18.3 % beat their decoy-null 95th quantile, at Spearman median 0.164, where the 09-07 pass reported 3,356 atoms, 32 % and 0.21; and zone 0's leading cluster in the rewritten `zone_concepts.md` has 45 words where §4d quotes 44. **What is now true.** Two run-order notes for whoever quotes the outputs. The annex and s43 read the parquets the pass wrote at 12:27, and s52 the 13:13:55 rewrite; the two writes should differ only by `report.md` (same codes, same vocabulary, seeded draws, the same cached pass stats), but no artefact on disk proves it, because the 12:27 `meta.json` was overwritten at 13:13:55, and that sentence is reasoning, not measurement. And the annex, written 12:29:32, still carries the superseded zone-concept blocks: `_run_post_s42_dependents.sh` runs it as step [1] while `s39e_regional_atom_annex.py:81` reads `zone_concepts/zone_clusters.parquet`, which s43 rewrote as step [2] at 12:44:09, so the annex needs one more run before its zone-concept text can be quoted. One reading is measured and unexplained: the annex reports 9 of its 1,948 rows with a channel-A reading, the same count as the 07:52 run against the stale pass (`conv_queue_tail.log:10` and `conv_fixups.log:60` both record the count, not which atoms), which is not a consequence of the atom pass.

## F25 — the ViT-L regional-atom retry wiped the e40 result tables before its own pool segfaulted, and the non-fatal queue closed green over that and two further failures (found 2026-09-20 11:52; not repaired)

**What was wrong.** `scripts/one_off/_run_s39_vitl_e20.sh` clears its output directory before refitting whenever that directory does not already carry the marker of the config being fitted, so a config change wipes the previous config's completed outputs before the new config has produced anything: lines 15 to 18 are `if [ -d "$OUT" ] && [ ! -f "$OUT/.config_$CONFIG" ]; then ... rm -rf "$OUT"; mkdir -p "$OUT"; touch "$OUT/.config_$CONFIG"; fi`, under a line-4 comment that reads "refit and wipes the provisional 2-epoch outputs first (superseded results are deleted, never annotated)". Launched today on config `lattice8_vitl_m32768_k64_s0_conv`, it logged "START" and "wiping provisional outputs of the previous config" at 07:04:38 (`v2_data/logs/s39_vitl_e20.log`) and emptied `graph_pipeline/outputs_v2_vitl/regional_atoms/`, whose contents at that moment were not provisional 2-epoch outputs but the 40-epoch result tables of the 2026-09-11 run. Two minutes later the refit died: `s39b_region_codes_pool.py` took SIGSEGV (pid 713738, "Segmentation fault", `v2_data/logs/conv_queue_cpu.log:38`) and the arm logged "POOL FAILED rc=139" at 07:06:36, so the wipe stood with nothing to replace it. `s39h_vitl_naming.py` then cascaded at 07:16:08 with `FileNotFoundError: [Errno 2] No such file or directory: '.../outputs_v2_vitl/regional_atoms/membership.parquet'`, the file the wipe had removed. The queue swallowed all of it: it logged "WARNING: ViT-L arm rc!=0" at 07:09:38, "WARNING: s39h rc!=0" at 07:16:08 and "WARNING: s42 rc!=0" at 07:22:38 (the s42 refusal is F23), then closed with "CPU QUEUE DONE" at 07:22:38, which is a green close. **How it was found.** Not by a watch. The three failures "were not noticed until 11:52, because that queue was written non-fatal and had no log watch on it (watch now armed)", header of `scripts/one_off/_run_conv_fixups.sh`, which also records that the pool reads the region codes from EXTERNAL_3 while the 526,306-frame image extraction is writing to it. **What it affected.** `outputs_v2_vitl/regional_atoms/` now holds only the config stamp `.config_lattice8_vitl_m32768_k64_s0_conv` written 07:04:38, an empty `fields/`, and 19 partial files under `pool_parts/`, 70 MB for the directory in total. Every e40 result table is gone: `membership.parquet`, `unions.parquet`, `atom_layer_class.parquet`, `atoms_geography.parquet`, `regional_atoms_report.md`, `language.parquet`, `membership_named.parquet` and `naming_report.md`. Two consequences follow. First, the "delete tier 2" ruling of 2026-09-16 11:38 is now unbacked: it deleted "the e40 ViT-L regional-atom fields / stream checkpoint / pool parts (42 GB; result tables kept)" (`v2/DECISIONS.md` line 317), and the tables that ruling explicitly kept are exactly what this wipe removed, so the deletion the user authorised is no longer the deletion that happened on disk. Second, RESULTS loses the artefacts behind three readings it still presents as accepted, all in the regional sparse features section whose heading is line 148: seed_stable 1,114 and the e40 ViT-L region-atom arm block (line 168), the 557 biogeographic zone-specific atoms of the family block (line 169), and the 1,418 named member rows over 903 atoms of the naming block (line 172). Those numbers are quoted from the file as it stands; nothing on disk now reproduces them. **What changed.** Nothing yet. The ViT-L arm and the s39h naming join have not been re-run, and as of this session the directory is still in the state the wipe left it. `scripts/one_off/_run_conv_fixups.sh` carries the retry as its steps [2] and [3], behind the EXTERNAL_3 image extraction; its operational state today belongs to the dated log of `v2/CAMPAIGN_STATUS.md`. **What is owed.** Two things, neither decided here. A user ruling on whether the e40 tables are re-derived by re-running the arm or the three RESULTS readings at lines 168, 169 and 172 are voided; `v2/DECISIONS.md` holds that ruling once it is given, and no ruling is invented in this archive. And a guard on the wipe rule, so a refit driver cannot delete a completed run's outputs before it has produced anything to replace them; that is unbuilt work and is owed to `v2/FUTURE_WORK.md` as a separate edit that this batch does not perform.

## F26 — channel-B split-half validation re-ran on the converged codes against the bar F20 had withdrawn (run 2026-09-20 07:03; flagged by the handing-over session 2026-09-21; call sites disabled 2026-09-21 10:18)

**What was wrong.** F20 withdrew the split-half "validated name" bar as naming evidence on 2026-09-17, because the statistic mostly measures how many regions were averaged. The convergence pre-registration §3 nevertheless lists "channel-B validation (source 2)" among the stages that re-run on the converged dictionary, and the queue built on 2026-09-19 (`_run_conv_queue_cpu.sh`) followed the list: `s37b_channel_b_validation.py run` completed rc 0 at 2026-09-20 07:03 on config `lattice8_vitl_m32768_k64_s0_conv`, writing a fresh `CHANNEL_B_VALIDATION_DONE.marker` and a count of 16,591 "validated" atoms out of 32,647 powered. **What it affected.** Nothing reported: the count was never written into RESULTS. The risk is downstream code or a reader taking the fresh marker and count as naming evidence. **What changed.** Both automatic call sites are disabled with the reason written at the site (`_run_conv_queue_cpu.sh` block [1], `_run_region_captions_conv.sh` line 27); the standalone drivers `_run_s37b_validation.sh` and `_run_s37b_random_baseline.sh` are left in place because they fire only when launched by hand and the random baseline is F20's reference. The 2026-09-20 outputs stay on disk as the record of what the withdrawn bar gives on the converged fit; the count must not be quoted as naming evidence. The stage stays off until the contrastive replacement is registered and battery-certified.

## F27 — EXTERNAL_3 wedged in the exFAT driver when an image store of half a million files was pointed at it (2026-09-20 ~07:00, stuck from 12:45; diagnosed 2026-09-21 10:10)

**What was wrong.** On 2026-09-20 06:54 the scene-backfill image store (526,306 selected frames) was moved from EXTERNAL_4 (ext4, too full) to EXTERNAL_3 because it had free space; its filesystem was not checked. EXTERNAL_3 is exFAT, which keeps each directory as an unindexed list, so each new file costs a scan of the whole directory. At about 162,000 files in one directory the extraction stopped advancing (900 of 2,009 tars), and after a stop request its workers entered uninterruptible sleep inside `exfat_get_block` and `open_last_lookups`. Measured 2026-09-21 10:10 from `/proc` only: zero read, write or syscall progress across 20 seconds; `/sys/block/sde/stat` shows nothing in flight and no change across 10 seconds, so the USB device (ESD-S1C, usb2) is idle and the fault is a lock deadlock inside the exFAT driver, not the hardware. SIGKILL is pending on the workers and cannot be delivered until that lock is released. **What it affected.** Every read of EXTERNAL_3 risks joining the stuck set, and two needed stores live there: the converged region corpus codes (`v2_patch_vitl/region_sae_codes/lattice8_vitl_m32768_k64_s0_conv`, read by the ViT-L regional arm, F25) and the seed lane's fit outputs (`v2_native_seeds/fit`, read by the SAM 3 stages). Both are blocked until the mount is cleared, which needs a reboot. DISK_1 (NTFS) and Data_1 (exFAT, a different device, read-only use) were probed in background processes and answer normally. The data already on EXTERNAL_3 was written and closed days earlier and is not expected to be damaged; the partial image directory is disposable. **What changed.** The image store now resolves to the root NVMe (ext4, `v2_data/caption_stores/fd_atoms_images`). `scripts/one_off/_fs_guard.sh` provides `require_ext4 <path> <label>`, which resolves symlinks and refuses exFAT, FAT and any filesystem not on an explicit ext4-class allow-list; the new extraction driver calls it before writing and was tested both ways. Every stage that needs EXTERNAL_3 is held until after a reboot; nothing queued today opens it.

## F28 — the cross-backbone atom match ignores `--tag` and can only read the untagged pre-convergence fits (found 2026-09-21 10:20 while re-queuing the matches)

**What was wrong.** `interrogation.sae.run_match` builds each partner's codes path as `sae_{iio.native_tag(v)}_m{M}_k{K}_codes.npz`, and `native_tag` returns the untagged name (`native4096`, `native1664`, `native1024`), so the command reads the fixed-budget fits whatever `--tag` says. For 7B that file was reclaimed on 2026-09-16, so the match refuses; for AIM, V-JEPA2 and ViT-L the untagged files still exist, so it would have run silently on the superseded dictionaries. The GPU queue built on 2026-09-19 (`_run_conv_queue_gpu.sh`) called it exactly that way; it never reached that stage because its own gate could not be satisfied and it was stopped on 2026-09-20 13:50. Same class as F23 item 1 (a hardcoded pre-convergence codes path). **What changed.** `scripts/one_off/sae_match_conv_run.py` patches `iio.native_tag` to append the convergence suffix, after checking that inside the match that function is used only for the codes path and that `sae_match` and `sae_fitpath` never call it or the tag-dependent array loaders. It refuses unless both partners carry a COOLED marker, and was tested refusing AIM while that fit was still running. 7B × ViT-L started 2026-09-21 10:15; the AIM and V-JEPA2 pairs follow their fits (`seq-matches`). The certified module is not edited.

## F29 — after the 2026-09-21 reboot two drives came back where the campaign could not read them (found and repaired 2026-09-21 11:20–11:44)

**What was wrong.** (1) EXTERNAL_3 auto-mounted at `/media/jubooz/EXTERNAL_31`, one character off, because a root-owned empty directory from the force-detached wedged mount (F27) still occupied `/media/jubooz/EXTERNAL_3`; every script and link names the unsuffixed path, so the region codes and the seed-lane fit outputs read as permission denied. (2) DISK_1 came back under the in-kernel `ntfs3` driver, mounted with `force`, where until the reboot it had run under the FUSE `ntfs-3g` driver. `ntfs-3g` writes Linux symlinks in the Interix format (a small regular file: `IntxLNK\x01` followed by the target in UTF-16), which `ntfs3` does not interpret, so the link `v2_region_sae_conv/lattice8_vitl_m32768_k64_s0_conv/codes` that points into the region codes on EXTERNAL_3 became a 184-byte regular file and `os.path.realpath` stopped at it. The ViT-L regional arm resolves its codes through exactly that link. **How it was found.** Background-subshell probes of each needed path after the remount, then `stat`, `readlink` and `xxd` on the entry that listed one item instead of 6,086. A byte-size scan of every campaign folder on DISK_1 (`-size -1024c`; `-size -1k` matches only empty files) found no other Interix link. **What changed.** The user removed the stale directory with root; the Files window that auto-opened on the drive was holding it busy and was closed; EXTERNAL_3 was then unmounted and remounted by label and now sits at its proper path, with its two stores intact (6,086 and 8,092 files). The Interix file was moved aside as `codes.interix_ntfs3g_2026-09-17` and replaced by a native symlink, which both drivers read; it resolves to 2,028 shard archives through the path the arm uses. **Lesson.** After any reboot, check both the mount PATH and the mount DRIVER of every campaign drive before relaunching, and probe the links the campaign follows, not only the directories.

## F30 — the square-crop terms step (s37c) and its precision check (s37d) would have produced names from a withdrawn bar and a biased test (found by the 2026-09-21 assessment; fixed and re-certified 2026-09-21 18:40; not run on real data)

**What was wrong.** As coded, `graph_pipeline/s37c_region_crop_terms.py` and `s37d_name_precision.py` would have run
automatically on the square-crop captions once the molmo2 half finished. (1) Both read
`atom_terms_channel_b_validation.parquet` as "source 2" — the split-half bar F20 withdrew, regenerated by the F26 run —
and s37d filtered on its `validated` column; a missing file fell back silently to `{}`. (2) The enrichment statistic was
the Fightin'-Words z with a prior of a0 = n_ON and a two-sided |z| maxT bar: common terms' large negative z set the bar,
so a term already present in most control crops could never pass, while rare terms could. (3) The test ran on crops,
but two crops of one atom from one capture sequence (75 % the same frame) share rare words 39.9× more often than chance
(measured on gemma4), so a null atom picked up "distinctive" rare terms from the pairing alone (25 % of null atoms at
the measured strength). (4) ON and OFF could share crops; the union family counted crops valid in only one family;
refusal and JSON-only captions were in. (5) Presence was a dense crops × vocabulary matrix (~21–38 GB) built outside the
memory gate. (6) Nothing removed generic, junk or capture-nuisance terms.

**How it was found.** The 2026-09-21 approach assessment (`v2/review_2026-09-21/approach_assessment.md`) read the code
before its queued run; the review session confirmed it independently. The step was held at 16:20
(`terms/HOLD_S37C_TERMS`) and the user ruled "fix it" at ~16:35 (DECISIONS).

**What changed.** Source 2 is the channel-B ranking read by rank only (a missing file refuses). The test is an exact
one-sided stratified enrichment test on capture-sequence units (one crop per sequence, chosen by sha1 of the crop id),
strata = source × image_type, Westfall–Young minP over 200 within-stratum permutations, effect size Haldane log odds;
ON and OFF are disjoint; sparse presence in four single-threaded workers. The count of distinctive terms is read only
against the same test on random-dictionary crop sets (`s37c_random_band.py`, new). Outputs are labelled "terms
describing this atom's crop set", never names. Discard candidates (`s37c_discard_candidates.py`, new; criteria J1–J7,
G1–G2, N1–N3, all computed on control crops, capture metadata or caption format, never an atom's crops) are only
proposed; s37c applies a discard only from a user-approved, store-scoped `config/s37c_discard_approved_<store>.yaml` and
tests discarded terms in their own family, so nothing is deleted. Batteries PASS (s37c code_sha cb86c089dce4, 1 min 16 s,
376 MB; s37d 5448fc853473). The driver's stage [5] now runs candidates → stop for approval → random sets → band → terms
→ precision, each through `_gated_run.sh`; the hold file remains. Not fixed: the s40d segment-store consumer (moot — the
atom-seeded SAM stage was removed 2026-09-21 17:51). The prereg amendment describing the new test is not yet written
into `v2/region_crop_captions_prereg.md` (registered text; needs the user's approval).


## F31 — region three-seed admission intersects different atom namespaces; current scene links absent (2026-09-23 STL provenance audit)

**What was wrong.** In `graph_pipeline/s36_region_sae.py::cmd_link`, the pairwise T1
matches for (0,1), (0,2), (1,2) each produce a mask indexed by the first seed's atom
IDs, then `stable &= ok` intersects all three as if they were seed-0 IDs. The last
mask indexes seed 1. For 01={(0,2),(1,3)}, 02={(0,1),(1,2)}, 12={(2,1),(3,2)}, both
seed-0 atoms are consistently supported; the implemented intersection is empty.
This affects the stored 1,949 `seed_stable` count and flags in
`outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv`, peers s1/s2, cooled
e149/e140/e140, source/report SHA1 f32265d900b9e1303f111df372c39421c6b0b2a0.
Pair counts alone cannot reconstruct the corrected aggregate; T1 mappings were not persisted.

The same link stage reads a hardcoded pre-convergence 7B scene-code path. That file
is absent, so the optional branch skips silently: all current `cls_atom=-1`,
`cls_tier=none`, `cls_corr=0`, and no `cls_link` report. Scene-level ViT-L/7B agreement
therefore supplies no established current region-to-scene correspondence.

**How found / immediate containment.** Big Picture's read-only provenance audit for
the newly prioritized STL work traced code, report hash and actual table columns;
Geometry verified the source. The accepted aggregate count is withdrawn from RESULTS
and the new STL instrument excludes `seed_stable`. Separately computed co-firing
mutual-best/transitive columns (3,347/2,689) map seed partners explicitly and remain
descriptive evidence. Current nuisance flags remain attached. Existing artifacts are
retained for forensics; there is no corrected aggregate count or new scene link yet.
Repair and known-answer recertification are still required before recomputing these
products. No dictionary refit is implied.

## F32 — historical ViT-L region fields include patch-decode failures (2026-09-23)

**What was wrong.** `graph_pipeline/s39c_region_fields_stream.py` accumulated the stored
per-frame maxima when a frame belonged to its selector, without excluding original missing
patch inputs or invalid regional norms. Sparse encoder biases can produce nonzero codes for
such inputs. The current authoritative native-row validity mask identifies **80,263** affected
rows among its **9,525,693** selected rows (**0.8426%**).

**How found.** Code inspection followed by two independent exact intersections of
`outputs_v2_vitl/regional_atoms/units/frame_units.parquet::row` with
`outputs_v2_7b/landscape_signal_index_20260923/patch_decode_valid.npy`. The persisted audit is
`outputs_v2_7b/landscape_content_separation_20260923/localization_geography/summary.json`,
produced by `scripts/one_off/audit_localization_geography.py`; its receipts pin both inputs.

**Containment and remaining work.** The stored ViT-L S39 values retain historical run status
and may nominate candidates, but cannot certify a valid-input-only geographic analysis or
landscape admission. Effects on individual results and the total member count have not been
measured; this audit does not assert that every stored association is invalid. Current global
atom indexing already excludes these inputs. A corrected geographic generation must apply the
validity mask and positive finite regional norms, retain a declared pooling/weighting contract,
and compare old/new effects before replacing accepted geographic inference. No dictionary refit
is implied; the 7B scene-field arm is not implicated by this patch-input audit.

## F33 — geographic selection was conflated with absent caption support (2026-09-23)

**What was wrong.** The historical converged ViT-L regional language run admitted at most
8,000 atoms with a positive geographic membership before testing caption associations.
The stored `underpowered` badge does not distinguish that scope exclusion from insufficient
positive captions. In the fixed eight-atom review, atoms **3496, 13760 and 31096** were
excluded by the geographic selector despite **18,168, 33 and 179** active caption images,
respectively. No caption-term test ran for these atoms. This is not evidence of absent
landscape content, absent geographic structure, or a failed language association.

**How found.** `scripts/one_off/audit_existing_caption_evidence.py` joined the complete
35,825-row caption MAX cache, native identities, historical scope and language tables.
Evidence and input hashes are in
`outputs_v2_7b/landscape_content_separation_20260923/caption_evidence/evidence.json`.
The per-family terms retained by the old consensus/top-50 report are also a selected display,
not complete independently tested family vocabularies; atom-level q values are not per-term
significance or validated names.

**Containment.** The three badges are treated as **not tested under the geographic scope**
in current consumers. Stored artifacts remain unchanged for provenance. The fixed-panel
descriptive caption comparison includes all eight atoms without the geographic gate and
retains unsupported capture/term comparisons explicitly. This corrects the interpretation
of missing tests; it does not supply a new semantic admission or change old test outcomes.


## F34 — normalized-view discrepancy was described as retained variance (2026-09-24 handoff audit)

`iso_centered_variance.py` centers separately L2-normalized reconstructed views and reports squared differences divided by the full reconstruction's centered energy. These are descriptive discrepancy ratios, not additive explained/removed-variance fractions. RESULTS §3m previously inferred that the landscape-only view retained about 94% of variation from a 5.99% discrepancy. That inference was removed; the numeric artifact is preserved. Source-specific ratios use global centering; centered cosine quantiles are sampled, not full-corpus quantiles. Further operational/provenance findings: `v2/review_2026-09-24/handoff_audit.md`.


## F35 — structured Gemma response syntax enters semantic axis rotation (2026-09-24)

The frozen main term cache contains `json` in 11,774 / 55,971 Gemma4 and 13,752 / 55,971 Gemma4-26B responses (zero in Molmo2 and Qwen35). Direct raw-response inspection confirms fenced JSON lists with `point` or `box_2d` coordinates and `label` strings. `legc_corpus_extract.py` passes the complete serialized response to the linguistic extractor. `explanatory_axes.cli.snapshot` unions family terms, and `semantic` uses those terms in the varimax orientation; schema words therefore contaminate the fitted semantic orientation as well as displayed pole terms. Native covariance, PCA span and reconstruction coverage do not use captions and are unaffected by this defect. Existing semantic axes remain reproducible descriptive outputs, not certified visual meanings.

Registered correction: `v2/caption_structured_payload_amendment_20260924.md`. A separate cache preserves ordinary prose terms exactly and extracts measured terms from supported JSON label values separately, dropping coordinate/schema syntax. Unsupported structured responses are archived and flagged, not silently parsed or replaced. Raw files and original cache/axis generations remain intact. Execution and completion receipt: `outputs_v2_vitl_iso/caption_payload_correction_20260924/`; corrected semantic refit remains pending until that cache is complete and verified.

## F36 — the certified exact token kernel corrupts a query row repeated within one batch call (2026-09-25, latent; no accepted result affected)

`direct_atom_exact_kernel.pair_batch` keeps one 32,768 × 64 field and a per-atom stamp across the queries of a call, and `prepare_query` marks a query's atoms with `row + 1`. If the same original row appears twice in one call, the second occurrence finds its own mark already on every atom that no intermediate query touched, skips the re-zeroing and adds the token weights a second time; the field is then partially doubled. Found by the GPU rerank battery on 2026-09-25 (two audit queries coincided with panel queries): the numba kernel returned 19.27927 for a self pair whose float64 exact value is 19.26212 (similarity 1.00089 against the certified self energy), while the GPU scorer returned 19.26212. On 61,440 pairs with unique query rows the two agree to 7.3 × 10⁻⁸ relative and both match the float64 reference.

Callers checked: the fixed 768-query audits (unique rows, batches of 24), the exact reranks (consecutive compact rows), `self_range` (each row once, increasing) and the self-mask panel (its own running counter) never repeat a row inside a call, so no accepted number changes. The kernel file is pinned by shas in the self-energy and rerank contracts and is not edited; the precondition (unique query rows per `pair_batch` call) is recorded here and enforced in the GPU rerank battery (`direct_atom_exact_gpu_rerank.py`, which de-duplicates before calling the reference). Any future caller must de-duplicate or pass a running mark.

Also recorded here for provenance, not as a defect: the certified per-atom second moments (`sparse_atom_full_moments.py`, RESULTS "total variance 0.83334319") were summed from float32 products (`x*x` evaluated in float32 before the float64 add); the one-pass float64 Gram (`sparse_atom_full_gram.py`) differs from them by at most 5.9 × 10⁻⁸ relative, atom sums agree exactly. The exact spectrum reports the float64 trace with that provenance.

## F37 — ntfs3 directory wedge under concurrent receipt writes on DISK_1 (2026-09-25 15:07, no result affected)

The exhaustive sketch kNN wrote one JSON receipt per work unit into `knn_k200/units/` on DISK_1 (ntfs3 kernel driver) from two GPU workers, each receipt as a temporary file renamed into place. After 285 receipts the directory stopped answering: a listing blocks indefinitely while the sibling `state/` directory (243 files, also written by rename) lists in 2 ms, an `rm` of a leftover temporary file sits in uninterruptible sleep in `vfs_unlink`, and the device shows no I/O in progress. The two python workers had already died at 14:53:09–10 by a simultaneous external SIGKILL (source not identifiable without the system journal; the driver and the gate wrappers in the same unit survived, so it was not systemd-oomd). Nothing computed is lost: every finished unit is also recorded as a done flag inside its state file, and the 50 + 235 receipts were regenerated from those flags on ext4.

Correction: kNN bookkeeping (state, receipts, candidates) moves to DISK_2 (ext4) through `SKETCH_KNN_OUT`; the exact-rerank store moves to DISK_2 as well. The 2,048-width sketch itself stays on DISK_1 and is read-only. Rule from F27 extended: no directory that receives many creates or renames goes on an NTFS or exFAT mount; read-only bulk arrays may. The stuck `rm` (pid 1078564) cannot be killed and will clear only with the mount.

## F38 — kNN workers on two cards shared per-query-block state files and lost 6 of 1,944 unit merges (2026-09-25 17:45, detected by the instrument's own done flags, repaired before any output)

`direct_atom_sketch_knn.py` keeps one running top-K state file per query block and merges each (database chunk, query block) unit into it by read-modify-write. The first driver split the work by database chunk across the two cards, so both workers wrote the same query-block files; when their windows overlapped, one merge (and its done flag) was overwritten. Finalize refused block 120 (`done` not all true); a scan found 6 lost units, each of which had a receipt. Correction: the receipts of the lost units were dropped and recomputed (the top-K merge is order-free, so recomputation restores the exact result), workers now partition by disjoint query-block ranges (`--qblocks`), and finalize keeps its done-flag check. No candidate file was written before the repair.

## F40 — LABES 2020 element items carried hand-typed names for one hour (2026-09-27 17:49–18:51; numbers unaffected, labels wrong on a page, in RESULTS and in one report)

**What was wrong.** `external_evidence_labes.py` mapped the survey items f30001–f30020 to twenty element names written from memory ("Einzelbäume", "Wiesen und Weiden", "Äcker", "Hochspannungsleitungen", "Andere", …). The questionnaire's own variable labels (SPSS metadata) agree for only two items (f30001 Bäche oder Flüsse, f30007 Rebberge); f30009 is "Berge und Täler" (not Einzelbäume), f30004 "Wiesen, Äcker und Felder", f30005 "Wald", f30019 "Hochhäuser", f30020 "Wohnquartiere", f30003 "Pärke und öffentliche Grünanlagen", and so on. `config/labes_indicators.yaml` had carried the correct element map since 2026-05-14. The wrong names reached `labes_2020/index.html`, the RESULTS entry of 17:49 and the session report of 18:13; a "language-region" reading built on "Einzelbäume" (single trees following cantonal relief) was in fact about "Berge und Täler", where the relief pattern is trivially expected.

**How it was found.** The Goal 7 evidence inventory (a read-only agent, 18:46) compared the script's names with the .sav labels and the yaml element map.

**What changed.** Labels are now read from the SPSS metadata into `item_labels.json` and loaded by both the LABES script and the concept-convergence script (no hand-typed label anywhere); the page was re-rendered and the RESULTS paragraph rewritten with the questionnaire labels (all numbers unchanged). Rule added to memory: codebook labels are read from the source file, never typed.

## F40 — scene-graph production smoke violated the registered measurement/coverage contract (2026-09-28)

**Detection.** The user reported wrong scene graphs and asked whether all planned measurements were present. Reading the ledger, extractor, assembler and verifier against their registrations found: integer-hex masks unpacked as little-order byte strings (vertical 8×8 row reversal; 737 of 913 smoke images had different support); median-of-cell-medians depth with no node 50%-validity gate and missing 1.4826 MAD scaling; occlusion inferred from node medians and 8-connected contact rather than the four-neighbor shared-boundary test; normals computed then discarded, horizon/gravity/orientation absent, only top-16 atoms exported, shared-term edges and scene context/provenance incomplete. FOV was supplied as the original image's angle rather than the 518 crop's angle, and lens-derived FOV / recorded Apple gravity were not used. The verifier calculated full-ledger coverage but omitted it from its success expression; word/graph receipt presence did not gate success. Thus its old `complete=true` covered only 913 of 4,905,526 eligible rows. Receipt-only resume also allowed stale outputs.

**Withdrawal.** The original `scene_graph_campaign/smoke/` measurements, depths, relations, graph examples and end-to-end scientific certification are invalid and retained only for diagnosis. Their numerical paragraph and old production storage/runtime projections were removed from RESULTS; this replaces rather than annotates those accepted claims. The paired input pilot uses correctly packed little-endian bytes and is not invalidated by the production integer-mask decoder regression. The eligibility counts are unchanged.

**Repair.** User-authorized `scene_graph_v2_20260928` uses integer-bit decoding; exact full-pixel node statistics and validity; crop-adjusted FOV with lens fallback; the registered recorded/estimated/fallback gravity order; persisted normals/camera evidence; boundary-tested occlusion; complete firing-atom associations with cell activations/intersections and evidence badges; shared terms, scene context and model/input hashes. Directed front/behind is tier-qualified and checks available ground-geometry counterevidence; auxiliary ternary depth-between remains distinct from continuous image-plane betweenness. Code/input-bound receipts refuse incompatible generations. The word reference now commits alternating checkpoint slots and its RNG state atomically through a progress pointer; its completed reference receipt remains unchanged on resume. Norm-reservoir sampling counts arriving nodes correctly, including the capacity-crossing batch. Verification requires every expected identity, every stage/field, hashes, explicit null reasons and independent support/atom/boundary checks; missing rows or disabled hashes cannot pass. Corrected real-smoke receipts and mutation checks live in `scene_graph_campaign/repair_smoke_v4/`; RESULTS owns their accepted validation numbers. No production corpus run was launched.

## F39 — the Leiden worker never wrote its metadata: `n` undefined after the partition (2026-09-26 02:59; labels valid, modularity lost and recomputed)

`graph_pipeline/leiden_parallel.py` saves the labels atomically and then computes the metadata; the line `top10_percent = ... / n * 100` used a name `n` that is not defined in the worker, so every run reached the `except` branch with "name 'n' is not defined", exited 1 and left no `.meta.json` (no modularity, runtime, singleton count, fingerprint). The labels file itself is complete and valid (`leiden_sketch2048_atomtoken_exact_k50_snn_jaccard_res100_seed0.npy`: 15,902,406 labels, 514,146 communities). On this tag the first worker had segfaulted after 4 h at `n_iterations=-1` (exit −11, cause unknown), so the saved partition is the step's own retry at `n_iterations=10`; that bound is a computational limit, stated with the partition. Fix: `n = len(labels)`; the missing metadata for this partition is recomputed from the saved labels and the pruned graph by `scripts/one_off/leiden_meta_repair.py` and written under the same name, marked as repaired. Earlier tags' Leiden runs on this pipeline should be checked for absent `.meta.json` files the same way.

## F41 — a sticky CUDA failure on the display card turned 76,579 city rows into "failed" rows inside complete shard receipts (2026-09-29 22:50 → 2026-09-30 00:53; no result affected)

**What was wrong.** During the Zürich / Biel substrate extraction, card 0 (RTX 5090, the display GPU) raised `AcceleratorError:
CUDA error: unspecified launch failure` mid-shard at 22:50:27. The extractor catches per-row exceptions and marks the row
`failed`, and the CUDA context stays dead afterwards, so every subsequent row on that card failed the same way while 219 shard
receipts were written as `complete` (76,579 rows, Mapillary pano CH and Apple mostly). A plain resume would have skipped them
and the chain would have run on a store with 38 % of the rows missing.

**How it was found.** The status count at 00:52 (`rows_failed 76579`) during a routine progress check; the sidecar reasons and
receipt timestamps located the card and the minute.

**What changed.** Poisoned shards (receipts with failed rows carrying a CUDA reason) are removed and re-extracted
(`city_scene_graphs_cleanup.py`); card 0 runs under a supervisor that kills the extractor when a freshly written receipt has
only failed rows and restarts it (`_run_city_scene_graphs_supervised_20260929.sh`); the chain driver refuses to proceed while
any receipt carries failed, undecodable or missing rows. The extractor itself is unchanged (a change would alter the code hash
of a half-extracted generation); its abort-on-context-loss behaviour is recorded in FUTURE_WORK for the next code generation.
Card 1 (RTX 4090) was unaffected.

**Addendum 01:20.** The same minute produced one row in another shard with `MemoryError: Unable to allocate 2.00 EiB for an array with shape (288230376151712561,)`: a corrupted host-side length at the time of the CUDA failure (compare the host-memory bit-flip incidents of 2026-09-05). The shard was removed for re-extraction and the cleanup now removes any shard with an unresolved `failed` row, whatever its reason.


## F42 — the first place-pilot evaluation measured the wrong things in four places (experiment 1, 2026-09-30; found by the independent review of 16:30; the pilot's registered failures stand, its passes on recurrence and its depth and provider readings are withdrawn from RESULTS)

**What was wrong.** (1) The "recurrence" score fitted a pattern dictionary to a handcrafted relational summary and
reconstructed that summary from itself; it never consumed the encoder, so it was identical for the full,
composition-only and scrambled models (maximum difference 0 across six paired runs) and measured descriptor
compressibility, not learned recurrence. (2) That summary was undirected and content-free: replacing every atom and
aligned vector, reversing depth order or occlusion direction, swapping a measured non-touch for unsupported adjacency
or changing every b→a attention weight left it unchanged (diagnostic receipt
`v2/place_experiment1_review_diagnostics_20260930.json`). (3) The depth-grid score used one global mean as its
denominator, so a constant, uninformative code on a fixed near-bottom / far-top layout scored 0.998; the scrambled
model's 0.841 above the full model's 0.821 was the symptom. (4) Checkpoints were chosen on the rows later scored, the
held-out provider selected its own checkpoint through its validation loss, and the top-512 composition atoms were
selected on all rows; the results were developmental validation results, not untouched test estimates. Further: the
prior comparison deprived the full model of all positions and geometry at once (a condition it was not trained on),
the heads read cell latents plus the image code (gains not attributable to the code alone), run minima / maxima stood
in for the registered intervals, and the composition-only model still saw provider identity through the camera inputs.

**How it was found.** The user's independent review read the receipts and source, and ran small CPU diagnostics
against the code hashes bound to the Biel runs (`scripts/one_off/review_place_experiment1_20260930.py`).

**What changed.** A new evaluation generation `place_eval_v2` (`place_model/eval2/`, registration
`v2/place_representation_experiment2_registration_20260930.md`) with outer test / inner validation partitions and an
overlap audit, a separately trained prior and explicit content / geometry / nuisance / untrained conditions, directed
content-bearing relation tables with invariance tests, withheld-relationship probes, depth scores against per-cell
training means and layout baselines, certified dictionary fitters, distinct content and geometry replacement tests,
within-sequence smoothness kept apart from independent-capture correspondence (unsupported), and paired block
bootstraps on saved per-observation values. The experiment-1 modules and receipts are untouched; RESULTS keeps the
first pilot's registered failures and its engineering facts and drops the withdrawn readings.

## F43 — seven defects in the corrected evaluation instrument and the acquisition ledger, found by the user before any conclusion was accepted (2026-09-30 18:00; experiment 2 Biel run stopped mid-way, saved models reused)

**What was wrong.** (1) The "withheld depth" score of the heads scored every valid cell, including cells whose depth was
visible to the model, so the content-only baseline and the full model were compared on different information (the user's
synthetic test: the truly withheld error stayed at 1 while the reported error moved from 0.30 to 3.11 when only visible-cell
predictions changed). (2) Part centroids in the relation features were computed from the token slot index instead of the
cell's own index, so reordering unchanged tokens moved centroids by up to 0.79 of the unit axis; the invariance test passed
because its canonical key omitted geometry. (3) The partition audit reported exact pixel duplicates (two between train and
validation) without removing them. (4) Relation results reported balanced accuracy while their paired bootstraps used plain
per-image correctness, and missing depth observations were imputed with the mean before bootstrapping. (5) The
full-resolution comparison design changed tokens and dictionary in one contrast (121 pooled cells with old atoms against
1,089 native tokens with new atoms). (6) The correspondence definition treated position + heading + mask overlap as
established correspondence; it only yields candidates. (7) The acquisition ledger's held-row matching ignored provider
identity, so a held Mapillary id could suppress an unrelated Flickr image with the same numeric id. Prevalence measured on
the Biel inventory after the fix: of 26,796 candidate rows matched by the id-only rule, 26,796 are confirmed by
provider-aware matching and 0 were wrongly suppressed (the providers' id spaces do not collide there); the code is
corrected regardless.

**How it was found.** The user's review of the eval2 code, the receipts and the contracts, with isolated synthetic tests.

**What changed.** Withheld-depth scores are restricted to the fixed mask (`depth.score_depth_predictions(mask=...)`,
also in the refit stage); centroids use the cell index and the canonical key carries centroid, depth median and valid
share; `splits.make_partition` excludes exact duplicates on the less protected side and the audit raises on any residual
leak; relation probes keep per-pair predictions and differences are bootstrapped as balanced-accuracy differences over
blocks; every bootstrap drops missing observations and reports the count; the comparison design isolates one factor per
contrast (dictionary at identical pooled tokens, then pooling at identical dictionary); correspondence requires
independent visual / geometric verification before a pair counts; the ledger matches on (provider family, id). The
receipts written before the fix are re-evaluated from the saved models under the corrected code; nothing from the
stopped run is read as a result.

## F44 — the matched-exposure head refit trained the full model's heads in a regime it was never evaluated in (2026-09-30 21:05; caught from the first refit receipts, before any reading)

**What was wrong.** `eval2/refit.py` refitted every condition's position and geometry heads with position and geometry
withheld from the encoder on every cell (`m_position = m_geometry = e_cell`), while the withheld-cell evaluation
(`predict_withheld`) withholds only the fixed 30 % mask, so the encoder sees the other cells' geometry. For the prior modes
nothing changes (they withhold everywhere by construction); for the full, geometry-only, scrambled and reassignment models
the refitted heads read a representation that never occurs at evaluation. First receipts: refit depth deviation R² full
0.505, content + nuisance 0.915, content only 0.904 — an artefact of the regime, not a comparison of information.

**How it was found.** The refit numbers contradicted the trained-head and image-code readings by a margin no
exposure difference explains; the refit code was read against `predict_withheld` and the mismatch was exact.

**What changed.** The refit now draws a withholding mask u (the evaluation rate) per batch inside E, runs one pass with
`m_position = u` for the position heads and one with `m_geometry = u` for the geometry heads (the evaluation regime), and
supervises both only on u for every condition, so the number of supervised cells, epochs and learning rate are matched
across conditions (the receipt records `supervised_cells` and the regime). The flawed refit receipts were moved to
`exp2_biel_U8E8_20260930/superseded_refit_f44_20260930/`; conditions, dictionaries and paired differences are reused from
the saved artefacts (resume guards added); the refits and the hold-outs rerun under the corrected code.

## F45 — the baseline freeze read the partition audit at the wrong level and results carried no binding (2026-10-01 10:49; found by the user's review of the certification; repaired 11:01)

**What was wrong.** `eval2/baseline_freeze.py` read `shared_global_index` / `shared_pixel_sha256` from the top level of
`partition_audit.json`, where they do not exist; the audit nests them under `test_vs_fit` and `train_vs_val`, so the freeze
read 0 for every run and could not fail on leakage, and it treated a missing audit as an empty one. Results and checkpoints
carried no binding to their partition, token generation, dictionary, configuration or code, and a resumed run overwrote
`binding.json` and reused whatever cached results it found.

**What changed.** The freeze reads the nested comparisons, fails (exit 2) when any leakage count is non-zero or when a
partition, audit, summary, result, checkpoint, baselines or paired-differences file is missing, and hashes the fixed masks
(regenerated deterministically from the registered seed and the test rows' exterior cells when absent, then saved as
`masks.npz`). Every condition result and checkpoint now carries `binding` (partition sha, token identity with manifest /
dictionary / rows sha, configuration, seed, grid, code shas, version); `partition_binding.json` is written per run; a resume
compares the existing `binding.json` and refuses on any change of identities, token generation, dictionary, configuration,
seed, grid or version, and on a code change unless `--accept-code-change "<reason>"` records the reason (`--accept-unbound`
for runs written before bindings). Acceptance tests (synthetic duplicate leakage, missing audit, changed partition, stale
dictionary, code change, unbound run) pass; the 8 × 8 run re-froze clean under the corrected freeze (every nested leakage
count 0; masks 7,425 × 64 hashed).

## F46 — the relation re-scoring branch read labels from a key the tensors never had (2026-10-01 11:49; fixed 11:52)

**What was wrong.** The post-hoc `--relations-only` branch (directive item 4) asked the tensor dictionary for `rel_<relation>`
arrays; the main path takes relation labels from the directed table built by `relations.directed_table`. The branch had no unit test of
its own and failed with a KeyError on its first real call, after the first pass had already been refused for a binding key. Two
drivers in a row stopped at the same stage.

**What changed.** The branch builds its pair features and labels exactly as the main path does (one `pair_feature_sets` call with the
condition's part latents; labels from the directed table). Certified in the foreground on arm A before the relaunch: the re-scored
balanced accuracies reproduce the original run's (depth 0.888, occlusion 0.745 vs 0.744, touch 0.872). Lesson, as recorded before:
a new post-hoc stage is certified on the real run in the foreground before it is armed in a driver.

## F47 — distortion audit of the new Biel images: the Bing path ignores camera attitude; an unverified-camera Mapillary sequence was a barrel-distorting dashcam; raw-fetched sources skipped orientation and projection checks (2026-10-01 11:19; user: "ensure that none of the new images are distorted", "especially concerned about the bing panoramas")

**What was wrong.** (1) **Bing:** `reproject_fix.py`'s Bing path (recorded in 2026-07 as excluded from v2 and unmaintained, revived for
the Biel acquisition) cuts the four side faces of the Streetside cube directly. Streetside serves the cube un-levelled and
publishes the capture vehicle's pitch and roll per panorama; the pass ignores them. Measured on 1,935 crops of 1,320 Biel panoramas
with a known-answer-checked vertical-lean probe: the 0° / 180° views lean with the recorded roll (correlation +0.19 / −0.39) and
the 90° / 270° views with the recorded pitch (+0.50 / −0.65), the signature of an uncorrected attitude; on panoramas with 6–7°
roll the front / back views lean by about 5–6°. Recorded attitude over all 38,504 Biel Streetside panoramas: roll median 1.5°
(2017), 1.6° (2019), 2.7° (2020; 40 % above 3°), maxima 9° roll / 10° pitch. The projection itself is correct (faces in the
right order, continuous across view boundaries, rectilinear, not mirrored: shop text reads correctly). Not repairable by
re-cropping: the 2019 TomTom rig's composite has vertical blend seams that split near objects with parallax, mis-exposed
tiles, heavy tone mapping and flare; the capture car is in every panorama (roof dome in the 0° view, roof and antenna in the
180° view). (2) **Mapillary:** 527 frames of one sequence whose camera type Mapillary does not record (no make / model) passed
the expansion convention's policy B ("unverified kept and badged"); they are a windshield dashcam with barrel distortion, the
dashboard and a timestamp overlay. Nationally the same policy kept 393,968 expansion frames without a verified camera type
(205,178 unverified + 188,790 imputed; 172,058 with no make / model). (3) **Raw-fetched sources (Panoramax, GBIF):** stored as
downloaded, so 71 Panoramax 360° equirectangular spheres and 2 GBIF equirectangular images were held as ordinary photos, and 8
Panoramax phone photos display rotated (EXIF orientation 6 not applied).

**How it was found.** Geometric tests rather than the corpus's pixel gate (crop_qc AUROC 0.75 cannot certify geometry): view-edge
seam continuity, a text test, the vertical-lean probe against the recorded attitude, and contact sheets read by eye
(`v2_data/biel_acquisition_20260930/distortion_audit/`). A feature-match mirror test first suggested a mirrored Bing panorama
(7 of 7 strong pairs preferred a flipped Google view) on weak margins; the text test overturned it and its summary is annotated.

**What changed.** The established cases are in the Biel generation's `eligibility_exclusions.parquet` (527 dashcam frames, 71
Panoramax spheres, 2 GBIF equirectangular images); the Panoramax / GBIF photos require the corpus render step (EXIF transpose) at
the manifest step. An upright-corrected Bing renderer was prototyped (cube → equirectangular → sphere rotated by the negative
recorded roll and pitch → perspective views): front / back lean falls from a median 4.5° to 0.0° with side views at 0.0°, no
corner artefacts; note that the sampler's yaw runs opposite to the cube's face order (the 90° view needs yaw −90° to keep the
heading labels). Whether to re-render, keep or exclude the Bing crops is the user's decision; until then they are held out of
eligibility. The national unverified-camera stratum is the corpus pipeline's to audit; it is not touched here.

**Update (2026-10-01 12:10; numbered F47 because a parallel session's F45 and F46 were written first).** Audit completed for every source:
- **Mapillary lens step missing.** The Biel frames had been written by the expansion scraper without the corpus's next step,
  `undistort_expansion.py` (OpenSfM lens correction, crop_version 3; the canonical national shards are about 87 % crop_version 3).
  Run on the Biel generation with the corpus script (paths by environment, raw tars kept): 6,758 frames corrected (86.9 %), 1,016
  unchanged: 527 with no lens parameters (the excluded dashcam) and 489 with the never-estimated default prior. The before/after
  sheet confirms the correction (an action camera at k1 −0.19 straightened; phones barely change). The generation reads
  `native_corrected/`. Of the 489 unchanged frames, 167 phone frames are kept with the corpus badge; 322 unknown-camera frames,
  including 51 dashcam frames with visible barrel, are held pending the user (the national corpus keeps such frames with a badge).
  Dashboard content is not an exclusion reason (user 2026-09-23); the 527 are excluded for barrel that cannot be corrected.
- **Bing pass flags** (3,201 panoramas) are night captures (near-black) and tunnels or underpasses: dark content, geometry intact.
  On a random sample, the adjacent-view edge correlation has median 0.95 (reversed view order 0.09, opposite views 0.20); the 2.3 %
  below 0.5 are the same night captures. The strongest internal steps are blown-out sky tiles of the source composite. Attitude in
  the generation: roll or pitch above 3° in 15,082 of 38,301 panoramas (39 %), roll above 5° in 1.5 %.
- **Google and Apple (Biel)** lean like the corpus Google reference (median absolute lean 0.91° and 1.13° vs 1.11°; share above
  4° 18 % and 15 % vs 17 %): level.
- **Flickr / Commons**: the packers apply the EXIF rotation; a shape-and-tag screen of all 11,869 members finds no 360° or
  equirectangular frame (the 15 Flickr "360" tag hits are ordinary photographs); 3 Commons stitched wide panoramas are excluded.
- Eligibility list: Bing 38,301 held; Mapillary 527 excluded and 322 held; Panoramax 71, GBIF 2, Commons 3 excluded.
- **Google view edges (12:55).** On 400 random Biel Google panoramas the views join continuously, but in counter-clockwise order:
  edge correlation 0.94 when each view is matched to the one labelled before it, 0.28 in the labelled order. The views are
  not mirrored (shop and skip-container lettering reads correctly in corpus Google crops at the station square,
  `google_text_check_center.jpg`; a facade continues from the right edge of the yaw-90 view into the left edge of the yaw-0 view).
  The corpus sampler's positive yaw turns left, so in every Google-path crop `90_270.img1` is the view 90° counter-clockwise of
  `0_180.img1` and `90_270.img2` the view 90° clockwise, whereas Bing's `90_270.img1` is the clockwise (right) cube face. A labelling
  convention, not distortion; no production code converts these labels to compass directions (only the July reassembly prototype
  `_proto_reassemble_test.py` assumed the clockwise reading). Any future cross-provider view correspondence must use the per-provider
  handedness.
- **13:07 user ruling** (DECISIONS): the 322 held Mapillary frames are excluded; Bing is not fetched again and is kept only if the
  stored crops pass the usability rule registered there, otherwise cut.

## F48 — arm D's runner materialised the whole 33 GB aligned-token array; the two-card chain was oom-killed (2026-10-01 13:46; measured 13:53; fixed 13:55)

**What happened.** The arm D chain (main run on card 0, hold-outs on card 1) was killed by the memory daemon eleven minutes after
start: the main process had reached 56 GB of host memory and was still growing before any training, the hold-out process was
loading toward the same size, and the common-targets stage held 32 GB beside them. The 10:24 smoke on 4,000 rows had not shown
it: the footprint scales with the rows.

**Cause (per-stage memory stamps on the 4,000-row smoke, anonymous memory).** masks + means 2.6 GB → pinned vocabulary 3.2 →
part features 3.3 → directed table 3.3 → **invariance 8.5** → baselines 8.7. The invariance check called `reorder_tokens`, which
copied every ndarray in the tensor dictionary; a memory-mapped array is an ndarray, so `.copy()` pulled the whole aligned array
(4,000 × 1,089 × 1,024 int8 = 4.5 GB on the smoke, 33.5 GB on the 30,000 rows) plus the atom arrays into RAM, for a check that
runs on 32 images. The pinned-vocabulary count also materialised the whole training block of atom ids as int64 (5 GB at
30,000 rows).

**What changed.** `reorder_tokens_subset` materialises the 32 sampled rows only (the production path); `reorder_tokens` keeps
its interface for the tests but never copies a memmap (row overlay instead). The vocabulary count runs in 1,024-row chunks.
Every pre-training stage now stamps resident and anonymous memory into the log. Lesson: a memmap is an ndarray; any
`isinstance(v, np.ndarray)` copy or `v.copy()` over a tensor dictionary materialises it, and a smoke that is a fixed fraction of
the rows cannot show a footprint that scales with the rows — stamp memory per stage and read the full-row dry run before arming.
**Measured after the fix (full 30,000-row dataset, CPU dry run, 13:56–13:59):** anonymous memory masks + means 4.4 GB → pinned
vocabulary 4.5 → part features 5.4 → directed table 5.6 → invariance 5.6 → baselines 6.6 GB (resident 40 GB, of which 34 GB are
the memory-mapped aligned array's file pages, reclaimable and shared between processes). Before the fix the same point stood
above 56 GB anonymous and growing.


## 2026-10-01: region-dictionary fidelity reporting scope

A read-only code review found that the converged region SAE summaries labelled `eval_fvu_spatial_holdout` use exact per-row Top-K reconstruction (`sae_fitpath.py:329`, `sae.py:105`), while full-corpus codes use learned-threshold encoding with variable L0 (`s36_region_sae.py:563`, `sae.py:281`). The ratio denominator is centered on the first evaluation batch rather than the full evaluation mean; dead fractions use only the first 65,536 evaluation rows. Historical values are relabelled with their actual scope in RESULTS §8b; they are not correctly centered production-code fidelity or untouched-test estimates. No training or production code was changed. A bounded matched three-seed diagnostic found the threshold rule reconstructs better than Top-K on its 508 valid sampled tokens, so the reporting mismatch does not establish degraded production codes. Source evidence, limitations and next qualification: `v2/atom_readiness_review_20261001.md`. Existing geometry and masks remain unchanged.

## F50 — the atom-presence target let padding erase the first vocabulary atom's label (found by the 2026-10-02 review; fixed 09:57)

**What was wrong.** `losses` built the multi-hot presence target with `target.scatter_(1, idz, pos.float())`, where padding slots
are clamped to column 0 and carry the value 0. Whenever a cell's atom list held padding (or an atom outside the training
vocabulary), the 0 was written over the label of vocabulary id 1, so that atom was trained as absent in those cells. Reproduced:
ids [1, 2, pad, pad] → [0, 1, 0, 0, 0]. Every run of experiment 2 (arms A–D, all conditions) was trained with it. It is one
column of the vocabulary; nothing shows that it explains the content loss at the patch latent.

**What changed.** `model.presence_target` takes the maximum over duplicate columns; a regression test covers the review's case,
padding in every slot order and an all-padding cell, and asserts that `losses` uses the function. Runs trained before the fix are
the uncorrected generation; the corrected generation starts with S1 (registration Addendum 4).

## F51 — the validation stopping rule ended runs on mask-sampling noise (found 2026-10-02 10:55 on S1's first curves; fixed 10:57)

**What was wrong.** `train2.train_condition` scored validation under masks drawn afresh every epoch from the shared generator, so
the validation loss jittered by about ± 0.01 while its late decline was about 0.002 per epoch; with patience 4 and a minimum
improvement of 1e-4 the stop was decided by the jitter. Evidence: arm B's 25-epoch run stopped at epoch 19 (best 15, 1.291); the
corrected rerun, identical to it through epoch 15, ran to 35 (best 30, 1.259) and was still declining; arm C's corrected rerun
stopped at 19 (best 15, 1.302) where its 25-epoch run had reached 1.284 at epoch 24. Consequence for the existing generation:
arms A and B (stopped at 19 and 15 by this rule) and arms C and D (ran to the 25-epoch cap) were trained to different depths, so
part of every between-arm difference reported on 2026-10-01 / 02 can be training length. S1 inherited the rule and was voided.

**What changed.** Stop rule v2 (`--stop-rule v2`): validation under the same masks every epoch (generator re-seeded per
validation pass), lowest-loss checkpoint kept, stop after `--patience` epochs without a `--min-delta` improvement of the
reference; the record carries `stopped_by` and `stop_rule`. Legacy configurations are untouched, so earlier runs still resume.
A test asserts the deterministic validation and the record. S1b runs under it (registration Addendum 4a).

## F52 — `mapillary_sequence` pair rows carry the first frame's coordinate (found by the 2026-10-02 planning session; counted by the multilevel inventory 14:33)

**What was wrong.** Both rows of a `mapillary_sequence` sample pair (`unified_<A>_<B>_seq`) carry frame A's manifest
coordinate, so a frame exported only as the second frame of a pair has no coordinate of its own in the manifest. Counted by
the `mlaxes_20261002` inventory over all rows: 447,933 sequence captures have an own first-frame export; 371,445
exist only as a second frame, of which 313,549 match the Mapillary census (their manifest coordinate is 4.5–15.5 m
from their census position, median 8.5 m) and 57,896 do not. Own first-frame coordinates agree with the census
within 0.59 m (96.2 % of sequence rows within 0.5 m), which is what identifies the defect as the pair
export and not the census.

**What changed.** The multilevel-axes ledgers carry a versioned capture coordinate (`coordfix_v1` in `captures.parquet`: own
manifest coordinate, else census position, else the pair's first-frame coordinate labelled `pair_anchor`), with the raw
manifest coordinate, the census coordinate and the discrepancy kept beside it. The manifest is unchanged: products built from
manifest coordinates keep the pair coordinate for these rows (an error of at most 15.5 m). Receipt:
`graph_pipeline/outputs_v2_vitl_multilevel_axes_20261002/inventory_summary.json` (`coordinates`); numbers in RESULTS.


## F53 — s37 channel A averaged int8 region-axis codes without their scale (found 2026-10-11 by the space audit's verifiers; confirmed 2026-10-13 13:3x)

**What was wrong.** The corpus region-axis scores (`region_axes/scores/scores8_{raw,centered}.npy`, s35 `score --dtype int8`)
store `code = rint(value / scale)` with one fp16 scale per (frame, cell) in `scores8_*.scale.npy`. s37 channel A built the
frame-mean axis score of each caption frame as `S[gi].astype(np.float32).mean(1)` (`s37_region_terms.py:538`, module
`70d57ad0`), averaging the bare codes and never reading the scale, so each cell entered the frame mean weighted by 1 / its
scale. Within a frame the scales differ by a median factor of 6.4 (max/min over the 64 cells, first 20,000 rows). The axis
poles (top decile of each signed frame-mean score) and their term tables `axis_pole_terms_channel_a.parquet` (510 poles;
RESULTS §8c "126 poles have significant terms") therefore rest on mis-weighted frames. The atom half of channel A
(frame-max SAE activations), channel B (its poles use the fp32 fit-sample scores) and the agreement stage (atoms only) never
read this store. The four other readers of the store (`atom_field_aggregate.py`, `atom_field_fast_geometry.py`,
`atom_field_region_fit.py`, `token_axis_fast_summary.py`) apply the scale.

**How it was found.** The 10-11 multi-agent space audit proposed deleting the DISK_2 score store; both of its verifiers
refused because the store is the input of RESULTS §8c and noted the missing scale. Confirmed on 10-13 by reading the code
against the s35 writer (`s35_region_axes.py:995`) and the sidecar shapes ((16,576,564, 64) fp16).

**What changed.** `frame_mean_scores()` decodes `code * scale` before the cell mean and refuses an int8 store without its
sidecar; the battery gained test (f) (decoded means equal the float means, rel. error 0.005, top-decile pole frames Jaccard
0.99; bare codes 0.46; missing scale refused; fp16 store unchanged). Channel A is rerun with the fixed module on the same
dictionary (`conv`), vocabulary and settings as on 09-19, then `agree`; the 09-19 outputs are kept for the comparison in
`region_terms/_superseded_F53_20261013/` (driver `scripts/one_off/_run_s37_channel_a_f53_20261013.sh`; rc 0 at 15:40, module
`efc61c3d`, 4090).

**Consequence (measured, `region_terms/f53_comparison.json`).** Atoms: all 32,727 rows identical, still 20 with significant
terms, and the agreement summary is unchanged, so only the poles moved. Frames: the bare-code and decoded frame means
correlate 0.978 (raw) and 0.965 (centered) per axis at the median, but the top-decile frames that define a pole overlap only
0.74 (raw) and 0.67 (centered) at the median (Jaccard; range 0.41–0.83 and 0.53–0.81). Terms: poles with significant terms
126 → 111 (raw 68 → 65, centered 58 → 46); 103 are significant in both, 23 lost, 8 gained; 31 of the 103 keep the identical
significant set; top-10 ranked terms overlap 8 of 10 at the median; pole-term pairs 1,037 → 872; distinct significant terms
169 → 165 (15 only before, e.g. *pine*, *fir*, *evergreen*, *horizon*, *cloudy*; 11 only after, e.g. *wintry*, *two-lane
highway*, *window*, *person*). The leading terms are the same high-alpine family before and after (*rugged*, *rocky*,
*raw*, *altitude*, *high-altitude*, *peak*). RESULTS §8c now carries the corrected counts.

## 2026-10-07 — local-control finalization and pass-memory repair

The α=.5 and α=1 visual controls reached the registered convergence rule but failed the final orthogonality check at 1.31–1.72e-12 against 1e-12. The first recovery corrected W before resetting the tracker, so subsequent polar updates recreated the failure. The final-state recovery instead preserves the converged tracker and failed originals, applies a bounded symmetric correction, and reruns unchanged final checks and selection evaluation. It does not accept a failed control without verification.

The α=.25 control repeatedly saved a pass and then exhausted GPU memory entering the next pass. Inspection found that run_passes retained the preceding Stats arrays and W-dependent cache while allocating the next pass. A source-checked execution adapter deletes that consumed local reference after on_pass. Three-pass CPU outputs match exactly, GPU fixtures meet the existing sparse-atomic tolerance, and a weak-reference test verifies release before the next allocation. Four saved production passes are preserved; the unsaved partial pass is replayed at batch128 rather than batch8. Production outcomes remain in CAMPAIGN_STATUS and RESULTS. Instrument and proof paths: v2/local_control_repair_20261007.md.

**2026-10-07 12:18 CEST — local-control repair outcome.** All three matched controls finished: α=.25/12 passes, α=.5/21 passes, α=1/15 passes. The last control resumed from four saved passes, completed eight further passes with tested memory adapters, then used the same bounded final correction. All original final constraints and selection guards pass. Full hashes of final files and preserved originals, and unchanged converged trackers, verified in `v2_data/local_control_repair_20261007/all_controls_verified.json`. Accepted measurements are consolidated in `v2/RESULTS.md`; no interpretation or downstream-release claim follows from this numerical completion.


## 2026-10-07 — environmental metadata semantics and support repaired before human-study selection

The source/protocol audit found that the file named `noas04_landuse_codes_lv95.tif` contains NOLC04 land cover. The empirical settlement class set and 20–44 agriculture range previously used with it were not valid land-use masks. The old municipal urban-green percentage also sampled individual NDVI pixels on that incorrect mask; it is excluded from the new consumer registry, not treated as the published LABES estimator. Actual AS4/AS72/LC27 source classes and their observation dates now support explicit membership and neighborhood measurements. Internally masked infrastructure-class zeros remain missing; categories1–4 remain nominal.

The agricultural diversity source is `SUM_KULT_6` (XML `SUM_KULT_67YN`), not `DURCHSCHNI` or the all-category `FREQUENCY`. LABES8 measures the distance from an outside-zone observation point to the nearest building; it does not identify the nearest building as outside the zone. The 319 invalid zoning polygons require conservative unknown-membership envelopes: excluding their geometries alone cannot prove exterior membership. The final `zoning_validity` sidecar withholds affected distances. Fragment/barrier states remain explicit. Weighted survey context now uses SAV `gewicht1`, dated2020boundary keys, item denominators, respondent support and conditional—not design-based—bootstrap intervals. Education codes are bounded classes, not counts or continuous scores.

Original datasets and completed first-tranche files remain immutable. Their current eligibility is controlled by the field registry linked from `v2/environment_metadata_readiness_20261007.md`. This changes metadata interpretation/preparation, not the running visual model, public website or any accepted site panel. Output generations, execution state and verified counts are in CAMPAIGN_STATUS/RESULTS. Failed ingestion attempts (string region keys, nullable Arrow conversion, malformed Wikidata coordinates) and the tree-label correction (full botanical names instead of genus-conflating epithets) retain their code/receipts under the completion generation's `failed_attempts/` directories.


## 2026-10-07 — LABES31a access label invalid in the legacy image sidecar

During canonical-coordinate resampling, the primary LABES31a protocol and native code counts showed that `gew_inreg_2020.shp` contains accessible and inaccessible stream segments. The legacy `labes_ind31a_gewaesserabschnitte_frei_begehbar` configuration applied no `komb1` filter and omitted the separate riverbank/lake-shore file. Its values cannot be interpreted as distance to freely walkable water and are excluded from study predictors. The old field remains in immutable raw sidecars solely as provenance. New fields explicitly filter accessible codes100/101/102/110/111/112, and distinguish near-path codes110/111/112, using both native layers. Source/protocol, known-answer tests and execution are registered in `v2/human_study_completion_extensions_20261007.md`; production outcome belongs in CAMPAIGN_STATUS/RESULTS.

## 2026-10-08 — native polygon-query concurrency and Zürich survey labels

The national point-context process aborted during municipal-WUP matching with `tcache_thread_shutdown(): unaligned tcache chunk detected`. Its source polygons had been prepared once and queried concurrently. GEOS documents prepared geometries as unsafe to share for concurrent queries ([upstream issue825](https://github.com/libgeos/geos/issues/825)); this is a concrete unsafe path, though the allocator message alone does not identify the corrupting instruction. Both point-polygon stages were archived under `point_context_polygon_attempt1` and rerun with one worker. Unprepared STRtree distance stages remain separate. All16 reference joins are recomputed in `reference_context_v2` with one worker. The original core canonical/historical polygon joins were already serial. Source geometries and membership rules are unchanged; the conda environment and Claude's jobs are untouched. Full output comparisons and acceptance belong in the national receipts and RESULTS.

The Zürich survey CSV already contains response text. The initial optional survey extension misnamed that text `response_code` and tried a forward numeric-code lookup, leaving267,405 labels unmatched. `zh_survey_context_v2` retains the native values and labels, reverse-maps only unique codebook matches, and preserves unrecognized values explicitly. All295,348 existing distribution rows have identical weights, counts, shares, support and standard errors;176 support/category rows share the single unmatched native label “Genossenschaften”. No fuzzy code is assigned. The initial extension is preserved and superseded for label/code consumption; the LABES survey is unaffected.

## 2026-10-08 — national geometry enclosure interruption

The first national vector-neighborhood run stopped at its numerical lower/estimate/upper ordering assertion after451 completed tiles. The next tile in iteration order,317/147, passed a standalone rerun; the exact original offending query was not retained, so its cause remains unestablished. The original instrument and its input binding were preserved. A diagnostic resume wrapper records the complete grid/query inputs if the assertion recurs; it does not relax tolerances or alter measurements.

Independent direct Shapely queries passed433 area/length enclosure comparisons across39 location–radius queries, including a dense urban engineering tile. A serial regeneration of every field for all14,719 captures in tile317/147 agreed with the resumed production outputs across8,743,086 scalar comparisons (rtol1e-12, atol1e-7). These checks support the resumed outputs but do not retroactively explain the original failure. The final national verifier additionally checks all numerical bound pairs, the partition of building-record areas into13 known-period and three unresolved categories, and union area ≤ summed record area. Receipts are `geometry_diagnostics/direct_geometry_validation.json` and `geometry_diagnostics/serial_repeat_validation.json` in the national generation; full-population acceptance is recorded separately in RESULTS.


## 2026-10-11 human-study selector audit

Review of Claude's 10 October proposal reproduced the saved matrix and criterion but found three implementation/reporting defects: five pairs could silently use a different image-score recipe when the declared primary score was missing; temporal environmental fields came from nearby captures rather than the actual comparison position; and most reported temporal alternatives were image matches at the same place. These paths are corrected and regression-tested. The earlier result's unsupported “optimal/best separates” language and incorrectly attributed current-panel border/population receipts were removed. Original proposal and matrix remain comparison artifacts. Current accepted numbers and qualifications have one home in `v2/RESULTS.md`, “2026-10-10 study-panel proposal; independently audited 2026-10-11”; detailed receipts are in `DISK_4/study_panel_20261010/audit_20261011/`. The private Claude artifact was not edited.


## 2026-10-14 — withdrawn human-study thematic selection

User rejected thematic LOWLAND/LAKE/ALPINE grouping, fixed single-site anchors, and the 80,726-nominee restriction. Replacement must search every eligible frozen scored capture with all six single-image slots free. Numerical calculations remain historical diagnostics, not an accepted selection.

## 2026-10-14 — human-study options revised from full-image discovery

Completed scope: three whole ten-image candidate sets, not final participant stimuli or a validated human-information optimum. All6,605 controlled combinations contributed exact-image role nominations; environmental/comparator additions produced80,726 capture candidates. Two unrestricted/conditional photographic review rounds precede84 explicitly purpose-constrained combinations with fixed reviewed urban, village-fringe and woodland anchors. The final anchors and small reviewed pool are purposive, disclosed restrictions; all-corpus nomination is not exhaustive combinatorial selection.

LOWLAND balance/range0.246973/0.861513; LAKE0.211655/0.900928; ALPINE0.245704/0.934707 under the shared new scale. These are design proxies. Exact-coordinate recomputation changes balance by at most0.000017508. All selected singles use Apple and four supported views, limiting provider mixing but not establishing cross-provider robustness. A six-single descriptive support-covariate check reduces its separate minimum-eigenvalue diagnostic from0.180360 to0.170249,0.177806 to0.159462, and0.145049 to0.145039 respectively; this is not the ten-image objective or an independent-dyad inference.

Depth-one nomination retains46,106 captures versus80,726 at depth two; four conditional one-site best numerical replacements agree. Several stable numerical choices remain photographically unsuitable, so this limited sensitivity does not validate the score. Post-selection exact-image audit finds1,995/2,316/2,533 overlapping controlled combinations with joint/A-only/B-only views at three distinct selected captures. These counts are descriptive, not independent patterns or semantic confirmations.

Each option preserves the exact approved Hombrechtikon/Worben pairs. Eight/nine/eight of its ten slots have verified full panoramas; unavailable exact provider IDs use labelled archived-view fallback. No nearby substitution. All30 displayed slots, image hashes, six-single uniqueness and pair order verified; whole-set image overviews visually reviewed. Browser preview was blocked by local-file policy. Exact field access, permissions, contemporary recording conditions and final recapture scores remain unresolved. Canonical EPSG:2056 coordinates, per-site roles/limits, alternatives and provenance are in the report.

Receipt: `outputs/human_study_20261001/image_discovery_reselection_20261014/COMPLETION.json`; report: `outputs/human_study_20261001/image_discovery_reselection_20261014/whole_sets/SET_OPTIONS.html`; detailed evidence is hash-bound in that receipt. Local CPU, no new representation fit, geometry run, GPU, cloud spend or public deployment.


## 2026-10-14 — human-study restricted-pool recommendations superseded by full-database delivery

The themed LOWLAND/LAKE/ALPINE and earlier SET06 recommendations did not satisfy the user’s required full eligible-database search with all six singles free. Their numerical calculations and media remain historical evidence, but they are withdrawn as current recommendations. Completed correction accounts for all9,570,939 scored captures in each final pass, applies the reused whole-stimulus eligibility with disclosed exclusions, and verifies three photographed, one-exchange-stationary options. Exact photo corrections override municipality proxies; built/population coverage probes are declared sensitivities rather than semantic definitions. No global optimum or human-power claim is made.

The earlier evidence memory failure was confined to redundant frozen-head verification; completed search results were unchanged. Identical primary evidence was reused with bound identities and independent new pass/scalar checks; alternative evidence completed within the adjusted memory cap. The publication copy explicitly excludes the underground-garage record from Hombrechtikon’s1,307m² housing ground-area proxy, preserving the construction audit’s distinction from visible change.

Current release: https://landscape-signatures.com/tool, deployment80a0c673. All88 live media hashes, complete-set UI and unrelated site/archive preservation verified. Receipt: `outputs/human_study_20261001/full_database_sets_20261014/COMPLETION.json`. Superseded result/status text: `v2/archive/human_study_selection_superseded_20261014.md`. Field reconnaissance and final participant stimuli remain separate.

## F54 — saved row ids in the Biel field evaluation / bank files are views onto reused reader slots (found 2026-10-16 10:1x by the improvement engineering's cache stage; Claude, "Biel Study" session)

**What was wrong.** The frozen prefetching reader (`process_v3_reader.ProcessPrefetcher.batches`, run tools of `v2_data/biel_full_local_20261013_r2`) yields each batch as numpy VIEWS onto one of `depth` shared-memory slots and reuses the slot once the consumer has moved on. `biel_field/evaluate.py` kept `bn['rows']` by reference past the iteration (`collect`: `put('rows', bn['rows'])`; `bank_collect`: `rs.append(bn['rows'])`) and concatenated at the end, so the saved `rows` arrays of every `evaluation/<run>/predictions_val.npz` and `bank_train.npz` of the engineering generations r1–r3 and of the 2026-10-15 campaign hold the last eight batches' rows repeated: 256 unique values instead of 41,421 (predictions) and 8,000 (bank). Every other saved array was already a copy (device tensors brought back with `.cpu().numpy()`, identities from `Contract.extras`, which indexes fresh arrays), and every computation used the batch inside its own iteration, so **no score, interval, calibration, reference or reproduction number is affected**. What is wrong: the row ids listed under `worst_reconstructed_rows` in each `scores.json`; the row ids of the exported retrieval bank (`export.Inference` reads `predictions_val.npz`), hence the `row` fields of neighbour / text items in `export/inference_smoke.json` and in the API answers (their coordinates and capture ids are right; the row labels are not).

**How it was found.** The 2026-10-16 cache stage (`biel_field/codes.py`) checked the rows that came back against the rows it requested and refused the chunk; the same pattern in the evaluation collectors was then checked on the campaign files (`np.unique(P['rows']).size == 256` for all four production runs and both file kinds).

**What changed.** The collectors and the cache copy the row array at the batch (`np.array(bn['rows'], copy=True)`; the bound code hashes change with this generation). The campaign files are preserved unmodified; the row sets are recovered exactly from the seeded cohort definition (`evaluate_stage`: `rng(seed + 2)`, validation cohort = sorted draw of all 41,421 validation rows, bank = sorted draw of 8,000 training rows; the collectors iterate the sorted cohort and the reader yields in submission order, so saved position i belongs to recovered row i) and verified against the hashes recorded in each `scores.json` (`cohort.val_rows_sha256`, `cohort.bank_rows_sha256`: all four runs match): `v2_data/biel_field_engineering_20261016/campaign_rows_recovered/{<run>_val_rows.npy, <run>_bank_rows.npy, recovery.json}`. Row-labelled outputs of the completed campaign (`worst_reconstructed_rows`, smoke-test neighbour rows) are to be read through the recovered arrays; the old realcheck already copied batches explicitly (`np.array(v, copy=True)`), which is why the certification passes never saw it.


## 2026-11-30 — Map-export analysis scope correction

The local pair-ranking AUROC was removed from accepted v2 results after the user identified that it answered the wrong question for the requested STL spatial-concordance figure. This is an estimand/scope correction, not a demonstrated arithmetic failure. Exact withdrawn text and the other superseded export attempts are preserved in [the v2 archive](v2/archive/map_export_analysis_superseded_20261130.md); the corrected, independently verified established-instrument comparison is in [v2 RESULTS](v2/RESULTS.md).


## 2026-12-23 — Workstation feasibility provenance corrections

The MoGe t1369/refine-1 paragraph in v2 RESULTS attributed 28.9/30.9/30.4 images/s to the RTX 5090. Its bound `graph_pipeline/outputs_v2_vitl/attention_lane/depth_reliability_t1369_r1/speed_bench.json` explicitly names RTX 4090 (SHA256 `dedc8d5f0c46f82c19ee44c13ba21e4216598bbece66767e58e38532868d85ff`). The card label is corrected; numerical results and their preloaded-input scope are unchanged. The older 5090 benchmark used a different refine configuration and cannot supply this label.

The second October21 geographic campaign's development-selection heading and prose still described its final reserve as unopened. The later frozen `FINAL_E.json` exists, schema `national-final-e-v2`, timestamp 2026-10-21 18:59 UTC, SHA256 `1569c5491dc70fb312850654de477ad63ebda7e71196f34da2969520f2cfacd4`. The stale status is removed and the valid development estimates retain their development-only interpretation with a pointer to the subsequent final artifact. No protected test was newly evaluated or used to tune this plan. No new final accuracy estimate is certified by this documentation correction.


## 2026-12-28 — Incomplete mapped-type variance and overstated replication

The September external-evidence Q4 paragraph treated sums over supported categories as complete within-type variance, and described split-half agreement as reproducible structure inside every reference category. Independent review of the retained aggregate JSON found only 28/39 STL, 37/55 Agroscope and 22/24 OPAL-sub categories carrying within-variance statistics. The current producer skips categories with fewer than 200 cells or fewer than 50 in either half before writing that statistic. The omitted contributions cannot be recovered from the reported sum or assigned to between-type variance.

The current producer also subtracts the pooled category mean before both half-SVDs. Shared centering can contribute a common mean-contrast direction, so the angles do not by themselves establish independently replicated within-category variation. The saved producer hashes differ from the current file; no exact historical source was recovered in its Git path history. The source concern is therefore qualified as current-source evidence, while the incomplete category counts are directly established by the retained outputs.

The accepted RESULTS paragraph now gives the supported counts and partial contributions, removes the complete-decomposition and universal-reproduction claims, and requires independent centering and held-out excess over pooled/spatially matched alternatives. Original aggregates and historical source are preserved. No features, protected outcomes or imagery were read. Root evidence: `/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/publication_alignment_20261228/root_variance_review.json`.

Withdrawn paragraph, preserved for forensics:

> **Within-category structure.** After each category's mean, 58–76 % of the cell variance stays inside categories (sum over categories: STL 0.60, Agroscope 0.58, OPAL sub 0.68, biogeo-12 0.73, Naturraum 0.75, biogeo-6 0.76, OPAL main 0.76). The leading within-category direction carries 0.33–0.39 of a category's variance (medians), and the within-category top-4 subspaces reproduce across spatial halves with median principal angles of 4.5–10.8° (maximum 25° for one OPAL subregion; 2 of 24 Fribourg categories and no Zug category have enough cells for a split): reproducible visual structure inside every reference category. Our 5-km / K = 50 regions lying ≥ 80 % inside one category: 2 for each 5–6-category layer, 0 for every finer layer.


### 2026-12-29 — Qualify the September Q2 isolated-category-increment interpretation

The STL saved Q2 JSON retains spatial R²0.35994156 and joint R²0.39988237. The difference remains a reported model comparison, but attributing all of it specifically to expert categories was not established. The current producer also learns a multivariate calibration of spatial predictions in the joint arm, with self-including training spatial predictions; its source hash does not match the historical result receipt. This is not proof of the historical executed code. The isolated-increment wording in RESULTS was withdrawn, numerical values and artifacts preserved, and no unrelated analysis rerun. Current-source and historical-result hashes plus the scope of the finding are bound in `/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/qualification_gap_resolution_20261229/evidence.json`.

## 2026-12-29 — Harvested panorama repeatability admitted without orientation qualification

User identified different-facing crop risk and corrected the proposed metadata remedy: heading metadata is unreliable/incomplete. The expansion collector uses fixed raw panorama yaw grids; the earlier matched renderer explicitly recorded non-certified world directions and permutation-only pooling invariance. The scientific coordinator nonetheless admitted repeatability from positive contrast summaries and arithmetic replay. Neither four-view pooling nor eight-view horizon coverage guarantees rotation invariance. Actual effects of direction mismatch remain unmeasured; this is an uncontrolled measurement condition, not proof that all observed effects are caused by rotation.

Withdrawn: place-repeatability interpretation of the 83-comparison expansion and preceding 19-comparison harvest pilot. Their accepted RESULTS entries were removed; current reports and machine checkpoints now point to `v2/panorama_repeat_orientation_withdrawal_20261229.md`. Original reports/checkpoints remain byte-identical in the evidence directory and Git history. Numerical outputs, descriptors, calibrated views, metadata and original images are preserved. No rerun or heading-based correction was launched. The independent numerical replay did not inspect image correspondence; its PASS was wrongly treated as sufficient scientific admission. Image-verified comparability is required before a corrected claim.

## 2026-12-30 — Task 7 compared different decoded pixels and processing contexts

The first retained-token national score comparison checked matching JPEG file hashes and teacher-archive identities, but did not check whether the reference route and teacher decoder produced the same RGB pixels. They did not: the standard Pillow/JPEG and teacher Pillow/libjpeg-turbo environments differ on 12–15% of channel values in these three views. The original producer also scored four views together, whereas the attempted bridge consumed three individually extracted teacher views. The earlier same-input interpretation was unsupported.

A controlled diagnostic now separates pixel decoding from processing context. Under one runtime, exchanging only decoded pixels produces score differences on the order of 0.0045. Canonical four-view and single-view vision tensors are bitwise equal, but downstream pooling/scoring changes slightly with batch size: the three-view bridge misses the unchanged 1e-6 threshold on one face. Keeping canonical pixels and the original four-view scoring context reproduces the saved reference within 4.47e-8, with exact exterior masks and evidence. The remaining teacher-runtime discrepancy is not attributed entirely to decoding. Claude Fable independently replayed the saved-array contrasts and accepted this narrowly revised input contract.

The new [repair report](v2/task7_repair_20261230.md) distinguishes that contextual reproduction from the old failed teacher fixture. The original three evaluated faces, reference and tolerance remain fixed; face 0 is numerical context only. The repaired runner rejects unmatched decoded-pixel provenance before GPU work. Original data and failed comparisons are preserved; no accepted scientific result is withdrawn by this engineering diagnosis, and national portability is not certified.

## 2026-12-30 — Step 9 cache adapter: physical orientation was not established by arithmetic replay

The first cached-panorama adapter mixed an image-down renderer convention with an up-positive descriptor convention. An independent replay reproduced the resulting cell moments but initially changed a correct top-positive assertion to agree with the implementation. That replay established arithmetic agreement only; its physical-geometry acceptance was wrong and is revoked. Subsequent comparison with graph endpoint coordinates exposed the discrepancy before any landscape effect or population inference was accepted. The nominal cell-center coordinates also omitted the original renderer's half-pixel indexing offset.

The corrected mapping is checked directly against the producer pixel rays and the explicit transform `(x,-y,-z)`, with top/bottom and left/right physical anchors. The maximum Cartesian discrepancy over all faces at grid sizes 1, 8 and 33 is 5.00e-16. Prior derived packets, moments and replay evidence remain in the Step 9 cache evidence directories `readout/pre_zup_fix/`, `readout/pre_halfpixel_fix/` and the independent review archive. Native measured values are unchanged. The [cache-readout report](v2/step9_cached_panorama_readout_20261230.md) owns the final execution/review status and remaining physical crop-phase limitations. No accepted landscape finding changes.

Two earlier full-cache attempts also stopped on adapter schema errors: a support-count field was read from the wrong metadata record, and the observed `indeterminate` depth category was omitted from an assumed enum. After those failures, the coordinator admitted a changed completion path: retain selected raw packets before computing descriptors, reuse unchanged file-identity bindings with prior digests, and perform corrections on the small packets. The failures and incomplete resource metering remain explicit; later successful arithmetic does not make the failed attempts compliant successful runs.


## 2026-12-30 — Biel neighbour-only inference did not test added network information

The user clarified that pedestrian relationships should be added to the existing panoramic representations, with relationships across places/scales serving observer-anchored maps of Switzerland. The published neighbour-only mixture comparison (51adcae) instead scored network neighbour mixtures against matched straight-line mixtures as descriptions of a local vector. Its checked arithmetic is retained, but its use as an assessment of the requested added-information mapping target is withdrawn. A stronger neighbour-only test would still miss that target. Outcome-aware Fable review also identified weak realised contrast after matching; the corrected design review explicitly retained local X. The finite successor constructed the additive Biel observation/relationship/context scaffold and directly checked its changed numerical paths. See `v2/biel_additive_mapping_20261230.md` for accepted evidence and scope, and `v2/biel_additive_mapping_contract_20261230.md` for the construction target. No negative scientific conclusion about network information follows, and no national or all-family completion is claimed.
