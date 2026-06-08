# Audit of `pipeline_run_summary_1.md` — Scientific-Validity Review

> ⚠️ **MAJOR REVISION (2026-06-05 — see F8 at the end).** This audit verified that cross-backbone
> comparisons join *by image_id* and endorsed them — but `image_id` itself was not a stable key:
> the extractors wrote different within-shard row orders, so the same image_id names DIFFERENT
> physical images across backbones (and 7B's own meta columns were misaligned with its own rows by
> a third, independent layout bug). **The cross-backbone findings endorsed below — "NOT
> model-invariant", "candidates are backbone-specific", cross-backbone AMI 0.05, Jaccard 0.000 —
> are WITHDRAWN**: after the verified row-map fix, cross-backbone Leiden AMI = **0.6838** (~76% of
> the seed ceiling) and the backbones share manifold geometry (CKA 0.90, pair-Spearman 0.91).
> Within-backbone findings (F1–F7 fixes, continuum verdict, ID, seed stability) are unaffected.
> Details, evidence, and the repair: **F8**; corrected numbers: `pipeline_run_summary_1.md` §5/§5b.

**Date:** 2026-06-04 (F1–F7) · **revised 2026-06-05 (F8)**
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

**The core engineering is sound, and the *qualitative* headline conclusion is well-supported —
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

**What this means:** the dissertation-level story the summary tells — *"DINOv3 landscape structure
is a low-dimensional continuum; Leiden communities are gradient slices, weakly stable across k/graph,
~~and NOT model-invariant across backbones~~"* — is **correct and supported by multiple independent,
soundly-computed signals** *for its within-backbone parts*. **[F8, 2026-06-05: the "NOT
model-invariant" clause is WITHDRAWN — it rested on the scrambled cross-variant join; corrected,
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
  defensive choice — an unsorted row would silently undercount). Leiden (s06) and the resolution
  sweep are standard. Verified: native1280 res 0.25→4.0 = 33→65→103→182→314 communities, 0 singletons;
  `mutual`/`mutual_snn` fragment to ~61–63k communities (`s06_leiden.log`). The "snn_jaccard@k=100 is
  the defensible reference graph" conclusion is well-earned.
- **Intrinsic dimension ≈ 12–14.** `clusterability_report.json`: 12.39 (native4096), 13.85
  (native1280), full-data TwoNN on all 7.2M points. The near-duplicate masking (`tol=0.05`, sitting in
  the empty bimodal gap between the ~0.01 duplicate spike and the ~0.5 manifold scale,
  `s07g_clusterability.py:49`) is well-reasoned and only drops ~0.01% of points. **Strong, valid
  evidence of a low-dimensional manifold** — the single most important clusterability fact, and it is sound.
- **Seed stability.** Recomputed seed-vs-seed0 ARI from the label files: 7B = [0.78, 0.75, 0.82, 0.84]
  (mean 0.80); native1280 = [0.88, 0.75, 0.81, 0.85] (mean 0.82, matches §2).
- ~~**Cross-backbone non-correspondence.** §5's "7B-c110 vs ViT-H-c97 Jaccard = 0.000" comes from a
  correctly image_id-aligned comparison (`s07e` `_align_to`, `s07e_cross_method_consensus.py:108`). The
  *direction* of the conclusion (candidates are backbone-specific) is sound; only the pooled consensus
  scalar (F5) is questionable.~~ **[OVERTURNED 2026-06-05 — F8.]** The audit verified the join *used*
  image_id but not that image_id *names the same image* in both manifests — it does not (zero shards
  share row order). Corrected cross-backbone Leiden AMI = 0.6838 (was 0.0507); the "backbone-specific"
  direction was the artifact.
- ~~**Nuisance control.** AMI(cluster, nuisance) ≈ 0.006 max across source/UGC/image_type/suffix/month
  for both backbones; 0/116 and 0/103 flagged confounded. The gate is non-binding **because the data
  are genuinely not capture-driven**, not because the test is broken. Sound.~~ **[INVALIDATED
  2026-06-05 — F8 Layer 3.]** The nuisance labels themselves (source/UGC/type/suffix; pano_id) were
  misaligned with the rows they describe on BOTH backbones (7B by the enrichment-layout bug; vith
  doubly, via the scrambled copy) — misalignment *deflates* AMI, so "not capture-driven" was not
  established. `s11b`/`s11c` re-run on the repaired manifests; verdict pending.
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
(`rigor.py:415`) finds the largest gap in the full sorted death array — which is unavoidably the jump from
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
  `n_components_raw − 1` bridge edges (or all `mst_weights > 2.0` for a cosine graph — they cannot be real).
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
cluster-mean centroids. Measured `mean_top_responsibility` median is **0.188** (7B) / 0.212 (ViT-H) — i.e.
the gate is *far* from trivially satisfied and is set right in the steep part of the temperature response.
The `density_recovered` gate needs a **single** HDBSCAN setting with best-Jaccard ≥ 0.5 **and** member-noise
≤ 0.5; but HDBSCAN on this continuum is bimodal (EOM → 2–5 mega-clusters with low noise but ~0 Jaccard;
leaf → 94–98% global noise; see `hdbscan_noise_summary.csv`), so the joint condition is structurally hard
and only the few Leiden clusters that coincide with a dense leaf mode pass.

**Diagnosis.** The candidate **count** is the product of three arbitrary, **uncalibrated** thresholds —
`temperature=0.1`, `tau=nu=rho=0.5` (all round numbers, `config/candidate_signature_criteria.yaml:65`) —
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
- Separately: the `modally_separated` metric is mis-named — it checks that a point's **max** responsibility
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
old PCA-256 file (157 clusters, from the superseded "157 communities" run) already existed, so s12 skipped —
and the tag-aware reference-column fix below it (`s12_external.py:151`) never executed. The ViT-H run
produced the correct file only because its output dir was fresh. Then `s14_final_assembly.py:177` merges
the 157-row table onto the 116 native clusters **by `cluster_id`**, so native cluster *i* silently inherits
PCA-256 cluster *i*'s STL profile — a **different physical cluster**. Every cluster-level STL descriptor in
the 7B master is therefore mismatched-cluster data. (The candidate flag is unaffected because the STL gate
is inactive; the corruption is in the *descriptive/interpretive* STL columns.) The summary already lists
this under "remaining work," but the artifacts on disk are wrong **now** and should not be reported.

**Fix.**
- Make the s12 checkpoint **tag-aware**: write `external_validation_summary_{tag}.csv` (or stamp the active
  tag/cluster-count in the file and re-run if it doesn't match). This is the same class of bug the memory
  note "Audit ALL steps for REF_PCA" warns about — s12's *column* read was fixed but its *checkpoint* was not.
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
label — **not chance-corrected**.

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
`dip_nn_distance = null` — the dip was **never recomputed** after `diptest` was installed (§6 says it's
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
  true (those *named* gates are TBD) but misleading — the same signals enter through `negative_control_qvalue`.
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

- **Continuum verdict (§3): CONFIRMED and *strengthened* after fixes.** ID≈12–14, seed-stable but
  k-/graph-unstable (median k-stability 0.59, graph 0.45), 95% soft-ambiguous (s07h), HDBSCAN 63% noise,
  and — once F1 is fixed — H0 gap_ratio ≈ 0.03. Every *soundly-computed* signal says continuum. The only
  signals that said "archipelago" (H0 gap, dip-rejects-unimodality) are the two artifacts F1 and F6.
- **"1 candidate signature" (§4): NOT defensible as a number.** It is a threshold artifact (F2). The honest
  version is "essentially no Leiden community is robustly recovered as a discrete density+modal peak; the
  exact count is threshold-dependent." Direction = fine; the integer = remove.
- ~~**Model-invariance (§5): direction CONFIRMED, scalar NOT.** Backbone-specific candidates (Jaccard 0.000)
  is a clean, valid result. The pooled consensus 0.306 / "0 ≥0.8" should be replaced with chance-corrected,
  per-axis numbers (F5).~~ **[OVERTURNED 2026-06-05 — F8: direction NOT confirmed either.** The Jaccard
  0.000 was computed over scrambled image pairs; corrected cross-backbone Leiden AMI = 0.6838.
  Candidate correspondence recomputed 2026-06-06 (corrected alignment, 7.12M confident rows): 7B
  candidate c110 ↔ vith c93 **Jaccard 0.958** (scrambled best-match 0.124) — the candidate has a
  near-twin in the other backbone; the "backbone-specific" direction is overturned.]
- **7B STL profiles (§4/Output): currently INVALID** (F3) — do not report 7B `dominant_typology_*` until
  s12 is re-run.

In short: ~~**no result needs to be retracted as a wrong scientific conclusion; the *thesis* survives.**~~
**[Revised by F8: ONE scientific conclusion WAS retracted — "candidates are backbone-specific / not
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

**Layer 1 — positional `image_id` is not a cross-variant key.** `extract_7b_embeddings.py` appends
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
withdrawn** — geometry AND (corrected) partitions are shared; the residual gap is real but modest.

**Layer 2 — vith16plus sidecars were copied through the Layer-1 join.** The vith
geodata/LABES/nuisance columns were "remapped from 7B by image_id": 300/300 sampled vith geodata
values equal the 7B value at the *scrambled* partner; within-same-coord-group consistency ≈ 20/236
(chance) for road-distance, elevation, slope. ⇒ every vith row carried another image's location
metadata.

**Layer 3 — 7B's own meta was misaligned with its own embeddings.** `scripts/legacy/enrich_manifest.py`
assumed `.pt` rows were ordered `[all img1s | all img2s]` per shard (its own comment) — the real 7B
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
- *Invalid & re-run queued:* `s11b` nuisance control (both backbones — including this audit's §2
  "nuisance AMI ≤ 0.006 / 0 confounded" endorsement), `s11c` location-weighted (pano_id burst keys
  were broken), vith `s11` (geodata-fed dominant-category/purity/canton enrichment), vith `s13`,
  the `s07f` nuisance-coupling pillar (composite input; its cross-variant centrality was merely
  ABSENT — a length guard skipped cross-variant configs — never wrong), both `s14` masters' merged
  nuisance/geodata/LABES/consensus columns, and all cross-backbone consensus numbers (corrected
  `s07e` re-runs in flight). The bidirectional phase-1 checkpoint's retrieval@1 ≈ 0.50 used a
  pano_id-keyed train/val split → near-duplicate leakage; unreliable until re-split post-repair.
- *Unaffected:* embeddings, s01-native coords/`source_dataset`, ALL within-backbone
  clustering/stability/topology/ID results (F1–F7 fixes included), 7B geodata + LABES, 7B `s11`,
  7B `s13`, `s12`/`s12b` STL (coord-driven), within-variant `s07f` pillars except nuisance.

**Lesson for future audits:** verifying that a join *uses* a key is not verifying that the key
*means the same thing* on both sides. The audit checked `_align_to` joins by image_id (F5 follow-up)
and stopped there; a 30-second coords-equality probe across variants would have caught all three
layers. That probe is now institutionalized (the rowmap's exact-coords criterion and the repair's
V1–V3 gates).
