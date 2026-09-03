> **FROZEN v1 RECORD** (moved to `v1/` on 2026-09-02). This is the v1 finding, valid until v2 validates; it is NOT a live document. Live state: [`v2/README.md`](../v2/README.md).

# Visual Landscape Embedding Analysis — Run Summary

> **VLM REFRESH COMPLETE (2026-07-04 19:54, `VLM_REFRESH_DONE.marker`, health-gated).** The whole
> characterization layer was re-named from QC-cleaned samples after the v1 axis names proved
> capture-artifact-contaminated (`results_1_audit.md` **F10**). Delivered: 32-axis atlas (axes
> 1-16 identity-gated at corr +1.000000) + 32 ICA axes + 48 AA archetypes + 116 communities +
> expanded modes = **300 parts / 50,531 caption-set images**; Stage A **109,441 good captions**
> (gemma 98.0% / qwen 93.7% good-fraction) via the 2026-07-03 **batched captioner** (7.8×/6.9×
> measured); Σ = 300 syntheses + 295 agreements + 32+32 contrasts; Stage B re-grounded on the
> 32-axis projectors: **136,215 region captions over 300/300 parts, cross-backbone agreement
> 0.430** (budget top-24/part); consensus concepts `pole_terms.json` (287 parts, 4 lens-suspect);
> line-bow lens audit = no radial signature in any provider. Webapp payloads refreshed + gated
> (32/32 axes, 32/32 ICA, 48/48 AA named; artifact badge on the tunnel community); v1 artifacts
> superseded + removed. Wall-clock 2026-07-02 19:45 → 07-04 19:54 (~2.0 days).
> **WS3d causal gate DELIVERED 2026-07-08** (`ws3d_causal_ablation.py`, auto-fired behind the
> bidir GPU chain; 57,458 7B ablation forwards): **20/32 axes SALIENCY_CONFIRMED** (Stage-B
> regions causally load-bearing), **69/296 powered concept tests CAUSAL_CONFIRMED** (median
> 0.47σ, specificity 4.1×), **50/125 poles ≥1 confirmed defining concept**; 185 global-form
> terms NOT_LOCALIZABLE by design; verdicts merged into `pole_terms.json` (`causal` fields).

> **STATUS (2026-07-06).** Both DINOv3 backbones are clustered and validated end-to-end on the
> canonical raw-graph pipeline; the **continuum verdict is now triangulated by four independent
> instruments** (§3): the dip is unimodal, H0 persistent homology is one connected piece (post
> bridge-edge fix), HDBSCAN noise ~63%, and the **rebuilt density-mode-persistence gap (V2) finds 0 persistent modes on
> all three backbones** (`native4096` gap −12.49 / `native1280` −14.31 / `native1664` −15.61,
> k=100, none fire — representation-general). Intrinsic dimension **~25 / ~20 / ~13**
> (7B / ViT-H / V-JEPA2; bias-robust `s07m` consensus 2026-06-10 — the neighbour-MLE ~7–13 sat
> pinned at the Eckmann–Ruelle resolution ceiling). The Leiden communities are read as **modes *within* a gradient**, with the
> per-community defensibility handed to the cross-paradigm gate.
>
> Cross-backbone (corrected alignment, §5): Leiden **AMI 0.68** (~76% of the seed ceiling) with
> shared geometry (CKA 0.90, pair-Spearman 0.91). The **third backbone, V-JEPA 2.1 (`native1664`,
> a different representation FAMILY)** gives a graded concordance ladder — within-DINOv3 CKA 0.90 /
> AMI 0.68 vs **DINO↔JEPA CKA 0.47 / AMI 0.53**, with the leading ~32-D subspace still ≈0.90: the
> **low-dimensional continuum is representation-general**, fine cuts increasingly model-specific.
>
> **Compute complete (2026-07-04).** The end-to-end finish ran as ONE strict-sequential driver
> (`graph_pipeline/_finish_all_sequential.sh`, systemd `--user` unit `finish-all`) after the earlier
> parallel self-healing lanes were abandoned for mis-sequencing + GPU-contention crashes
> (`results_1_audit.md` F9): it regenerated the vjepa2 `pca1024` tier, refreshed `s07e` ×3 + `s20` ×2,
> ran `s19` 7B nesting + `s07k` k=50/200 ×3 + `s14` ×3, and the two-model VLM characterization —
> `FINISH_ALL_DONE.marker` (2026-06-10), health-gated on artifacts (not markers). s19's null linear
> algebra runs on the **validated batched-GPU path** (`s19_gpu.py`, faithful vs CPU; GPU-only). The
> **statistical-bounds extension** `s21`–`s24` then landed (n_eff, block-bootstrap CIs, PERMANOVA,
> equivalence/MDE; §3). Two interpretation deliverables are in — a **32-axis** cross-model **axis
> atlas** (axes 1–16 reproduce the registered v1 exactly) and a cross-backbone **persistence atlas**
> (§5) — and the **VLM characterization refresh is complete** (2026-07-04, 300 QC-cleaned parts; the v1
> 16-axis names were capture-artifact-contaminated, `results_1_audit.md` F10). Data-integrity repair
> (F8) complete + validated; dependent validations refreshed (`POST_ALIGNMENT_REFRESH_DONE.marker`).
>
> **Bidirectional model — the field is now TRAINED (2026-07-06)** through phase-4
> (`bidirectional_model/checkpoints/phase4_field/best_val_nll.pt` = model of record; MDN density
> gain **+1.73 nats** over the coverage prior, median mode error 20.2 km). A same-day audit fixed a
> spatially-leaky train/val split (which had inflated the earlier within-batch retrieval numbers); on
> the leak-free split the §6.3 landscape-vs-coverage test is **GO** (+1.14 nats raw; trained joint
> sphere +2.08 at phase-3, +2.00 saturated at phase-4). **Open:** the texture/architecture
> deliberate-signature track (v_texture extraction stopped at a resumable checkpoint,
> 20,096/108,314 frames; v_arch + phase-5 queued but chain units inactive), density calibration
> (cov@90 0.70 vs 0.90 ideal), and the image-level known-answer control (next validation). Detail: §7.

---

## 1. Canonical configuration

**Canonical = direct raw-graph clustering, zero DR** (2026-06-02 decision): the full-dimensional,
L2-normalized DINOv3 embeddings go straight into kNN → SNN-Jaccard → Leiden. PCA (128/256/512/1024)
and UMAP/PaCMAP are **secondary diagnostic baselines only** — never promoted. (Caveat: the
existing UMAP/PaCMAP arm is **not raw-fed** — 7B-only, `pca1024`-fronted, 2026-05-31; vith never
ran it. A genuinely-raw path is now coded (`s03b --precomputed-knn`) but not yet run. See §7.4.)

| Backbone | tag | dim | output dir | rows |
|---|---|---|---|---|
| DINOv3 ViT-7B/16 | `native4096` | 4096 | `graph_pipeline/outputs/` | 7,215,142 |
| DINOv3 ViT-H/16+ | `native1280` | 1280 | `graph_pipeline/outputs_vith16plus/` | 7,215,436 |
| V-JEPA 2.1 ViT-G/16@384 | `native1664` | 1664 | `graph_pipeline/outputs_vjepa2/` | 7,215,132 |

The two DINOv3 backbones are a **comparison axis**, not separate pipelines, and their image sets differ
slightly (99.96% shared image_ids). **Reference config:** `k=100, graph=snn_jaccard, res=1.0, seed=0`.
Coordinate system EPSG:2056. The clustering **paradigm** is a top-level axis with four co-equal
members — Leiden (graph), HDBSCAN (density), soft-mixture (probabilistic), k-means (null tessellation)
— and their *disagreements are findings*, not noise.

---

## 2. Canonical clustering results (reference config)

Clustered on the **raw** embeddings with zero DR, all three backbones land on ~100–120 seed-stable
communities with identical qualitative behaviour:

| Backbone | ref communities (seeds 0–4) | singletons | modularity | seed ARI |
|---|---|---|---|---|
| **native4096** (7B) | 116 / 127 / 119 / 121 / 119 | 0 | ~0.937 | — |
| **native1280** (ViT-H/16+) | 103 / 99 / 103 / 102 / 101 | 0 | ~0.929 | 0.82 mean |
| **native1664** (V-JEPA 2.1, cross-family) | 113 / 111 / 114 / 115 / 116 | 0 | ~0.952 | 0.87 mean |

- **Resolution sweep is clean and monotone** (native4096: 43→71→116→215→353 for res 0.25→4.0;
  native1280: 33→65→103→182→314; native1664: 46→73→113→188→296; 0 singletons throughout).
- **k=200 over-fragments** on both (native4096: 31,916 communities / 30,330 singletons; native1280:
  27,778 / 26,306), and the **mutual / mutual_snn graphs fragment catastrophically** (~56–63k
  communities). → `snn_jaccard @ k=100` is independently reconfirmed as the defensible reference
  graph for *all three* backbones.

---

## 3. Robustness / triangulation battery (all three backbones complete)

> **Instruments known-answer validated.** Every verdict instrument below is first checked against
> synthetic datasets with a *known* answer (`synthetic_validation.py`; full-scale n=150k, real step
> modules, CPU-forced): at full scale **all checks pass** — the continuum/archipelago stack reads
> true blobs as archipelago and a true continuum as continuum (same EOM collapse seen here),
> Levina–Bickel recovers known intrinsic dimension, the **rebuilt V2 mode-persistence gap is
> certified** (fires on density humps n_modes≈2 exact, quiet on a true continuum/ramp — the V1
> concentration gap was retired), and the other known limits (soft-mix ambiguity one-directional;
> H0 chains thin bridges) are characterized. So a verdict here reflects structure, not a mis-reading
> tool. Method: `methods_summary.md` §6b.8.

All gates compute on the **full 7.2M** (no token subsamples). Run order after a clustering run:
`s09 → s09b → s09c → s11 → s11b → s12 → s12b → s13 → s07i → s07g → s07h → s11c → s14`.

- **Clusterability (`s07g`) → continuum** on both. Bias-robust intrinsic dimension **~25 / ~20 / ~13**
  (7B / ViT-H / V-JEPA2; `s07m` DANCo + PH-dim consensus, 2026-06-10; the neighbour-MLE /
  dedup-collapsed TwoNN read ~7–13 / ≈12–14 but was resolution-ceiling-saturated at high true-ID)
  ≪ the embedding dim; **dip test judged by effect size** (audit F6): dip statistic **0.0053 / 0.0039**,
  both ≪ 0.01 → *essentially unimodal* (the n=7.2M p≈0 is uninformative and was previously mis-read
  as archipelago). HDBSCAN global noise **≈ 63%**. The old V1 gap statistic (0.41/0.53 "archipelago")
  was **retired** — it measured concentration, not multimodality — and **rebuilt as V2**
  (density-mode persistence, certified). **All three backbones V2 (k=100): 7B 0 modes / gap −12.49, vith −14.31, vjepa2 −15.61; none fire →
  continuum** (representation-general); the k=50/200 scale check (`s07k`) is complete — 0 archipelago
  verdicts across the full settings grid. **Net: all four instruments
  (dip, H0, HDBSCAN noise, gap-V2) now read continuum, none archipelago** → signatures are **modes
  within a gradient**, not a clean archipelago.
- **HDBSCAN density (`s09`)** — full-data, GPU MST (cuGraph) + CPU condense/extract. Default EOM
  **collapses to ~2 mega-clusters** at every `mcs` (the mutual-reachability hierarchy is continuum-
  chained → one blob swallows ~everything). The **leaf** extraction (added this run) recovers the
  fine density modes (tens–hundreds of clusters) and **agrees strongly with fine-resolution Leiden**
  (e.g. native4096 `mcs1000_ms50_leaf` vs `leiden_res4.0`: ARI **0.85**, NMI **0.95**). High noise
  (≈95% under leaf) is the honest continuum signature, not a failure.
- **Soft-mixture (`s09c`)** — full-data vMF + diagonal-Gaussian EM (GPU). ARI vs Leiden ≈ **0.12–0.25**,
  NMI ≈ 0.49–0.55. The raw EM ambiguity (~**0%**) is a **high-dimensional concentration ARTIFACT**
  (audit F4), **not** evidence of confident assignment: the Banerjee vMF κ ≈ **18k–31k** (7B) /
  **4k–6k** (ViT-H) saturates responsibilities to ~1 regardless of geometry. The
  **temperature-calibrated** ambiguity (T=0.1 — the same notion s07h uses) is **≈ 89–98%**: almost
  every point sits in a transition zone, *consistent* with s07h's ~95% and the continuum verdict. (The
  earlier "soft transition signal is null at this scale" reading was the artifact, now corrected.)
- **FINCH (`s09b`)** — parameter-free first-neighbour hierarchy; moderate agreement with Leiden at
  its mid levels.
- **H0 persistent homology (`s07i`)** — full-data single-linkage MST of the k=100 kNN graph (GPU
  Borůvka). **Corrected (audit F1):** the s09 inter-component **bridge edges** (artificial, ~10× the
  max real distance, > 2.0 on unit vectors) are now stripped before the verdict, so the persistence
  gap is read on the **real barcode**: gap_ratio **0.032 (native4096) / 0.043 (native1280)** ≪ 1 →
  **continuum**. (The previous 21.76 / 25.24 *was the bridge weight itself*, not data structure.) The
  "5 raw components" decompose as **1 giant piece (99.993% of points) + four ~120–140-pt
  near-duplicate specks** — not five landscape lumps. H0 now *reinforces* the continuum verdict
  instead of contradicting it.
- **Validation:** spatial coherence (`s11`), nuisance/acquisition-artifact control (`s11b`),
  STL external validation + chance-aware enrichment (`s12`/`s12b`), negative-control BH-FDR
  q-values (`s13`), frame-vs-location robustness (`s11c`). The **vith sidecars** (geodata/LABES/
  nuisance) are projected from the coord-native 7B source through the **verified row map**
  (validated 500/500; markers `META_ALIGNMENT_REPAIRED.marker`). The sidecar-dependent results
  (`s11b`, `s11c`, vith `s13`) were **refreshed on the repaired inputs 2026-06-05**; STL
  (`s12`/`s12b`) and 7B `s11`/`s13` are coord-driven and stand.

---

## 4. Candidate signatures (`s14`)

Pre-registered gates **active**: seed/k/graph/resolution stability, `negative_control_qvalue ≤ 0.05`
(BH-FDR), `not_nuisance_confounded`, and the **required** `cross_paradigm_pass` (HDBSCAN density
recovery **and** soft modal separation). Gates **inactive** (uncalibrated): `spatial_coherence`,
`geodata_purity`.

**Candidate tables are REFRESHED** (the finish-all driver re-ran `s14` on all three backbones
after the 2026-06-05 input repairs — see §5; fresh
`landscape_embedding_analysis_master.parquet` + `cluster_signatures_summary.parquet` are on
disk). The structural finding that survives independent of the refresh: under the strict
cross-paradigm gate, candidates collapse to ~a single cluster per backbone — the expected
consequence of a continuum, where most Leiden communities are graph-modularity slices of a
gradient that a density+modal method legitimately declines to call a peak. Per-backbone candidate
identities and their cross-backbone correspondence will be re-read from the refreshed masters.

> **The integer "1" is threshold-dependent, not a measurement (audit F2).** It is the product of
> three uncalibrated round-number knobs (ρ = τ = ν = 0.5, temperature = 0.1). The sensitivity curve
> (`cross_paradigm_support_sensitivity.json`) shows cross-paradigm passers vs the modal threshold ρ =
> **54→24→15→6→3→3** (7B) / **58→25→16→10→3→2** (ViT-H) / **flat at 1** (V-JEPA2), and vs temperature **8 (T=.03) → 3 (T=.1)
> → 0 (T=.2)**. The honest statement is *"≈ 0 robustly-discrete signatures; even the most generous
> setting yields only a handful, consistent with a continuum"* — report the **curve**, not the integer.
> (`modally_separated` now also reports honest **self-cluster** responsibility alongside max-over-K.)

> The earlier "157 communities / 19 candidate signatures" framing from the very first PCA-256 run is
> **superseded** — that used the old spatial-coherence/geodata-purity gates and raw `p<0.01` on a
> demoted DR baseline. The current candidates come from the **raw canonical clustering** with the
> BH-FDR + nuisance + cross-paradigm gates.

---

## 5. Cross-backbone — the model-invariance test

**Alignment contract.** Cross-variant comparisons are valid ONLY through the verified row map
(`outputs/cross_variant_alignment.parquet`, exact-coords criterion, 98.7% of rows confidently
mapped; consumers set `CROSS_VARIANT_ALIGNMENT`). Positional `image_id` is not a cross-variant
key, and manifest meta/sidecars are valid only post-repair (markers
`outputs*/META_ALIGNMENT_REPAIRED.marker`). Forensic record of the 2026-06-05 three-layer
alignment bug, its quantified impact, and the repair validations: `results_1_audit.md` **F8**.

**Cross-backbone agreement (s07l + corrected s07e, full-data on 7,122,736 confidently-aligned
rows, reference Leiden config):**

| metric | value |
|---|---|
| cross-backbone Leiden **AMI** | **0.6838** |
| cross-backbone Leiden **ARI** | **0.5121** |
| within-backbone seed-AMI ceiling (7B / ViT-H / V-JEPA2) | 0.889 / 0.903 / 0.915 |

Cross-backbone agreement sits at **~76% of the seed-reproducibility ceiling** — the residual
backbone difference is real but modest.

**Manifold geometry (s07l FULL pass, completed 2026-06-06: 100k-row sample + permutation nulls
for the kernel/subspace metrics; FULL-DATA kNN-overlap + partition over the 7,122,736 aligned
rows):** the two DINOv3 backbones see the **same manifold at the global scale** — linear CKA (debiased)
**0.899** (null −0.0004; subsample-stable at 10k/50k), RBF CKA 0.903, SVCCA top-32 **0.968** /
top-128 0.889 / top-256 0.695, Procrustes m² **0.258** (null 0.999), pair-distance Spearman
**0.909** (null ≈0). Local neighborhoods transfer only partially: full-data twin-masked
kNN-Jaccard@100 **0.309** (median 0.269, p10–p90 0.13–0.55; chance 1.4e-5; recall@100 0.454) —
~45% of the within-model DR ceilings (native↔pca512: J 0.657 / CKA 0.996 / AMI 0.772 on 7B;
J 0.699 / CKA 0.994 / AMI 0.773 on ViT-H). Two scale-dependent observations: (1) cross-backbone
*global* distance ranks agree more strongly (0.909) than native↔pca512 *within* a backbone
(0.66) — PCA-512 distorts global geometry more than swapping DINOv3 backbones does; (2) SVCCA
decays 0.97 → 0.70 from rank 32 → 256 — the agreement lives in the dominant shared subspace, the
deeper directions are model-specific. Four-quadrant verdict: geometry HIGH + partitions
substantially shared ⇒ **a shared continuum whose fine-grained neighborhood detail is
model-specific** — not model-specific structure.

**Interpretation:** structure is seed/DR-stable within a backbone **and substantially shared
across the two DINOv3 backbones, in both geometry and partition** — consistent with arbitrary-cut
variation on a shared continuum rather than model-specific structure.

**Cross-FAMILY (V-JEPA2, the live generality test).** The third backbone (**V-JEPA 2.1
ViT-G/16@384, `native1664`** — JEPA latent-prediction vs DINO self-distillation) gives a graded
`s07l` concordance ladder: within-DINOv3 CKA(deb) ≈0.90 / kNN-J@100 ≈0.31 / AMI ≈0.68, vs
**DINO↔JEPA CKA ≈0.47 / kNN-J@100 ≈0.09 / AMI ≈0.53**, with SVCCA on the leading ~32-D subspace
still **≈0.90** cross-family. Reading (four-quadrant): the **leading low-dimensional continuum is
representation-general** (not a DINOv3 artifact), while fine neighborhood composition and the exact
cuts grow more model-specific the further apart the representations are. (The vjepa2 `pca1024` tier
+ the 3-variant `s07e`/`s20` were refreshed by the `finish-all` driver, complete 2026-06-10.)

**Cross-model structure deliverables (2026-06-07/08).** Two interpretation artifacts distil the
shared structure: an **axis atlas** (`outputs/axis_atlas/`) — **32 shared axes** (expanded 16→32
on 2026-07-02; axes 1–16 reproduce the registered v1 exactly) via MAXVAR multi-set CCA over the
three backbones' whitened top-128 subspaces, ordered by cross-model agreement
(per-axis agreement 0.98→0.76), with per-backbone `W@V` projectors for patch grounding; and a **persistence
atlas** (`outputs/persistence_atlas/`) — communities scored by best-match Jaccard correspondence
across all three backbones (STRONG = J≥0.5 both ways, MODERATE = J≥0.3): **13 STRONG / 23 MODERATE
of the 116 reference communities** survive across both other backbones. The axis atlas's 32 axes
are already named and externally grounded (Spearman correlates against LABES/geodata —
naturalness↔urbanization, forest enclosure, the LABES perception axis, …). These are the WS3
characterization targets (axes + communities + modes), fed to the generative-VLM step.

**Post-repair re-establishment (landed 2026-06-05; `POST_ALIGNMENT_REFRESH_DONE.marker`):**
corrected `s07e` consensus (both anchors), nuisance verdict (`s11b`) and location-weighted
robustness (`s11c`) for both backbones, vith `s13`, and both `s14` masters are recomputed on the
repaired inputs.

**Candidate correspondence — re-tested 2026-06-06 on the corrected alignment**
(`candidate_correspondence.py` → `outputs/candidate_correspondence_7b_vith.json`, 7.12M confident
rows): the 7B candidate cluster **110 → vith cluster 93 at Jaccard 0.958** (legacy scrambled join:
0.124; the original audit's forced "c110 vs c97" pairing was 0.000). The withdrawn
"backbone-specific" reading is **overturned** — the candidate signature has a near-identical twin
in the other backbone. Nuance: vith-c93 is not itself one of vith's three flagged candidates
(94/97/98), so the *cluster* corresponds across backbones while the threshold-dependent candidate
*flag* differs — consistent with "≈0 robustly-discrete signatures, count is threshold-dependent."
Mean best-match Jaccard 0.47 (7B→vith) / 0.50 (vith→7B), consistent with the AMI 0.68. The `s07f`
scoreboard (within-backbone config quality; cross-backbone partition story owned by `s07l`) was
pulled forward 2026-06-06 and re-runs in GATE 4 with the vjepa2 configs.

**Data-integrity status (F8 repair, all validated):** manifest meta re-placed by
(sample_key, image_type) key against the vith `.pt` ground truth (V1 25/25); pano-quad coordinate
consistency 238/238 on both backbones (V2); vith geodata/LABES re-projected from the coord-native
7B source (V3 500/500). Unrecoverable rows are NULL (~1.5% of 7B meta, ~0.5% vith). The
bidirectional model trains only on post-marker manifests (its phase-1 split predated the repair —
re-split + re-evaluate before reuse; **done**: post-F8 rebuild, then retrained leak-free through
**phase-4** [2026-07-06 audit → buffered spatial-block split; §6.3 GO +1.14 nats raw / +2.08
trained (phase-3; phase-4 joint +2.00, saturated); model of record
`bidirectional_model/checkpoints/phase4_field/best_val_nll.pt`; §7 item 8]). Viewer data
(`webapp/data/`) was purged with the pre-canonical artifacts; regenerate via
`webapp/prepare_data.py`. The viewer itself was rebuilt 2026-07-02 as a **presentation-grade
7-view atlas** (`webapp/README.md`).

---

## 6. Fixes & infrastructure (2026-06-04 session)

Code/methodology fixes, all verified by a run:
- **`s07i` int32 overflow** — full-data H0 MST moved to the **GPU** (cuGraph); scipy `csgraph`
  overflowed int32 at the 2.34B-edge symmetric graph. Verified clean over all 7.2M.
- **`s09_gpu_mst` RAFT precision** — int32 vertices + float64 weights + tiny per-edge jitter (the
  exact-tie mutual-reachability weights crashed the RAFT MST). Verified at full scale.
- **HDBSCAN extraction** — added **leaf** extraction + finer `mcs` tiers (100/250) + single-linkage
  disk cache; the EOM-only output (degenerate 2-cluster) is kept as the continuum-collapse evidence.
- **TwoNN intrinsic dim** — near-duplicate masking tolerance raised 1e-3→0.05 (≈31% of native frames
  have a sequence-frame near-duplicate just above the old cutoff, which collapsed the estimate to
  0.5); now a stable ~12–14 (the TwoNN/neighbour-MLE reading; bias-robustly corrected upward to
  ~13–25 by `s07m`, §3/§7).
- **`s12` external** — tag-aware reference-column lookup (was the un-prefixed `leiden_k100_…`; native
  parquets are tag-prefixed) with a legacy fallback.
- **`s07e` cross-backbone** — routed through the verified row map (`CROSS_VARIANT_ALIGNMENT`);
  positional image_id is not a cross-variant key (F8).
- **vith16plus enrichment** — sidecars + meta provided by the key-based / rowmap-based repair
  (`repair_meta_alignment.py`, validated V1–V3); the earlier image_id remap is gone.
- `diptest` installed → the dip unimodality signal is now active.

**Audit corrections (`results_1_audit.md`, 2026-06-04 — all applied + re-run, both backbones):**
- **F1 (bug):** `s07i` strips the artificial inter-component bridge edges before the H0 verdict and
  reports component **sizes**; `s07g` ignores a pre-fix H0 JSON. Archipelago → **continuum**
  (gap_ratio 21.76/25.24 → 0.032/0.043).
- **F2 (method):** `s07h` writes a **threshold-sensitivity curve** (passers vs ρ / τ,ν / temperature)
  + honest self-cluster responsibility; "1 candidate" is reported as threshold-dependent (≈ 0 robust).
- **F3 (bug):** `s12` checkpoint is now **tag-aware + cluster-count-validated** (migrates an
  already-correct legacy file, recomputes a stale one by *reusing the cached sjoin sidecar* — cheap);
  `s14` **asserts** the STL cluster axis matches (no silent misalign). 7B STL: 157 → **116 rows**.
- **F4 (method):** `s09c` flags the raw EM ambiguity as a high-D artifact and adds a
  **temperature-calibrated** ambiguity (≈ 89–98%) reconciled with s07h.
- **F5 (method):** `s07e` reports **chance-corrected AMI per axis** + a comparable-granularity pooled
  consensus; degenerate HDBSCAN labelings dropped from the primary number.
- **F6 (stats):** `s07g` judges the dip by **effect size** (statistic ≪ 0.01 → continuum), not the
  over-powered n=7.2M p-value.
- **F7:** `s14` score uses BH **q** (not raw p); negative-control framing clarified; `s11b` tidied.

Infrastructure / execution:
- Heavy steps run in **two parallel lanes** (GPU lane for matmul/MST-bound steps via torch/cuGraph;
  CPU lane at high core counts) and are launched **detached via `setsid nohup`** so they survive an
  IDE/session crash (an IDE death mid-run otherwise SIGHUPs every child). Progress is polled by a
  watch loop with CPU-aware hang detection.
- GPU env routing: `s09_gpu_mst` / GPU UMAP / GPU Leiden run in `rapids_umap`; FAISS kNN, torch EM
  (`s09c`), torch modal (`s07h`), and the CPU rigor run in `baukultur_vpr`.

---

## 7. Status of remaining work  *(re-baselined 2026-07-06 — finish-all compute COMPLETE; VLM characterization refresh done; the bidirectional field is TRAINED through phase-4; next = the image-level known-answer control + the texture/architecture channels)*

The **DINOv3 pair (7B ↔ vith) is closed** (corrected `s07e`, full `s07l` geometry,
candidate-correspondence c110↔c93 J=0.958, the `s07f` scoreboard). The **V-JEPA2 chain is
complete** and its **cross-family geometry ladder is in** (§5 — continuum representation-general).
The single strict-sequential `finish-all` driver has since **completed**
(`FINISH_ALL_DONE.marker`, 2026-06-10, health-gated on artifacts; the old parallel lanes are
superseded — do not relaunch them). Status of each work item:

1. **PARITY — ✅ DONE.** The vjepa2 `pca1024` tier was regenerated clean (the earlier CUDA-702
   abort + salvage race is F9 history), `s07e` ×3 was rebuilt over the full **15 labelings** (the
   silently-dropped `vjepa2:pca1024` tier restored), and `s20` ×2 refreshed over the final label
   set. The DINOv3 PCA tiers, within-model `pca512` ceilings, production-recall, and the `s07f`
   scoreboard are all in.
2. **Calibrate the two inactive gates** (`spatial_coherence_min`, `geodata_purity_min`) from the
   `s13` null percentiles, then re-run `s14` so they actually constrain candidates — **still
   pending.** *(The `finish-all` driver re-ran `s14` ×3 to merge the refreshed columns, but did not
   calibrate these two gates.)*
3. **Embedding-Space Structure Experiment — ✅ DONE (all three backbones).** The adaptive/nested
   intrinsic-dimensionality probe (WS1/WS2 Tier-1) is complete: local ID shrinks monotonically with
   area but frames **rotate rather than nest** (see `embedding_structure_experiment.md`,
   `WS1_SCALE_DIMENSIONALITY_RESULTS.md`). *(Note: the bidirectional model now uses a buffered
   spatial-block split — the 2026-07-06 audit found `pano_id`/burst splitting alone still leaked;
   train only on the F8-REPAIRED manifests.)*
4. **Raw-norm audit + s11b norm-decile extension** — **DONE (2026-06-08, all three backbones;
   `scripts/one_off/audit_embedding_norms.py`).** Verdict: **L2 normalization is harmless** —
   norm CV < 0.05, ΔID(Levina–Bickel) ∈ [−0.07, +0.57], and AMI(cluster, norm_decile) ≈ 0.001
   (clusters do not track ‖x‖). No landscape signal is discarded and no junk-corner clusters hide
   in the radial coordinate; the extreme-decile {1,10} confound rule is wired into `s11b`.
5. **Manifold-null gap statistic — ✅ DONE.** The V1 concentration gap was retired and
   rebuilt as **V2 (density-mode persistence)** — ToMATo-style superlevel mode count on the kNN
   graph vs a true inverse-density flattening null (w ∝ r_k^d̂, d̂ = Levina–Bickel, Gumbel top-k).
   **Full-scale CERTIFIED 2026-06-07** (`GAP_BATTERY_CERTIFIED.marker`): humps fire z≈4.6 with
   n_modes=2.0 exact, continuum + 50× monotone ramp quiet, 21/0 suite-wide (`gap_manifold_null_spec.md`
   + five dated amendments). The instrument **counts modes and locates their cores (mode roots =
   images)** — the first direct quantification of "modes within a gradient". The `gap-verdict-refresh`
   is **complete** for all three backbones (numbers just below), and the `s07k` k=50/200
   scale-sensitivity check landed with the `finish-all` driver.
   **All three backbones in — 7B (`native4096`, k=100) 0 modes / gap −12.49, vith16plus
   (`native1280`) gap −14.31, vjepa2 (`native1664`) gap −15.61; none fire → continuum**
   (no persistent mode-roots: the continuum has no discrete density peaks; the "modes within the
   gradient" are the axes + community regions — and it is representation-general).
   The `s07k` scale-sensitivity check is in: the verdict-stability matrix shows **0 archipelago
   verdicts across all setting combinations** — the integrated mode-count verdict across
   backbones × scales + the s07h gate is delivered.
6. **(Dropped 2026-06-08) Raw-fed nonlinear-DR baseline.** A genuinely-raw UMAP path is coded
   (`s03b --precomputed-knn`, builds the fuzzy graph from the s04 raw-native kNN — no PCA front-end,
   no subsample), but the lane was **dropped from the active workflow** when the user reprioritized
   to go straight to axis-naming + the VLM characterization; nonlinear DR is a demoted diagnostic,
   not on the critical path. (Do not cite the old May-31 7B UMAP/PaCMAP numbers as a raw-embedding
   result — they were `pca1024`-fronted, 7B-only.) The script is retained for later if wanted.

7. **WS3 interpretation layer + the VLM characterization — ✅ COMPLETE (2026-07-04 refresh;
   WS3d causal gate ✅ 2026-07-08: 20/32 axes saliency-confirmed, 69 concepts causally
   confirmed across 50/125 poles, verdicts in `pole_terms.json`).** The
   cross-model **axis atlas** (now **32 axes**; axes 1–16 reproduce the registered v1 exactly at
   corr +1.0) + **persistence atlas** (cross-backbone communities) are delivered (§5). *No-leakage
   note:* the axes are constructed from the **image embeddings ONLY** (per-backbone whitening + the
   3-backbone cross-correlation mCCA in `make_axis_atlas.py`), fixed before any covariate is loaded;
   LABES/STL/geodata enter only afterward as post-hoc Spearman correlation to *name*, never to
   construct. The cross-model gate (3 independent models must agree, 0.87–0.98) rejects single-model
   artifacts; the v1 axes 11–16 correlated ρ≤0.13 with every covariate (direct evidence against
   leakage); only the axis *sign* is set from the lead correlate. Patch-grounding projectors are
   emitted (`axis_projectors.npz`, full whitened `W[d,128]`).

   The **2026-07-04 refresh** re-named the whole layer from **QC-cleaned** samples after the v1
   16-axis names proved capture-artifact-contaminated (`results_1_audit.md` **F10**): **300 parts**
   (32 axes + 32 ICA + 48 AA archetypes + 116 communities) / 50,531 caption-set images; **Stage A
   109,441 good captions** (two independent-lab VLMs, Qwen3.5-9B + Gemma-4-E4B, one resident at a
   time, `vlm_gemma4` env); **Stage B re-grounded on the 32-axis projectors → 136,215 region captions
   over 300/300 parts, cross-backbone agreement 0.430** (superseding the v1 Stage B of 76 parts /
   183,023 captions / 0.42). Consensus concepts in `pole_terms.json` (287 parts); a line-bow
   **lens/distortion audit finds no radial signature in any provider**. The 7B gap found **0 modes**,
   so there is no discrete "mode" set to caption — the VLM characterizes axes + communities +
   archetypes, the complete picture for a gradient. Image-QC contract: exclusion applies **only at
   sampling** and only to constructed extremes; communities/modes are badged, never filtered.

8. **Bidirectional model — ✅ TRAINED through phase-4 (2026-07-06).** The field went phase-2 → audit
   → phase-3 → phase-4; the model of record is
   `bidirectional_model/checkpoints/phase4_field/best_val_nll.pt`.
   - **phase-2** (2026-06-12, `phase2_postF8/`) — F8-repaired coords-only + MDN, 50k steps. Its
     recorded i2c@1 **0.339** / cluster-acc 0.815 and its §6.3 gate (**1.741 nats**) were later shown
     to be **leakage** from a spatially non-independent split; forensic only.
   - **2026-07-06 audit** (`AUDIT_2026-07-06.md`; suite now **118 green** incl. the arch-channel,
     phase-4 and texture-resume regression tests) — found the train/val split was
     burst-aware but **not spatially independent** (~61% of rows share a 50 m cell with another
     burst), which inflated those numbers. Fixed (now default): a **buffered spatial-block split**; a
     metric `geo_sigma_m` kernel (the normed one was anisotropic); genuine fp32 heads under bf16
     autocast; bit-exact `--resume`; aux order guards.
   - **§6.3, honest.** On the leak-free split the probe first NO-GO'd (mean −0.762; the kNN-KDE's
     unbounded log-loss), then an **ε-prior floor** (estimator fix, thresholds unchanged) gave **GO:
     +1.14 nats raw / +2.08 trained** (73.5% / ~80–83% of queries positive). The corrected §6.3
     headline is **+1.14 raw / +2.08 trained (phase-3)**, not the pre-audit +1.68 / +1.74; the
     phase-4 joint probe reads +2.00 / 84.0% — the representation-level gain is saturated.
   - **phase-3_scaled** (forensic) established the honest gap; **phase-4_field** (model of record;
     22.1M params, MDN K=128 + hedge, batch 8192, WS2a/WS2b terms + §6.7 co-association at weight
     0.2) delivers **MDN density gain +1.73 nats over the coverage prior (77.4% of queries
     positive)**, localizes the modal coordinate to a **median 20.2 km** (P<25 km 55.7%),
     cluster-acc 0.83, spread↔localizability −0.43, edge survival↔s16 +0.15
     (`bidirectional_model/eval/deliverables/`). **Honest de-leaked generalization:** val i2c@1
     ≈0.03 (~70× chance), flat regardless of 4× capacity — image→location is genuinely coarse, as
     a continuous field predicts. **Open:** density calibration is overconfident (HPD cov@90
     0.70). The whole-scene texture aux explains only ~12% of null → texture off in phase-4; the
     load-bearing `v_texture` channel is the crop-and-re-embed descriptor lane, currently stopped
     at a resumable checkpoint (§9b of `methods_summary.md`, item 10 below). Detail:
     `overview.md` §6, `bidirectional_model/AUDIT_2026-07-06.md`.

9. **⭐ NEXT WORK — Image-level known-answer control (transduction fidelity), spec'd 2026-07-03**
   (`graph_pipeline/image_level_control_spec.md`, incl. the binding repo-grounding addendum;
   nothing run yet). The synthetic battery certifies the verdict statistics on *vectors*; this
   control certifies the **transduction**: a discrete-by-construction image corpus (~100k
   stratified Swiss rows + K=6 alien classes) embedded through the byte-identical canonical path
   must be read as **archipelago** by all four instruments (dip, H0, HDBSCAN per-regime, gap-V2
   exact mode count) — Control A; plus an alien-fraction dose-response giving the image-level MDE
   analogue of §6b.8/s21 — Control B; plus a cheap in-corpus tunnel/gallery island check on
   existing outputs — Control C (TLM3D `kunstbaute` buffer join; caption grep alone is
   contaminated by tree-canopy "tunnels"). Reuses the battery's injection harness (`SYNTH_OUT` +
   `write_dataset`, CPU-forced real-step subprocesses) at the battery's n ≈ 150k; Swiss rows come
   from the existing mmap (no re-embedding); aliens are packed into the WebDataset tar convention
   so `extract_7b_embeddings.py` runs unmodified; near-domain aliens must be provider-matched
   (s24). Priority: **C → A (7B) → B near-domain**.

10. **Texture & architecture deliberate-signature channels — gate run; `v_texture` extraction
    checkpointed; `v_arch` built (untrained).** Texture/vegetation composition + architecture as
    *deliberate* signature parts via a λ-knob reduction tag `z_repr=[z_img; λ_f·v_texture;
    λ_a·v_arch]` through the existing pipeline (λ=0 ⇒ the canonical clustering is untouched). The
    recoverability gate has run: texture is recoverable as a decomposition target but largely
    topography-coupled; architecture's categorical class is not resolvable from geodata, but
    **building year is the gate's strongest beyond-geography signal (skill 0.24–0.33)** — the
    basis of the built channel. The texture-pixels-only `v_texture` descriptor
    (crop-and-re-embed, `extract_vtexture.py`) ran as the `bidir-vtexture` lane against a
    pre-registered within-band acceptance test and is **stopped at a clean resumable checkpoint
    (20,096/108,314 frames, 2026-07-06 19:07)**. The `v_arch` channel is **built**: candidate
    selection done (`extract_varch.py` building-pixels crop-and-re-embed, 50,956 candidates over
    7 construction-era bands), ARCH_AXES aux target (building year / log density@100/250 m / log
    footprint; 1,595,242 supervised rows), `eval_arch_within_band.py` acceptance,
    `--arch-head` wired — extraction + phase-5 training never started. The autonomous chain
    `bidir-vtexture` → `bidir-varch` → `bidir-phase5` (phase-4 recipe + `--arch-head 0.5`) is
    currently **inactive** (units stopped); restart the units to resume. Descriptor fusion into
    model inputs is a pending human decision. Detail: `overview.md` §6.8,
    `methods_summary.md` §9b, `dataset_expansion_spec.md`,
    `bidirectional_model/AUDIT_2026-07-06.md` (addendum 5).

---

## Output files

Per variant (`outputs/` for 7B, `outputs_vith16plus/` for ViT-H/16+, `outputs_vjepa2/` for V-JEPA 2.1):
- `landscape_embedding_analysis_master.parquet` — full per-image master (coords, Leiden + paradigm
  labels, STL, gates, candidate flag).
- `cluster_signatures_summary.parquet` — per-cluster metrics + `candidate_signature_flag`.
- `cluster_labels_leiden.parquet` / `_metadata.csv` — consolidated Leiden grid (13 runs).
- `hdbscan_pointwise_labels.parquet`, `softmix_pointwise_native{D}.parquet`, `finch_labels.parquet`
  — co-equal paradigm labelings.
- `clusterability_report.json`, `persistent_homology_native{D}.json`, `cross_paradigm_support.parquet`,
  `cross_paradigm_support_sensitivity.json` (audit F2 threshold curve),
  `cluster_nuisance_control.parquet`, `negative_control_pvalues.parquet`,
  `external_validation_summary_native{D}.csv` (tag-aware, audit F3), `stl_enrichment_summary.parquet`,
  `cluster_location_weighted.parquet`, `softmix_summary_native{D}.csv` (raw + calibrated ambiguity, F4).
- `cross_method_consensus.parquet` + `cross_method_consensus_methods.parquet` (per-axis AMI sidecar, F5).
