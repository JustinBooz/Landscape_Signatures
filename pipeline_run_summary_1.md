# Visual Landscape Embedding Analysis — Run Summary

> **STATUS (2026-06-08).** Both DINOv3 backbones are clustered and validated end-to-end on the
> canonical raw-graph pipeline; the **continuum verdict is now triangulated by four independent
> instruments** (§3): the dip is unimodal, H0 persistent homology is one connected piece (post
> bridge-edge fix), HDBSCAN noise ~63%, and the **rebuilt density-mode-persistence gap (V2) finds 0 persistent modes on
> all three backbones** (`native4096` gap −12.49 / `native1280` −14.31 / `native1664` −15.61,
> k=100, none fire — representation-general). Intrinsic dimension **~7–13** (Levina–Bickel). The Leiden communities are read as **modes *within* a gradient**, with the
> per-community defensibility handed to the cross-paradigm gate.
>
> Cross-backbone (corrected alignment, §5): Leiden **AMI 0.68** (~76% of the seed ceiling) with
> shared geometry (CKA 0.90, pair-Spearman 0.91). The **third backbone, V-JEPA 2.1 (`native1664`,
> a different representation FAMILY)** gives a graded concordance ladder — within-DINOv3 CKA 0.90 /
> AMI 0.68 vs **DINO↔JEPA CKA 0.47 / AMI 0.53**, with the leading ~32-D subspace still ≈0.90: the
> **low-dimensional continuum is representation-general**, fine cuts increasingly model-specific.
>
> **In progress (re-sequenced 2026-06-08 for shortest wall-clock):** the DR-parity lane (vjepa2 +
> vith PCA tiers, GPU), the WS1/WS2 Tier-1 probes (s15–s20 × 3 backbones, 7B done + first result
> in, vith running), and the WS3 generative-VLM characterization (staged). The per-backbone
> gap-verdict refresh is **complete** — all three backbones read continuum; only the `s07k`
> k=50/200 scale check remains. s19's null linear algebra was
> ported to a **validated batched-GPU path** (`s19_gpu.py`, faithful vs CPU) after the CPU path
> proved inoperable; the gap-refresh was **decoupled from parity** to run on the native labels now,
> so the modes compute on the freed CPU in parallel with parity on the GPU. Two interpretation
> deliverables are in: a 16-axis cross-model **axis atlas** and a cross-backbone **persistence
> atlas** (§5). Data-integrity repair (F8, `results_1_audit.md`) complete + validated; dependent
> validations refreshed on the repaired inputs (`POST_ALIGNMENT_REFRESH_DONE.marker`).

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

The two backbones are a **comparison axis**, not separate pipelines, and their image sets differ
slightly (99.96% shared image_ids). **Reference config:** `k=100, graph=snn_jaccard, res=1.0, seed=0`.
Coordinate system EPSG:2056. The clustering **paradigm** is a top-level axis with four co-equal
members — Leiden (graph), HDBSCAN (density), soft-mixture (probabilistic), k-means (null tessellation)
— and their *disagreements are findings*, not noise.

---

## 2. Canonical clustering results (reference config)

Clustered on the **raw** embeddings with zero DR, both backbones land on ~100–120 seed-stable
communities with identical qualitative behaviour:

| Backbone | ref communities (seeds 0–4) | singletons | modularity | seed ARI |
|---|---|---|---|---|
| **native4096** (7B) | 116 / 127 / 119 / 121 / 119 | 0 | ~0.937 | — |
| **native1280** (ViT-H/16+) | 103 / 99 / 103 / 102 / 101 | 0 | ~0.929 | 0.82 mean |

- **Resolution sweep is clean and monotone** (native4096: 43→71→116→215→353 for res 0.25→4.0;
  native1280: 33→65→103→182→314; 0 singletons throughout).
- **k=200 over-fragments** on both (native4096: 31,916 communities / 30,330 singletons; native1280:
  27,778 / 26,306), and the **mutual / mutual_snn graphs fragment catastrophically** (~56–63k
  communities). → `snn_jaccard @ k=100` is independently reconfirmed as the defensible reference
  graph for *both* backbones.

---

## 3. Robustness / triangulation battery (both backbones complete)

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

- **Clusterability (`s07g`) → continuum** on both. Intrinsic dimension **~7–13** (Levina–Bickel,
  the gated estimator; dedup-collapsed TwoNN ≈12.4/13.9 is reported as an upper indication) ≪ the
  embedding dim; **dip test judged by effect size** (audit F6): dip statistic **0.0053 / 0.0039**,
  both ≪ 0.01 → *essentially unimodal* (the n=7.2M p≈0 is uninformative and was previously mis-read
  as archipelago). HDBSCAN global noise **≈ 63%**. The old V1 gap statistic (0.41/0.53 "archipelago")
  was **retired** — it measured concentration, not multimodality — and **rebuilt as V2**
  (density-mode persistence, certified). **All three backbones V2 (k=100): 7B 0 modes / gap −12.49, vith −14.31, vjepa2 −15.61; none fire →
  continuum** (representation-general); the k=50/200 scale check (`s07k`) is computing. **Net: all four instruments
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

**Candidate tables are RECOMPUTING** (the `s14` masters consume the nuisance gate + consensus
columns, whose inputs were repaired on 2026-06-05 — see §5; refresh chain writes fresh
`landscape_embedding_analysis_master.parquet` + `cluster_signatures_summary.parquet` for both
backbones). The structural finding that survives independent of the refresh: under the strict
cross-paradigm gate, candidates collapse to ~a single cluster per backbone — the expected
consequence of a continuum, where most Leiden communities are graph-modularity slices of a
gradient that a density+modal method legitimately declines to call a peak. Per-backbone candidate
identities and their cross-backbone correspondence will be re-read from the refreshed masters.

> **The integer "1" is threshold-dependent, not a measurement (audit F2).** It is the product of
> three uncalibrated round-number knobs (ρ = τ = ν = 0.5, temperature = 0.1). The sensitivity curve
> (`cross_paradigm_support_sensitivity.json`) shows cross-paradigm passers vs the modal threshold ρ =
> **54→24→15→6→3→3** (7B) / **58→25→16→10→3→2** (ViT-H), and vs temperature **8 (T=.03) → 3 (T=.1)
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
| within-backbone seed-AMI ceiling (7B / ViT-H) | 0.889 / 0.903 |

Cross-backbone agreement sits at **~76% of the seed-reproducibility ceiling** — the residual
backbone difference is real but modest.

**Manifold geometry (s07l FULL pass, completed 2026-06-06: 100k-row sample + permutation nulls
for the kernel/subspace metrics; FULL-DATA kNN-overlap + partition over the 7,122,736 aligned
rows):** the two backbones see the **same manifold at the global scale** — linear CKA (debiased)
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
cuts grow more model-specific the further apart the representations are. (The DR-parity lane is
still refreshing the vjepa2 PCA tiers + the 3-variant `s07e`/`s07f`.)

**Cross-model structure deliverables (2026-06-07/08).** Two interpretation artifacts distil the
shared structure: an **axis atlas** (`outputs/axis_atlas/`) — 16 shared axes via MAXVAR multi-set
CCA over the three backbones' whitened top-128 subspaces, ordered by cross-model agreement
(spectrum 0.98→0.87), with per-backbone `W@V` projectors for patch grounding; and a **persistence
atlas** (`outputs/persistence_atlas/`) — communities scored by best-match Jaccard correspondence
across all three backbones (STRONG = J≥0.5 both ways, MODERATE = J≥0.3): **13 STRONG / 23 MODERATE
of the 116 reference communities** survive across both other backbones. The axis atlas's 16 axes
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
re-split + re-evaluate before reuse). Viewer data (`webapp/data/`) was purged with the
pre-canonical artifacts; regenerate via `webapp/prepare_data.py` after the refresh.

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
  0.5); now a stable ~12–14.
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

## 7. Remaining work  *(re-baselined 2026-06-08 — V-JEPA2 chain + cross-family geometry done; gap V2 certified + all-3-backbone modes in (continuum, representation-general); norm audit done; s19 GPU port + parallel re-sequence live, first 7B WS1 result in)*

The **DINOv3 pair (7B ↔ vith) is closed** (corrected `s07e`, full `s07l` geometry,
candidate-correspondence c110↔c93 J=0.958, the `s07f` scoreboard). The **V-JEPA2 chain is
complete** and its **cross-family geometry ladder is in** (§5 — continuum representation-general).
Remaining (running in parallel, re-sequenced 2026-06-08 for shortest wall-clock):

1. **DR-parity lane** (unit `backbone-parity`, GPU-bound): vjepa2 PCA tiers (128–1024, ×5 seeds) +
   the `native1664↔pca512` within-model ceiling + production-recall; vith tier seed top-up +
   pca1024 rebuild (its s03c PCA already done) + recall; then a 3-variant `s07e`/`s07f` + `s20`-sweep
   refresh over the symmetric label set → `BACKBONE_PARITY_DONE.marker`. **WS1/WS2 Tier-1 probes**
   (`ws12-tier1`: s15–s20 × 3 backbones) run alongside — s19's nesting/null linear algebra now on
   the **validated GPU path**; a freeze watcher yields ws12 + gap-refresh to parity's one remaining
   bandwidth-heavy CPU step (`s07l`).
2. **Calibrate the two inactive gates** (`spatial_coherence_min`, `geodata_purity_min`) from the
   `s13` null percentiles, then re-run `s14` so they actually constrain candidates.
3. **Embedding-Space Structure Experiment** — adaptive/nested intrinsic-dimensionality probe
   (see `embedding_structure_experiment.md`), prioritized above further bidirectional-model work.
   *(Note: the bidirectional model's burst-key sampling uses `pano_id` — train only on the REPAIRED
   manifests.)*
4. **Raw-norm audit + s11b norm-decile extension** — **DONE (2026-06-08, all three backbones;
   `scripts/one_off/audit_embedding_norms.py`).** Verdict: **L2 normalization is harmless** —
   norm CV < 0.05, ΔID(Levina–Bickel) ∈ [−0.07, +0.57], and AMI(cluster, norm_decile) ≈ 0.001
   (clusters do not track ‖x‖). No landscape signal is discarded and no junk-corner clusters hide
   in the radial coordinate; the extreme-decile {1,10} confound rule is wired into `s11b`.
5. **Manifold-null gap statistic — DONE + RUNNING.** The V1 concentration gap was retired and
   rebuilt as **V2 (density-mode persistence)** — ToMATo-style superlevel mode count on the kNN
   graph vs a true inverse-density flattening null (w ∝ r_k^d̂, d̂ = Levina–Bickel, Gumbel top-k).
   **Full-scale CERTIFIED 2026-06-07** (`GAP_BATTERY_CERTIFIED.marker`): humps fire z≈4.6 with
   n_modes=2.0 exact, continuum + 50× monotone ramp quiet, 21/0 suite-wide (`gap_manifold_null_spec.md`
   + five dated amendments). The instrument **counts modes and locates their cores (mode roots =
   images)** — the first direct quantification of "modes within a gradient". The `gap-verdict-refresh`
   lane was **decoupled from parity 2026-06-08** (the modes need only the native reference Leiden,
   present now) and is **running on the CPU freed by the s19 GPU port**, in parallel with parity.
   **All three backbones in — 7B (`native4096`, k=100) 0 modes / gap −12.49, vith16plus
   (`native1280`) gap −14.31, vjepa2 (`native1664`) gap −15.61; none fire → continuum**
   (no persistent mode-roots: the continuum has no discrete density peaks; the "modes within the
   gradient" are the axes + community regions — and it is representation-general).
   The `s07k` k=50/200 scale-sensitivity is the remaining check; the integrated mode-count verdict
   across backbones × scales + the s07h gate is the deliverable.
6. **(Dropped 2026-06-08) Raw-fed nonlinear-DR baseline.** A genuinely-raw UMAP path is coded
   (`s03b --precomputed-knn`, builds the fuzzy graph from the s04 raw-native kNN — no PCA front-end,
   no subsample), but the lane was **dropped from the active workflow** when the user reprioritized
   to go straight to axis-naming + the VLM characterization; nonlinear DR is a demoted diagnostic,
   not on the critical path. (Do not cite the old May-31 7B UMAP/PaCMAP numbers as a raw-embedding
   result — they were `pca1024`-fronted, 7B-only.) The script is retained for later if wanted.

7. **WS3 interpretation layer + the all-together VLM characterization.** The cross-model **axis
   atlas** (16 axes) + **persistence atlas** (cross-backbone communities) are **delivered** (§5);
   the **axis projectors** for patch grounding are emitted (`axis_projectors.npz`). The
   generative-VLM step (open-vocabulary captioning of axes + communities + modes, two
   independent-lab VLMs — Qwen3.5-9B + Gemma-4-E4B, weights cached, runs in `baukultur_vpr`) is
   **staged**: archetype images extracting from the WebDataset tars now; the captioner is a single
   OK-gated GPU run over the complete set (it hard-waits the modes so the pass is all-together).
   Note: the 7B gap found **0 modes**, so the "modes" archetype set may be empty (continuum) and the
   VLM characterizes axes + communities — the complete picture for a gradient.

8. **Bidirectional model** — coords-only dual encoder trained (retrieval@1 ≈ 0.50); the continuous
   density/co-association/stability heads are coded but **untrained** pending the canonical
   native-backbone runs + the §6.3 landscape-vs-coverage probe. A comprehensive specs/code/wiring
   audit is queued (zero-compute) after the current cascade.

---

## Output files

Per variant (`outputs/` for 7B, `outputs_vith16plus/` for ViT-H/16+):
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
