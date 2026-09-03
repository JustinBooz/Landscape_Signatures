> **ARCHIVED 2026-09-02** — superseded; kept for the record, NOT a live document. Current state: [`v2/README.md`](../README.md) · decisions: [`v2/DECISIONS.md`](../DECISIONS.md) · results: [`v2/RESULTS.md`](../RESULTS.md).

# v2 Pipeline Audit — merged synthesis (2026-07-31)

Synthesis of seven per-family step audits (Families 0–6) covering the full analysis pipeline
as it will run on the v2 corpus (~21M rows × 3 backbones: DINOv3-7B 4096-D, AIM-7B, V-JEPA2 1664-D).
Frame of reference: `v2/ANALYSIS_REFRAME.md` (Q1–Q4 program), `graph_pipeline/_run_wsf_v2.sh`
(orchestrator), `config/candidate_signature_criteria*.yaml` + prereg YAMLs (registration authority).
Scope: recommendation synthesis only — no code was changed and no registered behavior is amended
by this document; every DROP/DEMOTE that touches registered behavior is flagged for user sign-off.

---

## 1. Executive summary

**57 steps audited** across 7 families. Recommendation counts:

| Recommendation | Count | Steps |
|---|---|---|
| KEEP | 44 | s02, s04, s04_production_recall, s06, leiden_parallel, s07, s07b, s07e, s07g, s07h, s07j, s07k, s07l, s07m, s07o, s08, s09_hdbscan_aux, s09_gpu_mst, s11, s11b, s11c, s12, s12b, s13, s14, s15–s20, s21–s24, make_axis_atlas, make_persistence_atlas, s_archetypes, build_archetype_samples, qc_archetype_images, caption_archetypes, pole_terms, legc_vocab_probes, s_content_gate |
| KEEP + grid DEMOTE | 3 | s05_graph (drop `symmetric` type), s07i (k=50), s07n (native tags, k=50, restricted pairs) |
| DEMOTE | 3 | s03_pca (single pca256 tier), s07f (native-only provenance emitter), s09c (vMF-only @ K_ref) |
| DEFER | 1 | s03b_nonlinear_dr (already absent from the v2 orchestrator) |
| DROP | 5 | s01_manifest (v2 path; guard file kept), s03c_pca_extra, s07c_dr_comparison, s10_umap_viz, s_archetypes_ksweep — four of five are already codified/self-enforcing |
| DROP-PENDING-USER | 1 | s09b_aux_comparators (FINCH) |

**Estimated compute saved by the DROP/DEMOTE/DEFER set.** Versus a naive v1-style full grid
re-run at 21M×3: **~20–35 CPU-days + ~1.5–2.5 GPU-days + ~420 GB disk** (dominated by the
deferred UMAP/PaCMAP tags at ~2–4 CPU-days/tag, the s09c 6-model soft-mixture grid, s10 viz,
the pca1024/extra-PCA tiers, and the unconsumed `symmetric` graph builds). Versus the
already-trimmed WSF v2 plan (which excludes s03b/s10/ksweep), the **incremental** saving is
**~4–8 CPU-days + ~1.5–2.5 GPU-days + ~260 GB disk**, plus removal of the three
highest-RAM-risk windows (the ~100 GB-peak `symmetric` graph builds).

**Projected critical path on 2 GPUs (frozen corpus → M1-complete):** **~13–17 wall-days**,
sequenced as: s02 normalize + content-gate apply (~1–1.5 d, IO-bound) → s04 kNN (~2–3 d;
4–5 GPU-days split across 2 GPUs) → s05 graphs + Leiden grid (~2 d; RAM-serialized builds) →
phase-3 battery incl. demoted s09c, s09/MST, s07i/g/h/e/f (~3–4 d) → s07n geodesics + WS1
s15/s16 CPU long poles (~4–6 d, largely overlapped with the GPU phases) → validation s11–s14 +
stats s21–s24 (~2 d). The gated interpretation legs (VLM Legs A/B + Leg C) add **~4–6 days**
post-freeze, giving **~3 weeks (~19–23 days) end-to-end** if the two human gates clear promptly.
Contingency: each CPU-fallback event (k=200 Leiden → igraph; MST → CPU-Kruskal at 85–105 GB
host) adds ~1–2 days and must be serialized against everything else heavy on the 125 GB box.

**Launch blockers (must clear before phase 1):**
1. **s04_production_recall OOM bug** — `base = np.array(red, dtype=np.float32)` materializes
   344 GB at 21M×4096; fix to a per-chunk streamed normalize (small change, cheapest license
   in the battery).
2. **int32 edge-count ceiling (shared by s09_gpu_mst / s07i / s07n)** — the gated corpus must
   satisfy 2·N·k < 2^31. At k=100 the ceiling is N ≤ 21,474,836 (v2 is within ~2%); at k=50
   s07n has only ~2% headroom (a 22M corpus overflows). Check the exact post-gate,
   post-dedup N against these bounds and pre-register the k=50 demotion for the
   topology/geodesic leg.
3. **s05 peak-RAM re-derivation at frozen N** — the union build scales to ~103 GB and the
   masked double-build was 119–123 GB pre-fix at 17M; re-derive before phase 1 on the 125 GB box.
4. **`permanova_v2` amendment block missing** from `config/stats_extension_preregistration.yaml`
   (only drafted in `v2/PREREG_AMENDMENTS_DRAFTS.md`) — s24 hard-refuses under `*_v2` until it
   lands; must be added (dated) before the first v2 stats run.
5. **s_content_gate** must run + emit its calibration report before the corpus freeze —
   it defines the analysis corpus every other step runs on.
6. **caption_archetypes MODELS registry re-verify/upgrade** (reframe §3 mandate) before the
   VLM legs run — not phase-1-blocking, but blocking for phase 6.

---

## 2. Merged table (sorted by phase)

Compute class is at 21M rows × 3 backbones unless noted. "Registered?" summarizes the strongest
registration anchor found by the family auditor.

### Phase A — Substrate (manifest, normalize, DR baselines)

| Step | Role / produces | Registered? | Compute @21M×3 | Recommendation | Key hazard / action |
|---|---|---|---|---|---|
| s01_manifest | v1 manifest builder; v2 identity is carried by `build_corrected_manifest.py` | Infra; V2-28/D16 reassigns the job | Trivial (never runs on v2; hard-fails on v2 stems) | **DROP** (v2 path; keep file as v1-legacy + guard) | The `_check_v2_stems` guard is the value — it prevents a lossy v2 manifest |
| s02_normalize | L2-normed fp16 memmap — the substrate every step reads | Data contract (V2-07 fingerprint, C12) | IO-bound, <1 day; ~420 GB disk across variants | **KEEP** | Sole producer; per-file bounded RAM |
| s03_pca | pca256 tier + neighbor-preservation recall | REF_PCA anchor in criteria yaml; v2 trim to [256] recorded 2026-07-16 | ~1–3 h/variant + capped-pool recall | **DEMOTE** | Single tier only; run neighbor-preservation once; the 128-vs-256 selection ritual is vacuous |
| s03b_nonlinear_dr | UMAP/PaCMAP reduced tags | Unregistered diagnostic; absent from all 8 WSF phases | CPU-days/tag if ever run | **DEFER** | Q2/Q3 geometry is measured in RAW space (s07l/s07n); cuML sample-fit would violate the no-subset-fit rule |
| s03c_pca_extra | pca1024 front-end tier | Unregistered convenience | Moot (~2–4× pca256 if run; 86 GB/variant) | **DROP** | No consumer in the v2 plan; raw-fed UMAP route obsoleted it |

### Phase B — Corpus definition

| Step | Role / produces | Registered? | Compute @21M×3 | Recommendation | Key hazard / action |
|---|---|---|---|---|---|
| s_content_gate (NEW) | 5-class membership classifier, exclusion-burden hybrid (≥0.98 precision + 4:1 odds), landscape_score, badge-never-delete | REGISTERED (`config/content_gate_prereg.yaml`; cert marker pins sha1) | Fit trivial; apply = one 172 GB mmap stream | **KEEP — LAUNCH-BLOCKING** | Corpus freeze (task #31) cannot happen without it; upstream of Q1–Q4 |

### Phase C — Graph + clustering core

| Step | Role / produces | Registered? | Compute @21M×3 | Recommendation | Key hazard / action |
|---|---|---|---|---|---|
| s04_faiss_knn | GPU kNN k∈{50,100,200} — the most reused artifact (graphs, H0, ID, geodesics, WS1) | Core registered (WSF phase-1; C11/V2-07) | ~4–5 GPU-days total (sharded ∝N²; kmax computed once, all k sliced free) | **KEEP** (all three k) | ~50 GB host resident for best_sim/best_idx — tight with concurrent lanes |
| s04_production_recall | True recall of saved neighbors vs exact brute-force | Rigor instrument (2026-05-31 battery) | ~CPU-hour/variant after fix | **KEEP (fix required)** | **BLOCKER**: upfront `np.array(red)` = 344 GB OOM; stream the normalize per-chunk |
| s05_graph | Streams 4 graph types → CSR + stats | PRUNE_ALWAYS pre-registered (WSF §2); registered Leiden substrate | CPU-hours/graph × 6 graphs/variant | **KEEP + DEMOTE types** | Drop `symmetric` (zero consumers — verify by grep); ~103 GB union-build peak at 21M — re-derive at frozen N; build mutual_snn_jaccard only if M1 scoreboard consumes it |
| s06_leiden | Grid consolidation → image_uid-keyed labels parquet | Registered ref config (REF_K/GRAPH/RES/SEED) | Trivial wrapper | **KEEP** | — |
| leiden_parallel | Executes the 13-run fractional grid on GPU cuGraph | The grid IS the registered robustness design | GPU-hours → ~1 mixed day ×3 | **KEEP** | k=200 pruned graph ≈1.6B edges > GPU guard → CPU fallback 60–80 GB host; note the escalated-prune comparability wrinkle in a prereg amendment |

### Phase D — Stability, paradigms, gate battery, validation (s07a–f, s08–s10, s11–s14)

| Step | Role / produces | Registered? | Compute @21M×3 | Recommendation | Key hazard / action |
|---|---|---|---|---|---|
| s07_stability | Partition-level 4-axis ARI/NMI record | Registered step 7; Q1 gate-regression tripwire | Trivial (minutes) | **KEEP** | — |
| s07b_cluster_confidence | Per-cluster stability vs pre-registered thresholds | Registered; s14 hard-requires its columns | ~1–2 h total | **KEEP** | Without it s14 `--require-gates` fails |
| s07c_dr_comparison | Pairwise ARI/NMI across DR tags | Unregistered; NOT in v2 plan | Trivial (vacuous: ≤1 tag in v2) | **DROP** | Subsumed by s07e + s07f; already absent from `_run_wsf_v2.sh` — deletion of a dead diagnostic |
| s07e_cross_method_consensus | Cross-backbone × paradigm co-association + AMI through the v2 rowmap; AIM falsifier quarantine | REGISTERED (criteria yaml 0.50; WSF phase-3; F5/B6/D17 in-code) | ≲1 CPU-day total | **KEEP** | Budget 30–60 GB peak (21M string-key object arrays, `_IID_CACHE`); default `jaccard_cap`, `--include-seeds` off |
| s07f_config_benchmark | Config scoreboard → canonical_config.json (warn-only consumer) | Registered-adjacent (phase-3 order); s14 reads gracefully | <1 h | **DEMOTE** | Run native-only as provenance emitter; never build DR tags to feed it; keep the registered order byte-intact |
| s08_medoids | Per-cluster medoid + exemplar samples | In STEPS + WSF phase-1; v2 image_uid contract | CPU-hours/variant | **KEEP** | Full-width manifest load 10–20 GB; feeds s14 + Q4 exemplars + webapp |
| s09_hdbscan_aux | Full-data density paradigm (EOM+leaf, 14 labelings) | Registered gate inputs (criteria yaml); Q1-named instrument | ~1 GPU-day aggregate | **KEEP** | EOM is the certified most-sensitive drowned-archipelago detector (frontier=2) — Q1 falsification-load-bearing |
| s09_gpu_mst | cuGraph mutual-reachability MSTs (cached; reused by s07i/s07k) | Infra for registered instruments | GPU-hours × ms values × 3 | **KEEP (flag loudly)** | **int32 ceiling: N ≤ 21,474,836 @ k100** (v2 within ~2%); symmetrized path ~3× beyond proven envelope; CPU-Kruskal fallback 85–105 GB host — serialize |
| s09b_aux_comparators (FINCH) | First-neighbor hierarchy comparator | Unregistered; tolerated-failure lane {9.5} | Would likely self-abort at v2 dims (centroid array > budget) | **DROP-PENDING-USER** | No Q1–Q4 consumer; hierarchy verdicts already carried by the MST/single-linkage substrate + s09 leaf |
| s09c_soft_mixture | Soft paradigm: per-point membership/entropy — the only paradigm that represents transitions | Registered-adjacent (first step of WSF phase-3; F4 trail) | Full grid ~10–30 GPU-h/variant | **DEMOTE** | vMF-only @ K_ref (+ ≤1 sweep point); the mid-run CUDA-OOM handler silently retries on CPU (days) — worst silent-degradation risk; make it fail loud |
| s10_umap_viz | 2-D viz layouts (visualization only) | Unregistered; already excluded by driver trim (line 484) | ~CPU-day/variant if run | **DROP** (confirm trim persists) | Regenerable on demand for webapp v2; nothing in Q1–Q4 reads it |
| s11_spatial | Per-cluster spatial coherence/extent/purity — s13's observed statistics | Registered via gate chain (required s14 input) | ~1–2 h/backbone | **KEEP** | Multi-GB object-array transients on mega-clusters |
| s11b_nuisance_control | Per-cluster nuisance enrichment + global AMI over the registered nuisance set (incl. v2 camera/crop/license/fov) | Registered (B17 refuses narrowing; norm_decile prereg) | 30–60 min/backbone | **KEEP** | 15–30 GB object-dtype peak; MORE load-bearing at v2 (Mapillary/Flickr/Commons mix) — Q2/Q3 artifact quarantine runs through it |
| s11c_location_weighted | Frame- vs location-weighted robustness (pano/50 m grid) | Audit-trail; WSF phase-3 order; B14 guard | <1 h/backbone | **KEEP** | Flickr burst-heavy hotspots make this a first-order caveat on every per-cluster number |
| s12_external | STL point-in-polygon sjoin sidecar + raw purity | Registered step 12; required s14 input | ~2–4 h/backbone | **KEEP** | Clustering-independent + one shared v2 manifest ⇒ **compute ONCE, share/link ×3**; quote only s12b's numbers |
| s12b_stl_enrichment | Chance-aware STL enrichment + AMI | Rigor-audit deliverable; feeds optional criteria gate | Minutes | **KEEP** | The only chance-corrected external-typology number (Q4) |
| s13_negative_controls | 100-permutation empirical p/q + spatially-matched purity null; persists nulls (B3) | Doubly registered: required s14 gate input AND the calibration source for `candidate_signature_criteria_v2.yaml` | Hours → half-day/backbone | **KEEP** | 21M-row `df.assign` copies ×100 (transient multi-GB); without it two registered v2 gates stay TBD forever |
| s14_final_assembly | Master per-image parquet + `candidate_signature_flag` under `--require-gates` | Registered terminal contract (B13 provenance guard) | ~1–2 h/backbone | **KEEP** | Biggest family RAM hazard: 30–60 GB merge peak at 21M; flag = registered SUB-test — nothing NEW may consume it as a filter |

### Phase E — Geometry / topology program (reframe-promoted)

| Step | Role / produces | Registered? | Compute @21M×3 | Recommendation | Key hazard / action |
|---|---|---|---|---|---|
| s07g_clusterability | Continuum-vs-archipelago verdict (TwoNN, dip, certified V2 gap, EOM, H0 fold-in) | REGISTERED; G6-certified; WSF phase-3 | CPU-hours (streaming, sample-capped nulls) | **KEEP** | The Q1 hypothesis-test instrument by name |
| s07i_persistent_homology | Full-data H0 barcode from GPU MST of the s04 kNN | REGISTERED (before s07g in phase-3 order) | GPU-hours/variant — at k=50 only | **KEEP + DEMOTE k** | k=200 ≈ 4.2B COO edges ≈ 50+ GB VRAM (impossible); scipy fallback dead (int32 nnz); **pre-register k=50** |
| s07h_cross_paradigm | Required per-cluster gates: density recovery + modal separation + k-means-vs-null | REGISTERED (required s14 gate; F2 trail) | GPU minutes + 172 GB stream ~1–2 h/variant | **KEEP** | Gate demoted to sub-test, not dropped; s14 hard-depends |
| s07j_id_crosscheck | LB MLE (gated) + TwoNN grids + PR bounds, prefix-masked AND dedup-collapsed | REGISTERED (LB-is-gated decision; phase-3 order) | <1 h ×3 (streaming) | **KEEP** | Dedup pair-list spike 3–10 GB (pano bursts could push higher) |
| s07k_sensitivity | Verdict-stability matrix across all setting combos | Registered order; audit-trail instrument | Trivial (reads artifacts only) | **KEEP** | Costs nothing at any N; the "no setting flips the verdict" wrapper |
| s07l_geometry_concordance | Cross-representation geometry: CKA/SVCCA/Procrustes/Spearman + full-data kNN-overlap vs nulls + ceilings; corrected partition AMI | REGISTERED — the Q2/Q3 PRIMARY (D17 one-directional aim rule, v2 rowmap guards in-code) | ~1 CPU-day (~4–5 registered pairs) | **KEEP (extend per reframe)** | Hold pair set to headline / falsifier / one-ceiling-per-backbone; rc=137 chunking lesson already in-code |
| s07m_id_extra | Bias-robust ID (DANCo/FisherS/PH-dim + ER ceiling) → quotable full-scale IDs | REGISTERED (battery-certified headline numbers) | CPU-hours ×3, N-independent (20k pool) | **KEEP** | DANCo matched-n calibration is the slow part (hours) |
| s07n_geodesics (NEW) | Graph-geodesic vs ambient distortion, fold/wormhole detection, per-point field, cross-model geodesic concordance | REGISTERED by reframe §5.3; refuses without GEODESIC_BATTERY_CERTIFIED marker | CPU-days/variant (2000-source Dijkstra over ~2.1B-edge CSR) | **KEEP + DEMOTE grid** | int32: k=100 self-refuses at 21M; **k=50 passes with ~2% margin — check at frozen N**; graph-build peak 60–80 GB; native tags only, restricted concord pairs, AIM falsifier-only (DEFER if budget binds) |
| s07o_curvature (NEW) | Local second-order geometry at 50k sample; certification battery gates any real-data claim | Registered-conditional (reframe §5.3: report-only unless certified) | CPU-hours ×3, N-independent | **KEEP** (certification IS the gate) | A failed cert is itself the registered outcome; cheap |

### Phase F — WS1/WS2 field layer (Q2 measurement layer)

| Step | Role / produces | Registered? | Compute @21M×3 | Recommendation | Key hazard / action |
|---|---|---|---|---|---|
| s15_localizability | Model-free geographic-distinctiveness field + permutation null | Registered spec (`s15_localizability_spec.md`) | ~0.5–1 CPU-day/backbone | **KEEP** | 11 GB density-query spike; consumed by s20-C5, s23, webapp |
| s16_gradient_field | Nugget-corrected variogram perceptual-edge field + 1 km edge grid | Registered spec (`s16_gradient_field_spec.md`) | ~1 CPU-day/backbone (IO-bound) | **KEEP** | Flickr hotspot tiles → ~16 GB halo gathers; mitigate with smaller `--tile-m` or per-tile cap |
| s17_admin_units | Per-image unit substrate (canton/muni/h3 r4–r7/leiden_ref) | Registered (`ws1_preregistration.yaml` levels; v2 geodata hard-error) | Tens of minutes/backbone | **KEEP** | Variant-specific leiden_ref makes the ×3 genuine |
| s18_global_frame | Rank-r MP-PCA ruler + common mode (measurement frame) | Registered (ws1 prereg: c_G=8 + sensitivity grid) | CPU-hours/backbone | **KEEP** | s19/s20-C2/s23 break without it |
| s19_unit_geometry (+s19_gpu) | Per-unit spectra/rank-ID, rarefaction, curvature gap, nesting, level nulls | Registered — the prereg IS its constant set; GPU-only project rule | ~1 GPU-day aggregate | **KEEP** | Budget 20–30 GB (acc dict + Zs) at 21M; per-chain checkpointing already resumable |
| s20_stl_concordance | STL × representation-scale (C1–C5) with cell-mosaic null | Registered (ws1 prereg block, curve-only contract) | CPU-hours/backbone | **KEEP** (C1 self-demotes to tags on disk) | No amendment needed; C2–C5 unique; feeds axis naming (Q4) |

### Phase G — Statistical-bounds extension

| Step | Role / produces | Registered? | Compute @21M×3 | Recommendation | Key hazard / action |
|---|---|---|---|---|---|
| s21_equivalence_mde | Detection-floor bracket → bounded equivalence for the continuum claim | Registered (stats yaml `mde_equivalence`) | Seconds (artifact harvest) | **KEEP** | Re-harvest (cheap) if s07n/s07o join the certified battery |
| s22_bootstrap_ci | 10 km block-bootstrap CIs for all headline scalars + ceiling-minus-cross gap | Registered (stats yaml, incl. dated rows_geometry amendment) | ~1 CPU-day aggregate | **KEEP** | Needs the v2 `cross_variant_alignment.parquet` built first; refuses the v1 rowmap (F8 rule) |
| s23_neff_audit | Moran's I + variogram range + two registered n_eff definitions | Registered (stats yaml `neff_audit`) | CPU-hours/backbone | **KEEP** | Underpins every image-level p incl. the NEW geodesic/curvature nulls; n_eff ≪ n is MORE true at 2.9× corpus |
| s24_permanova | Global variance split: geography vs capture nuisances; landscape-driven verdict | Registered — **but `permanova_v2` yaml block ABSENT today**; s24 refuses under `*_v2` | CPU-hours (8k×8k × 9 factors × 999 perms × 5 reps) | **KEEP — paperwork LAUNCH-BLOCKING** | Add the dated `permanova_v2` amendment before phase 5; newly load-bearing for Q3's construct validity on the heterogeneous corpus |

### Phase H — Interpretation + atlas (Q4; largely PHASE4_GO-gated)

| Step | Role / produces | Registered? | Compute @21M×3 | Recommendation | Key hazard / action |
|---|---|---|---|---|---|
| make_axis_atlas | MAXVAR multi-set CCA → 32 consensus axes + full-corpus scores | REGISTERED (axis_naming_spec + B21/B25; phase-2 gate-scorer input) | IO-bound ~3–5 h scoring | **KEEP** | Literal embodiment of Q3; interpret() 7 GB LABES load |
| make_persistence_atlas | Per-community cross-backbone persistence tiers + dossiers | Registered deliverable; D17 AIM amendment drafted | CPU-hours | **KEEP** | 10 GB full-N LABES load — the family's RAM spike; not a sampler dependency in v2 |
| s_archetypes | AA K=48 fit + full mixture assignment | Documented convention (WS3a; k_sweep trail) | GPU ~2–4 h anchor-only | **DEMOTE → LEGACY COMPARATOR** (user 2026-08-04) | K=48 is a convention on a corpus that changed; `s25_multi_extremity` REPLACES it as the "most characterful places" answer (no K, chance-corrected, per-place signature). Archetypes still run for continuity with the v1 vocabulary and must be LABELLED legacy in every output that quotes them. |
| **s26_local_spectrum** (NEW) | local eigenvalue DECAY PROFILE per unit as a vector → continuous profile-similarity field + operational "novel region" (divergence from STL / Urban Portrait / canton / elevation) | ANALYSIS_REFRAME §5b(ii), user-registered 2026-08-04 | CPU-hours (profiles reuse s19 machinery) | **KEEP — new primary Q2/Q3** | Supersedes SCALAR-ONLY unit-geometry reporting as the interpretive instrument (s19 itself stays: it feeds WS1 and supplies the frames) |
| **s25_multi_extremity** (NEW) | rank places by HOW MANY axes they are extreme on, vs an independent-shuffle null; above-chance axis-pole COMBINATIONS | ANALYSIS_REFRAME §5b(iii), user-registered 2026-08-04 | CPU-hours | **KEEP — new primary Q3/Q4** | Replaces archetypes as the characterful-places instrument; crisp τ + registered sensitivity sweep |
| s_archetypes_ksweep | "Is K=48 a discovery?" — verdict delivered 2026-07-08 (no natural K) | Exclusion itself registered (WSF §2) + enforced (`refuse_v2`) | Zero (refuses v2) | **DROP** (already codified) | Re-running would force a full VLM refresh for nothing |
| build_archetype_samples | Deduped controlled samples for 5 kinds + `--finalize` caption/QC sets | vlm_characterization_spec + 2026-07-02 refresh contract | <1 h | **KEEP** | ~12 GB peak; QC-prefilter contract embeds the F10 lesson |
| qc_archetype_images | F10 artifact instrument: metrics + LR artifact field + 2 human gates | F10 forensic-registered; thresholds pinned; v2 seeds generation-bound | CPU-hours + one 172 GB stream | **KEEP** | Precondition for any Q4 naming; shared-IO-pass optimization possible with content gate/atlas scoring |
| caption_archetypes | VLM Legs A/B (two-lab captions, Stage A/Σ/B) | vlm spec; reframe mandates MODELS registry re-verify (task #34) | GPU-days (∝ sample count, not corpus) | **KEEP** (PHASE4_GO + --ack-vlm gated) | One model resident at a time (VRAM); no-ECC-5090 resilience |
| pole_terms | Deterministic caption → concept distillation | Documented layer; required input to registered ws3d gate | Trivial | **KEEP** | Terminal artifact of Legs A/B; cross-leg consensus consumes it |
| legc_vocab_probes (NEW) | Leg C: per-term linear probes on Layer-A patch tokens, certification-gated | REGISTERED by reframe §5 decision 2 + `config/legc_vocabulary.yaml` | ~1 CPU-day IO total | **KEEP** | Real bottleneck is human curation, not compute; joins by key never row position |

---

## 3. DROP-PENDING-USER decision table

Only one step is a genuine pending-user drop; the other four DROPs are already codified
(guard code, orchestrator trim, or in-code refusal) and are listed for ratification only.
One uncodified housekeeping drop (s03c) is included because deleting it is not yet enforced
anywhere.

| Step | Decision status | What is lost by dropping | What still covers it |
|---|---|---|---|
| **s09b_aux_comparators (FINCH)** | **REQUIRES USER DECISION** | The parameter-free first-neighbor hierarchy comparator — one extra "breadth of paradigms" labeling family, and the per-level FINCH-vs-Leiden ARI/NMI columns s14 merges when present | The hierarchy/density verdicts are already carried by the s07i H0 single-linkage hierarchy + s09 HDBSCAN leaf modes over the same MST substrate; no gate, criteria threshold, prereg, or Q1–Q4 consumer reads FINCH (it is a tolerated-failure lane, absent from s07e's paradigm set); at v2 scale it likely self-aborts on the two 4096-D backbones anyway (level-1 centroid array trips its own memory budget) |
| s03c_pca_extra (pca1024) | Uncodified — recommend DROP, low stakes | An extra PCA ceiling tier and the UMAP front-end (86 GB/variant, ~0.5–1.5 CPU-days) | The v2 PCA trim (pca256 only) + s03b's raw `--precomputed-knn` route removed the only structural need; every remaining grep consumer is a v1-era salvage lane |
| s01_manifest (v2 execution path) | Already codified (hard-fails on v2 stems; orchestrator bakes in "NEVER --start 1") | Nothing — `build_corrected_manifest.py` carries the v2 identity payload | The file stays in-repo as v1-legacy + the `_check_v2_stems` guard |
| s07c_dr_comparison | Already codified (absent from `_run_wsf_v2.sh`; vacuous with ≤1 tag) | Pairwise DR-tag ARI/NMI within a variant | s07e per-method chance-corrected AMI + co-association axis; s07f same-variant `mean_ari_to_others` |
| s10_umap_viz | Already codified (driver trim splits the range around it) | 2-D sample layouts for eyeballing | Visualization only, never a finding input; regenerable on demand for webapp v2 |
| s_archetypes_ksweep | Already codified (`interp_common.refuse_v2` + WSF §2 registered exclusion) | A re-test of whether K=48 is a natural K | Its own delivered 2026-07-08 verdict (no natural K, nested vocabulary); re-running would force a full VLM refresh |

---

## 4. DEMOTE details — exact grid reductions proposed

1. **s03_pca** — PCA_DIMS=[256] only (already enforced in v2 config). Run the
   neighbor-preservation recall once per variant; delete/skip the `_select_pca_dim`
   128-vs-256 selection ritual (vacuous with one tier). pca256's only remaining role is the
   s07l/s07f within-model DR-ceiling anchor.
2. **s03b_nonlinear_dr (DEFER)** — no UMAP/PaCMAP tags at launch (orchestrator already
   excludes them). If ever revisited, only the full-data `--precomputed-knn` raw path is
   admissible (subset-fit violates the registered rule).
3. **s05_graph** — graph type set 4 → 3: drop `symmetric` after a grep-verify that no step
   consumes it (Leiden JOBS use snn_jaccard/mutual/mutual_snn_jaccard; s09/s07i/s07n rebuild
   their own symmetric distance graphs from the s04 arrays). Build `mutual_snn_jaccard` only
   if the M1 gate scoreboard still consumes it. Re-derive peak RAM at the frozen corpus N
   before phase 1 (launch blocker #3).
4. **s07f_config_benchmark** — run native-only on whatever configs exist, as the cheap
   provenance emitter it degenerates into (canonical_config.json for s14's warn-check +
   nuisance/geo descriptors). Never build DR tags to feed it. Do NOT remove it from the
   registered phase-3 chain (that would need user sign-off).
5. **s07i_persistent_homology** — k=200 → **k=50** (pre-register the change; physically
   forced: k=200 is ~50+ GB VRAM on a 32 GB card and the scipy fallback overflows int32;
   k=100 is VRAM-marginal).
6. **s07n_geodesics** — native tags only; **k_use=50** (int32-forced; ~2% headroom — verify
   at frozen N); concordance restricted to the registered pair set (7b↔vjepa2 headline + one
   within-model ceiling); AIM geodesic concordance is falsifier-only and DEFERs if the
   CPU-day budget binds.
7. **s07l pair set** — held to headline / falsifier / one-ceiling-per-backbone (~4–5 pairs);
   no combinatorial pair expansion.
8. **s09c_soft_mixture** — family×K grid (vMF+GMM × {½K_ref, K_ref, 2K_ref} = 6 models) →
   **vMF-only at K_ref plus at most one sweep point** (≤2 models). Keeps the
   transitions/entropy channel (the only paradigm representing gradients — Q1/Q2) while
   shedding ~2/3 of ~10–30 GPU-h/variant. The K-arbitrariness question the grid probed is
   settled by the reframe (continuum; K=convention). Additionally: change the mid-run
   CUDA-OOM handler to fail loud instead of silently retrying the model on CPU (a CPU EM
   epoch at 21M is days — the worst silent-degradation risk found in the audit).
9. **s20-C1** — self-demotes: the multi-DR AMI curve runs over "every tag on disk", which
   under canonical-raw v2 is a much smaller set. No amendment needed; C2–C5 unchanged.
10. **s12_external (execution dedup, not a grid change)** — the point sjoin is
    clustering-independent and coordinate-only with ONE shared v2 manifest: compute it once
    and share/link the sidecar across the three variant output dirs instead of 3×.

---

## 5. Disagreements / double-counting between family auditors, resolved

1. **The k-grid: Family 0 "keep all three k, marginal cost ≈ 0" vs Family 2/3 "k>50 is
   physically impossible for the graph-walking steps."** Not a real contradiction — different
   consumers. Resolution: keep all three k in **s04** (the sharded path computes kmax once;
   k=100 remains the Leiden/s05 reference, k=50 the perturbation axis), but the
   topology/geodesic leg (s07i MST, s07n Dijkstra, s09_gpu_mst mutual-reachability) is
   pre-registered to **k=50**. The three separately-reported int32/VRAM ceilings (s09_gpu_mst
   N≤21,474,836 @k100; s07i 4.2B-edge VRAM wall; s07n 2·N·k<2^31 with ~2% headroom @k50) are
   the SAME underlying constraint — counted once as launch blocker #2, not three times.
2. **s05 `symmetric` graph type: Family 0 recommends dropping with "verify zero consumers
   first."** Family 2 and 3's own step descriptions confirm independence: s09/s07i/s07n all
   rebuild symmetric distance graphs directly from the s04 arrays, never reading the s05
   `symmetric` CSR. Resolution: drop after a mechanical grep-verify; the auditors agree in
   substance.
3. **Hierarchy evidence double-claim (FINCH vs H0).** Family 3 drops FINCH partly because
   the MST/single-linkage substrate carries the hierarchy verdict; Family 2 keeps s07i for
   exactly that verdict. Consistent — the verdict is claimed once (s07i, registered), and
   FINCH's redundancy argument stands. FINCH stays DROP-PENDING-USER because it is the only
   uncodified drop with (weak) breadth value.
4. **s12 vs s12b.** Family 4 states both "s12 KEEP" and "s12's purity superseded by s12b as
   evidence" — resolved by splitting the step's two products: the point-sjoin sidecar is
   irreplaceable infrastructure (KEEP, compute-once-share-3×); the raw per-cluster purity
   numbers are superseded and must never be quoted over s12b's chance-corrected ones.
5. **Neighbor-preservation overlap (s03 vs s07l).** Family 0 notes s03's recall partially
   overlaps s07l's within-model ceilings. Resolution: s03's recall runs once per variant as a
   sanity number; **s07l is the instrument of record** for within-model geometry ceilings —
   no number from s03's recall should be quoted as a concordance result.
6. **The triple 172 GB stream (Family 6).** qc score-full, content-gate apply, and
   axis-atlas scoring each independently stream the same 7B mmap. This is an optimization
   opportunity (a shared pass), NOT three separate line items in the compute estimate — the
   executive-summary totals count the stream cost per distinct required pass, and a merged
   pass would save ~2×172 GB of IO on the anchor variant without merging the instruments
   themselves (their targets differ: capture artifact vs scene class vs axis scores).
7. **s20-C1 vs s12b STL AMI.** Both report an AMI(cluster/tag, STL). Resolution: s12b is the
   canonical-config number (gate + Q4 quotable); s20-C1 is quoted only as the
   multi-scale/multi-tag CURVE per its registered curve-only contract. No double-quoting of a
   single scalar.
8. **s07f: Family 1 "DEMOTE" while remaining in the registered phase-3 chain.** Resolved as
   stated in §4.4 — execution stays (order byte-intact, minutes of cost), meaning changes
   (native-only provenance emitter, no DR tags built for it). This mirrors the
   s14-candidate-flag resolution: demote what an artifact MEANS, not its execution.
9. **s01 "DROP" vs "the guard code is the value."** Not a contradiction: DROP applies to the
   v2 execution path (already dead by design); the file is kept in-repo precisely because its
   v2-stem guard prevents an accidental lossy manifest rebuild.
10. **s09c's registration weight: Family 3 calls it "registered-adjacent" yet demotes its
    grid.** Resolved in the demotion's favor with a caveat: the step itself stays in the
    registered phase-3 order and its output contract (columns consumed by s07e/s14) is
    unchanged — only the model grid shrinks. Because it opens the registered phase-3 chain, the
    grid reduction should be recorded as a dated prereg amendment alongside the s07i/s07n k=50
    demotions (one amendment covering all three grid changes), not applied silently.
11. **Coverage of the "landscape-vs-coverage" logic (s13 vs bidirectional §6.3).** Family 4
    notes s13's spatially-matched null is "the closest cousin" to the §6.3 probe. They are
    complementary instruments at different levels (per-cluster purity null vs field-level
    density prior) — neither substitutes for the other; both retained, no consolidation.

---

*Synthesized 2026-07-31 from seven family audit tables (Families 0–6). No code or registered
configuration was modified. All grid demotions touching registered behavior (s05 types, s07i k,
s07n grid, s09c grid) require a dated prereg amendment before phase 1; all DROPs except the
four already-codified ones require user sign-off.*
