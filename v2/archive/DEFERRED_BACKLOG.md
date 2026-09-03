> **ARCHIVED 2026-09-02** — superseded; kept for the record, NOT a live document. Current state: [`v2/README.md`](../README.md) · decisions: [`v2/DECISIONS.md`](../DECISIONS.md) · future work: [`v2/FUTURE_WORK.md`](../FUTURE_WORK.md).

# Deferred v1 backlog → v2

Internal engineering doc. Synthesized from the four deferred-work surveys, de-duplicated across the doc-version split (2026-07-06 living docs vs the superseding 2026-07-09 `FINAL_ANALYSIS.md` / `LANDSCAPE_SIGNATURES_RESULTS.md`). **Statuses current as of the 2026-07-15 fix pass** (`DECISIONS_2026-07-15.md`).

**Framing.** v2 is a full corpus rebuild — corrected crops + clean `image_uid` manifest (`build_corrected_manifest.py`, `v2/PROGRAM_SPEC.md`) + the take-all Mapillary expansion — that re-executes the entire downstream (clustering → rigor → axes/archetypes/VLM → bidirectional model → webapp, WS-F). The key consequence: **anything "designed-but-not-run" executes for free in the rebuild**, *provided WS-F invokes the standalone rigor/probe steps and not just `run_pipeline.py`* (see §3). Model-side escalation paths (heads, calibration) can be built on the corrected corpus during the phase1→6 retrain.

---

## A. AUTO — completed by the v2 rebuild at no extra decision

These need no separate decision; a clean rebuild produces them. Do not re-plan them, just verify.

| Item | Path | Note |
|---|---|---|
| Regenerate s14 candidate-signature masters | `graph_pipeline/s14_final_assembly.py` | Per-community candidate flags predate the parity/WS refresh; a clean rebuild regenerates them. Threshold-dependent §3.3 verdict unaffected. |
| s10 UMAP-viz layouts | `graph_pipeline/s10_umap_viz.py` | The *only* not-in-canonical-finish item still inside `run_pipeline.STEPS`, so a full run auto-produces it. Viz-only, never treated as clusters. Harmless. |
| WS-B clean manifest (`image_uid` join key) | `build_corrected_manifest.py` (unbuilt), `PROGRAM_SPEC.md §5` | Content-derived `image_uid` becomes the sole join key, permanently killing the F8 positional-`global_index` misalignment class. Also: classify the 108,962 `source=NaN` rows, perceptual-hash real dedup (retires all-True `is_duplicate_coord`), Datasheet, stored spatial-block splits. |
| WS-C Mapillary expansion (take-all) | `scripts/archive_ingestion/mapillary_census.py`; scrape script TO BE WRITTEN per the WS-C spec contract (`PROGRAM_SPEC.md §3`) | Census complete (18.19M CH / 17.44M new); expansion = **take-ALL thinned minus `is_pano` ≈ 6.84M** (D7; exact recount owed by the scrape spec). Merges only after the M1 verdict (`STAGING.md`). Must land in a **separate expansion manifest** (never `extend_manifest.py`/`merge_incremental` — they mutate canonical). All three backbones. |
| WS-D urban density | `graph_pipeline/outputs/crop_audit/ws_d_density.md` | **Re-scoped to prioritization-only (D11)** — under the take-all expansion it no longer changes composition; the ≤50 m building proxy is road-fabric-biased and used only for scrape ordering. |
| WS-F downstream re-derivation | `PROGRAM_SPEC.md` WS-F | All interpretation re-derived from scratch. **Never port axis names / `pole_terms.json` / ws3d verdicts forward** (`check_axis_identity.py` is designed to fail on v2). Delete stale existence-based s03/s04 checkpoints first (resume-CORRUPT on same-n new-values). |
| LABES sidecar re-key | `graph_pipeline/labes_enrich.py` | 36/36 indicators shipped+audited; v2 re-keys to `image_uid`. Verify-each-indicator-before-shipping remains standing. |
| F7 workspace hygiene | `results_1_audit.md` F7 | Substantive fixes already done; residual is a clean commit + intentionally restoring/removing deleted `coding_agent_instructions.md`, `master_ingestion.py`. No science impact. |
| Dead-code cleanup: `var_G` placeholder | `graph_pipeline/s19_unit_geometry.py:230` | Empty-slice `var_G = w[:0].sum()` (always 0.0, never read); delete during the s19 touch. |

---

## B. WORTH ADDING — fold explicitly into v2

Deferred work worth wiring into the rebuild. **The rigor-finish suite (B1) is the single biggest build-plan item** — see §3.

### B1. The standalone rigor / probe / interpretation suite (must be explicitly invoked by WS-F)

A plain `python run_pipeline.py` auto-runs only the 16 modules in `run_pipeline.py:25-42`. **Everything below is absent from `STEPS`** and requires explicit invocation in the canonical finish order. These are not new work — they are the established v1 finish that WS-F must replicate.

| Step / driver | Path | Effort | Dep / ordering |
|---|---|---|---|
| s09c soft-mixture (co-equal probabilistic paradigm) | `s09c_soft_mixture.py` | high (GPU) | first in finish; feeds s07h/s07e/s14 |
| s07i persistent homology (full-data H0) | `s07i_persistent_homology.py` | high | **before s07g** |
| s07g clusterability (continuum verdict) | `s07g_clusterability.py` | high | consumes s07i |
| s07h cross-paradigm (**REQUIRED candidate gate**) | `s07h_cross_paradigm.py` | high (GPU) | consumes s09/s09c |
| s07e cross-method consensus | `s07e_cross_method_consensus.py` | high | needs `cross_variant_alignment.parquet` |
| s07f config benchmark → `canonical_config.json` | `s07f_config_benchmark.py` | medium | — |
| s11b nuisance control (**s14 gate**) | `s11b_nuisance_control.py` | medium | after meta-alignment markers |
| s12b STL enrichment (reportable external validity) | `s12b_stl_enrichment.py` | medium | — |
| s11c location-weighted robustness | `s11c_location_weighted.py` | medium | last before s14 re-run |
| **s14 re-run** (merge gate columns) | `s14_final_assembly.py` | medium | terminal step of finish |
| s07j / s07m / s07k ID cross-checks + sensitivity | `s07j_id_crosscheck.py`, `s07m_id_extra.py` (`_run_s07m.sh`), `s07k_sensitivity.py` | high | s07k after s07j; s07m gives quotable ID (7B≈25/vith≈20/vjepa2≈13) |
| s07l geometry concordance (cross-backbone AMI 0.68) | `s07l_geometry_concordance.py` (`_run_s07l_now.sh`) | high | needs row map; CPU-only |
| s07c DR comparison (supports "no DR promoted") | `s07c_dr_comparison.py` | medium | — |
| s04 production recall audit | `s04_production_recall.py` | medium | — |
| s21–s24 stats extension (MDE/bootstrap-CI/n_eff/PERMANOVA) | `s21_equivalence_mde.py`…`s24_permanova.py` (`_run_stats_extension.sh`) | medium | prereg `stats_extension_preregistration.yaml` |
| WS1/WS2 s15–s20 probes | `s15…s20`, `s19_gpu.py` (`_run_ws12_after_vjepa.sh`, unit `ws12-tier1`) | high | s17→s18→s19; **s19 GPU-only** (raises on CPU) |
| Axis + persistence atlases (32-axis MCCA + ICA + persistence) | `make_axis_atlas.py` (+`check_axis_identity.py`), `s_axes_extra.py`, `make_persistence_atlas.py` | high | WS3 substrate for VLM + webapp |
| 48-archetype AA layer | `s_archetypes.py` (`--assign-full` for the (N,K) array) | medium | consumed by sampling/VLM/webapp |
| Archetype sampling + QC gate | `build_archetype_samples.py --finalize`, `qc_archetype_images.py` | medium | precision ≥0.98; badge-not-filter contract |
| Two-VLM captioning + pole terms | `caption_archetypes.py`, `stage_b_patch.py`, `pole_terms.py` (`_run_vlm_refresh.sh`) | high | **runs in `vlm_gemma4` env**, GPU, resumable |
| Synthetic known-answer battery — **re-certify** | `synthetic_validation.py` (`LANDSCAPE_VARIANT=synthetic`) | high | re-run iff v2 touches estimator/verdict code; else existing cert stands |

### B2. Bidirectional-model heads and analyses (fold into the phase1→6 retrain)

| Item | Path | Effort | Note |
|---|---|---|---|
| **MDN density calibration** (cov@90 ~0.69 → 0.90) | `overview.md §6.5/6.6`, `AUDIT_2026-07-06.md` Add. 4, `eval/deliverables/field_deliverables_phase6.md §3` | medium | The single standing quantitative open item; flat across phases 4–6. Add a calibration loss / hedge-weight prior / temperature to the v2 retrain. |
| **phase-6b/6c fold-in + eval** | `_run_phase6b_structured.sh`, `_run_phase6c_structured.sh`, `residualize_block_targets.py`, `model.py:637`, `loss.py` | low | Learned block weights (Kendall-Gal) + λ-ramped, **source-residualized** adversary. Trained but never evaluated into deliverables. v2 structured-sphere retrain should adopt 6c targets + run an `eval_field_deliverables` pass to promote/reject vs phase-6. |
| StabilityHead (core-vs-boundary typicality) | `model.py:538`, `loss.py:586`; `stability_weight=0` | low | Built+wired, OFF in every phase (`st=nan`). Enabling turns the s07g continuum finding into a queryable per-image transition output (Röstigraben/lakeshore). Leakage-safe (`z_img` only). |
| RankHead + OrderedLatent (adaptive-rank latent, WS4) | `model.py:271/325`, `train.py:441/139`, `loss.py:485`; `rank_weight=0` | medium | Location-conditioned active rank supervised by WS1 s19 local ID. WS1 found adaptive dim SUPPORTED (H1) → this is the natural realization; never enabled. **Not** the hyperbolic tree (that's D). |
| Phase D cross-backbone field benchmarks | `overview.md §6.5 Phase D` | medium | Field only ever trained on native4096; run the same recipe on native1280 + native1664 and compare. Inference API + webapp Predict already delivered. |

### B3. Incomplete analyses / interpretation folds

| Item | Path | Effort | Note |
|---|---|---|---|
| **Calibrate the two inactive s14 gates** | `pipeline_run_summary_1.md §7.2`, `config/candidate_signature_criteria.yaml` | low | `spatial_coherence_min` + `geodata_purity_min` still uncalibrated/non-binding. Calibrate from s13 null percentiles, then s14 re-run actually constrains candidates. |
| Cross-tab per-community local ID vs s07h gate | `embedding_structure_experiment.md §9/§3.5` | low | A Leiden community with high local L-dim that HDBSCAN calls noise = quantified fragile gradient slice. Cheap follow-up. |
| Fold s20 STL×scale concordance into WS1 interpretation | `embedding_structure_experiment.md §9` | low | s20 ran on all three backbones; the interpretive fold-in (which representation scale carries expert-typology alignment) is still open. |
| WS3b quantitative external-variable probing | `future_work.md WS3b`, `overview.md §7` | medium | Formal per-axis/per-archetype regression on geographic variables ("previewed" by axis-atlas LABES/geodata tables). The language-free interpretation backbone. |
| Image-level known-answer control (Controls C→A→B) | `graph_pipeline/image_level_control_spec.md` (+addendum), `future_work.md §2b` | high | Certifies the *transduction* (images→embeddings→verdict), not just vectors. **Best run against v2 re-extraction to re-certify the continuum verdict on v2.** C (hours, TLM3D `kunstbaute` join from `geodata/SWISSTLM3D_2026_LV95_LN02.gpkg`) → A (~148k battery, all 4 instruments must flip) → B (provider-matched dose-response). On completion add one line to `LANDSCAPE_SIGNATURES_RESULTS.md §5`. |
| F-1 archregional4096 region-only channel | `ARCH_TEXTURE_FUSION_PLAN.md` F-1, `outputs/subspaces/style_geography.md` (canton-lift 3.66×) | medium | Distilled archfused4096 reorganized typology but canton coherence unchanged (whole 48-d arch subspace sorts by pan-Swiss TYPE). Fix = split arch coords into region- vs type-directions (LDA/CCA vs canton), amplify only regional fraction → `archregional4096` reduction tag. Canonical untouched. |

---

## C. EXTERNAL ACTION — needs a human / outside step

| Item | Path | Blocked on |
|---|---|---|
| **Send the Rodewald expert-term request** | `RODEWALD_TERM_REQUEST_DRAFT.md`, `graph_pipeline/_send_methodology.py` | User fills `[bracketed]` placeholders (sender/institution/email), verifies title+affiliation, sends the DE version. The single remaining external WS3 step. Unblocks WS3c contrastive + zero-shot arch scoring; replaces `config/architecture_interim_vocabulary.yaml`. **Not auto-produced by v2** — an independent input; concordance runs on whichever axes are current. |
| Dataset v2 heavy-build — **LAUNCHED/EXECUTING (2026-07-17), no longer gated** | `PROGRAM_SPEC.md §6–8`, `scripts/archive_ingestion/reproject_fix.py` | User go for GPU/provider-heavy runs. Apple in-place reproject needs DISK_1 mounted; the Google re-download schedule is **to be re-baselined by the 10k-pano throughput pilot**, and the two pilots (stratified attrition, throughput) are themselves gated user-go items (D13). Bing DROPPED. *This is the v2 program itself.* |
| swissBOUNDARIES3D acquisition (unblocks s17 Bezirk/BFS-Nr) | `s17_admin_units.py:56`, `coverage_gap.py:9` | District/Bezirk + stable BFS-Nr municipality levels + `coverage_gap.py` v2 both blocked on boundary/reference data not on disk. Data-acquisition action, then a new sjoin. |

---

## D. DEFER BEYOND v2 — out of scope

| Item | Why defer | Path |
|---|---|---|
| Tier-C conditional flow matching (PLONK-style) | Escalation-only; no code exists; MDN gain saturated + coarse field (~20 km) so trigger never fired. Separate architecture, not produced by a plain retrain. | `train.py:33`, `eval_field.py:14` |
| Multi-resolution → hyperbolic (Poincaré) hierarchy | Empirically deprioritized: §7 experiment found H2 NOT cleanly nested (frames rotate, principal angles 20–38°) → argues *against* a tree. Large non-Euclidean rewrite. | `overview.md §6.7`, `model.py:278` |
| v_texture crop-and-re-embed lane + TextureGroundingHead | **Closed honest-negative:** NO-GO on 4 instruments (~1.4% coverage; F-0 showed content already in z_img); λ_f=0 permanent. Head pre-registered to build only on PASS. | `ARCH_TEXTURE_FUSION_PLAN.md` F-0.1, `texture_grounding_summary.md` |
| Texture teacher T2/T3 + GBIF flora teacher | Needed only for the closed grounding head; domain-gap + prototype-validity risks; superseded by phase-6 veg block. T2 paused resumable — "resume only when user says." | `texture_grounding_summary.md`, `flora_encoder.py`, `_run_flora_teacher_pipeline.sh` |
| TextureHead whole-scene / FloristicHead + elevation-partialling | Established near-negative (~12% of null; axis_1 is elevation proxy). Kept as decomposition target, weight 0 since phase-4. | `model.py:570`, `loss.py:506` |
| Stage-2/3 texture+arch λ-sweep deliberate typology | Superseded in spirit by the phase-6 structured subspace route. | `overview.md §6.8`, `future_work.md WS4` |
| Zero-shot CLIP × arch vocab scoring / WS3c contrastive scoring | Gated on the Rodewald term list (see C). Downstream of receiving expert terms. | `overview.md §6.8`, `vlm_characterization_spec.md:25` |
| WS3d insertion arm ("add-the-concept") | Ablation arm delivered; insertion arm unbuilt. NOT_SUPPORTED names already carry the "descriptive, not causally validated" caveat. | `future_work.md WS3d` |
| F-2 model input-fusion adapter | Pre-registered F-0.2 marginal test failed (+0.024 vs +0.03 bar) → DROPPED. Adopted alternative (phase-6 arch block) is built. | `ARCH_TEXTURE_FUSION_PLAN.md` F-2 |
| F-1 path-B full-coverage v_arch re-extraction | ~1–2 GPU-days, explicitly gated on user OK; distillation caps at cos 0.736. | `ARCH_TEXTURE_FUSION_PLAN.md` F-0.3 |
| Representation fusion (7B × V-JEPA2, F0–F3) | Exploratory fourth comparison axis; off the v2 critical path. v2 re-extracts all three backbones (its prerequisite) but fusion itself is unscheduled research. F0 AJIVE gate could run early with OK. | `fusion_spec.md`, `future_work.md` |
| Nonlinear capture-source invariance | **Parked** ("next week"): root cause is source nonlinearly baked into frozen DINOv3; phases 6/6b/6c + linear nulling all failed. Needs a learned nonlinear transform, risks the geo field. | `project_semantic_subspaces.md` |
| Raw-fed nonlinear-DR baseline (s03b `--precomputed-knn`) + s03c | Diagnostic-only; DR never promoted. Coded+smoke-tested, dropped off critical path. Run only if s07f/s07e baseline persistence is wanted. | `s03b_nonlinear_dr.py` (`_run_raw_umap_baselines.sh`) |
| s21 unequal-mass / anisotropic MDE extension | Current bound covers equal-mass isotropic modes; extension is future statistical work. | `FINAL_ANALYSIS.md §7` |
| On-demand batteries (drowned, axes32, gap-V2) | Certified; re-run only if an estimator/verdict changes. | `_run_drowned_battery.sh`, `_run_axes32_battery.sh`, `_run_gap_battery.sh` |
| Distortion / provider-lens subcommand; s19x_h3r7; s_archetypes K-sweep | Delivered/established one-offs; re-run only if providers change / K changes. K=48 is a documented convention (no natural K). | `qc_archetype_images.py distortion`, `s19x_h3r7.py`, `s_archetypes_ksweep.py` |
| Non-road SCENE corpus (Wikimedia/Flickr) | v2 sources LOCKED to Mapillary+Google+Apple; separate modality, gated heavy harvest. | `scripts/corpus_expansion/`, `dataset_expansion_spec.md` |
| Flora v_flora channel + FloraGroundingHead | Prereg go/no-go frozen; whole-scene flora recovery is ~entirely elevation. Needs a segmenter decision + GPU OK. | `eval_flora_within_band.py`, `config/flora_vegetation_prereg.yaml` |
| Open Q: does visible texture add signal beyond topography? | The unresolved scientific question the (closed) v_texture channel was meant to answer. Residual beyond-topography ~0.05. | `overview.md §6.8`, `texture_grounding_summary.md §2` |
| Descriptor-fusion input-vs-aux decision | Deliberate human call; per 2026-07-09 FINAL_ANALYSIS the descriptor-input route is "formally closed." | `overview.md §6.8`, `fusion_spec.md` |
| Minor dead-code: `characterize_reorg._match_relabel` identity placeholder | Intentional no-op; real Hungarian matcher never needed. | `bidirectional_model/characterize_reorg.py:129` |

---

## 2. Group B recommended shortlist (highest-value, on critical path)

**Must-do in v2 (the finding + deliverable depend on them):**
1. **B1 rigor-finish suite** — without it, `candidate_signature_flag` is built without its gates and the continuum verdict has no s07g/s07i/s07h backing. This is not optional; it *is* the canonical finish (see §3).
2. **Calibrate the two s14 gates** (B3) + **s14 terminal re-run** — cheap, and without it the two gates stay non-binding and the masters are gate-incomplete.
3. **MDN density calibration** (B2) — the single standing quantitative open item on the field; fold a calibration term into the v2 bidir retrain.
4. **phase-6b/6c fold-in + eval** (B2) — adopt source-residualized block targets in the structured-sphere retrain and run the missing eval pass to promote/reject.
5. **Image-level control C→A** (B3) — run against the v2 re-extraction to re-certify the continuum verdict on the corrected corpus; C is hours.

**Optional / nice-to-have (do if bandwidth):**
- StabilityHead + RankHead enable (B2) — additive queryable outputs, but the field verdict doesn't move; enable only if transition-detection / adaptive-rank is a wanted deliverable.
- Phase D cross-backbone field benchmarks, WS3b regression layer, F-1 archregional4096, the three low-effort interpretation folds (local-ID×s07h, s20×scale) (B3).
- s07c DR comparison, s04 production recall (B1 tail) — supporting evidence, not headline.

---

## 3. Items that change the v2 build plan

1. **WS-F must invoke the standalone rigor finish, not just `run_pipeline.py`.** `run_pipeline.py:25-42` auto-runs 16 modules; **every gate/probe in B1 is absent from `STEPS`.** The build plan must schedule the documented finish order after step 14: `s09c → s11b → s12b → s07i → s07g → s07h → s07e → s07f → s11c → s14(re-run)`, plus s07j→s07k, s07m, s07l, s21–s24, s15–s20, atlases, s_archetypes, sampling/QC, VLM. Ordering constraints are load-bearing (**s07i before s07g**; **s07k after s07j**; **s17→s18→s19**, s19 **GPU-only**). The finish's terminal `s14` re-run is what merges the gate columns — a plain step-14 run predates the gates.
2. **New heads trained during the phase1→6 retrain.** Adding MDN calibration (a new loss term), and optionally StabilityHead (`--stability-head --stability-weight`) and RankHead (`--rank-weight`, supervised by s19 output), changes the training recipe and requires the WS1 s19 local-ID artifact to exist *before* the RankHead-enabled bidir run — a dependency edge from the pipeline finish into the model retrain.
3. **phase-6c residualized block targets** require `residualize_block_targets.py` to run against the v2 `outputs/subspaces/B_source.npy` before the structured-sphere retrain — a new pre-step, and an `eval_field_deliverables` pass after.
4. **Image-level control** needs the TLM3D `kunstbaute` join (Control C) wired as a v2-corpus enrichment, and a battery-injection harness (~148k union) run through the *byte-identical* v2 embedding+graph path — a new module (`no runnable module exists yet`) plus GPU window.
5. **Cross-variant machinery must be rebuilt, not ported:** regenerate `cross_variant_alignment.parquet` (`build_cross_variant_rowmap.py`) + the `META_ALIGNMENT_REPAIRED` / `POST_ALIGNMENT_REFRESH_DONE` markers before any cross-backbone step (s07e/s07l) or gate consumes them. `image_uid` (WS-B) simplifies but does not remove this for the three-backbone joins.

---

## 4. Closing recommendation

**Treat v2 as three layered commitments, in order:**

1. **Rebuild + canonical finish (mostly A + all of B1).** The corrected corpus + `image_uid` manifest re-executes clustering and, *if WS-F schedules the full rigor finish*, regenerates every gate, probe, ID estimate, atlas, and VLM layer for free. The one true risk is treating `run_pipeline.py` as the whole pipeline — it is 16 of ~40 steps. Codify the finish order in the WS-F driver and gate on artifacts, not markers (`feedback marker≠validated`).

2. **A small, high-value model upgrade (B2 shortlist).** During the phase1→6 retrain, fold in MDN density calibration (closes the only standing quantitative open item), adopt phase-6c source-residualized targets + run the missing eval, and enable RankHead if the adaptive-rank field is wanted (WS1 already endorses it). These are the deferred items where "designed but off-by-default" becomes "trained on the corrected corpus" at low marginal cost.

3. **Re-certify, then decide the rest.** Run synthetic_validation only if v2 touches estimator code; run the image-level control against v2 to re-certify the continuum verdict on the corrected crops. Everything in D stays parked — most of it (v_texture, F-2, whole-scene TextureHead, hyperbolic tree) is a *decided honest-negative or empirically-deprioritized*, not merely unfinished, and resurrecting it would need new evidence, not just a rebuild.

**The one external action to unblock now:** send the Rodewald term-list request (`RODEWALD_TERM_REQUEST_DRAFT.md`). It is the sole gating input for the WS3c/arch-vocabulary track and is independent of — and slower than — the compute rebuild, so its latency should overlap Phase 1, not follow it.