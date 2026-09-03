> **FROZEN v1 RECORD** (moved to `v1/` on 2026-09-02). This is the v1 finding, valid until v2 validates; it is NOT a live document. Live state: [`v2/README.md`](../v2/README.md).

# Swiss Landscape Signatures — FINAL ANALYSIS

**The capstone synthesis of the full compute campaign.** Written 2026-06-10 at the close of the
overnight chain: the strict-sequential finish-all driver (clustering finishes + WS1/WS2 probes +
image-level VLM characterization), the bias-robust intrinsic-dimension cross-check (s07m), and the
pre-registered statistical-bounds extension (s21–s24), all **complete and artifact-verified**, and
**brought current to 2026-07-09**. Since the first writing the interpretation layer has been
refreshed end-to-end (the 2026-07-04 QC-gated VLM re-characterization), the bidirectional field
model has been trained and audited, and the drowning alternative-hypothesis has been closed from
both directions plus the archetype layer's K=48 granularity resolved (Appendix B); all are folded
in below and in Appendices A–B. All of it is interpretive enrichment, downstream modelling, or
additional certification: **no verdict in §1–§4 depends on any of it, and none of it moved.**

This document synthesizes; it does not replace. The full result narrative is
`LANDSCAPE_SIGNATURES_RESULTS.md`, the per-test index is `TEST_STRUCTURE_AND_RESULTS.txt`, and the
forensic correction record is `results_1_audit.md` (§8 has the complete map).

------------------------------------------------------------------------------

## 1. The question, and the answer

**Question.** What is the structure of Switzerland's visual landscape? 

**Answer.** **It is a continuum.** Four independent instruments (dip test,
persistent homology H0, HDBSCAN density structure, certified density-mode persistence) read
continuum on every backbone; none reads archipelago, across 168–210 parameter combinations per
backbone. The finding is **representation-general**: it reproduces on two DINOv3 models and on
V-JEPA 2.1, a different model family with a different training principle. Discrete
"candidate signatures" collapse to ≈ 0 under honest cross-paradigm gating. The count is a
threshold artifact, and we report the sensitivity curve, not an integer. The continuum is not
noise: it carries real, geographically-structured, expert-typology-aligned signal, and on the
DINOv3 backbones geography out-explains every capture nuisance. The right scientific object is
the **gradient and its axes**, not a list of types.

One sentence for reuse elsewhere: *Leiden identifies visual-embedding communities; communities
stable across the robustness checks are treated as candidate landscape signatures, and after the
full battery, almost none qualify as discrete, because the landscape itself is a continuum.*

------------------------------------------------------------------------------

## 2. The evidence pyramid

Each layer is methodologically independent of the ones below it; the verdict survives all five.

**Layer 1: Direct clusterability instruments (full 7.2 M, no subsampling).**
Dip statistic 0.0053 / 0.0039 (≪ 0.01 ⇒ unimodal); H0: one connected piece holds 99.993% of
points, persistence gap-ratio 0.032–0.043 (≪ 1); HDBSCAN finds no density valleys (EOM chains
into ~2 mega-blobs; leaf-mode noise 94–98%); the certified V2 density-mode-persistence gap finds
**0 persistent modes on all three backbones** (gap −12.49 / −14.31 / −15.61). Robust across every
tested parameter regime (s07k: 0 archipelago outcomes in 546 total setting combinations). The
remaining alternative reading (discrete types exist but are hidden ("drowned") by the tail of
low-signal embedding dimensions) is closed from both directions (2026-07-09, Appendix B): the
instruments still detect a planted archipelago at the real data's own tail/signal ratio, and no
archipelago appears when the tail is removed and the chain is re-run in the signal subspace alone.

**Layer 2: Co-equal clustering paradigms.** Leiden, HDBSCAN, soft-mixture, FINCH, k-means
disagree exactly the way paradigms disagree on a gradient: graph communities are seed-stable
(ARI ≈ 0.8) but k-/graph-sensitive; density extraction collapses or fragments; calibrated
soft-assignment puts **89–98% of images in transition zones**. The strict cross-paradigm gate
passes ≈ 1 community per backbone, and that "1" moves 54→3 (7B) / 58→2 (ViT-H) / flat at 1 (V-JEPA2) as the modal
threshold sweeps. The discreteness flag, not the region, is threshold-dependent.

**Layer 3: Cross-model robustness.** 7B↔ViT-H share the manifold (CKA 0.899, SVCCA@32 0.968,
distance-Spearman 0.909, partition AMI 0.684 = 76% of the seed ceiling). Cross-family
(DINOv3↔V-JEPA2) the leading ~32-D subspace still agrees at SVCCA ≈ 0.90 while fine cuts diverge
(CKA ≈ 0.47, AMI ≈ 0.53). The dominant low-D gradient is shared property of the landscape, the
cut lines are model choices. The flagship candidate community corresponds across backbones at
Jaccard 0.958: regions are real, their "discreteness" is not.

**Layer 4: Geographic and external structure (WS1/WS2).** The distinctiveness field beats a
coverage-matched null (88/87/79% of grid significant; cross-model grid Spearman up to 0.973);
perceptual-edge fields agree across the DINOv3 pair (0.914) and align with official STL boundaries
at 2.4–2.7× chance; cluster↔STL AMI 0.148/0.150/0.082 vs nulls ~0.04; the STL signal lives in the
first 2–8 "ruler" dimensions (η² ≈ 0.21). The expert typology tracks the dominant gradient.
The scale companion (WS1): matched-n intrinsic dimension falls monotonically canton ~21 →
municipality ~11, and local frames **rotate rather than nest** (0 noise-corrected shared dims,
nesting fraction 0.0): a continuum's geometry, not a taxonomy's.

**Layer 5: Statistical bounds (pre-registered s21–s24 + s07m).** All of the above carries
spatially-honest uncertainty: effective-n audited (long-range components are worth only ~16–23
independent blocks, so no naive 7.2 M p-values anywhere); 95% block-bootstrap CIs are tight and
the cross-model ceiling-minus-cross gaps exclude zero in all three pairs (the "arbitrary cuts"
reading is statistically solid); PERMANOVA decomposition shows geography out-explains every
capture nuisance on both DINOv3 backbones (5/5 replicates), and *fails* on V-JEPA2 (0/5,
source R² 0.231 ≈ 5× geography), quantifying the cross-family caveat; the pre-registered
equivalence statement bounds what could hide: any comparable discrete structure would have to be
**≥ ~14× less separated** than the regime the instruments demonstrably detect.

------------------------------------------------------------------------------

## 3. Headline numbers (the short table)

| Claim | 7B (native4096) | ViT-H (native1280) | V-JEPA2 (native1664) |
|---|---|---|---|
| Continuum verdict (4 instruments + s07k) | continuum, 0/210 archipelago | continuum, 0/210 | continuum, 0/168 (unanimous) |
| Density-mode persistence gap (V2, certified) | −12.49 (0 modes) | −14.31 (0 modes) | −15.61 (0 modes) |
| Intrinsic dimension (s07m, battery-certified) | **~25** (24–27) | **~20** (20–24) | **~12–13** (12–16; genuinely low) |
| Leiden communities @ reference | 116 (mod. 0.937) | 103 (mod. 0.929) | 113 (mod. 0.952) |
| Robustly-discrete signatures | ≈ 0 (curve 54→3) | ≈ 0 (curve 58→2) | ≈ 0 (flat at 1) |
| Cluster↔STL AMI [95% CI] | 0.148 [0.145, 0.166] | 0.151 [0.147, 0.167] | 0.082 [0.083, 0.095]† |
| Cross-partition AMI vs 7B [CI] | — | 0.684 [0.681, 0.692] | 0.529 [0.525, 0.541] |
| Geometry vs 7B (CKA [CI]) | — | [0.896, 0.902] | [0.489, 0.503] |
| PERMANOVA verdict (geo vs nuisance) | landscape-driven 5/5 | landscape-driven 5/5 | **NOT confirmed 0/5** |
| Localizability field vs coverage null | 88% sig. | 87% sig. | 79% sig. |
| Edges vs STL boundaries (lift) | 2.44× | 2.38× | 2.66× |

† point-below-CI is a benign block-resample shift (point uses all images; CI resamples 50-km cells).
MDE / equivalence (suite-level, pre-registered): detection bracket [7.9, 14.1] noise-sd for K=8
equal-mass modes; conservative because battery n (150 k) ≤ real n (7.2 M).

------------------------------------------------------------------------------

## 4. Why the result can be trusted

This campaign's defining property is that **every instrument was validated on known answers before
being believed on real data, and every major correction is on the record**:

- **Known-answer certification.** The synthetic battery (true blobs, true continuum, known-ID
  manifolds, overlap sweeps, bridged datasets) runs through the *real* pipeline steps. The verdict
  stack labels true blobs archipelago and a true continuum continuum; the V2 gap fires on genuine
  2-hump data (n_modes ≈ 2 exact) and stays quiet on ramps; DANCo recovers known dimension up to
  ~40 at our sample size.
- **Retired instruments stay retired.** The V1 gap statistic was found to measure concentration,
  not multimodality (it fired on a true continuum under two different nulls): retired and rebuilt
  as V2. The earlier "archipelago" H0 reading was a bridge-edge bug (gap-ratio 21.76 → 0.032 after
  the fix). The "0% soft-mixture ambiguity" was a high-D saturation artifact (calibrated: 89–98%).
  Neighbour-MLE intrinsic dimension was pinned at the Eckmann–Ruelle resolution ceiling (~14).
  The s07m panel corrected it ~2× upward for DINOv3, which *strengthens* the continuum.
- **The audit trail is complete (F1–F11;** F10 = the VLM v1 naming contamination, F11 = the
  bidirectional split leak of §A.3**).** Most consequentially, F8: positional image_id was never
  a cross-variant key; the repair (verified row-map + meta realignment) moved cross-backbone AMI
  from 0.05 to 0.68 and **withdrew** the "model-specific clusters" claim, replaced by the
  CI-bounded "shared gradient, different cut lines" finding. F9: parallel self-healing GPU lanes
  produced lying markers and CUDA crashes; the campaign finished under one strict-sequential
  driver, and **all completions are artifact-verified, never marker-trusted** (the stats-ext
  lane's own marker reads .FAILED purely from a historical, already-repaired ledger entry; the
  16 artifacts and rc=0 reruns are the ground truth).
- **Pre-registration where it bites.** Candidate criteria, WS1 hypotheses, the s20 null, and the
  entire statistical-bounds extension were registered before their runs
  (`config/stats_extension_preregistration.yaml`, `config/ws1_preregistration.yaml`).
- **No representation is crowned.** Canonical = raw embeddings, zero DR; PCA/UMAP/PaCMAP are
  demoted diagnostics; backbones are a comparison axis. Nothing in the headline depends on a
  representation choice we made.

------------------------------------------------------------------------------

## 5. What the continuum consists of (the interpretation layer)

Having established *that* it is a continuum, the campaign's second half characterized *what
varies along it*:

- **32 shared axes (axis atlas; expanded 16→32 on 2026-07-02, axes 1–16 identical,
  identity-gated).** Multi-set CCA across the three backbones' whitened subspaces:
  embedding-intrinsic (fixed before any covariate is loaded), cross-model agreement 0.98→0.76,
  then *named* post-hoc against LABES/geodata (naturalness↔urbanization, forest enclosure, the
  LABES perception axis, …). Several higher axes correlate ρ ≤ 0.13 with every covariate:
  meaningful visual structure language and indicators don't yet name.
  **Naming refreshed 2026-07-04** from QC-cleaned samples (the v1 names for axis08/axis15/axis16−
  were capture-artifact-driven, forensics `results_1_audit.md` F10): all 32 axes now carry
  cross-model VLM names (e.g. axis08 = "Enclosed Artificial Infrastructure vs. Open Natural
  Landscape", the direction the glitch frames had been masking; axis21 = an honestly-labeled
  day/night photometric axis), plus consensus concept profiles (`pole_terms.json`, 287/300 parts).
- **A persistence atlas of regions.** 13 STRONG + 23 MODERATE of 116 reference communities
  reproduce across both other backbones: the named *regions of the gradient* worth talking about.
- **300 VLM-characterized parts (2026-07-04 refresh; supersedes the 76-part v1).** Two
  independent-lab VLMs (Qwen3.5 + Gemma-4-E4B) captioned **300 parts (32 MCCA axis poles + 32 ICA
  poles + 48 archetypal-analysis archetypes + 116 community medoids) over a 50,531-image caption
  set.** Stage A produced **109,441 good captions** (Gemma 98.0% / Qwen 93.7% pass); Stage B
  re-grounded them at the patch level on the 32-axis projectors (**136,215 region captions over all
  300/300 parts, cross-backbone agreement 0.430**) and the consensus concept profiles distil to
  `pole_terms.json` (287/300 parts). The refresh is QC-clean: the `qc_archetype_images.py` instrument
  stripped the capture-artifact contamination that had driven the v1 axis08/axis15/axis16− names
  (forensics `results_1_audit.md` F10), and a companion lens/distortion audit finds **no
  radial-reprojection signature in any provider**. Notably there was still no "modes" set to caption
  (the certified gap found zero density modes) so the language layer describes poles and regions of
  a gradient, which is itself a continuum datum.
- **Scale is a dimensionality dial (WS1).** Zooming in shrinks effective dimension (canton ~21 →
  municipality ~11, matched-n, ×3 backbones) while local frames rotate rather than nest, and
  per-place dimensional "thickness" (IQR 2–4× null) is itself a landscape property. Detail:
  `WS1_SCALE_DIMENSIONALITY_RESULTS.md`.
- **Where character changes fastest.** The nugget-corrected perceptual-edge field (~2,900+ edge
  cells, model-agreed) plus the localizability field give policy-grade *maps* of distinctiveness
  and transition sharpness: the operational outputs a continuum supports (gradients and
  thresholds, not hard type boundaries).

------------------------------------------------------------------------------

## 6. Implications

1. **For landscape typology (STL).** The official typology is *vindicated as a projection* (it
   tracks the dominant low-rank gradient far above chance) but the underlying visual reality is
   continuous and scale-adaptive. Finer or coarser typologies are equally valid cuts; none is
   "the" natural one. Mapping, regulation, and communication should treat type boundaries as
   useful conventions drawn on a gradient, with the edge map marking where the gradient is
   genuinely steep.
2. **For methodology.** Clustering 7 M images *always* returns clusters; the contribution here is
   the certified instrument stack that distinguishes "clusters because discrete" from "clusters
   because we cut a gradient", plus the demonstration that the honest answer needs full-data
   topology, co-equal paradigms, cross-family models, known-answer certification, and
   spatially-honest inference together.
3. **For representation choice.** DINOv3 embeddings are landscape-driven (PERMANOVA 5/5);
   V-JEPA 2.1 *contains* the landscape field (geography significant, survives within-source
   restriction; corroborates the continuum's shape) but is **dominated by capture source/season**
   (R² 0.231/0.098 vs 0.043) and should not be used stand-alone for landscape representation.
   Its complementary strengths (smoothest field, strongest edge lift, most compact) are exactly
   what the fusion spec (F0–F3, `bidirectional_model/fusion_spec.md`) is designed to test.
4. **For the next build (WS4).** The bidirectional model is continuum-native: adaptive local rank
   parameterized by WS1, density spread supervised by localizability, edge preservation supervised
   by the gradient field, Leiden anchors demoted to overlay. It has been trained through six
   generations (phase-1 through phase-6); the current served, evaluated **model of record is
   `bidirectional_model/checkpoints/phase6_structured/best_val_nll.pt`** (2026-07-09). The §6.3
   landscape-vs-coverage probe passes on the leak-free spatial split (§7, Appendix A.3), so a
   *learned* field confirms what the model-free localizability field showed. Field metrics are
   essentially flat across phases 4 through 6 (MDN gain +1.66 to +1.78 nats, mode-localization
   median ~20 km, HPD cov@90 ~0.69), so no clustering verdict depends on the model and none moves;
   what phases 5 and 6 add is the deliberate texture and architecture channels (§7), not field
   performance. Density calibration remains the one open modelling item.

------------------------------------------------------------------------------

## 7. Open items (exhaustive, as of 2026-07-09)

- **⭐ Image-level known-answer control**: the designated NEXT validation. It certifies the
  *transduction* (image corpus → embedding → graph), not just the vectors: push a real Swiss corpus
  plus alien classes through the byte-identical canonical path and require all four continuum
  instruments to flip, with an alien-fraction dose-response follow-up. Spec'd 2026-07-03
  (`graph_pipeline/image_level_control_spec.md`); not yet run.
- **Texture / architecture deliberate-signature track: now substantially delivered (2026-07-09),
  by a different route than first planned.** The 2026-06-19 reframe treated vegetation-composition
  ("texture") and architectural detail as *required core* signature parts. The first plan (a λ-knob
  reduction tag stapling re-extracted `v_texture` / `v_arch` descriptors onto `z_img`) was superseded:
  the direct-appearance `v_texture` descriptor reached only ~1.4% coverage, and the F-0 diagnostics
  showed the building and vegetation content is *already inside* `z_img` (locate it, do not
  re-extract). The adopted approach is instead **structured subspaces of the learned joint sphere**.
  In phase-6 (`structured_sphere`) the 256-d sphere is carved into a vegetation block (dims 0–31), an
  architecture block (32–79) and a rest block; block heads read only their slice and predict the
  veg/arch subspace coordinates as a dense aux, forcing that content into those dims. The architecture
  block is masked to building-present frames and made **source-invariant by a gradient-reversal
  adversary** (the raw architecture axis was found to split by capture source; the adversary strips
  that, so the axis carries regional building *character*, steerable, not built-ness plus camera).
  A supporting result: the architecture-style subspace, taken orthogonal to vegetation (48-d, on 25k
  building frames, co-located frames <1 km excluded), carries strong regional signal: **canton-lift
  3.66×**. The channels are reported alongside the emergent clustering, never crowned, and the
  canonical clustering is untouched. Still open on this track: the phase-6b/6c refinements (learned
  block weights, source-residualized targets) are not yet evaluated, and the descriptor-fusion route
  is formally closed rather than pursued.
- **Density calibration of the bidirectional field**: mode-localization is good across phases
  (phase-6 model of record: median 20.3 km, P<25 km 56.0%) but the density head is overconfident
  (HPD cov@90 0.687 vs 0.90 nominal, stable near ~0.69–0.70 across phases 4–6); recalibration is the
  standing open modelling item.
- **⭐ Rodewald term list**: the expert landscape-character vocabulary anchors the deferred
  contrastive/scoring phase of WS3c; the request is now **drafted, send-ready**
  (`RODEWALD_TERM_REQUEST_DRAFT.md`, German + English). Sending it is the remaining external step.
- ~~WS3d causal-ablation battery~~. **✅ DELIVERED 2026-07-08**, no longer open: 20/32 axes
  saliency-confirmed; 69/296 powered concept tests CAUSAL_CONFIRMED (median 0.47σ, specificity
  4.1×); 50/125 poles carry ≥1 causally confirmed concept; verdicts merged into
  `pole_terms.json`. Full record: `LANDSCAPE_SIGNATURES_RESULTS.md` §5 +
  `graph_pipeline/outputs/ws3d/ws3d_report.md`. Still open from this track: the *insertion*
  direction (add-the-concept check) is unbuilt, and the NOT_SUPPORTED poles' names now carry an
  explicit "descriptive, not causally validated" caveat.
- **Raw-fed nonlinear-DR baseline**: coded (`s03b --precomputed-knn`), deliberately
  de-prioritized; diagnostic only.
- **s14 candidate masters**: predate the parity/WS refresh; harmless to the (threshold-dependent)
  §3.3 verdict but should be regenerated before any external citation of per-community flags.
- **Unequal-mass / anisotropic MDE scope**: the s21 equivalence bound covers equal-mass isotropic
  modes; extending the battery is future statistical work.

------------------------------------------------------------------------------

## 8. Document map

| Document | Role |
|---|---|
| `LANDSCAPE_SIGNATURES_RESULTS.md` (+ `.txt`) | The consolidated results narrative (§3.5 = statistical bounds) |
| `TEST_STRUCTURE_AND_RESULTS.txt` | Every test/probe, outline + annotated results, one file |
| `results_1_audit.md` | Forensic record of all corrections (F1–F11) |
| `WS1_SCALE_DIMENSIONALITY_RESULTS.md` | The zoom-vs-dimensionality companion analysis |
| `future_work.md` | WS1–WS5 plans incl. the WS4 rework + fusion pointer |
| `bidirectional_model/fusion_spec.md` | DINOv3+V-JEPA2 representation-fusion spec (F0–F3) |
| `pipeline_run_summary_1.md`, `methods_summary.md`, `overview.md` | Run detail, methods, project frame |
| `embedding_structure_experiment.md` | WS1/WS2 probe design + deviations |
| `config/stats_extension_preregistration.yaml`, `config/ws1_preregistration.yaml` | Pre-registrations |
| `graph_pipeline/outputs*/stats_ext/`, `id_extra_native*.json` | Statistical-bounds + corrected-ID artifacts |

*The appendix follows: it folds in the delivered Stage B grounding (since refreshed), the V-JEPA2
s24 provenance, and the now-trained, audited bidirectional field.*

------------------------------------------------------------------------------

## Appendix A — Post-2026-06-10 addenda *(brought current 2026-07-09)*

This appendix folds the post-body work into the capstone: the delivered Stage B patch grounding
(since **refreshed end-to-end** in the 2026-07-04 QC-gated re-characterization), the full provenance
of the V-JEPA2 s24 caveat, the rerun trail (including the bidirectional field, now **trained through
phase-4 and audited**) and the image-path resolver that makes the grounding trustworthy. **No
verdict in §1–§6 changes**: every addendum here is interpretive enrichment or method provenance,
not new evidence for or against the continuum.

### A.1 Stage B — patch-level VLM grounding (delivered 2026-06-12; refreshed 2026-07-04)

The image-level characterization of §5 named *whole* archetype images. Stage B grounds those names
at the **patch level**: cross-backbone patch tokens + attention surgery → a per-image 4-signal
saliency map (axis ‖ backbone-A ‖ backbone-B ‖ consensus) → region crops, each captioned by **both**
independent-lab VLMs (Qwen3.5 + Gemma-4-E4B). It was first delivered 2026-06-12 (76 parts), then
**re-grounded end-to-end in the 2026-07-04 QC-gated refresh** on the expanded 32-axis projectors and
the full 300-part census. The version of record:

| Stage B output (2026-07-04 refresh) | Value |
|---|---|
| Grounded region captions, total | **136,215** |
| Parts characterized | **300** — 32 MCCA axis poles + 32 ICA poles + 48 AA archetypes + 116 communities (300/300 covered) |
| Caption-set images | 50,531 |
| Mean cross-backbone region agreement | **0.430** |
| Density-mode set to caption | **empty** — the certified gap verdict found 0 density modes, so there is nothing to caption; an absence that is itself a continuum datum |

This supersedes the pre-refresh v1 Stage B (76 parts / 183,023 region captions / agreement 0.42),
which was built before the QC instrument stripped the capture-artifact contamination of the v1 names
(§5; `results_1_audit.md` F10).

**Reading.** The grounding corroborates §5 rather than amending it: at cross-backbone agreement
0.430 the backbones place their attention on substantially *different* image regions while still
agreeing on the named axes and reproducing the same regions of the gradient. That is exactly the
§2-Layer-3 / s07l four-quadrant signature (**shared low-dimensional geometry, model-specific fine
detail and cut lines**) now visible at the pixel level: the same continuum read through different
attention deployments. It does **not** create discrete structure, and nothing in §1–§6 turns on it.

### A.2 The V-JEPA2 s24 caveat — full provenance

The cross-family caveat carried in §2 (Layer 5), §3 (PERMANOVA row), and §6.3 (*V-JEPA2 is
**NOT confirmed** landscape-driven (0/5); source R² 0.231 ≈ 5× geography 0.043*) rests on a
**repaired** run, and the repair matters enough to record in the capstone:

- **The failure.** s24 PERMANOVA on V-JEPA2 first exited rc=1 instantly: `ArrowInvalid: No match
  for FieldRef.Name(capture_date)`. The V-JEPA2 sidecar projection had carried source / image_type /
  is_ugc / suffix / pano_id across from the hub variant, **but not `capture_date`**, so the season
  factor was simply absent.
- **The fix (two independent layers).** (1) `s24_permanova.py` was made schema-aware: a degenerate
  / missing factor is now *skipped and disclosed* via `report.factors_skipped` rather than crashing
  a whole run. (2) With user OK, `scripts/one_off/project_capture_date_vjepa2.py` projected the real
  capture dates onto the V-JEPA2 manifest through the confident alignment map:
  **7,105,442 / 7,215,132 rows = 98.48%** matched (737 duplicate ids kept-first; manifest now 20
  columns).
- **The validation (no-stale-results discipline).** The 7 pre-existing columns' SHA-256 checksums
  were **byte-identical** before/after, row count and order unchanged; the projected month profile
  is faithful to source (V-JEPA2 27.1% parseable in months 3–10 vs ViT-H 27.7% over the same
  months, consistent with the 4 season levels used in the DINOv3 s24 runs); 8/8 alignment
  spot-checks matched. The `.bak` was dropped post-validation.
- **The result is therefore real, not an artifact of a missing column.** The standalone rerun
  (rc=0) with the **real** projected dates returns NOT-confirmed 0/5: source R² 0.231, season 0.098,
  geography 0.043; and geography is still p=0.001 *and survives the within-source restriction*, so
  V-JEPA2 genuinely *contains* the landscape field but is *dominated* by capture appearance. The
  §6.3 recommendation (do not use V-JEPA2 stand-alone) stands on a validated run.

### A.3 Rerun provenance, and the bidirectional field (trained through phase-6, post-audit)

- **Parity fold-in (2026-06-09, already in the body's numbers).** The V-JEPA2 `pca1024` tier was
  regenerated clean and `s07e` ×3 rebuilt every cross-method consensus over the full 15-labeling
  set (restoring the silently-dropped `vjepa2:pca1024` tier), with `s20` ×2 refreshed. Recorded
  here only so the consensus/STL numbers in §3 have an explicit provenance.
- **Bidirectional model: the phase-2 numbers were a split leak; the field is now trained through
  phase-6 (2026-07-09).** The first WS4 training run (phase-2, `checkpoints/phase2_postF8/`)
  reported a §6.3 raw-space gain of 1.741 nats (85.1% of queries positive) and held-out
  cluster-from-coords accuracy 0.815 / image→coord retrieval@1 0.339. The **2026-07-06 audit**
  (`bidirectional_model/AUDIT_2026-07-06.md`; test suite 91→118 green) found those were
  **place-recognition leakage** from a spatially non-independent split: bursts (co-located
  Google+Apple frames sharing a pano or 50 m cell) fell on both sides, and **61% of rows share their
  50 m cell with another burst: roughly 6 in 10 val images had a train image ≤ 50 m**. Retrieval was
  memorising co-located twins, not generalising. The fix, now default, is a buffered
  `spatial_block_split` (2000 m blocks, 1000 m buffer ring dropped), together with a metre-based
  isotropic geo kernel and genuine-fp32 density heads.
- **The honest field.** Re-run leak-free, the §6.3 landscape-vs-coverage probe first read **NO-GO**
  (an unbounded kNN-KDE log-loss dominated by wrong-region look-alikes that the burst split had
  masked with co-located twins); an ε-mixture prior floor (`--prior-floor-eps 0.05`, registered
  thresholds unchanged) recovered it to a genuine **GO: raw +1.14 nats** (floored, spatial split;
  the corrected headline, superseding 1.741/1.68) and **+2.08 nats in the trained joint space**
  (phase-3; the phase-4 joint probe reads +2.00, saturated. Contrastive training roughly doubles
  the raw location information; median top-1 look-alike distance 54 → ~21–26 km). Training then
  continued past phase-4 (field recipe, 2026-07-06) through phase-5 (`phase5_arch`, architecture
  aux, 2026-07-08) to **phase-6 (`phase6_structured`, 2026-07-09), the current served and evaluated
  model of record** `bidirectional_model/checkpoints/phase6_structured/best_val_nll.pt` (MDN density
  head; the co-association term trained; the joint sphere carved into deliberate vegetation and
  architecture subspaces, §7). The field metrics are essentially unchanged across all three
  generations, which is the point: on held-out spatial blocks the phase-6 model gives an MDN gain
  over the image-free prior of **+1.66 nats** (phase-4/5 gave +1.73 / +1.78), **mode-localization
  median 20.3 km** (P<25 km 56.0%), val **cluster-acc 0.83**, and a chance-normalized image→coord
  i2c@1 of **~70×** (honest absolute i2c@1 ≈ 0.03, vs the leaked 0.339). **Density calibration is the
  one open item**: the HPD region is overconfident (cov@90 0.687 vs 0.90 nominal, near-constant
  ~0.69–0.70 across phases 4–6). The §6.3 gate passing on a leak-free split is the headline: a
  *learned* model confirms what the model-free localizability
  field showed (§2-Layer-4). The field is landscape-driven, not coverage-driven. **No clustering
  verdict depends on the model**; phase-1/2 are retained only as forensic history.

### A.4 The image-path resolver — why the grounding is trustworthy

A patch-grounding result is only as good as the guarantee that each region maps to the *right*
source image. That guarantee was not free: the first archetype extractor (2026-06-08) produced
**100% wrong images** by indexing tar members with the manifest `image_id` row number. The corrected
resolver (which is what the cached Stage B images and §5's captions are built on) keys
strictly on authoritative manifest columns:

- `embedding_file` → its `.tar` of the **same full basename** (the `.pt` and `.tar` correspond 1:1
  by basename, never by trailing number: number-only keying collides `dataset-unified-*` with
  `dataset-apple-recovery-*`);
- **`sample_key`** = the WebDataset `__key__` = the tar member stem: the **corruption-robust
  identity** (embedding rows are corruption-shifted, so positional `row` and `sorted(members)[row]`
  are both wrong);
- `image_type` (img1/img2) selects the view; `lat`/`lon` from the member's `meta.json`
  coordinate-verify the hit (`coord_mismatch = 0` after the fix).

The small tail of F8-unrecoverable rows has a NULL `sample_key` and is reported as `nokey`, never
guessed. So Stage B's 136,215 region captions are grounded on key-resolved, coordinate-verified
pixels, and the cross-backbone agreement numbers in A.1 compare like with like.

------------------------------------------------------------------------------

## Appendix B — Drowning-hypothesis closure and archetype granularity (2026-07-09)

Prompted by the sharpest remaining objection to §1's continuum verdict (*is the finding at least
partly an artifact of the embedding space itself, i.e. are meaningful discrete types simply drowned
by dimensions that carry no strong signal?*) two complementary tests were built and run, plus one
open methodological question (why 48 archetypes?) was closed the same way: with a pre-stated
decision rule, checked before results were seen. **None of §1–§6 changes; this is additional
certification, run because the question deserved a direct answer rather than an inference from
existing evidence.**

**B.1: Could the verdict instruments have missed a drowned archipelago?** A new synthetic family
(`gen_drowned`, on-demand in the certified battery) plants a true 8-blob archipelago in a
16-dimensional signal subspace under a nuisance tail whose eigen-spectrum is **matched to the real
7B embeddings** (sample spectrum, tail decay λᵢ ∝ i⁻¹·⁰²), at a tail/signal variance ratio τ swept
from 0.25 to 8× the **real operating point (τ ≈ 2.1)**. Run through the real verdict steps at full
battery scale with a certification row stated before the sweep: **PASS**. H0, Leiden, and the
`s07g` verdict all still detect the planted archipelago at the real data's own tail mass (Leiden
remains sensitive out to 4× that; only HDBSCAN-EOM alone is marginal exactly at the real point,
consistent with its already-established continuum-specific-collapse behavior). The instruments
demonstrably keep working through as much nuisance variance as the real embeddings actually carry.

**B.2: Does discrete structure appear if the low-signal dimensions are removed?** The complementary
direction: the entire clusterability chain (kNN → SNN-Jaccard → Leiden → HDBSCAN → H0 → the `s07g`
verdict) was re-run **inside the registered 32-axis signal subspace itself**, not a re-derived
subspace, but the shipped `axis_atlas` scores verbatim, identity-gated (max |Δ| < 1e-5) against the
published axis-score parquet. **Result: 0 of 3 discreteness instruments fire.** H0 finds *one*
connected component holding 100% of the mass: the cloud is *more* connected with the tail removed,
the opposite of what drowning predicts. The density-mode gap stays at 0 modes. HDBSCAN reproduces
the same continuum noise/collapse signature. The control that makes this a meaningful negative
result rather than a vacuous one: real structure survives the move. Signal-space Leiden (K = 65)
still agrees with the native full-embedding partition (K = 116) at **AMI 0.59**. The ridges the
graph finds are in the signal subspace; the gaps a drowning hypothesis would predict there simply
are not.

**Together, B.1 and B.2 close the question from both sides**: the instruments can see discrete
structure through exactly as much nuisance variance as the real data carries, and there is no
discrete structure hiding behind that variance to find. "The clusters are there but drowned" is no
longer an available explanation for why every instrument in §1–§2 reads continuum.

**B.3: Why 48 archetypes?** A secondary interpretive artifact, the 48-archetype convex-hull
decomposition (archetypal analysis; distinct from the Leiden partition), had shipped with an
undocumented default K = 48, never swept. A K-sweep (K = 8…128 on the exact registered fit sample,
identity-verified; held-out variance explained on a disjoint sample; a kneedle rule on that curve
pre-stated against a 0.15 threshold) found **no natural K**: the curve rises smoothly with no
elbow (0.149 at K=8 → 0.246 at K=48 → 0.310 at K=128). Two further diagnostics, run at every K,
independently corroborate the continuum finding: randomly-chosen anchor points converge on the
fitted archetypes' performance as K grows (within ~1% by K = 128: on a true continuum, "extreme
types" stop being special once there are enough of them), and the archetype vocabulary is **nested**
across K (adjacent-K best-match cosine ≈ 0.99), so the shipped 48 are a stable naming convention,
not one arbitrary draw among many. K = 48 remains the default, now documented as a granularity
choice rather than a discovery.

**Provenance.** `graph_pipeline/synthetic_validation.py` (`gen_drowned`), `_run_axes32_battery.sh` +
`_build_axes32.py` + `_axes32_report.py`, `s_archetypes_ksweep.py`. Full numbers: `methods_summary.md`
§6b.1/§6b.8/§6b.9; `LANDSCAPE_SIGNATURES_RESULTS.md` §3.1/§3.3/§7. Artifacts:
`outputs_synthetic/synthetic_validation_report_drowned.{json,md}`,
`outputs/axes32_battery_report.{json,md}`, `outputs/archetypes/k_sweep/report.json`.

------------------------------------------------------------------------------

*Brought current to 2026-07-09. The live open items are in §7; forward-looking detail (the
image-level known-answer control, the flora/architecture deliberate-signature track, bidirectional
density recalibration and DINOv3+V-JEPA2 fusion, the Rodewald term list for WS3c) lives in
`future_work.md`. The continuum verdict in §1–§4 is unchanged by any of it.*
