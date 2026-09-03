# SLFM — Swiss Landscape Foundation Model (seed spec v0.1-DRAFT, 2026-08-14)

**Status: TERMINAL GOAL registration (user, 2026-08-14: "a Swiss landscape foundation
model is where I want to land at the end of all of this and within the next few weeks").
Seed spec — scopes the object, the training design space, the timeline, and the epistemic
contract. Receives the rigorous design pass (adversarial review + pre-registration of its
evaluation protocol) BEFORE training launches. Sibling registration to
`v2/ELEMENT_ATLAS_SPEC.md`; the atlas's eventual host space is an open question shared by
both docs.**

## 1. The object

One trained encoder + joint field that IS the project's representation of the Swiss
landscape: own image encoder (own CLS + own patch tokens), own 256-D-class joint sphere
binding image ↔ location ↔ language, structured semantic subspaces, source-invariant.
"Foundation" is earned by scope, not size: trained on the frozen 16,576,564-frame
corrected corpus, distilled from three current-generation teachers, supervised by signals
nobody else has (Ø caption corpus across 4 VLM families, LABES/geodata/survey targets,
the zone/geometry structure), and evaluated by the project's own certified instruments.

## 2. Epistemic contract (non-negotiable, inherited)

- **Instrument, never evidence.** No v2 finding is ever re-derived from SLFM. The
  continuum verdict, zones, axes, elements stand on the multi-model triangulation of
  models we did not train. SLFM is the deliverable representation; its VALIDITY is
  measured against the certified apparatus, its outputs are products.
- **Teachers' provenance carried.** SLFM inherits DINOv3/AIM/V-JEPA2 priors plus our
  choices; every released artifact says so.
- **Leakage contract carried** (§6.4 discipline): location-derived sidecars never
  condition the image→location direction; captions are image-derived and admissible.

## 3. Training design (distillation-first; the decisive cost fact)

**The teachers' forwards are already paid:** frozen per-frame embeddings for all three
backbones exist on disk for the full corpus (+ 7B patch tokens). Multi-teacher
distillation therefore needs only STUDENT forwards — the difference between a
foundation-scale budget and a 2-GPU budget.

- **Student:** ViT-B/16 first (ViT-L/16 escalation if wall-clock allows), bf16, trained
  from scratch or DINOv3-B init (open question Q1 — scratch is cleaner provenance,
  init is faster convergence).
- **Input res:** 256px student vs 518 teachers; CLS distilled via projection heads,
  patch tokens via interpolated correspondence (Q2: patch-level distillation of 7B
  tokens vs CLS-only + own SSL patch objective).
- **Loss stack (staged, each gated):**
  L1 multi-teacher embedding distillation (CLS→3 teacher targets, per-teacher heads,
  cosine); L2 sigmoid contrastive image↔location (SigLIP-style, per-request-seed rigor
  not needed here) + image↔caption-text (the campaign corpus; text side = the A2-selected
  embedder, frozen); L3 structured-subspace + gradient-reversal source adversary
  (phase-6 recipe carried); L4 (optional) MDN location head for the queryable field.
- **Data path:** corrected tars (Data_1) → decode workers (24-core budget; the standing
  BLAS/lane-oversubscription cap applies) → both GPUs via DDP. JPEG decode is the
  expected bottleneck; a one-pass 256px re-encoded shard cache (~1.5–2 TB, EXTERNAL_3/4)
  is the registered mitigation if measured throughput <600 img/s.

## 4. Evaluation = the certified apparatus (this is the unusual strength)

Pre-registered before training (the design pass fixes thresholds):
1. **Geometry preservation:** the battery-certified instruments (H0/TwoNN-LB/gap-V2,
   drowned-archipelago arms) read SLFM's space — the continuum verdict must reproduce;
   an archipelago reading in SLFM = training artifact alarm, not a finding.
2. **Cross-model concordance:** s07l vs each teacher (CKA/Procrustes/kNN-overlap) — SLFM
   should sit NEAR the teachers' shared structure (k≈24 core), not collapse to one
   teacher (per-teacher affinity spread reported).
3. **Structure recovery:** zone-tree AMI vs the registered 7B zones across K rungs;
   axis-space correlation; localizability/gradient field concordance.
4. **Field quality:** the bidirectional model's metric suite (MDN gain vs coverage prior,
   modal error, calibration) — must meet or beat phase-6 numbers.
5. **Nuisance:** source-probe AUC on the sphere (adversary target), capture-metadata
   leakage panel (s11b pattern).
6. **Patch usefulness:** SAE-fit sanity on SLFM patch tokens (atom stability vs the 7B
   dictionary; feeds the atlas host-space decision).

## 5. Timeline (honest, against the live queue)

Hardware: 5090+4090; GPU queue currently: caption lanes (drain ~1 day) → 26B headline
lane (~2–3 days) → clustering GPU steps → SAE fits (2–4 GPU-days). SLFM competes for the
same GPUs — the serial-queue rule applies; interleaving plan is part of the design pass.
- **Week 1:** design pass + pre-registration; dataloader + shard cache build (CPU/disk,
  runs DURING the caption/26B occupancy); throughput measurement; L1 smoke fits.
- **Weeks 2–3:** L1+L2 main run (ViT-B: ~6 h/epoch at 800 img/s; 15–20 epochs ≈ 4–6
  days/stage on both GPUs when free); L3 fine-stage; evaluation suite.
- **Week 4:** buffer — either ViT-L escalation, the L4 field head, or repairs. A v1
  checkpoint with the full evaluation report inside ~4 weeks is realistic IF the GPU
  queue holds; "few weeks" fails only if clustering/SAE phases overrun their windows.

## 6. Open questions for the design pass (Q1–Q6)

Q1 scratch vs teacher-init (provenance vs speed). Q2 patch distillation source (7B
tokens vs own SSL objective). Q3 student scale gate (B→L criteria). Q4 caption tower:
frozen A2 embedder vs trained text head. Q5 corpus weighting (scene-dedup? lane
balance? — interacts with the registered estimand). Q6 the atlas host-space decision
(shared with ELEMENT_ATLAS_SPEC §7; resolve AFTER eval §4.6).

## 7. Risks named early

- **GPU contention** with clustering/SAE — mitigated by the shard-cache prebuild and
  strict serial queue; the design pass publishes the interleave schedule.
- **Teacher-collapse** (student = cheap DINOv3 copy) — the per-teacher affinity spread
  metric (§4.2) is the alarm; loss weights tuned on it.
- **Res-mismatch distillation artifacts** (256 vs 518) — smoke-fit check before main run.
- **Timeline pressure vs certification culture** — the eval suite is pre-registered and
  cheap to run; the design pass is 2–3 days, not weeks; no training before it. If the
  few-weeks window and rigor conflict, rigor wins and the schedule slips — stated now.
