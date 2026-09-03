# v2 embedding-interrogation methods — design + build plan

From `RESEARCH_BRIEF.md`. These are the new ways to interrogate/derive-meaning-from the embedding
structure, to fold into v2's interpretation layer (WS-F). All are **standalone** (not in
`run_pipeline.STEPS`), condition on the raw native tag, honor `active_reduction_tag()` + per-variant
dirs, translate cross-variant through `cross_variant_alignment.parquet` (confident rows), and **never
touch the canonical clustering**. Code lives in `graph_pipeline/interrogation/`.

## The one hard rule: what may train on v1 vs must wait for v2

| runs on… | methods | why |
|---|---|---|
| **v1 now (diagnostic — informs the oversights)** | LEACE erasure · edge-curvature (ORC) · CAV probing · hubness audit | Read-only measurements on existing embeddings/graphs; they *test* the crop-artifact premise (does erasing "provider" collapse the artifact axis? do Leiden cuts sit on real necks?). Building the vocabulary is not the point. |
| **v2 only (must be corrected embeddings)** | SAE concept dictionary · identifiable ICA · image→text bridge | These **learn a vocabulary / factorization** from the embeddings. Trained on v1's distorted vectors they would bake the axis-01 vortex + source artifacts into the atoms/factors/words. Build the code now; train on v2. |

## Methods (build order = value × feasibility × v1-validity)

### Tier 1 — build now, run as v1 diagnostics (also become v2 tools)
1. **CAV probing suite** (`cav.py`) — supervised concept directions with the controls the axis-atlas
   lacks: TCAV random-CAV null, **spatial-block generalization** (reuse the bidir buffered
   `spatial_block` split), control-task/MDL selectivity, principal-angles to the ICA axes, k-sparse
   probes for superposition. Concepts: elevation, built-density, dist-to-{road,rail,water,forest}, 36
   LABES, STL, canton, provider, month, dominant-archetype. Ridge/logistic on the L2-normed mmap,
   labels positional from manifest/geodata/LABES. **Spatial (torus-shift) null, not i.i.d.** Output
   `interrogation/concept_cavs.parquet`. *Foundation for erasure/steering.* Effort: low.
2. **LEACE concept erasure** (`leace.py`) — closed-form (whiten + rank-r projection from class means on
   a 1M sample; apply to all rows). (a) *Amenability* = rank needed to erase a concept = how distributed
   it is. (b) Emit `outputs/erased/native{D}_noprovider.mmap` and **re-run `make_axis_atlas` + `s07g`
   on it** (they honor `REDUCTION_TAG`): does the provider-vortex axis collapse after linear provider
   erasure? Run **v1 (before) and v2 (after)** — a direct cross-check on the pixel re-crop, and the
   linear baseline the phase-6 GRL adversary must beat. Effort: medium. High novelty.
3. **Ollivier / Forman-Ricci edge curvature** (`curvature.py`) — on the **existing s04 kNN +
   snn_jaccard graph** (no new embedding pass). Negative-curvature edges = boundaries/necks on a
   continuum; per-image "boundary-sharpness" field to LV95 (complements the s16 variogram edge field);
   tells which Leiden cuts sit on a real geometric neck vs. an arbitrary gradient slice. Forman-Ricci is
   O(E) (all backbones); Ollivier via POT on a neighbor sample. A few Ricci-flow steps → a geometry-
   native partition whose (dis)agreement with Leiden is itself a finding. Effort: low-medium.
4. **Hubness audit** (`hubness.py`) — k-occurrence (N_k) skewness, hub/antihub counts per backbone/tag;
   re-run clusterability after mutual-proximity / local-scaling. Addresses oversight O5 (is the continuum
   a hubness artifact?). *(A first pass runs inside the O3 probe.)* Effort: low.

### Tier 2 — build now, train on v2 (the transformative layer)
5. **★ Sparse concept dictionary** (`sae.py`) — TopK/JumpReLU SAE + **Archetypal RA-SAE** (seed-stable,
   generalizes the project's own AA to thousands of atoms) + **Matryoshka** (coarse→fine) on the frozen
   mmap; dict 2k–16k, k≈16–64. Emits `[N×dict]` CSR codes + `[dict×D]` atoms as a reduction-tag artifact
   → per-image parquet + webapp per-atom layers. Name atoms via the existing `caption_archetypes.py` /
   `pole_terms.py` / `qc_archetype_images.py` (atom as the sampling unit). **Gate the SAE failure modes**
   (SAEBench 2025): dead-feature <5%, feature absorption/splitting (measure, don't assume), Hungarian
   cross-seed stability. Reframes the headline: *a continuum built from a discrete, stable concept
   vocabulary that mixes continuously.* Decoder directions = steering vectors. Effort: medium (CLS);
   PatchSAE (spatial) = high, v2-extraction-gated.
6. **★ Identifiable nonlinear ICA** (`ivica.py`) — iVAE/GCL `g:ℝ^D→ℝ^k` (k≈32–64) conditioned on
   `u=(LV95 Fourier, month[, STL])`; identifiable (permutation+elementwise) vs. FastICA's zero guarantee.
   Auto-sorts factors into geo/season-modulated vs. u-invariant vs. u-driven nuisance. New reduction tag
   `ivica32` flowing through atlas→VLM→webapp. **Score it** (DCI/MIG/InfoMEC + IMA) — the project has no
   factorization metrics. Keep supervised; never feed geo/LABES into the served image→location field
   (§6.4 leakage). Effort: medium.
7. **★ Image→text bridge** (`textbridge.py`) — Talk2DINO/dino.txt: small MLP mapping the frozen
   embedding(+patch tokens) to CLIP/SigLIP-2 text space, trained on the existing 245k Stage-A/B captions.
   Open-vocabulary "score any free-text query as a spatial field"; decompose any direction into spanning
   sentences (TextSpan); auto-name the SAE atoms. A few GPU-hours, no backbone finetune. **Train on v2**
   (v1 captions describe artifact-bearing crops). Effort: medium.

### Tier 3 — geometry deepening (build now, run on v2)
8. **Higher topology + Mapper** (`topology.py`) — H1 loops / H2 voids (persistence images) + Mapper
   graphs over the field; a loop could be a cyclic gradient (elevation bands), a void a forbidden
   landscape combination. Effort: medium. (Ripser/gudhi/kmapper, dep-guarded.)

## How each wires into v2

- **WS-B/E:** SAE PatchSAE + the text-bridge want patch tokens → decide during extraction whether to
  persist patch tokens (storage), else CLS-only versions run with no extra cost.
- **WS-F interpretation:** each method emits a **reduction-tag-style artifact** that flows through the
  *existing* `make_axis_atlas` → `caption_archetypes`/`pole_terms` → `qc_archetype_images` → webapp path,
  so naming/QC/webapp integration is reuse, not new plumbing.
- **Pre-registration (O2):** LEACE-before/after and CAV source-selectivity give quantitative gates.

## Build status

**io-scaffold only (audit V2-24).** On disk, `graph_pipeline/interrogation/` contains just the shared
I/O layer — `io.py`, hardened per V2-24: row count from the s02 shape sidecar with an exact-filesize
check (no silent floor of truncated files), manifest row-count cross-check (raise, not warn), the F8
`META_ALIGNMENT_REPAIRED.marker` gate on manifest-meta/geodata/LABES loads, and paths/dims routed
through `graph_pipeline/config.py` when importable. **None of the method modules is coded:** `cav.py`
(planned) · `leace.py` (planned) · `curvature.py` (planned) · `hubness.py` (planned) · `sae.py`
(planned) · `ivica.py` (planned) · `textbridge.py` (planned) · `topology.py` (planned). Build order
stands — Tier-1 first (v1-valid diagnostics that inform the oversights), and **Tier-1 must be built
and run before any gate decision cites interrogation outputs**; Tier-2/3 get coded next but remain
**gated to train/run on v2 corrected embeddings**. Nothing here runs heavy until compute is
coordinated with the v2 build; none touches the canonical clustering.
