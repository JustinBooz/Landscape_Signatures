# Representation-fusion spec — merging DINOv3-7B and V-JEPA 2.1 spaces

**Status: SPEC ONLY (2026-06-10, user-requested). Nothing here is scheduled.** Execution is gated
into WS4 (`future_work.md`) — fusion work starts only when the bidirectional-model rework starts,
except phase F0, which is a cheap standalone diagnostic that may run earlier with explicit OK.

## Question

Can the two headline representation families be merged to leverage their *measured* complementary
strengths, and is a merge worth anything beyond either parent? "Worth anything" is defined by the
non-circular criterion matrix (below), never by internal coherence of the fused space.

**Measured strengths to leverage (sources):**
- **DINOv3-7B:** strongest external decodability (STL/LABES alignment, s20/axis atlas); richest
  geometry (defensible ID ≈ 25, s07m battery-certified).
- **V-JEPA 2.1:** smoothest field (lowest variogram nugget ≈ 0.57, s16); strongest perceptual-edge
  vs STL-boundary lift (≈ 2.7×, s16×s20); most compact (8-component common mode ≈ 53% var, s18;
  genuinely lower ID ≈ 13 — its neighbour-MLE was *not* saturated, s07m).
- ViT-H/16+ is optional third input; same contracts apply.

## Hard contracts (apply to every phase)

1. **Rows:** all row-level fusion lives on `outputs/cross_variant_alignment.parquet` `confident`
   rows ONLY (~7.12M of 7.215M; hub = vith16plus). Never positional `image_id`. Both variants'
   `META_ALIGNMENT_REPAIRED.marker` must be present (F8 rules).
2. **Isolation:** fusion is a new variant (`LANDSCAPE_VARIANT=fusion`, `outputs_fusion/`), never a
   mutation of an existing variant's artifacts.
3. **No crowning:** a fused representation is a *fourth comparison-axis entry*. It is never promoted
   to "the" representation, exactly as no backbone or DR ever is.
4. **Leakage (§6.4 overview.md):** both inputs are image-derived → both may condition
   image→location. Geodata/LABES/STL stay location-side. Unchanged by fusion.
5. **Selection control:** the confident subset (98.7%) differs from single-model row sets. Any
   fused-vs-parent comparison re-runs the parent restricted to the SAME confident rows.
6. **Twin masking:** any kNN-based evaluation masks duplicate/twin images per the s07j convention.

## Phases (decision-driven order)

### F0 — Shared + private decomposition (the diagnostic gate; run FIRST)
AJIVE-style: estimate the shared subspace between whitened 7B and V-JEPA blocks, then each model's
private residual subspace. Fit on a registered subsample (diagnostic, not canonical — subset-fit is
acceptable here by the established convention), project full-data.
- **Deliverables:** shared rank; private ranks; and the **criterion-localization test** — project
  each measured strength onto shared vs private subspaces: does V-JEPA's edge-lift survive in its
  private subspace? Does 7B's STL decodability live in shared or private directions?
- **Decision rule:** strengths in PRIVATE subspaces ⇒ complementary signal exists, proceed to
  F1/F2. Everything criterion-relevant SHARED ⇒ record the negative result (publishable:
  "the models' strengths are different *views of the same structure*, fusion adds nothing"),
  skip F1/F2, deprioritize F3 gating to taste.
- **Cost:** CPU days-cheap + one pass of projections. The private axes are a publishable artifact
  regardless of the verdict ("what V-JEPA sees that DINO doesn't").

### F1 — Concatenation baseline (mandatory baseline if F0 passes)
Per-block whitening in each model's top-r PCA basis (shrinkage-regularized; r chosen at ≥99% var,
~384 for V-JEPA per s18, larger for 7B), equalize per-block total variance so 4096-D cannot drown
1664-D, concatenate → float16 memmap on confident rows (~5760-D raw-basis or ~2×r whitened-basis —
prefer the whitened-basis concat: smaller, conditioning already handled). Run the standard
kNN→SNN→Leiden + validation battery as variant `fusion`, tag e.g. `fusedcat{dim}`.
- **Cost:** ~80 GB disk (raw-basis) or ~tens of GB (whitened-basis); one full pipeline pass
  (the heavy item — FAISS GPU kNN dominates).
- Dumb, strong; any fancier merge must beat it.

### F2 — Graph-level fusion (pipeline-native merge)
Merge geometries, not vectors: weighted edge average of the per-backbone SNN graphs restricted to
the shared row space (simple union/average first; SNF diffusion only if the simple version shows
promise and is tractable at 7.2M×k). Leiden on the fused graph; co-equal paradigm battery on the
fused partition. `ensemble.py`'s robustness-weighted co-association extends naturally across
backbones (s07e already builds cross-backbone co-association).
- **Cost:** cheap — the per-backbone graphs already exist; edge algebra + one Leiden grid.

### F3 — Learned fusion (the bidirectional-model integration)
The dual-encoder image tower takes `concat(z_7b, z_vjepa2)` (frozen inputs) on confident rows; the
contrastive objective learns *where* to trust which model. Architecture follows WS4's corrections
(adaptive-rank latent parameterized by WS1; MDN density head; co-association soft targets rebuilt
on native tags). Optional interpretability read-out: a small gating head exposing per-image trust
weights — the trust-weight *map of Switzerland* is itself a deliverable (where does the JEPA view
dominate the DINO view?).
- **Gates inherited from WS4:** canonical-native co-association first; §6.3 landscape-vs-coverage
  probe must pass before any training; splits/caches rebuilt from post-F8-repair manifests.

## Evaluation — the pre-registered criterion matrix (non-circular)

Pre-register anchors/metrics/CV BEFORE scoring (precedent: `config/ws1_preregistration.yaml`).
A fusion is justified iff it beats **both** parents (same confident rows) with spatial-block CV and
paired block-bootstrap CIs (s22 machinery), with equivalence tests (s21) so "no difference" is a
reportable verdict:
- held-out STL class + LABES indicator decoding (identical-capacity frozen probes, ~10 km blocks);
- localizability vs coverage-matched null (s15 logic);
- nuisance resistance (s11b η², s24 PERMANOVA landscape-vs-nuisance R²) — decodability must rise
  WITHOUT nuisance loading rising;
- perceptual-edge vs independent-boundary lift (s16 logic);
- capture-invariance (same-location/different-condition pairs mapped closer; label-free);
- (when WS4 trains) §6.3 functional transfer: conditional−prior likelihood gain per representation.

## Risks

- **Dilution:** V-JEPA's smoothness may be entangled with its global compactness/low ID — fusing
  could average away both parents' strengths. F0 exists precisely to catch this before paying F1.
- **Whitening fragility at 4096-D:** raw-basis whitening is ill-conditioned; use top-r PCA-basis
  whitening with shrinkage (spec'd in F1).
- **Confident-subset selection effects:** controlled by contract #5.
- **Criterion overfitting:** controlled by pre-registration; the matrix is fixed before any fused
  number is looked at.
