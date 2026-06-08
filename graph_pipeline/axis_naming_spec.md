# Spec: Naming the axes of the shared low-D landscape space

**Status: registered 2026-06-07 (user go). Implementation:
`make_axis_atlas.py` → `outputs/axis_atlas/`.** Amendments after the first
run must be dated + justified here.

## Object of study — why "the axes" only became well-posed on 2026-06-07
A single backbone's coordinates are arbitrary up to rotation: "axis 7 of
DINOv3" is not a scientific object. What IS one: the **cross-family SHARED
subspace** — s07l measured the leading directions as family-general (SVCCA
top-32 ≈ 0.90 even JEPA↔DINO) while fine structure is model-specific, and
s07j measured the intrinsic dimension at ≈11–13 on all three backbones.
The axes worth naming are the directions all three models agree on,
dimension-matched to the measured ID.

## Pre-registered design
1. **Basis derivation is unsupervised and cross-model (no covariate enters —
   no naming circularity).** On the 7.1M confident aligned rows:
   - per backbone: streamed mean + covariance → top **D′=128** eigenbasis,
     whitened (the SVCCA convention; covers the shared top-32 with slack);
   - **MAXVAR multi-set CCA** over the three whitened 128-D representations:
     eigenvectors of the 384×384 cross-correlation block matrix; top
     **A=16** axes retained (ID≈13 + slack);
   - per axis: per-backbone canonical scores, z-scored; the **consensus
     score** = mean of the three (the reported per-image axis value);
     per-axis cross-model correlation = its eigenvalue-derived agreement
     (reported; axes are ORDERED by it — "axis 1 = the direction the
     families agree on most").
   - Sign convention: each axis oriented so its strongest |ρ| covariate
     correlation is positive (deterministic).
2. **Interpretation pass (covariates enter only AFTER the basis is fixed):**
   per axis — Spearman vs the 34 LABES numeric indicators + geodata numeric
   distances + LV95 E/N + `embedding_norm` (1M-row sample); per-STL-type mean
   score (top/bottom types); nuisance check: correlation ratio vs
   `config.NUISANCE_FIELDS` + capture month (axes that are season/camera get
   exposed, not named); mean score per reference-Leiden community (links
   axes ↔ the persistence atlas); extreme-tail example images (p0.5/p99.5,
   24 each, global_index + LV95) — the visual definition; CH map PNG of the
   sampled score field.
3. **Deliverable:** `axis_scores.parquet` (7.1M × 16 consensus scores),
   `axes.json` (the full numeric record), `axes.md` (per-axis dossier:
   agreement, correlate table, STL/cluster profile, extremes, map,
   `name:` slot — names are interpretive LABELS; the correlate tables are
   the citable result).

## Registered caveats
- **Rotation freedom**: within near-degenerate agreement eigenvalues the
  individual axes are defined only up to rotation — report the eigenvalue
  spectrum; treat clusters of close eigenvalues as axis GROUPS when naming.
- A linear chart of a measured nonlinear manifold: the axes are a global
  first-order description, complementary to (not a replacement for) the
  mode/cluster view.
- Correlation ≠ causation: "correlates with LABES sprawl" is the claim;
  the name is shorthand.
- Aligned confident rows only (7.1M of 7.2M); per-variant scores for
  non-aligned rows are computable but unverified across models.

## What this spec does NOT do
No supervised axis fitting (no PLS/probe-derived basis — that finds what it
looks for); no re-clustering; no promotion of the linear chart over the raw
geometry; no claim the 16 axes exhaust the manifold (they chart the shared,
linearly-visible part).
