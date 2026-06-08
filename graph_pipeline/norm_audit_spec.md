# Spec: Raw-Norm Audit (one-off) + `s11b` Norm-Decile Extension

**Status: IMPLEMENTED + first run 2026-06-07**
(`scripts/one_off/audit_embedding_norms.py` per variant → `raw_norm_audit.json`;
s11b `norm_decile` extension live). **ALL THREE backbones vetted (2026-06-07): D1 negligible (CV<0.05) and D3
ΔID_LB within [−0.07, 0.57] (≪1.5) everywhere; AMI(cluster,norm_decile) =
0.0013 (7b) / 0.0005 (vith) / 0.0009 (vjepa2), 4 decile-enriched clusters each
— L2 normalization is empirically harmless for clustering/ID on every
backbone. The discarded radial dof is negligible; the directional results
stand.**
**Post-run rule observation (dated 2026-06-07, result unchanged):** D4 compares
AMI(cluster, norm_decile) against the max nuisance AMI with no absolute floor —
on vjepa2 it "fired" at 0.0009 vs 0.0006, a comparison of two noise-level
values (real confounds read ≥0.1). Reported to s07f as written, with magnitude
context; any future D4 revision should add an absolute floor (e.g. ≥0.01).
Decision rules below remain the pre-registered record.

## Context — what L2 normalization could and could not have skewed
s02 projects every embedding to the unit sphere. Directions are preserved exactly
(normalization moves no point angularly), so the clustering / continuum / geometry
results are claims about **directional structure** and cannot have been *fabricated*
by the projection. Two bounded risks remain untested:

1. **Omitted radial signal.** The discarded norm `‖x‖` is not noise: for mean-pooled
   token embeddings (vjepa2 explicitly; check pooling for the DINOv3 extractors) the
   norm ≈ **token agreement** = within-scene visual homogeneity — landscape-relevant —
   while it also correlates with capture nuisance (blur, fog, night, OOD-ness).
2. **Angular amplification of low-norm rows.** Rescaling small-norm vectors to radius 1
   magnifies their directional instability; degenerate captures could form spurious
   density modes ("junk-corner clusters") that the current nuisance fields
   (`source/source_dataset/image_type/is_ugc/suffix`) only catch indirectly.

This audit converts "defensible standard convention" into "empirically vetted choice".
**Nothing here re-normalizes anything or touches the canonical path** — it is read-only
diagnostics plus one new nuisance column.

## Data sources (no 56 GB re-stream needed)
- `manifest.parquet` already carries per-row **`embedding_norm`**, `is_zero_vector`,
  `is_low_norm` (computed by s01 from the raw rows, positionally aligned by
  `global_index`) — for **all variants** (vjepa2's manifest was built 2026-06-07).
- Raw `.pt` shards (`training_data_{7b,vith16plus,vjepa2}`, all on disk) are touched
  **only** for (a) the provenance validation sample and (b) the radial-ID subsample.
- Post-F8 rule applies: manifests valid only with `META_ALIGNMENT_REPAIRED.marker`.

---

## Component A — one-off audit: `scripts/one_off/audit_embedding_norms.py`
Per variant (`LANDSCAPE_VARIANT`), CPU-only, checkpointed
(`outputs*/raw_norm_audit.json` exists ⇒ skip; `--force` recomputes). Steps:

**A0. Provenance validation (gate for everything below).** Sample 50 random shards;
recompute fp32 norms from the `.pt` rows; match against manifest `embedding_norm` via
`(embedding_file, row_index_in_file)`. Require ≥ 99.9% agreement within `atol 1e-2`
(fp16 storage). Failure ⇒ the column is untrusted: HALT and fall back to a full
sequential `.pt` re-stream in s02's `sorted(glob)` order (spec'd fallback, ~10 min/variant).
This doubles as an F8-style retro-check that `embedding_norm` describes its own rows.

**A1. Distribution.** Over non-zero rows: mean, sd, **CV = sd/mean**, quantiles
(p0.1–p99.9), log-norm histogram (64 bins, stored in the JSON); fractions
`is_zero_vector` / `is_low_norm` and their overlap. Per-variant comparison table
(pooling differs across backbones — interpret vjepa2's norm as token agreement).

**A2. Norm vs nuisance.** `norm_decile` (within-variant deciles over non-zero rows) vs
each `config.NUISANCE_FIELDS`: per-value median norm + AMI(norm_decile, field)
(1M-row sample, s11b convention).

**A3. Norm vs clustering.** Reference Leiden labels (active native tag): per-cluster
median/IQR norm; `rigor.categorical_enrichment` of norm_decile vs the coverage
marginal + BH-FDR; **AMI(cluster, norm_decile)** reported next to the existing
per-field nuisance AMIs; top/bottom-10 cluster table by median norm.

**A4. Norm vs landscape signal (signal-vs-junk discrimination).** Spearman of norm vs
`localizability_corrected_k*` (s15, if present), `gradient_corrected` (s16, if
present); per-STL-type norm medians (`stl_point_validation.parquet`); optional LABES
naturalness/sprawl correlations. All descriptive.

**A5. Radial-ID check.** Sample whole shards (sequential IO) until ≥ 100k rows; on the
SAME row set compute Levina–Bickel (gated estimator, s07j convention) and TwoNN
(upper indication only) twice: raw fp32 vs row-normalized. Report
`ΔID = ID_raw − ID_norm` per estimator — the estimator's known hot-bias cancels in
the Δ. Drop exact-coordinate duplicates first (s07j dedup convention, cheap variant).

**Outputs.** `outputs*/raw_norm_audit.json` + a printed summary table. No new sidecar
(the manifest column IS the sidecar). Runtime ≈ minutes/variant.

### Pre-registered decision rules (Component A)
- **D1 (radial spread).** CV < 0.05 ⇒ radial dof negligible — record as a methods
  footnote and stop escalation. 0.05 ≤ CV ≤ 0.15 ⇒ moderate — A2–A4 readings decide.
  CV > 0.15 ⇒ substantive radial structure — escalate to a norm-stratified geometry
  check (s07l-style CKA between low/high-norm halves; separate mini-spec).
- **D2 (signal vs junk reading, fixed in advance).** If norm correlates mainly with
  landscape covariates (|ρ| vs STL/LABES/localizability ≥ 2× its strongest nuisance
  association) ⇒ classify the discarded norm as **omitted signal**: recommend exposing
  `embedding_norm` as an auxiliary covariate to WS3 probing / WS4 aux targets (never
  as input to image→location). If it correlates mainly with nuisance fields ⇒
  normalization is **protective**; record and close.
- **D3 (radial ID).** Expected 0 ≤ ΔID ≤ 1. ΔID > 1.5 (LB) ⇒ radial dimension
  interacts with directional structure — escalate as in D1.
- **D4 (clustering red flag).** If AMI(cluster, norm_decile) exceeds every existing
  nuisance-field AMI for that variant, flag in the report for s07f's config-quality
  view (reported-not-gating, same as the other AMIs).

---

## Component B — `s11b` extension: `norm_decile` as a derived nuisance field
- Derive at runtime from manifest `embedding_norm` (within-variant deciles over
  non-zero rows; zero-vectors excluded — already flagged upstream). Append to the
  existing per-field loop: per-cluster dominant value, purity, enrichment vs coverage
  marginal, `binom_q`, AMI — **reusing the existing rule constants verbatim**
  (`CONFOUND_LOG2_ENRICH_MIN` + the absolute purity floor).
- **Confound semantics (pre-registered):** `norm_decile` contributes to
  `nuisance_confounded` **only when the dominant decile ∈ {1, 10}** (the junk-corner /
  saturated-corner detector) AND the standard rule fires. Deciles 2–9 never flag —
  mid-range norm concentration is plausibly content (homogeneity), not capture junk.
  Non-extreme enrichments still land in the parquet columns for inspection.
- New columns: `norm_decile_dominant`, `norm_decile_purity`,
  `norm_decile_log2_enrichment`, `norm_decile_binom_q` + the field's AMI; schema is
  additive — behavior is **byte-identical when the manifest lacks `embedding_norm`**.
- Downstream: `s14` consumes `nuisance_confounded` unchanged. After implementing,
  re-run `s11b → s14` per variant (cheap) so the gate reflects the new field; note the
  vjepa2 chain currently runs the UNEXTENDED s11b tonight — its re-run follows later
  with the others.

## Engineering contract
CPU-only; checkpointed + `--force`; variant-aware via `config`; NOT in
`run_pipeline.STEPS`; no N×N anywhere; A5 is the only `.pt` reader (sequential,
~30 shards). Optional smoke: planted low-norm blob through A3/B must flag decile-1
confound; planted norm-independent clusters must not (assert-style, minutes).

## What this spec does NOT do
No re-normalization, no alternative-metric re-clustering, no change to the canonical
directional pipeline, no claim that norm findings invalidate directional results —
the audit only measures what the projection discarded and whether any cluster is
secretly a norm artifact.
