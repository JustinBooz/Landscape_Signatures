# graph_pipeline/interrogation/

New ways to interrogate the embedding-space structure (SOTA methods from `v2/RESEARCH_BRIEF.md`).
Design + build plan + the v1-diagnostic-vs-v2-only rule: **`v2/INTERROGATION_METHODS.md`**.

**Status (audit V2-24): only the shared I/O layer exists on disk. Every method module below is
PLANNED — designed in `v2/INTERROGATION_METHODS.md`, not yet coded. Tier-1 must be built before
any gate decision cites interrogation outputs.**

- `io.py` — IMPLEMENTED. Shared loaders (embeddings mmap, manifest/source/geo/LABES,
  spatial-block folds, matched per-source sampling, reduction-tag artifact I/O). Every method
  builds on this. Hardened per V2-24: row count n is taken from the s02 shape sidecar
  (`embeddings_normed_shape.json`), never derived from filesize (which silently floors
  truncated files); the mmap filesize must equal n·d·2 exactly; n is cross-checked against the
  manifest row count (raise, not warn); manifest meta + geodata/LABES loads are gated on
  `META_ALIGNMENT_REPAIRED.marker` (the F8 contract in CLAUDE.md); paths/dims route through
  `graph_pipeline/config.py` when importable, with the documented layout as fallback.
- Tier-1 (v1-valid diagnostics): `cav.py` (planned) · `leace.py` (planned) ·
  `curvature.py` (planned) · `hubness.py` (planned)
- Tier-2 (train on v2 corrected embeddings): `sae.py` (planned) · `ivica.py` (planned) ·
  `textbridge.py` (planned)
- Tier-3: `topology.py` (planned)

Nothing here is in `run_pipeline.STEPS`; each method, once built, emits a reduction-tag-style
artifact that flows through `make_axis_atlas` → captioning/QC → webapp. No heavy runs until
compute is coordinated with the v2 build.
