# The Element Atlas — seed spec (v0.1-DRAFT, 2026-08-14)

**Status: SEED SPEC — registered as priority future work. This document scopes the
capstone; it is NOT build-ready. Before any implementation it receives the full house
treatment: adversarial multi-lens review (LEGC precedent), pre-registration of every
verdict-bearing statistic, and a certification battery. Nothing here is a registered
threshold yet.**

## 1. Goal (user, 2026-08-14, verbatim intent)

Associate specific image patch embeddings / image elements with both geography and
linguistic concepts, to synthesize an **interpretable map of environmental elements that
support landscape signatures and their membership in cultural geographies and
landscapes**.

## 2. Position in the programme

The atlas is the confluence of all three campaigns and runs LAST:
geometry (CLOSED, continuum verdict) → language campaign (caption lanes; §18 analyses)
→ clustering (final phase, per standing order) → Leg C stages 2–3 (SAE fits, naming,
classification) → **element atlas**. It consumes only certified upstream artifacts; it
introduces no new discovery machinery of its own — its novelty is the SYNTHESIS layer.

## 3. The object chain (all upstream pieces exist or are designed)

| Link | Object | Source + gate |
|---|---|---|
| element | patch/CLS-level SAE atom (decoder direction; within-frame localization) | Leg C stage 2; SAE battery + bridge validation; cross-backbone T1/T2 badges |
| element → language | verified name + signed indicator classifications + pass-1 themes | SAE §7 naming incl. A1 scored-naming gate; stage-3 tiers (C1/C2/C0) under global FDR; A2 shared identity-embedding space |
| element → geography | full-corpus atom activation field on the metric lattice | SAE `score` mode (checkpointed, chunked); Plate-I raster machinery (capture residualization, kriging conventions, CH-border occlusion contract) |
| element → signature | atom ↔ zone/archetype/cluster enrichment (chance-aware, vs coverage marginal) | s12b enrichment pattern; zones at K=193 + coarser rungs; final clustering partition |
| element → cultural geography | membership statistics against the REGISTERED cultural-layer set (§5) | new registration (§5); spatial-block nulls; n_eff-aware |
| synthesis | the atlas deliverable (§6) | new (this spec) |

## 4. Design principles (carried over, non-negotiable)

1. **Continuum-honest membership.** The geometry verdict binds the semantics: an element
   *supports* a signature / cultural geography with measured strength and spatial
   gradient — graded fields first, zone conventions as overlays. No categorical
   "belongs to" language in any registered table.
2. **ID + exemplars; names are annotations.** Atoms cited by ID; names carry provenance,
   uncertainty, and the A1 verification badge. A name never becomes identity.
3. **Badge, never filter.** Artifact suspicion, unverified names, unbridged atoms,
   underpowered cells — all badged, none silently dropped.
4. **Chance-aware everything.** Every enrichment vs the coverage marginal; spatial-block
   permutation nulls COARSER than the unit; autocorrelation-aware n_eff (s23 precedent);
   ONE global multiplicity family per verdict table, with power prerequisites (the
   C0-tested vs C0-underpowered distinction generalizes to map cells).
5. **Capture-nuisance discipline.** Atom fields get the Plate-I treatment: within-cell
   fixed-effects residualization (source/type/UGC/month) for rendered plates; raw fields
   stay canonical for statistics; nuisance-suspect atoms carry their s11b-style badge.
6. **No dense all-pairs.** Atom×atom co-occurrence and atom×layer statistics are
   sampled/streamed under the standing O(n²) ban; full-corpus scoring is chunked +
   checkpointed (watchdog-aware on the display GPU).
7. **Causal ceiling.** Where an element's language binding matters to a headline claim,
   the WS3d masking gate is the confirmation instrument (atoms ship with ready-made
   ablation targets); correlation-only bindings are labeled as such.
8. **Cross-representation generality.** Element claims ride the T1 (cross-backbone)
   tier; T2 model-specific elements render only in a quarantined annex plate.

## 5. NEW REGISTRATION #1 — the cultural-geography layer set

"Membership in cultural geographies" is testable only against pre-stated layers. The
rigorous design pass must register, per layer: source, vintage, licence, spatial unit,
join contract, and the null model appropriate to its unit size. Candidate set (to be
finalized at design review, not silently extended later):
- STL Landschaftstypologie (the standing external validation layer)
- Language regions (incl. the Röstigraben frontier as a named test case)
- Biogeoregions (`biogreg_c6` — already the route-A FE layer)
- Urban Portrait zones (task #40 layer, if built by then)
- Rodewald indicator geography (municipality survey means — route A)
- Candidate additions to adjudicate: cantonal/historical-territory layers, inventoried
  cultural landscapes (BLN/ISOS-class), terrace/pasture inventories.
Explicitly out: ad-hoc overlays introduced after results are seen.

## 6. NEW REGISTRATION #2 — the atlas deliverable

Working shape (to be fixed at design review):
- **Per-element sheet:** exemplar montage (QC-gated) · verified name + indicator badges ·
  causal badge · cross-backbone tier · activation field plate (residualized, uncertainty-
  faded, CH-occluded) · zone/cultural-layer enrichment profile with CIs · nuisance panel.
- **Synthesis plates:** (i) element-composition maps per zone rung (which elements carry
  which signature, at K=4 → K=193); (ii) cultural-layer contrast plates (elements that
  discriminate a layer boundary vs elements that cross it — the continuum rendered
  honestly); (iii) the "unnamed structure" plate — C0-tested-T1 elements: stable,
  general, geography-bearing elements the vocabulary does NOT name (a finding, not a
  residue).
- **Machine deliverable:** `element_atlas.parquet` (atom × {name, verification, tiers,
  indicator profile, field stats, per-layer membership stats, badges}) + raster set.
- **Audience split:** internal atlas (full provenance) vs public webapp plates (findings
  only, no pipeline internals) per the public-docs contract.

## 7. Open design questions for the rigorous pass (do NOT resolve casually)

1. Element granularity: atom-level only, or concept-cluster level (A2-space collapsed
   groups) as the primary atlas unit? (Affects multiplicity family size directly.)
2. Membership statistic: enrichment ratio vs calibrated field-overlap vs both; how the
   power prerequisite generalizes to small cultural layers.
3. Patch-level geographic aggregation: does within-frame localization add geographic
   information beyond frame coords (e.g., elements systematically distant from the
   camera), and is that worth registering?
4. The signature link after clustering: zones (appearance tree) vs final cluster
   partition vs both as the "signature" frame — decide ONE primary, others as annexes.
5. VLM-language ↔ atom-language reconciliation: §18 caption concepts and Leg C atom
   names arrive by different routes — the atlas must state which is authoritative per
   claim type (candidate rule: atoms authoritative for elements, captions for scenes).
6. Interactivity contract for the public rendering (post-v2-freeze rules apply).

## 8. Risks named early

- **Multiplicity explosion** (atoms × layers × rungs): the one-global-family rule will
  bite; the design pass must budget tests BEFORE seeing results.
- **Naming leakage into membership claims:** an atlas reader will treat names as
  identities no matter what we write — the plate design itself must enforce ID-first
  reading (Plate-I axis-number precedent).
- **Layer vintage mismatch** (survey 2020s, STL 2010s, imagery 2015–2025): register the
  temporal caveat per layer.
- **Seductive cartography:** the atlas will look authoritative; every plate carries its
  uncertainty rendering (fade/hatch) as a hard contract, not decoration.

## 9. Immediate obligations created by this seed spec

- None on the critical path today. The spec waits for: clustering phase, Leg C stage-2/3
  completion, §18. The design-review pass (adversarial panel + pre-registration) is the
  first action item WHEN those land.
