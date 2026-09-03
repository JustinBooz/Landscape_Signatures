> **ARCHIVED 2026-09-02** — superseded; kept for the record, NOT a live document. Current state: [`v2/README.md`](../README.md) · decisions: [`v2/DECISIONS.md`](../DECISIONS.md) · results: [`v2/RESULTS.md`](../RESULTS.md).

# v2 ANALYSIS REFRAME — DECIDED (2026-07-31, user-accepted)

**Status: DECIDED — user accepted the recommendations on all three open questions and added
manifold charting to scope ("assume that we will do it"). §5 records the decisions; §6 is the
build+run sequencing. This document becomes the v2 pre-registration's backbone.**
Supersedes the implicit "re-run v1's gate program on corrected data" framing. Operational
campaign state stays in CAMPAIGN_STATUS.md.

## 1. Corpus definition (v2.1)

The corpus is **core (16,916,118) + Flickr + Commons**, all three backbones, one manifest —
the additive lanes are FULL members, not a post-hoc layer (user 2026-07-31). Membership in the
*analysis* corpus is defined by the **content gate**: a probe-calibrated, embedding-space
landscape-scene classifier (photographic outdoor scenes; excludes portraits/groups/indoor/
documents/artwork/AI-render; F10-instrument methodology: labeled probes, montages, precision-
first thresholds). Everything is embedded; the gate is a manifest flag (badged, never deleted),
so both the gated corpus and the full pool remain queryable. Tourist/local provenance is an
analysis dimension carried by the Flickr rows. Expected analysis corpus ≈ 19–21M rows
(gate-dependent; the gate's calibration report is a registered deliverable).

## 2. The reframe: from gate to geometry

v1's central question — archipelago or continuum — is answered (continuum; 0 persistent modes;
representation-general; battery-certified instruments). v2 must not pretend to re-ask it naively.
The registered structure becomes:

- **Q1 — Validation (hypothesis test):** does the v1 finding survive corrected geometry and a
  ~2.9× corpus? The v1 continuum verdict is the HYPOTHESIS; the full instrument battery
  (s07g/s07i/V2-gap/HDBSCAN/…) tests it. Divergence here would be the headline, not a nuisance.
- **Q2 — Manifold geometry (measurement):** characterize the manifold as the object of study:
  intrinsic-dimension structure (global estimators + the local/nested ID fields), gradient and
  axis structure, density topology, curvature/nesting across spatial scales — each measured per
  backbone WITH cross-model concordance quantified (s07l CKA/Procrustes/kNN-overlap machinery,
  extended as needed). Disagreements between backbones are findings about representations.
- **Q3 — The construct (the prize):** derive a **generalizable characterization that survives
  all three models** — the shared-geometry core (what DINOv3-7B, AIM and V-JEPA2 agree on) as
  the candidate *real* structure of the Swiss landscape, with model-specific residue explicitly
  quarantined as representation artifact. Deliverable: a registered cross-model construct
  (consensus axes/field + stability bounds), not a partition.
- **Q4 — Human-perceptible qualities:** ground the construct in language/perception via the
  three-legged program (§3). The output the public site ultimately speaks.
- **The signature gate — retained as a SUB-test, explicitly not THE test:** the registered v1
  gate battery runs unchanged (continuity + falsification value: v2 suddenly *passing* gates
  would overturn v1 and must be catchable), but its verdict is one instrument among several.
  The WSF M1 checkpoint remains a stop-point for gate REGRESSIONS, not the program's verdict.

## 3. Three-legged language grounding

- **Leg A / Leg B — generative VLMs, UPDATED weights:** Google (Gemma successor) and Qwen have
  both released new VL weights since the v1 characterization; the v2 VLM layer upgrades to the
  latest, re-runs probe calibration + the QC instrument under the new models, and records model
  versions as provenance. Cross-VLM consensus (min-z) machinery unchanged.
- **Leg C — patch-embedding concept derivation (NEW, non-generative):** derive words/concepts
  directly from the SAVED patch embeddings (Layer-A 16×256-D for all rows × 3 backbones;
  Layer-B full-token samples). Candidate designs to evaluate: (a) a learned patch→CLIP-text
  bridge scored on a controlled vocabulary; (b) vocabulary-probe classifiers on patch tokens;
  (c) SAE features named via probes (hooks exist: the WSF Tier-2 `textbridge`/`sae` blocks).
  The point: a concept channel INDEPENDENT of generative captioning — three legs that can
  disagree. Cross-leg disagreement is an artifact alarm (QC memory) and a finding.

## 4. Sequencing consequences

Additive extraction (Flickr+Commons × 3 backbones, ~4M images) joins the finalization tail →
corpus-complete ≈ **Aug 6–7**; clustering/WSF launches on the FULL gated corpus (the content
gate must therefore be built during the extraction window — it needs 7B embeddings of the
additive rows, which exist progressively). Context sidecars (geodata/LABES) rebuild for the
full manifest as parallel CPU lanes. The WSF orchestrator's registered order stays; this
document reframes what its outputs MEAN and adds the Leg-C + geometry-extension work items.

## 5. DECISIONS (2026-07-31, user-accepted)

1. **Content gate = exclusion-burden hybrid.** Exclude only what the gate is ≥0.98-precision
   confident is NOT a photographic landscape scene (portraits/groups, indoor, documents,
   artwork, screenshots/AI-render); the ambiguous middle stays IN. Every row carries a
   continuous `landscape_score`; the primary corpus cut + sensitivity cuts are pre-registered
   here, not chosen post hoc. Rationale: precision-first *inclusion* would silently drop the
   inhabited/cultural-landscape middle (café-with-Alps class) — the exact content the project
   is about. Mirrors the F10 instrument's semantics (confident exclusion, badge-never-delete).
2. **Leg C = staged: probes → SAE → (bridge optional).** (b) vocabulary-probe classifiers
   first — cheapest, cleanest VLM/CLIP-independence, per-term auditability; its curated probe
   sets become the shared benchmark. Then (c) SAE discovery with cross-backbone feature
   matching (feeds Q3 directly). (a) patch→CLIP-text bridge only if open-vocabulary querying
   proves needed. Cross-leg disagreement with the VLM legs = artifact alarm + finding.
3. **Geometry probes: geodesic structure IS added** (graph geodesics vs ambient; distortion
   fields; fold/"wormhole" detection; cross-model geodesic concordance vs permutation null +
   within-model ceilings) — highest value/risk ratio, kNN graphs already exist. **Curvature
   added IF it passes synthetic-battery certification** (known-curvature surfaces) — no
   certification, no real-data claims. **H1/H2 homology: skipped** (compute vs interpretability).
4. **Manifold charting: IN SCOPE (user upgrade).** An explicit local-chart decomposition of
   the manifold is built as the *candidate form of the Q3 construct* — designed first
   (validation battery + cross-model tying defined before fitting), then fit after the core
   geometry measurements exist to validate it against. It is a model of the manifold and is
   always presented as such, with the measurement layer (Q2) as its ground truth.

## 5b. DECISIONS 2026-08-04 — axis/archetype counts are MEASURED, and two new primary instruments

**(i) v1's 32 axes / 48 archetypes are NOT inherited.** Both were fitted on the distorted 7.2M
corpus (bing included) and both are conventions, not findings: the axis set was expanded 16→32
with per-axis cross-model agreement decaying 0.98→0.76, and the K-sweep concluded there is NO
natural K (no knee, smooth varexp, random anchors converging on fitted corners — the continuum
signature). On v2 the count becomes a MEASUREMENT: the defensible number of axes is bounded by
the measured intrinsic dimension (v1 7B ≈ 25) and by where cross-model agreement decays; report
the curve, never a chosen number. Archetypes are refit only as a legacy comparator — instrument
(iii) replaces them as the "most characterful places" answer.

**(ii) `s26_local_spectrum` — LOCAL DIMENSIONALITY AS A CONTINUOUS FIELD (new primary Q2/Q3
instrument; supersedes the scalar-only per-unit ID reporting).** Per place, keep the WHOLE
eigenvalue decay profile (a vector), not the scalar summary. Because profiles are vectors,
places compare by profile SHAPE → **regionalization without partitioning**: profile-similarity
renders as a continuous surface (Plate-I idiom, no boundary ever drawn) and inverts
interactively (pick a place → similarity-to-here map). **"Novel region" is OPERATIONAL:**
concordance of the profile-similarity structure against STL / Urban Portrait / canton /
elevation — agreement = validity check (known geography recovered); **systematic divergence =
the finding** (territory whose landscape complexity organizes differently from every inherited
scheme). USER DECISION 2026-08-04: fit BOTH the raw decay curve AND a low-parameter shape
summary, compare, and report which yields coherent geography.

**(iii) `s25_multi_extremity` — PLACES AT THE EXTREME OF THE MOST AXES (new primary instrument;
REPLACES archetypes as the characterful-places answer).** Rank every place by HOW MANY axes it
is extreme on (user: more valuable than an arbitrary K of archetypes). No K, no partition, and
each place carries an interpretable signature ("extreme on axis 3+, 11−, 27+") so rare
COMBINATIONS become findable. **Null model is load-bearing:** shuffle each axis independently
across places (preserving every axis's marginal, destroying co-occurrence); places extreme on
MORE axes than the null explains are the real discovery, and combinations recurring above
chance are a claim about the territory, not the method. USER DECISION 2026-08-04: crisp
threshold (count |z| > τ) with a registered sensitivity sweep over τ — "extreme on 7 axes" is a
sentence a reader understands.

**Retired by the above:** `s_archetypes_ksweep` (already excluded), archetype-K as an
interpretive claim, and scalar-only unit-geometry reporting. `s_archetypes` itself survives as a
declared legacy comparator only.

## 5c. DECISION 2026-08-04 — Leg-C vocabulary = the RODEWALD INDICATORS + proxy concordance

**Vocabulary swapped (user).** `config/legc_vocabulary.yaml` now carries the **31 Rodewald
indicators** (`indicators/List of indicators_v5_AM.csv`) — cited by NAME in all reporting (the
2026-08-05 named-never-coded ruling SUPERSEDES this section's original "ID codes as registered
identifiers" phrasing; `id` survives only as a machine join key), across 6 dimensions of sense
of place, each with a definition and literature base (Lynch,
Cullen, Kaplan & Kaplan, Gehl, Jacobs, Hillier & Hanson, Davos Baukultur, LABES). The 44
invented physical-feature terms are superseded (kept for provenance at
`legc_vocabulary_INVENTED_SUPERSEDED.yaml`): they named WHAT IS IN THE FRAME; the indicators name
WHAT MAKES A PLACE. **Shared vocabulary:** the same scheme codes a PARALLEL HUMAN-CODING STUDY of
participant statements (with pos/neg/neutral sentiment — that layer is the human study's, not the
image analysis's), so one construct set is measured by INDEPENDENT modalities.
Proposed `image_derivable` split awaiting user confirmation: 21 yes · 6 partial · 4 no.

**Proxy concordance — DEFERRED 2026-08-04** (user: "needs to be more carefully considered";
index + rationale in `future_work.md`). The INDICATORS THEMSELVES REMAIN IN SCOPE as the Leg-C
vocabulary and are used in the language process. Only the INDIRECT (external-proxy) route is
parked. Design retained below for when it resumes.
**(design at `v2/design_indicator_proxies.md`).** For the
partial/non-derivable indicators, test whether LOCAL EMBEDDING STRUCTURE predicts external
proxies (BFS STATPOP/STATENT, ARE ÖV-classes + Bauzonen, voting/referendum data, GWR building
age, ISOS heritage, LABES) **beyond a geography-only baseline**. Claim admissible: "visual
structure covaries with X beyond spatial baseline"; NEVER "images measure X". Guardrails, all
existing repo machinery: cell-mosaic spatial null (s20 idiom), n_eff-corrected inference
(s23), geography-only prior floor (§6.3 idiom), spatially-blocked CV, BH-FDR over the whole
indicator × proxy grid, proxies registered BEFORE any join. **A null result is a registered
finding.** Off the GPU critical path; runs at Phase G5+.

## 6. Build + run sequencing (everything wired in dependency order)

| slot | needs | component | status |
|---|---|---|---|
| now | — | harvests (accelerated) + finalization + refetch/identity chain | RUNNING |
| now | — | Tranche-1 authorship: content gate, s07n geodesics, s07o curvature, Leg-C probe framework, VLM refresh plan, SAE+charting design docs | workflow launched 2026-07-31 |
| Aug 2+ | manifests | sidecar CPU lanes: geodata_enrich_v2 + LABES on the full manifest | task |
| Aug 3–6 | 7B additive embeddings (progressive) | content-gate probe curation → fit → calibrate → apply (corpus freeze needs it) | task #31 |
| Aug 6–7 | gate applied | corpus freeze → WSF phase 0–1 launch (clustering, two-GPU per-variant) | task #26/#33 |
| Aug 8+ | kNN graphs | s07n geodesics (+ s07o if certified) join the phase-3 rigor battery | tranche 1 |
| Aug 8+ | patch sidecars (exist) | Leg-C stage 1 probes (curation can start any time) | tranche 1 |
| mid-Aug | phase-3 outputs | SAE cross-model fit; charting fit against the Q2 measurements | design docs → build |
| mid-Aug | phase-6 unlock | VLM refresh (latest Gemma+Qwen) → interpretation + 3-leg consensus | plan → execute |
