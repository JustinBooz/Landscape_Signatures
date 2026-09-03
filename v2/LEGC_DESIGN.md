# Leg C — consolidated design (v1.2, 2026-08-14; v1.1 adversarially reviewed 2026-08-05)

Leg C is the third language route: **patch/CLS embeddings → emergent concepts → classified
against the 31 Rodewald indicators after the fact.** No generative model in discovery; no
synthesized term vocabulary anywhere (user rulings, `v2/feature_indicator_map.md`).

v1.0 was reviewed by a three-lens adversarial panel (rulings / statistics / build,
wf_35ec9b11-d2e); 15 confirmed defects (D1–D15) are fixed in this version. The review's verdict:
architecture sound, stage 3 required the targeted rewrite below. Sound-and-unchanged: stage-1
probe design, language-free discovery, §C.1–C.3, the montage/minimal-pair stimulus design, the
never-rename rule, C2 "reported, never aggregated".

---

## Stage 1 — indicator probes (RUNNING)

`graph_pipeline/legc_indicator_probes.py` + `v2/legc_probe_supervision_registry.md` (approved
2026-08-05). Ridge probes image-embedding → indicator; 12 route-A survey targets (incl. approved
Kultur_Erbe/Kultur_Heimat) + route-B physical targets; municipality-grouped CV; capture-nuisance
baselines; target-side-only residualisation. **Supersedes** `legc_vocab_probes.py` and its
curated-term design (historical record only) — including its certification surface: the
`_run_wsf_v2.sh` phase-6 gate on `LEGC_PROBE_BATTERY_CERTIFIED.marker` via `legc_vocab_probes
certify` is STALE and must be re-pointed at the stage-1/stage-3 instruments before phase 6 runs
(D7). Registry corrections (D14): the Openness row's "forest densities" names a column that does
not exist in v2 geodata (road/building densities only) — struck; three registry targets the
script initially omitted (nature water-distance, environment road/rail noise proxies) are added
to `ROUTE_B` and fit on the next checkpointed run.

Role in the leg: standalone evidence per indicator, and the **fitted-weights diagnostic** of
stage 3 (demoted role — see D2 fix in §3.1). Probes never touch discovery.

## Stage 2 — SAE discovery + cross-backbone matching (DESIGNED)

`v2/design_sae_crossmodel.md` §2–§11 is the binding spec, **with exactly these amendments**
(the "nothing changes" phrasing of v1.0 is retired — D7):
- §7.3 is rewritten IN PLACE: probe-assisted naming now reads through stage 3's indicator
  channel; the "top probe terms become candidate names" route died with the term vocabulary.
- The four "Open questions" are resolved here (§C); the SAE doc points to this section.
- Checkpoint/resume is a REGISTERED requirement of the module contract (§10): periodic per-fit
  checkpoints {params, optimizer, step, RNG} and a chunked, restartable corpus-encode pass. The
  fits run on the display 5090 with documented watchdog aborts (error 702); an uncheckpointed
  16.6M-row encode is a guaranteed loss.
- **Build-state warning (D11):** the existing `interrogation/sae.py` is a SKELETON relative to
  the spec — it samples the raw mmap uniformly (no dedup, no content gate = the spec's own named
  twin-inflation failure), defaults to dict 4096 / 200k rows / matryoshka off, and implements
  only `fit`/`stability`. The WSF phase-6 glob gate would accept such a fit as done. The hook
  must refuse until the fit path consumes the dedup selector + content gate + full-corpus
  block-streaming; `score`/`match`/`name-prep`/`battery` are to be built.

## Stage 3 — atom → indicator classification (REWRITTEN per review)

Direction of inference fixed by user ruling: concepts EMERGE (stage 2), classification happens
AFTER THE FACT, vocabulary = the 31 Rodewald indicators (named, never coded).

### 3.0 Corpus, selection, and multiplicity contracts (D4, D6)
- **Classification corpus** (pinned once, used by BOTH channels so they describe the same
  exemplar sets): the dedup-collapsed, content-gated corpus of SAE §2, **mapillary_expansion
  excluded** (separate replication stratum, registry DD4), restricted to **corpus∖S** — the
  matching corpus S is selection-side, so classifying on its complement buys clean
  post-selection inference at negligible power cost. Dead flags, frequency deciles, MDE floors
  and montage top-bands are all defined on this corpus.
- **Which atoms:** one **pinned classification config per backbone**, pre-stated before any
  real run (default: the 16384/k=32/seed-0 arm unless the battery designates a better one) —
  never the whole grid (D12). Staging: T1 atoms first; T2 only if their quantitative channel is
  significant. The resulting C2 asymmetry is stated: language-only C2 is unobservable for T2
  atoms the prefilter never sends to a VLM.
- **Multiplicity:** ONE global BH family over the full tested atom×indicator matrix (hierarchical
  Benjamini–Bogomolov reported alongside for per-atom reading); a registered **effect-size floor**
  on |ρ| for C1 (s21 MDE precedent) — significance alone never classifies; route-A indicator
  inter-correlations (0.43–0.86) are published, and C1 profiles are reported per correlated
  indicator CLUSTER as well as per indicator.

### 3.1 Quantitative channel (language-free; the tier-bearing statistic is the DIRECT target)
**C1's quantitative leg = corr(atom activation, y_i) — the direct supervision target — at the
target's own unit of analysis** (D2). Every fitted probe has a direct target by construction,
so nothing is lost.
- **Route B (frame/cell-level targets):** frame-level on the classification corpus, 5 km-block
  fixed effects, spatial-block permutation null.
- **Route A (municipality-level survey targets) — D1 fix:** atom activation aggregated per
  municipality via `muni_key.parquet` (registered statistic: mean full-corpus-scored activation;
  activation frequency as secondary), correlated against the survey means at **n=874**
  (≥3-respondent subset n=221 as robustness), with fixed effects and null COARSER than the unit:
  `biogreg_c6` fixed effects, spatially-blocked permutation of municipalities. The v1.0 design's
  5 km-block FE is degenerate here (municipalities are smaller than blocks ⇒ within-block label
  variance ≡ 0) and is struck for route A.
- **Power prerequisite (D1):** per atom×indicator, a registered within-unit variance share +
  MDE floor must pass BEFORE the test is interpreted — a regionally confined atom (fires only in
  one biogeoregion) fails the prerequisite rather than silently scoring ρ≈0. Geodata fields
  join this channel as annotation targets under the same machinery (the "merged after" rule).
- **The fitted-probe diagnostic (demoted, D2):** corr(A_a, ŷ_i) is embedding-geometry — both are
  deterministic functions of the same x — and is NEVER tier-bearing. It is reported only as the
  labeled diagnostic "atom inside/outside the probe subspace" (feeding §3.5's
  distributed-vs-atomic reading), only for probes that passed `beats_nuisance` (+ ≥3-respondent
  cut for route A), and requires a `score` mode added to `legc_indicator_probes.py`
  (mmap → `legc_probes/probe_scores.parquet` keyed by `global_index`, backbone-of-fit recorded;
  non-7B atoms join via `image_uid`). If the score mode is not built, the diagnostic is simply
  omitted — classification does not depend on it.

### 3.2 Language channel (locked roster; signed, calibrated, two-pass — D5)
- **Two-pass prompting:** pass 1 = free-text contrast description of the montage
  (positive band vs minimal-pair strip) with **no indicator definitions in context** — this is
  the emergent-language record, uncontaminated. Pass 2 = the 31 verbatim definitions +
  **signed ratings**: relevance 0–3 AND direction {increases/decreases/neutral}, matching the
  indicators' valence coding.
- **Raters:** `gemma-4-12B-it` and `Qwen3.5-9B` independently; registered aggregation: consensus
  = min of the two; on |Δ|≥2, `Molmo2-O-7B` rates and consensus = **median of the three**
  (v1.0's strict-min-with-tiebreak was vacuous — the tiebreak could never change a min).
- **Calibration (the decoy null):** the identical prompt is run on decoy montages (QC-matched
  random-positive frames; atom-mismatched minimal-pair strips) → per-indicator null rating
  distributions with published base rates. The language conjunct of C1 is "exceeds the decoy
  null for that indicator", never a raw absolute ≥2. Justifications must cite the
  band-vs-strip contrast; each atom is replicated on a second disjoint top-band montage
  (stimulus is the replication axis — the two VLMs see the same montage and are correlated
  raters, reported as weighted κ, never as independent confirmation).

### 3.3 Classification tiers (registered semantics; D1, D9)
- **C1** — direct-target statistic significant under §3.0's global FDR + effect floor + power
  prerequisite, AND calibrated language consensus exceeding the decoy null on the same
  indicator with the same sign.
- **C2** — exactly one channel. Reported, never aggregated into indicator-level claims.
- **C0-tested** — POWERED on both channels, null result. For a T1 atom this is the registered
  **finding about the vocabulary** (a stable, representation-general concept the framework does
  not name), with its own exemplar-sheet deliverable.
- **C0-underpowered** — failed the power prerequisite; never enters the C0-T1 table, listed in
  a power appendix. (v1.0 conflated these — the review's sharpest catch.)
- **Stratification:** every table and figure reports **C1-T1 and C1-T2 separately**;
  indicator-level claims lead with T1 (T2 is quarantined model-specific residue).
- Reporting language unchanged: atoms cited by ID + exemplars; a name never becomes identity.

### 3.4 The fabric-vs-use diagnostic (D3 fix)
The headline distribution of C1 classifications is computed **over quantitatively classifiable
indicators only** (18 of 31 post-approval), with the supervision-coverage histogram rendered in
the same figure as the structural ceiling — 13 indicators (the social/functionality/governance
rows) CANNOT receive C1 by construction, and the v1.0 diagnostic would have measured that
registry fact, not the representation. A separate, explicitly weaker panel may show the
calibrated language-only channel on the uncovered indicators; never pooled. "The representation
sees fabric, not use" may only ever be asserted about the classifiable subset.

### 3.5 Indicator-level rollup
Per indicator: C1-T1 atoms (with signs), C1-T2 separately, stage-1 probe skill, and the pass-1
free-text themes — **three complementary, correlated evidence lines** (v1.0's "mutually
independent" was false: the montage is selected by the same activations both channels condition
on; the independence that DOES hold is between stage-1 supervision and stage-2 discovery).
Registered readings: probe skill with zero C1 atoms ⇒ signal distributed, not atomic; C1 atoms
without probe skill ⇒ **inconsistency alarm** (check label noise, frequency decile, and the
atom's nuisance panel — not a legitimate steady state).

### 3.6 Certification battery (D10 — verdicts refuse to run without it)
The SAE battery gains a planted-association arm: synthetic atoms with known indicator
associations, geographically co-occurring-but-causally-distinct decoys, and deliberately
underpowered/regionally-confined atoms. It must recover the true associations, reject the
decoys, and route the confined atoms to C0-underpowered (not C0-tested). Marker-gated like every
verdict instrument in this project.

---

## C. The four SAE open questions — RESOLVED (unchanged from v1.0 except C.2 wording)

1. **Layer-A: single config (dict 4096, k=32), bridge-validated; no grid.** Unbridged atoms are
   badged projection-artifact; bridge failures below the MDE floor are "unbridged-underpowered",
   not artifacts (the SAE's own §6.6 logic).
2. **TopK k: absolute match (32/64).** k is the sparsity contract — a property of the scene, not
   the embedding dim. The battery probes sensitivity; a small k-robustness fit is added to the
   real V-JEPA2 run as an annex (a new small fit — the registered grid has no k=16 arm).
3. **Probes never a matching channel.** Matching stays language-free AND supervision-free; the
   legs triangulate only at stage 3.
4. **Corpora: S (|S|≈1M) for MATCHING; the pinned §3.0 classification corpus (corpus∖S,
   dedup-collapsed, gated, expansion excluded) for CLASSIFICATION.** v1.0's "full-corpus"
   phrasing violated registry DD4 (silent pooling of the never-deduped expansion) and is struck.

## A. v1.2 amendments (2026-08-14, user-authorized; field-currency review)

Three additive amendments from the 2026-08-14 state-of-the-field review (scored naming /
embedder selection / hierarchy arm). Nothing in v1.1 is reopened; all three are additions
gated by the existing certification machinery.

### A1 — Name-verification leg (scored naming; amends SAE doc §7, new step 6)
A `provenance=vlm` name is currently an annotation with provenance; this leg makes it a
**tested hypothesis**, closing the naming-side of the §6 extension-vs-intension caveat (a
name is validated by whether it predicts the atom's extension on frames the namer never saw).
- **Procedure:** per named atom, a rater from the locked §3.2 roster (default gemma-4-12b;
  single rater — the null below carries calibration) receives the NAME ONLY — no montage, no
  exemplars — plus a balanced held-out set (top-band positives disjoint from every naming
  montage, QC-gated; matched-context negatives from the minimal-pair pool; default 24+24)
  and classifies each frame fits/does-not-fit. Registered statistic: per-atom balanced
  accuracy (`name_detection_score`).
- **Calibration (decoy-name null, house pattern):** the same rater scores the same frame
  sets under names SHUFFLED between atoms within the same frequency decile → per-decile null;
  verified = exceeds the 95th null quantile. Badges: `name_verified` / `name_unverified` —
  unverified names KEEP provenance and montage evidence (badge-never-filter), and an
  unverified name on a C1 atom is an explicit caveat line in the rollup.
- **Certification:** the §3.6/§8 battery gains a planted-name check — true names of synthetic
  planted atoms must verify, decile-shuffled names must not — as a precondition of the
  `name-score` mode (marker-gated like every verdict instrument).
- **Instrument text:** the rater prompt is captured verbatim and requires user approval
  before deployment (standing rule; idea-approval ≠ text-approval).
- **Build:** new `name-score` CLI mode beside `name-prep`; consumes the naming caches,
  no new plumbing.

### A2 — ONE shared language-identity embedding space, measured selection
(EXTENDED 2026-08-14 evening, user-authorized "we need the best possible tool".)
Scope: EVERY cross-vocabulary identity operation in the language lane runs in a single
shared, revision-pinned text-embedding space — (i) cross-VLM synonym collapse (the step
where the four model families' vocabularies are merged before min-z consensus; the
load-bearing join — under-merge fragments true cross-model agreement, F8-style, over-merge
manufactures false agreement) and (ii) the Rodewald definition linkage. The v1 MiniLM
(collapse) and the linkage decision's e5-large are both DEMOTED to incumbent candidates.
- **Candidate set (pinned at selection, currency-rechecked on that date per the standing
  newest-tools directive):** incumbents (MiniLM, multilingual-e5-large) + the current
  open-weight multilingual leaders — as of 2026-08-14: KaLM-Embedding-Gemma3-12B (MMTEB #1,
  72.3) and Qwen3-Embedding-8B (70.6; strong French) + one efficiency tier
  (Qwen3-Embedding-4B class).
- **Two-role benchmark, one winner:** (i) linkage role — the ALREADY-REGISTERED
  decoy-bracket benchmark (2:1 decoys, 95th-quantile rule, 5%/10% margins, unchanged);
  (ii) collapse role — a labeled synonym/near-synonym/distinct-term set drawn from ACTUAL
  campaign caption vocabulary across all model families, explicitly including multilingual
  cases (Fachwerk/half-timbered, bisse, rustico class) and near-miss distinctions that must
  NOT merge (hedge/hedgerow vs shrub). Winner = best combined performance, ONE shared space
  pinned by hf id + revision; per-role pins are permitted ONLY if the benchmark cleanly
  splits (recorded as such). Selection runs BEFORE any §18 consensus computation.
- If an incumbent wins, that is the pin — measured, not assumed.

### A3 — Hierarchical SAE comparison arm (battery-designatable; single-config contract stands)
The C.1 no-grid contract is NOT reopened. One additional battery-gated arm is added: a
hierarchical (matryoshka/multi-level) variant at the same dict/k budget, 7B backbone only,
run through the same battery + stability + bridge validation as the default. It may replace
the default ONLY via the pre-stated §3.0 battery-designation clause (planted-feature
recovery must materially improve); otherwise it is reported as a robustness annex.
Motivation: 2026 evidence that visual concepts are multi-level (cascaded/group-sparse SAE
results); build cost is low (the module's matryoshka flag exists, currently off).

### A4 — Caption→concept certification battery (2026-08-14 late, user: "air tight")
The caption→concept chain is verdict-adjacent (it feeds §18 zone language profiles and
SAE §7.4 naming) and was the ONE such instrument with no known-answer battery. Added:
`caption_concept_battery` — CPU-only, isolated outputs, marker
`CAPTION_CONCEPT_BATTERY_CERTIFIED.marker`; §18 consensus computation and SAE `name-prep`
REFUSE without it. Synthetic caption sets with planted truth, six arms:
1. **Planted salience:** contrast sets with known term-enrichment ordering — the pipeline
   must recover the ranking (rank correlation floor set at certification).
2. **Negation:** "no X / without X / X absent" mentions — must NOT count toward X (the
   current extractor counts them; the battery makes this failure visible and gates A5).
3. **Multiword:** fixed expressions (dry-stone-wall class) must survive as units under
   the registered multiword policy.
4. **Multilingual:** planted DE/FR/IT landscape terms must be extracted and must collapse
   with their English equivalents in the A2 space.
5. **Style confound:** two synthetic "models" of different verbosity describing identical
   content — cross-model consensus must be style-invariant (tests length normalization).
6. **Hallucination decoy:** single-model-only planted terms uncorrelated with the
   synthetic ground truth — must die at min-z consensus, never reach output.

### A5 — Measured extraction (the unit-maker, battery-gated)
Extraction choices become REGISTERED, battery-validated instrument config (sha-pinned,
recorded in every output header; any change re-runs A4):
- **Pinned extractor** (model + version); per-caption language ID routing to the
  extraction path the battery certifies (multilingual model vs per-language models).
- **Negation scoping** via dependency parse; negated mentions EXCLUDED from positive
  counts (the simpler registered choice; polarity counting deferred).
- **POS scope widened:** NOUN/PROPN + ADJ + participial modifiers (steep/terraced/wooded
  are landscape-bearing); lens stoplist carried.
- **Multiword policy:** registered n-gram window + collocation criterion, pre-stated and
  battery-tuned BEFORE real-data use — never adjusted after seeing campaign results.

### A6 — Full-caption embedding channel (registered redundant channel)
Complete captions embedded per model family in the A2-selected space (same pin). Registered
statistic: caption-centroid separation (target set vs matched negatives) against
spatial-block permutation nulls; per-zone and per-atom profiles beside the term channel.
Role mirrors stage-3 two-channel logic: REDUNDANT, never aggregated; cross-channel
disagreement (term-salient concept without embedding-level separation, or the reverse) is
an ALARM AND A FINDING. By construction immune to extraction failures — the robustness leg
for everything A5 cannot catch (relational/compositional content).

### A7 — Registered human-audit sample (the human validation leg; 2026-08-14 late)
The chain is otherwise machine-judging-machine (A1's raters are VLMs; A4's truth is
synthetic). A7 anchors it to human judgment — the one research-grade norm the applied
literature has that we lacked.
- **Object:** end-to-end human precision of the chain — "is the attributed concept
  visibly present in this frame?" — measured on REAL outputs.
- **Design:** ~300 attributed concept×frame pairs, stratified over consensus-surviving
  concepts (frequency decile × provenance), interleaved 1:1 with **decoy pairs** (same
  concept × QC-matched random frame from the same zone) in randomized order; the coder is
  BLIND to attributed-vs-decoy and sees no zone/model metadata. The decoy endorsement
  rate is the false-positive floor and the coder-bias check in one.
- **Statistic:** attributed-pair endorsement with CI vs the decoy rate; per-stratum
  breakdown. Pre-stated ALARM margin (attributed must exceed decoy by a registered
  margin): below it, the chain is re-examined before any §18 claim is quoted —
  a measurement with an alarm, not a silent pass/fail (characterize-don't-gate).
- **Sequencing:** §18 may COMPUTE once A4 certifies; its results become QUOTABLE only
  with the A7 report published. (The audit needs real attributed pairs, so it draws from
  §18's first outputs.)
- **Coder:** the project owner, identity recorded, single-coder limitation stated
  honestly; an expert leg (Rodewald) and a second coder with κ are registered optional
  extensions, not prerequisites. Effort ≈ one day at 600 items.

### A8 — 2026-08-23 frontier-review deltas (user-directed; build not yet started)
1. **Consensus is REBUILT as empirically-weighted Stouffer-Z with an agreement floor**
   (supersedes plain min-z): Z = Σwᵢzᵢ/√Σwᵢ², weights = per-family PRECISION measured on
   the A4 planted-truth battery — never an assumed capability prior — plus a minimum-
   agreement floor (≥2 of 4 families with raw z above threshold) so no single family can
   unilaterally pass a concept. Grounding: 2026 evidence that capability-upweighting the
   strongest model CONCENTRATES correlated error (more-capable models err together), and
   that precision-weighting is the one weighting that measurably helps. This implements
   the user's 2026-08-23 directive (26B enters as an equal-or-heavier fourth family) via
   measurement: if the 26B is the most precise family on planted truth, it carries the
   heaviest weight; if measurement contradicts that expectation, the result is surfaced,
   not overridden.
2. **A5 gains a second deterministic extractor**: GLiNER2 (schema-constrained,
   encoder-based, CPU, cannot invent types outside the schema) cross-validated against
   the spaCy path inside the A4 battery — the "is spaCy still defensible" question gets a
   measured delta instead of an assumption. spaCy's dependency parse REMAINS the negation
   instrument (GLiNER2 is not a parser).
3. **A2 bake-off additions**: Harrier-OSS-v1 (MIT, 74.3 MTEB-v2 multilingual) as a third
   candidate; and a short-term-vs-carrier-phrase ablation arm (decoder-embedder
   short-input degradation is documented — "length-induced embedding collapse") testing
   bare terms vs "a photo showing {term}" before any winner is pinned.
4. **A4 gains a correlated-hallucination negative control**: a planted hallucination
   shared by exactly 2 of 4 families must die at consensus — the min/floor operator's
   conservatism verified empirically, not by construction.
External support recorded: caption/title text outperforming image embeddings for
landscape characterization (CLIP-the-Landscape 2025) supports the caption-mining design;
no published end-to-end analogue of the A2/A5/A6 stack was found (novelty, not precedent).

**Scope note (A4–A8):** A4–A6 bind EVERY consumer of the caption→concept chain — the §18
campaign analyses, the pole_terms-machinery refresh, and SAE §7.4 naming; A7 is the
quotability condition on the chain's real-data claims.

## Supersessions (no-stale-results policy — edits made IN PLACE, not overridden from here)
- `design_sae_crossmodel.md` §7.3 rewritten in place; its Open-questions section now points here.
- `config/legc_vocabulary.yaml` stripped to name + dimension + definition (+source): the
  "results tie back by ID" instruction, `probe_policy_default: human_curated`, and the
  `code_name` sentiment codes (the human study's layer) are removed. **Recorded supersession:
  the 2026-08-05 named-never-coded ruling supersedes `ANALYSIS_REFRAME.md` §5c's "ID codes as
  registered identifiers" phrasing (2026-08-04)** — §5c edited accordingly.
- `_run_wsf_v2.sh` phase-6 Leg-C certification gate (legc_vocab_probes) is stale — re-point at
  stage-1/stage-3 instruments before phase 6 runs.
- `legc_vocab_probes.py` + `legc_vocabulary_INVENTED_SUPERSEDED.yaml`: historical record only.

## Sequencing (D13 — 5090 serialization made explicit)
1. **Now (CPU):** SAE battery + the §3.6 planted-association arm (CPU-only, gates everything).
   Stage-1 probes running; the three D14 route-B additions fit on the next checkpointed pass.
2. **5090 queue, strictly one job at a time:** 7B kNN (running) → **VLM §5 pilot**
   (`v2/VLM_REFRESH_PLAN.md` §5 — the doc is named because a bare § resolves ambiguously) →
   **SAE fits** (2–4 GPU-days; checkpoint/resume per the §10 amendment; either the WSF
   orchestrator amendment lands first or the fits run as their own `systemd-run` unit outside
   WSF) → **caption campaign** (gemma-4-12B is 32 GB-only). Qwen-side work that fits 24 GB may
   use the 4090 when AIM's kNN drains.
3. **Then:** scoring → stability → match → stage-3 quantitative channel (CPU) → QC montages →
   language channel → rollup.

## Deliverables
- `atom_indicator_classification.parquet` (atom × indicator × {channel stats, tier, sign,
  power-prerequisite verdict}), stratified C1-T1/C1-T2.
- The **C0-tested-T1 table** (vocabulary findings, exemplar sheets) + the power appendix
  (C0-underpowered).
- The fabric-vs-use figure with its supervision-coverage ceiling panel.
- Indicator rollup (probes + atoms + pass-1 themes, dependence structure stated).
- Battery report + certification markers; pass-1 free-text corpus with provenance.

### A8 Amendment (2026-08-25, battery-forced, BEFORE any real-data consensus)
The A4 battery (iteration 2, semi-synthetic on real family backgrounds) measured the
A8-1 operator's predicted weakness as REAL: with the ≥2-of-4 family floor, a
cross-lineage 2-family correlated hallucination (planted decoy, gemma4+qwen35) is
indistinguishable from a true 2-family term at ANY consensus threshold — killing it
required Z* = 11.4, which cut planted-truth recall to 0.33. Correction (structural,
not threshold-tuned): **lineage-aware tiered support** — support counts LINEAGES
({gemma4, gemma4_26b} = one gemma lineage; qwen; molmo), same-lineage co-support
counts once; **T1 (quotable) requires ≥ 3 lineages; exactly 2 lineages = T2 (reported
annex, never quotable alone); < 2 = dead.** Same-lineage pair decoys die structurally;
cross-lineage pair decoys are structurally confined to T2. The per-family precision
weights (battery-measured) are unchanged; the arm-1 precision gate moves to the
CONSENSUS ranking (the shipped quantity) — per-family rankings are noise-contaminated
at low enrichment by design, which is what the consensus exists to fix. Also fixed by
the battery: the Fightin'-Words prior now uses Monroe-style total-mass apportionment
(a near-zero per-term pseudo-count exploded the variance term and shrank a 40%-vs-0%
planted term to z 0.53), and hyphen-flanked STOP fragments survive inside multiword
units ("half-timbered house" was emitted as "-timbered house").
