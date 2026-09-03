> **ARCHIVED 2026-09-02** — superseded; kept for the record, NOT a live document. Current state: [`v2/README.md`](../README.md) · decisions: [`v2/DECISIONS.md`](../DECISIONS.md) · results: [`v2/RESULTS.md`](../RESULTS.md).

# Rodewald indicator linkage — stage-3 upgrade PROPOSAL (v0.1-DRAFT, 2026-08-07)

**Status: PROPOSAL ONLY.** This document proposes an upgrade of the Leg-C stage-3
indicator-linkage machinery (`v2/LEGC_DESIGN.md` §3, which it does NOT edit) to the evidentiary
standard set by the prompt-ablation design (`v2/PROMPT_DESIGN.md` §4 + AMENDMENTS + LITERATURE
VERIFICATION) and the concept-derivation registration (`v2/CONCEPT_DERIVATION_DESIGN.md` §6/§9).
Nothing in this document authorizes execution; adopting any part of it is a registered amendment
to `LEGC_DESIGN.md` decided by the user, and every new instrument below is battery-gated before
first real use (house rule).

**Standing constraints, restated as binding:**
- The **31 Rodewald indicators are the ONLY admissible target vocabulary** (user ruling
  2026-08-05). Nothing below adds a target. Decoy definitions (§3) are calibration
  instrumentation — they are never targets, never reported as vocabulary, and never appear in
  user-facing output.
- **Concepts EMERGE bottom-up (stage 2 / CONCEPT_DERIVATION §4–§5) and are classified AFTER THE
  FACT.** Everything here runs strictly downstream of discovery and touches no discovery input.
- Indicators are cited by NAME, never coded; `id` remains a machine join key only.
- C1/C2/C0-tested/C0-underpowered tier semantics are UNCHANGED. The new geometric channel is
  **never tier-bearing** (§2.2) — it badges and proposes; the registered empirical channels
  alone confirm.

---

## 0. What this upgrades, and the standard it matches

Stage 3 as registered has two channels: the **quantitative channel** (corr(activation, y_i) at
the indicator's own unit of analysis, spatial-block nulls, global BH family, effect floor, power
prerequisite) and the **language channel** (two-pass VLM ratings against the 31 verbatim
definitions, decoy-montage-calibrated). The semantic bridge between a discovered concept and an
indicator definition currently rests entirely on **generative VLM ratings**.

The prompt-ablation design meanwhile certified a **deterministic, geometric** semantic
instrument: cross-model consensus computed in a joint text-embedding space, with a fixed-fixed
permutation null (Gotelli-class invariants), a second-embedder + match-radius + hubness
validation battery (metric 10), CI-vs-margin discipline (CONSORT-style), an anti-degeneracy
floor, and the powered/underpowered split. That is the standard this proposal ports.

**The upgrade in one sentence:** embed the 31 indicator definitions into the same joint
text-embedding space the concept machinery already uses, let **joint-space proximity PROPOSE
concept↔indicator links and the registered empirical channels CONFIRM them**, and calibrate the
geometric channel's false-link rate with a **decoy-indicator negative-control set** — under the
full ported discipline (fixed-fixed-analogue nulls, registered BH families, CI-vs-margin,
power split, degeneracy guard, planted-truth battery).

What geometry adds that the VLM channel does not: it is cheap, exactly reproducible, has no
hallucination surface, runs identically over all concepts (no montage sampling), and produces a
**third, mechanically different evidence line** whose agreements AND disagreements with the
empirical channels are findings (§2.3). What it cannot do: carry a tier. Its single-embedder
dependence (§1.3) is exactly why.

---

## 1. The indicator-side embedding

### 1.1 Which text — the factual state, stated precisely

- `config/legc_vocabulary.yaml` as committed carries **English** definitions (31 rows:
  id/indicator/dimension/definition). The **translation provenance of these English texts is not
  recorded in the repo.**
- The Rodewald framework is German-origin, and the expert term list solicited by
  `RODEWALD_TERM_REQUEST_DRAFT.md` explicitly invites **German** Begriffe — if that list
  arrives, it arrives in German.
- The VLM caption units are **English** (English-only output, `PROMPT_DESIGN.md` §5).

So the linkage instrument must be designed for the general case — **German definitions and/or
German expert terms ↔ English concept units** — even if the user designates the English YAML
text authoritative (decision U1). Cross-lingual matching requires a multilingual embedder and a
cross-lingual validation battery (§1.5); English-only matching permits the cheaper route G-EN
(§2.1). Which text is authoritative is instrument-facing and is **decision U1**, not a default.

### 1.2 Embedder requirement and candidates

The pipeline's primary unit embedder (`all-MiniLM-L6-v2`, arm E) is English-focused; the
registered second embedder (gtr-t5-large, metric 10a) is likewise English. Cross-lingual
linkage therefore needs a **multilingual sentence embedder**, loaded via plain `transformers`
(no sentence-transformers package in `baukultur_vpr` — CONCEPT_DERIVATION §17), CPU-viable,
with the download itself a registered dependency (the Q4-spaCy precedent). Candidates
(citations verified in §5):

| Candidate | Family / training | Why it fits | Known caveat |
|---|---|---|---|
| **LaBSE** (Feng et al., ACL 2022) | dual-encoder, translation-ranking, 109+ languages | strongest bitext alignment (83.7% Tatoeba/112 langs) — the de↔en pairing task is literally its objective | optimized for translation retrieval, not graded STS; sentence-length inputs |
| **paraphrase-multilingual-mpnet-base-v2** (Reimers & Gurevych, EMNLP 2020) | multilingual **distillation** of an English teacher — "a translated sentence should be mapped to the same location in the vector space as the original sentence" | the same-location property is exactly the cross-lingual radius-transfer requirement (§1.5b); measured near-zero language bias (−0.11, statistically insignificant, vs LaBSE −1.29 — §5 L-A2.3); drop-in for the existing MiniLM loader pattern | distilled quality bounded by teacher; 50+ languages |
| **multilingual-e5-large** (Wang et al. 2024) | contrastive pretraining on 1B multilingual pairs + fine-tuning | strong retrieval; its **query/passage prefix** mechanism is built for asymmetric short-query↔long-passage matching — our phrase↔definition asymmetry | prefixes are a protocol contract; omitting them degrades performance (§5 L-A2.4) |
| **BGE-M3** (Chen et al. 2024) | self-knowledge distillation; 100+ languages; inputs to 8,192 tokens; dense+sparse+multi-vector | paragraph definitions comfortably in-window; multi-vector (late-interaction) scoring is a candidate mitigation for length asymmetry | heaviest; multi-vector scoring is a different statistic and would need its own calibration |

Selection is made on MTEB/MMTEB evidence for de↔en STS/retrieval plus the §1.5 battery — and
is **decision U2**. The second-battery embedder must be a **different multilingual family**
(e.g., LaBSE vs multilingual-e5), since gtr-t5-large cannot serve the cross-lingual route.

### 1.3 What arm D cannot do — and the structural consequence

The corpus-internal PPMI-SVD representation (arm D, CONCEPT_DERIVATION §4.2) **cannot embed an
indicator definition**: definitions have no co-occurrence rows in the caption corpus, and their
abstract vocabulary ("perceived", "extent", "coherent whole") is largely absent from concrete
caption units. A projection through in-corpus content words would cover a biased subset and is
listed only to be declined.

Consequence: the E-vs-D independence badge — the design's certified defense against
external-embedder priors — **does not exist for the geometric linkage channel, by
construction**. Its prior-dependence is answered instead by (i) the second-external-embedder
battery (§1.5d), (ii) decoy calibration (§3), (iii) confirmation by the empirical channels.
This is the structural reason the geometric channel is permanently non-tier-bearing.

### 1.4 The scaffold problem (definition boilerplate)

The 31 definitions share heavy register scaffolding — "Degree to which…", "Extent to which…",
"perceived as…" — which inflates inter-definition similarity and compresses the channel's
discrimination range (the text-side analogue of a common mode). Registered mitigations:

- **(a) Publish the 31×31 definition-similarity matrix as an instrument property BEFORE any
  linkage is read** (precedent: route-A indicator inter-correlations 0.43–0.86 are published,
  LEGC §3.0), and report linkage per correlated-indicator cluster as the quantitative channel
  already does.
- **(b) Common-component removal:** subtract the mean of the 31 definition embeddings (and
  optionally the top principal component) before similarity — All-but-the-Top (Mu & Viswanath
  2018, §5 L-A2.2); the text-side analogue of the s18 common-mode removal. A registered
  transform, applied identically to targets and decoys. Caveat carried from the lane: the
  All-but-the-Top evidence base is static word vectors — the transform's benefit on modern
  sentence embedders is plausible, must be validated by the §4.6 battery, and is never assumed.
- **(c) Refuse-to-run discrimination gate:** if the real-real similarity distribution is
  statistically indistinguishable from the scaffold-only decoy similarity distribution (§3.2),
  the channel has **no discrimination and refuses to run** — the house rule that verdict
  instruments refuse to run uncertified, applied to an instrument that cannot see its targets.

### 1.5 Cross-lingual validation battery (all pre-registered; route G-ML only, except d/e)

- **(a) Translation self-pair gate.** For each indicator, embed the German and English
  definition texts; the pair is a ground-truth equivalence pair and must fall within the
  calibrated match radius. Indicators failing the gate are badged `xlingual-fragile`; their
  geometric links are computed only in the user-designated authoritative language, never
  cross-lingually.
- **(b) Language-bias correction.** Multilingual encoders carry a language-identity component
  (Libovický et al. 2019), and the bias is quantified and MODEL-DEPENDENT: Reimers & Gurevych
  2020 §7 measure language bias directly (LASER −0.92, LaBSE −1.29 accuracy points on
  multilingual vs monolingual pools; their distilled models −0.11, statistically
  insignificant), and LAReQA's "strong alignment" criterion — semantically related
  cross-language pairs closer than *unrelated same-language* pairs (quote the definition
  exactly; it is weaker than "as close as same-language pairs") — is failed by
  out-of-the-box encoders (§5 L-A2.3). A radius calibrated on en–en pairs does NOT transfer
  to de–en. Registered options: per-language-pair radius calibration (en–en and de–en
  calibrated separately on the §1.5c pair set); per-language mean-centering
  (language-centroid removal) before a shared radius; or restricting candidates to
  embedders with measured near-zero language bias (the distillation family). The battery
  picks by balanced accuracy; adopting one is part of decision U2.
- **(c) Human-judged calibration pairs.** ~100 equivalent + ~100 close-negative de↔en pairs in
  the landscape domain (port of ablation metric 10b); radius chosen by balanced accuracy; **all
  verdicts recomputed at radius ±20%** (the radius battery).
- **(d) Second-embedder battery.** All links recomputed under the architecturally distinct
  second embedder; link-survival fraction reported; non-surviving links badged
  `embedder-fragile` — badged, never silently dropped. **Protocol-regime bookkeeping:** each
  embedder's designed matching regime is recorded and honored — E5-family models REQUIRE the
  "query:"/"passage:" prefixes ("this is how the model is trained, otherwise you will see a
  performance degradation", model card, §5 L-A2.4); omitting them understates that embedder
  and distorts the radius sweep, while symmetric-similarity models get no prefix. The
  phrase↔paragraph asymmetry is an *asymmetric task* in the literature's sense, and
  role/instruction-conditioned embedding is its standard mitigation (INSTRUCTOR, §5 L-A2.4).
- **(e) Hubness diagnostic + CSLS.** k-occurrence skewness computed on both sides (indicator
  anchors incl. decoys as retrieval targets; concept anchors as queries); CSLS correction
  mandatory when skewness > 1.0 (port of metric 10c). Cross-space retrieval is the setting
  where hubness is documented as aggravated (§5 L-A2.1) — this is not optional hygiene.
- **(f) Terminology spot-sheet (qualitative, not a gate).** German compounds and culture-bound
  terms (Landschaftsbild, Heimat, Eigenart) get a hand-audited nearest-neighbor appendix —
  known weak flank of de↔en embedding transfer.

---

## 2. The geometric linkage channel (channel G): geometry proposes, evidence confirms

### 2.1 Objects and statistic

**Indicator anchors.** `A_i` = embedding of indicator i's registered definition text, after the
§1.4 transforms. If the Rodewald Begriffe arrive and the user elects multi-anchor indicators
(decision U9), `A_i` becomes a small registered anchor SET per indicator (definition + expert
terms), scored by max over anchors, with the anchor set frozen before scoring.

**Concept anchors — two routes (decision U2):**
- **Route G-EN (English-authoritative, cheapest):** the English definitions are embedded by the
  pipeline embedder (MiniLM arm E) into the **literal same space as the concept dictionary**;
  the concept is represented by its existing object in that space (registered options: the
  decoder column; or the activation-weighted mean of its top-m exemplar unit embeddings,
  m registered). No new model. Monolingual only — German expert terms excluded.
- **Route G-ML (multilingual):** the dictionary fit is NOT touched; concepts are re-represented
  in the multilingual space by embedding the **surface strings of their top-m exemplar units**
  (activation-weighted mean; medoid as the registered alternative). Required if German text or
  expert Begriffe are in scope. This is a parallel instantiation of the joint space with the
  same machinery — it does NOT change the campaign's consensus embedder (that choice belongs to
  the ablation battery and is out of scope here).

**Statistic.** `g_ci` = cosine(concept anchor c, indicator anchor A_i) after registered
transforms (common-component removal; CSLS when triggered). Computed for ALL 31 indicators per
concept — the full vector is always stored, whatever role G plays.

### 2.2 Role: badge, and (optionally) proposer — NEVER tier-bearing

- **Badge (always):** every classified (concept, indicator) result carries a G badge:
  - **G+** — g exceeds the decoy-calibrated threshold for that indicator (§3.2);
  - **G0** — it does not;
  - **G−** — the concept is G+ to a DIFFERENT indicator than the empirically linked one
    (geometry-discordant).
  Badges are descriptive, sit outside every BH family, and can never create, upgrade, or
  destroy a tier (the D12/S18 discipline verbatim). **The decoy-calibrated threshold is the
  channel's abstention mechanism:** nearest-neighbor always returns *something*, and standard
  entity-linking/ontology-matching practice requires an explicit NIL/no-match outcome (§5
  L-B) — G0-everywhere is that outcome; concepts are never force-linked to their nearest
  indicator.
- **Optional adjudication escalation (decision U10):** the verified literature is blunt that
  cosine is defensible as a candidate GENERATOR but weak as a final JUDGE — entailment/
  cross-encoder pair-scoring beats embedding-similarity label matching, catastrophically so
  on abstract/affective label semantics (Yin et al. 2019, §5 L-B.7; the same upgrade
  Wullschleger et al. reach in PROMPT_DESIGN V2). An optional registered escalation runs an
  NLI/cross-encoder pass over borderline G links (concept exemplar units as premise,
  definition as hypothesis) as a *sharper descriptive badge* — still never tier-bearing, and
  it re-introduces a learned model into the channel, which is why it is a user decision.
- **Proposer (optional — decision U3):** G may additionally order/schedule the empirical test
  matrix, or prune it. Pruning changes the BH family and acquires a certified miss-rate
  obligation (§4.2, §4.6b). The conservative option is badge-only with the full matrix tested
  (current LEGC §3.0 behavior, unchanged).
- **Atoms:** an SAE atom has no text; its geometric linkage exists only **via** its matched
  concepts (JOINT pairs, CONCEPT_DERIVATION §6) and is labelled `via-concept` — derived, never
  independent evidence (the mirror of §9.1's `concept-via-atom` rule). In or out is
  decision U8.

### 2.3 Disagreement classes are findings

| Empirical channels | G badge | Reading |
|---|---|---|
| link (C1/C2) | G+ same indicator | definitionally concordant link — the strongest rollup line |
| link (C1/C2) | G0 / G− | **the indicator's definition does not describe its own empirical manifestation** — a finding about the vocabulary's wording, first-class in the §9.4 family |
| powered null (TOST-passed) | G+ | definitional resemblance without empirical support — either the geometric channel's measured false-positive class, or a linguistically-present but quantitatively-unmeasurable association; feeds the language-only panel question (CONCEPT_DERIVATION §16 Q6 / decision U7) |
| powered null | G0 everywhere + §4.4 TOST bound on max-g | the concept has **no definitional home among the 31** — the geometric restatement of C0-tested, reported beside it, never replacing it |

### 2.4 What G is for the 13 quantitatively-unclassifiable indicators

The 13 social/functionality/governance indicators cannot receive C1 by construction (LEGC
§3.4). For them, G is a second **language-side** line beside the §9.2 definitional-match VLM
channel — deterministic where the VLM channel is generative, and decoy-calibrated in the same
spirit. Whether this panel is computed/published at all is **decision U7** (it inherits the Q6
publish-with-label question); if published it is always labelled "no quantitative target, no
validation", never pooled with C1.

---

## 3. Decoy-indicator calibration of the geometric channel

The registered stage-3 decoy instrument (decoy montages / decoy concepts) calibrates the VLM
rating channel. Channel G gets the analogous instrument on the **target side**: decoy indicator
definitions. The decoy set is the geometric channel's calibration instrument — it estimates the
false-link rate and sets the G+ threshold.

### 3.1 Decoy construction (decision U4) — the property-matching obligation

The decoy-bias literature (§5 lane C) is unambiguous: decoys distinguishable from targets on
nuisance axes calibrate nothing — the instrument then measures the nuisance, and the false-link
estimate is optimistic. Decoys must match the targets' register, length, scaffold, and lexical
statistics, differing only in not being the admissible vocabulary. Three constructions:

- **D-a — real definitions from other published assessment frameworks** (landscape-character
  assessment, urban design quality, environmental-psychology scales), register/length-matched.
  Realistic semantics; matching is approximate. **Collision screen:** any candidate decoy
  falling within the calibrated radius of a real indicator anchor is excluded and logged — it
  is a paraphrase of a target, not a decoy.
- **D-b — scaffold-preserving content permutation:** keep the 31 definitions' scaffold
  skeletons, permute content words/phrases across definitions (seeded, deterministic). This is
  the **fixed-fixed analogue on the text side** — it preserves the scaffold marginal AND the
  content-word marginal while destroying the pairing (the knockoff logic: negatives built to
  match the real correlation structure). **Its documented risk (the DUD-E lesson, §5 L-C.5):**
  permuted text is less fluent/coherent than real definitions, sentence embedders encode
  fluency, so permutation decoys can sit in an embedding-detectable region concepts never
  approach — and the false-link estimate comes out spuriously LOW (optimistic).
- **D-c — matched out-of-domain definitions** (psychometrics, organizational climate):
  maximal semantic distance, weakest matching — a far-null sanity tier only, never the
  calibration set.

**The two calibration classes err in opposite directions, and both are reported separately**
(the lane-C verdict, adopted as design): cross-framework decoys (D-a) risk CONSERVATISM —
landscape frameworks genuinely overlap, so some "decoy" hits are real semantics (the
homologous-peptide case) and the estimated false-link rate is biased up; permutation decoys
(D-b) risk OPTIMISM via non-semantic distinguishability. Literature-informed recommendation
(explicitly a recommendation, not adopted — final mix is U4): **D-a primary** (Chen et al.
2019's remedy class — real, fluent, register-authentic negatives: "actives from other
targets"), **D-b as the scaffold-null arm**, D-c sanity tier; both calibration numbers
published, the honest bracket being [D-a-derived, D-b-derived].

**Separability audit (hard certification, refuse-to-run):** before any calibration is
trusted, targets-vs-decoys must be shown NON-separable on non-semantic nuisance features —
length, register statistics, embedding norm, distance-to-corpus-centroid, a fluency proxy —
by a trivial classifier at a registered AUC bar. DUD-E's six matched properties still left
decoys trivially separable to a flexible model (Chen 2019: ligand-only ≈ full model,
R²=0.98; Sieg 2019: "bias is learned implicitly and unnoticed from standard benchmarks");
a decoy class that fails the audit is decertified for calibration (it may still be reported
as a labelled sanity arm). Decoy:target ratio ≥2:1 for null-tail resolution (options in U4).
The decoy list is frozen and registered before first scoring; decoys never appear in any
user-facing output and never enter any vocabulary claim.

### 3.2 Calibration mechanics — target-decoy competition

Every concept is scored against the **concatenated set** {31 targets + N decoys}, all through
identical transforms (§1.4b applied to the pooled set). Two registered constructions of the G+
threshold (the battery certifies which is better calibrated; the choice of quantile/bar is
decision U6):

- **Global false-link rate (proteomics form):** at threshold t,
  `FLR(t) = (#concept→decoy links at t / N_decoy) · 31 / #concept→target links at t`;
  G+ threshold = smallest t with FLR(t) ≤ the registered bar. The decoy-derived FDR estimate in
  the Elias–Gygi tradition, with the target/decoy size correction.
- **Per-indicator decoy quantile:** each concept's null is its own similarity distribution over
  decoys; G+ for indicator i requires `g_ci` above the registered quantile (95th/99th — U6) of
  that concept's decoy distribution. Resolves per-concept baseline differences (a generic
  concept is near everything; its decoy null is correspondingly high) — the same logic as the
  VLM channel's per-indicator decoy base rates.

**Published outputs of the calibration itself:** the decoy-hit base-rate table, the achieved
FLR at the operating threshold, and the §1.4c real-vs-decoy separation statistic. These are
instrument properties and are published before any linkage table.

### 3.3 Target-side power: `geometry-uninformative` indicators

Per indicator, a **discrimination score**: the separation of `A_i` from the decoy cloud
relative to the within-scaffold similarity spread (registered statistic; battery-certified).
Indicators below the registered floor are badged **`geometry-uninformative`** — their G badges
are not computed and they are routed to an appendix, never read as "no link". This is the
target-side analogue of C0-underpowered: a broad or purely experiential definition
(Atmosphere/Ambience, Familiarity) may be invisible to this instrument, and that is a published
**instrument property**, mirrored on the fabric-vs-use ceiling discipline (LEGC §3.4) — not a
finding about the indicator. This outcome is literature-anticipated, not hypothetical: Yin et
al. 2019 measured cosine label matching nearly competitive on topical labels but collapsing on
abstract/affective ones (6.9 vs 24.7 F1 on emotion — §5 L-B.7); the experiential/social
indicators are exactly that regime.

---

## 4. The ported discipline, item by item

### 4.1 Nulls — the fixed-fixed analogue

- **Primary null of channel G = the decoy competition** (empirical, §3.2). A permutation null
  over a concept's own unit texts would destroy the object under test.
- **Registered secondary null (fixed-fixed analogue):** permute the assignment of
  exemplar-unit SETS to concept identities — preserving per-concept unit counts AND the global
  unit marginal — recompute g, take per-indicator max-g distributions. This is the exact
  analogue of the ablation's null ("permute each model's actually-emitted unit-sets, preserving
  counts and marginals"); **counts-only / uniform-identity resampling nulls are prohibited**
  (Gotelli fixed-fixed lesson, PROMPT_DESIGN V3/V4 discipline).
- The empirical channels' nulls are untouched (within-block permutation, municipality-blocked
  permutation, per LEGC §3.1 / CONCEPT_DERIVATION §9.1).

### 4.2 BH families

- G badges are descriptive → **outside every BH family**; they can never create, upgrade, or
  destroy a tier (D12/S18 verbatim).
- **If pruning is elected (U3):** the pruned test matrix is frozen before any empirical test;
  pruning is a function of geometry only (independent of the empirical test statistics under
  H0), so BH within the pruned family remains valid; the pruning **miss rate is
  battery-certified** (§4.6b) at a registered floor; and a full-matrix run is retained as a
  labelled sensitivity arm (which, per the discipline, may never move a tier).
- No pruning → the ONE global BH family of LEGC §3.0 is unchanged. Concept-side and atom-side
  matrices are never pooled (CONCEPT_DERIVATION §9.3).

### 4.3 CI-vs-margin — where margin claims are made, and only there

Every margin claim carries a pre-stated rationale, a declared scale (relative/absolute), and a
95% stratified-bootstrap CI (resampling concepts, stratified by frequency decile, B=1000);
point-estimate margin comparisons are prohibited (Piaggio/CONSORT; PROMPT_DESIGN V4). Exactly
three margin claims exist:

1. **Cross-lingual equivalence** (route G-ML): "German-anchored and English-anchored linkage
   agree" — agreement = shared fraction of G+ links; equivalence iff the CI lies entirely
   within ±δ_lang. A straddling CI resolves to the user-designated authoritative language
   (burden on the cross-lingual claim).
2. **Second-embedder survival:** G+ survival fraction under the second embedder ≥ the
   registered floor, CI entirely above it; a straddle keeps `embedder-fragile` badges on all
   non-replicated links.
3. **Pruning non-inferiority** (only if U3 elects pruning): battery planted-link recovery under
   pruning within −δ_prune of full-matrix recovery, CI entirely above the margin; else full
   matrix.

Margin VALUES are decision U6 (port the ablation's 5%/10% or set anew) — with the ablation's
rationale template: the small margin ≈ the resampling noise floor at the operating n; the large
margin = the minimum gain worth the added cost. No margin is ever placed on a composite.

### 4.4 Powered/underpowered split — preserved and extended

- Concept-side power prerequisites are unchanged (frequency floor, regional confinement, route-A
  municipality counts). **A strong G+ never rescues C0-underpowered.** G badges are computed for
  all concepts but reported only alongside tier.
- Target-side power is NEW: `geometry-uninformative` indicators (§3.3) — the analogue routed to
  an appendix, never to "no link".
- **Negative geometric claims need equivalence bounds:** "no definitional home among the 31"
  requires the upper CI bound of max-g over the 31 below the G+ threshold (the S6/TOST
  discipline ported); a straddling bound lands in **geometry-inconclusive**, reported between
  the positive and negative classes exactly as §6.3's INCONCLUSIVE tier.

### 4.5 Degeneracy guard analogue

The geometric channel's degenerate solution: every concept G+ to one or two broad definitions
(hub indicators — Complexity/diversity and Nature-related elements are the predictable
attractors), yielding high apparent "linkage coverage" with zero information. Guards:

- **(i)** indicator-side hubness diagnostic + mandatory CSLS above skewness 1.0 (§1.5e);
- **(ii)** the refuse-to-run discrimination gate (§1.4c): real-vs-decoy separation must clear
  the registered floor or the channel does not run;
- **(iii)** linkage entropy over the 31 is REPORTED but explicitly **not gated on uniformity**:
  concentration on fabric indicators is an expected TRUE signal (the fabric-vs-use ceiling), so
  the guard is calibrated on decoys and planted truth — never on an aesthetic uniformity prior.
  (The ablation's lesson verbatim: the anti-degeneracy floor is calibrated, not assumed.)

### 4.6 Certification battery — planted-linkage arm (extends LEGC §3.6; marker-gated)

Verdict instruments refuse to run without the marker. The arm plants, and must recover/reject/
route at registered rates fixed before any real data:

- **(a) paraphrase-planted positives:** synthetic concepts whose exemplar units paraphrase a
  target definition's content → must be recovered G+ at the correct indicator;
- **(b) lexically-distant planted positives:** concepts given a TRUE empirical association
  (through the §3.6 planted-association machinery) but deliberately low definitional
  similarity → must survive pruning (miss-rate certification for U3) and land in the
  "empirical+G0" disagreement class — not vanish;
- **(c) planted negatives** built from decoy content → must stay G0;
- **(d) scaffold-only concepts** (pure register boilerplate units) → must be rejected by the
  discrimination gate, not linked;
- **(e) cross-lingual planted pairs** (de/en paraphrase families) → must land within the
  calibrated radius (certifies the §1.5a self-pair gate and the §1.5b bias correction);
- **(f) decoy-separability audit** (§3.1) → each decoy class certified non-separable from
  targets on non-semantic features at the registered AUC bar, else decertified for
  calibration;
- **(g) transform validation** → the §1.4b common-component removal must improve (or at
  minimum not harm) planted-pair recovery on THIS embedder — the All-but-the-Top benefit is
  not assumed across the word-vector → sentence-embedder gap.

---

## 5. LITERATURE VERIFICATION (2026-08-07)

Marks follow the house convention: **VERIFIED** = source page fetched and read by a
verification lane this session; **REPORTED** = abstract/secondary only. Three lanes:
multilingual embedding + cross-lingual failure modes (A/A2) · linking + label-embedding
precedent (B) · decoy/negative-control calibration (C). Lane A's first pass was cut off by a
session limit after items 1–7; its recovered fetches are marked from the transcript record.

### L-A. Multilingual embedders (lane A, recovered)

1. **LaBSE** — Feng, Yang, Cer, Arivazhagan & Wang, *Language-agnostic BERT Sentence
   Embedding*, ACL 2022 ([arXiv:2007.01852](https://arxiv.org/abs/2007.01852)) — **VERIFIED.**
   Translation-ranking dual encoder; "83.7% bi-text retrieval accuracy over 112 languages on
   Tatoeba"; released for 109+ languages. Supports the de↔en anchor-pairing use.
2. **Multilingual distillation** — Reimers & Gurevych, *Making Monolingual Sentence Embeddings
   Multilingual using Knowledge Distillation*, EMNLP 2020
   ([arXiv:2004.09813](https://arxiv.org/abs/2004.09813)) — **VERIFIED.** Core property quoted
   from the abstract: "a translated sentence should be mapped to the same location in the
   vector space as the original sentence" — exactly the cross-lingual radius-transfer
   requirement of §1.5b. 50+ languages.
3. **multilingual-e5** — Wang, Yang, Huang, Yang, Majumder & Wei, *Multilingual E5 Text
   Embeddings: A Technical Report*, 2024
   ([arXiv:2402.05672](https://arxiv.org/abs/2402.05672)) — **VERIFIED** (existence, recipe:
   contrastive pretraining on 1B multilingual pairs + fine-tuning). The query/passage-prefix
   contract is **model-card level, verified separately** (L-A2.4).
4. **BGE-M3** — Chen, Xiao, Zhang, Luo, Lian & Liu, *M3-Embedding: Multi-Linguality,
   Multi-Functionality, Multi-Granularity…*, 2024
   ([arXiv:2402.03216](https://arxiv.org/abs/2402.03216)) — **VERIFIED.** "more than 100
   working languages", inputs "up to 8,192 tokens", dense + sparse + multi-vector retrieval.
5. **MTEB** — Muennighoff, Tazi, Magne & Reimers, *MTEB: Massive Text Embedding Benchmark*,
   EACL 2023 ([arXiv:2210.07316](https://arxiv.org/abs/2210.07316)) — **VERIFIED** (8 tasks /
   58 datasets / 112 languages; "no particular text embedding method dominates across all
   tasks" — supports benchmark-driven selection rather than a default, U2).
6. **Søgaard, Ruder & Vulić**, *On the Limitations of Unsupervised Bilingual Dictionary
   Induction*, ACL 2018 ([arXiv:1805.03620](https://arxiv.org/abs/1805.03620)) —
   **VERIFIED-abstract.** Unsupervised alignment "performs much worse on morphologically rich
   languages…", and degrades across domain/algorithm mismatch. The specific claim that de–en is
   a favorable (close, high-resource) pair is **REPORTED** (not confirmed from the abstract) —
   and moot for supervised multilingual encoders, which are the proposed route.
7. **Libovický, Rosa & Fraser**, *How Language-Neutral is Multilingual BERT?*, 2019
   ([arXiv:1911.03310](https://arxiv.org/abs/1911.03310)) — **VERIFIED-abstract.**
   "mBERT representations can be split into a language-specific component and a
   language-neutral component" — the language-identity subspace grounding §1.5b. That the
   removal method is language-centroid centering is **REPORTED** (method detail not in the
   abstract).

### L-A2. Cross-lingual failure modes (respawned lane)

1. **Hubness in cross-space retrieval** — Dinu, Lazaridou & Baroni, *Improving zero-shot
   learning by mitigating the hubness problem*, ICLR 2015 workshop
   ([arXiv:1412.6568](https://arxiv.org/abs/1412.6568)) — **VERIFIED.** In mapping-based
   zero-shot retrieval "the neighbourhoods of the mapped elements are strongly polluted by
   hubs, vectors that tend to be near a high proportion of items"; their correction uses "the
   proximity distribution of potential neighbours across many mapped vectors", improving
   "in the cross-lingual, image labeling and image retrieval domains". Grounds §1.5e / §4.5i.
   Carried forward from the repo's own verified record (`PROMPT_DESIGN.md` V2): **hubness in
   high-dimensional neighbor retrieval** (Radovanović, Nanopoulos & Ivanović, JMLR 2010 —
   VERIFIED there) and **CSLS** (Conneau et al. 2018,
   [arXiv:1710.04087](https://arxiv.org/abs/1710.04087) — VERIFIED there, introduced FOR
   cross-lingual retrieval).
2. **All-but-the-Top** — Mu (& Bhat) & Viswanath, ICLR 2018
   ([arXiv:1702.01417](https://arxiv.org/abs/1702.01417)) — **VERIFIED.** "Eliminate the
   common mean vector and a few top dominating directions from the word vectors" —
   "consistently better than the original ones" on similarity/STS/classification. Grounds
   §1.4b — with the lane's caveat adopted verbatim: the evidence base is static word vectors;
   the sentence-embedder analogue is battery-validated (§4.6g), never assumed.
3. **Language bias / strong alignment** — Roy, Constant, Al-Rfou, Barua, Phillips & Yang,
   *LAReQA*, EMNLP 2020 ([arXiv:2004.05484](https://arxiv.org/abs/2004.05484)) — **VERIFIED**;
   and Reimers & Gurevych 2020 **full text VERIFIED** (ar5iv): language bias defined ("A model
   prefers one language or language pair over others") and measured — LASER −0.92, LaBSE
   −1.29 on multilingual vs monolingual pools; distilled models −0.11 ("minor, statistically
   insignificant"). LAReQA's "strong alignment" = related cross-language pairs closer than
   *unrelated same-language* pairs (precision note adopted in §1.5b — do not paraphrase it as
   "as close as same-language"). Together: **a single within-language-calibrated radius does
   not transfer across languages, and the bias size is model-dependent** — the load-bearing
   justification for §1.5b.
4. **Asymmetric matching protocol** — `intfloat/multilingual-e5-large` model card (HF) —
   **VERIFIED**: prefixes required — "this is how the model is trained, otherwise you will
   see a performance degradation"; "query:"/"passage:" for asymmetric tasks. INSTRUCTOR — Su
   et al., ACL 2023 Findings ([arXiv:2212.09741](https://arxiv.org/abs/2212.09741)) —
   **VERIFIED**: instruction/role-conditioned embedding is the standard mitigation for
   asymmetric tasks. The lane found NO canonical paper isolating *length* mismatch per se as
   the causal factor — the citable framing is "asymmetric task ⇒ role-marked embedding", which
   covers our 2–5-word phrase vs 40–80-word paragraph pairing; stated as such, no stronger.

### L-B. Embedding-based vocabulary linking and label-embedding classification (lane B)

1. **SapBERT** — Liu, Shareghi, Meng, Basaldella & Collier, NAACL 2021
   ([arXiv:2010.11784](https://arxiv.org/abs/2010.11784)) — **VERIFIED.** Entity linking as
   nearest-neighbor in embedding space against UMLS; "in the scientific domain, we achieve
   SOTA even without task-specific supervision." Precedent for embed-and-rank against a fixed
   vocabulary. Caveat: its strength rides on millions of UMLS synonym pairs — a 31-item
   vocabulary has no such supervision, so expect noisier proposals (strengthens the
   confirm stage, weakens nothing).
2. **Cross-lingual SapBERT** — Liu, Vulić, Korhonen & Collier, ACL-IJCNLP 2021
   ([arXiv:2105.14398](https://arxiv.org/abs/2105.14398)) — **VERIFIED.** XL-BEL: non-English
   mentions → English UMLS works, with documented degradation ("large gaps to English
   performance"; transfer methods recover "up to 20 Precision@1 points"). Direct precedent
   for de↔en vocabulary linking — including the expectation of a cross-lingual penalty.
3. **BioSyn** — Sung, Jeon, Lee & Kang, ACL 2020
   ([arXiv:2005.00239](https://arxiv.org/abs/2005.00239)) — **VERIFIED.** Same embed-and-rank
   paradigm with synonym marginalization; second independent precedent.
4. **BERTMap** — He, Chen, Antonyrajah & Horrocks, AAAI 2022
   ([arXiv:2112.02682](https://arxiv.org/abs/2112.02682)) — **VERIFIED.** Predicts candidate
   mappings, then "refines the mappings through extension and repair" — the propose→verify
   architecture. Nuance adopted: BERTMap's scorer is a fine-tuned cross-encoder, not raw
   cosine of independently embedded definitions — cite it for the two-stage architecture,
   not for cosine.
5. **DeViSE** — Frome et al., NeurIPS 2013
   ([proceedings](https://papers.nips.cc/paper/5204-devise-a-deep-visual-semantic-embedding-model))
   — **VERIFIED.** The founding zero-shot-via-label-embedding precedent; note the modest
   absolute hit rates on never-seen labels — nearest-label is coarse.
6. **Dataless classification** — Chang, Ratinov, Roth & Srikumar, AAAI 2008
   ([AAAI page](https://aaai.org/papers/00830-aaai08-132-importance-of-semantic-representation-dataless-classification/))
   — **VERIFIED.** Documents and labels embedded into one semantic space, nearest label wins,
   no training data ("the label name alone is often sufficient to induce classifiers";
   85.29% on 20-Newsgroups). The direct ancestor of channel G; its central lesson — the
   richness of the label's semantic representation makes or breaks the method — is the case
   for embedding full definitions (§2.1) rather than names.
7. **Yin, Hay & Roth**, EMNLP 2019 ([arXiv:1909.00161](https://arxiv.org/abs/1909.00161),
   full text via ar5iv) — **VERIFIED, and the contradiction is REAL.** Pure
   embedding-similarity label matching (Word2Vec/ESA baselines) loses to entailment-trained
   models; nearly competitive on topical labels (35.7 vs 37.9–43.8 F1) but **collapsing on
   abstract/affective labels (6.9 vs 24.7 F1 on emotion)**. Lane correction adopted: Wiki2Cat
   is NOT a baseline in this paper (it belongs to the NatCat/Wiki2Cat lineage) — the
   baselines are Word2Vec and ESA. Design consequences: geometry never judges (§2.2), the
   experiential indicators are expected geometry-weak (§3.3), NLI adjudication is the
   registered optional escalation (U10).
8. **CLIP** — Radford et al., ICML 2021 ([arXiv:2103.00020](https://arxiv.org/abs/2103.00020),
   full text) — **VERIFIED.** Label-wording sensitivity quantified: "A photo of a {label}."
   alone "improves accuracy on ImageNet by 1.3%"; prompt engineering + ensembling ≈ 5%; and
   the polysemy failure on bare class names ("crane", "boxer"). Supports definitions-over-names
   and multi-rendering anchor ensembles (U5/U9).
9. **GlossBERT** — Huang, Sun, Qiu & Huang, EMNLP-IJCNLP 2019
   ([arXiv:1908.07245](https://arxiv.org/abs/1908.07245)) — **VERIFIED.** Gloss (definition)
   incorporation is the effective WSD ingredient — again via sentence-PAIR scoring, not
   bi-encoder cosine; evidence for definitions AND for pair-scoring as the sharper judge.
10. **Ontology-matching two-stage architecture** — Euzenat & Shvaiko, *Ontology Matching*
    (Springer, 2nd ed. 2013) — **REPORTED** (existence via listings); the architecture claim
    **VERIFIED** through a current primary source
    ([arXiv:2501.11441](https://arxiv.org/html/2501.11441v1)): "Mapping prediction, where
    mapping candidates are retrieved by computing the semantic similarity… Mapping refinement,
    where candidates are either confirmed or discarded" — similarity-retrieval-then-verification
    is the standard architecture in both the classical and LLM eras. This is exactly
    "geometry proposes, evidence confirms".

### L-C. Decoy / negative-control calibration (lane C)

1. **Elias & Gygi 2007**, Nature Methods 4:207 (DOI 10.1038/nmeth1019,
   [PubMed 17327847](https://pubmed.ncbi.nlm.nih.gov/17327847/)) — **VERIFIED.**
   "Concatenated target-decoy database searches are preferable to separate target and decoy
   database searches" (the competition setup of §3.2) and the decoy-derived FP-rate estimate.
   The method's premise — incorrect matches equally likely to hit target and decoy — IS a
   property-matching requirement.
2. **Käll, Storey, MacCoss & Noble 2008**, J. Proteome Res. 7:29 (DOI 10.1021/pr700600n,
   [PubMed 18067246](https://pubmed.ncbi.nlm.nih.gov/18067246/)) — **VERIFIED.** "A decoy
   sequence database as a model of the null hypothesis"; decoy scores → q-values and posterior
   error probabilities. The decoy distribution as empirical null (§4.1).
3. **Knockoffs** — Barber & Candès 2015, Ann. Statist. 43:2055
   ([arXiv:1404.5609](https://arxiv.org/abs/1404.5609)) — **VERIFIED.** Knockoffs "mimic the
   correlation structure found within the existing variables, in a way that allows for
   accurate FDR control" — property-matching is the core construction requirement, not a
   refinement.
4. **Negative controls** — Lipsitch, Tchetgen Tchetgen & Cohen 2010, Epidemiology 21:383
   ([PubMed 20335814](https://pubmed.ncbi.nlm.nih.gov/20335814/)) — **VERIFIED.**
   U-comparability: the negative control "should ideally have the same incoming arrows as Y,
   except that A does not cause N" — same bias structure, differing only on the signal path.
5. **DUD-E + its critiques** — Mysinger, Carchia, Irwin & Shoichet 2012, J. Med. Chem. 55:6582
   ([PubMed 22716043](https://pubmed.ncbi.nlm.nih.gov/22716043/)) — **VERIFIED** (decoys
   property-matched on physicochemical descriptors, "only the most dissimilar decoys, by
   topology"); Chen et al. 2019, PLoS ONE 14:e0220113
   ([full article](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0220113))
   — **VERIFIED**: ligand-only ≈ receptor-ligand models (R²=0.98) — "the actives could be
   differentiated from the decoys based on the ligand information alone… attributed to the
   analogue and decoy bias hidden in the DUD-E dataset"; against realistic decoys (actives
   from other targets) performance collapsed to chance; Sieg, Flachsenberg & Rarey 2019,
   J. Chem. Inf. Model. 59:947 ([PubMed 30835112](https://pubmed.ncbi.nlm.nih.gov/30835112/))
   — **VERIFIED**: "bias is learned implicitly and unnoticed from standard benchmarks."
   The load-bearing failure mode: **even deliberately matched decoys can remain trivially
   separable, and the calibration is then optimistic** — grounds the §3.1 separability audit
   and the D-a-primary recommendation.
6. **Empirical null** — Efron 2004, JASA 99:96 (DOI 10.1198/016214504000000089) —
   **REPORTED** (publisher page unreachable; citation cross-confirmed): the empirical null
   "may be considerably more dispersed than the usual theoretical null" — never substitute a
   theoretical cosine null for the decoy-derived one.
7. **Distractor-class ML analogue** — Scheirer, Rocha, Sapkota & Boult 2013, IEEE TPAMI 35:1757
   ([PubMed 23682001](https://pubmed.ncbi.nlm.nih.gov/23682001/)) — **VERIFIED** (open-set
   recognition: unknown classes at test time ⇒ explicit no-match handling); Hendrycks, Mazeika
   & Dietterich 2019, ICLR ([arXiv:1812.04606](https://arxiv.org/abs/1812.04606)) —
   **VERIFIED** (auxiliary known-negatives improve detection of unseen anomalies). Note
   adopted: neither uses distractors for FDR *calibration* — the proteomics/knockoff chain is
   the calibration precedent; these are the matching-instrument analogue (and the NIL/
   abstention grounding of §2.2).
8. **Real-negative-data null** — Eklund, Nichols & Knutsson 2016, PNAS 113:7900
   ([PubMed 27357684](https://pubmed.ncbi.nlm.nih.gov/27357684/)) — **VERIFIED.**
   Resting-state data as empirical null exposed invalid parametric clusterwise inference —
   theoretical nulls fail on real data; calibrate on real negatives.

### Verdict and contradictions

**Verdict: the design is precedented as an assembly, with its role boundaries drawn where the
literature demands them.** (i) Embed-and-rank against a fixed vocabulary is an established
instrument (SapBERT/BioSyn/dataless classification), including cross-lingually with a
documented penalty (XL-BEL); (ii) propose-by-similarity → confirm-by-independent-evidence is
the standard two-stage architecture of ontology matching in both eras; (iii) target-decoy
competition with property-matched negatives is the canonical FDR calibration
(proteomics/knockoffs/negative-controls), with the decoy-bias critiques dictating the
separability audit; (iv) the cross-lingual battery is grounded in verified, quantified
language-bias measurements. **What the literature contradicts:** cosine as a final judge
(Yin et al. — hence never tier-bearing, and weakest exactly on the experiential indicators);
a shared cross-language radius (language bias is real and model-dependent); permutation
decoys as sole calibration (fluency separability ⇒ optimism); bare-name anchors (CLIP
polysemy; GlossBERT/Chang: definitions carry the signal). All four contradictions are
absorbed as design constraints (§2.2, §1.5b, §3.1, §2.1), not open wounds. **Honest gaps:**
no canonical citation isolates LENGTH mismatch per se (§ L-A2.4 — the claim is framed as
"asymmetric task ⇒ role-marked embedding" only); All-but-the-Top's benefit on sentence
embedders is assumed nowhere and battery-tested (§4.6g); Efron 2004 remains REPORTED; and no
published precedent exists for decoy-calibrated linkage of *emergent VLM concepts* to an
expert indicator framework — like the two labeled methods contributions of the prompt
design, this is a novel assembly of precedented parts and must be labeled as such wherever
reported.

---

## 6. DECISIONS FOR THE USER (instrument-facing; verbatim options; nothing chosen silently)

- **U1 — Authoritative indicator text.**
  (a) the committed English definitions in `config/legc_vocabulary.yaml`, as-is;
  (b) the German originals (to be obtained/confirmed — the translation provenance of the
  committed English texts is currently unrecorded in the repo);
  (c) both, with the §1.5a translation self-pair gate as a hard per-indicator gate.
- **U2 — Embedder route and models.**
  (i) Route G-EN (pipeline MiniLM space, English-only; gtr-t5-large stays the second
  embedder) vs (ii) Route G-ML (multilingual). If G-ML: primary from {LaBSE ·
  paraphrase-multilingual-mpnet-base-v2 · multilingual-e5-large · BGE-M3}, second-battery
  embedder from a different multilingual family; and the language-bias correction (per-pair
  radius vs per-language centering, §1.5b). Includes authorizing the model download
  (plain-transformers loader, CPU; the Q4-spaCy dependency precedent).
- **U3 — Geometry's role.**
  (a) badge-only; full empirical matrix tested (BH family unchanged);
  (b) proposer-with-pruning: registered pruned matrix, battery-certified miss rate, full-matrix
  sensitivity arm retained.
- **U4 — Decoy set.** Construction mix from {D-a other-framework definitions · D-b
  scaffold-preserving content permutation · D-c out-of-domain}, and decoy:target ratio
  {1:1 · 2:1 · 4:1}. (Literature-informed recommendation stated in §3.1: D-a primary, D-b
  scaffold-null arm, both published as an error bracket; ≥2:1; separability audit mandatory
  either way.)
- **U5 — Definition segmentation.**
  (a) whole-definition anchors only;
  (b) whole definition + deterministic parser-extracted sub-spans of the registered definition
  text as auxiliary anchors (mechanical segmentation of registered text, no authored terms).
  Risk stated plainly: (b) edges toward the retired curated-term design; segmenting registered
  text is not term synthesis, but the ruling-adjacency is yours to judge.
- **U6 — Thresholds and margins.** G+ construction (global FLR bar vs per-indicator decoy
  quantile; quantile 95th vs 99th); δ_lang; second-embedder survival floor; δ_prune —
  port the ablation's 5%/10% pattern or set new values; each requires its one-line rationale
  at registration.
- **U7 — The 13 quantitatively-unclassifiable indicators.** Compute/publish G for them as a
  second language-side line (labelled "no quantitative target, no validation"), or exclude
  them from channel G entirely. Interacts with CONCEPT_DERIVATION §16 Q6.
- **U8 — Atom scope.** Include atoms via `via-concept` transitive badges (derived, never
  independent), or restrict channel G to concepts.
- **U9 — Expert Begriffe (if the Rodewald list arrives).**
  (a) join as additional per-indicator anchors (multi-anchor indicators; requires G-ML);
  (b) separate concordance analysis only (the use promised in `RODEWALD_TERM_REQUEST_DRAFT.md`);
  (c) both.
- **U10 — NLI/cross-encoder adjudication escalation (§2.2).**
  (a) none — cosine + decoy calibration only;
  (b) registered NLI pass over borderline G links as a sharper descriptive badge (never
  tier-bearing; re-introduces a learned model into the channel, model choice to be registered).

---

## 7. What this proposal does NOT change

Discovery (stages 1–2) and every upstream input; the canonical clustering; the 31-indicator
vocabulary and the named-never-coded rule; C1/C2/C0 tier semantics and both registered
empirical channels; the campaign's consensus embedder (an ablation-battery matter); the
no-stale-results and badge-never-delete disciplines. Decoys are instrumentation, never
vocabulary. Execution of anything above requires the user's explicit go, a registered amendment
to `LEGC_DESIGN.md`, and the §4.6 battery marker.

---

## 8. DECISIONS RESOLVED (user, interactive, 2026-08-07 evening)

- **U1: (a) the committed English definitions, as-is, are authoritative.** The unrecorded
  translation provenance is thereby an ACCEPTED, stated limitation (not a blocker); if the
  German originals are later confirmed, the U1(c) self-pair gate can be run as a
  robustness check without changing the registration.
- **U2: Route G-ML, primary = multilingual-e5-large** (download authorized), second-battery
  embedder from a different multilingual family, per-language-pair radius calibration.
  Multilingual route retained despite English authority — it enables U9 multi-anchor use.
- **U3: badge-only.** Full empirical matrix tested; geometry never prunes, never tier-bears.
- **U4: decoy bracket D-a (other-framework, conservative) + D-b (scaffold-permutation,
  optimistic), ratio ≥2:1, separability audit mandatory.**
- **U5: whole-definition anchors only.** No sub-span segmentation (ruling-adjacency judged
  by the user: too close to the retired curated-term design).
- **U6: per-indicator 95th decoy-quantile G+ bar; margins ported from the ablation
  (5% equivalence / 10% superiority), one-line rationale each at registration.**
- **U7: geometry published for the 13 quantitatively-unclassifiable indicators as a second
  language-side line, hard-labelled "no quantitative target, no validation".**
- **U8: atoms receive via-concept transitive badges, always marked derived, never
  independently tested.**
- **U9: if the Rodewald Begriffe arrive — both uses:** additional per-indicator anchors AND
  the promised concordance analysis.
- **U10: no NLI escalation.** Cosine + decoy calibration only; borderline stays G0.
