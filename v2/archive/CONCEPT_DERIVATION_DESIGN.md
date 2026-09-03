> **ARCHIVED 2026-09-02** — superseded; kept for the record, NOT a live document. Current state: [`v2/README.md`](../README.md) · decisions: [`v2/DECISIONS.md`](../DECISIONS.md) · results: [`v2/RESULTS.md`](../RESULTS.md).

# Concept derivation — v2 design (PRE-REGISTRATION, **v1.1 — amended per consolidated adversarial review**, 2026-08-05, run `wf_f13863d1-b12`)

**Amendment log (v1.0 → v1.1).** This revision applies the consolidated three-lens adversarial
review in full: wrong-science fixes S1–S21 (R sizing decoupled into a 2.5 km design cell / 5 km
estimator block with T ≈ 2,000; unit-level coverage estimand; R_fit/R_test split; three pinned
block objects with the concept-field variogram rule deleted; within-block partial correlation +
matching null; TOST-gated negative tiers + `inconclusive`; power-normalized granularity;
parametric-bootstrap CIs; GPD tail p-values; density-stratified estimand naming; C excluded from
primary joint statistics; τ as a certified quantile; residual-detection power; 0.5× sensitivity
direction; rank-standardized consensus; per-family coverage primary; held-out-stratum run rule;
pinned-config multiplicity contract; registered power formula; split-half ceilings + ratio CIs;
split/merge tier), ruling-integrity fixes R1–R10 (stage-A-only primary dictionary; verbatim
prompt + corrected STOP-list account; incidence-mass gloss; instrument-conditioned exhaustiveness
language with clause 5 unconditional; shared-processing-pipeline limitation (d); clause-4 gating
of the honest-alternative template; mass-weighted run rule co-primary; registered Molmo audit
prompt; error-controlled third-leg badge; rater×source-family split), build fixes B1–B8 (content-
gate join + p0.4b ordering; `caption_archetypes.py` R/P path; minimal-prompt cache namespace;
sparse co-association design; fitting-corpus registration + re-costed envelope; stage-[10] model
registry precondition; ~380k caption volume and ~24–40 GPU-h band; feasibility-arithmetic
precondition), minors m1–m12, corrected reviewer claims W1–W5 (applied with the corrected
reasoning), and conflict resolutions C1–C7 (which override individual reviewer edits, incl. the
registered block ladder 2.5/5/7.5/10 km and the binding order p0.4b → B8 → Q1/Q2 → freeze R/P →
stage [10]). The load-bearing architecture (two-sided sparse dictionaries, §6 matcher reuse,
coverage-not-completeness, family separation, R as prerequisite) is confirmed and unchanged.

**What this is.** The complete, buildable framework for deriving concepts from the two v2
evidence sources — **(A) VLM captions** and **(B) patch/CLS embeddings** — plus the **joint
layer** that measures how much of each side the other side explains, and the **exhaustiveness
measurement** that says what fraction of the corpus the resulting inventory covers.

**This document lands BEFORE its data.** No v2 caption exists (stage [10] of
`graph_pipeline/_run_vlm_v2.sh` is gated on `PHASE4_GO.ok` + `QC_APPROVED.ok` + the
`VLM_REFRESH_PLAN.md` §5 pilot + explicit user OK) and no v2 SAE fit exists. Every threshold,
corpus, tier rule, estimator and battery gate below is therefore **registered now**, and any
later change is an entry in `v2/PREREG_AMENDMENTS.md` stating which v2 outcomes had been seen.
The commit that freezes this file is the registration event.

**What this document does NOT do.** It does not redesign the SAE (`v2/design_sae_crossmodel.md`
as amended by `v2/LEGC_DESIGN.md` v1.1-FINAL is binding and is *composed with*, not restated);
it does not touch the canonical clustering; it does not change the VLM roster, the QC contract,
or the 31-indicator vocabulary.

---

## 0. Binding rulings, restated as design constraints

| Ruling | Where it bites in this design |
|---|---|
| Concepts EMERGE; indicator classification happens AFTER THE FACT | §4 and §5 are language-supervision-free and indicator-free; §9 is the only place the 31 indicators appear |
| No synthesized seed vocabulary anywhere, including scaffolding | §4.1 extracts units from text that already exists; no term list is ever authored. The three residual scaffolding surfaces (the caption prompt's content categories, the lens stoplist, the STOP list) are named, measured and mitigated in §4.7 — not waved through |
| Only admissible target vocabulary = the 31 Rodewald indicators, named never coded | §9 |
| Geodata/GIS never inside discovery | geodata appears only as §9 supervision targets and §11 nuisance covariates, never as an input to §4/§5/§6 |
| A stable concept with no indicator home is a FINDING ABOUT THE VOCABULARY | §9.4 — C0-tested, both sides, with its own exemplar deliverable |
| Counts of concepts/terms are never quoted as measurements | §7.6 — the headline exhaustiveness number is a **mass** (coverage / unseen mass), never a richness count. Richness estimators appear only inside the estimator table, labelled lower bounds, never in a sentence of the form "there are N concepts" |
| Continuum language: mixture components, never types | §4.3 chooses a **sparse-dictionary** decomposition on the caption side precisely so both sides are mixture components; the discrete clustering arm exists only as a comparator (§4.4) and is reported as such |
| VLM roster LOCKED: gemma-4-12B-it + Qwen3.5-9B (independent families) + Molmo2-O-7B (tiebreak/pointing); cross-family consensus is the hallucination defense | §4.5 — the family-separated pipeline; Molmo2 is one-directional (§4.6) |
| Rigor house-style (planted-truth batteries, spatial-block nulls, FDR + effect floors, dedup-collapsed corpora, badge-never-delete, power failures are never findings, no arbitrary K) | §7, §8, §10, §11 throughout |

---

## 1. The object model

Five objects, with fixed identity rules. Getting these separate is what makes the joint layer
and the coverage arithmetic meaningful.

| Object | Definition | Identity rule |
|---|---|---|
| **unit** | one extracted linguistic unit from one caption — an NP unit (`steep grassy slope`), an attribute predicate (`road is unpaved`), or a relational unit (`vines on terraces`) | `unit_id` = hash(normalized surface form); carries `gid`, `model`, `unit_source ∈ {stage_a, stage_b}`, `sentence_idx`, `region_box` (stage-B only) |
| **concept** | a component of the **lexical dictionary** — a direction in unit-embedding space with unit-level sparse codes (§4.3) | cited by `concept_id` + exemplar units + exemplar images; a **label never becomes identity** (the Plate-I axis-number rule) |
| **atom** | an SAE feature per `design_sae_crossmodel.md` §3–§6 | cited by atom ID + exemplars; unchanged |
| **joint pair** | a (concept, atom) edge surviving §6 matching | `pair_id`; carries both parents' tiers |
| **indicator** | one of the 31 Rodewald indicators, by name | never coded in reporting; `id` is a machine join key only |

Two words this design refuses to use interchangeably: **inventory** (the set of concepts/atoms
we hold) and **coverage** (the share of the corpus that inventory describes). Every
exhaustiveness claim in §7 is about coverage. No claim in this document is about having found
all the concepts — no method reviewed supports that claim (§7.1).

---

## 2. Corpora — registered, pinned once

All corpora are **dedup-collapsed** (one frame per phash scene group — the master parquet's
`is_duplicate_coord` is uselessly all-True and must never be used for this), **content-gated**
(`landscape_score` primary cut), and joined by **`image_uid`** only (the v1 rowmap is FORBIDDEN
on v2 rows; the v2 rowmap is `outputs_v2_7b/cross_variant_alignment.parquet`).

| Symbol | Definition | Used for | Registered size |
|---|---|---|---|
| **S** | SAE matching corpus (`design_sae_crossmodel.md` §6.1): fixed, seeded, spatially-stratified, twin-masked, identical `image_uid` set per backbone | cross-backbone atom matching only | ≈1M |
| **X** | classification corpus (`LEGC_DESIGN.md` §3.0): dedup-collapsed, content-gated, `mapillary_expansion` EXCLUDED, restricted to **corpus ∖ S** | atom→indicator stats; the population all coverage statements are about | pinned at build |
| **R** | **NEW — caption stratum R**: seeded **random** sample drawn from **X** on the fixed **2.5 km LV95 design-cell grid** (§7.2 object (a)), stratified by biogeoregion × frame-density stratum, split **R_fit / R_test by cells at design time** (§2.1), captioned by BOTH families | the *only* corpus on which corpus-level prevalence and exhaustiveness are estimable (§7) | **≈6,000 design cells (2.5 km) × 10 frames = 60,000 frames; estimator unit = 5 km blocks, T ≈ 2,000** (§2.1) |
| **P** | **NEW — prompt-ablation arm**: subsample of R re-captioned under the minimal prompt (§4.7) | prompt-frame sensitivity | 4,000 frames × 2 models |
| **C** | constructed caption set: the five `build_archetype_samples.py` kinds (MCCA/ICA poles ×2, communities, AA archetypes, modes) | concept discovery *material* and atom naming; **inadmissible for prevalence or coverage** | per `_run_vlm_v2.sh` [10] |
| **B** | stage-B region-caption set (`stage_b_set`) with cached per-gid tokens | region grounding (§6.4) | per `_run_vlm_v2.sh` [11] |
| **J** | joint corpus = (images with both-family captions) ∩ (SAE-scored) ∩ **X** = (R ∪ P ∪ (C ∖ S)) ∩ X | §6 joint matching | measured |

### 2.1 Why stratum R is non-negotiable, and how it is sized

The existing caption set **C** is built from constructed extremes and community/archetype
anchors. It is a *deliberately* biased sample — that is what makes it good discovery material
and what makes it useless for coverage arithmetic. Every estimator in §7 assumes the sampling
unit is drawn by a known design; on C the design is "the top band of a fitted axis", and a
saturation curve computed there measures the axis fit, not the corpus.

Without R, the honest strongest statement available is *"the inventory covers X% of the
constructed sample"* — which no reader will read correctly. **R is therefore a hard
prerequisite for requirement 4 (exhaustiveness as measurement).**

**Sizing (registered — amended S1/S4).** Draft 1 registered T = 6,000 5-km blocks, which is
geometrically impossible: Switzerland is 41,285 km², so interior 5-km cells cap out near 1,650
(+ partials), and the measured non-`mapillary_expansion` count is **2,161**. Two distinct
spatial objects are therefore decoupled:

- **Design cell (the unit R is drawn on)** = the fixed **2.5 km LV95 grid** (§7.2 object (a)),
  pinned now, concept-independent; ~7,900 cells carry non-expansion frames. **≈6,000 design
  cells × 10 frames = 60,000 frames** — the caption budget is unchanged.
- **Estimator block (the incidence unit for all §7 estimators)** = the fixed **5 km LV95 grid**
  (§7.2 object (b)), **T ≈ 2,000** (measured 2,161). T is set by geography and cannot be raised
  by sampling more frames.

The draft-1 claim that at this T the Ĉ_T standard error "is dominated by Q₁/U rather than by
Q₂ sparsity" is **not re-assertable a priori at T ≈ 2,000 and is dropped**; realized precision
is settled by the B8 feasibility arithmetic (below) plus §10 B1 certification at matched T, and
the registered CI method (§7.3) is the reported uncertainty. All run-rule numbers are restated
at this T: **base = first 400 blocks (20%); run = 3 successive batches of 100 blocks**; 2,000
blocks support at most **16 batches of 100** after the base — the draft-1 "≥20 batches of 300
blocks" is deleted as unreachable. 10 frames/cell bounds within-cell concept-detection failure
AND — upgraded from a "design diagnostic" (S10) — the within-cell replicates are used to
**estimate per-concept detection probability**, whose coefficient of variation feeds the §7.3
heterogeneity treatment.

**R_fit / R_test split (registered — S3; the single irreversible fix).** R is split **by design
cells at draw time**, seeded, with a one-cell spatial buffer (the bidirectional-model
spatial-block-split precedent): **R_fit ≈ 70%** of cells — dictionary fitting, cross-family
matching, tier assignment; **R_test ≈ 30%** — ALL §6 joint statistics, §7 coverage estimation,
and §9 classification. If R_test CI widths prove unusable, the registered fallback is
**block-level cross-fitting** (K folds over cells, held-out statistics pooled) — an amendment,
never a silent switch. This split cannot be retrofitted after the campaign.

**Held-out-stratum support (registered — S17).** The draw is stratified by biogeoregion ×
frame-density stratum so that entire strata can be withheld from the accumulation base and
re-entered (§7.5 held-out-stratum arm). This is a property of R's *design* — a further reason R
is caption-campaign scope.

**R is never QC-filtered.** QC flags (`qc_flag`, artifact field) are recorded as covariates and
drive a sensitivity arm (§11.2). Filtering R would bias exactly the quantity it exists to
estimate. This is the `communities are badged, never filtered` contract extended to the random
stratum; QC **exclusion** remains confined to constructed-extreme kinds (C), unchanged.

**Build (amended B1/B2/B3/B8/C6):** R and P are emitted by extending
`build_archetype_samples.py` with two new kinds, `random_block` and `prompt_ablation`,
**appended into `archetype_samples.parquet`** — the file stage [10] actually consumes
(`caption_archetypes.py` hardcodes `SAMPLES = OUT7/archetype_samples.parquet` and captions only
`caption_set` rows), so the artifacts
`outputs_v2_7b/samples/caption_stratum_R.parquet` and
`outputs_v2_7b/samples/caption_prompt_ablation.parquet` are **derived views** of it
(columns `image_uid, global_index, block_id, cell_id, split, stratum, kind, qc_flag,
landscape_score`). The P kind carries a per-kind prompt switch and a separate cache namespace
(`image_captions_<model>_minimal.json`) — the gid-keyed cache cannot hold a framed and a
minimal caption for the same gid (§12.1).

**Correction (B1): the list files are NOT producible today.** `outputs_v2_7b/content_gate/`
does not yet exist (`_run_wsf_v2.sh` phase-0 §0.4b defers the content gate), and
`landscape_score` is **not a manifest column** — it lives in the gate parquet keyed by
`row_key = image_uid`, so the R builder performs that join explicitly. The binding order is
registered (C6): **WSF p0.4b content gate → B8 feasibility arithmetic → Q1/Q2 answered
(R sizing, R_fit/R_test split, design cell) → R/P frozen → stage [10]**.

**B8 feasibility arithmetic (registered precondition — computable as soon as the content gate
lands, and REQUIRED before Q1 is answered):** (i) qualifying municipalities for §9.1 route A
(≥30 municipalities with ≥5 captioned R frames each) under the proposed draw; (ii) the realized
frames-per-block distribution; (iii) R's realized reach into rare landscape strata. If route A
is unpowered by construction, R's design changes NOW — it cannot change later.

---

## 3. Architecture in one picture

```
             CAPTIONS (per VLM family, kept separate)          EMBEDDINGS
   ┌───────────────────────────────────────────┐        ┌──────────────────────┐
   │ stage-A + stage-B captions, gemma  |  qwen│        │ CLS / patch tokens    │
   │            §4.1 unit extraction (per model)│        │ §5  SAE (LEGC/§SAE)   │
   │            §4.2 unit embedding (2 reps)    │        │   atoms, seed-stable, │
   │            §4.3 lexical dictionary PER FAM │        │   cross-backbone T1/T2│
   │            §4.4 comparator clustering arm  │        │                       │
   │            §4.5 cross-FAMILY match  ───────┼── L1 / L2 / L3 tiers           │
   └───────────────────────────────────────────┘        └──────────────────────┘
                          │                                        │
                          └───────────► §6 JOINT LAYER ◄───────────┘
                        concept×atom matching on J (SAE §6 machinery verbatim)
                        + §6.4 region-level co-localization on B
                                        │
              ┌─────────────────────────┼─────────────────────────┐
        JOINT pairs            VISUAL-ONLY atoms          CAPTION-ONLY concepts
     (both modalities)      (unnamed visual structure)  (distributed / ungrounded)
                                        │
                          §7 EXHAUSTIVENESS  ·  §9 indicator classification
```

The two sides are **discovery-independent in the stage-A path only** (amended R1): the SAE
never sees language, and the PRIMARY lexical dictionary — fit on **stage-A units only** (§4.3)
— never sees embeddings. Stage-B region captions, by contrast, describe regions the embedding
representation itself SELECTED (`stage_b_patch.py`'s `_saliency()` ranks regions by fitted-axis
projections + attention + energy, top-12 kept), so stage-B units carry embedding-side selection
and a §6 JOINT edge for a stage-B-derived concept would be partly selection-induced. This
registered circularity replaces draft 1's false "they meet exactly once" sentence: stage-B
units enter **only** §6.4 grounding and the §7.4 residual audit, and every joint-match
statistic is split by `unit_source` with **stage-A-only as the quotable number**. The stage-A
dictionary and the SAE meet in §6 by *behaviour on a shared corpus* — the same epistemics as
the cross-backbone matcher, which is why §6 can reuse that machinery verbatim.

---

## 4. SIDE A — captions → concept inventory

### 4.1 Unit extraction (`interrogation/units.py`)

**Input.** `image_captions_<model>.json` (`{gid: {caption, detail:{sharpness_varlap}, ...}}`)
and `region_captions_<model>.json` (`{gid: {regions:[{box, signals, agreement, dominant_axis,
caption}]}}`), filtered to `caption_status == good`. Captions from **C, R, P, B** all enter;
`unit_source` and `stratum` are carried on every unit so §7's estimators can restrict to R.

**Extraction contract (deterministic, seeded, versioned).** From each caption sentence:

1. **NP units** — maximal noun chunk, reduced to `(premodifiers*, head)`; determiners,
   quantifiers and numerals dropped; head lemmatized; premodifier order preserved.
2. **Attribute predicates** — `(subject head, copula complement)` and `(head, adjectival
   participle)`: `the road is unpaved` → `road :: unpaved`.
3. **Relational units** — `(head, preposition, object head)` where the PP attaches to a noun:
   `vines on terraces` → `vines :: on :: terraces`.
4. **Negation and hedging are units' attributes, not silent drops** — `no visible buildings`
   emits `buildings` with `polarity=neg`; `appears to be` sets `hedged=true`. Negated units are
   **excluded from mention indicators** but retained in the corpus (a concept whose mentions are
   mostly negated is a diagnostic, not a discovery).

**Instrument.** spaCy 3.x with a pinned model (`en_core_web_lg`), version + model hash recorded
in the run meta. spaCy is not currently installed in `baukultur_vpr`; installing it is a
registered dependency decision (D-A1, §14) with a stated fallback (§16 Q4). The extractor is
otherwise pure-python, CPU, and produces byte-identical output for a given (spaCy version,
model hash, input) triple — asserted by `units.py --selftest`.

**Extraction is itself an instrument and is certified**, two ways:
- **planted-unit battery** (§10 B1): templated captions with known unit inventories → recall,
  precision, and head-attachment accuracy per unit type, against registered floors
  (recall ≥ 0.90, precision ≥ 0.90 on NP units; ≥ 0.80 on relational units).
- **LLM audit sample** (`units.py audit`): 500 real captions parsed independently by
  Molmo2-O-7B under a structured extraction prompt, **registered verbatim now and
  category-free** (amended R8 — an unregistered prompt would carry its own mini elicitation
  frame): `"List every noun phrase, every attribute statement, and every prepositional
  relation that appears in the following text. Output one item per line in the form
  (type; head; modifiers or complement). Use only words that occur in the text. Do not add,
  interpret, group, or categorize anything."` Per-unit agreement reported. This is an *audit*,
  never a fallback path — a disagreement rate above the registered alarm (>25%) halts and is
  investigated, it does not silently switch instruments.

**Normalization.** lowercase; lemmatize head and modifiers; British/American spelling
normalized by a rule table derived from the corpus itself (pairs differing by a registered
orthographic rule set, not by a curated synonym list). The rare-unit fitting cut is amended
(S2/m5): units below the frequency floor are retained in the corpus but excluded from
dictionary *fitting* (they enter the residual pool of §7.4 and can only be recovered by the
residual re-clustering, never dropped silently), with three registered constraints on the cut's
scope: (i) the cut is applied **per stratum**, `< 5` occurrences within the stratum — a
corpus-wide cut would let a unit occurring 6× entirely inside C become a concept with zero R
incidence (a structural zero inflating S_obs) while a unit occurring 4× entirely in R is
excluded; (ii) the cut is **never applied to the §7 coverage universe** — `Ĉ_T^unit` (§7.3) is
computed over ALL extracted unit types; (iii) per-statistic universes are registered explicitly
in §7.3, and a unit type must have **≥1 R incidence** to enter the coverage estimators.

**Artifacts.** `outputs_v2_7b/interrogation/concepts/units_<model>.parquet`
(`unit_id, gid, image_uid, model, unit_source, stratum, sentence_idx, kind, head, modifiers,
relation, polarity, hedged, surface, region_box`), plus `unit_vocab_<model>.parquet`
(`unit_id, surface, n_occurrences, n_images, n_blocks`).

### 4.2 Unit representation — two arms, deliberately

A single sentence embedder imports its own training-data priors into a step that is supposed to
be corpus-driven. Two representations are fitted; a concept stable across both carries a badge.

- **Arm E (primary): MiniLM.** `sentence-transformers/all-MiniLM-L6-v2` (already on disk,
  loaded through plain `transformers` AutoModel, mean-pooled, L2-normed, CPU, deterministic) —
  the exact loader proven in the v1 `pole_terms.py` run.
- **Arm D (independence check): corpus-internal distributional.** PPMI over unit×context
  co-occurrence (context = co-occurring units in the same caption), truncated-SVD to 256-D,
  L2-normed, **fit strictly within family** (amended R5 — a pooled arm-D fit would itself be a
  shared processing surface). Uses **no external model at all** — it cannot import an outside
  prior, so agreement between arms E and D is evidence that a concept is in the corpus rather
  than in MiniLM. The E-vs-D agreement badge is a **mandatory column** of
  `concepts_tier.parquet` and mandatory in every L1 table; arm-D-unstable concepts are badged
  **`arm-fragile`**, reported separately, and enter §9 only with that badge attached.

If arm E fails the §10 B1 paraphrase-merge floor (planted paraphrase families recovered at
MCC ≥ 0.70), escalation to a stronger cached/downloaded embedder is an amendment, not a silent
swap (§16 Q5).

### 4.3 The lexical dictionary — primary decomposition (`interrogation/lexicon.py`)

**Method: TopK sparse dictionary over unit embeddings**, i.e. the *same* estimator as the
visual side, applied to a different matrix. `z = TopK(W_e(u − b_pre), k)`, unit-norm decoder
columns, MSE, seeded. Reasons, in order of weight:

1. **Continuum-compatible by construction.** A concept is a mixture component with a
   continuous per-unit code — exactly the registered reporting language. A hard partition of
   units would license "type" readings the project has ruled out.
2. **Symmetry buys the joint layer for free.** Both sides emit `[rows × dict]` sparse
   activation matrices, so §6 matching, its spatial-block null, FDR machinery, seed ceiling,
   and frequency-decile MDE stratification apply **verbatim** — no second statistical apparatus
   to certify.
3. **Granularity without a K.** Matryoshka nested prefixes give coarse→fine reading (§8);
   the archetype-K lesson applies unchanged — dict size is a dial.
4. **Seed stability is the same measurement on both sides**, so tier semantics (§4.5) mirror
   T1/T2/T3 exactly.

**Registered grid.** dict ∈ {1024, 4096}; k ∈ {2, 4}; seeds ∈ {0,1,2}; representation arms
{E, D}; Matryoshka prefixes m ∈ {256, 1024, dict} on by default. k is small because a short
unit expresses one or two concepts; k is matched absolutely across families (the `LEGC_DESIGN`
§C.2 argument carries: k is a property of the *unit*, not of the embedder). One **pinned
classification config** per family is pre-stated before any real fit (default dict 4096 / k 4 /
seed 0 / arm E) — never the whole grid, per `LEGC_DESIGN.md` §3.0/D12.

**Fitting corpus (amended R1/B5).** **Stage-A units ONLY** — the primary registered dictionary.
Stage-B units are embedding-selected (§3) and are confined to §6.4 grounding and the §7.4
residual audit; the draft-1 stage-A+B union fit is demoted to a **labelled sensitivity fit**
(inverting draft 1, which had stage-A-only as the sensitivity). Units are dedup-collapsed at
the scene-group level (unit rows inherit their frame's scene group; twins would inflate a
concept's frequency exactly as they inflate feature frequency on the visual side), and
`unit_source` is a recorded covariate. **The fit's input representation is registered** (B5 —
it changes the estimand, so it cannot be an implementation detail): the fit consumes the
**unique-unit vocabulary with frequency weights**, not the few-M unit-instance stream (an
instance-level fit at 384-D × 4096 dict × several epochs is hours *per* fit and was the source
of the draft-1 envelope error, §12.3); an instance-level subsample fit (à la
`interrogation/sae.py --sample`) is the registered alternative and would be an amendment.

**Fit-side reporting.** dead-atom rate (gate <5%), FVU on a **spatial-block held-out** unit
split (i.i.d. held-out units leak through repeated surface forms and near-duplicate scenes),
absorption/splitting *measured* (parent⊃child probe from B1), and the cross-seed Hungarian
stability that feeds §4.5.

**Per-image concept indicators** (the objects the joint layer consumes). For image `i`,
concept `c`, family `f`:
- intensity `a_ic^f = max over units u in image i's family-f captions of z_uc` — **max is
  primary**; `sum` is secondary and is reported alongside because it correlates with caption
  length, a nuisance (§11.1). **Max is itself still length-dependent** (a max over N draws
  grows with N — m8), so the caption-length-decile panel is a **gate**, not a nuisance entry:
  a concept whose intensity field is not stable across length deciles does not enter §6/§9
  unbadged.
- binary mention `m_ic^f = 1[a_ic^f ≥ τ_assign]`. **τ_assign is amended (S12)** — it moves
  stopping-rule clause 3, so it cannot be a free parameter: τ is registered as a **quantile of
  the real fitted code distribution** whose battery-certified unit→concept assignment precision
  **at matched sparsity** is ≥ 0.95, and the certification gates on the
  **precision-vs-frequency-decile curve**, never the pooled number (a single pooled-calibrated
  global τ over a Zipf-distributed unit set collapses exactly in the tail, where the residual
  question lives). One τ rule, applied globally; per-decile precision published.
- negated and `caption_status != good` units never contribute.

**Artifacts.** `concepts/lexicon_<model>_<arm>_m<dict>_k<k>_seed<s>/{atoms.npy, codes.npz,
summary.json, ckpt.pt}` (checkpoint/resume mandatory, per the `LEGC_DESIGN.md` §10 amendment),
`concepts/concept_mentions_<model>.npz` (CSR `[N_J × dict]`).

### 4.4 Comparator arm — stability-selected clustering (reported, never primary)

A discrete "paraphrase family" reading is easier to audit and is the field-standard object, so
it is built as a comparator: HDBSCAN over unit embeddings across `n_boot = 50` seeded
80%-subsamples → a **sparse, kNN-restricted unit×unit co-association** matrix → stability-
selected clusters at a registered co-association threshold. **The construction is NEW code,
specified here rather than claimed as reuse (amended B4):** co-association counts are
accumulated ONLY over each unit's k = 64 nearest neighbours in the arm-E embedding (CSR,
symmetrized) — a dense unit×unit matrix over 10⁵–10⁶ unit types would be ≥10¹⁰ entries and
violates the no-N×N rule, and neither existing primitive builds this object
(`bidirectional_model/ensemble.py`'s `coassociation_matrix` is a B×B within-batch torch
kernel; `rigor.co_association_stability` is a per-ref-cluster metric sampled to ≤2,000 per
cluster). Pairs outside the kNN graph are treated as co-association 0 by construction, and
this truncation is stated wherever the comparator is reported. Reported: cluster↔concept AMI, and the fraction of dictionary
concepts with a co-association cluster partner. **Its role is agreement measurement and
residual re-discovery (§7.4), never tier assignment.**

### 4.5 Cross-family consensus — the hallucination defense (requirement 2)

**The pipeline is family-separated end to end**: `units_gemma` ⊥ `units_qwen`; the two
dictionaries are fit independently, on independently extracted units, with no shared
vocabulary, no shared initialization and no pooling. The two families only ever meet through
their behaviour on the **same images**.

**Matching** (SAE §6 machinery, applied with the amended statistics below):
- shared corpus = the **R_fit** rows of `J` (both families captioned the same frames by
  construction; matching and tiering are selection steps and therefore live on R_fit — S3);
- activation matrices `A_f ∈ R^{rows×dict}` from §4.3, **rank/copula-standardized on the
  nonzero support with explicit zero handling** (amended S15 — z-standardizing a zero-inflated
  TopK code with k = 2–4 makes the z-scale a function of prevalence, and any downstream `min`
  then penalizes exactly the prevalence-mismatched pairs the tier is about);
- `C = corr(A_gemma, A_qwen)` as a dict×dict sparse matmul (≤4k² — the no-N×N rule concerns
  row space), computed on **inference-block-demeaned columns** (within-block partial
  correlation, §7.2 object (b)) as the primary statistic — "both families track Mittelland-ness"
  is geographic co-location, not evidence that they name the same concept (S5/C2/W3);
- **mutual-best-match first**, then sparse LAP restricted to top-64 candidate edges; the
  mutual-best tier reported separately so LAP cannot manufacture matches;
- **null (amended S5/C2)**: primary = **within-block row permutation** of one matrix (blocks =
  §7.2 object (b); identical to the B2 battery null by construction) → per-concept null
  max-corr → FDR q<0.01 via `rigor.benjamini_hochberg`. The spatial-block row shuffle is
  retained as the registered **secondary**, explicitly labelled "tests geographic co-location"
  — it is statistically valid (the project's standing precedent), but its estimand is too weak
  to support a shared-concept claim on a Switzerland-sized corpus (W3: an estimand defect, not
  a validity defect). Tail p-values via **`rigor.gpd_tail_pvalue`** with its tail-fit
  diagnostics for the head of the ranking; the empirical null covers the body with
  `rigor.pvalue_floor` reported (S9/W2 — a resolution fix, not an FDR-violation fix: BH stays
  valid with a p-value floor, but the floor-tied mass is coarse);
- **ceilings (amended S20)**: (i) within-family across-seed matching under the identical
  protocol; (ii) **within-family split-half-by-images** — fit gemma independently on two
  disjoint block-halves of R_fit and match across — the honest denominator, since it includes
  data (not only seed) stochasticity; (iii) the free **same-family cross-prompt** ceiling from
  arm P. The cross-family matched fraction is always reported relative to these ceilings, with
  a **blocked-bootstrap CI on the ratio**, noting that `min` over noisy ceiling estimators is
  biased low (⇒ the ratio biased high) — a consistently-chosen CI bound is used, never the
  point estimate alone;
- **frequency-decile stratification with an MDE floor**: a rare concept that fails to match is
  *underpowered*, not model-specific.

**Registered tiers (mirroring T1/T2/T3):**

| Tier | Definition | Status |
|---|---|---|
| **L1 consensus concept** | seed-stable in BOTH families AND matched gemma↔qwen above the registered within-block null at adequate power | the concept inventory of record; the only tier that enters headline coverage or indicator classification |
| **L1-split/merge** *(new — S21)* | seed-stable in both families, no bijective partner, but FDR-passing **many-to-many** edges whose union reconstructs the concept above a registered floor (one gemma concept ↔ several qwen concepts or vice versa) | granularity mismatch, NOT hallucination — a bijective matcher must not convert split/merge into an L2 verdict; matched **mass** and split/merge multiplicities are reported alongside the bijection, and cross-rung (Matryoshka) matching is admissible for this tier's assignment |
| **L2 family-specific** | seed-stable in one family, no cross-family partner (bijective or split/merge) at adequate power | **quarantined and reported** — model style or hallucination residue until shown otherwise |
| **L2-underpowered** | no partner, power prerequisite failed | power appendix; never counted as L2 evidence (the `LEGC_DESIGN.md` D9 separation, carried over) |
| **L3** | not seed-stable within its own family | excluded from all claims |

**An L1 concept's identity is the matched pair.** Its consensus intensity is
`a_ic = min(r(a_ic^gemma), r(a_ic^qwen))` over **rank/copula-standardized** per-family
intensities (nonzero support, explicit zero handling — amended S15; plain z on zero-inflated
TopK codes is frequency-biased and would propagate into every §6/§9 statistic), keeping the
min-consensus convention of `pole_terms.py`'s cross-VLM min-z. A **symmetric alternative**
(mean of rank-standardized intensities) is reported alongside, and the pair's
**|log prevalence ratio|** enters the §11.1 nuisance panel.

**What cross-family consensus does and does not control.** It controls model-specific
hallucination and model-specific style. It does **not** control (a) the shared prompt frame,
(b) shared web-scale pretraining priors, (c) the shared stimulus, or — amended R5 — **(d) the
shared processing pipeline**: one spaCy extractor, one normalization rule set, one per-stratum
frequency cut, and one MiniLM space (pinned arm E) are applied to BOTH families, so a
MiniLM-induced merge replicates in both dictionaries and passes L1 consensus. Those are
attacked separately: (a) by the prompt-ablation arm P (§4.7), (b) by representation arm D and
by the language-free SAE side (§6), (c) by region-level co-localization (§6.4), and (d) by
**arm D fit strictly within family** (§4.2) as the named attack — with the E-vs-D agreement
badge mandatory in every L1 table, `arm-fragile` concepts reported separately — plus a
registered **shared-extractor sensitivity**: cross-family matching re-run under a different
normalization (head-only units). This limitation is stated in every deliverable that reports
L1 tiers.

### 4.6 Molmo2 — one-directional third leg

Molmo2-O-7B captions a registered subsample (default 10,000 frames of R; §16 Q3) under the same
stage-A prompt. Its units are extracted and **assigned** to the existing L1 concepts (scored,
not fit — a third dictionary would need its own grid and buys little). Registered semantics,
mirroring AIM's D17 asymmetry: **a Molmo agreement can never upgrade a tier; a Molmo
disagreement is a falsification annotation.** The `third-leg-absent` badge is **error-
controlled** (amended R9 — badges are read as findings, so "absent" must not confound Molmo's
verbosity with content): Molmo's assignment threshold is **calibrated per-model to a matched
assignment rate on anchor concepts** (never the τ calibrated on the fitted families), and
"absent" is a **test** — binomial against Molmo's own base assignment rate on the same images,
inside a registered FDR family — not a raw zero-count. An L1 concept absent under that test at
adequate power is badged `third-leg-absent` and re-inspected.

### 4.7 The three scaffolding surfaces — named, measured, mitigated

The ruling is "no synthesized seed vocabulary anywhere, including scaffolding". Three surfaces
in the existing machinery are adjacent to that line. None is a concept vocabulary; all three are
measured rather than assumed harmless.

1. **The caption prompt is an elicitation frame, quoted verbatim here (amended R2 — draft 1
   understated the frame it is mitigating).** `CAPTION_PROMPT` reads, in full: *"You are
   describing a Swiss outdoor street-level scene for a landscape typology study. Describe in
   detail and in plain terms ONLY what is visibly present: land cover and vegetation, terrain
   and relief, built form and its density/age, roads and infrastructure, water, sky/openness,
   and overall landscape character and condition. Do not guess location or names. If the image
   is too blurry, dark, or low-quality to identify the scene, say exactly: 'ILLEGIBLE' and
   nothing else."* That is **seven** enumerated content elements, not six, and the two draft-1
   omissions are the strongest parts of the frame: **"typology study"** primes typological
   output against the continuum ruling, and **"overall landscape character and condition"** is
   the closest thing in the pipeline to an assessment construct injected at pass-1. Arm P
   measures exactly these: the typology frame and the character/condition construct, alongside
   the category list. The prompt does not name concepts, but it shapes which are volunteered.
   *Mitigation (registered):* the **prompt-ablation arm P** — 4,000 R frames re-captioned by
   both families under a minimal prompt (`"Describe in plain terms only what is visibly present
   in this outdoor scene. Do not guess location or names. If the image is too blurry, dark or
   low-quality to identify the scene, say exactly: 'ILLEGIBLE' and nothing else."` — identical
   ILLEGIBLE contract, zero content categories). Every L1 concept receives a
   **prompt-frame score** = its prevalence ratio (framed : minimal), with a spatial-block
   bootstrap CI. Concepts that survive the minimal prompt are `prompt-robust`; concepts that
   collapse are badged `prompt-framed` and are **reported, never deleted**. The prompt itself
   is NOT changed for v2 (consistency with the QC/detector calibration and with stage-B; the
   arm measures the frame instead of trading it for an unmeasured one).
2. **The lens stoplist (`LENS_VOCAB`)** blocks camera-artifact terms. It removes, never
   proposes, and it is a *nuisance* panel, not a landscape vocabulary — admissible. Contract
   change for v2: lens terms no longer silently delete a concept; a concept whose top terms are
   lens terms is **badged `lens_suspect`** and retained, with its mention rate published
   (badge-never-delete, extended from images to concepts).
3. **The `pole_terms.py` STOP list** — draft 1's claim that it "keeps prompt content-categories
   scoreable" was **factually wrong** (amended R2): the STOP list *contains* three prompt
   terms — **`landscape`**, **`character`**, **`condition`** — and therefore suppresses exactly
   the frame vocabulary the prompt injects. Corrected registration: the STOP list's scope is
   **labelling and badges only** (§4.8 term distillation); it never touches discovery (§4.1
   units and §4.3 fitting see the full unit corpus), and the three stopped prompt terms are
   named here so that arm P — which operates on prevalence, not on term scoring — remains the
   instrument that measures the prompt frame, unaffected by the stoplist.

### 4.8 Concept labelling — reuse, with the identity rule

Labels come from the existing distillation path with `concept` as the sampling unit: contrastive
Fightin'-Words log-odds z (informative Dirichlet prior, A0=1000) of a concept's units against a
matched background (the corpus-rest of units at the same granularity), **cross-VLM consensus =
min-z**, MiniLM synonym collapse at distance 0.25 — i.e. `pole_terms.py` machinery, unchanged.

Relationship to `interrogation/textbridge.py` (m11): that module already carries a
TextSpan-style **atom** auto-namer that overlaps this labelling role. The two are registered as
**independent instruments** (textbridge names atoms from text spans; this path labels concepts
from their own units) — they are never merged, and agreement between them on a JOINT pair is
reportable corroboration, not a dependency.

**Identity rule (binding):** concepts are cited by `concept_id` + exemplar units + QC-gated
exemplar images. A label is an annotation with provenance and uncertainty. **A label never
becomes the concept's identity in any registered table** — the Plate-I axis-number rule, applied
to concepts.

---

## 5. SIDE B — embeddings → atoms (composed, not redesigned)

`v2/design_sae_crossmodel.md` §2–§11 as amended by `v2/LEGC_DESIGN.md` §C is binding and
unchanged. What this design **consumes**:

- per-backbone dictionaries + CSR codes + per-feature stats and nuisance panels (§5 there);
- seed stability and cross-backbone tiers **T1 / T2 / T3**, with AIM one-directional (§6 there);
- the pinned classification config per backbone and the pinned classification corpus X
  (`LEGC_DESIGN.md` §3.0);
- the Layer-A projected / Layer-B raw patch SAEs with the raw↔projected bridge (§2 there).

What this design **adds**, as two small, explicitly-scoped extensions (each an amendment to the
SAE module contract, not a redesign):

- **E1 — atom scoring on cached stage-B tokens.** `stage_b_patch.py` already caches per-gid
  `(P,d)` fp16 tokens for every stage-B frame. Scoring the Layer-B patch SAE on those exact
  tokens makes region-level co-localization (§6.4) *exact* rather than approximate — the
  captioned red box and the atom activations live on the same token grid. Implemented as
  `sae.py score --tokens-from stage_b` (GPU-light).
- **E2 — atom activation fields on J.** The CLS SAE must be scored on all of `J` (R ∪ P ∪ C∖S),
  which the existing corpus-encode pass already covers when J ⊂ X; the only requirement is that
  the encode pass is **checkpointed/restartable** (already a registered §10 requirement).

No other change to the SAE side is proposed.

---

## 6. THE JOINT LAYER (`interrogation/joint.py`)

### 6.1 Statistic and corpus

**Corpus (amended S3/S11).** Primary: the **R_test** rows of `J` only. Draft 1's "`J ∖ S`
post-selection-clean" framing was **vacuous** — by §2's own algebra X ⊆ corpus∖S and R ⊆ X, so
`J ∩ S = ∅` already and the subtraction removed nothing. Corrected registration: the joint
statistics are clean w.r.t. **atom** selection because X excludes S by construction;
**concept-side** selection (dictionary fit, τ, and above all L1 tiering, whose match null runs
on R_fit rows) is handled by the R_fit/R_test split — L1 selects for reproducible image-level
signal, which is precisely what inflates ρ with any image-derived variable, so computing ρ on
the selection rows would be circular. Constructed-extreme rows (**C**) are selection on the
independent variable and a textbook Simpson setup when pooled with R (S11): a C-inclusive run
is a **labelled sensitivity arm** (or enters with a stratum fixed effect), never pooled with
the primary unlabelled.

**Statistic (amended S5).** For each L1 concept `c` and each pinned-config atom `a`, primary:
`ρ_ca` = **within-block partial correlation** (inference-block fixed effects, §7.2 object (b))
between consensus concept intensity `a_ic` (§4.5) and atom activation `A_ia`; the raw pooled
correlation is **secondary**, labelled "includes geographic co-location". Both computed as an
`n_concepts × n_atoms` sparse matmul on (block-demeaned, per-column standardized) matrices.

### 6.2 Null, multiplicity, power — SAE §6 machinery verbatim

- **Null (amended S5):** primary = **within-block row permutation** of the atom matrix
  (block = §7.2 object (b)) — identical to the B2 battery null by construction, matching the
  within-block partial-correlation statistic; the block-level row shuffle is the registered
  secondary, labelled "tests geographic co-location" (C2/W3). ≥1,000 permutations; per-concept
  null max-|ρ| distribution.
- **Tail resolution (amended S9/W2):** 1,000 permutations cannot *resolve* q<0.01 over ~6×10⁷
  cells — with a 1/1001 floor the floor-tied mass either all rejects or none does. BH remains
  valid with a p-value floor (the reviewers' "cannot attain nominal level" claim was wrong);
  the fix is resolution: **`rigor.gpd_tail_pvalue`** (with its tail-fit diagnostics) is
  registered for the head of the ranking, the empirical null covers the body, and
  `rigor.pvalue_floor` is reported.
- **Multiplicity (amended S18):** ONE global BH family, q<0.01, via
  `rigor.benjamini_hochberg`, defined over the tested concept×atom matrix **at the pinned
  configs only**. The global BH family is the **tier-bearing** correction, stated now;
  hierarchical Benjamini–Bogomolov is reported alongside for per-concept reading and is
  **descriptive only**. All ladder rungs, arms, and sensitivity analyses are descriptive and
  **may never create, upgrade, or destroy a tier** — the LEGC D12 discipline, extended from
  fitting to multiplicity.
- **Effect floor:** a registered |ρ| floor (s21 MDE precedent) — significance alone never
  creates a joint pair.
- **Power prerequisite (amended S19 — no longer a blank cheque):** per (concept, atom), the
  registered formula is: the cell passes iff its **MDE at 80% power for ρ = the registered
  effect floor, at block-level n_eff**, is met, where `n_eff = n / (1 + (m̄ − 1)·ICC)` with the
  ICC estimated per column by the registered moment estimator over inference blocks (m̄ = mean
  rows per block). The numeric floor is this formula's output at the pinned effect floor —
  registered before any real fit; a concept confined to one biogeoregion, or an atom in the
  lowest frequency decile, fails the prerequisite and is routed to **underpowered**, never to
  "no relationship".
- **Ceilings (bidirectional, both reported; amended S20):** caption-side ceilings per §4.5
  (cross-seed, split-half-by-images, cross-prompt) and SAE-side cross-seed matched fraction.
  The joint matched fraction is always quoted relative to
  `min(ceiling_caption, ceiling_visual)` — never as a raw percentage — with a
  **blocked-bootstrap CI on the ratio** and a consistently-chosen CI bound, noting the min of
  two noisy ceiling estimators is biased low (⇒ the ratio biased high).
- **Frequency-decile stratification** on both axes; the joint matrix is reported as a
  decile × decile panel, not a single number.

### 6.3 The coverage matrix and its tiers (requirement 3)

| Tier | Definition | Reading |
|---|---|---|
| **JOINT** | ≥1 edge above null, powered, effect floor passed | the concept is atomically represented; the atom is nameable |
| **JOINT-GROUNDED** | JOINT **and** region-level co-localization confirmed (§6.4) | the strongest available evidence that concept and atom share *intension*, not only extension |
| **VISUAL-ONLY (powered)** | T1 atom, no concept partner, power prerequisite passed, **AND the upper CI bound of its max-statistic is below the registered effect floor (TOST, via `s21_equivalence_mde`)** | **unnamed visual structure — a first-class deliverable.** Stable, representation-general visual content that two independent VLM families never volunteer language for |
| **INCONCLUSIVE** *(new — S6)* | power prerequisite passed but the TOST equivalence bound NOT met (the CI straddles the floor) | neither a joint pair nor demonstrated absence — reported as inconclusive, never counted in either first-class deliverable |
| **VISUAL-ONLY (underpowered)** | T1 atom, no partner, power failed | power appendix; never quoted as unnamed structure |
| **CAPTION-ONLY / distributed** | L1 concept, no atom partner, but linearly decodable from the full embedding above a registered floor (probe supervised by the concept's own mention field — image-derived, leakage-safe) | the concept is real and visual but **not atomic** — distributed structure the dictionary tiles rather than isolates |
| **CAPTION-ONLY / ungrounded** | L1 concept, no atom partner, not decodable, no region grounding | inferential, contextual, or hallucinated-in-both-families language. Reported as such; the third-leg (§4.6) and prompt-frame (§4.7) badges are attached |
| **CAPTION-ONLY / underpowered** | power failed | power appendix |

Both first-class deliverables — VISUAL-ONLY and CAPTION-ONLY — are the point of building the
joint layer, not its leftovers. They are the two measured gaps between what the representation
holds and what language reaches. **Because they are defined by the absence of a joint edge,
they carry an explicit demonstrated-absence contract (amended S6):** BH controls FDR among
rejections only — its complement carries no false-negative guarantee, and tightening the
joint-edge control would otherwise *manufacture* VISUAL-ONLY atoms. Every negative tier
(VISUAL-ONLY powered, CAPTION-ONLY powered, and §9's C0-tested) therefore requires the **upper
CI bound of the relevant max-statistic below the registered effect floor** (TOST, via the
existing `s21_equivalence_mde` machinery) with the per-atom/per-concept power target fixed
**before** the BH result is read; cells passing power but failing equivalence land in
**inconclusive**, between "powered null" and "underpowered".

### 6.4 Region-level co-localization (the intension check)

For stage-B frames (corpus **B**), where a region caption mentions concept `c` inside box `β`:

- statistic: `Δ = mean patch-atom activation inside β − mean over matched-area controls`, where
  controls are **random translations of the same box** (`np.roll`, the certified WS3d
  matched-area control), ≥50 per box;
- aggregation (amended m7): Wilcoxon does not accommodate clustering — per (concept, atom)
  pair, box-level Δ are first **aggregated to image means** and the test runs at image level
  (image-level permutation or cluster bootstrap as the registered equivalents). The BH **family
  composition is registered in advance**: the §6.4 co-localization tests form their **own BH
  family**, separate from §6.2 — pooling them would let the numerous high-power §6.2 tests set
  the threshold for the few low-power co-localization tests. JOINT-GROUNDED is a conjunction
  across the two families, so its joint error rate is **not** q — it is conservative, and that
  is stated wherever the tier is reported;
- optional escalation for nominal, localizable concepts: SAM3 text-prompted masks via the
  existing `ws3d_causal_ablation.py probe-concepts` path, with its `NOT_LOCALIZABLE` verdict
  retained (a concept SAM3 cannot localize is not thereby unreal — it is un-localizable, and
  that is recorded).

This is the registered mitigation for the extension≠intension caveat inherited from SAE §6:
activation correlation certifies that the same *images* fire; co-localization tests whether the
same *pixels* do.

### 6.5 Bidirectional coverage arithmetic

Reported both directions, always relative to ceilings, always decile-stratified:

- `cov_visual = |{T1 atoms with ≥1 JOINT edge}| / |{T1 atoms, powered}|`
- `cov_caption = |{L1 concepts with ≥1 JOINT edge}| / |{L1 concepts, powered}|`
- mass-weighted variants: the same fractions weighted by corpus activation mass / mention mass
  (the mass version is the headline; the count version obeys §0's never-quote-counts ruling by
  appearing only in the estimator table).

---

## 7. EXHAUSTIVENESS AS MEASUREMENT (requirement 4)

### 7.1 What is claimable, stated up front

No source — ecological, qualitative, or 2025–26 interpretability — supports certifying a derived
concept inventory as **complete**. Anthropic's own scaling-monosemanticity work states its
feature suite is incomplete and that rigorous evaluation of faithfulness is missing; SAEBench
carries no completeness metric; feature-manifold results show SAEs *tile* continuous supports
rather than enumerate them (directly relevant here: the project's headline finding is a
continuum); absorption/splitting means atom count ≠ concept count; and SAE dictionaries are not
seed-identifiable in general, so the across-seed matched fraction is a hard ceiling on any
completeness statement.

**Therefore every exhaustiveness statement in this program is a statement about COVERAGE OF THE
CORPUS BY THE INVENTORY, with a measured residual.** That is a bounded, estimable quantity. "We
found all the concepts" is not, and is never written.

### 7.2 The sampling unit — the load-bearing decision

Every coverage/richness estimator assumes independent sampling of individuals. Spatially
clustered, burst-sampled, twin-duplicated frames violate this **in the direction that
manufactures false completeness**: a twin frame converts a singleton into a doubleton, so
`f₁` falls, `f₂` rises, `Ĉ → 1` and `Chao1 → S_obs`. Coverage looks certified *because* the data
are duplicated. Aggregating across spatially distinct locations additionally inflates the early
accumulation curve, so the curve appears to flatten early.

**The fix is a change of sampling unit, not of estimator:**

- **Three distinct block objects, all pinned concept-independently (amended S4/C4; draft 1
  conflated them and fitted the block edge from the very L1-concept incidence field whose
  nulls the block defines — circular, and a channel by which dict size and k could move the
  headline through the block-size rule; the concept-field variogram rule is DELETED):**
  - **(a) design block** = the fixed **2.5 km LV95 grid**, pinned now, used to draw R (§2.1);
  - **(b) inference block** = the fixed **5 km LV95 grid**, pinned as a number (the s16
    embedding-gradient variogram range — computable before any dictionary exists — was the
    admissible data-driven alternative; pinning the number closes it), used for ALL §4.5/§6.2
    nulls, fixed effects, and bootstrap. This is also the **headline incidence unit** for §7,
    T ≈ 2,000;
  - **(c) estimator ladder** for §7 sensitivity = **2.5 / 5 / 7.5 / 10 km**
    (T ≈ 7,900 / 2,161 / ~1,000 / ~600) — the registered ladder (C1, overriding both
    reviewers' versions; 20/40 km rungs are inadmissible, T ≈ 170/50 makes Chao unusable and
    the rung pure noise).
- **Secondary unit: the dedup-collapsed scene group.**
- **Frame-level abundance estimators (Chao1/ACE) are INADMISSIBLE here** and are not computed.
  Everything is incidence-based.
- All nulls are **spatial-block permutations**; an i.i.d. accumulation null on this corpus is
  the same error class as the pre-F8 positional joins.
- All of this is computed on **stratum R only**. Constructed strata (C) never enter a coverage
  number.

### 7.3 Estimators (registered, with exact forms)

Incidence data: `T` sampling units (inference blocks, T ≈ 2,000), `U = Σ` incidences, `Q_k` =
number of types detected in exactly `k` units.

**The primary estimand is unit-level (amended S2/C3/S16).** The Chao machinery assumes a
*sampled* assemblage, not one estimated from the same sample — and the concept inventory is
fitted, size-capped, and power-gated: the per-stratum fitting cut (§4.1), the dict cap (§4.3),
and the L1 cross-family requirement (§4.5) all delete rare types before Q₁ can count them, and
every one of those suppressions pushes a concept-level Ĉ_T toward 1 (the W1-corrected reading:
Q₁ is *suppressed*, not annihilated — the defect is that concept-level coverage is coverage of
the inventory you found, by the sample you found it on, not that the number is arithmetically
pinned to 1). Registered hierarchy of estimands:
1. **`Ĉ_T^unit` — the headline**: block-incidence coverage of the **extracted linguistic-unit
   type** assemblage on R_test, with the fitting cut **not** applied to the coverage universe
   (§4.1) — and computed at **block incidence of unit types, never at frame/unit counts**
   (C3: unit-count computation would re-import the exact twin bias §7.2 bans). Composed with
   `cov_unit` (the unit mass assigned to an L1 concept) it answers the same question the
   concept-level number pretended to.
2. **Per-family concept `Ĉ_T^gemma`, `Ĉ_T^qwen`** — the estimable concept-level quantities
   (S16): single-instrument detection, honest incidence.
3. **L1-level coverage is DERIVED, never estimated directly** (S16): L1 incidence requires
   BOTH families to detect the concept in a block (≈ p_g·p_q), which makes rare concepts far
   rarer and heterogeneity far worse — it has no clean Chao estimand. It is reported only
   under an explicitly stated joint-detection model, and no ordering such as
   `Ĉ_L1 ≤ min(Ĉ_g, Ĉ_q)` is assumed without derivation. Concept-level Chao numbers are always
   caveated as inventory-conditional and are never the headline.

**Sample coverage.**
```
A   = (T−1)·Q₁ / ((T−1)·Q₁ + 2·Q₂)              [Q₂ > 0]
    = (T−1)·(Q₁−1) / ((T−1)·(Q₁−1) + 2)         [Q₂ = 0]   (m1 — iNEXT Chat.Sam branch)
    = 1                                          [Q₁ = 0]
Ĉ_T = 1 − (Q₁/U) · A
```
(Good–Turing's plug-in `1 − Q₁/U` is the `A = 1` special case; `A` is the Chao–Jost correction.
Note the denominator is `U`, not `T`. The Q₂=0 branch is registered (m1) because without it
A = 1 and the extrapolation below becomes **constant in t** — coverage that never improves with
more data, precisely in the sparse-doubleton regime the extrapolation deliverable exists for.)
The **headline exhaustiveness number is the coverage deficit `1 − Ĉ_T^unit`**, glossed
correctly (amended R3): *"the estimated share of unit-incidence **mass** attributable to unit
types absent from the inventory"* — under Chao–Jost it is undetected incidence-probability
mass; no block has "its concept" (singular), and the draft-1 block-share gloss was exactly the
one-type-per-block reading the continuum ruling forbids.

**Coverage extrapolation** (the "how much more data" answer):
```
Ĉ_{T+t} = 1 − (Q₁/U) · A^(t+1)
```
valid to **t ≤ T (at most 2–3× T)** — Chao's practical reliability bound for incidence
extrapolation (amended m2; the draft-1 "`t ≲ log n`" was dimensionally wrong — log T ≈ 7.6 at
T = 2,000 would be eight extra blocks — and left `n` undefined; the `n·log n` unseen-species
horizon is cited as asymptotic theory only, not as this design's operating bound). Beyond the
bound the curve is drawn dashed and labelled inadmissible.

**Richness lower bounds** (estimator table only, never a quoted count):
```
Chao2  = S_obs + ((T−1)/T)·Q₁²/(2Q₂)            [Q₂>0]
       = S_obs + ((T−1)/T)·Q₁(Q₁−1)/2           [Q₂=0]
iChao2 = Chao2 + ((T−3)/(4T))·(Q₃/Q₄)·max(Q₁ − ((T−3)/(2(T−1)))·Q₂Q₃/Q₄, 0)   [Q₄→Q₄+1 if Q₄=0]
ICE    = incidence analogue of ACE, infrequent set = types in ≤10 units
```
(iChao2 is registered in the exact published Chiu et al. form (amended m3) — the draft-1
`(1/4, 1/2)` coefficients were its large-T limit, a ~0.05% error at these T but incompatible
with the SpadeR-verification claim.) All are **lower bounds**, near-unbiased only under
homogeneity, with CI coverage well below nominal under heterogeneity — labelled as such in
every table. **Bias direction of spatial non-independence (amended W5 — the draft-1 "downward
bias" sentence is deleted; it licensed precisely the wrong reassurance):** positive
between-block autocorrelation raises the Q₁/Q₂-driven estimates — it pushes `Ĉ_T` **up, toward
false completeness**. The "lower bound under heterogeneity" statement concerns
detection-probability heterogeneity, not non-independence; residual spatial dependence is a
false-reassurance risk, not extra conservatism — a further reason the deficit, not the count,
is the headline, and why §10 B1 certifies at matched (and worse-than-observed)
autocorrelation.

**Uncertainty (amended S8).** The resample-with-replacement block bootstrap is **INADMISSIBLE
for the coverage/richness estimators** — duplicating a block converts its singletons to
doubletons (Q₁↓, Q₂↑, Ĉ↑): biased high and too narrow on exactly the wrong side, re-injecting
the twin mechanism §7.2 exists to defeat. Registered CI method: **Chao's parametric
bootstrap** (estimate Ŝ; allocate the undetected incidence mass across the Ŝ − S_obs unseen
types; simulate T Bernoulli incidence units; B = 2,000, seeded); where spatial structure must
be preserved (accumulation-curve envelopes), **m-out-of-n subsampling without replacement**
with √(m/T) rescaling. §10 B1 certifies nominal CI coverage of the **registered** method.

### 7.4 Coverage on each side, and the residual

**Caption side.**
- `cov_unit` = share of unit **mass** assigned to an L1 concept at `τ_assign`, computed at
  **block-incidence level** (amended m4 — a frame-level unit-count fraction is exactly the
  abundance-class statistic §7.2 declares inadmissible, and is clustered 10-deep by R's own
  design; where a frame-weighted reading is wanted it carries a block-cluster-robust CI);
- `cov_scene` = fraction of R_test scene-groups with ≥1 L1 mention, with a block-cluster-robust
  CI (same amendment);
- `Ĉ_T^unit` and its deficit at block level (§7.3), plus the per-family concept coverages;
- **estimand and strata named explicitly (amended S10):** frames-per-block is capped by
  Mapillary density, so sparse blocks are exactly the rural/alpine blocks where the at-risk
  types live — the detection-heterogeneity violation that breaks Chao near-unbiasedness. The
  primary presentation is therefore **stratified by frame-density stratum**, pooled only with
  design weights, and every coverage sentence names its estimand: **block-weighted**
  ("territory-with-coverage") vs **frame-weighted** (Horvitz–Thompson weights) — a
  block-stratified draw does NOT estimate "corpus X frames" unless HT-weighted. The 10
  within-cell replicates are used to **estimate per-concept detection probability**, and its CV
  feeds the heterogeneity correction (§2.1);
- **the residual pool is a deliverable, not a rounding error**: unassigned units are written to
  `saturation/residual_pool.parquet`, and audited two ways — (i) **re-discovery**: the §4.4
  comparator arm is re-run on the residual pool alone; any seed-stable, cross-family-matched
  structure it finds is a **measured coverage failure of the primary dictionary** and is
  reported as such; (ii) **inspection**: a seeded random 500-unit sheet with exemplar images,
  QC-badged, read by a human.

**Embedding side.**
- live-atom mass (dead-rate gate <5%) and activation-mass share of T1 atoms;
- **FVU decomposed** into `FVU_total`, the linearly-input-predictable part, and the nonlinear
  residual — because variance-explained is a poor completeness certificate: about half the SAE
  error vector (and >90% of its norm) is linearly predictable from the input, and larger
  dictionaries keep failing on *the same contexts*. Reporting the split, plus the **identity of
  the persistently-unreconstructed strata** (which sources, regions, block types), converts a
  scalar into named holes — themselves a deliverable.

**Joint side.** `cov_visual`, `cov_caption` (§6.5), each vs its ceiling, decile-stratified.

**Cross-modality residual audit (the independent-discoverer design).** Each side is the other's
open-ended discoverer: the powered VISUAL-ONLY set measures what language misses; the powered
CAPTION-ONLY set measures what the dictionary misses. Both are chance-corrected by machinery
already registered. This — not self-report — is the defensible form of a coverage claim, and it
is measured in both directions.

### 7.5 Accumulation curves and the run rule

Curves are drawn over **randomized block orderings** (a single ordering makes any accumulation
curve look saturated): B = 2,000 seeded permutations of the R blocks; the median curve and the
10th/90th percentile envelope are reported.

Registered run-rule parameters (the pre-registered base/run/threshold discipline from
quantitative saturation practice, restated at T ≈ 2,000 — amended S1): **base** = first
**400 blocks (20%)**; **run** = 3 successive batches of **100 blocks** (2,000 blocks support
at most 16 batches of 100 after the base; the draft-1 1,200/300 figures presumed the
impossible T = 6,000); **thresholds reported at both 5% and 0%** new-concept rates, where the
count-based rate is (new L1 concepts in the run) ÷ (L1 concepts in the base) and the
**mention-mass-weighted rate is co-primary** (amended R7 — the count rate is
granularity-dependent by construction and is the closest thing in this document to a count
quoted as a measurement). Both thresholds are always published — the 5% figure is the
operational one, the 0% figure is the conservative one.

**Held-out-stratum arm (registered — S17).** A within-R randomized-order run rule cannot see
the failure that matters: concepts confined to strata R undersamples. In addition to the
randomized orderings, entire strata (one biogeoregion; the lowest frame-density stratum) are
**withheld from the base** and the new-concept rate is measured when the stratum enters. Flat
under random ordering PLUS a jump under stratum entry is the honest picture; the arm is free
given R's stratified draw (§2.1), which is designed to support it.

Curves are drawn separately for: all L1 concepts; L1 concepts weighted by mention mass; and
**meaning-level** proxies (concepts that reach JOINT or JOINT-GROUNDED). The distinction between
code saturation and meaning saturation is preserved: you stop seeing new concepts long before
the concepts are understood, so a flat concept curve is never reported as a flat understanding
curve.

### 7.6 THE REGISTERED STOPPING RULE

> **"The inventory is coverage-saturated with respect to concepts detectable by the two-family
> caption instrument under the registered prompt, at granularity g over corpus X"** — this is
> the ONLY licensed exhaustiveness sentence (amended R4: Ĉ_T is conditional on detectability by
> the caption instrument; a concept neither family ever verbalizes is invisible to Q₁/Q₂, and
> the design *measures* that blind spot). Any use of the sentence must cite the powered
> VISUAL-ONLY panel **in the same paragraph**. The headline ladder rung g is **pinned before
> any coverage number is computed** (S7). The sentence may be written if and only if ALL of the
> following hold, each with its registered CI, on stratum R_test at granularity g:
>
> 1. **Coverage:** `Ĉ_T ≥ 0.95` with lower 95% CI `≥ 0.90` (registered CI method, §7.3), at the
>    headline 5-km inference block AND at the **0.5× rung (the 2.5-km design cell)** — the
>    required sensitivity direction (amended S14/C1: coarser blocks mean fewer singletons and
>    a mechanically higher Ĉ_T, so the draft-1 2× requirement ran in the easy direction; the
>    finer rung is free, since R is drawn on it); the full §7.2(c) ladder is reported as a
>    monotone table (S7), with non-monotonicity flagged as a broken-ladder sanity failure.
> 2. **Run rule:** new-L1-concept rate in the final run `≤ 5%` of the base inventory, on BOTH
>    the count-based and the co-primary **mention-mass-weighted** rate (R7), at the median AND
>    the 90th percentile of randomized orderings — and no held-out-stratum jump (§7.5).
> 3. **Residual:** unassigned-unit share `≤ 5%` **computed at block-incidence level** (m4), AND
>    the residual re-clustering (§7.4-i) yields no seed-stable cross-family concept at the
>    **registered detection power** (amended S13 — the clause is otherwise unfalsifiable):
>    ≥ 80% power to recover a planted concept at registered prevalence p in a residual pool of
>    the expected size, certified in B1 by planting a concept the primary dictionary is
>    *constructed* to miss.
> 4. **Estimator certification:** the §10 B1 battery certifies — across the registered
>    certification ladder (m9), not merely at matched values — that `Ĉ_T` recovers the planted
>    truth within the registered tolerance and that the **registered CI method** attains
>    nominal coverage. **This clause gates the reporting of `Ĉ_T` and the extrapolated `m` in
>    the honest-alternative template below as well** (amended R6 — as drafted, the ungated
>    branch was the one that would be quoted).
> 5. **Visual side (unconditional — amended R4):** `FVU_nonlinear` below the registered floor
>    and no persistently-unreconstructed stratum exceeding 1% of X. This clause applies to ANY
>    exhaustiveness sentence, not only joint-inventory claims.
>
> Exhaustiveness is claimed **per side and per granularity**, never jointly and never
> unqualified. `g` is always named in the sentence.

**The honest alternative, when the rule is not met** (the expected outcome on a continuum, and
a perfectly good result). Registered template:

> At the spatial-block level, coverage of corpus X (estimand: [block-weighted |
> frame-weighted, HT], stratified by frame-density stratum — S10) by the inventory at
> granularity g is **Ĉ_T = X% (95% CI …)**. The estimated share of [unit- | concept-]incidence
> **mass** attributable to types absent from the inventory is **1 − Ĉ_T = Y% (CI …)** — the
> same estimator family as X (amended R3; the draft-1 template quoted `cov_scene` as X and a
> block-share gloss as Y, three different quantities wearing one headline; a block-share
> quantity, if wanted, needs its own estimator and its own sentence). The deficit is
> concentrated in [named strata]. Reaching coverage 0.95 would require approximately **m
> additional blocks** (extrapolation valid to t ≤ T, at most 2–3×T — m2; reportable only under
> clause 4's certification — R6). **No available method certifies that all concepts have been
> found; completeness is not claimed, and the estimate is conditional on the two-family caption
> instrument under the registered prompt (R4).** The measured residual is characterized in
> [residual deliverable].

**Never-quote-counts compliance.** The headline is always a mass (`Ĉ_T`, coverage deficit,
mention mass, activation mass). Richness bounds (`Chao2`, `iChao2`, `ICE`) appear only inside
`saturation/coverage_report.json` and its table, always as bounds with CIs and the homogeneity
caveat, and never in a sentence asserting how many concepts exist.

---

## 8. GRANULARITY (requirement 5)

**No natural K is assumed anywhere.** The design is multi-resolution by construction and the
archetype-K lesson is applied verbatim.

- **Coarse→fine ladder:** Matryoshka prefixes `m ∈ {256, 1024, dict}` on the lexical dictionary
  and `m ∈ {512, 2048, dict}` on the SAE (already registered there). Every §6 and §7 statistic is
  computed at **each** ladder rung; the joint matched fraction is reported as a
  granularity × granularity grid (coarse concepts × coarse atoms, fine × fine, and the
  off-diagonal).
- **Nesting is measured, not assumed:** for each coarse component, (i) cosine between the
  coarse **component** (concept on the lexical ladder, atom on the SAE ladder — the criterion
  is registered for BOTH ladders; draft 1 wrote "atom" inside the lexical-ladder paragraph,
  fixed per m12) and the mean of its assigned fine children, (ii) containment of the coarse
  component's exemplar set in the union of its children's. Registered readings: high on both ⇒
  *refines*; low containment ⇒ *reshuffles*, which invalidates reading the ladder as a
  hierarchy and is reported as such. **The nesting null is registered (m6)** — the Matryoshka
  loss *imposes* prefix alignment, so the statistic must be compared against the same statistic
  computed between **independently fit** dictionaries at m = 256 and m = dict; nesting is
  claimed only in excess of that baseline.
- **Sweep + pre-stated knee rule (amended S7):** dict × k grid; the knee rule is the
  archetype-sweep rule at the same strength — kneedle with **knee prominence ≥ 0.15, applied to
  whichever curve is primary** (draft 1 registered the prominence rule only for FVU). Two
  curves are swept: held-out FVU, and the primary granularity read — the
  **ceiling-relative cross-family matched fraction per rung** (equivalently, excess over a
  frequency-matched null). The raw matched fraction is monotone in power — rare concepts fail
  to match for power reasons (§4.5), so the raw curve decreases with granularity by
  construction over the registered rungs, and its argmax is also where Q₁ → 0, the run rule
  trivially passes, and the residual share falls: a raw-fraction criterion would let the
  granularity choice maximize measured coverage (the W4-corrected scope: this monotonicity
  holds over the registered rungs, not unboundedly). Normalizing by the §4.5 ceilings removes
  the power gradient; a flat normalized curve is registered as **"no natural granularity"**,
  never resolved by an argmax over noise. The granularity at which two independent VLM families
  agree most (ceiling-relative) is a *measurement* about the corpus, not a modelling
  preference — but it is still an **operating point, never a natural K**, and the **headline
  rung is pinned BEFORE any §7 coverage number is computed**; the stopping-rule verdict is
  published as a monotone table across the ladder (§7.6).
- **If no knee exists** (the expected continuum outcome), that is the **registered finding**:
  *"no natural granularity of the caption concept inventory exists; the reported granularity is a
  documented convention chosen at [criterion], and every headline statistic is published across
  the full ladder."* The convention, its criterion, and the fact that downstream labels would
  need a full refresh if it changed, are recorded — exactly as K=48 is recorded.

---

## 9. INDICATOR CLASSIFICATION — AFTER THE FACT (requirement 6)

Implemented **once**, for both object kinds, as `graph_pipeline/legc_stage3.py --unit
atom|concept`, following `LEGC_DESIGN.md` §3 exactly. Only the deltas for `--unit concept` are
specified here.

### 9.1 Quantitative channel for concepts

`C1`'s quantitative leg = `corr(concept mention field, y_i)` at the indicator's own unit:
- **Route B** (frame/cell-level physical targets): frame-level on **R_test** (S3 —
  classification is a §6-class statistic and never runs on the R_fit selection rows; mention
  fields exist only where captions exist), 5 km inference-block fixed effects, within-block
  permutation null (primary, per §6.2).
- **Route A** (municipality-level survey targets, n=874): concept mention rate aggregated per
  municipality via `muni_key.parquet`, `biogreg_c6` fixed effects, municipality-blocked
  permutation (5 km-block FE is degenerate at municipality resolution — struck for route A, per
  D1).
- **Power prerequisite, tightened for concepts:** route A requires ≥30 municipalities with ≥5
  captioned R frames each; route B requires the registered within-block variance share + MDE.
  Failures route to **C0-underpowered**, never to C0-tested (and C0-tested itself requires the
  §6.3 TOST equivalence bound — S6). Stratum R's design is what makes route A reachable at all;
  whether it IS reachable is settled **before Q1 is answered** by the B8 feasibility arithmetic
  (§2.1) — if route A is unpowered by construction, R's draw changes then, not after the
  campaign.
- **Corpus-wide extension via the joint layer, explicitly labelled:** a concept with a JOINT atom
  partner may additionally be scored corpus-wide *through its atom*. This is reported as
  `concept-via-atom` and is **never independent evidence** — it is the atom's statistic wearing
  the concept's name, and the rollup says so.

### 9.2 Language channel for concepts

The language channel is degenerate for a concept (a concept *is* language), so it is replaced by
a **definitional-match** channel with the same two-pass, signed, calibrated protocol: pass 1,
free-text description of the concept's exemplar units + QC-gated exemplar montage with **no
indicator definitions in context**; pass 2, the 31 verbatim definitions with signed ratings
(relevance 0–3 + direction). Raters gemma-4-12B and Qwen3.5-9B independently, consensus = min;
on |Δ|≥2 Molmo2-O-7B rates and consensus = median of three. **Decoy null:** the identical prompt
on decoy concepts (term profiles resampled from the corpus at matched frequency; mismatched
exemplar montages) → per-indicator null rating distributions with published base rates. The
language conjunct is *"exceeds the decoy null for that indicator with the same sign"*, never a
raw ≥2. **Self-rating control (amended R10):** the raters are the same families whose captions
produced the concepts, and the decoy null controls per-indicator base rates, **not** family
self-consistency — so all ratings are additionally reported **split by rater ×
concept-source-family** (gemma rating gemma-sourced vs qwen-sourced concepts, and vice versa),
and a systematic own-family elevation is a published caveat on the language channel.

### 9.3 Tiers

Unchanged from `LEGC_DESIGN.md` §3.3: **C1** (direct-target statistic under the global BH family
+ effect floor + power prerequisite, AND calibrated language/definitional consensus exceeding the
decoy null with the same sign) · **C2** (exactly one channel; reported, never aggregated) ·
**C0-tested** (powered, null) · **C0-underpowered** (power appendix). Every table stratifies
**L1 vs L2** on the concept side exactly as it stratifies **T1 vs T2** on the atom side, and the
two object kinds are **never pooled** into a single classification count.

### 9.4 Findings about the vocabulary — from both sides

- **C0-tested T1 atom** = a stable, representation-general visual concept the framework does not
  name (already registered).
- **C0-tested L1 concept** = a stable, cross-family-consensus *linguistic* concept the framework
  does not name — the same finding through the other instrument, and the stronger rhetorical
  form because it is already in words.
- **VISUAL-ONLY powered atoms** (§6.3) that are also C0-tested are the sharpest case: visual
  structure that neither the indicator vocabulary nor two VLM families reach.

Each gets an exemplar-sheet deliverable. Per the ruling, these are **findings about the
vocabulary**, not failures of the representation.

### 9.5 The fabric-vs-use ceiling, carried over

The headline C1 distribution is computed **over quantitatively classifiable indicators only**
(18 of 31 post-approval), with the supervision-coverage histogram rendered in the same figure as
the structural ceiling. The 13 social/functionality/governance indicators cannot receive C1 by
construction.

**New, and worth stating:** the caption side may well *name* some of those 13 (a concept like
`well-kept front gardens` speaks to appropriation/care). This is reported as a separate,
explicitly weaker **language-only panel**, never pooled with C1, and always carrying the label
that it has no quantitative target and therefore no validation. That the emergent language
reaches indicators the supervision cannot is itself a finding about the vocabulary's
measurability — and it must not be allowed to read as a measurement. (§16 Q6 asks whether to
publish this panel at all.)

---

## 10. BATTERIES AND CERTIFICATION (requirement 7)

House rule: verdict instruments refuse to run without their marker.

### B1 — planted-concept synthetic caption corpus (`saturation battery` + `lexicon battery`)

A generative grammar (deterministic, seeded, **isolated under
`graph_pipeline/outputs_synthetic/concept_battery/`**) emits synthetic captions with known truth.
*This planted vocabulary is ground truth inside an isolated battery; it never touches real
discovery, and no term from it may appear in any real-path artifact — asserted by the module.*

Planted structure:
- `N_true` concepts with **Zipf** incidence frequencies. **The certification runs over a
  registered LADDER, not a single matched setting (amended m9 — a battery whose spectrum is
  matched to the data it certifies proves nothing about robustness; the drowned-archipelago
  precedent):** tail exponent × spatial-autocorrelation range × twin rate, three levels each,
  **including worse-than-observed** levels; the observed R values, once they exist, are one
  point inside the ladder, never its definition;
- a **planted-miss concept** (amended S13): a concept the primary dictionary is *constructed*
  to miss (e.g. spread across paraphrases that straddle the fitting cut), certifying the
  residual-detection power the §7.6 clause 3 gate requires (≥80% at registered prevalence p);
- **paraphrase families** — 4–8 surface forms + morphological variants per concept (tests the
  merge behaviour of §4.2/§4.3);
- **decoy pairs** — two distinct concepts co-occurring spatially at ρ≈0.8 (must NOT merge, and
  must not produce a false joint edge);
- **spatial assignment** over synthetic blocks with tunable autocorrelation, plus a
  **twin-duplication arm** (tests §7.2's central failure mode directly: the battery must show
  `Ĉ_T` inflating toward 1 under frame-level estimation and staying honest under block-level
  incidence estimation);
- **hallucination arm** — one family emits a concept the scene does not contain at rate `r`
  (must land **L2**, never L1);
- **style arm** — the two families use disjoint surface forms for the same concept (must still
  match cross-family: tests that consensus is about content, not wording);
- **nuisance arm** — capture-correlated terms tied to a fake provider (must be badged
  `nuisance_suspect`, not deleted).

Certified quantities (all with registered floors): unit-extraction recall/precision; dictionary
recovery (Hungarian-matched atom cosine / MCC); paraphrase-merge MCC ≥ 0.70; tier-assignment
accuracy (L1/L2/L3 confusion); `τ_assign` unit→concept assignment precision **per frequency
decile at matched sparsity** (S12 — the pooled number never certifies); **`Ĉ_T` bias and CI
coverage vs planted truth under blocked vs i.i.d. sampling, certified END-TO-END through the
real modules** (amended S2): the planted captions flow extractor → per-stratum fitting cut →
dict cap → seed stability → cross-family match → estimator, never planted incidence matrices
directly — the certification must see every suppression mechanism that shapes Q₁; the CI
certification is of the **registered** method (parametric bootstrap / m-out-of-n, §7.3 — S8),
at T matched to ≈2,000; accumulation-curve run-rule behaviour vs planted truth (incl. the
held-out-stratum arm); residual-detection power via the planted-miss concept (S13);
frequency-power curve for the MDE floor.
Marker: **`CONCEPT_BATTERY_CERTIFIED.marker`**, **`SATURATION_BATTERY_CERTIFIED.marker`**.

### B2 — joint-layer scrambled-pairing null (`joint battery`)

Permute captions across images **within spatial blocks** (destroying the image↔caption pairing
while preserving spatial and prompt structure) → the joint matched fraction must fall to null
level and the FDR machinery must hold its nominal rate. With the S5 amendment, this battery
null and the §6.2 analysis null are **identical by construction** — closing the draft-1 defect
where the battery certified a different null (within-block) than the analysis used
(between-block). Plus a **planted-correspondence arm**
(synthetic concepts and atoms generated from shared latents + view-private latents: the matcher
must recover the shared pairs and report the private ones unmatched) and an **independent-latents
negative control** (two unrelated generative processes ⇒ null-level matches).
Marker: **`JOINT_BATTERY_CERTIFIED.marker`**.

### B3 — inherited gates

`SAE_BATTERY_CERTIFIED.marker` (planted dictionary, absorption probe, two-view known answer,
frequency-power curve) and the `LEGC_DESIGN.md` §3.6 planted-association arm remain
prerequisites for anything in §5, §6 and §9. The stale `legc_vocab_probes` certification gate in
`_run_wsf_v2.sh` phase-6 must be re-pointed (D7) before phase 6 runs — this design inherits that
obligation and adds three markers to the same gate.

---

## 11. NUISANCE, QC, HALLUCINATION GUARD (requirement 8)

### 11.1 Per-concept nuisance panel

For every concept (mirroring the SAE §5 per-feature panel), correlation of the mention field
with: provider/source, `image_type`, crop suffix, UGC flag, month/season, `sharpness_varlap`,
**caption length and caption token count** (the caption-side analogue of a capture nuisance —
verbose captions mention more of everything; the caption-length-decile panel is additionally a
**gate** on intensity fields, per §4.3/m8), the cross-family **|log prevalence ratio|** of the
matched pair (S15), `crop_version`, and the s11b nuisance list. A
concept whose top correlate is a capture or verbosity variable is badged `nuisance_suspect` —
**badged, never deleted**. Lens terms → `lens_suspect` (§4.7). Prompt-frame collapse →
`prompt-framed` (§4.7). Third-leg absence → `third-leg-absent` (§4.6).

### 11.2 QC discipline

- QC **exclusion** applies only at sampling and only to **constructed-extreme** kinds (C), per
  the F10 contract. Communities are badged. **Stratum R is never filtered** (§2.1) — its QC flags
  are covariates, and a QC-flag sensitivity arm re-runs §7's headline coverage on the
  QC-clean subset so the reader can see the difference rather than being handed one number.
- Any human or VLM inspection surface (residual sheets, exemplar montages, definitional-match
  stimuli) is a **QC-gated montage**: montage the actual images before deciding anything; guard
  negatives (whiteout, dark forest) included; precision-first thresholds.
- Cross-model disagreement remains an **artifact alarm**, not a nuisance: an L1 collapse on
  clean probe images at the §5 pilot is an alarm, not a "models improved" story.

### 11.3 Hallucination guard, stacked

1. **Cross-family consensus** (§4.5) — the primary defense; single-family concepts are
   quarantined at L2.
2. **Grounded-support requirement** — every L1 concept carries a grounding status:
   `JOINT-GROUNDED` (region co-localization) > `JOINT` > `distributed` (decodable) >
   `ungrounded`. Claims about the landscape may only be led with grounded concepts;
   `ungrounded` concepts are reported in their own panel with the label.
3. **Third leg** (§4.6) — one-directional falsification.
4. **Prompt-ablation** (§4.7) — separates content from elicitation.
5. **The language-free side** (§5/§6) — the only fully independent check, since it never sees
   text.

---

## 12. BUILD REALITY (requirement 9)

### 12.1 Modules and CLIs (house style: `fit`/`score`/`battery`/`selftest`, checkpoint-driven, idempotent, fail-loud)

| Module | Subcommands | Role |
|---|---|---|
| `graph_pipeline/build_archetype_samples.py` *(extend)* | `--kind random_block`, `--kind prompt_ablation` | emit strata R and P **appended into `archetype_samples.parquet`** (the `samples/*.parquet` artifacts are derived views — B2), through the existing finalize path, after the `content_gate.parquet` join on `image_uid` (B1) |
| `graph_pipeline/caption_archetypes.py` *(extend — B2/B3)* | per-kind prompt switch; minimal-prompt cache namespace | stage [10] captions R/P: it hardcodes `SAMPLES = archetype_samples.parquet` and captions only `caption_set` rows, so R/P must ride that file; the P arm writes to `image_captions_<model>_minimal.json` — the gid-keyed framed cache cannot hold a second caption for the same gid |
| `graph_pipeline/interrogation/units.py` *(new)* | `extract` · `audit` · `selftest` | caption → unit corpus (§4.1) |
| `graph_pipeline/interrogation/lexicon.py` *(new)* | `embed` · `fit` · `score` · `stability` · `match` · `name-prep` · `battery` · `selftest` | unit embedding, lexical dictionary, seed stability, cross-family matching, labelling prep (§4.2–§4.8) |
| `graph_pipeline/interrogation/joint.py` *(new)* | `build` · `match` · `colocalize` · `coverage` · `battery` · `selftest` | joint layer (§6) |
| `graph_pipeline/interrogation/saturation.py` *(new)* | `estimate` · `curves` · `residual` · `battery` · `selftest` | coverage/richness estimators, accumulation curves, residual pool (§7) |
| `graph_pipeline/interrogation/sae.py` *(extend)* | `score --tokens-from stage_b` | E1, region-exact atom scoring (§5) |
| `graph_pipeline/legc_stage3.py` *(new, shared)* | `classify --unit atom|concept` · `rate` · `battery` · `selftest` | indicator classification for both object kinds (§9) |

Shared primitives come from `graph_pipeline/rigor.py` (BH-FDR, empirical/spatial-block nulls,
co-association, bootstrap) and `interrogation/io.py`. `pole_terms.py` is reused for §4.8 with
`concept` as the sampling unit. Every new module: standalone, NOT in `run_pipeline.STEPS`;
honors `active_reduction_tag()` and per-variant output dirs; `--selftest` is CPU-only, small
synthetic, no network, no real-artifact reads.

Scripts must pin `/usr/bin/grep` (the interactive profile wraps `grep` with ugrep, whose
empty-input `-q/-c` exit semantics differ), and any long driver runs as
`systemd-run --user --unit=NAME -p ManagedOOMPreference=avoid` with an absolute conda path.

### 12.2 Artifacts (all under `graph_pipeline/outputs_v2_7b/` — the 7b_v2 anchor, since caption gids are anchored there)

```
samples/caption_stratum_R.parquet
samples/caption_prompt_ablation.parquet
interrogation/concepts/units_<model>.parquet
interrogation/concepts/unit_vocab_<model>.parquet
interrogation/concepts/unit_emb_<model>_<arm>.npy
interrogation/concepts/lexicon_<model>_<arm>_m<dict>_k<k>_seed<s>/{atoms.npy,codes.npz,summary.json,ckpt.pt}
interrogation/concepts/lexicon_stability_<model>.json
interrogation/concepts/concept_crossfamily_match.parquet        # + .json summary
interrogation/concepts/concepts_tier.parquet                     # concept_id, tier, badges, ceilings
interrogation/concepts/concept_mentions_<model>.npz              # CSR [N_J x dict]
interrogation/concepts/concept_labels.json                       # provenance-tagged, never identity
interrogation/joint/concept_atom_match.parquet
interrogation/joint/region_colocalization.parquet
interrogation/joint/coverage_matrix.parquet                      # + joint_report.md
interrogation/saturation/coverage_report.json                    # Ĉ_T, deficits, richness bounds, CIs
interrogation/saturation/accumulation_curves.parquet
interrogation/saturation/residual_pool.parquet                   # + residual_sheet/ montages
interrogation/concept_indicator_classification.parquet
CONCEPT_BATTERY_CERTIFIED.marker · SATURATION_BATTERY_CERTIFIED.marker · JOINT_BATTERY_CERTIFIED.marker
outputs_synthetic/concept_battery/…                              # isolated planted-truth runs
```

### 12.3 Compute envelope

| Stage | Where | Estimate |
|---|---|---|
| Sample lists R, P | CPU, minutes | manifest + gate + dedup selector already exist |
| Batteries B1/B2 + all selftests | **CPU only** | hours; **runnable today, gates everything** |
| Unit extraction (**~380k captions** → few M units; the draft-1 "~250k" undercounted by ~35% — with R 120k + P 8k + Molmo 10k on top of the C/B stage-[10]/[11] sets, B7) | CPU, niced, 6 threads | ~2–4 h |
| Unit embedding, arm E (MiniLM) | CPU primary; 4090 optional | ~2–6 h CPU / ~20 min GPU |
| Unit embedding, arm D (PPMI-SVD) | CPU | minutes |
| Lexical dictionary grid (2 families × 2 arms × 2 dict × 2 k × 3 seeds = 48 fits) | **CPU-feasible** on the registered **unique-unit frequency-weighted fit** (§4.3/B5); GPU-minutes if convenient | ~0.5–2 h **per fit** on the weighted vocabulary ⇒ ~25–100 CPU-h for the grid, niced + serialized (the draft-1 "~2–6 h CPU" total presumed instance-level fitting and was off by ~an order of magnitude — B5) |
| Cross-family matching + nulls (1,000 perms) | CPU | ~1–2 h |
| Joint matching + nulls | CPU | ≈4–11 CPU-h if dense at 16,384 atoms × 1,000 permutations (m10); the registered path assumes the **CSR-sparse matmul** stated explicitly in §6.1, which brings it under ~2 h; GPD tail fitting adds minutes |
| Region co-localization (Layer-B patch SAE on cached stage-B tokens) | **4090**, GPU-light | ~1–3 h |
| Saturation estimators + 2,000 bootstraps | CPU | ~1 h |
| Indicator classification (§9) | CPU | ~1–2 h |
| **Caption generation for R (60k × 2 = 120k captions)** | **5090** (gemma-4-12B is 32 GB-only); Qwen may take the 4090 once AIM drains | **≈24–40 GPU-h** (B7 — the draft-1 "12–22" implied 5.5–10k captions/GPU-h against the internal ≈5k/h anchor on an 8B, and gemma-4-12B is ~1.5× e4b's compute); band re-costed by the §5 pilot's measured throughput |
| **Caption generation for P (4k × 2 = 8k captions)** | same | ≈1.5–2.5 GPU-h |
| **Molmo2 annex (10k, optional)** | 4090 (7B fits 24 GB) | ≈2–4 GPU-h |

**The entire analysis side is CPU.** The only GPU cost this design adds is caption generation for
R, P and the optional Molmo annex — which is precisely the part that must be authorized before
the campaign launches, because it cannot be added afterwards without re-running the campaign.

### 12.4 Sequencing against the existing 5090 queue

```
NOW (CPU, no v2 data needed)
  ├─ build + selftest units.py / lexicon.py / joint.py / saturation.py / legc_stage3.py
  ├─ run B1 + B2 → CONCEPT_/SATURATION_/JOINT_BATTERY_CERTIFIED markers
  └─ re-point the stale phase-6 legc_vocab_probes gate (D7) at the real instruments

AFTER WSF p0.4b CONTENT GATE, BEFORE STAGE [10]   (amended B1/C6 — the R/P freeze
  moved OUT of the NOW block: content_gate.parquet does not exist yet and
  landscape_score is not a manifest column)
  ├─ B8 feasibility arithmetic (route-A munis, frames-per-block, rare-strata reach)
  ├─ Q1/Q2 answered (R sizing, R_fit/R_test split, design cell)
  └─ freeze samples/caption_stratum_R.parquet + caption_prompt_ablation.parquet
     (via the archetype_samples.parquet append path, §2.1)

INHERITED PRECONDITION for stage [10] (B6): the launcher still passes
  `--models qwen3.5,gemma4-e4b` and MODELS has no `gemma4-12b` key — the
  VLM_REFRESH_PLAN.md §141–145 registry patch must land first, since R/P
  ride the same launch.

5090 QUEUE (strictly one job at a time, unchanged in order)
  7B kNN (running)
   → VLM §5 pilot   ── ADD: unit-extraction parse-contract probe on pilot captions;
   │                          500-frame prompt-ablation mini-arm; report L1-machinery
   │                          smoke on pilot volume
   → SAE fits (2–4 GPU-days, checkpoint/resume)
   → caption campaign  ── ADD: stratum R (60k×2) + arm P (4k×2) to stage [10] scope;
                              stage [11] region captions unchanged
   → (4090, opportunistic) Molmo2 annex; Layer-B patch-SAE scoring on stage-B tokens

AFTER CAPTIONS (CPU)
  units → lexicon(embed/fit/stability) → cross-family match → tiers
        → saturation(estimate/curves/residual)
        → joint(build/match/colocalize/coverage)      [needs SAE codes]
        → legc_stage3 classify --unit concept          [+ --unit atom, same module]
        → rollup + deliverables
```

Nothing here competes with the geometry lanes that currently own both GPUs.

---

## 13. DELIVERABLES

1. **Concept inventory of record** — `concepts_tier.parquet` (L1/L2/L3, badges, ceilings) with
   ID+exemplar citation and provenance-tagged labels.
2. **Bidirectional concept↔atom coverage matrix** — with the JOINT / VISUAL-ONLY / CAPTION-ONLY
   tiers, decile-stratified, ceiling-relative.
3. **The unnamed-visual-structure sheet** — powered VISUAL-ONLY T1 atoms with QC-gated exemplar
   montages: stable, representation-general visual content that two independent VLM families
   never volunteer language for.
4. **The unatomic-language sheet** — powered CAPTION-ONLY L1 concepts, split into distributed vs
   ungrounded, with their grounding and prompt-frame badges.
5. **Coverage report** — `Ĉ_T` and the coverage deficit with CIs, at both sampling units and
   the §7.2(c) ladder; accumulation curves with randomized-order envelopes (+ the held-out-stratum
   arm); extrapolation curve to the registered `t ≤ T` (≤2–3×T) limit (m2); FVU decomposition
   and the named unreconstructed strata;
   richness bounds in the estimator table with their caveats; **the stopping-rule verdict**, with
   the honest-alternative sentence filled in if not met.
6. **Residual pool + audit sheet** — the measured coverage failure, characterized.
7. **Granularity report** — the ladder, the nesting measurements, the two swept curves, and
   either a knee or the registered "no natural granularity" finding plus its documented
   convention.
8. **Prompt-frame report** — per-concept framed:minimal prevalence ratios with CIs.
9. **`concept_indicator_classification.parquet`** + the C0-tested findings-about-the-vocabulary
   tables from **both** sides + the power appendix + the fabric-vs-use figure with its
   supervision-coverage ceiling panel.
10. **Battery reports + certification markers**; the pass-1 free-text corpus with provenance.

---

## 14. FAILURE MODES AND THEIR DESIGNED-IN ANSWERS

| Failure | Answer |
|---|---|
| Coverage certified *because* frames are duplicated (twins turn singletons into doubletons) | block-level incidence estimators only; frame-level abundance estimators inadmissible; twin-duplication arm in B1 demonstrates the bias; dedup selector, never `is_duplicate_coord` |
| Accumulation curve flattens because of one lucky ordering | 2,000 randomized block orderings, median + 10/90 envelope |
| Coverage estimated on the constructed sample | stratum R; C never enters a coverage number |
| Prompt categories masquerading as emergent concepts | prompt-ablation arm P; `prompt-framed` badge; STOP list keeps prompt terms scoreable |
| Both VLM families hallucinate the same thing | cross-family consensus is insufficient by construction — grounding tiers, third leg, language-free SAE side |
| Verbose captions inflate everything | `max` intensity primary; caption length in the nuisance panel; `sum` reported alongside |
| Concept↔atom correlation without shared cause (extension≠intension) | within-block partial correlation, region-level co-localization on exact stage-B tokens, SAM3 escalation, WS3d causal hook |
| SAE tiles a continuum instead of enumerating it | stated up front (§7.1); dict size is a dial; ladder-wide reporting; no knee ⇒ registered finding |
| Atom count read as concept count (absorption/splitting) | absorption/splitting measured in both batteries; counts never quoted as measurements |
| Seed non-identifiability read as model-specificity | seed-stability prerequisite + seed ceiling on both sides |
| MiniLM's priors read as corpus structure | representation arm D (corpus-internal PPMI); cross-arm badge |
| Underpowered cells read as null findings | power prerequisite everywhere; C0-underpowered / VISUAL-ONLY-underpowered / L2-underpowered kept strictly separate |
| Residual quietly dropped | residual pool is a deliverable, re-clustered and inspected |
| A label becoming the concept's identity | ID+exemplar citation rule, provenance tags, mirrored from the atom and axis-number rules |
| Marker fires on a lane that failed | health-gate before documenting: artifacts present, rc=0, no failure-monitor entries |

---

## 15. DECISIONS TAKEN, AND WHY

1. **Stratum R is added and is a hard prerequisite for exhaustiveness.** Without a
   design-known random sample, no coverage estimator's assumptions are met and the only honest
   headline would be about the constructed sample. R must be captioned in the same campaign; it
   cannot be retrofitted.
2. **The caption side uses a sparse dictionary, not a partition.** It keeps the continuum
   reporting language honest, makes granularity a ladder rather than a K, and — decisively —
   makes the joint layer reuse the already-certified SAE §6 matcher verbatim instead of
   requiring a second statistical apparatus.
3. **A discrete clustering arm is still built, as a comparator and as the residual
   re-discoverer.** It is the field-standard object and the easiest to audit; it never assigns a
   tier.
4. **Two unit representations (MiniLM + corpus-internal PPMI-SVD).** A single external embedder
   would import its own priors into the step that is supposed to be corpus-driven; agreement
   across arms is evidence the concept is in the corpus.
5. **Cross-family consensus is implemented as the SAE matcher, not as string overlap.** Two
   families phrase the same content differently; behaviour on shared images is the only common
   ground — the same argument that forces activation-space matching across backbones.
6. **Molmo2 is one-directional**, mirroring AIM's registered asymmetry: a weaker/third instrument
   may falsify generality, never confirm it.
7. **Prompt-frame is measured rather than traded.** Changing the prompt would break consistency
   with QC calibration and stage-B; measuring the frame with a small ablation arm is cheaper and
   yields a publishable number.
8. **Headline exhaustiveness is a coverage deficit, not a richness count.** It is the only
   quantity that is bounded, estimable, and compatible with the never-quote-counts ruling — and
   with the literature, which supports no completeness certificate at all.
9. **Sampling unit is the spatial block, pinned concept-independently** (amended S4 — the
   draft-1 variogram-sizing rule is deleted as circular): a fixed 2.5-km design cell for the
   draw, a fixed 5-km inference block for estimation and nulls. The independence violation in
   this corpus is spatial, and the remedy in the primary literature is a change of sampling
   unit, not of estimator.
10. **Stratum R is never QC-filtered.** Filtering the random stratum would bias precisely the
    quantity it exists to estimate; QC becomes a covariate and a sensitivity arm.
11. **VISUAL-ONLY and CAPTION-ONLY are first-class deliverables**, each split into powered and
    underpowered, and CAPTION-ONLY further into distributed vs ungrounded via an image-derived
    probe — so "no atom partner" never silently means "not real".
12. **Indicator classification is one module for both object kinds** (`legc_stage3.py --unit`).
    One BH family discipline, one decoy-null implementation, one power prerequisite — and the two
    kinds are never pooled into a single count.
13. **Every analysis stage is CPU.** The design adds exactly one GPU cost (captions for R/P), so
    it can be built and certified now, in parallel with the geometry lanes that own both GPUs.
14. **The whole document is a pre-registration with marker-gated verdicts**, because the data it
    describes does not exist yet — which is the best possible time to fix the decision rules.

---

## 16. OPEN QUESTIONS FOR THE USER (genuinely user-level calls)

**Q1 — Authorize stratum R (≈6,000 2.5-km design cells × 10 frames = 60,000 frames × 2 models,
≈24–40 GPU-h on top of the caption campaign — the B7-corrected upper bound; the draft-1 12–22
band implied throughputs the internal ≈5k captions/GPU-h anchor does not support, and
gemma-4-12B is ~1.5× e4b's compute).** This is the load-bearing one. Without R, requirement 4
degrades to "coverage of the constructed sample", which is not a corpus statement. Sizing facts
(S1): R is drawn on the 2.5-km design cell; the **estimator unit is the 5-km inference block
and its count T ≈ 2,000 is fixed by Swiss geography** — it cannot be raised by captioning more
frames. A reduced R (e.g. 3,000 cells × 8 frames = 24,000) is a real option with a wider CI and
fewer blocks-with-data, but R cannot be zero and cannot be added later.
**Precondition (B8/C6): this question is answered only AFTER the WSF p0.4b content gate lands
and the B8 feasibility arithmetic is computed** (route-A qualifying municipalities,
frames-per-block distribution, rare-strata reach) — the registered binding order is
**p0.4b → B8 → Q1/Q2 → freeze R/P → stage [10]**. The answer also fixes the R_fit/R_test split
and the design cell (§2.1).

**Q2 — Authorize the prompt-ablation arm P (4,000 frames × 2 models = 8,000 captions,
≈1.5–2.5 GPU-h).** It is the only instrument that separates emergent content from the caption
prompt's elicitation frame — now registered verbatim as seven content elements plus the
"typology study" and "landscape character and condition" constructs (§4.7/R2). Declining it
means the `prompt-framed` badge cannot be computed, the §4.5 limitation (a) stays an unmeasured
caveat, and the S20 cross-prompt ceiling is lost. Q2 sits inside the same C6 binding order as
Q1 (P rides the same stage-[10] launch and the same cache-namespace code change, B3).

**Q3 — Molmo2 third-leg annex: 10,000 frames, a different size, or skip?** It buys
one-directional falsification of L1 concepts. Registered default is 10k; skipping is defensible
if the 5090/4090 queue is tight.

**Q4 — spaCy `en_core_web_lg` install into `baukultur_vpr` (network download, CPU-only,
pinned version + model hash).** The alternative is a VLM-based extractor, which would put a
generative model inside the extraction step and make the unit corpus model-dependent — I
recommend against it, but it is your call whether the dependency is acceptable.

**Q5 — Escalation policy if MiniLM fails the paraphrase-merge floor.** Options: (a) download and
register a stronger text embedder (bge/gte/e5-class); (b) proceed on MiniLM with the failure
published and the PPMI arm carrying more weight; (c) halt and redesign §4.2. Registered default
is (a) as an amendment.

**Q6 — May the language-only panel over the 13 unclassifiable indicators be published?** Caption
concepts can *name* social/use indicators that have no quantitative target. Publishing it is a
finding about the vocabulary's measurability; not publishing avoids any chance it is read as a
measurement. Registered default is publish-with-label; your call.

**Q7 — Stopping-rule thresholds.** Registered defaults: `Ĉ_T ≥ 0.95` (lower CI ≥ 0.90), run-rule
≤ 5%, residual ≤ 5%. These are ports from qualitative-saturation practice, not corpus-specific
truths; if you want a stricter or looser bar, it must be set now, before any curve is seen.

---

## 17. VERIFICATION STATUS (read before building)

**Verified this session (repo):** all interface claims about `caption_archetypes.py`,
`pole_terms.py`, `stage_b_patch.py`, `ws3d_causal_ablation.py`, `interrogation/sae.py` (confirmed
skeleton: `fit`/`stability`/`--selftest` only), `_run_wsf_v2.sh` output-dir map (`HUB =
outputs_v2_7b`), `LEGC_DESIGN.md` v1.1-FINAL, `design_sae_crossmodel.md`,
`legc_probe_supervision_registry.md`, `ANALYSIS_REFRAME.md` §5b/§5c, `VLM_REFRESH_PLAN.md` §5–§7.
**Verified environment:** `baukultur_vpr` has scikit-learn 1.8, scipy 1.17, hdbscan 0.8.42, numba,
umap, networkx, transformers 5.3, torch 2.12-dev — and **no spaCy / stanza / nltk / gensim /
sentence-transformers package** (hence Q4, and hence MiniLM via plain `transformers`). HF cache
confirms `all-MiniLM-L6-v2`, `gemma-4-12B-it`, `Qwen3.5-9B`, `Molmo2-O-7B`, `facebook/sam3`,
`clip-vit-base-patch32`; **no** SigLIP-2 / bge / gte / e5.

**Verified externally (methods research, this workflow):** the exhaustiveness apparatus of §7 —
the Chao–Jost coverage and extrapolation forms and the Chao2/iChao2/ICE/ACE formulas (verified
against Anne Chao's own `iNEXT` and `SpadeR` implementations), the `t ∝ log n` extrapolation
limit **as asymptotic theory only — NOT the operating bound, which is §7.3's `t ≤ T` (≤2–3×T);
the draft-1 use of `t ≲ log n` as an operating rule was dimensionally wrong (amended m2)**,
the spatial-aggregation and non-independence bias results, the qualitative-saturation
run-rule parameters and their empirical ranges, completeness-aware concept explanation, the SAE
dark-matter / feature-manifold / absorption / identifiability results, the absence of any
completeness metric in SAEBench, and the open-vocabulary residual-audit design. **One caveat
carried from that research:** the Braun & Clarke 2021 critique of saturation could not be
retrieved and must be verified before it is quoted anywhere.

**NOT externally verified this session:** the concept-induction methods sweep did not complete
(the research lane was blocked, and the session's web-search budget is exhausted). Consequently
the *specific method choices* in §4.1–§4.4 — sparse dictionary over unit embeddings as primary,
co-association-stabilized HDBSCAN as comparator, PPMI-SVD as the independence arm, MiniLM as the
embedder — are argued here from the project's own precedents and from the statistical
requirements of §6/§7, **not from a verified 2026 literature comparison**. Registered obligation
before build: run that literature check (open-vocabulary concept induction / caption-side concept
discovery / text-SAE and topic-model comparisons, 2025–26), record it as a §14 decision entry or
an amendment, and note that the §6/§7 apparatus is method-agnostic — it consumes a
`[rows × concepts]` sparse matrix, so a better-evidenced inducer can be swapped in without
touching the joint layer, the batteries, or the stopping rule.

## 18. REGISTERED DOWNSTREAM LANGUAGE ANALYSES (user-approved 2026-08-07: "can we do them all" — yes, all eight)

Registered together with the **two-layer sampling decision (option a, user 2026-08-07)**: the
random spatial stratum R (background layer — coverage denominator, contrastive base rates,
selection-proof indicator evidence) PLUS a **region-targeted naming pass** over the
dimensionality-differentiated regions once the dimension field exists. Budget split across the
two layers is decided with caption sizing (post-geometry, §2.1 deferral). All analyses below
consume the SAME caption corpus + concept matrix — marginal cost is analysis, not new caption
campaigns, except where noted. Conventions carried: scene-level estimand; 31 indicators as the
only target vocabulary; terms emerge from analysis and are classified after the fact; capture
caveats attach to every geographic claim.

1. **Linguistic continuum test.** Run the certified continuum-vs-archipelago instruments
   (H0/EOM/clusterability, same code paths) on the scene × concept incidence matrix. Verdict
   concordance with the embedding-side verdict = cross-MODAL generality of the continuum;
   discordance is a finding, not a nuisance. Depends: concept matrix only.
2. **Nameable vs ineffable directions.** Two-way regression concepts ↔ manifold position:
   per-direction language predictability (which visual structure carries words) + the
   complement (structure with NO language). Test whether indicator-linked directions
   concentrate in the nameable part. Depends: concept matrix + the registered axis/frame
   adequacy gate for any axis-resolved statement.
3. **Concept geography.** Kriged incidence field per consensus concept; per-concept spatial
   structure (autocorrelation, boundary sharpness). PREREGISTERED OVERLAY: the language-border
   geometry (Röstigraben) — does described character shift where the field model found sharp
   visual boundaries? Depends: concept matrix + the existing kriging machinery.
4. **Narrated gradients.** Caption frames sampled ALONG geodesic paths; locate linguistic
   change-points; test coincidence with the perceptual-edge (gradient) field. THE ONE ITEM
   THAT ADDS CAPTION VOLUME (a small targeted path sample — sized with the caption budget).
   Depends: the geodesics instrument landing first.
5. **Concept richness vs dimensionality.** Coverage-rarefied concept richness per spatial
   block vs the local-dimension field: is geometric complexity perceivable/describable?
   Regions rich in geometry but poor in language get FLAGGED for the naming pass, not
   force-named. Depends: concept matrix + dimension field.
6. **Season vs substance.** Concept incidence decomposed by capture month: permanent character
   vs transient state; feeds nuisance accounting. Depends: concept matrix only.
7. **Tourist/local attention fields (AMENDED 2026-08-07, user: where-not-what).** The
   Flickr/Commons pool is NOT uniformly landscape imagery (even the gated subset is noisy),
   so photo CONTENT is never analyzed. The photographs are evidence only of WHERE observers
   chose to photograph: classify owners tourist/local/undetermined via the registered
   span-in-region heuristic, build the two attention fields from photo coordinates, and read
   landscape character AT those places from the main corpus's concept + geometry fields
   (produced by analyses 1–5, main corpus only). Because content is irrelevant, the FULL
   geotagged harvest qualifies (~0.9M records + pool remainder), not just the content-gated
   core subset — a large power gain. Disciplines: count owner-visits per place, never raw
   photos (burst ≠ attention mass — the scene-level lesson); the primary object is the
   tourist-vs-local CONTRAST field (shared accessibility effects largely cancel in the
   ratio), with an accessibility-covariate lens reported beside it. Still a statement about
   observers, never merged into landscape-character claims. Depends: flickr metadata harvest
   (already complete) + concept/geometry fields at those places.
   **Literature obligation FULFILLED 2026-08-07** (`v2/attention_fields_litcheck.md`, cited
   throughout). Verdict: consistent with the Fischer rule family (his rule verified verbatim)
   and its statistical successors; our extensions (kriged contrast field, visual-geometry
   association) conflict with nothing. Two attribution corrections adopted: the 30-day span
   convention originates with **Girardin et al. 2008** (predates Fischer — cite both);
   García-Palomares 2015 used **Panoramio**, not Flickr. **Adopted design parameters:**
   counting unit named **photo-user-days (PUD)**, cite Wood et al. 2013; pre-registered
   **sensitivity grid** span × radius = {21, 30, 60 d} × {10, 25, 50 km} (no canonical
   precedent for any single choice; no ground-truth validation of span rules exists in the
   literature — the field's honest weak flank, stated as a limitation); **minimum-activity
   floor**: < 2 active days ⇒ undetermined, and undetermined is NEVER folded into either
   class; **era stratification** pre/post-2019 with contrast-stability reporting (documented
   Flickr decline; claims framed as attention during the corpus window); kriged field
   resolution reported against the ~10 km empirical reliability floor, PUD counts treated as
   non-Gaussian before kriging; **metadata-only + aggregate-only outputs** (Di Minin et al.
   2021 GDPR guidance). Novelty note: no Fischer-style tourist/local study of Switzerland
   was found — this analysis appears to be the first.
8. **Evidence-grown indicator vocabularies.** Post stage-3: per indicator, the cloud of terms
   empirically co-locating with it (contrastive salience vs the background layer). The expert
   indicator stays the target; the data furnishes its ground-level description — vocabulary
   classified after the fact per the standing ruling.

Sequencing: 1, 3, 6 unlock at caption-corpus completion; 2, 5 additionally gate on the
frame-adequacy check and dimension field; 4 gates on geodesics; 7 on the flickr sub-corpus;
8 on stage-3. None precede the geometry program (unchanged binding order).

## 19. UNIFIED-SPACE CONCEPT SCORING (registered exploratory instrument, user-elevated 2026-08-08)

**Motivation (user assessment, recorded):** unified/early-fusion single-stream multimodality
(Gemma 4's encoder-free design) is plausibly the direction of the model class; Gemma is an
early specimen and deserves first-class instrumentation — with the honest qualification that
adapter designs (Qwen: ViT+adapter; Molmo: encoder+connector) remain competitive and that
adapter models develop a functional shared image-text geometry in mid layers (unification is
a matter of degree; Gemma has it natively from layer 0).

**Instrument.** Model-INTERNAL concept-presence scoring: a concept phrase's embedding scored
against per-frame (and per-patch) internal image states within the SAME model — generation-free,
continuous, spatial. Run on the ablation's 3,000 pilot frames for ALL THREE models (per-model
internal spaces; extraction layer(s) registered per model), yielding the cross-architecture
comparison: **does the unified space track grounded concept presence better than adapter
internals?** Validated against the Molmo pointing gate + the human audit; anisotropy hygiene
(radius calibration, hubness/CSLS) applies per space.

**Guardrails (hard):** (i) NEVER the consensus space — concepts are defined only in the
external validated text-embedding space; internal scores are per-model channels, badged;
(ii) single-model priors stated on every output; (iii) uses: concept-presence verification at
scale, the patch-level bridge to SAE atoms (do DINO-space atoms align with VLM-internal
image-text geometry?), and the nameable-vs-ineffable represents-vs-says distinction;
(iv) exploratory until its validation battery passes — then eligible for campaign-scale
scoring with status recorded. Labeled a methods contribution (no published precedent for the
three-architecture internal-geometry comparison on identical frames known to us).

## 20. FRONTIER-MODEL AUDIT CHANNEL (registered optional validation channel, user 2026-08-08)

Frontier API models are admissible as AUDITORS, never as instruments: small-n validation
work only, where nothing downstream builds on the output and instrument identity therefore
does not matter. Admitted uses: adjudicating cross-model disagreement samples, spot
quality-checks of campaign captions, second opinions on the human-audit subsets.
Hard limits: no corpus-scale generation or embedding; no role in concept definition,
consensus, coverage, or any registered metric; every use logs model name + date + prompt
verbatim (an unpinnable model's output is dated evidence, not an instrument reading);
outputs badged `frontier-audit` wherever surfaced. Rationale: buys frontier quality at
audit scale without breaking a single registration (see the local-vs-frontier analysis,
recorded 2026-08-08).
