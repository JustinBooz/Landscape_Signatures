> **ARCHIVED 2026-09-02** — superseded; kept for the record, NOT a live document. Current state: [`v2/README.md`](../README.md) · decisions: [`v2/DECISIONS.md`](../DECISIONS.md) · future work: [`v2/FUTURE_WORK.md`](../FUTURE_WORK.md).

# Target vocabulary for the language layer — RESOLVED 2026-08-05

## The rule

**If a term vocabulary is used as a target at all, it is the 31 Rodewald INDICATORS, strictly.**
(`indicators/List of indicators_v5_AM.csv` → `config/legc_vocabulary.yaml`.)

**No sub-terms.** The feature vocabularies that used to live in this file — 44 terms drafted
2026-06, 32 more drafted 2026-08-05 — were **synthesised by me**, and a synthesised sub-vocabulary
is not a principled target no matter how carefully it is argued. They are retired. They are not
inputs, not detection targets, and not a classification scaffold.

Why the indicators are different in kind, and the only admissible list:
* externally authored, with a published reference per indicator (Davos Declaration, LABES, Lynch,
  Gehl, Whyte, Kaplan & Kaplan, Carmona, Bentley, Spence …);
* each carries a written **definition** that the analysis can be held to;
* they are the **shared vocabulary of the parallel human-coding study**, so image-derived and
  human-coded readings are commensurable — which is the entire point of using them.

A list I write has none of those properties. It can only contain what I already thought of, and
its apparent coverage is an artefact of my blind spots. The 44 demonstrated this concretely: drafted
before the indicators existed, they missed everything social and functional, and only the indicator
definitions revealed the gap. The 32 replacements were written by the same author against the same
blind spots.

## The direction of inference

| ✗ retired | ✓ operative |
|---|---|
| define a vocabulary → detect those things → map to indicators | **concepts EMERGE from the analysis → classified against the indicators AFTER THE FACT** |

Binding consequences:
* Leg C derives concepts from the **patch embeddings** and open VLM description. It is a discovery
  route and must not be reduced to scoring any list.
* An emergent concept with **no home in the indicator vocabulary is a finding about the
  vocabulary**, not noise to discard.
* Any coverage claim ("this indicator has an image route") is provisional until emergent concepts
  are actually classified against it. Nothing in the retired tables licensed such a claim.
* Never quote a term count as though it were a measurement.

## What survives from the retired mapping

Two decisions, because both are about how an **indicator** is measured — not about invented terms:

**D2 — Authenticity = a weighted LOCALIZABILITY score + the perceived reading from image/VLM
description.** Explicitly NOT a build-year/persistence route. The definition is *"perceived as
genuine, characteristic of the place, and rooted in its historical, ecological and cultural
context"*; localizability — how visually specific a frame is to its actual location (the s15
field) — measures that rootedness at full coverage, whereas build year is sparse, building-only
and silent about landscape.
  * Blocked on the **v2 s15 localizability field**, a WS1 step downstream of the kNN.
  * The pastiche problem is handled honestly rather than assumed away: a convincing pastiche in a
    visually distinctive place scores as authentic, which is what *perceived* authenticity means.
    We are not claiming verified provenance and must never word it as if we were.
  * **OPEN SUB-QUESTION (do not invent):** how the localizability score and the perceived
    component are weighted, and whether they combine into one number or stay two. Ask first.

**D4 — Weather/light is residualised out of every other indicator, AND reported as an explicitly
PARTIAL "Environment" channel.** Partial is not a hedge: Environment is multisensory (Spence 2020;
the definition names noise), and sound, smell and temperature are not image-derivable. Any
Environment number carries that limit in its label, not in a footnote. The residualisation itself
is the v1 capture lesson — the leading axis there was ~80% viewing direction within-place.

## Retired, deliberately not reproduced here

D1 (dropping sign-uncertain feature→indicator links) and D3 (adding 32 feature terms, grouped
H–N separate from A–G) were decisions **about the synthesised vocabulary** and lapse with it.
The retired term lists are kept only as historical record in
`config/legc_vocabulary_INVENTED_SUPERSEDED.yaml` — **that file is a record, never an input.**

One observation from the retired work is worth keeping, as a question rather than an answer:
writing it out suggested that Readability/legibility, Appropriation, Interactions/activity/vitality
and Functional compatibility may be poorly served by frame-level imagery. That is a hypothesis to
TEST against emergent concepts, not an established coverage gap.
