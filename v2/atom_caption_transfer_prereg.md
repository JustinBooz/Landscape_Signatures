# Atom caption descriptions on held-out creators

Registered 2026-09-23 before computing the transfer outcomes defined here. This is a
bounded extension of `atom_evidence_extension_prereg.md`, not semantic admission,
significance testing, a new caption campaign, or an image-part classifier. Existing
eight-atom results remain unchanged. Those atoms have already been examined; this
split does not turn the earlier exploration into independent confirmation.

## Question and scope

Do exact measured caption terms associated with an atom on one set of creators
retain their signed association on a disjoint set of creators? The same-family
comparison tests transport of a caption description. Evaluation in the other caption
family is a separate language witness. Neither establishes that the named object
occupies the atom's firing region, or that it causes the response.

All 32,768 converged ViT-L region atoms remain eligible, including rare, generic,
within-STL, source-specific and geographically unsupported atoms. No geography,
DINO.txt rank, semantic word list, presumed landscape category, or geographic score
selects the candidates. The output is measured-term evidence with explicit missing
and contrary observations, not a count of validated landscape atoms.

The primary population is exactly the corrected caption pilot's **13,374 native
Mapillary photographs**: physical deduplication by lowest native global index before
eligibility, valid decode and regional response, and known actual sequence and
creator. Use the frozen full-dictionary response extraction and its UID/native-row
identity receipt. Preserve the original 35,825-image selector metadata and exclusion
accounting. This caption-selected population is not a national probability sample.
Reweighting cannot recover unknown selection probabilities or unseen image contexts.

Gemma4 and Molmo2 retain their separate existing term-presence matrices. Expansion
and sequence retain their separate route tables; they are collection routes within
one Mapillary capture family, not independent providers. Exclude a missing caption
only from its family, before recomputing that family's weights. Do not add captions
or silently refresh the frozen term cache for this experiment.

## Whole-creator split, frozen before outcomes

Use seed **20260924** and canonical creator-ID strings from the validated metadata.
For each creator compute SHA-256 over UTF-8 bytes of
`atom-caption-transfer|20260924|<creator_id>`. Interpret the first eight digest bytes
as an unsigned little-endian integer; its least significant bit assigns **0 to
discovery** and **1 to validation**. The assignment is global across both routes,
caption families, responses and seasons. Every image, sequence and physical image
of a creator stays in its assigned side. No rebalancing, seed search, creator swap or
redraw follows support or outcome inspection.

First persist the assignment, exact eligible row IDs and UID ordering, route/family
support, and input hashes without inspecting atom-term effects. Empty sides or
insufficient contributors are unsupported, not a reason to change the split.
Caption matrices and regional responses may then be read under that frozen receipt.
The holdout is with respect to this term-nomination computation; repository data
and the original review panel have previously been explored. No claim of untouched
confirmatory data or calibrated confidence is made.

## Responses and unchanged estimands

The primary response is the certified **mean over all valid regions**, including
valid zero coefficients in its denominator. The valid-region **maximum** is a
separate sensitivity. Do not blend or rescale the two into one score. Keep signed
covariance, response and term variance, slope and standardized association as in the
corrected pilot. Use its numerically centered implementation and exact constant
guards, with strictly positive denominators and no absolute variance floor.

For each split × route × family, each actual sequence receives equal weight within
its creator and each image equal weight within its sequence. Average creator-centered
covariances and variances equally over all creators, including constant creators.
At least two creators and positive response/term variances are required for the
standardized continuous statistic. A zero signed effect with positive denominators
is a defined result, not unsupported evidence.

ON means positive response; OFF means observed zero. Each arm separately balances
images within sequence, then sequences within creator. Average the within-creator
ON-minus-OFF term-prevalence difference over creators having both arms. An individual
sequence need not contain both arms. No-arm and one-arm cases retain explicit support
states. This observational contrast is not an intervention.

With nonnegative coefficients and the same valid regions, MEAN > 0 if and only if
MAX > 0. Verify identical CSR support and this invariant for every selected row and
atom before sharing the ON/OFF calculation. A mismatch is a contract failure to
resolve, not permission to use one response's arms for the other. Continuous MEAN
and MAX results remain separate.

## Deterministic term nomination

Nominate separately for every atom × route × discovery caption family using only
discovery creators. Keep the existing extraction's exact measured term strings;
no synonym merge, spelling edit, boilerplate removal, geographic-name substitution
or semantic filtering is introduced.

For each of three discovery statistics, retain up to the **ten largest strictly
positive** and **ten most negative** defined effects: (1) continuous MEAN association,
(2) continuous MAX association, and (3) the shared ON/OFF prevalence difference.
Ties use ascending exact Unicode term strings. For every truncated ranking, persist
a compact discovery-boundary audit: its cutoff effect, every exact string tied at
that cutoff, and which of those strings were retained. The full-dictionary profiles
use the full caption population; they are not claimed to be full discovery profiles.
The deterministic tie rule chooses which ten enter this bounded transfer panel.
A term must occur in discovery to be nominated. There is no minimum
image, sequence or creator support beyond the statistic's algebraic requirements;
rare nominations retain their support and may fail or be unsupported in validation.
If fewer than ten defined terms have a sign, retain only those available.

Union duplicate nominations but preserve every nomination metric, rank and sign.
This gives at most 60 nominated strings per atom × route × discovery family. The
nomination cap bounds the transfer calculation and presentation; it is not a
dictionary eligibility rule. The full-dictionary extension separately retains all
signed term profiles, including terms outside this panel.

Freeze and hash the nominations before calculating validation effects. Validation
data must not repair vocabulary, replace rare terms, choose another ranking metric,
fill missing nomination slots or alter displayed discovery ranks.

## Validation and reporting

Evaluate each nominated exact string on validation creators, first in its nominating
caption family, then separately in the other family on the same route. Preserve the
nominated response/statistic and report both continuous responses as distinct fields
where useful. Reciprocal Gemma4-discovery and Molmo2-discovery nominations remain
separate provenance paths even when they name the same string. Two caption models
viewing the same photographs are not independent physical acquisitions.

Report discovery and validation effects, signs, denominators, image/sequence/creator
support, creators with response variation, ON/OFF support, term prevalence and
atom–term joint support. Record term absence separately from missing captions and
undefined standardized effects. An exact string absent from a validation family's
captions has observed term prevalence zero; its continuous association is undefined
and its algebraically supported ON/OFF difference is zero. That is not evidence that
the corresponding visual object is absent, particularly across caption vocabularies.

For each nomination stratum, tabulate defined same-sign, opposite-sign, exact-zero,
and unsupported validation results with explicit denominators. Do not combine them
into a landscape score, impose an AND gate across families/routes, or equate sign
agreement with validated naming. Report original eight-atom results as previously
explored and retain failures. Local, seasonal or rare features remain eligible when
this particular caption sample lacks transfer support.

No p-values, confidence intervals or multiplicity-based admissions are produced.
If exact leave-one-creator-out sensitivities are added, restrict them to this frozen
finite nomination panel and report all defined/undefined omission counts. Their
min/max range remains a sensitivity, not a confidence interval. Do not run that
creator loop over every dictionary–vocabulary pair merely to reproduce a display
that consumes a bounded set of terms.

## Required known-answer and failure controls

The implementation must pass before production:

1. Stable whole-creator assignment across row order, routes, families and responses;
   no physical ID or actual acquisition crosses sides.
2. Changing validation captions or responses leaves discovery nominations unchanged;
   lexicographic ties and fewer-than-ten cases are deterministic.
3. Corrected pilot hand oracles for hierarchical weights, signed covariance, exact
   constants, rare terms, missing arms and scale invariance are retained.
4. MEAN/MAX identical ON/OFF support, partial valid-region denominators and explicit
   missing responses; all 32,768 columns remain represented.
5. A creator-specific term/response relation with no validation transport remains a
   failure or unsupported result; a repeated known signed relation transports.
6. Opposite validation signs and caption-family disagreement remain visible; unknown
   exact strings do not acquire a fabricated synonym or positive validation score.
7. Response-constant creators retain the other variable's variance, and omitted sole
   varying creators produce the correct undefined sensitivity.
8. A synthetic dashboard co-occurring with a landscape term across both creator
   halves can pass the transfer statistic. The output must still carry only scene
   context evidence, not an automatic landscape or image-part label.
9. Permuting regional locations within each image preserves pooled MEAN/MAX and all
   term/geography statistics while destroying the proposed spatial attribution.
   This intended invariance certifies the limit: these statistics alone cannot
   validate a region mask.
10. Sparse/blocked calculation matches a dense small oracle, including negative
    covariance with zero raw atom–term co-occurrence, block boundaries, empty arms,
    immutable input identities, and refusal of stale resume checkpoints.

## Execution and interpretation boundary

Reuse the certified sparse response extraction and corrected pilot estimands. Do not
form frame×frame or atom×atom matrices. Share invariant term means/support, use bounded
atom/term blocks, and avoid billions of repeated vocabulary strings in long-form
tables. Persist compact matrices or exact sufficient statistics with shared vocabularies
and documented retrieval; no sparse representation may silently drop negative effects
that arise from centering. Benchmark before selecting concurrency, use the shared
memory gate, and write keyed atomic receipts for selection, nominations and evaluation.
Pin this registration, implementation, input products, row ordering, creator assignment,
term cache/extraction provenance and both response definitions. Preserve the original
corrected eight-atom generation intact.

Transported descriptions improve the reproducibility of the dictionary's language.
They do not resolve whether an individual activation is landscape content, camera
equipment, contextual leakage or a mixture. That requires an independent localized
content/attachment witness. The existing capture-overlap and trajectory feasibility
products must be inspected before designing such a bounded occurrence test; this
registration does not authorize a new motion, pixel perturbation or caption campaign.
