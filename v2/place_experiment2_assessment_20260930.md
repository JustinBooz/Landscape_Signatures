# Experiment 2 (corrected evaluation generation `place_eval_v2`) on Biel/Bienne: assessment of the main run (2026-09-30 21:13; provider hold-outs still running)

Reader output: `v2/place_experiment2_report_20260930.md` (regenerated when the hold-outs finish). Run:
`graph_pipeline/outputs_v2_vitl/attention_lane/place_model/exp2_biel_U8E8_20260930/main` (7,425 outer-test rows in 134
blocks, 500 m blocks, 15 m same-sequence buffer, zero shared identities or pixel hashes between test and fit; instrument
corrections F42–F44 applied; the refit receipts of the first regime are void, F44). Every number below is copied from the
reader; intervals are block bootstraps over the 134 test blocks on identical rows.

## 1. What the corrected evaluation shows (main run)

**Withheld depth on the fixed mask (heads; deviation R² against inner-train per-cell means; matched-exposure refit):**

| condition | trained heads | matched-exposure heads |
|---|---|---|
| full | 0.969 [0.967, 0.970] | 0.973 [0.971, 0.974] |
| attention reassigned in training | 0.968 | 0.971 |
| relations reassigned in training | 0.963 | 0.971 |
| geometry only (no content) | 0.927 [0.923, 0.932] | 0.934 [0.930, 0.938] |
| content scrambled across images in training | 0.927 | 0.932 |
| content + nuisance prior (no position, no geometry) | 0.909 [0.902, 0.916] | 0.915 [0.908, 0.922] |
| content only | 0.876 | 0.906 |
| nuisance only | 0.362 | 0.363 |
| untrained encoder | −2.800 | 0.008 |

Paired differences of the full model on identical rows (matched-exposure heads; image code in brackets):

| full minus … | withheld depth, heads | image-code depth |
|---|---|---|
| content + nuisance prior | +0.057 [+0.052, +0.064] | +0.042 [+0.036, +0.047] |
| geometry only | +0.038 [+0.036, +0.041] | −0.063 [−0.068, −0.058] |
| content scrambled in training | +0.041 [+0.038, +0.043] | −0.045 [−0.050, −0.039] |
| relations reassigned | +0.002 [+0.001, +0.003] | −0.003 [−0.008, +0.001] |
| attention reassigned | +0.001 [+0.001, +0.002] | −0.002 [−0.006, +0.003] |

**Image-code depth (exposure-neutral ridge probe from the scene code):** geometry-only 0.804 > content-scrambled 0.785 >
full 0.740 ≈ reassigned controls 0.742 > content-only 0.706 ≈ content + nuisance 0.698 > untrained 0.638 > nuisance-only
0.590. Full minus prior 0.042 [0.036, 0.047].

**Positional audit of the visual features:** a linear probe recovers the cell index from the aligned content vector at
0.914 (chance 0.016), from an atom bag at 0.713, and at 0.664 nonlinearly after removing the linear positional subspace.

**Directed relations, withheld pairs (balanced accuracy):** from raw features alone, geometry features predict the depth
relation at 0.886 (majority 0.378), content features at 0.753; the full model's code reaches 0.883 / 0.740 / 0.872 for
depth / occlusion / touch, the prior 0.851 / 0.722 / 0.871.

**Perturbation sensitivity of the full code (over the inter-scene median):** arrangement reassignment 0.41, content
replacement 0.82, geometry replacement 0.50; prior 0.00 / 0.98–1.00 / 0.00 by construction; untrained 0.02 / 0.08 / 0.32.

**Descriptor compression and pattern stability:** PCA of the full code retains 0.955 at K = 32 (mixture-only depth
R² 0.689, residual-only 0.064); pair-latent patterns match across training halves at 0.844 (PCA) / 0.838 (sparse) against
a null of 0.118 (max 0.130). Certified fitters recovered the known-rank inputs (pass).

**Within-sequence smoothness ratio** 1.43 (full) against 1.13 (untrained); independent-capture persistence is
**unsupported** in this generation (no independently verified corresponding views).

## 2. Reading

1. **Withheld depth is largely reconstructable without arrangement learning.** Visible geometry alone reaches 0.934; the
   content prior reaches 0.915 because the aligned content vectors carry cell position (0.914 linear) and depth cues; the
   untrained encoder's image code already scores 0.638. The full model adds about 0.06 over the content prior and about
   0.04 over geometry-only or content-scrambled training, with tight intervals: a real but small margin.
2. **Relational supervision gives no depth gain on these scores.** Reassigning relations or attention during training changes
   withheld depth by 0.001–0.006 and image-code depth not at all. This says the depth scores do not draw on the relational
   supervision; it is not evidence that relations are useless (Goal 12, 2026-09-30 22:44): the relational capabilities are
   tested by the withheld-relation probes and, for the full-resolution stage, by recurrence and retrieval.
3. **The full model's code retains less depth than the geometry-only model's** (0.740 vs 0.804) and responds to content
   replacement (0.82) twice as strongly as to arrangement reassignment (0.41). The scene code is content-dominated.
4. **Recurrence measured here is descriptor compression.** The 32-dimensional PCA of the code and the stable pair latents
   say the code is low-dimensional and reproducible, not that arrangements recur; recurrence across independently supported
   observations remains unsupported (no verified correspondence).

## 3. Status of the earlier conclusions

| experiment-1 conclusion | status after experiment 2 |
|---|---|
| observed-vs-typical depth beyond a prior ("met") | **qualified**: survives as a 0.057 [0.052, 0.064] margin under matched exposure and 0.042 [0.036, 0.047] at the code; most of the retention is geometry reconstruction and content-borne position |
| arrangement sensitivity (0.45 vs control 0.00) | **qualified**: reproduced at 0.41 vs 0.00, but content replacement (0.82) and geometry replacement (0.50) move the code more; the untrained encoder's 0.02 shows the number needs training but not arrangement |
| recurrence (relational summary reconstruction) | **withdrawn as a recurrence claim**; kept as descriptor compression (0.955 at K = 32; stable pair latents 0.84 vs null 0.12) |
| transfer across providers | **survives, and the margin grows**: with each provider held out as the outer test (model fitted on the others), matched-exposure withheld depth full / prior = Apple 0.967 / 0.896 (full − prior +0.071 [+0.068, +0.074], 14,783 rows), Google 0.974 / 0.812 (+0.162 [+0.156, +0.167], 9,420), Mapillary expansion 0.970 / 0.898 (+0.072 [+0.062, +0.081], 6,529); image-code depth full / prior 0.743 / 0.685, 0.797 / 0.631, 0.681 / 0.655. The content prior's trained heads collapse on an unseen provider (Google −0.459) while the full model holds 0.97: the content-borne position cue is provider-specific, the explicit geometry pathway transfers (hold-outs complete 05:29) |
| within-sequence consistency as persistence | **withdrawn**: it is smoothness along a capture (1.43 vs 1.13 untrained); independent-capture persistence unsupported |
| depth gain from relational supervision | **not found** on the depth scores (reassignment controls equal the full model); not read as relations being useless |

## 4. Untested

Provider hold-outs (running); independent-capture correspondence (needs verified pairs, contract
`biel_retrieval_evaluation_contract_20260930.md`); the retrieval / contextual-comparison usefulness (no human
judgments; `human_validation: not_run`); anything at native resolution.

## 5. Necessary before the larger (full-resolution) pilot

1. Report the arrangement margin as full − geometry-only (+0.038 [+0.036, +0.041]) and full − content-scrambled
   (+0.041 [+0.038, +0.043]) in the reader's verdict table, not as full − prior; the registration's Q1 rule is amended to
   this bound.
2. A content representation that does not carry position (the aligned vectors recover the cell at 0.914): either a
   position-stripped content token (project out the linear positional subspace; the nonlinear residue 0.664 remains) or a
   reading rule that treats content-borne position as content.
3. Verified independent-capture correspondence before any persistence or recurrence claim (Apple 2021 / 2025 captures are
   in the acquisition for this purpose).
4. The comparison design of the full-resolution contract §5 (one factor per contrast) with this generation as the
   instrument; no reading of the 8 × 8 result transfers to 33 × 33 without arm A.

## 6. Recurring relational patterns on the main run (stage registered 23:43, receipt 23:49; `main/patterns.json`)

Overlapping dictionary of 256 patterns, 8 per pair, fitted on 400,000 inner-train pair latents of the full model. Against the
registered rules (registration Addendum 2):

| rule | receipt | verdict |
|---|---|---|
| 1 reproduction on held-out blocks | FVU inner-val 0.264, outer-test 0.263 (train sample 0.255); 256 of 256 patterns active on the test, median support 2.9 % of test pairs, none dead | passes |
| 2 overlap | 8.00 patterns per active pair, 100 % of pairs with two or more | passes by construction (BatchTopK fixes k; the rule does not discriminate and is noted as uninformative) |
| 3 provider / camera | 4.7 % of patterns provider-bound (concentration ratio ≥ 3; median ratio 1.38); image-level provider probe 0.862 from pattern profiles vs 0.853 from the content bag (majority 0.374) | passes (Δ 0.008 ≤ 0.05); note that provider is recoverable from content alone at 0.85 |
| 4 repeated frames | profile cosine 0.746 within a capture sequence vs 0.591 across sequences of the same block (11,179 / 50,350 pairs) | **fails** (gap 0.155 > 0.10): pattern profiles are closer along a sequence than across sequences of the same block; consecutive frames also share the scene, so this is capture-or-scene continuity, not separable here |
| 5 content–arrangement dependence | 48.4 % of patterns depend on both content and arrangement, 16.4 % content only, 25.4 % arrangement only, 9.8 % insensitive; active-set Jaccard under twins: arrangement-reassigned 0.24 < content-replaced 0.31 < geometry-replaced 0.38 | passes (≥ 0.25 depend on both) |
| 6 residual | depth-relation probe: pattern code 0.850, residual 0.685 (majority 0.378) | reported: the residual keeps relational detail the patterns do not explain |
| 7 stability | matched decoder cosine 0.654 between two independent training halves vs null mean 0.164, max 0.168 | passes |

Reading: on the 8 × 8 substrate the pair latents carry recurring, reproducible, overlapping patterns, about half of which
depend jointly on content and arrangement. What is not established: whether the within-sequence similarity is place
continuity or capture (rule 4 fails and the test cannot separate the two without verified independent captures), and whether
the patterns mean anything to people (`human_validation: not_run`). Compression alone was not read as recurrence: the
reproduction, dependence and stability rules are separate.

**Apple hold-out (dictionary fitted on the other providers' pairs, tested on Apple; `holdout_apple/patterns.json`, 23:51):** FVU
inner-val 0.239, outer-test (Apple) 0.295 — a gap of 0.056, **just over the 0.05 reproduction
rule**: patterns fitted without Apple reconstruct Apple pairs less well; 0 patterns dead on the test, median support
0.029; provider-bound share 0.000; dependence on both 0.477; stability 0.636 vs null
max 0.169; within- vs across-sequence cosine 0.707 vs 0.696 (rule 4 passes here: on Apple the capture
sequences are single drives, so the within/across gap of the main run comes from the other providers' sequences). Read: the
patterns transfer to an unseen provider with a measurable reconstruction loss.

**Inspection page (23:54):** `exp2_biel_U8E8_20260930/inspect/retrieval_24_queries.html` (24 outer-test queries ordered by the
disagreement between the full model's and the prior's neighbour sets, gallery = inner rows outside the query's block, evidence per
neighbour: shared atoms, agreeing depth relations, shared patterns, provenance). It shows evidence, not a judgment.

## 7. Baseline frozen (2026-10-01 05:39)

`exp2_biel_U8E8_20260930/BASELINE_FROZEN.json` records the sha256 of every partition (main and the three provider hold-outs:
37,824 rows each, 453 exact-duplicate rows excluded on the less protected side in every partition, zero shared identities or
pixel hashes between test and fit), every saved checkpoint, the code shas of the evaluation generation and the token dataset's
verification sha. Any later run on these rows can prove it evaluated the same observations under the same procedure. The
pattern layer on the Google and Mapillary hold-outs: held-out FVU 0.298 (Google, inner-val 0.237, gap 0.061: over the
reproduction rule, as for Apple) and 0.277 (Mapillary, inner-val 0.238, gap 0.039: within); 52 % and 57 % of patterns depend
on both content and arrangement; stability 0.639 and 0.655 against null 0.165.
