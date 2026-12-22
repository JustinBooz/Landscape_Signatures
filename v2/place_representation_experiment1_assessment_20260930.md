> **2026-09-30 17:20:** the independent review (`place_experiment1_independent_review_20260930.md`) and F42 (`results_1_audit.md`) void the recurrence, depth-retention, persistence and latent-dictionary readings below and mark the prior comparison and provider hold-out as developmental; the registered failures and engineering facts stand. The corrected instrument is experiment 2 (`place_representation_experiment2_registration_20260930.md`). Kept as the record of what was read at 16:30; do not cite §2–§4 numbers without the F42 qualification.

# Experiment 1 on Biel/Bienne and Zürich: what the place code holds, what recurs, what transfers (2026-09-30)

Registration: `place_representation_experiment1_registration_20260930.md` (+ Amendment 1, fold groups). Contract:
`place_representation_contract_20260930.md`. Numbers: `v2/RESULTS.md` (2026-09-30) and the reader output
`v2/place_experiment1_report_20260930.md`, both from the run receipts under
`graph_pipeline/outputs_v2_vitl/attention_lane/place_model/`. Nothing here is a human-relevance result (`human_validation:
not_run`), and no configuration is a recommendation.

## 1. What was run

The smallest registered configuration (cells as tokens, d = 64, two encoder layers, K = 16) on the verified city substrate
(243,517 photographs; Biel 15 km: 37,824; Zürich 5 km: 205,693), with the four withholding schemes, the prior mode, the
composition-only and scrambled-training controls, the relation- and attention-reassignment controls, the range variants,
the no-attention variant, three provider hold-outs at Biel, and both cross-city transfers with frozen encoders and frozen
dictionaries. Folds are 500 m blocks; validation frames with a same-sequence training neighbour within 15 m are excluded
(Amendment 1: the registered capture-merge rule left two groups at Zürich). Biel runs take 5.4 minutes, Zürich runs 23
minutes on one card.

## 2. Registered criteria, one line each

- **Arrangement sensitivity: not met.** Swapping the arrangement of a scene's own content moves the code by 0.45 (Biel)
  and 0.46 (Zürich) of the median distance between different scenes; the composition-only control gives 0.00 and the
  scrambled-training control 0.12. No scene moves beyond the inter-scene median, so the registered majority rule fails. The
  code distinguishes arrangement, but scenes differ from each other far more than a scene differs from its rearrangement.
- **Content sensitivity: the same number.** For a permutation-invariant set encoder, permuting content among the cells is
  the inverse of permuting positions among them; the two registered tests are one measurement. A future registration
  needs a different content test (for example replacing content with another scene's content at the same layout).
- **Invariance: met** (10⁻⁷).
- **Observed versus typical: met in every run.** With the observed context the model recovers withheld cell positions at
  0.998 / 0.999 and withheld log-depth with error 0.092 / 0.083; the prior head, which sees content only, reaches 0.886 /
  0.900 and 0.492 / 0.379. The code therefore holds the observed arrangement, and most clearly its geometry.
- **Local retention: reported.** From the 64-d image code a ridge recovers band shares at 0.96 / 0.95, the 8 × 8 cell
  log-depth grid at 0.82 / 0.82 and the 64-d relational summary at 0.80 / 0.82. The composition-only code gives 0.86 /
  0.83, 0.78 / 0.79 and 0.68 / 0.68. The eight-part comparator of the registration is absent: the downstream instrument
  cannot yet load a city (§5).
- **Compression: reported.** At rank 32 the code keeps 0.96 / 0.93 of its variance and 0.79 / 0.80 of the depth structure;
  at rank 8, 0.64 / 0.58 and 0.72 / 0.74. Sixteen non-negative latent patterns alone keep 0.40 / 0.36 of the depth
  structure and none of the band shares.
- **Recurrence: met.** A 16-pattern dictionary fitted on training blocks reconstructs the measured relational summary of
  held-out blocks at R² 0.93 / 0.95; a composition-only 16-pattern code predicts that summary at 0.00, the full 512
  composition shares at 0.24 / 0.32. The relational regularities are not a restatement of what is present.
- **Cross-city transfer: met both ways.** The six Biel-trained encoders applied unchanged to Zürich give a position gap
  of 0.13 and retention 0.95 / 0.83 / 0.80 (Zürich-trained: 0.10 and 0.95 / 0.82 / 0.82); the Zürich encoders on Biel
  give 0.12 and 0.96 / 0.80 / 0.80 (Biel-trained: 0.11 and 0.96 / 0.82 / 0.80). The frozen relational dictionaries
  reconstruct the other city at 0.94 and 0.91. Provider hold-outs at Biel (Apple, Google, Mapillary) stay within the fold
  range.
- **Cross-capture persistence: reported.** Same-sequence frames are 1.40 / 1.46 times as similar as same-block frames of
  other captures; the composition-only code gives 1.39 / 1.35, so the persistence is mostly content-borne.
- **Distance organisation: no measurable difference.** Removing the soft ranges or moving their centres to 1.5 / 20 m or
  3 / 45 m changes no test beyond the run-to-run spread. On this substrate the personal / action / vista organisation is
  not doing measurable work; continuous depth carries it.
- **Negative controls behave.** Reassigning relation labels sends the relation heads to chance (0.83 / 0.49 / 0.67 against
  0.21 / 0.32 / 0.26) and moves nothing else; reassigning the teacher attention sends only the attention head to chance
  (0.229 against 0.037); the no-attention variant is indistinguishable from the full model on every other test.

## 3. Two things the numbers force into the reading

**Content tokens carry position.** A composition-only model, which never sees positions or geometry, places withheld
cells at 0.978 at Biel (0.733 at Zürich) and its prior equals its masked accuracy. The per-cell aligned vectors come from
a vision transformer whose features embed the patch position, and the atom codes derive from the same features. What the
contract calls "content" is therefore content-at-a-position, and the position head's success is not evidence of learned
arrangement. The arrangement-specific share of the code is the full-minus-composition margin: band shares +0.10 / +0.12,
relations +0.12 / +0.14, depth +0.05 / +0.03, and the depth gain under the observed context (0.09 against 0.49 / 0.38).
A position-free content channel (atoms only, or vectors with the positional component projected out) is the clean way to
test arrangement beyond content, and it is the first design change to consider.

**The gap statistic can mislead.** The scrambled-training control has a larger masked-minus-prior position gap (0.41)
than the full model (0.11), not because it holds arrangement better but because its prior collapses to 0.015 while the
full model's prior is already 0.89. Masked and prior values must always be read side by side, as the report now prints
them.

## 4. What this establishes before wider training

Learned reliably on this substrate: recovery of the observed arrangement, chiefly geometry, from a 64-d code; relational
regularities that recur across blocks and across the two cities beyond composition; an encoder that transfers between Biel
and Zürich and across providers without retraining; retention through compression to 32 dimensions. Not established:
that the code separates arrangement from content-at-a-position (§3), that the soft ranges add anything, that the latent
pattern dictionary is a usable object (its non-negative factorisation does not capture a signed latent: R² 0.12 / −0.01),
or anything about human relevance. The registered arrangement-sensitivity rule was too strong for a code that also has
to separate scenes; the measured 0.45 with a 0.00 control is the number to carry forward, and the rule should be
re-registered against the composition-only control rather than the inter-scene median.

## 5. Deviations and gaps, stated

- Amendment 1 (fold groups) was registered before any city result was read; the excluded validation shares are 0.6 % and
  3.1 %.
- The downstream instrument per city (the eight-part comparator for retention) was oom-killed twice on Biel alone: its
  loader reads every shard's full tables before filtering by city. Deferred until it has a column-projected, per-shard
  filtered loader.
- One control run (relations reassigned, Biel fold 0) died on a device-side gather assertion in its first epoch; the
  rerun with host-side index checks on every batch passed with the checks silent, so the fault was transient (the third
  such event under long CUDA jobs, see the memory record of 2026-09-05).
- The Zürich run started under the registered grouping (two groups) was stopped unread and its outputs discarded.
