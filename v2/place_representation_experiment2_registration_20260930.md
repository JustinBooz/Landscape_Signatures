# Experiment 2 (evaluation generation `place_eval_v2`): corrected evaluation of the place code on the existing 8×8 Biel inputs (registered 2026-09-30 16:55, before any new outcome was read; user directive of 16:30 in DECISIONS)

Supersedes nothing retroactively. Experiment 1 (`place_representation_experiment1_registration_20260930.md`, RESULTS
2026-09-30) keeps its registered failures and its receipts; its evaluation defects are recorded in
`results_1_audit.md` (F42) and in `place_experiment1_independent_review_20260930.md`. This generation re-asks the
questions with corrected instruments on the same token cache (`place_model/tokens_scene_graph_cities_U8E8_20260929`,
Biel rows, 8 × 8 cells, top-32 atoms per cell, layer-12 parts). Zürich is a diagnostic only. The first pilot's code is
left untouched; the new code lives in `graph_pipeline/attention_lane/place_model/eval2/` and cites this file.

## 1. Partitions (fixed before training; saved as `partition.parquet` with an overlap audit)

Units are 500 m blocks. Per seed: **outer test** = 20 % of blocks, never used for any choice; the remaining blocks are
split 80 / 20 into **inner train** and **inner validation**. Every choice (checkpoint epoch, atom vocabulary, top-512
composition atoms, normalisers, dictionary scaling and penalties, probe regularisation) uses inner train and inner
validation only. Test rows with a same-sequence frame within 15 m in inner train or inner validation are dropped from
every test statistic (the Amendment-1 buffer, now applied to the outer test). The audit records, per split pair: shared
`global_index` (must be 0), shared `pixel_sha256` (exact duplicates; must be 0 after removal), sequences present on both
sides and the number of their frames within 15 m of the other side, panorama pairs (`sample_key` id pairs) split across
sides, and provider counts. **Provider hold-out**: the held-out provider is the outer test; inner train / validation come
from the other providers only, so the held-out provider never selects a checkpoint.

## 2. Compared models (identical outer-test rows; same fixed masking schedule, seeded)

| model | inputs | trained on |
|---|---|---|
| full | content (atoms + aligned vectors), position, geometry, camera | the four withholding schemes as in experiment 1 |
| content + nuisance | content, camera (provider, FOV knowledge, frame, horizon flags); position and geometry withheld everywhere | the same losses; this is the **separately trained prior** with the same budget (epochs, width, optimiser) |
| content only | content; camera zeroed | as above; isolates the provider / camera contribution |
| geometry / position only | position, geometry, camera; content withheld everywhere | same losses (content heads then predict from geometry) |
| missingness / capture only | camera and the per-cell validity / tier / unknown flags; content, position and depth values withheld | same |
| untrained encoder | full inputs, random initialisation, no training | — |
| scrambled training | full inputs; positions + geometry permuted among each training image's cells | same |
| relations reassigned / attention reassigned | full inputs; the respective labels permuted among eligible pairs in training | same |

The composition-only model of experiment 1 is renamed here: it was content + nuisance.

## 3. Questions, estimands, controls, reading rules

**Q1 Observed arrangement beyond a trained prior.** Estimands on outer-test cells under one fixed mask schedule (30 % of E
cells, seeded): withheld position accuracy and grid distance, withheld log-depth error on metric-tier cells, from (a) the
full model's cell + context heads, (b) the content + nuisance model's heads (the fair prior), (c) the content-only model,
(d) the geometry-only model (for depth: from positions and the other cells' depth). Reported **separately**: predictions
from the 64-d image code alone (ridge / logistic fitted on inner train). Paired block-bootstrap intervals (500
resamples) of the full-minus-prior difference. Rule: the interval of (a) − (b) excludes 0 in the favourable direction
for depth; position is reported with the positional audit (§4) beside it and no rule is applied to it.

**Q2 Depth retention with correct baselines.** For the image-code probe and for the heads: the score is R² of the
**deviation of each cell's log-depth from the inner-train per-cell mean**, plus the same after removing the per-image
median (scale-free layout), plus pairwise ordering accuracy among valid cell pairs of the same image (sampled, ≤ 64
pairs per image), plus mean absolute log error on metric-tier cells only. Baselines reported on the same rows: per-cell
training mean (score 0 by construction), per-image median layout, geometry-only model, content + nuisance model. Unknown
depth is a separate binary target (AUC); it is never encoded as a value. Rule: none; curves and paired differences.

**Q3 Recurrence of content-bearing relations, separated from descriptor compression.** Evidence table per image and
layer (`relations.py`): for every ordered part pair (a, b): part content (mean aligned vector of the part's cells and its
atom activation sums), directed labels (depth order a-nearer / b-nearer / indeterminate / ineligible; occlusion
a-occludes-b / b-occludes-a / none / undetermined / ineligible; touch true / false / unsupported), directed attention
a → b, and per-image eligible and unknown counts per relation. Invariance tests: consistent renumbering of parts and
token row reordering leave the canonicalised table unchanged (exact). Estimand: **withheld relationship prediction**:
logistic probes fitted on inner-train pairs predict the directed labels of outer-test pairs from (a) the full model's
pooled part latents, (b) content-only pair features (both parts' content), (c) geometry-only pair features (part
positions, sizes, depth medians), (d) nuisance only; reported as balanced accuracy, per-class recall, confusion matrix,
support counts, majority-class baseline, and paired block-bootstrap differences (a) − (b) and (a) − (c). Rule: (a)
above (b) with the interval excluding 0 is "arrangement information beyond content in the relations"; (a) not above (c)
means the geometry teacher alone explains it. **Descriptor compression** (the experiment-1 relational-summary
reconstruction) is kept only under that name, as a property of the descriptor. **Pattern stability**: dictionaries of
pair latents fitted on two disjoint halves of inner train (and two seeds) are matched by Hungarian assignment on
cosine; the mean matched cosine and its null (random rotations) are reported. **Recurrence across independently supported
observations**: no independent correspondence evidence exists in this generation; reported as **unsupported**.

**Q4 Arrangement and content sensitivity as distinct tests.** (i) Arrangement reassignment: positions + geometry
permuted among a scene's own cells (as before). (ii) **Content replacement**: the content tokens of a scene replaced by
those of another outer-test scene at the same cell indices, geometry and positions kept. (iii) Geometry replacement:
the scene's positions + geometry replaced by another scene's, content kept. Each distance is reported over the inter-scene
median and, for every model, beside the untrained encoder and the content + nuisance model; paired bootstrap. Rule:
none on the share; the experiment-1 criterion stays failed in its generation. These are engineering controls; they do
not validate physically plausible scenes or retrieval.

**Q5 Positional information in the visual features.** Linear probe (cell index from the aligned vector alone; from atom
bags alone) and a nonlinear probe (two-layer MLP) after projecting out the linear positional subspace, all fitted on
inner train and scored on outer test. Reported as accuracies against chance (1 / 64) and against the full model's prior.
No position-free channel is assumed; the numbers say how much position survives each treatment.

**Q6 Certified pattern fitting.** Before any real-data dictionary is read: synthetic known-rank inputs (non-negative
shares of rank 4 at scales 1 and 100; signed rank 4 with noise) must be recovered by the chosen fitters at held-out R² ≥
0.9 with the correct rank; fitters compared: NMF with inner-validation-tuned scaling and penalty, PCA, and sparse
signed dictionary learning. Real-data dictionaries are then reported with reconstruction / retention curves at K ∈ {8,
16, 32, 64}, stability across seeds and halves, and the residual retained (its own retention curve). A fitter that fails
certification is not used.

**Q7 Persistence.** Within-sequence smoothness: pairs of same-sequence frames within 15 m (≤ 200 sampled pairs per
sequence) against pairs of same-block frames from other captures, where the block is each frame's own; reported as a
ratio with sequence-level bootstrap for every model. Independent-capture correspondence: **unsupported** in this
generation (no verified corresponding views); the stronger claim is not made.

**Q8 Uncertainty.** Every test statistic keeps its per-observation values (`predictions/*.npz`, keyed by
`global_index`), and every difference between models is a paired block-bootstrap interval over outer-test blocks (500
resamples, seeded). Run minima / maxima are not intervals and are not reported as such.

## 4. Budget and sequence

First pass: one seed, one outer split, Biel only, the models of §2 at the experiment-1 configuration (d = 64, two layers,
25 epochs, patience 4 on inner validation); the provider hold-out for Apple, Google and Mapillary; every test of §3.
Expand to three seeds only if the first pass runs clean. Zürich only as a diagnostic afterwards.

## 5. What this generation cannot show

Human relevance (`human_validation: not_run`); useful compositional retrieval (a separate, fixed, blinded evaluation is
being prepared); persistence across independent captures; anything about the 33 × 33 field or new atoms. A negative or
unsupported outcome is acceptable and will be recorded as such.

## Implementation status (2026-09-30 17:40; code `place_model/eval2/`, battery 11 / 12 with one skip)

Built and smoke-tested end to end on the pilot cache (CPU): partitions with audit, nine conditions, fixed mask schedule,
depth scores with baselines, directed relation tables (renumbering and row-order invariance exact on real Biel rows),
withheld-relation probes, positional audit, certified dictionary fitters (known-rank recovery R² ≥ 0.999 for NMF at scales
1 and 100, PCA and sparse signed), perturbation tests, within-sequence smoothness, paired block bootstraps, reader-ready
receipts with per-observation arrays. First Biel pass launched 17:23 on card 0 (partition: train 24,207 / validation 6,052 /
test 7,532 rows, 33 test rows buffered; audit: 0 shared identities or pixel duplicates between test and fit; 80 sequences on
both sides with 33 frames within 15 m, all buffered). **Correction at 17:38, before any prior-mode result was read as a
result:** under the new schedule the prior modes' position and geometry heads were never trained (their masks were empty),
so the content + nuisance model scored 0.03 on withheld positions (chance 0.016) while experiment 1's equivalent trained
those heads on every cell; `train2.py` now trains the withheld-group heads on every E cell for the prior modes and the
content heads on every cell for the geometry-only mode; the affected receipt was discarded and the run resumed (the full
model's receipt, produced under the unchanged full schedule, stands; the run directory carries `code_note.json`).

**Correction at 18:00 (F43, user's seven findings; before any conclusion was accepted).** Withheld-depth scores of the heads
are restricted to the fixed mask; part centroids use the cell index (token-order invariant) and the canonical key carries
the geometry; exact pixel duplicates are removed on the less protected side and the audit raises on any residual leak;
relation differences are balanced-accuracy differences bootstrapped over blocks on identical pairs; missing observations
are dropped, never imputed; the full-resolution comparison isolates one factor per contrast; correspondence needs
independent visual / geometric verification; the ledger matches on provider family. The Biel run was stopped, its
pre-fix receipts set aside (`superseded_20260930_1800/`), and relaunched reusing the saved encoders (the training set is
unchanged by deduplication; the validation copy of a duplicate is the one excluded) with the head-refit stage.

**Implementation correction 2026-09-30 21:05 (F44).** The matched-exposure head refit is performed in the evaluation regime (per-batch withholding mask at the evaluation rate; position-head pass with `m_position = u`, geometry-head pass with `m_geometry = u`; supervision on u only for every condition, so supervised-cell counts are matched). The first refit receipts, taken with position and geometry withheld everywhere, are void.

## Addendum 2 — recurring relational patterns (registered 2026-09-30 23:43, before any pattern receipt is read; directive 23:37 priorities 3–4)

**Instrument.** An overlapping sparse dictionary (the certified BatchTopK fitter, m = 256 patterns, k = 8 per pair, 30 epochs,
≤ 400,000 inner-train pairs, standardised on inner train) over the full model's directed pair latents
([p_a, p_b, p_a·p_b, p_a − p_b] for the 56 ordered part pairs whose parts both exist); each pair keeps its residual. Fitted on
inner-train pairs only; every number below is on the outer test (held-out 500 m blocks, sequence-buffered) unless named.

**Reading rules (fixed now).**
1. *Reproduction*: outer-test FVU within 0.05 of inner-validation FVU, and ≥ 50 % of patterns active on ≥ 1 % of test pairs;
   otherwise the dictionary describes the fit rows, not recurring structure.
2. *Overlap*: mean active patterns per pair ≥ 2 and ≥ 30 % of pairs with two or more; otherwise the layer behaves as a
   partition (types), which the directive forbids as a forced outcome.
3. *Provider / camera*: a pattern is provider-bound when its top provider's share among its activations is ≥ 3× that
   provider's base share; the share of provider-bound patterns is reported, and the image-level provider probe from pattern
   profiles must not exceed the probe from the content bag by more than 0.05 balanced accuracy (else the patterns carry
   acquisition, not place).
4. *Repeated frames*: within-sequence profile cosine minus across-sequence (same block) cosine ≤ 0.10; larger gaps mean the
   patterns encode the capture.
5. *Content–arrangement dependence*: a pattern depends on a factor when ≥ 50 % of its test activations vanish under that
   twin; the shares of patterns depending on both content and arrangement, on content only, on arrangement only, and on
   neither are reported. The claim "content-bearing relational patterns" needs the depend-on-both share ≥ 0.25; content-only
   patterns are atoms of appearance, arrangement-only patterns are layout templates; neither is the claimed object.
6. *Residual*: the depth-relation probe from the residual is reported beside the probe from the code; residual retention is
   the scene-specific detail the patterns do not explain, kept, never discarded.
7. *Stability*: Hungarian-matched decoder cosine between two independent training halves must exceed the null maximum.

Failing any rule is reported as such; no rule is tuned after the receipt.

## Addendum 3 — registered before any receipt (2026-10-01 11:01; directive 10:49 items 2, 3, 5)

**Item 2, independent-group pattern replication.** Groups: the inner-train 500 m blocks are split into two disjoint groups
(balanced on block count, every photograph's pairs in one group); a pattern dictionary (256 patterns, k 8, the certified
BatchTopK fitter, standardisation from each group's own pairs) is fitted on each group independently; both are compared on
the shared outer-test pairs by (i) Hungarian-matched decoder cosine and (ii) agreement of active-pattern sets after matching
(Jaccard over test pairs). *Fitting repeatability* (same group, two seeds) is reported separately from *independent
recurrence* (two groups). Control: the same procedure on composition-preserving arrangement-reassigned pair latents (positions
and geometry permuted within each image before the pair latents are formed; content fixed). Three fixed seeds (0, 1, 2).
Rule: recurrence is supported when the two-group matched cosine and activation agreement exceed the control's on every seed;
otherwise the patterns describe the fit rows or appearance.

**Item 3, the provider signal.** The provider hold-outs add the geometry-only and nuisance-only conditions beside full and
content + nuisance. Pattern survival across providers: within blocks that contain ≥ 2 providers, the pattern profiles of the
providers' photographs are compared (cosine of mean profiles) against the within-provider profile similarity in the same
blocks; verified corresponding views are used when they exist (none yet). Provider predictability from the pattern profile,
the scene code and the content bag is reported beside the retained content / arrangement measures; provider-predictive
information is never removed by rule (it may describe real differences in photographed environments).

**Item 5, what the pooled scene code loses.** From the same partition, ridge / logistic probes fitted on inner train and scored
on the outer test, from five representations: patch latents (the aligned content vectors per cell), part latents, the scene
code, the pattern expressions (image profile) and the pattern residuals; targets probed separately: content (top atom
presence per cell / image), position (cell index), depth order (pairwise ordering of valid cells), boundaries (exterior
boundary cells). Rule: the bottleneck is located at the first representation along patch → part → scene code where a
target's recoverability drops by more than its block-bootstrap interval; model changes (larger scene code, multiscale
pooling) are tested one at a time only after the bottleneck is located.

## Addendum 4 — registered before any receipt (2026-10-02 09:58; review of 09:55 in DECISIONS)

Sequence on the 30,000 matched rows, same partition and seed; B is the economical comparator, D the native baseline, A and C are
run where they cost minutes. Earlier results stand as records of the uncorrected generation (F50, unconverged C / D) and are not
contrasted with the new generation except where stated.

**S1, corrected supervision and convergence.** `presence_target` (F50) replaces the overwriting scatter. The full condition is
trained with the existing validation rule (inner-validation total loss, minimum improvement 1e-4, patience 4) under a cap of 200
epochs instead of 25. *Converged* = stopped by patience before the cap. Read-outs per arm: best epoch; the common-target probes
(8 × 8 and 33 × 33), identical-record relations and sensitivities against the 25-epoch run of the same arm (paired block
bootstraps) and across arms in **every ordered pair (B − A, C − B, D − C, D − B)**. No control condition is retrained in S1.

**Diagnostics, run on S1's models (and on the existing runs where marked).**
- *Content accessibility by stage.* Target: the cell's most active atom (256 most frequent + other), inner train → outer test.
  Representations: the aligned input vector (1,024); a dimension-matched projection of it that the model did not train (PCA to d
  fitted on inner train); the model's content projection; the fused token before the transformer; the token after the
  transformer. Decoders: balanced logistic and a small MLP (one hidden layer of 256). Reading: PCA-d ≈ input → capacity is not the
  limit; content projection < PCA-d → the learned projection discards content (training pressure); fused < projection → the
  fusion; post-transformer < fused → the transformer; MLP ≫ logistic at a stage → the content is present but not linearly
  accessible. A difference counts when it exceeds 0.02 balanced accuracy (the probes run on 40,000 / 20,000 sampled cells).
- *Spatial transitions (replaces the "boundary" label).* The earlier probe is renamed *exterior-mask edge*. New targets on cells
  whose four neighbours are all exterior: *surface-class transition* (a neighbour carries a different valid normal class),
  *depth step* (a neighbour's log-depth differs by more than 0.35), *part transition* (a neighbour carries a different part
  label). These are transitions in measured geometry and in the part partition; they are not semantic boundaries between buildings,
  vegetation, ground or openings, for which no per-cell target exists, and nothing is claimed about those.
- *Recurrence, corrected.* Fixed seeds per group; decoders compared in one feature space (each group's decoder rescaled from its
  own standardisation to the pooled inner-train standardisation); the rule of Addendum 3 is unchanged (observed > control on
  matched cosine and activation agreement on every seed). Rerun on A, B, C, D of the existing generation and on S1; the 2026-10-01
  recurrence table is replaced by the rerun.
- *Objective gradients.* Per head, the gradient norm on the shared encoder parameters (embedding, fusion, transformer) over 40
  training batches, at initialisation and at the selected checkpoint, per arm. Reported as shares; no rule, it informs S2.
- *Provider as an input choice.* Condition `full_noprovider` (provider index removed from the camera vector; FOV, FOV variant and
  gravity / geometry provenance kept; note that the gravity source "Apple recorded rig" still identifies Apple) on arm B in S1,
  on D only if B shows an effect. Read-outs: provider predictability from the scene code and pattern profile, cross-provider
  profile similarity within mixed blocks, and the common-target and relation scores against `full` (paired). Improvement =
  lower provider predictability and higher cross-provider similarity with common-target and relation scores inside their
  intervals.

**S2, one content-preservation modification**, chosen after S1's stage probes and gradient shares are read, registered as
Addendum 5 before it is trained (candidates named by the review: balanced positive / negative atom loss with stronger content
weight and aligned-vector reconstruction; a residual content pathway if the objective change is insufficient). It must keep the
arrangement read-outs (sensitivity to arrangement reassignment, relation probes) inside their intervals.

**S3, encoder seeds.** The decisive comparison (D against B under the S2 configuration, or S1's if S2 changes nothing) on three
encoder seeds, same partition.

## Addendum 4a — the stopping rule of S1, amended before any S1 outcome is read (2026-10-02 10:58; F51)

S1 was launched at 10:08 under the existing validation rule (patience 4, minimum improvement 1e-4). Its first two training curves
showed that the rule stops on noise: the validation loss is computed under freshly sampled masks every epoch (± 0.01 from epoch to
epoch) while the loss declines by about 0.002 per epoch late in training. Arm C stopped at epoch 15 (1.302) where its 25-epoch run
had reached 1.284 at epoch 24 from the same trajectory; arm B, identical through epoch 15 to its 25-epoch run that stopped there,
ran to epoch 30 (1.259) and was still declining. "Stopped by patience before the cap" therefore did not establish convergence, and
the arms were left unequally trained. S1 was stopped at 10:56 (arm D at epoch 17, arm A not started); its runs are void
(`s1_biel_*_noisystop_void`) and nothing from them is reported.

**S1b** replaces it with stop rule v2: validation under the same masks every epoch; the checkpoint with the lowest validation
loss is kept; training stops when no epoch has improved the reference by 0.001 for 8 epochs; cap 200 epochs. *Converged* =
stopped by that rule before the cap; the record states `stopped_by`. Every other clause of Addendum 4 is unchanged.

## Addendum 5 — S2, the one content-preservation modification, registered before it is trained (2026-10-02 11:59)

**Evidence read (S1b arms B and C, corrected and stopped by rule v2 at best epochs 30 and 24; the existing generation's four arms).**
Top-atom balanced accuracy by stage, S1b B / C: input 0.595 / 0.592, PCA-64 0.568 / 0.621, content projection 0.534 / 0.547, fused
token 0.273 / 0.270, after the transformer 0.261 / 0.263 (MLP 0.231 / 0.225). Gradient shares on the shared encoder at the selected
checkpoint, B / C: relations 0.50 / 0.52, geometry 0.28 / 0.26, position 0.13 / 0.13, all content heads 0.064 / 0.067, atom presence
under 0.01. Corrected supervision and convergence changed none of this. Code reading: the three content heads are applied only to
cells whose content is **withheld**; no term asks a token to keep content it can see.

**Modification (one).** `retain_content`: on a random 2,048 visible exterior cells per batch, the existing heads must return the
cell's own aligned vector (cosine loss) and its atom presence (binary cross-entropy with positives and negatives averaged
separately) from [token, scene]. Weights 1.0 each, chosen from a measurement on S1b B's checkpoint: at weight 1 the two new terms
carry a gradient norm of 1.03 on the shared encoder against 1.18 for the three relation heads together (2.38 for all registered
heads), i.e. about 30 % of the total, where content now holds 6 %. The withheld-content terms, every other head, the architecture,
the partition, the seed and stop rule v2 are unchanged. No residual pathway in this step.

**Runs.** Arm B first. Arm D after its S1b read-outs, if they show the same picture (post-transformer top-atom accuracy at least
0.10 below the content projection, and content gradient share under 0.15); otherwise S2 is not run on D and the difference is
reported.

**Rules, per arm, against the S1b full model of the same arm (paired block bootstraps on identical rows where applicable).**
(a) *Content kept:* post-transformer top-atom balanced accuracy (balanced logistic) rises by at least 0.10. (b) *Arrangement kept:*
withheld relations (depth order, touch, occlusion; identical records, balanced accuracy) and the image code's common-target depth
(8 × 8 and 33 × 33) each have a paired lower bound of at least −0.01; the scene code's sensitivity to arrangement reassignment
falls by no more than 0.05. The transition probes and the recurrence table are reported without a rule.
Outcomes: (a) and (b) → S2 becomes the configuration for S3 (three encoder seeds, D against B). (a) fails → the residual content
pathway is registered as the next step. (a) holds and (b) fails → one rerun at half the retained weights, then report.

## Addendum 6 — S2's outcome on arm B and the residual content pathway, registered before it is trained (2026-10-02 12:49)

**S2 on arm B (retained-content supervision, objectives only) against S1b B, paired on identical rows: both rules fail.**
(a) Post-transformer top-atom balanced accuracy 0.261 → 0.360, +0.099 (rule: at least +0.10); it closes about a third of the gap to
the content projection (0.567). (b) Common-target depth −0.019 [−0.022, −0.016] (8 × 8) and −0.018 [−0.020, −0.015] (33 × 33);
occlusion −0.005 [−0.013, +0.001]; depth order −0.005 [−0.007, −0.004]; touch −0.004 [−0.004, −0.003]; sensitivity to arrangement
reassignment −0.091 [−0.094, −0.087] (allowed fall 0.05). Recurrence: S1b B met the every-seed rule (3 of 3), S2 B did not (1 of 3).
The objective change alone buys content at the expense of configuration. Per Addendum 5 the residual content pathway is next, and
arm D's S2 run is not started (its branch was stopped at 12:37 before launch).

**Residual content pathway (`--arch content_skip`).** The content projection is added to the fused token, around the fusion MLP
(x = fuse(content, position, geometry) + camera + content); withheld cells carry the content placeholder, so nothing withheld can
leak; no parameter is added and no head changes. Two variants on arm B, same partition, seed and stop rule v2:
**S2b** = the pathway alone with the registered objectives; **S2c** = the pathway with the retained-content supervision of S2
(weights 1.0). S2b isolates the architecture; S2c tests whether the two together are needed.

**Rules, each variant against S1b B (as Addendum 5):** (a) post-transformer top-atom balanced accuracy up by at least 0.10;
(b) relations and common-target depth with paired lower bounds of at least −0.01, arrangement sensitivity down by no more than
0.05. **Selection for arm D:** the variant that meets (a) and (b); if both do, the one with the higher post-transformer content;
if neither does, no arm D run is started and the table is put to the user. Arm D then trains the selected configuration once,
and S3 (three encoder seeds, D against B) uses it.

## Addendum 7 — width diagnostic on arm B, registered before it is trained (2026-10-02 13:16)

**Why.** S2 (objectives) and S2b (residual pathway) raise token content by different means (after the transformer 0.261 → 0.360
and → 0.390) and shift the pooled scene code the same way (unpaired first reads: image-code depth −0.018 / −0.019, sensitivity to
arrangement reassignment −0.09 in both, occlusion −0.005 / −0.017), while the tokens' own transition probes stay level (depth step
0.836 → 0.846 / 0.840). The shared pattern suggests that content and geometry compete for the 64 dimensions of the token and of
the pooled code. The review's first point asks to separate insufficient capacity from training pressure; this run does that.

**Runs (arm B, same partition, seed, stop rule v2, registered objectives).** Width 128 instead of 64 (`--d 128`; tokens, pooled
code and head inputs; atom embedding unchanged): **W** = the S1b configuration; **Ws** = W with the residual content pathway.
Diagnostic only; neither is a selection candidate by itself.

**Reading.** Rules (a) and (b) of Addendum 5 are applied to Ws against W (equal width, so the image-code probes are
dimension-matched). If Ws meets both at width 128 while S2b fails (b) at width 64, the trade-off is capacity; if Ws fails (b)
again, it is not capacity alone. Both are also listed against S1b B and S2b B for scale, without a rule (different code widths).
The outcome and its cost for arm D (dense attention at width 128) go to the user with the four-way table before any arm D run.

**Outcome of Addenda 6 and 7 (2026-10-02 14:19).** No configuration met rules (a) and (b) together at either width (S2, S2b, S2c
at width 64; the pathway at width 128 against plain width 128). Per Addendum 6 no arm D run is started; the four-way width-64
table, the width table and arm D's measured cost at width 128 go to the user, who chooses the configuration of S3 (or a pooled-code
redesign first). Results in `RESULTS.md`.

## Addendum 8 — the pooled code's formation on arm B, registered before it is trained (2026-10-02 14:23)

**Why.** Every content-keeping variant (Addenda 5–7) cost the single attention-pooled scene code depth read-out and occlusion at
either width, while the tokens' own geometry probes did not move; width did not remove the cost. The remaining hypothesis on the
code side: one softmax over cells forms one weighted mean, and once tokens carry content, that one mean is dominated by content.
**Change (one): multi-head attention pooling, K = 4 (`--arch pool_heads=4`).** pool_q and pool_k(h) are split into four blocks
of 16; each head has its own softmax over cells and averages its own block of the tokens; the blocks are concatenated. The code
keeps 64 dimensions and **the parameter set is unchanged** (K = 1 reproduces the registered pool exactly; tested), so comparisons
with the width-64 runs are dimension-matched.

**Runs (arm B, width 64, same partition, seed, stop rule v2):** **P4** = S1b with 4-head pooling; **P4s** = P4 with the residual
content pathway (`content_skip`).

**Rules (Addendum 5 (a) and (b)).** P4s against S1b B: content up by at least 0.10 after the transformer, and the pooled code's
read-outs (common-target depth 8 × 8 and 33 × 33, identical-record relations: paired lower bound ≥ −0.01; arrangement sensitivity
down by no more than 0.05). P4 against S1b B isolates the pooling (reported without a rule). If P4s meets both rules it becomes a
candidate configuration for arm D and is added to the options before the user (no arm D run without the user's choice); if not,
the pooled code's formation is not the cause either, and that is reported. The every-seed recurrence rule is reported, not used
for selection.

## Addendum 9 — local particularity (Goal 13 priority 3), registered before any receipt (2026-10-02 14:33)

**Question.** Do the shared recurring patterns form reproducible, distinctive local combinations, beyond content and beyond the
arrangement-reassigned control, without forcing types or discarding unusual views?

**Material.** The corrected, converged full models (S1b; arm B first, then arm D) and their fitted pattern layers (256 patterns,
k 8); all 30,000 matched rows (descriptive; the outer-test-only version is reported beside it); 500 m blocks of the partition;
capture units = the block-local part of a capture (Mapillary sequence, else provider × month).

**Three profiles per view, scored identically.** *Pattern profile* (max activation of each pattern over the view's part pairs,
256); *arrangement-reassigned pattern profile* (the same pattern layer applied to the view encoded with positions and geometry
permuted within the image, content fixed); *content profile* (shares of exterior cells by top atom over the run's 512 pinned atoms
+ other). Block profile = capture-balanced mean (each capture unit weighted equally).

**Eligible blocks:** ≥ 20 views and ≥ 4 capture units.

**Reproducibility.** Each block's capture units are split into two halves (20 seeded splits, balanced by view count); each half's
profile is compared with every block's other half (cosine). Read-outs: top-1 identification of the own block, median rank, and
the own-half margin (own cosine minus the mean cosine to other blocks), averaged over splits; chance top-1 = 1 / eligible blocks.
**Rule:** local combinations are *reproducible beyond the control* when the pattern profile's own-half margin exceeds the
arrangement-reassigned profile's, paired over blocks (block bootstrap, 95 % interval above 0); the content profile is reported
beside both (a block can be reproducible through what is there rather than how it is arranged).

**Distinctiveness.** Per block, cosine distance between its profile and the city profile; null = capture units shuffled across
blocks with the number of units per block kept (200 shuffles); per-block p-value, Benjamini–Hochberg at 0.05; read-out = share of
eligible blocks distinctive, per profile type. Per distinctive block, the five patterns with the largest log ratio (block share
over city share) that point the same way in both halves of every split, with support counts.

**Unusual views are kept.** Per view, the pattern residual (share of the standardised pair latent the pattern layer does not
reconstruct, averaged over the view's pairs); block medians; the top 1 % of views by residual listed with their blocks. Nothing is
clustered into types; nothing is dropped.

**Reporting.** Engineering (the stage and its receipts), empirical findings (the three profile types side by side), and the
statement that no human judgment is involved, in separate paragraphs.

## Addendum 10 — resumed under the user's go, registered before any receipt (2026-10-12 13:08; user 12:57)

**Context.** Before the full-data fit (278,751 admitted rows, extracted in the cloud on 5 October), the user asked whether the
inputs suffice; the reading was that the inputs do, and the recipe loses content at the fusion step (Addenda 5–7). The user's go
of 12:57: run the pooled-code test, use the 4090 between geography worker fits, zero the order-only metric depth weight.

**Addendum 8, executed as registered, on one card.** P4s, then P4, sequentially on card 1 (4090). The geography worker is held at a
fit boundary (its unit stopped right after a fit is written) and relaunched with its recorded properties when both trainings and
their post-hoc stages are done; common targets and the contrast then run on CPU. Rules, rows, seed, stopping rule and post-hoc
stages are Addendum 8's (driver `scripts/one_off/_run_pool_heads_B_4090_20261012.sh`).

**Order-only depth (recipe change, not a comparison).** Order-only depth is reliable in order, not in metres, yet carried weight 0.1
in the metric log-depth regression. New opt-in `--loss-opts order_only_metric_weight=0` (absent = 0.1; test `OrderOnlyDepthWeight`).
It enters the full-data fit's recipe. P4 and P4s keep 0.1, so their contrast with S1b B and S2b varies only the pooling.

**Full-data fit recipe.** If P4s meets Addendum 5 rules (a) and (b): residual content pathway + four-head pooling + order-only
weight 0, at width 64 on the native 33 × 33 tokens (both options are accepted by the cloud trainer's `arch` and `loss_opts`). If
not: the pooled code's formation is not the cause either, and the user chooses what the scene code prioritizes; no full-data fit
starts before that choice.

**CPU work in parallel (no GPU):** the cross-capture correspondence check (retrieval contract §8, as registered there); unaligned
against language-aligned part vectors (design registered before its receipt); an audit of the cells the 8 × 8 exterior mask
excludes; the sustained shuffled read rate of the restored training bundle on EXTERNAL_1 (sets whether the full fit needs a
local copy).

## Addendum 11 — unaligned against language-aligned patch vectors, registered before any receipt (2026-10-12 13:23)

**Question.** The full-data archive keeps the language-aligned (DINO.txt head) vector per patch and the unaligned backbone vector only
per part and per image. Does the unaligned patch vector carry information the aligned one lacks? The 30,000 development rows hold
both per patch (`DISK_3/biel_native33/tokens`, `al_q` and `raw_q`, same pixels), so this is answerable without extraction.

**Population.** All 30,000 development images; 24 exterior cells per image drawn with seed 20261012 (cells with `e_cell`), about
720,000 patches. Inputs, each standardised on the training folds: aligned (1,024), unaligned (1,024), both (2,048).

**Read-outs.** One linear read-out family for every target, so the comparison is like for like: ridge regression (continuous) and
ridge classification on one-hot targets scored by balanced accuracy (classes), penalty chosen by inner validation from
{1, 10, 100, 1,000, 10,000}; five folds grouped by 500 m block. Targets: (1) log-depth on metric and rough cells (R²); (2) surface
orientation class (known classes); (3) horizon class; (4) cell position (1,089 classes); (5) provider (a nuisance: higher is
worse). After the correspondence check: (6) at the inlier cells of established pairs, whether the two captures' patch vectors are
closer than same-block patches of the other capture (AUC per input).

**Rule.** A difference counts above 0.02. The unaligned vector *adds information* when both − aligned > 0.02 on a geometry target
(1–3) or on (6); a gain on (5) is reported as a nuisance cost, (4) as context. If it adds information, the archive's per-part
unaligned vectors are tested next on the same targets at part level, and re-extraction is a user decision; if not, the aligned
vector suffices and nothing is re-extracted. Driver `graph_pipeline/attention_lane/place_model/eval2/raw_vs_aligned.py`.

## Addendum 12 — recipe v3 (`place_v3_20261012`), registered before it is built or fitted (2026-10-12 15:38; user's six decisions, same day)

**Why.** Content and arrangement competed inside one small representation, and the token and relation heads could succeed while
bypassing the scene code (Addenda 5–8). The user's decisions replace the search for a pooling variant with one versioned recipe.
Earlier runs stay as evidence and are not edited; the code is new (`graph_pipeline/attention_lane/place_model/eval3/`).

**1. Content protected from arrangement learning.** Each patch has a content representation c_i (64; atom bag + aligned vector) and
an arrangement representation a_i (64), linked by patch index. The arrangement pathway receives c_i through a stop-gradient, so no
geometry, position, relation, attention, scene or masked-content loss changes the content pathway; the content pathway is trained
only by content preservation on visible cells (atom presence, balanced; activations of present atoms; aligned cosine; 2,048 visible
cells per batch). Masked-content prediction remains, from a_i. The exact sparse atoms are passed through to every export beside the
latents, so compression is never the only record.

**2. The scene representation carries the arrangement.** Four full-width slots: slot s = Σ_i softmax_i(q_s · K_s[a_i, c_i]) V_s[a_i, c_i],
each 64-d with its own key and value maps (c_i stop-gradient; zero on content-withheld cells); scene code = the four slots, 256-d.
Four slots are a capacity choice, not discovered objects. A scene decoder receives only the scene code and a requested cell position
(its own position embedding) and reconstructs content (atom presence, aligned cosine) and qualified geometry (log-depth with
reliability weights, unknown flag, orientation, horizon, depth order) at 64 exterior cells per image; it has no patch-latent input.
Local heads read a_i only (no scene concatenation).

**3. Visual evidence without extraction.** Aligned vectors and atoms at every native patch (inputs and content targets). The archive's
unaligned part vectors (layer-12 partition, per part mean) are part-level reconstruction targets (cosine) from the part latents.
Acknowledged limit: this does not recover per-patch unaligned detail (Addendum 11). No atom retraining, no re-extraction.

**4. Teacher roles.** Geometry supervises spatial structure; atoms and aligned vectors supervise content. Continuous log-depth with
reliability weights metric 1.0, rough 0.5, order-only 0, none 0; order supervision on every tier with depth (metric, rough,
order-only): within an image, pairs of supervised cells whose log-depths differ by more than log 1.1, logistic loss on the predicted
difference (local head and scene decoder). The 2 m / 30 m range weights remain optional input summaries and an image-level band
target beside continuous depth. Teacher attention is kept as a predicted attribute of the part graph; its head reads detached part
latents, so it cannot shape the shared representation; the encoder's own attention is unconstrained.

**5. No acquisition identity in the encoder.** Camera input keeps fov known, crop horizontal field of view, horizon row known, horizon
row and MoGe pitch (columns 0, 1, 5, 6, 7); gravity-source code, provider index and field-of-view variant (2, 3, 4) are zeroed.
Provider stays in metadata and audits.

**6. Place = a structured collection of views.** Each image yields patch (c_i, a_i, exact atoms), part and scene representations; a
place indexes its observations with their support and variation, never one averaged vector. No objective uses coordinates: nearby
photographs are not pulled together and distant ones are not negatives. Recurring configurations are learned afterwards from the
representations (the pattern layer), not in this fit.

**Fixed choices.** Width 64, two transformer layers, four heads, batch 32, AdamW 1e-3 / 0.01, masking schemes content / position /
geometry at rate 0.3 (one third each), loss weights 1 (attention ×100 inside its term, as before), stop rule v2 (fixed validation
masks and fixed loss-internal sampling, lowest-loss checkpoint, patience 8, min improvement 1e-3), seed 20260930.

**Engineering checks before any fit (CPU, real rows).** (i) Every non-preservation loss leaves every content-pathway gradient exactly
zero; preservation losses touch no arrangement parameter. (ii) The scene decoder's output is unchanged when patch latents change with
the scene code fixed, and changes with the scene code. (iii) The attention loss leaves every encoder gradient zero. (iv) Withheld
groups do not leak: changing a withheld cell's content, position or geometry changes nothing the model outputs for that group.
(v) Camera columns 2–4 have no effect. (vi) Order-only cells: zero metric loss, non-zero order loss. (vii) Scene code 4 × 64 with
independent slot parameters. (viii) Reassigning content among cells changes the scene code. (ix) A fit interrupted mid-epoch and
resumed equals the uninterrupted fit on CPU. (x) The prefetching loader yields the same batches as the synchronous one. (xi) Finite
losses and memory stamps on development rows and on full-bundle rows.

**Fits.** (a) Certification fit on the 30,000 development rows with S1b D's partition (18,890 / 4,736 / 5,919), 4090, at a geography
worker fit boundary: training curves, peak memory, rows per second, and the design read-outs on the inner validation split only —
atom identity (balanced logistic probe, 256 + other classes) from c_i, a_i and the scene decoder; scene-decoder reconstruction of
content and depth; scene-code change under content reassignment. (b) The fresh full-data fit (278,751 admitted rows; train 178,684,
validation 41,421; the outer test untouched) through a prefetching loader reading the restored bundle in place, with checkpoint
resume. Its GPU hours are reported to the user, from (a)'s measured rate, before the 4090 is committed for them. No outer-test
outcome is read by either fit; empirical and human validation remain not run.
