# Independent review of the first place-representation pilot — 2026-09-30

Requested by the user after the city runs completed. This is a review of the first 8×8 city pilot, not a result of the planned expanded, 33×33 Biel pilot. Scope: registration, assessment, report, source code, completed receipts, and small CPU synthetic diagnostics. No production outputs, trained models, jobs or launch settings were changed. All nine inspected source hashes match the Biel binding at review time.

**Assessment:** useful engineering evidence of a compact, arrangement-sensitive representation; insufficient evidence for the stronger claims that content-indexed recurring arrangements have been validated, that the provider test is independent, or that independent captures establish persistent place structure. Repair the evaluation on existing inputs before interpreting those claims or scaling the same instrument to 33×33. Harvesting and preserving fine features can proceed in the user's chosen sequence; they do not fix these evaluation issues.

Sources: [Claude's assessment](place_representation_experiment1_assessment_20260930.md), [generated report](place_experiment1_report_20260930.md), [registration](place_representation_experiment1_registration_20260930.md), [diagnostic receipt](place_experiment1_review_diagnostics_20260930.json). Code references below are relative to this file.

## What the receipts support

There are 33 completed Biel receipts: six full, six composition-only, six scrambled-training, twelve additional variants and three provider runs. Six full runs cover three folds and two seeds; these are repeated, overlapping evaluations, not six independent populations. Zürich provides supporting diagnostics, not an acceptance gate for the user's next Biel-specific tool.

| Biel mean | Full | Composition-only | Scrambled training |
|---|---:|---:|---:|
| Arrangement perturbation distance / inter-image median | 0.448 | 0.000 | 0.120 |
| Current depth-grid reconstruction score | 0.821 | 0.776 | 0.841 |
| Current relational-summary reconstruction R² | 0.798 | 0.683 | 0.779 |
| Current distance-share reconstruction R² | 0.958 | 0.858 | 0.946 |
| Current latent-pattern reconstruction R² | 0.123 | 0.384 | 0.306 |

- Full-model codes react to associating the same content with different geometry/positions. The scrambled-training contrast supports an effect of training on the association; an untrained architectural baseline is still missing on real images.
- Token-order perturbations are small. The explicit geometry channel is retained by the compact code under the current reconstruction probes.
- The registered strong perturbation criterion fails and must remain failed in this generation. A better prospective criterion is reasonable; it must not retroactively turn this pilot into a pass.
- No clear gain from the explicit soft-range channels or teacher-attention objective is apparent in the reported small ablation set. This is limited to these targets, model and run budget, not evidence against the perceptual theory or every use of attention.
- End-to-end extraction/verification and city model fitting are substantial engineering progress. No human relevance or useful retrieval has been established.

## Findings requiring correction

### 1. The recurrence test does not establish learned content–arrangement recurrence

[evaluate.py:95](../graph_pipeline/attention_lane/place_model/evaluate.py#L95) fits a separate pattern dictionary directly to the measured summary, and encodes each validation summary from that same summary before reconstructing it. It does not consume the learned encoder for this score. In all six paired Biel evaluations, the reported relational recurrence score is **exactly equal** for full, composition-only and scrambled models (diagnostic maximum difference 0).

This measures compressibility of the handcrafted descriptor on new rows. Comparing S → patterns(S) → S with content → S is not a matched test that the student learned spatial recurrence beyond content. It compares different information access. A compression baseline is useful, but needs that label.

Moreover, [patterns.py:13](../graph_pipeline/attention_lane/place_model/patterns.py#L13) uses range × normal histograms, range-pair relation totals and range shares; it does not use atoms or aligned content vectors. The comment's landscape-role language is a proxy, not measured semantic content. It also does not encode detailed lateral layout.

**Fix:** separate handcrafted-summary compression from student pattern learning. Build content-bearing, directed relationship evidence with explicit supports. Test pattern stability across independently fitted training groups/seeds, ability to predict withheld relationships, and cross-observation matching against a competently tuned composition baseline. Preserve individual observations and residuals. Do not require discrete clusters to exist.

### 2. The relational descriptor drops direction and support

Small synthetic diagnostics of the actual `relational_summary` implementation give **zero change** when:

- all atom identities, activations and aligned content vectors are replaced;
- depth order switches from a-nearer to b-nearer;
- occlusion switches from a-occludes-b to b-occludes-a;
- a measured non-touch is replaced by unsupported adjacency;
- every b→a attention weight (b > a) changes substantially.

The code symmetrizes range pairs, counts either depth-order direction together, counts either occlusion direction together, retains only attention from the lower-labelled node to the higher-labelled node, and records positive relation totals without measurement-specific eligible/unknown counts. Upstream stores retain richer evidence; this limitation is in the derived descriptor.

**Fix:** keep directed, content-indexed summaries, reverse-edge identities and eligible denominators/unknown counts. Test invariance under consistent part renumbering as well as token row reordering. Evaluate per-relation prediction with class baselines, support counts and confusion matrices; rising cross-entropy alone does not establish chance performance.

### 3. The prior comparison and positional target do not isolate the claimed mechanism

[train.py:111](../graph_pipeline/attention_lane/place_model/train.py#L111) trains the full model with one withheld family per image; its fourth scheme leaves those inputs visible. [model.py:66](../graph_pipeline/attention_lane/place_model/model.py#L66) implements prior mode by hiding positions and geometry on **all** cells together. That complete deprivation is not a training condition for the full model. The worse prior score therefore combines information removal with a new input condition. It is not a fair comparison to a separately optimized content-only prior.

The evaluation heads read `cells_ctx` (cell latent plus image latent), not the image code alone. Their gains cannot be attributed exclusively to the 64-dimensional image code. Content features already predict cell position strongly; the experiment does not isolate whether that comes from positional encoding, real content–position regularity, contextual information, or their combination. Atoms-only features are not automatically position-free either.

**Fix:** train each compared input condition explicitly, use a separately trained prior with matched budget, and report image-only versus cell-plus-context predictions separately. Add content-only, geometry/position-only, nuisance-only and untrained-encoder baselines. Audit positional predictability rather than claiming that projecting out a linear position component solves it. Use genuine content replacement for content sensitivity; within-image content permutation and the inverse geometry permutation are redundant association tests.

### 4. Evaluation data influence model selection

[train.py:143](../graph_pipeline/attention_lane/place_model/train.py#L143) selects the checkpoint using the same validation rows later used for final scores. More directly, [run_experiment1.py:112](../graph_pipeline/attention_lane/place_model/run_experiment1.py#L112) passes the held-out provider as validation to `train_fold`; that provider's losses select the reported checkpoint. These are developmental validation results, not untouched test estimates.

[evaluate.py:89](../graph_pipeline/attention_lane/place_model/evaluate.py#L89) selects the top 512 composition atoms from **all** rows before the training/validation division. This violates train-only feature selection. Their identities are not pinned as a common column schema for the frozen composition dictionary across cities. In cross-city mode, the encoder is frozen but retention probes are fitted on target-city training folds; label that as frozen-encoder transfer with local calibration, not wholly frozen prediction.

The report usually supplies run minima/maxima and signs, not the registered paired group-bootstrap intervals for differences. Recurrence accepts a `groups_va` argument without using it for uncertainty. The reader's `met` verdicts are weaker than the original interval-based requirements. No claim of statistical equivalence follows from small ablation differences.

**Fix:** use inner validation to choose checkpoints and probes and an untouched outer test; provider tests must select checkpoints using only source-provider data. Pin training-derived feature identities and normalizers. Save paired per-observation predictions, fold membership and capture identities, then bootstrap differences at independent groups. Re-evaluate the pre-specified contrasts without choosing winners on the final test.

### 5. The depth-grid score rewards the fixed camera layout

[evaluate.py:75](../graph_pipeline/attention_lane/place_model/evaluate.py#L75) uses one global mean over all valid image/grid entries as its denominator. A predictor can score highly by returning the same typical near-bottom/far-top layout for every image. The diagnostic supplies **constant, uninformative codes** and synthetic images sharing a fixed depth profile with noise; the current score is **0.998**. This is a denominator demonstration, not an estimate of inflation on the real Biel data.

The scrambled model's real depth score (0.841) exceeding full (0.821) further shows why the absolute value cannot establish learned content–arrangement coupling. Geometry is also an input to these retention probes, so even a corrected score measures retention of teachers rather than independent geometric truth.

**Fix:** report improvement over training-derived per-cell depth means, per-image scale and depth-distribution baselines; per-cell/within-scene residual errors and pairwise ordering; reliability-tiered physical errors on independently validated depth where available. Keep unknown and ordinal-only depth distinct. Do not describe 0.82 as “82% of scene-specific arrangement”.

### 6. The present pattern factorization is not a valid basis for conclusions about intrinsic pattern capacity

The composition dictionary already fails to reconstruct its own input. The current NMF uses a fixed sparsity penalty with very different feature scales. On a known rank-four positive composition dataset, normalized to shares, the actual implementation produces **all-zero test weights and R² −4.87**. Multiplying the same data by 100 changes the result markedly without changing its information. This demonstrates sensitivity of the chosen fitter/penalty; it does not show that composition is irreducible.

The latent implementation subtracts nuisance predictions, shifts coordinates by training minima, fits NMF, and clips new negative values. Its weak latent reconstruction is a failure of this implementation/configuration to represent the latent; it does not establish that sixteen well-fitted patterns cannot work or that signed latents inherently prohibit dictionary learning. The “remainder” is a reconstruction-error ratio, not calibrated unassigned probability; expressions are normalized separately.

**Fix:** certify factorization on known-rank inputs; tune scaling and penalties within training folds; compare PCA, signed sparse dictionaries and nonnegative models on appropriate domains. Publish reconstruction/retention curves and stability, and preserve residual information. Do not increase K or retrain all atoms merely to compensate for a failed comparator.

### 7. Persistence, support and scientific scope remain narrower than the names imply

[evaluate.py:127](../graph_pipeline/attention_lane/place_model/evaluate.py#L127) compares all pairs within a sequence, not verified adjacent corresponding views. Its comparison group is the block of the first sequence image, even when the sequence spans blocks. It is not an independent-repeat-capture test. It also forms dense within-sequence matrices, contrary to the intended bounded sampling approach for large groups.

The 15 m Mapillary buffer is a documented compromise, not a guarantee of scene/capture independence: the same sequence can span folds beyond 15 m, and fallback sources do not receive an equivalent sequence buffer. The loader also includes provider identity in camera inputs; the “composition-only” encoder includes those nuisance inputs and should be named accordingly.

The pilot processes 8×8 cells, at most 32 atom activations per cell, a selected attention layer's part labels, and 8×8-aggregated geometry. It does not test retention of the full 33×33 field or all sparse atom evidence. The eight-part comparator is absent. The near-field certification does not support a confident 2 m metric boundary; more tokens alone do not repair that teacher limitation.

**Fix:** separate same-sequence smoothness from independent-capture correspondence. Use source-appropriate identities and separate geographically separated and capture-held-out designs when joint grouping is degenerate. Verify overlap/pose evidence for correspondence claims. Keep physical camera information apart from provider identity and compare nuisance baselines. Measure top-K loss and true 33×33 retention explicitly in the next pilot.

## Recommended next experiment before expensive model conclusions

1. Correct the metrics, directed descriptors, train-only feature selection and evaluation split protocol on existing 8×8 inputs. Preserve the old receipts and register the changed questions/criteria as a new generation.
2. Run a bounded paired comparison of full, content+nuisance, geometry-only, untrained encoder and scrambled-training controls with identical untouched test observations. Use a trained prior and a fixed masking schedule for paired tests. Test arrangement at fixed content and real content replacement at fixed geometry separately.
3. Evaluate whether neighbours are useful compositional precedents using a fixed set of blinded comparisons by independent assessors or independently established structural correspondences. This validates the tool's retrieval task; it does not automatically validate human experience or design quality.
4. Repair and validate pattern learning, including known-rank tests, spatial/content-bearing evidence, meaningful held-out relationships and stability. Retain raw scene detail and residuals.
5. Follow the user's revised sequence: finish this review → expand Biel acquisition with a frozen coverage snapshot → benchmark/build 33×33 features → compare new Biel atoms and representation with matched 8×8 controls → develop the Biel tool. Fixes above can be prepared while acquisition proceeds. Zürich dictionary transfer is not required.

## Reproduction and status

Run `conda run -n baukultur_vpr python scripts/one_off/review_place_experiment1_20260930.py` from the repository root. The script uses small synthetic tensors and receipt reads on CPU, prints hashes and diagnostics, and does not train a model or write production artifacts. The saved JSON records the reviewed source generation.

Engineering: promising, with meaningful invariance and sensitivity evidence. Empirical representation usefulness: provisional. Learned content-indexed spatial recurrence: not established by the current recurrence test. Independent-capture persistence and clean provider generalization: not established by the current tests. Human validation: not run. Expanded full-resolution Biel pilot: separate planned work, not evaluated here.
