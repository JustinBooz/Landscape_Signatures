# Graded landscape filter, first supervised generation

Registered 2026-09-23 before selection, photographic labeling or fitting. User authorizes
building and running the proposed image/region filter now. This is an operational visual
screen for attention prioritization, not new atom names or proof of nuisance-free geometry.
All 32,768 current ViT-L atoms contribute; STL, geographic specificity, nuisance flags,
word ranks and defective seed_stable flags are never predictors or eligibility rules.

## Photographic reference and labels

Freeze 96 source-balanced corpus images: 12 per source, sampled using a fixed RNG from
decoded native rows, with distinct adaptive places globally. Six sources contribute six
training, three threshold-calibration and three test images each. Commons and
mapillary_pano_ch contribute twelve test images each and are entirely absent from fitting
and calibration. These are source-balanced frame draws with a place cap, not area-weighted
national prevalence estimates. Reserve all reference places against the enriched arm.

Add 32 explicitly enriched boundary images, four distinct places each from atoms
2148, 1304, 2867, 1957, 453, 3513, 1789, 855 (equipment, enclosed/entrance, visibility,
appearance candidates from measured rankings). Within each atom select hash-sampled examples
across sources, two train, one calibration and one test; held-out source families can only
enter test. No reuse of any reference place across roles. Report this enriched arm separately.

Inspect canonical photographs in their exact centered 518-pixel crop, with an 8x8 grid.
Label visible content without showing predicted scores or DINO.txt terms. L = visible
outdoor landscape (natural, agricultural or built, including roads and open infrastructure);
C = capture apparatus / transient foreground obstruction; A = sky, weather or illumination
appearance; N = enclosed or other non-landscape content; U = unclear/mixed boundary where
the cell cannot be assessed. B = L+A, M = L+C. Snow-covered terrain can be B; an open tunnel
portal is not automatically N. Position does not determine any label. Keep free-text
observations. Labels describe visible regional content, not causal attribution or exact
segmentation. A single assistant's labels are a provisional reference, not independent
expert consensus. Record every image and label; missing/unresolved images remain missing.

Freeze labels before fitting; calibration/test labels cannot change after scores are seen.
Reference IDs, places, roles, source holdout and all input identities are recorded. A
failed or inadequate first reference leads to a separately identified expansion, never
silent reuse of the test set for tuning.

## Model and whole-corpus scoring

Use the existing region-code reconstruction z @ W_dec (decoder bias can be absorbed by
the fitted intercept), without normalization, as a 1024-dimensional frozen predictor.
Fit four independent L2 logistic models, C=10, deterministic optimizer, equal total weight
per training photograph and no class balancing. U cells are excluded. Labels are L/C/A/N
multi-label indicators, permitting overlap. No raw pixel inference, new backbone or new
caption prompt is involved. Project coefficients back through W_dec to obtain four
signed contributions for every atom; these are learned model contributions, not semantic
admission of each atom. Publish observed training support per atom separately.

Choose each class threshold from 0.50, 0.60, 0.70, 0.80, 0.90, 0.95 on calibration only:
lowest with >=5 contributing images, >=32 selected known cells, and image-cluster-bootstrap
95% lower precision bound >=0.80 (1,000 resamples, fixed seed). If none qualifies, that
class has no approved threshold. Report precision, recall, coverage, bootstrap intervals
and image counts on frozen test, source-held-out test and enriched boundary test separately.
Do not treat correlated grid cells as independent trials. A threshold is operationally
qualified only if its ordinary test also has >=5 images, >=32 selected cells, and lower
precision bound >=0.80. Sparse source/challenge support is inconclusive, never a pass.
Scores are first-generation model evidence, not calibrated probabilities. Record continuous
scores even where an operating threshold is not qualified; no unqualified automatic rejection.

For every decoded corpus frame export four 8x8 float16 score grids, a valid-region mask,
means over valid cells, fractions supported at qualified thresholds, and unresolved fraction
(no qualified class exceeds threshold). Missing frames have NaN scores and zero valid cells.
Rank/prioritize using visible-landscape support while retaining capture, appearance,
non-landscape and unresolved components separately. Do not permanently remove photographs,
claim pixel masks, use an arbitrary single difference score, or launch the old all-row
attention driver. Automatic attention selection is a separate immutable allow-list consumer.

## Execution and certification

Canonical tar resolver and exact UID/native/shard/local mappings are mandatory; record
equivalent-not-identical canonical copies. Use existing authoritative missing-patch mask.
Pin dictionary, codes, metadata, labels, model, code and specification; refuse stale
receipts. All heavy extraction/scoring enters the common RAM gate, with bounded workers,
atomic per-shard outputs and resumption. No dense N-by-N or atom-by-atom products.

Known-answer checks: reconstruction/projection identity; dense/sparse score agreement;
multi-label handling; unknown exclusion; per-image weights; calibration/test and
source/place separation; no unsupported threshold pass; clustered resampling determinism;
missing decode and invalid norm masking; corner orientation; atom/native-row identities;
chunk invariance; stale receipt refusal; full row accounting. Certification validates the
implementation, not the scientific adequacy of this first reference or the semantics of
all atoms. Frozen test failures are findings and block qualified use, not provisional scoring.
