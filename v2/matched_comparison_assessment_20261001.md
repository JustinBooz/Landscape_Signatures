# Matched comparison, arms A and B on identical Biel observations (2026-10-01 09:40; arms C and D pending)

Rows: the 30,000 identity-verified Biel photographs of the crop cache (no Mapillary-expansion frames; source mix reported in
the lane map), the same seed and partition (5,919 outer-test rows in 134 blocks; 5,918 shared between the arms, one row per arm
lacking exterior cells at the other grid: 9282322 / 9282362). Arm A = 8 × 8 cells with the existing dictionary (the corrected
baseline on this subset); arm B = 11 × 11 cells of 3 × 3 native patches pooled from the 33 × 33 store, the SAME existing
dictionary applied to the pooled cells, the same encoder. B − A therefore isolates the change from 8 × 8 cells to 121 pooled
native cells with the old atoms (registered caveat: those atoms were fitted on 8 × 8 pooled tokens and see a different token
distribution at 3 × 3 cells). Tables: `arm_contrast_AB_20261001.md`, receipts in the two run directories.

## Engineering capability

- The native 33 × 33 store (30,000 rows, aligned + raw int8, certified tf32, MoGe depth reused by pixel identity on every row),
  the 11 × 11 token dataset builder, the grid-parameterised model / trainer / evaluation (21 tests), the registered
  grid-free yardsticks and the contrast readers all ran end to end; arm B needed three fixes of 8 × 8 assumptions on the way
  (loader scalars, a bare cell count, the index validator), each now covered by the grid-11 test.
- Per-grid head scores are reported per arm and never contrasted: full-model withheld depth, matched exposure, A 0.972 (64-cell
  targets), B 0.971 (121-cell targets).

## Empirical findings (grid-free measures, paired block bootstraps on the shared rows unless noted)

| measure | A (8 × 8) | B (121 pooled, old atoms) | B − A |
|---|---|---|---|
| image-code depth on the common 8 × 8 targets (deviation R²) | 0.763 [0.754, 0.773] | 0.774 [0.765, 0.785] | **+0.011 [+0.007, +0.016]** |
| image-code depth on the common **33 × 33 patch** targets (deviation R²; directive item 4, fine-scale common targets) | 0.725 [0.714, 0.736] | 0.737 [0.727, 0.748] | **+0.012 [+0.009, +0.016]** |
| code sensitivity to arrangement reassignment (over inter-scene median) | 0.39 | 0.45 | **+0.059 [+0.056, +0.064]** |
| code sensitivity to content replacement | 0.79 | 0.76 | −0.032 [−0.037, −0.027] |
| code sensitivity to geometry replacement | 0.53 | 0.54 | +0.005 [−0.003, +0.012] |
| withheld depth-relation probe, per-image correctness | 0.888 (bal. acc.) | 0.899 | +0.011 [+0.008, +0.013] |
| occlusion relation | 0.744 | 0.752 | −0.009 [−0.014, −0.002] (per image) |
| touch relation | 0.872 | 0.881 | +0.008 [+0.006, +0.009] |
| matched-exposure margin full − prior (within arm) | +0.058 [+0.053, +0.063] | +0.069 [+0.064, +0.075] | |
| margin full − geometry-only (within arm) | +0.035 [+0.033, +0.038] | +0.022 [+0.021, +0.024] | |
| margin full − content-scrambled (within arm) | +0.035 [+0.033, +0.038] | +0.023 [+0.022, +0.025] | |
| reassignment controls (within arm) | ≤ +0.001 | ≤ −0.003 | |
| patterns: held-out FVU / depend on both / arrangement only / content only | 0.218 / 0.50 / 0.22 / 0.14 | 0.213 / 0.38 / 0.39 / 0.12 | |
| patterns: two-half stability (null max) | 0.629 (0.166) | 0.649 (0.166) | |

Reading. Moving from 64 cells to 121 pooled native cells, with the old dictionary and the same encoder, changes the scene
code in a consistent direction: it retains slightly more depth about the common targets at both scales (+0.011 on the 8 × 8
cells, +0.012 on the 1,089 patches: the fine-scale gain is no larger than the coarse one), reacts more to
rearranging a scene's own content (+0.06 of the inter-scene distance) and less to swapping its content (−0.03), and
predicts withheld depth and touch relations slightly better. The within-arm margins move the other way for geometry: the
full model's advantage over geometry-only shrinks from +0.035 to +0.022, i.e. at 121 cells more of the retention is
reconstruction from visible geometry. The pattern layer at 121 cells finds fewer jointly content-and-arrangement patterns
(0.38 vs 0.50) and more arrangement-only ones (0.39 vs 0.22). All effects are small; none is a change of kind. What full
resolution adds at this step is a modest shift toward arrangement, not a new capability. Arm C (the Biel dictionary on the
same cells) and arm D (native tokens, same encoder) are the next contrasts; nothing here is read as evidence about them.

## Human validation

`not_run`. No judgment in this comparison is human; retrieval pages exist for inspection only.

## Limitations

The 30,000-row subset lacks the Mapillary-expansion frames (7,824 rows pending the tar path); arm B's token dataset carries
the old atoms on a token distribution they were not fitted on; the provider hold-outs of both arms are still running and are
not part of this reading; the dictionary fit sample drew 8.9 M tokens, not the registered 12 M (the draw exhausted its rows).


## Addendum — independent-group pattern replication, A vs B on identical rows and groups (corrected stage, 2026-10-02 11:24)

| arm | independent groups, cosine (3 seeds) | control (arrangement reassigned), cosine | activation Jaccard, groups / control | rule (observed > control on both, every seed) |
|---|---|---|---|---|
| A, 8 × 8 | 0.754 / 0.745 / 0.753 | 0.757 / 0.753 / 0.768 | 0.481 / 0.429 / 0.462 vs 0.474 / 0.467 / 0.486 | met 0 of 3 |
| B, 11 × 11 | 0.756 / 0.763 / 0.780 | 0.713 / 0.721 / 0.741 | 0.466 / 0.467 / 0.483 vs 0.418 / 0.408 / 0.432 | **met 3 of 3** |

Reading. With fixed group seeds and decoders compared in one feature space the 2026-10-01 picture holds for these two arms: the
11 × 11 arm's patterns reproduce across independent groups better than their composition-preserving control on every seed (margin
about 0.04 in cosine), the 8 × 8 arm's do not. Limits: the margin is small against the seed spread, and both arms stopped early on
validation noise (F51), so the corrected, converged generation reruns it. The four-arm table is in `RESULTS.md`.

## Addendum (14:21) — relations on identical records, both accuracies (directive item 4)

| relation | identical records (A-only / B-only) | balanced accuracy A → B, paired | ordinary accuracy A → B, paired |
|---|---|---|---|
| depth order | 181,924 (28 / 868) | 0.888 → 0.899, **+0.011 [+0.009, +0.013]** | 0.892 → 0.902, +0.011 [+0.009, +0.013] |
| touch | 328,544 (70 / 2,598) | 0.872 → 0.881, **+0.009 [+0.007, +0.010]** | 0.871 → 0.879, +0.008 [+0.006, +0.009] |
| occlusion | 117,038 (16 / 596) | 0.745 → 0.752, +0.008 [+0.000, +0.015] | 0.647 → 0.640, −0.007 [−0.013, +0.000] |

Reading. On records that are identical in both arms the depth and touch gains of §1 stand with the same size; the occlusion
gain exists only as balanced accuracy, the ordinary accuracy falls: the finer grid recovers more of the minority occlusion classes
at the cost of majority-class hits. The per-image correctness differences reported earlier agree within 0.002.
