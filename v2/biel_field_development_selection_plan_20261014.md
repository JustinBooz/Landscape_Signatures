# Biel field: development selection plan (registered 2026-10-14, after the Codex pre-production review)

**Status: registered plan, not executed.** No recipe, mixture size, variance bound or loss weight is selected on the bounded engineering
results of `v2_data/biel_field_engineering_20261014*`; those runs exercised the software on 6,000 / 1,500-row cohorts for four epochs.
This plan fixes, before any development fit, the measurement space, the score, the folds, the candidates, the gates and the budget. It
does not authorize compute: execution needs the user's word and enters the memory gate on the certified RTX 4090 serially.

## 1. Fixed measurement space and primary score (bound in code: `evaluate.py`; revised after Codex's second review, R2-1 / R2-2 / R2-4)

- **Space.** For each photograph, Q = 64 exterior cells drawn by a generator seeded by its row id (the same cells wherever the photograph
  appears). Cell level: the teacher's DINO.txt-aligned vector at each cell, L2-normalised. Image level: the mean of those unit vectors
  over the row's cells, with no further normalisation on any side (target, decoded predictive, teacher bank). A bank member identical to
  the query has zero point error (tested).
- **Predictive law.** p(z | x) = Σ_k π_k(x) N(μ_k(x), diag σ_k(x)²) in latent space as trained; every code (sample or mean) is projected
  onto the latent sphere of radius √d when the representation lives there (the decoder's domain); the decoder maps a code to unit cell
  vectors at the row's cells.
- **Primary score.** Energy score of that law, Monte Carlo from S = 32 iid samples with the unbiased off-diagonal pair term, capture-weighted,
  500 m block-bootstrap intervals, the two-half difference as Monte Carlo error, S = 16 kept beside it for stability. Lower is better.
  Sensitive to σ (tested). Reported at cell and image level.
- **References on every fold.** Unconditional mixture, single Gaussian, k = 16 nearest distinct training captures with all their views
  (decoded codes, and raw teacher summaries in the same measurement space), own-code point prediction.
- **Diagnostics, never selection criteria.** Component-means discrete summary (cannot see σ), best-of-K coverage cosine,
  mixture-weighted cosine, within-latent log densities.
- **Calibration.** Exchangeable leave-one-out ensemble rank of the observation among the S samples (uniform on {0..S} under a correct
  predictive; tested at S = 16 and dimension 1024 with 2,000 queries): rank histogram, rank-0 share against 1/(S + 1) with its binomial
  interval, chi-square against uniform. Support: bank captures within 250 m / 1 km of each query.

## 2. Folds (bound in the r3 inventory: `development_folds.npz`, hashes in `inventory.json`)

Seeded, over the 178,684 training rows only; the 55,321-row outer test stays sealed. **In a development fit the held-out fold is both
the stop-rule set and the scored set; the frozen validation split is not used in development fits** (it stays the stop-rule set of the
production fit) and is not relabelled as unseen territory.

- **Spatial-patch folds** (`territory`, 5): 500 m blocks grouped into 2 km super-blocks assigned to folds at random. A held-out fold is a
  set of scattered 2 km patches, not one connected region: it tests prediction into unseen patches among seen ones.
- **Capture folds** (`capture`, 5): random capture groups. Held-out captures inside seen territory (interpolation).
- **Connected-region folds** (`region`, 4): the four footprint quadrants (SW, NW, SE, NE). Holding one out is contiguous unseen territory.
- All three are checked capture-safe (0 captures spanning folds). Frozen v3 saw every training row; held-out folds are unseen to the
  field adapters and densities only, and this is stated with every number.

## 3. Candidates, gates and the staged schedule (development starting values from Codex's review; not user-adopted settings)

Gates are operational, with the reason given (made operational 2026-10-15 before any decision, under the user's launch ruling; applied
automatically by `scripts/biel_field/stage_decision.py`): (i) `z_std` ≥ 0.10 at per-dimension RMS 1, i.e. the representation keeps at
least twice σ_min of spread, the collapse signature seen on the synthetic battery being 0.03; (ii) retention: own-code scene cosine and
the SCENE-level relation accuracies (decoded from the shared code) not below the block-bootstrap lower bound of the matched
`frozen_v3_heads` control fitted on the same fold (the control's local relation heads read the frozen v3 part latents directly, so local
accuracies are reported beside the control's, not gated); (iii) calibration: the conditional mixture's rank-0 share not above its own
single-Gaussian comparator's (a mixture must not be more overconfident than one conditional Gaussian; the unconditional reference is
near-calibrated by construction and is reported, not gated); (iv) finite diagnostics throughout. A candidate failing a gate is reported,
not selected. The nearest-16-captures reference (decoded codes and raw teacher summaries) is reported with every candidate and is the
yardstick of the final evaluation; at a 12-epoch development cap it is not a launch gate.

Selection score: capture-weighted image-level energy score on the held-out fold, lower is better. Rule: the one-standard-error rule
(paired block-bootstrap difference) towards the simpler candidate within a stage (geographic gradient share 0 is simpler than 0.1); ties to
smaller K and the simpler capacity.

| Stage | Candidates | Fits | Fold |
| --- | --- | --- | --- |
| A0 | **matched control**: `frozen_v3_heads` (shared code = frozen v3; same rows, weights, budget, 12-epoch cap, refit) | 1 | spatial-patch fold 0 |
| A | geographic gradient share 0 vs 0.1 (K = 8, σ [0.05, 2.0], d = 64) | 2 | spatial-patch fold 0 |
| B | K ∈ {1, 4} at the better share of A (K = 8 reused from A) | 2 | spatial-patch fold 0 |
| C | σ bounds [0.02, 1.0] and [0.1, 4.0] at the best K, **compared against the retained incumbent [0.05, 2.0] fit of stage B** (not refitted) | 2 | spatial-patch fold 0 |
| D | capacity d = 32 at the best of C (compared against the retained d = 64 fit) | 1 | spatial-patch fold 0 |
| E0 | **matched controls**: `frozen_v3_heads` on capture fold 0 and on region fold 3 | 2 | capture 0, region 3 |
| E | confirmation of the two best candidates on capture fold 0 and region fold 3 | 4 | capture 0, region 3 |

**Fourteen fits**: eleven candidate fits and three matched `frozen_v3_heads` controls, one per development fold used. The preservation gate
(ii) compares every candidate with the control fitted on the SAME fold with the same rows, capture weights, epoch cap and refit; the
6,000-row bounded controls of the r2 / r3 chains are not matched full-fold controls and are never used for the gate. Each candidate
fit uses the rows outside the held-out fold (≈ 143,000 for spatial-patch fold 0; ≈ 143,000 for capture fold 0; ≈ 141,000 for region 3)
with a 12-epoch cap and the 3-epoch density refit: ≈ 8 min per epoch at ≈ 300 rows / s → ≈ 1.8 h per candidate fit, ≈ 1.5 h per
frozen-heads control (no adapter) → **≈ 20 h for the eleven candidates + ≈ 4.5 h for the three controls ≈ 25 h on the RTX 4090**, serially
through the memory gate and the card lock. This is a projection from the measured throughput, not a convergence forecast; the full stop
rule applies only to the production fit. The chosen recipe is frozen as a resolved JSON before it.

## 3a. What the r2 and r3 bounded chains add (engineering cohorts, four epochs; nothing selected)

Bounded chains are software exercises: six thousand rows, four epochs, early density heads. They showed that the component-means summary
can order candidates differently from the sampled primary score and that a biased calibration statistic can condemn every predictive;
both are now fixed in the instrument. Their numbers are not used to pre-select any candidate of the table above.

## 4. Budget

See the staged schedule in §3 (≈ 25 h for eleven candidate fits and three matched controls); production fit and three controls ≈ 11.5 h
each at the measured throughput if they stop near the v3 epoch count (61), plus 30 min of density refit each.

## 5. Language and text

The language interface in development is inherited DINO.txt alignment (distillation read-outs). Raw Commons file titles are **excluded**
from every primary fit; the r2 / r3 inventories list them as an optional, separately labelled weak-text experiment input with their
in-vocabulary fragments and out-of-vocabulary (place / identifier / source) tokens, pending the user's decision.

## 6. What remains after selection

Production fit of the chosen recipe and its three controls (`geo_detached`, `no_language_distillation`, `frozen_v3_heads`) through
`scripts/biel_field/_run_chain_4090_20261014.sh <new_out_dir> <variant> <run> production`, serially on the RTX 4090 by UUID under the card
lock; export; the inspector's three routes; then the empirical and human validations that no software battery replaces.
