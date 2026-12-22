# Atom readiness review, 2026-10-01

**Conclusion:** the current atoms are a useful candidate substrate for the proposed multilevel model. They are not yet certified as its sole visual metric or as a dictionary of individually named landscape elements. The evidence supports targeted qualification using the existing dictionaries before deciding whether rebuilding is necessary. This is a source-grounded methods audit and a bounded diagnostic, **not a new acceptance gate** or a replacement for the accepted instrument.

## What the instrument actually consumes

The national atom-PCA generation consumes `lattice8_vitl_m32768_k64_s0_conv`: 32,768 atoms fitted to L2-normalized, **DINO.txt-aligned, pooled 8×8 ViT-L region vectors**. These are not raw, unaligned native DINO patch vectors. Each retained region's complete sparse code is subsequently L2-normalized for the atom-space covariance and direct token comparison; its original position remains available. [Fit input](../graph_pipeline/s36_region_sae.py#L403), [production input](../scripts/one_off/build_region_first_exterior_sensitivity.py#L18), [axis contract](sparse_atom_axes_20260925.md).

The training population was 11,940,864 tokens from 186,576 photographs within a 200,000-photograph gather. Five-kilometre blocks supplied validation; 200,000 validation tokens were evaluated. The three cooled dictionaries report similar reconstruction FVU: **0.118932, 0.119188 and 0.119234**, at epochs 149, 140 and 140. Those are the stored historical measurements, qualified below. [Seed-0 receipt](../graph_pipeline/outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv/summary.json), [accepted record](RESULTS.md#8b-region-saes-converged-primary-dictionary).

The corpus codes cover 16,576,564 photographs and 1,060,900,096 cells; all atoms activate somewhere. This establishes coverage, not semantic quality. Correctly mapped co-firing comparisons identify 3,347 seed-0 atoms mutual-best across all three fits, of which 2,689 are transitively consistent. The old aggregate `seed_stable` flag is withdrawn because it intersected different seeds' numeric atom IDs. Unmatched atoms are not thereby useless: equivalent information can be split or recombined differently across fits. Conversely, matching does not establish a name or capture invariance.

## Reconstruction reporting needs qualification

The historical evaluator uses **exact top-64 per token**, while corpus production uses **preactivation above the learned threshold**, with variable support capped at 256. The two are distinct encoders. Additionally, the FVU denominator uses the first validation batch's mean rather than the mean of the full evaluated population. This can enlarge the denominator and understate correctly centered FVU. The reported dead fraction examines only the first 65,536 validation tokens. [Evaluator](../graph_pipeline/interrogation/sae_fitpath.py#L314), [encoding rules](../graph_pipeline/interrogation/sae.py#L105), [production threshold](../graph_pipeline/interrogation/sae.py#L281).

These findings do not demonstrate a bad dictionary. They mean the published average is insufficient evidence about the actual production representation. Validation also informed stopping, so it is not an untouched test set.

## Bounded matched diagnostic

A CPU diagnostic compared all three existing dictionaries on the same 508 nonzero tokens from 504 photographs in that validation population. Four zero inputs from the original 512-token draw were excluded explicitly. It used the sampled population's correct mean and 4,096 sampled token pairs. [Script](../scripts/one_off/atom_encoder_spotcheck_20261001.py), [receipt](../graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/field_location_neighborhood_atlas_20261001/multilevel_design/atom_spotcheck/summary.json).

| Measurement | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| Exact-top-64 FVU, same sample | 0.1320 | 0.1323 | 0.1322 |
| Production-rule FVU, same sample | 0.1234 | 0.1233 | 0.1234 |
| Median reconstruction/input cosine | 0.9558 | 0.9550 | 0.9551 |
| Pair-similarity Spearman: codes/input | 0.739 | 0.757 | 0.735 |
| Pair-similarity Spearman: reconstruction/input | 0.985 | 0.986 | 0.986 |

Production encoding reconstructs **better than exact top-64 on this draw**. Its reconstruction and dictionary-seed consistency are encouraging. Across seeds, sampled code-pair similarity correlations are 0.931–0.970; reconstruction-pair correlations are 0.990–0.991. Thus individual atom correspondence substantially understates the observed agreement of the resulting representations.

The important distinction is **code geometry versus reconstruction fidelity**. Unit-length decoder vectors are not an orthogonal basis. Ordinary code cosine therefore measures a different similarity from decoded-vector or original-input cosine. The diagnostic confirms a material difference; it does not establish which similarity is more useful for landscape interpretation. Decoder agreement must not silently replace full-atom geometry.

This draw is small, unfiltered for exterior eligibility, geographically/source imbalanced and drawn from stopping-validation data. It neither compares saved corpus codes against fresh encoding nor checks original-image identity. Global pair correlations do not measure local-neighbor preservation, rare features, photographic meaning or national error tails. These results are exploratory, not revised national FVU estimates.

## What to qualify before promotion

Use a shared, frozen exterior-token panel with known image/cell provenance to examine production-code reconstruction distributions, local geometry and residual information across sources, support and locations. Compare the existing three seeds at the **factor, image-score and neighborhood** levels; do not demand every atom match or acquire a name. Evaluate full-code geometry against native aligned/raw patch and reconstruction comparisons on identical observations, preserving every sparse atom and position in the primary arm.

Interpretation needs its own photographic evidence. Existing DINO.txt rankings are not validated atom names, and contextual influence from excluded image regions remains documented in the paired-input pilot. Neither issue requires restarting masking or naming every atom before development. [Naming limitations](RESULTS.md#8c-region-term-scoring-converged-rankings-naming-still-open), [paired-input treatment](attention_campaign_eligibility_and_pilot_registration_20260927.md).

Only measured failures that alter downstream factors, location scores or interpretable information should motivate a changed dictionary or representation. A decoder-space fit, wholesale atom rejection or native-feature replacement is not presumed by this review.
