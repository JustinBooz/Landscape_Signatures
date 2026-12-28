# Within-type direction transfer on the released national summaries

Registered 28 December 2026 before this operation's numerical outcomes. This is a finite descriptive component of publication E1, extending complete category variance accounting. It does not replace native geometry, encoder/family replication, matched arbitrary partitions, independent captures or acquisition controls.

## Question and population

Do directions of variation fitted within an official STL category explain variation at geographically separated cells better than the same number of pooled-national directions? Reuse the exactly bound E3 inputs and unchanged population loader: all 23,991 eligible 1-km cells, all 39 mapped categories, 256 released directions with the original square-root-eigenvalue weighting. Preserve original storage precision, calculate in FP64, and count every unsupported type/fold/rank explicitly. The globally fitted representation has prior exposure to these places; fitting the diagnostic directions inside folds does not undo that exposure.

Use the existing three outer folds of 20-km coordinate blocks and the exact nearest-evaluation-coordinate exclusion: no training cell closer than 2 km to an evaluation cell. The fixed origin, assignment and source hashes come from `e3_feasibility_benchmark.py`. Do not tune this split or use response-dependent fold selection. Evaluation cells are scored once, in their assigned fold. Distinct blocks do not certify independent acquisitions.

## Fixed comparison

For each outer fold, fit a pooled PCA basis on all training cells after subtracting the national training mean. For each category, fit its own PCA basis after subtracting its category training mean. Compute numerical rank from training-centered data using a stated scale-aware FP64 tolerance. Rank deficiency is not repaired by importing test data.

Evaluate both bases on the SAME held-out category rows, subtracting the SAME category TRAINING mean. At each fixed rank k in {1, 4, 16, 64}, record:

- held-out total squared energy E;
- projection energies L and P onto the within-type and pooled-national rank-k bases;
- raw excess L-P, fractions L/E and P/E, and excess (L-P)/E;
- the original train/test row and spatial-block counts, unsupported reasons and retained test-block energy sums.

Both bases use the identical metric and denominator. Do not subtract the evaluation mean: the energy deliberately includes displacement from the training type mean. This is transferred reconstruction energy, not an estimate of a freshly centered test covariance. Negative excess is retained; zero denominator makes a ratio undefined. Numerical roundoff allowances are documented separately from statistical uncertainty.

Support at rank k requires training count at least k+1, evaluation count at least 2, at least two distinct 20-km blocks in each subset, and training numerical rank at least k for both bases. Unsupported type/fold/rank records remain in the result; they are not zero-performance observations. This rule is an estimation-support rule, not a category eligibility rule for the complete variance decomposition.

Primary aggregation sums L, P and E over identically supported evaluation cells before division. Equal-type sensitivity first pools a type's supported folds, then averages its fractions across supported types, with per-type fold coverage retained. A separate all-three-fold sensitivity may be reported if supported. Different ranks may have different support; report both denominators and avoid interpreting their differences as a capacity effect alone. No best rank is chosen.

## Interpretation and resource limits

A positive excess means that category-specific covariance directions transfer better than pooled directions in this fixed, globally exposed subspace. It does not establish that official categories beat arbitrary contiguous groupings. That requires a separate spatially contiguous control balanced for group sizes, acquisition mix and coverage; those inputs and the control are not implemented in this package. There are no p-values, campaign-valid confidence intervals or full-landscape signature claims here. Block-level energy sums preserve the route to a later explicitly justified uncertainty analysis.

One finite operation, including full input identity checks, computation, output, readback and a separately implemented numerical verification, must be explicitly admitted. Proposed per-child limits: 120 s, 2 GiB RSS, eight numerical threads, 16 MiB new output, 24 GiB available host RAM and 40 GiB output-disk headroom. Entry uses the existing 28-GiB shared gate. Exact current source size is 228,706,206 bytes; the main loader's conservative four-traversal bound is 914,824,824 bytes. Price the independent verification separately before launch. These are resource ceilings and byte arithmetic, not measured throughput or a national production forecast. Source files remain unchanged, output attempts cannot overwrite existing results, and failures retain their evidence. No new extraction, model training, deletion or service change is authorized.
