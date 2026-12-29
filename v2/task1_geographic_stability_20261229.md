# Task 1: geographic stability of within-type variation

Status: **accepted as a descriptive result after the separately authorized independent review.**
Task 1 and its review are complete. The user subsequently authorized Task 2 only.

## Question and fixed calculation

Does the complete mapped-type variance decomposition change materially when it
is calculated in geographically disjoint subsets of the observed national cell
summaries? This extends the accepted decomposition without recomputing embeddings.

The same eligible 1-km cells and 256 released directions are used for each of the
seven mapped classifications. Eligibility is unchanged: at least 20 images,
finite values, covered by exactly one known mapped category. Different map layers
retain their own eligible populations; this is not a matched-population ranking.
The original eigenvalue weighting and FP64 centered variance kernel are reused.

Before reading new subset results, the protocol fixes square 20-km blocks on the
EPSG:2056 coordinate grid. Their east/north parity assigns each whole block to
one of four interleaved subsets. A 40-km block version is the fixed sensitivity.
All eligible cells occur in exactly one subset at each block width. The spatial
resolution of the features remains 1 km; block width changes the geographic split.

Equal-cell weighting is primary. Image-count weighting is a sensitivity, not
independent-capture weighting. All subset shares, cell counts, represented/absent
categories, block counts and weight totals must be retained. National shares
are reconciled with the already accepted values as an author check.

## Interpretation boundary

The displayed ranges are descriptive differences across four fixed geographic
subsets, not confidence intervals. Globally fitted directions, category mix,
image density and acquisition composition can all affect the comparison. The
subsets have disjoint cells, but they are not proven statistically independent.
This calculation does not establish native per-image variance, independent place
persistence, type-specific structure against matched arbitrary partitions, or
national completion across all five representation families.

## Results

Within-category variation remains the majority in **all 112 tested subset / map /
weight combinations**. Across both weighting modes and scales, the share ranges
from 53.33% to 87.78%. This supports persistence of the broad descriptive finding
across these geographic partitions; it does not certify the primary publication
experiment or make every individual category internally heterogeneous.

Equal-cell weighting (primary):

| Classification | Eligible cells | National within share | 20-km subset range | 40-km subset range |
|---|---:|---:|---:|---:|
| STL landscape types | 23,991 | 61.92% | 58.95–62.43% | 56.97–63.60% |
| Agroscope agricultural types | 24,000 | 60.69% | 57.93–59.65% | 55.19–62.29% |
| OPAL subtypes | 23,999 | 68.36% | 64.36–68.73% | 63.27–70.24% |
| OPAL main types | 23,999 | 75.78% | 72.23–78.16% | 72.65–80.13% |
| STL natural regions | 23,991 | 75.16% | 73.58–77.49% | 71.23–78.30% |
| Biogeographic regions (12) | 24,002 | 72.47% | 69.09–73.45% | 66.42–74.79% |
| Biogeographic regions (6) | 24,002 | 75.74% | 73.02–78.07% | 69.91–77.31% |

For the 39 STL types, the primary subset range spans 3.48 percentage points at
20 km and 6.63 points at 40 km. With image-count weights the corresponding shares
are 55.64–61.01% and 55.15–63.35%, versus the national reference of 64.79%.
Thus the majority-within result persists, but the exact fraction is sensitive
to geography and weighting. The image-count result is not capture-balanced.

A national ratio need not lie inside the range of subset ratios: each subset
has its own grand/category means, category composition and variance denominator.
The national decomposition includes cross-subset differences within categories;
these ratios must not be averaged as if they were additive contributions.

Some rare types are absent from individual subsets. No absent category is
imputed, and its absence is retained in the output:

| Classification | 20-km subset cells | 20-km types present | 40-km subset cells | 40-km types present |
|---|---:|---:|---:|---:|
| STL landscape types | 5,818–6,228 | 36–38 / 39 | 5,208–6,753 | 35–36 / 39 |
| Agroscope agricultural types | 5,822–6,234 | 51–55 / 55 | 5,215–6,757 | 48–51 / 55 |
| OPAL subtypes | 5,822–6,234 | 23–24 / 24 | 5,215–6,757 | 22–24 / 24 |
| OPAL main types | 5,822–6,234 | 5–5 / 5 | 5,215–6,757 | 5–5 / 5 |
| STL natural regions | 5,818–6,228 | 5–5 / 5 | 5,208–6,753 | 5–5 / 5 |
| Biogeographic regions (12) | 5,820–6,235 | 12–12 / 12 | 5,215–6,757 | 12–12 / 12 |
| Biogeographic regions (6) | 5,820–6,235 | 6–6 / 6 | 5,215–6,757 | 6–6 / 6 |

## Deliverables, checks and measured costs

- [Four-panel figure (PNG)](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task1_geographic_stability_20261229/geographic_stability.png) and [exportable PDF](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task1_geographic_stability_20261229/geographic_stability.pdf). Dots are the four fixed subset estimates; bars show their range, not a confidence interval. Black ticks are national references.
- [Full numerical table (CSV)](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task1_geographic_stability_20261229/summary.csv) includes every subset's cells, blocks, categories and weight total.
- [Complete numerical results](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task1_geographic_stability_20261229/subset_results.json) retain category counts and absent category names.
- [Operation receipt](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task1_geographic_stability_20261229/receipt.json) and [bound checkpoint](qualification_task1_geographic_stability_checkpoint_20261229.json).

All eligible cells were assigned exactly once per block scale. The unchanged
variance kernel's arithmetic checks passed. The 14 national references agree
with their accepted baselines to a maximum share difference of 1.56e-15.
These original checks were author checks. The separately requested independent
review has now reproduced all 112 subset decompositions and 14 national references
from the released arrays with a separate implementation, without importing either
author kernel. It checked eligibility, denominators, all category absences, block
assignment, CSV values and figure sources. No critical defect was found. The result
is now recorded in [RESULTS](RESULTS.md).

The [independent review](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task1_geographic_stability_review_20261229/review.md) and [receipt](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task1_geographic_stability_review_20261229/receipt.json) retain exact checks and limitations. Its single complete command took
3.52 seconds and 316.4 MB peak RSS, with 1.613 GB conservative logical reads.
Physical I/O is unmeasured. Inputs matched the original hashes and remained
stat-stable during this replay; that is not a retrospective certificate for
the original run.

The successful script's main body, including input hashes, computation and plot
writing, took **4.10 seconds**, with **316.9 MB peak process RSS**, one CPU thread
and no GPU. The **1.123 GB logical-read figure is an estimate**, not measured
physical I/O. Deliverable files total 357,106 bytes, excluding receipt/protocol
files. Import/startup, final receipt/hash writing and queue time are outside the
4.10-second timer; complete end-to-end wall time was not separately recorded.

The first launch failed on a one-line syntax error before reading numerical data.
A root-authorized corrected startup launch stayed inside the original task time
and resource ceilings. This exception to the one-launch allowance is explicitly
recorded in [startup_repair.json](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task1_geographic_stability_20261229/startup_repair.json); it is not hidden as a successful first attempt. No further retry or
successor was launched. Input hashes are retained; a separate complete pre/post
file-stat stability certificate was not produced by this lightweight consumer.

Task 1 and its independent review are closed. [Task 2](task2_repeat_eligibility_20261229.md)
supports panorama repeat candidates; its final roster and protocol remain unfinished. No numerical successor starts automatically.
