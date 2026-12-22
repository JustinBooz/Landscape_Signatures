# Visual recurrence across levels of visual detail

User authorized this improvement on 2026-10-13 after observing that accurate
Swiss localization can miss broader landscape homogeneity. Preserve the released
conditional-geographic localizability instrument as a separate measurement.
This instrument estimates resemblance to actually photographed distant
environments. It does not weaken or refit the geographic predictor.

## Measurement

Use the frozen model `9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475`
and every supported capture's 2,112 raw, unwhitened observed coordinates. No
axis truncation, semantic categories, geographic averaging or predicted
geographic coordinates enter the visual comparison. Retained-patch processing
and view aggregation remain those of the frozen release.

For query profile z and reference profile z_j, visual affinity is
`a_j = exp(-ln(2) * ||z-z_j||² / tau²)`. Thus tau is the native visual distance
that receives half affinity. The same tau applies everywhere in Switzerland.
For minimum geographic separation r, the primary score is the mean a_j over
reference captures at least r kilometres from the query. Exclude the query's
registered acquisition group when known, including the query itself.

This is a raw affinity index in [0,1], not a national percentile, probability of
human-perceived sameness, fraction of identical environments or time trend.
All poor matches stay poor; normalizing them into a probability distribution
must not make a rare environment look homogeneous. The weighted geographic
RMS separation of pairs of reference locations is secondary context, calculated
from weighted coordinate moments as sqrt(2 trace(covariance)). It is not
entropy or an effective area. Coordinates remain observed capture locations.

## Tolerance and distance controls

Report a curve on tau = sigma * 2**[-2,-1.5,-1,-0.5,0,0.5,1], where sigma is
the already measured median full-profile distance in
`distribution_recurrence_20261012/PREPARED.json` (approximately 0.70636).
That prior panel uses broad geographic coverage and is not a calibration of
human similarity. The seven evaluations sample a continuous mathematical
function; they do not identify seven natural landscape levels. The middle
evaluation is an interface starting value only. Photographs and absolute
match distances explain what each setting permits. The interface shows the
currently computed evaluation, without pretending interpolation is a new fit.

Evaluate minimum separations 20, 50 and 100 km as selectable, plainly labelled
geographic comparisons. These are practical distances, not inferred boundaries
of landscape sameness. Default 50 km continues the existing distant-comparison
view; report the others rather than selecting whichever gives expected rankings.

## Reference population and computational approximation

Reuse the existing equal-capture, hash-selected training cohort from the
localizability preparation, restricted to the identical official Swiss polygon.
Select a nested deterministic hash reference of 16,384 captures. Production
queries use the first 8,192 as a computational approximation to the photographed
capture distribution. Every original supported capture is queried. Out-of-country
rows remain accounted for and unscored, as in the preceding instrument.

Compare 4,096, 8,192 and 16,384 references on 256 deterministic tuning queries,
with independent reference halves, and retain errors, rankings, effective
reference support and runtime. Reference size is a numerical budget, not an
assertion that these images exhaust landscape variation. Do not silently drop
low-support queries or give their best available match semantic legitimacy.
Record different-source-family sensitivity on the same panel. Since its
tuning/gallery groups are disjoint from training, also compare known-group
exclusion against inclusion on 32 deterministic reference queries, always
excluding the exact query capture. These change the comparison population and
remain labelled comparisons; this is group inclusion sensitivity, not a
claim to have balanced or reweighted all acquisition groups.

Source counts, reference counts, mean affinity, weight effective sample size
and finite-reference standard error remain accessible. The standard error
describes Monte Carlo reference sampling; dependence between captures means
it is not a calibrated confidence interval for landscape homogeneity. Repeated
capture routes and collection biases remain potential influences. No claim of
spatially balanced national land-area representation follows from capture weights.

## Photographic evidence and release

Use the existing exact-capture gallery and available photograph catalog,
recovering their full vectors from bound score shards. Show the query, actual
distant photographic alternatives, native distance, affinity at each tolerance,
source, coordinates and exclusions. Select alternatives by the measured scores;
do not search for photographs to force an expected suburb/village contrast.
The photograph catalog is availability- and prior-axis-selected, so its examples
are illustrative and do not define the national statistical reference.

Focused checks cover exact known distances, the half-affinity rule, same-group
exclusion, geographic thresholds, constant-profile and no-match cases, support
accounting, weighted geographic moments, and deterministic checkpoint/resume.
Verify float32 blocked distances against float64 on actual panel rows. No
dense national all-pairs matrix is formed. After numerical and photographic
inspection, publish the new raw-score layer with the preserved localizability
comparison, consistently labelled evidence, and versioned provenance.

## Execution

Checkpoint per original source shard, bind model, metadata, source arrays,
reference order, parameters and code hashes. Read the existing mmap cache;
do not duplicate 80 GB. Use the common memory gate, up to 12 CPU equivalents
and 16 GiB. Do not interrupt occupied GPUs or unrelated work. The initial CPU
panel projected approximately 2.66 hours nationally. After the Biel task
explicitly released GPU 1 (RTX 4090), an equivalent blocked CUDA implementation
is allowed on that card only: float32 full-coordinate products with TF32
disabled, float64 moment accumulation, and actual-panel CPU parity before
production. Preserve the CPU panel as an earlier numerical receipt. Output is
`/media/jubooz/DISK_4/visual_tolerance_recurrence_20261013/`; keep additional
storage below 10 GB and respect other workers' reserve. Archive the previous
website presentation before publishing through the existing Cloudflare project.
