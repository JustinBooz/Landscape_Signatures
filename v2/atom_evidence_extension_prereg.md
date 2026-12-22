# Whole-dictionary content and geographic support extension

2026-09-23. Registered before the new all-atom caption associations and support
concentration calculations. This extends the completed fixed-panel instruments; their
outputs and definitions remain preserved. No new semantic labels, vocabulary admission,
image exclusions, significance tests or pixel masks are authorized by this extension.

## Population and responses

Include every converged ViT-L region atom, IDs 0 through 32767. The caption population is
exactly the corrected pilot's physical-deduplicated native Mapillary population: start
with its frozen joined rows, retain the lowest native global index per valid physical
image ID, then require valid decode and known physical, sequence and creator identities.
Do not select on geographic association, STL, season, altitude, atom activation or words.
The inherited caption-selected population is not a probability sample of all corpus images.
Its selection and missing capture identifiers limit transfer; report them explicitly.

Read existing pooled coefficients with exact native-row and image-UID identities.
The primary continuous response is the mean over valid regions, including observed zero
regions. The paired MAX response preserves the earlier pilot definition. No further
top-k selection or normalization occurs. Nonnegative regional coefficients imply
MAX>0 iff MEAN>0; verify this invariant and calculate ON/OFF only once. Missing responses
are never zero-filled. Compare all eight previous MAX columns against the frozen pilot.

Gemma4 and Molmo2 use the same existing pinned term cache and extraction provenance as
the corrected pilot. Full-scene caption terms are contextual associations, not names of
the regions where an atom activates. Deduplicate each caption's terms to binary presence.
Retain every measured family term in both Mapillary collection routes, including constant
or unsupported route-specific terms. Preserve signs, rare-term supports, geographic name
guesses and boilerplate; do not promote the latter to validated landscape labels.

## Caption estimands

Use the corrected pilot's equations exactly. In each route and creator, each actual
sequence receives equal weight and images within it share that weight. For continuous
MEAN and MAX responses, compute creator-centered covariance and response/term variances,
then average moments equally over all creators, including constants as zero contributions.
Report signed covariance, signed standardized association and response slope with the
same exact-constant and positive-denominator rules. At least two creators are required
for the standardized statistic. Zero covariance with positive variances is supported zero.

For ON/OFF, balance sequences and images separately in the two arms within a creator.
Only creators containing both arms enter their mean prevalence difference. A sequence
need not contain both arms. Report both prevalences, signed difference, eligible creators,
response-varying creators, active images/sequences/creators, and term image/creator support.
Calculate each family and collection route separately. Routes are not independent providers;
caption-family agreement is not independent photographic ground truth.

Store all signed atom×term values in bounded numerical blocks with shared vocabulary and
support arrays. Floating-point precision is explicit and tested. No dense image×image or
atom×atom matrix is formed. Full-dictionary leave-one-creator-out extrema are outside this
initial expansion; the old eight-atom results retain theirs. An explicitly requested
drill-down may recompute the original creator-omission statistic and report its support.
Without that calculation, no new term receives a creator-omission stability claim.
There are no p-values, confidence intervals or multiple-testing admission counts.

## Geographic support extension

Keep the already frozen metadata, seasonal fields, pairs and scores unchanged. Extend
the fixed-panel support audit to all atoms for all four seasons at 1–5 km, under the
existing ≥1 and ≥3 creator-per-half conditions. These are different geographic footprints
and neighbor designs, not a controlled cleaning comparison.

For each atom, retain observed-zero versus active counts in either/both halves on common
cells and comparison endpoints. For each existing directed edge p,q, let

    signed_mass = 0.5 * weight[p,q] * (A[p]-A[q]) * (B[p]-B[q]).

Sum its absolute value by center and by both incident endpoints. Report total absolute
mass, signed positive/negative contributions, strongest-cell incident share and exact cell
identity, and center/endpoint inverse-Herfindahl concentration indices. Incident shares
sum to two over cells; they are not a probability distribution. Concentration indices
are not independent sample sizes. Undefined concentration at zero mass remains missing.
Recompute G and both energies as numerical oracles against every saved score. Retain
the distinction between response support and evidence that a semantic feature is present.

## Verification and interpretation

Certify sparse/dense oracles, hierarchical weighting, constant and rare terms, signed
complements, scaling, missing-response refusal, physical identity, block invariance,
ON/OFF equivalence, and the eight-atom pilot's shared statistics. Geographic checks include
a single hotspot whose incident share is one despite multiple contrast centers, signed
reversal, all-zero fields, exact stored scores and fixed-panel parity. Verify product
hashes and reject stale generation keys. Publish measured pilot memory/time before scale-up.

This removes the eight-atom bottleneck from the evidence inventory. It does not solve
co-occurrence, contextual token leakage, occurrence-specific polysemy or missing local
mechanism validation. Joint displays must retain geographic behavior, measured caption
context, localized photographs, support and competing capture explanations separately.
Generic and season-specific landscape features remain eligible. No scalar assembled
from these descriptive quantities is called a calibrated landscape probability.

## Execution

Use new output generations with pinned inputs, code and this specification; checkpoint
atom blocks atomically and resume only matching products. Keep the old pilot intact.
Enter heavy jobs through the common memory gate, use bounded CPU/memory concurrency,
and preserve caption campaigns and the ongoing dictionary photographic renderer.
