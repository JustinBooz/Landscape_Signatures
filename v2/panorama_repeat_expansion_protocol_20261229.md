# Expanded panorama repeat experiment

29 December 2026. User: “More comparisons as many as it takes.” This selects
continued collection and measurement within the repeat experiment. The earlier
19-contrast result remains a separate pilot. This protocol is fixed before any
new encoder effects are read. Machine batches have resource limits; the pilot's
capture count is not a scientific stopping rule.

## Scientific question

How consistently do visual differences between places within an expert STL
reference category recur in different visits? Broaden the geographic and
acquisition support of that test. This helps establish which measured visual
gradients describe persistent differentiation among photographed places.
It does not assume STL categories are natural types, equate a repeated contrast
with invariant place identity, or make a road-accessible sample representative
of Switzerland. Three frozen encoders are not five representation families.

## Sampling and acquisition

Select complete quartets from metadata: two distinct places, each with two
distinct captures at least 365 days apart under conservative date precision.
Every within-place offset is at most 10 m in EPSG:2056; prefer closer matches.
Require the same source, exact ordered YYYY-MM tuple and uniquely mapped STL
category at both places. Preserve all returned years, sources and unsupported
candidates. Same-calendar-month repeats and other-month repeats remain separate
reported arms. Cross-provider contrasts are exploratory and cannot isolate a
provider effect.

All actual camera coordinates must pass the existing training territory,
2.5 km protected-territory and 1 km human-site exclusions. A valid discovery
anchor does not establish a valid camera position. Resolve Google reference
IDs to their own position, date and image-size records before image admission;
an empty API history array does not establish the absence of repeat visits.

Exclude the 59 previously scored capture IDs from the new cohort. Mark a new
contrast as **pilot-adjacent** if either place lies in a 5 km LV95 cell containing
a previously scored place. The primary fresh-area set excludes those cells;
the adjacent set remains useful and is reported separately. Also report
overlap at 20 km. Grid separation is not evidence of independence. New-area
anchors use an outcome-blind STL-stratified geographic frame; harvesting only
around earlier successful locations is not the entire expansion strategy.

Build sparse candidate graphs for 100–500 m, 500–2,000 m and 2–20 km
between-place separation. No dense geographic distance matrix. Select globally
disjoint capture IDs and place centres (20 m separation), including across
arms, for the primary cohort. Use round-robin allocation across geographic
cells and available STL/source/date strata, then maximum within-place offset,
between-place distance and stable capture IDs as deterministic tie breakers.
Use at most three primary contrasts per 5 km cell in the initial allocation;
retain additional eligible contrasts in the candidate roster. This allocation
limit prevents one road dominating the first batch; it is not an eligibility
definition for the landscape or a prohibition on later separately frozen waves.

The initial support objectives are 30 fresh-area geographic components, eight
STL categories with three components each, ten strict same-calendar-month
components, ten non-Google components, and ten components at 500–2,000 m.
These are operational targets for a substantially broader experiment, not
power calculations, independence guarantees or publication thresholds.
Report what is achieved and what remains unsupported. Do not silently lower
identity or protection requirements to meet a count.

Initial metadata jobs each permit 2,000 HTTP attempts, 256 MiB and 30 minutes.
One targeted repair may reuse retained responses within the original cumulative
budget and deadline. Subsequent waves must have their own frozen inputs and
metered caps; allocate from metadata yield of new geography/acquisition support,
never from effect magnitude or sign. Give productive non-Google lanes room to
expand. Stop a source after two successive completed waves add fewer than two
new geographic components, unless a specific diagnosed acquisition defect has
one justified targeted repair. Provider failures remain recorded, not inferred
absence of imagery. The first expanded result closes after at most three
metadata waves per active lane, or the objectives are met, whichever comes
first. This is a finite resource checkpoint, not proof that more evidence could
not be useful.

Freeze a download manifest and a request/byte/wall envelope from measured
provider costs before each image batch. Complete quartets in frozen order;
preserve incomplete records and original responses. Use existing EXTERNAL_2
storage with at least 40 GiB free, no paid compute and no unique-data deletion.

## Matched measurements and exclusions

Resolution is a comparison condition, never capture eligibility. The quantity
batch targets a 1,664 × 832 equirectangular angular canvas, reducing every
quartet member further if any has lower actual supported resolution. Do not
claim a 518-pixel output contains 518 independent source samples. Match source
angular bandwidth, FOV and rendering within every comparison; record effective
resolution separately. This lower acquisition level is an explicit bandwidth
tradeoff made under the user's quantity priority, not a numerical precision
reduction. Reuse retained higher-resolution originals where available.

Use the existing calibrated projection, 64° FOV, 518 × 518 RGB output and
JPEG90/subsampling0. Narrow calibrated Apple support remains a separately
matched FOV arm. Render four camera-relative directions and, where supported,
the +45° set. Do not assert certified world-bearing equality. The first ten
percent of eligible Google quartets by stable SHA order may receive a separately
budgeted 3,328 × 1,664 resolution sensitivity, selected before effects. No
effect-driven high-resolution remeasurement.

Visually audit every selected capture for tunnel interiors and applicable
road-level/viewpoint mismatch before graph freeze. Apply the existing magenta
corruption flag. Preserve originals, labels and exclusion counts. Darkness,
landscape change and lower resolution alone are not exclusions. Ambiguous
enclosures need adjudication, not an automatic acceptance or rejection based
on embeddings. Separate known bridge-deck/road-below comparisons.

Use unchanged production DINOv3-7B, AIM-7B and V-JEPA2 preprocessing and weights,
native BF16 inference/normalization, FP32 saved descriptors and FP64 analysis.
The model caches are present; no replacement models or new weight downloads.
GPU work enters the existing memory gate and preserves live services.

## Frozen analysis

Retain C = (iA − jA) · (iB − jB) and
D = (||iA − jA||² + ||iB − jB||²)/2, using means of the four native normalized
view vectors without renormalizing those means. Report individual C, D and C/D,
pooled sum(C)/sum(D), denominators and the algebraic reconstruction check.
Do not call this variance explained.

The primary cell is fresh-area Google, exact ordered date-month tuple,
100–500 m, standard FOV, phase-zero, DINO. Report strict same-calendar-month
and other-month subdivisions together with the combined cell. Other encoders,
sources, distances and viewing phases are prespecified replications/sensitivities.
No result is selected for being the most favorable.

Build dependence components linking shared captures, known acquisition
sequences, or shared 5 km cells. Separately report source × ordered date-month
campaign proxies, capture years, STL categories and 20/50 km geographic support.
These are measured/proxy dependencies, not proven independent sampling units.
Alongside pooled alignment, report the equally weighted mean of component
alignments, and leave-one-component, campaign-proxy, STL, year and 50 km region
out where the remainder has support. Components with zero denominator remain
undefined, with their counts reported. Do not manufacture inferential certainty
from a minimum cluster count. No population p-value or confidence interval is
admitted solely because six, twelve or thirty components were collected.

Controls and sensitivities, fixed before effect access:

- Mismatched-place contrast: deterministically pair a contrast's first-visit
  difference with a different component's second-visit difference, matched on
  provider, STL, ordered month tuple, FOV/resolution and distance band where
  possible. Order by SHA256 of `repeat-control-20261229` plus stable quartet
  ID; choose the first cyclic candidate from a different component. Report
  reuse and unmatched support. This is a descriptive geographic control,
  not an exchangeable null with a guaranteed expectation of zero.
- Same-visit phase agreement: compare phase-zero and phase-45 place differences
  within each visit with the same C/D formula. This measures view-sampling
  sensitivity, not a mathematical ceiling on repeat alignment.
- Phase-zero, phase-45 and eight-view repeat results, where all members support
  the corresponding views. Common eligible rows are explicit.
- Both offsets ≤3 m versus the remaining ≤10 m cohort; same-calendar-month
  versus other-month repeats; resolution and FOV strata; known road-level arms.
- Same-place cross-visit and different-place within-visit cosine distances,
  plus the proportion of contrasts in which the former exceeds the latter.

The exact selected graph, exclusion labels and analysis-source hash must be
frozen before new effects are read. A technical canary may inspect shapes,
finiteness, normalization and costs only. Compute all frozen cells once and
obtain one independent numerical replay from saved per-view descriptors,
including graph membership, controls and component summaries. Preserve failed
attempts and measured costs. Numerical acceptance does not imply population
representativeness or eliminate unmeasured camera effects.

## Completion and further evidence

Deliver the expanded support table, matched photographs, all frozen results,
controls, independent replay and a concise account of supported, unsupported
and contradictory findings. Do not add observations to this cohort after
reading its effects. Further productive acquisition under the user's request
becomes a separately frozen replication wave; it is never merged into the
first result to obtain significance. No heartbeat or unrelated national
production is started by this protocol.

Claude Fable reviewed the design in session
`6228cce7-105f-46db-9feb-8deb636aa033`. Its review and the coordinator's explicit
accept/revise decisions are retained in the expansion evidence directory.

Pre-effect implementation clarification: the per-batch selector's three-primary-
contrasts-per-cell count resets between batches. The final allocation applies
that existing cap globally, in frozen acquisition order (Google first batch,
Apple, Google second batch), preserving existing supplement labels and moving
overflow contrasts to the within-cell supplement. No capture or measurement is
dropped, and visual exclusions do not trigger backfilling. The original
acquisition manifests and `allocation_repair_receipt.json` remain retained.
The unchanged numerical engine validates complete descriptor/model provenance
first; the additional diagnostics require its successful result bound to the
exact graph and feature-manifest hashes.
