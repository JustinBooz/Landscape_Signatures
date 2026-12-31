# Package A: primary descriptive pedestrian context

**Selected by the user, 31 December 2026: “Correct it.”** This corrects the
primary mapping target identified in the [support audit](package_a_context_support_review_20261231.md).
It is one finite national A task. Existing strict fields, retrieval evidence
and source measurements remain intact. B–D and the heartbeat do not start.

## Question and product

Map the existing October visual coordinates at observer positions and describe
which observed visual settings surround them along the public pedestrian
network. A context's existence means observed neighbours are available; it does
not certify acquisition independence or a well-sampled landscape distribution.
Local scores and context are separate channels of information.

Deliver four full-coordinate national context fields, their support and
acquisition metadata, a map/inspection product independent of approximate
analogue retrieval, and measured coverage/cost evidence. The earlier fields
retain their exact definition as an acquisition-controlled sensitivity variant.

## Fixed populations and geometry

Use the existing 1,298,354 eligible anchors, their order and public-network
attachments. Retain the frozen graph, original projected positions, outbound
walking distances and radii 100, 250, 500 and 1,000 m. Do not silently change
the 10 m attachment policy or invent connectors for ambiguous/unmatched
panoramas. Their local observations remain in the original catalogue; this
task does not establish that those places have no pedestrian surroundings.

Donors are every permitted, complete-four, identity-safe panorama with a
public-network attachment and track 0, 1 or 2. Use the existing source bank
by reference. Exclude self/same identity, deduplicate identities, and preserve
identity/group protection against test-track access. Include neighbours from
the anchor's recorded group. No test-track scores are opened.

Selection/calibration observations are included solely in this explicitly
descriptive product. Nothing is fitted or selected from its outcomes. Future
independent validation must use separate split-aware contexts; these fields
are not independent validation inputs for their own donor observations.

## Measurements and missingness

Use all 2,112 existing October coordinates. Each distinct observed donor has
equal weight within the network radius. This estimates the distribution of
available observed panoramas, which follows acquisition density; it does not
estimate uniform land area, network length, actual walking exposure or
experience. No coordinate reduction, quantization or new model is introduced.

Compute the full-donor mean and weighted population trace variance with
float64 arithmetic/storage from original float32 scores. A context is
available with **one or more donors**, irrespective of group count. A single
donor has zero empirical trace variance, explicitly flagged as a singleton;
zero is not evidence of a homogeneous neighbourhood. With zero donors, leave
the context missing. Keep local scores unchanged.

At each radius retain donor count, group count, effective sample size,
source/track counts and weight mass, nearest/farthest donor walking distance
and availability/singleton flags. Retain the count and fraction of neighbours
in the anchor's own group, an own-group-only flag, and the count at zero
network distance. Distinct colocated repeat observations are not automatically
duplicates; reuse the existing exact-identity audit and exclusions. Mark the
manifest `descriptive_only=true` and `split_safe_for_validation=false`.
Counts and distance extent are support
descriptors, not a confidence interval or a claim to cover all branches.
Show acquisition composition and sparse support beside mapped values.
Mixed-provider means follow which providers and streets were sampled more
densely. Effective sample size equals donor count under these equal weights.

The existing group-equal, other-group, fit-only, eight-donor/two-group fields
remain a separately labelled sensitivity variant. Differences from the new
fields combine declared membership and weighting changes; do not attribute
them solely to the removed count threshold.

## Execution and checks

Write only a versioned `descriptive_20261231` directory under the national A
evidence root. Reference the existing bank, IDs and anchor roster rather than
copying them. Bind outputs to source receipts, graph/catalogue identities,
this protocol, new code hashes, donor membership and weighting. Resume by
fixed chunks with exclusive locks; reject incompatible or incomplete receipts.

Before production, use focused synthetic tests for zero/singleton/multiple
donors, unequal group sizes, permitted/protected tracks, identity exclusion,
and resumability. Freeze a small real metadata-selected fixture spanning
providers and old zero/sparse/strong support. Independently reproduce its
donor eligibility and direct float64 reductions, including track-1/2 and
same-group inclusion where present. Reuse the accepted graph/routing tests;
do not rerun a general graph audit or unchanged source gather.

Complete every anchor at all four radii. Reconcile full-population support and
donor-track counts, preserve explicit empty contexts, and check representative
payload readback. The map must inspect available contexts without any ANN
recall gate. Display aggregation or point limits must be labelled as rendering
choices, not scientific sampling; exact anchor queries remain available.

## Resources and terminal deliverable

The workstation currently has approximately 97 GiB available RAM and 456 GiB
free on EXTERNAL_2. New means need about 87.75 GB plus compact metadata; the
16.24 GB source bank is reused. Use the existing memory gate, practical RAM
headroom and existing live services. Start with eight workers and one BLAS
thread per worker; use measured throughput to adjust concurrency if useful.
The prior four-scale job took about 34 minutes; the broader donor pool may
take longer. These are forecasts, not arbitrary stopping limits.

Measure elapsed time, memory/I/O and retained output bytes. Permit one
diagnosed implementation correction after a failing check; preserve the
failure receipt. Do not start an unrelated scientific redesign or repeated
review loop. Actual Fable gives one bounded design opinion; Sol implements
and independently checks the changed path. At most three workers including
Fable are active at once.

Finish when the national fields and usable map/inspection product are
complete, their changed arithmetic/eligibility and support accounting are
checked, documentation is corrected, and the reviewed source checkpoint is
published. This task does not require solving distant-analogue retrieval,
certifying signature regions or running human experiments.
