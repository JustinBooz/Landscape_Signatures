# National photographic review workbench

Registered 2026-10-13 before selecting or viewing this instrument's new panel.
Status: implementation authorized; this registration specifies an exploratory
instrument and a fixed descriptive review, not a confirmatory signature test.

## Purpose and inputs

Reuse frozen national model `9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475`
and the existing 262,144 original-capture reference bank. No fitting, new visual
backbone extraction, all-pairs matrix, geography-model substitution or local-axis
restart. Every query retains all 2,112 observed raw coordinates. Reference-bank
coverage is approximate; query coverage is not exhaustive reference retrieval.
The preparation receipt binds reference identities and source arrays.

## Comparisons

Undo the scene rotation mathematically: theta = scores @ scene_V.T + scene_mean.
Content is theta[:2048], configuration theta[2048:]. For efficient exact distance
decomposition, project the bank only into configuration64, then compute content
squared distance = full squared distance - configuration squared distance.
Check the orthogonal rotation and agreement with direct inverse coordinates on
a fixed numerical sample; reject material negative residuals. Float64 accumulation
and deterministic capture-ID ties are required. No whitening or learned weights.

Primary comparison excludes self and known shared acquisition group, matches
supported-view count, and retains every source and support level. Unknown group
identity does not imply independent capture. Exploratory source-family (same or
different), view-count and minimum-geographic-distance controls are explicit
diagnostic arms; all exclusions and resulting counts remain visible.

Four lanes display at most six identities each, without replacement within a
lane (cross-lane duplicates remain visible):

1. Six nearest full-profile neighbours.
2. Among the nearest 1% in content, six most distant in configuration.
3. Among the nearest 1% in configuration, six most distant in content.
4. Full-distance ranks 16, 32, 64 plus three lowest seeded hashes from the
   remaining eligible bank, as predetermined diagnostic examples. These are
   possible counterexamples for human review, not known negative labels.

The near fraction is a nomination choice, not a threshold of semantic equivalence.
Show raw per-block distances and ranks. Repeat contrast selection at 0.5%, 1%
and 2%, reporting top-six overlap. Show source composition, same-source fraction,
retained support and known-group counts for nearest 16/32/64. Show H20
neighbour-count sensitivity with equal total weights per known acquisition
group (unknowns separate), explicitly a geographic-dispersion diagnostic.
Content vectors can retain arrangement information. The global masked-cell
control (approximately .354 versus .651 shuffled) appears only as model-wide
background; no per-card shuffled intervention is implied.

## Fixed panel versus exploration

The audit panel contains 12 new bank queries: within supported-view strata
1, 2, 3 and 4 select the three lowest SHA256 hashes of
`national-review-20261013-v1:<capture_id>`, ties by ID. Exclude every query and
photographed capture identified in the existing direct-recurrence and analogue
review receipts, including the prior 279-query panel. This avoids knowingly
reusing previously reviewed examples; it cannot establish that no one has ever
seen a selected photograph. No photo availability, appearance, source, support
or resulting match influences selection. The deliberately balanced view strata
are diagnostic and not representative of national view frequencies.

Write the selected IDs and input hashes before any photographic recovery. Audit
mode locks primary parameters. Exploration permits any supported capture ID and
explicit diagnostic settings. Every result export records parameters, reference
scope, source identities and the registration hash. Browsing and human notes do
not rewrite the fixed panel. Future pattern hypotheses need their own evaluation
on examples outside those that inspired them.

## Photographs, review and provenance

Keep missing identities and failures. Recover only exact requested canonical
members, reuse verified thumbnails, show all supported views. An 8x8 retained
model-crop diagram is separate from full-context imagery; it is neither an
aligned overlay nor a learned element-contribution map. Contribution maps are
not available in this first version and must not be inferred from support.
Human labels are supporting example, counterexample, capture effect or unclear,
with free text. Store locally and export with query/result identities. No labels
are prefilled and no model-generated landscape names are introduced.

The paused local development results are background only: 71 completed content
contexts, 4 with replicated extensions, 65 with inadequate primary eligibility,
2 eligible but unsupported. They are not per-capture recurrence certifications.
No claims freeze, confirmation access or pause reversal is authorized here.

## Engineering acceptance

Local loopback service; CPU only, bounded thread counts, no cloud expenditure.
Reuse the 2.21GB bank read-only and cache only its 64 configuration coordinates,
norms and small results on the home filesystem. Serialize expensive requests;
cache repeat queries; bound archive readers and photo request size. No new large
write on DISK_4. Measure actual preparation, cold/warm query latency, memory and
new disk usage; report these rather than extrapolated GPU-fit costs. Verify
distance decomposition, exclusion rules, ties, contrast sensitivity, photo
identity/missingness, parameter/provenance exports and real browser use. A usable
first release must retrieve real national examples, preserve failed matches,
and let the user record/export review without refitting the model.
