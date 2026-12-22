# Full-population image-level pattern discovery

2026-10-14. Authorized by the user: “great, lets do that.” Extends the completed
reference-bank analysis; it does not merely assign the previous combinations.

## Population and unit

Use every supported canonical individual photograph in the frozen national
release `9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475`:
the score manifest reports 16,031,413 views, 2,112 rotated coordinates. Verify
every score row against frozen global image ID, capture ID, support bits and
observed-cell count. Keep all source families, observed support levels and
geographic coordinates; report nonfinite-coordinate and unsupported-image
coverage explicitly. No photographic quality or landscape-word filter.
Individual views, captures and acquisition groups are different units. Events
are conjunctions in one image; multiple views do not manufacture conjunctions.
These are existing float16 scores, not newly inferred exact full-precision scores.

All supported images participate in the discovery screen. This is an exposed,
exploratory population analysis, not a train/test or sealed confirmatory study.
Geographic half comparisons and source omissions are descriptive stability
checks after full-population selection, not independent validation or p-values.

## Storage and shared computations

Read original score archives once, verify their recorded identities and compute
full SHA256 identities during the read. Store resumable compact score tiles and
exact float16 histograms on EXTERNAL_2. Subsequent sequential cache passes build
reusable packed pole masks and nominated-pair sufficient statistics; no repeated
image decoding, sparse-token inference, model fitting or cloud/GPU computation.
No image-by-image or capture-by-capture distance matrix is allowed.

Source family and observed-cell support quartiles define conditional strata.
Quartiles are computed over all supported views; ties remain together. Retain
actual occupancy and all source/support categories rather than treating the
strata as exclusions. Number of views per capture is a separate diagnostic.

## Exhaustive pair search

Compute exact whole-population 5%, 10% and 20% per-axis quantiles from the finite
float16 value histograms, equivalent to linear interpolation of sorted scores.
Include <= low and >= high ties and report actual occupancies. Search every
distinct-axis signed 10% pair: 8,916,864 possibilities. Preserve exact pair
counts and source-family × support-stratified marginal-independence expected
counts for every pair, including negative and ineligible pairs.

For comparability, the operational positive-association screen is joint count
>=100, stratified lift>=1.25 and positive excess. These are discovery settings,
not significance or natural-class thresholds. Nominate the best eligible
positive-excess pair incident to each of all4,224 poles, ties by feature IDs;
retain full pole-coverage and pair tables. Include previously nominated pairs
as explicitly marked comparators, without replacing new nominations. No choice
uses names, pictures or check-side outcomes. The representative inventory is
not the set of all recurring patterns or a discrete landscape taxonomy.

## Controls and interpretation

For nominated combinations retain marginal, joint and constituent-only counts,
source/support composition, geographic-block support, capture/group recurrence,
5/20% sensitivity and source omission checks. Ordinary monotone association is
compared with an exact midrank-normal Gaussian-copula reference within the same
source/support strata, using full-population float16 histograms and shared
pair moments. Retain constant/sparse strata as unsupported, with exact matched
coverage for observed and expected counts. A numerical residual is not a
landscape class. Geographic halves use the existing deterministic10km block
hash; neighboring blocks, repeated acquisitions and selection exposure remain
explicit. Any block intervals are conditional descriptive intervals, not
search-adjusted inference. Report overlap/redundancy rather than asserting
distinct types. Computationally expensive additional controls must be measured
and separately reported; do not label unperformed controls passed.

Produce an automatic findings report, complete pair/representative measurements,
same-image membership lookup, coordinates and source/group/support metadata for
human-study use. Reuse measured axis terms verbatim; keep new vocabulary claims
separate from numerical events. Illustrations are deterministic and retain weak
examples; their reporting budget never limits study eligibility. Human studies
assess perceptual coherence and landscape relevance.

## Execution and verification

Local CPU only, initially four threads, shared RAM gate, resumable phase and tile
receipts, no source-file mutation. EXTERNAL_2 is the output disk; preserve at
least100GiB free there. Benchmark actual I/O and kernels before projection of
runtime. Exact fixtures check float16 ordering, signed zero, ties, quantiles,
histograms, masks, counts and stratified expectations. Independently reproduce
bounded real-image membership and pair statistics. Verify complete population
coverage and immutable producer/input bindings. Report actual wall times and
peak memory, distinguishing completed phases from total development time.
