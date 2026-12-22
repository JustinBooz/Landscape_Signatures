# Amendment: atom geography and localized visual evidence

2026-09-23, following the user's clarification while the capture metadata and geometric
feasibility checks were in progress. This amendment has precedence over any reading of
`landscape_content_separation_design.md` that makes repeated-view invariance a universal
landscape admission rule. The exact L/C/I calculator is unchanged; its numerical certificate
continues to cover its algebra, not a semantic filter.

## Positive evidence and competing explanations

The primary positive inquiry is the geographic organization of **continuous atom responses**
and what their localized activity depicts. Assess structure at multiple spatial scales,
including but not limited to known biogeographic regions and altitude. No STL/bioregion
specificity requirement is introduced: generic, widely shared and within-type features
remain eligible. Strong spatial structure is positive evidence to investigate, not by
itself a landscape label; capture routes and seasonal acquisition also have geography.

Geodata characterize the setting and help interpret spatial patterns. They do not label the
image, infer its viewing direction or determine any regional pixel class. A forest location
may contain a photograph of a town with no visible forest. Analyze geography of the actual
atom response, then verify the depicted content, rather than copy environmental attributes
onto pictures. Existing full-table identity checks establish join correctness only.

The stored converged region-atom geographic analysis is a starting evidence source. Its
1-km comparison grid, capped selector, frame-maximum responses and capture-residualization
contract must remain explicit. Do not silently relabel those outputs as an adaptive,
full-corpus, occurrence-level analysis. Reuse verified atom identities and existing fields
for interpretation/audit; a new adaptive analysis needs its own response, weighting,
multiscale and uncertainty contract before production.

Capture contrasts test whether apparatus, contributor routes, viewpoint or image-processing
conditions can explain the geographic pattern. They do not have veto power over positive
landscape evidence. The full native-Mapillary metadata job and bounded image-view audit
continue as useful controls. Other sources and unmatched images stay in the scientific
population, with their evidential support distinguished.

## Seasonal structure and appearance

Separate persistence of a physical setting from sameness of visual appearance. Winter and
summer photographs need not match in atom activity, pixel appearance or ORB correspondences.
Failed cross-season matching is inconclusive about landscape content.

Where data support it, estimate geographic patterns within seasons and test their
replication across independent acquisitions **within the same season**. Compare seasonal
fields explicitly: persistent geographic contrasts, season-specific geographic contrasts
and local differences may all describe landscape. Preserve geography×season interaction;
global residualization of month would otherwise remove potentially meaningful structure.
Unknown dates remain unknown and do not acquire invented seasons.

Time-of-day exposure, cloud/fog, glare and reflections still require the separate appearance
and visibility tests in the base design. A geographic or seasonal pattern alone neither
validates nor invalidates them. The distinction includes whether activity describes visible
landscape properties, an acquisition artifact, or loss of access to that landscape. Reflections
on water or built surfaces can be landscape content; windshield interference needs evidence
of that mechanism.

## Localized exemplars and scale-up

Connect atom maps and quantitative evidence to the existing twelve localized examples and
additional reproducibly sampled photographs across places, sources and seasons. Strong
examples reveal candidate meanings, while random firing examples reveal mixtures and failure
modes. Retain non-extreme occurrences and explicit missing coverage. DINO.txt and caption
terms are supporting measured language, not selectors of geographic validity.

A result that an atom is geographically organized does not establish that every firing is
landscape content. Keep occurrence-specific evidence and contextual-token leakage tests.
The intended practical output remains image and region prioritization with separate
landscape, acquisition, appearance and uncertainty evidence, followed by interpretable axes.
Neither a new global semantic label for every atom nor visual invariance across all captures
is a prerequisite for recognizing supported landscape content.

## Geographic estimand and immediate bounded diagnostic

The proposed full-corpus positive statistic is a replicated continuous geographic contrast.
For each atom, season and source, form adaptive-cell responses by averaging valid regional
coefficients within frame, then frames within acquisition×cell, then acquisitions equally
within cell. This defines a capture-balanced view of the observed image population, not an
area-weighted census of the physical landscape. Retain source-specific fields and their
coverage; do not let incomparable source mixtures silently define a pooled field.

Split whole known creators/acquisitions into separate halves within each season, with
physical-image duplication purged across halves. These are intended independent replication
groups; distinct provider IDs do not prove distinct physical rigs. On commonly supported cells
p and q, estimate, for a fixed physical separation band h:

    G(atom, season, h) = mean[(A_p - A_q) * (B_p - B_q)] / 2

A and B are the two capture-group fields. Positive G means that between-place contrasts
recur across groups at that scale; negative G means reversed contrasts. Report both contrast
energies, normalized agreement, support and creator concentration alongside signed G. An
undefined or near-zero result does not exclude ubiquitous, rare, within-type or poorly
sampled landscape features. Repeat within broad STL contexts without requiring STL specificity.
Unknown dates remain a separate descriptive arm; no season is imputed. Seasonal fields are
compared after within-season replication, with no cross-season invariance requirement.

Pair construction must use bounded spatial-index neighborhoods, fixed separation bands and
equal cell participation. No all-pairs matrix is permitted. Adaptive cells cannot establish
structure at scales finer than their spatial support. The final band choices, overlap/support
requirements, source balancing and uncertainty calculation require registration and numerical
certification before full production. Repeated group splits are sensitivities, not additional
independent replications. This statistic is specified, not implemented by the L/C/I certificate.

The immediate pilot uses the existing 35,825-image caption-selected response cache for atoms
1314, 2615, 2985, 3077, 2148, 3496, 13760 and 31096. Its response is the **untruncated frame
maximum**, explicitly distinct from the eventual primary regional mean. Native Mapillary rows
are joined to actual sequences, creators and dates. A protocol is frozen before inspecting
effects. With equal weight per sequence and per image within sequence, decompose covariance
between atom response and altitude-band indicators into within-sequence and between-sequence
components. Preserve signs, constant/unsupported responses, seasonal strata and creator
concentration; leave-one-creator-out ranges are sensitivities, not confidence intervals.

The diagnostic asks whether an association changes along journeys traversing different
altitudes or chiefly reflects which journeys occupy which altitudes. It neither causally
partitions landscape/capture variance nor establishes pixel semantics. A camera-fixed response
can carry a between-journey geographic association; a changing within-journey response may still
reflect weather, viewpoint or contextual encoding. Localized content and independent acquisition
replication are the next evidence to inspect. This selected pilot precedes any new full code scan
and cannot authorize corpus-wide filtering.

Current state: scientific scope clarified; earlier metadata audits remain valid within
their stated scope. Geographic replication and local/appearance validation are not completed
by this amendment, and no automatic corpus filter is authorized by an association alone.
