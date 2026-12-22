# Global-axis pairs: numerical extraction, not editorial examples

User correction: pairs must be products of the analyses, not photographs sought
to illustrate an interpretation. Latest steering: **prioritize the global axes**.
The previously delivered 15 editorial pairs do not satisfy this requirement.

This extraction reads completed outputs; it does not fit or change an instrument.
The ten primary displayed axes are ordered by the existing 5-km Moran I across
all 1,024 global directions, following the preference for broad geographic
structure. The first ten eigenvalue-ordered axes are also shown, separately.
Neither order is a claim that ten natural or semantically validated axes exist.
Stability and variance remain separate columns, without a new confidence score.

Each pole photograph is selected from the full eligible score store: nearest
to the stored q5 or q95, the centres of the existing outer deciles. Swiss coverage
is the external membership covered bit only; no category label chooses a row.
Exact-distance ties use a deterministic SplitMix64 hash of the frozen compact
row. This avoids privileging earlier source-sorted rows. Original IDs and the
compact-to-original mapping are retained. No image availability, caption term,
source preference, season preference or visual inspection changes the choice.

q1/q99 and q10/q90 alternatives are recorded in the same scan, without choosing
the nicest result afterward. Stored quantiles refer to the complete score
corpus; image display eligibility is Swiss coverage. Thus the operation is
nearest to a global target, not a recalculated Swiss-only percentile.

These are score-typical pole observations, **not multivariate pole medoids**.
A photograph can be uninformative or capture-confounded and remains in the
result. That is evidence about the axis/selection, not permission to replace it
with an appealing example. Metadata is joined after IDs are fixed. Canonical
tar resolution or the existing canonical-UID release cache supplies the image.

Driver: `scripts/one_off/derive_global_axis_pairs_20260927.py`.
Output: `graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/campaign_findings_20260927/global_axis_pairs/`.
Selection rules, full axis ranking, percentile alternatives, fixed IDs and image
provenance accompany the HTML. Regional pair extraction is deferred by the latest
steering; its draft driver has not been run.


## Expansion, 2026-09-28

Twenty observations per displayed direction (ten per pole), requested by the user.
The prior exhaustive scan found exact q5/q95 matches for every pole; the expansion
retains the ten smallest SplitMix64 row hashes among all exact matches, scanning
the complete covered score store again. Thus the original winner is retained and
no new percentile, semantic filter or geographic stratification is introduced.
All sixteen directions are retained (320 selection slots). Maps show camera
locations over the six biogeographic regions, with L01–L10 / H01–H10 identifiers.
These are not ten paired geographic contrasts or statistically independent sites.
Driver: `scripts/one_off/expand_global_axis_examples_20260928.py`.
