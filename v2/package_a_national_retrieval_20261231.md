# National A retrieval supplement

This fixes the comparison implementation for the [selected national A expansion](package_a_national_protocol_20261231.md), before indexing or searching its new fields. It does not start another package. The target is a useful full-population recurrence catalogue with measured search limitations, not exhaustive national pairwise computation.

## Populations and metric

The local channel queries and references all 1,298,354 eligible public-network anchors in the frozen census. The context channel uses the subset with supported exact full-donor group-equal 500 m means. Local-only scores for other allowed panoramas remain accessible through the source accessor and coverage inventory, outside this comparison population. Preserve original source codes and three provider families: Google, Mapillary (codes 1/2), Apple.

Build one HNSWFlat/L2 index per provider family and channel in the full 2,112-dimensional geometry. No PCA, whitening or product quantization. HNSW M=24 and efConstruction=80. Set build/search numerical-library threads explicitly (initially eight, reduced during overlapping field computation if needed). Retain the actual serialized index and its build parameters/hash; parallel graph construction is not claimed byte-identical on a rebuild.

The float32 local index retains source precision. A context index's float32 copy is a search proxy for the retained float64 exact mean. Final candidate distances are recomputed as Euclidean distances from source-precision locals or float64 means, using float64 arithmetic. They are labelled **local L2** and **exact-context-mean L2**, never energy distance or experiential equivalence.

## Constrained lists and controls

Partners must have a different recorded group and be at least 100 km away in LV95. Search separately against each provider family. Start efSearch/overfetch at 256; widen to 1,024 then 4,096 if either the raw or diversity list is short. Retain eight raw matches and eight diversity matches per target family, with exact final-distance ordering and capture-ID tie breaks. Diversity permits at most one match per recorded group and occupied 1 km cell. These cells prevent repeated examples from one locality; they do not define landscape resolution or regions. Keep raw rankings separately so this display policy does not silently change the underlying score.

Expose candidate counts, search depth, eligible candidates, support and list shortfalls. A short approximate list is not proof that no additional valid distant partners exist. A full list is not proof of exhaustive nearest-neighbour retrieval. Report incoming-match concentration and the source/provider-pair breakdown of recurrence and local/context overlap.

Select 32 outcome-blind distant controls per query and target provider family using seed 20261231, matched on the target query's low/high 500 m donor-support stratum where available. Unsupported local-only comparisons retain a separate support label. Apply the same distance/group constraints. Pre-index provider/support pools once. For large pools, draw uniform metadata candidates in seeded blocks and reject ineligible/duplicate entries until 32 unique controls are found, with a finite 8,192-candidate ceiling. This avoids a quadratic whole-pool scan for every anchor. Report the candidate-pool size, attempted draws, retained unique controls and any censored shortfall; the exact eligible population size may remain unknown. Pools of at most 4,096 entries can be enumerated and sampled with replacement only when fewer than 32 eligible partners exist. Never equate a capped search with proof that no eligible controls exist. A comparison's rank within these controls is descriptive and finite, not a p-value or an area-prevalence estimate. Preserve selected IDs/seeds. Provider stratification alone does not eliminate acquisition or donor-composition effects.

## Search qualification

Before opening vectors for retrieval qualification, freeze a 96-query panel from eligible metadata and materialized donor counts only: 12 per original source code crossed with low/high 500 m support, geographically spread by seeded occupied 20 km cells. Low/high divisions use provider-specific supported-population donor-count medians, with deterministic tie handling and recorded actual counts. If a required cell cannot supply 12, report the available count without outcome-driven replacements. Freeze query IDs and their hash. All are non-test and pass the original identity/attachment gates.

For both channels and each target provider, compute exact full-reference distances for these queries in bounded blocks, applying the same distance/group and diversity constraints. This is a small fixed audit panel, not national all-pairs computation. Compare raw and diversity recall@8, with denominator the smaller of eight and the exact eligible list size; zero-denominator cells are unavailable, not perfect recall.

Admission requires mean observed recall of at least 0.95 overall and at least 0.90 in every source/support/target-provider stratum with eligible exact results, separately for raw and diversity lists and each channel. Report individual-query minima and shortfalls too. These are coordinator-chosen engineering acceptance criteria, not statistical guarantees for every Swiss location.

If the initial configuration fails, allow one diagnosed global search-budget escalation (higher ef/overfetch, retaining the same metric and population). Preserve both results and disclose reuse of the same diagnostic panel. Do not tune scientific populations or discard failing strata. A second failure leaves retrieval unqualified and exposes the missing capability; completed national fields remain valid. No repeated general review loop or automatic switch to national exhaustive pairwise search.

## Execution and handoff

Before the countrywide retrieval pass, measure a bounded index/query batch and forecast full runtime, memory and output using actual support counts. Resume fixed query chunks with model, source, index, configuration and panel bindings. No hidden downsampling of the query population. Recompute full empirical energy distance only where explicitly requested or covered by a later frozen verification population; never fill an uncomputed energy field from mean distance.

The national catalogue must expose support, provider/acquisition metadata, exact versus approximate operations and a route to inspect exact photographs for a requested anchor and its matches. Photo availability is not photographic validation. The same finite A handoff includes coverage, costs, search qualification and unresolved limitations. B and the heartbeat remain unstarted/paused.
