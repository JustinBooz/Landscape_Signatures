# All-years panorama acquisition for repeatable landscape differences

29 December 2026. User-selected extension of the [repeat experiment](comprehensive_repeat_20261229.md) and [10 m amendment](comprehensive_repeat_amendment_20261229.md). This additional contract leaves the already frozen numerical experiment unchanged.

The objective is to test whether visual differences within expert landscape categories recur across visits, acquisition groups and providers. The existing cohort is geographically and operationally concentrated. More images on its current routes would not resolve that weakness; this collection prioritizes broader type and geographic support.

## Discovery and matching

Search all capture years exposed by Apple Look Around, Google Street View, Bing Streetside, Mapillary and Panoramax through the existing streetlevel and project adapters. Reuse archived raw metadata before new queries. Keep original date precision, provider/creator, collection/build/sequence identity, coordinates, heading and available camera metadata. Distinguish absent coverage from failed requests, unavailable historical lookup, missing credentials, missing dates and unsearched areas. An all-year query is not proof that a service returns its entire history.

The initial outcome-blind search frame has 186 anchors in 62 areas across 31 official STL categories. Eight categories did not support the current protected-area and three-anchor grid rule; they remain unsearched rather than being declared absent. Anchors are discovery locations, not accepted camera positions. Recheck each actual observation against the official category polygons, training geography, the 2.5 km protected-territory buffer and the 1 km human-study-site exclusions. No human-study outcomes enter selection.

Retain all metadata years and seasons. Match actual same-place positions at **no more than 10 m**, prioritizing smaller distances; a multi-observation site must satisfy every pairwise distance. Separate temporal repeats within each provider, cross-provider matches, and same-visit nearby-position controls. A missing provider does not discard an otherwise useful temporal repeat. For the primary season-controlled Google repeat arm, require the same calendar month and a conservative minimum interval of 365 days, calculated from the reported date intervals. At month precision, consecutive-year same-month observations do not guarantee that interval; retain them as a separately labelled sensitivity group. Other-season and shorter-interval records remain available without being silently pooled into the primary arm. Apple temporal repeats are eligible for their own arm when historical records support them.

A within-category contrast needs at least two distinct places separated by 100 m or more. Multiple images, years or provider IDs do not automatically constitute independent acquisition groups. Report usable geographic blocks, type coverage, acquisition dependence, positional strata and attrition before fitting models or inspecting embedding outcomes. Do not select sites on the strength of observed visual agreement.

## Bounded work and preservation

Two acquisition workers have exclusive source/output scopes. The Apple/Google worker has a cumulative ceiling of 600 metadata calls, 512 MiB response bytes and 900 seconds for this batch. The additional-source worker has 150 calls, 128 MiB and 600 seconds. Queries are serial and rate-limited, with exact raw-response caching, durable request receipts and no use of the retired Google search route after its failure was identified.

Before imagery, save a candidate manifest and a full-resolution download plan. The first Apple/Google image pilot is limited to six qualifying matched sites, 1 GiB total image response bytes, 1,000 tile/face calls and 900 seconds, with at least 40 GiB free on the target disk. These are operational ceilings, not a scientifically sufficient sample size. Preserve original Google JPEG tiles and Apple HEIC faces without recompression; manifests reference the authoritative downloaded bytes rather than making standing duplicate copies. Resume from verified receipts. No new encoder extraction or model fitting is part of this collection batch.

Actual Fable consultations reviewed the experiment and harvest design. A separate Fable worker independently replays the completed numerical experiment, with its own bounded source and receipts. Subsequent acquisition findings and decisions must be independently checked before scientific admission. The three-worker campaign limit includes Fable. No heartbeat or automatic national production is restarted.

## Evidence and status

The [collection report](panorama_harvest_20261229.md) records actual queries, downloads, coverage and failures. The existing-source inventory is retained at:
`/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/all_years_panorama_sources_20261229.json`.
Its archived year counts are scoped to their original collections and may contain tile duplicates; they are not a national panorama census.
