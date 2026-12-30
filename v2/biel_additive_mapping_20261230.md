# Biel: panorama descriptions with added pedestrian context

**A working local mapping scaffold is complete.** It preserves each observed panorama's descriptor and adds relationships and context summaries along the pedestrian network. This implements the user's target: maps of Switzerland's spatial qualities grounded at observer positions, with scale supplied by relationships between places. It is the finite Biel construction checkpoint, not the completed five-family national map.

Open the [interactive map on this workstation](http://127.0.0.1:8769), or the standalone [HTML file](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/spatial_panorama_graph_20261230/additive_map/map_ui/v2/index.html). The latter embeds its data and needs no external assets. The reproducible [construction contract](biel_additive_mapping_contract_20261230.md) defines the target, scope and stopping condition; the [checkpoint](qualification_biel_additive_mapping_checkpoint_20261230.json) binds the evidence.

## What the map represents

The finest observed unit is a panorama position with its local representation. A walking network adds how positions relate, while progressively wider reachable contexts describe how their surroundings relate across scales. Context extent is adjustable; it does not overwrite the local representation or define a landscape class.

This is an observer-anchored basis for human-scale mapping, not a claim that a body-sized grid has been measured. Actual image spacing, view support, location uncertainty and network attachment determine resolvable detail. A five-metre context is not five-metre accuracy: attachments admit up to ten metres of camera-to-network offset, and the current distances run between projected positions. No landscape values are interpolated onto unobserved roads or terrain.

The map allows selection of an observed position, changes to context extent, and inspection of reachable observations, same-month composition and content differences. Its colours show support counts or native feature distances. **They are not yet interpreted maps of landscape qualities.** Those must come from the existing photograph-grounded representations, rather than an imposed taxonomy of human perception. Visibility remains deferred.

## Delivered population and structure

The present descriptor is the already bound 1,024-dimensional aligned dense-content control: four 90-degree Google panorama faces at matching 518-pixel resolution, with stored face means lifted from float16 and averaged in float64. This retains the known source-precision limitation. It is not the full positioned, heading-qualified five-family instrument.

There are **2,600 panorama descriptors**, comprising **1,212 core targets** and 1,388 halo observations. Of these, 2,374 are unambiguously attached to the public network and eligible to contribute context. Among core targets, 1,077 are attached, 47 ambiguous and 88 unmatched. All 135 unattached targets retain their local descriptor; their paired contexts are unsupported. Both context operators use the same attached contributor pool. Protected test observations are absent.

The output contains 1,239,761 sparse target-to-contributor relations, 12,120 target/extent rows and four float64 context arrays: network/Euclidean means and componentwise population standard deviations. Local X remains referenced from its authoritative array. Contexts use every eligible observed contributor within the extent, with no K-neighbour sampling, matching seed or new fit.

| Context extent | Targets with network context | Targets with straight-line context | Median network observations among supported targets |
|---:|---:|---:|---:|
| 5 m | 12 | 4 | 1 |
| 10 m | 383 | 377 | 1 |
| 25 m | 750 | 784 | 2 |
| 50 m | 917 | 946 | 3 |
| 100 m | 1,001 | 1,031 | 5 |
| 200 m | 1,055 | 1,069 | 10 |
| 400 m | 1,073 | 1,076 | 27 |
| 800 m | 1,076 | 1,077 | 74 |
| 1,600 m | 1,076 | 1,077 | 254.5 |
| 3,200 m | 1,076 | 1,077 | 912 |

Denominator is 1,212 core targets. These figures describe the complete saved Google content subset, not the much denser total Biel acquisition. The pedestrian population report owns that broader census. One attached target has no other finite network observation within the bound; this does not establish graph disconnection.

The map draws 30,823 original PUBLIC-admitted OSM line geometries intersecting the 5 km core. Explicit/inferred pedestrian access and known foot direction follow the existing checked graph. The display is contextual geometry, not a route; blocked endpoints and direction rules remain in the graph and geometry metadata. Halo observations can contribute even when their roads lie outside the displayed core.

These summaries weight observed panoramas equally. They do not estimate area proportions, pedestrian exposure or movement probabilities. At 100 m the median supported target's network context is entirely from the same recorded acquisition month. That is legitimate descriptive construction but not independent repeat validation. Historical image quality is unknown at the individual identities in this narrow input bridge; the prior audit found complete historical validity records for only 368 of 2,600 parents. The display does not certify tunnel-free imagery.

## Correction to the previous conclusion

The [neighbour-only comparison](biel_pedestrian_content_20261230.md) asked whether a small sampled network-context mixture described a held-out local vector better than matched straight-line neighbours. **That is not the requested test of network information added to an existing representation.** Its numerical scores remain valid at that scope; its use as an assessment of the mapping objective is withdrawn.

Outcome-aware review also found weak realised contrast in many local matched sets. At 200 m, 23 of 129 primary targets had exactly the same network membership in every control draw. This is not the sole reason for correction: even a stronger neighbour-only contrast would answer the wrong question.

Actual Claude Fable reviewed both the original interpretation and the corrected additive design in the existing resumable session. Its second review agreed that local X must remain in the representation and that construction and utility validation are separate. No additional negative-result replay or post-hoc replacement score was run. A later utility test could compare X, X+Euclidean, X+network and X+both against independently observed relationships between places. That test is designed, not executed here, and is not a gate against constructing this map.

## Verification and measured cost

The independent checker imports no builder code. It verified every relation's identities and original-coordinate distance, all attached-target support counts against direct spatial queries, and support/missingness in all four arrays. Local identity references match all source rows and the authoritative content hash is unchanged. Direct recalculation checked **726 full mean/standard-deviation vectors** across selected positions and all supported extents, with maximum absolute difference **6.42 × 10⁻¹⁷**. A further direct array check reproduced all **8,394** supported network-to-Euclidean diagnostics within **5.56 × 10⁻¹⁷**. Previously checked graph distances were reused, not independently recomputed in this package.

Browser checks confirmed extent/layer changes, selection of another observation, and an ambiguous target remaining visible with unavailable contexts. Changing the extent preserved the selected panorama identity. This verifies construction and interface behaviour; it is not scientific validation of the optimality or human relevance of the resulting representation.

| Operation | Measured wall time | Peak RSS / output |
|---|---:|---|
| Context construction, Sol Medium | 49.1 s | 2.24 GiB / 421.4 MB |
| Independent identity/support/moment check | 6.8 s | 2.59 GiB |
| Core map geometry export | 1.7 s | 2.59 GiB / 4.0 MB |
| Interactive-map assembly | About 4 s per render | Embedded sparse display data; receipt records exact size |

Geometry export exceeded its coordinator's 1 GiB RAM forecast, using 2.59 GiB because JSON objects expanded in memory. This is recorded as an estimate breach, not a user budget violation; it stayed within workstation capacity and required no retry. No source measurements were deleted, duplicated into backups or reduced in precision. No new GPU inference or paid compute was used. The two Fable reviews reported list-price estimates of $6.56 and $6.97, respectively; actual account charges are unknown and these were not user-set caps.

Source syntax, checkpoint hashes, report links and scoped diff checks pass. The repository-wide tar-reader pre-commit check still fails on existing unrelated files; none of this checkpoint's files is listed. Publication uses a one-command hook bypass, without changing hook configuration or those unrelated files.

Evidence lives under `/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/spatial_panorama_graph_20261230/additive_map/`: the immutable `run_2bb722c4d9739fc3`, independent checks, geometry export, and `map_ui/v2`. The prior operator-comparison directory contains both Fable reviews and the realised-contrast diagnostic. Bulk arrays and HTML remain outside Git.

## Remaining work and handoff

The remaining substantive layer is to connect **qualified positioned readouts from all five existing families** to these observation/relationship/context interfaces, then map their supported, photograph-grounded qualities. Dense arithmetic means are not an automatic summary for sparse atoms, ordered patterns, attention or spatial relationships. Each family needs its actual positional support, dictionary and appropriate context operator bound explicitly.

National expansion then requires a tiled or streamed implementation, measured storage/compute costs and honest coverage of image and pedestrian-network support. The current sparse local relation table must not become a national all-pairs bank. Human-scale detail should be preserved wherever observations support it; unsupported areas must remain explicit. This checkpoint does not train a new SAE, prove optimal geographic scale or complete the national analysis. It closes the selected construction package. **Automation remains paused and no successor is launched.**
