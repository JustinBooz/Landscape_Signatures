# National spatial Package A: execution and results

**31 December 2026 — fields and coverage complete; retrieval qualification and
the comparison catalogue remain in progress. This is not the final A handoff.**

This spatial-lane package adds pedestrian-network context to the existing
October national visual model. It preserves each panorama's original local
scores and asks where similar local and contextual descriptions recur at
distant observed places. It does not train another model, complete the separate
five-family qualification campaign, or establish human experiential equivalence.

The [national protocol](package_a_national_protocol_20261231.md) and
[retrieval supplement](package_a_national_retrieval_20261231.md) freeze the
population, comparisons, controls and stopping conditions. The
[bound checkpoint](qualification_package_a_national_checkpoint_20261231.json)
links execution receipts. The earlier [sampled A result](package_a_results_20261231.md)
is retained at its original scope.

## Completed population and fields

Every one of the **2,172,447 catalogued panoramas** is accounted for. The
mutually exclusive population accounting is:

| Status | Panoramas |
|---|---:|
| Protected test track, scores remain closed | 226,893 |
| Score-accessible but incomplete four-view support | 23,049 |
| Complete scores but unsafe identity | 0 |
| Complete, safe scores but no eligible public-network attachment | 624,151 |
| Eligible public-network anchors processed | **1,298,354** |

The score bank contains 1,922,505 permitted complete-four panoramas. Original
scores remain float32. All four full-donor context means use float64 reductions
and storage across the complete 2,112 model coordinates; unsupported means
remain missing. Context donors obey the frozen fit-only, identity and recorded
group exclusions. Recorded groups are dependence identifiers, not independently
verified acquisition campaigns.

| Walking-network radius | Supported anchors | Unsupported anchors |
|---|---:|---:|
| 100 m | 157,390 | 1,140,964 |
| 250 m | 671,946 | 626,408 |
| 500 m | 1,177,644 | 120,710 |
| 1,000 m | 1,268,364 | 29,990 |

Support requires at least eight eligible donors from at least two recorded
groups. These are counts of observed captures, not land-area coverage or
independent places. Dense sampling does not establish fine-scale support where
the donor/identity/acquisition requirements fail. Local scores remain available
when a context is unsupported.

The coverage product contains source/track accounting, sequential exclusions,
four-scale support and two EPSG:2056 maps. Their 2 km bins are display units,
not inferred signature regions, filled national coverage or analysis scales.

## Checks and measured cost

The independent fixed real-data fixture used eight anchors and 4,651 unique
donors. Original score checks were bit-identical. The maximum mean difference
was 2.22 × 10⁻¹⁶, maximum trace-variance difference 1.31 × 10⁻¹⁵, and effective
sample-size difference zero. It also reproduced the retained sampled-A overlap.

The completed fields contain all 2,536 chunks. A preregistered physical readback
of first, middle and last chunks across every radius passed all 12 byte-hash
comparisons, reading 98.54 MB. This bounded check complements the numerical
fixture; it is not a second full-array scan. The coverage reporter independently
reconciled all catalogue and anchor counts and all support totals.

| Completed stage | Measured wall time |
|---|---:|
| Gather original source scores | 1,137.98 s |
| Fixed fixture and independent numerical check | 7.28 s |
| Complete four-scale field computation | 2,020.22 s |
| Coverage accounting and maps | 11.25 s |

The four mean arrays occupy 87.75 GB together; the source bank occupies 16.24 GB.
The coverage run peaked at 712,420 KiB RSS, read about 3.53 GB physically and
wrote 487,116 bytes of products. Phase receipts retain further resource evidence;
process peaks are not presented as a measured whole-job aggregate peak.

## Remaining work within selected A

Freeze the metadata-selected retrieval panel; measure index/search costs; build
the full native-coordinate indexes; test constrained recall against exact
full-reference searches for the fixed panel; then process every admitted query.
Only a passing qualification admits the national comparison catalogue. Retained
distances are recomputed from authoritative vectors. Source-specific lists,
matched controls, geographic/group exclusions, diversity and shortfalls remain
visible.

The final handoff still requires catalogue summaries, incoming-match
concentration, a working inspection product and measured end-to-end costs.
No national analogue finding or region is accepted merely because the field
calculation has finished. B–D remain unstarted.

## Evidence and development deviations

Evidence root:
`/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/national_network_conditioning_20261230/package_a_national_20261231`.

- `fields_job.json`, `materialized/status.json`, `materialized/bank_receipt.json`.
- `review/independent_materialization_check.json` and
  `review/final_field_payload_check.json`.
- `coverage_execution_receipt.json`, `coverage/coverage_support.json`,
  `coverage/catalogue_coverage_epsg2056.png`, `coverage/field_support_epsg2056.png`.
- Actual Fable design review and coordinator dispositions remain under `review/`.

The coverage review caught and corrected an all-invalid-coordinate display
failure before production. Initial viewer test isolation accidentally opened
eight archived photographic views; exact archive bytes are unknown. Temporary
test outputs were cleaned and later tests blocked the real adapter. No score
measurement or scientific input changed. The viewer correction reviewer also
exceeded a coordinator-selected source-reading forecast. These deviations remain
recorded separately from the passing numerical and integrity checks; they are
not user-set monetary limits.
