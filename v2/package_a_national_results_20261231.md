# National spatial Package A: execution and results

**31 December 2026 — national fields and coverage complete; the registered
retrieval qualification attempt has ended at its decision handoff. The combined
comparison catalogue is not admitted. National Package A remains incomplete.**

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
| Six full-coordinate search indexes | 595.96 s |
| Original 96-query exact-reference qualification | 780.79 s |
| Supplemental 48-query exact-reference qualification | 264.71 s |
| One shared depth retry, original panel | 125.54 s |
| Same retry, supplemental panel | 27.88 s |

The four mean arrays occupy 87.75 GB together; the source bank occupies 16.24 GB.
The coverage run peaked at 712,420 KiB RSS, read about 3.53 GB physically and
wrote 487,116 bytes of products. Phase receipts retain further resource evidence;
process peaks are not presented as a measured whole-job aggregate peak.

The fields job took 3,166.13 s in total, including its listed subphases; do not
add that total to them. Six indexes occupy 21.45 GB. Index construction peaked
at 40,427,416 KiB RSS; the original exact-reference qualification peaked at
58,110,260 KiB (55.42 GiB). Its physical input was approximately 20.95 GB.
The retry reused all 720 saved exact-reference comparisons, with no new full
exact-reference vector scans. Its two processes peaked at 51,359,044 and
22,820,444 KiB RSS, with about 30.67 and 4.53 GB physical reads respectively.
Those reads include indexes and candidate access: cached truth does not mean
zero I/O. The six-index footprint is additional to the retained field arrays.
These are measured stages, not a forecast or measured completion time for a
countrywide search. No countrywide comparison chunks have been generated.

## Retrieval result and the stopping decision

Both metadata-selected panels were frozen before retrieval outcomes: 96
context-supported queries (576 channel/provider comparisons), plus 48 queries
without 500 m context (144 local/provider comparisons). The
[support addendum](package_a_national_retrieval_support_addendum_20261231.md)
keeps that latter population visible. Each exact-reference check searches its
complete eligible provider reference; this is a fixed audit panel, not national
all-pairs computation.

The first search depths, 256 → 1,024 → 4,096, failed. The single registered
global escalation, **8,192 → 12,288 → 16,384**, produced:

| Audit channel | Raw recall@8 | Diversity recall@8 | All source/support/provider gates |
|---|---:|---:|---|
| Local, main panel | 99.87% | 99.70% | Pass |
| Local, unsupported-context panel | 99.91% | 99.91% | Pass |
| 500 m context, main panel | 98.13% | 97.31% | **Fail** |

The unchanged requirements were at least 95% pooled recall and at least 90%
in every populated source/support/target-provider cell. Every final cell has
an evaluable denominator. Four context gates fail, all targeting Mapillary:

| Query stratum → Mapillary | List | Mean recall | Low-recall rows within the 12-query cell |
|---|---|---:|---|
| Source 2, high support | Raw | 79.17% | 3 short lists at maximum depth |
| Source 1, low support | Diversity | 83.33% | 2 short lists at maximum depth; 3 full lists with wrong matches |
| Source 2, high support | Diversity | 69.79% | 5 short lists at maximum depth |
| Source 2, low support | Diversity | 86.46% | 2 short lists at maximum depth |

An independent check recomputed every saved-ID recall, pooled and conditional
mean, and admission flag for all 720 comparisons, with zero arithmetic
discrepancies. This validates the reported search failures; it does not rerun
the model or establish landscape meaning. The same diagnostic panels were
reused for the escalation, so these figures are not untouched holdout estimates.

The combined national catalogue is therefore **not admitted**. No scalar/batch
production parity, countrywide search, catalogue concentration summary or
production photo-viewer QA was run. Those consumers are built and reviewed but
remain unrun. Completing the national fields does not establish national
analogue prevalence, contiguous regions, or experiential equivalence.

## Concrete decision handoff

**Subsequent target review, 31 December:** the user's challenge exposed a distinction between the registered support threshold and actual neighbouring observations. The [completed support audit](package_a_context_support_review_20261231.md) documents it. Existing numbers remain valid for the strict variant; the primary descriptive map's target must be corrected before investing in replacement retrieval.

The completed national fields can now support maps of local scores and
walking-context summaries at every eligible observed location. They are
independent of the failing search stage. The low-support and excluded
populations remain explicit; no observations were removed to improve recall.

The actual saved-session Fable review agrees that the context catalogue cannot
be released under the current protocol. Its suggested next method is
geographically partitioned candidate search, preserving the original vectors,
full national population and final distance/group/diversity rules. This is a
**proposal, not a tested remedy**. The arithmetic evidence shows both candidate
shortfalls and inaccurate full lists; it does not establish that all errors
come from nearby shared-donor contexts crowding the candidate pool.

The recommended next user-managed task is a bounded replacement-method
qualification, described in the [future-work proposal](FUTURE_WORK.md#national-a-retrieval-method-decision-31-december-2026).
It has not been implemented or launched. No further global-depth tuning or
national all-pairs fallback is selected. B–D and the heartbeat remain
unstarted/paused.

## Evidence and development deviations

Evidence root:
`/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/national_network_conditioning_20261230/package_a_national_20261231`.

- `fields_job.json`, `materialized/status.json`, `materialized/bank_receipt.json`.
- `review/independent_materialization_check.json` and
  `review/final_field_payload_check.json`.
- `coverage_execution_receipt.json`, `coverage/coverage_support.json`,
  `coverage/catalogue_coverage_epsg2056.png`, `coverage/field_support_epsg2056.png`.
- Actual Fable design review and coordinator dispositions remain under `review/`.
- `index_qualification_job.json`, `depth_retry_job.json`, and their phase timing files.
- `retrieval/qualification_depths_256_1024_4096.json` and the retained first-pass
  supplemental qualification; final receipts are `retrieval/qualification.json`
  and `retrieval/unsupported_qualification.json`.
- `review/final_recall_arithmetic_check.json`: independent saved-ID arithmetic
  and short-list versus wrong-filled-list diagnosis.
- `review/fable_national_final_review.md`, its response and receipt, plus
  `review/coordinator_national_final_dispositions.md`.

Fable's design and final reviews took 46.79 s and 36.40 s. Their reported
list-price estimates were USD 3.6924906 and USD 5.2303004; actual charges and
account-credit use are unknown. These are recorded estimates, not user-set
spending limits. Native worker/coordinator token costs were not measured here.

The coverage review caught and corrected an all-invalid-coordinate display
failure before production. Initial viewer test isolation accidentally opened
eight archived photographic views; exact archive bytes are unknown. Temporary
test outputs were cleaned and later tests blocked the real adapter. No score
measurement or scientific input changed. The viewer correction reviewer also
exceeded a coordinator-selected source-reading forecast. These deviations remain
recorded separately from the passing numerical and integrity checks; they are
not user-set monetary limits.
