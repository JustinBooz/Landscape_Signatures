# All-years panorama collection: measured progress

29 December 2026, active bounded collection. This extends the [reviewed repeat experiment](comprehensive_repeat_20261229.md) under the [acquisition contract](panorama_all_years_acquisition_20261229.md). It is not yet an admitted validation population. Counts below are metadata observations unless explicitly labelled downloaded images.

## Quantity-first collection checkpoint

The user prioritized more images over higher resolution, provided comparison resolutions match. The native transfer was stopped at 13:19 UTC with **five complete Apple panoramas**, 257 partial native Google tiles and **33,455,142 response bytes in 287 calls** retained. No data were deleted.

The full Apple/Google metadata frame now covers 186 anchors. Exact by-ID Google lookup resolved all 114 queried neighbor IDs, bringing the cumulative metadata ledger to 531 calls and 2,360,659 response bytes. It yielded **15 same-month Google repeat pairs at eight seeds across six categories**, plus 106 other-month pairs. Apple has **36 same-month repeat pairs at three seeds across two categories**. These are overlapping pairs, not counts of independent places. Seven of the eight primary Google seed sites have a distinct same-type repeat-supported site 100–500 m away in the existing collection; some secondary sites use other-month repeats. This support derivation required no new requests.

The frozen quantity batch contains **196 unique captures: 121 Google and 75 Apple**, associated with 44 discovery seeds across 20 mapped categories. The selected Google dates are 2013, 2014 and 2021–2024; selected Apple dates are 2021, 2022 and 2024–2026. This reflects currently eligible matches, not an imposed year filter. The 200 pair-group memberships comprise the 15 Google primary, 106 other-month, 36 Apple primary and 43 closest cross-provider matches. All 400 pair-member eligibility checks and 200 independently recalculated offsets passed the hard 10 m rule.

The new plan reuses five complete Apple captures and forecasts **3,952 image requests** for the remaining inputs. Google uses the smallest available level supporting a common 3,328 × 1,664 working panorama; Apple uses zoom 2 horizontal faces. For the closest Google pair this reduces acquisition from 850 native tile requests to 60. The finite generation has a 45-minute, 5,000-request, 2 GiB response ceiling. Original lower-level response bytes remain authoritative. Before comparisons, outputs must share 518 × 518 pixels, calibrated field of view at most 72°, orientation and preprocessing. Exact Apple lens metadata is a rendering requirement. No new features or scientific comparisons are claimed by downloaded-image counts.

Quantity plan and live receipts: `/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/panorama_quantity_matched_20261229/`. The separately bounded Bing/Mapillary/Panoramax metadata job continues in `other_panorama_sources_full_20261229/`; failed or truncated queries remain explicit.

## Sources and historical coverage

| Source | Evidence already retained locally | Current collection action |
|---|---|---|
| Apple Look Around | Archived raw coverage tiles contain captures from 2019–2026. Historical parsed tables retained only 2021/2026; the raw tiles preserve other years. Counts in old tile receipts contain duplicates. | Reparse relevant archived tiles without a year filter; query missing seed tiles. Preserve panorama and build IDs. |
| Google Street View | Existing Biel tile inventory has 41,000 IDs but no capture dates. | Use working coverage tiles and by-ID detail. Historical availability is under independent Fable parser/request review. |
| Bing Streetside | Existing Biel metadata contain 2017, 2019 and 2020 captures. | Query bounded seed areas, retaining every returned date and reporting truncation. |
| Mapillary | National all-image census reports scattered years from 2000–2026, including erroneous timestamps; panorama-only coverage was not measured by that report. | Use panorama flags and local tiles before year/support counts; retain creator and sequence identity. |
| Panoramax | Existing Biel metadata span 2015–2026 except 2017; only 71 of 255 previously reviewed items were explicitly full-sphere. | Search all returned dates, verify panorama representation per record. |

These are scoped archival observations, not national availability claims. KartaView has a recorded registered-key access limitation. Other streetlevel adapters without demonstrated Swiss panorama coverage have not been declared successful or exhaustively searched.

## Initial measured probe

The first six Apple/Google search anchors required 12 requests and 5,198 response bytes. Two anchors returned Apple coverage (39 geographically eligible observations in those responses). All six Google legacy search responses explicitly reported that `GeoPhotoService.SingleImageSearch` was decommissioned. These are endpoint failures, not evidence of absent imagery.

An additive working Google coverage-tile/by-ID probe brought the cumulative ledger to 20 requests and 32,381 charged bytes. Two verified nearby panorama records were dated June 2023 and September 2014, both parsed with empty history lists. Their nearest-anchor distances (about 27 and 72 m) are discovery distances, not accepted same-place offsets. Further history diagnostics and broader seed discovery are active. No images had been fetched at this initial checkpoint.

The additional-source pilot used 82 requests and 405,121 response bytes across six distinct-type areas. It retained 3,060 metadata rows and found 65 eligible unique Bing panoramas, dated 2019/2020. Its 29 close pairs were nearby frames from the same acquisition, not independent repeats. Mapillary returned panorama metadata from 2020/2021 but none passed this pilot’s exact geography criteria; Panoramax returned no records in these six areas. Six terminal boxes in one dense Bing area remained capped and explicitly partial. The next generation covers the full 186-anchor frame under a 45-minute metadata-only cap. Actual matched-site image receipts will be added here once the finite pilot finishes. The hard maximum observation-to-observation offset remains 10 m, with closer candidates preferred. Discovery retains every year/season; inclusion in a primary repeated-visit analysis is a separate decision.

## Independent acquisition review

Actual Claude Fable 5.2 inspected the two saved Google detail responses and both installed/pinned parsers. Their historical date tables are literally null; the empty parsed history is therefore not a demonstrated parser drop and does not prove that historical imagery is absent. Two unlinked IDs in the surrounding panorama table are approximately 1.8 m and 3.3 m from the queried targets. Their own date/coordinate lookup was assigned before any repeat claim. The retired GET search route will not be retried. This review made no network calls.

The coordinator accepted that diagnostic and the separate-provider/close-position decisions, but rejected one incorrect review suggestion: consecutive-year same-month observations do **not** guarantee a conservative 365-day gap at month precision. For example, the latest possible June 2023 observation to the earliest possible June 2024 observation spans about 337 days. The predeclared interval rule remains unchanged. Fable review is evidence to assess, not automatic approval.

## Durable evidence

- Apple/Google: `/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/apple_google_repeat_harvest_20261229/`.
- Other sources: `/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/other_panorama_sources_20261229/`.
- Source inventory: `/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/all_years_panorama_sources_20261229.json`.
- Independent Google-history review: `/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/fable_google_history_review_20261229/`.

Original response bodies, exact source hashes, query/selection manifests and per-provider failures are retained. Existing data are preserved; no new encoder extraction or model fitting has started.

Exact Apple camera calibration has now been recovered for all 75 selected captures from 43 saved, hash-verified raw tiles, with no new requests or borrowed lens parameters. The existing renderer supports at least 64.125° on 72 captures but only 38.95° on three. The declared common views therefore use 64° for the standard arm and 38° for a separate narrow-view sensitivity arm; every comparison partner receives the same field of view and 518 × 518 output. Common angular resolution and interpolation must also be applied before comparison. These are metadata-derived rendering requirements, not completed image validation. The bounded Fable follow-up ended at its budget limit without a verdict and is not counted as an additional approval.
