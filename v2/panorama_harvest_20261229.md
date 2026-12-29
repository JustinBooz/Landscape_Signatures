# All-years panorama collection: measured progress

29 December 2026, active bounded collection. This extends the [reviewed repeat experiment](comprehensive_repeat_20261229.md) under the [acquisition contract](panorama_all_years_acquisition_20261229.md). It is not yet an admitted validation population. Counts below are metadata observations unless explicitly labelled downloaded images.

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

The additional-source worker has a separate request ledger and is resolving capped responses before delivering final counts. Actual matched-site image receipts will be added here once the finite pilot finishes. The hard maximum observation-to-observation offset remains 10 m, with closer candidates preferred. Discovery retains every year/season; inclusion in a primary repeated-visit analysis is a separate decision.

## Durable evidence

- Apple/Google: `/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/apple_google_repeat_harvest_20261229/`.
- Other sources: `/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/other_panorama_sources_20261229/`.
- Source inventory: `/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/all_years_panorama_sources_20261229.json`.
- Independent Google-history review: `/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/fable_google_history_review_20261229/`.

Original response bodies, exact source hashes, query/selection manifests and per-provider failures are retained. Existing data are preserved; no new encoder extraction or model fitting has started.
