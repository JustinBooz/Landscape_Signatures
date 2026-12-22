# Complete temporal-pair inventory

User ruling, 2026-10-08: retain an inventory of **all** Apple temporal image pairs and their associated metadata. Final pairs will be chosen from their position in the qualified trained model and environmental metadata, just like the other study locations/photos. Previous photograph panels are illustrative inspections, not a shortlist, ranking criterion or eligibility filter.

This is a consumer of the sealed [national search](human_study_apple_2021_2026_20261008.md), whose construction years remain 2022–2025 inclusive, capture years exactly 2021/2026, both positions within 100 m of the same registered building point, and repeat displacement at most 10 m. It does not change that search, infer construction visibility or select sites.

## Identity and completeness

Preserve every matching-part row and every shared EGID association. A panorama endpoint is identified by provider, decimal panorama ID and build ID; IDs are strings throughout, never floating-point numbers. A pair is the ordered before/after endpoint identity. Stable keys do not depend on a review rank, tile order, building size or model value. Building associations are many-to-many and retain distances from each endpoint to each registered building point. Multiple pairs, shared endpoints and nearby buildings are not independent study locations.

Produce complete pair and panorama tables, a pair–building bridge, the full interval-year building inventory including exclusions, original multilingual entrance rows, provider/source provenance, and a verified local-image asset inventory. Acquisition availability is distinct from metadata availability. Existing source-face photographs are not harmonized experimental stimuli.

## Model and environmental joins

Use the trained-model input manifest and canonical capture/row maps. Preserve all exact provider/panorama matches and frame identities. The held corpus does not record Apple build revisions: a panorama-ID match alone cannot certify identical pixels. Retain this uncertainty alongside date agreement, coordinate displacement, source and frame preparation fields. Missing corpus captures stay in the inventory and require subsequent acquisition/preprocessing/scoring; no nearest-neighbor model value, old release or fabricated score fills a gap. The current qualified-release status is reported as a dated snapshot, not a perpetual assertion.

Extract available environmental fields by exact canonical capture ID from the verified national bundle, retaining all three prepared radii, native field names, source vintages, uncertainty/support flags, readiness rules and source hashes. Measurements remain located at their canonical coordinates; the offset to each newly queried endpoint is explicit. These are dated environmental-source contexts, **not reconstructed 2021 and 2026 landscapes**, and their spatial differences must not be interpreted as temporal environmental change. Endpoints absent from the canonical population have no exact canonical environmental join. Their known panorama and building metadata remain available; an explicit location query is needed for additional measurements at those coordinates.

The ready-to-score table retains every endpoint and exact provider identity. Image acquisition, compatible preprocessing, qualified-release scoring, uncertainty assessment, visibility/completion checks and matched-view preparation remain distinguishable states. No automatically populated field implies a selected study pair.

## Execution and acceptance

Versioned output: `outputs/human_study_20261001/apple_2021_2026_20261008/pair_inventory_v1/`. Authoritative tables are Parquet; a SQLite inventory provides indexed, relational access without loading the entire dataset. An HTML index describes the products, joins and remaining readiness states.

Implementation: `scripts/one_off/inventory_study_apple_pairs_20261008.py`, with separate model-identity and environmental-subset modules. CPU only, through the shared memory gate, bounded to 24 GiB and up to 12 CPU equivalents. Checkpoint stages bind inputs/code and verify saved outputs before reuse. Acceptance checks full pair/endpoint uniqueness, source-part hashes and row counts, complete building associations, all distance/year conditions, foreign keys, exact identity joins, preserved string IDs, environmental coverage of the matched canonical subset and source/output hashes. No website or running model work is changed.
