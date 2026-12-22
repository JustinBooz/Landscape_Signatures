# Biel visual relationships and comparable conditions: engineering handoff

Date: 2026-10-22. Status: registered for engineering, not yet implemented or qualified for public use.
Engineering owner: existing Claude Code **Biel Study**, session `5822eb67-07bf-401f-a77e-540341b85fa4` (attach target `5822eb67`).
Review, website implementation and publication owner: **Codex Biel Pilot**, thread `01a0ea04-b120-7fc2-bb83-cef16fce84f6`.
Workflow: `v2_data/biel_visual_graph_tool_20261022/`.

## 1. User intent and delivery split

The user wants a tool hosted on the existing website that maps similar conditions within Biel and explains those similarities through the spatial, visual and linguistic associations between image elements. They explicitly do **not** require complete semantic descriptions of relationships. Latest instruction: “can you create an engineering plan to hand off to claude? after claude finishes the code, you will create the web tool.”

Product question: **Where within Biel do comparable visual arrangements occur, and which image elements and relationships make them comparable?** This is a comparison instrument, not an upload-origin locator or a semantic object/scene parser. The national tool is a framing and infrastructure reference, not the Biel model or reference population.

Claude delivers the tested image-analysis, graph, retrieval and field-query backend, an immutable serving bundle, a stable API and frontend fixtures. Codex reviews those deliverables, then builds the interactive website experience and connects the hosted route. Claude must not edit/deploy `webapp_v2`, replace national services, or publish a competing interface. A tiny local API exercise client is sufficient for engineering.

The user's 2026-10-21 stop of recurring check-ins remains in force. Do not reactivate heartbeat monitoring. Submit one completion or actionable blocker notification, with files and reproducible commands. This handoff authorizes local backend engineering, bounded upload inference and certification, and resumable indexing of existing eligible Biel features. It does not authorize new training, corpus-wide teacher extraction, external image upload, paid compute or national jobs.

## 2. Starting evidence and immutable boundaries

Start with `v2/README.md`, `v2/DECISIONS.md` and `v2/CAMPAIGN_STATUS.md`; the latter two contain the ownership and resource rulings. Historical prose still describes the production run as active: inspect actual completion artifacts instead of resuming it.

Finished production root:
`/media/jubooz/EXTERNAL_2/biel_joint_field_production_PLANNED`.

| Artifact | SHA256 at handoff |
| --- | --- |
| `engineering_receipt.json` | `1b307a43269ce22814a928bdefb197393553be18548d5e9c6a6515974d6116a9` |
| `pooled/pooled.json` | `9f8897612e12b8596a0210f2a6161f5176509828b6dca75e09eb5442f4ab1918` |
| `export/descriptive_campaign__C/jf_manifest.json` | `c8de8e09ca5b23827ce7c8a07068501073f18dad38fd4bd4c0961036643e42e2` |
| Engineering `generations/r4/source_manifest.json` | `7933993de1027e306fb4f0680ce8dd767c84b76e05dd730f94fbf0e9d80d4e0a` |

The engineering generation is under `v2_data/biel_joint_field_engineering_20261021/`. All bound sources, production outputs, original budget and prior reviews remain read-only. Put new code in `scripts/biel_visual_graph/` and, if useful, a separate `graph_pipeline/attention_lane/biel_visual_graph/` package. Put new bulk caches on EXTERNAL_2 in a new clearly named directory, never inside the completed production root. Use conda `baukultur_vpr`.

Production logged final verification at 2026-10-22 01:48:45 CEST. Its pooled development results do not establish either primary mechanism claim: B versus A and C versus frozen C_f fail the pair-improvement and recurring-contrast-improvement tests. Representation checks R1–R4 hold in all five folds. The combined C-versus-A comparison improves original-space scores and passes recurring-contrast criteria, but cannot attribute the gain to joint training alone. Bind these limitations in the serving metadata. These are reused development folds, not a newly passed outer test. Authenticate the finished bundle for serving; do not rerun training or an unchanged large battery.

Use the descriptive C export as the finished model to expose, with its residual-free and weak-prior sensitivity fields retained. Preserve the registered **15 km Biel frame**, EPSG:2056 and the existing 220,105 train/validation-row population. The sealed 55,321 outer-test rows remain excluded from index construction, UI examples, tuning and serving. Derive exact reference eligibility and any narrower supported subset from the bound manifests, reporting the counts and exclusions rather than inventing coverage.

## 3. Inspect the existing routes before building

Relevant entry points:

- `graph_pipeline/attention_lane/biel_field_jf/query.py`: `JFQuery`, `photo_latent`, `latent_direction`, `place_decoded`; inherits support and withholding from `biel_field_sc/query.py`.
- `biel_field_jf/cells.py`, `stages.adapter_inputs`, `adapter.py`: actual inference contract. The finished adapter consumes **64 row-seeded exterior cells from a native 33×33 grid**, unit DINO.txt-aligned vectors, positions, validity and a relation profile. It is not a model trained on all 1,089 cells simultaneously.
- `scripts/cloud/biel/teacher_{core,engine,adapter,assets}.py` and the verified teacher bundle: trace exact image decode/crop, spatial coordinates, exterior support, quantization and relation construction for an unseen image.
- `scripts/landscape_index/{service,uploads,unseen,relationships}.py`: inspect for reusable serving patterns. Its national 8×8 representation, national reference bank, masks and word assets are **not interchangeable** with Biel's. Do not invoke its national encoder as a silent substitute.
- `webapp_v2/`: existing visual language and host/proxy architecture, read-only reference for Claude. Codex owns integration.

The current photo query ranks prototype atoms in the learned latent and reports field mass on the selected atoms. That is a useful starting route, not yet image-level graph matching, a calibrated likelihood of the uploaded photograph, or evidence that every displayed graph edge influenced the model.

## 4. Image analysis and the visual graph

Implement one versioned analysis contract for archived photographs and new uploads. Return the actual scored crop and its invertible coordinate transform back to the upload, native grid dimensions, retained/excluded cells, and the exact cells used by the finished model. Handle EXIF orientation explicitly and consistently. EXIF GPS must not enter visual encoding or ranking.

Provide two explicitly linked layers:

1. **Finished-model input:** exact Q64 contract and frozen C encoder. For archived rows reproduce their original cell selection. For unseen images define a deterministic selector independent of geographic/source labels; bind its seed and sampled cells. Check sensitivity to alternate valid selections on a small engineering panel. Compare stored and fresh inference using identical cell selections before interpreting differences as encoder error.
2. **Visual explanation and graph:** native retained cells/regions from the available 33×33 extraction, using existing features for archived images and the same frozen extraction for uploads. Show the full support grid at zoom; render coarse-to-fine groupings for readability. If only a subset is available, expose that fact and resolution. Never interpolate an 8×8 or 64-cell map into purportedly measured fine detail. Extra explanation cells must not silently change the finished model's input distribution.

Nodes represent measured cells or reproducible connected groups of cells, not asserted physical objects. Include stable node IDs, cell membership/mask, crop-space location/extent, size, visual feature identity and optional atom activations. Distinguish dictionary element IDs from the field's prototype-photograph IDs. Grouping rules must preserve small/disconnected occurrences; do not merge every occurrence of a visual feature into one fictitious object. A multiscale grouping should preserve links to its original cells.

Edges may encode normalized displacement, above/below and left/right in image coordinates, distance, adjacency, shared support/overlap, co-occurrence, and visual feature similarity. Where two disjoint grid regions cannot overlap, do not manufacture an overlap relation. Depth order or occlusion may be shown only if reproduced by an existing qualified estimator, with estimator provenance and uncertainty; they are not geometric ground truth. Unsupported/missing relations remain missing, never zero measurements. No invented absolute viewing heading, world direction, causality or object interaction.

Linguistic associations are verbatim measured terms from the appropriate frozen DINO.txt vocabulary/alignment or another explicitly bound existing association asset. Return scores and provenance, allow unlabelled nodes, and avoid fabricated object names, freeform scene captions or LLM predicates. Word similarity is an association, not confirmation of a landscape concept. Text must not generate missing visual edges. If term filtering is needed for public display, preserve raw associations in the evidence and document the display rule.

Node/edge caps are rendering or computational choices, with counts of omitted elements and expandable detail. They must not silently determine the scientific reference population or erase small structures.

## 5. Retrieval that actually uses arrangement

Use a two-stage search if needed: bounded visual/latent candidate retrieval, then explicit graph matching. Index the entire declared eligible Biel reference population using existing stored features, with exact observation/capture/provider/date identities and masks. If a prototype-only mode is useful for an early diagnostic, label it as such and keep full-reference readiness false.

Before evaluating the engineering panel, write `retrieval_recipe.json`: features, normalization, candidate selector/count, assignment method, allowed transformations, score terms/weights, unmatched-node penalties, relation uncertainty rules, tie-breaking and display policy. Prefer a transparent fixed score over a new learned retriever. Default spatial comparison preserves the image frame: reflecting or rearranging an image is not an invariance. Any optional transformation mode is explicit and its transform returned.

Report separate content, arrangement and combined rankings/scores. Match region correspondences before scoring their edges; include unmatched mass/coverage so tiny coincidental matches do not dominate. Avoid unrestricted best-subgraph matching with no coverage penalty. Missing edges must reduce support, not make a graph appear perfectly similar. Distinguish whole-scene and selected-subgraph queries.

Each result must provide matched node/edge IDs, both image-region coordinates, contribution terms, unmatched regions and evidence coverage. The displayed contribution decomposition must reproduce the actual reranking score. Learned-latent similarities and explicit graph similarities remain distinct; do not present a surrogate decomposition or attention map as an exact explanation of the frozen model. If graph explanations merely accompany a latent result, state that explicitly.

Include separate rankings with spatial terms disabled and positions shuffled. Measure shortlist recall against exhaustive eligible-reference ranking for a bounded query panel, and sensitivity to candidate count. No corpus N×N matrices. Any per-image pairwise work has an explicit bounded node budget. Reference images from the same capture/sequence must not flood results: preserve an unmodified underlying ranking, offer documented capture-diverse presentation, and show counts/source composition. Exclude self, duplicates and known same-capture matches in evaluation; identity matches are only a sanity test.

## 6. Observed map and model map are separate products

**Observed comparable photographs:** map the retrieved photographs at their recorded locations, with identity, date/source, support, correspondence evidence and selectable originals. Aggregate with explicit photographic denominators; duplicate captures do not become independent evidence. Show sampling gaps. Viewport filtering changes eligible candidates, not the upload representation or the meaning of a score. Avoid map smoothing that implies observed coverage where none exists.

**Modelled comparable conditions:** expose the finished field at the registered 50/200/800 m scales using the verified query route or a separately tested equivalent. State the precise quantity, e.g. model mass assigned to a fixed selected prototype set. Do not label it probability of the upload's origin, empirical prevalence, graph-match probability, or a calibrated confidence. Keep prototype selection fixed when comparing places. An explicit graph-to-prototype weighting extension needs its own formula and tests; otherwise keep the field view labelled as a learned-representation comparison.

Preserve shared versus unknown-campaign/provider predictive laws, marginalization for unavailable metadata, disconnected-component withholding, weak overlap, limited captures, prior sensitivity and photographic variation. These labels must survive API serialization and map aggregation. A query outside support returns an honest unavailable state rather than the nearest apparently certain place. Use WGS84 only at the map boundary with tested EPSG:2056 transforms; do not infer physical precision from display pixels. The full 15 km scope remains accessible even if the map opens near central Biel.

## 7. API and deployment handoff for Codex

Deliver an isolated loopback service with a versioned JSON/OpenAPI contract. Proposed namespace `/api/biel/v1/`; adjust names once in the contract before frontend work:

- `GET /manifest`: model/index/graph/term identities, eligibility, limits and capability states.
- `POST /uploads`, `GET /jobs/{id}`: bounded asynchronous image analysis; queued/running/complete/unsupported/failed/cancelled states.
- `GET /images/{id}/graph` and protected upload equivalent: graph, crop, support and word associations.
- `POST /search`: query ID, whole graph or selected subgraph, explicit ranking mode and optional geographic restriction; pageable matches and provenance.
- `GET /matches/{id}`: matching evidence and source image access; no filesystem paths exposed.
- `POST /map/observed` and `/map/model`: separate typed quantities, scales, support masks and appropriate denominator/law definitions.
- Health/readiness and evidence JSON export; failures return structured status and recovery guidance.

Provide valid fixture payloads for successful, sparse, missing-metadata, unsupported, empty-match, unavailable-photo, interrupted-job and expired-upload cases. Stable identities, units, nullable fields, ordering, pagination and error codes must be documented. Codex needs overlays, graph relationships, pairwise correspondences and map features, not just aggregate scores.

Use a separate backend/cache and unoccupied port. Do not restart live apps or edit their unit/proxy/tunnel configurations. Supply a tested candidate systemd service and same-origin proxy integration instructions for Codex, without deploying them. Avoid the current query loader's temporary global class replacement under concurrent request handling: instantiate safely before serving or isolate the loader; test concurrent queries for cross-request contamination.

Uploads: validate actual image format, dimensions, decompression size and still-image status; bound queue, execution time, memory, temporary disk and result size. Strip public metadata, disable arbitrary URL fetch/path access, use unguessable scoped upload IDs and configurable retention/deletion, and keep uploads out of the reference index and fitting. Do not leak one user's upload via shared cache IDs or unprotected result URLs. Same-origin access, rate limits and abuse handling must be possible at the gateway. Persist job state atomically and recover interrupted work without returning stale partial success.

## 8. Verification and feasible serving

Register a compact, fixed engineering panel drawn only from eligible non-outer rows plus synthetic fixtures. Include ordinary street/building/vegetation/water scenes where available, multiple views, repeated captures, missing metadata, fine localized features and weak-support locations. Choose by a documented rule before inspecting retrieval outcomes, not by attractive demos. Report shortcomings rather than selecting only successful examples.

Required substantive checks:

1. Stored-feature versus fresh-upload parity: decode/crop, mask, positions, selected unit vectors, relation profile, C latent, graph and retrieval; explicit absolute/relative tolerances justified by dtype/quantization, plus any CPU/GPU difference. No tolerance chosen after seeing an error just to pass.
2. Known-answer graph fixtures: same elements with swapped locations, clustered versus separated elements, small/disconnected nodes, image reflection, repeated textures, mask holes and missing relations. Array storage-order changes must not change the result; physical rearrangement must affect spatial edges and the spatial score.
3. Matching evidence reconstructs the score and corresponds to actual pixels/cells. Independent small reference implementation verifies assignment/score math. Feature occlusion/counterfactuals are sensitivity tests, not causal semantics.
4. Content-only versus arrangement-sensitive retrieval, candidate-recall measurement, duplicate/capture controls, seed/resolution/candidate-budget sensitivity, and real photo pairs with comparable ingredients but different layouts. Engineering compliance is not human semantic validation or an automatic claim that graph retrieval is better.
5. Model export/authentication, unknown campaign/provider, opposing views, disconnected withholding, weak-prior sensitivity, coordinate/GPS noninterference, outside-frame requests, and observed/model-map separation.
6. Restart, stale/missing/tampered cache/index/model, partial index build, disk-full/worker failure, concurrent jobs, cancelled/oversize/bad image, expiry/access isolation and no GPU/card-lock bypass.

Measure cold/warm p50/p95 end-to-end latency, extraction versus graph/search/map cost, queue delay, CPU/GPU RAM and disk footprint. Pragmatic targets to test: warm search/map about 2 s or less, first upload about 30 s or less on the chosen local route. These are product targets, not permissions to degrade the feature contract or fabricate results; report measured misses and options. CPU default is preferred if usable. GPU inference may be bounded and serialized under fresh ownership, shared admission and card locks; it must not compete with national jobs or live services. Never claim an idle card without checking its owner. No hard-coded old engineering GPU-time cap; record use.

Before a full cached-feature index build, measure a representative shard, estimate full elapsed time/RAM/disk including hashing/retries, and enforce a local reserve. The build is checkpointed/resumable and authorized within this feature-only scope. If upload parity requires unavailable heavy teacher stages, expose the exact blocker and a measured feasible proposal; do not substitute national features or invented relation inputs. Prioritize a functional, honest tool rather than an endless research battery.

## 9. Deliverables and completion

Write in the workflow directory:

- `handoff_ack.json`: task/plan hashes and ownership acknowledgment.
- `design_receipt.json`: resolved extraction assets, relation semantics, graph/retrieval recipe and resource forecast, plus exact limitations.
- `implementation_progress.json`: update at meaningful milestones only.
- `generations/gN/`: immutable source/config snapshots and manifest, API/schema, fixtures, verification commands/results, measured performance, serving bundle manifest and known limitations.
- `ready_for_review.json`: generation hash, all artifact locations, completed versus blocked capabilities, exact launch/test commands, and an explicit `frontend_owner: Codex`.
- `frontend_handoff.md`: endpoints/units, image and graph transforms, how to reproduce one real upload and corresponding Biel matches, map quantities, error states and installation/rollback steps.

Readiness requires a genuine local upload through the finished-model path, evidence-linked graph matches against the declared Biel reference, honest support-labelled map responses, authenticated artifacts, meaningful known-answer/negative controls and measured feasible serving. No marker-only completion and no synthetic-demo substitution for the real upload. The service must reject missing required assets rather than advertise unavailable capabilities.

Notify Codex/the user once ready or once a concrete blocker needs a decision; do not spawn recurring review automations or duplicate agents. Codex independently reviews the generation, asks for bounded corrections if needed, then owns the website UI, browser validation, hosted endpoint wiring and publication under the user's request. Website release is not a new scientific model acceptance or proof of semantic scene understanding.
