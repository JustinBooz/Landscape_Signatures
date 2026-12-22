# Landscape Index and Pattern Atlas: first implementation

Authorized 2026-10-19 after the user adopted the connected photograph, pattern and place workflows and explicitly requested implementation. This consumer preserves the completed national discovery generation and does not fit a representation or reopen geometry. It is a local research application; no public deployment or paid computation is part of this release.

## Evidence and scope

Use the frozen model and completed `national_image_structure_20261014` population on EXTERNAL_2. The complete controlled inventory has 6,605 combinations, with all supported individual photographs addressable. Pair definitions, thresholds, numerical outcomes and measured axis vocabulary retain their existing meaning and selection limitations. New navigation and examples do not create new inferential findings or landscape classes.

One evidence record can represent a photograph, a pattern or a place. Pattern navigation exposes shared signed constituents and similarity of observed geographic frequency profiles separately. Neither is labelled photograph-membership overlap. Exact pairwise membership overlap can be requested separately; no graph of invented semantic types is constructed.

## First working workflows

- Pattern inventory: search all measured pole vocabulary and direction/record IDs, retain every numerical outcome, inspect conditions, distribution, source/support and sensitivity evidence. Export a machine-readable record.
- Photograph: open any supported original global image ID, retrieve its exact stored per-view score vector, show direction scores, support and all matching controlled combinations. Related photographs are reached through these measured combinations; this is not an all-corpus nearest-neighbour result. Missing photographs remain missing.
- Place: select observed 10 km EPSG:2056 blocks and compare unions of those blocks. Present full denominators, exact capture/acquisition counts and source composition alongside per-pattern frequencies. This display uses the resolution of the existing sufficient statistics and cannot imply arbitrary-boundary or finer-scale evidence.
- Comparison: signed differences in observed pattern frequency between two disjoint block sets, each with denominators and photographic evidence. These are descriptive differences, not causal effects, population-land-area estimates or new significance tests. Source/support sensitivity can be inspected for a selected difference using original memberships; it is not silently inferred from national controls.

## Automatic photographic evidence

For each selected pattern and each role (joint, A-only, B-only), all eligible membership rows remain accessible. The initial display is six examples per role, selected deterministically by a fixed hash of original image identity. Prefer distinct captures/acquisition groups; show source-family and 10 km block variation. This selection is a navigational display budget, not statistical sampling, prevalence estimation, quality filtering or semantic admission. Subsequent pages expose remaining members in fixed hash order. Save the selection rule and exact IDs; do not substitute a nearby or different view if local recovery fails. Source/support fields remain visible. Photograph interpretation is not inferred from its word associations.

## Efficiency and integrity

Reuse packed membership masks and precomputed block counts. Load metadata once; bounded LRU membership caches; serialized cell explanations and photo recovery; two CPU threads, no GPU. Authenticate receipts and small artifacts, verify the primary packed-mask payloads at startup, then check size/inode/mtime before reuse. Verify each accessed score tile against its committed hash before reading original-view scores. Publish application caches atomically in a separate EXTERNAL_2 directory and preserve the old reports. Heavy startup enters the shared memory gate; service memory is bounded.

## Delivery checks

Test inclusive threshold semantics, global-index/metadata-row distinctions, deterministic example selection, exact-gid photo recovery, place denominators, disjoint comparisons, malformed/unsupported requests and local-path containment. Independently reproduce selected live records against original arrays and masks. Check all three workflows in the browser, expose unavailable capabilities honestly and report measured response times.

Uploads, arbitrary-shape geographic estimates and new all-corpus nearest-neighbour indexing require their own verified implementation. Patch attribution is exposed only if the original attribution adapter and inputs can be verified; a retained-support grid is never described as attribution.

## User-prioritized extension: new photographs and geography

On 2026-10-19 the user prioritizes an unseen-photo workflow and an explorable detailed map. A new map-first entry point uses original EPSG:2056 photograph coordinates and a persistent 1 km lookup index. Lookup buckets do not determine scientific resolution: viewport filtering uses the original float64 coordinates, and display grids refine with zoom until individual observed positions are shown. Coincident views remain counted and individually accessible. Viewports are half-open rectangles; edge-cell denominators cover their visible portions. No interpolation or geolocation-accuracy claim follows from display spacing.

New-photo inference reproduces the frozen RGB crop, aligned regional tokens, published quantization, sparse dictionary, operational retained-parts rule and national solve. It runs serially on CPU within the service resource budget. Source imagery and model assets remain untouched; each request retains crop, input identity, support, coordinates and provenance. CPU float32 visual encoding is not claimed bit-identical to original CUDA TF32 extraction. Engineering checks qualify the implementation, not unseen semantic performance.

Relationships use the existing 262,144-capture reference bank. Content and configuration distances recover the original unwhitened blocks using the released rotation. Each reference is a mean of its supported views; this differs from a single uploaded photograph and is exposed beside the distances. National pattern maps use all supported individual photographs, independently of the reference-bank scope.

The implementation's known-original consistency check found residual CPU/archive differences even after pinning the extraction-environment decoder. Upload threshold memberships must remain provisional, with the measured probe and its one-image scope visible. Archived national scores remain authoritative for observed map counts. Decoder historical identity is not asserted; the exact current decoder, model assets and inference runtime are bound to each request.
