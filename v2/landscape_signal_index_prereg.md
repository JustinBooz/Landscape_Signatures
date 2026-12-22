# Full-corpus landscape evidence index

Registered 2026-09-23, before the full scan. User requests: extend the joint region / scene /
STL index to the whole dataset, then use it to prioritize the clearest landscape signal for
the downstream attention workflow. This is an indexing instrument, not a semantic classifier.

## Population and identity

All 16,576,564 native manifest rows, including rows excluded by the earlier SAE training
selector. Join image UID, native row, source/capture metadata, EPSG:2056 position, adaptive
place and STL type. Assert exact UID agreement with the STL table and exact per-shard native
row/local-row identity. Unknown STL and unavailable patch input remain explicit.

Freeze the current ViT-L region dictionary `lattice8_vitl_m32768_k64_s0_conv` (epoch 149),
its untruncated 64-region codes, DINO.txt rankings, current atom metadata and the completed
STL pilot's nominations and region-to-scene links. Freeze the current 7B scene dictionary
`sae_native4096conv_m32768_k64` (epoch 145) and its full-corpus codes. Existing weights and
pilot-selected features are retrospective; no new held-out admission is claimed.

## Measurements and outputs

The initial localized feature catalog is the 188 distinct region atoms nominated by the
frozen pilot. For every firing frame/atom pair store maximum activation, peak region (lowest
row-major index breaks ties), and an exact uint64 bitset of firing regions in the 8×8 grid.
The bitset supplies extent and position without inventing segmentation. Construct the exact
patch decode mask from `patch_stream_index.json` and each shard's `.vitl.rows.json`
`missing_rows`, joined through its verified global indices. Missing input can receive nonzero
SAE codes from encoder biases, so never use code presence as validity. Mask missing frames
and regions whose stored pre-normalization token norm is zero or nonfinite; store both
`patch_decode_valid` and valid-region count. Input validity is not image quality.
Do not substitute the existing top-64 frame pool: it discards low-amplitude region features.

For each frame also preserve the strongest atom across the entire dictionary, the strongest
atom carrying the existing `nuisance_suspect` diagnostic, their positions and magnitudes,
and selected-feature presence. These nuisance flags describe statistical capture dependence;
they are neither verified apparatus detectors nor grounds for automatic exclusion. Ignore
the defective aggregate `seed_stable` field (F31). Export all measured atom word rankings and
correctly mapped descriptive consensus fields for later review and catalog expansion.

Attach the full-corpus activations of the scene partners nominated in the pilot, preserving
scene atom ids and dictionary identity. Raw codes remain the source for all other atoms.
Keep the pilot's STL associations and scene links as catalog metadata; do not turn a frame's
STL label into its inferred meaning. Store one metadata row per original image and resumable
per-shard sparse region and scene evidence. Every image remains addressable, including those
with no selected atom. Atomic receipts pin inputs, code, specification and output hashes.

## Attention consumer and interpretation

This index enables sorting within a measured atom and inspection across type/place/source.
It does not yet provide a validated scalar landscape-quality score. Photographic review must
separately establish landscape evidence, capture interference and appearance, then freeze a
priority selector with stratum coverage and uncertainty. Landscapes outside the initial
STL-nominated vocabulary remain eligible for review and residual discovery.

The downstream attention population should prioritize clear landscape examples while
retaining a geographically/source/type-stratified reference sample and mixed/uncertain
boundary cases. The full-corpus geometry baseline remains available. The exact selection
threshold, sample sizes, independence checks and attention-driver amendment require a
separate registered selector generation; this index does not launch or modify that driver.

## Certification and execution

Known-answer checks cover unsorted CSR atoms; maximum, tie and 8×8 bitset orientation;
invalid-input masking despite nonzero codes; all-empty and unselected frames; nuisance
independence; chunk invariance; region/scene namespace separation; scene partner extraction;
UID/local-row mismatches; catalog/code drift; resume/output corruption and complete-row
coverage. Compare production outputs on pilot-overlap frames against the frozen untruncated
cache, except explicitly invalid input. No new significance tests, names or reconstruction
coverage result arise from this scan.

CPU only, bounded chunks, common memory gate, no dense all-pairs arrays. Benchmark representative
shards before continuing the complete scan. Completion requires every shard, every native row
exactly once, identity checks, output receipt verification and an explicit complete receipt.
Partial progress is labelled partial. No captions, regionalization or new model inference are
prerequisites. Outputs remain internal and the public website stays frozen.
