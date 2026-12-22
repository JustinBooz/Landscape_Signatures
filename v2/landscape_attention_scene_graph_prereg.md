# Landscape-attention scene graphs

**REGISTERED 2026-09-24 — all-corpus campaign; graph assembler not yet certified or launched**

This is the active population and analysis contract for the attention lane. It consumes the completed
whole-dictionary landscape evidence and corpus index without using either to exclude photographs. It retains the
certified ViT-L attention, MoGe-3 and DINO.txt measurement settings in `attention_graph_pass_prereg.md` and
`attention_spatial_index_prereg.md`.

## Question and standing

Across the complete image corpus, where, at what depth, and in what arrangement do corpus-derived landscape atoms
occur, and which measured words describe those parts? The deliverable is a row-keyed scene graph in which spatial
and semantic evidence remain explicit:

- **ViT-L** supplies nested parts, directed attention and raw/aligned part vectors;
- **MoGe-3** supplies image-derived depth, surface orientation and occlusion evidence with its measured error tier;
- **DINO.txt** supplies ranked measured terms against matched nulls;
- the converged **ViT-L region atoms** supply localized landscape/capture/mixed/uncertain evidence on the native
  8×8 regional lattice.

Landscape atoms center the reading of the graphs; they do not define which images enter discovery. The graph is an
analysis substrate, not an object ontology. A DINO.txt term is a ranked association, never an automatic node name.
An atom tier is a relative evidence standing, never a class label or exclusion rule. MoGe-3 depth is an image-derived
estimate, not the independent LiDAR leg.

**24 September tunnel amendment:** retain all 32,768 measured responses in the
graph, but carry the corrected semantic role from
`outputs_v2_vitl_tunnel_filtered_20260924/atom_roles.parquet` alongside the
historical evidence tier. The 293 supported tunnel-associated atoms, including
138 formerly L-tier atoms, cannot be counted as landscape-consistent in
landscape-centered graph summaries. Their responses remain visible for
diagnostics and occurrence-specific review. This does not select or drop
images, regions or graph nodes.

## Population: the complete corpus

The discovery population is every one of the **16,576,564 native manifest rows** in its frozen identity order.
There is no landscape-score threshold, top-k frame selection, source/STL quota or reviewed-image allow-list.

- Every resolvable, decodable corpus member receives the same ViT-L + MoGe-3 + DINO.txt measurement pass.
- The 80,294 rows without a valid stored patch response remain addressable. The attention pass retries their
  canonical archive member independently; an unresolved or undecodable row is recorded explicitly and is never
  silently replaced.
- Landscape, mixed, capture-consistent and weak/uncertain atom responses are all attached to the graph. Weak means
  under-powered under the existing evidence arms, not non-landscape.
- STL type, source, adaptive place, season and capture fields are analysis strata only. STL specificity is not an
  eligibility condition. Absence from the original 188-atom panel excludes nothing.
- The defective aggregate `seed_stable` field (F31) is forbidden. Correctly mapped descriptive consensus may be
  retained only with its identity and standing.

No sampled population may determine CSLS correction, null calibration, graph extraction, word coverage or corpus
prevalence. The DINO.txt stage must build its reference moments and exact per-term nearest-node statistics by a
checkpointed streaming prepass over all successfully extracted nodes, then score depths 1, 2 and 3 on every frame.
The existing 200,000-frame list may be retained only as a separately labelled validation artifact; it has no role in
discovery scoring. Any smaller stratified photographic set is likewise a review/validation instrument only.

## Frozen measurements

1. ViT-L region dictionary `lattice8_vitl_m32768_k64_s0_conv`, epoch 149, all 32,768 atoms, plus the final atom
   evidence table: 6,042 landscape-consistent, 502 mixed, 1,742 capture-consistent and 24,482 weak or uncertain.
2. The full-corpus atom-response index and native manifest keys: `global_index`, `image_uid`, `embedding_file`,
   `row_index_in_file`, `sample_key`, `image_type`, source, LV95 coordinates, adaptive place and STL type.
3. ViT-L layers 6/12/18/24 and nested depths 1/2/3 (2/4/8 parts), Lanczos cuts, raw and DINO.txt-aligned vectors,
   fragmentation derived from labels, log-depth MAD/IQR and attention-head population SD. L12/L18 are primary
   evidence layers; L6/L24 remain controls. No depth-4/16-part or PQ-insurance store is added.
4. MoGe-3 ViT-L at 1,369 tokens, refinement 1, fp16 on GPU, conditional on the registered external accuracy/runtime
   re-certification and real-GPU identity smoke. The 33×33 depth/normal grid remains stored.
5. The sha-stamped measured caption vocabulary and registered unfiltered open vocabulary. DINO.txt terms are scored
   with CSLS and both matched nulls exactly as in the attention registration.

## Extraction and storage

The all-row `corpus_pass.py` remains the extraction base because all rows are in scope, but its sampled word-reference
implementation is superseded and must be rebuilt and certified before launch. Its six-family
projection becomes approximately **1,488.2 GiB (1.598 TB)**: raw vectors 507 GiB, aligned vectors 507 GiB,
graph/spatial index 106.6 GiB, MoGe grid 101 GiB, all-depth words 266.4 GiB and the optional validation row list about
0.1 GiB.
The word increase from the earlier projection is about 150.3 GiB because depth-3 terms now cover every frame. These
figures must be remeasured by `project` under the amended config. This cost is the consequence of retaining
discovery capacity across the corpus; it is not reduced by deleting rare or low-ranked images.

Storage placement remains a launch decision and must pass the existing filesystem, mount, free-space and keep-free
checks. Writes remain per-shard, atomic, hash-receipted and resumable. The extractor must append native
`global_index`/row identity or emit a separately verified identity sidecar before the graph assembler consumes a
shard. Heavy work enters `_gated_run.sh` and does not pre-empt the current isolated-landscape priority.

The downstream graph assembler is separately checkpointed and resumable. It joins stored atom responses to the
attention outputs by frozen image identity and writes normalized scene/node/edge tables without rereading model
weights. It may derive geometry from stored labels/grids but may not change the registered extraction settings.

## Scene-graph schema

Each graph has one scene record, part nodes and typed edges. Identities are stable tuples, never array position alone.

### Scene record

- manifest identity and extraction/failure status;
- source, place, LV95 location, stored STL context and capture fields;
- landscape/capture/mixed/total atom masses and top contributing atoms as descriptive evidence;
- camera/FOV source, orientation-source flag and MoGe reliability record;
- extractor, model, vocabulary, atom-table and input hashes.

### Part node

- `(global_index, layer, depth, heap_id)` plus parent/children and exact 33×33 support derived from labels;
- area, box, centroid, four/eight-connected pieces, largest-piece share and existence flags;
- raw ViT-L and DINO.txt-aligned vectors in the certified int8+scale format;
- CLS attention per head, removed share and head dispersion;
- MoGe median distance, registered distance tier, log-depth MAD/IQR, above/below horizon, left/right,
  surface-orientation shares/class, and validity/reliability flags;
- overlap with every firing 8×8 region atom, retaining atom id, activation, response support, descriptive tier,
  L/K counts and evidence badges. Each 8×8 atom cell and 33×33 part patch is its exact rectangle in normalized image
  coordinates; evidence is activation weighted by rectangle-intersection area and normalized by the atom's valid
  firing area. There is no nearest-cell shortcut, resampled class mask or word-derived overlap;
- top measured and open-vocabulary DINO.txt terms, CSLS scores, node-null and term-null exceedance rates,
  vocabulary/form/rank, all verbatim.

### Typed edge

- `hierarchy`: parent/child across depths within a layer;
- `touches`: four/eight-connected adjacency and shared-boundary length;
- `attention`: directed part-to-part mean and 16-head dispersion;
- `relative_depth`: nearer/farther/indeterminate with the applicable metric-error tier;
- `occludes`: directed only when the registered touching/depth-band rule supports it;
- `relative_position`: left/right and above/below-horizon relations;
- `semantic_similarity`: cosine in aligned space plus shared atom/term evidence, stored as measurements and never
  promoted to a named relation.

Missing evidence is null with a reason, never zero. Layer/depth variants remain separate. The primary reading
compares L12 and L18 depth-3 graphs; layer agreement and disagreement are outcomes.

## Discovery and validation

Discovery uses all successfully extracted corpus graphs. No pattern must appear in a review sample to qualify.

1. **Identity/completeness:** every manifest row is extracted or explicitly failed; exact member/global/native-row
   joins, duplicate-free identities and byte/hash agreement across all output families.
2. **Spatial-semantic discovery:** search atom × part × depth × attention/geometry/term relations over the complete
   graph corpus. Rare relations remain available; no minimum source/STL prevalence is imposed at discovery.
3. **Geometry validity:** read depth order and occlusion only under the registered MoGe error/reliability tiers and
   gravity-source sensitivity.
4. **Semantic localization:** atom-to-part overlap and DINO.txt ranks use matched node/term nulls. Terms describe
   evidence; no semantic admission threshold is fitted on the corpus.
5. **Transfer and replication:** after discovery, evaluate candidates across sources, places, captures, seasons and
   spatial folds. Failure to transfer is a finding about scope, not retrospective deletion from discovery.
6. **Counterevidence:** capture-consistent/mixed atoms, within-scene shuffled atom masks, size/position-matched part
   shuffles and vocabulary nulls. Landscape atoms are compared with capture atoms at matched activity/support.
7. **Robustness:** L12/L18 primary, L6/L24 controls, all three depths, and MoGe reliability strata. Disagreement is
   reported rather than optimized away.

Stratified or weighted subsets may accelerate diagnostics and photographic review, but every
reported subset product must point back to the all-corpus graph store and may not redefine eligibility.

## Launch gates

The campaign remains **registered, not launched** until:

1. the all-row extractor is re-certified for the current native-row identity sidecar and atom-join requirements;
2. sampled word-reference code is replaced by a checkpointed full-corpus streaming reference and passes exactness,
   shard-order, resume and held-out brute-force batteries;
3. the graph assembler passes synthetic and real-shard identity, 8×8-to-33×33 overlap and resume batteries;
4. MoGe-3 `t1369_r1` accuracy/runtime is complete and pinned, and recorded-gravity GPU parity passes;
5. current approximately 1.60-TB storage placement and runtime are re-projected and explicitly fixed, including the
   extra full-corpus reference prepasses;
6. the existing user-registered sequence after the scene-caption backfill is satisfied, unless the user explicitly
   supersedes that ordering;
7. current priority jobs release both cards and the memory gate;
8. a separate explicit launch go is recorded.

DINO.txt uses the frozen vocabularies and measured caption-vocabulary snapshot registered for this instrument. A
later caption generation is a new sha-stamped semantic generation, never a silent substitution. The public website
remains frozen.


**Amendment 2026-09-28 04:22 (user):** the graph holds 8 nodes per layer — the depth-3 parts. Depth-2 and depth-1 cut groups are node attributes (`group_d2`, `group_d1`), not nodes; the `hierarchy` edge type is dropped; DINO.txt words and the streaming reference cover depth-3 nodes only. Nested cuts and the eight-part store are unchanged.

**Amendment 2026-09-28 05:48 (user):** edges form the complete graph over the 8 nodes of a layer — one row per unordered pair (28 per layer) with all measurements as columns (attention both directions and head dispersion, touching / boundary length, semantic cosine / shared atoms, position, distances / tiers, relative depth, occlusion); missing measurements are null with a reason.

**Repair contract 2026-09-28 (user-authorized):** the campaign ledger encodes an integer hexadecimal uint64, with bit `8*row+col` identifying the cell. It is not the paired pilot's packed-byte string. Node depth and scaled log-MAD/IQR use the full valid pixels within retained part patches, with the >=50% pixel-validity gate; excluded patches never contribute. MoGe receives crop-adjusted FOV with recorded/estimated FOV provenance. Normals, valid shares, camera/gravity/horizon evidence, removed CLS/register attention shares, and full atom-cell overlap evidence are persisted, not implementation-null columns. Sidecars and every dependent table are fingerprint-bound; incompatible checkpoints require a new output root. Smoke scope is fixed before extraction and its completion is distinct from production coverage. A missing required table/array/field, unresolved extraction failure, missing word family, stale hash, duplicate identity, or missing expected row fails verification. Genuine per-image unavailable measurements retain their source-specific reason.

**Relational legibility 2026-09-28 (user):** the original pair graph remains complete. `front_behind` uses valid metric/rough depth order at ×1.25, withholding a non-occlusion front call when available ground geometry contradicts it. Directed occlusion additionally requires more than half of at-least-one-finite four-neighbor boundary pairs to exceed the band. All three registered band factors remain boundary sensitivity measurements. An auxiliary ternary table records all existing-node triples: `depth_between` requires the middle node's depth to exceed the nearer endpoint by ×1.25 and remain below the farther endpoint divided by ×1.25, with all three depths in metric/rough tiers. Image-plane betweenness retains normalized centroid segment projection `t` and perpendicular residual continuously; there is no invented residual cutoff and no claim of 3D object betweenness. The renderer's first few term ranks are a display limit only; companion evidence and stored records retain every ranked term and full atom association.
