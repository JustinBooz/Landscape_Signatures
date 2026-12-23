# Original landscape representation reader

This module joins existing measurements for the same original Swiss photograph. It does not train a model, rebuild the corpus, or materialize a new dense feature bank. Start with the **canonical `image_uid`**; native corpus index, shard-local row and compact attention-array row are distinct identities.

The first supported generation is `scene_graph_cities_U8E8_20260929`. The expanded Biel teacher bundle has a different local row namespace and is not silently included.

## Five representation families

| Family | Readable representation | Meaning and limit |
|---|---|---|
| Dense scene and region | Native DINOv3-7B image embedding (4096), DINO.txt-aligned ViT-L 8×8 regions (1024 each) | Separate model spaces; no concatenation or replacement of native geometry. Regional int8 values retain their scales. |
| Genuine sparse codes | Converged 7B scene SAE and ViT-L region SAE | Separate 32,768-atom dictionaries. The national 2,112 explanatory scores are not SAE coefficients. Variable nonzero counts are preserved. |
| Dictionaries and patterns | Selected decoder rows plus centering bias; 64 ordered regional sparse rows and retained support | Atom IDs are local to their dictionary. `decoder_rows` reads at most 1,024 requested atoms. The spatial pattern retains cell location; no forced image pooling. |
| Transformer attention and layers | Measured attention for layers 6, 12, 18, 24; optional true layer features | City archives retain per-head CLS-to-part attention and part-to-part head mean/SD. They do not retain every per-head part matrix or intermediate patch tensor. Optional exact-crop extraction returns actual layer-specific part means and selected attention rows. |
| Spatial relationships and scene graphs | Existing scene, nodes, directed attention, edges, relations and MoGe cell evidence | Image-plane relations, depth validity and uncertainty remain explicit. These are not certified 3D scene graphs or landscape names. |

`raw_q` and `al_q` in the historical attention store contain **final-layer** features pooled on each layer's partition. They must never be described as intermediate layer vectors. `layers` recomputes true block outputs using the frozen production tower, checks its capture hooks and compares block 24 and CLS attention with historical stored evidence.

Regional coordinates are row-major 8×8 cells over the canonical 518×518 crop; the backbone input is resized to 528×528 and has a 33×33 patch grid. Crop geometry is not an uncropped panorama. Geographic coordinates, where used by the project, remain EPSG:2056. A stored `camera_json` documents each image's projection assumptions.

## Commands

Use the project conda environment. Store catalogs, receipts and exports on a mounted data disk, outside the source tree:

```bash
PY=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
OUT=/media/jubooz/EXTERNAL_2/representation_catalog_20261223
$PY -B -m scripts.representation_catalog index --output "$OUT/cities.sqlite"
$PY -B -m scripts.representation_catalog inspect --catalog "$OUT/cities.sqlite" --indices 57
$PY -B -m scripts.representation_catalog export --catalog "$OUT/cities.sqlite" \
  --limit 32 --max-mib 256 --output "$OUT/selected_export"
```

Indexing verifies source receipt/sidecar hashes and commits one shard per checkpoint. Re-running resumes; changed sources fail rather than overwrite an old generation. `inspect` reports numerical array shapes/dtypes instead of printing vectors. `export` writes selected arrays, metadata and receipts, rechecks sources on resume, and enforces a byte ceiling. It never invokes inference. Source files remain read-only.

For a bounded selected late-row export, add `--scene-stream-mib 8192` and run through the shared gate. This prefetches the selected scene rows in one pass before reading/exporting; the result reports each bank's coverage.

The scene SAE archive is compressed, so random late rows require reading a sequential prefix. The ordinary reader limits that work to 16 MiB and returns `access_budget_exceeded` when needed. A caller can explicitly prefetch a selected batch with `banks.prefetch_scene_rows(indices, max_stream_bytes=...)`; only those rows are retained. Do not mistake a budget gap for a missing or zero feature. Larger selected-prefix reads and all inference enter the shared memory gate.

For true layers, provide **saved exact historical crops** whose decoded RGB/CHW SHA-256 matches the row. A current JPEG decode may differ from the historical decoder even when its filename matches; mismatches are rejected.

```bash
SETTLE_S=5 scripts/one_off/_gated_run.sh 12 representation_layers \
  "$PY" -B -m scripts.representation_catalog layers \
  --catalog "$OUT/cities.sqlite" --indices 1363656 9369348 \
  --crop-dir graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/pilot_population_U8E8_20260929/input_views \
  --output "$OUT/layers_selected" --threads 4
```

This command permits at most 16 images and eight CPU threads. It loads only the frozen visual tower, performs no depth inference or segmentation, and saves bounded part means plus three selected raw attention queries. Features use the production final LayerNorm applied to each intermediate block. The new CPU measurement uses FP32; the historical GPU pass could use TF32 and saved quantized/FP16 summaries, so comparisons retain numerical tolerances.

Full patch tensors remain optional in-memory output of `layer_features.measure`; no national cache is created. Completed, matching per-image receipts resume without model inference.

To include these saved true-layer values in ordinary reads/exports, add `--layer-dir "$OUT/layers_selected"`. The reader checks the measurement receipt, exact image identity, source attention, model binding, array shapes, counts and probability sums. Rows without a saved measurement explicitly report `unavailable`; no inference starts during a read.

Read-only capacity planning:

```bash
$PY -B -m scripts.representation_catalog.capacity --target /media/jubooz/EXTERNAL_2 \
  --catalog "$OUT/cities.sqlite" --queries 3
```

Python access:

```python
from scripts.representation_catalog.reader import RepresentationReader
with RepresentationReader('/mounted/path/cities.sqlite') as reader:
    image = reader.read_image(image_uid='b05436b10700335f87661071ac75be3ad5a8d022')
    scene_dictionary = reader.banks.decoder_rows('scene', [0, 17])
    region_dictionary = reader.banks.decoder_rows('region', [0, 17])
```

Each bank returns a status, arrays, geometry and provenance. `missing`, `invalid` and `access_budget_exceeded` remain visible. IDs in the two decoder dictionaries are not interchangeable. Large source banks are bound through their existing layout/lineage and pinned filesystem identities; this reader does not claim a new full-content hash audit of multi-terabyte banks. Attention/graph receipts and selected shards are hash checked.

The JBLT/Claude review added a direct check of regional sparse coefficients against the scene graph producer's `atom_codes_sha256`, using the exact retained E cells, atom order and coefficient precision. Attention and spatial readers share one checked archive handle. Exports bind the selected numerical bytes as well as stable per-image provenance, so changed values cannot silently reuse a completed export. Cache limits bound scene rows, metadata and mapped shard objects; the context manager closes mapped resources and the catalog explicitly. Existing v1 exports remain preserved: use a new export directory after this code update.

## Storage and coverage

The existing native scene bank occupies 135.8 GB; regional int8 values/scales represent approximately 1.09 TB before metadata. Creating a float32 copy of all regional embeddings would require 4.35 TB. Existing flat regional sparse codes use approximately 287 GB including pointers and norms. These are referenced in place.

A four-layer full patch-token backfill would require 8,921,088 bytes/image in float16: 2.28 GB for 256 images, about 148 TB for the whole 16.58M-image corpus. Layer-specific part means need only 131,072 float32 bytes/image before attention and metadata. Their pooling loses patch detail and is declared explicitly. Intermediate int8 token storage would require separate fidelity checks; it is not automatically authorized.

The native city generation contains 243,517 images and 25.29 GB of existing attention NPZs. Its metadata-only SQLite index is approximately 518 MiB. Full-corpus attention/layer coverage remains incomplete; the catalog's completeness refers only to this declared city source. The expanded Biel bundle includes 37,824 native identities among 278,751 observations, but its local IDs cannot be used as national row offsets.

Test and execution evidence belongs in the current `v2/CAMPAIGN_STATUS.md` entry and the local versioned validation receipts. Engineering interoperability checks do not establish new scientific results.
