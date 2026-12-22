# Attention scene-graph campaign: downstream sufficiency audit of the gallery generation (2026-09-28 19:05)

Scope: the verified gallery generation
`graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign/mapped_directional_galleries_U4E8_20260928/`
(schema `scene_graph_v2_20260928`; `verify_complete.json` complete, scope `gallery`, `production_complete=false`).
Every count below was re-read from the parquet tables and receipts, not from prose. This audit precedes the downstream
registration (`attention_downstream_registration_20260928.md`) and the code in `graph_pipeline/attention_lane/downstream/`.
Nothing upstream (eligibility, masks, models, extraction, assembly, verification) is changed by this work.

**Population caveat, repeated in every downstream output.** The 320 candidates are the q5 / q95 pole observations of
sixteen displayed global directions (a deterministic score selection), filtered by the existing U ≤ 4 & E ≥ 8 & Swiss-domain
rule to 106. It is a directional-gallery conditional sample: extreme on the axes it was chosen by, 214 candidates excluded
(210 with more than four uncertain cells, 4 outside the domain), and not a representative national validation population.

## 0. Counts confirmed against receipts

| item | value | where confirmed |
|---|---|---|
| candidates / eligible / excluded | 320 / 106 / 214 (210 U > 4, 4 outside domain) | `selection_receipt.json`, `candidates.parquet` |
| scenes, all `status = ok` | 106 in 93 shards | `graphs/*.scenes.parquet`, `verify_complete.json` |
| sources | mapillary_pano_ch 41, apple 31, mapillary_expansion 11, google 10, mapillary_sequence 6, flickr 3, commons 2, mapillary_pano 2 | scenes |
| layers | 6, 12, 18, 24 | contract `LAYERS` |
| nodes | 3,392 = 106 × 4 × 8, all `exists = True` | nodes |
| pair records | 11,872 = 106 × 4 × 28, all `both_exist = True` | edges |
| atom-to-node associations | 1,274,666 (11,667 distinct atoms; 110–983 per node, median 358) | atoms |
| ternary records | 71,232 = 106 × 4 × 8 × 28 | relations |
| nodes without depth | 774 (`fewer than 50 percent valid depth pixels`); tiers metric 2,393, rough 131, order_only 94 | nodes |
| DINO.txt reference | gallery-conditional: 27 stratum keys, 848 nodes per resolved key (= one layer's nodes), `min_ref` 500, both families | `reference/reference_complete.json`, nodes `word_reference_count` |
| score-store identity | the release 256-direction scores read for the 106 rows reproduce `candidates.actual_score` exactly (max abs diff 0.0) | this audit |

## 1. Identity and joins

| field | table | status | note |
|---|---|---|---|
| `global_index`, `image_uid`, `embedding_file`, `row_index_in_file`, `sample_key`, `image_type` | scenes | directly measured | native identity; ledger and sidecar agreement enforced by the verifier |
| atom dictionary identity | scenes `provenance_json.atom_inputs` (sha256 of the flat code archive layout, `primary_bits.npy`, `atom_roles.parquet`, evidence synthesis atoms) | directly measured | 32,768-atom ViT-L region dictionary; the downstream receipts carry these hashes |
| existing axis scores (256 exact directions) | not in the tables; `/media/jubooz/DISK_2/v2_sparse_atom_token_scores_20260925/mean.npy` (float16, 15,902,406 × 256, compact index via `outputs_v2_vitl_exterior_mask_v1_20260925/eligible.npy`) | derivable without new inference | same atoms as the composition (the release's per-image scores); identity verified against the candidates' recorded scores |
| direction / pole membership | `candidates.parquet` (`direction`, `label`, `target_percentile`, `rank`) | directly measured | a selection variable, never an independent outcome |
| word vocabularies | vocabulary digests in `provenance_json.vocabulary` | directly measured | 13,460 measured.templated, 114,565 open.bare |

## 2. Geography, place, capture, date, provider, camera, FOV

| quantity | status | note |
|---|---|---|
| `lv95_easting/northing` (EPSG:2056) | directly measured, 106/106 | **camera location** (the manifest's frame coordinate), not the location of visible features; distances to visible content are unmeasured |
| adaptive place (`place`, `v2/partition`) | directly measured | 105 distinct places for 106 images: the place unit gives no within-place replication in this gallery |
| lattice blocks 1 / 5 / 10 / 25 km (release lattice origin E 2483 km, N 1072 km) | derivable | used for grouped holdouts; nearest-neighbour distances between gallery images: min 310 m, median 5.9 km; 16 images have a neighbour within 1 km, none within 100 m |
| municipality (`outputs_v2_7b/labes/muni_key.parquet`) | derivable, 105/106 (one null) | 87 municipalities |
| biogeographic region (6) | derivable via `muni_key.biogreg_c6` | 47 / 26 / 17 / 6 / 6 / 4 images per class (old 7-code copy used as an atlas covariate before) |
| STL type | directly measured (`stl_type`, 29 types among 106) | STL contrasts nominated review atoms (RESULTS §3i–k): selection-involved; too fragmented for classification |
| `capture_date` | directly measured (year-month; Mapillary rows carry an epoch-millisecond string) | no capture day; independent-capture badge = source × month × camera, 106 distinct badges for 106 images |
| capture sequence / pano identity | not stored; `sample_key` base identities are all distinct (no two faces or headings of one pano among the 106) | requires an additional assumption for any finer sequence grouping |
| `camera_make/model` | directly measured for 17; absent in the frozen manifest for 89 (`context_missing_json`) | provider is the only camera proxy for most rows |
| `fov_variant` (fov90 53, fov_capped 31, native 22), `fov_known` (`camera_json`), `crop_hfov_deg`, `f_crop_px`, `fov_src` | directly measured | FOV known for the Google / Apple / Mapillary-pano constructions; MoGe's own `fov_x_out` stored |
| eligibility denominators per unit | derivable from `candidates.parquet` (320 with `place`, `source`, U, E, C, `in_domain`) | preserved for the eligibility audit |

## 3. Node support, area, fragmentation and image location (nodes table, per image × layer × part)

| field | status | note |
|---|---|---|
| `patches`, `area_share` (exact patch-area share of the 518² crop), `support_patches` (scene) | directly measured | image-area share; **not** geographic land cover |
| `row/col_min/max`, `centroid_row/col` (33 × 33 patch grid) | directly measured | normalized image position derivable by /32 |
| `pieces`, `largest_piece_share` (4-connected), `pieces_8c`, `largest_piece_share_8c` | directly measured | fragmentation |
| `boundary_share`, `nonE_attention_share` | directly measured | share of the part's patches on the E boundary; attention leakage to excluded content |
| `group_d2`, `group_d1` | directly measured | the coarser cut memberships (attributes, not nodes) |
| finer spatial support (per-patch labels 33 × 33) | directly measured in the store (`labels`), not in the tables | available for finer arrangement measures without new inference |

## 4. Depth: estimates, validity, tiers, dispersion

| field | status | note |
|---|---|---|
| `dist_m` (median MoGe-3 depth over the part's valid pixels), `valid_depth_share` | directly measured for 2,618 nodes; null with reason for 774 | **camera-to-region distance**; inter-region distance is unmeasured (no 3-D point summaries per part in the tables) |
| `dist_tier` (metric ≤ 45 m / rough ≤ 100 m / order_only, FOV-known thresholds; 30 / 100 m when FOV guessed) | directly measured | DIODE-profiled reliability tiers; the tier is a function of predicted distance and FOV knowledge |
| `logdepth_mad`, `logdepth_iqr` | directly measured (valid nodes) | within-part depth dispersion |
| `distance_zone` (near < 24 m, 30 m transition 24–37.5 m, far > 37.5 m), `distance_band_m` (×1.25) | derivable (stored) | a display convention with a sensitivity band, not a calibrated interval; continuous `dist_m` remains the analytical value |
| `depth_reliability_json` (DIODE bin, median abs rel error, δ1) | derivable (stored) | per-node error profile by predicted distance bin |
| `ground_geometry_m`, `ground_moge_m` | directly measured for 1,397 nodes (rendered horizon + ground normals); null with reason otherwise | camera-height-assumed ground distance versus MoGe ground distance: a consistency check, not a second estimate |
| spatially resolved depth beyond node summaries | store `cell_depth` (33 × 33 cell medians), `cell_valid`, `cell_normals` | directly measured, not in the tables | finer depth layout available without new inference (used by the boundary evidence) |
| full-pixel depth map | not persisted (MoGe output summarized at extraction) | unavailable from current outputs |

## 5. Normals, horizon, coordinate frame

| field | status | note |
|---|---|---|
| `surface_orientation` (up / towards / sideways / down / mixed), `orientation_shares`, `normal_valid_share` | directly measured for 2,618 nodes; null with reason for 774 | classes in the gravity frame |
| `orientation_frame` (`MoGe-3 estimated up` 2,368 nodes, `Apple recorded rig pitch/roll` 928, `camera axes (no reliable gravity)` 96) | directly measured | frame provenance per image; camera-axes rows are a lower-confidence frame, kept as a flag |
| `above_below_horizon` (above 595, below 632, straddles 1,461, null 704 with reason) | directly measured where the rendered horizon exists (`level_by_construction`) | estimated horizon retained in `camera_json.moge_horizon`, never substituted |
| `camera_json` (intrinsics, gravity source / up vector / reason, MoGe horizon, qualifying pixels, resultant) | directly measured | complete for 106 scenes |

## 6. Atom activations and their normalization (atoms table)

Per node and atom: `activation = Σ_hits act_c × overlap_px(c) / (n_firing_cells × cell_area)` — the atom's activation
averaged over its **entire firing area** in the image, restricted to the part's intersection. Consequences verified on the
gallery tables:

- Summing a node's `activation` over the eight parts of a layer gives the same value for every layer (max abs difference
  across layers 5.6 × 10⁻¹⁷): the per-image atom total is layer-invariant and equals the atom's mean activation over its firing
  cells covered by the E support (covered share 0.974–1.000 across atoms of a test image).
- The eight per-part values are therefore **additive shares of one conserved image-level quantity**, not eight independent
  averages; the composition baseline is built from the sums (or directly from the cells), never by averaging node means.
- `firing_area_px`, `overlap_area_px`, `support_cells`, `cell_activations`, `cell_overlap_px`: directly measured, lossless.
- `corrected_role` (landscape-consistent 1,091,821 associations; weak or uncertain 118,083; mixed 40,490; tunnel-associated
  15,664; capture-consistent 8,608), `historical_tier`, `L_count`, `K_count`, `badges`, `tunnel_evidence`: directly measured
  dictionary attributes; `mass_*` per node and scene = role sums of the same activations.
- Node `atoms` string (top-16) and scene `top_atoms`: convenience summaries; the complete table is authoritative.

Classification: composition = directly measured; any dimensional reduction of it = derivable, fold-fitted, computational.

## 7. Semantic terms (nodes `term_evidence_*`, `terms_*`, edges `shared_terms_json`)

| aspect | status | note |
|---|---|---|
| top-10 CSLS terms per node and family, with `score`, `node_null` p, `share_vocab` | directly measured | reference = the gallery's own nodes (848 per resolved key, one layer each); scores are comparable **within this generation only**, not with the pilot, the smoke or a future national reference |
| naming status | `association, not validated name` on every record | ranked word associations, not validated semantic categories; excluded from the modelling feature families, retained for inspection |
| shared terms per pair | directly measured | same standing |

## 8. Pair and ternary measurements: denominators and missingness (edges, relations)

| measurement | eligible denominator | determined / unknown in the gallery | note |
|---|---|---|---|
| `touches`, `shared_boundary_4c`, `contact_8c_only` | all 28 pairs per layer (11,872) | touching 7,013 / not 4,859 | image-plane adjacency on the patch grid |
| `attention_a_to_b`, `_b_to_a`, head SDs | all 28 pairs | complete (finite enforced) | directed part-to-part attention, mean over heads; the graph is complete by ruling so density and edge counts carry no information |
| `semantic_cos`, `shared_top_atoms`, `shared_atoms` | all 28 pairs | complete | aligned-vector cosine and shared firing atoms |
| `a_left_of_b`, `a_above_b_in_image` | all 28 pairs | complete | centroid order in the image plane |
| `relative_depth` (`a_nearer` / `b_nearer` / `indeterminate`) | pairs with both depths valid and both tiers ≤ rough: 6,816 | determined 4,788, indeterminate 2,028; 5,056 pairs unsupported (`no depth or order-only tier`) | qualified depth order under the ×1.25 band; **depth order is not occlusion** |
| `front_behind` | same 6,816 | 4,692 determined, 2,124 undetermined (incl. 96 `ground geometry contradicts depth order`) | qualified |
| `boundary_relation` (`touching` / `occlusion_boundary`) | pairs with a shared four-neighbour boundary and finite boundary depth: 6,052 | touching 4,228, occlusion_boundary 1,824; 5,820 without boundary evidence | four-neighbour depth discontinuity, band 1.25 (1.5 and 2.0 in `boundary_sensitivity_json`) |
| `occludes` | pairs with qualified depth order **and** boundary evidence: 4,296 | a_occludes_b 317, b_occludes_a 225, none 3,695, undetermined 59; 7,576 unsupported | the only occlusion field; requires both evidences |
| ternary `depth_between` | triples with all three depths valid and tiers ≤ rough: 32,901 of 71,232 | true 4,175, false 28,726; 38,331 unsupported | depth ordering only |
| ternary `image_segment_t`, `image_line_residual` | all triples with existing parts | complete | **image-plane** betweenness (centroid projection); not 3-D betweenness |

## 9. Spatially resolved depth and geometry beyond node summaries

Available in the store without new inference: 33 × 33 cell depth medians, validity and normals; per-patch part labels at four
layers; CLS attention per head per part; part-to-part attention per head is **not** stored (mean and 16-head SD only);
patch-level attention maps are not stored. Unavailable: full-resolution depth, 3-D point summaries per part, inter-part 3-D
distances, per-head part-to-part attention.

## 10. Classification of proposed downstream quantities

| quantity | class |
|---|---|
| composition by stable atom ids (activation, presence, area weightings) | directly measured (sum over parts or cells) |
| role masses (5) per image / part | directly measured |
| existing 256-direction axis scores | derivable (score store, same atoms) |
| normalized image position, area share, bounding extent, fragmentation per part | directly measured |
| continuous depth and dispersion per part; unknown-depth area share | directly measured with explicit unavailability |
| near / transition / far band shares (with unknown as its own band) | derivable |
| orientation and horizon shares | directly measured where the frame / rendered horizon exists; unknown shares recorded |
| content × position coupling (which content sits where / how far) | derivable (part composition × part geometry) |
| adjacency, boundary length, adjacency–content coupling | directly measured |
| qualified depth order, occlusion, ternary depth-between with denominators | directly measured with explicit denominators |
| directed attention, asymmetry, head dispersion, attention–adjacency / –depth / –content coupling | directly measured (means over heads) |
| inter-region 3-D distance, 3-D betweenness, occlusion from depth order alone | unavailable / not measured (would require an additional assumption) |
| geographic land cover from image-area shares | unavailable (image area is not land cover) |
| location of visible features | unavailable (camera location only) |
| human gaze / perceived openness, enclosure, depth layering | unavailable (transformer attention, DINO.txt words and depth do not measure them) |
| validated semantic categories from ranked words | unavailable (associations only) |
| independent outcomes: geodata covariates at the camera location (`outputs_v2_7b/geodata_enriched.parquet`: elevation, slope, road / building density 250 m, distances to building / forest / water / settlement) | derivable, 106/106 joined by `global_index`; independent of the imagery; describe the **camera location** |
| independent outcome: biogeographic region (6 classes) | derivable; sparse classes |
| LABES 2020 municipal element shares | derivable for 58 images in 42 municipalities with respondents; median 2 respondents per municipality → support insufficient (assessed under the registered rule before any model is run) |
| STL type as an outcome | requires qualification (selection-involved; 29 classes among 106) |
| direction / pole of the gallery selection as an outcome | reconstruction target only (selection variable) |

## 11. Explicit distinctions carried into every downstream table

camera-to-region distance ≠ inter-region distance · image-plane betweenness ≠ 3-D betweenness · depth ordering ≠ occlusion
(occlusion needs boundary evidence) · image-area share ≠ geographic land cover · camera location ≠ location of visible
features · transformer attention ≠ human gaze · ranked word associations ≠ validated semantic categories.
