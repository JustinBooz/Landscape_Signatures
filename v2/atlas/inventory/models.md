# v2 atlas inventory — MODELS and DATA SOURCES (derived from the code 2026-09-16; source table for the process graph)

Status: DRAFT from a code survey (paths and parameters read from the repo, nothing invented). Each line is one node of
the process graph. Format: `model id | family | source | role | consumers | dims / key params | env`.

## Frame embedding backbones
dinov3_vit7b16 (7b_v2) | DINOv3 ViT-7B/16, self-distillation SSL | torch.hub facebookresearch/dinov3; models/weights/dinov3_vit7b16_pretrain_lvd1689m | primary frame CLS embedding, interpretive anchor | extract_7b_embeddings.py → s02…s14, s32/s38, SAE, s39/s42/s44/s46/s51 | 518 crop → CLS 4096-D L2 (tag native4096) | baukultur_vpr, GPU, bf16
apple/aim-7B (aim_v2) | AIM-7B autoregressive pixel SSL, causal ViT-14, no CLS | tools/ml_aim/aim-v1; aim_7b_5bimgs_attnprobe_backbone.pth | third-paradigm backbone (replaces ViT-H/16+, D17) | extract_aim_embeddings.py → same chain; cross-backbone axes + SAE match | 224 native → patch-token mean 4096-D L2 | baukultur_vpr, GPU
vjepa2_1_vitG_384 (vjepa2_v2) | V-JEPA 2.1 ViT-G/16 @384, masked-latent prediction | tools/vjepa2_repo; vjepa2_1_vitG_384_encoder.pt | second-paradigm backbone | extract_vjepa2_embeddings.py → same chain | 438→384 crop → mean tokens 1664-D L2 (native1664) | baukultur_vpr, GPU
dinov3_vitl16 (vitl_v2) | DINOv3 ViT-L/16, DINO.txt-aligned distilled model | HF PIA-SPACE-LAB/dinov3_vitl16_dinotxt_vision_head_and_text_encoder | fourth backbone = DINO-pair partner; source of the patch stream | extract_vitl_patch_stream.py, build_vitl_variant.py, s35/s36/s38(FD)/s41 | 518 → raw CLS 1024-D; aligned global 2048-D | dinotxt env, GPU 1
dinov3_vith16plus (vith16plus) | DINOv3 ViT-H/16+ — v1 legacy only | facebookresearch/dinov3 | v1 scale control, superseded by AIM-7B | v1 outputs only | 518 → 1280-D | frozen v1 record
synthetic | known-answer validation variant (synthetic_validation.py) | — | certifies instruments on planted truth | every battery step | SYNTH_DIM 64 | CPU

## Patch / region stream
vitl patch8x8 | ViT-L/16 text-aligned head tokens on an 8×8 lattice; contract vitl-patch8x8-int8-maxabs-v1 | same ViT-L | corpus-wide element substrate (16.58 M frames × 64 regions, certified) | extract_vitl_patch_stream.py → s35 region axes, s36 region SAE, s37 region terms, Element Atlas | 518→528 → 33×33 patches → area-pool 8×8 → int8 + fp16 scale (N,64,1024) | dinotxt env, GPU 1; 267 GB codes
Layer-A sidecars (7b / aim / vjepa2) | per-backbone patch-token sidecars 4×4 pooled, sparse-projected | patch_token_layers.py in each extractor | three-backbone cross-check arm | s35 4×4 four-view MCCA, s36 4×4 check arm | 4×4, 256-D | baukultur_vpr

## Text bridge
dinov3_vitl16_dinotxt (tet1280d20h24l) | DINO.txt: ViT-L vision head + CLIP-style text tower | HF PIA-SPACE-LAB/… + bpe vocab; tools/dinov3 | comparator language channel (never source of truth): axis-pole terms, per-atom top-5 terms, region terms | dinotxt_bridge.py, s42_dinotxt_atom_pass.py, s37b, s38c_direction_naming.py | frame global 2048-D; text = 80 templates averaged; vocabulary 11,571 → 13,460 terms | dinotxt env; DINOTXT_BRIDGE_CERTIFIED.marker
interrogation/textbridge.py | Talk2DINO-style MLP into a CLIP/SigLIP text space | in-repo | Tier-2 query scoring / TextSpan (not the delivered channel) | INTERROGATION_METHODS.md #7 | frozen embedding → text space | baukultur_vpr

## Caption VLMs (Ø-elicitation, no prompts)
google/gemma-4-12B-it (gemma4) | Gemma-4 12B unified multimodal | HF | caption family #1 (weight 1.0) | _serve_vllm.sh GPU 0 :8791 → s30_serve_lane.py | 518 crop, 560 soft tokens, T 1.0 / top_p 0.95 / top_k 64 | vllm_serve + vlm_gemma4
google/gemma-4-26B-A4B-it (gemma4_26b) | Gemma-4 MoE 25.2 B (3.8 B active) | HF | weighted 4th family (weight 1.0); excluded from the targeted pass (needs both cards) | _campaign_serve26.sh (vLLM PP=2) → s30_serve_lane.py | same decode | vllm_serve, both GPUs
Qwen/Qwen3.5-9B (qwen35) | Qwen3.5 9B multimodal | HF | caption family #2 (weight 0.75) | _serve_vllm.sh GPU 1 :8792 | T 0.7 / top_p 0.8 / top_k 20, thinking off | vllm_serve
allenai/Molmo2-O-7B (molmo2) | Molmo2-O 7B (OLMo) | HF | caption family #3 (weight 0.875); targeted lineage-atom pass beside gemma4 | _serve_vllm.sh GPU 1 :8793 (trust-remote-code, eager) | greedy; Ø-only (refuses under instructions) | vllm_serve / vlm_molmo2
google/gemma-4-E4B-it (gemma4-e4b) | Gemma-4 small | HF | v1 caption instrument, superseded | caption_archetypes.py | — | vlm_gemma4
registry-only VLMs (Qwen3-VL-8B, InternVL3.5-8B, Qwen3.6-27B/35B-A3B, gemma-4-31B) | — | HF | listed in caption_archetypes.py / archive plan; NOT run in v2 | — | — | —

## Sparse autoencoders
sae_<tag>_m{16384,32768,131072}_k{32,64}[_seed] | TopK / BatchTopK Matryoshka SAE, unit-norm decoder, dead-feature resampling, Hungarian cross-seed stability | interrogation/sae.py, sae_fitpath.py, sae_match.py | scene/CLS concept dictionary — the atom vocabulary of the language leg | s39 regional atoms, s42, s43, s45 composition, cross-model match | D 4096/4096/1664/1024 → TopK k∈{32,64} over m; 20 epochs (→ convergence 09-15), n_train 9.25 M, 5-km-block holdout; primary m32768/k64 FVU 0.180 / 0.087 / 0.032 / 0.115 | dinotxt / baukultur_vpr, GPU
lattice8_vitl_m32768_k64 (e2/e20/e40 → converged e70/e80) | region-level TopK SAE over 8×8 ViT-L tokens | s36_region_sae.py (+ refit / epoch-curve / consensus drivers) | the element (region) atom inventory | s37_region_terms.py, s39h_vitl_naming.py, s45 cross-backbone view, Element Atlas | grid {16384, 32768} × k {32, 64} × seeds 0/1/2; fit 200 k frames × 64 cells; scored on all 1.06 B regions (267 GB); seed-stable atoms 74 → 717 → 1,114 (e2/e20/e40) | dinotxt env, GPU; REGION_SAE_BATTERY_CERTIFIED + PATCH_STREAM_CERTIFIED markers
4×4 check-arm SAEs | same trainer on ViT-L-pooled + Layer-A 7B/AIM/V-JEPA2 4×4 views | s36_region_sae.py GRID4 | three-backbone element cross-check | s36 link stage | 16384 / k 32, 3 seeds | dinotxt env
sae_match | pooled-standardised permutation matcher (BH q 0.01, GPD tail, LAP/OT diagnostics) | interrogation/sae_match.py | cross-model atom correspondence (7B×AIM, 7B×V-JEPA2, AIM×V-JEPA2, 7B×ViT-L) | _run_s35_crosscheck.sh, s36 link | S 1 M rows, n_perm 500 | marker pins sae_match + sae + rigor

## 3-D encoders (spatial leg)
utonia | Utonia point transformer, frozen 3-D SSL (Pointcept) | Pointcept/Utonia; tools/Utonia | PRIMARY spatial encoder — one embedding per scene / field cell / viewpoint read | encode_scenes.py, encode_windows.py, encode_ladder.py, record_stream.py | returns within R → 5 hierarchy levels + upcast 1224-D; bf16; 300 k-voxel budget; GridSample train-mode (seed per window) | spatial3d_cu128 (both cards; spatial3d = a different instrument)
sonata | Sonata, same-family frozen 3-D SSL control | facebook/sonata; tools/sonata | same-family control | encode_scenes.py --encoder sonata | 1088-D | spatial3d
concerto / concerto_large_outdoor | Concerto image-aligned 3-D encoder | Pointcept/Concerto; tools/Concerto | image-alignment probe | encode_scenes.py --encoder concerto | 1536-D | spatial3d

## Probes and clustering paradigms
s46 location probe | linear softmax on the capture-residualised frame embedding | s46_location_probe.py | discriminability regions (how identifiable a place is from one frame) | s44 F3 frame draw → Ward regions of the confusion profile | C = 10-km blocks ≥ 300 frames; 4 epochs; 20 % held out by whole cells + drive-disjoint | GPU
s51 STL probe | linear probe + MLP-512 ceiling + coordinates-kNN baseline | s51_stl_probe.py | recover the 39-type Swiss landscape typology from a frame | s52 novel-class discovery | 1.89 M labelled frames, 5 folds by 5-km block; 7B linear 0.368 / MLP 0.433 / kNN 0.719; ViT-L 0.320 | GPU
s49 STL cell probe | multinomial logistic + gradient boosting + coordinates-kNN | s49_persistence_stl.py | typology from the cell field (0.61 raw / 0.60 DINO pair / 0.44 F3) | content-regions Amendment 2 | cell axis position → 39 types, 5-km folds | CPU
s06 Leiden | graph community detection (snn_jaccard k 100, res 1.0) | s06_leiden.py | the reported ANCHOR partition — never a test | s07*, s13, s14 | 7B K 324 (AIM 422, V-JEPA2 392, ViT-L 297) | baukultur_vpr
s09 HDBSCAN | density paradigm over a GPU spanning tree (s09_gpu_mst.py) | s09_hdbscan_aux.py | co-equal density clustering | s07e consensus, s07h gate | full data, EOM/leaf | GPU
s07h spherical k-means | centroid paradigm (MiniBatchKMeans) | s07h_cross_paradigm.py | cross-paradigm support gate | confirm chain | ARI vs matched-Gaussian null | baukultur_vpr
s09c soft mixture | vMF mixture + diagonal GMM on the sphere | s09c_soft_mixture.py | the only paradigm with membership probabilities (transitions, ambiguity) | s07e consensus | K ∈ {K_ref, ½ K_ref, 2 K_ref} | baukultur_vpr
s09b FINCH | parameter-free hierarchical comparator | s09b_aux_comparators.py | secondary comparator (tolerated failure) | run_pipeline | — | baukultur_vpr
s44 / s45 / s49 contiguity-constrained Ward | spatial regionalisation on place cells | s44_content_regions.py, s45_geo_structure.py, s49_persistence_stl.py | the REGION deliverable (12 coarse F3 regions, 41 FD lineages; 53 variety zones as comparison) | Element Atlas registration, s47 profiles | K ladder + 4 validity tests (smooth-field null, split-half, cross-backbone, capture) | CPU; CONTENT_REGIONS_CERTIFIED.marker
s32 / s35 / s38 axis discovery | MAXVAR multiset CCA on PCA-whitened views + stepwise-deflated spatial-block permutation null (Winkler 2020) | s32_axis_discovery.py, s35_region_axes.py, s38_environment_axes.py | the shared cross-family axes (F3 30–35) and DINO-pair axes (FD 51–76) | s34 local axes, s43/s44/s45, naming | K as a curve, 0.8 convention, max_k 128 | AXIS_BATTERY / REGION_AXIS_BATTERY markers
bidirectional_model (JointModel) | dual-encoder image ↔ spatial-context field model (ClusterSoftmax, vMF mixture, MDN, OrderedLatent heads) | bidirectional_model/model.py, train.py; v1 model of record phase6_structured | p(location | image) field | V2_RETRAIN_PLAN.md — designed, NOT run in v2 | 4096→…→256 shared sphere, InfoNCE | GPU
facebook/mask2former-swin-large-mapillary-vistas-semantic | Mask2Former Swin-L semantic segmenter | HF | building / vegetation pixels for v_arch, v_texture channels (v1 bidirectional model) | extract_varch.py, extract_vtexture.py | crop → DINOv3-7B re-embed 4096-D | GPU
DINOv3-7B flora/texture teacher | frozen 7B prototype space over GBIF photos | same weights | texture-channel teacher (species → genus prototypes) | texture_encoder.py | (T, 4096) prototypes | GPU
facebook/sam3 | SAM 3 open-vocabulary segmenter | HF | causal-ablation battery: localise a concept, ablate, re-embed | ws3d_causal_ablation.py, _run_ws3d_v2.sh | 518 crop; score 0.4 / mask 0.5 | vlm_gemma4 env

## Diagnostics (never promoted)
UMAP | non-linear DR | umap-learn (+ rapids_umap env) | neighbour-preservation comparison + visualisation | s03b, s07c, s07f, s10 | raw normed or pca1024 front-end | baukultur_vpr / rapids_umap
PaCMAP | non-linear DR | pacmap | non-linear gain vs linear at matched dim | s03b, s07c | — | baukultur_vpr
PCA | linear DR / whitening front-end for MCCA | sklearn / torch | pca128/256/512(/1024) tags | s03_pca.py, s32/s35 | — | baukultur_vpr
persistent homology / MST / ID estimators / geodesics / curvature | ripser, GPU MST, TwoNN·DANCo·PH-dim·FisherS·Levina-Bickel | s07i, s09_gpu_mst, s07j/s07m, s07n, s07o, interrogation/{topology,curvature,hubness}.py | the continuum verdict (H0 giant component, gap ratio, ID 12–22) | geometry battery, confirm chain | full data, k 50 | GPU
interrogation/{cav,leace,ivica}.py | concept-activation vectors, LEACE erasure, IVICA | in-repo Tier-2/3 | causal / nuisance interrogation of directions | axes_nuisance_screen.py | direction-level | baukultur_vpr

# DATA SOURCES (not models)
## Image corpora (frozen v2 manifest 16,576,564 rows, EPSG:2056, key image_uid)
mapillary_expansion | 6,646,667 frames, new CH Mapillary thinned ~10 m, native fov | scrape → corrected/expansion tars → build_corrected_manifest.py
mapillary_pano_ch | 3,540,664 frames, 360° reprojected at fov90 | crop-fix lane
google | 3,083,084 frames, Street View panoramas re-downloaded, correct FOV | crop-fix lane (v1 vortex fixed)
apple | 1,939,784 frames, Look-Around faces reprojected in place | crop-fix lane
mapillary_sequence | 915,782 native camera frames (4.99 % fisheye gated) | native lane
flickr | 240,825 scene rows, geotagged CH photos | flickr_harvest → even_sample → fetch_pack → corrected-flickr tars
commons | 59,104 scene rows, Wikimedia Commons | harvest_wikimedia.py
bing | DROPPED in v2 (wrong cube layout) | excluded at manifest build
GBIF | 340,611 CH Plantae field photos, 3,679 species | gbif_flora_harvest.py → teacher labels only
## Terrain / point clouds
swissSURFACE3D (swisstopo) | national LiDAR floor; gen-1 ~15–20 pts/m², gen-2 25–40 incl. façade class | scene_cloud.py / encode_scenes.PointBlock → 3-D encoders
swissSURFACE3D Raster 0.5 m DSM + national 2 m DSM + swissALTI3D 2 m | raster rungs of the resolution ladder | record_stream.NationalRasters, scene_cloud.Rasters (R > 400 m ⇒ 2 m DSM)
Copernicus GLO-30 | 30 m DSM, far field / cross-border skyline | far rung beyond the national DSM
cantonal LiDAR (AG 85, GE ≥100, NE ~120 pts/m²; LU/SO/BL/JU 12–16) | denser near field (best-density rule) | sources_registry.json, _pull_cantonal.sh, class maps
swissTLM3D + SWISSBUILDINGS3D | roads / tracks / tunnels / buildings | geodata/, tunnel ground truth, road-density covariates
swissALTI3D tile CSV, dem_cache | DEM point sampling | geodata_enrich sidecars
## Indicators, typologies, administrative layers
LABES / BAFU | 36 landscape indicators (municipality / biogeoregion / raster) | labes_joins.py → labes_enriched.parquet; validation target only
STL — Landschaftstypologie Schweiz | 39 landscape types | geodata/STL → s20 concordance, s49, s51/s52; Element Atlas external layer
biogeoregions (6) · cantons (26) · altitude bands (8) | place-class layers | geodata_enriched.parquet → s39, s44/s45
BLN (162), ISOS, SchweizMobil / TLM Wanderwege | federal inventories + revealed-behaviour routes | GROUNDING_SOURCES.md (grounding proxies)
YFCC100M, ScenicOrNot, Place Pulse 2.0 | external human-grounding proxies (transfer only) | GROUNDING_SOURCES.md; not ingested
capture metadata (source, camera make/model, capture day, month) | the nuisance design matrix | ea_common.cell_fields within-cell residualisation before every probe / field

## Gaps flagged by the survey
- gemma4_26b is served only by _campaign_serve26.sh (both cards) and is excluded from the targeted pass.
- caption_archetypes.py lists registry-only VLMs never run in v2.
- bidirectional_model v2 retrain, SLFM and spatial stages 4–6 are designed only (code, no v2 weights).
