# Attention scene-graph campaign: measured eligibility and the paired input pilot (Goal 8; registered 2026-09-27 23:33; user directive 23:21 in DECISIONS)

This registers the two stages that precede any production launch of the landscape-attention scene-graph campaign
(`v2/landscape_attention_scene_graph_prereg.md`, `attention_graph_pass_prereg.md`, `attention_spatial_index_prereg.md`,
whose measurement settings stay frozen: ViT-L layers 6/12/18/24 with L12/L18 primary, nested depths 1/2/3 and the
eight-part store, fragmentation from labels, depth and head dispersion, MoGe-3 at 1,369 tokens and one refinement
step subject to certification, DINO.txt with the registered vocabularies and matched nulls, exact 8×8-to-patch area
overlap). **Population supersession:** the 2026-09-24 contract's population was every native row; the 2026-09-27
directive replaces it with every row that satisfies a *measured* eligibility rule, with no further sample cap.

## Reconciliation with the 2026-09-27 release

The release's compact population (E ≥ 8 under the frozen exterior mask v1, 15,902,406 rows) is the *currently eligible
population* against which every cutoff is compared. Its per-image 256-direction scores (exact atom space) serve stage 1
as a place-level description proxy from the same atoms; its region maps, direction atlas and concept atlas are analysis
strata and readers for the scene graphs, never selectors. Nothing of the release is reopened; the campaign's ledger,
stores and registrations are separate.

## Stage 1: measured image eligibility (`scripts/one_off/attention_eligibility_audit.py`; battery 3 checks)

**Units and definitions (fixed before reading results).**
- Rows: all 16,576,564 native rows; mask classes from the frozen bit stores (`primary_bits` = E, `confound_bits` = C,
  `uncertain_bits` = U, `invalid_bits`; `retained_regions` = E count). U count and E count are separate variables:
  every integer U cutoff 0–64 is crossed with E ≥ 8 / 16 / 24 / 32 / 48 / 64.
- Swiss analysis domain: the 1-km cells of the release lattice (EPSG:2056, E 2483–2834 km, N 1072–1300 km) covered by
  the STL typology polygons with a lake-type share below 0.5 (land cells). Rows outside the domain are counted but
  excluded from coverage shares. Scales: 1-km, 5-km and 25-km cells of the same lattice.
- Places: the registered adaptive quadtree (`v2/partition`, 40,594 cells over all rows).
- Independent capture: source × capture month × camera make/model (the manifest has no day or sequence for every row;
  a month-camera badge is the finest identity available for all rows; stated as a limitation).
- Source diversity: distinct sources per place. STL coverage: share of each type's occupied 1-km cells (types with ≥ 20
  cells). Ten frames per place is a descriptive count only.
- Reproduction target (U ≤ 4 & E ≥ 8): 5,760,258 images; 40,050 of 40,594 places; 36,970 places with ≥ 10 frames.

**Support requirement.** For each cutoff in {0, 2, 3, 4, 5, 6, 8, 12, 64} the eligible rows of every place are split
into two halves by independent capture (a deterministic permutation of capture ids), the half means of the z-scored
256-direction scores are compared by cosine, and the median and 10th percentile agreement are reported by captures per
half (1, 2, 3–4, 5–7, 8–11, 12–19, 20–29, ≥ 30) and by images per half. The **measured support** at a cutoff is the
smallest captures-per-half bin with median agreement ≥ 0.90 and 10th percentile ≥ 0.75 (a registered reading rule;
if no bin reaches it the table is reported without a requirement). Geographic adequacy at a cutoff = places and land
cells reaching twice that support. This proxy uses the direction scores of the same measured atoms, not scene graphs;
the graph-level check is re-run on the pilot and, after launch, on the production graphs.

**Selection rule.** The strictest U cutoff (with E ≥ 8) at which (a) the split-half agreement at the measured support
is not lower than at the next looser cutoffs (graph reliability does not fall) and (b) the share of land cells and
places reaching the support is within 2 percentage points of the E ≥ 8 population's share (coverage does not fall
materially). Neighbouring cutoffs (± 1, ± 2) and the E thresholds are shown as sensitivities. If no cutoff satisfies
both, the tradeoff is reported and no threshold is invented.

Outputs: `attention_lane/eligibility_20260927/{rows.npz, sweep.parquet, sweep_by_stl_type.parquet, support.parquet,
place_*.npy, cell1_*.npy, maps/, index.html}` with stage receipts.

## Stage 2: paired input pilot on 1,000 identical photographs (design; code to follow the stage-1 reading)

- **Sample:** 1,000 rows drawn from the stage-1 candidate population, stratified by the eight sources (125 each) and
  within source by U level (0 / 1–2 / 3–4 / 5–8), E level (8–23 / 24–47 / 48–63 / 64 intact controls), mask topology
  (E cells connected vs fragmented, from the 8×8 bitmap) and real mixed scenes (C ≥ 8); deterministic hash order; a
  calibration half and a held-out half separated by place and capture (no place or capture in both).
- **Arm A (original + filter):** ViT-L and DINO.txt on the original 518-px view; partitions, node support, vector pooling
  and reported relations restricted to patches whose area overlap with E cells is ≥ 0.5 (exact rectangle overlap).
- **Arm B (covered input):** the same photographs with non-E pixels covered before the forward pass, same E support.
  Fills tested: per-image mean colour, dataset mean grey (ImageNet mean), Gaussian blur of the excluded region, and
  random-noise fill; one fill per pass, the mean-colour fill as the reference arm.
- **Shared:** MoGe-3 on the originals at t1369_r1 (after certification) summarized over retained support for both arms.
- **Measures:** preservation of visible exterior parts (partition agreement on the common E support: adjusted Rand and
  boundary F-measure between A and B labels at each depth and layer); preservation of term associations (rank
  correlation and top-10 overlap of DINO.txt terms per matched node); excluded-content leakage (share of a retained
  node's attention mass and aligned-vector variance attributable to non-E patches in arm A; for arm B the residual
  similarity of retained nodes to the covered content's own vectors); attention stability on common support (cosine
  of CLS→patch attention over E patches, head dispersion); fill-boundary artifacts (nodes whose support hugs the fill
  boundary, boundary-patch attention excess vs interior, sensitivity across fills); photographs with counterexamples.
- **Decision rule:** original + filter stays the engineering baseline; covered input is promoted only if it preserves
  parts and terms (agreement ≥ the split-half reliability of arm A itself on the calibration half) *and* reduces leakage
  on the held-out half without fill-boundary artifacts above the interior rate; otherwise the tradeoff is recorded and
  production selection stays unresolved.

## Execution notes (2026-09-27)

- Stage 1 ran twice: the first domain definition excluded lake-majority cells from the row counts; the registered
  definition (STL-covered cells, lakes included; land cells for area shares) reproduces the preliminary numbers
  exactly. A variance-weighted (√λ) agreement statistic was added as a sensitivity beside the registered z-scored
  cosine; both are reported, the selection rule is applied under each.
- Pilot sample: drawn inside five archives per source because photographs are read by streaming whole archives;
  fragmented-mask quotas are met where the source has them (Google 3, Commons 10, Flickr 5 of 20).
- Pilot extraction: the E support uses the exact (1089 × 64) area-overlap matrix between the 33 × 33 patch grid
  (CP.EDGES) and the 8 × 8 cell rectangles; six arms share one forward batch; the arm-A 8 × 8 pooled aligned vectors
  are compared with the frozen stream sidecar (smoke: median cosine 0.99994). Part attention uses the corpus pass's
  reference pooling on arbitrary members; the adjusted Rand index is computed in numpy (no scikit-learn in the
  attention environment).
- DINO.txt in the pilot scores nodes against a *validation* reference (arm-A nodes of the calibration half), never
  the production reference; term preservation is a within-pilot comparison between arms.
- MoGe-3 t1369_r1 certified 23:45 (cfg sha 68bf00a3…, identical to the registered value); `corpus_pass.py` pinned to
  r1 with the r1 DIODE profile (source sha 10230d5a…) at 23:51; its battery re-run follows.

## Production modules (built 2026-09-28 01:13–01:20 after the pilot's decision; code `graph_pipeline/attention_lane/scene_graph_*.py`)

- **Ledger** (`scene_graph_ledger.py`): one row per native row with identity, mask classes, the rule's verdict and an
  exclusion reason (too few E, too many U, outside the Swiss domain, invalid); rules U4E8, U8E8, E8.
- **Extractor** (`scene_graph_pass.py`): the pilot's arm A as production — original 518 view, E support by exact overlap,
  nested Lanczos cuts to depth 3 on the support, int8 aligned / raw part vectors, CLS attention per head, part-to-part
  attention with head dispersion, non-E attention share per part (leakage, stored), boundary share, the atom join
  (top-16 convenience summaries plus the assembler's complete atom-cell association table; masses by corrected role), MoGe-3 r1
  cell medians/normals and full-pixel, >=50%-valid per-part distance / tier / scaled log-depth dispersion; camera/gravity/horizon and removed attention shares; per shard: atomic `.npz`, identity sidecar with
  a status for every eligible row, sha256 receipt; resumable per shard; stream identity cosine per row.
- **Words** (`scene_graph_words.py`): pass 1 moments per stratum key over all nodes of all shards, pass 2 exact running
  top-k term-node cosines per key and family (real vocabulary and null dictionary); scores per node with
  `corpus_pass.score_nodes` semantics; the node null from full-population moments (stated difference from the
  20,000-node sample of the old reference).
- **Assembler** (`scene_graph_assemble.py`) and **verify** (`scene_graph_verify.py`): corrected 09-28 under the repair
  amendment in `landscape_attention_scene_graph_prereg.md`. Horizon/orientation are measured where applicable,
  unavailable evidence has a per-image reason; implementation absence is a failing schema condition. Complete atom
  associations, shared terms, context and fingerprints are required. Smoke success never means corpus completion.
- **Driver** (`_run_scene_graph_campaign.sh`): refuses without the explicit go, the rule, a mounted root with the
  projected space plus keep-free, all battery receipts, the r1 certification, the smoke verification, the expected
  GPU mapping and idle cards; splits shards across both cards; every stage resumable.

## Launch gates carried forward

MoGe-3 t1369_r1 certification and pin; identity sidecar and atom join; streaming full-population DINO.txt reference;
storage and runtime re-projection for the selected population; memory gate, GPU mapping checks and scheduling rules;
an explicit launch go. The production population is every eligible image, without a sample cap.
