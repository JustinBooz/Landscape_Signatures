# Full-resolution Biel pilot: data, extraction and training contract (draft 2026-09-30 17:30; Goal 11; benchmark `outputs_v2_vitl/attention_lane/native33_bench_20260930/bench.json`; nothing launched)

This contract fixes what the 33 × 33 generation stores, how identities and preprocessing are pinned, how the new Biel atom
dictionary is trained and checked, how the 8 × 8 and 33 × 33 generations are compared without confounding, and what it
costs. Every number marked *measured* comes from the bounded benchmark (256 Biel rows, RTX 4090, `dinotxt` env); every
number marked *projected* is a formula on the acquisition snapshot and is recomputed when `coverage.json` is frozen.
Production extraction and atom training are not launched by this document.

## 1. Measured facts (bench.json)

| quantity | measured |
|---|---|
| native tokens per 518 crop | 1,089 (33 × 33) aligned (dino.txt space) and 1,089 raw backbone tokens, 1,024-d each |
| storage per image, int8 per-token max-abs + fp16 scale | 1.117 MB per token set; 2.235 MB for aligned + raw; fp16 doubles it |
| int8 fidelity vs fp32 | aligned cosine median 0.99994, min 0.99927, p1 0.99976; raw median 0.99986, min 0.99952 |
| throughput, batch 16, one card (three runs) | fp32 33.0–34.1 img/s (peak 4.86 GB); tf32 42.2–43.9 img/s; bf16 67.2–71.3 img/s (peak 5.12 GB) |
| preprocessing identity | **256 / 256** decoded crops hash-identical (CHW uint8) to the city store's `pixel_sha256` when decoded with the extractor's own loader (shortest edge to 518, centre crop); a first pass with a plain resize mismatched the 6 native Mapillary frames, which fixes the rule: geometry reuse only through the extractor's loader |
| exterior mask | stored at 8 × 8 cells (mask v1); patch support = fractional overlap ≥ the extractor's threshold; on this Apple-heavy sample E share 0.99 mean, 0.97 p10; **12.2 % of E patches are boundary patches** (a non-E 4-neighbour) whose support is uncertain at the 15.7 px patch scale |
| dense attention over native tokens | 1,089² × 4 heads = 4.7 M floats per layer per image (19 MB fp32): not storable and not needed; 121 tokens (3 × 3-patch cells) = 0.23 MB, 64 tokens = 0.07 MB |

The tf32 precision was adopted for the certified 8 × 8 stream after its own rule (cosine ≥ 0.999 median, ≥ 0.995 min against
fp32); the same rule is re-run on the first production shard before tf32 is used here. The pooling identity against the
certified 8 × 8 stream was not compared in this run (stream shards for the sampled stems were not resolved by the index
lookup); it is a required check on the first production shard (33 → 8 fractional-area pooling of the native aligned tokens
must reproduce the stream's regions at cosine ≥ 0.999).

## 2. What the generation stores (per image; shards of ≤ 2,000 rows; atomic write; rows.json last; index in `outputs_v2_vitl/`)

- Identity: `image_uid`, `global_index` (existing rows) or the acquisition ledger's `(source, source_id)` (new rows),
  `pixel_sha256` of the CHW uint8 518 crop, `jpeg_sha256` of the source bytes, crop version, preprocessing hash (loader +
  ImageNet norm + bicubic 528 + patch 16, one string), model shas (backbone, head), precision, code sha.
- Aligned tokens 1,089 × 1,024 int8 + fp16 scale; raw tokens likewise **only for the fit sample and the evaluation rows**
  (the raw tokens' use is the new atom dictionary and a raw-vs-aligned check; storing them for every row doubles storage
  for no consumer yet) — decision point A.
- Global 2,048-d and raw CLS fp16 (as the stream).
- Exterior support at 33 × 33: fractional overlap share per patch (uint8 / 255) from mask v1, the boundary flag, and,
  when a patch-level classifier exists, its class per patch (versioned separately).
- Geometry: reused from the city store (MoGe-3 33 × 33 depth, validity, normals) **only where `pixel_sha256` matches**
  (250 / 256 on the sample); otherwise recomputed under the certified refine-1 configuration; the reuse decision is recorded
  per row.
- Attention: nothing dense. Cell tokens of 3 × 3 patches (121 per image) carry the model; pooled CLS→cell and cell→cell
  attention of the frozen backbone only at that level if the attention lane needs it (separate contract).

## 3. Streaming, sharding, checkpoints, dependency validation

The extractor is `extract_vitl_patch_stream.py`'s tower and decode path with a native-token writer (the certified 8 × 8
writer is not modified; the new mode is a sibling command with its own rows.json fields). Shards are claimed with the
existing lock, written to a temp name, renamed; a shard is complete only when rows.json records N rows, the shas and the
contract version; the memory-gated queue is the only entry; one card at a time for extraction; the tar is streamed once
per shard (never per row). Dependency validation before any consumer reads a shard: model shas, preprocessing hash, code
sha, ledger version, mask version, geometry source (reused / recomputed) per row.

## 4. New Biel atom dictionary (native 33 × 33, ViT-L frozen; registration to be completed before training)

- Training tokens: aligned native tokens of E patches (support share ≥ 0.5, boundary patches excluded from the fit but
  scored) from the expanded Biel collection, sampled with balance over source, capture year and 500 m block (no source
  above 40 % of the fit tokens; no block above 2 %); the exact fit sample list is written and hashed.
- Capacity and sparsity sweep: dictionary sizes {4,096, 8,192, 16,384} at top-k {16, 32} (the 8 × 8 dictionary has
  32,768 atoms over 1 billion tokens; Biel supplies about 10⁸ E tokens, so capacity is registered as a sweep, not
  assumed); the choice is made on the held-out reconstruction and dead-atom share, never on downstream tests.
- Convergence: reconstruction on a held-out block set must not improve by more than 0.5 % over three consecutive
  checkpoints 20 % apart (a rule, not an epoch count).
- Hold-outs: held-out blocks (10 %), held-out captures (every image of 10 % of sequences), one held-out provider.
- Reproducibility: two seeds; atoms matched by Hungarian assignment on cosine; the share of atoms matched above 0.9 is
  reported; atoms are new identities (`biel33_v1:<index>`) with their own interpretation checks (DINO.txt terms, spatial
  activation, provider concentration); the 8 × 8 atoms are comparators only.
- Nothing about atoms is a landscape claim; the same words / location evidence rules as the 8 × 8 dictionary apply.

## 5. Comparison design (matched images, identical partitions; the corrected evaluation generation as the instrument; one factor per contrast)

| arm | tokens | dictionary | images | architecture |
|---|---|---|---|---|
| A (reference) | 8 × 8 cells (64) | existing 32,768 atoms | the 30,000 identity-verified Biel rows of the crop cache (2026-10-01 00:31: the 7,824 Mapillary-expansion rows could not be cached with pixel identity in time; they join when cached from the tars) | experiment-2 encoder |
| B | 3 × 3-patch cells (121) pooled from the native tokens | existing atoms applied to the pooled cells | same 30,000 | same |
| C | 3 × 3-patch cells (121), the same pooling | **new Biel atoms** applied to the same pooled cells | same 30,000 | same |
| D | native 33 × 33 tokens (1,089) | new Biel atoms | same 30,000 | **the same global-attention encoder** (dense attention computed in the forward pass, never stored; user 2026-09-30 23:37: the C–D contrast must not change resolution and architecture together) |
| E | as D | as D | expanded collection (all downloaded rows) | same |
| F | as D | as D | same 30,000 | one architecture or objective change at a time: F1 local attention; F2 the twin-discrimination objective (arrangement-reassigned twin pushed away, content-replaced twin as the comparator); F3 the relational-pattern layer trained jointly |

**Common yardsticks across arms (registered 2026-10-01 03:52, before any cross-arm number is read).** The arms differ in
their cell grid (64 / 121 / 1,089), so a withheld-cell head score is defined per grid and is reported per arm but **never
contrasted across grids**. Cross-arm contrasts use only grid-independent measures on the identical test rows: (a) the
image-code ridge probe to the **8 × 8 depth targets** of the same photographs (the scene code is grid-free; the targets come
from the 8 × 8 token cache for the same global_index; one training-derived per-cell mean), (b) the withheld-relation probes
on the eight part pairs, (c) the perturbation sensitivities of the scene code (arrangement reassignment, content and geometry
replacement over the inter-scene median), (d) the recurring-pattern tests (reproduction, dependence, stability), (e) retrieval
agreement in the inspection pages. A post-hoc stage computes (a) for every finished arm from its saved full model
(`eval2/common_targets.py`); the paired block bootstrap runs over the shared test blocks.

Contrasts: **D − C isolates resolution / pooling at identical dictionary and architecture**; **C − B isolates the dictionary at identical tokens** (both arms see the same 121 pooled cells; only the atom
code differs); **D − C isolates pooling / resolution at identical dictionary**; **B − A isolates the change from 8 × 8 to
121 cells with the old atoms** (with the caveat that the old atoms were fitted on 8 × 8 pooled tokens and see a different
token distribution at 3 × 3 cells; reported as such); E − D isolates images; F − E isolates architecture. Partitions: the
experiment-2 blocks and buffer, extended to new rows by the same block ids; test rows of A are test rows of every arm; new
rows never enter the test of arms A–D. A gain is attributed to a factor only when its own contrast carries it; no reading
combines contrasts.

## 6. Costs (projected; recomputed from the frozen acquisition snapshot)

Let N be the number of 518 crops to extract (existing 37,824 eligible Biel rows + new downloads; one Look Around or Street
View panorama yields the reprojected crops of the existing convention, 4 headings at 90° unless the ledger says otherwise).
Extraction time ≈ N / (44 img/s) at tf32 plus decode I/O (the spinning archive delivered about 3–5 img/s in the city
extraction; new downloads should be packed on an SSD or read once into a fast cache). Storage ≈ N × 1.12 MB (aligned int8)
+ fit-sample raw tokens; with the current free space (root 128 GB, DISK_3 175 GB, EXTERNAL_3 352 GB, DISK_2 84 GB, Data_1
844 GB spinning), N above about 120,000 needs either a placement decision (spinning drive for the token store, read
sequentially) or aligned-only storage. Atom training, from the measured 8 × 8 region fit (`region_sae/lattice8_vitl_m32768_k64_s0_conv/summary_e*.json`:
n_train 11,940,864 tokens, batch 8,192, 10 epochs ≈ 4,500 s per seed with three seeds sharing one card ⇒ ≈ 27 k tokens/s per
seed shared, ≈ 80 k tokens/s for a card alone; cooled at epoch 139–149): at the registered 10⁸-token fit sample one epoch is
≈ 21 min on a card alone and a 150-epoch fit ≈ 52 card-hours; the §4 sweep (6 configurations × 2 seeds) is ≈ 620 card-hours
≈ 13 days on both cards. At the 8 × 8 budget (12 M tokens, 1.3 % of Biel's ≈ 9 × 10⁸ E tokens) a fit is ≈ 6 h and the sweep
≈ 1.6 days on both cards. (The earlier '2–4 card-days' figure here was not derived from a measurement and is withdrawn,
2026-09-30 19:53.) The fit-sample size and the sweep width are therefore launch decisions, measured on the first configuration.

## 7. Launch configuration (proposal, 2026-09-30 19:01; values marked † are read from the acquisition receipts at the end of the
fetch and re-stated before launch; nothing here is launched)

| item | proposed value | source of the value |
|---|---|---|
| N per source (post-audit, re-stated 2026-10-01 13:05 from the receipts and `eligibility_exclusions.parquet`; `v2_data/biel_acquisition_20260930/launch_counts_20261001.json`) | Apple 262,556 (65,639 panoramas of 2021 × 4) · Google 126,392 (31,598 × 4, fov90) · Mapillary 6,925 (lens-corrected; 527 + 322 excluded, user 13:07) · Flickr 10,398 · Commons 1,468 · Panoramax 184 (after the EXIF render step) · **Bing 153,204: kept only if it passes the usability rule registered 13:07 (DECISIONS), else cut; no re-download** · GBIF 4,355 teacher images (never crop rows) · existing rows 37,824 (no overlap with the new imagery) | receipts + eligibility list |
| N total | 407,923 new crops without Bing, 561,127 with Bing; plus the 37,824 existing rows | same |
| storage placement | **DECIDED 2026-10-01 15:11 (user): `External_1/landscape_signatures/biel_expansion_tokens/` — 1 TB NVMe over USB 10 Gb/s, exFAT, 939 MB/s write / 1.1 GB/s read, 883 GB free; both variants fit.** Earlier state: aligned int8 tokens 455.6 GB without Bing (626.8 GB with): only Data_1 (755 GB free at 13:05, spinning exFAT, also holds the crops) or EXTERNAL_3 (352 GB, spinning exFAT) can hold them; SSD free space (root 116, DISK_1 122, DISK_2 84, DISK_3 78 GB) suffices for a read cache of the crops but not for the token store → **decision required**. Raw tokens: fit sample only (§2, decision A) | df |
| precision | tf32 (43 img/s) unless the shard-1 rule fails (bf16 tokens against fp32 on 2,000 rows: cosine ≥ 0.999 on 99.9 % of tokens; then bf16 at 69 img/s) | §1 |
| mask version | v1 (8 × 8) mapped through the 33 × 33 overlap matrix; the E-support share threshold 0.5 per patch; boundary patches scored, excluded from fits | §1 |
| geometry reuse | only where the extractor's own decode reproduces the stored pixel sha (256/256 in the bench); every reused row carries the sha match in its receipt; mismatches re-run the geometry | §1 |
| fit sample | balanced over source × capture year × 500 m block (no source above 40 %, no block above 2 %), 10⁸ E tokens target, list written and sha-hashed before the first fit | §4 |
| sweep grid | dictionary sizes {4,096, 8,192, 16,384} × top-k {16, 32}; the first configuration (8,192 × 32) measured for wall-clock before the sweep is committed; convergence rule §4 | §4 |
| partition file | experiment-2 partition (`place_eval_v2`: 500 m blocks, 15 m buffer, pixel-sha dedup) extended to new rows by block id; test rows of arm A are the test rows of every arm; new rows never enter the test of arms A–D | §5 |
| card and queue | extraction on card 1 (card 0 is the display card; long kernels are watchdog-killed), through `_gated_run.sh`; one memory-heavy lane at a time | memory rules |
| expected wall-clock | tokens 407,923 / 43 img/s ≈ 2.64 card-hours (3.62 with Bing) when read from an SSD cache; **new crops have no city-store row**, so mask v1 (exterior support) and MoGe-3 33 × 33 depth (refine 1) must be computed first (the extractor copies them only from the store); their throughput is not on record → measured on a first shard of 2,000 crops per source before the full run; atom sweep per §6 (measured on the first configuration) | §1, §2, §6 |

**Arm D measured cost (2026-10-01 10:24, two-shard smoke, card 0, 4,000 rows, one epoch):** training 13 s per epoch on 2,560
rows (≈ 96 s per epoch at the matched set's 18,890 training rows, ≈ 40 min per 25-epoch condition), evaluation ≈ 200 s per
800 test rows (≈ 25 min per condition on 5,919), baselines 18 min on 4,000 rows (≈ 2.3 h on 30,000), 19 GB of card memory
for the dense 1,089² attention. Projected full arm D on the 30,000 rows: ≈ 6 h training + 3.7 h evaluation + 2.3 h baselines
+ ≈ 2.5 h dictionaries / patterns / refits + ≈ 12.6 h for three provider hold-outs ≈ **27 card-hours on card 0** (card 1
cannot hold it beside the dictionary fit). Not launched: the cost is presented for the decision; the main run without
hold-outs would be ≈ 14 h.

Open before launch: the two decisions above (token-store placement, read cache), the retrieval-evaluation question wording
(`biel_retrieval_evaluation_contract_20260930.md` §3), the corrected experiment-2 evidence, and the arm-D run (27 card-hours).


**Arm D launch (2026-10-01 13:23; user "go" 13:19).** Exact configuration: `_run_armD.sh` through the gated queue (unit `biel-armD`).
Dataset `tokens_native.py --dict biel33` on all 15 cache shards (card 0) → `tokens_native_biel33` (memmap, grid 33). Main run:
`run_experiment2 --tokens tokens_native_biel33 --out exp2_biel_native33_biel33_20261001 --city biel --seed 20260930 --epochs 25
--population city --rows-file matched_rows_30000.txt --device cuda --holdouts ''` on card 0. Hold-outs: the same arguments with
`--skip-main --holdouts apple,google,mapillary_expansion --holdout-conditions full,content_nuisance,geometry_only,nuisance_only` on
card 1, started once arm B's hold-out unit has ended and ≥ 30 GB of host memory are free. Both processes write one binding; the
resume check accepts the second because code, configuration, rows and token identity are identical. Peak host memory of both is
recorded in the log. After both: `--patterns-groups`, `--bottleneck`, `--provider-signal`, `--relations-only` on CPU, the freeze,
then common targets (8 × 8 and 33 × 33) and the contrast over A, B, C, D once arm C has its summary. Expected ≈ 20 h wall-clock.


**Arm D training cost by width (measured 2026-10-02 14:10–14:12, card 0, one epoch of the full condition on the 18,890 training
rows, stop rule v2 validation included; `eval2/time_condition.py`).** Width 64: 76 s per epoch, 11.1 M parameters, peak card memory
4.6 GB allocated (5.5 reserved). Width 128: 150 s per epoch, 20.4 M parameters, 5.2 GB (6.0). S1b arm D at width 64 converged at
best epoch 43 of 52 (72 min of training); at width 128 the arm B models converged sooner (best epoch 24 / 16 against 30), so an
arm D run at width 128 is about 1.5–2.2 h of training plus about 1 h of evaluation and diagnostics.
