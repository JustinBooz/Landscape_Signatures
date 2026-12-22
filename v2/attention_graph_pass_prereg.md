# Attention graph: the registered single-read corpus pass

**REGISTERED 2026-09-22; all-corpus semantic-coverage amendment 2026-09-24; not launched**

**Active population confirmed 2026-09-24:** the downstream landscape-attention campaign covers the
complete 16,576,564-row corpus. Landscape atoms center graph discovery and interpretation but do not
select images. The all-row population and dense writer below are therefore the active extraction base,
with explicit failures retained. Smaller stratified sets are validation/review tools only. The scene-graph
join and analysis contract is [`landscape_attention_scene_graph_prereg.md`](landscape_attention_scene_graph_prereg.md);
the registered ViT-L cut, vector and MoGe-3 settings remain unchanged. DINO.txt word coverage is amended to
depths 1/2/3 on every frame. The 09-24 user correction also removes the fit sample from CSLS/null calibration:
reference statistics must be streamed over all successfully extracted nodes. The current sampled-reference word
implementation is therefore superseded and launch-blocked pending rebuild and certification.

## Registered instrument

**In one line.** One pass over all 16,576,564 photos that records how the frozen DINOv3 ViT-L backbone splits each photo
into its own parts, where each part sits in the scene, and two stored vectors per part, then ranks words against those
vectors automatically at the end.

**What the run does** (§2 to §7)
- Reads each photo once. The backbone with its DINO.txt head and MoGe-3 (depth and surface directions) both use that one
  decoded 518 × 518 crop.
- At layers 6, 12, 18 and 24 it splits the photo into the backbone's own parts (nested two-way cuts, at most 8 parts per
  layer, Lanczos solver).
- For every part it records: how strongly it attends to the other parts and the dispersion over its 16 heads; left or
  right; above or below the horizon on
  the faces rendered level (Google, Apple, both Mapillary panorama sources); near, at the 30 m boundary (24 to 37.5 m)
  or far; what hides what; which way its surface faces; its MoGe-3 distance in metres with an error tier; and log-depth
  MAD and IQR. Fragmentation and piece geometry are derived exactly from the stored labels.
- It stores two vectors for every part at every layer (the raw backbone vector and the DINO.txt text-aligned vector) and
  MoGe-3's 33 × 33 depth and surface grid.
- At the end it ranks words for every stored part at depths 1/2/3 against the text-aligned vectors: the caption vocabulary (13,460 terms, bare and templated)
  and an open vocabulary (114,565 entries, bare, unfiltered). Hubness-corrected (CSLS), with two matched nulls. The result
  is a ranking, never a name. Used for analysis only, never published.
- It selects, thresholds and names nothing beyond the ruled bands.

**What it stores** (§4), amended 09-24: approximately **1,488.2 GiB (1.598 TB)** in six output families. Raw vectors
507 GiB, aligned vectors 507 GiB, graph and spatial index 106.6 GiB, MoGe-3 grid 101 GiB, words about 266.4 GiB,
optional validation-row list 0.1 GiB. Words cover all 56 nodes (four layers × 2/4/8 parts) of every extracted photo. The
`project` command must replace these arithmetic estimates with a current placement receipt before launch.

**Where: not decided yet.** Placement is not part of the instrument, and the driver will not start without it. The
09-22 placement proposal is historical after the 09-24 all-depth word amendment: the words family grows by about
150.3 GiB. Run `project` and the read-only placement search again against current mounts/free space; no earlier layout
or shortfall is a current proposal. If a drive reaches its margin, the pass stops safely with code 77.

**How long and what it costs** (§5)
- The former 4.9 to 5.6 day projection used refine 0 and is now historical. Runtime is recalculated from the registered
  1,369-token / refine-1 measurement after the caption backfill frees a card.
- Then the full-corpus reference prepasses and word scoring. The former 1 to 3 hour estimate covered the sampled
  reference and is void; runtime must be measured and re-projected after the streaming implementation is certified.
  A final check re-reads everything (historical estimate: about 1 to 2 hours).
- About 40 GB of host memory through the memory-gated queue (estimate). No other job runs on either GPU during the pass.
- Earliest start: after the scene caption backfill (about Thu 09-24).

**The rulings it rests on** (all in [`DECISIONS.md`](DECISIONS.md) §1, 2026-09-21)
- 15:32 (confirmed 15:36): the frozen backbone's own attention, not the SAE atoms. 17:51: "remove sam".
- 18:52: the spatial index ("mostly right"). 19:05 / 19:09 and 19:24: MoGe-3 is the only depth model. 19:35: the same
  settings for the external check.
- 20:46:22: MoGe-3 at 1,369 tokens; read each photo once. The 09-22 correction changes refinement from 0 to 1 and
  requires re-certification. 20:51:30: the ×1.25 band (24 to 37.5 m); the pass runs after the backfill.
- 20:56:13 and 20:58: store the node vectors; word scoring is the pass's last automatic stage. 21:16:07: open vocabulary
  allowed in the word stage.
- 21:37:24: keep MoGe-3's grid; metric depth, controlled by its measured error. 21:42:15: metric distance tiers; the
  field of view (FOV) from Mapillary's lens estimates.
- 23:13:39: full layout; open vocabulary not filtered; all four defaults (Lanczos, CSLS, bare open terms, orientation
  against gravity). Corrected 09-22: use recorded gravity where it exists, MoGe-3-estimated up otherwise.
- 09-22 CPU-pilot registration: retain layers 6/12/18/24 and depth 3 / eight parts; derive fragmentation from labels;
  store log-depth MAD/IQR and head dispersion; do not add the depth-4 / 16-part or PQ-insurance stores.
- Standing: 10:10, nothing bulk goes on exFAT again.

**Still required before launch, but not open instrument choices:** the held refine-1 accuracy/runtime re-certification;
an updated real/GPU smoke of the now-built recorded-Apple-gravity branch; completion of the
scene caption backfill; store placement; free cards; and a separate explicit launch go. The driver checks these
conditions and refuses early where the evidence or configuration is not yet present.

---

Written 2026-09-21 and registered 2026-09-22 after the four CPU design pilots. The registered CPU amendment is built in
`corpus_pass.py` (code sha1 `73a266807c9e452dd517711bebcf2175b1afdea1`, config sha1
`4a363690dc8b745fce000f88f120a264920023e2`) and passes 80 of 80 CPU battery checks for the 09-24 all-depth
extraction amendment. That certificate does not cover the subsequently required full-corpus word reference.
Nothing is queued or running in
this lane. The corpus pass runs only after all pre-launch gates above and a separate user go. Rulings it follows, in
[`DECISIONS.md`](DECISIONS.md) §1, 2026-09-21:
- **15:32** (the frozen backbone's own attention, not the SAE atoms);
- **17:51** ("remove sam");
- **18:52** (spatial index, "mostly right");
- **19:24** (MoGe-3 the only depth model);
- **19:35** (the same settings everywhere);
- **20:46** (MoGe-3 corpus setting; read each photo once);
- **20:51** (×1.25 band confirmed; run after the backfill);
- **20:56** (store DINO.txt node vectors, score words later), approved at **20:58** ("yes. lets go.");
- **21:16** (the word stage may rank an open vocabulary);
- **21:37** (MoGe-3 grid kept; metric depth under measured error);
- **21:42** (metric distance tiers; FOV from Mapillary lens estimates);
- **23:13** (full layout; unfiltered open vocabulary; Lanczos, CSLS, bare open terms, orientation against gravity);
- **2026-09-22 10:53 / current registration** (known gravity when recorded, refine 1, depth dispersion and the tested
  four-layer / eight-part storage decision).

The spatial index itself is in the companion registered instrument
[`attention_spatial_index_prereg.md`](attention_spatial_index_prereg.md). Code is cited as `corpus_pass.py:<line>` for
`graph_pipeline/attention_lane/corpus_pass.py`; line numbers in older prose are historical anchors and may have shifted.

## 1. Purpose

For every photo in the corpus (16,576,564 frames), record how the frozen DINOv3 ViT-L backbone groups the photo at four
depths of the network:
- its own parts;
- how strongly the parts attend to each other;
- where each part sits in the scene;
- two stored vectors per part (the raw backbone vector and the DINO.txt text-aligned vector), so that words can be
  attached afterwards and anything else can be recomputed without reading the photos again.

Words come from two vocabularies, each sha1-stamped:
- the measured caption vocabulary (verbatim);
- for this word stage only (21:16), an open vocabulary (§7), not filtered (23:13 (2)).

Words are always a ranking against matched nulls, never a name. They are used for analysis only and never published (the
website freeze and the public-copy rules stand). The pass selects, thresholds and names nothing.

## 2. The pass, stage by stage

Both cards, one worker per card. Each photo is read and decoded once.

1. **Decode.** The patch stream's own reader: its 2,028 shards in its row order, tar members read in sequence, shortest
   edge to 518 px (bicubic), centre crop 518 × 518. One decoded crop feeds stages 2 and 3. The same read also picks up
   each Mapillary frame's `meta.json` for its lens FOV (`corpus_pass.py:1989` `prefetch_tar`, `:692` `lens_fov`).
2. **Backbone + DINO.txt head (GPU).** The certified bridge model: DINOv3 ViT-L/16 (LVD-1689M) plus its 2-block
   text-alignment head. It uses the stream's preprocessing (ImageNet norm, bicubic 518 → 528, 33 × 33 = 1,089 patches) and
   the stream's tf32 precision. At layers 6, 12, 18 and 24 a hook captures q and k after RoPE from the block's own qkv, as
   the quick look did (`corpus_pass.py:1114` `Tower`, `:1137` the hook). Checked there against the fused output:
   relative error about 1e-6.
3. **MoGe-3 (GPU).** The registered target: 1,369 tokens, one refinement step, fp16. Everything else stays pinned in
   the reliability instrument (`MOGE_CFG`, called exactly as `run_moge`, batch 1). Its accuracy/runtime re-certification
   is a hard pre-launch gate.
   - **Field of view.** It is given to MoGe-3 where it is known, else MoGe-3 estimates it (`corpus_pass.py:668`
     `frame_geometry`; FOV source recorded per frame). Known means:
     - the manifest FOV (apple, google, mapillary_pano, mapillary_pano_ch);
     - else, for Mapillary sequence and expansion frames, the frame's own lens estimate from its `meta.json`, when the
       lens status is *estimated* or *imputed* (21:42).
   - **Precision.** Each MoGe-3 call runs under torch's default precision flags (matmul tf32 off), as the reliability
     test ran. It does not inherit the tower's tf32 (`corpus_pass.py:1251` `moge_precision`).
   - **Up estimate.** MoGe-3's normals also give the photo's up direction, which the surface orientation is measured
     against (23:13 (3d); §3).
4. **Graph building.** Per photo and layer, in a pool of single-thread CPU worker processes fed through shared memory
   (`corpus_pass.py:1447` `CpuPool`, `:1329` `cpu_stage`):
   - the affinity;
   - the nested cuts with the Lanczos solver (23:13 (3a); `:430` `fiedler`, `:460` `nested_cuts`);
   - the spatial index, including the up estimate and the gravity frame (`:787` `spatial_frame`).

   Back on the card once the parts return (`:1360` `attach_stage`):
   - the attention between parts, recomputed from the captured q and k with tf32 off;
   - the two vectors of every part of every layer (§3).

   Tokens, attention matrices and MoGe-3's pixel maps exist in memory only.
5. **Per-shard writes.** One file per shard in each of five families: graph, raw, aligned, grid, sample. Each family can
   sit on its own drive (§4). Each file is written atomically, the graph file last. Then `rows.json` is written, carrying
   every identity sha and each family file's name, size and sha1 (`corpus_pass.py:1955` `write_shard`). Before a
   shard's files are written, every drive they go to is checked against its keep-free margin. A drive that would fall
   below its margin stops the worker (code 77) before anything is written (`:1796`).
6. **Word scoring: the final automatic stage (GPU).** After the last shard and a final sweep, the same driver scores the
   stored aligned vectors against both vocabularies (§7). It is not a separate follow-up.
7. **Staleness guard.** Word files carry the vocabulary sha1, and readers refuse a mismatch. `verify` exits with code 3
   and prints RESCORE NEEDED when a vocabulary changes (§7).

**Environment.** One environment, `attention_pass` on DISK_2: a clone of MoGe-3's `depth_metric` plus the four packages
DINO.txt needs. It was checked on CPU against both source environments at 21:18: tokens, attention maps and MoGe-3
outputs are bitwise equal (`graph_pipeline/attention_lane/env_pass/IDENTITY_REPORT.md`).

**How the work overlaps.** Each card runs one process that holds both models. A background thread reads and decodes the
tar. The CPU pool works on batch k while the card works on batch k + 1 (`corpus_pass.py:1507` `Pipeline`).

**Not run on a GPU yet.** The driver's first GPU step is the identity smoke on each card, which repeats every identity
check below.

## 3. The graph

**Layers: 6, 12, 18, 24 (of 24).** The quick look (48 photos, 16:19) showed attention sharpening with depth:
- the median number of patches holding half the CLS attention was 253 at layer 12, 204 at layer 18 and 58 at layer 24;
- the CLS share on the 4 register tokens rose from 36 % to 45 %.

The CPU pilots retain all four measured layers. L12 and L18 carry the strongest VPR/geometry evidence; keeping L6 and
L24 preserves the registered multiplex comparison without adding a fifth layer.

**Nodes: the backbone's own parts, defined per layer.**
- **Tokens.** For each layer separately, the patch graph uses that layer's own tokens: the block output with the
  backbone's final layer norm, which is how DINOv3 reads intermediate layers.
- **Affinity.** The cosine clipped at 0 (the Deep Spectral Methods affinity; `corpus_pass.py:454`).
- **Splits.** Nested two-way normalised cuts: the second eigenvector of the normalised Laplacian, split at its mean
  (TokenCut's rule). It is solved by Lanczos (ARPACK); on all 32 real layer graphs this gave exactly the parts of the
  quick look's dense solver (23:13 (3a)).
- **Depth.** Splitting goes down to depth 3, so a layer has at most 8 parts. A part under 8 patches is not split; it
  keeps its leftmost depth-3 slot, so parents stay exact unions of slots.
- **Split records.** Every split records its cut cost and eigenvalue, so later analysis can stop earlier where a split
  is weak. The pass fixes only the maximum depth.
- **No reuse.** No layer reuses another layer's parts, because that would build in the result.
- **Pieces.** A part may lie in several pieces (sky on both sides of a tree). Four- and eight-connected piece counts,
  largest-piece share, centroid and bounding box are derived exactly from the stored labels. No piece vectors are
  stored: they would add about 2.63 TB and the 16-part pilot made fragmentation worse, not better.

Nodes are the parts at depths 1 to 3: 2 + 4 + 8 = 14 per layer. The whole frame is not a node.

**CLS attention per node.** The CLS row, with its attention on itself and on the 4 registers removed, renormalised over
the 1,089 patches (the registers took about 45 % at layer 24). The removed shares are kept per head, so the step can be
undone.

**Edges, per layer.**
- *Attention*: part a → part b is the mean over a's patches of their attention on b's patches, averaged over the 16
  heads, a → a included (`corpus_pass.py:540` `pool_attention`).
  - The population standard deviation over the 16 heads is stored beside that mean as the registered head-dispersion
    edge attribute; CLS → part already keeps all 16 heads.
  - Keys are renormalised over patches: CLS and registers are removed, and the removed share is kept per part.
  - It is pooled from the full attention in memory. The full matrix is never written.
  - Parents are exact: rows are the count-weighted mean over children, columns the sum (`:579`).
- *Adjacency*: parts that share at least one 4-neighbour cell boundary, with the boundary length (from the labels).
- *Relations on touching pairs, signs only* (spatial draft §4):
  - in front / behind / undetermined, at each band factor ×1.25, ×1.5 and ×2.0;
  - touching or occludes, at each band factor;
  - above / below / undetermined (from the cell rows, one value);
  - the ground-geometry sign at ×1.25 where both parts have ground cells.

**Node attributes** (every node at depths 1 to 3, every layer; `corpus_pass.py:273` field list, `:977` reader):

| group | kept as |
|---|---|
| geometry | size, position, box, pieces, contact with the frame edge: derived from the labels, not stored twice |
| angles | left / right: derived from the labels and the camera record. Above / below the horizon in degrees (median, min, max): on the level-by-construction faces, against their rendered centre row |
| distance zone | the call on the node's median depth: near / boundary / far, with the confirmed band 24 to 37.5 m (×1.25 around 30 m, 20:51). Also pixel shares per zone and without depth, with the ×1.5 and ×2.0 calls and shares beside them. A node with under 50 % valid pixels has no depth |
| metric distance (21:42) | the node's median MoGe-3 depth in metres (fp16, raw, no bias correction) and its tier (`:711`). FOV known: metric ≤ 45 m, rough 45 to 100 m, order only beyond. FOV guessed: metric ≤ 30 m, rough 30 to 100 m. No depth: its own tier. The reader adds the DIODE error band of the node's distance bin (`:726`; table pinned at `:173`) |
| depth dispersion (09-22 CPU amendment) | fp16 `1.4826 × MAD(log z)` and `IQR(log z)` over the node's valid MoGe-3 pixels; NaN for a missing node or a node without depth. Secondary/descriptive, not an identity primitive |
| occlusion layer | 0 = no touching neighbour in front, else 1 + the largest layer among the neighbours in front, at each band factor |
| surface orientation (23:13 (3d), corrected 09-22) | shares facing up / towards the viewer / sideways / down, and the node's class. Recorded rig gravity is used where in hand (Apple metadata after its sign gate); otherwise MoGe-3's per-photo up estimate is used when reliable, then flagged camera axes. The camera record retains the source and both available estimates |
| ground geometry | on level faces: the ground-geometry call on the node's ground cells, and MoGe-3's call on the same cells (both stored; combined when read) |
| flags | exists, has depth, level by construction, FOV known, orientation against gravity |
| attention | CLS mass per head; removed share; part-to-part population standard deviation over heads |
| vectors (23:13 (1)) | **aligned** = mean of the DINO.txt head's 1,024-d patch outputs over the part's patches. **raw** = mean of the backbone's final-norm 1,024-d patch tokens (the head's input). Both are stored for **every part (the 8 finest) of every layer of every frame**, as int8 with one fp16 scale per vector (the stream's certified format). A parent's vector is the count-weighted mean of its children's, exact up to int8 (`:520`); cosine to the direct mean ≥ 0.99974 aligned, ≥ 0.99963 raw on the smoke |

**Camera record, per photo** (18 fp16 fields plus flags/source, `corpus_pass.py`):
- the FOV given to MoGe-3 and MoGe-3's own FOV;
- MoGe-3's intrinsics;
- from MoGe-3's up estimate: the horizon row, pitch, roll and camera height;
- the up estimate itself (x, y, z in camera axes), its angle from camera up, and the agreement of the normals it averages
  (mean resultant length, 1 = all agree).
- the actual orientation-frame up (recorded Apple rig gravity where available, else the MoGe estimate) and a source
  code distinguishing recorded, estimated and camera-axis fallback.

Beside it:
- flags: FOV known, level by construction, horizon found, orientation against gravity;
- the FOV's source: manifest, lens estimated, lens imputed, or none;
- the number of pixels behind the up estimate.

## 4. What is stored, and where

**Not stored:**
- full patch tokens at any layer (about 9 MB per photo for four layers);
- full attention matrices (about 150 MB per photo);
- MoGe-3's full-resolution maps (only the 33 × 33 grid is kept, 21:37);
- the photos;
- the gate-only pooled vectors after the identity gate;
- any selection, hot spot, threshold or name.

Flip checks and camera-prior corrections belong to later analysis, not to the pass.

**Layout: FULL (23:13 (1)).** Six output families (`corpus_pass.py:293`). Each has its own root, recorded in the
anchor's `placement.json` and in each shard's `rows.json`. Placement is outside the config sha1: it is not part of the
instrument.

| family | holds | bytes per frame (exact) | measured, real shard | corpus (GiB) | file systems allowed |
|---|---|---|---|---|---|
| graph (the anchor) | labels, split records, head mean + dispersion, spatial index, node distances + dispersion, camera record; with `rows.json`, claims, gates, `placement.json` | 6,892 | about 7,250 | 106.6 | ext4 only |
| raw | raw backbone vector, every part × layer | 32,833 | 32,901 | 507.0 | ext4; NTFS with ATTN_ALLOW_NTFS=1; exFAT with ATTN_ALLOW_EXFAT=1 |
| aligned | DINO.txt aligned vector, same layout | 32,833 | 32,901 | 507.0 | as raw |
| grid | MoGe-3 33 × 33 depth (fp16), valid share, normal | 6,535 | 6,603 | 101.0 | as raw |
| words | 56 nodes × 308 B on every frame | 17,248 | pending amended smoke | about 266.4 | as raw |
| sample | optional validation row list, excluded from discovery scoring; 4 B per listed frame | | | 0.1 | ext4 only |
| **total** | | **96,341** | | **about 1,488.2 GiB = 1,598.0 GB** | |

"Measured, real shard" is the 12-frame real-shard smoke; the headers are spread over only 12 frames. Corpus figures use
the exact bytes plus a 64 KiB header per file (`corpus_pass.py:3584`, `:3599`).

The graph family's 6,892 bytes per frame:

| part | bytes |
|---|---|
| part labels: 33 × 33 cells, 4 layers × 3 bits packed in 16 bits | 2,178 |
| split records: cut cost + eigenvalue, 7 splits × 4 layers, fp16 | 112 |
| attention: part → part (8 × 8, head mean), CLS → part per head, removed shares; × 4 layers | 1,856 |
| part-attention head dispersion: 8 × 8 population SD, fp16 × 4 layers | 512 |
| spatial attributes: 14 nodes × 4 layers × 22 bytes | 1,232 |
| edge signs: 35 part pairs × 4 layers × 4 bytes | 560 |
| node distances: metres (fp16) + tier, 14 nodes × 4 layers | 168 |
| node log-depth MAD and IQR: 2 × fp16, 14 nodes × 4 layers | 224 |
| camera record (18 × fp16), its flags, the up estimate's pixel count and gravity-source code | 42 |
| rows done, source, stored image size, invalid share, FOV source | 8 |

**Historical 09-22 placement record — invalid for the 09-24 all-depth word amendment.** The figures below preserve
the earlier decision context only. They are not a launch proposal and must be replaced by a current `project` and
placement receipt.

**Free space**, rechecked 2026-09-22 after the CPU-pilot amendment:

| drive | free | keep free | file system | role today |
|---|---|---|---|---|
| root | 724.9 GiB | 80 | ext4 | the backfill and naming sheet still write small amounts |
| DISK_1 | 523.6 GiB | 10 | NTFS | large files only (ATTN_ALLOW_NTFS=1) |
| DISK_2 | 160.4 GiB | 40 | ext4 | environments and weights |
| EXTERNAL_4 | 118.4 GiB | 20 | ext4 | HF cache |
| DISK_3 / EXTERNAL_3 / Data_1 | 451 / 574.6 / 843.9 GiB | 10 | exFAT | not used unless you allow it (10:10); DISK_3 is too small for one vector family; Data_1 is a spinning archive disk |

**Placement: not decided (open).** Each vector family is 507 GiB, and only root can hold one within its margin. The
current search over every arrangement finds no exact non-exFAT fit; its smallest shortfall is **2.6 GiB on EXTERNAL_4**.

*Smallest-shortfall non-exFAT arrangement (needs about 3 GiB freed on EXTERNAL_4):*

| drive | families | writes | free after | margin |
|---|---|---|---|---|
| root | graph + sample + raw | 613.7 GiB | 111.2 GiB | 80 |
| DISK_1 | aligned | 507.0 GiB | 16.6 GiB | 10 |
| DISK_2 | words (`/media/jubooz/DISK_2/v2_attention_graph/words`) | 116.1 GiB | 44.3 GiB | 40 |
| EXTERNAL_4 | grid | 101.0 GiB | **17.4 GiB: 2.6 short** | 20 |

The live pre-flight will recompute this immediately before launch.
- **Closing the gap.** Free about 3 GiB on EXTERNAL_4 or choose a different explicit placement.
- **Thin margins.** DISK_2 would end 4.3 GiB above its margin. If another lane writes to it
  during the roughly 5-day run, the pass stops with code 77 and resumes after space is made.
- **Tier 2 conflict.** Option 1 leaves no room on DISK_1 for the disk audit's Tier 2 moves (not approved).

*Option 2 (one family on exFAT; needs your explicit go):*
- **Placement.** The raw vectors go on EXTERNAL_3 (67.6 GiB left) or Data_1 (336.9 GiB left): one large file per shard,
  2,028 files in one folder, under the 5,000-file ceiling.
- **The rest.** Root takes the anchor and the aligned vectors (602.3 GiB, 131.7 left). DISK_1 takes grid and words
  (217.1 GiB, 283.2 left). DISK_2 and EXTERNAL_4 are not touched.
- **Pre-flight.** It returns 0 (`.../placement_preflight_option2_raw_on_exfat.json`, checked read-only with the flag
  set for that check only).
- **Why raw, not aligned.** The word stage reads the aligned family. Nothing smaller than one vector family closes the
  gap.
- **The exFAT rule.** The 10:10 ruling ("avoid getting stuck on the exfat drive again") keeps bulk stores off exFAT.
  EXTERNAL_3 wedged in the exFAT driver on 09-20 (F27). This option runs only with ATTN_ALLOW_EXFAT=1 in the approved
  launch line. The code never sets it.

**Guards in code.**
- The graph anchor and the sample list are ext4 only.
- NTFS and exFAT need their flags, and FUSE mounts are resolved through lsblk (`corpus_pass.py:1664`, `:1680`).
- At most two per-shard families may share a folder (5,000-file ceiling, `:1738`).
- A root that differs from the one recorded in `placement.json` is refused (`:1711`), and so is a family whose folder now
  sits on another drive than the recorded one, for example because that drive is not mounted (`:1757`).
- The Python code never reads roots from the environment. The driver passes all six roots explicitly, refuses if any is
  missing, and refuses any root whose drive under `/media/jubooz` is not mounted (this also covers the first launch,
  before `placement.json` exists).

## 5. Time

| step | number | source |
|---|---|---|
| decode + backbone + DINO.txt head | 16,576,564 frames in 47.3 h on both cards (97 frames/s on average, 115 steady) | the patch stream's log (measured) |
| attention hooks and pooling on the card | about +10 % | io bench (estimate, not measured) |
| MoGe-3, 1,369 tokens / refine 1 | **pending remeasurement after the caption backfill frees a card** | registered pre-launch gate; `depth_reliability_t1369_r1/speed_bench.json` |
| **both cards together** | recalculated only after the refine-1 result is pinned | the driver refuses the historical refine-0 projection |
| CPU work per photo, one core | affinity 0.088 s + cuts 0.078 s (Lanczos; the dense solver 0.33 s) + spatial index 0.13 s = **0.30 s** (0.55 s dense) | measured: `corpus_pass_smoke/bench.json` (32 real layer graphs, 1 BLAS thread) and the smoke |
| cores the CPU pool needs to keep up with both cards | **13.8** with Lanczos at batch 1: about 8.7 for the 5090 and 5.2 for the 4090 (25.6 dense; 15.8 at batch 8) | measured cost × the card rate |
| full-corpus reference prepasses + word stage, 3 forms, both nulls | at most 928,287,584 nodes (56 per frame; empty parts skipped); runtime pending the required streaming implementation and benchmark | former sampled-reference estimate void |
| text vectors, open vocabulary | 11 min on CPU (measured); a few minutes on a card | `textvec` |
| final verify | re-reads about 1.4 TB: about 1 to 2 h | estimate |

**Projection.** The 4.9 to 5.6 day estimate was for refine 0 and is withdrawn as a launch estimate. The refine-1 speed
bench feeds a fresh projection before placement and launch. Pool sizes remain launch-line settings and do not change an
output; after the pass comes the word stage, then verification.

## 6. Resume, identity gates, battery

**Resume, per shard** (`corpus_pass.py:1841` `is_done`). A shard counts as done only when all of these hold:
- its `rows.json` exists and is not partial;
- its row count is right;
- every identity sha in it matches the current one: backbone and head weights, bridge module, MoGe-3 config (batch
  normalised), code, config;
- every family file it records exists in the store's placement with the recorded size. `verify` also re-reads the sha1.

A shard is complete only when the tar reader reached the end of the tar and the frames done equal the number the
certified stream decoded (`:2913`).

**Claims and failures.**
- Shards are claimed atomically, and a claim records the process's boot id and start time, so a reused pid cannot hold a
  shard (`:1879`).
- A failed shard is not written. The worker is retried up to 3 times on its card, then a final sweep runs on GPU 0.
- One failed shard does not stop the others.
- Code 77 (a drive at its keep-free margin) stops everything without a retry.
- Heavy work enters only through `scripts/one_off/_gated_run.sh` (host RAM about 40 GB, estimate; each card's process is
  capped at 16 GB).

**Identity gates** (the pass stops if one fails; the tolerances are part of this text):
1. **Backbone vs the certified stream.** The weight sha1s must be the same: head `4b5b80b1…`, backbone `d8c4c68d…`,
   bridge module `5d6f068d…` (from `outputs_v2_vitl/run_manifest.json`). For the first 2,048 frames of each worker, the
   pass's own 8 × 8 pooled aligned regions and its global and raw-CLS vectors must match the stream's stored sidecars:
   cosine median ≥ 0.999, minimum ≥ 0.995 (`corpus_pass.py:2098`, `:2120`).
2. **Attention hook.** On the first batch of every shard, the recomputed attention reproduces the fused output (relative
   error < 1e-4).
3. **MoGe-3 vs the reliability test at the registered refine-1 setting.**
   - Checkpoint sha256, code commit and pinned signature must be as in the test.
   - The config sha1 must equal `t1369_r1` (`68bf00a3165521a4c8bca54cb33eafdbdc594ee6`); the DIODE profile and runtime
     files must exist and their final hashes must be pinned before any GPU smoke or corpus run.
   - In each card's identity smoke, the 8 smoke photos (one per source) must reproduce that run's cell depths: the same
     zone call on ≥ 99 % of the 1,089 cells (a cell without depth counts as far, as in that run), and median |ln ratio|
     ≤ 0.002 over the cells both runs give a depth (`:2133`).

**Battery: 80 of 80 checks pass** (CPU, synthetic known answers; it certifies the executable amendment, not the science;
`graph_pipeline/outputs_synthetic/attention_corpus_pass_battery/battery_report.json`, marker tied to code sha1
`73a266807c9e452dd517711bebcf2175b1afdea1` and config sha1
`4a363690dc8b745fce000f88f120a264920023e2`). Every other stage refuses without that marker.
- *Attention (2):* the recomputed attention reproduces the fused output (3e-7). The attention pooled from the stored q, k
  equals the hook's.
- *Parts (6):*
  - planted nested groups are recovered at depths 1 to 3;
  - cut costs rise with depth as planted;
  - Lanczos gives the same parts as the dense solver;
  - a structure-free photo gets higher costs;
  - layers planted differently give different parts;
  - an early-stopped group keeps exact parent unions.
- *Pooling and vectors (6):*
  - attention parents equal direct pooling;
  - register removal renormalises each row to 1;
  - the removed share restores the original;
  - vector parents equal direct pooling;
  - int8 parents have cosine ≥ 0.9999;
  - label packing round-trips.
- *Spatial index on a synthetic level camera over flat ground with a wall (7):*
  - elevation is within 0.5°;
  - zone calls match the median depth;
  - ground geometry agrees with depth;
  - the ground faces up;
  - the lower band is in front and below;
  - the results equal the reliability test's `parts_attrs`;
  - cell pooling equals its `pool33`.
- *Orientation against gravity (9, new):*
  - on a level plane the gravity frame equals camera axes;
  - on a camera pitched 20° down and rolled 10° the estimate recovers the true up (error 1e-6°);
  - flat ground there reads "up" in both frames;
  - a 40° ramp reads "up" against gravity but "towards" on camera axes;
  - the flags are set when the estimate is reliable;
  - a camera pitched 50° down has no estimate and falls back to camera axes, flagged;
  - too few pixels (700 of the 1,000 needed) falls back, flagged;
  - the estimate equals the reliability test's rule within that rule's float32 drift (up to 0.05°);
  - the gravity frame of camera-up is exactly the camera axes.
- *Zones and distances (5):*
  - zone calls are exact at the band edges;
  - the zone rule equals the reliability test's `call3`;
  - metric tiers are right at their edges;
  - the DIODE band lookup is right;
  - the kept grid and node distances round-trip.
- *Words (16):*
  - the reference resolves to the finest stratum;
  - a planted term ranks first, with a small node p and a small vocabulary share;
  - noise gives spread p-values;
  - a hub term ranks first before correction but not after;
  - the now-superseded fit-sample reference did not depend on reading order; the replacement full-corpus streaming
    reference requires its own shard-order and resume gates;
  - the default is CSLS, and CSLS equals the direct formula (1.7e-7);
  - the z-score option still recovers the planted term;
  - every emitted term is in the vocabulary verbatim;
  - staleness reads "current";
  - the reader refuses a changed vocabulary;
  - staleness flags "rescore";
  - a text matrix is refused on a vocabulary mismatch.
- *Store, resume and placement (11):*
  - packed files round-trip, byte-deterministic;
  - a shard killed mid-write resumes byte-identical in every family;
  - a missing or short family file is detected;
  - the full-layout vectors round-trip (cosine ≥ 0.99994);
  - a changed or unmounted drive is refused;
  - a multi-root placement is recorded, reused, and a move refused;
  - the 5,000-file ceiling per folder holds;
  - the per-family file-system rule table holds;
  - a refused family creates nothing;
  - the low-disk guard stops before any write.
- *Claims and the tar reader (7):*
  - claims are exclusive;
  - a live peer is refused;
  - a stale claim is taken over;
  - a reused pid is taken over while a live claimant is kept;
  - the tar reader decodes each member and reads its size;
  - the lens FOV comes from `meta.json` in the same read;
  - lens-FOV frames are not treated as level.
- *Guards and pins (4):*
  - a corpus-scale run is refused without the go, while smokes are allowed;
  - frame geometry equals the reliability test's on its 48 photos;
  - the spatial constants equal the reliability test's;
  - the MoGe-3 variant is the adopted one.

**A check that could not be built as described.** The request was a tilted camera on which flat ground reads "up"
against gravity but not on camera axes. That case cannot occur with the ruled estimate:
- the estimate exists only for cameras within about 30° of level;
- there, flat ground is within 30° of camera up, so it is "up" on camera axes too;
- flat ground reads otherwise on camera axes only beyond 45° of tilt, where the estimate falls back to camera axes.

The closest honest versions were built instead: the 40° ramp (up against gravity, towards on camera axes), the steep
50° camera and the too-few-pixels fallback.

## 7. Words: the final stage

**The rulings.**
- User, 21:16:07, verbatim: *"with dino.txt pass, you do not need to only use terms from the caption dictionaries, give
  it the full freedom of its embedding space."* This applies to this word stage only.
- DINO.txt has no text decoder, so it cannot write free text. "Full freedom" therefore means the largest list of words it
  can rank.
- 23:13: the open vocabulary is not filtered (2), and is scored as bare terms only (3c). The hubness correction is CSLS
  (3b).

**What is scored.** The stored aligned vectors. Parents are rebuilt from the stored parts (`corpus_pass.py:2460`
`shard_nodes`). Under the 09-24 all-corpus amendment, depths 1, 2 and 3 are stored on every extracted frame: 56 nodes
per frame. No sample supplies discovery statistics. `ondemand` remains available for an alternative future node set
or vocabulary generation, not to complete missing discovery coverage.

Every node is scored against **two vocabulary families**, each with its own sha1. Each text matrix carries that sha1.

**Family 1: the measured caption vocabulary.**
- The 13,460 caption terms that channel B uses (`outputs_v2_vitl/region_terms/vocabulary.parquet`, sha1 `42d4ae94…`).
- Two forms:
  - *templated*: the existing channel-B text matrix (Meta's 80 templates, averaged; `text_patch_matrix.npy`, same sha1);
  - *bare*: each term alone through the same text tower.

**Family 2: the open vocabulary** (21:16; bare only, 23:13 (3c)).
- 114,565 entries, 21,279 of them multi-word. Sha1 `7f547cc6…` (`corpus_pass.py:2217`).
- Stored in `outputs_v2_vitl/attention_lane/open_vocabulary/`, with copies of the three source files and their sha1s.
- The three sources:
  - **DINO.txt's own tokenizer**: 33,020 whole words. A token counts when it ends a word, decodes to letters only and
    encodes back to itself as one token.
  - **An English word list**: `/usr/share/dict/american-english` (Debian wamerican 2020.12.07-2, from SCOWL). 74,837
    entries after dropping 29,497 possessives ('s).
  - **WordNet noun lemmas**: those of ImageNet-21k's 21,843 categories, from timm 1.0.27's `imagenet_synset_to_lemma.txt`.
    40,744 lemmas, multi-word phrases kept.
- All three are cleaned the way the tokenizer cleans text (lower case, its unicode and whitespace cleaning) and then
  merged.
- **No content filter (23:13 (2)).** Offensive entries of the source lists stay in, including the person categories
  ImageNet later withdrew from its 2011 list. The rankings are for analysis only, never published.
- WordNet itself (through nltk) is not on this machine, and nothing may be downloaded. The ImageNet-21k lemma list is the
  WordNet source that is available.

**Text vectors** (`corpus_pass.py:2188`, `:3383`).
- Each text is encoded by the text tower, and the patch half of its output is kept (the half that matches patch
  vectors).
- Each text is cut after its end token before encoding. The tower is causal and reads the end token's output, so the cut
  is exact in real arithmetic, and it makes CPU encoding 16 times faster. Every build first checks the cut against the
  full 77-token context (cosine at least 0.99999; measured 0.9999998).
- The vectors are cached on DISK_2 (`attention_pass_cache/textvec/`), each file stamped with its vocabulary's sha1.

**Scoring: CSLS, the same for both families** (23:13 (3b); `corpus_pass.py:2356` `hub_correct`).
- Node vectors and text vectors are each centred on their own mean (channel B, Amendment 2).
- The score is the standard CSLS: 2·cos(x, t) − r_x − r_t.
  - r_t = the mean of the term's 10 nearest reference nodes in the node's stratum;
  - r_x = the mean of the node's 10 nearest terms in the same vocabulary.
  - The node's own term r_x is included. The earlier option left it out: harmless for rankings, but wrong for the nulls.
  - The per-term z-score stays in the code as an option, not used.
- **The reference, amended 09-24:** all successfully extracted nodes, stratified by layer × depth × size band. A
  checkpointed streaming pass computes exact counts, means/covariances and each term's 10 nearest-node statistic for
  every stratum without retaining all nodes in memory. A stratum with fewer than 500 nodes falls back to a coarser
  one (layer × depth, then layer, then all), flagged. Synthetic batteries compare the streaming result with a
  brute-force full reference and require identical top-k identities within registered numeric tolerance.

**Two matched nulls, both families** (`corpus_pass.py:2423` `score_nodes`).
- *Node null*: 1,000 random vectors per reference stratum, with the full-corpus nodes' streaming mean and covariance, each rescaled
  to the length of a real node. Each kept word records the share of null nodes whose word at the same rank scores as
  high.
- *Random dictionary*: 10,000 random text vectors with the family's own mean and covariance, scored with the node's r_x
  from the real vocabulary. Each kept word records the share of them that score as high on the same node.
- Each stratum draws from its own seeded generator, so the nulls do not depend on the order in which the work is done.

**Kept.** Per node, per family and form: the top 10 terms verbatim, each with its score and both null shares. This is a
ranking, never a name. No cut-off decides anything.

**Staleness and refusal, per family.**
- Every word file records each family's vocabulary sha1 and text-matrix sha1, plus the reference, config, code, store-rows
  and node-set identities.
- The reader refuses a word file if any of these differ (audit F17; `corpus_pass.py:2534`).
- `corpus_pass.py verify` exits with code 3 and prints RESCORE NEEDED when a vocabulary on disk differs from the one that
  was scored (`:2564`, `:3359`).
- **Not built yet:** a check in `_campaign_watch.sh` that calls `verify`. That script belongs to the pipeline session. This
  is the 20:58 safeguard against forgetting.

**It runs by itself and resumes** (`corpus_pass.py:2600` `run_words`, `:3748`).
- It is the driver's last step, after the final sweep. It refuses to run unless every one of the 2,028 shards is done
  under the current config, because the reference is built from all shards.
- A shard already scored under the same reference, vocabularies, text matrices, config, code, store rows and node set is
  kept as it is.
- It also stops with code 77 if the words drive reaches its margin, and resumes per shard.

**Cost.**
- At most 928,287,584 nodes participate (56 per frame; empty parts are skipped).
- The streaming implementation requires full-corpus moment and nearest-node reference prepasses before the scoring
  pass. Its runtime and I/O are not yet measured; the former 404-million-node / 1-to-3-hour estimate is void.
- The superseded sampled implementation ran on CPU only on the smoke stores.

**What the smokes showed** (8 photos plus one 12-frame shard; they say nothing about the corpus).
- **Measured vocabulary.** Its top words matched the photos: forest and dirt-path terms on a forest photo; mountain
  terms on a mountain photo; night-driving terms on a night photo.
- **Open vocabulary with CSLS (layer 24).** Mostly content words:
  - "glaciers, mountains, peaked, mountain range" on the mountain photo;
  - "sky, contrail, tower block" on a Flickr sky;
  - "forested, trees, wooded, woods" and "path, pathway, footpaths".
  - Some rare words and place names still appear ("dsburg", "nunavut", "okinawa").
- **The earlier z-score default** gave the same nodes "crevasses, source, surmount, garrick" and "vied, reoccupy, blab,
  wsu".
- **Node p-values** were mostly high (most above 0.5) because the smoke's reference is only 448 nodes, all at the
  coarsest level. They are not meaningful at smoke scale.
- **Stored vs on demand.** On the two smoke stores, the on-demand run (depths 1 to 3 on every frame) held the same 736
  stored nodes with identical top-10 terms and p-values (score differences ≤ 6e-5, fp16 rounding), plus 384 added
  depth-3 nodes.

## 8. Registered choices and the open placement

**Settled by the rulings:**
1. **Storage: FULL (23:13 (1)).** Both vectors for every part at every layer, the MoGe-3 grid and the word files. Built.
   Where it goes is still open (item A below).
2. **Split solver: Lanczos (23:13 (3a)).** Identical parts to the dense solver on all 32 real layer graphs, a quarter of
   the cost. Built.
3. **Hubness correction: CSLS (23:13 (3b)).** The standard form, with the node's own term. The scoring form is built;
   the amended full-corpus reference prepasses are not yet built.
4. **Open vocabulary forms: bare only (23:13 (3c)).** The measured vocabulary keeps bare and channel-B templated. Built.
5. **Open vocabulary content: not filtered (23:13 (2)).** Analysis only, never published. Built.
6. **Surface orientation against gravity (23:13 (3d), corrected 09-22 10:53):** use recorded gravity where it is in
   hand (Apple `resolve=metadata`), otherwise MoGe-3's estimate when reliable, then flagged camera axes. Both held-out
   tar folds recovered the pinned face map; median tilt fell 2.37° to 0.99° over 479 held-out faces. The code is built
   and CPU-gated; its real/GPU smoke remains a pre-launch gate.
7. **MoGe-3 grid kept (21:37).** The 33 × 33 depth, valid share and normals, 101 GiB. Built.
8. **Metric distance tiers (21:42).** Each node stores its MoGe-3 distance in metres (raw, no bias correction) and a
   tier:
   - FOV known: metric up to 45 m, rough 45 to 100 m, order only beyond;
   - FOV guessed by MoGe-3: metric up to 30 m, rough 30 to 100 m, order only beyond;
   - sky / no depth: its own tier.

   The DIODE error table at the adopted setting is pinned beside the tiers. Built.
9. **FOV for Mapillary sequence and expansion frames (21:42).** Each frame's own lens estimate (status estimated or
   imputed), read from the tar's `meta.json` in the same single read.
   - Checked on real shards at the 22:15 build: 8 of 8 sequence frames got it, and 2 of 4 expansion frames (the other
     two were unestimated or excluded, so MoGe-3 guesses those). The battery re-checks the reader on the current code.
   - From the v2 manifest, 6,694,608 Mapillary frames (40.4 %) were lens-undistorted and so carry their FOV; with the
     manifest FOV of the level faces, MoGe-3 is given the FOV for 93.0 % of frames and guesses it for 7.0 % (spatial
     draft §3). Each shard also counts its lens-FOV frames (`rows.json` `n_fov_from_lens_meta`).

**Registered by the 2026-09-22 CPU-pilot amendment:**
- **Layers:** 6 / 12 / 18 / 24. L12/L18 are strongest in the VPR/geometry pilots; all four remain the measured
  multiplex. No fifth layer is added.
- **Split depth:** 3, at most 8 parts per layer. The depth-4 / 16-part store is rejected: the small VPR gain costs
  272 GB for both vector families and worsens correspondence stability.
- **Fragmentation:** derive piece geometry from labels. Do not store per-piece vectors (about 2.63 TB).
- **Depth dispersion:** store log-depth MAD sigma and IQR per node, fp16.
- **Head dispersion:** store part-to-part attention population SD over heads; retain CLS attention per head.
- **Insurance descriptors:** no uncompressed 16-part store and no PQ64 store; the pilot did not improve the current
  representation after fusion.
- **MoGe-3 batch:** 1, exactly the adopted setting. Batch 8 would be about half a day faster; the gate would then compare
  outputs rather than configs.
- **Attention between parts:** keep the head mean plus one dispersion matrix. Do not store all per-head part matrices
  (+127 GB).
- **Gate tolerances:** as in §6. The attention-hook tolerance (1e-4) was measured on CPU only (1.5e-6). If the fused
  attention rounds more on a card, the first GPU step stops the pass safely and the tolerance comes back to you.
- **Words per node:** 10. With 5, the words would be halved.
- **Word node set:** depths 1, 2 and 3 on every photo (§7), about 150.3 GiB more than the earlier coarse-all/fine-sample
  layout. Full-corpus nodes calibrate the reference; no sample enters discovery scoring.
- **Word-stage settings:** 10 neighbours for CSLS; every successfully extracted node contributes to the reference;
  strata with fewer than 500 nodes fall back; nulls of 1,000 nodes per stratum and 10,000 random terms per vocabulary
  (§7).

**Still open:**
- **A. Placement** (§4): free about 3 GiB on EXTERNAL_4 for the smallest-shortfall non-exFAT arrangement, or choose an
  explicit alternative (exFAT still needs an explicit go). Placement is not part of the instrument, but the driver
  will not start without it.

## Build status (2026-09-24, all-depth extraction amendment certified; full-reference word amendment not built)

- **Code:** `graph_pipeline/attention_lane/corpus_pass.py`, sha1 `73a266807c9e452dd517711bebcf2175b1afdea1`;
  config sha1 `4a363690dc8b745fce000f88f120a264920023e2`.
  - Every choice is a config field, sha-stamped (`:125`). Placement is outside the config.
  - Subcommands: battery, vocab-open, textvec, smoke, run, words, ondemand, verify, placement, bench, project.
  - The code is untracked in git; nothing is committed.
- **Battery: 80 of 80 checks pass** (re-certified 2026-09-24 14:55 after making depths 1/2/3 corpus-wide;
  `graph_pipeline/outputs_synthetic/attention_corpus_pass_battery/battery_report.json`). Every other
  stage refuses without its marker, which is tied to the code's sha1.
- **Superseded code path:** `run_words` still builds CSLS/null references from the 200,000-frame list and is not valid
  for this campaign. The launch driver explicitly refuses that configuration. The full-corpus streaming reference,
  its battery and a new code/config certificate remain to be built.
- **Smoke** (8 quick-look photos, one per source, CPU;
  `outputs_v2_vitl/attention_lane/corpus_pass_smoke/smoke_report.json`). The families were spread over root, DISK_2 and
  EXTERNAL_4 to exercise the multi-root layout.
  - Weights equal the stream's.
  - The pass's own 8 × 8 pooled vectors vs the stream's references: cosine ≥ 0.9999975 aligned, ≥ 0.9999995 raw.
  - MoGe-3 on CPU vs the stored GPU run: 100 % of zone calls equal on all 8; median |ln ratio| ≤ 0.0013.
  - Hook relative error 1.5e-6. The pooled CPU stage is bitwise equal to the in-process one.
  - The layer-24 parts equal the quick look's on all 8 photos (with Lanczos). CLS → part attention equals the quick
    look's maps to 5e-5.
  - On camera axes, every part and edge attribute equals the reliability test's `parts_attrs` on 8 of 8 photos (zones,
    orientation, occlusion, all edges). The stored record differs from the camera-axes record only in the orientation
    fields.
  - Gravity: 8 of 8 photos had a reliable up estimate. 30 of 310 nodes with depth changed class against camera axes
    (mostly mixed, towards or sideways → up).
  - Metric tiers over the smoke's nodes: 244 metric, 24 rough, 42 order only, 138 no depth. The kept grid equals the
    pass's cells.
  - Full-layout vectors: every stored part and every derived parent has cosine ≥ 0.99974 (aligned) and ≥ 0.99963 (raw)
    to the exact mean.
  - Words: resume left the bytes unchanged, and a rescore gave identical bytes. `verify` ok.
- **Real-shard smoke:** shard 0 (`fov90__corrected-google-000000`, 12 Google frames), read from its tar.
  - 12 of 12 frames done, read to the end of the tar, equal to the stream's count; 51.7 s on CPU.
  - Stream gate passed against the int8 references (aligned cosine ≥ 0.99981).
  - Gravity frame on all 12. The up estimate was 0.9° to 13.0° from level (median 3.2°).
  - A second run redid nothing. `verify` ok, with every family file's sha1 checked.
  - Historical smoke: 24 stored nodes per frame, with on-demand depths 1 to 3 matching on shared nodes. This smoke
    predates the 09-24 all-depth amendment and must be rerun before launch.
- **Driver:** `scripts/one_off/_run_attention_corpus_pass.sh`, NOT launched. It refuses unless:
  - it is armed (ATTN_PASS_GO=1);
  - both files carry the 2026-09-22 registration stamp and the CPU-pilot evidence files exist;
  - the executable config pins the registered four-layer / eight-part / dispersion / no-insurance choices;
  - refine-1 accuracy and speed outputs exist and the code pins their profile;
  - the scene caption backfill has finished: `fd_atoms/TARGETED_CAPTIONS_DONE.marker` exists and is newer than
    `fd_atoms/conv_selection.marker`, as the fd-name-sheet waiter reads it (`:76`; DECISIONS 20:51);
  - all six family roots are set explicitly and their drives are mounted;
  - the placement pre-flight passes (file system and free space per drive);
  - both GPUs are free.

  Its steps:
  1. text vectors;
  2. the GPU identity smoke on each card, in its own folder;
  3. the pass on both cards;
  4. the final sweep;
  5. words;
  6. verify.

  Code 77 (disk low) stops the chain without a retry. Its header holds option 1's launch line, marked as a proposal.

## Code this builds on

- **The pass**, `graph_pipeline/attention_lane/corpus_pass.py`:

  | area | lines |
  |---|---|
  | config | `:125` (`CFG`): split solver `:137`, vector layout `:150`, MoGe-3 `:154`, grid `:165`, metric tiers `:169`, spatial rules and orientation `:186` / `:192` / `:198`, gates `:212`, words `:217` / `:223` / `:227`, open vocabulary `:245` |
  | families and margins | `:293` (`FAMILIES`), `:305` (`KEEP_FREE_GIB`) |
  | graph | `:430` (`fiedler`), `:454` (`affinity`), `:460` (`nested_cuts`), `:520` (`children_to_parents`) |
  | attention | `:534` / `:540` / `:579` (recompute, pooling, parents) |
  | spatial | `:597` (`call3`), `:607` (`pool_cells`), `:668` (`frame_geometry`), `:692` (`lens_fov`), `:711` / `:726` (tiers, band lookup), `:740` (`up_estimate`), `:765` / `:776` (gravity frame, classes), `:787` (`spatial_frame`), `:977` / `:1002` (readers) |
  | models | `:1114` (`Tower`), `:1232` / `:1251` / `:1275` (MoGe-3 load, precision, run) |
  | stages | `:1321` / `:1329` / `:1360` (device, CPU and attach stages), `:1447` (`CpuPool`), `:1507` (`Pipeline`), `:1581` (`assemble_families`) |
  | store | `:1664` / `:1680` (file systems), `:1711` (`resolve_placement`), `:1738` (folder ceiling), `:1757` (`open_store`), `:1796` (space check), `:1810` (go guard), `:1841` (`is_done`), `:1879` (`claim`), `:1955` (`write_shard`), `:1989` (`prefetch_tar`) |
  | gates | `:2098` / `:2120` / `:2133` (identity gates) |
  | words | `:2167` (text matrix, F17), `:2217` (open vocabulary), `:2313` (`FamilyForm`), `:2356` (`hub_correct`, CSLS), `:2373` (`Reference`), `:2423` (`score_nodes`), `:2460` (`shard_nodes`), `:2534` (`read_words`), `:2564` (`staleness`), `:2600` (`run_words`), `:2716` (`compare_words`) |
  | commands | `:2791` (`cmd_run`), `:3000` (`cmd_smoke`), `:3282` (`verify_store`), `:3498` (`cmd_project`), `:3584` / `:3599` (storage model), `:3658` (`propose_placement`), `:3693` (`placement_check`), `:3771` (`cmd_ondemand`), `:3917` (`cmd_battery`; gravity arms `:4103`), `:4566` (word battery), `:4709` (`main`) |

- **Driver:** `scripts/one_off/_run_attention_corpus_pass.sh:71-106` (guards), `:32` (proposed launch line), `:59-61`
  (pool sizes), `:119` / `:124` / `:139` / `:165` / `:171` / `:176` (steps 1 to 6).
- **Reader and decoder:** `scripts/archive_ingestion/extract_vitl_patch_stream.py:305` (`_decode`), `:327`
  (`iter_tar_members`), `:344` (`decoded_batches`), `:59` (`ROOTS`), `:370` / `:400` (`Tower`, `_pre`), `:288`
  (`is_done`), `:244` (`claim_stem`), `:528` (`model_shas`), `:118` (`quantize_int8_np`).
- **Model and text tower:** `graph_pipeline/dinotxt_bridge.py:63` (`_model`), `:104` (`embed_texts`), `:78`
  (`meta_templates`).
- **Attention hook and splits:** `graph_pipeline/attention_lane/quicklook.py:121` (`hook`), `:165` (`graph_maps`), `:238`
  (hook check).
- **MoGe-3 and spatial attributes:** `graph_pipeline/attention_lane/depth_reliability.py:83` (`MOGE_CFG`), `:106` (variant
  override), `:344` (`load_moge`), `:390` (`run_moge`), `:478` (`moge_horizon`, the up-estimate rule), `:547`
  (`parts_attrs`).
- **Intermediate-layer norm:** `tools/dinov3/dinov3/models/vision_transformer.py:296`.
- **Vocabulary and sha rule:** `graph_pipeline/s37_region_terms.py:372` (`cmd_vocab`), `:442` (`vocab_sha`), `:568`
  (`build_text_matrices`); `graph_pipeline/s38b_channel_b.py:35` / `:37` (paths), `:56` / `:60` (sha1 and the F17
  refusal).
- **File-system guard:** `scripts/one_off/_fs_guard.sh:11` (`require_ext4`).


**Amendment 2026-09-27 23:53 (Goal 8):** MoGe-3 `t1369_r1` certified (cfg sha 68bf00a3165521a4c8bca54cb33eafdbdc594ee6, DIODE profile in `depth_reliability_t1369_r1/public/summary.json`, sha1 10230d5a…); `corpus_pass.py` pins r1 (variant, adopted sha, r1 profile, battery gate refine_steps == 1, smoke reference on the r1 run); battery 80/80 PASS, marker sha d53c31ef. The population is no longer every native row but the measured eligibility rule (see `attention_campaign_eligibility_and_pilot_registration_20260927.md`).
