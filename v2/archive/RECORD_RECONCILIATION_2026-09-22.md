# Record reconciliation, 2026-09-22: superseded text

> ARCHIVE ONLY. These excerpts preserve text removed during the 2026-09-22 reconciliation.
> They mix generations and contain stale or withdrawn claims. Do not cite them as current findings,
> decisions or instructions. Current standing is in ../RESULTS.md, ../DECISIONS.md and ../CAMPAIGN_STATUS.md.
> Existing defect forensics remain in ../../results_1_audit.md (especially F18–F20).


---

# Previous README, including the rebuild rationale

# Swiss Landscape Signatures — what we are doing, and what we are working towards

*One page. Plain language. Current as of 2026-09-06 16:20. Detail lives in the five documents linked at the end.*

## The question

**What is the visual structure of the Swiss landscape?** Not "which types exist" — whether types exist at all,
and if the landscape is instead a continuum, what its shape, its axes and its elements are, and how those bind
to language, to place, and to terrain.

## What we are building (the end state)

1. **A rigorous account of the landscape's visual structure** from ~16.6 million street-level photographs, read
   through three frozen vision backbones (DINOv3-7B, AIM-7B, V-JEPA2 — three different self-supervised
   paradigms, so nothing depends on one model).
2. **Four equal legs of representation** for every place: **image** (the backbone embeddings), **language**
   (only what the photographs themselves contain — caption terms, DINO.txt, sparse-autoencoder atoms; no
   prompts, no invented names), **patch elements** (an 8×8 lattice of region embeddings over the whole corpus,
   so structure can be located inside the frame), and **spatial form** (a frozen 3-D encoder over the LiDAR
   point cloud around each place — an equal leg, decided 2026-09-02). Two reference frames for the axes, neither
   promoted (your ruling 2026-09-03): the **family-general** frame (what all three backbones share) and a
   **DINO-specific** frame (7B × ViT-L), read against the same 7B zones.
3. **The Element Atlas** — the consumer at the end: a per-element record binding image elements to geography,
   to measured language, and to terrain, with graded (never categorical) membership in cultural geographies.
4. **Toward an own Swiss Landscape Foundation Model (SLFM)** — the terminal goal, held for its own design
   session; every instrument above is built to become its supervision and its evaluation.

## How we work (the rules that make results trustworthy)

- Every instrument is **pre-registered** and **certified on synthetic data with a known answer** before it
  touches real data; a marker pins the code it was certified with.
- Instruments **characterize, never gate** on invented metrics; verdicts are reported with their sensitivity.
- **Full data, no dimensionality reduction, no subsampling** in any defensible path; the three backbones are a
  comparison axis, never separate pipelines; partitions are conventions, geometry is the finding.
- **No prompts anywhere in the language stack.** Labels are measured terms, verbatim.
- Heavy work enters through one memory-gated queue; the public website does not change until v2 concludes.

## Where we are (2026-09-15)

**Established (accepted in RESULTS with provenance).**
- **The corpus is rebuilt and correct.** 16,576,564 frames, crops fixed, one identity key, four backbones (DINOv3-7B, AIM-7B,
  V-JEPA2, DINOv3 ViT-L) exactly aligned; every corpus read goes through one identity-verified resolver.
- **The landscape reads as a continuum on every backbone**: one connected, folded body; intrinsic dimension 12–22; the fields agree
  across models, the partitions do not. **The clustering confirm chain is complete on all four backbones: 0 candidate signatures**
  (7B 0/324, AIM 0/422, V-JEPA2 0/392, ViT-L 0/297); the only communities the co-equal paradigms recover are camera communities.
- **The continuum's directions are counted and named without prompts.** 30–35 shared cross-family axes, 51–76 in the DINO pair,
  all national in extent and environmental; three naming channels (captions, region tokens, text direction) agree on the stable
  axes; full term vectors for every pole. Regions have no directions of their own (0 zone- or lineage-specific local axes).
- **Regions are the deliverable, and they exist (11–12 Sep).** Contiguity-constrained regions derived from the content axes on a
  1-km field and tested one by one (sharper than a smooth field, reproduced by drive-disjoint halves and by another backbone, not
  capture-made): a coarse layer of 12 regions on the shared axes (10 valid), a fine map of **41 persistent lineages on the
  DINO-pair frame** (adopted 12 Sep; the 53 variety zones stay as comparison). The regions explain 28 % of atom-composition
  variance (zones 19 %, cantons 13 %). Every lineage has a profile: axis position with verbatim terms, enriched atoms with two
  language channels, caption-term clusters, geometry, exemplar montage; 1,060 lineage-specific atoms; caption floors of 1,000
  per lineage met for 30 of 41 (the rest capped by what exists).
- **Against the expert typology (STL):** the typology is recoverable from the cell field at 0.61 (single frames 0.43), subtypes
  exist inside 26 types, the plateau's agricultural subtypes and town/settlement merge visually, altitude lines are the only sharp
  lines in the country; 87 coherent patches look like a different type than their label.
- **Elements:** the ViT-L patch stream (16.58 M frames × 64 regions, certified), region axes, region dictionaries reproducible
  at 40 epochs, region terms; scene atoms with place structure (altitude the strongest layer) and capture badges.
- **Spatial:** the one-tile pilot, the national tile register and 2-m DSM, the far-level national node grid (2,824 nodes), a certified
  streaming builder; pass 0 at the widest window running.

**Running now (2026-09-15; the local-axes session runs every lane since 13 Sep).** The last caption lane of the lineage-atom
pass (molmo2, ≈ 02:00 on 16 Sep) → final terms, lineage-atom names, final profiles, RESULTS §10 closed. Spatial pass 0 (W4,
38,687 cells, ≈ 19:40 today) → the seven-site lever test.

**Built, waiting to run.** Spatial passes at the finer windows (need the cantonal / foreign fetch path); Element Atlas assembly
on the adopted region set (registration now names the lineages as the primary frame).

**Designed, not built.** Spatial stages 4–6 (instrument suite, concordance, interpretation); the field model's v2 retrain; SLFM.

**Open for the user.** Names beyond verbatim terms; coarse-layer profiles on the enlarged captions; the 80-epoch region fit and a
third caption family (held); DISK_1 mount. Week-by-week record: `v2/WEEKLY_PROGRESS_2026-07-14_to_2026-09-15.md`.

## Roadmap (updated 2026-09-15)

1. **Close the region lane** (this week): final captions → lineage-atom terms → final profiles → RESULTS §10 closed; Drive copy.
2. **Spatial record** (this week → early October): pass 0 at W4, lever decision, then the finer windows once the fetch path is
   built; stage 4 instrument suite designed; concordance with the image regions after that.
3. **Element Atlas assembly** (after 1; CPU): the lineages as the primary frame, zones as comparison, STL as an external layer;
   internal deliverable first.
4. **SLFM design session** (user-convened; nothing trains before it), then the distilled student on both cards when the spatial
   build frees them.
5. **Website** unchanged until v2 concludes.

## Where the detail lives (five documents; nothing else is live)

| | |
|---|---|
| [`CAMPAIGN_STATUS.md`](CAMPAIGN_STATUS.md) | the lane map (state · unit · next · paths) and the last 7 days of dated log |
| [`RESULTS.md`](RESULTS.md) | every accepted number with its source file; voided results listed |
| [`DECISIONS.md`](DECISIONS.md) | every dated user ruling, by theme; reversed rulings kept with both dates |
| [`FUTURE_WORK.md`](FUTURE_WORK.md) | what has been talked about but not developed |
| this page | the high-level picture |

Registered instruments (pre-registrations and design documents that running code cites) sit beside these in
`v2/`; superseded plans and logs are in `v2/archive/`; the frozen v1 record is in `../v1/`;
`../results_1_audit.md` is the forensic trail. Below: why v2 exists and what it did to the corpus (unchanged).

---

## 1. Why v2 exists (the motivation)

The project (see repo `CLAUDE.md`) derives a data-driven visual typology of Switzerland from 7,215,142
street-level images: DINOv3/V-JEPA embeddings → clustering → landscape "signatures."

**The problem we found:** ~**77% of those 7.2M images are geometrically distorted** by the scrape-time
crop logic, and the distortion is **source-specific**:
- **Google (45%)** panoramas were reprojected with an over-wide `fov=90°` square on a down-sampled
  equirect → ground-heavy views become a radial "vortex" smear.
- **Apple (27%)** stored *raw Look-Around faces* — barrel/tunnel curvature, never made rectilinear.
- **Bing (1.6%)** used a wrong cube layout → catastrophic seam-split garbage.
- Only **mapillary_sequence (21%)** is free of *panorama-crop* damage — they are native camera
  frames, so no crop logic was ever applied. **They are not, however, "clean": 4.99% is
  `camera_type=fisheye`** (~76k frames — 67% the size of the whole bing source v2 drops as
  unfixable), +2.23% unverified `null`, measured from provider metadata on 20k random rows at 100%
  resolution (`qc/seq_and_expansion_geometry.md` §1). Per the user decision of 2026-07-15 these
  frames **must be corrected or filtered — never ingested silently as "clean native"** (amendment
  #6; gate contract in `WSC_SCRAPE_SPEC.md`).

**Why this is serious, not cosmetic:** the distortion is baked into `embeddings_normed.mmap`, so the
clustering, the 32 axes, the archetypes, and the VLM names are partly measuring *crop artifacts, not
landscape*. The clearest proof: the axis-01 "rural wilderness" pole a user flagged is **398/400 Google
vortex crops on one end and 400/400 raw Apple faces on the other** — a whole axis of the "finding" is
a crop-logic artifact. **You cannot fix this by filtering; the pixels must be re-cropped and every
affected embedding re-extracted.**

**Why it grew into a full rebuild (the opportunity):** re-cropping forces a fresh corpus on a new row
space anyway (the old alignment breaks — see below). Rather than three separate rebuilds, v2 does all
of it *once*: **correct the crops + fix the manifest + grow the dataset + complete deferred v1 work.**

---

## 2. What v2 does (the tasks) — and why each

| # | Task | Why |
|---|---|---|
| **A** | **Correct the crops** — Apple reprojected in place; Google/mapillary_pano re-downloaded & reprojected at a correct FOV; Bing dropped | Remove the geometric distortion at the source, so embeddings measure landscape, not crop artifacts |
| **B** | **Fix the manifest to industry standards** — a stable `image_uid` join key; provenance + license; real dedup; a datasheet; reproducible splits | The current corpus joins tables *by row position* (geodata/LABES have no key) — this already caused a silent misalignment that understated a result 13× (the "F8" bug). `image_uid` makes that class of error **impossible**. And a first-class dataset needs provenance/license/versioning. |
| **C** | **Expand — take ALL new Mapillary, thinned, minus 360° panos (≈ 6.84M)** | Scale-up: "as many as we can get." The census found 7.18M new CH Mapillary at ~10 m thinning; ~336k `is_pano` frames are excluded (D7 — panos may only enter via the mapillary_pano reprojection lane; exact recount owed by the WS-C scrape spec). Off-road + urban density are prioritization orderings, not caps (D11). Clean native flat frames, CC-BY-SA. **→ v2 ≈ 13.8M pre-attrition.** |
| **E** | **Re-extract all embeddings (3 backbones)** | Every re-cropped image needs a fresh embedding; the corrupted ones must not survive. **Everything re-extracts — the clean mapillary_sequence rows too (reuse dropped, D6)** — one extraction generation, no source-aligned split. Three backbones spanning **three distinct SSL paradigms** — **DINOv3-7B** (self-distillation), **AIM-7B** (autoregressive pure-pixel, at its native 224px), **V-JEPA2** (masked-latent, at its native 384px) — so the finding is representation-general *across objectives*, not just across model sizes (D17: AIM-7B **replaces** DINOv3 ViT-H/16+). Framing is identical everywhere (the same corrected 518 crop); only each model's input resize differs. |
| **F** | **Rebuild the entire downstream + re-derive interpretation** | Clustering, axes, archetypes, VLM names, the bidirectional model, the webapp all sit on the embeddings — they must rebuild on the corrected corpus. Interpretation is re-derived *from scratch* (never ported forward), and this is the moment to also run the deferred v1 probes (see `DEFERRED_BACKLOG.md`). |

---

---

## Changelog (consolidation)

- **2026-09-02** — Records consolidated under the user's rule (keep accepted results; itemize finished /
  queued / developed / designed; talked-about-only → future work). Root v1 docs frozen into `v1/`; 25
  superseded v2 docs + the 07-14→08-25 log archived; `DECISIONS.md`, `RESULTS.md`, `FUTURE_WORK.md` created;
  `CLAUDE.md` reduced to repo guidance. Earlier changelog entries (07-14 → 07-17) are in
  `archive/CAMPAIGN_LOG_2026-07-14_to_2026-08-25.md` and `DECISIONS.md`.


---

# Previous campaign headline and lane map

# v2 CAMPAIGN — CURRENT STATE (the anti-staleness anchor)

## ★ LIVE STATE — 2026-09-15 (Mon) 13:00 (read this block first; everything below is history)

**Mandate (user 2026-08-23): finalize/execute/close out geometry + language + clustering. Deliverable (user 2026-09-11): VALID REGIONS,
each characterised by embeddings, geometry and words. Queue ownership (user 2026-09-13 21:30): the local-axes session runs and records
every lane; the pipeline session keeps the documents and a read-only watch.**

### LANE MAP — 2026-09-15 13:00

| Lane | State | Unit / gate | Next → done when | Where |
|---|---|---|---|---|
| **Clustering confirm chain** (4 backbones) | **COMPLETE: 0 candidate signatures on every backbone — 7B 0/324 · AIM 0/422 · V-JEPA2 0/392 · ViT-L 0/297 (09-12 14:27)** | — | closed | RESULTS §5 |
| **Geometry battery** (4 backbones) | COMPLETE (ViT-L 09-10 20:04): continuum, folded, ID 12–22 | — | closed | RESULTS §2 |
| **Axes** (F3 35 · FD 76 · FDt 67 · local axes · extent · full term vectors) | **COMPLETE 09-14 09:30** (environment-axes lane closed) | — | names await approval | RESULTS §3–3f |
| **Content regions** (s44–s52; the deliverable) | fine map = **45 FD persistent lineages (fixed key, adopted 09-17)**, coarse = F3 K 12; 41 profiles on the enlarged captions; backfill (atoms, extent, local axes, registration) DONE; STL discovery DONE | (molmo2 lane stopped 16:08; was `captions-fd-atoms-molmo2-r2`) (GPU 1, ≈ 02:00 09-16) → `fd-closeout-chain` (local-axes) | terms → lineage-atom names → final profiles → RESULTS §10 closed | RESULTS §10–11 |
| **Dictionaries → convergence** (NEW 09-15 16:20, `v2/sae_fit_to_convergence_prereg.md`) | **RUNNING**: region primary CONVERGED under patience 2 (seeds at e110 / e100 / e120, FVU 0.1218 / 0.1226 / 0.1211); **real cooldowns running since 09-17 12:54** (the first ones trained at full rate — F18); then the chain (≈ 18 Sep) · 7B scene (`sae-scene-conv-7b-s0/-s1/-s2`, one seed per unit on GPU 0): seed 0 reached a single sub-threshold gain at e55 (FVU 0.1714) and resumes under patience 2; seeds 1/2 at e35 (0.1748 / 0.1746); then the cooldown and the corpus encode at the cooled endpoint | gate 45 G / 40 G | region: chain tail (codes → link → consensus → reg. 3) automatic; scene 7B: corpus encode at the end → then ViT-L, AIM, V-JEPA2 scene | RESULTS §8/§8b |
| **Language** (captions 4 families; SAE matches; DINO.txt bridge + atom pass; zone concepts) | caption stores: main 55,971 · targeted atoms 69,965 · lineages 10,281 · lineage atoms 238,372 gemma4 done, **molmo2 STOPPED 09-15 16:08 at the user's ruling (resumable; re-selected on the converged 7B dictionary)**; FD close-out waiter stopped | — | resumes after the 7B scene dictionary converges | RESULTS §4 |
| **Element naming** (source 2 = DINO.txt split-half validation, s37b; source 3 = region-crop captions, s37c, `v2/region_crop_captions_prereg.md`; name precision s37d; activation-seeded segmentation DESIGNED `v2/activation_seeded_segmentation_prereg.md`, runs after the dictionaries cool and the caption lanes close) | s37b DONE 16:39 on e40: **13,579 / 32,693 atoms validated; core 93.5 % / 95.2 %** (RESULTS §8c; re-runs on conv) · s37c preparation DONE 21:48 on DISK_1: 2,071 core atoms, **205,387 crops on disk** (126 missing) from 99,851 frames, 200/200 crops byte-exact on re-derivation; region-index convention verified (sky atoms mean row 1.6 of 8, dashboard atoms 6.9); visual QC (`region_crops/qc_montages/`): concrete-wall and piste-pole atoms 16/16 crops show the element, the waterfall and tunnel atoms only partly — their aligned tokens carry scene context, which is exactly what the crop captions will separate | `s37b-validation` 40 G · `region-crops` 40 G | caption lanes + statistic on the CONVERGED region core | RESULTS §8c |
| **Patch stream → region axes / SAEs / terms** | COMPLETE (40-epoch dictionaries, terms, fill-free agreement) | — | — | RESULTS §7–8c |
| **Spatial leg** | **SET ASIDE 2026-09-21 21:31** (user: "it was too ambitious to try to do that part right now"); data and outputs deleted locally and on Euler 22:03–22:06; code, notes and registries kept; the W4 records on EXTERNAL_3, the atlas S1 layer and the spatial environments / weights await the user | — | resumes only on the user's word (downloads, DSMs and records would be rebuilt) | RESULTS §6 (record of what was measured), `v2/spatial/` |
| **Partition & atlas** (NEW 09-16: user "get rid of the 1 km convention entirely" 12:05 / "go ahead, keep the 1-km squares on disk" 12:30; atlas strategy 11:50) | adaptive equal-count partition REGISTERED 12:15 (40,594 cells, min 200 frames, floor 12.5 m; `v2/partition/`, battery PASS) + geometry primitives certified; **content regions re-running on the partition** (`regions-partition`, CPU: s39 units done → s44 F3 regions at 150/200 nulls → FD next; 1-km roots untouched as the comparison layer); atlas figures P1 · D1 (from code inventories) · A1 axis maps · A2 regions · T1 vocabulary · C1 capture · S1 spatial delivered; interactive site served at 127.0.0.1:8765 | `regions-partition` (40 G, CPU) · `atlas-cell-samples` (thumbnails 146k/162k) · `atlas-site` | A2 on the partition when F3/FD regions land → s45/s46/s47/s49 + s39 regional atoms ported to the partition → atom sheets ONLY on the converged dictionaries (16:20 rule) | `v2/partition/`, `v2/atlas/{figures,layers,site,inventory}`, `outputs_v2_7b/{regional_atoms_P,content_regions_P}`, `v2/ATLAS_DESIGN.md`, RESULTS §5b + §6 |
| **Attention lane** (review session review-2026-09-21-76; user 2026-09-21 15:32 → 20:58) | **BUILT + RE-CERTIFIED on CPU 2026-09-22 00:20 with the 23:13 rulings** (`graph_pipeline/attention_lane/corpus_pass.py` sha1 5f74970f, config b109a492, battery 73/73, 8-photo + real-shard CPU smokes, verify ok; drafts updated, still DRAFT; driver `scripts/one_off/_run_attention_corpus_pass.sh` NOT launched: refuses unless ATTN_PASS_GO=1, the registration has lost its DRAFT line, the store is decided and both GPUs are free; FULL layout measured 1,326 GiB (1.42 TB) over six output families with separate roots; placement PROPOSED 09-22 00:28, fits WITHOUT exFAT after the DISK_1 cleanup (root: raw vectors 507 + MoGe-3 grid 101 GiB, leaves ~126; DISK_1 ntfs3: aligned vectors 507, leaves ~17; DISK_2: words 116, leaves ~44; EXTERNAL_4: graph 95, leaves ~23; the pass stops safely at any drive's margin, exit 77, no retry) — awaiting the user's approval with both drafts and the Google / Apple gravity choice; runtime ~4.9 days with ~15 CPU pool cores; refuses to start before the scene caption backfill's DONE marker). Done: 48-photo CPU looks (16:19, 16:52), Depth Anything V2 CPU look (18:23), MoGe-3 depth reliability test + faster-settings re-run (20:27–20:43); adopted: MoGe-3 1369 tokens / refine 0 / fp16, one read per photo, near/far at 30 m with a ×1.25 band (24–37.5 m) | none | build + certify the single-read corpus pass (ViT-L attention graph + DINO.txt node vectors + MoGe-3) with **word scoring as its final automatic stage** (vocabulary-sha1-stamped word files; readers refuse a mismatch; the campaign watch flags "rescore needed"); registration text needs the user's approval; runs AFTER the scene caption backfill, on the user's go | `graph_pipeline/attention_lane/`, `v2/attention_spatial_index_prereg.md` (draft), `v2/attention_graph_pass_prereg.md` (draft) |
| **Element Atlas** (capstone consumer) | code + battery PASS; registration names the FD lineages as the primary frame (09-12) | not launched | assemble only after BOTH dictionaries have converged and the two-witness names exist (sequencing audit 09-15 16:20) | `config/element_atlas_registration.yaml` |
| **Ops** | rebooted 09-15 09:57; DISK_2/DISK_3 remounted; DISK_1 mounted by the user 09-15 14:59; region convergence dirs moved to DISK_1 22:25 (`/media/jubooz/DISK_1/v2_region_sae_conv`, symlinked; user: "store it where it fits"); the 7B scene convergence files stay in `outputs_v2_7b/interrogation/` (stem-named files, ≤ 25 GB; a per-file symlink would be replaced by the checkpoint writer); root 114 G free | — | — | — |

Volumes (avail, 09-16 11:40, after the tier-1/2 deletions): root 269 G · DISK_1 510G · DISK_2 105G · DISK_3 94G · EXTERNAL_3 691G · EXTERNAL_4 92G · Data_1 844G · Data_2 0.

Dated state, one line each:


---

# Removed excerpt from DECISIONS.md

### 2026-09-21 21:37 — attention lane: MoGe-3 refine 0 as the default, the 33×33 depth + normal grid kept; metric depth under measured error

User, verbatim, relayed by the review session (review-2026-09-21-76; receipt 21:37:24): **"yes. I mean i do want metric depths
controlled by error to be part of the spatial information not just relative positions. I will take whatever accuracy we can get
but don't want to lean on measurements that we know are wildly inaccurate. does that balance make sense?"**
(1) ADOPTED (the "yes"; the refine-0 part superseded 09-22 10:53 by refinement = 1 pending re-certification): MoGe-3 stays at refine_steps 0 for the corpus pass (each refinement step ≈ +1 day on the combined pass,
with identical accuracy at the 33×33 grid on DIODE), AND the pass keeps MoGe-3's 33×33 depth + normal grid (~108 GB more) so
thresholds can change later without re-running MoGe-3.
(2) PRINCIPLE (user's words): metric depth, controlled by its measured error, is part of the attention graph's in-photo spatial
index, not only relative positions; measurements known to be badly inaccurate are not leaned on. (This is the per-photo index of
the attention lane, not the LiDAR spatial leg set aside at 21:31.) The review session's distance tiers from the DIODE error
profile are a proposal, NOT yet ruled. Context, user 21:23:30 in that session: "i'm freeing up space in the other chat now. i
think we should be able to reclaim enough space." (the full node-vector design needs ~1.3–1.4 TB).



---

# Removed excerpt from RESULTS.md

## 5c. Content regions on the adaptive partition — F3 (2026-09-16 18:22; `outputs_v2_7b/content_regions_P/F3`; the 1-km run stays on disk as the comparison layer)

Same instrument (s44: contiguity-constrained Ward on the capture-residualised F3 cell field, K ladder, four validity tests: sharper-than-smooth against 200 Gaussian-field nulls, split-half, cross-backbone AIM / V-JEPA2, capture), geometry through the partition primitives (queen adjacency to order 3, metre variograms, GRF null on a 150 m lattice). 40,594 cells (all in one component), 4,550,470 drawn frames (cap 120 per cell), split-half reliability of the cell field r median 0.699 (0.50–0.92), practical variogram range median 5.8 km, nugget share 0.26. Validity ladder, partition vs 1-km comparison layer (n_valid / n_regions, share of cells in valid regions, split-half ARI, ARI AIM, ARI V-JEPA2):

| K | partition | 1-km layer |
|---|---|---|
| 6 | 4/6 · 0.95 · 0.66 · 0.71 · 0.71 | 4/6 · 0.73 · 0.42 · 0.60 · 0.58 |
| 8 | 5/8 · 0.92 · 0.69 · 0.82 · 0.79 | 6/8 · 0.73 · 0.54 · 0.49 · 0.59 |
| 12 | 7/12 · 0.83 · 0.43 · 0.77 · 0.77 | 10/12 · 0.73 · 0.42 · 0.69 · 0.58 |
| 16 | 9/16 · 0.69 · 0.40 · 0.69 · 0.48 | 13/16 · 0.88 · 0.31 · 0.52 · 0.34 |
| 24 | 11/24 · 0.55 · 0.37 · 0.64 · 0.45 | 15/24 · 0.77 · 0.34 · 0.60 · 0.43 |
| 48 | 19/48 · 0.36 · 0.38 · 0.50 · 0.40 | 24/48 · 0.50 · 0.37 · 0.62 · 0.46 |

**s45 geographic structure on the partition — F3 (2026-09-16 23:02; `content_regions_P/F3_{boundaries,long,short,types}`):** 136,129 first-order edges over 40,594 cells. Known lines vs the smooth-field null (contrast = mean jump on crossing / non-crossing edges): altitude bands 1.754 vs null 1.340 ± 0.006 (z 69, visible), the s44 K 16 region lines 2.802 vs 1.377 (z 167), while canton (1.112 vs 1.295, z −19), zone_k48 (1.297 vs 1.329, z −4) and biogeoregion (1.287 vs 1.327, z −3) lines sit BELOW the null — the same reading as the 1-km layer (altitude yes, administrative/zone lines no). Axes carrying the display boundaries: axis 3 (ski · snowy · pristine vs canopy · leaf · forest) 0.20, axis 1 (canopy · leaf · woodland vs lane · car · drive) 0.08, axis 14 (skier · ski vs rugged · rocky) 0.07, axis 4 (snow vs countryside · rural) 0.06, axis 2 (expansive · horizon vs residential · architecture) 0.05 (1 km: 0.15 / — / 0.07 / 0.11 / 0.04). Range split at the median practical range 5.8 km: 18 long-range axes (up to 75 km) regionalise at working rung 32 (valid per K 4, 6, 7, 10, 15, 16, 22, 25, 28), the 17 short-range axes (1–5 km) at rung 6 (3, 3, 3, 4, 9, 10, 12, 16, 19) — long-range axes carry the regions, short-range ones the texture, as on 1 km.

**RAW on the partition (2026-09-17 02:32; 64-component PCA of the cell-mean 7B embedding, working rung 32 vs 64 on 1 km)** — (n_valid / n, cells in valid regions, split-half ARI): K 6: 3/6 · 0.73 · 0.74 (1 km: 4/6 · 0.69 · 0.75); K 8: 4/8 · 0.70 · 0.71 (7/8 · 0.89 · 0.52); K 12: 8/12 · 0.78 · 0.63 (10/12 · 0.86 · 0.54); K 16: 10/16 · 0.65 · 0.64 (12/16 · 0.85 · 0.46); K 32: 16/32 · 0.28 · 0.45 (19/32 · 0.54 · 0.51). Same pattern as F3 and FD: split-half reproducibility rises at K 8–16 on equal-count cells (0.63–0.71 vs 0.46–0.54), fewer regions pass the validity tests, working rung halves. All three routes (F3, FD, RAW) now exist on the partition beside their 1-km counterparts.

**s49 on the partition (2026-09-17 00:45; `content_regions_P/{persistence,stl_check}`):** persistent lineages across the region ladders (all-routes run 03:11) — F3 32 lineages (23 over ≥ 2 rungs, map coverage 0.98), FD 32 (25, coverage 0.95), RAW 37 (23, coverage 0.94) against 41 FD lineages on the 1-km layer. STL typology from the cell field (37,412 typed cells, 37 types, majority baseline 0.183; 5-fold by 5-km centroid blocks; accuracy / balanced / top-3; 1-km values in brackets): coordinates-kNN 0.703 / 0.601 / 0.918 (0.685 / 0.569 / 0.956), F3 logistic 0.478 / 0.338 / 0.796 (0.442 / 0.331 / 0.754), FD logistic 0.601 / 0.512 / 0.884 (0.595 / 0.519 / 0.881), RAW logistic 0.604 / 0.518 / 0.888 (0.613 / 0.542 / 0.891), F3 + coordinates GBM 0.615 / 0.495 / 0.861 (0.552 / 0.444 / 0.775) — the typology recovery from the cell field is unchanged by the place unit. STL lines: contrast 1.402 vs smooth null 1.270 ± 0.005 (z 25.5; 1 km: z 28.1); type pairs above the null 21 of 129 (1 km: 21 of 127). The PERMANOVA of the typology on the atom composition is DEFERRED on the partition: the regional-atom fields are atom-dependent and wait for the converged dictionary (ruling 2026-09-15 16:20).

**FD on the partition (2026-09-16 22:33, 76 axes, working rung 32 vs 64 on the 1-km layer)** — (n_valid / n, cells in valid regions, split-half ARI, ARI ViT-L): K 6: 3/6 · 0.77 · 0.75 · 0.48 (1 km: 4/6 · 0.85 · 0.63 · 0.73); K 8: 4/8 · 0.76 · 0.66 · 0.72 (6/8 · 0.85 · 0.72 · 0.82); K 12: 5/12 · 0.60 · 0.67 · 0.75 (9/12 · 0.85 · 0.61 · 0.77); K 16: 8/16 · 0.60 · 0.72 · 0.82 (8/16 · 0.39 · 0.62 · 0.53); K 24: 14/24 · 0.56 · 0.43 · 0.77 (13/24 · 0.39 · 0.55 · 0.65); K 32: 16/32 · 0.35 · 0.38 · 0.69 (20/32 · 0.40 · 0.48 · 0.63). Same reading as F3: the split-half reproducibility of the coarse DINO-pair regionalisation rises on equal-count cells (0.67–0.75 at K 6–16) and the cross-backbone agreement holds or rises from K 12, while the sharper-than-smooth test admits fewer regions at K ≤ 12 and the working rung moves from 64 to 32. Figures `A2_FD_K12_partition.png`, `A2_FD_K32_partition.png`.

Working rung 16 on the partition (48 on the 1-km layer). Reading: on equal-count cells the coarse regionalisation is markedly more reproducible — at K 6–12 the split-half and cross-backbone agreement rise by 0.1–0.3 and the valid regions cover 83–95 % of cells — while fewer regions pass at K ≥ 12 (7/12 vs 10/12), i.e. the 1-km lattice had been counting regions carved from sparse alpine cells that the equal-count partition merges. Alignment with the external layers is unchanged in kind (AMI zone_k48 0.44 vs 0.40 at K 12; biogeoregion 0.43 vs 0.46). FD on the partition follows; the per-region profiles, atoms and the remaining chain (s45–s49) are re-run on the partition before any of this replaces the §10 numbers. Figure `v2/atlas/figures/A2_F3_K12_partition.png` (+ K16).



---

# Removed excerpt from RESULTS.md

## 8b. Region SAEs (s36, prereg `v2/region_sae_prereg.md` REGISTERED 2026-09-02 19:20 + Amendments 1–2; battery 6/6; fit rows = the 200,000-frame fit sample × cells, 5 km-block held-out; run 2026-09-05 20:39–23:23)

- **8×8 ViT-L aligned tokens (L2-normed), registered grid, held-out FVU / dead fraction / L0 (seeds 0,1,2 within 0.003):** primary **32768 / k 64: FVU 0.159–0.161, dead 0.18–0.23, L0 64.4**; 16384 / 64: 0.159–0.162, dead 0.12–0.13; 32768 / 32: 0.209–0.212, dead 0.39–0.41; 16384 / 32: 0.208–0.212, dead 0.28–0.30. Dictionary size does not move the reconstruction at fixed k (dead atoms absorb the extra width); k does (64 → 32: +0.05 FVU).
- **4×4 check arm (16384 / 32, three seeds):** Layer-A 7B 0.133 (dead 0.04), AIM 0.118–0.120 (dead 0.08–0.11), V-JEPA2 0.121–0.122 (dead 0.04–0.06); ViT-L pooled 4×4 0.216–0.219 (dead 0.11–0.13) — the pooled aligned tokens are the hardest of the four views to reconstruct at k 32.
- **Corpus-wide codes (40-epoch primary, seed 0; Amendment 4) DONE 2026-09-10 11:06:** full top-64 per region over all 1,060,900,096 regions of 16,576,564 frames; compact int16/fp16 CSR, 267 GB, `/media/jubooz/EXTERNAL_3/v2_patch_vitl/region_sae_codes/lattice8_vitl_m32768_k64_s0_e40/`. **Panel:** all 32,768 atoms fire somewhere in the corpus (0 corpus-dead; the 36–42 % "dead" is held-out-eval only), 15 layout atoms, **505 nuisance suspects** — 357 at 20 epochs, 85 at 2: longer fits resolve more capture-correlated structure into its own atoms, so the nuisance badge matters more with the budget, not less (`atoms.parquet`, `panel_summary.json`).
- **Link stage DONE 2026-09-11 06:49** (`link_report.json`; registered matcher = image co-firing on the 200k fit frames, pooled-standardised permutation p, BH over live atoms, T1 = mutual-best + significant): seed pairs T1 **2,817 / 2,825 / 2,819** of 32,768; **atoms stable across all three seeds: 1,114**. Region↔CLS (7B m32768 k64 scene atoms): **1,976** T1 links (mutual-best 2,912 of 26,762 live CLS atoms). 4×4 three-backbone tiers (ViT-L 8×8 codes max-pooled to 4×4 vs the Layer-A SAEs): T1 7B 1,178 · AIM 941 · V-JEPA2 1,290 (significant non-mutual partners 12,201 / 0 / 10,156).
  - **Budget comparison (superseded, kept as the comparison only):** 20-epoch codes — seed T1 2,360 / 2,480 / 2,382, 717 three-seed-stable, CLS T1 1,896, tiers 1,328 / 985 / 1,438, 357 nuisance suspects; 2-epoch codes — 789 / 757 / 800, 74 stable, CLS T1 1,553, tiers 1,311 / 1,085 / 1,488, 85 nuisance suspects.
- **Consensus-atom set (DECISIONS §5, image co-firing) on the 40-epoch codes, DONE 2026-09-11 07:14** (`consensus_atoms.json`; `atoms.parquet` columns `consensus_mutual_best` / `consensus_transitive` / `cofire_partner_s{1,2}` / `cofire_corr_s{1,2}`): per seed pair **2,837 / 2,850 / 2,832** mutual-best partners by frame-max Pearson correlation over the 200,000 fit frames (matched-pair r median 0.84; 1,695–1,743 pairs at r ≥ 0.8), **2,070 atoms mutual-best across all three seeds, 1,636 transitively consistent** (20 epochs: 1,586 / 1,184). The 1,114 atoms the certified permutation matcher calls stable are contained in them (1,113 / 1,114), so the two routes still agree and the permutation test remains the stricter one. **The consensus atoms remain the interpretable core:** 35.7 % have a T1 link to a 7B scene (CLS) atom vs 6.0 % of all atoms (20 epochs: 35.5 % vs 5.8 % — the ratio is budget-invariant), with 203 nuisance suspects and 15 layout atoms among them. Read the regional test on this set as well as on all atoms (Euler ViT-L arm, running on these codes since 06:51).
- **Seed stability, characterised (not gated; supplementary `scripts/one_off/_s36_seed_cos_diag.py`):** the decoder-direction best-match cosine between seeds stays at the random level throughout the budget sweep (median 0.13 — the random-direction maximum in 1024-D over 32,768 candidates), while the number of atoms with a genuine partner grows with training (≥ 0.8 partners per seed pair: 130 at 2 epochs → 1,349–1,380 at 40; see the fit-budget table below). **Calibration against the CLS SAEs** (same trainer, same measure): the 7B m16384/k32 seeds give ~912 of 16,384 atoms ≥ 0.8 (5.6 %); the 40-epoch region fits reach 4.1 % (1,349 of 32,768), the same order. So the region dictionary's reproducible core is comparable to the scene dictionary's once the fit budget matches; the bulk of both dictionaries remains seed-specific.
- **Fit-budget sensitivity (Amendment 3, 20-epoch refit of the primary, seeds 0/1/2, DONE 2026-09-06 23:41; `lattice8_vitl_m32768_k64_s{0,1,2}_e20/`):** 29,160 steps (seed 1: 30,580 after a checkpoint resume), 1.0–1.8 h each on a shared card. Held-out **FVU 0.130 / 0.130 / 0.130** (2 epochs: 0.159–0.161), **dead 0.38 / 0.38 / 0.40** (2 epochs: 0.18–0.23), L0 62.9–64.1. **Seed reproducibility rises ~7×:** decoder-direction partners with cos ≥ 0.8 per seed pair 922 / 940 / 941 (≥ 0.9: 463–488; 2 epochs: 130 / 129 / 134), **647 atoms reproducible across all three seeds** (2 epochs: 80) — ≈ 4.7 % of the ~20k live atoms, the same order as the CLS SAEs (5.6 %). The median best-match cosine stays at the random level (0.13): the bulk of the dictionary is still seed-specific; the reproducible core grows with the budget but remains a small minority. Axis-subspace energy of the atoms unchanged (median 0.147 vs 0.124 random). Corpus re-score, panel and link on the e20 codes are the bullets above (the 2-epoch corpus-level numbers are superseded).
- **Seed-agreement curve over the fit budget (DECISIONS §5; primary 32768/64, three seeds per point, same data, same 5 km holdout; DONE 2026-09-09 13:28):**

  | epochs (steps) | held-out FVU | dead fraction | decoder partners cos ≥ 0.8, per seed pair | stable across all 3 seeds | co-firing mutual-best across all 3 seeds |
  |---|---|---|---|---|---|
  | 2 (2,916) | 0.159–0.161 | 0.18–0.23 | 130 / 129 / 134 | 80 | — |
  | 5 (7,290) | 0.144 | 0.31–0.35 | 336 / 333 / 340 | 216 | — |
  | 10 (14,580) | 0.136 | 0.36–0.40 | 551 / 563 / 569 | 371 | — |
  | 20 (29,160) | 0.130 | 0.38–0.40 | 922 / 940 / 941 | 647 | 1,586 (1,184 transitive) |
  | **40 (58,320)** | **0.126–0.127** | 0.36–0.42 | **1,349 / 1,380 / 1,363** | **956** | (pending, chain running) |

  **The low seed reproducibility of the registered 2-epoch grid was a fit-budget artefact, not a property of the region tokens:** every measure improves monotonically with training (reproducible atoms ×12 from 2 → 40 epochs, 80 → 956, while FVU falls 0.159 → 0.126). **Returns are diminishing but not exhausted at 40 epochs** (user ruling 2026-09-09): doubling 20 → 40 epochs bought 0.004 FVU and +48 % reproducible atoms, against 0.029 FVU and ×8 over 2 → 20. The dead fraction has stopped rising (0.36–0.42 at 40 vs 0.38–0.40 at 20). The median best-match cosine stays at the random level (0.13) throughout — the reproducible core grows, the bulk of the dictionary stays seed-specific — and the dead fraction rises with the budget, so a longer fit buys agreement at the cost of live vocabulary. The registered comparison arms (4×4 Layer-A) keep their 2-epoch fits, so cross-lattice comparisons of *dead fraction* are budget-confounded and are not made.
  - **Fit to convergence (Amendment 5 / `v2/sae_fit_to_convergence_prereg.md`; resumed from the e40 checkpoints under tag `conv`, 10-epoch increments, stop when the held-out-FVU gain over an increment < 0.0005; run 2026-09-15 16:14 → 09-16 06:28 on GPU 1):** seed 0 e50 0.1250 → e60 0.1242 → **e70 0.1242 (converged, gain −0.00007)**; seed 1 e50 0.1258 → e60 0.1242 → **e70 0.1238 (converged, gain 0.00044)**; seed 2 e50 0.1261 → e60 0.1242 → e70 0.1230 → **e80 0.1235 (converged, gain −0.00048)**. The converged seed 0 carries the chain (corpus codes, panel, link, consensus, reg. 3) — numbers follow when it lands; the e40 rows above are then superseded.
  - **Cost of extending the curve (for the ruling, nothing launched):** a 40-epoch primary fit is ~3.6 h per seed on one card at the measured rate (20 epochs took 1.0–1.8 h depending on co-tenancy), so **~11 GPU h for three seeds**; propagating a new budget to the deliverables costs another **~6 h corpus re-score + ~6 h link** and invalidates the current e20 codes, atom table, consensus set and reg. 3 outputs (they would all re-run: reg. 3 ≈ 2 h). Total ≈ 25 GPU h for one further point on the curve. The alternative reading is that the curve has already answered the §5 question — the weakness was training, not the dictionary — and that 647 seed-stable / 1,586 consensus atoms is a workable interpretable core.



---

# Removed excerpt from RESULTS.md

## 8c. Region ↔ term scoring (s37, prereg `v2/region_term_scoring_prereg.md` REGISTERED 2026-09-02 19:20 + Amendment 1 maxT + Amendment 2 channel-B hygiene; battery 14/14 incl. the GPU-form identity and the hub gate; run 2026-09-11 07:15–08:10 on the 40-epoch codes, `REGION_TERMS_DONE.marker`, config stamp `lattice8_vitl_m32768_k64_s0_e40`)

- **Vocabulary:** 11,571 caption terms with ≥ 50 frames (7,015 multi-word; the bridge top-400 all present) over the **55,971 captioned frames**; deterministic order with `vocab_sha1` stamped into both DINO.txt text matrices (F17 fix — a re-sort had silently scrambled them).
- **Channel A over the UNION caption set (user ruling 2026-09-11, DECISIONS; main 55,971 stratified frames ∪ 69,965 targeted frames, disjoint, all in the 7B manifest → **125,936 captioned frames**, vocabulary **13,460** terms ≥ 50 frames): 14 / 32,685 atoms carry a family-wise-significant term (all *sky*), and 127 / 510 axis poles do.** Doubling the caption corpus moved the ON sets and the poles but not the atom verdict:

  | | 55,971 frames (11,571 terms) | 125,936 frames (13,460 terms) |
  |---|---|---|
  | atoms with ≥ 30 caption frames | 30,554 | 32,685 |
  | ON-set frames per atom (p10 / median / p90) | 42 / 101 / 2,138 | 74 / **167** / 3,623 |
  | best-term z (median / p90 / p99) | 1.30 / 3.18 / 4.44 | **2.26** / 3.73 / 4.82 |
  | atoms with a family-wise term | 12 | **14** |
  | atoms at p ≤ 0.2 | 52 | 59 |
  | axis poles with a term | 81 / 510 | **127 / 510** |

  **Reading:** the evidence per atom genuinely improved (ON sets ×1.65, median best-term z 1.30 → 2.26) and the *pole*-level channel gained 46 more significant poles, but atom-level significance is capped by the maxT bar over 13,460 terms, so it moves 12 → 14 — and every one of those is the near-ubiquitous *sky* atom type (ON sets 63k–120k frames). Only 10 of the 2,066 consensus atoms have any significant term. **Caption presence remains unable to lexically ground patch-level atoms at 32k-atom resolution even with 2.25× the captions; what the targeted pass bought is axis-pole vocabulary, not atom names.** The union is model-heterogeneous per frame (main store: gemma4, gemma4_26b, qwen35, molmo2; targeted: molmo2 + gemma4) — a power difference across frames, not a bias in the statistic, since the block-permutation null conditions on the frames themselves.
- **Channel B, amended (per-modality centering + hub-corrected per-term reference over 200,000 random fit-sample regions + maxT bar): the rankings are the deliverable and they are object-level.** Centering flattens the per-term baseline (m_t median −0.0002, s_t 0.040), so the hub terms the raw cosine used to return are gone. On the seed-reproducible core the names read as an element vocabulary — on the union vocabulary (13,460 terms, run 2026-09-11 12:43): *tall noise barrier · noise barrier · large overpass · large concrete overpass · high-voltage pylon*; *cascade · waterfall · cascading waterfall · falls*; *birch · birch tree · autumn day · aspen*; *coastal area · coastal region · coast · coastline · island*; *pannier · backpack · bag*; *busy route · merging · rush hour · multiple lane*; *smooth gray surface · gray wall*; *guided tour · crowd · outing* — **5,364 distinct top-1 terms over 32,767 atoms**, all measured caption terms (Ø audit clean: no prompts, nothing outside the inventory). The larger caption corpus sharpens the phrasing (e.g. *noise barrier* → *tall noise barrier*, *coastal* → *coastal region*) without changing which atoms are nameable. Outside the reproducible core generic caption terms dominate the top-1 position (*designate*, *detailed appreciation*, *storefront*), so `consensus_mutual_best` / `seed_stable` are the filters for any published naming.
  - **Its significance bar is reported as FAILED, not as a result:** every atom and every pole clears z ≥ 4.21, median 3,634 terms per atom (p10 2,004, p90 5,431). The null draws *random* region sets of the condition's size while an atom's regions are selected for co-activation and are far more homogeneous, so the reference standard error is much too small. No "n significant terms" from channel B may be quoted; a selection-aware null is registered in FUTURE_WORK, unrun.
  - Corpus-wide per-region terms: top-3 hub-corrected terms for all 1,060,900,096 regions, 12 GB (`region_top3_terms_c` on EXTERNAL_4, symlinked as `region_terms/region_top3_terms`).
- **Channel-B name validation — what its random-dictionary baseline shows (2026-09-17 14:53, corrected reading 15:20).** The Amendment-3 statistic was run UNCHANGED on a random dictionary (32,768 random unit decoder rows in the aligned space, encoder = decoderᵀ, threshold matched so the mean number of active atoms per region equals 64, same 200,000-frame fit sample; `lattice8_vitl_m32768_k64_s0_random`). Headline rates are NOT comparable as they stand: a random direction always fills its top-2,000-region quota (median 2,000 regions) while real atoms have a median of 282, and the pass rate rises steeply with the number of regions averaged. **Matched on that power the two are close: in the top region band (1,626–2,000 regions) real atoms pass at 84.1 % and random directions at 88.0 %; in the lowest band 18.9 % against 40.9 %.** Unmatched totals: real 41.5 % of 32,693 powered atoms, random 80.1 % of 31,715. **Reading: split-half reproducibility of a term ranking mostly measures how many regions were averaged, not whether the direction is a real visual element — at matched power a random direction reproduces as well as a trained atom, so passing it is not evidence that a name describes an atom.** The reproducible core does exceed the matched baseline, but modestly: 95.9 % in the top band against 88.0 % (94.4 % of the 2,051 core atoms overall). The bar is therefore withdrawn as *evidence of naming* and the count "13,579 validated names" is deleted; channel B keeps its RANKING, to be read only where an independent witness agrees (source 3 crop captions, the two-witness rule) or where the name is precise on the atom's own crops (s37d). A contrastive replacement — the atom's regions against OTHER atoms' regions, matched on region count, the selection-matched contrast the crop statistic already uses — is registered before any re-run (`results_1_audit.md` F20).
- **Agreement badge (channel A × channel B): 0 / 32,685 atoms agree** on the union run. The agreement statistic is now reported fill-free (`agreement_summary.json`, 2026-09-11 15:18): the two top-lists share a median of **0 terms** (p90 2; overlap@10 mean 0.007, overlap@50 mean 0.17), a Spearman on the shared terms is computable for only **41 of 32,685 atoms** and is centred on zero there (median −0.03, q05 −0.70, q95 +0.80). The registered `spearman_top` (median −0.470) is retained as `spearman_top_FILL_BIASED` with its calibration attached, because filling each channel's unranked terms to the tail forces −0.478 ± 0.035 on disjoint lists and +0.38 on agreeing ones — it measures absence of overlap, not anti-correlation. **The negative ρ is a property of the statistic, not a reversal of one channel** — verified by pushing synthetic lists through the same fill convention (`scripts/one_off/_s37_agree_orientation.py`): two *disjoint* top-lists (A's top-50 vs B's top-200, missing terms filled to the tail) force ρ = **−0.478 ± 0.035**, one shared term gives −0.456, and a genuinely agreeing pair (40 of 50 shared) gives **+0.38**. The observed −0.469 sits exactly on the disjoint-list value, i.e. it measures *no overlap*, not anti-correlation; a sign error would have to produce values outside that calibration. Two independent tests confirm the reading (`region_terms/agreement_orientation.json`): **(i) orientation, fill-free and sign-sensitive** — channel A's z recomputed over the FULL 11,571-term vocabulary for 20 sampled atoms, correlated with channel B's full centered-cosine profile, gives Spearman **−0.025 on average (range −0.087 … +0.044, 6 of 20 positive)**, i.e. indistinguishable from zero with no systematic sign, so neither channel is a reversal of the other; **(ii) fill-free intersection** — Spearman computed only on terms both channels rank gives a median of exactly **0.00** (q05 −0.66, q95 +0.74) and is available for just 50 of 30,554 atoms because the top-lists intersect in a median of **1 term** (overlap@10 mean 0.008, overlap@50 mean 0.19). **The honest statement: at 32k-atom resolution the two language routes are statistically unrelated, not opposed** — caption presence has no atom-level power (12 significant atoms) and the text tower ranks a different part of the vocabulary. They remain separately valid products: pole-level vocabularies from channel A, atom-level rankings from channel B. The honest statement is that the two language routes do not co-rank at this resolution with 56k captioned frames, and that the pole-level vocabularies (channel A) and the atom-level rankings (channel B) are separate, separately-valid products.



---

# Removed excerpt from RESULTS.md

## 10. Content regions — valid regions in geographic space (s44–s46; registration `v2/content_regionalization_prereg.md`; ruling 2026-09-11 ~11:45 "the deliverable is valid regions, characterised"; battery PASS 15:46; outputs `graph_pipeline/outputs_v2_7b/content_regions/`)

**Field.** Per 1-km cell (30,463 cells in the connected lattice, ≥ 8 frames; 2,184,877 frames drawn at ≤ 120 per cell), the capture-residualised mean score on the **35 shared axes (F3)**, each backbone projecting its own view; halves by capture sequence (day × camera, frame-level for undated google), balanced 1.10 M / 1.08 M; split-half reliability of the cell field r median 0.745. Regionaliser = contiguity-Ward on the neighbour-pooled field + boundary relaxation (battery: 12/12 planted regions recovered, median boundary Jaccard 0.74, 9/12 valid; smooth fields rejected at 4.5 %; capture-only region removed). Tests per region: sharper than a variogram-matched smooth field (200 draws, same tree, same K, same size bin) · split-half Jaccard ≥ 0.5 both halves · cross-backbone Jaccard ≥ 0.5 (AIM or V-JEPA2 on the same axes) · not capture-sensitive (raw-vs-residualised ≥ 0.5) · not single-drive.

- **F3 regions (run 2026-09-11 11:19–15:39).** Ladder K 6 / 8 / 12 / 16 / 24 / 32 / 48 / 64 / 96 → valid **4/6 · 6/8 · 10/12 · 13/16 · 15/24 · 19/32 · 24/48 · 27/64 · 28/96**; cells inside valid regions 0.72 / 0.73 / 0.73 / 0.88 / 0.77 / 0.43 / 0.50 / 0.31 / 0.28; working rung (finest with ≥ half valid) **48**. Boundary contrast of real regions 1.9–16 vs smooth-null q95 1.7–2.5 (45/48 sharper at K 48); the failures are split-half (29/48 pass) and capture (9/48 sensitive). ARI split-half 0.31–0.54; vs AIM 0.48–0.69; vs V-JEPA2 0.34–0.59; raw-vs-resid 0.36–0.56. AMI vs the 53 variety zones 0.35 → 0.60 (K 6 → 96), cantons 0.27 → 0.55, biogeoregions 0.42–0.47, altitude bands 0.25–0.28.
  **K = 12 (10 valid), read by majority canton / biogeoregion and verbatim extreme-axis terms:** the Mittelland plateau (14,326 cells, BE/Mittelland); the Jura arc (2,103, NE/Jura; *path · canopy · trail*); the urban + main-road corridor (2,406 cells, 4.5 M frames, ZH/Mittelland, zone 43); the Ticino valleys (2,172, TI/S Alps) and the Sottoceneri woods (434, TI; *canopy · leaf · forest · foliage*); Bernese Oberland (290), Engadin (231, GR/E Central Alps), Valais (214) high-alpine on *snow · rugged · rock · glacial*; three ski regions (VS 82 cells, GR 44 cells; *ski · lift · skier · groomed*, BC 12–15); failing: the Graubünden alpine interior (7,729 cells, halves 0.43/0.74) and Uri (432, halves 0.48/0.49). Maps `maps/F3_regions_k{6,12,24,48}.png`.
- **Location probe / discriminability (s46, 2026-09-11 15:17–15:28; 533 ten-km blocks ≥ 300 frames; held out by whole 1-km cells, 1,065,486 training frames dropped for sharing a drive with a test cell → 677,384 train / 436,465 test; capture residualised before the probe):** top-1 / top-5 / km-error median / within 30 km — **7B 0.073 / 0.213 / 58 km / 0.32** (chance 0.0019); ViT-L 0.048 / 0.152 / 71 / 0.26; V-JEPA2 0.019 / 0.062 / 95 / 0.15; AIM 0.005 / 0.020 / 108 / 0.10; halves 0.053 / 0.050. Regions from the symmetrised confusion (contiguity-Ward on 10-km blocks): working rung 8 with 4/8 valid (containment 1.5–2.6× a distance-only confusion, λ 84 km): Ticino / S Alps (58 blocks, containment 0.83), the high Alps (130 blocks, 0.57), the Alpine front (106, 0.50), a small eastern region; **the plateau is not a discriminability region** (98 blocks, containment 0.14 < distance-only 0.30, identifiability 0.02). Identifiability hot spots = ski resorts, Ticino, single lake/city blocks (`maps/probe_identifiability.png`).
- **Place types, no contiguity (s45 types):** reproducible types per K 6 / 8 / 12 / 16 / 24 / 32 / 48 = 6 / 6 / 8 / 9 / 13 / 11 / 10; ARI split-half 0.60 → 0.21; vs AIM 0.77 → 0.40. At K 12 the reproducible recurrent types: ski resorts (632 cells in 47 patches, clumping 29; *snow · ski · skier · track*), high-alpine rock (1,314 cells, 135 patches; *rugged · rock · glacial*), Ticino woods (550 cells, 45 patches; *canopy · foliage · late autumn*), wooded lanes (396 cells, 37 patches, 602 k frames; *canopy · woodland · forest floor* vs *lane · road · asphalt*), lowland woods (VD), snow valleys (GR), two plateau types; the four non-reproducible types fail only the capture test (raw-vs-resid 0.33–0.47) — the urban/road lowland type (6,701 cells, 5.3 M frames) among them.
- **Boundaries (s45, wombling as characterisation + known-boundary test; 98,373 queen edges, 200 smooth-field draws):** 3,317 edges (3.4 %) above the display quantile (a smooth field gives 1 %), carried by the snow/ski, snow/rural, road/path and rock/forest axes; they enclose only small alpine pockets (one area holds 95 % of cells) — **the lowland divisions are gradients, not lines.** Known lines: **altitude-band boundaries are visible** (layer z 83; 17/22 band pairs z > 3; 1,600 → 2,000 m z 56 on *rugged · rock · altitude*; 1,000 → 1,600 m on *canopy · forest* / *snow*); **canton and variety-zone lines are not** (layer z −14; canton pairs 23/41 below the null, only alpine ridges BE|OW, UR|NW, BE|VS, SZ|GL above it); biogeoregions mixed (N Alps | E Central Alps z 7.9, N Alps | W Central Alps 3.4; Jura | Mittelland −9.3 and Mittelland | N Alps −16.1: those lines run through smoother-than-average terrain). The s44 regions' own boundaries: z 192 (by construction).
- **Comparison frames (same instrument, 200 draws; run 15:48–16:53).** **FD (DINO pair, 76 axes; cross-backbone view = ViT-L):** valid 4/6 · 6/8 · **9/12** · 8/16 · 13/24 · 20/32 · 30/48 · 36/64 · 43/96; cells in valid regions 0.85 / 0.85 / 0.84 at K ≤ 12; split-half ARI 0.61–0.72 at K ≤ 12 (F3: 0.42–0.54); working rung 64; AMI vs zones 0.42 → 0.63, cantons 0.35 → 0.58. **RAW (7B cell-mean embedding, PCA-64; no cross-backbone view):** valid 4/6 · 7/8 · **10/12** · 12/16 · 14/24 · 19/32 · 29/48 · 37/64 · 44/96; cells 0.86 at K 12; split-half ARI 0.46–0.75; working rung 64. Frame agreement at K 12: F3~FD 0.43, F3~RAW 0.41, FD~RAW 0.43 (ARI) — the coarse map is shared, the partitions differ in detail.
- **Long- vs short-range axes (s45 subspace; split at the median practical range 15.3 km → 18 / 17 axes; 60 draws):** valid per K long 5 / 6 / 9 / 9 / 14 / 16 / 22 / 27 / 34, short 5 / 5 / 9 / 9 / 12 / 17 / 20 / 22 / 21 — both halves of the spectrum regionalise alike at coarse rungs; the long-range half separates only at fine rungs (K ≥ 64). (A fixed 5-km cut had left the short set empty: every axis exceeds 5 km at cell level.)
- **Atom-composition regions (s45 composition; 13,564 powered 7B scene atoms, Hellinger → SVD-64, explained 0.56; cross-backbone view = ViT-L region atoms; no split-half — atom fields exist only on all frames):** valid 2/6 · 5/8 · 8/12 · 14/16 · 17/24 · 18/32 · 23/48 · 26/64 · 36/96, working rung 32; ViT-L region-atom agreement ARI 0.43–0.59; AMI vs zones 0.49 → 0.65. **PERMANOVA on the residualised composition (Bray–Curtis, ≤ 300 cells/group, 199 perms, all p = 0.005):** variance explained R² — **s44 F3 regions (K 48) 0.278**, composition regions (K 32) 0.227, variety zones 0.193, altitude bands 0.157 (8 groups), cantons 0.130, biogeoregions 0.097 — the content regions structure the atom composition better than any external partition or the variety zones.
- **Cross-frame standing of the F3 K = 12 regions (best Jaccard at any rung of FD / RAW / composition):** agree in all three — Ticino valleys 0.81 / 0.71 / 0.72, Jura 0.72 / 0.79 / 0.69, Sottoceneri 0.84 / 0.60 / 0.63, Bernese Oberland 0.75 / 0.55 / 0.60, both ski regions ≥ 0.88; plateau 0.62 / 0.60 / 0.43 (two of three); Engadin and Valais high-alpine agree with FD only (0.85–0.86; RAW/composition merge them); **the urban/road corridor is F3-specific** (0.40 / 0.47 / 0.44); the two failing F3 regions (GR interior, Uri) fail everywhere (≤ 0.46).
- **Step 2 — one profile per valid region (s47, run 2026-09-11 17:24–17:42; `content_regions/profiles/F3/`, 34 profiles = 10 at K 12 + 24 at K 48, each `.md` + 16-frame montage `.jpg`; Drive `content_regions_2026-09-11/profiles_F3/`).** Per region: identity (cells, frames, sequences, source mix, elevation, majority canton / biogeoregion / variety zone, the five tests, cross-frame standing in FD / RAW / composition / probe); mean position on all 35 axes with the verbatim pole terms of the six most extreme; the 12 most enriched 7B scene atoms (cell incidence vs 200 torus shifts of the region's cell set, lift ≥ 2, incidence ≥ 1 % of the region's frames) each with its DINO.txt top-5 (s42) and channel-A caption terms (s39); the caption-term profile (Fightin' Words over the union caption set, A8 consensus, 100 torus shifts) with co-occurrence clusters; variety-field geometry vs national; a montage of the 16 frames closest to the region's mean axis position from distinct cells and drives, resolved through `corpus_tars.open_tar`. Readings (verbatim terms, annotations not names): Ticino valleys (K12 r3) — axes *path · canopy · trail* / *canopy · leaf · forest*; atoms annotated *lake como · lake maggiore · lugano*, *tall concrete retaining wall*, *noise barrier*; word clusters *stone · stone wall · leaf · canopy · italy · narrow · lush · guardrail · dappled*, *mediterranean · palm*, *lakeside · lake · como · boat*. Valais ski region (K12 r9) — axes *snow* +3.5, *ski · skier · track* +2.3; atoms *skiers · skiing · winter sport* at 100× lift; words *ski · lift · chairlift · ski resort · snowboarder · goggle · helmet*. Urban/road corridor (K12 r1) — near the corpus mean on every axis (it holds 47 % of frames); atoms *heavy traffic · busy highway · congestion*, *tram · trolleybus · public transit*, *sun glare*, *overcast sky*; words *car · highway · lane · traffic · urban · multi-lane · barrier · power line · sidewalk*. Caveat: DINO.txt annotations carry text-space hubs (*nevada · utah*, *australia*) on some atoms — printed as the channel's output, never as a name.
- **Choosing the rung (Amendment 1, s48, run 2026-09-11 22:50–23:13; `content_regions/k_selection/`).** Rule: finest K passing all four criteria under a chain rule from the top (1 every region sharper than the smooth null; 2 split-half + cross-backbone ARI within margin 0.25 of the ladder maximum; 3 cross-frame ARI likewise; 4 each rung's drop in the within-region SS share above the null q95, 100 / 60 / 60 draws); fine layer = finest K passing 1 and 4. **Verdicts: F3 working 6, fine 24 (K1 24 · K2 6 · K3 12 · K4 48); FD working 12, fine 12 (K1 12 · K2 12 · K3 12 · K4 32); RAW none (its K = 6 rung has one region not sharper, 5/6, which the chain rule cannot pass; K1 8–16, K4 32).** Where the rule binds it binds on single dips: F3's K2 = 6 is one AIM agreement dip at K = 8 (0.49 vs max 0.69; the split-half chain alone reaches 12), and criterion 2 is margin-fragile everywhere (none at 0.10, 96 at 0.50). Rung-wise (no chain) reading, labelled post hoc: **K = 12 passes all four in FD and three of four in F3** (every region sharper in all three frames; cross-frame ARI peaks at 12: 0.42–0.43; gaps 0.29 / 0.20 / 0.13), and no coarser rung does better on any criterion but stability. Tibshirani gap rises monotonically with K in every frame (F3 0.20 → 0.46) — the field is far from a smooth null at every rung, so the gap alone selects nothing. **Variety zones under the same rule on the content field:** the fixed zone partition explains content variance in bursts (criterion 4 passes at 2–4, 10, 16–39, fails at 5–8, 12, 48); their own invariance / stability curves rise monotonically to K 48 with no maximum inside the range (chain rule satisfied at no margin below 0.5), so K = 48 was never a distinguished rung; at K 48 the zones leave 0.717 of the content variance within regions vs 0.538 for the F3 regions at 48 and 0.734 for F3 at 8.
- **Amendment 2 (post hoc, 2026-09-12 08:35; s49). (i) Regions by persistence:** a region is admitted when valid at its rung and reproduced (Jaccard ≥ 0.5) at both neighbouring rungs; admitted regions linked into lineages, each represented at its finest admitted rung. **F3: 35 lineages (26 over ≥ 2 rungs; 25 represented at K 96; median 219 cells), map coverage 93 %; FD 45 lineages (94 %); RAW 48 lineages (100 %)** — admitted per K F3 4 / 4 / 6 / 10 / 12 / 13 / 18 / 20 / 25 (K 6 … 96). The fine structure the partition-level rule discarded is a set of 35–48 individually reproduced regions per frame (`persistence/<frame>/{lineages.parquet, cells_persistent.parquet, report.md}`, maps `maps/<frame>_persistent_regions.png`). **(ii) STL typology against the field (25,689 typed cells, 38 types ≥ 30 cells, majority 0.123; 5-fold held out by 5-km blocks):** type predicted from the cell's field — **35 shared axes 0.44 (top-3 0.75) · DINO-pair 76 axes 0.60 (0.88) · raw cell-mean embedding 0.61, balanced 0.54 (0.89)**; coordinates-only kNN 0.69 (top-3 0.96; the types are large contiguous blobs); F3 + coordinates 0.55. Per type (raw field): alpine and settlement types 0.6–0.8 (Kalkberglandschaft der Nordalpen 0.79, Trockene Berglandschaft der westlichen Inneralpen 0.80, Hochgebirge 0.71, Siedlungslandschaft 0.67), Mittelland subtypes low (Ackerbau 0.71 but Futterbau 0.61, Ebenen 0.40, Plateaulandschaft 0.23) — the photographs separate relief and altitude types and blur the agricultural-use subtypes of the plateau. **AMI with STL rises with K: F3 0.31 → 0.47, FD 0.37 → 0.51, RAW 0.39 → 0.52 (K 6 → 96), vs biogeoregions 0.50, zones 0.43, cantons 0.39, altitude 0.30.** STL lines: visible overall (contrast 1.21 vs null 1.09, z 28) but **78 of 127 type-pair lines are smoother than a smooth field, all the Mittelland-internal ones** (Ackerbau | Futterbau z −19, Ackerbau | Siedlung −17); the visible lines are alpine (Kalkberg Nordalpen | Kalkgebirge z 44, dry inner-alpine | Hochgebirge z 41). PERMANOVA of STL on the atom composition R² **0.238** (38 groups) — between the F3 regions (0.278) and the composition regions (0.227), above zones (0.193). **Reading:** the field carries typology-level information (61 % held-out, 89 % top-3 across 38 types) and the finer structure exists as persistent regions; the cross-family 35-axis frame discards a third of it (0.44 vs 0.61), so the fine map should be read on the DINO-pair or raw frame, with F3 as the coarse, model-independent layer.
- **Backfill on the adopted set (ruling 2026-09-12 "Go ahead"; s39 on lineages 09:18–11:05, extent + local axes via the shadow root 11:24–13:09; certified modules unedited).** **Regional atoms with the 45 lineages as the class layer (`regional_atoms_fd/`, own BH family):** 2,389 member pairs; **1,060 lineage-specific atoms over 27 lineages** (vs 414 zone-specific on the 53 zones; 379 sequence-concentrated, 681 multi-sequence; concentrated in the big plateau lineage 0: 381, then 168 / 125), 1,268 shared-enriched; motifs 12,829 pairs, 3,099 lineage-specific, 29 sets; channel A over the union captions: 1,144 term-associated atoms. **Extent (s38) on lineages: 35/35 F3 and 76/76 FD axes `national`** (legible and varying in every lineage; 38 lineages scored, 3 too small) — the lineages do not change the extent verdict. **Local axes (s34) on lineages: F3 210 within-lineage axes = 196 global-missed / 14 shared-local / 0 lineage-specific (closure median 0.073); FD 152 = 150 / 2 / 0 (closure 0.065)** — as for the zones (329 = 320 / 9 / 0), content-defined regions differ by position on the shared spectrum, not by directions of their own. Outputs `v2_data/shadow_lineages/graph_pipeline/outputs_v2_7b/{env_axes/{F3,FD}/extent_*, local_axes, local_axes_FD}`.
- **Caption floors (Amendment 3) delivered 2026-09-12 16:07 and profiles regenerated 16:13:** the lineage pass captioned 10,281 frames with molmo2 and gemma4 (store `targeted/fd_lineages/`; union set 125,936 → 136,217 frames, 13,915 terms). **30 of 45 lineages reach the 1,000-caption floor (median 1,197)**; 11 stay below because every eligible frame is already captioned (289 – 933 frames; ≤ 10 per capture drive) — marked under-powered in their profiles. The lineage-specific atom pass (240,819 frames, 300 per atom, multi-drive atoms first) is running on the 4090, its image store on EXTERNAL_3.
- Maps for every frame and route under `content_regions/maps/`; the six reports under `content_regions/{F3,FD,RAW,F3_long,F3_short,composition,F3_types,F3_boundaries,probe}/report.md`.

- **Split-half sensitivity to the drive proxy for undated frames (2026-09-17 13:26, `content_regions_pseudodrive/`; GRF null 50 draws):** with undated frames keyed as source | month | camera | 10-km block instead of frame level, the FD partition is unchanged (every adopted lineage reproduced by some rung, median Jaccard 1.00) but the split-half TEST is stricter: **9 of the 45 lineages fail it at their representative rung** (all at K 96; none gains), and the persistence rule on the new ladder admits 39 lineages at 96 % coverage. The change touches every undated frame — and measuring it exposed **F19**: the day parser had silently dropped the Flickr / Commons date style, so those frames (not only Google) were split at frame level in every registered split-half test and never capped in the crop selections (`results_1_audit.md` F19). Fixed 13:29; the FD chain is re-run on the fixed key at the registered null size into `content_regions_fixedkey/` as the adoption-grade sensitivity; the adopted outputs stand until the user rules.
- **ADOPTED MAP, on the fixed capture-day key (user ruling 2026-09-17 14:50 "adopt the fixed key region run"; run 14:13, registered 200-draw null; the superseded-key FD outputs are archived at `content_regions/FD_e40_supersededkey/` for the forensic record only):** with the F19 fix every Flickr and Commons frame carries its capture day, so 1,629,743 of the 2,184,877 drawn frames are keyed by drive (was 1,417,634) and 573,491 capture sequences enter the halves. **The fine map is now 45 persistent lineages covering 97.5 % of cells** (was 41 at 94.2 %); median lineage 278 cells, smallest 18. The partition itself did not change (every previously adopted lineage is reproduced by some rung of the new ladder, median Jaccard 1.00); what changed is that the split-half test is now honest for user-generated frames — **five of the previously adopted lineages (10, 13, 19, 20, 36; 23–87 % UGC in their draw) lose their split-half verdict** and are badged, while more fine-rung regions elsewhere are admitted. Everything downstream of the lineage set (profiles, lineage atoms, caption selections, the Element Atlas registration) rebuilds on the 45-lineage map.
- **Persistence-admission bar swept (2026-09-17 13:12, `content_regions/persistence_sweep/`; s49 unchanged, JBAR ∈ {0.3 … 0.7}):** the adopted map is insensitive to the bar. FD lineages 48 / 45 / **41** / 40 / 39 at 0.3 / 0.4 / 0.5 / 0.6 / 0.7 with cell coverage 96.1 % → 94.2 % and median lineage size 220–227 cells throughout; F3 36 → 34 (coverage 92.9 → 92.7 %); RAW 50 → 42. Halving or raising the registered bar moves the FD count by at most seven lineages and the coverage by two points; the registered 0.5 sits on the flat part of the curve.
- **Contributor concentration (2026-09-17 13:11, `content_regions/contributor_concentration.md`; creator ids joined for 100 % of the Mapillary expansion frames = 40.1 % of the corpus; the pano-CH, sequence, Flickr and Commons sources carry no creator id in the manifest and are badged `unjoined`):** **one Mapillary account supplies 3,353,419 frames, 20.2 % of the corpus** (the next accounts 1.8 %, 1.3 %, 0.9 %); Google is 18.6 % and Apple 11.7 % as single institutional contributors. Per adopted lineage the top contributor's share and the contributor count are in `contributor_concentration.parquet`; per 1-km cell in `contributor_cells.parquet` (the badge the parked leave-top-creator-out arm would use).
- **Robustness of the adopted map to the user-generated sources (2026-09-17 10:29, `scripts/one_off/regions_streetlevel_check.py`; user: "run all three measurements" after seeing close-ups and interiors in the lineage montages).** The registered FD fields + regions re-run with Flickr and Commons removed from the per-cell draw (9.95 % of the drawn frames; 10,065 of 38,588 cells lose more than half of their draw — the remote cells no vehicle camera reaches; GRF null 50 draws, partition compared, tests not re-read; `outputs_v2_7b/content_regions_streetlevel/`). **33 of the 45 persistent lineages are reproduced by some rung of the street-level ladder (Jaccard ≥ 0.5; median 0.81)**, covering 27,205 of the 28,709 lineage cells (94.8 %); ARI between the two partitions 0.49–0.68 across the ladder. **The 8 that fail are the small high-alpine lineages whose draw is mostly hikers' photographs** — lineages 37, 21, 20, 19, 31, 6 (65–94 % Flickr/Commons in their draw; 49–240 cells each) and 24 and 39 (51 % and 27 %). Reading: where street-level coverage exists the map does not depend on the UGC sources; in the roadless alpine cells the regionalisation IS the UGC record, and those lineages carry that as a badge (`lineage_reproduction.parquet`, column `ugc_share_of_draw`) pending the user's decision whether they stand as a UGC-carried layer.
- **Close-ups and interiors, measured from the captions (2026-09-17, `scripts/one_off/lineage_ugc_share.py`; 341,816 captioned frames with a location; word-level rules stated verbatim in `profiles/FD_persistent/ugc_share.md`):** close-up SUBJECTS (mushroom, fungus, insect, petal, lichen …) in **6.2 % of Flickr and 5.7 % of Commons captions against 0.1–1.4 % of the vehicle and pedestrian sources**; close-up FRAMING words ("close-up", "macro") in 1.8 % / 1.2 % vs ≤ 0.4 %. Per lineage the close-up-subject share has median 1.8 % and rises to ≈ 5 % in the high-alpine lineages, which are 59–89 % Flickr by frame (lineages 20, 21, 37). Building interiors are rare everywhere: with the STRICT rule (unambiguous words — indoor, indoors, kitchen, hallway, bedroom, living-room, bathroom, classroom — not qualified by a vehicle / tunnel / parking / building context) **0.37 % of captioned frames overall; Flickr 0.7 %, Commons 0.55 %, Mapillary expansion 0.4 %, Google 0.07 %**; the BROAD rule (bare "interior" / "room", an upper bound) gives 4.0 % and is dominated by the Mapillary vehicle and tunnel captures (4.5–5.2 %), not by the user-generated sources (2.6–3.3 %). A first rule that counted "natural corridor", "town hall" and "little room" as interiors (6.6 %) was withdrawn the same morning. Reading: the UGC signature in the lineage montages is close-up subjects, not interiors. Street-level montages (16 frames per lineage, google / apple / mapillary only): `profiles/FD_persistent/L{n}_streetlevel.jpg`, beside the all-source montages.



---

# Pre-convergence match summaries removed from RESULTS §4

- **Cross-model atom match (Amendment 5 instrument: pooled-standardised permutation p PRIMARY, BH q=0.01 over live family; GPD + empirical reported; OT reported-not-gated; battery 12/12; marker pins `sae_match.py + sae.py + rigor.py`):**
  - **Pair 7b_v2 × aim_v2 — DONE 2026-09-02 07:51 rc=0** (`O7/interrogation/sae_crossmodel_match_7b_v2_aim_v2.json` + `_evidence.npz` + `_atoms_{a,b}.parquet`; seq log `sae_match_seq.log` line "END 7b_v2,aim_v2 rc=0"; not yet transcribed into CS): live A 32,755 / live B 5,287 (asymmetry 6.2×); **11.3 % of live 7B atoms have a significant AIM partner (3,696); 55.6 % of live AIM atoms have a significant 7B partner (2,938)**; mutual-best 1,783; LAP covers 16.1 % of live A (`matched_fraction_lap_diagnostic` 0.227 is a LAP diagnostic, NOT coverage). Routes agree in order: GPD 2,970 / 2,584, empirical-only 0 / 2,584. Pooling admissibility diagnostic: per-atom standardised z95 median 1.97 (IQR 0.28, p05–p95 1.66–2.32) vs pooled 2.01 (A side); 1.82 (IQR 0.15) vs 1.84 (B) — tight, pooling admissible. OT: `ot_frac_concentrated` 0.050 = the construction's 5 % (uninformative per §8c Amendment 4).
  - **Pair 7b_v2 × vjepa2_v2 — DONE 2026-09-02 16:05 rc=0** (`O7/interrogation/sae_crossmodel_match_7b_v2_vjepa2_v2.json` + evidence npz + atoms parquets; n_perm 500): live A 32,755 / live B 4,407 (asymmetry 7.4×); **23.0 % of live 7B atoms have a significant V-JEPA2 partner (7,523); 70.2 % of live V-JEPA2 atoms have a significant 7B partner (3,094)**; mutual-best 3,107; GPD route 7,228 / 2,886 (reported); OT concentration 0.050 (reported, not gated). **Pair aim_v2 × vjepa2_v2 — DONE 2026-09-03 01:13 rc=0** (`OA/interrogation/sae_crossmodel_match_aim_v2_vjepa2_v2.json` + evidence npz + atoms parquets; n_perm 500): live A 5,181 / live B 4,375; **37.6 % of live AIM atoms have a significant V-JEPA2 partner (1,947); 34.9 % of live V-JEPA2 atoms have an AIM partner (1,527)**; mutual-best 2,127; GPD route 1,346 / 1,178 (reported); OT concentration 0.050 (reported, not gated). **ALL THREE PAIRS COMPLETE** under the Amendment-5 instrument (`sae_match_seq.log` "ALL PAIRS DONE" 01:13). Partnered fractions: 7B→AIM 11.3 %, 7B→V-JEPA2 23.0 %, AIM→V-JEPA2 37.6 % (small vocabularies map back at 55.6 / 70.2 / 34.9 %) — the two compressed-vocabulary backbones agree with each other most, consistent with the axis-discovery pair asymmetry (aim~vjepa2 highest). §18 naming can start.


---

# Removed excerpt from FUTURE_WORK.md

## 0. Held or open as of 2026-09-15 (one line each; nothing here is developed)
- **Region names beyond verbatim terms** — user approval required (no-prompts rule); the profiles carry measured terms only.
- **Coarse-layer (F3 K 12) profiles on the enlarged caption union** — cheap re-run, not requested.
- **Lineage linking inside STL subtypes; a scale-matched validation for the coherent failure patches** (RESULTS §11 caveats).
- **Path-network extension of the spatial record** — parked 2026-09-10.
- **Rung-selection rule** — Amendment 1's chain rule stands as registered-then-superseded by persistence (Amendment 2); a stability
  criterion that is robust to single dips is an open design question.
- **The spatial (LiDAR) leg as a whole** — SET ASIDE 2026-09-21 21:31 (user: "it was too ambitious to try to do that part right
  now"); its data and outputs were deleted; code, notes and the design (`v2/SPATIAL_ANALYSIS_DESIGN_DRAFT.md`, user-owned) are
  kept. Resuming it means re-fetching the national DSM, GLO-30 and cantonal LiDAR and rebuilding the records. Trigger: the user.
- **Spatial stages 4–6, the field model's v2 retrain, SLFM** — designed only (sections below).



---

# Removed excerpt from FUTURE_WORK.md

## 2. ⭐⭐ Element Atlas — prerequisites NOT started (atlas code ea00–ea06 + battery exist; registration DRAFT; runs LAST)

- **Layer-B raw-token decision.** Layer-B full-grid tokens are 21,525/200,000 rows (10.8 %), fov90+fov_capped only, and PROJECTED 256-D; the SAE design §2 specifies RAW tokens. Decide raw-streaming refit vs projected reference before any patch-SAE fit. Source: `CAMPAIGN_STATUS.md` LIVE STATE "Open for the user"; `ELEMENT_ATLAS_SPEC.md` §3.
- **Patch-SAE token path.** `interrogation/sae.py` has no token data path; patch SAEs are unfitted. Prerequisite: ViT-L patch stream complete + certified, Layer-B decision above. Source: `CAMPAIGN_STATUS.md` 2026-09-02 13:00 gap inventory.
- **DINO.txt atom pass.** The delivered bridge annotates the 30 axes only; scoring SAE atoms (and later patch atoms) against DINO.txt terms is the prereg §4 scoring extension — a later step, not scheduled. Source: `v2/dinotxt_bridge_prereg.md` §4; `CAMPAIGN_STATUS.md`.
- **Spatial form channel** of the per-element record — waits for the spatial leg's stage-0 spike verdict and the stage-1 encoder-level battery (design v0.4 §2A/§8/§12, user-owned); the atlas carries only the interface until then. Source: `ELEMENT_ATLAS_SPEC.md` §3; `SPATIAL_ANALYSIS_DESIGN_DRAFT.md`.
- **Registration #1 — the cultural-geography layer set.** Register per layer: source, vintage, licence, spatial unit, join contract, null model. Absent today: Urban Portrait zones (§8.3 below), Rodewald indicator geography (municipality survey means, route A), cantonal/historical-territory layers, BLN/ISOS-class inventoried cultural landscapes, terrace/pasture inventories. Present: STL, language regions, biogeoregions. No layer may be added after results are seen. Source: `ELEMENT_ATLAS_SPEC.md` §5.
- **Registration #2 — the atlas deliverable shape** (per-element sheet, synthesis plates incl. the "unnamed structure" plate, `element_atlas.parquet`, internal/public audience split). Source: §6.
- **Registration rewrite for the reframed scope** (patch atoms, DINO.txt patch terms, spatial form channel) → `config/element_atlas_registration.yaml` REGISTERED (ea04+ refuse on DRAFT). Source: `CAMPAIGN_STATUS.md` LANE MAP; `v2/ELEMENT_ATLAS_WORKFLOW.md`.
- **Open design questions 1–6** (do not resolve casually): element granularity (atom vs A2-collapsed concept group — sets the multiplicity family); membership statistic (enrichment vs calibrated field overlap; power rule for small layers); whether patch-level within-frame localization adds geographic information beyond frame coords; ~~ONE primary signature frame (zones vs final partition)~~ — RESOLVED 2026-09-12: the FD persistent content regions (DECISIONS); VLM-language ↔ atom-language authority per claim type; public interactivity contract. Source: §7.
- **Named risks**: multiplicity explosion (atoms × layers × rungs), name→identity leakage in readers, layer vintage mismatch, seductive cartography (uncertainty rendering is a hard contract). Source: §8.



---

# Removed excerpt from FUTURE_WORK.md

## 3. ⭐⭐ Spatial leg — beyond the running stage-0 spike (design v0.4 is DECIDED and recorded in `DECISIONS.md` §8; stages 1–6 are designed, none built)
- **Path-network extension — PARKED 2026-09-10 by user ruling** ("Forget the path network extension for now"); revisit after the national per-viewpoint record exists.

- **§15 six open decisions** (user): storage allocation (scene asset vs panorama family vs SLFM shard cache; EXTERNAL_3 reformat vs DISK_2-only with migration); K/grid/β defaults + two-role rule; heading materialization as manifest columns + Mapillary `computed_altitude` harvest; whether C4 coverage-bias audit runs in the first national pass; prereg amendments (`permanova_v2` geometry block, `NUISANCE_FIELDS`, B8 heading lane, G-space tag); sequencing authority vs the running campaign. Source: `SPATIAL_ANALYSIS_DESIGN_DRAFT.md` §15.
- **Stage 1 — certification battery** on the frozen record format (format decisions are stage-0 measurements). Source: §8, §12.
- **Stage 2 — designed pilot, 3–4 tiles** spanning Jura/Plateau/Alps/south-of-Alps, both LiDAR cycles, ≥1 seam; deliverables are measurements only (no quotable Swiss findings). Source: §12.
- **Stage 3 — national build** (7,571,599 viewpoints; spike run 1 measures 0.75 s/scene ⇒ ~1,576 GPU-h; scene asset ~1 TB; per-viewpoint persisted horizon profile ~58 GB nationally). Prerequisite: stages 0–2 + user go under the serial queue. Source: §12; `future_work.md` §2a-1.1.
- **Stage 4 — G-space instrument suite**: the certified geometry instruments run ON the geometry representation (G-raw ~18,000-D × 7.57M; K/grid trim is a measured decision, not DR). Source: §3–4.
- **Stage 5 — cross-modal concordance + disagreement programs C1–C8**: dated change field, seasonal transmittance, heading recovery as covariate (C3 — demoted by the 2026-08-27 place-based ruling), coverage-bias audit, hidden-context field, cycle-seam natural experiment, urban morphology × arch subspace, STL/LABES grounding. Source: §5–6, §11.
- **Stage 6 — interpretation, SLFM supervision spec, atlas plates** (new checkbox layers under the CH-occlusion + axis-numbering contracts). Source: §12.
- **Path-network viewpoint extension**: viewpoints at 20 m along swissTLM3D roads/tracks/trails (~7.5–12.5M) — ruled a coverage IMPROVEMENT, not a bias; needs cross-border far-field DEM (Copernicus 30 m) because the skyline is continental. Source: `future_work.md` §2a-1.1.
- **The registered first empirical question**: does the distance-DISTRIBUTION descriptor predict image content better than a clean depth map (dual criteria: SLFM decode role vs independent-modality role)? Answered by stage-0 measurand 9. Source: §12 item 9.



---

# Obsolete FUTURE_WORK entries

- **Region-SAE fit-budget sensitivity (proposed 2026-09-06, awaiting ruling).** The registered region grid ran the streaming trainer's default 2 epochs (2,916 steps); atom-level seed reproducibility is ~14× below the CLS SAEs fitted at 45k–181k steps (RESULTS §8b). Proposed: refit the primary (32768/64) at 20 epochs for seeds 0 and 1 (~2.7 h GPU each), report FVU/dead/seed-cos against the 2-epoch fits; only if stability moves materially, re-score the corpus codes (~6 h) and re-run link (~6.5 h) as a dated amendment to `v2/region_sae_prereg.md`.


---

# Obsolete FUTURE_WORK entries

- **s37 channel-B hygiene (2026-09-05, pipeline/Euler research brief A, awaiting the user's approval):** channel B ranks terms by the raw cosine of the mean region token vs the text vectors — no modality-gap centering, no hub-corrected null (channel C got one in bridge Amendment 3). Proposed dated amendment: subtract per-modality means (text vectors / region tokens) before cosine and rank by a per-term hub-corrected z (expected similarity over random regions). Until approved, channel-B outputs are written with `provisional: true` and the statistic named in `channel_b_meta.json`. Decoder-direction naming is valid only for ViT-L region atoms, never for 7B/AIM/V-JEPA2 CLS atoms.


---

# Obsolete FUTURE_WORK entries

- **Data_2 100 % full** — storage decision open for the user (interacts with §3 storage allocation and the SLFM shard cache). Source: `CAMPAIGN_STATUS.md` LIVE STATE.


---

# Obsolete FUTURE_WORK entries

- **Root `future_work.md` + `v2/DEFERRED_BACKLOG.md`** → archive (this file replaces them); keep `swiss_spatial_data_inventory.md` current even while §8 proxies stay deferred. Source: `future_work.md` "Indirect indicators".


---

# Obsolete FUTURE_WORK entries

- **§18 naming/zone language profiles after the SAE cross-model match**: measured terms verbatim, no prompts; may COMPUTE once A4 certifies, QUOTABLE only after the caption→concept battery marker. Prerequisite: match pairs 2–3 done. Source: `CAMPAIGN_STATUS.md` LANE MAP; `v2/LEGC_DESIGN.md` A4–A8.

---

# Additional superseded RESULTS excerpt

## 3f. Regional sparse features — atoms per place (s39, instrument `v2/regional_features_design_note.md` REGISTERED 2026-09-05 22:30, stage S0 + motifs + channel A; battery 8/8 PASS 22:26; run 2026-09-05 22:28 → 09-06 04:21, rc 0; `graph_pipeline/outputs_v2_7b/regional_atoms/`)

Inputs: the certified 7B dictionary's full-corpus codes (`interrogation/sae_native4096_m32768_k64_codes.npz`, 16,576,564 × 32,768) on the 9,525,693 selector rows; 38,588 1-km cells (33,412 with ≥ 4 frames); capture-residualized cell fields (28 design columns, within-cell R² median 0.0001); torus null 500 draws, self-masked, GPD tail; one BH family q = 0.01, effect floor |log2 lift| ≥ 0.5 (ea02/ea04 machinery verbatim). Units in the family: 53 joint-K48 zones (34 class-powered; 19 too small, listed), 26 cantons (25), 6 biogeoregions, 8 altitude bands. Lattice level = Gi* hot spots (5×5 cells, BH per atom), not torus classes (amendment 22:25, DECISIONS §5).

- **Family:** 13,564 powered atoms × 73 powered classes = 990,172 pairs; **12,602 member pairs over 7,321 atoms** (54 % of powered atoms have at least one place where they are enriched or depleted); 32,358 pairs resolved on the GPD tail; p-floor 2.0e-3.
- **Members per layer:** joint zones 1,511 · cantons 1,510 · biogeoregions 3,609 · altitude bands 5,972 — altitude is the strongest structuring layer.
- **Presence-rule classes (present = incidence at or above the corpus rate; zone-specific = enriched somewhere and present in < 20 % of the layer's powered classes):** joint zones **414 zone-specific**, 1,087 shared-enriched, 0 global, 12,063 unstructured; cantons 373 / 1,131 / 0 / 12,060; biogeoregions 1,769 / 1,657 / 16 / 10,122; altitude bands 257 / 3,980 / 16 / 9,311. Zone-specific pairs in joint zones: median specificity A_g 0.40, median log2 lift 3.88 (≈ 15×), median z 18.6, lifts up to 6.9 (≈ 120×), z up to 258; IndVal_g median 0.12 (fidelity B_cell is low for sparse atoms — most cells have no firing frame). **Contrast with §3b:** the linear per-zone axis search found 0 zone-specific directions; the sparse dictionary carries hundreds of zone-specific features.
- **Caveats (characterization):** zone-specific counts per zone track the zone's FRAME count (Spearman 0.62 over 26 zones) and not its cell count (0.09) — the four largest lowland zones (43 AG/ZH, 46 ZH city, 41 ZH/AG/SZ, 50 SG/TG) hold 255 of the 414; power follows sampling density. Source check: 403 of 414 fire ≥ 50× in their zone; 9 % concentrate in one source > 2× the zone's own mix (`zone_specific_source_check.parquet`).
- **Capture-SEQUENCE badge (added 2026-09-06 19:50 after the montages):** the within-cell residualization on source / type / month cannot remove a single contributor's drive, and the montages showed it (atom a4078, zone 43: one dashcam's motorway run under one sky). Sequence proxy = capture day × camera make|model (dates parsed per source; google carries months only). Of the 414 zone-specific atoms, **215 are `sequence_concentrated`** (top day×camera key > 50 % of the atom's in-zone firings, or < 5 capture days; median top share 0.52, p90 0.95) and **199 are `multi_sequence`** (e.g. a1871 zone 0: 351 days, top share 0.12; a5248 zone 9: 122 days) — `zone_specific_capture_check.parquet`. The regional sparse features at the frame level are therefore about half genuine recurring content and half single-drive capture signatures; both are reported, neither is deleted (characterize), and the badge travels with every downstream use (montages, targeted captions).
- **Exemplar montages (ruling 2026-09-06 17:40; `montages/`, 76 sheets over 24 zones, 1,209 of 1,216 tiles resolved through `corpus_tars.open_tar`, 683 of 771 tars the screener-certified equivalent copies):** three atoms per zone by IndVal plus the top 20 by z; rows 1–3 the 12 highest-activation in-zone frames, row 4 the 4 highest outside the zone; footer = ids and statistics, no names. Readings (descriptions, not names): a5521 (zone 46, Zurich city; IndVal 0.53, lift 6.5) = dashcam frames of a city street with tram rails in the roadway, the outside row showing the same element in other cities — real recurring content, but 52 % of its in-zone firings come from one drive (badge sequence_concentrated); a4078 (zone 43) = one motorway drive (80 % one day×camera) — a capture artefact; a1871 (zone 0, Ticino) = bare deciduous woodland on steep slopes with leaf litter across 351 capture days, consistent with its measured terms.
- **DINO.txt reading (2026-09-07 00:10; s42 atom pass, bridge annex 3, RESULTS §4b):** every zone-specific atom carries a top-5 by z over the 11,571 measured terms — an annotation beside channel A and the capture badge, never a name (planted-term rank median 14, 79 % top-100; agreement with channel A over 3,356 atoms: 32 % beat the decoy null, Spearman 0.21 — same content, different words). Annex: `regional_atoms_annex.md` + `zone_specific_atoms_annotated.parquet` (per atom × zone: statistics, capture badge, channel A, DINO.txt top-5), and the montage index carries the reading per sheet (`s39e_regional_atom_annex.py`).
- **1-km lattice:** Gi* hot cells per atom median 354 (p90 1,451); Moran's I of the residual field median 0.09 (most variance within place, as for the axes); Gini of incidence median 0.992.
- **Co-activation motifs (ruling step 3):** 69,519 significant co-firing pairs (hypergeometric, BH within class), **16,546 class-specific** (in-class NPMI ≥ out-of-class + 0.1): joint zones 2,751 · cantons 3,880 · biogeoregions 4,093 · altitude 5,822; **124 motif sets** of ≥ 3 atoms (median 7, largest 293; joint zones 62, cantons 40, altitude 14, biogeoregions 8) — `motifs.parquet`, `motif_sets.parquet`. Caveat: the largest sets are near-complete co-firing graphs of whole scene types (altitude band < 400 m: 293 atoms; biogeoregion 3: 292; band 400–600 m: 290; band > 2000 m: 244; zone 43: 243) — connected components at the display cut-offs merge everything that co-fires in a lowland or alpine scene; finer motifs need community detection on the class-specific graph (S3 proper, not run).
- **Terms (channel A; ea05 verbatim) — corrected union, run 2026-09-10 01:06 → 04:59 on the enlarged caption set (106,480 frames = main campaign 35,825 + targeted 70,655).** The 09-09 union was void: the consensus takes the MINIMUM Fightin'-Words z across families and a family counted as present on any captioned positive, so the three families that never captioned the targeted frames entered the minimum at z ≈ 0 on ~9 positives and erased the one family that did (absence was never read as depletion — the `present` mask already excludes uncaptioned frames). Fix: a family joins the consensus only with ≥ 30 captioned positives for that element; single-family elements are reported, never dropped (`models_used`, `models_underpowered`, `single_family` per element); ea05's default is unchanged for other lanes; battery re-passed 8/8.
  **Result — two families, a real cross-model check (run 2026-09-11 03:00 → 08:49; the single-family run of 09-10 is superseded).** The targeted store now carries molmo2 AND gemma4 over the same 69,965 frames (139,930 rows), both above the power floor on every targeted positive set, so the min-over-families consensus is a genuine agreement test on the new frames rather than one model's word. Of 5,262 eligible atoms **2,482 are term-associated at the registered BH bar** (2,537 with one family). For the 414 zone-specific atoms: **222 term-associated** (286 with one family), 185 unnamed-though-tested, 7 underpowered; **130 of the 222 are multi-drive** (154 before); and **no named atom rests on a single family any more** (299 did): 217 are named by molmo2 + gemma4 agreeing, 5 by all four. **Reading: requiring a second model to agree costs 22 % of the names (286 → 222) and removes the single-family caveat entirely — the survivors are the defensible set.** Against 13 named before the targeted pass, the pass is what made the check possible at all.
  The surviving terms stay specific and place-consistent: zone 9 *row · grapevine · scattered white cloud · agricultural* and *leafless · cliff · hillside · rocky · steep*; zone 0 (Ticino) *leaf · forest · foliage · trunk · canopy · forest floor*; zone 46 (Zurich city) *street · city · roof · brick · urban · building*; zone 38 *highway · lane · barrier* and *sidewalk · street · winter*; zone 16 *power line · concrete barrier · tower*.
- Per-unit tables: `membership.parquet` (atom × class: d_obs, z, p, q, log2 lift, incidence lift, A_g, B_frame, B_cell, IndVal_g + bootstrap CI, phi_g, NPMI, member), `unions.parquet` (best site-group union per atom × layer), `atom_layer_class.parquet`, `atoms_geography.parquet`, `regional_atoms_report.md`.
- **Multi-scale reading (design note Amendment 1; run 2026-09-09 03:29 → 07:44 on the 13,564 powered atoms, 33,412 observed cells; DESCRIPTIVE ONLY — the significance layer is void, below).** Characteristic scale (argmax over σ of the scale-normalized Laplacian response): **1 km for 9,130 atoms, 2 km for 3,023, 5 km for 1,411** — for two thirds of atoms the concentration scale sits at or below the smallest bandwidth offered, i.e. censored at the 1-km cell, consistent with Moran's I median 0.09 and the capture-sequence badge (a drive is a line, not a patch). Concentration (positive smoothed mass in the top 1 % of cells) median 0.40 / 0.28 / 0.15 at 1 / 2 / 5 km; hot-area median 10 / 26 / 102 cells. Effect sizes + percentiles in `multiscale/atom_scale_profile.parquet` and `atom_scale_summary.parquet`.
  **Significance VOID, instrument gated off (battery FAIL, marker withdrawn):** peak z has no power under a value-preserving permutation (the null reproduces the smoothed maximum — p median 0.42 / 0.45 / 0.57; 3 of 13,564 atoms significant across all scales), and concentration over-rejects smooth autocorrelated fields (22.5 % of smooth null atoms flagged in the extended battery, against the 0.95 bar). The p/q columns are deleted, not annotated. The next attempt needs a smoothness-preserving null — Moran spectral randomisation or variogram-matched surrogates — with concentration measured against a matched-smoothness reference (registered in the amendment; FUTURE_WORK §6).


---

# Additional superseded RESULTS excerpt

### 4b. DINO.txt atom pass on the 7B CLS dictionary (s42, bridge annex 3; battery PASS 2026-09-07 00:04; run 00:04–00:08, `outputs_v2_7b/interrogation/dinotxt_atom_pass/`)

- **What:** per atom, the mean DINO.txt global vector of its top-1,000 selector-kept firing frames, contrasted with the corpus reference
  and ranked over the 11,571 measured terms by a per-term null (random kept sets of the same size); frame-level rule 4 of the bridge
  registration, full corpus. Text matrices fingerprinted to the vocabulary (audit F17). Ø audit clean.
- **Resolving power at atom level (characterised, not gated):** planted-by-cosine pseudo-atoms rank their own term at median 14
  (33 % top-10, 79 % top-100 of 11,571); ANY-lineage pseudo-atoms give per-term AUC median 0.77 (the bridge's certified 0.775),
  92 % above 0.55 on specific terms; null calibration: 0.17 % of (random set, term) pairs at z ≥ 3 (z sd 1.01). **The z ≥ 3 bar is
  vacuous for real atoms** (median 3,353 significant terms per atom at N = 1,000) — the reading is the **top-5 by z**, an annotation.
- **Coverage:** 32,758 atoms with ≥ 100 kept firing frames (13,564 powered ≥ 1,000); **all 414 zone-specific atoms read**, e.g.
  a6242 *motorboat · small boat · sailboat*, a7806 *heavy snowfall · snowstorm*, a5787 *eiger · eiger mönch · jungfrau · prominent glacier*,
  a7132 *large lake · lake como*, a6050 *railways · electric train*, a3111 *high-voltage power line*, a6145 *dense fog*, a4411 *motorhome ·
  camper van*, a16277 *cyclists · bike ride* (`report.md`). Capture atoms read as capture (a3147 *dark window · water droplet · bokeh*).
- **Agreement with caption channel A (rule 5; 3,356 atoms with channel-A terms):** exact-term overlap@10 mean 0.05 (median 0; null
  0.0015), **32 % of atoms beat their decoy-null 95th quantile**, Spearman median 0.21 — the channels describe the same content in
  different words (a1: channel A *leaf · forest · canopy*, bridge *leaf litter · beech · winter forest · woodland trail*), so word-level
  overlap understates agreement; disagreements are listed per atom, not reconciled.


---

# Obsolete intermediate expansion screen

- **Expansion identity screener (corpus-wide, PENDING — 757/1,330 tars at 15:40):** parts so far 3,167,735 ok, pass@0.90 = **1.000**, median cos 0.9985; 37,265 `member_missing` (explained: re-download tar membership drift → frame sits in a neighbouring tar; verified 214/214 on tar 000131), 45 `no_tar`. Final report `expansion_screen_report.json` after the missing pass (`v2_data/curation/expansion_screen_parts/`; CS 2026-09-02 audit bullet, lane map). Earlier 2,000-frame stratified measurement: seven lanes clean, expansion 2.8 % mismatch (7/250) (GTP§7 2026-08-14).
