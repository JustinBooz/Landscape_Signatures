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
