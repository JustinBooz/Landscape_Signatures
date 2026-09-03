# Swiss Landscape Signatures — what we are doing, and what we are working towards

*One page. Plain language. Current as of 2026-09-03 12:20. Detail lives in the five documents linked at the end.*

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
   point cloud around each place — an equal leg, decided 2026-09-02).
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

## Where we are (2026-09-02)

**Established.**
- **The corpus is rebuilt and correct.** 16,576,564 frames, crops fixed (the v1 corpus was ~77 % geometrically
  distorted), a stable identity key, all three backbones re-extracted, an exact cross-backbone alignment.
- **The landscape reads as a continuum, on every backbone and at every scale we can test.** Full-data
  persistence and density both say one connected body (7B scene-level: 1 component, 100 %); the continuum is
  folded (geodesic/ambient distortion ~3–4); intrinsic dimension ≈ 22 (7B), 16 (AIM), 12 (V-JEPA2); backbones
  agree on the *fields* (variety, dimension) while their *partitions* are arbitrary cuts.
- **Thirty shared axes** describe the continuum's directions (found by a registered cross-backbone stability
  rule; K is published as a curve — 30 is a convention). They explain about a fifth of local variance: **roughly
  half of what varies inside a 5-km cell is place-specific**. **Local axes (done 03:00):** searching inside each of
  53 zones for directions the 30 miss finds many (20 / 130 / 179 at the three sample rungs), but almost all are
  *shared* across zones rather than place-specific, they close only ~8 % of the adequacy gap, and half are
  dominated by capture source. The unexplained local variance is not hidden landscape axes; it is capture and
  fine-grained scene content the frame-level axes cannot carry — which is what the patch stream is for.
- **Language is grounded in the photographs.** 168k prompt-free captions; sparse autoencoders on all three
  backbones; all three cross-model atom matches done — 11 % of live 7B atoms have a significant AIM partner, 23 % a V-JEPA2 partner, and 38 % of AIM atoms a V-JEPA2 partner (the smaller vocabularies map back at 56 / 70 / 35 %);
  a DINO.txt bridge certified on photograph content annotates all 30 axes and agrees with the caption channel in
  direction (median rank correlation 0.25), not term-for-term.
- **Clustering is confirmation, not discovery.** For 7B the full chain is complete: 324 communities above the
  fragment floor, **0 candidate signatures**. Only 10 are recovered by the co-equal paradigms (36 → 6 across
  settings) and every one of those ten is a capture-artifact community (camera type, crop version, source);
  240 of the 324 are capture-confounded; none beats the spatial null. Modes within a gradient, not types —
  and the sharpest modes are the camera, not the landscape. **AIM (done 22:02): 0 of 422**, no community
  recovered by any co-equal paradigm at any setting, and **all 422 are capture-confounded** (crop version,
  camera type, source) — the provider-sensitive backbone partitions capture, not place. **V-JEPA2 (done 00:32): 0 of
  392**; its communities are often geographically coherent beyond chance (242 beat the spatial null), but 380 of 392
  are capture-confounded and the single paradigm-recovered one is a camera-type community. **All three backbones
  agree: no candidate landscape signature survives.** The clustering layer confirms the geometry.
- **The spatial leg works at stage 0.** A frozen point-cloud encoder on one tile gives place embeddings that are
  spatially coherent (ρ +0.46 vs 0 under shuffle) and partially predict the image leg (ρ +0.28); a national
  pass would cost ~1,600 GPU-hours. A national best-density source register is built.

**Running now.** The corpus-wide patch stream (both GPUs, TF32 since 22:15, ≈117 img/s, done ≈ 2026-09-04
midday). Everything else yields to it by your ruling: the expansion identity screen is paused (resumes automatically
after), the spatial stage-0 spike is stopped with runs 1–9 complete and analysed. Also running on CPU: **environment
axes** (registered this morning on your go): for every axis with environment content, its *extent* (place-specific,
regional or national) and its attribution (how much is capture vs environment), on two frames — the registered
three-backbone frame extended to the instrument's floor, and a DINO-family frame (7B × ViT-L) — with names as
measured terms only. Battery passed 9/9; the extension run is long (the registered 32-component run took 41 h).

**Built, waiting to run.** Element Atlas code (battery-certified; its registration is being rewritten for the
four-leg scope); patch-stream certification and the 7B patch sample (after the sweep).

**Designed, not built.** Spatial stages 1–6 (encoder battery → multi-tile pilot → national build → instrument
suite → concordance → interpretation); the bidirectional field model's v2 retrain; language naming after the
match pairs; SLFM.

## What happens next, in order

1. Clustering confirmation (00:32) and local axes (02:41) are complete → environment axes (running) close the continuum account.
2. Atom-match pairs are complete (2026-09-03 01:13) → language naming from measured terms.
3. Patch stream completes and is certified → patch-level sparse autoencoders → elements can be located in frames.
4. Spatial spike verdict → stage-1 battery → multi-tile pilot (user decides sequencing and storage, §15 of the draft).
5. Element Atlas registration rewritten for all four legs → runs last.
6. SLFM design session.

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
