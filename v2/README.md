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

## Where we are (2026-09-04)

**Established.**
- **The corpus is rebuilt and correct.** 16,576,564 frames, crops fixed (the v1 corpus was ~77 % geometrically
  distorted), a stable identity key, all three backbones re-extracted, an exact cross-backbone alignment.
- **The landscape reads as a continuum, on every backbone and at every scale we can test.** Full-data
  persistence and density both say one connected body (7B scene-level: 1 component, 100 %); the continuum is
  folded (geodesic/ambient distortion ~3–4); intrinsic dimension ≈ 22 (7B), 16 (AIM), 12 (V-JEPA2); backbones
  agree on the *fields* (variety, dimension) while their *partitions* are arbitrary cuts.
- **Thirty shared axes** describe the continuum's directions (found by a registered cross-backbone stability
  rule; K is published as a curve — 30 is a convention). Counted to the instrument's floor the stably *orderable*
  spectrum ends at 35, but the *shared* subspace is far larger: held-out cross-backbone agreement stays ≥ 0.3 on
  ~190 directions (≥ 0.5 on 120, ≥ 0.8 on 36) and decays smoothly — the count rule measures orderable axes, not
  shared dimension, so both are reported as curves. **The DINO-specific frame (7B × ViT-L, done 09-05 05:22) orders far more:**
  51 axes at the same bar (76 to the floor, agreement ≥ 0.87 to the stop), 73 of 76 with environment content, all national in
  extent (median range 4.4 km), overlapping the three-backbone frame in only ~14–19 dimensions; its local axes are 209, all
  shared across zones; it explains local variance far better (adequacy 0.43 alone, 0.50 with local axes, vs 0.19 / 0.26 for the
  shared frame; reference 0.55). A third frame — the text-aligned DINO.txt head paired with 7B (done 09-06 04:04) — orders
  45 axes at the bar (67 to the floor) with the same geometry as the DINO frame (45 of 45 principal cosines ≥ 0.8), 64 of 67
  environment, all national. Naming now triangulates three channels — captions, region tokens, and the text direction of
  the axis itself — and their agreement tracks how stable the axis is: 41 % of the most stable poles share a word across
  all three, under 8 % of the weakest; the direction channel is the most specific (zermatt · furka, cornfield · rapeseed,
  swiss plateau, black forest, electric train · tram). All names are measured terms awaiting your approval. (Caveat recorded 09-04: the instrument's block-permutation null
  can move only ~25 % of rows at corpus scale, so it is near-vacuous; stability, not the null, was the binding rule — no
  count changes.) They explain about a fifth of local variance: **roughly
  half of what varies inside a 5-km cell is place-specific**. **Local axes (done 03:00):** searching inside each of
  53 zones for directions the 30 miss finds many (20 / 130 / 179 at the three sample rungs), but almost all are
  *shared* across zones rather than place-specific, they close only ~8 % of the adequacy gap, and half are
  dominated by capture source. The precise statement (2026-09-05): the frame-level embedding has **no further linear,
  cross-model-stable directions specific to those zones**. That test does not cover sparse, conjunctive or patch-level
  regional features; those are the sparse-autoencoder atoms and their co-activations by place. **First pass of that
  test (09-05 23:04):** of 13,564 sparse-autoencoder atoms, 414 atom–zone pairs are zone-specific under the registered
  spatial null (median specificity 0.40, 3.9 log2 lift), altitude bands are the strongest place layer, and co-firing
  motifs form 124 sets — so regional structure exists in the sparse features where linear axes found none. Read with
  its caveats: per-zone counts follow frame counts, not area, and a few atoms are capture, not landscape. **Names (09-06
  04:21):** 3,115 of 5,653 tested atoms are term-associated, but the zone-specific ones are mostly *unnamed by construction*
  — the caption sample is spread evenly over 193 zones, so an atom concentrated in one zone meets only a handful of
  captioned frames (median 4; 13 named, e.g. Ticino leaf · fall · canopy). Unnamed geographic members are a first-class
  state in the Atlas; the routes to names are the patch-level arm (region atoms carry the DINO.txt term channel) or,
  on your ruling, a targeted caption pass over those atoms' frames; exemplar montages need no names.
- **Language is grounded in the photographs** (audit F16, 2026-09-04, resolved the same day): for ~40 % of the 56k
  caption frames (Mapillary) the captioned image was a sibling processing version of the corpus member, not the member
  itself. Resolved 09-04 21:48: the images were replaced by the corpus pixels and the bridge re-certified on them with the
  same result (median AUC 0.771 → 0.775, all gates pass), so the captions stand and no re-captioning is needed. The cause can
  no longer recur: every corpus read now goes through one resolver that verifies the tar's identity
  against the extraction record, and a commit hook rejects any new tar glob. 168k prompt-free captions; sparse autoencoders on all three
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

**Running now.** The corpus-wide patch stream is **complete and certified (19:54 on 2026-09-04**: all 16,576,564 frames, every
gate passed); region axes, then patch sparse autoencoders and region terms, run automatically from here.
The expansion identity screen resumes after the certification marker; the spatial max-extent GPU test runs once the cards
free. Environment axes: family-general frame counted to the floor (stable spectrum ends at **K = 35**; shared subspace ~190 at
the 0.3 agreement floor), attribution / extent / names running; the DINO-specific frame waits for the certified ViT-L stream.

**Built, waiting to run.** Element Atlas code (battery-certified; its registration is being rewritten for the
four-leg scope); patch-stream certification and the 7B patch sample (after the sweep).

**Designed, not built.** Spatial stages 1–6 (encoder battery → multi-tile pilot → national build → instrument
suite → concordance → interpretation); the bidirectional field model's v2 retrain; language naming after the
match pairs; SLFM.

## Roadmap to the Element Atlas and the distilled model (updated 2026-09-04 14:35)

Dates are plain estimates from measured rates on this machine; "gate" means a battery or user ruling that
must pass first. Nothing below is a finding until it lands.

**Phase 0 — finish what is running (now → 2026-09-05)**
| Lane | Left to do | Owner | Estimate |
|---|---|---|---|
| ViT-L patch stream | **sweep DONE 09-04 14:22** (2,028 shards, all rows); left: certification arms, the 7B fit-sample 8×8 pass (~3–4 h, GPU 0), arms A1/C8 → `PATCH_STREAM_CERTIFIED` | patch session | certified ≈ 09-04 night |
| Environment axes (F3 / FD) | F3 count-to-the-floor DONE (stable spectrum ends at K = 35); running: post-processing, attribution (capture vs environment), extent (place / regional / national), verbatim names; FD frame waits for the certified ViT-L CLS sidecars | local-axes session | F3 report ≈ 09-04; FD ≈ 09-05 |
| Spatial leg — max-extent test | 7 sites prepared, CPU dry runs clean; the ~1.5 h GPU run waits for the GPUs to free after the 7B fit-sample passes | spatial session | ≈ 02:00 on 09-05 |
| Euler (CPU, no GPUs) | **Round 1 VERIFIED 17:50** — identity check Montreux 129/129 + Rorschach 109/109 windows, zero difference (compute nodes need the ETH proxy; fixed); per-tile sidecar array running; **round 2 submitted**: national 2 m surface blocks (597 regions) + Neuchâtel dense cloud (17 regions) | Euler-for-Spatial session | round-2 products ≈ 09-05 |
| Expansion screener + missing pass | running on the 4090 (870 / 1,330 tars; ~10 min per tar there), then the relocation pass and report; ops only, gates nothing | pipeline session | ≈ 09-08 |
| Language naming (§18) | all three atom-match pairs done; naming from measured terms not yet scheduled | pipeline session | 09-05 (CPU, alongside) |

**Phase 1 — locate structure inside frames (2026-09-05 → 09-10)** · gate: patch stream certified
1. Region axes (s35, registered) on the 8×8 stream — **derived 09-05**: 84 (raw) / 80 (centered) orderable axes at 4×4, 128 / 127
   at 8×8 (the instrument's ceiling); the frame-level axes are contained in them (R² 0.75 forward, 0.41 reverse); cross-check
   done; region SAEs done 09-06 11:35 (after a 10-hour stall on 09-05 — an out-of-memory kill that left no log line; a watchdog
   now catches that); corpus scores written 16:14 (int8, 0.8 bar, 422 GB split across DISK_2 / DISK_1); region terms running.
   The three "memory flips" the run caught were traced to a CUDA-process-only write pattern; a 32 GB userland RAM test was clean.
2. Patch-level sparse autoencoders (needs the token path in `sae.py`; open Layer-B decision: raw-streaming
   refit vs projected reference) → region atoms with certified region↔term scoring (DINO.txt, 64 regions).
3. FD environment axes + ViT-L patch-term naming for every axis pole.
4. **Completeness pass (your go 09-06 evening):** ViT-L becomes a fourth backbone through the same apparatus — its own sparse
   dictionary and the 7B ↔ ViT-L atom match (the within-family control for the cross-family partner rates), its own variety field
   and zone tree recorded as a fourth partner cut against the 7B zones (which stay the unit set) — and the DINO.txt atom pass on the
   7B atoms (bridge annex 3), a fourth naming route for the 414 zone-specific atoms. Geometry battery + confirm chain on ViT-L later.
   **Done 09-08:** the DINO family shares ~73 % of its atom vocabulary across scales (7B ↔ ViT-L) against 11–23 % across SSL
   families, and ViT-L's zone tree reproduces the 7B zones at AMI 0.77 (AIM 0.63) — the 7B unit set is family-robust. Every one of
   the 414 zone-specific atoms carries a DINO.txt reading.
   **Concepts for the zones (09-09):** the direct route — each zone's own caption vocabulary against the rest of the corpus, with a
   spatial null, clustered into words that co-occur — gives 211 clusters over the 53 zones, 122 of them zone-specific: Ticino reads
   *leaf · canopy · forest floor · stone wall · mediterranean · boat · palm*, a ski zone *ski · lift · chairlift*, a plateau zone
   *rural · field · crop · corn*. Where the atoms' DINO.txt and caption readings say the same words, the concept has emerged from
   three independent channels; that agreement is reported per zone, never forced.
   **ViT-L through the geometry battery (09-10):** continuum-leaning on every instrument, intrinsic dimension 15, folded geodesics —
   the same reading as the three families, and its geometry agrees with its 7B teacher at CKA 0.9 while sharing only a third of its
   neighbourhoods, the within-family baseline every cross-family number is now read against.

**Phase 2 — spatial leg to a national record (2026-09-04 → ~09-25)** · your rulings at each step
1. Max-extent GPU test → stage-1 encoder-level battery → 3–4-tile pilot across the acquisition strata.
2. National build at the adopted speed levers (grid-shared levels, 300k-voxel budget, bf16 with one fp32
   reference): ~6,900 4090-hours as first built ⇒ the levers must bring it under ~2 weeks on both cards;
   this is the long pole and competes with SLFM for the GPUs.

**Phase 3 — Element Atlas (2026-09-10 → ~09-20, CPU; runs LAST by your ruling)** · gate: registration
1. Rewrite `config/element_atlas_registration.yaml` for four legs (CLS + patch atoms, DINO.txt patch terms,
   spatial form channel as interface until stage 1 lands) → REGISTERED.
2. Run ea00–ea06 (48 GB gate): elements × geography × language × cultural layers, graded membership,
   uncertainty rendering; internal deliverable first, public rendering only when v2 concludes.

**Phase 4 — distilled landscape model, SLFM (design session ~09-08; training ~09-15 → ~10-10)**
1. Design session first (2–3 days, no training before it): the six open questions (scratch vs teacher-init,
   patch-distillation source, ViT-B→L gate, caption tower, geometry targets, eval protocol).
2. Student ViT-B/16 at 256 px, bf16, distilled from the three frozen teachers (student forwards only), staged
   losses gated one by one; the certified apparatus is the evaluation — the continuum must reproduce.
3. ~6 h/epoch at 800 img/s ⇒ 4–6 days per stage on both free GPUs; a certified checkpoint with its
   evaluation report ≈ 4 weeks after the design session **if** the GPUs are free — the spatial national
   build is the conflict to schedule around.

**Critical path:** patch stream (09-05) → patch SAEs + region axes (09-10) → Atlas registration and run
(09-20); SLFM design can start 09-08 in parallel; GPU time is the binding constraint from 09-05 on.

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
