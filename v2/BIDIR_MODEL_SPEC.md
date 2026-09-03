# Bidirectional model v2 — architecture & plant-community/ecology as first-class channels

**Status: SPEC / BUILD-IN-PROGRESS (opened 2026-07-19).** Authoritative design doc for the v2
rebuild of `bidirectional_model/`. The live build state is the Status/Changelog at the bottom. **Stage 5 (model heads) is DONE
(2026-07-19); Stages 0–4, 6–7 are pending/gated.**
Governed by the v2 campaign (`v2/README.md`, `v2/CAMPAIGN_STATUS.md`) and the model contracts in the
root `CLAUDE.md`. **Nothing here touches the canonical clustering, the current model of record
(`phase6_structured`), or the website until v2 concludes** — every stage is additive (new files, new
heads default-off / byte-identical at weight 0, new reduction tags), checkpoint-driven, resumable, and
GPU-gated on explicit user go.

---

## 0. One-paragraph goal

Make **architectural character** and **plant-community / ecology** *deliberate, characterizable,
steerable* channels of the learned landscape-signature field — read from the **actual building pixels
and plant pixels** in each frame, not inferred from the whole-scene vector (which, in v1, cheated: it
recovered "flora" almost entirely through elevation). v2 makes this newly possible because it extracts
**dense per-patch tokens** for every frame across three backbones on **correctly-cropped fov90**
images. That single substrate change dissolves the two v1 blockers (whole-scene confound + the ~1.4%
coverage of the segment→crop→re-embed channel). This spec grounds both channels in a **research pass
(2026-07-19)** that surveyed how others derive this content from ground-level imagery; the honest
finding is that architecture is well-trodden and low-risk, while a street-scene *plant-community*
channel is genuinely novel and must pass a recoverability gate before we commit to it.

Framing carried forward from v1 (unchanged, load-bearing):
- **Flora and architecture are CORE signature components.** Their correlation with culture and
  geography is the *point* of a landscape signature, not a confound to orthogonalize away
  ([[feedback-flora-is-core-signature]], [[feedback-characterize-dont-gate]]).
- **"Establish + decompose," not "inject."** We first establish the content is genuinely in the
  embedding, then make it legible/load-bearing — never fabricate it and read it back (circular).
- **Leakage contract (§6.4).** The channels are VISUAL / image-intrinsic. They enter the model as
  **aux targets on `z_img`** (location→signature direction), NEVER as inputs to the image→location
  direction. Location-indexed tables (GWR registry, GBIF assemblage, STL, LABES) are **validation
  targets and label-generators only** — never model inputs.

---

## 1. What v2 changes (the enabling substrate)

| v1 (why the channels stalled) | v2 (what unblocks it) |
|---|---|
| Model saw only the **CLS vector** — veg/buildings/road/sky entangled in one global descriptor | **Dense per-patch tokens** for all ~14M frames × 3 backbones (WS-E, live; `v2/PATCH_TOKEN_HANDOFF.md`) |
| Reading flora from CLS ≈ reading **elevation** (whole-scene within-band probe → ~0 residual) | Segment veg-pixels → pool **only their patch tokens** → a descriptor that literally reads the plants |
| Veg-specific channel needed segment→crop→**re-embed** → only ~1.4% coverage | Patch tokens already exist → veg/building descriptor for the **whole corpus, free** |
| Crop artifacts baked into embeddings; arch axis picked up **capture-source** signature | Correct fov90 crops → the biggest source-nuisance component (crop geometry) is gone at the input |
| Positional row joins (the F8 class) | `image_uid` exact key joins → clean target alignment |

**One nuance from the token contract** (`scripts/archive_ingestion/PATCH_TOKENS.md`): the all-image
tier (**Layer A**, every frame) is a **4×4 = 16 region-token** grid (equal-block spatial average of the
full patch grid), each a **256-D fixed-seed sparse random projection** (Johnson–Lindenstrauss,
norm/distance-preserving) of the backbone's patch dim; the **full patch grid** (32×32 for 7B, 16×16
AIM, 24×24 V-JEPA2) is kept only for a **~200k stratified Layer-B sample** (`.patchfull256.pt`). So the
design is two-tier: a **coarse, full-coverage** region pooling over all frames, and **fine open-vocab
masking** on the Layer-B sample used to fit projectors, run the gate, and train the SAE. All patch-token
work lives in the 256-D projected space (the raw 4096-D patch tokens are *not* persisted) — fine for
pooling, clustering, distance, and SAE, which the JL projection preserves.

**Consequence for the design:** the v1 fork "structured subspace inside the joint sphere *vs.*
patch-pooled descriptor" **collapses** — both need the same v2-native primitive (segment → pool that
region's patch tokens), so we build that primitive once and feed it to both.

---

## 2. The unified mechanism (one primitive, two uses)

```
frame ──► [frozen backbone]
             ├─► CLS token  z_img            (existing: the field / clustering substrate — untouched)
             └─► patch-token grid  P ∈ ℝ^{n×D}
                      │
        open-vocab segmentation (text prompt) ──► veg mask, building mask
                      │
             masked mean-pool over patch tokens
                      ├─► v_veg  = pool(P | veg mask)     ("what the plant pixels look like")
                      └─► v_arch = pool(P | building mask) ("what the building pixels look like")
                      │
        ┌─────────────┴──────────────────────────────────────────────┐
   USE 1: explicit channel descriptors            USE 2: sparse-autoencoder dictionary on P
   (aux-target heads read v_veg / v_arch)          (veg atoms / arch atoms = privileged subspace,
                                                    with patch attributions + causal steering)
```

**Two token tiers (from the v2 contract):** at scale, `pool(P|mask)` is a **soft weighting of the 16
Layer-A region tokens** by each region's veg/building occupancy (segmenter run on the source frame,
downsampled to the 4×4 region grid) — coarse but full-coverage and cheap. On the **~200k Layer-B
sample** the same pool runs over the **full patch grid** for fine descriptors and to fit the
projectors, run the recoverability gate, and train the SAE. The segmenter reads the source JPEG via the
tar resolver ([[reference-tar-pt-image-resolution]]); the 256-D tokens come from the shard sidecars.

**Methods (research-verified 2026-07-19; citations §8):**
- **Segmentation:** training-free open-vocab masks from text prompts — **Grounded-SAM** (Grounding DINO
  + SAM; backbone-agnostic; the safe default) or the project's already-deployed **SAM3** stack (used
  by `ws3d_causal_ablation.py`). CLIP-patch methods (ProxyCLIP, SC-CLIP) are CLIP-specific and
  **untested on DINOv3-7B/AIM-7B/V-JEPA2** — do not assume transfer.
- **SAE on patch tokens:** **PatchSAE** (patch-wise concept attributions), **saev** (per-feature
  real-image exemplars + a *manipulable decoding vector* → patch-level causal edits with no backbone
  retrain), convex-hull SAE on frozen DINOv2 (32k-atom dictionary). This is *exactly* the
  "privilege subspaces within `z_img`, don't staple on descriptors" recipe of
  [[project-semantic-subspaces]], and it dovetails with the v2 interrogation plan
  (`v2/RESEARCH_BRIEF.md` #1 already names PatchSAE/RA-SAE as the top workstream) — same tool, two
  deliverables.

---

## 3. Architecture channel (low-risk; adapt, don't import)

Research verdict: this is **well-trodden**. End-to-end street-view→building-attribute pipelines exist;
the only real trap is that regional/vernacular character **does not transfer across regions**.

**Design:**
1. **Localization (reuse OpenFACADES recipe).** Match frames to building geometry via an
   isovist/vantage test (we already have building geodata — GWR/TLM3D — from `geodata_enrich_v2.py`),
   isolate the building region. In v2 we do this with the **building mask from §2**, not a separate
   reprojection pass — the patch tokens are already framed correctly.
2. **A visual vocabulary of Swiss vernacular character**, not canonical art-history styles. Build on
   the interim vocab (`config/architecture_interim_vocabulary.yaml`) + a **Rodewald** expert term set
   (request drafted: `RODEWALD_TERM_REQUEST_DRAFT.md`). Attributes: roof form, façade material,
   window/opening rhythm, vernacular↔modern, building era band.
3. **Fine-tune a small VLM over that vocabulary — do NOT rely on zero-shot.** Research: a fine-tuned
   InternVL3-2B beat zero-shot GPT-4o on all four building attributes and generalized better to an
   unseen city. Zero-shot is the **cold-start / vocabulary-building** option only.
4. **The domain-shift guardrail is mandatory.** An Amsterdam building-age model collapsed **81% → 24%**
   applied zero-shot to Stockholm; fine-tuning on 1.5k–15k local samples recovered it to 57–72%. So
   the arch VLM/target **must be adapted on Swiss frames** — a foreign style/age model is invalid for
   vernacular character. (This is precisely why v1's GWR-registry target failed to capture "visible
   character": registry attributes ≠ what the building looks like.)
5. **Channel:** `v_arch` (building-pixel patch-pool) → an **ArchCharacterHead** aux target predicting
   the vernacular-style vector (+ era/material as secondary attributes), masked to building-present
   frames. Building year / GWR category stay **external validation only** (leakage).

Prior v1 evidence this will carry signal: the arch style subspace ⊥ vegetation already showed
**canton-lift 3.66×** (residual 3.35× after partialling terrain/density) — regional style is genuinely
there; v2 just reads it from the right pixels, de-confounded from built-ness and (clean crops) source.

---

## 4. Plant-community / ecology channel (novel; gate before committing)

Research verdict: **harder and more novel**, but with a real precedent and a real domain-gap fix.
**User decision 2026-07-19: target habitat / ecological CHARACTER, not species identity.**

**Why habitat/character, not species assemblage, is the primary target:**
- Habitat-type classification **from ground-level photos already works and rivals experts**: 18 UK
  broad habitats, top-3 **91%**, MCC 0.66 (SwinT-L), beat ecologists in a blind study. The paper's key
  line: *"ground-level imagery captures structural and compositional cues invisible from above."*
- Reading **character** (woody↔herbaceous, open↔closed, managed↔wild, moisture/nutrient-indicator
  structure) is far less exposed to the macro→street domain gap than species identity, because you're
  reading *structure you can see*, not naming a plant.
- It is exactly what "plant communities / ecology" means for a landscape signature, and it keeps the
  "visible flora drives it" requirement (habitat structure **is** visible).

**Targets (in priority order):**
1. **Habitat / vegetation type** (primary). Label source: **Pl@ntBERT** (species-list → EUNIS habitat
   at ~92%) run over the existing GBIF assemblage cells → a per-cell EUNIS/habitat label to predict
   from `v_veg`. (Pl@ntBERT is a *label-generator/teacher*, not an image model — the imagery→label
   step is ours to build; predicting *habitat* sidesteps the imagery→species-list bridge we don't
   have.)
2. **Ecological character axes** (primary-secondary). The v1 floristic ordination axes
   (`outputs/floristic/floristic_enriched.parquet`, axes 1–6, ecologically coherent) + structural
   proxies. These are the "FloristicHead" targets, now fed from `v_veg` instead of whole-scene `z_img`.
3. **Species assemblage** (secondary / diagnostic). PlantCLEF-2025-style multi-label, only if the gate
   clears — its provided pretrained ViTs are a starting teacher.

**The domain-gap bridge (the single most actionable finding).** v1's flora teacher stalled on the gap
between macro close-up GBIF/iNat reference photos and distant street-scene vegetation. A street-tree
study fixed exactly this by **CLIP-filtering the reference set by perspective** — prompt *"a photo of a
large mature tree in an urban landscape"* reduced ~3.6M iNat images to **59,132** that match the
street-view geometry, before using them as a teacher. **We apply the same filter to the ~71,749 teacher
images** (v1 downloaded them to `outputs/flora/teacher/`) — keep only street-compatible-perspective
references. (Source flagged as promising but *not* adversarially re-verified in the research pass — it
is cheap for us to validate directly, and doing so is Stage 1's job.) *Stage-1 note: a repo-wide search
on 2026-07-19 did not find the teacher dir at the v1 path — v2's disk-relief passes may have reclaimed
it; Stage 1 must first relocate or re-fetch the teacher set (re-downloadable by
`teacher_manifest.parquet` if the manifest survived).* *Note:* CLIP/SigLIP is **not on
disk** per v1 profiling — resolve the segmenter/perspective-scorer availability in Stage 0 (SAM3/
Grounding DINO are present; an open-vocab scorer may need install into `baukultur_vpr`).

**The mandatory gate (do not skip).** Nobody has published the true macro→*distant*-street-scene
vegetation→community result — this is the novel/risky part. So we keep v1's recoverability discipline:
before committing the full head, run the **within-elevation-band** gate (reuse
`eval_flora_within_band.py` pattern): does `v_veg` (patch-pooled veg tokens) → habitat-type beat the
elevation/greenness baseline *within* narrow elevation bands, with a non-veg-pixel control near chance?
Pre-register go/no-go (adapt `config/flora_vegetation_prereg.yaml`). PASS → build the head; FAIL →
report it as decomposition-only and stop, don't over-invest.

---

## 5. Model integration (the phase-6 structured sphere, v2)

The heads slot into the existing structured-sphere design (`model.SphereBlockHead` lineage), with the
key change that block heads now read **v2 patch-pooled descriptors** as their supervised targets rather
than v1 whole-scene subspace coords:

- **Veg block** (joint-sphere dims 0–31) → predicts the habitat/ecological-character target from §4.
- **Arch block** (dims 32–79) → predicts the vernacular-character target from §3, masked to
  building-present frames.
- **Rest block** — everything else.
- **Aux heads** read only their block slice (structured subspace) and are supervised by
  `v_veg` / `v_arch` targets; `UncertaintyWeighter` (Kendall-Gal) auto-balances block losses (so
  adding a habitat/character category is +1 block, no manual weight tuning).
- **Source-adversary — lighten or retire.** v1 could not strip capture-source because it was
  *nonlinearly baked into the frozen features* (root cause: `fit_source_subspace.py`, linear
  0.82→0.17 but nonlinear 0.83→0.82). **v2's correct crops remove the crop-geometry component that was
  the dominant source signature**, so re-measure source predictability on v2 features FIRST; keep only
  a light gradient-reversal adversary if residual source still contaminates the arch block. (The parked
  "source-adversarial autoencoder / conditional normalization" idea remains the escalation if needed —
  but v2 may make it unnecessary; measure, don't assume.)
- **Missing labels:** frames with no visible building (arch target NaN) or unresolvable vegetation are
  **row-masked** per aux (the existing `isfinite` mask convention), never forced.
- **Deliberate typology (the λ-knob):** register `z_repr = [z_rest; λ_v·z_veg; λ_a·z_arch]` as a new
  **reduction tag** run through the existing pipeline (λ=1 ≡ identity; high-λ amplifies the genuine
  veg/arch subspaces). The **contrast** vs. canonical across the λ-sweep is the finding — reported as a
  labeled comparison axis, **never promoted**; canonical stays byte-untouched.

Everything is flag-gated and **weight-0 byte-identical** (backbone unchanged when a channel is off),
consistent with the current `--structured-sphere --veg/arch-block-*` conventions.

---

## 6. The SAE dictionary (shared with v2 interrogation)

Train a sparse autoencoder per backbone on the **patch tokens** (PatchSAE/saev recipe). The veg-firing
and arch-firing atoms *are* the privileged subspaces — with patch attributions (where they fire) and a
manipulable decoding vector (causal steering / counterfactual landscape edits). This gives:
- **Characterization:** monosemantic atoms ("terraced vineyard," "timber-gable farmhouse," "alpine
  scree") named by re-pointing the existing VLM/QC naming stack (`caption_archetypes.py`,
  `pole_terms.py`, `qc_archetype_images.py`, `ws3d_causal_ablation.py`) at "SAE atom" as the sampling
  unit.
- **A causal gate for free:** the saev decoding vectors let us *ablate* a veg/arch atom and measure the
  channel/field shift — the WS3d-style causal test, extended to the new channels.
- One tool serves both the channel build and `v2/RESEARCH_BRIEF.md` #1.

---

## 7. Build stages (ordered; each checkpoint-driven, resumable, GPU-gated on explicit go)

| # | Stage | Compute | Depends on | Output |
|---|---|---|---|---|
| **0** | **Substrate + segmenter smoke.** Confirm the v2 patch-token dump format (`PATCH_TOKEN_HANDOFF.md`); pick/verify the open-vocab segmenter (SAM3 vs Grounded-SAM) + an open-vocab perspective-scorer availability in `baukultur_vpr`; smoke on ~50 frames. | CPU + tiny GPU | v2 patch tokens (any shard) | segmenter choice memo + veg/building masks on the smoke set |
| **1** | **Perspective-filter the flora teacher.** Apply the CLIP/VLM perspective prompt to the 71,749 on-disk teacher images → street-compatible subset; validate the filter visually (contact sheet). | CPU / light GPU | teacher on disk | `teacher_manifest_streetfiltered.parquet` |
| **2** | **Descriptor builder** `graph_pipeline/patch_pool_descriptors.py` — segment veg/building, masked-pool patch tokens → `v_veg` / `v_arch` per frame. Resumable (chunk checkpoints, like `flora_encoder`), full-corpus but **GPU-gated**. Build + smoke on one shard first. | GPU (gated) | Stages 0 | `outputs/subspaces_v2/v_veg.mmap`, `v_arch.mmap` |
| **3** | **Targets.** Habitat/EUNIS labels via Pl@ntBERT over GBIF cells; ecological-character axes (reuse floristic field); arch vernacular-vocab targets via the Swiss-fine-tuned VLM. | CPU + gated GPU (VLM) | GBIF field, teacher | `outputs/subspaces_v2/{habitat,arch_char}_targets.parquet` |
| **4** | **Recoverability gate** (§4). Within-band `v_veg`→habitat vs baseline + non-veg control; pre-registered go/no-go. Arch cross-region adaptation check. | CPU | Stages 2–3 | `outputs/subspaces_v2/gate_report.md` |
| **5** | **Model heads.** `HabitatCharacterHead` + `ArchCharacterHead` in model.py/loss.py/data.py/train.py, flag-gated, default-off, weight-0 byte-identical, `UncertaintyWeighter`-balanced, row-masked. **CPU-smoke-tested (new tests) — no training run.** | CPU (build+test) | map of current code | code + green pytest |
| **6** | **Retrain** (one gated run) with the new heads on v2 embeddings + descriptors; report field metrics (must not regress), block fidelity (out-of-block R²), and the λ-sweep typology contrast. | GPU (gated) | Stages 2–5 | `checkpoints/v2_*/` + eval |
| **7** | **SAE dictionary** on patch tokens; name atoms; causal ablation gate. | GPU (gated) | Stage 0 | `outputs/subspaces_v2/sae/` |
| **8** | **Characterization + webapp** (Plates VIII/IX successors). **DEFERRED — website frozen until v2 concludes.** | — | Stages 6–7 | (later) |

Stages 0–1 and 5 need **no heavy GPU** and are the immediate build. Stages 2–4, 6–7 are **gated on
your go** and sequenced one-GPU-at-a-time behind the running v2 extraction.

---

## 8. References (research pass 2026-07-19; verification vote in brackets)

Architecture:
- **OpenFACADES** — Liang et al., ISPRS J. Photogrammetry & RS 230 (2025), `arXiv:2504.02866`, code
  `github.com/seshing/OpenFACADES`. Mapillary→OSM isovist match → façade reprojection → VLM attributes
  [3-0]. Fine-tuned InternVL3-2B > zero-shot GPT-4o on all four attributes [2-1].
- **MapYourCity** — `arXiv:2502.13818` (ESA Φ-lab 2024). Street+VHR+Sentinel-2 building-epoch benchmark
  [3-0].
- **Sun et al.**, *Cities* 2022 (`S0264275122002268`). DenseNet121 building-epoch; **Amsterdam→Stockholm
  81%→24%** cross-region collapse, fine-tune recovers 57→72% [2-1].
- **Zero-shot annotation-free building attributes** — `arXiv:2312.12479` (WACV 2024), code
  `BuildingInfoSys/zeroshot_attribute_extraction` [3-0].

Plant community / ecology:
- **Habitat classification from ground-level imagery** — `arXiv:2507.04017` (*Ecological Informatics*
  `S1574954126001573`). 18 UK habitats, top-3 91%, MCC 0.66, beats experts [3-0].
- **PlantCLEF 2025** — `arXiv:2509.17602`, imageclef.org/PlantCLEF2025, HAL INRAE `hal-05319328`.
  Single-label→multi-label quadrat assemblage; provided pretrained ViTs [3-0].
- **Pl@ntBERT** — *Nature Plants* 2025 (`s41477-025-02105-7`), code `cesar-leblanc/plantbert`.
  Species-list→EUNIS habitat ~92%, no imagery [3-0].
- **GeoLifeCLEF/GeoPlant** — `arXiv:2408.13928` (NeurIPS 2024 D&B), `github.com/plantnet/GeoPlant`.
  Assemblage from satellite+tabular only, **no ground photos** [3-0].
- **Perspective-filter domain-gap bridge** — street-tree mapping study (ScienceDirect
  `S2667393226000086`): CLIP perspective prompt filters iNat 3.6M→59,132 to match GSV geometry [fetch
  pass, not re-verified — validate in Stage 1].

Grounding into frozen patch tokens:
- **Grounded-SAM** — `arXiv:2401.14159` (IDEA). Grounding DINO + SAM, 48.7 mAP SegInW [3-0].
- **ProxyCLIP** — `arXiv:2408.04883` (ECCV 2024). Training-free mechanism confirmed [3-0]; its specific
  mIoU gain figure was **refuted [0-3] — do not quote**. CLIP-specific.
- **SC-CLIP** — `arXiv:2411.15869`. Training-free patch calibration [3-0]; CLIP-specific, **untested on
  our backbones**.
- **PatchSAE** — `arXiv:2412.05276` (ICLR 2025). **saev** — `arXiv:2502.06755` (OSU NLP), causal
  patch-level edits, no retrain. **DINOv2 32k-atom convex-hull SAE** — `arXiv:2510.08638`. All [3-0].

**Honest open gaps (research found NO surviving evidence):** the true macro→*distant*-street-scene
vegetation gap (the novel/risky core of §4); Ellenberg-value/functional-type prediction from imagery;
Swiss/Alpine vernacular specifically; nuisance/source-invariance on frozen features (only our own
gradient-reversal precedent); multi-task heads with heavy missing labels. These are the parts we are
contributing, and why the §4 gate is mandatory.

---

## 9. Status / changelog

- **2026-07-19** — Spec opened. Research pass complete (deep-research harness: 5 angles, 25 sources, 24
  verified findings / 1 refuted). User confirmed: (a) **habitat/ecological-character** framing for
  plants (not species-identity); (b) write this spec + build. Build started: code-mapping of the
  current `bidirectional_model/` package underway; Stages 0/1/5 (no heavy GPU) are the immediate work;
  Stages 2–4, 6–7 gated on explicit go behind the running v2 extraction. Summary/changelog companion
  docs will be created as stages land.
- **2026-07-19 (later) — Stage 5 DONE.** Two default-off character heads added to the structured
  sphere: `veg_char_block_head` / `arch_char_block_head` (reuse `model.SphereBlockHead`) read the SAME
  veg/arch block slices as the v1 `veg_block`/`arch_block` heads but predict NEW patch-pooled
  `veg_char` / `arch_char` targets (masked-Huber via `loss.texture_loss`; folded into the
  `UncertaintyWeighter` when enabled) — the veg/arch blocks are now multi-task (v1 subspace coords +
  v2 character), v1 comparison preserved. Wired through model.py/loss.py/data.py/train.py; new aux
  targets load from `SUBSPACE_V2_DIR` (env; default `graph_pipeline/outputs/subspaces_v2/`) and raise a
  clear error until Stage 2/3 builds them. New CLI: `--veg-char-head --veg-char-weight
  --veg-char-target` (+ arch), requiring `--structured-sphere`. Default-off / weight-0 **byte-identical**
  (state_dict keys unchanged). New smoke test `tests/test_v2_char_heads_smoke.py` (byte-identical,
  reads-only-its-slice, loss-terms-finite+grads). Full suite **138 passed**. Target dims
  (`veg_char_target=8`, `arch_char_target=16`) are PLACEHOLDERS — Stage 3 sets them from the real
  habitat/character taxonomy. No training run (no GPU); canonical + model-of-record + website untouched.
