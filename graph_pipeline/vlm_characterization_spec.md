# Spec: Generative-VLM characterization of the shared landscape structure

**Status: BUILT + CPU-tested 2026-06-09 (Mechanism A running live; Mechanism B armed).** Done & tested:
`build_archetype_samples.py` (principled N=100/cap-150, location-dedup,
dominance-isolation — isolation median 1.00), `extract_archetype_images.py`
(tar-sourced, wired to the samples, coverage report), `caption_archetypes.py`
(fixed-protocol 518 crop verified identical across resolutions; stage A
image-caption + stage Σ synthesis/contrastive complete; **stage B patch grounding
IMPLEMENTED** — `stage_b_patch.py`: cross-backbone patch tokens + last-block attention via the
SDPA/xformers→eager SURGERY ×3, 4-signal saliency (axis / A=attention consensus / B=full-subspace
energy / C=blend) + set-algebra, tagged regions; CPU core self-tested, GPU extraction written and
armed as the `stage-b` unit (`_run_stage_b.sh`, gated after the image-level VLM);
`caption_archetypes.stage_b` captions the regions), `make_axis_atlas.py` saves `axis_projectors.npz`
(per-backbone `W@V` + the full whitened `W[d,128]` for signal B). RUN STATE (2026-06-09):
archetype image extraction is DONE (10,039 jpgs cached, 99.3%); captioning is the FINAL
phase of the strict-sequential `finish-all` driver (`graph_pipeline/_finish_all_sequential.sh`),
in env **`vlm_gemma4`** — a clone of `baukultur_vpr` with `transformers` upgraded to **5.10.2**
(Gemma-4-E4B's `model_type: gemma4` needs transformers ≥5.5; baukultur_vpr's 5.3.0 cannot load
it → the 2026-06-09 crash-loop; the clone keeps the cu128 nightly torch untouched). Two
independent-lab VLMs — Qwen3.5-9B + Gemma-4-E4B (weights cached), **one model resident at a
time** (the `_free` fix drops `vlm.model` directly, not just a local ref → never 34 GB), behind
a GPU smoke gate that tests BOTH models.
Implements the
*generative-first* phase of future_work.md WS3c. The contrastive concept-scoring
phase (SigLIP-2 + a Raimund-Rodewald-defined term list) is a SEPARATE, deferred
spec — high-priority external dependency, see future_work WS3c.

## Goal
Open-vocabulary, content-grounded semantic characterization of the *shared*
landscape structure — **axes, modes, and communities together** — via a
generative VLM, at **image and patch level**. No fixed term list (terms emerge
from the captions). Independent of LABES (location-derived) and of DINOv3/JEPA
(no language) → a genuine third modality for triangulation, and the answer to
"what do the unnamed axes 11-16 (ρ≤0.13 vs all covariates) actually show".

## Anti-circularity contract
The VLM only **characterizes** already-derived structure; it never **defines**
it. Axes/modes/communities come from the unsupervised cross-model basis, the
certified gap instrument, and Leiden — all fixed upstream. Captions are an
interpretation layer, never an input to the geometry.

## Inputs (all already on disk — no recompute)
- **Axes:** `outputs/axis_atlas/axes.json` → per axis, `extreme_high` /
  `extreme_low` (24 `global_index_7b` each + LV95). The contrastive unit is the
  pole *pair*.
- **Modes:** per backbone `outputs*/clusterability_report_manifoldnull.json` →
  `mode_roots_pooled_top50` (`global_index` of density-peak cores).
- **Communities:** `outputs/persistence_atlas/atlas.parquet` (the 36 persistent)
  + `cluster_signatures_summary.parquet` `medoid_global_index`; per-community a
  seeded member sample (≤24) for aggregation.
All `global_index` are 7b-frame; for vjepa2/vith modes translate through
`cross_variant_alignment.parquet` (confident rows) before fetching pixels.

## Prerequisite — pixels: read from the EXISTING WebDataset tars (NOT scraping)
The source images already exist on local drives as the WebDataset `.tar` shards
the whole pipeline was built from — re-scraping Mapillary would be slower,
rate-limited, token-dependent, and **not guaranteed to return the same pixels**
(Mapillary mutates/removes images). The tars are authoritative and offline.

**Deterministic resolver (no network):** `global_index` → (manifest)
`image_id = {source}_{file_number}_{row:06d}` + `row_index_in_file` → shard
`dataset-unified-{file_number}.tar`, sample index `{row}`. The `.pt` embedding
shard number IS the `.tar` shard number (the extractor read each tar in order
and wrote the matching `.pt`), and `row_index_in_file` is the within-shard
sample index. Each sample holds `img1.jpg` + `img2.jpg` + `meta.json`; the
extractor embeds BOTH views (`model(imgs) → [2B,4096]`, place-recognition pairs
= two views of one location), so a `global_index` maps to a specific view with
its pair-mate showing the same place. **Verify on first mount** (not a blocker):
match a few known `global_index` LV95 coords against the sample `meta.json`
coords (the cross-variant-alignment criterion) to pin the collate img1/img2 row
ordering empirically; thereafter the mapping is fixed.

**Bounded set:** ~16 axes×48 + 3×50 modes + ~116 communities×(medoid+sample) ≈
**a few thousand images** spanning some shards across the drives. Step 0 =
`extract_archetype_images.py`: dedup the `global_index` union across all three
families → resolve to (shard, sample) → open only the needed tars, pull just
those members (+ pair-mate + meta.json) → cache `outputs/archetype_images/
<global_index>.jpg` (+ `_pair.jpg`). CPU/IO only, skip-existing.

**Logistics (the real dependency — needs the user):** the shards are spread
across ~5 external drives (seen in the extractors):
`/media/jubooz/External_2/finished_shards`, `/media/jubooz/DISK_1/shards`,
`/media/jubooz/DISK_1/landscape_signatures/baukultur_vpr/data/finished_shards`,
`/media/jubooz/External_1/Shards`, `/media/jubooz/EXTERNAL_3`. The resolver lists
exactly which shard numbers are needed; the user mounts the drive(s) holding
them. A shard→drive index (one-time `find … -name 'dataset-unified-*.tar'`
across mounted drives) makes the fetch drive-aware and resumable.

## Resolution reality (decides the patch design) — HETEROGENEOUS sources
Model input was **518² center-crop** (resize-shortest-edge→518 then center-crop,
`TARGET_SIZE=518`). DINOv3 ViT-7B/16 → ~**32×32 ≈ 1024 patches of ~16 px**
(V-JEPA2 patch-16@384 → 24×24). A single patch is a 16 px tile — **semantically
empty for a VLM**; never caption isolated patches.
The tars hold the **originals, but both resolution AND quality vary per image —
NOT predictable from source.** The dataset is a union (Apple Look Around cubemap
faces, cropped Google Streetview + Bing panos, Mapillary dashcam frames), and
**source is a poor proxy for quality**: some dashcam footage is excellent
(sharp, 4K), some high-res panos are motion-blurred / sun-flared / compression-
mushed. **Never infer usability from the source label or from resolution alone.**
Instead measure each image's ACTUAL detail at extract time — record stored (W,H)
AND a sharpness metric (variance-of-Laplacian / gradient energy, which catches
blur+flare+compression that pixels-count misses) — so a sharp 300 px region
ranks above a blurred 900 px one (the correct ordering). The extractor opens
every image anyway → this distribution comes for free. All characterization
stays INSIDE the 518 center-square the model saw (captioning unseen panorama
regions = misattribution).

## Models — TWO independent labs (robustness, not redundancy)
A caption is an instrument reading; one VLM can be systematically wrong (its
training-data biases, describing style, hallucination habits). So caption with
**≥2 models from different labs/training pipelines** and report a per-archetype
**cross-model agreement** — the same triangulation as DINOv3-vs-V-JEPA2: where
the labs concur a name is robust, where they diverge it is model-dependent and
distrusted. Default pair, chosen to MAXIMIZE independence of failure modes — independence
judged at BOTH the lab AND the LLM-backbone level (**web-verified 2026-06; the
VLM field turns over ~monthly — RE-CHECK MODELS{} before any run; pin to current
checkpoints, my training-cutoff picks were 1-2 generations stale**):
- **Qwen3.5-9B** (Alibaba, LLM=Qwen3.5): Qwen went natively multimodal (in
  transformers 2026-02-09) — the current Qwen vision model, supersedes the
  dedicated Qwen3-VL line; single-GPU (~9B).
- **Gemma-4-E4B-it** (Google, LLM=Gemma4): Apr-2026, Apache-2, multimodal — the
  most-current option and a maximally independent lab (Google vs Alibaba).
  `E4B` is the small single-GPU size; `gemma-4-26B-A4B-it` (MoE, 4B active) is
  the higher-quality option if VRAM allows.
- **Molmo2-O-7B** (AI2, LLM=**OLMo**): strongly recommended as a THIRD for
  reproducibility — Molmo2 is fully-open-*data* + SOTA grounding, and -O runs on
  AI2's own OLMo (backbone-independent). (NB Molmo2-8B is built ON Qwen → shares
  backbone, weaker check.)
- Registered alternatives: **Qwen3-VL-8B** (prev-gen dedicated VL — its
  purpose-built grounding may beat the natively-mm models for the patch work;
  validate at run time), **InternVL3.5-8B-HF** (Shanghai AI Lab, tiebreaker).
All expose the HF-standard `AutoModelForImageTextToText` → one version-robust
adapter; verify vs installed transformers (gemma4 needs ≥5.5; `vlm_gemma4` ships 5.10.2). **Final model
choice is a RUN-TIME decision** (validate 2-3 candidates on a handful of
archetype crops first — the run is gated on extraction + GPU anyway).
Each is held fixed across all axes/modes/communities (the WS3c "one instrument"
rule, now applied per model). Weights are **openly licensed and auto-fetched**
by `from_pretrained` (no HF token) — Qwen3.5-9B + Gemma-4-E4B already cached, so the GPU
window is spent captioning, not downloading. **Env = `vlm_gemma4`** (clone of `baukultur_vpr`
with `transformers` 5.10.2 — gemma4 needs ≥5.5 — the cu128 nightly torch untouched; kept out
of baukultur_vpr so the pipeline's 5.3.0 pin is undisturbed); per-family adapters in
`caption_archetypes.py` (verify call signatures against the installed transformers version —
remote-code APIs drift).

## Mechanism A — image-level captioning (per exemplar)
The VLM over each exemplar's **518² center-crop (the model's actual input** — for
fidelity) with ONE fixed prompt protocol held identical across all
axes/modes/communities: a detailed compositional landscape description (land
cover, built form, terrain, vegetation, water, infrastructure, openness,
condition). Store raw caption per `global_index`; also caption the pair-mate
face. Open vocabulary — no candidate list.

## Mechanism B — patch-level grounding (which regions drive it), CROSS-BACKBONE
**Design constraint (2026-06-09, user): patch saliency MUST be representation-general,
not DINOv3-specific.** The whole result is that the structure survives DINOv3 → V-JEPA2;
picking patches from raw DINOv3 attention would ground the patch story in exactly what we
spent the project ruling out (what DINO *looks at*) instead of what the *landscape* shares.
So every selector is cross-backbone by construction, and we **measure** attention's
backbone-specificity rather than assume it away. Requires patch tokens — and, for the
attention signals, attention maps — from ALL THREE backbones (7B, ViT-H, V-JEPA2) over the
~10k archetypes (bounded; archetypes only, not 7.2M), each resampled to a common patch grid
first (DINOv3 /16@518 ≈ 32×32 vs V-JEPA2 /16@384 ≈ 24×24). An axis is a direction in the
shared pooled space and the pooled embedding ≈ mean of patch tokens, so the axis vector
applies per patch.

**Four cross-backbone patch-saliency signals, per exemplar:**
- **Axis-driven** — project each backbone's patch tokens through `axis_projectors.npz`
  (saved by `make_axis_atlas.py`) → per-patch scores on the 16 **named, cross-model** axes
  (shared by construction; interpretable: "this region drives *openness*"). Modes/communities
  (no single direction) → score patches by alignment to the mode/cluster centroid.
- **A — literal attention rollout**, per backbone, **consensus'd across all three** (kept
  where all three agree) — the naïve-saliency arm.
- **B — shared-subspace energy** — per-patch magnitude along the cross-backbone-aligned
  directions (the `s07l` shared geometry) — the purely representation-general arm.
- **C — blend** — attention **gated by** shared energy (A masked/scaled by B): attention-
  shaped, but only where the shared structure agrees. **C is the signal trusted for selection.**

**The comparison is itself a finding (set algebra, per axis + per group):** A∩B = robustly
salient (highest confidence); **A∖B = the candidate DINO-specific artifacts**, now a
quantified set — report `|A∖B|/|A|` as the *measured* backbone-specificity of attention (the
very risk the constraint guards against); B∖A = shared structure attention misses
(diffuse/textural regions DINO's `[CLS]` ignores). **Honest caveat:** A is the weakest arm
across the family gap — V-JEPA2 (JEPA, latent-prediction) does not concentrate attention
semantically like DINO's `[CLS]`, so consensus-A is noisier — so A's role is the contrast that
*exposes* B, not to drive selection alone. This is the `s07e` co-association logic, one level
down at the patch.

**Salient regions, tagged (never an isolated 16 px tile — semantically empty for a VLM):**
threshold each signal → connected-component **salient regions**; take the **union** of
{axis, A, B, C}, and **tag** every region with which selectors fired + its cross-backbone
agreement. Label regions with BOTH independent-lab VLMs (`REGION_PROMPT`, the directed
red-box crop), **one model resident at a time** (19 GB Qwen + 15 GB Gemma > 32 GB ⇒ never
both; `_free` must drop `vlm.model`, not merely a local ref). Aggregate region labels across
the SET → the shared *parts/elements* that define the group ("vineyard terraces", "chalet
roofs", "lakeshore edge"), **weighted by per-region agreement**, cross-validated across the
two labs — the patch-level analogue of the Mechanism-A group synthesis. **Build AFTER the
image-level pilot** (captions + group synthesis + agreement) confirms the loop end-to-end.
**FIX THE PROTOCOL, NOT THE PIXELS — consistency across resolutions is the
primary constraint, above per-image fidelity.** The method is aggregate +
   contrastive (+pole vs −pole over sets); if handling varied with
   source/resolution and the poles differ in source mix (they do — imaging
   modality correlates with geography), the contrast would partly measure the
   CAMERA, not the landscape (the coverage-vs-landscape confound at the naming
   layer). So ONE identical operation for every archetype regardless of source:
   the **518 model-input crop with the salient region boxed** (directed
   attention, full-scene context) — every image (4K dashcam, blurry pano, Apple
   cubemap) goes through the exact same transform, which also characterizes
   precisely what the model saw (fidelity, not compromise).
   - The measured detail score (native px + variance-of-Laplacian/gradient
     energy) is an **AUDITED COVARIATE, never a handling switch**: use it only to
     test whether an axis's characterization correlates with source/resolution
     (if so → distrust that name as a possible camera artifact), exactly as the
     nuisance fields are controlled elsewhere.
   - Realized input quality still varies (can't un-blur a frame; dumbing the
     sharp ones down would be pure loss) — that variation is the data's intrinsic
     property, surfaced + audited, NOT introduced by us; only OUR-choice
     variation is the confound we eliminate.
   - High-res originals are NOT wasted: a SEPARATE, clearly-labeled
     **illustrative track** (galleries / webapp / human inspection) shows every
     pixel of the good images but is NON-COMPARATIVE → it cannot touch the
     aggregate that produces names.
Output per pole/mode/community: "the regions that define it show {…}", with the
heatmap + boxed-518 crops + the measured detail covariate (for the confound
audit) cached for the dossier. Image-level captioning (Mechanism A) uses the
same fixed protocol and carries every archetype regardless.

## Aggregation (the unit of characterization is the SET, never one image)
Per axis-pole / mode / community: synthesize the N exemplar captions into a
characterization with a text-only LLM pass (same model family, text mode) under
a fixed summarization prompt: "the recurring landscape content across these N
descriptions, and what distinguishes this set." For axes, also the **contrastive
synthesis** (+ pole vs − pole) so coarse common-mode (sky/road/scene-gist)
cancels and only the axis-discriminating content remains. Report a coarse
**nameability flag** (do the captions converge or scatter?) — the qualitative
analogue of the deferred quantitative nameability score; a scattering set marks
a sub-linguistic axis to be read primarily through WS3b once Rodewald's terms
land.

## Outputs (extend the existing atlases, current-state)
`outputs/vlm_characterization/`: `characterization.json` (per
axis/mode/community: exemplar captions, patch-region captions, synthesized
characterization, contrastive synthesis for axes, nameability flag) +
`characterization.md` (dossiers, side-by-side with the axis/persistence atlas
rows) + cached crops. The axis dossiers gain a `vlm:` line next to the
correlate tables — captions and LABES correlates read together, neither alone.

## Engineering contract
CPU/network for the fetch; GPU only for A+B (bounded exemplar set — minutes-to-
an-hour on one card, NOT extraction-scale). Runs in `vlm_gemma4` (clone of baukultur_vpr +
transformers 5.10.2, kept out of baukultur_vpr to avoid the dep conflict). Checkpointed
(cached captions/crops skip). MUST schedule around the
user's concurrent GPU work — confirm a window before launching. No re-clustering,
no change to any verdict, no fixed vocabulary (that's the deferred Rodewald
phase).

## What this spec does NOT do
No concept scoring, no contrastive concept-distribution, no external-variable
probing (all deferred to the Rodewald-vocabulary phase / WS3b); no causal
ablation (WS3d); no captioning at 7.2M scale; no use of captions to define or
move the axes.
