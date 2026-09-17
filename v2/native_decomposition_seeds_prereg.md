# Native-decomposition seeds — segmentation seeds from ViT-L 33×33 activations (pre-registration)

REGISTERED 2026-09-17 13:10 (pipeline session) as **Amendment 1 to `v2/activation_seeded_segmentation_prereg.md`**
(basis: the 33×33 decomposition of the converged 8×8 codes instead of 8×8 regions; segmenter: SAM 3 in point/box
mode instead of SAM 2; staged scale). Chosen by a three-design panel with three independent judges (unanimous;
material in `v2/review_2026-09-17/seed_design_panel.md`). User rulings 2026-09-17: "it should not be the strongest
activation only, but all of the meaningful activations"; "the 33×33 activations across the entire corpus"; "I do not
have 18 TB of space" → seeds and compact maps only; "a full SAM pass over the entire corpus is probably not feasible" →
staged samples; "register the derivation of the seeds. maybe it is best used as a refinement of the current dictionary
work"; "1, 2, 3" (13:00) → this registration.

## 1. Why, and what "refinement" means here

The converged region dictionary defines the element atoms on 8×8 pooled tokens. This lane does not fit a new
dictionary and adds no atom. It gives every atom a **native-resolution support** (where, within its firing regions, it
fires at 16-px scale), turns that support into **object instances** (seeds, then SAM 3 masks), captions the masked
objects so the words belong to the object, and derives **scene structure** (instances, sizes, adjacency, vertical
order, per-lineage object composition). Atoms, codes, identities and the naming rules stay what they are.

**Limitation, stated up front:** native maps exist only inside regions that are already at or above the atom's bar in
the stored 8×8 code. 16-px structure that never lifts a region over its bar is not recovered. This is a refinement of
*where the atoms fire*, not a finer inventory. Whether a finer inventory is needed is measured by the orphan-energy
trigger in §7 and decided later, never assumed.

## 2. Sequencing (binding)

Stage 1 splits in two (clarified 2026-09-17 14:40, user: "don't the caption backfills on the converged dictionaries
need to finish first?"): the CHEAP certification stages 0–3 (batteries, τ, the one-hour fit-sample native pass, gates
G1–G4) run as soon as the REGION dictionary carries its three COOLED markers (`v2/sae_fit_to_convergence_prereg.md`
Amendment 1, F18-fixed trainer); the GPU-heavy SAM stages 4–6 and the segment caption lanes run only after the
square-crop caption lanes on the CONVERGED core have closed with their statistic (`v2/region_crop_captions_prereg.md`;
re-selected on the converged core, marker `conv_selection.marker`) — the caption backfill keeps the cards, and the
square crops stay the baseline the segment captions are compared to. The scene (7B) dictionary and its own caption
backfill are not inputs of this lane.
Stage 2 (the corpus pass) is registered now and **launched only on the user's word** after the fit-sample
certification, the SAM 3 pilot report and the §7 trigger are on file. **The corpus native pass happens once**: its
per-shard product list (§5) is frozen before launch and extensible only by a dated amendment, so that any later
consumer (a native dictionary encode, if ever ruled) joins the same sweep — never a second 55-hour pass.

## 3. The derivation rule (all constants measured or inherited; none chosen)

1. **Inputs:** the cooled seed-0 dictionary parameters (W_enc, b_enc, b_dec; sha-pinned); the codes of record (fit
   codes for stage 1, the re-scored corpus codes for stage 2); the certified stream forward (tf32, 518 crop → 528
   bicubic → 33×33 aligned tokens x_p, 1024-d), imported from `extract_vitl_patch_stream` — the module is not edited;
   the registered pooling operator P (rows sum to 1).
2. **Firing set** of a frame: F = {(r, a): z_a(r) > 0 in the codes of record}. No atom fires at native resolution
   that does not fire in the stored 8×8 code.
3. **Atom bar:** τ_a = median of z_a over its firings in the cooled seed-0 fit codes (§3 of the parent registration).
   **Support S_a = the firing regions {r : z_a(r) > 0}** (pre-first-use amendment 2026-09-17 14:30: the battery showed that a
   region-level bar cuts objects at lattice lines where the pooled coefficient is diluted — arms 2–4 failed under it and
   pass under the token-level bar; the bar τ_a applies to tokens, step 6). Measured on the seed-1 cooled codes: τ median 0.0272, p10 0.0262,
   p90 0.0378; SAE threshold 0.0237; the median atom's bar sits ≈ 15 % above the threshold.
4. **Home region** of token p: r*(p) = argmax_r P[r, p] (33 and 8 are coprime; no ties).
5. **Contribution** (the identity): the certified encoder is affine before its nonlinearity and the region token is the
   area-weighted mean of native tokens, so for p with r*(p) ∈ M_a
   c_a(p) = ⟨x_p, e_a⟩ / ‖x_{r*(p)}‖ − ⟨b_dec, e_a⟩ + b_a, with e_a = W_enc[:, a], b_a = b_enc[a],
   x_r = Σ_p P[r, p] x_p (un-normalised, recomputed in-pass). By construction Σ_p P[r, p] c_a(p | r) equals the stored
   pre-activation exactly under the region's own norm. **Straddling tokens** (P puts mass in two regions) are stored
   under each region's own norm (exact) and seeded on the home value; the deviation is reported (gate G3). This
   fallback applies automatically; it is not a choice made after seeing the deviation.
6. **Meaningful tokens:** T_a = {p : r*(p) ∈ S_a and c_a(p) ≥ τ_a} — the atom's own bar, applied at token level.
7. **Components:** 8-connected components of T_a on the 33×33 grid (`scipy.ndimage.label`, structure ones(3,3));
   components may cross lattice lines. **Every component of ≥ 2 tokens is a seed** (singletons are counted per atom as
   `n_single`, not seeded); the min-size sensitivity {1, 2, 4, 9} is reported. Every qualifying component is seeded,
   never only the strongest.
8. **Seed record** (16 B): atom int16; bbox in token units 4 × uint8 (inclusive); positive point = contribution-weighted
   centroid in 518-px coordinates 2 × uint16 (px = (t + 0.5) × 16 × 518/528); n_tokens uint16; mass = Σ c_a(p) fp16;
   peak fp16; plus the s44 capture-sequence key per frame.
9. **Seed groups** (graft from the object-unit design): components of different atoms with token-set Jaccard ≥ 0.5 are
   merged into a proto-object; SAM 3 is prompted once per group; per-atom seeds are stored individually as the record;
   each mask carries its member atoms. Planning figure ≈ 700 seeds/frame over all atoms → ≈ 100 groups/frame.
10. **SAM 3 prompt:** point/box mode (Sam3TrackerModel), input_boxes = bbox scaled to 518-px, input_points = [centroid]
    label 1; **no text, no exemplar**; multimask on, SAM's highest predicted-IoU mask kept. Acceptance (a selection rule
    for captions and shape records; rejections counted and reported per atom): IoU(mask, component footprint) ≥ 0.2,
    area ≥ 0.5 × footprint and ≤ 0.75 × frame.
11. **Label map:** per token, top-1 atom by c_a(p) among the home region's firing atoms (int16, fp16) plus the token
    norm ‖x_p‖ fp16 (the DINO objectness scalar).
12. **Comparators (reported, never the basis):** the decoder-direction map ⟨x_p, w_a⟩ and the per-token-normalised
    encoder map. Measured on the cooled parameters: cos(e_a, w_a) median 0.960, 5th percentile 0.618 — for ≥ 5 % of
    atoms a decoder map would disagree with the atom's own firing; atoms with cos < 0.8 carry `enc_dec_divergent`.
13. **Sensitivities (reported, never used to choose):** τ_a × {0.75, 1.25}; min size {1, 2, 4, 9}.

## 4. Stages

| stage | what | GPU | CPU | notes |
|---|---|---|---|---|
| 0 | registration + battery (`s40_native_seeds.py battery`, `s40b_sam3_masks.py battery`) | 0.2 h | 1 h | module-sha-pinned marker; every real stage refuses without it, without `PATCH_STREAM_CERTIFIED.marker`, without the cooled dictionary's marker |
| 1 | atom bars τ_a (`s40_native_seeds.py tau`) | 0 | minutes | reads the cooled fit codes; refuses on sha mismatch |
| 2 | fit-sample native pass, 200,000 frames (`fit-sample`) | 1.1 h (5090) / 1.6 h (4090) | 8 workers × 1.2 h | JPEG bytes from the sample sidecars, no tar scan; writes contribution maps, seeds, label maps, identity stats; ≈ 28.5 GB on EXTERNAL_3 |
| 3 | certification on real data (`certify`): G1–G4 + characterisation | 0 | 2 h | second marker; nothing SAM or corpus without it |
| 4 | SAM 3 pilot, 2,000 frames, all seeds, all groups (`s40b pilot`) | 0.5 h planning | 0.2 h | measures frames/s and prompts/s; exemplar-mode instance-coherence measured here as a characterisation; `pilot_report.json` re-plans stages 5 and 9 before they run |
| 5 | stage-A selection + masks: per core atom ≤ 500 components by mass across ≥ 100 capture sequences, ≤ 2 per sequence, top 100 captioned; 5,000 control seeds | 5–8 h planning | 1 h | vlm_gemma4 holds one model at a time: serialised against the caption lanes through the gate |
| 6 | masked crops (`s40c_masked_crops.py`): tight bbox + 16-px pad, ImageNet-mean fill outside the mask, JPEG q95; the s37c store contract; 200 byte-exact re-derivations | 0 | 1 h | frames already extracted for the square-crop store are reused |
| 7 | caption lanes on masked crops (molmo2 + gemma4, Ø) → `s37c` + `s37d` unchanged → `s40d_segment_vs_square.py` | ≈ 48 h wall on both cards | 1 h | after the square-crop lanes close; the registered comparison per atom |
| — | **hard pause: the user's go** | | | after stages 3, 4 and the §7 trigger are on file |
| 8 | corpus native pass, 16,576,564 frames (`corpus`) | ≈ 55 h wall on both cards | 8–16 workers | the one heavy item; once; per-shard claims and resume as the extractor; a shard whose median pooled-vs-stream cos < 0.999 is refused and retried |
| 9 | scene sample: 100,000 frames stratified source × 5-km block (seed 1, disjoint from the fit sample), SAM on every group | 20–25 h planning (fallback 50k frames if the pilot rate is under half the plan) | 2 h | pixel masks, `scene_objects.parquet`, `scene_relations.parquet` |
| 10 | scene structure + atlas input (`s40e_scene_structure.py`) | 0 | 3 h | shape record per atom; atom × atom adjacency vs a within-frame component-shuffle null AND co-occurrence vs a sequence-within-5-km-block shuffle null; `lineage_object_composition.parquet` |
| 11 | on demand (`s40b frames --uids`) | | | atlas sheets, profile exemplars; same rule, same acceptance |
| 12 | optional, pending the user's ruling: text-verifier arm (`Sam3Model`, text = a validated two-witness term verbatim) | 2 h | | agreement statistic only; never a seed, a filter or a name |

Total ≈ 135–145 GPU-card-hours (110 corpus pass, 48 wall captions, 26–34 SAM) + ≈ 30 CPU core-hours.

## 5. Stored products (sizes; corpus figures are planning values, ±50 % until the pilot)

| product | per frame | corpus | where |
|---|---|---|---|
| `tau.parquet` (per atom: τ_a, quantiles, n_fire, shas) | — | 1 MB | `outputs_v2_vitl/native_seeds/` |
| fit-sample contribution maps (sparse fp16 per firing (region, atom) pair) + token norms | 140 KB | 28.5 GB (fit sample only) | EXTERNAL_3 `v2_native_seeds/fit/` |
| seeds (16 B per (frame, atom, component)) | ≈ 11 KB | ≈ 186 GB (124–280) | DISK_1 `v2_native_seeds/seeds/<stem>.seeds.npz` |
| label map: top-1 atom + value + token norm per token | ≈ 6.6 KB | ≈ 110 GB | EXTERNAL_3 `v2_native_seeds/labels33/` |
| per-shard identity stats `rows.json` | — | 50 MB | beside each shard; index in `native_index.json` |
| `atoms_native.parquet` (mean map, size histogram, compactness, extent, badges: diffuse, enc_dec_divergent, single_drive) | — | 80 MB | `outputs_v2_vitl/native_seeds/` |
| `atom_adjacency.npz` (core × all touching-component counts + nulls) | — | 0.6 GB | same |
| stage-A masks (RLE) + `masks.parquet` | — | 0.2 GB | DISK_1 `v2_native_seeds/masks_stageA/` |
| mask-pooled aligned vectors, int8, for accepted stage-A and scene-sample core masks (so a mask-level dictionary can be fitted later without a re-forward) | — | ≈ 1–20 GB | DISK_1 |
| scene-sample masks + objects + relations | 42 KB | ≈ 6 GB | DISK_1 `v2_native_seeds/scene_sample/` |
| masked-crop caption store (`region_segments/`, s37c contract) | 15 KB/crop | 3.5 GB | DISK_1 `v2_caption_stores/region_segments` |
| `lineage_object_composition.parquet` (instances per frame per atom over the 41 FD lineages) | — | 0.3 GB | `outputs_v2_vitl/native_seeds/` |

Native tokens are never stored (18 TB). Optional, only if DISK_1 holds it above the 40-GB floor: the fit sample's
33×33 aligned tokens int8 (223 GB, regenerable, deletable) written during stage 2, so a native-resolution dictionary
could later be fitted as a registered sensitivity without a second forward. It is not part of this lane and cannot
gate it.

## 6. Battery (synthetic known-answer arms, before first real-data use) and real-data gates

**Status 2026-09-17 14:28: `s40_native_seeds.py battery` PASS** (identity max relative error 1.3e-8; int8 round trip cos ≥ 0.99995;
planted objects: component recall 1.00, false components 0.0 per frame, token IoU median 1.00, centroid error 0.18 token,
bbox IoU 1.00, all K seeds on 100 % of multi-object frames; straddling blobs → one component 100 %; sub-region blobs
bbox ≤ 2× 100 %; label map top-1 on blob 98.3 %, on background 1.3 %; diffuse atom seeded and rejected 24/24; single-drive
badge; coordinates). The synthetic world uses a BatchTopK-style global threshold (mean 8 of 400 atoms per region); the
home-norm deviation on uncorrelated random tokens is CHARACTERISED (share ≤ 1e-2: 6.9 %) — its gate is G3 on real frames.
The SAM 3 interface arm (8) runs when a card is free; the store-contract arm (9) is in `s40c`.

1. **Decomposition identity:** random token grids + random SAE parameters → operator → pre-activations; the
   region-normalised contribution map area-pooled per region equals the pre-activation to relative error ≤ 1e-5
   (GATE); the home-norm variant deviates ≤ 1e-2 on ≥ 99 % of regions (GATE); pooled tokens rebuilt from
   int8-dequantised stream tokens reach cos ≥ 0.999 (GATE, the stream's own floor).
2. **Planted objects:** background atoms + K ∈ {1, 2, 3} blobs (4–120 tokens) carrying planted atom directions; the
   pooled 8×8 codes fire the planted atom on the blob regions; component recall ≥ 0.95, false components ≤ 0.05 per
   frame, token IoU median ≥ 0.7, centroid error ≤ 1 token, bbox IoU ≥ 0.7; multi-blob frames yield K seeds on ≥ 95 %
   ("all meaningful activations, not the strongest") (GATES).
3. **Lattice-crossing objects:** a blob straddling lattice lines yields exactly one component (GATE); the 8×8 rule's
   count reported for contrast.
4. **Sub-region objects:** 2–8-token blobs inside one region → seed bbox ≤ 2 × blob bbox (GATE: the resolution gain).
5. **Label map:** planted atom top-1 on ≥ 95 % of blob tokens, ≤ 5 % of background tokens (GATE).
6. **Diffuse atom:** a uniform field atom → one component > 0.75 of the frame → seeded, rejected by area, counted as
   `diffuse` (GATE on the count).
7. **Comparator behaviour:** planted encoder/decoder divergence → the decoder map mislabels, the primary map does not
   (CHARACTERISE).
8. **SAM interface (GPU):** rendered shapes on textured ground; masks IoU ≥ 0.9 on ≥ 95 % (GATE: coordinate scaling,
   box format, acceptance); a deliberately mis-scaled prompt (16 vs 15.7 px) must fail (negative control GATE).
9. **Store contract:** 200 masked crops re-derived byte-exact; the certified s37c and s37d batteries re-run unchanged
   on the segment-store layout (GATES).
10. **Capture badge:** a planted single-drive atom fires `single_drive`; planted stable vs unstable atoms separate in
    split-half shape reproducibility (GATE).
11. **Coordinate arm:** seed boxes vs the pooling operator's support on 200 real frames, byte-exact re-derivation;
    storage round-trip with reader refusal on sha mismatch (the F17 rule) (GATES).

Real-data gates on the fit sample (before any SAM or corpus work): **G1** in-pass pooled regions vs the int8 stream,
cos median ≥ 0.999 and min ≥ 0.995; **G2** in-pass pre-activations vs the fit codes of record, per-region firing-set
Jaccard median ≥ 0.98 (threshold flips counted); **G3** area-pooled home-normalised map vs stored pre-activation cos
≥ 0.999 per frame; **G4** meaningful regions with zero meaningful tokens ≤ 1 %. Characterised, never gated: comparator
agreement and the `enc_dec_divergent` badge; split-half (capture-sequence) reproducibility of component-size median and
native position map; τ and min-size sensitivities; SAM acceptance by atom class; the τ_a/threshold ratio distribution;
a per-atom τ-drift badge over the corpus pass; per-shard identity statistics.

## 7. What this measures for the dictionary work, and the registered trigger for a finer inventory

- Per atom: native support, compactness, `diffuse` outcome, shape record, instance counts, relations; masked-crop
  names with the s37c statistic, the s37d precision and the segment-vs-square comparison; a second source-2 witness =
  the DINO.txt channel-B ranking on each core atom's contribution-weighted native support (context removed), validated
  by the same split-half rule.
- **Trigger (pre-stated) for ever fitting a native-resolution dictionary:** in the stage-2 pass, native-encode the
  33×33 tokens through the cooled dictionary (a matmul; per-atom summaries stored) and report (a) per atom the Spearman
  of pooled native pre-activations vs the stored codes and (b) the **orphan energy**: the share of tokens with high
  DINO norm (top decile) whose home region has no meaningful atom, plus the planted miss rate on objects too small to
  lift a region over its bar (battery arm 4 extended). A native dictionary (the second panel design) goes to
  FUTURE_WORK with this trigger; the mask-level object dictionary (the third design) likewise, fitted later on the
  stored mask-pooled vectors without a re-forward. Neither is built in this lane.

## 8. What this does not claim

A mask is a region proposal, not a class; an element remains what the captions and the text-aligned ranking say,
reproducibly. Every label is an atom id or a measured term verbatim; every relation is reported against its null with
capture badges, never as a categorical scene grammar. Atoms whose meaningful activations never form a compact component
(sky, road surface, distant relief) yield large or rejected masks, stay described by their square crops, carry
`diffuse`, and are reported, not corrected.
