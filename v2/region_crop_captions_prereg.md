# Region-crop captions — source 3 of element naming (pre-registration)

REGISTERED 2026-09-15 16:00 (pipeline session), before any crop is captioned. User rulings 2026-09-15: "we need a way
to name and validate the elements"; "ok, build source 3". Instruments: `graph_pipeline/s37c_region_crop_select.py`
(selection, crops), `graph_pipeline/s37c_region_crop_terms.py` (statistic; battery PASS 2026-09-15 15:55 before first
real-data use — the run refuses without it), driver `scripts/one_off/_run_region_crop_captions.sh`.

## 1. Why

The ViT-L region dictionary (RESULTS §8b) has a reproducible core of element atoms, but no certified names. Whole-image
captions cannot name a region (channel A: 14 of 32,685 atoms, all *sky*, even on 125,936 captioned frames — an element is
one sixty-fourth of a photograph). The DINO.txt text-aligned ranking (channel B, source 2) names by similarity to a fixed
vocabulary within one model family; Amendment 3 of the term-scoring pre-registration validates it by split-half
reproducibility. Source 3 is the independent witness: the prompt-free captioners describe small crops centred on the
regions where an atom fires, so the words belong to the element, come from a different model family, and can contain
terms the fixed vocabulary lacks.

## 2. What is captioned

- **Target atoms:** the reproducible core of the 40-epoch dictionary `lattice8_vitl_m32768_k64_s0_e40` — atoms with
  `consensus_mutual_best` or `seed_stable` in `atoms.parquet` (2,070 ∪ 1,114). When the converged dictionary
  (region SAE Amendment 5) lands, the instrument re-runs on its core as a dated amendment; nothing here is re-fitted.
- **Crops per atom:** the atom's top fit-sample regions by activation (the same 200,000-frame × 64-region fit sample
  the dictionary and channel B use), **at most 2 per capture sequence** (source | day | camera make and model; frames
  without a day at frame level — the s44 key), **N = 100**. Atoms with fewer than 30 regions after the cap are
  captioned with what exists and reported as underpowered. Frames flagged `is_zero_vector` / `is_low_norm` are
  excluded. A region drawn for several atoms is captioned once and records every atom it serves.
- **Control set:** 5,000 regions drawn uniformly at random from the fit sample (random frame × random cell). This is
  the crop-level reference: the words that any small crop of a Swiss street photograph attracts (surface, texture,
  "close-up") are measured here, not assumed.
- **Crop geometry:** exactly the patch stream's (`extract_vitl_patch_stream`): shorter side resized to 518 px
  (bicubic), centre 518 × 518 square, 8 × 8 lattice of 64.75-px regions. The crop is the **3 × 3 region window
  centred on the region** (194 × 194 px inside the square, smaller at the border), JPEG quality 95. The window gives
  the captioner the region's immediate context; the region itself is the centre ninth.
- **Frame identity:** the full frames are extracted with the sanctioned resolver (`s30_extract_images`,
  `corpus_tars.open_tar`) and pass the registered identity check (200 frames re-embedded through the 7B; PASS bar
  median ≥ 0.98 and min ≥ 0.90) before any crop is captioned; 200 crops are re-derived from their frames and must be
  byte-identical (`crop_check.json`).
- **Captioners:** the two prompt-free families already certified for the campaign, **molmo2** and **gemma4**, under
  the Ø (empty-instruction) elicitation, unchanged engines and decode configs (`_run_targeted_captions.sh`); the
  certified A5 term extractor builds the terms cache. No prompt, no vocabulary, no instruction is added.

## 3. Statistic (`s37c_region_crop_terms.py`)

Per family and for their union; the vocabulary is the set of extracted terms present in ≥ 20 crops of the store
(crop-level, deterministic order, sha-stamped). Per target atom:

- **ON** = the atom's crops; **OFF** = the control crops; P = crop × term presence.
- **z** = the certified Fightin'-Words log-odds z (`pole_terms.fw_z`, algebra unchanged) with the Dirichlet mass
  **a0 = n_ON** apportioned by crop frequency. Channel A's fixed mass of 1,000 is not used: with ON sets of 100 crops it
  shrinks every ON count toward the prior (a planted 30 % vs 2 % term reached z 2.5, under the family-wise bar —
  caught by the battery 2026-09-15).
- **Null** = maxT over terms under 200 permutations of the ON/OFF labels over crops → per-term family-wise p per
  atom; **validated names = p ≤ 0.05 and z > 0**, ranked by z. Capture structure is handled in the design (the
  sequence cap) and reported as a badge (top capture-sequence share of the ON crops; `single_drive` when > 0.5), not by
  the null: the registered 5-km-block permutation is degenerate at 100 ON crops (blocks of unequal size are never
  swapped).
- **Reproducibility badge:** z on each capture-sequence half of the ON crops (each against OFF); a validated term is
  `reproduced` when it is top-10 by z in both halves.
- **Two-witness name:** a validated crop term equal to, containing, or contained in one of the atom's validated
  DINO.txt terms (channel B, Amendment 3). This is the certified name of an element; a source-3-only name is a
  validated caption name; a source-2-only name is a validated similarity name.

## 4. Battery (synthetic, PASS 2026-09-15 15:55)

2,000 crop terms with skewed base rates (mean ≈ 2 %), 5,000 control crops; 30 planted atoms (100 crops, 3 terms lifted
to 30 %): recovered 100 %, median 3 validated terms, 0 false terms; 30 null atoms (base rate): 0 % carry any name
(bar ≤ 5 %); 30 weak atoms (lift to 10 %): 90 % recovered — the power of N = 100 at a modest lift.

## 5. What is reported

Per atom: validated terms with z per family and union, reproduced flags, the capture badge, the source-2 terms and the
two-witness terms. Per store: atoms named per family, atoms with a two-witness name, atoms with a reproduced name,
underpowered and single-drive counts, the crop vocabulary size. Names are the measured terms verbatim; no term is
rewritten. RESULTS §8c gains a "source 3" block; the ViT-L regional naming (`s39h`) reads the two-witness set as its
certified name list.

## 5b. Sequencing against the converged dictionary (2026-09-15 16:05, user: "don't you need to wait for the converged sae to do this or make design decisions about it?")

The crop store is keyed by REGION (frame × cell), not by atom, and the converged dictionary (region SAE Amendment 5)
RESUMES from the 40-epoch checkpoints, so atom identities carry over and their top regions drift, not jump. Therefore:
(1) the preparation on the 40-epoch core (selection, frame extraction, crops) runs now on CPU and is not wasted —
every crop of a region the converged selection also draws is reused; (2) **the caption lanes run on the selection made
from the CONVERGED core** (a second `select` pass on the converged dictionary adds only the regions not yet in the
store; the control set is dictionary-independent and drawn once); (3) the statistic runs on the converged dictionary,
and the 40-epoch selection is reported only as the preparatory draw. If the converged fit is not available within a
week, the lanes run on the 40-epoch selection and the converged core gets an incremental top-up as a dated amendment.
Source 2 (Amendment 3 validation) is CPU-cheap and simply re-runs on the converged codes.

## 6. Cost and storage

≈ 2,100 atoms × ≤ 100 crops + 5,000 control ≈ 210,000 crops (exact counts in `select_report.json`), two families;
at the fd_atoms rate (240,819 frames, two families, two cards, ≈ 2 days) ≈ 2 days of both cards. Store on DISK_1
(`/media/jubooz/DISK_1/v2_caption_stores/region_crops`, symlinked at `v2_data/caption_campaign/targeted/region_crops`):
≈ 22 GB of full frames (deleted after the identity check and the crops are verified, if space is needed) + ≈ 3 GB of
crops. Queued behind the caption lane running now; the queue owner (local-axes session) schedules the GPU stages.

## 7. What this does not claim

No name is a category: a validated term says the captioners use that word for these crops more often than for random
crops, reproducibly. Terms the captioners never use for small crops cannot appear. Atoms whose content needs more than
a 194-px window (distant relief, sky gradients) will be under-named; that is reported, not corrected.
