# v2 region SAEs — pre-registration (v0.1, 2026-09-02)

**Status: REGISTERED 2026-09-02 19:20 (user answered §9 Q1–Q4; decisions recorded there). The
battery (§7) runs BEFORE any real-data use; forced amendments land as dated edits BEFORE first
use.** Registration 2 of the patch downstream chain (`v2/patch_stream_prereg.md` §7.2).
Requires `PATCH_STREAM_CERTIFIED.marker`; independent of registration 1 (axes) — the two are
parallel readings of the same tokens (axes = shared directions with a discovered count; atoms =
a sparse dictionary with a chosen size, "a dial, not a discovery").

## 1. Object
The region-level **atom inventory**: a sparse dictionary over ViT-L aligned 8×8 region tokens,
each atom a candidate *element* (a thing or texture that occupies part of an image), with
per-atom statistics, geography, position badge, seed stability, links to the CLS (scene) atoms
by image co-firing, and a three-backbone check at 4×4 through the Layer-A tokens. Atoms are
NUMBERED here; names come only from measured caption terms and DINO.txt patch terms through
registration 3 (Ø prompts).

## 2. Inputs
- **Fit rows:** all 64 regions of the registered 200,000-frame fit sample (12.8M rows, 1024-d,
  the `gather` memmap of registration 1: `region_axes/gather/fit8_aligned.npy`, frame-major).
  Dedup/exclusion are already inside the fit-sample rule. Held-out **5 km-block eval split**
  (`sae_fitpath.spatial_split` convention) for every reconstruction/probe number.
- **Scoring rows:** ALL 16,576,564 × 64 regions from the int8 stream.
- **4×4 three-backbone check:** the Layer-A sidecars (7B / AIM / V-JEPA2, 256-d projected,
  every row) + ViT-L pooled 4×4.
- Raw tokens are NOT cell-centered for SAEs: position becomes atoms, badged `layout` (§5).

## 3. Instrument (the registered CLS-SAE recipe, `interrogation/sae.py` + `sae_fitpath.py`)
TopK SAE, untied, unit-norm decoder, MSE, Matryoshka prefix losses (m ∈ {512, 2048, dict}),
AuxK dead-latent resampling; block-shuffled mmap streaming with checkpoints/resume (GPU 0 is
the display GPU). **Grid** (per §9 Q1/Q2): dict ∈ {16384, 32768}, k ∈ {32, 64}, seeds {0, 1, 2};
primary = 32768 / 64 (user decisions Q1/Q2: k matched to the CLS SAEs; matched DICT SIZE with
the CLS SAEs, the registered convention — the match target is the shared corpus, not the model
width). Expansion is quoted (32× on 1024-d).
Same recipe at 4×4 on the four views (ViT-L pooled 1024-d; Layer-A 256-d ×3), dict 16384,
k 32, seeds {0, 1, 2} — the check arm.

## 4. Scoring + per-atom panel (`score` stage, corpus-wide)
CSR top-k codes for all 1.06B region rows (int32 index + fp16 value at k = 64 ⇒ ~272 GB on an
SSD root via `pick_root`; user decision Q4: full top-64 codes), plus per atom: frequency, mean/max activation, dead flag
(freq < 1e-6), **position panel** (one-way R² of activation on cell index → `layout` badge at
≥ 0.5), **nuisance panel** (source / image_type / UGC / month correlations → `nuisance_suspect`
badge, never deleted), **geography** (activation mass per 5 km block; concentration = Gini of
block means; per-canton lift), **frame-level roll-up** (per image: max over cells → the
"element present" signal; number of cells firing → extent).

## 5. Links and checks (reported; disagreements are findings)
- **Region ↔ CLS atom linking (image co-firing):** the registered activation-space matcher
  (`sae_match`: standardized correlations, mutual-best tier + sparse LAP, 5 km-block-shuffle
  null with BH-FDR, seed-stability prerequisite, T1/T2/T3 tiers) applied to
  (region-atom frame-max activation) × (CLS-atom activation) on the shared corpus. A region
  atom linked to a scene atom = "element that occurs in scene type"; an unlinked region atom =
  element content invisible at frame level (the atlas's reason to exist).
- **Three-backbone check at 4×4:** ViT-L region codes max-pooled 2×2 → 4×4 vs the Layer-A
  SAEs of 7B / AIM / V-JEPA2, the same matcher; per region atom a T1/T2/T3 tier with the
  one-directional-AIM annotation; **7B ↔ V-JEPA2 is the cross-family requirement**. Region
  atoms carry their tier; none are filtered.
- **Seed stability:** 3 seeds; an atom is `stable` iff mutual-best matched across all seed
  pairs (matcher prerequisite); unstable atoms are badged, not dropped.
- **Axes ↔ atoms:** per atom, its decoder direction's cosine profile over the registration-1
  region axes (which axes an element loads on); per axis, its top atoms.
- **Nesting:** Matryoshka prefix at m = 512 / 2048 vs the full dictionary — coarse→fine
  consistency (absorption rate), as for the CLS SAEs.

## 6. Outputs (`graph_pipeline/outputs_v2_vitl/region_sae/<config>/`)
checkpoints · `atoms.parquet` (per-atom panel + badges + tiers + links) · CSR codes (SSD root,
symlinked) · match reports · `REGION_SAE_DONE.marker` (code-sha + input-marker pinned). Every
consumer refuses without the marker.

## 7. Certification (battery BEFORE real data; marker-gated)
The existing `sae_match` battery (Zipf dictionary + nuisance tail, parent/child absorption,
two orthogonal views with private features, independent negative control, frequency-power
curve) certifies fit + matcher and is re-run as is. Region-specific arms added:
(a) **nested planted features** — frame-level features shared by all cells of a frame + cell-
level features + a planted position feature; recovery of both levels, the layout badge fires
exactly on the position feature; (b) **co-firing link recovery** — planted region atoms that are
children of planted scene atoms are linked at T1 by the frame-max matcher, unrelated atoms
are not (FDR held); (c) **2×2 max-pool link** — planted 8×8 features survive the pool to 4×4
and match the planted 4×4 features. Marker
`outputs_synthetic/region_sae_battery/REGION_SAE_BATTERY_CERTIFIED.marker`.

## 8. Cost and ordering
Fit: 12.8M × 1024 rows, dict 32768 — ~¼ of a CLS-SAE step at equal batch; the 12 fits of the
8×8 grid ≈ 1 GPU-day; the 4×4 check arm (256-d) is cheap. Scoring: 1.1 TB streamed once,
GPU matmul, ~2–4 h. Storage ~272 GB codes (+ ~70 GB for the 4×4 arm). One GPU job at a time,
gated queue, `ManagedOOMPreference=avoid`. Runs after `PATCH_STREAM_CERTIFIED.marker`;
registration 3 consumes both this and registration 1.

## 9. Decisions (user, 2026-09-02 19:20)
- **Q1 sparsity k → same as the CLS SAEs** (k = 64 primary, 32 companion): matched sparsity keeps
  the region↔CLS matching statistics comparable.
- **Q2 dictionary size → matched dict size** 32768 primary, 16384 companion (32× / 16× on
  1024-d), the registered CLS convention.
- **Q3 4×4 three-backbone check arm → FIT** the three Layer-A SAEs (every region atom gets a
  cross-backbone tier; 7B ↔ V-JEPA2 the cross-family requirement).
- **Q4 codes storage → FULL** top-64 codes for all 1.06B regions (~272 GB, SSD root).

## Amendment 1 (2026-09-02 19:40, pre-first-use, implementation-forced)
Region tokens are persisted UN-normalized (the stream contract); the certified CLS-SAE recipe
(`fit_streaming`: b_dec init, lr, thresholds, dead-latent rules) assumes L2-normed rows. Every
region row is therefore **L2-normalized before fitting and scoring** (the CLS contract, and the
bridge's own patch normalization — similarity comparisons are norm-invariant). The token norm
is carried as a per-region scalar in the score stage (it is the DINO "objectness"/confidence
signal and stays available to the panel). The region fits run through the certified
`fit_streaming` trainer verbatim by serving the region memmap through the `iio.load_rows`
interface for the duration of the call (explicit swap; `interrogation/*` is not edited).

## Amendment 2 (2026-09-02 20:45, pre-first-use, implementation-forced)
The matcher's **OT arm is not computed for the region links** (seed pairs, region↔CLS, 4×4
three-backbone): it is registered as reported-not-gated (`design_sae_crossmodel.md` §8c
Amendment 4) and its float64 couplings on the 32k × 32k live blocks are ~8.6 GB per temporary
(the dry-run link stage was killed at that step). The T1/T2 tiers, the block-shuffle null and the
significance routes are untouched (`s36_region_sae.no_ot_arm`).

## 10. Language
"Region atoms are entries of a sparse dictionary of chosen size over region tokens; each is a
candidate element, numbered, badged, tiered. Names are measured terms, attached downstream."
Never "the SAE discovered N elements".

### Amendment 3 — fit budget (2026-09-06 17:40, user ruling "Refit 20 epochs and re-score", DECISIONS 2026-09-06)

The registered grid was fitted at the streaming trainer's default budget (2 epochs, 2,916 steps, batch 8,192); atom-level seed reproducibility came out ~14× below the CLS SAEs fitted at 45k–181k steps (RESULTS §8b). The primary 8×8 config (32768 / 64) is refitted at **20 epochs (~29k steps)** for seeds 0, 1, 2 (config directories tagged `_e20`, `S36_TAG=e20`), the corpus codes are re-scored from the tagged seed-0 fit (replacing the 2-epoch codes on DISK_1, which are deleted before the re-score for space), and panel / link / the term scoring (reg. 3) and the ViT-L regional test (s39) re-run on the new codes. The 4×4 Layer-A check arm keeps its 2-epoch fits (its purpose is the cross-backbone check, not the atom inventory). The 2-epoch 8×8 numbers are voided once the 20-epoch results replace them; the comparison (FVU, dead fraction, seed-cos and co-firing stability at 2 vs 20 epochs) is reported once as a fit-budget sensitivity.

### Amendment 4 — fit budget 40 epochs (2026-09-09, user ruling "Extend to 40 epochs")

The 2/5/10/20-epoch curve (RESULTS §8b) is monotone and still rising at 20 epochs, so the budget is extended: the primary 8×8 config (32768 / 64) is fitted at **40 epochs (~58,300 steps)** for seeds 0, 1, 2 (`S36_TAG=e40`), the seed-cosine diagnostic extends the curve to a fifth point, and the new seed-0 fit carries the deliverables — corpus codes re-scored to EXTERNAL_3, panel, link, the co-firing consensus set, and reg. 3 (channels A + B + agreement) re-run on them. The e20 artefacts stay on disk until the e40 chain completes and are then superseded in RESULTS (not annotated in place); the 4×4 Layer-A check arms keep their registered 2-epoch fits. Cost accepted with the ruling: ≈ 11 GPU h of fits + ≈ 6 h re-score + ≈ 6 h link + ≈ 2 h reg. 3.

### Amendment 5 — fit to convergence (2026-09-15 15:13 ruling "worth the trouble ... until improvement actually more or less ceases"; revised 15:35 after the user's "why can't you just train the patch SAE until it converges": the budget is a stopping rule, not an epoch count)

The trainer runs a constant learning rate after a 400-step warm-up, checkpoints with step and epoch, and draws each epoch's data order from (seed + 1009 × epoch), so a fit resumed from its checkpoint is identical to an uninterrupted one. The three e40 seeds therefore CONTINUE from their checkpoints (copied under the tag `conv`) in increments of 10 epochs; after each increment the held-out FVU (5-km block hold-out, unchanged) is recorded as a curve point. **Stopping rule per seed:** stop when the FVU improvement over the last 10 epochs is below 0.0005 (a quarter of the 20 → 40 rate of 0.002 per 10 epochs), or at 200 epochs. When all three seeds have stopped, the chain runs on the converged seed-0 fit exactly as under Amendment 4 (seed-cosine diagnostic, corpus codes re-scored, panel, link, co-firing consensus set, reg. 3, the ViT-L regional arm and its naming); three-seed-stable atoms and consensus atoms are REPORTED at the converged point (they cannot stop the fit, since they need all three seeds). The e40 artefacts stay on disk until the converged chain completes and are then superseded in RESULTS (not annotated in place; empty drives first, no space-driven deletion). Cost: ≈ 1.75 GPU h per 10-epoch increment per seed; the chain ≈ 6 h re-score + ≈ 6 h link + ≈ 2 h reg. 3 + ≈ 10 h CPU ViT-L arm. The 4×4 Layer-A check arms keep their registered 2-epoch fits.
