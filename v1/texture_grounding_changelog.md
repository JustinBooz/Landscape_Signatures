> **FROZEN v1 RECORD** (moved to `v1/` on 2026-09-02). This is the v1 finding, valid until v2 validates; it is NOT a live document. Live state: [`v2/README.md`](../v2/README.md).

# Texture Grounding — Change Log

Dated record of concrete changes for the texture-grounding sub-task (summary:
`texture_grounding_summary.md`). Newest at the bottom. Each entry: what changed (files),
why, result.

---

## 2026-06-19 — Reframe, gate, field

**Reframe of the whole effort** → `texture_architecture_signatures_spec.md` (new): make texture +
architecture *deliberate* signature components ("establish + decompose," not "inject"); one λ-knob
deliberate-typology mechanism; canonical emergent clustering untouched.

**Recoverability gate designed + pre-registered**
- `config/texture_arch_gate_preregistration.yaml` (new): per axis × backbone regime test; conservative
  spatial-CV (20 km blocks / 5-fold / 5 km buffer, swept 10/20/40) justified by Moran's I = 0.935;
  skill_ratio regime thresholds.

**Texture field built (the location-derived target)**
- `graph_pipeline/floristic_field.py` (new): GBIF records → 1 km cells → site×pattern Hellinger → PCA
  6 axes. CPU, checkpoint-driven. Outputs `outputs/floristic/{floristic_field,floristic_enriched}.parquet`
  + `field_qc.txt`.
- Run: 230,998 records / 3,445 pattern pass the attribute filter (year ≥ 2010, ≤ 1 km unc, Plantae/CH);
  the **built field** (after the ≥5-records & ≥3-pattern cell filter) is **208,545 records / 3,374
  pattern** across **9,028** 1 km cells — the QC file + parquet correctly report 3,374 (the headline
  "3,445" was the pre-cell-filter count; corrected 2026-06-24 audit). **Validated (recomputed from raw):**
  axis_1 = alpine↔lowland gradient (Rhododendron/Silene acaulis vs Hedera/Bellis), corr(axis_1,
  elevation)=+0.75 (frame-level; +0.81 cell-level), Moran's I=0.935, EVR ~2%/axis (cum ~6% over 6 axes),
  frame coverage 28.5% (2,056,432/7,215,142). **Caveat:** axis_1 (the only ~2%-EVR axis) is ~66%
  elevation-explained — a real biological gradient but largely geography-redundant (see 2026-06-24 audit).
- Gotcha encoded: occurrence.txt column-scramble (parse by content-verified indices; re-verified).

**Gate harness built + run**
- `bidirectional_model/eval_texture_arch_gate.py` (new): read-only, CPU-only, kNN-in-z_img vs
  kNN-in-coords on held-out spatial blocks; texture stringent bar (vs geo+NDVI+elevation); block
  bootstrap; per-backbone.
- Bug fixed: `is_duplicate_coord` is all-True → dedup via `drop_duplicates` on LV95 coords
  (→ `reference_is_duplicate_coord_all_true`).
- Bug fixed: texture-stringent NaN (kNN with 0 valid neighbours after buffering) → mask non-finite,
  fair image comparison on the same subset.
- **Verdict** (`outputs/flora_arch_gate/gate_report.md`): architecture-via-GWR not recoverable beyond
  geography (category/class ≈ geo; year R² ≈ 0.08); texture strongly recoverable (axes 1–3 R² 0.16–0.62),
  stringent residual small (axes 5–6 ≈ 0.05).

**Headroom probe**
- `bidirectional_model/eval_texture_residual_headroom.py` (new): MLP vs ridge on raw axes →
  **no nonlinear headroom** (linear ridge ≥ MLP everywhere). First version was flawed (residualized with
  an out-of-block-extrapolating GBM → injected noise); corrected to MLP-vs-ridge on raw axes.

**User correction → reframe of texture's role** (`feedback_texture_is_core_signature`): the
"beyond-topography residual" lens was the wrong question. Texture is a **required core** signature
component; composition↔culture↔geography correlation is the point. Approach set to a **full-composition
`TextureHead`** aux target + the L3 visible-texture teacher; residual-only head dropped.

---

## 2026-06-20 — L3 teacher decided; image source profiled

- Decision (user): pursue the **L3 teacher** (GBIF reference-photo appearance teacher), using on-disk VLMs
  for the sibling architecture re-gate (no Rodewald term list yet → interim vocab
  `config/architecture_interim_vocabulary.yaml`).
- `multimedia.txt` profiled: 411,999 media (correctly ordered, unlike occurrence.txt); usable photo
  hosts iNat 253k / Pl@ntNet 66k / Observation 41k / Flickr 5k; ~46k herbarium scans excluded.
- `scripts/archive_ingestion/download_flora_teacher_images.py` (new): cap-per-pattern, host-filtered,
  iNat-resized, resumable, with a `--plan` mode. **Plan (cap 40):** 71,749 images / 3,436 pattern /
  ~18–36 GB.

---

## 2026-06-22 — Teacher pipeline launched; TextureHead end-to-end

**Teacher pipeline (mechanism B, data side)**
- T1 download launched (background, resumable) → `outputs/flora/teacher/images/` (~46% at snapshot).
- `bidirectional_model/texture_encoder.py` (new): T2 embed teacher images with DINOv3-7B (reuses
  `extract_7b_embeddings` 518-crop) → `teacher_embeddings.npy` + labels; T3 prototypes (adaptive
  pattern→group L2-mean) → `prototypes.npy` + index.
- `bidirectional_model/_run_texture_teacher_pipeline.sh` (new): strict-sequential driver, gates
  T1-done → GPU/historic-clear → T2 → T3, health-checked.
- Ops lesson (`reference_long_jobs_need_systemd_run`): foreground `setsid/nohup/&` and bare
  `run_in_background` bash get killed (exit 144); the driver now runs as a **systemd `--user`** unit
  (`texture-teacher-drv`) with an absolute conda path. Download stays alive via its own detachment.

**`TextureHead` (mechanism A) — end-to-end, validated**
- `model.py`: `TextureHead` class + `JointModel(texture_head=…)` + `JointForward.texture_pred`
  (reads `z_img` only).
- `loss.py`: `texture_loss` (masked Huber) + `JointLossConfig.texture_weight` +
  `JointLossOutput.texture` + forward wiring.
- `__init__.py`: exports `TextureHead`, `texture_loss`.
- `data.py`: texture as a **vector aux target** — `TEXTURE_PATH`, `TEXTURE_AXES` (axis_1..6),
  `load_aux_targets` branch, `__init__` vector-mask (row valid iff all axes present), vector branches in
  `__getitem__`/`collate_fn`, `AUX_TARGET_NAMES += "texture"`. (Hot-path `fetch_batch` handled
  `(n,k)` already.)
- `train.py`: `--texture-head --texture-weight` → `TrainConfig` (`use_texture_head`,
  `texture_weight`, `texture_axes=6`, `texture_hidden=256`) → `required_aux_targets()` +
  `build_model` + `JointLossConfig` + `loss/texture` logging + CLI validation.
- `tests/test_texture_head_smoke.py` (new): head contract, loss direction/skips, plug-in, end-to-end
  grads, **weight-0 byte-identical**, vector-collate. **Full suite 83 + texture 6 pass.**

**Decision (user):** hold the GPU retrain; train **once** with both texture heads after T4 +
`TextureGroundingHead` are built.

**Later (download finished) — teacher download complete + embed dedup fix.** T1 finished:
**71,749/71,749** images (all ok), `teacher_manifest.parquet` written; the systemd driver auto-advanced
to T2 on the freed GPU. **Bug caught:** the downloader's manifest merge joined on `gbifID` (non-unique →
many-to-many cartesian), bloating the manifest ~2× so T2 was embedding **138,171** items (each image of a
k-image record k times) → wasted GPU + multi-image-record-biased prototypes. **Fixed:**
`texture_encoder._load_list` now `drop_duplicates("path")` (recovers 71,749 unique from the bloated manifest);
root cause fixed in the downloader (join status on `path`, not `gbifID`). T2 **restarted clean** (faster
than finishing the bloated run). Docs summary table updated. (Dedup confirmed: restarted T2 total =
71,749, not 138,171.)

**Paused (user request).** T2 stopped at 14,400/71,749 — `systemctl --user stop texture-teacher-drv`;
GPU freed. At pause time `texture_encoder embed` saved only on completion, so that 14.4 k progress was
discarded (no checkpoint files were left on disk).

**T2 made resumable (user: "make sure everything is resumable").** Added crash-safe **chunked
checkpointing** to `texture_encoder.py embed` so a pause/kill resumes from the last checkpoint instead of
restarting from 0:
- `OUT_EMB/OUT_LAB` promoted to module constants; new checkpoint trio `CK_EMB` (a `(n,4096)` fp16
  **memmap** written in place), `CK_DONE` (`(n,)` int8 mask: 0 pending / 1 ok / 2 broken), `CK_ORDER`
  (the exact ordered `path` list = identity fingerprint). `CKPT_EVERY=10` batches.
- `_ckpt_init_or_resume(df)` resumes **only** when the on-disk `path` order matches the current image
  set exactly (any re-download/cap change → clean restart); `_ckpt_save_done` writes atomically
  (tmp + `os.replace`); `_ckpt_finalize` writes the dense ok-rows-only outputs and **deletes the
  checkpoint** (its absence + outputs present = the "complete?" flag, replacing the old brittle
  `len(lab)==len(df)` check).
- `embed()` now: skips if complete; else loads `done`, builds a DataLoader over **pending rows only**,
  flushes memmap + saves `done` every `CKPT_EVERY` batches, and installs a **SIGTERM/SIGINT handler**
  (so `systemctl stop` / Ctrl-C flush the checkpoint before exiting). Worst-case loss on a kill ≈ 10
  batches (~480 imgs, ~1 min), not the whole run.
- `tests/test_texture_encoder_resume.py` (new, CPU-only, no GPU/model): fresh→partial→resume preserves
  embeddings + pending set; order/length mismatch starts fresh; finalize keeps ok rows only and clears
  the checkpoint; atomic save leaves no `.tmp`. **5 pass** (+ texture-head smoke 6 still pass; module
  byte-compiles).

The driver (`_run_texture_teacher_pipeline.sh`) was already artifact-gated/idempotent, so **re-running it
is the resume** — T2 now picks up where it left off; T3 is skip/overwrite-idempotent. Resume command
(**absolute** script path — `systemd-run --user` runs in $HOME, so a relative path fails; verified
2026-06-24 audit): `systemctl --user reset-failed texture-teacher-drv; systemd-run --user
--unit=texture-teacher-drv -p ManagedOOMPreference=avoid bash
/home/jubooz/landscape_signatures/bidirectional_model/_run_texture_teacher_pipeline.sh`.

---

## 2026-06-24 — Multi-agent audit (resumability hardening + methodology/code verification)

**A. Resumability hardening** (4-agent adversarial audit of the checkpointing). Fixes to
`texture_encoder.py`: (1) forked DataLoader workers inherited the SIGTERM/SIGINT handler and could
overwrite `done` with a stale snapshot → **pid-guard in the handler + `worker_init_fn` resets workers to
SIG_DFL**; (2) shared tmp filename could collide → **PID-unique tmp + fsync** before atomic rename; (3)
a transiently-broken image was marked `done==2` and never retried → **`pending = done != 1`** retries
broken on resume + broken paths logged to `teacher_broken.txt`; (4) shape-mismatch `del E` (handle
leak); (5) handler **moved before the model load** + **exits 128+signum** (not 0) so an interrupt is
never mistaken for success; driver distinguishes paused (130/143) from failed. Added a **device seam**
(`FLORA_EMBED_ALLOW_CPU`) so the loop is CPU-testable. `tests/test_texture_encoder_resume.py` now drives
`embed()` **end-to-end on CPU** with a fake DINOv3 (interrupt→resume processes only the remainder;
per-row slotting verified) — **9 pass** (full bidir suite **93 pass**).

**B. Methodology + code-vs-claims verification** (4 agents recomputed headline numbers from the raw GBIF
archive / parquets / memmap). **Code is faithful** — field stats (corr 0.754, Moran 0.935, EVR 2%,
coverage 28.5%, scrambled-GBIF indices), gate (real spatial-block CV + 5 km buffer excluding 14.7% of
train pts, image=raw-4096 z_img only, axis_1 R²=0.60 reproduced, dedup/NaN fixes real), TextureHead
(z_img-only traced, masked Huber correct, positionally global_index-aligned, weight-0 byte-identical),
teacher (71,749 imgs, transform bit-identical to extract_7b, prototype math correct) all VERIFIED.
**Corrections applied:** pattern/record counts were pre-cell-filter (3,374/208,545 built, not
3,445/230,998); `load_aux_targets` now **asserts global_index ordering** (was length-check only — latent
misalignment risk); TextureHead docstring no longer implies the gate proved *visible-texture* signal.
**Key methodological limitation (now documented, not hidden):** axis_1 (the only ~2%-EVR axis) is ~66%
elevation-explained — **elevation alone predicts axis_1 (R²=0.67) better than the image embedding
(0.60)**, and the gate's stringent control shows the image LOSES to geo+NDVI+elevation on axes 1–4
with only a ~0.05 beyond-topography residual (no nonlinear headroom). So the gate licenses texture as a
*decomposition* target; it does **not** establish that the *visible texture in street frames* adds
texture info beyond topography. **Teacher (pre-run) design risks flagged:** close-up-photo→street-scene
**domain gap**, L2-mean-of-multimodal-CLS **prototype validity**, GBIF "what-people-photograph"
**sampling bias** — all unaddressed; surfaced before T2/T3 run so they can be designed in. See
[[project-dataset-expansion]].

---

## 2026-06-24 — Within-elevation-band probe + texture-channel design

**Within-band probe (the "is it cheating on elevation?" test)** — `bidirectional_model/eval_texture_within_band.py`
(new; reuses the audited gate machinery: spatial-block CV + 5 km buffer + coord dedup, kNN-in-z_img).
Tests whether whole-scene `z_img` predicts the composition WITHIN narrow elevation bands (elevation
~constant ⇒ can't be the shortcut). **Result (7b, n≈9–14k/clean band → `outputs/flora_arch_gate/within_band_report.md`):**
axis_1 R² **0.60 → ~0**, axis_2 **0.23 → ~0**, only a ~0.05 sliver on axis_3; axes 5–6 ~0. So the
whole-scene texture "recovery" is **~entirely elevation/scene-type** — as set up, a head on `z_img` would
cheat on elevation. Independently agrees with the gate's stringent control (~0.05 residual) via a
different method (banding vs partialling). Caveat: read absolute `r2_img`, not skill (the coords baseline
goes negative within band → inflates skill). User directive: the model must read texture composition
from *texture pixels*, not elevation.

**Texture-channel design** (user chose to design the channel + its acceptance test):
- `texture_channel_design.md` (new): `v_texture` = a per-frame descriptor from **texture
  pixels only** — Variant S (segment→crop→re-embed with the teacher's DINOv3-7B @518, strict no-cheat +
  domain-aligned) for the test; Variant P (patch-token pooling) for production scale. Texture
  localization options (Mapillary-Vistas segmenter rec; Cityscapes; DINOv3 patch-probe; ExG fallback) —
  nothing suitable on disk today.
- `config/texture_channel_prereg.yaml` (new): **frozen acceptance criterion** — on clean mid-bands
  (400–1500 m), `v_texture` PASSES iff within-band R² ≥ 0.10 on ≥2 axes AND beats whole-scene z_img by
  ≥0.07 (bootstrap p<0.05) AND a **non-texture control** stays <0.05. On fail ⇒ STOP, don't train the
  head (street imagery lacks within-elevation texture signal — a valid negative result).
- Acceptance-test harness: `eval_texture_within_band.py` got a `--descriptor`/`--descriptor-gi`/`--tag`
  mode (probe any per-frame descriptor with a global_index alignment guard). **Validated** (CPU):
  `scripts/one_off/check_within_band_descriptor.py` — gather reproduces `load_emb` exactly, guard raises
  on missing rows, end-to-end reproduces the z_img path. So when `v_texture` exists the test is one command.

Staging: A design+harness (done) → **B build v_texture on a ~100k sample (GPU; needs OK + segmenter choice)**
→ C acceptance test (CPU, pre-registered) → D only-if-pass: full v_texture + `TextureGroundingHead` + one
retrain. Teacher prototype redesign still pending the user's review of the teacher photos (not needed for
the acceptance test, which regresses the composition on `v_texture` directly).

---

### 2026-06-24 (later) — v_texture extractor built (decisions locked)
User locked: **Mapillary-Vistas segmenter, strict crop-and-re-embed (Variant S), GPU run AFTER the
recolorization steps.** `bidirectional_model/extract_vtexture.py` (new): texture-covered sample → resolve
source JPEG from .tar shards (the corrected `embedding_file`→tar + `sample_key` + `image_type` path,
reused from `extract_archetype_images`) → Mask2Former `facebook/mask2former-swin-large-mapillary-vistas-semantic`
texture mask → **texture crop (non-texture pixels grayed) re-embedded with the teacher's DINOv3-7B @518** = `v_texture`;
**scene-with-texture-grayed** = `non_texture` control; + `texture_fraction`. Resumable + crash-safe (multi-array
memmap checkpoint, pid-guarded signal flush, atomic done — same audited pattern as texture_encoder).
`--plan` (CPU) validated; outputs feed `eval_texture_within_band --descriptor`.
**Drive-mount constraint (surfaced):** source JPEGs are on external .tar drives; only **External_1**
mounted now ⇒ **19.4% reachable** (103,654 texture frames). 3 of 5 clean mid-bands fall below the prereg's
8k min ⇒ **mount the other shard drives before the real run** (extractor is skip-existing/resumable, so
it can also accrue as drives mount). **GPU run held for after recolorization.**

---

### 2026-07-02 — extractor + head review; v_texture crop-quality hardening (pre-run)
Reviewed the full texture-grounding pipeline (field → gate → within-band probe → `extract_vtexture` →
acceptance test → `TextureHead`). Shape sound; gate + probe rigorous. Fixed three `extract_vtexture`
issues that would have quietly weakened the acceptance test it feeds, **before** the deferred GPU run:
1. **In-bbox density gate** (`--min-bbox-frac`, default 0.15): a sparse texture bbox re-embedded as a
   mostly-gray degenerate vector. Now `_crops` rejects crops whose bbox is <15% texture; a
   `bbox-sparse-rej` counter is logged so the smoke run can calibrate the threshold.
2. **Pad-to-square before the 518 resize** (`_pad_square`): an elongated texture bbox lost its long axis
   to `CenterCrop`. Padding first makes the crop lossless while keeping the teacher's Resize+CenterCrop
   form (no-op on a square) ⇒ prototype comparability preserved.
3. **`--terrain` now default-ON** (`--no-terrain` to opt out): Swiss texture composition is
   grassland-heavy and the GBIF target is herb/grass-dominated, so meadow/low-texture pixels must count.
Also: `non_texture` control now embeds only the kept (`done==1`) frames (was every frame), and a no-op
`.rename` was removed. Compiles clean; `--plan` CPU path logically unchanged. **Still open (logged,
not blocking the run):** `TextureHead` loss = unstandardized MSE dominated by the elevation-proxy
axis_1 (Huber `delta=1.0` is a no-op at these axis scales) + unused effort weighting + no per-axis
Moran's I retention; and the field's "effort correction" is only a min-records filter (700× effort
skew unused). These get folded into the T5 combined retrain.

---

## Pending (next entries will go here)
- **After recolorization (GPU free) + more drives mounted:** `extract_vtexture --smoke` (validate seg+embed)
  → full run → `eval_texture_within_band --descriptor … --tag vtexture` vs `config/texture_channel_prereg.yaml`.
- T2/T3 completion (teacher prototypes) — paused; needed only for the production grounding head, not the test.
- If acceptance test passes: full `v_texture` + `TextureGroundingHead` + single combined retrain.
- (Sibling) architecture re-gate with the on-disk VLM + interim vocab.
