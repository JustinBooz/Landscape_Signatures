> **FROZEN v1 RECORD** (moved to `v1/` on 2026-09-02). This is the v1 finding, valid until v2 validates; it is NOT a live document. Live state: [`v2/README.md`](../v2/README.md).

# Texture texture channel (`v_texture`) + within-band acceptance test — design

Status: **2026-06-24, design.** Parent: `texture_architecture_signatures_spec.md` §3.2 ·
sub-task docs: `texture_grounding_summary.md` / `texture_grounding_changelog.md` ·
pre-registration: `config/texture_channel_prereg.yaml`.

## Why this exists (the result that forces it)

The within-elevation-band probe (`graph_pipeline/outputs/flora_arch_gate/within_band_report.md`,
2026-06-24) showed the **whole-scene** image embedding carries essentially **no** texture signal
once elevation is held constant: axis_1 R² 0.60→~0, axis_2 0.23→~0, only a ~0.05 sliver on axis_3.
So a `TextureHead` on whole-scene `z_img` would predict the composition by recognizing
**elevation/scene-type** (skyline, snow, rock, built form), not by reading texture — the exact
"cheating on elevation" the project must avoid. A **texture-specific** channel is therefore
**necessary, not optional**, and it must be *proven* to read texture before any training.

## Goal & contract

`v_texture` = a per-frame, **image-intrinsic** descriptor computed **only from the texture pixels**
of a street frame, such that it predicts the local texture composition **within elevation bands**
(reads texture, not scenery). Leakage contract unchanged: `v_texture` is visual-only; the GBIF
composition / LABES / geodata are **targets**, never inputs. We constrain the *input pathway*; we do
**not** shrink the target — the geography-correlated part of texture stays in the signature (per
[[feedback_texture_is_core_signature]]). The point is *how* the model arrives at texture (texture
pixels), not removing geography from *what* texture is.

## `v_texture` extraction — two variants

### Variant S — segment → crop → re-embed  (STRICT; recommended for the acceptance test)
1. **Texture segmentation** of each frame (street-scene segmenter; see options) → texture mask,
   connected regions, and `texture_fraction` (mask area / frame area).
2. **Crop** the dominant texture region(s) (area-weighted top-k) and **re-embed each crop with the
   SAME DINOv3-7B @518 + ImageNet-norm pipeline used for the teacher** (`texture_encoder.embed`) →
   CLS 4096; area-weighted pool → `v_texture` (+ `texture_fraction` scalar).
3. **Why strict:** the model literally only sees texture pixels → it *cannot* use skyline /
   mountains / buildings as an elevation shortcut. Bonus: a texture crop is closer to the close-up
   teacher domain, narrowing the macro↔street gap.
- Cost: 1 seg forward + k crop-embeds per frame (GPU). Fine for a ~100k sample; optimize for 7.2M later.

### Variant P — patch-token pooling  (CHEAP; for production scale if S passes)
1. One DINOv3-7B forward per frame → patch tokens (reuse Stage-B patch infra).
2. Select texture patches (seg mask down-sampled to the patch grid, or a texture patch probe).
3. Area-weighted pool texture patch tokens → `v_texture`; `texture_fraction` = texture/total patches.
- Caveat: patch tokens have a **global receptive field**, so residual scene leakage is possible — the
  acceptance test's **non-texture control** (below) catches this empirically.

**Decision:** run the acceptance test on **Variant S** (decisive: if even strictly-isolated texture
crops can't beat ~0 within-band, the approach is cleanly falsified). If S passes, build production with
P (or S) over the full 7.2M.

## Texture localization options (nothing suitable on disk today)
| option | pro | con |
|---|---|---|
| **Mapillary Vistas segmenter** (SegFormer/Mask2Former) — *recommended* | street-native (built for this exact imagery), clean `texture`/`terrain` classes | new model fetch + env (`--no-deps`) |
| Cityscapes segmenter | street-native, well-supported | coarser (single `texture` + `terrain`) |
| DINOv3 patch + texture linear probe | DINOv3-native, no new heavy dep; reuses Stage-B; label patches via existing VLM region captions (tree/foliage/grass) | need to build/validate the probe; patch-grid coarse |
| Excess-green (ExG) from RGB | trivial, no model | crude, biased (dry/autumn texture, shadows) — fallback only |

## The within-band acceptance test (the go/no-go)

Reuse the **audited** `bidirectional_model/eval_texture_within_band.py` (spatial-block CV + 5 km buffer +
elevation banding), swapping the descriptor via its `--descriptor` mode. Run four descriptors on the
**same** frames/folds:
1. `v_texture` (texture crops) — the candidate;
2. **whole-scene `z_img`** — the baseline (already ~0 within band);
3. **non-texture control** (crop/pool the non-texture regions: road/building/sky) — must be ~0;
4. elevation-only — the control that confirms banding works.

### Pre-registered success criterion (frozen BEFORE running — `config/texture_channel_prereg.yaml`)
On the clean mid-bands (400–1500 m, n ≥ 8k/band), pooled across bands, `v_texture` **PASSES** iff **all**:
- within-band R²(`v_texture`) ≥ **0.10** on **≥ 2** composition axes; **and**
- within-band R²(`v_texture`) − R²(whole-scene `z_img`) ≥ **0.07** (it beats the scene baseline); **and**
- block-bootstrap **p < 0.05** for that gap; **and**
- the **non-texture control** is **not** significant (R² < 0.05) — proving the signal is
  texture-specific, not residual scene.

**If `v_texture` fails:** street-level imagery does not carry within-elevation texture signal at the
composition grain — **stop; do not train the grounding head**; report honestly. (This is a real
possible outcome and an acceptable scientific result, not a failure to engineer around.)

## Staging (test-gated, single retrain)
- **A. Design + test harness** (this doc + prereg + `--descriptor` mode) — *CPU, done/in progress.*
- **B. Build `v_texture` + non-texture control on a stratified SAMPLE** (~100k texture-covered frames spanning
  bands). *GPU; needs user OK; segmenter decision.*
- **C. Acceptance test** vs the pre-registered criterion. *CPU.* → go/no-go.
- **D. Only if PASS:** `v_texture` for all 7.2M + `TextureGroundingHead` + **one** retrain (with
  `TextureHead`). Re-run the within-band probe on the trained joint sphere as the final check.

## Dependencies / open decisions (need a steer)
1. **Segmenter:** Mapillary Vistas (rec) vs Cityscapes vs DINOv3-probe.
2. **Variant S (strict crop) vs P (patch-pool)** for the test — rec **S**.
3. **Teacher prototype redesign** (medoid / multi-prototype vs current L2-mean) — *pending your review
   of the teacher photos*; **not** needed for the acceptance test (the test regresses the composition on
   `v_texture` directly), only for the production grounding head.
4. **GPU OK** for stage B (sample extraction).

## Relationship to the heads already built
- `TextureHead` (whole-scene `z_img` → composition) is **built** but, per the within-band result,
  largely learns elevation. Keep it as the geography-correlated decomposition target, but it is **not**
  the visible-texture mechanism.
- `TextureGroundingHead` (this channel) is the visible-texture mechanism and is **gated by the acceptance
  test above** — it is only worth training if `v_texture` passes.
