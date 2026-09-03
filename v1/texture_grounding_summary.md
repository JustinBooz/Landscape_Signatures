> **FROZEN v1 RECORD** (moved to `v1/` on 2026-09-02). This is the v1 finding, valid until v2 validates; it is NOT a live document. Live state: [`v2/README.md`](../v2/README.md).

# Texture Grounding — Sub-task Summary

Status snapshot: **2026-07-06** · Parent spec: `texture_architecture_signatures_spec.md` ·
Change log: `texture_grounding_changelog.md`

> **Where it stands (2026-07-06 evening).** `v_texture` extraction ran as the `bidir-vtexture`
> systemd lane and is **stopped at a clean resumable checkpoint (20,096/108,314 candidate
> frames)**; the acceptance test, `TextureGroundingHead`, and any combined retrain remain gated
> behind a full extraction. The **architecture half is no longer just a sibling task** — `v_arch`
> is built (untrained): building-pixels extractor (50,956 candidates), ARCH_AXES aux, within-band
> acceptance, `--arch-head` (the 2026-07-06 re-gate found building year recoverable beyond
> geography, skill 0.24–0.33). The autonomous chain `bidir-vtexture` → `bidir-varch` →
> `bidir-phase5` is currently **inactive** (units stopped; restart to resume). Descriptor fusion
> is a pending human decision (`bidirectional_model/fusion_spec.md`). The dated tables below are
> the 2026-06-24 design snapshot, superseded on the status points noted here.

> **Goal:** make **texture pattern composition a core, load-bearing dimension of the Swiss
> landscape signatures**, driven by the *visible* texture in the street-level frames — built on the
> existing 7.2M-frame dataset + the user's GBIF reference-occurrence archive.

This is the texture half of the deliberate texture-&-architecture effort. The architecture half
is now **built** (`v_arch`: building-pixels crop-and-re-embed + ARCH_AXES aux + within-band
acceptance + `--arch-head`; 2026-07-06 re-gate = building year recoverable beyond geography,
skill 0.24–0.33), tracked in the parent spec and
`bidirectional_model/AUDIT_2026-07-06.md` (addendum 5) — not detailed here.

---

## 1. Framing (why it's built the way it is)

- **Pattern composition is a core signature component, not a residual.** Its correlation with
  local *culture* and *geography* is the *point* of a landscape signature — an integration of
  visual character + texture + culture + geography — **not a confound to partial out**. (This
  corrected an early mis-framing that judged texture only by its "beyond-topography" residual; see
  the change log 2026-06-19.)
- **"Establish + decompose," not "inject."** The recoverability gate first *established* that the
  embedding genuinely carries texture structure; we then make it legible and load-bearing.
- **Leakage-safe (§6.4 contract).** Texture is location-derived, so it enters ONLY as a *supervision
  target* on `z_img` (an aux target / the location→signature direction) — **never** as an input to
  the image→location direction. That is precisely what makes it "the *visible* texture contributes,"
  not a coordinate lookup.

## 2. The gate that shaped it

`bidirectional_model/eval_texture_arch_gate.py` (pre-registered in
`config/texture_arch_gate_preregistration.yaml`; report in `outputs/flora_arch_gate/`):

- **z_img predicts the composition axes out-of-block**: axes 1–3 reach R² ≈ 0.16–0.62 (axis_1 =
  the alpine↔lowland gradient, R² 0.60). This makes the field a usable **decomposition target**.
- **But that recovery is largely topography, not "visible texture"** (verified 2026-06-24 audit):
  axis_1 ≈ an elevation gradient (corr +0.75) and **elevation alone predicts axis_1 (R² 0.67) *better*
  than the image embedding (0.60)**. The *stringent* control (image vs geography+NDVI+elevation)
  shows the image **loses** on axes 1–4, leaving only a small (~0.05) beyond-topography residual with
  no nonlinear headroom. So the gate licenses texture as a decomposition target; it does **not** show that
  the *visible texture in the frames* adds texture signal beyond topography — that is the open
  question the L3 teacher targets. (Per the project's stance, texture's geography-correlation is the POINT,
  not a confound — but "strongly recoverable" should not be read as "visible-texture signal".)
- Metric caveat: the raw `skill_ratio` inflates when the geography baseline goes negative under
  spatial-block CV; read absolute `score_img` + the stringent column.
- (Architecture: the 2026-07-06 re-gate finds **building year recoverable beyond geography**
  (skill 0.24–0.33) — the built `v_arch` visual channel; categorical class stays ≈ geography.
  The earlier metadata-only "not recoverable" reading is superseded.)

## 3. Two mechanisms (both gated default-off; one combined retrain)

| | mechanism | how texture enters | status |
|---|---|---|---|
| **A** | `TextureHead` | `z_img → full composition axes 1–6` (aux target) — bakes composition into the joint sphere alongside the LABES/geodata cultural targets | **built + trained in phase-3 → OFF (only ~12% of null out-of-block; §6b, `AUDIT_2026-07-06.md` addendum 3)** |
| **B** | L3 teacher grounding | GBIF reference photos → appearance prototypes; street **texture patches** → texture descriptor → `TextureGroundingHead` grounds to the local composition via prototype geometry (so the *visible* texture drives it) | **`v_texture` extraction checkpointed (20,096/108,314); acceptance test + grounding head pending full extraction** |

Mechanism A was the teacher-independent foundation but proved a near-negative when trained
whole-scene (aux off in phase-4), which is *why* mechanism B (the *visible*-texture descriptor)
is the load-bearing route. B is the user's L3 requirement that the *visible texture* specifically
drive the signature.

## 4. Pipeline stages & status (snapshot 2026-06-24)

| stage | artifact / module | status |
|---|---|---|
| Recoverability gate | `eval_texture_arch_gate.py` → `outputs/flora_arch_gate/gate_report.md` | ✅ done |
| Headroom probe | `eval_texture_residual_headroom.py` → `…/residual_headroom.md` | ✅ done (signal is linear) |
| **Within-elevation-band probe** | `eval_texture_within_band.py` → `…/within_band_report.md` | ✅ done — whole-scene `z_img` ~0 within band (texture recovery was elevation; see §6b) |
| Texture field (target) | `graph_pipeline/floristic_field.py` → `outputs/floristic/floristic_enriched.parquet` | ✅ built + validated |
| `TextureHead` (mech. A) | `model.py`/`loss.py`/`data.py`/`train.py` + `tests/test_texture_head_smoke.py` | ✅ trained in phase-3; **OFF in phase-4** (~12% of null out-of-block — §6b) |
| **T1** teacher download | `scripts/archive_ingestion/download_flora_teacher_images.py` | ✅ done (71,749 images) |
| **T2** embed teacher | `texture_encoder.py embed` (DINOv3-7B) | ⏸ resumable (needed only for the production grounding head, NOT the acceptance test) |
| **T3** pattern prototypes | `texture_encoder.py prototypes` (adaptive pattern→group) | ⏳ queued (after T2) |
| **Texture-channel design + test** | `texture_channel_design.md` · `config/texture_channel_prereg.yaml` · `eval_texture_within_band.py --descriptor` | ✅ design + pre-reg + harness (validated) |
| **T4** street texture channel `v_texture` | `extract_vtexture.py` (Mapillary-Vistas seg → strict texture crop → DINOv3-7B; +non_texture control; resumable) | ✅ built + review-hardened (OOM-hardened: seg input capped 512/1024, `--seg-batch 4`, CUDA-error → checkpoint+exit 99, watchdog ≤6 restarts). Ran as `bidir-vtexture`; **stopped at a clean resumable checkpoint, 20,096/108,314 frames (2026-07-06 19:07)** |
| **Acceptance test** | `--descriptor v_texture` vs pre-reg criterion | ⛔ pending full T4 extraction → **go/no-go gate for T5** |
| **T5** `TextureGroundingHead` + retrain | (mech. B head/loss + single combined retrain) | ⛔ **only if acceptance test PASSES** |

Driver: `bidirectional_model/_run_vtexture_extraction.sh` (systemd `--user` unit
`bidir-vtexture`) runs extraction → health → within-band acceptance + nonveg control → teacher
T2/T3, health-checked; chained to `bidir-varch` → `bidir-phase5`. All three units are currently
**inactive**; restart to resume.

## 5. The single combined retrain (pending full extraction)

Once T4 fully extracts + `TextureGroundingHead` exists, **one** GPU retrain enables the texture
mechanism (on the phase-4 field recipe):
```
python -m bidirectional_model.train --texture-ground-head --texture-ground-weight <w>   [+ phase-4 config]
```
`TextureHead` (mechanism A, whole-scene) is **not** re-enabled — phase-3 showed it recovers only
~12% of null out-of-block (§6b). The parallel architecture channel trains via
`--arch-head` in the queued `bidir-phase5` lane. Descriptor fusion of `v_texture`/`v_arch` as
*model inputs* (vs aux targets) is a separate pending human decision (`fusion_spec.md`).

## 6. Validation contract

- Weight-0 ⇒ backbone byte-identical (all heads gated; verified in tests).
- Texture enters as a target on `z_img` only (leakage-safe); GBIF composition / GWR / STL / LABES are
  validation/target inputs, never image→location inputs.
- The §6.3 landscape-vs-coverage field gate still applies before any retrain.

## 6b. Known limitations & open risks (independently verified, 2026-06-24 audit)

A 4-agent audit recomputed every headline number from raw artifacts. **The code is faithful** (field
stats, gate CV/leakage-safety, head leakage + alignment + weight-0 identity, teacher transform/prototype
math all reproduced). The substantive caveats:

1. **axis_1 is largely an elevation proxy.** The only ~2%-EVR axis correlates +0.75 with elevation
   (r²≈0.66); elevation *alone* predicts it (R²0.67) better than the image (0.60). The field carries only
   ~6% total compositional variance over 6 axes; axes 3–6 have little orthogonal geographic signal. It is
   a legitimate composition ordination, but its leading dimension is geography-redundant.
2. **The gate licenses *decomposition*, not *visible-texture signal*.** Its stringent control shows the
   image loses to geo+NDVI+elevation on axes 1–4; the genuine beyond-topography residual is ~0.05
   with no nonlinear headroom. Don't cite "axis_1 R²≈0.60" as proof images carry texture structure.
3. **TextureHead trains unweighted Huber on these axes** → axis_1 dominates the loss scale, so the head
   largely learns to predict elevation. No elevation-partialling/weighting is applied (a design choice to
   revisit if the goal is *visible*-texture signal specifically).
4. **Teacher (mechanism B) pre-run design risks** — surfaced now, before T2/T3 run, so they can be
   designed in: (a) **domain gap** — close-up citizen-science reference photos vs distant street-level mixed
   texture may make grounding measure photo-composition, not pattern presence; (b) **prototype
   validity** — an L2-mean of multimodal per-pattern CLS embeddings (flower/leaf/bark/season) can land in
   a meaningless "average" region; a medoid/multi-prototype scheme would be more defensible; (c)
   **sampling bias** — GBIF reflects "what people photograph", not Swiss roadside abundance.
5. **Minor:** pattern/record counts in older notes were pre-cell-filter (the built field is 3,374
   pattern / 208,545 records); `load_aux_targets` now asserts global_index ordering (was length-check
   only). Both fixed 2026-06-24.

## 7. Key references

- Parent spec: `texture_architecture_signatures_spec.md`
- Pre-registration: `config/texture_arch_gate_preregistration.yaml`
- Gate results: `graph_pipeline/outputs/flora_arch_gate/`
- Field QC: `graph_pipeline/outputs/floristic/field_qc.txt`
- GBIF archive: `~/Downloads/0061789-260519110011954/` (290,460 reference occ; column-scramble gotcha)
