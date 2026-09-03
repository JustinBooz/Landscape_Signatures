> **FROZEN v1 RECORD** (moved to `v1/` on 2026-09-02). This is the v1 finding, valid until v2 validates; it is NOT a live document. Live state: [`v2/README.md`](../v2/README.md).

# Texture & Architecture Signatures — Unified Spec

Status: PLAN (2026-06-19). Headline effort. Builds on the **existing 7.2M street-level
frames** + the bidirectional model; does **not** rewrite the 14-step pipeline. Reuses the
texture-grounding plan in `dataset_expansion_spec.md` (GBIF profile §1, Level-3 texture grounding
§2.4) and demotes that doc's corpus-expansion track (§3–4) to *secondary*.

> **Goal (user, 2026-06-19):** make **texture pattern compositions** and **architectural
> details** *deliberate, key parts* of the landscape signatures — built on the data we already
> have, not by harvesting new imagery.

---

## 0. Reframe & scope

Two semantic axes — **texture** (texture composition / structure) and **architecture** (built
form / detail) — are to be made *deliberate, legible drivers* of the signatures. Crucially this
is **one arc in two halves, not two projects**:

- **Measurement spine (the license).** Establish that each axis is *visually recoverable* from
  the frozen image embedding beyond geography (Stage 1 gate), and quantify how much each already
  organizes the emergent canonical signatures (Stage 2 decompose).
- **Deliberate typology (the headline).** Foreground the two axes in a derived representation and
  show how the typology reorganizes vs the emergent canonical one (Stage 3). The **contrast is
  the finding**.

The first half is what makes the second half honest (see §1).

**In-scope:** existing Mapillary frames (all 3 backbones), the GBIF texture teacher, external
*visual* architecture teachers, the bidirectional-model layer, and a new **deliberate reduction
tag** run through the existing clustering pipeline.

**Non-goals / invariants (carried):** the canonical emergent clustering (`native4096`/
`native1280` → kNN → SNN-Jaccard → Leiden) is **untouched**; no DR/representation is ever
promoted; the deliberate typology is a **labeled comparison axis** (like the backbones or the
PCA/UMAP baselines), never crowned. EPSG:2056 throughout. Heavy compute gated (§7).

---

## 1. Epistemic frame — *establish + decompose*, not *inject*

The value of this project is that structure is **discovered**, not imposed. If we silently
weight texture/architecture into the representation and then "find" that signatures are organized
by texture/architecture, the claim is **circular** and a reviewer dissolves it in one sentence.

So the deliberate move is split:
1. **Prove** the channels carry real visual signal that beats geography (Stage 1).
2. **Measure** how much they already drive the emergent signatures (Stage 2).
3. **Then** foreground them in an *explicitly hypothesis-driven, clearly-labeled* typology
   reported **alongside** the emergent canonical one (Stage 3).

Because Stage 3 is labeled "this is the typology when we deliberately weight texture + architecture
— here is how it differs from the emergent partition," there is no circularity: we are not
claiming discovery, we are reporting a controlled re-weighting whose channels Stage 1 already
proved are non-spurious.

---

## 2. Leakage contract (sharpened — the back-door I almost walked into)

The §6.4 contract (image→location conditions on `z_img` only; location-derived features are
targets, never inputs) has a **subtle trap** here:

- Grounding/weighting toward a **location-indexed composition/typology table** (the GBIF local
  composition, GWR construction period, STL type) is technically "`z_img`-only at inference," yet
  it pulls geographically-near frames together via the table as a proxy — **smuggling spatial
  autocorrelation (geography) into the representation.** That is exactly the "represents where
  vehicles drove" failure mode.

**Rule for this work:** the texture/architecture *channels* (§3) are built from **VISUAL,
image-intrinsic teachers only** — "this texture *looks like* these labels," "this facade *looks
like* this typology." Location-indexed tables (**GBIF composition, GWR Bauperiode/Gebäudekategorie,
STL, LABES**) are **validation/gate targets only**, never used to define the channels that enter
the deliberate representation. This keeps the channels image-intrinsic, so the deliberate typology
re-weights *visual content*, not coordinates.

(The L1 "predict the location's composition from `z_img`" head in `dataset_expansion_spec.md`
§2.2 is the location-indexed version — correctly kept as a *probe/stepping-stone*, not a channel.)

---

## 3. The unified mechanism — one λ knob, two visual channels

Build two **per-frame, image-intrinsic, L2-normalized** descriptors, then form a single derived
representation:

```
z_repr = [ z_img ;  λ_f · v_texture ;  λ_a · v_arch ]      (each block L2-normalized)
```

Cosine similarity on `z_repr` becomes a weighted blend of three per-block cosines, so **λ_f, λ_a
directly control how much texture / architecture drive neighbor structure**:

- `λ_f = λ_a = 0`  → exactly the **canonical emergent** clustering (byte-identical to `native{dim}`).
- moderate λ      → **foreground** texture + architecture within the full visual signal ("key parts").
- `z_img` dropped, `λ_f = λ_a = 1` → the **pure texture-and-architecture typology** (the high-λ endpoint).

`z_repr` is registered as a new **reduction tag** (e.g. `native1280_texturearch_wXpY`) and run
through the **existing pipeline unchanged** — `s04` kNN → `s05` SNN-Jaccard → `s06` Leiden →
`s07e/s07f` robustness — at the reference grid (`REF_K=100, snn_jaccard, REF_RES=1.0, REF_SEED=0`).
**No new clustering code.** It is a deliberate **comparison axis**, never promoted (§0).

### 3.1 Architecture-style channel `v_arch` — NEW

Architecture is visually dominant and unambiguous at street scale (chalet vs Bernese farmhouse vs
Bauhaus block vs industrial shed) and is **image-intrinsic**, so this channel is the lighter,
lower-risk one.

- **Teacher (MVP, buildable now):** zero-shot **CLIP/SigLIP** scored against a curated
  **Swiss-architecture + Rodewald** vocabulary (typology + materials + roof/façade detail terms)
  → a soft architectural-style vector per frame. External model + external vocabulary scoring our
  frames is **measurement with an external instrument**, *not* circular (circular would be
  captioning our frames with a VLM and teaching on those same captions).
- **Refinement (optional):** calibrate/train a small probe on a labeled Swiss building-type set;
  patch-level disentangling (roof vs façade vs ornament) via the Stage-B patch infra or a building
  semantic-segmentation pass — frame-level is the MVP, patches are the upgrade.
- **Validation target (location-derived ⇒ target only):** GWR **Bauperiode** (construction
  period) + **Gebäudekategorie** — does `v_arch` / `z_img` predict the actual building era/type
  beyond geography? Strong external check.
- **Vocabulary dependency:** start with an interim curated Swiss-typology vocabulary; swap in the
  **Rodewald landscape-term list** (open HIGH-PRI ask) when it arrives — not a blocker.

### 3.2 Texture-appearance channel `v_texture` — reuse Level-3 (`dataset_expansion_spec.md` §2.4)

Texture is the heavier, riskier, more novel axis (buried, entangled, macro↔street domain gap; at
street scale it is **texture-type / composition**, not pattern).

- **Teacher:** the §2.4 **texture-appearance space** — 290k GBIF reference images embedded with the
  canonical DINOv3 backbone + a supervised-metric head → per-label prototypes (adaptive
  pattern→group). Frozen teacher.
- **Channel:** the §2.4 **texture descriptor** (Stage-B vegetated patches pooled per frame)
  projected into the prototype space → `v_texture`, an image-intrinsic "what the texture here
  looks like" vector, plus a texture-fraction scalar (urban frames → low fraction → naturally
  down-weighted).
- **Validation target (location-derived ⇒ target only):** the §2.1 effort-corrected local
  composition / texture-type.
- **Gated by recoverability** (Stage 1): if texture fails the gate, do **not** build the full teacher
  or add the channel — report the honest negative ("street-level vision does not resolve texture
  beyond geography") and keep texture as validation only.

---

## 4. Stage 1 — Recoverability gate  ⟨DESIGN PENDING — next working session⟩

**Purpose.** Per axis (texture, architecture) × per backbone (7b / vith16plus / vjepa2), decide
which **regime** the axis is in, so we know whether to merely decompose, to also foreground, or to
stop:

- **already-dominant** — `z_img` ≫ spatial interpolation *and* high absolute skill ⇒ just
  decompose/name (don't "fix" what isn't broken).
- **recoverable-but-buried** — `z_img` significantly > spatial interpolation but modest/entangled
  ⇒ decompose **and** foreground (build the channel).
- **not visually resolvable** — `z_img` ≈ spatial interpolation ⇒ honest negative; validation only.

**Shape (analog of `eval_field.py` §6.3 / `eval_texture.py` §2.3).** Frozen-`z_img` probe
predicting an external axis target on **held-out SPATIAL blocks**, scored against (i) spatial
interpolation (coordinates-only) and (ii) the coverage/effort prior. Non-parametric (kNN in
`z_img`) first — runs on the **existing phase-2 checkpoint, no training**.

**Decisions to settle in the design session (placeholders):**
- target definition per axis (architecture: GWR period/category; texture: composition ordination axes
  vs texture-type class) and how it's discretized/scaled;
- spatial-CV scheme: block size + train/test **buffer** vs the autocorrelation range;
- probe family (linear vs kNN; both?), and the dedup convention (s07j prefix-mask vs collapse);
- metric + skill score relative to spatial interpolation (R²/Spearman vs balanced-acc/macro-F1/AUC);
- subsample (spatial-stratified, ~200–500k — a *verdict* not a deliverable) vs full-data;
- **pre-registered** regime thresholds → `config/texture_arch_gate_preregistration.yaml`.

---

## 5. Stage 2 — Decompose the emergent signatures

For each **emergent canonical** Leiden community, quantify how much it is organized by texture vs
architecture (this is what makes them "key parts" *descriptively*, with zero injection):

- per-signature **texture-content** and **architecture-content** profiles (mean `v_texture` /
  `v_arch`, dispersion, and a discriminativeness score: how much each channel separates this
  community from its neighbors);
- attribution: of the `z_img` neighbor structure that defines a community, what share is
  texture-aligned vs architecture-aligned (Stage-B patch attribution as the localizer where it helps);
- external grounding of the profiles against GWR / STL / LABES *as targets* (e.g. does the
  architecture-content profile track construction era; does texture-content track STL near-natural).

Output: a per-community texture/architecture profile table feeding the axis atlas (§8).

---

## 6. Stage 3 — Deliberate typology (the headline)

Run the λ knob (§3) through the existing pipeline and report the **contrast** with the emergent
canonical partition:

- a **λ-sweep** from canonical (λ=0) to pure-channel (high λ), at the reference grid, per backbone;
- the **reorganization** measured as AMI/structure shift vs canonical at each λ — *"here is Swiss
  landscape character as the emergent embedding sees it, and here is how it restructures when
  texture + built form are foregrounded"*;
- robustness via `s07e` (cross-method consensus including this tag) / `s07f` (config scoreboard) —
  which reorganized communities are *stable* across the sweep and backbones;
- a chosen "deliberate typology" anchor point (or the whole trajectory) named via the axis atlas;
- external validation against GWR/STL/LABES as targets (not inputs); `source`-style nuisance
  hygiene via `s11b` so a capture artifact can't masquerade as a texture/architecture community.

The continuous-field alternative (shaping the bidirectional model's 256-D sphere with `z_img`-only
visual grounding heads — `TextureGroundingHead` + a new `ArchGroundingHead`, default-off weights) is
the **field-layer deliverable** of the same channels; see §8. The discrete typology is the headline;
the field grounding is the optional continuous companion.

---

## 7. Sequencing & compute gating

1. **Architecture channel first** — light, low-risk; likely passes the gate easily and may already
   be dominant (Stage 2 will show it). Stand up `v_arch` (zero-shot CLIP × interim vocab) + the GWR
   validation target.
2. **Recoverability gate** (Stage 1) for both axes, all backbones — the first *empirical* result.
3. **Decompose** (Stage 2) the emergent signatures.
4. **Texture channel** only if it clears the gate — then build the §2.4 teacher + `v_texture`.
5. **Deliberate typology** (Stage 3) λ-sweep through the existing pipeline.

Anything touching the embeddings / GPU / full-data (the gate probe, channel extraction, the λ-sweep
clustering) requires **explicit OK before launch** and respects GPU-lane discipline (one strict
sequential driver, gate on artifacts not markers — see the run-plan memories). The spec itself and
the gate *design* are compute-free.

---

## 8. Relationship to existing specs & machinery

- **`dataset_expansion_spec.md`** — owns the GBIF profile (§1) and the Level-3 texture grounding
  (§2.4) reused here as `v_texture`; its corpus-expansion track (Wikimedia/Flickr/hiking, §3–4) is now
  **secondary** (coverage, not deliberate-semantics) and proceeds independently if desired.
- **Reduction tags / `config.py`** — `z_repr` is just a new tag; clustering code is unchanged.
- **`s07e`/`s07f`/`s11b`** — robustness + nuisance hygiene for the deliberate tag.
- **`eval_field.py` / `eval_texture.py`** — the gate pattern Stage 1 mirrors.
- **Stage-B patch grounding** — localizer for both channels (verify artifacts on disk before relying
  on it; a building/texture segmentation pass is the fallback).
- **Axis atlas (`make_axis_atlas.py`, 16 axes)** — where the texture axis and architecture axis get
  named + externally grounded; **Rodewald vocabulary** is the keystone term set (open ask).
- **Bidirectional model** — the field-layer companion: `TextureGroundingHead` (specced) + a new
  `ArchGroundingHead`, both `z_img`-only, default-off weight (weight 0 ⇒ backbone byte-identical),
  same gating discipline as MDN/Stability/co-assoc heads.

---

## 9. Open dependencies & risks

- **Texture recoverability is a genuine coin-flip** (macro↔street gap, street = composition not
  pattern) — the gate decides; do not pre-build the teacher.
- **Architecture teacher vocabulary** — interim Swiss-typology vocab unblocks now; Rodewald list is
  the upgrade for naming/grounding.
- **Leakage back-door** (§2) — channels must stay visual/image-intrinsic; location tables are
  targets only. Re-verify after building each channel that the deliberate typology didn't just
  import spatial autocorrelation (it must still beat geography on the Stage-1 logic).
- **Block-CV design** must out-buffer the texture/architecture autocorrelation range or the gate
  leaks geography (Stage-1 design task).
- **Stage-B artifact freshness** — confirm the region-caption outputs exist before using them as the
  localizer.
- **Doctrine** — the deliberate typology must always be reported as a labeled comparison axis; the
  emergent canonical clustering stays the discovery claim.
