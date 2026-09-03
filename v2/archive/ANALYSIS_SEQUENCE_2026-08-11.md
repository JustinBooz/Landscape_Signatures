> **ARCHIVED 2026-09-02** — superseded; kept for the record, NOT a live document. Current state: [`v2/README.md`](../README.md) · decisions: [`v2/DECISIONS.md`](../DECISIONS.md) · results: [`v2/RESULTS.md`](../RESULTS.md).

# v2 ANALYSIS — AUDIT AND SEQUENCE (2026-08-11)

Order of the campaign, as decided by the user: **geometry → VLM language programme →
clustering.** This document records what stands as of today, what was learned about the
instruments, and the sequence for the rest. Facts carry their source file. The companion
facts-only state dump is `v2/HANDOFF_2026-08-11.md`.

---

## 1. WHAT STANDS (verified on disk)

**Corpus.** Frozen at 16,576,564 frames; 7,571,599 scenes (exact-LV95-coordinate groups).
Scene-level is the registered primary estimand (M4).

**Connectivity / topology — DONE, all three backbones.**
- Scene-level primary: 1 component, 100.000%, merge-gap 0.0121 (`outputs_synthetic/scene_collapsed_7b/`).
- Frame-level: 7B and vjepa2 read 2-signal continuum; AIM's dissenting gap (6.94) is flat
  across k=5..50 and traced to 1,234 badged capture-artifact frames; its density channel
  collapses like the others. AIM's archipelago closed as a capture artifact on two grounds.
- Cross-capture replication (M1): photographer and street blocks both read one mass, both
  channels.
- kNN recall measured on the consumed tags (A7): 7B 0.968–0.971, AIM 0.980–0.985,
  vjepa2 0.996–0.998.

**Global structure — DONE.**
- Global intrinsic dimension (DANCo+PH-dim consensus): 7B 21.9 · AIM 15.6 · vjepa2 12.2
  (`id_extra_*.json`).
- Geodesics (B1, 7B): connected but FOLDED, median geodesic/ambient distortion 4.027,
  certification 26/26.
- Global 32-axis frame + unit geometry + nesting exist for all three backbones
  (partner chains completed 2026-08-10 21:58, rc=0, geodata projected by exact
  image_uid join, coordinate check 0.00000 m over 200k rows/backbone).

**Language programme — design complete, campaign not started.**
- Elicitation locked by user decision: **Ø (no instruction)**. The instructed arms are
  retired; any future instruction must beat Ø by ≥10% (registered amendment).
- Molmo false-refusal under instruction is a registered finding; per-(arm,model) refusal
  quarantine implemented in code (`vlm_ablation.quarantined_cells`, bar 1%).
- Human calibration delivered: match radius 0.21, balanced accuracy 0.7246 (200 pairs);
  hand audit 196/197 readable.
- Eight language analyses registered (`v2/CONCEPT_DERIVATION_DESIGN.md` §18); Rodewald
  linkage decisions all resolved (`v2/RODEWALD_LINKAGE_UPGRADE.md` §8).

**Clustering — untouched, by design.** It is the final step and nothing has prejudged it.

---

## 2. WHAT WAS LEARNED ABOUT THE INSTRUMENTS (2026-08-11; changes the region plan)

1. **Effective-rank measures (rank90) grow without bound in n.** At fixed geography,
   rank90 rises 56.9 → 330.2 from n=100 → 1600 (+39% over the last doubling). It is only
   comparable across places at MATCHED sample size (`dimension_density_ladder.parquet`).
2. **At matched n, the capture-count association is urbanity, not vehicles.** Across 283
   cells at matched n=400: rank90 ρ(dim, available captures) = +0.370 raw → **+0.070 after
   controlling road density + land-cover entropy** (below the registered 0.10 bar).
   TwoNN retains +0.255 unexplained (`dimension_density_crosscell.parquet`).
3. **Per-place variety reproduces the v1 urban/rural result; per-point local dimension does
   not.** Matched-n per-place rank90 vs road density: **+0.542** (TwoNN +0.237). Per-point
   Levina-Bickel over each point's 50 embedding neighbours: +0.003 (flat).
4. **Why per-point fails on v2: the kNN neighbourhoods are locally redundant.** Measured
   composition of the 50 neighbours (20k sampled points, `neighbour_composition.py`):
   0.2% same panorama, 35% within 100 m, 49% within 500 m; median 17/50 beyond 2 km;
   **31.5% of points have no neighbour beyond 2 km at all**. Lane-specific
   (mapillary_expansion 26% within 25 m, pano_ch 25%, google/apple ~1.5%). v2 is far more
   locally redundant than v1 (v1: 4.1% within 25 m). Any estimator that reads a point's raw
   kNN inherits repeat-coverage structure, which is why per-point TwoNN collapsed to
   impossible values (0.6).
5. **Sampling-based compensation of the capture confound is inert** (two attempts measured:
   ρ 0.336→0.344 and 0.429→0.447). The resolution is matched-n estimation plus the
   urbanity-partial gate (point 2), not reweighting.

**Consequence.** The region field is **per-place variety at matched capture count with the
sample-size dependence controlled by construction** — the quantity the user identified
directly ("urban areas have more dimensions than rural ones; this was evident in v1").
The distinction from per-point manifold thickness is recorded once here and not belabored.

---

## 3. UNRESOLVED / UNRUN (carried forward honestly)

- **Region discovery has not produced a valid result.** The one produced field
  (`dimension_regions.parquet`, from per-point dimension) anticorrelates with urbanity
  (−0.174) because of §2.4; superseded, do not use.
- Unrun 2026-08-10 code with verifier-reported defects: `s19c_capture_stratified.py`,
  `s21_region_discovery.py`, `s16b_gradient_scene_weighted.py` (defect lists in
  `GEOMETRY_COMPLETION_PLAN.md` §7 + two workflow journals). s21's precondition gate
  correctly refuses under the inert compensation; the gate logic survives, the
  compensation strategy it waits for does not.
- Ablation per-arm scores: none exist under corrected code (moot for prompt selection — Ø
  is locked — but the ablation *findings* writeup should quote only quarantine-clean runs).
- Content gate never applied corpus-wide.
- Registered geometry not yet run: B6 detection floor · M2(ii) capture-collapsed H0 ·
  M3 support boundary · B14 ruler validity · B2 embedding-space stratification ·
  s15 Infinity fix (A5/L5) · s16 edge-flag rename (L6) · split-half field reliability (L8)
  · AIM/vjepa2 geodesics.

---

## 4. THE SEQUENCE

### Phase G — finish geometry (blocks language)

**G1. Region field: per-place variety at matched n, all three backbones.**
Lattice of estimation sites in EPSG:2056 with overlapping metric discs (the registered
s27 frame — no h3/canton/municipality in estimation). Per site, draw a MATCHED number of
scenes; emit the full eigen-spectrum + leading subspace (not just a scalar), the matched-n
variety scalar, and TwoNN beside it. Gate: capture association after urbanity partial ≤
0.10 (registered amendment of the D3 gate — the raw correlation is landscape-mediated,
shown by §2.2). Report excluded (under-covered) sites, never pad.

**G2. Continuity field beside it.** Two readouts: the visual-gradient field (rate of
appearance change; scene-weighted column added per D3's note), and subspace rotation
between neighbouring sites (principal angles between leading subspaces — the
manifold-native continuity measure; machinery exists in `local_frames.py`, smoke-tested).

**G3. Regionate: R_dim, R_grad, R_joint (user decision D2).** Segment each field, compare;
the dissociation between them is a registered finding. R_joint segments in the joint
(dimension, gradient, subspace-orientation) feature space — this is where the manifold
character enters the regions themselves, not just their sizes. Validation: split-half
reproducibility from disjoint halves of each place's captures (L8), stability under
resampling, urbanity/STL agreement as a check not a criterion. Caption budget sized
against the finest common refinement (D2's budget rule).

**G4. Mechanical fixes, same wave (light queue):** s15 Infinity guard + collapse
diagnostic; s16 edge-flag rename; A4/A10 documentation restatements; corpus-wide content
gate (L1 — defines the caption denominator).

**G5. Claims-completion, runs concurrently, does NOT block language:** B6 detection floor
(gives "no archipelago" its sensitivity scope) · M2(ii) · M3 support boundary ·
AIM/vjepa2 geodesics · B2.

**G6. B14 ruler validity — required before AXIS characterization, not before captioning.**
Per place: variance captured by the global 32-axis frame vs the place's own frame. This
decides where "global axis" language is licensed and where regions need their own frames.
G1's per-site subspaces deliver most of its input as a by-product.

### Phase L — the language campaign

**L1. Allocation criteria written and frozen before any caption** (floors per region per
variant, design weights, n fixed once). Inputs: regions (G3), content gate (G4),
split-half reliability (G3).
**L2. Campaign captions with Ø elicitation** on the region-gated sample; per-(arm,model)
refusal gate live; both GPUs.
**L3. The eight registered §18 analyses** + Rodewald linkage on the caption corpus.
**L4. Region + axis characterization:** large image samples per region and per axis
pole/walk (geodesic walks for narrated gradients, licensed by B1's folded verdict);
VLM naming under the registered naming rules; local frames used where B14 says the global
ruler fails.

### Phase C — clustering (last)

Leiden + co-equal paradigms (HDBSCAN done as a geometry instrument already; soft-mixture,
k-means) on the frozen corpus, interpreted against the geometry verdict and the language
layer, with the v1 reporting language rules. Nothing in G or L is allowed to promote a
particular partition in advance.

---

## 5. STATE OF THE MACHINE

Idle. No units, no queues, no monitors, no crons. Both GPUs free, ~119 GB RAM available.
Heavy work resumes only through the two RAM-gated queues; never edit a running bash script.
