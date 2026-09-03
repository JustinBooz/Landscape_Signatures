> **ARCHIVED 2026-09-02** — superseded; kept for the record, NOT a live document. Current state: [`v2/README.md`](../README.md) · decisions: [`v2/DECISIONS.md`](../DECISIONS.md) · results: [`v2/RESULTS.md`](../RESULTS.md).

# GEOMETRY COMPLETION PLAN — v2

**Dated 2026-08-10.** Synthesis of five parallel audit lanes (register archaeology, on-disk artifact
audit, region-discovery design, per-region eigenstructure design, purpose/criticality). Every state
claim below carries file, line or artifact evidence. Anything not verifiable from disk or code today
is marked **UNVERIFIED**.

Conventions used throughout: paths are relative to `/home/jubooz/landscape_signatures/`. Corpus =
**16,576,564 frames**, **7,571,599 scenes** (exact-LV95 coordinate groups). Backbones: `7b_v2`
(native4096), `aim_v2` (native4096), `vjepa2_v2` (native1664). Operating point k=50.

---

## 1. WHAT WE ARE DOING AND WHY

### The scientific question

Does the visual character of the Swiss landscape decompose into **discrete types**, or is it a
**continuum** — a connected surface on which any partition is a cut of convenience rather than a
seam in the data? v1 answered *continuum*. v1's corpus was then found to be ~77% geometrically
distorted, so v2 re-asks the same question on a rebuilt corpus, with instruments that have been
certified against planted answers rather than trusted.

### What the geometry layer establishes

Three distinct things, which are routinely conflated and must not be:

1. **The verdict layer — global shape.** Is the support one connected piece, and does it merge
   continuously or across a gap? Is density modal or collapsing? How many directions does the data
   actually use? These are the instruments that answer *continuum vs archipelago* for the corpus as
   a whole. Their reading today is *continuum-leaning* on two of three backbones and on the
   registered scene-level primary estimand.
2. **The field layer — local shape, resolved in space.** Per place: how distinctive it is
   (localizability), how fast character changes across the ground (gradient), and how many
   dimensions its own local point cloud uses (local intrinsic dimension). This is a *field*, not a
   clustering — no boundaries drawn, no types asserted. It is the layer that makes a continuum
   describable: on a continuum, the interesting statement is not "there are N types" but "complexity
   and rate-of-change vary systematically across the territory, in this pattern".
3. **The structure layer — regions and their directions.** If the local-dimension field has
   structure, then the territory has places where complexity is organized differently. Those places
   are the natural units to *name* — and naming a place's dimensions requires knowing not only how
   many there are (a count) but **which directions** they are (a basis). Neither the regions nor the
   bases exist today; both are designed in §4.

### Why geometry must precede the language campaign

Three binding reasons, the first of which is irreversible.

**(i) The caption sample is SIZED and ALLOCATED from the geometry fields.** The registered guard is
verbatim (`v2/CONCEPT_DESIGN_AMENDMENT_2.md:95-106`):

> "the geometry statistics that SIZE the caption sample (s15 localizability, s16 gradient, s19 local
> dimension, SAE atom density) are the same instruments the geometry audit found defective …
> **"geometry program completes" in the binding order MEANS "completes ON FIXED INSTRUMENTS"** …
> Caption sizing may not consume a pre-fix geometry number under any circumstances — sizing from a
> defective instrument would bake its artifact into the language corpus irreversibly."

Allocation is proportional to a geometry statistic. If that statistic is a map of where contributors
drove, or of a 10% quantile cut, or of one backbone's opinion, the caption corpus over-describes the
wrong places — permanently, because n is fixed **once**, before any caption in the random stratum R
is generated (`v2/CONCEPT_DESIGN_AMENDMENT_2.md:85-86`), and never revised after seeing coverage.

**(ii) The regions the language layer will NAME are supposed to be discovered by geometry.** The
registered two-layer sampling decision is a random spatial stratum **plus** "a region-targeted naming
pass over the **dimensionality-differentiated regions** once the dimension field exists"
(`v2/CONCEPT_DERIVATION_DESIGN.md:1494-1498`). Regions are the *output* of a geometry procedure. If
they are instead read off cantons, municipalities or h3 hexes, the language layer names
administrative artifacts and the finding is circular.

**(iii) The project premise.** Concepts are supposed to emerge from visual structure. That structure
must therefore be measured before words are attached to it — otherwise the words organize the
geometry rather than the reverse.

---

## 2. VERIFIED CURRENT STATE

### 2.1 Instrument × dataset matrix

`DONE` = artifact present and current · `STALE` = artifact present but computed before an input it
depends on · `MISSING` = no artifact · `FAILED` = run attempted, rc≠0 today.

| Instrument (plain name) | 7b_v2 | aim_v2 | vjepa2_v2 | scene_collapsed_7b | m1_flickr | m1_street |
|---|---|---|---|---|---|---|
| kNN k=50/100/200 | DONE | DONE | DONE | DONE | DONE | DONE |
| kNN scale profile k=5/10/25 | DONE | DONE | DONE | MISSING | MISSING | MISSING |
| Graphs (4 kinds) — **k=100 only** | DONE | DONE | DONE | MISSING | MISSING | MISSING |
| Connectivity / merge-gap (H0, k=50) | DONE | DONE | DONE | DONE | DONE (k=100) | DONE (k=100) |
| H0 across scales (k=5/10/25) | DONE | DONE | DONE | MISSING | MISSING | MISSING |
| Density collapse (HDBSCAN 7×2) | DONE | DONE | DONE | DONE | DONE | DONE |
| Clusterability descriptor sheet | DONE | **DEFECTIVE** | DONE | DONE | **STALE** | **STALE** |
| Neighbour-MLE ID cross-check | DONE | **DEFECTIVE** | DONE | MISSING | MISSING | MISSING |
| Bias-robust ID panel (DANCo/FisherS/PH) | DONE | DONE | DONE | MISSING | MISSING | MISSING |
| FAISS production recall | DONE | DONE | DONE | n/a | n/a | n/a |
| Spatial units (s17) | DONE | **FAILED** | **FAILED** | MISSING | n/a | n/a |
| Global frame / ruler (s18) | DONE | **NOT COMPARABLE** | **NOT COMPARABLE** | MISSING | n/a | n/a |
| **Local dimension field (s19)** | DONE | **FAILED** | **FAILED** | MISSING | MISSING | MISSING |
| Fine local dimension (h3-r7) | DONE (exploratory) | MISSING | MISSING | MISSING | n/a | n/a |
| **Localizability field (s15)** | DONE (2 defects) | MISSING | MISSING | MISSING | n/a | n/a |
| **Gradient / "edge" field (s16)** | DONE (uncertified) | MISSING | MISSING | MISSING | n/a | n/a |
| Geodesic distortion + folds | DONE | MISSING | MISSING | MISSING | n/a | n/a |
| δ-hyperbolicity (second half of B1) | **NOT IMPLEMENTED** | — | — | — | — | — |
| Local spectrum field (s26) | MISSING (certified, never run) | MISSING | MISSING | MISSING | n/a | n/a |
| Multi-extremity (s25) | MISSING (certified, never run) | MISSING | MISSING | MISSING | n/a | n/a |
| Scene set materialized | DONE | MISSING | MISSING | — | n/a | n/a |
| Corpus-wide content gate | **MISSING** | MISSING | MISSING | n/a | n/a | n/a |

### 2.2 Evidence for every non-DONE cell

- **s17/s19 FAILED on both partner backbones, tonight, with a shared root cause.**
  `v2_data/logs/backbone_geometry.log:3-4` — `outputs_v2_aim/geodata_enriched.parquet missing —
  geodata enrichment must run BEFORE s17 … END s17_aim_v2 rc=1`; identical at `:54-55` for vjepa2.
  Confirmed on disk: `outputs_v2_7b/geodata_enriched.parquet` exists (1.28 GB, 2026-08-04 20:52);
  the aim and vjepa2 files do not exist. s19 then died at `s19_unit_geometry.py:147`
  (`FileNotFoundError: … ws1_units.parquet`) at 19:30:05 and 19:32:55.
  **Resolution of a lane disagreement:** the artifact lane reported the s19 `FileNotFoundError`; the
  purpose lane reported the s17 geodata gate. Both are in the log; the geodata gate is the root
  cause and the `ws1_units` error is its downstream symptom. **The fix is cheap** — geodata is
  location-derived, so it projects 7B→partners by key join (the v1 `project_sidecars_vjepa2.py`
  precedent), it is not a re-enrichment.
- **Partner global frames are NOT comparable to 7B's.** `backbone_geometry.log:6` and `:57` —
  `WARNING ws1_units.parquet absent — plain uniform sample`. s18 completed rc=0 for both partners
  (19:30:04, 19:32:55) but on a uniform row draw, whereas 7B's frame was fit on the unit substrate.
  Marking these DONE would be wrong; they must be refit after s17 lands.
- **AIM's descriptor sheet is measured on 4.4% of its rows.**
  `outputs_v2_aim/clusterability_report.json`: `intrinsic_dim_full = 156.86`, `n_points_used =
  725,867`, `frac_dropped_all_duplicate_neighborhoods = 0.9562`. Compare 7b (`11.80`, 16,575,768,
  `4.8e-05`) and vjepa2 (`13.03`, 16,550,866, `0.0016`). Mechanism verified in code:
  `graph_pipeline/s07g_clusterability.py` masks near-duplicates with a **fixed absolute** tolerance,
  `d[d <= tol] = np.inf`, calibrated to the DINOv3 distance scale; the purpose lane measured AIM's
  entire 50-neighbour shell (d₁ ≈ 0.026, d₄₉ ≈ 0.031) sitting **below** that tolerance.
  **Resolution of a lane disagreement:** the artifact lane called this "twin-inflated ID"; the
  purpose lane called it a mis-scaled fixed tolerance. The tolerance is the operative mechanism and
  it corrupts AIM's TwoNN ID and dip arms. It does **not** explain AIM's dissenting merge-gap
  (`h0_gap_ratio 6.94`), which comes from the persistent-homology step, not from this code path —
  that dissent remains open (§7).
- **M1 blocks are stale.** `outputs_synthetic/m1_flickr_block/clusterability_report.json` and
  `m1_street_block/…` have **no `eom_density_structure` key** and list exactly **one** continuum
  signal, while their `hdbscan_noise_summary.csv` files were written 2026-08-09 20:58 — after the
  reports (2026-08-07 22:43 / 23:57). The density evidence is on disk and unread. This is the same
  failure mode the register already recorded and fixed for 7B (`v2/GEOMETRY_TEST_PROGRAMME.md:670`).
- **δ-hyperbolicity is not implemented.** `grep -rln "hyperbol" --include=*.py` over
  `graph_pipeline/`, `bidirectional_model/`, `scripts/` returns exactly one file:
  `bidirectional_model/model.py` (an unrelated hyperbolic-hierarchy option). The registered
  definition of B1 is "geodesic-distortion curve **+ δ-hyperbolicity**"
  (`v2/GEOMETRY_TEST_PROGRAMME.md:87`). **B1 must not be scored complete.** The distortion half is
  done for 7B only (`outputs_v2_7b/geodesics/native4096/`, median ratio 4.018, verdict "folded").
- **The corpus-wide content gate has never been applied.** `graph_pipeline/outputs_v2_7b/content_gate`
  does not exist. The only gate artifact is `v2_data/curation/subset_content_gate.parquet` —
  **299,929 rows**, the flickr/commons subset selection. The gate's certification marker exists
  (`outputs_synthetic/content_gate/CONTENT_GATE_CERTIFIED.marker`), so the instrument is ready; it
  simply has not been run at corpus scale. The registered binding order puts it **first**:
  "WSF p0.4b content gate → B8 feasibility arithmetic → geometry program completes → n fixed …"
  (`v2/CONCEPT_DESIGN_AMENDMENT_2.md:116-117`).
- **The localizability field carries two live defects.**
  `outputs_v2_7b/localizability_report.json` → `permutation_residual_collapse.real_mean_abs_dev` is
  literally `Infinity` (permuted arms read 0.0283/0.0285/0.0282), i.e. **the one diagnostic that
  validates the density correction is void in the v2 run**; and `negative_control_summary` reads
  `frac_p_lt_05 = 0.863` over 16.6M tests with `median_p = 5.0e-04` and no FDR and no effect floor.
  The purpose lane additionally measured 8,116 `+inf` and 6 NaN in `localizability_corrected_k50`.
- **The gradient field's "edges" are a quantile by construction.**
  `graph_pipeline/s16_gradient_field.py`: `thr = grid["gradient_corrected"].quantile(1 -
  args.edge_pct / 100.0)`; `grid["is_edge"] = grid["gradient_corrected"] >= thr`, default
  `edge_pct = 10`. There are always exactly 10% edges regardless of the data. The registered A5
  rename and the null-calibrated criterion (owed by B13) are both outstanding.
- **NEW DEFECT, not in any register: the local-dimension field is capture-confounded.**
  `graph_pipeline/s19_unit_geometry.py` draws each unit's sample with
  `rng.choice(idx, size=min(cap, len(idx)), replace=False)` — a **uniform draw over frames**, with no
  scene collapse and no capture stratification. `graph_pipeline/s26_local_spectrum.py` measured the
  consequence directly in its own certification: effective rank **1.01 / 3.04 / 5.96 / 6.92 / 7.17**
  for 2 / 5 / 20 / 100 / 250 captures at *identical planted dimension and identical matched n* — a
  ~7× swing from capture structure alone. **The 7B local-dimension field on disk today is therefore
  partly a capture-density map.** Because that field is a registered caption-sizing input, this
  defect is on the language critical path and belongs in the A5 fix family.
- **Persisted per-unit geometry has no spectrum and no basis.**
  `outputs_v2_7b/ws1_unit_geometry.parquet` = 2,006 rows × 23 columns:
  `level, unit, n, var_G_frac, full_rank80/90/95, full_pr_id, resid_rank80/90/95, resid_pr_id,
  twonn_n{250,500,1000,2000,4000}, rank90_n{…}, curvature_gap_n1000` — **scalars only**. Levels are
  `municipality 899, h3_r6 814, h3_r5 222, h3_r4 45, canton 26`; the r7 extension is a separate
  parquet, 3,661 rows, level `h3_r7`. Per-unit eigenvector frames are computed in RAM and discarded;
  only pairwise Grassmann *distances* are persisted. **Naming a region's directions is impossible
  from stored artifacts today.**
- **The scene set exists for 7B only.** `outputs_synthetic/scene_collapsed_7b/` present;
  no equivalent for aim or vjepa2.
- **Two certified instruments have never been run on v2.** `s26_local_spectrum.py` (253 KB,
  `LOCAL_SPECTRUM_BATTERY_CERTIFIED.marker` present) and `s25_multi_extremity.py`
  (`MULTIEXT_BATTERY_CERTIFIED.marker` present) — no `outputs_v2_*/local_spectrum*` artifacts exist.
- **Only k=100 graphs exist**, at every backbone, although k=50 is the stated operating point
  (`graph_snn_jaccard_k100_native4096.npz` etc.; no `_k50_` graph files). No Leiden partitions in any
  v2 output directory. This does not affect the geometry verdict (which reads the kNN and MST
  directly) but it does mean no partition-based instrument can run on v2 today.

### 2.3 Numbers that are current, with their conventions named

Per the single-ID moratorium (A4), no number below is quotable without its convention.

| quantity | convention | 7b_v2 | aim_v2 | vjepa2_v2 | scene_collapsed_7b |
|---|---|---|---|---|---|
| merge-gap ratio | H0, k=50, frame-level | 0.0233 | **6.937** | 0.376 | 0.0121 |
| giant component | same | 99.949% | 99.993% | 99.974% | 100.000% |
| counted continuum signals | s07g rule | 2 | 1 (+1 archipelago → "mixed") | 2 | 2 (density arm ambiguous) |
| ID, DANCo median | n=2000 pool draw | 24.0 | 17.0 | 13.0 | — |
| ID, FisherS median | same | 30.4 | 31.9 | 21.5 | — |
| ID, bias-robust consensus | same | ≈21.9 | ≈15.6 | ≈12.2 | — |
| ID, TwoNN prefix-masked | s07g full-data | 11.80 | **156.86 (void, 4.4% of rows)** | 13.03 | 9.79 |
| Eckmann–Ruelle ceiling | full data / per-2000 | 14.44 / 6.60 | 14.44 / 6.60 | 14.44 / 6.60 | — |

The register's line "Global intrinsic dimension: 7B ~22 only; AIM + vjepa2 running"
(`v2/GEOMETRY_TEST_PROGRAMME.md:690`) is now **superseded**: both partner panels landed this evening
(`outputs_v2_aim/id_extra_native4096.json` 19:03, `outputs_v2_vjepa2/id_extra_native1664.json` 19:11).

### 2.4 The user's four requirements, scored against disk

| requirement | status | evidence |
|---|---|---|
| **(a)** regions discovered from the dimension field via gradient transition zones — not predefined units | **UNMET, no instrument exists** | every persisted unit is `canton / municipality / h3_r4-r7`; `s26`'s "regionalization without partitioning" draws no boundary and has never been run on v2 |
| **(b)** each region investigated to global-grade rigor, incl. its spectrum and eigenvector basis | **UNMET, not even representable** | `ws1_unit_geometry.parquet` persists 23 scalar columns; no eigenvalue vector, no basis, anywhere |
| **(c)** geometry on all three backbones | **UNMET for the field layer** | s15/s16/s19 exist for 7B only; partner s17/s19 failed tonight; verdict layer *is* on all three |
| **(d)** local vs global distinguished; nesting is a separate question | **MET in design, partially in data** | global ID (all three ✓) vs per-unit ID (7B only) vs cross-scale shared subspace (7B: 225 parents, 0 pass) are three separate artifacts; keep them separately labelled |

---

## 3. THE OUTSTANDING WORK

Ordered by whether it blocks the language campaign. Costs are estimates unless marked *measured*.

### 3.1 Language-blocking

| # | Plain name | What it measures | What breaks without it | Depends on | Cost | Where |
|---|---|---|---|---|---|---|
| L1 | **Corpus-wide content gate** | which of the 16.58M frames are landscape content at all | first item in the registered binding order; the caption denominator and every coverage statistic are computed over the wrong population | none (instrument certified) | hours, one pass | light queue, CPU |
| L2 | **Geodata projection to partner backbones** | location-derived sidecar columns for aim/vjepa2 | s17 refuses without it → no units → **no local-dimension field on two of three backbones** | manifest key join | ~1 h | light queue, CPU |
| L3 | **Spatial units → global frame → local dimension on aim + vjepa2** | the local-dimension field, per backbone | requirement (c); sizing from 7B alone bakes one representation's opinion into the caption corpus | L2 | s17 ~1 h; s18 ~3 min *measured*; s19 GPU hours | serial queue, **GPU-only** |
| L4 | **Localizability + gradient fields on aim + vjepa2** | distinctiveness and rate-of-change per place | same as L3 | L2 | hours per backbone | serial queue |
| L5 | **Fix the localizability field** (part of A5) | guard the `+inf`/NaN values, restore the collapse diagnostic, add FDR and an effect floor to the 16.6M-test null | allocation weights proportional to `+inf` assign infinite mass to 8,116 frames; the correction's own validity check currently reads `Infinity` | none | ~1 day dev + re-run | light queue |
| L6 | **Fix the gradient field's edge criterion** (part of A5) | rename the top-10% quantile to what it is; register that the null-calibrated criterion is owed by B13 | boundary claims are true by construction; §18 analyses 3 and 4 inherit the circularity | none | hours (rename now, criterion with B13) | light queue |
| L7 | **Make the local-dimension field scene-level and capture-stratified** (new, §2.2) | the same field, drawn over scenes with one row per capture | the field on disk is partly a capture-density map; sizing from it allocates budget by contributor behaviour | L3 | reuses the certified sampler in `s26_local_spectrum.py`; +1 GPU pass | serial queue, GPU |
| L8 | **Split-half reliability of the three sizing fields** (B7-minimal) | does each field reproduce from a disjoint half of a place's captures, at the 2.5 km design cell | it is the only thing that distinguishes "allocation weighted by landscape" from "allocation weighted by camera pose" — and the gradient field's noise floor (nugget 0.898 global / 0.992 tile-median) is of the same order as the corpus's own 50-NN distance scale | L3, L4 | cheap; one extra pass per field | light queue |
| L9 | **Write the allocation criteria, then fix n once** | the formula, floors, and Horvitz–Thompson design weights, pre-stated | the guard requires n fixed **once from pre-stated criteria before any caption in R**; no such criteria exist in the repo today | L1, L3, L4, L5–L8 | writing, not compute | — |
| L10 | **A4 / A10 documentation** | the single-ID moratorium statement and the "two counted signals, not four" restatement | every quoted number is convention-ambiguous; the four-instrument claim overstates the evidence | none | hours | — |

### 3.2 Interpretation-phase (required before axis work and naming, not before the campaign)

| Plain name | What it measures | What breaks without it |
|---|---|---|
| **Ruler validity map (B14)** | per place, variance captured by the global 32-axis frame vs the place's own frame; holonomy around loops of charts | if the global ruler is locally invalid, every per-region *direction* expressed in it is meaningless. Note §4.2 delivers item (i) of B14 as a by-product |
| **Stratification field (B2)** | is local dimension position-dependent **in embedding space**, with high-d interfaces between low-d regions | this is a *different object* from the geographic per-unit dimension; conflating them makes B2 look done when it has never run |
| **Support boundary (M3)** | is there a genuine "most alpine" extreme, or does the field just run out of samples | licenses or denies the entire characterful-extremity reading (s25) |
| **δ-hyperbolicity (second half of B1)** | tree-likeness of the geodesic structure | the discriminator against the branched-filament alternative; §18's narrated-gradients analysis samples along geodesics |
| **Scale-resolved cross-model agreement (B9)** | at what neighbourhood scale the three backbones actually agree | every fine-grained cross-model concept claim assumes agreement at its own resolution |
| **Effective sample size wired into consumers (A8)** | how many independent spatial units each p-value really has (~16–23 long-range blocks) | every geographic p-value in §18 is uncorrected |
| **Boundary panel (B13)** | are measured transitions the boundaries the domain recognizes; step vs ramp; cross-backbone persistence | the registered home of the "territory has boundaries even though the manifold is continuous" distinction, which the register itself says is *currently conflated* |
| **Local spectrum field (s26) on v2** | the whole eigen-decay profile per place, as a vector | it is the registered v2 primary field instrument, certified, and has never been run |

### 3.3 Claims-completion (off the critical path, needed before write-up)

**Detection floor (B6)** — the σ recalibration for unequal-mass and anisotropic structure. *The
largest genuine gap in the programme*: without it, "no archipelago" has **no stated sensitivity
bound** on v2 data — the claim has no scope. **Capture-collapsed connectivity (M2 ii)** — one
representative per capture *sequence*; the coordinate-based scene collapse does **not** substitute,
because the mechanism at issue is along-track chains, not co-located frames. **Re-read AIM's
descriptor sheet** with a scale-relative duplicate tolerance. **Refresh the two cross-capture blocks**
so their density evidence is counted. **AIM/vjepa2 geodesics.** **Areal reweighting (B12)**, **hubness
(B3, after its dense-matrix violation is fixed)**, **curvature (B5, after its failed estimator is
fixed)**, **capture-residualized comparison lane (B8)**, **ridge/skeleton (B10)**, **transduction
control (B11)**, **Tier C**.

---

## 4. THE TWO DESIGNS

**Name collision resolved:** two lanes independently proposed `s27`. Registered here as
**`s27_dimension_regions`** (discovery) and **`s28_region_eigenstructure`** (per-region rigor).

### 4.1 `s27_dimension_regions` — regions discovered from the dimension field via transition zones

**The object is a field on a metric lattice, not a set of unit summaries.** Estimation sites are a
lattice in EPSG:2056 at pitch `P`, with overlapping metric discs of radius `R ≫ P` as
neighbourhoods. **No h3 cell, canton or municipality enters estimation, gradient or segmentation at
any point.** Predefined schemes appear only in the report, as comparison targets — agreement is a
validity check, systematic divergence is the finding.

**Sampling unit = scene** (the registered primary estimand), drawn **capture-stratified at matched n**
(`rows_per_capture = 1`) via the certified sampler in `s26_local_spectrum.py`. A site that cannot
fill matched n inside `R_max` is **NaN and counted**, never estimated at its own n. This is the
direct fix for the capture confound in §2.2.

**Per-site descriptors** — continuous magnitude (`log_erank`, participation-ratio ID, decay exponent
α, curvature), the full cumulative-variance **shape** profile, the leading-m orthonormal **basis**,
and a multi-estimator ID panel. Integer rank90 is reported but **never differentiated** (a quantized
field has degenerate gradients).

**Transition structure — two channels.** (1) Nugget-corrected variogram slope, reusing the *estimator
core* of the existing gradient field literally (lifted into `rigor.above_nugget_slope`, with
`s16_gradient_field.py` refactored to call it) so the complexity-transition field and the
character-transition field are the same instrument on different inputs — and their disagreement is a
first-class finding. (2) **Oriented half-disc contrast**: split each disc into two halves along M
orientations, estimate on each half at matched n/2, take the max over orientations. This yields edge
**strength and normal orientation**, which is what any segmenter actually needs.

**The null that fixes the top-percentile defect.** The current criterion is
`thr = quantile(1 − edge_pct/100)` — 10% edges by construction. Replaced by a **per-site balanced
bipartition null**: M random balanced splits of the *same* disc, same sizes, same capture
composition, zero geographic lag and zero sample sharing. The observed max-over-orientations is
scored against the max over the same number of random splits — which pays exactly for the selection.
A cell is a transition cell iff **both** (i) q < 0.05 after BH-FDR across sites, with the effective
sample size deflation reported beside it, **and** (ii) a registered effect floor is exceeded. **The
exceedance fraction is an output, never an input; zero surviving cells is a legitimate, pre-accepted
result.**

**Four nulls, four different questions.** (1) per-site balanced split → *is there any transition
above estimator noise?* (2) matched-variogram smooth-field simulation, comparing exceedance-set
**morphology** (thinness, elongation, component count) against the null field's own top-x% set →
*are transitions localized breaks or a smooth ramp?* — this is the certification arm for the defect.
(3) segmentation-level null: the identical segmenter run on smooth and flat-field controls, scored as
a boundary-contrast **curve vs region count**, never a point. (4) split-half by **capture** and
cross-backbone → *do boundaries replicate?* The registered headline is **cross-validated boundary
contrast**: segment on half A, measure contrast across those boundaries in half B.

**Segmentation.** Marker-controlled watershed on the edge raster (primary — edge-first, contiguity
free, uses the orientation channel) with contiguity-constrained agglomeration as comparator;
**agreement between the two routes is the evidence**. Spectral/Ncut is excluded (equal-size bias is
fatal for Mittelland vs Ticino). Report the **full merge hierarchy**, not one K; the primary level is
fixed by a pre-registered rule — *the coarsest level at which every boundary survives cross-validated
contrast* — not by inspection. `skimage` is absent from `baukultur_vpr`; bundle a deterministic
priority-flood watershed rather than add a dependency. Nothing dense: 8-neighbour adjacency, scipy
sparse MST.

**Nuisance attribution is mandatory, not a caveat.** The same contrast machinery runs on coverage
density, capture composition, season and heading; every discovered boundary carries an attribution
row and nuisance-dominated boundaries are **badged, never deleted**.

**Certification before any verdict** (the house `_verdict_allowed` pattern): planted `step` (must
fire), **`ramp` of equal total amplitude (must NOT yield regions — the defect's certification arm)**,
`constant` (silent), `step_plus_ramp` (localizes the break), `coverage_holes`, and
`capture_burst_edge` (a capture-composition step with no dimension step must be attributed to the
nuisance channel).

**Files.** `graph_pipeline/s27_dimension_regions.py` (subcommands `field · transitions · segment ·
regions · report · certify · status · selftest`), `graph_pipeline/s27_dimension_regions_spec.md`,
`config/s27_region_discovery_preregistration.yaml`, `graph_pipeline/interp_field.py` (lift the
kriging and de-facet helpers out of `webapp/prepare_data.py` rather than copy them),
`graph_pipeline/_run_s27_regions.sh` (serial queue, `ManagedOOMPreference=avoid`, absolute conda
path, `/usr/bin/grep` pinned). Edits: `rigor.py` (+`above_nugget_slope`, `balanced_split_null`,
`exceedance_morphology`, `contrast_curve`), `s16_gradient_field.py` (call the shared core; rename
`is_edge` → `gradient_quantile_flag`), `s26_local_spectrum.py` (+the four battery kinds).

**Artifacts** (per variant): `dimfield_sites_{tag}.parquet`, `dimfield_basis_{tag}.npz`,
`dimfield_transitions_{tag}.parquet`, `dimfield_edge_raster_{tag}.npz`,
`dimregions_{method}_{tag}.parquet` (one row per region per hierarchy level),
`dimregions_{method}_{tag}_boundaries.parquet` + `.geojson` (EPSG:2056),
**`dimregion_assignment_{tag}.parquet`** (`scene_key`, `global_index`, `region_id` — *the language
layer's join key*), `dimregion_nesting_{tag}.parquet` (kept a **separate table and a separate
question** from within-region eigen-structure), **`dimregion_exemplars_{tag}.parquet`** (medoid +
per-direction pole bands carrying `qc_flag`/`caption_set`/`stage_b_set` — *what actually gets named*),
`dimfield_report_{tag}.{json,md}`, and `outputs_synthetic/dimregion_battery/` +
`DIMREGION_BATTERY_CERTIFIED.marker`.

**Region identity:** `region_id = "L{level:02d}-{rank_by_area:04d}"` plus a content hash;
**cross-backbone matching is by boundary geometry, never by id** — sites are geographic, so no row
map is needed.

**Adjudication with the standing charting contract.** `v2/design_manifold_charting.md:34-38` says
chart boundaries are "**never 'discovered regions'**". That prohibition is about reifying
**embedding-space chart** boundaries as landscape types. This design delineates **territory**, from a
measured field, with boundaries that carry their own uncertainty and their own nuisance attribution
— the object the boundary panel (B13) already registers as *currently conflated* with the manifold.
The plan states the object explicitly wherever regions are reported: *a continuous manifold can
support a territory with measured boundaries; these are boundaries in the territory, not seams in the
manifold.*

### 4.2 `s28_region_eigenstructure` — each region to global-grade rigor

**Contracts fixed before computation.** (i) Scene-level primary, frame-level beside. (ii) **Ambient
coordinates**, not the global frame — this is not stylistic: running ambient means the instrument
**produces** frame-adequacy evidence rather than depending on it, which un-gates it from B14 and
delivers B14's item (i) for free (`var_captured_by_global_m` vs `var_captured_by_own_m` per region =
*a map of where the ruler is valid*). The frame-based, common-mode-removed view ships beside it as
the continuity lens. (iii) **Matched n, matched captures, one rung per metric space**; regions that
cannot fill it are **excluded and counted**, never compared at their own n; a second rung is a
separate, non-poolable space.

**Four channels, because they answer different questions and collapsing them is the failure mode.**

| channel | what it is | why separate |
|---|---|---|
| **A — region-scale spectrum** | the full eigenvalue vector of the region's own point cloud, plus α / curvature / log effective rank | measures *extent and anisotropy*, not intrinsic dimension: a region sampling a longer arc of the manifold gets a bigger A with unchanged B. Every region row therefore also carries a **dispersion** statistic so extent is visible beside dimension |
| **B — ID panel at matched n** | DANCo (primary), FisherS (upper indication), PH-dim (censored), TwoNN/LB (rarefaction slope only) | the cross-region-comparable reading, on the same ruler as the global anchor |
| **C — ID at native density** | per-point local ID from the stored full-data k=50 kNN, aggregated in-region, no subsample | the density-native reading; **not** cross-region comparable without a density covariate, so it always ships with its own density statistic and never carries a between-region verdict |
| **D — basis / directions** | top-R ambient eigenvectors, the region mean-offset direction, and pole exemplars along each | requirement (b): naming a region's dimensions requires its directions |

**The signal-rank count is threshold-free.** Not a fixed variance cut (heavily n-biased; at matched n
against D=4096 most of the sample spectrum is sampling noise) but **parallel analysis per region**
against two per-region nulls — a within-column shuffle and a matched von Mises–Fisher draw — with the
**minimum of the two** as the conservative headline and the analytic Marchenko–Pastur edge as a
cheap third check.

**Estimator handling is where naive per-region ID goes wrong.** The global panel's consensus rule
must **not** be inherited: at region sample sizes, PH-dim's certified resolving ceiling is **20**,
*below* 7B's global figure of ≈21.9 — it is already censored. The registered per-region rule is
**DANCo-primary** (ceiling ≈40 at this n), FisherS as an upper indication, PH reported with an
automatic censoring flag, and neighbour-MLE estimators kept only for the rarefaction slope (their
Eckmann–Ruelle ceiling at matched n is **6.6** — they cannot resolve d≈22 at region scale, full stop).
Every region row carries its ceilings and a censoring flag; **a pair where either estimate is at its
ceiling is reported *inconclusive*, not different.**

**The global anchor must be recomputed on-convention.** 21.9 / 15.6 / 12.2 are frame-level uniform
draws. Before any region is compared to "the global figure", the same panel is re-run on the **scene
set, capture-stratified, at the region's matched n, over many draws**, giving a *distribution* rather
than a point. Every per-region number is quoted against that distribution.

**Direction comparisons, each against a ceiling and a floor** — an angle without both is meaningless.
Ceiling = principal angles between two disjoint **capture** halves of the same region (how much
rotation is pure finite-n noise). Floor = angles to footprint-matched **relocated** pseudo-regions.
Then: angles to the global basis, to the global-at-matched-n basis, and to the registered axis frame
(badged, diagnostic only until B14 licenses it); **asymmetric containment** (A's variance captured by
B's projector — "A is a low-dimensional slice of B", which symmetric angles cannot express); angles
to adjacent regions normalized by the self-half ceiling and divided by centroid distance → a
**basis-rotation field**, which is an independent transition detector to cross-check against §4.1's
belts; and a **transition-belt mixture test** (a belt that sits in the joint span of its flanks is a
boundary; a belt with its own directions is a region in its own right — a real finding and a
validation criterion §4.1 currently lacks).

**The null stack that makes "region A is higher-dimensional than region B" defensible.** Layered, and
a claim must clear all applicable layers: (1) within-region bootstrap over **captures** plus
split-half reliability reported *before* any attenuation correction; (2) matched n / captures / seeds
by construction, so finite-n bias is a common offset; (3) a **footprint-matched relocated
pseudo-region library**, stratified by area × compactness × capture count — this is the layer that
kills the two dominant confounds, area/extent and spatial contiguity; (4) per-region z, tail-extended
empirical p, BH-FDR across regions; (5) a pairwise ΔID test against the pseudo-pair distribution;
(6) the censoring rule; (7) **capture-composition robustness — if the ordering flips under matched
composition, it is capture, not landscape**; (8) cross-backbone concordance of the region ordering
against a spatial-block null (the strongest available defence: a real geometric ordering should
replicate across three self-supervised paradigms).

**How this differs from the existing cross-scale nesting test** (requirement d, kept explicit):
nesting is **hierarchical and many-way** — does a subspace survive from parent to *all* children —
computed on predefined levels in the global frame with the common mode removed, against a
contiguous-reassignment null, and it already answered *0 of 193 parents share dimensions*. This
instrument is **lateral and pairwise** — do two places at the same scale use the same directions —
computed ambient on discovered regions, against a relocated-pseudo-region floor and a split-half
ceiling. They can disagree without contradiction, and neither substitutes for the other. **The nesting
question stays where it is; this instrument does not re-answer it.**

**Feasibility (measured on this machine, 4 CPU threads, at matched n=2000, D=4096):** Gram 0.18 s ·
eigendecomposition 0.30 s · DANCo statistics ~0.7 s (reference curve computed **once** and shared —
it depends only on the design, not the data, a ~100× saving) · FisherS 1.9 s · PH-dim 12 s ·
TwoNN 0.13 s → **~30 s per region on CPU, ~8 s with the heavy path on GPU**. ≈1 GPU-day per backbone
including the null library; ~3 days for three, ~1.5 if PH-dim is demoted.

**Storage is the binding constraint, not RAM.** Root is **95% full with 209 GB free** (`df -h /`). A
persisted draw cache would be ~49 GB — **do not build it**. Architecture is group-major with a single
sorted memmap gather per group of ~250 regions (~4 GB RAM), all channels computed per group, shards
appended and checkpointed. Persisted output ≈3.5 GB per backbone (basis 3.1 GB, full spectra 24 MB,
parquets <100 MB, nulls as summaries only) — ~10.5 GB total.

**Artifacts** under `outputs_v2_{variant}/region_eig/`: `region_eig_draw_*.npz`,
`region_eig_spectrum_*.npz` (**full** eigenvalue vectors + both parallel-analysis envelopes),
`region_eig_basis_*.npz` (top-R eigenvectors, eigenvalues, mean vector, mean-offset direction),
`region_eig_profile_*.parquet` (one row per region: identity · spectrum · matched-n ID · rarefaction ·
native-density ID · basis relations incl. `frame_adequacy_ratio` and `frame_rotation_rad_per_km` ·
inference z/p/q · split-half reliability · nuisance and ordering-flip flags),
`region_eig_pairs_*.parquet` (adjacent | long-range | belt-mixture, with ΔID CI, angles, containment
both ways, and a verdict of higher | lower | indistinguishable | **censored**),
`region_eig_poles_*.parquet` (QC-gated at sampling — pole bands are constructed extremes),
`region_eig_nulls_*.npz`, `region_eig_global_reference_*.json`, `region_eig_report_*.{json,md}` (with
an **UNCERTIFIED banner and verdicts refused** until the battery passes *at this operating point* —
certification covers a regime, not a name), and
`outputs_synthetic/region_eig_battery/` + `REGION_EIG_BATTERY_CERTIFIED.marker`.

**Certification battery:** ordering recovery across planted dimensions with correct censoring ·
constant-dimension control (false-positive rate of the whole null stack) · **area confound** (same
planted dimension, very different areas, must read indistinguishable — the layer that most often
fails silently) · capture-burst arm · basis arm (planted shared vs rotated subspaces; the split-half
ceiling must sit below the true rotation; containment must detect a planted slice) · belt arm ·
**n-invariance** (values may move across rungs, the *ordering verdict* must not) · degenerate arm
(few-capture regions must be excluded, not compared).

---

## 5. EXECUTION PLAN

### 5.1 Critical path to "language campaign may start"

```
  [L1] corpus-wide content gate ────────────────────────────┐
  [L2] geodata → aim, vjepa2 ──┬─ [L3] units→frame→dimension field (GPU, per backbone)
                               └─ [L4] localizability + gradient fields (per backbone)
  [L5] localizability fix (+inf, FDR, effect floor, collapse diagnostic)
  [L6] gradient edge rename + register the owed criterion
  [L7] scene-level + capture-stratified dimension field  ← depends on L3
  [L8] split-half capture reliability of the three sizing fields ← depends on L3, L4
                               │
                               ▼
  [L9] WRITE the allocation criteria → fix n ONCE → freeze the sampling design
                               │
                               ▼
                    ►►► LANGUAGE CAMPAIGN MAY START ◄◄◄
```

**Everything else is off this path** and should be registered as such rather than left ambiguous:
the ruler-validity map, the stratification field, the detection floor, capture-collapsed connectivity,
the support boundary, scale-resolved cross-model agreement, the boundary panel, δ-hyperbolicity, and
both designs in §4 — *unless* the region-targeted naming pass is funded at sizing time (§6, decision 1).

**Two contradictions between the register and this plan, resolved explicitly.**
(i) `v2/GEOMETRY_TEST_PROGRAMME.md:683` says of its outstanding list "none of these block it". That
judgment stands **for the items it lists** (detection floor, capture-collapsed H0, support boundary,
ruler validity, stratification field). The blockers in §5.1 are *not* on that list; they come from the
binding order and the sequencing guard in `v2/CONCEPT_DESIGN_AMENDMENT_2.md:95-117`. There is no
contradiction — the two lists do not overlap.
(ii) `v2/CAMPAIGN_STATUS.md:86` states "geometry fields ARE IN: localizability ✓ gradient ✓ s19
field ✓". Verified true **for 7b_v2 only**, and false as a statement about the geometry programme;
`v2/CAMPAIGN_STATUS.md:103` already notes the fourth registered sizing input (SAE atom density) was
deferred by amendment. Both lines need correcting when this plan is adopted.

**On the ruler-validity map and the critical path.** The guard's wording is conditional and exact:
B14 must run "before any **axis-atlas-derived quantity** is used for allocation". v2 has no axis atlas
(`outputs_v2_7b/axis_atlas` absent). Therefore B14 is legitimately **off** the language critical path
**if and only if** a registered statement is filed that sizing consumes only the three field
instruments and no axis-derived quantity. That is decision 3 in §6 — it must be recorded, not assumed.

### 5.2 What runs concurrently, under the two-queue memory discipline

After the OOM cascade that destroyed a 13-hour job today, all heavy work goes through
`scripts/archive_ingestion/_serial_queue.sh` (one GPU/heavy lane at a time,
`ManagedOOMPreference=avoid`) and light work through `_light_queue.sh`.

| wave | serial queue (heavy, one at a time) | light queue (concurrent) |
|---|---|---|
| now | L1 content gate pass | L2 geodata projection; L5/L6 code fixes; L10 documentation |
| +1 | L3 aim → L3 vjepa2 (GPU, s19 GPU-only by standing rule) | L4 field runs where CPU-bound; §4 certification batteries (CPU-forced, synthetic, no GPU contention) |
| +2 | L7 scene-level dimension field; refresh the two cross-capture blocks; re-read AIM with a scale-relative tolerance | L8 split-half reliability; L9 writing |
| +3 | §4.1 field → transitions → segment → regions (7B first, then partners) | §4.2 battery certification |
| +4 | §4.2 measure → nulls → compare (7B, then partners) | detection floor generator work; capture-collapsed connectivity |

Two same-day accelerators that cost nothing: the §4.1 machinery can be **piloted end-to-end on the
existing fine dimension field** (3,661 h3-r7 units, on disk since 19:35) — not admissible for region
delivery, but it exercises transitions/segmentation/nulls today, and comparing the pilot against the
rebuilt scene-level field **measures** the capture confound rather than asserting it. And both §4
certification batteries are CPU-only synthetic work that can run against the GPU lanes without
contention.

---

## 6. DECISIONS THE USER MUST MAKE

Nothing below has been chosen. Options are stated verbatim.

**1. Do the discovered regions gate the caption budget, or not?**
 (a) *Regions before sizing* — §4.1 joins the language critical path; campaign start moves out by the
 region build. The registered layer-2 naming pass is funded with a real region set.
 (b) *Sizing now, regions later* — fix layer-1 (the random spatial stratum) now, reserve the layer-2
 budget as a named holdback, allocate it when regions land. Campaign starts sooner; the holdback must
 be registered before any caption in R is generated.

**2. Which field discovers the regions?**
 (a) *Local dimension alone* — regions are "places that differ in visual **complexity**".
 (b) *Joint field* (dimension + localizability + gradient) — regions are "places that differ in **any
 measured way**". Different objects, different names downstream.

**3. Is the ruler-validity map (B14) on the language critical path?**
 (a) *No* — file a registered statement that sizing uses only the three field instruments and no
 axis-derived quantity. (This is the position §5.1 recommends; it must be written down.)
 (b) *Yes* — build B14 before sizing.

**4. Scale of a region: `R` (disc radius), `P` (lattice pitch), matched `n`.** This *is* the scale at
which "a region" exists, and `2R` is the finest transition the instrument can see.
 Recommendation: `R = 2.5 km`, `P = 500 m`, `n = 1000` scenes per site. Larger `R` buys alpine
 coverage and costs boundary resolution.

**5. Is basis rotation co-primary with dimension count?** A place where the *count* is constant but
the *frame* rotates is a real transition, and the existing nesting result (frames rotate 20–38°) says
this channel may carry most of the signal.
 (a) *Co-primary, reported separately* (recommended). (b) *Magnitude primary, rotation secondary.*

**6. Matched `n` for the per-region battery.**
 (a) *n = 2000* (recommended) — a registered ladder rung **and** the exact n of the existing global
 anchors and the certified ceiling battery, so region numbers land on the same ruler.
 (b) *n = 1000* — admits more small regions, drops the neighbour-MLE ceiling to 6.0, and requires a
 fresh ceiling battery. **Two rungs = two non-poolable spaces** — accept or decline.

**7. One shared regionalization across backbones, or one per backbone?**
 (a) *Shared* (7B-anchored) as primary + per-backbone-discovered as the agreement test — makes
 eigenstructure directly comparable. (b) *Per backbone* — every cross-backbone statement becomes
 relational only.

**8. The pre-accepted null result.** If no transition zone survives the null, the honest finding is
*"the dimension field has no boundaries; there are no regions to discover"*, and the language layer
falls back to the random stratum plus continuous targeting along the strongest transitions.
**Accept this before running, or the run is unfalsifiable.**

**9. Backbone policy on disagreement.** AIM is registered one-directional (its dissent triggers
investigation, not refutation). For a boundary or a region present in some backbones and not others:
(a) badge, (b) intersect, (c) 7B-primary.

**10. Demote PH-dim in the per-region panel?** Its ceiling at matched n is 20, below 7B's global ≈22,
so it is censored for most 7B regions and costs ~40% of the compute. (a) *Demote to second tier*
(recommended). (b) *Keep in the primary panel.*

---

## 7. RISKS AND KNOWN DEFECTS CARRIED FORWARD

1. **The scene-level density channel is ambiguous, not clean.** On the registered primary estimand,
   topology is unambiguous (1 component, 100%, gap 0.0121) but density "neither recovers low-noise
   structure nor cleanly collapses" — 2 clusters at 0.29% noise while the leaf setting fragments to
   4,244 pieces at 87.2% noise. **The scene-level verdict currently rests on topology alone.**
   Characterize, do not count.
2. **AIM dissents on the merge gap and the reason is not yet established.** `h0_gap_ratio 6.94`,
   flat across k=5…50 — the only archipelago signal anywhere in v2. Its descriptor sheet's ID and dip
   arms are separately void (95.62% of rows dropped by a mis-scaled duplicate tolerance), but that
   code path does **not** produce the gap, so fixing the tolerance will not by itself explain the
   dissent. Until it is explained, AIM's "mixed" verdict stands and must be reported as a dissent,
   not averaged away.
3. **The edge-threshold defect is live and inherited.** The gradient field's edges are a top-10%
   quantile by construction; anything built on them inherits an arbitrary cut. §4.1 replaces the
   criterion for the new field; the *existing* field keeps the defect until the boundary panel (B13)
   supplies a null-calibrated criterion. Do not quote "perceptual edges" as measured boundaries in
   the interim.
4. **Estimator n-dependence is the dominant threat to every region claim.** Within one backbone the
   published ID already spans ~6× across estimator and scale. Region claims must therefore be
   **ordinal and multi-estimator** — "A reads higher than B by δ under all three estimators at
   scene-level matched n in this frame" — never absolute, and never a single number per region.
5. **The local-dimension field on disk is capture-confounded** (uniform frame draw; ~7× effective-rank
   swing from capture count alone at identical planted dimension). This is a **new** defect, not in
   any register, and it sits on a caption-sizing input.
6. **The localizability field ships with a void diagnostic and non-finite values.** Its density
   correction's own validity check reads `Infinity`; 8,116 frames carry `+inf`. Any weight
   proportional to this field is currently undefined for those frames.
7. **No stated sensitivity bound for "no archipelago."** The detection floor for unequal-mass and
   anisotropic structure was never recalibrated at operating dimension, so the headline claim has no
   scope. This must be closed before write-up, even though it does not block the campaign.
8. **Effective sample size is computed and consumed by nothing.** Long-range spatial structure has
   ~16–23 effective independent blocks; the 2.3× larger v2 corpus barely moves it. Every geographic
   p-value — including every one §4.1 and §4.2 will emit — must carry the deflated bound beside it.
9. **Continuity claims rest on half an instrument.** The geodesic distortion curve exists for 7B only
   and reads "folded" (median ratio 4.02); δ-hyperbolicity, its discriminator against the
   branched-filament alternative, is not implemented anywhere.
10. **Measure-dependence.** Dimension, spectra and mode counts are all computed under the sampling
    measure — where contributors photographed. Until the areal reweighting arm runs, every region
    statement is a statement about the observed measure, and must say so.
11. **Disk.** Root is 95% full with 209 GB free. The per-region design is explicitly architected to
    avoid a ~49 GB draw cache; any deviation from group-major streaming will hit the wall.
12. **Namespace hazard.** Three live `B1…B8` numbering schemes exist across the v2 documents
    (geometry tests, pipeline defects, concept build fixes) plus a step-number collision. Cite tests
    by **what they measure**; codes stay in the registers.

---

*Written by the geometry synthesis pass, 2026-08-10. Superseded content is deleted, not annotated;
`results_1_audit.md` remains the sole forensic archive.*

## USER DECISIONS (2026-08-10 evening, recorded verbatim in effect)

**D1 — Discovered regions GATE the caption budget.** Caption allocation is computed over the
discovered regions, not over any imposed unit. Consequence: region discovery is ON the
critical path to the language campaign, before n is fixed.

**D2 — Region discovery runs in THREE variants, compared, not chosen a priori** (user: "both
combined and separate because I don't know which will be more meaningful"):
  - `R_dim`   — segmented from the LOCAL-DIMENSION field alone (complexity regions)
  - `R_grad`  — segmented from the VISUAL-GRADIENT field alone (appearance-change regions)
  - `R_joint` — segmented in the joint (dimension, gradient) feature space
  All three are produced, registered and compared; which is "more meaningful" is decided by
  EVIDENCE (stability under resampling, agreement with independent structure, and downstream
  descriptive coherence), never by assumption. The DISSOCIATION between R_dim and R_grad is
  itself a registered finding — places where appearance turns over without complexity
  changing, and vice versa.
  BUDGET RULE (to avoid pre-judging the winner): caption allocation is sized against the
  FINEST common refinement (the union of the three boundary sets), so every region in every
  variant retains adequate coverage regardless of which regionalization is ultimately adopted.

**D3 — The capture-density confound MUST be compensated before any of the above.** The
local-dimension field is currently sampled uniformly over FRAMES, so densely-photographed
roads dominate a cell's estimate (~7x effective-rank swing from capture count alone). Regions
discovered from that field would partly map where vehicles drove. Required fix: CAPTURE-
STRATIFIED sampling (equal weight per capture/scene rather than per frame) before the field
is used for discovery OR for caption sizing. This is a hard precondition, not a robustness
check.

## D3 RESOLVED — HOW THE CAPTURE CONFOUND IS ACTUALLY COMPENSATED (2026-08-10 late)

The first attempt FAILED and this is recorded because the failure is informative. Sampling
one frame per capture does NOT remove the confound: measured on real data, rho(local
dimension, capture count) moved 0.336 -> 0.344 (UP), and the stratified and uniform fields
correlated 0.993 — the compensation was inert. MECHANISM: the NUMBER of distinct captures in
a cell is itself the coverage variable, so a densely-photographed cell still contributes more
sampled diversity than a sparse one even at one frame per capture.
**Correct compensation = MATCHED STRATUM COUNT**: hold the number of distinct captures drawn
per cell FIXED across cells (matched-n at the capture level, not the frame level); cells with
fewer qualifying captures are EXCLUDED, not padded.
**Cost, measured, and the user's decision (2026-08-10): take the coarser, clean field.**
At h3_r7 (~2.66 km pitch) only 7.3% of cells have enough distinct captures to qualify; at
h3_r6 (~5 km) 67.9% do. Finer regions would carry a known capture bias into BOTH region
discovery and the caption budget; coarser regions are clean. Resolution is sacrificed for
unbiasedness. The qualifying fraction and the excluded cells are reported, never hidden.
**The gate is a MEASUREMENT, not an attestation**: a field may only be consumed by region
discovery or caption sizing if its OWN emitted diagnostic shows the capture correlation
below the registered bar — a provenance boolean is insufficient (a field can carry
capture_stratified: true while its diagnostic reads rho~0.34).
**Both fields are gated**: the dimension field AND the visual-gradient field (the latter is
currently a FRAME-weighted cell mean with no scene-weighted column — it needs one, since
R_grad and R_joint feed the caption budget under D2).

## LOCAL DIMENSION — MEASURED PROPERTIES OF THE ESTIMATORS (2026-08-11)

Source: `scripts/one_off/dimension_density_causality.py`; artifacts
`outputs_v2_7b/dimension_density_ladder.parquet`, `dimension_density_crosscell.parquet`.

**Sample-size dependence, geography held constant** (n captures drawn from the SAME cell;
24 cells with >=3,000 frames; 5 draws per rung; one frame per scene):

| n captures | rank90 | TwoNN |
|---|---|---|
| 100 | 56.9 | 20.7 |
| 200 | 97.7 | 15.6 |
| 400 | 156.8 | 12.0 |
| 800 | 237.7 | 10.0 |
| 1600 | 330.2 | 9.0 |

`rank90` grows without bound within a single place (+39.0% over the final doubling).
`TwoNN` decreases and is flattening (-9.9% over the final step, -17% the step before).

**Cross-cell association with capture count, matched n=400, 283 cells**, partial correlation
controlling road density and land-cover entropy (OLS residualisation):

| measure | rho(dim, captures) | partial rho |
|---|---|---|
| rank90 | +0.370 | +0.070 |
| TwoNN | +0.355 | +0.255 |

**Consequences for use.**
1. The dimension field must use a saturating intrinsic estimator (TwoNN, or the DANCo+PH-dim
   family used for the global numbers 7B 21.9 / AIM 15.6 / vjepa2 12.2). Rank-based
   variance-share measures are not admissible per-cell at unequal coverage.
2. `s19`, `s19x` and `s19c` persist rank-based columns as their headline per-unit dimension.
3. The residual TwoNN association with capture count after controlling urbanity (+0.255) is
   unexplained. Capture geometry (spatial spread of sampled captures within a cell) is
   untested.
