> **FROZEN v1 RECORD** (moved to `v1/` on 2026-09-02). This is the v1 finding, valid until v2 validates; it is NOT a live document. Live state: [`v2/README.md`](../v2/README.md).

# Embedding-Space Structure Experiment: Adaptive & Nested Intrinsic Dimensionality

> **Status (2026-07-06): COMPLETE on all three backbones.** The probe is built as
> `s17_admin_units` → `s18_global_frame` → `s19_unit_geometry` (pre-reg:
> `config/ws1_preregistration.yaml`) plus the `s20_stl_concordance` STL×scale tie-in, and ran to
> completion via the `ws12-tier1` systemd unit (`_run_ws12_after_vjepa.sh`) on all three backbones
> (7B, vith16plus, V-JEPA 2.1). **s19's per-parent nesting nulls + per-level TwoNN + Grassmann
> linear algebra run on a validated batched-GPU path (`s19_gpu.py`, `S19_DEVICE=cuda`)** after the
> CPU path proved inoperably slow — numerically faithful vs the CPU reference (`dim_R` exact,
> spectra/Grassmann ~1e-7, TwoNN ~1e-14). **Verdict (§9, full results
> `WS1_SCALE_DIMENSIONALITY_RESULTS.md`):** (H1) adaptive dimensionality is *supported* — per-unit
> local intrinsic-dimension dispersion far exceeds the spatial-shuffle null at every level; (H2) the
> manifold is **NOT cleanly nested** — local ID shrinks monotonically with area (canton ~21 →
> municipality ~11 on 7B, matched-n TwoNN) but local frames **rotate rather than nest**
> (noise-corrected shared dims 0, principal angles ≈20–38°, fraction of chains passing the nesting
> test 0.0). Deviations from this doc, registered: Bezirk/BFS-Nr level deferred (swissBOUNDARIES3D
> not on disk — canton/municipality from geodata + the H3 ladder instead); shuffle-nulls computed
> on per-unit row samples (cap 4000); h3_r7 excluded from the unit levels (conditioning), retained
> for the s18 spatial-uniform sampling. Interpretation layer on top is delivered — a 32-axis
> cross-model **axis atlas** (axes 1–16 reproduce the registered v1 axes exactly, corr +1.0;
> per-axis cross-model agreement decays 0.98→0.76, always reported) and a cross-backbone
> **persistence atlas** (§9).
>
> *(Original framing, 2026-06-04, reformulated:)* This is the next analysis
> after the canonical raw clustering (`native4096` / `native1280`) lands. It is
> **prioritized above** further work on the bidirectional model (`overview.md` §6): it
> characterizes the geometry the bidirectional field is supposed to encode, so it should
> *inform* that model rather than follow it. Read-only, full-data, training-free,
> leakage-free. This version restructures the method so that each validity threat
> (high-dimensional covariance conditioning, sample-size confounds, the dashcam common
> mode, linear-vs-nonlinear conflation, subspace nulls) is **load-bearing design** rather
> than a footnote — the measurement procedure *is* the test of the hypothesis.

---

## 1. Motivation & hypotheses

The clustering pipeline answers *"which discrete communities exist and are they robust?"*
It does **not** answer a deeper question about how the DINOv3 visual manifold is
*organized by geographic scale*. Two hypotheses:

> **H1 (adaptive dimensionality).** A geographic area is described by an *adaptive* number
> of DINO directions. Simple, monotonous places (uniform forest, repetitive suburb) occupy
> a thin, low-rank cloud in embedding space; visually complex places (a town mixing old
> core, water, ridgelines, industry) span many more directions. The effective rank of an
> area's cloud is a real, per-area number — its adaptive dimensionality.

> **H2 (nested subspaces).** Larger areas may be describable by a *smaller subspace that all
> their constituent sub-areas share* — landscape character may decompose into nested
> subspaces by spatial scale: a regional "common mode" every child inherits, plus
> child-specific residual directions. Whether the parent is *lower*-dimensional than its
> children (intersection regime) or *higher* (union of distinct child characters) is itself
> a headline result.

If true, this is a structural finding about the visual landscape field that is independent
of any single clustering, and it directly shapes how the continuous bidirectional field
*should* be built (it argues for a scale-aware / hierarchical representation rather than a
flat fixed-K head — see §8).

---

## 2. Conceptual reframe (what we are actually measuring)

Four reframes turn the loose intuition into measurable, basis-free quantities. These are
load-bearing — the naïve versions are misleading.

1. **A place is a *cloud*, not a vector.** DINOv3 was trained self-supervised on visual
   content with *zero* geographic signal; its axes are visual (sky fraction, vegetation
   texture, built density, material, openness), not geographic. Geography shows up only
   because it *correlates* with visual content, many-to-many (the same forest recurs across
   regions; one region contains many contents). So an area has no single vector — it has a
   **distribution** over the manifold (the cloud of its images' embeddings). Everything
   below is a property of that cloud.

2. **"Dimensions needed" = effective rank / local intrinsic dimension (ID) of the cloud.**
   A monotonous place is a thin, anisotropic, low-rank tube; a heterogeneous place is a
   higher-rank blob. *That effective rank is the adaptive dimensionality* — a real, per-area
   number, not a metaphor. The MDL / rate–distortion version (§3.6): how many principal
   components to reach X% reconstruction variance of the area's own cloud.

3. **"Shared dimensions" must be measured as *subspaces*, not coordinates.** In a learned,
   entangled, rotated space, "dimension 1372 is shared" is meaningless — the basis is
   arbitrary. The right object is the **shared subspace** (the directions of variance two
   clouds have in common), measured basis-free by **principal angles / Grassmann distance**
   between their PCA frames. "80% in common" becomes "their clouds span a large common
   subspace and differ in a few extra directions." Subspace claims are inherently *linear*
   (a property we make explicit, not silent — see §3.6).

4. **Beware common-mode nuisance.** A large fraction of what *every* street-level image
   shares is the universal grammar of a vehicle-mounted frame: road in the foreground, sky
   on top, horizon in the middle. The pre-normalization mean and the top principal
   component(s) often *are* this nuisance, not regional character. The geographic signature
   likely lives in the **residual** after the global common mode is removed. In this version
   the common mode is not a caveat applied afterward — it is the **first axis of the
   decomposition** (§3.2), removed before any nesting is measured.

**Defensibility constraints (inherited from the canonical decision).** All of this is a
probe of the **raw native tag** (`native4096` / `native1280`); we never *cluster* in a
PCA/UMAP/PaCMAP representation, and we never fit a per-area DR that would pre-mix the scale
structure we are trying to resolve. We **do** permit one *global linear measurement frame*
(§3.1) — a ruler, not a representation — which is the principled generalization of the
common-mode subtraction reframe #4 already concedes. Two distinct compute budgets, not one:
**(a)** pairwise / O(n²) metrics (TwoNN neighbor sampling) are capped at ≤1000 points per
area (the existing repo rule); **(b)** covariance / subspace estimation is O(n·d²) /
streamed, *not* O(n²), so it uses **all** of a unit's points — for those estimators more
points is strictly better and the ≤1000 cap must *not* be applied. The probe is
**leakage-free by construction** (it reads only image embeddings + the spatial unit each
point falls in; it predicts nothing), so it carries none of the §6.4 image→location leakage
concerns.

---

## 3. The measurement spine

> **One-sentence design.** Measure all linear/subspace geometry in a **single global
> low-rank frame** (a ruler, not a representation); decompose every area's variance into
> **global / regional / local** subspaces; treat **sample size as a measured axis**, not a
> nuisance; judge every subspace claim against a **spatial-shuffle null**; report the
> **linear-vs-nonlinear gap as curvature** — all **pre-registered** and **replicated across
> all three backbones** (including the cross-family V-JEPA 2.1).

Each subsection is one design move; together they neutralize the validity threats *by
construction* rather than by caveat.

### 3.1 A global measurement frame (ruler, not representation)

Estimating a 4096-D covariance from a few hundred–thousand points is rank-deficient: the
sample covariance of n points has rank ≤ n−1, so for most administrative units the
eigenspectrum past the first few hundred components is pure sampling noise, and principal
angles between two such noisy subspaces are dominated by estimation error. The fix is **not**
"exclude small areas" — it is to measure in a frame where the estimate is conditioned:

- Compute **one global PCA basis of rank `r`** once, on a large spatially-uniform sample of
  all of CH, with `r` chosen where the *global* spectrum stops being signal (cumulative
  variance / a Marchenko–Pastur noise-edge cut — likely a few hundred). This is reused by
  every unit at every scale.
- In ℝ^r (r ≪ 4096), area clouds of a few hundred–thousand points are back in the
  well-conditioned n > p regime **for their leading directions** — the only directions the
  nesting story needs.
- **This is a ruler, not the forbidden DR.** The canonical "no DR" rule forbids *clustering*
  in a global DR. Measuring geometry in a global linear frame is a different act; we say so
  explicitly. (Reframe #4 already concedes one global linear operation — this is its
  principled generalization.)
- **Bridge validation — the move that licenses the frame.** Report subspace results in raw
  4096-D *and* in the global-r frame on the **large units where raw is actually estimable**
  (cantons, big cities, where n ≫ d), show they agree, and use that agreement to license the
  framed analysis on the small units where raw is impossible. Raw where you can, framed where
  you must, validated on the overlap.

> **Why this is the right call here (cross-link to s09c).** The soft-mixture step's near-zero
> assignment entropy (~0.005 bits; ≈1×10⁻⁵ ambiguous points) was **responsibility saturation
> in 4096-D** — direct empirical evidence that raw-4096 distributional comparisons are
> fragile under the curse of dimensionality. That is the *motivation* for measuring in an
> estimable frame and bridging back to raw only where conditioning permits, not a side note.

### 3.2 Global / Regional / Local variance decomposition

Replace ad-hoc child↔parent principal-angle comparisons with a single **nested
directional-variance partition**, computed once (after projecting into the §3.1 frame) and
reused everywhere. For any parent with children:

- **G — global common mode.** The directions shared by *all* of CH (dashcam grammar +
  universal sky/road). Estimated once from the global frame; removed first.
- **R — regional common mode.** Directions shared across the parent's children **beyond G**.
- **L — local residual.** Child-specific directions beyond R and G.

The hypotheses become clean, pre-registerable quantities instead of vibes:

- **H2 (nesting) holds** ⟺ a low-dimensional R exists and the children's leading directions
  live inside G ⊕ R.
- **Intersection vs union (the headline) becomes one ratio:** dim(R) small relative to the
  union of the children's L's ⟹ *intersection* regime (region = the few directions all
  children share — the strong form of H2); R thin and the children's L's nearly disjoint ⟹
  *union* regime (region = the sum of distinct child characters, e.g. a canton spanning
  lakeshore + alpine + urban).
- **The reported headline is a percentage:** of an area's directional variance, what fraction
  is global vs regional vs local — and how that split migrates as you descend
  canton → district → municipality (or H3 res 4 → 7).

This makes common-mode control *intrinsic* (G is removed first, not bolted on), and gives the
whole experiment the shape of a hierarchical variance partition — far more legible and
defensible than a pile of principal angles.

### 3.3 Sample size as a measured axis: rarefaction curves

ID grows with n, and parents always have more images than their children, so a naïve
parent-vs-child ID comparison can be a pure sampling artifact (and coverage density —
denser Mapillary sampling → more content variety seen → higher apparent ID — is the same
confound that dominates the bidirectional model's §6.3 probe, reappearing in geometric
clothing). **Do not regress n out — measure along it.**

- For every unit, compute the dimensionality estimate as a function of subsample size,
  **ID(n′)** — the rarefaction / learning curve.
- **Compare any two units only at a common n′** (the largest size all compared units support)
  and/or at the **extrapolated asymptote**. Parent-vs-child ID is *only ever* compared at
  equal n′, which removes the structural bias in the intersection/union headline.
- **The curve's shape is itself a finding:** an ID(n′) that saturates ⟹ bounded visual
  complexity; one that keeps climbing ⟹ the area keeps revealing new content as you look
  harder.
- This **subsumes the ID-vs-spatial-scale question**: you now have *two* curves — ID-vs-n′
  (sampling) and ID-vs-area (geography). **Disentangling them is the result.** H3's value
  becomes honest — it fixes *area*, you fix *n′*, and only then does ID-vs-scale mean
  landscape rather than coverage.

### 3.4 A spatial-shuffle null for every subspace claim (the s13 ethos)

In high-D, random m-dimensional subspaces are nearly orthogonal (leading principal angles
concentrate near π/2), so "small angle ⇒ containment" is meaningless without a null — and
any residual common mode you failed to remove will manufacture spurious universal nesting.
Two layers, both already in the project's DNA:

- **Analytic null.** Working in the fixed global-r frame after removing G, residual subspaces
  have a fixed dimension m and the principal-angle distribution between random m-in-r
  subspaces is known. Every overlap is reported as a **deviation (z-score) from that null**,
  never as a raw angle.
- **Empirical spatial-shuffle null (the preferred headline).** Permute which points belong to
  which area (same sizes, same global frame), recompute the G/R/L decomposition, repeat —
  exactly the **s13 label-permutation** machinery. Nesting is declared **only** where R
  captures more shared variance than spatially-shuffled clouds of identical size do. This
  kills the "all dashcam images look alike" failure mode by construction.

### 3.5 Per-cluster geometry — the clustering meets the geometry

Run the same G/R/L + rarefaction machinery **per Leiden community** (and per HDBSCAN /
soft-mixture cluster), not only per geographic unit. This connects the discrete partition to
the geometry: tight, low-L-dimension clusters are crisp signatures; high-L or high-noise
clusters are diffuse gradient slices. A Leiden community with high local L-dimension that
HDBSCAN calls noise is precisely a **fragile gradient slice** — which the project already
treats as a finding, now quantified *dimensionally*. Cross-tabulate against the `s07h`
cross-paradigm gate and the `s07g` clusterability verdict.

### 3.6 Two operationalizations of adaptive-dim; the linear/nonlinear gap as curvature

The previous design treated PCA-rank as a "cross-check" of TwoNN — but they measure
different things (a 2-D sheet curved through 4096-D has TwoNN ≈ 2 but linear rank ≫ 2), so
agreement is not guaranteed and disagreement is not a failure. Reframe:

- **Primary (MDL / reconstruction curve).** Bits / PCs to describe an area's cloud to fixed
  distortion (cumulative variance vs number of local PCs, reusing `s03` PCA machinery per
  area). This is the cleanest restatement of the original *"fitted to the number of
  dimensions needed to exhaustively describe it"* — fully linear, fully reproducible.
- **Independent triangulation.** A genuinely *different* estimator — **TwoNN** (nonlinear
  local ID, `rigor.py`). Agreement between MDL and a nonlinear estimator is *real*
  triangulation (TwoNN-vs-PCA-rank is not).
- **The gap between linear rank and nonlinear ID is reported as a per-area curvature index** —
  a *third* substantive result (content on a curved low-D sheet vs content genuinely filling
  many linear directions). Conflation becomes signal.
- **Be explicit about claim type:** nesting (§3.2/§3.4) is a *linear-subspace* statement;
  adaptive-dim (this section) is reported in both flavors with the gap named.

---

## 4. The experiment sequence (each stage inherits the spine)

### 4.1 Pilot — administrative hierarchy (method validation)

Switzerland's nested admin units (Kanton ⊃ Bezirk ⊃ Gemeinde) give an exact,
non-overlapping containment tree with human-legible names — the right pilot to validate the
method before the resolution-free version.

- **Data-contract reality (as built, `s17_admin_units`).** `geodata_enriched.parquet` carries
  `canton` (a **name** string) and `municipality_name` (a **name** only); there is **no
  district/Bezirk level and no stable `municipality_id`** on disk, and swissBOUNDARIES3D is not
  available, so the **Bezirk/BFS-Nr sjoin was deferred** (registered deviation). The implemented
  unit ladder is therefore **canton → municipality** (from the geodata names, joined by
  `global_index`) plus the resolution-free **H3 r4 → r5 → r6** cells and a **`leiden_ref`** level
  (the reference Leiden communities, so the partition meets the geometry directly, §3.5). h3_r7 is
  reserved for the s18 spatial-uniform sampling. ~26 cantons → ~2,100 municipalities → the H3
  ladder → 116 reference communities; 1,643 units passed the coverage floor for 7B.
- **The pilot's real job is the §3.1 bridge:** show that the raw-4096 and global-r frames
  agree on the well-sampled units (cantons, big cities) before trusting the frame on small
  ones. Only then do §3.2–§3.6 run across all levels.

### 4.2 H3 resolution-free ladder (geographic, uniform scale)

Replace admin units with **H3 hexagonal cells** at nested resolutions (res 4 → 5 → 6 → 7;
edge lengths ≈ 22 / 8.5 / 3.2 / 1.2 km), a clean parent/child containment tree at uniform
*area* (admin units vary wildly in area; H3 does not). Run on a **coverage-stratified
ladder**: only cells with n ≥ `n_floor` enter the subspace analysis, where `n_floor` differs
by representation — raw needs n ≫ 4096 (⇒ effectively cantons/cities only); the global-r
frame needs n ≫ r (⇒ most districts and large municipalities / coarser H3 cells).
Sparsely-covered cells are reported as **coverage-limited — a finding about Mapillary
sampling, not the landscape**, not silently dropped. ID-vs-scale is read at fixed n′ (§3.3),
so H3's uniform *area* is not confounded by its non-uniform *sample size*.

### 4.3 Cross-scale subspace nesting, full-data (the strong test)

The boundary-free version of §3.2/§3.4: build clouds at every scale directly from the data
(H3 levels and/or agglomerative spatial merges), compute G/R/L in the global frame, and test
subspace containment via principal angles **against the spatial-shuffle null across the whole
country**, not just named chains. Produce a **Grassmann-distance dendrogram** of regional
*residual* subspaces (after G removal) — if landscape character truly nests, near regions
share residual subspaces and the tree recovers meaningful super-regions (Alps / Mittelland /
Jura / Sopraceneri) as shared low-dimensional regional common modes, with sub-regions
branching off as local residual directions.

### 4.4 Topological triangulation, pre-registered

Tie the dimensional picture to the existing **full-data H0 persistent homology** (`s07i`) and
**clusterability** (`s07g`) probes, with the predicted directions stated **before** the run:

- nested-low-D-R (intersection regime) ⟹ island-like H0 + high clusterability;
- pervasive-high-L with a shared G (union/continuum regime) ⟹ graded continuum, weak
  clusterability.

The probes then **mutually constrain** each other (a real triangulation) instead of being
reported side by side. Adaptive/nested dimensionality and continuum-vs-archipelago are two
views of the same manifold; reporting them together is the strongest characterization of its
global shape.

---

## 5. Deliverables & verdict

- **Per-unit table** (level/scale, name or H3 index, n_images, n′ used, local-ID at fixed n′,
  rarefaction asymptote, MDL 90%-var bits, linear rank, **curvature gap**, global/regional/
  local variance fractions) for all admin levels + H3 resolutions, **per backbone**.
- **Per-chain nesting table** (child→parent residual principal angles **as z vs the
  spatial-shuffle null**, shared-subspace dim, residual dim, parent−child ID at equal n′,
  intersection-vs-union verdict).
- **Per-cluster geometry table** (§3.5) cross-tabulated with `s07h` / `s07g`.
- **Figures:** (i) local-ID vs exogenous heterogeneity (n-matched) scatter; (ii) the two
  curves — ID-vs-n′ and ID-vs-scale — disentangled; (iii) parent−L variance-fraction map
  (intersection vs union regime across cantons); (iv) Grassmann-distance dendrogram of
  residual regional subspaces; (v) the §4.4 dimensional↔topological agreement panel.
- **A short verdict per backbone, agreeing or not across backbones:** *adaptive-dim* yes/no,
  *nesting* yes/no, *which regime* dominates, and *how curved* the per-area clouds are —
  each stated relative to its null and decision threshold (§7).

### 5.1 What the clustering will — and will not — reveal (honest scope)

Leiden/HDBSCAN/k-means/soft-mixture **partition points**; they tell us *that* robust
structure exists in the raw embeddings and survives across paradigms, and whether it is lumpy
or graded. They do **not**, by themselves, test adaptive dimensionality or subspace nesting —
those are properties of the *geometry of distributions at different spatial scales*, the
separate analysis in this document. The clustering is a prerequisite and a cross-check
(§3.5), not a substitute.

---

## 6. Tools to reuse vs. new code (verified 2026-06-04)

- **`graph_pipeline/rigor.py` — TwoNN intrinsic dimension** (`twonn_intrinsic_dimension`,
  `twonn_from_neighbor_distances`; tested): the nonlinear per-area / per-cluster local-ID
  estimator. Run it *per unit*, not globally. (As a neighbour-MLE it reads ~2× low at high true ID;
  the s07m known-answer battery fixes the whole-manifold anchor with a bias-robust estimator — see §9.)
- **`s07g_clusterability.py`** (global TwoNN + dip + gap) and **`s07i_persistent_homology.py`**
  (full-data H0): the global anchors and the topological triangulation (§4.4).
- **`s03_pca.py` / `s03c_pca_extra.py`**: PCA machinery for the global measurement frame
  (§3.1) and the per-area MDL reconstruction curves (§3.6).
- **`s13`-style label permutation**: reuse the negative-control pattern for the
  spatial-shuffle null (§3.4).
- **Geodata join**: `geodata_enriched.parquet` supplies `canton` + `municipality_name` (names
  only) by `global_index`; **Bezirk and BFS-Nr require a new sjoin** (§4.1).
- **New code (NOT "small" — a real, checkpointed module):** the global frame, the **G/R/L
  variance decomposition**, per-area **local PCA + principal-angle / Grassmann** machinery,
  the **rarefaction-curve** driver, the spatial-shuffle null harness, the **H3 nesting tree**,
  and the MDL curves. `rigor.py` today provides only TwoNN; everything subspace-related is new.
  It is read-only, full-data on the raw native tag, checkpoint-driven / resumable / skippable,
  and **NOT** wired into `run_pipeline.STEPS` (same policy as the other standalone rigor
  steps: a buggy probe must never halt an auto-resumed clustering run).

---

## 7. Pre-registration (decision rules, fixed before the run)

In the spirit of `config/candidate_signature_criteria.yaml` and the s13 nulls, the
hypotheses, estimators, null models, n-controls, and **decision thresholds** are written down
*before* running, and the run is **replicated across all three backbones** (`native4096`,
`native1280`, and the cross-family `native1664`) — a geometric finding that survives two
independent DINOv3 backbones *and* a different representation family is the strongest
available claim, and is the same robustness axis CLAUDE.md already mandates.

Pre-registered specifics (to be finalized in the script's config, not invented at analysis
time):

- **Frame rank `r`** and the global-spectrum noise-edge rule that sets it.
- **`n_floor`** per representation (raw vs framed) and the fixed **`n′`** ladder for
  rarefaction comparisons.
- **Subspace dimension `m`** for principal-angle comparisons and the **null** (analytic +
  spatial-shuffle, ≥100 permutations, FDR across units via `rigor.benjamini_hochberg`).
- **Decision rules:** what residual-overlap z (vs shuffle null) counts as *nesting yes*; what
  parent−child variance-fraction split counts as *intersection* vs *union*; what ID(n′)
  slope counts as *saturating* vs *climbing*; what curvature-gap magnitude counts as *curved*.
- **Exogenous heterogeneity proxies for H1:** STL-type entropy and LABES indicator variance
  **only** — *drop "relief mix"* (relief is partly visible in the images, hence endogenous);
  the H1 correlation is reported in its **n-matched** form so coverage density cannot
  masquerade as complexity.

---

## 8. Relationship to the bidirectional model & why it was prioritized

This probe is upstream of the bidirectional field (`overview.md` §6) in a logical sense: the
*shape* of the visual landscape manifold is a strong empirical prior for how the joint sphere
*should* be built. The WS1 verdict is now in and it adjudicates the two architectures §6.7
speculated between. The manifold is an **adaptive, non-nested continuum** — local tangent spaces
are thin and *locally oriented* (they rotate rather than nest), and *how many* axes a place needs
is a place-specific property. A clean **nested** hierarchy (the *Option 2: multi-resolution →
hyperbolic (Poincaré)* intuition) is therefore **not supported** — nested discrete categories would
predict frame nesting, which is exactly what is *not* observed — so a **flat continuum sphere +
high-frequency multimodal density head** (the union / rotating-frame regime) is the right backbone,
which is what was built. What WS1 *does* hand the model is a concrete geometric target for the next
upgrade: because a place's local-frame **orientation and thickness are themselves part of its
signature**, an **adaptive-latent redesign** (place-conditioned effective dimensionality /
locally-oriented tangent frames) is parameterized by the s18/s19 geometry — still to build.

**Current model state (2026-07-06).** The field is no longer a plan: it is **trained through
phase-4** (model of record `bidirectional_model/checkpoints/phase4_field/best_val_nll.pt`), and the
§6.3 landscape-vs-coverage go/no-go is a **GO** — the field beats the coverage prior by **+1.14 nats
in raw embedding space and +2.0–2.1 nats in the trained joint space** (leak-free spatial-block
split; +2.08 at phase-3, +2.00 saturated at phase-4). The phase-4 deliverables: MDN density gain
+1.73 nats, mode-localization median 20.2 km, spread↔s15 localizability −0.43, edge survival↔s16
+0.15; density calibration (cov@90 0.70) is the open item.
The probe is also a publishable structural finding in its own right, independent of the model.

---

## 9. Status & next action

**Complete (2026-07-06).** The gate (canonical `native4096` / `native1280` end-to-end + the
V-JEPA 2.1 third backbone) was met and the probe ran to completion on all three backbones via the
`ws12-tier1` systemd unit: `s15_localizability` → `s16_gradient_field` → `s17_admin_units` →
`s18_global_frame` → `s19_unit_geometry` → `s20_stl_concordance`, per backbone. The §3.1 global
frame (`ws1_global_frame_*.npz`, MP noise-edge rank `r`, c_G common-mode fraction), the per-unit
geometry table (`ws1_unit_geometry.parquet`), and the nesting table (`ws1_nesting.parquet`) are
written for 7B, vith16plus, and V-JEPA 2.1. Full results, figures, and the per-level tables:
`WS1_SCALE_DIMENSIONALITY_RESULTS.md`.

**Verdict — a dimensionality *dial*, not a nested hierarchy (all three backbones):**
- **Adaptive dimensionality (H1) is supported.** Per-unit local intrinsic dimension is genuinely
  dispersed across same-scale units — 2–4× wider than the matched spatial-shuffle null (real IQR
  3.2–7.4 vs null ≈1.9; empirical p ≈ 0.01 at every level). Some municipalities need ~6 axes,
  others ~20; dimensional "thickness" is itself a landscape property (thin monotone places, thick
  heterogeneous ones), and the spread ties straight to the partition (§3.5).
- **Zooming in *shrinks* effective dimensionality, monotonically.** Matched-n (2000) median TwoNN
  falls with area on every backbone (7B: canton 20.8 → H3 r4 18.3 → r5 14.8 → r6 11.8 →
  municipality 10.8; a *visual* Leiden community is thinner still, 7.8) — representation-general,
  including the cross-family V-JEPA 2.1. A canton is a mixture of regimes (lakeshore + alpine +
  urban + agrarian); a 36-km² hexagon has mostly one regime left, on a thinner slice.
- **But the axes *rotate* — the manifold is NOT cleanly nested (H2 answered: no).** The surviving
  local axes are *not* a sub-slice of the regional ones: Horn-corrected (noise-corrected) shared
  dimensions are **0** at every chain and every backbone, the median parent↔child principal angle
  is 0.35–0.66 rad (**≈20–38°**), z(shared variance) ≈ −46 to −58 (children share *less* with the
  parent frame than random pseudo-children would), and the fraction of parents passing nesting at
  q<0.05 is **0.0**. Each locality rotates into its own locally-adapted frame. This is the
  mechanistic complement of the continuum-not-archipelago verdict: nested discrete categories would
  predict frame nesting, which is exactly what is *not* observed.
- **Absolute-scale anchor (s07m bias-robust ID).** TwoNN / neighbour-MLE runs ~2× low at high true
  ID (s07m known-answer battery; bias grows with d), so the *trend* across levels — not the raw
  local numbers — is the defensible result. The bias-robust full-data intrinsic dimensions are
  **7B ≈ 25 (24–27) / ViT-H ≈ 20 (20–24) / V-JEPA2 ≈ 13 (12–16)** (DANCo + persistent-homology
  dimension, matched-n battery-certified) — a ~2× upward correction of the s07j Levina–Bickel /
  TwoNN neighbour-MLE (which read ~7–13 and saturates at high true ID); V-JEPA 2.1's genuinely
  lower ID is real, not saturation.

**Interpretation layer (delivered).** Two cross-model artifacts sit on top of the geometry and feed
the WS3 generative-VLM characterization (`future_work.md` WS3): a **32-axis axis atlas**
(`outputs/axis_atlas/`, MAXVAR multi-set CCA over the three backbones' whitened top-128 subspaces;
**axes 1–16 reproduce the registered v1 axes exactly** — corr +1.0, gated by
`check_axis_identity.py` — and per-axis cross-model agreement decays 0.98 → 0.76, always reported;
axes named and externally grounded against LABES/geodata — e.g. naturalness↔urbanization, forest
enclosure, unbuilt-remoteness↔settlement, the LABES perception axis), and a cross-backbone
**persistence atlas** (`outputs/persistence_atlas/`, 13 STRONG / 23 MODERATE of the 116 reference
communities surviving by best-match Jaccard across both other backbones). The **WS3 VLM
characterization is complete** (2026-07-04 refresh, health-gated): **300 QC-cleaned parts** (32
atlas axes ×2 poles + 32 ICA components ×2 poles + 48 AA archetypes + 116 communities + 8 mode
candidates) re-named from artifact-cleaned samples
after the v1 pole names were found to be driven by capture artifacts (`results_1_audit.md` F10).

**Archetype K-sweep — K is a dial, not a measurement (2026-07-08).** The K=48 of the AA layer
(`s_archetypes.py`, WS3a) was an undocumented CLI default; `s_archetypes_ksweep.py` refit
K ∈ {8, 12, 16, 24, 32, 48, 64, 96, 128} on the *exact registered fit sample* (the K=48 refit
reproduces the registered corners at cosine 1.0 — the sweep provably characterizes the shipped
model) with a **pre-stated** kneedle decision rule on held-out variance explained (disjoint
spatially-uniform sample, n=5,734). Verdict: **no natural K** (knee strength 0.027 ≤ 0.15
threshold): held-out varexp climbs smoothly, 0.149 (K=8) → 0.246 (K=48) → 0.310 (K=128). Three
corollaries, all continuum-consistent: (1) **random-anchor convergence** — K randomly chosen
sample points used in place of fitted corners go from useless (varexp −0.02 at K=8, vs 0.149
fitted) to within ~1% of the fitted archetypes (0.307 vs 0.310 at K=128): on a continuum,
optimized corners stop being special as the vocabulary grows, because there are no privileged
extreme types to find; (2) **mixtures never purify** — held-out median top-1 weight falls
monotonically 0.58 → 0.44 with K; (3) the vocabulary is **nested** — median best-cosine of each
smaller-K archetype within the next-larger set ≈ 0.99 at every adjacent step (growing K refines,
never reshuffles). K=48 therefore remains the default **as a documented granularity convention**
— the archetype-side analogue of the community-count threshold-sensitivity result: *"how many
pure looks?" has no natural answer*. Artifacts: `outputs/archetypes/k_sweep/` (report.json with
the decision rule and all numbers, per-K corner sets, `varexp_curve.png`).

**Drowned-archipelago certification — the instruments see through the real tail (2026-07-08).**
The remaining alternative reading of the continuum verdict was *drowning*: discrete types confined
to a low-dimensional signal subspace could be invisible to full-space distance instruments if the
weak-dimension tail contributes enough distance variance. This regime was previously untested. A
new synthetic family (`gen_drowned` in `synthetic_validation.py`; on-demand, `--report-suffix
drowned`, certified default suite untouched) plants K=8 well-separated blobs in a 16-dim signal
subspace under a 496-dim nuisance tail **eigen-spectrum-matched to the real 7B embeddings**
(sample spectrum `outputs/spectrum_7b_sample_eigs.npy`, tail decay λ_i ∝ i^−1.02) and sweeps the
tail/signal variance ratio τ ∈ {0.25 … 8} through the REAL verdict steps at full battery scale
(n=150k, D=512). The real 7B operating point is **τ ≈ 2.1** (signal = top-16; 1.6 at top-25).
Result — detection frontiers: **Leiden > 8** (ARI 1.0 even at 4× the real tail mass — SNN
shared-neighbor consensus is remarkably drowning-robust), **H0 = 4**, **s07g verdict = 4**,
**HDBSCAN-EOM = 2**. At every grid point ≤ τ=2 all four detect; at τ=4 (≈2× real) three of four
still do. **Certification row PASS: at the real data's tail/signal ratio the instrument suite
demonstrably sees a true archipelago through a spectrum-matched tail** — the continuum verdict is
not a drowning artifact of the instruments. Caveat recorded: HDBSCAN-EOM's frontier sits at the
real operating point (τ=2 detects, τ=4 blind), so EOM alone would be marginal in this regime —
consistent with its established continuum-specific-collapse semantics; the verdict hierarchy never
rested on EOM alone. (The V2 mode gap is context-only here by design: support-separated blobs are
invisible to a support-preserving null — see the blobs postmortem.) Report:
`outputs_synthetic/synthetic_validation_report_drowned.{json,md}`.

**Signal-subspace battery — the continuum survives with the weak dimensions removed (2026-07-08).**
The complementary attack on the same question: instead of asking whether the instruments *could*
see drowned structure (above), run the real pipeline **inside the signal subspace itself** —
`REDUCTION_TAG=axes32`, the registered 32-axis atlas coordinates for all 7.2M frames
(representation = `axis_scores.parquet` **verbatim** for the 7,121,998 scored rows + 1.3%
sign/scale-aligned projection fill; identity-gated. NOTE for reproducers: the
`axis_projectors.npz` vintage does NOT reproduce the registered scores — 16/32 orientation flips
and per-axis corr 0.94–0.99 — and mean-filling missing rows would manufacture a fake origin
cluster). Chain: s04 kNN → s05 SNN-Jaccard → s06 reference Leiden → s09 HDBSCAN → s07i H0 →
s07g (sphere + V2 modes), with the non-tag-suffixed s09/s07g outputs shielded and restored
(driver `_run_axes32_battery.sh`; results stashed as `*_axes32.*`). **Verdict: 0/3 discreteness
instruments fire in the signal-only space.** H0 reads *one* connected component at 100% (the raw
space had 5, largest 99.99% — removing the tail made the cloud MORE connected); the V2 mode gap
is −8.76 (s_k 0.75), zero persistent modes (native: −12.49, zero); HDBSCAN shows the identical
continuum signature (EOM collapse at mcs250 — 2 clusters / 9% noise — else 91–94% noise
fragmentation); the s07g verdict text is the same continuum-leaning ruling as native. Meanwhile
the *structure that does exist* is preserved: signal-space reference Leiden finds K=65 communities
that agree with the native K=116 partition at **AMI 0.59** — the ridges live in the signal
subspace; the gaps still do not. Together with the drowned-archipelago certification this closes
the drowning question from both directions: the instruments can see discrete types through the
real tail (T2), and no discrete types appear when the tail is removed (T1). Report:
`outputs/axes32_battery_report.{json,md}`.

**Downstream bounds (landed 2026-06-10).** The statistical-bounds extension **s21–s24** (n_eff,
block-bootstrap CIs, PERMANOVA geo-vs-nuisance, equivalence/MDE) puts CIs and effect-size floors
under the WS1 / continuum numbers — 7B and vith16plus confirmed landscape-driven; V-JEPA 2.1 *not*
confirmed landscape-driven (a quantified cross-family caveat, source effect ~5× geography).

**Next.** The ⭐ designated next validation is the **image-level known-answer control**
(transduction fidelity — does the image→embedding→graph map read a *known* archipelago of alien
image classes as an archipelago, not just the vectors?), spec'd 2026-07-03
(`graph_pipeline/image_level_control_spec.md`), **not yet run**. Also open: cross-tabulating
per-community local ID against the `s07h` gate, and folding the s20 STL×scale concordance verdict in
(which representation scale carries the expert-typology alignment). **No heavy jobs without explicit
OK** (concurrent GPU work runs on this box; force CPU for small checks).
