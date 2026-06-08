# Embedding-Space Structure Experiment: Adaptive & Nested Intrinsic Dimensionality

> **Status (2026-06-08): IMPLEMENTED and RUNNING on all three backbones.** The probe is built as
> `s17_admin_units` → `s18_global_frame` → `s19_unit_geometry` (pre-reg:
> `config/ws1_preregistration.yaml`) plus the `s20_stl_concordance` STL×scale tie-in, and is
> executing now via the `ws12-tier1` systemd unit (`_run_ws12_after_vjepa.sh`) after the V-JEPA 2.1
> chain completed (2026-06-07). **s19's per-parent nesting nulls + per-level TwoNN + Grassmann
> linear algebra were ported to a validated batched-GPU path (`s19_gpu.py`, `S19_DEVICE=cuda`)** on
> 2026-06-08 after the CPU path proved inoperably slow — numerically faithful vs the CPU reference
> (`dim_R` exact, spectra/Grassmann ~1e-7, TwoNN ~1e-14). **First results in (7B, §9):** per-unit
> local intrinsic-dimension dispersion far exceeds the spatial-shuffle null at every level
> (adaptive dimensionality, H1, supported); the cross-chain Grassmann nesting verdict is still
> computing. Deviations from this doc, registered: Bezirk/BFS-Nr level deferred (swissBOUNDARIES3D
> not on disk — canton/municipality from geodata + the H3 ladder instead); shuffle-nulls computed
> on per-unit row samples (cap 4000); h3_r7 excluded from the unit levels (conditioning), retained
> for the s18 spatial-uniform sampling. Interpretation layer on top is delivered — a 16-axis
> cross-model **axis atlas** and a cross-backbone **persistence atlas** (§9).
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
> both backbones**.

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
  estimator. Run it *per unit*, not globally.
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
*before* running, and the run is **replicated across both backbones** (`native4096` and
`native1280`) — a geometric finding that survives two independent DINOv3 backbones is the
strongest available claim, and is the same robustness axis CLAUDE.md already mandates.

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

## 8. Relationship to the bidirectional model & why it's prioritized

This is upstream of the bidirectional field (`overview.md` §6) in a logical sense: if the
visual landscape manifold is **nested-adaptive-dimensional**, that is a strong empirical prior
for how the joint sphere *should* be shaped — it argues for a **scale-aware / hierarchical**
representation (exactly the empirical evidence the §6.7 *Option 2: multi-resolution →
hyperbolic (Poincaré) hierarchy* direction was speculatively reaching for). Conversely, if the
field is a flat continuum with a dominant common mode (the union/high-L regime), a flat sphere
+ multimodal density head is the right call. Either way the result *informs* the model
architecture, so it should be run **before** committing further bidirectional-model effort. It
is also a publishable structural finding in its own right, independent of the model.

---

## 9. Status & next action

**Running now.** The gate (canonical `native4096` / `native1280` end-to-end + the V-JEPA 2.1 third
backbone) is met, and the probe is executing on all three backbones via the `ws12-tier1` systemd
unit: `s15_localizability` → `s16_gradient_field` → `s17_admin_units` → `s18_global_frame` →
`s19_unit_geometry` → `s20_stl_concordance`, per backbone. **7B is done** bar the s19 cross-chain
nesting null (it OOM'd under GPU contention at the first pass and is being recomputed on the
validated `s19_gpu.py` GPU path); **vith16plus is in progress** (s15/s16/s17 done, s18 running);
**vjepa2 is pending** behind it. The §3.1 global frame (`ws1_global_frame_native4096.npz`, MP
noise-edge rank `r`, c_G common-mode fraction) and the per-unit geometry table
(`ws1_unit_geometry.parquet`) are written for 7B.

**First results (7B, preliminary — full verdict pending the 3-backbone sweep + the nesting null):**
- **Adaptive dimensionality (H1) is supported.** Per-unit local intrinsic dimension is genuinely
  dispersed across units at every level, far beyond the spatial-shuffle null: IQR of local-ID
  3.22 (canton) / 4.57 (municipality) / 5.1–7.4 (H3 r4–r6) / **18.3 (reference Leiden communities)**
  vs a shuffled-membership null of ≈1.9 throughout (p ≈ 0.01). Places really do occupy clouds of
  different effective rank — and the spread is largest *across Leiden communities*, tying the
  dimensional view straight to the partition (§3.5).
- **Nesting (H2) verdict still open.** The per-level ID-vs-scale slope is mildly negative but not
  separable from the null (p ≈ 1.0); the load-bearing test is the cross-chain G/R/L + Grassmann
  nesting null, which is the part being recomputed on the GPU path.

**Interpretation layer (delivered).** Two cross-model artifacts now sit on top of the geometry and
feed the WS3 generative-VLM characterization (`future_work.md` WS3): a **16-axis axis atlas**
(`outputs/axis_atlas/`, MAXVAR multi-set CCA over the three backbones' whitened top-128 subspaces,
cross-model agreement 0.98 → ~0.87; axes named and externally grounded against LABES/geodata —
e.g. naturalness↔urbanization, forest enclosure, unbuilt-remoteness↔settlement, the LABES
perception axis), and a cross-backbone **persistence atlas** (`outputs/persistence_atlas/`, 13
STRONG / 23 MODERATE of the 116 reference communities surviving by best-match Jaccard across both
other backbones).

**Next.** Finish the vith16plus + vjepa2 sweeps and the 7B nesting null; read the
intersection-vs-union (§3.2) and topological-triangulation (§4.4) verdicts; cross-tabulate
per-community local ID against the `s07h` gate; and fold the s20 STL×scale concordance in (which
representation scale carries the expert-typology alignment — the c_G split ties it to the s19
G/R/L decomposition). **No heavy jobs without explicit OK** (concurrent GPU work runs on this box;
force CPU for small checks).
