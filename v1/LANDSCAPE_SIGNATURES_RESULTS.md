> **FROZEN v1 RECORD** (moved to `v1/` on 2026-09-02). This is the v1 finding, valid until v2 validates; it is NOT a live document. Live state: [`v2/README.md`](../v2/README.md).

# Swiss Landscape Signatures — Consolidated Results & Analysis

*A single, self-contained summary of what this project found. Written for a reader who
knows landscape research and machine learning but not this repository's internals. Every
piece of internal shorthand is defined in the Glossary (§9). Last updated 2026-07-09
local. A "settled vs. still-running" status table is in §7: read it to know what is final.*

---

## 0. One-paragraph abstract

We asked whether Switzerland's everyday visual landscape, seen through **7.2 million
street-level photographs**, falls into a set of **discrete landscape types** or forms a
**smooth continuum**. Using self-supervised image embeddings from three independent vision
models, graph-based community detection, and a battery of mutually-independent statistical
tests, the answer is consistent and now triangulated four different ways: **the visual
landscape is a continuum, not an archipelago of discrete types.** The clusters we can extract
are best understood as **named regions ("modes") within a gradient**, not natural kinds with
empty space between them. This finding is **representation-general**: it reproduces across
two DINOv3 models *and* a different model family (V-JEPA 2). Where discrete "signatures" are
claimed, the count is **threshold-dependent** (essentially zero robustly-discrete types; a
handful only under the most generous settings). The continuum nonetheless carries **real,
geographically-structured signal** that aligns with Switzerland's official landscape
typology far above chance. Every headline number now carries **spatially-honest uncertainty
bounds** (block-bootstrap CIs, effective-sample-size audit, landscape-vs-nuisance variance
decomposition, and a pre-registered minimum-detectable-effect statement, §3.5).

---

## 1. The question and why it matters

The Swiss Federal Office for the Environment and landscape-policy work (e.g. *Landschaftstypologie
Schweiz*, STL) describe Switzerland with **discrete landscape types** — a reference partition of
the territory. This work measures the territorial structure of Switzerland's visual landscape
itself: whether visual character is organized as **well-separated types** or as **one connected,
continuously varying fabric**.

If the visual landscape is **discrete**, then a data-driven method run on millions of images
should recover **well-separated clusters** with empty space between them ("an archipelago of
islands"). If it is a **continuum**, the same method will still return clusters: any clustering
algorithm always returns *something*, but those clusters will behave like **arbitrary cuts
through a gradient**: unstable to method and threshold, with no density valleys separating them.

Distinguishing these two cases is the central goal. The distinction matters for how landscape
character should be mapped, regulated, and communicated: you manage a continuum with gradients
and thresholds, not with hard type boundaries.

---

## 2. Data and method, in plain terms

**Images.** 7,215,142 Mapillary street-level images covering Switzerland, each with a precise
location (Swiss coordinate system EPSG:2056 / LV95).

**Embeddings (the "visual fingerprint").** Each image is turned into a high-dimensional vector
("embedding") by a pretrained vision model. Images that *look* alike get nearby vectors. We use
**three independent models** so that any finding can be tested for model-dependence:

| Model | What it is | Vector size | Why included |
|---|---|---|---|
| **DINOv3 ViT-7B/16** | Largest DINOv3 (self-distillation) | 4096 | Primary backbone |
| **DINOv3 ViT-H/16+** | Smaller DINOv3 | 1280 | Same family, different size |
| **V-JEPA 2.1 ViT-G/16** | A *different family* (latent-prediction, not self-distillation) | 1664 | Tests whether findings are DINOv3-specific |

We call each model a **"backbone."** Backbones are a **comparison axis**, not separate studies: 
every result below is cross-checked across all three.

**Clustering pipeline (no dimensionality reduction in the canonical path).** The defensible,
"canonical" analysis clusters the **raw** embeddings directly, with zero compression:

1. **k-nearest-neighbours (kNN)**: for each image, find its most visually-similar neighbours.
2. **Shared-Nearest-Neighbour (SNN) Jaccard graph**: connect two images by how much their
   neighbour lists overlap (robust to noise).
3. **Leiden community detection**: find densely-connected groups in that graph. These groups
   are the **communities** we interpret as candidate landscape signatures.

PCA and UMAP/PaCMAP (compression methods) are kept **only as diagnostic baselines**: never
promoted as "the" answer. No single representation is ever crowned.

**The robustness philosophy.** Leiden is the *reported* partition, but it is **not privileged as
a test**. Three other clustering paradigms run as co-equals: **HDBSCAN** (density-based),
**soft mixture** (probabilistic), **k-means** (centroid). Their *disagreements are findings*: a
Leiden community that HDBSCAN calls noise is a graph slice of a gradient, not a dense type. On
top of these sit topology, intrinsic-dimension, dip-test, and external-validation probes: each
an **independent instrument** answering "discrete or continuous?" from a different angle. Every
gate runs on the **full 7.2 M images** (no subsampling).

---

## 3. Findings

### 3.1 The landscape is a continuum, not discrete types — confirmed by four independent instruments, on all three backbones

Clustering the raw embeddings returns **~100–120 stable communities** per backbone (7B: 116;
ViT-H: 103; V-JEPA2: 113; modularity ≈ 0.93–0.95; stable across random seeds, ARI ≈ 0.82). So there
*is* structure.
But four independent tests agree it is **continuous structure**, not separable types:

| Instrument | What it measures | Result | Reads as |
|---|---|---|---|
| **Dip test** | Is the similarity distribution multi-peaked? | statistic **0.0053 (7B) / 0.0039 (ViT-H) / 0.0017 (V-JEPA2)**, all ≪ 0.01 | essentially **unimodal** |
| **Persistent homology (H0)** | How many truly separate pieces? | one giant piece = 99.99% of points; gap-ratio **0.032 / 0.043 / 0.182** ≪ 1 | **one connected continuum** |
| **HDBSCAN density** | Do density valleys separate clusters? | density hierarchy chains into ~2 mega-blobs; ~63–95% "noise" | **no density valleys** (continuum) |
| **Density-mode persistence (gap-V2)** | How many *persistent* density peaks? | **0 persistent modes** on every backbone — gap **−12.49 (7B) / −14.31 (ViT-H) / −15.61 (V-JEPA2)** | **no discrete peaks** |

The **intrinsic dimension** of the data is far below the 1280–4096 embedding dimensions: the
images live on a low-dimensional curved surface, as a continuum should, but it is **higher than the
neighbour-MLE estimators first suggested**. Levina–Bickel and TwoNN read ~7–13, but a bias-robust
cross-check (**s07m**: DANCo + Fisher-separability + persistent-homology dimension, *certified on a
matched-n known-answer battery* where DANCo recovers known dimensions up to ~40 at our sample size)
showed those neighbour-MLE numbers **underestimate high-dimensional manifolds by ~2×**: they sit
pinned at the Eckmann–Ruelle resolution ceiling (~14), a saturation artifact. The defensible,
battery-credible, n-sweep-converged estimates are **~25 (DINOv3 ViT-7B), ~20 (ViT-H/16+), ~13
(V-JEPA2)**. V-JEPA2 is the honest counter-case: there the neighbour-MLE was *not* saturated, so its
lower ~13 is real, not a correction. The higher corrected dimensions make the manifold *more*
continuum-like (more degrees of freedom, less low-D cluster structure), reinforcing §3.1 rather than
weakening it.

**Two important corrections** make this verdict trustworthy (full forensic record in
`results_1_audit.md`):
- The earlier "archipelago" reading was a **bug**: artificial "bridge" edges (~10× any real
  distance) were being counted in the topology. Removing them flipped the gap-ratio from 21.76 to
  0.032 → **continuum**.
- The first-generation gap statistic ("V1") was found to measure *concentration*, not
  *multimodality*, and was **retired and rebuilt as V2** (density-mode persistence), which is
  **certified** on synthetic data (it fires on genuine 2-hump data, stays quiet on a true
  continuum). Every instrument above is first validated against known-answer synthetic datasets.

**Robust to parameters and scale (`s07k`, 2026-06-09).** Re-running the verdict across **168–210
setting combinations** per backbone (kNN k=50/100/200, HDBSCAN `mcs`/`ms`, dip tolerance) yields
**zero "archipelago" outcomes**: dominant **continuum** (175/210 for both DINOv3 backbones with the
rest "indeterminate" only at the most aggressive small-k settings; **V-JEPA2 unanimous, 168/168**).
H0 reads continuum across **all** single-linkage `min_samples` (answering the chaining objection),
and HDBSCAN noise must be read per-regime (EOM 0–82% `mcs`-sensitive vs leaf ~94–98% stable), never
blended. The continuum verdict is not an artifact of any one parameter choice.

**Ruling out a drowning artifact (2026-07-09).** The remaining serious alternative reading: could
discrete types exist but be *missed* because thousands of low-signal embedding dimensions add
enough distance noise to fill in real gaps before any instrument sees them? Two complementary tests
close this from opposite directions. **(T1) Re-running the full chain inside the signal subspace
itself**: `REDUCTION_TAG=axes32`, the registered 32-axis scores verbatim, identity-gated: 
finds **0/3 discreteness instruments fire**: H0 reads *one* connected component at 100% (the raw
space reads 5 components at 99.99%: removing the tail made the cloud *more* connected, not less);
the V2 gap stays at 0 modes (−8.76 vs. native −12.49); HDBSCAN shows the identical continuum
signature. Real structure is not erased by the move: signal-space Leiden (K=65) still agrees with
the native partition (K=116) at **AMI 0.59**, so the ridges are in the signal subspace and the gaps
are genuinely absent from it. **(T2) A new synthetic family** plants a true 8-blob archipelago in a
16-D signal subspace under a nuisance tail whose eigen-spectrum is matched to the real 7B embeddings
(real operating point: tail/signal ratio τ ≈ 2.1) and sweeps τ through the real verdict steps at
full scale. Detection holds far past the real operating point (Leiden to τ>8, H0 and the s07g
verdict to τ=4; HDBSCAN-EOM alone is marginal exactly at τ≈2, consistent with its known
continuum-specific-collapse behavior): **at the real data's own tail mass, H0, Leiden and the s07g
verdict all still detect a planted archipelago.** Together: the instruments can see through the real
tail (T2), and there is nothing discrete behind it to find (T1). Full numbers and the pre-stated
certification rule: `methods_summary.md` §6b.1/§6b.8;
`outputs_synthetic/synthetic_validation_report_drowned.md`; `outputs/axes32_battery_report.md`.

**Interpretation.** The Leiden communities are **modes within a gradient**: useful, named
regions of a continuous landscape surface, not natural kinds. Whether any individual community is
"defensible" is handed to the cross-paradigm gate (§3.3).

### 3.2 The continuum is representation-general (not a DINOv3 artifact)

If the continuum were an artifact of one model, a different model would disagree. It does not.

**Within the DINOv3 family (7B vs ViT-H), on 7.12 M aligned images:**

| Comparison | Value | Meaning |
|---|---|---|
| Cluster agreement **AMI** | **0.684** | ~76% of the within-model seed ceiling (0.889/0.903) |
| Cluster agreement **ARI** | 0.512 | substantial shared partition |
| Global geometry **CKA** | **0.899** | the two models see the *same manifold* |
| **SVCCA** (top-32 dims) | **0.968** | the dominant subspace is nearly identical |
| Distance-rank **Spearman** | **0.909** | global structure agrees more than PCA-512 does within a model |

**Across model families (DINOv3 vs V-JEPA 2: the strong generality test):** agreement is
**graded, not absent**: CKA ≈ 0.47, cluster AMI ≈ 0.53, but the **leading ~32-dimensional
subspace still agrees at SVCCA ≈ 0.90.**

> **Reading:** the **low-dimensional continuum is representation-general**: the same dominant
> landscape gradient is seen by self-distillation *and* latent-prediction models. What grows
> model-specific is the **fine neighbourhood detail and the exact cut lines**, exactly the
> behaviour expected of arbitrary cuts through a shared gradient, *not* of model-specific real
> structure.

*(95% spatial block-bootstrap CIs for every number in this section are in §3.5; all are tight,
and the cross-model partition gap excludes zero in every pair: the "models cut the shared
gradient in different places" reading is statistically solid, not seed noise.)*

Two interpretation artifacts distil the shared structure across all three backbones:
- **Axis atlas**: **32** shared axes (multi-set CCA over the three models; expanded 16→32 on
  2026-07-02 with axes 1–16 reproducing identically, identity-gated), ordered by cross-model
  agreement (0.98 → 0.76), **named and externally grounded** against LABES/geodata.
  **Naming refreshed 2026-07-04** from QC-cleaned samples (v1 names for axis08/axis15/axis16−
  were capture-artifact-driven: `results_1_audit.md` F10); all 32 axes + 32 ICA axes + 48 AA
  archetypes + 116 communities now carry cross-model VLM names/syntheses (109,441 good captions,
  98.0%/93.7% good-fraction; 136,215 region captions over 300 parts, cross-backbone region
  agreement 0.430) plus consensus concept profiles (`pole_terms.json`). The axes are
  **embedding-intrinsic**: constructed from the three backbones' whitened embedding subspaces ONLY
  and fixed *before* any covariate is loaded: LABES/STL/geodata are correlated afterward to *name*
  them, never to define them. No leakage path (the self-supervised backbones never saw those labels;
  the cross-model gate rejects single-model artifacts; and axes 11–16 sit at ρ≤0.13 vs every
  covariate: a leaked axis would correlate strongly).
- **Persistence atlas**: of the 116 reference communities, **13 are STRONG and 23 MODERATE**
  matches (by Jaccard correspondence) across *both* other backbones.

### 3.3 "Discrete signatures" are threshold-dependent — essentially zero robust ones

Under the strict **cross-paradigm gate** (a community must be recovered by HDBSCAN density **and**
show soft-mixture modal separation, **and** pass a false-discovery-controlled negative control),
the number of robustly-discrete candidate signatures collapses to **about one per backbone: and
that "one" is not a measurement, it is an artifact of round-number thresholds.**

The honest statement is **"≈ 0 robustly-discrete signatures; even the most generous setting yields
only a handful, consistent with a continuum."** The sensitivity curve (passers vs. the modal
threshold ρ) is **54 → 24 → 15 → 6 → 3 → 3 (7B)**, **58 → 25 → 16 → 10 → 3 → 2 (ViT-H)**, and **flat at 1
(V-JEPA2)**: report the curve, not the integer.

Crucially, the candidate communities **do** correspond across backbones: 7B community **110**
matches ViT-H community **93 at Jaccard 0.958** (near-identical). So a community is a *real,
reproducible region of the continuum*: it is the *discreteness flag*, not the region, that is
threshold-dependent. (An earlier "157 communities / 19 signatures" framing used superseded gates
on a compressed baseline and is **void**.)

**A second, independent decomposition shows the same pattern (2026-07-09).** The 48-archetype
convex-hull decomposition (archetypal analysis, distinct from the Leiden graph partition above) had
never had its K swept: a K-sweep (K = 8…128, pre-stated kneedle rule on held-out variance
explained) finds **no natural K** (knee strength 0.027, well under the 0.15 threshold; held-out
variance rises smoothly 0.149→0.310). Two more diagnostics confirm the continuum reading from this
independent angle: **randomly-chosen anchor points converge on the fitted archetypes' performance
as K grows** (within ~1% by K=128): on a true continuum, "extreme types" stop being special once
there are enough of them, because no point is privileged; and the archetype vocabulary is **nested
across K** (adjacent-K best-match cosine ≈0.99), so the named 48 are a stable convention, not an
arbitrary draw. K = 48 stays the default, now documented as a granularity choice rather than a
discovery. Detail: `methods_summary.md` §6b.9; `outputs/archetypes/k_sweep/report.json`.

### 3.4 The continuum carries real, geographically-structured signal (WS1/WS2 spatial probes)

A continuum is not noise. A suite of full-data spatial probes (run per backbone) shows the visual
field is **geographically meaningful** and aligns with the official Swiss landscape typology
(STL) far above chance.

**(s15) Localizability: is visual character geographically distinctive, or just where cars
drove?** The per-image geographic-distinctiveness field is **real, not a sampling artifact**:
against a coverage-matched null, median p ≈ 0.0005 (fraction significant: **0.88 / 0.87 / 0.79**
for 7B / ViT-H / V-JEPA2). The field is **highly reproducible across backbones**: grid Spearman
**0.973** (ViT-H ↔ 7B), and **0.78 / 0.77** cross-family, i.e. the same places are distinctive
regardless of model.

**(s16) Gradient / perceptual edges: where does the landscape change fastest?** A
nugget-corrected variogram yields a perceptual-edge field (≈ 2,930–2,971 edge cells per backbone).
The DINOv3 backbones agree strongly on *where* the edges are (grid Spearman **0.914**); V-JEPA2
agrees moderately (~0.50). V-JEPA2 shows a **lower nugget** (0.57 vs ~0.80), i.e. a smoother,
more spatially-coherent field.

**(s18) Global frame: how much of the variation is one common "ruler"?** A low-rank common-mode
subspace captures a sizeable share of within-unit variance (**25% / 32% / 53%** for 7B / ViT-H /
V-JEPA2), and 384 components capture **75% / 88% / 99%** of total variance: V-JEPA2 is by far the
most low-dimensional representation.

**(s19) Adaptive & nested intrinsic dimension: does the landscape get "richer" at larger scale?**
Yes. Within spatial units, the local intrinsic dimension **grows with the area sampled** (e.g. 90%-
variance rank rises from ~78 → 132 dims as the sample grows on 7B): landscape complexity is
**scale-adaptive**, not fixed. Participation-ratio dimension per unit is **~28.6 / 24.3 / 10.8**
(7B / ViT-H / V-JEPA2). Removing the global "ruler" *raises* the residual dimension: the common
mode is low-rank, and genuine local structure sits on top of it. *Cross-scale nesting:* the
parent→child "relationship dimension" is small and **not above its null** (z_shared_var strongly
negative, p≈1), and this is now **consistent across all three backbones** (relationship-dim ≈ 8 /
9 / 11 for 7B / ViT-H / V-JEPA2): spatial units are adaptive but **not** cleanly hierarchically
nested in a simple additive sense. *(A dedicated companion analysis of the zoom-vs-dimensionality
question: matched-n intrinsic dimension falling monotonically from canton ~21 to municipality ~11,
local frames rotating rather than nesting, replicated on all three backbones: is in
`WS1_SCALE_DIMENSIONALITY_RESULTS.md`.)*

**(s20) STL concordance: does visual structure match the official typology?** Yes, well above
chance, and the signal is **low-rank** (it lives in the first few "ruler" dimensions):

| Backbone | Cluster↔STL **AMI** (vs null) | kNN STL-purity (obs / null / chance) | Perceptual edges vs STL boundaries (lift) |
|---|---|---|---|
| 7B (`native4096`) | **0.148** (null 0.045) | 0.42 / 0.29 / 0.07 | **2.44×** |
| ViT-H (`native1280`) | **0.151** (null 0.042) | 0.40 / 0.26 / 0.07 | **2.38×** |
| V-JEPA2 (`native1664`) | **0.082** (null 0.038) | 0.34 / 0.25 / 0.07 | **2.66×** |

The STL signal **peaks at very low rank** (the first 2–8 common-mode dimensions, η² ≈ 0.21 for
DINOv3), i.e. the expert typology aligns with the *dominant* landscape gradient, exactly the
low-dimensional continuum identified in §3.1–3.2. V-JEPA2 aligns with STL more weakly (consistent
with its cross-family distance) but still significantly, and its perceptual edges align with STL
boundaries the *most* strongly of the three.

### 3.5 Statistical bounds — how certain the numbers are, and how small an effect we could still have missed

*(Statistical-rigor extension `s21`–`s24` (pre-registered in `config/stats_extension_preregistration.yaml`)
plus the bias-robust intrinsic-dimension cross-check `s07m`; all landed 2026-06-10.)*

**Why this exists.** With 7.2 M spatially-clustered images, naive "n = 7,215,142" p-values would
wildly overstate certainty: nearby images largely repeat each other's information. This subsection
quantifies (a) how much *independent* information the data actually contains, (b) confidence
intervals for the headline numbers under spatially-honest resampling, (c) whether geography or
capture nuisance explains the embedding structure, and (d) the smallest discrete structure the
continuum verdict could have detected.

**(s23) Effective sample size: far fewer independent observations than images.** All eight
global-frame components are strongly spatially autocorrelated (Moran's I 0.22–0.72, all p = 0.01).
Under an AR(1) decorrelation model n_eff ≈ 1.2–4.6 M, but for the long-range components (variogram
ranges 62–119 km) a block-counting view collapses to **as few as ~16–23 effective blocks** (shrink
factors down to 2×10⁻⁶). Any claim resting on those long-range components has the statistical
weight of a few dozen independent regions: which is exactly why every inferential statement below
uses block-aware resampling, never naive counts.

**(s22) Spatial block-bootstrap 95% CIs (50 km cells; 200 label / 60 geometry resamples).**

| within-backbone | 7B | ViT-H | V-JEPA2 |
|---|---|---|---|
| STL AMI | 0.148 [0.145, 0.166] | 0.151 [0.147, 0.167] | 0.082 [0.083, 0.095]† |
| seed-ceiling AMI | 0.889 [0.886, 0.894] | 0.903 [0.900, 0.907] | 0.915 [0.913, 0.918] |

| cross-backbone (7.12 M aligned rows) | 7B × ViT-H | 7B × V-JEPA2 | ViT-H × V-JEPA2 |
|---|---|---|---|
| cross-partition AMI | 0.684 [0.681, 0.692] | 0.529 [0.525, 0.541] | 0.477 [0.474, 0.489] |
| ceiling-minus-cross gap | [0.213, 0.222] | [0.377, 0.390] | [0.427, 0.441] |
| CKA (debiased) | [0.896, 0.902] | [0.489, 0.503] | [0.439, 0.454] |
| SVCCA | [0.971, 0.972] | [0.911, 0.915] | [0.899, 0.904] |
| distance Spearman | [0.905, 0.912] | [0.487, 0.507] | [0.451, 0.474] |

Two readings. First, **every §3.2/§3.4 headline is stable under spatial resampling**: none of the
cross-model conclusions depend on which part of Switzerland the data comes from. Second, the
**ceiling-minus-cross gap excludes zero by a wide margin in all three pairs**: the partition
disagreement between models is statistically solid, not seed noise: models genuinely cut the
shared continuum in different places, exactly the "arbitrary cuts through a gradient" reading.
*(† The V-JEPA2 STL-AMI point sits just below its CI: a benign block-bootstrap shift: the point
estimate uses all images, while the CI distribution resamples whole 50-km cells.)*

**(s24) PERMANOVA: geography out-explains capture nuisance on DINOv3; V-JEPA2 fails this test.**
Distance-based variance decomposition, 5 replicate stratified samples × 999 permutations
(p = 0.001 throughout, including geography under *restricted* within-source permutations):

| factor (R², replicate mean) | 7B | ViT-H | V-JEPA2 |
|---|---|---|---|
| **geography** (50 km cells) | **0.068** | **0.082** | 0.043 |
| source / platform | 0.049 | 0.055 | **0.231** |
| season (capture date) | 0.019 | 0.019 | 0.098 |
| UGC flag | 0.016 | 0.020 | 0.073 |
| image type | 0.0007 | 0.0006 | 0.0013 |
| geography *within* source (restricted) | 0.068 | 0.082 | 0.043 |
| **verdict (pre-registered rule)** | **landscape-driven (5/5)** | **landscape-driven (5/5)** | **NOT confirmed (0/5)** |

On both DINOv3 backbones geography explains more embedding-distance structure than every capture
nuisance (including *within* a single source), so the visual field they represent is
**landscape-driven, not an acquisition artifact**. V-JEPA2 inverts the profile: capture source
explains R² ≈ 0.23 (~5× its geography share) and season ≈ 0.10 (this run uses the real projected
capture dates). Its geography share is still highly significant and survives the within-source
restriction: it *contains* the landscape field, but its representation is **dominated by
capture/source/temporal appearance**. That quantifies, in one table, why V-JEPA2 aligns with STL
more weakly (§3.4), shows a smoother field, and sits farther from the DINOv3 pair. The continuum
verdict (§3.1) is unaffected: it concerns the *shape* of the manifold, not what its variance loads
on, but V-JEPA2 should not be used as a stand-alone landscape representation.

**(s21) Equivalence / minimum detectable effect: how discrete could the landscape still be?**
On the registered synthetic battery the full verdict suite detects K = 8 equal-mass discrete modes
down to a separation of **14.1 noise-sd** (detection bracket [7.9, 14.1]; the H0 instrument alone
resolves [4.7, 7.9]). Battery n = 150 k ≤ real n = 7.2 M, so real-data detection power is at least
battery power: the bound is conservative. The pre-registered equivalence statement: **any
comparable discrete structure in the real corpus, if present, is at least ~14× less separated than
the regime our instruments demonstrably detect.** (Scope: equal-mass, isotropic modes;
unequal-mass / anisotropic structure is not covered by this bound.)

**(s07m) Bias-robust intrinsic dimension: higher than first reported, which *strengthens* the
continuum.** Three estimators from independent families, certified on a matched-n known-answer
battery (DANCo resolves true dimensions up to **40** at our sample size; estimates converged across
an n-sweep 2 k → 20 k):

| estimator | 7B | ViT-H | V-JEPA2 |
|---|---|---|---|
| neighbour-MLE (s07j Levina–Bickel) | 11.7 *(saturated)* | 12.2 *(saturated)* | 11.0 *(not saturated)* |
| Eckmann–Ruelle resolution ceiling | 13.7 | 13.7 | 13.7 |
| **DANCo + PH-dim consensus** | **24.6** | **20.1** | **12.3** |
| Fisher-separability (loose upper bound) | 25.6 | 37.0 | 22.8 |
| **defensible estimate** | **~25 (24–27)** | **~20 (20–24)** | **~12–13 (12–16)** |

The earlier ~7–13 readings were neighbour-MLE estimates **pinned at the Eckmann–Ruelle resolution
ceiling** (~14): a documented saturation artifact, not a measurement. V-JEPA2 is the honest
counter-case: its neighbour-MLE was *not* saturated, so its low ~12–13 is real, not corrected.
A ~2× higher intrinsic dimension means *more* continuous degrees of freedom: harder, not easier,
to carve into discrete types: reinforcing §3.1.

---

## 4. What it all means

1. **Switzerland's visual landscape is a low-dimensional continuum.** Discrete "types" are useful
   labels on a gradient, not natural kinds, and this is true across three independent models,
   including a different model family. This is the central, robust result.
2. **The continuum is real and geographic, not a coverage artifact.** Distinctiveness, perceptual
   edges, and typology alignment all beat coverage/permutation nulls and reproduce across models: 
   and PERMANOVA shows geography out-explains every capture nuisance on both DINOv3 backbones
   (V-JEPA2 is the documented exception: nuisance-dominated, §3.5).
3. **The official STL typology captures the dominant gradient**, but the underlying reality is
   continuous and scale-adaptive: finer or coarser "resolutions" are equally valid cuts.
4. **Counting discrete signatures is the wrong question;** characterizing the axes and the
   modes-within-the-gradient (the WS3 interpretation layer) is the right one.

---

## 5. How the analysis was kept honest

- **Known-answer validation.** Every verdict instrument is first run on synthetic data with a
  known answer; the continuum/archipelago stack correctly labels true blobs as discrete and a true
  continuum as continuum before being trusted on real data.
- **Full-data, no shortcuts.** Topology, intrinsic-dimension, and clusterability probes run on all
  7.2 M points: never a subsample. No dense all-pairs matrices.
- **Audit & repair trail.** A scientific-validity audit (`results_1_audit.md`) found and fixed
  seven methodology issues (F1–F7) plus a serious **cross-backbone alignment bug (F8)** that had
  understated cross-model agreement ~13× (AMI 0.05 → **0.68** after repair). All pre-repair
  cross-backbone numbers are void; current numbers run through a verified row-map.
- **No representation is promoted.** PCA/UMAP/PaCMAP are diagnostics only; the canonical result is
  the raw-embedding clustering.
- **Spatially-honest inference.** No naive n = 7.2 M p-values anywhere: effective sample size is
  audited (Moran's I / variogram / blocks), every headline carries a spatial block-bootstrap CI,
  the landscape-vs-nuisance test uses restricted permutations, and the continuum claim is bounded
  by a pre-registered minimum-detectable-effect statement (§3.5; pre-registration:
  `config/stats_extension_preregistration.yaml`).

---

## 6. Honest limitations

- The **discrete-signature count** is threshold-dependent (§3.3): we report the curve, not "1".
- The **soft-mixture** raw 0%-ambiguity figure was a high-dimensional artifact; the
  temperature-calibrated value (~89–98% of points in transition zones) is the correct one and
  supports the continuum.
- The **UMAP/PaCMAP** baseline that exists was compressed (pca1024-fronted) and 7B-only; a
  genuinely-raw nonlinear-DR baseline is coded but de-prioritized (diagnostic only).
- **V-JEPA2** aligns with geography/STL more weakly than the DINOv3 models (expected for a
  cross-family representation): still significant, but the strongest claims rest on DINOv3. The
  PERMANOVA decomposition (§3.5) makes this concrete: V-JEPA2's variance is dominated by capture
  source (R² ≈ 0.23) and season (≈ 0.10) over geography (≈ 0.04), so it corroborates the continuum's
  *shape* but is **not** a stand-alone landscape representation.
- The **bidirectional model** (image ↔ location field) is now **trained through phase-6**
  (2026-07-09, model of record `bidirectional_model/checkpoints/phase6_structured/best_val_nll.pt`,
  the checkpoint the webapp Predict view serves). On a leak-free spatial-block split the
  landscape-vs-coverage test is **GO**: image-conditioned location density beats the coverage prior
  by **+1.14 nats (raw embedding) / +2.0–2.1 nats (trained joint sphere; +2.08 at phase-3, +2.00
  saturated at phase-4)**, and the density head's exactly-evaluable gain is **+1.66 nats** at
  phase-6 (75.9% of queries positive; phase-4/5 gave +1.73 / +1.78, so the figure is flat across
  training generations), confirming the field is landscape-driven, not coverage-driven.
  Image→location is deliberately coarse (median modal error ~20 km, surfaced in Predict as the
  location field's top mixture modes). The earlier phase-2 figures (1.741 nats, i2c@1 0.339) were a
  spatially-leaky split, corrected by the 2026-07-06 audit (§7; `results_1_audit.md` F11). None of
  the clustering results above depend on the model.

---

## 7. Status — what is settled vs. still running (as of 2026-07-09)

> A completion *marker* on disk does **not** mean a lane finished cleanly; the items below are
> health-verified (outputs present, exit code 0, no outstanding failures), not marker-trusted.

**Settled / verified:**
- Continuum verdict (4 instruments) on all three backbones: **final**.
- Cross-backbone AMI 0.68 + shared geometry; cross-family V-JEPA2 ladder: **final**.
- Candidate threshold-dependence + c110↔c93 correspondence: **final**.
- Axis atlas (**32 axes**, named; axes 1–16 reproduce the registered v1 exactly) + persistence atlas
  (13 STRONG/23 MODERATE): **final** (VLM naming refreshed from QC-cleaned samples 2026-07-04; §3.4).
- WS1 localizability (s15), gradient/edges (s16), global frame (s18), unit geometry (s19), all
  three backbones: **verified**.
- s19 cross-scale nesting, **all three backbones** (7B nesting completed 02:19, matching ViT-H/V-JEPA2:
  adaptive but not cleanly nested): **verified**.
- STL concordance (s20), **all three backbones**: **verified** (V-JEPA2 final AMI **0.082**, vs
  null 0.038; the ~0.082 preliminary is confirmed).
- **Parity fold-in complete (2026-06-09 ~02:00)**: V-JEPA2 `pca1024` regenerated clean; `s07e` ×3
  rebuilt every cross-method consensus over **15 labelings** (the silently-dropped vjepa2:pca1024
  tier is restored across 7B/ViT-H/V-JEPA2); `s20` ×2 refreshed over the final label set: **verified**.
- **WS1/WS2 Tier-1 fully complete + `s07k` scale-sensitivity ×3 (2026-06-09 ~02:40)**: the continuum
  verdict is robust across **168–210 parameter combinations** per backbone (0 archipelago; V-JEPA2
  unanimous), and H0 reads continuum across all `min_samples`: **verified** (see §3.1).

**The strict-sequential finish-all driver is ✅ COMPLETE** (`FINISH_ALL_DONE.marker`, 2026-06-10
07:19; `graph_pipeline/_finish_all_sequential.sh`, systemd unit `finish-all`). The earlier parallel
self-healing lanes were **killed for mis-sequencing + GPU-contention crashes** (forensics:
`results_1_audit.md` F9); this driver ran **one GPU job at a time**, artifact-gated, in order: all
rc=0:
- **PARITY ✅ DONE** and **WS1/WS2 ✅ DONE** (both in Settled, above): vjepa2 `pca1024` → `s07e` ×3
  → `s20` ×2 → 7B `s19` nesting → `s07k` ×3.
- **WS3 VLM characterization ✅ DONE (07:19)**: two-model captioning (Qwen3.5 + Gemma-4-E4B) over the
  cached archetype images (axis poles + communities: the continuum has no discrete "modes" to
  caption); final pass rc=0, QA **PASS** (garbage=0, cuda=0, good_frac=1.00 both models), **18,061**
  good captions → **`characterization.json` = 76 archetypes, 2 models** *(superseded by the
  2026-07-04 QC-cleaned refresh below: 300 parts / 109,441 captions)*.
- *(The driver also re-ran `s14` on all three backbones, so the candidate-signature masters
  postdate the parity/WS refresh; the threshold-dependent §3.3 verdict is unchanged.)*

**Newly settled (2026-06-10):**
- **Bias-robust intrinsic-dimension cross-check (`s07m`): ✅ DONE + battery-certified** (`S07M_DONE.marker`).
  DANCo + Fisher-separability + persistent-homology dimension, with a matched-n known-answer battery
  and an estimate-vs-n sweep (both converged). Corrected ID: **~25 / ~20 / ~13** (7B / ViT-H / V-JEPA2),
  a ~2× upward correction of the Levina–Bickel neighbour-MLE under-read for the DINOv3 backbones
  (TwoNN, which reads ~40–50% hot on curved supports, stays an upper indication only; see §3.1, §3.5).
- **Statistical-bounds extension (stats-ext: `s21`–`s24`): ✅ DONE, all numbers in §3.5** (landed
  ~12:32; health-gated on **artifacts**, all 16 outputs present, every current step rc=0). One nuance:
  the lane's own marker reads `.FAILED` because its ledger retains the *historical* s24 V-JEPA2
  failure (a missing `capture_date` column, root-caused and repaired via a validated 98.5%-confident
  projection onto the V-JEPA2 manifest); the repaired s24 was re-run standalone after the lane exited
: **rc=0, verdict "NOT confirmed landscape-driven" (0/5)** with the *real* season factor, the
  cross-family caveat now quantified (§3.5).
- *(The earlier `finish-all` completion, parity fold-in, WS1/WS2, and VLM characterization entries
  above are unchanged and remain final.)*

**Newly settled (2026-06-12, this refresh):**
- **Stage B patch-grounding: ✅ DELIVERED, health-gated** (service rc=0, aggregate rc=0, both
  caption files complete, failure monitor clean). 22 resilient abort+resume passes on the no-ECC
  5090 (Jun 10 11:16 → Jun 12 14:12; passes 1–21 rc=1 by design) produced **183,023 grounded
  region captions** (Gemma 91,787 / Qwen 91,236 part-attributed) over the 10,039 cached archetype
  images: cross-backbone patch tokens + attention surgery → per-image 4-signal saliency
  (axis|A|B|C) → region crops captioned by both VLM labs. Synthesis `region_parts_summary.json`
  (85.7 MB): **76 parts**: 32 axis poles, 36 communities, 8 ViT-H mode candidates (the 7B mode
  set is empty per the certified gap verdict: continuum). Mean cross-backbone region agreement
  **0.42** (axis poles 0.44, communities 0.42, modes 0.37); ~61–69% of per-image attention mass
  is not shared across backbones: the same continuum read through substantially different
  attention deployments, consistent with the s07l four-quadrant verdict.

**Newly settled (2026-07-04 → 2026-07-09):**
- **VLM characterization refresh: ✅ COMPLETE, health-gated (2026-07-04).** The whole interpretation
  layer was re-named from **QC-cleaned** samples after the v1 16-axis names proved
  capture-artifact-contaminated (§3.4; `results_1_audit.md` **F10**): a **32-axis atlas** (axes 1–16
  reproduce the registered v1 exactly), 300 parts, **109,441** good captions, Stage B re-grounded on
  the 32-axis projectors (**136,215** region captions, cross-backbone agreement 0.430, superseding
  the v1 76-part / 183,023 Stage B), consensus concepts (`pole_terms.json`, 287 parts), and a
  lens/distortion audit finding **no radial signature in any provider**.
- **WS3d causal-ablation gate: ✅ DELIVERED (2026-07-08).** The causal guard on the VLM-derived
  names ran overnight (auto-fired behind the bidirectional chain; 57,458 DINOv3-7B ablation
  forwards; pre-registered ImageNet-mean fill vs matched-area random-translated-mask controls;
  Wilcoxon + one BH family): **arm 1: 20/32 axes SALIENCY_CONFIRMED** (Stage-B attributed
  regions are causally load-bearing; axis08 0.56σ, axis05 0.45σ, axis31 2.19σ; the remainder are
  mostly the finer high-index axes, axis28 underpowered), **arm 2: 69 of 296 powered concept
  tests CAUSAL_CONFIRMED (23%)** at median effect **0.47σ**, median specificity **4.1×**;
  **50/125 poles carry ≥1 causally confirmed defining concept** (top survivors: axis31+
  field/agricultural ≈2.5σ, ica11+ mountainous 3.4σ, ica14+ forest 3.2σ, ica28+ architecture
  2.0σ). 185 terms NOT_LOCALIZABLE (global-form vocabulary: outside the region gate by design);
  227 localized concepts did **not** beat random removal: descriptive, not causal: the
  distinction the gate exists to draw. Blur-fill sensitivity r=0.71 (11/71 flips). Verdicts are
  merged into `pole_terms.json` (`causal` fields + per-concept `causal_*`;
  `scripts/one_off/merge_ws3d_causal.py`); full tables `graph_pipeline/outputs/ws3d/ws3d_report.md`.
  The **Rodewald expert-term request is drafted and send-ready**
  (`RODEWALD_TERM_REQUEST_DRAFT.md`) for the WS3b scoring phase.
- **Bidirectional model: ✅ TRAINED through phase-6 (2026-07-09).** The field went phase-2 → audit →
  phase-3 → phase-4 (field recipe, 2026-07-06) → phase-5 (`phase5_arch`, architecture aux,
  2026-07-08) → **phase-6 (`phase6_structured`, 2026-07-09), the served + evaluated model of record**
  `bidirectional_model/checkpoints/phase6_structured/best_val_nll.pt`. The 2026-07-06 audit
  (`bidirectional_model/AUDIT_2026-07-06.md`; test suite **118 green**) found the phase-2 train/val
  split was **spatially leaky**: ~61% of rows share a 50 m cell with another burst, so co-located
  captures leaked across it, inflating phase-2's i2c@1 0.339 / §6.3 1.741 nats (both **leakage
  artifacts**; `results_1_audit.md` F11). On the fixed **buffered spatial-block split** the §6.3 test
  is **GO: +1.14 nats raw / +2.08 trained (phase-3; the phase-4 joint probe reads +2.00, saturated)**.
  Field metrics are flat across generations, which is the point that the field is real and stable:
  the phase-6 density head beats the coverage prior by **+1.66 nats** (exact MDN density, 75.9%
  positive; phase-4/5 gave +1.73 / +1.78), localizes the modal coordinate to a **median 20.3 km**
  (P<25 km 56.0%), cluster-acc 0.83, honest val i2c@1 ≈0.03 (~70× chance), spread↔localizability
  −0.40, edge survival +0.15 (`bidirectional_model/eval/deliverables/field_deliverables_phase6.md`);
  density calibration (HPD cov@90 0.687) is the standing open item. What phases 5–6 add over phase-4
  is not field performance but the deliberate texture/architecture channels (next section), realized
  as structured subspaces of the joint sphere rather than the whole-scene texture aux (which
  explained only ~12% of its null out-of-block and was dropped).

**Newly settled (2026-07-09): the drowning question closed, archetype granularity resolved:**
- **Drowned-archipelago synthetic certification: ✅ CERTIFIED.** A true 8-blob archipelago in a
  16-D signal subspace under a 7B-spectrum-matched nuisance tail is still detected by H0, Leiden and
  the s07g verdict at the real data's own tail/signal ratio (τ≈2.1); HDBSCAN-EOM alone is marginal
  there (consistent with its established behavior). Pre-stated certification row: PASS. See §3.1.
- **Signal-subspace (`axes32`) re-run: ✅ COMPLETE.** The full clusterability chain re-run inside
  the registered 32-axis space (identity-gated) finds 0/3 discreteness instruments fire: H0 is
  *more* connected than the raw space, not less: while signal-space Leiden still agrees with the
  native partition at AMI 0.59, showing the ridges (not the gaps) survive the move to signal-only
  coordinates. See §3.1.
- **Archetypal-analysis K-sweep: ✅ COMPLETE.** K=48 (the default since the archetype layer
  shipped) was never swept; K=8…128 with a pre-stated held-out kneedle rule finds no natural K.
  Random-anchor convergence and nested vocabulary across K both independently corroborate the
  continuum reading. K=48 stays, now as a documented convention. See §3.3.

**In flight / next:**
- **Texture/architecture deliberate-signature channels: largely DELIVERED (2026-07-09), by a
  different route than first planned; refinements in flight.** The original plan stapled re-extracted
  `v_texture` / `v_arch` descriptors onto `z_img` as a λ-knob reduction tag. That route was closed:
  the direct-appearance `v_texture` descriptor reached only ~1.4% coverage, and diagnostics showed
  the building and vegetation content is *already inside* `z_img`. The adopted approach carves the
  learned joint sphere into **structured subspaces** instead: phase-6 (`structured_sphere`) supervises
  a vegetation block (dims 0–31) and an architecture block (32–79) to hold that content, with the
  architecture block masked to building-present frames and made **source-invariant by a
  gradient-reversal adversary** (the raw architecture axis had split by capture source). The
  architecture-style subspace, orthogonal to vegetation, carries strong regional signal:
  **canton-lift 3.66×** (48-d, 25k building frames, co-located <1 km excluded). Building year remains
  the strongest beyond-geography aux target (skill 0.24–0.33). Still in flight: the phase-6b/6c
  refinements (learned block weights, source-residualized targets) are trained but not yet evaluated.
  Canonical clustering untouched throughout.
- **⭐ Image-level known-answer control** (spec'd 2026-07-03): the next validation: certify that the
  embedding + graph *transduction* maps a genuinely-discrete image corpus to an archipelago the
  instruments detect. Not yet run.
- **Density calibration** for the bidirectional field (HPD cov@90 0.687 → 0.90 nominal): open.

---

## 8. Where the numbers live (source files)

- Run-level detail & method: `pipeline_run_summary_1.md`, `methods_summary.md`, `overview.md`
- Forensic audit (F1–F11, incl. F10 VLM capture-artifact contamination + F11 bidirectional split leak): `results_1_audit.md`
- WS1/WS2/WS3 structure probes: `embedding_structure_experiment.md`, `future_work.md`;
  scale-vs-dimensionality companion: `WS1_SCALE_DIMENSIONALITY_RESULTS.md`
- Statistical bounds (§3.5): `graph_pipeline/outputs*/stats_ext/` (`neff_audit_*`,
  `bootstrap_ci_within_*`, `bootstrap_ci_pair_*`, `permanova_*`, `mde_equivalence.*`),
  pre-registration `config/stats_extension_preregistration.yaml`; corrected intrinsic dimension:
  `graph_pipeline/outputs*/id_extra_native*.json` (s07m)
- Bidirectional field deliverables (phase-6 density gain, mode localization, calibration,
  heatmaps): `bidirectional_model/eval/deliverables/field_deliverables_phase6.md`; audit + phase
  outcomes: `bidirectional_model/AUDIT_2026-07-06.md`; the architecture/vegetation subspaces:
  `graph_pipeline/outputs/subspaces/style_geography.md`
- Test-architecture index (every probe + result, one file): `TEST_STRUCTURE_AND_RESULTS.txt`
- Per-backbone outputs: `graph_pipeline/outputs/` (7B), `outputs_vith16plus/` (ViT-H),
  `outputs_vjepa2/` (V-JEPA2), e.g. `localizability_report.json`, `gradient_report.json`,
  `ws1_global_frame_report.json`, `ws1_unit_geometry.parquet`, `stl_concordance_report.json`,
  `cross_method_consensus.parquet`, `axis_atlas/`, `persistence_atlas/`.
- Drowning-question closure (§3.1, 2026-07-09): `graph_pipeline/outputs_synthetic/synthetic_validation_report_drowned.{json,md}`
  (T2, spectrum-matched synthetic sweep) and `graph_pipeline/outputs/axes32_battery_report.{json,md}`
  (T1, signal-subspace re-run); spectrum `graph_pipeline/outputs/spectrum_7b_sample_eigs.npy`.
- Archetype K-sweep (§3.3, 2026-07-09): `graph_pipeline/outputs/archetypes/k_sweep/report.json` +
  `varexp_curve.png`.

---

## 9. Glossary

- **Embedding / backbone**: a vision model's numeric "fingerprint" of an image; the backbone is
  the model that produces it (DINOv3 7B, DINOv3 ViT-H, V-JEPA 2).
- **kNN**: k nearest neighbours (the k most visually-similar images).
- **SNN-Jaccard graph**: a graph linking images by how much their neighbour lists overlap.
- **Leiden community**: a densely-connected group found in that graph; our "candidate signature".
- **AMI / ARI**: Adjusted Mutual Information / Adjusted Rand Index: chance-corrected agreement
  between two clusterings (1 = identical, 0 = chance).
- **CKA / SVCCA / Procrustes**: measures of how similarly two models geometrically arrange the
  same images (1 = identical arrangement).
- **Intrinsic dimension**: the true number of degrees of freedom the data varies along
  (bias-robust estimate ~13–25 depending on backbone; the older ~7–13 was a neighbour-MLE
  under-read, corrected in §3.1), regardless of the nominal vector size.
- **Dip test**: tests whether a distribution is single-peaked (unimodal) or multi-peaked.
- **Persistent homology (H0)**: counts how many genuinely separate connected pieces the data has.
- **Gap statistic (V2, density-mode persistence)**: counts persistent density *peaks*; 0 = continuum.
- **HDBSCAN / soft-mixture / k-means**: density / probabilistic / centroid clustering paradigms
  run as co-equal cross-checks to Leiden.
- **STL**: *Landschaftstypologie Schweiz*, Switzerland's official expert landscape typology
  (39 types here), used as external ground truth.
- **LABES**: BAFU's landscape-monitoring socio-environmental indicators (joined per image).
- **η² (eta-squared)**: fraction of variance a grouping explains (effect size).
- **Nugget**: in a variogram, the very-short-range variance (noise floor); lower = smoother field.
- **Moran's I**: a measure of spatial autocorrelation (0 = spatially random, 1 = perfectly clustered);
  high values mean nearby images repeat each other's information.
- **Effective sample size (n_eff)**: the number of *independent* observations the spatially-correlated
  data is worth; here audited per component (AR(1) and block views, §3.5).
- **Block bootstrap**: resampling whole 50-km spatial cells (not single images) so confidence
  intervals respect spatial dependence.
- **PERMANOVA**: permutation-based variance decomposition of embedding distances over factors
  (geography vs. capture nuisances); "landscape-driven" = geography out-explains every nuisance.
- **§6.3 test (landscape-vs-coverage)**: the bidirectional model's pre-registered go/no-go
  (numbered after `overview.md` §6.3): image-conditioned location density must beat the image-free
  coverage prior ("where the vehicles drove"); GO on the leak-free split at +1.14 nats raw.
- **MDE / equivalence bound**: the minimum detectable effect: the smallest discrete structure the
  verdict instruments demonstrably detect (separation ≥ 14.1 noise-sd); anything present but smaller
  is below that bound, per the pre-registered equivalence statement (§3.5).
- **Continuum vs archipelago**: a smooth gradient vs. well-separated discrete islands; the central
  question of this study, answered: **continuum.**
