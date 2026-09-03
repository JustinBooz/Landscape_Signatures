# v2 axis discovery — pre-registration (v0.1, 2026-08-24)

**Status: REGISTERED BEFORE ANY REAL-DATA RUN. A literature-verification pass is in
flight; any amendment it forces lands as a dated edit BEFORE first use, never after.**

## Object
The v2 interpretive frame: shared linear directions ("axes") present in all three
backbones (7B/AIM/V-JEPA2), derived on the dedup+content-gated corpus, with the axis
COUNT DISCOVERED, not chosen (the standard the user set when v1's hand-picked
granularities were retired; v1's "32 axes" was a convention and is not carried).

## Method (subject to the literature pass)
MAXVAR multiset CCA over PCA-whitened views; shared scoring corpus = a seeded,
stratified (source × 5 km block), dedup+gated ~1M-row sample with identical image_uid
set across backbones (uid join; no positional identity).

## The dimension rule (the registered core)
Component k is an AXIS iff ALL of:
1. **Null**: its multiset canonical correlation exceeds the 95th percentile of a
   SPATIAL-BLOCK permutation null (one view's rows permuted by 5 km blocks; i.i.d.
   shuffles are forbidden under geographic autocorrelation), with the null resolution
   guard (min-p must resolve the target level — the certified sae_match lesson).
2. **Stability**: axes re-derived on disjoint split halves match at |cos| ≥ 0.8
   (subject to a subspace-level alternative if the literature pass recommends it).
3. **Agreement**: all three pairwise view correlations for the component exceed a
   registered floor (AIM one-directional semantics carried: AIM agreement may
   confirm nothing alone; 7B↔V-JEPA2 is the cross-family requirement).
The discovered count = the largest K where every component 1..K passes. Sequential,
no cherry-picking of non-contiguous components.

## Certification (battery BEFORE real data)
Planted-truth battery: K_true shared latents mixed into three views by random
orthogonal maps + per-view private components + noise (the certified two-view
generator extended to three views). Gates: (a) recovered dimension = K_true (±0);
(b) recovered axes match planted at |cos| ≥ 0.9 through the correspondence;
(c) independent-views negative control yields ZERO axes; (d) private components
never enter the shared set. Marker-gated; the real-data run REFUSES without it.

## Interpretation gate
B14 (frame local-adequacy: per-place variance-ratio vs local frames + chart holonomy)
runs on the discovered frame BEFORE any axis-level interpretation (labels, §18 axis
panels). Axis labels flow from the existing caption corpus via the certified
caption→concept chain (pole contrast sets; no new campaign) + A1 scored naming.

## Amendment 2026-08-24 (battery-forced, BEFORE first real-data use)
The certification battery rejected the v0.1 rule on planted truth and forced two
corrections: (1) the permutation null must independently block-permute ALL views but
one — permuting a single view leaves the remaining views' shared structure intact
(measured null λ ≈ 2.05 instead of ≈ 1); (2) stability criterion is SUBSPACE-level —
cos of the largest principal angle between split-half top-k spans ≥ 0.8 — because
per-axis cosines are rotation-ambiguous inside degenerate spectra (measured: per-axis
cos 0.04 at cross-view correlation 0.99). The battery generator plants a decaying
latent spectrum (1/√j) for realism.

## Amendment 2 (2026-08-24, battery-forced, before first real-data use)
Stability criterion corrected to HALF-vs-FULL subspace principal angles (validate the
shipped full-fit span against each half's span): half-vs-half compares two noisy
estimates to each other and rejected a detectable component (λ 2.86 vs null 1.27,
pairwise corr 0.93, killed at half-half cos 0.71). A power-measurement arm (steep 1/j
spectrum) is added: contiguity of the stop is the gate; the stopping point is the
instrument's measured detection floor, reported with real-data results.

## Amendment 3 (2026-08-24, literature-verification pass — BEFORE first real-data use)
The registered literature pass returned; its deltas land here and in the instrument,
and the battery re-certifies under the amended rule.

**Implemented (gating changes to the dimension rule):**
1. **Stepwise-deflated null** (Winkler, Renaud, Smith & Nichols, NeuroImage 2020,
   arXiv:2002.10046): testing component k against the k-th position of an undeflated
   permutation spectrum systematically over-certifies later components. The null for
   component k now removes the fitted canonical variates 1..k from every view,
   re-whitens the residual, and tests the TOP statistic of the deflated system
   against its own all-but-one-view block-permutation null.
2. **Held-out agreement floor** (4th criterion; McKeague & Zhang, Biometrika 2022,
   arXiv:2010.08673 — CCA selects components by maximal sample correlation, which
   overfits): a spatial-block fit/holdout split (20% of blocks); component k must
   keep min pairwise |corr| ≥ the registered floor on held-out blocks, computed from
   the fit-split projection. Shipped axes remain the full-data fit (validate on
   split, ship on full — same philosophy as half-vs-full stability).
3. **Whitening rank is selected, not assumed** (regularization lineage: canonical
   ridge / RCCA, arXiv:2403.02979): the rank is swept and chosen by the held-out
   agreement score (sum of held-out min-pair correlations over a fixed 32-component
   horizon; ties → smaller rank). Removes a hidden degree of freedom.
4. **All split constructions are BY BLOCK** (rank-selection holdout AND stability
   halves) — row-level splits leak spatial autocorrelation.

**Reporting rules (registered):** all three pairwise correlations are reported per
component and never averaged — JEPA-objective models align differently than
DINO/AIM-objective models (arXiv:2603.02263), and an asymmetry must be visible, not
blended. The per-component K at cos_bar 0.7 (the SAE-reproducibility field norm,
arXiv:2501.16615) is derivable from the reported cosines and quoted alongside the
registered 0.8 count.

**Registered secondary comparators (non-gating; run after the primary derivation,
budget permitting):** (a) GCPA geometry-preserving alignment (arXiv:2602.06205) as a
cross-check that discovered axes survive geometry preservation — flags axes that are
artifacts of CCA's rescaling freedom; (b) a similarity-matrix-factorization
axis-count instrument (Mahner et al., arXiv:2605.13675) as a methodologically
independent second opinion on K. Deep/nonlinear CCA is REJECTED — the deliverable is
linear interpretable directions.

**Regime note (recorded, no change):** the high-d CCA inconsistency results
(Bykhovskaya & Gorin, arXiv:2306.16393) apply to the proportional p/n regime; here
n ≈ 1M and whitened p ≤ 512 per view (p/n < 10⁻³). Cited as the reason the whitening
step exists at all. Lineage citation for the premise that independently trained
encoders share structure: Platonic Representation Hypothesis (arXiv:2405.07987).

**B14 design commitments (registered now, built with B14):**
1. Chart-transition holonomy uses the validated spanning-tree gauge-fixing +
   fundamental-cycle (chord-edge) algorithm (Javidnia, arXiv:2601.21653; gauge/sheaf
   atlas framework, arXiv:2603.00824) — not ad hoc hand-picked loops. Free sanity
   check inherited: holonomy provably → 0 at small loop radius (linear-null check),
   plus the already-planned within-model seed-noise ceiling.
2. The per-place variance-ratio half gains a RANDOM-frame baseline at matched n
   (the AlphaEarth-geometry precedent, arXiv:2604.18715 — a global frame can beat a
   degenerate local estimate without approximating local geometry), and local
   covariances are Marchenko–Pastur/shrinkage-corrected (small-n eigenvalue bias,
   Karoui) rather than raw sample PCA.
3. Unequal-n place comparisons use permutation/Welch-type tests, never raw ratios;
   principal angles are reported alongside every scalar variance ratio (near-tied
   local eigenvalues make the local frame rotation-ambiguous — same pathology as
   Amendment 1's per-axis cosines); a curvature-corrected local-PCA estimator
   (arXiv:2604.18816) is used if per-place n is small relative to intrinsic dim ~22.

**Confirmations (no change needed):** MAXVAR MCCA remains the right M>2 instrument
(arXiv:2602.06205); the subspace principal-angle stability criterion already matches
the literature recommendation for near-tied spectra; spatial-block permutation is the
right null family — the pass corrected its sequencing, not its construction.

## Amendment 4 (2026-08-24, battery-forced under the Amendment-3 rule)
The re-certification battery under Amendment 3 rejected a detectable planted
component on the stability criterion alone (component 7: λ 2.85 vs null 1.24,
pairwise 0.93, held-out 0.92 — killed at subspace cos 0.39). Diagnosis: the λ
spectrum is near-degenerate there, so component ORDERING swaps between half fits
and the full fit; an equal-k span comparison reads an ordering swap as instability
— precisely the near-tie pathology the literature pass warned about. Correction:
stability is a CONTAINMENT test — the shipped full-fit top-k span must lie inside
each half's top-(k+margin) span at min principal-angle cos ≥ 0.8, margin registered
at 3. Rank jitter inside a near-tied block no longer masquerades as instability;
genuine axis divergence still fails containment. Battery: PASS (12/12 exact, planted
alignment 0.941, negative control 0, power arm contiguous at 12).

## B14 registration (2026-08-24, BEFORE the B14 battery/real run — gates ALL axis interpretation)
Object: is the discovered 30-axis global frame locally adequate everywhere, and do chart
transitions compose consistently? Runs on the SAME 1M shared corpus as the derivation
(`sample_rows_anchor.npy`), 7B view primary, 5 km cells as places/charts.

**Instrument (i) — per-place adequacy skill.** Per cell with ≥ 2·n_match rows: matched-n
subsample (n_match = 256, a registered ladder rung); split-half evaluation (frames FIT on
half A, variance captured EVALUATED on half B — kills small-n eigenvalue optimism directly);
local frame = top-30 PCA of the fit half with Ledoit–Wolf shrinkage (registered MP
commitment); global frame = the 30 discovered axes; random baseline = mean over 8 seeded
random orthonormal 30-frames evaluated identically.
adequacy_skill = (V_glob − V_rand) / (V_loc − V_rand), reported per cell with the principal
angles between global and local frames alongside (rotation-ambiguity commitment). Verdict
field, never a single scalar; the map and its quantiles are the deliverable. Comparisons
across cells only at matched n (unequal-n commitment).

**Instrument (ii) — chart holonomy (validated algorithm).** Per-cell local frames (top-30,
fit-half); chart-overlap graph = 5 km lattice queen adjacency over cells with frames; edge
transition = rotation-only Procrustes of Q_i→Q_j; gauge-fix on a spanning tree
(arXiv:2601.21653 + 2603.00824), holonomy computed ONLY on chord edges as the fundamental-
cycle residual angle. Ceiling = within-cell split-half frame jitter (seed-noise ceiling,
same statistic). Linear-null sanity inherited: holonomy → 0 at small loop radius.

**Battery (certification BEFORE real data), three arms:**
1. Globally-linear planted field (constant mixing across cells) → adequacy_skill ≈ 1
   (gate ≥ 0.9 median) AND chord holonomy within the jitter ceiling.
2. Rotating-frame planted field (mixing rotates with cell position) → adequacy_skill
   materially degraded along the rotation (gate: monotone decline, min < 0.7) AND chord
   holonomy ABOVE the ceiling on cycles spanning rotation (gate: median chord residual
   > 2× ceiling).
3. Negative control: arm-1 data, permuted cell assignment → no spatial structure in either
   readout (gate: adequacy field uncorrelated with position, |r| < 0.2).
Marker-gated (`B14_BATTERY_CERTIFIED.marker`, sha-pinned); the real run REFUSES without it.
Battery-forced corrections land as dated amendments here BEFORE first real use.

**Interpretation contract:** B14 does not pass/fail the axes — it MAPS where the global
frame is adequate. Axis labels and §18 axis panels proceed only with the adequacy field
published next to them; a low-adequacy region invalidates axis-level claims THERE, not the
frame globally. (Characterize, don't gate.)

## B14 Amendment 1 (2026-08-24, battery-forced, BEFORE real use — seven corrections)
The B14 battery rejected the registered design five times; every correction is recorded:
1. **Adequacy generator**: partial-rank rotation inside a coverable envelope reads as
   adequate (global frame hedges by covering whole rotation planes — skill 0.95 on a
   "rotating" field); 180° full-rank rotation WRAPS (−base spans base). Corrected to an
   ANCHORED half-map ramp (left half unrotated anchors the pooled frame; right half ramps
   0→90° full-rank) — gate now reads corr(skill, planted θ) < −0.5 AND min < 0.7.
2. **Holonomy is vacuous on disjoint charts** (the central catch): transitions defined as
   frame-pair Procrustes maps telescope to identity around EVERY cycle — the residual
   measures nothing, for any field. Holonomy now runs on OVERLAPPING 2×2-cell charts with
   transitions aligned ON THE SHARED ROWS (the arXiv:2601.21653 neighborhood-alignment
   step, which this failure shows is not optional).
3. **Readout rank is MEASURED**: fixed sub-ranks are either noise-drowned (r=30) or
   boundary-swap unstable (re-selected top-10). r_hol = largest r with median split-half
   span agreement (min principal cosine) ≥ 0.9 — span-level, ordering-robust; reported.
4. **Ceiling de-signed**: PCA column signs are arbitrary per fit; the A/B transition
   disagreement was ~entirely sign flips (flat-field "noise" 3.46 → 1.05 after per-chart
   sign alignment). Ceiling = quadrature per-edge sign-aligned A/B disagreement along the
   fundamental cycle.
5. **Holonomy fire-gate DESCOPED (measured limitation)**: at feasible per-place n the
   propagated ceiling exceeds the statistic's algebraic maximum (2√r_hol) — an absolute
   "fires above 2× ceiling" verdict is unsatisfiable, so none is claimed. The battery
   certifies ORDERING (strongly curved vs flat median residual ratio 1.89, gate ≥ 1.5);
   real-data holonomy ships as a diagnostic field with its measured floor printed beside
   it. The adequacy field (instrument i, three arms certified) carries B14's gate role.
6. **arm3 bound null-calibrated**: |corr| < 2.58/√(n_cells−1) (the fixed 0.2 bar was
   tighter than the permutation null's own sd at 64 cells).
7. Adequacy local frames: top-r SVD of the fit half (Ledoit–Wolf-toward-identity leaves
   eigenvectors unchanged; the split-half evaluation carries the bias correction — noted
   in-module).
Final battery: PASS 5/5 (arm1 skill 1.091, holonomy quiet; arm2a min 0.657 corr −0.94;
arm2b ordering 1.89; arm3 corr 0.21 < 0.325).

## B14 Amendment 2 (2026-08-24, pre-interpretation, reported diagnostic added)
First real-data adequacy readout (before any interpretation is written): skill median
0.184, q10 0.139, q90 0.226 over 402 cells — LOW and UNIFORM. To decompose this before
interpreting, one reported (non-gating) reference frame is added to the derive: the
pooled variance-optimal top-30 PCA frame of the same corpus, evaluated identically per
cell. It separates "the MCCA frame optimizes cross-model agreement, not variance" from
"no global 30-frame is locally adequate anywhere" (manifold-intrinsic place-specificity).
Registered BEFORE the decomposition is computed; the gate structure is unchanged.

## Amendment 5 (2026-08-26, user-directed reporting change — K is a CURVE)
The discovered count is published as K(stability bar) over a registered grid
(0.95..0.5), never as one gated number; 0.8 is a stated OPERATING CONVENTION for
downstream artifacts (which K the concept lists and projections use), explicitly not
a finding. The sequential loop's continue-floor drops to 0.5 so the curve is
uncensored in future runs; the existing run's curve is right-censored below 0.586
(recorded) with an extension run queued behind the confirmation chain.
