# v2 pre-registration — falsifiable gates (v2 of this document)

**Registered 2026-07-14; amended 2026-07-15 (this rewrite), BEFORE any v2 embedding exists.**
The 2026-07-14 draft was found methodologically broken by the external audit
(`AUDIT_2026-07-15.md` V2-01/05/13/14/15/16/22: gates composition-unpinned and partially
unsatisfiable-or-vacuous, no spatially-matched null, unscorable named-structure and AMI clauses, no
decision layer). This rewrite fixes those defects; every change is logged in
`PREREG_AMENDMENTS.md`. Calibration inputs, all computed on **v1** data only:
`o2_source_purity_baseline.md` (+tables), `o2b_spatial_null.{md,json}` (spatially-matched chance),
`o3b_id_protocol.{md,json}` (pinned ID baselines), `confirmatory_holdout_r6.json` (holdout).
No v2 embeddings existed when any threshold below was set.

## 0. Scoring frame (fixes V2-01)

- **Evaluation corpus: every gate G1–G5 and G7 is scored on the M1 milestone** (D1): corrected core
  (google + apple + mapillary_pano, `crop_version=2`, fov90 variant) + re-extracted
  mapillary_sequence; v1 footprint, **no bing, no expansion**. M1 source marginal ≈
  google 0.466 · apple 0.280 · seq 0.219 · pano 0.036 (pre-attrition; re-derived from the realized
  M1 manifest at scoring time). Post-expansion (M3) compositions are *reported* against
  composition-matched expectations, never gated on absolute thresholds.
- **v1 baselines are recomputed at the M1 footprint** at scoring time (bing rows removed from each
  structure's composition, marginal renormalized) so baseline and outcome are like-for-like. The
  v1-composition numbers quoted below shift only slightly under this recomputation.
- **Chance reference = the spatially-matched null** (`o2b_spatial_null.py`, re-run on the M1
  manifest, seed 0): purely geographic structures (k=116 coordinate k-means cells; 71k- and
  150k-nearest-neighbour balls) scored with the identical machinery. v1 values: locked-fraction
  chance ≈ **0.016–0.017** (vs Leiden's observed 0.85), mean spatial-chance TVD **0.10–0.12**,
  AMI(cells, source) = **0.0237**. Absolute thresholds below are set relative to these — never
  below the null's own expectation (the 2026-07-14 G1 was; that was arithmetic error).
- **Backbone scope (unchanged by D17).** **Every gate G1–G7 is scored on the 7B backbone**
  (`STAGING.md` ladder) — gates measure *provider-locking of the interpretation structures*, which is
  a corpus property, not a backbone comparison. The 2026-07-15 swap of the v2 third backbone
  (vith16plus → **AIM-7B @224 native**; D17, amendment #3) therefore **changes no threshold, no
  population, and no scoring frame here.** Where the backbone trio *does* matter is the
  representation-generality reading of **G6**: the v2 trio is **DINOv3-7B (self-distillation) ·
  AIM-7B (autoregressive pixel) · V-JEPA2 (masked-latent)** — three *distinct SSL paradigms* rather
  than two DINOv3 sizes + JEPA, so a G6 continuum (or archipelago) verdict replicating across the
  trio is **objective-general, a strictly stronger claim** than v1 could make. Registered
  precondition: AIM's fields carry weight only after its **pre-registered frozen linear/kNN probe**
  (`PEER_BACKBONE.md §4`). **That probe RAN on 2026-07-15 and AIM did NOT clear the peer bar**
  (in-domain STL kNN: DINOv3 0.300 vs AIM 0.196 at chance 0.030; readout = the registered label-free
  mean-pool of blocks 14–19 — the 84.0%-headline attentive head is ImageNet-label-trained and is
  barred from study fields). **AIM therefore enters v2 as a deliberately-weaker robustness control,
  not a quality peer**, and its G6 evidence is registered **one-directional**: a continuum on AIM is
  *weak* evidence FOR generality (a low-fidelity encoder blurs structure and returns "continuum"
  almost regardless) and **may not be cited as positive confirmation**; persistent modes on AIM
  would be *strong* evidence AGAINST. The generality claim rests on **7B ↔ V-JEPA2**, with AIM as a
  falsifier. (Amendment #4; measurements `v2/aim_lane/*.json`.) Registered cost of the swap: no within-DINOv3-family
  **scale** control exists in v2, and v1's 7B-vs-vith AMI 0.68 has **no v2 counterpart** — both v2
  cross-backbone comparisons (7B↔AIM, 7B↔V-JEPA2) are cross-paradigm, so scale and objective are not
  separable in v2.
- **Definitions.** A structure is **provider-locked** iff `dom_frac ≥ 0.60` at M1 composition
  (max marginal 0.466, so the cutoff is meaningful); `dom_lift` and TVD-vs-M1-marginal are always
  reported alongside. Axis/ICA poles = 1% tails; archetypes = mixture argmax; communities =
  canonical Leiden reference config — all derived on M1 with the v1 recipes.

## 1. v1 baselines (the numbers to beat)

| family | mean pole/struct dom_frac | mean TVD | locked (≥0.60) | spatial-chance locked |
|---|--:|--:|--:|--:|
| MCCA axis poles (64) | 0.556 | 0.341 | 23/64 (36%) | ~1/64 |
| ICA axis poles (64) | 0.615 | 0.317 | 29/64 (45%) | ~1/64 |
| Archetypes (48) | 0.601 | 0.407 | 20/48 (42%) | ~0/48 |
| Leiden communities (116) | 0.858 (median 0.962) | 0.633 | 98/116 (85%) | ~2/116 |

Of the 98 locked communities the dominant-provider split is: **59 mapillary_sequence** (see §3
seq-residual clause) and **39 non-seq** (google 16, apple 9, pano 8, bing 6 → **33 after the bing
strike**). (Recomputed 2026-07-15 from `o2_source_purity_table.csv`; an earlier draft misquoted
61/37 — 61 is the seq-dominated count among all 116 communities at any dom_frac.)
**v1 AMI(Leiden, source) = 0.3407** (spatial floor 0.0237).

## 2. Registered gates

Pass values have two bands: **pass** = clear qualitative de-confounding; **chance-band** = full
dissolution (indistinguishable from the spatial null). Fraction rules are the gate; single named
sub-tests are reported individually, never silently aggregated (multiplicity: one results table
publishes every sub-clause outcome).

- **G1 — broad axis purity (M1).** Mean pole TVD: MCCA 0.341 → **< 0.17**, ICA 0.317 → **< 0.17**
  (chance-band ≤ 0.13; spatial-chance mean 0.110). Mean pole dom_frac: MCCA 0.556 / ICA 0.615 →
  **< 0.50** (spatial-chance mean 0.471 — the old <0.45 target sat below chance and is void).
  Locked-pole count: MCCA 23 → **≤ 8/64**, ICA 29 → **≤ 8/64** (chance-band ≤ 4; binomial q95 at
  the 0.016 null rate ≈ 3/64).
- **G2 — the named high-lift artifact structures must dissolve.** Scored via the **transfer route**:
  per-axis linear scorers refit on v1 (regression of the registered `axis_scores` /
  `axes_extra_scores` on the v1 embeddings; validation: per-axis corr ≥ 0.999 reproducing the
  registered scores on v1 — the raw projectors npz is disqualified, it reproduces registered scores
  only at corr 0.94–0.99 with 16/32 sign flips), applied to M1 embeddings; poles = 1% tails on M1.
  Named google/apple poles that must unlock (dom_frac < 0.60 AND TVD < 0.20): `axis01+`, `axis02−`,
  `ica22+`, `ica23+` (google); `axis02+`, `ica03+` (apple). Fraction rule: **≥ 2/3 of all non-bing,
  non-seq v1-locked axes per family unlock**. Bing-named poles (`axis16−`) are **struck** (D3 —
  they dissolve by source removal; testing them tests the bing drop, not the fix). Seq-dominated
  named poles (`axis11+`, `ica24+`, `ica23−`) move to the §3 seq-residual clause.
- **G3 — no new artifact (two legs, trigger and action on the same population).**
  **G3-M1** (fov90 corpus): on the from-scratch M1 axes, locked-pole count must not exceed the
  recomputed v1 count (MCCA ≤ 23, ICA ≤ 29); any v1 chance-band pole (TVD < 0.15) whose
  best-matched M1 axis (Hungarian max-|score-corr| on the shared-row intersection) is locked =
  FAIL → the artifact entered with the correction itself → investigate via the §3 probes before
  any interpretation rebuild. **G3-M2 RETIRED (fov72 deleted; fov90 adopted as production framing, user decision)** ~~(fov72 corpus)~~: the same test on the M2 axes; an artifact
  present at M2 but absent at M1 is fov72-induced → registered action: adopt fov90 as the
  production framing and log the amendment. (The fov90 crops are therefore retained until the
  G3-M2 / production-framing verdict — see STAGING; only then do they become transient.)
- **G4 — archetypes (M1).** Locked 20/48 → **≤ 6/48** (chance-band ≤ 2). Named google/apple
  archetypes must unlock; `aa34`/`aa42` (bing) struck (D3); `aa05`/`aa06`/`aa36` (seq) → §3 clause.
- **G5 — Leiden partition (M1).** (a) Locked fraction 0.85 → **< 0.40** (strong pass < 0.20;
  chance 0.017). (b) **AMI(community, source): 0.3407 → < 0.18** (≥ 50% of the excess over the
  spatial floor 0.0237 removed; strong pass < 0.08). (c) Non-seq locked count 33 (post-bing-strike)
  → **≤ 11** (≥ 2/3 drop). (d) Seq-dominated count (61): reported under the §3 clause, not gated.
  (e) AMI(v1_comm, v2_comm) is **descriptive, not a gate** (an unchanged partition would be
  informative, not a failure): registered protocol = both partitions native to their own corpora,
  restricted to the M1∩v1 row intersection via the identity bridge (`image_uid` ↔
  `(source, sample_key, image_type)`; where one corrected crop fans out to k v1 rows, all k pairs
  enter with the v2 label repeated).
- **G6 — continuum verdict (two-sided; the scientific stake).** Instruments: the battery-certified
  **s07g V2 density-mode-persistence** readout + maximally-scaled H0 (HDBSCAN noise and dip-on-PC
  reported as context — O4 certified dip-on-distances and small-n H0 as blind; they are not
  verdict-carriers). Populations: M1-pooled, within-corrected-google, within-corrected-apple,
  within-seq (re-extracted), and (at M3) within-expansion — each computed on the full row set AND a
  **scene-level-deduped variant** (one frame per pano per 10 m cell, deterministic via `image_uid`;
  fixes V2-16 — flags alone do not change what the MST runs on). The continuum claim stands only if
  0 persistent V2 modes on the deduped M1-pooled run AND within each single corrected source
  (deduped). If real modes appear once the artifacts are removed, **that is the finding — report
  it, do not suppress it.** (The O3 within-seq result is a prior, not a gate: its verdict leaned
  partly on O4-certified-blind readouts and its rows re-enter v2 re-extracted.)
- **G7 — intrinsic dimension (attribution evidence, not a corpus-quality gate).** Protocol pinned
  in `o3b_id_protocol.py` (LB MLE k=20, MacKay, euclidean d=√(2·cos), ≥10 m spatial thinning,
  1st-nn near-dup < 0.02 removed, matched n=60k, seed 0) — v2 scoring reruns that exact script.
  **v1 baselines (this protocol):** seq **13.03** · google **23.65** · apple **24.83** · pano
  **9.31** (its thinned pool caps n at 38,073 — the one group below matched n; treat with the
  small-pool caveat, and at scoring additionally report all groups downsampled to the pano pool
  size for a like-for-like check) · pooled-M1 **22.21**. The 2026-07-14 "pass = v2 ID < 16" is **void** (it compared
  across estimators; v1's own full-data LB already read 11.7 — zero falsification power).
  Registered predictions: (i) **PRIMARY: Apple A0→A1 paired ΔID < 0** (same sampled panos, only
  geometry corrected — the sole clean attribution); (ii) corrected-google < **19.0** and
  corrected-apple < **20.0** (≈ 40% of each source's excess over the seq band removed); strong
  pass ≤ 16. (iii) [removed — Arm 2 fov90→fov72 comparison dropped with fov72; fov90 is the sole FOV]. **Registered counter-signal (with the pano small-pool caveat above):** distorted
  mapillary_pano already reads **9.3 — below the clean source** — so ecosystem/resolution/content
  effects can plausibly exceed distortion effects; if corrected google/apple IDs stay ≈ 24, distortion was
  not the driver of the inflation → reopens the substrate/capture-mode explanation (O5). Either
  way G7 informs attribution; it does not block the rebuild.

## 3. The seq-residual clause (fixes V2-11)

**Registered alternative explanation:** after the fix, mapillary_sequence remains the framing
outlier (native 1024×768 variable-FOV frames vs synthetic 518²/~72° renders; **apple capped at a
MEASURED mean 45.41° / median 38.95°, not the "58–66°" originally registered — only 8.17% of apple
crops land in 58–66°, 83.67% fall below it; n=4,249, `qc/v2_corrected_geometry.md` §5, amendment
#8**) — seq-vs-rest locking may persist for capture-framing reasons the crop fix does not touch.
**The measurement widens this residual rather than narrowing it:** the post-fix apple-vs-google
framing contrast is ≈45° vs 72° (~1.6× linear FOV), so FOV/framing remains a stronger competing
explanation for source-locked structure than this clause originally assumed. The seq arm carries a
second, independent residual: **4.99% of seq is `camera_type=fisheye`** (amendment #6) — i.e. some
seq-vs-rest separation may be optics, not framing or landscape — to the extent any such frames
survive the `camera_type` gate (`WSC_SCRAPE_SPEC.md` §0–§1).
**Discriminating probe (registered):** sample 60k seq frames, center-crop square + resize 518
(matching the corrected framing), re-embed (7B), recompute (a) seq-pole purity of the transferred
axes and (b) kNN source composition. If seq-domination persists under matched framing → the
residual is capture-real; seq-dominated counts (G2/G4/G5 components above) are reported with that
attribution and are **never pass/fail conditions**. FOV is added to the s11b nuisance battery.

## 4. Decision layer (fixes V2-22; D15)

| Outcome | Registered action |
|---|---|
| G6 verdict delivered (either direction, deduped runs) | Report as the headline; proceed to M3 merge only after M1 gates scored |
| G1 ∧ G4 ∧ G5 pass | Full WS-F interpretation rebuild proceeds |
| Any of G1/G4/G5 fail (locking persists at M1) | **HALT WS-F interpretation**; run the attribution probes (§3 matched-FOV; M1-vs-M2; LEACE provider-erasure once built); amend only via the log |
| G3 fails via FOV | Adopt fov90 production framing (dual emission makes this free); log amendment |
| G7 predictions contradicted | Report; reopen O5/capture-mode investigation; rebuild proceeds |
| Any gate unscorable at scoring time | Treated as a prereg-process FAIL → logged amendment required; never silently skipped |

**Program GO** (v2 replaces canonical as the corpus of record): G6 delivered ∧ G1, G4, G5 pass ∧
G3 holds ∧ the amendment log contains no post-outcome threshold change.

## 5. Confirmatory holdout (fixes V2-22)

Committed artifact `confirmatory_holdout_r6.json` (generated 2026-07-15 by
`scripts/one_off/make_confirmatory_holdout.py`, seed 0, before any v2 embedding exists):
**178 H3-r6 holdout cells (11.3% of v1 rows) + a thin r7 buffer shell (15.0%), dev partition
73.7%.** Discipline: during v2 development every gate statistic is computed on the **dev
partition only** (holdout + buffer rows excluded). After analysis choices freeze (a logged commit
in `PREREG_AMENDMENTS.md`), one confirmatory pass recomputes every gate full-data; per-gate
dev-vs-full deltas are published. No full-data gate value is computed before the freeze.

## 6. Analysis discipline & provenance

- Interpretation re-derived from scratch on v2 (never port axis names / pole_terms / ws3d forward).
- **Circularity statement:** gates derive from O2/O2b/O3b measured on v1 — legitimate (registered
  before any v2 outcome exists); the counterweights are the holdout (§5), the amendment log, the
  two-sided G6, and the spatially-matched null calibration.
- **Reconcile with s24:** s24 measured *provider-identity sensitivity* (model-intrinsic); O2
  measures *crop-geometry confounding of the interpretation structures* — separable; O2 is the
  direct test the crop fix targets.
- Every probe run and every threshold change is logged in `PREREG_AMENDMENTS.md` (O11).
