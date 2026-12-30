# Step 9T2: Apple panorama replication

30 December 2026. **Complete at the fixed-cohort descriptive scope, with independent numerical verification.** [Frozen protocol](step9_second_provider_protocol_20261230.md) · [complete tables](step9_second_provider_tables_20261230.md) · [source-bound checkpoint](qualification_step9_second_provider_checkpoint_20261230.json).

## What was found

The arrangement descriptor shows **weak positive recurrence** in 15 Apple panoramas from one locality, photographed on 31 August 2021 and 1 October 2025. The normalized contrast is **0.072703**, and remains positive after omitting any one capture or any one of four connected position groups. This extends the positive sign of the fixed dense/positional instrument beyond the Google panel. It does not establish a provider-independent property of Swiss landscapes.

| Fixed primary comparison | C | Mean between-place squared distance D | C/D |
|---|---:|---:|---:|
| All 26 overlapping quartets | 0.0566853 | 0.779688 | **0.0727026** |
| Equal contributions from 11 repeat-pair hypotheses | 0.0586046 | 0.785675 | 0.0745914 |
| Two preselected capture- and component-disjoint quartets | 0.0748570 | 0.806713 | 0.0927926 |
| Omit each of 15 captures | — | — | 0.0601471–0.0878103 |
| Omit each of four position groups | — | — | 0.0601471–0.1081261 |

A quartet compares the difference between two places at the early visit with their difference at the later visit: `C = <R(iA) − R(jA), R(iB) − R(jB)>`. A positive average means those between-place differences recur. Equivalently, the mean different-place cross-visit squared distance (0.807476) exceeds the same-place cross-visit distance (0.750790). Their difference is C. The denominator scales that contrast by the identically weighted same-visit between-place distance; **0.073 is not 7.3% variance explained**.

The average-content companion score is **0.563654**. The arrangement effect is therefore modest relative to the observed between-place arrangement variation. Of the 26 dependent primary rows, 24 are positive and two negative; the full range of C is −0.020230 to 0.113774. This is a description of reused observations, not 24 independent agreements. No p-values or confidence intervals are reported. The field-centered and cross-centered sensitivity scores are also positive (0.077190 and 0.079375). All fixed readouts, mixed terms, negative rows and omission results are retained in the complete tables and machine evidence.

For context, the previously completed native 7B Google other-month all-quartet score was **0.371212** across its three-area panel. Apple here is **0.072703** in one area. The cohorts differ in positions, date pairs, cameras, processing and reconstruction. These numbers are not a matched provider comparison and do not identify a provider effect or which provider is better.

## Population and photographic eligibility

The fixed metadata cohort contains **7 earlier and 8 later captures**, **11 repeat-pair hypotheses**, **4 connected spatial site components** and **26 overlapping quartets**, all in `FRESH-STL03-A1`, mapped STL type 3. The repeat offsets are **5.438–9.869 m**, within the user's 10 m limit; between-place midpoint distances are **100.572–175.374 m**. Two preselected quartets share neither captures nor connected site groups. Coordinate proximity is a repeat-candidate criterion, not ground truth that camera position error is below that offset.

All **90 original camera faces** were fetched using the existing streetlevel Apple route and retained without re-encoding. Actual inspection of all six faces per capture found exterior roads/streets, with **no tunnel/interior exclusions**. All 15 captures and all 26 fixed quartets survived. Road/vehicle blur, ordinary traffic and appearance changes remain; low source resolution alone was not an exclusion. The tables provide each capture's date, position, support and eligibility.

These are two acquisitions in one provider pipeline. They share recorded build ID `2147486411`, which is not an independent-campaign certificate. Dates are in different months, so season and change over four years cannot be separated. The roster is in original training geography and outside the preserved human-site/protected buffers. Known prior-effect flags were false before this run; dictionary/feature-selection/readout exposure is not certified, and frozen-backbone pretraining exposure is unknown. This is not untouched geographic confirmation.

## Geometry, resolution and positional measurement

The renderer uses each capture's six camera calibration/relative-pose records, with deterministic overlap order 5→4→3→2→1→0. It composes a **2048 × 1024** angular image, downsamples by a **2 × 2 BOX** filter to **1024 × 512**, then applies the unchanged Google perspective renderer to eight **518 × 518**, **90°** views. Two four-view rings have relative phases 0° and 45°. This matches angular sampling, not native optical resolution or camera processing. No reliable absolute compass heading is assumed.

Independent checks verify genuine source support in all **15 complete composites and 120 full perspective inputs**, including the context outside the retained approximately ±35.264° elevation band. No missing imagery was invented. The native model sees the full 90° crop, so context outside the retained descriptor band still matters. The ring/sector readout retains solid-angle weighting, azimuthal orders 1 and 2 and vertical orders 0, 1 and 2. All 24 sector reassignments preserve view content, within-view positions and vertical structure; both crop phases move together. The centered descriptor removes the permutation-mean descriptor. It is not a statistical residual after controlling for every kind of content.

There is a **visible lower-lens photometric/road-blur seam around −35°**, near the descriptor band edge, and it remains in the inputs. Side-face pitch/roll were numerically negligible for this cohort and bounded in per-capture receipts; projection placement is quantized below one high-resolution pixel (0.176°). Support and pixel agreement qualify the implementation, not physical camera calibration, parallax, seamless imagery or arbitrary crop-grid invariance. No causal explanation of the modest score is assigned to these imperfections.

The frozen DINOv3-7B model/preprocessing from 9T1 is reused. Native bfloat16 `[1,1089,4096]` patch tensors and float32 regional pools are retained without added quantization. The unchanged Google canary is bit-identical. **This provider test covers native dense/content and positional arrangement features only.** It neither ports a ViT-L sparse dictionary onto 7B nor evaluates Apple attention/relationship families. Existing five-family and October reconstruction evidence retains its original scope.

## What was checked, including failures

The first support canary incorrectly required uint8 alpha to equal 255: conversion can make a genuinely full floating footprint appear as 254. A blanket `alpha >= 254` replacement was rejected because it would admit genuinely partial boundary pixels. Before feature outcomes, support was corrected to the unquantized projected footprint `>= 1 − 1e−6`. Pixel RGB was unchanged. The first canary and diagnostic receipts remain preserved.

The independent geometry worker then had two startup failures: a wrong metadata key and missing HEIF decoder registration. It stopped and escalated. The coordinator made a bounded correction, also replacing an unjustified first-capture footprint reuse and rounding of polar rectangle origins. The corrected check passed all 15 support/contributor maps and 120 perspective footprints; two independently reconstructed real composites matched pixel-for-pixel. That check shares the installed polar projector convention and does not independently certify the physical calibration. The failed checker versions, estimated 1.41 MB of startup reads and final receipt are preserved separately; this was not a first-pass geometry review.

The separate numerical checker passed on its **first complete empirical attempt**: all **120 native-to-regional pools**, **15 moment blocks**, **77 full 24 × 24 permutation-kernel edges**, **338 quartet metric rows**, and **all 13 aggregates plus fixed reweightings and omissions**. Maximum pool disagreement was **9.54 × 10⁻⁷**, within the frozen combined absolute/relative tolerance; all later arithmetic differed by at most **2.85 × 10⁻¹⁴**. The checker imports no producer numerical functions. Its source, inputs, tolerances and receipts are bound in the checkpoint.

Actual Claude Fable reviewed the design and final interpretation in one resumable session. Its conclusion was to close 9T2 after the numerical receipt, describing **weak positive recurrence, one locality, dense/positional only**. That is a scientific second opinion, not independent numerical execution. Its speculation that seams would more likely dilute than create recurrence is not adopted as an empirical fact.

## Measured work and retained resources

| Phase | Measured work | Time / resource |
|---|---|---|
| Acquisition | 90 requests, 18,536,301 original bytes; no retries | 44.87 s |
| Completed rendering | 15 captures / 120 views | 21.20 s summed per-capture rendering time |
| Native 7B inference and saving, after model load | 120 new views; 1,197,856,005 output bytes | 14.60 s; peak RSS 27.81 GB, GPU allocation 13.66 GB |
| Moment construction | 125.84 MB regional inputs; 45.85 MB block outputs/sidecars | 1.16 s; peak RSS about 2.80 GB |
| Fixed comparisons | 77 used edges, 338 rows | 0.32 s |
| Corrected independent geometry check | 4.99 MB measured reads | 3.55 s |
| Independent numerical check | 1.243 GB measured reads, 384 files | 2.71 s; peak RSS about 2.80 GB |

These are instrumented phase timings, not total elapsed time or physical disk I/O; model loading, resource-gate waits, review, canary failures and publication are separate. Original faces, reconstructed inputs, full-precision intermediates and receipts remain on EXTERNAL_2; no unique prior data was removed. The GPU run used the shared resource gate and completed. Two Fable calls reported list-price estimates of $2.6395 and $2.7994; actual account charges/credits are unknown, and these were not user-set monetary limits. Sol Medium workers handled population, rendering, adapter and independent-check implementation within the shared three-worker cap.

## Closure and next handoff

**9T2 is closed.** Its eligible cohort, fixed results, independent checks, measured costs and limits satisfy the declared stopping condition. It establishes a small second-provider replication of the score's positive sign. It does not establish Apple–Google agreement at the same places, nationwide recurrence, general physical heading/crop-grid robustness, independent model-lineage replication, surrounding-context independence, or an increment beyond all content.

**Subsequent user steering:** after this fixed-cohort calculation, the user requested a more decisive expansion. That additional Step 9 experiment is now in outcome-blind population/design preparation; no expanded effects are available yet. The small result above remains a completed baseline, not the expanded stopping point.

**After the newly requested expansion, 9T3 remains:** consolidate the existing five-family evidence into the final claim/reuse contract, identifying retained values/positions, circumscribed augmentation needs and explicit unrun claims. The final contract is a manual handoff, not itself another extraction experiment. Step 10 owns the later integrated extraction/storage pilot; the separate spatial chat owns networks/context/mapping. The new expansion is explicitly user-selected. National production, paid compute and the heartbeat remain unstarted.

Evidence root: `/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_second_provider_20261230`. The checkpoint hashes the exact protocol, source, population, receipts, all metric rows and reviewer outputs. Bulk imagery/tensors stay out of Git.
