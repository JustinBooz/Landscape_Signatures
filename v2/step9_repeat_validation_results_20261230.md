# Step 9: new panorama repeat-place results

**Complete, 30 December 2026.** Differences between places 100–500 m apart recur across visits in three sampled areas, for dense content and the positional K2 descriptor separately. The findings remain positive with reduced capture reuse, unit normalization and the alternative invariant-feature mean. This closes the selected repeat experiment. It supports carrying the instrument forward to geographic work; predictive mapping usefulness and national generalization are not established here.

The [protocol](step9_repeat_validation_protocol_20261230.md) fixed the population, measurements and controls before new feature outcomes. The [checkpoint](qualification_step9_repeat_validation_checkpoint_20261230.json) binds the sources, retained imagery, run and independent checks. Original data and precision are preserved; the heartbeat remains paused.

## What was actually tested

We collected **414 Google panoramas** after the fixed all-years, five-provider metadata search across 24 areas and 18 mapped types. All 414 passed an image review for tunnels, interiors and common-band failures before extraction. Ordinary blur, glare, privacy masking and weather differences were retained. Original tile bytes are preserved. Every comparison uses matched 1024 × 512 angular sampling; equal sampling does not establish equal optics or camera hardware.

Each panorama contributes eight 90° perspective views at relative azimuths 0°, 45°, …, 315°. The frozen teacher, dictionary and positioned-field readout are reused. They cover the qualified approximately ±35.264° vertical band. Compass headings are unnecessary. Averaging the two crop phases reduces physical crop-grid sensitivity; exact invariance to arbitrary physical rotation, pitch or roll is not established.

| Arm | Geographic support | Observations and comparisons |
|---|---|---|
| Same calendar month, primary | One area, mapped type 3; September 2014 to September 2022 | 61 captures; 59 repeat pairs participating in 753 overlapping quartets |
| Other months, secondary | Three areas, one each in mapped types 3, 5 and 12; 16 date-pair strata | 728 participating repeat pairs; 7,164 overlapping quartets |
| Reduced-reuse sensitivity | Capture-disjoint greedy matching within each date-pair stratum | Primary: 29 repeat pairs / 179 quartets. Other months: 389 pairs / 2,008 quartets |

All repeat offsets are ≤10 m, with closer candidates preferred. Two-place separation is 100–500 m. Pair counts across date strata can still reuse captures. Quartet counts are **not independent sample sizes**. The primary area also occurs in the other-month arm and shares captures with it; the two arms are not independent corroborations. There are 414 unique captures across both arms; arm counts must not be added.

The selected captures have no IDs or actual 20 km cells in common with the previously selected catalog; the nearest prior selected capture is 14.72 km away. This is a geographic extension, not a reserved-territory confirmation. Backbone, dictionary and other exposure remain incompletely known. Shared provider/month is not a verified shared acquisition campaign. No qualified comparison was obtained at 500–2,000 m. Apple repeat metadata exists, but its camera/readout route is not qualified for this instrument; no Apple outcomes are pooled here.

## Results and their meaning

The contrast `C = <iA − jA, iB − jB>` is positive when the difference between two places recurs across visits. It also equals the mean cross-visit between-place squared distance minus the mean same-place cross-visit squared distance. Each row below uses its own descriptor units. Other-month summaries give equal weight to date pairs within areas, then to areas.

| Arm and descriptor | Same-place, across visits | Between places, within visits | Between places, across visits | C |
|---|---:|---:|---:|---:|
| Same-month content | 0.224698 | 0.276820 | 0.363862 | **0.139164** |
| Same-month positional K2 | 0.029813 | 0.035815 | 0.038148 | **0.008336** |
| Other-month content | 0.281073 | 0.397546 | 0.525932 | **0.244859** |
| Other-month positional K2 | 0.041653 | 0.056257 | 0.057599 | **0.015946** |

In the same-month area, mean squared descriptor distance across visits is **38.2% lower for same-place content comparisons**, and **21.9% lower for same-place K2 comparisons**, than for the 100–500 m between-place comparisons. These are summaries of descriptor distances. They are not cross-family rankings.

The reduced-reuse, equal-place calculation retains positive C: **0.143887 / 0.009984** for primary content / K2, and **0.243949 / 0.018694** for the other-month arm. In the latter, every area is positive for both endpoints; dropping any one area retains positive means. Unit-normalized and invariant-feature-mean sensitivities also remain positive. Thus the direction of the result is not dependent on the most densely reused captures or on descriptor norm alone.

Sparse content/K2/K3, dense K3 and vertical moments, and the specified attention readouts at layers 12 and 18 also have positive area means. These are secondary findings; the complete strata, offset groups and all nominated settings remain in the bound result artifact. Attention amplitudes and higher-degree kernel magnitudes do not measure semantic importance. K2's own recurrence does not establish arrangement information beyond content.

![Observed repeat contrasts and constrained wrong-place references](assets/step9_repeat_validation_20261230.png)

The wrong-place reference reassigns later captures one-to-one within provider/area/date strata, subject to the frozen 100–500 m constraints, excluding simple pair swaps. It is available for the primary stratum and 13 of 16 other-month strata; three have no full constrained matching. Every observed value is compared on that draw's identical retained comparisons. All four aggregate reference ranges shown are negative, while the corresponding observed ranges are positive.

This is a **descriptive consistency check**, not a null distribution or significance test. Forced spatial reassignment can reverse geographic ordering and produce a negative centre. The reference range is not uncertainty, and observed-minus-reference is not an effect size. The conclusion rests on the observed repeat contrasts and their stated sensitivities. Persistent road geometry can be landscape information; camera height, lane and other acquisition geometry remain inseparable contributors here.

## What remains unresolved

**Configuration beyond content remains unresolved.** The development-only nonlinear predictor improved held-out error by only about 1.5% over a mean predictor, and its synthetic diagnostic showed regularization underfit. The fit was frozen and independently replayed; it was not retuned on new outcomes. No conditional increment or content-independent information claim is admitted.

**The relationship family remains support-limited.** Of 828 four-view phase rings, 214 have complete producer support and 614 are incomplete. There are 2,065 measured faces and 1,247 producer-mask exclusions. Only 56 of 414 captures have both complete rings. Cross-face relationships are unmeasured; no missing relationships were invented, and the panorama population was not filtered after seeing these outcomes.

This experiment does not test different areas of the same mapped type, national representativeness, cross-provider or cross-encoder replication of this exact instrument, or qualification of all five families. Those limits do not erase the measured local repeatability. They bound how it can be used in the wider landscape-signature and spatial-mapping work.

## Verification, resources and stopping point

The independent implementation replayed **all 60,624 dense-content/K2 rows**, including both arms, reuse settings and sensitivities; 1,428 deterministic secondary rows; 4,760 stratum summary values; and 5,544 observed/reference draw values across all 28 supported control groups. All passed with scale-aware tolerances. A separate scalar reconstruction checked 1,572 area/date-pair, leave-area-out and aggregate-reference values. Metadata replay checked every quartet and all 1,386 frozen assignments before extraction. Claude Fable reviewed both the pre-outcome design and final interpretation; its review is distinct from the numerical replay.

Measured local work: metadata collection 17.3 minutes; image transport 16.2 minutes / 1,920 requests / 60.2 MB response bodies; view preparation 4.4 minutes; GPU extraction **19.4 minutes** on the RTX 4090; analysis 26.6 seconds; numerical replay 65.6 seconds. Extraction peak process RAM was 6.07 GiB, with about 16.8 CPU cores used on average by the frozen runtime. The measurement directory occupied 6.31 GB and the complete evidence directory about 7.18 GB at reporting. Exact total physical I/O and coordinator/worker token charges are unavailable. Three Fable calls report **USD 18.42 at list price**; actual account charges/credits are unknown. No paid compute, corpus deletion or precision reduction occurred.

Provenance qualifications remain recorded: the initial development-fit attempt was not hash-preserved before its diagnostic correction; the final frozen fit and independent replay are preserved. A brief earlier worker-concurrency overlap and the lexical image-fetch order deviation are disclosed in the execution receipts. Neither is relabelled as full procedural compliance. The complete new extraction and analysis each ran once without numerical retries. Publication checks passed on the staged sources; the repository-wide tar-reader hook still flags 33 unrelated pre-existing files. Its exact tar-reader and secret rules were checked on this change before a command-local hook override; no global hook or unrelated source was changed.

**This finite package is closed.** The next scientific decision is how to use the supported panorama descriptors alongside the separately developed spatial-context mapping arm, while keeping the conditional-information and relationship-support gaps explicit. This checkpoint starts no national extraction, automatic successor or heartbeat.

Evidence: `/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_repeat_validation_20261230/`.
