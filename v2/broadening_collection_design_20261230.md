# Broader landscape-family experiment: Package A

**30 December 2026. Complete at metadata/design scope.** The approved broader plan now has a measured candidate inventory, a finite discovery allocation, a claim-specific confound register and conditional precision calculations. No new images, feature values or provider responses were collected in this package. Existing findings remain at their accepted scope. Package B is the next manual handoff; the heartbeat remains paused.

The important result is that more candidate photographs are available, including previously untabulated short-gap comparisons, but their independent geographic and acquisition support is much smaller than their pair count. Collection should broaden that support. This is evidence about the design, not a new finding about Swiss landscape differentiation.

The [checkpoint](qualification_broadening_A_checkpoint_20261230.json) binds the code, evidence and reviews. Full local outputs are under `/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/broadening_A_20261230/`, abbreviated **A/** below. This package extends Steps 4–5 and Task 9 of the [programme](qualification_execution_20261223.md); it does not replace the national five-family objective.

## What the saved metadata actually supports

These pools overlap and must not be summed into a unique national population. All distances below use recorded EPSG:2056 positions; physical camera separation is not independently established.

| Existing pool | Measured support | Consequence |
|---|---|---|
| Selected panorama catalogs | 535 provider-keyed captures: Google 425, Apple 91, Mapillary 14, Bing 5. There are 532 pairs within 10 m, 218 complete-link place groups, 57 occupied 5 km cells and 31 occupied 20 km cells. | Reusable measurement and longitudinal development material. The 208 capture/place graph fragments are not 208 independent acquisitions. Missing exposure records do not establish an untouched sample. |
| Existing eligible national Mapillary candidates | 1,132 same-type pairs within 10 m; 1,328 captures, 46 ordered sequence pairs, 13 known sequence-connected components, 8 occupied 5 km cells and 5 occupied 20 km cells. | A much larger pair bank than the previous diagnostic, but highly concentrated. Types 33/34 account for 1,059 pairs (93.6%). All retained candidates are in the existing fit/train scope. |
| Full saved Bing/Mapillary/Panoramax search stream | 11,783 eligible panorama occurrences collapse to 7,428 unique provider IDs: Bing 5,138, Mapillary 1,790, Panoramax 500. There are 12,325 nearby pairs within 10 m, reproducing every saved nearby-pair entry. | Useful overlooked metadata supply, not 7,428 confirmed downloadable, eligible or unseen photographs. Same-sequence and same-day neighbours dominate the nearby pairs. |

The national candidate source was already selected for the same creator, same calendar month and at least one year between captures. It cannot establish that short-gap or different-season repeats are absent from the national corpus. Same creator does not certify the same camera; same month does not fix illumination or landscape state. This package filtered that saved source, rather than rescanning the entire national imagery corpus.

A closest-first, capture-disjoint national preview contains 543 pairs. It still inherits 13 known sequence components from the full candidate linkage, including links omitted from the preview. Joining sequence links with shared 500 m, 1 km, 5 km or 20 km grid cells leaves 11, 8, 5 or 5 connected fragments respectively. These grid-dependent diagnostics expose dependence; none certifies an effective independent sample size. The 338 candidate pairs touching prior Task 9 captures are explicitly flagged.

### Newly identified short-gap candidates

| Candidate comparison | Pair count / unique IDs | Actual concentration and use |
|---|---:|---|
| Bing versus Mapillary, recorded 1–15 August 2020 | 50 / 70 | One 5 km cell, mapped type 2, seed area `STL02-A2`. A closest-first disjoint preview has 22 pairs. This is one localized provider/date contrast, not 50 independent tests of provider effects. Bing sequence identity is missing. |
| Mapillary distinct recorded sequences, 1–3 March 2023 | 15 / 13 | One 5 km cell, mapped type 9, `STL09-A1-P1`; two recorded sequences and one creator. Four pairs can be made capture-disjoint. This is a useful short-gap measurement candidate, not a pure acquisition-noise estimate. |
| Apple, in the selected catalog | 1 / 2 | One pair with a certain recorded interval of about 1.10 days. Acquisition independence still needs provenance. |

The full-stream candidates are written to `A/crossprovider_short_candidate_ids.json` and `A/mapillary_short_candidate_ids.json`, with exact IDs, dates, geographic cells and disjoint previews. Their original metadata remains authoritative. Downloadability, tunnel/indoor status, usable angular coverage and actual point eligibility have not yet been checked.

Date uncertainty matters. The selected catalog's old count of 52 intervals no more than 30 days apart includes same-visit seconds or minutes. Interval arithmetic gives only **one certain 1–30 day pair** in that catalog. Thirty-four place groups have at least three date intervals separated by a day, but this does not certify three independent visits. Preserve month-resolution intervals rather than inventing exact dates. Conversely, zero cross-provider short-gap matches in the selected catalog does not mean none exist in the larger saved stream.

## Finite collection allocation

`A/metadata_acquisition_allocation.json` freezes **24 candidate areas, 72 search anchors and 18 mapped types** from the existing geography-screened seed frame. A seeded deterministic ranking (`20261230`) favors geographic gaps and underrepresented types, with at most two areas per type and distinct 20 km cells. All 24 area cells and all 72 anchors lie outside the selected panorama catalog's occupied 20 km cells. Three of those area cells already contain other-source metadata, which should be reused first. These are candidate search areas, not 24 confirmed independent repeat blocks. An earlier progress message incorrectly said 19 types; the manifest and this report use the measured count of 18.

The acquisition sequence is concrete:

1. Inspect the retained metadata for the two short-gap localities and the Apple candidate; establish source/date provenance and available imagery without scoring family effects.
2. Reuse cached provider responses at the 72 nominated anchors. Query only missing coverage across Apple, Google, Mapillary, Bing and Panoramax and all available capture years. This is at most 360 initial anchor/provider lookup tasks, **not** a forecast of 360 HTTP requests; pagination, history and detail requests need separate accounting. A decommissioned or unchanged failing endpoint is not retried as if it were missing data.
3. Build closest-first repeat candidates with the hard 10 m recorded-offset limit. Prefer genuine repeat visits, additional campaigns and cross-provider overlap. Do not exclude a low-resolution image when common angular resolution can be obtained by downsampling.
4. Apply the existing geographic/protected-partition rules to actual candidate coordinates, then outcome-blind image eligibility and angular-support review. Preserve distinct observations, including candidates rejected from a particular comparison, with their reason. Do not equate an unfamiliar view or cosmetic image quality with ineligibility.
5. Close this finite metadata batch with a candidate/empty-cell table. Select the image cohort only after Package B qualifies the comparison geometry and measures extraction/storage costs. Any top-up must address a named missing crossing before descriptor effects, rather than chase a desired result.

This is a scope-bounded acquisition proposal, not a new monetary budget or a minimum sample-size claim. It is not a probability sample of Switzerland. No provider calls or downloads from this allocation have started. Whole geographic/acquisition groups can be reserved for confirmation only after an exposure audit; new filenames or an unlisted effect history do not make them independent of dictionary fitting. Unknown backbone pretraining exposure remains unknown.

## Claims and the compact analysis design

The first claim is **recurring differentiation between places within mapped types**, not natural discrete landscape classes and not invariant photographic identity. For two places observed in the same two acquisition visits, compare `(XiA − XjA)` with `(XiB − XjB)` in qualified frozen family coordinates. Sharing both visits is essential for cancelling a common visit shift. Record the exact ordered acquisition pair; do not mix unrelated visit pairs into a nominally matched contrast.

Report three quantities together: cross-visit between-place contrast agreement, absolute same-place versus matched other-place displacement, and visit-wide shifts. Positive relative agreement can coexist with large acquisition shifts. Use the same mapped type for the primary other-place baseline; across-type comparisons are a separate descriptive reference. Candidate place-separation bands of 100–500 m and 500–2,000 m have metadata support in the national bank, but they reuse blocks and are not independent replications. Geographic aggregation extent, distance between places and angular/image granularity are different scale axes.

For each of the dense, sparse, ordered, attention and relationship families, establish its **own recurrence** before asking whether it improves a specified prediction beyond another family. Use identical observations for direct comparisons. H/Q adjustment remains a conditional model test: dense/content features can already encode arrangement, and a residual is not information intrinsically independent of content. Attention weights do not establish causal landscape importance. Keep the original H/Q measurements if a heading-resistant summary is investigated.

The initial matrix has one qualified primary geometry and one primary scale/layer choice per family, plus the supported acquisition and offset sensitivities. Package B must freeze the actual measurement route; Package C's metadata determines which crossed source/time/geographic cells exist. Exact numerical family endpoints, inference and any equivalence margin must be locked on development data before confirmation. They are not yet fully registered. Sparse support cannot be cured by fitting more nuisance covariates. No national null, absence of family value or human-perceptual claim is admitted by this design.

## Confounds with an actionable disposition

The machine-readable register is `A/confound_register.json`.

| Alternative explanation | Next discriminating evidence | What remains inseparable now |
|---|---|---|
| Heading, crop phase, projection and missing angular support | Package B: known-transform tests on retained images, relative nuisance versus between-place differences, qualified image registration where needed. | Metadata headings, a four-view mean or a whole-panorama descriptor do not certify yaw invariance. Travel direction is not camera heading. |
| Provider, camera, processing and acquisition campaign | Near-contemporaneous same-place cross-provider comparisons, repeated within-provider visits and campaign/geographic withholding. | The 14-day Bing/Mapillary contrast also changes date and conditions. Same creator does not fix hardware. |
| Season, illumination and real landscape change | Contrasts across time gaps and seasons where the same places/campaign structure actually overlap; report absolute change alongside recurrence. | Two long-gap visits cannot uniquely partition true change, weather and acquisition. A third visit alone does not identify every component. |
| Position error, offset and parallax | Closest-first matching, 0–3/3–5/5–10 m sensitivities and photographic correspondence across different scene depths. | Recorded proximity does not prove physical proximity; error magnitude is not measured here. |
| Image density and repeated streets/campaigns | Track complete capture/sequence/geographic links, balance group contributions and report leave-group-out sensitivity. | Pair count and disjoint images do not imply independent acquisition or national coverage. |
| Tunnel/indoor views, support and depth geometry | Outcome-blind image audit; matched angular resolution and valid common support; qualify perspective depth separately. | Source panorama flags are insufficient; equirectangular input is not automatically valid for the graph/depth instrument. |
| Dictionary/readout exposure and capacity | Separate backbone, dictionary, feature selection and prediction exposure; reserve whole eligible groups; matched-capacity and known-signal controls. | Existing fit-exposed material is development evidence, and unknown foundation pretraining overlap remains unknown. |
| Construct interpretation and selective reporting | Photograph-grounded examples, all nominated family outcomes, own recurrence before incremental prediction, small supported external-context panel. | A classifier gain, repeat score or source-controlled difference alone does not establish landscape meaning or human response. |

## Precision: design sensitivity, not a sufficient-N declaration

The following calculation assumes independent, equally weighted blocks, eight disjoint two-place/two-visit contrasts per block, individual-contrast variance one and within-block correlation 0.3. Its 95% interval half-width is `t(0.975, G−1) × sqrt((rho + (1−rho)/8)/G)`. It describes an idealized mean contrast in contrast-SD units, not the actual nonlinear recurrence statistic or paired family increments.

| Independent blocks G | Captures if all contrasts are disjoint | Idealized 95% half-width |
|---:|---:|---:|
| 5 | 160 | 0.773 |
| 8 | 256 | 0.520 |
| 12 | 384 | 0.396 |
| 24 | 768 | 0.263 |
| 48 | 1,536 | 0.181 |

At 24 blocks the half-width ranges from 0.195 to 0.340 when assumed correlation ranges from 0.1 to 0.6. These assumptions are not estimated from real outcomes. The saved 5,000-replicate Gaussian simulations per scenario check the illustration; their hypothetical effect rejection rates are not adopted effect thresholds. Unequal blocks, crossed dependence, actual endpoint variance and confirmation attrition remain uncalibrated. Consequently this package supplies conditional precision scenarios, not an empirical power forecast. The 24 search areas must not be substituted for G=24.

![Candidate geography and conditional precision](figures/broadening_collection_design_20261230.png)

The map shows the selected panorama catalog and national repeat candidate geography, not the whole 7,428-ID search pool or the 24-area allocation. The precision curves use the stated independent-block assumptions. Additional genuinely distinct geography/campaigns can be more useful than densely adding pairs along the same route; no hard per-block image cap is imposed.

## Work performed, review and the next handoff

The largest operation was one streaming pass over the saved 1,080,681,107-byte other-source file (1,675,208 rows), measured at 5.732 seconds. It retained compact metadata and reused that output for a targeted correction; the script records 1,088,350,353 cumulative named-source bytes, rather than pretending the retry was free. National filtering took about 0.28 seconds per run after loading compact metadata; the retained selected-catalog pass took 0.026 seconds. Source-file size is not the same as metered physical disk traffic. Process high-water RSS near 1.95 GB includes the launcher/environment footprint and is not an incremental memory benchmark. No GPU inference, image extraction, model training, protected feature outcomes or deletion was involved.

Luna High extracted the source inventory and corrected denominator/scope errors once. Sol Medium built the two panorama inventories and independently checked all 1,132 national candidate rows against 2,264 role endpoints, inherited group semantics and 15 analytical precision cells. That review did not independently replay the raw national timestamp join. The coordinator independently recomputed all 532 selected-catalog distances, bounded group diameters and date-interval distinctions. Maximum distance disagreement was below 0.000001 m, from saved rounding. These checks establish metadata/code consistency within their scopes, not visit independence or scientific validity.

Claude Fable (`18e02b09-df6a-4ed8-b661-5946d95950f5`) supplied one completed prompt-only methodological critique. Its advice to include the small observed geographic support, lead with analytical precision, and keep same-type/shared-visit contrasts was adopted. Claims that a creator guarantees a camera, short gaps isolate pure noise, or trajectory direction fixes camera heading were not adopted. Neither an arbitrary per-block cap nor full-panorama-only eligibility was imposed. The detailed disposition is `A/coordinator_disposition.json`. The 97.47-second invocation had no dollar cap; its reported list-price estimate was $0.5945482, not an observed account-credit charge.

**Package A stops here.** Package B should finish the saved 48-capture H/Q heading panel, relate nuisance changes to between-place differences, qualify the missing angular/projection controls and return one usable route or explicit failure per family, with representative end-to-end resource measurements. It should reuse the repaired score and graph consumers. Those measured costs, together with this collection allocation, are the basis for scheduling the new acquisition and five-family analysis. No four-week autonomous campaign or automatic successor has been launched.
