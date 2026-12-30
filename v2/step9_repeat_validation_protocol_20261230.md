# Step 9: fixed-instrument repeat-place validation

30 December 2026. The user selected continuation after the [minimum augmentation experiment](step9_augmentation_20261230.md). This protocol fixes the next scientific comparison before new image or feature outcomes. Outcome-blind metadata discovery and eligibility are prerequisites within this task, not a finding about landscape differentiation. The completed development panel is not confirmation data.

## Question and fixed measurements

Do differences between two places within the same mapped landscape type recur on separate visits under the eight-view panorama description? Does horizontal configuration retain recurrence beyond that predicted from average content, vertical organization and the recorded acquisition conditions?

The primary measurement is the existing **positioned-field eight-view mean**, with 90° perspective crops at relative azimuths 0°, 45°, …, 315°. Retain the original rendering, preprocessing, frozen ViT-L teacher, sparse dictionary, output precision and footprint integration from commit `411cfb1bb27c9e007f55935199fe54807d68d55f`. The angular window remains the qualified approximately ±35.264° band. Relative azimuth is arbitrary; neither geographic headings nor matching nominal headings across visits are assumed. Unknown leveling and physical crop-context sensitivity remain limitations.

Use matched 1024 × 512 panorama information within a comparison where supported. Retain a separate matched 512 × 256 tier where required; low source resolution is not an exclusion. No pooled resolution effect is interpreted as a landscape effect. An instrument change needed for another provider's camera calibration must be qualified separately before its outcomes join this comparison.

Two declared primary descriptive endpoints are own recurrence of **dense content** and **dense K2 horizontal configuration**, reported separately. Sparse content/K2, K3, vertical moments and attention at layers 12 and 18 are labelled secondary measurements. The invariant-feature-mean alternative and unit normalization remain sensitivities. All nominated results, including negative results, are retained. Spatial relationships currently receive a support/missingness account; no cross-face edges, relaxed eligibility or imputation is introduced to create a complete five-family result.

## Population, visits and exposure

The fixed search frame is the existing 24-area, 72-anchor allocation in `codex/broadening_A_20261230/metadata_acquisition_allocation.json` beneath the qualification evidence root. Reuse saved responses first. Preserve all available years and the five-source search history; failed or unavailable routes remain explicit rather than becoming zero coverage. The allocation lies outside the previously selected catalog's occupied 20 km cells. This is a purposive geographic extension, not a national probability sample or proof of independent acquisition.

Before feature extraction, bind each candidate's provider ID, native date interval, coordinates, original project partition, panorama support, source provenance and exposure status. Recheck actual candidate coordinates against the existing type, protected-territory and human-site rules. Keep separate records for backbone pretraining (often unknown), dictionary fitting, image inspection, feature processing, outcome inspection and readout/selection use. Fit/train membership alone does not disqualify a new downstream test; dictionary-exposed sparse results remain conditional. An absent exposure record does not certify independence from readout selection.

Same-place repeat observations require distinct source captures, nonoverlapping recorded date intervals, and a recorded offset no greater than **10 m**, preferring the closest candidates. Preserve 0–3 m, >3–5 m and >5–10 m offset groups. Primary season-matched comparisons require matching calendar months and at least one year of certain separation; other gaps/months are separately labelled, never discarded from collection. Source dates retain their original precision.

Two-place contrasts use the same mapped type and a **100–500 m** separation band, as in the prior collection design. The 500–2,000 m band is a separate sensitivity. Selection is outcome-blind: enumerate eligible pairings using a spatial index, rank same-place offsets first with source-ID tie breaks, and record reuse rather than claiming all combinations are independent. The realized manifest and dependency graph are frozen before opening feature outcomes.

Implementation clarification before new image/feature outcomes: place separation is measured between repeat-pair coordinate midpoints. Each quartet stores both places' visits in explicit early-to-late order, regardless of source-ID order. For day/instant metadata, the stronger date proxy matches the calendar day at both places; the month-only grouping is a separately labelled sensitivity. Month-precision Google records can support only month matching. These are date proxies, not verified acquisition campaigns.

There are two acquisition tiers. A provenance-supported campaign pair shared across both places supports the specified shared-visit contrast. A shared provider and year/month pair without campaign identity supports a **provider/date-matched conditional comparison**, not cancellation of camera or campaign effects. Unknown campaigns are not silently replaced by visit order. Both tiers retain their limitations; absence of the stronger tier does not erase useful conditional evidence.

Image eligibility is reviewed before family outcomes: actual panorama coverage, corrupt/incomplete imagery, tunnel/interior status, severe stitching or support failures, and leveling information. Preserve rejected captures and reasons. Ordinary weather, appearance, image familiarity and lower resolution are not automatic exclusions. Masked and unmasked measurements retain their different support definitions. No inference proceeds from metadata-only candidates as if images had passed review.

## Endpoint and dependency accounting

For place i and j, visits A and B, and fixed feature map φ:

`C = <φ(iA) − φ(jA), φ(iB) − φ(jB)>`.

Equivalently, `C = 0.5 [D(iA,jB) + D(jA,iB) − D(iA,iB) − D(jA,jB)]`, where D is squared distance in the same feature map. Report raw C together with same-place cross-visit displacement, same-visit between-place displacement and cross-visit between-place displacement. Positive C alone is not stable photographic identity or an acquisition-free landscape effect.

Link records sharing captures, known sequences/campaigns and geographic blocks before aggregation. Show both the allocation-area grouping and conservative connected dependencies; neither is declared an effective sample size. The main table gives equal-group means, group counts/signs and leave-one-group-out ranges. Do not convert the number of overlapping quartets into an independent N. No universal sufficient-N cutoff, significance claim or power guarantee is invented. With only one usable dependency group, report that group's descriptive result and leave transfer unresolved. Report supported types/providers separately.

## Conditional configuration and its limits

The controls are **all m=0 moments through the existing vertical order**, including average content, plus recorded acquisition conditions. Thus the conditional question concerns relative horizontal organization beyond this non-azimuthal representation. A linear mean-content adjustment alone is insufficient: nonlinear content controls must include the polynomial degrees of the K2/K3 targets.

The conditional predictor is fitted and calibrated on exposed development data only, then frozen before evaluation. Fit/evaluation division respects geographic and acquisition dependencies. There is no fitting or penalty selection on the new evaluation population. Numerical rank, regularization, scaling, landmark identities and calibration acceptance rules must be bound in an additional pre-outcome fit receipt; this document does not pretend that those choices are already measured or qualified. If development support cannot sustain the model, own-recurrence results can proceed while the conditional claim remains unrun.

A bounded landmark predictor can preserve the full implicit target when evaluating residuals. For fixed target landmarks L, predicted target `φ_hat(z) = Σ_l β_l(z) φ(L_l)` and residual r, evaluate

`<r_e,r_f> = k(e,f) − k(e,L)β_f − β_e'k(L,f) + β_e'K_LL β_f`.

Compute the four residual cross-products forming C. Stream training/evaluation-to-landmark blocks; do not construct an all-observation N × N matrix. Target landmarks and conditioning features need not be the same basis. Singular target Gram matrices require a declared stable factorization or regularization; an unchecked inverse is not admitted.

Use degree-matched deterministic control targets and held-out development prediction errors to diagnose model underfit or transfer failure. Their residuals need not vanish under finite regularization. Raw residual contrasts from differently scaled feature maps are not comparable; they cannot supply an automatic “configuration exceeds control” decision. Positive residual recurrence means **not explained by this specified predictor and these controls**, not information intrinsically independent of content. The eventual conditional test reports prediction adequacy and sensitivity alongside its landscape result.

## Execution and stopping rule

Complete the finite existing-data reuse and missing-response discovery, then bind the eligible image population before outcomes. If suitable new imagery exists, proceed with the fixed extraction and reviewed recurrence arithmetic. If acquisition, protection, image eligibility or exposure cannot be established, deliver the exact support/attrition table and remaining dependency rather than recycling the old panel as validation. Do not extend collection to chase an effect.

Use existing disks and services; preserve all distinct source bytes and precision. Resource forecasts and service-friendly request controls are coordinator choices, not user monetary limits. No paid compute or national extraction is authorized. The deliverable is one result/support table with explicit completed, conditional and unrun claims. The heartbeat stays paused and this task does not launch Step 10 or another automatic successor.

## Independent method review

### Realized-support amendment, frozen before new feature outcomes

Metadata collection supplies one Google season-matched area/type/date-pair stratum (61 captures), and a separate other-month comparison across three areas/types (414 captures across both arms). These are descriptive geographic extensions, not national confirmation. Keep the primary and other-month tables separate. Shared provider/month does not establish a shared acquisition campaign.

Retain all eligible quartet contrasts. Add a density sensitivity using greedy closest-offset repeat matching within each area/provider/ordered date pair, with source-ID tie breaks and no capture reuse. This is not an optimal matching. Matched places can still enter many quartets: first average each place's contrasts with its partners, then average places, then date pairs within area, then areas. Report place counts, capture reuse and the largest fraction of quartets touching one place. An image exclusion removes every comparison touching it.

On the capture-disjoint matching, build a descriptive wrong-place reference before reading outcomes. Use seed 20261230 and 99 distinct one-to-one reassignments of later captures per stratum, with at most 990 attempts. Each reassignment must move a place to another repeat-pair midpoint 100–500 m away. For each original eligible two-place comparison, retain it only when neither assigned place is either original place and the assigned places are also 100–500 m apart. This excludes the tautological two-place swap. Build sparse coordinate-neighbor graphs; positive random edge costs and sparse bipartite matching generate the assignments without a dense all-pairs matrix. If the fixed count is infeasible, label that stratum's reference unrun without relaxing constraints. Freeze assignments and retained comparisons before outcomes.

For each assignment, report observed recurrence on the identical retained comparisons alongside reassigned recurrence, retention fraction and place-weighted summaries. Report reference range and quartiles descriptively. These generated assignments are not uniform randomization draws, independent observations or a calibrated null distribution; no probability, assumed zero centre, significance or 10 m localization claim follows. Persistent road/camera geometry remains a possible explanation.

The development-only nonlinear conditional fit and independent replay are complete. Its held-out error improves only about 1.5% over the mean, and a deterministic degree-matched diagnostic shows regularization underfit. Do not retune on new data. Any computed residual is labelled **frozen-predictor residual with weak predictive adequacy** beside own recurrence. Configuration beyond content remains unresolved, irrespective of its sign.

Actual Claude Fable reviewed the proposed task in the existing session on 30 December. Adopted: freeze endpoints before evaluation, define acquisition tiers and place separation, distinguish exposure levels, condition horizontal configuration on vertical structure, and use explicit residual-kernel arithmetic. Qualified: campaign identity is not recoverable merely from shared month; unknown exposure is labelled by claim; a control target need not have zero residual with finite regularization; cross-kernel scales cannot be compared as an automatic decision rule. This was a method critique, not a numerical replay or a scientific result.

Evidence root: `/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_repeat_validation_20261230/`.
