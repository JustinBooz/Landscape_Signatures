# Visual variation within Swiss landscape types and across geographic scales

## A multi-representation account with qualified repeat-place evidence

**Scientific release draft, 1 January 2027.** This manuscript assembles accepted results; it introduces no new empirical experiment. It is a methods/results/discussion draft for review, with internal evidence references. It does not claim completion of national measurement for all five representation families. The [evidence matrix](evidence_matrix.md) is the authoritative claim-to-source index for this release.

## Abstract

Landscape signatures are investigated as profiles of visual variation whose geographic distribution, representation dependence and recurrence can be measured. We combine three complementary analyses: variation within mapped landscape categories, geographic aggregation of existing photographic representations, and differences between nearby places observed by different providers or at different dates. Among released 1 km cell summaries in fitted directions, 61.92% of equal-cell-weighted variation lies within the 39 mapped Swiss landscape types; this includes cell sampling and acquisition variation. The majority-within finding persists across fixed geographic partitions. With equal weight per capture across 2,829,796 admitted development captures, between-cell differences account for 31.81–35.59% of native dense-feature variation at 500 m and 14.32–16.46% at 5 km across three encoders. Sparse-derived content and positional coordinates show comparable geographic organization under their own denominators, with substantial sensitivity to observation weighting. In a separate 354-panorama panel, differences in a specified arrangement descriptor recur between Apple and Google observations of nearly co-located positions taken on different dates in 43 selected areas. Two model-attention summaries and seven of thirteen within-image relationship summaries also show positive cross-provider recurrence under simultaneous bands. Same-provider temporal comparisons are weaker and geographically limited. These findings support geographically structured, partly recurring visual descriptions, while leaving long-term persistence, content-independent contribution of the panorama descriptors, semantic interpretation and national coverage of attention and relationships unresolved.

## Research question and scope

The scientific question is how much visual differentiation remains within existing landscape categories and geographic summaries, and which representations retain that differentiation under changes in observation. A useful signature should characterize observed qualities and their relationships while making acquisition support and uncertainty explicit. The work treats visual variation as a field of differences; it does not require finding new discrete classes.

Five representation families contribute different measurements: dense image descriptors, sparse learned atoms, positioned/configuration descriptions, model attention, and relationships among supported image parts. These families overlap in producer and input information. Three dense encoders are three comparisons within one family, and different summaries of a shared backbone are not independent observations of a landscape. We retain the original instruments rather than treating their dimensions or effect sizes as interchangeable.

The evidence has distinct geographic scopes. Existing national collections support a distributed development-population scale analysis. Finite panorama panels support tests of repeat differentiation and measurement sensitivity. Neither scope is converted into national land-area prevalence. This distinction permits a substantive account of existing results while retaining the unfinished national five-family objective.

## Methods

### Populations and source protection

The geographic-type analysis uses released 1 km summaries in 256 directions. The STL analysis includes 23,991 eligible cells and 39 mapped landscape types. Each mapped classification has its own eligible population; its percentages cannot be used as a matched ranking of classification systems. Cells require at least twenty images, finite measurements and one known category. Equal cell weighting is primary; image-count weighting is a sensitivity. Fixed 20 km and 40 km block parity splits produce four geographic subsets each. Their ranges describe observed heterogeneity across partitions rather than confidence intervals. [Type analysis](../../task1_geographic_stability_20261229.md).

The geographic-scale comparison uses exactly 2,829,796 admitted captures, comprising 5,047,131 supported views. These represent 29.57% of the 9,570,939-capture coefficient cache, not the complete national collection. Admission requires the specified native fit, train-territory and legacy-development roles. Held-out, buffered, unknown-role and Biel-protected identities remain excluded. Photographs are drawn from eight recorded source groups and contain one to four admitted views per capture. They are not all complete panoramas. [H/Q population](../../step13_scale_variation_results_20261231.md).

The expanded repeat panel contains 354 distinct panoramas in 43 selected areas and 21 mapped types: 187 Apple and 167 Google. Four-capture quartets compare two places 100–500 m apart, each represented by two observations at offsets no greater than 10 m. There are 161 cross-provider quartets, 21 Apple temporal quartets and nine Google temporal quartets. Captures overlap across comparisons. The primary cross-provider arm contains 274 captures and 29 occupied 20 km geographic blocks. Original photographic screening removed four tunnel captures belonging to one proposed quartet; inherited protected-role screens remain bound to the cohort. Ordinary low resolution was retained, with angular resolution matched within comparisons. [Expanded cohort](../../step9_expanded_results_20261231.md).

### Representations and geographic variation

Native dense descriptors retain all 4,096 DINOv3-7B, 4,096 AIM and 1,664 V-JEPA2 coordinates. Original normalized FP16 view vectors are averaged in FP64 over the same admitted views per capture, without subsequent renormalization. Exact keyed joins ensure common observations across encoders. [Native companion](../../step13_native_scale_results_20261231.md).

The frozen October instrument supplies 2,048 atom-content coefficients H and 64 positional coefficients Q. The full saved affine inverse restores these from the 2,112 rotated scores, using FP64 arithmetic. No refit or coordinate truncation is performed. Existing capture means preserve their saved FP32 precision after prior averaging of FP16 view scores. These sparse-derived coordinates are not a new evaluation of every raw sparse code or dictionary. They are also distinct from the later panorama arrangement operator. [H/Q instrument](../../step13_scale_variation_results_20261231.md).

For geographic grouping g and vector x, total centered energy T is partitioned into within-group energy W and count-weighted between-group energy B, with T = W + B. We report B/T and W/T separately for each representation. The scale comparison uses 500 m, 1 km, 2 km and 5 km cells anchored to the registered EPSG:2056 lattice. The 2 km and 5 km grids are not nested in one another. Decline of B under nested merging is expected algebraically; observed magnitudes, remaining local variation and weighting sensitivity are the substantive quantities.

Primary weights are equal per capture. Fixed sensitivities give each occupied 500 m cell equal mass, or compare common Google/Apple support while splitting each base cell's mass equally between providers. These answer different weighting questions. The same 199 draws of 1,094 global 5 km blocks give conditional reweighting ranges; they are not independent national confidence intervals. Family-specific trace normalization prevents dimension alone from setting the total, but does not make ratios a ranking of perceptual importance.

### Repeat differentiation and the panorama instrument

Each panorama contributes two physical eight-view layouts built from 90-degree perspective crops. Layout A combines four-view rings at 0 and 45 degrees; layout B uses 22.5 and 67.5 degrees. Angular resolution is matched to the registered 1024 × 512 sampling. The experiment changes actual crops and encoder inputs, and does not use unreliable heading metadata to align photographs. Geometry is qualified within the specified elevation band. Apple rendered-view elevations are camera-relative; original rig gravity is not supplied.

For places p and q observed at A and B, the contrast is

\[
C = \langle z_p^A-z_q^A, z_p^B-z_q^B\rangle,
\qquad
D = \tfrac12\{\|z_p^A-z_q^A\|^2+\|z_p^B-z_q^B\|^2\}.
\]

Kernel equivalents are used for implicit positional descriptors. C and D are averaged over AA, AB, BA and BB layout pairings and then over quartets within each area. The primary score is the equally weighted mean of area C/D. It measures recurring differentiation, not explained variance, classification accuracy or a percentage of validated places. Undefined ratios remain unavailable.

The expanded native-7B arrangement instrument centers its within-ring K2 representation against the exact twenty-four sector reassignments of the same view packets. Earlier sparse/dense sector tests retain their separate Google-only panel and estimand. Attention uses frozen ViT-L/DINO.txt patch-conditional CLS fields at layers 12 and 18, averages ring moments before its raw K2 readout, and has separate raw-mass and unit-normalized companions. Its uncentered operator differs from the arrangement operator. Neither their magnitudes nor a difference between them partitions landscape variation. [Arrangement control](../../step9_arrangement_control_20261230.md); [expanded arrangement](../../step9_expanded_results_20261231.md); [attention instrument](../../ar_transfer_protocol_20261231.md).

Within-image relationships summarize supported learned-part pairs in each face. Thirteen nonredundant endpoints form the primary inferential set; two further columns are retained as audits. Each layout requires a valid mean on all eight faces for the given endpoint. Unknown relations and observed indeterminate categories are retained separately. No cross-face edges or common semantic part identities are inferred. Missing relations do not remove otherwise valid attention or content observations.

Repeat uncertainty uses 10,000 geographic-block bootstrap draws, with 20 km blocks primary and three fixed geographic sensitivities. Intervals are suppressed below ten contributing blocks. The arrangement interval is pointwise; attention and relationship primary bands are approximate simultaneous bands across fifteen endpoints. Both are conditional on selected areas. A pre-outcome subset of eighty cross-provider quartets with smallest saved native-content distance tests recurrence among relatively content-similar places. It does not condition on all content information. [Transfer result](../../ar_transfer_results_20270101.md).

## Results

### Visual differentiation remains within mapped categories

For STL, 61.92% of released-summary variation lies within the mapped types under equal-cell weighting. The four 20 km subset estimates range from 58.95% to 62.43%, and the 40 km subset estimates from 56.97% to 63.60%. Across all seven map classifications, both weighting modes and both partition scales, within-category variation remains the majority in all 112 evaluated combinations. These results concern released cell summaries and pooled categories, not native image variation or every category separately. Cell-level sampling and acquisition variation contribute to the within-type share; the decomposition does not establish the shape of the distribution between types. [Type evidence](../../task1_geographic_stability_20261229.md).

A separate source-crossed analysis compares native mean deviations among areas within type and recorded season. On 1,057 eligible areas, Apple/Google alignment is 0.6686 for DINOv3-7B, 0.3550 for AIM and 0.2769 for V-JEPA2. After centering additionally within 20 km blocks, coefficients remain positive at 0.6449, 0.3717 and 0.2961 on 1,014 areas. These are descriptive alignment coefficients, not variance fractions. They support a shared component of within-type area differentiation across the source pools while leaving route, heading and acquisition differences unresolved. [Provider recurrence](../../task6_provider_recurrence_20261230.md).

### Geographic means omit substantial local variation

![Geographic scale profiles](figures/01_geographic_scale.png)

**Figure 1.** Accepted scale estimates on the identical admitted population. Each representation has its own trace denominator. Weighting sensitivities retain their declared populations and weights. The curves do not identify a privileged landscape resolution or establish a continuum by their decline.

At 500 m, native dense between-cell shares are 34.07% for DINOv3-7B, 35.59% for AIM and 31.81% for V-JEPA2; at 5 km they are 15.37%, 16.46% and 14.32%. H/Q shares are 40.08%/39.53% at 500 m and 20.51%/19.83% at 5 km. Thus most observed variation remains within geographic cells at each reported primary scale. Both within-cell and between-cell variation include acquisition, direction and support as well as photographed landscape differences. Mapillary expansion supplies 62.3% of captures and has lower source-specific between-cell shares on its own support; count dominance is not itself a decomposition of its variance contribution. The primary random-assignment references are 1.789%, 0.614%, 0.192% and 0.040% across the four scales. They describe finite-cell energy under exchangeability, not noise corrections or calibrated geography tests.

Changing weights is consequential. Equal mass per occupied 500 m cell raises native shares at that scale to 55.16–58.11%, and H/Q to 61.27%/55.70%. Sparse cells receive greater influence, including finite-sample centroid variation. The 500 m random-energy reference rises to 21.357% under equal-base-cell weighting and is 7.591% on common Google/Apple support; neither is subtracted from the estimates. Similar primary curves therefore coexist with meaningful source, pooling and density dependence. [Full H/Q tables](../../step13_scale_variation_results_20261231.md); [native tables](../../step13_native_scale_results_20261231.md).

### Configuration has supported contributions with instrument-specific limits

The October capture-track reconstruction comparison remains accepted: scene error was 0.3538 for the content/configuration model, 0.4161 for its larger content-only control, and 0.6513 after position reassignment. This supports arrangement's contribution to that specified reconstruction task. It does not automatically establish repeat-place persistence or a panorama descriptor's information beyond all content. [October evidence](../../october_models_review_20261230.md).

The earlier sector-reassignment experiment retains positive descriptive dense and sparse-atom ordering contrasts in all three sampled Google areas, including its reduced-reuse comparison. In the expanded native-7B panel, cross-provider centered arrangement recurrence is 0.390011, with approximate pointwise 95% interval 0.326235–0.445016; 41 of 43 area estimates are positive. The four physical layout pairings, fixed offset/pixelation restrictions and the specified context intervention retain positive recurrence. This supports the named descriptor under those changes, rather than arbitrary physical heading invariance.

### Attention transfers selectively, while relationship results are mixed

![Observation regime and recurrence](figures/02_recurrence.png)

**Figure 2.** Separate panels preserve different operators. Cross-provider arrangement uses a pointwise interval; attention uses simultaneous primary bands. Temporal points have no interval because they fall below the registered block threshold. Scores must not be ranked across operators as if they measured the same quantity. Provider and time differences are not experimentally isolated.

Cross-provider attention scores are 0.4931 [0.3417, 0.6444] at layer 12 and 0.4745 [0.3151, 0.6339] at layer 18. Normalizing kernel self-energy lowers them to 0.3091 and 0.4080, with positive pointwise intervals. Both layers remain positive among the eighty more content-similar quartets, which occupy 36 areas and 26 blocks.

![Primary attention and relationship endpoints](../../figures/ar_transfer_20261231/primary_recurrence.png)

**Figure 3.** The complete fixed fifteen-endpoint family from the accepted transfer experiment. Bands are simultaneous and approximate. Positive endpoints do not certify semantic objects, human attention or complete geometry.

Seven of thirteen relationship endpoints have positive simultaneous bands: angular separation, cosine of azimuth difference, part attention, attention × separation, attention × cosine, touching fraction, and attention × touching. Only angular separation, cosine and attention × cosine retain positive bands in the content-similar subset. Depth and occlusion interactions are not detected. Strict support leaves 160 quartets in 42 areas and 28 blocks for the relationship endpoints. Among measured graphs, 50.03% of possible directed depth relations and 66.66% of occlusion relations are unknown. Availability itself is place-dependent in a separate descriptive check.

Crop sensitivity remains substantial. Attention's area-equal same-capture grid displacement relative to between-place squared distance averages 0.1429 and 0.1765, but exceeds one in some areas. Touch, depth and occlusion interaction ratios are about 1.09, 1.30 and 0.96. Positive touching recurrence therefore coexists with strong grid dependence. Full-image context and partial teacher support remain limitations. [All transfer results](../../ar_transfer_results_20270101.md).

### Same-provider temporal point estimates are smaller in this panel

Native arrangement scores are 0.1764 for Apple temporal repeats and 0.0881 for Google. Corresponding attention scores are 0.0557/0.2091 for Apple layers 12/18 and 0.1227/−0.0219 for Google. These arms contain only eight and six geographic blocks. Their observations also have larger typical offsets and different time gaps: median offsets are 6.526 m and 7.875 m, compared with 1.067 m across providers. The cross-provider pairs also differ in date: 119 of 137 unique direct pairs are certainly more than a year apart, with median date-gap bounds of 692–722 days. Consequently, the contrast is neither a pure temporal effect nor proof of provider-independent permanence. [Acquisition comparison](../../step9_expanded_results_20261231.md). The earlier three-area Google native-7B development panel had a pooled ratio of 0.371212, compared with the expanded Google arm’s area-mean ratio of 0.088126. Populations, date gaps, offsets, reuse and estimators differ, so this is not a formal test of magnitude transfer; the earlier magnitude cannot be assumed for new populations.

## Discussion

### What the results add to Landscape Signatures

The combined evidence supports a view of signatures as measured profiles distributed within existing categories and across geographic scales. Type or cell averages omit a substantial share of the observed visual variation. Some within-type area differences recur across the two providers’ photographic pools, and specified panorama descriptors preserve differences between nearby places under the tested observations. These findings motivate retaining local descriptions, distributions and measurement support alongside regional means.

The contribution is qualified geographic characterization rather than a claim that every learned feature directly names a landscape quality. Dense, sparse-derived and positioned descriptions provide broader coverage; attention and relationships supply narrower complementary measurements. Equal-capture and equal-cell summaries answer different questions about the photographic corpus. Their difference belongs in the landscape account because acquisition density affects what a national summary emphasizes.

### Visible examples and the limits of interpretation

The [photographic examples](photographic_examples.md) retain the highest- and lowest-scoring attention areas, selected mechanically after outcomes. They illustrate extremes rather than representative settings. Directly inspected crops show distinctions among open fields, roadside trees, hedges, closely bordering buildings, apartment buildings, parking and grass verges. These are ordinary visible descriptions, not new signature names or model-derived semantic labels. Local render angle zero can face different geographic directions across observations; displayed columns are not aligned before/after views.

The counterexample contains recurring visible materials despite a negative area attention contrast. The high-recurrence case contains differing street settings whose broad visible materials recur across sources. Neither observation explains which image evidence caused the model score. Without a feature-attribution or intervention experiment, these examples make the visual setting concrete while leaving mechanism unclaimed. Human relevance requires separately designed human evidence.

### The unresolved claims that matter

Three distinctions determine interpretation. First, recurrence of a descriptor does not establish its incremental value beyond an adequate content description. The earlier conditional city experiment found no consistent incremental gain from attention or relationships, and the panorama content-predictor limitation was not a negative result for configuration itself. Second, original-domain reconstruction gains and panorama repeat differentiation concern different outcomes. Third, geographically structured photographic variation is not a causal decomposition of landscape, camera, season and acquisition. [Conditional city evidence](../../task9_conditional_results_20261230.md); [predictor diagnosis](../../step9_contribution_results_20261230.md).

The supplementary low-capacity coordinate-versus-type prediction comparison did not test whether the project's visual-gradient representation captures meaningful differences. Its label-conditioned targets and input asymmetry prevent using its ranking as a verdict on the continuum account. It is retained at supplementary scope. The current release neither repeats nor reverses the frozen v1 continuum finding; it reports what the specified v2 measurements establish. [Construct correction](../../task5_construct_relevance_20261230.md).

National attention/relationship prevalence and full matched five-family scale coverage remain unfinished. The 43-area selection is not a probability sample of Switzerland, and an image descriptor cannot reconstruct unsaved patch fields or cross-face geometry. Existing full-precision measurements and sufficient statistics allow substantial analysis without a permanent national patch/graph archive, but future streaming retention must state which reanalyses it preserves. This release does not authorize reducing retained source precision or discarding unique measurements.

### Decision on further experiments

The present evidence is sufficient to write the narrower descriptive and measurement-qualified paper assembled here. No new experiment is required to state those supported results accurately. This is a scientific scope judgment, not a guarantee of journal acceptance.

A claim that signatures are durable properties of places across years needs stronger temporal evidence. If that stronger claim is essential, the highest-priority next experiment is a fixed, geographically supported set of same-provider temporal comparisons with offsets and viewing support comparable to the successful cross-provider arm. Closest available positions should be preferred within the existing 10 m maximum; season, elapsed time, camera support, exclusions and resolution must be explicit. Its population and precision requirements would be determined before new outcomes. More overlapping quartets made from the same captures alone would not establish that support. This release does not start that experiment.

## Reproducibility and release status

All numerical estimates above are reused from accepted, source-bound reports. Earlier independent arithmetic checks are inherited at their stated scope rather than rerun or upgraded. Source manifests, new display inputs, photographic hashes and review dispositions accompany this release. New figure rendering computes no scientific effect, bootstrap or model fit. The source records retain execution deviations and precision limits. [Evidence matrix](evidence_matrix.md); [figure provenance](figure_notes.md); [release handoff](README.md).

This is an internally reviewable scientific draft, with internal-source references. External literature framing, author/contribution information, target-journal formatting and decisions on redistribution of original imagery belong to manuscript preparation before external submission. The scientific release does not itself submit or publicly publish a paper.
