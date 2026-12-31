# Attention and relationships: retained-panorama transfer

Completed 1 January 2027 from the protocol selected and frozen on 31 December. This closes the selected 354-panorama experiment, not national five-family coverage.

**Both model-attention summaries and seven of thirteen within-image relationship summaries preserve nearby-place differences across Apple and Google observations in the selected areas.** Attention remains positive among the more content-similar place pairs. Only three relationship summaries do. Depth and occlusion ordering remain inconclusive, and several relationship measurements change substantially with the crop grid.

For Landscape Signatures, this establishes that these particular descriptions contain recurring differences between photographed places beyond the original Biel instrument. They can complement existing content and arrangement measurements at the tested scope. The experiment does not establish information independent of content, semantic meanings for model parts, human attention or Swiss-wide prevalence.

## Population and measurement

The frozen panel contains 354 panoramas (187 Apple, 167 Google), 43 used areas and 21 mapped landscape types. Its 191 overlapping four-capture comparisons comprise 161 cross-provider quartets, 21 Apple temporal quartets and nine Google temporal quartets. The primary comparison uses 274 captures in 43 areas and 29 occupied 20 km blocks. Captures and quartets are reused; 161 is not an independent replicate count. Each quartet compares two places 100–500 m apart, each with distinct observations within 10 m of its counterpart. Date, photographic exclusions and protected roles are inherited from the frozen cohort, not newly recertified here.

All 5,664 authentic retained faces were processed: two eight-view layouts per panorama, each assembled from two four-view rings. The layouts differ physically by 22.5 degrees; resolution and angular sampling remain matched. No heading metadata was used to align captures. No images were harvested or source measurements deleted. The instrument covers a qualified middle-elevation band, not the complete sphere or arbitrary camera orientations. Apple elevation remains camera-relative because original rig gravity was not supplied for the rendered views. Full-image context remains present.

Attention uses actual patch-conditional CLS attention from layers 12 and 18 of the frozen ViT-L/DINO.txt teacher. It describes model allocation within separate views, not human gaze or joint attention across eight views. Biel's CLS-to-part proxy remains a distinct measurement domain. Relationship summaries describe measured pairs of learned parts within each face. They infer no cross-face connections and do not certify semantic objects. Full teacher outputs remain at original producer precision, including inherited rounded graph fields.

## Reading the result

For each quartet, C measures agreement between the between-place difference in observation A and that difference in observation B. D is the average squared between-place difference within the observations. The analysis averages C and D across AA, AB, BA and BB, then within each area, and finally averages area C/D with equal area weight. Positive values indicate recurring differentiation. **A score of 0.49 does not mean 49% of landscape variation is explained.** Scores are not directly comparable with the earlier centered native-7B arrangement operator.

Primary bands are approximate simultaneous 95% bands across the fixed fifteen endpoints, using 10,000 shared geographic-block bootstrap draws. They describe selected-block uncertainty, not a national probability sample. Secondary intervals are exploratory and pointwise.

| Attention endpoint | Equal-area C/D | Simultaneous 95% band | Areas / blocks |
|---|---:|---|---:|
| Layer 12 | 0.4931 | 0.3417–0.6444 | 43 / 29 |
| Layer 18 | 0.4745 | 0.3151–0.6339 | 43 / 29 |

![All fixed primary endpoints](figures/ar_transfer_20261231/primary_recurrence.png)

Positive relationship endpoints are angular separation, cosine of azimuth difference, part-to-part attention, attention × angular separation, attention × cosine, touching fraction, and attention × touching. The last has a small simultaneous lower bound of 0.0148. Source elevation, attention × source/target elevation, attention × sine, depth order × sine and occlusion order × sine are not detected. No endpoint has a simultaneous band wholly below zero. The [complete tables](ar_transfer_tables_20261231.md) retain every fixed aggregate result.

## Controls and limits

**Crop layout.** All four pairings are positive for attention: layer 12 scores range from 0.4577 to 0.5532 and layer 18 from 0.4548 to 0.4985, with positive pointwise intervals. Same-panorama layout displacement divided by between-place squared distance averages 0.1429 and 0.1765 across areas, but ranges from 0.0066–1.0916 and 0.0126–2.1657. Some areas therefore move more under a grid shift than between places. This is a finite two-layout qualification, not general heading invariance.

Relationship grid sensitivity is larger: angular separation 0.4493, part attention 0.4189, attention × cosine 0.4104, attention × touching 0.6107, touching fraction 1.0912, depth-order interaction 1.2967 and occlusion-order interaction 0.9637. Touching recurs across providers while remaining strongly grid-bound. Per-area distributions remain in the results. The separate provider supplement reports one raw squared displacement per unique capture; its units differ across endpoints and it does not isolate a provider effect.

**Normalization.** Normalizing kernel self-energy lowers layer 12 from 0.4931 to 0.3091 and layer 18 from 0.4745 to 0.4080. Pointwise intervals remain positive: 0.1997–0.4002 and 0.3127–0.4940. This is sensitivity to a normalization choice, not a causal decomposition of amplitude and shape. Raw-mass companions and all four geographic schemes remain in the full tables and source JSON.

**Content-similar places.** The pre-outcome roster contains the 80 cross-provider quartets with smallest old native-7B content distances, covering 36 areas and 26 blocks. Attention remains positive: 0.4308 [0.2657, 0.5959] and 0.4447 [0.2472, 0.6421], under a separate fifteen-endpoint simultaneous family. Only angular separation, cosine of azimuth difference and attention × cosine remain positive among relationships. Other primary positives become inconclusive; this is not a tested difference between subset effects. The restriction does not residualize content or prove additional information independent of content.

**Year-apart observations within a provider.** Apple attention scores are 0.0557 and 0.2091 (21 quartets, ten areas, eight blocks); Google scores are 0.1227 and −0.0219 (nine quartets, seven areas, six blocks). Intervals are suppressed below ten blocks. These small temporal arms do not reproduce the strength of the cross-provider result. Provider, campaign, season, elapsed time and camera placement remain entangled; no cause is assigned to the difference.

Fixed offset, season, short-gap, shared-locality and source-pixelation strata were evaluated without outcome-selected restrictions. Cross-provider layer-12 scores are 0.4774 under the ≤5 m restriction (42 areas/29 blocks/150 quartets) and 0.5066 without severe source pixelation (42/28/160). The short-gap subset has only one area/block and six quartets; the `common3` stratum has five areas/four blocks and 29 quartets. Neither supports an interval. The inherited `repeat_season` stratum has no eligible cross-provider comparisons; its temporal cells remain reported. These overlapping sensitivities are not independent confirmations.

## Availability is part of the measurement

Of 5,664 face outputs, 5,656 have measured public graphs and eight are unavailable. Attention retains every capture. Strict eight-face relationship support removes one primary quartet/area, leaving 160 quartets, 42 areas and 28 blocks for each relationship endpoint. The affected area is FRESH-STL07-A4. Missing measurements are never filled with zero relation values.

Among measured graphs, 158,464 of 316,736 possible directed depth relations are unknown (50.03%), and 211,148 occlusion relations are unknown (66.66%). Observed indeterminate depth and “none”/undetermined occlusion categories remain distinct from unavailable relations. Valid face means do not imply complete physical-scene coverage. Support records retain provider, layout, face, column and known/unknown counts.

The registered descriptive support-fraction calculation was completed during closeout after its missing reporting component was identified; no primary hypothesis or result changed. Depth and occlusion availability themselves have descriptive cross-provider C/D of approximately 0.6951 and 0.5699. The other thirteen saved support columns have zero within-visit between-place D in every primary area, so their ratios are undefined, not null effects. Availability can be systematically place-dependent. This does not establish that availability causes the relationship results or adjust those results for missingness. All three arms are retained without significance claims.

## Photographs and reuse

The [original-crop examples](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/ar_transfer_20261231/photographic_examples.html) show two mechanically selected areas: the lowest and highest layer-12 area score, then the median quartet within each. The 64 embedded faces are hash-verified unchanged originals. Columns identify local render angles, not aligned geographic headings. They illustrate contrasting cases; they do not recertify exclusions or establish the cause of an effect.

The earlier native-7B content/arrangement result remains accepted at its own scope. This extension reused its exact photographs while measuring missing teacher fields. It adds evidence for two remaining representation families without repeating native extraction or requiring national patch-token and scene-graph storage. A deeper Biel–Frienisberg–Minusio comparison or a national probability sample remains a separate possible selection.

## Verification and measured cost

The independent pilot checked decoded source pixels, teacher bindings, all four physical phases and attention/relationship arithmetic on two captures. Final independent compact replay checked 79,290 quartet rows, 27,895 area rows, both fifteen-endpoint simultaneous families, 1,080 selected pointwise cells and 6,726 physical-grid distances, with maximum recorded residual zero. This was not independent re-extraction of all teacher outputs or semantic validation. Not every secondary bootstrap band was separately replayed.

The separate support replay checked 11,460 pairing rows, 2,865 quartet expectations, 900 area rows and 45 arm/column aggregates, maximum residual 2.22e-16. Provider-grid distances were additionally reconstructed through explicit Hermitian features and checked against 3,616 saved quartet means, maximum relative discrepancy 3.89e-13. These supplements do not change the primary analysis.

Actual Claude Fable reviewed design and final interpretation in saved session `913e7248-0117-48d0-b9cd-e7b36395f459`. Its final verdict was to narrow the wording: include temporal results, normalization, content-similar relationship outcomes and grid extremes. These corrections are incorporated. The later support/provider summaries were not numerical inputs to that interpretation call and have separate checks.

Fable's proposed seed discrepancy referred to the provisional discussion, not the frozen protocol. Before feature access, registration at 22:15:27 UTC on 31 December specified 10,000 draws and base seed 20261230. Cross-provider arm index two adds 200, producing 20261430. This was recorded in the pre-feature disposition and protocol commit `7ee4043`; no bootstrap setting changed after outcomes.

| Stage | Measured cost |
|---|---|
| Full extraction | 1,695.26 s compute stage; 1,786.66 s including gate (29.78 min); 1,408 new rings plus eight reused pilot rings |
| Retained extraction outputs | 9,362,836,780 bytes before receipts on EXTERNAL_2 |
| Peak extraction memory | 6.09 GiB process RSS; 3.83 GiB CUDA allocation |
| Fixed analysis | 8.63 s internal; 105.06 s including gate; 1.159 GB measured output reads; peak RSS 150.3 MiB |
| Independent compact replay | 4.71 s internal; 105.05 s including gate; estimated 151.7 MB reads |
| Independent support replay | 0.25 s; 67.7 MB cumulative named-file reads, below its 80 MiB allowance |
| Final Fable call | Standard service; duration/usage retained. Reported list-price value may be cumulative over the resumed session and is not an actual task charge |

Two pilot launch failures preceded scientific analysis: the wrong interpreter lacked `ftfy`, then an inherited allowlist rejected the registered 67.5-degree phase. Three successful rings and partial metadata were preserved. The second failure exceeded the ordinary single-retry allowance; the coordinator admitted a phase-configuration correction after exact old-phase/rotation checks and independent pilot review. Full extraction then finished without failure.

The provider-distribution renderer needed one diagnosed endpoint-name correction; no primary measurement changed. A draft-report assembly also encountered an empty cross-provider season stratum; the final report explicitly records its absence. A Luna reporting worker exceeded its 128 MiB read allowance (estimated 240.6 MiB) and stopped with a partial summary. Its operational breach is recorded separately from numerical correctness; its receipt's narrower final-pass byte total is not the cumulative cost. No user monetary cap is inferred from these coordinator allowances.

## Handoff

**Established at this scope:** recurring cross-provider place differentiation in both attention endpoints and seven relationship endpoints, with fixed controls and original measurements retained.

**Qualified:** attention is a complementary descriptor for this photographed population. Relationships must be admitted endpoint by endpoint with crop-grid and availability qualifications. Three relationship endpoints retain positive bands among content-similar pairs.

**Inconclusive or unestablished:** depth/occlusion ordering recurrence, strong same-provider longitudinal replication, information independent of content, semantic labels, general camera-orientation invariance, human experience and national prevalence/complete five-family coverage.

This selected experiment ends here. The result is ready for the publication's evidence and claim matrix. Broader sampling or national production requires a new user selection; no successor, deletion, paid compute or heartbeat was started. Spatial mapping retains its separate owner.

Sources: [frozen protocol](ar_transfer_protocol_20261231.md), [all fixed aggregate tables](ar_transfer_tables_20261231.md), [bound checkpoint and review receipts](qualification_ar_transfer_checkpoint_20270101.json).
