# Release figure captions and source contract

1 January 2027. These figures redraw accepted estimates. Exact plotted values and source SHA-256 bindings are in [figure_inputs.json](provenance/figure_inputs.json). The renderer is [`figures/render_release_figures.py`](figures/render_release_figures.py). No fit, bootstrap, or new effect estimate was run for these figures.

## Figure 1. Geographic variation at four scales

![Geographic scale profiles](figures/01_geographic_scale.png)

**Caption.** Between-cell trace as a percentage of total trace for the same 2,829,796 admitted development captures and 5,047,131 constituent views in the saved October H/Q representation and three full-dimensional dense encoders. Every capture has equal mass in panels A and B. Panel C redraws both H and Q under common Apple/Google support and equal 500 m base-cell mass across all four scales. Panel D shows only the 500 m and 5 km sensitivity endpoints tabulated in the native-encoder report; small horizontal offsets expose overlapping points and encode no additional scale. The common-provider restriction includes 336,414 captures in 23,327 base cells and changes both support and source weighting. Equal-base-cell mass retains all primary captures. Each trace ratio uses its own representation's total variation and cannot rank semantic importance or precision. The shares describe photographed development territory, not Swiss land-area prevalence. Merging cells mechanically lowers between-cell shares; the 2 km and 5 km grids are not nested in each other, and the curves are not a continuum test. Source: [H/Q scale report](../../step13_scale_variation_results_20261231.md) and [native scale report](../../step13_native_scale_results_20261231.md).

Files: [PNG](figures/01_geographic_scale.png) · [SVG](figures/01_geographic_scale.svg).

## Figure 2. Recurrence under distinct panorama operators

![Panorama recurrence](figures/02_recurrence.png)

**Caption.** Equal-area mean of within-area C/D ratios for nearby-place differentiation, with the frozen four-observation comparisons and both physical crop layouts. Panel A uses native DINOv3-7B sector-permutation-centered within-ring arrangement. Panel B uses ViT-L/DINO.txt layer-12 and layer-18 patch-conditional CLS attention. Filled circles are the Apple–Google arm (161 overlapping quartets, 43 selected areas, 29 occupied 20 km blocks). Panel A bars show its approximate geographic 95% interval; panel B bars show approximate simultaneous 95% bands across fifteen fixed endpoints. These interval constructions differ. Open diamonds are same-provider temporal point estimates: Apple has 21 quartets in ten areas and eight blocks; Google has nine quartets in seven areas and six blocks. Their intervals were suppressed below ten blocks. Quartets and captures overlap, so plotted counts are not independent replicate counts. Scores are dimensionless recurrence contrasts, not variance explained; the distinct operators cannot be ranked by score magnitude. Sources: [native arrangement report](../../step9_expanded_results_20261231.md) and [attention/relationship transfer report](../../ar_transfer_results_20270101.md).

Files: [PNG](figures/02_recurrence.png) · [SVG](figures/02_recurrence.svg). The accepted [fifteen-endpoint attention and relationship forest](../../figures/ar_transfer_20261231/primary_recurrence.png) provides endpoint detail and remains a separate figure; it is not a relabeling of native arrangement.

The [Step 9 reuse contract](../../step9_final_claim_reuse_contract_20261231.md) supplies the five-family provenance and scope distinctions. These three dense encoders are comparison axes, not three of the five representation families.

To redraw these display-only figures with the project conda environment: `python figures/render_release_figures.py --inputs provenance/figure_inputs.json`. Run from this release directory. The renderer refuses changed source reports.
