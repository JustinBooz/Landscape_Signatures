# Step 9: physical crop-phase and resolution results

30 December 2026. Finite retained-image experiment; broader place validation and national production remain unfinished. [Bound checkpoint](qualification_step9_crop_phase_checkpoint_20261230.json).

**The existing crop measurements remain useful, but the positional configuration summaries are substantially more sensitive to crop boundaries than average content.** Moving the four 90° crop centers by 45° changes dense and sparse content by about 0.23 times the selected between-place mean squared distance. Configuration changes by 0.66–0.86 times that reference. Restricting the vertical band, retaining only exterior support, or normalizing feature magnitude does not remove that pattern. This measures an instrument limitation; it does not establish that configuration lacks landscape information.

![Physical crop-phase response](figures/step9_crop_phase_20261230.png)

[Vector figure](figures/step9_crop_phase_20261230.svg). These are descriptive ratios, without confidence intervals. The line at one denotes equal mean squared distances, not an acceptance threshold.

## What was tested

The preceding [cached-data adapter](step9_cached_panorama_readout_20261230.md) demonstrated how to reuse saved family measurements with their actual relative crop geometry. This experiment asks the different, empirical question: **does physically changing the crop context change the resulting panorama description, even when its readout ignores the arbitrary azimuth origin?**

All 48 previously exposed Google panoramas in the fixed 12 two-place/two-date quartets were retained. They cover eight mapped landscape types and nine recorded local dependency components; neither 48 nor 12 is an independent validation sample size. Same-type place separations are 108–537 m. The reference uses both same-month between-place pairs, not different-date pairs. This experiment does not estimate repeat-place reliability.

Every panorama was rendered at phases 0°, 22.5° and 45°, with four 90° faces per phase. Source resolutions were matched at 1024 × 512 and 512 × 256; the latter was downsampled from the former. Three originally larger quartets were first reduced from 1664 × 832. All 1,152 primary views used the same 518-pixel rendering and frozen 518→528 teacher preprocessing. One fixed four-view batch was repeated as a numerical control. No images were collected, models fitted or original data deleted.

The main readout covers a nominal common elevation band of ±35.264°, with a prespecified ±25° sensitivity. Native cells carry physical rays and fractional solid-angle footprint weights. Their features still summarize receptive fields and crop context; assigning coordinates cannot undo the encoder's processing. The new renderer is explicitly different from the historical Equilib convention, so these new Google views do not establish pixel equivalence to the earlier Mapillary cache.

Dense regional content uses all 1,024 retained channels. Sparse content uses the frozen national 32,768-channel dictionary and its historical activation/precision contract. Positional summaries retain elevation and low-order azimuth relationships: K2 uses second-order invariant relations, and K3 retains third-order coupling. They are the new spherical readout, not a relabeling of old H/Q scores. Attention uses separate raw and patch-conditional CLS measurements at layers 12 and 18. Spatial relationships use the unchanged public layer-12 graph consumer. The separate global reference is 2,048-dimensional ViT-L, not the national 4,096-dimensional DINOv3-7B scene embedding.

## Content and configuration

For each quartet, the numerator averages four same-image changes. The denominator averages both same-month place pairs across all nine phase combinations. Aggregate ratios divide the sums of those quartet means, giving every complete quartet equal weight. Every displayed visual result has all 12 quartets. A ratio of 0.23 means the imposed change is 0.23 times this particular reference **in squared-distance units**; it is not 23% measurement error or explained variance. The denominator itself includes crop-phase sensitivity.

The table uses the primary band, unmasked geometry diagnostic and raw feature magnitude. The phase range includes all three prescribed phase pairs at 1024-pixel panorama width. The resolution range compares 1024 with 512 at each fixed phase, using the high-resolution reference.

| Representation and summary | Phase 0°→45° | All phase-pair range | Resolution-change range |
|---|---:|---:|---:|
| Dense content | 0.233 | 0.129–0.233 | 0.260–0.278 |
| Dense configuration K2 | 0.661 | 0.439–0.661 | 0.228–0.271 |
| Dense configuration K3 | 0.764 | 0.528–0.764 | 0.278–0.367 |
| Sparse content | 0.225 | 0.136–0.225 | 0.343–0.382 |
| Sparse configuration K2 | 0.713 | 0.447–0.713 | 0.301–0.338 |
| Sparse configuration K3 | 0.861 | 0.632–0.861 | 0.350–0.465 |

Several checks constrain interpretation:

- **Feature magnitude:** unit-normalized 45° content ratios are 0.232/0.224 for dense/sparse; K2 is 0.706/0.742 and K3 0.781/0.876. Configuration sensitivity is not explained solely by feature magnitude.
- **Exterior support:** raw 45° content ratios are 0.226/0.220; K2 0.670/0.714 and K3 0.785/0.870. Each condition uses its own classified exterior cells, including such cells in graph-ineligible faces. This remains a measurement diagnostic, not a matched angular-intersection correction or certification of whole-face eligibility.
- **Inner band:** unmasked ±25° content ratios are 0.224/0.217; K2 0.636/0.677 and K3 0.728/0.823. Reducing boundary exposure moderates configuration response without eliminating it.
- **Lower resolution:** at 512-pixel width, the 45° content ratios are 0.268/0.269; K2 0.661/0.702 and K3 0.769/0.860. Matching resolution remains necessary. These results do not justify excluding low-resolution panoramas.
- **Reference phases:** replacing the averaged reference with each of its nine phase-pair references gives dense K3 ratios 0.656–0.895 and sparse K3 0.742–0.997 for the main 45° contrast. The reference definition matters and is retained explicitly.

Vertical first/second moments, both reference resolutions, every quartet, raw terms, norms and all sensitivities are retained in `summary.json`. The secondary mean ViT-L scene-vector ratio is 0.308 for a 45° change and 0.376–0.384 for resolution changes against the high-resolution reference.

## Attention and spatial relationships

Attention has a different response across layers and summaries. At 1024-pixel width, the raw, unmasked 45° ratios are:

| Attention measurement | Mean attention density | K2 | K3 |
|---|---:|---:|---:|
| Layer 12, raw CLS | 0.562 | 0.174 | 0.283 |
| Layer 12, patch-conditional CLS | 0.575 | 0.185 | 0.324 |
| Layer 18, raw CLS | 1.385 | 0.254 | 0.366 |
| Layer 18, patch-conditional CLS | 1.801 | 0.408 | 0.610 |

The scalar attention mean is not semantic landscape content. Its strong layer-18 response cautions against declaring the attention family uniformly robust. Support-indicator moments are saved separately. Unit normalization of a positive scalar makes it constant; scalar vertical normalization retains only sign. Those algebraically degenerate diagnostics are not evidence of stability.

The unchanged producer admitted **796/1,152 faces**, giving **98/288 complete four-view rings**. There are 63 supported phase comparisons, 32 resolution comparisons and 88 between-place reference comparisons. Requiring the same complete quartet and all nine reference phases leaves only **one quartet at 512-pixel width** for spatial phase ratios, and no complete matched resolution ratio. For that quartet alone, some relationship changes exceed its between-place reference. This does not support a general spatial-family conclusion. Missing graphs remain missing; no eligibility threshold was relaxed. Relationships across different faces were not measured.

## Verification, precision and cost

The frozen inputs, protocol, raw outputs, amendments and independent checks are indexed in the checkpoint. All 48 real-source 90° cyclic-render and source-roll compensation controls matched exactly. The repeated input reproduced all recorded visual and full-teacher fields exactly. Smooth analytic fields were stable to numerical precision, whereas a sharp boundary produced finite discretization response; these controls are not subtracted as an encoder error floor.

The independent implementation checked all 864 visual row identities and 22,464 moment-distance blocks, then all 37,584 quartet summaries and 3,132 aggregates. Selected raw arrays also reproduce their moments under the declared 24-node quadrature. A stricter comparison with 48-node integration initially missed its 5×10⁻⁷ relative tolerance in 14/48 selected checks; the largest relative coefficient discrepancy was 2.19×10⁻⁶. A bounded refinement check on one complete quartet compared 72 raw content/K2/K3 ratios: 24 versus 96 nodes changed ratios by at most 1.55×10⁻⁷, and 48 versus 96 by 4.42×10⁻⁷; none changed at three decimals. This documents small numerical approximation in that fixture, not a universal error bound or an exact-integration claim. Spatial review independently replayed three saved graphs, all saved face/ring comparisons, the corrected mean ratios and their aggregates.

Two pre-publication CPU summary problems were corrected transparently. Recovering normalized distances by subtracting nearly equal terms failed for extremely unequal tiny norms; direct normalized vectors and saved kernel cross terms now supply those distances. Every original field in all 864 comparison rows remained byte-identical. Spatial reference normalization initially divided sums with different counts; it now divides four-observation and eighteen-observation means. The original hashes, failures and corrections remain in receipts. No GPU retry was needed.

Extraction took **437.44 seconds**, with **6.07 GiB peak process RAM** and **3.83 GiB maximum reported CUDA allocation**. Evidence after the first analysis occupied about **2.57 GB**, before final reports/review. Sampled CPU time exceeded 6,260 seconds, with 93 threads observed: the four-thread forecast was exceeded. It was a coordinator forecast, not a user cap; the healthy run completed within workstation capacity. Sampled physical reads/writes were at least 6.21/1.75 GB; complete final I/O totals were not captured. CPU analysis and its correction have separate provenance receipts, but their execution time was not separately metered. The independent checks and root aggregation retain their measured runtimes and read counts. Claude Fable provided the pre-run design critique; Sol performed the numerical review. Fable's reported list-price estimate was USD 2.0553; actual credits/charges are unknown. This run does not measure national five-family throughput.

## Implication for the landscape-signatures programme

We now have a working way to reuse positioned crop data, plus a measured limitation: **exact invariance to the azimuth coordinate origin does not imply invariance to physical cropping**. Content and elevation summaries are more stable than these configuration summaries in this development panel. Configuration remains scientifically relevant, but a repeat-place finding must survive this measured nuisance rather than inherit a claim of heading independence.

This closes the selected Step 9 crop-phase/resolution package. The next manual decision concerns an empirical place comparison with a declared treatment of crop phase and graph missingness; it should reuse these saved outputs before considering further extraction. The parallel [body-indexed representation design](panorama_spatial_context_design_20261230.md) remains a separate design track. Independent populations/providers, national scene backbones, gravity/pitch/roll variation, full-sphere coverage and cross-face relationships remain untested here. No national run, new collection, successor or heartbeat was started.
