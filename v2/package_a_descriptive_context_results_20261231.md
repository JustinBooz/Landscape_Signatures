# National pedestrian-context map: corrected descriptive support

**Completed 31 December 2026, spatial mapping lane.** [Open the local map](http://127.0.0.1:8766/) · [frozen protocol](package_a_descriptive_context_protocol_20261231.md) · [bound checkpoint](qualification_package_a_descriptive_checkpoint_20261231.json).

The earlier map treated acquisition-independence and minimum-support requirements as prerequisites for showing a neighbourhood. That answered a stricter comparison question and hid observed context. The corrected primary map describes available neighbouring panoramas, with their support visible. Original local scores and the previous strict fields are preserved.

## What is now mapped

The complete existing roster of **1,298,354 network-attached anchors** has been processed at all four walking radii, retaining all **2,112 October-model coordinates**. Context is an equal-capture mean over permitted non-test neighbours, including same-group captures; self/same-identity donors are excluded. One donor makes a context available. Zero donors remain missing, and a singleton is explicitly flagged: its zero variance is not evidence of landscape homogeneity. Original LV95 observer positions, graph attachments and walking distances are unchanged.

| Walking radius | Previous strict support | Descriptive context available | Available share of attached anchors | Zero donors | Singleton contexts |
|---|---:|---:|---:|---:|---:|
| 100 m | 157,390 | 1,206,385 | 92.92% | 91,969 | 185,868 |
| 250 m | 671,946 | 1,293,664 | 99.64% | 4,690 | 11,041 |
| 500 m | 1,177,644 | 1,296,650 | 99.87% | 1,704 | 1,791 |
| 1,000 m | 1,268,364 | 1,297,202 | 99.91% | 1,152 | 968 |

At 500 m, **119,006 additional anchors** now expose their observed context. Median donor counts across the four scales are 4, 13, 33 and 112. This corrects the claim that the earlier unsupported population lacked neighbourhood information. Membership and weighting both differ from the previous fit-only, other-group, group-equal fields; their numerical differences cannot be attributed solely to the count threshold.

The viewer retains **all 1,922,505 permitted local-score observations**. The remaining **624,151 lack an accepted public-network attachment** and have explicit attachment status alongside their local scores. Their context is unresolved, not demonstrated absent. Protected test observations remain excluded. The 2,172,447-panorama source roster's eligibility accounting remains in the [national report](package_a_national_results_20261231.md).

The map provides radius/coordinate selection, local/context/availability layers, exact capture lookup, nearest LV95 lookup, zoom and pan. National display bins include every visible observation; they are display aggregation, not inferred regions. At close scale the viewer shows actual points. Per-capture details expose donor/group/source/track counts, own-group fraction, zero-distance donors, distances, variance and the old strict-support flag. Coordinates remain unnamed.

## Verification and measured cost

An independent implementation checked the fixed 16-anchor fixture at all four radii: all 64 comparisons passed, with zero mean error and maximum trace error 3.36 × 10⁻¹⁵. Full metadata reconciliation covered all 2,536 production chunks; 16 production rows matched the accepted fixture. A separate reviewer independently reconstructed chunk, source, support and protected-track accounting without rereading the vectors. Eleven targeted tests and the independent synthetic check passed. Actual Claude Fable reviewed the design; its advice and coordinator dispositions are retained in the checkpoint.

Real-data HTTP checks covered available, empty, singleton and unattached observations, content/configuration coordinates, exact and nearest lookup, and national display totals. Browser inspection confirmed the map and capture details after the final frontend changes; no browser errors were reported. The initial national context-coordinate read took **45.12 seconds**; availability took 0.053 seconds, and tested exact lookups approximately 0.0004–0.0011 seconds. The UI explains first-use loading; cached coordinate views are faster.

Production took **44 min 45 s** with eight CPU workers and retained **88.75 GB** of new outputs, reusing the existing score bank. Means use float64 arithmetic/storage from unchanged float32 source scores. A late-run cgroup sample recorded a 30.26 GB peak including file cache **through that sample**, not a verified final aggregate peak. No unique data were deleted or precision reduced. One checker ordering mismatch stopped the first preflight before numerical comparison; the same fixed IDs were reordered and the targeted retry passed. Full national production ran once.

## Scope and handoff

These are observed, acquisition-density-dependent visual contexts along a potential pedestrian network. They do not establish uniform network/land-area coverage, independent repeat validity, named qualities, contiguous signature regions or demonstrated human experience. They are explicitly marked descriptive and unsuitable for split-safe validation. This finite correction is complete. The separate national distant-match retrieval limitation remains unresolved; Packages B–D and the heartbeat remain unstarted/paused. Panorama/family qualification retains its separate owner.
