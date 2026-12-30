# Step 9: fixed-panorama DINOv3-7B replication

30 December 2026. Selected task 9T1, authorized by the user's continuation.
This protocol is fixed before the new repeat effects. It carries forward the
completed sector-arrangement experiment without reopening population selection.

## Question and scope

Do differences in the angular arrangement of measured panorama sectors recur
across visits when measured with the native national DINOv3-7B encoder?
Reuse all 414 accepted Google panoramas, the same 3,312 saved perspective faces,
17 area/date strata, 7,917 overlapping quartets and 2,187 greedy quartets.
Every eligibility, identity, date, offset, matching and aggregation decision is
inherited from the frozen repeat plan. No outcomes inform inclusion or tuning.

This is replication across two specified DINO-derived feature instruments. The
old ViT-L field uses DINO.txt-aligned patch tokens; the new field uses native
7B normalized backbone patches. Encoder, output head and storage precision
therefore differ together: this cannot isolate a model-size effect. The local
DINOv3 model documentation also identifies ViT-L as distilled; these are not
independently trained encoders. It is not an
independent training-family replication, another representation family, a new
geographic population, or a second-provider test. Only dense content and dense
positional configuration are measured here. ViT-L dictionaries, attention-layer
indices and relationship teachers are not transferred to the 7B model.

## Measurement

Use the existing eight 90-degree views: four sectors at relative phase 0 and
four at phase 45 degrees, rendered from resolution-matched 1024×512 source
panoramas. No compass heading is used. Preserve the original rendered RGB bytes
and their input receipts. The full panorama's common supported elevation band
is approximately ±35.264 degrees; the retained 8×8 regional coordinates and
solid-angle weights are those of the completed perspective instrument.

Use the locally installed DINOv3-7B checkpoint and the passed one-face canary
contract: batch one, RGB 518×518 → float32 scaled tensor → bicubic antialiased
resize to 528×528 → ImageNet normalization → bf16 forward. Remove the CLS and
four storage tokens; retain `x_norm_patchtokens`, shape 1×1089×4096, laid out
row-major on a 33×33 perspective patch grid. Bind checkpoint identity once and
record source/software versions. Retain native bf16 patch values losslessly.

Pool to the existing 8×8 perspective cells with the exact separable fractional
overlap operator, in float32. There is no ERP grid remapping and no per-cell
L2 normalization. This operator indexes encoded receptive-field summaries; it
does not localize their entire contextual receptive fields. Retain pooled
float32 values without the old teacher's int8 storage round trip. This declared
precision difference prevents attributing any effect-size difference solely
to model size. Do not reduce precision to match old storage. Reuse the saved
canary output only if its complete measurement contract and source bind.

The old teacher normalizes before `F.interpolate(..., mode="bicubic",
align_corners=False)` without antialiasing; the new passed canary resizes with
antialiasing before normalization. Both have 528×528 encoder input from the
same saved 518×518 pixels. This preprocessing difference is part of the
instrument comparison, not a separately identified encoder effect.

## Fixed analysis

Apply the already registered four-packet, 24-permutation operator from
[the arrangement protocol](step9_arrangement_control_protocol_20261230.md).
Both phase views in each sector move together. Preserve every feature value,
vertical coordinate, within-view geometry and contextual encoding. Compute
azimuth orders 1 and 2 and elevation orders 0 through 2 with unchanged basis.
Support is the original **unmasked** common band, with fixed solid-angle
weights. The arrangement experiment did not apply learned exclusion masks.
Use float64/complex128 moment and kernel arithmetic. No new normalization,
feature centering, layer choice or dimensionality reduction may follow outcomes.

The primary feature is the mean of the two within-ring K2 outer-product
features. Positioned-field K2 and its cross-ring component are fixed
sensitivities. For each, report original, exact permutation expectation,
centered arrangement and mixed contrasts. Use the same descriptor wherever a
capture recurs. All permutations, all strata and both quartet selections are
reported. This is an artificial reference, not a physical null or p-value.

The endpoint is the cross-visit contrast
`C = <X_iA - X_jA, X_iB - X_jB>` for the centered feature. Report same-place
cross-visit and between-place distances, per-capture energy and concentration.
Compute equal date-pair means within areas and equal area means, retaining the
original within-stratum all-quartet and partner/place-weighted greedy rules.
Same-month and other-month arms remain separate; they overlap in captures and
are not independent replications. Pooled dense content (azimuth order 0,
elevation order 0, mean across rings) supplies a descriptive companion.

For a scale-free descriptive summary, divide each aggregated C by the
identically weighted mean within-visit between-place squared distance. This
ratio lies within [-1,1] for a valid feature kernel, with the denominator
averaging both visits under the same weights, and is undefined for a zero
denominator, and is not a p-value, explained-variance fraction or causal effect.
Do not calculate or claim this bound for the mixed contrast, which is not a
self-feature kernel.
Derive the same ratio from already accepted ViT-L tables without rerunning that
experiment. Do not compare raw cross-encoder kernel magnitudes or declare a
winning encoder. Positive recurrence in both encoders is evidence of recurrence
in two specified instruments, not population generalization.

No new 7B physical crop-phase or resolution experiment is included. Coordinate
origin invariance is tested algebraically; physical crop-grid sensitivity
remains unqualified for 7B. The old ViT-L phase experiment cannot certify it.
The retained fixed-grid, contextual sector arrangement finding is the maximal
claim supported by this task. October's reconstruction contribution stands.

## Verification, resources and stopping

Before effects, check the pool operator against independently calculated
fractional areas, constant/known-location inputs and the retained canary;
check permutation centering, content/vertical preservation, cyclic invariance,
noncyclic response and tiny explicit-feature kernels. Check the adapter and
protocol once with Claude Fable. A design opinion is not numerical validation.

Independently reconstruct every new regional field from saved native patches,
then the geometry moments, every used comparison kernel and all reported
aggregates. Reuse the independently checked geometry/permutation identities,
but do not import the new producer's numerical functions into its checker.
Record failures and at most one diagnosed targeted retry. Re-forward the first
lexically selected, already bound canary face at the end of extraction, including
after any resumed segment, and record exact equality or failure. Retain CLS
tokens from forwards already performed as ancillary data, outside this analysis.
No model-forward
replay of every face is required; numerical postprocessing checks must not be
described as independent repeated model inference.

Checkpoint by face with identities, hashes, shape/dtype and resources; resume
only unchanged inputs. Use EXTERNAL_2, the shared memory gate and GPU admission,
preserving data and live services. The coordinator estimates 29.55 GB native
patch payload, under 8 GiB derived data, 36 GiB host RAM, 18 GiB GPU memory and
about 25 minutes inference from the actual canary. These are forecasts, not
user monetary caps or permanent runtime limits. Current physical capacity
governs the finite job. No paid compute, source deletion or model training.

Stop after the complete fixed tables, independent numerical check, qualified
interpretation and published checkpoint. The second-provider comparison and
final Step 9 claim/reuse handoff remain separate, user-managed tasks. Do not
restart the heartbeat or launch national production.
