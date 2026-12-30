# Task 9: city repeat support measured; five-family comparison still unrun

30 December 2026. The user selected Task 9 with “Continue” after Task 8.

The existing city measurements contain a promising Zürich revisit population.
There is enough recorded temporal and spatial support to pursue the comparison
without another harvest. The experiment itself has **not run**: the exact common
family support and historical regional sparse-code provenance still need to be
established. Task 9 remains incomplete; this is its finite support checkpoint.

The scientific question remains whether attention and spatial relationships
improve repeatable place differentiation beyond content, position and support.
This would help determine which measurements justify national extraction. It is
not a new test of whether Swiss landscapes form discrete natural classes.

## What was measured now

These counts come from existing identity, exposure and repeat-candidate metadata,
not from feature values, photographs or a new geographic pair search.

| Measurement | Biel | Zürich |
|---|---:|---:|
| Historical city observations, exact observation/manifest identity matches | 37,824 | 205,693 |
| Observations whose entire recorded acquisition group is in training territory | 37,824 | 200,623 |
| Existing national repeat-candidate views also present in the city store | 0 | 12,193 |
| Candidate captures with all four views, exact UIDs and producer status `ok` | 0 | 1,718 |
| Candidate pairs within the user's 10 m limit, both captures having all four views | 0 | 949 |

All 243,517 city observations also join the recorded ordered-model exposure
projection. There are no UID mismatches or missing exposure rows. Two additional
manifest rows have no city observation and are not counted as available data.
The corrected whole-group join excludes 5,070 Zürich rows from the whole-group
training count even though their individual capture locations are in training
territory. Geographic territory and model exposure are different attributes.

The 949 Zürich edges involve **782 captures and 3,128 saved views**, all from
`mapillary_pano_ch`. Every edge has different recorded sequence and acquisition
group IDs, and recorded timestamps at least 365 days apart; the range is
365.13–1,124.04 days. Both acquisition groups are wholly in known training
territory. The views have recorded 90° FOV, and all 3,128 city support-mask strings
equal their corresponding national usable-mask strings. This does not certify
every family's payload or exclusion status.

These are **not 949 independent samples**. Edges share captures: their graph has
199 connected components, which are dependence diagnostics rather than certified
place units. There are 69 recorded sequences, 74 sequence pairs and only two
contributors, contributing 508 and 441 edges. Different timestamps and sequence
IDs support revisits but do not remove common equipment, processing or campaign
effects. The largest component contains 57 captures.

Only **372 edges have both endpoints in the recorded model's fit track**. The
other edges involve selection, calibration or test tracks. No feature outcomes
from any track were opened here. A fit-track study could test a held-out readout
descriptively; it would not establish transfer to places untouched by fitting
the representation itself.

## What is available across the five families

| Family | Evidence already available | What remains before its comparison |
|---|---|---|
| Dense scene/regional representations | Exact city/native image identities; existing frozen banks | Selected array rows, crop/support and common-population checks |
| Genuine scene/regional sparse codes | Existing separate dictionaries and retained coefficients; regional producer path traced | Functional consistency with the retained regional checkpoint; selected scene/regional row coverage |
| Dictionaries and ordered patterns | Existing regional cell order; national ordered H/Q model identity and exposure are bound | Exact selected pattern/score joins and support; no substitution of H/Q scores for genuine SAE codes |
| Transformer attention | Existing city measurements at layers 6, 12, 18 and 24 | Selected primary-layer 12/18 completeness, same-row support and controls |
| Spatial relationships | Existing city graphs; Task 8 qualifies one saved-measurement consumer fixture | Historical city producer equivalence, selected relation/depth support and availability controls |

The historical regional score metadata does not bind the checkpoint digest.
The candidate `lattice8_vitl_m32768_k64_s0_conv/params.pt` and original region
inputs still exist. Re-encoding selected retained region inputs and comparing
their atom IDs and stored activation values can establish functional consistency
on those inputs. It cannot manufacture a missing historical receipt. This is
the concrete repair route; no new vision-backbone inference is required for it.

The current city comparison adapter also consumes only part of the requested
family set. Its disabled real-row flag is an implementation gate, not evidence
that the data are scientifically unusable. Multiple Parquet row groups and a
low heuristic relation count are not automatic exclusions either.

## Decision and bounded continuation

**Keep Task 9 open; do not start Task 10.** Its next useful package is functional
regional-code consistency and exact five-family support on the fixed fit-track
candidate subset, followed by a frozen comparison if that subset qualifies.
The measured full-city identity links can be reused without another census.

Use the user's whole-panorama fallback: aggregate all four views symmetrically,
with one capture receiving one weight, and use identical support across arms.
This avoids trusting metadata headings or comparing arbitrary individual views.
It is a descriptor of four saved perspective views, not a jointly processed
equirectangular image. Symmetry removes dependence on view ordering, **not
necessarily arbitrary heading shifts that change crop boundaries**. Cross-seam
attention, graph edges and 3D relationships are not measured by this fallback.

Before outcomes, bind the selected rows and exclusions, resolution/crop support,
dictionary evidence, place/acquisition groups, matched other-place controls,
geographic folds, fixed readout and reassigned-family controls. Retain R3's
separate layers 12 and 18, position/grid and depth-availability controls, and
grouped uncertainty. No feature-dependent choice of cohort or winning layer is
allowed. Report Zürich's effect at its achieved scope; Biel and cross-provider
effects remain unavailable from this candidate pool. No new acquisition,
national production, automatic successor or heartbeat was launched.

## Review, corrections and cost

Actual Claude Fable reviewed the scientific design in session
`7704da60-0aba-4503-aa23-55c9084d3eed`. It did not numerically verify the new
metadata counts. The coordinator corrected its overly broad statements about
missing identities and about automatic eligibility exclusions. A Sol worker
reviewed the four-view interpretation and the final metadata query. The
coordinator independently reproduced the 949-pair intersection with SQL.

The first metadata worker incorrectly joined acquisition-group IDs to territory
numbers. Its empty whole-group result was never accepted as zero support. The
corrected query joins through `captures.group_id`; both records are preserved.
The coordinator's first run then stopped at a receipt-schema assertion, before
writing results. One targeted correction selected the named file digest from
the receipt's digest dictionary; the passing run is separately recorded.

The initial identity/exposure projection took 3.90 s and hashed 738,322,152 bytes.
The repeat-overlap script reports 0.231 s; the passing independent metadata check
reports 0.455 s. These are script timings, not total elapsed coordination time.
Fable used 64.51 s and reported $0.8034 at provider list prices, not measured
account credits. Codex credit consumption is not measured in these receipts.
The repeat worker reported 1.86 GB through `getrusage`, above its requested
1 GiB allowance. The root process showed a similar high `getrusage` value but
only 64,380 kB `/proc` VmHWM; the worker's actual post-exec peak cannot be
recovered from its receipt. The discrepancy is retained, not silently relabelled
as budget compliance. No GPU inference or bulk feature copy ran.

Evidence root:
`/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task9_city_comparison_20261230/`.
The [checkpoint](qualification_task9_city_support_checkpoint_20261230.json) binds
the scripts, results, reviews, corrections and source digests. The passing
[SQL projection source](../scripts/landscape_qualification/city/task9_metadata_support_20261230.py)
is also committed byte-for-byte. No landscape
effect estimate has been added to `RESULTS.md` by this package.
