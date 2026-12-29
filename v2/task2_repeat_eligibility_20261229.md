# Step 2: frozen panorama repeat cohort

**Step 2 complete: GO for the frozen, descriptive native-encoder E2 comparison.**
There are **335 repeat locations** and **135 disjoint place-to-place contrasts**.
This is not admission for independent national inference or E4. Step 2 itself
read no feature values. The subsequently selected [Step 3 calculation](task3_native_repeat_20261229.md) is now complete; independent numerical review remains unrun.

## Concrete deliverable

| Retained unit | Count |
|---|---:|
| Existing candidate edges checked | 13,675 |
| Edges passing the fixed repeat/protection/view screen | 1,380 |
| Selected repeat locations | 335 |
| Distinct panoramas / retained view rows | 670 / 2,680 |
| Locations participating in contrasts | 270 |
| Disjoint place-to-place contrasts | 135 |
| Retained unpaired locations | 65 |
| Acquisition/type/signature strata, all / participating | 44 / 29 |
| Recorded creators, all / participating | 6 / 3 |

| Official STL type code | Selected locations | Participating locations | Contrasts |
|---|---:|---:|---:|
| 12 | 2 | 0 | 0 |
| 14 | 22 | 20 | 10 |
| 33 | 204 | 152 | 76 |
| 34 | 101 | 94 | 47 |
| 35 | 6 | 4 | 2 |

The screen's 1,380 candidate edges become 335 locations after excluding 309
capture-reuse edges and 736 overlapping location-neighborhood edges. The other
12,295 edges fail the joint screen. The full exclusion ledger retains overlapping
failure reasons; its reason totals must not be added as separate populations.

The participating locations belong to only **three conservative dependence
components**, containing **186, 54 and 30 locations** (effective component count
1.90). Types 33 and 34 supply **123 / 135 contrasts (91.1%)**. The four-type
comparison is therefore concentrated, rather than national validation. All 335
locations lack complete recorded camera make/model, so the predeclared
known-hardware sensitivity is **unavailable**, not a passing camera-control check.
The minimum whole-group distance from reserved territory is 2.45 km; no buffer
was adjusted to obtain that observed distance.

- [Place/visit roster](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task2_panorama_roster_20261229/roster.jsonl): IDs, dates, original groups, type, midpoint, acquisition signatures and paired status.
- [Common view manifest](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task2_panorama_roster_20261229/common_view_manifest.jsonl): exact retained rows for the same original views in all three encoders.
- [Fixed contrast graph](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task2_panorama_roster_20261229/contrast_graph.jsonl) and [exclusion ledger](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task2_panorama_roster_20261229/exclusion_ledger.jsonl).
- [Receipt](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task2_panorama_roster_20261229/receipt.json) and [checkpoint](qualification_task2_repeat_eligibility_checkpoint_20261229.json): inputs, protocol, source and output hashes.

## Scientific question

Do local differences between places in the same mapped landscape type recur
across recorded visits, when each observation summarizes a panorama? Different
photographs need not be identical for this to be a useful repeatability test.
Exact compass alignment of individual crops is not a universal prerequisite.

## Frozen selection and comparison

The [machine-readable protocol](task2_panorama_protocol_20261229.json) was frozen
before the final roster or new feature outcomes. Existing candidate counts had
already been seen; this is disclosed. No thresholds will be relaxed for a larger
sample or more favorable effect.

- Each place has two distinct recorded acquisitions within **10 metres**, at
  least **365 days apart**, from the same recorded creator and calendar month.
  A and B are chronological and come from nonoverlapping recorded sequences.
- Both visits have the same unique official STL type and four supported views
  with exact native-row matches in DINOv3-7B, AIM and V-JEPA2. Relative crop slots,
  image type, FOV and FOV variant must agree; pitch and absolute heading are not
  independently measured. Each encoder uses its retained production descriptors.
- Selection prioritizes the smallest repeat displacement, with exact-ID ties.
  A capture is used once. Selected place midpoints must be more than **20 m**
  apart: a location deduplication convention, not a claim of spatial independence.
- Contrasts compare places **100–1,000 m apart**, within the same chronological
  sequence pair, creator, type and acquisition signatures. Feasible pairs are
  sorted by distance and stable IDs; a place enters at most one contrast.
- Camera type/make/model match between compared places separately at A and B.
  A shared camera change between visits is allowed. Unknown hardware matches
  unknown only and stays flagged; the known-hardware sensitivity is fixed now.
- Use equal weight per disjoint contrast. Pool the four stored view vectors in
  FP64 without new fitting or normalization. Retain raw cross-visit contrast and
  its aggregate single-visit-energy-normalized alignment, including negative
  values and unsupported denominators. Direct encoder comparisons use alignment,
  since raw feature scales differ. Report supported types alongside the aggregate.

## Protection and scope

Use capture-track fit observations in train territory only, with every member of
both dependence groups in train, known coordinates and strictly positive distance
from reserved territory. No selection, calibration, test, validation/challenge or
paused local-study outcomes enter this operation.

The [inherited amendment](multilevel_axis_amendment_20261002.md#44-contiguous-geographic-challenge)
defines the data-estimated geographic buffer for a **separate geographic refit**.
This native-backbone repeat comparison fits nothing and makes no geographic-holdout
claim. Its zero additional buffer is an explicit E2-only scope decision, not an
estimated independence range or permission for subsequent fitted analyses.

The cohort is **descriptive only**: no national population confidence intervals or
p-values. Shared sequences, original dependence groups, creators and 10-km spatial
blocks define conservative connected components; their support is reported above.
A positive contrast would show recurring visual differences in these observations;
it would not by itself distinguish landscape content from stable acquisition
characteristics. Provider, season, hardware and geographic coverage limit transfer.

A later, separately selected Step 3 can compute the fixed contrasts and a
correspondence diagnostic using B reassignment only inside the exact ordered
sequence-pair/type/signature block. Its spatial exchangeability limits must be
reported; it is not an independent null test merely because it is permuted.

**E4 remains unadmitted:** native-row identities do not establish H/Q reconstruction
lineage, exposure closure or fold-safe residual fitting. This cohort can provide
place/visit identities for that later qualification without silently authorizing it.

## Claude second opinion and provenance

The user explicitly requested Claude. One bounded Sonnet Medium opinion reviewed
the proposed design before roster execution. It supported the narrow E2 scope
with corrections to deterministic pairing, camera matching, uncertainty claims and
within-acquisition controls. The [readable opinion](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task2_panorama_claude_20261229/review.md)
and [root disposition](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task2_panorama_claude_20261229/root_disposition.json)
distinguish advice accepted from unavailable pitch evidence. Claude reviewed the
supplied methods description; it did not inspect files or replay the selector.

The previous blanket rejection based on crop alignment remains withdrawn. All
existing images, measurements, checked joins and development results are retained.
No new national metadata census, image extraction or feature-effect computation
is part of this step. Automation stays paused.

## Checks, costs and stopping point

The selector's assertions passed for input hashes, exact joins, complete edge
accounting, unique captures, disjoint contrasted places, matching strata and
separation bounds. Root checked all six output hashes and the output accounting,
including 670 unique panoramas, 2,680 views and the participating dependence
components. This is source/metadata acceptance, not an independent replay of the
selector or an accepted new scientific effect.

The corrected metadata pass took **0.84 s main-body wall / 1.60 CPU s**, with
**563 MB peak RSS**, **79.22 MB accounted logical input** and **4.41 MB outputs**
excluding its receipt. Main-body timing excludes startup/imports and final receipt
writing. The [complete successful command](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task2_panorama_roster_20261229/launch_receipt.json) took **1.85 s wall / 5.20 CPU s**; the failed import used 0.07 CPU s. Root's
output checks read another 8.82 MB. No GPU, image or embedding-value reads occurred.

The first launch mistakenly used system Python and failed at the SciPy import before
input access. Before the corrected conda launch, the selector was also aligned with
the frozen protocol: unregistered panel/dev-sample exclusions were removed, unknown
camera values were canonicalized, and accounting assertions were added. These changes
preceded selector input access; the pre-edit source was not retained. This was a
root-authorized startup and source correction, not a compliant first launch; the
[startup disposition](/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task2_panorama_startup_20261229/root_authorization.json)
preserves it. There was no threshold change or rerun after inspecting feature effects.

The user selected Step 3 on 29 December. Its [execution protocol](task3_native_repeat_protocol_20261229.json) freezes the existing 135 contrasts, bank-specific row reads, denominator rule, correspondence diagnostic and exposure sensitivities. No new census or matching search is needed.

## Independent Fable review, 29 December

The subsequently requested **Claude Fable 5.2** review inspected source and metadata
and independently replayed the seven retained input tables without importing the
selector. It reproduced all selected places, comparison pairs, strata, components,
exclusions and view bindings with **zero mismatches**. No Step 2 rerun was needed.
The [review checkpoint](qualification_task2_fable_review_checkpoint_20261229.json)
binds the actual model, independent script, outputs, review and coordinator disposition.

Fable identified qualifications carried into Step 3 before feature access. Among
selected places, 37 have a development-panel endpoint (26 participating) and seven
have a dev-sample endpoint (five participating); these are fit-only observations,
not held-out evaluation. Step 3 therefore includes fixed-matching removal
sensitivities. The median comparison separation is 113.8 m, with 75% at or below
132.8 m. Each participating dependence component corresponds to one creator;
type 33 occurs only in the largest component and type 14 only in the smallest.
These observations do not separate creator effects from type effects.

The independent replay reused accepted protection/type/source flags and did not
rederive national polygon assignments, inspect feature values or validate bank
contents. The coordinator traced the sequence-interval rule to the upstream
`repeat_shared_support.py`: intervals cover retained capsule observations only.
The downstream `measured_intersection` flag means joint fit/train/group/view
support; it is not itself the interval predicate. This is a source clarification,
not a new national replay.

The review's numerical replay took 1.14 s whole-command wall and 2.81 CPU s,
with about 557 MB peak RSS and 79.22 MB logical source reads. The complete Fable
invocation took 188 s; its CLI reported an estimated $1.954 model cost, not an
account-credit charge. Step 3 numerical validation remains a separate task.
