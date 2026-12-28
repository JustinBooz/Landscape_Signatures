# Geographic controls for within-type direction transfer

Registered 28 December 2026 before reading this comparison's target outcomes.
This finite E1 supplement asks whether the transferred official-type directions
also outperform directions learned within geographic groups. It extends the
[original direction-transfer registration](type_direction_transfer_20261228.md).
It is a descriptive control, not a fully matched arbitrary-partition null or a
confirmatory test of landscape signatures.

## Fixed population and comparisons

Reuse the exact four source arrays, loader, 23,991 eligible cells, 39 official
categories, 1 km scale and 256 square-root-eigenvalue-weighted released directions
from the original operation. Keep its three outer folds of 20 km blocks and exact
2 km training exclusion around evaluation coordinates. The target representation
was globally fitted; this operation cannot remove that earlier exposure. Preserve
stored precision and compute in FP64.

Before outcomes, fix **both 39 and 64 geographic groups**. For each outer fold,
choose centers only from training coordinates by the existing E3 farthest-point
construction, with seed `fold * 1000 + 900 + group_count`. Assign training and
evaluation coordinates to their nearest center using the same deterministic tie
rule. The 64-group construction reproduces the frozen E3 M2 partition; the
39-group construction matches the nominal number of official categories. Neither
matches group sizes, spatial spans, acquisition composition or effective capacity.
Do not select a construction or add seeds after seeing results.

Fit FP64 PCA directions separately for each training official category, each
training geographic group and the pooled training population, centering each
training fit at its own mean. Compare all three at every fixed rank
**1, 4, 16 and 64**. Within each official-category evaluation record, subtract the
**same official-category training mean** for all three projections. This compares
direction sets under one origin and denominator; it is not a geography-only
predictive model, nor is its energy freshly centered test covariance.

For each group count, fold, category and rank, retain the intersection on which
all three bases meet the original training count, numerical-rank and spatial
support rules. Each training basis needs at least rank + 1 rows, adequate
numerical rank and at least two distinct 20 km blocks. Geographic groups need
at least two original evaluation rows and blocks. After intersection, the
category's common evaluation set must itself contain at least two rows and two
distinct blocks. Keep every excluded record and reason. Zero total energy gives
undefined fractions, never a zero effect or an omitted denominator.

Retain exact common cell indices, per-block energy sums, group counts/spans and
support losses. On identical common cells, report total energy and projection
energy for official-type, geographic-group and pooled directions. Sum energies
before dividing for the primary descriptive aggregate. Also report an
equal-supported-type sensitivity, first pooling each type's supported folds.
Record the type/fold coverage. The two geographic constructions and different
ranks may have different common support: report each separately, and do not
attribute differences between their aggregates to capacity alone. Do not compare
these fractions directly with earlier aggregates on different support.

## Interpretation and stopping condition

A positive official-minus-geographic excess supports transfer beyond this
particular geographic construction at this representation and scale. A negative
excess is equally reportable. Neither result establishes superiority over
size/shape/acquisition-matched arbitrary partitions. All registered constructions,
ranks, support failures and both weighting summaries must be reported. No
p-values, confidence intervals, best setting or acquisition independence are
claimed. Native geometry, other encoders, all five representation families and
independent observations remain separate requirements.

Complete one independently verified operation, publish its full curves and
resource receipt, then close this supplement. Repeated reviews or extra control
grids are not its successor by default.

## Resource admission

Actual data remain closed until root binds final source hashes, the independent
verifier and the exact output paths in a separate admission. Include preflight
hashes, loading, computation, durable writes, readback and independent replay in
the complete budget. The four sources total 228,706,206 bytes. Eight complete
source traversals across main and verification would read 1,829,649,648 bytes;
confirm the verifier's actual read design before admission.

Whole-package ceilings are 2 GiB named logical reads, 32 MiB new output and
240 CPU seconds, with each sequential child limited to 300 wall seconds and
2 GiB peak RSS. Use one numerical thread per library, the existing 28 GiB shared
entry gate, at least 24 GiB available host RAM and 40 GiB output-volume headroom.
Small source/protocol/receipt reads are accounted separately and must fit the
same package ceiling. A single targeted retry requires a diagnosed failure and
remaining budget; it is not automatically available after a full failed pass.
Preserve failed attempts. No downloads, image inference, new banks, precision
reduction, deletion, service changes or national production are admitted.
