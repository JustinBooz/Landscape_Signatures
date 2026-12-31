# National A: unsupported-local-query qualification addendum

**Registered 31 December 2026 before retrieval qualification outcomes.**
This strengthens the existing [retrieval supplement](package_a_national_retrieval_20261231.md).
The original 96 queries, model, indexes, metrics and population remain unchanged.

The completed metadata census finds 120,710 eligible local-query anchors without
supported 500 m context. The original recall panel selects only context-supported
queries. Its conditional recall therefore does not directly cover this 9.30%
of the local-query population. An independent bounded methodological opinion
is retained at `review/unsupported_query_qualification_opinion.md` under the
national A evidence root.

Freeze a separate metadata-only panel before inspecting retrieval outcomes:
up to 12 anchors per original source code among `supported[:, 2] == false`.
Use seed 20261232, select up to 12 occupied 20 km LV95 cells uniformly without
replacement within each source, and select one anchor uniformly within each
selected cell. Sort final IDs. Record actual available cells/rows and selected
counts, binding, original-panel hash and this addendum's hash. Unsupported is a
distinct support label, not silently included in the supported low stratum.

For each selected query search every provider's full **local** reference using
the existing group exclusion, >=100 km geographic separation, exact float64 L2,
raw and diversity rankings, recall@8 denominator and declared search depths.
No unsupported context vector is opened. Require pooled recall >=0.95 and each
nonempty original-source x target-provider stratum >=0.90 separately for raw and
diversity lists. Missing exact denominators remain explicit and are not passes.
Keep per-query exact and approximate IDs, depths, counts and recall.

National local-query search requires both the original qualification and this
supplement to pass. The existing allowance of one diagnosed global depth
escalation is shared across both panels, not replenished. Retain first-pass
receipts. Supplemental checks may reuse verified exact reference results when
only approximate search depth changes. No metric, population, thresholds or
index construction parameters change in response to outcomes.

This is a finite addition of at most 144 local exact-reference comparisons.
Run after the original qualification process releases its index copies, using
the existing memory gate, bounded reference blocks and workstation headroom.
Approximate scheduling must reproduce the scalar path on both fixed panels
before national batched production. It is an accuracy gate, not another
scientific place-recurrence experiment or an extra package.
