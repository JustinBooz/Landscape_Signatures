# Context availability versus validation support

**31 December 2026 — targeted response to the user's challenge. Metadata audit
complete; no context vectors, search indexes or scientific gates changed.**

The primary target is to map the existing visual representation through
pedestrian relationships. The national Package A implementation made a
validation-style support rule determine whether a descriptive context was
materialized: at least eight eligible neighbours and two recorded groups,
after excluding the anchor's own group. Calling failure of this rule “no
context” confuses acquisition support with geographic availability. This is a
target mismatch for the primary descriptive mapping product.

## What the saved metadata establish

All 1,298,354 eligible attached anchors were counted using only saved donor,
group and exclusion counts. At 500 m, the 120,710 unsupported anchors comprise:

| Disjoint reason under the existing donor exclusions | Anchors |
|---|---:|
| No eligible neighbours | 25,713 |
| One to seven neighbours, fewer than two groups | 7,113 |
| One to seven neighbours, at least two groups | 74,891 |
| At least eight neighbours, fewer than two groups | 12,993 |

Thus **94,997 of the 120,710 unsupported anchors already have neighbouring
observations after all existing exclusions**. Their means were left missing
because of the support threshold, not because no observation exists nearby.

| Definition | 500 m anchors | Fraction of eligible anchors |
|---|---:|---:|
| Current eight-neighbour/two-group rule | 1,177,644 | 90.70% |
| At least one neighbour, retaining current exclusions | 1,272,641 | 98.02% |
| At least one neighbour, including the removed same-group neighbours | 1,291,611 | 99.48% |

The last row is an exact count counterfactual from saved metadata, not newly
computed means. It still preserves fit-only donors, complete views,
identity/self exclusions and the original public-network attachment and walking
distance rules. It does not open protected scores or establish independent
observations. Only 6,743 attached anchors would have no neighbours under that
count definition.

The effect is greater at the fine scale central to the user's aim: at 100 m,
the existing rule retains 157,390 anchors (12.12%), although 1,047,980 (80.72%)
already have at least one neighbour after current exclusions. Reinstating
same-group neighbours increases that latter count to 1,130,246 (87.05%).
One neighbour is sparse evidence about a surrounding landscape, but it is
observed relational information and can be displayed with its support.

Recorded group structure also differs by source. In this audit, same-group
removal affects Mapillary anchors; no such neighbours were removed for Google
or Apple anchors within these radii. Two recorded groups therefore must not be
presented as a uniform guarantee of two independent acquisition campaigns.

## Distinct attachment losses

Another 624,151 panoramas have permitted complete scores but do not pass the
public-network attachment gate. This precedes the population above. The gate
uses a 10 m projection limit and retains unmatched, prohibited, unknown,
ambiguous and vertically ambiguous statuses. Failure is not evidence of no
surrounding landscape. Neither are all these observations safe to attach by
simply increasing a distance threshold: bridges, barriers and pedestrian
restrictions can matter. Existing local descriptions remain available.

## Consequence for the work

The strict national fields remain reproducible measurements of their stated
population. They should be treated as an acquisition-controlled variant, not
the sole definition of observable pedestrian context. The proposed correction
is recorded once in [future work](FUTURE_WORK.md#national-a-retrieval-method-decision-31-december-2026): distinguish descriptive context from independent
validation support before investing in another retrieval implementation.
Sparse support should be reported, not silently equated with no context.

The approximate-search failures remain genuine failures of that search
configuration. They do not invalidate the completed descriptive fields or
justify blocking all mapping products. A fresh recall panel would test search
accuracy, not whether the added spatial representation serves the mapping aim.

Evidence: `review/context_support_rule_audit.json` under the national A root,
SHA-256 `3b7e5ab7b0da5d09a5c072879227a6b2d77ec613477ef7bdd6479b7561d0aaef`.
All radius and source counts reconcile with the saved national totals. The
scan selected 90,235,720 logical bytes, took 1.52 s, and recorded 8,531,968
physical read bytes with a warm cache. No scores, graphs, archives, means or
indexes were read or recomputed. Source semantics were checked in
`package_a_contexts.py` and `national_a_materialize.py`.
