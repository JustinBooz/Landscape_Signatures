# Direct atom-token candidate recall correction, 2026-09-25

The exact sparse token-field kernel remains the primary image comparison.
The existing 127-dimensional pooled mean is only a candidate generator. Its
top-100 shortlist fails a fixed 768-query, eight-source, four-mask-coverage
audit: exact-token top-50 recall against the broader exact pooled top-500
is 0.6277 mean and 0.3878 at the tenth percentile. Thus the queued
top-100 exact rerank, graph and Leiden chain are stopped; no cluster or region
from that shortlist is admissible.

The next audit uses the same queries and all 15,902,406 eligible pooled
vectors. Search an ordered top-2,000 reference and exact-score every candidate
using the original sparse token-field kernel. Report top-50 recall at prefix
widths 100, 200, 300, 500, 800, 1,200, 1,600 and 2,000 by source and retained
cell count. These widths are **computational search points, not accepted
scientific dimensions or a preselected graph K**. If recall does not saturate
at a feasible width, add an independent atom-derived candidate family and
re-audit its union. Pooled-prefix saturation alone does not prove global
direct-token neighbor recall; graph and region acceptance also need support
stratification and photographic checks.

The next candidate family is a 512-coordinate signed CountSketch of the
retained **sparse atom-token field**. Before hashing, it projects exact 8×8
positions onto the first 24 eigenmodes of the same smooth Gaussian spatial
kernel; these modes account for 95.118% of that kernel's positional trace.
Each retained nonzero token contributes all its original atom activations,
L2-normalized as in the final kernel. The image sketch is normalized only
after all observed tokens have contributed. This is a candidate index, not
a replacement metric or an explanatory-axis fit. Measure its recall and the
union with pooled candidates on the fixed 768-query source/coverage audit
before any full-data graph rerank.

The atom-derived sketch is complete for all 15,902,406 eligible images. On
the same 768 queries, its first 100/200/500/1,000 candidates recover
0.8989/0.9581/0.9864/0.9945 of the exact-token top 50 within the union of
the pooled top 2,000 and sketch top 1,000 (tenth-percentile recall
0.7347/0.8776/0.9796/1.0000). The pooled first 500 recover 0.8006
(tenth percentile 0.5102) against that union. This justifies developing a
full-corpus atom-derived candidate index, with its approximate-search recall
audited against the exact sketch search. The union is still finite: none of
these figures establishes exact global token-neighbor recall or accepts a
graph, cluster partition, or geographic region. Receipt:
`graph_pipeline/outputs_v2_vitl_direct_atom_candidate_audit_20260925/spatial_sketch_audit.json`.

A bounded-GPU sharded IVF pilot searched the complete sketch for those 768
queries. With 8,192 coarse lists and 256 probes, its first 500 candidates
recover 0.9909 mean (0.976 tenth percentile) of the exact global sketch
first 500. The direct sparse-token rerank of the IVF shortlist recovers the
fixed union-reference top 50 at **0.9815 mean / 0.9592 tenth percentile**
with 500 candidates and **0.9883 / 0.9796** with 1,000. The latter is the
current whole-corpus retrieval width; it is a measured computational
shortlist, not an explanatory dimension or graph K. The 1,000-candidate
result still has 20/768 queries below 0.9 recall and 11 below 0.8, with the
worst concentrated in Flickr and Commons. These low-recall cases need a
separate confidence badge and candidate-family challenge before any graph
or geographic interpretation is claimed for them. The finite union reference
still does not establish exact global token-neighbor recall. Receipts:
`/media/jubooz/DISK_1/v2_direct_atom_spatial_sketch_20260925/ivf_pilot/{pilot.json,token_recall.json}`.

## Amendment, 2026-09-25 12:50 (Claude session; user rulings in DECISIONS 2026-09-25 12:50)

The exact sparse token-field kernel remains the only image metric. Candidate generation changes:

1. **Two proposer families, both atom-derived.** (a) The signed CountSketch of the exact token
   field is built once at width 2,048 (24 spatial eigenmodes; encoding is width-independent) and
   narrower widths 1,024 and 512 are obtained by folding bucket pairs modulo the width in float32
   and renormalizing the folded vector. (b) A truncated exact kernel: every retained token is
   projected onto the top-R eigenvectors of the uncentered atom Gram and onto the leading spatial
   eigenmodes of the positional kernel, giving a deterministic image vector whose inner product is
   the exact kernel minus a tail bounded by the discarded eigen-energy. The pooled 127-dimensional
   mean is kept only as a third, already measured family.
2. **Union oracle and rule.** On the fixed 768 queries, each family's top-2,000 is exact-scored;
   the oracle is the exact top-50 within the union of all families. Recall is reported at prefixes
   K ∈ {50, 100, 150, 200, 300, 500, 1000, 2000} per source × coverage stratum, with the standard
   deviation of (proposer score − exact score). The registered rule selects the smallest
   (family, K) with mean top-50 recall ≥ 0.95 and 10th-percentile recall ≥ 0.85 over the 32 strata,
   with K ≤ 512; if no family passes, the union of (a) and (b) is audited at the same prefixes
   before any width is increased. Prefix widths remain computational search points.
3. **Full search and exact rerank.** The selected family is searched exhaustively (fp16 inputs,
   fp32 accumulation and scores, GPU-merged top-K, receipts per chunk × block). Every candidate is
   exact-scored by a GPU port of the certified kernel, admitted only after 1e-5 relative agreement
   with `direct_atom_exact_kernel.pair_batch` on ≥ 10⁵ pairs spanning all sources and coverage
   bands; the 8-process CPU rerank remains the fallback. The graph files keep the existing
   neighbors / distances / overlap layout and add a per-edge minimum retained-cell count
   (`support_k50_<tag>.npy`). Low support and low positional overlap are reported columns on every
   edge, never a filter.
