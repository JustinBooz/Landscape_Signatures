# Exact-graph scale sweep (deliverable 4, registered 2026-09-26 05:10; user "go" 05:03)

**Question.** Across a dense range of scales, what contiguous structure does the exact direct-token
graph of all 15,902,406 eligible images show, with what support, what stability across seeds and
what sensitivity to capture source, without any scale being selected by the instrument?

**Input.** The shared-neighbor Jaccard graph of the exact top-50 neighbors
(`graph_snn_jaccard_k50_sketch2048_atomtoken_exact.npz`, 346,552,202 edges after the step's 0.08
weight prune; edges carry exact similarity, positional overlap and minimum retained cells).

**Runs.** Leiden (RB configuration, cuGraph on the 4090 in the `rapids_umap` env) at resolutions
0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 3.0, 4.0, 6.0 (13 values, roughly log-spaced,
a computational ladder: its spacing sets the finest scale distinction that can be read, nothing
finer exists between two neighbouring values) × seeds 0, 1, 2 = 39 partitions, plus the seven
HDBSCAN tiers already computed (RESULTS 2026-09-26). The cuGraph implementation differs from
igraph-leidenalg; both run to their own convergence rule; the existing CPU partition at resolution
1.0 (10-iteration crash-retry) is compared with the cuGraph run at the same resolution as the
sensitivity check on the implementation.

**Columns per run and per community (never filters).** Number of communities; size distribution;
per community: image count, retained-cell distribution (support), source composition against the
corpus composition (capture sensitivity: entropy and the share of the dominant source and of the
dominant capture day where sequences exist), spatial spread (5-km blocks occupied, share of images
in the modal block, mean pairwise block distance on a ≤ 1,000-image sample), and stability: for each
community the best-match Jaccard against the partitions of the other two seeds at the same
resolution, and across resolutions the containment of each community in its parent community at
the next coarser resolution (how partitions nest). Per resolution: ARI and AMI between seeds.

**Reporting.** All 13 scales side by side (the continuum reading is a result, not a failure);
gradients and uncertain boundaries reported as low stability or low containment, not removed.
Photographs illustrate, drawn across the size distribution.

**Not decided here.** Which scale, if any, corresponds to a geographic region; that is read from
the columns together with the direction atlas and the HDBSCAN tiers.

Code: `scripts/one_off/exact_graph_scale_sweep.py` (drives `leiden_parallel`'s GPU worker per run;
receipts per run; resumable), `scripts/one_off/exact_graph_scale_columns.py` (the columns).
