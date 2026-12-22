# Source-balanced ViT-L region-context sample (2026-09-24)

The 110-photo region-context probe was too small to represent the national
dictionary and exposed polysemous atoms and locally ambiguous outdoor
underpasses. This larger **unlabeled exploratory fit** draws exactly four
code shards from each of the eight capture sources, at sorted-shard
quantiles 0.10, 0.35, 0.65 and 0.90, then 128 deterministic valid
photographs per selected shard. That is 4,096 images / 262,144 regions,
source-balanced rather than national-prevalence weighted. Exclude the
128 fixed reference and 75 tunnel-challenge UIDs/global rows from fitting.
Check global-index/shard/local identity against the accepted index.

Reconstruct normalized 1,024-D region vectors from the converged ViT-L
SAE codes and atom dictionary. Fit PCA-64 on the selected regions,
then K-means-64 and K-means-128 with fixed seed 20260924 and ten
starts. Persist selected rows, source counts, training vectors, model
parameters, fit assignments and cluster/source support. Assign the
existing 18 cell-reviewed and 75 image-reviewed challenge photos only
after fitting. Report their E/C/U contingencies and source coverage;
do not select a winning K, label clusters, or set a mask from them.

This is not yet a full-corpus fit: four shards per source cannot fully
represent seasons, geography, rare exterior elements or changing
capture methods. It is a scale-up feasibility check for context
separation and identifies clusters needing direct exemplar review.
Run the heavy fit through the repository memory gate; checkpoint
extraction and fitting separately.
