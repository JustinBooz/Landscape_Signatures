# Biel H100 extraction parity and bounded throughput, 2026-10-05

Registered before cloud comparison outcomes. User requests numerical parity and a larger throughput benchmark. Reuse the existing H100/network volume, preserve sealed inputs, stop compute after receipts return. Operational ceiling: remaining original $5 compute allowance (previous session upper estimate $1.30); maximum new GPU session 50 minutes at the observed $3.49/h. No full extraction or training.

## Fixed panels and references

Freeze 16 native observations: first two observation hashes per native source (eight sources); add 16 new observations in source round-robin hash order. Native references are the original verified city scene graphs and independently extracted native33 token archive, joined by global index and exact pixel hash. Rehash each selected scene archive/sidecar against its original receipt. Preserve token extraction receipts and file stats; transfer selected native token slices, hashed in a fixture (not a new full-token-archive verification). All JPEG and canonical pixel hashes remain checked on the destination.

Freeze disjoint benchmark panels before outcomes: 768 observations by observation-hash order after skipping the earliest 128 remaining hashes, approximating the rendition population mixture; 256 source/generation-balanced observations. These are engineering workload samples, not independent landscape validation or a final deduplicated training population. Report exact panel composition and exclusions. Repeated captures remain part of workload, not independent scientific evidence.

## Checks and acceptance

1. Compare H100 singleton outputs against historical native references: patch aligned vectors, support, four-layer partitions, part vectors, directed attention, head dispersion, depth, validity, orientation and reliability tiers. Match part labels by maximum-overlap one-to-one assignment before comparing part statistics; do not hide partition changes.
2. Compare batch 8 and batch 16 against the same H100 singleton outputs, MoGe batch fixed at 1. Compare every stored array and masks, including sparse atom identities/values. Treat category changes and changed finite/unknown patterns as failures, even if most values agree. Report failures, not just a pooled pass.
3. Independently recompute dense per-image attention and direct indexed reductions from real Q/K for four fixed images/all layers and compare the chunked aggregation, including excluded support and prefix mass. This small bounded per-image reference is not a corpus pairwise matrix.

Predeclared conservative numerical engineering gates: exact identity, eligibility, masks, finite/NaN/Inf patterns and discrete codes; exact partition recovery modulo node labels. Quantized vectors: normalized RMS error <=1% and minimum per-vector cosine >=0.999 (accounts for int8 storage; not a semantic-equivalence claim). Attention: atol 1e-4, rtol 1e-3; independent same-Q/K oracle: atol 2e-6, rtol 2e-5. Depth/normal and remaining continuous stored outputs: atol 1e-4, rtol 5e-3. Sparse codes require matching IDs/order and activation tolerances; order/tie failures are separately visible and cannot silently pass. These are conservative migration gates, not improvement thresholds. Failures block numerical certification, not diagnostic benchmarking. Do not loosen gates after seeing outcomes; isolate causes in later versioned tests.

## Throughput

Timed operations include canonical JPEG reading/decoding, hash checks, full teacher calls, cuts/geometry, atom coding, attention and checkpoint writes/hashes. Model/asset loading, fixture checks, warmup, resume verification and transfers are reported separately. Warm up on parity observations, then compare batch8 and batch16 on the same 128 balanced observations in opposite order across two halves. Choose the faster passing batch; if neither passes, benchmark batch8 only as an explicitly uncertified diagnostic. Run the selected configuration on both full fixed panels (1,024 images), with unique generation directories and retained per-batch receipts. No checkpoint reuse may be counted as inference throughput.

Report per-source/generation observation counts, valid output/exclusion counts, batch latency distribution, GPU allocated/reserved peaks, host RSS, output size and free space. Whole-package projections use the proportional panel only, state the current 445,563 rendition denominator and include model startup; bootstrap contiguous timing blocks for a workload variability interval, not scientific confidence or a guarantee about full-run cost. Assembly/adaptation, training, failures, cold storage and full-run hardware variability remain outside an extraction-only extrapolation. Provider-balanced stress numbers are separate. Preserve all seeds (20261005), input/code hashes, selected IDs and pass/fail receipts. Human validation remains not_run.

## Bounded optimization amendment (after baseline, before optimization outcomes)

User challenges the unoptimized H100 throughput. The completed baseline remains a correctness-first diagnostic, not a hardware-optimized estimate. Under the remaining original $5 aggregate compute cap, profile one warmed batch with synchronized stage timing, then compare (ViT batch, MoGe batch, attention query chunk): (8,1,128), (16,1,1094), (16,4,1094), (32,4,1094). A full 1,094-query attention block is bounded per photograph, fits H100 memory and preserves the all-key softmax; it is not a corpus all-pairs calculation. No change to model weights, masks, resolution, teacher settings, precision or output fields. Compare each candidate on all 32 frozen parity photographs against saved H100 batch-eight results before timing. Time each on the same first 256 proportional-panel observations, then repeat in reverse configuration order to expose order/cache effects. Keep profiling synchronization overhead out of throughput, and separate CPU worker time (overlaps) from wall time.

Additional **sparse-map equivalence** check: codes are atom-ID/activation pairs, so compare exact sorted active-ID sets and corresponding activation tolerances rather than their tie-sensitive rank positions. Preserve the original strict-rank failures and never call the original certification passed. This additional comparison was motivated by the completed baseline audit: two rows have identical sets with rank swaps. The code must reject missing/replaced atoms. All other gates remain unchanged, including exact masks, categories, partitions and missingness. H100 self-equivalence is not historical local-extractor certification. Failed candidates may have diagnostic timings but cannot be selected as fidelity-preserving improvements. Record every candidate, not just the fastest one. Stop GPU after at most 25 minutes and return receipts.

## Withdrawn available-card comparison proposal (2026-10-05)

The proposed single-4090 comparison was a poor test of an optimized Biel
pipeline. A 4090 Pod was provisioned, then stopped before any data upload or
benchmark. Console verification showed $0/hour for all Pods. No result exists
from that proposal. The replacement hardware/configuration plan is registered
in `biel_cloud_hardware_test_plan_20261005.md` and uses no paid compute until
its configurations and decision tests are ready.
