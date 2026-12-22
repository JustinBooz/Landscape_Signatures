# Biel two-H100 concurrency benchmark — 2026-10-05

Completed the fixed 768-image natural panel on two H100 SXM cards in EU-FR-1. The pod is stopped; console confirmed $0/hour. Provisioning-to-stop compute cost was below $0.60, within the approved $2 cap (final invoice not yet reconciled).

Four independent GPU processes used disjoint 16-image batches and all 54 whole CPU cores available under the container's 54.4-core quota. The offer advertised 56 vCPUs. BLAS/OMP threads were one; MoGe batch one and attention query chunk 1094 were unchanged. Verified image decoding and bounded checkpoint writes overlapped compute. Thirteen focused CPU tests passed before launch.

## Results

- All **768/768 strict and canonical parity comparisons passed** against the existing H100 natural-panel outputs; 489 measured, 279 excluded. No observation overlap or missing identities. This does not resolve the separate historical-native equivalence failures.
- Total launcher time **111.129 s**, including full teacher-asset checksum verification, four model loads, kernel autotuning, extraction, output writes and parity comparison. Overall cold-run rate **6.911 images/s**.
- Individual worker extraction loops, each 192 images: **58.821, 59.611, 55.139, 55.978 s**. These still include initial kernel autotuning. Do not extrapolate cold-start rate as a sustained throughput ceiling.
- Post-hoc warm-up diagnostic: the final eight batches per worker (512 images total) occupy a conservative union interval of **22 s**, based on checkpoint timestamps rounded to seconds: approximately **23.3 images/s**. This is a short, post-hoc diagnostic, not a separately registered sustained-throughput test; batch eligibility and startup effects vary. A naive extrapolation gives **5.3 hours / $37** for 445,563 inputs at $6.98 GPU/hour, excluding other stages and storage. It does not establish the proposed 2–4-hour production estimate.
- Peak allocated GPU memory per process **7,440,644,096 bytes**. Memory capacity is not saturated; this measurement alone does not identify the remaining runtime bottleneck.

## Decision

Concurrency preserves the measured outputs. A full extraction launch is not implied by numerical parity alone: the sustained rate is not yet established, and the full student adapter and capture-aware partitions remain unfinished. Preserve the warmed per-process caches for reuse; record explicit model-ready, per-batch compute, decode and write timings before deriving a production estimate. No further paid run is started by this report.

## Evidence

Local receipt root: `v2_data/cloud_biel_full_20261005/parallel_20261005/` (`registration.json`, `resource.json`, `analysis.json`, `results/summary.json`, per-worker parity/checkpoint receipts, `gpu.csv`). Raw outputs remain on volume `k73vb6g36d` at `/workspace/biel-full/parallel_20261005/results/`. Pod `2pbeujg593bg3l` is stopped. Code hashes are in the summary and registration; raw NPZ checksums are in the checkpoint receipts. Scientific and human-perception validation are not run by this benchmark.
