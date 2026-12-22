# Biel H100 concurrency sweep — 2026-10-05

Two H100 SXM GPUs, unchanged measurements, batch 16 / MoGe 1 / query chunk 1094. Tested 2, 4 and 6 GPU processes per card, all 54 quota-supported whole CPU cores divided among the cut pools, BLAS/OMP one thread. Four unmeasured warm-up batches per worker, a synchronized start barrier, then three fresh-output repetitions of the same 768-image panel. Full image decoding and checkpoint writes are timed; model loading and parity comparisons are outside the timed repetitions. Seventeen focused CPU tests passed before launch.

| Workers/card | Pass 1 images/s | Pass 2 | Pass 3 | Median | Strict parity |
|---|---:|---:|---:|---:|---|
| 2 | 27.32 | 32.02 | 41.99 | 32.02 | 2,304/2,304 |
| 4 | 27.87 | 45.14 | 41.52 | **41.52** | 2,304/2,304 |
| 6 | 24.85 | 37.56 | 40.59 | 37.56 | 2,304/2,304 |

Each pass preserves 489 measured and 279 excluded observations. These are repeated engineering measurements of 768 images, not 6,912 independent photographs. All tested output fields pass the existing strict H100-reference comparison. Historical-native parity is a separate gate, not resolved here.

Four workers/card wins the registered median criterion. Six has a lower median, but the experiment does not establish a unique optimum: the last two-worker pass is as fast as the four-worker median, and all configurations show substantial early-to-late improvement. Warm-up was not sufficient to eliminate all timing drift. Eight workers/card was **not run**: the bounded sweep ended after 479.4 seconds with less than its required 90 seconds remaining to start another configuration. This was the budget/time guard, not an out-of-memory or parity failure.

The four-worker median projects 445,563 inputs to **2.98 hours / $20.81 GPU compute** at $6.98/hour, if the rate and eligibility mix hold. This is a projection from a short repeatedly read panel, excluding startup, storage, adaptation and student fitting. The first four-worker pass instead projects about 4.44 hours; use that variation rather than presenting a three-hour guarantee. These warmed measurements supersede the earlier post-hoc 23.3 images/s diagnostic for planning, while both receipts remain valid observations of their protocols.

Peak reserved PyTorch memory was about 8 GiB per process; sampled device memory at six workers/card was about 55 GB/card. CPU-side decode waits across all workers were 0.5–5 seconds per pass, compared with aggregate compute submission intervals of 71–290 seconds; asynchronous writer queue wait was negligible. These intervals overlap across workers and cannot be summed into elapsed time. Compute submission includes GPU execution, CPU cuts and synchronization, so this is not proof of a GPU-only bottleneck. A 100% sampled GPU utilization reading is likewise not evidence of maximum end-to-end throughput.

Pod `2pbeujg593bg3l` is stopped; console verified $0/hour. Displayed balance decreased from $7.17 before restart to $6.06 after stop (about $1.11; invoice not reconciled). Combined with the previous benchmark, this remains within the approved $2 ceiling. Raw outputs and caches remain on the existing volume, no full extraction or training launched.

Evidence: `v2_data/cloud_biel_full_20261005/concurrency_20261005/registration.json`, `resource.json`, `results/sweep.json`, individual worker timing/parity/checkpoint receipts, `gpu.csv`. Raw NPZ files remain under `/workspace/biel-full/concurrency_20261005/results/` on `k73vb6g36d`. CPU tests: `test_parallel_teacher.py`, `test_teacher_batches.py`, `test_teacher_engine.py`, `test_teacher_core.py`.
