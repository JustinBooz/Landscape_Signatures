# Parallel execution of native-region null draws (2026-09-23)

User observed idle physical GPU 1 and requested that the native region work use it more fully.
Inspection showed s44 runs each of 200 smooth-field draws in a serial loop: after a GPU-generated
field, contiguity-constrained Ward and nine-rung boundary refinement run on one CPU thread while
the GPU waits. This execution amendment schedules independent draws in worker processes;
each draws the same registered variogram-matched field, applies the same weighted smoothing,
Ward tree, boundary refinement and contrast, and returns the same per-K size/contrast pairs.
All 200 draws, thresholds, adaptive units, capture checks and admission rules remain unchanged.
The draw seeds are independently derived from the registered NumPy seed, so realised draws differ
from the earlier serial GPU process, while the null law is unchanged. Worker outputs are collected
in draw order. The entire remaining s44 `analyse` source is executed verbatim from a
SHA-256-checked source; a code change refuses the parallel substitution.

`parallel_native_analyse.py` is the inspected scheduling patch and
`parallel_native_region_runner.py` pins its own SHA, the scheduler SHA, GPU sampler SHA,
worker count and physical GPU UUID beside outputs. A known-answer check using two draws on
registered partition cells produced identical per-region null size/contrast arrays (including
NaNs) with one worker and with two workers for the same seeds. The earlier fixed-input CPU/GPU
FFT comparison remains 3.8e-7 relative error. Progress is logged every five completed draws.
A short six-worker pilot confirmed all six CPU workers were busy and GPU 1 reached full utilization
during field generation; physical GPU memory was ~7.6 GiB. An unfinished 12-worker attempt then
reproduced the observed Ward tree (40,594 cells × 1,024 axes, 145 s), both stability views and
variograms. GPU 1 reached 100% and used ~15.2 GiB, but workers' host RAM grew to 2–10 GiB each:
the service reached ~70 GiB, exceeding its 65 GiB MemoryHigh setting, with ~30% full memory
pressure and no first five-draw log. It was stopped before a region receipt. An interim six-worker
dense attempt was also stopped before its null stage. The sparse ViT-L run uses twelve workers
under a 1200% CPU quota, 80 GiB memory ceiling and shared 60 GiB admission gate. The full-native
7B arm is initially armed with six workers under a 600% quota; its feature width is four times
larger, so peak RAM and GPU throughput need measurement after its fields are ready. The predecessor
serial stage was stopped during the first 25 null draws; it had no completed region receipt and
is not mixed into this generation. Results remain provisional until the full registered battery
and all real-data stages complete.

## Boundary-refinement execution amendment

A 6,000-cell real-data profile found boundary refinement took 29.1 of 30.9 s in `ward_labels`;
the Ward tree itself took 1.3 s. The original refinement computed distances from every boundary
cell to all K region means and only then masked means without two queen neighbours. The
`sparse_refine_native.py` executor materialises only those eligible candidate distances, with the
same squared-Euclidean calculation, smallest-index tie rule, move order and contiguity checks.
All nine rung labels were exactly equal to the original on the 6,000-cell sample; wall time fell
from 31.2 to 6.1 s. Ten synthetic cases (float32 and float64, including equal-value cells) also
matched exactly. Its SHA-256 is pinned beside the run. This makes a 12-worker ViT-L attempt
feasible under the memory ceiling; full-production throughput and peak RAM remain to be measured.

The production observed-data Ward/refinement stage on all 40,594 cells took 42 s with the sparse
executor versus 144–145 s with the dense one. In the 12-worker null stage, 20 of 200 draws had
completed by 13:17:56 (258 s including worker startup). A separate two-minute GPU 1 sample during
steady null work averaged 50.8% utilization, was above 50% in 53.3% of half-second samples, and
reached 100%; VRAM stayed at 15,228 MiB. Host service memory was ~20–30 GiB with zero cgroup
memory-high or OOM events at this point. These are execution measurements, not region results.

At 13:36 one process ended abruptly after 165/200 draws. `ProcessPoolExecutor` raised
`BrokenProcessPool`; the service reported a 39 GiB peak, below its 65 GiB MemoryHigh and 80 GiB
MemoryMax limits. The cause is unresolved because that worker emitted no Python exception and
system journal access is unavailable. The unfinished run held its null outputs only in RAM. The
replacement scheduler writes each independent draw atomically to a small `.npz` checkpoint and
validates seed, variogram, scale, contiguity and cell-count identities before reusing it. A
three-draw GPU test verified complete replay, one missing-draw replay and refusal of changed
scale. Worker fault tracing is enabled. The full test still requires all 200 draws; a partial
set cannot produce a region result.
The production cache began writing at 14:04:13; 11 complete draw files were present by 14:04:27.
Draws 0 and 10 were inspected for their stored seeds and nine per-rung arrays.
