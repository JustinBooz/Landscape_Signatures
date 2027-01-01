# Workstation training readiness

**1 January 2027 · spatial lane · preliminary capacity assessment complete; full training readiness and field fitting remain unrun.**

The national domain/operator checkpoint establishes that the inputs and operator fit. It does **not** establish that the complete geographic fit fits RAM/VRAM or finishes within a reasonable period. The earlier 289.54 GB figure was final coefficient storage, not training peak memory. A three-to-four-week completion claim is currently unsupported. This assessment preserves the full bodily-navigation target, all road types, capture locations, original measurements, float64 arithmetic and protected outcome roles.

## Capacity and the implementation it requires

The workstation has 125.06 GiB physical RAM, about 94.04 GiB available at the readiness snapshot and no swap. The RTX 5090 and RTX 4090 have separate approximately 32 and 24 GiB memory domains. CUDA device order differs from `nvidia-smi` order on this host; every probe binds the actual GPU identity. The user subsequently directed use of the whole 5090 as well: both cards are training resources, with only measured desktop/live-service headroom reserved. Output disk EXTERNAL_2 has about 340.34 GiB free; mounted NVMe DISK_1 has 143.40 GiB free for bounded temporary staging. These are snapshots, not reservations.

| Allocation | Float64 size | Required treatment |
|---|---:|---|
| All 2,112 coefficients at every raw graph node | 269.66 GiB | A derived, sharded output; never one live optimizer vector |
| Eight H columns at every node | 1.02 GiB per array | Process contiguous column blocks; count every solver temporary |
| Coupled Q64 vector | 8.17 GiB per array | Retain global coupling; host RAM or explicit sharding across both GPUs are implementation options |
| Four to seven Q64 work vectors | 32.69–57.20 GiB | Budget remaining inputs, factors, inner solves and live services explicitly |
| Existing mass/stiffness matrices | 1.31 GiB combined | Reuse; never form the dense consistent-mass inverse |
| Fit h cache | 52.77 GiB, source float32 | Stream or temporarily stage in the access order actually needed; do not silently expand the entire cache to float64 |

A full Q64 inner mass solve on top of the outer Q vectors would add tens of GB and can exhaust RAM. Evaluate that inner spatial action in coordinate blocks while preserving the globally coupled outer Q system. The outer vectors can themselves be sharded across both GPUs if the observation coupling and transfers are implemented explicitly; host-only Q is not a requirement. The same applies to the preconditioner. Count pinned buffers, NumPy/Torch copies, sparse-library workspace and validation as live allocations, not just model parameters.

Several tempting intermediate arrays are prohibited by size: all per-capture content/configuration cross matrices would be about 7.03 TB; all fit-capture 64×64 configuration matrices about 220 GB; a node×cell×configuration tensor about 561 GB. Build exact contractions in tiles. The old reduced-basis implementation's `65 P²` Grams must never be used with P equal to 17.1 million nodes.

Use contiguous H-column shards and atomic replacement of one block at a time. A second full field cannot fit on the output disk. For Q cross-terms, load one complete H node block into RAM and gather capture values from RAM; avoid random reads across a row-major 280 GB field. Repeated metadata passes and GPU contractions still need timing. Stage bounded hot work on NVMe, keep one authoritative field on the mounted output disk, and remove only temporary working copies after verification. No standing duplicate backup or original-data deletion is required.

## Both GPUs and released service capacity

The user's instruction makes both the 5090 and 4090 available for numerical work. Their approximately 56 GiB combined VRAM can support **explicitly partitioned model state and working arrays**. It cannot be treated as an automatic single-device 56 GiB allocation. The initial independent-block implementation is one use of both cards, not the limit of the design.

For the coupled Q system, partition output coordinates across devices and preserve their cross-coordinate observation terms. Measure bounded tile exchanges and all-reduces, local workspace, transfers and convergence before choosing this over host-state/GPU-action execution. Independent coordinate fits would change the model and are not an acceptable shortcut. The eventual partition can be unequal to reflect each card's available memory and measured throughput. No distributed Q solver has yet been implemented or timed.

Under the user's authorization, three inference services were stopped and confirmed inactive: `gp-landscape-index-public.service`, `landscape-index-20261019.service`, and `biel-visual-graph-local.service`. Available RAM increased from 101.02 GB to **112.50 GB (104.78 GiB)** in the immediate snapshots. No compute process held GPU memory before shutdown; the gain is host capacity and prevention of on-demand inference contention, not a measured VRAM release. Desktop, static pages, tunnels and unrelated numerical work were left running. Models, unit configurations and data remain intact. These inference endpoints are unavailable while the services are stopped.

To restore them after the training resource window: `bash /media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/bodily_network_field_20270101/readiness/restart_inference_services.sh`. The corresponding `service_pause.json` records before/after states and the exact restart command. They remain stopped at this checkpoint; restoration is not silently claimed.

## October evidence and what changes

The inspected October code allocated a dense landmark-feature Gram of `8 m²` bytes. At m=27,712 that is about 6.14 GB; the eigensolver path could require four Gram-sized buffers plus cross statistics, rows, factors and an up-to-8-GiB CSR cache. This is an identifiable memory escalation mechanism. The bounded audit did not find a measured local geographic OOM receipt proving the exact cause of the H200 migration. A documented RTX 4090 OOM and 8,192→1,024 batch fix belonged to a separate visual evaluation and must not be misattributed.

The new graph formulation avoids that particular dense landmark Gram. This advantage does not eliminate working-vector, factor-fill, cross-term or iteration costs. The detailed audit and allocation table are in the versioned readiness evidence directory; no October outcomes were rerun.

## Claude review and decisions

Actual Claude Fable reviewed the full allocation evidence in the existing spatial session. Its conclusion is that the present design establishes output-storage feasibility, not whole-training readiness. It recommends a shared scalar H operator with streamed right-hand sides, an explicit preconditioner, and treating the full H field as a derived output rather than keeping repeated whole-field optimizer states.

A promising preconditioner is the lumped-mass version of the spatial precision, used **only to accelerate solving the original consistent-mass system**. If D is row-lumped mass, M≤D≤3M for this P1 graph mass. With A=κ²M+S and nonnegative observation Hessian R, P=R+λ A D⁻¹ A satisfies P≤R+λ A M⁻¹ A≤3P in exact arithmetic. This gives a useful spectral bound if P can be solved accurately. It does not prove that a sparse factor fits RAM, that an explicit fourth-order matrix is numerically stable, or that an approximate partition preconditioner retains that bound. The needed sparse-factor/AMG bindings are not installed in the current conda environment. Factor ordering, symbolic storage and numerical workspace must be accounted before a full numeric factorization.

Coordinator corrections to the review:

- The frozen state has **64** cell matrices; the review's reference to 128 is incorrect.
- A Q Schur-complement operator can require full H solves at each outer action. That potentially expensive route is not adopted by default. Alternating H|Q and Q|H keeps H fixed during the Q inner solve; convergence of the coupled objective remains required.
- On-demand H evaluation trades storage for recomputation; it is not automatically cheap.
- Symbolic factorization estimates structural factor storage for a chosen ordering. It does not by itself certify every numerical workspace peak, and it also consumes resources.
- Unobserved components remain represented with explicit support limitations. Their residual can be analytic zero only under a bound separable zero-centered prior; a background prediction is not observed landscape evidence.
- A neural or hierarchical geographic estimator is a legitimate alternative if the linear route proves impractical. It changes the estimator and needs an explicit decision; national scope and bodily-network structure remain mandatory.

## Measured whole-national GPU result

The RTX 4090 successfully applied the float64 spatial penalty to **all 17,136,631 nodes** in blocks of one, four and eight output coordinates. This was one full-national probe using synthetic vectors and saved operators, not a fitted geographic field. Neither imagery nor visual outcomes were read.

| Simultaneous coordinates | Operator time | Peak GPU memory reserved |
|---:|---:|---:|
| 1 | 0.131 s | 3.09 GB |
| 4 | 0.610 s | 6.67 GB |
| 8 | 0.980 s | 11.60 GB (10.80 GiB) |

Peak process host RSS was 3.60 GB (3.35 GiB). All columns required 19 inner mass iterations, with fresh relative residual at most 4.99e-11. National constant-stiffness and constant-penalty checks passed exactly. The seeded first column agreed with the independent CPU reference to 2.85e-12 relative in output norm and 6.84e-15 in quadratic energy. A separate coordinator check assembled a dense 133-node graph with parallel edges, isolated nodes and three columns; direct solution agreed with the GPU action to 1.77e-11 relative. It exercised kernel row boundaries and padded columns without repeating the national job.

This establishes a credible local GPU execution route for the **spatial penalty**, in full precision and on the whole country. It does not measure the observation Hessian, training preconditioner, Q64 outer workspace, H/Q contractions, checkpoint I/O or number of coupled sweeps. The 0.980 s action is not a training iteration or an extrapolatable whole-training ETA. The 5090's desktop-use snapshot was unchanged; its memory was not pooled with the 4090.

The probe's preflight was conservative: 18 GiB GPU forecast, at least 4 GiB free-card headroom, 16 GiB host forecast and a 24 GiB available-RAM admission gate. These were coordinator safeguards for this bounded job, not user budget limits or permanent workstation caps. Three tiny source-check versions precede the single national run; corrections made iteration counting, CPU comparison and omitted-block handling explicit. No full-national retry or OOM occurred.

Actual Fable's same-session review took 126.9 s with no retry. Its 931-word response exceeded the requested 900-word output limit; that deviation is retained rather than described as fully budget-compliant. The CLI-reported incremental list-price estimate was USD 0.548, not a verified account charge or a user-set limit. Two Sol Medium workers handled the bounded October allocation audit and resource plan/probe. The subsequent user instruction to use the 5090 selected the additional concurrent capacity measurement below; all owned workers and probes are now complete.

## Measured concurrent two-card execution and transfers

A second registered measurement used **both cards concurrently**, with 16 float64 coordinates on the 5090 and eight on the 4090. Each process loaded M/S once, passed the tiny oracle, national constant identities and CPU sentinel, warmed its block, timed ten isolated actions and then ten concurrent actions behind a shared start barrier. The numerical functions are unchanged from the independently checked single-card implementation, as verified by coordinator AST comparison.

| GPU / coordinate block | Mean isolated action | Mean concurrent action | Peak GPU reserved | Peak process host RSS |
|---|---:|---:|---:|---:|
| RTX 5090 / 16 | 1.173 s | 1.200 s | 22.70 GB | 5.79 GB |
| RTX 4090 / 8 | 0.932 s | 0.932 s | 12.82 GB | 3.55 GB |

All inner mass solves used 19 iterations, with fresh relative residual below 4.73e-11. The concurrent workload completed 240 coordinate actions in 12.002 s, or 20.00/s. The sum of isolated per-card rates was 22.22/s; the finite workload leaves the 4090 idle for the final 2.68 s, so that gap must not be labelled a 10% contention cost. The 5090's mean action time increased about 2.3%; the 4090 was essentially unchanged. These rates describe the spatial operator only.

The complete post-gate process took 40.756 s and read 2,815,401,044 logical source bytes, exactly the registered two-load allowance, with no visual targets or full-run retry. The first 5090 tiny check failed because Triton used the default current CUDA device while tensors were on the other card; explicit current-device selection fixed it and one diagnosed tiny retry passed. The failure and retry remain recorded. Both devices stayed below their preflight forecasts. Their 16/8 block sizes and safety margins are this probe's configuration, not permanent utilization caps for training.

A separate, registered 64 MiB synthetic transfer test performed ten synchronized copies each way with exact destination equality. Median throughput was **12.61 GB/s from 4090 to 5090** and **12.70 GB/s in reverse**. CUDA reported direct peer access unavailable in both directions; the current CUDA/PyTorch cross-device copy path nevertheless worked. The topology is PCIe through a host bridge. Peak reserved tensor memory was 157 MB per card. This tests copies, not collectives or a distributed Q solve; actual sharded training must account for tile exchanges and repeated synchronization.

This measurement removes the assumption that the 5090 is unavailable and demonstrates useful concurrent computation. It does not establish a whole-training speedup, maximum feasible block size, convergence time or a final distributed architecture. The complete solver checkpoint below determines those choices.

## Finite readiness deliverable before a long run

1. **COMPLETE: measure the full-national operator in output blocks.** Use saved M/S and synthetic vectors, preserving float64. Verify the numerical action and measure actual GPU/host peaks. This tests hardware execution and does not estimate complete training by itself.
2. **NEXT, UNRUN: bind the observation system and preconditioner.** Derive exact attachment first/second moments from the existing candidates, retain all location IDs, specify unresolved-location treatment, and measure the scalar observation matrix's nonzeros. Size the factor/preconditioner and all work arrays before allocating them. No new regional admission experiment is involved.
3. **UNRUN: measure complete conditional solves and data movement.** Use the same whole-country graph and fit support, a predeclared small block of output coordinates plus a planted known-answer column, then a full-width coupled Q action/solve with explicit two-GPU sharding or a measured host-state alternative. Include source loading, contractions, transfers, checkpoint writing, validation and two coupled updates. Only then calculate a per-sweep range and a convergence-based total range.

A full launch requires measured memory headroom for the entire live set and a schedule derived from solver residual reduction. If the projected completion exceeds the agreed schedule, revise the solver/preconditioner or representation before launching days of computation. No paid GPU fallback is automatic. The user has not imposed a dollar cap; these are physical-resource and finite-workflow safeguards. No full training or heartbeat was started by this assessment.

Evidence root: `/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/bodily_network_field_20270101/readiness/`. The ledger records actual runs, costs and the next action. The complete national domain remains reused unchanged.

The [bound readiness checkpoint](qualification_national_bodily_readiness_checkpoint_20270101.json) indexes source and receipt hashes. This finite assessment is complete; complete-solver readiness is the next handoff, and full training remains unqualified.
