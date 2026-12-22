# Biel full-resolution compute choice: configuration and three tests

Registered 2026-10-05 after the user clarified that GPU names are options, not
targets. The objective is the least expensive timely completion of full Biel
teacher extraction **and one first student fit**. This is a plan and set of
search bounds; no card is declared maximized or cheapest by its specifications.
Profiles are machine-readable in
`config/biel_cloud_hardware_profiles_20261005.json`.

## What the evidence already says

There are 445,563 selected Biel renditions. The fixed 768-image natural-mixture
H100 exercise measured 489 and excluded 279 under the unchanged mask. At batch
16, MoGe batch 1 and full 1,094-query attention reduction, two 256-image H100
passes reached 10.200 and 9.954 input images/s and passed same-H100 sparse-map
parity. That is a starting point, not saturated performance. GPU allocation
peaked at 7.10 GB on an 80 GB H100. One profiled batch-eight pass spent 0.084 s
in ViT-L, 0.235 s in MoGe, 0.032 s in atom encoding and 0.182 s in attention
reduction, while eight CPU cut/geometry calls accumulated 2.214 s across four
threads; the durations overlap and cannot be added. Increasing MoGe batch to
four changed geometry and reliability fields, so that shortcut is disallowed.
The historical local-to-H100 strict parity gate remains open.

The eight-part cuts use the registered float64 affinity and Lanczos path.
A local cut-only check on 16 real native layer-24 token fields found serial
0.809 s, four threads 0.330 s and four processes 0.601 s, with exact output
equality. The current `ThreadPoolExecutor` is therefore the measured starting
mode. A process version is worth testing only after batching several images
per IPC transfer or using bounded shared buffers; the simple process pool was
slower. Keep the same solver, output fields and precision. Decode,
GPU teacher work, cuts and checkpoint writes should use bounded queues and
independent timing, with every image keyed by observation ID. CPU worker count
must follow actual host vCPU/RAM allocations, which vary by offer.

The four hardware profiles cover the existing H100, three 5090s, two RTX PRO
6000 Blackwell cards and one B300. Batch ladders are **search ranges** based on
available VRAM, not assumed optimal batch sizes. Use MoGe batch 1 until another
setting passes the original geometry/reliability gates. Query chunk 1094 has
already passed same-H100 checks. Keep at most 80% allocated GPU memory to leave
room for model/KV/workspace variation; check reserved memory and host RAM too.
On multi-card hosts, assign disjoint image shards to one independent teacher
worker per card and shared read-only assets. Do not use data parallelism to
repeat the same images. Stage input and output storage once when the cards share
a host; otherwise price the duplicate transfers/storage and startup explicitly.

## Three tests, in order

1. **Parity and saturation, per candidate card.** On the frozen 32-image
   reference, check exact joins/masks/missingness/categories/partitions and the
   existing continuous tolerances. Then sweep only the profile's ViT batch and
   CPU-worker ladder on identical 768-image natural and 256-image balanced
   panels, in alternating order with one repeat. Record decode, ViT, MoGe,
   CPU cuts, attention, writes, idle GPU time, peak VRAM/RAM, elapsed time,
   measured/excluded counts and output bytes. A candidate is eligible for the
   next test only if all registered parity gates pass; numerical failures are
   reported, not tuned away. Stop a ladder after OOM/host thrashing or when a
   larger setting is slower. The output is the measured Pareto frontier of
   images/s, dollars per 100,000 input images and elapsed time, not a chosen
   GPU based on VRAM size.

2. **Scale and data movement.** Use the eligible settings from test 1 on fixed
   disjoint shards of at least 4,096 input images total, including the same
   source mixture and a source-balanced stress slice. Compare one versus three
   5090 workers and one versus two PRO 6000 workers where those configurations
   are actually available; use H100 and B300 as single-card comparators. Start
   timing before model/environment startup and transfer, and end after receipt
   and checksum verification on durable storage. Report total throughput,
   efficiency versus the single-worker version, GPU idle time, CPU saturation,
   bytes moved, output bytes, cost **including all rented cards and storage**,
   and 445,563-image projection with uncertainty from both panels. If a
   multi-card offer is unavailable, record that fact and retain the single-card
   evidence; do not rent a substitute configuration and call it the same test.

3. **Complete miniature production run and first-fit rehearsal.** Freeze a
   diverse, identity-disjoint subset large enough to exercise several output
   shards and capture groups. Execute decode/mask/teachers/cuts/relations,
   assembly to the exact student input contract, a resumed one-epoch **arm D,
   width-64** student fit (the registered native baseline) and evaluation on
   capture-disjoint rows. Include upload/download and
   shutdown in elapsed time; estimate storage peak, extraction cost, training
   epoch time, validation time and restart loss. It must verify the adapter and
   new capture-safe partitions before any full run. A teacher checkpoint alone
   is insufficient. Keep engineering and human validation statuses separate.

Test 1 starts from the completed CPU-only thread/process check; an alternate
process design needs its own local known-answer and timing check. An integrated
review of the queues is still needed. Test 3 additionally requires
the full-population token/relation adapter and fresh capture-safe splits, which
the current cloud kit lacks. B300 additionally needs a CUDA/runtime compatibility
smoke before a paid timing test. No new hardware is rented under this plan; the
user asked to prepare configurations and tests, and the earlier $5 bounded
allowance did not cover a new multi-card campaign.

## Decision rule and cost model

For each passing candidate, report `(setup + staging + extraction + assembly +
one fit + validation + transfer + shutdown)` wall time and billed GPU/CPU/storage
dollars. Keep the capture-disjoint split, same observations and all output
fields fixed. Select the least costly candidate among those meeting the user's
time requirement; show the Pareto alternatives when cost and speed trade off.
GPU prices and stock are refreshed immediately before a paid test. The current
100 GB EU-FR-1 volume already holds 56.25 GB of inputs, but the natural-panel
output rate projects approximately 520 GB of teacher checkpoints at 445,563
renditions. Full extraction therefore needs a larger durable destination and
checksummed streaming; quote its actual tier and retention time. A three-card
instance was unavailable at one console inspection on 2026-10-05. That is a
temporary stock observation.

A useful preliminary price screen from the observed H100 rate (~10.1 images/s
at $3.49/h) requires aggregate throughput above ~8.6 images/s for three 5090s
at $2.97/h, ~12.1 for two PRO 6000s at the earlier $4.18/h quote, and ~22.8
for a B300 at the earlier $7.89/h quote to beat **H100 extraction GPU rental
per image**. These are arithmetic break-even points, not predictions or an
end-to-end hardware ranking. CPU, startup, transfer, storage, eligibility and
training can reverse that ranking. The H100 reference is itself not saturated.

The card names and published memory capacities constrain possible batch sizes;
they cannot establish teacher throughput because the current workload includes
serial CPU graph work and MoGe. No place, human-perception or design result is
inferred from these compute tests. The single-4090 pod `y9046qygtxupbh` was
stopped before upload or testing; console verified $0/hour for it and both H100
pods. The reusable capsule was created locally; no result from that pod exists.
