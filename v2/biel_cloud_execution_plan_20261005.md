# Biel native-resolution model: cloud migration and execution plan

**Scope, 2026-10-05:** prepare the Biel 15 km frame's place-as-arrangement model
for cloud execution. This is the native ViT-L 33×33 / 1,089-token lane, not the
national multilevel-axis campaign currently using the local GPUs. The user asked
for a migration plan, preparation of data/files and an execution plan. No cloud
spending ceiling or deployment destination has yet been selected. The user has
now selected **Runpod, one H100**, for full extraction and the first training
session; Colab is out of scope. H100 PCIe 80 GB is the priced preparation default,
with exact offer/region and persistent storage checked against live account stock.
Nothing here resumes the paused Biel local experiments or launches cloud training.

**Account check, 2026-10-05:** OAuth is saved and a fresh MCP client successfully
loaded Runpod API Server `4.0.0 [specgen]` and 77 tool definitions. Those tools are
still absent from the active conversation; an authenticated resource-list call
has not yet been completed. The signed-in console was inspected directly: a
Europe-filtered **H100 SXM 80 GB at $3.49/hour** was available, showing 188 GB host
RAM and 26 vCPUs when selected. The earlier all-region listing also showed H100
NVL at $3.19/hour; it was absent from the Europe-filtered available list. Stock
and host allocations change live; these are observations, not reservations.
The account showed $0 credit. No Pod or volume was created or data uploaded.

**Runpod startup built:** `scripts/cloud/biel/runpod_runtime.py` restores the
frozen student conda runtime directly into persistent storage and preserves its
absolute prefix. It avoids requiring Docker inside a Pod. The official base
image is pinned in the kit README; the source environment is not replaced by
its system torch. Restoration/recovery tests are recorded in RESULTS. Full
archive restoration, H100 numerics and the separate teacher runtime are pending.

## Decision and stages

### Full-collection preparation implementation (2026-10-05)

The separate full-collection generation is `v2_data/cloud_biel_full_20261005/`;
it does not modify the sealed 30,000-image migration reference. Input pixels,
metadata, teacher assets and the local CPU battery are complete; accepted counts
and provenance are in RESULTS. The three-component handoff is sealed on
EXTERNAL_1, with an explicit verifier for every transferred byte. Its stages are:

1. `scripts/cloud/biel/collection.py` preserves every acquired candidate and all
   native corpus observations inside the registered square, checks native/mask
   joins and assigns stable observation and source-view identities. A native
   global index is nullable for new observations; no invented corpus IDs.
2. `archive_index.py` checks exact archive members/offsets, binds source archive
   stats for local restart and joins the actual sidecars, including dates, FOV
   source, camera metadata and coordinates. Mapillary pair-level metadata remains
   qualified as pair-level. Coordinate availability and footprint admission are
   explicit; the geographic square is not widened to its WGS84 bounding box.
   `index_cached_native.py` finishes the native join from the complete verified
   Biel crop cache and scene sidecars, avoiding another national-archive scan.
   Original E/C/U/invalid masks and camera frames are reused only on exact JPEG
   and canonical-pixel identity; newly inferred mask evidence remains separate.
3. `pack_images.py` retains the original compressed JPEG bytes and hashes the
   exact upstream 518×518 CHW decode. It preserves native mask exclusions, all
   original candidate rows and multiple provenance links to identical pixels.
   A pixel match permits shared visual extraction, but geometry must additionally
   match its FOV and coordinate-frame evidence. This stage does not certify masks
   on newly acquired images. Selected original bytes are repacked into bounded,
   checksummed archives so national source archives need not be uploaded whole.
4. `teacher_assets.py` prepares the **attention_pass** conda runtime (the
   established joint-teacher environment), pinned teacher weights, both atom
   dictionaries, role table and vendor sources. The student runtime remains
   separate. Symlinks are followed on transfer; a verified copy is used on a
   staging filesystem without symlink support.
5. `teacher_core.py` and `teacher_engine.py` implement bounded sparse coding,
   shared ViT-L forward, exact 8×8 mask support mapped to the native 33×33 grid,
   qualified MoGe geometry, four independent scene layers, native/part aligned
   vectors and directed per-head attention. CPU cuts overlap GPU atom coding.
   `teacher_batches.py` provides atomic, dependency-bound batch receipts and a
   bounded H100 probe, including runtime/output/memory measurements and the
   original attention-hook error gate. Completion of that probe is **not**
   numerical certification or permission to launch the full generation.
6. `input_report.py` reports exact pixel duplication and source/date/camera/FOV
   support; recorded capture keys are not claimed as independent captures.
   `full_handoff.py` seals the worker/evidence bundle and component transfer
   lists, then verifies all bytes on the destination without starting inference.

**Normalization distinctions:** the national mask dictionary uses the existing
threshold-EMA / capped `encode_csr` inference, float16 archived activations,
original role-mass reductions and float16 evidence-score rounding. The current
Biel token builder instead uses exact-k `sae_encode` on L2-normalized dequantized
native vectors; the port keeps that behavior and retains the full k code before
any top-32 student view. These are different inference contracts, despite both
dictionary fits being described as BatchTopK. Atom matrix operations use highest
float32 precision; ViT-L retains its registered TF32 path, subject to the existing
native fidelity check on the H100. MoGe keeps the registered t1369_r1 call and
precision context. Missing depth is never filled with a distance.

**Status boundaries:** CPU tests of these numerical primitives and orchestration
fixtures establish engineering behavior only. Real teacher loading, H100 batching
equivalence, a complete full-population token/relation adapter and new capture-safe
partitions remain prerequisites for the full extraction/first-fit handoff.
The probe deliberately has no full-corpus launch switch. Geometry/attention
stores retain fine measurements for later assembly; ranked language associations
still require a frozen common semantic reference. No independent human judgments
are supplied, and human validation remains `not_run`.

Run all sizable local stages through `_gated_run.sh`, using `baukultur_vpr` for
metadata preparation and the original **attention_pass** environment for pixel
decoding. The latter reproduces the stored native scene pixel hashes; the general
environment's different Pillow version failed that check (RESULTS). Teacher runtime staging uses
`/media/jubooz/Data_1/cloud_biel_full_20261005/`; the image payload uses the SSD at
`/media/jubooz/EXTERNAL_1/cloud_biel_full_20261005/images/`, with one sequential
reader and bounded parallel decode/hash workers. The root and native-token SSD
have little free space. Receipts record current counts and checksums; they
must not be replaced by estimates from the earlier 30,000-image kit.

**Current execution target:** one optimized extraction generation followed by
the first registered full-data fit on that H100. Additional candidate/control
fits are subsequent work. The comparison table below still describes its explicit
two-fit scenario; it is not a quotation for the smaller first-session scope.
Choose final architecture using the prescribed training/validation checks,
preserving the native width-64 configuration as the migration parity reference.

**Initial scope clarified 2026-10-05:** one reusable preparation pass over the
eligible full collection, one baseline model and one justified improvement.
The user accepted this smaller first delivery and prioritised cost. The 9–12-fit
campaign budget below is a separately costed validation scenario, not the
minimum required to obtain the first model. Preserve engineering checks and
bounded technical assessment; claims needing multiple encoder seeds, controls
or independent judgments remain unestablished until those tests run. Do not
reduce spatial resolution, image coverage or teacher fidelity to lower cost.

Start with **one persistent GPU instance**, then run independent fits as a small
GPU job array where measured throughput per dollar warrants it. The current encoder is a single-GPU program: renting eight GPUs
does not automatically accelerate one fit. Multi-node distributed training is
not required for the first migration and is not implemented by this kit.

1. **Finish portable preparation:** freeze identity joins, masks, teacher
   dependencies, dictionary, registrations and the full-collection extractor.
   Preserve all active national jobs and the existing sealed 30,000-image
   migration reference. Make CPU/I/O work ready before renting the H100.
2. **Stage inputs and certify startup:** transfer and verify inputs; restore the
   conda runtime on persistent storage. Run bounded actual-grid teacher parity
   and student interruption/recovery checks, measuring time, memory and I/O.
   A complete additional 30,000-image fit is not a prerequisite for this route.
3. **Extract the eligible full collection:** one optimized, resumable teacher
   generation, with frozen fidelity rules, shared visual passes and bounded
   attention/geometry products. Reuse existing outputs only on matching input
   and measurement identities. Record exclusions and failures explicitly.
4. **Freeze the first full-data recipe and partitions:** apply the registered
   training/validation selection rules to available development evidence; keep
   the old outer test out of selection. Resolve remaining content-retention,
   pattern-capacity and provider-input choices before the full fit. Construct
   capture/panorama/pixel-safe partitions and audit prior dictionary/student
   exposure. Rehearsal parity alone does not settle these scientific choices.
5. **Train the first model:** one selected configuration across the supported
   observed 15 km frame, with persistent minibatch checkpoints. Additional
   improvements, seeds and full control fits have separate scope and budgets.
6. **Evaluate and return artifacts:** retain per-patch, part and scene codes and
   within-place distributions. Run the registered retention, arrangement,
   recurrence, capture/provider-transfer and retrieval assessments with support
   and uncertainty. A finished training checkpoint is not a validation result.

## What is available, and what is not

The exact inventory and hashes live in
`v2_data/cloud_biel_20261005/{preparation_receipt.json,payload/manifest.json}`.
The source-native token store is
`/media/jubooz/DISK_3/biel_native33/tokens_native_biel33/`.

| Asset | Preparation and use |
|---|---|
| Matched 30,000 native images | 33×33 tokens, aligned int8 vectors/scales, sparse Biel atom IDs/activations, support, geometry and metadata; 40.648 GB source store |
| Frozen native baseline split | 18,890 train; 4,736 validation; 5,927 test; 447 duplicate exclusions. Eight test rows are buffered, leaving 5,919 scored by the existing instrument |
| Layer-12 supervision | Matched 840,000 unordered pair records, exported with current training normalization. Original directed targets/missingness are preserved |
| Historical native checkpoint | `reference/full_model.pt` and its result JSON are included for parity inspection; they are preserved historical evidence, not newly validated cloud results |
| Portable training payload | Approximately 43.02 GB including derived tensors, dictionary, historical checkpoint and code; staged by symlinks, not another 43 GB local copy. Final byte count is in the receipt |
| Expanded acquired collection | 583,783 candidate crops; 407,739 eligible under the acquisition ledger. Apple 2021 only; Bing remains held. These are not 407,739 teacher-ready observations |
| Expansion image supply | 52 existing archives contain eligible crops: 42.293 GB of tar files and 39.612 GB of eligible JPEG bytes. Archive inventory is separate from the rehearsal payload |
| Expansion merge | Existing city rows and acquisition rows still require identity/pixel deduplication. Do not add 37,824 and 407,739 to claim a unique population |
| Remaining imagery | The existing acquisition receipt records 184 Panoramax crops awaiting EXIF-correct rendering. They are not silently included |

The frozen split is deliberately preserved for migration parity. Its audit shows
45 sequences crossing test/fit and 38 crossing train/validation; the 15 m rule
buffers eight test neighbours, while four close train/validation observations
remain in the historical split. It is **not** a wholly capture-disjoint new
confirmation design. The full collection requires independent capture grouping,
panorama and pixel deduplication, spatial separation sensitivity and explicit
support counts. The already inspected outer test is development evidence for
subsequent architecture decisions.

Audit the new confirmation groups against earlier student and atom-dictionary
fit identities too. A new photograph of an already exposed place is a
cross-capture test, not automatically a test on an unseen place. Any refitted
dictionary must use only the newly frozen training population; if unexposed
groups are insufficient, report that limitation instead of claiming a fresh test.

The bundle snapshots current working-tree code, including untracked modules.
Relative to the native S1b receipt, `model.py`, `eval2/model2.py`,
`eval2/run_experiment2.py` and its test file have changed. The manifest identifies
these changes rather than treating historical receipts as certification of new
bytes. CPU migration tests compare with the **current** reference training loop;
historical GPU numerical parity remains to be checked.

The 128-wide and 128-wide content-skip configuration files come from the earlier
**11×11 arm B** experiments. Applying them to 33×33 is a candidate experiment,
not reproduction of an already validated 33×33-wide model. The migration
reference is the native arm D, width 64; no existing trained 11×11 position head
is silently stretched to 33×33.

The wider acquisition supplies images, not completed teacher tensors. Before
expanded training, each admitted row needs canonical pixel identity, accepted
mask/support, native feature extraction, reliability-qualified geometry, atom
encoding, relational teachers and provenance. Reuse geometry only when its
canonical pixel hash matches. Preserve the existing dictionary as the fixed
baseline; refitting on expanded training-only data is a separate registered
comparison, not an implicit step of cloud migration.

## Files built for the move

`scripts/cloud/biel/` contains:

- `prepare.py`, `refresh.py`, `common.py`, `verify.py`: resumable input hashing,
  content-bound bundle, frozen joins and destination verification.
- `train_cloud.py`: existing model and losses with streamed train-only vocabulary
  construction, periodic and signal-triggered checkpoints, input/code/config
  binding, duplicate-worker lock and separate fit/validation states.
- `benchmark.py`: bounded actual-data destination throughput/memory exercise.
- `transfer.sh`, `train.slurm`: resumable SSH transfer and one GPU per independent
  fit; no provisioning, submission, unbounded retries or spending automation.
- `snapshot_environment.sh`, `Dockerfile`: actual installed conda runtime at its
  original prefix, suitable for a private Ubuntu 24.04/x86_64 container.
- `inventory_expansion.py`: resumable raw-archive checksums and transfer list.
- `test_cloud.py`: CPU migration tests, including exact interruption/resumption
  equivalence and comparison with the current reference loop.

Commands and destination layout are in `scripts/cloud/biel/README.md`. The staged
bundle is `v2_data/cloud_biel_20261005/payload/`; runtime archive and raw-image
inventory are beside it. Do not copy the local symlinks as symlinks: use the
provided rsync command, which transfers their contents.

The source runtime is Python 3.11, torch `2.12.0.dev20260401+cu128`, numpy 1.26.4,
pandas 3.0.1, pyarrow 23.0.1, scipy 1.17.1 and scikit-learn 1.8.0. `conda-pack`
rejects conda records overwritten by pip, notably torch; no repair is attempted
on the live environment. The same-prefix archive preserves installed bytes.
Host-driver compatibility and destination GPU certification remain required;
a runtime archive alone does not establish portability. Runpod uses direct
same-prefix restoration; other destinations may use the supplied container.

Checkpoint state includes the optimizer, current/best model, CPU/CUDA random
states, mask generators, sample permutation, minibatch cursor, partial loss sums
and stopping state. Writes use temporary files and atomic rename. Saves happen
at most 120 seconds apart **plus the current minibatch and save time**, and at
epoch boundaries. A stop signal exits 75 after saving; a killed worker resumes
from the last completed save. Each worker writes a separate persistent directory.
There is no AMP, DDP, precision change or modified loss in the initial migration.

The worker currently supports the existing full, content, geometry, nuisance
and no-provider modes. It does **not** yet port the whole evaluation driver or
all training-reassignment controls. For the first cloud fit, download the
checkpoint for the existing instrument or complete a bound evaluation adapter
before advertising end-to-end cloud evaluation. Existing evaluator source is
included, but its original driver still contains local paths; do not run it
unmodified and assume a portable evaluation was completed.

## Compute, storage and cost decision

**Initial portability proposal, superseded for cost selection by the optimized-process
scenarios below:** one RTX 6000 Ada 48 GB with at least 128 GB host RAM,
or one A100 80 GB with approximately 128 GB host RAM. Allow 200 GB persistent
workspace for the rehearsal including environment, verification and outputs.
Use a fixed on-demand instance for the first certification; consider preemptible
capacity after recovery has passed on that provider. Shared durable storage
holds checkpoints; local SSD caches immutable input arrays.

As checked 2026-10-05, Runpod advertises RTX 6000 Ada / 167 GB host RAM at
$0.84/hour and A100 SXM 80 GB / 125 GB host RAM at $1.59/hour. These are displayed
rates, not availability or a reservation. [Provider pricing](https://www.runpod.io/pricing).
For illustration only, 100 GPU-hours would cost $84 or $159 in compute; storage,
transfer, tax and retries are additional. This is **not** a 100-hour forecast.

For the expanded dataset, current token-store bytes scale to roughly 0.55 TB
for 407,739 rows; derived training arrays add roughly 0.03 TB at the matched
layout. This arithmetic excludes extra raw teacher features, extraction
intermediates, checkpoints, possible unique city additions and snapshots.
Reserve about **2 TB** only after a shard benchmark establishes actual storage
and retention. This is a planning allowance, not a measured full-run footprint.
Raw and aligned native extraction stores can be much larger than the final
training cache; retain only intermediates required by the registered retention
policy. No unapproved destructive cleanup is part of this plan.

Benchmark baseline64 and candidate128 at unchanged batch/precision first. Report
warm and cold timings, host/GPU peak memory, epoch time, validation time,
checkpoint time/size, transfer throughput and cost per processed image. Estimate
each stage separately: upload, preprocessing, dictionary decision, training per
seed/control, evaluation and download. Use measured per-image rates and epoch
counts with a range; do not promise one-card local times will transfer to H100.

For transfer budgeting, 43 GB at a sustained 100 Mbit/s has a 57-minute theoretical
minimum, or about 5.7 minutes at 1 Gbit/s, before overhead and runtime transfer.
Finish upload/verification before starting the paid GPU where the provider permits.
For a cluster, scale independent seeds or extraction shards before undertaking
DDP changes. A paid Colab account alone does not supply this persistent cluster
execution plan; these artifacts target an SSH GPU VM or a Slurm allocation.

## Acceptance before each spend increase

**Local engineering evidence, 2026-10-05:** nine CPU checks pass. They cover
train-only streamed vocabulary equivalence, exact agreement with the current
reference trainer, interruptions during training/validation and at their
boundary, stopping-state recovery, changed-binding rejection, identity joins,
changed-byte detection and overlap rejection. On 16 fixed real observations,
all 23 exported tensor fields exactly match the original normalization. Receipts:
`v2_data/cloud_biel_20261005/engineering_tests.xml` and
`v2_data/cloud_biel_20261005/real_data_oracle.json`. This is migration engineering
evidence, not a new result about landscape structure or perception.

The first bounded cloud allocation is used to certify infrastructure, not to
change the scientific question. Require valid data checksums, complete train/
validation identity joins, no accidental external-path reads, finite losses,
working save/resume, measured GPU memory and an explicit completion/failure log.
The CPU tests establish exact equivalence on their synthetic fixture; GPU
numerical comparisons need tolerances justified by the observed destination
arithmetic, with deviations inspected before longer fitting.

Before expanded training: freeze the unique eligible population; finish the
teacher/missingness audit; implement and test a streaming expanded reader and
portable teacher-extraction entrypoints; freeze fresh capture-aware splits;
settle architecture and dictionary treatment; complete a representative shard
benchmark and a bounded full train/validation pass. Select using predeclared
retention/configuration criteria and uncertainty, not geographic prediction alone.

The full run must keep composition and configuration separately testable,
retain fine tokens and within-place variation, compare real arrangement against
content–geometry and relation/attention reassignments, and evaluate multiple
encoder seeds rather than only pattern-dictionary seeds. Image-weighted training
versus capture-balanced sampling is a scientific choice to register for the
Apple-heavy expansion, not an unnoticed dataloader change. Preserve observation
support; photographic frequency is not population exposure or design quality.
Human validation remains `not_run` until genuine judgments are supplied.

**Remaining user decisions:** provider/region or institutional cluster, initial
spending ceiling including storage, and permission for the concrete first cloud
allocation. Technical choices proposed above can be finalized after those inputs.
Preparation is authorized; no paid instance, upload or training has been launched.

## 2026-10-05 extension: cloud teacher extraction and whole-campaign budget

User preference: training-data preparation, including embeddings, attention and
depth, should also run in the cloud. The prepared rehearsal bundle remains a
fixed migration reference. The extraction phase below is planned; its portable
entrypoints and teacher-runtime certification are not yet built or passed.

### Harvest closure

The verified acquisition ledger contains 407,739 admitted new crops in 52
archives, with Apple limited to 2021 and Bing held. These archives are downloaded
and checksummed. The earlier city population has 37,824 eligible rows; final
identity reconciliation precedes treating the union as distinct observations.
The 184 admitted Panoramax crops still need EXIF-correct rendering. The scoped
bulk harvest has finished, but an exhaustive all-sources/all-dates claim is not
supported: Google historical imagery was not exhaustively enumerated; KartaView
requires access; municipal/archive catalogues were not bulk-harvested.

The Google reprojection status shards account for all 36,135 requested new IDs:
31,598 id matches, 2,915 permanent errors, 1,011 magenta/glitch exclusions, 496
with no panorama at the coordinate and 115 IDs absent from the historical list.
These terminal outcomes are not missing successful downloads. Source:
`/media/jubooz/Data_1/biel_acquisition_20260930/corrected_crops/google/status/`.
The old `fetch_receipt_google_async.json` describes an earlier abandoned route
and must not be mistaken for the final crop inventory.

### Cloud workflow

Upload the existing 42.293 GB image archives, acquisition/camera/capture metadata,
eligibility and identity ledgers, pinned ViT-L/DINO.txt and MoGe weights/code,
mask-v1 dependencies, dictionary and extraction configuration. The 43 GB matched
training bundle supplies parity fixtures and can be reused. Re-fetching images
is not required for this move.

First port and certify crop decoding/pixel identities, camera joins, masks,
33×33 embeddings, the four attention layers and MoGe t1369_r1 geometry. Keep
the certified TF32/int8 choices; BF16 did not pass the existing native-token
fidelity rule. Benchmark a fixed panel covering sources, FOV/mask/depth cases and
both successful and missing measurements before setting a full-run estimate.

Run extraction by independent immutable shards; select one or two GPUs from
measured end-to-end throughput per dollar. Where practical,
retain native vectors and the registered attention products from the same
ViT-L forward pass; prove parity before adopting this optimization. Build
relations, atom codes and caches beside the outputs, with CPU work separated
from GPU work where that reduces rental cost. Pin one semantic-reference
generation across shards. Freeze capture-aware splits before fitting a new
dictionary or selecting learned preprocessing; do not use evaluation rows to
refit teachers. The existing Biel dictionary remains a baseline; allow one
bounded training-only refit if justified, not an unbounded dictionary sweep.

Persist features and checkpoints in the same cloud region as the workers, cache
shards on local SSD, then fit the initial baseline and justified improvement.
Additional seeds and controls belong to the separately costed validation stage. Use the
current attention-retention contract; retaining every dense per-head
patch-to-patch matrix would be a materially different storage budget. Reserve
1–2 TB provisionally for training caches, teachers, temporary products and
results; replace this allowance with measured bytes per shard before expansion.
Download final outputs and a recoverable feature archive before ending storage.

### Evidence and explicitly provisional estimate

Metadata-only audit on 2026-10-05: the city generation has 1,619 successful,
timed store receipts covering 243,517 images; their durations sum to 17.268
worker-hours. Median shard rate is 3.95 images/s. Linear scaling to 445,000 views
is 31.6 worker-hours for that attention/depth stage. This is a mixed-local-card
measurement including its I/O, not an A100 benchmark and not the cost of masks,
new-image joins or all downstream assembly. Native vector extraction alone was
measured at approximately 43 images/s; it is not the end-to-end teacher rate.

Native student measurements: 76 seconds/epoch at width 64 and 150 seconds at
width 128, including validation, for the 30,000-image population. At a comparable
split fraction and 445,000 views, 52 width-64 epochs project to 16.3 GPU-hours;
40 width-128 epochs project to 24.7 GPU-hours. Epoch count, source balancing,
cloud kernels and I/O may change these estimates. The existing dictionary's
twelve ten-epoch segment receipts total approximately 12 hours on 8.88 million
training tokens; the final summary's 0.92 hours is only its last segment.

**Separate broader validation scenario, not the initial delivery:** approximately
410,000–446,000 candidate views before final
identity/mask qualification; two A100-class GPUs; three main-model encoder
seeds plus a bounded set of composition/arrangement controls and transfer checks
(roughly 9–12 full-data-equivalent fits), limited architecture selection on the
matched pilot, and at most one modest dictionary refit. No large sweep.

| Stage | Provisional billed GPU-instance hours | Basis |
|---|---:|---|
| Destination certification and bounded benchmarks | 3–12 | Allowance; portable extraction is not yet certified |
| Masks, embeddings, attention, depth and extraction checks | 40–100 | City receipt rate plus unmeasured new-image stages and hardware/I/O variation |
| Atom encoding / bounded refit / cache construction | 12–36 | Existing dictionary segment times plus encoding and assembly allowance |
| Model fitting, seeds and selected controls/transfer fits | 150–330 | Native epoch measurements scaled by rows and a bounded run matrix |
| Technical evaluation, export and reruns | 40–120 | Allowance; some work can move to CPU-only instances |
| **Total compute allowance** | **245–598** | **Not a measured cloud quote** |

At Runpod's displayed A100 SXM 80 GB rate of $1.59/hour, this is roughly
**$390–951 in GPU-instance rental**. Add approximately **$100–250** for the
campaign's storage, additional CPU work and transfer allowance, then contingency.
Runpod's displayed standard network-storage tier over 1 TB is $0.05/GB/month;
high-performance storage is $0.14/GB/month. Thus 2 TB retained for a month is
approximately $100–280, depending on tier; local workspace and duplicated
volumes can add to it. Prices/availability must be checked at allocation.
[Provider pricing, checked 2026-10-05](https://www.runpod.io/pricing).

**Broader validation scenario: about US$1,000, with a US$600–1,500 planning range**,
before tax, for extraction plus the above 9–12-fit programme and technical assessment.
This is not the price of one model or the estimate for the smaller initial scope.
This is not a spending authorization or a hard ceiling. Broad atom/architecture
sweeps or many additional full-data comparisons need a separate estimate.
It excludes development labour, the subsequent Biel application, paid human
judgments and ongoing storage after the campaign.

Allow **1–3 working days for remaining porting/certification**, then approximately
**6–12 days of staged cloud work** with two workers and overlap where valid.
For that broader scenario, central expectation is about **10–14 calendar days after account/access and a
budget are available**, with roughly 1–3 weeks as the wider planning envelope.
This is an effort/compute estimate, not an automatically scheduled commitment.
The first bounded cloud benchmark should replace these assumptions before the
bulk allocation; a US$50 initial tranche is a proposed cap for that exercise,
not permission to provision it now.

### Cost-first hardware selection, 2026-10-05

Runpod's public displayed per-GPU hourly rates on this date are RTX PRO 6000
96 GB $2.09, RTX 5090 32 GB $0.99, RTX 6000 Ada 48 GB $0.84, and A100 SXM
80 GB $1.59. These are distinct products; a PRO 6000 MIG slice is not a whole
96 GB card. Actual host RAM, CPU, disk throughput, region, availability and
charges must be checked on the selected offer. [Pricing](https://www.runpod.io/pricing).

Select by cost per **verified completed image** for extraction and cost per
unchanged training/validation workload for fitting, including setup, I/O,
checkpointing, retries and persistent storage. Relative to those rates, a PRO
6000 must process more than 2.11 times as much work as a 5090, 2.49 times as
much as a 6000 Ada, or 1.31 times as much as an A100 per hour to lower compute
cost. These are break-even calculations, not measured performance ratios.
The existing native student used roughly 6 GB reserved GPU memory at width
128; 96 GB is not a demonstrated requirement for that fit. Expanded host RAM
and the teacher-stage GPU peaks still need their own measurements.

For the same GPU type and per-card price, two workers at speedup S relative to
one cost 2/S times as much in compute. Perfect twofold speedup halves elapsed
time at unchanged compute cost; 1.8-fold speedup raises compute cost by 11.1%.
Sharded extraction and two independent model fits need no gradient exchange.
The current trainer does not distribute one fit across both cards. A second
worker should stop when its independently runnable work finishes; do not rent
two throughout serial assembly or dictionary dependencies.

For startup validation, exercise a representative extraction shard and bounded
student workload on the chosen card, using identical
pixels, masks, targets and effective fit configuration, checking any numerical
optimization against the reference. Measure two-worker scaling on disjoint
shards if using two workers. Include decode/write time,
CPU starvation and storage contention, not only forward-pass timing. Use the
existing recovery and fidelity checks; BF16/FP8, larger effective training batches
and changed objectives are not silently adopted for benchmark speed. The optimized
extraction/scaling check is planned, not built or run; the single-GPU student
benchmark entrypoint already exists. A multi-card comparison is optional, not a
prerequisite to the conditional budget below. Startup measurements refine that
budget; they do not retroactively turn projections into measurements.

### Optimized-process cost scenarios, 2026-10-05

**Scope held constant:** approximately 410,000–445,000 eligible views (final union
and masks pending), native 33×33, all required masks/embeddings/four-layer attention/
qualified depth/relations/atom encoding, one width-64 baseline and one justified
width-128 candidate, bounded technical evaluation and export. Reuse the existing
Biel dictionary; these figures do not include a new atom fit, broad architecture
sweep, 9–12-model confirmation programme or human study. All figures are planning
inferences for an optimized implementation, not observed cloud runtimes or quotes.
Use 445,000 views for the arithmetic. No data/code output is certified by this model.

Optimize separately for each card: predecoded/prefetched batches, long-lived
teacher models, one shared native-vector/attention forward where parity holds,
batched geometry with individual camera parameters, CPU process pools and
asynchronous writes, sharded memory-mapped training caches, and efficient tensor
execution. Student compilation/mixed precision is a candidate speed improvement
subject to numerical and learning checks; the previous failed teacher BF16
certification is not bypassed. Preserve effective optimization batches, splits,
losses and stopping criteria. On two cards, extraction shards and the two fixed
model configurations run independently. One-card scenarios need no DDP.

**Measured anchors:** the city attention/depth store projects to 31.6 local
worker-hours at 445,000 views; the native forward measures 43 images/s on the
4090 before complete I/O/teachers. Student width-64 and width-128 timings on the
5090 project to 16.3 and 24.7 hours at respectively 52 and 40 epochs, about 41
hours combined before new optimization. The width-128 epoch count is assumed,
not a demonstrated expanded-population convergence result.

**Explicit engineering assumptions (not measured):** optimized teacher extraction,
mask inference and atom encoding take 12–24 equivalent 5090 GPU-hours; the two
student fits take 22–36 equivalent hours (roughly 1.15–1.9 times faster than the
41-hour reference); bounded GPU evaluation/export checks take another 2–6 hours.
CPU decoding, geographic/identity joins, region/relation assembly and cache
validation occupy 6–14 elapsed hours, overlapping extraction. This CPU duration
is an allowance, not a proven irreducible floor. Add 1–3 GPU-hours per rented card
for setup, startup checks and checkpoint overhead. Assume 90% efficiency for two
independent GPU workers, with the slower fit consuming 60% of combined fitting
work. If selecting a candidate requires the baseline result, do not overlap
dependent fits; increase elapsed time without necessarily increasing compute cost.

For hardware scaling use the following **assumed realized throughput factors**
relative to an optimized 5090; they allow tensor-compute advantages and memory
bandwidth limits, not just peak FP32 specifications. They are scenario bounds,
not confidence intervals, and need revision if precision or kernels fail checks.

| GPU | Teacher factor, low / central / high | Student and check factor, low / central / high |
|---|---|---|
| RTX 5090 | 1 / 1 / 1 | 1 / 1 / 1 |
| RTX PRO 6000 | 1.1 / 1.3 / 1.5 | 0.95 / 1.1 / 1.25 |
| H100 PCIe | 2 / 3 / 4 | 1.5 / 2.25 / 3 |
| B300 | 3 / 5 / 7 | 2.5 / 3.75 / 5 |

For each stage divide equivalent 5090 hours by its throughput factor. Sum GPU
work, divide by concurrency efficiency, add per-card setup, and multiply by
per-card hourly price. Count preparation elapsed time as the greater of GPU
extraction time and CPU preparation time, then add fitting, GPU checks and setup.
The CPU stage can continue on a helper after GPU work ends; do not bill an idle
GPU for the whole CPU tail. Include **$50–120** for additional CPU/RAM capacity,
storage/scratch/transfer for approximately one week, then add **25% contingency**
to compute plus this allowance. The GPU instance's included CPU is not charged
twice. The 5090 offers need sufficient host RAM or streamed readers; the listed
35 GB host-RAM configuration is not assumed capable of loading the whole cache.

| Optimized allocation | GPU rental alone | Elapsed execution | Total cloud budget, rounded | Central estimate |
|---|---:|---:|---:|---:|
| 1 × RTX 5090 ($0.99/h) | $37–68 | 37–69 h | $110–240 | $170 |
| 2 × RTX 5090 ($1.98/h together) | $42–79 | 23–44 h | $115–250 | $180 |
| 2 × RTX PRO 6000 ($4.18/h together) | $67–166 | 20–46 h | $145–360 | $245 |
| 1 × H100 PCIe ($2.89/h) | $35–124 | 15–45 h | $105–310 | $190 |
| 1 × B300 ($7.89/h) | $59–219 | 12–34 h | $135–425 | $250 |

At the central assumptions, preparation / fitting / total elapsed hours are
18 / 29 / 53 for one 5090; 10 / 19 / 34 for two 5090s; 10 / 18 / 32 for two
PRO 6000s; 10 / 13 / 27 for one H100; and 10 / 8 / 21 for one B300. Checks and
setup explain the remainder. The CPU allowance limits the central preparation
time on faster GPUs; a faster CPU implementation can improve those figures.

Rates are displayed Runpod prices checked 2026-10-05, not reserved offers:
[provider pricing](https://www.runpod.io/pricing). Tensor hardware context:
[NVIDIA HGX specifications](https://www.nvidia.com/en-us/data-center/hgx/) and
[B300 provider specification](https://www.runpod.io/articles/guides/nvidia-b300).
Estimates exclude tax, engineering labour/time, a new atom fit and persistent
hosting after the roughly one-week allowance. Timing starts after cloud code,
environment and images are staged. Low/high scenarios combine favorable/adverse
assumptions; outcomes outside them remain possible, especially with unmeasured
mask/assembly work, changed convergence or precision-validation failure.

**Superseded 2026-10-05 for hardware selection:** the central ranking above
predates the real H100 parity/profile and assumes pipeline speedups that have
not been demonstrated. Use the registered
`biel_cloud_hardware_test_plan_20261005.md` and its four card profiles for the
next decision. Its three tests include teacher extraction, CPU/IO overlap and
the first student fit. No hardware choice is certified by the old table.

Earlier provisional choice: one H100 for the central speed/cost compromise, or two
5090 workers for lower compute rental and straightforward independent jobs.
B300 is a credible faster option around $250 under the central assumptions,
not ruled out by the local scheduling; it is not yet demonstrated cheapest.
Hardware ordering is uncertain where intervals overlap. This initial-delivery
estimate replaces the old broad campaign range for that scope only. It does
not cancel the validation required for stronger scientific claims or authorize
spending. Destination startup checks remain necessary; a lengthy cross-card
benchmark campaign is not part of the initial delivery.
