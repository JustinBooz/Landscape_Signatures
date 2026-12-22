# Biel cloud migration kit

Purpose: migrate the Biel **33×33** place encoder, preserving its content,
arrangement and geometry objectives. No change to the national multilevel-axis
lane, active GPU work, frozen scientific inputs or public website.

The repository's `v2/biel_cloud_execution_plan_20261005.md` governs scope,
remaining decisions and interpretation (included under `registrations/` in the
bundle). These tools do not provision or charge a cloud account.

## Full-collection extraction preparation

The full input generation is separate from the sealed rehearsal:
`v2_data/cloud_biel_full_20261005/`. Start with `collection.py`, then
`index_cached_native.py`. The latter reuses the acquisition archive checkpoints
and the complete **37,824-image** native crop cache; it avoids rescanning the
national spinning-disk archives. Every native cached JPEG must still match its
original JPEG checksum and the verified scene's canonical pixel checksum.
The original exterior/confound/uncertain/invalid masks are carried forward only
for matching pixels. Fresh mask inference is reported separately, not silently
substituted for a historical mask.

The current local preparation commands, each through the memory gate, are:

```bash
SETTLE_S=5 scripts/one_off/_gated_run.sh 10 biel-cloud-index \
  /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python \
  scripts/cloud/biel/index_cached_native.py v2_data/cloud_biel_full_20261005
SETTLE_S=5 scripts/one_off/_gated_run.sh 10 biel-cloud-pixels \
  /media/jubooz/DISK_2/conda_envs/attention_pass/bin/python \
  scripts/cloud/biel/pack_images.py v2_data/cloud_biel_full_20261005 \
  --out /media/jubooz/EXTERNAL_1/cloud_biel_full_20261005/images --workers 4
```

`pack_images.py` uses one sequential archive reader, bounded parallel JPEG
decoding/checksumming and ordered writes. All original candidate/exclusion rows
remain in `indexed_candidates.parquet`; the image payload is a separate selected
table. Exact duplicate pixels retain every provenance link until the capture-safe
training population is frozen. Never add the four attention layers as extra rows
in that population.

Use **attention_pass** for pixel decoding: its Pillow 12.3.0 reproduces the
existing scene pixels; baukultur_vpr's Pillow 11.1.0 failed exact pixel identity
on the same verified JPEG. Metadata assembly and most CPU tests use
baukultur_vpr. Do not relax the hash check or install over either environment.

Teacher assets and the joint-teacher conda snapshot are prepared under
`/media/jubooz/Data_1/cloud_biel_full_20261005/teachers/`. On an eventual funded
Pod, `teacher_bootstrap.py` restores that runtime, while `teacher_batches.py`
provides the bounded H100 probe. These are different from `train_cloud.py` and
the student environment. `teacher_engine.py` retains native vectors, full-k Biel
codes, exact supported patch locations, four scene layers, qualified geometry
and directed per-head attention. CPU certification is not real-model/H100 parity.
Full extraction scheduling and its final training-data adapter are not yet armed.

### Full-input handoff and verification

The completed image payload is 45.746 GB: 445,563 decoded renditions, 445,061
distinct canonical pixel images, and zero decode failures. Every duplicate keeps
its provenance. This count precedes mask extraction on the acquired images.
Teacher assets are another 9.945 GB. The completed metadata/support audit and
worker code are sealed separately in
`/media/jubooz/EXTERNAL_1/cloud_biel_full_20261005/handoff/`.

`full_handoff.py seal` creates that immutable handoff, including candidate and
exclusion tables, code, registrations, test receipts and exact file lists for
transferring the image and teacher components. It validates existing manifests
and file sizes locally; `verify` hashes every file after transfer. Transfer the
three components into `biel-full/{images,teachers,handoff}` on the selected
persistent volume. Use the component file lists rather than uploading the
source national archives or acquisition holds. Stage data before starting paid
GPU work; the storage region and transfer endpoint have not yet been selected.

After transfer, using the destination's system Python:

```bash
python3 /workspace/biel-full/handoff/tools/full_handoff.py verify \
  --handoff /workspace/biel-full/handoff \
  --images /workspace/biel-full/images --teachers /workspace/biel-full/teachers \
  --receipt /workspace/biel-full/input_verification.json
python3 /workspace/biel-full/handoff/tools/teacher_bootstrap.py \
  --assets /workspace/biel-full/teachers --workspace /workspace/biel-full
```

The first teacher probe, once that H100 session is authorized, is bounded:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /media/jubooz/DISK_2/conda_envs/attention_pass/bin/python \
  /workspace/biel-full/handoff/tools/teacher_batches.py \
  --images /workspace/biel-full/images --assets /workspace/biel-full/teachers \
  --out /workspace/biel-full/results/probe-b8-m1 \
  --limit 16 --batch 8 --moge-batch 1 --workers 4
```

The probe records startup and batch time, output bytes, host/GPU peak memory,
model decomposition and attention-hook evidence. Compare its measurements with
the registered reference before increasing batch sizes or allowing production.
CPU fixture tests in the handoff document local certification; reference-oracle
tests require the original repository. `teacher_cpu_check.py` runs standalone
in the restored teacher runtime without initializing CUDA. The full-population
training adapter and fresh capture-safe partitions are still unfinished.

## Student rehearsal: direct conda restoration inside the Pod

Use the official Ubuntu 24.04 PyTorch Pod as the operating-system/SSH base;
the workload uses our frozen conda Python, not the template's system torch.
Docker-in-Docker and Slurm are **not required** for Runpod. The generic container
and Slurm examples below are alternative deployment routes.

The template image checked on 2026-10-05 is
`runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`, resolved from Docker's registry to
`runpod/pytorch@sha256:0a360022e8de4375af99430f84e8b38951acc397252163a37ceac7204d01be35`.
Select one H100, a compatible host driver, SSH access and a network volume at
`/workspace`. Check regional stock and storage together before creating either
resource; the volume fixes the data center. No public notebook service is needed.

`runpod_runtime.py` is a new companion to the already sealed rehearsal bundle.
Transfer it separately; do not edit `payload/` or invalidate that bundle's hash:

```bash
rsync -a --partial --append-verify \
  v2_data/cloud_biel_20261005/runtime/ gpu-host:/workspace/biel-runtime/
rsync -a scripts/cloud/biel/runpod_runtime.py gpu-host:/workspace/biel-runtime/
```

On the allocated Pod, using its system Python for the bootstrap only:

```bash
python3 /workspace/biel-runtime/runpod_runtime.py \
  --archive /workspace/biel-runtime/environment.tar.gz \
  --workspace /workspace/biel
```

This verifies the pinned archive, restores it below persistent storage, exposes
its original absolute conda prefix and performs a small H100 CUDA smoke check.
It refuses to replace an existing foreign environment. An interrupted unpack
can be restarted, and a replacement Pod can reattach the completed environment.
The receipt explicitly leaves numerical parity, extraction and training unrun.
The four CPU restoration/recovery tests do **not** certify the real 8.8 GB archive
on Runpod. That destination check is still required.

All subsequent commands must use
`/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python`. Use `verify.py` and the
bounded `benchmark.py` from the transferred training bundle for its startup
check. The separate MoGe teacher environment, models, mask dependencies and
portable full-collection extraction driver are **not included** in this student
runtime; those remain prerequisites for expanded extraction.

## Local preparation

Use the existing conda environment and memory gate:

```bash
cd /home/jubooz/landscape_signatures
bash scripts/one_off/_gated_run.sh 20 biel-cloud-prepare \
  /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python scripts/cloud/biel/prepare.py
bash scripts/one_off/_gated_run.sh 8 biel-cloud-runtime \
  bash scripts/cloud/biel/snapshot_environment.sh v2_data/cloud_biel_20261005
/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python scripts/cloud/biel/refresh.py \
  v2_data/cloud_biel_20261005
```

`prepare.py` stages immutable native arrays by symlink and exports the already
specified training tensors and frozen split. `manifest.json` binds every file by
SHA-256. Per-file hashing progress is resumable; upstream inputs are read only.
`snapshot_environment.sh` archives the installed conda runtime, then hashes the
52 raw archives needed by eligible expansion crops. It does not launch extraction.
The latter can be resumed separately with `inventory_expansion.py PREP_DIR`.

The raw-archive inventory is **separate** from the ready training payload. It
preserves the eligibility ledger; mixed archives also contain excluded crops.
Only `eligible == true` rows may enter future preprocessing.

## Transfer after provider selection

```bash
bash scripts/cloud/biel/transfer.sh \
  /home/jubooz/landscape_signatures/v2_data/cloud_biel_20261005 \
  gpu-host:/workspace/biel
rsync -a --partial --append-verify \
  /home/jubooz/landscape_signatures/v2_data/cloud_biel_20261005/runtime/ \
  gpu-host:/workspace/biel-runtime/
```

`gpu-host` is a configured SSH alias. SSH keys and provider credentials are not
part of the bundle. Use a private volume and private image; no public registry is
needed. `-L` in transfer.sh dereferences staging links; copying the links alone
does **not** move the dataset. No `--delete` is used.

For the later raw-image transfer, after teacher preprocessing is ready to use it:

```bash
rsync -a --partial --append-verify \
  --files-from=v2_data/cloud_biel_20261005/expansion_rsync_files.txt \
  /media/jubooz/Data_1/biel_acquisition_20260930/ gpu-host:/workspace/biel-raw/
```

Verify those files against `expansion_transfer_manifest.json`; do not substitute
tar count for eligible-image count or concatenate old/new populations without
identity deduplication.

## Runtime and destination checks

The source environment contains pip replacements of conda-owned packages, so
`conda-pack` refuses it. The snapshot deliberately preserves actual installed
bytes and the **original prefix**, not a silently re-solved dependency set.

On the destination, check the runtime archive and build the provided Dockerfile
with an Ubuntu 24.04/x86_64 base pinned to a digest. Keep the image ID. NVIDIA
Container Toolkit must expose a compatible host GPU driver. For Slurm sites,
convert the certified private container to the site's Apptainer format and set
`BIEL_SIF` to its absolute path. The batch script mounts input and output at their
existing absolute paths and executes Python inside that image. Without
`BIEL_SIF`, `BIEL_PYTHON` must point to the certified installed conda runtime.
Test stop-signal propagation through the site's scheduler/container boundary
during destination certification.

Inside the runtime, with the bundle mounted at `/work/biel`:

```bash
python /work/biel/tools/verify.py /work/biel
CUDA_VISIBLE_DEVICES= python -m pytest /work/biel/tools/test_cloud.py -q
OMP_NUM_THREADS=4 python /work/biel/tools/benchmark.py \
  --bundle /work/biel --out /work/results/benchmark64 --batches 20
```

Build the runtime before those commands, for example on a Docker-capable GPU
host (replace the base tag in Dockerfile with its resolved digest and record it):

```bash
cd /workspace/biel-runtime
sha256sum -c environment.sha256
docker build -t biel-runtime:20261005 .
docker image inspect biel-runtime:20261005 --format '{{.Id}}'
docker run --rm --gpus device=0 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -v /workspace/biel:/work/biel -v /workspace/biel-results:/work/results \
  biel-runtime:20261005 python /work/biel/tools/benchmark.py \
  --bundle /work/biel --out /work/results/benchmark64 --batches 20
```

Run `verify.py` and the CPU battery in the container before that benchmark, with
the same volume mounts. Mount `/work/biel` read only after verification. These
are prepared commands, not a container build already performed locally.

The full checksum scan belongs **before** paid training. A local verification
receipt then detects path, manifest or stat changes without rehashing 43 GB for
each seed. Mount inputs read only for training after verification. A new host or
copied volume requires a new full verification. Stat checks are not adversarial
tamper protection.

The benchmark includes initialization/vocabulary/checkpoint costs; repeat in the
same benchmark directory to measure the next tranche. Confirm loss is finite,
GPU memory fits, the cursor advances after interruption, and no host-path access
outside the mounted bundle occurs. Destination CUDA parity is still required.

## Execute only after the rehearsal and budget decision

One GPU runs one fit; additional GPUs run independent seeds/controls. The
implementation is not distributed data parallel and needs no multi-node fabric.

```bash
export BIEL_BUNDLE=/work/biel BIEL_OUTPUT=/work/results
export BIEL_PYTHON=/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python
# For an Apptainer-based cluster, set BIEL_SIF instead of BIEL_PYTHON:
# export BIEL_SIF=/absolute/project/biel-runtime.sif
# First: one baseline fit, after the bounded benchmark has passed.
sbatch --partition=YOUR_GPU_PARTITION "$BIEL_BUNDLE/tools/train.slurm"
# Later, after recipe selection and budget approval: three encoder seeds.
sbatch --partition=YOUR_GPU_PARTITION --array=0-2%2 "$BIEL_BUNDLE/tools/train.slurm"
```

For a plain GPU VM, run `tools/train_cloud.py` directly with `--bundle` and
`--out`; it is the same worker. Outputs must be persistent. The default is the
registered 64-wide native baseline. `BIEL_CONFIG=candidate128.json` or
`candidate128skip.json` selects a **candidate**, not an approved winning model.
`BIEL_MODE=content_nuisance` or `nuisance_only` selects existing comparison modes.
Training seed changes never regenerate the frozen partition.

Training checkpoints every 120 seconds checked between batches, at epoch
boundaries, and after a stop signal. A batch must finish before it can be saved.
SIGTERM/SIGINT/SIGUSR1 produce exit 75 after checkpointing; SIGKILL can only use
the most recent periodic checkpoint. Resubmit the identical command to resume.
No automatic unlimited retries or spending loop is installed.

`latest.pt` contains model, optimizer, CPU/CUDA RNG, train/validation mask RNG,
permutation, batch cursor, partial loss sums, early-stop state and best weights.
`full_model.pt` and `status.json: fit_complete` mean training finished;
**empirical_validation and human_validation remain not_run**.

Copy outputs back with resumable rsync and verify hashes before removing cloud
storage. Stop the paid GPU after the authorized tranche; persistent volumes may
continue billing until explicitly removed. Keep local originals and checkpoints.
