# C1: stored-code reconstruction qualification

**23 December 2026: source and synthetic qualification only, revision 2.**
Independent review of revision 1 required an explicit zero-target policy and
correct labelling of the per-row limit as a memory budget. Revision 2 implements
both and adds corresponding known-answer/resume tests; review closure remains
separate from this implementation receipt. This package is a
numerical instrument, not an admitted national runner or a scientific result. It
opens no real data, launches no GPU work and does not change historical readers.
The 19-test battery uses only generated fixtures. Independent review and the
real-input end-to-end qualification below remain outstanding.

## What the instrument computes

`reconstruction.py` accepts the **stored production activations**, a matching
FP32 decoder and bias, and bounded target rows. It never re-encodes an input.
`ProductionDecoder` computes CSR × decoder + bias in FP32. It copies and hashes
the resident dictionary once, preserves the family-specific stored coefficient
precision, rejects duplicate/out-of-range atom IDs, and checks the account
binding on every call. An empty or explicit-all-zero code reconstructs to the
bias. Its default ceiling is 4,096 rows and 1,048,576 stored coefficients per
call, plus 256 coefficients per row; these are configurable memory limits, not
certified production L0 bounds or scientific population limits. An over-budget
row fails the entire request and requires a larger admitted budget or a reviewed
partitioning implementation; it is never truncated or silently excluded.

`WeightedMoments` promotes the resulting target and reconstruction to FP64
**before** taking their difference. It retains weight, squared weight, positive-
weight row count, means of target/reconstruction/residual, their three centred
diagonal second moments and the reconstruction–residual cross moment. It uses
shifted two-pass batch centering and Chan merging, not subtraction of two large
raw second moments. No full covariance matrix is produced. The central identity
is:

`M2(target) = M2(reconstruction) + M2(residual) + 2 C(reconstruction,residual)`.

The scalar report distinguishes **centred residual variation / centred target
variation** from **un-centred reconstruction SSE / centred target variation**.
The latter includes the residual mean. A zero target-variation denominator
produces a null ratio, never infinity or a fabricated error fraction of one.
Means and mass recover vector sums; diagonal and scalar raw sums can also be
recovered. Full covariance, cross-coordinate dependence and arbitrary new group
accounts cannot be recovered from these retained statistics.

`KeyedAccount` retains the same vector statistics for a finite, predeclared set
of source/capture/place/uncertainty keys. It returns one scalar image record per
call for a streaming ledger. The supplied ordinal must follow the frozen image
manifest exactly; repeated/skipped ordinals fail. It does **not** invent capture
weights: an upstream census must assign complete eligible capture mass. A
capture-weighted account and a token-weighted account have separate weight-policy
bindings. Zero-weight rows remain coverage counts but do not contribute moments.

Missing input, masked positions, zero dense targets and eligible zero codes have
separate counts. A finite present zero dense target is a valid SAE target under
the producer's epsilon normalization; its reconstruction error includes decoder
bias. `AccountBinding.zero_target_policy` is mandatory, immutable and has no
default. `include_present_zero` retains those targets in reconstruction accounting;
`exclude_zero_for_direction_only` explicitly restricts the population for a
separate directional question. The ledger distinguishes counted retained zero
targets from actually excluded zero targets, and a changed policy cannot resume
an existing account. Neither mode uses the normalization epsilon as a support
cutoff or establishes that a dark photograph lacks landscape information. An
admitted reconstruction account must justify its scope rather than inherit the
directional exclusion. For unavailable sparse codes, the caller must mark input
unavailable; it must never supply an empty CSR as a substitute. Nonfinite present
input fails, rather than silently disappearing.

Groups are bounded by `max_groups` (default 10,000). Seven FP64 vectors consume
56 × feature-dimension bytes per group, before Python/container/checkpoint costs:
about 547 MiB for 10,000 regional groups or 2.14 GiB for scene groups. National
capture/place counts can far exceed this. The runner must use bounded sorted
partitions or external aggregation and explicitly price that work. It must not
raise this limit until everything fits in memory by assumption. Repeated capture
keys crossing partitions merge via `WeightedMoments.merge`; image rows must not
be counted again. This package does not yet implement that external runner.

Checkpoints bind source generations, population/mask/weight/key contracts,
normalization and decoder contents. They use checksummed strict JSON, a flushed
atomic replacement and a monotone cursor. The checkpoint has one authoritative
copy. It rejects changed inputs and malformed or altered state. The caller must
transactionally couple the image-ledger shard with the corresponding checkpoint;
`save()` alone is not that two-file transaction. A leftover `.tmp` after failure
must be inspected before an owned recovery; it is never silently overwritten.

## Exact conventions found in the existing code

| Input | Evidence | Required interpretation |
|---|---|---|
| Regional target | `graph_pipeline/s36_region_sae.py`, `cmd_score`, and `scripts/archive_ingestion/extract_vitl_patch_stream.py`, `dequantize_np` | Original `q:int8` × `scale:float16`, promoted and multiplied in FP32, then divided by `max(FP32 L2 norm, 1e-6)`. |
| Regional activations | Same producer; `scripts/representation_catalog/banks.py`, `_region_sparse`; `scripts/one_off/direct_atom_flat_codes.py` | Flat indices are uint16; transported value bits decode as fp16; variable-L0 production threshold codes, not freshly computed top-64 codes. |
| Regional decoder | `graph_pipeline/outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv/params.pt`; catalogue `decoder_rows` | `W_dec` is atom × 1024; `b_dec` is 1024. Compare with the retained published atom bank. No decoder row renormalization. |
| Two different norms | `s36_region_sae.py:cmd_score`; `direct_atom_flat_codes.py:token_norms` | Original `.norms.npy` records the dense target norm rounded to fp16. Flat `token_l2.npy` records sparse-code L2 in FP32. Neither replaces the actual FP32 dense normalization above. |
| Scene target | `graph_pipeline/interrogation/sae.py:_mmap_batches`; catalogue `_scene_dense` | The already L2-normalized, rounded fp16 4096-D memmap is promoted to FP32. A second L2 normalization changes the production target. |
| Scene activations | Catalogue `prefetch_scene_rows`, `_scene_sparse` | Original scene NPZ stores FP32 coefficients with int32 indices/pointers. Preserve these values; do not downcast to regional fp16. |
| Scene decoder | `outputs_v2_7b/interrogation/sae_native4096conv_m32768_k64_ckpt.pt`; catalogue `decoder_rows` | Checkpoint's `params.W_dec` and `params.b_dec`, separate from the regional dictionary. |
| Mask / native identity | Catalogue's native attestation and regional shard mapping; `outputs_v2_vitl_exterior_mask_v1_20260925/primary_bits.npy` | Match native global row, shard-local row, image UID and cell order before masking. C0 must establish permitted roles and exact generations. |

The named paths above are source-mapped references, not newly qualified payloads.
No dictionaries, protected tensors, full masks or source banks were loaded during
this tranche. The catalogue itself reports selected-row verification and pinned
file identities, not a fresh full-content national audit.

Retired regional NPZ readers require the storage-restoration preflight. A new
production runner should use the canonical flat bank directly; it does not need
to restore 283 GB merely to use existing coefficients. Missing historical files
must not be interpreted as missing scientific populations.

## What the older timing does and does not establish

`/media/jubooz/EXTERNAL_2/landscape_four_week_plan_20261223/a1_production_benchmark.py`
and its 4090/5090 JSON receipts used 65,536 cells in eight source-cohort midpoint
ranges, original q/scales and production codes. They checked 256 rows against
SciPy and included the decoder bias. Their FP32 GPU decode disagreed with SciPy
only numerically within the registered small tolerance; they did not establish
byte-identical replay. They measured scalar/raw sums and a full residual second
moment, not this complete weighted, centred, keyed account.

The 5090 receipt reports 0.488 seconds for that cache-warm bounded operation,
including 0.00408 seconds of decode and 0.128 seconds of host dequantization.
These are historical component measurements, **not a forecast**. They omit the
qualified manifest, capture weights, full mask/missingness ledger, sorted key
aggregation, output transactions/readback, independent verification and sustained
mixed-drive/service load. The historical code also subtracts in FP32 before
promoting the residual; this kernel promotes operands before FP64 subtraction.
A future GPU path must reproduce the latter declared definition or explicitly
qualify a separate numerical tolerance. Historical inputs were engineering
fixtures without the present C0 exposure/role contract; do not reuse their rows
until C0 admits them.

## Real-pilot plan and unqualified dependencies

1. **C0 admission first.** Freeze allowed development rows without protected
   outcome access, native UID/global/shard identities, dense/code/mask generations,
   frozen model exposure, true acquisition/capture keys, missing-input indicators
   and retained-cell support. Infer neither captures from source/month nor place
   independence from nearby coordinates. If a required source is unknown, that
   output remains unqualified. Plan representative permitted source, drive, shard
   size, retained-support, zero-code and missing-input strata; do not choose easy
   rows or reuse exposed outcome panels as independent tests.
2. **Bind the actual decoder and readers.** Read exact selected code bit ranges,
   original target q/scales or scene fp16, matching dictionary/bias and masks.
   Compare selected IDs and values against the catalogue/producer, and verify the
   normalized target against producer code. Full dictionary identity and selected
   row evidence must be recorded. The 1,024-row catalogue decoder interface may
   need repeated bounded access or a separately checked resident full dictionary;
   it is not permission to silently select only the most common active atoms.
3. **Freeze retained statistics and weights.** Assign eligible captures their
   complete registered mass using a metadata/support census before reconstruction.
   Record denominators and the exact zero-target policy. Bind source/support/place
   and uncertainty keys and memory/disk partitioning. Price image scalar ledger,
   group vector statistics, exact required distributions, residual-strata linkage
   and photo selection. Scalar histograms are not exact quantiles. Arbitrary future
   centred groups require another pass unless their vector statistics are retained.
4. **Build and review the bounded end-to-end runner.** Sequentially stream selected
   admitted images; decode, reduce both weight accounts, emit image-ledger and group
   shards atomically, resume from an interrupted boundary, then independently read
   them back and reconcile identities/coverage/group totals with direct FP64 oracles.
   This step is not yet built. Select a GPU kernel only if complete cost needs it;
   qualify it against this CPU baseline with TF32/autocast off and preserved values.
   Do not form dense code matrices, population residual banks or a full covariance
   unless separately justified and admitted.
5. **Measure the complete operation.** Through the project's shared gater and live
   service/disk/GPU guards, record CPU-seconds, wall time, read/write bytes and passes,
   peak RSS/VRAM, per-volume peak output/scratch and readback/replay costs. Distinguish
   warm-host results from sustained physical reads. Include manifest and key joins,
   both weights, serialization, external reduction, restart and independent checks;
   inference-only rates cannot admit production. No cache eviction or source writes.
6. **Gate B recommendation.** Forecast all supported national work and named R2/R3/R4
   consumers with a 1.30 contingency inside the actual allocation. Retained repeated-
   image subset errors may qualify linkage but do not establish national coverage or
   justify its full cost. Admit a national pass only for explicit source/support/place
   blind-spot questions and photographic counterexamples. Otherwise report that
   national question unrun; no precision reduction, feature re-encoding or population
   relabelling can substitute silently.

Run synthetic checks with the project conda interpreter and one CPU thread:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -m unittest \
  scripts.landscape_qualification.national.test_reconstruction -v
```
