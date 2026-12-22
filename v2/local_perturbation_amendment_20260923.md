# Amendment: local-perturbation baseline is the current encoder

Registered 2026-09-23 23:25 CEST, before any altered-image forward pass. Amends the frozen
local-perturbation protocol of `landscape_content_separation_design.md` §5
(`graph_pipeline/outputs_v2_7b/landscape_content_separation_20260923/local_perturbation/protocol.json`,
sha256 `368fe323555fdb4151552aa02b642e3e2c7a18ed6209a1c68dc152232aea2a41`; producer
`scripts/one_off/check_region_atom_perturbations.py`, sha256
`35b05bdb980cae7dc4b4ad2505326f8564b491ead50e5b35c960b037cb2a545e`). Both stay unchanged and
untouched. The amended experiment runs from a new producer, `scripts/one_off/check_region_atom_perturbations_v2.py`,
into a new root, `.../landscape_content_separation_20260923/local_perturbation_v2/`, whose
`protocol.json` pins this file's sha256 and the v1 protocol's sha256.

## Why

The v1 baseline guard required the re-encoded photograph tokens to match the HISTORICAL stored
tokens (min cosine >= 0.99999, relative L2 <= 0.01). 0/12 photographs passed: observed cosine
0.9957 to 0.9995, relative L2 0.036 to 0.103. The rest of the chain reproduces: stored tokens ->
SAE gives the stored coefficient grids within 5e-5 to 2e-4, and the current encoder is
self-consistent (CPU fp32 vs RTX 4090 fp32 CLS cosine 0.99999994, relative L2 5e-6; batch 2 vs
batch 1 relative L2 3e-6; `local_perturbation_bf16_cpu_diagnostic/`, `local_perturbation_one_photo_diagnostic/`).
The bounded provenance audit (`local_perturbation_pixel_audit/`) found runtime/source gaps in
the historical receipts and did not resolve the discrepancy. The intervention deltas were
always defined against the re-encoded baseline (delta = baseline grid minus intervened grid);
only the historical-token guard blocked the intervention loop. A local-dependence question
does not need bit-reproduction of a past extraction; it needs a stable present encoder.

## Baseline definition (replaces v1 `baseline_guard` only)

The baseline for every photograph is the CURRENT encoder's re-encoding of the frozen 518 px
crop: the identical PNG bytes as v1 (copied from the v1 root, sha256-verified against the v1
protocol), forwarded under the photograph's stored per-shard image precision (fp32 or tf32),
int8 per-token round trip, then the converged ViT-L region SAE in float32 (TF32 off, highest
matmul precision). Nothing in that chain changes. Two independent forward passes are made per
photograph, each from a fresh PNG decode; pass A is the baseline, pass B is the consistency
witness.

Guard, per photograph (both must hold for its interventions to be run and read):

- (a) Self-consistency of the current encoder: over the 64 regional tokens of pass A vs pass B,
  min cosine >= 0.9999 and max relative L2 <= 1e-4. The pass-to-pass maximum absolute
  difference of the target-atom grid is reported. The CPU-vs-GPU comparison remains the
  recorded one-photograph diagnostic and is not re-run.
- (b) Stored-token SAE agreement, unchanged tolerance: max over the 64 cells of
  |SAE(stored tokens) - stored grid| <= 0.002 x stored peak + 2 fp16 ulps of the peak.

Failed-guard action is unchanged: publish the baseline record, run and interpret no
intervention for that photograph, retain the failure in the completion record.

The historical discrepancy is no longer a gate. It is REPORTED per photograph as a caveat:
min token cosine and max relative L2 of pass A vs the stored tokens, the maximum absolute
difference over the 64 cells between the pass-A target grid and the stored grid (the
"historical target-coefficient discrepancy"), the same difference at the stored peak cell,
and whether the v1 guard would have passed.

## Noise floor and reading rule

For each photograph and each intervention type, with delta = baseline coefficient at the
stored peak cell minus the intervened coefficient at that cell (positive = coefficient
decreased):

    floor = max( 3 x historical target-coefficient discrepancy (max over the 64 cells),
                 largest |control delta| among the three controls of that intervention type )

An intervention effect is read as local dependence only if |delta| > floor (a tie does not
exceed). The sign is reported with the verdict; a coefficient increase that exceeds the floor
is still reported as exceeding, with its direction. A photograph's summary is the count of
its two interventions that exceed the floor (0, 1 or 2). There is no pooling across
photographs, no proportion test and no threshold on the peak-minus-mean-control contrast,
which stays reported as in v1.

## Everything else unchanged

12 photographs (3 per atom for atoms 2985, 1314, 2615, 3077; the pre-existing selected panel);
2 interventions on the stored peak cell (Gaussian blur radius 16 pasted within the box; box
mean-RGB fill); 3 hash-chosen equal-area controls of the same edge class at Chebyshev
distance >= 2, chosen without any response read; the 199 known-answer checks of v1 (the v2
producer adds checks for the amended guard, the noise-floor rule and the device pin); the
estimand, the context-propagation support definition, seed 20260923, and the v1 limitations.

## Execution constraints

GPU work runs only on the RTX 4090, pinned by UUID `GPU-bfdab0cf-4304-7dd7-249f-c0be6e58f310`
(the producer refuses any other visible device), with a per-process CUDA memory cap of
2.65 GiB that the producer verifies at the end (v1 baseline: 1.56 GiB allocated, 10 s for 12
photographs; expected here 24 baseline + 96 intervention forwards, under two minutes), batch 1,
through the memory-gated queue. `prepare` and `test` are CPU-only. Outputs: `protocol.json`,
`baselines.json`, `baseline_complete.json`, `<uid>.effects.json`, `complete.json`,
`results.json` (every photograph: baseline consistency, historical discrepancy,
per-intervention deltas, control deltas, floor, verdict), the original and intervened PNGs,
`index.html`, `render_receipt.json`.

## What this establishes and what it does not

Establishes, for these twelve illustrative photographs and under the current encoder, whether
the target coefficient at the stored peak cell depends on the pixels of that cell more than
on equal-area pixels elsewhere in the same photograph, beyond the historical reproduction
noise. That is local dependence of a coefficient on a region.

Does not establish: causal pixel segmentation or any exportable mask; what the region depicts
or a landscape/equipment label; anything about the 32,768-atom dictionary or the corpus (the
panel was selected, not sampled); bit-reproduction of the historical extraction (the
discrepancy stays open and is carried as a caveat on every number here); equivalence of blur
and mean fill (equal area is not equal information). Any effect at or below the floor is
"within noise floor", which is not evidence that the region is irrelevant.
