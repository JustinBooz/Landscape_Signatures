# Biel: local launch certification, 13 October 2026

User requests local tests as geometry releases the hardware, aiming at a Runpod
launch decision within six hours. Request clock: 10:34:29 UTC; report by
16:34:29 UTC (18:34 Zurich). This authorizes local work; the explicit cloud-launch
permission is still pending. Geography is paused by its owner; do not resume,
stop, edit or reclaim its data. The earlier waiting Biel service is inactive.

## One fixed recipe and a comparable local population

Use Addendum 12's model, losses and unchanged configuration through the actual
`train_v3_cloud.fit` adapter: isolated content clipping, six ordered readers,
fixed validation samples, exact checkpoint recovery. Native33 and all 64 atom
coefficients. No architecture or hardware sweep and no new extraction.

The old 30,000-row development store has **32** coefficients, and its global
indices are in a different generation's namespace. Do not join those integers
to the full bundle or use that store as proof of the all64 recipe. Instead,
select exactly 24,000 training and 6,000 validation rows without replacement
from the full bundle's respective frozen splits, with NumPy seed 20260930.
Selection is sorted after sampling; record row hashes, identities and group
support before fitting. This is a computational development population, not a
representative sampling claim. Its vocabulary is fitted on those training rows.
The full-data cost probe fits its vocabulary on all production training rows.
All 55,321 outer-test rows remain unused by fitting and readouts.

## Evidence and interpretation, registered before outcomes

1. Fit once on the local cohort with the existing patience-eight rule and fixed
   200-epoch ceiling. Budget interruption is not convergence. Keep loss terms,
   timing, memory, best state and resumable state. Existing exact-resume CPU
   certification remains applicable to the unchanged cloud adapter.
2. Apply the existing Addendum 12 atom-identity readouts to 1,600 cohort training
   images and 800 cohort validation images. Report aligned input, protected
   content, arrangement, their concatenation and the scene decoder, against the
   same architecture at seeded initialization. Report unconverged readout fits
   explicitly. These results are on new rows and cannot be numerically paired
   with the older pilot's published outcomes.
3. On those validation images, measure scene-decoder aligned cosine, qualified
   log-depth R2, orientation and horizon balanced accuracy, and scene-code
   sensitivity to within-image content reassignment. Sensitivity alone can
   occur in a random network; compare initialization and reconstruction.
4. Add a direct scene-use check: rotate scene codes among images within each
   fixed batch while keeping query positions and targets unchanged. Save paired
   image-level content cosine/depth error and valid counts. This preserves the
   scene-code distribution and destroys scene-to-target correspondence. A
   decoder that performs equally without its matching scene does not establish
   meaningful scene compression. Summarize paired differences and uncertainty
   by the existing geographic blocks, not by patches. No new universal effect
   threshold: report effects and practical implications, with negative or
   ambiguous results withholding a paid-launch recommendation.
5. One short full-production-shape timing probe: full training vocabulary,
   original native33/all64 teacher views, exact objective/optimizer/clipping,
   six readers; 20 warm-up and 120 measured batches each for training and
   validation. Record GPU, memory and wall time, including archive reads.
   Local timings are not measured H100 throughput. Forecast conservatively and
   explicitly separate transfer, preparation, epoch count and hardware
   uncertainty. A $100 budget interruption remains possible.

Launch recommendation requires numerical stability, evidence that protected
content learns without the previous arrangement trade-off, scene reconstruction
that uses its corresponding scene, and a defensible budget forecast. A falling
summed loss, an untrained sensitivity ratio or CPU test count is insufficient.
Teacher reconstruction is engineering/retention evidence; independent place,
retrieval and human validation are not claimed here.

## Execution

`scripts/cloud/biel/local_v3_validation.py` owns fit/evaluation/timing. Root:
`v2_data/biel_local_launch_20261013/`. Run through the shared memory gate; use
one available GPU per process, single-thread BLAS and bounded readers. Prefer
5090 for the certification fit; 4090 for the short production-shape timing.
Both use the same recipe; this is task parallelism, not a card-selection ladder.
Checkpoint on termination; do not kill unrelated jobs. Check early numerical
and throughput progress; repair reversible faults locally. Do not silently
change scientific targets, reduce retained coefficients, read the outer test
or turn incomplete evidence into a pass to meet the clock. A monitor should
report a readiness decision or exact blocker by the six-hour target.

## User amendment, 13 October: process readers and local-first fitting

After the certification had started, the user instructed: let the 5090 fit
finish, use the free 4090 for one 20-minute process-reader test on identical
batches, then fit the full population locally if development passes, unless
there is evidence of a substantial H100 advantage. The 18:34 report target
remains; it must not force a false convergence claim. No paid launch is authorized.

Keep the running source/binding unchanged. The separate implementation uses six
spawned CPU readers, one BLAS thread each, eight bounded shared-memory batch
slots, and the exact existing `data3.batch_numpy` and `to_device` functions.
Process readers leave masks, RNG, batch order, model, optimizer and isolated
clipping unchanged. CPU ordering/failure and optimizer-parity checks precede
the 4090 test. Verify exact native33/all64 input parity and final optimizer/model
state between readers. Compare alternating thread/process order on the same
140 train and 140 validation batches (20 warm-up, 120 measured each), with the
same initialized weights and RNG. Repeat paired blocks only inside this one
20-minute allowance; report worker startup separately, data-wait, transfer/mask,
compute/synchronization time, memory and incomplete blocks. Neither timing
weights nor validation losses are used to select a scientific recipe.

The 5090 fit shares the input drive, so qualify contention and warm-cache panel
effects. These measurements can identify a local input bottleneck and bound the
benefit from removing it. They cannot establish the measured H100/4090 speed
ratio: previous H100 results used a different model. Accept a faster reader only
if numerical parity passes; integrate it in a new source generation after the
running certification ends. Preserve the original full frozen split, all64
coefficients and outer-test seal for any subsequent local full fit.

**Engineering amendment before the corrective run (14:10 CEST).** The first complete default-backend timing pair had exact input and CPU optimizer parity but unequal final GPU state hashes. Its timings are diagnostic only, not qualified evidence. Investigate with a thread/thread/process six-step GPU control using identical inputs, initial states and RNG. Then repeat that strict comparison with PyTorch deterministic algorithms and `CUBLAS_WORKSPACE_CONFIG=:4096:8`. The remaining paired timing blocks use that explicitly disclosed deterministic backend, with exact model/optimizer equality still required; no numerical tolerance is widened. This is a computational sensitivity distinct from the live certification's default GPU backend. Both failed attempts are preserved and the original 14:21:34 CEST deadline remains.

**Readout reduction, specified while the final readouts are pending (16:16 CEST).**
`scripts/cloud/biel/summarize_local_v3_readouts.py` summarizes the already registered
paired scene correspondence by resampling existing geographic blocks 4,000 times
with seed 20260930. Image-weighted paired differences are primary; equal-block
means are a weighting sensitivity. Depth requires positive qualified support,
identical under matched/reassigned conditions; unknown images are counted and
excluded from depth effects. Trained/untrained comparisons require identical
image identities and support, bound to the full-bundle partition hash and local
cohort. Intervals condition on the fixed panel and scene-code rotation; they do
not estimate variation across reassignment seeds or prove independent trips.
The original atom readout saves aggregate probe scores but no per-image
predictions: those scores have no grouped uncertainty estimate. Unconverged
probes are explicitly unsupported and cannot establish a launch pass. Reduction
does not automatically approve a full fit.

## Accepted local continuation, 13 October 16:2x CEST

The completed readouts support the user's conditional local full-fit authority;
the evidence and qualifications are in RESULTS. Keep the fixed recipe and all
178,684 training / 41,421 validation rows, with the55,321 outer-test rows sealed.
Preserve separate protected-content and arrangement components: their fixed
concatenation probe was less readable than protected content alone.

The new local adapter runs a private clone of the completed adapter with the
qualified process-reader factory; it does not edit that certification source.
Bind the deterministic backend, reader dependencies, snapshot and launch
decision in checkpoints. Explicit slot capacity equals the fixed batch size,
including when a resume starts with a partial batch. Before the full fit,
certify exact CPU continuation across training/validation boundaries and exact
native33 GPU continuation on96 training /33 validation rows: compare nine
uninterrupted batches with four plus five resumed batches, spanning a one-row
validation remainder and the next epoch. Compare model, optimizer, RNG, best
state, loss accumulators, curves, identities and cursors exactly. This bounded
engineering check is not a repeated throughput benchmark or another scientific
fit. Failures preserve their generation; do not relax comparisons. Subsequent
full training uses the original200-epoch ceiling and patience-eight stopping.
Timing and completion forecasts remain conditional on observed full-epoch I/O
and convergence. No paid operations are authorized.
