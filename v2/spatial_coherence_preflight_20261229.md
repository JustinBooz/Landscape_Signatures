# Spatial-coherence feasibility checkpoint — 29 December 2026

Status: one actual attempt stopped during setup; geometry feasibility is **unmeasured**. No visual scoring or retry.

## What this package can establish

This is a small test of whether boundaries of the expert STL map can move while
preserving category size, local prevalence, connected regions and selected spatial
coherence statistics on the existing observed 1-km footprint. It cannot establish
an adequate ensemble of different national regionalizations. The 39 expert types
remain external references for interpreting visual gradients, not natural kinds.

## Claude Fable's independent design opinion

Actual Claude Fable 5.2 reviewed the proposed method before execution. Its verdict
was **narrow**: the topology guard is sufficient when implemented with the exact
ring connectivity rule, but the fixed original boundary pool confines changes to
boundary jitter. Interior cells and singleton components remain frozen. Even a
successful run cannot remove the broad spatial-coherence qualification.

The frozen protocol incorporates Fable's connectivity clarification, a small-type
floor for component-size matching, checkpoint size checks, overlap and change-depth
diagnostics, interleaved chain budgets, and acceptance rate as a diagnostic rather
than a redundant admission threshold. Initially feasible swaps are measured on a
fixed 1000-proposal sample per seed, rather than enumerating all possible pairs.
Fable's aside that equal alternative-map performance is the user's hypothesis was
not adopted: the scientific objective concerns meaningful visual gradients and
correspondence with expert-recognized landscape structure.

The [protocol](spatial_coherence_preflight_protocol_20261229.md) fixes three seeds,
50,000 proposals each, exact category-by-stratum/fold counts, component counts,
5% total cross-edge and 10% per-type cross-edge tolerances, directional lag
agreement within one percentage point, and minimum 10% movement/5% between-chain
label disagreement. No features or previous visual losses enter construction.

## Measured result

The sole actual attempt raised `MemoryError` during geometry construction under
the imposed 1-GiB address-space limit, before any chain proposal. The failure
receipt records 2.191 seconds of process CPU and peak RSS 55,844 KiB (54.54 MiB).
This does not establish exhaustion of workstation physical RAM: the address-space
limit and resident-memory requirement differ. The exact allocation failure has
not been diagnosed, and no additional probe or retry was launched. The launch did
not explicitly set BLAS/OpenMP thread limits, so the required one-thread condition
was not verified. This is a recorded protocol departure, not a compliant run.

No changed-map fraction, component matching, mixing, spatial coherence or visual
comparison result exists from this attempt. Do not interpret this execution failure
as evidence that coherent alternative maps cannot exist, or as scientific failure
of the method. The method's broad-claim limitation comes from Fable's design review,
not from this unsuccessful run.

Coordinator review before execution found that three tiny synthetic swap grids
were skipped by the minimum-separation filter and that component counts and
stratum/fold margins needed explicit assertions. The initial gated launch was
stopped before its Python child began. The worker corrected those checks and
passed the strengthened synthetic suite before the sole actual attempt. That
pre-run gate cancellation is distinct from a numerical retry. Metadata inspection
had occurred; no first numerical child or first set of chain proposals ran.

Synthetic checks and source inspection are engineering evidence, not accepted
empirical results. Independent numerical review remains unrun.

## Resource and evidence record

Fable consultation: session `4b9b3edf-891f-4c51-80b4-1068512a7636`, 81.891 seconds,
actual model `claude-fable-5-2`, CLI list-price estimate $0.318408. This is not a
measurement of subscription-credit expenditure. One Sol Medium implementation
worker follows the consultation; no concurrent worker or automatic successor.

Evidence root:
`/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/spatial_coherence_preflight_20261229/`.
The unchanged retained label archive is 1,361,034 bytes; only whitelisted geometry
arrays are loaded. The experiment is limited to60CPU seconds,120seconds numeric
wall,1GiB RSS,32MiB logical data reads and16MiB output, using the shared RAM gate.
No image scan, feature extraction, GPU job, precision reduction or source deletion.
The worker estimates its source/data reads below64KiB/32MiB; this estimate does not
meter the coordinator's separate source review and documentation bookkeeping.
A campaign-wide64KiB source-read claim is therefore not certified. Actual numeric
wall time and baseline virtual-memory use were not separately recorded. Failure,
missing measurements and the thread-limit departure remain explicit in the
[checkpoint](qualification_spatial_coherence_preflight_checkpoint_20261229.json).

## Decision at this handoff

**Do not spend another automatic task repairing this pilot.** Its proposed output
would still be limited to boundary placement and would not answer the broad
spatial-coherence question. Preserve the accepted descriptive correspondence with
its explicit qualification. A broader comparator, if required for a stronger paper
claim, is a separate scientific design choice, not the automatic next engineering
step. The other chat's independently selected direct repeat/configuration work
remains separate and is not blocked by this package.

No scoring or broader map-generation run is selected automatically. Even geometry
success warrants only a bounded sensitivity to boundary placement, subject to
independent numerical review and examination of retained overlap. A failure means
this local method was insufficient under its fixed constraints and budget; it is
not evidence that alternative coherent maps cannot exist. The previously accepted
local-shuffle correspondence result retains its disclosed morphology limitation.
