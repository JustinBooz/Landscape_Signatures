# Landscape Signatures qualification instruments

Bounded engineering for the [persistent qualification programme](../../v2/qualification_execution_20261223.md).
These instruments do not authorize empirical observations, evaluate protected
outcomes or admit national production. Existing data and historical receipts
remain unchanged. Machine-local state and full evidence live at
`/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/`.

| Instrument | Implemented and checked scope | Still required |
|---|---|---|
| `national/identity_audit.py` | Metadata-only deterministic city/source panel; distinct row namespaces, source bindings, support and known protection checks; interpreted source/track/stratum/coordinate-basis/row-role codes fail closed. | Complete catalogue join, all purpose-specific protection and model-exposure policies, repeat provenance and an explicit access contract. All panel observations remain closed to feature reads. |
| `national/identity_join.py` | Complete-city metadata join v3; physical identity/support/protection checks, source-bound transactional resume, pinned-directory/database ownership and bounded failure telemetry. The 114-test battery passes independently; the completed 243,517-observation ledger passes independent result review (276.44 s warm-cache, 370 MiB peak RSS, 701 MiB database). | Model/place exposure, repeat qualification and exact-purpose access contract. All features remain closed. |
| `national/national_roster.py` | Explicit-key generated roster with complete denominators, finite proposals, checked nonoverlapping archive extents and physical-window costs; 40 tests and original overlap probes pass independently. Source/header preflight receipts are generation-owned. | Actual national metadata merge, missing/exposure and archive-member closure, complete extractor/consumer costs and separate actual-roster admission. |
| `national/repeat_metadata.py` | Generated-only capture/export provenance attachment v2; 76 independent tests, all ten original invalid-success cases rejected, exact large provider IDs and subprocess crash/resume checked. | Actual-source adapter, selected-export count/width and storage fit, finite cumulative replay, independently qualified visits and purpose-specific admission. Raw IDs/dates do not establish independent visits. |
| `national/national_metadata.py` | Generated-only streaming national metadata merge with complete denominators, bounded deterministic selection and canonical/capture/group closure; 60 tests and four independent full-sort oracles pass. | Actual-source adapter v3 passes independent engineering review; separate operation admission, archive/crop/exposure closure and an approved actual roster remain required. |
| `national/national_metadata_actual.py` | Separately admitted metadata-only adapter v3; 140 independent tests, source/schema bindings and finite two-attempt crash/resume reporting checks pass. Full national denominators with bounded selected-key closure. | Exact current-source operation admission and measured complete costs; archive/crop/exposure closure and actual-feature permissions remain closed. |
| `national/hq_constraints.py` | Source-bound original FP64 saved-state constraints; 35 independent tests plus 33 subtests and four NumPy known answers pass. Exact parameter-only admission is required. | The actual saved-state check passed its original tolerances in 1.58 s with 1,369,047,040 B peak RSS (cached). Observation admission, score precision and full inference costs remain open; this is not landscape interpretation. |
| `national/guarded_failure.py` | Pinned output-directory receipt writes with bounded best-effort reporting and unconditional fatal exit; 16 independently passing synthetic/fault tests. | Integration and qualification in each consumer; this helper does not certify a complete worker. |
| [`national/reconstruction.py`](national/C1_README.md) | Stored-code decoding with production family precision/normalization and bias; weighted centred FP64 moments including cross terms; explicit zero-target policy; bound checkpoints. | Approved real rows and capture weights, actual target/decoder checks, actual-source integration with the generated-only runner, complete cost and scientific-value gates. |
| `national/reconstruction_source.py` | Exact-range regional source adapter v2; original q/scale and sparse FP16 bits, explicit support/weights, complete missing ledger and metadata boundary closure. Independent combined battery: 57 tests plus 83 subtests; nine original malformed-boundary cases reject. | Actual source wrapper/admission, full consumer and retained-key policy, measured complete costs. Generated precision checks do not authorize data access. |
| `national/reconstruction_weights.py` | Finite eight-image support/mass census: explicit capture masses, token comparison, no missing-data renormalization, exact FP64 conversion accounting. Ten tests, 17 subtests and 256 independent rational-oracle panels pass. | Qualified actual canonical/capture/availability metadata, full-result binding and reader/runner integration. This does not adopt a national population or weighting definition. |
| `national/reconstruction_runner.py` | Generated-only transactional image/group accounting; bounded external aggregation, saved-history replay and independently checked crash/resume and file ownership. The combined kernel/runner battery passes 36 tests. | Actual adapter/runner integration and exact-purpose admission; scientifically adequate retained-key/consumer contract, capture weights and national cost. Per-capture vector histories are not an admitted national retention policy. |
| [`national/hq.py`](national/hq_README.md) | Undo the full scene rotation/centering before separating H and Q; validate actual transform identity/orthogonality and propagate storage rounding bounds. | Approved visual-only inference, actual observation precision comparison, exposure/independent repeats and complete costs. |
| `national/hq_solve_adapter.py` | One original table setup per private fixed CPU state; original solve and full H+Q output, strict input domains, explicit fallback diagnostics. Sixteen tests and the original input-domain counterexamples pass independently. | Exact-purpose approved reader/rows, actual copy/hash/setup and complete-worker cost, model/basis constraints and scientific interpretation. Generated setup counts do not prove production speedup. |
| `context_sources.py` | Metadata and schema audit for the two pre-nominated context fields. | Population support, observation vintage, radius-aware folds, payload/helper-chain qualification and empirical precision. Matching file stats are not a fresh payload hash. |
| `resources.py` | Passive bounded RAM, CPU, device, disk and service-reachability observations; source/mount guards. | Complete-operation workload pilots. Five-minute samples can miss transient peaks; HTTP reachability is not functional validation. The observer never launches or admits a job. |

The finite development benchmark in `national/e3_feasibility_benchmark.py` has
also run on the exact released 1-km inputs, with an independent numerical check.
It defaults to a plan; an actual run requires the explicit development-only
admission and a fresh output directory. [The checkpoint](../../v2/qualification_finite_benchmark_checkpoint_20261228.json)
binds source hashes, the 105-fit operation, complete child timing and limits.
Its globally exposed explanatory targets do not qualify a primary E3 comparison.

Run the bounded synthetic battery from the repository root with the project conda
environment:

```bash
conda run -n baukultur_vpr python -m pytest -q \
  scripts/landscape_qualification/national/test_identity_audit.py \
  scripts/landscape_qualification/national/test_reconstruction.py \
  scripts/landscape_qualification/national/test_hq.py \
  scripts/landscape_qualification/test_resources.py
```

For real metadata or parameter checks, inspect the instrument's arguments and the
current source-bound receipt first. Use a new output generation and the shared
memory gate with the campaign's actual available-memory and disk floors. Do not
edit a live observer or worker's source; stop the owned process safely, preserve
its executed source and start a new generation. The live orchestrator records
process start identity and the current generation, not just a stale status flag.

The panel's first executed source and its receipt are preserved separately from
subsequent guard/enum repairs. A passing panel is not proof of complete catalogue
coverage. Archived rounded H/Q scores do not recover discarded precision, and
reconstruction coverage does not by itself establish landscape meaning.
