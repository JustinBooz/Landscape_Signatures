# Task 8: saved measurements reproduce the original graph

Completed 30 December 2026. **The saved-measurement consumer is qualified for one existing teacher row.** Its complete public graph equals the original instrument's output exactly. This closes Task 8 of the [manual roadmap](qualification_execution_20261223.md#manual-task-roadmap-user-managed-28-december). It is an engineering prerequisite for the five-family comparison, not a new finding about Swiss landscapes.

## Delivered result

The input is the preserved `apple:10373530999037468135:2147486411:face1` measurement from the fixed-four route. The consumer uses the original `modelinput.derive → archive.worker_row → graph.build → graph.public` functions, without changing their rules. It retains the coherent saved teacher record; no corrected Task 7 tokens were substituted into its other fields.

| Output | Count |
|---|---:|
| Retained image-grid cells | 993 of 1,089 |
| Connected components | 17, including 4 single-cell components |
| Hierarchical parts | 14 |
| Displayed component relationships | 64 of 136 possible pairs |
| Teacher part-pair records | 28 |
| Part pairs with unsupported relative depth | 18; retained as missing |

Components are connected groups of measured cells, not verified objects. Relationships are within this one image, not geographic links between places. The original display rule retains contacts and nearby components; this output is not an all-pairs export. Word associations are absent, as permitted by the original instrument. This single-face test makes no cross-view or panorama-alignment claim.

## What changed and what passed

The [adapter](../scripts/landscape_qualification/national/graph_from_saved_measurements.py) now validates required fields and refuses more than 1,000 components before the original builder's pair allocations. The [runner](../scripts/landscape_qualification/national/run_saved_graph_qualification.py) pins the completion receipt, verifies the recorded input hashes and frozen source manifest, loads only the 17 required arrays, and writes a graph plus provenance. Matching completed outputs are reused before derivation; stale or partial outputs are refused. Excluded rows return an explicit unavailable result. Missing measurements are never fabricated.

- **Seven generated-input tests passed**, run by the Sol implementation worker: schema/identity failures, missing fields, excluded rows, component cap, input tampering, required-field loading and checkpoint reuse.
- **Claude Fable independently ran the original operators**, without importing the new adapter, and wrote the reference graph. Its 26 check groups include independent flood-fill connectivity, cell coverage, hierarchy unions, contact counts and supported/missing depth relations.
- **Twenty final root checks passed**, including exact equality of the entire graph, input identity, original-source identity and absence of private arrays or attached words. The canonical graph SHA-256 is `1bc7b3dfbed67a9878418f102a1966e854bfef2d2bcf444b7d4ff112c7efc01d`.

The independent structural checks do not separately validate every original formula. In particular, occlusion/touch truth, gap and similarity calculations, dictionary aggregation, depth summaries, column displacement and neighbour tie-breaking were not all independently reimplemented. Exact graph equality verifies that this adapter transmits those original outputs unchanged.

## Measured cost and deviations

The conversion reported **0.740 seconds** after imports. The complete bounded child command used **2.044 seconds wall**, **1.121 CPU seconds** and **765,538,304 bytes peak RSS** by child resource accounting; no GPU was visible or used. The shared queue's waiting/settling time is outside that command timing. The original archive is 28,956,848 bytes; 1,567,678 bytes of required arrays were decoded. Whole-file hashing still reads the complete archive. These measurements concern a warm local fixture and cannot price national throughput.

Claude's second numerical invocation took 0.702 seconds; its full review session took 130.45 seconds and reported $1.4892252 at CLI list prices, not an account-credit measurement. Coordinator and Sol token charges were not metered here.

Two deviations are retained in the receipts. The coordinator initially used system Python to construct the admission, which failed before array access; the admission was rebuilt with the required conda interpreter before the queued numerical command started. Claude ran its checker twice although its prompt requested one invocation: the first identified two errors in the review script's ordering/threshold assumptions. Fixing those checks left the reference graph hash unchanged. There was one adapter execution and no changed acceptance tolerance. Claude's prose says 24 checks; its actual machine-readable receipt contains 26, which is the count used here.

## Evidence and stopping point

The [checkpoint](qualification_task8_graph_consumer_checkpoint_20261230.json) binds the source and evidence. Local artifacts are in `/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task8_graph_consumer_20261230/`:

- `operation/run/public_graph.json` and `completion.json`: checked graph and input/source identities.
- `input_binding.json`, `protocol.json`, `admission.json`, `operation/end.json`: frozen scope and measured execution.
- `fable_review/independent_replay.py`, `reference_graph.json`, `review.json`: independent original-path replay and structural checks.
- `root_check.json`: exact comparison and review disposition.

All original measurements remain intact. This result admits the adapter at the tested scope, not national production, arbitrary input populations or added scientific meaning. **Task 9, a matched scientific comparison of all five families on existing city observations, remains unrun.** It still needs exact common observation, dictionary, producer and capture-control bindings. Automation remains paused; no successor was launched.
