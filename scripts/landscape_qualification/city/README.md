# City attention/relationship comparison instrument (A1r7)

Engineering instrument for R3 of `v2/scientific_workplan_20261223.md`: does adding
attention or relationship descriptors to content + position improve a held-out
same-place-versus-matched-other-place margin, beyond an identical-capacity
reassigned control?

**Status: provisional, synthetically qualified only, real rows refused.** No real
row has been read. No parameter is frozen. No interval, threshold or scientific
result is produced. A1r2 repaired the findings of the independent A1 review; A1r4 repairs the
engineering findings E1–E4 and the bounded-worker gaps of the independent A1r2 review. The
scientific interfaces (estimand proposal, roster, controls, withheld intervals) are unchanged.

```
contract.py   external ledger validation, immutable snapshot, approval binding
adapter.py    metadata-first, selective, bounded streaming of two families
features.py   finite per-image blocks and within-image reassigned controls
design.py     roster, proposed estimand, transforms, stratum reassignment, operation ledger
evaluate.py   pair-margin evaluation, common support, dependence audit, resumable run
receipts.py   locked, input-bound run directory, drift refusal, operation timing
synthetic.py  two-phase source stand-in + ledger with planted answers (not measurements)
test_city.py  known-answer, failure and review-regression battery
```

## Use (synthetic stand-in)

```python
from scripts.landscape_qualification.city import contract, design, evaluate, synthetic

world = synthetic.World(seed=1)
ledger = contract.Contract(world.header)
artifact, digest_held_out_of_band = world.approval(ledger)          # stand-in, not an authority
admission = contract.Approval(artifact, digest_held_out_of_band).admit(
    ledger, world.source().binding(), roles=('development',))
summary = evaluate.run(world.source(), admission, design.Roster(), new_output_directory)
```

Tests (CPU, about 80 s):

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= \
  /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -B -m unittest scripts.landscape_qualification.city.test_city
```

## Access rules

1. **Real rows are refused.** `contract.REAL_ROWS_ENABLED` is `False`; a
   `c0_approved` ledger fails closed whatever it carries, until C0 defines the
   approval schema and a reviewed change flips the switch.
2. **Approval is an external artifact.** `Approval(bytes, expected_sha256)`
   checks the artifact bytes against a digest obtained out of band, then `admit`
   requires its body to name the contract content digest (authority envelope
   excluded), purpose, readable roles, the exact readable image set, the
   protection policy, and the source generation, catalogue digest, dictionary
   digest and dictionary size. Only the resulting `Admission` opens a stream.
3. **The contract is a private frozen snapshot.** Later changes to the caller's
   header have no effect; accessors are read-only; the snapshot is re-hashed
   before every authorisation.
4. **Metadata before payload.** For each image the source's metadata identity
   (image_uid, global row, shard, shard-local row, compact row, status, support)
   is compared with the ledger first. A mismatch stops the stream with zero
   payload reads. Then only `region_sparse` and `graph` are read; nested payload
   identities and the retained-support count are checked again.
5. **Selective source.** `adapter.SelectiveCatalogueSource` wraps an open
   `RepresentationReader` without calling `read_image` (which would also open
   dense banks, scene codes, attention arrays and layer caches). It hashes the
   catalogue and dictionary files as opaque bytes, binds the imported reader
   module sources, and keeps the reader's regional-code verification. Untested
   on real rows. Opaque container hashing is reported as `container_hash_bytes`,
   separately from observation reads.
6. **Run directory.** One writer owns the directory inode (advisory lock on the
   directory itself, released when the process dies). Every read and write goes
   through descriptors relative to that inode and first checks that the path
   still names it; a moved or replaced directory or checkpoint folder is refused.
   Reads create nothing and nothing works after close. Keys and folder names are
   confined to declared, safe names; symbolic links are not followed. The stored
   receipt body must match its own digest and the expected binding: city code,
   runtime versions, admission, source binding (including reader code) and
   roster. The same binding is recomputed before every checkpoint write.

## A1r4: admission, ownership and source identity

* `Admission(contract, approval, source_binding, roles)` validates on
  construction and derives the readable image set itself; none can be supplied.
  `verify()` repeats every rule and runs at each stream and run boundary.
* `Approval` keeps its verified bytes; `body` and `sha256` are read-only and are
  re-derived from the bytes on every use.
* A source declares `SOURCE_KIND` (`synthetic_fixture` or `actual`); its binding
  must agree with a strict boolean, and an actual source is refused at the stream
  boundary while `REAL_ROWS_ENABLED` is `False`, whatever the admission says.
* `SelectiveCatalogueSource` hashes containers with a before/during/after
  identity check, compares (device, inode, size, mtime, ctime) at every
  `binding()`, re-hashes the reader module sources each time, requires every
  function it calls to be defined in a bound module, takes the generation from
  the catalogue's own record, and refuses a catalogue with a WAL or journal.

These are consistency checks for cooperating workers. They are not a security
boundary against code that deliberately rewrites private state.

## A1r4: declared bounds of one worker

`Roster` carries, and `preflight` / `RunDirectory` enforce:

| Bound | Default | Enforced |
|---|---|---|
| Combined planned peak vs `max_rss_gib` | 8 GiB | before any read; observed peak after each batch and unit |
| `min_host_available_gib` | 2 GiB | preflight and after each batch and unit |
| `max_payload_mib_per_image` | 16 MiB | after each read (detection, not prevention) |
| `max_checkpoint_mib` | 64 MiB | before each write; before each read, on the open file |
| Receipt size | 1 MiB run, 4 KiB unit | before reading |
| `max_output_gib`, `min_volume_free_gib` | 1 GiB each | at open (planned output) and before each write |
| `max_wall_s` | 3600 s | before each checkpoint write |
| `max_invocations`, `max_cumulative_wall_s` | 8, 14400 s | at open; an unfinished invocation keeps the full charge of its claim (A1r5) |

There is no retry inside an invocation. `Roster.operations(contract, replay=...)`
declares every stage of a first run and of a full replay; the battery compares
both with executed counts. The timing report adds whole-process wall, CPU, peak
memory and `/proc/self/io` byte counters, and states what lies outside it.

**Still preventing actual-worker admission:** the historical readers' own
buffers and byte traversal are not bounded or separately counted here (their
per-image container hashing appears only inside total read bytes); the SQLite
snapshot policy is unqualified; no bound has been exercised at real scale; the
deadline is checked between operations, not inside one.

## Proposed contract schema (`city_contract/1-proposed`)

What the instrument needs from C0; a proposal, not the shared contract. Header:
`schema`, `contract_id`, `qualification_state`, `authority` (envelope, excluded
from the content digest), `generation`, `identity_namespace`, `cities`,
`protection_policy {id, sha256}`, `fold_scheme {n_folds, grouping_keys}`,
`pair_matching`, `reassignment {id, stratum_definition}`, `images`, `triplets`
(inline or hash-bound JSONL).

Image row: `image_uid`, `global_index`, `embedding_file`, `row_index_in_file`,
`array_row`, `generation`, `city`, `source`, `role`, `exposure`, `place_id`,
`capture_id`, `dependence_unit`, `fold`, `stratum`, `support_patches`.

Unconditional invariants: no place, capture or dependence unit spans folds,
cities, or readable and closed roles; each place lies in exactly one dependence
unit; `grouping_keys` must list all three and cannot relax this.

Triplet row: `triplet_id`, `anchor`, `repeat`, `control`, `city`, `fold`,
`matching`. The ledger supplies the pairwise evidence; the city only validates:

```
matching: {independent_acquisition: true | false | "unknown",
           content_distance: {anchor_repeat, anchor_control},
           differences: {orientation: {...}, support: {...},     # magnitudes
                         capture: {...}, source: {...}}}         # "same" | "different"
pair_matching: {id, evidence_sha256,
                content_distance: {metric, caliper, balance_tolerance},
                difference_tolerances: {orientation: {caliper, balance_tolerance}, support: {...}}}
```

A value outside its caliper, unlike categorical relations between the two pairs,
or a per-city mean imbalance beyond the declared tolerance is an error. An
`unknown` value, or acquisition that is not qualified as independent, leaves the
triplet unsupported with a counted reason.

Approval artifact (`city_approval/1-proposed`): `schema`, `authority`,
`contract_content_sha256`, `purpose`, `allowed_roles`, `allowed_uids_sha256`,
`allowed_uid_count`, `protection_policy`, `source {generation, catalogue_sha256,
dictionary_sha256, dictionary_size}`.

## Roster (provisional)

Per primary layer (12 and 18, never pooled or aligned): `content`, `position`,
`content_position`, `attention_addition`, `relation_addition`, `joint_addition`,
and for each addition two reassigned controls of identical readout width.

* `__structure_reassigned`: inside each image, each sender's directed attention
  weights (with head SD) are permuted among its receivers and CLS masses among
  parts; adjacency, depth-order and occlusion labels are permuted among pairs of
  the same eligibility class. Tests correspondence beyond the kept marginals.
  The joint control applies both block interventions; it is not one randomised
  scene graph.
* `__stratum_reassigned`: the image's family block is exchanged, as a bijection
  inside city x role x fold x ledger stratum, with an image of another
  dependence unit, and the captures of one place draw from pairwise different
  units. A stratum with no such exchange is reported infeasible as a whole.
  The search is seeded and bounded (64 attempts), so it is conservative.

`position_grid_control` and `depth_availability_control` are required by R3 and
**not implemented**; every summary lists them as `unimplemented`.

Blocks reuse registered definitions as a fixed reduced list. `content` reproduces
the historical producer composition (coefficients weighted by retained 33-grid
support area over firing area), is a final-layer measurement shared by both
layers, and is reduced by one training-fold SVD of fixed rank. Parts are ordered
label-free; fully tied parts are resolved by the smallest whole-graph
serialisation. Positional ties stay in the denominator with half credit.

## What is reported

* Proposed primary: the training-standardised repeat margin
  (`design.ESTIMAND`): held-out score margin divided by the training-fold score
  spread of the same fit. It needs scientific review before any freeze.
* Secondary diagnostics, labelled as such: win rate, raw log-odds margin.
* `uncertainty: withheld`. No interval is computed. Each arm and contrast carries
  a dependence audit (units touched, independent components, largest component).
  `evaluate.component_interval` is a proposal for review and is not called.
* Non-converged fits, degenerate score scales and thin support give
  `unsupported` with a reason and no number.
* `Roster.operations` states every stage count before launch; the battery checks
  them against executed counts. `Roster.preflight` and the nonzero and resident
  memory bounds fail rather than sample or reduce precision.

## Not established here

Real identities and exposure; independent repeats and pairwise balance on real
rows; equivalence of each block with `downstream/features.py`; the two missing
controls; a reviewed uncertainty and multiplicity design; effect ranges;
resolvability; any measured development or production cost.

## A1r5: accounting repair, bounded shard reader, external supervision

Generated files only. Actual sources stay closed in two independent places (`contract.REAL_ROWS_ENABLED = False`
and `supervisor.validate_job`). Scientific interfaces and `features.py` are unchanged.

### Run-directory accounting (`receipts.py`)

- Limits are validated at the `RunDirectory` boundary: exact names, exact types, finite values, admissible ranges.
- Every retained `started_NNN.json` / `finished_NNN.json` is validated before a new claim is written: exact
  fields, schema, contiguous invocation numbers, finite positive claim, finite non-negative duration, known end
  state. Anything else is `ChangedInputError`.
- An invocation is granted `min(max_wall_s, max_cumulative_wall_s - charged so far)`. The grant is written into
  its claim, enforced at every checkpoint operation, before the timing report is written and again after it.
  An overrun is recorded with its real duration and state `overrun`, and is not published.
- An invocation without an end record (crash, kill, or closed without publication) keeps the full charge of its
  claim. Closing never writes.

### Bounded reader (`shards.py`, fixture writer `producer_fixture.py`)

`BoundedShardSource` reads the producer's on-disk layout (store NPZ, sidecar and graph Parquet tables, flat
regional bank) without importing or calling any historical reader and without SQLite.

1. `plan()` is metadata only: receipts, sizes, Parquet footers, NPZ directories, NPY headers. It refuses oversize
   containers, compressed or object NPZ members, missing columns, row groups without `global_index` statistics,
   row groups whose decoded memory (computed from the schema, variable-width cells at a declared maximum) exceeds
   the bound, and a hash budget that the listed containers would exceed. The result is the lineage document:
   per-container path, size, committed digest and file identity (device, inode, size, mtime, ctime).
2. A source is built from a lineage and an independently supplied digest of it. Current metadata must reproduce
   that digest exactly.
3. Each shard is opened once, each container hashed once against the digest its receipt commits, then read by
   exact ranges: one sidecar row group, the matching table row groups, 8 + 137 bytes of the store, 65 pointers and
   the image's index and value ranges of the bank. Stored precision is returned as stored.
4. Three counters are kept apart: `hash_bytes`, `metadata_bytes`, `materialised_bytes`.
5. With `unrequested_decode = 'refuse'` (default) a row group is decoded only if its footer statistics prove
   every row in it is admitted. `'count'` decodes, discards and counts the neighbours. Which one an actual
   admission permits is undecided.

`GeneratedShardSource` is the same reader, restricted to directories that carry `GENERATED_FIXTURE.json`;
`BoundedShardSource` refuses such directories. The file layout of the fixture follows the historical readers'
source text. Whether actual files satisfy the plan is unknown until a metadata-only admission reads their
footers and headers.

### Supervision (`supervisor.py`, `worker.py`)

`supervise(job_path, job_sha256)` runs one attempt of a job in a separate worker process:

- the worker runs under `python -I -B`, from a bundle of the city source that the supervisor read once; the
  worker's loader verifies the bundle digest and compiles the bytes it verified;
- kernel limits on address space, CPU seconds, file size and open files; own session; scrubbed environment;
- the supervisor samples the worker and the host and kills the process group on a wall, resident-memory,
  host-memory or volume breach. Memory and host floors act at sample intervals; there is no cgroup;
- attempts are finite and cumulative, with the same record validation as the run directory;
- after the worker is reaped the supervisor writes `attempt_NNN.json` (kernel accounting of the whole worker
  lifetime, the worker's stage report including publication and closure, source counters, output inventory,
  digests, supervisor phases) and `closure_NNN.json` (cost of writing the attempt record).

Profiles: `generated_engineering` holds small test limits and is labelled as not being resource evidence.
`actual_admission` holds the 40 GiB volume / 24 GiB running host / 28 GiB entry floors as minima that cannot be
lowered; it is validated but never run. `supervisor.ACTUAL_ADMISSION['missing_contracts']` lists what an actual
job still needs.

## A1r6: repairs to the supervisor ledger and the decode ceiling

Repair only; no new scope. Generated files only.

- **Ledger records (S1).** Claim, end and closure records have exact field sets (`CLAIM_FIELDS`, `ATTEMPT_FIELDS`,
  `CLOSURE_FIELDS`). Before a new claim, `ledger(folder, profile, job_sha256, code_bundle_sha256)` validates every
  retained record and the links between them: attempt number, job, code bundle, grant, prior charge, the digest
  and length of the end record named by its closure, and that charges add up. Attempts of another job or code
  bundle are refused. This is local consistency, not a tamperproof counter.
- **Durable charge (S2).** An attempt is charged `entry_to_attempt_record_durable_s` from its closure record,
  which includes writing the end record. If that total exceeds the grant the closure's `final_state` is
  `overrun`, and `supervise` returns that state (`recorded_state` keeps what the end record says). Without a
  closure the charge is `max(grant, recorded charge)`; without an end record, the grant. Not measured anywhere:
  the write of the closure record itself (under 1 KiB, two fsyncs).
- **Pinned directory (S3).** `Supervision` opens and locks the directory once; all listing, reading and writing
  is relative to that descriptor, and the path must still name the same linked directory before each
  operation, before launch and at every sample. On a mismatch the worker is killed and `ChangedInputError` is
  raised; nothing is written at the path. The worker writes its report through the inherited descriptor.
- **Decode ceiling (R1).** `traversal_ceiling` prices one lookup per admitted row and table and, at each lookup,
  every row group whose statistics can contain the row. That bounds any order of lookups in any layout. It is
  checked against `max_table_decoded_bytes_total` before any read, declared in `source_operations`, and
  enforced as a budget charged before each decode. The plan's `table_decoded_bytes_each_row_group_once` is no
  longer presented as a maximum. No row is dropped and no value changed.

## A1r7: component-sum check of the closure record

One rule added to the ledger. The pre-write measurement in the end record and the end-record write in the
closure are disjoint intervals, so a closure is refused when its durable total is below their sum by more than
`COMPONENT_TOLERANCE_S` (1e-6 s). The tolerance covers double rounding of monotonic-clock differences (about
1.5e-8 s at a year of uptime) and is far below any real durable write. Nothing else changed.

## A1r9: header census (generated fixtures only)

`header_census.py` is a separate finite operation: receipts, exact Parquet footer ranges, store ZIP directories
with two NPY headers, the bank layout and identity columns of a sealed ledger. It decodes no row group, page or
array and keeps no cell value. `census_actual` and any job that is not a generated fixture are refused
unconditionally; `ACTUAL_REQUIREMENTS` lists what a separate root admission would need. It reuses the reviewed
supervision directory, profile, breach rules and verified-bundle bootstrap without changing `supervisor.py`,
and allows the operation plus one replay. Tests: `test_header_census.py`.

## A1r10: three repairs of the header census

- **Source path identity.** A pinned descriptor is no longer taken as proof of the declared path. Before every
  shard, before every checkpoint and before publication each source directory must still be the inode at its
  declared path, with the same ancestors and the same mount, and still the named entry of its pinned parent;
  likewise the ledger file.
- **Durable closure accounting.** Three records per attempt, as in the supervisor ledger: claim, closure record,
  and a final record with the measured time until the closure record was durable. The ledger charges that
  durable total; above the grant the attempt is an overrun, never completed. The write of the final record is
  the one unmeasured tail and needs an external complete-process timeout; `closure_reserve_s` is a margin, not
  a bound.
- **One input envelope.** Header ranges, the ledger seal and the ledger query are debited to `max_read_bytes`
  before they are read; seal plus one worst-case pass of the query must fit before the first ledger byte.
  Counters stay separate; read-back of checkpoints and output has its own `max_readback_bytes`.
