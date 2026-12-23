# Exact regional sparse-source transport

This package verifies and restores the national seed-0 converged regional CSR
archives from the existing flat bank. Verification and exact export are separate
from the explicitly gated, journaled duplicate-retirement command. Distinct
raw-token norms, global image IDs, masks, decoder/bias, dictionaries and
panel/progress files stay where they are. The separate Biel teacher consolidation
is documented in [BIEL_TEACHER.md](BIEL_TEACHER.md).

Run all-source certification through the shared gater with the conda environment:

```bash
SETTLE_S=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 scripts/one_off/_gated_run.sh 8 sparse-exact-full-verification /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -m scripts.storage_reclamation.sparse verify
```

The default evidence directory is
`/media/jubooz/EXTERNAL_2/storage_reclamation_20261223/sparse`. Each source archive
is freshly hashed against the historical flat-build receipt. Its complete flat
slice (pointers, ordered IDs, activation bits and separate sparse norms) is also
hashed against that receipt. Every global ID is checked; retained raw norm and
identity files are hashed. Original ZIP/NPY structural bytes are captured in a
small template. One temporary source NPZ is restored, fsynced and independently
read-back hashed. Its whole-file digest must equal the original historical digest.
The temporary payload is removed; the original is never touched.

This preserves arbitrary original stored ZIP metadata, member order, NPY headers,
dtype, atom order, fp16 bits and empty cells without depending on a NumPy writer.
Unsupported container layouts, corrupt/missing inputs or identity mismatches fail
closed. Per-shard receipts make verification resumable only while the code and
generation identities remain unchanged. If changing verifier code, use a new
evidence generation, preserving previous receipts. `COMPLETE.json` means complete
file restoration certification; it does **not** mean sources were retired, readers
were migrated or capacity was reclaimed. Source and flat metadata must be checked
again before any retirement. A changed identity refuses retirement and requires
new full certification; a cached digest is never rebound to a new file stamp.

After complete verification, export any historical source file to a new explicit
destination (no destination overwrite):

```bash
/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -m scripts.storage_reclamation.restore_sparse fov90__corrected-google-000000 /path/with/free/space/restored.codes.npz
```

For a migrated reader, import the explicit compatibility helpers:

```python
from scripts.storage_reclamation.compat import load_npz, source_sha, source_stems
with load_npz(source_path, allow_pickle=False) as arrays:
    values = arrays['data']
```

Existing source files use ordinary NumPy reads. Missing-source fallback refuses
until a separately reviewed `ACTIVE.json` with `active: true` and the exact
`COMPLETE.json` digest is installed. It restores one verified temporary shard in
the evidence directory, checks its complete hash, and removes it after the handle
closes. Restored-file lifetimes are serialized per cache root; callers must close
handles and must not nest two simultaneous missing-source loads in one process.
The frozen low-level primitive has a 4 GiB emergency guard plus one source shard;
this is **not** campaign storage admission. Scheduled consumers must reserve their
declared scratch and retain the 40 GiB per-volume working floor before launch.
A crashed reader can leave an orphan
cache directory; examine and remove only these named temporary directories after
checking no process holds them. Automatic orphan deletion is deliberately absent.

`source_sha` freshly hashes actual/restored bytes. `source_stems` provides the
certified virtual namespace; `source_exists` checks registered availability;
`source_record` reports original bytes/mtime separately from the physical
transport attestation. They do not monkeypatch NumPy, `open`, `stat`, `glob` or
filesystem existence. Consumers that enumerate the old directory, open raw paths,
check stat/mtime or bind source hashes need an explicit integration or an exported
exact source file before being run. Full restore capability preserves their input
format, but does not make an unmodified hard-coded reader automatically compatible.

The existing live/new scientific readers primarily use the flat bank. The older
NPZ consumer census and `/proc` snapshots belong in the evidence directory. An
empty accessible-process snapshot does not prove no reader exists, especially
when `/proc` entries are inaccessible. Reader tests, current service/process
review, complete certificates and a per-file retirement journal are required
before source retirement. Never unlink the entire source directory.

## Certified duplicate retirement

`retire_sparse.py` requires the complete restoration proof plus a separately
reviewed `reader_gate.json`, bound to the exact proof and implementation hashes.
It closes the full verification interval by checking every remaining source and
retained sidecar identity, every template/receipt hash, and the canonical files'
device, inode, size, mtime and ctime. It refuses unknown source NPZ names, changed
files, absent files without prior durable intent, active source readers, and
unreviewed inaccessible same-user processes. Before each unlink it rechecks the
source and canonical identities. The already-verified hashes remain bound to
those unchanged identities; it does not needlessly reread the entire archive.

Only the exact 2,028 manifest-listed `*.codes.npz` files are eligible. Each action
writes and fsyncs an intent, unlinks one duplicate, fsyncs its parent, and records
completion. Resume handles a successful unlink before journal completion.
`ACTIVE.json` enables exact missing-source transport; `RETIRED.json` records
completed retirement. Other files are inventoried and must remain unchanged.
The retained canonical arrays are never rewritten, truncated or quantized.

**Preserve the certificate directory alongside the canonical flat bank.** Its
`contract.json`, `manifest.json`, `COMPLETE.json`, `templates/`, `parts/`,
`ACTIVE.json` and the files required by their hash bindings are reconstruction
inputs, not disposable audit logs or caches. Retain the full directory, including
retirement and compatibility records, so future readers can verify and restore
the historical source files.

```bash
SETTLE_S=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 scripts/one_off/_gated_run.sh 2 sparse-exact-retirement /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -m scripts.storage_reclamation.retire_sparse
```

## Unmodified historical programs

`legacy_sparse.py` is an explicit preflight; it is not transparent filesystem
compatibility. Supply a JSON array of every required shard stem. Programs that
enumerate the complete source directory need **all 2,028 stems**, not a partial
list. The launcher restores missing shards at their original paths, with exact
original bytes, original mtime and original permission bits. Inodes and ctimes
necessarily differ; original ownership is recorded but ownership/xattrs are not
emulated. Current historical readers run under the project user's permissions.
Programs requiring original inode/ctime or undeclared inputs must not be launched
through this procedure without a separate compatibility review.

```bash
/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -m scripts.storage_reclamation.legacy_sparse run --stems-file /absolute/path/requested_stems.json -- /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python /absolute/path/historical_program.py
```

Peak restored payload is the sum of requested missing source files, with a 40 GiB
free-space floor for this launcher. The largest shard is 430,304,530 bytes; the complete original
bank is 282,782,989,884 bytes. The retained exact-on-demand adapter instead uses
at most one shard at a time. A historical full-directory run therefore temporarily
consumes the reclaimed 283 GB; it cannot be scheduled while that same space is
occupied by new analysis outputs. A precise current runtime is recorded in the
production reader-validation evidence; the initial complete verification rate is
not a guaranteed export throughput. Exact restoration performs one range hash,
one canonical-to-source write, and a complete source read-back hash per shard.

The launcher owns a separate child process group. It records that ownership
durably before allowing the command to execute, waits for actual exit on Ctrl-C,
and keeps restored inputs if the child's lifetime becomes uncertain. Only its
own unchanged restored copies are cleaned. Programs that daemonize or detach
descendants into another process group/session are unsupported. A killed launcher
may leave safe temporary copies. Recover their named session only after every
consumer has exited; the command refuses any surviving recorded group/session:

```bash
/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -m scripts.storage_reclamation.legacy_sparse recover /absolute/path/to/certificate/legacy_sessions/SESSION.json
```

The independently tested unchanged `archive.spot_check_identity` accepts exact
materialization, including its source SHA, content, byte count and mtime checks.
Missing historical files fail without the explicit preflight. Frozen scientific
modules and existing model/source-bound receipts are not edited or relabelled.

Run synthetic empty-row, unusual-ZIP, fp16-bit, corruption, wrong-identity,
missing-norm, no-overwrite, interruption/resume and activation tests:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -m pytest -q scripts/storage_reclamation/test_sparse.py scripts/storage_reclamation/test_retire_sparse.py scripts/storage_reclamation/test_sparse_retirement_review.py
```
