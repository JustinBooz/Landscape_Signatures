# Biel teacher duplicate consolidation

This operation preserves the canonical teacher under
`/media/jubooz/EXTERNAL_1/cloud_biel_full_20261005/recovered_volume_20261011/first_fit_20261005/bundle/teacher`.
It replaces only the `teacher` directory in
`/media/jubooz/EXTERNAL_2/cloud_biel_full_20261005_bundle_copy` with a stable symlink
to that canonical directory. All derived service arrays, metadata, model files,
scientific manifests and protected partitions remain where they are. One
stat-based physical verification receipt is refreshed after full certification;
its previous bytes remain in the migration evidence.

The user authorized verified reclamation on 23 December 2026. The exact operation
requires its own full certificate; this script is not a generic cleanup command.
Run from the repository root with the conda environment and shared memory gate:

```bash
SETTLE_S=1 scripts/one_off/_gated_run.sh 2 verify-biel-duplicate /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -B scripts/storage_reclamation/verify_biel_duplicate.py --out /media/jubooz/EXTERNAL_2/storage_reclamation_20261223/teacher
```

The verifier checks the bound manifest identity and hashes **every file in both
bundles**, including the derived arrays that will not move. It refuses unknown
teacher files, symlink members and duplicate hardlinks. A stat-bound journal
supports interrupted verification, with incomplete final records rechecked. The
final certificate binds the complete journal, roots, original hashes and current
file identities. `verified_no_mutation` means no data have been removed.

After reviewing the complete certificate and the exact teacher scope:

```bash
SETTLE_S=1 scripts/one_off/_gated_run.sh 4 consolidate-biel-teacher /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -B scripts/storage_reclamation/consolidate_biel_teacher.py --out /media/jubooz/EXTERNAL_2/storage_reclamation_20261223/teacher --execute
```

The consolidator takes an exclusive migration lock, checks every certified file,
checks accessible writable handles including hardlink aliases, and tests the
unchanged frozen integrity checker and actual Bundle teacher reader. Selected
rows are explicitly training examples; no protected test examples are evaluated.
It checks both the live service's health body and ready endpoint.

A Linux atomic directory/symlink exchange keeps the public teacher path present.
Before the first unlink, a reader mismatch restores the original directory and
verification receipt. The code inspects actual filesystem layout even if a
successful rename was followed by a failed directory flush. After the first
retirement, the canonical link remains authoritative: it never rolls back to an
incomplete duplicate. Re-running the identical command resumes from certified
remaining files, independent of whether the previous process wrote its last log
entry. Finalization is also resumable after the duplicate directory disappears.

Only manifest-listed teacher files are unlinked, with immediate canonical and
duplicate identity checks. Unknown files stop the operation. Empty directories
are removed individually; there is no recursive deletion. File and directory
flushes make receipts and transitions durable. The final receipt distinguishes
retired payload/allocated bytes from observed filesystem free-space change,
which can include concurrent activity or delayed release of open files.

`transition.json` must say `phase: complete`, and the real reader/health checks
must pass, before capacity is counted as reclaimed. A later repeat checks the
canonical inputs and reader without recreating a backup. An already-consolidated
bundle is intentionally refused by the original two-copy verifier: validate it
through the completed consolidation receipt, not a fictional second copy.

Read-only `/proc` inspection cannot see every inaccessible process or prevent a
future writer. Immutable-input provenance and the mandatory immediate identity
checks remain the preservation gates; a quiet process snapshot is not proof of
exclusive ownership.

Failure-oriented fixtures use only tiny disposable bundles, real atomic rename,
and hard child-process termination. They cover rollback, partial-retirement and
finalization recovery, unexpected files, stale inputs, source aliases, locking,
service readiness and broken verification journals:

```bash
/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -B -m unittest discover -s scripts/storage_reclamation -p 'test_*biel*.py' -v
```

The executed verifier source and all machine-local evidence belong under the
versioned external evidence directory. Bulk data and per-file journals are not
committed to GitHub.
