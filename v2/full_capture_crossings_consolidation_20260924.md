# Acquisition crossing consolidation — 2026-09-24

Follow the completed metadata index without changing its input identity or selection. Retain exactly its primary flag (25 m, 20 degrees, different creators), and globally deduplicate unordered observation endpoints. No atom responses, captions or pixel content enter selection.

Use a disk-backed SQLite integer primary key `i*N+j`, where N is the pinned observation count and `0 <= i < j < N`. Check signed-integer capacity and reversible encoding. Read at most 100,000 rows per batch; cap SQLite cache at 128 MiB. Each input part and its processed receipt commit in one transaction, so interruption cannot mark a partially inserted part complete. Verify upstream completion, generation identity and every input hash; preserve code identity on resume.

Completion requires every upstream part, exact per-part primary row counts, database integrity check and final database hash. Report original pair rows, unique pairs and duplicates separately. The candidate database is not a verified same-scene dataset, nor a landscape label. Acquisition-pair overlap, independent units and image overlap remain subsequent checks. The neighborhood cap in the upstream index remains a limitation.

Known-answer checks exercise duplicate elimination, reversible endpoint encoding and rollback of an interrupted transaction.
