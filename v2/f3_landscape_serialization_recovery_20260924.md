# F3-L serialization recovery, 24 September 2026

The iso numerical discovery completed through k=33 and wrote all three view
axis arrays at 14:06, then failed while JSON-encoding NumPy boolean values in
the report. There is no report or complete receipt. Downstream jobs stopped
as their dependencies require those receipts. The already-armed isolated
geometry recovery then started from its shard-4 checkpoint; it has compute
priority until terminal to avoid another memory overlap.

The only producer change converts NumPy scalar values to Python scalar values
at JSON serialization. The discovery algorithm and registered parameters are
unchanged. The original preparation pins the producer hash, so a recovery
generation must preserve the original `prepared.json`, update only that hash in
a copied receipt after verifying every prepared product, every other input
hash and every large source identity, then rerun the independent UID/value
auditor and pin the new receipt. Preserve the partial iso axes and error log.
Do not manufacture a discovery report from rounded progress lines. Repeat the
same seeded discovery for iso and allow rec/lo to follow. Resume scoring,
caption terms, corpus application and photographic review only after complete
fit receipts. Record old/new receipt hashes and the changed code hash.

This is a software failure and recovery, not an additional model selection
round. The first run's numeric progress is diagnostic only until the repeated
fit reproduces it and writes its full report.
