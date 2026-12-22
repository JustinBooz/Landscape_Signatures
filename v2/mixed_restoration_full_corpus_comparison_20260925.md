# Full-corpus paired comparison of ViT-L mixed-atom restoration

Registered 25 September 2026 before the 2,028-shard mixed-restored
build completes. Compare the historical region-first vectors with the
new mixed-restored vectors on **identical original global rows and
identical retained 8×8 parts**. Require both full-corpus completion
receipts, the same 15,903,632 eligible rows and exact zero-row
agreement. Stream all 16,576,564 vector pairs in original-row order;
renormalize each float16 vector in float32 for cosine and angle.
Persist one angle per original row, NaN on ineligible rows, and a
receipt. Report the exact eligible-population median, 90th and 99th
percentiles, plus source and unmarked-versus-part-suppressed strata.
Reconcile every source and row count against the original inventory;
check that the frozen 192-photo pilot's angular displacements are
reproduced within float16 tolerance at those exact UIDs.

This comparison quantifies representation change from restoring 458
non-tunnel mixed atoms under one fixed region policy. It is not
explained variance, proof that restored atoms are exterior, a
geographic effect or a geometry rerun. The later axis, region and
clustering analyses must still distinguish genuine exterior content
from added capture/road-surface sensitivity.
