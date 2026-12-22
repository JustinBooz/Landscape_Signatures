# Independent native 7B region discovery

Registered 2026-09-22 before arm outputs. User requested an independent 7B counterpart and that it
be queued as well. The existing RAW diagnostic is 7B-only but uses PCA-64 of cell means; this arm
instead retains all 4,096 coordinates of the L2-normalised native 7B embedding.

The scientific contract is the [ViT-L registration](vitl_region_discovery_prereg.md), with these
explicit substitutions: native 7B embeddings via the validated `interrogation.io` loader replace
the ViT-L gather; full-width fields/rotation and the six native-width smooth-field battery trials
use 4,096 dimensions; no ViT-L presence filtering is needed. The selector, seeded cap, partition,
capture design, F19 split, null count, ladder, within-backbone admission and persistence are identical.
No peer field enters discovery or admission. Full rotation retains every dimension, preserving
Euclidean distances without whitening or dimensionality reduction. Zero-lag covariance is
accounted for by rotation; cross-coordinate lagged covariance remains a null-model limitation.

Post-discovery comparison uses ViT-L in FD, AIM and V-JEPA2 in F3, explicitly labelled shared-axis
comparison views. Also compare against the independently discovered native ViT-L region ladder,
using cell-id joins, common-support coverage, same-K ARI/AMI and best-rung per-region Jaccard.
None of these comparisons changes the 7B validity or persistence map. Results are 7B-supported
regions, not automatically cross-model signatures or discrete landscape types.

Certification is separately fingerprinted: field-block equivalence, full-rotation distance
preservation, missing-support metrics, mixed dates and no-peer enforcement; the inherited
planted/smooth/capture battery with peer inputs removed; and six native-4096 smooth stress trials
(seeds 100..105, 16 latent factors plus coordinate noise, 30 null draws, K=6/8/12). The inherited
bars stand unchanged (>=10/12 recovery, >=8 valid; <=10% pooled smooth rejection; capture exclusion).
No real-data production proceeds if any certification fails. This arm does not establish a finer
spatial search than the current K<=96 ladder.

Order: successful native ViT-L service exit and agreement completion receipt → own battery →
fields → regions → persistence → agreement. Every heavy stage uses the shared memory gate,
four-core quota, no GPU and 65 GiB memory ceiling. Full native-4096 nulls are substantially more
expensive than shared-axis tests; there is no measured completion estimate. Failure stops the
sequence, without altering the two predecessor jobs. Separate frozen sibling implementation avoids
editing the queued ViT-L executable. Code/spec/input identities and stage receipts prevent mixing.

Outputs: `graph_pipeline/outputs_v2_7b/content_regions_native_P_20260922/7B_NATIVE4096/`;
parent root contains persistence and agreement tables. No automatic adoption or website changes.
