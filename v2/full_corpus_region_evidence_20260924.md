# Full-corpus region-atom evidence map (2026-09-24)

The previously fitted, converged ViT-L 8×8 SAE has exact native-row codes
for 16,576,564 corpus records. This pass measures, for **every decodable
region**, the nonnegative code-mass share in each of the five exhaustive
corrected atom-role groups: landscape-consistent, capture-consistent,
mixed, tunnel-associated, weak/uncertain. Invalid region norms remain
invalid; missing patch inputs are never silently imputed. The pass
preserves all region codes and does not remove atoms or photographs.

Outputs are checkpointed per original code shard and retain its exact
global-index vector, 64-region validity, and float16 five-role shares.
Each valid cell's five shares must sum to one before quantization; each
shard's global rows and local offsets must match the accepted native
index. Per-image mean and maximum shares are diagnostic summaries, not
photo labels. A certified exterior/uncertain/confound rule can later
consume these immutable continuous fields without recomputing the SAE.
The current role names are *historical evidence categories*, not
ground-truth exterior semantics: portraits and garage interiors can
score on landscape-consistent atoms, and outdoor underpasses can score
on tunnel-associated atoms. No role alone authorizes exclusion.

Use the repository's gated heavy-job queue for the full run. A battery
must check synthetic exhaustive-role sums, invalid rows, tiny coefficients,
source-shard identity, and deterministic resumption before production.
Report decoded and missing counts for all 2,028 shards; do not claim
completion from a partial shard count.
