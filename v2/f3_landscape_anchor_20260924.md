# Landscape-anchored three-family axes

24 September tunnel-filter amendment: the primary and landscape-only ViT-L
inputs below are now rebuilt with the 293 supported tunnel-associated atoms
excluded, as specified in `tunnel_atom_filter_amendment_20260924.md`.
The initial prepared arrays and partial directions predate this
amendment and are historical diagnostics only. The full regional reconstruction
and raw AIM/V-JEPA2 peers remain unchanged.

User instruction 24 September: compute F3 axes on landscape-filtered atoms.
Implement a new three-family frame with the available atom-filtered ViT-L
reconstruction replacing the original DINO-7B scene input. AIM and V-JEPA2 remain
their original scene embeddings: no validated equivalent atom-filtered peer
reconstructions currently exist. Call this F3-L (filtered DINO anchor), never claim
that all three inputs are filtered. Shared capture information can still survive.

Primary arm: capture/mixed/tunnel-atom-removed ViT-L (30,291 retained atoms).
Controls: full regional reconstruction and corrected landscape-tier-only
reconstruction (5,904 retained atoms). The full reconstruction control distinguishes
filtering effects from switching DINO backbone, alignment head and pooling. Original
F3 is a historical comparison, not this intervention's unfiltered control.

Reuse the registered million-row discovery selector, confident UID alignment to both
peers, and one common eligible set across all three reconstruction arms. Exclude
zero/nonfinite views, record counts and selected UIDs. Verify reconstruction attestation
and original shape contracts. Prepared arrays carry hashes, input size/mtime identities,
and source-code hashes; refusal on stale products. New output generation only.

Reuse the certified s32 discovery unchanged: whitening ranks 128/256/512, 100
deflated whole-block permutations, 5-km spatial blocks, seed 20260824, max-k 128,
existing stability and pairwise-correlation diagnostics. Use the existing certified
s38 strict-fp32 GPU null on the second GPU, verifying all certificate source hashes;
the existing CPU covariance/whitening route remains unchanged. Report the entire K curve
and any ceiling, not a claim of semantic purity. Fit primary then full control then
landscape-tier control, checkpoint each finished arm. Heavy stages enter the memory
gate. Corpus scoring, corrected caption characterization, photographic review and
geographic analysis follow the resulting axes; a successful numerical fit is not
completion of landscape interpretation.

Input audit before fitting: independently match every selected UID against all three
source manifests; verify 257 evenly spread gathered rows per representation exactly.
The audit receipt pins the prepared inputs and auditor source. The fit uses a 70 GiB
available-memory gate: 1M × (1024+4096+1664) fp32 views are 25.3 GiB, the simultaneous
80% fit copies add 20.2 GiB, whitened views add approximately 4.6 GiB, and covariance,
chunk workspaces, scores and overhead use the remaining margin. File-backed gathered
arrays are reclaimable. The ongoing geometry retains its own allocation; no jobs are
restarted merely because a gate is waiting.
