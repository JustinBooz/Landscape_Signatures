# Bounded image-part explanation in the national review workbench

2026-10-13 implementation amendment, written before viewing this new explanation.
The fixed panel, selection rules and original registration remain unchanged.
This adds a requested-pair explanation to the workbench; it replaces the initial
version's absence of contribution maps, not any retrieval result or mask rule.

For an already selected query/match, let d be their raw released score difference
divided by its norm. Project exact frozen-model scores onto d. With z=(theta-mean)@V,
the direction in unrotated model coordinates is V@d. The existing certified
token_contributions function solves the observed footprint and decomposes this
linear projection into retained-cell contributions plus a separate centering
offset. Supported views have equal capture weight. Query projection minus match
projection reconstructs the pair's full distance, up to the released float16
per-view score storage and float32 capture averaging errors; compute and show
that bound and the actual discrepancy. Refuse material disagreement.

Recover at most two captures/eight supported views from the original sparse
archive, CPU only. No national pass, new fit, token extraction, cell deletion,
occlusion test, semantic label or changed neighbour ranking. Zero-distance pairs
have no separation direction and return that explicit state. Masked cells are
unavailable, never scored as zero evidence.

Show both captures' original 8x8 model-crop grids on one signed colour scale,
with view identities and weights. Keep the full-context photographs separate:
the precise model-crop-to-display-pixel transform is not established here. These
values explain the model's measured separation with support held fixed; they
are not causal importance or proof of a visible landscape element. Cache each
pair with model/state/axes/archive/code identities and provide its JSON evidence.

Validate the per-view additive identity against a separate direct view solve,
capture aggregation, frozen profile agreement and masked-cell/count identities.
Measure selected-pair latency and memory before exposing the control. The user
can choose when to pay this bounded local inference cost; ordinary search does
not load the large model state.
