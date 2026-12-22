# Prospective transfer of an apparatus-component × region-atom gate

Registered 25 September 2026 after review of two apparatus-cue panels and
before selection or inspection of this third holdout. In those two panels,
the only clear false removal was an exterior parked car (Mapillary sequence
9613478): the bottom-connected vehicle component had zero ViT-L region-atom
1109 response on its nominated cells. All 19 visually apparatus-bearing
photos with nominated cells had a positive 1109 coefficient there, including
small pano and helmet examples. This is a post-hoc discovery, not validation.
Atom 1109 also fires on valid exterior road in other photos, so it is **not**
a nuisance label by itself. The joint rule is only a candidate for a narrow
camera-foreground supplement.

Freeze another 96 decodable original rows by seeded SplitMix64 hash over
all 2,028 native ViT-L code shards, twelve per capture source. Seed
`2026092502`; exclude every prior photographic selection used to develop
or review the bottom-connected cue, including the first nationally
distributed 96-photo panel, the earlier source-balanced 96-photo panel,
47-photo atom challenge, 192-photo role panel and 4,096-photo context pool.
No atom coefficient, class map, caption, geodata or image content affects
selection. Resolve exact original UIDs and archive bytes before scoring.

Use the unchanged pinned Mapillary Vistas class map and unchanged component
rule: an 8-connected Car/Car Mount/Ego Vehicle component touches ≥40% of
the bottom edge, covers ≥2% of the photo, and nominates a cell at ≥50%
component coverage (20–50% uncertain). The prospective *joint* candidate
accepts nominated cells only when atom 1109 has **strictly positive** stored
SAE coefficient in at least one nominated cell of that photo. This rule
does not retune coefficient scale by source, use captions, or consult old
capture/tunnel bits. Record old component-only and new joint nominations,
source strata, all original photo hashes, atom contribution on nominated
cells and false exterior removal/missed apparatus in direct review.

The review must specifically inspect exterior vehicles that touch the image
bottom, unusual cameras/helmets, road-only atom 1109, tunnels and snow.
No same-photo result or all-zero error count certifies the full corpus.
Even if the joint gate transfers, it can supplement only this narrow
apparatus mechanism; interiors, glare, weather and other confounds require
their own evidence. A corpus mask requires independent source/place and
conclusion-stability checks beyond this 96-photo panel.

## Selection repair before model scoring or photographic review

The first attempt used the earlier selector's additive SplitMix64 seed,
incremented by one. It selected 96 different rows but each was adjacent
to a row in the previous national holdout. This is a correlated draw,
not the intended independent transfer test. Its selection and exact
photos under `apparatus_atom_gate_transfer/` are **voided** before any
class-map scoring or photograph review; they must not enter validation.
The corrected draw uses a SHA-256-derived 64-bit salt mixed with each
global row by XOR before SplitMix64, under the fixed string
`apparatus-atom-gate-transfer-20260925-independent-v2`. It also excludes
the voided first-attempt rows and checks both exact overlap and rows
within ±10 of either prior nationally distributed draw. If that
adjacency check detects concentration beyond chance, selection stops.
All other source balance, exclusions, and the prospective candidate
rule above remain unchanged. The corrected outputs live under
`apparatus_atom_gate_transfer_independent/`.
