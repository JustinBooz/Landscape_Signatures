# Independent all-source cell challenge for relative region-atom evidence

Registered 25 September 2026 after the retrospective 18-photo
within-image ranking diagnostic, **before selecting or viewing the new
photographs**. This challenge tests whether the atom evidence identifies
visible exterior parts within new photographs; it does not train a
classifier or permit geodata, captions or source to label a cell.

## Selection and reading

Scan the complete, exact-row 2,028-shard part index. Within each of the
eight capture sources, select eight decodable, 64-region photographs
with any existing capture/tunnel evidence bit and four with zero bits.
These bits are only a challenge stratum; they are not a ground-truth
mask. Select the smallest independently salted hash keys, subject to
distinct code shards **within each bit stratum** and separation by at
least 1,000 global rows within source, with no selected row within ten global rows of a
previously reviewed row. Exclude all prior direct-review panels, including the
128-image reference, tunnel challenge, region-context, mixed-atom,
two national apparatus panels, provisional F3 intact audit, review-queue
validation and F3 pole cards. This within-stratum shard wording was
clarified after the first selector failed, before it emitted a selection
or any new photo/score was read: Mapillary pano has only ten code shards
and cannot provide twelve photos from twelve distinct shards across
both strata. If a stratum cannot yield its quota,
stop and report the deficit rather than quietly changing the rule.
Freeze all **96 rows** and their exact UID, source, shard, bit stratum,
archived-original hash and deterministic card before any new image
reading or region-score join. This is a stratified challenge, not a
population-prevalence sample.

Render amendment before photographic review: the initial source contact
sheets were ordered by bit stratum, which could indirectly reveal the
challenge condition. Do not use those for labeling. Render separate
`blind_sheets/` from the frozen 96 images sorted **only by salted hash**
within source, with no bit or atom overlay. The numbered single-image
grids likewise carry no stratum. Preserve both renderer receipts; this
change affects presentation only and does not reselect any row.
The selector was rerun solely to reconcile the amended specification
receipt; it asserted equality to the already frozen table and verified
the **same selected parquet SHA-256**
`20b38ac07ddec6a81c1a7780669e762e0464147ab6db6bdec983e01df77d59cc`.

Directly label each 8×8 cell `E` (visible exterior, including buildings,
roads, infrastructure, farms and nature), `C` (enclosed interior,
camera/vehicle apparatus or non-environmental subject), or `U`
(mixed/uncertain boundary). Weather, snow, darkness and sky over a
legible exterior are appearance annotations, not automatic `C`.
Record one visual reason per photograph and explicit uncertainty on
boundary cells. Review the original photograph and numbered grid
without atom scores, captions, place labels or model class overlays.
The old bit stratum may be shown only after labels are frozen.

## Locked evaluation

On photographs containing both E and C, compute per-photo rank AUC
for the already available landscape-consistent and capture-consistent
atom mass shares, atom-weighted STL gain conditional on source,
cross-source place-repeatability gap and source gain conditional on
STL. Higher landscape, STL and repeatability scores predict E;
higher capture and source-gain scores predict C. Report all raw AUCs,
source-specific values, equal-photo means and a 10,000-draw
photo-cluster bootstrap interval; do not pool adjacent cells as
independent validation units. Report E/C/U counts and false exterior
deletion/retained nuisance at any proposed threshold by source and
photograph. The retrospective 18-photo challenge remains development
evidence and is not added to this holdout. If fewer than three mixed
photographs appear in any source, that source remains unvalidated;
do not silently merge sources to claim transfer.

Ranking is useful for the next mask-generation design only if the
held-out equal-photo mean AUC is at least 0.80 for landscape mass and
at most 0.20 for capture mass, with source-specific failures disclosed.
These are **ranking** criteria, not a binary cell-mask certificate.
The eventual suppression rule must separately demonstrate preservation
of E cells and removal of C cells on exact photographs, handle U cells
explicitly, and leave downstream axes/regions stable under reasonable
mask-boundary perturbations. Source, STL and coordinates cannot supply
the visual verdict by themselves.
