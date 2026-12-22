# Region colour contract, 2026-09-29

The previous national and city categorical maps assign pseudo-random colours
to the integer labels at each K. Label integers change when the complete Ward
tree is cut differently; a repeated hue does not mean the same region, and a
changed hue does not mean the visual character changed. The maps must not be
read as if those colours carry stable semantics.

Use one fixed national colour frame for the replacement display. Fit a
three-coordinate PCA on all accepted adaptive place profiles in the first
256 exact direction scores, weighted by the same square-root eigenvalues used
in regionalization. For each support level and hierarchy cut, reconstruct
every region's mean direction profile from its stored z-scores, project it
through that frozen frame, and encode the coordinates in perceptual Oklab
with one shared gamut scale. A region's colour thus reflects its measured
visual profile, not its arbitrary label ID. Do not refit or change scale when
K, image support, city or map extent changes. Across cuts, a child may shift
colour only to the extent that its measured profile differs from its parent;
across support levels, changes are likewise data-driven. Exact lineage remains
the saved merge tree, not colour identity.

The three-dimensional colour view necessarily loses profile information.
Report distance-rank fidelity between the original weighted profile space
and Oklab, plus the variance represented by the first three coordinates.
Following the user's later 2026-09-29 ruling, draw no region borders on the
primary maps. The saved labels and complete hierarchy remain authoritative
where colours are close. Gray is unsupported, not another region. Aerial
imagery is for orientation only. A source-removal instability can change
interpretation even when the colours look similar; it remains a separate map.

The 15/10/5-km city frames are crops of the same fitted field, so their
colours must be bit-identical for the same source cell at the same support
and K. Rendering K/source ladders is a display operation; no partitions,
field estimates, image scores or photographs are refitted by this palette.
