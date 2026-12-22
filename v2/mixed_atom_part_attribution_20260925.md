# Exact-part attribution of the mixed-atom sensitivity panel

Registered 25 September 2026 before running the attribution. The input
is the fixed 192-photo, eight-source landscape-role-extremes panel and
the already completed exact-intact mixed-atom restoration pilot. This
diagnostic asks *which* restored mixed atoms contribute within each
photograph and *where* their 8×8 region responses occur. It is not a
semantic classifier or a corpus mask.

Join each original global row and UID to its original ViT-L region-code
shard, requiring the shard global-index vector to match. Sum positive
region-code responses for each of the 458 restored mixed atoms across
the 64 cells and divide by 64 to reproduce the existing pooled mean.
Verify every selected photo's restored coefficient-mass share against
the earlier decoder-only pilot. Keep a long table of every positive
restored atom contribution in each photo, including total mass, share
of the photo's restored mass, bottom-row and bottom-two-row response
shares, nonzero cell count and source. Keep an atom summary with the
number of panel photos/sources, total response and top exact photos.

No bottom-position cutoff, source association, DINO.txt term or caption
becomes an exclusion rule. Use the attribution to nominate exact
photographs and cells for visual review, particularly both exterior
road/paving and vehicle apparatus. The 192 panel is extreme-selected,
so its atom frequencies are not national rates. Battery-check a tiny
CSR fixture, assert exact identities and the old pooled-share oracle,
and bind outputs to input hashes.
