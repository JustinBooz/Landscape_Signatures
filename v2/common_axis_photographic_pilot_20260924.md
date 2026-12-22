# Common-axis photographic comparison pilot

After inspecting the common-caption diagnostic, explicitly select F3 stored columns
0 and 20 and capture-removed ViT-L scored in full-reconstruction columns 11 and 15.
This is outcome-informed qualitative follow-up, not representative axis selection.
F3 includes an apparent capture/visibility contrast and a rock/building contrast;
ViT-L supplies building and forest-associated directions. These are provisional
literal-term associations, not validated names or evidence that F3 is superior.

For each direction use identical budgets: four held-out extreme images at each pole,
four ordinary pole images each side, four middle images. Fit unweighted quantile
boundaries on folds 0/1; select images only from folds 2/3. Ordinary poles are
10–35th and 65–90th percentiles; middle is 45–55th. Extremes are ranked scores
beyond the training 10th/90th percentiles. Break ties by UID. Ordinary/middle
selection uses fixed SHA256 UID order, round-robin across sources; prefer distinct
adaptive cells within each bucket, with an explicitly recorded fallback if required.
Capture identities are unknown in this panel; distinct places are not a substitute
for distinct physical acquisitions. Selection is illustrative, not prevalence.

Freeze selected UIDs before decoding. Resolve each through the canonical archive
manifest and render square518 crops. Save archive/member identity and raw-byte hash;
compare cache bytes if available. Missing images cause failure, not substitutions.
Historical token reproduction is not established by current archive decoding.
Hash inputs and selection; per-image receipts allow unchanged selections to resume.
Keep all four directions and failed examples visible; no classifier is trained.
