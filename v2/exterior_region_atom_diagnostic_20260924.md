# Exterior region-atom diagnostic (2026-09-24)

The target is the **visible exterior environment**, including buildings, roads,
infrastructure, agriculture and nature. Interior surfaces of vehicles, tunnels
and buildings, and camera apparatus, are potential confounds. An exterior view
through a window remains eligible. Weather and season are appearance variables,
not automatic exclusions. The primary unit is a ViT-L 8×8 region; wholly
exterior photographs should pass intact and mixed photographs should retain
their exterior parts. A scene-level selector is only a diagnostic.

This first diagnostic freezes two existing, disjointly selected photographic
panels: the 128-image multi-source reference assembled before any region labels
were entered and the 75-image structural tunnel challenge. The tunnel challenge
was caption-nominated and must never estimate population prevalence. The
existing direct visual categories for its 75 photographs serve only as an
independent *image-level* check. No supervised classifier is fitted. The prior
atom roles are measured evidence, not ground-truth cell classes; the 293
tunnel-associated atoms are a conservative negative cue, not a cell mask.

For each valid region, measure the positive SAE-code mass share from the five
exhaustive corrected-role groups: landscape-consistent, capture-consistent,
mixed, tunnel-associated and weak/uncertain. Persist exact image UID, original
global row and region index; verify the archived global-index identity. Analyze
distributions by source and image-level tunnel challenge category, and identify
photos with both high and low tunnel-region shares. Any threshold or full-corpus
mask requires a separate preregistered photo-part validation with held-out
sources, exterior built scenes, vehicle/window mixtures, and an uncertain state.
No numerical result from this diagnostic alone certifies exterior segmentation.

Amendment before the next exploratory pass (21:56): attach four already
computed word-free atom fields as **descriptive weighted means** per valid
region: STL gain conditional on source, source gain conditional on STL,
omitted-source STL transfer, and cross-source place-repeatability gap averaged
over its three folds. Positive SAE coefficient is the weight. These fields
must not be turned into an atom admission rule here: STL labels describe
place context, not necessarily what the lens sees, and geographic agreement
can arise from capture routes or season. The pass tests their distributions
against the independent photo challenge without tuning a threshold.
