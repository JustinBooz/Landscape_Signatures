# Exterior-region part challenge (2026-09-24)

This is a **validation challenge**, not a supervised training set or a
population sample. It uses 18 already frozen canonical photographs from the
128-image source-diverse reference (`reference.parquet`): clear exteriors,
mixed vehicle views, a tunnel, a garage, a portrait and an advertisement.
The photographs were inspected before hand annotation. Selection therefore
cannot establish prevalence or unbiased generalization. Their original
8×8 ViT-L codes and exact image UIDs were fixed independently of this review.

An auditable per-cell record uses E = visible exterior environment,
C = interior/capture/non-environmental content, U = boundary or uncertain.
Built exteriors, roads, vehicles seen **outside**, agriculture, sky and
weather over exterior scenes are E. Capture vehicle body, dashboard,
windshield equipment, tunnel/garage interiors, and isolated portrait or
product photographs without exterior context are C. Mixed or partly
occluded cells are U. These human judgments are **held-out checks only**;
no classifier is fitted and no coefficient is learned from them.

Fixed candidate rule, declared before reviewing its scores: suppress a
cell if tunnel-associated code share ≥ 0.20 or capture-consistent share
≥ 0.25. Retain only when both shares are < 0.05 and the region's
atom-weighted STL gain given source is ≥ 0.03. Otherwise mark uncertain.
These thresholds are deliberately conservative pilot values, not a final
operating point. Report exterior-retention, confound-suppression and
uncertain rates by photo and source with **photo-level** uncertainty.
Any failure on a clear image class invalidates this rule as the corpus mask.
Do not re-tune it on these 18 photographs; design an independently frozen
next candidate and separate held-out validation instead.
