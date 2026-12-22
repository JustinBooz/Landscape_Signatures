# Threshold-free region-atom ranking on the fixed part challenge

25 September 2026. This is a **post-hoc diagnostic** on the 18 previously
selected, directly labeled 8×8 photographs in
`v2/exterior_region_part_challenge_labels_20260924.json`. It fits no
classifier and chooses no cutoff. The script
`scripts/one_off/audit_exterior_atom_rank_within_photo.py` checks exact
labels against the stored region-evidence rows, runs a synthetic AUC
battery, and writes a hash-receipted result under
`graph_pipeline/outputs_v2_vitl_tunnel_filtered_20260924/exterior_region_atom_diagnostic/part_challenge/rank_audit/`.

There are 785 labeled exterior cells, 319 nuisance cells and 48 uncertain
cells across the 18 photographs. Only **seven** photographs contain both
exterior and nuisance cells after uncertain cells are excluded. They come
from Mapillary pano, pano CH and sequence, so this does not yet test mixed
images from the other five sources. AUC below asks whether a higher value
ranks an *exterior* cell above a nuisance cell. Per-photo AUC gives each
mixed photograph one value; its 95% interval resamples seven photographs,
not the correlated 8×8 cells. The interval is conditional on this selected
challenge and has no population-coverage interpretation.

| Stored region evidence | Pooled cell AUC | Mean within mixed photo AUC | Photo-bootstrap 95% |
|---|---:|---:|---:|
| Landscape-consistent atom mass share | 0.910 | **0.976** | 0.940–0.998 |
| Capture-consistent atom mass share | 0.201 | **0.002** | 0.000–0.005 |
| STL gain conditional on source, atom-weighted | 0.925 | **0.821** | 0.724–0.918 |
| Cross-source place-repeatability gap, atom-weighted | 0.819 | **0.929** | 0.870–0.981 |
| STL transfer mean, atom-weighted | 0.740 | 0.707 | 0.671–0.733 |
| Weak/uncertain atom mass share | 0.262 | **0.812** | 0.721–0.898 |
| Tunnel-associated atom mass share | 0.276 | 0.574 | 0.445–0.692 |

The near-zero capture AUC means **higher capture share ranks nuisance**
within these mixed photographs. The near-one landscape AUC means higher
landscape share ranks exterior. This contrast is much stronger than the
imported segmenter's class-name cue in the reviewed parked-car and road
counterexamples, but no direct comparison on matched part labels has yet
been run. Geographic atom evidence adds a useful, word-free signal:
place-repeatability gap ranks exterior in all seven mixed views, though
its magnitude and any threshold cannot establish what a particular cell
photographs. Coordinates and STL remain context, never a target label.

The weak/uncertain share illustrates why **global cutoffs are unsafe**:
pooled across photos it is inversely associated with exterior (AUC 0.262),
yet **within** these seven mixed photographs it rises with exterior (mean
AUC 0.812). This is a composition reversal, so an absolute national
threshold would conflate image/source mixture with part meaning. It also
warns against treating an under-supported atom tier as nuisance.

These results justify testing *within-image relative atom evidence* as
the primary part-ranking instrument, alongside the scene-atom and
cross-backbone context. They do not justify deleting cells. The decisive
next validation is an independently selected, source- and place-diverse
set of exact mixed photographs with direct cell-level E/C/U labels,
including buildings, roads, tunnel/vehicle interiors, weather and
apparatus. Predeclare the ranking metrics and preservation/error costs
before labeling; preserve ambiguous cells and test whether the ranking
holds across sources and photographic conditions. Only then choose an
operating rule and study its downstream axis/region sensitivity.
