# Exterior mask v1: provisional operational pass

The frozen primary rule passed the prospective 80-photograph, eight-source,
score-blind review. All outdoor built/natural content qualified; ambiguous
boundary cells were U. The rule and tolerances were frozen before reading
these images. One reader supplied 4,813 E, 252 C and 55 U judgments.

| Metric | Estimate | Photo-bootstrap 95% interval | Preset target |
|---|---:|---:|---:|
| Exterior cells retained | 91.77% | 89.03–94.28% | ≥80% |
| Confound cells removed | 84.52% | 62.26–100% | ≥75% |
| Confounds among retained known cells | 0.88% | 0–2.70% | ≤10% |

The point-estimate pass is **provisional**: the confound-removal interval
crosses its bound. This source-balanced panel does not estimate national
contamination prevalence. There were only two wholly interior photographs.
The garage was rejected; the indoor cake display retained 39 cells. All
124 C cells in mixed photographs were excluded. Exterior retention on
mixed photographs was 86.90%. This supports proceeding with an imperfect
operational control, not declaring every retained photograph exterior.
The hash draw produced 79 distinct shards (two pano photographs share a
shard, separated by >1,000 original indices).

The relaxed rule failed the confound-removal target (67.86%); strict failed
exterior retention (76.92%). Neither replaces the registered primary.
Earlier development panels, including night-road inversions and high-L
interiors, remain regression challenges; this new average does not erase
them. Earlier third-panel flower labels also conflict with the user's broad
exterior definition and are not silently relabeled or counted as a fresh test.

Corpus application: 16,576,564 rows; 848,227,049 E cells; 66,046,101 C;
141,488,130 U; 5,138,816 invalid. 15,902,406 photographs have ≥8 E cells;
3,280,284 have all 64 cells retained. Eligibility is operational, not a
semantic guarantee. Regional tokens can still carry contextual information
from other image parts; pooling is not equivalent to re-encoding a masked image.

Provenance: `graph_pipeline/outputs_v2_vitl_exterior_mask_v1_20260925/complete.json`,
`validation/cell_labels/complete.json`, and `validation/mask_validation.json`.
Exact original archive-member and photo hashes are in `validation/photo_receipts/`.
The mask generation SHA256 is
`33f9a4a6ecf505135acc8c674831a18b62a04d13f5f014f68cef161246f9c242`.
The downstream adapter verifies this receipt against both validation and
reconstruction before compacting any rows.

Development regressions (preserved labels, not independent tests):

| Panel | Photos | E retained | C removed | Retained known C |
|---|---:|---:|---:|---:|
| First | 96 | 87.67% | 82.82% | 5.77% |
| Second | 96 | 86.41% | 90.74% | 1.85% |
| Third | 80 | 89.74% | 76.39% | 6.12% |
| Fourth | 80 | 81.39% | 91.67% | 3.12% |

These use effective retained support after the eight-cell image rule.
Photo-level residuals: `validation/development_regressions/photos.parquet`.
The illustrated prospective review is `validation/index.html`.
