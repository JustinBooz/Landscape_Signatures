# Cross-backbone scene-context probe (2026-09-24)

The coarse 7B scene-SAE grouping did not separate the outdoor underpass
from tunnel and garage cells sharing ViT-L region context 31. Test the
independent full-image AIM-7B and V-JEPA2 embeddings on the same frozen
110/18-photo split, and assign the separate 75 tunnel challenge. Read
exact global rows after checking image identity across all three native
manifests. Normalize each backbone vector to unit length.

Predeclare three unsupervised scene views: AIM only, V-JEPA only, and
equal-weight concatenated DINOv3-7B/AIM/V-JEPA. Fit PCA-32 and K-means-8
(seed 20260924, ten starts) on the same 110 unlabeled photos for each
view; assign the 18 part-reviewed and 75 tunnel images afterward. Report
the scene-cluster contingency of ambiguous ViT-L region context 31,
without choosing a favorite view or labeling a cluster as exterior.
Captions, STL, geodata and human labels are not fit inputs. The sample is
too small for a national semantic screen; the result is a bounded
identifiability check, not a new mask.
