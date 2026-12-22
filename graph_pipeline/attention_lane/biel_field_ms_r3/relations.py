"""Photograph-grounded relation profiles (review F5): a fixed-length summary of the directed relations between a photograph's content-bearing
parts, built only from cached teacher evidence (the cache's `relations` labels per part pair, `pair_a` / `pair_b` part indices and
`part_geometry` centroids / extents). A location cannot fix one future photograph's relations, but it can condition the DISTRIBUTION of
arrangement, depth-order, occlusion and contact configurations; the profile makes that distribution scoreable for every law (neighbour field,
atom field, empirical references, blind), with the same controls (reassigned coordinates, other campaigns).

Profile (42 dims): for each relation type (depth order 3 classes, occlusion 4, touch 2) the class distribution over the pairs where it is
supported (9), the same split by the pair's vertical arrangement (part a above b / level / below, |delta centroid row| <= 0.1 = level; 27),
the supported share per type (3) and the arrangement shares among pairs with any supported relation (3). Unsupported relations (-1) are not
treated as a class. Labels are teacher estimates (from estimated depth and segmentation), not surveyed ground truth."""
import numpy as np

TYPES = (('depth_order', 3), ('occlusion', 4), ('touch', 2))
DIM = 9 + 27 + 3 + 3


def relation_profiles(relations, pair_a, pair_b, part_geometry, level=0.1, chunk=65536):
    """relations (n, P, 3) int8 labels (-1 unsupported), pair_a / pair_b (n, P) part indices, part_geometry (n, 8, 3) (row, col, share) ->
    (n, 42) float32 profiles."""
    n = len(relations); out = np.zeros((n, DIM), np.float32)
    for s in range(0, n, chunk):
        rel = np.asarray(relations[s:s + chunk], np.int16); pa = np.asarray(pair_a[s:s + chunk], np.int64).clip(0, 7); pb = np.asarray(pair_b[s:s + chunk], np.int64).clip(0, 7); geo = np.asarray(part_geometry[s:s + chunk], np.float32)
        r = np.arange(len(rel))[:, None]; drow = geo[r, pa, 0] - geo[r, pb, 0]; cat = np.where(drow < -level, 0, np.where(drow > level, 2, 1))   # 0 a above b, 1 level, 2 a below b
        any_sup = (rel >= 0).any(-1); o = out[s:s + chunk]; col = 0
        for t, (name, k) in enumerate(TYPES):
            lab = rel[..., t]; sup = lab >= 0; nsup = sup.sum(1)
            for c in range(k): o[:, col + c] = ((lab == c) & sup).sum(1) / np.maximum(nsup, 1)
            o[:, 36 + t] = nsup / lab.shape[1]; col += k
        col = 9
        for g in range(3):
            for t, (name, k) in enumerate(TYPES):
                lab = rel[..., t]; sup = (lab >= 0) & (cat == g); nsup = sup.sum(1)
                for c in range(k): o[:, col + c] = ((lab == c) & sup).sum(1) / np.maximum(nsup, 1)
                col += k
        for g in range(3): o[:, 39 + g] = ((cat == g) & any_sup).sum(1) / np.maximum(any_sup.sum(1), 1)
    return out
