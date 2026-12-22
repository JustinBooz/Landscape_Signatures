"""Three distinct perturbation tests (registration §3 Q4) on the outer test: arrangement reassignment (positions + geometry
permuted among a scene's own cells), content replacement (another scene's content at the same cell indices, geometry and
positions kept), geometry replacement (another scene's positions + geometry, content kept). Distances over the inter-scene
median, per image, for the paired bootstrap against the untrained encoder and the content + nuisance model."""
import numpy as np
from .train2 import encode_all


def inter_scene_median(Z, max_n=1000, seed=0):
    from scipy.spatial.distance import pdist
    n = len(Z); sel = np.random.default_rng(seed).choice(n, min(n, max_n), replace=False) if n > max_n else np.arange(n)
    return float(np.median(pdist(Z[sel].astype(np.float64))))


def partners(idx, seed=0):
    """A derangement of idx (every scene gets a different partner scene from the same test set)."""
    rng = np.random.default_rng(seed); p = rng.permutation(len(idx))
    fixed = np.flatnonzero(p == np.arange(len(idx)))
    for f in fixed: j = (f + 1) % len(idx); p[f], p[j] = p[j], p[f]
    return idx[p]


def perturbation_distances(model, T, idx, vocab, device, seed=0):
    base = encode_all(model, T, idx, vocab, device)['image']; med = inter_scene_median(base, seed=seed); part = partners(idx, seed)
    out = dict(inter_scene_median=med, n=int(len(idx)))
    arr = encode_all(model, T, idx, vocab, device, scramble='within_image')['image']
    con = encode_all(model, T, idx, vocab, device, replace=dict(kind='content', partner=part))['image']
    geo = encode_all(model, T, idx, vocab, device, replace=dict(kind='geometry', partner=part))['image']
    for name, alt in (('arrangement_reassignment', arr), ('content_replacement', con), ('geometry_replacement', geo)):
        d = np.linalg.norm(base - alt, axis=1) / max(med, 1e-9); out[name] = d
    out['partner_distance'] = np.linalg.norm(base - base[np.searchsorted(idx, part)], axis=1) / max(med, 1e-9)   # distance to the partner scene itself, for scale
    return out
