"""Recurring relational patterns with a remainder (contract §6), experiment-1 form: a sparse non-negative dictionary fitted
on TRAINING rows over (a) the measured relational summary of each scene and (b) the learned image latent, with provider /
missingness variables regressed out first. Expression vectors sum to <= 1 with an explicit remainder; the residual of a
scene is its summary minus the dictionary reconstruction. A composition-only dictionary of the same K is the baseline for
the recurrence test. Prevalence is a count with support, never a valuation.
"""
import numpy as np
from sklearn.decomposition import NMF
from sklearn.linear_model import Ridge
ROLES = ('landscape', 'mixed', 'capture', 'weak', 'tunnel'); RANGES = ('immediate', 'surrounding', 'distant', 'unknown')


def relational_summary(T, cache, layer_index=1, range_centres=(2.0, 30.0)):
    """Per image: role mass by range (5 x 4, from the part masses of the nodes table is not in the cache; here the cell-level
    proxy: E-cell count share by range x normal class (4 x 5)), pair relation strengths by range pair (touch / nearer / occlusion
    / attention: 4 x 10), and the band shares. Purely measured quantities; no latent."""
    import torch
    from model import range_weights
    n = len(T['global_index']); rw = range_weights(torch.from_numpy(T['logd']), range_centres).numpy(); e = T['e_cell']
    S = []
    for i in range(n):
        cells = np.flatnonzero(e[i]); w = rw[i, cells]; nc = T['normal'][i, cells]
        rn = np.zeros((4, 5))
        for c, k in zip(range(len(cells)), nc): rn[:, k] += w[c]
        rn /= max(len(cells), 1)
        # part-level range assignment: mean range weight of the part's cells
        parts = T['part_labels'][i, cells]; pr = np.zeros((8, 4)); cnt = np.zeros(8)
        for c, p in zip(range(len(cells)), parts):
            if p >= 0: pr[p] += w[c]; cnt[p] += 1
        pr = pr / np.maximum(cnt[:, None], 1); rel = np.zeros((4, 4, 4))
        for k, (a, b) in enumerate(zip(T['pair_a'][i], T['pair_b'][i])):
            if a > b: continue
            wa, wb = pr[a], pr[b]; outer = np.outer(wa, wb) + np.outer(wb, wa)
            if T['rel_touch'][i, k] == 1: rel[0] += outer
            if T['rel_depth'][i, k] in (0, 1): rel[1] += outer
            if T['rel_occl'][i, k] in (0, 1): rel[2] += outer
            att = T['pair_attention'][i, k]
            if np.isfinite(att): rel[3] += att * outer
        iu = np.triu_indices(4); S.append(np.concatenate([rn.ravel(), np.stack([r[iu] for r in rel]).ravel(), T['band_shares'][i]]))
    return np.asarray(S, np.float32)


def nuisance_matrix(cache):
    from dataset import PROVIDERS
    src = np.asarray(cache['source'], dtype=object); X = np.stack([(src == s).astype(float) for s in PROVIDERS], 1)   # fixed columns: comparable across cities
    miss = np.stack([1 - np.isfinite(cache['logd']).mean(1), (cache['normal_class'] == 4).mean(1), (cache['horizon'] == 3).mean(1), cache['camera'][:, 0]], 1)
    return np.hstack([X, miss]).astype(np.float32)


class PatternDictionary:
    def __init__(self, K, seed=0, max_iter=500):
        self.K = K; self.seed = seed; self.max_iter = max_iter
    def fit(self, S_train, Z_train=None):
        self.reg = None
        if Z_train is not None: self.reg = Ridge(alpha=1.0).fit(Z_train, S_train)
        R = S_train - (self.reg.predict(Z_train) if self.reg is not None else 0.0); self.offset = R.min(0); R = R - self.offset
        k = int(min(self.K, min(R.shape) - 1)); self.K_used = max(k, 1)                     # a dictionary can have at most min(n_samples, n_features) - 1 patterns
        self.nmf = NMF(n_components=self.K_used, init='nndsvda' if self.K_used <= min(R.shape) else 'random', max_iter=self.max_iter, random_state=self.seed, alpha_W=0.01, l1_ratio=1.0).fit(R)
        self.scale = R.max(0) + 1e-6; return self
    def transform(self, S, Z=None):
        R = S - (self.reg.predict(Z) if self.reg is not None and Z is not None else 0.0) - self.offset; W = self.nmf.transform(np.clip(R, 0, None))
        recon = W @ self.nmf.components_; resid = R - recon; expr = W / (W.sum(1, keepdims=True) + 1e-9); remainder = np.linalg.norm(resid, axis=1) / (np.linalg.norm(R, axis=1) + 1e-9)
        return dict(expression=expr, weights=W, remainder=remainder, residual=resid, reconstruction_r2=1 - ((resid ** 2).sum() / ((R - R.mean(0)) ** 2).sum()))
    def usage(self, W):
        u = W.sum(0); return u / u.sum()
