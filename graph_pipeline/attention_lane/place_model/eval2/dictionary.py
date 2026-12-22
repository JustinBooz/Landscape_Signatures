"""Certified pattern fitting (registration §3 Q6): fitters are compared on known-rank synthetic inputs before any real
dictionary is read; scaling and penalties are chosen on inner validation; the residual is kept. Fitters: NMF (non-negative
domains), PCA (signed), sparse signed dictionary learning."""
import numpy as np
from sklearn.decomposition import NMF, PCA, DictionaryLearning
from scipy.optimize import linear_sum_assignment


def _r2(X, R):
    return float(1 - ((X - R) ** 2).sum() / ((X - X.mean(0)) ** 2).sum())


class Fitter:
    """kind: 'nmf' | 'pca' | 'sparse'. fit(Xtr, Xva) chooses the penalty on inner validation; transform returns weights,
    reconstruction, residual and the held-out R²."""
    def __init__(self, kind, K, seed=0, alphas=(0.0, 1e-4, 1e-3, 1e-2)):
        self.kind, self.K, self.seed, self.alphas = kind, K, seed, alphas
    def _scale(self, Xtr):
        if self.kind == 'nmf': self.mu = np.zeros(Xtr.shape[1]); self.sd = Xtr.max(0) + 1e-9      # non-negative: column max scaling, no centring
        else: self.mu = Xtr.mean(0); self.sd = Xtr.std(0) + 1e-9
    def _prep(self, X): return (X - self.mu) / self.sd
    def fit(self, Xtr, Xva=None):
        self._scale(Xtr); A = self._prep(Xtr); k = int(min(self.K, min(A.shape) - 1)); self.K_used = max(k, 1); best = None
        for alpha in (self.alphas if self.kind != 'pca' else (0.0,)):
            if self.kind == 'nmf': m = NMF(n_components=self.K_used, init='nndsvda', max_iter=600, random_state=self.seed, alpha_W=alpha, alpha_H=alpha, l1_ratio=0.5).fit(np.clip(A, 0, None))
            elif self.kind == 'pca': m = PCA(n_components=self.K_used, random_state=self.seed).fit(A)
            else: m = DictionaryLearning(n_components=self.K_used, alpha=max(alpha, 1e-3) * 100, max_iter=60, random_state=self.seed, transform_algorithm='lasso_cd', transform_alpha=max(alpha, 1e-3) * 100, transform_max_iter=200).fit(A[:20000])
            score = self._score(m, Xva if Xva is not None else Xtr)
            if best is None or score > best[0]: best = (score, alpha, m)
        self.model, self.alpha, self.inner_val_r2 = best[2], best[1], best[0]; return self
    def _recon(self, m, X):
        A = self._prep(X)
        if self.kind == 'nmf': W = m.transform(np.clip(A, 0, None)); R = W @ m.components_
        elif self.kind == 'pca': W = m.transform(A); R = m.inverse_transform(W)
        else: W = m.transform(A); R = W @ m.components_
        return A, W, R
    def _score(self, m, X): A, W, R = self._recon(m, X); return _r2(A, R)
    def transform(self, X):
        A, W, R = self._recon(self.model, X); resid = A - R
        return dict(weights=W, reconstruction=R * self.sd + self.mu, residual=resid * self.sd, r2=_r2(A, R), usage=(np.abs(W).sum(0) / max(np.abs(W).sum(), 1e-9)).tolist())
    def components(self): return np.asarray(self.model.components_)


def match_components(C1, C2):
    """Hungarian matching of two component sets on absolute cosine; returns the mean matched cosine."""
    a = C1 / (np.linalg.norm(C1, axis=1, keepdims=True) + 1e-9); b = C2 / (np.linalg.norm(C2, axis=1, keepdims=True) + 1e-9); S = np.abs(a @ b.T)
    r, c = linear_sum_assignment(-S); return float(S[r, c].mean())


def stability(fitter_kind, K, X_half1, X_half2, seed=0, n_null=20):
    """Pattern stability across two independent training halves: matched cosine of the components, against a null of random
    orthonormal component sets of the same shape."""
    f1 = Fitter(fitter_kind, K, seed).fit(X_half1); f2 = Fitter(fitter_kind, K, seed + 1).fit(X_half2); obs = match_components(f1.components(), f2.components())
    rng = np.random.default_rng(seed); d = X_half1.shape[1]; null = []
    for _ in range(n_null):
        Q1, _ = np.linalg.qr(rng.normal(size=(d, f1.K_used))); Q2, _ = np.linalg.qr(rng.normal(size=(d, f2.K_used))); null.append(match_components(Q1.T, Q2.T))
    return dict(matched_cosine=obs, null_mean=float(np.mean(null)), null_max=float(np.max(null)), K_used=[f1.K_used, f2.K_used])


def certify(seed=0, n=512, d=64, rank=4, noise=0.02):
    """Known-rank recovery: non-negative shares of rank 4 at scales 1 and 100 (NMF must recover them, R² >= 0.9), a signed
    rank-4 matrix with noise (PCA and sparse must recover it). Returns the table and a pass flag."""
    rng = np.random.default_rng(seed); out = {}
    W = rng.gamma(1, 1, (n, rank)); H = rng.gamma(1, 1, (rank, d)); X = W @ H; X /= X.sum(1, keepdims=True)
    for scale in (1.0, 100.0):
        Xs = X * scale; f = Fitter('nmf', rank, seed).fit(Xs[:384], Xs[384:448]); r = f.transform(Xs[448:]); out[f'nmf_shares_scale{int(scale)}'] = dict(heldout_r2=r['r2'], nonzero_weights=int(np.count_nonzero(r['weights'])), alpha=f.alpha)
    Zs = rng.normal(size=(n, rank)) @ rng.normal(size=(rank, d)) + noise * rng.normal(size=(n, d))
    for kind in ('pca', 'sparse'):
        f = Fitter(kind, rank, seed).fit(Zs[:384], Zs[384:448]); r = f.transform(Zs[448:]); out[f'{kind}_signed'] = dict(heldout_r2=r['r2'], alpha=f.alpha)
    out['pass'] = bool(all(v['heldout_r2'] >= 0.9 for k, v in out.items() if k != 'pass'))
    return out


def retention_curve(kind, Ks, Ztr, Zva, Zte, seed=0):
    """Reconstruction R² of the code at each K on the outer test, with the penalty chosen on inner validation; the residual is
    returned per K for its own retention probes."""
    curve = {}; residuals = {}
    for K in Ks:
        if K >= Ztr.shape[1]: continue
        f = Fitter(kind, K, seed).fit(Ztr, Zva); r = f.transform(Zte); curve[int(K)] = dict(heldout_r2=r['r2'], inner_val_r2=f.inner_val_r2, alpha=f.alpha, usage=r['usage']); residuals[int(K)] = (f.transform(Ztr)['weights'], r['weights'], f.transform(Ztr)['residual'], r['residual'])
    return curve, residuals
