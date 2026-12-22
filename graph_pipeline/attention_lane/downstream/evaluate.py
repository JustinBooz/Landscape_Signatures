"""Incremental-usefulness harness (registration sections 6-9): nested, paired comparisons on identical held-out images,
grouped holdouts, in-fold preprocessing, group-bootstrap intervals, explicit unsupported results.

Families: controls (M0), composition (sparse, in-fold SVD), axes (256 z-scores), spatial, relations, attention, plus the
missingness-only baseline. Learners: ridge (regression) and multinomial logistic (classification) only.
"""
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import balanced_accuracy_score
from contract import SEEDS, capture_year

ALPHAS = (1e-2, 1e-1, 1, 10, 100, 1000, 1e4)
CS = (1e-2, 1e-1, 1, 10, 100)
SVD_RANKS = (8, 16, 32)
_SVD_CACHE = {}   # (composition matrix id, training rows, rank) -> fitted TruncatedSVD; identical fits are reused across models and hyper-parameters
LADDER = [('M0_controls', ['controls']), ('M1_composition', ['controls', 'composition']),
          ('M2_axes', ['controls', 'composition', 'axes']), ('M3_spatial', ['controls', 'composition', 'axes', 'spatial']),
          ('M4_relations', ['controls', 'composition', 'axes', 'spatial', 'relations']),
          ('M5_attention', ['controls', 'composition', 'axes', 'spatial', 'relations', 'attention'])]
SINGLE = [('M2+spatial', ['controls', 'composition', 'axes', 'spatial']), ('M2+relations', ['controls', 'composition', 'axes', 'relations']),
          ('M2+attention', ['controls', 'composition', 'axes', 'attention'])]
DROP_ONE = [('M5-composition', ['controls', 'axes', 'spatial', 'relations', 'attention']),
            ('M5-axes', ['controls', 'composition', 'spatial', 'relations', 'attention']),
            ('M5-spatial', ['controls', 'composition', 'axes', 'relations', 'attention']),
            ('M5-relations', ['controls', 'composition', 'axes', 'spatial', 'attention']),
            ('M5-attention', ['controls', 'composition', 'axes', 'spatial', 'relations'])]
MISSINGNESS = [('Mmiss_availability', ['controls', 'availability'])]
PAIRED = [('M1_composition', 'M0_controls'), ('M2_axes', 'M1_composition'), ('M3_spatial', 'M2_axes'), ('M4_relations', 'M3_spatial'),
          ('M5_attention', 'M4_relations'), ('M2+spatial', 'M2_axes'), ('M2+relations', 'M2_axes'), ('M2+attention', 'M2_axes'),
          ('M5_attention', 'M5-composition'), ('M5_attention', 'M5-axes'), ('M5_attention', 'M5-spatial'), ('M5_attention', 'M5-relations'),
          ('M5_attention', 'M5-attention'), ('Mmiss_availability', 'M0_controls')]


# ------------------------------------------------------------------------------------------------ design matrices
def control_frame(scenes, spatial_layer_df=None):
    """M0 nuisance controls per image: source one-hot, FOV variant, FOV known, capture year, E, U, C, support patches,
    non-E attention share (mean over parts, from the given layer's spatial table when supplied)."""
    s = scenes.set_index('global_index')
    d = pd.get_dummies(s.source.astype(str), prefix='src').astype(float)
    d = d.join(pd.get_dummies(s.fov_variant.astype(str), prefix='fov').astype(float))
    d['fov_known'] = s.fov_known.astype(float); d['capture_year'] = capture_year(s.capture_date)
    for c in ('E', 'U', 'C', 'support_patches'): d[c] = s[c].astype(float)
    return d


def availability_frame(spatial_df, layer):
    """Availability-only features: what was measurable, never a measured value."""
    q = spatial_df[spatial_df.layer == layer].set_index('global_index')
    a = pd.DataFrame(index=q.index)
    a['depth_valid_parts'] = q.depth_valid_parts; a['depth_valid_area'] = q.depth_valid_area; a['band_unknown'] = q.band_unknown
    a['horizon_unknown'] = q.horizon_unknown; a['orient_unknown'] = q.orient_unknown; a['frame_camera_axes'] = q.frame_camera_axes
    a['ground_pairs_available'] = q.ground_pairs_available; a['tier_no_depth'] = q.tier_no_depth
    return a


def family_frames(F, layer, scenes, axes_df, comp_weighting='activation'):
    """Dense frames per family for one layer (or 'combined'), all indexed by global_index; composition stays sparse."""
    from features import family_columns, combine_layers
    def pick(df):
        if layer == 'combined': return combine_layers(df).set_index('global_index')
        return df[df.layer == layer].drop(columns='layer').set_index('global_index')
    fam = {'controls': control_frame(scenes), 'axes': axes_df,
           'spatial': pick(F['spatial']), 'relations': pick(F['relations']), 'attention': pick(F['attention']),
           'availability': availability_frame(F['spatial'], 12 if layer == 'combined' else layer)}
    images = np.asarray(F['images']); comp = F['composition'][comp_weighting]
    return fam, images, comp


# ------------------------------------------------------------------------------------------------ folds
def make_folds(groups, n_folds, seed):
    """Group-balanced outer folds: shuffle the groups, then deal them into folds greedily by size (largest first)."""
    rng = np.random.default_rng(seed); groups = np.asarray(groups)
    ug, counts = np.unique(groups, return_counts=True); order = rng.permutation(len(ug))
    ug, counts = ug[order], counts[order]; order = np.argsort(-counts, kind='stable'); ug, counts = ug[order], counts[order]
    load = np.zeros(n_folds); assign = {}
    for g, c in zip(ug, counts):
        k = int(np.argmin(load)); load[k] += c; assign[g] = k
    return np.array([assign[g] for g in groups])


# ------------------------------------------------------------------------------------------------ preprocessing (fit on train only)
class Prep:
    def __init__(self, families, fam, comp, rank):
        self.families = families; self.fam = fam; self.comp = comp; self.rank = rank
    def fit(self, tr_idx, images):
        self.med = {}; self.mu = {}; self.sd = {}
        for f in self.families:
            if f == 'composition': continue
            X = self.fam[f].reindex(images[tr_idx]).to_numpy(float)
            med = np.nanmedian(X, 0); med = np.where(np.isfinite(med), med, 0); X = np.where(np.isfinite(X), X, med)
            self.med[f] = med; self.mu[f] = X.mean(0); sd = X.std(0); self.sd[f] = np.where(sd > 0, sd, 1.0)
        if 'composition' in self.families:
            Xc = self.comp[tr_idx]; Xc = Xc.copy(); Xc.data = np.log1p(Xc.data)
            k = min(self.rank, Xc.shape[0] - 1); key = (id(self.comp), hash(np.asarray(tr_idx).tobytes()), k)
            if key not in _SVD_CACHE: _SVD_CACHE[key] = TruncatedSVD(n_components=k, random_state=0).fit(Xc)
            self.svd = _SVD_CACHE[key]
            Z = self.svd.transform(Xc); self.zmu = Z.mean(0); zs = Z.std(0); self.zsd = np.where(zs > 0, zs, 1.0)
            self.svd_explained = float(self.svd.explained_variance_ratio_.sum())
        return self
    def transform(self, idx, images):
        blocks = []
        for f in self.families:
            if f == 'composition':
                Xc = self.comp[idx].copy(); Xc.data = np.log1p(Xc.data); Z = (self.svd.transform(Xc) - self.zmu) / self.zsd; blocks.append(Z)
            else:
                X = self.fam[f].reindex(images[idx]).to_numpy(float); X = np.where(np.isfinite(X), X, self.med[f]); blocks.append((X - self.mu[f]) / self.sd[f])
        return np.hstack(blocks) if blocks else np.zeros((len(idx), 0))


def fit_predict(task, Xtr, ytr, Xte, hyper):
    if task == 'regression':
        m = Ridge(alpha=hyper).fit(Xtr, ytr); return m.predict(Xte)
    m = LogisticRegression(C=hyper, max_iter=2000, class_weight='balanced').fit(Xtr, ytr); return m.predict(Xte)


def score(task, y, pred):
    if task == 'regression':
        sse = float(((y - pred) ** 2).sum()); sst = float(((y - y.mean()) ** 2).sum()); return 1 - sse / sst if sst > 0 else np.nan
    return float(balanced_accuracy_score(y, pred))


def inner_select(task, families, fam, comp, images, tr_idx, y, groups, seed):
    """Joint choice of SVD rank (if composition) and ridge / logistic strength by inner grouped CV on the training rows."""
    ranks = SVD_RANKS if 'composition' in families else (0,)
    hypers = ALPHAS if task == 'regression' else CS
    inner = make_folds(groups[tr_idx], 3, seed + 1)
    best = None
    for r in ranks:
        preps = []
        for k in range(3):
            itr = tr_idx[inner != k]; ite = tr_idx[inner == k]
            preps.append((Prep(families, fam, comp, r).fit(itr, images), itr, ite))
        for h in hypers:
            preds = np.empty(len(tr_idx), dtype=object if task != 'regression' else float); pos = {i: n for n, i in enumerate(tr_idx)}
            for prep, itr, ite in preps:
                p = fit_predict(task, prep.transform(itr, images), y[itr], prep.transform(ite, images), h)
                for i, v in zip(ite, p): preds[pos[i]] = v
            s = score(task, y[tr_idx], preds if task != 'regression' else preds.astype(float))
            if best is None or (np.isfinite(s) and s > best[0]): best = (s, r, h)
    return best[1], best[2]


def run_model(task, families, fam, comp, images, y, groups, folds, seed):
    """Out-of-fold predictions for one model; hyper-parameters chosen inside each training fold."""
    n = len(images); oof = np.full(n, np.nan) if task == 'regression' else np.empty(n, dtype=object); chosen = []
    for k in np.unique(folds):
        tr = np.flatnonzero(folds != k); te = np.flatnonzero(folds == k)
        r, h = inner_select(task, families, fam, comp, images, tr, y, groups, seed)
        prep = Prep(families, fam, comp, r).fit(tr, images)
        oof[te] = fit_predict(task, prep.transform(tr, images), y[tr], prep.transform(te, images), h)
        chosen.append(dict(fold=int(k), rank=int(r), hyper=float(h), n_train=int(len(tr)), n_test=int(len(te)),
                           svd_explained=getattr(prep, 'svd_explained', None)))
    return oof, chosen


def group_bootstrap(task, y, pred_a, pred_b, groups, n_boot, seed):
    """Paired difference score(a) - score(b) under resampling of groups with replacement."""
    rng = np.random.default_rng(seed); groups = np.asarray(groups); ug = np.unique(groups); idx_by = {g: np.flatnonzero(groups == g) for g in ug}
    diffs = []
    for _ in range(n_boot):
        pick = rng.choice(ug, len(ug), replace=True); idx = np.concatenate([idx_by[g] for g in pick])
        diffs.append(score(task, y[idx], pred_a[idx]) - score(task, y[idx], pred_b[idx]))
    diffs = np.asarray(diffs, float); diffs = diffs[np.isfinite(diffs)]
    return dict(mean=float(diffs.mean()), ci95=[float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))], n_boot=int(len(diffs)))


def evaluate_outcome(task, y, groups, fam, comp, images, models, seeds=SEEDS, n_folds=5, n_boot=500, paired=PAIRED, log=None):
    """All models on identical folds per seed; scores, paired increments with group-bootstrap intervals, fold compositions."""
    y = np.asarray(y); ok = np.isfinite(y.astype(float)) if task == 'regression' else np.array([v is not None for v in y])
    if not ok.all():                                     # restrict to observed outcomes; folds are made on the observed rows
        keep = np.flatnonzero(ok); images_k = images[keep]; comp_k = comp[keep]; y = y[keep]; groups = np.asarray(groups)[keep]
    else: images_k = images; comp_k = comp
    res = dict(n=int(len(y)), groups=int(len(np.unique(groups))), seeds=list(seeds), per_seed=[])
    for seed in seeds:
        folds = make_folds(groups, n_folds, seed)
        fold_comp = [dict(fold=int(k), images=int((folds == k).sum()), groups=int(len(np.unique(np.asarray(groups)[folds == k])))) for k in range(n_folds)]
        preds = {}; chosen = {}
        for name, families in models:
            oof, ch = run_model(task, families, fam, comp_k, images_k, y, groups, folds, seed); preds[name] = oof; chosen[name] = ch
            if log: log(f'  seed {seed} {name}: score {score(task, y, oof if task != "regression" else oof.astype(float)):.3f}')
        scores = {name: score(task, y, p if task != 'regression' else p.astype(float)) for name, p in preds.items()}
        pairs = {}
        for a, b in paired:
            if a in preds and b in preds:
                pa = preds[a] if task != 'regression' else preds[a].astype(float); pb = preds[b] if task != 'regression' else preds[b].astype(float)
                pairs[f'{a} - {b}'] = dict(delta=scores[a] - scores[b], **group_bootstrap(task, y, pa, pb, groups, n_boot, seed))
        res['per_seed'].append(dict(seed=int(seed), folds=fold_comp, scores=scores, paired=pairs, hyper=chosen))
    # summary across seeds
    names = [m[0] for m in models]
    res['score_mean'] = {n_: float(np.mean([s['scores'][n_] for s in res['per_seed']])) for n_ in names}
    res['paired_summary'] = {}
    for key in res['per_seed'][0]['paired']:
        ds = [s['paired'][key] for s in res['per_seed']]
        res['paired_summary'][key] = dict(delta_mean=float(np.mean([d['delta'] for d in ds])), ci95_per_seed=[d['ci95'] for d in ds],
                                          excludes_zero_all_seeds=bool(all((d['ci95'][0] > 0) or (d['ci95'][1] < 0) for d in ds)),
                                          same_sign_all_seeds=bool(len({np.sign(d['delta']) for d in ds}) == 1))
    return res


def provider_transfer(task, y, sources, fam, comp, images, models, min_train=20, min_test=10):
    """Train on all sources but one, test on the held-out source; reported only where both sides have support."""
    out = {}; y = np.asarray(y, float); ok = np.isfinite(y); sources = np.asarray(sources)
    for s in np.unique(sources):
        te = np.flatnonzero((sources == s) & ok); tr = np.flatnonzero((sources != s) & ok)
        if len(te) < min_test or len(tr) < min_train:
            out[str(s)] = dict(supported=False, reason=f'test {len(te)} < {min_test} or train {len(tr)} < {min_train}'); continue
        rec = dict(supported=True, n_train=int(len(tr)), n_test=int(len(te)), scores={})
        for name, families in models:
            r, h = inner_select(task, families, fam, comp, images, tr, y, np.arange(len(images)), SEEDS[0])
            prep = Prep(families, fam, comp, r).fit(tr, images)
            p = fit_predict(task, prep.transform(tr, images), y[tr], prep.transform(te, images), h)
            rec['scores'][name] = score(task, y[te], p if task != 'regression' else np.asarray(p, float))
        out[str(s)] = rec
    return out
