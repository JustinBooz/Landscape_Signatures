"""Depth scoring with appropriate baselines (registration §3 Q2). Targets are cell log-depths on E cells with finite depth;
unknown depth is a separate binary target and is never encoded as a value. Scores: R² of the deviation from the inner-train
per-cell mean (a constant layout scores 0), the same after removing each image's median (scale-free layout), pairwise
ordering accuracy among valid cell pairs of the same image, and mean absolute log error on metric-tier cells."""
import numpy as np
from sklearn.linear_model import Ridge, LogisticRegression


def cell_means(logd, e_cell, idx):
    """Inner-train per-cell mean log-depth (NaN where a cell never has a valid value)."""
    y = logd[idx]; ok = np.isfinite(y) & e_cell[idx]; s = np.where(ok, y, 0).sum(0); c = ok.sum(0)
    return np.where(c > 0, s / np.maximum(c, 1), np.nan), c


def per_image_sums(pred, y, valid):
    """Per-image squared-error and total-sum-of-squares contributions for a target already expressed as deviations."""
    r = np.where(valid, pred - y, 0.0); sse = (r ** 2).sum(1); sst = np.where(valid, y, 0.0) ** 2; return sse, sst.sum(1)


def ordering_accuracy(pred, y, valid, rng, max_pairs=64):
    """Per image: share of sampled valid cell pairs whose predicted order matches the measured order (ties in y excluded)."""
    out = np.full(len(y), np.nan)
    for i in range(len(y)):
        v = np.flatnonzero(valid[i])
        if len(v) < 2: continue
        a = rng.choice(v, max_pairs); b = rng.choice(v, max_pairs); keep = (a != b) & (y[i, a] != y[i, b])
        if not keep.any(): continue
        out[i] = float(np.mean(np.sign(pred[i, a[keep]] - pred[i, b[keep]]) == np.sign(y[i, a[keep]] - y[i, b[keep]])))
    return out


def score_depth_predictions(pred_logd, T, idx, means, tier_metric=0, seed=0, mask=None):
    """pred_logd: (len(idx), 64) predicted log-depth per cell for the rows idx (already in absolute log-depth units).
    mask: (len(idx), 64) bool of the cells actually withheld under the fixed schedule; when given, ONLY those cells are
    scored (a head's prediction on a cell whose depth was visible is not a withheld prediction). Returns per-image arrays
    for the paired bootstrap; images without a scorable cell carry NaN and are dropped by the bootstrap, never imputed."""
    y = T['logd'][idx]; e = T['e_cell'][idx]; valid = np.isfinite(y) & e & np.isfinite(means)[None, :]
    if mask is not None: valid &= np.asarray(mask, bool)
    dev_y = y - means[None, :]; dev_p = pred_logd - means[None, :]
    sse_dev, sst_dev = per_image_sums(dev_p, dev_y, valid); n_valid = valid.sum(1); sse_dev = np.where(n_valid > 0, sse_dev, np.nan); sst_dev = np.where(n_valid > 0, sst_dev, np.nan)
    # scale-free layout: remove each image's median over its valid cells
    med_y = np.array([np.median(y[i, valid[i]]) if valid[i].any() else 0.0 for i in range(len(idx))]); med_p = np.array([np.median(pred_logd[i, valid[i]]) if valid[i].any() else 0.0 for i in range(len(idx))])
    sse_sf, sst_sf = per_image_sums(dev_p - (med_p - med_y)[:, None], dev_y, valid)      # deviation after aligning image medians
    rng = np.random.default_rng(seed); order = ordering_accuracy(pred_logd, y, valid, rng)
    metric = valid & (T['tier'][idx] == tier_metric); mae_metric = np.where(metric.any(1), np.where(metric, np.abs(pred_logd - y), 0).sum(1) / np.maximum(metric.sum(1), 1), np.nan)
    return dict(sse_dev=sse_dev, sst_dev=sst_dev, sse_scalefree=sse_sf, sst_scalefree=sst_sf, ordering=order, mae_metric=mae_metric, n_valid=valid.sum(1))


def baseline_predictions(T, idx, means, kind):
    """kind: 'cell_mean' (inner-train per-cell means), 'image_median' (each image's own median on every cell: a per-image
    scale with no layout; uses the image's own measured depths and is therefore an oracle-scale baseline)."""
    if kind == 'cell_mean': return np.tile(np.where(np.isfinite(means), means, 0.0), (len(idx), 1))
    y = T['logd'][idx]; e = T['e_cell'][idx]; valid = np.isfinite(y) & e
    med = np.array([np.median(y[i, valid[i]]) if valid[i].any() else 0.0 for i in range(len(idx))]); return np.tile(med[:, None], (1, y.shape[1]))


def image_code_probe(code_tr, code_te, T, tr, te, means, alpha=1.0):
    """Ridge from the image code to the per-cell deviation from the inner-train cell means (missing training cells imputed
    at 0 deviation, i.e. the cell mean); returns absolute log-depth predictions on te."""
    ytr = T['logd'][tr] - means[None, :]; ok = np.isfinite(ytr) & T['e_cell'][tr]; ytr = np.where(ok, ytr, 0.0)
    m = Ridge(alpha=alpha).fit(code_tr, np.nan_to_num(ytr)); return m.predict(code_te) + np.where(np.isfinite(means), means, 0.0)[None, :]


def unknown_auc(score_te, T, te):
    """AUC of an unknown-depth score against the unknown indicator on E cells (unknown = no finite depth)."""
    from sklearn.metrics import roc_auc_score
    e = T['e_cell'][te]; y = (~np.isfinite(T['logd'][te]) & e)[e]; s = score_te[e]
    return float(roc_auc_score(y, s)) if 0 < y.mean() < 1 else None
