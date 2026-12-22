"""Paired block bootstrap (registration §3 Q8): every statistic keeps per-observation values; differences between models are
bootstrapped over independent groups (blocks), never over rows, and never reported as run minima / maxima."""
import numpy as np


def group_index(groups):
    ug, inv = np.unique(np.asarray(groups), return_inverse=True); return ug, inv


def block_bootstrap(values, groups, stat=np.mean, n=500, seed=0, weights=None):
    """values: (n_obs,) or (n_obs, k) per-observation values; groups: block id per observation. Returns point estimate and
    the 2.5 / 97.5 percentiles of the statistic under resampling of blocks with replacement."""
    values = np.asarray(values, float); groups = np.asarray(groups); dropped = 0
    if values.ndim == 1:
        okv = np.isfinite(values); dropped = int((~okv).sum()); values = values[okv]; groups = groups[okv]      # missing observations are dropped, never imputed
    ug, inv = group_index(groups); rng = np.random.default_rng(seed); G = len(ug)
    per = [np.flatnonzero(inv == g) for g in range(G)]; out = []
    for _ in range(n):
        pick = rng.integers(0, G, G); sel = np.concatenate([per[g] for g in pick]); out.append(stat(values[sel]))
    out = np.asarray(out, float); ok = np.isfinite(out)
    return dict(estimate=float(stat(values)) if len(values) else None, ci95=[float(np.percentile(out[ok], 2.5)), float(np.percentile(out[ok], 97.5))] if ok.any() else [None, None], groups=int(G), n=int(len(values)), dropped_missing=dropped)


def paired_difference(a, b, groups, n=500, seed=0):
    """Paired difference a - b of per-observation values with the same rows, bootstrapped over blocks; rows where either
    value is missing are dropped (never imputed), and the number dropped is reported."""
    a = np.asarray(a, float); b = np.asarray(b, float); ok = np.isfinite(a) & np.isfinite(b); groups = np.asarray(groups)[ok]
    r = block_bootstrap(a[ok] - b[ok], groups, n=n, seed=seed); r['dropped_missing'] = int((~ok).sum()); return r


def balanced_accuracy_boot(labels, preds, groups, n=500, seed=0):
    """Balanced accuracy (mean per-class recall) over pairs, bootstrapped over blocks of the pairs' images."""
    labels = np.asarray(labels); preds = np.asarray(preds); classes = np.unique(labels); ug, inv = group_index(groups); rng = np.random.default_rng(seed); G = len(ug)
    per = [np.flatnonzero(inv == g) for g in range(G)]
    def ba(sel):
        l = labels[sel]; p = preds[sel]; rec = [np.mean(p[l == c] == c) for c in classes if (l == c).any()]; return float(np.mean(rec)) if rec else np.nan
    out = np.asarray([ba(np.concatenate([per[g] for g in rng.integers(0, G, G)])) for _ in range(n)]); ok = np.isfinite(out)
    return dict(estimate=ba(np.arange(len(labels))), ci95=[float(np.percentile(out[ok], 2.5)), float(np.percentile(out[ok], 97.5))] if ok.any() else [None, None], groups=int(G), n=int(len(labels)))


def paired_balanced_accuracy_difference(labels, preds_a, preds_b, groups, n=500, seed=0):
    """Difference of balanced accuracies of two predictors on identical pairs, bootstrapped jointly over blocks."""
    labels = np.asarray(labels); pa = np.asarray(preds_a); pb = np.asarray(preds_b); classes = np.unique(labels); ug, inv = group_index(groups); rng = np.random.default_rng(seed); G = len(ug)
    per = [np.flatnonzero(inv == g) for g in range(G)]
    def ba(p, sel):
        l = labels[sel]; q = p[sel]; rec = [np.mean(q[l == c] == c) for c in classes if (l == c).any()]; return float(np.mean(rec)) if rec else np.nan
    def d(sel): return ba(pa, sel) - ba(pb, sel)
    out = np.asarray([d(np.concatenate([per[g] for g in rng.integers(0, G, G)])) for _ in range(n)]); ok = np.isfinite(out); allsel = np.arange(len(labels))
    return dict(estimate=d(allsel), ci95=[float(np.percentile(out[ok], 2.5)), float(np.percentile(out[ok], 97.5))] if ok.any() else [None, None], groups=int(G), n=int(len(labels)))


def ratio_of_means(num, den, groups, n=500, seed=0):
    """Block bootstrap of mean(num) / mean(den) on paired per-observation values."""
    num = np.asarray(num, float); den = np.asarray(den, float); ug, inv = group_index(groups); rng = np.random.default_rng(seed); G = len(ug)
    per = [np.flatnonzero(inv == g) for g in range(G)]; out = []
    for _ in range(n):
        pick = rng.integers(0, G, G); sel = np.concatenate([per[g] for g in pick]); out.append(num[sel].mean() / den[sel].mean())
    out = np.asarray(out); return dict(estimate=float(num.mean() / den.mean()), ci95=[float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))], groups=int(G))


def r2_from_sums(sse, sst, groups, n=500, seed=0):
    """R² = 1 - sum(sse) / sum(sst) with per-observation error sums, bootstrapped over blocks (so that an R² carries a group-level interval)."""
    sse = np.asarray(sse, float); sst = np.asarray(sst, float); okr = np.isfinite(sse) & np.isfinite(sst); sse, sst, groups = sse[okr], sst[okr], np.asarray(groups)[okr]; ug, inv = group_index(groups); rng = np.random.default_rng(seed); G = len(ug)
    per = [np.flatnonzero(inv == g) for g in range(G)]; out = []
    for _ in range(n):
        pick = rng.integers(0, G, G); sel = np.concatenate([per[g] for g in pick]); d = sst[sel].sum(); out.append(1 - sse[sel].sum() / d if d > 0 else np.nan)
    out = np.asarray(out); ok = np.isfinite(out); d = sst.sum()
    return dict(estimate=float(1 - sse.sum() / d) if d > 0 else None, ci95=[float(np.percentile(out[ok], 2.5)), float(np.percentile(out[ok], 97.5))] if ok.any() else [None, None], groups=int(G))


def paired_r2_difference(sse_a, sst_a, sse_b, sst_b, groups, n=500, seed=0):
    """Difference of two R² values computed from per-observation error sums on the same rows, bootstrapped jointly over blocks."""
    sse_a, sst_a, sse_b, sst_b = [np.asarray(x, float) for x in (sse_a, sst_a, sse_b, sst_b)]; okr = np.isfinite(sse_a) & np.isfinite(sst_a) & np.isfinite(sse_b) & np.isfinite(sst_b); sse_a, sst_a, sse_b, sst_b, groups = sse_a[okr], sst_a[okr], sse_b[okr], sst_b[okr], np.asarray(groups)[okr]; ug, inv = group_index(groups); rng = np.random.default_rng(seed); G = len(ug)
    per = [np.flatnonzero(inv == g) for g in range(G)]; out = []
    def r2(sel): da = sst_a[sel].sum(); db = sst_b[sel].sum(); return (1 - sse_a[sel].sum() / da) - (1 - sse_b[sel].sum() / db) if da > 0 and db > 0 else np.nan
    for _ in range(n):
        pick = rng.integers(0, G, G); out.append(r2(np.concatenate([per[g] for g in pick])))
    out = np.asarray(out); ok = np.isfinite(out); allsel = np.arange(len(sse_a))
    return dict(estimate=float(r2(allsel)) if np.isfinite(r2(allsel)) else None, ci95=[float(np.percentile(out[ok], 2.5)), float(np.percentile(out[ok], 97.5))] if ok.any() else [None, None], groups=int(G))
