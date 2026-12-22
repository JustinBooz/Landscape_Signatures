"""Pure numerical primitives for the registered DINO explanatory-axis instrument."""
from __future__ import annotations
import numpy as np
from scipy import sparse


def require(ok, message):
    if not ok:
        raise ValueError(message)


class Moments:
    """Stable, mergeable weighted population covariance (FP64)."""
    def __init__(self, d):
        self.weight = 0.0
        self.weight2 = 0.0
        self.count = 0
        self.mean = np.zeros(d, dtype=np.float64)
        self.m2 = np.zeros((d, d), dtype=np.float64)

    def update(self, x, w):
        x = np.asarray(x, dtype=np.float64)
        w = np.asarray(w, dtype=np.float64)
        require(x.ndim == 2 and x.shape[1] == len(self.mean) and w.shape == (len(x),), 'moment shape')
        require(np.isfinite(x).all() and np.isfinite(w).all() and (w > 0).all(), 'nonfinite/nonpositive moment input')
        if not len(x):
            return
        b = Moments(x.shape[1])
        b.weight = float(w.sum()); b.weight2 = float(w @ w); b.count = len(w)
        b.mean = np.sum(x * w[:, None], axis=0) / b.weight
        y = (x - b.mean) * np.sqrt(w[:, None])
        b.m2 = y.T @ y
        self.merge(b)

    def merge(self, other):
        if other.weight == 0:
            return self
        delta = other.mean - self.mean
        total = self.weight + other.weight
        self.m2 += other.m2 + np.outer(delta, delta) * (self.weight * other.weight / total)
        self.mean += delta * (other.weight / total)
        self.weight = total; self.weight2 += other.weight2; self.count += other.count
        return self

    def covariance(self):
        require(self.weight > 0, 'empty moments')
        return self.m2 / self.weight

    def arrays(self, prefix):
        return {prefix+'mean': self.mean, prefix+'m2': self.m2,
                prefix+'meta': np.array([self.weight, self.weight2, self.count])}

    @classmethod
    def restore(cls, z, prefix):
        a = cls(len(z[prefix+'mean']))
        a.mean = z[prefix+'mean'].copy(); a.m2 = z[prefix+'m2'].copy()
        a.weight, a.weight2, n = z[prefix+'meta']; a.count = int(n)
        return a


def canonicalize(q):
    q = q.copy()
    signs = np.sign(q[np.abs(q).argmax(axis=0), np.arange(q.shape[1])])
    signs[signs == 0] = 1
    return q * signs, signs


def eigensystem(m):
    c = m.covariance(); c = (c + c.T) / 2
    lam, q = np.linalg.eigh(c)
    require(lam.min() >= -max(1., float(np.trace(c))) * 1e-9, 'non-PSD covariance')
    order = np.argsort(lam)[::-1]
    return np.maximum(lam[order], 0), canonicalize(q[:, order])[0]


def coverage_curve(mean, q, moments):
    c = moments.covariance(); delta = moments.mean - mean
    var = np.maximum(np.sum(q * (c @ q), axis=0), 0)
    energy = var + (delta @ q)**2
    total = float(np.trace(c)); shifted = total + float(delta @ delta)
    return {'centred': np.cumsum(var) / total if total > 1e-20 else np.full(len(var), np.nan),
            'reconstruction': np.cumsum(energy) / shifted if shifted > 1e-20 else np.full(len(var), np.nan),
            'axis_variance': var, 'total_variance': total, 'baseline_energy': shifted}


def ranks_at(curve, targets=(.5, .75, .9, .95, .99)):
    return {str(t): int(np.flatnonzero(np.asarray(curve) >= t)[0]+1)
            if np.any(np.asarray(curve) >= t) else None for t in targets}


def block_split(xy, seed=20260923, block_m=5000.):
    xy = np.asarray(xy, dtype=np.float64)
    require(xy.ndim == 2 and xy.shape[1] == 2 and np.isfinite(xy).all(), 'invalid LV95')
    b = np.floor(xy / block_m).astype(np.int64)
    keys = (b[:, 0].astype(np.uint64) << np.uint64(32)) ^ b[:, 1].astype(np.uint64)
    # SplitMix64; vectorized, permutation invariant, identical block => identical fold.
    with np.errstate(over='ignore'):
        h = keys + np.uint64(seed) + np.uint64(0x9E3779B97F4A7C15)
        h = (h ^ (h >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        h = (h ^ (h >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        h ^= h >> np.uint64(31)
    dec = (h % np.uint64(10)).astype(int)
    return np.where(dec < 3, 0, np.where(dec < 6, 1, np.where(dec < 8, 2, 3))).astype(np.int8)


def group_weights(groups):
    _, inv, cnt = np.unique(groups, return_inverse=True, return_counts=True, axis=0)
    return 1. / cnt[inv]


def term_loadings(scores, presence, w, min_count=50):
    """Only caller-supplied training rows; no term selection on held-out data."""
    p = sparse.csr_matrix(presence, dtype=np.float64)
    require(p.shape[0] == len(scores) == len(w), 'term row mismatch')
    counts = np.asarray((p > 0).sum(axis=0)).ravel()
    eligible = (counts >= min_count) & (counts <= len(scores)-min_count)
    require(eligible.any(), 'no training-eligible terms')
    p = p[:, eligible]; w = np.asarray(w, float)
    mu = np.average(scores, weights=w, axis=0)
    prevalence = np.asarray(p.T @ w).ravel() / w.sum()
    b = np.asarray(p.T @ ((scores-mu)*w[:, None])) / w.sum()
    b /= np.sqrt(np.maximum(prevalence*(1-prevalence), 1e-12))[:, None]
    return b, eligible


def varimax(loadings, starts=4, seed=20260923, max_iter=300, tol=1e-7):
    a = np.asarray(loadings, float)
    require(a.ndim == 2 and len(a) > 0 and np.isfinite(a).all(), 'invalid rotation loadings')
    require(starts >= 1 and max_iter >= 1, 'invalid rotation budget')
    p, k = a.shape; rng = np.random.default_rng(seed); records=[]; best=None
    for s in range(starts):
        r = np.eye(k) if s == 0 else np.linalg.qr(rng.normal(size=(k,k)))[0]
        old = -np.inf; converged = False
        for it in range(max_iter):
            b = a @ r
            u, _, vt = np.linalg.svd(a.T @ (b**3 - b * np.sum(b*b, axis=0)/p), full_matrices=False)
            r = u @ vt; b = a @ r
            obj = float(np.sum(b**4) - np.sum(np.sum(b*b,axis=0)**2)/p)
            if np.isfinite(old) and abs(obj-old) <= tol*max(abs(old),1e-15):
                converged=True; break
            old=obj
        records.append({'start':s, 'objective':obj,'iterations':it+1,'converged':converged})
        if best is None or obj > best[0]: best=(obj,r.copy(),s)
    return best[1], {'starts':records, 'selected_start':best[2], 'objective':best[0]}


def score_correlation(x, y):
    a=x-x.mean(axis=0); b=y-y.mean(axis=0)
    den=np.sqrt(np.sum(a*a,axis=0)*np.sum(b*b,axis=0))
    return np.divide(np.sum(a*b,axis=0), den, out=np.full(a.shape[1],np.nan),where=den>1e-20)


def pole_reading(scores, presence, terms, thresholds, weights, uids, top=5, min_pole=20):
    p=sparse.csr_matrix(presence); w=np.asarray(weights,float); records=[]
    for j in range(scores.shape[1]):
        lo=scores[:,j] < thresholds[0,j]; hi=scores[:,j] > thresholds[1,j]
        entry={'axis':j,'low_n':int(lo.sum()),'high_n':int(hi.sum()),'poles':{}}
        if not (lo.sum() >= min_pole and hi.sum() >= min_pole):
            entry['status']='underpowered'; records.append(entry); continue
        rates=[]
        for mask in (lo,hi): rates.append(np.asarray(p[mask].T @ w[mask]).ravel()/w[mask].sum())
        diff=rates[1]-rates[0]
        for side, sign, mask in [('positive',1,hi),('negative',-1,lo)]:
            order=np.argsort(-sign*diff,kind='stable')
            chosen=[int(t) for t in order if sign*diff[t] > 0][:top]
            ix=np.flatnonzero(mask); ex=ix[np.argsort(-sign*scores[ix,j],kind='stable')[:8]]
            entry['poles'][side]={'terms':[{'term':str(terms[t]),'contrast':float(sign*diff[t]),
                'high_prevalence':float(rates[1][t]),'low_prevalence':float(rates[0][t])} for t in chosen],
                'exemplar_uids':[str(uids[i]) for i in ex]}
        entry['status']='descriptive'; records.append(entry)
    return records


def weighted_quantile(x, weights, quantiles=(.1,.9)):
    result=np.empty((len(quantiles),x.shape[1]))
    for j in range(x.shape[1]):
        ix=np.argsort(x[:,j],kind='stable'); c=np.cumsum(weights[ix]); c/=c[-1]
        result[:,j]=np.interp(quantiles,c,x[ix,j])
    return result


class GroupMoments:
    """O(groups*K), diagonal score moments; never pairwise geographic distances."""
    def __init__(self, n_groups, k):
        self.w=np.zeros(n_groups); self.w2=np.zeros(n_groups); self.n=np.zeros(n_groups,np.int64)
        self.s=np.zeros((n_groups,k)); self.ss=np.zeros((n_groups,k))
    def update(self, scores, w, group):
        np.add.at(self.w,group,w); np.add.at(self.w2,group,w*w); np.add.at(self.n,group,1)
        np.add.at(self.s,group,scores*w[:,None]); np.add.at(self.ss,group,scores*scores*w[:,None])
    def report(self):
        ok=self.w>0; w=self.w[ok]; s=self.s[ok]; ss=self.ss[ok]; mu=s.sum(0)/w.sum()
        total=ss.sum(0)/w.sum()-mu**2
        between=np.sum(s*s/w[:,None],axis=0)/w.sum()-mu**2
        within=np.sum(ss-s*s/w[:,None],axis=0)/w.sum()
        return {'total':total,'between':between,'within':within,
                'between_share':np.divide(between,total,out=np.full_like(total,np.nan),where=total>1e-20),
                'effective_n':w*w/self.w2[ok],'occupied_groups':int(ok.sum())}


def uid_join(anchor, peer):
    require(len(set(anchor))==len(anchor) and len(set(peer))==len(peer), 'duplicate UID')
    lookup={u:i for i,u in enumerate(peer)}
    return np.array([lookup.get(u,-1) for u in anchor],dtype=np.int64)


def ridge_peer(x,y,fold,w,alphas=(.001,.01,.1,1.,10.,100.)):
    require(np.isfinite(x).all() and np.isfinite(y).all(), 'nonfinite peer')
    tr=fold<2; val=fold==2; test=fold==3
    require(all(m.sum() >= 3 for m in (tr,val,test)), 'underpowered peer split')
    mx=np.average(x[tr],weights=w[tr],axis=0); my=np.average(y[tr],weights=w[tr],axis=0)
    a=x[tr]-mx; b=y[tr]-my; wt=w[tr]/w[tr].sum()
    c=(a*wt[:,None]).T@a; cross=(a*wt[:,None]).T@b
    lam,q=np.linalg.eigh((c+c.T)/2); lam=np.maximum(lam,0); scale=max(float(lam.mean()),1e-15)
    candidates=[]; best=None
    for alpha in alphas:
        coef=q @ ((q.T @ cross)/(lam[:,None]+alpha*scale))
        pred=(x[val]-mx)@coef+my
        err=float(np.sum(w[val,None]*(pred-y[val])**2)/w[val].sum())
        candidates.append({'alpha':alpha,'validation_mse':err})
        if best is None or err < best[0]: best=(err,coef,alpha)
    pred=(x[test]-mx)@best[1]+my
    sse=np.sum(w[test,None]*(pred-y[test])**2,axis=0)
    base=np.sum(w[test,None]*(y[test]-my)**2,axis=0)
    r2=1-np.divide(sse,base,out=np.full_like(base,np.nan),where=base>1e-20)
    return {'r2':r2,'signed_correlation':score_correlation(pred,y[test]),'alpha':best[2],
            'candidates':candidates,'test_n':int(test.sum())}
