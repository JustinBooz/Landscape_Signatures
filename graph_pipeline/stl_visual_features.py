"""Numerical primitives for v2/stl_visual_features_prereg.md (descriptive screening)."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import sparse


def require(ok, message):
    if not ok:
        raise ValueError(message)


def capture_keys(meta):
    from s44_content_regions import _parse_day
    day = _parse_day(meta.capture_date)
    known = day.notna() & ~day.astype(str).isin(['None', 'NaT', 'nan'])
    camera = meta.camera_make.fillna('?').astype(str) + '|' + meta.camera_model.fillna('?').astype(str)
    key = meta.source.astype(str) + '|' + day.astype(str) + '|' + camera
    return key.where(known, None), known.to_numpy(), camera


def split_masks(meta, strict=False):
    """Later split has priority; no adaptive-place or known-capture overlap."""
    eligible = meta.type_valid.to_numpy(bool).copy()
    if strict:
        eligible &= meta.capture_known.to_numpy(bool)
    result = {}
    used_cells, used_capture = set(), set()
    for name, folds in [('test', [3]), ('validation', [2]), ('discovery', [0, 1])]:
        m = eligible & meta.fold.isin(folds).to_numpy()
        m &= ~meta.adaptive_cell.isin(used_cells).to_numpy()
        if strict:
            m &= ~meta.capture_group.isin(used_capture).to_numpy()
        result[name] = m
        used_cells.update(meta.loc[m, 'adaptive_cell'].tolist())
        if strict:
            used_capture.update(meta.loc[m, 'capture_group'].tolist())
    return result


def place_means(meta, features, mask):
    """Scene-weighted means per represented adaptive place × STL type."""
    ii = np.flatnonzero(mask)
    f = sparse.csr_matrix(features)[ii]
    if not len(ii):
        return pd.DataFrame(columns=['adaptive_cell', 'stl_type', 'n_images', 'weight']), sparse.csr_matrix((0, f.shape[1]))
    m = meta.iloc[ii]
    keys = pd.MultiIndex.from_frame(m[['adaptive_cell', 'stl_type']])
    codes, uniq = pd.factorize(keys, sort=True)
    w = m.scene_weight.to_numpy(float)
    require(np.isfinite(w).all() and (w > 0).all(), 'invalid scene weight')
    totals = np.bincount(codes, weights=w, minlength=len(uniq))
    agg = sparse.csr_matrix((w / totals[codes], (codes, np.arange(len(ii)))), shape=(len(uniq), len(ii)))
    cells = uniq.to_frame(index=False)
    cells.columns = ['adaptive_cell', 'stl_type']
    cells['n_images'] = np.bincount(codes, minlength=len(uniq))
    cells['weight'] = totals
    return cells, (agg @ f).tocsr()


def contrasts(cells, values, types, scale=None, min_places=5):
    """Type vs rest equal-place mean difference in fixed discovery SD units."""
    x = sparse.csr_matrix(values, dtype=np.float64)
    n, k = x.shape
    count = np.array([(cells.stl_type == t).sum() for t in types], int)
    if not n:
        return np.full((len(types), k), np.nan), np.full(k, np.nan) if scale is None else scale, count
    total = np.asarray(x.sum(axis=0)).ravel()
    if scale is None:
        var = np.asarray(x.multiply(x).mean(axis=0)).ravel() - (total / n)**2
        scale = np.sqrt(np.maximum(var, 0))
        scale[scale < 1e-10] = np.nan
    effects = np.full((len(types), k), np.nan)
    for j, t in enumerate(types):
        if count[j] < min_places or n-count[j] < min_places:
            continue
        s = np.asarray(x[cells.stl_type.to_numpy() == t].sum(axis=0)).ravel()
        effects[j] = (s/count[j] - (total-s)/(n-count[j]))/scale
    return effects, scale, count


def nominate(effects, cells, values, types, axis_families, axis_count, atoms_per_type=6, atom_families=None):
    if atom_families is None:
        atom_families = {'atom':slice(axis_count,values.shape[1])}
    out = []
    for ti, typ in enumerate(types):
        d = effects[ti]
        for family, sl in axis_families.items():
            choices = np.arange(sl.start, sl.stop)
            choices = choices[np.isfinite(d[choices])]
            ranked = choices[np.argsort(-np.abs(d[choices]), kind='stable')[:2]]
            out.extend((int(typ), int(j), family, int(np.sign(d[j]) or 1)) for j in ranked)
        for family, sl in atom_families.items():
            x = values[cells.stl_type.to_numpy() == typ, sl]
            active = np.asarray((x > 0).sum(axis=0)).ravel()
            choices = np.flatnonzero((active >= 10) & np.isfinite(d[sl]) & (d[sl] > 0)) + sl.start
            ranked = choices[np.argsort(-d[choices], kind='stable')[:atoms_per_type]]
            out.extend((int(typ), int(j), family, 1) for j in ranked)
    return out


def check_uid_join(expected, actual):
    require(len(expected) == len(actual) and np.array_equal(np.asarray(expected).astype(str), np.asarray(actual).astype(str)), 'UID/row mismatch')


def align_codes(uids, cache_uids, codes):
    require(len(cache_uids)==codes.shape[0] and len(set(cache_uids))==len(cache_uids),'duplicate or wrong code-cache identities')
    lookup=pd.Index(cache_uids).get_indexer(uids)
    require((lookup>=0).all(),'missing code-cache UIDs')
    return codes[lookup].tocsr()


def run_battery():
    checks = []
    def check(name, condition):
        require(bool(condition), 'battery failed: ' + name)
        checks.append(name)
    m = pd.DataFrame({'adaptive_cell':[1,1,2,3,4,5], 'stl_type':[1,1,1,2,2,2],
                      'scene_weight':[1.,1.,1.,1.,1.,1.]})
    x = np.array([[0.,4.],[2.,4.],[3.,4.],[5.,4.],[7.,4.],[9.,4.]])
    c, y = place_means(m, x, np.ones(len(m),bool))
    check('place means equal hand-computed values', np.allclose(y.toarray()[:,0], [1,3,5,7,9]))
    d, sd, count = contrasts(c, y, [1,2], min_places=1)
    check('place contrast equals direct formula', np.isclose(d[0,0], (2-7)/np.std([1,3,5,7,9])))
    check('zero variance is unscorable', np.isnan(d[:,1]).all())
    dup = pd.concat([m,m],ignore_index=True)
    _, yy = place_means(dup, np.vstack([x,x]), np.ones(len(dup),bool))
    check('duplicate views do not alter place means', np.allclose(y.toarray(), yy.toarray()))
    _, ys = place_means(m, sparse.csr_matrix(x), np.ones(len(m),bool))
    check('sparse and dense aggregation agree', np.allclose(y.toarray(),ys.toarray()))
    e,_,_=contrasts(c,y,[99],min_places=1)
    check('missing type is missing rather than zero',np.isnan(e).all())
    meta = pd.DataFrame({'source':['a']*5,'capture_date':['2020-01-02T01:02:03Z','2020-01-02 05:00:00','1577923200000','2020-01',None],
                         'camera_make':['c']*5,'camera_model':['d']*5})
    keys, known, _ = capture_keys(meta)
    check('mixed date formats produce same capture group', keys.iloc[:3].nunique()==1)
    check('missing day stays unknown', known.tolist()==[True,True,True,False,False])
    sm = pd.DataFrame({'adaptive_cell':[1,1,2,3,4,5,6], 'fold':[0,3,1,2,3,0,3],
                       'capture_group':['a','b','z','z','k',None,None], 'capture_known':[True]*5+[False]*2,
                       'type_valid':[True]*7})
    masks=split_masks(sm,True)
    check('capture overlap removed from earlier split',not masks['discovery'][2] and masks['validation'][3])
    check('adaptive place overlap removed',not masks['discovery'][0])
    check('unknown captures excluded from strict arm',not any(mm[5:].any() for mm in masks.values()))
    check('unknown captures retained in spatial arm',split_masks(sm,False)['discovery'][5])
    try:
        check_uid_join(['a','b'],['b','a'])
        raise AssertionError('mismatch accepted')
    except ValueError:
        checks.append('UID permutation refused')
    # Source-only nuisance and a genuine type effect coexist. Each type is represented
    # under each source, but with intentionally different source proportions.
    rng=np.random.default_rng(11); records=[]; rows=[]
    for source,typ,n in [('a',1,90),('a',2,10),('b',1,10),('b',2,90)]:
        for _ in range(n):
            records.append((len(records),typ,source,1.))
            rows.append([float(typ==1),float(source=='a'),rng.normal()])
    pm=pd.DataFrame(records,columns=['adaptive_cell','stl_type','source','scene_weight']); xx=np.array(rows)
    cc, yy=place_means(pm,xx,np.ones(len(pm),bool)); dd, ss,_=contrasts(cc,yy,[1,2])
    check('planted landscape and confounded raw effects visible',dd[0,0]>1.5 and dd[0,1]>1)
    for source in ('a','b'):
        c2,y2=place_means(pm,xx,(pm.source==source).to_numpy()); d2,_,_=contrasts(c2,y2,[1],scale=ss)
        check('source-only effect disappears within '+source,abs(d2[0,1])<1e-12 and d2[0,0]>1.5)
    lone=pm.copy();lone['source']=np.where(lone.stl_type==1,'a','b')
    c2,y2=place_means(lone,xx,(lone.source=='a').to_numpy());d2,_,_=contrasts(c2,y2,[1],scale=ss)
    check('no capture overlap remains unsupported',np.isnan(d2).all())
    ids=nominate(dd,cc,yy,[1,2],{'A':slice(0,2)},3)
    check('axis selection preserves ordering and signed polarity',ids==[(1,0,'A',1),(1,1,'A',1),(2,0,'A',-1),(2,1,'A',-1)])
    # Independently check the production threshold/cap encoder and decoder algebra.
    import torch
    from interrogation.sae import _encode_csr_threshold
    p={'W_enc':torch.tensor([[1.,2.,-1.,.5],[0.,1.,1.,2.]]),
       'b_enc':torch.tensor([.1,-.2,.3,.4]),'b_dec':torch.tensor([.2,-.1]),
       'W_dec':torch.tensor([[1.,0.],[.2,1.],[-.3,.4],[1.,1.]]),
       '_meta':{'k':1,'dict_size':4,'device':'cpu','thresh_ema':.7}}
    xb=np.array([[1.,.5],[-1.,2.]],np.float32)
    z=_encode_csr_threshold(p,iter([xb]),2)
    ref=np.maximum((xb-p['b_dec'].numpy())@p['W_enc'].numpy()+p['b_enc'].numpy(),0)
    ref[ref<=.7]=0
    check('production threshold encoder matches explicit calculation',np.allclose(z.toarray(),ref))
    dec=p['W_dec'].numpy();bias=p['b_dec'].numpy();a=np.array([.3,.8]);mean=np.array([-.1,.4])
    check('nonorthogonal biased decoder score identity',np.allclose((z@dec+bias-mean)@a,z@(dec@a)+(bias-mean)@a))
    reordered=align_codes(['b','a'],['a','b'],sparse.csr_matrix([[1,2],[3,4]]))
    check('UID-aligned code cache preserves image identity',np.array_equal(reordered.toarray(),[[3,4],[1,2]]))
    try:
        align_codes(['c'],['a','b'],sparse.csr_matrix([[1],[2]]))
        raise AssertionError('missing UID accepted')
    except ValueError:checks.append('missing cache UID refused')
    from s36_region_sae import frame_max
    regions=sparse.csr_matrix([[1.,0.,3.],[2.,4.,0.],[0.,5.,1.],[7.,2.,0.]])
    pooled=frame_max(regions,2,2)
    check('region maxima retain all active atoms without motif truncation',np.allclose(pooled.toarray(),[[2,4,3],[7,5,1]]))
    return checks
