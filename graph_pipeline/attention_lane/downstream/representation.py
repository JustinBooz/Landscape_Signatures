"""Representation tests (registration Amendment 1): retrieval judged by independent quantities, leakage-free content
prediction, recoverability of local information, cross-capture consistency (support-gated), sensitivity to arrangement
change, compression loss. Engineering and descriptive evidence about the gallery; never about human perception.
"""
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.linear_model import Ridge, LogisticRegression
from features import family_columns, ROLES
from evaluate import make_folds, Prep, ALPHAS
from contract import SEEDS


def _std(X):
    X = np.asarray(X, float); med = np.nanmedian(X, 0); med = np.where(np.isfinite(med), med, 0); X = np.where(np.isfinite(X), X, med)
    sd = X.std(0); return (X - X.mean(0)) / np.where(sd > 0, sd, 1)


def _comp_embed(comp, k=32):
    Xc = comp.copy(); Xc.data = np.log1p(Xc.data); Z = TruncatedSVD(n_components=min(k, comp.shape[0] - 1), random_state=0).fit_transform(Xc)
    return Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9)


def _knn(D, k):
    D = D.copy(); np.fill_diagonal(D, np.inf); return np.argsort(D, 1)[:, :k]


def retrieval(F, layer, judgments, k=5, seed=SEEDS[0]):
    """judgments: {name: DataFrame indexed by global_index (numeric columns) or Series of labels}."""
    images = F['images']; n = len(images)
    Zc = _comp_embed(F['composition']['activation']); Dc = 1 - Zc @ Zc.T
    sp = F['spatial'][F['spatial'].layer == layer].set_index('global_index').reindex(images); Xs = _std(sp[family_columns(F['spatial'])]); Xs = Xs[:, np.isfinite(Xs).all(0)]
    Ds = np.sqrt(((Xs[:, None, :] - Xs[None, :, :]) ** 2).sum(-1)); Ds = Ds / np.median(Ds[np.triu_indices(n, 1)])
    Dcs = Dc / np.median(Dc[np.triu_indices(n, 1)]) + Ds
    rng = np.random.default_rng(seed); out = {}; counter = {}
    for fname, D in (('composition', Dc), ('spatial', Ds), ('composition+spatial', Dcs)):
        nn = _knn(D, k); rec = {}
        for jname, J in judgments.items():
            if isinstance(J, pd.Series):
                lab = J.reindex(images).to_numpy(); ok = pd.notna(lab)
                agree = np.array([np.mean(lab[nn[i]] == lab[i]) for i in range(n) if ok[i]])
                rand = np.array([np.mean(lab[rng.choice(n, k)] == lab[i]) for i in range(n) if ok[i]])
                rec[jname] = dict(neighbour_agreement=float(agree.mean()), random_agreement=float(rand.mean()))
            else:
                Y = _std(J.reindex(images).to_numpy(float))
                d_nn = np.array([np.abs(Y[nn[i]] - Y[i]).mean() for i in range(n)]); d_rand = np.array([np.abs(Y[rng.choice(n, k)] - Y[i]).mean() for i in range(n)])
                rec[jname] = dict(neighbour_abs_diff=float(d_nn.mean()), random_abs_diff=float(d_rand.mean()), ratio=float(d_nn.mean() / d_rand.mean()))
        out[fname] = rec
    # counterexamples: nearest in composition, farthest in cell-level depth structure
    if 'cells' in F:
        C = F['cells'].set_index('global_index').reindex(images)[['cell_band_near', 'cell_band_30m_transition', 'cell_band_far', 'cell_band_unknown']].to_numpy(float)
        Dcell = np.abs(C[:, None, :] - C[None, :, :]).sum(-1)
        nn = _knn(Dc, 1)[:, 0]; gap = Dcell[np.arange(n), nn]; order = np.argsort(-gap)[:8]
        counter['composition_nearest_but_depth_structure_farthest'] = [dict(image=int(images[i]), neighbour=int(images[nn[i]]), composition_distance=float(Dc[i, nn[i]]), cell_band_l1=float(gap[i])) for i in order]
        order2 = np.argsort(gap)[:4]
        counter['composition_nearest_and_depth_structure_agrees'] = [dict(image=int(images[i]), neighbour=int(images[nn[i]]), composition_distance=float(Dc[i, nn[i]]), cell_band_l1=float(gap[i])) for i in order2]
    return dict(k=k, layer=layer, by_feature=out, counterexamples=counter,
                note='judgments are quantities outside the feature under test; agreement above random is a consistency check, not validation of landscape meaning')


def content_from_geometry(F, layer, groups_by_image, seeds=SEEDS, k_svd=16):
    """Per part: role shares from geometry + the other parts' composition; baseline = other parts' composition only."""
    parts = F['parts'][F['parts'].layer == layer].reset_index(drop=True); pc, keys = F['part_composition']
    keys = keys.reset_index(drop=True); sel = keys.layer == layer; pcL = pc[sel.to_numpy()]; kL = keys[sel].reset_index(drop=True)
    idx = pd.MultiIndex.from_frame(kL[['global_index', 'heap_id']]); pos = idx.get_indexer(pd.MultiIndex.from_frame(parts[['global_index', 'heap_id']]))
    pcL = pcL[pos]
    # other-part composition = image total minus this part (exact: activations are additive shares)
    img_tot = {}
    for gi, ii in parts.groupby('global_index').indices.items(): img_tot[gi] = np.asarray(pcL[ii].sum(0)).ravel()
    other = sparse.csr_matrix(np.stack([img_tot[g] for g in parts.global_index]) - pcL.toarray())
    other.data = np.log1p(np.clip(other.data, 0, None))
    geo = parts[['row', 'col', 'area', 'extent', 'pieces', 'logd', 'depth_valid', 'boundary_share']].copy(); geo['logd'] = geo.logd.fillna(geo.logd.median()); geo['depth_valid'] = geo.depth_valid.astype(float)
    for b in ('near', '30m_transition', 'far', 'unknown'): geo['band_' + b] = (parts.band == b).astype(float)
    for h in ('above', 'below', 'straddles', 'unknown'): geo['hz_' + h] = (parts.horizon == h).astype(float)
    for o in ('up', 'towards', 'sideways', 'mixed', 'unknown'): geo['or_' + o] = (parts.orient == o).astype(float)
    Xg = geo.to_numpy(float)
    Y = parts[['mass_' + r for r in ROLES]].to_numpy(float); Y = Y / np.maximum(Y.sum(1, keepdims=True), 1e-9)
    groups = np.array([groups_by_image[g] for g in parts.global_index]); res = {}
    for seed in seeds:
        folds = make_folds(groups, 5, seed); oof = {m: np.zeros_like(Y) for m in ('other_composition', 'other_composition+geometry', 'geometry_only')}
        for f in np.unique(folds):
            tr = folds != f; te = folds == f
            svd = TruncatedSVD(n_components=k_svd, random_state=0).fit(other[tr]); Zo = svd.transform(other); Zo = (Zo - Zo[tr].mean(0)) / np.where(Zo[tr].std(0) > 0, Zo[tr].std(0), 1)
            G = (Xg - Xg[tr].mean(0)) / np.where(Xg[tr].std(0) > 0, Xg[tr].std(0), 1)
            for m, X in (('other_composition', Zo), ('other_composition+geometry', np.hstack([Zo, G])), ('geometry_only', G)):
                best = None
                for a in ALPHAS:
                    inner = make_folds(groups[tr], 3, seed + 1); sse = 0
                    for g in np.unique(inner):
                        itr = np.flatnonzero(tr)[inner != g]; ite = np.flatnonzero(tr)[inner == g]
                        sse += ((Ridge(alpha=a).fit(X[itr], Y[itr]).predict(X[ite]) - Y[ite]) ** 2).sum()
                    if best is None or sse < best[0]: best = (sse, a)
                oof[m][te] = Ridge(alpha=best[1]).fit(X[tr], Y[tr]).predict(X[te])
        r2 = {m: {r: float(1 - ((oof[m][:, i] - Y[:, i]) ** 2).sum() / ((Y[:, i] - Y[:, i].mean()) ** 2).sum()) for i, r in enumerate(ROLES)} for m in oof}
        res[int(seed)] = r2
    summary = {m: {r: float(np.mean([res[s][m][r] for s in res])) for r in ROLES} for m in res[list(res)[0]]}
    return dict(layer=layer, n_parts=int(len(parts)), groups=int(len(np.unique(groups))), per_seed=res, r2_mean=summary,
                note='target = the part role shares; inputs never include the part own atoms; increment of geometry over the other-part composition measures content-position association within images')


def depth_order_from_content(F, layer, edges, groups_by_image, seeds=SEEDS, k_svd=16):
    """Determined pairs: which part is nearer from image positions (baseline) plus both parts' compositions."""
    e = edges[(edges.layer == layer) & edges.relative_depth.isin(['a_nearer', 'b_nearer'])].reset_index(drop=True)
    pc, keys = F['part_composition']; keys = keys.reset_index(drop=True); idx = pd.MultiIndex.from_frame(keys[['global_index', 'layer', 'heap_id']])
    pa = idx.get_indexer(pd.MultiIndex.from_arrays([e.global_index, e.layer, e.node_a])); pb = idx.get_indexer(pd.MultiIndex.from_arrays([e.global_index, e.layer, e.node_b]))
    parts = F['parts'].set_index(['global_index', 'layer', 'heap_id'])
    Pa = parts.reindex(pd.MultiIndex.from_arrays([e.global_index, e.layer, e.node_a])); Pb = parts.reindex(pd.MultiIndex.from_arrays([e.global_index, e.layer, e.node_b]))
    ra, rb, ca, cb, aa, ab = (Pa.row.to_numpy(float), Pb.row.to_numpy(float), Pa.col.to_numpy(float), Pb.col.to_numpy(float), Pa.area.to_numpy(float), Pb.area.to_numpy(float))
    Xpos = np.stack([ra - rb, ca - cb, np.log(aa) - np.log(ab), ra, rb], 1)
    y = (e.relative_depth == 'a_nearer').astype(int).to_numpy(); groups = np.array([groups_by_image[g] for g in e.global_index])
    A = pc[pa].copy(); A.data = np.log1p(A.data); B = pc[pb].copy(); B.data = np.log1p(B.data)
    res = {}
    for seed in seeds:
        folds = make_folds(groups, 5, seed); oof = {m: np.zeros(len(y)) for m in ('position', 'position+content', 'content_only')}
        for f in np.unique(folds):
            tr = folds != f; te = folds == f
            svd = TruncatedSVD(n_components=k_svd, random_state=0).fit(sparse.vstack([A[tr], B[tr]])); Za = svd.transform(A); Zb = svd.transform(B); Zd = Za - Zb
            Zd = (Zd - Zd[tr].mean(0)) / np.where(Zd[tr].std(0) > 0, Zd[tr].std(0), 1); P = (Xpos - Xpos[tr].mean(0)) / np.where(Xpos[tr].std(0) > 0, Xpos[tr].std(0), 1)
            for m, X in (('position', P), ('position+content', np.hstack([P, Zd])), ('content_only', Zd)):
                oof[m][te] = LogisticRegression(C=1.0, max_iter=2000).fit(X[tr], y[tr]).predict(X[te])
        res[int(seed)] = {m: float(((oof[m] == y)).mean()) for m in oof}
    return dict(layer=layer, n_pairs=int(len(y)), groups=int(len(np.unique(groups))), majority=float(max(y.mean(), 1 - y.mean())), per_seed=res,
                accuracy_mean={m: float(np.mean([res[s][m] for s in res])) for m in res[list(res)[0]]},
                note='qualified depth order (x1.25 band, tiers <= rough) of determined pairs; position baseline includes the lower-in-image rule')


def recoverability(F, layer, groups_by_image, seeds=SEEDS):
    """Cell-level band shares (store, 33x33) from the eight-part spatial family, held out by block."""
    images = F['images']; sp = F['spatial'][F['spatial'].layer == layer].set_index('global_index').reindex(images)
    X = _std(sp[family_columns(F['spatial'])]); X = X[:, np.isfinite(X).all(0)]
    C = F['cells'].set_index('global_index').reindex(images); targets = ['cell_band_near', 'cell_band_30m_transition', 'cell_band_far', 'cell_band_unknown']
    Y = C[targets].to_numpy(float); groups = np.array([groups_by_image[g] for g in images]); res = {}
    part_cols = ['band_near', 'band_30m_transition', 'band_far', 'band_unknown']; direct = sp[part_cols].to_numpy(float)
    res['direct_part_band_vs_cell_band_r2'] = {t: float(1 - ((direct[:, i] - Y[:, i]) ** 2).sum() / ((Y[:, i] - Y[:, i].mean()) ** 2).sum()) for i, t in enumerate(targets)}
    per = {}
    for seed in seeds:
        folds = make_folds(groups, 5, seed); oof = np.zeros_like(Y)
        for f in np.unique(folds):
            tr = folds != f; te = folds == f; best = None
            for a in ALPHAS:
                inner = make_folds(groups[tr], 3, seed + 1); sse = 0
                for g in np.unique(inner):
                    itr = np.flatnonzero(tr)[inner != g]; ite = np.flatnonzero(tr)[inner == g]; sse += ((Ridge(alpha=a).fit(X[itr], Y[itr]).predict(X[ite]) - Y[ite]) ** 2).sum()
                if best is None or sse < best[0]: best = (sse, a)
            oof[te] = Ridge(alpha=best[1]).fit(X[tr], Y[tr]).predict(X[te])
        per[int(seed)] = {t: float(1 - ((oof[:, i] - Y[:, i]) ** 2).sum() / ((Y[:, i] - Y[:, i].mean()) ** 2).sum()) for i, t in enumerate(targets)}
    res['held_out_r2_per_seed'] = per; res['held_out_r2_mean'] = {t: float(np.mean([per[s][t] for s in per])) for t in targets}
    r2cols = [c for c in C.columns if c.endswith('_r2_logd')]
    res['cell_logd_variance_explained'] = {c: dict(median=float(C[c].median()), q10=float(C[c].quantile(.1)), q90=float(C[c].quantile(.9))) for c in r2cols}
    return res


def cross_capture(scenes):
    """Support gate: correspondence must be independent (shared pano base, sequence or place with >= 2 captures)."""
    import re
    base = scenes.sample_key.map(lambda k: re.sub(r'_\d+_\d+$', '', re.sub(r'_face\d(_face\d)?$', '', k)))
    shared_pano = int(base.duplicated(keep=False).sum()); shared_place = int(scenes.place.duplicated(keep=False).sum())
    ok = shared_pano > 0 or shared_place >= 4
    return dict(supported=bool(ok), images_sharing_a_pano_base=shared_pano, images_sharing_a_place=shared_place,
                reason='' if ok else 'no repeated captures in the gallery: every sample_key base and capture badge is unique and at most one place holds two images; a cross-capture consistency test needs images of the same place from independent captures')


def arrangement_sensitivity(F, F_swapped, layer):
    """Distance between an image's spatial family and its content-geometry-swapped version, relative to inter-image distances."""
    images = F['images']
    a = F['spatial'][F['spatial'].layer == layer].set_index('global_index').reindex(images); b = F_swapped['spatial'][F_swapped['spatial'].layer == layer].set_index('global_index').reindex(images)
    cols = family_columns(F['spatial']); A = a[cols].to_numpy(float); B = b[cols].to_numpy(float)
    both = np.isfinite(A).all(0) & np.isfinite(B).all(0); A = A[:, both]; B = B[:, both]; mu = A.mean(0); sd = np.where(A.std(0) > 0, A.std(0), 1); A = (A - mu) / sd; B = (B - mu) / sd
    d_swap = np.sqrt(((A - B) ** 2).sum(1)); n = len(images); D = np.sqrt(((A[:, None] - A[None]) ** 2).sum(-1)); inter = D[np.triu_indices(n, 1)]
    dc = F['composition']['activation'] - F_swapped['composition']['activation']
    return dict(layer=layer, swap_distance_median=float(np.median(d_swap)), inter_image_distance_median=float(np.median(inter)),
                share_swaps_above_inter_median=float((d_swap > np.median(inter)).mean()), composition_max_abs_change=float(abs(dc).max()) if dc.nnz else 0.0,
                note='same composition, another image arrangement: the spatial family must move by an inter-image-scale distance while composition does not move')


def compression(F, layer, groups_by_image, ranks=(4, 8, 16, 32, 64), seeds=SEEDS):
    images = F['images']; comp = F['composition']['activation'].copy(); comp.data = np.log1p(comp.data)
    out = {'composition_svd_retained_variance': {}, 'spatial_pca_retained_variance': {}}
    for k in ranks:
        if k < comp.shape[0]: out['composition_svd_retained_variance'][int(k)] = float(TruncatedSVD(n_components=k, random_state=0).fit(comp).explained_variance_ratio_.sum())
    sp = F['spatial'][F['spatial'].layer == layer].set_index('global_index').reindex(images); X = _std(sp[family_columns(F['spatial'])]); X = X[:, np.isfinite(X).all(0)]
    for k in ranks:
        if k < min(X.shape): out['spatial_pca_retained_variance'][int(k)] = float(PCA(n_components=k, random_state=0).fit(X).explained_variance_ratio_.sum())
    # held-out recovery of the cell band shares from rank-k spatial PCA
    C = F['cells'].set_index('global_index').reindex(images); Y = C[['cell_band_near', 'cell_band_far', 'cell_band_unknown']].to_numpy(float); groups = np.array([groups_by_image[g] for g in images])
    rec = {}
    for k in ranks:
        if k >= min(X.shape): continue
        r2s = []
        for seed in seeds:
            folds = make_folds(groups, 5, seed); oof = np.zeros_like(Y)
            for f in np.unique(folds):
                tr = folds != f; te = folds == f; p = PCA(n_components=k, random_state=0).fit(X[tr]); Z = p.transform(X)
                oof[te] = Ridge(alpha=1.0).fit(Z[tr], Y[tr]).predict(Z[te])
            r2s.append([1 - ((oof[:, i] - Y[:, i]) ** 2).sum() / ((Y[:, i] - Y[:, i].mean()) ** 2).sum() for i in range(Y.shape[1])])
        rec[int(k)] = dict(zip(['near', 'far', 'unknown'], np.mean(r2s, 0).round(4).tolist()))
    out['cell_band_recovery_by_spatial_rank'] = rec
    return out


# ------------------------------------------------------------------------------------------------ Amendment 2: cross-capture consistency and within-image redundancy
def _family_matrix(F, layer, family):
    images = F['images']
    if family == 'composition': return _comp_embed(F['composition']['activation']), images
    d = F[family][F[family].layer == layer].set_index('global_index').reindex(images); X = _std(d[family_columns(F[family])]); return X[:, np.isfinite(X).all(0)], images


def cross_capture_consistency(F, layer, scenes, seeds=SEEDS, n_boot=300, radius_m=100):
    """Places (and 100-m neighbourhoods) with >= 2 images from distinct capture badges: within- vs between-place distance
    ratio per family and the same-place nearest-neighbour rate against chance, with place-bootstrap intervals."""
    from contract import capture_key
    images = F['images']; s = scenes.set_index('global_index').reindex(images); badge = capture_key(s.reset_index()).to_numpy(); place = s.place.to_numpy()
    xy = s[['lv95_easting', 'lv95_northing']].to_numpy(float); n = len(images); out = {}
    def groups_from(labels):
        g = {}
        for i, l in enumerate(labels): g.setdefault(l, []).append(i)
        return {k: v for k, v in g.items() if len(v) >= 2 and len(set(badge[v])) >= 2}
    from scipy.spatial import cKDTree
    nb = cKDTree(xy).query_pairs(radius_m); near_lab = np.arange(n)
    for a, b in nb: near_lab[max(a, b)] = near_lab[min(a, b)]           # union by min index (transitive enough for a diagnostic)
    for gname, labels in (('place', place), (f'within_{radius_m}m', near_lab)):
        groups = groups_from(labels)
        if len(groups) < 10: out[gname] = dict(supported=False, groups=len(groups), reason='fewer than 10 groups with >= 2 images from distinct capture badges'); continue
        member = np.full(n, -1); 
        for k, (g, ii) in enumerate(groups.items()):
            for i in ii: member[i] = k
        rec = dict(supported=True, groups=len(groups), images_in_groups=int((member >= 0).sum()), families={})
        for fam in ('composition', 'spatial', 'relations', 'attention'):
            X, _ = _family_matrix(F, layer, fam); D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)); np.fill_diagonal(D, np.inf)
            inside = np.flatnonzero(member >= 0); nn = D[inside].argmin(1); same = (member[nn] == member[inside]) & (member[inside] >= 0)
            chance = float(np.mean([(np.sum(member == member[i]) - 1) / (n - 1) for i in inside]))
            within = []; between = []
            for k in range(len(groups)):
                ii = np.flatnonzero(member == k); jj = np.flatnonzero(member != k)
                within.append(np.mean([D[a, b] for a in ii for b in ii if a < b])); between.append(D[np.ix_(ii, jj)].mean())
            within = np.asarray(within); between = np.asarray(between); rng = np.random.default_rng(seeds[0]); boots = []; nnb = []
            grp_of = member[inside]
            for _ in range(n_boot):
                pick = rng.integers(0, len(groups), len(groups)); boots.append(within[pick].mean() / between[pick].mean())
                sel = np.concatenate([np.flatnonzero(grp_of == k) for k in pick]); nnb.append(same[sel].mean())
            rec['families'][fam] = dict(within_between_ratio=float(within.mean() / between.mean()), ratio_ci95=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                                        same_group_nn_rate=float(same.mean()), nn_rate_ci95=[float(np.percentile(nnb, 2.5)), float(np.percentile(nnb, 97.5))], chance_rate=chance)
        out[gname] = rec
    out['note'] = 'independent correspondence = same adaptive place (or 100-m neighbourhood) from distinct capture badges; a ratio below 1 and a same-group rate above chance mean the family is more consistent within a place than across places; viewpoint and appearance are not separated here'
    return out


def redundancy(F, layer, groups_by_image, seeds=SEEDS, n_boot=300):
    """Held-out R2 with which composition alone (in-fold SVD) predicts the arrangement targets; controls-free."""
    images = F['images']; sp = F['spatial'][F['spatial'].layer == layer].set_index('global_index').reindex(images); C = F['cells'].set_index('global_index').reindex(images)
    targets = {'cell_band_near': C.cell_band_near, 'cell_band_far': C.cell_band_far, 'cell_band_unknown': C.cell_band_unknown, 'logd_mean': sp.logd_mean, 'corr_row_depth': sp.corr_row_depth,
               'depth_order_determined_share': F['relations'][F['relations'].layer == layer].set_index('global_index').reindex(images).depth_order_determined_share}
    comp = F['composition']['activation']; groups = np.array([groups_by_image[g] for g in images]); res = {}
    for name, y in targets.items():
        y = y.to_numpy(float); ok = np.isfinite(y)
        if ok.sum() < 50: res[name] = dict(supported=False, reason=f'{int(ok.sum())} observed values'); continue
        idx = np.flatnonzero(ok); yv = y[ok]; gv = groups[ok]; per = []; oofs = []
        for seed in seeds:
            folds = make_folds(gv, 5, seed); oof = np.zeros(len(idx))
            for f in np.unique(folds):
                tr = idx[folds != f]; te = idx[folds == f]; prep = Prep(['composition'], {}, comp, 32).fit(tr, images); Xtr = prep.transform(tr, images); Xte = prep.transform(te, images)
                best = None
                for a in ALPHAS:
                    inner = make_folds(gv[folds != f], 3, seed + 1); sse = 0
                    for g in np.unique(inner):
                        itr = tr[inner != g]; ite = tr[inner == g]; sse += ((Ridge(alpha=a).fit(Xtr[inner != g], y[itr]).predict(Xtr[inner == g]) - y[ite]) ** 2).sum()
                    if best is None or sse < best[0]: best = (sse, a)
                oof[folds == f] = Ridge(alpha=best[1]).fit(Xtr, y[tr]).predict(Xte)
            per.append(float(1 - ((oof - yv) ** 2).sum() / ((yv - yv.mean()) ** 2).sum())); oofs.append(oof)
        rng = np.random.default_rng(seeds[0]); ug = np.unique(gv); boots = []
        for _ in range(n_boot):
            pick = rng.choice(ug, len(ug), replace=True); sel = np.concatenate([np.flatnonzero(gv == g) for g in pick])
            boots.append(1 - ((oofs[0][sel] - yv[sel]) ** 2).sum() / ((yv[sel] - yv[sel].mean()) ** 2).sum())
        res[name] = dict(supported=True, n=int(ok.sum()), r2_per_seed=per, r2_mean=float(np.mean(per)), r2_ci95_seed0=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))])
    res['note'] = 'the share of arrangement variance recoverable from content alone; 1 - R2 is the part the configuration families carry that composition does not'
    return res
