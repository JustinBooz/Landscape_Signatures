"""Registered tests of experiment 1 (v2/place_representation_experiment1_registration_20260930.md), run on held-out folds.
Every statistic carries its control and a block-bootstrap interval; nothing here is a claim about perception.
"""
import numpy as np, torch
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.decomposition import PCA
from train import encode, batch_tensors, losses, sample_masks, N_CELLS, ORDERED
from model import range_weights
from patterns import PatternDictionary, relational_summary, nuisance_matrix


def _boot(values, groups, stat, n=300, seed=0):
    rng = np.random.default_rng(seed); ug = np.unique(groups); idx = {g: np.flatnonzero(groups == g) for g in ug}; out = []
    for _ in range(n):
        pick = rng.choice(ug, len(ug), replace=True); sel = np.concatenate([idx[g] for g in pick]); out.append(stat(sel))
    out = np.asarray(out, float); out = out[np.isfinite(out)]
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))] if len(out) else [None, None]


def _inter_median(Z, max_n=1000, seed=0):
    """Median inter-image code distance on a random sample of at most max_n images (no all-pairs matrix at city scale)."""
    from scipy.spatial.distance import pdist
    n = len(Z); sel = np.random.default_rng(seed).choice(n, min(n, max_n), replace=False) if n > max_n else np.arange(n)
    D = pdist(Z[sel].astype(np.float64)); return float(np.median(D)), int(len(sel))


def sensitivity(model, T, idx, vocab, device, groups, which='within_image'):
    """Arrangement (within-image permutation of positions + geometry) or content sensitivity: code distance relative to the
    inter-image median; share of images whose code moves beyond that median."""
    base = encode(model, T, idx, vocab, device)['image']; alt = encode(model, T, idx, vocab, device, scramble=which)['image']
    med, n_med = _inter_median(base); d = np.linalg.norm(base - alt, axis=1); share = d > med
    return dict(kind=which, median_ratio=float(np.median(d) / med) if med > 0 else None, share_above_inter_median=float(share.mean()), ci95=_boot(share, groups, lambda s: share[s].mean()), n=int(len(idx)), inter_median_sample=n_med)


def invariance(model, T, idx, vocab, device, seed=0):
    """Token order: permuting the 64 token slots of an image must not change the image latent (masks permute with them)."""
    base = encode(model, T, idx[:min(64, len(idx))], vocab, device)['image']; rng = np.random.default_rng(seed); worst = 0.0
    for i in idx[:min(64, len(idx))]:
        b = batch_tensors(T, np.array([i]), vocab, device); perm = torch.from_numpy(rng.permutation(N_CELLS)).to(device)
        bp = {k: (v[:, perm] if torch.is_tensor(v) and v.dim() >= 2 and v.shape[1] == N_CELLS else v) for k, v in b.items()}
        with torch.no_grad(): out = model(bp)
        worst = max(worst, float(np.abs(out['image'].cpu().numpy()[0] - base[list(idx[:64]).index(i)]).max()))
    return dict(max_abs_change=worst, passed=bool(worst < 1e-4))


@torch.no_grad()
def observed_vs_typical(model, T, idx, vocab, device, rate=0.3, seed=0):
    """Recovery of withheld evidence by the masked heads under the TRAINED schemes (B: positions withheld, geometry visible;
    C: geometry withheld, positions visible) against the prior head (positions and geometry withheld everywhere): the gap is
    the evidence that the code holds the OBSERVED arrangement rather than a content-conditioned typical one."""
    rng = np.random.default_rng(seed); res = {m: dict(pos_acc=[], pos_dist=[], logd_mae=[]) for m in ('masked', 'prior')}
    for s in range(0, len(idx), 64):
        ii = idx[s:s + 64]; b = batch_tensors(T, ii, vocab, device); e = b['e_cell']; u = (torch.from_numpy(rng.random(e.shape)).to(device) < rate) & e
        outB = model(b, m_position=u); outC = model(b, m_geometry=u); outP = model(b, prior=True)
        for mode, oB, oC in (('masked', outB, outC), ('prior', outP, outP)):
            h = oB['cells_ctx'][u]; pp = model.h_position(h).argmax(-1); tgt = b['cell_index'][u]
            res[mode]['pos_acc'].append((pp == tgt).float().cpu().numpy()); res[mode]['pos_dist'].append((torch.abs(pp // 8 - tgt // 8) + torch.abs(pp % 8 - tgt % 8)).float().cpu().numpy())
            g = model.h_geometry(oC['cells_ctx'][u])[:, 0]; ld = b['logd'][u]; v = torch.isfinite(ld); res[mode]['logd_mae'].append(torch.abs(g[v] - ld[v]).cpu().numpy())
    out = {m: {k: float(np.concatenate(v).mean()) if len(v) else None for k, v in d.items()} for m, d in res.items()}
    out['gap'] = {k: out['masked'][k] - out['prior'][k] if out['masked'][k] is not None and out['prior'][k] is not None else None for k in out['masked']}
    out['note'] = 'gap = masked - prior: negative is better for pos_dist and logd_mae, positive is better for pos_acc'
    return out


def local_retention(enc_tr, enc_va, T, tr, va, alpha=1.0, relational=None):
    """Recover cell-level depth structure and band shares from the IMAGE latent alone (ridge fitted on training images)."""
    def targets(idx):
        ld = T['logd'][idx]; e = T['e_cell'][idx]; return dict(band_shares=T['band_shares'][idx], logd_grid=np.where(np.isfinite(ld) & e, ld, np.nan), unknown_grid=(~np.isfinite(ld) & e).astype(float))
    ytr, yva = targets(tr), targets(va); out = {}
    for name in ('band_shares', 'unknown_grid'):
        m = Ridge(alpha=alpha).fit(enc_tr, ytr[name]); p = m.predict(enc_va); y = yva[name]; out[name] = float(1 - ((p - y) ** 2).sum() / ((y - y.mean(0)) ** 2).sum())
    y = ytr['logd_grid']; ok = np.isfinite(y); ymean = np.nanmean(y, 0); yf = np.where(ok, y, ymean)
    m = Ridge(alpha=alpha).fit(enc_tr, yf); p = m.predict(enc_va); yv = yva['logd_grid']; okv = np.isfinite(yv)
    out['logd_grid'] = float(1 - ((p - np.where(okv, yv, 0)) ** 2)[okv].sum() / ((yv - np.nanmean(yv)) ** 2)[okv].sum()) if okv.any() else None
    if relational is not None:                                              # qualified relations: the measured relational summary (touch / nearer / occlusion / attention by range pair)
        m = Ridge(alpha=alpha).fit(enc_tr, relational[tr]); p = m.predict(enc_va); y = relational[va]; out['relational_summary'] = float(1 - ((p - y) ** 2).sum() / ((y - y.mean(0)) ** 2).sum())
        det = np.array([(T['rel_depth'][i] >= 0).sum() and ((T['rel_depth'][i] == 0) | (T['rel_depth'][i] == 1)).sum() / max((T['rel_depth'][i] >= 0).sum(), 1) for i in range(len(T['global_index']))], float)
        m = Ridge(alpha=alpha).fit(enc_tr, det[tr]); p = m.predict(enc_va); y = det[va]; out['determined_depth_order_share'] = float(1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()) if y.std() > 0 else None
    return out


def recurrence(T, cache, tr, va, groups_va, enc_tr=None, enc_va=None, K=16, seed=0, S=None, frozen=None):
    """Held-out reconstruction of the relational summary by a K-pattern dictionary fitted on training rows, with provider /
    missingness regressed out, against a composition-only dictionary (cell content shares only) of the same K. S: the
    precomputed relational summary (computed once per population). frozen: dictionaries fitted elsewhere (cross-city transfer),
    applied unchanged to the held-out rows; the fitted dictionaries are returned under 'dictionaries' for saving."""
    S = relational_summary(T, cache) if S is None else S; Z = nuisance_matrix(cache)
    ids = T['atom_ids_raw']; act = T['atom_act']; e = T['e_cell']; n = len(S)
    flat = ids[e]; flat = flat[flat >= 0]; top = np.bincount(flat, minlength=32768); vocab_top = np.argsort(-top)[:512]; col = np.full(32768, -1); col[vocab_top] = np.arange(512)
    comp = np.zeros((n, 512), np.float32)
    for i in range(n):
        ci = ids[i][e[i]].ravel(); ca = act[i][e[i]].ravel(); ok = ci >= 0; c = col[ci[ok]]; m = c >= 0; np.add.at(comp[i], c[m], ca[ok][m])
    comp = comp / np.maximum(comp.sum(1, keepdims=True), 1e-9)        # composition-only summary: activation shares over the 512 most frequent atoms (same K as the relational dictionary)
    out = {}
    d = PatternDictionary(K, seed).fit(S[tr], Z[tr]); r = d.transform(S[va], Z[va]); out['relational'] = dict(held_out_r2=float(r['reconstruction_r2']), remainder_median=float(np.median(r['remainder'])), usage=d.usage(r['weights']).round(4).tolist(), K_used=d.K_used)
    comp_S = comp
    dc = PatternDictionary(K, seed).fit(comp_S[tr], Z[tr]); rc = dc.transform(comp_S[va], Z[va]); out['composition_only'] = dict(held_out_r2=float(rc['reconstruction_r2']), K_used=dc.K_used)
    # does composition expression predict the relational expression? (recurrence beyond content = 1 - that)
    ec_tr = dc.transform(comp_S[tr], Z[tr])['expression']; er_tr = d.transform(S[tr], Z[tr])['expression']
    m = Ridge(alpha=1.0).fit(ec_tr, er_tr); p = m.predict(rc['expression']); y = r['expression']
    out['relational_expression_explained_by_composition_r2'] = float(1 - ((p - y) ** 2).sum() / ((y - y.mean(0)) ** 2).sum())
    # the registered comparator: held-out reconstruction of the RELATIONAL summary from a composition-only K-pattern code (and from
    # the full 512 composition shares), on the same nuisance-regressed target as the relational dictionary
    R_tr = S[tr] - d.reg.predict(Z[tr]); R_va = S[va] - d.reg.predict(Z[va]); den = ((R_va - R_va.mean(0)) ** 2).sum()
    for name, Xtr, Xva in (('composition_only', ec_tr, rc['expression']), ('composition_512', comp_S[tr], comp_S[va])):
        m = Ridge(alpha=1.0).fit(Xtr, R_tr); p = m.predict(Xva); out.setdefault(name, {})['relational_r2'] = float(1 - ((p - R_va) ** 2).sum() / den)
    dicts = dict(relational=d, composition_only=dc)
    if enc_tr is not None:
        dl = PatternDictionary(K, seed).fit(enc_tr, Z[tr]); rl = dl.transform(enc_va, Z[va]); out['latent'] = dict(held_out_r2=float(rl['reconstruction_r2']), remainder_median=float(np.median(rl['remainder']))); dicts['latent'] = dl
        rl_tr = dl.transform(enc_tr, Z[tr])                              # retention from the pattern mixture alone (K weights) and from the residual: what a pattern-only code loses
        out['latent']['retention_mixture_only'] = local_retention(rl_tr['weights'], rl['weights'], T, tr, va)
        out['latent']['retention_residual_only'] = local_retention(rl_tr['residual'], rl['residual'], T, tr, va)
    if frozen:                                                           # dictionaries fitted on another city, applied unchanged
        for name, X in (('relational', S), ('composition_only', comp_S), ('latent', enc_va if enc_va is not None else None)):
            if name in frozen and X is not None:
                rf = frozen[name].transform(X[va] if name != 'latent' else X, Z[va]); out[name + '_frozen'] = dict(held_out_r2=float(rf['reconstruction_r2']), remainder_median=float(np.median(rf['remainder'])), K_used=frozen[name].K_used)
    out['K'] = K; out['dictionaries'] = dicts; return out


def compression(enc_tr, enc_va, T, tr, va, ranks=(8, 16, 32)):
    out = {}
    for k in ranks:
        if k >= enc_tr.shape[1]: continue
        p = PCA(n_components=k, random_state=0).fit(enc_tr); out[int(k)] = dict(retained_variance=float(p.explained_variance_ratio_.sum()), retention=local_retention(p.transform(enc_tr), p.transform(enc_va), T, tr, va))
    return out

def cross_capture_persistence(enc, capture_codes, kind, groups, n_boot=300, seed=0):
    """Same-capture pairs (Mapillary sequence where derivable) against same-block different-capture pairs: cosine similarity of
    image latents, with capture-level bootstrap. Supported only where >= 20 captures hold >= 2 images. No viewpoint invariance
    is demanded; a ratio above 1 means captures are more self-similar than their surroundings."""
    Z = enc / np.maximum(np.linalg.norm(enc, axis=1, keepdims=True), 1e-9); caps = np.asarray(capture_codes); groups = np.asarray(groups)
    seq_caps = [c for c in np.unique(caps[np.asarray(kind) == 'sequence']) if (caps == c).sum() >= 2]
    if len(seq_caps) < 20: return dict(supported=False, captures_with_pairs=len(seq_caps), reason='fewer than 20 sequences with >= 2 images')
    rng = np.random.default_rng(seed); within = {}; between = {}
    order = np.argsort(caps, kind='stable'); starts = {c: (lo, hi) for c, lo, hi in zip(*np.unique(caps[order], return_index=True), np.searchsorted(caps[order], np.unique(caps), side='right'))}
    for c in seq_caps:
        lo, hi = starts[c]; ii = order[lo:hi]; g = groups[ii[0]]; jj = np.flatnonzero((groups == g) & (caps != c)); m = len(ii)
        Gm = Z[ii] @ Z[ii].T; within[c] = float((Gm.sum() - np.trace(Gm)) / (m * (m - 1))); between[c] = float((Z[ii] @ Z[jj].T).mean()) if len(jj) else np.nan
    w = np.array([within[c] for c in seq_caps]); b = np.array([between[c] for c in seq_caps]); ok = np.isfinite(b); boots = []
    for _ in range(n_boot):
        pick = rng.integers(0, ok.sum(), ok.sum()); boots.append(w[ok][pick].mean() / b[ok][pick].mean())
    return dict(supported=True, captures=len(seq_caps), captures_with_block_comparison=int(ok.sum()), within_similarity=float(w.mean()), between_similarity=float(b[ok].mean()), ratio=float(w.mean() / b[ok].mean()), ratio_ci95=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))])
