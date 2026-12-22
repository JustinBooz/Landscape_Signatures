"""What the provider signal represents (directive 2026-10-01 10:49, item 3; registration Addendum 3). On a finished run: (1) provider
predictability from the pattern profile, the scene code and the content bag (logistic, inner train -> outer test, balanced
accuracy, with the majority rate); (2) pattern survival across providers: within outer-test 500 m blocks that hold >= 2 providers,
the cosine between the mean pattern profiles of different providers against the cosine between random halves of the same
provider in the same blocks (bootstrapped over blocks); per pattern, the share of its activation mass carried by each provider
within mixed blocks, against the providers' share of pairs there (patterns whose within-block provider concentration ratio stays
below 3 'survive' the provider change; the others remain confounded with the provider in those blocks). Nothing is removed by rule.
"""
import time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from . import boot as BT
from .patterns2 import _encode, pair_latents, image_profile


def run(T, sets, feats, table, encodings, c, blocks_all, pat_params, device, seed=0, log=print):
    t0 = time.time(); rng = np.random.default_rng(seed); n = T['e_cell'].shape[0]; tr, te = sets['train'], sets['test']
    P = np.zeros((n, 8, encodings['test']['parts'].shape[-1]), np.float32)
    for s in ('train', 'val', 'test'): P[sets[s]] = encodings[s]['parts']
    X_all, both_all = pair_latents(P, feats, table); npairs = X_all.shape[1]; mu, sd = pat_params['mu'], pat_params['sd']
    def profile(idx):
        X = X_all[idx].reshape(-1, X_all.shape[-1]); b = both_all[idx].reshape(-1); Z = np.zeros((len(X), pat_params['p']['W_dec'].shape[0]), np.float32); Z[b] = _encode(pat_params['p'], (X[b] - mu) / sd, device); return image_profile(Z, b, len(idx), npairs)
    prof_tr, prof_te = profile(tr), profile(te); code_tr = np.concatenate([encodings['train']['image']]); code_te = encodings['test']['image']
    def bag(idx):
        ids = T['atom_ids_raw'][idx]; e = T['e_cell'][idx]; B = np.zeros((len(idx), 2048), np.float32)
        for i in range(len(idx)): v = ids[i][e[i]].ravel(); v = v[v >= 0] % 2048; B[i] = np.bincount(v, minlength=2048) / max(len(v), 1)
        return B
    ytr = c['source'][tr].astype(str); yte = c['source'][te].astype(str); out = dict(predictability={}, n_test=int(len(te)))
    if len(np.unique(ytr)) >= 2:
        maj = np.unique(ytr)[np.argmax(np.bincount(np.unique(ytr, return_inverse=True)[1]))]; out['predictability']['majority_rate'] = float(np.mean(yte == maj))
        for nm, (A, B) in dict(pattern_profile=(prof_tr, prof_te), scene_code=(code_tr, code_te), content_bag=(bag(tr), bag(te))).items():
            m_ = A.mean(0); s_ = A.std(0) + 1e-6; lr = LogisticRegression(max_iter=300, class_weight='balanced').fit((A - m_) / s_, ytr); pr = lr.predict((B - m_) / s_); out['predictability'][nm] = dict(balanced_accuracy=float(balanced_accuracy_score(yte, pr)), accuracy=float((pr == yte).mean()))
    # survival across providers within mixed blocks of the outer test
    blk = blocks_all[te]; src = yte; mixed = [b for b in np.unique(blk) if len(np.unique(src[blk == b])) >= 2]; cross = []; within = []; cross_blocks = []
    for b in mixed:
        ii = np.flatnonzero(blk == b); provs = np.unique(src[ii])
        means = {p: prof_te[ii][src[ii] == p].mean(0) for p in provs}
        for x in range(len(provs)):
            for y in range(x + 1, len(provs)):
                u, v = means[provs[x]], means[provs[y]]; cross.append(float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9))); cross_blocks.append(b)
        for p in provs:
            jj = ii[src[ii] == p]
            if len(jj) >= 4: h = rng.permutation(jj); u, v = prof_te[h[: len(h) // 2]].mean(0), prof_te[h[len(h) // 2:]].mean(0); within.append(float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9)))
    out['survival'] = dict(mixed_blocks=len(mixed), cross_provider_profile_cosine=float(np.mean(cross)) if cross else None, within_provider_split_cosine=float(np.mean(within)) if within else None, n_cross_pairs=len(cross), n_within=len(within))
    if cross: out['survival']['cross_provider_cosine_block_ci'] = BT.block_bootstrap(np.array(cross), np.array(cross_blocks), seed=seed) if hasattr(BT, 'block_bootstrap') else None
    # per pattern: provider concentration within mixed blocks
    if mixed:
        mm = np.isin(blk, mixed); Pm = prof_te[mm]; sm = src[mm]; provs = np.unique(sm); share = np.array([np.mean(sm == p) for p in provs]); conc = []
        for j in range(Pm.shape[1]):
            w = Pm[:, j]; tot = w.sum()
            if tot <= 0 or (w > 0).sum() < 30: conc.append(np.nan); continue
            by = np.array([w[sm == p].sum() for p in provs]) / tot; conc.append(float((by / np.maximum(share, 1e-9)).max()))
        conc = np.array(conc); out['per_pattern'] = dict(scored=int(np.isfinite(conc).sum()), survive_ratio_below_3=float(np.nanmean(conc < 3.0)) if np.isfinite(conc).any() else None, confounded_ratio_ge_3=float(np.nanmean(conc >= 3.0)) if np.isfinite(conc).any() else None, median_ratio=float(np.nanmedian(conc)) if np.isfinite(conc).any() else None, providers=provs.tolist(), provider_shares_in_mixed_blocks=share.tolist())
    out['seconds'] = time.time() - t0; return out


def code_only(enc, c, sets, blocks_all, seed=0):
    """Provider read-outs that need no pattern layer (review 2026-10-02 item 5): provider balanced accuracy from the scene code
    (logistic, inner train -> outer test) and, within outer-test blocks holding >= 2 providers, the cosine between different
    providers' mean scene codes against random halves of one provider (codes centred on the inner-train mean)."""
    rng = np.random.default_rng(seed); tr, te = sets['train'], sets['test']; A = enc['train']['image']; B = enc['test']['image']; mu = A.mean(0); sd = A.std(0) + 1e-6
    ytr = c['source'][tr].astype(str); yte = c['source'][te].astype(str); u, inv = np.unique(ytr, return_inverse=True); maj = u[np.argmax(np.bincount(inv))]
    lr = LogisticRegression(max_iter=300, class_weight='balanced').fit((A - mu) / sd, ytr); pr = lr.predict((B - mu) / sd)
    out = dict(majority_rate=float(np.mean(yte == maj)), scene_code=dict(balanced_accuracy=float(balanced_accuracy_score(yte, pr)), accuracy=float((pr == yte).mean())))
    Bc = B - mu; blk = blocks_all[te]; cross = []; cross_blocks = []; within = []; cos = lambda a, b: float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
    for b_ in np.unique(blk):
        ii = np.flatnonzero(blk == b_); provs = np.unique(yte[ii])
        if len(provs) < 2: continue
        means = {p_: Bc[ii][yte[ii] == p_].mean(0) for p_ in provs}
        for x in range(len(provs)):
            for y in range(x + 1, len(provs)): cross.append(cos(means[provs[x]], means[provs[y]])); cross_blocks.append(b_)
        for p_ in provs:
            jj = ii[yte[ii] == p_]
            if len(jj) >= 4: h = rng.permutation(jj); within.append(cos(Bc[h[: len(h) // 2]].mean(0), Bc[h[len(h) // 2:]].mean(0)))
    out['mixed_blocks'] = int(len(set(cross_blocks))); out['cross_provider_code_cosine'] = BT.block_bootstrap(np.array(cross), np.array(cross_blocks), seed=seed) if cross else None; out['within_provider_split_cosine'] = float(np.mean(within)) if within else None
    return out
