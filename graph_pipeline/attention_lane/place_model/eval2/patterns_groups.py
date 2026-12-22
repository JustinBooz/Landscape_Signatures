"""Independent-group pattern replication (directive 2026-10-01 10:49, item 2; registration Addendum 3). The inner-train 500 m
blocks are split into two disjoint groups (every photograph's pairs stay in one group); a pattern dictionary is fitted on each
group independently; the two are compared on the SHARED outer-test pairs by Hungarian-matched decoder cosine and by the
agreement of their active-pattern sets after matching (Jaccard). Fitting repeatability (same group, two seeds) is reported
separately from independent recurrence (two groups). Control: the same on composition-preserving arrangement-reassigned pair
latents (positions and geometry permuted within each image before the pair latents are formed; content fixed). Three fixed seeds.
"""
import json, time
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from . import relations as RL
from .patterns2 import _fit, _encode, hungarian_stability, pair_latents
from .train2 import encode_all


GROUP_SEED = dict(g1=11, g2=23)   # fixed: Python's hash() of a str changes per process (PYTHONHASHSEED), so the earlier group samples were not reproducible


def common_space(W, sd_own, sd_pool):
    """Decoder rows live in the fitting group's standardised space (x_std = (x - mu_g) / sd_g). A direction w there is the raw
    direction w * sd_g, and in the pooled standardisation w * sd_g / sd_pool: the two groups' decoders are compared after this map."""
    return W * (np.asarray(sd_own) / np.asarray(sd_pool))[None, :]


def match_components(W1, W2):
    A = W1 / (np.linalg.norm(W1, axis=1, keepdims=True) + 1e-9); B = W2 / (np.linalg.norm(W2, axis=1, keepdims=True) + 1e-9); C = A @ B.T; r, c = linear_sum_assignment(-C); return r, c, float(C[r, c].mean())


def activation_agreement(Z1, Z2, r, c):
    """Jaccard of active sets on the same pairs after matching dictionary 1's pattern r[i] with dictionary 2's pattern c[i]."""
    a = Z1[:, r] > 0; b = Z2[:, c] > 0; inter = (a & b).sum(1); union = (a | b).sum(1); ok = union > 0; return float(np.mean(inter[ok] / union[ok])) if ok.any() else float('nan')


def split_blocks(blocks_train, seed):
    rng = np.random.default_rng(seed); ub = np.unique(blocks_train); rng.shuffle(ub); g1 = set(ub[: len(ub) // 2].tolist()); return np.array([b in g1 for b in blocks_train])


def run(model, T, sets, feats, table, encodings, vocab, device, blocks_all, seed=0, m=256, k=8, epochs=30, max_pairs=200000, seeds=(0, 1, 2), log=print):
    t0 = time.time(); n = T['e_cell'].shape[0]
    P = np.zeros((n, 8, encodings['test']['parts'].shape[-1]), np.float32)
    for s in ('train', 'val', 'test'): P[sets[s]] = encodings[s]['parts']
    X_all, both_all = pair_latents(P, feats, table); d = X_all.shape[-1]
    # composition-preserving arrangement reassignment: encode with positions + geometry permuted within each image, content fixed
    P_arr = P.copy()
    for s in ('train', 'test'): P_arr[sets[s]] = encode_all(model, T, sets[s], vocab, device, scramble='within_image')['parts']
    X_arr, _ = pair_latents(P_arr, feats, table)
    def rows(X, sel): return X[sel].reshape(-1, d), both_all[sel].reshape(-1)
    tr = sets['train']; te = sets['test']; Xte, bte = rows(X_all, te); Xte_arr, _ = rows(X_arr, te)
    out = dict(version=2, note='fixed group seeds; decoders compared in the pooled inner-train standardisation (review 2026-10-02 item 4)', m=m, k=k, epochs=epochs, seeds=list(seeds), n_test_pairs=int(bte.sum()), per_seed=[])
    for sd in seeds:
        g1 = split_blocks(blocks_all[tr], sd); groups = dict(g1=tr[g1], g2=tr[~g1]); rec = dict(seed=sd, n_rows=dict(g1=int(g1.sum()), g2=int((~g1).sum())))
        fits = {}
        for which, X in (('observed', X_all), ('arrangement_reassigned', X_arr)):
            dicts = {}
            Xp, bp = rows(X, tr); Xp = Xp[bp]; kp = np.random.default_rng(5000 + sd).choice(len(Xp), min(2 * max_pairs, len(Xp)), replace=False); sd_pool = Xp[kp].std(0) + 1e-6; del Xp   # pooled inner-train scale: the common feature space of the decoder comparison
            for gname, rows_g in groups.items():
                Xg, bg = rows(X, rows_g); Xg = Xg[bg]; rng = np.random.default_rng(1000 * sd + GROUP_SEED[gname]); keep = rng.choice(len(Xg), min(max_pairs, len(Xg)), replace=False); mu = Xg[keep].mean(0); sdv = Xg[keep].std(0) + 1e-6
                p, _ = _fit((Xg[keep] - mu) / sdv, m, k, sd, device, epochs); dicts[gname] = dict(p=p, mu=mu, sd=sdv)
            # repeatability: group 1 refitted with another seed on the same rows
            Xg, bg = rows(X, groups['g1']); Xg = Xg[bg]; rng = np.random.default_rng(1000 * sd + 7); keep = rng.choice(len(Xg), min(max_pairs, len(Xg)), replace=False); mu = Xg[keep].mean(0); sdv = Xg[keep].std(0) + 1e-6
            p_rep, _ = _fit((Xg[keep] - mu) / sdv, m, k, sd + 100, device, epochs); dicts['g1_repeat'] = dict(p=p_rep, mu=mu, sd=sdv)
            Xt = Xte if which == 'observed' else Xte_arr; Xt = Xt[bte]
            Z = {g_: _encode(dd['p'], (Xt - dd['mu']) / dd['sd'], device) for g_, dd in dicts.items()}
            W = {g_: common_space(dd['p']['W_dec'].detach().cpu().numpy(), dd['sd'], sd_pool) for g_, dd in dicts.items()}
            r12, c12, cos12 = match_components(W['g1'], W['g2']); r11, c11, cos11 = match_components(W['g1'], W['g1_repeat']); null = hungarian_stability(W['g1'], W['g2'], seed=sd)['null_mean']
            fits[which] = dict(independent_groups=dict(matched_cosine=cos12, activation_jaccard=activation_agreement(Z['g1'], Z['g2'], r12, c12)), repeatability_same_group=dict(matched_cosine=cos11, activation_jaccard=activation_agreement(Z['g1'], Z['g1_repeat'], r11, c11)), null_matched_cosine=null)
        rec.update(fits); rec['recurrence_exceeds_control'] = bool(fits['observed']['independent_groups']['matched_cosine'] > fits['arrangement_reassigned']['independent_groups']['matched_cosine'] and fits['observed']['independent_groups']['activation_jaccard'] > fits['arrangement_reassigned']['independent_groups']['activation_jaccard'])
        out['per_seed'].append(rec); log(f"  seed {sd}: groups cosine {fits['observed']['independent_groups']['matched_cosine']:.3f} jaccard {fits['observed']['independent_groups']['activation_jaccard']:.3f} | repeat {fits['observed']['repeatability_same_group']['matched_cosine']:.3f} | control cosine {fits['arrangement_reassigned']['independent_groups']['matched_cosine']:.3f} jaccard {fits['arrangement_reassigned']['independent_groups']['activation_jaccard']:.3f} | null {fits['observed']['null_matched_cosine']:.3f}")
    out['rule_recurrence_supported_on_every_seed'] = all(r['recurrence_exceeds_control'] for r in out['per_seed']); out['seconds'] = time.time() - t0; return out
