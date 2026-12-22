"""Recurring relational patterns (directive 2026-09-30 23:37, priorities 3 / 4): an OVERLAPPING sparse dictionary over the
encoder's directed pair latents ([p_a, p_b, p_a*p_b, p_a-p_b] for the 56 ordered part pairs), fitted with the certified
BatchTopK SAE (`interrogation.sae.fit_sae`) on inner-train pairs only; each pair expresses up to k patterns at once and keeps its
residual (pair latent minus the reconstruction). Nothing is clustered into types.
Tests, all on the outer test (held-out 500 m blocks, sequence-buffered):
  reproduction     held-out FVU vs inner-val FVU; a pattern's held-out support (share of test pairs where it is active)
  overlap          patterns per active pair, share of pairs with >= 2 patterns, co-activation
  provider/camera  per pattern: activation concentration in one provider (share of its active pairs from its top provider vs
                   that provider's share of all pairs); an image-level probe provider <- pattern profile vs <- content bag
  repeated frames  activation-profile similarity within a capture sequence vs across sequences at matched block
  content-arrangement dependence
                   Jaccard of active pattern sets between a scene and its arrangement-reassigned twin (positions + geometry
                   permuted among E cells, content fixed), its content-replaced twin (partner's content on the scene's
                   arrangement) and its geometry-replaced twin; patterns that survive arrangement reassignment intact encode
                   content, patterns that survive content replacement encode arrangement alone; the dependence index is the
                   share of patterns whose activation depends on BOTH (drops under both twins)
  residual         depth-relation probe from the residual vs from the pattern code (what the patterns do not explain)
  stability        Hungarian-matched decoder cosine between two independent training halves vs a null of random atoms
"""
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parents[1])); sys.path.insert(0, str(Path(__file__).parents[3]))
from . import boot as BT
from . import relations as RL
from .train2 import encode_all


def _fit(X, m, k, seed, device, epochs, batch=1024):
    from interrogation import sae as SAE
    p, rep = SAE.fit_sae(np.ascontiguousarray(X, np.float32), dict_size=m, k=k, epochs=epochs, batch=batch, seed=seed, device=device, verbose=False)   # the certified fitter warms up over 400 steps: callers give it >= ~1,000 steps
    return p, rep


def _encode(p, X, device, batch=8192):
    import torch
    from interrogation import sae as SAE
    out = np.zeros((len(X), p['W_dec'].shape[0]), np.float32)
    with torch.no_grad():
        for s in range(0, len(X), batch):
            z = SAE.sae_encode(p, torch.from_numpy(np.ascontiguousarray(X[s:s + batch], np.float32)).to(device)); out[s:s + batch] = z.cpu().numpy()
    return out


def _decode(p, Z, device, batch=8192):
    import torch
    from interrogation import sae as SAE
    out = np.zeros((len(Z), p['W_dec'].shape[1]), np.float32)
    with torch.no_grad():
        for s in range(0, len(Z), batch): out[s:s + batch] = SAE.sae_decode(p, torch.from_numpy(Z[s:s + batch]).to(device)).cpu().numpy()
    return out


def fvu(X, Xh): return float(((X - Xh) ** 2).sum() / max(((X - X.mean(0)) ** 2).sum(), 1e-9))


def pair_latents(enc_parts, feats, table):
    return RL.pair_feature_sets(feats, table, latents=enc_parts)['full'], RL.pair_feature_sets(feats, table)['both']


def image_profile(Z, both, n_img, n_pairs):
    """Per-image pattern profile: max activation over its existing pairs (n_img, m)."""
    Zi = Z.reshape(n_img, n_pairs, -1); Bi = both.reshape(n_img, n_pairs); prof = np.where(Bi[..., None], Zi, 0).max(1); return prof


def hungarian_stability(W1, W2, seed=0, n_null=20):
    from scipy.optimize import linear_sum_assignment
    def matched(A, B):
        A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9); B = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-9); C = A @ B.T; r, c = linear_sum_assignment(-C); return float(C[r, c].mean())
    obs = matched(W1, W2); rng = np.random.default_rng(seed); null = [matched(W1, rng.standard_normal(W2.shape)) for _ in range(n_null)]
    return dict(matched_cosine=obs, null_mean=float(np.mean(null)), null_max=float(np.max(null)))


def run(model, T, sets, feats, table, encodings, vocab, device, c, blocks_all, seed=0, m=256, k=8, epochs=30, max_train_pairs=400000, log=print):
    t0 = time.time(); n = len(c['global_index']); rng = np.random.default_rng(seed)
    P = np.zeros((n, 8, encodings['test']['parts'].shape[-1]), np.float32)
    for s in ('train', 'val', 'test'): P[sets[s]] = encodings[s]['parts']
    X_all, both_all = pair_latents(P, feats, table); n_pairs = X_all.shape[1]; d = X_all.shape[-1]
    def rows(sel): return X_all[sel].reshape(-1, d), both_all[sel].reshape(-1)
    Xtr, btr = rows(sets['train']); Xva, bva = rows(sets['val']); Xte, bte = rows(sets['test'])
    mu = Xtr[btr].mean(0); sd = Xtr[btr].std(0) + 1e-6; Ztr_in = (Xtr[btr] - mu) / sd
    keep = rng.choice(len(Ztr_in), min(max_train_pairs, len(Ztr_in)), replace=False); p, rep = _fit(Ztr_in[keep], m, k, seed, device, epochs)
    out = dict(m=m, k=k, epochs=epochs, n_train_pairs=int(len(keep)), fit_report={kk: v for kk, v in rep.items() if isinstance(v, (int, float, str))})
    # reproduction on held-out blocks
    Zva = _encode(p, (Xva[bva] - mu) / sd, device); Zte = _encode(p, (Xte[bte] - mu) / sd, device)
    out['fvu'] = dict(inner_val=fvu((Xva[bva] - mu) / sd, _decode(p, Zva, device)), outer_test=fvu((Xte[bte] - mu) / sd, _decode(p, Zte, device)), train_sample=fvu(Ztr_in[keep], _decode(p, _encode(p, Ztr_in[keep], device), device)))
    act_te = Zte > 0; support = act_te.mean(0); out['held_out_support'] = dict(patterns_active_on_test=int((support > 0).sum()), median_support=float(np.median(support[support > 0])) if (support > 0).any() else 0.0, dead_on_test=int((support == 0).sum()))
    out['overlap'] = dict(patterns_per_active_pair=float(act_te.sum(1).mean()), share_pairs_with_2_or_more=float((act_te.sum(1) >= 2).mean()))
    # provider / camera dependence per pattern and at image level
    te = sets['test']; src_pairs = np.repeat(c['source'][te].astype(str), n_pairs)[bte]; providers, inv = np.unique(src_pairs, return_inverse=True); base_share = np.bincount(inv) / len(inv)
    conc = []
    for j in range(m):
        a = act_te[:, j]
        if a.sum() < 50: conc.append(np.nan); continue
        cnt = np.bincount(inv[a], minlength=len(providers)); top = cnt.argmax(); conc.append(float(cnt[top] / a.sum() / max(base_share[top], 1e-9)))
    conc = np.array(conc); out['provider'] = dict(patterns_scored=int(np.isfinite(conc).sum()), median_concentration_ratio=float(np.nanmedian(conc)) if np.isfinite(conc).any() else None, share_provider_bound_ratio_ge_3=float(np.nanmean(conc >= 3.0)) if np.isfinite(conc).any() else None, providers=providers.tolist())
    # image-level probe: provider from the pattern profile vs from the content bag (fitted on train, scored on test)
    from sklearn.linear_model import LogisticRegression
    def profile(sel):
        X, b = rows(sel); Z = np.zeros((len(X), m), np.float32); Z[b] = _encode(p, (X[b] - mu) / sd, device); return image_profile(Z, b, len(sel), n_pairs)
    try:
        ytr = c['source'][sets['train']].astype(str); yte = c['source'][te].astype(str)
        if len(np.unique(ytr)) >= 2:
            lp = LogisticRegression(max_iter=300, class_weight='balanced').fit(profile(sets['train']), ytr); acc_p = float((lp.predict(profile(te)) == yte).mean())
            bag = lambda sel: np.stack([np.bincount(T['atom_ids_raw'][i][T['e_cell'][i]].ravel()[T['atom_ids_raw'][i][T['e_cell'][i]].ravel() >= 0] % 2048, minlength=2048) for i in sel]).astype(np.float32)
            lc = LogisticRegression(max_iter=300, class_weight='balanced').fit(bag(sets['train']), ytr); acc_c = float((lc.predict(bag(te)) == yte).mean())
            out['provider']['image_probe'] = dict(from_pattern_profile=acc_p, from_content_bag=acc_c, majority=float(np.mean(yte == np.unique(ytr)[np.argmax(np.bincount(np.unique(ytr, return_inverse=True)[1]))])))
    except Exception as ex: out['provider']['image_probe'] = dict(error=str(ex)[:200])
    # repeated frames: profile similarity within a capture sequence vs across sequences in the same block (test rows)
    prof_te = profile(te); caps = c['caps'][te]; blk = blocks_all[te]; within = []; across = []
    for bval in np.unique(blk):
        ii = np.flatnonzero(blk == bval)
        if len(ii) < 4: continue
        sub = rng.choice(ii, min(len(ii), 40), replace=False)
        for x in range(len(sub)):
            for y in range(x + 1, len(sub)):
                i, j = sub[x], sub[y]; num = float(np.dot(prof_te[i], prof_te[j])); den = float(np.linalg.norm(prof_te[i]) * np.linalg.norm(prof_te[j]) + 1e-9); cs = num / den
                (within if (caps[i] == caps[j] and caps[i] >= 0) else across).append(cs)
    out['repeated_frames'] = dict(within_sequence_cosine=float(np.mean(within)) if within else None, across_sequence_same_block_cosine=float(np.mean(across)) if across else None, n_within=len(within), n_across=len(across), note='patterns that are much more similar within a capture sequence than across sequences of the same block would be encoding the capture, not the place; the test set itself never shares a sequence with the fit rows within 15 m')
    # content-arrangement dependence via twins on the test rows
    from .sensitivity import partners
    part = partners(te, seed); twins = dict(arrangement_reassigned=encode_all(model, T, te, vocab, device, scramble='within_image')['parts'], content_replaced=encode_all(model, T, te, vocab, device, replace=dict(kind='content', partner=part))['parts'], geometry_replaced=encode_all(model, T, te, vocab, device, replace=dict(kind='geometry', partner=part))['parts'])
    base_act = act_te; jac = {}; dep = {}
    for name, parts_tw in twins.items():
        Ptw = P.copy(); Ptw[te] = parts_tw; Xtw, btw = pair_latents(Ptw, feats, table); Xt, bt = Xtw[te].reshape(-1, d), btw[te].reshape(-1); Zt = _encode(p, (Xt[bt] - mu) / sd, device) > 0
        inter = (base_act & Zt).sum(1); union = (base_act | Zt).sum(1); jac[name] = float(np.mean(inter[union > 0] / union[union > 0]))
        dep[name] = (base_act.sum(0) - (base_act & Zt).sum(0)) / np.maximum(base_act.sum(0), 1)   # per pattern: share of its activations lost under the twin
    partner_act = _encode(p, (rows(part)[0][rows(part)[1]] - mu) / sd, device) > 0
    both_dep = (dep['arrangement_reassigned'] >= 0.5) & (dep['content_replaced'] >= 0.5); scored = base_act.sum(0) >= 50
    out['content_arrangement'] = dict(jaccard_active_sets=jac, patterns_scored=int(scored.sum()), share_depend_on_both=float(both_dep[scored].mean()) if scored.any() else None, share_content_only=float(((dep['arrangement_reassigned'] < 0.5) & (dep['content_replaced'] >= 0.5))[scored].mean()) if scored.any() else None, share_arrangement_only=float(((dep['arrangement_reassigned'] >= 0.5) & (dep['content_replaced'] < 0.5))[scored].mean()) if scored.any() else None, share_insensitive=float(((dep['arrangement_reassigned'] < 0.5) & (dep['content_replaced'] < 0.5))[scored].mean()) if scored.any() else None, rule='a pattern depends on a factor when >= 50 % of its test activations vanish under that twin')
    # residual retention: depth relation from residual vs code (logistic on test pairs, fitted on train pairs)
    try:
        lab_tr = T['rel_depth'][sets['train']].reshape(-1)[btr]; lab_te = T['rel_depth'][te].reshape(-1)[bte]; Ztr_full = _encode(p, Ztr_in, device); Rtr = Ztr_in - _decode(p, Ztr_full, device); Rte = (Xte[bte] - mu) / sd - _decode(p, Zte, device)
        ok_tr = lab_tr >= 0; ok_te = lab_te >= 0; sub = rng.choice(np.flatnonzero(ok_tr), min(100000, int(ok_tr.sum())), replace=False)
        from sklearn.metrics import balanced_accuracy_score
        res = {}
        for nm, (A, Bm) in dict(pattern_code=(Ztr_full, Zte), residual=(Rtr, Rte)).items():
            lr = LogisticRegression(max_iter=300, class_weight='balanced').fit(A[sub], lab_tr[sub]); res[nm] = float(balanced_accuracy_score(lab_te[ok_te], lr.predict(Bm[ok_te])))
        out['residual_retention_depth_relation_balanced_accuracy'] = res
    except Exception as ex: out['residual_retention_depth_relation_balanced_accuracy'] = dict(error=str(ex)[:200])
    # stability across two training halves
    h = rng.permutation(len(Ztr_in)); h1, h2 = h[: len(h) // 2], h[len(h) // 2:]; sub1 = rng.choice(h1, min(150000, len(h1)), replace=False); sub2 = rng.choice(h2, min(150000, len(h2)), replace=False)
    p1, _ = _fit(Ztr_in[sub1], m, k, seed + 1, device, max(10, epochs // 2)); p2, _ = _fit(Ztr_in[sub2], m, k, seed + 2, device, max(10, epochs // 2))
    out['stability'] = hungarian_stability(p1['W_dec'].detach().cpu().numpy(), p2['W_dec'].detach().cpu().numpy(), seed=seed)
    out['seconds'] = time.time() - t0; out['params'] = dict(mu=mu.tolist(), sd=sd.tolist())
    return out, p


def jsonable(o):
    if isinstance(o, dict): return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)): return o.item()
    if isinstance(o, np.ndarray): return o.tolist()
    return o
