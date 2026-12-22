"""Local particularity (Goal 13 priority 3; registration Addendum 9). Per 500 m block: capture-balanced profiles of three kinds
(recurring-pattern profile, arrangement-reassigned pattern profile, content profile), reproducibility across halves of the block's
capture units, distinctiveness against a capture-unit shuffle null, the patterns that make a block distinctive in both halves, and
the per-view pattern residual (unusual views are kept and listed, never dropped). Nothing is clustered into types."""
import time
import numpy as np
from .patterns2 import _encode, _decode, pair_latents, image_profile
from .train2 import encode_all


def view_profiles(model, T, idx_all, sets, feats, table, vocab, device, pat, scramble=None, chunk=4096):
    """Pattern profile (n, m) and per-view residual share (n,) for every row, encoded with or without the within-image scramble."""
    n = T['e_cell'].shape[0]; enc = encode_all(model, T, idx_all, vocab, device, scramble=scramble); P = enc['parts']
    X, both = pair_latents(P, feats, table); npairs = X.shape[1]; D = X.shape[-1]; m = pat['p']['W_dec'].shape[0]
    prof = np.zeros((n, m), np.float32); resid = np.full(n, np.nan, np.float32)
    for s in range(0, n, chunk):
        Xs = X[s:s + chunk].reshape(-1, D); bs = both[s:s + chunk].reshape(-1); Z = np.zeros((len(Xs), m), np.float32); R = np.zeros(len(Xs), np.float32); Xn = np.zeros(len(Xs), np.float32)
        if bs.any():
            Xstd = (Xs[bs] - pat['mu']) / pat['sd']; Z[bs] = _encode(pat['p'], Xstd, device); rec = _decode(pat['p'], Z[bs], device)
            R[bs] = ((Xstd - rec) ** 2).sum(1); Xn[bs] = (Xstd ** 2).sum(1)
        k = len(Xs) // npairs; prof[s:s + k] = image_profile(Z, bs, k, npairs)
        Rb = R.reshape(k, npairs); Nb = Xn.reshape(k, npairs); Bb = bs.reshape(k, npairs)
        with np.errstate(invalid='ignore', divide='ignore'): resid[s:s + k] = np.where(Bb.any(1), (Rb * Bb).sum(1) / np.maximum((Nb * Bb).sum(1), 1e-9), np.nan)
    return prof, resid, enc['image']


def content_profile(T, pinned):
    """Share of each view's exterior cells by top atom over the pinned atoms (+ one 'other' column)."""
    col = np.full(int(max(pinned.max(), 0)) + 2, len(pinned)); col[pinned] = np.arange(len(pinned)); n = T['e_cell'].shape[0]; out = np.zeros((n, len(pinned) + 1), np.float32)
    for s in range(0, n, 2048):
        ids = np.asarray(T['atom_ids_raw'][s:s + 2048])[:, :, 0]; e = np.asarray(T['e_cell'][s:s + 2048])
        for i in range(len(ids)):
            v = ids[i][e[i]]; v = v[v >= 0]; v = np.where(v < len(col) - 1, col[np.minimum(v, len(col) - 2)], len(pinned)); out[s + i] = np.bincount(v, minlength=len(pinned) + 1) / max(len(v), 1)
    return out


def _cos(a, b): return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def unit_means(prof, units):
    """Mean profile per capture unit; returns (unit ids, means, counts)."""
    u, inv = np.unique(units, return_inverse=True); S = np.zeros((len(u), prof.shape[1]), np.float64); np.add.at(S, inv, prof); cnt = np.bincount(inv, minlength=len(u)); return u, S / np.maximum(cnt, 1)[:, None], cnt


def run(profiles, blocks, caps, rows=None, n_splits=20, n_null=200, seed=0, min_views=20, min_units=4, log=print):
    """profiles: dict name -> (n, m) array. blocks, caps: per-row block and capture codes. rows: optional subset (outer test)."""
    t0 = time.time(); rng = np.random.default_rng(seed); idx = np.arange(len(blocks)) if rows is None else np.asarray(rows)
    unit = np.array([f'{b}|{c}' for b, c in zip(blocks[idx], caps[idx])]); ublk = {}
    for uu, b in zip(unit, blocks[idx]): ublk[uu] = b
    bl, bcount = np.unique(blocks[idx], return_counts=True); units_per_block = {b: sorted(set(unit[blocks[idx] == b])) for b in bl}
    elig = [b for b, c in zip(bl, bcount) if c >= min_views and len(units_per_block[b]) >= min_units]; out = dict(n_views=int(len(idx)), eligible_blocks=len(elig), chance_top1=1.0 / max(len(elig), 1), profiles={})
    um = {name: unit_means(P[idx], unit) for name, P in profiles.items()}
    # fixed half splits of each eligible block's units (balanced by view count), shared by all profile types
    ucount = dict(zip(*np.unique(unit, return_counts=True))); splits = []
    for sp in range(n_splits):
        r = np.random.default_rng(seed * 1000 + sp); half = {}
        for b in elig:
            us = list(units_per_block[b]); r.shuffle(us); us.sort(key=lambda x: -ucount[x]); A, B, na, nb = [], [], 0, 0
            for x in us:
                if na <= nb: A.append(x); na += ucount[x]
                else: B.append(x); nb += ucount[x]
            half[b] = (A, B)
        splits.append(half)
    for name, (uids, means, cnt) in um.items():
        pos = {x: i for i, x in enumerate(uids)}; bp = lambda us: means[[pos[x] for x in us]].mean(0)
        city = np.mean([bp(units_per_block[b]) for b in elig], 0); prof_block = {b: bp(units_per_block[b]) for b in elig}
        # reproducibility
        top1, ranks, margins = [], [], np.zeros((n_splits, len(elig)))
        for k, half in enumerate(splits):
            HA = np.array([bp(half[b][0]) for b in elig]); HB = np.array([bp(half[b][1]) for b in elig])
            HA = HA / (np.linalg.norm(HA, axis=1, keepdims=True) + 1e-12); HB = HB / (np.linalg.norm(HB, axis=1, keepdims=True) + 1e-12); C = HA @ HB.T
            own = np.diag(C); rk = (C > own[:, None]).sum(1); top1.append(float((rk == 0).mean())); ranks.append(float(np.median(rk)))
            margins[k] = own - (C.sum(1) - own) / max(len(elig) - 1, 1)
        # distinctiveness with a capture-unit shuffle null
        obs = np.array([1 - _cos(prof_block[b], city) for b in elig]); n_units = [len(units_per_block[b]) for b in elig]; all_units = [x for b in elig for x in units_per_block[b]]
        null = np.zeros((n_null, len(elig)))
        for t in range(n_null):
            perm = rng.permutation(all_units); j = 0
            for i, nu in enumerate(n_units): null[t, i] = 1 - _cos(bp(perm[j:j + nu]), city); j += nu
        pval = (1 + (null >= obs[None, :]).sum(0)) / (n_null + 1); order = np.argsort(pval); q = np.empty_like(pval); m_ = len(pval)
        q[order] = np.minimum.accumulate((pval[order] * m_ / np.arange(1, m_ + 1))[::-1])[::-1]
        distinctive = q <= 0.05
        # distinctive patterns, reproducible in both halves of every split
        top = {}
        for i, b in enumerate(elig):
            if not distinctive[i]: continue
            lr = np.log((prof_block[b] + 1e-6) / (city + 1e-6)); ok = np.ones(len(lr), bool)
            for half in splits: la = np.log((bp(half[b][0]) + 1e-6) / (city + 1e-6)); lb = np.log((bp(half[b][1]) + 1e-6) / (city + 1e-6)); ok &= (np.sign(la) == np.sign(lr)) & (np.sign(lb) == np.sign(lr))
            cand = np.flatnonzero(ok & (lr > 0)); cand = cand[np.argsort(-lr[cand])][:5]; top[str(b)] = [dict(pattern=int(j), log_ratio=float(lr[j]), block_share=float(prof_block[b][j]), city_share=float(city[j])) for j in cand]
        out['profiles'][name] = dict(top1=float(np.mean(top1)), median_rank=float(np.mean(ranks)), own_half_margin=float(margins.mean()), margin_per_block=margins.mean(0).tolist(),
                                     distinctive_share=float(distinctive.mean()), distinctive_blocks=[str(b) for b, d in zip(elig, distinctive) if d], distance_per_block=obs.tolist(), q_per_block=q.tolist(), distinctive_patterns=top)
        log(f"  {name}: identification top-1 {np.mean(top1):.3f} (chance {1 / max(len(elig), 1):.3f}), median rank {np.mean(ranks):.1f}, own-half margin {margins.mean():+.4f}; distinctive blocks {distinctive.mean():.3f} of {len(elig)}")
    out['blocks'] = [str(b) for b in elig]; out['views_per_block'] = [int(c) for b, c in zip(bl, bcount) if b in set(elig)]; out['units_per_block'] = [len(units_per_block[b]) for b in elig]; out['seconds'] = time.time() - t0
    return out
