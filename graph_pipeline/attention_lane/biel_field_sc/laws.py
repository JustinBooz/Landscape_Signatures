"""Per-row laws in the ORIGINAL fixed teacher space (2 x 2 band configurations, image means, relation profiles; presence and supported
co-occurrence; exchangeable ensemble ranks), for the fitted fields of this generation, the authenticated r3 baselines and model-free
references. No law is scored in a learned metric: every law is a distribution over real atoms (or an empirical sample of real rows) and every
score is the energy score of that distribution against the row's own fixed targets.

  field_pi        (n, M) law of a fitted field at rows: 'plain' softmax(s), 'full' (own fit campaign code; fit rows only), or the
                  shared / campaign field's 'shared' / 'provider' / 'any' unseen-campaign laws (scfield.predictive); optional atom masks
  panel           r3 evaluate.law_rows (es_bands, es_image, presence / co-occurrence Brier, eff_atoms, ranks) + es_rel
  es_panel        the energy scores only (bands, image, relations): the in-sample description panel of fit rows
  provider_marginal  model-free location-blind references: the empirical capture-weighted law of a capture-uniform sample of fit captures,
                  overall or per provider (the provider-conditional, location-free law: the comparator that tests whether a provider-aware
                  prediction does more than predict the provider's typical photograph); pair term by the capture-cluster finite-population
                  estimator; a row's own capture is removed from the sample exactly where it occurs (in-sample use)
  atom_ed         exact energy distance between two atom laws per row (separation stability across the prior path)"""
import numpy as np, torch
from biel_field_ms_r3 import evaluate as R3E
from biel_field_ms_r3.scores import es_mixture, capture_cluster_pair
from .scfield import predictive, own_mask


@torch.no_grad()
def field_pi(model, T, rows, mode='plain', mask_mode=None, unit=None, kidx=None, exclude_kidx=None, atom_cap=None, atom_unit=None, device='cpu', batch=2048):
    """(n, M) float32 law of `model` at table rows. mask_mode None | 'own_capture' | 'own_campaign' (needs atom_cap / atom_unit / unit)."""
    dev = torch.device(device); model = model.to(dev).eval(); rows = np.asarray(rows, np.int64); out = np.empty((len(rows), model.M), np.float32)
    ac = torch.as_tensor(atom_cap, device=dev) if atom_cap is not None else None; au = torch.as_tensor(atom_unit, device=dev) if atom_unit is not None else None
    for s in range(0, len(rows), batch):
        r = rows[s:s + batch]; x = torch.from_numpy(T.coords[r]).to(dev)
        mk = own_mask(ac, au, torch.as_tensor(T.capture[r], device=dev), torch.as_tensor(unit[r], device=dev), mask_mode) if mask_mode else None
        if mode == 'plain':
            lg = model.logits(x); lg = lg.masked_fill(mk, float('-inf')) if mk is not None else lg; p = torch.softmax(lg, -1)
        elif mode == 'full':
            lg = model.campaign_logits(x, torch.as_tensor(kidx[s:s + batch], device=dev)); lg = lg.masked_fill(mk, float('-inf')) if mk is not None else lg; p = torch.softmax(lg, -1)
        else:
            ex = None if exclude_kidx is None else torch.as_tensor(exclude_kidx[s:s + batch], device=dev)
            p = predictive(model, x, torch.as_tensor(T.provider[r], device=dev).long(), mode, ex, mask=mk)
        out[s:s + len(r)] = p.float().cpu().numpy()
    if not np.allclose(out.sum(1), 1.0, atol=1e-4): raise ValueError('a law does not sum to one')
    return out


def panel(pi, d_b, d_i, At, T, atoms, rows, P_atoms, Q_atoms, t2, S, seed, device='cpu'):
    """The full per-row panel of an atom law (r3 law_rows) plus the relation-profile energy score."""
    o = R3E.law_rows(pi, d_b, d_i, At['Dpp_bands'], At['Dpp_img'], T.bands(atoms), T.img(atoms), T.bands(rows), T.img(rows), P_atoms, T.presence[rows], T.V, Q_atoms, t2, S=S, seed=seed, device=device)
    o['es_rel'] = R3E.es_mixture_space(pi, T.rel(rows), T.rel(atoms), device); return o


@torch.no_grad()
def es_panel(pi, d_b, d_i, Dpp_b, Dpp_i, rel_rows, rel_atoms, device='cpu', batch=2048):
    """es_bands, es_image (from precomputed atom distances) and es_rel of an atom law (n, M)."""
    dev = torch.device(device); n = len(pi); out = {k: np.empty(n, np.float32) for k in ('es_bands', 'es_image')}
    Db = torch.as_tensor(Dpp_b, dtype=torch.float32, device=dev); Di = torch.as_tensor(Dpp_i, dtype=torch.float32, device=dev)
    for s in range(0, n, batch):
        p = torch.from_numpy(np.asarray(pi[s:s + batch], np.float32)).to(dev)
        out['es_bands'][s:s + batch] = es_mixture(p, torch.from_numpy(np.asarray(d_b[s:s + batch], np.float32)).to(dev), Db).cpu().numpy()
        out['es_image'][s:s + batch] = es_mixture(p, torch.from_numpy(np.asarray(d_i[s:s + batch], np.float32)).to(dev), Di).cpu().numpy()
    out['es_rel'] = R3E.es_mixture_space(pi, rel_rows, rel_atoms, device); return out


@torch.no_grad()
def provider_marginal(T, fit, rows, by_provider=True, captures=512, seed=0, spaces=('bands', 'img', 'rel'), exclude_own=False):
    """Energy scores of a model-free location-blind law: the capture-weighted empirical law of a capture-uniform sample of <= `captures` fit
    captures (of the row's own provider when by_provider). The pair term is the capture-cluster finite-population estimator for the full
    law (exact when every capture is used). exclude_own: a row whose own capture is in the sample is scored against the sample without it
    (the pair term recomputed for those rows). Returns es_<space> per row and the sample sizes."""
    fit = np.asarray(fit, np.int64); rows = np.asarray(rows, np.int64); g = np.random.default_rng(seed); out = {f'es_{s}': np.full(len(rows), np.nan, np.float32) for s in spaces}
    groups = [(p, T.provider[fit] == p, T.provider[rows] == p) for p in np.unique(T.provider[fit])] if by_provider else [(-1, np.ones(len(fit), bool), np.ones(len(rows), bool))]
    sizes = {}
    for p, fm, rm in groups:
        if not rm.any(): continue
        fr = fit[fm]; caps = np.unique(T.capture[fr]); C = len(caps); pick = np.sort(g.choice(caps, min(captures, C), replace=False)); m = len(pick)
        sr = fr[np.isin(T.capture[fr], pick)]; _, inv, cnt = np.unique(T.capture[sr], return_inverse=True, return_counts=True); w = 1.0 / cnt[inv]; w = w / w.sum(); sizes[int(p)] = dict(captures=int(C), sampled=int(m))
        qi = np.flatnonzero(rm)
        for space in spaces:
            Y = T.space(space); X = torch.from_numpy(np.asarray(Y[sr], np.float32)); W = torch.from_numpy(w.astype(np.float32)); Dxx = torch.cdist(X, X); ci = torch.from_numpy(T.capture[sr])
            pair = float(capture_cluster_pair(Dxx[None], W[None], ci[None], torch.tensor([float(m)]), torch.tensor([float(C)]))[0])
            for s in range(0, len(qi), 2048):
                q = qi[s:s + 2048]; d = torch.cdist(torch.from_numpy(np.asarray(Y[rows[q]], np.float32)), X); out[f'es_{space}'][q] = ((d * W[None]).sum(-1) - 0.5 * pair).numpy()
            if exclude_own:
                own = np.flatnonzero(np.isin(T.capture[rows[qi]], pick))
                for j in own:   # remove the row's own capture from the sample exactly (few rows)
                    i = qi[j]; keep = T.capture[sr] != T.capture[rows[i]]; Wk = w[keep] / w[keep].sum(); Xk = X[torch.from_numpy(keep)]
                    pk = float(capture_cluster_pair(torch.cdist(Xk, Xk)[None], torch.from_numpy(Wk.astype(np.float32))[None], ci[torch.from_numpy(keep)][None], torch.tensor([float(m - 1)]), torch.tensor([float(C - 1)]))[0])
                    out[f'es_{space}'][i] = float((torch.linalg.vector_norm(Xk - torch.from_numpy(np.asarray(Y[rows[i]], np.float32))[None], dim=-1) * torch.from_numpy(Wk.astype(np.float32))).sum() - 0.5 * pk)
    return out, sizes


@torch.no_grad()
def atom_ed(pa, pb, Dpp, device='cpu', batch=4096):
    """Exact energy distance between two atom laws per row: 2 a'Db - a'Da - b'Db."""
    dev = torch.device(device); D = torch.as_tensor(Dpp, dtype=torch.float32, device=dev); out = np.empty(len(pa), np.float32)
    for s in range(0, len(pa), batch):
        a = torch.from_numpy(pa[s:s + batch]).to(dev); b = torch.from_numpy(pb[s:s + batch]).to(dev); aD = a @ D; bD = b @ D
        out[s:s + batch] = (2 * (aD * b).sum(-1) - (aD * a).sum(-1) - (bD * b).sum(-1)).cpu().numpy()
    return out
