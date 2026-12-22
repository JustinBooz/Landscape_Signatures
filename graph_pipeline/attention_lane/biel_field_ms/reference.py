"""The observation-based reference (recipe s.2): capture-weighted EMPIRICAL distributions of whole observed configurations over geographic
neighbourhoods, scored in the native measurement space. Every neighbourhood is built from the protocol's FIT captures only, so a scored
(held-out) capture never enters context, aggregates or banks; in-sample (descriptive) queries exclude their own capture.

  scale ('r', radius_m)   all fit captures within the radius (top-hat), each capture total weight 1 split over its views
  scale ('k', k)          the k nearest fit captures (a support-adaptive scale; its metric radius is reported)
  restrict                None | 'other_campaign' (captures of the query's own provider x day campaign removed: persistence across capture
                          campaigns) | 'other_provider' (only other providers: across cameras / providers)
  members                 individual views are kept (a capture's headings are distinct configurations); 'capture_means' reproduces the
                          campaign's nearest-captures teacher reference (views averaged per capture) for an exact cross-check

A neighbourhood with no capture is UNDEFINED (nan, counted); a neighbourhood above `cap` captures is subsampled capture-uniformly without
replacement and scored with the U-statistic pair term (an estimate of the full neighbourhood law's score; bias O(1/captures))."""
import numpy as np, torch
from .scores import es_empirical


def neighbour_captures(index, xy, scale, own_capture, own_campaign=None, own_provider=None, restrict=None):
    kind, val = scale
    if kind == 'r': sets = index.ball(xy, float(val), own_capture); radius = np.full(len(xy), float(val))
    elif kind == 'k':
        if restrict is None: sets, radius = index.knn(xy, int(val), own_capture)
        else:   # over-fetch then filter, so k captures of the allowed kind are returned where they exist
            sets, radius = [], []
            for i in range(len(xy)):
                kk = int(val); got = np.zeros(0, np.int64)
                while True:
                    s_, _ = index.knn(xy[i:i + 1], min(index.n_captures, kk * 4), own_capture[i:i + 1]); a = s_[0]; a = a[_allowed(index, a, restrict, own_campaign[i] if own_campaign is not None else None, own_provider[i] if own_provider is not None else None)]
                    if len(a) >= val or kk * 4 >= index.n_captures: got = a[:int(val)]; break
                    kk *= 4
                sets.append(got); radius.append(float(np.linalg.norm(index.xy[got] - xy[i], axis=1).max()) if len(got) else np.nan)
            return sets, np.asarray(radius)
    else: raise ValueError(f'unknown scale {scale}')
    if restrict is not None and kind == 'r':
        sets = [a[_allowed(index, a, restrict, own_campaign[i] if own_campaign is not None else None, own_provider[i] if own_provider is not None else None)] for i, a in enumerate(sets)]
    return sets, radius


def _allowed(index, a, restrict, campaign, provider):
    if restrict == 'other_campaign': return index.campaign[a] != campaign
    if restrict == 'other_provider': return index.provider[a] != provider
    raise ValueError(f'unknown restriction {restrict}')


@torch.no_grad()
def score_reference(T, index, q_rows, scale, cap=32, seed=0, restrict=None, members='views', device='cpu', spaces=('bands', 'img'), ranks=0, batch=32):
    """Per-query energy scores of the empirical neighbourhood law at `scale` (native space). Queries of one capture share a camera position,
    hence one neighbourhood: the pair term is computed once per capture and the cross term per row. Returns es_<space> (nan = undefined:
    no fit capture), captures (before subsampling), subsampled, radius_m and, if ranks = S > 0, exchangeable ensemble ranks rank_<space>
    from S members drawn by weight."""
    import biel_field.evaluate as BE
    q_rows = np.asarray(q_rows, np.int64); qc = T.capture[q_rows]; ucap, first, inv = np.unique(qc, return_index=True, return_inverse=True); rep = q_rows[first]
    sets, radius = neighbour_captures(index, T.coords[rep], scale, T.capture[rep], T.campaign[rep], T.provider[rep], restrict)
    g = np.random.default_rng(seed); gt = torch.Generator().manual_seed(seed); dev = torch.device(device); n = len(q_rows)
    out = {f'es_{s}': np.full(n, np.nan, np.float32) for s in spaces}; ncap_u = np.array([len(a) for a in sets]); sub_u = ncap_u > cap
    if ranks: out.update({f'rank_{s}': np.full(n, -1, np.int16) for s in spaces})
    out.update(captures=ncap_u[inv], subsampled=sub_u[inv], radius_m=np.asarray(radius, np.float32)[inv])
    rows_of = [np.flatnonzero(inv == u) for u in range(len(ucap))]
    for s0 in range(0, len(ucap), batch):
        us = [u for u in range(s0, min(len(ucap), s0 + batch)) if ncap_u[u] > 0]
        if not us: continue
        R, W = [], []
        for u in us:
            a = sets[u] if ncap_u[u] <= cap else np.sort(g.choice(sets[u], cap, replace=False))
            if members == 'capture_means': rr, w = _capture_means_marker(index, a)
            else: rr, w = index.capture_rows(a)
            R.append(rr); W.append(w / w.sum())
        S = max(len(r) for r in R)
        for space in spaces:
            Y = T.y_bands if space == 'bands' else T.y_img; Dm = Y.shape[1]; X = torch.zeros(len(us), S, Dm); Wt = torch.zeros(len(us), S)
            for j, (rr, w) in enumerate(zip(R, W)):
                if members == 'capture_means':
                    for c, rc in enumerate(rr): X[j, c] = torch.from_numpy(np.asarray(Y[rc], np.float32)).mean(0)
                else: X[j, :len(rr)] = torch.from_numpy(np.asarray(Y[rr], np.float32))
                Wt[j, :len(w)] = torch.from_numpy(np.asarray(w, np.float32))
            X, Wt = X.to(dev), Wt.to(dev); Dxx = torch.cdist(X, X); pv = (Wt[:, :, None] * Wt[:, None, :] * Dxx).sum((1, 2)); pu = pv / (1 - (Wt ** 2).sum(-1)).clamp(min=1e-12)
            pair = torch.where(torch.from_numpy(sub_u[us]).to(dev), pu, pv)
            for j, u in enumerate(us):
                qr = rows_of[u]; yq = torch.from_numpy(np.asarray(Y[q_rows[qr]], np.float32)).to(dev); d1 = (torch.cdist(yq, X[j:j + 1, :len(W[j])][0]) * Wt[j, :len(W[j])][None]).sum(-1)
                out[f'es_{space}'][qr] = (d1 - 0.5 * pair[j]).cpu().numpy()
                if ranks:
                    pick = torch.multinomial(Wt[j, :len(W[j])].cpu(), ranks, replacement=True, generator=gt); Xs = X[j, pick].cpu()[None].expand(len(qr), -1, -1)
                    r_, _ = BE.ensemble_rank(Xs, yq.cpu(), gt); out[f'rank_{space}'][qr] = r_.numpy()
    return out


def _capture_means_marker(index, a):
    """For members='capture_means': a list of row arrays per capture and equal capture weights (views are averaged inside score_reference)."""
    rows = [index.capture_rows(np.array([c]))[0] for c in a]; return rows, np.ones(len(a))


def reassign_within_provider(T, idx, seed):
    """Within-source coordinate reassignment (diagnostic): capture positions of the rows idx are permuted among captures of the SAME provider
    (all views of a capture move together), preserving each provider's spatial sampling density while breaking the link between a
    particular place and its content. Returns a coordinates array (copy of T.coords with idx reassigned)."""
    C = T.coords.copy(); idx = np.asarray(idx); g = np.random.default_rng(seed)
    for p in np.unique(T.provider[idx]):
        r = idx[T.provider[idx] == p]; caps, first = np.unique(T.capture[r], return_index=True); pos = T.coords[r[first]]; perm = g.permutation(len(caps)); newpos = dict(zip(caps.tolist(), pos[perm]))
        C[r] = np.stack([newpos[c] for c in T.capture[r].tolist()])
    return C
