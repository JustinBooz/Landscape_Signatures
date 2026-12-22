"""The observation-based reference (recipe s.2): capture-weighted EMPIRICAL distributions of whole observed configurations over geographic
neighbourhoods, scored in the native measurement space. Every neighbourhood is built from the protocol's FIT captures only, so a scored
(held-out) capture never enters context, aggregates or banks; in-sample (descriptive) queries exclude their own capture.

  scale ('r', radius_m)   all fit captures within the radius (top-hat), each capture total weight 1 split over its views
  scale ('k', k)          the k nearest fit captures (a support-adaptive scale; its metric radius is reported)
  restrict                None | 'other_campaign' (captures of the query's own provider x day campaign removed: persistence across capture
                          campaigns) | 'other_provider' (only other providers: across cameras / providers) | 'same_provider' |
                          'other_campaign_same_provider' (the query's provider on other days: campaign separated from provider)
  members                 individual views are kept (a capture's headings are distinct configurations); 'capture_means' reproduces the
                          campaign's nearest-captures teacher reference (views averaged per capture) for an exact cross-check

A neighbourhood with no capture is UNDEFINED (nan, counted); a neighbourhood above `cap` captures is subsampled capture-uniformly without
replacement and its pair term estimated by the capture-cluster finite-population estimator (scores.capture_cluster_pair; review F2): unbiased
for the FULL capture-weighted law, exact when every capture is used, invariant to duplicated views.
match_counts (per query row; review F1): replace each neighbourhood by a uniform random subset of exactly that many of its captures and score
the empirical law of that subset (a support-matched control for a restricted law with the same number of captures at the same radius)."""
import numpy as np, torch
from .scores import es_empirical, capture_cluster_pair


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
    if restrict == 'same_provider': return index.provider[a] == provider                                          # review F1: provider-matched base
    if restrict == 'other_campaign_same_provider': return (index.campaign[a] != campaign) & (index.provider[a] == provider)
    raise ValueError(f'unknown restriction {restrict}')


@torch.no_grad()
def score_reference(T, index, q_rows, scale, cap=32, seed=0, restrict=None, members='views', device='cpu', spaces=('bands', 'img'), ranks=0, batch=32, match_counts=None, match_sets=None, chunk=1024):
    """Per-query energy scores of the empirical neighbourhood law at `scale` (native space). Queries of one capture share a camera position,
    hence one neighbourhood: the pair term is computed once per capture and the cross term per row. Returns es_<space> (nan = undefined:
    no fit capture), captures (before subsampling), subsampled, radius_m and, if ranks = S > 0, exchangeable ensemble ranks rank_<space>
    from S members drawn by weight."""
    import biel_field.evaluate as BE
    q_rows = np.asarray(q_rows, np.int64); qc = T.capture[q_rows]; ucap, first, inv = np.unique(qc, return_index=True, return_inverse=True); rep = q_rows[first]
    g = np.random.default_rng(seed); gt = torch.Generator().manual_seed(seed); dev = torch.device(device); n = len(q_rows); U = len(ucap)
    out = {f'es_{s}': np.full(n, np.nan, np.float32) for s in spaces}
    if ranks: out.update({f'rank_{s}': np.full(n, -1, np.int16) for s in spaces})
    ncap_u = np.zeros(U, np.int64); radius_u = np.full(U, np.nan, np.float32); mdist = np.full(U, np.nan, np.float32); mism = np.full(U, np.nan, np.float32)
    order = np.argsort(inv, kind='stable'); bounds = np.searchsorted(inv[order], np.arange(U + 1)); rows_of = lambda u: order[bounds[u]:bounds[u + 1]]
    # neighbourhoods are built per CHUNK of query captures and reduced to <= cap captures at once (the full count is kept for the estimator), so
    # memory stays bounded at large radii (all captures within 6.4 km for every query exhausted 32 GB at full rows)
    for c0 in range(0, U, chunk):
        cu = np.arange(c0, min(U, c0 + chunk)); sets, radius = neighbour_captures(index, T.coords[rep[cu]], scale, T.capture[rep[cu]], T.campaign[rep[cu]], T.provider[rep[cu]], restrict); radius_u[cu] = radius
        if match_sets is not None:
            # review F1 (r3): DISTANCE-matched control. Every member of the restricted law (match_sets: query capture id -> capture positions) is
            # paired with the pool capture whose distance to the query is closest (greedy, without replacement, random member order): same
            # support count and approximately the same distance distribution. The achieved mismatch is reported per row.
            new_sets = []
            for j, (a_, rq) in enumerate(zip(sets, rep[cu])):
                target = match_sets.get(int(T.capture[rq]), np.zeros(0, np.int64)); pool = np.setdiff1d(a_, target)
                if not len(target) or len(pool) < len(target): new_sets.append(np.zeros(0, np.int64)); continue
                dp = np.linalg.norm(index.xy[pool] - T.coords[rq], axis=1); dt = np.linalg.norm(index.xy[target] - T.coords[rq], axis=1); free = np.ones(len(pool), bool); pick = []
                for k in g.permutation(len(target)):
                    cand = np.flatnonzero(free); jj = cand[np.argmin(np.abs(dp[cand] - dt[k]))]; free[jj] = False; pick.append(jj)
                new_sets.append(np.sort(pool[pick])); mism[cu[j]] = float(np.mean(np.abs(np.sort(dp[pick]) - np.sort(dt))))
            sets = new_sets
        if match_counts is not None:
            mc = np.asarray(match_counts)[first[cu]].astype(np.int64)
            sets = [np.sort(g.choice(a_, min(int(c), len(a_)), replace=False)) if c > 0 and len(a_) else np.zeros(0, np.int64) for a_, c in zip(sets, mc)]
        for j, a_ in enumerate(sets):
            u = cu[j]; ncap_u[u] = len(a_)
            if len(a_): mdist[u] = float(np.linalg.norm(index.xy[a_] - T.coords[rep[u]], axis=1).mean())
        sets = [a_ if len(a_) <= cap else np.sort(g.choice(a_, cap, replace=False)) for a_ in sets]   # the estimator below uses the full count ncap_u
        for s0 in range(0, len(cu), batch):
            js = [j for j in range(s0, min(len(cu), s0 + batch)) if ncap_u[cu[j]] > 0]
            if not js: continue
            R, W = [], []
            for j in js:
                if members == 'capture_means': rr, w = _capture_means_marker(index, sets[j])
                else: rr, w = index.capture_rows(sets[j])
                R.append(rr); W.append(w / w.sum())
            S = max(len(x) for x in R); us = [cu[j] for j in js]
            for space in spaces:
                Y = T.space(space); Dm = Y.shape[1]; X = torch.zeros(len(us), S, Dm); Wt = torch.zeros(len(us), S)
                for k, (rr, w) in enumerate(zip(R, W)):
                    if members == 'capture_means':
                        for c, rc in enumerate(rr): X[k, c] = torch.from_numpy(np.asarray(Y[rc], np.float32)).mean(0)
                    else: X[k, :len(rr)] = torch.from_numpy(np.asarray(Y[rr], np.float32))
                    Wt[k, :len(w)] = torch.from_numpy(np.asarray(w, np.float32))
                X, Wt = X.to(dev), Wt.to(dev); Dxx = torch.cdist(X, X)
                # review F2: the pair term of the FULL capture-weighted law, from the sampled captures (finite-population capture-cluster estimator;
                # exact when every capture is used; view duplication cannot move it). capture_means members: one vector per capture (no views).
                CI = torch.full(Wt.shape, -1, dtype=torch.long)
                for k, rr in enumerate(R):
                    if members == 'capture_means': CI[k, :len(rr)] = torch.arange(len(rr))
                    else: CI[k, :len(rr)] = torch.from_numpy(index_capture_of_rows(index, rr))
                m_t = torch.tensor([min(int(ncap_u[u]), cap) for u in us], dtype=torch.float32, device=dev); C_t = torch.tensor([float(ncap_u[u]) for u in us], dtype=torch.float32, device=dev)
                pair = capture_cluster_pair(Dxx, Wt, CI.to(dev), m_t, C_t)
                for k, u in enumerate(us):
                    qr = rows_of(u); yq = torch.from_numpy(np.asarray(Y[q_rows[qr]], np.float32)).to(dev); d1 = (torch.cdist(yq, X[k:k + 1, :len(W[k])][0]) * Wt[k, :len(W[k])][None]).sum(-1)
                    out[f'es_{space}'][qr] = (d1 - 0.5 * pair[k]).cpu().numpy()
                    if ranks:
                        pick = torch.multinomial(Wt[k, :len(W[k])].cpu(), ranks, replacement=True, generator=gt); Xs = X[k, pick].cpu()[None].expand(len(qr), -1, -1)
                        r_, _ = BE.ensemble_rank(Xs, yq.cpu(), gt); out[f'rank_{space}'][qr] = r_.numpy()
    out.update(captures=ncap_u[inv], subsampled=(ncap_u > cap)[inv], radius_m=radius_u[inv], member_dist_m=mdist[inv])
    if match_sets is not None: out['distance_mismatch_m'] = mism[inv]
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


def index_capture_of_rows(index, rows):
    """Capture ids (table capture codes) of rows of a CaptureIndex sample, for the capture-cluster pair estimator."""
    return np.asarray(index.capture_of_row[rows], np.int64) if hasattr(index, 'capture_of_row') else np.asarray(rows, np.int64)


def restricted_sets(T, index, q_rows, scale, restrict):
    """capture id -> capture positions of the restricted law at `scale` for the query captures of q_rows (input to match_sets)."""
    q_rows = np.asarray(q_rows, np.int64); _, first = np.unique(T.capture[q_rows], return_index=True); rep = q_rows[first]
    sets, _ = neighbour_captures(index, T.coords[rep], scale, T.capture[rep], T.campaign[rep], T.provider[rep], restrict); return {int(T.capture[r]): a for r, a in zip(rep, sets)}
