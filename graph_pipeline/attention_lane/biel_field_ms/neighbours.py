"""The neighbour field (recipe s.3b): a learned, location-dependent weighting of the ACTUAL nearest observed captures. It generalises the
observation-based reference instead of replacing it:

  p_theta(y | x) = sum_j alpha_j(x) delta(y_j)  over the views j of the K nearest FIT captures of x (the query's own capture excluded)
  alpha = softmax_j( s_theta(phi(x), phi(x_j), x_j - x, |x_j - x|, key(y_j)) + log w_j ),  w_j = 1 / views of j's capture

phi are dense multiresolution grids (coarse context to local residual cells), so the weighting can learn location-dependent bandwidth,
direction along streets and sharp boundaries; key is a learned 16-d projection of the neighbour's own fixed configuration (content-aware
weighting, e.g. down-weighting configurations atypical of the place). The scorer's last layer starts at zero, so the field STARTS as the
capture-weighted empirical law of the K nearest captures (an exact reference rung) and must earn every change. The support is real
observations: no quantisation, actual photographs, rare configurations kept. Only camera positions and teacher targets are read (no
provider / campaign input), so it is a location -> distribution field. Trained on the capture-weighted energy score of each fit capture's
views (batches of captures; a capture's views share one neighbourhood); stop rule on the capture-disjoint stop captures (teacher space)."""
import numpy as np, torch, torch.nn as nn
from .spatial import CaptureIndex
from .reference import neighbour_captures
from .field import MultiResGrid


class NeighbourIndex:
    """Query captures of a row set and the padded rows of their K nearest fit captures (own capture excluded; optional restriction)."""
    def __init__(self, T, coords, fit_idx, query_rows, K, restrict=None):
        self.I = CaptureIndex(coords, T.capture, fit_idx, T.campaign, T.provider); q = np.asarray(query_rows, np.int64); qc = T.capture[q]
        self.ucap, first, self.inv = np.unique(qc, return_index=True, return_inverse=True); rep = q[first]; self.query_rows = q
        sets, self.radius = neighbour_captures(self.I, coords[rep], ('k', K), T.capture[rep], T.campaign[rep], T.provider[rep], restrict)
        R = max(1, max(int(self.I.count[a].sum()) if len(a) else 0 for a in sets)); n = len(self.ucap); self.R = R
        self.rows = np.full((n, R), -1, np.int64); self.logprior = np.full((n, R), -np.inf, np.float32)
        for u, a in enumerate(sets):
            rr, w = self.I.capture_rows(a); self.rows[u, :len(rr)] = rr; self.logprior[u, :len(rr)] = np.log(w)
        self.pos = coords[rep]; self.coords = coords; self.n_captures = n; self.views_of = [np.flatnonzero(self.inv == u) for u in range(n)]
        self.empty = np.array([len(a) == 0 for a in sets])

    def batch(self, us, Y, device):
        """Tensors for query captures us: positions (Q, 2), neighbour positions (Q, R, 2), neighbour configurations (Q, R, D) from Y (table-
        indexed torch tensor), log prior (Q, R), valid (Q, R)."""
        rows = self.rows[us]; valid = rows >= 0; r0 = np.where(valid, rows, 0); dev = torch.device(device)
        return (torch.from_numpy(self.pos[us]).to(dev), torch.from_numpy(self.coords[r0]).to(dev), Y[torch.from_numpy(r0).to(Y.device)].to(dev).float(),
                torch.from_numpy(self.logprior[us]).to(dev), torch.from_numpy(valid).to(dev), r0)


class NeighbourField(nn.Module):
    def __init__(self, footprint, cell_sizes_m, n_features=4, D=4096, key_dim=16, hidden=64, scale_m=100.0):
        super().__init__(); self.kind = 'neighbour'; self.M = None; self.phi = MultiResGrid(cell_sizes_m, n_features, footprint); self.key = nn.Linear(D, key_dim, bias=False); nn.init.normal_(self.key.weight, std=1e-3)
        self.scale = float(scale_m); d_in = 2 * self.phi.dim + 3 + key_dim
        self.mlp = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1)); nn.init.zeros_(self.mlp[-1].weight); nn.init.zeros_(self.mlp[-1].bias)

    def alpha(self, xq, xn, yn, logprior, valid):
        Q, R, _ = xn.shape; fq = self.phi(xq); fn = self.phi(xn.reshape(-1, 2)).reshape(Q, R, -1); dl = (xn - xq[:, None, :]).float() / self.scale
        dist = torch.log1p(torch.linalg.vector_norm(dl, dim=-1, keepdim=True) * self.scale / 10.0); h = torch.cat([fq[:, None, :].expand(-1, R, -1), fn, dl, dist, self.key(yn)], -1)
        s = self.mlp(h)[..., 0] + logprior; s = s.masked_fill(~valid, float('-inf')); return torch.softmax(s, -1)


def capture_es(alpha, Yn, valid, yq_list):
    """Energy score of each query capture's law (alpha over its neighbour rows Yn) against each of its views; returns per-capture mean ES
    (capture weight 1 split over views) and the per-view ES list."""
    Dn = torch.cdist(Yn, Yn); pair = ((alpha[:, :, None] * alpha[:, None, :]) * Dn).sum((1, 2)); out, per_view = [], []
    for q, yv in enumerate(yq_list):
        es = (torch.cdist(yv, Yn[q]) * alpha[q][None]).sum(-1) - 0.5 * pair[q]; out.append(es.mean()); per_view.append(es)
    return torch.stack(out), per_view


def make_fns(model, T, NI_fit, NI_stop, Y, cfg):
    """Batch and stop functions for field.fit: batches of fit capture-queries (each scored on its own views against its neighbours)."""
    Yb = Y
    def batch_fn(m, sl, rng, dev):
        xq, xn, yn, lp, va, _ = NI_fit.batch(sl, Yb, dev); a = m.alpha(xq, xn, yn, lp, va)
        yq = [Yb[torch.from_numpy(NI_fit.query_rows[NI_fit.views_of[u]]).to(Yb.device)].to(dev).float() for u in sl]
        es, _ = capture_es(a, yn, va, yq); loss = es.mean(); return loss, dict(obs=float(loss.detach()))
    @torch.no_grad()
    def stop_fn(m, dev, batch=64):
        m.eval(); tot = 0.0
        for s in range(0, NI_stop.n_captures, batch):
            us = np.arange(s, min(NI_stop.n_captures, s + batch)); xq, xn, yn, lp, va, _ = NI_stop.batch(us, Yb, dev); a = m.alpha(xq, xn, yn, lp, va)
            yq = [Yb[torch.from_numpy(NI_stop.query_rows[NI_stop.views_of[u]]).to(Yb.device)].to(dev).float() for u in us]; es, _ = capture_es(a, yn, va, yq); tot += float(es.sum())
        m.train(); return tot / NI_stop.n_captures
    return batch_fn, stop_fn


@torch.no_grad()
def law_rows_neighbour(model, NI, T, Yb, Yi, pairs_t2=None, pairs=None, S=32, seed=0, device='cpu', batch=32, presence=True):
    """Per-row panel of the neighbour field law for the query rows of NI (in NI.query_rows order): es_bands, es_image, presence /
    co-occurrence Brier (mixture of the neighbours' own presence: exact for the exemplar law), ranks, effective number of neighbours."""
    import biel_field.evaluate as BE
    from .evaluate import unpack, pairs_targets
    n = len(NI.query_rows); out = {k: np.full(n, np.nan, np.float32) for k in ('es_bands', 'es_image', 'presence_brier', 'cooccurrence_brier', 'eff_atoms')}; out['rank_image'] = np.zeros(n, np.int16); out['rank_bands'] = np.zeros(n, np.int16)
    g = torch.Generator().manual_seed(seed); model.eval()
    for s in range(0, NI.n_captures, batch):
        us = np.arange(s, min(NI.n_captures, s + batch)); xq, xn, yn, lp, va, r0 = NI.batch(us, Yb, device); a = model.alpha(xq, xn, yn, lp, va); yi = Yi[torch.from_numpy(r0).to(Yi.device)].to(device).float()
        Db = torch.cdist(yn, yn); Di = torch.cdist(yi, yi); pb = ((a[:, :, None] * a[:, None, :]) * Db).sum((1, 2)); pi_ = ((a[:, :, None] * a[:, None, :]) * Di).sum((1, 2))
        for j, u in enumerate(us):
            vr = NI.views_of[u]; rows = NI.query_rows[vr]; yb = Yb[torch.from_numpy(rows).to(Yb.device)].to(device).float(); yim = Yi[torch.from_numpy(rows).to(Yi.device)].to(device).float()
            out['es_bands'][vr] = ((torch.cdist(yb, yn[j]) * a[j][None]).sum(-1) - 0.5 * pb[j]).cpu().numpy(); out['es_image'][vr] = ((torch.cdist(yim, yi[j]) * a[j][None]).sum(-1) - 0.5 * pi_[j]).cpu().numpy()
            out['eff_atoms'][vr] = float(1.0 / (a[j] ** 2).sum())
            if presence:
                nb = r0[j][va[j].cpu().numpy()]; aw = a[j][va[j]].cpu(); P = torch.from_numpy(unpack(T.presence[nb], T.V).astype(np.float32)); p = aw @ P; t = torch.from_numpy(unpack(T.presence[rows], T.V))
                out['presence_brier'][vr] = ((p[None] - t.float()) ** 2).mean(-1).numpy()
                if pairs is not None:
                    Qn = torch.from_numpy(pairs_targets(T.presence[nb], T.V, pairs).astype(np.float32)); p2 = aw @ Qn; t2 = torch.from_numpy(pairs_targets(T.presence[rows], T.V, pairs)); out['cooccurrence_brier'][vr] = ((p2[None] - t2.float()) ** 2).mean(-1).numpy()
            pick = torch.multinomial(a[j].cpu(), S, replacement=True, generator=g); Xi = yi[j].cpu()[pick][None].expand(len(vr), -1, -1); Xb = yn[j].cpu()[pick][None].expand(len(vr), -1, -1)
            ri, _ = BE.ensemble_rank(Xi, yim.cpu(), g); rb, _ = BE.ensemble_rank(Xb, yb.cpu(), g); out['rank_image'][vr] = ri.numpy(); out['rank_bands'][vr] = rb.numpy()
    model.train(); return out


@torch.no_grad()
def aggregate_law(model, NI, Yb, member_rows, member_w, device='cpu'):
    """The field's law over a set of held-out member rows (weights summing to 1): the weighted mixture of the members' point laws, as unique
    fit rows with summed weights (coarse summary = mixture of its constituent observations' laws, by construction)."""
    pos = {int(r): i for i, r in enumerate(NI.query_rows)}; caps = {}
    for r, w in zip(member_rows, member_w): u = int(NI.inv[pos[int(r)]]); caps[u] = caps.get(u, 0.0) + float(w)
    us = np.array(sorted(caps)); xq, xn, yn, lp, va, r0 = NI.batch(us, Yb, device); a = model.alpha(xq, xn, yn, lp, va).cpu().numpy(); acc = {}
    for j, u in enumerate(us):
        for rr, aw in zip(r0[j][va[j].cpu().numpy()], a[j][va[j].cpu().numpy()]): acc[int(rr)] = acc.get(int(rr), 0.0) + caps[u] * float(aw)
    rows = np.array(sorted(acc)); w = np.array([acc[r] for r in rows]); return rows, w / w.sum()


@torch.no_grad()
def member_draws(model, NI, Yb, member_rows, member_w, m=12, seed=0, device='cpu'):
    """For each held-out member CAPTURE among member_rows: m draws (rows of real fit observations, by the field's weights) from its law,
    returned as configuration vectors (n_members, m, D) and the member capture ids (for off-diagonal area-level energy distances)."""
    pos = {int(r): i for i, r in enumerate(NI.query_rows)}; us = np.array(sorted({int(NI.inv[pos[int(r)]]) for r in member_rows})); g = torch.Generator().manual_seed(seed)
    xq, xn, yn, lp, va, r0 = NI.batch(us, Yb, device); a = model.alpha(xq, xn, yn, lp, va).cpu(); pick = torch.multinomial(a, m, replacement=True, generator=g)
    X = torch.gather(yn.cpu(), 1, pick[..., None].expand(-1, -1, yn.shape[-1])); return X, NI.ucap[us]
