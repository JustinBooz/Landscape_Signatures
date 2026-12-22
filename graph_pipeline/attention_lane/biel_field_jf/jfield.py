"""The joint field's models and objective terms (design sections 4 to 6).

  B        biel_field_sc.scfield.SharedCampaignField unchanged (free last layer: atom embeddings are the rows of W).
  C family FactorisedField: the same field with the last layer factorised, s_m(x) = <P h(x), e_m> + b_m, h(x) the MLP's last hidden layer
           (256), P (d_lat x 256) learned, e_m the atom embeddings: a fixed buffer (C_b: band PCA; C_f: frozen adapter latents) or, in the
           joint arm C, the adapter's latents recomputed every step (`set_embeddings`). Campaign tilts U (a_k - c) stay in logit space.
           With fixed embeddings the logit vector over atoms is confined to span(E): a CONSTRAINED output space (B's free W is not
           representable in general), not an equivalent model or a rotation of it (review r2, R2-4; tested).
  pair     the recurring pair term on CAMPAIGN-MARGINAL laws (registered law 'campaign_marginal'): for two fit photographs of different
           campaign units, each photograph's law is the unseen-campaign mixture over its provider's OTHER fit campaigns (its own and its
           partner's excluded; a provider without another campaign: every other provider's campaigns, size-biased, as predictive() does),
           pair-masked (own campaign unit AND the partner's capture masked). mu_ij = pibar_i' D pibar_j is bilinear in the two mixtures, so
           with two independent campaign draws per photograph (k1, l1), (k2, l2) the product (|y_i - y_j| - mu1)(|y_i - y_j| - mu2) is an
           unbiased estimate of S_ij = (|y_i - y_j| - mu_ij)^2 and of its gradient. A photograph's own code never enters: campaigns are
           spatially clustered (capture days follow routes), and under own codes the term can be met by codes that encode WHERE a
           campaign was, which the unseen-campaign law cannot use (synthetic evidence: design/synthetic_weight_check). 'own' (own codes) is
           kept only as the recorded alternative. Equal weight per separation bin.
  lam_c    the declared weight rule: the ratio of the gradient norms of the pointwise term and the pair term at the arm-B initial state on
           fixed seeded fit batches (rho = 1)."""
import math
import numpy as np, torch, torch.nn as nn
from biel_field_sc.scfield import SharedCampaignField, own_mask
from .contrast import expected_pair_distance, pair_score


class FactorisedField(SharedCampaignField):
    def __init__(self, M, footprint, cell_sizes_m, n_features, hidden, log_marginal, campaign_provider, omega_p, omega_kp, q=8, residual=True, seed=0, d_lat=256, embeddings=None):
        super().__init__(M, footprint, cell_sizes_m, n_features, hidden, log_marginal, campaign_provider, omega_p, omega_kp, q, residual, seed)
        self.mlp = nn.Sequential(*list(self.mlp)[:-1])                                  # keep the hidden layers; the free M-wide output layer goes
        self.P = nn.Linear(hidden, int(d_lat), bias=False); self.d_lat = int(d_lat)
        self.register_buffer('E', torch.zeros(M, self.d_lat) if embeddings is None else torch.as_tensor(embeddings, dtype=torch.float32).clone())
        self._E_step = None

    def set_embeddings(self, E):
        """Embeddings for the next forward passes (the joint arm: computed with gradient every training step); None returns to the buffer."""
        self._E_step = E

    def embeddings(self): return self.E if self._E_step is None else self._E_step

    def logits(self, xy):
        return self.P(self.mlp(self.phi(xy))) @ self.embeddings().T + self.bias


def draw_campaigns(model, k_own, k_partner, rng, n_draws=2):
    """(B, n_draws) campaign indices, independent draws per row from its provider's fit campaigns (within-provider weights omega_kp) with
    the row's own campaign and its partner's excluded; a row whose provider has no other admissible campaign draws from every other
    provider's campaigns (size-biased omega_k), as predictive() does for an unseen campaign of such a provider. Draws on the host from the
    batch's numpy stream (deterministic on every device)."""
    cp = model.campaign_provider.cpu().numpy(); wkp = model.omega_kp.cpu().numpy().astype(np.float64); wk = model.omega_k.cpu().numpy().astype(np.float64); K = len(cp)
    ko = np.asarray(k_own.cpu().numpy(), np.int64); kq = np.asarray(k_partner.cpu().numpy(), np.int64); p = cp[ko]; n = len(ko); r_ = np.arange(n)
    W = np.where(cp[None, :] == p[:, None], wkp[None, :], 0.0); W[r_, ko] = 0.0; W[r_, kq] = 0.0; empty = W.sum(1) <= 0
    if empty.any():
        e = np.flatnonzero(empty); Wa = np.where(cp[None, :] != p[e][:, None], wk[None, :], 0.0); Wa[np.arange(len(e)), ko[e]] = 0.0; Wa[np.arange(len(e)), kq[e]] = 0.0; W[e] = Wa
    if (W.sum(1) <= 0).any(): raise ValueError('a pair photograph has no admissible campaign to draw (fewer than three fit campaigns)')
    C = np.cumsum(W, 1); u = rng.random((n, n_draws)) * C[:, -1:]
    return torch.as_tensor(np.minimum((C[:, None, :] <= u[..., None]).sum(-1), K - 1), dtype=torch.long)


def pair_loss(model, Xi, Xj, ki, kj, capi, capj, ui, uj, delta, bins, atom_cap, atom_unit, Dpp, n_bins, rng=None, law='campaign_marginal'):
    """The recurring pair term of one batch of fit pairs (different campaign units): returns (loss, per-bin mean scores). law
    'campaign_marginal' (registered; two independent campaign draws per photograph, unbiased product form) or 'own' (own codes; the
    recorded alternative). A model without campaign codes uses its location law softmax(s(x)) under either name."""
    res = getattr(model, 'residual', False)
    mi = own_mask(atom_cap, atom_unit, capi, ui, 'own_campaign') | (atom_cap[None, :] == capj[:, None]); mj = own_mask(atom_cap, atom_unit, capj, uj, 'own_campaign') | (atom_cap[None, :] == capi[:, None])
    sm = lambda lg, mk: torch.softmax(lg.masked_fill(mk, float('-inf')), -1)
    if not res: s = pair_score(delta, expected_pair_distance(sm(model.logits(Xi), mi), sm(model.logits(Xj), mj), Dpp))
    elif law == 'own': s = pair_score(delta, expected_pair_distance(sm(model.campaign_logits(Xi, ki), mi), sm(model.campaign_logits(Xj, kj), mj), Dpp))
    elif law == 'campaign_marginal':
        T = model.tilts(); lgi, lgj = model.logits(Xi), model.logits(Xj); dev = lgi.device; di = draw_campaigns(model, ki, kj, rng).to(dev); dj = draw_campaigns(model, kj, ki, rng).to(dev)
        mu = [expected_pair_distance(sm(lgi + T[di[:, d]], mi), sm(lgj + T[dj[:, d]], mj), Dpp) for d in (0, 1)]; s = (delta - mu[0]) * (delta - mu[1])
    else: raise ValueError(f'unknown pair law {law}')
    oh = torch.nn.functional.one_hot(bins.long(), n_bins).to(s.dtype); cnt = oh.sum(0); per = (s @ oh) / cnt.clamp(min=1)   # dense, deterministic on every device
    present = cnt > 0
    return per[present].mean(), {int(b): float(per[b].detach()) for b in torch.nonzero(present).flatten().tolist()}


def grad_norm(loss, params):
    g = torch.autograd.grad(loss, params, retain_graph=False, allow_unused=True)
    return float(torch.sqrt(sum((x.double() ** 2).sum() for x in g if x is not None)))


def measure_lambda_c(model, batches_obs, batches_pair, rho=1.0):
    """lam_c = rho x mean_b |grad L_obs| / mean_b |grad L_pair| over fixed batches (callables returning the two losses) at the model's
    current (initial) state, gradients with respect to every trainable parameter. Fails closed on a non-finite or zero pair gradient."""
    params = [p for p in model.parameters() if p.requires_grad]; go = [grad_norm(f(), params) for f in batches_obs]; gp = [grad_norm(f(), params) for f in batches_pair]
    G_obs, G_pair = float(np.mean(go)), float(np.mean(gp))
    if not (math.isfinite(G_obs) and math.isfinite(G_pair) and G_pair > 0): raise ValueError(f'lam_c refused: gradient norms obs {G_obs}, pair {G_pair}')
    return dict(lam_c=rho * G_obs / G_pair, rho=float(rho), G_obs=G_obs, G_pair=G_pair, batches=len(batches_obs), per_batch_obs=go, per_batch_pair=gp, rule='lam_c = rho x mean |grad L_obs| / mean |grad L_pair| at the arm-B initial state (fit rows only)')


def band_pca_embeddings(Y_fit, Y_atoms, d_lat=256, seed=0):
    """C_b's fixed embeddings: the top-d_lat principal axes of the fit rows' band targets (covariance eigenvectors, fit-only), the atoms
    projected and normalised to the sphere of radius sqrt(d_lat). Returns (E (M, d_lat), record)."""
    Y = torch.as_tensor(np.asarray(Y_fit, np.float32)).double(); mu = Y.mean(0); C = torch.zeros(Y.shape[1], Y.shape[1], dtype=torch.float64)
    for s in range(0, len(Y), 16384): Z = Y[s:s + 16384] - mu; C += Z.T @ Z
    C /= max(len(Y) - 1, 1); ev, V = torch.linalg.eigh(C); order = torch.argsort(ev, descending=True); ev, V = ev[order], V[:, order]; W = V[:, :d_lat]
    Za = (torch.as_tensor(np.asarray(Y_atoms, np.float32)).double() - mu) @ W; E = torch.nn.functional.normalize(Za, dim=-1) * math.sqrt(d_lat)
    return E.float(), dict(explained=float(ev[:d_lat].sum() / ev.clamp(min=0).sum()), d_lat=int(d_lat), fit_rows=int(len(Y)), rule='top principal axes of fit-row band targets; atoms projected and normalised')
