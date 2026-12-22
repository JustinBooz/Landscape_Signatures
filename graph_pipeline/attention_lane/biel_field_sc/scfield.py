"""The shared-geography / campaign-variation field (recipe s.3) over the r3 atom-mixture field. Prototype vectors (atoms) are real fit rows
and stay FIXED; the field only learns location- and campaign-dependent weights over them.

  logits(x, campaign k of provider p) = s(x) + U a_k,   a_k = mu~_p + e~_k
  s(x)   the r3 atom field (multires grids + MLP + bias): the SHARED geographic component
  U      (M x q) appearance directions in atom-logit space, columns normalised to unit RMS over atoms (so a code of norm 1 tilts the logits
         by about one unit; the scale of the residual lives in the codes, where the prior acts)
  mu_p   provider code, e_k campaign code (provider x capture day); a campaign's code a_k = mu_p + e_k, so a sparse campaign shrinks
         towards its provider and a provider towards zero (two-level partial pooling)
Identifiability: s and the codes are identified within connected overlap components only up to a common shift of every code. That one
direction is removed IN THE FORWARD PASS: every code enters as a_k - c with c = sum_k omega_k a_k the size-biased central code (omega_k =
the campaign's share of fit captures), so a global change of composition can only be learned by s (the codes cannot act as a second,
faster global bias; tested with permuted campaign labels). The REFERENCE SHARED law is therefore softmax(s(x)), the law of the capture-
weighted central campaign: a convention, reported as the reference shared component and never as a prediction.

Objective (fit rows only): sum_i w_i ES(softmax(logits_i over atoms NOT of the row's own campaign unit), y_i) / W
                           + (lambda_e sum_k |e_k|^2 + lambda_mu sum_p |mu_p|^2) / W
  The penalty is applied as an exact proximal step after every optimiser step (fitting.py), with Adam's per-coordinate step size, so its
  fixed points are the stationary points of the penalised objective and an infinite prior gives codes that are exactly zero (the
  residual-free limit is reproduced exactly; tested).
  w = campaign-capped capture weights (data.capped_weights), W = their total (capture-equivalents). Own-campaign masking: an atom of the
  row's own campaign can never explain the row, so every atom's weight at x is learned from OTHER campaigns' photographs there (shared =
  configurations that recur across campaigns; the held-out-campaign task, mirrored in training). lambda = kappa x W0 with kappa = h/2 and h
  the capture-weighted mean curvature of a row's energy score along the appearance directions at the rows' CURRENT laws (own campaign
  code), measured exactly at the start of every epoch: a campaign of W_k capture-equivalents is then shrunk by about W0 / (W0 + W_k) or
  more in average directions towards its provider code (and providers towards the centre): principled shrinkage of sparse and singleton
  campaigns; the realised shrinkage and a sandwich uncertainty are reported per campaign. (Calibrated once at the starting law instead, the
  prior under-shrank on real rows: the learned directions at the fitted laws carry far more curvature, and single-capture campaigns were
  shrunk by a median 0.27 in average directions instead of about 0.89.)
Unseen campaign of provider p (held-out inference; NO code is fitted from its photographs):
  predictive_p(x) = sum_{k fit campaign of p} omega_k|p softmax(s(x) + U a_k)      (probabilities averaged over the fitted code distribution)
  predictive_any(x) = sum_p omega_p predictive_p(x)                                  (provider unknown / location-only information)
  These are mixtures of softmaxes, not the reference shared law: a zero (central) code and averaged probabilities differ; both are reported.
residual=False gives the residual-free limit (W0 -> infinity) of the same field; the balancing-only control is the r3 field with capped
weights and own-CAPTURE masking (stages.VARIANTS)."""
import math
import numpy as np, torch, torch.nn as nn
from biel_field_ms_r3.field import FieldModel
from biel_field_ms_r3.scores import es_mixture


class SharedCampaignField(FieldModel):
    def __init__(self, M, footprint, cell_sizes_m, n_features, hidden, log_marginal, campaign_provider, omega_p, omega_kp, q=8, residual=True, seed=0):
        super().__init__('multires', M, footprint, cell_sizes_m, n_features, hidden, log_marginal)
        self.residual = bool(residual); self.q = int(q); cp = torch.as_tensor(np.asarray(campaign_provider), dtype=torch.long); K = len(cp); P = len(omega_p)
        self.register_buffer('campaign_provider', cp); self.register_buffer('omega_p', torch.as_tensor(np.asarray(omega_p), dtype=torch.float32))
        self.register_buffer('omega_kp', torch.as_tensor(np.asarray(omega_kp), dtype=torch.float32))
        onehot = torch.zeros(K, P); onehot[torch.arange(K), cp] = 1.0; self.register_buffer('onehot', onehot)              # (K, P) campaign -> provider
        self.register_buffer('omega_k', self.omega_p[cp] * self.omega_kp)                                                    # (K,) share of all fit captures
        self.register_buffer('within', (onehot * self.omega_kp[:, None]).T.contiguous())                                    # (P, K) within-provider weights
        self.register_buffer('lam_e', torch.tensor(0.0)); self.register_buffer('lam_mu', torch.tensor(0.0))
        if self.residual:
            g = torch.Generator().manual_seed(int(seed)); self.V = nn.Parameter(torch.randn(M, self.q, generator=g)); self.mu = nn.Parameter(torch.zeros(P, self.q)); self.e = nn.Parameter(torch.zeros(K, self.q))

    # ------------------------------------------------------------------ residual parameterisation
    def U(self): return self.V / self.V.pow(2).mean(0, keepdim=True).clamp(min=1e-12).sqrt()

    def raw_codes(self):
        """(K, q) raw campaign codes a_k = mu_p(k) + e_k (dense matmuls only: deterministic on every device)."""
        return self.onehot @ self.mu + self.e

    def central_code(self):
        """(q,) the size-biased central code c = sum_k omega_k a_k of the raw codes."""
        return self.omega_k @ self.raw_codes()

    def codes(self):
        """(K, q) the codes as they enter the logits: a_k - c (their size-biased mean is zero by construction)."""
        a = self.raw_codes(); return a - (self.omega_k @ a)[None]

    def centred(self):
        """(mu~ (P, q), e~ (K, q)) for reporting: provider codes relative to the central code and campaign codes relative to their provider's
        size-biased mean (sum_p omega_p mu~_p = 0; within each provider sum_k omega_k|p e~_k = 0; mu~_p(k) + e~_k = the entering code)."""
        ebar = self.within @ self.e; mu = self.mu + ebar - self.central_code()[None]; e = self.e - self.onehot @ ebar; return mu, e

    def penalty(self):
        """The prior term (reported; applied as a proximal step by the fitting loop, not through the loss)."""
        if not self.residual: return torch.zeros((), device=self.bias.device)
        return self.lam_e * (self.e ** 2).sum() + self.lam_mu * (self.mu ** 2).sum()

    def shared_logits(self, xy):
        """Logits of the reference shared law: s(x) (the entering codes are centred, so the central campaign's code is zero)."""
        return self.logits(xy)

    def campaign_logits(self, xy, kidx):
        """Logits of fit rows under their OWN campaign code (training / description)."""
        lg = self.logits(xy)
        if self.residual: lg = lg + self.codes()[kidx] @ self.U().T
        return lg

    def tilts(self):
        """(K, M) logit tilt of every fit campaign."""
        return self.codes() @ self.U().T


def own_mask(atom_capture, atom_unit, capture, unit, mode):
    """(B, M) True where an atom may NOT explain the row: its own capture always; with mode 'own_campaign' also every atom of its campaign unit."""
    m = atom_capture[None, :] == capture[:, None]
    if mode == 'own_campaign': m = m | (atom_unit[None, :] == unit[:, None])
    elif mode != 'own_capture': raise ValueError(f'unknown mask mode {mode}')
    return m


def batch_loss(model, X, d, w, cap, unit, kidx, atom_cap, atom_unit, Dpp, mask_mode, W_total, nodes=None, lam=0.0):
    """Training loss of one batch: the r3 atom-field objective, i.e. the weighted mean energy score of each row's law plus lam x the
    neighbourhood term (r3 field.batch_loss): for sampled lattice nodes per rung, the energy distance (up to the members' own constant)
    between the aggregate of the members' laws and the members' observed configurations. Every law here is the row's (member's) law under
    the variant's mask and, for the shared / campaign field, its own campaign code. The prior acts through the proximal step (fitting.py);
    its value is reported. nodes: per rung (Xm, dm, wm, capm, unitm, kidxm, node_of, n_nodes) from stages.node_batch."""
    res = getattr(model, 'residual', False)
    lg = model.campaign_logits(X, kidx) if res else model.logits(X)
    pi = torch.softmax(lg.masked_fill(own_mask(atom_cap, atom_unit, cap, unit, mask_mode), float('-inf')), -1)
    es = es_mixture(pi, d, Dpp); wn = w / w.sum(); data = (wn * es).sum()   # the r3 arithmetic (the balancing-only limit reproduces r3 exactly)
    parts = dict(obs=float(data.detach())); loss = data
    if nodes and lam > 0:
        terms = []
        for Xm, dm, wm, capm, unitm, kidxm, node_of, n_nodes in nodes:
            lgm = model.campaign_logits(Xm, kidxm) if res else model.logits(Xm)
            pm = torch.softmax(lgm.masked_fill(own_mask(atom_cap, atom_unit, capm, unitm, mask_mode), float('-inf')), -1)
            Wn = torch.zeros(n_nodes, len(Xm), device=pm.device, dtype=pm.dtype); Wn[node_of, torch.arange(len(Xm), device=pm.device)] = wm
            Wn = Wn / Wn.sum(1, keepdim=True).clamp(min=1e-12); piN = Wn @ pm
            cross = (Wn * (dm @ piN.T).T).sum(1); self_ = ((piN @ Dpp) * piN).sum(1); terms.append((2 * cross - self_).mean())
        nb = torch.stack(terms).mean(); parts['nbr'] = float(nb.detach()); loss = data + lam * nb
    with torch.no_grad(): pen = model.penalty() / W_total if res else torch.zeros((), device=data.device)
    parts['pen'] = float(pen); return loss, parts


def _chunk(n_rows, M, target=2 ** 25):
    return max(1, int(target // max(1, n_rows * M)))


@torch.no_grad()
def predictive(model, X, provider, mode='provider', exclude_kidx=None, row_chunk=512, mask=None):
    """Unseen-campaign law (B, M) at positions X (B, 2) for rows of `provider` (B,). mode 'provider' | 'any' | 'shared'. exclude_kidx (B,)
    removes the row's own fit campaign from the mixture (in-sample description of fit rows as if their campaign were unseen; the mixture is
    renormalised over the provider's other campaigns; a provider with no other campaign falls back to the 'any' law without the row's
    campaign). mask (B, M) True = atom excluded for that row (every component uses the same mask). Models without a residual return
    softmax(s(x)) for every mode. Probabilities are averaged, never logits."""
    lg = model.logits(X); B, M = lg.shape
    if mask is not None: lg = lg.masked_fill(mask, float('-inf'))
    if not getattr(model, 'residual', False) or mode == 'shared': return torch.softmax(lg, -1)
    T = model.tilts(); cp = model.campaign_provider; wkp = model.omega_kp; P = model.omega_p.shape[0]; out = torch.zeros(B, M, device=lg.device)
    def mix(rows, ks, w):   # sum_k w_k softmax(lg[rows] + T_k), chunked over campaigns and rows
        acc = torch.zeros(len(rows), M, device=lg.device)
        for r0 in range(0, len(rows), row_chunk):
            rr = rows[r0:r0 + row_chunk]; kc = _chunk(len(rr), M)
            for k0 in range(0, len(ks), kc):
                kk = ks[k0:k0 + kc]; acc[r0:r0 + len(rr)] += (torch.softmax(lg[rr][:, None, :] + T[kk][None], -1) * w[kk][None, :, None]).sum(1)
        return acc
    provs = range(P) if mode == 'any' else torch.unique(provider).tolist()
    for p in provs:
        ks = torch.nonzero(cp == p).flatten()
        rows = torch.arange(B, device=lg.device) if mode == 'any' else torch.nonzero(provider == p).flatten()
        if not len(rows): continue
        if not len(ks):   # provider without fit campaigns: the location-only law for its rows (flagged by the caller)
            if mode == 'any': continue
            out[rows] = predictive(model, X[rows], provider[rows], 'any', None if exclude_kidx is None else exclude_kidx[rows], row_chunk, None if mask is None else mask[rows]); continue
        part = mix(rows, ks, wkp)
        if exclude_kidx is not None:   # remove each row's own campaign exactly: (full - w_own law_own) / (1 - w_own)
            ex = exclude_kidx[rows]; own = cp[ex] == p
            if own.any():
                r_own = rows[own]; k_own = ex[own]; w_own = wkp[k_own]; law_own = torch.softmax(lg[r_own] + T[k_own], -1)
                solo = w_own >= 1 - 1e-6
                part[own] = torch.where(solo[:, None], part[own], (part[own] - w_own[:, None] * law_own) / (1 - w_own[:, None]).clamp(min=1e-12))
                if solo.any():   # the provider's only campaign is excluded
                    where = torch.nonzero(own).flatten()[solo]
                    if mode == 'any': part[where] = 0.0   # the provider contributes nothing; the final renormalisation reweights the others
                    else:   # fall back to the other providers' location-only mixture
                        alt = torch.zeros(int(solo.sum()), M, device=lg.device); wsum = 0.0
                        for p2 in range(P):
                            if p2 == p: continue
                            k2 = torch.nonzero(cp == p2).flatten()
                            if len(k2): alt += model.omega_p[p2] * mix(r_own[solo], k2, wkp); wsum += float(model.omega_p[p2])
                        part[where] = alt / max(wsum, 1e-12)
        out[rows] += (model.omega_p[p] * part) if mode == 'any' else part
    if mode == 'any': out = out / out.sum(-1, keepdim=True)
    return out


# ------------------------------------------------------------------ prior scale (kappa), re-measured on fit rows before every epoch
@torch.no_grad()
def curvature_along(lg, mk, U, d, Dp):
    """(B, q) exact second directional derivatives of each row's energy score ES(softmax(l over admissible atoms)) along each logit
    direction u_j. With pi = softmax(l), delta = u - pi.u, V = pi.delta^2 and r = d - D pi (ES = pi.d - pi'D pi / 2):
        d2 ES / dt2 = sum_m pi_m (delta_m^2 - V) r_m - (pi delta)' D (pi delta).
    Masked atoms carry pi = 0 and drop out."""
    pi = torch.softmax(lg.masked_fill(mk, float('-inf')), -1); r = d - pi @ Dp; delta = U[None] - (pi @ U)[:, None, :]
    pd = pi[:, :, None] * delta; V = (pd * delta).sum(1); t1 = (pd * delta * r[:, :, None]).sum(1) - V * (pi * r).sum(1, keepdim=True)
    B, M, q = pd.shape; Pq = pd.permute(0, 2, 1).reshape(B * q, M); t2 = ((Pq @ Dp) * Pq).sum(1).reshape(B, q)
    return t1 - t2


def measure_kappa(model, X, d, w, cap, unit, atom_cap, atom_unit, Dpp, mask_mode, n_rows=16384, seed=0, device='cpu', chunk=1024, kidx=None, strict=True):
    """kappa = h / 2, h = the capture-weighted mean over a seeded subsample of fit rows of the second directional derivative of the row's
    energy score along each appearance direction (columns of the CURRENT U), averaged over directions, at the row's current law: its own
    campaign code when kidx is given (the residual field), the field's law otherwise. Exact and analytic (curvature_along) in float64.
    Fails closed when h is not finite and positive (strict); otherwise the record says so (positive=False) and the caller decides."""
    dev = torch.device(device); g = np.random.default_rng(seed); n = len(X); idx = np.sort(g.choice(n, min(n_rows, n), replace=False)); own = kidx is not None and getattr(model, 'residual', False)
    U = model.U().detach().to(dev, torch.float64); Dp = torch.as_tensor(Dpp, dtype=torch.float64, device=dev); tot = 0.0; wt = 0.0
    ac = torch.as_tensor(atom_cap, device=dev); au = torch.as_tensor(atom_unit, device=dev)
    for s in range(0, len(idx), chunk):
        ii = idx[s:s + chunk]; x = torch.from_numpy(X[ii]).to(dev)
        with torch.no_grad(): lg = (model.campaign_logits(x, torch.as_tensor(kidx[ii], device=dev).long()) if own else model.logits(x)).to(torch.float64)
        mk = own_mask(ac, au, torch.as_tensor(cap[ii], device=dev), torch.as_tensor(unit[ii], device=dev), mask_mode); dd = torch.from_numpy(np.asarray(d[ii], np.float64)).to(dev)
        h = curvature_along(lg, mk, U, dd, Dp).mean(1); ww = torch.from_numpy(np.asarray(w[ii], np.float64)).to(dev); tot += float((ww * h).sum()); wt += float(ww.sum())
    hbar = tot / max(wt, 1e-300); ok = bool(math.isfinite(hbar) and hbar > 0)
    if strict and not ok: raise ValueError(f'prior scale refused: mean energy-score curvature along the appearance directions is {hbar} (must be finite and positive)')
    return dict(h=hbar, kappa=hbar / 2, positive=ok, rows=int(len(idx)), directions=int(U.shape[1]), seed=int(seed), method='exact analytic second directional derivative (float64)', at='own campaign laws' if own else 'field laws')


def set_prior(model, kappa, W0_campaign, W0_provider):
    model.lam_e.fill_(float(kappa) * float(W0_campaign)); model.lam_mu.fill_(float(kappa) * float(W0_provider))
    return dict(lambda_campaign=float(model.lam_e), lambda_provider=float(model.lam_mu), W0_campaign=float(W0_campaign), W0_provider=float(W0_provider), kappa=float(kappa))


# ------------------------------------------------------------------ residual diagnostics: curvature shrinkage proxies (uncertainty withheld)
def curvature_matrix(lg, mk, U, d, Dp):
    """(B, q, q) exact Hessians of each row's energy score ES(softmax(l over admissible atoms)) along the logit directions U (columns u_j):
        H_jl = sum_m pi_m (delta_mj delta_ml - C_jl) r_m - (pi delta_j)' D (pi delta_l),
    delta = u - pi.u, C_jl = sum_m pi_m delta_mj delta_ml, r = d - D pi (the bilinear form of curvature_along; its diagonal)."""
    pi = torch.softmax(lg.masked_fill(mk, float('-inf')), -1); r = d - pi @ Dp; delta = U[None] - (pi @ U)[:, None, :]; pd = pi[:, :, None] * delta
    C = torch.einsum('bmj,bml->bjl', pd, delta); t1 = torch.einsum('bmj,bml,bm->bjl', pd, delta, r) - C * (pi * r).sum(1)[:, None, None]
    return t1 - torch.einsum('bmj,bml->bjl', pd, torch.matmul(Dp, pd))


SHRINK_STATUS = ('curvature proxy computed', 'curvature not positive definite: the average-direction proxy is undefined', 'fixed at zero by an infinite prior')
DIAGNOSTICS_DEFINITION = ('LOCAL CURVATURE PROXIES, conditional on s, U and every other code, of the POINTWISE energy-score term of the objective over ALL fit rows '
                          '(campaign-capped weights, the variant\'s mask, each row at its own code): the global centring makes a raw campaign code e_k act on every row '
                          'with derivative (1[k_i = k] - omega_k) U and a raw provider code mu_p with (1[p_i = p] - omega_p) U, so H_k = (1 - omega_k)^2 A_k + omega_k^2 (A - A_k) '
                          'and H_p = (1 - omega_p)^2 B_p + omega_p^2 (A - B_p) with A the summed row Hessians U\' d2ES U, A_k / B_p those of the campaign / provider. The '
                          'neighbourhood term (lam = 1) is NOT included. Shrinkage proxies 2 lambda / (lambda_max(H) + 2 lambda) (best-informed direction) and '
                          'tr(2 lambda (H + 2 lambda I)^-1) / q (average over directions) refer to the raw parameters the prior acts on; they are local quadratic '
                          'approximations at the fitted state, not measured fractions removed. No sampling uncertainty is estimated: no calibrated estimator is certified '
                          '(sd_rms is withheld as unavailable). The reported codes are the centred (reference) codes a_k - c.')


def residual_diagnostics(model, X, d, w, cap, unit, kidx, atom_cap, atom_unit, Dpp, mask_mode, device='cpu', batch=512):
    """Per fit campaign and provider: the centred (reference) code, its norm, the own part's norm, and the curvature shrinkage proxies of
    DIAGNOSTICS_DEFINITION (exact float64 Hessians of the all-row pointwise objective through the centring). Uncertainty: withheld."""
    dev = torch.device(device); model = model.to(dev).eval(); K, q = model.e.shape; P = model.mu.shape[0]; cp_np = model.campaign_provider.cpu().numpy()
    with torch.no_grad():
        U = model.U().detach().to(torch.float64); om = model.omega_k.detach().double().cpu().numpy(); mu_t, e_t = model.centred(); ctr = (mu_t[model.campaign_provider] + e_t).cpu().numpy()
    ac = torch.as_tensor(atom_cap, device=dev); au = torch.as_tensor(atom_unit, device=dev); Dp = torch.as_tensor(Dpp, dtype=torch.float64, device=dev); A_k = np.zeros((K, q, q)); A = np.zeros((q, q))
    for s in range(0, len(X), batch):
        sl = slice(s, s + batch); x = torch.from_numpy(X[sl]).to(dev); kk = torch.from_numpy(kidx[sl]).to(dev).long()
        mk = own_mask(ac, au, torch.from_numpy(cap[sl]).to(dev), torch.from_numpy(unit[sl]).to(dev), mask_mode); dd = torch.from_numpy(np.asarray(d[sl], np.float64)).to(dev)
        with torch.no_grad(): lg = model.campaign_logits(x, kk).to(torch.float64); Q = curvature_matrix(lg, mk, U, dd, Dp) * torch.from_numpy(np.asarray(w[sl], np.float64)).to(dev)[:, None, None]
        Qn = Q.cpu().numpy(); np.add.at(A_k, kidx[sl], Qn); A += Qn.sum(0)
    B_p = np.zeros((P, q, q)); np.add.at(B_p, cp_np, A_k); om_p = np.bincount(cp_np, weights=om, minlength=P)
    H = (1 - om)[:, None, None] ** 2 * A_k + (om ** 2)[:, None, None] * (A[None] - A_k); Hp = (1 - om_p)[:, None, None] ** 2 * B_p + (om_p ** 2)[:, None, None] * (A[None] - B_p)
    lam_e = float(model.lam_e); lam_mu = float(model.lam_mu); I = np.eye(q)
    def proxies(Hm, lam):
        n = len(Hm); best = np.full(n, np.nan); mean = np.full(n, np.nan); st = np.zeros(n, np.int8)
        if not math.isfinite(lam): return np.ones(n), np.ones(n), np.full(n, 2, np.int8)
        for i in range(n):
            Hs = (Hm[i] + Hm[i].T) / 2; ev = np.linalg.eigvalsh(Hs); best[i] = 2 * lam / (max(float(ev.max()), 0.0) + 2 * lam)
            if float(ev.min()) + 2 * lam <= 0: st[i] = 1; continue
            mean[i] = float(np.trace(2 * lam * np.linalg.inv(Hs + 2 * lam * I)) / q)
        return best, mean, st
    sb, sm, st = proxies(H, lam_e); pb, pm, pst = proxies(Hp, lam_mu)
    fixed = not (math.isfinite(lam_e) and math.isfinite(lam_mu))
    out = dict(code=np.zeros((K, q)) if fixed else ctr, code_norm=np.zeros(K) if fixed else np.linalg.norm(ctr, axis=1), e_norm=np.zeros(K) if fixed else e_t.norm(dim=1).cpu().numpy(),
               shrinkage=sb, shrinkage_mean=sm, status=st, H_trace=np.einsum('kii->k', H), H_min_eig=np.array([float(np.linalg.eigvalsh((h + h.T) / 2).min()) for h in H]),
               weight=np.bincount(kidx, weights=np.asarray(w, np.float64), minlength=K), rows=np.bincount(kidx, minlength=K), sd_rms=np.full(K, np.nan), status_names=np.asarray(SHRINK_STATUS))
    prov = dict(code=np.zeros((P, q)) if fixed else mu_t.detach().cpu().numpy(), shrinkage=pb, shrinkage_mean=pm, status=pst, H_trace=np.einsum('kii->k', Hp))
    return out, prov
