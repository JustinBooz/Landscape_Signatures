"""Guarded joint learning (engineering generation 2026-10-16, WP3): explicit protection of between-observation diversity next to the fixed-
target retention terms, and ONE alternative to raw latent-density maximisation. Everything here is an engineering choice recorded in the
2026-10-16 recipe, not a user-adopted scientific constant.

Diversity (anti-collapse) terms. A batch of 32 cannot establish the rank of a 256-dimensional code, so the statistics are computed over a
capture-diverse pool: the current batch plus a bank of recent detached codes (`CodeBank`, FIFO, capture ids and capture weights kept). The
gradient flows through the batch rows only. Variance term: mean over dimensions of relu(gamma - std_d) on the pool (VICReg's hinge,
capture-weighted); covariance term: mean squared off-diagonal entry of the pool's weighted covariance. The terms are active only when the pool
holds at least `diversity_min_captures` distinct captures (reported until then). Effective rank of the pool is a diagnostic, not a loss. These
terms protect spread; they do not establish semantic structure, which the fixed-target retention terms and the later read-out must show.

Alignment alternative (`geo_objective = 'align'`). Observed image / location pairing is the camera position of each photograph; nothing else is
a verified pair. The image code is aligned to location-conditioned PROTOTYPES on the code sphere: a mixture of von Mises-Fisher-like
components with FIXED concentration kappa (no learned scale, so no incentive to shrink the code), L_align = -log sum_k w_k(x) exp(kappa cos(z,
m_k(x))) up to the constant normaliser: a support-correct directional law on the sphere. Several prototypes per location keep several
configurations at one place; a distant analogue is never pushed away because the term has NO contrastive negatives: an InfoNCE denominator
over other locations would declare every unpaired location a negative and penalise distant visual analogues and alternative plausible
locations, which conflicts with a distribution-valued geography (documented conflict; the coherent minimal alternative is this negative-free
directional alignment, whose location-informativeness therefore relies on the diversity terms rather than on repulsion). The density heads
(conditional, single, unconditional) are still fitted on detached codes inside the run as read-outs; the final read-out is fitted on fixed
codes by `readout.py`.

Selection policy. The inherited stop objective sums every non-comparator family, so geography shaped checkpoint selection even when its
gradient was detached. With `stop_families` set, the stop rule reads only the fixed-target families (visual, geometry, relations, language,
retention); geography / alignment / diversity are reported but never select the checkpoint; the same rule applies to every control."""
import math
import torch, torch.nn as nn, torch.nn.functional as F
from .model import FourierCoords, mlp

FIXED_TARGET_FAMILIES = ('scene_content', 'scene_geometry', 'relation_local', 'relation_scene', 'language', 'retain')


class CodeBank:
    """FIFO of detached codes with capture ids and weights (state is checkpointed for exact resume)."""
    def __init__(self, d, size=4096, device='cpu'):
        self.size = int(size); self.z = torch.zeros(self.size, d, device=device); self.cap = torch.full((self.size,), -1, dtype=torch.long, device=device); self.w = torch.zeros(self.size, device=device); self.ptr = 0; self.count = 0

    def push(self, z, cap, w):
        z = z.detach(); n = len(z); idx = (torch.arange(n, device=z.device) + self.ptr) % self.size; self.z[idx] = z; self.cap[idx] = cap; self.w[idx] = w; self.ptr = int((self.ptr + n) % self.size); self.count = min(self.count + n, self.size)

    def distinct_captures(self): return int(torch.unique(self.cap[:self.count]).numel()) if self.count else 0
    def state_dict(self): return dict(z=self.z.cpu(), cap=self.cap.cpu(), w=self.w.cpu(), ptr=self.ptr, count=self.count, size=self.size)
    def load_state_dict(self, s): self.z.copy_(s['z'].to(self.z.device)); self.cap.copy_(s['cap'].to(self.cap.device)); self.w.copy_(s['w'].to(self.w.device)); self.ptr = s['ptr']; self.count = s['count']


def diversity_terms(z, cap, w, bank, gamma=0.3, min_captures=512, eps=1e-4):
    """Variance hinge and covariance penalty on the pool (batch + bank), capture-weighted; gradients through the batch only. Returns (losses dict,
    diagnostics dict). Below `min_captures` distinct captures in the pool the losses are absent and the diagnostics say so."""
    D = {}; L = {}
    if bank is not None and bank.count:
        zp = torch.cat([z, bank.z[:bank.count]]); wp = torch.cat([w, bank.w[:bank.count]]); caps = torch.cat([cap, bank.cap[:bank.count]])
    else: zp, wp, caps = z, w, cap
    n_cap = int(torch.unique(caps).numel()); D['diversity_pool_rows'] = float(len(zp)); D['diversity_pool_captures'] = float(n_cap)
    wn = wp / wp.sum().clamp(min=1e-12); mu = (zp * wn[:, None]).sum(0); zc = zp - mu; var = (zc ** 2 * wn[:, None]).sum(0); std = torch.sqrt(var + eps)
    cov = (zc * wn[:, None]).T @ zc; d = zp.shape[1]; off = cov - torch.diag(torch.diag(cov))
    with torch.no_grad():
        eig = torch.linalg.eigvalsh(cov.detach()).clamp(min=0); p = eig / eig.sum().clamp(min=1e-12); D['diversity_effective_rank'] = float(torch.exp(-(p[p > 0] * torch.log(p[p > 0])).sum())); D['diversity_std_mean'] = float(std.mean())
    if n_cap >= min_captures:
        L['diversity_variance'] = F.relu(gamma - std).mean(); L['diversity_covariance'] = (off ** 2).sum() / (d * (d - 1))
    else: D['diversity_inactive'] = 1.0
    return L, D


class GeoPrototypes(nn.Module):
    """Location-conditioned prototypes on the code sphere; fixed concentration kappa. Prototype weights are UNIFORM by default: learned mixture
    weights with a fixed concentration collapse the mixture onto one prototype per location (rich-get-richer; observed on the synthetic world,
    where the two configurations at one place ended on one prototype), so the weights are left to the read-out fitted afterwards on fixed
    codes; `weights='learned'` keeps the alternative available."""
    def __init__(self, d_z, K=8, d_hidden=256, scales_m=(15000., 5000., 2000., 1000., 500., 250.), half_width_m=7500., n_layers=2, kappa=16.0, seed=0, weights='uniform'):
        super().__init__(); self.K, self.d, self.kappa, self.weights = K, d_z, float(kappa), weights; self.basis = FourierCoords(scales_m, half_width_m); layers = [nn.Linear(self.basis.dim, d_hidden), nn.GELU()]
        for _ in range(n_layers - 1): layers += [nn.Linear(d_hidden, d_hidden), nn.GELU()]
        n_out = K * d_z + (K if weights == 'learned' else 0); self.net = nn.Sequential(*layers, nn.Linear(d_hidden, n_out)); nn.init.zeros_(self.net[-1].bias); self.net[-1].weight.data.mul_(0.1); g = torch.Generator().manual_seed(seed); self.m0 = nn.Parameter(torch.randn(K, d_z, generator=g) * 0.5)

    def params(self, x):
        raw = self.net(self.basis(x)); B = x.shape[0]
        if self.weights == 'learned': logw = F.log_softmax(raw[:, :self.K], -1); raw = raw[:, self.K:]
        else: logw = torch.full((B, self.K), -math.log(self.K), device=x.device)
        m = F.normalize(raw.reshape(B, self.K, self.d) + self.m0, dim=-1); return logw, m

    def log_prob(self, z, x):
        """log sum_k w_k exp(kappa cos(z, m_k)) (the vMF mixture log density up to its constant normaliser)."""
        logw, m = self.params(x); cos = (F.normalize(z, dim=-1)[:, None, :] * m).sum(-1); return torch.logsumexp(logw + self.kappa * cos, -1)

    def responsibilities(self, z, x):
        logw, m = self.params(x); cos = (F.normalize(z, dim=-1)[:, None, :] * m).sum(-1); return torch.softmax(logw + self.kappa * cos, -1)


def alignment_terms(proto, z, x, x_ok, w, grad_scale=1.0):
    """Capture-weighted negative directional log-likelihood of the codes under the location prototypes; `grad_scale` = the share of its gradient
    that reaches the image route (1 = the alternative objective in full)."""
    zg = z * grad_scale + z.detach() * (1.0 - grad_scale); wn = w * x_ok.float(); wn = wn / wn.sum().clamp(min=1e-12); return {'align_vmf': -(wn * proto.log_prob(zg, x)).sum() / math.log(proto.K + 1)}


def stop_objective_families(cfg): return tuple(cfg['stop_families']) if cfg.get('stop_families') else None


def selection_policy():
    return dict(rule='matched across variants: (1) every fixed-target outcome (scene content cosine / presence AP, scene geometry, scene and local relations, language cosines, scene3 retention) at or above the frozen-heads control\'s bootstrap lower bound; (2) code diagnostics reported (effective rank, decoder amplification, retrieval agreement), with z_std >= 0.10 as the incumbent operational gate; '
                     '(3) the geographic read-out fitted on FIXED codes by readout.py under the same protocol, compared by the energy scores in the fixed target spaces, the paired difference to the raw-teacher nearest captures, and the full calibration histogram; (4) among candidates passing (1)-(2), the one-standard-error rule on the paired image energy score toward the simpler representation (detached)',
                checkpoint='inside each fit the stop rule reads only the fixed-target families (stop_families); geography / alignment / diversity never select the checkpoint', status='engineering choice recorded 2026-10-16; not a user-adopted constant; no sweep executed')
