"""Compact encounter model, revision r2 (review finding F7 / M2 closed here): context views -> shared encoder -> compact setting state Z (K slots x d_z)
-> query-conditioned decoder -> unit aligned feature at every query position. Every bit of observational content passes through Z: the decoder
receives Z and the query only, and the model holds no embedding indexed by capture, setting, campaign or place (the forward takes arrays, never ids).

Capacity (F7): the latent pooling yields K slots of width d_model, projected to d_z; the EFFECTIVE capacity of Z is K * min(d_model, d_z)
independent coordinates. A budget with d_z > d_model is redundant (an overparameterised factorisation of the same bottleneck) and is refused by
`build`; `parameter_counts` records nominal and effective capacity. The decoder is identical across budgets except the single projection d_z ->
d_model; the encoder's token transformer is identical across budgets and arms.

Arms: spatial (features + position + direction + camera), pooled (the same encoder without position and direction embeddings; DINO features may
still carry position, which is reported, not assumed away), prior (no context: a learned constant Z). Unknown heading and unknown field of view
are explicit learned states, never NaN."""
import math
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from .common import GRID, D_FEAT, PROVIDERS

ARMS = ('prior', 'pooled', 'spatial')


def fourier(x, n=8):
    f = (2.0 ** torch.arange(n, device=x.device, dtype=x.dtype)) * math.pi; a = x[..., None] * f; return torch.cat([torch.sin(a), torch.cos(a)], -1).flatten(-2)


class Query(nn.Module):
    """Embeds a query / token's circumstances: image position (r, c), heading (sin, cos, known) or the unknown vector, FOV or the unknown vector, provider."""
    def __init__(self, d_model, n_fourier=6):
        super().__init__(); self.nf = n_fourier; self.pos = nn.Linear(2 * 2 * n_fourier, d_model); self.dirn = nn.Linear(3, d_model); self.unknown = nn.Parameter(torch.zeros(d_model)); self.cam = nn.Linear(1, d_model); self.cam_unknown = nn.Parameter(torch.zeros(d_model)); self.prov = nn.Embedding(len(PROVIDERS) + 1, d_model)

    def forward(self, pos, heading, hfov, provider, use_pos=True, use_dir=True):
        fk = torch.isfinite(hfov); hf = torch.where(fk, hfov, torch.zeros_like(hfov)); e = torch.where(fk[..., None], self.cam((hf[..., None] / 180.0 - 0.4)), self.cam_unknown.expand(*hfov.shape, -1)) + self.prov(provider)
        if use_pos: e = e + self.pos(fourier(pos, self.nf))
        if use_dir:
            known = torch.isfinite(heading); h = torch.where(known, heading, torch.zeros_like(heading))
            e = e + torch.where(known[..., None], self.dirn(torch.stack([torch.sin(h), torch.cos(h), torch.ones_like(h)], -1)), self.unknown.expand_as(e))
        return e


class EncounterModel(nn.Module):
    def __init__(self, d_feat=D_FEAT, d_model=192, n_heads=4, enc_layers=2, dec_layers=2, k_slots=8, d_z=32, arm='spatial', dropout=0.0):
        super().__init__(); assert arm in ARMS; self.arm, self.k, self.d_z, self.d_feat, self.d_model = arm, k_slots, d_z, d_feat, d_model
        self.tok = nn.Linear(d_feat, d_model); self.q = Query(d_model)
        if arm != 'prior':
            self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout, batch_first=True, norm_first=True), enc_layers, enable_nested_tensor=False)
            self.latent = nn.Parameter(torch.randn(k_slots, d_model) * 0.02); self.pool = nn.MultiheadAttention(d_model, n_heads, batch_first=True); self.to_z = nn.Linear(d_model, d_z)
        else: self.z_const = nn.Parameter(torch.zeros(k_slots, d_z))
        self.from_z = nn.Linear(d_z, d_model); self.dec = nn.TransformerDecoder(nn.TransformerDecoderLayer(d_model, n_heads, 4 * d_model, dropout, batch_first=True, norm_first=True), dec_layers)
        self.out = nn.Linear(d_model, d_feat)

    @property
    def budget(self): return self.k * self.d_z
    @property
    def effective_capacity(self): return self.k * min(self.d_model, self.d_z)

    def encode(self, ctx):
        if self.arm == 'prior': B = ctx['provider'].shape[0]; return self.z_const[None].expand(B, -1, -1)
        spatial = self.arm == 'spatial'; e = self.tok(ctx['X']) + self.q(ctx['pos'], ctx['heading'], ctx['hfov'], ctx['provider'], use_pos=spatial, use_dir=spatial)
        pad = ~ctx['mask']; h = self.enc(e, src_key_padding_mask=pad); lat = self.latent[None].expand(h.shape[0], -1, -1)
        z, _ = self.pool(lat, h, h, key_padding_mask=pad, need_weights=False); return self.to_z(z)

    def decode(self, z, qry):
        m = self.from_z(z); e = self.q(qry['pos'], qry['heading'], qry['hfov'], qry['provider']); h = self.dec(e, m); return F.normalize(self.out(h), dim=-1)

    def forward(self, ctx, qry): return self.decode(self.encode(ctx), qry)

    def parameter_counts(self):
        enc = sum(p.numel() for n, p in self.named_parameters() if n.split('.')[0] in ('tok', 'enc', 'latent', 'pool', 'to_z', 'z_const'))
        dec = sum(p.numel() for n, p in self.named_parameters() if n.split('.')[0] in ('from_z', 'dec', 'out', 'q'))
        return dict(total=int(sum(p.numel() for p in self.parameters())), encoder=int(enc), decoder=int(dec), budget=self.budget, effective_capacity=self.effective_capacity, k_slots=self.k, d_z=self.d_z, d_model=self.d_model)


def feature_loss(pred, target, scored):
    d = ((pred - target) ** 2).sum(-1); w = scored.float(); return (d * w).sum() / w.sum().clamp(min=1)


def check_budget(cfg_model):
    """A budget is attainable only when d_z <= d_model (otherwise its effective capacity equals the d_model bottleneck: redundant)."""
    if cfg_model['d_z'] > cfg_model['d_model']: raise ValueError(f'redundant budget: d_z {cfg_model["d_z"]} > d_model {cfg_model["d_model"]} (effective capacity k * d_model = {cfg_model["k_slots"] * cfg_model["d_model"]})')
    return cfg_model['k_slots'] * cfg_model['d_z']


def build(cfg, arm):
    check_budget(cfg); return EncounterModel(d_feat=cfg['d_feat'], d_model=cfg['d_model'], n_heads=cfg['n_heads'], enc_layers=cfg['enc_layers'], dec_layers=cfg['dec_layers'], k_slots=cfg['k_slots'], d_z=cfg['d_z'], arm=arm, dropout=cfg.get('dropout', 0.0))


def id_free(model, n_captures_hint=None):
    for n, m in model.named_modules():
        if isinstance(m, nn.Embedding) and m.num_embeddings != len(PROVIDERS) + 1: return False, f'{n}: embedding with {m.num_embeddings} rows'
    return True, 'only the provider embedding'
