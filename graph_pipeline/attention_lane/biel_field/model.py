"""The Biel field model (engineering generation 2026-10-14; design `v2/biel_field_training_design_20261014.md` §4-5).

Shared hierarchy on top of the frozen v3 outputs: per patch a local code h_i = adapter([a_i, c_i], position); per part a code q_k (mean of
its patches, refined); per ordered part pair a relation code r_ab; per image a scene code z (four learned slots over the local codes,
256-d by default). Three interfaces read the SAME codes: (1) a visual / relational decoder that receives z and a requested position
only (no patch-latent bypass) and, for relations, z and the two parts' positions / extents only; (2) a language interface that maps
local / part / scene codes into the frozen DINO.txt patch space (inherited alignment; a paired-text term exists but is inactive without
verified pairs); (3) a geographic conditional density p_phi(z | x): a mixture of K diagonal Gaussians in scene coordinates with
bounded standard deviations, a single-Gaussian comparator and an unconditional comparator trained on detached codes in the same run.

The image route never receives coordinates: `BielField.forward` takes the frozen outputs and the batch only; coordinates enter
`GeoDensity` alone. With `cfg['shared'] == 'frozen_v3'` the codes are the frozen v3 cells / parts / scene code and only the heads
train (the separately-fitted-heads control). `cfg['geo_detach']` stops the geographic term from updating the adapter (control).
Every size and weight is an engineering default recorded in the resolved recipe, not an empirical claim.

Engineering generation 2026-10-16 (guarded joint learning, `guarded.py`): optional diversity terms on a capture-diverse code pool and the
negative-free directional alignment alternative (`geo_objective = 'align'`), both enabled only by the 2026-10-16 recipe; the 2026-10-14
behaviour is unchanged when those keys are absent."""
import math, sys
import torch, torch.nn as nn, torch.nn.functional as F

RECIPE = 'biel_field_v1_20261014'
N_PARTS = 8
RELATION_SLICES = (('depth_order', slice(0, 3), 'rel_depth'), ('occlusion', slice(3, 7), 'rel_occl'), ('touch', slice(7, 9), 'rel_touch'))
LOG2PI = math.log(2 * math.pi)


def mlp(d_in, d_hidden, d_out): return nn.Sequential(nn.Linear(d_in, d_hidden), nn.GELU(), nn.Linear(d_hidden, d_out))


# ============================================================================================================== geography
class FourierCoords(nn.Module):
    """Multiscale coordinate basis: x in [-1, 1]^2 (units of the footprint half-width) -> [x, sin / cos at the registered wavelengths]."""
    def __init__(self, scales_m=(15000., 5000., 2000., 1000., 500., 250.), half_width_m=7500.):
        super().__init__(); self.register_buffer('w', torch.tensor([2 * math.pi * half_width_m / s for s in scales_m], dtype=torch.float32)); self.dim = 2 + 4 * len(scales_m)

    def forward(self, x):
        a = x[..., None] * self.w; return torch.cat([x, torch.sin(a).flatten(-2), torch.cos(a).flatten(-2)], -1)


class GeoDensity(nn.Module):
    """p_phi(z | x) = sum_k pi_k(x) N(z; mu_k(x), diag sigma_k(x)^2), sigma in [sigma_min, sigma_max] through a sigmoid (bounded variances).
    conditional=False gives the unconditional comparator (constant parameters). Component means carry a fixed random offset so the
    components are distinct at initialisation. Densities are per-image log-probabilities in nats; callers divide by d for reporting."""
    def __init__(self, d_z, K=8, d_hidden=256, sigma_min=0.05, sigma_max=2.0, conditional=True, scales_m=(15000., 5000., 2000., 1000., 500., 250.), half_width_m=7500., n_layers=2, seed=0):
        super().__init__(); self.K, self.d, self.smin, self.smax, self.conditional = K, d_z, float(sigma_min), float(sigma_max), conditional
        n_out = K + 2 * K * d_z
        if conditional:
            self.basis = FourierCoords(scales_m, half_width_m); layers = [nn.Linear(self.basis.dim, d_hidden), nn.GELU()]
            for _ in range(n_layers - 1): layers += [nn.Linear(d_hidden, d_hidden), nn.GELU()]
            self.net = nn.Sequential(*layers, nn.Linear(d_hidden, n_out)); nn.init.zeros_(self.net[-1].bias); self.net[-1].weight.data.mul_(0.1)
        else: self.theta = nn.Parameter(torch.zeros(n_out))
        g = torch.Generator().manual_seed(seed); self.mu0 = nn.Parameter(torch.randn(K, d_z, generator=g) * 0.5)

    def params(self, x):
        B = x.shape[0]; raw = self.net(self.basis(x)) if self.conditional else self.theta[None, :].expand(B, -1)
        logit = raw[:, :self.K]; mu = raw[:, self.K:self.K + self.K * self.d].reshape(B, self.K, self.d) + self.mu0; s = raw[:, self.K + self.K * self.d:].reshape(B, self.K, self.d)
        sigma = self.smin + (self.smax - self.smin) * torch.sigmoid(s)
        return F.log_softmax(logit, -1), mu, sigma

    def component_log_prob(self, z, x):
        logpi, mu, sigma = self.params(x); lp = (-0.5 * ((z[:, None, :] - mu) / sigma) ** 2 - torch.log(sigma) - 0.5 * LOG2PI).sum(-1); return logpi + lp

    def log_prob(self, z, x): return torch.logsumexp(self.component_log_prob(z, x), -1)
    def responsibilities(self, z, x): return torch.softmax(self.component_log_prob(z, x), -1)


# ============================================================================================================== shared codes
class FieldAdapter(nn.Module):
    """Trainable relational aggregation over the frozen patch outputs: local codes, part codes, scene slots."""
    def __init__(self, n_cells, d_in=128, d=64, n_slots=4, n_heads=4, n_layers=1, dropout=0.0, scene_norm='sphere'):
        super().__init__(); self.d, self.n_slots, self.scene_norm = d, n_slots, scene_norm
        self.inp = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d)); self.pos_index = nn.Embedding(n_cells, d); self.pos_cont = nn.Linear(2, d)   # the frozen scales are not the adapter's business
        self.mask_position = nn.Parameter(torch.zeros(d)); nn.init.normal_(self.mask_position, std=0.02)   # a withheld position never re-enters through the adapter (Codex review 2026-10-14, correction 1)
        layer = nn.TransformerEncoderLayer(d, n_heads, dim_feedforward=4 * d, dropout=dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False); self.norm = nn.LayerNorm(d); self.part_mlp = mlp(d, 2 * d, d)
        self.slot_q = nn.Parameter(torch.randn(n_slots, d) / math.sqrt(d)); self.slot_k = nn.ModuleList([nn.Linear(d, d) for _ in range(n_slots)]); self.slot_v = nn.ModuleList([nn.Linear(d, d) for _ in range(n_slots)])

    def slots(self, h, pad):
        outs, atts = [], []
        for s in range(self.n_slots):
            att = torch.softmax((self.slot_k[s](h) @ self.slot_q[s] / math.sqrt(self.d)).masked_fill(pad, -1e4), -1); outs.append((att[..., None] * self.slot_v[s](h)).sum(1)); atts.append(att)
        return torch.cat(outs, -1), torch.stack(atts, 1)

    def forward(self, a, c, b, mp=None):
        pos = self.pos_index(b['cell_index']) + self.pos_cont(b['pos'])
        if mp is not None: pos = torch.where(mp[..., None], self.mask_position.expand_as(pos), pos)
        u = self.inp(torch.cat([a, c], -1)) + pos; pad = ~b['e_cell']
        h = self.norm(self.enc(u, src_key_padding_mask=pad)); h = h.masked_fill(pad[..., None], 0.0)
        q, exists = part_means(h, b['part_labels']); q = q + self.part_mlp(q); z, att = self.slots(h, pad)
        if self.scene_norm == 'sphere': z = F.normalize(z, dim=-1) * math.sqrt(z.shape[-1])   # fixed latent metric (per-dimension RMS 1): a density cannot rescale it
        return dict(local=h, part=q, exists=exists, scene=z, slot_attention=att)


def part_means(h, part_labels):
    onehot = F.one_hot(part_labels.clamp(min=0), N_PARTS).to(h.dtype) * (part_labels >= 0).to(h.dtype)[..., None]; cnt = onehot.sum(1)
    return torch.einsum('bcp,bcd->bpd', onehot, h) / cnt.clamp(min=1)[..., None], cnt > 0


def part_geometry(b):
    """(B, 8, 3): centroid row, col (fraction of the grid) and the part's share of exterior cells; zeros for absent parts. Positions / extents only."""
    lab = b['part_labels']; e = b['e_cell']; G = int(round(lab.shape[1] ** .5)); idx = b['cell_index'].float()
    rc = torch.stack([idx // G, idx % G], -1) / max(G - 1, 1)
    onehot = (F.one_hot(lab.clamp(min=0), N_PARTS).float() * ((lab >= 0) & e).float()[..., None]); cnt = onehot.sum(1)
    cen = torch.einsum('bcp,bcd->bpd', onehot, rc) / cnt.clamp(min=1)[..., None]; share = cnt / e.float().sum(1, keepdim=True).clamp(min=1)
    return torch.cat([cen, share[..., None]], -1)


# ============================================================================================================== decoders
class FieldDecoder(nn.Module):
    """Scene-level reconstruction from z and a requested position only; relations from z and the two parts' positions / extents only."""
    def __init__(self, n_cells, V, d_z=256, d=64, d_dec=256):
        super().__init__(); self.pos_index = nn.Embedding(n_cells, d); self.pos_cont = nn.Linear(2, d)
        self.dec = nn.Sequential(nn.Linear(d_z + d, d_dec), nn.GELU(), nn.Linear(d_dec, d_dec), nn.GELU())
        self.atoms = nn.Linear(d_dec, V); self.aligned = nn.Linear(d_dec, 1024); self.geometry = nn.Linear(d_dec, 3); self.normal = nn.Linear(d_dec, 5); self.horizon = nn.Linear(d_dec, 4)
        self.rel_geom = nn.Linear(6, d); self.rel = nn.Sequential(nn.Linear(d_z + d, d_dec), nn.GELU(), nn.Linear(d_dec, 9))

    def cells(self, z, cell_index, pos):
        q = self.pos_index(cell_index) + self.pos_cont(pos); return self.dec(torch.cat([z[:, None, :].expand(-1, q.shape[1], -1), q], -1))

    def relation(self, z, geom_a, geom_b):
        g = self.rel_geom(torch.cat([geom_a, geom_b], -1)); return self.rel(torch.cat([z[:, None, :].expand(-1, g.shape[1], -1), g], -1))


class BielField(nn.Module):
    def __init__(self, cfg, n_cells, V, d_scene3=256, d_local3=64):
        super().__init__(); self.cfg = dict(cfg); d = cfg['d']; self.shared = cfg['shared']
        if self.shared == 'adapter': self.adapter = FieldAdapter(n_cells, 2 * d_local3, d, cfg['n_slots'], cfg['heads'], cfg['layers'], cfg['dropout'], cfg.get('scene_norm', 'sphere')); d_z, d_loc = cfg['n_slots'] * d, d
        elif self.shared == 'frozen_v3': self.adapter = None; d_z, d_loc = d_scene3, d_local3
        else: raise ValueError(cfg['shared'])
        self.d_z, self.d_loc = d_z, d_loc
        self.decoder = FieldDecoder(n_cells, V, d_z, d, cfg['d_dec'])
        self.rel_pair = mlp(4 * d_loc, 2 * d_loc, d_loc); self.rel_head = nn.Linear(d_loc, 9)
        self.lang_local = nn.Linear(d_loc, 1024); self.lang_part = nn.Linear(d_loc, 1024); self.lang_scene = nn.Linear(d_z, 1024)
        self.text_proj = nn.Linear(1024, 1024); nn.init.eye_(self.text_proj.weight); nn.init.zeros_(self.text_proj.bias)
        self.retain = nn.Linear(d_z, d_scene3) if self.shared == 'adapter' else None
        gk = dict(d_hidden=cfg['geo_hidden'], sigma_min=cfg['sigma_min'], sigma_max=cfg['sigma_max'], scales_m=tuple(cfg['geo_scales_m']), half_width_m=cfg['half_width_m'], n_layers=cfg['geo_layers'], seed=cfg['seed'])
        self.geo = GeoDensity(d_z, cfg['geo_components'], **gk); self.geo_single = GeoDensity(d_z, 1, **gk); self.geo_uncond = GeoDensity(d_z, cfg['geo_components'], conditional=False, **gk)
        self.align_proto = None
        if cfg.get('geo_objective') == 'align':
            from .guarded import GeoPrototypes
            al = cfg.get('align', {}); self.align_proto = GeoPrototypes(d_z, al.get('K', cfg['geo_components']), cfg['geo_hidden'], tuple(cfg['geo_scales_m']), cfg['half_width_m'], cfg['geo_layers'], al.get('kappa', 16.0), cfg['seed'], al.get('weights', 'uniform'))

    def code_support(self):
        """The support of the scene code as the representation route actually produces it: 'sphere' (radius sqrt d, FieldAdapter with scene_norm
        sphere) or 'ambient' (frozen v3 codes, or an adapter without normalisation). Read-outs, references and exports must use THIS, never the
        recipe option alone (review R1, 2026-10-16: the frozen control was wrongly projected to the sphere)."""
        return 'sphere' if self.adapter is not None and getattr(self.adapter, 'scene_norm', None) == 'sphere' else 'ambient'

    def image_parameters(self):
        """Parameters of the image route (adapter + decoders + relation + language + retention): what the geographic control must not update."""
        return [p for n, p in self.named_parameters() if not n.startswith('geo') and not n.startswith('align_proto')]

    def parameter_groups(self):
        """Disjoint groups for optimisation and clipping: the image route, the primary density, each comparator (correction 3: a detached
        comparator must not touch the image route even through a shared clipping norm)."""
        g = dict(image=[], geo=[], geo_single=[], geo_uncond=[], align=[])
        for n, p in self.named_parameters(): g['geo_single' if n.startswith('geo_single.') else 'geo_uncond' if n.startswith('geo_uncond.') else 'geo' if n.startswith('geo.') else 'align' if n.startswith('align_proto.') else 'image'].append(p)
        return {k: v for k, v in g.items() if v or k != 'align'}

    def forward(self, fo, b, mp=None):
        """The image route: frozen outputs and the batch's permitted inputs; `mp` marks cells whose position is withheld from every input path."""
        if self.adapter is not None: o = self.adapter(fo['cells'], fo['content'], b, mp)
        else: o = dict(local=fo['cells'], part=fo['parts'], exists=fo['exists'], scene=fo['scene'], slot_attention=fo['slot_attention'])
        r = torch.arange(b['pair_a'].shape[0], device=b['pair_a'].device)[:, None]; qa, qb = o['part'][r, b['pair_a']], o['part'][r, b['pair_b']]
        o['relation'] = self.rel_pair(torch.cat([qa, qb, qa * qb, qa - qb], -1)); return o


# ============================================================================================================== losses
def _subset(idx, k, gen):
    if len(idx) <= k: return idx
    return idx[torch.randperm(len(idx), generator=gen)[:k].to(idx.device)]


def field_losses(model, fo, o, b, x, x_ok, w, gen, cfg, m3, text=None, aux=None):
    """All terms, each normalised over its own supported targets; `m3` is the frozen model3 module (its content / geometry term
    functions and order loss are reused verbatim). Returns (losses, diagnostics). Missing targets produce no term."""
    e = b['e_cell']; B, N = e.shape; z = o['scene']; dev = z.device; L, D = {}, {}
    # 1. scene visual: decoder from z + requested position, Q exterior cells per image (visible or withheld alike)
    score = torch.rand(B, N, generator=gen).to(dev).masked_fill(~e, -1.0); Q = min(cfg['scene_queries'], N); top = score.topk(Q, dim=1).indices; ok = e.gather(1, top)
    hid = model.decoder.cells(z, b['cell_index'].gather(1, top), b['pos'].gather(1, top[..., None].expand(-1, -1, 2)))[ok]
    if len(hid):
        r = torch.arange(B, device=dev)[:, None].expand(-1, Q)[ok]; c = top[ok]
        m3._content_terms('scene_content', model.decoder.atoms, None, model.decoder.aligned, hid, b['atom_ids'][r, c], b['atom_act'][r, c], b['aligned'][r, c], L)
        m3._geometry_terms('scene_geometry', model.decoder.geometry(hid), model.decoder.normal(hid), model.decoder.horizon(hid), b['logd'][r, c], b['tier'][r, c], b['normal'][r, c], b['horizon'][r, c], r, gen, L)
    # 2. relations: local (from part codes) and scene (from z + part geometry); labels never enter any input
    pl = model.rel_head(o['relation']); geom = part_geometry(b); r = torch.arange(B, device=dev)[:, None]; ps = model.decoder.relation(z, geom[r, b['pair_a']], geom[r, b['pair_b']])
    for name, sl, key in RELATION_SLICES:
        t = b[key]; okr = t >= 0
        if okr.any(): L[f'relation_local_{name}'] = F.cross_entropy(pl[..., sl][okr], t[okr]); L[f'relation_scene_{name}'] = F.cross_entropy(ps[..., sl][okr], t[okr])
    # 3. language: distillation of the teacher's aligned vectors from local / part / scene codes (inherited DINO.txt alignment)
    vi = _subset(e.nonzero(as_tuple=False), cfg['language_cells'], gen)
    if len(vi): rr, cc = vi[:, 0], vi[:, 1]; L['language_local'] = (1 - F.cosine_similarity(model.lang_local(o['local'][rr, cc]), b['aligned'][rr, cc], dim=-1)).mean()
    pa, pex = part_means(b['aligned'], torch.where(e, b['part_labels'], torch.full_like(b['part_labels'], -1))); pex = pex & o['exists']
    if pex.any(): L['language_part'] = (1 - F.cosine_similarity(model.lang_part(o['part'][pex]), pa[pex], dim=-1)).mean()
    ef = e.float()[..., None]; img = (b['aligned'] * ef).sum(1) / ef.sum(1).clamp(min=1); L['language_scene'] = (1 - F.cosine_similarity(model.lang_scene(z), img, dim=-1)).mean()
    # 4. geography: capture-weighted negative log density per scene dimension; comparators on detached codes
    if x_ok.any():
        a_ = 0.0 if cfg['geo_detach'] else float(cfg.get('geo_grad_scale', 1.0)); zg = z * a_ + z.detach() * (1.0 - a_)   # the share of the geographic gradient that reaches the image route
        if model.align_proto is not None:   # 2026-10-16 alternative: directional alignment to location prototypes carries the image-route gradient; the density heads read detached codes
            from .guarded import alignment_terms
            L.update(alignment_terms(model.align_proto, z, x, x_ok, w, float(cfg.get('align', {}).get('grad_scale', 1.0)))); zg = z.detach()
        wn = (w * x_ok.float()); wn = wn / wn.sum()
        L['geo_nll'] = -(wn * model.geo.log_prob(zg, x)).sum() / model.d_z
        L['geo_single_nll'] = -(wn * model.geo_single.log_prob(z.detach(), x)).sum() / model.d_z; L['geo_uncond_nll'] = -(wn * model.geo_uncond.log_prob(z.detach(), x)).sum() / model.d_z
        with torch.no_grad():
            perm = torch.randperm(B, generator=gen).to(dev); D['geo_location_information'] = float(((model.geo.log_prob(z, x) - model.geo.log_prob(z, x[perm])) * wn).sum() / model.d_z)
    # 5. retention: the frozen v3 scene code must stay linearly readable from z (scale-free)
    if model.retain is not None: t = fo['scene']; L['retain_scene3'] = F.mse_loss(model.retain(z), t) / t.var(0, unbiased=False).mean().clamp(min=1e-6)
    # 6. verified paired text (multi-positive, text -> image): active only when the batch carries verified pairs
    if text is not None and text['pairs'].numel():
        tz = F.normalize(model.lang_scene(z), dim=-1); tt = F.normalize(model.text_proj(text['vectors']), dim=-1); logits = tt @ tz.t() / cfg['text_tau']
        pos = torch.zeros_like(logits, dtype=torch.bool); pos[text['pairs'][:, 1], text['pairs'][:, 0]] = True; has = pos.any(1)
        lse_all = torch.logsumexp(logits, 1); lse_pos = torch.logsumexp(logits.masked_fill(~pos, -1e4), 1); L['text_pair'] = (lse_all - lse_pos)[has].mean()
    # 7. established correspondence (omitted: no verified pairs for the pilot); the hook exists so its absence is explicit
    if b.get('correspondence') is not None: L['correspondence'] = correspondence_term(o, b['correspondence'])
    # 8. diversity protection (2026-10-16): variance / covariance terms on the capture-diverse pool (batch + bank); gradients through the batch only
    if cfg.get('diversity_enabled') and aux is not None and aux.get('capture') is not None:
        from .guarded import diversity_terms
        dv = cfg.get('diversity', {}); Ld, Dd = diversity_terms(z, aux['capture'].to(z.device), w, aux.get('bank'), dv.get('gamma', 0.3), dv.get('min_captures', 512)); L.update(Ld); D.update(Dd)
    if aux is not None: aux['scene'] = z.detach()
    with torch.no_grad(): D['z_std'] = float(z.std(0, unbiased=False).mean()); D['z_norm'] = float(z.norm(dim=1).mean())
    return L, D


def correspondence_term(o, corr):
    """Cosine consistency of local codes across established corresponding cells: corr = (image_i, cell_i, image_j, cell_j) rows."""
    h = o['local']; return (1 - F.cosine_similarity(h[corr[:, 0], corr[:, 1]], h[corr[:, 2], corr[:, 3]], dim=-1)).mean()


FAMILY_OF = {'scene_content': 'scene_content', 'scene_geometry': 'scene_geometry', 'relation_local': 'relation_local', 'relation_scene': 'relation_scene', 'language': 'language',
             'geo_nll': 'geo', 'geo_single_nll': 'comparator_single', 'geo_uncond_nll': 'comparator_uncond', 'retain': 'retain', 'text_pair': 'text', 'correspondence': 'correspondence', 'align_': 'align', 'diversity_': 'diversity'}


def family(name):
    for prefix, fam in FAMILY_OF.items():
        if name.startswith(prefix): return fam
    raise KeyError(name)


def family_values(L, cfg):
    """One value per loss family: the mean of its present terms (`family_aggregate` = 'mean', so a family weight is the family's weight, not a
    multiplier of every sub-term) or their sum ('sum')."""
    fam = {}
    for k, v in L.items(): fam.setdefault(family(k), []).append(v)
    agg = cfg.get('family_aggregate', 'mean'); return {f: (sum(v) / len(v) if agg == 'mean' else sum(v)) for f, v in fam.items()}


def weighted_total(L, cfg, exclude=(), only=None):
    lw = cfg['loss_weights']; return sum(lw.get(f, 1.0) * v for f, v in family_values(L, cfg).items() if not f.startswith(exclude) and (only is None or f in only))
