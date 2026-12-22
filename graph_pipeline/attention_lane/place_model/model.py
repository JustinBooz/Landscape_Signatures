"""Place encoder: cell tokens -> cell / part / image latents, with the four withholding schemes and heads of the contract (§4).

Token fusion is nonlinear over (content, position, geometry) so a permutation of which content sits where changes every
token latent (an additive embedding with mean pooling was found arrangement-blind in the battery, 2026-09-30).
Access rules (enforced in `embed`): a withheld group (content = atoms + aligned vector; position; geometry = depth,
dispersion, validity, tier, normal, horizon, range weights) is replaced on the masked tokens by a learned group placeholder,
so no head can read its own target from the masked token. The relation and attention heads read pooled part latents only;
their targets (pair labels, teacher attention) are never inputs. Prior mode withholds position and geometry on every token.
Attention inside the encoder is a mechanism; no claim about it is made here.
"""
import math
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

GRID = 8; N_CELLS = 64; RANGE_NAMES = ('immediate', 'surrounding', 'distant', 'unknown')


def set_grid(G):
    """Cell grid of the token dataset (8 for the 8 x 8 cells, 11 for 3 x 3-patch cells of the native 33 x 33 tokens; Goal 12 arms B/C).
    Every module reads GRID / N_CELLS through this module at call time; call before constructing a model."""
    global GRID, N_CELLS; GRID = int(G); N_CELLS = int(G) * int(G); return N_CELLS


def range_weights(logd, centres_m=(2.0, 30.0), width_log=math.log(1.25)):
    """Soft camera-centred range weights from log depth (NaN = unknown -> weight 1 on 'unknown'). Logistic transitions at
    log(centre) with the x1.25 band as width; rows sum to 1. A computational choice, not a calibrated probability."""
    logd = torch.as_tensor(logd, dtype=torch.float32); valid = torch.isfinite(logd); x = torch.where(valid, logd, torch.zeros_like(logd))
    c1, c2 = math.log(centres_m[0]), math.log(centres_m[1])
    s1 = torch.sigmoid((x - c1) / width_log); s2 = torch.sigmoid((x - c2) / width_log)
    w = torch.stack([1 - s1, s1 - s2, s2, torch.zeros_like(x)], -1); w = torch.where(valid[..., None], w, torch.tensor([0., 0., 0., 1.], device=x.device))
    return w


class PlaceEncoder(nn.Module):
    def __init__(self, n_atom_vocab, d=64, n_layers=2, n_heads=4, d_atom=64, use_ranges=True, range_centres=(2.0, 30.0), dropout=0.1, composition_only=False, content_skip=False, pool_heads=1):
        super().__init__(); self.content_skip = bool(content_skip); self.pool_heads = int(pool_heads); assert d % self.pool_heads == 0   # pool_heads > 1 (S2d): multi-head attention pooling with the SAME parameters; 1 = the registered single-query pool   # opt-in residual content pathway (S2b): the content projection is added to the fused token, around the fusion MLP
        self.d = d; self.use_ranges = use_ranges; self.range_centres = tuple(range_centres); self.n_atom_vocab = n_atom_vocab; self.composition_only = composition_only   # a composition-only model withholds position and geometry on every token, always
        self.atom_bag = nn.EmbeddingBag(n_atom_vocab + 1, d_atom, mode='sum', padding_idx=0); self.atom_proj = nn.Linear(d_atom, d)
        self.aligned = nn.Linear(1024, d); self.pos_index = nn.Embedding(N_CELLS, d); self.pos_cont = nn.Linear(2, d)
        self.geo = nn.Linear(4 + 4, d)                                # logd, valid, disp, valid_share + range weights (zeros when unused)
        self.tier = nn.Embedding(4, d); self.normal = nn.Embedding(5, d); self.horizon = nn.Embedding(4, d); self.camera = nn.Linear(8, d)
        self.mask_content = nn.Parameter(torch.zeros(d)); self.mask_position = nn.Parameter(torch.zeros(d)); self.mask_geometry = nn.Parameter(torch.zeros(d))
        self.fuse = nn.Sequential(nn.Linear(3 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))   # nonlinear fusion: the (content, position, geometry) pairing lives inside each token, so pooling cannot erase arrangement
        layer = nn.TransformerEncoderLayer(d, n_heads, dim_feedforward=4 * d, dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers); self.norm = nn.LayerNorm(d)
        self.pool_q = nn.Parameter(torch.randn(d) / math.sqrt(d)); self.pool_k = nn.Linear(d, d)
        self.h_atoms = nn.Linear(2 * d, n_atom_vocab); self.h_act = nn.Linear(2 * d, n_atom_vocab); self.h_aligned = nn.Linear(2 * d, 1024)   # every token head reads [token latent, scene latent]
        self.h_position = nn.Linear(2 * d, N_CELLS); self.h_geometry = nn.Linear(2 * d, 3); self.h_normal = nn.Linear(2 * d, 5); self.h_horizon = nn.Linear(2 * d, 4)
        self.h_bands = nn.Linear(d, 4)                                # image-level band shares (prior-mode target)
        self.pair = nn.Sequential(nn.Linear(4 * d, d), nn.GELU(), nn.Linear(d, 3 + 4 + 2)); self.h_attention = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
        nn.init.normal_(self.mask_content, std=0.02); nn.init.normal_(self.mask_position, std=0.02); nn.init.normal_(self.mask_geometry, std=0.02)

    # ----------------------------------------------------------------------------------------- embedding with access rules
    def embed(self, b, m_content, m_position, m_geometry):
        """b: batch dict (see train.collate); m_*: (B, 64) bool masks of withheld groups. Withheld groups contribute only their
        placeholder; the corresponding raw features are zeroed BEFORE any linear map so they cannot leak."""
        B = b['atom_ids'].shape[0]; dev = b['atom_ids'].device
        ids = b['atom_ids'].reshape(B * N_CELLS, -1); w = b['atom_act'].reshape(B * N_CELLS, -1)
        keep = (~m_content).reshape(-1, 1).float(); content = self.atom_proj(self.atom_bag(ids, per_sample_weights=w * keep)).reshape(B, N_CELLS, -1) + self.aligned(b['aligned'] * keep.reshape(B, N_CELLS, 1))
        content = torch.where(m_content[..., None], self.mask_content.expand(B, N_CELLS, -1), content)
        pos = self.pos_index(b['cell_index']) + self.pos_cont(b['pos'])
        pos = torch.where(m_position[..., None], self.mask_position.expand(B, N_CELLS, -1), pos)
        logd = b['logd']; valid = torch.isfinite(logd); x = torch.where(valid, logd, torch.zeros_like(logd))
        rw = range_weights(logd, self.range_centres) if self.use_ranges else torch.zeros(B, N_CELLS, 4, device=dev)
        gfeat = torch.cat([x[..., None], valid.float()[..., None], torch.nan_to_num(b['disp'])[..., None], b['valid_share'][..., None], rw], -1)
        geo = self.geo(gfeat) + self.tier(b['tier']) + self.normal(b['normal']) + self.horizon(b['horizon'])
        geo = torch.where(m_geometry[..., None], self.mask_geometry.expand(B, N_CELLS, -1), geo)
        x = self.fuse(torch.cat([content, pos, geo], -1)) + self.camera(b['camera'])[:, None, :]
        return x + content if self.content_skip else x   # withheld cells carry the content placeholder, so the skip cannot leak withheld content

    def forward(self, b, m_content=None, m_position=None, m_geometry=None, prior=False):
        B = b['atom_ids'].shape[0]; dev = b['atom_ids'].device; z = torch.zeros(B, N_CELLS, dtype=torch.bool, device=dev)
        m_content = z if m_content is None else m_content; m_position = z if m_position is None else m_position; m_geometry = z if m_geometry is None else m_geometry
        if prior or self.composition_only: m_position = torch.ones_like(z); m_geometry = torch.ones_like(z)
        x = self.embed(b, m_content, m_position, m_geometry); pad = ~b['e_cell']
        h = self.norm(self.encoder(x, src_key_padding_mask=pad))
        image, att = attention_pool(self, h, pad)
        return dict(cells=h, image=image, pool_attention=att, cells_ctx=torch.cat([h, image[:, None, :].expand(-1, N_CELLS, -1)], -1))

    def parts(self, h, part_labels, n_parts=8):
        """Mean-pool cell latents per part label (B, 64) -> (B, n_parts, d) and an existence mask."""
        B = h.shape[0]; onehot = F.one_hot(part_labels.clamp(min=0), n_parts).float() * (part_labels >= 0).float()[..., None]
        cnt = onehot.sum(1); p = torch.einsum('bcp,bcd->bpd', onehot, h) / cnt.clamp(min=1)[..., None]
        return p, cnt > 0

    def pair_logits(self, p, a, bidx):
        r = torch.arange(p.shape[0], device=p.device)[:, None]; ha = p[r, a]; hb = p[r, bidx]
        return self.pair(torch.cat([ha, hb, ha * hb, ha - hb], -1))

    def attention_pred(self, p, a, bidx):
        r = torch.arange(p.shape[0], device=p.device)[:, None]; ha = p[r, a]; hb = p[r, bidx]
        return self.h_attention(torch.cat([ha, hb], -1)).squeeze(-1)


TIER_WEIGHT = torch.tensor([1.0, 0.5, 0.1, 0.0])      # metric / rough / order_only / no_depth: from the DIODE profile (RESULTS 2026-09-27, 09-30)


def presence_target(ids, n_columns):
    """Multi-hot atom-presence target from vocabulary ids (0 = padding, ids 1..V -> columns 0..V-1). Padding slots are clamped to
    column 0 and must never overwrite a positive there: the earlier `scatter_` wrote their 0 over the label of vocabulary id 1
    whenever a cell carried padding (F50, 2026-10-02); the maximum over duplicates keeps every positive."""
    pos = ids > 0; idz = (ids - 1).clamp(min=0); target = torch.zeros(ids.shape[0], n_columns, device=ids.device)
    return target.scatter_reduce_(1, idz, pos.float(), reduce='amax', include_self=True)


def attention_pool(model, h, pad):
    """Scene code from the tokens h (B, N, d). One head: the registered pool (softmax over cells of pool_k(h) . pool_q, weighted mean
    of h). K heads: pool_q and pool_k(h) are split into K blocks of d / K; each head has its own softmax over cells and averages its
    own block of h; the K blocks are concatenated, so the code keeps dimension d and the parameters are unchanged. Returns the code
    and the head-averaged attention (B, N) for the interfaces that read one attention map."""
    K = getattr(model, 'pool_heads', 1)
    if K == 1:
        att = (model.pool_k(h) @ model.pool_q).masked_fill(pad, -1e4); att = torch.softmax(att, -1)
        return (att[..., None] * h).sum(1), att
    B, N, d = h.shape; k = model.pool_k(h).reshape(B, N, K, d // K); q = model.pool_q.reshape(K, d // K)
    att = (k * q).sum(-1).masked_fill(pad[..., None], -1e4); att = torch.softmax(att, 1)          # (B, N, K): one distribution per head
    image = (att[..., None] * h.reshape(B, N, K, d // K)).sum(1).reshape(B, d)
    return image, att.mean(-1)


def balanced_bce(logits, target):
    """Binary cross-entropy with the positive and the negative terms averaged separately and weighted equally: over a vocabulary of
    tens of thousands with at most 32 positives per cell, the plain mean is carried by the negatives."""
    l = F.binary_cross_entropy_with_logits(logits, target, reduction='none'); pos = target > 0.5
    return 0.5 * ((l * pos).sum() / pos.sum().clamp(min=1) + (l * ~pos).sum() / (~pos).sum().clamp(min=1))


def losses(model, out, b, m_content, m_position, m_geometry, vocab_size):
    """Per-head masked losses; every target is masked by availability and by the withholding mask of its scheme."""
    h = out['cells']; hx = out['cells_ctx']; e = b['e_cell']; L = {}; opts = getattr(model, 'loss_opts', None) or {}   # opt-in objective changes (S2); absent = the registered experiment-2 losses exactly
    # A content: presence of the top-K atoms (BCE over the vocabulary with sampled negatives) + activation regression on positives + aligned cosine
    mc = m_content & e
    if mc.any():
        hc = hx[mc]; ids = b['atom_ids'][mc]; act = b['atom_act'][mc]; pos = ids > 0; idz = (ids - 1).clamp(min=0)     # vocabulary ids 1..V -> head columns 0..V-1; 0 = padding
        logits = model.h_atoms(hc); target = presence_target(ids, logits.shape[1]).to(logits.dtype)
        L['content_presence'] = balanced_bce(logits, target) if opts.get('balanced_presence') else F.binary_cross_entropy_with_logits(logits, target, pos_weight=torch.tensor(20.0, device=h.device))
        pred_act = model.h_act(hc).gather(1, idz); L['content_activation'] = (((pred_act - torch.log1p(act)) ** 2) * pos.float()).sum() / pos.float().sum().clamp(min=1)
        L['content_aligned'] = (1 - F.cosine_similarity(model.h_aligned(hc), b['aligned'][mc], dim=-1)).mean()
    # A' retained content (S2, opt-in): the heads above are trained only on cells whose content was WITHHELD (predict it from context), so
    # nothing asked a token to keep its own visible content. With `retain_content`, a random subset of VISIBLE exterior cells must give
    # back their aligned vector and their atom presence from [token, scene] through the same heads.
    if opts.get('retain_content'):
        mv = (~m_content) & e
        if mv.any():
            vi = mv.nonzero(as_tuple=False); k = int(opts.get('retain_cells', 2048))
            if len(vi) > k: vi = vi[torch.randperm(len(vi), device=vi.device)[:k]]
            hv = hx[vi[:, 0], vi[:, 1]]; ids_v = b['atom_ids'][vi[:, 0], vi[:, 1]]; lg = model.h_atoms(hv)
            L['content_retained_presence'] = balanced_bce(lg, presence_target(ids_v, lg.shape[1]).to(lg.dtype))
            L['content_retained_aligned'] = (1 - F.cosine_similarity(model.h_aligned(hv), b['aligned'][vi[:, 0], vi[:, 1]].float(), dim=-1)).mean()
    # B position
    mp = m_position & e
    if mp.any(): L['position'] = F.cross_entropy(model.h_position(hx[mp]), b['cell_index'][mp])
    # C geometry
    mg = m_geometry & e
    if mg.any():
        # `order_only_metric_weight` (user 2026-10-12 12:57, full-fit recipe): order-only depth is reliable in order, not in metres, so its
        # metric-regression weight can be set to 0; absent = the registered 0.1
        tiers = TIER_WEIGHT if 'order_only_metric_weight' not in opts else torch.tensor([1.0, 0.5, float(opts['order_only_metric_weight']), 0.0])
        g = model.h_geometry(hx[mg]); logd = b['logd'][mg]; valid = torch.isfinite(logd); tw = tiers.to(h.device)[b['tier'][mg]]
        L['geometry_unknown'] = F.binary_cross_entropy_with_logits(g[:, 1], (~valid).float())
        if valid.any(): L['geometry_logd'] = (((g[:, 0] - torch.where(valid, logd, torch.zeros_like(logd))) ** 2) * tw * valid.float()).sum() / (tw * valid.float()).sum().clamp(min=1e-6)
        nk = b['normal'][mg] < 4
        if nk.any(): L['geometry_normal'] = F.cross_entropy(model.h_normal(hx[mg][nk]), b['normal'][mg][nk])
        hk = b['horizon'][mg] < 3
        if hk.any(): L['geometry_horizon'] = F.cross_entropy(model.h_horizon(hx[mg][hk]), b['horizon'][mg][hk])
    # D relations and attention on pooled parts (always on; labels are never inputs)
    p, exists = model.parts(h, b['part_labels']); a, bb = b['pair_a'], b['pair_b']; pl = model.pair_logits(p, a, bb)
    rd = b['rel_depth']; ok = rd >= 0
    if ok.any(): L['relation_depth_order'] = F.cross_entropy(pl[..., :3][ok], rd[ok])
    oc = b['rel_occl']; ok = oc >= 0
    if ok.any(): L['relation_occlusion'] = F.cross_entropy(pl[..., 3:7][ok], oc[ok])
    tc = b['rel_touch']; ok = tc >= 0
    if ok.any(): L['relation_touch'] = F.cross_entropy(pl[..., 7:9][ok], tc[ok])
    att = b['pair_attention']; ok = torch.isfinite(att)
    if ok.any() and b.get('use_attention', True): L['attention'] = F.mse_loss(model.attention_pred(p, a, bb)[ok], att[ok]) * 100.0
    # image-level band shares from the image latent (prior-mode target; also trained in the normal mode)
    L['bands'] = F.mse_loss(torch.softmax(model.h_bands(out['image']), -1), b['band_shares'])
    return L
