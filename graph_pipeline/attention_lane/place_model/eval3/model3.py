"""Place encoder, recipe v3 (`place_v3_20261012`; registration Addendum 12, the user's six decisions of 2026-10-12).

Each native patch carries a content representation c_i (atom bag + aligned vector, 64) and a contextual arrangement representation
a_i (64), linked by patch index. The arrangement pathway receives c_i through a stop-gradient, so geometry, position, relation,
attention, scene and masked-content losses never change the content pathway; the content pathway is trained only by content
preservation on visible cells. The scene code is four full-width 64-d slots (256-d). A scene decoder receives only the scene code and
a requested cell position, so scene-level retention cannot be bypassed by patch latents. Part latents (mean of a_i per part) carry the
relation heads and the reconstruction of the archive's unaligned part vectors; the teacher-attention head reads detached part latents.
The camera input keeps physical columns only (acquisition identity stays in metadata). Access rules as in experiment 2: a withheld
group is zeroed before any map and replaced by a learned placeholder, so no head reads its own target.
"""
import math, sys
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).parents[1]))
import model as M
from model import range_weights, presence_target, balanced_bce

RECIPE = 'place_v3_20261012'
PHYSICAL_CAMERA = (0, 1, 5, 6, 7)       # fov known, crop hfov / 180, horizon row known, horizon row / 518, MoGe pitch / 90
ACQUISITION_CAMERA = (2, 3, 4)          # gravity-source code, provider index, field-of-view variant: zeroed (decision 5)
TIER_WEIGHT3 = (1.0, 0.5, 0.0, 0.0)     # metric / rough / order-only / none: order-only supervises order, not metres (decision 4)
ORDER_MIN = math.log(1.1)               # pairs closer than 10 % in depth carry no order label
CONTENT_PATHWAY = ('c_bag', 'c_atom', 'c_aligned', 'c_mlp', 'cd_atoms', 'cd_act', 'cd_aligned')


class PlaceEncoder3(nn.Module):
    def __init__(self, n_atom_vocab, d=64, d_content=64, n_layers=2, n_heads=4, d_atom=64, n_slots=4, d_dec=256, use_ranges=True,
                 range_centres=(2.0, 30.0), dropout=0.1):
        super().__init__(); V, N = n_atom_vocab, M.N_CELLS
        self.recipe = RECIPE; self.d, self.dc, self.n_slots, self.n_atom_vocab = d, d_content, n_slots, V
        self.use_ranges, self.range_centres = use_ranges, tuple(range_centres)
        # content pathway (decision 1): its parameters receive gradient from the preservation losses only
        self.c_bag = nn.EmbeddingBag(V + 1, d_atom, mode='sum', padding_idx=0); self.c_atom = nn.Linear(d_atom, d_content); self.c_aligned = nn.Linear(1024, d_content)
        self.c_mlp = nn.Sequential(nn.LayerNorm(d_content), nn.Linear(d_content, 2 * d_content), nn.GELU(), nn.Linear(2 * d_content, d_content))
        self.cd_atoms = nn.Linear(d_content, V); self.cd_act = nn.Linear(d_content, V); self.cd_aligned = nn.Linear(d_content, 1024)
        # arrangement pathway
        self.a_content = nn.Linear(d_content, d); self.pos_index = nn.Embedding(N, d); self.pos_cont = nn.Linear(2, d); self.geo = nn.Linear(8, d)
        self.tier = nn.Embedding(4, d); self.normal = nn.Embedding(5, d); self.horizon = nn.Embedding(4, d); self.camera = nn.Linear(8, d)
        self.mask_content = nn.Parameter(torch.zeros(d)); self.mask_position = nn.Parameter(torch.zeros(d)); self.mask_geometry = nn.Parameter(torch.zeros(d))
        for p in (self.mask_content, self.mask_position, self.mask_geometry): nn.init.normal_(p, std=0.02)
        self.fuse = nn.Sequential(nn.Linear(3 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        layer = nn.TransformerEncoderLayer(d, n_heads, dim_feedforward=4 * d, dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False); self.norm = nn.LayerNorm(d)
        # local heads read a_i only
        self.h_atoms = nn.Linear(d, V); self.h_act = nn.Linear(d, V); self.h_aligned = nn.Linear(d, 1024); self.h_position = nn.Linear(d, N)
        self.h_geometry = nn.Linear(d, 3); self.h_normal = nn.Linear(d, 5); self.h_horizon = nn.Linear(d, 4)
        # scene: four full-width slots over [a_i, c_i] (decision 2)
        du = d + d_content; self.slot_q = nn.Parameter(torch.randn(n_slots, d) / math.sqrt(d))
        self.slot_k = nn.ModuleList([nn.Linear(du, d) for _ in range(n_slots)]); self.slot_v = nn.ModuleList([nn.Linear(du, d) for _ in range(n_slots)])
        self.h_bands = nn.Linear(n_slots * d, 4)
        # scene decoder: scene code + requested position only
        self.dec_pos_index = nn.Embedding(N, d); self.dec_pos_cont = nn.Linear(2, d)
        self.dec = nn.Sequential(nn.Linear(n_slots * d + d, d_dec), nn.GELU(), nn.Linear(d_dec, d_dec), nn.GELU())
        self.sd_atoms = nn.Linear(d_dec, V); self.sd_aligned = nn.Linear(d_dec, 1024); self.sd_geometry = nn.Linear(d_dec, 3); self.sd_normal = nn.Linear(d_dec, 5); self.sd_horizon = nn.Linear(d_dec, 4)
        # parts: relations, unaligned part vectors (decision 3), teacher attention from detached part latents (decision 4)
        self.pair = nn.Sequential(nn.Linear(4 * d, d), nn.GELU(), nn.Linear(d, 3 + 4 + 2)); self.h_attention = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
        self.h_part_raw = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, 1024))

    def content_parameters(self):
        return [p for n, p in self.named_parameters() if n.split('.')[0] in CONTENT_PATHWAY]

    def arrangement_parameters(self):
        return [p for n, p in self.named_parameters() if n.split('.')[0] not in CONTENT_PATHWAY]

    # ------------------------------------------------------------------------------------------------------------- pathways
    def content(self, b, m_content):
        """c_i from atoms and the aligned vector; withheld cells' inputs are zeroed before any map (their c_i is input-free)."""
        B, N = b['atom_ids'].shape[:2]; keep = (~m_content).reshape(-1, 1).float()
        bag = self.c_bag(b['atom_ids'].reshape(B * N, -1), per_sample_weights=b['atom_act'].reshape(B * N, -1) * keep).reshape(B, N, -1)
        c0 = self.c_atom(bag) + self.c_aligned(b['aligned'] * keep.reshape(B, N, 1))
        return c0 + self.c_mlp(c0)

    def physical_camera(self, cam):
        cam = cam.clone(); cam[:, list(ACQUISITION_CAMERA)] = 0.0; return cam

    def embed(self, b, c_det, m_content, m_position, m_geometry):
        B, N = b['atom_ids'].shape[:2]; dev = c_det.device
        content = torch.where(m_content[..., None], self.mask_content.expand(B, N, -1), self.a_content(c_det))
        pos = torch.where(m_position[..., None], self.mask_position.expand(B, N, -1), self.pos_index(b['cell_index']) + self.pos_cont(b['pos']))
        logd = b['logd']; valid = torch.isfinite(logd); x = torch.where(valid, logd, torch.zeros_like(logd))
        rw = range_weights(logd, self.range_centres) if self.use_ranges else torch.zeros(B, N, 4, device=dev)
        gfeat = torch.cat([x[..., None], valid.float()[..., None], torch.nan_to_num(b['disp'])[..., None], b['valid_share'][..., None], rw], -1)
        geo = self.geo(gfeat) + self.tier(b['tier']) + self.normal(b['normal']) + self.horizon(b['horizon'])
        geo = torch.where(m_geometry[..., None], self.mask_geometry.expand(B, N, -1), geo)
        return self.fuse(torch.cat([content, pos, geo], -1)) + self.camera(self.physical_camera(b['camera']))[:, None, :]

    def slots(self, u, pad):
        outs, atts = [], []
        for s in range(self.n_slots):
            att = (self.slot_k[s](u) @ self.slot_q[s] / math.sqrt(self.d)).masked_fill(pad, -1e4); att = torch.softmax(att, -1)
            outs.append((att[..., None] * self.slot_v[s](u)).sum(1)); atts.append(att)
        return torch.cat(outs, -1), torch.stack(atts, 1)

    def forward(self, b, m_content=None, m_position=None, m_geometry=None):
        B, N = b['atom_ids'].shape[:2]; z = torch.zeros(B, N, dtype=torch.bool, device=b['atom_ids'].device)
        m_content = z if m_content is None else m_content; m_position = z if m_position is None else m_position; m_geometry = z if m_geometry is None else m_geometry
        c = self.content(b, m_content); c_det = c.detach()                                  # the stop-gradient of decision 1
        a = self.norm(self.encoder(self.embed(b, c_det, m_content, m_position, m_geometry), src_key_padding_mask=~b['e_cell']))
        c_slot = torch.where(m_content[..., None], torch.zeros_like(c_det), c_det)
        scene, slot_att = self.slots(torch.cat([a, c_slot], -1), ~b['e_cell'])
        return dict(content=c, cells=a, scene=scene, slot_attention=slot_att)

    def decode_scene(self, scene, cell_index, pos):
        """Scene code (B, S) and requested cells (B, Q) / their positions (B, Q, 2) -> decoder states (B, Q, d_dec). No patch input."""
        q = self.dec_pos_index(cell_index) + self.dec_pos_cont(pos)
        return self.dec(torch.cat([scene[:, None, :].expand(-1, q.shape[1], -1), q], -1))

    def parts(self, h, part_labels, n_parts=8):
        onehot = F.one_hot(part_labels.clamp(min=0), n_parts).float() * (part_labels >= 0).float()[..., None]
        cnt = onehot.sum(1); return torch.einsum('bcp,bcd->bpd', onehot, h) / cnt.clamp(min=1)[..., None], cnt > 0

    def pair_logits(self, p, a, bi):
        r = torch.arange(p.shape[0], device=p.device)[:, None]; ha, hb = p[r, a], p[r, bi]; return self.pair(torch.cat([ha, hb, ha * hb, ha - hb], -1))

    def attention_pred(self, p, a, bi):
        r = torch.arange(p.shape[0], device=p.device)[:, None]; return self.h_attention(torch.cat([p[r, a], p[r, bi]], -1)).squeeze(-1)


# ----------------------------------------------------------------------------------------------------------------- losses
def _subset(idx, k, gen):
    if len(idx) <= k: return idx
    return idx[torch.randperm(len(idx), generator=gen)[:k].to(idx.device)]


def _content_terms(prefix, atoms_head, act_head, aligned_head, hid, ids, act, aligned, L):
    lg = atoms_head(hid); L[f'{prefix}_presence'] = balanced_bce(lg, presence_target(ids, lg.shape[1]).to(lg.dtype))
    pos = ids > 0
    if act_head is not None:
        pred = act_head(hid).gather(1, (ids - 1).clamp(min=0)); L[f'{prefix}_activation'] = (((pred - torch.log1p(act)) ** 2) * pos.float()).sum() / pos.float().sum().clamp(min=1)
    L[f'{prefix}_aligned'] = (1 - F.cosine_similarity(aligned_head(hid), aligned, dim=-1)).mean()


def order_loss(pred, logd, tier, img, gen):
    """Depth order among supervised cells of one image: tiers metric / rough / order-only (0-2) with finite depth; cells are sorted by
    image with a random key and paired consecutively; pairs closer than ORDER_MIN carry no label. Logistic loss on the difference."""
    ok = torch.isfinite(logd) & (tier <= 2)
    if ok.sum() < 2: return None
    pred, logd, img = pred[ok], logd[ok], img[ok]
    key = img.double() * 2.0 + torch.rand(len(img), generator=gen, dtype=torch.float64).to(img.device)
    s = torch.argsort(key); n = (len(s) // 2) * 2; ia, ib = s[0:n:2], s[1:n:2]
    diff = logd[ia] - logd[ib]; keep = (img[ia] == img[ib]) & (diff.abs() > ORDER_MIN)
    if not keep.any(): return None
    return F.softplus(-torch.sign(diff[keep]) * (pred[ia][keep] - pred[ib][keep])).mean()


def _geometry_terms(prefix, hid_geo, hid_normal, hid_horizon, logd, tier, normal, horizon, img, gen, L):
    valid = torch.isfinite(logd); tw = torch.tensor(TIER_WEIGHT3, device=logd.device)[tier]
    L[f'{prefix}_unknown'] = F.binary_cross_entropy_with_logits(hid_geo[:, 1], (~valid).float())
    w = tw * valid.float()
    if w.sum() > 0: L[f'{prefix}_logd'] = (((hid_geo[:, 0] - torch.where(valid, logd, torch.zeros_like(logd))) ** 2) * w).sum() / w.sum()
    o = order_loss(hid_geo[:, 0], logd, tier, img, gen)
    if o is not None: L[f'{prefix}_order'] = o
    nk = normal < 4
    if nk.any(): L[f'{prefix}_normal'] = F.cross_entropy(hid_normal[nk], normal[nk])
    hk = horizon < 3
    if hk.any(): L[f'{prefix}_horizon'] = F.cross_entropy(hid_horizon[hk], horizon[hk])


def losses3(model, out, b, mc, mp, mg, gen, preserve_cells=2048, local_content_cells=4096, scene_queries=64):
    """All recipe-v3 terms. `gen` (CPU torch.Generator) drives every loss-internal sample, so validation can fix it (stop rule v2)
    and a resumed fit replays it exactly."""
    e = b['e_cell']; a = out['cells']; L = {}
    # 1. content preservation on visible cells: the only gradient into the content pathway
    vi = _subset(((~mc) & e).nonzero(as_tuple=False), preserve_cells, gen)
    if len(vi): r, c = vi[:, 0], vi[:, 1]; _content_terms('preserve', model.cd_atoms, model.cd_act, model.cd_aligned, out['content'][r, c], b['atom_ids'][r, c], b['atom_act'][r, c], b['aligned'][r, c], L)
    # 2. local heads on a_i: withheld content, position, geometry
    wi = _subset((mc & e).nonzero(as_tuple=False), local_content_cells, gen)
    if len(wi): r, c = wi[:, 0], wi[:, 1]; _content_terms('local_content', model.h_atoms, model.h_act, model.h_aligned, a[r, c], b['atom_ids'][r, c], b['atom_act'][r, c], b['aligned'][r, c], L)
    mpe = mp & e
    if mpe.any(): L['local_position'] = F.cross_entropy(model.h_position(a[mpe]), b['cell_index'][mpe])
    mge = mg & e
    if mge.any():
        hg = a[mge]; img = mge.nonzero(as_tuple=False)[:, 0]
        _geometry_terms('local_geometry', model.h_geometry(hg), model.h_normal(hg), model.h_horizon(hg), b['logd'][mge], b['tier'][mge], b['normal'][mge], b['horizon'][mge], img, gen, L)
    # 3. scene decoder: scene code + requested position only, 64 exterior cells per image (visible or withheld alike)
    B, N = e.shape; score = torch.rand(B, N, generator=gen).to(e.device).masked_fill(~e, -1.0); Q = min(scene_queries, N)
    top = score.topk(Q, dim=1).indices; ok = e.gather(1, top)
    hid = model.decode_scene(out['scene'], b['cell_index'].gather(1, top), b['pos'].gather(1, top[..., None].expand(-1, -1, 2)))[ok]
    if len(hid):
        r = torch.arange(B, device=e.device)[:, None].expand(-1, Q)[ok]; c = top[ok]
        _content_terms('scene_content', model.sd_atoms, None, model.sd_aligned, hid, b['atom_ids'][r, c], b['atom_act'][r, c], b['aligned'][r, c], L)
        _geometry_terms('scene_geometry', model.sd_geometry(hid), model.sd_normal(hid), model.sd_horizon(hid), b['logd'][r, c], b['tier'][r, c], b['normal'][r, c], b['horizon'][r, c], r, gen, L)
    # 4. parts: relations, unaligned part vectors, teacher attention from detached part latents
    p, exists = model.parts(a, b['part_labels']); pa, pb = b['pair_a'], b['pair_b']; pl = model.pair_logits(p, pa, pb)
    for name, sl, key in (('relation_depth_order', slice(0, 3), 'rel_depth'), ('relation_occlusion', slice(3, 7), 'rel_occl'), ('relation_touch', slice(7, 9), 'rel_touch')):
        t = b[key]; ok = t >= 0
        if ok.any(): L[name] = F.cross_entropy(pl[..., sl][ok], t[ok])
    pv = exists & b['part_raw_ok']
    if pv.any(): L['part_unaligned'] = (1 - F.cosine_similarity(model.h_part_raw(p[pv]), b['part_raw'][pv], dim=-1)).mean()
    att = b['pair_attention']; ok = torch.isfinite(att)
    if ok.any() and b.get('use_attention', True): L['attention'] = F.mse_loss(model.attention_pred(p.detach(), pa, pb)[ok], att[ok]) * 100.0
    # 5. image-level range shares from the scene code (optional summary beside continuous depth)
    L['bands'] = F.mse_loss(torch.softmax(model.h_bands(out['scene']), -1), b['band_shares'])
    return L


PRESERVATION_TERMS = ('preserve_presence', 'preserve_activation', 'preserve_aligned')
