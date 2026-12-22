"""Compared input conditions of registration §2 as modes of the experiment-1 encoder (subclass; the parent is not edited).
mode: full | content_nuisance (position + geometry withheld everywhere; camera visible) | content_only (as before, camera
zeroed) | geometry_only (content withheld everywhere) | nuisance_only (content, position and depth values withheld; per-cell
validity / tier / unknown flags and camera visible)."""
import sys, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))
import model as M
from model import PlaceEncoder, range_weights

MODES = ('full', 'content_nuisance', 'content_only', 'geometry_only', 'nuisance_only', 'full_noprovider')
PROVIDER_COLUMN = 3   # camera vector: [fov known, crop hfov / 180, gravity source, PROVIDER index / 8, fov variant / 3, ...] (dataset.py line 113, train.py line 61)


class PlaceEncoder2(PlaceEncoder):
    def __init__(self, n_atom_vocab, mode='full', **kw):
        super().__init__(n_atom_vocab, **kw); assert mode in MODES; self.mode = mode

    def embed(self, b, m_content, m_position, m_geometry):
        if self.mode == 'content_only': b = dict(b, camera=torch.zeros_like(b['camera']))
        if self.mode == 'full_noprovider':   # review 2026-10-02 item 5: provider identity leaves the encoder input (metadata only); FOV, FOV variant and gravity / geometry provenance stay
            cam = b['camera'].clone(); cam[:, PROVIDER_COLUMN] = 0.0; b = dict(b, camera=cam)
        if self.mode != 'nuisance_only': return super().embed(b, m_content, m_position, m_geometry)
        # nuisance only: depth values, dispersion and normals hidden; validity, valid share, tier, horizon-known flag and camera visible
        B = b['atom_ids'].shape[0]; dev = b['atom_ids'].device
        content = self.mask_content.expand(B, M.N_CELLS, -1); pos = self.mask_position.expand(B, M.N_CELLS, -1)
        logd = b['logd']; valid = torch.isfinite(logd)
        rw = torch.zeros(B, M.N_CELLS, 4, device=dev); rw[..., 3] = (~valid).float()
        gfeat = torch.cat([torch.zeros_like(logd)[..., None], valid.float()[..., None], torch.zeros_like(logd)[..., None], b['valid_share'][..., None], rw], -1)
        geo = self.geo(gfeat) + self.tier(b['tier']) + self.horizon(torch.where(b['horizon'] < 3, torch.full_like(b['horizon'], 0), b['horizon']))
        x = self.fuse(torch.cat([content, pos, geo], -1)) + self.camera(b['camera'])[:, None, :]
        return x + content if self.content_skip else x   # withheld cells carry the content placeholder, so the skip cannot leak withheld content

    def forward(self, b, m_content=None, m_position=None, m_geometry=None, prior=False):
        B = b['atom_ids'].shape[0]; dev = b['atom_ids'].device; z = torch.zeros(B, M.N_CELLS, dtype=torch.bool, device=dev); o = torch.ones_like(z)
        m_content = z if m_content is None else m_content; m_position = z if m_position is None else m_position; m_geometry = z if m_geometry is None else m_geometry
        if prior or self.mode in ('content_nuisance', 'content_only'): m_position, m_geometry = o, o
        if self.mode == 'geometry_only': m_content = o
        if self.mode == 'nuisance_only': m_content, m_position, m_geometry = o, o, o
        x = self.embed(b, m_content, m_position, m_geometry); pad = ~b['e_cell']
        h = self.norm(self.encoder(x, src_key_padding_mask=pad))
        image, att = M.attention_pool(self, h, pad)
        return dict(cells=h, image=image, pool_attention=att, cells_ctx=torch.cat([h, image[:, None, :].expand(-1, M.N_CELLS, -1)], -1))


def scheme_probs_for(mode):
    """Training schemes per mode: content-bearing modes withhold content cells (A); modes with position / geometry visible also
    withhold them (B, C); the prior scheme (D) is unused here because the fair prior is a separate model."""
    if mode in ('content_nuisance', 'content_only'): return [1.0, 0.0, 0.0, 0.0]
    if mode == 'geometry_only': return [0.0, 0.5, 0.5, 0.0]
    if mode == 'nuisance_only': return [1.0, 0.0, 0.0, 0.0]
    return [1 / 3, 1 / 3, 1 / 3, 0.0]
