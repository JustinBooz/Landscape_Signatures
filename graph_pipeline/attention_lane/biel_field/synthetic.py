"""A known-answer synthetic field for the engineering battery. Six configurations (prototypes) on a 5 x 5 token grid with eight fixed
parts; a geography with a sharp boundary (A west / B east), one location holding two configurations (C and D at L0), a distant
analogue (C again at L1, far from L0), and a capture-imbalance zone (L2: one capture with many views of E beside several single-view
captures of F). Observations carry the v3 batch schema; a `FakeFrozen` stands in for the frozen v3 outputs with fixed random maps.
Nothing here resembles Biel; it exists so that recovery can be distinguished from smoothing and weighting errors before real geography
is interpreted."""
import math
import numpy as np, torch
from .model import N_PARTS

G = 5; N = G * G; V = 40
PART_MAP = np.array([[0, 0, 1, 1, 1], [2, 2, 3, 3, 4], [2, 2, 3, 3, 4], [5, 5, 6, 6, 7], [5, 5, 6, 6, 7]]).reshape(-1)
ORDERED = [(a, b) for a in range(8) for b in range(8) if a != b]
ADJACENT = {(a, b) for a in range(8) for b in range(8) if a != b and any(PART_MAP[i] == a and PART_MAP[j] == b and (abs(i // G - j // G) + abs(i % G - j % G) == 1) for i in range(N) for j in range(N))}
PROTOS = 'ABCDEF'
L0, L1, L2 = np.array([0.5, 0.5]), np.array([-0.7, -0.7]), np.array([-0.5, 0.6]); R0, R1, R2 = 0.15, 0.15, 0.1


class World:
    """Prototype definitions and their teacher-like targets (fixed by seed)."""
    def __init__(self, seed=0):
        g = np.random.default_rng(seed); self.atoms = {}; self.depth = {}; self.aligned = {}
        for p in PROTOS:
            pool = g.permutation(V)[:16].reshape(8, 2) + 1          # two atoms per part, vocabulary ids 1..V
            d = np.array([np.nan, np.nan] + list(g.choice([math.log(5), math.log(20), math.log(60)], 3)) + list(g.choice([math.log(2), math.log(8)], 3)))
            a = g.normal(size=(8, 1024)); a /= np.linalg.norm(a, axis=1, keepdims=True)
            self.atoms[p], self.depth[p], self.aligned[p] = pool, d, a.astype(np.float32)

    def relations(self, p):
        d = self.depth[p]; rd = np.full(len(ORDERED), -1, np.int64); oc = np.full(len(ORDERED), -1, np.int64); tc = np.zeros(len(ORDERED), np.int64)
        for k, (a, b) in enumerate(ORDERED):
            tc[k] = int((a, b) in ADJACENT)
            if np.isfinite(d[a]) and np.isfinite(d[b]):
                rd[k] = 0 if math.exp(d[a]) * 1.25 < math.exp(d[b]) else (1 if math.exp(d[b]) * 1.25 < math.exp(d[a]) else 2)
                oc[k] = ({0: 0, 1: 1, 2: 3}[rd[k]] if (a, b) in ADJACENT else 2)
        return rd, oc, tc


def location_prototype(x, g):
    """The field rule: returns the prototype drawn at location x (the known answer)."""
    if np.linalg.norm(x - L0) < R0: return 'C' if g.random() < 0.5 else 'D'
    if np.linalg.norm(x - L1) < R1: return 'C'
    return 'A' if x[0] < 0 else 'B'


def make_observations(world, n_captures, seed, imbalance=True):
    """Captures with 1-3 views each at random locations; the L2 zone adds one 40-view capture of E and six single-view captures of F.
    Returns a dict of arrays in the v3 schema (aligned stored directly as float32) plus coords / capture / prototype."""
    g = np.random.default_rng(seed); rows = []; cap = 0
    def add(x, p, cap_id):
        rows.append((x.astype(np.float32), p, cap_id))
    for _ in range(n_captures):
        x = g.uniform(-1, 1, 2)
        while np.linalg.norm(x - L2) < R2: x = g.uniform(-1, 1, 2)
        for _ in range(g.integers(1, 4)): add(x + g.normal(scale=0.003, size=2), location_prototype(x, g), cap)
        cap += 1
    for centre, radius, count in ((L0, R0, 40), (L1, R1, 20)):     # the shared-location and distant-analogue zones get explicit captures so their answers are well supported
        for _ in range(count):
            x = centre + g.uniform(-radius * .7, radius * .7, 2)
            for _ in range(g.integers(1, 4)): add(x + g.normal(scale=0.003, size=2), location_prototype(x, g), cap)
            cap += 1
    if imbalance:
        for _ in range(40): add(L2 + g.normal(scale=0.003, size=2), 'E', cap)
        cap += 1
        for _ in range(6): add(L2 + g.uniform(-R2 * .7, R2 * .7, 2), 'F', cap); cap += 1
    n = len(rows); D = dict(coords=np.zeros((n, 2), np.float32), capture=np.zeros(n, np.int64), proto=np.zeros(n, '<U1'), e_cell=np.ones((n, N), bool), atom_ids=np.zeros((n, N, 4), np.int64),
                            atom_act=np.zeros((n, N, 4), np.float32), aligned=np.zeros((n, N, 1024), np.float32), cell_index=np.tile(np.arange(N), (n, 1)), pos=np.tile(np.stack([np.arange(N) // G, np.arange(N) % G], 1).astype(np.float32) / (G - 1), (n, 1, 1)),
                            logd=np.full((n, N), np.nan, np.float32), disp=np.zeros((n, N), np.float32), valid_share=np.ones((n, N), np.float32), tier=np.full((n, N), 3, np.int64), normal=np.full((n, N), 4, np.int64), horizon=np.full((n, N), 3, np.int64),
                            part_labels=np.tile(PART_MAP, (n, 1)).astype(np.int64), camera=np.zeros((n, 8), np.float32), band_shares=np.full((n, 4), .25, np.float32),
                            pair_a=np.tile(np.array([a for a, b in ORDERED]), (n, 1)), pair_b=np.tile(np.array([b for a, b in ORDERED]), (n, 1)), rel_depth=np.zeros((n, len(ORDERED)), np.int64), rel_occl=np.zeros((n, len(ORDERED)), np.int64),
                            rel_touch=np.zeros((n, len(ORDERED)), np.int64), pair_attention=np.full((n, len(ORDERED)), np.nan, np.float32), part_raw=np.zeros((n, 8, 1024), np.float32), part_raw_ok=np.ones((n, 8), bool))
    for i, (x, p, c) in enumerate(rows):
        D['coords'][i], D['capture'][i], D['proto'][i] = x, c, p; rd, oc, tc = world.relations(p); D['rel_depth'][i], D['rel_occl'][i], D['rel_touch'][i] = rd, oc, tc
        drop = g.choice(N, 2, replace=False); D['e_cell'][i, drop] = False
        for cell in range(N):
            k = PART_MAP[cell]; ids = world.atoms[p][k]; pick = g.random(2) < 0.85
            D['atom_ids'][i, cell, :2] = np.where(pick, ids, 0); D['atom_act'][i, cell, :2] = np.where(pick, g.uniform(0.5, 1.5, 2), 0)
            if g.random() < 0.1: D['atom_ids'][i, cell, 2] = g.integers(1, V + 1); D['atom_act'][i, cell, 2] = g.uniform(0.3, 0.8)
            a = world.aligned[p][k] + g.normal(scale=0.01, size=1024); D['aligned'][i, cell] = a / np.linalg.norm(a)   # noise norm ~0.32 against a unit signal (cosine ceiling ~0.95)
            d = world.depth[p][k]
            if np.isfinite(d): D['logd'][i, cell] = d + g.normal(scale=0.05); D['tier'][i, cell] = 0 if g.random() < 0.8 else 1; D['normal'][i, cell] = 0 if cell // G <= 2 else 2
            D['horizon'][i, cell] = 0 if cell // G == 0 else 1
        D['part_raw'][i] = world.aligned[p]
    return D


class FakeFrozen:
    """Deterministic stand-in for the frozen v3 outputs: content from an atom bag, cells = content + position + depth, scene = four
    quadrant means (256-d), parts = part means. No parameters, no gradient."""
    def __init__(self, seed=0, d=64):
        g = torch.Generator().manual_seed(seed); self.W = torch.randn(V + 1, d, generator=g) / math.sqrt(d); self.W[0] = 0; self.P = torch.randn(N, d, generator=g) * 0.3; self.gd = torch.randn(d, generator=g) * 0.3
        self.quad = torch.tensor([(i // G >= 3) * 2 + (i % G >= 3) for i in range(N)])
        self.grid, self.vocab_size, self.n_cells, self.d_scene, self.d_local = G, V, N, 4 * d, d

    @torch.no_grad()
    def forward(self, b, mc=None, mp=None, mg=None):
        """Mask semantics as the frozen v3: a withheld content / position / geometry contributes nothing to that cell's outputs."""
        B, N = b['atom_ids'].shape[:2]; z = torch.zeros(B, N, dtype=torch.bool); mc = z if mc is None else mc; mp = z if mp is None else mp; mg = z if mg is None else mg
        c = torch.einsum('bnk,bnkd->bnd', b['atom_act'] * (~mc).float()[..., None], self.W[b['atom_ids']])
        ld = torch.nan_to_num(b['logd'], nan=0.0); a = c + self.P[b['cell_index']] * (~mp).float()[..., None] + ld[..., None] * self.gd * (~mg).float()[..., None]
        e = b['e_cell'].float()[..., None]; outs = []
        for q in range(4):
            m = (self.quad[None, :, None] == q).float() * e; outs.append((a * m).sum(1) / m.sum(1).clamp(min=1))
        from .model import part_means
        p, exists = part_means(a, b['part_labels'])
        return dict(content=c, cells=a, scene=torch.cat(outs, -1), slot_attention=torch.full((B, 4, N), 1.0 / N), parts=p, exists=exists)


class SyntheticData:
    """The trainer's data interface on the synthetic world (CPU)."""
    def __init__(self, n_captures=900, seed=0, imbalance=True, val_captures=200, uniform_weights=False):
        self.world = World(seed); self.D = make_observations(self.world, n_captures, seed + 1, imbalance); self.Dv = make_observations(self.world, val_captures, seed + 2, imbalance)
        n, nv = len(self.D['proto']), len(self.Dv['proto']); self.tr = np.arange(n); self.va = np.arange(n, n + nv)
        self.all = {k: np.concatenate([self.D[k], self.Dv[k]]) for k in self.D}; self.n = n + nv; self.frozen = FakeFrozen(seed)
        self.vocab_size, self.n_cells, self.d_scene3, self.d_local3 = V, N, self.frozen.d_scene, self.frozen.d_local
        self.weight = np.zeros(self.n, np.float32)
        for idx in (self.tr, self.va):
            codes = self.all['capture'][idx]; _, inv, cnt = np.unique(codes, return_inverse=True, return_counts=True); w = np.ones(len(idx)) if uniform_weights else 1.0 / cnt[inv]; self.weight[idx] = w / w.mean()
        import sys
        from . import frozen as FZ
        FZ.import_frozen(); self.m3 = sys.modules['model3']; self.TR = sys.modules['train']; self.identity = dict(kind='synthetic', seed=seed, n_captures=n_captures, imbalance=imbalance, uniform_weights=uniform_weights)
        self.ledger = []

    def batches(self, idx_list, stage='train'):
        for idx in idx_list:
            idx = np.asarray(idx); self.ledger.append((stage, idx.copy())); yield dict({k: self.all[k][idx] for k in self.all if k not in ('proto',)}, rows=idx.astype(np.int64))

    def to_device(self, bn, device):
        b = {k: torch.from_numpy(np.ascontiguousarray(v)).to(device) for k, v in bn.items() if k not in ('coords', 'capture', 'rows')}; b['part_raw_ok'] = b['part_raw_ok'].bool(); return b

    def frozen_forward(self, b, mc=None, mp=None, mg=None): return self.frozen.forward(b, mc, mp, mg)
    def extras(self, rows): rows = np.asarray(rows); return dict(coords=self.all['coords'][rows], coords_ok=np.ones(len(rows), bool), weight=self.weight[rows], capture=self.all['capture'][rows], block=np.zeros(len(rows), np.int64), provider=np.zeros(len(rows), np.int64))
    def proto(self, rows): return self.all['proto'][np.asarray(rows)]
    def close(self): pass


SMALL_CFG = dict(recipe='biel_field_v1_20261014', shared='adapter', d=32, n_slots=4, heads=4, layers=1, dropout=0.0, d_dec=128, geo_components=8, geo_hidden=128, geo_layers=2, sigma_min=0.05, sigma_max=2.0,
                 geo_scales_m=[15000., 5000., 2000., 1000., 500.], half_width_m=7500., geo_detach=False, scene_norm='sphere', geo_grad_scale=0.1, scene_queries=12, language_cells=256, text_tau=0.07, mask_rate=0.3, scheme_probs=[1 / 3, 1 / 3, 1 / 3, 0.0],
                 loss_weights={}, lr=2e-3, weight_decay=0.01, batch=32, epochs=6, patience=8, min_delta=1e-3, seed=7, stop_rule='v2', density_refit_epochs=8)
