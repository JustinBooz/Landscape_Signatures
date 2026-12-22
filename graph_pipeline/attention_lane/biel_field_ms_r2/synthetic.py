"""Synthetic known-answer tables with the Table interface (coords, capture, provider, campaign, split, block, y_bands, y_img, presence),
used by the test battery: multimodal places, sharp boundaries, capture imbalance, capture-unique noise (target exclusion / memorisation)
and a planted source-density artifact (for the within-source coordinate-reassignment control). Small dimensions; exact answers known."""
import numpy as np

FOOT = dict(e_min=0.0, n_min=0.0, width_m=1000.0, center=[500.0, 500.0])


class SynthTable:
    def __init__(self, coords, capture, provider, configs_bands, configs_img=None, campaign=None, presence_bits=None, V=16, split=None, block_m=100.0, configs_rel=None):
        n = len(coords); self.coords = np.asarray(coords, np.float64); self.capture = np.asarray(capture, np.int64); self.provider = np.asarray(provider, np.int16)
        self.campaign = np.asarray(campaign if campaign is not None else self.provider, np.int64); self.y_bands = np.asarray(configs_bands, np.float16)
        self.y_img = np.asarray(configs_img if configs_img is not None else configs_bands.reshape(n, 4, -1).mean(1), np.float16); self.D = self.y_img.shape[1]; self.V = V
        self.presence = np.packbits(np.asarray(presence_bits if presence_bits is not None else np.zeros((n, V), bool), bool), axis=1); self.rows = np.arange(n, dtype=np.int64)
        self.split = np.zeros(n, np.int8) if split is None else np.asarray(split, np.int8); self.block = (self.coords[:, 0] // block_m).astype(np.int64) * 1000 + (self.coords[:, 1] // block_m).astype(np.int64)
        self.n = n; self.weight = np.ones(n, np.float32)

        self.y_rel = np.asarray(configs_rel if configs_rel is not None else np.zeros((n, 4), np.float32), np.float32)

    def bands(self, idx): return np.asarray(self.y_bands[idx], np.float32)
    def img(self, idx): return np.asarray(self.y_img[idx], np.float32)
    def rel(self, idx): return np.asarray(self.y_rel[idx], np.float32)
    def space(self, name): return {'bands': self.y_bands, 'img': self.y_img, 'rel': self.y_rel}[name]


def unit(v): v = np.asarray(v, np.float64); return v / np.linalg.norm(v, axis=-1, keepdims=True)


def basis(k, D=8, seed=0):
    """k well-separated unit configurations in 4 x D band space (each band a unit vector; distinct configurations differ in every band)."""
    g = np.random.default_rng(seed); return np.stack([np.concatenate([unit(g.normal(size=D)) for _ in range(4)]) for _ in range(k)])


def make(kind, n_captures=1200, views=2, D=8, seed=0, noise=0.05):
    """kinds: 'multimodal' (every capture in the west half shows A with p 0.3 and B with p 0.7 per view; east half shows C),
    'boundary' (A west of e = 500, B east), 'imbalance' (one 4-view capture of A and four 1-view captures of B at one place, repeated over places),
    'unique' (every capture its own random configuration, no spatial structure), 'artifact' (provider 1 only in the west with its own style S1,
    provider 0 everywhere with S0: geography 'predicts' style only through provider density), 'structure' (A west / B east for every provider)."""
    g = np.random.default_rng(seed); Bk = basis(4, D, seed + 1); rows = []
    def add(xy, cap, prov, conf):
        rows.append((xy, cap, prov, conf + noise * g.normal(size=conf.shape) / np.sqrt(conf.shape[0])))
    if kind == 'imbalance':
        for p in range(n_captures // 5):
            xy = g.uniform(50, 950, 2); c0 = 5 * p
            for v in range(4): add(xy, c0, 0, Bk[0])
            for j in range(4): add(xy + g.normal(0, 1, 2), c0 + 1 + j, 0, Bk[1])
    else:
        for c in range(n_captures):
            xy = g.uniform(0, 1000, 2); prov = int(g.integers(0, 2))
            if kind == 'artifact': prov = 1 if (xy[0] < 500 and g.random() < 0.6) else 0
            for v in range(views):
                if kind == 'multimodal': conf = (Bk[0] if g.random() < 0.3 else Bk[1]) if xy[0] < 500 else Bk[2]
                elif kind in ('boundary', 'structure'): conf = Bk[0] if xy[0] < 500 else Bk[1]
                elif kind == 'unique': conf = np.concatenate([unit(g.normal(size=D)) for _ in range(4)]) if v == 0 else rows[-1][3]
                elif kind == 'artifact': conf = Bk[2] if prov == 1 else Bk[3]
                else: raise ValueError(kind)
                add(xy, c, prov, conf)
    xy = np.stack([r[0] for r in rows]); cap = np.array([r[1] for r in rows]); prov = np.array([r[2] for r in rows]); Y = np.stack([r[3] for r in rows]).astype(np.float32)
    pres = np.zeros((len(rows), 16), bool); pres[:, :4] = (Y[:, :4] > 0)
    return SynthTable(xy, cap, prov, Y, presence_bits=pres), Bk
