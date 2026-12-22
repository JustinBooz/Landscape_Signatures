"""Synthetic known-answer worlds for the joint-field battery (scripts/biel_field_jf/test_biel_field_jf.py), with the table, cell-store and
setup interfaces the stages use. Arm A's worlds (biel_field_sc.synthetic) are reused for the field / campaign structure; this module adds a
CELL world: every photograph has Q = 16 cells on a 4 x 4 image grid whose unit vectors are content prototypes (which content sits in which
image quadrant is the photograph's ARRANGEMENT) plus campaign appearance and noise; the fixed targets are built from the cells by the
fixed-target rule (2 x 2 band means and the image mean), so the adapter's reconstruction paths have exact answers.

  cell_world(kind)   'arrangement'  places differ only in WHERE contents sit in the image (same image mean, different bands)
                     'boundary'     content A west / B east (sharp boundary at e = 500 m), campaigns with location-independent appearance
                     'boundary_clustered' the same content, but every campaign photographs ONE side (capture days follow routes): where a
                                    campaign was is then predictable from its identity
                     'boundary_dense' the boundary world with 80 % of every campaign's photographs in the west (unequal density)
                     'temporal'     the west CHANGED between campaigns (even campaigns content A, odd campaigns content C); the east is B
                     'campaign_only' no spatial signal (one content everywhere; campaigns differ in appearance)
                     'no_signal'    every cell an independent random direction
                     'views'        two opposing views per capture (sky-up vs ground-up arrangements) at every place
  setup(...)         a jf fit setup (arm B / C_b / C_f / C) from a synthetic table, with fit-only pair pools and a given lam_c"""
import numpy as np, pandas as pd, torch
from biel_field_sc import synthetic as SCS, data as DA
from .common import digest
from . import pairs as PR, jfield as JF, adapter as AD

FOOT = SCS.FOOT
Q, GRID = 16, 4


class CellTable(SCS.SynthTable):
    """Arm A's synthetic table plus cells (unit vectors (n, Q, D)), cell positions (n, Q, 2) in [0, 1) and validity."""
    def __init__(self, coords, capture, provider, campaign, U, pos, date_known=None, D=8, rel=None):
        okq = np.ones(U.shape[:2], bool); bands, img = targets(U, pos)
        rel = rel if rel is not None else np.stack([(bands[:, :D] * bands[:, 2 * D:3 * D]).sum(1), (bands[:, D:2 * D] * bands[:, 3 * D:]).sum(1), img[:, 0], img[:, 1]], 1)   # a varying stand-in relation profile
        super().__init__(coords, capture, provider, campaign, bands, date_known, V=min(16, 4 * D), D=D, y_rel=rel.astype(np.float32))
        self.y_img = img.astype(np.float16); self.U = U.astype(np.float32); self.cell_pos = pos.astype(np.float16); self.cells_ok = okq; self.cells = np.tile(np.arange(Q), (len(U), 1))


class CellStore:
    """The cell-store interface over synthetic cells (directions are the unit vectors themselves)."""
    def __init__(self, T): self.T = T; self.identity = dict(synthetic=True, rows=T.n)
    def directions(self, rows): return self.T.U[np.asarray(rows, np.int64)]


def targets(U, pos):
    """The fixed-target rule on synthetic cells: 2 x 2 band means by image quadrant (row / column >= 0.5) and the image mean."""
    q = (pos[..., 0] >= 0.5).astype(np.int64) * 2 + (pos[..., 1] >= 0.5).astype(np.int64); bands = []
    for b in range(4):
        m = (q == b).astype(np.float32); bands.append((U * m[..., None]).sum(1) / np.maximum(m.sum(1, keepdims=True), 1))
    return np.concatenate(bands, -1), U.mean(1)


def unit(v): v = np.asarray(v, np.float64); return v / np.linalg.norm(v, axis=-1, keepdims=True)


def cell_world(kind, seed=0, D=8, n_caps=120, noise=0.05, gamma=0.4):
    g = np.random.default_rng(seed); proto = unit(g.normal(size=(4, D))); app = g.normal(size=(6, D)); rr, cc = np.meshgrid(np.arange(GRID), np.arange(GRID), indexing='ij'); pos = (np.stack([rr, cc], -1).reshape(-1, 2) + 0.5) / GRID
    rows = []; roles = {}
    def photo(xy, a, view=0, cid=0):
        e, n = xy; top = pos[:, 0] < 0.5; left = pos[:, 1] < 0.5
        if kind == 'arrangement':   # west: content 0 top / 1 bottom; east: 1 top / 0 bottom (same image mean)
            c = np.where(top, 0, 1) if e < 500 else np.where(top, 1, 0)
        elif kind in ('boundary', 'boundary_clustered', 'boundary_dense'): c = np.full(Q, 0 if e < 500 else 1)
        elif kind == 'temporal': c = np.full(Q, (0 if cid % 2 == 0 else 2) if e < 500 else 1)
        elif kind == 'views': c = np.where(top, 2, 3) if view == 0 else np.where(top, 3, 2)
        else: c = np.zeros(Q, np.int64)
        V = unit(g.normal(size=(Q, D))) if kind == 'no_signal' else unit(proto[c] + gamma * app[a] + noise * g.normal(size=(Q, D)))
        return V
    def add(cid, prov, a, n, role, views=1):
        roles[cid] = role; lo = 0.0 if kind != 'boundary_clustered' else (0.0 if (cid // 2) % 2 == 0 else 500.0); hi = 1000.0 if kind != 'boundary_clustered' else lo + 500.0
        for j in range(n):
            e = g.uniform(lo, hi) if kind != 'boundary_dense' else (g.uniform(0, 500) if g.random() < 0.8 else g.uniform(500, 1000))
            xy = np.array([e, g.uniform(0, 1000)]); capid = cid * 100000 + j
            for v in range(views): rows.append((xy, capid, prov, cid, photo(xy, a, v, cid)))
    vw = 2 if kind == 'views' else 1
    for i in range(6): add(i, i % 2, i % 3, n_caps, 'fit', vw)
    for i in range(6, 8): add(i, i % 2, i % 3, n_caps // 2, 'stop', vw)
    for i in range(8, 12): add(i, i % 2, i % 3, n_caps // 2, 'heldout', vw)
    xy = np.stack([r[0] for r in rows]); cap = np.array([r[1] for r in rows]); prov = np.array([r[2] for r in rows]); cid = np.array([r[3] for r in rows]); U = np.stack([r[4] for r in rows]).astype(np.float32)
    T = CellTable(xy, cap, prov, cid, U, np.tile(pos, (len(U), 1, 1)).astype(np.float32), D=D); role = np.array([roles[c] for c in cid])
    return T, dict(role=role, campaign_id=cid, kind=kind, proto=proto)


def split(T, truth):
    r = truth['role']; return np.flatnonzero(r == 'fit'), np.flatnonzero(r == 'stop'), np.flatnonzero(r == 'heldout'), T.campaign.copy()


JF_CFG = dict(SCS.SYNTH_CFG, pairs=dict(edges_m=[0.0, 25.0, 50.0, 100.0, 200.0, 400.0, 'inf'], batch_per_bin=32, pool_per_bin=512, stop_per_bin=256, seed=3),
              adapter=dict(d_tok=16, heads=2, layers=1, ff=32, slots=2, d_lat=8, n_freq=2, dec_hidden=32, D=8, rel_dim=4, baseline_rows=512,
                           pretrain=dict(epochs=6, batch=128, lr=3e-3, weight_decay=1e-4, patience=3, min_delta=1e-5, seed=1),
                           joint=dict(beta=1.0, gamma=0.1, lr=1e-3, weight_decay=1e-4, rec_batch=64, clip=1.0)))


def edges(cfg): return tuple(float('inf') if e == 'inf' else float(e) for e in cfg['pairs']['edges_m'])


def setup(T, fit, stop, unit, arm, cfg=JF_CFG, lam_c=0.0, M=48, seed=0, scored=None, adapter_state=None, store=None):
    """A jf fit setup (the fields stages.fit_setup provides) from a synthetic table: arm A's synthetic base (atoms by the r3 rule on fit rows),
    fit-only pair pools, a GIVEN lam_c (tests set it; the stage measures it), and the arm's model."""
    from . import stages as ST
    S = SCS.setup(T, fit, stop, unit, 'sc', cfg, M, seed, FOOT, scored=scored)
    E_ = edges(cfg); P = PR.build(T, fit, unit, cfg['pairs']['pool_per_bin'], cfg['pairs']['seed'], 'different_unit', E_); Ps = PR.build(T, stop, unit, cfg['pairs']['stop_per_bin'], cfg['pairs']['seed'] + 1, 'different_unit', E_)
    marg = np.bincount(S['A']['nearest_atom_fit'], weights=S['w'], minlength=M) + 1e-6
    S.update(P=P, Ps=Ps, lam=dict(lam_c=float(lam_c), binding='synthetic'), arm=arm, store=store, log_marg=np.log(marg / marg.sum()), pr=dict(fit=fit, stop=stop, unit=unit, scored=np.asarray(scored if scored is not None else [], np.int64)))
    emb = None; Ae = ST.ARMS[arm]['embedding']
    if Ae == 'band_pca': emb, _ = JF.band_pca_embeddings(T.bands(fit), T.bands(S['atoms']), cfg['adapter']['d_lat'])
    elif Ae in ('adapter_frozen', 'adapter_joint'):
        am = AD.AdapterModel(cfg['adapter']); am.load_state_dict(adapter_state); store = store or CellStore(T); S['store'] = store
        with torch.no_grad():
            u, pos, ok, rel = ST.adapter_inputs(cfg, T, store, S['atoms'], 'cpu'); emb = am.enc.eval()(u, pos, ok, rel)
        S['ad_base'] = AD.baselines(T.bands(fit), T.img(fit), T.rel(fit), np.asarray(T.U[fit]), np.asarray(T.cells_ok[fit]))
    S['model'] = ST.new_model(cfg, S, arm, emb, adapter_state); S['spec'] = dict(arm=arm, lam_c=float(lam_c)); S['binding'] = digest(dict(arm=arm, lam_c=float(lam_c), n=len(fit), seed=seed)); S['ident'] = dict(synthetic=True)
    return S


def pretrain(T, fit, stop, cfg=JF_CFG, folder=None, log=print, device='cpu', epochs=None):
    """The fold's adapter pretraining on a synthetic table (reconstruction only); returns the best state dict and the baselines."""
    import tempfile
    from pathlib import Path
    from biel_field_sc import fitting as FT
    from . import stages as ST
    Ac = cfg['adapter']; Pc = dict(Ac['pretrain']); Pc['epochs'] = epochs or Pc['epochs']; torch.manual_seed(Pc['seed']); model = AD.AdapterModel(Ac); store = CellStore(T)
    base = AD.baselines(T.bands(fit), T.img(fit), T.rel(fit), np.asarray(T.U[fit]), np.asarray(T.cells_ok[fit]))
    def terms(m, rows, dev):
        u, pos, ok, rel = ST.adapter_inputs(cfg, T, store, rows, dev); e = m.enc(u, pos, ok, rel)
        return AD.rec_terms(m.dec, e, torch.as_tensor(T.bands(rows)), torch.as_tensor(T.img(rows)), rel, u, pos, ok)
    def batch_fn(m, sl, rng, dev): l, fr = AD.rec_loss(terms(m, fit[np.sort(sl)], dev), base); return l, dict(obs=float(l.detach()), **fr)
    def stop_fn(m, dev):
        with torch.no_grad(): l, _ = AD.rec_loss(terms(m, stop, dev), base); return float(l)
    folder = Path(folder or tempfile.mkdtemp()); cf = dict(epochs=Pc['epochs'], batch=Pc['batch'], lr_grid=0.0, lr_mlp=Pc['lr'], weight_decay=Pc['weight_decay'], patience=Pc['patience'], min_delta=Pc['min_delta'], seed=Pc['seed'], lr_residual=0.0)
    st = FT.fit(model, dict(n_fit=len(fit), batch_fn=batch_fn, stop_fn=stop_fn), cf, folder, device, log, 'synthetic-adapter', 10 ** 9)
    ck = torch.load(folder / 'field_model.pt', map_location='cpu', weights_only=False); return ck['model'], base, st
