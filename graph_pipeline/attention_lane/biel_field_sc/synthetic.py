"""Synthetic known-answer worlds for the battery (scripts/biel_field_sc/test_biel_field_sc.py), with the table interface the fields use.

A configuration is conf(content c, appearance a): per 2 x 2 band, unit(base[c] + gamma app[a]); appearance is location-independent by
construction, content depends on location (and, for genuine temporal change, on capture time). Campaigns have a provider, an appearance
(or view type), a region, a capture count, views per capture and a date status. Worlds:
  shared_shift      content A west / B east; campaigns of two appearances; the NORTH is photographed densely only by appearance-1
                    campaigns (local coverage unrepresentative of the campaign population); held-out campaigns of both appearances
  campaign_only     one content everywhere; campaigns differ only in appearance
  temporal_change   content A everywhere except a disc whose content changes from A to C for campaigns after t0 (a real change)
  view_mix          same places, two campaign types: single forward views (variant 0) or four-view panoramas (variants 0, 1, 1, 0)
  confounded        campaign 0 only west, campaign 1 only east, no overlap (the split is not identified)
  disconnected      campaigns 0, 1 overlap in the west, 2, 3 in the east, no overlap across
  sparse            two dense full-coverage campaigns plus single-capture campaigns, some undated
  no_signal         every view an independent random configuration (no geography, no campaign effect)"""
import numpy as np, pandas as pd
from .common import digest
from . import data as DA

FOOT = dict(e_min=0.0, n_min=0.0, width_m=1000.0, center=[500.0, 500.0])


class SynthTable:
    def __init__(self, coords, capture, provider, campaign, y_bands, date_known=None, V=16, D=8, block_m=100.0, y_rel=None):
        n = len(coords); self.n = n; self.coords = np.asarray(coords, np.float64); self.capture = np.asarray(capture, np.int64); self.provider = np.asarray(provider, np.int64)
        self.campaign = pd.factorize(pd.Series(campaign), sort=True)[0].astype(np.int64); self.provider_name = np.asarray([DA.PROVIDER_NAMES[p] for p in self.provider], dtype=object)
        dk = np.ones(n, bool) if date_known is None else np.asarray(date_known, bool); self.campaign_date_known = dk
        self.campaign_key = np.asarray([(f'{DA.PROVIDER_NAMES[p]}|c{c}' if k else f'capture|{cp}') for p, c, k, cp in zip(self.provider, campaign, dk, self.capture)], dtype=object)
        self.campaign = pd.factorize(pd.Series(self.campaign_key), sort=True)[0].astype(np.int64)
        self.y_bands = np.asarray(y_bands, np.float16); self.D = D; self.y_img = np.asarray(np.asarray(y_bands, np.float32).reshape(n, 4, D).mean(1), np.float16); self.V = V
        self.y_rel = np.asarray(y_rel if y_rel is not None else np.zeros((n, 4)), np.float32); self.presence = np.packbits((np.asarray(y_bands, np.float32)[:, :V] > 0), axis=1)
        self.rows = np.arange(n, dtype=np.int64); self.split = np.zeros(n, np.int8); self.block = (self.coords[:, 0] // block_m).astype(np.int64) * 1000 + (self.coords[:, 1] // block_m).astype(np.int64)
        self.observation_id = np.asarray([f'o{i}' for i in range(n)], dtype=object); self.captured_at = np.asarray(['2021-01-01'] * n, dtype=object)
        self.identity = dict(synthetic=True, rows=n)

    def bands(self, idx): return np.asarray(self.y_bands[idx], np.float32)
    def img(self, idx): return np.asarray(self.y_img[idx], np.float32)
    def rel(self, idx): return np.asarray(self.y_rel[idx], np.float32)
    def space(self, name): return {'bands': self.y_bands, 'img': self.y_img, 'rel': self.y_rel}[name]


def unit(v): v = np.asarray(v, np.float64); return v / np.linalg.norm(v, axis=-1, keepdims=True)


class Palette:
    """conf(c, a) = per band unit(base[c] + gamma app[a])."""
    def __init__(self, n_content=4, n_app=2, D=8, gamma=0.8, seed=0):
        g = np.random.default_rng(seed); self.base = g.normal(size=(n_content, 4, D)); self.app = g.normal(size=(n_app, 4, D)); self.gamma = gamma; self.D = D
    def conf(self, c, a): return unit(self.base[c] + self.gamma * self.app[a]).reshape(-1)


def world(kind, seed=0, D=8, noise=0.03, n_scale=1.0):
    """(table, truth): truth holds per-campaign appearance / type, region, role (fit / stop / heldout) and the content function name."""
    g = np.random.default_rng(seed); pal = Palette(4, 2, D, seed=seed + 1); rows = []; camps = []
    def add_campaign(cid, prov, app, region, n_caps, views=1, date_known=True, role='fit', t=0, view_mix=None):
        camps.append(dict(campaign=cid, provider=prov, appearance=app, region=region, captures=n_caps, role=role, time=t, date_known=date_known))
        regs = region if isinstance(region, list) else [(region, 1.0)]; pr_ = np.array([p for _, p in regs]) / sum(p for _, p in regs)
        for j in range(int(n_caps * n_scale) if n_caps > 1 else n_caps):
            rg = regs[int(g.choice(len(regs), p=pr_))][0]; xy = np.array([g.uniform(*rg[0]), g.uniform(*rg[1])]); capid = (cid * 100000) + j
            for v in range(views):
                a = app if view_mix is None else view_mix[v % len(view_mix)]
                c = content(kind, xy, t); y = pal.conf(c, a) + noise * g.normal(size=4 * D) / np.sqrt(4 * D) if kind != 'no_signal' else unit(g.normal(size=(4, D))).reshape(-1)
                rows.append((xy, capid, prov, cid, y, date_known))
    full = ((0, 1000), (0, 1000)); west = ((0, 500), (0, 1000)); east = ((500, 1000), (0, 1000)); north = ((0, 1000), (500, 1000)); south = ((0, 1000), (0, 500))
    if kind == 'shared_shift':
        for i in range(4): add_campaign(i, 0, i % 2, south, 120, 2)                     # both appearances in the south
        for i in range(4, 7): add_campaign(i, 0, 1, [(north, 0.8), (south, 0.2)], 160, 2)   # appearance 1 photographs the north densely (and the south thinly)
        add_campaign(7, 0, 0, north, 25, 2)                                             # appearance 0 seen thinly in the north
        # stop and held-out campaigns are drawn like the fit population: about 73 % of their captures appearance 1, spread over the frame
        add_campaign(8, 0, 1, full, 80, 2, role='stop'); add_campaign(9, 0, 0, full, 30, 2, role='stop')
        for i, (a, n_) in zip(range(10, 14), ((1, 80), (1, 80), (1, 80), (0, 90))): add_campaign(i, 0, a, full, n_, 2, role='heldout')
    elif kind == 'campaign_only':
        for i in range(6): add_campaign(i, 0, i % 2, full, 120, 2)
        add_campaign(6, 0, 0, full, 60, 2, role='stop'); add_campaign(7, 0, 1, full, 60, 2, role='stop')
        for i, a in zip(range(8, 12), (0, 1, 0, 1)): add_campaign(i, 0, a, full, 80, 2, role='heldout')
    elif kind == 'temporal_change':
        for i in range(6): add_campaign(i, 0, 0, full, 150, 2, t=0 if i < 3 else 1)
        add_campaign(6, 0, 0, full, 60, 2, role='stop', t=0); add_campaign(7, 0, 0, full, 60, 2, role='stop', t=1)
    elif kind == 'view_mix':
        for i in range(3): add_campaign(i, 0, 0, full, 150, 1)
        for i in range(3, 6): add_campaign(i, 3, 0, full, 100, 4, view_mix=(0, 1, 1, 0))
        add_campaign(6, 0, 0, full, 60, 1, role='stop'); add_campaign(7, 3, 0, full, 40, 4, role='stop', view_mix=(0, 1, 1, 0))
    elif kind == 'confounded':
        add_campaign(0, 0, 0, west, 200, 2); add_campaign(1, 0, 1, east, 200, 2); add_campaign(2, 0, 0, west, 40, 2, role='stop')
    elif kind == 'disconnected':
        add_campaign(0, 0, 0, west, 150, 2); add_campaign(1, 0, 1, west, 150, 2); add_campaign(2, 3, 0, east, 150, 2); add_campaign(3, 3, 1, east, 150, 2)
        add_campaign(4, 0, 0, west, 40, 2, role='stop')
    elif kind == 'sparse':
        add_campaign(0, 0, 0, full, 250, 2); add_campaign(1, 3, 1, full, 250, 2)
        for i in range(2, 62): add_campaign(i, 2, int(g.integers(0, 2)), full, 1, 1)
        for i in range(62, 72): add_campaign(i, 1, int(g.integers(0, 2)), full, 1, 1, date_known=False)
        add_campaign(72, 0, 0, full, 60, 2, role='stop')
    elif kind == 'no_signal':
        for i in range(6): add_campaign(i, 0, i % 2, full, 120, 2)
        add_campaign(6, 0, 0, full, 60, 2, role='stop')
        for i in range(7, 9): add_campaign(i, 0, i % 2, full, 80, 2, role='heldout')
    else: raise ValueError(kind)
    xy = np.stack([r[0] for r in rows]); cap = np.array([r[1] for r in rows]); prov = np.array([r[2] for r in rows]); cid = np.array([r[3] for r in rows]); Y = np.stack([r[4] for r in rows]).astype(np.float32); dk = np.array([r[5] for r in rows])
    T = SynthTable(xy, cap, prov, cid, Y, dk, D=D); C = pd.DataFrame(camps); role = C.set_index('campaign').role.reindex(cid).values
    truth = dict(campaigns=C, role=role, campaign_id=cid, palette=pal, kind=kind)
    return T, truth


def content(kind, xy, t):
    e, n = xy
    if kind in ('shared_shift', 'view_mix', 'confounded', 'disconnected', 'sparse'): return 0 if e < 500 else 1
    if kind == 'campaign_only': return 0
    if kind == 'temporal_change': return 2 if (t == 1 and (e - 300) ** 2 + (n - 300) ** 2 < 150 ** 2) else 0
    return 0


def split(T, truth):
    """fit / stop / scored index arrays by campaign role, and the campaign unit of every row (campaigns are the units)."""
    r = truth['role']; fit = np.flatnonzero(r == 'fit'); stop = np.flatnonzero(r == 'stop'); sc = np.flatnonzero(r == 'heldout'); unit = T.campaign.copy(); return fit, stop, sc, unit


SYNTH_CFG = dict(field=dict(cell_sizes_m=[250.0, 125.0, 62.5, 31.25], features_per_level=4, hidden=32, epochs=25, batch=256, lr_grid=3e-2, lr_mlp=3e-3, weight_decay=1e-4, patience=6, min_delta=1e-5, seed=0, checkpoint_seconds=10 ** 9,
                            lam=1.0, nbr_radii_m=[50.0, 100.0, 200.0], nodes_per_rung=4, members_per_node=8),
                 residual=dict(rank_q=4, lr=0.03, W0_campaign=8.0, W0_provider=1.0, W0_campaign_weak=1.0, W0_provider_weak=0.125, kappa_rows=4096, kappa_calibration='every_epoch'),
                 balancing=dict(radius_m=50.0, tau_captures=4.0))


def setup(T, fit, stop, unit, variant, cfg=SYNTH_CFG, M=48, seed=0, footprint=FOOT, tau=None, scored=None, log_marginal=None):
    """A fit setup with the same fields as stages.fit_setup, built from a synthetic table (atoms by the r3 rule on fit rows only)."""
    import torch
    from biel_field_ms_r3 import prototypes as PR
    from . import stages as ST, scfield as SF
    V = ST.VARIANTS[variant]; F = cfg['field']; R = cfg['residual']; Bc = dict(cfg['balancing']); Bc['tau_captures'] = Bc['tau_captures'] if tau is None else tau
    wc = DA.capture_weights(T.capture, fit); idx, _ = PR.kmeanspp(T.y_bands[fit], wc, M, seed); atoms = fit[idx]; Ab, Ai = T.bands(atoms), T.img(atoms)
    A = dict(atoms=atoms, d_bands_fit=PR.distances(T.y_bands[fit], Ab), d_bands_stop=PR.distances(T.y_bands[stop], Ab), d_img_fit=PR.distances(T.y_img[fit], Ai), d_img_stop=PR.distances(T.y_img[stop], Ai),
             Dpp_bands=PR.distances(Ab, Ab, out_dtype=np.float32), Dpp_img=PR.distances(Ai, Ai, out_dtype=np.float32))
    if scored is not None and len(scored): A['d_bands_scored'] = PR.distances(T.y_bands[scored], Ab); A['d_img_scored'] = PR.distances(T.y_img[scored], Ai)
    A['nearest_atom_fit'] = A['d_bands_fit'].astype(np.float32).argmin(1)
    w, wrep = DA.capped_weights(T, fit, unit, Bc['radius_m'], Bc['tau_captures']); CI = DA.campaign_index(T, fit)
    if log_marginal is None: marg = np.bincount(A['nearest_atom_fit'], weights=w, minlength=M) + 1e-6; log_marginal = np.log(marg / marg.sum())
    W0 = None if V['W0'] is None else dict(registered=(R['W0_campaign'], R['W0_provider']), weak=(R['W0_campaign_weak'], R['W0_provider_weak']))[V['W0']]
    torch.manual_seed(F['seed']); model = SF.SharedCampaignField(M, footprint, F['cell_sizes_m'], F['features_per_level'], F['hidden'], log_marginal, CI['provider'], CI['omega_p'], CI['omega_kp'], R['rank_q'], V['residual'], F['seed'])
    spec = dict(variant=variant, V=V, field=F, residual=R if V['residual'] else None, W0=W0, balancing=Bc, init='fresh', seed=F['seed'])
    return dict(T=T, A=A, am=dict(binding='synthetic', M=M), fit=fit, stop=stop, scored=np.asarray(scored if scored is not None else [], np.int64), unit=unit, atoms=atoms, atom_unit=unit[atoms], w=w, wrep=wrep, CI=CI, W0=W0, spec=spec,
                binding=digest(dict(spec=spec, fit=fit.tolist()[:50], n=len(fit))), model=model, V=V, fp=footprint, pr=dict(fit=fit, stop=stop, unit=unit))
