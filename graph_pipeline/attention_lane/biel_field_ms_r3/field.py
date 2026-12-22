"""The learned field: location -> a distribution over M real observed configurations (atoms), fitted with the visual encoder FROZEN (it
is not used: the field reads only fixed teacher targets and camera positions).

  pi_theta(x) = softmax(g(phi(x)))  over atoms (the atoms are real fit rows; their full fixed-target panels and photographs are known)
  phi = multires   dense multiresolution grids over the footprint, bilinear, cell sizes from the coarse context down to the finest supported
                   rung (local residual capacity); a cell that no observation touches keeps its zero initialisation (no capacity spent on
                   unobserved ground; the coarse levels carry the context there)
        fourier    the existing coordinate head's multiscale Fourier basis (same wavelengths), same MLP and output: isolates the spatial
                   feature type from the output space
        blind      no location input: the geography-blind comparator under the same loss and atoms
  The output bias starts at the log capture-weighted atom marginal and the grids at zero, so every field STARTS geography-blind and must
  earn any geographic structure on the observations.

Objective (recipe s.3): capture-weighted energy score of pi(x_i) against each fit observation y_i (exact for the discrete law), with the
atoms of the observation's OWN capture masked (an observation cannot be explained by itself), plus lambda x the energy distance between the
field's aggregate over a neighbourhood's member locations and the members' empirical distribution, averaged over the ladder's rungs.
A neighbourhood's predicted distribution IS the capture-weighted mixture of its members' point laws, so coarse summaries are compatible with
their constituent observations by construction. Early stopping on the capture-disjoint stop rows (patience / min-delta), exact resume."""
import math, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from .scores import es_mixture


class MultiResGrid(nn.Module):
    def __init__(self, cell_sizes_m, n_features, footprint):
        super().__init__(); self.e0, self.n0, self.w = float(footprint['e_min']), float(footprint['n_min']), float(footprint['width_m'])
        self.cells = [float(c) for c in cell_sizes_m]; self.F = int(n_features); self.N = [int(math.ceil(self.w / c)) for c in self.cells]
        self.grids = nn.ParameterList([nn.Parameter(torch.zeros((n + 1) * (n + 1), self.F)) for n in self.N]); self.dim = len(self.cells) * self.F

    def forward(self, xy):
        """xy (B, 2) float64 metres (LV95) -> (B, levels * F)."""
        u = ((xy[:, 0] - self.e0) / self.w).clamp(0, 1); v = ((xy[:, 1] - self.n0) / self.w).clamp(0, 1); out = []
        for n, G in zip(self.N, self.grids):
            a, b = u * n, v * n; i0 = a.floor().clamp(max=n - 1); j0 = b.floor().clamp(max=n - 1); fa = (a - i0).float()[:, None]; fb = (b - j0).float()[:, None]
            i0 = i0.long(); j0 = j0.long(); s = n + 1; c00 = G[i0 * s + j0]; c10 = G[(i0 + 1) * s + j0]; c01 = G[i0 * s + j0 + 1]; c11 = G[(i0 + 1) * s + j0 + 1]
            out.append(c00 * (1 - fa) * (1 - fb) + c10 * fa * (1 - fb) + c01 * (1 - fa) * fb + c11 * fa * fb)
        return torch.cat(out, -1)


class Fourier(nn.Module):
    """The existing coordinate basis (biel_field.model.FourierCoords, same wavelengths and normalisation by the footprint half-width)."""
    def __init__(self, footprint, scales_m=(15000., 5000., 2000., 1000., 500., 250.)):
        super().__init__(); self.cx, self.cy = footprint['center']; self.hw = footprint['width_m'] / 2; self.scales = list(scales_m)
        self.register_buffer('w', torch.tensor([2 * math.pi * self.hw / s for s in scales_m], dtype=torch.float32)); self.dim = 2 + 4 * len(scales_m)

    def forward(self, xy):
        x = torch.stack([(xy[:, 0] - self.cx) / self.hw, (xy[:, 1] - self.cy) / self.hw], -1).float(); a = x[..., None] * self.w
        return torch.cat([x, torch.sin(a).flatten(-2), torch.cos(a).flatten(-2)], -1)


class FieldModel(nn.Module):
    def __init__(self, kind, M, footprint, cell_sizes_m=None, n_features=4, hidden=256, log_marginal=None, fourier_scales=None):
        super().__init__(); self.kind = kind; self.M = int(M)
        if kind == 'multires': self.phi = MultiResGrid(cell_sizes_m, n_features, footprint); d_in = self.phi.dim
        elif kind == 'fourier': self.phi = Fourier(footprint, fourier_scales or (15000., 5000., 2000., 1000., 500., 250.)); d_in = self.phi.dim
        elif kind == 'blind': self.phi = None; d_in = 0
        else: raise ValueError(f'unknown field kind {kind}')
        self.mlp = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, self.M)) if d_in else None
        self.bias = nn.Parameter(torch.as_tensor(log_marginal, dtype=torch.float32).clone() if log_marginal is not None else torch.zeros(self.M))
        if self.mlp is not None: nn.init.zeros_(self.mlp[-1].bias)

    def logits(self, xy):
        if self.mlp is None: return self.bias.expand(len(xy), -1)
        return self.mlp(self.phi(xy)) + self.bias

    def pi(self, xy, mask=None):
        lg = self.logits(xy)
        if mask is not None: lg = lg.masked_fill(mask, float('-inf'))
        return torch.softmax(lg, -1)


def own_capture_mask(atom_capture, capture):
    """(B, M) True where an atom belongs to the observation's own capture (masked: an observation cannot be explained by itself)."""
    return atom_capture[None, :] == capture[:, None]


def batch_loss(model, X, d, w, cap, atom_cap, Dpp, nodes=None, lam=1.0, mask_own=True):
    """X (B, 2) float64 positions, d (B, M) distances to atoms, w (B,) capture weights, cap (B,) capture ids. nodes: list over rungs of
    (Xm (S, 2), dm (S, M), wm (S,), capm (S,), node_of (S,) node ids, n_nodes). Returns (loss, parts)."""
    pi = model.pi(X, own_capture_mask(atom_cap, cap) if mask_own else None); es = es_mixture(pi, d, Dpp); wn = w / w.sum(); obs = (wn * es).sum(); parts = dict(obs=float(obs.detach()))
    # mask_own=False is a DIAGNOSTIC only (memorisation check); every registered fit masks the observation's own capture
    if nodes and lam > 0:
        terms = []
        for Xm, dm, wm, capm, node_of, n_nodes in nodes:
            pm = model.pi(Xm, own_capture_mask(atom_cap, capm) if mask_own else None); W = torch.zeros(n_nodes, len(Xm), device=pm.device, dtype=pm.dtype); W[node_of, torch.arange(len(Xm), device=pm.device)] = wm
            W = W / W.sum(1, keepdim=True).clamp(min=1e-12); piN = W @ pm                                        # (n_nodes, M): the aggregate of the members' point laws
            cross = (W * (dm @ piN.T).T).sum(1); self_ = ((piN @ Dpp) * piN).sum(1); terms.append((2 * cross - self_).mean())   # ED up to the members' own constant
        nb = torch.stack(terms).mean(); parts['nbr'] = float(nb.detach()); loss = obs + lam * nb
    else: loss = obs
    return loss, parts


# ============================================================================================================== training (checkpointed, exact resume)
def node_batch(rungs, pos_in_set, rng, n_nodes, cap_members, set_X, set_d, set_cap, device):
    """Sample n_nodes supported nodes per rung (uniform over supported nodes) and <= cap_members captures per node (capture-uniform); returns
    the member tensors per rung for batch_loss. rungs: list of (index, members) with members = capture positions of the fit CaptureIndex."""
    from .spatial import sample_members
    out = []
    for index, members in rungs:
        if not len(members): continue
        pick = rng.choice(len(members), min(n_nodes, len(members)), replace=False); R, W, NO = [], [], []
        for j, nid in enumerate(pick):
            rows, w = sample_members(index, members[nid], cap_members, rng); R.append(rows); W.append(w); NO.append(np.full(len(rows), j))
        rows = np.concatenate(R); p = pos_in_set[rows]
        if (p < 0).any(): raise ValueError('a node member is not in the fit set')
        out.append((torch.from_numpy(set_X[p]).to(device), torch.from_numpy(np.asarray(set_d[p], np.float32)).to(device), torch.from_numpy(np.concatenate(W).astype(np.float32)).to(device),
                    torch.from_numpy(set_cap[p]).to(device), torch.from_numpy(np.concatenate(NO)).to(device), len(pick)))
    return out


@torch.no_grad()
def set_score(model, X, d, w, cap, atom_cap, Dpp, device, batch=4096):
    """Capture-weighted mean energy score of the field over a row set (own-capture atoms masked; none exist for stop / scored rows)."""
    model.eval(); tot, wt = 0.0, 0.0
    for s in range(0, len(X), batch):
        Xb = torch.from_numpy(X[s:s + batch]).to(device); db = torch.from_numpy(np.asarray(d[s:s + batch], np.float32)).to(device); cb = torch.from_numpy(cap[s:s + batch]).to(device)
        es = es_mixture(model.pi(Xb, own_capture_mask(atom_cap, cb)), db, Dpp); wb = torch.from_numpy(w[s:s + batch]).to(device); tot += float((es * wb).sum()); wt += float(wb.sum())
    model.train(); return tot / wt


def fit(model, D, cfg, folder, device, log, binding, checkpoint_seconds=300, stop_after_batches=None, deadline_unix=None):
    """D: dict(fit=dict(X, d, w, cap), stop=dict(X, d, w, cap), atom_cap (M,), Dpp (M, M) tensor, rungs=[(index, members)], pos_in_fit).
    cfg: epochs, batch, lr_grid, lr_mlp, weight_decay, lam, nodes_per_rung, members_per_node, patience, min_delta, seed.
    Writes folder/latest.pt (resumable), folder/status.json (complete -> immutable), folder/curves.json. Returns status."""
    from .common import save_torch, save_json, load_json, now
    folder.mkdir(parents=True, exist_ok=True); st_path = folder / 'status.json'; ck_path = folder / 'latest.pt'
    if st_path.exists():
        st = load_json(st_path)
        if st.get('binding') != binding: raise ValueError(f'fit refused: {folder} holds a different binding')
        if st.get('status') == 'complete': log(f'fit complete: {folder.name} is immutable; a complete fit is not re-entered'); return st
    dev = torch.device(device); model.to(dev); generic = 'batch_fn' in D
    if not generic: atom_cap = torch.as_tensor(D['atom_cap']).to(dev); Dpp = D['Dpp'].to(dev); Dpp_stop = D.get('Dpp_stop', D['Dpp']).to(dev)
    f = D['fit']; s_ = D['stop']
    grids = [p for n, p in model.named_parameters() if n.startswith('phi.grids')]; rest = [p for n, p in model.named_parameters() if not n.startswith('phi.grids')]
    opt = torch.optim.AdamW([dict(params=grids, lr=cfg['lr_grid'], weight_decay=0.0), dict(params=rest, lr=cfg['lr_mlp'], weight_decay=cfg['weight_decay'])], eps=1e-8)
    state = dict(epoch=0, cursor=0, best=float('inf'), best_epoch=-1, bad=0, curves=[], batches=0, seconds=0.0, best_state=None)
    if ck_path.exists():
        ck = torch.load(ck_path, map_location='cpu', weights_only=False)
        if ck['binding'] != binding: raise ValueError('resume refused: checkpoint binding differs')
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); state = ck['state']; log(f"resumed: epoch {state['epoch']} cursor {state['cursor']} ({state['batches']} batches)")
    n = int(f['n']) if generic else len(f['X']); B = int(cfg['batch']); nb = (n + B - 1) // B; t_last = time.time(); t0 = time.time() - state['seconds']
    def save(): state['seconds'] = time.time() - t0; save_torch(ck_path, dict(model=model.state_dict(), opt=opt.state_dict(), state=state, binding=binding, written=now()))
    while state['epoch'] < cfg['epochs']:
        e = state['epoch']; perm = np.random.default_rng([cfg['seed'], e]).permutation(n); model.train(); run_loss = state.setdefault('run_loss', [])   # carried in the checkpoint: the epoch's training mean is resume-exact
        for b in range(state['cursor'], nb):
            sl = perm[b * B:(b + 1) * B]; rng = np.random.default_rng([cfg['seed'], e, b])
            if generic: loss, parts = D['batch_fn'](model, sl, rng, dev)
            else:
                X = torch.from_numpy(f['X'][sl]).to(dev); d = torch.from_numpy(np.asarray(f['d'][sl], np.float32)).to(dev); w = torch.from_numpy(f['w'][sl].astype(np.float32)).to(dev); cap = torch.from_numpy(f['cap'][sl]).to(dev)
                nodes = node_batch(D['rungs'], D['pos_in_fit'], rng, cfg['nodes_per_rung'], cfg['members_per_node'], f['X'], f['d'], f['cap'], dev) if cfg['lam'] > 0 else None
                loss, parts = batch_loss(model, X, d, w, cap, atom_cap, Dpp, nodes, cfg['lam'], cfg.get('mask_own_capture', True))
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            run_loss.append(parts); state['cursor'] = b + 1; state['batches'] += 1
            if stop_after_batches is not None and state['batches'] >= stop_after_batches: save(); log(f'stopped after {state["batches"]} batches (bounded run; resumable)'); return dict(status='interrupted', batches=state['batches'])
            if deadline_unix is not None and time.time() > deadline_unix: save(); log(f'DEADLINE: stopped at a checkpoint after {state["batches"]} batches (resumable; not complete)'); return dict(status='deadline', batches=state['batches'])
            if time.time() - t_last > checkpoint_seconds: save(); t_last = time.time(); log(f'checkpoint epoch {e} cursor {b + 1}/{nb}')
        sc = D['stop_fn'](model, dev) if generic else set_score(model, s_['X'], s_['d'], s_['w'], s_['cap'], atom_cap, Dpp_stop, dev); tr = dict(obs=float(np.mean([p['obs'] for p in run_loss])) if run_loss else None, nbr=float(np.mean([p['nbr'] for p in run_loss if 'nbr' in p])) if any('nbr' in p for p in run_loss) else None)
        improved = sc < state['best'] - cfg['min_delta']
        if improved: state['best'], state['best_epoch'], state['bad'] = sc, e, 0; state['best_state'] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else: state['bad'] += 1
        state['curves'].append(dict(epoch=e, train=tr, stop_es_bands=sc, best=state['best'], bad=state['bad'], seconds=time.time() - t0)); state['epoch'] = e + 1; state['cursor'] = 0; state['run_loss'] = []
        nb_txt = '' if tr['nbr'] is None else ' nbr %.5f' % tr['nbr']
        log(f"epoch {e} train {tr['obs']:.5f}{nb_txt} stop {sc:.5f} (best {state['best']:.5f} @ {state['best_epoch']}, bad {state['bad']})"); save()
        if state['bad'] >= cfg['patience']: break
    stopped = 'patience' if state['bad'] >= cfg['patience'] else 'cap'
    save_torch(folder / 'field_model.pt', dict(model=state['best_state'], binding=binding, cfg=cfg, best_epoch=state['best_epoch'], best_stop_es_bands=state['best'], kind=model.kind, M=model.M, written=now()))
    from .common import sha_file
    st = dict(status='complete', binding=binding, stopped_by=stopped, best_epoch=state['best_epoch'], epochs_run=state['epoch'], best_stop_es_bands=state['best'], batches=state['batches'], seconds=time.time() - t0, written=now(),
              field_model_sha256=sha_file(folder / 'field_model.pt'),
              note='capped' if stopped == 'cap' else 'stopped by patience on the capture-disjoint stop rows')
    save_json(folder / 'curves.json', state['curves']); save_json(st_path, st); log(f"fit complete: best epoch {state['best_epoch']} ({stopped})"); return st
