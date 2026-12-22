"""Standalone geographic read-outs on FIXED codes (engineering generation 2026-10-16, WP1 / WP2): conditional mixture, unconditional
mixture and single-Gaussian heads fitted on a code cache with the encoder and decoder frozen, each head with its own objective, validation
stopping (patience / min-delta on its own stop set), best state and exact checkpoint resume, plus the nearest-capture references.

Objectives (the predictive law is the SAME for training, evaluation and export):
  decoded_energy  the proper energy score of the actual predictive law: codes are drawn from the mixture p(z | x), projected onto the code
                  sphere when the representation lives there, decoded by the frozen decoder at the row's fixed cells to the bound measurement
                  space (unit cell vectors, image mean or band means) and scored against the fixed teacher target. Estimator: stratified by
                  component, S_k samples per component: ES = sum_k pi_k E||X_k - y|| - 1/2 sum_{k,l} pi_k pi_l E||X_k - X_l||, with the off-
                  diagonal U-statistic inside a component; the mixture weights receive their exact gradient through pi_k, means and scales the
                  reparameterised gradient (a naive categorical draw would lose the weight gradient). Checked against enumeration on known cases.
  ambient_nll     the inherited objective: the ambient Gaussian-mixture log density at the (sphere-normalised) codes; retained as comparator.
                  The ambient density is not the law of the projected / decoded predictive: that mismatch is a hypothesis for the miscalibration
                  of the campaign's heads, tested here, not assumed.
Protocols (WP4): readout_only (train side = frozen training rows, scored = frozen validation rows; both were seen by the production adapter, so
only read-out generalisation is tested), capture / territory / region folds over the training rows (scored = the held-out fold; an unseen-
adapter claim needs a cache from an adapter fitted outside the fold, which the cache manifest discloses). Inside the training side a capture-
grouped stop set (stop_share) is withheld for stopping; the scored set never informs stopping. Statistics (supported pairs), neighbour banks and
references use the training side only. Every number is an engineering measurement; nothing here validates a field or a concept."""
import fcntl, json, math, os, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from .common import save_json, load_json, sha_array, sha_file, digest, code_hashes, now, mem
from .model import GeoDensity, LOG2PI
from .evaluate import energy_score_mc, energy_score, ensemble_rank, nearest_captures, _decode_unit, _project, image_mean, block_bootstrap, CELL_SEED, KNN
from .targets import band_means, supported_pairs, unpack_bits, panel_from_samples, panel_reference_point, contrast_variogram, N_BANDS
from . import calibration as CAL

INCUMBENT = dict(name='incumbent_k8_ambient', kind='conditional', K=8, sigma_min=0.05, sigma_max=2.0, scales_m=[15000., 5000., 2000., 1000., 500., 250.], objective='ambient_nll', samples_per_component=4, target='image', hidden=256, layers=2, lr=1e-3, weight_decay=0.01, batch=256, epochs=200, patience=8, min_delta=1e-4, seed=20261016)
DEFAULT_DECODED = dict(INCUMBENT, name='decoded_k8', objective='decoded_energy')


def spec_defaults(spec):
    s = dict(INCUMBENT); s.update(spec); return s


def head_from_spec(spec, d_z, half_width_m=7500.0):
    s = spec_defaults(spec); K = 1 if s['kind'] == 'single' else int(s['K'])
    return GeoDensity(d_z, K, d_hidden=s['hidden'], sigma_min=s['sigma_min'], sigma_max=s['sigma_max'], conditional=s['kind'] != 'unconditional', scales_m=tuple(s['scales_m']), half_width_m=half_width_m, n_layers=s['layers'], seed=s['seed'])


# ============================================================================================================== objectives
def mixture_energy(head, model, x, cells, pos, ok, bands, y_img, y_bands, S_k, gen, target='image', sphere=True, return_parts=False):
    """Stratified Monte Carlo energy score of the decoded mixture predictive (differentiable in the head's parameters). Returns per-row scores (B,)."""
    logpi, mu, sigma = head.params(x); B, K, d = mu.shape; pi = logpi.exp()
    eps = torch.randn(B, K, S_k, d, generator=gen).to(x.device); Z = mu[:, :, None, :] + sigma[:, :, None, :] * eps; Z = _project(Z.reshape(B, K * S_k, d), sphere)
    U = _decode_unit(model, Z, cells, pos, ok); X = image_mean(U, ok) if target == 'image' else band_means(U, ok, bands); y = y_img if target == 'image' else y_bands
    X = X.reshape(B, K, S_k, -1); d1 = torch.linalg.vector_norm(X - y[:, None, None, :], dim=-1).mean(2)   # (B, K): E||X_k - y||
    Xf = X.reshape(B, K * S_k, -1); Dm = torch.cdist(Xf, Xf).reshape(B, K, S_k, K, S_k)   # pair distances between all samples
    same = torch.eye(K, device=x.device, dtype=torch.bool)[:, None, :, None].expand(K, S_k, K, S_k) & torch.eye(S_k, device=x.device, dtype=torch.bool)[None, :, None, :].expand(K, S_k, K, S_k)   # the diagonal pairs (same component, same sample) are excluded
    cnt = torch.full((K, K), float(S_k * S_k), device=x.device); cnt.fill_diagonal_(float(S_k * (S_k - 1)) if S_k > 1 else 1.0)
    d2 = (Dm.masked_fill(same[None], 0.0).sum((2, 4))) / cnt   # (B, K, K): E||X_k - X_l|| (U-statistic on the diagonal)
    es = (pi * d1).sum(1) - 0.5 * torch.einsum('bk,bkl,bl->b', pi, d2, pi)
    return (es, dict(d1=d1, d2=d2, pi=pi)) if return_parts else es


def ambient_nll(head, z, x): return -head.log_prob(z, x) / z.shape[1]


def sample_mixture(head, x, n, gen, sphere=True):
    """n iid predictive codes per row from a head (component by weight, diagonal Gaussian noise, projected to the code sphere): the ONE sampling
    routine shared by evaluation and export (parity by construction)."""
    logpi, mu, sigma = head.params(x); B, K, d = mu.shape; kk = torch.multinomial(logpi.exp().cpu(), n, replacement=True, generator=gen).to(x.device); r = torch.arange(B, device=x.device)[:, None]
    eps = torch.randn(B, n, d, generator=gen).to(x.device); return _project(mu[r, kk] + sigma[r, kk] * eps, sphere)


# ============================================================================================================== data
class CachedRows:
    """The cache's arrays as device tensors for a row subset (materialised once)."""
    def __init__(self, C, idx, device):
        self.idx = np.asarray(idx); t = lambda a, dt=None: torch.from_numpy(np.ascontiguousarray(a[self.idx]) if dt is None else np.ascontiguousarray(a[self.idx]).astype(dt)).to(device)
        self.z = t(C['z'], np.float32); self.x = t(C['coords'], np.float32); self.w = t(C['weight'], np.float32); self.cells = t(C['cells'], np.int64); self.ok = t(C['cells_ok']); self.pos = t(C['pos'], np.float32); self.bands = t(C['bands'], np.int64) if 'bands' in C else None
        self.y_img = t(C['y_img'], np.float32); self.y_bands = t(C['y_bands'], np.float32); self.n = len(self.idx); self.device = device
        if self.bands is None:
            from .targets import band_of
            self.bands = band_of(self.cells, int(C['manifest']['grid']))

    def batch(self, sl):
        return dict(z=self.z[sl], x=self.x[sl], w=self.w[sl], cells=self.cells[sl], ok=self.ok[sl], pos=self.pos[sl], bands=self.bands[sl], y_img=self.y_img[sl], y_bands=self.y_bands[sl])


def resolve_protocol(C, protocol, folds=None, stop_share=0.1, seed=20261016):
    """Train side / stop set / scored set as index arrays into the cache, with the disclosure text. protocol: 'readout_only' or '<kind>_fold:<k>'
    (kind in territory / capture / region; folds = the development_folds.npz arrays over the frozen training rows)."""
    rows = C['rows']; split = C['split']; cap = C['capture']; g = np.random.default_rng(seed)
    if protocol == 'readout_only':
        train_side = np.flatnonzero(split == 0); scored = np.flatnonzero(split == 1); disc = 'readout-only: the scored rows are the frozen validation rows, which informed the production adapter\'s stopping; read-out generalisation only'
    else:
        kind, k = protocol.split(':'); kind = kind.replace('_fold', ''); k = int(k)
        if folds is None: raise ValueError('fold protocols need development_folds.npz')
        fr = folds['rows']; ids = folds[kind]; pos = np.searchsorted(fr, rows); inside = (pos < len(fr)) & (fr[np.minimum(pos, len(fr) - 1)] == rows) & (split == 0); fid = np.full(len(rows), -1, np.int64); fid[inside] = ids[pos[inside]]
        train_side = np.flatnonzero(inside & (fid != k)); scored = np.flatnonzero(inside & (fid == k))
        disc = f'{kind} fold {k} held out among the frozen training rows (scored); train side = the other folds; whether the ADAPTER saw the held-out rows is disclosed by the cache manifest (model.development_fold); the frozen foundation saw every training row'
    ucap = np.unique(cap[train_side]); stop_caps = set(ucap[g.permutation(len(ucap))[:max(1, int(round(stop_share * len(ucap))))]].tolist()); is_stop = np.isin(cap[train_side], list(stop_caps))
    fit_idx, stop_idx = train_side[~is_stop], train_side[is_stop]
    if not len(fit_idx) or not len(stop_idx) or not len(scored): raise ValueError(f'protocol {protocol}: empty fit / stop / scored set ({len(fit_idx)}, {len(stop_idx)}, {len(scored)})')
    if np.intersect1d(cap[fit_idx], cap[stop_idx]).size or np.intersect1d(cap[train_side], cap[scored]).size and protocol != 'readout_only': raise ValueError('capture leakage between sets')
    return dict(protocol=protocol, fit=fit_idx, stop=stop_idx, scored=scored, train_side=train_side, disclosure=disc, stop_share=stop_share, fit_rows_sha256=sha_array(rows[fit_idx]), stop_rows_sha256=sha_array(rows[stop_idx]), scored_rows_sha256=sha_array(rows[scored]), sizes=dict(fit=int(len(fit_idx)), stop=int(len(stop_idx)), scored=int(len(scored))))


# ============================================================================================================== trainer
def runtime_identity(device):
    """The runtime a head is bound to (review note: deterministic set-up must be established and recorded, not assumed)."""
    dev = torch.device(device); return dict(torch=torch.__version__, numpy=np.__version__, deterministic=bool(torch.are_deterministic_algorithms_enabled()), cublas_workspace=os.environ.get('CUBLAS_WORKSPACE_CONFIG'), device=dev.type, cuda_device=torch.cuda.get_device_name(dev) if dev.type == 'cuda' else None)


def head_binding(spec, C, fit_rows, stop_rows):
    """The identity a fitted head is bound to: its effective spec, the cache CONTENT identity (model, foundation, data, support, targets, precision,
    every chunk payload), the fit / stop row sets and the code hashes. Recomputed at fit, evaluate and export; any difference is refused."""
    s = spec_defaults(spec); return digest(dict(spec=s, cache_content=C.get('content_sha256'), cache_rows=C['manifest']['rows'], model=C['manifest'].get('model'), support=C['manifest'].get('code_support'), fit=sha_array(C['rows'][fit_rows]), stop=sha_array(C['rows'][stop_rows]), code=code_hashes()))


def _checkpoint(path, state):
    tmp = Path(str(path) + '.tmp')
    with tmp.open('wb') as f: torch.save(state, f); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def fit_head(spec, C, fit_rows, stop_rows, model, folder, device, log=print, checkpoint_seconds=120, stop_after_batches=None, sphere=None):
    """Fit one head on the cached codes with its own objective and stop rule; exact resume from `latest.pt` (binding-refused on any change).
    Returns (head, state) or None when interrupted by `stop_after_batches` (state checkpointed). The code support comes from the cache manifest
    (the route that produced the codes), never from a recipe option. Train and stop means are capture-weight-mass means accumulated over the
    whole pass (review R3: batch means weighted by row count let batching change checkpoint selection). One worker per head folder."""
    s = spec_defaults(spec); folder = Path(folder); folder.mkdir(parents=True, exist_ok=True); device = torch.device(device); torch.manual_seed(s['seed'])
    if sphere is None: sphere = C['manifest'].get('code_support') == 'sphere'
    elif sphere != (C['manifest'].get('code_support') == 'sphere'): raise ValueError('requested support differs from the cache support')
    binding = head_binding(s, C, fit_rows, stop_rows); lock = (folder / 'worker.lock').open('w')
    try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError: raise SystemExit(f'another worker owns {folder}')
    head = head_from_spec(s, int(C['manifest']['d_z'])).to(device); opt = torch.optim.AdamW(head.parameters(), lr=s['lr'], weight_decay=s['weight_decay']); ckpt = folder / 'latest.pt'
    state = dict(binding=binding, spec=s, epoch=0, phase='train', order=None, cursor=0, k=0, total=0.0, mass=0.0, n=0, curves=[], best=float('inf'), best_state=None, best_epoch=-1, reference=float('inf'), bad=0, batches=0, done=False, stopped_by='cap', seconds=0.0, runtime=runtime_identity(device), support='sphere' if sphere else 'ambient')
    if ckpt.exists():
        state = torch.load(ckpt, map_location='cpu', weights_only=False)
        if state['binding'] != binding: raise SystemExit('RESUME REFUSED: readout checkpoint binding differs (spec, cache, rows or code)')
        head.load_state_dict(state['model']); opt.load_state_dict(state['optimizer']); torch.set_rng_state(state['torch_rng']); log(f"readout {s['name']}: resumed epoch {state['epoch']} {state['phase']} cursor {state['cursor']}")
    rng = np.random.default_rng(s['seed'] + 1); rng.bit_generator.state = state['numpy_rng'] if 'numpy_rng' in state else rng.bit_generator.state
    fitD, stopD = CachedRows(C, fit_rows, device), CachedRows(C, stop_rows, device); B = s['batch']; last = time.monotonic(); t_phase = time.monotonic(); start = state['batches']
    model.eval()
    def loss_of(bt, gen, training):
        """Returns (batch loss for the optimiser = weight-normalised mean, weighted sum, weight mass) so the pass mean is sum / mass."""
        if s['objective'] == 'ambient_nll': per = ambient_nll(head, bt['z'], bt['x'])
        else: per = mixture_energy(head, model, bt['x'], bt['cells'], bt['pos'], bt['ok'], bt['bands'], bt['y_img'], bt['y_bands'], s['samples_per_component'], gen, s['target'], sphere)
        wsum = (bt['w'] * per).sum(); mass = bt['w'].sum(); return wsum / mass.clamp(min=1e-12), wsum, mass
    while state['epoch'] < s['epochs'] and not state['done']:
        training = state['phase'] == 'train'; D_ = fitD if training else stopD
        if state['order'] is None: state['order'] = rng.permutation(D_.n) if training else np.arange(D_.n); state['k'] = 0
        order = state['order']
        for st in range(state['cursor'], D_.n, B):
            sl = torch.from_numpy(np.sort(order[st:st + B])).to(device); bt = D_.batch(sl); gen = torch.Generator().manual_seed(s['seed'] * 1000003 + (104729 if not training else state['epoch'] * 100003) + state['k'])
            with torch.set_grad_enabled(training): loss, wsum, mass = loss_of(bt, gen, training)
            if not torch.isfinite(loss): raise ValueError('non-finite readout loss')
            if training: opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0); opt.step()
            n = int(len(sl)); state['total'] += float(wsum.detach()); state['mass'] += float(mass); state['n'] += n; state['cursor'] = st + B; state['k'] += 1; state['batches'] += 1
            stop = stop_after_batches is not None and state['batches'] - start >= stop_after_batches
            if stop or time.monotonic() - last >= checkpoint_seconds:
                state['seconds'] += time.monotonic() - t_phase; t_phase = time.monotonic(); state.update(model=head.state_dict(), optimizer=opt.state_dict(), torch_rng=torch.get_rng_state(), numpy_rng=rng.bit_generator.state); _checkpoint(ckpt, state); last = time.monotonic()
                if stop: return None
        mean = state['total'] / max(state['mass'], 1e-12); state.update(order=None, cursor=0, total=0.0, mass=0.0, n=0)   # weight-mass mean over the whole pass
        if training: state.update(train_mean=mean, phase='stop')
        else:
            ep = state['epoch']; state['seconds'] += time.monotonic() - t_phase; t_phase = time.monotonic(); state['curves'].append(dict(epoch=ep, train=state['train_mean'], stop=mean, seconds=state['seconds']))
            if mean < state['best']: state.update(best=mean, best_state={k_: v.detach().cpu().clone() for k_, v in head.state_dict().items()}, best_epoch=ep)
            if mean < state['reference'] - s['min_delta']: state.update(reference=mean, bad=0)
            else: state['bad'] += 1
            state.update(epoch=ep + 1, phase='train'); log(f"readout {s['name']} epoch {ep} train {state['train_mean']:.5f} stop {mean:.5f} (best {state['best']:.5f} @ {state['best_epoch']}, bad {state['bad']})")
            if state['bad'] >= s['patience']: state.update(done=True, stopped_by='patience')
            state.update(model=head.state_dict(), optimizer=opt.state_dict(), torch_rng=torch.get_rng_state(), numpy_rng=rng.bit_generator.state); _checkpoint(ckpt, state); last = time.monotonic()
    state['done'] = True; head.load_state_dict(state['best_state']); state['best_restored'] = True; _checkpoint(ckpt, state)
    torch.save(dict(spec=s, state=head.state_dict(), binding=binding, best_epoch=state['best_epoch'], best_stop=state['best'], curves=state['curves'], stopped_by=state['stopped_by'], epochs_run=state['epoch'], cache_rows=C['manifest']['rows'], cache_model=C['manifest'].get('model'), cache_content=C.get('content_sha256'), support=state['support'], runtime=state['runtime'], code=code_hashes(), finished=now()), folder / 'head.pt')
    save_json(folder / 'status.json', dict(status='head_complete', name=s['name'], objective=s['objective'], kind=s['kind'], best_epoch=state['best_epoch'], best_stop=state['best'], epochs_run=state['epoch'], stopped_by=state['stopped_by'], seconds=state['seconds'], binding=binding, support=state['support'])); lock.close(); return head, state


def load_head(folder, d_z, device, expected_binding=None):
    """Load a complete head; with `expected_binding` (recomputed by `head_binding` from the current cache / protocol) a differing head is refused."""
    ck = torch.load(Path(folder) / 'head.pt', map_location='cpu', weights_only=False)
    if expected_binding is not None and ck['binding'] != expected_binding: raise SystemExit(f'HEAD REFUSED: {folder} was fitted under another cache / protocol / spec / code binding')
    h = head_from_spec(ck['spec'], d_z).to(device); h.load_state_dict(ck['state']); h.eval(); return h, ck


# ============================================================================================================== evaluation
@torch.no_grad()
def evaluate_heads(heads, C, scored_rows, bank_rows, model, device, pairs, log=print, n_samples=32, save_sample_rows=2000, sphere=None, batch=256):
    """Per-row predictions for the scored rows under each head (MC energy scores in the fixed target spaces, the panel, calibration ranks, saved
    samples) and the references (own code point, nearest distinct captures: decoded codes and raw teacher). heads: dict name -> GeoDensity.
    The code support (projection or not) is the cache's, i.e. the route's; the own-code point, the nearest-code reference and the samples all use it."""
    if sphere is None: sphere = C['manifest'].get('code_support') == 'sphere'
    elif sphere != (C['manifest'].get('code_support') == 'sphere'): raise ValueError('requested support differs from the cache support')
    model.eval(); S = CachedRows(C, scored_rows, device); Bk = CachedRows(C, bank_rows, device); out = {}; t0 = time.time()
    def put(k, v): out.setdefault(k, []).append(np.asarray(v))
    bank = dict(z=C['z'][bank_rows].astype(np.float32), coords=C['coords'][bank_rows], capture=C['capture'][bank_rows], unit_mean=C['y_img'][bank_rows].astype(np.float32)); bz = torch.from_numpy(bank['z']).to(device); bm = torch.from_numpy(bank['unit_mean']).to(device)
    for k, st in enumerate(range(0, S.n, batch)):
        sl = torch.arange(st, min(st + batch, S.n), device=device); bt = S.batch(sl); n = int(len(sl)); rows = C['rows'][scored_rows][st:st + n]
        T = dict(cells=bt['cells'], cells_ok=bt['ok'], pos=bt['pos'], bands=bt['bands'], y_img=bt['y_img'], y_bands=bt['y_bands'], presence=torch.from_numpy(unpack_bits(C['presence'][scored_rows][st:st + n], int(C['manifest']['V']))).to(device),
                 relations=torch.from_numpy(C['relations'][scored_rows][st:st + n].astype(np.int64)).to(device), pair_a=torch.from_numpy(C['pair_a'][scored_rows][st:st + n].astype(np.int64)).to(device), pair_b=torch.from_numpy(C['pair_b'][scored_rows][st:st + n].astype(np.int64)).to(device), part_geometry=torch.from_numpy(C['part_geometry'][scored_rows][st:st + n].astype(np.float32)).to(device))
        put('rows', rows); put('coords', bt['x'].cpu().numpy()); put('weight', bt['w'].cpu().numpy()); put('capture', C['capture'][scored_rows][st:st + n]); put('block', C['block'][scored_rows][st:st + n]); put('provider', C['provider'][scored_rows][st:st + n]); put('exterior', C['exterior'][scored_rows][st:st + n]); put('y_img', bt['y_img'].cpu().numpy().astype(np.float16))
        seed = CELL_SEED * 7919 + k; gen = torch.Generator().manual_seed(seed); put('sample_seed', np.full(n, seed, np.int64))
        for name, head in heads.items():
            logpi, mu, sigma = head.params(bt['x']); Zs = sample_mixture(head, bt['x'], n_samples, gen, sphere); wk = torch.full((n, n_samples), 1.0 / n_samples, device=device)
            P = panel_from_samples(model, Zs, wk, T, pairs)
            for key, v in P.items(): put(f'{name}__{key}', v.cpu().numpy())
            Us = _decode_unit(model, Zs, bt['cells'], bt['pos'], bt['ok']); Xi = image_mean(Us, bt['ok']); h = n_samples // 2
            put(f'{name}__es_image_mcerr', ((energy_score_mc(Xi[:, :h], bt['y_img']) - energy_score_mc(Xi[:, h:], bt['y_img'])).abs() / 2 ** 0.5).cpu().numpy()); put(f'{name}__es_image_s16', energy_score_mc(Xi[:, :16], bt['y_img']).cpu().numpy())
            rank, pit = ensemble_rank(Xi, bt['y_img'], gen); put(f'{name}__rank', rank.cpu().numpy().astype(np.int16)); put(f'{name}__pit', pit.cpu().numpy()); geo = CAL.ensemble_geometry(Xi, bt['y_img'])
            for key, v in geo.items(): put(f'{name}__{key}', v.cpu().numpy())
            Xb = band_means(Us, bt['ok'], bt['bands']); rank_b, _ = ensemble_rank(Xb, bt['y_bands'], gen); put(f'{name}__rank_bands', rank_b.cpu().numpy().astype(np.int16))
            put(f'{name}__sigma_mean', sigma.mean((1, 2)).cpu().numpy()); put(f'{name}__pi_max', logpi.exp().max(1).values.cpu().numpy()); put(f'{name}__ambient_nll', ambient_nll(head, bt['z'], bt['x']).cpu().numpy())
            if st < save_sample_rows: put(f'{name}__samples_image', Xi.cpu().numpy().astype(np.float16))
        # references: own code (point), nearest distinct captures from the bank (decoded codes and raw teacher summaries)
        Po = panel_reference_point(model, bt['z'], T, pairs)
        for key, v in Po.items(): put(f'own_code__{key}', v.cpu().numpy())
        groups = nearest_captures(bt['x'].cpu().numpy(), C['capture'][scored_rows][st:st + n], bank, KNN)
        zc = torch.stack([torch.stack([bz[g].mean(0) for g in gs]) if gs else torch.zeros(KNN, bz.shape[1], device=device) for gs in groups]); mc = torch.stack([torch.stack([bm[g].mean(0) for g in gs]) if gs else torch.zeros(KNN, bm.shape[1], device=device) for gs in groups])
        ncap = torch.tensor([len(gs) for gs in groups], device=device).clamp(min=1); wkn = (torch.arange(KNN, device=device)[None, :] < ncap[:, None]).float(); wkn = wkn / wkn.sum(1, keepdim=True)
        Uk = _decode_unit(model, _project(zc, sphere), bt['cells'], bt['pos'], bt['ok']); put('nearest_code__es_image', energy_score(image_mean(Uk, bt['ok']), wkn, bt['y_img']).cpu().numpy()); put('nearest_code__es_bands', energy_score(band_means(Uk, bt['ok'], bt['bands']), wkn, bt['y_bands']).cpu().numpy())
        put('nearest_teacher__es_image', energy_score(mc, wkn, bt['y_img']).cpu().numpy()); put('nearest_captures_used', ncap.cpu().numpy())
        if k % 10 == 0: log(f'readout evaluate: {st + n}/{S.n} rows ({time.time() - t0:.0f} s)')
    out = {k: np.concatenate(v) for k, v in out.items()}
    out['_meta'] = np.array(json.dumps(dict(rows=int(S.n), samples=n_samples, heads=list(heads), bank_rows=int(Bk.n), pairs=int(len(pairs)), cell_seed=CELL_SEED, sphere=bool(sphere), support='sphere' if sphere else 'ambient', seconds=time.time() - t0, when=now()))); return out


def scores(P, heads, providers=None):
    meta = json.loads(str(P['_meta'])); S = int(meta['samples']); blocks = P['block']; w = P['weight']; Sc = dict(rows=int(len(P['rows'])), samples=S, heads=list(heads), bank_rows=meta['bank_rows'], supported_pairs=meta['pairs'],
                                                                                                                      predictive_law='mixture in code space, codes projected to the code sphere, decoded by the frozen decoder at the row\'s fixed cells; measurement = unit cell vectors (image mean; 2 x 2 band means for configuration)', weighting='capture-balanced (mean weight 1)')
    bb = lambda v: block_bootstrap(v, blocks, weights=w); E = {}
    for name in heads:
        E[name] = dict(es_image=bb(P[f'{name}__es_image']), es_image_mc_error_mean=float(np.nanmean(P[f'{name}__es_image_mcerr'])), es_image_s32_minus_s16=float(np.nanmean(P[f'{name}__es_image'] - P[f'{name}__es_image_s16'])), es_bands=bb(P[f'{name}__es_bands']), contrast=bb(P[f'{name}__contrast']),
                       presence_brier=bb(P[f'{name}__presence_brier']), cooccurrence_brier=bb(P[f'{name}__cooccurrence_brier']) if f'{name}__cooccurrence_brier' in P else None,
                       relations={k.split('__')[1]: bb(P[k]) for k in P if k.startswith(f'{name}__relation_')}, ambient_nll=bb(P[f'{name}__ambient_nll']), sigma_mean=float(np.mean(P[f'{name}__sigma_mean'])), pi_max_mean=float(np.mean(P[f'{name}__pi_max'])),
                       calibration=CAL.histogram(P[f'{name}__rank'], S, w), calibration_bands=CAL.histogram(P[f'{name}__rank_bands'], S, w),
                       geometry={k: dict(mean=float(np.mean(P[f'{name}__{k}'])), median=float(np.median(P[f'{name}__{k}'])), p10=float(np.percentile(P[f'{name}__{k}'], 10)), p90=float(np.percentile(P[f'{name}__{k}'], 90))) for k in ('spread', 'displacement', 'spread_ratio')})
        _, inv, cnt = np.unique(P['capture'], return_inverse=True, return_counts=True); ex = P['exterior']; t = np.percentile(ex, [33, 66])
        E[name]['calibration_by_stratum'] = dict(provider=CAL.by_strata(P[f'{name}__rank'], S, P['provider'], providers, w), capture_multiplicity=CAL.by_strata(P[f'{name}__rank'], S, (cnt[inv] > 1).astype(int), ['single_view', 'multi_view'], w),
                                                 support=CAL.by_strata(P[f'{name}__rank'], S, np.digitize(ex, t), ['low', 'mid', 'high'], w))
        E[name]['es_image_by_provider'] = {str(providers[p]) if providers else int(p): float(np.average(P[f'{name}__es_image'][P['provider'] == p], weights=w[P['provider'] == p])) for p in np.unique(P['provider'])}
    Sc['heads'] = E; Sc['references'] = dict(own_code_point=dict(es_image=bb(P['own_code__es_image']), es_bands=bb(P['own_code__es_bands']), presence_brier=bb(P['own_code__presence_brier'])), nearest_captures_decoded=dict(es_image=bb(P['nearest_code__es_image']), es_bands=bb(P['nearest_code__es_bands'])), nearest_captures_teacher=dict(es_image=bb(P['nearest_teacher__es_image'])), captures_per_query=float(np.mean(P['nearest_captures_used'])))
    # paired gains between heads (same rows): conditional vs unconditional / single when present, and every head vs the references
    G = {}
    cond = [h for h in heads if h.endswith('conditional') or 'k' in h]; 
    for a in heads:
        for b_ in heads:
            if a != b_: G[f'{a}_minus_{b_}__es_image'] = bb(P[f'{a}__es_image'] - P[f'{b_}__es_image']); G[f'{a}_minus_{b_}__es_bands'] = bb(P[f'{a}__es_bands'] - P[f'{b_}__es_bands'])
        G[f'{a}_minus_nearest_teacher__es_image'] = bb(P[f'{a}__es_image'] - P['nearest_teacher__es_image']); G[f'{a}_minus_nearest_decoded__es_image'] = bb(P[f'{a}__es_image'] - P['nearest_code__es_image']); G[f'{a}_minus_nearest_decoded__es_bands'] = bb(P[f'{a}__es_bands'] - P['nearest_code__es_bands'])
    Sc['paired_differences'] = dict(note='lower is better; a difference whose interval excludes zero separates the two laws on these blocks', **G)
    Sc['calibration_interpretation'] = CAL.INTERPRETATION; return Sc


def reproduce(path):
    """Independent numpy recomputation from the saved per-row file: weighted means and, for every head with saved samples, the image energy score from
    the saved samples (U-statistic, no torch) and the rank-0 share."""
    P = dict(np.load(path)); meta = json.loads(str(P['_meta'])); S = int(meta['samples']); w = P['weight'].astype(np.float64); out = dict(rows=int(len(P['rows'])), heads={})
    def wmean(v): v = np.asarray(v, np.float64); m = np.isfinite(v); return float((v[m] * w[m]).sum() / w[m].sum())
    for name in meta['heads']:
        rec = dict(es_image_wmean=wmean(P[f'{name}__es_image']), es_bands_wmean=wmean(P[f'{name}__es_bands']), rank0_share_weighted=float(((P[f'{name}__rank'] == 0) * w).sum() / w.sum()), rank0_share_unweighted=float((P[f'{name}__rank'] == 0).mean()))   # the scores' histogram is capture-weighted: compared like with like (review note)
        if f'{name}__samples_image' in P:
            X = P[f'{name}__samples_image'].astype(np.float64); y = P['y_img'][:len(X)].astype(np.float64); n = len(X); d1 = np.linalg.norm(X - y[:, None, :], axis=-1).mean(1); pair = np.zeros(n)
            for i in range(n):
                G = X[i] @ X[i].T; sq = np.diag(G); D2 = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * G, 0.0)); np.fill_diagonal(D2, 0.0); pair[i] = D2.sum() / (S * (S - 1))
            es = d1 - 0.5 * pair; rec['es_image_recomputed_from_samples'] = dict(rows=int(n), max_abs_difference_to_saved=float(np.abs(es - P[f'{name}__es_image'][:n]).max()), note='float16 samples: agreement to ~1e-3')
            items = np.concatenate([y[:, None, :], X], 1); loo = (items.sum(1, keepdims=True) - items) / S; d = np.linalg.norm(items - loo, axis=-1); greater = (d[:, 1:] > d[:, :1]).sum(1); rec['rank0_share_recomputed'] = float((greater == 0).mean()); rec['rank0_share_saved_first_rows'] = float((P[f'{name}__rank'][:n] == 0).mean())
        out['heads'][name] = rec
    out['references'] = dict(nearest_teacher_es_image_wmean=wmean(P['nearest_teacher__es_image']), own_code_es_image_wmean=wmean(P['own_code__es_image'])); out['predictions_sha256'] = sha_file(path); return out


# ============================================================================================================== analytic checks of the estimator
def enumerate_energy(pi, atoms_k, y):
    """Exact energy score of a discrete mixture law: component k puts equal mass on its atoms (n_k, D). Used to check the stratified estimator."""
    K = len(pi); d1 = sum(pi[k] * np.linalg.norm(atoms_k[k] - y, axis=-1).mean() for k in range(K)); d2 = 0.0
    for k in range(K):
        for l in range(K): A, B_ = atoms_k[k], atoms_k[l]; d2 += pi[k] * pi[l] * np.linalg.norm(A[:, None, :] - B_[None, :, :], axis=-1).mean()
    return d1 - 0.5 * d2
