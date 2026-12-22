"""Checkpointed training of the Biel field on the frozen bundle (or the synthetic world). One fit per process; exact resume from the
last checkpoint (minibatch cursor, optimiser, every random state, validation accumulators, stop-rule state); binding refusal when
data, rows, configuration, code or runtime changed; SIGTERM / SIGINT / SIGUSR1 (installed only inside `fit`) checkpoint at the next
batch boundary and return None (exit 75). Stop rule v2: validation under the same masks and the same loss-internal samples every epoch,
objective = weighted total without the comparator terms, lowest-objective state kept, stop after `patience` epochs without a
`min_delta` improvement. The outer test is never requested (every row passes the contract guard before any read)."""
import fcntl, json, os, resource, signal, sys, time
from copy import deepcopy
from pathlib import Path
import numpy as np, torch
from .common import OUT, SOURCE, TOOLS, save_json, load_json, sha_array, digest, code_hashes, now, mem, logger
from . import frozen as FZ
from .model import BielField, field_losses, weighted_total, family_values, family, RECIPE

VARIANTS = ('joint', 'geo_detached', 'no_geography', 'no_language_distillation', 'frozen_v3_heads')
VARIANTS_20261016 = ('joint_regularized', 'aligned')   # engineering generation 2026-10-16 (guarded.py); they need the 2026-10-16 recipe keys
VARIANTS_ALL = VARIANTS + VARIANTS_20261016


def load_recipe(path): r = load_json(path); return {k: v for k, v in r.items() if k not in ('status', 'design', 'foundation', 'targets', 'normalisation', 'variants')}


def apply_variant(cfg, variant):
    cfg = deepcopy(cfg); cfg['variant'] = variant
    if variant == 'joint': pass
    elif variant in ('geo_detached', 'no_geography'): cfg['geo_detach'] = True
    elif variant == 'no_language_distillation': cfg['loss_weights'] = dict(cfg['loss_weights'], language=0.0)   # removes the ADDITIONAL distillation terms only; the scene decoder's fixed aligned target (recipe v3) stays
    elif variant == 'no_language': raise ValueError("variant 'no_language' is misnamed: the scene decoder keeps its aligned target; use 'no_language_distillation'")
    elif variant == 'frozen_v3_heads': cfg['shared'] = 'frozen_v3'
    elif variant == 'joint_regularized': cfg['diversity_enabled'] = True   # the original joint objective (density gradient share into the code) plus the diversity protection
    elif variant == 'aligned': cfg.update(diversity_enabled=True, geo_objective='align', geo_detach=True)   # directional alignment replaces the density term on the image route; density heads read detached codes
    else: raise ValueError(f'unknown variant {variant}; one of {VARIANTS_ALL}')
    if cfg.get('diversity_enabled') or cfg.get('geo_objective'):
        if 'diversity' not in cfg or 'stop_families' not in cfg: raise ValueError(f'variant {variant} needs the 2026-10-16 recipe (diversity block and stop_families)')
    return cfg


def batch_gen(seed, epoch, k, validation):
    g = torch.Generator(); g.manual_seed(int(seed) * 1000003 + (104729 if validation else 0) + (0 if validation else int(epoch) * 100003) + int(k)); return g


def sample_masks(b, rate, scheme_probs, rng):
    """Recipe-v3 mask schemes (content / position / geometry withheld on `rate` of the exterior cells of one image), sized from the batch."""
    e = b['e_cell']; B, N = e.shape; z = torch.zeros_like(e); mc, mp, mg = z.clone(), z.clone(), z.clone(); schemes = rng.choice(4, size=B, p=scheme_probs)
    u = torch.from_numpy(rng.random((B, N))).to(e.device) < rate; u &= e
    for i, s in enumerate(schemes):
        if s == 0: mc[i] = u[i]
        elif s == 1: mp[i] = u[i]
        elif s == 2: mg[i] = u[i]
    return mc, mp, mg, schemes


def objective(L, cfg):
    """The stop-rule objective: without `stop_families` (2026-10-14 behaviour) every non-comparator family, geography included; with it (2026-10-16)
    only the listed fixed-target families, so geography / alignment / diversity never select the checkpoint."""
    fams = cfg.get('stop_families'); return weighted_total(L, cfg, exclude=('comparator',), only=tuple(fams) if fams else None)


def grad_scales(model, L, cfg):
    """Per-family gradient norm on the image route (development diagnostic, first training batch of each epoch): what each family actually
    moves, independent of its nominal weight."""
    img = model.image_parameters(); out = {}
    for f, v in family_values(L, cfg).items():
        if f.startswith('comparator'): continue
        g = torch.autograd.grad(v * cfg['loss_weights'].get(f, 1.0), img, retain_graph=True, allow_unused=True); sq = [(x ** 2).sum() for x in g if x is not None]; out[f'grad_{f}'] = float(torch.sqrt(sum(sq))) if sq else 0.0
    return out


def build_model(cfg, data, device): return BielField(cfg, data.n_cells, data.vocab_size, data.d_scene3, data.d_local3).to(device)


def checkpoint(path, state, model, opt, rng, vrng):
    state.update(model=model.state_dict(), optimizer=opt.state_dict(), torch_rng=torch.get_rng_state(), numpy_rng=rng.bit_generator.state, val_rng=vrng.bit_generator.state,
                 cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() and next(model.parameters()).is_cuda else [], saved=now())
    tmp = Path(str(path) + '.tmp')
    with tmp.open('wb') as f: torch.save(state, f); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def step_batch(model, data, bn, device, cfg, rng, gen, training, text=None, aux=None):
    """One batch: frozen forward (no gradient) under the sampled masks, field forward, losses. Returns (L, D, n_rows)."""
    b = data.to_device(bn, device); ex = data.extras(bn['rows']); x = torch.from_numpy(ex['coords']).to(device); x_ok = torch.from_numpy(ex['coords_ok']).to(device); w = torch.from_numpy(ex['weight']).to(device)
    mc, mp_, mg, _ = sample_masks(b, cfg['mask_rate'], np.array(cfg['scheme_probs']) / sum(cfg['scheme_probs']), rng)
    fo = data.frozen_forward(b, mc, mp_, mg)
    if aux is not None: aux['capture'] = torch.from_numpy(np.asarray(ex['capture'])).to(device)
    with torch.set_grad_enabled(training):
        o = model(fo, b, mp_); L, D = field_losses(model, fo, o, b, x, x_ok, w, gen, cfg, data.m3, text=text, aux=aux)
    return L, D, len(bn['rows'])


@torch.no_grad()
def refit_codes(model, data, b):
    """The codes the density refit sees: the clean inference route (frozen forward without masks, field forward without masks), identical to
    what evaluation and export use."""
    was = model.training; model.eval(); z = model(data.frozen_forward(b), b)['scene']; model.train(was); return z


def make_optimizer(model, cfg):
    groups = model.parameter_groups(); return torch.optim.AdamW([dict(params=ps, name=n) for n, ps in groups.items() if ps], lr=cfg['lr'], weight_decay=cfg['weight_decay']), groups


def clip_groups(groups, max_norm=1.0):
    for ps in groups.values():
        if ps: torch.nn.utils.clip_grad_norm_(ps, max_norm)


def fit(data, cfg, out, device, checkpoint_seconds=300, stop_after_batches=None, log=print):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); device = torch.device(device); tr, va = np.asarray(data.tr), np.asarray(data.va)
    if not len(tr) or not len(va) or np.intersect1d(tr, va).size: raise ValueError('empty or overlapping train / validation rows')
    identity = dict(data.identity, n_cells=data.n_cells, vocab_size=data.vocab_size, d_scene3=data.d_scene3)
    binding = digest(dict(cfg=cfg, identity=identity, tr=sha_array(tr), va=sha_array(va), code=code_hashes(), torch=torch.__version__, numpy=np.__version__, recipe=RECIPE))
    with (out / 'worker.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _fit(data, tr, va, cfg, out, identity, binding, device, checkpoint_seconds, stop_after_batches, log)


def _fit(data, tr, va, cfg, out, identity, binding, device, checkpoint_seconds, stop_after_batches, log):
    torch.manual_seed(cfg['seed']); rng = np.random.default_rng(cfg['seed']); vrng = np.random.default_rng(cfg['seed'] + 104729)
    model = build_model(cfg, data, device); opt, groups = make_optimizer(model, cfg); ckpt = out / 'latest.pt'
    bank = None
    if cfg.get('diversity_enabled'):
        from .guarded import CodeBank
        bank = CodeBank(model.d_z, cfg.get('diversity', {}).get('bank_size', 4096), device)
    state = dict(binding=binding, recipe=RECIPE, epoch=0, phase='train', order=None, cursor=0, k=0, totals={}, diag={}, n=0, curves=[], best_loss=float('inf'), best_state=None, best_epoch=-1,
                 reference=float('inf'), bad=0, batches=0, done=False, stopped_by='cap', seconds=0.0, rows_seen=0, refit_epoch=0, refit_curves=[], refit_done=False, refit_optimizer=None, refit_rng=None)
    if ckpt.exists():
        state = torch.load(ckpt, map_location='cpu', weights_only=False)
        if state['binding'] != binding: raise SystemExit('RESUME REFUSED: checkpoint binding differs (data, configuration, rows, code or runtime)')
        model.load_state_dict(state['model']); opt.load_state_dict(state['optimizer']); torch.set_rng_state(state['torch_rng']); rng.bit_generator.state = state['numpy_rng']; vrng.bit_generator.state = state['val_rng']
        if device.type == 'cuda' and state['cuda_rng']: torch.cuda.set_rng_state_all(state['cuda_rng'])
        if bank is not None and state.get('code_bank') is not None: bank.load_state_dict(state['code_bank'])
        log(f"resumed: epoch {state['epoch']} phase {state['phase']} cursor {state['cursor']} ({state['batches']} batches so far)")
    n_params = sum(p.numel() for p in model.parameters()); n_img = sum(p.numel() for p in model.image_parameters())
    save_json(out / 'binding.json', dict(binding=binding, recipe=RECIPE, cfg=cfg, identity=identity, train_rows=int(len(tr)), val_rows=int(len(va)), params=int(n_params), image_route_params=int(n_img), device=str(device), code=code_hashes(), started=now()))
    log(f'field model: {n_params:,} parameters ({n_img:,} image route; {n_params - n_img:,} density heads); {mem()}')
    stop_flag = [False]; handlers = {s: signal.signal(s, lambda *_: stop_flag.__setitem__(0, True)) for s in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1)}
    last = time.monotonic(); start_batches = state['batches']; t_phase = time.monotonic(); frozen_sha = getattr(getattr(data, 'frozen', None), 'state_sha', None)
    try:
        while state['epoch'] < cfg['epochs'] and not state['done'] and state['phase'] != 'refit':
            training = state['phase'] == 'train'; model.train(training)
            if state['order'] is None:
                state['order'] = rng.permutation(tr) if training else va.copy(); state['k'] = 0
                if not training: vrng = np.random.default_rng(cfg['seed'] + 104729)
            order = state['order']; B = cfg['batch']
            it = data.batches([np.sort(order[s:s + B]) for s in range(state['cursor'], len(order), B)], 'train' if training else 'val')
            for bn in it:
                gen = batch_gen(cfg['seed'], state['epoch'], state['k'], not training)
                aux = dict(bank=bank) if bank is not None else None; L, D, n = step_batch(model, data, bn, device, cfg, rng if training else vrng, gen, training, aux=aux)
                total = weighted_total(L, cfg); obj = objective(L, cfg)
                if not torch.isfinite(total): raise ValueError(f"non-finite loss at epoch {state['epoch']} batch {state['k']}; last valid checkpoint retained")
                if training and state['k'] == 0: D.update(grad_scales(model, L, cfg))
                if training: opt.zero_grad(); total.backward(); clip_groups(groups, 1.0); opt.step()
                if training and bank is not None: bank.push(aux['scene'], aux['capture'], torch.from_numpy(data.extras(bn['rows'])['weight']).to(device))
                for k_, v in dict(L, total=total, objective=obj).items(): state['totals'][k_] = state['totals'].get(k_, 0.0) + float(v.detach()) * n
                for k_, v in D.items(): state['diag'][k_] = state['diag'].get(k_, 0.0) + float(v) * n
                state['n'] += n; state['cursor'] += n; state['k'] += 1; state['batches'] += 1; state['rows_seen'] += n if training else 0
                stop = stop_flag[0] or (stop_after_batches is not None and state['batches'] - start_batches >= stop_after_batches)
                if stop or time.monotonic() - last >= checkpoint_seconds:
                    state['seconds'] += time.monotonic() - t_phase; t_phase = time.monotonic(); state['code_bank'] = bank.state_dict() if bank is not None else None; checkpoint(ckpt, state, model, opt, rng, vrng); last = time.monotonic()
                    peak = torch.cuda.max_memory_allocated() / 1e9 if device.type == 'cuda' else 0.0
                    log(f"checkpoint epoch {state['epoch']} {state['phase']} cursor {state['cursor']}/{len(order)} ({state['batches']} batches; peak card {peak:.2f} GB; {mem()})")
                    save_json(out / 'progress.json', dict(recipe=RECIPE, binding=binding, epoch=state['epoch'], phase=state['phase'], cursor=state['cursor'], total_rows=len(order), batches=state['batches'], rows_seen=state['rows_seen'], seconds=state['seconds'], done=state['done'], best_epoch=state['best_epoch']))
                    if stop:
                        save_json(out / 'status.json', dict(status='checkpointed', epoch=state['epoch'], phase=state['phase'], cursor=state['cursor'], batches=state['batches'], binding=binding)); it.close(); return None
            scores = {k_: v / max(state['n'], 1) for k_, v in state['totals'].items()}; diag = {k_: v / max(state['n'], 1) for k_, v in state['diag'].items()}; state.update(order=None, cursor=0, totals={}, diag={}, n=0)
            if training: state.update(train_scores=scores, train_diag=diag, phase='val')
            else:
                ep = state['epoch']; val = scores['objective']; state['seconds'] += time.monotonic() - t_phase; t_phase = time.monotonic()
                state['curves'].append(dict(epoch=ep, train=state['train_scores'], val=scores, train_diag=state['train_diag'], val_diag=diag, seconds=state['seconds'], peak_card_gb=torch.cuda.max_memory_allocated() / 1e9 if device.type == 'cuda' else None))
                if val < state['best_loss']: state.update(best_loss=val, best_state={k_: v.detach().cpu().clone() for k_, v in model.state_dict().items()}, best_epoch=ep)
                if val < state['reference'] - cfg['min_delta']: state.update(reference=val, bad=0)
                else: state['bad'] += 1
                log(f"epoch {ep} train {state['train_scores']['objective']:.4f} val {val:.4f} (best {state['best_loss']:.4f} @ {state['best_epoch']}, bad {state['bad']}; {state['seconds'] / 60:.1f} min) " + ' '.join(f'{k_}={v:.3f}' for k_, v in scores.items() if k_ not in ('total', 'objective')) + ' | ' + ' '.join(f'{k_}={v:.3f}' for k_, v in diag.items()))
                state.update(epoch=ep + 1, phase='train')
                if state['bad'] >= cfg['patience']: state.update(done=True, stopped_by='patience')
                state['code_bank'] = bank.state_dict() if bank is not None else None; checkpoint(ckpt, state, model, opt, rng, vrng); last = time.monotonic(); save_json(out / 'curves.json', state['curves'])
        state['done'] = True
        # density refit: the conditional density and its comparators are read-outs of the final representation; they lag a moving
        # representation during joint training, so they are refitted on the selected (best) codes of the clean inference route, image route frozen
        R = int(cfg.get('density_refit_epochs', 0))
        if state['phase'] != 'refit':
            state.update(phase='refit', refit_epoch=0, order=None, cursor=0, k=0, totals={}, diag={}, n=0, refit_curves=[]); model.load_state_dict(state['best_state']); state['best_restored'] = True
            checkpoint(ckpt, state, model, opt, rng, vrng)
        if R and not state.get('refit_done'):
            dgroups = {n_: ps for n_, ps in groups.items() if n_ not in ('image', 'align')}; dens = [p for ps in dgroups.values() for p in ps]; ropt = torch.optim.AdamW([dict(params=ps, name=n_) for n_, ps in dgroups.items()], lr=cfg['lr'], weight_decay=cfg['weight_decay']); rrng = np.random.default_rng(cfg['seed'] + 2)
            if state.get('refit_optimizer') is not None: ropt.load_state_dict(state['refit_optimizer']); rrng.bit_generator.state = state['refit_rng']
            model.eval(); B = cfg['batch']; t_phase = time.monotonic()
            while state['refit_epoch'] < R:
                if state['order'] is None: state['order'] = rrng.permutation(tr); state['k'] = 0
                order = state['order']; it = data.batches([np.sort(order[s:s + B]) for s in range(state['cursor'], len(order), B)], 'refit')
                for bn in it:
                    b = data.to_device(bn, device); ex = data.extras(bn['rows']); x = torch.from_numpy(ex['coords']).to(device); x_ok = torch.from_numpy(ex['coords_ok']).to(device); w = torch.from_numpy(ex['weight']).to(device)
                    z = refit_codes(model, data, b)   # clean inference codes (no masks): the density is a read-out of the representation as it is used (R2-3)
                    wn = w * x_ok.float(); wn = wn / wn.sum().clamp(min=1e-12); terms = dict(geo_nll=-(wn * model.geo.log_prob(z, x)).sum() / model.d_z, geo_single_nll=-(wn * model.geo_single.log_prob(z, x)).sum() / model.d_z, geo_uncond_nll=-(wn * model.geo_uncond.log_prob(z, x)).sum() / model.d_z)
                    loss = sum(terms.values())
                    if not torch.isfinite(loss): raise ValueError('non-finite density refit loss')
                    ropt.zero_grad(); loss.backward(); clip_groups(dgroups, 1.0); ropt.step(); n = len(bn['rows'])   # each density head clipped on its own (R2-3)
                    for k_, v in terms.items(): state['totals'][k_] = state['totals'].get(k_, 0.0) + float(v.detach()) * n
                    state['n'] += n; state['cursor'] += n; state['k'] += 1; state['batches'] += 1
                    stop = stop_flag[0] or (stop_after_batches is not None and state['batches'] - start_batches >= stop_after_batches)
                    if stop or time.monotonic() - last >= checkpoint_seconds:
                        state['seconds'] += time.monotonic() - t_phase; t_phase = time.monotonic(); state['refit_optimizer'] = ropt.state_dict(); state['refit_rng'] = rrng.bit_generator.state; checkpoint(ckpt, state, model, opt, rng, vrng); last = time.monotonic()
                        log(f"checkpoint refit epoch {state['refit_epoch']} cursor {state['cursor']}/{len(order)} ({state['batches']} batches)")
                        if stop:
                            save_json(out / 'status.json', dict(status='checkpointed', epoch=state['epoch'], phase='refit', refit_epoch=state['refit_epoch'], cursor=state['cursor'], batches=state['batches'], binding=binding)); it.close(); return None
                sc = {k_: v / max(state['n'], 1) for k_, v in state['totals'].items()}; state['refit_curves'].append(dict(epoch=state['refit_epoch'], train=sc)); state['seconds'] += time.monotonic() - t_phase; t_phase = time.monotonic()
                log(f"density refit epoch {state['refit_epoch']} " + ' '.join(f'{k_}={v:.3f}' for k_, v in sc.items())); state.update(refit_epoch=state['refit_epoch'] + 1, order=None, cursor=0, totals={}, n=0)
                state['refit_optimizer'] = ropt.state_dict(); state['refit_rng'] = rrng.bit_generator.state; checkpoint(ckpt, state, model, opt, rng, vrng); last = time.monotonic()
        state['refit_done'] = True; checkpoint(ckpt, state, model, opt, rng, vrng); model.eval()
        if frozen_sha is not None and not data.frozen.unchanged(): raise RuntimeError('frozen v3 parameters changed during the fit')
        tmp = out / 'field_model.pt.tmp'; torch.save(dict(state=model.state_dict(), cfg=cfg, recipe=RECIPE, binding=binding, identity=identity, best_epoch=state['best_epoch'], best_val=state['best_loss'], refit_curves=state.get('refit_curves', [])), tmp); os.replace(tmp, out / 'field_model.pt')
        save_json(out / 'status.json', dict(status='fit_complete', recipe=RECIPE, variant=cfg.get('variant'), best_epoch=state['best_epoch'], best_val=state['best_loss'], epochs_run=state['epoch'], stopped_by=state['stopped_by'], density_refit_epochs=len(state.get('refit_curves', [])), seconds=state['seconds'],
                                             peak_card_gb=torch.cuda.max_memory_allocated() / 1e9 if device.type == 'cuda' else None, frozen_unchanged=True if frozen_sha is None else data.frozen.unchanged(), empirical_validation='not_run', human_validation='not_run', binding=binding))
        log(f"fit complete: best epoch {state['best_epoch']} val {state['best_loss']:.4f}, {state['epoch']} epochs, stopped by {state['stopped_by']}; density refit {len(state.get('refit_curves', []))} epochs")
        return model, state
    finally:
        for s, h in handlers.items(): signal.signal(s, h)


# ============================================================================================================== real data
class RealData:
    """The trainer's data interface on the frozen bundle: contract-guarded rows, the frozen spawned readers, the frozen v3 forward."""
    def __init__(self, device, log=print, workers=6, depth=8, batch=32):
        from . import contract as CT
        self.T, self.tr, self.va, identity, self.part = FZ.load_data(log); self.contract = CT.Contract(self.part, self.tr, self.va); self.frozen = FZ.FrozenV3(device)
        self.t3 = self.frozen.t3; self.m3 = sys.modules['model3']; self.D3 = self.t3.D3; self.vocab = self.frozen.vocab
        self.vocab_size, self.n_cells, self.d_scene3, self.d_local3 = self.vocab.size - 1, self.frozen.grid ** 2, self.frozen.d_scene, self.frozen.cfg['d']
        if str(TOOLS) not in sys.path: sys.path.insert(0, str(TOOLS))
        from process_v3_reader import ProcessPrefetcher
        self.reader = ProcessPrefetcher(self.T, self.vocab, workers=max(1, min(workers, 8)), depth=max(1, min(depth, 8)), data3=self.D3, source=SOURCE, batch_capacity=batch)
        self.identity = dict(identity, frozen=FZ.seal(), frozen_state_sha256=self.frozen.state_sha, reader='ProcessPrefetcher from the frozen run tools (spawned readers, data3 collator)', workers=workers, depth=depth)

    def batches(self, idx_list, stage): return self.reader.batches(self.contract.guarded(idx_list, stage))
    def to_device(self, bn, device): return self.D3.to_device(bn, device)
    def frozen_forward(self, b, mc=None, mp=None, mg=None): return self.frozen.forward(b, mc, mp, mg)
    def extras(self, rows): return self.contract.extras(rows)
    def close(self): self.reader.close()


def cohort(data, cfg, max_train_rows=None, val_limit=None):
    """A seeded engineering cohort: uniform rows within each frozen split (never a population claim). Records its hashes."""
    rec = {}
    if max_train_rows: g = np.random.default_rng(cfg['seed']); data.tr = np.sort(g.choice(data.tr, min(max_train_rows, len(data.tr)), replace=False)); rec['engineering_train_rows'] = int(len(data.tr))
    if val_limit: g = np.random.default_rng(cfg['seed'] + 1); data.va = np.sort(g.choice(data.va, min(val_limit, len(data.va)), replace=False)); rec['engineering_val_rows'] = int(len(data.va))
    rec.update(train_rows_sha256=sha_array(np.asarray(data.tr)), val_rows_sha256=sha_array(np.asarray(data.va))); return rec


def apply_fold(data, cfg, out, kind, k, log=print, stop_share=None, seed=20261016):
    """Development fit on the bound capture-safe folds (plan §2): training rows = every fold but k. Stop-rule set: by default fold k itself (the
    2026-10-14/15 convention: the held fold is the stop set and the scored set); with `stop_share` (2026-10-16 r3) a seeded capture-grouped share of
    the KEPT rows is withheld as the stop set and fold k is excluded from fitting AND stopping, so a later read-out scored on fold k rests on an
    adapter that never saw it in any role (the frozen foundation's exposure stays disclosed). Records the roles in the configuration (binding)."""
    from .common import sha_file
    path = Path(out) / 'development_folds.npz'; f = np.load(path); rows, ids = f['rows'], f[kind]
    if not np.array_equal(rows, np.asarray(data.tr)): raise ValueError('development folds were bound on a different training row set')
    held, kept = rows[ids == k], rows[ids != k]
    if not len(held) or not len(kept): raise ValueError(f'empty fold {k} of {kind}')
    if stop_share:
        cap = data.contract.capture_code[kept] if hasattr(data, 'contract') else data.all['capture'][kept]; ucap = np.unique(cap); g = np.random.default_rng(seed); stop_caps = ucap[g.permutation(len(ucap))[:max(1, int(round(stop_share * len(ucap))))]]
        is_stop = np.isin(cap, stop_caps); fit, stop = kept[~is_stop], kept[is_stop]
        if np.intersect1d(cap[~is_stop], cap[is_stop]).size: raise ValueError('capture leakage between fit and stop rows')
        data.tr, data.va = fit, stop; cfg['development_fold'] = dict(kind=kind, fold=int(k), folds_sha256=sha_file(path), kept_rows=int(len(kept)), held_rows=int(len(held)), fit_rows=int(len(fit)), stop_rows=int(len(stop)), stop_share=float(stop_share), stop_seed=int(seed), stop_rule_set=f'a seeded capture-grouped {stop_share:.0%} slice of the kept rows; fold {k} is excluded from fitting and stopping (scored later by the read-out only); frozen validation split unused')
        log(f'development fold {kind} {k}: {len(fit)} fit rows, {len(stop)} stop rows (capture slice), {len(held)} held-out rows excluded from both roles')
    else:
        data.tr, data.va = kept, held; cfg['development_fold'] = dict(kind=kind, fold=int(k), folds_sha256=sha_file(path), kept_rows=int(len(kept)), held_rows=int(len(held)), stop_rule_set='the held-out development fold; frozen validation split unused')
        log(f'development fold {kind} {k}: {len(kept)} training rows, {len(held)} held-out rows (stop-rule set)')
    return cfg


def resolve_cfg(a):
    cfg = apply_variant(load_recipe(a.recipe), a.variant)
    if a.epochs: cfg['epochs'] = a.epochs
    return cfg


def deterministic():
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8': raise ValueError('set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting Python')
    torch.use_deterministic_algorithms(True); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False; torch.backends.cudnn.benchmark = False


# ============================================================================================================== stages
def fit_stage(a, out, log):
    deterministic(); cfg = resolve_cfg(a); run = out / 'fits' / (a.run or a.variant); run.mkdir(parents=True, exist_ok=True); device = torch.device(a.device)
    data = RealData(device, log, a.workers, a.depth, cfg['batch'])
    fss = getattr(a, 'fold_stop_share', None)
    if getattr(a, 'territory_fold', None) is not None: apply_fold(data, cfg, out, 'territory', a.territory_fold, log, fss)
    elif getattr(a, 'capture_fold', None) is not None: apply_fold(data, cfg, out, 'capture', a.capture_fold, log, fss)
    elif getattr(a, 'region_fold', None) is not None: apply_fold(data, cfg, out, 'region', a.region_fold, log, fss)
    rec = cohort(data, cfg, a.max_train_rows, a.val_limit)
    if a.max_train_rows or a.val_limit: cfg['engineering_cohort'] = rec
    if (run / 'status.json').exists() and (run / 'field_model.pt').exists() and load_json(run / 'status.json').get('status') == 'fit_complete':
        log(f'fit complete: {run} (immutable; a complete fit is not re-entered; later stages bind their own code)'); data.close(); save_json(run / 'read_ledger_rerun.json', data.contract.ledger_record()); return 0
    save_json(run / 'launch.json', dict(variant=a.variant, cfg=cfg, cohort=rec, device=str(device), gpu=torch.cuda.get_device_name() if device.type == 'cuda' else None, pid=os.getpid(), started=now(), production=not (a.max_train_rows or a.val_limit or a.stop_after_batches)))
    try: res = fit(data, cfg, run, device, a.checkpoint_seconds, a.stop_after_batches, log)
    finally: data.close(); save_json(run / 'read_ledger.json', data.contract.ledger_record())
    return 75 if res is None else 0


def benchmark_stage(a, out, log):
    """Production-scale speed probe on the real reader and the real frozen forward: rows / s, card memory, RSS, worker bytes read."""
    deterministic(); cfg = resolve_cfg(a); device = torch.device(a.device); data = RealData(device, log, a.workers, a.depth, cfg['batch']); model = build_model(cfg, data, device)
    opt, groups = make_optimizer(model, cfg); rng = np.random.default_rng(cfg['seed'] + int(getattr(a, 'benchmark_seed', 0) or 0)); rows = rng.permutation(data.tr); B = cfg['batch']; warm = 10   # a benchmark seed draws other rows (two concurrent benchmarks must not share the page cache)
    lst = [np.sort(rows[s:s + B]) for s in range(0, (a.batches + warm) * B, B)]; t0 = None; n = 0; res = {}
    def io_bytes():
        tot = 0
        for pid in list(data.reader.worker_pids) + [os.getpid()]:
            try: tot += int(next(l.split()[1] for l in Path(f'/proc/{pid}/io').read_text().splitlines() if l.startswith('read_bytes')))
            except Exception: pass
        return tot
    try:
        io0 = None
        for k, bn in enumerate(data.batches(lst, 'benchmark')):
            if k == warm:
                if device.type == 'cuda': torch.cuda.synchronize()
                t0 = time.monotonic(); io0 = io_bytes(); torch.cuda.reset_peak_memory_stats() if device.type == 'cuda' else None
            L, D, nb = step_batch(model, data, bn, device, cfg, rng, batch_gen(cfg['seed'], 0, k, False), True); total = weighted_total(L, cfg); opt.zero_grad(); total.backward(); clip_groups(groups, 1.0); opt.step()
            if t0 is not None: n += nb
        if device.type == 'cuda': torch.cuda.synchronize()
        dt = time.monotonic() - t0; io1 = io_bytes()
        res = dict(rows=n, seconds=dt, rows_per_s=n / dt, minutes_per_epoch=dict(train=len(data.tr) / (n / dt) / 60, validation_forward_only_estimate=len(data.va) / (n / dt) / 60 * 0.6), peak_card_gb=torch.cuda.max_memory_allocated() / 1e9 if device.type == 'cuda' else None,
                   worker_read_mb_per_row=(io1 - io0) / 1e6 / max(n, 1), rss=mem(), workers=a.workers, depth=a.depth, batch=B, device=torch.cuda.get_device_name() if device.type == 'cuda' else 'cpu', variant=a.variant, losses_last={k: float(v) for k, v in L.items()}, diag_last=D,
                   cpu_user_seconds=resource.getrusage(resource.RUSAGE_SELF).ru_utime, benchmark_seed=int(getattr(a, 'benchmark_seed', 0) or 0), rows_sha256=sha_array(np.sort(np.concatenate(lst[warm:]))), note='validation estimate assumes forward-only cost about 0.6 of a training batch; measure with --stop-after-batches on a fit for the exact figure')
    finally: data.close()
    res['read_ledger'] = data.contract.ledger_record(); save_json(out / 'benchmark.json', res); log('benchmark: ' + json.dumps({k: res[k] for k in ('rows', 'seconds', 'rows_per_s', 'minutes_per_epoch', 'peak_card_gb', 'worker_read_mb_per_row')})); return 0


def cache_stage(a, out, log):
    """Optional latent cache: the measured per-row size and the read cost are written as the justification; a cache is built only for an
    explicit --rows count (a bounded cohort), never for the full population without that justification."""
    from .frozen import FrozenV3
    per_row = dict(cells_fp16_bytes=1089 * 64 * 2, content_fp16_bytes=1089 * 64 * 2, scene_fp16_bytes=256 * 2, parts_fp16_bytes=8 * 64 * 2); total = sum(per_row.values())
    just = dict(per_row_bytes=per_row, per_row_total_bytes=total, full_population_gb=total * 220105 / 1e9, teacher_targets_per_row_bytes=1089 * 1024 + 1089 * 64 * 5,
                verdict='a latent cache removes the frozen forward (cheap on the card) but not the teacher-target reads the losses need (the dominant cost); not justified for the population; built only for an explicit bounded cohort')
    if not a.rows: save_json(out / 'cache' / 'justification.json', just); log('cache: justification written; no cache built (give --rows for a bounded cohort)'); return 0
    deterministic(); device = torch.device(a.device); data = RealData(device, log, a.workers, a.depth, 32); g = np.random.default_rng(20261014); rows = np.sort(g.choice(data.tr, min(a.rows, len(data.tr)), replace=False))
    folder = out / 'cache' / f'frozen_outputs_{len(rows)}'; folder.mkdir(parents=True, exist_ok=True); lst = [rows[s:s + 32] for s in range(0, len(rows), 32)]; t0 = time.time()
    try:
        for k, bn in enumerate(data.batches(lst, 'cache')):
            b = data.to_device(bn, device); fo = data.frozen_forward(b); np.savez(folder / f'{k:05d}.npz', rows=bn['rows'], cells=fo['cells'].half().cpu().numpy(), content=fo['content'].half().cpu().numpy(), scene=fo['scene'].half().cpu().numpy(), parts=fo['parts'].half().cpu().numpy(), exists=fo['exists'].cpu().numpy())
    finally: data.close()
    just.update(built_rows=int(len(rows)), rows_sha256=sha_array(rows), folder=str(folder), seconds=time.time() - t0, bytes_on_disk=sum(p.stat().st_size for p in folder.glob('*.npz'))); save_json(out / 'cache' / 'justification.json', just); return 0


def certify_stage(a, out, log):
    """The engineering battery: CPU synthetic tests (pytest) then the bounded real-row GPU checks. Receipts under certify/."""
    import subprocess
    cert = out / 'certify'; cert.mkdir(parents=True, exist_ok=True); rec = dict(started=now(), device=a.device)
    xml = cert / 'cpu_tests.xml'; cmd = [sys.executable, '-m', 'pytest', '-q', '-x', '--junitxml', str(xml), str(Path(__file__).parents[3] / 'scripts/biel_field/test_biel_field.py')]
    log('CPU battery: ' + ' '.join(cmd)); p = subprocess.run(cmd, capture_output=True, text=True); (cert / 'cpu_tests.log').write_text(p.stdout + p.stderr); rec['cpu_tests'] = dict(returncode=p.returncode, tail=p.stdout[-1500:])
    log(f'CPU battery rc={p.returncode}: {p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""}')
    if p.returncode != 0: save_json(cert / 'certify.json', dict(rec, status='cpu_battery_failed')); return 1
    from .realcheck import real_row_check, resume_check
    deterministic(); rec['real_rows'] = real_row_check(a, cert, log); rec['resume'] = resume_check(a, cert, log)
    ok = rec['real_rows']['status'] == 'pass' and rec['resume']['status'] == 'pass'; rec['status'] = 'pass' if ok else 'fail'; rec['finished'] = now(); save_json(cert / 'certify.json', rec); return 0 if ok else 1
