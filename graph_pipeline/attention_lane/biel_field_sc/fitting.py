"""Checkpointed, exactly resumable fitting (the r3 field.fit machinery with this generation's parameter groups and a post-fit step).

Parameter groups: multiresolution grids (lr_grid, no decay), appearance directions / provider / campaign codes (lr_residual, no decay), MLP
and bias (lr_mlp, weight decay as r3). The codes' prior lambda |code|^2 / W is applied as an EXACT proximal step after every optimiser step,
code <- code / (1 + 2 eta lambda / W) with eta Adam's per-coordinate step lr / (sqrt(v_hat) + eps): its fixed points are the stationary points
of the penalised objective, and an infinite prior sets the codes to exactly zero. Gradients are clipped separately for the shared field and
for the residual parameters, so with zero codes the shared field's updates are identical to the residual-free field's (the limit is exact).
An optional epoch-start step (the prior's per-epoch calibration) runs before the first batch of every epoch; its record
is kept in the checkpointed state and in the epoch's curve entry, and the prior it sets lives in model buffers (so the best state carries
the prior that was in force for it, and an exact resume needs no re-measurement mid-epoch). Early stopping on the stop rule (patience /
min-delta); the best state is kept in the checkpoint. A post-fit step (residual diagnostics) runs on the best state BEFORE the fit is
marked complete, so a crash there resumes from the checkpoint and never leaves a 'complete' fit without its diagnostics. A complete fit is
immutable; a folder holding another binding is refused; the deadline stops at a checkpoint (resumable, not complete). The epoch cap a fit ran
under is part of its record: a fit whose cap differs from the registered one is labelled bounded (an engineering cohort, refused in
production), and neither a complete fit nor a checkpoint is ever taken over by a call with another cap."""
import math, time
import numpy as np, torch
from .common import save_torch, save_json, load_json, sha_file, now

RESIDUAL_PARAMS = ('V', 'mu', 'e')


def prox_step(opt, model, prox):
    """The proximal step of the codes' Gaussian prior (prox = {'mu': lambda_mu / W, 'e': lambda_e / W}; inf -> exactly zero)."""
    for name, coef in (prox or {}).items():
        p = getattr(model, name, None)
        if p is None or not coef: continue
        if not math.isfinite(coef): p.data.zero_(); continue
        st = opt.state.get(p)
        if not st: continue
        g = next(gr for gr in opt.param_groups if any(q is p for q in gr['params'])); b2 = g['betas'][1]; t = float(st['step'])
        eta = g['lr'] / ((st['exp_avg_sq'] / (1 - b2 ** t)).sqrt() + g['eps']); p.data.div_(1 + 2 * eta * coef)


def complete_status(folder, binding, epochs_cap=None):
    """The status of a complete fit in `folder` (None when absent or not complete). A folder holding another binding is refused, and so is a
    complete fit written under another epoch cap (a bounded engineering fit never serves a production call, nor the reverse)."""
    st_path = folder / 'status.json'
    if not st_path.exists(): return None
    st = load_json(st_path)
    if st.get('binding') != binding: raise ValueError(f'fit refused: {folder} holds a different binding')
    if st.get('status') != 'complete': return None
    if epochs_cap is not None and st.get('epochs_cap') != int(epochs_cap): raise ValueError(f"fit refused: {folder} holds a fit capped at {st.get('epochs_cap')} epochs (this call: {int(epochs_cap)})")
    return st


def fit(model, D, cfg, folder, device, log, binding, checkpoint_seconds=300, stop_after_batches=None, deadline_unix=None, post_fit=None, registered_epochs=None):
    """D: dict(n_fit, batch_fn(model, idx, rng, dev) -> (loss, parts), stop_fn(model, dev) -> score, prox: dict or callable(model) -> dict,
    epoch_start: optional callable(model, dev, epoch) -> record, run before the first batch of each epoch). cfg: epochs, batch, lr_grid,
    lr_mlp, lr_residual, weight_decay, patience, min_delta, seed. post_fit(model, folder) -> dict of extra status fields (written before
    'complete').
    Returns the status dict ('complete' | 'interrupted' | 'deadline'). registered_epochs: the recipe's cap (a different cfg['epochs'] is a
    bounded engineering fit)."""
    folder.mkdir(parents=True, exist_ok=True); st_path = folder / 'status.json'; ck_path = folder / 'latest.pt'; cap = int(cfg['epochs'])
    st = complete_status(folder, binding, cap)
    if st is not None: log(f'fit complete: {folder.name} is immutable; a complete fit is not re-entered'); return st
    dev = torch.device(device); model.to(dev)
    named = list(model.named_parameters()); grids = [p for n, p in named if n.startswith('phi.grids')]; res = [p for n, p in named if n in RESIDUAL_PARAMS]
    rest = [p for n, p in named if not n.startswith('phi.grids') and n not in RESIDUAL_PARAMS]; groups = [dict(params=grids, lr=cfg['lr_grid'], weight_decay=0.0), dict(params=rest, lr=cfg['lr_mlp'], weight_decay=cfg['weight_decay'])]
    if res: groups.append(dict(params=res, lr=cfg['lr_residual'], weight_decay=0.0))
    opt = torch.optim.AdamW(groups, eps=1e-8)
    state = dict(epoch=0, cursor=0, best=float('inf'), best_epoch=-1, bad=0, curves=[], batches=0, seconds=0.0, best_state=None, run_loss=[], trained=False, epochs_cap=cap)
    if ck_path.exists():
        ck = torch.load(ck_path, map_location='cpu', weights_only=False)
        if ck['binding'] != binding: raise ValueError('resume refused: checkpoint binding differs')
        if ck['state'].get('epochs_cap') != cap: raise ValueError(f"resume refused: the checkpoint was written under an epoch cap of {ck['state'].get('epochs_cap')} (this call: {cap})")
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); state = ck['state']; log(f"resumed: epoch {state['epoch']} cursor {state['cursor']} ({state['batches']} batches)")
    n = int(D['n_fit']); B = int(cfg['batch']); nb = (n + B - 1) // B; t_last = time.time(); t0 = time.time() - state['seconds']
    def save(): state['seconds'] = time.time() - t0; save_torch(ck_path, dict(model=model.state_dict(), opt=opt.state_dict(), state=state, binding=binding, written=now()))
    prox_of = lambda: D['prox'](model) if callable(D.get('prox')) else D.get('prox'); prox = prox_of()   # from the model's prior buffers (restored on resume)
    while not state.get('trained') and state['epoch'] < cfg['epochs']:
        e = state['epoch']
        if state['cursor'] == 0 and D.get('epoch_start') is not None:   # a fresh epoch: calibrate before its first batch (deterministic; repeated on resume)
            model.eval(); state['epoch_record'] = D['epoch_start'](model, dev, e); prox = prox_of()
        perm = np.random.default_rng([cfg['seed'], e]).permutation(n); model.train()
        for b in range(state['cursor'], nb):
            sl = perm[b * B:(b + 1) * B]; rng = np.random.default_rng([cfg['seed'], e, b]); loss, parts = D['batch_fn'](model, sl, rng, dev)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(grids + rest, 1.0)
            if res: torch.nn.utils.clip_grad_norm_(res, 1.0)
            opt.step(); prox_step(opt, model, prox)
            state['run_loss'].append(parts); state['cursor'] = b + 1; state['batches'] += 1
            if stop_after_batches is not None and state['batches'] >= stop_after_batches: save(); log(f'stopped after {state["batches"]} batches (bounded run; resumable)'); return dict(status='interrupted', batches=state['batches'])
            if deadline_unix is not None and time.time() > deadline_unix: save(); log(f'DEADLINE: stopped at a checkpoint after {state["batches"]} batches (resumable; not complete)'); return dict(status='deadline', batches=state['batches'])
            if time.time() - t_last > checkpoint_seconds: save(); t_last = time.time(); log(f'checkpoint epoch {e} cursor {b + 1}/{nb}')
        model.eval(); sc = float(D['stop_fn'](model, dev)); rl = state['run_loss']
        tr = dict(obs=float(np.mean([p['obs'] for p in rl])) if rl else None, pen=float(np.mean([p.get('pen', 0.0) for p in rl])) if rl else None, nbr=float(np.mean([p['nbr'] for p in rl if 'nbr' in p])) if any('nbr' in p for p in rl) else None)
        improved = sc < state['best'] - cfg['min_delta']
        if improved: state['best'], state['best_epoch'], state['bad'] = sc, e, 0; state['best_state'] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else: state['bad'] += 1
        state['curves'].append(dict(epoch=e, train=tr, stop=sc, best=state['best'], bad=state['bad'], seconds=time.time() - t0, **({'epoch_record': state['epoch_record']} if state.get('epoch_record') is not None else {})))
        state['epoch'] = e + 1; state['cursor'] = 0; state['run_loss'] = []
        log(f"epoch {e} train {tr['obs']:.5f}" + ('' if tr['nbr'] is None else f" nbr {tr['nbr']:.5f}") + f" pen {tr['pen']:.6f} stop {sc:.5f} (best {state['best']:.5f} @ {state['best_epoch']}, bad {state['bad']})")
        if state['bad'] >= cfg['patience']: state['trained'] = True
        save()
    state['trained'] = True; save()
    stopped = 'patience' if state['bad'] >= cfg['patience'] else 'cap'
    model.load_state_dict(state['best_state']); model.eval(); extra = {}
    if post_fit is not None: extra = post_fit(model, folder) or {}
    bounded = bool(registered_epochs is not None and cap != int(registered_epochs))
    save_torch(folder / 'field_model.pt', dict(model=state['best_state'], binding=binding, cfg=cfg, epochs_cap=cap, bounded=bounded, best_epoch=state['best_epoch'], best_stop=state['best'], written=now()))
    note = ('capped (not converged)' if stopped == 'cap' else 'stopped by patience on the stop rows') + (f'; BOUNDED engineering fit (epoch cap {cap}, registered {int(registered_epochs)}): refused in production' if bounded else '')
    st = dict(status='complete', binding=binding, stopped_by=stopped, best_epoch=state['best_epoch'], epochs_run=state['epoch'], epochs_cap=cap, bounded=bounded, best_stop=state['best'], batches=state['batches'], seconds=time.time() - t0,
              written=now(), field_model_sha256=sha_file(folder / 'field_model.pt'), note=note, **extra)
    save_json(folder / 'curves.json', state['curves']); save_json(st_path, st); log(f"fit complete: best epoch {state['best_epoch']} ({stopped})"); return st
