"""Checkpointed, exactly resumable fitting for the joint arm: arm A's loop (biel_field_sc.fitting.fit) with ONE addition, an optimiser
group for the adapter's parameters (names starting with 'adapter.' or 'decoders.') with its own learning rate, weight decay and gradient
clipping. A model without such parameters takes exactly arm A's path (same groups, same clipping, same calls in the same order: tested
bitwise), so arms B, C_b and C_f may use either loop. Everything else is arm A's: per-epoch calibration hook, proximal prior step, patience /
min-delta stop rule, best-state retention, post-fit step before completion, immutable completion, binding and epoch-cap refusals, deadline
stop at a checkpoint. The curves additionally carry the epoch's reconstruction fractions when the batch function reports them, and the status binds the curves (sha256)."""
import time
import numpy as np, torch
from biel_field_sc.fitting import prox_step, complete_status, RESIDUAL_PARAMS
from biel_field_sc.common import save_torch, save_json, load_json, sha_file, now

ADAPTER_PREFIXES = ('adapter.', 'decoders.')


def fit(model, D, cfg, folder, device, log, binding, checkpoint_seconds=300, stop_after_batches=None, deadline_unix=None, post_fit=None, registered_epochs=None):
    folder.mkdir(parents=True, exist_ok=True); st_path = folder / 'status.json'; ck_path = folder / 'latest.pt'; cap = int(cfg['epochs'])
    st = complete_status(folder, binding, cap)
    if st is not None: log(f'fit complete: {folder.name} is immutable; a complete fit is not re-entered'); return st
    dev = torch.device(device); model.to(dev)
    named = list(model.named_parameters()); ad = [p for n, p in named if n.startswith(ADAPTER_PREFIXES)]
    grids = [p for n, p in named if n.startswith('phi.grids')]; res = [p for n, p in named if n in RESIDUAL_PARAMS]
    rest = [p for n, p in named if not n.startswith('phi.grids') and n not in RESIDUAL_PARAMS and not n.startswith(ADAPTER_PREFIXES)]
    groups = [dict(params=grids, lr=cfg['lr_grid'], weight_decay=0.0), dict(params=rest, lr=cfg['lr_mlp'], weight_decay=cfg['weight_decay'])]
    if res: groups.append(dict(params=res, lr=cfg['lr_residual'], weight_decay=0.0))
    if ad: groups.append(dict(params=ad, lr=cfg['lr_adapter'], weight_decay=cfg['weight_decay_adapter']))
    opt = torch.optim.AdamW(groups, eps=1e-8)
    state = dict(epoch=0, cursor=0, best=float('inf'), best_epoch=-1, bad=0, curves=[], batches=0, seconds=0.0, best_state=None, run_loss=[], trained=False, epochs_cap=cap)
    if ck_path.exists():
        ck = torch.load(ck_path, map_location='cpu', weights_only=False)
        if ck['binding'] != binding: raise ValueError('resume refused: checkpoint binding differs')
        if ck['state'].get('epochs_cap') != cap: raise ValueError(f"resume refused: the checkpoint was written under an epoch cap of {ck['state'].get('epochs_cap')} (this call: {cap})")
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); state = ck['state']; log(f"resumed: epoch {state['epoch']} cursor {state['cursor']} ({state['batches']} batches)")
    n = int(D['n_fit']); B = int(cfg['batch']); nb = (n + B - 1) // B; t_last = time.time(); t0 = time.time() - state['seconds']
    def save(): state['seconds'] = time.time() - t0; save_torch(ck_path, dict(model=model.state_dict(), opt=opt.state_dict(), state=state, binding=binding, written=now()))
    prox_of = lambda: D['prox'](model) if callable(D.get('prox')) else D.get('prox'); prox = prox_of()
    while not state.get('trained') and state['epoch'] < cfg['epochs']:
        e = state['epoch']
        if state['cursor'] == 0 and D.get('epoch_start') is not None:
            model.eval(); state['epoch_record'] = D['epoch_start'](model, dev, e); prox = prox_of()
        perm = np.random.default_rng([cfg['seed'], e]).permutation(n); model.train()
        for b in range(state['cursor'], nb):
            sl = perm[b * B:(b + 1) * B]; rng = np.random.default_rng([cfg['seed'], e, b]); loss, parts = D['batch_fn'](model, sl, rng, dev)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(grids + rest, 1.0)
            if res: torch.nn.utils.clip_grad_norm_(res, 1.0)
            if ad: torch.nn.utils.clip_grad_norm_(ad, float(cfg.get('clip_adapter', 1.0)))
            opt.step(); prox_step(opt, model, prox)
            state['run_loss'].append(parts); state['cursor'] = b + 1; state['batches'] += 1
            if stop_after_batches is not None and state['batches'] >= stop_after_batches: save(); log(f'stopped after {state["batches"]} batches (bounded run; resumable)'); return dict(status='interrupted', batches=state['batches'])
            if deadline_unix is not None and time.time() > deadline_unix: save(); log(f'DEADLINE: stopped at a checkpoint after {state["batches"]} batches (resumable; not complete)'); return dict(status='deadline', batches=state['batches'])
            if time.time() - t_last > checkpoint_seconds: save(); t_last = time.time(); log(f'checkpoint epoch {e} cursor {b + 1}/{nb}')
        model.eval(); sc = float(D['stop_fn'](model, dev)); rl = state['run_loss']
        tr = dict(obs=float(np.mean([p['obs'] for p in rl])) if rl else None, pen=float(np.mean([p.get('pen', 0.0) for p in rl])) if rl else None, nbr=float(np.mean([p['nbr'] for p in rl if 'nbr' in p])) if any('nbr' in p for p in rl) else None)
        for key in ('pair', 'rec'):
            if any(key in p for p in rl): tr[key] = float(np.mean([p[key] for p in rl if key in p]))
        improved = sc < state['best'] - cfg['min_delta']
        if improved: state['best'], state['best_epoch'], state['bad'] = sc, e, 0; state['best_state'] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else: state['bad'] += 1
        extra = {'stop_parts': D['stop_parts'](model, dev)} if D.get('stop_parts') is not None else {}
        state['curves'].append(dict(epoch=e, train=tr, stop=sc, best=state['best'], bad=state['bad'], seconds=time.time() - t0, **extra, **({'epoch_record': state['epoch_record']} if state.get('epoch_record') is not None else {})))
        state['epoch'] = e + 1; state['cursor'] = 0; state['run_loss'] = []
        log(f"epoch {e} train {tr['obs']:.5f}" + ('' if tr['nbr'] is None else f" nbr {tr['nbr']:.5f}") + ('' if 'pair' not in tr else f" pair {tr['pair']:.5f}") + ('' if 'rec' not in tr else f" rec {tr['rec']:.4f}")
            + f" pen {tr['pen']:.6f} stop {sc:.5f} (best {state['best']:.5f} @ {state['best_epoch']}, bad {state['bad']})")
        if state['bad'] >= cfg['patience']: state['trained'] = True
        save()
    state['trained'] = True; save()
    stopped = 'patience' if state['bad'] >= cfg['patience'] else 'cap'
    model.load_state_dict(state['best_state']); model.eval(); extra = {}
    if post_fit is not None: extra = post_fit(model, folder) or {}
    bounded = bool(registered_epochs is not None and cap != int(registered_epochs))
    save_torch(folder / 'field_model.pt', dict(model=state['best_state'], binding=binding, cfg=cfg, epochs_cap=cap, bounded=bounded, best_epoch=state['best_epoch'], best_stop=state['best'], written=now()))
    note = ('capped (not converged)' if stopped == 'cap' else 'stopped by patience on the stop rows') + (f'; BOUNDED engineering fit (epoch cap {cap}, registered {int(registered_epochs)}): refused in production' if bounded else '')
    save_json(folder / 'curves.json', state['curves'])
    st = dict(status='complete', binding=binding, stopped_by=stopped, best_epoch=state['best_epoch'], epochs_run=state['epoch'], epochs_cap=cap, bounded=bounded, best_stop=state['best'], batches=state['batches'], seconds=time.time() - t0,
              written=now(), field_model_sha256=sha_file(folder / 'field_model.pt'), curves_sha256=sha_file(folder / 'curves.json'), note=note, **extra)
    save_json(st_path, st); log(f"fit complete: best epoch {state['best_epoch']} ({stopped})"); return st
