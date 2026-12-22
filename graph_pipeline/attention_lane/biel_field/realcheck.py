"""Bounded real-row checks on authorized training / validation rows of the frozen bundle (certify stage, GPU): forbidden-split and
hash-mismatch refusal, one forward / backward / export / reload pass on four training batches with finite state, frozen weights
unchanged, in-process reproducibility, location-independence of the image route; and the exact interrupted-versus-uninterrupted
continuation on 96 train / 33 validation rows (partial final validation batch, next epoch). Row ids are persisted; zero outer-test reads."""
import shutil, time
from pathlib import Path
import numpy as np, torch
from .common import save_json, sha_array, now, mem
from . import frozen as FZ
from .contract import ForbiddenSplitRead
from .model import field_losses, weighted_total
from .train import RealData, resolve_cfg, build_model, step_batch, batch_gen, fit, sample_masks


def real_row_check(a, cert, log):
    device = torch.device(a.device); cfg = resolve_cfg(a); rec = dict(started=now(), variant=a.variant, device=torch.cuda.get_device_name() if device.type == 'cuda' else 'cpu'); t0 = time.time()
    data = RealData(device, log, workers=2, depth=4, batch=cfg['batch'])
    try:
        c = data.contract; rec['refusals'] = {}
        for name, rows in (('test', np.flatnonzero(c.split == 'test')[:4]), ('excluded', np.flatnonzero(c.split == 'excluded')[:4])):
            try: c.guard(rows, 'certify_forbidden'); rec['refusals'][name] = 'NOT REFUSED'
            except ForbiddenSplitRead as exc: rec['refusals'][name] = f'refused: {exc}'
        from . import common as CM
        keep = CM.CKPT_SHA; FZ._CACHE.pop('seal', None); FZ.CKPT_SHA = '0' * 64
        try: FZ.seal(); rec['refusals']['checkpoint_hash'] = 'NOT REFUSED'
        except ValueError as exc: rec['refusals']['checkpoint_hash'] = f'refused: {exc}'
        finally: FZ.CKPT_SHA = keep; FZ._CACHE.pop('seal', None); FZ.seal()
        rng0 = np.random.default_rng(cfg['seed']); order = rng0.permutation(data.tr); B = cfg['batch']; lst = [np.sort(order[s:s + B]) for s in range(0, 4 * B, B)]
        batches = [{k: np.array(v, copy=True) for k, v in bn.items()} for bn in data.batches(lst, 'certify_real_rows')]
        rec['rows'] = dict(count=int(sum(len(b['rows']) for b in batches)), ids=np.concatenate([b['rows'] for b in batches]).tolist(), split='train', sha256=sha_array(np.concatenate([b['rows'] for b in batches])))

        def run_pass(seed_offset=0):
            torch.manual_seed(cfg['seed'] + seed_offset); model = build_model(cfg, data, device); opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay']); rng = np.random.default_rng(cfg['seed'])
            losses = []; grads_finite = True
            for k, bn in enumerate(batches):
                L, D, n = step_batch(model, data, bn, device, cfg, rng, batch_gen(cfg['seed'], 0, k, False), True); total = weighted_total(L, cfg); opt.zero_grad(); total.backward()
                grads_finite &= all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
                losses.append({k_: float(v) for k_, v in L.items()} | {'total': float(total)} | {f'diag_{k_}': v for k_, v in D.items()})
            return model, losses, grads_finite
        model, losses, grads_finite = run_pass(); rec['losses'] = losses; rec['grads_finite'] = bool(grads_finite); rec['losses_finite'] = bool(all(np.isfinite(list(l.values())).all() for l in losses))
        rec['state_finite'] = bool(all(torch.isfinite(v).all().item() for v in model.state_dict().values() if v.is_floating_point())); rec['frozen_unchanged'] = bool(data.frozen.unchanged())
        model2, losses2, _ = run_pass(); rec['reproducible_in_process'] = bool(all(l1 == l2 for l1, l2 in zip(losses, losses2)))
        # export / reload / exact forward equality; image route independent of coordinates
        path = cert / 'real_rows_model.pt'; torch.save(dict(state=model.state_dict(), cfg=cfg), path); fresh = build_model(cfg, data, device); fresh.load_state_dict(torch.load(path, map_location='cpu', weights_only=False)['state'])
        model.eval(); fresh.eval(); b = data.to_device(batches[0], device); fo = data.frozen_forward(b)
        with torch.no_grad(): o1, o2 = model(fo, b), fresh(fo, b)
        rec['reload_exact'] = bool(torch.equal(o1['scene'], o2['scene']) and torch.equal(o1['local'], o2['local']))
        ex = data.extras(batches[0]['rows']); x = torch.from_numpy(ex['coords']).to(device); x_ok = torch.from_numpy(ex['coords_ok']).to(device); w = torch.from_numpy(ex['weight']).to(device); perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(1)).to(device)
        with torch.no_grad():
            L1, _ = field_losses(model, fo, o1, b, x, x_ok, w, batch_gen(1, 0, 0, True), cfg, data.m3); L2, _ = field_losses(model, fo, model(fo, b), b, x[perm], x_ok, w, batch_gen(1, 0, 0, True), cfg, data.m3)
        rec['image_route_ignores_coordinates'] = bool(all(float(L1[k]) == float(L2[k]) for k in L1 if not k.startswith('geo')) and float(L1['geo_nll']) != float(L2['geo_nll']))
        # correction 1 (Codex review): a withheld position must not re-enter through the adapter. Through the REAL frozen interface: frozen outputs
        # under the position mask are held fixed; the positions of the withheld cells in the batch given to the field are perturbed.
        rng_m = np.random.default_rng(5); mc0, mp0, mg0, _ = sample_masks(b, 0.3, [0.0, 1.0, 0.0, 0.0], rng_m); fo_m = data.frozen_forward(b, mc0, mp0, mg0)
        pert = dict(b); G = data.frozen.grid; perm = torch.from_numpy(np.random.default_rng(6).permutation(G * G)).to(device); ci = b['cell_index'].clone(); ci[mp0] = perm[b['cell_index']][mp0]
        pert['cell_index'] = ci; pert['pos'] = torch.stack([ci // G, ci % G], -1).float() / (G - 1)
        with torch.no_grad(): om, omp = model(fo_m, b, mp0), model(fo_m, pert, mp0)
        rec['withheld_positions_do_not_reenter'] = bool(torch.equal(om['scene'], omp['scene']) and torch.equal(om['local'], omp['local']))
        vis = ~mp0 & b['e_cell']; pert2 = dict(b); ci2 = b['cell_index'].clone(); ci2[vis] = perm[b['cell_index']][vis]; pert2['cell_index'] = ci2; pert2['pos'] = torch.stack([ci2 // G, ci2 % G], -1).float() / (G - 1)
        with torch.no_grad(): ov = model(fo_m, pert2, mp0)
        rec['visible_positions_still_matter'] = bool(not torch.equal(om['scene'], ov['scene']))
        # correction 3: comparator loss scale cannot touch the image update (disjoint groups, per-group clipping)
        from .train import make_optimizer, clip_groups
        def one_step(scale):
            torch.manual_seed(cfg['seed']); m_ = build_model(cfg, data, device); opt_, groups_ = make_optimizer(m_, cfg); c_ = dict(cfg, loss_weights=dict(cfg['loss_weights'], comparator_single=scale, comparator_uncond=scale))
            L_, _, _ = step_batch(m_, data, batches[0], device, c_, np.random.default_rng(cfg['seed']), batch_gen(cfg['seed'], 0, 0, False), True); opt_.zero_grad(); weighted_total(L_, c_).backward(); clip_groups(groups_, 1.0); opt_.step()
            return {n_: p_.detach().clone() for n_, p_ in m_.named_parameters()}
        s1, s2 = one_step(1.0), one_step(1000.0)
        rec['image_update_invariant_to_comparator_scale'] = bool(all(torch.equal(s1[n_], s2[n_]) for n_ in s1 if not n_.startswith('geo_')) and any(not torch.equal(s1[n_], s2[n_]) for n_ in s1 if n_.startswith('geo_single')))
        # R2-3: the density refit sees the clean inference codes (no masks) and clips each head on its own; one head's loss scale cannot move another head
        from .train import refit_codes
        zr = refit_codes(model, data, b); model.eval()
        with torch.no_grad(): zi = model(data.frozen_forward(b), b)['scene']
        rec['refit_codes_equal_inference_codes'] = bool(torch.equal(zr, zi))
        def refit_step(scale):
            torch.manual_seed(cfg['seed']); m_ = build_model(cfg, data, device); g_ = {n_: ps for n_, ps in m_.parameter_groups().items() if n_ != 'image'}; ro = torch.optim.AdamW([dict(params=ps, name=n_) for n_, ps in g_.items()], lr=cfg['lr'], weight_decay=cfg['weight_decay'])
            z_ = refit_codes(m_, data, b); ex_ = data.extras(batches[0]['rows']); x_ = torch.from_numpy(ex_['coords']).to(device); w_ = torch.from_numpy(ex_['weight']).to(device); wn = w_ / w_.sum()
            loss = -(wn * m_.geo.log_prob(z_, x_)).sum() / m_.d_z - (wn * m_.geo_single.log_prob(z_, x_)).sum() / m_.d_z - scale * (wn * m_.geo_uncond.log_prob(z_, x_)).sum() / m_.d_z; ro.zero_grad(); loss.backward(); clip_groups(g_, 1.0); ro.step()
            return {n_: p_.detach().clone() for n_, p_ in m_.named_parameters()}
        r1_, r2_ = refit_step(1.0), refit_step(1000.0)
        rec['refit_heads_independent'] = bool(all(torch.equal(r1_[n_], r2_[n_]) for n_ in r1_ if not n_.startswith('geo_uncond')) and any(not torch.equal(r1_[n_], r2_[n_]) for n_ in r1_ if n_.startswith('geo_uncond')))
        rec['peak_card_gb'] = torch.cuda.max_memory_allocated() / 1e9 if device.type == 'cuda' else None; rec['rss'] = mem(); rec['seconds'] = time.time() - t0
    finally: data.close()
    rec['read_ledger'] = data.contract.ledger_record(); rec['outer_test_rows_read'] = 0
    checks = ('losses_finite', 'grads_finite', 'state_finite', 'frozen_unchanged', 'reproducible_in_process', 'reload_exact', 'image_route_ignores_coordinates', 'withheld_positions_do_not_reenter', 'visible_positions_still_matter', 'image_update_invariant_to_comparator_scale', 'refit_codes_equal_inference_codes', 'refit_heads_independent')
    rec['status'] = 'pass' if all(rec.get(k) for k in checks) and all(v.startswith('refused') for v in rec['refusals'].values()) else 'fail'
    save_json(cert / 'real_rows.json', rec); log(f"real-row check {rec['status']}: " + ', '.join(f'{k}={rec.get(k)}' for k in checks)); return rec


def _exact(a, b, where='state'):
    if torch.is_tensor(a):
        if not torch.is_tensor(b) or not torch.equal(a, b): raise AssertionError('tensor mismatch: ' + where)
    elif isinstance(a, np.ndarray):
        if not np.array_equal(a, b): raise AssertionError('array mismatch: ' + where)
    elif isinstance(a, dict):
        if a.keys() != b.keys(): raise AssertionError('key mismatch: ' + where)
        for k in a: _exact(a[k], b[k], where + '.' + str(k))
    elif isinstance(a, (list, tuple)):
        if len(a) != len(b): raise AssertionError('length mismatch: ' + where)
        for i, (x, y) in enumerate(zip(a, b)): _exact(x, y, where + '.' + str(i))
    elif a != b: raise AssertionError(f'value mismatch: {where} ({a} vs {b})')


COMPARED = ('binding', 'model', 'optimizer', 'numpy_rng', 'val_rng', 'torch_rng', 'cuda_rng', 'best_state', 'best_loss', 'best_epoch', 'bad', 'reference', 'order', 'cursor', 'phase', 'epoch', 'batches', 'rows_seen', 'k', 'totals', 'diag', 'n')


def resume_check(a, cert, log):
    device = torch.device(a.device); cfg = resolve_cfg(a); cfg['epochs'] = 3; rec = dict(started=now()); t0 = time.time(); folder = cert / 'resume'
    if folder.exists(): shutil.rmtree(folder)
    data = RealData(device, log, workers=2, depth=4, batch=cfg['batch']); data.tr, data.va = data.tr[:96], data.va[:33]
    try:
        assert fit(data, cfg, folder / 'whole', device, 300, stop_after_batches=9, log=log) is None
        assert fit(data, cfg, folder / 'resumed', device, 300, stop_after_batches=4, log=log) is None
        first = torch.load(folder / 'resumed/latest.pt', map_location='cpu', weights_only=False); rec['interrupted_at'] = dict(epoch=first['epoch'], phase=first['phase'], cursor=first['cursor']); assert first['phase'] == 'val' and first['cursor'] == 32; del first
        assert fit(data, cfg, folder / 'resumed', device, 300, stop_after_batches=5, log=log) is None
        A = torch.load(folder / 'whole/latest.pt', map_location='cpu', weights_only=False); Bk = torch.load(folder / 'resumed/latest.pt', map_location='cpu', weights_only=False)
        for f in COMPARED: _exact(A[f], Bk[f], f)
        _exact([{k: r[k] for k in ('epoch', 'train', 'val')} for r in A['curves']], [{k: r[k] for k in ('epoch', 'train', 'val')} for r in Bk['curves']], 'curves')
        rec['compared_fields'] = COMPARED; rec['final_state'] = dict(epoch=A['epoch'], phase=A['phase'], cursor=A['cursor'], batches=A['batches'])
        try: fit(data, dict(cfg, lr=cfg['lr'] * 2), folder / 'resumed', device, 300, stop_after_batches=1, log=log); rec['binding_refusal'] = 'NOT REFUSED'
        except SystemExit as exc: rec['binding_refusal'] = f'refused: {exc}'
        rec['status'] = 'pass' if rec['binding_refusal'].startswith('refused') else 'fail'
    except AssertionError as exc: rec['status'] = 'fail'; rec['error'] = repr(exc)
    finally: data.close()
    rec.update(train_rows=96, val_rows=33, interruption='validation cursor 32/33; resume through the one-row partial batch and the next epoch', read_ledger=data.contract.ledger_record(), seconds=time.time() - t0)
    save_json(cert / 'resume.json', rec); log(f"resume check {rec['status']}"); return rec
