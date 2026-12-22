"""Checkpointed training of recipe v3 (registration Addendum 12) on the development rows or the full bundle.

One fit per process; resumes exactly from the last checkpoint (minibatch cursor, optimiser, every random state, validation
accumulators, stop-rule state). Stop rule v2: validation under the same masks and the same loss-internal samples every epoch, the
lowest-loss checkpoint kept, stop after `patience` epochs without a `min_delta` improvement. The binding (recipe, configuration, data
identity, rows, code, runtime) must match to resume. SIGTERM / SIGINT / SIGUSR1 checkpoint at the next batch boundary and exit 75.
The outer test is never read."""
import argparse, fcntl, hashlib, json, os, resource, signal, sys, time
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).parent; sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import model as M
import train as TR
import data3 as D3
from model3 import PlaceEncoder3, losses3, RECIPE

CFG = dict(recipe=RECIPE, d=64, d_content=64, layers=2, heads=4, n_slots=4, d_dec=256, lr=1e-3, weight_decay=0.01, batch=32, epochs=200, patience=8, min_delta=1e-3,
           mask_rate=0.3, scheme_probs=[1 / 3, 1 / 3, 1 / 3, 0.0], use_ranges=True, range_centres=[2.0, 30.0], use_attention=True, loss_weights={}, seed=20260930,
           preserve_cells=2048, local_content_cells=4096, scene_queries=64, stop_rule='v2')


def wjson(path, obj): Path(path).write_text(json.dumps(obj, indent=1, default=str))
def digest(obj): return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()
def code_hashes(): return {str(p.relative_to(HERE.parent)): D3.sha_file(p) for p in sorted(list(HERE.glob('*.py')) + [HERE.parent / 'model.py', HERE.parent / 'train.py', HERE.parent / 'dataset.py'])}
def mem(): s = Path('/proc/self/status').read_text(); g = lambda k: int(next(l.split()[1] for l in s.splitlines() if l.startswith(k))) / 1e6; return f'rss {g("VmRSS:"):.1f} GB anon {g("RssAnon:"):.1f} GB'


def build_model(vocab_size, cfg, device):
    return PlaceEncoder3(vocab_size, d=cfg['d'], d_content=cfg['d_content'], n_layers=cfg['layers'], n_heads=cfg['heads'], n_slots=cfg['n_slots'], d_dec=cfg['d_dec'],
                         use_ranges=cfg['use_ranges'], range_centres=tuple(cfg['range_centres'])).to(device)


def batch_gen(seed, epoch, k, validation):
    """Loss-internal sampling: fixed per validation batch across epochs (stop rule v2); per (epoch, batch) in training."""
    g = torch.Generator(); g.manual_seed(int(seed) * 1000003 + (7919 if validation else 0) + (0 if validation else int(epoch) * 100003) + int(k)); return g


def checkpoint(path, state, model, opt, rng, vrng):
    state.update(model=model.state_dict(), optimizer=opt.state_dict(), torch_rng=torch.get_rng_state(), numpy_rng=rng.bit_generator.state, val_rng=vrng.bit_generator.state,
                 cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() and next(model.parameters()).is_cuda else [])
    tmp = Path(str(path) + '.tmp')
    with tmp.open('wb') as f: torch.save(state, f); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def fit3(T, tr, va, cfg, out, identity, device, workers=6, depth=8, checkpoint_seconds=300, stop_after_batches=None, val_limit=None, log=print):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); tr, va = np.asarray(tr), np.asarray(va)
    if not len(tr) or not len(va) or np.intersect1d(tr, va).size: raise ValueError('empty or overlapping train / validation rows')
    if val_limit: va = va[np.sort(np.random.default_rng(cfg['seed']).choice(len(va), min(val_limit, len(va)), replace=False))]
    binding = digest(dict(cfg=cfg, identity=identity, tr=D3.sha_array(tr), va=D3.sha_array(va), code=code_hashes(), torch=torch.__version__, numpy=np.__version__, grid=M.GRID))
    with (out / 'worker.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _fit(T, tr, va, cfg, out, identity, binding, device, workers, depth, checkpoint_seconds, stop_after_batches, log)


def _vocab(T, tr, out, binding, workers, log):
    vp = out / 'vocab_atoms.npy'; vb = out / 'vocab_binding.txt'; key = D3.sha_array(tr) + '|' + json.dumps(D3.sha_array(np.asarray(T['global_index'])))
    if vp.exists() and vb.exists() and vb.read_text() == key: return TR.VocabMap(np.load(vp)[None, :], np.ones(1, bool))
    import multiprocessing as mp
    t0 = time.time(); D3._G['T'] = T
    if workers > 0:
        with mp.get_context('fork').Pool(workers) as pool: vocab = D3.fit_vocab(T, tr, pool=pool)
    else: vocab = D3.fit_vocab(T, tr)
    np.save(vp, vocab.atoms); vb.write_text(key); log(f'vocabulary {vocab.size - 1} atoms from {len(tr)} training rows ({time.time() - t0:.0f} s)'); return vocab


def _fit(T, tr, va, cfg, out, identity, binding, device, workers, depth, checkpoint_seconds, stop_after_batches, log):
    torch.manual_seed(cfg['seed']); rng = np.random.default_rng(cfg['seed']); vrng = np.random.default_rng(cfg['seed'] + 7919)
    vocab = _vocab(T, tr, out, binding, workers, log); model = build_model(vocab.size - 1, cfg, device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay']); probs = np.array(cfg['scheme_probs']); probs = probs / probs.sum()
    ckpt = out / 'latest.pt'
    state = dict(binding=binding, epoch=0, phase='train', order=None, cursor=0, k=0, totals={}, n=0, curves=[], best_loss=float('inf'), best_state=None, best_epoch=-1,
                 reference=float('inf'), bad=0, batches=0, done=False, stopped_by='cap', seconds=0.0, rows_seen=0)
    if ckpt.exists():
        state = torch.load(ckpt, map_location='cpu', weights_only=False)
        if state['binding'] != binding: raise SystemExit('RESUME REFUSED: checkpoint binding differs (data, configuration, rows, code or runtime)')
        model.load_state_dict(state['model']); opt.load_state_dict(state['optimizer']); torch.set_rng_state(state['torch_rng'])
        rng.bit_generator.state = state['numpy_rng']; vrng.bit_generator.state = state['val_rng']
        if device.type == 'cuda' and state['cuda_rng']: torch.cuda.set_rng_state_all(state['cuda_rng'])
        log(f"resumed: epoch {state['epoch']} phase {state['phase']} cursor {state['cursor']} ({state['batches']} batches so far)")
    wjson(out / 'binding.json', dict(binding=binding, cfg=cfg, identity=identity, recipe=RECIPE, registration='v2/place_representation_experiment2_registration_20260930.md Addendum 12',
                   train_rows=int(len(tr)), val_rows=int(len(va)), vocab_size=int(vocab.size - 1), params=int(sum(p.numel() for p in model.parameters())),
                   content_params=int(sum(p.numel() for p in model.content_parameters())), device=str(device), code=code_hashes()))
    log(f'model: {sum(p.numel() for p in model.parameters()):,} parameters ({sum(p.numel() for p in model.content_parameters()):,} content pathway); {mem()}')
    pf = D3.Prefetcher(T, vocab, workers=workers, depth=depth); stop_flag = [False]; handlers = {s: signal.signal(s, lambda *_: stop_flag.__setitem__(0, True)) for s in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1)}
    last = time.monotonic(); start_batches = state['batches']; t_phase = time.monotonic()
    try:
        while state['epoch'] < cfg['epochs'] and not state['done']:
            training = state['phase'] == 'train'; model.train(training)
            if state['order'] is None:
                state['order'] = rng.permutation(tr) if training else va.copy(); state['k'] = 0
                if not training: vrng = np.random.default_rng(cfg['seed'] + 7919)
            order = state['order']; B = cfg['batch']
            for bn in pf.batches([np.sort(order[s:s + B]) for s in range(state['cursor'], len(order), B)]):
                b = D3.to_device(bn, device); b['use_attention'] = cfg['use_attention']
                mc, mp_, mg, _ = TR.sample_masks(b, cfg['mask_rate'], probs, rng if training else vrng); gen = batch_gen(cfg['seed'], state['epoch'], state['k'], not training)
                with torch.set_grad_enabled(training):
                    outp = model(b, mc, mp_, mg); L = losses3(model, outp, b, mc, mp_, mg, gen, cfg['preserve_cells'], cfg['local_content_cells'], cfg['scene_queries'])
                    total = sum(cfg['loss_weights'].get(k, 1.0) * v for k, v in L.items())
                    if not torch.isfinite(total): raise ValueError(f"non-finite loss at epoch {state['epoch']} batch {state['k']}; last valid checkpoint retained")
                    if training: opt.zero_grad(); total.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
                n = len(bn['rows'])
                for k_, v in dict(L, total=total).items(): state['totals'][k_] = state['totals'].get(k_, 0.0) + float(v.detach()) * n
                state['n'] += n; state['cursor'] += n; state['k'] += 1; state['batches'] += 1; state['rows_seen'] += n if training else 0
                stop = stop_flag[0] or (stop_after_batches is not None and state['batches'] - start_batches >= stop_after_batches)
                if stop or time.monotonic() - last >= checkpoint_seconds:
                    state['seconds'] += time.monotonic() - t_phase; t_phase = time.monotonic(); checkpoint(ckpt, state, model, opt, rng, vrng); last = time.monotonic()
                    peak = torch.cuda.max_memory_allocated() / 1e9 if device.type == 'cuda' else 0.0
                    log(f"checkpoint epoch {state['epoch']} {state['phase']} cursor {state['cursor']}/{len(order)} ({state['batches']} batches; peak card {peak:.2f} GB; {mem()})")
                    if stop:
                        wjson(out / 'status.json', dict(status='checkpointed', epoch=state['epoch'], phase=state['phase'], cursor=state['cursor'], batches=state['batches'], binding=binding))
                        return None
            scores = {k_: v / max(state['n'], 1) for k_, v in state['totals'].items()}; state.update(order=None, cursor=0, totals={}, n=0)
            if training: state.update(train_scores=scores, phase='val')
            else:
                ep = state['epoch']; val = scores['total']; state['seconds'] += time.monotonic() - t_phase; t_phase = time.monotonic()
                state['curves'].append(dict(epoch=ep, train=state['train_scores'], val=scores, seconds=state['seconds'], peak_card_gb=torch.cuda.max_memory_allocated() / 1e9 if device.type == 'cuda' else None))
                if val < state['best_loss']: state.update(best_loss=val, best_state={k_: v.detach().cpu().clone() for k_, v in model.state_dict().items()}, best_epoch=ep)
                if val < state['reference'] - cfg['min_delta']: state.update(reference=val, bad=0)
                else: state['bad'] += 1
                log(f"epoch {ep} train {state['train_scores']['total']:.4f} val {val:.4f} (best {state['best_loss']:.4f} @ {state['best_epoch']}, bad {state['bad']}; {state['seconds'] / 60:.1f} min) " + ' '.join(f'{k_}={v:.3f}' for k_, v in scores.items() if k_ != 'total'))
                state.update(epoch=ep + 1, phase='train')
                if state['bad'] >= cfg['patience']: state.update(done=True, stopped_by='patience')
                checkpoint(ckpt, state, model, opt, rng, vrng); last = time.monotonic(); wjson(out / 'curves.json', state['curves'])
        state['done'] = True; checkpoint(ckpt, state, model, opt, rng, vrng)
        model.load_state_dict(state['best_state']); model.eval()
        tmp = out / 'full_model.pt.tmp'; torch.save(dict(state=model.state_dict(), vocab_atoms=vocab.atoms, cfg=cfg, recipe=RECIPE, binding=binding, grid=M.GRID, identity=identity), tmp); os.replace(tmp, out / 'full_model.pt')
        wjson(out / 'status.json', dict(status='fit_complete', recipe=RECIPE, best_epoch=state['best_epoch'], best_val=state['best_loss'], epochs_run=state['epoch'], stopped_by=state['stopped_by'], seconds=state['seconds'],
                       peak_card_gb=torch.cuda.max_memory_allocated() / 1e9 if device.type == 'cuda' else None, empirical_validation='not_run', human_validation='not_run', binding=binding))
        log(f"fit complete: best epoch {state['best_epoch']} val {state['best_loss']:.4f}, {state['epoch']} epochs, stopped by {state['stopped_by']}")
        return model, vocab, state
    finally:
        pf.close()
        for s, h in handlers.items(): signal.signal(s, h)


def timing(T, tr, va, cfg, out, identity, device, workers, depth, n_batches, log):
    """Production-scale speed probe (no checkpoint, no fit): `n_batches` training batches with backward and `n_batches` validation batches
    through the prefetching loader, after 20 warm-up batches; rows per second, peak card memory, projected minutes per pass."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True); vocab = _vocab(T, tr, out, None, workers, log); model = build_model(vocab.size - 1, cfg, device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay']); rng = np.random.default_rng(cfg['seed']); probs = np.array(cfg['scheme_probs']) / sum(cfg['scheme_probs'])
    pf = D3.Prefetcher(T, vocab, workers=workers, depth=depth); res = {}
    try:
        for phase, rows in (('train', rng.permutation(tr)), ('validation', va)):
            model.train(phase == 'train'); B = cfg['batch']; lst = [np.sort(rows[s:s + B]) for s in range(0, min(len(rows), (n_batches + 20) * B), B)]; t0 = None; n = 0
            for k, bn in enumerate(pf.batches(lst)):
                if k == 20:
                    if device.type == 'cuda': torch.cuda.synchronize()
                    t0 = time.monotonic()
                b = D3.to_device(bn, device); b['use_attention'] = True; mc, mp_, mg, _ = TR.sample_masks(b, cfg['mask_rate'], probs, rng)
                with torch.set_grad_enabled(phase == 'train'):
                    L = losses3(model, model(b, mc, mp_, mg), b, mc, mp_, mg, batch_gen(cfg['seed'], 0, k, phase != 'train'), cfg['preserve_cells'], cfg['local_content_cells'], cfg['scene_queries'])
                    if phase == 'train': opt.zero_grad(); sum(L.values()).backward(); opt.step()
                if t0 is not None: n += len(bn['rows'])
            if device.type == 'cuda': torch.cuda.synchronize()
            res[phase] = dict(rows=n, seconds=time.monotonic() - t0, rows_per_s=n / (time.monotonic() - t0))
        res['peak_card_gb'] = torch.cuda.max_memory_allocated() / 1e9 if device.type == 'cuda' else None
        res['minutes_per_pass'] = dict(train=len(tr) / res['train']['rows_per_s'] / 60, validation=len(va) / res['validation']['rows_per_s'] / 60)
        res.update(train_rows=int(len(tr)), val_rows=int(len(va)), batches=n_batches, workers=workers, device=str(device), identity=identity, recipe=RECIPE, vocab_size=int(vocab.size - 1))
        wjson(out / 'timing.json', res); log('timing: ' + json.dumps({k: res[k] for k in ('train', 'validation', 'peak_card_gb', 'minutes_per_pass')}))
    finally: pf.close()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('data', choices=['dev', 'full']); ap.add_argument('--out', required=True); ap.add_argument('--device', default='cuda')
    ap.add_argument('--workers', type=int, default=6); ap.add_argument('--depth', type=int, default=8); ap.add_argument('--stop-after-batches', type=int); ap.add_argument('--val-limit', type=int)
    ap.add_argument('--epochs', type=int); ap.add_argument('--checkpoint-seconds', type=int, default=300); ap.add_argument('--max-train-rows', type=int, help='engineering smoke only'); ap.add_argument('--timing', type=int, help='speed probe: this many training and validation batches, then exit')
    a = ap.parse_args(); log = lambda m, **k: print(f'[v3 {time.strftime("%m-%d %H:%M:%S")}] {m}', flush=True)
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    T, tr, va, ident, _ = (D3.load_dev if a.data == 'dev' else D3.load_full)(log); log(f'tensors loaded; {mem()}')
    cfg = dict(CFG); cfg['epochs'] = a.epochs or cfg['epochs']
    if a.max_train_rows: tr = tr[np.sort(np.random.default_rng(cfg['seed']).choice(len(tr), a.max_train_rows, replace=False))]; cfg['engineering_smoke_rows'] = a.max_train_rows
    if a.timing: timing(T, tr, va, cfg, a.out, ident, torch.device(a.device), a.workers, a.depth, a.timing, log); return 0
    res = fit3(T, tr, va, cfg, a.out, ident, torch.device(a.device), a.workers, a.depth, a.checkpoint_seconds, a.stop_after_batches, a.val_limit, log)
    return 75 if res is None else 0


if __name__ == '__main__':
    sys.exit(main())
