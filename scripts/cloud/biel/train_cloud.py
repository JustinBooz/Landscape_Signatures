"""Portable, checkpointed execution of the existing Biel model and losses.

No DDP, AMP, objective changes, split construction or outer-test evaluation.
Each worker owns one independent fit. Checkpoints include minibatch cursors,
optimizer, all stochastic state, validation accumulators and early stopping.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import sys
import time
import numpy as np
import torch
from common import digest, save_json, sha, verified_manifest
from prefetch import BatchPrefetch, prefetch_options


def import_model(source):
    sys.path.insert(0, str(Path(source).resolve()))
    import train as TR
    import model as M
    from eval2.model2 import PlaceEncoder2, scheme_probs_for
    return TR, M, PlaceEncoder2, scheme_probs_for


def fit_vocab(TR, T, rows, chunk=64):
    """Same sorted vocabulary as VocabMap, without a whole-population fancy copy."""
    present = np.zeros(32768, bool)
    for start in range(0, len(rows), chunk):
        ii = rows[start:start + chunk]
        ids = np.asarray(T['atom_ids_raw'][ii])[T['e_cell'][ii]]
        if (ids < -1).any() or (ids >= len(present)).any():
            raise ValueError('raw atom identity out of range')
        present[ids[ids >= 0]] = True
    ids = np.flatnonzero(present)
    if not len(ids):
        raise ValueError('empty training vocabulary')
    return TR.VocabMap(ids[None, :], np.ones(1, bool))


def checkpoint(path, state, model, opt, rng, vrng):
    state.update(model=model.state_dict(), optimizer=opt.state_dict(),
                 torch_rng=torch.get_rng_state(), numpy_rng=rng.bit_generator.state,
                 val_rng=vrng.bit_generator.state,
                 cuda_rng=torch.cuda.get_rng_state_all() if model.device_type == 'cuda' else [])
    tmp = Path(str(path) + '.tmp')
    with tmp.open('wb') as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    save_json(Path(path).parent / 'progress.json', dict(
        binding=state['binding'], epoch=state['epoch'], phase=state['phase'],
        cursor=state['cursor'], total_rows=state['row_counts'][state['phase']],
        row_counts=state['row_counts'], batches=state['batches'],
        wall_seconds=state['wall_seconds'], done=state['done']))


def fit(T, train_rows, val_rows, cfg, source, out, input_identity, device='cpu', mode='full',
        checkpoint_seconds=120, stop_after_batches=None, stop_after_epochs=None, log=print):
    """A mid-epoch interruption returns None; rerunning resumes exactly on CPU.

    CUDA parity must be measured on the destination; kernel/device changes are not
    a promise of bitwise identity. This is a migration implementation, not a new
    scientific recipe. Only the registered fixed-mask stopping rule is supported.

    cfg['prefetch_workers'] opts into raw CPU readers (0/default is synchronous).
    cfg['prefetch_batches'] bounds outstanding batches (default 2); both are
    limited to 8. Collation, random masks and all model/CUDA work remain here.
    """
    prefetch_options(cfg)
    TR, M, Encoder, probs_for = import_model(source)
    device = torch.device(device)
    grid = int(round(T['e_cell'].shape[1] ** .5))
    if grid * grid != T['e_cell'].shape[1] or cfg.get('stop_rule') != 'v2':
        raise ValueError('requires square tokens and registered v2 stopping rule')
    M.set_grid(grid)
    tr, va = np.asarray(train_rows), np.asarray(val_rows)
    if not len(tr) or not len(va) or np.intersect1d(tr, va).size:
        raise ValueError('empty or overlapping train/validation rows')
    if len(np.unique(tr)) != len(tr) or len(np.unique(va)) != len(va):
        raise ValueError('duplicate training/validation rows')
    source_hashes = {str(p.relative_to(source)): sha(p) for p in sorted(Path(source).rglob('*.py'))}
    binding = digest(dict(cfg=cfg, mode=mode, grid=grid, input=input_identity,
                          tr=tr.tolist(), va=va.tolist(), source=source_hashes,
                          trainer=sha(__file__),
                          prefetch=sha(Path(__file__).with_name('prefetch.py')),
                          tensor_store=sha(Path(__file__).with_name('tensor_store.py')),
                          numpy=np.__version__, torch=torch.__version__))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    # Fail, rather than allow two workers to corrupt the same checkpoint.
    with (out / 'worker.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _fit(TR, M, Encoder, probs_for, T, tr, va, cfg, device, mode, out,
                    binding, checkpoint_seconds, stop_after_batches, stop_after_epochs, log)


def _fit(TR, M, Encoder, probs_for, T, tr, va, cfg, device, mode, out, binding,
         checkpoint_seconds, stop_after_batches, stop_after_epochs, log):
    session_started = time.monotonic()
    torch.manual_seed(cfg['seed'])
    rng = np.random.default_rng(cfg['seed'])
    vrng = np.random.default_rng(cfg['seed'] + 7919)
    vocab = fit_vocab(TR, T, tr)
    model = Encoder(vocab.size - 1, mode=mode, d=cfg['d'], n_layers=cfg['layers'],
                    n_heads=cfg['heads'], use_ranges=cfg['use_ranges'],
                    range_centres=tuple(cfg['range_centres']), **cfg.get('arch', {})).to(device)
    model.device_type = device.type
    model.loss_opts = dict(cfg.get('loss_opts') or {})
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    ckpt = out / 'latest.pt'
    state = dict(binding=binding, cfg=cfg, mode=mode, grid=M.GRID,
                 vocab_atoms=vocab.atoms.copy(), row_counts=dict(train=len(tr), val=len(va)),
                 wall_seconds=0., epoch=0, phase='train', order=None, cursor=0,
                 totals={}, n=0, curves=[], best_loss=float('inf'), best_state=None,
                 best_epoch=-1, reference=float('inf'), bad=0, batches=0,
                 done=False, stopped_by='cap')
    if ckpt.exists():
        state = torch.load(ckpt, map_location='cpu', weights_only=False)
        if state['binding'] != binding:
            raise ValueError('checkpoint binding changed: data, config, split, runtime or code')
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['torch_rng'])
        rng.bit_generator.state = state['numpy_rng']
        vrng.bit_generator.state = state['val_rng']
        if device.type == 'cuda' and state['cuda_rng']:
            torch.cuda.set_rng_state_all(state['cuda_rng'])
    wall_before = state['wall_seconds']

    def save_checkpoint():
        state['wall_seconds'] = wall_before + time.monotonic() - session_started
        checkpoint(ckpt, state, model, opt, rng, vrng)

    probs = np.array(probs_for(mode)); probs = probs / probs.sum()
    prefetch = BatchPrefetch(T, **prefetch_options(cfg))
    interrupted = [False]
    handlers = {}
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        handlers[sig] = signal.signal(sig, lambda *_: interrupted.__setitem__(0, True))
    last = time.monotonic(); start_batches = state['batches']
    try:
        while state['epoch'] < cfg['epochs'] and not state['done']:
            training = state['phase'] == 'train'
            model.train(training)
            if state['order'] is None:
                state['order'] = rng.permutation(tr) if training else va.copy()
                if not training:
                    vrng = np.random.default_rng(cfg['seed'] + 7919)
            order = state['order']
            for ii, batch_T in prefetch.batches(order, cfg['batch'], cursor=state['cursor']):
                b = TR.batch_tensors(batch_T, ii, vocab, device)
                del batch_T  # Do not retain a consumed raw batch while the queue refills.
                b['use_attention'] = cfg['use_attention']
                mc, mp, mg, _ = TR.sample_masks(b, cfg['mask_rate'], probs, rng if training else vrng)
                if mode in ('content_nuisance', 'content_only', 'nuisance_only'):
                    mp, mg = b['e_cell'].clone(), b['e_cell'].clone()
                if mode == 'geometry_only':
                    mc = b['e_cell'].clone()
                with torch.set_grad_enabled(training):
                    pred = model(b, mc, mp, mg)
                    losses = M.losses(model, pred, b, mc, mp, mg, vocab.size - 1)
                    total = sum(cfg['loss_weights'].get(k, 1.) * v for k, v in losses.items())
                    if not torch.isfinite(total):
                        raise ValueError('non-finite loss; last valid checkpoint retained')
                    if training:
                        opt.zero_grad(); total.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                        opt.step()
                for k, v in dict(losses, total=total).items():
                    state['totals'][k] = state['totals'].get(k, 0.) + float(v.detach()) * len(ii)
                state['n'] += len(ii); state['cursor'] += len(ii); state['batches'] += 1
                stop = interrupted[0] or (stop_after_batches is not None and state['batches'] - start_batches >= stop_after_batches)
                if stop or time.monotonic() - last >= checkpoint_seconds:
                    save_checkpoint(); last = time.monotonic()
                    if stop:
                        save_json(out / 'status.json', dict(status='checkpointed', epoch=state['epoch'],
                                  phase=state['phase'], cursor=state['cursor'], binding=binding))
                        return None
            scores = {k: v / state['n'] for k, v in state['totals'].items()}
            state.update(order=None, cursor=0, totals={}, n=0)
            if training:
                state.update(train_scores=scores, phase='val')
            else:
                epoch = state['epoch']; value = scores['total']
                state['curves'].append(dict(epoch=epoch, train=state['train_scores'], val=scores))
                if value < state['best_loss']:
                    state.update(best_loss=value, best_state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, best_epoch=epoch)
                if value < state['reference'] - cfg['min_delta']:
                    state.update(reference=value, bad=0)
                else:
                    state['bad'] += 1
                log(f"epoch {epoch} train {state['train_scores']['total']:.6f} val {value:.6f}", flush=True)
                state.update(epoch=epoch + 1, phase='train')
                if state['bad'] >= cfg['patience']:
                    state.update(done=True, stopped_by='patience')
                save_checkpoint(); last = time.monotonic()
                if stop_after_epochs is not None and state['epoch'] >= stop_after_epochs and not state['done']:
                    save_json(out / 'status.json', dict(status='epoch_checkpointed', epochs_run=state['epoch'], curves=state['curves'], binding=binding))
                    return None
        state['done'] = True
        save_checkpoint()
        model.load_state_dict(state['best_state']); model.eval()
        target = out / 'full_model.pt'; tmp = target.with_suffix('.tmp')
        torch.save(dict(state=model.state_dict(), vocab_atoms=vocab.atoms, cfg=cfg, mode=mode,
                        binding=binding, grid=M.GRID), tmp)
        os.replace(tmp, target)
        save_json(out / 'status.json', dict(status='fit_complete', empirical_validation='not_run',
                  human_validation='not_run', binding=binding, cfg=cfg, best_epoch=state['best_epoch'],
                  best_val=state['best_loss'], epochs_run=state['epoch'], stopped_by=state['stopped_by'],
                  curves=state['curves']))
        return model, vocab, state
    finally:
        try:
            prefetch.close()
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bundle', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--config', default='baseline64.json')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--seed', type=int)
    ap.add_argument('--mode', default='full')
    ap.add_argument('--stop-after-batches', type=int)
    ap.add_argument('--stop-after-epochs', type=int)
    a = ap.parse_args()
    man = verified_manifest(a.bundle)
    if man.get('diagnostic'):raise ValueError('diagnostic bundle cannot launch production fit')
    from tensor_store import load_tensors
    T = load_tensors(a.bundle)
    import pandas as pd
    part = pd.read_parquet(a.bundle / 'metadata/partition.parquet')
    if not np.array_equal(part.global_index.to_numpy(), T['global_index']):
        raise ValueError('partition/tensor identity or row order mismatch')
    cfg = json.loads((a.bundle / 'configs' / a.config).read_text())
    if a.seed is not None:
        cfg['seed'] = a.seed  # encoder seed only; partition remains fixed
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    result = fit(T, np.flatnonzero(part.split == 'train'), np.flatnonzero(part.split == 'val'),
                 cfg, a.bundle / 'source/place_model', a.out, digest(man), a.device, a.mode,
                 stop_after_batches=a.stop_after_batches, stop_after_epochs=a.stop_after_epochs)
    return 75 if result is None else 0


if __name__ == '__main__':
    sys.exit(main())
