#!/usr/bin/env python3
"""CPU training and exact epoch-boundary resume for the conditional geography pilot.

This module has no confirmation input or geographic-mask selection logic. Its
caller supplies admissible training indices and architecture-only tuning indices.
An optional bound callback supplies the Swiss-conditioned epoch-selection loss;
raw plane NLL is always logged. Geographic conditioning and temperature fitting
belong to the registered evaluation driver.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.one_off import plonk_localizability_density_20261012 as D

DEFAULT_CONFIG = dict(seed=20261012, threads=12, max_epochs=30, patience=5,
                      batch_size=1024, learning_rate=.001, weight_decay=1e-5,
                      gradient_clip=10., hidden_dims=[128], min_scale=1e-5,
                      initial_scale=.25, selection_metric='raw_architecture_tuning_nll')


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _array_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def _atomic_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


def _atomic_torch(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('wb') as handle:
        torch.save(value, handle)
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


def _data_identity(array):
    result = dict(shape=list(array.shape), dtype=str(array.dtype))
    path = getattr(array, 'filename', None)
    if path is not None:
        path = Path(path)
        stat = path.stat()
        result.update(path=str(path.resolve()), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
    else:
        result['sha256'] = _array_sha(array)
    return result


def _indices(indices, length, name):
    indices = np.asarray(indices)
    _require(indices.ndim == 1 and np.issubdtype(indices.dtype, np.integer), name + ' must be integer row indices')
    indices = indices.astype(np.int64, copy=False)
    _require(len(indices) > 0 and indices.min() >= 0 and indices.max() < length, name + ' empty or out of bounds')
    _require(len(np.unique(indices)) == len(indices), name + ' must not repeat rows')
    return indices


def _state(model):
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def _batch_params(model, kind, features, rows):
    if kind == 'prior':
        return model(len(rows))
    values = np.asarray(features[rows], dtype=np.float32)
    _require(np.isfinite(values).all(), 'Nonfinite selected predictor values')
    return model(torch.from_numpy(values))


@torch.no_grad()
def _tuning_nll(model, kind, features, locations, indices, batch_size):
    model.eval()
    total = 0.
    for start in range(0, len(indices), batch_size):
        rows = indices[start:start + batch_size]
        parameters = _batch_params(model, kind, features, rows)
        truth = torch.from_numpy(np.asarray(locations[rows], dtype=np.float32))
        values = -D.log_prob(parameters, truth)
        _require(torch.isfinite(values).all().item(), 'Nonfinite raw tuning log density')
        total += float(values.double().sum())
    return total / len(indices)


def _model(kind, components, mean, rms, centers, config):
    options = dict(n_components=components, min_scale=config['min_scale'],
                   initial_scale=config['initial_scale'], initial_means=torch.from_numpy(centers))
    if kind == 'conditional':
        return D.ConditionalDensity(torch.as_tensor(mean), rms, input_dim=2112,
                                     hidden_dims=config['hidden_dims'], **options)
    return D.UnconditionalPrior(**options)


def train_model(out: Path, kind: str, components: int, train_x, train_xy,
                tune_x, tune_xy, tune_indices: np.ndarray, train_indices: np.ndarray,
                mean: np.ndarray, rms: float, binding: dict, config: dict,
                selection_callback=None):
    """Return ``(best_model_in_eval_mode, record)``; safely resume matching inputs.

    ``*_xy`` are normalized float32 ``(N,2)`` target locations. The conditional
    model receives the complete raw ``(N,2112)`` visual profiles. Indices are the
    only rows read for optimization or tuning; no confirmation data are accepted.
    Config keys and defaults are in ``DEFAULT_CONFIG``. Epoch zero participates
    in best-snapshot selection so a damaging first optimizer step is detectable.
    ``selection_callback(model) -> float`` optionally supplies the criterion for
    best-epoch/early-stop decisions. Its precise contract must be bound by an
    explicit ``config['selection_metric']`` label and caller input ``binding``.
    ``last.pt`` contains current/best states, optimizer, RNG and full history and
    is the authoritative atomic checkpoint. ``best.pt`` is its useful derivative.
    A nonfinite callback value makes the entire epoch ineligible for selection;
    it is recorded as missing and consumes patience. It never becomes a best
    snapshot or causes any tuning query to be dropped. Nonfinite training/raw
    tuning densities and callback exceptions remain fatal.
    """
    effective = dict(DEFAULT_CONFIG, **config)
    effective['hidden_dims'] = list(effective['hidden_dims'])
    unknown = set(effective) - set(DEFAULT_CONFIG)
    _require(not unknown, f'Unknown training config keys: {sorted(unknown)}')
    if selection_callback is not None:
        _require(callable(selection_callback) and bool(config.get('selection_metric')) and
                 config['selection_metric'] != DEFAULT_CONFIG['selection_metric'],
                 'A selection callback requires an explicit non-raw config selection_metric label')
    else:
        _require(effective['selection_metric'] == DEFAULT_CONFIG['selection_metric'],
                 'A non-raw selection metric requires its callback')
    _require(kind in ('conditional', 'prior'), 'kind must be conditional or prior')
    _require(isinstance(components, int) and components > 0, 'components must be a positive integer')
    for name in ('threads', 'max_epochs', 'patience', 'batch_size'):
        _require(isinstance(effective[name], int) and effective[name] > 0, name + ' must be a positive integer')
    for name in ('learning_rate', 'gradient_clip', 'min_scale', 'initial_scale'):
        _require(math.isfinite(float(effective[name])) and effective[name] > 0, name + ' must be positive and finite')
    _require(effective['weight_decay'] >= 0 and math.isfinite(effective['weight_decay']), 'Invalid weight decay')
    _require(train_x.ndim == 2 and train_x.shape[1] == 2112 and tune_x.ndim == 2 and tune_x.shape[1] == 2112,
             'Expected full 2112-dimensional input arrays')
    _require(train_xy.shape == (len(train_x), 2) and tune_xy.shape == (len(tune_x), 2), 'Coordinate shape differs')
    _require(train_xy.dtype == np.float32 and tune_xy.dtype == np.float32, 'Coordinates must already be normalized float32')
    train_indices = _indices(train_indices, len(train_x), 'train_indices')
    tune_indices = _indices(tune_indices, len(tune_x), 'tune_indices')
    _require(np.isfinite(train_xy[train_indices]).all() and np.isfinite(tune_xy[tune_indices]).all(),
             'Nonfinite selected coordinate targets')
    mean = np.asarray(mean, dtype=np.float32)
    _require(mean.shape == (2112,) and np.isfinite(mean).all() and math.isfinite(rms) and rms > 0,
             'Invalid fixed training centering/scalar RMS')
    seed = int(effective['seed']) + components * 1009
    # Conditional and prior at a given K start from exactly the same training
    # coordinates; their learned distributions subsequently remain independent.
    initial_rng = np.random.default_rng(seed)
    center_rows = initial_rng.choice(train_indices, size=components, replace=components > len(train_indices))
    centers = np.array(train_xy[center_rows], dtype=np.float32)
    identity = dict(schema='plonk-geography-train-v2', kind=kind, components=components,
                    binding=binding, config=effective, input_dim=2112,
                    selection_callback_present=selection_callback is not None,
                    train_x=_data_identity(train_x), tune_x=_data_identity(tune_x),
                    train_indices_sha256=_array_sha(train_indices), tune_indices_sha256=_array_sha(tune_indices),
                    train_xy_selected_sha256=_array_sha(train_xy[train_indices]),
                    tune_xy_selected_sha256=_array_sha(tune_xy[tune_indices]),
                    mean_sha256=_array_sha(mean), rms=float(rms), initial_center_rows=center_rows.tolist(),
                    producer_sha256=_sha(__file__), density_sha256=_sha(D.__file__),
                    torch_version=str(torch.__version__), loss='raw plane negative log density; normalized coordinate units')
    # Round-trip catches unsupported binding values and gives canonical JSON
    # types on both initial execution and resume (tuples become lists).
    identity = json.loads(json.dumps(identity, sort_keys=True, allow_nan=False))
    directory = Path(out) / 'models' / f'{kind}_{components}'
    directory.mkdir(parents=True, exist_ok=True)
    input_path = directory / 'INPUTS.json'
    if input_path.exists():
        _require(json.loads(input_path.read_text()) == identity, 'Training inputs/config/binding changed; resume refused')
    else:
        _atomic_json(input_path, identity)
    identity_hash = _sha(input_path)
    torch.set_num_threads(effective['threads'])
    started = time.monotonic()
    # The caller's Monte Carlo RNG state is unaffected by model initialization.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = _model(kind, components, mean, rms, centers, effective)
        optimizer = torch.optim.AdamW(model.parameters(), lr=effective['learning_rate'],
                                       weight_decay=effective['weight_decay'])
        rng = np.random.default_rng(seed + 17)
        last_path = directory / 'last.pt'
        if last_path.exists():
            saved = torch.load(last_path, map_location='cpu', weights_only=True)
            _require(saved['identity_hash'] == identity_hash, 'Checkpoint identity changed')
            model.load_state_dict(saved['model'])
            optimizer.load_state_dict(saved['optimizer'])
            torch.set_rng_state(saved['torch_rng_state'])
            rng.bit_generator.state = saved['shuffle_rng_state']
            epoch, best_epoch, stale = saved['epoch'], saved['best_epoch'], saved['stale_epochs']
            best_loss, best_raw, best_state = saved['best_selection_loss'], saved['best_tune_nll'], saved['best_model']
            history = saved['history']
            elapsed_before = saved['runtime_s']
            stopped_reason = saved['stopped_reason']
        else:
            epoch = best_epoch = stale = 0
            best_raw = _tuning_nll(model, kind, tune_x, tune_xy, tune_indices, effective['batch_size'])
            with torch.no_grad():
                best_loss = float(selection_callback(model)) if selection_callback is not None else best_raw
            _require(math.isfinite(best_loss), 'Nonfinite initial selection criterion')
            best_state = _state(model)
            history = [dict(epoch=0, training_nll_online=None, tune_nll=best_raw,
                            selection_loss=best_loss, selection_metric=effective['selection_metric'],
                            best_epoch=0, stale_epochs=0, epoch_s=0., runtime_s=0.)]
            elapsed_before = 0.
            stopped_reason = None
        def checkpoint():
            runtime = elapsed_before + time.monotonic() - started
            saved = dict(identity_hash=identity_hash, epoch=epoch, model=_state(model), best_model=best_state,
                          optimizer=optimizer.state_dict(), torch_rng_state=torch.get_rng_state(),
                          shuffle_rng_state=copy.deepcopy(rng.bit_generator.state), history=history,
                          best_epoch=best_epoch, best_tune_nll=best_raw, best_selection_loss=best_loss, stale_epochs=stale,
                          stopped_reason=stopped_reason, runtime_s=runtime)
            _atomic_torch(last_path, saved)
            _atomic_torch(directory / 'best.pt', dict(identity_hash=identity_hash, epoch=best_epoch,
                                                     model=best_state, tune_nll=best_raw, selection_loss=best_loss))
            _atomic_json(directory / 'history.json', history)
            return runtime

        if not last_path.exists():
            checkpoint()
        try:
            while stopped_reason is None and epoch < effective['max_epochs']:
                epoch_start = time.monotonic()
                shuffled = rng.permutation(train_indices)
                model.train()
                total = 0.
                for start in range(0, len(shuffled), effective['batch_size']):
                    rows = shuffled[start:start + effective['batch_size']]
                    optimizer.zero_grad(set_to_none=True)
                    parameters = _batch_params(model, kind, train_x, rows)
                    truth = torch.from_numpy(np.asarray(train_xy[rows], dtype=np.float32))
                    values = -D.log_prob(parameters, truth)
                    _require(torch.isfinite(values).all().item(), 'Nonfinite training log density')
                    loss = values.mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), effective['gradient_clip'], error_if_nonfinite=True)
                    optimizer.step()
                    total += float(values.detach().double().sum())
                tune_loss = _tuning_nll(model, kind, tune_x, tune_xy, tune_indices, effective['batch_size'])
                with torch.no_grad():
                    selection_loss = float(selection_callback(model)) if selection_callback is not None else tune_loss
                selection_valid = math.isfinite(selection_loss)
                epoch += 1
                if selection_valid and selection_loss < best_loss:
                    best_loss, best_raw, best_epoch, stale = selection_loss, tune_loss, epoch, 0
                    best_state = _state(model)
                else:
                    stale += 1
                if stale >= effective['patience']:
                    stopped_reason = 'early_stopping_patience'
                elif epoch >= effective['max_epochs']:
                    stopped_reason = 'maximum_epoch_budget'
                history.append(dict(epoch=epoch, training_nll_online=total / len(train_indices), tune_nll=tune_loss,
                                    selection_loss=selection_loss if selection_valid else None,
                                    selection_status='ok' if selection_valid else 'ineligible_nonfinite_selection_criterion',
                                    selection_metric=effective['selection_metric'],
                                    best_epoch=best_epoch, stale_epochs=stale,
                                    epoch_s=time.monotonic() - epoch_start,
                                    runtime_s=elapsed_before + time.monotonic() - started))
                checkpoint()
                print(json.dumps(dict(stage='density_training', kind=kind, components=components, **history[-1])), flush=True)
        except BaseException as error:
            # The last fully committed epoch remains intact. An interrupted
            # epoch is replayed from its starting model/optimizer/RNG on resume.
            _atomic_json(directory / 'last_interruption.json', dict(identity_hash=identity_hash,
                attempted_epoch=epoch, error_type=type(error).__name__, error=str(error),
                recovery='resume from last.pt; partial epoch work is discarded'))
            raise
        model.load_state_dict(best_state)
        model.eval()
        runtime = elapsed_before + time.monotonic() - started
        # best/history can lag last.pt if a process died between atomic writes.
        _atomic_torch(directory / 'best.pt', dict(identity_hash=identity_hash, epoch=best_epoch,
                                                 model=best_state, tune_nll=best_raw, selection_loss=best_loss))
        _atomic_json(directory / 'history.json', history)
        record = dict(schema='plonk-geography-training-result-v1', identity_hash=identity_hash,
                      kind=kind, components=components, config=effective,
                      train_rows=len(train_indices), tune_rows=len(tune_indices),
                      initial_tune_nll=history[0]['tune_nll'], best_tune_nll=best_raw,
                      initial_selection_loss=history[0]['selection_loss'], best_selection_loss=best_loss,
                      selection_metric=effective['selection_metric'],
                      best_epoch=best_epoch, epochs_completed=epoch, stale_epochs=stale,
                      stopped_reason=stopped_reason or 'maximum_epoch_budget', runtime_s=runtime,
                      best_checkpoint=str(directory / 'best.pt'), last_checkpoint=str(last_path),
                      best_checkpoint_sha256=_sha(directory / 'best.pt'), history=history,
                      checkpoint_selection=effective['selection_metric'] + '; includes epoch0',
                      confirmation_accessed=False, convergence_claimed=False)
        _atomic_json(directory / 'record.json', record)
        return model, record


def selfcheck():
    """Tiny optimization, forbidden-row and interrupted-resume known-answer check."""
    import tempfile
    rng = np.random.default_rng(7)
    tx = rng.normal(0, .05, (80, 2112)).astype(np.float32)
    vx = rng.normal(0, .05, (32, 2112)).astype(np.float32)
    ty = np.stack([tx[:, 0] * 4, tx[:, 1] * 3], axis=1).astype(np.float32)
    vy = np.stack([vx[:, 0] * 4, vx[:, 1] * 3], axis=1).astype(np.float32)
    ti, vi = np.arange(64), np.arange(16)
    mean, rms = tx[ti].mean(0), float(np.sqrt(np.mean((tx[ti] - tx[ti].mean(0)) ** 2)))
    tx[64:] = np.nan
    ty[64:] = np.nan
    vx[16:] = np.nan
    vy[16:] = np.nan
    config = dict(max_epochs=4, patience=10, batch_size=16, threads=1)
    binding = dict(fixture='synthetic-only')
    with tempfile.TemporaryDirectory(prefix='plonk-train-fixture-') as temporary:
        path = Path(temporary)
        params = dict(kind='conditional', components=2, train_x=tx, train_xy=ty, tune_x=vx, tune_xy=vy,
                      tune_indices=vi, train_indices=ti, mean=mean, rms=rms, binding=binding, config=config)
        baseline, first = train_model(path / 'baseline', **params)
        original = globals()['_atomic_torch']

        def interrupt(path, value):
            original(path, value)
            if Path(path).name == 'last.pt' and value['epoch'] == 2:
                raise RuntimeError('synthetic interruption after committed epoch2')

        globals()['_atomic_torch'] = interrupt
        try:
            train_model(path / 'resumed', **params)
        except RuntimeError as error:
            _require('synthetic interruption' in str(error), 'Unexpected fixture error')
        else:
            raise AssertionError('Interruption fixture did not interrupt')
        finally:
            globals()['_atomic_torch'] = original
        resumed, second = train_model(path / 'resumed', **params)
        _require(first['best_epoch'] == second['best_epoch'], 'Best epoch changed after resume')
        _require(first['best_tune_nll'] == second['best_tune_nll'], 'Best NLL changed after resume')
        for name, value in baseline.state_dict().items():
            _require(torch.equal(value, resumed.state_dict()[name]), 'Resume changed model tensor: ' + name)
        for left, right in zip(first['history'], second['history']):
            _require(left['tune_nll'] == right['tune_nll'] and left['training_nll_online'] == right['training_nll_online'],
                     'Resume changed loss history')
        again, third = train_model(path / 'resumed', **params)
        _require(third['epochs_completed'] == 4 and third['best_tune_nll'] == first['best_tune_nll'],
                 'Completed checkpoint did not resume idempotently')
        try:
            train_model(path / 'resumed', **dict(params, binding=dict(fixture='different')))
        except ValueError:
            pass
        else:
            raise AssertionError('Changed input binding was not refused')
        prior, prior_record = train_model(path / 'prior', **dict(params, kind='prior'))
        _require(math.isfinite(prior_record['best_tune_nll']), 'Prior fit failed')
        callback_config = dict(config, patience=2, selection_metric='synthetic_constant_selection_loss')
        callback_model, callback_record = train_model(path / 'callback',
            **dict(params, config=callback_config), selection_callback=lambda model: 3.)
        _require(callback_record['best_epoch'] == 0 and callback_record['epochs_completed'] == 2 and
                 callback_record['best_selection_loss'] == 3. and
                 callback_record['stopped_reason'] == 'early_stopping_patience',
                 'Callback did not govern both best selection and early stopping')
        criteria = iter([3., float('nan'), 2., 2., 2.])
        invalid_model, invalid_record = train_model(path / 'invalid-selection',
            **dict(params, config=callback_config), selection_callback=lambda model: next(criteria))
        invalid_history = invalid_record['history']
        _require(invalid_history[1]['selection_loss'] is None and
                 invalid_history[1]['selection_status'] == 'ineligible_nonfinite_selection_criterion' and
                 invalid_history[1]['best_epoch'] == 0 and invalid_history[1]['stale_epochs'] == 1,
                 'Invalid selection epoch was not completely rejected and recorded')
        _require(invalid_record['best_epoch'] == 2 and invalid_record['best_selection_loss'] == 2. and
                 invalid_record['epochs_completed'] == 4,
                 'Training did not recover after an unavailable selection criterion')
    return dict(passed=True, checks=['conditional and prior optimization', 'nonselected NaN rows never read',
        'bit-exact interrupted resume', 'identical loss trajectory after resume', 'best-state restoration',
        'idempotent completed resume', 'changed-binding rejection', 'callback governs best epoch and early stopping',
        'nonfinite selection rejects whole epoch and permits later recovery'])


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['selfcheck'])
    parser.parse_args()
    print(json.dumps(selfcheck(), indent=2))
