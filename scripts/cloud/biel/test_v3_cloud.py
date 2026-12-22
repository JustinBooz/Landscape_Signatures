"""Tiny real-v3 CPU adapter checks. Parent runs these through _gated_run only."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import threading

import numpy as np
import pandas as pd
import pytest
import torch

from common import save_json, sha, verified_manifest
import train_v3_cloud as C

SOURCE = Path(__file__).resolve().parents[3] / 'graph_pipeline/attention_lane/place_model'
if not SOURCE.exists():
    SOURCE = Path(__file__).resolve().parents[1] / 'source/place_model'


@pytest.fixture
def case():
    trainer = C.import_v3(SOURCE)
    trainer.M.set_grid(8)
    torch.set_num_threads(1)
    from tests_place_model import synthetic_tensors
    T, _ = synthetic_tensors(8, seed=87)
    ids, acts = T['atom_ids_raw'], T['atom_act']
    T['atom_ids_raw'] = np.concatenate([ids, np.where(ids >= 0, ids + 400, -1)], axis=-1)
    T['atom_act'] = np.concatenate([acts, acts * np.float32(.375)], axis=-1)
    rng = np.random.default_rng(35)
    T['part_raw_q'] = rng.integers(-127, 128, (8, 8, 1024), dtype=np.int8)
    T['part_raw_s'] = (rng.random((8, 8)) * .02 + .01).astype(np.float16)
    T['part_raw_ok'] = np.ones((8, 8), bool)
    T['rel_depth'] = rng.integers(-1, 3, T['rel_depth'].shape)
    T['pair_attention'] = rng.random(T['pair_attention'].shape).astype(np.float32)
    cfg = dict(trainer.CFG, d=8, d_content=8, heads=2, layers=1, d_dec=16,
               batch=2, epochs=2, patience=8, preserve_cells=16, local_content_cells=16, scene_queries=4)
    return trainer, T, np.array([4, 0, 3, 1, 2]), np.array([6, 5, 7]), cfg


def _kw(case):
    _, T, tr, va, cfg = case
    return dict(T=T, tr=tr, va=va, cfg=cfg, source=SOURCE, identity=dict(kind='tiny-v3'),
                _allow_test_config=True, device='cpu', depth=3,
                checkpoint_seconds=1e9, log=lambda *a, **k: None)


def _assert_equal(a, b):
    ma, va, sa = a
    mb, vb, sb = b
    np.testing.assert_array_equal(va.atoms, vb.atoms)
    for key, value in ma.state_dict().items():
        assert torch.equal(value, mb.state_dict()[key]), key
    for key in ('batches', 'rows_seen', 'best_epoch', 'best_loss', 'bad', 'epoch', 'stopped_by', 'numpy_rng', 'val_rng'):
        assert sa[key] == sb[key], key
    assert torch.equal(sa['torch_rng'], sb['torch_rng'])
    assert [{k: r[k] for k in ('epoch', 'train', 'val')} for r in sa['curves']] == [
        {k: r[k] for k in ('epoch', 'train', 'val')} for r in sb['curves']]
    assert sa['optimizer']['param_groups'] == sb['optimizer']['param_groups']
    for param, values in sa['optimizer']['state'].items():
        for key, value in values.items():
            other = sb['optimizer']['state'][param][key]
            assert torch.equal(value, other) if torch.is_tensor(value) else value == other


@pytest.mark.parametrize('stop', [2, 4, 5])
def test_actual_v3_thread_parity_and_exact_resume(case, tmp_path, stop):
    trainer, _, tr, va, cfg = case
    originals = (trainer._fit, trainer._vocab, trainer.checkpoint, trainer.wjson, trainer.D3.Prefetcher, trainer.losses3)
    globals_before = dict(trainer.D3._G)
    hashes_before = trainer.code_hashes()
    kw = _kw(case)
    whole = C.fit(**kw, workers=0, out=tmp_path / 'serial')
    assert C.fit(**kw, workers=2, out=tmp_path / 'resume', stop_after_batches=stop) is None
    ckpt = torch.load(tmp_path / 'resume/latest.pt', weights_only=False)
    assert ckpt['cfg'] == cfg and ckpt['recipe'] == C.RECIPE and ckpt['grid'] == 8
    assert ckpt['mode'] == 'place_v3'
    np.testing.assert_array_equal(ckpt['vocab_atoms'], whole[1].atoms)
    assert not ckpt['done']
    progress = json.loads((tmp_path / 'resume/progress.json').read_text())
    assert progress['batches'] == stop and progress['binding'] == ckpt['binding']
    assert progress['phase'] == ('train' if stop == 2 else 'val')
    assert progress['cursor'] == {2: 4, 4: 2, 5: 3}[stop]
    assert progress['total_rows'] == (len(tr) if stop == 2 else len(va))
    assert json.loads((tmp_path / 'resume/curves.json').read_text()) == ckpt['curves']
    assert json.loads((tmp_path / 'resume/status.json').read_text())['status'] == 'checkpointed'
    resumed = C.fit(**kw, workers=2, out=tmp_path / 'resume')
    _assert_equal(whole, resumed)
    assert originals == (trainer._fit, trainer._vocab, trainer.checkpoint, trainer.wjson, trainer.D3.Prefetcher, trainer.losses3)
    assert trainer.D3._G == globals_before
    assert trainer.code_hashes() == hashes_before


def test_sigterm_after_validated_epoch_keeps_exportable_best(case, tmp_path):
    kw = _kw(case)
    calls = [0]

    def interrupt_on_epoch_log(message):
        if message.startswith('epoch 0 train'):
            calls[0] += 1
            os.kill(os.getpid(), signal.SIGTERM)

    original_handler = signal.getsignal(signal.SIGTERM)
    assert C.fit(**dict(kw, log=interrupt_on_epoch_log), workers=2, out=tmp_path / 'paused') is None
    assert calls[0] == 1 and signal.getsignal(signal.SIGTERM) == original_handler
    state = torch.load(tmp_path / 'paused/latest.pt', weights_only=False)
    assert state['best_epoch'] == 0 and state['best_state'] is not None and not state['done']
    assert state['epoch'] == 1 and state['cursor'] == 2
    assert state['recipe'] == C.RECIPE and state['vocab_atoms'].ndim == 1
    assert not (tmp_path / 'paused/full_model.pt').exists()
    resumed = C.fit(**kw, workers=2, out=tmp_path / 'paused')
    whole = C.fit(**kw, workers=2, out=tmp_path / 'whole')
    _assert_equal(whole, resumed)


def test_clip_isolation_keeps_content_update_independent_of_auxiliary_magnitude(case):
    trainer, T, tr, _, cfg = case
    vocab = trainer.TR.VocabMap(T['atom_ids_raw'][tr], T['e_cell'][tr])
    torch.manual_seed(9)
    initial = trainer.build_model(vocab.size - 1, cfg, torch.device('cpu')).state_dict()
    b = trainer.D3.to_device(trainer.D3.batch_numpy(T, tr[:2], vocab), torch.device('cpu'))
    b['use_attention'] = True
    e = b['e_cell']; zero = torch.zeros_like(e)
    content_updates = []
    for multiplier in (1., 10000.):
        model = trainer.build_model(vocab.size - 1, cfg, torch.device('cpu'))
        model.load_state_dict(initial)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
        torch.manual_seed(13)
        losses = trainer.losses3(model, model(b, zero, zero, zero), b, zero, zero, zero,
                                 trainer.batch_gen(cfg['seed'], 0, 0, False), 16, 16, 4)
        preserve = sum(v for k, v in losses.items() if k.startswith('preserve_'))
        auxiliary = sum(v for k, v in losses.items() if not k.startswith('preserve_'))
        (preserve + multiplier * auxiliary).backward()
        content_ids = {id(p) for p in model.content_parameters()}
        C.clip_isolated(model, 1.)
        grad = torch.cat([p.grad.flatten() for p in model.content_parameters() if p.grad is not None])
        assert grad.norm() <= 1.00001
        opt.step()
        content_updates.append({n: p.detach().clone() for n, p in model.named_parameters() if id(p) in content_ids})
    for key in content_updates[0]:
        assert torch.equal(content_updates[0][key], content_updates[1][key]), key
    assert any(not torch.equal(initial[k], content_updates[0][k]) for k in content_updates[0])


def _seal(root):
    files = {p.relative_to(root).as_posix(): dict(bytes=p.stat().st_size, sha256=sha(p))
             for p in root.rglob('*') if p.is_file() and p.name not in ('manifest.json', 'verified_local.json')}
    save_json(root / 'manifest.json', dict(status='complete', rows=8, grid=8, files=files))
    verified_manifest(root, full=True)


def _target_receipt(root):
    folder = root / C.TARGET_DIR
    gi = np.load(folder / 'global_index.npy')
    save_json(folder / 'targets.json', dict(recipe=C.RECIPE, rows=len(gi), layer=12,
              source=dict(kind='full', teacher_index_sha256=sha(root / 'teacher_index.json')),
              global_index_sha256=hashlib.sha256(np.ascontiguousarray(gi).tobytes()).hexdigest(),
              files={name: sha(folder / name) for name in C.TARGET_FILES[:-1]}))


@pytest.fixture
def bundle(case, tmp_path):
    _, T, _, _, _ = case
    root = tmp_path / 'bundle'
    (root / 'derived').mkdir(parents=True)
    (root / 'metadata').mkdir()
    (root / C.TARGET_DIR).mkdir(parents=True)
    spec = {}
    for key, value in T.items():
        if key.startswith('part_raw_'):
            np.save(root / C.TARGET_DIR / f'{key}.npy', value)
        else:
            spec[key] = f'derived/{key}.npy'
            np.save(root / spec[key], value)
    np.save(root / C.TARGET_DIR / 'global_index.npy', T['global_index'])
    save_json(root / 'tensors.json', spec)
    save_json(root / 'teacher_index.json', [dict(file='synthetic', array_row=i) for i in range(8)])
    pd.DataFrame(dict(global_index=T['global_index'], split=['train'] * 5 + ['val'] * 2 + ['test'],
                      pixel_sha256=[f'pixel{i}' for i in range(8)], block=np.arange(8))).to_parquet(
                          root / 'metadata/partition.parquet', index=False)
    _target_receipt(root)
    _seal(root)
    return root


def _load(root):
    return C.load_bundle(root, expected_rows=8, expected_grid=8)


def test_target_schema_binding_and_relocation(bundle, tmp_path):
    T, tr, va, identity, _ = _load(bundle)
    assert tr.tolist() == list(range(5)) and va.tolist() == [5, 6]
    assert T['part_raw_q'].shape == (8, 8, 1024) and T['part_raw_q'].dtype == np.int8
    assert T['part_raw_s'].dtype == np.float16 and T['part_raw_ok'].dtype == bool
    assert T['atom_ids_raw'].shape[-1] == 64
    copy = tmp_path / 'relocated'
    shutil.copytree(bundle, copy)
    verified_manifest(copy, full=True)
    assert _load(copy)[3] == identity


@pytest.mark.parametrize('damage,error', [
    ('target_order', 'order mismatch'), ('target_dtype', 'schema mismatch'),
    ('teacher_index', 'another teacher_index'), ('target_checksum', 'file binding mismatch'),
    ('partition_order', 'row order mismatch'), ('duplicate', 'duplicate partition'),
    ('split', 'unknown or missing'), ('leak', 'split leakage'), ('unsealed', 'not sealed'),
])
def test_refuse_target_and_frozen_partition_mismatches(bundle, damage, error):
    folder = bundle / C.TARGET_DIR
    if damage == 'target_order':
        np.save(folder / 'global_index.npy', np.arange(8)[::-1]); _target_receipt(bundle)
    elif damage == 'target_dtype':
        np.save(folder / 'part_raw_s.npy', np.ones((8, 8), np.float32)); _target_receipt(bundle)
    elif damage == 'teacher_index':
        save_json(bundle / 'teacher_index.json', [])
    elif damage == 'target_checksum':
        q = np.load(folder / 'part_raw_q.npy'); q[0, 0, 0] += 1; np.save(folder / 'part_raw_q.npy', q)
    elif damage in ('partition_order', 'duplicate', 'split', 'leak'):
        path = bundle / 'metadata/partition.parquet'
        part = pd.read_parquet(path)
        if damage == 'partition_order': part = part.iloc[::-1]
        elif damage == 'duplicate': part.loc[1, 'global_index'] = 0
        elif damage == 'split': part.loc[0, 'split'] = 'tuning'
        else: part.loc[6, 'block'] = part.loc[0, 'block']
        part.to_parquet(path, index=False)
    _seal(bundle)
    if damage == 'unsealed':
        path = bundle / 'manifest.json'; man = json.loads(path.read_text())
        del man['files'][f'{C.TARGET_DIR}/part_raw_q.npy']
        save_json(path, man); verified_manifest(bundle, full=True)
    with pytest.raises(ValueError, match=error):
        _load(bundle)


def test_resume_refuses_new_part_targets_even_after_valid_reseal(case, bundle, tmp_path):
    T, tr, va, identity, _ = _load(bundle)
    kw = dict(_kw(case), T=T, tr=tr, va=va, identity=identity, out=tmp_path / 'fit', workers=0)
    assert C.fit(**kw, stop_after_batches=1) is None
    path = bundle / C.TARGET_DIR / 'part_raw_s.npy'
    value = np.load(path); value *= np.float16(1.25); np.save(path, value)
    _target_receipt(bundle); _seal(bundle)
    T2, _, _, identity2, _ = _load(bundle)
    with pytest.raises(ValueError, match='RESUME REFUSED'):
        C.fit(**dict(kw, T=T2, identity=identity2))


def test_prepare_vocab_reuses_only_strong_receipt_and_no_model(case, tmp_path, monkeypatch):
    trainer, T, tr, _, _ = case
    kw = dict(_kw(case), out=tmp_path, workers=2, prepare_only=True)
    # An upstream weak cache must not replace the exact training vocabulary.
    np.save(tmp_path / 'vocab_atoms.npy', np.array([32767]))
    (tmp_path / 'vocab_binding.txt').write_text(trainer.D3.sha_array(tr) + '|"ignored"')
    monkeypatch.setattr(trainer, 'build_model', lambda *a: pytest.fail('prepare mode built a model'))
    first = C.fit(**kw)
    ref = trainer.TR.VocabMap(T['atom_ids_raw'][tr], T['e_cell'][tr])
    np.testing.assert_array_equal(first.atoms, ref.atoms)
    assert 32767 not in first.atoms
    receipt = json.loads((tmp_path / 'vocab_dependencies.json').read_text())
    assert receipt['sha256'] == sha(tmp_path / 'vocab_atoms.npy')
    def refuse_read(*a):
        raise RuntimeError('valid vocabulary cache rescanned teachers')
    monkeypatch.setattr(trainer.D3, '_vocab_chunk', refuse_read)
    second = C.fit(**kw)
    np.testing.assert_array_equal(first.atoms, second.atoms)
    # Dependency changes invalidate this cache, even with identical global IDs.
    with pytest.raises(RuntimeError, match='rescanned teachers'):
        C.fit(**dict(kw, identity=dict(kind='different-atoms')))


def test_duplicates_overlap_and_recipe_changes_refused(case, tmp_path):
    kw = dict(_kw(case), workers=0, out=tmp_path)
    for change, error in [(dict(tr=np.array([0, 0])), 'duplicate'),
                          (dict(va=np.array([0, 6])), 'overlapping')]:
        with pytest.raises(ValueError, match=error):
            C.fit(**dict(kw, **change))
    with pytest.raises(ValueError, match='CFG is fixed'):
        C.fit(**dict(kw, _allow_test_config=False))


def test_threaded_batch_exact_order_and_failure_cleanup(case):
    trainer, T, tr, _, _ = case
    vocab = trainer.TR.VocabMap(T['atom_ids_raw'][tr], T['e_cell'][tr])
    before = {t.ident for t in threading.enumerate()}
    indices = [np.array([0, 4]), np.array([1, 3]), np.array([2])]
    pf = C.ThreadPrefetcher(T, vocab, workers=2, depth=2, data3=trainer.D3)
    try:
        for ii, batch in zip(indices, pf.batches(indices)):
            expected = trainer.D3.batch_numpy(T, ii, vocab)
            for key in expected:
                np.testing.assert_array_equal(batch[key], expected[key])
        with pytest.raises(IndexError):
            list(pf.batches([np.array([999]), np.array([0])]))
    finally:
        pf.close()
    assert {t.ident for t in threading.enumerate() if t.name.startswith('biel-v3-read')} <= before


def test_loss_sampling_is_original_and_validation_fixed(case):
    trainer, _, _, _, cfg = case
    a = trainer.batch_gen(cfg['seed'], 0, 2, True).get_state()
    b = trainer.batch_gen(cfg['seed'], 17, 2, True).get_state()
    assert torch.equal(a, b)
    assert not torch.equal(trainer.batch_gen(cfg['seed'], 0, 2, False).get_state(),
                           trainer.batch_gen(cfg['seed'], 1, 2, False).get_state())
