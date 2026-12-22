"""Synthetic CPU checks. Run only through the parent's _gated_run admission.

No teacher corpus, GPU, timing benchmark or paid resource is needed. Spawn
helpers stay at module scope; importing this module does not import the model.
"""
from concurrent.futures.process import BrokenProcessPool
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np
import pytest

import prefetch as PF
from tensor_store import BIG, TeacherFieldView, load_tensors


def _raw_tensors(n=11):
    tensors = {k: np.arange(n * 4, dtype=np.int32).reshape(n, 4) for k in PF.BATCH_FIELDS}
    tensors['e_cell'] = np.ones((n, 4), bool)
    return tensors


def _reordered_read(rows, inline, teachers):
    # Force batch 1 to finish its read before batch 0, without timing assumptions.
    marker = Path(os.environ['BIEL_PREFETCH_TEST_MARKER'])
    if rows[0] == 0:
        deadline = time.monotonic() + 15
        while not marker.exists():
            if time.monotonic() > deadline:
                raise RuntimeError('second reader did not run concurrently')
            time.sleep(.01)
    raw = PF._read_batch(rows, inline, teachers)
    if rows[0] == 2:
        marker.write_text('read second batch')
    raw['worker_pid'] = np.array([os.getpid()])
    raw['worker_threads'] = np.array([int(os.environ[k]) for k in PF._THREAD_ENV])
    raw['worker_cuda_hidden'] = np.array([os.environ.get('CUDA_VISIBLE_DEVICES') == ''])
    return raw


def _failed_read(rows, inline, teachers):
    raise ValueError('synthetic worker read failed')


def _crashed_read(rows, inline, teachers):
    os._exit(19)


def _children():
    return {p.pid for p in mp.active_children()}


def test_parallel_reordering_exact_rows_bounds_and_worker_environment(tmp_path, monkeypatch):
    tensors = _raw_tensors()
    order = np.array([1, 0, 3, 2, 6, 4, 5, 8, 7, 10, 9])
    monkeypatch.setenv('BIEL_PREFETCH_TEST_MARKER', str(tmp_path / 'second-read'))
    monkeypatch.setattr(PF, '_read_batch', _reordered_read)
    before_env = {k: os.environ.get(k) for k in (*PF._THREAD_ENV, 'CUDA_VISIBLE_DEVICES')}
    before_children = _children()
    observed = []
    with PF.BatchPrefetch(tensors, workers=2, depth=3) as reader:
        for ii, raw in reader.batches(order, 2):
            assert reader.pending_count <= 2
            assert raw['worker_pid'][ii][0] != os.getpid()
            assert (raw['worker_threads'][ii] == 1).all()
            assert raw['worker_cuda_hidden'][ii].all()
            for key in PF.BATCH_FIELDS:
                np.testing.assert_array_equal(raw[key][ii], tensors[key][ii])
                assert type(raw[key][ii]) is np.ndarray
            observed.extend(ii.tolist())
    expected = np.concatenate([np.sort(order[s:s + 2]) for s in range(0, len(order), 2)])
    assert observed == expected.tolist()
    assert sorted(observed) == list(range(len(order)))
    assert before_env == {k: os.environ.get(k) for k in before_env}
    assert _children() <= before_children


@pytest.mark.parametrize('workers', [0, 2])
@pytest.mark.parametrize('order,cursor,error', [
    ([0, 1, 0], 0, 'duplicate'),
    ([0, 0], 0, 'duplicate'),
    ([-1, 2], 0, 'out of range'),
    ([0, 11], 0, 'out of range'),
    ([0., 1.], 0, 'integer array'),
    ([[0, 1]], 0, 'one-dimensional'),
    (0, 0, 'one-dimensional'),
    ([0, 1, 2], 1, 'batch boundary'),
    ([0, 1, 2], 4, 'cursor'),
])
def test_invalid_plans_fail_before_dispatch(workers, order, cursor, error):
    with PF.BatchPrefetch(_raw_tensors(), workers=workers) as reader:
        with pytest.raises(ValueError, match=error):
            list(reader.batches(np.array(order), 2, cursor=cursor))
        assert reader._pool is None


@pytest.mark.parametrize('cfg', [dict(prefetch_workers=-1), dict(prefetch_workers=9),
                                dict(prefetch_workers=1.5), dict(prefetch_workers=True),
                                dict(prefetch_batches=0), dict(prefetch_batches=9)])
def test_invalid_config_is_rejected(cfg):
    with pytest.raises(ValueError, match='prefetch_'):
        PF.prefetch_options(cfg)


def test_default_is_original_input_and_no_pool():
    tensors = _raw_tensors()
    assert PF.prefetch_options({}) == dict(workers=0, depth=2)
    with PF.BatchPrefetch(tensors) as reader:
        assert all(raw is tensors for _, raw in reader.batches(np.array([2, 0, 1]), 2))
        assert reader._pool is None


def test_bounded_selection_and_discarded_reads_resume_at_consumed_cursor():
    class Tracked(np.ndarray):
        def __getitem__(self, rows):
            selected.append(np.asarray(rows).tolist())
            return super().__getitem__(rows)

    tensors = _raw_tensors()
    selected = []
    tensors['atom_ids_raw'] = tensors['atom_ids_raw'].view(Tracked)
    order = np.array([5, 1, 8, 3, 2, 7, 0, 6, 4, 10, 9])
    before = _children()
    with PF.BatchPrefetch(tensors, workers=2, depth=3) as reader:
        stream = reader.batches(order, 2)
        first, raw = next(stream)
        assert first.tolist() == [1, 5]
        assert selected == [[1, 5], [3, 8], [2, 7]]
        assert reader.pending_count == 2
        with pytest.raises(ValueError, match='row order changed'):
            raw['atom_act'][first[::-1]]
        reader.close()
        stream.close()
        assert reader.closed and reader.pending_count == 0
    assert _children() <= before
    # The submitted cursor was 6; the consumed cursor is only 2.
    with PF.BatchPrefetch(tensors, workers=2, depth=1) as reader:
        rest = [ii.tolist() for ii, _ in reader.batches(order, 2, cursor=2)]
        assert list(reader.batches(order, 2, cursor=len(order))) == []
    assert rest == [[3, 8], [2, 7], [0, 6], [4, 10], [9]]


def test_explicit_close_cannot_restart_workers():
    with PF.BatchPrefetch(_raw_tensors(), workers=1) as reader:
        stream = reader.batches(np.arange(11), 2)
        next(stream)
        reader.close()
        assert list(stream) == [] and reader._pool is None
        with pytest.raises(RuntimeError, match='closed'):
            next(reader.batches(np.arange(11), 2))


@pytest.mark.parametrize('read,error,match', [
    (_failed_read, ValueError, 'synthetic worker read failed'),
    (_crashed_read, BrokenProcessPool, ''),
])
def test_worker_failure_propagates_and_closes(read, error, match, monkeypatch):
    before = _children()
    monkeypatch.setattr(PF, '_read_batch', read)
    reader = PF.BatchPrefetch(_raw_tensors(), workers=2, depth=3)
    with pytest.raises(error, match=match):
        list(reader.batches(np.arange(11), 2))
    assert reader.closed and reader.pending_count == 0 and reader._pool is None
    reader.close()  # idempotent
    assert _children() <= before


@pytest.fixture
def model_case():
    import torch
    import train_cloud as TC
    source = Path(__file__).resolve().parents[3] / 'graph_pipeline/attention_lane/place_model'
    if not source.exists():
        source = Path(__file__).resolve().parents[1] / 'source/place_model'
    TR, M, _, _ = TC.import_model(source)
    from tests_place_model import synthetic_tensors
    torch.set_num_threads(1)
    M.set_grid(8)
    tensors, _ = synthetic_tensors(12, seed=87)
    # Populate all 64 coefficients, including a distinct nonzero second half.
    ids = tensors['atom_ids_raw']
    tensors['atom_ids_raw'] = np.concatenate([ids, np.where(ids >= 0, ids + 400, -1)], axis=-1)
    acts = tensors['atom_act']
    tensors['atom_act'] = np.concatenate([acts, acts * np.float32(.375)], axis=-1)
    cfg = dict(TR.DEFAULT_CFG, d=16, layers=1, batch=3, epochs=2, patience=8,
               stop_rule='v2', min_delta=.001, seed=11)
    return TC, TR, tensors, np.array([7, 0, 5, 3, 6, 1, 4, 2]), np.array([11, 8, 10, 9]), cfg, source


def _file_tensors(root, tensors, lazy=False):
    root.mkdir()
    spec, index, archives = {}, [], [{}, {}]
    for key, value in tensors.items():
        if lazy and key in BIG:
            spec[key] = dict(kind='teacher_checkpoint_view', index='index.json')
        else:
            np.save(root / (key + '.npy'), value)
            spec[key] = key + '.npy'
    if lazy:
        for i in range(len(tensors['e_cell'])):
            name, row = f'teacher-{i % 2}.npz', 100 - i
            index.append(dict(file=name, array_row=row))
            prefix = str(row) + '/'
            for key, archive_key in BIG.items():
                archives[i % 2][prefix + archive_key] = tensors[key][i]
            support = np.where(tensors['e_cell'][i], .5, .499).astype(np.float32)
            archives[i % 2][prefix + 'support33'] = support
        for i, archive in enumerate(archives):
            np.savez(root / f'teacher-{i}.npz', **archive)
        (root / 'index.json').write_text(json.dumps(index))
    (root / 'tensors.json').write_text(json.dumps(spec))
    return load_tensors(root)


@pytest.mark.parametrize('lazy', [False, True])
def test_raw_and_original_collator_parity_memmaps_lazy_archives_all64(model_case, tmp_path, lazy):
    import torch
    TC, TR, tensors, tr, va, _, _ = model_case
    tensors = _file_tensors(tmp_path / 'tensors', tensors, lazy=lazy)
    vocab = TC.fit_vocab(TR, tensors, tr)
    order = np.r_[tr, va]
    torch_state = torch.get_rng_state().clone()
    numpy_state = np.random.get_state()
    with PF.BatchPrefetch(tensors, workers=2, depth=3) as reader:
        assert reader.files and not reader.inline
        assert bool(reader.teachers) == lazy
        for ii, raw in reader.batches(order, 5):
            for key in PF.BATCH_FIELDS:
                np.testing.assert_array_equal(raw[key][ii], tensors[key][ii])
                assert raw[key][ii].dtype == tensors[key][ii].dtype
            assert raw['atom_act'][ii].shape[-1] == 64
            assert np.any(raw['atom_act'][ii][..., 32:] > 0)
            expected = TR.batch_tensors(tensors, ii, vocab, torch.device('cpu'))
            actual = TR.batch_tensors(raw, ii, vocab, torch.device('cpu'))
            for key in expected:
                torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0, equal_nan=True)
    assert torch.equal(torch.get_rng_state(), torch_state)
    current_numpy = np.random.get_state()
    assert current_numpy[0] == numpy_state[0] and current_numpy[2:] == numpy_state[2:]
    np.testing.assert_array_equal(current_numpy[1], numpy_state[1])


def test_sliced_and_fortran_memmaps_keep_rows_and_offsets(tmp_path):
    tensors = _raw_tensors()
    np.save(tmp_path / 'field.npy', np.arange(52).reshape(13, 4))
    tensors['atom_act'] = np.load(tmp_path / 'field.npy', mmap_mode='r')[1:12]
    np.save(tmp_path / 'fortran.npy', np.asfortranarray(np.arange(44).reshape(11, 4)))
    tensors['al_q'] = np.load(tmp_path / 'fortran.npy', mmap_mode='r')
    with PF.BatchPrefetch(tensors, workers=1) as reader:
        assert 'atom_act' in reader.inline and 'al_q' in reader.files
        for ii, raw in reader.batches(np.array([10, 1, 5]), 2):
            for key in ('atom_act', 'al_q'):
                np.testing.assert_array_equal(raw[key][ii], tensors[key][ii])


def test_missing_teacher_archive_propagates(tmp_path):
    tensors = _raw_tensors()
    tensors['al_q'] = TeacherFieldView(tmp_path, [dict(file='missing.npz', array_row=0)] * 11, 'al_q')
    with PF.BatchPrefetch(tensors, workers=1) as reader:
        with pytest.raises(FileNotFoundError, match='missing.npz'):
            list(reader.batches(np.arange(11), 2))
        assert reader.closed


def _assert_training_equal(left, right):
    import torch
    a, va, sa = left
    b, vb, sb = right
    np.testing.assert_array_equal(va.atoms, vb.atoms)
    for key in a.state_dict():
        assert torch.equal(a.state_dict()[key], b.state_dict()[key]), key
    for key in ('curves', 'best_epoch', 'best_loss', 'batches', 'epoch', 'stopped_by',
                'numpy_rng', 'val_rng'):
        assert sa[key] == sb[key], key
    assert torch.equal(sa['torch_rng'], sb['torch_rng'])
    # The final optimizer and latest model must match, not just the best export.
    for key in sa['model']:
        assert torch.equal(sa['model'][key], sb['model'][key]), key
    assert sa['optimizer']['param_groups'] == sb['optimizer']['param_groups']
    for param, values in sa['optimizer']['state'].items():
        for key, value in values.items():
            other = sb['optimizer']['state'][param][key]
            assert torch.equal(value, other) if torch.is_tensor(value) else value == other


@pytest.mark.parametrize('stop', [1, 3, 4, 5])
def test_training_parity_and_resume_in_train_val_and_boundaries(model_case, tmp_path, stop, monkeypatch):
    import torch
    TC, TR, tensors, tr, va, cfg, source = model_case
    tensors = _file_tensors(tmp_path / 'tensors', tensors, lazy=True)
    calls = []
    collate = TR.batch_tensors

    def record_collate(T, ii, *args, **kwargs):
        calls.append((os.getpid(), ii.tolist()))
        return collate(T, ii, *args, **kwargs)

    monkeypatch.setattr(TR, 'batch_tensors', record_collate)
    kw = dict(T=tensors, train_rows=tr, val_rows=va, source=source,
              input_identity='synthetic-all64', log=lambda *a, **k: None)
    serial = TC.fit(**kw, cfg=cfg, out=tmp_path / 'serial')
    serial_calls = calls[:]
    calls.clear()
    parallel_cfg = dict(cfg, prefetch_workers=2, prefetch_batches=3)
    assert TC.fit(**kw, cfg=parallel_cfg, out=tmp_path / 'resume', stop_after_batches=stop) is None
    saved = torch.load(tmp_path / 'resume/latest.pt', weights_only=False)
    progress = json.loads((tmp_path / 'resume/progress.json').read_text())
    assert saved['cfg'] == parallel_cfg and saved['mode'] == 'full' and saved['grid'] == 8
    np.testing.assert_array_equal(saved['vocab_atoms'], serial[1].atoms)
    assert saved['done'] is False
    assert progress['done'] is False and progress['wall_seconds'] >= 0
    assert progress['batches'] == saved['batches'] == stop
    assert progress['phase'] == saved['phase'] == ('train' if stop <= 3 else 'val')
    assert progress['cursor'] == saved['cursor'] == {1: 3, 3: 8, 4: 3, 5: 4}[stop]
    assert progress['total_rows'] == (len(tr) if stop <= 3 else len(va))
    assert progress['row_counts'] == dict(train=8, val=4)
    assert progress['binding'] == saved['binding']
    assert json.loads((tmp_path / 'resume/status.json').read_text())['status'] == 'checkpointed'
    assert not (tmp_path / 'resume/full_model.pt').exists()
    resumed = TC.fit(**kw, cfg=parallel_cfg, out=tmp_path / 'resume')
    _assert_training_equal(serial, resumed)
    assert calls == serial_calls
    assert all(pid == os.getpid() for pid, _ in calls)
    # 3 train batches and 2 validation batches per epoch, including both tails.
    for start in range(0, len(calls), 5):
        assert sorted(i for _, rows in calls[start:start + 3] for i in rows) == sorted(tr)
        assert sorted(i for _, rows in calls[start + 3:start + 5] for i in rows) == sorted(va)
    done = json.loads((tmp_path / 'resume/progress.json').read_text())
    assert done['done'] is True and done['wall_seconds'] >= progress['wall_seconds']


def test_sigterm_saves_export_metadata_without_marking_convergence(model_case, tmp_path, monkeypatch):
    import signal
    import torch
    TC, TR, tensors, tr, va, cfg, source = model_case
    cfg = dict(cfg, prefetch_workers=2, prefetch_batches=2)
    kw = dict(T=tensors, train_rows=tr, val_rows=va, cfg=cfg, source=source,
              input_identity='sigterm-all64', log=lambda *a, **k: None)
    whole = TC.fit(**kw, out=tmp_path / 'whole')
    collate, count = TR.batch_tensors, [0]

    def terminate_after_validation(*args, **kwargs):
        count[0] += 1
        if count[0] == 6:  # Epoch 1, after a completed epoch-0 validation.
            os.kill(os.getpid(), signal.SIGTERM)
        return collate(*args, **kwargs)

    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1)}
    monkeypatch.setattr(TR, 'batch_tensors', terminate_after_validation)
    assert TC.fit(**kw, out=tmp_path / 'interrupted') is None
    saved = torch.load(tmp_path / 'interrupted/latest.pt', weights_only=False)
    assert not saved['done'] and saved['epoch'] == 1 and saved['cursor'] == 3
    assert saved['best_epoch'] == 0 and saved['best_state'] is not None
    assert saved['cfg'] == cfg and saved['mode'] == 'full' and saved['grid'] == 8
    np.testing.assert_array_equal(saved['vocab_atoms'], whole[1].atoms)
    assert all(signal.getsignal(sig) == handler for sig, handler in handlers.items())
    monkeypatch.setattr(TR, 'batch_tensors', collate)
    resumed = TC.fit(**kw, out=tmp_path / 'interrupted')
    _assert_training_equal(whole, resumed)


def test_each_checkpoint_atomically_reports_consumed_progress(model_case, tmp_path, monkeypatch):
    import torch
    TC, _, tensors, tr, va, cfg, source = model_case
    cfg = dict(cfg, epochs=1, prefetch_workers=2, prefetch_batches=3)
    reports = []
    save_json = TC.save_json

    def record_progress(path, obj):
        if Path(path).name == 'progress.json':
            saved = torch.load(tmp_path / 'latest.pt', weights_only=False)
            assert obj['batches'] == saved['batches']
            assert obj['cursor'] == saved['cursor']
            assert obj['wall_seconds'] == saved['wall_seconds']
            reports.append(dict(obj))
        save_json(path, obj)
        assert not Path(str(path) + '.tmp').exists()

    monkeypatch.setattr(TC, 'save_json', record_progress)
    TC.fit(tensors, tr, va, cfg, source, tmp_path, 'progress-all64',
           checkpoint_seconds=0, log=lambda *a, **k: None)
    assert [(p['phase'], p['cursor']) for p in reports[:5]] == [
        ('train', 3), ('train', 6), ('train', 8), ('val', 3), ('val', 4)]
    assert [p['batches'] for p in reports] == [1, 2, 3, 4, 5, 5, 5]
    assert not any(p['done'] for p in reports[:-1]) and reports[-1]['done']
    assert [p['wall_seconds'] for p in reports] == sorted(p['wall_seconds'] for p in reports)


@pytest.mark.parametrize('changed', ['cfg', 'prefetch.py', 'tensor_store.py'])
def test_resume_binds_prefetch_config_and_reader_sources(model_case, tmp_path, monkeypatch, changed):
    TC, _, tensors, tr, va, cfg, source = model_case
    cfg = dict(cfg, prefetch_workers=2, prefetch_batches=2)
    kw = dict(T=tensors, train_rows=tr, val_rows=va, cfg=cfg, source=source,
              input_identity='binding-all64', out=tmp_path, log=lambda *a, **k: None)
    assert TC.fit(**kw, stop_after_batches=1) is None
    if changed == 'cfg':
        kw['cfg'] = dict(cfg, prefetch_batches=3)
    else:
        original_sha = TC.sha
        monkeypatch.setattr(TC, 'sha', lambda p: 'changed-reader-source' if Path(p).name == changed else original_sha(p))
    with pytest.raises(ValueError, match='binding changed'):
        TC.fit(**kw)
