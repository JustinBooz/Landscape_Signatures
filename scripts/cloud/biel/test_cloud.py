"""Migration engineering checks; CPU/synthetic, not landscape validation."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest
import torch
from common import save_json, sha, verified_manifest
from prepare import tensor_identity
from train_cloud import fit, fit_vocab, import_model

SOURCE = Path(__file__).resolve().parents[3] / 'graph_pipeline/attention_lane/place_model'
if not SOURCE.exists():
    SOURCE = Path(__file__).resolve().parents[1] / 'source/place_model'
TR, M, _, _ = import_model(SOURCE)
from tests_place_model import synthetic_tensors
from eval2 import train2
torch.set_num_threads(1)


@pytest.fixture
def case():
    M.set_grid(8)
    T, _ = synthetic_tensors(12, seed=87)
    cfg = dict(TR.DEFAULT_CFG, d=16, layers=1, batch=2, epochs=3, patience=8,
               stop_rule='v2', min_delta=.001, seed=11)
    return T, np.arange(8), np.arange(8, 12), cfg


def test_streamed_vocabulary_matches_original_and_never_fits_validation(case):
    T, tr, va, _ = case
    T['atom_ids_raw'][va] = 32767
    a = fit_vocab(TR, T, tr, chunk=3)
    b = TR.VocabMap(T['atom_ids_raw'][tr], T['e_cell'][tr])
    assert np.array_equal(a.atoms, b.atoms)
    assert 32767 not in a.atoms


@pytest.mark.parametrize('stop', [2, 5, 6])
def test_minibatch_resume_matches_uninterrupted_and_reference(case, tmp_path, stop):
    T, tr, va, cfg = case
    kwargs = dict(T=T, train_rows=tr, val_rows=va, cfg=cfg, source=SOURCE,
                  input_identity='synthetic-v1', log=lambda *a, **k: None)
    whole, _, state = fit(**kwargs, out=tmp_path / 'whole')
    assert fit(**kwargs, out=tmp_path / 'resume', stop_after_batches=stop) is None
    resumed, _, rec = fit(**kwargs, out=tmp_path / 'resume')
    reference, _, refrec = train2.train_condition(T, tr, va, cfg, torch.device('cpu'), log=lambda *a: None)
    for k in whole.state_dict():
        assert torch.equal(whole.state_dict()[k], resumed.state_dict()[k]), k
        assert torch.equal(whole.state_dict()[k], reference.state_dict()[k]), k
    assert state['curves'] == rec['curves']
    assert rec['best_epoch'] == refrec['best_epoch']
    status = json.loads((tmp_path / 'resume/status.json').read_text())
    assert status['empirical_validation'] == status['human_validation'] == 'not_run'
    saved = torch.load(tmp_path / 'resume/full_model.pt', weights_only=False)
    assert np.array_equal(saved['vocab_atoms'], fit_vocab(TR, T, tr).atoms)


def test_resume_refuses_changed_binding(case, tmp_path):
    T, tr, va, cfg = case
    kw = dict(T=T, train_rows=tr, val_rows=va, cfg=cfg, source=SOURCE,
              out=tmp_path, input_identity='original', log=lambda *a, **k: None)
    assert fit(**kw, stop_after_batches=1) is None
    kw['input_identity'] = 'new-dictionary-or-data'
    with pytest.raises(ValueError, match='binding changed'): fit(**kw)
    kw['input_identity'] = 'original'; kw['cfg'] = dict(cfg, lr=.2)
    with pytest.raises(ValueError, match='binding changed'): fit(**kw)


def test_frozen_partition_joins_by_identity_and_rejects_missing_or_duplicates():
    p = pd.DataFrame({'global_index': [3, 1, 2], 'split': ['test', 'train', 'val']})
    ordered = tensor_identity(p, np.array([1, 2, 3]))
    assert ordered.split.tolist() == ['train', 'val', 'test']
    with pytest.raises(ValueError): tensor_identity(p, np.array([1, 2]))
    with pytest.raises(ValueError): tensor_identity(p, np.array([1, 1, 2]))


def test_relocation_and_changed_bytes_require_fresh_verification(tmp_path):
    p = tmp_path / 'array.bin'; p.write_bytes(b'1234')
    save_json(tmp_path / 'manifest.json', dict(status='complete', files={'array.bin': dict(bytes=4, sha256=sha(p))}))
    with pytest.raises(ValueError, match='verify.py'): verified_manifest(tmp_path)
    verified_manifest(tmp_path, full=True); verified_manifest(tmp_path)
    p.write_bytes(b'4321')
    with pytest.raises(ValueError): verified_manifest(tmp_path)
    with pytest.raises(ValueError, match='checksum'): verified_manifest(tmp_path, full=True)


def test_no_train_val_overlap(case, tmp_path):
    T, tr, va, cfg = case
    with pytest.raises(ValueError, match='overlapping'):
        fit(T, tr, tr, cfg, SOURCE, tmp_path, 'synthetic')


def test_early_stopping_survives_resume(case, tmp_path):
    T, tr, va, cfg = case
    cfg = dict(cfg, epochs=10, patience=1, min_delta=100.)
    kw = dict(T=T, train_rows=tr, val_rows=va, cfg=cfg, source=SOURCE,
              input_identity='stop-fixture', log=lambda *a, **k: None)
    _, _, whole = fit(**kw, out=tmp_path / 'whole')
    assert fit(**kw, out=tmp_path / 'resume', stop_after_batches=7) is None
    _, _, resumed = fit(**kw, out=tmp_path / 'resume')
    assert whole['epoch'] == resumed['epoch'] == 2
    assert whole['stopped_by'] == resumed['stopped_by'] == 'patience'
    assert whole['curves'] == resumed['curves']


def test_epoch_pause_resumes_without_recipe_change(case,tmp_path):
    T,tr,va,cfg=case
    kw=dict(T=T,train_rows=tr,val_rows=va,cfg=cfg,source=SOURCE,input_identity='epoch-test',log=lambda *a,**k:None)
    whole,_,_=fit(**kw,out=tmp_path/'whole')
    assert fit(**kw,out=tmp_path/'paused',stop_after_epochs=1) is None
    assert json.loads((tmp_path/'paused/status.json').read_text())['epochs_run']==1
    resumed,_,_=fit(**kw,out=tmp_path/'paused')
    for k in whole.state_dict():assert torch.equal(whole.state_dict()[k],resumed.state_dict()[k])
