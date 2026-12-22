"""Exact checkpoint recovery of the actual fit loop with process readers."""
import json
import pytest
import torch

import train_v3_local as L
from test_v3_cloud import case, _kw, _assert_equal


@pytest.mark.parametrize('stop', [2, 4, 5])
def test_process_full_fit_exact_resume_including_partial_first_batch(case, tmp_path, monkeypatch, stop):
    monkeypatch.setenv('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    kw = dict(_kw(case), workers=2)
    whole = L.fit(**kw, out=tmp_path/'whole')
    assert L.fit(**kw, out=tmp_path/'resume', stop_after_batches=stop) is None
    resumed = L.fit(**kw, out=tmp_path/'resume')
    _assert_equal(whole, resumed)
    binding = json.loads((tmp_path/'resume/binding.json').read_text())
    backend = binding['identity']['local_process_adapter']['backend']
    assert backend['deterministic_algorithms'] is True
    assert binding['identity']['local_process_adapter']['batch_capacity'] == 2


def test_backend_binding_refuses_incompatible_resume(case, tmp_path, monkeypatch):
    monkeypatch.setenv('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    kw = dict(_kw(case), workers=2, out=tmp_path/'fit')
    assert L.fit(**kw, stop_after_batches=1) is None
    old = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = not old
        with pytest.raises(ValueError, match='RESUME REFUSED'):
            L.fit(**kw)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old
