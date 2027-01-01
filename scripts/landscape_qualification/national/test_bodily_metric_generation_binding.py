"""Tiny versioned graph binding and failed-check receipt tests."""
import hashlib
import json

import numpy as np
import pytest

from scripts.landscape_qualification.national import bodily_metric_operator as metric


def tiny_graph(tmp_path):
    graph = tmp_path/'graph_v2'
    graph.mkdir()
    nodes = np.array([(41,), (42,), (43,)], dtype=[('node_id', '<i8')])
    segments = np.array([(0, 1, 1.0), (1, 2, 2.0)],
        dtype=[('u', '<i4'), ('v', '<i4'), ('length_m', '<f8')])
    np.save(graph/'nodes.npy', nodes)
    np.save(graph/'segments.npy', segments)
    manifest = graph/'manifest.json'
    manifest.write_text(json.dumps({'status':'complete','segments':2})+'\n')
    return graph, hashlib.sha256(manifest.read_bytes()).hexdigest()


def test_explicit_generation_uses_bound_graph(tmp_path):
    graph, sha = tiny_graph(tmp_path)
    out = tmp_path/'metric_v2'
    result = metric.run_full(out, graph=graph, graph_manifest_sha256=sha)
    assert result['status'] == 'complete'
    assert result['graph_binding']['manifest_sha256'] == sha
    assert result['source'] == str(graph/'segments.npy')
    assert result['original_node_table'] == str(graph/'nodes.npy')
    assert result['constant_check']['Q_constant_relative_error'] <= 1e-8
    assert result['seeded_check']['mass_solve']['converged']
    assert json.loads((out/'receipt.json').read_text())['status'] == 'complete'


def test_new_generation_requires_matching_registered_hash(tmp_path):
    graph, sha = tiny_graph(tmp_path)
    with pytest.raises(RuntimeError, match='requires registered'):
        metric.run_full(tmp_path/'missing', graph=graph)
    with pytest.raises(RuntimeError, match='SHA256 differs'):
        metric.run_full(tmp_path/'wrong', graph=graph,
                        graph_manifest_sha256='0'*64)
    assert not (tmp_path/'missing').exists()
    assert not (tmp_path/'wrong').exists()
    assert len(sha) == 64


def test_failed_constant_check_keeps_diagnostics(tmp_path, monkeypatch):
    graph, sha = tiny_graph(tmp_path)
    original = metric.Alpha2Action

    class WrongConstant(original):
        def __call__(self, x, **kwargs):
            return super().__call__(x, **kwargs) + 1e-5*np.ones_like(x)

    monkeypatch.setattr(metric, 'Alpha2Action', WrongConstant)
    out = tmp_path/'failed_check'
    result = metric.run_full(out, graph=graph, graph_manifest_sha256=sha)
    assert result['status'] == 'failed_metric_check'
    assert result['constant_check']['Q_constant_relative_error'] > 1e-8
    assert result['seeded_check']['mass_solve']['converged']
    assert json.loads((out/'receipt.json').read_text())['status'] == 'failed_metric_check'
