"""Import accepted cloud work without refitting or weakening its identity checks."""
import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from explanatory_axes.multilevel import geographic as G, geo_route as R, geo_large as LG
from explanatory_axes.multilevel import geo_rowkernel_fused as RK
from explanatory_axes.multilevel.store import atomic_json, fast_identity, digest, StageRefused
from .test_fit import lab
from .test_geographic import lab_fit_setup


@pytest.fixture
def isolated(monkeypatch):
    monkeypatch.setattr(R, 'DEFAULT_RESULT_ROOTS', ())
    monkeypatch.delenv('GEO_LARGE_RESULT_ROOTS', raising=False)
    R._INDEX.clear()
    yield
    R._INDEX.clear()


def artifact(root, identity):
    root.mkdir(parents=True, exist_ok=True)
    (root / 'heads.pt').write_bytes(b'bound-head')
    np.save(root / 'G.npy', np.array([1., 2.]))
    r = dict(identity=identity, solver_status='converged', solver_converged=True, G_all_known=1.5,
             verification=dict(passed=True, streamed_residual=1e-13, objective_gap=0.),
             files={k: fast_identity(root / name) for k, name in [('head', 'heads.pt'), ('losses', 'G.npy')]})
    atomic_json(root / 'result.json', r)
    return r


def test_rejects_unaccepted_corrupt_and_foreign_results(tmp_path, isolated):
    ident = dict(training={'mask': 'retained'}, selection={'split': 'selection'}, ridge=.01, prior=None)
    root = tmp_path / 'fits' / 'one'
    original = artifact(root, ident)
    index = R.result_index([str(tmp_path)])
    assert R.find_result(index, ident) == root
    for change in [dict(solver_converged=False), dict(solver_status='numerically_incomplete'),
                   dict(verification=dict(passed=True, streamed_residual=float('nan'), objective_gap=0.)),
                   dict(verification=dict(passed=True, streamed_residual=1e-6, objective_gap=0.)),
                   dict(verification=dict(passed=False, streamed_residual=1e-13, objective_gap=0.))]:
        atomic_json(root / 'result.json', dict(original, **change))
        assert R.find_result(index, ident) is None
    atomic_json(root / 'result.json', original)
    assert R.find_result(index, dict(ident, ridge=.1)) is None
    assert R.find_result(index, dict(ident, prior={'different': True})) is None
    p = root / 'heads.pt'
    st = p.stat()
    p.write_bytes(b'wrong-head')              # same size AND same timestamp
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert R.find_result(index, ident) is None


def test_reviewed_route_has_explicit_allowlist():
    route = LG.route_identity(precision='mixed')
    route['row_kernel'] = RK.identity()
    ident = dict(training={}, large_route=route)
    assert R.reviewed_route(ident)
    for field, value in [('code', 'unreviewed'), ('features_code', 'different'),
                         ('inner_tol', .01), ('row_kernel', {'code': 'unreviewed'}),
                         ('precision', {'policy': 'float16'}), ('compact_csr', 'unreviewed')]:
        changed = copy.deepcopy(ident)
        changed['large_route'][field] = value
        assert not R.reviewed_route(changed), field
    old = copy.deepcopy(ident)
    old['large_route']['code'] = '2f72f796de41e92a89ca365ce5249da561c71d8234beed8ef361e780678c4436'
    old['large_route']['preconditioner'] = 'kronecker-G0'
    old['large_route'].pop('precision')
    old['large_route'].pop('row_kernel')
    assert R.reviewed_route(old)


def test_coupled_route_binds_all_implementation_fields():
    from explanatory_axes.multilevel import geo_multi_fit as MF
    route = dict(MF.code_identity(), cap=100, block_elems=16384)
    assert R.reviewed_route(dict(large_route=route))
    for field in ('code', 'runtime', 'large', 'solver', 'row_code', 'compact_csr', 'row_kernel', 'precision'):
        assert not R.reviewed_route(dict(large_route=dict(route, **{field: 'unreviewed'}))), field
    for cap in (0, -1, 1.5, True, R.H.STATS_CYCLES + 1):
        assert not R.reviewed_route(dict(large_route=dict(route, cap=cap)))


@pytest.mark.parametrize('features,ranks,prior', [([1, 2], [1, 1], None), ([1], [4], None), ([1], [2], object())])
def test_large_coupled_dispatch_and_admission(tmp_path, monkeypatch, isolated, features, ranks, prior):
    from explanatory_axes.multilevel import geo_multi_fit as MF
    monkeypatch.setenv('GEO_LARGE_LOCAL', '1')
    monkeypatch.setattr(G, 'fit_identity', lambda *a, **kw: {})
    monkeypatch.setattr(R.H, 'HeadProblem', lambda *a, **kw: object())
    monkeypatch.setattr(R.H, 'dense_plan', lambda *a: dict(route='cg', unknowns=500, features=100,
                                                        bytes=100 * 2**30, limit_bytes=20 * 2**30))
    seen = {}
    def invoke(*args, **kwargs):
        seen.update(kwargs)
        assert args[3:6] == (features, ranks, .01)
        return 'called'
    monkeypatch.setattr(MF, 'head_fit', invoke)
    state, training = SimpleNamespace(device='cpu'), SimpleNamespace(K=4)
    assert R.fit_any(None, state, training, training, features, ranks, .01, tmp_path/'fit', initial=prior, index={}) == 'called'
    assert seen['initial'] is prior
    def refuse(*args, **kwargs):
        raise MemoryError('aggregate reserve exceeded')
    monkeypatch.setattr(MF, 'head_fit', refuse)
    with pytest.raises(R.LargeRouteUnavailable, match='aggregate reserve exceeded'):
        R.fit_any(None, state, training, training, features, ranks, .01, tmp_path/'fit', initial=prior, index={})


def test_cloud_import_exact_features_and_dense_reuse(lab, monkeypatch, isolated):
    state, training, selection, _ = lab_fit_setup(lab)
    cloud = lab.tmp / 'cloud'
    feature_dir = cloud / 'features' / '15000.0'
    feature, admission = G.feature_for(lab.store, training, 15000., feature_dir)
    source = cloud / 'fits' / 'one'
    head, result, losses = G.head_fit(lab.store, state, training, selection, [feature], [4], .01, source)
    assert R.numerically_accepted(result)
    # Emulate files downloaded from another machine, preserving byte identities.
    for rec in result['files'].values():
        rec['path'] = '/workspace/remote/' + Path(rec['path']).name
    atomic_json(source / 'result.json', result)
    monkeypatch.setattr(R, 'DEFAULT_RESULT_ROOTS', (str(cloud),))
    imported, proof = R.feature_for_any(lab.store, training, 15000., lab.tmp / 'local_features', 'cpu')
    assert R.H.feature_identity(imported) == R.H.feature_identity(feature)
    assert proof == admission
    assert (lab.tmp / 'local_features' / 'features_adopted.json').exists()
    monkeypatch.setattr(G, 'head_fit', lambda *a, **kw: pytest.fail('completed cloud fit was recomputed'))
    target = lab.tmp / 'local_fit'
    target.mkdir()
    # Regression: copying by size alone could retain a different same-sized head.
    target.joinpath('heads.pt').write_bytes(b'x' * source.joinpath('heads.pt').stat().st_size)
    h, rec, loss = R.fit_any(lab.store, state, training, selection, [imported], [4], .01, target)
    assert rec['reused'] and rec['reuse_check']['where'] == 'local'
    np.testing.assert_array_equal(loss, losses)
    receipt = json.loads((target / 'adopted.json').read_text())
    assert receipt['original_identity'] == result['identity']
    assert receipt['files']['heads.pt']['local']['sha256'] == R.sha(target / 'heads.pt')
    assert json.loads((target / 'result.json').read_text()) == result  # source record kept unchanged
    # A big head keeps the cloud verification explicit instead of claiming a local run.
    monkeypatch.setattr(R, 'ADOPT_VERIFY_MAX_M', 0)
    monkeypatch.setattr(G, 'verify_fit', lambda *a, **kw: pytest.fail('unexpected large local verification'))
    _, deferred, _ = R.adopt(source, target, lab.store, state, training, [imported], .01,
                            expected_identity=result['identity'])
    assert deferred['reuse_check']['where'] == 'deferred'
    with pytest.raises(StageRefused):
        R.adopt(source, target, lab.store, state, training, [imported], .1,
                expected_identity=dict(result['identity'], ridge=.1))


def test_missing_large_result_stays_unsearched(tmp_path, monkeypatch, isolated):
    identity = dict(training={}, selection={}, features=[], ranks=[8], ridge=.01, prior=None)
    monkeypatch.setattr(G, 'fit_identity', lambda *a, **kw: identity)
    monkeypatch.setattr(R.H, 'HeadProblem', lambda *a, **kw: object())
    monkeypatch.setattr(R.H, 'dense_plan', lambda *a: dict(route='cg', unknowns=500, features=100,
                                                       bytes=100 * 2**30, limit_bytes=20 * 2**30))
    monkeypatch.delenv('GEO_LARGE_LOCAL', raising=False)
    with pytest.raises(R.LargeRouteUnavailable):
        R.fit_any(None, SimpleNamespace(device='cpu'), None, None, [], [8], .01, tmp_path / 'fit')
