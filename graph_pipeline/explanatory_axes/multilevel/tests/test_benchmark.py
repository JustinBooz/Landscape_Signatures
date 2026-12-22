"""benchmark.py on CPU: the timing fixture satisfies the model conventions; projection and ETA arithmetic; the archive
read measurement; the whole stage on the synth_data world with the real engine (well-formed benchmark.json with
projections, reference path == fast path, a valid receipt, the provenance of a stored basis); the production order
(accumulate -> benchmark -> spectra) keeps the benchmark receipt valid; an out-of-memory configuration is recorded, not
fatal."""
import json
import os
from types import SimpleNamespace

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
import numpy as np
import pandas as pd
import pytest
import torch

from explanatory_axes.multilevel import benchmark as BM, config as C, moments as M
from explanatory_axes.multilevel.store import sha
from .test_moments import synth_pipeline

torch.set_num_threads(4)
CPU = torch.device('cpu')


def test_fixture_conventions():
    pi = np.zeros(64)
    pi[[0, 3, 7, 9, 40, 63]] = [0.1, 0.2, 0.3, 0.15, 0.05, 0.2]
    B = BM.constrained_B(pi, 6, 3, 'unit')
    r = BM.constraint_residual(pi, B)
    assert r['mean'] < 1e-12 and r['whitening'] < 1e-12 and np.all(B[pi == 0] == 0)
    assert np.array_equal(B, BM.constrained_B(pi, 6, 3, 'unit')) and BM.constrained_B(pi, 6, 0, 'unit').shape == (64, 6, 0)
    W = BM.orthonormal(40, 5, 'unit')
    assert np.abs(W.T @ W - np.eye(5)).max() < 1e-13 and np.array_equal(W, BM.orthonormal(40, 5, 'unit'))
    v = pd.DataFrame(dict(global_index=[3, 5, 9], s25_query_bits=np.array([1, 6, 0], np.uint64)))
    assert BM.query_bits(v, np.array([5, 9])).tolist() == [6, 0] and BM.query_bits(v[['global_index']], [3]) is None


def test_projection_and_eta_arithmetic():
    A = BM.assumptions(SimpleNamespace())
    cfg = dict(H=8, Q=2, pass_s=2.0, T_eval_s=1.0, S_eval_s=0.5, view_solve_s=0.25, inner_s=0.1)
    counts = dict(dev=dict(tokens=1000, nnz=6000), fit=dict(tokens=10000, nnz=60000),
                  selection=dict(views=50, captures=40, tokens=2000, nnz=12000),
                  calibration=dict(tokens=2000, nnz=12000), test=dict(tokens=3000, nnz=18000),
                  corpus=dict(records=500, tokens=20000, nnz=120000))
    conv, sub, flat = dict(seconds_per_token=1e-4), dict(seconds_per_token=1e-5), dict(bytes_per_nnz=4.0, bytes_per_s=1e6)
    p = BM.project(cfg, 500, counts, conv, sub, flat, 64, A)
    assert np.isclose(p['dev_pass_s'], 2.0 / 500 * 1000 + 1000 * 1e-5)
    assert np.isclose(p['fit_read_s'], 60000 * 4 / 1e6) and np.isclose(p['fit_pass_s'], 2.0 / 500 * 10000 + 0.24)
    ev_sel = (1.0 + 0.5) / 500 * 2000 + 2000 * 1e-5
    assert np.isclose(p['eval_s']['selection'], ev_sel)
    assert np.isclose(p['eval_s']['test'], 1.5 / 500 * 3000 + 18000 * 4 / 1e6)
    assert np.isclose(p['development_trial_s']['typical'], 10 * (p['dev_pass_s'] + 0.1) + ev_sel)
    assert np.isclose(p['production_fit_s']['max'], 30 * (p['fit_pass_s'] + 0.1) + ev_sel)
    assert np.isclose(p['corpus_score_s'], 0.25 / 500 * 20000 + 120000 * 4 / 1e6)
    assert p['storage_bytes'] == dict(corpus_scores_f16=500 * 10 * 2, losses_per_trial=50 * 2 * 4 + 40 * 2 * 8,
                                      checkpoint=64 * 8 * 8 + 64 * 8 * 2 * 8)
    e = BM.eta_table([p], A)[0]
    assert np.isclose(e['development_fit']['trials_in_budget_typical'], 12 * 3600 / p['development_trial_s']['typical'])
    assert e['development_fit']['wall_h_bounded'] == {'1': 12.0, '2': 6.0}
    assert np.isclose(e['production_fit']['tier_a_h_typical'], 6 * p['production_fit_s']['typical'] / 3600)
    q = BM.project(cfg, 500, counts, conv, sub, None, 64, A)          # no archive read measured: compute only
    assert q['fit_read_s'] is None and np.isclose(q['fit_pass_s'], 2.0 / 500 * 10000)


def test_archive_read_on_synth_world(tmp_path):
    archive = pytest.importorskip('explanatory_axes.multilevel.archive')
    synth = pytest.importorskip('explanatory_axes.multilevel.synth_data')
    syn = synth.build(tmp_path / 'syn')
    flat = archive.open_flat(syn.archive, syn.mask_dir)
    bits = syn.usable_bits()
    rows = np.flatnonzero(bits != 0)
    v = pd.DataFrame(dict(global_index=rows.astype(np.int64), usable_bits=bits[rows].astype(np.uint64)))
    r = BM.archive_read(flat, v)
    sel = flat.part_of(rows) == r['part']
    ex = syn.expected(rows[sel], bits[rows][sel])
    assert r['rows'] == int(sel.sum()) and r['tokens'] == len(ex['tok_row']) and r['nnz'] == len(ex['idx'])
    assert r['bytes'] > 0 and r['bytes_per_s'] > 0 and r['bytes_per_nnz'] >= 2


@pytest.fixture
def staged(tmp_path, monkeypatch):
    """The synth world through moments.accumulate and moments.spectra (stage functions, CPU)."""
    S = synth_pipeline(tmp_path, monkeypatch)
    args = SimpleNamespace(device='cpu', card=None, threads=2, rebuild=False)
    M.run_accumulate(S.store, args)
    M.run_spectra(S.store, args)
    return S, args


def test_benchmark_stage_on_synth_world(staged):
    pytest.importorskip('explanatory_axes.multilevel.model')
    S, args = staged
    st = S.store
    res = BM.run(st, args)
    r = st.verify('benchmark')
    js = json.loads((st.out / 'benchmark' / 'benchmark.json').read_text())
    assert js['basis'] == 'development PCA basis (moments.spectra)' and js['device'] == 'cpu' and js['dim'] == 64
    assert [(c['H'], c['Q']) for c in js['configs']] == [(2, 1), (2, 2), (4, 1), (4, 2)] and js['failed'] == []
    for c in js['configs']:
        assert all(c[k] > 0 for k in ('pass_s', 'objective_s', 'T_eval_s', 'S_eval_s', 'view_solve_s', 'update_W_s',
                                      'update_W_joint_s', 'tokens_per_s'))
        assert c['fixture']['whitening'] < 1e-10 and c['fixture']['orthonormality'] < 1e-12
    assert js['fixed_statistics']['Sb_s'] > 0 and js['fixed_statistics']['data_stats_s'] > 0
    ref = js['reference']
    assert ref['J_rel_f64'] < 1e-10 and ref['theta_f64']['max_rel'] < 1e-10, ref        # algorithmic equivalence
    assert ref['J_rel'] < 1e-6 and ref['theta']['max_rel'] < 1e-5, ref                  # float32 token GEMMs
    assert len(js['projections']) == len(js['eta']) == 4 and js['archive_read']['nnz'] > 0
    assert js['counts']['test']['basis'].startswith('views from partitions_summary') and js['counts']['corpus']['records'] == 10
    for e in js['eta']:
        assert e['development_fit']['trial_h_typical'] > 0 and e['production_fit']['one_fit_h_typical'] > 0
        assert e['corpus_score_h'] > 0 and e['storage_gb']['checkpoint'] > 0
    assert js['assumptions']['budget_gpu_hours'] == 12.0 and 'projected' in js['labels']
    assert r['counts']['configs'] == 4 and r['counts']['failed'] == 0 and res['reference']['J_rel'] == ref['J_rel']
    prov, unit = js['basis_provenance'], json.loads((st.out / 'spectra' / 'eig_dev_cell.json').read_text())
    assert prov['unit_ident_sha'] == unit['ident_sha'] and prov['passes'] == unit['ident']['passes']
    assert prov['vectors']['sha256'] == sha(st.out / 'spectra' / 'eig_dev_cell_vectors.npy')
    assert prov['spectra_receipt_sha256'] == sha(st.receipt_path('moments.spectra')) and r['extra']['basis_provenance'] == prov


def test_production_order_keeps_benchmark_valid(tmp_path, monkeypatch):
    """The bench driver's order: accumulate -> benchmark (on the card) -> spectra (CPU). The benchmark then times a random
    orthonormal basis, records no basis provenance, and its receipt still verifies after spectra lands (review: making
    spectra an upstream of benchmark would leave its receipt unverifiable in this order)."""
    pytest.importorskip('explanatory_axes.multilevel.model')
    S = synth_pipeline(tmp_path, monkeypatch)
    st, args = S.store, SimpleNamespace(device='cpu', card=None, threads=2, rebuild=False)
    M.run_accumulate(st, args)
    res = BM.run(st, args)
    assert res['basis'] == 'random orthonormal (deterministic)' and res['basis_provenance'] is None and res['failed'] == []
    st.verify('benchmark')
    M.run_spectra(st, args)
    st.verify('benchmark')


def test_out_of_memory_is_recorded(staged, monkeypatch):
    model = pytest.importorskip('explanatory_axes.multilevel.model')
    S, args = staged
    real = model.pass_stats

    def oom(batches, state, *a, **k):
        if state.H == 4:
            raise torch.cuda.OutOfMemoryError('CUDA out of memory. Tried to allocate 8.00 GiB')
        return real(batches, state, *a, **k)
    monkeypatch.setattr(model, 'pass_stats', oom)
    res = BM.run(S.store, args)
    assert [(f['H'], f['Q']) for f in res['failed']] == [(4, 1), (4, 2)] and len(res['projections']) == 2
    with pytest.raises(ValueError):                                    # anything but an out-of-memory still raises
        monkeypatch.setattr(model, 'pass_stats', lambda *a, **k: (_ for _ in ()).throw(ValueError('bug')))
        BM.run(S.store, args)
