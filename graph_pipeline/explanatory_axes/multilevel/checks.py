"""Known-answer check (contract "Verification"; spec §12): the single suite run by `cli check`, on CPU and then on the
target card as the first step of a GPU segment.

Each invariant of the contract's list is mapped to its known-answer construction:
  engine   synth_engine.run_known_answers(device): tiny synthetic constructions of solver_engine_review.md 2.8, run on the
           requested device (CPU and CUDA must both pass);
  data     the synthetic data-path known answers of tests/test_archive.py, test_identity.py and test_moments.py (flat
           archive with row/cell-encoded atoms, duplicated exports, guards), run in-process with pytest on CPU;
  guard    the test-access guard refuses a planted read before the claims freeze and a second read;
  device   (cuda only) CPU and GPU agree on a real archive batch: view solve, pass statistics, T losses and the weighted
           Gram scatter of sparse_atom_full_gram.accumulate.
Writes out/check_<device>.json (every invariant, its sources, max deviations, pass/fail) and the 'check' receipt; any
failure refuses (exit 2) after the json is written.
"""
from __future__ import annotations
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from . import config as C
from .store import StageRefused, atomic_json, clean, log, require, MODULE_DIR

T = MODULE_DIR / 'tests'
INVARIANTS = [
    ('row and cell identity across shard boundaries and part reordering', [],
     ['test_archive.py::test_identity_across_part_boundaries', 'test_archive.py::test_part_reordering_and_request_splits',
      'test_archive.py::test_open_padding_and_parts']),
    ('fp16 bit view, not a numeric cast', [], ['test_archive.py::test_fp16_bits_decoded_by_view_not_cast']),
    ('sparse loss = dense loss', ['sparse_dense_loss'], []),
    ('support normalisation', ['support_normalisation'], ['test_archive.py::test_normalisation_and_usable_cell_filtering',
                                                          'test_identity.py::test_support_codes_zero_code_and_one_cell']),
    ('capture mass; a duplicated export adds none', [],
     ['test_identity.py::test_capture_mass_streams_and_guard',
      'test_identity.py::test_canonical_export_duplicates_and_alternate_renderings',
      'test_moments.py::test_view_mass_and_halves']),
    ('token-order invariance with attached positions, sensitivity without them', ['token_order'], []),
    ('masked-cell invariance', ['masked_cells'], ['test_archive.py::test_batch_cells_must_match_usable_bits']),
    ('kernel whitening, centring and omitted energy', ['kernel'], []),
    ('zero-geography inference', ['zero_geography'], []),
    ('a planted held-out leak is refused', ['no_target_leakage'],
     ['test_identity.py::test_test_rows_guard_after_claims_freeze', 'test_identity.py::test_capture_mass_streams_and_guard']),
    ('Schur solve = dense solve', ['schur_dense'], []),
    ('fast statistics = reference statistics = direct J', ['statistics_identity', 'fast_gemm'], []),
    ('no accepted step raises J', ['monotonicity'], []),
    ('closed forms reached', ['closed_forms', 'planted'], []),
    ('rotations preserve reconstructed values and covariance', ['rotations'], []),
    ('mask-only diagnostics = dense', ['mask_diagnostics'], []),
    ('rank extension is monotone', ['rank_extension'], []),
    ('resume reproduces state', ['resume'], ['test_moments.py::test_resume_bit_identical',
                                             'test_archive.py::test_subset_build_resume_identical_bytes']),
    ('weighted Gram (sqrt(w) pair scatter) = dense; halves add exactly', [],
     ['test_moments.py::test_weighted_gram_equals_dense', 'test_moments.py::test_halves_add_exactly',
      'test_moments.py::test_S_and_S_tot_formulas', 'test_moments.py::test_ladder_algebra_equals_direct']),
    ('engine guards refuse invalid inputs', ['guards'], []),
    # ---- amendment of 2026-10-02, §6 (bounded to the changed mathematics); engine items are added when their builder lands
    ('fidelity rule: own-mean denominator, decisive rung, replication invariance, undefined ratio (amendment §3)', [],
     ['test_fidelity.py::test_table_rungs_crossings_and_baseline',
      'test_fidelity.py::test_replicating_identical_observations_changes_nothing',
      'test_fidelity.py::test_zero_variation_is_undefined_not_fabricated']),
    ('territories and buffers: long routes never leak, zero eligible targets are reported (amendment §4.4)', [],
     ['test_territories.py::test_tree_masses_paths_and_cuts', 'test_territories.py::test_long_routes_and_buffers_never_leak',
      'test_territories.py::test_stage_products_and_zero_targets']),
]


class _Collector:
    def __init__(self):
        self.out = {}

    def pytest_runtest_logreport(self, report):
        if report.when == 'call' or (report.when == 'setup' and report.outcome != 'passed'):
            self.out[report.nodeid] = dict(outcome=report.outcome, seconds=round(report.duration, 3),
                                           error=(str(report.longrepr)[-1500:] if report.failed else None))


def _run_pytest(nodes):
    """Run the selected data-path known answers in-process (CPU); returns {node: result}."""
    import pytest
    col = _Collector()
    args = [str(T / n) for n in nodes] + ['-q', '-p', 'no:cacheprovider', '-p', 'no:warnings']
    env = os.environ.get('CUDA_VISIBLE_DEVICES')
    rc = pytest.main(args, plugins=[col])
    out = {}
    for n in nodes:
        hit = [v for k, v in col.out.items() if k.endswith(n.split('::')[-1]) and n.split('::')[0] in k]
        out[n] = hit[0] if hit else dict(outcome='not_collected')
    return out, int(rc), env


def plant_upstream(store, stage, products=()):
    """Test support: product-less receipts for every upstream stage of `stage` that has none, in dependency order."""
    from .store import upstream_order
    for u in upstream_order(stage):
        if store.read_receipt(u) is None:
            store.write_receipt(u, list(products))


def _guard():
    """The test-access guard: opening a confirmation block before the claims freeze is refused, a second read is
    refused, test rows are refused before final_test (store.open_test_block, store.assert_partition_access)."""
    from .store import Store, assert_partition_access
    res = {}
    with tempfile.TemporaryDirectory(dir=str(C.GP)) as tmp:
        gen = C.Generation(name=C.GEN_SMOKE, smoke=True, out=Path(tmp) / 'out', fast=Path(tmp) / 'fast',
                           cold=Path(tmp) / 'cold', root_cap_bytes=1 << 30)
        st = Store(gen)

        def refused(fn):
            try:
                fn()
            except StageRefused:
                return True
            return False
        res['open_before_freeze_refused'] = refused(lambda: st.open_test_block('capture_track_test', 'final_test'))
        res['wrong_stage_refused'] = refused(lambda: st.open_test_block('capture_track_test', 'calibrate'))
        res['test_rows_without_block_refused'] = refused(lambda: assert_partition_access('test', 'final_test', st, None))
        res['test_rows_before_final_test_refused'] = refused(
            lambda: assert_partition_access('test', 'calibrate', st, 'capture_track_test'))
        # planted claims freeze, then one read allowed, a second refused
        f = Path(tmp) / 'claims.json'
        f.write_text('{}')
        plant_upstream(st, 'production_fit')
        st.write_receipt('production_fit', [f], extra=dict(claims_freeze_sha256='planted'))
        st.open_test_block('capture_track_test', 'final_test')
        res['first_read_allowed'] = True
        res['second_read_refused'] = refused(lambda: st.open_test_block('capture_track_test', 'final_test'))
        assert_partition_access('test', 'final_test', st, 'capture_track_test')
        res['read_under_freeze_allowed'] = True
    return dict(res, ok=all(res.values()))


def _real_batch(n_rows=192, dim=4096):
    """A real archive batch for device agreement: the first rows of archive part 0 with usable cells, atoms >= dim
    dropped (agreement check only; the production engine always uses all 32,768 atoms)."""
    from . import archive as A, schema
    flat = A.open_flat()
    p = flat.layout['parts'][0]
    rows = np.arange(p['row_start'], min(p['row_end'], p['row_start'] + 4 * n_rows), dtype=np.int64)
    l2 = np.asarray(flat.token_l2[64 * rows[0]:64 * (rows[-1] + 1)], np.float32).reshape(len(rows), 64)
    nz = schema.pack_bits(l2 > 0)
    bits = np.asarray(flat.primary_bits[rows], np.uint64) & nz & ~np.asarray(flat.invalid_bits[rows], np.uint64)
    keep = schema.popcount64(bits) > 0
    rows, bits = rows[keep][:n_rows], bits[keep][:n_rows]
    amap = np.where(np.arange(C.D_ATOMS) < dim, np.arange(C.D_ATOMS), -1).astype(np.int32)
    om = np.full(len(rows), 1.0 / len(rows))
    views = __import__('pandas').DataFrame(dict(global_index=rows, usable_bits=bits, capture_id=np.arange(len(rows)),
                                                n_usable=schema.popcount64(bits)))
    batches = list(A.flat_batches(flat, views, om, len(rows), atom_map=amap))
    require(len(batches) == 1 and batches[0].dim == dim, 'real agreement batch must be one batch of the mapped width')
    return batches[0]


def _device_agreement(device, H=48, Q=4):
    """CPU and GPU agree on a real batch (float64 algebra; float32 GEMMs, TF32 off)."""
    import torch
    from . import model as M, synth_engine as SE
    require(device.startswith('cuda') and torch.cuda.is_available(), 'device agreement needs a visible card')
    require(not torch.backends.cuda.matmul.allow_tf32, 'TF32 must be off')
    b = _real_batch()
    out = {}
    st_cpu = SE.make_state([b], H=H, Q=Q, seed=5)
    st_gpu = M.state_from_dict(M.state_dict(st_cpu), torch.device(device))
    th_c = M.view_solve(b, st_cpu, 'kappa')
    th_g = M.view_solve(b, st_gpu, 'kappa').cpu()
    out['view_solve_max_rel'] = float((th_c - th_g).abs().max() / th_c.abs().max().clamp(min=1e-30))
    tc = M.token_T_losses(b, st_cpu.W, st_cpu.mu_c, st_cpu.mu)
    tg = M.token_T_losses(b, st_gpu.W, st_gpu.mu_c, st_gpu.mu)
    out['T_losses_max_rel'] = float(max(((tc[k] - tg[k].cpu()).abs().max() / tc[k].abs().max().clamp(min=1e-30)).item()
                                        for k in ('t', 'd1', 'd0')))
    fx_c = M.fixed_dense([b], st_cpu.mu_c, 'kappa', st_cpu.pen.lambda_a)
    fx_g = M.fixed_dense([b], st_gpu.mu_c, 'kappa', st_gpu.pen.lambda_a)
    sc = M.pass_stats([b], st_cpu, 'kappa', fixed=fx_c)
    sg = M.pass_stats([b], st_gpu, 'kappa', fixed=fx_g)
    oc, og = M.objective(sc, st_cpu), M.objective(sg, st_gpu)
    out['objective_max_rel'] = float(max(abs(float(oc[k]) - float(og[k])) / max(abs(float(oc[k])), 1e-30)
                                         for k in ('total', 'T', 'F')))
    # weighted Gram scatter (moments) on the card against the CPU path of the same reused routine
    sys.path[:0] = [p for p in (str(C.OO), str(C.GP)) if p not in sys.path]
    import sparse_atom_full_gram as G
    w_tok = (b.omega / b.n_cells)[b.tok_view]                       # token weight w_ic = omega_i / n_i
    sv = b.val.astype(np.float64) * np.repeat(np.sqrt(w_tok), np.diff(b.indptr))   # sqrt(w) on the values
    optr, oidx = b.indptr.astype(np.int64), b.idx.astype(np.int32)
    grams = []
    for dev in ('cpu', device):
        acc = torch.zeros(b.dim * b.dim, dtype=torch.float64, device=dev)
        sums = torch.zeros(b.dim, dtype=torch.float64, device=dev)
        G.accumulate(acc, sums, 0, optr, oidx, sv, b.dim, method='index_put')
        R = acc.view(b.dim, b.dim).cpu().numpy().copy()
        grams.append(G.symmetrize(R))
    X = np.zeros((len(optr) - 1, b.dim))
    for t in range(len(optr) - 1):
        X[t, oidx[optr[t]:optr[t + 1]]] = sv[optr[t]:optr[t + 1]]
    dense = X.T @ X
    out['gram_gpu_vs_cpu_max_abs'] = float(np.abs(grams[0] - grams[1]).max())
    out['gram_cpu_vs_dense_max_abs'] = float(np.abs(grams[0] - dense).max())
    out['batch'] = dict(views=int(b.n_views), tokens=int(b.n_tokens), nnz=int(len(b.idx)), dim=int(b.dim), H=H, Q=Q)
    out['ok'] = bool(out['view_solve_max_rel'] < 1e-6 and out['T_losses_max_rel'] < 1e-6 and out['objective_max_rel'] < 1e-6
                     and out['gram_gpu_vs_cpu_max_abs'] < 1e-12 and out['gram_cpu_vs_dense_max_abs'] < 1e-12)
    return out


def run(store, args):
    """Stage 'check' (contract "Verification"): writes out/check_<device>.json and the receipt; refuses on any failure."""
    import torch
    from . import synth_engine as SE
    device = args.device or 'cpu'
    if device.startswith('cuda'):
        require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'check --device cuda: one visible card')
        if args.card is not None:
            require(os.environ.get('CUDA_DEVICE_ORDER') == 'PCI_BUS_ID'
                    and os.environ.get('CUDA_VISIBLE_DEVICES') == str(args.card), 'card selection must come from the slot')
            want = C.NUMERICS['gpu_names'][int(args.card)]
            require(want in torch.cuda.get_device_name(0), f'card {args.card} is not the {want}')
    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    log('check', f'engine known answers on {device}')
    engine = {}
    for name, res in SE.run_known_answers(device).items():
        engine[name] = clean(res)
    names = sorted({n for _, _, ns in INVARIANTS for n in ns})
    log('check', f'data-path known answers ({len(names)} synthetic tests, CPU)')
    data, rc, _ = _run_pytest(names)
    log('check', 'test-access guard')
    guard = _guard()
    rows = []
    for item, eng, dat in INVARIANTS:
        e_ok = [bool(engine.get(n, {}).get('ok')) for n in eng]
        d_ok = [data.get(n, {}).get('outcome') == 'passed' for n in dat]
        ok = all(e_ok) and all(d_ok)
        if item.startswith('a planted held-out leak'):
            ok = ok and guard['ok']
        rows.append(dict(invariant=item, ok=ok, engine={n: engine.get(n) for n in eng},
                         data={n: data.get(n) for n in dat}))
    dev = None
    if device.startswith('cuda'):
        log('check', 'CPU / GPU agreement on a real archive batch')
        dev = _device_agreement(device)
        rows.append(dict(invariant='device agreement on a real batch (CPU = GPU)', ok=dev['ok'], device=dev))
    passed = all(r['ok'] for r in rows) and rc == 0
    out = dict(device=device, gpu=(torch.cuda.get_device_name(0) if device.startswith('cuda') else None), passed=passed,
               invariants=rows, guard=guard, pytest_rc=rc, seconds=time.time() - t0,
               completed_local=time.strftime('%Y-%m-%d %H:%M:%S'))
    path = store.out / f'check_{device.split(":")[0]}.json'
    atomic_json(path, out)
    failed = [r['invariant'] for r in rows if not r['ok']]
    log('check', f'{"PASSED" if passed else "FAILED"}: {len(rows) - len(failed)}/{len(rows)} invariants on {device}'
        + (f'; failed: {failed}' if failed else ''))
    require(passed, f'known-answer check failed on {device}: {failed}')
    store.write_receipt('check', [path], counts=dict(invariants=len(rows)), extra=dict(device=device))
