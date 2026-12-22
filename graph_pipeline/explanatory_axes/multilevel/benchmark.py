"""Resource benchmark on the target card (stage 'benchmark'; spec §7 "Benchmark this stream before queueing"; contract
"Stages: benchmark"; solver_engine_review 2.6).

Measured on development batches of the dev subset archive, for every H in gen.bench_H and Q in gen.bench_Q with a random
orthonormal W (or the development PCA basis when moments.spectra is already done, its provenance recorded in
benchmark.json; in the production order, accumulate -> benchmark -> spectra, W is random: the measured steps make one
proposal each, with no value-dependent retries, so their cost follows the shapes, not W's values) and a random
constraint-satisfying B: the fixed
data statistics (model.data_stats, S_b by model.accumulate_Sb), one data pass (model.pass_stats), the objective from the
pass statistics, the inner updates (update_B; update_W at alpha = 0 and at a joint alpha), the T and S evaluation passes
(token_T_losses, S_task_losses), the scoring kernel (view_solve), peak VRAM per configuration and RSS; the fast path
against the reference path on a small real batch (Set B J vs direct token-level J; Schur vs dense theta); the batch
conversion rate, the subset read rate and the flat-archive read rate of one part. Production times, storage and the ETA
table are PROJECTIONS from these measured rates, with every assumption listed in benchmark.json. No fit and no estimand:
the state is a timing fixture.
"""
from __future__ import annotations
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import config as C
from . import moments as MO
from .store import require, log, atomic_json, rss_gb

PEN = dict(alpha=0.0, lambda_a=1e-2, lambda_q=1e-2, lambda_B=1e-2, lambda_f=1e-2)   # spec §7 start; alpha = 0 (Order 1-3)
ALPHA_JOINT = 0.5                 # the W step of a joint fit (Order step 4), timed beside alpha = 0
SMALL_VIEWS = 32                  # views of the small real batch of the reference-path check
BENCH_VIEWS = None                # development views per measured pass: None = the whole development stream
METRICS_PER_TRIAL = 2             # per-view T and S losses saved per trial (design note §3 "stored per-view outputs")


def assumptions(gen):
    """Every assumption the projections and the ETA table rest on (listed in benchmark.json beside the measurements)."""
    return dict(
        passes_typical=10, passes_max=int(C.CONTRACT['max_passes']['value']),
        passes_note='convergence rule spec §7 (relative J change < 1e-5 for 3 passes, at most 30); 10 is a planning '
                    'figure, not a measurement',
        budget_gpu_hours=float(C.CONTRACT['budget_gpu_hours']['value']), cards=[1, 2],
        tier_a_full_fit_equivalents=6,
        tier_a_note='design note §5.8 worst case (joint geography with Q > 0); fewer when the winner has alpha = 0',
        trial='passes x (data pass + inner updates at alpha = 0) + one T and one S pass over selection',
        read='fit and corpus passes read the flat archive at the measured part rate (the page cache may inflate it); dev '
             'and selection read their subset archives at the measured subset rate',
        rates='per-token rates of the measured development passes (batch conversion included), applied linearly to the '
              'stream token counts',
        unknown_tokens='calibration tokens from its views; test tokens projected from its view count (partitions summary) '
                       'and the selection + calibration tokens per view (test rows are not opened before the claims freeze)',
        excluded='geographic heads (pending amendments), mask diagnostics, Q-initialisation passes, bootstrap, S_b passes '
                 'per lambda_a of a penalty search (one S_b pass is measured: data_stats.Sb_s)',
        budget_meter='GPU-seconds of development fits and their evaluations (R15); moments and benchmark are not charged')

# ------------------------------------------------------------------------------------------------------------ timing
def _sync(device):
    import torch
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def timed(device, fn):
    """(result, seconds) with device synchronisation on both sides."""
    _sync(device)
    t = time.perf_counter()
    r = fn()
    _sync(device)
    return r, time.perf_counter() - t


def _oom(e):
    import torch
    return isinstance(e, torch.cuda.OutOfMemoryError) or 'out of memory' in str(e).lower()


def _f(x):
    import torch
    return float(x.item() if torch.is_tensor(x) else x)


def _maxdiff(a, b):
    a, b = a.double().cpu(), b.double().cpu()
    d = (a - b).abs().max().item() if a.numel() else 0.0
    return dict(max_abs=d, max_rel=d / max(b.abs().max().item() if b.numel() else 0.0, 1e-300))

# ------------------------------------------------------------------------------------------------------------ fixture
def orthonormal(D, H, purpose):
    """Deterministic random orthonormal D×H (QR of counter-based Gaussian draws, R51)."""
    return np.linalg.qr(MO.gaussian(purpose, D * H).reshape(D, H))[0]


def constrained_B(pi, H, Q, purpose):
    """Random B (64, H, Q) with Σ_c pi_c B_c = 0 and Σ_c pi_c B_cᵀ B_c = I_Q (spec §4.1 conventions) on observed cells;
    B_c = 0 where pi_c = 0."""
    if Q == 0:
        return np.zeros((C.CELLS, H, 0))
    pi = np.asarray(pi, np.float64)
    obs = pi > 0
    B = MO.gaussian(purpose, C.CELLS * H * Q).reshape(C.CELLS, H, Q)
    B[~obs] = 0
    B[obs] -= np.tensordot(pi, B, 1)[None]
    e, U = np.linalg.eigh(np.einsum('c,chq,chr->qr', pi, B, B))
    require(e.min() > 0, 'benchmark: random field is rank deficient')
    return B @ (U / np.sqrt(e)) @ U.T


def constraint_residual(pi, B):
    """max |Σ_c pi_c B_c| and max |Σ_c pi_c B_cᵀ B_c − I_Q| (spec §4.1 conventions)."""
    Q = B.shape[2]
    return dict(mean=float(np.abs(np.tensordot(pi, B, 1)).max()) if Q else 0.0,
                whitening=float(np.abs(np.einsum('c,chq,chr->qr', pi, B, B) - np.eye(Q)).max()) if Q else 0.0)


def make_state(model, mom, H, Q, device, basis=None, alpha=None, purpose='benchmark'):
    """model.State timing fixture: W = the leading H columns of the development basis (else random orthonormal), random
    constraint-satisfying B, the development means and cell masses, the start penalties (float64 on the device)."""
    import torch
    D = mom['dim']
    W = np.ascontiguousarray(basis[:, :H]) if basis is not None and basis.shape[1] >= H else orthonormal(D, H, f'{purpose}|W|H={H}')
    B = constrained_B(mom['pi'], H, Q, f'{purpose}|B|H={H}|Q={Q}')
    t = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float64, device=device)
    pen = model.Penalties(**dict(PEN, alpha=PEN['alpha'] if alpha is None else alpha))
    state = model.State(W=t(W), B=t(B), mu_c=t(mom['mu_c']), mu=t(mom['mu']), pi=t(mom['pi']), pen=pen, heads=None)
    return state, dict(orthonormality=float(np.abs(W.T @ W - np.eye(H)).max()), **constraint_residual(mom['pi'], B))

# ------------------------------------------------------------------------------------------------------------ measurements
def query_bits(views, rows):
    """S-task query bits (views.parquet s25_query_bits, R10) aligned with batch rows; None when absent."""
    if 's25_query_bits' not in views.columns:
        return None
    gi = views['global_index'].to_numpy(np.int64)
    k = np.searchsorted(gi, rows)
    require(np.array_equal(gi[np.minimum(k, len(gi) - 1)], rows), 'benchmark: batch rows missing from the views')
    return views['s25_query_bits'].to_numpy(np.uint64)[k]


def fixed_stats(model, mom, host, device):
    """The engine's fixed data statistics: S_b(lambda_a) by model.accumulate_Sb over the benchmark batches (one pooled
    pass) and model.data_stats(moments) with it (G_w and S on the device); an out-of-memory is recorded, not raised."""
    import torch
    lam = PEN['lambda_a']
    info = dict(lambda_a=lam)
    mu_c = torch.as_tensor(mom['mu_c'], dtype=torch.float64, device=device)
    Sb = None
    try:
        Sb, info['Sb_s'] = timed(device, lambda: model.accumulate_Sb(host, mu_c, 'kappa', lam))
    except (RuntimeError, MemoryError) as e:
        if not _oom(e):
            raise
        info['Sb_s'] = 'out of memory'
        torch.cuda.empty_cache() if device.type == 'cuda' else None
    try:
        fixed, info['data_stats_s'] = timed(device, lambda: model.data_stats(mom, device, Sb=Sb, lambda_a=lam))
    except (RuntimeError, MemoryError) as e:
        if not _oom(e):
            raise
        info['data_stats_s'] = 'out of memory'
        fixed = None
    if device.type == 'cuda':
        info['vram_after_gb'] = torch.cuda.memory_allocated(device) / 2 ** 30
    return fixed, info


def measure_config(model, host, qbits, mom, H, Q, device, fixed, basis=None):
    """One (H, Q) configuration: data pass, objective, inner updates, T and S passes, scoring kernel, peak VRAM, RSS.
    Every engine call converts its host batches (included in its time, as in production streaming)."""
    import torch
    cuda = device.type == 'cuda'
    if cuda:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
    out = dict(H=H, Q=Q)
    if fixed is None:
        out.update(error='fixed statistics unavailable (data_stats out of memory)', peak_vram_gb=None, memory=rss_gb())
        return out
    try:
        state, out['fixture'] = make_state(model, mom, H, Q, device, basis)
        stats, out['pass_s'] = timed(device, lambda: model.pass_stats(host, state, 'kappa', fixed=fixed))
        J, out['objective_s'] = timed(device, lambda: model.objective(stats, state))
        out['J'] = _f(J['total'])
        out['update_B_s'] = out['update_W_s'] = out['update_W_joint_s'] = None
        if Q:
            r, out['update_B_s'] = timed(device, lambda: model.update_B(state, stats))
            state, out['update_B_accepted'] = r[0], bool(r[1])
        if fixed is not None and fixed.Sb is not None:
            r, out['update_W_s'] = timed(device, lambda: model.update_W(state, stats))
            out['update_W_accepted'] = bool(r[1])
            joint = replace(state, pen=replace(state.pen, alpha=ALPHA_JOINT))
            r2, out['update_W_joint_s'] = timed(device, lambda: model.update_W(joint, stats))
            out['update_W_joint_accepted'] = bool(r2[1])
            state = r[0]
        else:
            out['update_W_note'] = 'skipped: the W step evaluates F away from the pass basis and needs S_b'
        _, out['T_eval_s'] = timed(device, lambda: [model.token_T_losses(b, state.W, state.mu_c) for b in host])
        out['S_eval_s'] = None if qbits is None else timed(device, lambda: [
            model.S_task_losses(b, state, q, 'kappa') for b, q in zip(host, qbits)])[1]
        _, out['view_solve_s'] = timed(device, lambda: [model.view_solve(b, state, 'kappa') for b in host])
        out['inner_s'] = out['objective_s'] + sum(out[k] or 0.0 for k in ('update_B_s', 'update_W_s'))
    except (RuntimeError, MemoryError) as e:
        if not _oom(e):
            raise
        out['error'] = 'out of memory'
        log('benchmark', f'H {H} Q {Q}: out of memory ({str(e)[:120]})')
    out['peak_vram_gb'] = torch.cuda.max_memory_allocated(device) / 2 ** 30 if cuda else None
    out['peak_vram_reserved_gb'] = torch.cuda.max_memory_reserved(device) / 2 ** 30 if cuda else None
    out['memory'] = rss_gb()
    if cuda:
        torch.cuda.empty_cache()
    return out


def reference_check(model, small, mom, H, Q, device):
    """Fast path == reference path on one small real batch at a joint alpha (so every F term is exercised): J from the Set B
    pass statistics with the batch's own dense fixed arrays (model.fixed_dense) against the direct token-level J
    (model.objective_direct); the Schur view solve against the dense solve. Reported at the production GEMM precision
    (float32 token GEMMs, contract precision rule: differences at float32 level) and with float64 GEMMs (algorithmic
    equivalence: differences at float64 level)."""
    import torch
    state, _ = make_state(model, mom, H, Q, device, alpha=ALPHA_JOINT, purpose='benchmark-reference')
    fx = model.fixed_dense([small], state.mu_c, 'kappa', lambda_a=state.pen.lambda_a)
    J_ref = _f(model.objective_direct([small], state, 'kappa')['total'])
    thd = model.view_solve_dense(small, state, 'kappa')
    out = dict(H=H, Q=Q, alpha=ALPHA_JOINT, views=int(small.n_views), tokens=int(small.n_tokens), J_direct=J_ref)
    for key, gemm in (('', None), ('_f64', torch.float64)):
        J = _f(model.objective(model.pass_stats([small], state, 'kappa', fixed=fx, gemm=gemm), state)['total'])
        out.update({f'J_fast{key}': J, f'J_abs{key}': abs(J - J_ref), f'J_rel{key}': abs(J - J_ref) / max(abs(J_ref), 1e-300),
                    f'theta{key}': _maxdiff(model.view_solve(small, state, 'kappa', gemm=gemm), thd)})
    out['gemm_production'] = str(model.GEMM)
    return out


def conversion_rate(model, host, device):
    """Seconds to convert the host ViewBatches into device batches (H2D + index construction), per token."""
    _, t = timed(device, lambda: [model.as_torch(b, device).V for b in host])      # converted batches are not held
    tok = sum(int(b.n_tokens) for b in host)
    return dict(seconds=t, tokens=tok, seconds_per_token=t / max(tok, 1))


def archive_read(flat, views, part=None):
    """Timed read of one flat-archive part through FlatArchive.read_rows (the read path of the fit and corpus passes):
    the given views' rows of the part holding most of them (or `part`)."""
    gi = views['global_index'].to_numpy(np.int64)
    pof = flat.part_of(gi)
    j = int(np.bincount(pof).argmax()) if part is None else int(part)
    sel = pof == j
    s0 = dict(flat.stats)
    t = time.perf_counter()
    flat.read_rows(gi[sel], views['usable_bits'].to_numpy(np.uint64)[sel])
    sec = time.perf_counter() - t
    d = {k: flat.stats[k] - s0[k] for k in s0}
    return dict(part=j, stem=flat.stems[j], rows=int(sel.sum()), tokens=int(d['tokens']), nnz=int(d['nnz']),
                bytes=int(d['bytes']), seconds=sec, bytes_per_s=d['bytes'] / max(sec, 1e-9),
                nnz_per_s=d['nnz'] / max(sec, 1e-9), bytes_per_nnz=d['bytes'] / max(d['nnz'], 1),
                note='one part; the page cache may hold it (planning measured 2.3-3.6 GB/s cold on DISK_1 ntfs3)')

# ------------------------------------------------------------------------------------------------------------ projections
def stream_counts(store):
    """Views, captures, tokens and nonzeros of the streams the projections use (exact where stored, else projected)."""
    import json
    from . import identity
    out = {}
    for s in ('fit', 'dev', 'selection'):
        m = MO.load_moments(store, s)
        out[s] = dict(views=m['n_views'], captures=m['n_captures'], tokens=m['n_tokens'], nnz=m['nnz'], basis='exact')
    nnz_tok = out['selection']['nnz'] / max(out['selection']['tokens'], 1)
    cal = identity.load_views(store, 'calibration', columns=['n_usable'])
    ct = int(cal['n_usable'].to_numpy(np.int64).sum())
    out['calibration'] = dict(views=int(len(cal)), captures=int(cal['capture_id'].nunique()), tokens=ct,
                              nnz=int(round(ct * nnz_tok)), basis='views and tokens exact; nnz projected')
    summ = json.loads((store.out / 'partitions_summary.json').read_text())
    tv = int(summ['tracks']['views']['test']['count'])
    per = (out['selection']['tokens'] + ct) / max(out['selection']['views'] + len(cal), 1)
    out['test'] = dict(views=tv, tokens=int(round(tv * per)), nnz=int(round(tv * per * nnz_tok)),
                       basis='views from partitions_summary; tokens and nnz projected (test rows unopened)')
    rp = store.out / 'rows.parquet'
    if rp.exists():
        import pyarrow.parquet as pq
        t = pq.read_table(rp, columns=['n_usable', 'support_status'])
        sup = t.column('support_status').to_numpy() == 0
        rt = int(t.column('n_usable').to_numpy().astype(np.int64)[sup].sum())
        out['corpus'] = dict(records=int(sup.sum()), tokens=rt, nnz=int(round(rt * nnz_tok)),
                             canonical_views=sum(int(summ['tracks']['views'][t]['count'])
                                                 for t in ('fit', 'selection', 'calibration', 'test')),
                             basis='supported rows of the inventory (duplicate exports included, spec §11 "every '
                                   'supported corpus record"); nnz projected')
    else:
        vv = sum(int(summ['tracks']['views'][t]['count']) for t in ('fit', 'selection', 'calibration', 'test'))
        out['corpus'] = dict(records=vv, tokens=int(round(vv * per)), nnz=int(round(vv * per * nnz_tok)),
                             basis='canonical supported views (rows.parquet absent); tokens and nnz projected')
    return out


def project(cfg, bench_tokens, counts, conv, sub_read, flat_read, D, A):
    """Production projections of one measured configuration (seconds, bytes; linear in tokens; conversion is inside every
    measured pass)."""
    H, Q = cfg['H'], cfg['Q']
    per = lambda k: (cfg[k] / bench_tokens) if isinstance(cfg.get(k), float) else None
    flat_s = lambda c: c['nnz'] * flat_read['bytes_per_nnz'] / max(flat_read['bytes_per_s'], 1e-9) if flat_read else None
    sub_s = lambda c: c['tokens'] * sub_read['seconds_per_token']
    pass_tok = per('pass_s')
    dev_pass = pass_tok * counts['dev']['tokens'] + sub_s(counts['dev'])
    fr = flat_s(counts['fit'])
    fit_pass = pass_tok * counts['fit']['tokens'] + (fr or 0.0)
    ev = lambda s: sum((per(k) or 0.0) * counts[s]['tokens'] for k in ('T_eval_s', 'S_eval_s')) + \
        (sub_s(counts[s]) if s == 'selection' else (flat_s(counts[s]) or 0.0))
    inner = cfg['inner_s']
    trial = lambda n, p: n * (p + inner) + ev('selection')
    return dict(
        H=H, Q=Q, dev_pass_s=dev_pass, fit_pass_s=fit_pass, fit_read_s=fr, inner_s=inner,
        conversion_share_of_pass=conv['seconds_per_token'] / max(pass_tok, 1e-300),
        eval_s={s: ev(s) for s in ('selection', 'calibration', 'test')},
        development_trial_s=dict(typical=trial(A['passes_typical'], dev_pass), max=trial(A['passes_max'], dev_pass)),
        production_fit_s=dict(typical=trial(A['passes_typical'], fit_pass), max=trial(A['passes_max'], fit_pass)),
        corpus_score_s=per('view_solve_s') * counts['corpus']['tokens'] + (flat_s(counts['corpus']) or 0.0),
        storage_bytes=dict(corpus_scores_f16=counts['corpus']['records'] * (H + Q) * 2,
                           losses_per_trial=counts['selection']['views'] * METRICS_PER_TRIAL * 4
                           + counts['selection']['captures'] * METRICS_PER_TRIAL * 8,
                           checkpoint=D * H * 8 + C.CELLS * H * Q * 8))


def eta_table(projs, A):
    """Measured ETA (hours) per configuration: development_fit bounded by the budget, production_fit (one fit and the
    Tier-A multiple), corpus_score; projections from measured rates."""
    budget = A['budget_gpu_hours'] * 3600.0
    rows = []
    for p in projs:
        dt, dm = p['development_trial_s']['typical'], p['development_trial_s']['max']
        rows.append(dict(
            H=p['H'], Q=p['Q'],
            development_fit=dict(trial_h_typical=dt / 3600, trial_h_max=dm / 3600,
                                 trials_in_budget_typical=budget / max(dt, 1e-9), trials_in_budget_max=budget / max(dm, 1e-9),
                                 wall_h_bounded={str(n): A['budget_gpu_hours'] / n for n in A['cards']}),
            production_fit=dict(one_fit_h_typical=p['production_fit_s']['typical'] / 3600,
                                one_fit_h_max=p['production_fit_s']['max'] / 3600,
                                tier_a_h_typical=A['tier_a_full_fit_equivalents'] * p['production_fit_s']['typical'] / 3600),
            corpus_score_h=p['corpus_score_s'] / 3600,
            storage_gb=dict(corpus_scores_f16=p['storage_bytes']['corpus_scores_f16'] / 2 ** 30,
                            losses_in_budget_typical=p['storage_bytes']['losses_per_trial'] * budget / max(dt, 1e-9) / 2 ** 30,
                            checkpoint=p['storage_bytes']['checkpoint'] / 2 ** 30)))
    return rows

# ------------------------------------------------------------------------------------------------------------ the stage
def host_batches(sub, views, n_views, batch_views):
    """The first n_views development views (archive order; None = all) as host ViewBatches with the stream omega, and the
    subset read rate."""
    if 'omega' in views.columns:
        omega = views['omega'].to_numpy(np.float64)
    else:
        om, P = MO.view_mass(views)
        omega = om / P
    out, t = [], time.perf_counter()
    for b in sub.batches(batch_views, omega):
        out.append(b)
        if n_views is not None and sum(x.n_views for x in out) >= n_views:
            break
    sec = time.perf_counter() - t
    tok = sum(int(b.n_tokens) for b in out)
    return out, dict(seconds=sec, tokens=tok, seconds_per_token=sec / max(tok, 1), nnz=sum(len(b.idx) for b in out),
                     views=sum(int(b.n_views) for b in out))


def bench(store, model, device, devname, host, views, small, mom, flat=None, fit_views=None, counts=None, basis=None,
          basis_name='random orthonormal (deterministic)', sub_read=None):
    """Benchmark body (testable without the receipt chain): every (H, Q) of the generation's bench grid."""
    import torch
    gen = store.gen
    A = assumptions(gen)
    qb = [query_bits(views, np.asarray(b.rows)) for b in host]
    qb = None if any(x is None for x in qb) else qb
    cfgs = []
    grid = [(int(H), int(Q)) for H in gen.bench_H for Q in gen.bench_Q]
    with store.progress('benchmark', total=len(grid) + 2, unit='steps', dependency='moments.accumulate') as pg:
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        fixed, finfo = fixed_stats(model, mom, host, device)
        if device.type == 'cuda':
            finfo['peak_vram_gb'] = torch.cuda.max_memory_allocated(device) / 2 ** 30
        pg.update(add=1, force=True, step='fixed statistics', info=finfo)
        for H, Q in grid:
            cfgs.append(measure_config(model, host, qb, mom, H, Q, device, fixed, basis))
            c = cfgs[-1]
            log('benchmark', f"H {H} Q {Q}: pass {c.get('pass_s')}, T {c.get('T_eval_s')}, S {c.get('S_eval_s')}, "
                             f"VRAM {c['peak_vram_gb']}, {c.get('error', 'ok')}")
            pg.update(add=1, force=True, last=dict(H=H, Q=Q, pass_s=c.get('pass_s'), error=c.get('error')))
        del fixed
        ref = reference_check(model, small, mom, int(min(gen.bench_H)), int(max(gen.bench_Q)), device)
        pg.update(add=1, force=True, step='reference check')
    conv = conversion_rate(model, host, device)
    flat_read = archive_read(flat, fit_views) if flat is not None and fit_views is not None else None
    bt, bv = sum(int(b.n_tokens) for b in host), sum(int(b.n_views) for b in host)
    ok = [c for c in cfgs if 'error' not in c]
    for c in ok:
        c.update(views_per_s=bv / c['pass_s'], tokens_per_s=bt / c['pass_s'])
    projs = [project(c, bt, counts, conv, sub_read, flat_read, mom['dim'], A) for c in ok] if counts else []
    return dict(generation=gen.name, smoke=gen.smoke, placeholder_amendments=bool(gen.placeholder_amendments),
                device=devname, dim=mom['dim'], bench_grid=dict(H=list(gen.bench_H), Q=list(gen.bench_Q)),
                penalties=PEN, alpha_joint=ALPHA_JOINT, basis=basis_name, fixed_statistics=finfo,
                bench_stream=dict(source='dev subset archive', views=bv, tokens=bt, nnz=sum(len(b.idx) for b in host),
                                  batches=len(host)),
                configs=cfgs, failed=[dict(H=c['H'], Q=c['Q'], error=c['error']) for c in cfgs if 'error' in c],
                reference=ref, conversion=conv, subset_read=sub_read, archive_read=flat_read, counts=counts,
                projections=projs, eta=eta_table(projs, A) if projs else [], assumptions=A,
                labels=dict(measured='fixed_statistics, configs, reference, conversion, subset_read, archive_read',
                            projected='projections, eta (from measured rates; assumptions listed)'),
                memory=rss_gb())


def run(store, args):
    """Stage 'benchmark' on the visible device (production: one card through the GPU slot); writes benchmark.json."""
    import torch
    from . import archive, identity, model
    gen = store.gen
    t0 = time.time()
    store.verify('moments.accumulate')
    threads = MO.set_threads(args)
    device, devname = MO.device_of(args)
    sub = archive.SubsetArchive(Path(gen.fast) / 'dev')
    views = identity.load_views(store, 'dev')
    sv = sub.views
    require(np.array_equal(sv['global_index'].to_numpy(np.int64), views['global_index'].to_numpy(np.int64)),
            'benchmark: dev subset archive views differ from the partition views')
    if 'omega' not in sv.columns or 's25_query_bits' not in sv.columns:
        sv = views                                       # same rows in the same (global_index) order
    host, sub_read = host_batches(sub, sv, BENCH_VIEWS, int(C.NUMERICS['view_batch']))
    small = next(iter(sub.batches(SMALL_VIEWS, sv['omega'].to_numpy(np.float64))))
    mom = MO.load_moments(store, 'dev')
    basis, bname, prov = None, 'random orthonormal (deterministic)', None
    if store.done('moments.spectra'):          # off the production order (accumulate -> benchmark -> spectra): timing only
        basis, bname = MO.load_basis(store, 'dev_cell', int(max(gen.bench_H))), 'development PCA basis (moments.spectra)'
        prov = MO.basis_provenance(store, 'dev_cell')          # recorded here: spectra is not an upstream of benchmark
    res = bench(store, model, device, devname, host, sv, small, mom, flat=archive.open_flat(),
                fit_views=identity.load_views(store, 'fit', columns=['usable_bits']), counts=stream_counts(store),
                basis=basis, basis_name=bname, sub_read=sub_read)
    acc = store.read_receipt('moments.accumulate') or {}
    res.update(threads=threads, moments_passes=(acc.get('extra') or {}).get('passes'), basis_provenance=prov,
               card_memory_gb=(torch.cuda.get_device_properties(device).total_memory / 2 ** 30
                               if device.type == 'cuda' else None))
    p = store.path('out', 'benchmark', 'benchmark.json')
    atomic_json(p, res)
    store.write_receipt('benchmark', [p], started=t0,
                        counts=dict(configs=len(res['configs']), failed=len(res['failed']),
                                    reference_J_rel=res['reference']['J_rel'],
                                    reference_theta_rel=res['reference']['theta']['max_rel']),
                        extra=dict(device=devname, eta=res['eta'], basis=bname, basis_provenance=prov,
                                   peak_vram_gb=max([c['peak_vram_gb'] or 0 for c in res['configs']] or [0])))
    log('benchmark', f'{len(res["configs"])} configurations on {devname} ({len(res["failed"])} failed); reference J rel '
                     f'{res["reference"]["J_rel"]:.2e}, theta rel {res["reference"]["theta"]["max_rel"]:.2e}')
    return res
