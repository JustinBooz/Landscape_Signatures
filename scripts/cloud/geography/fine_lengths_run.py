#!/usr/bin/env python3
"""Fine-length geography screen runner for the H200 (8,192 m and finer; user rulings 2026-10-06 09:03 D1 + D2,
2026-10-05 15:40 geography at every length). Claude, 2026-10-06. Codex executes it on the pod.

For every remaining screen length in screen order (coarse to fine, from head_screen/schedule.json) and every screen ridge:
  1. features: graph_pipeline/explanatory_axes/multilevel/geo_local_full.feature_for (D1 at 8,192-512 m, D1 + D2 at 256 m
     and finer), stored under --out/features/<length>/ and reused by identity;
  2. route: geo_large.plan sizes the fit for this device and host and picks the preconditioner: 'eigh' (exact Kronecker,
     8,192 m), 'cholesky' (dense G_0 factored in place, one shift per fit: 4,096 m), 'schwarz' (overlapping cell subdomains,
     no G_0: 2,048 m and finer). If nothing fits, the length is recorded 'blocked' with the reason and the run stops;
  3. fits: geo_large.head_fit, rank 8, initial screen fit of each ridge: the same reduced L system at fixed D solved
     matrix-free by Kronecker-preconditioned CG, the registered D step, init_D start (two agreeing computations), stopping
     rule, and acceptance only with a fresh streamed residual <= 1e-10 against geo_heads.RankProblem.operator with the rhs
     recomputed by RankProblem.rhs plus geo_heads' objective checks; anything else is recorded numerically_incomplete.
     Statistics, eigendecomposition and starting directions are computed once per length and shared by its ridges.
Resumable: a fit whose result.json matches its identity is skipped; fit states are written every 60 s (per cycle) and
statistics every 300 s; rerun the same command after any stop. status.json is rewritten after every step and fit.
Layout under --out: features/<length>/, large_statistics/<length>/, fits/<geographic.fit_key>/ (result.json, heads.pt,
G.npy, fit_state.*.pt: the screen's file layout and fit key), status.json.

Inputs: the mirrored paths (/home/jubooz/landscape_signatures: code + store subset; /media/jubooz/EXTERNAL_1: the two head
caches), opened through their manifests with geographic.cache_for's identity checks; caches are loaded into RAM (training
h 56.7 GB, selection h 8.2 GB) unless --no-ram.
Usage:
  python fine_lengths_run.py --out /workspace/fine_20261006                 # every remaining length and ridge
  python fine_lengths_run.py --out /workspace/fine_smoke --smoke            # synthetic tiny case, same code path
  options: --lengths 8192,4096  --ridges 1e-8,1e-7  --device cuda:0  --threads 16  --block-mib 512  --hours H  --no-ram
"""
import argparse, json, os, sys, time, traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True)
ap.add_argument('--lengths', default='remaining', help="'remaining' (every schedule length <= 8,192 m) or a list")
ap.add_argument('--ridges', default='all')
ap.add_argument('--rank', type=int, default=8)
ap.add_argument('--device', default='cuda:0')
ap.add_argument('--gpu-gib', type=float, default=None, help='cap of this process on the card (default: none)')
ap.add_argument('--verify-chunk', type=int, default=None, help='rows per block of the streamed geo_heads passes (default: plan)')
ap.add_argument('--block-mib', type=float, default=512.0, help='MiB of one kernel block of this route')
ap.add_argument('--start', default='streamed', choices=['streamed', 'statistics'])
ap.add_argument('--hours', type=float, default=None, help='wall-clock limit; stops resumably at the next row block')
ap.add_argument('--threads', type=int, default=None)
ap.add_argument('--no-ram', action='store_true', help='memory-map the caches instead of loading them into RAM')
ap.add_argument('--smoke', action='store_true', help='synthetic tiny case through the same code path (no store needed)')
ap.add_argument('--mixed-precision', action='store_true', help='PRODUCTION ENABLE of the float32 correction solves (geo_large precision=mixed; float64 residuals, acceptance and fallback unchanged; default off)')
ap.add_argument('--no-row-fusion', action='store_true', help='keep geo_local.LocalHead._kernel eager (default: install the fused float64 row kernel, geo_rowkernel_fused)')
ap.add_argument('--routes', default=None, help="force routes per length, e.g. '4096:cholesky,2048:schwarz' (default: plan)")
A = ap.parse_args()


def cpu_quota():
    try:
        q, p = open('/sys/fs/cgroup/cpu.max').read().split()
        if q != 'max':
            return max(1, int(float(q) / float(p)))
    except (OSError, ValueError):
        pass
    return max(1, len(os.sched_getaffinity(0)))


THREADS = A.threads or cpu_quota()
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ.setdefault(_v, str(THREADS))

R = Path('/home/jubooz/landscape_signatures')
GP = R / 'graph_pipeline'
sys.path[:0] = [str(GP)]
GEN = 'mlaxes_20261002'
OUT = GP / 'outputs_v2_vitl_multilevel_axes_20261002'
SCREEN = OUT / 'geographic_production' / 'head_screen'
REFERENCE = SCREEN / 'fits' / '1c7f12dc08b493dcf9388b971777c409d3fd601d231af790e1a91b87e7f3a1ab' / 'result.json'
PURPOSE = 'geo-output-rank-svd'
FIRST_FINE = 8192.0


def now():
    return time.strftime('%Y-%m-%d %H:%M:%S')


def load_production(dev, np, torch):
    from explanatory_axes.multilevel import config as C, fit as F, geo_heads as GH
    from explanatory_axes.multilevel.store import Store, digest, same_identity
    store = Store(C.generation(GEN))
    plan_rows = json.loads((OUT / 'selection' / 'selection.json').read_text())['production_plan']
    vcfg = F.TrialConfig.from_dict(next(r for r in plan_rows if r['role'] == 'candidate' and r['config']['stream'] == 'fit')['config'])
    state, _ = F.load_state(store, vcfg, device=dev)
    ref = json.loads(REFERENCE.read_text())

    def cache_of(ident):
        manifest = F.trials_root(store) / '_geographic_cache' / digest(ident) / 'manifest.json'
        record = json.loads(manifest.read_text())
        bad = [k for k, v in record['files'].items() if not same_identity(v)]
        if record['identity'] != ident or bad:
            raise RuntimeError(f'cache {manifest.parent.name}: identity or file check failed {bad}')
        arrays = {k: np.load(v['path'], mmap_mode='r') for k, v in record['files'].items()}
        if not A.no_ram:
            arrays = {k: np.array(v) for k, v in arrays.items()}            # one sequential read into RAM
        return GH.HeadCache('capture', arrays, record['meta'])

    train, selection = cache_of(ref['identity']['training']), cache_of(ref['identity']['selection'])
    schedule = json.loads((SCREEN / 'schedule.json').read_text())
    return state, train, selection, schedule


def load_smoke(dev, np, torch):
    """A synthetic stream (synth_engine) with capture-level caches carrying recorded identities: the same objects the
    production path uses, small enough for a CPU. Lengths 1,500 m (D1) and 250 m (D1 + D2)."""
    from explanatory_axes.multilevel import config as C, geo_heads as GH, synth_engine as SE
    batch = SE.make_batch(seed=11, n_captures=1500, D=16, max_views=3, extent_m=12000.0, missing_coord=7)
    state = SE.make_state([batch], H=4, Q=2, device=dev)
    gen = C.generation(C.GEN_SMOKE, placeholder_amendments=True)
    train = GH.build_cache([batch], state, level='capture', capture_ids=batch.capture, dtype=np.float32, gen=gen)
    train.a['delta'][::17] = False
    train.meta['identity'] = dict(smoke='training', seed=11)
    sb = SE.make_batch(seed=12, n_captures=400, D=16, max_views=3, extent_m=12000.0)
    selection = GH.build_cache([sb], state, level='capture', capture_ids=sb.capture, dtype=np.float32, gen=gen)
    selection.meta['identity'] = dict(smoke='selection', seed=12)
    return state, train, selection, dict(lengths=[1500.0, 250.0], ridges=[1e-2, 1e-6])


# Route-code hashes (geo_large.py sha256) whose completed fits are kept on a rerun: revision 1 (first H200 fits), revision 4
# (fused block kernel, 8,192 m) and the sealed finer routes. A completed fit is kept only when every other part of its identity
# equals this run's (caches, features, ranks, ridge, purpose, solver and row code; the route identity except its code and
# its row_kernel provenance, which records the implementation of the same row function); result.json is left as written.
ALLOWED_PRIOR_ROUTE_CODES = ('2f72f796de41e92a89ca365ce5249da561c71d8234beed8ef361e780678c4436',
                             '8974c391c08fba881babe6d1c2fe95562815a251d28e2d9457c626ff3e358167',
                             'c1bdfb4bb0363e5f65c6525527ddba91f0bf5c73c33e42b5896682c496dd9ba9')
ROUTE_PROVENANCE_KEYS = ('code', 'row_kernel')


def main():
    out = Path(A.out)
    out.mkdir(parents=True, exist_ok=True)
    status = dict(started=now(), host=os.uname().nodename, args=vars(A), steps=[], state='starting')
    old = out / 'status.json'
    if old.exists():
        try:
            status['previous_runs'] = json.loads(old.read_text()).get('previous_runs', []) + [str(old.stat().st_mtime)]
        except Exception:
            pass

    def save():
        status['updated'] = now()
        tmp = out / 'status.json.tmp'
        tmp.write_text(json.dumps(status, indent=1, default=str))
        os.replace(tmp, out / 'status.json')

    save()
    import numpy as np
    import torch
    from explanatory_axes.multilevel import geographic as GEO, geo_heads as GH, geo_local as GL
    from explanatory_axes.multilevel import geo_local_full as GLF, geo_large as LG
    from explanatory_axes.multilevel.store import sha
    torch.set_num_threads(THREADS)
    dev = torch.device(A.device if (torch.cuda.is_available() or not A.device.startswith('cuda')) else 'cpu')
    if dev.type == 'cuda':
        total = torch.cuda.get_device_properties(dev).total_memory
        if A.gpu_gib:
            torch.cuda.set_per_process_memory_fraction(min(1.0, A.gpu_gib * 2 ** 30 / total), dev)
        status.update(device_name=torch.cuda.get_device_name(dev), device_total=int(total))
    deadline = None if A.hours is None else time.time() + 3600.0 * A.hours

    class Deadline(Exception):
        checkpoint = None

    def check():
        if deadline is not None and time.time() > deadline:
            raise Deadline(f'wall-clock limit of {A.hours} h reached; rerun the same command to resume')

    peak = lambda: round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 2) if dev.type == 'cuda' else None
    status.update(device=str(dev), threads=THREADS, torch=torch.__version__,
                  code=dict(geo_heads=sha(Path(GH.__file__)), geographic=sha(Path(GEO.__file__)), geo_local=sha(Path(GL.__file__)),
                            geo_local_full=sha(Path(GLF.__file__)), geo_large=sha(Path(LG.__file__))), state='loading')
    if not A.no_row_fusion:
        from explanatory_axes.multilevel import geo_rowkernel_fused as RK
        LG.ROW_KERNEL = RK.install()                      # before any feature build, start, statistics or verification
        status['row_kernel'] = dict(LG.ROW_KERNEL, flag='--no-row-fusion disables; GEO_ROWKERNEL_COMPILE=0 keeps the reference')
    else:
        RK = None
        status['row_kernel'] = None
    status['precision'] = dict(policy='mixed' if A.mixed_precision else LG.PRECISION_DEFAULT, flag='--mixed-precision enables')
    save()
    t0 = time.time()
    state, train, selection, schedule = (load_smoke if A.smoke else load_production)(dev, np, torch)
    status['steps'].append(dict(step='load', seconds=round(time.time() - t0, 1), rows=int(train.N), K=int(train.K),
                                selection_rows=int(selection.N), smoke=A.smoke))
    save()
    if A.lengths == 'remaining':
        lengths = [float(x) for x in schedule['lengths'] if float(x) <= FIRST_FINE or A.smoke]
    else:
        lengths = [float(x) for x in A.lengths.split(',')]
    ridges = schedule['ridges'] if A.ridges == 'all' else [float(x) for x in A.ridges.split(',')]
    block_elems = int(A.block_mib * 2 ** 20 / 8)
    forced = {}
    if A.routes:
        forced = {float(x.split(':')[0]): x.split(':')[1] for x in A.routes.split(',')}
    elif A.smoke:
        forced = {1500.0: 'cholesky', 250.0: 'schwarz'}                    # the smoke exercises the new routes and modes
    modes = {250.0: dict(operator='csr', c_mode='free')} if A.smoke else {}
    if A.smoke:
        A.rank = min(A.rank, 2)                                            # K = 6 in the synthetic stream
    status['plan'] = dict(lengths=lengths, ridges=ridges, rank=A.rank, fits=len(lengths) * len(ridges))
    save()
    log_feat = lambda length: (lambda r: print(f'[{now()}] length {length}: {json.dumps(r, default=str)[:400]}', flush=True))

    for length in lengths:
        step = dict(step='features', length=length, construction=GLF.construction(length), started=now())
        status['steps'].append(step)
        status['state'] = f'features {length} m'
        save()
        try:
            if dev.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(dev)
            t = time.time()
            head, rec = GLF.feature_for(train, length, out / 'features' / str(length), device=dev, block_elems=block_elems,
                                        log=log_feat(length), check=check)
            step.update(seconds=round(time.time() - t, 1), m=int(head.m), windows=int(head.n_windows),
                        rounds=len(rec['admission']['rounds']), final=rec['final'], finished=now(), peak_gib=peak())
            save()
            lay = LG.RowLayout(train, head, device=dev, resident=True, block_elems=block_elems)
            try:
                pl = LG.plan(head, train, lay, [A.rank], dev, route=forced.get(length))
            except MemoryError as error:
                status['steps'].append(dict(step='blocked', length=length, m=int(head.m), reason=str(error), at=now()))
                status['state'] = f'blocked at {length} m (m = {head.m}): {error}. Fits up to here are complete.'
                save()
                print(status['state'], flush=True)
                return
            pl.update(modes.get(length, {}))
            verify_chunk = A.verify_chunk or pl['verify_chunk']
            status['steps'].append(dict(step='plan', length=length, plan=pl, verify_chunk=verify_chunk))
            save()
        except Deadline as error:
            step.update(error=str(error), resumable=True)
            status['state'] = 'stopped at the wall-clock limit (resumable)'
            save()
            return
        except Exception as error:
            step.update(error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc()[-3000:], finished=now())
            status['state'] = f'failed at the features or plan of {length} m (see the step); fits up to here are complete'
            save()
            print(step['traceback'], flush=True)
            return
        share = {}
        for lam in ridges:
            key = GEO.fit_key([length], [A.rank], lam, 'initial')
            fdir = out / 'fits' / key
            step = dict(step='fit', length=length, lambda_f=lam, rank=A.rank, key=key, started=now())
            done = fdir / 'result.json'
            if done.exists():
                r = json.loads(done.read_text())
                ident = dict(GEO.fit_identity(train, selection, [head], [A.rank], lam, PURPOSE),
                             large_route=LG.route_identity(route=pl['route'], margin=pl['schwarz_margin'],
                                                           b=pl['schwarz_b'], dtype=pl['schwarz_dtype'],
                                                           precision='mixed' if A.mixed_precision else LG.PRECISION_DEFAULT))
                from explanatory_axes.multilevel.geo_result_compat import reusable_completed
                lr = dict((r.get('identity') or {}).get('large_route') or {})
                if reusable_completed(r, ident):
                    v = r.get('verification') or {}
                    step.update(skipped='completed earlier', route_code=lr.get('code'), row_kernel=lr.get('row_kernel'),
                                status=r.get('solver_status'), cycles=r.get('cycles'),
                                streamed_residual=v.get('streamed_residual'), objective_gap=v.get('objective_gap'))
                    status['steps'].append(step)
                    save()
                    continue
            status['steps'].append(step)
            status['state'] = f'fitting {length} m, lambda_f {lam:g}'
            save()
            try:
                if dev.type == 'cuda':
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats(dev)
                t = time.time()
                heads, res, loss = LG.head_fit(state, train, selection, head, [A.rank], lam, fdir, purpose=PURPOSE,
                                               stats_root=out / 'large_statistics' / str(length), verify_chunk=verify_chunk,
                                               block_elems=block_elems, g0_device=pl['g0_device'], start=A.start,
                                               check=check, share=share, route=pl['route'], margin=pl['schwarz_margin'],
                                               schwarz_store=pl['schwarz_store'], schwarz_b=pl['schwarz_b'] or 1,
                                               operator=pl['operator'], c_mode=pl['c_mode'],
                                               schwarz_dtype=pl['schwarz_dtype'] or 'float64',
                                               precision='mixed' if A.mixed_precision else LG.PRECISION_DEFAULT)
                v = res.get('verification') or {}
                step.update(seconds=round(time.time() - t, 1), status=res.get('solver_status'), reason=res.get('solver_reason'),
                            route=res.get('route'), cycles=res.get('cycles'), streamed_residual=v.get('streamed_residual'),
                            objective_gap=v.get('objective_gap'), objective=v.get('objective_streamed'),
                            G_all_known=res.get('G_all_known'), operator=res.get('operator'), precision=res.get('precision'), finished=now(), peak_gib=peak(),
                            preconditioner=pl['route'], operator_mode=pl['operator'], c_mode=pl['c_mode'], pcg_iterations=[t.get('pcg_iterations') for t in res.get('trace', [])
                                                                        if t.get('pcg_iterations') is not None][:400])
                if RK is not None:
                    step['row_kernel_runtime'] = RK.status()          # fused/reference call counts, compile time, any fallback
            except Deadline as error:
                step.update(error=str(error), resumable=True, finished=now())
                status['state'] = 'stopped at the wall-clock limit (resumable)'
                save()
                return
            except Exception as error:
                step.update(error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc()[-3000:], finished=now())
                print(step['traceback'], flush=True)
            save()
            from explanatory_axes.multilevel.geo_result_compat import numerically_accepted
            result_file = fdir / 'result.json'
            if 'error' in step or not result_file.exists() or not numerically_accepted(json.loads(result_file.read_text())):
                status['state'] = f'blocked by unaccepted fit at {length} m, lambda_f {lam:g}'
                save()
                return
    if RK is not None:
        status['row_kernel_runtime'] = RK.status()
    status['state'] = 'complete'
    status['finished'] = now()
    save()
    print(json.dumps({k: status[k] for k in ('state', 'plan')}, default=str), flush=True)


if __name__ == '__main__':
    main()
