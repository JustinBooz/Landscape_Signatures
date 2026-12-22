#!/usr/bin/env python3
"""H200 geography benchmark (user 2026-10-05 18:11: one rented H200 for geography; benchmark first). Claude, 2026-10-05.

Runs real production head fits of the preliminary geography screen on the pod and measures them, writing everything under
--out (never into the mirrored production trees except the cache-side statistics/start files that head_fit itself keeps
next to the caches):
  1. reproduce a completed coarse fit (262,144 m, lambda_f 1e-8, rank 8) and compare with the production record;
  2. 32,768 m, lambda_f 1e-8, rank 8 (2,560 features; beyond the 5090);
  3. 16,384 m, lambda_f 1e-8, rank 8 (6,144 features).
Per case: feature build or load, wall time, peak GPU memory, route, cycles, solver status and reason, the final fresh
streamed residual and the streamed-vs-statistics objective gap (head_fit's own verification). A status file is rewritten
after every step so a monitor can see progress.

Inputs are the mirrored local paths (/home/jubooz/landscape_signatures -> the package code and store subset,
/media/jubooz/EXTERNAL_1 -> the two head caches). The store's own provenance checks (store.verify) are NOT run on the pod:
they read ~160 GB of upstream data and passed locally (recorded in the package manifest). Caches are opened through their
manifests with the same identity checks as geographic.cache_for (bytes, mtime_ns, sampled sha256). Features of lengths
the screen already built are loaded through their admission records exactly as geographic.feature_for does; new lengths
are built with feature_for's own construction (LocalBuilder, refine to the registered omitted-variance admission,
fit_centring, final admission check) into --out; the implementation-certificate gate of feature_for is not re-evaluated on
the pod (the code is identified by sha256 in the package manifest).
Usage: python h200_benchmark.py --out /workspace/bench_20261005 [--cases 262144:1e-8,32768:1e-8,16384:1e-8] [--dense-gib 130]
"""
import argparse, json, os, sys, time, traceback
from pathlib import Path


def cpu_quota():
    """CPUs this container may use (cgroup v2 cpu.max quota/period), else the affinity mask; a pod shows the host's cores
    but is billed and throttled for its allocation (H200 pod: 12 vCPU)."""
    try:
        q, p = open('/sys/fs/cgroup/cpu.max').read().split()
        if q != 'max':
            return max(1, int(float(q) / float(p)))
    except (OSError, ValueError):
        pass
    return max(1, len(os.sched_getaffinity(0)))


THREADS = int(os.environ.get('BENCH_THREADS', cpu_quota()))
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ.setdefault(_v, str(THREADS))           # before numpy/torch load their thread pools

R = Path('/home/jubooz/landscape_signatures')
GP = R / 'graph_pipeline'
sys.path[:0] = [str(GP), str(R / 'scripts/one_off')]

GEN = 'mlaxes_20261002'
OUT = GP / 'outputs_v2_vitl_multilevel_axes_20261002'
SCREEN = OUT / 'geographic_production' / 'head_screen'
REFERENCE = SCREEN / 'fits' / '1c7f12dc08b493dcf9388b971777c409d3fd601d231af790e1a91b87e7f3a1ab' / 'result.json'
PURPOSE = 'geo-output-rank-svd'


def now():
    return time.strftime('%Y-%m-%d %H:%M:%S')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--cases', default='262144:1e-8,32768:1e-8,16384:1e-8')
    ap.add_argument('--dense-gib', type=float, default=None, help='dense-route limit in GiB (default: 0.85 x device memory)')
    ap.add_argument('--rank', type=int, default=8)
    ap.add_argument('--chunk', type=int, default=32768,
                    help='rows per block in every head-fit pass (production code uses 2,048, sized for a 32 GB card)')
    ap.add_argument('--row-cache-gib', type=float, default=16.0,
                    help='GPU memory for feature-row blocks kept between passes, per head problem (production code: 0.25 GiB);'
                         ' use ~4 for the 16,384 m case so the dense solve keeps its room')
    ap.add_argument('--no-ram', action='store_true',
                    help='memory-map the caches from the volume instead of loading them into RAM once')
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    status = dict(started=now(), host=os.uname().nodename, steps=[], state='starting')

    def save():
        status['updated'] = now()
        tmp = out / 'status.json.tmp'; tmp.write_text(json.dumps(status, indent=1, default=str)); os.replace(tmp, out / 'status.json')

    save()
    import numpy as np
    import torch
    from explanatory_axes.multilevel import config as C, fit as F, geographic as G, geo_heads as GH, geo_local as L
    from explanatory_axes.multilevel.store import Store, digest, same_identity, sha
    dev = torch.device('cuda:0')
    torch.set_num_threads(THREADS)
    total = torch.cuda.get_device_properties(dev).total_memory
    GH.DENSE_BYTES = int(a.dense_gib * 2 ** 30) if a.dense_gib else int(0.85 * total)
    # Node-fitted pass geometry (same arithmetic; only the row-block size and the row cache change, i.e. the summation order
    # within float64 sums): geographic.head_fit builds H.HeadProblem(..., chunk=2048, row_cache_bytes=256 MiB) for the 5090;
    # on this node every HeadProblem it builds gets at least --chunk rows per block and --row-cache-gib of row cache.
    _HP = GH.HeadProblem

    class NodeHeadProblem(_HP):
        def __init__(self, cache, state, heads, chunk=8192, device=None, row_cache_bytes=1 << 30, check=None):
            super().__init__(cache, state, heads, chunk=max(int(chunk), a.chunk), device=device,
                             row_cache_bytes=max(int(row_cache_bytes), int(a.row_cache_gib * 2 ** 30)), check=check)

    GH.HeadProblem = NodeHeadProblem
    status['node'] = dict(threads=THREADS, chunk=a.chunk, row_cache_gib=a.row_cache_gib, caches_in_ram=not a.no_ram)
    status.update(device=torch.cuda.get_device_name(dev), device_total=int(total), dense_bytes=GH.DENSE_BYTES,
                  torch=torch.__version__, code=dict(geo_heads=sha(Path(GH.__file__)), geographic=sha(Path(G.__file__)),
                                                     geo_local=sha(Path(L.__file__))), state='loading')
    save()
    t0 = time.time()
    store = Store(C.generation(GEN))
    plan = json.loads((OUT / 'selection' / 'selection.json').read_text())['production_plan']
    vcfg = F.TrialConfig.from_dict(next(r for r in plan if r['role'] == 'candidate' and r['config']['stream'] == 'fit')['config'])
    state, _ = F.load_state(store, vcfg, device=dev)
    ref = json.loads(REFERENCE.read_text())

    def cache_of(ident):
        manifest = F.trials_root(store) / '_geographic_cache' / digest(ident) / 'manifest.json'
        record = json.loads(manifest.read_text())
        bad = [k for k, v in record['files'].items() if not same_identity(v)]
        if record['identity'] != ident or bad:
            raise RuntimeError(f'cache {manifest.parent.name}: identity or file check failed {bad}')
        # Loaded into RAM once (188 GB on the H200 pod) rather than re-read from the network volume on every pass; the
        # identity checks above ran on the files themselves. Statistics and stored starts then live under --out.
        arrays = {k: np.load(v['path'], mmap_mode='r' if a.no_ram else None) for k, v in record['files'].items()}
        return GH.HeadCache('capture', arrays, record['meta'])

    train, selection = cache_of(ref['identity']['training']), cache_of(ref['identity']['selection'])
    status['steps'].append(dict(step='load', seconds=round(time.time() - t0, 1), rows=int(train.N), K=int(train.K),
                                bytes_in_ram=0 if a.no_ram else int(sum(x.nbytes for c in (train, selection) for x in c.a.values()))))
    save()

    def features(length):
        t = time.time()
        xy = np.asarray(train.a['coords']); weight = np.asarray(train.a['weight']) * np.asarray(train.a['delta'])
        known = weight > 0
        panel = L.audit_panel(np.asarray(train.a['capture'])[known], 'geo-fit-feature-audit')
        audit = xy[known][panel]; aw = weight[known][panel]
        factor, probes = L.lattice_factor()
        identity = dict(cache=train.meta['identity'], length=float(length), doublings=0, origin=[0., 0.], factor=factor,
                        code=sha(Path(L.__file__)))
        for directory in (SCREEN / 'features' / str(float(length)), out / 'features' / str(float(length))):
            manifest = directory / 'admission.json'
            if manifest.exists() and json.loads(manifest.read_text())['identity'] == identity:
                return L.LocalHead.load(directory / 'features', device=dev), dict(source=str(directory), seconds=time.time() - t)
        builder = L.LocalBuilder(xy[known], length, factor, L.LANDMARKS, L.POOL, (0., 0.), L.JITTER, dev)
        head, admission = L.refine(builder, audit, aw, log=lambda r: print(f'[{now()}] length {length}: {r}', flush=True))
        if not admission['admitted']:
            raise RuntimeError(f'not admitted at {length} m: {admission["status"]}')
        head = builder.head().fit_centring(torch.as_tensor(xy, dtype=torch.float64, device=dev),
                                          torch.as_tensor(weight, dtype=torch.float64, device=dev))
        final = L.admission(head.omitted_variance(torch.as_tensor(audit)), aw)
        if not final['ok']:
            raise RuntimeError(f'refined head did not retain admission at {length} m')
        directory = out / 'features' / str(float(length)); directory.mkdir(parents=True, exist_ok=True)
        head.save(directory / 'features')
        (directory / 'admission.json').write_text(json.dumps(dict(identity=identity, admission=admission, final=final,
                                                                  summary=head.summary()), default=str))
        return head, dict(source='built', seconds=time.time() - t, rounds=len(admission.get('rounds', [])))

    for case in [c for c in a.cases.split(',') if c.strip()]:
        length, lam = (float(x) for x in case.split(':'))
        step = dict(step='fit', length=length, lambda_f=lam, rank=a.rank, started=now())
        status['steps'].append(step); status['state'] = f'fitting {length} m'; save()
        try:
            head, finfo = features(length)
            step.update(features=finfo, m=int(head.m)); save()
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(dev)
            t = time.time()
            heads, rec, loss = G.head_fit(store, state, train, selection, [head], [a.rank], lam,
                                          out / 'fits' / f'{int(length)}_{lam:g}', purpose=PURPOSE)
            torch.cuda.synchronize()
            v = rec.get('verification') or {}
            step.update(seconds=round(time.time() - t, 1), peak_gib=round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 2),
                        status=rec.get('solver_status'), reason=rec.get('solver_reason'), route=rec.get('route'),
                        cycles=rec.get('cycles'), streamed_residual=v.get('streamed_residual'),
                        objective_gap=v.get('objective_gap'), objective=v.get('objective_streamed'),
                        G_all_known=rec.get('G_all_known'), finished=now())
            if length == 262144.0 and lam == 1e-8:
                p = ref.get('verification') or {}
                step['reference'] = dict(objective=p.get('objective_streamed'), status=ref.get('solver_status'),
                                         cycles=ref.get('cycles'), G_all_known=ref.get('G_all_known'))
                if step['objective'] is not None and p.get('objective_streamed'):
                    step['objective_rel_diff'] = abs(step['objective'] - p['objective_streamed']) / abs(p['objective_streamed'])
        except Exception as error:
            step.update(error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc()[-3000:], finished=now())
        save()
    status['state'] = 'complete'; status['finished'] = now(); save()
    print(json.dumps(status, indent=1, default=str)[:6000], flush=True)


if __name__ == '__main__':
    main()
