#!/usr/bin/env python3
"""Read-only trace of what the preliminary geographic screen reads (geography cloud package, Claude 2026-10-05).

`run` executes the steps of scripts/one_off/mlaxes_geo_prep_20261004.py `run` up to and including the screen's first
head fit, in their order and with the same calls, on the CPU, under a Python audit hook that logs every file event and
REFUSES (PermissionError) every write under graph_pipeline/outputs*, /media/* and v2_data, every subprocess that would
run project code (e.g. certify_geography), and every lock or session file the real run would write. Run it under
strace (-f -ttt -e trace=%file) so C-level opens (pyarrow, torch, numpy memmaps) are seen too; `postprocess` merges
both logs into read_set.json (every path with its access kinds, phases, size and mtime).

Where the real path is closed by the implementation gate (geo_heads.head_rule / geo.representation_rule, i.e.
config.require_amendment of the two geographic items) the gate is NOT opened and nothing is certified: the trace
records the refusal and continues only with the read-only loaders those gated functions call (manifest lookups,
store.same_identity, memmaps, LocalHead.load, reusable_fit, load_head), each phase labelled 'replicated'. When the gate
is open (after certification) the real functions run instead (still read-only: an attempted write is refused and
recorded). Nothing is fitted and no GPU is used.

Steps of the real run that this trace leaves out, by design: open_session (writes resources.json), the trial lock
(open for append; replaced here by a no-op so the control reuse path runs read-only), verify_fit of a reused converged
fit (a full streamed pass over the training cache h.npy; enable with --verify-fit when the gate is open) and the joint
trials (out of scope of the screen package).

Usage (CPU only, cores 20-23, inside a transient unit):
  strace -f -qq -ttt -e trace=%file -o OUT/strace.log python readset_trace.py run --out OUT
  python readset_trace.py postprocess --out OUT
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

R = Path('/home/jubooz/landscape_signatures')
GP = R / 'graph_pipeline'
OO = R / 'scripts' / 'one_off'
GEN = 'mlaxes_20261002'
OUT_STORE = GP / 'outputs_v2_vitl_multilevel_axes_20261002'
PROTECTED = (str(GP / 'outputs'), '/media/', str(R / 'v2_data'))
WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
MUTATING = {'os.rename', 'os.replace', 'os.remove', 'os.rmdir', 'shutil.rmtree', 'shutil.move', 'shutil.copyfile',
            'shutil.copytree', 'os.truncate', 'os.utime', 'os.chmod', 'os.chown', 'os.symlink', 'os.link', 'os.chflags',
            'os.setxattr', 'os.removexattr', 'os.mkfifo', 'os.mknod', 'os.lchmod', 'os.lchown', 'os.lchflags'}
LISTING = {'os.listdir', 'os.scandir', 'glob.glob', 'os.chdir'}

_tls = threading.local()
_lock = threading.Lock()
STATE = dict(phase='startup', out=None, log=None, agg={}, refused=[], phases=[])


def _p(x):
    if isinstance(x, (bytes, bytearray)):
        return os.fsdecode(bytes(x))
    if isinstance(x, os.PathLike):
        return os.fspath(x)
    return x if isinstance(x, str) else None


def _abs(p):
    return os.path.abspath(p) if p else p


def _protected(p):
    if not p:
        return False
    a = os.path.abspath(p)
    rp = os.path.realpath(p)
    return any(a.startswith(x) or rp.startswith(x) for x in PROTECTED)


def _where():
    """First frame in project code (graph_pipeline or scripts/one_off) below the hook: 'file:function:line'."""
    f = sys._getframe(2)
    me = os.path.abspath(__file__)
    for _ in range(60):
        if f is None:
            break
        fn = f.f_code.co_filename
        if fn != me and (fn.startswith(str(GP)) or fn.startswith(str(OO))):
            return f'{os.path.relpath(fn, R)}:{f.f_code.co_name}:{f.f_lineno}'
        f = f.f_back
    return None


def _record(ev, path, write=False, refused=False, extra=None):
    key = (STATE['phase'], ev, path, bool(write))
    with _lock:
        a = STATE['agg'].get(key)
        if a is None:
            a = STATE['agg'][key] = dict(phase=STATE['phase'], ev=ev, path=path, write=bool(write), count=0,
                                         where=_where(), refused=False)
            if extra:
                a.update(extra)
        a['count'] += 1
        a['refused'] = a['refused'] or refused
        if STATE['log'] is not None:
            STATE['log'].write(json.dumps(dict(t=time.time(), phase=STATE['phase'], ev=ev, path=path, write=bool(write),
                                               refused=refused, **(extra or {}))) + '\n')


def _refuse(ev, path, why):
    with _lock:
        STATE['refused'].append(dict(t=time.time(), phase=STATE['phase'], ev=ev, path=path, why=why, where=_where()))
    raise PermissionError(f'readset_trace: refused {ev} {path} ({why})')


def _hook(ev, args):
    if getattr(_tls, 'busy', False):
        return
    _tls.busy = True
    try:
        if ev == 'open':
            path = _p(args[0])
            if path is None:
                return
            mode, flags = args[1], args[2] if len(args) > 2 else 0
            write = (isinstance(mode, str) and any(c in mode for c in 'wax+')) or (
                mode is None and isinstance(flags, int) and bool(flags & WRITE_FLAGS))
            path = _abs(path)
            out = STATE['out']
            if write and out and path.startswith(out):
                return
            if write and (_protected(path) or path.startswith(str(R))):
                _record('open', path, write=True, refused=True, extra=dict(mode=str(mode)))
                _refuse('open', path, f'write mode {mode!r} flags {flags}')
            _record('open', path, write=write, extra=dict(mode=str(mode)))
        elif ev == 'os.mkdir':
            path = _abs(_p(args[0]))
            if path and (_protected(path) or path.startswith(str(R))):
                if os.path.isdir(path):
                    _record('mkdir_existing', path)   # the syscall fails with EEXIST: nothing is created
                else:
                    _record('mkdir', path, write=True, refused=True)
                    _refuse('os.mkdir', path, 'would create a directory')
        elif ev in MUTATING:
            paths = [_abs(_p(x)) for x in args if isinstance(_p(x), str)]
            if any(_protected(x) or x.startswith(str(R)) for x in paths):
                _record(ev, ' -> '.join(paths), write=True, refused=True)
                _refuse(ev, paths, 'mutation under a protected root')
            _record(ev, ' -> '.join(paths), write=True)
        elif ev in LISTING:
            path = _p(args[0]) if args else None
            if isinstance(path, str):
                _record(ev, _abs(path))
        elif ev == 'mmap.__new__':
            fileno = args[0]
            target = None
            if isinstance(fileno, int) and fileno >= 0:
                try:
                    target = os.readlink(f'/proc/self/fd/{fileno}')
                except OSError:
                    target = None
            if target:
                _record('mmap', target, extra=dict(length=int(args[1]) if isinstance(args[1], int) else None))
        elif ev in ('subprocess.Popen', 'os.system', 'os.posix_spawn', 'os.spawn', 'os.exec'):
            text = ' '.join(str(x) for x in (args[1] if ev == 'subprocess.Popen' and len(args) > 1 else args))
            if 'certify' in text or 'explanatory_axes' in text or str(R) in text:
                _record(ev, text[:300], write=True, refused=True)
                _refuse(ev, text[:300], 'project subprocess (e.g. certify_geography) is never run by the trace')
            _record(ev, text[:300])
    finally:
        _tls.busy = False


@contextlib.contextmanager
def phase(name, rec, kind='real'):
    STATE['phase'] = name
    row = dict(phase=name, kind=kind, started=time.time())
    STATE['phases'].append(row)
    print(f'[trace {time.strftime("%H:%M:%S")}] {name} ({kind})', flush=True)
    try:
        yield row
        row['status'] = 'ok'
    except Exception as e:      # recorded, the trace continues where the next phase does not depend on this one
        row['status'] = f'{type(e).__name__}: {str(e)[:500]}'
        row['traceback'] = traceback.format_exc()[-3000:]
        print(f'[trace] {name}: {row["status"]}', flush=True)
    finally:
        row['ended'] = time.time()
        row['seconds'] = row['ended'] - row['started']
        STATE['phase'] = f'after:{name}'
        _flush(rec)


def _flush(rec):
    out = Path(STATE['out'])
    tmp = out / 'trace_summary.json.tmp'
    agg = sorted(STATE['agg'].values(), key=lambda r: (r['path'] or '', r['phase']))
    tmp.write_text(json.dumps(dict(rec, phases=STATE['phases'], refused=STATE['refused'], audit=agg), indent=1,
                              default=str))
    os.replace(tmp, out / 'trace_summary.json')


def cmd_run(a):
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    STATE['out'] = str(out)
    STATE['log'] = open(out / 'events.jsonl', 'w', buffering=1)
    rec = dict(started=time.strftime('%Y-%m-%d %H:%M:%S'), pid=os.getpid(), argv=sys.argv, gate={},
               env={k: os.environ.get(k) for k in ('CUDA_VISIBLE_DEVICES', 'PYTHONPATH', 'OMP_NUM_THREADS',
                                                    'PYTHONDONTWRITEBYTECODE', 'NUMBA_CACHE_DIR', 'MLAXES_GEO_HOURS')})
    sys.addaudithook(_hook)
    sys.path[:0] = [str(GP), str(OO)]
    import numpy as np

    ns = {}
    with phase('import_geo_prep', rec):
        import mlaxes_geo_prep_20261004 as GPREP          # module level of the script itself (sys.path, own sha256)
        ns['GPREP'] = GPREP
        rec['geo_prep_sha256'] = GPREP.MODULE_SHA256
    with phase('readahead_stage_runner', rec):
        import mlaxes_readahead_v2_20261003 as RA
        import mlaxes_stage_runner_20261003 as SR
        rec['readahead_certified'], rec['stage_runner_certified'] = bool(RA.certified()), bool(SR.certified())
        SR.install()                                       # in-process replacement of evaluate.stream_source (real run)
    with phase('imports', rec):
        from explanatory_axes.multilevel import config as C, fit as F, moments as MO, geographic as G, joint as J  # noqa
        from explanatory_axes.multilevel import search as S, geo_heads as H, geo_local as L, evaluate as E  # noqa
        from explanatory_axes.multilevel.certification import load_certifications
        from explanatory_axes.multilevel.execution import run_resilient_trial
        from explanatory_axes.multilevel.store import Store, same_identity, sha, digest
        ns.update(C=C, F=F, MO=MO, G=G, H=H, L=L, E=E)
    with phase('certificates', rec):
        rec['gate']['certificates_loaded'] = load_certifications()
        rec['gate']['pending_certified'] = {k: bool(v['certified']) for k, v in C.PENDING.items()}
    with phase('store', rec):
        store = Store(C.generation(GEN))
    with phase('verify_select', rec):
        store.verify('select')
    with phase('verify_dependence', rec):
        store.verify('dependence')
    gate_open = all(C.PENDING[i]['certified'] for i in F.GEO_ITEMS)
    rec['gate']['geo_items_certified'] = gate_open
    if not gate_open:
        rec['gate']['note'] = ('implementation gate closed: the real run would start certify_geography here (never run '
                               'by this trace); the screen refuses until both geographic items are certified')
    with phase('require_amendment', rec):
        modes = {}
        for item in F.GEO_ITEMS:
            try:
                C.require_amendment(item, store.gen)
                modes[item] = 'amended'
            except C.AmendmentPending as e:
                modes[item] = f'refused: {e}'
        rec['gate']['require_amendment'] = modes
    with phase('cg_memo', rec):
        import mlaxes_cgmemo_20261004 as CG
        memo = CG.CGMemo('/media/jubooz/EXTERNAL_1/v2_multilevel_axes_20261002_memo/cg_memo', every_s=300,
                         log=lambda m: print(m, flush=True)).install()
        ns['memo'] = memo
    with phase('device_chain_import', rec):
        MO._gram()            # the import chain of moments.device_of(device='cuda') (sparse_atom_full_gram); no GPU used
    with phase('selection', rec):
        plan = json.loads((OUT_STORE / 'selection' / 'selection.json').read_text())['production_plan']
        vcfg = F.TrialConfig.from_dict(next(r for r in plan if r['role'] == 'candidate'
                                            and r['config']['stream'] == 'fit')['config'])
        rec0 = F.trial_record(store, vcfg)
        rec['candidate'] = vcfg.hash()
        rec['candidate_status'] = None if rec0 is None else rec0.get('status')
        ns['vcfg'] = vcfg
    from dataclasses import replace
    provider = F.StoreProvider(store, fit_batch=1024, eval_batch=1024)
    with phase('control_reuse', rec, kind='real (trial lock replaced by a no-op)'):
        F._lock = lambda d: contextlib.nullcontext()      # the real run opens <trial>/lock for append (refused here)
        control_cfg = replace(ns['vcfg'], alpha=0., beta=0., heads=(), init='pca').canonical()
        control = run_resilient_trial(store, control_cfg, 'cpu', provider=provider, decisive=True)
        rec['control'] = dict(hash=control_cfg.hash(), status=control.get('status'),
                              same_as_candidate=control_cfg.hash() == ns['vcfg'].hash())
    with phase('load_state', rec):
        frozen, _ = F.load_state(store, ns['vcfg'], device='cpu')
        ns['state'] = frozen
    with phase('screen_verify', rec):
        store.verify('dependence')                         # first line of geographic.screen
    with phase('cache_for_gate', rec):
        try:
            if gate_open:
                ns['train'] = G.cache_for(store, ns['state'], ns['vcfg'], 'fit', provider)
                ns['sel'] = G.cache_for(store, ns['state'], ns['vcfg'], 'selection', provider)
                rec['gate']['cache_for'] = 'real: both caches reused'
            else:
                H.head_rule(store.gen)
                rec['gate']['cache_for'] = 'head_rule passed unexpectedly'
        except C.AmendmentPending as e:
            rec['gate']['cache_for'] = f'refused by the gate (as the real run would be): {e}'
    if 'train' not in ns:
        with phase('stream_sources', rec, kind='real (second line of cache_for)'):
            for stream in ('fit', 'selection'):
                src = provider.source(stream, 'eval')
                ns[f'src_{stream}'] = src
                ns[f'views_sha_{stream}'] = src.views_sha()
        with phase('cache_manifests', rec, kind='replicated (cache_for lookup, read-only)'):
            st = ns['state']
            for stream, name in (('fit', 'train'), ('selection', 'sel')):
                ident = dict(owner='visual-shared' if ns['vcfg'].visual or ns['vcfg'].alpha == 0 else ns['vcfg'].hash(),
                             W=H._tensor_sha(st.W), B=H._tensor_sha(st.B), means=H._tensor_sha(st.mu_c),
                             views=ns[f'views_sha_{stream}'], stream=stream, lambda_a=float(st.pen.lambda_a),
                             lambda_q=float(st.pen.lambda_q), code=H.CACHE_CODE)
                found = None
                for idn in [ident] + [dict(ident, code=old) for old, cc in H.CACHE_CODE_LEGACY.items() if cc == H.CACHE_CODE]:
                    man = F.trials_root(store) / '_geographic_cache' / digest(idn) / 'manifest.json'
                    if man.exists():
                        r = json.loads(man.read_text())
                        ok = r['identity'] == idn and all(same_identity(v) for v in r['files'].values())
                        rec.setdefault('caches', {})[stream] = dict(key=digest(idn), manifest=str(man), identity_ok=ok,
                                                                   legacy=idn is not ident)
                        if ok:
                            arrays = {k: np.load(v['path'], mmap_mode='r') for k, v in r['files'].items()}
                            found = H.HeadCache('capture', arrays, r['meta'])
                            break
                if found is None:
                    rec.setdefault('caches', {})[stream] = dict(key=digest(ident), found=False)
                ns[name] = found
    with phase('comparisons', rec):
        comparisons = G.Comparisons(store, ns['sel'])
        ns['comparisons'] = comparisons
    with phase('schedule', rec):
        endpoints = json.loads((store.out / 'dependence' / 'endpoints.json').read_text())['result']
        schedule = L.length_schedule(endpoints['lower_percentile_m'], endpoints['upper_percentile_m'])
        lengths = list(reversed(schedule['lengths']))
        ridges = L.lambda_f_grid(int(np.count_nonzero(ns['train'].a['delta'])))
        base_rank = min(H.RANK_START, ns['state'].H + ns['state'].Q)
        directory = store.out / 'geographic_production' / 'head_screen'
        ledger = json.loads((directory / 'ledger.json').read_text()) if (directory / 'ledger.json').exists() else []
        rec['schedule'] = dict(lengths=lengths, ridges=ridges, base_rank=base_rank, ledger_rows=len(ledger))
        ns.update(lengths=lengths, ridges=ridges, base_rank=base_rank, directory=directory)
    length = float(a.length) if a.length else ns['lengths'][0]
    lam = float(a.ridge) if a.ridge else ns['ridges'][0]
    fdir = ns['directory'] / 'features' / str(length)
    with phase('features', rec, kind='real' if gate_open else 'replicated (feature_for lookup + LocalHead.load)'):
        if gate_open:
            head, adm = G.feature_for(store, ns['train'], length, fdir, 'cpu')
        else:
            factor, _ = L.lattice_factor()
            ident = dict(cache=ns['train'].meta['identity'], length=float(length), doublings=0, origin=[0., 0.],
                         factor=factor, code=sha(Path(L.__file__)))
            adm = json.loads((fdir / 'admission.json').read_text())
            rec['features'] = dict(length=length, admission_identity_ok=adm['identity'] == ident)
            head = L.LocalHead.load(fdir / 'features', device='cpu')
        ns['head'] = head
    with phase('fit_reuse', rec, kind='real (reusable_fit, load_head)'):
        key = G.fit_key([length], [ns['base_rank']], lam, 'initial')
        ident = G.fit_identity(ns['train'], ns['sel'], [ns['head']], [ns['base_rank']], lam, 'geo-output-rank-svd')
        r = G.reusable_fit(ns['directory'] / 'fits' / key, ident)
        rec['fit'] = dict(key=key, length=length, ridge=lam, reusable=r is not None,
                          status=None if r is None else r.get('solver_status'))
        if r is not None:
            heads, _ = G.load_head(ns['directory'] / 'fits' / key / 'heads.pt', 'cpu')
            G.np.load(ns['directory'] / 'fits' / key / 'G.npy', mmap_mode='r')
            if a.verify_fit and gate_open:
                rel = G.verify_fit(ns['train'], ns['state'], [ns['head']], heads, lam)
                rec['fit']['fresh_residual'] = rel
    rec['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    _flush(rec)
    STATE['log'].close()
    print(json.dumps(dict(gate=rec['gate'], phases=[(p['phase'], p['status'], round(p['seconds'], 1))
                                                    for p in STATE['phases']]), indent=1, default=str), flush=True)


# ---------------------------------------------------------------------------------------------------------- postprocess
ROOTS = ('/home/jubooz/landscape_signatures/', '/media/')
SKIP = ('/home/jubooz/anaconda3/', '/proc/', '/sys/', '/dev/', '/usr/', '/lib', '/etc/', '/tmp/', '/run/', '/var/',
        '/opt/', '/snap/')


def _strace_events(path):
    """(time, syscall, path, flags, result) of every path-bearing call in an strace -f -ttt -e trace=%file log."""
    import re
    rx = re.compile(r'^(?:\[pid\s+)?(\d+)\]?\s+(\d+\.\d+)\s+(\w+)\((.*)\)\s+=\s+(-?\d+|\?)(.*)$')
    q = re.compile(r'"((?:[^"\\]|\\.)*)"')
    for line in open(path, errors='replace'):
        m = rx.match(line.strip())
        if not m:
            continue
        _, t, call, args, res, tail = m.groups()
        paths = q.findall(args)
        if not paths:
            continue
        flags = args.split(',')[2].strip() if call == 'openat' and args.count(',') >= 2 else (
            args.split(',')[1].strip() if call == 'open' and ',' in args else '')
        yield float(t), call, paths, flags, res, tail.strip()


def cmd_postprocess(a):
    out = Path(a.out)
    summ = json.loads((out / 'trace_summary.json').read_text())
    spans = [(p['started'], p['ended'], p['phase']) for p in summ['phases']]

    def phase_at(t):
        for t0, t1, name in spans:
            if t0 <= t <= t1:
                return name
        return 'between-phases'

    files = {}

    def add(p, kind, ph, where=None):
        if not p or not p.startswith('/') or p.startswith(SKIP):
            return
        if not p.startswith(ROOTS):
            files.setdefault('__outside_roots__', {}).setdefault(p, set()).add(kind)
            return
        r = files.setdefault(p, dict(kinds=set(), phases=set(), where=set()))
        r['kinds'].add(kind)
        r['phases'].add(ph)
        if where:
            r['where'].add(where)

    for row in summ['audit']:
        kind = {'open': 'py_open_w' if row['write'] else 'py_open_r'}.get(row['ev'], row['ev'])
        for p in str(row['path']).split(' -> '):
            add(p, kind, row['phase'], row.get('where'))
    st = out / 'strace.log'
    if st.exists():
        for t, call, paths, flags, res, tail in _strace_events(st):
            failed = res == '-1' or res == '?'
            ph = phase_at(t)
            if call in ('openat', 'open', 'openat2'):
                w = any(x in flags for x in ('O_WRONLY', 'O_RDWR', 'O_CREAT', 'O_TRUNC', 'O_APPEND'))
                kind = ('open_w' if w else 'open_r') + ('_failed' if failed else '')
            else:
                kind = call + ('_failed' if failed else '')
            add(os.path.normpath(paths[-1] if call in ('openat',) else paths[0]), kind, ph)
    outside = files.pop('__outside_roots__', {})
    rows = []
    for p, r in sorted(files.items()):
        row = dict(path=p, realpath=os.path.realpath(p), kinds=sorted(r['kinds']), phases=sorted(r['phases']),
                   where=sorted(r['where'])[:6])
        try:
            s = os.stat(p)
            row.update(exists=True, is_dir=os.path.isdir(p), bytes=None if os.path.isdir(p) else s.st_size,
                       mtime_ns=s.st_mtime_ns, symlink=os.path.islink(p))
        except OSError:
            row.update(exists=False)
        content = any(k in ('open_r', 'py_open_r', 'mmap') for k in row['kinds'])
        row['use'] = ('content' if content else 'stat-only' if row.get('exists') else 'probe-absent')
        rows.append(row)
    res = dict(source=str(out), gate=summ.get('gate'), phases=[(p['phase'], p['kind'], p['status'], round(p['seconds'], 1))
                                                               for p in summ['phases']],
               refused=summ.get('refused'), files=rows,
               outside_roots=sorted(outside), totals=dict(
                   files=sum(1 for r in rows if r.get('exists') and not r.get('is_dir')),
                   content_files=sum(1 for r in rows if r['use'] == 'content' and not r.get('is_dir')),
                   content_bytes=sum(r.get('bytes') or 0 for r in rows if r['use'] == 'content' and not r.get('is_dir'))))
    (out / 'read_set.json').write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res['totals'], indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='mode', required=True)
    x = sp.add_parser('run')
    x.add_argument('--out', required=True)
    x.add_argument('--length', type=float, default=None, help='length of the fit whose reuse reads are traced '
                                                                '(default: the first scheduled length)')
    x.add_argument('--ridge', type=float, default=None, help='ridge of that fit (default: the first ridge)')
    x.add_argument('--verify-fit', action='store_true', help='also run verify_fit (only when the gate is open)')
    y = sp.add_parser('postprocess')
    y.add_argument('--out', required=True)
    a = ap.parse_args()
    {'run': cmd_run, 'postprocess': cmd_postprocess}[a.mode](a)
