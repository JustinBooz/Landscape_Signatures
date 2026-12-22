"""Stage CLI. From graph_pipeline/:  python -m explanatory_axes.multilevel.cli <stage> --gen <generation> [options]

  check                 known-answer suite (checks.py), --device cpu|cuda
  inventory             row / capture / group ledgers (identity.py)
  partitions            capture-track partitions, development sample, S query cells, footprints, halves (identity.py)
  subsets               compact development and selection subset archives (archive.py)
  moments --part accumulate|spectra   capture-weighted moments and Grams (GPU) | eigendecompositions and ladders (CPU)
  benchmark             resource benchmark on the target card -> measured ETA (benchmark.py)
  verify <stage> [--deep]   re-check a receipt, its bindings and products
  status                one line per stage: receipt, progress, rc
Stages after benchmark are built against the smoke generation; in production they refuse to run while an amendment of the
specification they depend on is pending (exit code 3).
"""
from __future__ import annotations
import argparse
import importlib
import json
import sys
import time
import traceback

from . import config as C
from .store import Store, StageRefused, STAGES, log

EXIT_REFUSED = 2
EXIT_PENDING = 3

# stage -> (module, function)
DISPATCH = {
    'check': ('checks', 'run'),
    'inventory': ('identity', 'run_inventory'),
    'partitions': ('identity', 'run_partitions'),
    'subsets': ('archive', 'run_subsets'),
    'moments.accumulate': ('moments', 'run_accumulate'),
    'moments.spectra': ('moments', 'run_spectra'),
    'benchmark': ('benchmark', 'run'),
    'territories': ('territories', 'run'),
    'fidelity': ('fidelity', 'run'),
    'dependence': ('dependence', 'run'),
    'development_fit': ('search', 'run_development_fit'),
    'select': ('selection', 'run'),
    'visual_fit': ('production', 'run'),
    'production_fit': ('finalize_production', 'run'),
    'geographic_fit': ('geographic_campaign', 'run'),
    'calibrate': ('calibrate', 'run'),
    'final_test': ('final_test', 'run'),
    'freeze': ('freeze', 'run'),
    'corpus_score': ('score', 'run'),
    'place_estimates': ('place', 'run'),
    'local_extensions': ('local_fast', 'run'),   # 2026-10-10 user 'Finish it' / 'Edit + re-certify': local.py's estimands, faster engine (local_fast docstring)
    'characterize': ('naming', 'run'),
    'report': ('report', 'run'),
}


def parser():
    p = argparse.ArgumentParser(prog='explanatory_axes.multilevel.cli', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('stage', choices=sorted(set(DISPATCH) | {'moments', 'verify', 'status'}))
    p.add_argument('target', nargs='?', help='stage to verify (verify only)')
    p.add_argument('--gen', required=True, choices=[C.GEN_PRODUCTION, C.GEN_SMOKE, C.GEN_SMOKE_CARD])
    p.add_argument('--placeholder-amendments', action='store_true',
                   help='smoke only: run amended items whose implementation is not yet certified (products labelled so)')
    p.add_argument('--part', choices=['accumulate', 'spectra'], help='moments part')
    p.add_argument('--device', default='cpu', help='cpu or cuda (the card is chosen by CUDA_VISIBLE_DEVICES)')
    p.add_argument('--card', type=int, default=None, help='physical card index asserted against CUDA_VISIBLE_DEVICES')
    p.add_argument('--deep', action='store_true', help='verify: re-hash every product completely against its sha256')
    p.add_argument('--threads', type=int, default=None)
    p.add_argument('--rebuild', action='store_true', help='ignore a reusable receipt and rebuild the stage')
    return p


def status(store):
    rows = []
    for st in STAGES:
        r = store.read_receipt(st)
        prog = store.progress_dir / f'{st}.json'
        rc = store.rc_dir / f'{st}.rc'
        pr = json.loads(prog.read_text()) if prog.exists() else None
        rows.append(dict(stage=st, receipt=(r['completed_local'] if r else None),
                         progress=(f"{pr['state']} {pr['done']}/{pr['total']} {pr['unit']}" if pr else None),
                         rc=(rc.read_text().strip() if rc.exists() else None)))
    for r in rows:
        print(f"{r['stage']:<20} receipt={r['receipt'] or '-':<20} progress={r['progress'] or '-':<40} rc={r['rc'] or '-'}")
    print(json.dumps(dict(spec=C.spec_status(), amendments_design_recorded=C.amendments_design_recorded(),
                          amendments_certified=C.amendments_recorded())))
    return 0


def main(argv=None):
    a = parser().parse_args(argv)
    from .certification import load_certifications
    load_certifications()
    if a.threads:
        import os
        for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
            os.environ[v] = str(a.threads)
    try:
        gen = C.generation(a.gen, placeholder_amendments=a.placeholder_amendments)
        store = Store(gen)
        store.args = {k: v for k, v in vars(a).items()}
        store.write_config()
    except C.AmendmentPending as e:
        log(a.stage, f'REFUSED: {e}')
        return EXIT_REFUSED
    if a.stage == 'status':
        return status(store)
    if a.stage == 'verify':
        if not a.target:
            print('verify needs a stage'); return EXIT_REFUSED
        try:
            r = store.verify(a.target, deep=a.deep)
            log('verify', f'{a.target}: receipt valid ({r["completed_local"]})')
            return 0
        except StageRefused as e:
            log('verify', f'{a.target}: REFUSED {e}')
            return EXIT_REFUSED
    stage = a.stage
    if stage == 'moments':
        if not a.part:
            print('moments needs --part accumulate|spectra'); return EXIT_REFUSED
        stage = f'moments.{a.part}'
    mod, fn = DISPATCH[stage]
    t0 = time.time()
    try:
        m = importlib.import_module(f'.{mod}', __package__)
        with store.lock(stage):
            if not a.rebuild and stage != 'check' and store.done(stage):
                log(stage, 'valid receipt present; nothing to do (use --rebuild to rebuild)')
                return 0
            getattr(m, fn)(store, a)
        log(stage, f'done in {time.time() - t0:.1f} s')
        return 0
    except C.AmendmentPending as e:
        log(stage, f'WAITS for the amended specification: {e}')
        return EXIT_PENDING
    except StageRefused as e:
        log(stage, f'REFUSED: {e}')
        return EXIT_REFUSED
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
