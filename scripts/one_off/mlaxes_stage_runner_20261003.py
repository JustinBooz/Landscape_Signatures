#!/usr/bin/env python3
"""Run one tested `explanatory_axes.multilevel.cli` stage with every stream read checked. Claude, 2026-10-03.

Independent review 2026-10-03 11:45, gate (b): later stages must read data through a checked reader with its version
and repairs bound to the stage's provenance. Every stage reaches the data through the single module attribute
`evaluate.stream_source` (StoreProvider.source, view_losses, evaluate_state, calibrate, final_test, score, place
calibration and local extensions all call it by attribute or by name inside evaluate). This runner replaces that one
attribute, in this process only, with a version that returns the same StreamSource (same views, dimension and info)
whose batches come from the certified read-ahead with range checks (flat streams) or from the tested subset reader with
the same checks (subset streams), then runs the tested CLI unchanged with the given arguments. No tested file is edited.
A provenance record (stage, arguments, module hashes, start/end, repairs logged meanwhile) is written to
orchestration/stage_runs/. Usage: mlaxes_stage_runner_20261003.py <stage> [cli arguments ...]
       mlaxes_stage_runner_20261003.py --certify      (bitwise comparison with the tested reader on several streams)
"""
from __future__ import annotations
import hashlib, json, os, runpy, sys, time
from pathlib import Path

R = Path('/home/jubooz/landscape_signatures')
GP = R / 'graph_pipeline'
sys.path[:0] = [str(GP), str(R / 'scripts/one_off')]
import numpy as np  # noqa: E402
import mlaxes_readahead_v2_20261003 as RA  # noqa: E402

ORCH = GP / 'outputs_v2_vitl_multilevel_axes_20261002' / 'orchestration'
CERT = ORCH / 'stage_runner_certification.json'


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


MODULE_SHA256 = sha_file(__file__)


def install():
    """Replace evaluate.stream_source in this process by the checked version; returns the tested original."""
    from explanatory_axes.multilevel import evaluate as EV, archive
    original = EV.stream_source
    if getattr(original, '_mlaxes_checked', False):
        return original
    readers, depth = RA.READERS, RA.DEPTH

    def checked_stream_source(store, stream, batch_views=None, stage=None, block=None, verify=True):
        src = original(store, stream, batch_views, stage, block, verify)
        info = dict(src.info)
        if info.get('reader') == 'flat':
            views = src.views
            omega = views['omega'].to_numpy(np.float64)
            amap = archive.load_atom_map(store)
            bv = int(info['batch_views'])
            return EV.StreamSource(src.name, views, (lambda: RA.readahead_batches(views, omega, bv, amap, readers, depth)),
                                   src.dim, info)
        return EV.StreamSource(src.name, src.views, RA.validated(src.make, f'{stream} {info.get("reader")}'), src.dim, info)

    checked_stream_source._mlaxes_checked = True
    checked_stream_source.__wrapped__ = original
    EV.stream_source = checked_stream_source
    return original


def certify(leading=200):
    """Bitwise: the checked stream_source equals the tested one on fit, fitA, fitB (flat) and dev, selection (subset)."""
    from explanatory_axes.multilevel import config as C, evaluate as EV
    from explanatory_axes.multilevel.store import Store
    store = Store(C.generation('mlaxes_20261002'))
    original = EV.stream_source
    out = dict(module_sha256=MODULE_SHA256, readahead_sha256=RA.MODULE_SHA256, streams={},
               started=time.strftime('%Y-%m-%d %H:%M:%S'))
    install()
    checked = EV.stream_source
    try:
        for stream, bv in (('fit', 1024), ('fitA', 1024), ('fitB', 1024), ('dev', 1024), ('selection', 1024)):
            ref = original(store, stream, bv).batches()
            new = checked(store, stream, bv).batches()
            n = 0
            for x, y in zip(ref, new):
                ok, field = RA._same(x, y)
                if not ok:
                    RA.atomic_json(CERT, dict(out, passed=False, failure=f'{stream} batch {n}: {field}'))
                    raise SystemExit(f'{stream}: batch {n} differs in {field}')
                n += 1
                if n >= leading:
                    break
            out['streams'][stream] = dict(equal=True, batches=n)
            print(f'[stage-runner certify] {stream}: {n} batches identical', flush=True)
    finally:
        EV.stream_source = original
    out.update(passed=True, finished=time.strftime('%Y-%m-%d %H:%M:%S'))
    RA.atomic_json(CERT, out)
    print(json.dumps(out, indent=1), flush=True)


def certified():
    try:
        c = json.loads(CERT.read_text())
    except Exception:
        return False
    return bool(c.get('passed')) and c.get('module_sha256') == MODULE_SHA256 and c.get('readahead_sha256') == RA.MODULE_SHA256


def main(argv):
    if argv and argv[0] == '--certify':
        certify()
        return 0
    if not (RA.certified() and certified()):
        raise SystemExit('stage runner or read-ahead certification absent or for another module version')
    stage = argv[0]
    repairs = ORCH / 'readahead_repairs.log'
    n0 = sum(1 for _ in open(repairs)) if repairs.exists() else 0
    rec_path = ORCH / 'stage_runs' / f'{stage}_{time.strftime("%Y%m%d_%H%M%S")}_{os.getpid()}.json'
    rec = dict(stage=stage, argv=argv, runner_sha256=MODULE_SHA256, readahead_sha256=RA.MODULE_SHA256,
               reader='evaluate.stream_source checked (read-ahead with range checks for flat streams; tested subset reader '
                      'with the same checks)', unit=os.environ.get('MLAXES_UNIT'), pid=os.getpid(),
               started=time.strftime('%Y-%m-%d %H:%M:%S'))
    RA.atomic_json(rec_path, dict(rec, status='running'))
    install()
    sys.argv = ['explanatory_axes.multilevel.cli'] + list(argv)
    rc = 0
    try:
        runpy.run_module('explanatory_axes.multilevel.cli', run_name='__main__', alter_sys=True)
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    except BaseException:
        rc = 1
        raise
    finally:
        lines = open(repairs).read().splitlines()[n0:] if repairs.exists() else []
        RA.atomic_json(rec_path, dict(rec, status='finished', rc=rc, finished=time.strftime('%Y-%m-%d %H:%M:%S'),
                                      repairs_during_stage=lines))
    return rc


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
