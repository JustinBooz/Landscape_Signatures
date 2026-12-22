#!/usr/bin/env python3
"""Restart the running geography screen onto newly certified code at a fit boundary (2026-10-05: start-direction reuse,
workflow wf_baa0017d-9bf). Claude, 2026-10-05.

1. Requires the solver files to stay unchanged for 120 s, then runs certify_geography on card 0 beside the running screen
   (its CUDA cases are small) and confirms the geographic items are certified for the current files.
2. Waits for the running screen to record its next fit (a new result.json under head_screen/fits), then stops the
   geography unit; the scheduler relaunches geography on card 0 at its next poll (geography keeps priority there). The
   relaunched screen reuses every completed fit whose identity matches (each re-checked freshly) and continues.
Any failure stops before the screen is touched. One line per step on stdout.
"""
import json, os, subprocess, sys, time
from pathlib import Path

R = Path('/home/jubooz/landscape_signatures')
GP = R / 'graph_pipeline'
PY = '/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python'
OUT = GP / 'outputs_v2_vitl_multilevel_axes_20261002'
ORCH = OUT / 'orchestration'
FITS = OUT / 'geographic_production' / 'head_screen' / 'fits'
PKG = GP / 'explanatory_axes' / 'multilevel'
CERT = R / 'v2_data' / 'logs' / 'mlaxes_20261002_amendment_certification.json'
# Only these certificate-bound files may differ from the last certificate when this restart certifies (2026-10-05 14:50:
# a parallel task had edited joint.py / geographic_campaign.py; a certification must never take in unreviewed edits).
ALLOWED = {str(PKG / 'geographic.py'), str(PKG / 'tests' / 'test_geographic.py')}


def bound_files():
    items = json.loads(CERT.read_text())['items']
    files = {}
    for item in ('shrinkage_vs_geographic_weight', 'local_geographic_representation'):
        files.update({k: v for k, v in items[item]['files'].items() if k.endswith('.py')})
    return files


def sha(p):
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


WATCH = sorted({Path(k) for k in bound_files()} | {R / 'scripts/one_off' / f for f in ('mlaxes_cgmemo_20261004.py',
                                                                                 'mlaxes_geo_prep_20261004.py')})


def say(m):
    print(f'[geo-restart {time.strftime("%m-%d %H:%M:%S")}] {m}', flush=True)


def geography_units():
    reg = json.loads((ORCH / 'registry.json').read_text())
    return [u for u, v in reg.items() if v.get('kind') == 'geoprep']


def results():
    return {str(p): p.stat().st_mtime for p in FITS.glob('*/result.json')}


def main():
    while time.time() - max(p.stat().st_mtime for p in WATCH) < 120:
        time.sleep(10)
    changed = sorted(k for k, v in bound_files().items() if sha(k) != v)
    extra = [k for k in changed if k not in ALLOWED]
    if extra:
        say(f'STOP: certificate-bound files changed beyond the intended ones: {extra}; screen untouched'); sys.exit(2)
    say(f'bound files changed since the last certificate: {[Path(k).name for k in changed]} (all intended)')
    say('solver files unchanged for 120 s; certifying on card 0 (the screen keeps running)')
    env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='0', OMP_NUM_THREADS='4',
               MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', PYTHONPATH=str(GP), PYTHONFAULTHANDLER='1')
    t0 = time.time()
    rc = subprocess.call(['taskset', '-c', '20-23', 'nice', '-n', '5', PY, '-m',
                          'explanatory_axes.multilevel.certify_geography'], cwd=GP, env=env, timeout=3600)
    say(f'certify_geography rc={rc} after {time.time() - t0:.0f} s')
    if rc != 0:
        say('STOP: certification failed (v2_data/logs/mlaxes_20261002_geography_integration.log); screen untouched'); sys.exit(3)
    probe = ('from explanatory_axes.multilevel import config as C, fit as F\n'
             'from explanatory_axes.multilevel.certification import load_certifications\n'
             'load_certifications()\nprint(all(C.PENDING[i]["certified"] for i in F.GEO_ITEMS))')
    chk = subprocess.run([PY, '-c', probe], cwd=GP, env=dict(env, CUDA_VISIBLE_DEVICES=''), capture_output=True, text=True)
    if chk.stdout.strip().splitlines()[-1:] != ['True']:
        say(f'STOP: geographic items not certified: {chk.stdout[-300:]} {chk.stderr[-300:]}; screen untouched'); sys.exit(4)
    say('geographic items certified for the current files')
    units = geography_units()
    if not units:
        say('no geography unit running; the scheduler starts it on the new code'); return
    unit = units[0]
    before = results()
    say(f'waiting for {unit} to record its next fit')
    deadline = time.time() + 3600
    while True:
        if subprocess.run(['systemctl', '--user', 'is-active', '-q', unit]).returncode != 0:
            say('the geography unit is no longer running; the scheduler relaunches it on the new code'); break
        now = results()
        new = [p for p, t in now.items() if before.get(p) != t]
        if new:
            time.sleep(3)
            subprocess.run(['systemctl', '--user', 'stop', unit])
            say(f'stopped {unit} right after it recorded {Path(new[0]).parent.name[:12]}')
            break
        if time.time() > deadline:
            say('STOP: no fit recorded within 60 min; not restarted'); sys.exit(5)
        time.sleep(2)
    for _ in range(72):
        g = [u for u in geography_units() if u != unit]
        if g:
            say(f'geography relaunched: {g}'); return
        time.sleep(5)
    say('ALERT: the scheduler has not relaunched geography within 6 min'); sys.exit(6)


if __name__ == '__main__':
    main()
