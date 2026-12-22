#!/usr/bin/env python3
"""Third hand-off of the 5090 to geography (2026-10-05 ~16:30): resume the screen at its fourth length with the start-direction
reuse, the screen-end audit fix, the reserve set to 0 and the 5090-fitted dense limit (user 15:14). Claude, 2026-10-05.
Same steps as mlaxes_geo_release2_20261005.py, plus: certification refuses unless the only certificate-bound files that
differ from the last certificate are geographic.py and tests/test_geographic.py (a parallel task once edited joint files):

1. Requires the solver files to stay unchanged for 120 s (certify_geography refuses a source that changes while it runs).
2. Runs certify_geography on card 0 beside the running visual trial (its CUDA cases are small), so the 5090 keeps
   computing while the code is certified.
3. Only when the geographic items are certified for the current files: waits for half B's next initialisation
   checkpoint (written atomically: a new it_NNN.pt is complete) and stops half B's unit right after it. The scheduler
   then starts the geography job on card 0 at its next poll (geography has priority there; the job skips certification
   because the certificate is current) and half B resumes from that checkpoint on the next free card.
Any failure stops before half B is touched. One line per step on stdout (watched by a monitor).
"""
import json, os, subprocess, sys, time
from pathlib import Path

R = Path('/home/jubooz/landscape_signatures')
GP = R / 'graph_pipeline'
PY = '/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python'
OUT = GP / 'outputs_v2_vitl_multilevel_axes_20261002'
ORCH = OUT / 'orchestration'
JOURNAL = Path('/home/jubooz/.claude/projects/-home-jubooz-landscape-signatures/d49c7dfb-9ce0-44c4-9353-94f8bacc1e63/'
               'subagents/workflows/wf_8c6825d9-5a7/journal.jsonl')
WRITER = 'a4437cc2d3bdf4687'                      # the clean-up writer (agent of workflow wf_8c6825d9-5a7)
HALF_B = 'f0c6a6c1cd73e4e4d249e73145c2ce1c93101ca473d66ee6d87339a3cc142295'
PKG = GP / 'explanatory_axes' / 'multilevel'
WATCH = ([PKG / f for f in ('geo_heads.py', 'geographic.py', 'resources.py', 'tests/test_geographic.py')]
         + [R / 'scripts/one_off' / f for f in ('mlaxes_cgmemo_20261004.py', 'mlaxes_geo_prep_20261004.py')])


def say(m):
    print(f'[geo-release-3 {time.strftime("%m-%d %H:%M:%S")}] {m}', flush=True)


def writer_result():
    for line in JOURNAL.read_text().splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get('type') == 'result' and r.get('agentId') == WRITER:
            return r.get('result') if r.get('result') is not None else {}
    return None


def geography_running():
    reg = json.loads((ORCH / 'registry.json').read_text())
    return [(u, v.get('card')) for u, v in reg.items() if v.get('kind') == 'geoprep']


CERT = R / 'v2_data' / 'logs' / 'mlaxes_20261002_amendment_certification.json'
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


def main():
    WATCH[:] = sorted(set(WATCH) | {Path(k) for k in bound_files()})
    changed = sorted(k for k, v in bound_files().items() if sha(k) != v)
    extra = [k for k in changed if k not in ALLOWED]
    if extra:
        say(f'STOP: certificate-bound files changed beyond the intended ones: {extra}; half B untouched'); sys.exit(2)
    say(f'bound files changed since the last certificate: {[Path(k).name for k in changed]} (all intended)')
    while time.time() - max(p.stat().st_mtime for p in WATCH) < 120:
        time.sleep(10)
    say('solver files unchanged for 120 s; certifying on card 0 (half B keeps running)')
    env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='0', OMP_NUM_THREADS='4',
               MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', PYTHONPATH=str(GP), PYTHONFAULTHANDLER='1')
    t0 = time.time()
    rc = subprocess.call(['taskset', '-c', '20-23', 'nice', '-n', '5', PY, '-m',
                          'explanatory_axes.multilevel.certify_geography'], cwd=GP, env=env, timeout=3600)
    say(f'certify_geography rc={rc} after {time.time() - t0:.0f} s')
    if rc != 0:
        say('STOP: certification failed (v2_data/logs/mlaxes_20261002_geography_integration.log); half B untouched')
        sys.exit(3)
    probe = ('from explanatory_axes.multilevel import config as C, fit as F\n'
             'from explanatory_axes.multilevel.certification import load_certifications\n'
             'load_certifications()\nprint(all(C.PENDING[i]["certified"] for i in F.GEO_ITEMS))')
    chk = subprocess.run([PY, '-c', probe], cwd=GP, env=dict(env, CUDA_VISIBLE_DEVICES=''), capture_output=True, text=True)
    if chk.stdout.strip().splitlines()[-1:] != ['True']:
        say(f'STOP: geographic items not certified after the run: {chk.stdout[-300:]} {chk.stderr[-300:]}; '
            'half B untouched'); sys.exit(4)
    say('geographic items certified for the current files')
    if geography_running():
        say(f'geography already running: {geography_running()}'); return
    reg = json.loads((ORCH / 'registry.json').read_text())
    unit = next((u for u, v in reg.items() if str(v.get('hash', '')).startswith(HALF_B[:12]) and v.get('card') == 0), None)
    if unit is None:
        say('half B is not on card 0; the scheduler starts geography as soon as card 0 frees')
    else:
        memo = ORCH / 'init_memo' / HALF_B
        ck = OUT / 'trials' / HALF_B / 'checkpoint.pt'
        seen = {p.name for p in memo.glob('it_*.pt')}
        ck0 = ck.stat().st_mtime if ck.exists() else None
        say(f'waiting for half B ({unit}) to save its next checkpoint (last saved: {max(seen) if seen else "none"})')
        deadline = time.time() + 3600
        while True:
            if subprocess.run(['systemctl', '--user', 'is-active', '-q', unit]).returncode != 0:
                say('half B is no longer running; card 0 is free for the scheduler'); break
            new = sorted({p.name for p in memo.glob('it_*.pt')} - seen)
            moved = ck.exists() and ck.stat().st_mtime != ck0
            if new or moved:
                time.sleep(2)
                subprocess.run(['systemctl', '--user', 'stop', unit])
                say(f'half B paused right after saving {new or ["checkpoint.pt"]}; it resumes from there on the next free card')
                break
            if time.time() > deadline:
                say('STOP: no half B checkpoint within 60 min; not paused'); sys.exit(5)
            time.sleep(2)
    for _ in range(72):
        g = geography_running()
        if g:
            say(f'geography started: {g}'); return
        time.sleep(5)
    say('ALERT: the scheduler has not started geography within 6 min of card 0 freeing')
    sys.exit(6)


if __name__ == '__main__':
    main()
