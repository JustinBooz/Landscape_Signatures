#!/usr/bin/env python3
"""Scheduler and monitor for the multilevel-axes production chain (generation mlaxes_20261002). Claude, 2026-10-03.

User, 2026-10-03: "do a better job at sequencing, monitoring, and managing this job"; "make sure you aren't changing
the underlying objectives or science."

ENGINEERING ONLY. No tested module, configuration, gate, tranche, batch size or stage is edited or replaced:
  * every fit is a registered trial: a row of selection/selection.json's production_plan, or the candidate's second
    initialisation built exactly as finalize_production builds it (replace(main_cfg, seed=1, init='pca')); it is run
    by the tested execution.run_resilient_trial(..., decisive=True), as production.run and finalize_production run it;
  * every stage is the tested `cli <stage>` command, preceded by the same certification commands, RAM gate and card
    environment as the drivers it replaces (_run_mlaxes_20261002_{visual,geographic,release}_continuation.sh);
  * trials read the flat archive through mlaxes_readahead_v2_20261003 (the tested reader on worker threads, batches
    certified identical bit for bit, each range-checked and re-read if a host bit flip corrupted it); stages keep their
    own tested providers.
What changes is who runs what and when:
  * one job board over both cards, longest trials first; a stage starts only when no other process holds a trial it
    needs (the old coordinator skipped held trials and would have withheld the arrangement claims);
  * independent work side by side: the half refits, the second initialisation beside visual_fit and geography, the
    three post-scoring stages; short closed-form trials fill a card whose main job is in a CPU phase (GPU idle);
  * every job runs in its own systemd unit, so this scheduler can be revised and restarted without touching a job;
  * monitoring: status.json, events.log, per-pass progress, resume of interrupted trials after a back-off.
Modes: run-trial | run | status
"""
from __future__ import annotations
import argparse, fcntl, hashlib, json, os, shlex, signal, subprocess, sys, time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

R = Path('/home/jubooz/landscape_signatures')
GP = R / 'graph_pipeline'
sys.path[:0] = [str(GP), str(R / 'scripts/one_off')]
import mlaxes_readahead_v2_20261003 as RA  # noqa: E402  (v2: batches range-checked, failing batches re-read)
import mlaxes_initmemo_20261003 as MEMO  # noqa: E402  (per-iteration init and per-batch evaluation checkpoints)

PY = '/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python'
GEN = 'mlaxes_20261002'
OUT = GP / 'outputs_v2_vitl_multilevel_axes_20261002'
ORCH = OUT / 'orchestration'
REG = ORCH / 'registry.json'
RCD = ORCH / 'rc'
LOGS = R / 'v2_data/logs'
LOCKS = R / 'v2_data/gpu_locks'
GATE = R / 'scripts/one_off/_gated_run.sh'
UNIT = os.environ.get('MLAXES_UNIT', '')
PREFIX = 'mlaxes-20261003-job-'
CORES = {(1, 'main'): '0-9', (0, 'main'): '10-19', (1, 'fill'): '20-23', (0, 'fill'): '20-23', 'cpu': '20-23'}
READERS = {'main': 8, 'fill': 3}
CARD_ORDER = (1, 0)                                 # the 4090 first (not the display card), as _gpu_slot.sh 'any'
STREAM_GB_PER_PASS = {'fit': 280.6, 'fitA': 234.0, 'fitB': 225.3}   # measured 2026-10-03 from the span rules
RELEASE = ['production_fit', 'calibrate', 'final_test', 'freeze', 'corpus_score']
AFTER_SCORE = ['place_estimates', 'local_extensions', 'characterize']
MAX_TRIAL_ATTEMPTS, RETRY_AFTER_S = 12, 30   # 6 -> 12 at 18:5x: a crash costs one pass at most (checkpoints), so retry
FILL_IDLE_POLLS, FILL_UTIL, FILL_RAM_GB = 4, 40, 40
FINAL = ('converged', 'unconverged', 'failed')
RUNNER = R / 'scripts/one_off/mlaxes_stage_runner_20261003.py'      # tested cli stage with checked reads (review gate b)
REPLAY = R / 'scripts/one_off/mlaxes_integrity_replay_20261003.py'  # integrity replay before visual_fit (review gate a)
REPLAY_DIR = ORCH / 'replay'
MAX_REPLAY_ATTEMPTS = 6       # two attempts were lost to a wrong scratch path (12:50-12:55)
# replays are capped and are the first to be killed if memory runs short, so they can never take the fits down
# (16:29: an unbounded evaluation memo grew one replay to 67 GB; memo fixed, cap kept as the guard)
REPLAY_PROPS = ('ManagedOOMPreference=none', 'MemoryMax=48G', 'OOMScoreAdjust=500')
# provisional global-axis preview (user directive 2026-10-04 11:52): first free card once the candidate has converged and
# written its selection evaluation; freeze_axes into the production cache, sample scores; then images + page on CPU
PREVIEW = R / 'scripts/one_off/mlaxes_preview_20261004.py'
PREVIEW_DIR = OUT / 'preview_global_axes_20261004' / 'candidate'
PREVIEW_PROPS = ('ManagedOOMPreference=none', 'MemoryMax=64G', 'OOMScoreAdjust=300')


def preview_gpu_done():
    p = PREVIEW_DIR / 'freeze.json'
    return p.exists() and json.loads(p.read_text()).get('status') == 'complete' and (PREVIEW_DIR / 'score.json').exists()


def preview_cpu_done():
    return (PREVIEW_DIR / 'preview.json').exists()


# preliminary geography for the candidate (same directive, item 4): certify_geography, then the formal stage's first steps
GEOPREP = R / 'scripts/one_off/mlaxes_geo_prep_20261004.py'
GEOPREP_REC = OUT / 'geographic_production' / 'preliminary_prep.json'
GEOPREP_PROPS = ('ManagedOOMPreference=none', 'MemoryMax=80G', 'OOMScoreAdjust=300')
# attempts 1-2 failed identically on card 0 (display 5090) in the first head fit (CUDA unspecified launch failure,
# geo_local.window_weights, ~1 h in); attempt 3 stopped at 21:2x; one diagnostic attempt on card 1 (no display)
GEOPREP_CARDS, GEOPREP_MAX_ATTEMPTS = (), 20     # 5090 first (user 2026-10-04); paused 11:20-13:07 2026-10-05 (statistics-path
                                                 # alternation built); paused again after the third screen length (~15:50) until
                                                 # the hardware-fitted dense limit (user 15:14) is certified; then back to (0,)
GEOPREP_BACKUP_CARD, GEOPREP_BACKUP_AFTER = 1, 4  # user 2026-10-05 10:1x: the 4090 is the backup: after 4 consecutive failed attempts on the 5090


# the formal geography stage waits for explicit authorization (spec 2026-10-05: resumed only after the repaired solver
# passes, under the user's execution authorization); written by hand: {"authorized_by": ..., "time": ..., "note": ...}
GEO_AUTH = ORCH / 'geography_authorized.json'


def geography_authorized():
    return GEO_AUTH.exists()


def geoprep_done():
    return GEOPREP_REC.exists() and json.loads(GEOPREP_REC.read_text()).get('status') != 'running'
DECISIVE = ['b58d6010b9b1547b9401cbb7b5f0cf0d7dc193dbf3ae59ddb2027859840898e4',
            '22b09e7e589cdec9c6b70b4cf60e3977696d10f5b0841ae2522c259a834d7a3d',
            '46824f4c7f13ae8738ac0385841c54958dfd7aef53fb9c0448b92939008a80ce']


def replay_jobs():
    jobs = [dict(name='replay:moments', kind='replay', key='moments', est=1.5)]
    jobs += [dict(name=f'replay:trial:{h[:8]}', kind='replay', key=h, est=2.5) for h in DECISIVE]
    return jobs


def replay_done(j):
    if j['key'] == 'moments':
        p = REPLAY_DIR / 'moments_verdict.json'
        return p.exists() and bool(json.loads(p.read_text()).get('complete'))
    return (REPLAY_DIR / f"trial_{j['key'][:12]}.json").exists()


def replay_verdict():
    """None while incomplete, else the integrity_replay.json verdict dict."""
    p = REPLAY_DIR / 'integrity_replay.json'
    return json.loads(p.read_text()) if p.exists() else None


def now():
    return time.strftime('%m-%d %H:%M:%S')


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def atomic_json(p, d):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_name(p.name + '.tmp'); t.write_text(json.dumps(d, indent=2, default=str) + '\n'); os.replace(t, p)


def event(msg):
    """One line per event; the session monitor tails this file."""
    ORCH.mkdir(parents=True, exist_ok=True)
    line = f'[orchestrator {now()}] {msg}'
    with open(ORCH / 'events.log', 'a') as f:
        f.write(line + '\n')
    print(line, flush=True)


# ===================================================================================================== jobs
def load_plan():
    return json.loads((OUT / 'selection' / 'selection.json').read_text())['production_plan']


def seed1_config(F):
    """finalize_production: second = replace(main_cfg, seed=1, init='pca'), main_cfg = the nominee's config. Built for
    the registered candidate; finalize reuses it only if the candidate is the visual nominee."""
    cand = next(r for r in load_plan() if r['role'] == 'candidate' and r['stream'] == 'fit')
    return replace(F.TrialConfig.from_dict(cand['config']), seed=1, init='pca')


def job_list():
    """Remaining visual plan trials and the second initialisation; est (hours) only orders the board."""
    from explanatory_axes.multilevel import fit as F
    jobs = []
    for r in load_plan():
        cfg = F.TrialConfig.from_dict(r['config'])
        assert cfg.hash() == r['hash'], 'plan hash mismatch'
        est = (0.6 if cfg.Q == 0 else (13.0 if cfg.stream == 'fit' else 7.0)) + (1.2 if cfg.reassign_positions else 0.0)
        jobs.append(dict(name=f"{r['role']}:{cfg.stream}", kind='plan', cfg=r['config'], hash=r['hash'], est=est,
                         light=cfg.Q == 0))
    s1 = seed1_config(F)
    jobs.append(dict(name='second_initialisation:fit', kind='seed1', cfg=s1.as_dict(), hash=s1.hash(), est=13.0,
                     light=False))
    jobs += control_jobs(F)
    return jobs


def control_jobs(F):
    """The three alpha-matched visual controls of the joint comparison (amendment 5.4 grid; geo-prep's 'matched_beta_zero':
    alpha in ALPHA_JOINT, beta 0, no heads, init 'extend:' the candidate). They need no geography, only the converged
    candidate, so they run on the idle local cards while the geography screen runs elsewhere (user 'go' 2026-10-06)."""
    from dataclasses import replace
    from explanatory_axes.multilevel import search as S
    plan = load_plan()
    cand = next(r for r in plan if r['role'] == 'candidate' and r['config']['stream'] == 'fit')
    vcfg = F.TrialConfig.from_dict(cand['config'])
    out = []
    for a in S.ALPHA_JOINT:
        cfg = replace(vcfg, alpha=a, beta=0., heads=(), init='extend:' + vcfg.hash()).canonical()
        out.append(dict(name=f'matched_beta_zero:alpha{a:g}', kind='control', cfg=cfg.as_dict(), hash=cfg.hash(), est=6.0,
                        light=False, cards=(0,) if (ORCH / 'control_4090_adapter_oom.json').exists() else (1, 0)))
        # The tested buffer-reuse adapter saves 1 GiB; try the 4090 with bounded
        # batches. One exhausted OOM under that adapter pins controls to the 5090.
    return out


def trial_state(F, store, cfg_dict):
    """'converged' | 'unconverged' | 'failed' (final outcomes of the tested trial) or None (not finished)."""
    rec = F.trial_record(store, F.TrialConfig.from_dict(cfg_dict))
    return None if rec is None else rec['status']


def cmd_run_trial(a):
    """One registered trial on the visible card, called exactly as production.run calls it, read-ahead provider."""
    from explanatory_axes.multilevel import config as C, fit as F, moments as MO
    import torch
    from explanatory_axes.multilevel.execution import run_resilient_trial
    from explanatory_axes.multilevel.store import Store, StageRefused
    if not RA.certified():
        raise SystemExit('read-ahead certification absent or for another module version')
    store = Store(C.generation(GEN))
    store.verify('select')
    job = next(j for j in job_list() if j['hash'] == a.hash)
    cfg = F.TrialConfig.from_dict(job['cfg'])
    assert cfg.hash() == a.hash
    args = SimpleNamespace(device='cuda', card=a.card, threads=a.threads)
    MO.set_threads(args); device, name = MO.device_of(args)
    provider = RA.provider_class()(store, readers=a.readers, depth=a.depth)
    visual_memory = None
    if job['kind'] == 'control':
        from mlaxes_visual_memory_20261006 import install as install_visual_memory
        visual_memory = install_visual_memory()
        if a.card == 1:  # the 24 GiB card: leave room beside the two 8 GiB fixed Grams
            provider.fit_batch = min(provider.fit_batch, 128)
            provider.eval_batch = min(provider.eval_batch, 128)
    t0 = time.time()
    rec_path = ORCH / 'jobs' / f'{a.hash}.json'
    base = dict(name=job['name'], hash=a.hash, kind=job['kind'], card=a.card, device=name, unit=UNIT, pid=os.getpid(),
                provider='mlaxes_readahead_v2_20261003.ReadAheadProvider', readahead_sha256=RA.MODULE_SHA256,
                orchestrator_sha256=sha_file(__file__), readers=a.readers, depth=a.depth, started=now())
    init_memo = MEMO.InitMemo(a.hash, log=lambda m: print(f'[{now()}] {m}', flush=True)).install()
    eval_memo = MEMO.EvalMemo(a.hash, log=lambda m: print(f'[{now()}] {m}', flush=True)).install()
    base.update(checkpoints=dict(module_sha256=MEMO.MODULE_SHA256, init_memo=str(init_memo.dir), eval_memo=str(eval_memo.dir),
                                 eval_entries_loaded=len(eval_memo.memo)))
    base['visual_memory_adapter'] = visual_memory
    atomic_json(rec_path, dict(base, status='running'))
    try:
        rec = run_resilient_trial(store, cfg, device, provider=provider, decisive=True)
    except torch.cuda.OutOfMemoryError as error:
        if job['kind'] == 'control' and a.card == 1 and visual_memory is not None:
            failure = dict(base, status='resource_oom', reason=str(error), seconds=time.time() - t0)
            atomic_json(ORCH / 'control_4090_adapter_oom.json', failure)
            atomic_json(rec_path, failure)
        raise
    except StageRefused as error:
        eval_memo.flush()
        atomic_json(rec_path, dict(base, status='held', reason=str(error), seconds=time.time() - t0))
        raise SystemExit(75)
    finally:
        eval_memo.flush()
    memo_stats = dict(init=init_memo.stats, evaluation=eval_memo.stats)
    if rec['status'] in FINAL:      # finished: the checkpoints of this trial are no longer needed
        init_memo.clear(); eval_memo.clear()
    atomic_json(rec_path, dict(base, status=rec['status'], reason=rec.get('reason'), seconds=time.time() - t0,
                               finished=now(), checkpoint_reuse=memo_stats))
    raise SystemExit(0 if rec['status'] in FINAL else 4)


# ===================================================================================================== units
def sh(*a, **k):
    return subprocess.run(list(a), capture_output=True, text=True, **k)


def unit_active(unit):
    """True unless systemd says the unit is not running. A failed query (user manager unreachable: 2026-10-04 00:26,
    when this returned False for live jobs and the scheduler reaped and tried to relaunch them) counts as running."""
    r = sh('systemctl', '--user', 'is-active', unit)
    state = r.stdout.strip()
    if state in ('inactive', 'failed') or (r.returncode in (3, 4) and state in ('', 'unknown')):
        return False
    return True


def unit_main_pid(unit):
    try:
        return int(sh('systemctl', '--user', 'show', unit, '-p', 'MainPID', '--value').stdout.strip() or 0)
    except ValueError:
        return 0


def env_for(card):
    e = dict(PYTHONPATH=str(GP), PYTHONUNBUFFERED='1', PYTHONFAULTHANDLER='1', OMP_NUM_THREADS='8', MKL_NUM_THREADS='8',
             OPENBLAS_NUM_THREADS='8', NUMEXPR_NUM_THREADS='8')
    if card is not None:
        e.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(card),
                 PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', MLAXES_CARD=str(card))
    else:
        e['CUDA_VISIBLE_DEVICES'] = ''
    if os.environ.get('MLAXES_GEO_HOURS'):          # the geographic tranche limit reaches every job explicitly (2026-10-05)
        e['MLAXES_GEO_HOURS'] = os.environ['MLAXES_GEO_HOURS']
    return e


def launch(label, argv, card=None, cores='20-23', gate_gb=None, settle=60, props=('ManagedOOMPreference=avoid',)):
    """A job in its own transient user unit: taskset, optional RAM gate, rc written to orchestration/rc/<label>.rc."""
    unit = PREFIX + label
    RCD.mkdir(parents=True, exist_ok=True)
    rc = RCD / f'{label}.rc'
    rc.unlink(missing_ok=True)
    log = LOGS / f'mlaxes_20261003_job_{label}.log'
    inner = ['taskset', '-c', cores] + (['bash', str(GATE), str(gate_gb), f'mlaxes-{label}'] if gate_gb else []) + argv
    script = f'{shlex.join(inner)} >> {shlex.quote(str(log))} 2>&1; echo $? > {shlex.quote(str(rc))}'
    env = dict(env_for(card), SETTLE_S=str(settle), MLAXES_UNIT=unit)
    sh('systemctl', '--user', 'reset-failed', unit)
    with open(log, 'a') as f:
        f.write(f'\n[{now()}] LAUNCH unit={unit} card={card} {shlex.join(inner)}\n')
    cmd = ['systemd-run', '--user', '--unit', unit, '--working-directory', str(GP)] + [x for q in props for x in ('-p', q)]
    cmd += [f'--setenv={k}={v}' for k, v in env.items()] + ['/usr/bin/bash', '-c', script]
    r = sh(*cmd)
    if r.returncode != 0:
        raise RuntimeError(f'systemd-run failed for {unit}: {r.stderr.strip()}')
    return unit


def finished_rc(label):
    p = RCD / f'{label}.rc'
    try:
        return int(p.read_text().strip())
    except Exception:
        return None


def cli(stage, card, extra=()):
    """`cli <stage> [positional...] --gen GEN [--device cuda --card N --threads 8]`, the replaced drivers' form."""
    return [PY, '-u', '-m', 'explanatory_axes.multilevel.cli', stage] + list(extra) + ['--gen', GEN] + (
        ['--device', 'cuda', '--card', str(card), '--threads', '8'] if card is not None else [])


def run_cpu(argv, label):
    """Short CPU step (verify, certification checks), synchronous in this process."""
    log = LOGS / f'mlaxes_20261003_job_{label}.log'
    with open(log, 'a') as f:
        f.write(f'\n[{now()}] RUN {shlex.join(argv)}\n'); f.flush()
        return subprocess.run(['taskset', '-c', CORES['cpu']] + argv, cwd=str(GP), env=dict(os.environ, **env_for(None)),
                              stdout=f, stderr=subprocess.STDOUT).returncode


def receipt_exists(stage):
    return (OUT / 'receipts' / f'{stage}.done.json').exists()


def verified(stage):
    return receipt_exists(stage) and run_cpu(cli('verify', None, [stage]), f'verify_{stage}') == 0


def write_rc(stage, rc):
    (OUT / 'rc').mkdir(exist_ok=True)
    (OUT / 'rc' / f'{stage}.rc').write_text(f'{rc}\n')


def gpu_util():
    out = sh('nvidia-smi', '--query-gpu=index,utilization.gpu', '--format=csv,noheader,nounits').stdout
    return {int(a): int(b) for a, b in (l.split(', ') for l in out.strip().splitlines())}


def ram_available_gb():
    return int(sh('free', '-g').stdout.splitlines()[1].split()[6])


# ===================================================================================================== orchestrator
class Cards:
    """Flocks of v2_data/gpu_locks/card<N>.lock (the _gpu_slot.sh protocol) and owner records, held by this scheduler."""

    def __init__(self):
        self.fds = {}

    def take(self):
        LOCKS.mkdir(parents=True, exist_ok=True)
        for n in CARD_ORDER:
            fd = open(LOCKS / f'card{n}.lock', 'a')
            fcntl.flock(fd, fcntl.LOCK_EX)
            self.fds[n] = fd
            atomic_json(LOCKS / f'card{n}.owner.json', dict(lane=GEN, name='mlaxes-orchestrator', unit=UNIT,
                                                         pid=os.getpid(), card=n, since=now(), cmd=str(Path(__file__))))
        event(f'cards {list(self.fds)} held')

    def release(self):
        for n, fd in self.fds.items():
            (LOCKS / f'card{n}.owner.json').unlink(missing_ok=True)
            fcntl.flock(fd, fcntl.LOCK_UN); fd.close()
        self.fds = {}


def cmd_run(a):
    """The job board. On-disk truth (trial records, stage receipts, unit states, rc files) decides; restartable."""
    from explanatory_axes.multilevel import config as C, fit as F
    from explanatory_axes.multilevel.store import Store
    if not RA.certified():
        raise SystemExit('read-ahead certification absent or for another module version')
    store = Store(C.generation(GEN))
    store.verify('select')
    cards = Cards(); cards.take()
    stop = {'flag': False}
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__('flag', True))
    jobs = job_list()
    by_hash = {j['hash']: j for j in jobs}
    s1 = next(j for j in jobs if j['kind'] == 'seed1')
    plan = [j for j in jobs if j['kind'] == 'plan']
    replays = replay_jobs()
    reg = json.loads(REG.read_text()) if REG.exists() else {}
    attempts = {k: v for k, v in (json.loads((ORCH / 'attempts.json').read_text()).items()
                                  if (ORCH / 'attempts.json').exists() else {}.items())}
    retry_at, blocked = {}, set()
    stage_done = {s: receipt_exists(s) for s in ['visual_fit', 'geographic_fit'] + RELEASE + AFTER_SCORE + ['report']}
    checked = {'geography': finished_rc('check-geography') == 0, 'release': finished_rc('check-release') == 0}
    idle_polls = {n: 0 for n in CARD_ORDER}
    halted = None
    geo_budget_held = None      # 2026-10-05: geographic_fit exit 79 = budget tranche reached (resumable); held until restart
    event(f'START (orchestrator {sha_file(__file__)[:12]}, read-ahead {RA.MODULE_SHA256[:12]}): '
          f'{sum(trial_state(F, store, j["cfg"]) is None for j in jobs)} of {len(jobs)} trials to fit; '
          f'stages done: {[s for s, d in stage_done.items() if d]}; registered units: {list(reg)}')

    def save():
        atomic_json(REG, reg); atomic_json(ORCH / 'attempts.json', attempts)

    def slots(card):
        return {v['slot']: u for u, v in reg.items() if v.get('card') == card}

    def held_hashes():
        return {v['hash'] for v in reg.values() if v.get('hash')}

    def stages_running():
        return {v['name'] for v in reg.values() if v['kind'] == 'stage'}

    def start_trial(card, slot, j):
        attempts[j['hash']] = attempts.get(j['hash'], 0) + 1
        label = f"trial-{j['name'].replace(':', '-').replace('_', '-')}-{j['hash'][:8]}-a{attempts[j['hash']]}"
        argv = [PY, '-u', str(Path(__file__)), 'run-trial', '--hash', j['hash'], '--card', str(card),
                '--readers', str(READERS[slot])]
        try:
            unit = launch(label, argv, card, CORES[(card, slot)], gate_gb=32, settle=60)
        except RuntimeError as error:      # e.g. the user manager briefly unreachable: retry, never exit
            attempts[j['hash']] -= 1; retry_at[j['hash']] = time.time() + 120
            event(f"ALERT card {card}/{slot}: launch of {j['name']} failed ({str(error)[:160]}); retry in 2 min"); return
        reg[unit] = dict(label=label, card=card, slot=slot, kind=j['kind'], name=j['name'], hash=j['hash'],
                         started=time.time())
        save()
        event(f"card {card}/{slot}: START {j['name']} {j['hash'][:12]} (attempt {attempts[j['hash']]}, unit {unit})")

    def start_preview(card):
        attempts['preview'] = attempts.get('preview', 0) + 1
        label = f"preview-gpu-a{attempts['preview']}"
        script = f"{PY} -u {PREVIEW} freeze --card {card} && {PY} -u {PREVIEW} score --card {card}"
        try:
            unit = launch(label, ['/usr/bin/bash', '-c', script], card, CORES[(card, 'main')], gate_gb=24, settle=30,
                          props=PREVIEW_PROPS)
        except RuntimeError as error:
            attempts['preview'] -= 1
            event(f"ALERT card {card}: launch of the preview failed ({str(error)[:160]}); retried next poll"); return
        reg[unit] = dict(label=label, card=card, slot='main', kind='preview', name='preview:axes+scores', started=time.time())
        save()
        event(f"card {card}: START preview axes + sample scores (attempt {attempts['preview']}, unit {unit})")

    def start_preview_cpu():
        attempts['preview-cpu'] = attempts.get('preview-cpu', 0) + 1
        label = f"preview-cpu-a{attempts['preview-cpu']}"
        script = f"{PY} -u {PREVIEW} images && {PY} -u {PREVIEW} html"
        try:
            unit = launch(label, ['/usr/bin/bash', '-c', script], None, CORES['cpu'], gate_gb=8, settle=10, props=PREVIEW_PROPS)
        except RuntimeError as error:
            attempts['preview-cpu'] -= 1
            event(f"ALERT launch of the preview page failed ({str(error)[:160]}); retried next poll"); return
        reg[unit] = dict(label=label, card=None, slot='cpu', kind='preview-cpu', name='preview:page', started=time.time())
        save()
        event(f"cpu: START preview images + page (attempt {attempts['preview-cpu']}, unit {unit})")

    def preview_candidate_ready():
        cj = next(j for j in plan if j['name'] == 'candidate:fit')
        cfg = F.TrialConfig.from_dict(cj['cfg'])
        return (trial_state(F, store, cj['cfg']) == 'converged'
                and (F.trial_dir(store, cfg) / 'losses' / 'selection_summary.json').exists())

    def start_geoprep(card):
        attempts['geoprep'] = attempts.get('geoprep', 0) + 1
        label = f"geoprep-a{attempts['geoprep']}"
        script = f"{PY} -u {GEOPREP} run --card {card}"   # certifies only if needed
        try:
            unit = launch(label, ['/usr/bin/bash', '-c', script], card, CORES[(card, 'main')], gate_gb=32, settle=60,
                          props=GEOPREP_PROPS)
        except RuntimeError as error:
            attempts['geoprep'] -= 1
            event(f"ALERT card {card}: launch of the geography prep failed ({str(error)[:160]}); retried next poll"); return
        reg[unit] = dict(label=label, card=card, slot='main', kind='geoprep', name='geoprep:candidate', started=time.time())
        save()
        event(f"card {card}: START preliminary geography (certify_geography, screen, alpha>0 comparisons; attempt "
              f"{attempts['geoprep']}, unit {unit})")

    def geoprep_wanted(card):
        backup = card == GEOPREP_BACKUP_CARD and attempts.get('geoprep_fail_streak', 0) >= GEOPREP_BACKUP_AFTER
        return ((card in GEOPREP_CARDS or backup) and preview_gpu_done() and not geoprep_done()
                and attempts.get('geoprep', 0) < GEOPREP_MAX_ATTEMPTS
                and not any(v['kind'] == 'geoprep' for v in reg.values()) and preview_candidate_ready())

    def preview_wanted():
        return (not preview_gpu_done() and attempts.get('preview', 0) < 4
                and not any(v['kind'] == 'preview' for v in reg.values()) and preview_candidate_ready())

    def start_stage(card, stage):
        attempts[stage] = attempts.get(stage, 0) + 1
        label = f"stage-{stage.replace('_', '-')}-a{attempts[stage]}"
        runner = R / 'scripts/cloud/geography/campaign_entry.py' if stage in ('geographic_fit','production_fit') else RUNNER
        argv = [PY, '-u', str(runner), stage, '--gen', GEN, '--device', 'cuda', '--card', str(card), '--threads', '8']
        try:
            unit = launch(label, argv, card, CORES[(card, 'main')], gate_gb=48, settle=300)
        except RuntimeError as error:
            attempts[stage] -= 1
            event(f"ALERT card {card}: launch of stage {stage} failed ({str(error)[:160]}); retried next poll"); return
        reg[unit] = dict(label=label, card=card, slot='main', kind='stage', name=stage, started=time.time())
        save()
        event(f'card {card}: START stage {stage} (attempt {attempts[stage]}, unit {unit})')

    def start_check(card, name, argv):
        label = f'check-{name}'
        try:
            unit = launch(label, argv, card, CORES[(card, 'main')], gate_gb=4, settle=5)
        except RuntimeError as error:
            event(f"ALERT card {card}: launch of check {name} failed ({str(error)[:160]}); retried next poll"); return
        reg[unit] = dict(label=label, card=card, slot='main', kind='check', name=name, started=time.time())
        save()
        event(f'card {card}: START check {name} (unit {unit})')

    def start_replay(card, slot, j):
        attempts[j['name']] = attempts.get(j['name'], 0) + 1
        label = j['name'].replace(':', '-') + f"-a{attempts[j['name']]}"
        argv = [PY, '-u', str(REPLAY)] + (['moments'] if j['key'] == 'moments' else ['trial', '--hash', j['key']]) + \
               ['--card', str(card)]
        try:
            unit = launch(label, argv, card, CORES[(card, slot)], gate_gb=32, settle=60, props=REPLAY_PROPS)
        except RuntimeError as error:
            attempts[j['name']] -= 1
            event(f"ALERT card {card}/{slot}: launch of {j['name']} failed ({str(error)[:160]}); retried next poll"); return
        reg[unit] = dict(label=label, card=card, slot=slot, kind='replay', name=j['name'], started=time.time())
        save()
        event(f"card {card}/{slot}: START {j['name']} (attempt {attempts[j['name']]}, unit {unit})")

    def release_verify(stage):
        return run_cpu([PY, '-m', 'explanatory_axes.multilevel.certify_release', '--verify'], f'release_verify_{stage}') == 0

    while not stop['flag']:
        # ---------------------------------------------------------------- reap finished units
        for unit, v in list(reg.items()):
            if unit_active(unit):
                continue
            rc = finished_rc(v['label'])
            hours = (time.time() - v['started']) / 3600
            if v['kind'] in ('plan', 'seed1', 'control'):
                j = by_hash[v['hash']]
                st = trial_state(F, store, j['cfg'])
                event(f"card {v['card']}/{v['slot']}: END {v['name']} rc={rc} status={st} after {hours:.2f} h")
                if st is None:
                    retry_at[v['hash']] = time.time() + RETRY_AFTER_S
                    if attempts.get(v['hash'], 0) >= MAX_TRIAL_ATTEMPTS:
                        blocked.add(v['hash'])
                        event(f"ALERT {v['name']} did not finish in {attempts[v['hash']]} attempts; blocked, other "
                              f"work continues (log mlaxes_20261003_job_{v['label']}.log)")
            elif v['kind'] == 'recovery2048':
                event(f"card {v['card']}: END preserved2048 recovery rc={rc} after {hours:.2f} h")
                atomic_json(ORCH / 'recovery2048_outcome.json', dict(rc=rc, unit=unit, finished=now()))
            elif v['kind'] == 'replay':
                j = next(x for x in replays if x['name'] == v['name'])
                ok = replay_done(j)
                event(f"card {v['card']}/{v['slot']}: END {v['name']} rc={rc} done={ok} after {hours:.2f} h")
                if not ok and attempts.get(v['name'], 0) >= MAX_REPLAY_ATTEMPTS:
                    halted = f"integrity replay {v['name']} did not finish in {MAX_REPLAY_ATTEMPTS} attempts"
                    event(f'ALERT {halted}; visual_fit stays closed')
                if all(replay_done(x) for x in replays) and replay_verdict() is None:
                    rcv = run_cpu([PY, '-u', str(REPLAY), 'verdict'], 'replay_verdict')
                    vd = replay_verdict() or {}
                    event(f"integrity replay verdict: consistent={vd.get('consistent')} (rc={rcv}); "
                          f"moments bitwise equal={vd.get('moments_all_bitwise_equal')}; trials={vd.get('trials')}")
                    if not vd.get('consistent'):
                        halted = 'integrity replay inconsistent; visual_fit stays closed (review gate a)'
                        event(f'ALERT {halted}')
            elif v['kind'] == 'preview':
                ok = preview_gpu_done()
                event(f"card {v['card']}: END preview axes + scores rc={rc} done={ok} after {hours:.2f} h")
            elif v['kind'] == 'geoprep':
                st = json.loads(GEOPREP_REC.read_text()).get('status') if GEOPREP_REC.exists() else None
                attempts['geoprep_fail_streak'] = 0 if (rc == 0 or (st and st != 'running')) else attempts.get('geoprep_fail_streak', 0) + 1
                event(f"card {v['card']}: END preliminary geography rc={rc} status={st} after {hours:.2f} h "
                      f"(consecutive failures {attempts['geoprep_fail_streak']})")
            elif v['kind'] == 'preview-cpu':
                ok = preview_cpu_done()
                event(f"cpu: END preview page rc={rc} done={ok} after {hours:.2f} h (page {PREVIEW_DIR / 'index.html'})")
            elif v['kind'] == 'check':
                ok = rc == 0
                checked['geography' if v['name'] == 'geography' else 'release'] = ok
                event(f"card {v['card']}: check {v['name']} rc={rc}")
                if not ok:
                    halted = f"certification check {v['name']} failed (rc={rc})"
                    event(f'ALERT {halted}; no further stage starts until inspected')
            elif v['name'] == 'geographic_fit' and rc == 79:
                # resumable budget stop (geographic_campaign EXIT_BUDGET_INTERRUPTED): no receipt, nothing lost; never a
                # failure; not relaunched at the same limit (raise MLAXES_GEO_HOURS and restart the scheduler to resume)
                write_rc(v['name'], 79); attempts[v['name']] -= 1
                geo_budget_held = 'geographic_fit stopped at its budget tranche (resumable); raise MLAXES_GEO_HOURS and restart'
                event(f"card {v['card']}: HELD stage geographic_fit after {hours:.2f} h: {geo_budget_held}")
            elif v['name'] == 'production_fit' and rc == 79:
                write_rc(v['name'],79);attempts[v['name']]-=1
                halted='production geography refits reached the shared budget boundary; checkpoints retained'
                event(f"card {v['card']}: HELD stage production_fit after {hours:.2f} h: {halted}")
            else:
                stage = v['name']
                if rc == 0 and verified(stage):
                    write_rc(stage, 0); stage_done[stage] = True
                    event(f"card {v['card']}: DONE stage {stage} after {hours:.2f} h")
                else:
                    write_rc(stage, rc if rc is not None else -1)
                    event(f"card {v['card']}: FAILED stage {stage} rc={rc} after {hours:.2f} h (attempt {attempts[stage]})")
                    if attempts[stage] >= 2:
                        halted = f'stage {stage} failed twice (rc={rc}); checkpoints preserved'
                        event(f'ALERT {halted}; no further stage starts until inspected')
            sh('systemctl', '--user', 'reset-failed', unit)
            del reg[unit]
            save()

        # ---------------------------------------------------------------- start new work on free main slots
        util = gpu_util()
        for n in CARD_ORDER:
            idle_polls[n] = idle_polls[n] + 1 if util.get(n, 100) < FILL_UTIL else 0
        if (preview_gpu_done() and not preview_cpu_done() and attempts.get('preview-cpu', 0) < 4
                and not any(v['kind'] == 'preview-cpu' for v in reg.values())):
            start_preview_cpu()
        for card in CARD_ORDER:
            busy = held_hashes()
            plan_open = [j for j in plan if trial_state(F, store, j['cfg']) is None]
            visual_ready = not plan_open and not any(v['kind'] == 'plan' for v in reg.values())
            s1_open = trial_state(F, store, s1['cfg']) is None

            def ready(j):
                return j['hash'] not in busy and j['hash'] not in blocked and time.time() >= retry_at.get(j['hash'], 0)

            sl = slots(card)
            if 'main' not in sl:
                recovery = ORCH / 'recovery2048_request.json'
                if card == 0 and recovery.exists() and not (ORCH / 'recovery2048_outcome.json').exists():
                    request = json.loads(recovery.read_text())
                    if request.get('approved') and not any(v['kind'] == 'recovery2048' for v in reg.values()):
                        script = R / 'v2_data/mlaxes_h200_20261005/local_recovery_20261007/recover.py'
                        if sha_file(script) != request['sha256']:
                            raise RuntimeError('2048 recovery script changed after queue authorization')
                        label = 'recovery2048-20261007'
                        unit = launch(label, [PY, '-u', str(script)], card, CORES[(card, 'main')], gate_gb=80, settle=60)
                        reg[unit] = dict(label=label, card=card, slot='main', kind='recovery2048', name='preserved2048', started=time.time())
                        save()
                        event(f'card {card}: START preserved2048 recovery through existing RAM gate')
                        continue
                # longest open trial first; one waiting out its short retry back-off keeps its priority (the card waits)
                if preview_wanted():
                    start_preview(card); continue
                if geoprep_wanted(card):
                    start_geoprep(card); continue
                # the second initialisation joins the longest-first queue (it depends only on the selection; finalize
                # reuses it by hash when the candidate is the visual nominee), so no card idles beside it at the end
                controls_open = [j for j in job_list() if j['kind'] == 'control' and trial_state(F, store, j['cfg']) is None] \
                    if trial_state(F, store, next(j for j in plan if j['name'] == 'candidate:fit')['cfg']) == 'converged' else []
                pool = plan_open + ([s1] if s1_open else []) + controls_open
                todo = sorted([j for j in pool if j['hash'] not in busy and j['hash'] not in blocked
                               and card in j.get('cards', CARD_ORDER)],
                              key=lambda j: -j['est'])
                if todo:
                    if ready(todo[0]):
                        start_trial(card, 'main', todo[0])
                    continue
                rep_open = [j for j in replays if not replay_done(j) and j['name'] not in
                            {v['name'] for v in reg.values()} and attempts.get(j['name'], 0) < MAX_REPLAY_ATTEMPTS]
                if rep_open and not halted:
                    start_replay(card, 'main', rep_open[0]); continue
                if halted:
                    continue
                vd = replay_verdict()
                if visual_ready and not stage_done['visual_fit'] and 'visual_fit' not in stages_running() \
                        and vd is not None and vd.get('consistent'):
                    start_stage(card, 'visual_fit'); continue
                if visual_ready and s1_open and ready(s1):
                    start_trial(card, 'main', s1); continue
                if stage_done['visual_fit'] and not stage_done['geographic_fit'] and 'geographic_fit' not in stages_running() \
                        and geography_authorized() and not geo_budget_held:
                    if not checked['geography']:
                        if not any(v['kind'] == 'check' for v in reg.values()):
                            start_check(card, 'geography', [PY, '-m', 'explanatory_axes.multilevel.certify_geography'])
                        continue
                    start_stage(card, 'geographic_fit'); continue
                if stage_done['geographic_fit'] and not s1_open and s1['hash'] not in busy:
                    if not checked['release']:
                        if not any(v['kind'] == 'check' for v in reg.values()):
                            start_check(card, 'release', [PY, '-u', '-m', 'explanatory_axes.multilevel.certify_release'])
                        continue
                    nxt = next((s for s in RELEASE if not stage_done[s]), None)
                    if nxt is not None:
                        if nxt not in stages_running():
                            if not release_verify(nxt):
                                halted = f'certify_release --verify before {nxt}'; event(f'ALERT {halted}'); continue
                            start_stage(card, nxt)
                        continue
                    todo_s = [s for s in AFTER_SCORE if not stage_done[s] and s not in stages_running()]
                    if todo_s:
                        if not release_verify(todo_s[0]):
                            halted = f'certify_release --verify before {todo_s[0]}'; event(f'ALERT {halted}'); continue
                        start_stage(card, todo_s[0]); continue
                    if all(stage_done[s] for s in AFTER_SCORE) and not stage_done['report'] and 'report' not in stages_running():
                        if release_verify('report'):
                            start_stage(card, 'report')
                        continue
            elif 'fill' not in sl and not halted and ram_available_gb() >= FILL_RAM_GB and \
                    [j for j in replays if not replay_done(j) and j['name'] not in {v['name'] for v in reg.values()}
                     and attempts.get(j['name'], 0) < MAX_REPLAY_ATTEMPTS]:
                rep_open = [j for j in replays if not replay_done(j) and j['name'] not in {v['name'] for v in reg.values()}
                            and attempts.get(j['name'], 0) < MAX_REPLAY_ATTEMPTS]
                pick = rep_open[0] if card == 0 or rep_open[0]['key'] != 'moments' else (rep_open[1] if len(rep_open) > 1 else None)
                if pick is not None:
                    start_replay(card, 'fill', pick)
            elif 'fill' not in sl and idle_polls[card] >= FILL_IDLE_POLLS and ram_available_gb() >= FILL_RAM_GB:
                # the main job is in a CPU phase (GPU idle): a short closed-form plan trial uses the card meanwhile
                light = sorted([j for j in plan_open if j['light'] and ready(j)], key=lambda j: -j['est'])
                if light:
                    start_trial(card, 'fill', light[0]); idle_polls[card] = 0
        if stage_done['report']:
            event('COMPLETE: report written; cards released')
            break
        try:
            write_status(store, F, reg, jobs, stage_done, halted, blocked, util)
        except Exception as error:  # monitoring must never stop the board
            print(f'status error: {error}', flush=True)
        time.sleep(30)
    cards.release()
    event('orchestrator exit (running job units continue; a restarted orchestrator adopts them)')


# ===================================================================================================== monitoring
def python_pid(unit):
    pid = unit_main_pid(unit)
    if not pid:
        return None
    todo, seen = [pid], []
    while todo:
        p = todo.pop()
        seen.append(p)
        todo += [int(x) for x in sh('ps', '-o', 'pid=', '--ppid', str(p)).stdout.split()]
    for p in reversed(seen):
        try:
            if 'python' in open(f'/proc/{p}/comm').read():
                return p
        except OSError:
            pass
    return None


def trial_progress(h, stream, pid):
    d = OUT / 'trials' / h
    out = dict(passes=0)
    tp = d / 'trace.json'
    if tp.exists():
        try:
            out['passes'] = int(json.loads(tp.read_text()).get('passes') or 0)
            out['last_pass'] = time.strftime('%H:%M:%S', time.localtime(tp.stat().st_mtime))
        except Exception:
            pass
    if pid and stream in STREAM_GB_PER_PASS:
        try:
            rb = int(next(l.split()[1] for l in open(f'/proc/{pid}/io') if l.startswith('read_bytes')))
            out['data_passes_read'] = round(rb / 1e9 / STREAM_GB_PER_PASS[stream], 1)
        except Exception:
            pass
    return out


def write_status(store, F, reg, jobs, stage_done, halted, blocked, util):
    rows = []
    for j in jobs:
        st = trial_state(F, store, j['cfg'])
        unit = next((u for u, v in reg.items() if v.get('hash') == j['hash']), None)
        row = dict(name=j['name'], hash=j['hash'][:12], state=st or ('running' if unit else
                   ('blocked' if j['hash'] in blocked else 'queued')))
        if unit:
            v = reg[unit]
            row.update(card=v['card'], slot=v['slot'], unit=unit, running_h=round((time.time() - v['started']) / 3600, 2),
                       **trial_progress(j['hash'], j['cfg'].get('stream'), python_pid(unit)))
        rows.append(row)
    stages = [dict(unit=u, **{k: v[k] for k in ('name', 'card', 'kind')},
                   running_h=round((time.time() - v['started']) / 3600, 2)) for u, v in reg.items()
              if v['kind'] in ('stage', 'check', 'replay', 'recovery2048')]
    stages += [dict(name=j['name'], kind='replay', state='done' if replay_done(j) else 'pending') for j in replay_jobs()
               if not any(v.get('name') == j['name'] for v in reg.values())]
    atomic_json(ORCH / 'status.json', dict(updated=now(), unit=UNIT, halted=halted, trials=rows, running_stages=stages,
                                           stages=stage_done, gpu_util=util, ram_available_gb=ram_available_gb()))


def cmd_status(a):
    p = ORCH / 'status.json'
    if not p.exists():
        print('no status yet'); return
    s = json.loads(p.read_text())
    print(f"updated {s['updated']}  RAM available {s['ram_available_gb']} GB  GPU util {s['gpu_util']}  halted={s['halted']}")
    for r in s['trials']:
        print(f"  {r['state']:<11} card={r.get('card', '')!s:<2}{('/' + r['slot']) if r.get('slot') else '':<6} "
              f"passes={r.get('passes', '')!s:<3} read={r.get('data_passes_read', '')!s:<5} "
              f"h={r.get('running_h', '')!s:<5} {r['name']:<34} {r['hash']}")
    for r in s.get('running_stages', []):
        print(f"  {r['kind']} {r['name']} " + (f"card {r['card']} {r['running_h']} h" if 'card' in r else r.get('state', '')))
    vd = replay_verdict()
    print('integrity replay verdict:', None if vd is None else {k: vd.get(k) for k in ('complete', 'consistent')})
    print('stages:', ' '.join(f"{k}={'done' if v else '-'}" for k, v in s['stages'].items()))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='mode', required=True)
    t = sub.add_parser('run-trial'); t.add_argument('--hash', required=True); t.add_argument('--card', type=int, required=True)
    t.add_argument('--threads', type=int, default=8); t.add_argument('--readers', type=int, default=RA.READERS)
    t.add_argument('--depth', type=int, default=RA.DEPTH)
    sub.add_parser('run'); sub.add_parser('status')
    a = ap.parse_args()
    dict(**{'run-trial': cmd_run_trial}, run=cmd_run, status=cmd_status)[a.mode](a)
