#!/usr/bin/env python3
"""PRELIMINARY geographic screening and registered alpha>0 comparisons for the full candidate (user directive
2026-10-04 11:52, item 4). Claude, 2026-10-04.

The formal geographic_fit (geographic_campaign._run) needs the visual_fit receipt, which needs every visual refit. Its
first steps depend only on the visual nominee, which the selection names as the full candidate. This runs exactly those
first steps of _run, in its order, with its own expressions, on the candidate, through the checked reader:
  frozen-visual control (= the candidate itself, reused) -> G.screen into geographic_production/head_screen ->
  frozen_visual_posthoc -> for alpha in ALPHA_JOINT: matched_beta_zero, initial_beta_one.
Every new trial is preceded by the stage's own budget check, and all time of this process accrues to the stage's own
tranche (geographic_production/resources.json, MLAXES_GEO_HOURS) through one shared budget session (resources.open_session,
also used inside the screen and, budget repair 2026-10-05, inside every joint trial's passes and head fits: checks run within
every solve; work persists at interruption, joint fit states under the trial's head_fits/; restarts never reset it), so
the 12 h engineering bound is unchanged. Solver repair 2026-10-05: head fits use the package's reduced L solver (shared
with the formal stage) with fresh-residual acceptance and checkpointed statistics / fit states; the CG memo is the fixed
warm-start-only version (it never returns a saved result unverified and never alters earlier saves). A budget
interruption is recorded as resumable, never as 'no usable head'. Products land where
the formal stage looks; it reuses them only when their bindings match (trials by config hash and code identity, screen
caches and head fits by W/B/view/code identities; joint trials are seeded from geographic_campaign.joint_seed, the file both
stages use, whose sha256 survives reruns of the screen). Nothing here decides anything: admissibility, choice, sweeps, edges
and promotion stay in the formal stage. No receipt is written; calibration and test are not read. If visual_fit names a
different nominee, none of this is reused and the tranche events carry the candidate hash for the record.
Usage: mlaxes_geo_prep_20261004.py run --card N
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

R = Path('/home/jubooz/landscape_signatures')
GP = R / 'graph_pipeline'
sys.path[:0] = [str(GP), str(R / 'scripts/one_off')]

GEN = 'mlaxes_20261002'
OUT = GP / 'outputs_v2_vitl_multilevel_axes_20261002'
REC = OUT / 'geographic_production' / 'preliminary_prep.json'


def now():
    return time.strftime('%Y-%m-%d %H:%M:%S')


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


MODULE_SHA256 = sha_file(__file__)


def write(rec):
    REC.parent.mkdir(parents=True, exist_ok=True)
    tmp = REC.with_suffix('.tmp'); tmp.write_text(json.dumps(rec, indent=1, default=str)); os.replace(tmp, REC)


def cmd_run(a):
    import mlaxes_readahead_v2_20261003 as RA
    import mlaxes_stage_runner_20261003 as SR
    if not (RA.certified() and SR.certified()):
        raise SystemExit('read-ahead or stage-runner certification absent')
    SR.install()
    from explanatory_axes.multilevel import config as C, fit as F, moments as MO, geographic as G, joint as J, search as S
    from explanatory_axes.multilevel.certification import load_certifications
    from explanatory_axes.multilevel.config import require_amendment
    from explanatory_axes.multilevel.execution import run_resilient_trial
    from explanatory_axes.multilevel.resources import Boundary, BudgetInterrupted, open_session
    from explanatory_axes.multilevel import geo_heads as GH
    from explanatory_axes.multilevel.store import Store, StageRefused, sha
    import subprocess
    load_certifications()
    store = Store(C.generation(GEN))
    store.verify('select'); store.verify('dependence')
    if not all(C.PENDING[i]['certified'] for i in F.GEO_ITEMS):   # the implementation gate, only when not yet passed
        subprocess.run([sys.executable, '-m', 'explanatory_axes.multilevel.certify_geography'], check=True, cwd=str(GP))
        load_certifications()
    for item in F.GEO_ITEMS:
        require_amendment(item, store.gen)            # refuses unless certify_geography has certified the items
    import mlaxes_cgmemo_20261004 as CG               # matrix-free solves checkpointed (warm starts only; repair 2026-10-05)
    cgmemo = CG.CGMemo('/media/jubooz/EXTERNAL_1/v2_multilevel_axes_20261002_memo/cg_memo', every_s=300,
                       log=lambda m: print(f'[{now()}] {m}', flush=True)).install()
    args = SimpleNamespace(device='cuda', card=a.card, threads=8)
    MO.set_threads(args); device, devname = MO.device_of(args)
    # Dense-route memory limit fitted to the card this run owns (user 2026-10-05 15:14: "raise the limit and fit the task to
    # my hardware"). geo_heads.dense_plan reads geo_heads.DENSE_BYTES at every plan; it is set here, as the CG memo is
    # installed here, so geo_heads.py (bound into every completed fit's identity) stays unchanged. The limit only routes a
    # solve (dense vs matrix-free); it is recorded in this run's record and in every fit's plan (limit_bytes).
    import torch
    dense_basis = None
    if device.type == 'cuda':
        free, total = torch.cuda.mem_get_info(device)
        GH.DENSE_BYTES = int(max(GH.DENSE_BYTES, min(0.85 * total, free - 4 * 2 ** 30)))
        dense_basis = dict(device_total=int(total), device_free=int(free), rule='max(4 GiB, min(0.85 total, free - 4 GiB))')
    print(f'[{now()}] dense-route limit {GH.DENSE_BYTES / 2 ** 30:.1f} GiB on {devname} ({dense_basis})', flush=True)
    plan = json.loads((OUT / 'selection' / 'selection.json').read_text())['production_plan']
    vcfg = F.TrialConfig.from_dict(next(r for r in plan if r['role'] == 'candidate' and r['config']['stream'] == 'fit')['config'])
    rec0 = F.trial_record(store, vcfg)
    if not (rec0 and rec0.get('status') == 'converged'):
        raise SystemExit('candidate full fit not converged yet')
    directory = store.out / 'geographic_production'; directory.mkdir(parents=True, exist_ok=True)
    budget = open_session(directory / 'resources.json', F.trials_root(store))
    provider = F.StoreProvider(store, fit_batch=1024, eval_batch=1024)
    rec = dict(status='running', preliminary=True, started=now(), candidate=vcfg.hash(), device=devname,
               module_sha256=MODULE_SHA256, runner_sha256=SR.MODULE_SHA256, readahead_sha256=RA.MODULE_SHA256,
               cg_memo_sha256=CG.MODULE_SHA256, solver=GH.SOLVER_VERSION, solver_sha256=GH._CODE_SHA,
               cache_code=GH.CACHE_CODE, row_code=GH.ROW_CODE, dense_bytes=int(GH.DENSE_BYTES), dense_basis=dense_basis,
               note='preliminary: formal geographic_fit decides; reused only on matching bindings', steps=[])
    write(rec)
    exit_status = 'failed'
    try:
        control_cfg = replace(vcfg, alpha=0., beta=0., heads=(), init='pca').canonical()
        control = run_resilient_trial(store, control_cfg, device, provider=provider, decisive=True)
        rec['steps'].append(dict(step='control', hash=control_cfg.hash(), same_as_candidate=control_cfg.hash() == vcfg.hash(),
                                 status=control['status']))
        write(rec)
        frozen, _ = F.load_state(store, vcfg, device=device)
        t0 = time.time()
        try:
            heads, screen = G.screen(store, frozen, vcfg, provider, directory / 'head_screen', budget=budget)
        except BudgetInterrupted as error:
            rec['steps'].append(dict(step='head_screen', seconds=time.time() - t0, status='budget_interrupted',
                                     resumable=True, reason=str(error)))
            rec.update(status=f'budget_interrupted (resumable): {error}', finished=now(), resources=budget.record)
            write(rec); exit_status = 'budget_interrupted'; return
        rec['steps'].append(dict(step='head_screen', seconds=time.time() - t0, selected=screen.get('selected_head') is not None,
                                 status=screen.get('status'), numerical_complete=screen.get('numerical_complete')))
        write(rec)
        del frozen, heads
        if screen.get('selected_head') is None:
            rec.update(status='screen gave no usable head; the formal stage reaches the same point', finished=now())
            write(rec); exit_status = 'completed'; return
        exit_status = _trials(store, F, J, S, run_resilient_trial, budget, directory, provider, device, vcfg, control_cfg,
                              screen, rec, Boundary, BudgetInterrupted, StageRefused, sha)
    finally:
        budget.close(exit_status)


def _trials(store, F, J, S, run_resilient_trial, budget, directory, provider, device, vcfg, control_cfg, screen, rec,
            Boundary, BudgetInterrupted, StageRefused, sha):
    # The formal stage's seed (the same file and sha256), stable across reruns of the screen (budget repair 2026-10-05)
    from explanatory_axes.multilevel import geographic_campaign as GC
    seed = GC.joint_seed(directory, screen)

    def trial(cfg, tag):
        cfg = cfg.canonical()
        with budget.unit(cfg.hash(), kind='trial', tag=tag) as u:
            if F.trial_record(store, cfg) is None:
                budget.check()
            began = time.time()
            # joint trials check the shared session inside their head fits and keep fit states (budget repair 2026-10-05)
            raw = (run_resilient_trial(store, cfg, device, provider=provider, decisive=True) if cfg.visual
                   else J.run_resilient_joint(store, cfg, device, provider=provider, budget=budget))
            u['status'] = raw['status']
        rec['steps'].append(dict(step=tag, hash=cfg.hash(), alpha=cfg.alpha, beta=cfg.beta, status=raw['status'],
                                 seconds=time.time() - began))
        write(rec)
        return raw

    base = replace(vcfg, heads=(seed,), beta=1., lambda_f=screen['config']['lambda_f'], init='extend:' + vcfg.hash())
    try:
        trial(replace(base, alpha=0., init='extend:' + control_cfg.hash(), lambda_a=control_cfg.lambda_a,
                      lambda_q=control_cfg.lambda_q, lambda_B=control_cfg.lambda_B), 'frozen_visual_posthoc')
        for alpha in S.ALPHA_JOINT:
            trial(replace(vcfg, alpha=alpha, beta=0., heads=(), init='extend:' + vcfg.hash()), 'matched_beta_zero')
            trial(replace(base, alpha=alpha), 'initial_beta_one')
        rec.update(status='complete', finished=now()); exit_status = 'completed'
    except BudgetInterrupted as error:
        rec.update(status=f'budget_interrupted (resumable): {error}', finished=now()); exit_status = 'budget_interrupted'
    except Boundary as error:
        rec.update(status=f'stopped at the geographic tranche boundary: {error}', finished=now()); exit_status = 'boundary'
    except StageRefused as error:
        rec.update(status=f'refused: {error}', finished=now()); exit_status = 'refused'
    rec['resources'] = budget.record
    write(rec)
    print(f'[geo-prep {now()}] {rec["status"]}', flush=True)
    return exit_status


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='mode', required=True)
    x = sp.add_parser('run'); x.add_argument('--card', type=int, required=True)
    a = ap.parse_args()
    cmd_run(a)
