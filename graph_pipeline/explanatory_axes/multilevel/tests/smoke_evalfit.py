"""Smoke of the visual path on the shared smoke generation (BUILD_RULES_AMENDED.md, task V1): fit on dev, evaluate on
selection. Content controls at every smoke H rung (closed form), one iterative trial (H = 16, Q = 2) with the resume
exercised (interrupted after pass 2, resumed, trace compared with an uninterrupted run), its position-reassigned control,
one joint visual trial (alpha = 0.5), the fidelity table of each, and paired block bootstraps of S on the descriptive
scaffold (content control against the configuration rung; the arrangement effect). Writes only under <smoke out>/trials/
(the trials, the shared caches and references, _resume_check/ and smoke_evalfit.json).

Run from graph_pipeline/ (CPU, fenced):
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 NUMBA_NUM_THREADS=3 taskset -c 8-11 \\
  timeout 1800 /home/jubooz/anaconda3/envs/baukultur_vpr/bin/python -m explanatory_axes.multilevel.tests.smoke_evalfit
"""
from __future__ import annotations
import json
import os
import shutil
import sys
import time

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
import numpy as np
import torch

from explanatory_axes.multilevel import config as C, evaluate as EV, fit as F
from explanatory_axes.multilevel.store import Store, atomic_json, log

torch.set_num_threads(3)


def num(x, k=6):
    return None if x is None else float(f'{x:.{k}g}')


def fid(summary):
    f = summary['fidelity']
    return dict(T=num(f['T']), D_eval=num(f['D_eval']), R_T=num(f['R_T']), framing_baseline=num(f['framing_baseline']),
                projection_gain=num(f['projection_gain']), cell_own=num(f['cell_centred']['own_cell_means']['R']),
                cell_train=num(f['cell_centred']['training_cell_means']['R']), token_R_T=num(f['token_weighted']['R_T']),
                pre_amendment_R=num(f['pre_amendment']['R']), S=num(summary['S']), captures_S=summary['captures_S'])


def controls(summary):
    c = summary['controls']
    return {k: dict(T=num(v['T']), S=num(v['S']), R_T=num(v['R_T'])) for k, v in c.items() if k != 'order'}


def main(device='cpu'):
    t_all = time.time()
    store = Store(C.generation(C.GEN_SMOKE, placeholder_amendments=True))
    root = F.trials_root(store)
    prov = F.StoreProvider(store)
    out = dict(generation=store.gen.name, device=device, trials={}, started=time.strftime('%Y-%m-%d %H:%M:%S'))
    run = lambda cfg, **kw: F.run_trial(store, cfg, device, provider=prov, **kw)

    # ---- 1. content controls at every smoke H rung: closed form (no data pass), evaluated on selection
    rungs = [int(h) for h in store.gen.H_rungs]
    content = {}
    for H in rungs:
        cfg = F.TrialConfig(stream='dev', H=H, Q=0, alpha=0.0, init='closed_form')
        r = run(cfg)
        s = json.loads(open(r['eval']['selection']['summary']).read())
        content[H] = dict(hash=r['hash'], status=r['status'], passes=r['passes'], J_train=num(r['fit']['objective']['value']),
                          gpu_seconds=num(r['gpu_seconds']), fidelity=fid(s), controls=controls(s), guards=s['guards'])
        log('smoke', f"content H={H}: {r['status']} J_train {content[H]['J_train']} T {content[H]['fidelity']['T']} "
                     f"R_T {content[H]['fidelity']['R_T']} S {content[H]['fidelity']['S']} ({r['gpu_seconds']:.2f} s)")
    out['trials']['content_controls'] = content
    # one pass serves every rung: the H = 32 control scored with H-cuts in eigen-order
    top = F.TrialConfig(stream='dev', H=max(rungs), Q=0, alpha=0.0, init='closed_form')
    st, _ = F.load_state(store, top, device)
    cut = EV.evaluate_state(store, st, prov.source('selection', 'eval'), root / top.hash() / 'losses_cuts', device, cuts=rungs,
                            controls=('constant',), label='H-cuts')
    out['cuts'] = dict(T_by_rung={k: num(v) for k, v in cut['cuts'].items()},
                       T_by_trial={str(H): content[H]['fidelity']['T'] for H in rungs},
                       max_abs_difference=max(abs(cut['cuts'][str(H)] - content[H]['fidelity']['T']) for H in rungs))
    log('smoke', f"H-cuts of one pass: {out['cuts']['T_by_rung']} (max |difference| to the per-rung trials "
                 f"{out['cuts']['max_abs_difference']:.2e})")

    # ---- 2. the iterative trial H = 16, Q = 2 at alpha = 0: interrupted after pass 2, resumed, compared with an uninterrupted run
    cfg = F.TrialConfig(stream='dev', H=16, Q=2, alpha=0.0)
    d = F.trial_dir(store, cfg)
    for f in ('checkpoint.pt', 'trace.json', 'state.pt', 'done.json', 'config.json'):
        (d / f).unlink(missing_ok=True)
    if (d / 'losses').exists():
        shutil.rmtree(d / 'losses')
    t0 = time.time()
    r1 = run(cfg, stop_after=2)
    assert r1['status'] == 'interrupted' and r1['passes'] == 2, r1
    r2 = run(cfg)
    ref_root = root / '_resume_check'
    if (ref_root / cfg.hash()).exists():
        shutil.rmtree(ref_root / cfg.hash())
    ref = run(cfg, root=ref_root)
    tr2 = json.loads((d / 'trace.json').read_text())
    tr0 = json.loads((ref_root / cfg.hash() / 'trace.json').read_text())
    s2, _ = F.load_state(store, cfg, device)
    s0, _ = F.load_state(store, cfg, device, root=ref_root)
    identical = tr2 == tr0 and torch.equal(s2.W, s0.W) and torch.equal(s2.B, s0.B)
    rows = [r for r in tr2['log'] if r['block'] == 'pass']
    s = json.loads(open(r2['eval']['selection']['summary']).read())
    out['trials']['iterative_H16_Q2'] = dict(
        hash=r2['hash'], status=r2['status'], passes=r2['passes'], interrupted_after=r1['passes'],
        trace_identical_to_uninterrupted=bool(identical), seconds=num(time.time() - t0),
        gpu_seconds=num(r2['gpu_seconds']), seconds_by_section={k: num(v) for k, v in r2['seconds'].items()},
        J=[num(r['value']) for r in rows], F=[num(r['F']) for r in rows],
        stationarity_last=rows[-1]['stationarity'], max_pass_rise=num(r2['fit']['max_pass_rise']),
        rises=len(r2['fit']['rises']), constraints=r2['fit']['constraints'], init_B=dict(
            added=r2['fit']['init']['init_B']['added'], iterations=r2['fit']['init']['init_B']['iterations'],
            ritz_leading=[num(x) for x in r2['fit']['init']['init_B']['ritz'][:2]]),
        fidelity=fid(s), controls=controls(s), guards=s['guards'])
    log('smoke', f"iterative H=16 Q=2: {r2['status']} after {r2['passes']} passes; resume identical: {identical}; "
                 f"T {out['trials']['iterative_H16_Q2']['fidelity']['T']} S {out['trials']['iterative_H16_Q2']['fidelity']['S']} "
                 f"(content S at H=16: {content[16]['fidelity']['S']})")

    # ---- 3. its position-reassigned control (R23), fitted exactly like the model it controls
    ctl = F.TrialConfig(stream='dev', H=16, Q=2, alpha=0.0, reassign_positions=True)
    t0 = time.time()
    rc = run(ctl)
    sc = json.loads(open(rc['eval']['selection']['summary']).read())
    out['trials']['reassigned_control_H16_Q2'] = dict(
        hash=rc['hash'], status=rc['status'], passes=rc['passes'], seconds=num(time.time() - t0), gpu_seconds=num(rc['gpu_seconds']),
        reassigned_moments_seconds=num(rc['seconds'].get('reassigned_moments')), eig_seconds=num(rc['seconds'].get('eig')),
        fidelity=fid(sc), controls=controls(sc), guards=sc['guards'], reference_key=sc['reference']['key'][:16])
    log('smoke', f"reassigned control: {rc['status']} after {rc['passes']} passes; T {out['trials']['reassigned_control_H16_Q2']['fidelity']['T']} "
                 f"S {out['trials']['reassigned_control_H16_Q2']['fidelity']['S']}")

    # ---- 4. one joint visual trial (alpha = 0.5): S_b accumulated and cached, W updated by polar steps
    joint = F.TrialConfig(stream='dev', H=16, Q=2, alpha=0.5)
    t0 = time.time()
    rj = run(joint)
    sj = json.loads(open(rj['eval']['selection']['summary']).read())
    jrows = [r for r in json.loads((F.trial_dir(store, joint) / 'trace.json').read_text())['log'] if r['block'] == 'pass']
    out['trials']['joint_visual_H16_Q2_alpha0.5'] = dict(
        hash=rj['hash'], status=rj['status'], passes=rj['passes'], seconds=num(time.time() - t0), gpu_seconds=num(rj['gpu_seconds']),
        seconds_by_section={k: num(v) for k, v in rj['seconds'].items()}, J=[num(r['value']) for r in jrows],
        T_train=[num(r['T']) for r in jrows], stationarity_last=jrows[-1]['stationarity'],
        W_steps_accepted=sum(1 for r in json.loads((F.trial_dir(store, joint) / 'trace.json').read_text())['log']
                             if r['block'] == 'W' and r.get('accepted')),
        fidelity=fid(sj), controls=controls(sj), guards=sj['guards'])
    log('smoke', f"joint alpha=0.5: {rj['status']} after {rj['passes']} passes; J {out['trials']['joint_visual_H16_Q2_alpha0.5']['J'][-1]}; "
                 f"T {out['trials']['joint_visual_H16_Q2_alpha0.5']['fidelity']['T']} S {out['trials']['joint_visual_H16_Q2_alpha0.5']['fidelity']['S']}")

    # ---- 5. paired block bootstraps of S on the frozen block design (the descriptive scaffold while dependence is unresolved)
    design = EV.block_design(store)
    out['block_design'] = design.describe()
    log('smoke', f"block design: B {design.B} m ({design.range_status}; scaffold {design.scaffold}); "
                 f"{out['block_design']['groups']} groups, {out['block_design']['groups_without_coordinate']} without coordinate")
    a = EV.load_capture_losses(d / 'losses', 'selection')
    b = EV.load_capture_losses(F.trial_dir(store, content[16]['hash']) / 'losses', 'selection')
    c_ = EV.load_capture_losses(F.trial_dir(store, ctl) / 'losses', 'selection')
    meta = EV.capture_meta(store, a['capture_id'].to_numpy())
    creator = meta['creator_id'].to_numpy(np.int64)

    def compact(p):
        o = p['primary']
        return dict(delta=num(p['delta']), n_captures=p['n_captures'], n_groups=p['n_groups'], lo=num(p['lo']), hi=num(p['hi']),
                    se=num(p['se']), p=p['p'], inference_status=p['inference_status'], range_status=p['range_status'],
                    origins=[dict(n_blocks=x['n_blocks'], K_eff=num(x['K_eff'], 4), max_block_share=num(x['max_block_share'], 3),
                                  estimate=num(x['estimate']), se=num(x['se']), lo=num(x['lo']), hi=num(x['hi']),
                                  admissible=x['admissible']) for x in o['origins']],
                    sensitivities={k: dict(side_m=v['side_m'], lo=num(v['lo']), hi=num(v['hi']), se=num(v['se']),
                                           counts_eligible=v['counts_eligible'], crosses_zero=v['crosses_zero'],
                                           n_blocks=[x['n_blocks'] for x in v['origins']]) for k, v in p['sensitivities'].items()},
                    leverage=dict(largest_block=[dict(delta=num(x['delta']), sign_reversal=x['sign_reversal'])
                                                 for x in p['leverage']['largest_block']],
                                  largest_creator=p['leverage']['largest_creator']),
                    scale_robust_promotion_prevented=p['prevents_scale_robust_promotion'])
    cmp = EV.paired_bootstrap(a['s'].to_numpy(), b['s'].to_numpy(), a['group_id'].to_numpy(), design, creator=creator,
                              purpose='smoke|S|Q2-vs-content16')
    arr = EV.arrangement_effect(a, c_, design, creator=creator)
    out['bootstrap'] = dict(S_configuration_vs_content=compact(cmp), arrangement_effect=compact(arr))
    log('smoke', f"S gain of (16, 2) over the content control: delta {cmp['delta']:.5f} [{cmp['lo']:.5f}, {cmp['hi']:.5f}] "
                 f"SE {cmp['se']:.5f}; status {cmp['inference_status']}; blocks per origin "
                 f"{[x['n_blocks'] for x in cmp['primary']['origins']]}")
    log('smoke', f"arrangement effect (R23): delta {arr['delta']:.5f} [{arr['lo']:.5f}, {arr['hi']:.5f}] SE {arr['se']:.5f}; "
                 f"status {arr['inference_status']}")
    # stratum splits as functions of the saved arrays
    V = EV.load_view_losses(d / 'losses', 'selection')
    views = prov.source('selection', 'eval').views
    pop = EV.load_reference(s['reference']['dir'], population=True)['population']
    strata = {}
    for by in ('source', 'identity_stratum', 'support_band'):
        t = EV.stratum_table(views, V, by, pop)
        strata[by] = [dict(level=r['level'], captures=int(r['captures']), T=num(r.get('t')), S=num(r.get('s')),
                           R_T=num(r.get('R_T'))) for _, r in t.iterrows() if r['captures'] > 0]
    out['strata_of_iterative_trial'] = strata
    out['seconds_total'] = num(time.time() - t_all)
    out['completed'] = time.strftime('%Y-%m-%d %H:%M:%S')
    atomic_json(root / 'smoke_evalfit.json', out)
    log('smoke', f"written {root / 'smoke_evalfit.json'} in {out['seconds_total']} s")
    print(json.dumps(out, indent=1, default=str))
    return out


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'cpu')
