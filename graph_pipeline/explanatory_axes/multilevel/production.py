"""Resumable full/half visual refits and training-only axis rotations.

This stage completes the visual branch. It deliberately does not open calibration
or test, or issue a claims freeze while geographic comparison is outstanding.
The production decision is re-evaluated on selection, with fallbacks retained.
"""
from __future__ import annotations
import json
import time
from pathlib import Path
import numpy as np
import torch
from . import fit as F, model as M, evaluate as EV, selection as SEL, search as S
from .store import atomic_json, atomic_npz, require, log, StageRefused


def freeze_axes(store, cfg, device, provider, directory):
    """All supported training views, equal capture mass; checkpoint scene moments.

Freeze all retained dimensions, with no arbitrary reporting cap. No score from a
selection/calibration/test image participates in these transformations.
"""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    state, _ = F.load_state(store, cfg, device=device)
    checkpoint = directory / 'scene_moments.pt'
    basis_file = directory / 'patch_state.pt'
    if basis_file.exists():
        state, _, ex = M.load_checkpoint(basis_file, device=device)
        require(ex['trial_hash'] == cfg.hash(), 'Axis checkpoint belongs to another model')
        patch_values = np.asarray(ex['patch_values'])
    else:
        fixed = M.data_stats(provider.moments(cfg.stream), device)
        R, ev = M.patch_rotation(state.W, fixed.S)
        state = M.rotate_patch(state, R)
        patch_values = ev.detach().cpu().numpy()
        M.save_checkpoint(basis_file, state, extra=dict(trial_hash=cfg.hash(), patch_values=patch_values.tolist()))
        del fixed, R, ev
    source = provider.source(cfg.stream, role='fit')
    source_signature = dict(views_sha=source.views_sha(), batch_views=source.info.get('batch_views'))
    sm = M.SceneMoments()
    done = 0
    if checkpoint.exists():
        _, _, ck = M.load_checkpoint(checkpoint, device=device)
        require(ck['trial_hash'] == cfg.hash(), 'Scene moments belong to another model')
        if ck.get('source_signature') == source_signature:
            sm.load_state_dict(ck['scene_moments'], device)
            done = ck['batches']
        else:
            log('production_fit', 'Axis-moment batch layout changed; recomputing moments from the first view')
    with torch.no_grad():
        for i, batch in enumerate(source.batches()):
            if i < done:
                continue
            tb = M.as_torch(batch, device)
            theta = M.view_solve(tb, state, 'kappa')
            sm.add(theta, tb.omega)
            done = i + 1
            # Operational checkpoint cadence only; every view enters exactly once.
            if done % 100 == 0:
                M.save_checkpoint(checkpoint, state, extra=dict(trial_hash=cfg.hash(), batches=done,
                                                               scene_moments=sm.state_dict(),source_signature=source_signature))
                log('production_fit', f'{cfg.hash()[:12]} training axis moments: {done} batches')
        M.save_checkpoint(checkpoint, state, extra=dict(trial_hash=cfg.hash(), batches=done,
                                                       scene_moments=sm.state_dict(),source_signature=source_signature))
        V, ev, mean = sm.finalize(state)
    axes = directory / 'axes.npz'
    atomic_npz(axes, patch_variance=patch_values, scene_V=V.cpu().numpy(), scene_variance=ev.cpu().numpy(),
               scene_mean=mean.cpu().numpy(), scene_scale=np.sqrt(np.maximum(ev.cpu().numpy(), 0.)))
    rec = dict(trial_hash=cfg.hash(), training_stream=cfg.stream, capture_mass=sm.sw, batches=done,
               patch_dimensions=state.H, scene_dimensions=state.H+state.Q, axes=str(axes), state=str(basis_file),
               score='((visual_theta - scene_mean) @ scene_V); scales saved separately',
               sign='largest absolute atom-field loading positive, original 64 cells',
               calibration_accessed=False, test_accessed=False)
    atomic_json(directory / 'axes.json', rec)
    return rec


def run(store, args):
    t0 = time.time()
    store.verify('select')
    from . import moments as MO
    MO.set_threads(args)
    device, devname = MO.device_of(args)
    spec = json.loads((store.out / 'selection' / 'selection.json').read_text())
    d = store.out / 'production'
    d.mkdir(parents=True, exist_ok=True)
    provider = F.StoreProvider(store)
    completed, unique = [], {}
    for entry in spec['production_plan']:
        cfg = F.TrialConfig.from_dict(entry['config'])
        log('production_fit', f"{entry['role']} {cfg.stream} H={cfg.H} Q={cfg.Q} ({cfg.hash()[:12]})")
        from .execution import run_resilient_trial
        try:
            rec = run_resilient_trial(store, cfg, device=device, provider=provider, decisive=True)
        except (StageRefused,torch.cuda.OutOfMemoryError,torch.linalg.LinAlgError) as error:
            completed.append(dict(entry,status='incomplete',reason=str(error),dir=str(F.trial_dir(store,cfg))))
            atomic_json(d/'refits.json',dict(completed=completed,planned=spec['production_plan']))
            continue
        row = dict(entry, status=rec['status'],reason=rec.get('reason'), dir=str(F.trial_dir(store, cfg)))
        completed.append(row)
        unique[cfg.hash()] = dict(S.summary_of(dict(rec, dir=row['dir'])), config=cfg.as_dict())
        atomic_json(d / 'refits.json', dict(completed=completed, planned=spec['production_plan']))
    design = EV.block_design(store)
    full = [r for r in unique.values() if r['converged'] and r['config']['stream'] == 'fit' and not r['config']['reassign_positions']]
    winner, decision = SEL.nominate(store, full, design)
    configuration = {}
    if winner['config']['Q']:
        for stream in ('fit', 'fitA', 'fitB'):
            cs = [r for r in unique.values() if r['config']['stream'] == stream and
                  r['converged'] and r['config']['Q'] == winner['config']['Q'] and not r['config']['reassign_positions']]
            rs = [r for r in unique.values() if r['config']['stream'] == stream and
                  r['converged'] and r['config']['Q'] == winner['config']['Q'] and r['config']['reassign_positions']]
            configuration[stream] = (SEL.pair(store, cs[0], rs[0], design) if len(cs)==len(rs)==1 else
                dict(status='incomplete',reason='Missing converged configuration/refit control; claim withheld'))
    # Keep every actual full-fit fallback in its own frozen coordinate system.
    axes = {}
    for rec in full:
        cfg = F.TrialConfig.from_dict(rec['config'])
        axes[cfg.hash()] = freeze_axes(store, cfg, device, provider, d / 'axes' / cfg.hash())
    out = dict(generation=store.gen.name, visual_nomination=winner, decision=decision,
               arrangement_refits=configuration, axes=axes, completed=completed,
               incomplete_refits=[r for r in completed if r['status']!='converged'],
               all_planned_refits_converged=all(r['status']=='converged' for r in completed),
               claims_frozen=False, geography_pending=True,
               reason='Full-fit local-head screening and joint comparison must precede the final claims freeze',
               calibration_accessed=False, test_accessed=False)
    atomic_json(d / 'visual_production.json', out)
    products = [d / 'refits.json', d / 'visual_production.json']
    for key, rec in axes.items():
        products += [Path(rec['axes']), Path(rec['state']), d / 'axes' / key / 'axes.json']
    store.write_receipt('visual_fit', products, started=t0,
                        split_sha256=store.read_receipt('partitions')['split_sha256'],
                        counts=dict(refits=len(unique), full_models=len(axes)),
                        extra=dict(device=devname, visual_branch_complete=True, geography_pending=True,
                                   claims_frozen=False))
    log('production_fit', 'visual refits and training axes complete; final claims remain closed pending geography')
    return out
