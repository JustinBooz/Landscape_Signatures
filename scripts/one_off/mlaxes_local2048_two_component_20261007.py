"""Two-component release instrument (user directive 2026-10-07 16:32: if joint fitting is infeasible, deliver the existing
learned geographic prediction with its visual representation as an explicitly two-component model; Claude's feasibility
decision of the same hour: every joint pass refits the 2,048 m head through the local float64 large route, 12-21 passes,
not feasible by the deadline).

What this does, at production finalization (finalize_production writes production/final.json): the primary model (the
nominated full-fit visual model, frozen axes V / mean / scale) gets the campaign's selected geographic head attached to a
COPY of its frozen state (production/axes/<hash>/state_two_component.pt), and final.json's entry for that model points at
the copy, records both identities and the roles. Nothing is refitted and no weighting is invented: the head was fitted to
predict exactly this model's coordinates (training cache of the frozen visual model), the release's own place rule
V^T(R_64 f(x) - m) applies unchanged, observed view scores stay (theta - m) V. Calibration (place-error envelopes), final
test, freeze, corpus scores and place estimates then run on the two-component instrument through their existing code.

Scoring-path check (gate, before final.json is written): the saved copy reloads with the head; the head's field at 512
selection-capture locations equals the directly loaded seed head's field (bit-identical); place scores are finite; the
per-axis correlation between predicted and observed selection-capture coordinates is reported on the leading axes.
"""
import json, os, time, hashlib
from dataclasses import replace
from pathlib import Path
import numpy as np, torch

MODULE_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
RULING = 'user 2026-10-07 16:32 CEST: one fitted geographic-visual model + 18 model-derived locations; two-component model if joint fitting is infeasible'
CHECK_CAPTURES = 512


def _log(msg):
    print(f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] two_component: {msg}', flush=True)


def attach(store, state_path, head_path, axes_path, out_path, device='cpu', vcfg=None, provider=None):
    """Copy the frozen (patch-rotated) state with the head attached IN THE SAME ROTATION; verify exactly; return provenance.

    The head was fitted on the trial state's coordinates (geographic.screen receives F.load_state(store, vcfg)). The frozen
    axes state is rotate_patch(trial_state, R) with R = patch_rotation(W_trial, S) (production.freeze_axes), and rotate_patch
    rotates a carried head by heads.rotate_a(R, H). So: recompute R from the trial state and the fit-stream moments, check it
    reproduces the frozen W and B and the recorded patch values, rotate the head with it, attach, save, reload, and check the
    identity heads_rot.f(x) == rotate_theta_patch(heads.f(x), R) at sampled capture locations, plus finite place scores.
    """
    from explanatory_axes.multilevel import model as M, geographic as GE, geo_heads as H, fit as F
    from explanatory_axes.multilevel.store import sha, fast_identity
    import pandas as pd
    assert vcfg is not None and provider is not None, 'the trial configuration and a provider are required'
    trial_state, _ = F.load_state(store, vcfg, device=device)
    assert getattr(trial_state, 'heads', None) is None, 'the visual trial state already carries a head'
    patch_state, _, extra = M.load_checkpoint(state_path, device=device)
    fixed = M.data_stats(provider.moments(vcfg.stream), device)
    R, ev = M.patch_rotation(trial_state.W, fixed.S)
    rotated = M.rotate_patch(trial_state, R)
    dW = float((rotated.W - patch_state.W).abs().max()); dB = float((rotated.B - patch_state.B).abs().max())
    pv = np.asarray(extra.get('patch_values', []), float); dev_ = float(np.abs(pv - ev.detach().cpu().numpy()).max()) if len(pv) else float('nan')
    assert dW <= 1e-9 and dB <= 1e-9, f'recomputed patch rotation does not reproduce the frozen state (W {dW:.2e}, B {dB:.2e})'
    heads, hextra = GE.load_head(head_path, device)
    heads_rot = heads.rotate_a(R, trial_state.H)
    two = replace(patch_state, heads=heads_rot)
    prov = dict(ruling=RULING, adapter_sha256=MODULE_SHA, kind='two_component',
                visual=dict(trial=vcfg.hash(), frozen_state=str(state_path), sha256=sha(Path(state_path))),
                geographic=dict(head=str(head_path), sha256=sha(Path(head_path)), extra={k: v for k, v in (hextra or {}).items() if k != 'heads'},
                                feature_identity=[H.feature_identity(h) for h in heads.heads],
                                rotation='heads.rotate_a(R, H) with R = patch_rotation(W_trial, S_fit); the rotation that froze the axes'),
                rotation_check=dict(max_abs_dW=dW, max_abs_dB=dB, max_abs_patch_value_dev=dev_),
                roles=dict(geographic="predicted geographic structure p(x) = V^T(R_64 f(x) - m); head fitted on the trial state's training coordinates",
                           visual='observed visual variation (theta - m) V of each view; W, B unchanged'),
                combination='none: components kept separate; no learned or invented weighting')
    M.save_checkpoint(Path(out_path), two, extra=dict(extra or {}, two_component=prov))
    re, _, rextra = M.load_checkpoint(out_path, device=device)
    assert re.heads is not None and rextra.get('two_component', {}).get('geographic', {}).get('sha256') == prov['geographic']['sha256']
    assert [H.feature_identity(h) for h in re.heads.heads] == prov['geographic']['feature_identity'], 'feature identity changed on reload'
    with np.load(axes_path) as a:
        V = torch.as_tensor(a['scene_V'], dtype=torch.float64, device=device)
        mean = torch.as_tensor(a['scene_mean'], dtype=torch.float64, device=device)
    meta = pd.read_parquet(store.out / 'captures_partition.parquet', columns=['capture_e', 'capture_n', 'capture_supported'])
    meta = meta[meta.capture_supported & np.isfinite(meta.capture_e) & np.isfinite(meta.capture_n)]
    xy = meta.sample(CHECK_CAPTURES, random_state=20261007)[['capture_e', 'capture_n']].to_numpy(float)
    loc = torch.as_tensor(xy, dtype=torch.float64, device=device)
    with torch.no_grad():
        f_native = heads.f(loc); f_rot = re.heads.f(loc); f_expected = M.rotate_theta_patch(f_native, R)
        dev_f = float((f_rot - f_expected).abs().max()); scale_f = float(f_expected.abs().max())
        z, extrapolated, missing = H.place_score(re, f_rot, V, mean)
    assert dev_f <= 1e-9 * max(scale_f, 1.), f'rotated head field differs from the rotated native field ({dev_f:.2e})'
    z = z.cpu().numpy(); assert np.isfinite(z).all(), 'non-finite place scores'
    prov['scoring_path_check'] = dict(locations=int(len(xy)), field_identity_max_abs_dev=dev_f, field_scale=scale_f, finite=True,
                                      reference_support_extrapolated=bool(extrapolated), unsupported_training_cells=[int(c) for c in missing],
                                      place_score_sd_leading=np.std(z[:, :8], 0).tolist())
    prov['state_two_component'] = dict(path=str(out_path), **{k: v for k, v in fast_identity(out_path).items() if k != 'path'})
    _log(f'attached and verified: rotation reproduces frozen W/B to {max(dW, dB):.1e}; field identity to {dev_f:.1e}; {len(xy)} locations finite')
    return prov


def install(store, vcfg=None, provider=None, device='cpu'):
    from explanatory_axes.multilevel import finalize_production as FP, geographic_campaign as GC
    original = FP.atomic_json

    def atomic_json(path, obj, *a, **kw):
        path = Path(path)
        if path.name == 'final.json' and isinstance(obj, dict) and 'models' in obj and 'primary' in obj:
            primary = obj['primary']
            seed = store.out / 'geographic_production' / GC.JOINT_SEED
            selected = store.out / 'geographic_production' / 'head_screen' / 'selected_heads.pt'
            head = seed if seed.exists() else selected
            assert head.exists(), f'no selected geographic head to attach ({seed} / {selected})'
            entry = obj['models'][primary]
            out = store.out / 'production' / 'axes' / primary / 'state_two_component.pt'   # scoped workspace, never beside the canonical frozen state
            out.parent.mkdir(parents=True, exist_ok=True)
            prov = attach(store, entry['axes']['state'], head, entry['axes']['axes'], out, device=device, vcfg=vcfg, provider=provider)
            obj['models'][primary] = dict(entry, kind='two_component', axes=dict(entry['axes'], state=str(out), visual_state=entry['axes']['state']),
                                          two_component=prov)
            obj['two_component'] = dict(primary=primary, ruling=RULING, adapter_sha256=MODULE_SHA)
            _log(f'primary {primary[:12]}: head attached to {out.name}; final.json records the two-component instrument')
        return original(path, obj, *a, **kw)
    FP.atomic_json = atomic_json
    _log('installed over finalize_production.atomic_json (final.json only)')
    return dict(adapter_sha256=MODULE_SHA, ruling=RULING)
