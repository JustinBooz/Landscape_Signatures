"""Synthetic worlds in the exact cache / manifest format (r2 record keys and protocol tables), for known-answer and failure-injection tests."""
import numpy as np, pandas as pd
from .common import GRID
from .features import TokenCache, POS, GENERATION, RECORD_VERSION

N = GRID * GRID


def _strip(rng, D, n_cols=360, smooth=12):
    f = rng.normal(size=(n_cols, D)); k = np.exp(-0.5 * (np.arange(-3 * smooth, 3 * smooth + 1) / smooth) ** 2); k /= k.sum()
    for d in range(D): f[:, d] = np.convolve(np.concatenate([f[-3 * smooth:, d], f[:, d], f[:3 * smooth, d]]), k, mode='valid')[:n_cols]
    return f


def view_features(layout, heading_deg, hfov_deg, D, rng, noise, provider_offset, detail):
    cols = np.arange(GRID); ang = (heading_deg + hfov_deg * ((cols + 0.5) / GRID - 0.5)) % 360; strip = layout[np.round(ang).astype(int) % layout.shape[0]]
    rows = np.arange(GRID)[:, None, None] / (GRID - 1); X = strip[None].repeat(GRID, 0) + 0.6 * detail * (rows - 0.5) + provider_offset[None, None] + noise * rng.normal(size=(GRID, GRID, D))
    return X.reshape(N, D).astype(np.float32)


def record(Q, S, heads, faces, hfov, prov, name, views, heading_source='synthetic_known'):
    return dict(Q=Q, S=S, pos=POS, heading=np.array(heads, float), face=np.array(faces, float), hfov=np.full(views, float(hfov)), heading_source=np.array([heading_source] * views, dtype=str), provider=np.array([prov] * views, dtype=str), observation_id=np.array([f'{name}v{i}' for i in range(views)], dtype=str),
                bundle_row=np.arange(views), al_sha256=np.array([__import__('encounter_field.common', fromlist=['sha_array']).sha_array(q) for q in Q], dtype=str), provider_view=np.array([f'{int(f):03d}' for f in faces], dtype=str),   # zero-padded so the manifest's provider_view sort order equals the record's face order
                shard=np.array(['synthetic'] * views, dtype=str), shard_sha256=np.array(['0' * 64] * views, dtype=str), generation=np.array(GENERATION), record_version=np.array(RECORD_VERSION))


def make_world(root, n_settings=12, captures_per_setting=(2, 3), D=32, seed=0, noise=0.05, providers=('apple', 'google'), hfov=64.0, views=4, support=0.9, n_campaigns=6, duplicate_pairs=0):
    """Writes a TokenCache under root/cache; returns (cache, captures C, ordered pairs O, protocols, truth). duplicate_pairs: that many settings get a
    second capture sharing the duplicate component of the first (to exercise the protected grouping)."""
    rng = np.random.default_rng(seed); cache = TokenCache(root / 'cache'); offs = {p: rng.normal(size=D) * 0.3 for p in providers}; caps, truth = [], {}
    for s in range(n_settings):
        L = _strip(rng, D); detail = rng.normal(size=(1, 1, D)) * 0.5; nc = int(rng.integers(captures_per_setting[0], captures_per_setting[1] + 1)); e, n = 2580000 + s * 100.0, 1220000.0
        for c in range(nc):
            prov = providers[c % len(providers)]; camp = f'{prov}|camp{int(rng.integers(n_campaigns))}' if c else f'{prov}|camp{c}'; h0 = float(rng.uniform(0, 360)); name = f's{s:03d}c{c:02d}'
            faces = np.array([0.0, 90.0, 180.0, 270.0])[:views]; Qs, Ss, heads = [], [], []
            for f in faces:
                X = view_features(L, h0 + f, hfov, D, rng, noise, offs[prov], detail); q = np.clip(np.round(X / np.maximum(np.abs(X).max(-1, keepdims=True), 1e-8) * 127), -127, 127).astype(np.int8)
                Qs.append(q); Ss.append(rng.random(N) < support); heads.append(np.radians(h0 + f))
            cache.write(name, record(np.stack(Qs), np.stack(Ss), heads, faces, hfov, prov, name, views))
            comp = f's{s:03d}c00' if (s < duplicate_pairs and c == 1) else name
            caps.append(dict(capture=name, setting=s, provider=prov, campaign_key=camp, capture_component=comp, split='train' if s % 4 else 'val', date_num=20000 + s * 10 + c * 100, e=e + c * 0.5, n=n, heading_known=True, fov_known=True))
            truth[name] = dict(setting=s, heading0=h0)
    C = pd.DataFrame(caps); C['group'] = C.setting; rows = []; Ci = C.set_index('capture')
    for s, g in C.groupby('setting'):
        names = g.capture.tolist()
        for a in names:
            for b in names:
                ra, rb = Ci.loc[a], Ci.loc[b]
                if a != b and ra.campaign_key != rb.campaign_key and ra.capture_component != rb.capture_component:
                    rows.append(dict(context=a, target=b, context_split=ra.split, target_split=rb.split, context_provider=ra.provider, target_provider=rb.provider, context_campaign=ra.campaign_key, target_campaign=rb.campaign_key, context_component=ra.capture_component, target_component=rb.capture_component,
                                     corr_view_context=f'{a}v0' if s % 2 == 0 else None, corr_view_target=f'{b}v0' if s % 2 == 0 else None, dist_m=float(abs(ra.e - rb.e)), providers='-'.join(sorted([ra.provider, rb.provider])), same_provider=ra.provider == rb.provider, date_gap_days=float(abs(ra.date_num - rb.date_num)), date_gap_precision='day', direction='metadata',
                                     setting=int(s), group=int(s), qualification='established' if s % 2 == 0 else 'not_checked', correspondence_status='established' if s % 2 == 0 else 'not_checked', geometry_qualified=s % 2 == 0, correspondence_inliers=50.0 if s % 2 == 0 else np.nan, pair_id=f'{a}>{b}'))
    O = pd.DataFrame(rows); from .manifest import protocol_tables; prot = protocol_tables(O, C, seed, 0.25)
    return cache, C, O, prot, truth


def layout_run(out, cache, C, O, prot, protocol, cfg, kind='diagnostic'):
    """Lay the synthetic world out as a run folder the stages accept (cohort.json with table digests, fit / eval pairs, captures)."""
    from .common import save_json, digest, now, sha_file
    from .manifest import select_cohort
    from pathlib import Path
    M = dict(ordered=O, captures=C, views=pd.DataFrame(dict(split=C.split.values, source_capture_group=C.capture.values)), protocols=prot); fit, ev, caps, rec = select_cohort(M, protocol, dict(cfg.get('cohort', {}), seed=0), kind, lambda m: None)
    d = Path(out) / 'runs' / f'{protocol}__{kind}'; d.mkdir(parents=True, exist_ok=True)
    fit.to_parquet(d / 'fit_pairs.parquet', index=False); ev.to_parquet(d / 'eval_pairs.parquet', index=False); C[C.capture.isin(caps)].to_parquet(d / 'captures.parquet', index=False)
    from .stages import cohort_binding, write_admission
    rec['admission'] = write_admission(d, fit, ev, cache, kind, cfg) if rec['status'] == 'ok' else None
    if rec['admission'] and (rec['admission']['fit']['admitted'] == 0 or rec['admission']['eval']['admitted'] == 0): rec['status'] = 'not_evaluable'; rec['shortfall'] = dict(rec['shortfall'], admitted_items=dict(fit=rec['admission']['fit']['admitted'], eval=rec['admission']['eval']['admitted']))
    tables = ['fit_pairs', 'eval_pairs', 'captures'] + (['admission_fit', 'admission_eval'] if rec['admission'] else [])
    rec.update(cache_digests=cache.digest(caps), tables={n: sha_file(d / f'{n}.parquet') for n in tables}, written=now(), synthetic=True, manifest_sha256='synthetic'); rec['cache_digest'] = digest(rec['cache_digests']); save_json(d / 'cohort.json', rec)
    b = cohort_binding(cfg, 'synthetic', protocol, kind, 'synthetic', d).check(); b.mark_complete(artifacts=['cohort.json'] + [f'{n}.parquet' for n in tables], extra=dict(status=rec['status'])); return d, rec


def small_cfg(D=32, budgets=(8, 16), steps=6, tokens=48):
    return dict(model=dict(d_feat=D, d_model=32, n_heads=4, enc_layers=1, dec_layers=1, k_slots=8, d_z=1, dropout=0.0), budgets=list(budgets), protocols=['represented', 'excluded_settings'], cohort=dict(seed=0, minimum=dict(fit_pairs=1, eval_settings=1, eval_campaigns=1), qualified_query_sources=['synthetic_known']),
                fit=dict(seed=1, steps=steps, batch=4, lr=1e-3, weight_decay=0.0, clip=1.0, tokens_per_view=tokens, val_fraction=0.34, val_every=3, val_max_items=8, ckpt_every=2, threads=2),
                evaluate=dict(seed=2, batch=4, copy_tol_deg=15.0, copy_rules=dict(projection='pinhole_square_crop', max_displacement_m=5.0), interventions=['reassigned', 'reassigned_positions', 'reassigned_directions', 'wrong_place']),
                decision=dict(reference_budget=budgets[-1], rho=0.01, delta=0.02, delta_copy=0.0, tau=0.01, tau_detail=0.02, epsilon_arrangement=0.01, epsilon_setting=0.01, min_settings=1, min_campaigns=1, min_donor_coverage=0.8, required=['improvement', 'content_retained', 'detail_retained', 'arrangement_dependence', 'setting_dependence']),
                admission_note='cohort.admission_rules default: principal = established_corresponding_view only',
                panorama=dict(enabled=True, max_captures=3, max_context=2), manifest=dict(r_max_m=20.0, r_set_m=5.0, seed=0, held_out_fraction=0.2, target_fraction=0.3, principal_qualification=['established']), inputs={}, cache_verify='full')
