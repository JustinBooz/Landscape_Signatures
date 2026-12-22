"""Predict and evaluate, revision r3 (review r2 finding F9 and the F1 reference contract closed here; F7, F8, F10 kept).

predict() saves predictions on the fixed lattice for the ADMITTED items only (the cohort's bound admission list), with the intervention and, for
wrong_place, the donor eligibility per item. score_folder() consumes saved predictions and cached observations. Comparisons (F9) are PAIRED on exact
item identity: the two arms are inner-joined on item_key, the target observation and the scored-cell count are asserted identical, the item-level
differences are aggregated item -> pair -> setting, and both the setting bootstrap and the campaign-cluster bootstrap run on that same paired set;
per-arm overall summaries are kept separately. An arm with no scored item (every wrong-place donor ineligible) yields an explicit empty schema and
comparisons with status 'unavailable', never an exception. References: positional_mean, metadata_copy (metadata diagnostic), qualified_copy (the
allowed-input metadata-mapped copy with prior fallback and per-item mapping status) and registration_copy (privileged diagnostic, never decisive)."""
import numpy as np, pandas as pd, torch
from .common import save_npz, save_json, load_json, now, GRID
from . import arms as A, metrics as ME, fit as FT

N = GRID * GRID
LEARNED = ('prior', 'pooled', 'spatial'); INTERVENTIONS = ('reassigned', 'reassigned_positions', 'reassigned_directions', 'wrong_place')
METRICS = ('primary_band', 'pooled_content', 'centred_band', 'detail_sq', 'detail_cos', 'primary_metadata_overlap', 'primary_metadata_uncovered', 'primary_inlier_supported', 'primary_unsupported')
ITEM_COLS = ['pair_id', 'context', 'target', 'target_view', 'target_observation', 'setting', 'group', 'context_campaign', 'target_campaign', 'item_key']
REFERENCES = ('metadata_copy', 'qualified_copy', 'registration_copy', 'positional_mean')


def _items_df(rows):
    df = pd.DataFrame(rows)
    if 'context_views' in df: df['context_views'] = df.context_views.map(lambda v: v if isinstance(v, str) else ','.join(map(str, v)))
    return df


# -------------------------------------------------------------------------------------------------------------------------- predict
@torch.no_grad()
def predict(model, items, cache, per_view, seed, batch, folder, intervention=None, donors=None, device='cpu', log=print, allow_same_capture=False):
    rows = [it for it in items if it.get('admitted', True)]; eligible = [it for it in rows if intervention != 'wrong_place' or (donors or {}).get(it['pair_id']) is not None]; preds = []
    for i in range(0, len(eligible), batch):
        b = A.collate(eligible[i:i + batch], cache, per_view, seed, intervention=intervention, donors=donors, device=device, allow_same_capture=allow_same_capture); preds.append(model(b['ctx'], b['qry']).cpu().numpy().astype(np.float16))
    P = np.concatenate(preds) if preds else np.zeros((0, N, model.d_feat), np.float16); save_npz(folder / 'predictions.npz', pred=P)
    df = _items_df(rows) if rows else pd.DataFrame(columns=ITEM_COLS); pos = {it['item_key']: j for j, it in enumerate(eligible)}; df['pred_row'] = [pos.get(k, -1) for k in df.item_key] if len(df) else []
    df['donor_eligible'] = [(donors or {}).get(k) is not None if intervention == 'wrong_place' else True for k in df.pair_id] if len(df) else []; df['donor'] = [(donors or {}).get(k) if intervention == 'wrong_place' else None for k in df.pair_id] if len(df) else []
    df.to_parquet(folder / 'items.parquet', index=False)
    save_json(folder / 'predict.json', dict(items=len(rows), predicted=len(eligible), intervention=intervention, seed=seed, tokens_per_view=per_view, donor_coverage=(len(eligible) / len(rows) if rows else 0.0) if intervention == 'wrong_place' else None, written=now()))
    log(f'predicted {len(eligible)} of {len(rows)} admitted items ({intervention or "none"})'); return P


def _save_reference(items, preds, statuses, folder, name, extra=None):
    P = np.stack(preds).astype(np.float16) if preds else np.zeros((0, N, 1), np.float16); save_npz(folder / 'predictions.npz', pred=P); df = _items_df(items) if items else pd.DataFrame(columns=ITEM_COLS); df['pred_row'] = np.arange(len(items)); df['reference_status'] = statuses; df['donor_eligible'] = True
    df.to_parquet(folder / 'items.parquet', index=False); save_json(folder / 'predict.json', dict(items=len(items), predicted=len(items), arm=name, status_counts=pd.Series([s.split(':')[0] for s in statuses]).value_counts().to_dict() if statuses else {}, written=now(), **(extra or {})))


def predict_reference(which, items, cache, prior, folder, tol_deg=15.0, log=print, copy_rules=None):
    items = [it for it in items if it.get('admitted', True)]; preds, st, maps = [], [], {}
    for it in items:
        c, t, v = cache.read(it['context']), cache.read(it['target']), it['target_view']
        if which == 'metadata_copy': p, status, _ = A.metadata_copy(c, t, v, prior, tol_deg)
        elif which == 'qualified_copy': p, status, rec = A.qualified_copy(c, t, v, prior, item=it, rules=copy_rules); maps[it['item_key']] = rec
        elif which == 'registration_copy': p, status = A.registration_copy(c, t, v, it.get('corr_view_context'), bool(it.get('corresponding_view')), prior)
        else: p, status = prior.predict(str(t['provider'][v]))[0], 'positional_mean'
        preds.append(p); st.append(status)
    notes = dict(metadata_copy='METADATA diagnostic: same lattice index at a recorded heading match', qualified_copy='PHYSICAL allowed-input reference: pinhole pure-rotation projection (K_context R K_target^-1, square crops) from recorded headings / FOV of a qualified convention, within the rotation-only displacement limit; prior elsewhere / when not eligible; translation not modelled',
                 registration_copy='PRIVILEGED diagnostic: same-index copy on the correspondence-selected view (view selection derives from both images); never decisive', positional_mean='fit-only per-cell mean')
    extra = dict(note=notes[which]); extra.update(dict(tol_deg=tol_deg) if which == 'metadata_copy' else {}); extra.update(dict(copy_rules=dict(A.COPY_RULES, **(copy_rules or {})), mapping_status=pd.Series([m['status'] for m in maps.values()]).value_counts().to_dict() if maps else {}, ineligibility_reasons=pd.Series([part.split(':')[0] for m in maps.values() if m['status'] == 'unavailable' for part in str(m.get('reason', '')).split('; ')]).value_counts().to_dict() if maps else {}) if which == 'qualified_copy' else {})
    _save_reference(items, preds, st, folder, which, extra); log(f'{which}: {len(items)} items')


# -------------------------------------------------------------------------------------------------------------------------- score
EMPTY = ITEM_COLS + ['pred_row', 'donor_eligible'] + list(METRICS) + ['scored_cells', 'empty_bands', 'metadata_overlap_known', 'inlier_support_known']


def score_folder(folder, cache, batch=64, overlap_exclude=False, inlier_cells=None):
    items = pd.read_parquet(folder / 'items.parquet'); items = items[items.pred_row >= 0].reset_index(drop=True) if len(items) else items
    if len(items) == 0: return pd.DataFrame({c: pd.Series(dtype=float) for c in EMPTY})
    P = np.load(folder / 'predictions.npz')['pred']; rows = []
    for i in range(0, len(items), batch):
        chunk = items.iloc[i:i + batch]; obs, sup, meta, inl = [], [], [], []
        for it in chunk.itertuples(index=False):
            t = cache.read(it.target); v = int(it.target_view); s = t['S'][v].copy(); cov = None
            if 'context_views' in chunk.columns and overlap_exclude:
                cv = [int(x) for x in str(it.context_views).strip('[]').replace(' ', ',').split(',') if x != '']; exc = ME.overlap_excluded(float(t['face'][v]), float(t['hfov'][v]), [float(t['face'][c]) for c in cv], [float(t['hfov'][c]) for c in cv]); s &= ~exc
            elif it.context != it.target:
                c = cache.read(it.context); cov = ME.metadata_angular_overlap(float(t['heading'][v]), float(t['hfov'][v]), list(map(float, c['heading'])), list(map(float, c['hfov'])))
            obs.append(t['X'][v].astype(np.float32)); sup.append(s); meta.append(cov); inl.append((inlier_cells or {}).get(it.item_key))
        pred = torch.as_tensor(P[chunk.pred_row.values].astype(np.float32)); o = torch.as_tensor(np.stack(obs)); sc = torch.as_tensor(np.stack(sup)); m = ME.score_pair(pred, o, sc); rec = {k: v.numpy() for k, v in m.items()}
        def stratum(j, mask):
            mm = sc[j:j + 1] & torch.as_tensor(mask)[None]; return ME.score_pair(pred[j:j + 1], o[j:j + 1], mm)['primary_band'].item() if bool(mm.any()) else np.nan
        rec['primary_metadata_overlap'] = np.array([stratum(j, cv) if cv is not None else np.nan for j, cv in enumerate(meta)]); rec['primary_metadata_uncovered'] = np.array([stratum(j, ~cv) if cv is not None else np.nan for j, cv in enumerate(meta)]); rec['metadata_overlap_known'] = np.array([cv is not None for cv in meta])
        rec['primary_inlier_supported'] = np.array([stratum(j, ic) if ic is not None else np.nan for j, ic in enumerate(inl)]); rec['primary_unsupported'] = np.array([stratum(j, ~ic) if ic is not None else np.nan for j, ic in enumerate(inl)]); rec['inlier_support_known'] = np.array([ic is not None for ic in inl])
        rows.append(pd.DataFrame(rec))
    return pd.concat([items.reset_index(drop=True), pd.concat(rows, ignore_index=True)], axis=1)


# -------------------------------------------------------------------------------------------------------------------------- aggregate
def paired_bootstrap(d, settings, campaigns, n=1000, seed=0):
    """d: one paired difference per setting; setting bootstrap and campaign-cluster bootstrap on the same values."""
    d = np.asarray(d, float); ok = np.isfinite(d); d, settings = d[ok], np.asarray(settings)[ok]; camps = [c for c, o in zip(campaigns, ok) if o]
    if len(d) == 0: return dict(status='unavailable', n_settings=0, n_campaigns=0, mean=None, setting_ci95=None, campaign_ci95=None, sparse=True)
    g = np.random.default_rng(seed); m = float(d.mean()); bs = np.array([d[g.integers(len(d), size=len(d))].mean() for _ in range(n)])
    allc = sorted({c for cs in camps for c in cs}); ci = {c: i for i, c in enumerate(allc)}; member = [[ci[c] for c in cs] for cs in camps]; cb = []
    for _ in range(n):
        w = np.bincount(g.integers(len(allc), size=len(allc)), minlength=len(allc)); sw = np.array([np.mean([w[j] for j in ms]) for ms in member]); cb.append(float((d * sw).sum() / sw.sum()) if sw.sum() > 0 else m)
    cb = np.array(cb); return dict(status='ok', n_settings=int(len(d)), n_campaigns=len(allc), mean=m, setting_ci95=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))], campaign_ci95=[float(np.quantile(cb, .025)), float(np.quantile(cb, .975))], sparse=bool(len(d) < 20 or len(allc) < 5), share_negative=float((d < 0).mean()))


def paired_comparison(Sa, Sb, metric, seed=0):
    """Exact item pairing of two score tables: inner join on item_key, identical target observation and scored cells asserted, differences a - b
    aggregated item -> pair -> setting; both uncertainties on that paired set. Returns the comparison dict (status 'unavailable' when nothing pairs)."""
    if len(Sa) == 0 or len(Sb) == 0 or metric not in Sa or metric not in Sb: return dict(status='unavailable', n_settings=0, n_campaigns=0, n_items=0, mean=None, setting_ci95=None, campaign_ci95=None, sparse=True)
    cols = ['item_key', 'pair_id', 'setting', 'context_campaign', 'target_campaign', 'target_observation', 'scored_cells', metric]
    J = Sa[cols].merge(Sb[['item_key', 'target_observation', 'scored_cells', metric]], on='item_key', suffixes=('_a', '_b'))
    if len(J) == 0: return dict(status='unavailable', n_settings=0, n_campaigns=0, n_items=0, mean=None, setting_ci95=None, campaign_ci95=None, sparse=True)
    if (J.target_observation_a != J.target_observation_b).any() or (J.scored_cells_a != J.scored_cells_b).any(): raise RuntimeError('paired comparison: target or scoring-mask identity differs between the arms for the same item')
    J['d'] = J[f'{metric}_a'] - J[f'{metric}_b']; pair = J.groupby(['setting', 'pair_id'], as_index=False).d.mean(); st = pair.groupby('setting').d.mean(); camps = J.groupby('setting').apply(lambda g: sorted(set(g.context_campaign) | set(g.target_campaign)), include_groups=False)
    out = paired_bootstrap(st.values, st.index.values, [camps[s] for s in st.index], seed=seed); out['n_items'] = int(len(J)); out['n_pairs'] = int(len(pair)); return out


def strata(scores):
    out = {}; s = scores.copy()
    if len(s) == 0: return dict(empty=True)
    if 'date_gap_days' in s: s['gap_bin'] = pd.cut(s.date_gap_days, [-1, 30, 365, 3 * 365, 1e9], labels=['<=30d', '<=1y', '<=3y', '>3y']).astype(str)
    if 'dist_m' in s: s['dist_bin'] = pd.cut(s.dist_m, [-1, 2, 5, 10, 20], labels=['<=2m', '<=5m', '<=10m', '<=20m']).astype(str)
    for col in ('direction', 'providers', 'gap_bin', 'dist_bin', 'pair_qualification', 'item_qualification', 'admission_stratum', 'relative_query', 'reference_status'):
        if col in s: out[col] = {str(k): dict(n_items=int(len(g)), n_settings=int(g.setting.nunique()), primary_band=float(g.primary_band.mean()), pooled_content=float(g.pooled_content.mean())) for k, g in s.groupby(col) if len(g)}
    def stratum_summary(flag, a, b, note):
        k = s[s[flag]] if flag in s else s.iloc[0:0]; va, vb = k[a].dropna(), k[b].dropna()
        return dict(n_items_known=int(len(k)), n_items_a=int(len(va)), n_items_b=int(len(vb)), **{a: float(va.mean()) if len(va) else None, b: float(vb.mean()) if len(vb) else None}, note=note)
    out['metadata_angular'] = stratum_summary('metadata_overlap_known', 'primary_metadata_overlap', 'primary_metadata_uncovered', 'METADATA diagnostic: angular overlap of recorded headings / FOV; not a visibility statement')
    out['qualified_surface'] = stratum_summary('inlier_support_known', 'primary_inlier_supported', 'primary_unsupported', 'correspondence inlier-supported cells (qualified shared surface) vs unsupported cells of the established target view')
    return out


def summarise(folders, cache, out_dir, log=print, inlier_cells=None):
    S = {}
    for name, f in folders.items():
        sc = score_folder(f, cache, inlier_cells=inlier_cells); sc.to_parquet(out_dir / f'scores_{name}.parquet', index=False); S[name] = sc; log(f'{name}: {len(sc)} items' + (f', primary {sc.primary_band.mean():.4f}' if len(sc) else ' (no scored item)'))
    def _mean(col): v = col.dropna(); return float(v.mean()) if len(v) else None
    summary = dict(arms={n: dict(items=int(len(S[n])), settings=int(S[n].setting.nunique()) if len(S[n]) else 0, **{m: _mean(S[n][m]) for m in METRICS if m in S[n]}, strata=strata(S[n])) for n in S}, comparisons={}, pairing='exact item identity (item_key, target observation, scored cells) before pair -> setting aggregation; both bootstraps on the paired set', written=now())
    for a in S:
        for b in S:
            if a == b: continue
            for m in ('primary_band', 'pooled_content', 'centred_band', 'detail_sq'): summary['comparisons'][f'{a}-{b}:{m}'] = paired_comparison(S[a], S[b], m)
    save_json(out_dir / 'summary.json', summary); return summary


# -------------------------------------------------------------------------------------------------------------------------- selection and decision
def select_budget(fit_stats, rule, budgets):
    missing = [b for b in budgets if str(b) not in fit_stats]; nonfinite = [b for b in budgets if str(b) in fit_stats and not (isinstance(fit_stats[str(b)].get('fit_val_primary'), (int, float)) and np.isfinite(fit_stats[str(b)]['fit_val_primary']))]
    if missing or nonfinite: return None, dict(status='incomplete', missing_budgets=missing, nonfinite_validation=nonfinite, reference=rule['reference_budget'], rho=rule['rho'], note='capacity selection cannot be evaluated: no support decision')
    ref = fit_stats[str(rule['reference_budget'])]['fit_val_primary']; cands = sorted(int(b) for b in budgets if int(b) != rule['reference_budget'])
    for b in cands:
        v = fit_stats[str(b)]['fit_val_primary']
        if v <= ref * (1 + rule['rho']): return b, dict(status='complete', reference=rule['reference_budget'], reference_fit_val=ref, chosen=b, chosen_fit_val=v, rho=rule['rho'], candidates={str(c): fit_stats[str(c)]['fit_val_primary'] for c in cands})
    return rule['reference_budget'], dict(status='complete', reference=rule['reference_budget'], reference_fit_val=ref, chosen=rule['reference_budget'], reason='no smaller budget within rho', rho=rule['rho'], candidates={str(c): fit_stats[str(c)]['fit_val_primary'] for c in cands})


def _crit(c, sign, thr, rule, needs_interval=True):
    if not c or c.get('mean') is None: return dict(value=None, pass_=False, resolved=False, reason='comparison unavailable' if c and c.get('status') == 'unavailable' else 'no comparison')
    ok_groups = c['n_settings'] >= rule['min_settings'] and c['n_campaigns'] >= rule['min_campaigns']; sci, cci = c.get('setting_ci95'), c.get('campaign_ci95'); side = (lambda lo, hi: hi < 0) if sign < 0 else (lambda lo, hi: lo > 0)
    mean_ok = (c['mean'] <= -thr) if sign < 0 else (c['mean'] >= thr); ints_ok = (not needs_interval) or (sci is not None and cci is not None and side(*sci) and side(*cci)); resolved = ok_groups and (not needs_interval or (sci is not None and cci is not None))
    return dict(value=c['mean'], setting_ci=sci, campaign_ci=cci, n_settings=c['n_settings'], n_campaigns=c['n_campaigns'], n_items=c.get('n_items'), pass_=bool(mean_ok and ints_ok and ok_groups), resolved=bool(resolved), reason='' if resolved else 'insufficient independent groups or missing intervals')


def decide(summary, rule, cohort_kind='diagnostic', selection=None, donor_coverage=None, spatial='spatial', pooled='pooled', copy='qualified_copy'):
    C = summary['comparisons']; g = lambda k: C.get(k); out = dict(criteria={}, cohort_kind=cohort_kind, required=rule['required'])
    out['criteria']['improvement'] = _crit(g(f'{spatial}-{pooled}:primary_band'), -1, rule['delta'], rule); out['criteria']['beats_copy'] = _crit(g(f'{spatial}-{copy}:primary_band'), -1, rule['delta_copy'], rule)
    ct = g(f'{spatial}-{pooled}:pooled_content'); out['criteria']['content_retained'] = dict(value=ct['mean'] if ct and ct.get('mean') is not None else None, pass_=bool(ct and ct.get('mean') is not None and ct['mean'] <= rule['tau']), resolved=bool(ct and ct.get('mean') is not None))
    dt = g(f'{spatial}-{pooled}:detail_sq'); out['criteria']['detail_retained'] = dict(value=dt['mean'] if dt and dt.get('mean') is not None else None, pass_=bool(dt and dt.get('mean') is not None and dt['mean'] <= rule['tau_detail']), resolved=bool(dt and dt.get('mean') is not None))
    out['criteria']['arrangement_dependence'] = _crit(g(f'{spatial}@reassigned-{spatial}:primary_band'), +1, rule['epsilon_arrangement'], rule)
    wp = _crit(g(f'{spatial}@wrong_place-{spatial}:primary_band'), +1, rule['epsilon_setting'], rule); cov_ok = donor_coverage is not None and donor_coverage >= rule['min_donor_coverage']
    wp.update(donor_coverage=donor_coverage, coverage_ok=bool(cov_ok), pass_=bool(wp['pass_'] and cov_ok), resolved=bool(wp['resolved'] and cov_ok), reason=wp['reason'] if cov_ok else f'wrong-place donor coverage {donor_coverage} below {rule["min_donor_coverage"]}'); out['criteria']['setting_dependence'] = wp
    req = rule['required']; out['selection'] = selection
    if cohort_kind != 'principal': out['verdict'] = 'diagnostic_only'; out['reason'] = 'diagnostic (metadata-candidate) cohort: engineering numbers, no scientific verdict'
    elif not selection or selection.get('status') != 'complete': out['verdict'] = 'not_evaluable'; out['reason'] = 'capacity selection incomplete'
    elif all(out['criteria'][c]['pass_'] for c in req): out['verdict'] = 'supported'
    elif any(not out['criteria'][c]['resolved'] for c in req): out['verdict'] = 'inconclusive'; out['reason'] = 'required evidence unresolved: ' + '; '.join(f'{c}: {out["criteria"][c].get("reason", "")}' for c in req if not out['criteria'][c]['resolved'])
    else: out['verdict'] = 'not_supported'
    return out
