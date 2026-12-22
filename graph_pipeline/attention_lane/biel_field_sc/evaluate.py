"""Evaluation of one protocol (recipe s.5). Every number is a score of a distribution over real configurations against a row's own FIXED
teacher targets (2 x 2 band configuration, image mean, relation profile; presence and supported co-occurrence), with the original row
identities and the existing capture weights (each capture totals one); row-unweighted summaries are shown beside them because the fields
were trained with new (campaign-capped) weights. Intervals: the r3 500 m row-block bootstrap; area-level intervals only where the bound
certification table certifies them (otherwise withheld). Strata are columns, never filters.

Laws on the evaluated rows (held-out campaigns; the stop campaigns for descriptive_campaign):
  r3_multires, r3_blind, ref_k16, marginal_empirical   the r3 baselines, read from the AUTHENTICATED r3 row panels of the identical rows
  blind_provider        model-free provider-conditional location-free law (fit rows only)
  control               balancing only (r3 field, capped weights)
  sc_pp                 PRIMARY: the shared / campaign field's unseen-campaign law given the row's provider
  sc_any                the same marginalised over providers (location-only information, as the atom baseline)
  sc_shared             the reference shared component softmax(s(x)) (a centring convention, not a prediction)
  free, weak_pp, weak_shared   the identifiability sensitivity fits (residual-free limit; 8 x weaker prior)
Diagnostics: paired differences (declared comparisons), strata (provider, overlap support relative to the fit set, r3 support / distance /
provider-match strata), calibration ranks, separation stability along the prior path (exact energy distances between atom laws), the
in-sample description panel of the FIT rows (with and without the campaign component), the residual diagnostics, area-level fidelity and
contrasts (held-out protocols). The completion record is written LAST and authenticates every payload (release.authenticate_evaluation)."""
import json, time
from pathlib import Path
import numpy as np, torch
from .common import R3_OUT, R3_RECIPE, FOOTPRINT, REPO, code_hashes, digest, sha_file, sha_array, save_json, load_json, save_npz, owned, now, runtime, resolve as rpath
from . import data as DA, overlap as OV, laws as LW, stages as ST, scfield as SF
from biel_field_ms_r3 import evaluate as R3E, stages as R3ST, release as R3R, spatial as R3SP

DEADLINE_UNIX = None   # set by the CLI from the generation budget; checked before every new part


class DeadlineReached(RuntimeError): pass


SCORED_LAWS = dict(control=('control', 'plain'), sc_pp=('sc', 'provider'), sc_any=('sc', 'any'), sc_shared=('sc', 'shared'), free=('sc_free', 'plain'), weak_pp=('sc_weak', 'provider'), weak_shared=('sc_weak', 'shared'))
AREA_LAWS = ('r3_multires', 'r3_blind', 'control', 'sc_pp', 'sc_any', 'sc_shared', 'free')
DESCRIPTION_LAWS = dict(sc_full=('sc', 'full', 'own_campaign'), sc_full_capture=('sc', 'full', 'own_capture'), sc_shared_capture=('sc', 'shared', 'own_capture'), sc_pp_unseen=('sc', 'provider_excl', 'own_campaign'),
                        control_capture=('control', 'plain', 'own_capture'), free_capture=('sc_free', 'plain', 'own_capture'))
SEPARATION_PAIRS = (('sc_shared', 'weak_shared'), ('sc_shared', 'free'), ('sc_pp', 'weak_pp'), ('sc_shared', 'sc_pp'), ('sc_shared', 'r3_blind'))
R3_LAWS = (('field_multires', 'r3_multires'), ('field_blind', 'r3_blind'), ('ref_k16', 'ref_k16'), ('marginal_empirical', 'marginal_empirical'))
SPACES = (('bands', ('es_bands',)), ('image', ('es_image', 'es_img')), ('rel', ('es_rel',)))


def key_of(v, sp):
    for k in dict(SPACES)[sp]:
        if k in v: return v[k]
    return None


def _part(folder, name, binding, fn, log):
    """Resumable part: folder/parts/<name>.npz with its binding; recomputed only when missing, bound differently or changed on disk."""
    pf = folder / 'parts' / f'{name}.npz'; pj = folder / 'parts' / f'{name}.json'; note = None
    if pf.exists() and pj.exists():
        rec = load_json(pj)
        if rec.get('binding') == binding:
            if sha_file(pf) == rec.get('npz_sha256'):
                with np.load(pf, allow_pickle=False) as z: return {k: z[k] for k in z.files}
            note = 'recomputed: the cached part did not match its recorded sha256'; log(f'  part {name}: {note}')
    if DEADLINE_UNIX is not None and time.time() > DEADLINE_UNIX: raise DeadlineReached(f'deadline reached before part {name} (completed parts are kept; resumable)')
    t0 = time.time(); arrs = fn(); save_npz(pf, **arrs); save_json(pj, dict(binding=binding, npz_sha256=sha_file(pf), seconds=round(time.time() - t0, 1), written=now(), note=note)); log(f'  part {name}: {time.time() - t0:.0f} s'); return arrs


def bb(values, blocks, weights, n, seed): return R3E.bb(values, blocks, weights, n, seed)


def supported_pairs(cfg, protocol, T, pr, rd, ident, log):
    """The supported co-occurrence pairs: the r3 array of the identical fit rows (digest-checked) for campaign folds; computed on the fit rows
    (the r3 / campaign-2 rule, bounded memory) otherwise."""
    E = cfg['evaluation']; p = rd / 'supported_pairs.npy'
    if protocol.startswith('campaign_fold:'):
        src = R3_OUT / 'runs' / ST.tag(protocol); arr = np.load(src / 'supported_pairs.npy'); rec = load_json(src / 'supported_pairs.json')
        if sha_array(arr) != rec['sha256'] or rec['sha256'] != ident['protocols'][protocol]['r3']['supported_pairs_sha256']: raise ValueError('r3 supported pairs differ from their recorded digest')
        return arr, dict(source='r3 (identical fit rows)', sha256=rec['sha256'])
    if p.exists():
        rec = load_json(rd / 'supported_pairs.json'); arr = np.load(p)
        if sha_array(arr) != rec['sha256']: raise ValueError('supported pairs changed on disk')
        return arr, rec
    arr, keep_n = R3ST.top_pairs_sparse(T.presence, pr['fit'], T.V, E['pairs'], E['pair_min_count']); np.save(p, arr)
    rec = dict(source='computed on the fit rows (campaign-2 selection rule)', sha256=sha_array(arr), atoms_considered=int(keep_n)); save_json(rd / 'supported_pairs.json', rec); return arr, rec


def completion_record(folder, protocol, pr, rows, bounded, am, src, fits, r3c, cert, code):
    folder = Path(folder); d = folder / 'description_rows.npz'
    return dict(status='complete', protocol=protocol, bounded=bool(bounded), rows_npz_sha256=sha_file(folder / 'rows.npz'), scores_json_sha256=sha_file(folder / 'scores.json'),
                description_npz_sha256=sha_file(d) if d.exists() else None, evaluated_rows_sha256=sha_array(np.asarray(rows, np.int64)), evaluated_rows=int(len(rows)),
                protocol_rows=dict(fit=pr['fit_rows_sha256'], stop=pr['stop_rows_sha256'], scored=pr['scored_rows_sha256']), atoms=dict(source=src, binding=am['binding'], npz_sha256=am['atoms_npz_sha256']),
                fits={v: dict(binding=st['binding'], model_sha256=st['field_model_sha256'], residuals_npz_sha256=st.get('residuals_npz_sha256'), epochs_cap=st.get('epochs_cap'), bounded=bool(st.get('bounded'))) for v, st in sorted(fits.items())},
                r3=r3c, interval_certification=cert.get('sha256'), code=code, written=now())


def evaluate_stage(cfg, rsha, protocol, out, log, device='cpu', rows_limit=None):
    E = cfg['evaluation']; fp = load_json(FOOTPRINT); rd = ST.run_dir(out, protocol); folder = rd / 'evaluation'; Bn, seed = E['bootstrap'], E['seed']
    with owned(folder):
        T = ST.table(cfg, out, log); fits = {}; S0 = None
        for v in ST.VARIANTS:
            st = rd / 'fits' / v / 'status.json'
            if not st.exists() or load_json(st).get('status') != 'complete': log(f'  {v}: no complete fit (skipped, reported)'); continue
            m, s_, S = ST.load_fit(cfg, rsha, protocol, v, out, log, T=T, atoms=None if S0 is None else (S0['A'], S0['am'])); fits[v] = (m, s_); S0 = S0 or S
        if S0 is None: raise ValueError(f'{protocol}: no complete fit to evaluate')
        pr, A, am, atoms, CI = S0['pr'], S0['A'], S0['am'], S0['atoms'], S0['CI']; ident = load_json(Path(out) / 'inputs' / 'identity.json'); fit = pr['fit']
        ev, which = DA.evaluated_rows(pr); sel = np.arange(len(ev))
        if rows_limit is not None and rows_limit < len(ev): sel = np.sort(np.random.default_rng(seed).choice(len(ev), rows_limit, replace=False))
        sc = ev[sel]; d_b = A[f'd_bands_{which}'][sel]; d_i = A[f'd_img_{which}'][sel]; fit_bindings = {v: s_['binding'] for v, (m, s_) in fits.items()}
        base = digest(dict(code=code_hashes(), table=T.identity, atoms=am['binding'], rows_sha256=sha_array(T.rows[sc]), evaluation=E, recipe_sha256=rsha)); log(f'evaluate {protocol}: {len(sc)} rows (of {len(ev)}; {which})')
        pairs, prec = supported_pairs(cfg, protocol, T, pr, rd, ident, log)
        P_atoms = R3E.unpack(T.presence[atoms], T.V).astype(np.float32); Q_atoms = R3E.pairs_targets(T.presence[atoms], T.V, pairs).astype(np.float32); t2 = R3E.pairs_targets(T.presence[sc], T.V, pairs)
        laws, pis, r3c, models3 = {}, {}, None, {}
        # ---- r3 baselines: authenticated row panels of the identical rows and the authenticated r3 models
        if protocol.startswith('campaign_fold:'):
            ok, info, c = R3R.authenticate_evaluation(R3_OUT, protocol, production=True)
            if not ok: raise ValueError(f'r3 baseline refused: {info}')
            ev3 = R3_OUT / 'runs' / ST.tag(protocol) / 'evaluation'; r3id = ident['protocols'][protocol]['r3']
            if sha_file(ev3 / 'complete.json') != r3id['evaluation_complete_sha256']: raise ValueError('r3 completion record differs from the bound inputs identity')
            with np.load(ev3 / 'rows.npz') as Z:
                if not np.array_equal(Z['rows'], T.rows[ev]): raise ValueError('r3 evaluated rows differ from this protocol\'s rows')
                for l3, name in R3_LAWS: laws[name] = {k.split('__', 1)[1]: Z[k][sel] for k in Z.files if k.startswith(l3 + '__')}
            r3c = dict(evaluation_complete_sha256=r3id['evaluation_complete_sha256'], rows_npz_sha256=c['rows_npz_sha256'], fits=r3id['fits'])
            F3 = load_json(R3_RECIPE)['field']
            for v3, name in (('multires', 'r3_multires'), ('blind', 'r3_blind')):
                m3, st3 = R3ST.load_field(R3_OUT, protocol, v3, am['M'], fp, F3)
                if st3['binding'] != r3id['fits'][v3]['binding'] or st3['field_model_sha256'] != r3id['fits'][v3]['model_sha256']: raise ValueError(f'r3 fit {v3} differs from the bound inputs identity')
                models3[name] = m3; pis[name] = LW.field_pi(m3, T, sc, 'plain', device=device)
        else:
            laws['marginal_empirical'] = _part(folder, 'marginal_empirical', digest(dict(base=base, l='marginal')), lambda: LW.provider_marginal(T, fit, sc, False, E['marginal_captures'], seed)[0], log)
        laws['blind_provider'] = _part(folder, 'blind_provider', digest(dict(base=base, l='blind_provider')), lambda: LW.provider_marginal(T, fit, sc, True, E['marginal_captures'], seed)[0], log)
        # ---- fitted laws on the evaluated rows
        for name, (v, mode) in SCORED_LAWS.items():
            if v not in fits: continue
            pis[name] = LW.field_pi(fits[v][0], T, sc, mode, device=device)
            laws[name] = _part(folder, name, digest(dict(base=base, fit=fit_bindings[v], mode=mode)), lambda name=name: LW.panel(pis[name], d_b, d_i, A, T, atoms, sc, P_atoms, Q_atoms, t2, E['rank_samples'], seed, device), log)
        # ---- strata and covariates (columns)
        w = DA.capture_weights(T.capture, sc); blocks = T.block[sc]; ov, ovj = ST.load_overlap(out, protocol); fr_m = cfg['overlap']['flag_radius_m']
        sup = OV.scored_support(T, fit, sc, ov, fr_m); Ifit = R3SP.CaptureIndex(T.coords, T.capture, fit, T.campaign, T.provider)
        s100 = np.array([len(a) for a in Ifit.ball(T.coords[sc], 100.0, T.capture[sc])]); nn_set, d1 = Ifit.knn(T.coords[sc], 1, T.capture[sc]); nn_c = np.array([a[0] if len(a) else -1 for a in nn_set])
        prov_match = np.where(nn_c >= 0, Ifit.provider[np.maximum(nn_c, 0)] == T.provider[sc], False)
        strata = dict(provider=T.provider[sc].astype(np.int64), fit_campaigns_50m=np.digitize(sup['fit_campaigns'], [1, 2, 4]), fit_providers_50m=np.minimum(sup['fit_providers'], 2).astype(np.int64),
                      same_provider_fit_50m=sup['same_provider_fit'].astype(np.int64), main_component_50m=sup['main_component'].astype(np.int64), support_100m=np.digitize(s100, [1, 3, 9, 33]),
                      nearest_fit_m=np.digitize(d1, E['matched_distance_edges_m']), nearest_provider_match=prov_match.astype(np.int64))
        covariates = dict(nearest_fit_m=d1.astype(np.float32), fit_campaigns_50m=sup['fit_campaigns'].astype(np.int32), fit_providers_50m=sup['fit_providers'].astype(np.int32), support_100m=s100.astype(np.int32))
        why = ([f'{len(sc)} of {len(ev)} evaluated rows'] if len(sc) < len(ev) else []) + [f"fit {v}: epoch cap {s_.get('epochs_cap')}" for v, (m, s_) in fits.items() if s_.get('bounded') or s_.get('epochs_cap') is None]
        S = dict(protocol=protocol, disclosure=pr['disclosure'], evaluated=which, rows=int(len(sc)), rows_of=int(len(ev)), bounded=bool(why), bounded_reasons=why, atoms=dict(source=ST.atoms_source(protocol), M=am['M'], binding=am['binding']),
                 supported_pairs=prec, fits={v: dict(stopped_by=s_['stopped_by'], best_epoch=s_['best_epoch'], epochs_run=s_['epochs_run'], epochs_cap=s_.get('epochs_cap'), bounded=bool(s_.get('bounded'))) for v, (m, s_) in fits.items()}, laws={}, paired={}, paired_unweighted={}, strata={},
                 calibration={}, separation={}, description={}, residuals={}, area={}, r3=r3c, written=None)
        for law, v in laws.items():
            S['laws'][law] = {k: bb(v[k], blocks, w, Bn, seed) for k in ('es_bands', 'es_image', 'es_img', 'es_rel', 'presence_brier', 'cooccurrence_brier', 'eff_atoms') if k in v}
        for a, b in E['comparisons']:
            if a not in laws or b not in laws: continue
            for sp, _ in SPACES:
                va, vb = key_of(laws[a], sp), key_of(laws[b], sp)
                if va is None or vb is None: continue
                S['paired'][f'{a}_minus_{b}__{sp}'] = bb(va - vb, blocks, w, Bn, seed); S['paired_unweighted'][f'{a}_minus_{b}__{sp}'] = bb(va - vb, blocks, None, Bn, seed)
        for name, st_ in strata.items():
            S['strata'][name] = {}
            for val in np.unique(st_):
                m = st_ == val; rec = dict(rows=int(m.sum()))
                for law in laws:
                    vb_ = key_of(laws[law], 'bands')
                    if vb_ is not None: rec[law] = float(np.nansum(vb_[m] * w[m]) / max(np.sum(w[m] * np.isfinite(vb_[m])), 1e-12))
                S['strata'][name][str(int(val))] = rec
        import biel_field.calibration as BCAL
        for law, v in laws.items():
            for sp in ('image', 'bands'):
                r = v.get(f'rank_{sp}')
                if r is not None and (r >= 0).any(): S['calibration'][f'{law}__{sp}'] = BCAL.histogram(r[r >= 0], E['rank_samples'], w[r >= 0])
        # ---- separation stability along the prior path: exact energy distances between atom laws per row
        sep_rows = {}
        for a, b in SEPARATION_PAIRS:
            if a in pis and b in pis:
                ed = LW.atom_ed(pis[a], pis[b], A['Dpp_bands'], device); sep_rows[f'{a}__{b}'] = ed
                S['separation'][f'{a}__{b}'] = dict(all=dict(mean=float(np.mean(ed)), median=float(np.median(ed)), p90=float(np.quantile(ed, .9))),
                                                    by_fit_campaigns_50m={str(int(k)): dict(rows=int((strata['fit_campaigns_50m'] == k).sum()), mean=float(np.mean(ed[strata['fit_campaigns_50m'] == k]))) for k in np.unique(strata['fit_campaigns_50m'])})
        # ---- in-sample description of the FIT rows (with / without the campaign component)
        desc = {}; fr = fit; wf = DA.capture_weights(T.capture, fr); bf = T.block[fr]; ac = T.capture[atoms]; au = S0['atom_unit']; kx = CI['row_kidx']
        if E.get('description', True):
            for name, (v, mode, mm) in DESCRIPTION_LAWS.items():
                if v not in fits: continue
                md = 'provider' if mode == 'provider_excl' else mode
                def fn(v=v, md=md, mm=mm, mode=mode):
                    pi = LW.field_pi(fits[v][0], T, fr, md, mm, unit=pr['unit'], kidx=kx, exclude_kidx=kx if mode == 'provider_excl' else None, atom_cap=ac, atom_unit=au, device=device)
                    return LW.es_panel(pi, A['d_bands_fit'], A['d_img_fit'], A['Dpp_bands'], A['Dpp_img'], T.rel(fr), T.rel(atoms), device)
                desc[name] = _part(folder, f'desc_{name}', digest(dict(base=base, fit=fit_bindings[v], desc=name)), fn, log)
            for name, m3 in models3.items():
                desc[f'{name}_capture'] = _part(folder, f'desc_{name}_capture', digest(dict(base=base, r3=r3c, desc=name)), lambda m3=m3: LW.es_panel(LW.field_pi(m3, T, fr, 'plain', 'own_capture', unit=pr['unit'], atom_cap=ac, atom_unit=au, device=device),
                                                                                                                                            A['d_bands_fit'], A['d_img_fit'], A['Dpp_bands'], A['Dpp_img'], T.rel(fr), T.rel(atoms), device), log)
            if not models3:
                desc['blind_empirical'] = _part(folder, 'desc_blind_empirical', digest(dict(base=base, desc='blind_empirical')), lambda: LW.provider_marginal(T, fit, fr, False, E['marginal_captures'], seed, exclude_own=True)[0], log)
            blind_ref = 'r3_blind_capture' if 'r3_blind_capture' in desc else 'blind_empirical'
            for law, v in desc.items(): S['description'][law] = {sp: bb(key_of(v, sp), bf, wf, Bn, seed) for sp, _ in SPACES if key_of(v, sp) is not None}
            for a, b in (('sc_full_capture', blind_ref), ('sc_full_capture', 'r3_multires_capture'), ('sc_full_capture', 'sc_shared_capture'), ('sc_pp_unseen', 'sc_full'), ('control_capture', 'r3_multires_capture'), ('sc_full_capture', 'control_capture')):
                if a in desc and b in desc:
                    for sp, _ in SPACES: S['description'][f'{a}_minus_{b}__{sp}'] = dict(weighted=bb(key_of(desc[a], sp) - key_of(desc[b], sp), bf, wf, Bn, seed), unweighted=bb(key_of(desc[a], sp) - key_of(desc[b], sp), bf, None, Bn, seed))
            S['description']['blind_reference'] = blind_ref
            save_npz(folder / 'description_rows.npz', rows=T.rows[fr], weight=wf, block=bf, **{f'{law}__{k}': v for law, vv in desc.items() for k, v in vv.items() if isinstance(v, np.ndarray) and v.shape[:1] == (len(fr),)})
        # ---- residual diagnostics of the residual fits
        for v in ('sc', 'sc_weak'):
            if v not in fits: continue
            with np.load(rd / 'fits' / v / 'residuals.npz', allow_pickle=False) as R: Rz = {k: R[k] for k in R.files}
            pv = Rz['provider']; S['residuals'][v] = dict(campaigns=int(len(pv)), definition=str(Rz['definition']), uncertainty=str(Rz['uncertainty']),
                                                          provider_code_norm={DA.PROVIDER_NAMES[p]: float(np.linalg.norm(Rz['provider_code'][p])) for p in range(len(DA.PROVIDER_NAMES))},
                                                          provider_shrinkage_proxy={DA.PROVIDER_NAMES[p]: dict(best_direction=float(Rz['provider_shrinkage'][p]), average_directions=float(Rz['provider_shrinkage_mean'][p])) for p in range(len(DA.PROVIDER_NAMES))}, by_provider={})
            q_ = lambda a: dict(median=float(np.nanmedian(a)), p10=float(np.nanquantile(a, .1)), p90=float(np.nanquantile(a, .9))) if np.isfinite(a).any() else None
            for p in range(len(DA.PROVIDER_NAMES)):
                m = pv == p
                if not m.any(): continue
                S['residuals'][v]['by_provider'][DA.PROVIDER_NAMES[p]] = dict(campaigns=int(m.sum()), proxy_status_counts={str(n): int((m & (Rz['status'] == i)).sum()) for i, n in enumerate(SF.SHRINK_STATUS)},
                                                                              code_norm=dict(median=float(np.median(Rz['code_norm'][m])), p90=float(np.quantile(Rz['code_norm'][m], .9))),
                                                                              shrinkage_proxy_best_direction=q_(Rz['shrinkage'][m]), shrinkage_proxy_average_directions=q_(Rz['shrinkage_mean'][m]))
        # ---- area level (held-out protocols)
        cert, cert_rec = None, dict(status='absent: area-level intervals withheld (descriptive means only)'); cp = E.get('interval_certification')
        if cp and rpath(cp).exists(): cert = load_json(rpath(cp)); cert_rec = dict(path=str(rpath(cp)), sha256=sha_file(rpath(cp)), method=cert['method'], rule=cert.get('rule'))
        if cp and cert_rec.get('sha256') != E.get('interval_certification_sha256'): raise ValueError('interval certification table differs from its recorded digest')
        S['interval_certification'] = cert_rec
        if len(pr['scored']):
            pos_sc = np.full(T.n, -1, np.int64); pos_sc[sc] = np.arange(len(sc)); pos_fit = np.full(T.n, -1, np.int64); pos_fit[fit] = np.arange(len(fit)); pa = {k: pis[k] for k in AREA_LAWS if k in pis}
            for r in E['area_radii_m']:
                def area_fn(r=r):
                    rec, nodes = R3E.area_level(T, fit, sc, r, fp, pa, pos_sc, d_b, A['Dpp_bands'], 'r3_blind', E['area_cap'], E['area_max_nodes'], E['area_max_pairs'], seed, device, A['nearest_atom_fit'], pos_fit, None, certification=cert)
                    return dict({k: np.asarray(v) for k, v in nodes.items()}, __rec=np.frombuffer(json.dumps(rec, default=lambda o: o.item() if hasattr(o, 'item') else str(o)).encode(), np.uint8))
                arrs = dict(_part(folder, f'area_r{r:g}', digest(dict(base=base, area=r, fits=fit_bindings, r3=r3c, cert=cert_rec.get('sha256'))), area_fn, log)); rec = json.loads(bytes(arrs.pop('__rec')).decode())
                S['area'][str(r)] = rec; save_npz(folder / f'area_nodes_r{r:g}.npz', **arrs)
                log(f"  area r={r:g}: {rec.get('nodes')} nodes" + ('' if 'persistence' not in rec else ' ' + json.dumps({k: round(v['mean'], 4) for k, v in rec['persistence'].items()})))
        S['strata_definitions'] = dict(provider='frozen provider code (0 apple, 1 commons, 2 flickr, 3 google, 4 mapillary)', fit_campaigns_50m=f'fit campaigns within {fr_m:g} m: 0 | 1 | 2-3 | >= 4', fit_providers_50m='fit providers within the radius: 0 | 1 | >= 2',
                                       same_provider_fit_50m='a fit capture of the row\'s own provider within the radius', main_component_50m='a campaign of the largest overlap component within the radius',
                                       support_100m='fit captures within 100 m: 0 | 1-2 | 3-8 | 9-32 | > 32', nearest_fit_m=f"bin of the distance to the nearest fit capture over {E['matched_distance_edges_m']} m", nearest_provider_match='the nearest fit capture has the row\'s provider')
        S['written'] = now(); S['code'] = code_hashes(); S['runtime'] = runtime(); save_json(folder / 'scores.json', S)
        save_npz(folder / 'rows.npz', rows=T.rows[sc], weight=w, block=blocks, **{f'{law}__{k}': v for law, vv in laws.items() for k, v in vv.items() if isinstance(v, np.ndarray) and v.shape[:1] == (len(sc),)},
                 **{f'stratum__{k}': v for k, v in strata.items()}, **{f'covariate__{k}': v for k, v in covariates.items()}, **{f'separation__{k}': v for k, v in sep_rows.items()})
        save_json(folder / 'complete.json', completion_record(folder, protocol, pr, T.rows[sc], S['bounded'], am, ST.atoms_source(protocol), {v: s_ for v, (m, s_) in fits.items()}, r3c, cert_rec, code_hashes()))
        log(f'evaluation written: {folder}'); return 0
